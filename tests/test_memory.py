"""The in-context memory (`dew.nn.memory`, ledger 1645) as a function: each configuration against its
paper's update equations, written out token by token (`memory_support.written`), at check 1 against
float64; the chunk-parallel computation against the token-by-token one; the linear memories on the
shared recurrence against their general path; packed documents as each alone; a decode, and a cached
packed prefill, as the full pass; the outer gradients through a self-generated target; a zero step size
reading the initial network; and an orthogonalized step. Its compositions are
`test_memory_composition`'s."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp
import memory_matrix
import numpy as np
import pytest
from flax import linen as nn
from flax.typing import Dtype
from memory_support import (
    CHUNK,
    GRADIENT_SEEDS,
    LENGTH,
    MEMORY_SEEDS,
    PADDED,
    ROWS,
    WIDTH,
    applied,
    decoded,
    drawn,
    head_of,
    layer,
    packed,
    with_cotangent,
    written,
)
from reference_error import assert_as_exact, with_gradients

from dew.batch import Forks, coordinates
from dew.nn.inputs import PLAIN_CALL, AttentionMetadata, MixerCall
from dew.nn.memory import Gate, InContextMemory, MLPMemory, ResidualMemory

SEEDS = {"self-generated gradients": 512, "decoded gated_linear_attention": 32,
         **{f"{name} gradients": seeds for name, seeds in GRADIENT_SEEDS.items()}}
"""The sites' declared seeds where `seeds_for` on armada, each reference compared with itself, sizes them
past `MEMORY_SEEDS`: the self-modifying memory's gradients, every parameter's leaf, at 512, a linear
memory with retention decoding token by token at 32, and the linear memories' gradients over calls of one
document (`GRADIENT_SEEDS`)."""


class Product(nn.Module):
    """`k W`, a linear memory's function as a network of this test's own, which the layer runs on its
    general path rather than the shared recurrence."""

    dtype: Dtype | None = None

    @nn.compact
    def __call__(self, x: jax.Array) -> jax.Array:
        kernel = self.param("kernel", nn.initializers.lecun_normal(), (x.shape[-1], x.shape[-1]))
        return jnp.dot(x, kernel.astype(self.dtype or x.dtype))


def on_the_general_path(params: dict) -> dict:
    """A linear memory's weights as the same memory over `Product` holds them."""
    return {"params": {name: {"kernel": tree["kernel"]["kernel"]} if head_of((name,)) is not None else tree
                       for name, tree in params["params"].items()}}


@pytest.mark.parametrize("name", ["linear_attention", "gated_linear_attention", "delta_rule"])
def test_a_linear_memory_on_the_recurrence_is_its_general_path(name):
    """Each linear memory the shared recurrence runs computes what the same memory computes on the
    general path, over rows of two packed documents, W_0 restarting each: on par against float64
    (check 1)."""
    module = layer(name)
    general = module.clone(network=Product())
    segments = np.where(np.arange(LENGTH) < 5, 1, 2).astype(np.int32)
    call = packed(np.broadcast_to(segments, (ROWS, LENGTH)))
    reference = jax.jit(lambda x, params: general.apply(on_the_general_path(params), x, call))
    assert_as_exact(applied(module, call), reference, drawn(module), f"{name} on the recurrence",
                    seeds=MEMORY_SEEDS, truth_fn=written(module, dtype=jnp.float64, segments=segments))


def formed(run):
    """`run` with an in-context memory's call of one document chosen onto its mini-batched form
    (`generation.Choice.MEMORY_FORM`), which refuses a call the form cannot take: a site's arm that runs the
    form, configured, not derived."""
    from dew.nn.kernels import generation

    def chosen(*args):
        with generation.chosen(memory_form="form"):
            return run(*args)
    return chosen


@pytest.mark.parametrize(("name", "call", "runs"), [("ttt_linear", "plain", True),
                                                    ("titans_linear", "plain", True),
                                                    ("ttt_linear", "intercepted", False),
                                                    ("ttt_linear", "packed", False),
                                                    ("ttt_mlp", "plain", False),
                                                    ("delta_rule", "plain", False)],
                         ids=["ttt_linear", "titans_linear", "ttt_linear intercepted", "ttt_linear packed",
                              "ttt_mlp", "delta_rule"])
def test_a_memory_chosen_onto_its_mini_batched_form_runs_it_or_refuses_the_call(name, call, runs):
    """An in-context memory's call chosen onto its mini-batched form (`chosen(memory_form='form')`) runs it
    where the call is one document's and the memory is one, TTT-Linear's and Titans' linear memory's (rows
    1449 and 14199), and is refused (`KernelRefused`, Dew's forced-kernel contract) under a method
    interceptor, over packed documents, for TTT-MLP's memory and for a linear memory's on the shared
    recurrence, none of which the form takes; chosen onto the general path (`'general'`), every call runs
    it, a linear memory's off the shared recurrence too (audit C9, row 14242: the route was told by its
    private named scope; the forms theme's review: the recurrence's call ran unrefused and a refusal was a
    bare ValueError; train 1531's review R-F3: a linear memory's call ran the recurrence chosen onto the
    general path). The path a call of one document takes is its route (`generation.routes`, R-F4)."""
    from dew.kernels import KernelRefused
    from dew.nn.kernels import generation

    module = layer(name)
    x, params = drawn(module)(0)
    called = (packed(np.ones((ROWS, LENGTH), np.int32)),) if call == "packed" else ()

    def run(params, x):
        if call != "intercepted":
            return module.apply(params, x, *called)
        with nn.intercept_methods(lambda next_fun, args, kwargs, context: next_fun(*args, **kwargs)):
            return module.apply(params, x)

    def taken(run) -> set[tuple[str, str, str | None]]:
        with generation.routes() as found:
            jax.eval_shape(run, params, x)
        return {(route.choice, route.kernel, route.forced) for route in found}

    def chosen(params, x):
        with generation.chosen(memory_form="general"):
            return run(params, x)

    general = taken(chosen)
    if call != "packed":
        assert ("memory_form", "general", "general") in general and not any(
            choice == "gated_delta_rule" for choice, _, _ in general), sorted(general)
    if runs:
        assert ("memory_form", "form", "form") in taken(formed(run))
        return
    with pytest.raises(KernelRefused):
        jax.eval_shape(formed(run), params, x)


def test_a_forked_memory_off_the_recurrence_reports_the_general_path_unforced_whatever_its_choice():
    """A call over forks of a memory off the shared recurrence (Titans' deep memory) computes each document's
    chain as a row of its own (`InContextMemory._unfolded`) on the general path, the only one its rows take:
    a choice of the memory's form decides no fork (`__call__`'s guard), so its route names the general path
    unforced, derived or chosen onto the general path alike (train 1536's review: the chosen one reported
    `forced='general'`)."""
    from dew.nn.kernels import generation

    module = InContextMemory(network=MLPMemory(hidden=(16,)), heads=2, head_features=8, chunk=4,
                             normalize=True, learning_rate=Gate(scale=0.1), momentum=Gate(),
                             retention=Gate(bias=-2.0))
    # Two documents, the second continuing the first (its parent), each of four tokens.
    segments = jnp.asarray([[1, 1, 1, 1, 2, 2, 2, 2]], jnp.int32)
    parents = np.asarray([[0, 1]], np.int32)
    forks = Forks(jnp.asarray(parents), depth=Forks.depth_of(parents), held=Forks.held_of(parents))
    tokens = coordinates(valid=segments > 0, segments=segments, max_segments=2)
    call = MixerCall(AttentionMetadata(coordinates=dataclasses.replace(tokens, forks=forks)))
    x = jnp.ones((1, 8, 16), jnp.float32)
    params = module.init(jax.random.key(0), x, call)

    def routes(chosen: str | None):
        with (generation.chosen(memory_form=chosen) if chosen else contextlib.nullcontext(),
              generation.routes() as found):
            jax.eval_shape(lambda params: module.apply(params, x, call), params)
        return {(route.kernel, route.forced) for route in found if route.choice == "memory_form"}

    assert routes(None) == routes("general") == {("general", None)}


@pytest.mark.parametrize("name", ["linear_attention", "delta_rule"])
def test_a_cached_linear_memory_chosen_onto_the_general_path_decodes_as_derived(name):
    """A linear memory on the shared recurrence decoding through its cache (`decoded`: a prefill, then a
    token a call) chosen onto the general path decodes as derived, bit for bit: the choice decides a call of
    rows of one document alone, and a cached call keeps the recurrence's state, which the general token path
    would round into the baseline weights each call (head review of 4dccae693a, P0)."""
    from dew.nn.kernels import generation

    module = layer(name)
    x, params = drawn(module)(0)
    derived = decoded(module)(x, params)
    with generation.chosen(memory_form="general"):
        general = decoded(module)(x, params)
    np.testing.assert_array_equal(np.asarray(general), np.asarray(derived))


def test_a_decode_chosen_onto_the_mini_batched_form_is_refused_before_its_cache():
    """A cached call (a decode token) of Titans' linear memory chosen onto its mini-batched form, which takes
    no cached call, is refused (`KernelRefused`) before it reads the cache, none of which the call opened
    (the forms theme's review: the cache was read first and a missing collection raised Flax's error)."""
    from dew.kernels import KernelRefused

    module = layer("titans_linear")
    x = jnp.zeros((1, 1, WIDTH), jnp.float32)
    params = module.init(jax.random.key(0), x)
    with pytest.raises(KernelRefused):
        formed(module.apply)(params, x, MixerCall(decode=True))


def test_a_memory_whose_target_the_form_cannot_read_runs_its_general_path():
    """Titans' linear memory of one head of one feature over a stream of width two, its values unprojected:
    its loss broadcasts the memory's one-wide output against the two-wide target, which the mini-batched form
    does not compute, so a call of one document runs its general path, exactly as chosen onto it, and chosen
    onto the form is refused (the forms theme's review: the form took the call and its broadcast of the
    keys to the target's width raised)."""
    from dew.kernels import KernelRefused
    from dew.nn.kernels import generation

    module = layer("titans_linear").clone(heads=1, head_features=1, project_value=False)
    x = jnp.asarray(np.random.default_rng(14199).standard_normal((1, LENGTH, 2)), jnp.float32)
    params = module.init(jax.random.key(0), x)
    with generation.chosen(memory_form="general"):
        general = module.apply(params, x)
    np.testing.assert_array_equal(np.asarray(module.apply(params, x)), np.asarray(general))
    with pytest.raises(KernelRefused):
        formed(module.apply)(params, x)


def test_a_mini_batched_memory_broadcasts_an_unprojected_value_as_its_general_path_does():
    """TTT-Linear's memory of one head of two features over a stream of width one, its values unprojected (the
    stream's one feature): a call of one document runs its form, the values the stream's feature broadcast
    over the head's width as the general path's loss broadcasts it, on par with the token path over
    the same rows packed against that path in float64 (check 1), where the form refused values `[B, S, 1, 1]`
    beside keys `[B, S, 1, 2]` (train 1519's review)."""
    module = layer("ttt_linear").clone(heads=1, head_features=2, project_value=False)
    init = jax.jit(lambda key: nn.unbox(module.init(key, jnp.zeros((1, LENGTH, 1)))))

    def draw(seed: int):
        x = np.random.default_rng([1519, seed]).standard_normal((ROWS, LENGTH, 1)).astype(np.float32)
        return x, jax.tree.map(np.asarray, init(jax.random.key(seed)))

    by_tokens = packed(np.ones((ROWS, LENGTH), np.int32))
    assert_as_exact(formed(applied(module)), applied(module, by_tokens), draw,
                    "ttt_linear, its value unprojected", seeds=MEMORY_SEEDS,
                    truth_fn=applied(module.clone(dtype=jnp.float64), by_tokens))


@pytest.mark.parametrize("name", ["ttt_linear"])
def test_a_mini_batched_memory_under_a_method_interceptor_reads_the_intercepted_call(name):
    """A Flax method interceptor that stands in for its heads' calls (`nn.intercept_methods`) is honoured by
    a linear residual memory a mini-batched kernel would otherwise take, as the general path honours it:
    heads whose calls read zeros read the same through the layer as the token path does, exactly (train
    1478's review: the kernel read a head's weights and returned its query, not zeros)."""
    module = layer(name)
    x, params = drawn(module)(0)

    def zeroed(next_fun, args, kwargs, context):
        if context.method_name == "__call__" and (context.module.name or "").startswith("head_"):
            return jnp.zeros_like(args[0])
        return next_fun(*args, **kwargs)

    with nn.intercept_methods(zeroed):
        intercepted = module.apply(params, x)
        token_path = module.apply(params, x, packed(np.ones((ROWS, LENGTH), np.int32)))
    np.testing.assert_array_equal(np.asarray(intercepted), np.asarray(token_path))


@pytest.mark.parametrize("name", ["ttt_linear", "titans_linear"])
def test_a_mini_batched_memorys_gradients_are_the_token_paths(name):
    """The gradients of a linear memory's stream and of every parameter under a cotangent at its real tokens,
    over rows padded left and right (`PADDED`) of one document, its mini-batched form chosen (`formed`), are
    the token path's over the same rows packed, on par against that path in float64 (check 1): the form
    differentiates as the general path does (Titans' linear memory's, row 14199)."""
    module = layer(name)
    valid = jnp.asarray(PADDED)
    by_mask = MixerCall(metadata=AttentionMetadata(coordinates=coordinates(valid=valid)))
    by_tokens = packed(np.where(PADDED, 1, 0).astype(np.int32))
    draw_with_cotangent = with_cotangent(drawn(module), 1448, PADDED)

    def run(memory, call):
        def real(x, params):
            # Each real token's readout; a padding token's is neither path's to state.
            return jnp.where(valid[..., None], memory.apply(params, x, call), 0)

        return jax.jit(with_gradients(real))

    assert_as_exact(formed(run(module, by_mask)), run(module, by_tokens), draw_with_cotangent,
                    f"{name} gradients", seeds=SEEDS[f"{name} gradients"],
                    truth_fn=run(layer(name, dtype=jnp.float64), by_tokens))


@pytest.mark.parametrize("case", memory_matrix.CASES, ids="-".join)
def test_a_mini_batched_memorys_training_step_is_its_general_paths(case):
    """The in-context memories' matrix (tests/memory_matrix.py), its cells on this host: a linear memory's
    readouts and the gradients of its stream and every parameter under a cotangent at its real tokens, over
    whole rows or rows padded left and right (`PADDED`) of one document, on its mini-batched form, its route
    the form's, on par with its general path from that path in float64 (check 1)."""
    memory_matrix.a_memorys_training_step_is_on_par(case)


def linear_residual_memory(bias: bool, epsilon: float, chunk: int, rate: float) -> InContextMemory:
    """One head's linear residual memory over a width of two, its layer norm slow, unprojected queries and
    keys beside projected values, at a constant rate: TTT-Linear's form with its `bias` and Titans' without,
    each of whose calls of one document runs on its mini-batched form."""
    return InContextMemory(network=ResidualMemory(hidden=None, norm=True, bias=bias, epsilon=epsilon),
                           slow=("norm",), project_query=False, project_key=False, output=False, chunk=chunk,
                           learning_rate=Gate(value=rate))


def mini_batched_and_general(module: InContextMemory, params, x: jax.Array) -> tuple[np.ndarray, np.ndarray]:
    """A call of one document on the memory's mini-batched form and on its general path, whose chunk holds
    its steps apart from the state it entered, each chosen (`generation.Choice.MEMORY_FORM`)."""
    from dew.nn.kernels import generation

    with generation.chosen(memory_form="general"):
        general = module.apply(params, x)
    return np.asarray(formed(module.apply)(params, x)), np.asarray(general)


@pytest.mark.parametrize("bias", [True, False], ids=["ttt", "titans"])
def test_a_one_document_memory_keeps_the_steps_below_its_entering_states_last_place(bias):
    """Four tokens of one mini-batch, each stepping a linear memory (TTT-Linear's with its bias, Titans'
    without) whose entries are 2^25 by about 0.98, less than half their last place: the memory holds their
    sum apart from the state the mini-batch entered, as its general path holds a chunk's steps, so the last
    token reads `2^25 -+ 4` and its readout's layer norm `[1, -1]` on its mini-batched form (TTT-Linear's,
    Titans', row 14199) as on its general path (79g's review: the kernels stepped the rounded state token by
    token, every step rounded away, and read `[1, 0]`)."""
    module = linear_residual_memory(bias=bias, epsilon=1e-6, chunk=4, rate=2.0**-10)
    x = jnp.asarray([[[1.0, 0.0]] * 4], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    memory = params["params"]["head_0"]
    memory["down"]["kernel"] = jnp.asarray([[2.0**25, 2.0**25], [0.0, 0.0]], jnp.float32)
    if bias:
        memory["down"]["bias"] = jnp.asarray([2.0**25, 2.0**25], jnp.float32)
    memory["norm"]["scale"] = jnp.ones((2,), jnp.float32)
    params["params"]["v_proj"]["kernel"] = jnp.asarray([[2.0, -1.0], [0.0, 0.0]], jnp.float32)
    for route in mini_batched_and_general(module, params, x):
        assert route[0, -1, 0] > 1.99 and route[0, -1, 1] < -0.99, route[0, -1]


def test_a_residual_memory_built_by_position_reads_its_fields_as_given():
    """`ResidualMemory(None, "gelu", True, dtype)` is a linear memory with its layer norm, its fourth field
    its dtype and its bias at its default (train 1484's review: a bias field ahead of `dtype` took the
    fourth, a None dropping the bias, a bfloat16 computing in float32)."""
    # The fields an earlier memory was given by position: `hidden`, `activation`, `norm` and `dtype`.
    earlier = (None, "gelu", True)
    params = ResidualMemory(*earlier, None).init(jax.random.key(0), jnp.ones((1, 4)))
    assert set(params["params"]["down"]) == {"kernel", "bias"}
    narrow = ResidualMemory(*earlier, jnp.bfloat16)
    x = jnp.ones((1, 4), jnp.bfloat16)
    assert jnp.result_type(narrow.apply(narrow.init(jax.random.key(0), x), x)) == jnp.bfloat16


@pytest.mark.parametrize("name", ["titans", "ttt_linear"])
def test_a_memorys_gradients_under_the_rung_recomputing_its_chunks_are_its_stored_runs(name):
    """Under the rung that recomputes a memory's chunks (`residuals.memory_chunks`: the chunks laid out again
    from the call's own steps and each recomputed from the carry it entered with, row 14639), its output and
    the gradients of its stream and of every parameter, over rows whose last chunk is partial, are on par
    with the same call's without the rung, against the token path over the same rows packed as one
    document in float64 (check 1): the general path's chunks (`titans`) and the mini-batched form's
    (`ttt_linear`, derived onto it). Against the token path itself, the general path's retention bias stood
    inconclusive at these draws with the rung or without it."""
    from dew.nn.residuals import Residual, recomputing

    module, length = layer(name), LENGTH + CHUNK // 2
    init = jax.jit(lambda key: nn.unbox(module.init(key, jnp.zeros((1, length, WIDTH)))))
    by_tokens = packed(np.ones((ROWS, length), np.int32))

    def draw(seed: int):
        rng = np.random.default_rng([14639, seed])
        x, cotangent = (rng.standard_normal((ROWS, length, WIDTH)).astype(np.float32) for _ in range(2))
        return x, jax.tree.map(np.asarray, init(jax.random.key(seed))), cotangent

    def chunked(names: tuple[str, ...]):
        def run(x, params):
            with recomputing(names):
                return module.apply(params, x)
        return jax.jit(with_gradients(run))

    stepped = layer(name, dtype=jnp.float64)
    assert_as_exact(chunked((Residual.MEMORY_CHUNK,)), chunked(()), draw, f"{name} recomputed",
                    seeds=MEMORY_SEEDS,
                    truth_fn=jax.jit(with_gradients(lambda x, params: stepped.apply(params, x, by_tokens))))


@pytest.mark.parametrize("name", ["titans", "ttt_linear", "titans_linear"])
def test_a_memory_recomputes_its_chunks_only_where_its_rung_names_them(name):
    """An in-context memory's training step recomputes each chunk from its carry in the backward only where
    the rung it runs under names its chunks (`residuals.recomputing`, `memory_chunk`: the heaviest
    rung's, `decoder_block.recomputed_inside`); under any other it keeps their values, the step's work its
    forward's and backward's alone (row 6577: recomputed under every rung, a Titans step that fit ran
    31-41% slower), on the general path and the mini-batched kernels alike."""
    from dew.nn.residuals import recomputing

    module = layer(name)
    params = jax.eval_shape(lambda: module.init(jax.random.key(0), jnp.zeros((1, LENGTH, WIDTH))))
    x = jax.ShapeDtypeStruct((ROWS, LENGTH, WIDTH), jnp.float32)

    def flops(names: tuple[str, ...]) -> float:
        def loss(params, x):
            with recomputing(names):
                return jnp.sum(module.apply(params, x, PLAIN_CALL))

        return jax.jit(jax.grad(loss)).lower(params, x).compile().cost_analysis()["flops"]

    assert flops(()) < flops(("memory_chunk",))


