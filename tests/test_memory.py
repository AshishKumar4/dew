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
    CONFIGURATIONS,
    FEATURES,
    GRADIENT_SEEDS,
    HEADS,
    LENGTH,
    MEMORY_SEEDS,
    PADDED,
    ROWS,
    WIDTH,
    applied,
    decode_passes,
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
from dew.nn.memory import Gate, InContextMemory, MLPMemory, Objective, ResidualMemory

SEEDS = {"self-generated gradients": 512, "decoded gated_linear_attention": 32,
         **{f"{name} gradients": seeds for name, seeds in GRADIENT_SEEDS.items()}}
"""The sites' declared seeds where `seeds_for` on armada, each reference compared with itself, sizes them
past `MEMORY_SEEDS`: the self-modifying memory's gradients, every parameter's leaf, at 512, a linear
memory with retention decoding token by token at 32, and the linear memories' gradients over calls of one
document (`GRADIENT_SEEDS`)."""


@pytest.mark.parametrize("name", sorted(CONFIGURATIONS))
def test_a_memory_follows_its_papers_update(name):
    """Each configuration computes its paper's update and readout token by token (`written`), on par
    with that written-out update in float32, against float64 (check 1)."""
    module = layer(name)
    assert_as_exact(applied(module), written(module, dtype=jnp.float32), drawn(module), f"{name} memory",
                    seeds=MEMORY_SEEDS, truth_fn=written(module, dtype=jnp.float64))


def test_yaads_objective_switches_by_the_whole_errors_norm():
    """Miras Eq 16 steps the l2 gradient while the error's norm is within delta and delta times the l1
    gradient past it, over every coordinate alike: an error of (2, 0.1) steps (0.5, 0.5) at delta
    0.5, where each coordinate's Huber would step (0.5, 0.1), and steps the error itself at delta 3."""
    prediction, target = jnp.asarray([2.0, 0.1]), jnp.zeros(2)
    for delta, step in ((0.5, [0.5, 0.5]), (3.0, [2.0, 0.1])):
        gradient = jax.grad(Objective("l2_or_l1", delta=delta))(prediction, target)
        np.testing.assert_array_equal(np.asarray(gradient), np.asarray(step, np.float32))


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


@pytest.mark.check1_shards(seeds=512, per_task=128)
def test_a_self_generated_target_carries_the_outer_gradient():
    """The self-modifying memory trains through its own target: the gradients of its stream and of
    every parameter, the value projection's included, which reaches the output only through the target
    the network makes of each value, are the token-by-token reference's, on par against float64
    (check 1). The inner gradient holds the target fixed; the outer one does not, so the value
    projection's gradient is not zero."""
    module = layer("self_modifying")
    draw_with_cotangent = with_cotangent(drawn(module), 1647)
    run = jax.jit(with_gradients(lambda x, params: module.apply(params, x)))
    assert_as_exact(run, jax.jit(with_gradients(written(module, dtype=jnp.float32))), draw_with_cotangent,
                    "self-generated gradients", seeds=SEEDS["self-generated gradients"],
                    truth_fn=with_gradients(written(module, dtype=jnp.float64)))
    gradient = run(*draw_with_cotangent(0))[2]["params"]["v_proj"]["kernel"]
    assert np.abs(np.asarray(gradient)).max() > 0


@pytest.mark.parametrize("name", ["titans", "self_modifying", "ttt_linear", "titans_linear"])
def test_the_chunk_parallel_memory_is_the_token_by_token_one(name):
    """A row of one document runs chunk by chunk, TTT-Linear's linear memory on its mini-batched kernel
    (`InContextMemory._mini_batch`); the same row as a packed call runs token by token, the definition. The
    two are on par against float64 (check 1)."""
    module = layer(name)
    stepped = applied(module, packed(np.ones((ROWS, LENGTH), np.int32)))
    assert_as_exact(applied(module), stepped, drawn(module), f"{name} chunked", seeds=MEMORY_SEEDS,
                    truth_fn=written(module, dtype=jnp.float64))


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


@pytest.mark.parametrize("name", ["ttt_linear"])
def test_a_mini_batched_memory_under_a_direct_qwix_rule_reaches_its_heads_products(name):
    """A direct Qwix provider's rule on a head's `down` products (`qwix.quantize_model`, a module path
    `head_0/down` and its `dot_general`, quantizing nothing) meets them on a call of one document, which a
    linear residual memory's mini-batched kernel would otherwise take, its products beyond every rule's
    reach: the general path runs, and the provider has no rule unused (train 1484's review: the kernel took
    the call and left the rule unused)."""
    qwix = pytest.importorskip("qwix")

    module = layer(name)
    x, params = drawn(module)(0)
    provider = qwix.QtProvider([qwix.QtRule(module_path=".*head_0/down", op_names=("dot_general",))])
    qwix.quantize_model(module, provider).apply(params, x)
    assert provider.get_unused_rules() == []


@pytest.mark.parametrize("name", ["ttt_linear", "titans_linear"])
def test_a_mini_batched_memory_reads_padded_rows_as_the_token_path_does(name):
    """Rows of one document padded left and right (`PADDED`, a `valid` mask) run on the memory's
    mini-batched form, chosen (`formed`: TTT-Linear's, Titans' linear memory's, rows 1449 and 14199), their
    real tokens compacted and their chunks counted from each row's first real token, and read every real
    token as the token path does over the same rows packed (pads a segment of none), on par against that
    path in float64 (check 1); a padding token's readout is no real token's."""
    module = layer(name)
    valid = jnp.asarray(PADDED)
    by_mask = MixerCall(metadata=AttentionMetadata(coordinates=coordinates(valid=valid)))
    by_tokens = packed(np.where(PADDED, 1, 0).astype(np.int32))

    def real(run):
        return jax.jit(lambda x, params: jnp.where(valid[..., None], run(x, params), 0))

    assert_as_exact(formed(real(applied(module, by_mask))), real(applied(module, by_tokens)), drawn(module),
                    f"{name} padded", seeds=MEMORY_SEEDS,
                    truth_fn=real(applied(layer(name, dtype=jnp.float64), by_tokens)))


@pytest.mark.parametrize("name", [
    "ttt_linear",
    pytest.param("titans_linear", id="titans_linear",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128))])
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


@pytest.mark.mesh(devices=2)
@pytest.mark.check1_shards(seeds=128, per_task=64)
def test_a_mini_batched_memory_with_its_weights_placed_apart_is_as_exact_on_an_explicit_mesh():
    """A TTT-Linear memory of one head on two devices of an Explicit tensor axis, its head's memory split by
    its outputs (`head_0/down/kernel` placed `P(None, 'tensor')`) and its bias whole: over a call of one
    document on its mini-batched form (chosen, `formed`), its output and the gradients of its stream and every
    weight are the unsplit call's, on par against float64 (check 1), where the route joined the memory and its
    bias into one state as they were placed and the concatenation refused their two placements (train 1517's
    review)."""
    from flax import traverse_util
    from jax.sharding import AxisType, NamedSharding, PartitionSpec as P
    from reference_error import as_given

    module = layer("ttt_linear").clone(heads=1)
    mesh = jax.make_mesh((2,), ("tensor",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])

    def run(memory):
        return jax.jit(with_gradients(lambda x, params: memory.apply(params, x)))

    def memory_kernel(path: tuple) -> bool:
        return "head_0" in path and path[-2:] == ("down", "kernel")

    unsplit = formed(run(module))

    @as_given
    def split(x, params, cotangent):
        flat = traverse_util.flatten_dict(params)
        assert sum(map(memory_kernel, flat)) == 1, list(flat)
        whole = NamedSharding(mesh, P())
        with jax.set_mesh(mesh):
            held = traverse_util.unflatten_dict({
                path: jax.device_put(leaf, NamedSharding(mesh, P(None, "tensor")) if memory_kernel(path)
                                     else whole) for path, leaf in flat.items()})
            return jax.device_get(unsplit(jax.device_put(x, whole), held, jax.device_put(cotangent, whole)))

    assert_as_exact(split, unsplit, with_cotangent(drawn(module), 1517),
                    "ttt_linear, its memory split by outputs", seeds=SEEDS["ttt_linear gradients"],
                    truth_fn=run(module.clone(dtype=jnp.float64)))


def test_titans_linear_rate_takes_its_gradient_at_the_scale_the_token_path_does():
    """Titans' linear memory's learned rate takes a finite gradient over a call of one document wherever the
    token path's is finite: one float32 token, the memory at zero, the views `q = k = [1, 0]` and
    `v = [3, -2]`, a rate of `2^-20` and an output cotangent `[2^125, -2^125]`, whose rate's cotangent is
    `2^127`; the l2 objective's coefficient one rides the write, not the rate halved, whose cotangent `2^128`
    overflowed (a head review of its mini-batched kernel)."""
    module = InContextMemory(network=ResidualMemory(hidden=None, norm=True, bias=False, epsilon=1.0),
                             slow=("norm",), project_query=False, project_key=False, output=False,
                             learning_rate=Gate(scale=2.0**-20), chunk=1)
    x = jnp.asarray([[[1.0, 0.0]]], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["v_proj"]["kernel"] = jnp.asarray([[3.0, -2.0], [0.0, 0.0]], jnp.float32)
    params["params"]["head_0"]["norm"]["scale"] = jnp.ones((2,), jnp.float32)
    cotangent = jnp.asarray([[[2.0**125, -(2.0**125)]]], jnp.float32)
    for call in (PLAIN_CALL, packed(np.ones((1, 1), np.int32))):
        _, pullback = jax.vjp(lambda held, call=call: module.apply(held, x, call), params)
        assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(pullback(cotangent)))


@pytest.mark.parametrize("bias", [True, False])
def test_a_mini_batched_memorys_error_takes_its_residual_first(bias):
    """A linear residual memory's inner error is `(k + LN(k W + b) w + c) - v`, its residual first, over a
    call of one document (TTT-Linear's on its mini-batched kernel) as on the token path (a head review): one
    token, the memory at zero, its layer norm's bias `[-2^100, 0]` and epsilon one, `k = [2^100, 1]`,
    `v = [1, 1]`, `q = [1, 0]` and a rate of `2^-100`
    err by `[-1, 0]`, which writes the memory's first row and reads a second coordinate below zero; taken
    against `v - k`, which rounds to `[-2^100, 0]`, the error and the update were zero."""
    module = InContextMemory(network=ResidualMemory(hidden=None, norm=True, bias=bias, epsilon=1.0),
                             slow=("norm",), project_key=False, output=False, chunk=1,
                             learning_rate=Gate(value=2.0**-100))
    x = jnp.asarray([[[2.0**100, 1.0]]], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["q_proj"]["kernel"] = jnp.asarray([[0.0, 0.0], [1.0, 0.0]], jnp.float32)
    params["params"]["v_proj"]["kernel"] = jnp.asarray([[0.0, 0.0], [1.0, 1.0]], jnp.float32)
    params["params"]["head_0"]["norm"]["scale"] = jnp.ones((2,), jnp.float32)
    params["params"]["head_0"]["norm"]["bias"] = jnp.asarray([-(2.0**100), 0.0], jnp.float32)
    for call in (PLAIN_CALL, packed(np.ones((1, 1), np.int32))):
        assert np.asarray(module.apply(params, x, call))[0, 0, 1] < 0


@pytest.mark.parametrize(("epsilon", "memory", "expected"), [(0.0, [[1.0, 0.0], [0.0, 1.0]], [2.0, -1.0]),
                                                           (-0.75, [[1.0, -1.0], [0.0, 0.0]], [3.0, -2.0])],
                         ids=["no epsilon", "a negative epsilon"])
def test_a_mini_batched_memorys_layer_norm_takes_its_epsilon_as_its_general_path_does(epsilon, memory,
                                                                                     expected):
    """A linear residual memory's layer norm takes its epsilon as given (`ResidualMemory(epsilon=...)`) over a
    call of one document (TTT-Linear's on its mini-batched kernel) as on the token path: one token `[1, 0]`
    read at rate zero through the identity, its readout `[1, 0]` at no epsilon normalized to `[1, -1]` and
    output `[2, -1]`; through `[[1, -1], [0, 0]]`, its readout `[1, -1]`, variance one, at `-0.75` to
    `[2, -2]` and `[3, -2]`; where the op's form refused an epsilon at zero or below that the kernel it
    replaced took (the TTT re-queue's review)."""
    module = linear_residual_memory(bias=True, epsilon=epsilon, chunk=1, rate=0.0)
    x = jnp.asarray([[[1.0, 0.0]]], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["head_0"]["down"]["kernel"] = jnp.asarray(memory, jnp.float32)
    params["params"]["head_0"]["norm"]["scale"] = jnp.ones((2,), jnp.float32)
    for call in (PLAIN_CALL, packed(np.ones((1, 1), np.int32))):
        np.testing.assert_array_equal(np.asarray(module.apply(params, x, call))[0, 0], expected)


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


@pytest.mark.parametrize("bias", [True, False])
def test_a_mini_batched_memorys_layer_norm_reads_its_rows_less_their_mean(bias):
    """A linear residual memory's layer norm reads its rows less their mean over a call of one document
    (TTT-Linear's on its mini-batched kernel) as on the token path (`norms.row_shift`, Dew's layer norm's):
    one token whose memory reads `[2^24, 2^24 + 2]` normalizes it, at an epsilon of one, to `[-1, 1] /
    sqrt(2)` on both, its branch symmetric (train 1484's review: the kernel normalized it unshifted, its mean
    rounded to 2^24, to `[0, 2] / sqrt(3)`)."""
    module = linear_residual_memory(bias, 1.0, chunk=1, rate=0.0)
    x = jnp.asarray([[[1.0, 0.0]]], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["head_0"]["down"]["kernel"] = jnp.asarray([[2.0**24, 2.0**24 + 2], [0.0, 0.0]],
                                                               jnp.float32)
    params["params"]["head_0"]["norm"]["scale"] = jnp.ones((2,), jnp.float32)
    for call in (PLAIN_CALL, packed(np.ones((1, 1), np.int32))):
        branch = np.asarray(module.apply(params, x, call))[0, 0] - np.asarray(x)[0, 0]
        assert branch[0] == -branch[1] and branch[1] > 0.5, branch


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


@pytest.mark.parametrize("bias", [True, False], ids=["ttt", "titans"])
def test_a_one_document_memorys_inner_pullback_takes_its_scale_into_its_inverse_root(bias):
    """One token at a zero memory whose error is `2^50` under an epsilon of `2^100` and a norm scale of
    `2^100`: the inner loss's pullback through the layer norm is `2^50 (2^100 / 2^50)`, the scale taken into
    the inverse root as Dew's layer norm (flax's) takes it, so a rate of `2^-100` writes a unit step (to the
    memory's row and, TTT-Linear's, its bias) and the token's readout `[-2, 2]` (Titans' `[-1, 1]`) reads
    `2^51` (`2^50`) on the memory's mini-batched kernel as on its general path (79g's review: the kernel's
    pullback multiplied the error by the scale first, `2^150`, which overflowed)."""
    module = linear_residual_memory(bias=bias, epsilon=2.0**100, chunk=1, rate=2.0**-100)
    x = jnp.asarray([[[1.0, 0.0]]], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["head_0"]["norm"]["scale"] = jnp.full((2,), 2.0**100, jnp.float32)
    params["params"]["v_proj"]["kernel"] = jnp.asarray([[-(2.0**50), 2.0**50], [0.0, 0.0]], jnp.float32)
    for route in mini_batched_and_general(module, params, x):
        assert route[0, 0, 1] == np.float32(2.0**51 if bias else 2.0**50), route[0, 0]


def test_a_one_document_ttt_memory_sums_its_canceling_steps_as_its_general_path_does():
    """Four bias steps of one mini-batch, `[u, -u]` for `u` of `2^24`, `0`, `1` and `-2^24` (unit rate and
    norm scale, epsilon one, zero keys and entering state), summed as TTT-Linear's general path groups a
    chunk's (one associative scan), keep the `1` the fourth cancels around: the last token's bias is
    `[1, -1]` and it reads `[1 + 1/sqrt(2), -1/sqrt(2)]` on the mini-batched kernel as on the general path, as
    in float64 (79g's review: summed left to right, `2^24 + 1` rounded away the `1`, which read `[1, 0]`)."""
    module = InContextMemory(network=ResidualMemory(hidden=None, norm=True, bias=True, epsilon=1.0),
                             slow=("norm",), output=False, chunk=4, learning_rate=Gate(value=1.0))
    steps = np.asarray([2.0**24, 0.0, 1.0, -(2.0**24)], np.float32)
    x = jnp.asarray(np.stack([np.ones(4, np.float32), steps], -1)[None])
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["q_proj"]["kernel"] = jnp.asarray([[1.0, 0.0], [0.0, 0.0]], jnp.float32)
    params["params"]["v_proj"]["kernel"] = jnp.asarray([[0.0, 0.0], [1.0, -1.0]], jnp.float32)
    params["params"]["head_0"]["norm"]["scale"] = jnp.ones((2,), jnp.float32)
    for route in mini_batched_and_general(module, params, x):
        assert route[0, -1, 0] > 1.7 and route[0, -1, 1] < -0.7, route[0, -1]


@pytest.mark.parametrize("bias", [True, False], ids=["ttt", "titans"])
def test_a_mini_batched_memorys_layer_norm_takes_its_scale_into_its_inverse_root(bias):
    """A readout of `[-2^-100, 2^-100]` under an epsilon of 2^100 and a norm scale of 2^100 reads
    `2^-100 2^100 / 2^50 = 2^-50`, its scale folded into the inverse root as Dew's layer norm (flax's) folds
    it, on the memory's mini-batched kernel as on its general path (79g's review: the kernel normalized
    first, `2^-150`, which rounds to zero, and read zero)."""
    module = linear_residual_memory(bias, 2.0**100, chunk=1, rate=0.0)
    x = jnp.asarray([[[1.0, 0.0]]], jnp.float32)
    params = jax.tree.map(jnp.zeros_like, module.init(jax.random.key(0), x))
    params["params"]["head_0"]["down"]["kernel"] = jnp.asarray([[-(2.0**-100), 2.0**-100], [0.0, 0.0]],
                                                               jnp.float32)
    params["params"]["head_0"]["norm"]["scale"] = jnp.full((2,), 2.0**100, jnp.float32)
    for route in mini_batched_and_general(module, params, x):
        assert route[0, 0, 1] == np.float32(2.0**-50)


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


def test_packed_documents_read_as_each_alone():
    """Two documents packed in a row each start from the initial network, their chunks counted from
    their own first token: each reads, bit for bit, as the document alone."""
    module = layer("titans")
    x, params = drawn(module)(0)
    cut = 5
    segments = np.where(np.arange(LENGTH) < cut, 1, 2)[None].repeat(ROWS, 0)
    together = np.asarray(module.apply(params, x, packed(segments)))
    first = np.asarray(module.apply(params, x[:, :cut], packed(np.ones((ROWS, cut), np.int32))))
    second = np.asarray(module.apply(params, x[:, cut:], packed(np.ones((ROWS, LENGTH - cut), np.int32))))
    np.testing.assert_array_equal(together, np.concatenate([first, second], axis=1))


def test_logical_positions_leave_a_documents_chunks_in_place():
    """A memory counts its chunks over each document's real tokens from its first, whatever logical
    positions the call gives (a continuation's or a canvas's origin): a packed row whose positions
    start at 1 reads, bit for bit, as the same row with positions from 0."""
    module = layer("titans")
    x, params = drawn(module)(0)
    segments = np.ones((ROWS, LENGTH), np.int32)
    shifted = np.broadcast_to(np.arange(1, LENGTH + 1, dtype=np.int32), (ROWS, LENGTH))
    np.testing.assert_array_equal(np.asarray(module.apply(params, x, packed(segments, shifted))),
                                  np.asarray(module.apply(params, x, packed(segments))))


@pytest.mark.parametrize("name", ["titans", "cms", "gated_linear_attention", "delta_rule"])
def test_a_decode_continues_the_full_pass(name):
    """A prefill and then one token a call, through the cache, reads each token as the full pass does,
    momentum, chunk boundaries and a level's network as its last scheduled update committed it carried
    across the calls: on par with the full passes, each step's at the width it reads (`decode_passes`),
    against float64 (check 1)."""
    module = layer(name)
    full = decode_passes(module, np.ones((ROWS, LENGTH), np.int32), 6)
    assert_as_exact(decoded(module), full, drawn(module), f"decoded {name} memory",
                    seeds=SEEDS.get(f"decoded {name}", MEMORY_SEEDS),
                    truth_fn=written(module, dtype=jnp.float64))


@pytest.mark.parametrize("name", ["titans", "gated_linear_attention"])
def test_a_cached_prefill_starts_each_packed_document_afresh(name):
    """A cached prefill of packed documents starts each from the initial network, its chunks counted
    from its own first token, and the calls after it continue its last document: a prefill of a
    three-token document and five tokens of the next, then that document's last four one call each,
    reads each token as the full packed passes do, each step's at the width it reads (`decode_passes`), on
    par against float64 (check 1)."""
    module = layer(name)
    decode = MixerCall(decode=True)
    segments = np.where(np.arange(LENGTH) < 3, 1, 2).astype(np.int32)
    prefill = MixerCall(decode=True, metadata=AttentionMetadata(coordinates=coordinates(
        segments=jnp.broadcast_to(jnp.asarray(segments[:8]), (ROWS, 8)), max_segments=2)))

    @jax.jit
    def decoded(x, params):
        _, cache = module.apply(params, x[:, :1], decode, mutable=["cache"])
        read, cache = module.apply({**params, **cache}, x[:, :8], prefill, mutable=["cache"])
        reads = [read]
        for t in range(8, LENGTH):
            token, cache = module.apply({**params, **cache}, x[:, t:t + 1], decode, mutable=["cache"])
            reads.append(token)
        return jnp.concatenate(reads, axis=1)

    full = decode_passes(module, np.broadcast_to(segments, (ROWS, LENGTH)), 8)
    assert_as_exact(decoded, full, drawn(module), f"packed cached {name} memory", seeds=MEMORY_SEEDS,
                    truth_fn=written(module, dtype=jnp.float64, segments=segments))


def test_a_zero_step_reads_the_initial_network():
    """With no step, every token reads the initial network over its query, as that network computes
    it over the queries, on par against float64 (check 1): the update adds exact zeros."""
    module = InContextMemory(network=ResidualMemory(hidden=4 * FEATURES), heads=HEADS,
                             head_features=FEATURES, learning_rate=Gate(value=0.0), output=False,
                             chunk=CHUNK)

    def initial(x, params):
        kernel = params["params"]["q_proj"]["kernel"].astype(x.dtype)
        queries = (x @ kernel).reshape(-1, LENGTH, HEADS, FEATURES)
        network = ResidualMemory(hidden=4 * FEATURES, dtype=x.dtype)
        heads = [network.apply({"params": params["params"][f"head_{h}"]}, queries[:, :, h])
                 for h in range(HEADS)]
        return jnp.stack(heads, axis=2).reshape(-1, LENGTH, HEADS * FEATURES)

    assert_as_exact(applied(module), jax.jit(initial), drawn(module), "zero-step memory", seeds=MEMORY_SEEDS,
                    truth_fn=initial)


def test_a_bfloat16_linear_residual_memory_reads_its_state_rounded_to_its_dtype():
    """A bfloat16 linear residual memory reads its network at bfloat16, its state rounded to it, as the
    general path does, never the mini-batched kernel's float32 (a head review): at no step, a query
    `[1, 0]` over a kernel whose first row `[1 + 2^-9, 1 - 2^-10]` rounds to `[1, 1]` normalizes a zero
    branch, so the token reads its query `[1, 0]` exactly, where that row unrounded normalizes to
    `[0.82, -0.82]`."""
    module = InContextMemory(network=ResidualMemory(hidden=None), slow=("norm",), dtype=jnp.bfloat16,
                             project_query=False, project_key=False, project_value=False, output=False,
                             learning_rate=Gate(value=0.0), chunk=1)
    x = jnp.asarray([[[1.0, 0.0]]], jnp.float32)
    params = module.init(jax.random.key(0), x)
    head = params["params"]["head_0"]
    head["down"]["kernel"] = jnp.asarray([[1 + 2.0**-9, 1 - 2.0**-10], [0.0, 0.0]], jnp.float32)
    head["down"]["bias"] = jnp.zeros((2,), jnp.float32)
    np.testing.assert_array_equal(np.asarray(module.apply(params, x), np.float32),
                                  np.asarray([[[1.0, 0.0]]], np.float32))


def test_an_orthogonalized_step_follows_the_paper_with_muons_iteration():
    """With `orthogonalize`, each matrix of a token's gradient steps as Muon's quintic Newton-Schulz of it
    (Dew's iteration, held to optax's: `optim_support.optax_orthogonalized`, Nested Learning Sec 4.2) and
    its vectors as they are: the layer is the paper's update with that map applied to its gradients, on par
    against float64 (check 1)."""
    from optim_support import optax_orthogonalized

    module = layer("titans").clone(orthogonalize=5)

    def gradient(loss, apply, start, k, target):
        """The paper's gradient with Muon's map on each matrix, in the reference's own precision."""
        g = jax.grad(lambda held: loss(apply(held, k), target))(start)
        return jax.tree.map(lambda leaf: optax_orthogonalized(leaf, 5) if leaf.ndim == 2 else leaf, g)

    assert_as_exact(applied(module), written(module, dtype=jnp.float32, gradient=gradient), drawn(module),
                    "orthogonalized memory", seeds=MEMORY_SEEDS,
                    truth_fn=written(module, dtype=jnp.float64, gradient=gradient))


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

        # The step as JAX states it, before XLA's passes: what the rung recomputes is in its program there.
        return jax.jit(jax.grad(loss)).lower(params, x).cost_analysis()["flops"]

    assert flops(()) < flops(("memory_chunk",))


def test_a_steps_forward_is_read_in_the_control_flow_it_runs_in():
    """The bytes a step's forward made (`LiveSet.forward_bytes`) are those whose first scope under the step
    and the control flow it runs in is a `jvp(`, a replayed window's forward inside its conditional and
    loop among them (row 12884: a decision step's replay held 6,971 MiB there, which the climb read as no
    forward's), and never a backward's (`transpose(`)."""
    from dew.training.memory import LiveSet

    replayed = "jit(step)/cond/branch_1_fun/while/body"
    live = LiveSet(0, 0, ((100, f"{replayed}/jvp(Model)/dot_general", ()),
                          (50, f"{replayed}/transpose(jvp(Model))/dot_general", ()),
                          (30, "jit(step)/jvp(Model)/tanh", ()),
                          (7, "jit(step)/convert_element_type", ())))
    assert live.forward_bytes(lambda op_name, names: True) == 130


def test_a_host_placed_array_holds_none_of_its_devices_memory():
    """The bytes a step's arguments hold where they lie (`resident_on`), which its compile's limit gives
    back, are those in each device's own memory: an array placed in its host's pinned memory
    (`Layout(host=...)`'s banks) holds none (row 12883: counted, a host-offloaded run's limit gave back bytes
    its device never held)."""
    from dew.training.memory import resident_on

    device = jax.devices()[0]
    host = jax.sharding.make_single_device_sharding(device, memory_kind="pinned_host")
    on_device = jax.device_put(jnp.ones((64,), jnp.float32), device)
    on_host = jax.device_put(jnp.ones((256,), jnp.float32), host)
    assert resident_on({"device": on_device, "host": on_host}) == {device: on_device.nbytes}
