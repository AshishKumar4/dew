"""The fusion search (docs/design/algebra.md §2, `dew.algebra.fusion`): products and their elementwise
neighbours fused into the GEMM template's prologue and epilogue where its price wins; every program computes
what it does as written, gradients too."""

import contextlib
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import lowers
from jax.sharding import PartitionSpec as P

from dew import _facts, algebra
from dew.nn.kernels import generation
from dew.nn.numerics import Numerics


def test_a_context_registered_while_the_collectors_are_read_leaves_each_read_whole():
    """A module registering its collecting context (`_cache.collecting`, on its first import) while another
    thread reads the collectors, here a context whose read registers one: a held trace's key
    (`collectors_key`), its stated collections (`collecting_as_stated`) and its collections apart
    (`collected_apart`) each read the contexts registered when they began, where a loop over the registry
    itself raised that it changed size (a compile-ahead test's choice context, `fusion.choice_context`)."""
    import contextvars

    from dew import _cache

    class Registering:
        """A collecting context holding a collection while the test reads, whose read registers another
        context (one collecting nothing), as an import in another thread does."""

        def __init__(self):
            self.held: list | None = []

        @property
        def value(self):
            if self.held is not None:
                named = f"registered-{len(_cache.COLLECTING)}"
                _cache.collecting(contextvars.ContextVar(named, default=None))
            return self.held

        @contextlib.contextmanager
        def __call__(self, value):
            yield

    registering = _cache.collecting(Registering())
    try:
        assert registering in _cache.collectors_key()
        with _cache.collecting_as_stated():
            pass
        with _cache.collected_apart() as found:
            pass
        assert [context for context, _ in found] == [registering], found
    finally:
        registering.held = None

def draw(seed: int = 7):
    """Host integer examples with exact products and fp32 sums above 256 (rows 10096
    on: a JAX draw ran on a prepare's compile-only device)."""
    rng = np.random.default_rng(seed)
    return (rng.integers(-7, 8, (256, 512)).astype(jnp.bfloat16),
            rng.integers(-7, 8, (512, 256)).astype(jnp.bfloat16),
            rng.integers(-3, 4, (256,)).astype(jnp.bfloat16),
            rng.integers(-3, 4, (256, 256)).astype(jnp.bfloat16))


def ran(fn, label: str, *operands):
    """`fn` jitted over host arrays, as a GPU tier part prepares it ahead; outside a part, run as it is."""
    from reference_error import ahead_arm

    return ahead_arm(jax.jit(fn), label)(*operands)


def assert_gradients(label, candidate, reference, draw, *, truth=None):
    """Compare every output and pulled operand with an independent widened program."""
    from reference_error import assert_as_exact, with_gradients

    def wide(*xs):
        return reference(*(x.astype(jnp.float64) for x in xs))

    assert_as_exact(jax.jit(with_gradients(candidate)), jax.jit(with_gradients(reference)), draw,
                    label, seeds=8, truth_fn=with_gradients(truth or wide))


def biased(x, w, bias, other):
    """A projection, its bias and a scale after it."""
    del other
    return (x @ w + bias) * jnp.bfloat16(2)


def mapped_biased(x, w, bias, other):
    """`biased` within a checked manual body (a `shard_map`'s): its bias and its scale values the body marks
    varying (`pvary`), the scale a value of no shape the launch's epilogue reads beside its tiles."""
    mesh = jax.make_mesh((1,), ("data",), axis_types=(jax.sharding.AxisType.Auto,))
    specs = (P("data"), P(), P(), P())
    return jax.shard_map(biased, mesh=mesh, in_specs=specs, out_specs=P("data"))(x, w, bias, other)


def escaping(x, w, bias, other):
    """A projection whose product is read after its consumers too."""
    del other
    product = x @ w
    return product + bias, product


def widened(x, w, bias, other):
    """A projection rounded to bf16, then widened and added to in float32."""
    del other
    return (x @ w).astype(jnp.float32) + bias.astype(jnp.float32)


def chained(x, w, bias, other):
    """A projection whose consumer feeds a second projection, its own consumer after it."""
    hidden = jnp.maximum(x @ w + bias, jnp.bfloat16(0))
    return hidden @ other - bias


def gated(x, w, bias, other):
    """A float32 projection through Dew's one logistic, rounded to bf16: a sigmoid gate."""
    from dew.nn import activations

    del bias, other
    product = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
    return activations.logistic(product / jnp.float32(64)).astype(jnp.bfloat16)


def row_summed(x, w, bias, other):
    """A projection, its bias and a ReLU after it, each row's total over its columns in fp32: the sum the
    launch takes as its blocks' partials (`fused_gemm.Summing`)."""
    del other
    return jnp.sum(jnp.maximum(x @ w + bias, jnp.bfloat16(0)), axis=-1, dtype=jnp.float32)


def self_gated_streams(x, w, bias, other):
    """A product's four streams each gated by its own logistic, summed: the streams it reads beside the gates
    are the product laid out again, the launch's own value, which no epilogue reads as a side, so the read is
    no narrowed launch's (`fusion._narrowed`)."""
    del bias, other
    product = x @ w
    return jnp.sum(jax.nn.sigmoid(product).reshape(256, 4, 64) * product.reshape(256, 4, 64), axis=1)


def bare(x, w, bias, other):
    """A projection alone, nothing after it."""
    del bias, other
    return x @ w


def kernel_gradient(x, w, bias, other):
    """A kernel gradient's product, xᵀ @ dy: the rows contracted, widened to its fp32 master's dtype."""
    del w, bias
    return (x.T @ other).astype(jnp.float32)


SIZES = (96, 160)
"""Two groups' rows of `draw`'s 256."""


def grouped(x, w, bias, other):
    """Each group's rows times its matrix (`lax.ragged_dot`, an MoE's experts), a bias after it."""
    del other
    return jax.lax.ragged_dot(x, jnp.stack([w, -w]), jnp.asarray(SIZES, jnp.int32)) + bias


def grouped_kernel_gradient(x, w, bias, other):
    """Each group's rows of x contracted with its rows of dy: the grouped kernel gradient's form, widened to
    its fp32 master's dtype."""
    del w, bias
    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((0,), (0,)), ((), ())),
                                               lhs_ragged_dimensions=[0], rhs_group_dimensions=[])
    return jax.lax.ragged_dot_general(x, other, jnp.asarray(SIZES, jnp.int32), numbers).astype(jnp.float32)


def scaled_by_its_first_bias(x, w, bias, other):
    """A projection times a scalar read from its bias: an epilogue the template refuses (row 8996)."""
    del other
    return (x @ w) * bias[0]


def formed_and_added_back(x, w, bias, other):
    """Rows formed before a square projection, its product scaled after and the rows added back (row 8996)."""
    del x, w
    rows = other * jnp.bfloat16(2)
    return (rows @ other) * bias[0] + rows


def formed_and_returned(x, w, bias, other):
    """Rows formed before a projection and returned beside it, its product scaled after (row 8996)."""
    del other
    rows = x * jnp.bfloat16(2)
    return (rows @ w) * bias[0], rows


LAYERS = [biased, mapped_biased, escaping, widened, chained, gated, row_summed, self_gated_streams, bare,
          kernel_gradient, grouped, grouped_kernel_gradient, scaled_by_its_first_bias, formed_and_added_back,
          formed_and_returned]


def _compare(layer, *operands, kernels=True):
    """Run the same exact example through the pass and through ordinary JAX."""
    with generation.routes() as routes:
        got = ran(algebra.rewritten(layer, kernels=kernels), f"{layer.__name__} under the pass", *operands)
    assert_equal(got, ran(layer, f"{layer.__name__} as written", *operands))
    return routes


def assert_equal(got, expected):
    for value, reference in zip(jax.tree.leaves(got), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(value, np.float32), np.asarray(reference, np.float32))


ARMS = [pytest.param(name, {}, marks=lowers(name), id=name) for name in ("sm90", "sm80")]
"""An H100's and an A100's selectors, each where this process lowers its generation's Mosaic kernels
(`lowers`)."""


def test_a_program_writing_a_ref_inside_a_nested_body_computes_as_written():
    """A program writing a ref in a nested body around the pass's anchors computes as written, bitwise."""
    def written(x):
        out = jax.new_ref(jnp.zeros_like(x))

        def anchored():
            out[...] = jnp.exp(x) + jax.lax.rsqrt(jnp.abs(x) + 1) + jax.nn.sigmoid(x)

        jax.lax.cond(jnp.all(jnp.isfinite(x)), anchored, lambda: None)
        return jax.freeze(out) * 2

    x = np.random.default_rng(4783).standard_normal((4, 8)).astype(np.float32)
    with generation.assumed("sm90"):
        _compare(written, x)


@pytest.mark.parametrize("layer", LAYERS, ids=lambda layer: layer.__name__)
@pytest.mark.parametrize(("generation_name", "named"), ARMS)
def test_a_layer_under_the_pass_computes_what_it_does_as_written(layer, generation_name, named):
    """Each layer under the pass computes what it does as written, bitwise, in each arm (`ARMS`)."""
    with generation.assumed(generation_name), generation.chosen(**named):
        _compare(layer, *draw())


def _normalized(x, scale):
    """An RMSNorm's rows of `x`, widened, by their inverse root mean square and `scale`, cast back."""
    wide = x.astype(jnp.promote_types(x.dtype, jnp.float32))
    inverse = jax.lax.rsqrt(jnp.mean(jnp.square(wide), axis=-1, keepdims=True) + 1e-6)
    return (wide * inverse * scale.astype(wide.dtype)).astype(x.dtype)


def normed(x, w):
    """An RMSNorm's rows projected: the normalization the projection's prologue."""
    return _normalized(x, w[:, 0]) @ w


def narrowed_product(x, w):
    """A product of bf16 operands into float32 sums, narrowed to bf16 by its one reader."""
    return jnp.einsum("rk,ck->rc", x, w, preferred_element_type=jnp.float32).astype(jnp.bfloat16)


def batch_summed_product(x, y):
    """A batched product of bf16 operands into float32 sums, summed over its batch and narrowed to bf16 (a
    transposed batched product's weight gradient)."""
    return jnp.einsum("brk,brc->bkc", x, y, preferred_element_type=jnp.float32).sum(0).astype(jnp.bfloat16)


@pytest.mark.parametrize(("layer", "truth", "sizes", "salt"), [
    (narrowed_product, lambda x, w: jnp.einsum("rk,ck->rc", x, w), ((64, 96), (48, 96)), 17001),
    (batch_summed_product, lambda x, y: jnp.einsum("brk,brc->kc", x, y), ((2, 64, 32), (2, 64, 48)), 17002)],
    ids=["narrowed", "batch summed"])
def test_a_product_xla_runs_takes_its_one_readers_batch_sum_and_narrowing(layer, truth, sizes, salt):
    """A product the pass leaves to XLA, its float32 sums of bf16 operands read by one sum over its batch
    dimension and one narrowing to bf16 (each XLA's kernel of its own beside a cuBLAS call, the custom-call
    boundaries' census), is written at the compile point as one JAX dot: the batch dimension contracted in it
    and its result stored in bf16 from its own preset's float32 sums (`programs.own_preset`); it holds check 1
    against the program as written."""
    from contract_support import normal_drawn
    from jax.extend.core import jaxpr_as_fun
    from reference_error import assert_as_exact

    program = algebra.rewritten_program(jax.make_jaxpr(layer)(*(
        jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in sizes)))
    assert _dot_stages(program) == [("dot_general", "bfloat16")], _dot_stages(program)

    rewritten = jaxpr_as_fun(program)

    def wide(*operands):
        return truth(*(each.astype(jnp.float64) for each in operands))

    assert_as_exact(jax.jit(lambda *operands: rewritten(*operands)[0]), jax.jit(layer),
                    normal_drawn(salt, *sizes, dtype=jnp.bfloat16),
                    f"{layer.__name__} under the pass", seeds=8, truth_fn=wide)


def _dot_stages(program) -> list[tuple[str, str]]:
    """Each product, sum and convert `program` runs, with the dtype it makes, in order."""
    from dew.algebra.forms import aval
    from dew.nn.programs import equations

    return [(equation.primitive.name, str(aval(equation.outvars[0]).dtype))
            for equation in equations(program.jaxpr)
            if equation.primitive in (jax.lax.dot_general_p, jax.lax.reduce_sum_p,
                                      jax.lax.convert_element_type_p)]


def test_a_narrowed_products_tangent_past_the_pass_rounds_its_sum_once():
    """A narrowed product rewritten as it traces (`algebra.rewritten`: a JVP outside it differentiates the
    rewritten program) keeps its float32 sums and their one rounding: its tangent's two products are summed
    in float32 and rounded once, 1.015625 x 1.046875 - 1.0625 = 3/4096, where each product rounded to bf16
    first sums to zero."""
    x, w = (jnp.zeros((2, 2), jnp.bfloat16).at[0, 0].set(value) for value in (1.0, 1.046875))
    dx, dw = (jnp.zeros((2, 2), jnp.bfloat16).at[0, 0].set(value) for value in (1.015625, -1.0625))
    _, tangent = jax.jvp(algebra.rewritten(narrowed_product, kernels=True), (x, w), (dx, dw))
    assert float(tangent[0, 0]) == 3 / 4096, tangent


@pytest.mark.parametrize("kept", ["accurate forms", "explicit batch"])
def test_a_batch_summed_products_sum_is_contracted_by_the_runs_forms_and_placement(kept):
    """A batch-summed product at the compile point (`algebra.rewritten_program`) keeps its batch sum as
    written under the accurate forms, which reorder no sums (docs/design/algebra.md §1.4); its batch split on
    an Explicit mesh's axis on both operands, the batch contracted in its dot lands its sums where the sum
    placed them (JAX asks a split contraction's placement), its type the program's own."""
    from jax.sharding import AbstractMesh, AxisType, NamedSharding

    if kept == "accurate forms":
        shapes = tuple(jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in ((2, 64, 32), (2, 64, 48)))
        with generation.run_precision(Numerics(forms="accurate")):
            program = algebra.rewritten_program(jax.make_jaxpr(batch_summed_product)(*shapes))
        assert ("reduce_sum", "float32") in _dot_stages(program), _dot_stages(program)
        return
    mesh = AbstractMesh((2,), ("data",), axis_types=(AxisType.Explicit,))
    placed = NamedSharding(mesh, P("data", None, None))
    shapes = (jax.ShapeDtypeStruct((2, 64, 32), jnp.bfloat16, sharding=placed),
              jax.ShapeDtypeStruct((2, 64, 48), jnp.bfloat16, sharding=placed))
    with jax.sharding.use_abstract_mesh(mesh):
        written = jax.make_jaxpr(batch_summed_product)(*shapes)
        program = algebra.rewritten_program(written)
    assert not [stage for stage in _dot_stages(program) if stage[0] == "reduce_sum"], _dot_stages(program)
    assert program.out_avals == written.out_avals, (program.out_avals, written.out_avals)


def momentum_updates(rate, *leaves):
    """An optimizer's update of three leaves written a leaf at a time, as `jax.tree.map` writes it: each
    leaf's moment decayed and its gradient added, its parameter moved against the moment by the rate every
    leaf reads, the step shrunk where the moment is large."""
    def updated(parameter, moment, gradient):
        moment = 0.9 * moment + gradient
        return parameter - rate * moment / (1.0 + jnp.abs(moment)), moment

    return [made for at in range(0, len(leaves), 3) for made in updated(*leaves[at:at + 3])]


def placed_momentum_updates(rate, *leaves):
    """`momentum_updates` of leaves an FSDP mesh splits along their first axis, each gradient placed as its
    parameter is, as a step places it (`transaction.placed_as`)."""
    from jax.sharding import PartitionSpec

    from dew.nn.sharding import constrained

    return momentum_updates(rate, *(constrained(each, PartitionSpec("fsdp")) if at % 3 == 2 else each
                                    for at, each in enumerate(leaves)))


def leaf_launches(jaxpr, within=False):
    """Each leaf-maps launch `jaxpr` runs (`leaves.leaf_maps`), at any depth: whether within a `shard_map`,
    and how many of its outputs it writes in place of its operands."""
    from jax.extend.core import jaxprs_in_params

    from dew.nn.programs import NATIVE_KERNELS

    for equation in jaxpr.eqns:
        named = equation.params.get("name_and_src_info", equation.params.get("name", ""))
        if equation.primitive in NATIVE_KERNELS and "leaf_maps" in str(named):
            yield within, len(equation.params.get("input_output_aliases", ()))
        for body in jaxprs_in_params(equation.params):
            yield from leaf_launches(body, within or equation.primitive.name == "shard_map")


@lowers("sm90")
@pytest.mark.parametrize("devices", [1, pytest.param(8, marks=pytest.mark.mesh(devices=8))],
                         ids=["one device", "fsdp"])
def test_an_updates_maps_alike_over_its_leaves_run_as_one_launch(devices):
    """An update written a leaf at a time runs on H100s as one launch over its leaves (`rows.leaves`), a leaf
    of whole chunks and two with a tail among them, no map left to XLA, and holds check 1 against the update
    as written: on one device (`momentum_updates`), and on each of an FSDP mesh's eight over its own shards
    of every leaf (`placed_momentum_updates`, the launch within `manual_map`, each map placed as its
    gradient), each map's outputs written in place of the arrays it reads last; and the same maps in a
    program returning their old leaves too as one launch at its end, holding only what it returns."""
    from contract_support import normal_drawn
    from reference_error import assert_as_exact

    from dew.nn.programs import entrywise

    update = momentum_updates if devices == 1 else placed_momentum_updates
    sizes = ((), *[(8192,)] * 3, *[(64, 104)] * 3, *[(8, 7, 50)] * 3)
    placed = (jax.set_mesh(jax.make_mesh((devices,), ("fsdp",), axis_types=(jax.sharding.AxisType.Auto,)))
              if devices > 1 else contextlib.nullcontext())
    shapes = [jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes]

    def kept(*leaves):
        return update(*leaves), leaves

    with placed, generation.assumed("sm90"):
        # The same maps in a program returning their old leaves too, rewritten first: its launch writes over
        # none of them (over a placed gradient alone, a value the program makes for the maps), which the
        # update's own launch does not inherit.
        held = jax.make_jaxpr(algebra.rewritten(kept, kernels=True))(*shapes)
        rewritten = algebra.rewritten(update, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(update), normal_drawn(16803, *sizes),
                        f"{update.__name__} under the pass", seeds=8)
        program = jax.make_jaxpr(rewritten)(*shapes)
    assert not [each for each in program.jaxpr.eqns if entrywise(each.primitive)], program
    # Each map's new parameter and moment written over its old ones: no second copy of the state.
    assert list(leaf_launches(held.jaxpr)) == [(devices > 1, 3 if devices > 1 else 0)], held
    assert list(leaf_launches(program.jaxpr)) == [(devices > 1, 6)], program


@lowers("sm90")
def test_an_updates_leaves_past_one_launchs_parameters_run_as_the_fewest_launches_holding_them():
    """An update over more leaves than one launch's parameters hold (`leaves.LAUNCH_PARAMETER_BYTES`, CUDA's
    kernel parameter space, which ptxas enforces: a step's update of a 40-layer MoE's leaves under expert and
    data parallelism) runs on H100s as the fewest launches of as many leaves each whose pointers it holds,
    no map left to XLA: the program the pass writes, which ptxas compiles where it holds no launch past
    them (the update's arithmetic each leaf's own, held by check 1 in its one-launch witness,
    `test_an_updates_maps_alike_over_its_leaves_run_as_one_launch`; a CPU's interpreter compiles a launch of
    hundreds of leaves past a task's half hour: 60 leaves in 10 s, 829 in none of 1,700)."""
    from dew.nn.programs import NATIVE_KERNELS, entrywise, equations

    # CUDA's kernel parameter space (12.1 on: 32,764 bytes) of eight-byte pointers, each leaf's three arrays
    # and two outputs a pointer each: ten leaves past what one launch holds, its own pointers aside.
    bound = 32764 // 8
    sizes = ((), *[(16,)] * 3 * (bound // 5 + 10))
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(momentum_updates, kernels=True)
        program = jax.make_jaxpr(rewritten)(*(jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes))
    assert not [each for each in program.jaxpr.eqns if entrywise(each.primitive)]
    # Each launch's pointers its arrays and outputs and Triton's two: two launches, a leaf apart at most.
    pointers = [len(each.invars) + len(each.outvars) + 2 for each in equations(program.jaxpr)
                if each.primitive in NATIVE_KERNELS
                and "leaf_maps" in str(each.params.get("name_and_src_info", each.params.get("name", "")))]
    assert len(pointers) == 2 and max(pointers) - min(pointers) <= 5 and max(pointers) <= bound, pointers


def guarded_momentum_updates(rate, finite, *leaves, chosen=None):
    """`momentum_updates` each of whose new parameters and moments a step keeps only where it was `finite`,
    else the old one, leaf by leaf (`jnp.where`, a jit of JAX's own, as `transaction` keeps a step's
    state), by `chosen` where given."""
    def kept(new, old):
        return jnp.where(finite, new, old)

    return [(chosen or kept)(new, old) for at in range(0, len(leaves), 3)
            for new, old in zip(momentum_updates(rate, *leaves[at:at + 3]), (leaves[at], leaves[at + 1]),
                                strict=True)]


@lowers("sm90")
@pytest.mark.parametrize("placed", [False, True], ids=["plain", "placed"])
def test_an_updates_maps_kept_where_finite_open_the_choice_a_plain_call_makes(placed):
    """An update whose new parameters and moments a step keeps only where it was finite
    (`guarded_momentum_updates`: `jnp.where` of a flag, a jit of JAX's own) runs on H100s as one launch
    over its leaves, the choice opened within each leaf's map (`fusion.plain_call`) and the flag read as a
    word beside each leaf, each output written in place of an array its map reads last, two a leaf, and
    holds check 1 against the update as written; where the choice is a call stating its own placement (a
    jit's `out_shardings`), it stays outside each map, reading the old leaves past it, so no launch can
    write over them and the maps stay XLA's."""
    from contract_support import normal_draw
    from reference_error import assert_as_exact

    sizes = ((), (), *[(8192,)] * 3, *[(64, 104)] * 3, *[(8, 7, 50)] * 3)
    shapes = [jax.ShapeDtypeStruct((), jnp.float32), jax.ShapeDtypeStruct((), jnp.bool_),
              *(jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes[2:])]
    choice = jax.jit(lambda new, old, finite: jnp.where(finite, new, old),
                     out_shardings=jax.sharding.make_single_device_sharding(jax.devices()[0]))

    def update(rate, finite, *leaves):
        def placed_choice(new, old):
            return choice(new, old, finite)

        return guarded_momentum_updates(rate, finite, *leaves, chosen=placed_choice if placed else None)

    def draw(seed):
        rate, *leaves = normal_draw([16803, seed], (), *sizes[2:])
        return rate, jnp.asarray(seed % 2 == 0), *leaves

    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(update, kernels=True)
        if not placed:
            assert_as_exact(jax.jit(rewritten), jax.jit(update), draw, "an update kept where finite", seeds=8)
        program = jax.make_jaxpr(rewritten)(*shapes)
    assert list(leaf_launches(program.jaxpr)) == ([] if placed else [(False, 6)]), program


@lowers("sm90")
@pytest.mark.parametrize("barred", ["nothing", "its flag", "its state"])
def test_a_steps_guards_over_state_a_barrier_holds_stay_xlas(barred):
    """A step's guards keeping each leaf's new value where the step was finite and taken, else its old one
    (`jnp.where` twice, jits of JAX's own): over new values the maps make (each leaf doubled), one launch
    writes each in place of its leaf, its flag through an optimization barrier or not (a scalar, no leaf's
    state); over new values a barrier holds (`jax.lax.optimization_barrier`, as a step updating in its
    backward holds its state), no map reads them (`leaves._leaf_map`), and XLA's fusions read each leaf's
    where the barrier leaves it."""
    sizes = ((8192,), (64, 104), (8, 7, 50))

    def guarded(finite, taken, *leaves):
        made = [leaf * 2.0 for leaf in leaves]
        made = jax.lax.optimization_barrier(made) if barred == "its state" else made
        finite = jax.lax.optimization_barrier(finite) if barred == "its flag" else finite
        return [jnp.where(taken, jnp.where(finite, new, leaf), leaf) for new, leaf in zip(made, leaves,
                                                                                          strict=True)]

    flag = jax.ShapeDtypeStruct((), jnp.bool_)
    with generation.assumed("sm90"):
        program = jax.make_jaxpr(algebra.rewritten(guarded, kernels=True))(
            flag, flag, *(jax.ShapeDtypeStruct(size, jnp.float32) for size in sizes))
    assert list(leaf_launches(program.jaxpr)) == ([] if barred == "its state" else [(False, 3)]), program


@lowers("sm90")
def test_a_steps_adamw_update_kept_where_finite_runs_as_one_launch_written_in_place():
    """A step's AdamW update (`dew.optim.AdamW` as `OptimConfig` builds it, its gradients clipped by their
    global norm) of three leaves, each new parameter and moment kept only where the step was finite
    (`jnp.where` of a flag, a jit of JAX's own, as `transaction` keeps a step's state), runs on H100s as
    one launch over its leaves, the choice opened within each leaf's map: each old parameter and moment
    dies within it, so its three outputs are written in place of arrays it reads last; and holds check 1
    against the update as written."""
    import optax
    from contract_support import normal_draw
    from reference_error import assert_as_exact

    from dew.optim import AdamW, OptimConfig
    from dew.training.transaction import optimizer_update

    optimizer = OptimConfig(optimizer=AdamW(), lr=1e-3).build(None)
    params = {name: jax.ShapeDtypeStruct(size, jnp.float32)
              for name, size in {"a": (128, 64), "b": (64, 104), "c": (8, 7, 50)}.items()}
    leaves, tree = jax.tree.flatten((params, params, jax.eval_shape(optimizer.init, params)))

    def update(finite, *flat):
        params, gradients, state = jax.tree.unflatten(tree, flat)
        updates, moved = optimizer_update(optimizer, gradients, state, params)
        return jax.tree.leaves(jax.tree.map(lambda new, old: jnp.where(finite, new, old),
                                            (optax.apply_updates(params, updates), moved), (params, state)))

    def draw(seed):
        # Parameters, gradients and moments drawn (a second moment's magnitude), each count a step's.
        floats = iter(normal_draw([16803, seed], *(leaf.shape for leaf in leaves
                                                   if jnp.issubdtype(leaf.dtype, jnp.floating))))
        drawn = [jnp.abs(next(floats)) if jnp.issubdtype(leaf.dtype, jnp.floating)
                 else jnp.full(leaf.shape, seed + 1, leaf.dtype) for leaf in leaves]
        return jnp.asarray(seed % 2 == 0), *drawn

    shapes = [jax.ShapeDtypeStruct((), jnp.bool_), *leaves]
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(update, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(update), draw, "AdamW kept where finite", seeds=8)
        program = jax.make_jaxpr(rewritten)(*shapes)
    assert list(leaf_launches(program.jaxpr)) == [(False, 3 * len(params))], program


def crossed_maps(first, second, shared=None):
    """Two maps alike over leaves a 2x2 mesh splits, each placed by its own constrained operand, `first`'s
    placement then `second`'s; both reading `shared` where given (one operand of their launch)."""
    from dew.nn.sharding import constrained

    def maps(x, y, u, v):
        u, v = constrained(u, first), constrained(v, second)
        return (x + u) * u, ((x if shared else y) + v) * v

    return maps


@lowers("sm90")
@pytest.mark.mesh(devices=4)
def test_maps_alike_placed_two_ways_each_read_their_own_shards():
    """Maps alike whose constraints place them two ways on a 2x2 mesh run as one launch reading each map's
    own placement: sharing an operand, the launch reads it at each map's placement (an operand at each) and
    computes as written; reading none, at each placement the same maps take, whichever they took first in
    the process (the written call's identity holds its placements)."""
    from contract_support import normal_drawn
    from jax.sharding import PartitionSpec
    from reference_error import assert_as_exact

    from dew.nn import programs

    rows, columns = PartitionSpec("fsdp", "tp"), PartitionSpec("tp", "fsdp")
    shapes = [jax.ShapeDtypeStruct((64, 64), jnp.float32)] * 4
    mesh = jax.make_mesh((2, 2), ("fsdp", "tp"), axis_types=(jax.sharding.AxisType.Auto,) * 2)

    def mapped_specs(maps):
        # The placements the launch's map reads its arrays at (its whole operands aside).
        program = jax.make_jaxpr(algebra.rewritten(maps, kernels=True))(*shapes)
        return {each for equation in programs.equations(program.jaxpr)
                if equation.primitive.name == "shard_map"
                for each in equation.params["in_specs"] if each != PartitionSpec()}

    with jax.set_mesh(mesh), generation.assumed("sm90"):
        crossed = crossed_maps(rows, columns, shared=True)
        drawn = normal_drawn(16805, *(each.shape for each in shapes))
        assert_as_exact(jax.jit(algebra.rewritten(crossed, kernels=True)), jax.jit(crossed), drawn,
                        "maps sharing an operand placed two ways", seeds=8)
        placed = [mapped_specs(maps)
                  for maps in (crossed, crossed_maps(rows, rows), crossed_maps(columns, columns))]
    assert placed == [{rows, columns}, {rows}, {columns}], placed


def own_rate_steps(*leaves):
    """Leaves each stepped by its own bf16 rate, as a per-parameter learning rate steps them: a scalar each
    leaf reads its own of."""
    return [parameter - rate * gradient
            for parameter, gradient, rate in zip(leaves[0::3], leaves[1::3], leaves[2::3], strict=True)]


def own_offset_steps(*leaves):
    """Integer states each moved by its own int32 offset and doubled: a 32-bit scalar each leaf reads its
    own of, which no fp32 holds past 2^24."""
    return [(state + offset) * 2 for state, offset in zip(leaves[0::2], leaves[1::2], strict=True)]


@lowers("sm90")
def test_maps_alike_reading_their_own_scalars_run_as_one_launch():
    """Leaves stepped each by a scalar of its own run on an H100 as one launch over them, each scalar carried
    beside its leaf as a 32-bit word and restored bit for bit: bf16 rates (`own_rate_steps`) at check 1,
    int32 offsets (`own_offset_steps`) exactly, their words a normal float past 2^24, a NaN and a denormal."""
    from contract_support import normal_drawn
    from kernel_outputs import launched_outputs
    from reference_error import assert_as_exact

    shapes = ((8192,), (64, 104), (8, 7, 50))
    sizes = [size for shape in shapes for size in (shape, shape, ())]
    drawn = normal_drawn(16806, *sizes, dtype=jnp.bfloat16)
    rng = np.random.default_rng(16807)
    # Offsets whose words are a normal float past 2^24, a NaN and a denormal: each carried bit for bit.
    offsets = [2**29 + int(rng.integers(1, 2**20)), -int(rng.integers(1, 2**20)), int(rng.integers(1, 2**20))]
    integers = [part for shape, offset in zip(shapes, offsets, strict=True)
                for part in (jnp.asarray(rng.integers(-2**20, 2**20, shape), jnp.int32), jnp.int32(offset))]
    with generation.assumed("sm90"):
        rewritten = algebra.rewritten(own_rate_steps, kernels=True)
        assert_as_exact(jax.jit(rewritten), jax.jit(own_rate_steps), drawn, "own-rate steps under the pass",
                        seeds=8)
        launches = [label for label, _ in launched_outputs(rewritten, *drawn(0))]
        moved = algebra.rewritten(own_offset_steps, kernels=True)
        stepped = jax.jit(own_offset_steps)(*integers)
        for made, written in zip(jax.jit(moved)(*integers), stepped, strict=True):
            np.testing.assert_array_equal(made, written)
        launches += [label for label, _ in launched_outputs(moved, *integers)]
    assert len(launches) == 2 and all("leaf_maps" in label for label in launches), launches


def test_a_gated_product_of_no_product_stays_its_region():
    """A model's SwiGLU over input projections stays its region and computes as written, bit for bit."""
    from dew.nn import activations, derivative_kinds

    product = activations.gated_product("swiglu")
    gate, up = (np.random.default_rng(seed).standard_normal((256, 256)).astype(jnp.bfloat16)
                for seed in (1, 2))
    with generation.assumed("sm90"):
        traced = jax.jit(algebra.rewritten(product, kernels=True)).trace(gate, up)
        assert [equation for equation in traced.jaxpr.jaxpr.eqns
                if isinstance(equation.params.get("kind"), derivative_kinds.Activation)]
    _compare(product, gate, up)


RESTARTED = """
import json, sys
import jax
from dew import algebra
from dew.nn.kernels import fused_gemm, generation
from test_algebra_fusion import chained, draw

weighed = []
analysis = fused_gemm.analysis


def counted(*arguments, **named):
    weighed.append(None)
    return analysis(*arguments, **named)


fused_gemm.analysis = counted
written = {}
for named in json.loads(sys.argv[1]):
    weighed.clear()
    with generation.assumed("sm90"), generation.chosen(**named):
        traced = jax.jit(algebra.rewritten(chained, kernels=True)).trace(*draw())
    written[repr(named)] = {"weighed": len(weighed),
                            "calls": sorted(str(equation.primitive) for equation in traced.jaxpr.jaxpr.eqns)}
print(json.dumps(written))
"""
"""A process writing `chained` under the pass on an H100 in each context, printing its weighed regions."""


@pytest.mark.parametrize("x64", [False, True], ids=["x64 off", "x64 on"])
def test_a_regions_price_is_read_after_a_restart_in_its_own_context(x64, tmp_path):
    """A fresh process reads both contexts' prices separately, including with x64 on: two contexts naming
    different launches each write their own program; a target unlike another in any of its facts (its L2's
    partitions among them) keys a price of its own."""
    import json

    from process_support import fresh

    from dew.algebra import fusion_prices
    from dew.nn.kernels.targets import TARGETS

    contexts = [{}] if x64 else [{}, {"grouped_matmul": "xla"}]
    first, second = (fresh(RESTARTED, json.dumps(contexts), cache_dir=tmp_path / "cache", platforms="cpu",
                           variables={"JAX_ENABLE_X64": str(int(x64))}) for _ in range(2))
    for named, made in first.items():
        assert made["weighed"] and not second[named]["weighed"], (first, second)
        assert second[named]["calls"] == made["calls"], (first, second)
    if not x64:
        plain, naming = first.values()
        assert plain["calls"] != naming["calls"], first
        h100 = TARGETS["sm90"]
        other = h100.replace(l2_partitions=(h100.l2_partitions or 1) + 1)
        assert fusion_prices._target(h100) != fusion_prices._target(other)


def attended(query, key, value):
    """Attention written by hand, its scores in fp32: a region recognition weighs (`recognize`)."""
    scores = jnp.einsum("bqhd,bkhd->bhqk", query, key) * 0.125
    weights = jax.nn.softmax(scores.astype(jnp.float32), -1).astype(query.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, value)


@pytest.mark.parametrize("case", ["declined products", "declined products in an x64 process",
                                  "attention by hand"])
def test_a_region_records_the_facts_its_trace_and_probes_read_wherever_it_is_lowered(case):
    """A second lowering reuses the first lowering's trace and decision for each region,
    and its recording holds the facts their traces and probes read, as the first's did."""
    import dew

    rng = np.random.default_rng(0)
    function, operands = ((attended, tuple(rng.normal(size=(1, 256, 2, 64)).astype(jnp.bfloat16)
                                           for _ in range(3))) if case == "attention by hand" else
                          (chained, draw()))
    step = dew.jit(function)
    with (generation.assumed("sm90"),
          jax.enable_x64(new_val="x64" in case or jax.config.jax_enable_x64)):
        with _facts.recording() as cold:
            step.trace(*operands)
        with _facts.recording() as outer, _facts.recording() as warm:
            step.trace(*operands)
        assert _facts.still(outer), {key: answer for key, (_, answer) in outer.items()}
    assert cold and set(warm) >= set(cold) and set(outer) >= set(cold), (cold, warm)


def _collapsed_read(streams, pre, scale):
    """A hyper-connection read's norm in bf16 (`norm_swiglu.collapsed_rms_norm`), XLA's its portable form
    (`_portable_read`)."""
    from dew.nn.kernels import norm_swiglu
    from dew.nn.sharding import RESIDUAL

    return norm_swiglu.collapsed_rms_norm(streams, pre, scale, 1e-6, jnp.bfloat16, offset=True,
                                          after_cast=False, axes=RESIDUAL, portable=_portable_read)


def _portable_read(streams, pre, scale, dtype=jnp.bfloat16):
    """`_collapsed_read`'s arithmetic as XLA computes it (`norms.collapsed_rms_normalized`), no launch, its
    outputs in `dtype` (float64 for a check-1 truth)."""
    from dew.nn import norms

    return norms.collapsed_rms_normalized(streams, pre, scale, 1e-6, dtype, scale_offset=True,
                                          scale_after_cast=False, fp32_statistics=True, implementation="xla")


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("gate", ["per stream", "permuted"])
def test_a_read_norms_reverse_takes_its_streams_cotangents_consumers_in_its_hook(gate):
    """A hyper-connection read's norm (`norm_swiglu.collapsed_rms_norm`, interpreted as an H100 runs it) on
    two devices splitting its tokens, each device's own rows (`sharding.on_shards`), differentiated through
    its compile point (`dew.jit`): its streams' cotangent's consumers (widened, the residual streams'
    cotangent added, a gate a token's stream spread over the features, narrowed) run in its reverse launch's
    hook (`hooked.written`), the residual cotangent and the gate each a side of it, and compute the step as
    written (`jax.jit`: the reverse, then its consumers), bit for bit. A gate a reshape lays onto the
    streams transposed (`lax.reshape`'s `dimensions`), each token's and stream's its own, is read as that
    reshape made it: as many tokens as streams, a gate read as the array it transposed is of the streams'
    shape and moves the outputs."""
    from flax import linen as nn
    from jax.sharding import NamedSharding

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def step(streams, pre, scale, residual, weights):
        outputs, pull = jax.vjp(lambda each: _collapsed_read(each, pre, scale), streams)
        (dstreams,) = pull(outputs)
        # Each token's gate a stream, spread over the features as written (a broadcast of it laid onto the
        # streams with a unit axis), or laid by a reshape that transposes the tokens and streams first.
        unit = (weights[..., None] if gate == "per stream"
                else jax.lax.reshape(weights, (*weights.shape, 1), dimensions=(0, 2, 1)))
        laid = jnp.broadcast_to(unit, dstreams.shape)
        return ((dstreams.astype(f32) + residual.astype(f32)) * laid).astype(bf16)

    streamed = (2, 4, 4, 256)
    keys = jax.random.split(jax.random.key(17191), 4)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2])
    whole = NamedSharding(mesh, P())
    # Each token's and stream's gate its own, 1 to 4.875 in eighths.
    operands = tuple(jax.device_put(each, whole) for each in (
        jax.random.normal(keys[0], streamed).astype(bf16),
        jax.nn.sigmoid(jax.random.normal(keys[1], streamed[:3])),
        0.7 + 0.2 * jax.random.normal(keys[2], streamed[3:]),
        jax.random.normal(keys[3], streamed).astype(bf16),
        1 + jnp.arange(math.prod(streamed[:3]), dtype=f32).reshape(streamed[:3]) / 8))
    with (generation.assumed("sm90", interpreted=True), jax.set_mesh(mesh),
          nn.logical_axis_rules(DEFAULT_RULES)):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    sides = {each.arguments.arguments["side_parts"] for each in launches
             if isinstance(each.op, norm_swiglu.RmsBackward) and each.arguments.arguments.get("cotangent")}
    assert {len(roles) for roles in sides} == {2}, sides
    assert_equal(hooked, written)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("placed", ["one device", "tokens split"])
@pytest.mark.parametrize("gate", ["a token's", "a batch's"])
def test_a_reverses_rows_read_by_batch_and_sequence_take_their_consumers_in_its_hook(gate, placed):
    """A pre-norm seam over a decoder's tokens flattened to rows (`norm_swiglu.stream_rms_norm` over
    `[batch * sequence, hidden]`, interpreted as an H100 runs it), differentiated through its compile point
    (`dew.jit`): its stream's cotangent read back as `[batch, sequence, hidden]` (a flattened product's rows'
    view, as `projections.product` lays a decoder projection's), a residual cotangent added and gated, runs
    in its reverse launch's hook (`views.row_view`): the residual a side laid by the rows, a token's gate
    (`[batch, sequence, 1]`) too, a batch's (`[batch, 1, hidden]`, spanning some of the rows alone) left as
    written after it; on two devices splitting the tokens, each device's own rows. The step computes as
    written (`jax.jit`), bit for bit."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from test_norm_swiglu import fused_seam

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32
    batch, sequence, hidden = 2, 8, 256
    split = placed == "tokens split"
    seam = fused_seam(1e-6, bf16, offset=True, after_cast=False,
                      axes=("activation_batch", "activation_embed") if split else None)

    def step(x, branch, scale, residual, weights):
        outputs, pull = jax.vjp(lambda x: seam(x, branch, scale), x)
        (dx,) = pull(outputs)
        viewed = dx.reshape(batch, sequence, hidden)
        return ((viewed.astype(f32) + residual.astype(f32)) * weights).astype(bf16)

    keys = jax.random.split(jax.random.key(17634), 5)
    rows = (batch * sequence, hidden)
    gated = (batch, sequence, 1) if gate == "a token's" else (batch, 1, hidden)
    operands = (jax.random.normal(keys[0], rows).astype(bf16), jax.random.normal(keys[1], rows).astype(bf16),
                0.7 + 0.2 * jax.random.normal(keys[2], (hidden,)),
                jax.random.normal(keys[3], (batch, sequence, hidden)).astype(bf16),
                1 + jax.random.randint(keys[4], gated, 0, 32).astype(f32) / 8)
    mesh = MeshSpec(fsdp=2).build(jax.devices()[:2]) if split else None
    if mesh is not None:
        operands = tuple(jax.device_put(each, NamedSharding(mesh, P())) for each in operands)
    with (generation.assumed("sm90", interpreted=True), nn.logical_axis_rules(DEFAULT_RULES),
          contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        with tuning.seen() as launches:
            hooked = dew.jit(step)(*operands)
        written = jax.jit(step)(*operands)
    # Each hooked reverse's sides (`formed_rows.Cotangent.sides`, a row's own side its rows' tiles), the
    # cotangent hook as its launch holds it prepared (`tuning.Prepared`, its source the hook).
    sides = {len(getattr(cotangent, "source", cotangent).sides) for each in launches
             if isinstance(each.op, norm_swiglu.RmsBackward)
             and (cotangent := each.arguments.arguments.get("cotangent")) is not None}
    assert sides == ({2} if gate == "a token's" else {1}), sides
    assert_equal(hooked, written)


def test_a_seams_reverse_for_its_weight_alone_takes_no_hook():
    """A pre-norm seam (`norms.stream_rms_normalized`, its kernel's, a residual branch beside its stream) of
    one token's features, differentiated through its compile point (`dew.jit`) for its weight alone on a
    compile-only B200: its reverse's first result is the weight's gradient, of the stream's own shape and no
    stream's cotangent, so the scalar multiple of it after the reverse runs as written, never as a hook on
    the stream's cotangent the launch would apply in its place (`hooked._spanned_pullback`: the pullback's
    live operands)."""
    from flax import linen as nn
    from jax.sharding import NamedSharding
    from kernel_compile import compiling_for

    import dew
    from dew.mesh import DEFAULT_RULES
    from dew.nn import norms
    from dew.nn.kernels import norm_swiglu, tuning
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training import MeshSpec

    bf16, f32 = jnp.bfloat16, jnp.float32

    def step(x, branch, scale):
        def loss(scale):
            stream, normed = norms.stream_rms_normalized(x, branch, scale, 1e-6, bf16, scale_offset=False,
                                                         scale_after_cast=False, fp32_statistics=True,
                                                         implementation="pallas")
            return jnp.sum(jnp.asarray(stream, f32)) + jnp.sum(jnp.asarray(normed, f32))

        return jax.grad(loss)(scale) * 2.0

    mesh = MeshSpec().build(compile_only_gpus("sm100", 1))
    typed = tuple(jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, P()))
                  for shape, dtype in (((256,), bf16), ((256,), bf16), ((256,), f32)))
    with compiling_for("sm100", mesh), nn.logical_axis_rules(DEFAULT_RULES), tuning.seen() as launches:
        dew.jit(step).trace(*typed)
    reverses = [each.arguments.arguments for each in launches if isinstance(each.op, norm_swiglu.RmsBackward)]
    assert reverses and not [arguments for arguments in reverses if arguments.get("cotangent")], reverses


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("first", ["auto mesh", "no mesh"])
def test_a_regions_trace_under_one_mesh_serves_no_other(first):
    """One region (its structural key, `fusion.Index.structure`) over values no mesh is stated in, written
    under an Auto mesh and under none, in either order, in one pass's context (`fusion.choice_context`,
    computed once): a call that runs on each device's rows where an automatic axis splits them (as a
    kernel's `_per_shard` does) is written over the rows under the mesh and whole under none
    (`fusion._held_trace`), never one's trace for the other's (row 17598)."""
    from jax.extend.core import jaxprs_in_params
    from jax.sharding import AxisType

    from dew.algebra import fusion
    from dew.nn.programs import equations
    from dew.nn.sharding import automatic_axes

    shape = jax.ShapeDtypeStruct((8, 16), jnp.float32)
    auto = jax.make_mesh((2,), ("fsdp",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def call(x):
        if not automatic_axes():
            return x * 2.0
        return jax.shard_map(lambda rows: rows * 2.0, in_specs=P("fsdp"), out_specs=P("fsdp"))(x)

    program = jax.make_jaxpr(lambda x: x * 2.0)(shape)
    inputs, outputs = tuple(program.invars), tuple(program.outvars)
    region = fusion.Written((0,), inputs, outputs, 1, call,
                            ("held", fusion.Index(program).structure(inputs, (0,), outputs)))
    base = fusion.choice_context()
    for name in (first, *(name for name in ("auto mesh", "no mesh") if name != first)):
        with jax.set_mesh(auto) if name == "auto mesh" else contextlib.nullcontext():
            trace = fusion._held_trace(region, base)
        mapped = [each for program in jaxprs_in_params(trace.equation.params) for each in equations(program)
                  if each.primitive.name == "shard_map"]
        assert bool(mapped) == (name == "auto mesh"), (name, trace.equation)


def attended_then_projected(q, k, v, w):
    """jax.nn's attention as a plain program writes it, its output's rows projected."""
    attended = jax.nn.dot_product_attention(q, k, v, implementation="xla")
    return attended.reshape(-1, attended.shape[2] * attended.shape[3]) @ w


def test_a_search_weighs_the_product_regions_the_pass_weighs():
    """The search weighs the regions the pass weighs, none holding the attention it writes as Dew's call."""
    from dew.algebra import fusion
    from dew.nn.kernels.templates import layers

    shapes = (jax.ShapeDtypeStruct((2, 128, 4, 64), jnp.bfloat16),
              *(jax.ShapeDtypeStruct((2, 128, 2, 64), jnp.bfloat16),) * 2,
              jax.ShapeDtypeStruct((256, 256), jnp.bfloat16))
    program = jax.make_jaxpr(attended_then_projected)(*shapes).jaxpr
    index = fusion.Index(program)
    with generation.assumed("sm90"):
        weighed, (attention,) = fusion.eligible(index)
        decisions = [fusion.decided(index, region) for region in weighed]
        planned = layers.plan(program)
    (projected,) = weighed
    assert set(program.outvars) <= set(projected.outputs)
    assert not set(attention.places) & set(projected.places)
    assert all(made.analysis is not None and made.analysis.launch is not None for made in decisions)
    ((family, places),) = planned.recognized
    assert family == "attention or recurrence" and places
    (projection,) = planned.search
    assert projection.product not in places


def doubled_product(x, w):
    """A product doubled: one function a platform choice's two branches both take."""
    return (x @ w) * 2


def test_a_platform_choice_sharing_one_body_is_weighed_by_its_branches():
    """A platform choice whose branches share one body is weighed by each branch, CUDA's once."""
    from dew.algebra import program

    shapes = (jax.ShapeDtypeStruct((256, 512), jnp.bfloat16), jax.ShapeDtypeStruct((512, 256), jnp.bfloat16))
    traced = jax.make_jaxpr(lambda x, w: jax.lax.platform_dependent(
        x, w, cuda=doubled_product, default=doubled_product))(*shapes).jaxpr

    def branches(platform):
        return [path[-1][2] for path, _ in program.fused_bodies(traced, lambda path, body: (path, body),
                                                                platform=platform)
                if path and path[-1][0] == "cond"]

    assert branches(None) == [0, 1]
    assert len(branches("cuda")) == 1


def normed_and_terms(x, scale, w, *terms):
    """An RMS norm feeding a bf16 projection whose consumers add float32 arrays of its shape."""
    wide = x.astype(jnp.float32)
    inverse = jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + 1e-6)
    out = jnp.dot((wide * inverse * scale).astype(x.dtype), w, preferred_element_type=jnp.float32)
    return sum(terms, out).astype(jnp.bfloat16)


def test_a_neighbour_costing_a_selected_launch_a_program_stays_outside_it():
    """On an A100 the selector's launch keeps consumers outside where they halve its programs (row 9032);
    Rime's launch, priced by its own work, takes six terms' consumers as it takes one's (row 19967)."""
    x, scale = jax.ShapeDtypeStruct((12288, 1024), jnp.bfloat16), jax.ShapeDtypeStruct((1024,), jnp.float32)
    w = jax.ShapeDtypeStruct((1024, 5120), jnp.bfloat16)
    term = jax.ShapeDtypeStruct((12288, 5120), jnp.float32)
    with generation.assumed("sm80"):
        for terms, fuses in (((term,) * 6, True), ((term,), True)):
            with generation.routes() as found:
                jax.jit(algebra.rewritten(normed_and_terms, kernels=True)).trace(x, scale, w, *terms)
            fused = any(route.choice == "gemm_epilogue" and route.kernel == "fused" for route in found)
            assert fused == fuses, (len(terms), [(route.choice, route.kernel) for route in found])


