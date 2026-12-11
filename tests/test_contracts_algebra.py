"""The algebra engine's custom derivatives each hold their contract (docs/design/testing.md, derivative
contracts): every order finite wherever its float64 truth is a normal float32 and its plain float32 formula is
finite."""

import dataclasses
import functools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import BOUND_ORDERS, EDGES, ORDER_SETS, SCALES, assert_contract, normal_draw
from reference_error import assert_as_exact, seeds_for

from dew.algebra import _generated, format_cases, means, scan, windows
from dew.nn.derivatives import linear_tangent


class _Recorded:
    """A generated module whose forms record each call by their body's name (`taken`): a test holds a composed
    surrogate to have run its generated bodies, not the written ones its declaration falls back to."""

    def __init__(self, module, tables: dict | None = None):
        self.taken: list[str] = []
        self._module, self._tables = module, tables

    def __getattr__(self, attribute):
        held = self._tables[attribute] if self._tables is not None else getattr(self._module, attribute)
        name = attribute.removeprefix("_").removesuffix("_forms")

        def recorded(form):
            def run(*operands):
                self.taken.append(name)
                return form(*operands)
            return run
        cases = {key: recorded(form) for key, form in held.cases.items()}
        return _generated.Forms(single=held.single, cases=cases)


def _recorded(module):
    emitted = _Recorded(module)
    return emitted, emitted.taken


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16])
def test_generated_rounded_bodies_keep_the_written_surrogate_law(dtype):
    from dew.algebra import format_cases_derived
    from dew.nn import precision

    emitted, taken = _recorded(format_cases_derived)
    composed = format_cases.ROUNDED.assembled(emitted)

    def rounded(value):
        return composed(value, dtype=dtype)

    gradient = jax.grad(lambda x: jnp.sum(rounded(x) ** 2))
    name = "rounded" if dtype == jnp.bfloat16 else "rounded_fp16"

    for shape, generated in (((16, 32), True), ((3, 5), False)):  # generated geometry, the written fallback
        taken.clear()
        x = np.full(shape, 1.003, np.float32)
        dx = np.full_like(x, 1.007)
        primal, direction = jax.jit(lambda x, dx: jax.jvp(rounded, (x,), (dx,)))(x, dx)
        np.testing.assert_array_equal(primal, precision.rounded_operand(x, dtype))
        np.testing.assert_array_equal(direction, dx)
        _, pullback = jax.vjp(rounded, jnp.asarray(x))
        np.testing.assert_array_equal(pullback(jnp.asarray(dx))[0], dx)
        _, higher = jax.jit(lambda x, dx: jax.jvp(gradient, (x,), (dx,)))(x, dx)
        np.testing.assert_array_equal(higher, 2 * dx)
        assert ({name, f"{name}_tangent"} <= set(taken)) if generated else not taken, taken
    taken.clear()
    x, dx, cotangent = normal_draw(6110, (16, 32), (16, 32), (16, 32))
    assert_contract(rounded, (x,), (dx,), cotangent, f"the generated {name} surrogate",
                    plain_fn=lambda value: precision.rounded_operand(value, dtype))
    assert name in taken


def _plain(outputs, totals, anchors):
    """The convex mean as written: each state's mass at the joined anchor, its outputs weighed by it."""
    masses = totals * jnp.exp(anchors - jnp.max(anchors, axis=0, keepdims=True))
    return jnp.sum(masses[..., None] * outputs, axis=0) / jnp.sum(masses, axis=0)[..., None]


def _merged(outputs, totals, anchors):
    """The merge of finished states the contract holds, one function at every edge, so the cell's programs
    compiled at one edge serve the others (`contract_support._mesh_program`)."""
    return means.merged_output(outputs, totals, anchors, windows.Units(), 0)


@pytest.mark.parametrize("taken", ORDER_SETS)
def test_the_convex_mean_holds_every_order(taken):
    """The merge of finished states (`means.merged_output`, its derivative the law's own over scaled values,
    `dew.algebra.scaled`'s `applied` and `_split` within it): every order, forward and reverse, under a nested
    jit and a scan, in the outputs, the totals and the anchors, finite wherever its own float64 run is a
    normal float32 and the plain mean is, its outputs and totals at each scale (`SCALES`, the algebra's laws'
    witness of the fast default finite at adversarial inputs): the law runs in
    float64 too, its construct of its operands' format. The order set `taken` (`ORDER_SETS`), at every edge,
    each order's programs compiled once a cell (`contract_support._mesh_program`): a cell an order set, where
    sets sharing a cell ran past the CI group target (row 11720)."""
    outputs, totals, anchors = normal_draw(6096, (3, 4, 8), (3, 4), (3, 4))
    along = normal_draw(6097, (3, 4, 8), (3, 4), (3, 4))
    (cotangent,) = normal_draw(6098, (4, 8))
    for edge, scale in SCALES.items():
        primals = (outputs * scale, (jnp.abs(totals) + 0.25) * scale, anchors)
        direction = (along[0] * scale, along[1] * scale, along[2])
        assert_contract(_merged, primals, direction, cotangent, f"the convex mean {edge}", plain_fn=_plain,
                        taking=ORDER_SETS[taken])


def _declared_tangents() -> list[str]:
    """Every derived tangent's declaration (`dew.algebra.tangent_cases`), by name."""
    from dew.algebra import generate, tangent_cases

    return [qualified.rsplit(".", 1)[1] for qualified in generate.DECLARATIONS
            if qualified.rsplit(".", 1)[0] == tangent_cases.__name__]


@pytest.mark.parametrize("name", _declared_tangents())
def test_every_derived_tangent_holds_its_bound_orders(name):
    """Each tangent the engine derived (`dew.algebra.tangents.derived`, its generated form), bound to its
    declaration's meaning over a leading axis of its own (a site's batch, which the binder maps the form
    over) at extents of no case: a bound seam's orders (`BOUND_ORDERS`, its compositions the binder's
    witness's), finite wherever its float64 run is a normal float32 and the meaning's own JAX derivatives
    are, at each scale (`SCALES`: the derived tangents' witness of the range the engine derives)."""
    from dew.algebra import generate, tangent_cases, tangents

    form = generate.DECLARATIONS[f"{tangent_cases.__name__}.{name}"]
    assert isinstance(form, generate.TangentForm)
    (primals,) = [case for case in form.cases.operands
                  if all(p.dtype == jnp.float32 for p in case) and len(case[0].shape) <= 3][-1:]
    shapes = [(3, 5, *(extent + 1 for extent in primal.shape[1:])) for primal in primals]
    meaning = jax.vmap(form.meaning)
    reduced = None if form.layout == "elementwise" else (lambda: tuple(range(2, len(shapes[0]))))
    bound = tangents.derived(meaning, name, layout=form.layout, axes=reduced)
    drawn = normal_draw(6201, *shapes)
    along = normal_draw(6202, *shapes)
    produced = jax.tree.leaves(jax.eval_shape(meaning, *drawn))
    cotangents = normal_draw(6203, *(leaf.shape for leaf in produced))
    cotangent = cotangents[0] if len(produced) == 1 else cotangents
    for edge, scale in SCALES.items():
        assert_contract(bound, tuple(x * scale for x in drawn), tuple(along), cotangent,
                        f"the derived {name} {edge}", plain_fn=meaning, taking=BOUND_ORDERS)


@pytest.mark.parametrize("placed", [False, True], ids=["unplaced", "split over a reduced axis"])
def test_a_reduction_over_five_axes_takes_its_derived_tangent(placed):
    """Row 15327: a reduction over more axes than any declared case (a rank-five FP32 operand reduced whole)
    runs the derived tangent's one form over its rank (`_generated.reduced`), in reverse mode through both
    public operators: the compensated sum's gradient is ones, the largest peak's the float maximum's, shared
    between its two tied maxima; and where an Explicit mesh splits a reduced axis, each gradient keeps the
    operand's placement (no axis merged into another, `tangents.tangent`)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import precision
    from dew.nn.fake_quant import largest_peak

    x = np.ones((2, 2, 2, 2, 2), np.float32)
    x[1, 0, 1, 0, 1], x[0, 1, 0, 1, 0] = -3.0, 3.0
    peak = np.zeros(x.shape, np.float32)
    peak[1, 0, 1, 0, 1], peak[0, 1, 0, 1, 0] = -0.5, 0.5
    every = (0, 1, 2, 3, 4)

    def gradients(x):
        return (jax.grad(lambda x: precision.compensated_sum(x, every))(x),
                jax.grad(lambda x: largest_peak(None, x))(x))

    if not placed:
        summed, peaked = jax.jit(gradients)(jnp.asarray(x))
    else:
        mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
        with jax.set_mesh(mesh):
            split = jax.device_put(jnp.asarray(x), NamedSharding(mesh, PartitionSpec(None, "data")))
            summed, peaked = jax.jit(gradients)(split)
        for found in (summed, peaked):
            assert jax.typeof(found).sharding.spec == jax.typeof(split).sharding.spec
    np.testing.assert_array_equal(np.asarray(summed), np.ones(x.shape, np.float32))
    np.testing.assert_array_equal(np.asarray(peaked), peak)


def test_a_derived_tangent_runs_on_an_explicitly_sharded_operand():
    """A derived tangent's form on an operand an explicit mesh splits (softplus's, whose form selects
    between its operand and a broadcast zero, `printed.formed`'s `borrow_placement`): its forward and
    reverse derivatives the same bits as unplaced."""
    from dew.nn import precision

    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:2])
    x = jnp.linspace(-4.0, 4.0, 8)

    def derivatives(x):
        _, tangent = jax.jvp(precision.softplus, (x,), (jnp.ones_like(x),))
        return tangent, jax.grad(lambda x: precision.softplus(x).sum())(x)

    unplaced = jax.jit(derivatives)(x)
    with jax.set_mesh(mesh):
        placed = jax.jit(derivatives)(jax.device_put(x, jax.NamedSharding(mesh, jax.P("data"))))
    for mine, other in zip(placed, unplaced, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(other))


def test_a_derived_tangent_runs_in_a_shard_map_that_checks_varying_axes():
    """A derived tangent's form inside a `shard_map` that checks its values' varying axes (its default): the
    logistic's, whose form subtracts its value from a literal one, a constant varying along no axis beside a
    value varying along the map's: its gradient the same bits as unmapped, the form's operands cast to vary
    alike before each operation binds, as JAX's own operations cast them (`_generated.bound`)."""
    from jax.sharding import Mesh, PartitionSpec

    from dew.nn import activations

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    x = jnp.linspace(-4.0, 4.0, 16, dtype=jnp.float32)

    def slope(x):
        return jax.grad(lambda x: activations.logistic(x).sum())(x)

    mapped = jax.shard_map(slope, mesh=mesh, in_specs=PartitionSpec("data"), out_specs=PartitionSpec("data"),
                           check_vma=True)
    np.testing.assert_array_equal(np.asarray(jax.jit(mapped)(x)), np.asarray(jax.jit(slope)(x)))


def test_a_generated_fp8_decode_runs_in_a_shard_map_that_checks_varying_axes():
    """A generated FP8 decode (`format_cases_derived.decode_e4m3`, `decode_e5m2`), whose shifts a shared
    helper takes as an argument (`printed.PrimitiveRef`), inside a `shard_map` that checks its values'
    varying axes: every code's word the same bits as unmapped, each shift's operands cast to vary alike
    before it binds (`_generated.bound`)."""
    from jax.sharding import Mesh, PartitionSpec

    from dew.algebra import format_cases_derived

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",))
    # Every code twice, each half one map instance's case (32 x 8).
    codes = jnp.tile(jnp.arange(256, dtype=jnp.uint8), 2).reshape(64, 8)
    for decode in (format_cases_derived.decode_e4m3, format_cases_derived.decode_e5m2):
        mapped = jax.shard_map(decode, mesh=mesh, in_specs=PartitionSpec("data"),
                               out_specs=PartitionSpec("data"), check_vma=True)
        halves = jnp.concatenate([decode(codes[:32]), decode(codes[32:])])
        np.testing.assert_array_equal(np.asarray(jax.jit(mapped)(codes)), np.asarray(halves))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16, jnp.float8_e4m3fn])
def test_a_narrow_floats_derived_tangent_works_in_float32_and_rounds_once(dtype):
    """A derived tangent of a float its forms are not generated for (`tangent_cases.FLOATS`): worked in
    float32 and rounded once, as its value is, the float32 tangent of the same widened operands rounded."""
    from dew.nn import precision

    x = jnp.linspace(-6.0, 6.0, 64).astype(dtype)
    d = jnp.linspace(1.0, -1.0, 64).astype(dtype)
    _, narrow = jax.jvp(precision.softplus, (x,), (d,))
    _, wide = jax.jvp(precision.softplus, (x.astype(jnp.float32),), (d.astype(jnp.float32),))
    assert narrow.dtype == dtype
    np.testing.assert_array_equal(np.asarray(narrow.astype(jnp.float32)),
                                  np.asarray(wide.astype(dtype).astype(jnp.float32)))


@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_float64_derived_tangent_takes_its_float64_form_by_policy(forms):
    """A float64 derived tangent is its generated float64 form (`tangent_cases.WIDE`), by policy as the
    kernels' slope is (`precision.logistic_and_slope`): the logistic's at 40 under the accurate forms
    `s(40) s(-40)`, about 4.25e-18, and under the fast ones `s (1 - s)`, which rounds it to zero."""
    from dew.nn import activations, precision
    from dew.nn.kernels import generation

    with (jax.enable_x64(new_val=True),
          generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms))):
        x = jnp.float64(40.0)
        slope = jax.grad(activations.logistic)(x)
        _, kernels = precision.logistic_and_slope(x)
    np.testing.assert_array_equal(np.asarray(slope), np.asarray(kernels))
    assert (float(slope) > 0) == (forms == "accurate")


def _launch(realized: str = "launch"):
    """A launch bound to its eager twin's meaning (`dew.nn.derivatives.bind`) in a realization whose rule the
    binder makes (a plain value's, a launch's, a launch stating its own pullback, the twin's): a normed
    product over its parameters `(gain, weight)`, its value the launch's (here the twin's plus a term of its
    rows, so a rule taking the twin's value or the launch's derivatives fails); the bound seam, the twin and
    the launch."""
    from dew.nn.derivatives import Realization, Statement, bind

    def eager(x, parameters):
        gain, weight = parameters
        normed = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * gain
        return normed @ weight

    def launched(x, parameters):
        return eager(x, parameters) + jnp.sum(x * x, axis=-1, keepdims=True)

    def pulled(saved, operands, cotangent, live):
        del saved
        pulls = jax.tree.leaves(jax.vjp(eager, *operands)[1](cotangent))
        return tuple(pulls[index] for index in live)

    made = {"plain": Realization(launched), "launch": Realization(launched, launch=True),
            "launch stating its pullback": Realization(launched, launch=True, pulled=pulled)}[realized]
    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=eager)
    return bind(statement, made), eager, launched


@pytest.mark.parametrize("realized", ["plain", "launch", "launch stating its pullback", "tile"])
@pytest.mark.parametrize("edge", list(EDGES))
def test_a_launch_bound_to_its_twin_holds_every_order(edge, realized):
    """The binder's witness (docs/design/testing.md): a seam bound to its eager twin in each realization the
    binder makes (`_launch`'s; a tile's of `x tanh(y)`): its value the realization's, its tangent the twin's,
    every order, the compositions among them, finite wherever float64 is (`contract_support.BOUND_ORDERS`)."""
    from dew.nn.derivatives import LogicalShape, Realization, Statement, bind

    if realized == "tile":
        def eager(x, y):
            return x * jnp.tanh(y)

        launched = eager
        bound = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=eager),
                     Realization(eager, tile=LogicalShape((4, 8))))
        primals = normal_draw(6504, (4, 8), (4, 8), scale=SCALES[edge])
        along = normal_draw(6505, (4, 8), (4, 8))
        flat = bound
    else:
        bound, eager, launched = _launch(realized)
        primals = normal_draw(6501, (4, 8), (8,), (8, 6), scale=SCALES[edge])
        along = normal_draw(6502, (4, 8), (8,), (8, 6))
        # Its operands flat, as the contract's orders take them.
        eager, launched, flat = ((lambda x, gain, weight, made=made: made(x, (gain, weight)))
                                 for made in (eager, launched, bound))
    (cotangent,) = normal_draw(6503, jax.eval_shape(eager, *primals).shape)
    np.testing.assert_array_equal(flat(*primals), launched(*primals))
    if realized != "tile":
        # Its tangent JAX's of the twin, the same program (a tile's is evaluated on its tiles, fused alike
        # with no eager run of the twin's).
        np.testing.assert_array_equal(jax.jvp(flat, primals, along)[1], jax.jvp(eager, primals, along)[1])
    assert_contract(flat, primals, along, cotangent, f"a {realized} bound to its twin {edge}",
                    plain_fn=launched)


def test_a_launchs_second_order_is_as_exact_as_its_twins():
    """A launch bound to its twin (`_launch`): its second order and its pullback with the gain frozen (one
    parameter leaf live) as exact as its eager twin's (check 1), its own sums, cancelling ones among them,
    rounded apart from the twin's."""
    bound, eager, _ = _launch()

    def orders(site):
        def run(x, gain, weight, dx, dgain, dweight, cotangent):
            def pulled(x, parameters):
                return jax.vjp(site, x, parameters)[1](cotangent)
            second = jax.jvp(pulled, (x, (gain, weight)), (dx, (dgain, dweight)))[1]
            frozen = jax.vjp(lambda x, weight: site(x, (gain, weight)), x, weight)[1](cotangent)
            return second, frozen
        return run

    def draw(seed):
        return (*normal_draw(6510 + 3 * seed, (4, 8), (8,), (8, 6)),
                *normal_draw(6511 + 3 * seed, (4, 8), (8,), (8, 6)), *normal_draw(6512 + 3 * seed, (4, 6)))

    label = "a launch bound to its twin's second order and frozen pullback"
    assert_as_exact(orders(bound), orders(eager), draw, label,
                    seeds=seeds_for(orders(eager), draw, label, dew_fn=orders(bound)))


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64], ids=["float32", "float64"])
def test_a_generated_body_takes_its_float_literal_at_its_operands_width(dtype):
    """One emitted body run at float32 and at float64 (the logistic's tangent, `s (1 - s) dx`, whose literal
    one is written over its operand's dtype): its output in the operands' dtype, and its value exact on
    operands its arithmetic holds exactly at either width. A literal fixed at float32 meets a float64
    operand in a primitive that takes one dtype, and the body refuses it."""
    from dew.algebra import tangent_cases_derived

    with jax.enable_x64(new_val=dtype == jnp.float64):
        x = jnp.zeros((4,), dtype)
        direction = jnp.asarray([1.0, -2.0, 4.0, 0.5], dtype)
        value = jnp.asarray([0.5, 0.25, 0.75, 0.125], dtype)
        (found,) = tangent_cases_derived._logistic_0(x, direction, value)
    assert found.dtype == dtype
    np.testing.assert_array_equal(np.asarray(found, np.float64), [0.25, -0.375, 0.75, 0.0546875])


def test_a_decayed_pair_holds_its_derivatives():
    keys = jnp.asarray([[2.0, 0.0], [0.0, 0.0]], jnp.float32)
    decay = jnp.zeros((2, 2, 2), jnp.float32).at[1, 0, 0].set(0.5)

    def paired(x):
        rows = jnp.zeros_like(keys).at[1, 0].set(x)
        return scan._paired(rows, keys, decay)[1, 0]

    assert jax.jit(jax.grad(jax.grad(lambda x: jnp.square(paired(x)))))(jnp.float32(3)) == 2


def test_a_held_group_of_decayed_pairs_keeps_its_symbolic_zero_tangent():
    """Two groups of decayed pairs at once (`scan._portable_pairs`, bound by its meaning), the first's left
    factor moving and the second wholly held with zero pairs: the second's tangent stays a symbolic zero
    (`derivatives.held_tangent`), so a square root of its zero pairs adds nothing to the derivative, which
    is the first pair's own, 1, forward and reverse, where an instantiated zero met the root's infinite
    slope as NaN."""
    # A block of one row, one key and one channel each (`[block, rows, channels]`, the decay's
    # `[block, rows, keys, channels]`), the groups joined along their blocks as a walk joins them.
    ones, decay = jnp.ones((1, 1, 1), jnp.float32), jnp.ones((1, 1, 1, 1), jnp.float32)

    def total(x):
        moving, held = scan._portable_pairs((x, ones, decay, None), (jnp.zeros_like(ones), ones, decay, None))
        return jnp.sum(moving + jnp.sqrt(held))

    _, tangent = jax.jvp(total, (ones,), (ones,))
    assert float(tangent) == 1.0
    assert float(jax.grad(total)(ones).sum()) == 1.0


def test_a_bound_meanings_output_its_directions_never_reach_keeps_its_symbolic_zero():
    """A meaning of two outputs bound by `derivatives.bind`, its second through a custom rule that drops its
    tangent (zeros of its own): that output's tangent is a symbolic zero, read from the tangent's own program
    (`derivatives.held_tangent`), so a square root of its zero value adds nothing and the derivative is the
    first output's, `2 x dx`, where an instantiated zero met the root's infinite slope as NaN."""
    from dew.nn.derivatives import Realization, Statement, bind

    @jax.custom_jvp
    def dropped(x):
        return x * 0.0

    dropped.defjvp(lambda primals, tangents: (dropped(*primals), jnp.zeros_like(primals[0])))

    def meaning(x):
        return x * x, dropped(x)

    bound = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=meaning), Realization(meaning))

    def total(x):
        square, zero = bound(x)
        return jnp.sum(square + jnp.sqrt(zero))

    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, tangent = jax.jvp(total, (x,), (dx,))
    assert float(tangent) == float(jnp.sum(2 * x * dx))


@pytest.mark.parametrize("effect", ["a Ref", "an ordered callback"])
def test_a_bound_meanings_tangent_through_an_effect_keeps_every_output(effect):
    """A meaning of two outputs bound by `derivatives.bind`, its second through a custom rule that carries its
    direction through an effect, written into a Ref and read back frozen, or saved on the host by one ordered
    callback and returned by another (operands and results arrays alone): that output's tangent is the
    direction, kept (`derivatives._reached` holds every output of a tangent program holding a Ref or an
    effect), never a symbolic zero a walk over the values alone would read it as."""
    from jax.experimental import io_callback

    from dew.nn.derivatives import Realization, Statement, bind

    held = []

    def saved(direction):
        held.append(np.asarray(direction))
        return np.zeros((), np.int32)

    @jax.custom_jvp
    def carried(x):
        return x

    @carried.defjvp
    def _(primals, tangents):
        (x,), (dx,) = primals, tangents
        if effect == "a Ref":
            kept = jax.new_ref(jnp.zeros_like(dx))
            kept[...] = dx
            return x, jax.freeze(kept)
        io_callback(saved, jax.ShapeDtypeStruct((), jnp.int32), dx, ordered=True)
        return x, io_callback(lambda: held[-1], jax.ShapeDtypeStruct(dx.shape, dx.dtype), ordered=True)

    def meaning(x):
        return x * 1.0, carried(x)

    bound = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=meaning), Realization(meaning))
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, (first, second) = jax.jvp(bound, (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(first), np.asarray(dx))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(dx))


def test_a_generated_module_whose_tables_are_not_its_declarations_is_refused():
    """A surrogate assembled over a generated module whose table lacks a declared case, or holds one no
    longer declared, is refused (a stale module), never run by one lookup as if current."""
    from dew.algebra import format_cases_derived

    for change in ("missing", "extra"):
        tables = {}
        for _, case in format_cases.ROUNDED.cases:
            for name in (case.name, *map(case.tangent_name, case.tangents)):
                held = _generated.table(format_cases_derived, name)
                copied = _generated.Forms(single=held.single, cases=dict(held.cases))
                tables[_generated.table_name(name)] = copied
        rows = tables[_generated.table_name("rounded")].cases
        if change == "missing":
            rows.pop(next(iter(rows)))
        else:
            rows["default", "sm90", ((((3, 5), "float32"),))] = next(iter(rows.values()))
        with pytest.raises(ValueError):
            format_cases.ROUNDED.assembled(types.SimpleNamespace(**tables))


def _launch_of(meaning):
    """`meaning` bound as a launch of itself (`derivatives.bind`'s launch arm): its value and every
    derivative XLA's of it, through the launch's rule."""
    from dew.nn.derivatives import Realization, Statement, bind

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(meaning, launch=True))


def test_a_launch_called_with_a_tree_of_operands_is_declared_with_its_layout():
    """A launch called with a tuple of sides beside its parameter (gemm's prologue and epilogue sides, its
    tables), differentiated: every span declared with its statement (`KernelGlue.layout`) is one a reader
    replays as the meaning, the statement's meaning called through its layout over the span's own operands
    making the span's own outputs, and the launch's value is among them, the one its value-producing span
    makes; the rule's spans (its forward's residuals, its pullback) are declared as none (row 13588's typed
    replay). A launch whose value closes over a value of the enclosing trace, which its span lifts to lead
    its operands, is declared as none: no layout of its meaning's call reads that prefix."""
    from jax.core import ShapedArray
    from reference_error import equations

    from dew.nn.derivative_kinds import KernelGlue, marked_call_p
    from dew.nn.derivatives import Realization, Statement, bind

    def meaning(sides, w):
        side, factor = sides
        return side * factor * w

    def declared_spans(closed):
        return [equation for equation in equations(closed.jaxpr) if equation.primitive is marked_call_p
                and isinstance(equation.params["kind"], KernelGlue) and equation.params["kind"].layout]

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=meaning)
    launched = bind(statement, Realization(meaning, launch=True))
    side, factor, w = jnp.arange(1.0, 4.0), jnp.float32(3.0), jnp.full((3,), 2.0)

    def loss(side, factor, w):
        return launched((side, factor), w).sum()

    closed = jax.make_jaxpr(jax.value_and_grad(loss, argnums=(0, 1, 2)))(side, factor, w)
    spans = declared_spans(closed)
    assert spans, closed

    def typed(atoms):
        avals = [atom.aval for atom in atoms]
        assert all(isinstance(aval, ShapedArray) for aval in avals), avals
        return [jax.ShapeDtypeStruct(aval.shape, aval.dtype) for aval in avals
                if isinstance(aval, ShapedArray)]

    for span in spans:
        kind = span.params["kind"]
        assert kind.declared is statement, kind
        replayed = jax.eval_shape(functools.partial(kind.layout, kind.declared.meaning), *typed(span.invars))
        assert jax.tree.leaves(replayed) == typed(span.outvars), (span, replayed)
    np.testing.assert_array_equal(np.asarray(spans[0].params["kind"].layout(meaning, side, factor, w)),
                                  np.asarray(launched((side, factor), w)))

    def enclosed(side, factor, w):
        def closing(sides, w):
            return sides[0] * factor * w

        held = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=closing),
                    Realization(closing, launch=True))
        return held((side, side), w).sum()

    assert not declared_spans(jax.make_jaxpr(jax.grad(enclosed))(side, factor, w))


def test_a_launch_stating_its_own_pullback_takes_it_in_the_wide_pullbacks_place():
    """A launch bound with its own first-order reverse (`Realization.pulled`, a kernel's pullback: gemm's
    templates) and the `forward` it saves from: its gradient is that pullback's, reading the forward's saved
    value (`w + 1` where the meaning's derivative reads `w`), while forward mode stays the meaning's; a
    pullback's saved values or dropped outputs without a pullback of its own are refused (row 15786)."""
    from dew.nn.derivatives import Realization, Statement, bind

    def forward(x, w):
        return x * w, (w + 1.0,)

    def pulled(saved, operands, cotangent, live):
        (shifted,) = saved
        x, _ = operands
        (arrived,) = jax.tree.leaves(cotangent)
        found = {0: arrived * shifted, 1: (arrived * x).sum()}
        return tuple(found[index] for index in live)

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w)
    launched = bind(statement, Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward))
    x, w = jnp.arange(1.0, 4.0), jnp.asarray(2.0)
    in_x, in_w = jax.grad(lambda x, w: launched(x, w).sum(), argnums=(0, 1))(x, w)
    np.testing.assert_array_equal(np.asarray(in_x), np.full(3, 3.0, np.float32))
    assert float(in_w) == float(x.sum())
    tangent = jax.jvp(lambda x: launched(x, w), (x,), (jnp.ones(3),))[1]
    np.testing.assert_array_equal(np.asarray(tangent), np.full(3, 2.0, np.float32))
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, forward=forward)


def test_a_launchs_forward_is_told_the_leaves_a_derivative_reaches():
    """A launch bound with `Realization.live_forward` (its levels not nested, as `linear_tangent` takes
    it): its forward is told the leaves a derivative reaches (`live`), a weight the gradient holds still
    absent, its gradient its pullback's, and undifferentiated it runs its realization's value; a launch's
    policy on a realization that is no launch, and a live forward nested, are refused."""
    from dew.nn.derivatives import Realization, Statement, bind

    told = []

    def forward(x, w, *, live):
        told.append(tuple(live))
        return x * w, ()

    def pulled(saved, operands, cotangent, live):
        del saved
        x, w = operands
        (arrived,) = jax.tree.leaves(cotangent)
        found = {0: arrived * w, 1: (arrived * x).sum()}
        return tuple(found[index] for index in live)

    statement = Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=lambda x, w: x * w)
    launched = bind(statement, Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward,
                                           nested=False, live_forward=True))
    x, w = jnp.arange(1.0, 4.0), jnp.asarray(2.0)
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda x: launched(x, w).sum())(x)),
                                  np.full(3, 2.0, np.float32))
    assert told and told[-1] == (0,), told
    # Undifferentiated, it runs its realization's value: no live leaves to tell a forward.
    count = len(told)
    np.testing.assert_array_equal(np.asarray(launched(x, w)), np.asarray(x * w))
    assert len(told) == count, told
    for policy in ({"live_forward": True}, {"traced": True}):
        with pytest.raises(ValueError):
            Realization(lambda x, w: x * w, **policy)
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, pulled=pulled, forward=forward, live_forward=True)
    with pytest.raises(ValueError):
        Realization(lambda x, w: x * w, launch=True, nested=False, live_forward=True)


def _gathered_twice(tokens, matrix):
    """A meaning reading `tokens`' first row by two routes (a gather) into an fp32 product by `matrix`."""
    rows = tokens[jnp.asarray([0, 0])]
    return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32))


def _tokens_cotangent(meaning, tokens, matrix):
    """The cotangent of `tokens` under `meaning(tokens, matrix)`, two routes' rows of 4 at output cotangents
    256 and -255.5: their sum 0.5 bf16 holds, where -255.5 rounded to bf16 first (-256) sums 0."""
    cotangent = jnp.zeros((2, 4), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))
    return jax.vjp(lambda tokens: meaning(tokens, matrix), tokens)[1](cotangent)[0]


def _second_order(meaning, tokens, matrix):
    """Forward over reverse: `_tokens_cotangent`'s tangent along `matrix`'s own values, under `jax.jit`."""
    return jax.jit(lambda: jax.jvp(functools.partial(_tokens_cotangent, meaning, tokens), (matrix,),
                                   (matrix,))[1])()


@pytest.mark.parametrize("jitted", [False, True], ids=["eager", "jit"])
def test_a_launchs_gathered_routes_sum_their_cotangents_wide(jitted):
    """A launch bound by its meaning (`_launch`) whose meaning reads one bf16 token's row by two routes (a
    gather) into an fp32 product: the token's cotangent the routes' cotangents 256 and -255.5 summed in
    float32 and rounded once, 0.5, as a kernel's pullback sums its routes, where the routes' cotangents
    each rounded to bf16 first (-255.5 to -256) summed 0 (a launch's wide pullback,
    `widening.wide_pullback`)."""

    matrix = jnp.eye(4, dtype=jnp.bfloat16)
    staged = jax.jit if jitted else (lambda function: function)
    pulled = staged(lambda tokens: _tokens_cotangent(_launch_of(_gathered_twice), tokens, matrix))(
        jnp.ones((1, 4), jnp.bfloat16))
    assert pulled.dtype == jnp.bfloat16
    assert float(pulled[0, 0]) == 0.5


def test_a_launchs_second_order_sums_its_gathered_routes_wide_and_leaves_the_rest_typed():
    """Forward over reverse through a launch bound by its meaning (`_launch`): the
    tangent of a bf16 token's cotangent along its matrix, the token's row read by two routes whose
    cotangents are 256 and -255.5, sums those routes in float32 and rounds once, 0.5, as the launch's first
    order does (`derivatives.linear_tangent`'s `wide_orders`, its pulled rule's tangent through
    `widening.wide_pullback`, row 13588), where each rounded to bf16 first summed 0. A launch whose routes
    meet nowhere (one row each, no gather) has the second order JAX's own, bit for bit."""

    def apart(tokens, matrix):
        return jnp.dot(tokens.astype(jnp.float32), matrix.astype(jnp.float32))

    matrix = jnp.eye(4, dtype=jnp.bfloat16)
    found = _second_order(_launch_of(_gathered_twice), jnp.ones((1, 4), jnp.bfloat16), matrix)
    assert found.dtype == jnp.bfloat16
    assert float(found[0, 0]) == 0.5, found
    rows = jnp.asarray([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(_second_order(_launch_of(apart), rows, matrix)),
                                  np.asarray(_second_order(apart, rows, matrix)))


def _unread_outputs_launch(case: str):
    """A launch whose loss reads its first output alone (`UNREAD_OUTPUTS`)."""
    from dew.nn.derivative_kinds import KernelGlue

    if case in ("a structural None", "a second output"):
        return _launch_of({"a structural None": lambda x: (x * x, None),
                           "a second output": lambda x: (x * x, x + 1.0)}[case])

    def portable(x):
        return x * x, None, x + 1.0

    def forward(x):
        return portable(x), ()

    def backward(saved, operands, cotangent, live):
        del saved, live
        (x,) = operands
        square, _, shifted = cotangent
        return (2 * x * square if shifted is None else 2 * x * square + shifted,)

    return linear_tangent(forward, backward, portable, kind=KernelGlue(), live_cotangents=True,
                          zero_cotangents=True, wide_orders=case.endswith("wide"))


UNREAD_OUTPUTS = ("a structural None", "a second output", "an unreached output, wide",
                  "an unreached output, typed")
"""Launches whose loss reads one output: bound by their meaning (`_launch_of`), a structural None or a second
output beside the value, its pullback reading one cotangent an array output (`widening.wide_pullback`, row
15871: a structural None read as a leaf gave one output two); and one whose own pullback takes an output
no reverse pass reached as None (`zero_cotangents`), a structural None beside two outputs, its higher
order's pullback summing its routes wide (`wide_orders`) or JAX's own."""


@pytest.mark.parametrize("case", UNREAD_OUTPUTS)
def test_a_launchs_second_order_reads_the_cotangents_of_its_outputs_alone(case):
    """Forward over reverse through a launch whose loss reads its first output alone (`UNREAD_OUTPUTS`): the
    gradient's tangent is the value's own (`2 dx` of `x^2`), an unreached output's cotangent zeros of its
    type, a structural None none."""
    launch = _unread_outputs_launch(case)
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, second = jax.jvp(jax.grad(lambda x: jnp.sum(launch(x)[0])), (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(2 * dx))


def test_a_launchs_routes_sum_wide_through_a_declared_tangents_rule():
    """A launch whose meaning reads one bf16 token's row by two routes into the portable grouped projection
    (`xla_products.portable_projection`, a declared tangent whose rule, a marked span, rounds each route's
    cotangent to the row's bf16): its first order and its second along the matrix sum the routes' 256 and
    -255.5 in float32 and round once, 0.5, the wide pullback entering the rule's span
    (`widening.WIDENED_CALLS`), where the span bound typed rounded -255.5 to -256 first and summed 0 (rows
    15786, 13588)."""
    from dew.nn.kernels import xla_products

    def projected(tokens, matrix):
        rows = tokens[jnp.asarray([0, 0])]
        return xla_products.portable_projection(rows, matrix, jnp.asarray([2], jnp.int32), jnp.bfloat16,
                                                None, jnp.float32)

    tokens, matrix = jnp.ones((1, 4), jnp.bfloat16), jnp.eye(4, dtype=jnp.bfloat16)[None]
    launched = _launch_of(projected)
    first = jax.jit(functools.partial(_tokens_cotangent, launched))(tokens, matrix)
    second = _second_order(launched, tokens, matrix)
    assert (first.dtype, second.dtype) == (jnp.bfloat16, jnp.bfloat16)
    assert (float(first[0, 0]), float(second[0, 0])) == (0.5, 0.5), (first, second)


def test_a_launchs_overlapping_maximum_windows_sum_their_cotangents_wide():
    """A launch whose meaning takes overlapping maximum windows (width 2, stride 1) over bf16 `[1, 2, 1]` into
    float32, both windows selecting the middle input: its cotangent the windows' 256 and -255.5 summed in
    float32 and rounded once, 0.5 (JAX's reverse of a windowed maximum, `select_and_scatter_add`, among the
    sums `widening.SUMS`), where each rounded to bf16 first summed 0; its selection compares the operand's
    exact upcast, choosing as it did (row 15786)."""

    def windows(x):
        return jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (2,), (1,), "VALID").astype(jnp.float32)

    x = jnp.asarray([1.0, 2.0, 1.0], jnp.bfloat16)
    pulled = jax.jit(lambda x: jax.vjp(_launch_of(windows), x)[1](jnp.asarray([256.0, -255.5]))[0])(x)
    assert pulled.dtype == jnp.bfloat16
    assert [float(value) for value in pulled] == [0.0, 0.5, 0.0], pulled


def test_a_launchs_widened_checkpoint_replays_the_custom_derivative_its_recomputation_reads():
    """A launch whose meaning checkpoints a body reading `x` twice (a sum of routes in its reverse) through a
    custom derivative (`jax.nn.relu`'s): its widened checkpoint replays the recomputation's staged custom
    call as JAX binds one (`get_bind_params`, `programs.bound`), so its gradient is JAX's own, under
    `jax.jit` (row 15786)."""
    from contract_support import normal_drawn

    def meaning(x, w):
        return jax.checkpoint(lambda x: jax.nn.relu(x) * x)(x) * w

    def summed(function):
        return jax.jit(jax.grad(lambda x, w: function(x, w).sum(), argnums=(0, 1)))

    x, w = normal_drawn(15786, (8,), (8,))(0)
    found, expected = summed(_launch_of(meaning))(x, w), summed(meaning)(x, w)
    # Float32 throughout: nothing to widen, so the gradient is JAX's to the bit.
    for mine, theirs in zip(found, expected, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def test_a_launchs_widened_branch_keeps_its_platforms_arms_unlowered():
    """A launch whose meaning chooses its arm by platform (`jax.lax.platform_dependent`), its CUDA arm reading
    a primitive no CPU lowers and each arm reading `x` twice (a sum of routes in its reverse): its widened
    `cond` is bound again with its branches' platforms (`programs._widened_cond`), so its gradient on a CPU
    lowers the CPU arm alone and is that arm's (row 15786)."""
    from jax.extend import core as jcore
    from jax.interpreters import ad, mlir

    gpu_only = jcore.Primitive("dew_test_gpu_only")
    gpu_only.def_abstract_eval(lambda x: x)
    ad.deflinear(gpu_only, lambda cotangent: [gpu_only.bind(cotangent)])
    mlir.register_lowering(gpu_only, mlir.lower_fun(lambda x: x, multiple_results=False), platform="cuda")

    def meaning(x, w):
        chosen = jax.lax.platform_dependent(x, cpu=lambda x: x * x, cuda=lambda x: gpu_only.bind(x) * x)
        return chosen * w

    x, w = jnp.arange(1.0, 5.0), jnp.full((4,), 3.0)
    found = jax.jit(jax.grad(lambda x, w: _launch_of(meaning)(x, w).sum()))(x, w)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(2.0 * x * w))


@pytest.mark.mesh(devices=2)
def test_a_launchs_collective_route_stays_typed_beside_a_local_route():
    """A launch in a checked `shard_map` whose parameter, held whole, meets a split operand (`x w`: its
    reverse sums the shards' routes across devices) and is read locally too (`2 w`), both in bf16: the two
    routes meet in a local sum the wide pullback widens, while the collective stays a typed boundary
    (`widening.COLLECTIVES`): every collective of the gradient's program communicates bf16, never the
    float32 a widened route would carry (row 15786)."""
    from jax.core import ShapedArray
    from jax.sharding import AxisType, PartitionSpec
    from reference_error import equations

    from dew.nn import widening

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def meaning(x, w):
        return x * w, w * 2

    def local(x, w):
        made, kept = _launch_of(meaning)(x, w)
        return jax.lax.psum(made.sum(), "data") + kept.sum()

    split = jax.shard_map(local, mesh=mesh, in_specs=(PartitionSpec("data"), PartitionSpec()),
                          out_specs=PartitionSpec(), check_vma=True)
    x, w = jnp.ones((2, 4), jnp.bfloat16), jnp.full((4,), 2.0, jnp.bfloat16)
    closed = jax.make_jaxpr(jax.grad(split, argnums=1))(x, w)
    communicated = [str(atom.aval.dtype) for equation in equations(closed.jaxpr)
                    if equation.primitive in widening.COLLECTIVES for atom in equation.invars
                    if isinstance(atom.aval, ShapedArray) and jnp.issubdtype(atom.aval.dtype, jnp.floating)]
    assert communicated and set(communicated) == {"bfloat16"}, communicated


@pytest.mark.mesh(devices=2)
def test_a_launchs_placed_parameter_gradient_is_constrained_where_its_formation_reads_it():
    """A launch of `x w` bound by its meaning, its rows split over a data axis as fully sharded data
    parallelism splits them and its weight split over it as its layout places it, stating that placement
    (`Realization.placed`): the weight's gradient, a sum over the split rows, is constrained to that
    placement before the gradients' formation tie reads it (row 15877; the compiled step a projection's
    caller gates, `test_projection_shards`); unplaced, no constraint meets the tie. A placement of another
    count of parameter leaves is refused."""
    from jax.extend import core as jcore
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.derivatives import Realization, Statement, bind

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("data"))

    def product(x, w):
        return jnp.dot(x, w, preferred_element_type=jnp.float32)

    x = jax.ShapeDtypeStruct((8, 16), jnp.float32, sharding=split)
    w = jax.ShapeDtypeStruct((16, 4), jnp.float32, sharding=split)

    def gradient(placed):
        launched = bind(Statement("test_a_bound_launch_holds_every_order", meaning=product),
                        Realization(product, launch=True, placed=placed))
        return lambda x, w: jax.grad(lambda w: launched(x, w).sum())(w)

    def constrained_into_formation(placed) -> bool:
        # A placement constraint whose result the formation's barrier reads, in any body of the program.
        def held(jaxpr) -> bool:
            constrained = {var for equation in jaxpr.eqns if equation.primitive.name == "sharding_constraint"
                           for var in equation.outvars}
            return any(equation.primitive is jax.lax.optimization_barrier_p
                       and constrained & set(equation.invars) for equation in jaxpr.eqns) or any(
                held(inner) for inner in jcore.subjaxprs(jaxpr))

        with jax.set_mesh(mesh):
            return held(jax.make_jaxpr(gradient(placed))(x, w).jaxpr)

    assert constrained_into_formation((PartitionSpec("data"),)) and not constrained_into_formation(())
    with pytest.raises(ValueError):
        constrained_into_formation((PartitionSpec("data"), None))
    # Refused with the parameter held still too: the input's cotangent alone is formed.
    launched = bind(Statement("test_a_bound_launch_holds_every_order", meaning=product),
                    Realization(product, launch=True, placed=(PartitionSpec("data"), None)))
    with pytest.raises(ValueError):
        jax.grad(lambda x: launched(x, jnp.ones((16, 4))).sum())(jnp.ones((8, 16)))


@pytest.mark.mesh(devices=2)
def test_a_launchs_widened_jit_keeps_its_shardings():
    """A launch whose meaning holds a jit placing its result replicated over a split operand, reading it twice
    (a sum of routes in its reverse): its widened jit is bound again with its own shardings
    (`programs._widened_call`), so its gradient is placed as JAX's own and holds its values (row 15786)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    whole = NamedSharding(mesh, PartitionSpec())

    def meaning(x, w):
        return jax.jit(lambda x: x * x, out_shardings=whole)(x) * w

    def summed(function):
        return jax.jit(jax.grad(lambda x, w: function(x, w).sum()))

    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.arange(1.0, 9.0), NamedSharding(mesh, PartitionSpec("rows")))
        w = jax.device_put(jnp.full((8,), 3.0), whole)
        found, expected = summed(_launch_of(meaning))(x, w), summed(meaning)(x, w)
    assert found.sharding.spec == expected.sharding.spec, (found.sharding, expected.sharding)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))


@pytest.mark.parametrize("inner", ["inline", "jit"])
@pytest.mark.parametrize("staging", ["jax.jit", "dew.jit"])
def test_a_launchs_wide_derivative_reads_its_upcasts_narrow_under_any_jit(staging, inner):
    """A gated MLP launched by its meaning (`_launch`), which rounds its hidden value and
    its output to bf16, its pullback wide (`widening.wide_pullback`), its gradients traced by JAX's jit and
    by Dew's: each product of its backward whose operands are bf16 values or their exact upcasts (the
    pre-activations and the output recomputed, the hidden value's cotangent, the down projection's weight
    gradient) reads bf16 inputs and sums in float32 as the derivative is derived (`widening.narrowed`, row
    15786), where it read the upcast float32 values; the gate's and up's weight gradients and the input's
    cotangent read SwiGLU's float32 cotangent (no upcast's) as it is, summed in float32. Each product is
    told by its operands' shapes, each pair one product's. Each product its own `jax.jit` (`inner`), which the
    widening keeps a jit, is narrowed within it alike (row 15862). Its value and gradients hold check 1
    against float64."""
    from contract_support import normal_drawn
    from reference_error import equations, with_gradients

    import dew

    def multiplied(left, right):
        return jax.lax.dot_general(left, right, (((left.ndim - 1,), (0,)), ((), ())),
                                   preferred_element_type=jnp.float32)

    product = jax.jit(multiplied) if inner == "jit" else multiplied

    def mlp(x, weights):
        gate, up, down = weights
        hidden = (jax.nn.silu(product(x, gate)) * product(x, up)).astype(jnp.bfloat16)
        return product(hidden, down).astype(jnp.bfloat16)

    def launched(x, gate, up, down):
        return _launch_of(mlp)(x, (gate, up, down))

    def plain(x, gate, up, down):
        return mlp(x, (gate, up, down))

    def wide(x, gate, up, down):
        x, gate, up, down = (each.astype(jnp.float64) for each in (x, gate, up, down))
        return (jax.nn.silu(x @ gate) * (x @ up)) @ down

    rows, width, hidden, out = 64, 128, 256, 96
    sizes = ((rows, width), (width, hidden), (width, hidden), (hidden, out))
    staged = jax.jit if staging == "jax.jit" else dew.jit
    stepped = staged(with_gradients(launched))
    traced = stepped.trace(*(jax.ShapeDtypeStruct(size, jnp.bfloat16) for size in (*sizes, (rows, out))))

    def pair(*shapes):
        return tuple(sorted(tuple(shape) for shape in shapes))

    found = {}
    for equation in equations(traced.jaxpr):
        if equation.primitive is jax.lax.dot_general_p:
            read = equation.invars[:2]
            found.setdefault(pair(*(atom.aval.shape for atom in read)), set()).add(
                (*sorted(str(atom.aval.dtype) for atom in read), str(equation.outvars[0].aval.dtype)))
    narrow = ("bfloat16", "bfloat16", "float32")
    # The pre-activations (x by the gate or up), the output (hidden by down), the hidden value's cotangent
    # (the output's by down) and down's weight gradient (hidden by the output's cotangent).
    for shapes in (pair((rows, width), (width, hidden)), pair((rows, hidden), (hidden, out)),
                   pair((rows, out), (hidden, out)), pair((rows, hidden), (rows, out))):
        assert found[shapes] == {narrow}, (shapes, found)
    # The gate's and up's weight gradients (x by SwiGLU's cotangent) and the input's cotangent (SwiGLU's by
    # the gate or up): SwiGLU's float32 cotangent read as it is, never narrowed, each summed in float32.
    for shapes in (pair((rows, width), (rows, hidden)), pair((rows, hidden), (width, hidden))):
        assert found[shapes] and all(
            "float32" in dtypes[:2] and dtypes[2] == "float32" for dtypes in found[shapes]), (shapes, found)
    operands = normal_drawn(15786, *sizes, dtype=jnp.bfloat16)
    cotangent = normal_drawn(15787, (rows, out), dtype=jnp.bfloat16)
    assert_as_exact(stepped, jax.jit(with_gradients(plain)), lambda seed: (*operands(seed), *cotangent(seed)),
                    f"a launch's wide derivative, {staging}", seeds=8, truth_fn=with_gradients(wide))


def test_a_launchs_derivatives_read_its_meanings_own_roundings():
    """nGPT's hidden activations (`ngpt.normed_hidden`, a launch of its meaning,
    `derivatives.bind`'s launch arm), whose meaning rounds each gained gate to the gate's float16: a gate of 1
    by a gain of 2^-26 is 0 there, so the up projection's direction moves nothing it multiplies. Forward mode
    and the wide pullback read the meaning as typed (`widening.wide_pullback`): the frozen features' tangent
    and the up projection's cotangent there are 0, where a meaning retraced over float32 operands kept 2^-26
    and moved both (row 15786). The live features' tangent moves."""
    from dew.nn import ngpt

    frozen, width = 4, 8
    gate = jnp.ones((2, width), jnp.float16)
    up = jnp.ones((2, width), jnp.float32)
    gate_gain = jnp.asarray([2.0 ** -26] * frozen + [1.0] * (width - frozen), jnp.float32)
    up_gain = jnp.ones((width,), jnp.float32)
    operands = (gate, up, gate_gain, up_gain)
    direction = (jnp.zeros_like(gate), jnp.broadcast_to(2.0 ** 10 * jnp.arange(1.0, width + 1), up.shape),
                 jnp.zeros_like(gate_gain), jnp.zeros_like(up_gain))

    def hidden(gate, up, gate_gain, up_gain):
        return ngpt.normed_hidden(gate, up, gate_gain, up_gain, 1.0, jnp.multiply)

    tangent = jax.jit(lambda: jax.jvp(hidden, operands, direction)[1])()
    pulled = jax.jit(lambda: jax.vjp(hidden, *operands)[1](jnp.ones((2, width), jnp.float16)))()
    assert not np.asarray(tangent[:, :frozen], np.float64).any(), tangent
    assert np.asarray(tangent[:, frozen:], np.float64).all(), tangent
    assert not np.asarray(pulled[1][:, :frozen], np.float64).any(), pulled[1]


@pytest.mark.mesh(devices=2)
def test_a_placed_upcast_a_product_reads_narrow_keeps_its_placement():
    """A product of a bf16 matrix and a bf16 operand whose upcast also places it (its rows split over two
    devices, gathered whole as float32), narrowed (`widening.narrowed`): the product reads the placed upcast
    rounded back where it lies, never its row-split source, so its result is placed as the program places it
    (whole) and holds its values (row 15786)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn import widening

    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])

    def program(x, w):
        whole = jnp.astype(x, jnp.float32, device=NamedSharding(mesh, PartitionSpec()))
        return jax.lax.dot_general(whole, w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    with jax.set_mesh(mesh):
        x = jax.device_put(jnp.arange(32, dtype=jnp.bfloat16).reshape(8, 4),
                           NamedSharding(mesh, PartitionSpec("rows")))
        w = jax.device_put(jnp.ones((4, 2), jnp.bfloat16), NamedSharding(mesh, PartitionSpec()))
        plain = jax.jit(program)(x, w)
        narrow = jax.jit(widening.narrowed(program))(x, w)
    assert narrow.sharding.spec == plain.sharding.spec, (narrow.sharding, plain.sharding)
    np.testing.assert_array_equal(np.asarray(narrow), np.asarray(plain))


def test_narrowing_reaches_the_bodies_the_widening_keeps_and_leaves_a_kernels_and_a_rules_as_written():
    """A product of two bf16 values' upcasts within a jit, a checkpoint and a marked span reads them in bf16
    once narrowed (`widening.narrowed_products`, by each body's own binders: row 15862), its sum float32;
    within a Pallas kernel, whose body XLA never sees, and a custom rule's primal, whose rule is its own, it
    reads the float32 upcasts as written."""
    from jax.core import ShapedArray
    from jax.experimental import pallas as pl
    from jax.extend import core as jcore

    from dew.nn import programs, widening
    from dew.nn.derivative_kinds import Protected, marked_call_p
    from dew.nn.derivatives import marked

    def upcast_product(x, w):
        return jax.lax.dot_general(x.astype(jnp.float32), w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    def kernel(x_ref, w_ref, out_ref):
        out_ref[...] = upcast_product(x_ref[...], w_ref[...])

    ruled = jax.custom_jvp(upcast_product)
    ruled.defjvp(lambda primals, tangents: (upcast_product(*primals),
                                            upcast_product(tangents[0], primals[1])
                                            + upcast_product(primals[0], tangents[1])))

    def program(x, w):
        launched = pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct((8, 8), jnp.float32),
                                  interpret=True)(x, w)
        return (jax.jit(upcast_product)(x, w), jax.checkpoint(upcast_product)(x, w),
                marked(Protected(), upcast_product)(x, w), launched, ruled(x, w))

    operand = jnp.ones((8, 8), jnp.bfloat16)
    narrowed = widening.narrowed_products(jax.make_jaxpr(program)(operand, operand).jaxpr)
    calls = {jcore.primitives.jit_p: "jit", jcore.primitives.remat_p: "checkpoint", marked_call_p: "span",
             jcore.primitives.custom_jvp_call_p: "rule"}
    read = {}
    for equation in narrowed.eqns:
        call = "kernel" if programs.opaque(equation) else calls.get(equation.primitive)
        for body in jcore.jaxprs_in_params(equation.params) if call else ():
            read.setdefault(call, set()).update(
                tuple(str(atom.aval.dtype) for atom in (*inner.invars[:2], inner.outvars[0])
                      if isinstance(atom.aval, ShapedArray))
                for inner in programs.equations(body) if inner.primitive is jax.lax.dot_general_p)
    narrow, wide = ("bfloat16", "bfloat16", "float32"), ("float32", "float32", "float32")
    assert read == {"jit": {narrow}, "checkpoint": {narrow}, "span": {narrow}, "kernel": {wide},
                    "rule": {wide}}, read


def test_a_products_narrowing_rounds_back_in_the_products_own_context():
    """An exact upcast made in a caller's name scope and read by a product within a jit, in the product's
    own: the narrowing rounds the binder back beside the product (`widening.narrowed_products`, row 15862),
    the product reading bf16, and the cast takes the product's equation context and source, never the
    caller's upcast's."""
    from jax.core import ShapedArray
    from jax.extend import core as jcore

    from dew.nn import programs, widening

    def inner(wide, w):
        with jax.named_scope("product"):
            return jax.lax.dot_general(wide, w.astype(jnp.float32), (((1,), (0,)), ((), ())))

    def program(x, w):
        with jax.named_scope("caller"):
            wide = x.astype(jnp.float32)
        return jax.jit(inner)(wide, w)

    operand = jnp.ones((8, 8), jnp.bfloat16)
    narrowed = widening.narrowed_products(jax.make_jaxpr(program)(operand, operand).jaxpr)
    [call] = [equation for equation in narrowed.eqns if equation.primitive is jcore.primitives.jit_p]
    body = list(programs.equations(call.params["jaxpr"]))
    [product] = [equation for equation in body if equation.primitive is jax.lax.dot_general_p]
    [cast] = [equation for equation in body if equation.primitive is jax.lax.convert_element_type_p
              and equation.params["new_dtype"] == jnp.bfloat16]
    read = [str(atom.aval.dtype) for atom in product.invars if isinstance(atom.aval, ShapedArray)]
    assert read == ["bfloat16", "bfloat16"], product
    assert "product" in str(product.source_info.name_stack), product.source_info.name_stack
    assert (cast.source_info, cast.ctx) == (product.source_info, product.ctx), cast


def test_a_widened_spans_kind_states_nothing_its_widened_body_does_not_hold():
    """A launch whose meaning marks its product of a token's row read by two routes as a protected span
    naming its operation (`Protected.computes`), which JAX differentiates as a call: the wide pullback enters
    the span's transpose, so the routes' 256 and -255.5 sum to 0.5 where the span bound typed rounded
    -255.5 to -256, and binds it with its classification alone (`derivative_kinds.undeclared`): its body's
    cotangent is float32 where the operation it named returned bf16 rows, so it names none. The forward's
    span, recomputed typed, keeps its name (row 13588)."""
    from jax.core import ShapedArray

    from dew.nn import programs
    from dew.nn.derivative_kinds import Protected, marked_call_p
    from dew.nn.derivatives import marked

    def product(rows, matrix):
        return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32))

    def meaning(tokens, matrix):
        return marked(Protected(computes=product), product)(tokens[jnp.asarray([0, 0])], matrix)

    tokens, matrix = jnp.ones((1, 4), jnp.bfloat16), jnp.eye(4, 3, dtype=jnp.bfloat16)
    cotangent = jnp.zeros((2, 3), jnp.float32).at[:, 0].set(jnp.asarray([256.0, -255.5]))

    def pulled(tokens):
        return jax.vjp(lambda tokens: _launch_of(meaning)(tokens, matrix), tokens)[1](cotangent)[0]

    assert float(jax.jit(pulled)(tokens)[0, 0]) == 0.5
    spans = set()
    for equation in programs.equations(jax.make_jaxpr(pulled)(tokens).jaxpr):
        kind, aval = equation.params.get("kind"), equation.outvars[0].aval if equation.outvars else None
        if (equation.primitive is marked_call_p and isinstance(kind, Protected)
                and isinstance(aval, ShapedArray)):
            spans.add((tuple(aval.shape), str(aval.dtype), kind.computes is product))
    # The forward's product, its rows' shape by the matrix's columns, named; the transpose's rows'
    # cotangent, widened to float32, unnamed.
    assert spans == {((2, 3), "float32", True), ((2, 4), "float32", False)}, spans
