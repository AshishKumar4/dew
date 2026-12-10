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
from contract_support import EDGES, ORDER_SETS, SCALES, assert_contract, normal_draw
from reference_error import assert_as_exact, seeds_for

from dew.algebra import _generated, format_cases, means, scan, windows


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
def test_every_derived_tangent_holds_every_order(name):
    """Each tangent the engine derived (`dew.algebra.tangents.derived`, its generated form), bound to its
    declaration's meaning over a leading axis of its own (a site's batch, which the binder maps the form
    over) at extents of no case: every order, forward and reverse, finite wherever its float64 run is a
    normal float32 and the meaning's own JAX derivatives are, at each scale (`SCALES`: the derived tangents'
    witness of the range the engine derives)."""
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
    (cotangent,) = normal_draw(6203, jax.eval_shape(meaning, *drawn).shape)
    for edge, scale in SCALES.items():
        assert_contract(bound, tuple(x * scale for x in drawn), tuple(along), cotangent,
                        f"the derived {name} {edge}", plain_fn=meaning)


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


@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_base_two_exponentials_derived_tangent_is_finite_where_its_value_times_ln2_is(forms):
    """Row 15212: Dew's own `2^x` (`precision._exp`, a device whose exp is not accurate)'s derived tangent at
    x = 127.75 and a direction of 1.4 (about 2.78e38, finite in float32), where the direction times the value
    (about 4.1e38) is not: its coefficient `2^x ln 2` formed before the direction multiplies it
    (`tangents.derivative`'s `coefficients`). JAX's own rule, `ln 2 (g ans)`, is infinite there."""
    from dew.nn import precision
    from dew.nn.kernels import generation

    x, d, base2 = jnp.float32(127.75), jnp.float32(1.4), True
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
        _, tangent = jax.jvp(functools.partial(precision._exp, base2), (x,), (d,))
    assert np.isfinite(float(tangent)) and float(tangent) > 2.0 ** 127
    assert not np.isfinite(float(jax.jvp(jnp.exp2, (x,), (d,))[1]))


@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_an_exact_gelus_tangent_keeps_a_least_normal_direction_on_an_ftz_target(forms):
    """Row 15213: exact GELU's tangent at x = 1 along float32's least normal, about 1.0833 times it, as an FTZ
    target computes it (each subnormal intermediate flushed, `generate._flushing`): the same bits as without
    flushing, a normal number: the derived form takes the direction after its coefficient, so no halved
    direction flushes to zero."""
    from dew.algebra import generate
    from dew.nn import activations
    from dew.nn.kernels import generation

    tiny = float(jnp.finfo(jnp.float32).tiny)
    x, d = jnp.ones((8,), jnp.float32), jnp.full((8,), tiny, jnp.float32)
    def tangent(x, d):
        return jax.jvp(activations.exact_gelu, (x,), (d,))[1]

    with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
        flushed, kept = generate._flushing(tangent)(x, d), tangent(x, d)
    assert (np.asarray(kept) > tiny).all()
    np.testing.assert_array_equal(np.asarray(flushed), np.asarray(kept))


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


def _launch():
    """A launch bound to its eager twin's meaning (`dew.nn.derivatives.bind`, `Realization.launch`): a normed
    product over its parameters `(gain, weight)`, its value the launch's (here the twin's plus a term of its
    rows, so a rule taking the twin's value or the launch's derivatives fails); the bound launch, the twin
    and the launch."""
    from dew.nn.derivatives import Realization, Statement, bind

    def eager(x, parameters):
        gain, weight = parameters
        normed = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * gain
        return normed @ weight

    def launched(x, parameters):
        return eager(x, parameters) + jnp.sum(x * x, axis=-1, keepdims=True)

    bound = bind(Statement("test_a_launch_bound_to_its_twin_holds_every_order", meaning=eager),
                 Realization(launched, launch=True))
    return bound, eager, launched


@pytest.mark.parametrize("edge", list(EDGES))
def test_a_launch_bound_to_its_twin_holds_every_order(edge):
    """A launch bound to its eager twin's meaning (`_launch`): its value the launch's, its tangent the twin's
    own, and every order finite wherever float64 is."""
    bound, eager, launched = _launch()
    x, gain, weight = normal_draw(6501, (4, 8), (8,), (8, 6), scale=SCALES[edge])
    dx, dgain, dweight = normal_draw(6502, (4, 8), (8,), (8, 6))
    (cotangent,) = normal_draw(6503, (4, 6))
    parameters, along = (gain, weight), (dx, (dgain, dweight))
    np.testing.assert_array_equal(bound(x, parameters), launched(x, parameters))
    # Its tangent JAX's of the twin, the same program.
    np.testing.assert_array_equal(jax.jvp(bound, (x, parameters), along)[1],
                                  jax.jvp(eager, (x, parameters), along)[1])
    # Its operands flat, as the contract's orders take them.
    assert_contract(lambda x, gain, weight: bound(x, (gain, weight)), (x, gain, weight),
                    (dx, dgain, dweight), cotangent, f"a launch bound to its twin {edge}",
                    plain_fn=lambda x, gain, weight: launched(x, (gain, weight)))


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

    # The user input is finite; the read it produces overflows, but d(read)/dx and the held factors do not.
    value, gradient = jax.jit(jax.value_and_grad(lambda x: paired(2 * x)))(jnp.float32(2.0 ** 127))
    assert jnp.isposinf(value)
    assert gradient == 2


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


def test_a_bound_meanings_tangent_through_a_ref_keeps_every_output():
    """A meaning of two outputs bound by `derivatives.bind`, its second through a custom rule that writes
    its direction into a Ref and reads it back frozen: that output's tangent is the direction, kept
    (`derivatives._reached` holds every output of a tangent program holding a Ref), never a symbolic zero
    a walk over the values alone would read it as."""
    from dew.nn.derivatives import Realization, Statement, bind

    @jax.custom_jvp
    def carried(x):
        return x

    @carried.defjvp
    def _(primals, tangents):
        (x,), (dx,) = primals, tangents
        held = jax.new_ref(jnp.zeros_like(dx))
        held[...] = dx
        return x, jax.freeze(held)

    def meaning(x):
        return x * 1.0, carried(x)

    bound = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=meaning), Realization(meaning))
    x, dx = jnp.asarray([1.5, -2.0], jnp.float32), jnp.asarray([0.25, 1.0], jnp.float32)
    _, (first, second) = jax.jvp(bound, (x,), (dx,))
    np.testing.assert_array_equal(np.asarray(first), np.asarray(dx))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(dx))


def test_a_bound_meanings_tangent_through_an_ordered_callback_keeps_every_output():
    """A meaning of two outputs bound by `derivatives.bind`, its second through a custom rule that saves its
    direction on the host by one ordered callback and returns it by another, operands and results arrays
    alone: that output's tangent is the direction, kept (`derivatives._reached` holds every output of a
    tangent program with an effect), never a symbolic zero a walk over its values would read it as."""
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
