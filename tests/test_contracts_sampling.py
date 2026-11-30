"""Float-range and nested-derivative contracts of the samplers' seams: the flow time shift, a Gaussian
transition's quadratic term and KL, a guided prediction (ledger 2641; the harness is
tests/contract_support.py)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import EDGES, assert_drawn_contract, contract_draw, normal_draw

from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
from dew.diffusion.schedules.flow import time_shift
from dew.sampling import DPMSolverMultistep


def positive_draw(seed: int | tuple[int, ...], shape: tuple, scale: float) -> jax.Array:
    """A float32 variance a row, positive, at `scale`: a draw's magnitude, at least a tenth of the scale."""
    rng = np.random.default_rng(seed)
    return jnp.asarray((np.abs(rng.standard_normal(shape)) + 0.1) * scale, jnp.float32)


@pytest.mark.parametrize("edge", ["normal", "near the least normal"])
def test_a_time_shift_holds_every_order(edge):
    """`schedules.flow.time_shift` (its derivative in the regular form): every order finite wherever float64
    is a normal float32 and the plain shifted time, shift t / (1 + (shift - 1) t), is, over times in (0, 1],
    its domain, and near its least normal; a time past 1 is no time of a schedule's."""
    def plain(t):
        return 3.0 * t / (1 + 2.0 * t)

    def inputs(seed, scale):
        """A seed's times in (0, 1] and their direction at `scale`, and its cotangent."""
        drawn = np.random.default_rng((2644, seed))
        times = jnp.asarray(drawn.uniform(1e-3, 1.0, (9,)) * scale, jnp.float32)
        along = jnp.asarray(drawn.standard_normal(9) * scale, jnp.float32)
        return (times,), (along,), jnp.asarray(drawn.standard_normal(9), jnp.float32)

    assert_drawn_contract(lambda t: time_shift(3.0, t), inputs, EDGES[edge], f"a time shift {edge}",
                          truth_fn=plain, plain_fn=plain)


OPERANDS_BELOW, DIRECTIONS_PAST = 2.0 ** -60, 2.0 ** 120
"""A tabled step's operands' scale and their directions', beside unit weights and directions of them: each
direction 2^180 times its operand, so a derivative in the operands formed under the operands' binade passes
the float's range where its products with the weights' directions, 2^120, do not (row 14281)."""


@pytest.mark.parametrize("edge", [*EDGES, "directions far past their operands"])
def test_a_tabled_steps_linear_form_holds_every_order(edge):
    """`solvers.common._linear` (a tabled step's linear form, a history difference weighed by its own map, its
    weights' derivative the walk's times' through a rule of its own): every order finite wherever float64 is a
    normal float32 and the plain form, w0 x + w1 (a - b), is, its weights moving with the times as its terms
    with the sample, the mixed orders among them (train 1519's P-F3); and so where its weights are of unit
    size and its operands' directions far past them (`OPERANDS_BELOW`, `DIRECTIONS_PAST`), where a derivative
    in the operands of the weights' tangents' sum is the weights' directions times theirs (row 14281)."""
    from jax import lax

    from dew.sampling.solvers.common import _linear

    def linear(timed, x, a, b):
        row = jnp.stack([lax.stop_gradient(timed), jnp.zeros_like(timed), jnp.zeros_like(timed)], axis=-1)
        return _linear(row, timed, [(x,), (a, b)])

    def plain(timed, x, a, b):
        return timed[0] * x + timed[1] * (a - b)

    drawn = contract_draw(1519, ((2,), (9,), (9,), (9,)), (9,))

    def inputs(seed, scale):
        if edge in EDGES:
            return drawn(seed, scale)
        (timed, *operands), (moved, *along), cotangent = drawn(seed, 1.0)
        return ((timed, *(operand * OPERANDS_BELOW for operand in operands)),
                (moved, *(direction * DIRECTIONS_PAST for direction in along)), cotangent)

    assert_drawn_contract(linear, inputs, EDGES.get(edge, DIRECTIONS_PAST),
                          f"a tabled step's linear form {edge}", truth_fn=plain, plain_fn=plain)


def test_a_tabled_steps_weights_tangent_keeps_the_small_product_its_large_ones_leave():
    """`solvers.common._linear`'s derivative in its weights' times, over three unit operands along 2^100,
    -2^100 and 2^-100, is 2^-100: the large products cancel in range and the small one beside them is kept
    (train 1536's F1: each product aligned to the largest binade, the small one read 2^-202, zero)."""
    from jax import lax

    from dew.sampling.solvers.common import _linear

    unit = jnp.ones((1,), jnp.float32)

    def linear(timed):
        row = jnp.stack([lax.stop_gradient(timed), jnp.zeros_like(timed), jnp.zeros_like(timed)], axis=-1)
        return _linear(row, timed, [(unit,), (unit,), (unit,)])

    along = jnp.asarray([2.0 ** 100, -(2.0 ** 100), 2.0 ** -100], jnp.float32)
    _, moved = jax.jvp(linear, (jnp.ones((3,), jnp.float32),), (along,))
    np.testing.assert_array_equal(np.asarray(moved), np.full((1,), 2.0 ** -100, np.float32))


TOP, LEAST = 2.0 ** 127, 2.0 ** -126
"""float32's top binade and its least normal."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("weights", "cotangent", "spread"), [
    ([2.0], [TOP, 0.0, -TOP, 0.0], 0.0),
    ([TOP, 1.0], [TOP, -TOP, LEAST, 0.0], LEAST),
    ([2.0 ** 4], [2.0 ** -130, 0.0, 0.0, 0.0], LEAST),
], ids=["replicated weight, entries cancelling across devices", "a device's least normal past another's",
        "a device's subnormal entry"])
def test_a_tabled_steps_weights_tangent_spreads_a_split_cotangent_as_one_sum(weights, cotangent, spread):
    """Under a checked `jax.shard_map` over two devices, a tabled step's weights' tangents spread a cotangent
    whose entries the map splits back onto a replicated float32 operand as one sum over both devices'
    products, in range wherever it is. A weight replicated over the map's axis, 2, over 2^127 on one device
    and -2^127 on the other: 0 (train 1536's F2: each device's partial weighed first, 2^128 and -2^128 read
    inf and -inf, their pool NaN). Weights 2^127 and 1, one a device, over 2^127 and -2^127 on the first
    and the least normal on the second: the least normal (its head's review: every product aligned under
    the first device's top binade, the second's read 2^-258, zero). A weight of 2^4 over a subnormal entry
    of 2^-130 on one device: the least normal, the entry read from its bits (its head's review: JAX's frexp
    flushed 2^-130 to zero, and the pool read zero)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.sampling.solvers.common import _pulled_by, _typed

    mesh = jax.make_mesh((2,), ("rows",), devices=jax.devices()[:2])
    specs = (PartitionSpec() if len(weights) == 1 else PartitionSpec("rows"), PartitionSpec(None, "rows"),
             PartitionSpec())

    def local(weights, cotangent, operand):
        return _pulled_by(weights, cotangent, ((_typed(operand),),))[0][0]

    spreading = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=PartitionSpec())
    values = (jnp.asarray(weights, jnp.float32), jnp.asarray([cotangent], jnp.float32),
              jnp.zeros((1, 1), jnp.float32))
    placed = [jax.device_put(value, NamedSharding(mesh, spec))
              for value, spec in zip(values, specs, strict=True)]
    pooled = jax.jit(spreading)(*placed)
    assert pooled.dtype == jnp.float32, pooled.dtype
    np.testing.assert_array_equal(np.asarray(pooled), np.full((1, 1), spread, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_tabled_steps_weights_tangent_spreads_onto_an_operand_placed_as_the_operand_is():
    """A tabled step's weights' tangent spreads a cotangent an Explicit axis splits back onto an operand the
    axis replicates, placed as the operand is: replicated, 2 an entry (its head's review: the shift that
    scaled the sum back kept the cotangent's split, which the product took again)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.sampling.solvers.common import _pulled_by

    mesh = jax.make_mesh((2,), ("rows",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    operand = jax.ShapeDtypeStruct((2, 1), jnp.float32, sharding=NamedSharding(mesh, PartitionSpec()))
    with jax.set_mesh(mesh):
        cotangent = jax.device_put(jnp.ones((2, 2), jnp.float32), NamedSharding(mesh, PartitionSpec("rows")))
        spread = jax.jit(lambda cotangent: _pulled_by(jnp.ones((1,), jnp.float32), cotangent,
                                                      ((operand,),))[0][0])(cotangent)
    replicated = NamedSharding(mesh, PartitionSpec())
    assert spread.sharding.is_equivalent_to(replicated, spread.ndim), spread.sharding
    np.testing.assert_array_equal(np.asarray(spread), np.full((2, 1), 2.0, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_tabled_steps_weights_tangent_split_alone_spreads_onto_a_replicated_operand_as_one_sum():
    """Under a checked `jax.shard_map` over two devices, a tabled step's weights' tangents, one a device (2
    and 3), over a replicated cotangent of 2 spread onto a replicated scalar operand: 10 on both, the
    devices' products pooled, where only the cotangent's split chose what was pooled and each device kept
    its own, 4 and 6, which the replicated output refused; and its weights' cotangent each device's own, 2,
    where it came back replicated (row 14380's reviews)."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.sampling.solvers.common import _pulled_by, _typed

    mesh = jax.make_mesh((2,), ("rows",), devices=jax.devices()[:2])
    specs = (PartitionSpec("rows"), PartitionSpec(), PartitionSpec())

    def local(weights, cotangent, operand):
        return _pulled_by(weights, cotangent, ((_typed(operand),),))[0][0]

    spreading = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=PartitionSpec())
    values = (jnp.asarray([2.0, 3.0], jnp.float32), jnp.float32(2.0), jnp.float32(0.0))
    placed = [jax.device_put(value, NamedSharding(mesh, spec))
              for value, spec in zip(values, specs, strict=True)]
    np.testing.assert_array_equal(np.asarray(jax.jit(spreading)(*placed)), np.float32(10.0))
    # Its pullback in the weights each device's own: the cotangent of 1 times the replicated 2, on each.
    _, pulled = jax.vjp(lambda weights: spreading(weights, *placed[1:]), placed[0])
    np.testing.assert_array_equal(np.asarray(pulled(jnp.float32(1.0))[0]), np.full((2,), 2.0, np.float32))


@pytest.mark.mesh(devices=2)
def test_a_tabled_steps_time_derivative_pools_a_replicated_predictions_cotangent_over_split_rows():
    """Under a checked `jax.shard_map` splitting a first-order DPM-Solver step's rows over two devices beside
    a replicated clean prediction of the rows' own local shape, the target time's derivative of the
    prediction's pullback is the clean weight's tangent on both devices' cotangents pooled: -1 (1 + 2) = -3
    a pixel, the map's output replicated (train 1534's F3: a shape-only shortcut left each device's partial
    unpooled, -1 and -2, which the checked map refused as a replicated output)."""
    from jax.sharding import NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("rows",), devices=jax.devices()[:2])
    process = Process(FlowMatchingScheduler(), DirectPredictionTransform())
    solver = DPMSolverMultistep(order=1, algorithm="dpmsolver")
    state = solver.init(jnp.ones((1, 2), jnp.float32), np.asarray([0.75, 0.0], np.float32), process,
                        key=jax.random.key(0))
    t = jnp.full((1,), 0.75, jnp.float32)

    def local(cotangent, clean, end):
        x = jnp.ones_like(cotangent)

        def pulled(end):
            _, back = jax.vjp(lambda clean: solver.step(x, t, end, clean, jnp.zeros_like(x), state,
                                                        jax.random.key(0), process, None)[0], clean)
            return back(cotangent)[0]

        return jax.jvp(pulled, (end,), (jnp.ones_like(end),))[1]

    specs = (PartitionSpec("rows"), PartitionSpec(), PartitionSpec())
    moved = jax.shard_map(local, mesh=mesh, in_specs=specs, out_specs=PartitionSpec())
    cotangent = jax.device_put(jnp.asarray([[1.0, 1.0], [2.0, 2.0]], jnp.float32),
                               NamedSharding(mesh, PartitionSpec("rows")))
    pooled = jax.jit(moved)(cotangent, jnp.full((1, 2), 2.0, jnp.float32), jnp.zeros((1,), jnp.float32))
    np.testing.assert_array_equal(np.asarray(pooled), np.full((1, 2), -3.0, np.float32))


def half_squared_over(value, mean, variance):
    """`|value - mean|**2 / (2 variance)` a row, as written: a Gaussian transition's quadratic term, and its
    KL to a reference of the same variance."""
    return jnp.sum(jnp.square(value - mean), axis=tuple(range(1, value.ndim))) / (2 * variance)


@pytest.mark.parametrize("edge", EDGES)
def test_a_transitions_quadratic_term_holds_every_order(edge):
    """`flow._half_mahalanobis` (a custom JVP whose tangent is the plain formula's, scaled to range): every
    order finite wherever float64 is a normal float32, past where the plain formula overflows, at values,
    means and variances near float32's ends, a value equal to its mean among them (ledger 2383); there,
    at zero, at one and near float32's least normal, under tangents of their own scales and far from them
    (ledger 3331), the second forward derivative and the gradient's forward derivative are the plain
    formula's, |t|**2 / v and t / v, and a first derivative past the old rule's product's range, exactly
    (each a power of two)."""
    from dew.sampling import flow

    def inputs(seed, scale):
        """A seed's value, mean and variance and their direction at `scale`, a value equal to its mean
        among them, and its cotangent."""
        value, centre = normal_draw((2283, seed), (3, 4), (3, 4), scale=scale)
        along = (*normal_draw((2285, seed), (3, 4), (3, 4), scale=scale),
                 positive_draw((2286, seed), (3,), scale))
        return ((value.at[0].set(centre[0]), centre, positive_draw((2284, seed), (3,), scale)), along,
                normal_draw((2287, seed), (3,))[0])

    assert_drawn_contract(flow._half_mahalanobis, inputs, EDGES[edge],
                          f"a transition's quadratic term {edge}", truth_fn=half_squared_over)

    unit = jnp.ones((1,), jnp.float32)
    # A tangent far from its operands' scale among them: a value and mean of 2**-120 under 2**10
    # (ledger 3331).
    for level, scale in ((0.0, 1.0), (1.0, 2.0**10), (2.0**-100, 2.0**-40), (2.0**-120, 2.0**10)):
        at, along = jnp.full((1, 3), level, jnp.float32), jnp.full((1, 3), scale, jnp.float32)

        def term(value, at=at):
            return flow._half_mahalanobis(value, at, unit)

        def moved(value, term=term, along=along):
            return jax.jvp(term, (value,), (along,))[1]

        np.testing.assert_array_equal(np.asarray(jax.jvp(moved, (at,), (along,))[1]), [3 * scale**2])
        gradient = jax.grad(lambda value, term=term: term(value).sum())
        np.testing.assert_array_equal(np.asarray(jax.jvp(gradient, (at,), (along,))[1]),
                                      np.full((1, 3), scale))
    # A residual of 2**100 under a variance of 2**100 along a tangent of 2**100: 3 * 2**100, exactly.
    wide, far = jnp.full((1,), 2.0**100, jnp.float32), jnp.full((1, 3), 2.0**100, jnp.float32)
    first = jax.jvp(lambda value: flow._half_mahalanobis(value, jnp.zeros_like(far), wide), (far,), (far,))[1]
    np.testing.assert_array_equal(np.asarray(first), [3 * 2.0**100])
    # A small coordinate beside a large one, moved alone by a large tangent: 2**-40, exactly, kept.
    mixed = jnp.asarray([[2.0**100, 2.0**-40]], jnp.float32)
    first = jax.jvp(lambda value: flow._half_mahalanobis(value, jnp.zeros_like(mixed), wide), (mixed,),
                    (jnp.asarray([[0.0, 2.0**100]], jnp.float32),))[1]
    np.testing.assert_array_equal(np.asarray(first), [2.0**-40])


@pytest.mark.parametrize("edge", EDGES)
def test_a_transitions_kl_holds_every_order(edge):
    """`GaussianTransition.kl` (`flow._gaussian_kl`, a custom JVP whose tangent is one linear map: its
    forward mode `_kl_tangent`'s, its reverse mode `_kl_pullback`'s, each formed in range): every order
    finite wherever float64 is a normal float32 and the KL as written is, in the mean, the reference and
    the variance, a forward derivative of its gradient included (ledger 2383)."""
    from dew.sampling import flow

    def kl(mean, reference, variance):
        return flow.GaussianTransition(mean, variance).kl(reference)

    def inputs(seed, scale):
        """A seed's mean, reference and variance and their direction at `scale`, and its cotangent."""
        centre, held = normal_draw((2288, seed), (3, 4), (3, 4), scale=scale)
        along = (*normal_draw((2290, seed), (3, 4), (3, 4), scale=scale),
                 positive_draw((2291, seed), (3,), scale))
        drawn = (centre, held, positive_draw((2289, seed), (3,), scale))
        return drawn, along, normal_draw((2292, seed), (3,))[0]

    assert_drawn_contract(kl, inputs, EDGES[edge], f"a transition's KL {edge}", truth_fn=half_squared_over,
                          plain_fn=half_squared_over)


@pytest.mark.parametrize("edge", EDGES)
def test_a_guided_prediction_holds_every_order(edge):
    """`guidance.guide` (`_guided`, a custom JVP: the conditional exactly at a unit scale, the affine
    combination's derivative at every scale): every order finite wherever float64 is a normal float32 and the
    combination as written, unconditional + scale (conditional - unconditional), is, a row's scale one."""
    from dew.sampling import guidance

    scale = jnp.asarray([1.0, 3.5, -0.5, 7.5], jnp.float32)

    def affine(conditional, unconditional, scale):
        return unconditional + scale[:, None] * (conditional - unconditional)

    def inputs(seed, at):
        """A seed's predictions and their direction at `at`, its rows' scales as fixed, and its cotangent."""
        drawn, unguided = normal_draw((2298, seed), (4, 5), (4, 5), scale=at)
        along = (*normal_draw((2299, seed), (4, 5), (4, 5), scale=at), *normal_draw((2300, seed), (4,)))
        return (drawn, unguided, scale), along, normal_draw((2301, seed), (4, 5))[0]

    assert_drawn_contract(guidance.guide, inputs, EDGES[edge], f"a guided prediction {edge}", truth_fn=affine,
                          plain_fn=affine)


def test_a_guided_predictions_derivative_along_its_scale_and_conditional_is_the_affine_ones_at_a_unit_scale():
    """`guidance.guide`'s derivative along its scale and its conditional prediction is the affine
    combination's, one, at every scale, a unit one included, where its value is the conditional exactly; and
    along its scale and its unconditional, minus one (a branch on the unit scale made both zero there: 512
    of 1024 unit-scale elements of a mixed derivative missed)."""
    from dew.sampling import guidance

    conditional, unconditional = normal_draw((2302, 0), (4, 5), (4, 5))
    scale = jnp.asarray([1.0, 3.5, -0.5, 1.0], jnp.float32)
    ones, zeros = jnp.ones_like(conditional), jnp.zeros_like(conditional)

    def along(conditional_direction, unconditional_direction):
        def tangent(scale):
            return jax.jvp(lambda c, u: guidance.guide(c, u, scale), (conditional, unconditional),
                           (conditional_direction, unconditional_direction))[1]
        return jax.jvp(tangent, (scale,), (jnp.ones_like(scale),))[1]

    np.testing.assert_array_equal(np.asarray(along(ones, zeros)), np.ones((4, 5), np.float32))
    np.testing.assert_array_equal(np.asarray(along(zeros, ones)), -np.ones((4, 5), np.float32))


def test_a_guided_predictions_direction_stays_finite_where_its_affine_combination_is():
    """`guidance.guide`'s direction is the affine combination's in its own order, the directions' difference
    formed first, finite wherever that is: two directions of 1e38 at a scale of 4 give 1e38 (weighed apart,
    4 times one less 3 times the other overflows); at a unit scale it is the conditional's direction
    exactly."""
    from dew.sampling import guidance

    huge = jnp.full((2, 3), 1e38, jnp.float32)
    zeros = jnp.zeros((2, 3), jnp.float32)
    scaled = jax.jvp(lambda c, u: guidance.guide(c, u, jnp.asarray([4.0, 1.0], jnp.float32)),
                     (zeros, zeros), (huge, huge))[1]
    np.testing.assert_array_equal(np.asarray(scaled), np.asarray(huge))
