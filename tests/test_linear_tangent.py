"""Which program each mode of differentiation runs through `derivatives.linear_tangent`: forward mode the
portable arithmetic's tangent, reverse mode the backward kernel, however a jit, a shard_map, a scan, a
remat or a vmap stages the call."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import linear_tangent
from dew.nn.kernels import generation


def tripled(x, index):
    """Three times `x`, whose backward kernel returns four times the cotangent, not the portable
    arithmetic's pullback, so a gradient says by its value which program ran: 4 the backward kernel, 3
    the portable arithmetic's. The forward kernel has no derivative of its own (a stop_gradient), so a
    tangent of 3 is the portable arithmetic's. `index`, an integer operand, takes float0's cotangent."""
    return linear_tangent(
        lambda x, index: (jax.lax.stop_gradient(3 * x), ()),
        lambda saved, operands, cotangent: (4 * cotangent, np.zeros(operands[1].shape, jax.dtypes.float0)),
        lambda x, index: 3 * x, kind=KernelGlue())(x, index)


def summed(x, index):
    return tripled(x, index).sum()


def squared(x):
    """`x` squared through a kernel whose derivative runs its forward held still (`nested` off): its forward
    `x^2` saving `x`, its backward twice the saved `x` times the cotangent, its portable arithmetic `x^2`."""
    return linear_tangent(
        lambda x: (jax.lax.stop_gradient(x * x), jax.lax.stop_gradient(x)),
        lambda saved, operands, cotangent: (2 * saved * cotangent,),
        lambda x: x * x, kind=KernelGlue(), nested=False)(x)


def _orders(square):
    """Each higher-order derivative of the loss `sum(square(x)^2)`, nonlinear in `square`'s output, along a
    direction: the Hessian's product with it by `jax.jvp` of the gradient and by the gradient of the
    gradient's product with it, `12 x^2` times it, and the third derivative twice along it, `24 x` times its
    square."""
    def loss(x):
        return jnp.sum(square(x) ** 2)

    def forward_over_reverse(x, direction):
        return jax.jvp(jax.grad(loss), (x,), (direction,))[1]

    return {
        "forward over reverse": forward_over_reverse,
        "reverse over reverse": lambda x, direction: jax.grad(
            lambda x: jnp.vdot(jax.grad(loss)(x), direction))(x),
        "third order": lambda x, direction: jax.jvp(
            lambda x: forward_over_reverse(x, direction), (x,), (direction,))[1],
    }


ORDERS = {label: (dew, _orders(lambda x: x * x)[label]) for label, dew in _orders(squared).items()}
"""Each order's Dew arm, through `squared`'s kernel, beside its reference, through the portable `x * x`."""

SEEDS = {"forward over reverse": 8, "reverse over reverse": 16, "third order": 8}
"""Each order's declared seeds, sized paired (`seeds_for` with its Dew arm) at 1d187ee02f6 on armada."""


def _shared_operand_pulled(rows, names: tuple, *, own_sum: bool):
    """The cotangent of `x` from a linear map `r · x` batched (`jax.vmap`, two lanes a device, a level of
    `names`, outermost first) over residuals `rows` a checked `shard_map` over two devices' "data" splits, `x`
    shared by the lanes and every device, its pullback returning each device's partial or, `own_sum`,
    summing it to `x`'s type itself (`sharding.summed_to`, as a scan's or a factored GEMM's does)."""
    from jax.sharding import AxisType, PartitionSpec as P

    from dew.nn.kernels.generation import linear_map
    from dew.nn.sharding import summed_to

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    residuals = jnp.asarray(rows, jnp.float32)[:, None]

    def pullback(held, cotangent):
        row, x = held
        return summed_to(row * cotangent, x) if own_sum else row * cotangent

    def lane(row, x):
        return linear_map(lambda held, x: held[0] * x, pullback, (row, x), x)

    def scaled(rows, x):
        mapped = lane
        for name in reversed(names):
            mapped = jax.vmap(mapped, in_axes=(0, None), axis_name=name)
        return mapped(rows.reshape(*(2,) * len(names), 1), x).reshape(-1, 1)

    local = jax.shard_map(scaled, mesh=mesh, in_specs=(P("data"), P()), out_specs=P("data"))
    out, pull = jax.vjp(lambda x: local(residuals, x), jnp.ones((1,), jnp.float32))
    (pulled,) = pull(jnp.ones_like(out))
    return pulled


def test_an_operand_held_still_takes_no_infinite_factor_into_the_curvature():
    """A kernel whose derivative runs its forward held still (`nested` off), its portable arithmetic
    `x^2 + sqrt(side)` at a side of zeros no derivative takes (as an attention's prologue reads a side through
    a square root): forward over reverse of the loss `sum(out^2)` along ones is `12 x^2`, the side's zero
    direction held still rather than met by the square root's infinite factor at zero, `0 * inf`'s NaN."""
    side = jnp.zeros((4,), jnp.float32)

    def rooted(x):
        return linear_tangent(
            lambda x, side: (jax.lax.stop_gradient(x * x + jnp.sqrt(side)), jax.lax.stop_gradient(x)),
            lambda saved, operands, cotangent: (2 * saved * cotangent, jnp.zeros_like(operands[1])),
            lambda x, side: x * x + jnp.sqrt(side), kind=KernelGlue(), nested=False)(x, side)

    x = jnp.arange(1.0, 5.0, dtype=jnp.float32)
    curvature = jax.jvp(jax.grad(lambda x: jnp.sum(rooted(x) ** 2)), (x,), (jnp.ones_like(x),))[1]
    np.testing.assert_array_equal(np.asarray(curvature), np.asarray(12 * x ** 2))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("rows", "summed", "names", "own_sum"), [
    ([2.0 ** 127, 2.0 ** 127, -(2.0 ** 127), -(2.0 ** 127)], 0.0, (None,), False),
    ([2.0 ** 127, 2.0 ** 127, -(2.0 ** 127), -(2.0 ** 127)], 0.0, (None,), True),
    ([1.0, 2.0, 3.0, 4.0], 10.0, ("data",), False),
    ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], 36.0, ("data", None), False)],
    ids=["cancelling-partial pullback", "cancelling-pullback summing itself",
         "named as the mesh-partial pullback", "nested in one named as the mesh-partial pullback"])
def test_a_batched_linear_maps_shared_operand_sums_each_lane_across_devices_first(rows, summed, names,
                                                                                   own_sum):
    """A linear map `r · x` batched over residuals a checked `shard_map` splits, `x` shared by the lanes and
    every device (`_shared_operand_pulled`): each lane's cotangent of `x` summed across the devices before
    the lanes add (`lanes.batched_pullback`), as the map's unbatched transpose sums it, so a lane's
    partials `2^127` on one device and `-2^127` on the other cancel to 0, where the lanes added first read
    `2^128` and `-2^128`, inf on each device, and their sum NaN (train 1511's review), whether the pullback
    returns each device's partial or sums it itself; and under a batch named as the mesh's axis, or an
    anonymous one within it, a pullback returning partials summed over the mesh's devices, not the batch's
    lanes, as the gradient of `Σ r` (train 1511's second and third reviews): its lanes mapped unnamed, a
    program that runs as under the name, the map's own sum after them reading the mesh."""
    pulled = _shared_operand_pulled(rows, names, own_sum=own_sum)
    np.testing.assert_array_equal(np.asarray(pulled), np.full((1,), summed, np.float32))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("captured", [False, True], ids=["by a literal", "by a captured array"])
def test_a_pullback_reading_its_batchs_size_under_a_name_the_mesh_shares_is_refused(captured):
    """A linear map scaled by its batch's size (`lax.axis_size`, its apply and its pullback alike), or by
    one of two arrays it closes over, of 3s and 2s, which that size chooses (`captured`), three lanes a
    device of a batch named "data" within a checked `shard_map` over two devices' "data": refused
    (`lanes.ShadowedBatchRefused`), where its pullback scaled by the mesh's 2 for the apply's 3, the size
    folding as it traced, which no equation holds (Train 1536's review F2, row 14342), and where a key
    erasing a constant's identity read the two arrays' programs alike (the head's review)."""
    from jax.sharding import AxisType, PartitionSpec as P

    from dew.nn.kernels.generation import linear_map
    from dew.nn.kernels.lanes import ShadowedBatchRefused

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])
    threes, twos = jnp.full((4,), 3.0, jnp.float32), jnp.full((4,), 2.0, jnp.float32)

    def scaled(x):
        size = jax.lax.axis_size("data")
        return x * ((threes if size == 3 else twos) if captured else size)

    def lane(x):
        return linear_map(lambda _, x: scaled(x), lambda _, cotangent: scaled(cotangent), x, x)

    local = jax.shard_map(jax.vmap(lane, axis_name="data"), mesh=mesh, in_specs=P("data"),
                          out_specs=P("data"))
    with pytest.raises(ShadowedBatchRefused):
        jax.grad(lambda x: local(x).sum())(jnp.ones((6, 4), jnp.float32))


def test_a_linear_maps_tangent_in_its_residuals_and_operand_keeps_an_output_its_residuals_do_not_reach():
    """`linear_map` of `x` with residual `r`, `(r x, 2 x)`, differentiated in both: its tangent the map of
    `dx` beside its own derivative in `r` (`dr x`), whose second output no residual direction reaches, a
    symbolic zero dropped beside the map's `2 dx`: `(r dx + dr x, 2 dx)`. A two-step walk `s1 = m1 s0 + u1`,
    `s2 = m2 s1 + u2` whose `apply` holds its coefficients still (a kernel's, no derivative of its own in
    them) takes its tangent in them as the walk driven by `dm1 s0` and `dm2 s1` (`residual_tangent`), its
    second order in them the map again, `2 dm1 dm2 s0`, where `apply`'s own derivative in them is zero; a
    bilinear map of such an `apply` (`bilinear_map`) its cross second order, `2 dr dx`, the map again."""
    def mapped(r, x):
        return generation.linear_map(lambda held, x: (held * x, 2.0 * x),
                                     lambda held, cotangent: held * cotangent[0] + 2.0 * cotangent[1], r, x)

    r, x = jnp.asarray([3.0, -1.0], jnp.float32), jnp.asarray([2.0, 5.0], jnp.float32)
    dr, dx = jnp.asarray([0.5, 4.0], jnp.float32), jnp.asarray([-1.0, 0.25], jnp.float32)
    _, (first, second) = jax.jvp(mapped, (r, x), (dr, dx))
    np.testing.assert_array_equal(np.asarray(first), np.asarray([-2.0, 19.75], np.float32))
    np.testing.assert_array_equal(np.asarray(second), np.asarray(2.0 * dx))

    def walked(m, s0):
        def apply(m, moving):
            (m1, m2), (s0, u1, u2) = jax.lax.stop_gradient(m), moving
            s1 = m1 * s0 + u1
            return s1, m2 * s1 + u2

        def pullback(m, cotangent):
            c1 = cotangent[0] + m[1] * cotangent[1]
            return m[0] * c1, c1, cotangent[1]

        def driven(m, dm, moving, output):
            return walk(m, tuple(jnp.zeros_like(each) if d is None else d * state for each, d, state in
                                 zip(moving, (None, *dm), (None, moving[0], output[0]), strict=True)))

        def walk(m, moving):
            return generation.linear_map(apply, pullback, m, moving, residual_tangent=driven)

        return walk(m, (s0, jnp.zeros_like(s0), jnp.zeros_like(s0)))[1]

    m, d, s0 = (x, r), (dr, dx), jnp.asarray([1.5, -2.0], jnp.float32)
    curvature = jax.jvp(lambda m: jax.jvp(lambda m: walked(m, s0), (m,), (d,))[1], (m,), (d,))[1]
    np.testing.assert_array_equal(np.asarray(curvature), np.asarray(2.0 * dr * dx * s0))

    def product(r, x):
        return generation.bilinear_map(lambda r, x: jax.lax.stop_gradient(r) * jax.lax.stop_gradient(x),
                                       lambda x, cotangent: x * cotangent, lambda r, cotangent: r * cotangent,
                                       r, x)

    crossed = jax.jvp(lambda r, x: jax.jvp(product, (r, x), (dr, dx))[1], (r, x), (dr, dx))[1]
    np.testing.assert_array_equal(np.asarray(crossed), np.asarray(2.0 * dr * dx))
