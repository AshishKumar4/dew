"""Which program each mode of differentiation runs through `generation.linear_tangent`: forward mode the
portable arithmetic's tangent, reverse mode the backward kernel, however a jit, a shard_map, a scan, a
remat or a vmap stages the call."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.derivatives import KernelGlue
from dew.nn.kernels import generation


def tripled(x, index):
    """Three times `x`, whose backward kernel returns four times the cotangent, not the portable
    arithmetic's pullback, so a gradient says by its value which program ran: 4 the backward kernel, 3
    the portable arithmetic's. The forward kernel has no derivative of its own (a stop_gradient), so a
    tangent of 3 is the portable arithmetic's. `index`, an integer operand, takes float0's cotangent."""
    return generation.linear_tangent(
        lambda x, index: (jax.lax.stop_gradient(3 * x), ()),
        lambda saved, operands, cotangent: (4 * cotangent, np.zeros(operands[1].shape, jax.dtypes.float0)),
        lambda x, index: 3 * x, kind=KernelGlue())(x, index)


def summed(x, index):
    return tripled(x, index).sum()


def squared(x):
    """`x` squared through a kernel whose derivative runs its forward held still (`nested` off): its forward
    `x^2` saving `x`, its backward twice the saved `x` times the cotangent, its portable arithmetic `x^2`."""
    return generation.linear_tangent(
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


def test_a_linear_maps_batched_pullback_sums_after_it_pulls_back():
    """A linear map that quarters its operand (`generation.linear_map`), shared by two lanes of a `jax.vmap`,
    transposed at float32 cotangents of `2^127` each: `2^126`, each lane's cotangent pulled back before the
    batch's sum, where summed first the sum overflowed to infinity before its quarter (base review 7fa8fe6c2
    F1); a narrowing pullback asks for the sum first itself (`summed_first`, an exact widening's)."""
    from dew.nn.kernels.generation import linear_map

    def quartered(x):
        return linear_map(lambda _, moving: moving * 0.25, lambda _, cotangent: cotangent * 0.25, (), x)

    lanes = jax.vmap(quartered, in_axes=None, axis_size=2)
    (pulled,) = jax.linear_transpose(lanes, jnp.float32(1.0))(jnp.full((2,), 2.0 ** 127, jnp.float32))
    assert pulled.dtype == jnp.float32 and float(pulled) == 2.0 ** 126


def test_a_linear_maps_batched_pullback_sums_each_cotangent_in_its_own_type():
    """A linear map of a float64 operand (`generation.linear_map`), shared by two lanes of a `jax.vmap`,
    transposed after each lane pulls back (not `summed_first`): the batch's float64 cotangents of `2^127`
    summed as float64 to `2^128` whether the pullback runs in x64 or outside it, never as float32 first (an
    infinity; row 14083's review); and a bfloat16 lane's sum in bfloat16, bit for bit JAX's own transpose
    of the batch's broadcast (`lax.reduce_sum`, Train 1474's review)."""
    from dew.nn.kernels.generation import linear_map

    def kept(x):
        return linear_map(lambda _, moving: moving, lambda _, cotangent: cotangent, (), x)

    with jax.enable_x64(new_val=True):
        _, pull = jax.vjp(jax.vmap(kept, in_axes=None, axis_size=2), jnp.float64(1.0))
        lanes = jnp.full((2,), 2.0 ** 127, jnp.float64)
        (inside,) = pull(lanes)
    (outside,) = pull(lanes)
    for found in (inside, outside):
        assert found.dtype == jnp.float64 and float(found) == 2.0 ** 128
    small = jnp.asarray([1.0, 2.0 ** -8, 2.0 ** -8], jnp.bfloat16)
    (ours,), (theirs,) = (jax.linear_transpose(jax.vmap(f, in_axes=None, axis_size=3), small[0])(small)
                          for f in (kept, lambda x: x))
    assert ours.dtype == jnp.bfloat16
    assert np.asarray(ours).view(np.uint16) == np.asarray(theirs).view(np.uint16)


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
def test_a_pullback_whose_random_bits_partitioning_its_batchs_size_chooses_is_refused():
    """A linear map scaled by random bits drawn from a key it holds, their Threefry partitioning chosen by
    its batch's size (`jax.threefry_partitionable(lax.axis_size(...) == 3)`, an equation's context, not its
    parameters), three lanes a device of a batch named "data" within a checked `shard_map` over two
    devices' "data": refused (`lanes.ShadowedBatchRefused`), the two traces' bits equations alike but their
    contexts two, which lower to two algorithms (the theme's review)."""
    from jax.sharding import AxisType, PartitionSpec as P

    from dew.nn.kernels.generation import linear_map
    from dew.nn.kernels.lanes import ShadowedBatchRefused

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def scaled(key, x):
        with jax.threefry_partitionable(jax.lax.axis_size("data") == 3):
            return x * jax.random.bits(key, x.shape).astype(jnp.float32)

    def lane(key, x):
        return linear_map(lambda key, x: scaled(key, x), scaled, key, x)

    local = jax.shard_map(jax.vmap(lane, in_axes=(None, 0), axis_name="data"), mesh=mesh,
                          in_specs=(P(), P("data")), out_specs=P("data"))
    keys = jax.random.key(0)
    with pytest.raises(ShadowedBatchRefused):
        jax.grad(lambda x: local(keys, x).sum())(jnp.ones((6, 4), jnp.float32))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("names", [("data",), ("data", None)],
                         ids=["named as the mesh", "nested in one named as the mesh"])
def test_a_pullback_summing_over_the_mesh_itself_under_a_batch_named_as_its_axis_is_refused(names):
    """The shared operand's linear map of `_shared_operand_pulled`, its pullback summing its partial to `x`'s
    type over the mesh's "data" itself, under a batch named "data", or an anonymous one within it: refused
    (`lanes.ShadowedBatchRefused`), where its partial-returning pullback is not, since under the name
    its sum reads the lanes and unnamed the devices, so no mapping of its lanes runs as the map's apply's
    names do (row 14342)."""
    from dew.nn.kernels.lanes import ShadowedBatchRefused

    with pytest.raises(ShadowedBatchRefused):
        _shared_operand_pulled([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0][:2 ** (len(names) + 1)], names,
                               own_sum=True)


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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("within", ["body", "call", "map", "kernel"],
                         ids=["in its body", "in a call within it", "in a linear map within it",
                              "in a kernel within it"])
def test_a_batch_named_as_the_meshs_axis_refuses_a_pullback_reading_its_lanes(within):
    """A linear map `x (1 + i)` of each lane `i` of a batch named as the mesh's axis ("data", within a checked
    `shard_map` over it, two lanes a device; `lax.axis_index` in its apply and its pullback alike, the
    pullback's in its body, in a call within it, in a linear map's apply within it, its program staged
    apart, or in a Pallas kernel within it, which Mosaic GPU reads as the device's place, its `shard_map`
    unchecked as JAX's distributed kernels run): its lanes mapped
    unnamed so the map's sums read the mesh, its pullback would read each device's place, `[1, 1]` and
    `[2, 2]`, for the lanes' `[1, 2]`: refused (`lanes.ShadowedBatchRefused`), where the gradient was
    silently wrong (Train 1518's review, row 14278, `lanes._shadowed`; the kernel's, batch 27's head
    review)."""
    from jax.experimental import pallas as pl
    from jax.sharding import AxisType, PartitionSpec as P

    from dew.nn.kernels.generation import linear_map
    from dew.nn.kernels.lanes import ShadowedBatchRefused

    mesh = jax.make_mesh((2,), ("data",), axis_types=(AxisType.Auto,), devices=jax.devices()[:2])

    def scaled(x):
        return x * (1.0 + jax.lax.axis_index("data"))

    def nested(cotangent):
        return linear_map(lambda _, x: scaled(x), lambda _, cotangent: cotangent, cotangent, cotangent)

    def kernel(cotangent):
        def body(cotangent_ref, out_ref):
            out_ref[...] = scaled(cotangent_ref[...])

        return pl.pallas_call(body, out_shape=jax.ShapeDtypeStruct(cotangent.shape, cotangent.dtype),
                              interpret=True)(cotangent)

    pulled = {"body": scaled, "call": jax.jit(scaled), "map": nested, "kernel": kernel}[within]

    def lane(x):
        return linear_map(lambda _, x: scaled(x), lambda _, cotangent: pulled(cotangent), x, x)

    local = jax.shard_map(jax.vmap(lane, axis_name="data"), mesh=mesh, in_specs=P("data"),
                          out_specs=P("data"), check_vma=within != "kernel")
    with pytest.raises(ShadowedBatchRefused):
        jax.grad(lambda x: local(x).sum())(jnp.ones((4, 8), jnp.float32))


