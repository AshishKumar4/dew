"""The GEMM template's derivation at its edges: each degenerate input (no, one or odd rows, rows, a depth or a
width no tile or step divides, a shallow depth, a narrow width, one column, no depth or width) a cell in each
form of call through it (a plain product, matrices side by side, a pair, a prologue and an epilogue on their
sides), dense and grouped, on each GPU family's derivation as `generation.assumed` routes it (interpreted),
its outputs and its forward's, input's and matrices' gradients bitwise XLA's (`grouped_matmul='xla'`) over
small integers, whose sums every route makes exactly."""

import functools
import zlib

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import runnable

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side

EDGES = {
    "no rows": (0, 64, 64),
    "one row": (1, 64, 64),
    "odd rows": (7, 64, 64),
    "rows no tile divides": (72, 64, 64),
    "depth no step divides": (64, 72, 64),
    "shallow depth": (64, 16, 64),
    "no depth": (64, 0, 64),
    "width no tile divides": (64, 64, 72),
    "narrow width": (64, 64, 8),
    "one column": (64, 64, 1),
    "no width": (64, 64, 0),
}
"""Each degenerate input of the derivation: its rows, depth and width."""

RUNS = tuple(name for name in ("sm80", "sm90", "sm100") if runnable(name))
"""The GPUs whose derivations a cell runs, each this process can (`generation_support.runnable`)."""

FORMS = ("plain", "beside", "paired", "hooked")
"""The forms of call a cell takes through its input: a product, matrices side by side (a second of half the
width, at least one column), a pair into two outputs, and a prologue on the depth with an epilogue on the
rows and the columns."""


def _scaled(x, scale):
    return x * scale[None, :]


def _biased(acc, bias, row_scale):
    return (acc + bias[None, :]) * row_scale[:, None]


def _groups(rows: int, dense: bool):
    """A grouped call's sizes over `rows`: three groups, the middle one empty and the first a third (every
    group empty where there are no rows); a dense call's none."""
    if dense:
        return None
    first = rows // 3
    return jnp.asarray([first, 0, rows - first], jnp.int32)


def _operands(rows: int, depth: int, width: int, groups: int, form: str, seed: int) -> dict:
    """Small integers in bf16 (rows, matrices, their sides and the outputs' cotangents), exact in every
    product and sum a route makes."""
    rng = np.random.default_rng(seed)

    def ints(*shape, low=-2, high=3):
        return jnp.asarray(rng.integers(low, high, size=shape), jnp.float32)

    widths = (width, max(width // 2, 1)) if form in ("beside", "paired") else (width,)
    if form == "paired":
        widths = (width, width)
    matrices = tuple(ints(groups, depth, each).astype(jnp.bfloat16) for each in widths)
    return {"rows": ints(rows, depth).astype(jnp.bfloat16), "matrices": matrices,
            "scale": ints(depth, low=1, high=3), "bias": ints(width), "row_scale": ints(rows, low=1, high=3),
            "cotangents": tuple(ints(rows, each) for each in widths)}


def _call(form: str, sizes, dense: bool):
    """The cell's call of `form`: its outputs from the rows, the matrices and the sides."""
    def call(rows, matrices, scale, bias, row_scale):
        held = tuple(matrix[0] for matrix in matrices) if dense else matrices
        options = {"out_dtype": jnp.float32, "interpret_on_cpu": True}
        if form == "plain":
            return (gemm.gemm(rows, held[0], sizes, **options),)
        if form == "beside":
            return tuple(gemm.gemm(rows, held[0], sizes, beside=held[1:], **options))
        if form == "paired":
            return tuple(gemm.gemm(rows, held[0], sizes, paired=held[1], out_dtypes=(jnp.float32,) * 2,
                                   **options))
        return (gemm.gemm(rows, held[0], sizes, prologue=Hook(_scaled, (Side(scale, ("depth",)),)),
                          epilogue=Hook(_biased, (Side(bias, ("columns",)), Side(row_scale, ("rows",)))),
                          **options),)

    return call


def _run(form: str, operands: dict, sizes, dense: bool, kernel: str | None, gpu: str):
    """The call's outputs and every operand's gradient under the outputs' cotangents, on `gpu` as `kernel`
    routes it (None: as derived), as one compiled program (an interpreted kernel's body run whole, not an
    operation at a time)."""
    call = _call(form, sizes, dense)
    differentiated = (operands["rows"], operands["matrices"], operands["scale"], operands["bias"],
                      operands["row_scale"])
    chosen = {} if kernel is None else {"grouped_matmul": kernel}

    def pulled(*differentiated):
        outs, pull = jax.vjp(call, *differentiated)
        return outs, pull(operands["cotangents"][:len(outs)])

    with generation.assumed(gpu), generation.chosen(**chosen):
        return jax.jit(pulled)(*differentiated)


DEGENERATE_CELLS = [*((edge, "hooked") for edge in EDGES),
                    *((edge, form) for edge in ("rows no tile divides", "no width") for form in FORMS
                      if form != "hooked")]
"""Each edge in the hooked form (a prologue on the depth, an epilogue on the rows and columns: every operand
an edge narrows), and the other forms at a partial tile and at no width."""


@pytest.mark.parametrize("dense", [True, False], ids=["dense", "grouped"])
@pytest.mark.parametrize(("edge", "form"), DEGENERATE_CELLS, ids=[f"{e}-{f}" for e, f in DEGENERATE_CELLS])
def test_a_degenerate_call_is_xlas(edge, form, dense):
    """`edge`'s rows, depth and width in `form` (`FORMS`), dense or grouped (`_groups`), on an A100, an H100
    and a B200: the outputs and every gradient bitwise XLA's program's, the call taken by whichever route
    each GPU's derivation gives (a tile, or none and the next route). Dense and grouped are cases apart, each
    within its CI group's time (row 14399: a beside or paired edge took both 121-167 s)."""
    rows, depth, width = EDGES[edge]
    sizes = _groups(rows, dense)
    label = f"{edge} {form} {'dense' if dense else 'grouped'}"
    operands = _operands(rows, depth, width, 1 if dense else 3, form, seed=zlib.crc32(label.encode()))
    reference = _run(form, operands, sizes, dense, "xla", "sm90")
    for gpu in RUNS:
        derived = _run(form, operands, sizes, dense, None, gpu)
        for got, expected in zip(jax.tree.leaves(derived), jax.tree.leaves(reference), strict=True):
            assert (got.shape, got.dtype) == (expected.shape, expected.dtype), f"{label} on {gpu}"
            np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(expected, np.float32),
                                          err_msg=f"{label} on {gpu}")


def test_a_float64_product_of_no_groups_stays_float64_outside_x64():
    """A ragged product of no groups (`precision.accumulated`'s, as `xla_products.ragged_product` binds it)
    over float64 rows and an empty float64 bank made in x64, multiplied after x64's scope ends, no preferred
    dtype: float64 zeros, as JAX types the product, not float32 ones its scope would have asked for (row
    14112's review)."""
    from dew.nn import precision
    from dew.nn.kernels import xla_products

    with jax.enable_x64(new_val=True):
        rows, bank = jnp.ones((8, 4), jnp.float64), jnp.ones((0, 4, 128), jnp.float64)
    sizes = jnp.zeros((0,), jnp.int32)
    out = precision.accumulated(xla_products.ragged_product(rows, bank), rows, bank, sizes)
    assert out.dtype == np.dtype(np.float64) and out.shape == (8, 128)
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128)))


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("weak", [False, True], ids=["strong", "weak"])
def test_an_eager_product_of_no_groups_lands_on_its_operands_mesh(weak):
    """A ragged product of no groups called eagerly outside any mesh context over a bank its two Explicit
    devices split by its width, the rows and sizes committed to the same mesh
    (`xla_products.placed_ragged_dot`): its zeros made on those devices at the product's placement, its
    columns split as the bank's (train 1484's review: zeros allocated at the abstract mesh were refused);
    over weakly typed operands, weak as JAX types the product, so beside bfloat16 the sum stays bfloat16
    (its confirm)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import xla_products

    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Explicit,), devices=jax.devices()[:2])

    def filled(shape, value):
        return jnp.full(shape, value) if weak else jnp.full(shape, value, jnp.float32)

    rows = jax.device_put(filled((8, 4), 1.0), NamedSharding(mesh, PartitionSpec()))
    bank = jax.device_put(filled((0, 4, 128), 1.0), NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
    sizes = jax.device_put(jnp.full((0,), 0) if weak else jnp.zeros((0,), jnp.int32),
                           NamedSharding(mesh, PartitionSpec()))
    out = xla_products.placed_ragged_dot(rows, bank, sizes,
                                         preferred_element_type=None if weak else jnp.float32)
    if weak:
        assert out.weak_type and (out + jnp.ones((8, 128), jnp.bfloat16)).dtype == jnp.bfloat16
    placed = out.sharding
    assert isinstance(placed, NamedSharding) and placed.mesh == mesh and placed.spec[-1] == "tensor"
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


@pytest.mark.mesh(devices=2)
def test_a_jitted_product_of_no_groups_over_a_closed_over_bank_keeps_its_placement():
    """A ragged product of no groups jitted over its rows in the mesh's context, its bank and sizes a
    closure's concrete arrays its two Explicit devices split by width: its zeros placed as the bank's
    columns, no mesh entered while JAX traces (train 1490's review K-F1: `jax.set_mesh` inside the trace
    was refused, the mesh already in scope)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import xla_products

    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Explicit,), devices=jax.devices()[:2])
    bank = jax.device_put(jnp.ones((0, 4, 128), jnp.float32), NamedSharding(mesh, PartitionSpec(None, None,
                                                                                                "tensor")))
    sizes = jax.device_put(jnp.zeros((0,), jnp.int32), NamedSharding(mesh, PartitionSpec()))
    rows = jax.device_put(jnp.ones((8, 4), jnp.float32), NamedSharding(mesh, PartitionSpec()))
    with jax.set_mesh(mesh):
        out = jax.jit(lambda rows: xla_products.placed_ragged_dot(rows, bank, sizes,
                                                                  preferred_element_type=jnp.float32))(rows)
    placed = out.sharding
    assert isinstance(placed, NamedSharding) and placed.spec[-1] == "tensor"
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


@pytest.mark.parametrize("dtype", [jnp.bfloat16, jnp.float16], ids=["bf16", "f16"])
def test_an_eager_product_of_no_groups_holds_where_half_float_sums_are_refused(dtype):
    """A ragged product of no groups over half-float rows and bank, called eagerly with
    `jax_allow_f16_reductions` off (`xla_products.placed_ragged_dot`): its zeros +0 of the product's shape
    and type, where the zeros read from their operands had summed half floats, which that flag refuses
    (train 1509's K-F1)."""
    from jax._src import config as jax_config

    from dew.nn.kernels import xla_products

    with jax_config.allow_f16_reductions(new_val=False):
        out = xla_products.placed_ragged_dot(jnp.ones((8, 4), dtype), jnp.ones((0, 4, 128), dtype),
                                             jnp.zeros((0,), jnp.int32))
    assert out.dtype == dtype and out.shape == (8, 128)
    got = np.asarray(out, np.float32)
    np.testing.assert_array_equal(got, np.zeros_like(got))
    assert not np.signbit(got).any()


def test_an_eager_product_of_no_groups_over_bools_is_its_false_zeros():
    """A ragged product of no groups over boolean rows and bank, called eagerly
    (`xla_products.placed_ragged_dot`, no preferred dtype: JAX types it bool): its zeros false, of the
    product's shape and type (theme 26's review: the zeros read from their operands summed bools, which a sum
    takes not)."""
    from dew.nn.kernels import xla_products

    out = xla_products.placed_ragged_dot(jnp.ones((8, 4), jnp.bool_), jnp.ones((0, 4, 128), jnp.bool_),
                                         jnp.zeros((0,), jnp.int32))
    assert out.dtype == jnp.bool_ and out.shape == (8, 128)
    assert not np.asarray(out).any()


def _no_groups_derivatives(how, rows, bank, sizes):
    """A ragged product of no groups' value and derivative taken eagerly by `how`: a JVP in both operands
    (`jvp`; under `jax.disable_jit`, `jvp unjitted`) or a batch of two of its rows (`vmap`): `(value,
    derivative)`."""
    from dew.nn.kernels import xla_products

    def product(rows, bank):
        return xla_products.placed_ragged_dot(rows, bank, sizes, preferred_element_type=jnp.float32)

    if how.startswith("jvp"):
        moves = (jnp.ones_like(rows), jnp.ones_like(bank))
        with jax.disable_jit(how == "jvp unjitted"):
            return jax.jvp(product, (rows, bank), moves)
    batched = jax.vmap(lambda rows: product(rows, bank))(jnp.stack([rows, rows]))
    return batched[0], batched


DERIVATIVES = ("jvp", "jvp unjitted", "vmap")
"""Each eager transformation `_no_groups_derivatives` takes a product of no groups through."""


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("how", DERIVATIVES)
def test_an_eager_derivative_of_a_product_of_no_groups_lands_on_its_operands_device(how):
    """A ragged product of no groups over operands committed to the second of two devices, the first the
    default, transformed eagerly (`xla_products.placed_ragged_dot`): its value and its derivative committed
    to its operands' device, where JAX places a product of them (train 1493's review K-F1: under an eager
    transformation its zeros were made uncommitted on the default device)."""
    device = jax.devices()[1]
    rows, bank, sizes = jax.device_put((jnp.ones((8, 4), jnp.float32), jnp.ones((0, 4, 128), jnp.float32),
                                        jnp.zeros((0,), jnp.int32)), device)
    value, derivative = _no_groups_derivatives(how, rows, bank, sizes)
    for each in (value, *jax.tree.leaves(derivative)):
        assert each.devices() == {device} and each.committed
        np.testing.assert_array_equal(np.asarray(each), np.zeros(each.shape, np.float32))


@pytest.mark.mesh(devices=2)
def test_an_eager_product_of_no_groups_on_an_auto_mesh_lands_on_its_devices():
    """A ragged product of no groups called eagerly outside any mesh context over operands placed on a mesh
    of two Auto devices: its zeros made on both, as a product of them would be (`sharding.placed_zeros`'s
    review: an Auto mesh's operands' zeros were made on the default device alone)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import xla_products

    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Auto,), devices=jax.devices()[:2])
    rows, bank, sizes = (jax.device_put(operand, NamedSharding(mesh, PartitionSpec()))
                         for operand in (jnp.ones((8, 4), jnp.float32), jnp.ones((0, 4, 128), jnp.float32),
                                         jnp.zeros((0,), jnp.int32)))
    out = xla_products.placed_ragged_dot(rows, bank, sizes, preferred_element_type=jnp.float32)
    assert out.devices() == set(mesh.devices.flat)
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


@pytest.mark.mesh(devices=2)
def test_an_eager_product_of_no_groups_lands_on_its_operands_device():
    """A ragged product of no groups called eagerly over operands committed to the second of two devices,
    the first the default (`xla_products.placed_ragged_dot`): its zeros committed to its operands' device,
    where JAX places a product of them (row 14112's second review: they were made on the default device;
    its third: uncommitted there)."""
    from dew.nn.kernels import xla_products

    device = jax.devices()[1]
    rows, bank, sizes = jax.device_put((jnp.ones((8, 4), jnp.float32), jnp.ones((0, 4, 128), jnp.float32),
                                        jnp.zeros((0,), jnp.int32)), device)
    out = xla_products.placed_ragged_dot(rows, bank, sizes, preferred_element_type=jnp.float32)
    assert out.devices() == {device} and out.committed
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


STACKED = {"no depth": (0, 8), "no width": (8, 0), "a layer's first groups": (64, 128)}
"""A stacked bank's depth and width: none of either, and whole tiles'."""


def test_a_dense_kernel_gradients_split_computes_its_tables_on_the_host():
    """A dense kernel gradient split over its depth (the 4B key projection's, three runs at 128 x 256 on a
    GH200, M-NG-90) states its runs' group tables as constants of its launch (`row_tiles.static`): every
    operand its Mosaic GPU launch takes is the call's own or a constant, none computed beside it, where traced
    its tables took a sort and a fused reduction of 2.4 us beside a 62 us kernel."""
    import jax.extend.core as jcore

    from dew.nn import programs
    from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

    split = functools.partial(
        mosaic_gpu.tgmm, group_sizes=jnp.asarray([8192], jnp.int32), out_dtype=jnp.float32,
        multiprocessors=132, dense=True,
        tiles=tiling.Tiles(128, 256, 64, 4, 4, warpgroups=2, cluster=2, family="wgmma", splits=3))
    with generation.assumed("sm90"):
        program = jax.make_jaxpr(split)(jax.ShapeDtypeStruct((8192, 2560), jnp.bfloat16),
                                        jax.ShapeDtypeStruct((8192, 1024), jnp.bfloat16))
    flat = programs.flattened(program.jaxpr)[0]
    given = {*flat.invars, *flat.constvars}
    (launch,) = (eqn for eqn in flat.eqns if eqn.primitive.name == "mpmd_map")
    computed = [var for var in launch.invars if not isinstance(var, jcore.Literal) and var not in given]
    assert not computed, computed

