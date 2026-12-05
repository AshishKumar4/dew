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

GPUS = ("sm80", "sm90", "sm100")
"""The GPUs whose derivations a cell runs: an A100's, an H100's and a B200's."""

RUNS = tuple(name for name in GPUS if runnable(name))
"""Those this process can run (`generation_support.runnable`)."""

FORMS = ("plain", "beside", "paired", "hooked")
"""The forms of call a cell takes through its input: a product, matrices side by side (a second of half the
width, at least one column), a pair into two outputs, and a prologue on the depth with an epilogue on the
rows and the columns."""

CELLS = [(edge, form, (e + f) % 2 == 0, GPUS[(2 * e + f) % 3])
         for e, edge in enumerate(EDGES) for f, form in enumerate(FORMS)]
"""Each edge in each form, dense or grouped and on one GPU's derivation by turns, so that every pair of an
edge, a form, a layout and a GPU meets in some cell (a covering of their pairs): 44 cells of one GPU each,
where every edge, form and layout on all three GPUs took 88 cells of three."""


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


@pytest.mark.parametrize(("edge", "form", "dense", "gpu"), CELLS,
                         ids=[f"{edge}-{form}-{'dense' if dense else 'grouped'}-{gpu}"
                              for edge, form, dense, gpu in CELLS])
def test_a_degenerate_call_is_xlas(edge, form, dense, gpu):
    """`edge`'s rows, depth and width in `form` (`FORMS`), dense or grouped (`_groups`), on `gpu`'s
    derivation (`CELLS`): the outputs and every gradient bitwise XLA's program's, the call taken by whichever
    route the GPU's derivation gives (a tile, or none and the next route)."""
    if gpu not in RUNS:
        pytest.skip(f"this process runs no {gpu} derivation")
    rows, depth, width = EDGES[edge]
    sizes = _groups(rows, dense)
    label = f"{edge} {form} {'dense' if dense else 'grouped'}"
    operands = _operands(rows, depth, width, 1 if dense else 3, form, seed=zlib.crc32(label.encode()))
    reference = _run(form, operands, sizes, dense, "xla", "sm90")
    derived = _run(form, operands, sizes, dense, None, gpu)
    for got, expected in zip(jax.tree.leaves(derived), jax.tree.leaves(reference), strict=True):
        assert (got.shape, got.dtype) == (expected.shape, expected.dtype), f"{label} on {gpu}"
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(expected, np.float32),
                                      err_msg=f"{label} on {gpu}")


def test_a_product_of_no_groups_is_its_zeros_and_compiles_for_a_gpu():
    """A grouped product of a bank of no matrices (`[0, depth, width]`, group sizes `[0]`) over no rows,
    forward and both gradients: its zeros on this CPU, and its program compiled by XLA for a compile-only
    H100, where a ragged dot of no groups failed its compile (row 14112: a forward's legalization left its
    result unmaterialized, the kernel gradient's contraction aborted the process; a bank of no experts on a
    GH200). `precision.accumulated` forms no ragged dot of no groups."""
    from kernel_compile import lowered_for

    x, w = jnp.ones((0, 512), jnp.bfloat16), jnp.ones((0, 512, 128), jnp.bfloat16)
    sizes = jnp.zeros((0,), jnp.int32)

    def pulled(x, w):
        out, pull = jax.vjp(lambda x, w: gemm.gemm(x, w, sizes, out_dtype=jnp.float32), x, w)
        return (out, *pull(jnp.ones_like(out)))

    out, d_x, d_w = jax.jit(pulled)(x, w)
    for found, shape in ((out, (0, 128)), (d_x, (0, 512)), (d_w, (0, 512, 128))):
        assert found.shape == shape
        np.testing.assert_array_equal(np.asarray(found, np.float32), np.zeros(shape, np.float32))
    specs = tuple(jax.ShapeDtypeStruct(operand.shape, operand.dtype) for operand in (x, w))
    lowered_for(pulled, specs, "sm90").compile()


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
def test_a_product_of_no_groups_keeps_its_explicit_placement_beside_an_auto_axis():
    """A ragged product of no groups whose empty bank an Explicit 'tensor' axis splits by its width, on a mesh
    that holds an Auto axis too, jitted: its zeros split by the width as the product would be, where a
    shape's evaluation dropped the placement beside the Auto axis (row 14112's review)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    from dew.nn.kernels import xla_products

    mesh = jax.make_mesh((2, 1), ("tensor", "data"), axis_types=(AxisType.Explicit, AxisType.Auto),
                         devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        bank = jax.device_put(jnp.ones((0, 4, 128), jnp.float32),
                              NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
        out = jax.jit(lambda rows, bank: xla_products.xla_ragged_dot(rows, bank, jnp.zeros((0,), jnp.int32)))(
            jnp.ones((8, 4), jnp.float32), bank)
    assert out.sharding.spec == PartitionSpec(None, "tensor")
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 128), np.float32))


def test_a_batched_ragged_product_of_no_groups_is_its_zeros_and_compiles_for_a_gpu():
    """A ragged dot batched over a leading axis (its group sizes `[batch, groups]`) of no groups, through
    `precision.accumulated`: its zeros, compiled by XLA for a compile-only H100, whose compile of the batched
    ragged dot of no groups failed as the plain one's did (row 14112's review: its group count the sizes'
    last axis)."""
    from kernel_compile import lowered_for

    from dew.nn import precision

    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((2,), (2,)), ((0,), (1,))),
                                                lhs_ragged_dimensions=(1,), rhs_group_dimensions=(0,))
    product = functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=numbers)

    def batched(rows, bank):
        return precision.accumulated(product, rows, bank, jnp.zeros((2, 0), jnp.int32),
                                     preferred_element_type=jnp.float32)

    rows, bank = jnp.ones((2, 8, 4), jnp.float32), jnp.ones((0, 2, 4, 128), jnp.float32)
    np.testing.assert_array_equal(np.asarray(jax.jit(batched)(rows, bank)), np.zeros((2, 8, 128)))
    specs = tuple(jax.ShapeDtypeStruct(operand.shape, operand.dtype) for operand in (rows, bank))
    lowered_for(batched, specs, "sm90").compile()


def test_a_ragged_batch_product_of_no_groups_is_its_batched_dot():
    """A ragged dot whose rows' ragged axis is a batch axis (JAX's ragged-batch mode, a batched dot that reads
    no group sizes) at sizes of no groups, through `precision.accumulated` at F32_F32_F32: two [2, 1, 1]
    operands of 2s and 3s multiply to two 6s, and their gradients are 3s and 2s, not a product of no groups'
    zeros (train 1478's review of row 14112)."""
    from dew.nn import precision

    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                                                lhs_ragged_dimensions=(0,), rhs_group_dimensions=())
    product = functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=numbers,
                                precision=jax.lax.DotAlgorithmPreset.F32_F32_F32)

    def batched(rows, bank):
        return precision.accumulated(product, rows, bank, jnp.zeros((0,), jnp.int32),
                                     preferred_element_type=jnp.float32)

    rows, bank = jnp.full((2, 1, 1), 2.0, jnp.float32), jnp.full((2, 1, 1), 3.0, jnp.float32)
    def summed(*pair):
        return batched(*pair).sum()

    out, gradients = jax.jit(lambda *pair: (batched(*pair), jax.grad(summed, (0, 1))(*pair)))(rows, bank)
    np.testing.assert_array_equal(np.asarray(out), np.full((2, 1, 1), 6.0, np.float32))
    np.testing.assert_array_equal(np.asarray(gradients[0]), np.full((2, 1, 1), 3.0, np.float32))
    np.testing.assert_array_equal(np.asarray(gradients[1]), np.full((2, 1, 1), 2.0, np.float32))


def test_a_jitted_ragged_product_of_no_groups_reads_its_mode():
    """A ragged dot jitted before it reaches `precision.ragged` (its primitive bound inside the jit's program)
    at sizes of no groups: in its non-contracting mode its zeros, in its ragged-batch mode its batched dot,
    two 6s of two [2, 1, 1] operands of 2s and 3s (row 14112's review: its dimension numbers read at any
    depth of its program)."""
    from dew.nn import precision

    def jitted(numbers):
        return jax.jit(functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=numbers),
                       static_argnames="preferred_element_type")

    rows_mode = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((1,), (1,)), ((), ())),
                                                  lhs_ragged_dimensions=(0,), rhs_group_dimensions=(0,))
    zeros = precision.ragged(jitted(rows_mode), jnp.ones((8, 4), jnp.float32),
                             jnp.ones((0, 4, 128), jnp.float32), jnp.zeros((0,), jnp.int32),
                             preferred_element_type=jnp.float32)
    np.testing.assert_array_equal(np.asarray(zeros), np.zeros((8, 128), np.float32))
    batch_mode = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                                                   lhs_ragged_dimensions=(0,), rhs_group_dimensions=())
    batched = precision.ragged(jitted(batch_mode), jnp.full((2, 1, 1), 2.0, jnp.float32),
                               jnp.full((2, 1, 1), 3.0, jnp.float32), jnp.zeros((0,), jnp.int32),
                               preferred_element_type=jnp.float32)
    np.testing.assert_array_equal(np.asarray(batched), np.full((2, 1, 1), 6.0, np.float32))


def test_a_weakly_typed_product_of_no_groups_stays_weak():
    """A ragged product of no groups over weakly typed rows, bank and sizes (Python scalars' fills) outside
    x64, through `precision.accumulated`: its zeros weakly typed float32 as JAX types the product, so beside a
    strong bfloat16 value the sum is bfloat16, not float32 (row 14112's second review); the same operands
    multiplied inside x64 a weak float32 still, not the weak float64 a Python zero's fill took there (its
    third)."""
    from dew.nn import precision
    from dew.nn.kernels import xla_products

    rows, bank, sizes = jnp.full((1, 1), 1.0), jnp.full((0, 1, 1), 1.0), jnp.full((0,), 0)
    out = precision.accumulated(xla_products.ragged_product(rows, bank), rows, bank, sizes)
    assert out.shape == (1, 1)
    assert (out + jnp.ones((1, 1), jnp.bfloat16)).dtype == jnp.bfloat16
    # The same operands multiplied inside x64: still a weak float32, as the product's aval is.
    with jax.enable_x64(new_val=True):
        wide = precision.accumulated(xla_products.ragged_product(rows, bank), rows, bank, sizes)
    assert wide.dtype == jnp.float32 and wide.weak_type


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
def test_an_eager_derivative_of_a_product_of_no_groups_lands_on_its_operands_mesh(how):
    """A ragged product of no groups over a bank its two Explicit devices split by its width, its rows
    holding a NaN and the infinities, transformed eagerly outside any mesh context
    (`xla_products.placed_ragged_dot`): its value and its derivative (a tangent, a batch) +0 everywhere,
    made on those devices, the value's columns split as the bank's (train 1493's review K-F1: an eager
    `jax.jvp` made its zero tangent at the abstract mesh, on no device)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Explicit,), devices=jax.devices()[:2])
    held = jnp.ones((8, 4), jnp.float32).at[0, :3].set(jnp.asarray([jnp.nan, jnp.inf, -jnp.inf]))
    rows = jax.device_put(held, NamedSharding(mesh, PartitionSpec()))
    bank = jax.device_put(jnp.ones((0, 4, 128), jnp.float32),
                          NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
    sizes = jax.device_put(jnp.zeros((0,), jnp.int32), NamedSharding(mesh, PartitionSpec()))
    value, derivative = _no_groups_derivatives(how, rows, bank, sizes)
    placed = value.sharding
    assert isinstance(placed, NamedSharding) and placed.mesh == mesh and placed.spec[-1] == "tensor"
    for each in (value, *jax.tree.leaves(derivative)):
        assert each.devices() == set(mesh.devices.flat)
        got = np.asarray(each)
        np.testing.assert_array_equal(got, np.zeros_like(got))
        assert not np.signbit(got).any()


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


@pytest.mark.parametrize(("depth", "width"), STACKED.values(), ids=STACKED)
def test_a_stacked_layers_call_is_the_call_over_its_layers_first_matrices(depth, width):
    """A layer of a stacked `[layers, groups, depth, width]` bank picked by an index (`gemm`'s `layer`), its
    call's groups fewer than a layer's (two of three): the call over that layer's first two matrices alone,
    bit for bit, on each GPU's derivation as XLA's program; its rows' gradient that call's, and the stack's
    that call's matrices' at the layer and zero at every other (a stack's layer read a layer's stored groups
    apart, not the call's groups; head review of theme 27). With no depth or no width too: a stack of no
    entries grouped by its layers' and groups' counts, none inferred."""
    layers, groups, rows = 2, 3, 6
    sizes, at = jnp.asarray([4, 1], jnp.int32), jnp.int32(1)
    rng = np.random.default_rng(14192)
    x = jnp.asarray(rng.integers(-2, 3, (rows, depth)), jnp.bfloat16)
    stack = jnp.asarray(rng.integers(-2, 3, (layers, groups, depth, width)), jnp.bfloat16)
    cotangent = jnp.asarray(rng.integers(-2, 3, (rows, width)), jnp.float32)

    def stacked(x, stack):
        return gemm.gemm(x, stack, sizes, layer=at, out_dtype=jnp.float32, interpret_on_cpu=True)

    def alone(x, matrices):
        return gemm.gemm(x, matrices, sizes, out_dtype=jnp.float32, interpret_on_cpu=True)

    def both(x, stack, cotangent):
        out, pull = jax.vjp(stacked, x, stack)
        want, pull_alone = jax.vjp(alone, x, stack[1, :2])
        return out, want, pull(cotangent), pull_alone(cotangent)

    for gpu in ("xla", *RUNS):
        chosen = {"grouped_matmul": "xla"} if gpu == "xla" else {}
        # One program a GPU: run op by op, each transposed call of the reverse pass traced its own program,
        # most of the case's time.
        with generation.assumed("sm90" if gpu == "xla" else gpu), generation.chosen(**chosen):
            out, want, (d_x, d_stack), (want_x, want_matrices) = jax.jit(both)(x, stack, cotangent)
        np.testing.assert_array_equal(np.asarray(out), np.asarray(want), err_msg=gpu)
        np.testing.assert_array_equal(np.asarray(d_x, np.float32), np.asarray(want_x, np.float32),
                                      err_msg=gpu)
        expected = np.zeros(stack.shape, np.float32)
        expected[1, :2] = np.asarray(want_matrices, np.float32)
        np.testing.assert_array_equal(np.asarray(d_stack, np.float32), expected, err_msg=gpu)


@pytest.mark.parametrize("on", [
    "host",
    pytest.param("gpu", marks=[
        pytest.mark.gpu(reason="XLA's GPU lowering of a ragged dot, its RaggedDotRewriter"),
        pytest.mark.compiles_at_run(reason="an eager grouped product, its programs compiled where it reaches "
                                           "them")])])
def test_a_grouped_products_non_finite_weight_stays_in_its_own_groups_rows(on):
    """A grouped product on XLA's route (`grouped_matmul='xla'`: jax.lax.ragged_dot) of two groups, the
    second group's matrix infinite in one column: the first group's rows read their own matrix alone, so
    their outputs and their rows' cotangents are finite, the second group's infinite or NaN only where its
    own column is (row 13562: XLA's ragged dot read every group's matrix for every row, 0 x inf a NaN in the
    first group's rows of that column, on CPU and on an A100's RaggedDotRewriter, PK-RAGGED-13562-a100), on
    the host's devices and on a GPU's (`on`), each its own lowering of the ragged dot."""
    rows = jnp.ones((4, 16), jnp.float32)
    matrices = jnp.ones((2, 16, 8), jnp.float32).at[1, :, 3].set(jnp.inf)
    sizes = jnp.asarray([2, 2], jnp.int32)

    def product(rows, matrices):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(rows, matrices, sizes, out_dtype=jnp.float32)

    out, pull = jax.vjp(product, rows, matrices)
    np.testing.assert_array_equal(np.asarray(out[:2]), np.full((2, 8), 16.0, np.float32))
    np.testing.assert_array_equal(np.isinf(np.asarray(out[2:])), np.arange(8)[None, :].repeat(2, 0) == 3)
    cotangent = jnp.zeros((4, 8), jnp.float32).at[:2].set(1.0)
    d_rows, _ = pull(cotangent)
    np.testing.assert_array_equal(np.asarray(d_rows[:2]), np.full((2, 16), 8.0, np.float32))


def _launched(program) -> list[tuple[int, ...]]:
    """Each Mosaic GPU launch of the traced `program` (a closed jaxpr), its sub-programs' included: the
    programs its grid runs, each of its cluster's multiprocessors' (`mpmd_map`'s program mesh; a warp
    mesh beside it runs within them)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    from dew.nn import programs

    return [(*mesh.grid, *mesh.cluster) for eqn in programs.equations(program.jaxpr)
            if eqn.primitive.name == "mpmd_map" for mesh in eqn.params["meshes"]
            if isinstance(mesh, plgpu.Mesh)]


def test_a_walk_of_fewer_tiles_than_its_residency_launches_a_program_a_tile():
    """An H100's dense 32 x 768 -> 3072 product at 64 x 64 x 64 tiles, three programs a multiprocessor, bare
    and through an epilogue: its walk's 48 tiles are fewer than the 396 programs its residency holds, so its
    launch's grid is a program a tile, no more; its idle programs, resident beside the walking ones, ran it
    in 21-40 us where 132 programs ran it in 9-11 (row 14225, M-NG-80c-gh200). A B200's 256 x 256 kernel
    gradient at a pair's one tile launches that pair, a cluster of two (review of 5b2b5e3d48: counted in
    tiles, not programs, it launched none)."""
    from dew.nn.kernels.templates.gemm import mosaic_gpu, tiling

    tiles = tiling.Tiles(64, 64, 64, 4, 1, warpgroups=1, family="wgmma", programs=3)
    shaped = jax.ShapeDtypeStruct
    for epilogue in (None, lambda tile: tile.astype(jnp.bfloat16).astype(jnp.float32)):
        def product(x, w, epilogue=epilogue):
            return mosaic_gpu.gmm(x, w, jnp.asarray([32], jnp.int32), tiles=tiles, transpose_rhs=False,
                                  out_dtype=jnp.float32, multiprocessors=132 * tiles.programs, dense=True,
                                  epilogue=epilogue)

        with generation.assumed("sm90"):
            program = jax.make_jaxpr(product)(shaped((32, 768), jnp.bfloat16),
                                              shaped((1, 768, 3072), jnp.bfloat16))
        assert _launched(program) == [(48,)]
    paired = tiling.Tiles(128, 128, 64, 4, 1, cluster=2, family="tcgen05.pair")

    def gradient(x, dy):
        return mosaic_gpu.tgmm(x, dy, jnp.asarray([256], jnp.int32), tiles=paired, out_dtype=jnp.float32,
                               multiprocessors=148, dense=True)

    with generation.assumed("sm100"):
        program = jax.make_jaxpr(gradient)(shaped((256, 256), jnp.bfloat16), shaped((256, 256), jnp.bfloat16))
    assert _launched(program) == [(1, paired.cluster)]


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

