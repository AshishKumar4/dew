"""The GEMM template's derivation at degenerate edges, on each GPU family `generation.assumed` routes:
outputs and gradients XLA's (`grouped_matmul='xla'`), on small integers every route sums exactly."""

import contextlib
import dataclasses
import functools
import itertools
import zlib
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import runnable
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from kernel_compile import lowered_for
from reference_error import assert_fp32_reduction_bound

from dew.nn import precision, programs
from dew.nn.kernels import gemm, generation, xla_products
from dew.nn.kernels.templates.gemm import mosaic_gpu, mosaic_tgmm, tiling
from dew.nn.kernels.templates.hooks import Hook, Side

EDGES = {
    "no rows": (0, 64, 64),
    "one row": (1, 64, 64),
    "odd rows": (7, 64, 64),
    "rows no tile divides": (72, 64, 64),
    "depth no step divides": (64, 72, 64),
    "shallow depth": (64, 16, 64),
    "width no tile divides": (64, 64, 72),
    "narrow width": (64, 64, 8),
    "one column": (64, 64, 1),
}
"""Each degenerate input of the derivation: its rows, depth and width."""

GPUS = ("sm80", "sm90", "sm100")
"""The GPUs whose derivations a cell runs: an A100's, an H100's and a B200's."""

RUNS = tuple(name for name in GPUS if runnable(name))
"""Those this process can run (`generation_support.runnable`)."""

FORMS = ("plain", "beside", "paired", "hooked")
"""Forms of call a cell takes through its input: a product, matrices side by side, a pair into two
outputs, and a prologue on the depth with an epilogue on the rows and columns."""

EMPTY = ("no rows",)
"""The edge of an empty operand (a shard or an expert no row reaches), whose outputs each form makes its own
way (side by side, a pair, hooked)."""

CELLS = [(edge, form, (e + f + i) % 2 == 0, GPUS[i % len(GPUS)])
         for i, (e, edge, f, form) in enumerate(
             (e, edge, f, form) for e, edge in enumerate(EDGES) for f, form in enumerate(FORMS)
             if edge in EMPTY or f == (e + 2) % len(FORMS))]
"""Non-empty edges in one form only, the launch masking a tail of rows, depth or columns alike
whatever it forms; every pair of a form, a layout and a GPU meets in some cell."""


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
    """The call's outputs and operands' gradients, on `gpu` as `kernel` routes it (None: as derived);
    one compiled program: an interpreted kernel's body run whole, not an operation at a time."""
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
    """Outputs and gradients alike, by the route `gpu`'s derivation (`CELLS`) gives: a tile, or none
    and the next route."""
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


def _accumulated(rows, bank, sizes):
    """`precision.accumulated` as `xla_products.ragged_product` binds it."""
    return precision.accumulated(xla_products.ragged_product(rows, bank, sizes), rows, bank, sizes)


def _batched(rows, bank, sizes):
    """`precision.accumulated` of a batched ragged dot, each batch's rows ragged by its own groups (the
    sizes' last axis), fp32 out."""
    numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((2,), (2,)), ((0,), (1,))),
                                                lhs_ragged_dimensions=(1,), rhs_group_dimensions=(0,))
    product = functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=numbers)
    return precision.accumulated(product, rows, bank, sizes, preferred_element_type=jnp.float32)


def _gemm(rows, bank, sizes):
    """`gemm.gemm`'s grouped product, fp32 out."""
    return gemm.gemm(rows, bank, sizes, out_dtype=jnp.float32)


@dataclasses.dataclass(frozen=True)
class NoGroups:
    """A product of no groups (row 14112: a bank of no experts on a GH200), `product(rows, bank, sizes)`:
    `rows` rows `depth` deep (a batch of two of them and of their sizes where `batched`) by a bank of none
    128 wide, in `dtype` (Python floats' weak float32 where `weak`), made inside x64 where `wide`, placed as
    `placement` names, a row of NaN and infinities among the rows where `extremes`. Read each of its `ways`,
    every leaf is +0s, the value `out` (`dtype` where None) and a gradient its operand's, weak where `weak`,
    on the devices a product of its operands takes; compiled for an H100 where `compiled`."""

    product: Callable
    dtype: object = jnp.float32
    ways: tuple[str, ...] = ("call",)
    rows: int = 8
    depth: int = 4
    batched: bool = False
    weak: bool = False
    wide: bool = False
    placement: str | None = None
    compiled: bool = False
    extremes: bool = False
    out: object = None

    def operands(self) -> tuple:
        batch = (2,) if self.batched else ()
        shapes = ((*batch, self.rows, self.depth), (0, *batch, self.depth, 128), (*batch, 0))
        with jax.enable_x64(new_val=True) if self.wide else contextlib.nullcontext():
            if self.weak:
                return jnp.full(shapes[0], 1.0), jnp.full(shapes[1], 1.0), jnp.full(shapes[2], 0)
            rows = jnp.ones(shapes[0], self.dtype)
            if self.extremes:  # the +0s no row is read for: NaN and infinities would show in a sum of them
                rows = rows.at[0, :3].set(jnp.asarray([jnp.nan, jnp.inf, -jnp.inf], self.dtype))
            return rows, jnp.ones(shapes[1], self.dtype), jnp.zeros(shapes[2], jnp.int32)


PLACEMENTS = {"split": "a two-device explicit mesh, the bank split by its width",
              "beside an automatic axis": "an explicit axis splitting the bank beside an automatic one",
              "automatic": "a two-device automatic mesh, every operand whole",
              "committed": "one device, every operand committed to it"}
"""Where a case puts its operands (`_placed`)."""



def test_a_reference_ragged_dot_reaches_a_tpu_with_int32_counts_under_x64():
    """XLA's ragged dot over a bincount's int64 group sizes (x64's) and rows int32 counts, its read of a
    matrix stack held either way, lowered for a TPU, whose ragged dot lowers int32 counts alone: its value,
    its reverse derivative and its reverse derivative of its forward one count in int32, a transposed read's
    own transposes too (row 19496's review)."""
    from gemm_matrix import _mesh
    from jax.extend.mlir import ir

    from dew.nn.kernels.lowered import read_operations

    def counts(operation) -> str | None:
        # A ragged dot's group sizes' element type.
        if "ragged_dot" not in operation.name:
            return None
        return str(ir.RankedTensorType(operation.operands[2].type).element_type)

    def stepped(transposed: bool):
        def product(x, matrix, sizes):
            return xla_products.xla_ragged_dot(x, matrix, sizes, transposed=transposed)

        def forward(x, matrix, sizes):
            tangent = jax.jvp(lambda x, matrix: product(x, matrix, sizes), (x, matrix), (x, matrix))[1]
            return jnp.sum(tangent ** 2)

        def step(x, matrix, sizes):
            pulled = jax.grad(lambda x, matrix: jnp.sum(product(x, matrix, sizes)), (0, 1))(x, matrix)
            return product(x, matrix, sizes), pulled, jax.grad(forward, (0, 1))(x, matrix, sizes)

        return step

    for transposed in (False, True):
        with (jax.enable_x64(new_val=True), generation.assumed("v5e"),
              jax.sharding.use_abstract_mesh(_mesh("v5e"))):
            given = (jax.ShapeDtypeStruct((12, 8), jnp.float32),
                     jax.ShapeDtypeStruct((3, 6, 8) if transposed else (3, 8, 6), jnp.float32),
                     jax.ShapeDtypeStruct((3,), jnp.int64))
            lowered = jax.jit(stepped(transposed)).trace(*given).lower(lowering_platforms=("tpu",))
        found = read_operations(lowered, counts)
        assert found and set(found) == {"i32"}, (transposed, found)


@pytest.mark.mesh(devices=2)
def test_a_split_transposed_stacks_second_derivative_is_formed_where_the_stack_lies():
    """A grouped GEMM over a `[groups, width, depth]` stack an Explicit axis splits along its width, its
    reference route's reverse derivative of its forward one (`xla_products.xla_ragged_dot`'s transposed read,
    alone or in its protected projection, `portable_projection`), its products summed as an accelerator sums
    them (`precision.FP32_SUMS`: the read's own transposes, which form the stack's gradient in its own order,
    row 19496) or as a CPU summing wide does (the float64 sum's): the stack's gradient placed as the stack is,
    a depth of 3 its axis does not divide, both gradients each bit the swapped stack's read gives, and the
    stack's the unsplit stack's read within fp32's bound on its sums (each device's width its own sum over the
    rows, in the order the processor's blocks of that width take)."""
    mesh = jax.make_mesh((2,), ("tensor",), (AxisType.Explicit,), devices=jax.devices()[:2])
    sizes = jnp.asarray([5, 0, 7], jnp.int32)
    rng = np.random.default_rng(19496)
    rows, stack = (jnp.asarray(rng.normal(size=shape), jnp.float32) for shape in ((12, 3), (3, 6, 3)))

    def second(matrix, compute, *, transposed: bool):
        def product(x, matrix):
            with generation.chosen(grouped_matmul="xla"):
                return gemm.gemm(x, matrix, sizes, transpose_rhs=transposed, out_dtype=jnp.float32,
                                 compute=compute)

        return jax.jit(jax.grad(lambda x, matrix: jnp.sum(jax.jvp(product, (x, matrix), (x, matrix))[1] ** 2),
                                argnums=(0, 1)))(rows, matrix)

    def placed(matrix, *spec):
        return jax.device_put(matrix, NamedSharding(mesh, PartitionSpec(*spec)))

    groups = np.repeat(np.arange(3), np.asarray(sizes))
    x = np.asarray(rows, np.float64)
    products = np.abs(np.einsum("rd,rwd->rw", x, np.asarray(stack, np.float64)[groups]))
    magnitudes = np.stack([8 * products[groups == g].T @ np.abs(x[groups == g]) for g in range(3)])

    for summed, compute in itertools.product((precision.FP32_SUMS, None), (None, jnp.bfloat16)):
        def stated(summed=summed):
            return contextlib.nullcontext() if summed is None else jax.default_matmul_precision(summed)

        with jax.set_mesh(mesh), stated():
            split = placed(stack, None, "tensor", None)
            d_rows, d_stack = second(split, compute, transposed=True)
            by_width = placed(jnp.swapaxes(stack, 1, 2), None, None, "tensor")
            swapped = second(by_width, compute, transposed=False)
        with stated():
            whole = second(stack, compute, transposed=True)
        assert d_stack.sharding.is_equivalent_to(split.sharding, 3), d_stack.sharding
        np.testing.assert_array_equal(d_rows, swapped[0], err_msg=f"{summed} {compute}")
        np.testing.assert_array_equal(d_stack, jnp.swapaxes(swapped[1], 1, 2), err_msg=f"{summed} {compute}")
        # Each device's width its own sum over the rows: the stack's gradient the unsplit stack's within
        # fp32's bound on two orders of its sums (a CPU's blocks, so its sums' order, follow a product's
        # width), the gradient 8 (x m^T)^T x of each group's rows x.
        assert_fp32_reduction_bound(d_stack, whole[1], magnitudes, terms=sum(rows.shape))


def _placed(placement: str, operands: tuple) -> tuple[tuple, object, set]:
    """`operands` put as `placement` (`PLACEMENTS`) puts them, the mesh a program of them runs within (None:
    none), and the devices their product takes."""
    devices = jax.devices()[:2]
    if placement == "committed":
        return jax.device_put(operands, devices[1]), None, {devices[1]}
    if placement == "beside an automatic axis":
        mesh = jax.make_mesh((2, 1), ("tensor", "data"), axis_types=(AxisType.Explicit, AxisType.Auto),
                             devices=devices)
    else:
        kind = AxisType.Auto if placement == "automatic" else AxisType.Explicit
        mesh = jax.make_mesh((2,), ("tensor",), (kind,), devices=devices)
    by_width = PartitionSpec() if placement == "automatic" else PartitionSpec(None, None, "tensor")
    rows, bank, sizes = (jax.device_put(operand, NamedSharding(mesh, spec)) for operand, spec in
                         zip(operands, (PartitionSpec(), by_width, PartitionSpec()), strict=True))
    return (rows, bank, sizes), mesh, set(mesh.devices.flat)


def _read(case: NoGroups, way: str, rows, bank, sizes) -> tuple:
    """`case`'s value and derivatives read `way`: called (none), within a jit (the bank its argument, or
    closed over: a concrete placed constant), its JVP along ones (unjitted too), mapped over a batch of two
    (the batch the derivative), its jitted VJP of ones, inside x64."""
    def product(rows, bank):
        return case.product(rows, bank, sizes)

    if way in ("call", "x64"):
        with jax.enable_x64(new_val=True) if way == "x64" else contextlib.nullcontext():
            return product(rows, bank), ()
    if way == "jit":
        return jax.jit(product)(rows, bank), ()
    if way == "jit closed":
        return jax.jit(lambda rows: product(rows, bank))(rows), ()
    if way.startswith("jvp"):
        with jax.disable_jit(way == "jvp unjitted"):
            return jax.jvp(product, (rows, bank), (jnp.ones_like(rows), jnp.ones_like(bank)))
    if way == "vjp":
        def pulled(rows, bank):
            out, pull = jax.vjp(product, rows, bank)
            return out, pull(jnp.ones_like(out))
        return jax.jit(pulled)(rows, bank)
    batched = jax.vmap(lambda rows: product(rows, bank))(jnp.stack([rows, rows]))
    return batched[0], batched


SPLIT_WAYS = ("call", "jvp", "jvp unjitted", "vmap")
NO_GROUPS = {
    "gemm's reverse pass, compiled": NoGroups(_gemm, jnp.bfloat16, rows=0, depth=512, ways=("vjp",),
                                              compiled=True, out=jnp.float32),
    "batched, compiled": NoGroups(_batched, batched=True, ways=("jit",), compiled=True),
    "float64 outside x64": NoGroups(_accumulated, jnp.float64, wide=True),
    "weak, inside x64 too": NoGroups(_accumulated, weak=True, ways=("call", "x64")),
    **{f"eager {name}": NoGroups(xla_products.placed_ragged_dot, dtype)
       for name, dtype in (("bf16", jnp.bfloat16), ("f16", jnp.float16), ("bool", jnp.bool_))},
    "eager split": NoGroups(xla_products.placed_ragged_dot, ways=SPLIT_WAYS, placement="split",
                            extremes=True),
    "eager committed": NoGroups(xla_products.placed_ragged_dot, ways=SPLIT_WAYS, placement="committed"),
    "eager weak split": NoGroups(xla_products.placed_ragged_dot, weak=True, placement="split"),
    "eager automatic": NoGroups(xla_products.placed_ragged_dot, placement="automatic"),
    "jitted split": NoGroups(xla_products.placed_ragged_dot, ways=("jit closed",), placement="split",
                             extremes=True),
    "jitted beside an automatic axis": NoGroups(xla_products.xla_ragged_dot, ways=("jit",),
                                                placement="beside an automatic axis"),
}
"""Each distinction a product of no groups was found wrong at (row 14112): a compile for a GPU of gemm's
reverse pass and of a batched ragged dot; a float64 product typed float64 outside x64 and a weak one weak
inside it; half floats and bools, which no reduction may read; and its +0s placed where a product of its
operands lands, eager, jitted, differentiated and mapped."""


def test_a_complex_products_real_output_pulls_back_through_its_complex_matrix():
    """Row 17148: a dense product of complex64 rows and matrix whose output is its real part in fp32 or, under
    x64, fp64 (`out_dtype`), differentiated: an fp32 cotangent is exact in the complex64 the product computes
    in (`dtype_lossless_in`'s complex destination: its component dtype holds it), an fp64 one works in the
    floor of both (complex128, `gemm._worked`), so the reverse products take it through the complex matrix;
    a cotangent read as narrower, or widened to fp64, cast the matrix to a real dtype and dropped its
    imaginary part. On small integers every sum is exact, so both gradients equal the program's own
    transpose bitwise."""
    draw = np.random.default_rng(17148)

    def complexes(*shape):
        return jnp.asarray(draw.integers(-3, 4, shape) + 1j * draw.integers(-3, 4, shape), jnp.complex64)

    x, w = complexes(8, 16), complexes(16, 8)
    for out_dtype in (jnp.float32, jnp.float64):
        with jax.enable_x64(new_val=out_dtype == jnp.float64):
            cotangent = jnp.asarray(draw.integers(-3, 4, (8, 8)), out_dtype)
            found = [jax.vjp(product, x, w)[1](cotangent) for product in (
                lambda x, w, out_dtype=out_dtype: gemm.gemm(x, w, out_dtype=out_dtype),
                lambda x, w, out_dtype=out_dtype: jnp.real(x @ w).astype(out_dtype))]
        for ours, program in zip(*found, strict=True):
            np.testing.assert_array_equal(np.asarray(ours), np.asarray(program), err_msg=str(out_dtype))


@pytest.mark.parametrize("name", [pytest.param(name, marks=pytest.mark.mesh(devices=2)) if case.placement
                                  else name for name, case in NO_GROUPS.items()])
def test_a_product_of_no_groups_is_its_typed_placed_zeros(name):
    """`precision.accumulated`, `xla_products.placed_ragged_dot` and `xla_ragged_dot` (`NO_GROUPS`): zeros
    read from the operands summed them, which `jax_allow_f16_reductions` off refuses for half floats and a sum
    rejects for bools; a forward's legalization left its result unmaterialized and the kernel gradient's
    contraction aborted the compile; the scope's float32, a Python zero's fill and a shape's evaluation
    dropped the dtype, the weak type and the placement."""
    from jax._src import config as jax_config

    case = NO_GROUPS[name]
    operands, mesh, devices = (case.operands(), None, None) if case.placement is None else _placed(
        case.placement, case.operands())
    for way in case.ways:
        # Eager, its operands' placement alone; jitted, within their mesh.
        jitted = mesh is not None and way.startswith("jit")
        meshed = jax.set_mesh(mesh) if jitted else contextlib.nullcontext()
        with jax_config.allow_f16_reductions(new_val=False), meshed:
            value, derivative = _read(case, way, *operands)
        batch = (2,) if case.batched else ()
        assert value.shape == (*batch, case.rows, 128), (way, value)
        assert value.dtype == (case.out or case.dtype), (way, value)
        if way == "vjp":
            assert [(each.shape, each.dtype) for each in derivative] == [
                (each.shape, each.dtype) for each in operands[:2]], way
        assert value.weak_type == case.weak and (not case.weak or (value + jnp.ones(
            value.shape, jnp.bfloat16)).dtype == jnp.bfloat16), way
        for each in (value, *jax.tree.leaves(derivative)):
            got = np.asarray(each, np.float32)
            np.testing.assert_array_equal(got, np.zeros_like(got), err_msg=way)
            assert not np.signbit(got).any(), way
            if devices is not None:
                assert each.devices() == devices and (case.placement != "committed" or each.committed), way
        if case.placement in ("split", "beside an automatic axis"):
            spec = value.sharding.spec
            assert spec[-1] == "tensor", (way, spec)
            assert case.placement == "split" or spec == PartitionSpec(None, "tensor"), (way, spec)
    if case.compiled:
        specs = tuple(jax.ShapeDtypeStruct(operand.shape, operand.dtype) for operand in operands)
        lowered_for(lambda rows, bank: _read(case, case.ways[0], rows, bank, operands[2]), specs[:2],
                    "sm90").compile()


def test_a_ragged_products_mode_is_read_through_a_jit_and_its_ragged_batch_is_its_batched_dot():
    """`precision.ragged`, the ragged dot's primitive bound inside the jit's program (its dimension numbers
    read at any depth of its program), and `precision.accumulated` in JAX's ragged-batch mode, a batched dot
    reading no group sizes: its value and gradients the batched dot's, not a product of no groups' zeros
    (row 14112)."""
    rows_mode = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((1,), (1,)), ((), ())),
                                                  lhs_ragged_dimensions=(0,), rhs_group_dimensions=(0,))
    batch_mode = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                                                   lhs_ragged_dimensions=(0,), rhs_group_dimensions=())
    rows, bank = jnp.full((2, 1, 1), 2.0, jnp.float32), jnp.full((2, 1, 1), 3.0, jnp.float32)
    none = jnp.zeros((0,), jnp.int32)
    product = functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=batch_mode,
                                precision=jax.lax.DotAlgorithmPreset.F32_F32_F32)

    def batched(rows, bank):
        return precision.accumulated(product, rows, bank, none, preferred_element_type=jnp.float32)

    out, gradients = jax.jit(lambda *pair: (batched(*pair), jax.grad(lambda *pair: batched(*pair).sum(),
                                                                     (0, 1))(*pair)))(rows, bank)
    for got, want in ((out, 6.0), (gradients[0], 3.0), (gradients[1], 2.0)):
        np.testing.assert_array_equal(np.asarray(got), np.full((2, 1, 1), want, np.float32))

    def jitted(numbers):
        return jax.jit(functools.partial(jax.lax.ragged_dot_general, ragged_dot_dimension_numbers=numbers),
                       static_argnames="preferred_element_type")

    zeros = precision.ragged(jitted(rows_mode), jnp.ones((8, 4), jnp.float32),
                             jnp.ones((0, 4, 128), jnp.float32), none, preferred_element_type=jnp.float32)
    np.testing.assert_array_equal(np.asarray(zeros), np.zeros((8, 128), np.float32))
    read = precision.ragged(jitted(batch_mode), rows, bank, none, preferred_element_type=jnp.float32)
    np.testing.assert_array_equal(np.asarray(read), np.full((2, 1, 1), 6.0, np.float32))


def test_a_stacked_layers_call_is_the_call_over_its_layers_first_matrices():
    """`gemm`'s `layer`: a stack's layers read its stored groups apart, not the call's (three, not two)."""
    layers, groups, rows, depth, width = 2, 3, 6, 64, 128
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


def _launched(program) -> list[tuple[int, ...]]:
    """Each Mosaic GPU launch of the traced `program` (a closed jaxpr), sub-programs included, as its
    grid then cluster shape (`mpmd_map`'s program mesh; a warp mesh beside it runs within them)."""
    from jax.experimental.pallas import mosaic_gpu as plgpu

    return [(*mesh.grid, *mesh.cluster) for eqn in programs.equations(program.jaxpr)
            if eqn.primitive.name == "mpmd_map" for mesh in eqn.params["meshes"]
            if isinstance(mesh, plgpu.Mesh)]


def test_a_walk_of_fewer_tiles_than_its_residency_launches_a_program_a_tile():
    """`mosaic_gpu.gmm`: idle programs resident beside walking ones ran slower than 132 did (row 14225).
    `mosaic_tgmm.tgmm`'s pair at one tile: counted in tiles, not programs, it launched none."""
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
        return mosaic_tgmm.tgmm(x, dy, jnp.asarray([256], jnp.int32), tiles=paired, out_dtype=jnp.float32,
                               multiprocessors=148, dense=True)

    with generation.assumed("sm100"):
        program = jax.make_jaxpr(gradient)(shaped((256, 256), jnp.bfloat16), shaped((256, 256), jnp.bfloat16))
    assert _launched(program) == [(1, paired.cluster)]


def test_a_dense_kernel_gradients_split_computes_its_tables_on_the_host():
    """`row_tiles.static`, the 4B key projection's gradient; traced, its group tables took a sort and a
    fused reduction beside the kernel."""
    import jax.extend.core as jcore

    split = functools.partial(
        mosaic_tgmm.tgmm, group_sizes=jnp.asarray([8192], jnp.int32), out_dtype=jnp.float32,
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



def test_a_reference_reads_a_transposed_matrix_stack_where_it_lies():
    """A grouped GEMM's training step on its reference route (XLA's ragged dot) lowered for a TPU forms no
    transpose of a matrix stack, which XLA:TPU, compiling a reference as written (its simplifier off), lowers
    none of (row 12127: the input gradient's matrices swapped first raised UNIMPLEMENTED HLO transpose on a
    v5e), a compute-typed call's forward mode alike: its ragged dot reads each group's `[width, depth]`
    matrix where it lies (`xla_ragged_dot`'s `transposed`), the product of the matrices swapped first, bit for
    bit."""
    from gemm_matrix import AXES, REFERENCE, _call, _mesh, _spec
    from jax.extend.mlir import ir
    from reference_error import with_gradients

    from dew.nn.kernels.lowered import read_operations

    def twin(matrix: str):
        # The cell's training step on the reference route, its matrix stored `matrix` (a k-major one's
        # gradient formed in its stored order, row 19471).
        case = dict(zip(AXES["gemm"], ("v5e", "rime", "grouped", matrix, "row-scale", "bfloat16"),
                        strict=True))
        with generation.assumed("v5e"), jax.sharding.use_abstract_mesh(_mesh("v5e")):
            return jax.jit(with_gradients(_call(case, REFERENCE))).trace(*_spec(case)).lower(
                lowering_platforms=("tpu",))

    def stack_transposed(operation) -> str | None:
        # A transpose of a stack of matrices, its operand's type where it is one.
        if operation.name != "stablehlo.transpose":
            return None
        operand = ir.RankedTensorType(operation.operands[0].type)
        return str(operand) if operand.rank == 3 else None

    for matrix in ("n-major", "k-major"):
        swapped = read_operations(twin(matrix), stack_transposed)
        assert not swapped, (matrix, swapped)

    # A prologue on the rows (a gated MLP's SwiGLU) over a k-major stack its groups share: XLA forms the rows
    # and contracts the cotangent with them in the stored order (row 19471's review).
    def gated(gate, up):
        return jax.nn.silu(gate) * up

    def prologued(gate, up, matrix):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(gate, matrix, jnp.asarray([5, 0, 7], jnp.int32), transpose_rhs=True,
                             prologue=Hook(gated, (Side(up, ("rows", "depth")),)), out_dtype=jnp.bfloat16)

    shaped = (jax.ShapeDtypeStruct((12, 8), jnp.bfloat16),) * 2 + (jax.ShapeDtypeStruct((1, 6, 8),
                                                                                         jnp.bfloat16),)
    with generation.assumed("v5e"), jax.sharding.use_abstract_mesh(_mesh("v5e")):
        pulled = jax.jit(lambda *operands: jax.vjp(prologued, *operands)[1](
            jnp.ones((12, 6), jnp.bfloat16))).trace(*shaped).lower(lowering_platforms=("tpu",))
    swapped = read_operations(pulled, stack_transposed)
    assert not swapped, swapped

    # A compute-typed call (a mixture's, `compute`), its forward mode too: its protected projection
    # (`xla_products.portable_projection`) reads the stack where it lies.
    def computed(x, matrix):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(x, matrix, jnp.asarray([5, 0, 7], jnp.int32), transpose_rhs=True,
                             out_dtype=jnp.bfloat16, compute=jnp.bfloat16)

    given = (jax.ShapeDtypeStruct((12, 8), jnp.bfloat16), jax.ShapeDtypeStruct((3, 6, 8), jnp.bfloat16))
    with generation.assumed("v5e"), jax.sharding.use_abstract_mesh(_mesh("v5e")):
        forward = jax.jit(lambda x, matrix: jax.jvp(computed, (x, matrix), (x, matrix))).trace(*given).lower(
            lowering_platforms=("tpu",))
    swapped = read_operations(forward, stack_transposed)
    assert not swapped, swapped

    # Its reverse derivative of that forward one: each transpose of the transposed read forms its operand's
    # cotangent as the operand is stored (`xla_products.xla_ragged_dot`, row 19496).
    def second(x, matrix):
        return jax.grad(lambda x, matrix: jnp.sum(jax.jvp(computed, (x, matrix), (x, matrix))[1] ** 2),
                        argnums=(0, 1))(x, matrix)

    with generation.assumed("v5e"), jax.sharding.use_abstract_mesh(_mesh("v5e")):
        reversed_forward = jax.jit(second).trace(*given).lower(lowering_platforms=("tpu",))
    swapped = read_operations(reversed_forward, stack_transposed)
    assert not swapped, swapped

    # The reference route's transposed read of a grouped matrix stack equals its read of the stack swapped.
    rng = np.random.default_rng(12127)
    rows, matrices = (jnp.asarray(rng.normal(size=shape), jnp.float32) for shape in ((12, 8), (3, 6, 8)))
    sizes = jnp.asarray([5, 0, 7], jnp.int32)

    def product(matrix, *, transposed: bool):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(rows, matrix, sizes, transpose_rhs=transposed, out_dtype=jnp.float32)

    np.testing.assert_array_equal(product(matrices, transposed=True),
                                  product(jnp.swapaxes(matrices, 1, 2), transposed=False))
