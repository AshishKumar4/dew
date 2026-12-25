"""The blockwise-scaled FP8 product's check-1 matrix (tests/kernel_matrix.py): FP8 rows times each group's FP8
matrix, each 128-deep block's partial scaled by its rows' and columns' scales before it is added
(`gemm.blockwise_fp8_product`, DeepSeek-V3's blockwise FP8, row 4518), through Rime's step-scaled grouped GEMM
on par with the scaled blocks summed in XLA.

Each cell runs the product's forward alone: the primitive has no gradient of its own (a recipe's gradients are
FP8 products of their own requantized operands, row 2513). It is held to the product with the selector's other
kernel named, `xla` (`generation.chosen`, check 1), from the float64 sum of the dequantized blocks.

The kernel under test is Rime's, named where the cells run it (its selector, `gemm.BLOCKWISE_FP8`, takes it
unnamed wherever it takes the call): the launch's own (`rime`) for the bare product, the launch storing its
fp32 sums for XLA's epilogue (`rime_sums`) for a product through an epilogue Rime's programs do not say,
one reading the whole sums (`EPILOGUES`). The cells' `CHOICES` are `blockwise_fp8`.

What the route serves is read from the product's own selector: the product traced for its shapes as the
case's generation with Rime named, the route its choice reports Rime.
"""

import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from generation_support import cublas_compiled
from kernel_matrix import AXES, matrix_cell, ran_alone, traced_routes
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation, projections
from dew.nn.kernels.templates.hooks import Hook

ROWS, DEPTH, WIDTH = 256, 512, 256
"""The product's rows, depth (four 128-deep blocks) and width."""
SEEDS = 8
CHOICES = frozenset({"blockwise_fp8"})
"""The `generation.CHOICES` entries the cells run: each cell asserts that the routes it records run
`blockwise_fp8` on its epilogue's kernel (`EPILOGUES`) and every choice outside `CHOICES` at XLA."""
KERNELS = {"blockwise_fp8": frozenset({"rime", "rime_sums"})}
"""The kernels under test of each choice the cells run: Rime's step-scaled grouped GEMM, its epilogue in
its launch or in XLA on its fp32 sums."""
EPILOGUES = {"none": (None, "rime"), "whole-sums": (lambda sums: sums + sums[:1], "rime_sums")}
"""A case's epilogue of its fp32 sums and the kernel that runs the product through it: none, the launch's
product; one reading the whole sums, row 0's added to every row (`gemm._scaled_program`: no element
program says it), the launch's fp32 sums through it in XLA."""


def epilogued(sums: jax.Array, epilogue: str, out_dtype: str) -> jax.Array:
    """A reference's fp32 (or a truth's float64) `sums` through the case's `epilogue`, in `out_dtype`."""
    function = EPILOGUES[epilogue][0]
    return (sums if function is None else function(sums)).astype(out_dtype)


def _sizes(groups: int) -> np.ndarray:
    """`groups` groups' row counts over `ROWS`, ragged where there are several: NumPy's, formed on no device
    (a GPU tier's prepare computes on none, its default a compile-only GPU's)."""
    return np.asarray([ROWS] if groups == 1 else [70, 0, 129, ROWS - 199], np.int32)


def _operands(case: dict[str, str], seed: int) -> tuple:
    """`case`'s rows and matrices as FP8 codes, their row scales `[depth / 128, rows]` and column scales
    `[groups, depth / 128, width / per]` (host NumPy arrays so GPU-tier prepare computes on no device)."""
    groups, per = int(case["groups"]), int(case["columns"])
    rng = np.random.default_rng(seed)
    rows = rng.normal(size=(ROWS, DEPTH)).astype(jnp.float8_e4m3fn)
    matrices = rng.normal(size=(groups, WIDTH, DEPTH)).astype(jnp.float8_e4m3fn)
    row_scales = rng.uniform(0.5, 2.0, size=(DEPTH // 128, ROWS)).astype(np.float32)
    column_scales = rng.uniform(0.5, 2.0, size=(groups, DEPTH // 128, WIDTH // per)).astype(np.float32)
    return rows, matrices, row_scales, column_scales


def supported(case: dict[str, str]) -> bool:
    """Whether the route serves `case` (tests/kernel_matrix.py): its product traced for its shapes as its
    generation within an abstract mesh of one of its devices, Rime named, reports Rime for `blockwise_fp8`."""
    shapes = (jax.ShapeDtypeStruct(array.shape, array.dtype) for array in _operands(case, 0))
    kernel = EPILOGUES[case["epilogue"]][1]
    product = _product(int(case["groups"]), case["out_dtype"], kernel, case["epilogue"])
    routes = traced_routes(case["generation"], product, *shapes)
    return [route.kernel for route in routes if route.choice == "blockwise_fp8"] == [kernel]


CASES = (
    ('sm90', '128', '1', 'float32', 'none'),
    ('sm90', '1', '4', 'bfloat16', 'whole-sums'),
    ('sm90', '128', '1', 'bfloat16', 'whole-sums'),
    ('sm90', '128', '4', 'float32', 'none'),
    ('sm90', '1', '1', 'float32', 'whole-sums'),
    ('sm90', '1', '4', 'bfloat16', 'none'),
)
"""The cells' cases, each its axis values in `AXES`' order: every pair of axis values the route serves
(`kernel_matrix.covering("blockwise_fp8")`'s pairs)."""


def _product(groups: int, out_dtype: str, kernel: str, epilogue: str = "none"):
    """The product through `epilogue` (`EPILOGUES`) as `run(rows, matrices, row_scales, column_scales)`,
    `blockwise_fp8` named `kernel`."""
    function = EPILOGUES[epilogue][0]

    def product(rows, matrices, row_scales, column_scales):
        operands = (rows, matrices, _sizes(groups), row_scales, column_scales)
        with generation.chosen(blockwise_fp8=kernel):
            if function is None:
                return gemm.blockwise_fp8_product(*operands, out_dtype=out_dtype)
            (out,) = gemm.blockwise_fp8_finished(*operands, epilogue=Hook(function), out_dtypes=(out_dtype,))
            return out
    return product


CUBLASLT_PRECISION = jax.lax.Precision.DEFAULT
"""The precision a cuBLASLt FP8 arm's dots state (`cublaslt`, test_gemm_blockwise's kernel gradient): XLA
enables cuBLASLt's FP8 fast accumulation, the form the parity holds (docs/design/testing.md, "FP8
products"), only at a dot's DEFAULT compute precision (`IsFastAccumEnabled`,
xla/stream_executor/cuda/cuda_blas_lt.cc), and a dot stating none takes the lane's
JAX_DEFAULT_MATMUL_PRECISION=highest (tests/lane_environment.py), under which the arm summed in fp32."""


def cublaslt_arm(fn):
    """`fn`, a program whose dots multiply FP8 codes into fp32, compiled as cuBLASLt's FP8 GEMM runs each
    (`generation_support.cublas_compiled`), the reference arm of a block-scaled FP8 form on Hopper
    (docs/design/testing.md, "FP8 products": held at parity with cuBLASLt);
    on a CPU its dots are XLA's own, exact."""
    return cublas_compiled(fn, "__cublas$lt$matmul$f8")


def cublaslt(sizes, out_dtype: str, epilogue: str = "none") -> callable:
    """cuBLASLt's FP8 GEMM on a product's codes a 128-deep block at a time (XLA's dot of two FP8 operands
    into fp32 at DEFAULT precision, `cublaslt_arm`: cuBLASLt's fast accumulation, each block summed in the
    tensor cores' narrow accumulator, which XLA turns off at any other precision, the lane's `highest`
    among them; rows 12753, 12754), every row by each group's matrix and a group's rows kept, each block's
    partial scaled by its rows' and columns' scales and the blocks added in fp32, as the product's
    definition (`truth`) orders them, through the case's `epilogue` (`epilogued`): `run(rows, matrices,
    row_scales, column_scales)`."""
    owners = np.repeat(np.arange(len(sizes)), np.asarray(sizes))

    def run(rows, matrices, row_scales, column_scales):
        per = matrices.shape[1] // column_scales.shape[-1]
        out = jnp.zeros((rows.shape[0], matrices.shape[1]), jnp.float32)
        for group in range(matrices.shape[0]):
            mine = jnp.asarray(np.pad(owners == group, (0, rows.shape[0] - owners.size)))[:, None]
            for block in range(row_scales.shape[0]):
                depth = slice(128 * block, 128 * (block + 1))
                partial = jnp.dot(rows[:, depth], matrices[group, :, depth].T, precision=CUBLASLT_PRECISION,
                                  preferred_element_type=jnp.float32)
                columns = jnp.repeat(column_scales[group, block], per)
                out = out + jnp.where(mine, partial * row_scales[block, :, None] * columns[None, :], 0)
        return epilogued(out, epilogue, out_dtype)
    return run


def cublaslt_shares(rows, matrices, row_scales, column_scales):
    """The receipt reference, one expert's equally sized share of rows at a time. Only its current
    128-deep block goes to cuBLASLt; no change of layout copies the bank of E4M3 bytes. Scale each fp32
    partial by its row and column scales, then add it to the running sum in depth order."""
    groups, width, depth = matrices.shape
    count, blocks = rows.shape[0], row_scales.shape[0]
    share, per = count // groups, width // column_scales.shape[-1]

    def expert(operands):
        codes, matrix, by_rows, by_columns = operands

        def scaled(block):
            def slab(bits):
                current = jax.lax.dynamic_slice_in_dim(bits, block * 128, 128, axis=1)
                return jax.lax.bitcast_convert_type(current, jnp.float8_e4m3fn)

            partial = jnp.dot(slab(codes), slab(matrix).T, precision=CUBLASLT_PRECISION,
                              preferred_element_type=jnp.float32)
            return partial * by_rows[block, :, None] * jnp.repeat(by_columns[block], per)[None, :]

        return jax.lax.fori_loop(1, blocks, lambda block, out: out + scaled(block), scaled(0))

    row_blocks = row_scales.reshape(blocks, groups, share).swapaxes(0, 1)
    return jax.lax.map(expert, (rows.reshape(groups, share, depth), matrices, row_blocks,
                                column_scales)).reshape(count, width)


def truth(sizes, epilogue: str = "none") -> callable:
    """The dequantized blocks' scaled sum in float64, each group's rows and each 128-deep block apart (the
    product's definition, written out), through the case's `epilogue` (`epilogued`): `run(rows, matrices,
    row_scales, column_scales)`."""
    starts = np.cumsum([0, *np.asarray(sizes)])

    def run(rows, matrices, row_scales, column_scales):
        wide = jnp.float64
        rows, matrices = rows.astype(wide), matrices.astype(wide)
        per = matrices.shape[1] // column_scales.shape[-1]
        out = jnp.zeros((rows.shape[0], matrices.shape[1]), wide)
        for group, (first, last) in enumerate(itertools.pairwise(starts)):
            for block in range(row_scales.shape[0]):
                depth = slice(128 * block, 128 * (block + 1))
                partial = rows[first:last, depth] @ matrices[group, :, depth].T
                columns = jnp.repeat(column_scales[group, block].astype(wide), per)
                out = out.at[first:last].add(partial * row_scales[block, first:last, None].astype(wide)
                                             * columns[None, :])
        return epilogued(out, epilogue, wide)
    return run


@matrix_cell("blockwise_fp8", CASES)
def a_blockwise_fp8_product_is_on_par(case: tuple[str, ...]) -> None:
    """The blockwise-scaled FP8 product of `case` through its epilogue on its GPU through Rime's on par with
    cuBLASLt's FP8 GEMM on the same codes a block at a time (check 1, `cublaslt`: block-scaled FP8 on Hopper
    is held at parity with cuBLASLt), from the float64 sum of the dequantized blocks. The routes it records
    run `blockwise_fp8` on its epilogue's kernel (`EPILOGUES`) and every other choice at XLA."""
    combination = dict(zip(AXES["blockwise_fp8"], case, strict=True))
    groups, out_dtype = int(combination["groups"]), combination["out_dtype"]
    epilogue = combination["epilogue"]
    kernel = EPILOGUES[epilogue][1]
    draw = functools.partial(_operands, combination)
    reference = cublaslt_arm(cublaslt(_sizes(groups), out_dtype, epilogue))
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_product(groups, out_dtype, kernel, epilogue)), reference, draw,
                        "-".join(case), seeds=SEEDS, truth_fn=truth(_sizes(groups), epilogue))
    ran_alone(routes, ("blockwise_fp8", kernel), CHOICES)

def assert_bitwise_leaves(names, fused, separate, *, finite: bool = False) -> None:
    """A recipe chain's outputs (`with_gradients`' value and gradients, `names` each) bit for bit its
    projections apart, of one dtype each, and every one finite where `finite` (a padded chain's: no
    activation of its padding enters a gradient)."""
    for name, got, want in zip(names, fused, separate, strict=True):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        if finite:
            assert np.all(np.isfinite(np.asarray(got, np.float32))), name
        unsigned = np.dtype(f"uint{8 * got.dtype.itemsize}")
        np.testing.assert_array_equal(np.asarray(got).view(unsigned), np.asarray(want).view(unsigned),
                                      err_msg=name)


def grouped(group_blocks, lhs, matrices):
    """Each group's rows of `lhs` (`group_blocks` 128-row blocks a group) times its matrix of `matrices`, in
    the rows' order: a recipe truth's grouped product."""
    starts = np.cumsum([0, *(128 * np.asarray(group_blocks))])
    return jnp.concatenate([lhs[first:last] @ matrices[group]
                            for group, (first, last) in enumerate(itertools.pairwise(starts))])


def step_operands(seed: int) -> tuple:
    """A projection's training step operands: 384 rows 256 deep, three 256 x 128 matrices and the output's
    cotangent, in float32."""
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(384, 256)), jnp.float32),
            jnp.asarray(rng.normal(size=(3, 256, 128)) / 16, jnp.float32),
            jnp.asarray(rng.normal(size=(384, 128)), jnp.float32))


def recipe_truth(group_blocks, wide=jnp.float64) -> callable:
    """The blockwise FP8 recipe's training step summed in `wide` (float64: its projection's truth,
    `projections.blockwise_fp8_projection`; float32: the fake-quantized reference a recipe is measured
    against): `run(x, w)` quantizing as the recipe does (`projections.rows_quantized`,
    `projections.blocks_quantized`), each group's product of the dequantized values, and its gradients the
    recipe's: the cotangent quantized 1 x 128 along the width times the dequantized blocks transposed, and the
    rows and the cotangent each quantized 1 x 128 along the rows, their dequantized product. `group_blocks`,
    each group's 128-row blocks, may be traced (a model's routed counts): each group's rows are read by a
    mask."""
    def dequantized(codes, scales):
        return codes.astype(wide) * jnp.repeat(scales.astype(wide), 128, axis=-1)

    def blocks(w):
        codes, scales = projections.blocks_quantized(w)
        return codes.astype(wide) * jnp.repeat(jnp.repeat(scales.astype(wide), 128, axis=1), 128, axis=2)

    def owners(blocks_of, rows: int):
        """`[groups, rows]`: whether each row is its group's."""
        ends = jnp.cumsum(blocks_of) * 128
        group = jnp.searchsorted(ends, jnp.arange(rows), side="right")
        return group[None, :] == jnp.arange(ends.shape[0])[:, None]

    def products(lhs, matrices, owned):
        return functools.reduce(jnp.add, (
            jnp.where(owned[group][:, None], jnp.matmul(lhs, matrices[group], precision="highest"), 0)
            for group in range(matrices.shape[0])))

    @jax.custom_vjp
    def run(x, w, blocks_of):
        return products(dequantized(*projections.rows_quantized(x)), blocks(w), owners(blocks_of, x.shape[0]))

    def forward(x, w, blocks_of):
        return run(x, w, blocks_of), (x, w, blocks_of)

    def backward(residuals, cotangent):
        x, w, blocks_of = residuals
        owned = owners(blocks_of, x.shape[0])
        d_x = products(dequantized(*projections.rows_quantized(cotangent)), jnp.swapaxes(blocks(w), 1, 2),
                       owned)
        rows_t = dequantized(*projections.rows_quantized(x.T))
        dy_t = dequantized(*projections.rows_quantized(cotangent.T))
        d_w = jnp.stack([jnp.matmul(rows_t * owned[group], dy_t.T, precision="highest")
                         for group in range(w.shape[0])])
        return d_x.astype(x.dtype), d_w.astype(w.dtype), None

    run.defvjp(forward, backward)
    return lambda x, w: run(x, w, jnp.asarray(group_blocks, jnp.int32))
