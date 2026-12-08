"""The blockwise-scaled FP8 product (`gemm.blockwise_fp8_product`, DeepSeek-V3's blockwise FP8, row 4518)
on the CPU: the template's step-scaled walk, interpreted as an H100's, on par with the scaled blocks summed in
XLA (check 1), from the float64 sum of the dequantized blocks (tests/blockwise_matrix.py's `truth`)."""

import contextlib
import functools

import blockwise_matrix
import jax
import jax.numpy as jnp
import numpy as np
from blockwise_matrix import CUBLASLT_PRECISION, cublaslt_shares
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import gemm, generation, grouped_cells, projections
from dew.nn.kernels.templates.hooks import Hook, Side


def _every_block(code: float) -> np.ndarray:
    """A row of `blockwise_matrix.DEPTH` codes, `code` first in each 128-deep block, every other zero."""
    row = np.zeros(blockwise_matrix.DEPTH, np.float32)
    row[0::128] = code
    return row


def _edge_product(row_codes, column_codes, scales: tuple[float, float], dtype, interpret_on_cpu: bool
                  ) -> np.ndarray:
    """The blockwise FP8 product through the template of rows each `row_codes` (`blockwise_matrix.DEPTH`
    codes in `dtype`) and one matrix whose columns are each `column_codes`, every block's row and column
    scales `scales`. Its routes name the template: a selector falling back to XLA, whose arm scales each
    partial in `precision.scaled_partial`'s orders, would read the same exact value of no kernel (row
    13292)."""
    blocks = blockwise_matrix.DEPTH // 128
    rows = np.broadcast_to(np.asarray(row_codes, np.float32), (blockwise_matrix.ROWS, blockwise_matrix.DEPTH))
    matrices = np.broadcast_to(np.asarray(column_codes, np.float32),
                               (1, blockwise_matrix.WIDTH, blockwise_matrix.DEPTH))
    row_scales = np.full((blocks, blockwise_matrix.ROWS), scales[0], np.float32)
    column_scales = np.full((1, blocks, blockwise_matrix.WIDTH), scales[1], np.float32)
    with generation.chosen(blockwise_fp8="mosaic"), generation.routes() as routes:
        out = jax.jit(lambda *ops: gemm.blockwise_fp8_product(
            *ops[:2], blockwise_matrix._sizes(1), *ops[2:], out_dtype=jnp.float32,
            interpret_on_cpu=interpret_on_cpu))(rows.astype(dtype), matrices.astype(dtype), row_scales,
                                                column_scales)
    assert ("blockwise_fp8", "mosaic") in {(route.choice, route.kernel) for route in routes}
    return np.asarray(out)


def a_blockwise_fp8_product_at_far_apart_scales_is_exact(interpret_on_cpu: bool = False) -> None:
    """A blockwise FP8 product through the template of codes 1.5 (one a 128-deep block in each row and
    column: each block's partial 2.25) at a subnormal row scale 2^-128 and a column scale 2^127: each block's
    scaled partial is 1.125 exactly, so the product is its blocks' count times 1.125, where the partial
    times either scale first underflows or overflows (the scales' own product first, row 13274). A GPU keeps
    the subnormal scale; a CPU's XLA flushes it."""
    out = _edge_product(_every_block(1.5), _every_block(1.5), (2.0 ** -128, 2.0 ** 127), jnp.float8_e4m3fn,
                        interpret_on_cpu)
    np.testing.assert_array_equal(out, np.full(out.shape, blockwise_matrix.DEPTH // 128 * 1.125, np.float32))


def a_blockwise_fp8_product_at_large_finite_scales_is_finite(interpret_on_cpu: bool = False) -> None:
    """A blockwise FP8 product through the template of codes 2^-3 (one a 128-deep block in each row and
    column: each block's partial 2^-6) at row and column scales 2^64: each block's scaled partial is 2^122,
    finite, so the product is its blocks' count times 2^122, exactly, though the two scales' own product
    overflows (row 13257)."""
    out = _edge_product(_every_block(2.0 ** -3), _every_block(2.0 ** -3), (2.0 ** 64, 2.0 ** 64),
                        jnp.float8_e4m3fn, interpret_on_cpu)
    np.testing.assert_array_equal(out, np.full(out.shape, blockwise_matrix.DEPTH // 128 * 2.0 ** 122,
                                               np.float32))


RECEIPT_CELLS = {"routed gate forward": grouped_cells.ROUTED_GATE,
                 "routed gate input gradient": grouped_cells.ROUTED_DOWN}
"""Two of the products M-NG-38c timed, the selector's own declared Hopper records (`grouped_cells.
BLOCKWISE_CELLS`, train 1450's review): DeepSeek-V3's routed gate's forward at 8192 rows over 256 experts
and the launch of its input gradient (the down projection's extents), each expert's rows an equal share."""


def a_receipt_cells_blockwise_product_holds_check_1_unnamed(name: str) -> None:
    """A blockwise FP8 product at one of the extents a receipt timed on Hopper (`RECEIPT_CELLS[name]`),
    unnamed, as a model's call reaches it: its route the template's walk (`grouped_cells.BLOCKWISE_CELLS`),
    on par with cuBLASLt's FP8 GEMM a 128-deep block at a time from the float64 sum of the dequantized
    blocks, over the gate's seeds, at production width (`_shares_hold_check_1`; train 1439's review: the
    cells' native check at their own extents, beside the matrix's small named cases)."""
    taken = _shares_hold_check_1(RECEIPT_CELLS[name], f"blockwise receipt {name}")
    assert "mosaic" in taken, taken


def _shares_hold_check_1(cell: grouped_cells.Blockwise, label: str, *,
                         arm=blockwise_matrix.cublaslt_arm) -> set[str]:
    """Check 1 of the unnamed blockwise FP8 product of `cell` (a `grouped_cells.Blockwise` record): its rows
    by its experts' width x depth matrices, each expert an equal share of the rows (as the receipts drew
    them), each column scale over 128 depths and `cell.per` columns:
    against cuBLASLt's FP8 GEMM a 128-deep block at a time (`blockwise_matrix.cublaslt_shares` compiled by
    `arm`, cuBLASLt's: the reference docs/design/testing.md holds block-scaled FP8 to) from the float64 sum
    of the dequantized blocks an expert at a time, over the gate's seeds (each its rows and scales, the bank
    every seed's); the kernels its route took. Its codes travel as their bits (`uint8`), which the gate keeps
    as they are, so no arm holds a float64 stack of them: each arm reads them back as E4M3, and the truth
    widens an expert's alone (a receipt extent's stack is 28 GiB in float64)."""
    rows, depth, width, groups, per = cell
    sizes = np.full((groups,), rows // groups, np.int32)
    share, blocks = rows // groups, depth // 128

    def codes(rng, shape):
        # E4M3 codes as their bits, drawn as bytes (normals for a receipt's 3.7 billion codes take a minute a
        # draw), each a random sign and mantissa at a binade from 2^-2 to 2^1 (exponent fields 5 to 8:
        # magnitudes 0.25 to 3.75, as a unit normal's codes mostly are), no NaN: one buffer, rewritten in
        # place, its sign, the field's low two bits and the mantissa kept (0x9F), the field raised by 5
        # (0x28).
        drawn = rng.integers(0, 256, size=shape, dtype=np.uint8)
        np.bitwise_and(drawn, np.uint8(0x9F), out=drawn)
        return np.add(drawn, np.uint8(0x28), out=drawn)

    # The experts' matrices one bank for every seed, as a model's weights are across its calls, each seed its
    # own rows and scales: a GPU tier's prepare holds several seeds' draws at once (`arm_store`'s truth draw,
    # its first draws and the next seed's), each the one 3.5 GiB bank, under its 10 GiB (train 1454: a bank
    # a seed exceeded it).
    bank = codes(np.random.default_rng(4518), (groups, width, depth))

    def draw(seed):
        # NumPy's, as a site's draws are (a GPU tier's prepare computes on no device).
        rng = np.random.default_rng(4519 + seed)
        return (codes(rng, (rows, depth)), bank,
                rng.uniform(0.5, 2.0, size=(blocks, rows)).astype(np.float32),
                rng.uniform(0.5, 2.0, size=(groups, blocks, width // per)).astype(np.float32))

    def read(bits):
        return jax.lax.bitcast_convert_type(bits, jnp.float8_e4m3fn)

    def unnamed(x, w, row_scales, column_scales):
        return gemm.blockwise_fp8_product(read(x), read(w), sizes, row_scales, column_scales,
                                          out_dtype=jnp.float32)

    def truth(x, w, row_scales, column_scales):
        wide = jnp.float64

        def expert(operands):
            # An expert's share of rows by its matrix, each code times its block's scales (exact).
            codes, matrix, by_rows, by_columns = operands
            scaled = read(codes).astype(wide) * jnp.repeat(by_rows.T.astype(wide), 128, axis=1)
            columns = jnp.repeat(jnp.repeat(by_columns.astype(wide), 128, axis=0), per, axis=1)
            return scaled @ (read(matrix).astype(wide) * columns.T).T

        row_blocks = jnp.transpose(row_scales.reshape(blocks, groups, share), (1, 0, 2))
        return jax.lax.map(expert, (x.reshape(groups, share, depth), w, row_blocks, column_scales)).reshape(
            rows, width)

    with generation.routes() as routes:
        assert_as_exact(jax.jit(unnamed), arm(cublaslt_shares), draw, label, seeds=blockwise_matrix.SEEDS,
                        truth_fn=jax.jit(truth))
    return {route.kernel for route in routes if route.choice == "blockwise_fp8"}


E5M2_EDGES = {
    "row first": ((32768.0, 32768.0, 40960.0, 16384.0), (32768.0, 32768.0, 32768.0, 8192.0),
                  ((2.0 ** 23 + 3) * 2.0 ** 25, 9942050.0 * 2.0 ** 25)),
    "column first": ((32768.0, 32768.0, 40960.0, 16384.0), (32768.0, 32768.0, 32768.0, 8192.0),
                     ((2.0 ** 23 + 3) * 2.0 ** 81, 9942050.0 * 2.0 ** -31)),
}
"""E5M2 steps whose scaled partial is fp32's largest (row 13291), each its leading codes in each row and in
each column and its row and column scales: a partial (27/16) 2^31, past any E4M3 step's 2^25, times the row
scale first, where the scales' rounded product first rounds past fp32's overflow midpoint; and times the
column scale first, the row scale's intermediate past fp32's largest (`precision.scaled_partial`'s orders,
XLA's arm's)."""


def _e5m2_edge(edge: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float], np.float32]:
    """`E5M2_EDGES[edge]`'s codes as rows of `blockwise_matrix.DEPTH` (every code past them zero), its scales,
    and its one scaled partial, fp32's largest (the portable arm's, `precision.scaled_partial`'s)."""
    leading, columns, scales = E5M2_EDGES[edge]
    rows, matrix = np.zeros(blockwise_matrix.DEPTH, np.float32), np.zeros(blockwise_matrix.DEPTH, np.float32)
    rows[:len(leading)], matrix[:len(columns)] = leading, columns
    return rows, matrix, scales, np.finfo(np.float32).max


def an_e5m2_blockwise_product_at_fp32s_largest_is_finite(edge: str, interpret_on_cpu: bool = False) -> None:
    """A blockwise E5M2 product through the template whose first 128-deep block holds `E5M2_EDGES[edge]`'s
    codes at its scales: each entry fp32's largest, `precision.scaled_partial`'s, XLA's arm's (row 13291)."""
    rows, matrix, scales, want = _e5m2_edge(edge)
    out = _edge_product(rows, matrix, scales, jnp.float8_e5m2, interpret_on_cpu)
    np.testing.assert_array_equal(out, np.full(out.shape, want, np.float32))


def an_e5m2_blockwise_kernel_gradient_at_fp32s_largest_is_finite(edge: str, interpret_on_cpu: bool = False
                                                                 ) -> None:
    """A blockwise E5M2 kernel gradient through the template, one group of one 128-row block whose depth
    rows each hold `E5M2_EDGES[edge]`'s row codes and its columns its column codes, at its scales: each entry
    fp32's largest, as the product's (`mosaic_tgmm.tgmm`'s step scaling, row 13291). Its routes name the
    template (row 13292)."""
    rows, matrix, (row_scale, column_scale), want = _e5m2_edge(edge)
    lhs_t = np.broadcast_to(rows[:128], (GRADIENT_DEPTH, 128)).astype(jnp.float8_e5m2)
    rhs_t = np.broadcast_to(matrix[:128], (GRADIENT_WIDTH, 128)).astype(jnp.float8_e5m2)
    scales = (np.full((1, GRADIENT_DEPTH), row_scale, np.float32), np.full((1, GRADIENT_WIDTH), column_scale,
                                                                            np.float32))
    with generation.chosen(blockwise_fp8="mosaic"), generation.routes() as routes:
        out = jax.jit(lambda *ops: gemm.blockwise_fp8_kernel_gradient(
            *ops[:2], np.asarray([1], np.int32), *ops[2:], out_dtype=jnp.float32,
            interpret_on_cpu=interpret_on_cpu))(lhs_t, rhs_t, *scales)
    assert ("blockwise_fp8", "mosaic") in {(route.choice, route.kernel) for route in routes}
    np.testing.assert_array_equal(np.asarray(out), np.full(out.shape, want, np.float32))


GRADIENT_BLOCKS = (1, 0, 2, 1)
"""The kernel gradient cells' groups' 128-row blocks: an empty group among them."""
GRADIENT_DEPTH, GRADIENT_WIDTH = 256, 256


def _gradient_operands(seed: int) -> tuple:
    """A kernel gradient's FP8 operands (rows contiguous: `[depth, rows]`, `[width, rows]`) and each 128-row
    block's depth rows' and columns' scales."""
    rng = np.random.default_rng(seed)
    rows = 128 * sum(GRADIENT_BLOCKS)
    # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device.
    return (rng.normal(size=(GRADIENT_DEPTH, rows)).astype(jnp.float8_e4m3fn),
            rng.normal(size=(GRADIENT_WIDTH, rows)).astype(jnp.float8_e4m3fn),
            rng.uniform(0.5, 2.0, size=(rows // 128, GRADIENT_DEPTH)).astype(np.float32),
            rng.uniform(0.5, 2.0, size=(rows // 128, GRADIENT_WIDTH)).astype(np.float32))


def _gradient(kernel: str, interpret: bool = False):
    """The blockwise FP8 kernel gradient of `_gradient_operands`, its selector naming `kernel`."""
    blocks = np.asarray(GRADIENT_BLOCKS, np.int32)

    def gradient(*operands):
        with generation.chosen(blockwise_fp8=kernel):
            return gemm.blockwise_fp8_kernel_gradient(*operands[:2], blocks, *operands[2:],
                                                      out_dtype=jnp.float32, interpret_on_cpu=interpret)
    return gradient


def _blocked(lhs_t, rhs_t, row_scales, column_scales, wide, precision=None):
    """Each 128-row block's partial in `wide` at `precision`, times its scales, added in order into its
    group's sum: the kernel gradient's definition, written out (a truth's in float64)."""
    out = jnp.zeros((len(GRADIENT_BLOCKS), GRADIENT_DEPTH, GRADIENT_WIDTH), wide)
    owners = np.repeat(np.arange(len(GRADIENT_BLOCKS)), np.asarray(GRADIENT_BLOCKS))
    for block, owner in enumerate(owners):
        rows = slice(128 * block, 128 * (block + 1))
        partial = jnp.dot(lhs_t[:, rows], rhs_t[:, rows].T, precision=precision, preferred_element_type=wide)
        out = out.at[owner].add(partial * row_scales[block, :, None].astype(wide)
                                * column_scales[block, None, :].astype(wide))
    return out


def _gradient_truth(lhs_t, rhs_t, *scales):
    wide = jnp.float64
    return _blocked(lhs_t.astype(wide), rhs_t.astype(wide), *scales, wide)


def _gradient_cublaslt(*operands):
    """cuBLASLt's FP8 GEMM on the kernel gradient's codes a block at a time (`blockwise_matrix.cublaslt_arm`:
    its blocks' dots of the FP8 codes into fp32 at `CUBLASLT_PRECISION`, cuBLASLt's fast accumulation), each
    partial scaled and added in order. The precision read as a name of this module's: a test module an arm
    reads through is no value its prepare's statement holds (`truths_ahead.arm_role`), and the arm would run
    unprepared."""
    return _blocked(*operands, jnp.float32, precision=CUBLASLT_PRECISION)


def a_blockwise_kernel_gradient_is_on_par(interpret: bool = False):
    """Each group's rows of FP8 operands (rows contiguous) contracted over its whole 128-row blocks, each
    block's partial times its depth rows' and its columns' scales before it is added to its group's sum,
    through the template named (`mosaic_tgmm.tgmm`'s `k_major` and `step_scales`), on par with cuBLASLt's FP8
    GEMM on the same codes a block at a time (check 1, `_gradient_cublaslt`: block-scaled FP8 on Hopper is
    held at parity with cuBLASLt), from float64; an empty group's gradient is zero. On this GPU, or
    `interpret`ed (test_gpu_gemm's cell)."""
    reference = blockwise_matrix.cublaslt_arm(_gradient_cublaslt)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_gradient("mosaic", interpret)), reference, _gradient_operands,
                        "blockwise kernel gradient", seeds=blockwise_matrix.SEEDS,
                        truth_fn=_gradient_truth)
    assert ("blockwise_fp8", "mosaic") in {(route.choice, route.kernel) for route in routes}

def a_blockwise_kernel_gradients_portable_arm_sums_exactly():
    """On this GPU, under its lane's flags (the CUDA lane's deterministic ops, which keep XLA's Triton GEMMs
    off), the kernel gradient's portable arm (`blockwise_fp8` chosen `xla`, `gemm._blocks_summed`) on par
    with the FP8 codes' values multiplied in fp32 at the highest precision (check 1), from float64: each
    block's products exact and summed into fp32, as the FP8 contract's reference arm states them
    (docs/design/testing.md, "FP8 products"). Its dot of the widened codes was XLA's to fold into cuBLASLt's
    FP8 GEMM there, 4.43e-5 from float64 against 4.05e-8 on a GH200 (M-EM-17c)."""
    def values(*operands):
        lhs_t, rhs_t, *scales = operands
        return _blocked(lhs_t.astype(jnp.float32), rhs_t.astype(jnp.float32), *scales, jnp.float32,
                        jax.lax.Precision.HIGHEST)

    assert_as_exact(jax.jit(_gradient("xla")), jax.jit(values), _gradient_operands,
                    "blockwise kernel gradient's portable arm", seeds=blockwise_matrix.SEEDS,
                    truth_fn=_gradient_truth)


def a_blockwise_chain_is_its_two_projections_apart(rows: int, *, interpret: bool) -> None:
    """The interpreted chain's GELU value and all gradients are bitwise the projections apart. On Hopper
    the gradients are still bitwise; the value must hold Check 1, since Mosaic and XLA can evaluate tanh
    differently. 384 rows exercise a partial final share of the transposed scale output."""
    group_blocks = (rows // 128,)
    sizes = np.asarray(group_blocks, np.int32)

    def draw(seed):
        rng = np.random.default_rng(8547 + seed)
        return tuple(np.asarray(rng.normal(size=shape) * scale, dtype=jnp.bfloat16) for shape, scale in
                     (((rows, 256), 1), ((1, 256, 384), 1 / 16), ((1, 384, 256), 1 / 16)))

    def chained(x, up, down):
        return projections.blockwise_chain(x, up, down, jax.nn.gelu, out_dtype=jnp.bfloat16,
                                           interpret_on_cpu=interpret)

    def apart(x, up, down):
        hidden = projections.blockwise_fp8_projection(x, up, sizes, out_dtype=jnp.bfloat16,
                                                      interpret_on_cpu=interpret)
        return projections.blockwise_fp8_projection(jax.nn.gelu(hidden).astype(jnp.bfloat16), down,
                                                    sizes, out_dtype=jnp.bfloat16,
                                                    interpret_on_cpu=interpret)

    assumed = generation.assumed("sm90") if interpret else contextlib.nullcontext()
    with assumed, generation.chosen(blockwise_fp8="mosaic"), generation.routes() as routes:
        if not interpret:
            product = blockwise_matrix.recipe_truth(group_blocks)

            def truth(x, up, down):
                hidden = product(x, up).astype(jnp.bfloat16)
                activated = jax.nn.gelu(hidden.astype(jnp.float64)).astype(jnp.bfloat16)
                return product(activated.astype(jnp.float64), down)

            assert_as_exact(jax.jit(chained), jax.jit(apart), draw, f"blockwise GELU chain ({rows} rows)",
                            seeds=blockwise_matrix.SEEDS, truth_fn=jax.jit(truth))
        args = draw(0)
        cotangent = np.asarray(np.random.default_rng(8548).normal(size=(rows, 256)), dtype=jnp.bfloat16)
        fused = jax.jit(with_gradients(chained))(*args, cotangent)
        separate = jax.jit(with_gradients(apart))(*args, cotangent)
    first = 0 if interpret else 1
    blockwise_matrix.assert_bitwise_leaves(("value", "d_x", "d_up", "d_down")[first:], fused[first:],
                                           separate[first:])
    assert ("blockwise_fp8", "mosaic") in {(route.choice, route.kernel) for route in routes}


def a_quantizing_epilogue_rounds_before_subtraction(gpu: str, *, interpret: bool = False) -> None:
    """(129/128)(127/128) is 1 - 2^-14: in bf16 the product rounds to 1, so subtracting 1 must encode
    positive zero, not the negative residual of a fused multiply-add. Read the epilogue's raw code bytes,
    before a down projection can hide a difference."""
    from dew.nn.kernels.templates.gemm import quantized

    def activate(x):
        return x * (127 / 128) - 1

    x = jnp.full((256, 256), 129 / 128, dtype=jnp.bfloat16)
    fp4 = gpu == "sm100"
    finish = (quantized.nvfp4_epilogue if fp4 else quantized.blockwise_fp8_epilogue)(activate)
    sides = (Side(jnp.full(x.shape[:1], 2.0 ** -14, jnp.float32), ("rows",)),) if fp4 else ()
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
        rounded, codes, _ = gemm.gemm(x, jnp.eye(256, dtype=x.dtype), epilogue=Hook(finish, sides),
                                      out_dtypes=(x.dtype, jnp.uint8, jnp.uint8 if fp4 else jnp.float32),
                                      out_dtype=x.dtype, interpret_on_cpu=interpret)
    assert ("grouped_matmul", "mosaic") in {(route.choice, route.kernel) for route in routes}
    np.testing.assert_array_equal(rounded, x)
    np.testing.assert_array_equal(codes, np.uint8(0))


def test_a_blockwise_fp8_epilogues_codes_and_scales_are_the_recipes():
    """The blockwise quantizing epilogue (`quantized.blockwise_fp8_epilogue`) on XLA's route of a product:
    its stored product rounded once, and its codes and transposed 1 x 128 scales of the activated product,
    bitwise `projections.rows_quantized` of the activation of that rounded product (row 8547), including
    rows of zeros (amax floored at 1e-4), a block past E4M3's range, and blocks holding an infinity and a
    NaN beside finite and zero values."""
    from dew.nn.kernels.templates.gemm import quantized

    rng = np.random.default_rng(8550)
    values = rng.normal(size=(128, 256)).astype(np.float32)
    values[3] = 0.0
    values[5, :128] *= 1e4
    values[7, 0], values[7, 1:4] = np.inf, (1.0, 0.0, -2.0)  # an infinite block's codes: the recipe's
    values[9, 130], values[9, 131:134] = np.nan, (1.0, 0.0, -2.0)  # a NaN block's
    acc = jnp.asarray(values)
    rounded, codes, scales = quantized.blockwise_fp8_epilogue(jax.nn.relu)(acc)
    stored_scales = quantized.stored(scales, (128, True))
    want_codes, want_scales = projections.rows_quantized(jax.nn.relu(acc.astype(jnp.bfloat16)).astype(
        jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(rounded).view(np.uint16),
                                  np.asarray(acc.astype(jnp.bfloat16)).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(codes).view(np.uint8), np.asarray(want_codes).view(np.uint8))
    np.testing.assert_array_equal(np.asarray(stored_scales).view(np.uint32),
                                  np.asarray(want_scales.T).view(np.uint32))


def fp8_codes_convert_as_the_rounding_does():
    """On a GPU, `fake_quant.fp8_codes`' conversion (XLA's float32 to E4M3FN and back) is its rounding by
    arithmetic (`fake_quant._round_e4m3fn`) bit for bit, at every E4M3 code, each midpoint between two and
    the float32s either side of it, the subnormal codes' range, both zeros, values past 448 and NaN (row
    14171). Run by tests/test_gpu_gemm.py's cells: a CPU's codes take the rounding alone."""
    from dew.algebra import bits
    from dew.nn import fake_quant

    grid = np.unique(np.abs(np.arange(256, dtype=np.uint8).view(jnp.float8_e4m3fn).astype(np.float32)))
    grid = grid[np.isfinite(grid)]
    midpoints = (grid[:-1] + grid[1:]) / 2
    near = np.concatenate([np.nextafter(points, direction) for points in (grid, midpoints)
                           for direction in (-np.inf, np.inf)])
    small = np.float32(2.0 ** -9) * np.linspace(0, 2, 4097, dtype=np.float32)
    # Past 448 (448 to 464 among them) the clip ahead of the convert takes each value to 448.
    past = np.concatenate([np.linspace(448, 464, 65, dtype=np.float32), [480.0, 1e9, np.inf]])
    every = np.concatenate([grid, midpoints, near, small, past, [0.0]])
    values = np.concatenate([every, -every, [np.nan]]).astype(np.float32)
    words = np.concatenate([values, np.zeros(-len(values) % bits.E4M3.codes_per_word, np.float32)])
    # Whole words, a natural short tail, and a non-square transpose inside the executable. The last
    # case fuses the same transpose that forms the training bank into the clipped E4M3 conversion.
    def encode(x, *, transposed):
        return fake_quant.fp8_codes(x.T if transposed else x, transposed=transposed)
    for source, transposed in ((words, False), (np.append(words, np.float32(-448)), False),
                               (words.reshape(4, -1), True)):
        shaped = jnp.asarray(source)
        code = functools.partial(encode, transposed=transposed)
        ordered = jnp.asarray(source.T) if transposed else shaped
        rounded = jax.jit(lambda x: fake_quant._round_e4m3fn(jnp.clip(x, -448, 448)))(ordered)
        for excess in (False, True):
            converted = jax.jit(code, compiler_options={"xla_allow_excess_precision": excess})(shaped)
            _same_codes(converted, rounded)
        # The casts' native JVP would pass a tangent through; the rounding's derivative is zero.
        differentiated = jax.jit(functools.partial(jax.jvp, code))
        _, tangent = differentiated((shaped,), (jnp.ones_like(shaped),))
        np.testing.assert_array_equal(np.asarray(tangent), np.zeros(ordered.shape, np.float32))


def _same_codes(converted, rounded):
    """`fp8_codes_convert_as_the_rounding_does`' comparison: the stored E4M3FN bytes alike, and every value
    but a NaN's (whose payload no code stores) alike."""
    for array in (converted, rounded):
        assert np.asarray(array).dtype == np.float32
    np.testing.assert_array_equal(np.asarray(converted.astype(jnp.float8_e4m3fn)).view(np.uint8),
                                  np.asarray(rounded.astype(jnp.float8_e4m3fn)).view(np.uint8))
    number = ~np.isnan(np.asarray(rounded))
    np.testing.assert_array_equal(np.isnan(np.asarray(converted)), ~number)
    np.testing.assert_array_equal(np.asarray(converted)[number].view(np.uint32),
                                  np.asarray(rounded)[number].view(np.uint32))


def _swiglu(gate, up):
    """A gated MLP's SwiGLU of its rounded gate and up, in fp32."""
    return jax.nn.silu(gate.astype(jnp.float32)) * up.astype(jnp.float32)


def test_a_dense_step_scaled_kernel_gradient_reads_no_group_sizes():
    """A blockwise FP8 recipe's kernel gradient (`grouped_quantized.MosaicStepScaledTgmm`) called dense, its
    256 rows two 128-row steps on an H100's derivation: its walk is the dense one its planner priced, its
    tables static (`mosaic_tgmm.tgmm`'s `dense`), so its program reads its group sizes nowhere (row 15668: the
    launch dropped `dense` at its emission and its kernel walked a grouped table its planner never priced)."""
    from dew.nn import programs
    from dew.nn.kernels import grouped_quantized

    fp8 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float8_e4m3fn)
    scales = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.float32)

    def gradient(tokens, cotangent, sizes, rows, columns):
        return grouped_quantized.MosaicStepScaledTgmm()(
            tokens, cotangent, sizes, out_dtype="float32", interpret=False, exact_sums=True, dense=True,
            step_scales=(rows, columns))

    with generation.assumed("sm90"):
        program = jax.make_jaxpr(gradient)(fp8((256, 128)), fp8((256, 128)),
                                           jax.ShapeDtypeStruct((1,), jnp.int32), scales((2, 128)),
                                           scales((2, 128)))
    flat = programs.flattened(program.jaxpr)[0]
    sizes = flat.invars[2]
    assert not [eqn.primitive.name for eqn in flat.eqns if sizes in eqn.invars]
