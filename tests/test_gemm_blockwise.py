"""`gemm.blockwise_fp8_product` (DeepSeek-V3's blockwise FP8, row 4518) on the CPU: the template's
step-scaled walk, interpreted as an H100's, against XLA's scaled-block sum (check 1)."""

import contextlib
import functools

import blockwise_matrix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from blockwise_matrix import CUBLASLT_PRECISION
from generation_support import INTERPRETS
from low_precision_support import routed
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import gemm, generation, projections
from dew.nn.kernels.templates.gemm import quantized, tiling


def _every_block(code: float) -> np.ndarray:
    """A row of `blockwise_matrix.DEPTH` codes, `code` first in each 128-deep block, every other zero."""
    row = np.zeros(blockwise_matrix.DEPTH, np.float32)
    row[0::128] = code
    return row


def _edge_product(row_codes, column_codes, scales: tuple[float, float], dtype, interpret_on_cpu: bool
                  ) -> np.ndarray:
    """The blockwise FP8 product through the template, named by its routes: an XLA fallback scaling each
    partial in `precision.scaled_partial`'s orders reads the same exact value of no kernel (row 13292)."""
    blocks = blockwise_matrix.DEPTH // 128
    rows = np.broadcast_to(np.asarray(row_codes, np.float32), (blockwise_matrix.ROWS, blockwise_matrix.DEPTH))
    matrices = np.broadcast_to(np.asarray(column_codes, np.float32),
                               (1, blockwise_matrix.WIDTH, blockwise_matrix.DEPTH))
    row_scales = np.full((blocks, blockwise_matrix.ROWS), scales[0], np.float32)
    column_scales = np.full((1, blocks, blockwise_matrix.WIDTH), scales[1], np.float32)
    out, _ = routed(lambda *ops: gemm.blockwise_fp8_product(*ops[:2], blockwise_matrix._sizes(1), *ops[2:],
                                                            out_dtype=jnp.float32),
                    rows.astype(dtype), matrices.astype(dtype), row_scales, column_scales,
                    choice="blockwise_fp8", kernel="rime")
    return np.asarray(out)


def a_blockwise_fp8_product_at_large_finite_scales_is_finite(interpret_on_cpu: bool = False) -> None:
    """`blockwise_matrix`: each block's scaled partial is 2^122, finite, though the two scales' own
    product overflows (row 13257)."""
    out = _edge_product(_every_block(2.0 ** -3), _every_block(2.0 ** -3), (2.0 ** 64, 2.0 ** 64),
                        jnp.float8_e4m3fn, interpret_on_cpu)
    np.testing.assert_array_equal(out, np.full(out.shape, blockwise_matrix.DEPTH // 128 * 2.0 ** 122,
                                               np.float32))


@pytest.mark.parametrize("target", ["sm100", "sm103"])
def test_a_windowed_launchs_scale_loads_land_within_the_windows_before_them(target):
    """Row 17541: a windowed launch's plan of its epilogue's scale loads (`step_scales.loads_of`) at a 128 x
    128 tcgen05 tile on a B200 and a B300, over one window, a prime count and DeepSeek-V3's 56: its loads
    hold every window once, the last the rest, and a load's copy, issued once its threads meet and at the
    part's measured latency (`barrier_seconds`, `copy_latency`), lands within as many windows' products (the
    windows of the load before it), or one load holds them all; one window, one load and one buffer; past one
    window a load, as many as the shared memory its ring leaves holds (`within`)."""
    from dew.nn.kernels.templates.gemm import pricing, step_scales

    tile = tiling.Tiles(128, 128, 128, 4, 1, family="tcgen05")
    found = generation.gpu_target(target)
    family = pricing.family_of(tile, jnp.float8_e4m3fn, found)
    fixed, per_byte = found.copy_latency
    window = pricing.step_seconds(tile, found, (1, 1), issued=jnp.float8_e4m3fn)

    scales = 4 * (tile.share + pricing.tile_columns(tile, family))  # a window's fp32 scales' bytes

    def lands(windows: int) -> bool:
        return found.barrier_seconds + fixed + windows * scales * per_byte <= windows * window

    for steps in (1, 17, 56):
        plan = step_scales.loads_of(tile, family, steps, found)
        assert 1 <= plan.last <= plan.windows <= steps, plan
        assert (plan.loads - 1) * plan.windows + plan.last == steps, plan
        assert plan.loads == 1 or lands(plan.windows), plan
        # No shared memory past the ring's depth holds one window a load; a block's room, the plan's own.
        assert step_scales.within(plan, 0, tile, 128).windows == 1
        assert step_scales.within(plan, 1 << 20, tile, 128) == plan
    assert step_scales.loads_of(tile, family, 1, found).slots == 1


E5M2_EDGES = {
    "row first": ((32768.0, 32768.0, 40960.0, 16384.0), (32768.0, 32768.0, 32768.0, 8192.0),
                  ((2.0 ** 23 + 3) * 2.0 ** 25, 9942050.0 * 2.0 ** 25)),
}
"""An E5M2 step whose scaled partial is fp32's largest (row 13291) with the row scale first,
`precision.scaled_partial`'s order; multiplying the scales first rounds past the overflow midpoint."""


def _e5m2_edge(edge: str) -> tuple[np.ndarray, np.ndarray, tuple[float, float], np.float32]:
    """`E5M2_EDGES[edge]`'s codes as rows of `blockwise_matrix.DEPTH` (every code past them zero), its scales,
    and its one scaled partial, fp32's largest (the portable arm's, `precision.scaled_partial`'s)."""
    leading, columns, scales = E5M2_EDGES[edge]
    rows, matrix = np.zeros(blockwise_matrix.DEPTH, np.float32), np.zeros(blockwise_matrix.DEPTH, np.float32)
    rows[:len(leading)], matrix[:len(columns)] = leading, columns
    return rows, matrix, scales, np.finfo(np.float32).max


def an_e5m2_blockwise_kernel_gradient_at_fp32s_largest_is_finite(edge: str, interpret_on_cpu: bool = False
                                                                 ) -> None:
    """`mosaic_tgmm.tgmm`'s step scaling, as the product's (row 13291).
    Its routes name the template (row 13292)."""
    rows, matrix, (row_scale, column_scale), want = _e5m2_edge(edge)
    lhs_t = np.broadcast_to(rows[:128], (GRADIENT_DEPTH, 128)).astype(jnp.float8_e5m2)
    rhs_t = np.broadcast_to(matrix[:128], (GRADIENT_WIDTH, 128)).astype(jnp.float8_e5m2)
    scales = (np.full((1, GRADIENT_DEPTH), row_scale, np.float32), np.full((1, GRADIENT_WIDTH), column_scale,
                                                                            np.float32))
    def gradient(*ops):
        return gemm.blockwise_fp8_kernel_gradient(*ops[:2], np.asarray([1], np.int32), *ops[2:],
                                                  out_dtype=jnp.float32)

    out, _ = routed(gradient, lhs_t, rhs_t, *scales, choice="blockwise_fp8", kernel="rime")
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
                                                      out_dtype=jnp.float32)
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
    """cuBLASLt's FP8 GEMM on the kernel gradient's codes (`blockwise_matrix.cublaslt_arm`).
    Precision a module name: an arm's prepare holds no test module's value (`truths_ahead.arm_role`)."""
    return _blocked(*operands, jnp.float32, precision=CUBLASLT_PRECISION)


def a_blockwise_kernel_gradient_is_on_par(interpret: bool = False):
    """`mosaic_tgmm.tgmm` (`k_major`, `step_scales`): each block's partial scaled before the group sum, an
    empty group's zero. Check 1 (`_gradient_cublaslt`): block-scaled FP8 on Hopper at cuBLASLt parity."""
    reference = blockwise_matrix.cublaslt_arm(_gradient_cublaslt)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_gradient("rime", interpret)), reference, _gradient_operands,
                        "blockwise kernel gradient", seeds=blockwise_matrix.SEEDS,
                        truth_fn=_gradient_truth)
    assert ("blockwise_fp8", "rime") in {(route.choice, route.kernel) for route in routes}

def a_blockwise_recipe_on_blackwell_holds_check_1() -> None:
    """The blockwise FP8 recipe's training step on a B200 or a B300 itself (tests/test_gpu_gemm.py's cell):
    its forward, input and kernel gradients Blackwell's block-scaled products (`gemm.BLOCKWISE_MX`, the
    scales restated `projections.as_mx`) against the recipe pinned to XLA's blockwise sums, check 1 from the
    recipe's float64 truth (`blockwise_matrix.recipe_truth`) at a mixture's widths: 4096 routed rows over
    three experts, one empty, 2048 deep and 1024 wide."""
    blocks = jnp.asarray([8, 0, 24], jnp.int32)
    rows, depth, width = 4096, 2048, 1024

    def projection(kernel):
        def run(x, w):
            with generation.chosen(blockwise_fp8=kernel):
                return projections.blockwise_fp8_projection(x, w, blocks, out_dtype=jnp.float32)
        return run

    def draw(seed):
        rng = np.random.default_rng(16706 + seed)
        return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(3, depth, width)) / np.sqrt(depth), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(rows, width)), jnp.float32))

    with generation.routes() as routes:
        native, portable = (jax.jit(with_gradients(projection(kernel))) for kernel in ("rime", "xla"))
        assert_as_exact(native, portable, draw, "blockwise recipe on Blackwell", seeds=blockwise_matrix.SEEDS,
                        truth_fn=with_gradients(blockwise_matrix.recipe_truth(blocks)))
    assert ("blockwise_fp8", "rime") in {(route.choice, route.kernel) for route in routes}, routes


def a_blockwise_kernel_gradients_portable_arm_sums_exactly():
    """`blockwise_fp8` chosen `xla`, `gemm._blocks_summed`: each block's products exact, summed into fp32.
    XLA folded the widened codes' dot into a cuBLASLt FP8 GEMM, error orders of magnitude off on GH200."""
    def values(*operands):
        lhs_t, rhs_t, *scales = operands
        return _blocked(lhs_t.astype(jnp.float32), rhs_t.astype(jnp.float32), *scales, jnp.float32,
                        jax.lax.Precision.HIGHEST)

    assert_as_exact(jax.jit(_gradient("xla")), jax.jit(values), _gradient_operands,
                    "blockwise kernel gradient's portable arm", seeds=blockwise_matrix.SEEDS,
                    truth_fn=_gradient_truth)


def a_blockwise_chain_is_its_two_projections_apart(rows: int, *, interpret: bool, chip="sm90") -> None:
    """`projections.chain`'s blockwise FP8: on Hopper the value only holds Check 1, as Rime and XLA can
    evaluate tanh differently. 384 rows exercise a partial final share of the transposed scale output."""
    group_blocks = (rows // 128,)
    sizes = np.asarray(group_blocks, np.int32)

    def draw(seed):
        rng = np.random.default_rng(8547 + seed)
        return tuple(np.asarray(rng.normal(size=shape) * scale, dtype=jnp.bfloat16) for shape, scale in
                     (((rows, 256), 1), ((1, 256, 384), 1 / 16), ((1, 384, 256), 1 / 16)))

    def chained(x, up, down):
        return projections.chain("blockwise_fp8", x, up, down, jax.nn.gelu, out_dtype=jnp.bfloat16,
                                 interpret_on_cpu=interpret)

    def apart(x, up, down):
        hidden = projections.blockwise_fp8_projection(x, up, sizes, out_dtype=jnp.bfloat16,
                                                      interpret_on_cpu=interpret)
        return projections.blockwise_fp8_projection(jax.nn.gelu(hidden).astype(jnp.bfloat16), down,
                                                    sizes, out_dtype=jnp.bfloat16,
                                                    interpret_on_cpu=interpret)

    assumed = generation.assumed(chip) if interpret else contextlib.nullcontext()
    with assumed, generation.chosen(blockwise_fp8="rime"), generation.routes() as routes:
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
    assert ("blockwise_fp8", "rime") in {(route.choice, route.kernel) for route in routes}


def test_a_blockwise_fp8_epilogues_codes_and_scales_are_the_recipes():
    """`quantized.QuantizedRows` of blockwise FP8 on XLA's route: `projections.rows_quantized` of the
    activated, once-rounded product (row 8547); a zero row's amax floored at 1e-4."""
    rng = np.random.default_rng(8550)
    values = rng.normal(size=(128, 256)).astype(np.float32)
    values[3] = 0.0
    values[5, :128] *= 1e4
    values[7, 0], values[7, 1:4] = np.inf, (1.0, 0.0, -2.0)  # an infinite block's codes: the recipe's
    values[9, 130], values[9, 131:134] = np.nan, (1.0, 0.0, -2.0)  # a NaN block's
    acc = jnp.asarray(values)
    rounded, codes, scales = quantized.QuantizedRows(jax.nn.relu)(acc)
    stored_scales = quantized.stored(scales, (128, True))
    want_codes, want_scales = projections.rows_quantized(jax.nn.relu(acc.astype(jnp.bfloat16)).astype(
        jnp.bfloat16))
    np.testing.assert_array_equal(np.asarray(rounded).view(np.uint16),
                                  np.asarray(acc.astype(jnp.bfloat16)).view(np.uint16))
    np.testing.assert_array_equal(np.asarray(codes).view(np.uint8), np.asarray(want_codes).view(np.uint8))
    np.testing.assert_array_equal(np.asarray(stored_scales).view(np.uint32),
                                  np.asarray(want_scales.T).view(np.uint32))


def fp8_codes_convert_as_the_rounding_does():
    """`fake_quant.fp8_codes`' convert (XLA's float32 to E4M3FN and back) on a GPU (row 14171).
    Run by tests/test_gpu_gemm.py's cells: a CPU's codes take the rounding alone."""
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
            # The stored E4M3FN bytes alike, and every value but a NaN's (whose payload no code stores).
            assert np.asarray(converted).dtype == np.asarray(rounded).dtype == np.float32
            np.testing.assert_array_equal(np.asarray(converted.astype(jnp.float8_e4m3fn)).view(np.uint8),
                                          np.asarray(rounded.astype(jnp.float8_e4m3fn)).view(np.uint8))
            number = ~np.isnan(np.asarray(rounded))
            np.testing.assert_array_equal(np.isnan(np.asarray(converted)), ~number)
            np.testing.assert_array_equal(np.asarray(converted)[number].view(np.uint32),
                                          np.asarray(rounded)[number].view(np.uint32))
        # The casts' native JVP would pass a tangent through; the rounding's derivative is zero.
        differentiated = jax.jit(functools.partial(jax.jvp, code))
        _, tangent = differentiated((shaped,), (jnp.ones_like(shaped),))
        np.testing.assert_array_equal(np.asarray(tangent), np.zeros(ordered.shape, np.float32))


@INTERPRETS
def test_a_blockwise_recipe_on_blackwell_runs_its_block_scaled_products_as_its_own(monkeypatch):
    """The blockwise FP8 recipe's projection of grouped rows (`projections.blockwise_fp8_projection`: its
    forward, input and kernel gradients) as a B200's: each product Rime's, routed and pinned as the recipe's
    own, bitwise its XLA route's (the recipe pinned there: each block's scaled partial summed). Values signed
    powers of two over a few binades, so each block takes its own scale and every sum is exact; one group
    empty. Named on an H100, the recipe's chain its step-scaled walk's still."""
    rng = np.random.default_rng(16706)
    blocks = jnp.asarray([1, 0, 2], jnp.int32)

    def values(shape):
        return jnp.asarray(rng.integers(-1, 2, shape) * np.exp2(rng.integers(-3, 4, shape)), jnp.float32)

    x, w, cotangent = values((384, 256)), values((3, 256, 256)), values((384, 256))

    def step(kernel):
        def loss(x, w):
            out = projections.blockwise_fp8_projection(x, w, blocks, out_dtype=jnp.float32,
                                                       interpret_on_cpu=True)
            return jnp.sum(out * cotangent), out

        with (generation.assumed("sm100"), generation.chosen(blockwise_fp8=kernel),
              generation.routes() as routes):
            (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(x, w)
        taken = {(route.choice, route.kernel) for route in routes if route.choice in (
            generation.Choice.BLOCKWISE_FP8, generation.Choice.MXFP8)}
        return [np.asarray(each) for each in (out, *grads)], taken

    (native, native_routes), (blockwise, xla_routes) = step("rime"), step("xla")
    assert native_routes == {(generation.Choice.BLOCKWISE_FP8, "rime")}, native_routes
    assert xla_routes == {(generation.Choice.BLOCKWISE_FP8, "xla")}, xla_routes
    # Named on an H100, whose warpgroup MMA takes no block scales: the recipe's step-scaled walk, its chain's
    # too, the Blackwell form's unplanned tile handing the call on (`gemm.BLOCKWISE_MX`).
    def unused(*args, **kwargs):
        raise AssertionError("the step-scaled product built unused MX operands")

    with monkeypatch.context() as patch:
        patch.setattr(projections, "as_mx", unused)
        a_blockwise_chain_is_its_two_projections_apart(384, interpret=True)
    a_blockwise_chain_is_its_two_projections_apart(384, interpret=True, chip="sm100")
    for got, want in zip(native, blockwise, strict=True):
        np.testing.assert_array_equal(got, want)
