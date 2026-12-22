"""`gemm.blockwise_fp8_product` (DeepSeek-V3's blockwise FP8, row 4518) on the CPU: the template's
step-scaled walk, interpreted as an H100's, against XLA's scaled-block sum (check 1)."""

import contextlib
import functools

import blockwise_matrix
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_store import ShapedAlike
from blockwise_matrix import CUBLASLT_PRECISION, cublaslt_shares
from generation_support import INTERPRETS
from low_precision_support import routed
from reference_error import assert_as_exact, with_gradients

from dew.nn.kernels import gemm, generation, grouped_cells, grouped_quantized, projections
from dew.nn.kernels.templates.gemm import quantized, tiling
from dew.nn.kernels.templates.hooks import Hook, Side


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
                                                            out_dtype=jnp.float32,
                                                            interpret_on_cpu=interpret_on_cpu),
                    rows.astype(dtype), matrices.astype(dtype), row_scales, column_scales,
                    choice="blockwise_fp8", kernel="mosaic")
    return np.asarray(out)


def a_blockwise_fp8_product_at_large_finite_scales_is_finite(interpret_on_cpu: bool = False) -> None:
    """`blockwise_matrix`: each block's scaled partial is 2^122, finite, though the two scales' own
    product overflows (row 13257)."""
    out = _edge_product(_every_block(2.0 ** -3), _every_block(2.0 ** -3), (2.0 ** 64, 2.0 ** 64),
                        jnp.float8_e4m3fn, interpret_on_cpu)
    np.testing.assert_array_equal(out, np.full(out.shape, blockwise_matrix.DEPTH // 128 * 2.0 ** 122,
                                               np.float32))


RECEIPT_CELLS = {"routed gate forward": grouped_cells.ROUTED_GATE,
                 "routed gate input gradient": grouped_cells.ROUTED_DOWN}
"""DeepSeek-V3's routed gate, its input gradient launched at the down projection's extents: the products a
GH200 timed the template's walk at, as a model's call takes it unnamed (`gemm.BLOCKWISE_FP8`)."""


def _exact_operands(seed: int):
    """Exact FP8 operands and fp32 scales drawn from `seed`: codes powers of two over three binades, scales
    three times a power of two, so every partial, scaling and sum is exact (`codes`, `scales` of a shape)."""
    rng = np.random.default_rng(seed)

    def codes(shape):
        return jnp.asarray(rng.choice([-1, 1], shape) * np.exp2(rng.integers(0, 3, shape)), jnp.float8_e4m3fn)

    def scales(shape):
        return jnp.asarray(0.75 * np.exp2(rng.integers(0, 2, shape)), jnp.float32)

    return codes, scales


def _blockwise_run(call, operands: tuple, op_type: type, target: str, kernel: str):
    """`call` of `operands` jitted, interpreted on `target`, its blockwise FP8 route named `kernel`: its
    value, the configs of its `op_type` launches and its routes."""
    from dew.nn.kernels import tuning

    with (generation.assumed(target), generation.chosen(blockwise_fp8=kernel), tuning.seen() as seen,
          generation.routes() as routes):
        out = jax.jit(lambda *each: call(*each, out_dtype=jnp.float32, interpret_on_cpu=True))(*operands)
    launched = [each.config for each in seen if isinstance(each.op, op_type)]
    return np.asarray(out), launched, {(route.choice, route.kernel) for route in routes}


@INTERPRETS
@pytest.mark.parametrize(("target", "steps"), [("sm100", 1), ("sm100", 17), ("sm103", 17)],
                         ids=["one window", "a prime count", "a prime count, B300"])
@pytest.mark.parametrize("per", [1, 128], ids=["column scales", "weight blocks"])
def test_a_blockwise_product_on_a_b200_scales_each_window_as_its_epilogue_promotes_it(per, target, steps):
    """Row 17541: `gemm.blockwise_fp8_product` interpreted as a B200's (and a B300's) runs the template's
    step-scaled walk on tcgen05 (`MosaicStepScaledGmm`): each 128-deep window's partial scaled by its rows'
    and columns' fp32 scales as the epilogue promotes it, the epilogue loading them as its plan states
    (`step_scales.loads_of`, `persisted`): one window, one load into one buffer; seventeen, a few a load into
    two buffers by turns, as the part's copy latency asks (a B300's two a load, the last load the one left).
    A scale a column or a weight block's; three groups, one empty. Values powers of two over three binades
    and scales three times a power of two, so every partial, scaling and sum is exact: bitwise XLA's arm
    (`xla_products.step_scaled`)."""
    codes, scales = _exact_operands(17541)
    rows, depth, width = 384, steps * 128, 256
    sizes = jnp.asarray([128, 0, 256], jnp.int32)
    operands = (codes((rows, depth)), codes((3, width, depth)), sizes, scales((steps, rows)),
                scales((3, steps, width // per)))
    (native, configs, native_routes), (portable, _, xla_routes) = (
        _blockwise_run(gemm.blockwise_fp8_product, operands, grouped_quantized.MosaicStepScaledGmm, target,
                       kernel) for kernel in ("mosaic", "xla"))
    assert [config.family for config in configs if isinstance(config, tiling.Tiles)] == ["tcgen05"], configs
    assert native_routes == {(generation.Choice.BLOCKWISE_FP8, "mosaic")}, native_routes
    assert xla_routes == {(generation.Choice.BLOCKWISE_FP8, "xla")}, xla_routes
    np.testing.assert_array_equal(native, portable)


@INTERPRETS
@pytest.mark.parametrize("target", ["sm100", "sm103"], ids=["B200", "B300"])
def test_a_blockwise_kernel_gradient_on_blackwell_scales_each_groups_windows_as_its_epilogue_promotes_them(
        target):
    """Row 17619: `gemm.blockwise_fp8_kernel_gradient` interpreted as a B200's and a B300's runs the
    template's rows-contiguous kernel gradient on tcgen05 (`MosaicStepScaledTgmm`): each 128-row window of a
    group's rows, its partial summed exactly, scaled by its depth rows' and columns' fp32 scales as the
    epilogue promotes it, the epilogue loading them from the group's first step as its plan states
    (`step_scales.persisted`'s `placed`, a group's last load whole over its scales padded past their end:
    `windowed_rows`); groups of two, none and three steps. Values powers of two over three binades and
    scales three times a power of two, so every partial, scaling and sum is exact: bitwise XLA's arm."""
    codes, scales = _exact_operands(17619)
    blocks = np.asarray([2, 0, 3], np.int32)
    rows, depth, width = 128 * int(blocks.sum()), 256, 128
    operands = (codes((depth, rows)), codes((width, rows)), jnp.asarray(blocks), scales((rows // 128, depth)),
                scales((rows // 128, width)))
    (native, configs, native_routes), (portable, _, _) = (
        _blockwise_run(gemm.blockwise_fp8_kernel_gradient, operands, grouped_quantized.MosaicStepScaledTgmm,
                       target, kernel) for kernel in ("mosaic", "xla"))
    assert [config.family for config in configs if isinstance(config, tiling.Tiles)] == ["tcgen05"], configs
    assert native_routes == {(generation.Choice.BLOCKWISE_FP8, "mosaic")}, native_routes
    np.testing.assert_array_equal(native, portable)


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


def a_receipt_cells_blockwise_product_holds_check_1_unnamed(name: str) -> None:
    """`_shares_hold_check_1` against cuBLASLt's FP8 GEMM at extents a receipt timed on Hopper, as a
    model's call reaches it unnamed, through the template's walk (`gemm.BLOCKWISE_FP8`)."""
    taken = _shares_hold_check_1(RECEIPT_CELLS[name], f"blockwise receipt {name}")
    assert "mosaic" in taken, taken


def _shares_hold_check_1(cell: grouped_cells.Blockwise, label: str, *,
                         arm=blockwise_matrix.cublaslt_arm) -> set[str]:
    """`gemm.blockwise_fp8_product` against cuBLASLt's FP8 GEMM (docs/design/testing.md's reference); the
    kernels its route took. Codes as `uint8` bits: a receipt extent's float64 stack is 28 GiB."""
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
    # its first draws and the next seed's), each the one bank, within the prepare's memory (a bank
    # a seed exceeded it).
    bank = codes(np.random.default_rng(4518), (groups, width, depth))

    @ShapedAlike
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
                                                  out_dtype=jnp.float32, interpret_on_cpu=interpret_on_cpu)

    out, _ = routed(gradient, lhs_t, rhs_t, *scales, choice="blockwise_fp8", kernel="mosaic")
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
    """cuBLASLt's FP8 GEMM on the kernel gradient's codes (`blockwise_matrix.cublaslt_arm`).
    Precision a module name: an arm's prepare holds no test module's value (`truths_ahead.arm_role`)."""
    return _blocked(*operands, jnp.float32, precision=CUBLASLT_PRECISION)


def a_blockwise_kernel_gradient_is_on_par(interpret: bool = False):
    """`mosaic_tgmm.tgmm` (`k_major`, `step_scales`): each block's partial scaled before the group sum, an
    empty group's zero. Check 1 (`_gradient_cublaslt`): block-scaled FP8 on Hopper at cuBLASLt parity."""
    reference = blockwise_matrix.cublaslt_arm(_gradient_cublaslt)
    with generation.routes() as routes:
        assert_as_exact(jax.jit(_gradient("mosaic", interpret)), reference, _gradient_operands,
                        "blockwise kernel gradient", seeds=blockwise_matrix.SEEDS,
                        truth_fn=_gradient_truth)
    assert ("blockwise_fp8", "mosaic") in {(route.choice, route.kernel) for route in routes}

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
        native, portable = (jax.jit(with_gradients(projection(kernel))) for kernel in ("mosaic", "xla"))
        assert_as_exact(native, portable, draw, "blockwise recipe on Blackwell", seeds=blockwise_matrix.SEEDS,
                        truth_fn=with_gradients(blockwise_matrix.recipe_truth(blocks)))
    assert ("blockwise_fp8", "mosaic") in {(route.choice, route.kernel) for route in routes}, routes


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
    """`projections.chain`'s blockwise FP8: on Hopper the value only holds Check 1, as Mosaic and XLA can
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
    """`quantized` epilogues: (129/128)(127/128) = 1 - 2^-14 rounds to 1 in bf16, so subtracting 1
    encodes +0, not an FMA's negative residual; raw code bytes, before a down projection can hide it."""

    def activate(x):
        return x * (127 / 128) - 1

    x = jnp.full((256, 256), 129 / 128, dtype=jnp.bfloat16)
    fp4 = gpu == "sm100"
    finish = quantized.QuantizedRows(activate, recipe="nvfp4" if fp4 else "blockwise_fp8")
    sides = (Side(jnp.full(x.shape[:1], 2.0 ** -14, jnp.float32), ("rows",)),) if fp4 else ()
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
        rounded, codes, _ = gemm.gemm(x, jnp.eye(256, dtype=x.dtype), epilogue=Hook(finish, sides),
                                      out_dtypes=(x.dtype, jnp.uint8, jnp.uint8 if fp4 else jnp.float32),
                                      out_dtype=x.dtype, interpret_on_cpu=interpret)
    assert ("grouped_matmul", "mosaic") in {(route.choice, route.kernel) for route in routes}
    np.testing.assert_array_equal(rounded, x)
    np.testing.assert_array_equal(codes, np.uint8(0))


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


@pytest.mark.mesh(devices=2)
def test_a_dense_step_scaled_kernel_gradient_reads_no_group_sizes():
    """`grouped_quantized.MosaicStepScaledTgmm`: `mosaic_tgmm.tgmm`'s `dense` keeps its tables static and
    its walk the dense one its planner priced (row 15668: the launch dropped `dense` at its emission,
    its kernel walking a grouped table its planner never priced)."""
    from dew.nn import programs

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
    # Unnamed, every call weighs the template's walk, its tile derived (`gemm.BLOCKWISE_FP8` prefers none): a
    # forward the template's at its derived tile (rows 16214, 16247) unless an automatic axis splits its rows,
    # a kernel gradient and a finished epilogue the template's or XLA's arm for a stated refusal.
    from dew.nn.kernels.templates import base

    back = (fp8((128, 256)), fp8((128, 256)), np.asarray([2], np.int32), scales((2, 128)), scales((2, 128)))
    ahead = (fp8((256, 256)), fp8((1, 256, 256)), np.asarray([256], np.int32), scales((2, 256)),
             scales((1, 2, 2)))
    forward = functools.partial(gemm.blockwise_fp8_product, out_dtype=jnp.float32)
    calls = ((functools.partial(gemm.blockwise_fp8_kernel_gradient, out_dtype=jnp.float32), back, 1),
             (functools.partial(gemm.blockwise_fp8_finished, epilogue=Hook(jax.nn.silu),
                                out_dtypes=(jnp.bfloat16,)), ahead, 1), (forward, ahead, 1),
             (forward, ahead, 2))
    unnamed = []
    for call, operands, devices in calls:
        base._DERIVED.clear()
        mesh = jax.make_mesh((devices,), ("data",), (jax.sharding.AxisType.Auto,),
                             devices=jax.devices()[:devices])
        with generation.assumed("sm90"), jax.set_mesh(mesh), generation.routes() as routes:
            jax.eval_shape(call, *operands)
        unnamed.append(({(route.kernel, getattr(route.refusal, "code", None)) for route in routes
                         if route.choice == "blockwise_fp8"}, len(base._DERIVED) > 0))
    weighed = [derived and (kernels == {("mosaic", None)} or all(code is not None for _, code in kernels))
               for kernels, derived in unnamed[:2]]
    placed = [({("mosaic", None)}, True), ({("xla", "placement")}, False)]
    assert weighed == [True, True] and unnamed[2:] == placed, unnamed


@INTERPRETS
def test_a_blockwise_recipe_on_blackwell_runs_its_block_scaled_products_as_its_own(monkeypatch):
    """The blockwise FP8 recipe's projection of grouped rows (`projections.blockwise_fp8_projection`: its
    forward, input and kernel gradients) interpreted as a B200's: each product Blackwell's block-scaled one
    (`MosaicMxGmm`, `MosaicMxTgmm`; `projections.as_mx`: each 1 x 128 or 128 x 128 power-of-two scale its
    four 32-deep E8M0 blocks'), routed and pinned as the recipe's own (`gemm.BLOCKWISE_MX`), bitwise its XLA
    route's (the recipe pinned there: each block's scaled partial summed). Values signed powers of two over a
    few binades, so each block takes its own scale and every sum is exact; one group empty. Named on an H100,
    the recipe's chain its step-scaled walk's still."""
    from dew.nn.kernels import tuning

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

        with (generation.assumed("sm100"), generation.chosen(blockwise_fp8=kernel), tuning.seen() as seen,
              generation.routes() as routes):
            (_, out), grads = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))(x, w)
        taken = {(route.choice, route.kernel) for route in routes if route.choice in (
            generation.Choice.BLOCKWISE_FP8, generation.Choice.MXFP8)}
        return [np.asarray(each) for each in (out, *grads)], {type(each.op).__name__ for each in seen}, taken

    (native, launched, native_routes), (blockwise, pinned, xla_routes) = step("mosaic"), step("xla")
    assert {"MosaicMxGmm", "MosaicMxTgmm"} <= launched and not pinned & {"MosaicMxGmm", "MosaicMxTgmm"}
    assert native_routes == {(generation.Choice.BLOCKWISE_FP8, "mosaic")}, native_routes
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
