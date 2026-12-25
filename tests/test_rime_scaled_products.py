"""The scaled grouped products on Rime's GEMMs: a blockwise FP8 product and its kernel gradient on Rime's
step-scaled launches, MXFP8 and NVFP4 products and an MX kernel gradient on its block-scaled ones, each
run on the CPU as its composite means it (the decomposition XLA inlines off a GPU) against XLA's own route,
of operands whose every product and sum is exact."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import formats, gemm, generation
from dew.nn.kernels.templates.hooks import Hook


def _exact(seed: int, shape: tuple[int, ...], *, exponents=(0, 1, 2)) -> np.ndarray:
    """Signed powers of two over `exponents`, drawn from `seed`: every product of two and every sum of a
    few hundred exact in fp32."""
    rng = np.random.default_rng(seed)
    return (rng.choice([-1.0, 1.0], shape) * np.exp2(rng.choice(exponents, shape))).astype(np.float32)


def _on_rime_and_xla(call, operands: tuple, target: str, choice: generation.Choice):
    """`call` of `operands` jitted on `target` where its selector names Rime's GEMMs (the launch's
    composite, its decomposition run here) and where `choice` is pinned to XLA's route: both values and
    the kernels the first call's `choice` routes named."""
    with generation.assumed(target), generation.routes() as routes:
        on_rime = jax.jit(call)(*operands)
    with generation.assumed(target), generation.chosen(**{choice.value: "xla"}):
        on_xla = jax.jit(call)(*operands)
    kernels = {route.kernel for route in routes if route.choice is choice}
    return np.asarray(on_rime), np.asarray(on_xla), kernels


@pytest.mark.parametrize("target", ["sm90", "sm100"])
@pytest.mark.parametrize("per", [1, 128])
def test_a_blockwise_product_and_its_kernel_gradient_run_rimes_step_scaled_launches(target, per):
    """A blockwise FP8 product (its column scales a column's, or a 128-column weight block's, which Rime
    reads a column each) and its kernel gradient, on Hopper and Blackwell: Rime's step-scaled grouped GEMMs,
    each 128-deep step's partial scaled by its rows' and columns' scales before it is added, the very sums of
    XLA's scaled blocks."""
    groups, rows, depth, width = 2, 256, 256, 256

    def codes(seed, shape):
        return jnp.asarray(_exact(seed, shape), jnp.float8_e4m3fn)

    def scales(seed, shape):
        return jnp.asarray(0.75 * np.abs(_exact(seed, shape)), jnp.float32)

    product = (codes(0, (rows, depth)), codes(1, (groups, width, depth)), jnp.asarray([96, 160], jnp.int32),
               scales(2, (depth // 128, rows)), scales(3, (groups, depth // 128, width // per)))
    on_rime, on_xla, kernels = _on_rime_and_xla(
        functools.partial(gemm.blockwise_fp8_product, out_dtype=jnp.bfloat16), product, target,
        generation.Choice.BLOCKWISE_FP8)
    assert kernels == {"rime"}, kernels
    np.testing.assert_array_equal(on_rime, on_xla)

    gradient = (codes(4, (depth, rows)), codes(5, (width, rows)), jnp.asarray([1, 1], jnp.int32),
                scales(6, (rows // 128, depth)), scales(7, (rows // 128, width)))
    on_rime, on_xla, kernels = _on_rime_and_xla(
        functools.partial(gemm.blockwise_fp8_kernel_gradient, out_dtype=jnp.float32), gradient, target,
        generation.Choice.BLOCKWISE_FP8)
    assert kernels == {"rime"}, kernels
    np.testing.assert_array_equal(on_rime, on_xla)


@pytest.mark.parametrize("tiled", [False, True])
def test_an_mx_product_of_gathered_rows_and_its_kernel_gradient_run_rimes_block_scaled_launches(tiled):
    """MXFP8 operands on a B200, their scales in rows or in their block-scale tiles: a product of rows a
    table gathers (codes and scales read by the same table) and its kernel gradient over transposed operands
    run Rime's block-scaled grouped GEMMs, the decoded operands' own products."""
    groups, rows, depth, width = 2, 256, 256, 256
    table = jnp.asarray(np.random.default_rng(8).permutation(rows), jnp.int32)
    lhs = formats.MxFp8.quantized(jnp.asarray(_exact(9, (rows, depth))), tiled=tiled)
    matrices = formats.MxFp8.quantized(jnp.asarray(_exact(10, (groups, width, depth))), tiled=tiled)
    blocks = jnp.asarray([1, 1], jnp.int32)

    def product(lhs, matrices, table):
        return gemm.mxfp8_product(lhs, matrices, blocks, out_dtype=jnp.float32, gather=table)

    on_rime, on_xla, kernels = _on_rime_and_xla(product, (lhs, matrices, table), "sm100",
                                                generation.Choice.MXFP8)
    assert kernels == {"rime"}, kernels
    np.testing.assert_array_equal(on_rime, on_xla)

    tokens = formats.MxFp8.quantized(jnp.asarray(_exact(11, (rows, depth))), transpose=True, tiled=tiled)
    cotangent = formats.MxFp8.quantized(jnp.asarray(_exact(12, (rows, width))), transpose=True, tiled=tiled)

    def kernel_gradient(tokens, cotangent):
        return gemm.block_scaled_gradient(tokens, cotangent, blocks, gemm.MXFP8, decoded=jnp.float32)

    on_rime, on_xla, kernels = _on_rime_and_xla(kernel_gradient, (tokens, cotangent), "sm100",
                                                generation.Choice.MXFP8)
    assert kernels == {"rime"}, kernels
    np.testing.assert_array_equal(on_rime, on_xla)


def test_an_mx_kernel_gradients_epilogue_takes_its_launchs_sums_and_its_route_says_why():
    """An MX kernel gradient through an epilogue on a B200 (row 20287): Rime's kernel gradient takes no
    program, so XLA's epilogue takes its launch's fp32 sums (`rime_sums`), its route naming the preferred
    launch and why it did not run (`program`); the decoded operands' own product, doubled."""
    rows, depth, width = 256, 256, 256
    blocks = jnp.asarray([1, 1], jnp.int32)
    tokens = formats.MxFp8.quantized(jnp.asarray(_exact(11, (rows, depth))), transpose=True)
    cotangent = formats.MxFp8.quantized(jnp.asarray(_exact(12, (rows, width))), transpose=True)

    def kernel_gradient(tokens, cotangent):
        return gemm.block_scaled_gradient(tokens, cotangent, blocks, gemm.MXFP8, decoded=jnp.float32,
                                          epilogue=Hook(lambda summed: 2 * summed))

    with generation.assumed("sm100"), generation.routes() as routes:
        on_rime = jax.jit(kernel_gradient)(tokens, cotangent)
    with generation.assumed("sm100"), generation.chosen(mxfp8="xla"):
        on_xla = jax.jit(kernel_gradient)(tokens, cotangent)
    (route,) = (route for route in routes if route.choice is generation.Choice.MXFP8)
    assert (route.kernel, route.preferred, route.refusal.code) == ("rime_sums", "rime", "program"), route
    np.testing.assert_array_equal(np.asarray(on_rime), np.asarray(on_xla))


def test_an_nvfp4_block_product_runs_rimes_block_scaled_launch_its_tensor_scales_its_own():
    """NVFP4 operands on a B200, each with its own tensor scale: Rime's block-scaled grouped GEMM, both
    tensor scales applied to its fp32 sums before the one rounding, its decoded operands' product. Values of
    one magnitude, each block's codes and scale alike, so both routes' sums are exact."""
    groups, rows, depth, width = 2, 256, 256, 256
    values = functools.partial(_exact, exponents=(0,))
    lhs = formats.NvFp4Block.quantized(jnp.asarray(values(13, (rows, depth))), jnp.float32(2.0), tiled=True)
    matrices = formats.NvFp4Block.quantized(jnp.asarray(values(14, (groups, width, depth))), jnp.float32(0.5),
                                            tiled=True)

    def product(lhs, matrices):
        return gemm.nvfp4_block_product(lhs, matrices, jnp.asarray([1, 1], jnp.int32), out_dtype=jnp.float32)

    on_rime, on_xla, kernels = _on_rime_and_xla(product, (lhs, matrices), "sm100",
                                                generation.Choice.NVFP4_BLOCK)
    assert kernels == {"rime"}, kernels
    np.testing.assert_array_equal(on_rime, on_xla)
