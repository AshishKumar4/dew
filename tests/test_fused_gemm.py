"""Regions fused through `fused_gemm.fused` (the fusion pass's entry): a region's product declared as the dot
it stands for (`fused_gemm.product`), its consumers reading it as that dot rounds it, and
`fused_gemm.analysis`' report of what fusing a region decides, raises and costs, from its shapes alone."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact

from dew.nn import programs
from dew.nn.kernels import fused_gemm, generation


def _chained(function, wide):
    """`function` applied eight times over `wide`, in float32."""
    for _ in range(8):
        wide = function(wide)
    return wide


def test_a_regions_price_reads_its_declared_precision_and_every_bank_of_its_matrix():
    """`fused_gemm.priced` reads what the region's product declares (a compile-only H100): a float32 product
    with a bias declared at a three-pass algorithm (`BF16_BF16_F32_X3`) costs three passes of its one-pass
    preset's (`algebra.cost.product_work`), where the ambient default priced both alike; and a grouped
    product of few rows over four banks of its matrix reads every bank, at least their bytes at the device
    memory rate, where one bank was priced. Shapes only."""
    x32 = jax.ShapeDtypeStruct((8192, 4096), jnp.float32)
    w32 = jax.ShapeDtypeStruct((4096, 4096), jnp.float32)
    bias = jax.ShapeDtypeStruct((4096,), jnp.float32)
    sizes = jax.ShapeDtypeStruct((4,), jnp.int32)
    x = jax.ShapeDtypeStruct((64, 4096), jnp.bfloat16)
    banks = jax.ShapeDtypeStruct((4, 4096, 4096), jnp.bfloat16)

    def biased(precision):
        return lambda x, w, bias: fused_gemm.product(x, w, precision=precision, out_dtype=jnp.float32) + bias

    def grouped(x, w, sizes, bias):
        return fused_gemm.product(x, w, sizes, out_dtype=jnp.float32) + bias

    with generation.assumed("sm90"):
        thrice = fused_gemm.analysis(biased(jax.lax.DotAlgorithmPreset.BF16_BF16_F32_X3), x32, w32, bias)
        once = fused_gemm.analysis(biased(jax.lax.DotAlgorithmPreset.BF16_BF16_F32), x32, w32, bias)
        found = fused_gemm.analysis(grouped, x, banks, sizes, bias)
        rate = generation.gpu_target().memory_rate
    assert thrice.fused_seconds > 2 * once.fused_seconds, (thrice, once)
    assert found.fused_seconds >= 4 * 4096 * 4096 * 2 / rate, found


def _products(jaxpr) -> int:
    """How many products `jaxpr` and the programs within it compute (`programs.equations`): dots and kernel
    launches."""
    products = {"dot_general", "ragged_dot_general", "pallas_call"}
    return sum(eqn.primitive.name in products for eqn in programs.equations(jaxpr))


@pytest.mark.check1_shards(seeds=32, per_task=8)
def test_fused_product_fuses_its_epilogue_with_gather_and_scatter():
    """`fused_gemm.product(..., gather=..., scatter=...)` over a token-order RMSNorm producer (top-k routes,
    `M_routed != M_tok`) runs the producer in XLA in its tokens' order, so its derivative sums each token's
    routes first, and fuses a post-scatter bias+residual consumer into the epilogue, holding check 1
    forward and VJP against float64 truth (rows 5391, 12306). Its 32 seeds, the count `seeds_for` sized
    for it (witness/seeds-probe-1), are declared and drawn in map tasks of 8: sized at each run they took
    135 s, past the group target (row 12633)."""
    # 512 routed rows: the bias's gradient, a sum over them of bf16 cotangents, rounds in fp32 on most draws,
    # so its error from float64 resolves (at 64 rows it was exact on most, its ratio inconclusive).
    tokens_n, rows, depth, width, groups = 256, 512, 64, 64, 4
    rng = np.random.default_rng(53910)
    sizes = jnp.asarray([128, 0, 192, 192], jnp.int32)
    gather = jnp.asarray(rng.integers(0, tokens_n, size=(rows,)), jnp.int32)
    scatter = jnp.asarray(rng.permutation(rows), jnp.int32)

    with pytest.raises(ValueError):
        fused_gemm.product(jnp.zeros((tokens_n, depth), jnp.bfloat16),
                           jnp.zeros((depth, width), jnp.bfloat16), gather=gather)

    def draw(seed):
        r = np.random.default_rng(53911 + seed)
        return (jnp.asarray(r.normal(size=(tokens_n, depth)) / 4, jnp.bfloat16),
                jnp.asarray(r.normal(size=(depth,)) / 4 + 1.0, jnp.float32),
                jnp.asarray(r.normal(size=(groups, depth, width)) / 8, jnp.bfloat16),
                jnp.asarray(r.normal(size=(width,)) / 8, jnp.float32),
                jnp.asarray(r.normal(size=(rows, width)) / 8, jnp.bfloat16),
                jnp.asarray(r.normal(size=(rows, width)) / 8, jnp.bfloat16))

    def normed(x, scale, *, wide_dtype=jnp.float32):
        w = x.astype(wide_dtype)
        inv = jax.lax.rsqrt(jnp.mean(w * w, axis=-1, keepdims=True) + 1e-5)
        out_d = x.dtype if wide_dtype == jnp.float32 else wide_dtype
        return (w * inv * scale.astype(wide_dtype)).astype(out_d)

    def region(x, scale, weight, bias, residual):
        y = fused_gemm.product(normed(x, scale), weight, sizes, out_dtype=jnp.float32,
                               gather=gather, scatter=scatter, interpret_on_cpu=True)
        return (y + bias + residual.astype(jnp.float32)).astype(jnp.bfloat16)

    def ref_fwd(x, scale, weight, bias, residual, *, dtype=jnp.float32):
        out_d = jnp.bfloat16 if dtype == jnp.float32 else dtype
        y = jax.lax.ragged_dot(normed(x, scale, wide_dtype=dtype)[gather], weight, sizes,
                               preferred_element_type=dtype)
        y = jnp.empty_like(y).at[scatter].set(y)
        return (y + bias.astype(dtype) + residual.astype(dtype)).astype(out_d)

    def truth(x, scale, weight, bias, residual, dy):
        out, pull = jax.vjp(lambda *a: ref_fwd(*a, dtype=jnp.float64),
                            *(a.astype(jnp.float64) for a in (x, scale, weight, bias, residual)))
        return out, pull(dy.astype(jnp.float64))

    def plain_vjp(x, scale, weight, bias, residual, dy):
        out, pull = jax.vjp(ref_fwd, x, scale, weight, bias, residual)
        return out, pull(dy)

    def dew_vjp(x, scale, weight, bias, residual, dy):
        with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic", gemm_prologue="xla",
                                                           gemm_epilogue="fused"):
            out, pull = jax.vjp(lambda *a: fused_gemm.fused(region, *a), x, scale, weight, bias, residual)
            return out, pull(dy)

    dew_fn, ref_fn = jax.jit(dew_vjp), jax.jit(plain_vjp)
    label = "fused_gemm gather+scatter+prologue+epilogue"
    assert_as_exact(dew_fn, ref_fn, draw, label, truth_fn=truth, seeds=32)


