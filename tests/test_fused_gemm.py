"""`fused_gemm.fused`: `fused_gemm.product` declared as the dot it stands for, consumers reading it as
that dot rounds it; `fused_gemm.analysis`' decisions, raises and costs from a region's shapes alone."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax.experimental import io_callback
from reference_error import assert_as_exact

from dew.nn import norms
from dew.nn.kernels import fused_gemm, gemm, generation


def test_a_regions_price_reads_its_declared_precision_and_every_bank_of_its_matrix():
    """`fused_gemm.priced`, passes priced by `algebra.cost.product_work`: the ambient default priced both
    presets alike, and a grouped product was priced at one bank."""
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


@INTERPRETS
def test_a_widened_read_keeps_the_matrix_low_bits_and_finishes_the_consumer_once():
    from dew import algebra

    def project(x, w, prior):
        return x.astype(jnp.float32) @ w + prior

    def reduced(x, w):
        product = fused_gemm.product(x.astype(jnp.float32), w, out_dtype=jnp.float32, interpret_on_cpu=True)
        return product.sum(axis=-1)

    rng = np.random.default_rng(19233)
    x = jnp.asarray(rng.integers(-4, 5, (128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2048, 2049, (128, 128)), jnp.float32) / 1024
    prior = jnp.ones((128, 128), jnp.float32)
    with (generation.assumed("sm90", interpreted=True), jax.default_matmul_precision("default"),
          generation.chosen(gemm_prologue="fused", gemm_epilogue="fused")):
        result = jax.jit(algebra.rewritten(project, kernels=True))(x, w, prior)
        sums = jax.jit(functools.partial(fused_gemm.fused, reduced))(x, w)
    np.testing.assert_array_equal(result, project(x, w, prior))
    np.testing.assert_array_equal(sums, (result - prior).sum(axis=-1))


@INTERPRETS
@pytest.mark.parametrize("precision", ["default", "highest"])
def test_mixed_widening_preserves_both_operand_significands(precision):
    from op_certificates import tf32_operand

    from dew import algebra

    def project(x, w):
        return jnp.matmul(x.astype(jnp.float32), w, precision=precision)

    # A diagonal keeps both low parts observable without any reduction error.
    x = jnp.eye(128, dtype=jnp.float16) * jnp.float16(1 + 3 / 1024)
    raw = np.random.default_rng(19248).integers(-8192, 8193, (128, 128)).astype(np.float32) / 4096
    # Each factor has a nonzero last part. Their product straddles a rounding boundary.
    raw[0, :2] = (1 + 16555 / 2**23) * np.array([1, -1], np.float32)
    with generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"):
        result = jax.jit(algebra.rewritten(project, kernels=True))(x, jnp.asarray(raw))
    matrix = tf32_operand(raw) if precision == "default" else raw
    np.testing.assert_array_equal(result, np.asarray(matrix, np.float32) * np.float32(x[0, 0]))


@INTERPRETS
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_a_paired_widening_finishes_both_accumulators_before_the_consumer(dtype):
    from dew.nn.kernels.templates.hooks import Hook, Side

    def project(x, w, v, bias):
        hook = Hook(lambda a, b, c: a - 2 * b + c, (Side(bias, ("columns",)),))
        return gemm.gemm(x, w, paired=v, compute=jnp.float32, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.HIGHEST, epilogue=hook, interpret_on_cpu=True,
                         stages=(generation.Choice.GEMM_PROLOGUE,))

    rng = np.random.default_rng(19260)
    x = jnp.eye(128, dtype=dtype)
    w, v = (jnp.asarray(rng.integers(-2048, 2049, x.shape), jnp.float32) / 1024 for _ in range(2))
    bias = jnp.arange(128, dtype=jnp.float32) / 128
    with generation.assumed("sm90", interpreted=True), generation.chosen(gemm_prologue="fused"):
        result = jax.jit(project)(x, w, v, bias)
    np.testing.assert_array_equal(result, w - 2 * v + bias)


@pytest.mark.parametrize("form", ["fused region", "summed in", "read at its routes", "8-bit compute"])
def test_a_gathered_products_8bit_tokens_take_their_gradient_summed_over_their_routes(form):
    """Rows 17136: a gathered grouped product of fp8 tokens, each token read at two routes, differentiates its
    tokens: each route's cotangent through its matrix, summed into its token wide and rounded once, as the
    program's own transpose of its gather and casts rounds it. Its tokens widened to fp32 (a fused region's
    `x.astype(fp32)` at the highest precision, `fused_gemm.Widened`, or `gemm`'s fp32 compute) multiply and
    pull back at the compute dtype, their routes summed into each token by a scatter's adds or read at each
    token's routes (`gathered`, the inverse table a mixture states); under an 8-bit compute of another
    format (e5m2 for e4m3 tokens, an e4m3 output) at their own. JAX's lattice promotes no 8-bit float, so
    the pullback's dtypes are the products' (`at_least_fp32`, `dtype_lossless_in`), never the lattice's."""
    tokens_n, top_k, depth, width = 64, 2, 64, 64
    gather = jnp.asarray(np.random.default_rng(17136).permutation(np.repeat(np.arange(tokens_n), top_k)),
                         jnp.int32)
    table = jnp.argsort(gather, stable=True).reshape(tokens_n, top_k).astype(jnp.int32)
    sizes, rows = jnp.asarray([64, 64], jnp.int32), tokens_n * top_k
    narrow = form == "8-bit compute"
    compute, out_dtype = (jnp.float8_e5m2, jnp.float8_e4m3fn) if narrow else (jnp.float32, jnp.float32)
    highest = None if narrow else jax.lax.Precision.HIGHEST

    def draw(seed):
        rng = np.random.default_rng(17136 + seed)
        return (jnp.asarray(rng.standard_normal((tokens_n, depth)), jnp.float8_e4m3fn),
                jnp.asarray(rng.standard_normal((2, depth, width)) / 8, compute if narrow else jnp.float32),
                jnp.asarray(rng.standard_normal((rows, width)), out_dtype))

    def ours(x, w):
        if form == "fused region":
            return fused_gemm.fused(lambda x, w: fused_gemm.product(
                x.astype(jnp.float32), w, sizes, out_dtype=jnp.float32, precision=highest, gather=gather,
                interpret_on_cpu=True), x, w)
        return gemm.gemm(x, w, sizes, gather=gather, gathered=table if form == "read at its routes" else None,
                         compute=compute, precision=highest, out_dtype=out_dtype, interpret_on_cpu=True)

    def program(x, w, dtype, read=True):
        # Each expert's rows of the tokens as the forward casts them (`read`), multiplied in `dtype`.
        taken = (x.astype(compute) if read else x).astype(dtype)[gather]
        products = (jnp.matmul(taken[:64], w[0].astype(dtype), precision=jax.lax.Precision.HIGHEST),
                    jnp.matmul(taken[64:], w[1].astype(dtype), precision=jax.lax.Precision.HIGHEST))
        return jnp.concatenate(products)

    def arm(product):
        def run(x, w, dy):
            out, pull = jax.vjp(product, x, w)
            return out, *pull(dy)
        return jax.jit(run)

    def dew(x, w, dy):
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
            return arm(ours)(x, w, dy)

    def truth(x, w, dy):
        # The tokens' values as the forward casts them, each cast's derivative the identity (as JAX's): no
        # rounding of the truth's cotangents, which a cast within it would round at its dtype.
        wide = x.astype(jnp.float64)
        cast = x.astype(compute).astype(jnp.float64) - wide
        out, pull = jax.vjp(lambda x, w: program(x + cast, w, jnp.float64, read=False), wide,
                            w.astype(jnp.float64))
        return out, *pull(dy.astype(jnp.float64))

    reference = arm(lambda x, w: program(x, w, jnp.float32).astype(out_dtype))
    assert_as_exact(dew, reference, draw, f"gemm a gathered product's 8-bit tokens' gradient, {form}",
                    truth_fn=truth, seeds=8)


def test_a_widening_that_states_its_own_derivative_keeps_it_before_a_regions_product():
    """A producer whose primal only widens its rows but whose call states its own derivative (a custom JVP
    scaling its tangent) is the producer's to keep: the region's product differentiates through it as the
    program does, never reading its base as a plain widening (`fused_gemm.Widened`, row 17085)."""
    rng = np.random.default_rng(17086)
    x = jnp.asarray(rng.standard_normal((256, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((128, 256)) / 16, jnp.float32)

    @jax.custom_jvp
    def cast(x):
        return x.astype(jnp.float32)

    @cast.defjvp
    def _cast_jvp(primals, tangents):
        return cast(primals[0]), 2 * tangents[0].astype(jnp.float32)

    def region(x, w):
        return fused_gemm.product(cast(x), w, out_dtype=jnp.float32, precision=jax.lax.Precision.HIGHEST)

    def summed(program):
        return jax.jit(jax.grad(lambda x, w: jnp.sum(program(x, w)), argnums=(0, 1)))

    with generation.assumed("sm103"), generation.chosen(grouped_matmul="xla"):
        fused = summed(functools.partial(fused_gemm.fused, region))(x, w)
    for got, want in zip(fused, summed(region)(x, w), strict=True):
        np.testing.assert_array_equal(np.asarray(got, np.float32), np.asarray(want, np.float32))


def test_a_captured_scalars_effect_is_never_computed_before_the_launch():
    """`fused_gemm._lifts` takes no equation carrying an effect among the scalars it computes before the
    launch (an ordered callback of a captured scale): computed there, it would run again where the region
    runs apart (an XLA epilogue, a tile's refusal), twice in all."""
    def consumer(scale, acc):
        io_callback(lambda value: None, None, scale, ordered=True)
        return acc * scale

    program = jax.make_jaxpr(consumer)(jnp.float32(1.5), jax.ShapeDtypeStruct((128, 256), jnp.float32)).jaxpr
    assert fused_gemm._lifts(program, frozenset(program.invars[:1]), 256) is None


def test_a_fused_norms_launch_is_its_products_prologue():
    """An RMS norm's fused launch (`norms.rms_normalized`'s Pallas kernel) before a product: its meaning
    split as a written norm's (`norm_swiglu.norm_stage`), the rows' statistic in XLA and their scaling the
    launch's prologue, its value and its gradients holding check 1 against the norm launched apart."""
    def region(x, scale, w):
        normed = norms.rms_normalized(x, scale, 1e-6, jnp.bfloat16, scale_offset=False,
                                      scale_after_cast=False, fp32_statistics=True, implementation="pallas")
        return fused_gemm.product(normed, w, out_dtype=jnp.float32).astype(jnp.bfloat16)

    def draw(seed):
        rng = np.random.default_rng(1232 + seed)
        return (jnp.asarray(rng.standard_normal((128, 128)), jnp.bfloat16),
                jnp.asarray(1 + rng.standard_normal(128) / 8, jnp.float32),
                jnp.asarray(rng.standard_normal((128, 96)) / 8, jnp.bfloat16),
                jnp.asarray(rng.standard_normal((128, 96)), jnp.bfloat16))

    def arm(stage):
        def run(x, scale, w, dy):
            # The norm's launch interpreted, as a CPU runs it for the H100 it is lowered for.
            with (generation.assumed("sm90", interpreted=True),
                  generation.chosen(gemm_prologue=stage, grouped_matmul="xla")):
                out, pull = jax.vjp(lambda *a: fused_gemm.fused(region, *a), x, scale, w)
            return out, *pull(dy)
        return jax.jit(run)

    def truth(x, scale, w, dy):
        def plain(x, scale, w):
            return (x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + 1e-6) * scale) @ w
        out, pull = jax.vjp(plain, *(a.astype(jnp.float64) for a in (x, scale, w)))
        return out, *pull(dy.astype(jnp.float64))

    x, scale, w, _ = draw(0)
    with generation.assumed("sm90"), generation.routes() as routes:
        jax.eval_shape(region, x, scale, w)
    assert (generation.Choice.RMS_NORM, "pallas") in {(r.choice, r.kernel) for r in routes}, routes
    with generation.assumed("sm90"):
        found = fused_gemm.analysis(region, x, scale, w)
    assert (found.prologue.kernel, found.refused) == ("fused", None), found
    assert_as_exact(arm("fused"), arm("xla"), draw, "fused_gemm a fused norm's launch as its prologue",
                    truth_fn=truth, seeds=8)
