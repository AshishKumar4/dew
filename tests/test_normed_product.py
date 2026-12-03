"""The pre-norm's RMS norm and its projection as one product (`normed_product`): its forms on par with the
norm and the projection as the layers run them, forward and backward, each family's rounding order."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact, with_gradients

from dew.nn import norms
from dew.nn.kernels import gemm
from dew.nn.kernels.normed_product import normed_product

SEEDS = 8

FORMS = {
    "Llama's (normalized rows cast, then the weight)": {"scale_offset": False, "scale_after_cast": True},
    "Gemma's (one plus the weight, one cast)": {"scale_offset": True, "scale_after_cast": False},
}
"""`norms.rms_normalized`'s rounding orders a pre-norm takes: Llama's `LlamaRMSNorm` rounds the normalized
rows to their dtype and multiplies its weight after; Gemma's `GemmaRMSNorm` scales by `1 + w` in fp32 and
casts once."""


def draw(seed: int):
    """bf16 rows of 96 tokens 256 deep, their norm's fp32 weight near one, a 256 x 160 bf16 matrix, and the
    output's cotangent."""
    rng = np.random.default_rng([2026, 12, 3, seed])
    return (jnp.asarray(rng.standard_normal((96, 256)), jnp.bfloat16),
            jnp.asarray(1 + rng.standard_normal(256) / 8, jnp.float32),
            jnp.asarray(rng.standard_normal((256, 160)) / 16, jnp.bfloat16),
            jnp.asarray(rng.standard_normal((96, 160)), jnp.bfloat16))


def layers(form: dict, dtype=jnp.bfloat16, wide=None):
    """The norm and the projection as the layers run them (`norms.rms_normalized` in XLA, then `gemm.gemm`),
    in `dtype`, the projection's output in `wide` where given (the float64 truth's)."""
    def run(x, scale, matrix):
        x, scale, matrix = x.astype(dtype), scale.astype(wide or jnp.float32), matrix.astype(dtype)
        normed = norms.rms_normalized(x, scale, 1e-6, dtype, form["scale_offset"], form["scale_after_cast"],
                                      fp32_statistics=True, implementation='xla')
        return gemm.gemm(normed, matrix, None, out_dtype=wide or jnp.bfloat16)

    return run


@pytest.mark.parametrize("form", FORMS.values(), ids=FORMS)
def test_a_normed_product_is_on_par_with_the_norm_and_the_projection(form):
    """`normed_product` (the norm's weight in the product's bf16 prologue, its rows' inverse root in its
    fp32 epilogue; on a CPU the product's portable arithmetic, its prologue's bf16 multiply and its fp32
    epilogue rounding as the template's do) and its gradients of the rows, the weight and the matrix: check 1
    against the norm and the projection as the layers run them, float64's the truth, in each family's
    rounding order (`FORMS`): the rounding points the fold moves hold on par."""
    def fused(x, scale, matrix):
        return normed_product(x, scale, matrix, epsilon=1e-6, out_dtype=jnp.bfloat16, **form)

    truth = layers(form, jnp.float64, jnp.float64)
    assert_as_exact(jax.jit(with_gradients(fused)), jax.jit(with_gradients(layers(form))), draw,
                    f"the normed product, {form}", seeds=SEEDS, truth_fn=with_gradients(truth))
