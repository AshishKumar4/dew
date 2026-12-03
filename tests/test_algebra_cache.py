"""Structural rewrite fingerprints, cache admission, and retained program lifetime."""


import jax
import jax.numpy as jnp


def _bf16_rms(x, w):
    """Plain RMSNorm in fp32 statistics for structural body-cache tests."""
    mean_sq = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
    return (x.astype(jnp.float32) * jax.lax.rsqrt(mean_sq + 1e-6)).astype(x.dtype) * w


