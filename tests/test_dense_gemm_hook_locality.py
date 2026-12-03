"""A dense tiled hook sees the logical product, including when its feature axis spans many tiles."""

import jax.numpy as jnp

from dew.nn.kernels import gemm
from dew.nn.kernels.templates.hooks import Hook


def _centred(x, w):
    return gemm.gemm(x, w, None, out_dtype=jnp.float32, interpret_on_cpu=True,
                     epilogue=Hook(lambda acc: acc - acc.max(axis=1, keepdims=True)))


