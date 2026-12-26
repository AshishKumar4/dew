"""The programs the compile-ahead GPU cell builds where no GPU is visible and runs on the GPU, and the
arguments it runs them on, declared once for the build, the run and the jitted reference
(tests/test_gpu_compile_ahead.py)."""

import jax
import jax.numpy as jnp

from dew.kernels import use
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import recurrence_selective
from dew.nn.mixers.mamba import selective_scan


def attention(q, k, v):
    return scaled_dot_product_attention(q, k, v, implementation="rime", causal=True)


def scanned(x, dt, rates, B, C, skip):
    """Rime's selective walk with positive steps and negative rates, as in Mamba."""
    with use(selective_scan="rime"):
        return recurrence_selective.selective_scan(x, jax.nn.softplus(dt), -jnp.exp(rates), B, C, skip, None,
                                                   None, portable=selective_scan)[0]


def programs() -> dict:
    """The same product, selective walk and grouped-query attention on each CUDA target."""
    square = jax.ShapeDtypeStruct((128, 128), jnp.float32)
    rows, states = (jax.ShapeDtypeStruct((1, 64, width), jnp.bfloat16) for width in (256, 16))
    rates, skip = jax.ShapeDtypeStruct((256, 16), jnp.float32), jax.ShapeDtypeStruct((256,), jnp.float32)
    query = jax.ShapeDtypeStruct((1, 256, 8, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 256, 2, 128), jnp.bfloat16)
    return {"dot": (lambda x, y: x @ y, [square, square]),
            "scan": (scanned, [rows, rows, rates, states, states, skip]),
            "attention": (attention, [query, key, key])}


def arguments() -> dict:
    """Each program's arguments, drawn for its shapes (`programs`)."""
    drawn = {}
    for index, (name, (_, shapes)) in enumerate(programs().items()):
        keys = jax.random.split(jax.random.key(index), len(shapes))
        drawn[name] = [jax.random.normal(key, shape.shape, shape.dtype)
                       for key, shape in zip(keys, shapes, strict=True)]
    return drawn
