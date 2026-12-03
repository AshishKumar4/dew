"""Query-only pulls of an attention with frozen inputs; a key prologue's parameters are operands too."""

import jax
import jax.numpy as jnp

from dew.nn.kernels.templates import attention as template
from dew.nn.kernels.templates.hooks import Hook, Side


def _draw(seed):
    keys = jax.random.split(jax.random.key(seed), 5)
    shapes = [(2, 13, 4, 64), (2, 37, 2, 64), (2, 37, 2, 64), (2,), (2, 13, 4, 64)]
    return tuple(jax.random.normal(key, shape, jnp.float32).astype(jnp.bfloat16)
                 for key, shape in zip(keys, shapes, strict=True))


def _prologue(tile, places, scale):
    del places
    return tile * scale


def _hooks(scale):
    return template.Hooks(key=Hook(_prologue, (Side(scale, template.Kind.HEAD),)))


