"""A step's score products (`attention_products`, kernel-templates.md §A rows 16a and 25): summed, and
selected by bands of distance, each on par with a reference written over its own products' logits (check 1),
its output and every product's gradients, in the fast and the accurate form, on the template's route and on
the Mosaic mainloop interpreted as an H100's and an A100's."""

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels.templates import attention as template, attention_products

pytestmark = pytest.mark.kernel

SEEDS = 8
TOKENS, HEADS, KV_HEADS, WIDTH = 160, 2, 1, 64
WINDOW = 37
"""A near band no tile's edge: 64- and 32-key tiles each hold keys of both products along it."""
SCALE = WIDTH ** -0.5
FORMS = {"fast": (False, False), "accurate": (True, True)}
"""Each form's `(natural, accurate)`."""


def _draw(products: int, dtype=jnp.bfloat16, *, queries: int = TOKENS, keys: int = TOKENS, batch: int = 1):
    """A draw of `products` queries and keys, a value and the output's cotangent over `batch` rows, unit
    Gaussians by seed."""
    count = keys

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 2 * products + 2)
        laid = [jax.random.normal(stream, (batch, queries, HEADS, WIDTH), jnp.float32).astype(dtype)
                for stream in streams[:products]]
        keys = [jax.random.normal(stream, (batch, count, KV_HEADS, WIDTH), jnp.float32).astype(dtype)
                for stream in streams[products:2 * products]]
        value = jax.random.normal(streams[-2], (batch, count, KV_HEADS, WIDTH), jnp.float32).astype(dtype)
        dout = jax.random.normal(streams[-1], (batch, queries, HEADS, WIDTH), jnp.float32).astype(dtype)
        return (*laid, *keys, value, dout)

    return draw


def _routed(combine, spans: template.KeySpans, form: str, products: int):
    """`attention_products.attend` on the template's route in `form` over `(*queries, *keys, value)`."""
    natural, accurate = FORMS[form]

    def attended(*arguments):
        queries, keys, value = arguments[:products], arguments[products:2 * products], arguments[-1]
        return attention_products.attend(queries, keys, value, spans, combine, scale=SCALE, natural=natural,
                                         accurate=accurate)

    return attended


