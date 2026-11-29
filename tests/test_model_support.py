"""The residuals a derivative saves past its arguments (`model_support.saved_past_arguments`), as JAX
lists them."""

import jax
import jax.numpy as jnp
from model_support import saved_past_arguments


def test_a_rounded_argument_saved_for_a_derivative_is_the_argument():
    """A product of an argument rounded to bfloat16's significand (`reduce_precision`) and another argument
    saves the rounding and the other argument for its derivative, both the arguments as JAX's listing
    traces them (`jax.ad_checkpoint.print_saved_residuals`: the rounding read through to its source), so
    nothing past them; a sine's derivative saves its cosine past them."""
    x, y = jnp.arange(1.0, 5.0), jnp.arange(2.0, 6.0)

    def rounded(x, y):
        return jnp.sum(jax.lax.reduce_precision(x, exponent_bits=8, mantissa_bits=7) * y)

    assert saved_past_arguments(rounded, x, y) == []
    (cosine,) = saved_past_arguments(lambda x, y: jnp.sum(jnp.sin(x)) + jnp.sum(y), x, y)
    assert cosine.shape == x.shape


def test_a_value_saved_beside_its_rounding_is_two_values_saved():
    """A sine read both as it is and rounded to bfloat16's significand, each scaling an argument of its own,
    saves both for the derivative, each counted once: one value past what the same sine read twice saves
    (train 1527's review: both were counted as the sine they share)."""
    x, a, b = jnp.arange(1.0, 5.0), jnp.arange(2.0, 6.0), jnp.arange(3.0, 7.0)

    def rounded(x, a, b):
        s = jnp.sin(x)
        return jnp.sum(s * a + jax.lax.reduce_precision(s, exponent_bits=8, mantissa_bits=7) * b)

    def twice(x, a, b):
        s = jnp.sin(x)
        return jnp.sum(s * a + s * b)

    assert len(saved_past_arguments(rounded, x, a, b)) == len(saved_past_arguments(twice, x, a, b)) + 1
