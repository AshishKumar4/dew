"""The reference attention as a kernel's portable rule states its walk (`reference_attention`'s
`query_scale`, `logit_floor` and `skipped`; Splash's `_splash_portable`, row 12848)."""

import jax
import jax.numpy as jnp
from reference_error import FEWEST_SEEDS, assert_as_exact

from dew.nn.attention import reference_attention

SKIPPED = jnp.asarray([[[False, False, True, True], [False, False, True, True]]])
"""Two query blocks of two rows, the last two of four keys skipped by both."""


def _draw(seed: int):
    """One row of four queries over four keys, one head eight wide, fp32, and the keys' and values'
    tangents."""
    return tuple(jax.random.normal(stream, (1, 4, 1, 8), jnp.float32)
                 for stream in jax.random.split(jax.random.key(seed), 5))


def test_skipped_keys_non_finite_values_and_tangents_reach_no_output_or_derivative():
    """Keys a walk skips holding NaN keys, values and tangents leave the output, its tangent and its query
    gradient those of the visited keys alone (check 1 against the call over the visited keys)."""
    def poisoned(array):
        return array.at[:, 2:].set(jnp.nan)

    def walked(query, key, value, key_tangent, value_tangent):
        def attend(q, k, v):
            return reference_attention(q, k, v, skipped=SKIPPED)

        out, tangent = jax.jvp(lambda k, v: attend(query, k, v), (poisoned(key), poisoned(value)),
                               (poisoned(key_tangent), poisoned(value_tangent)))
        gradient = jax.grad(lambda q: attend(q, poisoned(key), poisoned(value)).sum())(query)
        return out, tangent, gradient

    def visited(query, key, value, key_tangent, value_tangent):
        def attend(q, k, v):
            return reference_attention(q, k[:, :2], v[:, :2])

        out, tangent = jax.jvp(lambda k, v: attend(query, k, v), (key, value), (key_tangent, value_tangent))
        return out, tangent, jax.grad(lambda q: attend(q, key, value).sum())(query)

    assert_as_exact(walked, visited, _draw, "a walk's skipped keys", seeds=FEWEST_SEEDS)
