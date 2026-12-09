"""The decays a chunk of a linear recurrence reads (`dew.algebra.scan`'s `_Decays`): the decays themselves,
their gradient and their forward derivatives, first and second, each on par with each span's own sums
(row 5858): a pair's exponent summed over its span alone, where a difference of prefix sums carries the
rounding of the whole accumulated magnitude."""

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact

from dew.algebra import scan

TOKENS, KEYS = 64, 16
"""A drawn chunk's tokens and keys, each key's log decays drawn in [-3, -1]."""

SPANNED = jnp.asarray((np.arange(TOKENS)[None, :, None] < np.arange(TOKENS)[None, None, :])
                      & (np.arange(TOKENS)[None, None, :] <= np.arange(TOKENS)[:, None, None]))
"""Each pair's span, `SPANNED[i, j, s]`: `j < s <= i`, the tokens whose decays the decay from `j` to `i`
multiplies."""

BELOW = jnp.asarray(np.arange(TOKENS)[:, None] >= np.arange(TOKENS)[None, :])[..., None]
"""The pairs a chunk's decays hold, `i >= j`; every other is zero."""


def between(g):
    """A chunk's decays between positions, `[T, T, K]` of its log decays `g` `[T, K]` (`_Decays.between`)."""
    return scan._decays_of(g, base2=False).between


def spanned(values):
    """Each pair's span's own sum of `values` `[T, K]`, `[T, T, K]` (`SPANNED`), formed over the span's mask
    and no difference of prefixes."""
    return jnp.einsum("ijs,sk->ijk", SPANNED.astype(values.dtype), values)


PAIRING_SEEDS = 8
"""The decays' pairings' declared draws against the plain decays' (check 1), sized by `seeds_for` on
armada."""


def plain_between(g):
    """`between` as its declaration states it, with no compensation: `exp(G_s - G_t)` of the plain prefix
    sums `G` of a chunk's log decays `g` `[T, K]`, on and below the diagonal."""
    prefix = jnp.cumsum(g, axis=0)
    return jnp.where(BELOW, jnp.exp(jnp.where(BELOW, prefix[:, None] - prefix[None, :], 0.0)), 0.0)


def test_the_decay_takes_the_same_tangent_forward_as_backward():
    """Forward mode takes the decay gradient's tangent: a drawn tangent's forward-mode decays paired with a
    drawn cotangent, and the cotangent's gradient paired with the tangent, each on par with JAX's own
    derivatives of the plain decays (`plain_between`) from them in float64 (check 1), each batch row's and
    key dimension's pairing a value of its own (each walks its own decays). The two pairings are not held
    to each other: the forward one sums 64 x 64 products in float32 where the reverse one sums 64, and
    errs further for that alone; the tangent itself is on par with each span's own sums
    (`test_the_decays_take_their_tangent_from_each_spans_own_sums`)."""
    rows = 4

    def draw(seed):
        rng = np.random.default_rng([0x7A9E, seed])
        return tuple(jnp.asarray(x, jnp.float32) for x in (
            rng.uniform(-3, -1, (rows, TOKENS, KEYS)), rng.standard_normal((rows, TOKENS, KEYS)),
            rng.standard_normal((rows, TOKENS, TOKENS, KEYS))))

    def paired(decays):
        decays = jax.vmap(decays)

        def run(g, tangent, cotangent):
            forward = jnp.sum(jax.jvp(decays, (g,), (tangent,))[1] * cotangent, axis=(1, 2))
            backward = jnp.sum(tangent * jax.vjp(decays, g)[1](cotangent)[0], axis=1)
            return {"forward": forward, "backward": backward}
        return run

    assert_as_exact(paired(between), paired(plain_between), draw, "the decays' tangent paired",
                    seeds=PAIRING_SEEDS)




def test_a_tokens_cotangent_sums_the_spans_covering_it_without_cancelling_it_away():
    """At zero exponents (every decay one), the pairs from token 0 through tokens 1, 2 and 3 given the
    cotangents 1, 2^-25 and -1: each token's exponent's cotangent is the sum of the spans' covering it, each
    summed compensated and rounded once (`scan._spans`' transpose), so token 1's is 2^-25, where the ordered
    float32 sum of the three, or a difference of prefixes' transposes, lost it between the 1 and the -1;
    token 2's is `2^-25 - 1` rounded once and token 3's -1."""
    cotangent = np.zeros((TOKENS, TOKENS, KEYS), np.float32)
    cotangent[1:4, 0] = np.asarray([1.0, 2.0 ** -25, -1.0], np.float32)[:, None]
    _, pull = jax.vjp(between, jnp.zeros((TOKENS, KEYS), jnp.float32))
    (got,) = pull(jnp.asarray(cotangent))
    expected = np.zeros((TOKENS, KEYS), np.float32)
    expected[1:4] = np.asarray([2.0 ** -25, 2.0 ** -25 - 1.0, -1.0], np.float32)[:, None]
    np.testing.assert_array_equal(np.asarray(got), expected)
