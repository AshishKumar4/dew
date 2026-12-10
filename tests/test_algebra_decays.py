"""The decays a chunk of a linear recurrence reads (`dew.algebra.scan`'s `_Decays`): their gradient and their
forward derivative, each on par with the plain decays' in float64 (row 5858)."""

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact

from dew.algebra import scan

TOKENS, KEYS = 64, 16
"""A drawn chunk's tokens and keys, each key's log decays drawn in [-3, -1]."""

BELOW = jnp.asarray(np.arange(TOKENS)[:, None] >= np.arange(TOKENS)[None, :])[..., None]
"""The pairs a chunk's decays hold, `i >= j`; every other is zero."""


def between(g):
    """A chunk's decays between positions, `[T, T, K]` of its log decays `g` `[T, K]` (`_Decays.between`)."""
    return scan._decays_of(g, base2=False).between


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
    errs further for that alone."""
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
    # At zero exponents, each token's cotangent the sum of the spans' covering it, compensated and added as
    # the stated reverse added them (`scan._spans`' transpose): none lost between cancelling ones (1, 2^-25
    # and -1 at the pairs from token 0 through tokens 1 to 3), none overflowed where a prefix's and a
    # suffix's opposite largest terms meet before a pair's (`(M - M) + M`, `M = 2^127`).
    decays, pull = jax.vjp(lambda g: scan._decays_of(g, base2=False), jnp.zeros((TOKENS, KEYS), jnp.float32))
    big, zero = np.float32(2.0 ** 127), jax.tree.map(jnp.zeros_like, decays)
    cancelling = zero._replace(between=zero.between.at[1:4, 0, 0].set(jnp.asarray([1.0, 2.0 ** -25, -1.0])))
    overflowing = zero._replace(entering=zero.entering._replace(first=zero.entering.first.at[1, 0].set(big)),
                                to_last=zero.to_last._replace(first=zero.to_last.first.at[0, 0].set(-big)),
                                between=zero.between.at[1, 0, 0].set(big))
    expected = np.zeros((2, TOKENS, KEYS), np.float32)
    expected[0, 1:4, 0] = np.asarray([2.0 ** -25, 2.0 ** -25 - 1.0, -1.0], np.float32)
    expected[1, :2, 0], expected[1, 2:, 0] = big, -big
    np.testing.assert_array_equal(np.stack([pull(each)[0] for each in (cancelling, overflowing)]), expected)
    # Four tokens, the third's exponent moved alone, the pairs through tokens 2 and 3 from tokens 0 and 1
    # given `M` and `-M`: each row's cancel before the rows sum (`M - M`), its cotangent 0, never NaN.
    row = jnp.asarray([big, -big, 0.0, 0.0], jnp.float32)
    _, pull = jax.vjp(lambda third: scan._decays_of(jnp.zeros((4, 1), jnp.float32).at[2, 0].set(third),
                                                     base2=False).between, jnp.float32(0.0))
    (third,) = pull(jnp.zeros((4, 4, 1), jnp.float32).at[2:4, :, 0].set(row))
    np.testing.assert_array_equal(np.asarray(third), np.float32(0.0))
