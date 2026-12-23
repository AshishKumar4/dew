"""Check 1 of a quantized computation (`assert_as_exact`'s `followed`, docs/design/testing.md): each arm held
to the float64 computation that rounds where that arm rounded, every rounding's input a leaf of its own.

The site here is the shape of a quantization-aware layer: a product, its result rounded to a coarse grid (8
bits of significand, bfloat16's), and a second product of the rounded values. Two float32 programs of it (the
first product summed whole, or in two halves of its depth) round about one of its 16,384 values apart a draw,
each a quantum of the grid, which no float64 truth that rounds for itself can hold both arms to."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import Followed, Rounded, UnroundedDecisions, assert_as_exact

ROWS, DEPTH, WIDTH, OUT = 64, 256, 256, 64

SEEDS = 8
"""The sites' declared draws, sized by `seeds_for(..., followed=...)` paired on armada."""


def draw(seed: int):
    """A draw of the site: its inputs and its two weights, each at its fan-in's scale."""
    rng = np.random.default_rng([0x5EED, seed])
    return (jnp.asarray(rng.standard_normal((ROWS, DEPTH)), jnp.float32),
            jnp.asarray(rng.standard_normal((DEPTH, WIDTH)) / np.sqrt(DEPTH), jnp.float32),
            jnp.asarray(rng.standard_normal((WIDTH, OUT)) / np.sqrt(WIDTH), jnp.float32))


def rounded(values):
    """The site's rounding: to 8 significant bits, to nearest even (`lax.reduce_precision`)."""
    return jax.lax.reduce_precision(values, exponent_bits=8, mantissa_bits=7)


def layer(first, *, split: bool = False, decided=None):
    """The site's float32 arm: `first(x, w1)` its first product (`split`: summed in two halves of its depth),
    rounded, then its second product; with `decided`, its decisions are `decided` of its rounded values
    instead, a fault in its rounding. Its leaves are its output and the values it rounded."""
    def run(x, w1, w2):
        half = DEPTH // 2
        h = (first(x[:, :half], w1[:half]) + first(x[:, half:], w1[half:])) if split else first(x, w1)
        q = rounded(h) if decided is None else decided(rounded(h))
        return Rounded({"output": q @ w2, "rounded": h}, {"q": q})
    return run


def followed_truth(decisions, x, w1, w2):
    """The site's float64 computation rounding where an arm rounded: its rounded values the arm's
    `decisions`, every other value its own."""
    return {"output": jnp.asarray(decisions["q"], jnp.float64) @ w2, "rounded": x @ w1}


def rounds(judged):
    """The site's rounding of the values an arm rounded, its judged leaf `rounded`."""
    return {"q": rounded(judged["rounded"])}


followed = Followed(followed_truth, rounds)
"""The site's truth, each arm's own, and its rounding of the values an arm rounded."""


def product(x, w):
    return x @ w


def moved(q):
    """`q` four quanta up `rounded`'s grid (bfloat16's)."""
    for _ in range(4):
        q = jnp.nextafter(q.astype(jnp.bfloat16), jnp.asarray(jnp.inf, jnp.bfloat16)).astype(q.dtype)
    return q


FAULTS = {"zeroed": jnp.zeros_like, "moved four quanta": moved,
          "of another dtype": lambda q: q.astype(jnp.bfloat16)}
"""Decisions an arm's rounding did not make, equal in value or not: their bits are not its rounding's."""


@pytest.mark.parametrize("fault", FAULTS)
def test_a_decision_its_rounding_did_not_make_is_refused(fault):
    """A decision is followed only where the arm's rounding made it: an arm whose decisions are zeroed,
    moved four quanta up the grid, or held at another dtype, computes every other value as the reference
    does and its truth would follow it exactly, so the gate holds each decision, in structure, shape, dtype
    and bits, to the site's rounding of the values the arm rounded, its judged leaf (`Followed.rounds`),
    and refuses it."""
    with pytest.raises(UnroundedDecisions):
        assert_as_exact(layer(product, decided=FAULTS[fault]), layer(product), draw, f"a decision {fault}",
                        seeds=SEEDS, followed=followed)
