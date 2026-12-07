"""A quotient by a row's total from its reciprocal (`dew.algebra.quotient.row_quotient`) against IEEE float32
division, bit for bit, its fused multiply-add exact (`exact_fma`): every subnormal numerator of either sign by
totals a power of two and not (its ties and its subnormal grid), every numerator around the subnormal
quotients' boundary and the direct path's, float32's extremes, signed zeros, infinities, NaN and a massless
row's total of zero, and random numerators over float32's whole range by random totals."""

import functools
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.algebra.quotient import row_quotient

F32 = np.float32
CHUNK = 1 << 21


def exact_fma(x, y, z):
    """`x y + z` of float32s rounded once to float32, ties to even, subnormals its own: the product and the
    sum exact in float64 as a pair (Knuth's two-sum), rounded to float32 by float64's rounding where that is
    one rounding, and moved off a float32 midpoint float64's sum lands on exactly by the sum's error's sign.
    Traced under x64."""
    product = x.astype(jnp.float64) * y.astype(jnp.float64)
    addend = z.astype(jnp.float64)
    total = product + addend
    virtual = total - product
    error = (product - (total - virtual)) + (addend - virtual)
    rounded = total.astype(jnp.float32)
    held = rounded.astype(jnp.float64)
    toward = jnp.nextafter(rounded, jnp.where(total > held, jnp.inf, -jnp.inf).astype(jnp.float32))
    midway = (total != held) & (total == (held + toward.astype(jnp.float64)) / 2)
    beyond = midway & (error != 0) & ((error > 0) == (toward.astype(jnp.float64) > held))
    return jnp.where(beyond, toward, rounded)


@functools.cache
def _quotients():
    """`row_quotient` with `exact_fma`, jitted under x64, over a chunk of numerators and one total."""
    return jax.jit(lambda a, total: row_quotient(a, total, fma=exact_fma))


def _differing(numerators: np.ndarray, total) -> list[tuple[float, float, float, float]]:
    """The numerators whose `row_quotient` by `total` differs from float32 division in any bit: each with the
    total, the division's quotient and the row quotient's."""
    total = F32(total)
    found = []
    with jax.enable_x64(True), np.errstate(all="ignore"):
        for start in range(0, len(numerators), CHUNK):
            chunk = numerators[start:start + CHUNK].astype(F32)
            padded = np.zeros(CHUNK, F32)
            padded[:len(chunk)] = chunk
            mine = np.asarray(_quotients()(jnp.asarray(padded), jnp.full((CHUNK,), total, jnp.float32)))
            mine = mine[:len(chunk)]
            divided = chunk / total
            wrong = np.nonzero(mine.view(np.uint32) != divided.view(np.uint32))[0]
            found += [(float(chunk[i]), float(total), float(divided[i]), float(mine[i])) for i in wrong[:8]]
    return found


def _fraction_fma(x: F32, y: F32, z: F32) -> F32:
    """`x y + z` rounded once to float32, ties to even, by exact rationals: `exact_fma`'s own check."""
    value = Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))
    if value == 0:
        product_negative = (x == 0 or y == 0) and (np.signbit(x) != np.signbit(y))
        return F32(-0.0) if product_negative and z == 0 and np.signbit(z) else F32(0.0)
    near = F32(float(value))
    candidates = (np.nextafter(near, F32(-np.inf)), near, np.nextafter(near, F32(np.inf)))

    def distance(candidate):
        return abs(Fraction(float(candidate)) - value), int(np.asarray(candidate).view(np.uint32)) & 1

    return min(candidates, key=distance)


def test_the_exact_fma_rounds_once():
    """`exact_fma` against exact rationals over random float32 triples whose products and sums reach the
    subnormals, cancel and tie: each bit for bit, so the sweeps judge `row_quotient` by an exact fma."""
    rng = np.random.default_rng(15800)
    count = 4000
    x = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-75, 60, count)).astype(F32)
    y = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-75, 60, count)).astype(F32)
    near = (x.astype(np.float64) * y.astype(np.float64)).astype(F32)
    z = np.where(rng.random(count) < 0.5, -near, rng.uniform(-1, 1, count) * near).astype(F32)
    z[:200] = (rng.integers(1, 1 << 23, 200) * 2.0 ** -149).astype(F32)
    with jax.enable_x64(True):
        found = np.asarray(jax.jit(exact_fma)(jnp.asarray(x), jnp.asarray(y), jnp.asarray(z)))
    expected = np.asarray([_fraction_fma(*triple) for triple in zip(x, y, z, strict=True)], F32)
    assert np.array_equal(found.view(np.uint32), expected.view(np.uint32))


TOTALS = (1.0, float(np.nextafter(F32(1), F32(2))), 2.0, float(np.nextafter(F32(2), F32(1))), 3.0, 7.0,
          4096.0, 1000.5, float(np.nextafter(F32(2.0 ** 24), F32(0))))
"""Totals a power of two (its quotients' ties on the subnormal grid), just past and short of one, odd ones and
a row of most keys."""


@pytest.mark.parametrize("total", TOTALS)
def test_a_row_quotient_divides_every_subnormal_numerator_as_ieee_division(total):
    """Every subnormal numerator, either sign, by `total`: the row quotient's bits are float32 division's."""
    subnormals = (np.arange(1, 1 << 23, dtype=np.uint32)).view(F32)
    numerators = np.concatenate([subnormals, -subnormals])
    assert _differing(numerators, total) == []


def _around(edge: float, count: int) -> np.ndarray:
    """The `count` float32s each side of `edge`, either sign."""
    middle = np.asarray(F32(edge)).view(np.uint32).astype(np.int64)
    bits = np.arange(middle - count, middle + count, dtype=np.int64).astype(np.uint32)
    values = bits.view(F32)
    return np.concatenate([values, -values])


@pytest.mark.parametrize("total", TOTALS)
def test_a_row_quotient_divides_around_its_paths_edges_and_at_the_extremes(total):
    """Numerators around the subnormal quotients' boundary (2^-126 times the total) and the direct path's
    (`SMALL` times it), 2^20 a side, float32's largest and bf16's, zeros, infinities and NaN, by `total`:
    float32 division's bits."""
    bf16_largest = float(np.asarray(0x7F7F0000, np.uint32).view(F32))
    edges = [_around(2.0 ** -126 * total, 1 << 20), _around(2.0 ** -100 * total, 1 << 20),
             _around(bf16_largest, 1 << 12), _around(float(np.finfo(F32).max), 1 << 12)[:1 << 13]]
    extremes = np.asarray([0.0, -0.0, np.inf, -np.inf, 2.0 ** -149, -(2.0 ** -149)], F32)
    numerators = np.concatenate([*edges, extremes])
    assert _differing(numerators[np.isfinite(numerators) | np.isinf(numerators)], total) == []
    nan = _differing(np.asarray([np.nan], F32), total)
    assert all(np.isnan(divided) and np.isnan(mine) for _, _, divided, mine in nan), nan


def test_a_massless_rows_quotient_is_ieee_division_by_zero():
    """A row whose total is zero (no key weighed): each numerator's quotient is IEEE's, a signed infinity, or
    NaN for zero."""
    numerators = np.asarray([1.0, -3.5, 2.0 ** -149, -(2.0 ** -149), 3e38], F32)
    assert _differing(numerators, 0.0) == []
    with jax.enable_x64(True):
        zero = np.asarray(_quotients()(jnp.zeros(CHUNK, jnp.float32), jnp.zeros(CHUNK, jnp.float32)))
    assert np.isnan(zero).all()


def test_a_row_quotient_divides_random_numerators_by_random_totals():
    """Random float32 numerators over the whole finite range, each sign, by random totals in [1, 2^24) and at
    and around powers of two: float32 division's bits."""
    rng = np.random.default_rng(15801)
    bits = rng.integers(0, 0x7F800000, 1 << 18, dtype=np.uint32)
    numerators = bits.view(F32) * np.where(rng.random(1 << 18) < 0.5, F32(-1), F32(1))
    totals = [*(F32(rng.uniform(1, 2)) * F32(2.0) ** rng.integers(0, 24) for _ in range(12)),
              *(np.nextafter(F32(2.0 ** k), F32(0)) for k in (1, 7, 13)), F32(2.0 ** 126)]
    assert [found for total in totals for found in _differing(numerators, total)] == []
