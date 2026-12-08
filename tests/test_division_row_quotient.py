"""Row quotients (`dew.nn.division.row_quotient`) against IEEE float32 division, bit for bit, on JAX arrays on
XLA's CPU, whose float32 arithmetic flushes a subnormal result to zero (row 15814: the row quotient raises and
lands its small quotients from their bits), its fused multiply-add exact (`exact_fma`) and its reciprocal
correctly rounded (`correctly_rounded_divide`): every subnormal numerator of either sign by totals a power of
two and not (its ties on the subnormal grid), every numerator around the subnormal quotients' boundary and
the direct path's, float32's extremes, signed zeros, infinities, NaN and a massless row's total of zero, and
random numerators over float32's whole range by random totals."""

import functools
from fractions import Fraction

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.core import ShapedArray

from dew.nn.division import correctly_rounded_divide, row_quotient

F32 = np.float32
CHUNK = 1 << 20
RECIPROCAL = functools.partial(correctly_rounded_divide, 1.0)
"""`RN(1 / total)` in JAX, as `row_quotient` requires its reciprocal."""


def exact_fma(x: jax.Array, y: jax.Array, z: jax.Array) -> jax.Array:
    """`x y + z` of float32s rounded once to float32, ties to even, traced under x64: the product exact in
    float64 and the sum exact as a pair (Knuth's two-sum), rounded to float32 by float64's conversion, and
    moved off a float32 midpoint float64's sum lands on exactly by the sum's error's sign. Exact where its
    operands and result are normal or zero, as a backend that flushes subnormals reads and writes float32:
    `row_quotient`'s fmas' domain there (`ROW_DIRECT`, `ROW_RAISE`)."""
    product = x.astype(jnp.float64) * y.astype(jnp.float64)
    addend = z.astype(jnp.float64)
    total = product + addend
    virtual = total - product
    error = (product - (total - virtual)) + (addend - virtual)
    rounded = total.astype(jnp.float32)
    held = rounded.astype(jnp.float64)
    toward = jnp.nextafter(rounded, jnp.where(total > held, jnp.float32(jnp.inf), jnp.float32(-jnp.inf)))
    midway = (total != held) & (total == (held + toward.astype(jnp.float64)) / 2)
    beyond = midway & (error != 0) & ((error > 0) == (toward.astype(jnp.float64) > held))
    return jnp.where(beyond, toward, rounded)


@functools.cache
def _jitted():
    """`row_quotient` with `exact_fma` and `RECIPROCAL`, jitted, called under x64."""
    return jax.jit(lambda a, total: row_quotient(a, total, fma=exact_fma, reciprocal=RECIPROCAL))


def _quotient(numerators: np.ndarray, total) -> np.ndarray:
    """`row_quotient` of float32 `numerators` by one `total` on XLA's CPU, in chunks of one shape."""
    found = []
    with jax.enable_x64(new_val=True):
        for start in range(0, len(numerators), CHUNK):
            chunk = numerators[start:start + CHUNK].astype(F32)
            padded = np.zeros(CHUNK, F32)
            padded[:len(chunk)] = chunk
            made = _jitted()(jnp.asarray(padded), jnp.full((CHUNK,), total, jnp.float32))
            found.append(np.asarray(made)[:len(chunk)])
    return np.concatenate(found) if found else np.zeros(0, F32)


def _differing(numerators: np.ndarray, total) -> list[tuple[float, float, float, float]]:
    """The numerators whose row quotient by `total` differs from the host's float32 division in any bit (NaN
    from NaN alike): each with the total, the division's quotient and the row quotient's."""
    numerators = numerators.astype(F32)
    mine = _quotient(numerators, total)
    with np.errstate(all="ignore"):
        divided = numerators / F32(total)
    wrong = (mine.view(np.uint32) != divided.view(np.uint32)) & ~(np.isnan(mine) & np.isnan(divided))
    return [(float(numerators[i]), float(total), float(divided[i]), float(mine[i]))
            for i in np.nonzero(wrong)[0][:8]]


def _fraction_fma(x: F32, y: F32, z: F32) -> F32:
    """`x y + z` rounded once to float32, ties to even, by exact rationals: `exact_fma`'s own check."""
    value = Fraction(float(x)) * Fraction(float(y)) + Fraction(float(z))
    if value == 0:
        return F32(0.0)
    near = F32(float(value))
    candidates = (np.nextafter(near, F32(-np.inf)), near, np.nextafter(near, F32(np.inf)))

    def distance(candidate):
        return abs(Fraction(float(candidate)) - value), int(np.asarray(candidate).view(np.uint32)) & 1

    return min(candidates, key=distance)


def test_the_exact_fma_rounds_once():
    """`exact_fma` on XLA's CPU against exact rationals over random normal float32 triples whose sums cancel
    and tie, each result normal: bit for bit, so the sweeps judge `row_quotient` by an exact fma."""
    rng = np.random.default_rng(15800)
    count = 4000
    x = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-50, 50, count)).astype(F32)
    y = (rng.uniform(1, 2, count) * 2.0 ** rng.integers(-50, 50, count)).astype(F32)
    near = (x.astype(np.float64) * y.astype(np.float64)).astype(F32)
    z = np.where(rng.random(count) < 0.5, -near, rng.uniform(-1, 1, count) * near).astype(F32)
    expected = np.asarray([_fraction_fma(*triple) for triple in zip(x, y, z, strict=True)], F32)
    kept = (np.abs(expected) >= np.finfo(F32).tiny) | (expected == 0)
    with jax.enable_x64(new_val=True):
        found = np.asarray(jax.jit(exact_fma)(*map(jnp.asarray, (x[kept], y[kept], z[kept]))))
    assert np.array_equal(found.view(np.uint32), expected[kept].view(np.uint32))


def test_a_row_quotient_lands_a_subnormal_quotient_of_normal_operands_on_a_flushing_backend():
    """Normal operands whose quotient is subnormal (2^-120 by 2^10 is 2^-130), on XLA's CPU, whose float32
    division flushes it to zero: the row quotient's bits are IEEE division's (row 15814)."""
    numerators = np.asarray([2.0 ** -120, -(2.0 ** -120), 2.0 ** -126, 3.0 * 2.0 ** -125, 2.0 ** -100], F32)
    with jax.enable_x64(new_val=True):
        flushed = np.asarray(jax.jit(lambda a: a / jnp.float32(2.0 ** 10))(jnp.asarray(numerators)))
    assert flushed[0] == 0, "XLA's CPU division no longer flushes: this witness no longer bites"
    assert _differing(numerators, 2.0 ** 10) == []


TOTALS = (1.0, float(np.nextafter(F32(1), F32(2))), 2.0, float(np.nextafter(F32(2), F32(1))), 3.0, 7.0,
          4096.0, 1000.5, float(np.nextafter(F32(2.0 ** 24), F32(0))))
"""Totals a power of two (its quotients' ties on the subnormal grid), just past and short of one, odd ones and
a row of most keys."""


@pytest.mark.parametrize("total", TOTALS)
def test_a_row_quotient_divides_every_subnormal_numerator_as_ieee_division(total):
    """Every subnormal numerator, either sign, by `total`: the row quotient's bits are float32 division's."""
    subnormals = np.arange(1, 1 << 23, dtype=np.uint32).view(F32)
    assert _differing(np.concatenate([subnormals, -subnormals]), total) == []


def _around(edge: float, count: int) -> np.ndarray:
    """The `count` float32s each side of `edge`, either sign."""
    middle = np.asarray(F32(edge)).view(np.uint32).astype(np.int64)
    values = np.arange(middle - count, middle + count, dtype=np.int64).astype(np.uint32).view(F32)
    return np.concatenate([values, -values])


@pytest.mark.parametrize("total", TOTALS)
def test_a_row_quotient_divides_around_its_paths_edges_and_at_the_extremes(total):
    """Numerators around the subnormal quotients' boundary (2^-126 times the total) and the direct path's
    (`ROW_DIRECT` times it), 2^20 a side, float32's largest and bf16's, zeros, infinities and NaN, by
    `total`: float32 division's bits, a finite quotient never an overflow's infinity."""
    from dew.nn.division import ROW_DIRECT

    bf16_largest = float(np.asarray(0x7F7F0000, np.uint32).view(F32))
    largest = float(np.finfo(F32).max)
    numerators = np.concatenate([
        _around(2.0 ** -126 * total, 1 << 20), _around(ROW_DIRECT * total, 1 << 20),
        _around(bf16_largest, 1 << 12), np.asarray([largest, -largest, 2.0 ** 100, -(2.0 ** 100)], F32),
        np.asarray([0.0, -0.0, np.inf, -np.inf, np.nan, 2.0 ** -149, -(2.0 ** -149)], F32)])
    assert _differing(numerators, total) == []


def test_a_row_quotient_of_operands_not_both_float32_is_their_division():
    """A float16 numerator by a float32 total (2^126): their own division, its promotion's float32 2^-126,
    never the float32 arithmetic run in the narrower dtype (a float16 numerator raised by 2^90 is
    infinite)."""
    found = row_quotient(jnp.asarray([1.0], jnp.float16), jnp.asarray([2.0 ** 126], jnp.float32),
                         fma=exact_fma, reciprocal=RECIPROCAL)
    assert found.dtype == jnp.float32 and float(found[0]) == 2.0 ** -126, found


def test_a_row_quotient_takes_its_callers_reciprocal_once_a_row():
    """The reciprocal its caller passes (a kernel's own `div.rn.f32`, its plain division's `div.full.f32` not
    rounding to nearest) is the one the quotient reads, once a row: over four rows of eight numerators, the
    traced program divides once, the rows' [4, 1] totals into one, never at the numerators' broadcast
    [4, 8] extent, and each row's quotients are IEEE division's by its own total bit for bit, normal and
    subnormal."""
    from dew.nn.division import correctly_rounded_divide_p
    from dew.nn.programs import equations

    totals = np.asarray([[3.0], [5.0], [7.0], [1.5]], F32)
    tiny = np.asarray([2.0 ** -140, -(2.0 ** -140), 2.0 ** -149], F32)
    normal = np.random.default_rng(160).standard_normal((4, 5)).astype(F32)
    numerators = np.concatenate([normal, np.broadcast_to(tiny, (4, 3))], axis=1)
    with jax.enable_x64(new_val=True):
        traced = jax.make_jaxpr(_jitted())(numerators, totals)
        found = np.asarray(_jitted()(jnp.asarray(numerators), jnp.asarray(totals)))
    divisions = [[(aval.shape, aval.dtype) if isinstance(aval := operand.aval, ShapedArray) else aval
                  for operand in equation.invars] for equation in equations(traced.jaxpr)
                 if equation.primitive is correctly_rounded_divide_p]
    assert divisions == [[((4, 1), np.dtype(F32))] * 2], divisions
    assert np.array_equal(found.view(np.uint32), (numerators / totals).view(np.uint32))


def test_a_massless_rows_quotient_is_ieee_division_by_zero():
    """A row whose total is zero (no key weighed): each numerator's quotient is IEEE's, a signed infinity, or
    NaN for zero."""
    assert _differing(np.asarray([1.0, -3.5, 2.0 ** -149, -(2.0 ** -149), 3e38, 0.0, -0.0], F32), 0.0) == []


def test_a_row_quotient_divides_random_numerators_by_random_totals():
    """Random float32 numerators over the whole finite range, each sign, by random totals in [1, 2^24) and at
    and around powers of two up to 2^116: float32 division's bits."""
    rng = np.random.default_rng(15801)
    bits = rng.integers(0, 0x7F800000, 1 << 18, dtype=np.uint32)
    numerators = bits.view(F32) * np.where(rng.random(1 << 18) < 0.5, F32(-1), F32(1))
    totals = [*(F32(rng.uniform(1, 2)) * F32(2.0) ** rng.integers(0, 24) for _ in range(12)),
              *(np.nextafter(F32(2.0 ** k), F32(0)) for k in (1, 7, 13)), F32(2.0 ** 116)]
    assert [found for total in totals for found in _differing(numerators, total)] == []
