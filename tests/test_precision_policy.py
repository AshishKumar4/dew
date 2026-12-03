"""Models' own dtype and attention fields, and the arithmetic their kernels honor."""

import contextlib
import dataclasses
import functools
from fractions import Fraction
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from low_precision_support import edge_values
from reference_error import assert_as_exact, dot_precisions

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.float_bits import binade_of, lowered_rounded, raised_exactly
from dew.nn.kernels import generation
from dew.nn.precision import Numerics, exact_products, float64_sum, two_product

BF16_QKV = (1, 4, 2, 8)  # [B, S, H, D]


def division_edges() -> tuple[np.ndarray, np.ndarray]:
    """Float32 numerators and denominators at division's edges: normal operands of every exponent, whose
    quotients overflow, fall to the subnormal grid or below it; powers of two; the largest and least normal
    floats; quotients on a midpoint of the normal grid and of the subnormal grid and their neighbours; and
    zero, subnormal, infinite and NaN operands."""
    rng = np.random.default_rng(6312)
    width = 1 << 16

    def normal(count, low=-126, high=127):
        signs = np.where(rng.random(count) < 0.5, -1, 1)
        scaled = np.ldexp(rng.uniform(1, 2, count), rng.integers(low, high + 1, count))
        return (signs * scaled).astype(np.float32)

    pairs = [(normal(width), normal(width))]
    # Quotients near the bottom of the range: a small numerator over a large denominator.
    pairs.append((normal(width, -126, -100), normal(width, 0, 30)))
    powers = np.ldexp(np.float32(1), rng.integers(-126, 128, (2, width))).astype(np.float32)
    pairs.append((powers[0], powers[1]))
    pairs.append((powers[0], normal(width)))
    extreme = np.array([np.finfo(np.float32).max, np.finfo(np.float32).tiny], np.float32)
    pairs.append((np.repeat(extreme, width // 2), normal(width)))
    pairs.append((normal(width), np.repeat(extreme, width // 2)))
    # Normal quotients on a midpoint and beside it.
    denominator = rng.uniform(1, 2, width // 4).astype(np.float32)
    quotient = rng.uniform(-16, 16, denominator.shape).astype(np.float32)
    midpoint = (quotient.astype(np.float64)
                + np.nextafter(quotient, np.float32(np.inf)).astype(np.float64)) * 0.5
    numerator = (midpoint * denominator.astype(np.float64)).astype(np.float32)
    pairs.extend((numerator if step is None else np.nextafter(numerator, np.float32(step)), denominator)
                 for step in (-np.inf, None, np.inf))
    # Subnormal quotients on a midpoint of the subnormal grid, exactly: an odd multiple of 2^-150 times a
    # denominator of three times a power of two, a normal numerator, and beside it.
    odd = 2 * rng.integers(1 << 18, 1 << 19, width // 4) + 1
    exponent = rng.integers(155, 175, width // 4)
    small = np.ldexp(3.0, exponent - 150).astype(np.float32)
    exact = np.ldexp(odd * 3.0, exponent - 300).astype(np.float32)
    pairs.extend((exact if step is None else np.nextafter(exact, np.float32(step)), small)
                 for step in (-np.inf, None, np.inf))
    specials = np.array([0.0, -0.0, np.float32(1e-40), -np.float32(1e-40), np.inf, -np.inf, np.nan, 1.5,
                         -3.0], np.float32)
    grid = np.meshgrid(specials, specials)
    pairs.append((grid[0].ravel(), grid[1].ravel()))
    return (np.concatenate([numerator for numerator, _ in pairs]),
            np.concatenate([denominator for _, denominator in pairs]))


EDGES = "a correctly rounded division's edges"
"""The label of `divides_as_ieee_division_at_its_edges`'s arm over the edges, before its divider's."""


def divides_as_ieee_division_at_its_edges(divider: str = "", divide=None):
    """`divide` (`correctly_rounded_divide`, this backend's lowering of it, where none is given) over
    `division_edges`, compiled for this backend: each quotient of normal
    operands IEEE division's, bit for bit (NumPy's float64 quotient rounded once to float32, which rounds as
    once: 53 >= 2 x 24 + 2), its overflows infinite and its subnormal quotients on their grid, ties to even,
    over divisors given as arrays and as constants (which the backend's division approximates), a subnormal
    operand's quotient its value's (row 13163); and each quotient of a zero, infinite or NaN operand IEEE
    division's, beside a subnormal one too. Its arms' labels end in
    `divider`, a process's divider of its own (`APPROXIMATELY`) or a form's, so one test's store holds
    each's."""
    from reference_error import ahead_arm

    from dew.nn.precision import correctly_rounded_divide

    correctly_rounded_divide = divide or correctly_rounded_divide
    numerator, denominator = division_edges()
    # A finite nonzero operand, a subnormal one too: its quotient its value's (row 13163).
    valued = (numerator != 0) & np.isfinite(numerator) & (denominator != 0) & np.isfinite(denominator)
    # Programs with no check-1 site, each prepared as an arm is in a GPU tier part (`ahead_arm`), every one
    # run before any is judged: a prepare's arm gives zeros.
    actual = np.asarray(ahead_arm(jax.jit(correctly_rounded_divide), EDGES + divider)(numerator, denominator))
    # A constant divisor, which XLA takes as a product by its rounded reciprocal (on a CPU and a GPU alike),
    # so the first quotient is off and the correction and the last move decide: the edges' normal numerators
    # over divisors just below a power of two, odd ones and the ones the callers divide by.
    held = numerator[(np.abs(numerator) >= np.finfo(np.float32).tiny) & np.isfinite(numerator)]
    divisors = [np.array(bits, np.uint32).view(np.float32) for bits in (
        0x3FFFFFFF, 0x3F7FFFFF, 0x40400000, 0x42FE0000, 0x43E00000, 0x3F400000, 0x7F000000, 0x00800000)]
    quotients = [np.asarray(ahead_arm(jax.jit(lambda values, divisor=divisor: correctly_rounded_divide(
        values, divisor)), f"a correctly rounded division by {hex(divisor.view(np.uint32))}{divider}")(held))
        for divisor in divisors]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        expected = (numerator.astype(np.float64) / denominator.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(actual[valued].view(np.uint32), expected[valued].view(np.uint32))
    # A zero, infinite or NaN operand's is IEEE division's, beside a subnormal one too, its sign included.
    special = ~valued & ~np.isnan(expected)
    np.testing.assert_array_equal(actual[~valued], expected[~valued])
    np.testing.assert_array_equal(np.signbit(actual[special]), np.signbit(expected[special]))
    for divisor, quotient in zip(divisors, quotients, strict=True):
        with np.errstate(over="ignore", under="ignore"):
            wanted = (held.astype(np.float64) / np.float64(divisor)).astype(np.float32)
        np.testing.assert_array_equal(quotient.view(np.uint32), wanted.view(np.uint32),
                                      err_msg=hex(divisor.view(np.uint32)))


APPROXIMATE = "--xla_backend_extra_options=-nvptx-prec-divf32=1"
"""XLA:GPU's own fp32 division, approximate (`div.full`), which a run naming its backend options keeps
(`dew._devices.divide_exactly`)."""


APPROXIMATELY = ", on an approximate divider"
"""The suffix of the arms' labels of `divides_as_ieee_division_on_an_approximate_divider`'s process."""


def divides_as_ieee_division_on_an_approximate_divider():
    """`divides_as_ieee_division_at_its_edges` in a process whose GPU divides fp32 approximately
    (`APPROXIMATE`), so each first quotient is off and the correction and its last move decide every
    result: there its plain division is off IEEE's somewhere, which the check would otherwise not show. The
    process opens its test's store (`truths_ahead.for_a_child`, `approximately_divided`), so a GPU tier
    part's prepare prepares its arms and its run compiles none on its GPU (row 10748: it was passed by in the
    prepare, every arm compiled on the held GPU unprepared and unrecorded)."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    from truths_ahead import for_a_child

    flags = " ".join(filter(None, (os.environ.get("XLA_FLAGS"), APPROXIMATE)))
    program = ("import sys; sys.path.insert(0, sys.argv[1])\n"
               "import test_precision_policy\n"
               "test_precision_policy.approximately_divided()\n")
    subprocess.run([sys.executable, "-c", program, str(Path(__file__).parent)],
                   env={**os.environ, **for_a_child(), "XLA_FLAGS": flags}, check=True)


def approximately_divided():
    """`divides_as_ieee_division_on_an_approximate_divider`'s own process: its plain division off IEEE's
    somewhere, and the edges held, in its test's store (`truths_ahead.of_the_parent`), each program an arm
    (`ahead_arm`) judged after every one ran; in a prepare, a failure checking its arms' zeros passes it
    (`CompiledTruths.judged_its_zeros`), its run judging it."""
    from reference_error import ahead_arm
    from truths_ahead import of_the_parent

    rng = np.random.default_rng(0)
    numerator, denominator = (rng.uniform(1e-4, 10, 1 << 20).astype(np.float32) for _ in range(2))
    with of_the_parent() as store:
        try:
            plain = np.asarray(ahead_arm(jax.jit(jnp.divide), f"the GPU's fp32 division{APPROXIMATELY}")(
                numerator, denominator))
            divides_as_ieee_division_at_its_edges(APPROXIMATELY)
            nearest = (numerator.astype(np.float64) / denominator.astype(np.float64)).astype(np.float32)
            assert (plain != nearest).any(), "this process divides as IEEE does"
        except Exception as error:
            if store is None or not store.judged_its_zeros(error):
                raise


@pytest.mark.parametrize("software", [False, True], ids=["this backend's lowering", "in software"])
def test_a_correctly_rounded_division_is_ieee_divisions_at_its_edges(software):
    """On this CPU (`divides_as_ieee_division_at_its_edges`): the primitive as this backend lowers it (in
    float64), and its software form (`division.software_divide`), which every other backend and a Mosaic GPU
    kernel lower it to; the GPU tiers hold it there."""
    from dew.nn import division

    if software:
        divides_as_ieee_division_at_its_edges(", in software", division.software_divide)
    else:
        divides_as_ieee_division_at_its_edges()


def test_a_batched_correctly_rounded_division_rounds_each_quotient_once():
    """A division batched over its numerators' rows beside one row of divisors (its batching rule hands the
    divisors of a unit axis) or beside one constant divisor, or over its divisors beside one numerator, and
    one run eagerly, rounds each quotient once, IEEE division's (NumPy's float64 quotient rounded once to
    float32): quotients
    on a midpoint of the subnormal grid, `49 (2k + 1) 2^-149 / 98`, tie to even, where a division by a
    broadcast taken as a product by the divisor's rounded reciprocal, even in float64, misses a third of the
    ties (`147 * 2^-149 / 98` is `1.5 * 2^-149`, which rounds to `2^-148`)."""
    from dew.nn.precision import correctly_rounded_divide

    odd = 2 * np.arange(1 << 12) + 1
    numerators = np.ldexp(49.0 * odd, -149).astype(np.float32)
    numerators = np.concatenate([numerators, np.nextafter(numerators, np.float32(np.inf))])
    divisor = np.float32(98)
    expected = (numerators.astype(np.float64) / np.float64(divisor)).astype(np.float32)
    rows = numerators.reshape(64, -1)
    divided_by = {
        "a row of divisors": jax.jit(jax.vmap(correctly_rounded_divide, in_axes=(0, None)))(
            rows, np.full(rows.shape[1], divisor)),
        "a constant": jax.jit(jax.vmap(lambda value: correctly_rounded_divide(value, divisor)))(numerators),
        "eagerly": correctly_rounded_divide(numerators, divisor)}
    for name, quotients in divided_by.items():
        np.testing.assert_array_equal(np.asarray(quotients).reshape(-1).view(np.uint32),
                                      expected.view(np.uint32), err_msg=name)
    fifteen = np.float32(15 * 2.0 ** -149)
    divisors = np.ldexp(np.asarray([2.0, 6.0, 10.0, 30.0, 3.0, 5.0]), np.arange(-2, 4)[:, None])
    divisors = divisors.ravel().astype(np.float32)
    over = jax.jit(jax.vmap(correctly_rounded_divide, in_axes=(None, 0)))(fifteen, divisors)
    wanted = (np.float64(fifteen) / divisors.astype(np.float64)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(over).view(np.uint32), wanted.view(np.uint32))


def test_quantizer_division_rounds_midpoint_neighbours_as_ieee_division():
    from dew.nn.precision import correctly_rounded_divide

    rng = np.random.default_rng(411)
    denominator = rng.uniform(1e-4, 10, (1, 16384)).astype(np.float32)
    quotient = rng.uniform(-16, 16, denominator.shape).astype(np.float32)
    midpoint = (quotient.astype(np.float64)
                + np.nextafter(quotient, np.float32(np.inf)).astype(np.float64)) * 0.5
    numerator = (midpoint * denominator.astype(np.float64)).astype(np.float32)
    numerator = np.concatenate([np.nextafter(numerator, np.float32(-np.inf)), numerator,
                                np.nextafter(numerator, np.float32(np.inf))])
    expected = (numerator.astype(np.float64) / denominator.astype(np.float64)).astype(np.float32)
    actual = np.asarray(jax.jit(correctly_rounded_divide)(numerator, denominator))
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_a_correctly_rounded_divisions_derivatives_divide_as_ieee_division():
    """The derivatives of a correctly rounded division divide correctly rounded too, as PyTorch's backward
    divides: a cotangent or a tangent over a constant divisor is its IEEE quotient, where XLA's own division
    by a constant multiplies by the constant's rounded reciprocal (an ulp off on a third of entries, row
    5277), and the gradient in the denominator is `-g * ((n / d) / d)`, each quotient rounded once."""
    from dew.nn.precision import divided

    rng = np.random.default_rng(5277)
    numerator, weights = (rng.uniform(-8, 8, (4096,)).astype(np.float32) for _ in range(2))
    denominator = rng.uniform(0.5, 8, (4096,)).astype(np.float32)
    six = np.float32(6)
    gradient = jax.jit(jax.grad(lambda x: jnp.sum(divided(x, 6.0) * weights)))(numerator)
    tangent = jax.jit(lambda x, direction: jax.jvp(lambda x: divided(x, 6.0), (x,), (direction,))[1])(
        numerator, weights)
    np.testing.assert_array_equal(np.asarray(gradient), weights / six)
    np.testing.assert_array_equal(np.asarray(tangent), weights / six)
    pulled = jax.jit(jax.grad(lambda d: jnp.sum(divided(numerator, d) * weights)))(denominator)
    np.testing.assert_array_equal(np.asarray(pulled), -(weights * ((numerator / denominator) / denominator)))
    batched = jax.jit(jax.vmap(jax.grad(lambda x, w: jnp.sum(divided(x, 6.0) * w))))(
        numerator.reshape(64, 64), weights.reshape(64, 64))
    np.testing.assert_array_equal(np.asarray(batched).reshape(-1), weights / six)
    # A divisor batched beside a numerator that is not: the division broadcasts the one over the other, and
    # the numerator's gradient is the sum of the cotangent's quotients over the divisors (two, one rounding).
    first, second = denominator[:2]
    over_both = jax.jit(jax.grad(lambda x: jnp.sum(jax.vmap(lambda d: divided(x, d))(denominator[:2]))))(six)
    np.testing.assert_array_equal(np.asarray(over_both), np.float32(1) / first + np.float32(1) / second)


def test_a_correctly_rounded_division_of_subnormal_operands_is_their_values_quotient():
    """A subnormal operand divides as its value, which XLA's division on a flushing CPU reads as zero:
    `2^-149 / 2^-126` is `2^-23` and `2^-126 / 2^-149` is `2^23`, `3 * 2^-149 / 2^-148` is `1.5`, bit for bit,
    where the division gave 0, an infinity and 0 (row 13163)."""
    from dew.nn.precision import correctly_rounded_divide

    numerator = np.float32([2.0 ** -149, 2.0 ** -126, 3 * 2.0 ** -149])
    denominator = np.float32([2.0 ** -126, 2.0 ** -149, 2.0 ** -148])
    np.testing.assert_array_equal(np.asarray(jax.jit(correctly_rounded_divide)(numerator, denominator)),
                                  np.float32([2.0 ** -23, 2.0 ** 23, 1.5]))


@pytest.mark.parametrize(("numerator", "denominator", "tangent", "cotangent", "moved", "pulled"), [
    (2.0 ** 20, 2.0 ** -60, 2.0 ** -60, 2.0 ** -60, -(2.0 ** 80), -(2.0 ** 80)),
    (2.0 ** -149, 2.0 ** -140, 2.0 ** -12, 2.0 ** -145, -(2.0 ** 119), -(2.0 ** -14)),
    (4.0, 2.0 ** -128, 2.0 ** -149, 2.0 ** -149, -(2.0 ** 109), -(2.0 ** 109)),
    (2.0 ** -100, 2.0 ** 30, 2.0 ** 100, 2.0 ** 100, -(2.0 ** -60), -(2.0 ** -60)),
], ids=["its-twice-quotient-overflows", "a-subnormal-numerator-either-order-overflows",
        "its-quotient-overflows-under-a-subnormal-seed", "its-quotient-underflows-under-a-large-seed"])
def test_a_correctly_rounded_divisions_denominator_derivative_is_finite_where_its_value_is(
        numerator, denominator, tangent, cotangent, moved, pulled):
    """The derivative of `n / d` in `d`, `-t n / d^2`, where `(n / d) / d` overflows: a tangent and a
    cotangent are moved and pulled back to their exact values, `-2^80` (`2^20 / 2^-60` under `2^-60`) and,
    for `2^-149 / 2^-140`, `-2^119` under `2^-12` and `-2^-14` under `2^-145`, where `t / d` overflowed one
    way and `t q` flushed the other (row 13163)."""
    from dew.nn.precision import divided

    numerator, denominator = np.float32(numerator), np.float32(denominator)
    _, forward = jax.jvp(lambda d: divided(numerator, d), (denominator,), (np.float32(tangent),))
    assert float(forward) == moved
    _, pull = jax.vjp(lambda d: divided(numerator, d), denominator)
    assert float(pull(np.float32(cotangent))[0]) == pulled


def test_a_balanced_denominator_derivative_keeps_its_mixed_derivatives():
    """`2^-100 / d` at `d = 2^30` under a denominator seed `2^100`, whose tangent `-2^-60` the balanced order
    computes (PyTorch's coefficient `2^-160` flushes): its derivative in the numerator is `-2^40`, bit for
    bit, forward over forward and reverse over forward, jitted, as PyTorch's order differentiates it through
    its normal `2^-30` and `2^-60`, where the balanced order held its operands constant and gave 0 (row
    13261)."""
    from dew.nn.precision import divided

    fixed, denominator = np.float32(2.0 ** 100), np.float32(2.0 ** 30)

    def tangent(n):
        return jax.jvp(lambda d: divided(n, d), (denominator,), (fixed,))[1]

    numerator = np.float32(2.0 ** -100)
    assert float(jax.jit(tangent)(numerator)) == -(2.0 ** -60)
    assert float(jax.jit(lambda n: jax.jvp(tangent, (n,), (np.float32(1),))[1])(numerator)) == -(2.0 ** 40)
    assert float(jax.jit(jax.grad(tangent))(numerator)) == -(2.0 ** 40)


def test_a_correctly_rounded_divisions_denominator_derivative_of_a_special_is_ieees():
    """`0 / 0`'s tangent in its denominator is IEEE's NaN, both ways, not a finite value of the operands' bits
    (row 13163's review)."""
    from dew.nn.precision import divided

    zero = np.float32(0)
    assert np.isnan(float(jax.jvp(lambda d: divided(zero, d), (zero,), (np.float32(1),))[1]))
    assert np.isnan(float(jax.vjp(lambda d: divided(zero, d), zero)[1](np.float32(1))[0]))


def test_a_correctly_rounded_divisions_zero_seed_is_zero_beside_an_overflowing_coefficient():
    """Differentiating only the second of `[2^20, 1] / [2^-60, 1]` leaves the first denominator's gradient
    zero, not the NaN of `0` times an infinite `(n / d) / d` (row 13163's review)."""
    from dew.nn.precision import divided

    gradient = jax.grad(lambda d: divided(np.float32([2.0 ** 20, 1]), d)[1])(np.float32([2.0 ** -60, 1]))
    np.testing.assert_array_equal(np.asarray(gradient), np.float32([0, -1]))


def test_a_correctly_rounded_divisions_denominator_derivative_keeps_its_derivative_in_the_numerator():
    """`n / 16` at `n = 2^-126`, its quotient subnormal and its tangent in the denominator under `2^40`
    normal (`2^-94`): that tangent's derivative in the numerator is `-2^40 / 16^2 = -2^32`, bit for bit,
    forward over forward and reverse over forward, as PyTorch's order differentiates it, where the
    balanced order, holding its operands constant, gave 0 (row 13247)."""
    from dew.nn.precision import divided

    fixed, denominator = np.float32(2.0 ** 40), np.float32(16)

    def tangent(n):
        return jax.jvp(lambda d: divided(n, d), (denominator,), (fixed,))[1]

    # Jitted, as a CPU that flushes subnormal operands lowers them; a numerator seed of 2^90 and a
    # cotangent of 2^-110 too, whose derivatives PyTorch's order keeps normal (row 13247's review).
    numerator = np.float32(2.0 ** -126)
    assert float(jax.jit(tangent)(numerator)) == -(2.0 ** -94)
    for moving, expected in ((1.0, -(2.0 ** 32)), (2.0 ** 90, -(2.0 ** 122))):
        moved = jax.jit(lambda n, m=moving: jax.jvp(tangent, (n,), (np.float32(m),))[1])(numerator)
        assert float(moved) == expected, moving
    # An infinite numerator's lane, PyTorch's own: its tangent's derivative in the numerator is `-1 / d^2`
    # under a fixed seed, its constant seed adding no `0 * inf` term.
    def unit(n):
        return jax.jvp(lambda d: divided(n, d), (np.float32(1),), (np.float32(1),))[1]

    assert float(jax.jit(lambda n: jax.jvp(unit, (n,), (np.float32(1),))[1])(np.float32(np.inf))) == -1.0
    # A zero seed's tangent keeps its sign: `-0` in, the negated `+0` out, as the plain product gives.
    zero = jax.jit(lambda: jax.jvp(lambda d: divided(numerator, d), (denominator,), (np.float32(-0.0),))[1])()
    assert float(zero) == 0.0 and not np.signbit(np.asarray(zero))
    for cotangent, expected in ((1.0, -(2.0 ** 32)), (2.0 ** -110, -(2.0 ** -78))):
        pulled = jax.jit(lambda n, c=cotangent: jax.vjp(tangent, n)[1](np.float32(c))[0])(numerator)
        assert float(pulled) == expected, cotangent


def test_a_correctly_rounded_divisions_denominator_derivative_holds_its_second_order_across_the_range():
    """`2^-128 / d`'s tangent in `d` under a seed `2^-149`, `-t n / d^2`, at `d = 2^-128` (`-2^-21`): its
    derivative in `d`, `2 t n / d^3`, is `2^108` forward over forward and pulls a cotangent `2^-135` back to
    `2^-27` reverse over forward, bit for bit, jitted, where the quotient's own tangent `-2^128` overflowed
    before the seed brought it back (row 13232's (a) and (b)); and `2^-149 / d`'s tangent under `2^-149` at
    `d = 2^-149`, moved along `(2, 1)` in its numerator and denominator, is zero, its terms `-2^150` and
    `2^150` landed in one sum where each overflowed apart (its (c))."""
    from dew.nn.precision import divided

    seed = np.float32(2.0 ** -149)

    def tangent(n, d):
        return jax.jvp(lambda d: divided(n, d), (d,), (seed,))[1]

    numerator = denominator = np.float32(2.0 ** -128)
    assert float(jax.jit(tangent)(numerator, denominator)) == -(2.0 ** -21)
    def along_d(d):
        return tangent(numerator, d)

    moved = jax.jit(lambda d: jax.jvp(along_d, (d,), (np.float32(1),))[1])(denominator)
    assert float(moved) == 2.0 ** 108
    pulled = jax.jit(lambda d, c: jax.vjp(along_d, d)[1](c)[0])(denominator, np.float32(2.0 ** -135))
    assert float(pulled) == 2.0 ** -27
    cancelled = jax.jit(lambda n, d: jax.jvp(tangent, (n, d), (np.float32(2), np.float32(1)))[1])(seed, seed)
    assert float(cancelled) == 0.0


def test_a_balanced_denominator_derivative_rounds_once_at_the_largest():
    """`n / d`'s tangent in `d`, `-t n / d^2`, at `n = 4 (1.5 - a)` and `d = 1.5 2^-64` under `t = (1.5 + a) /
    4`, `a = 5 2^-14`, where PyTorch's `(n / d) / d` overflows: `(1 - a^2 / 2.25) 2^128`, below fp32's largest
    by less than half its ulp, is fp32's largest both ways, rounded once, where the significands' product
    `2.25 - a^2` rounded to `2.25` before its quotients carried it to the infinity (row 13232's (e))."""
    from dew.nn.precision import divided

    a = 5 * 2.0 ** -14
    numerator, denominator = np.float32(4 * (1.5 - a)), np.float32(1.5 * 2.0 ** -64)
    seed = np.float32((1.5 + a) / 4)
    largest = float(np.finfo(np.float32).max)
    _, forward = jax.jvp(lambda d: divided(numerator, d), (denominator,), (seed,))
    assert float(forward) == -largest
    _, pull = jax.vjp(lambda d: divided(numerator, d), denominator)
    assert float(pull(seed)[0]) == -largest
    # A zero seed's sign through the balanced order (`1 / 2^-100`'s `(n / d) / d` overflows): `-0` in, the
    # negated `+0` out, as the plain product gives it.
    _, zero = jax.jvp(lambda d: divided(np.float32(1), d), (np.float32(2.0 ** -100),), (np.float32(-0.0),))
    assert float(zero) == 0.0 and not np.signbit(np.asarray(zero))


@pytest.mark.parametrize("lowered", [0, 3], ids=["plain", "lowered"])
def test_a_subnormal_beside_a_special_divides_as_ieee_division(lowered):
    """A subnormal operand beside a zero, an infinity or a NaN gives IEEE division's result, either order
    and sign, lowered or not: `-0 / 2^-149` is -0, `2^-149 / -0` is -inf, `-2^-149 / inf` is -0, `inf /
    -2^-149` is -inf, a NaN's is NaN, where a flushing division read the subnormal as zero, 0 / 0 (row
    13163's review)."""
    from dew.nn.precision import lowered_divide

    tiny = np.float32(2.0 ** -149)
    numerator = np.float32([-0.0, tiny, -tiny, np.inf, np.nan, tiny])
    denominator = np.float32([tiny, -0.0, np.inf, -tiny, tiny, np.nan])
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = numerator / denominator
    got = np.asarray(jax.jit(lowered_divide)(numerator, denominator, np.int32(lowered)))
    np.testing.assert_array_equal(got, expected)
    signed = ~np.isnan(expected)
    np.testing.assert_array_equal(np.signbit(got[signed]), np.signbit(expected[signed]))


@pytest.mark.mesh(devices=2)
def test_a_correctly_rounded_division_keeps_an_explicit_axis_through_its_gradient():
    """A correctly rounded division of rows a mesh's Explicit data axis splits is typed as JAX's own division
    is, its result and its gradient split along that axis as its numerator is: the gradient over a constant
    divisor is the cotangent's IEEE quotient, placed as the numerator. Typed without its operands' sharding,
    the division's transpose was refused its cotangent (a JEPA step on an Explicit data axis)."""
    from dew.nn.precision import divided

    rng = np.random.default_rng(5277)
    numerator, weights = (rng.uniform(-8, 8, (8, 16)).astype(np.float32) for _ in range(2))
    mesh = jax.make_mesh((2,), ("data",), (jax.sharding.AxisType.Explicit,), devices=jax.devices()[:2])
    with jax.set_mesh(mesh):
        rows = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("data"))
        split, weighed = (jax.device_put(value, rows) for value in (numerator, weights))
        gradient = jax.jit(jax.grad(lambda x, w: jnp.sum(divided(x, 6.0) * w)))(split, weighed)
    np.testing.assert_array_equal(np.asarray(gradient), weights / np.float32(6))
    assert gradient.sharding.is_equivalent_to(rows, gradient.ndim)


HIGHEST = (jax.lax.Precision.HIGHEST, jax.lax.Precision.HIGHEST)


def assert_configured_products(precisions, vocab: int | None = None) -> None:
    """Every product at JAX's configured precision (`jax_default_matmul_precision`, ledger 2500), none
    pinned at HIGHEST, which JAX's default runs on a GPU in TF32 at 2.8 times the speed, but a float32
    vocabulary head's, over an operand `vocab` wide, which states IEEE float32
    (`dew.nn.precision.exact_float32`). A product stating its own dot algorithm (a bf16 head's) is its
    own."""
    assert precisions
    off = [(precision, dtype, shapes) for precision, dtype, shapes in precisions
           if (precision == HIGHEST) != (dtype == jnp.float32 and any(vocab in shape for shape in shapes))]
    assert not off, off


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
@pytest.mark.parametrize("precision", [None, jax.lax.Precision.HIGHEST])
def test_xla_attention_multiplies_at_jax_s_configured_precision_or_a_stated_one(dtype, precision):
    """'xla' attention multiplies at JAX's configured precision where the caller states none, float32
    queries as bf16 ones, and every product at HIGHEST where it states that, on whichever path
    computes it: at HIGHEST, or at the dot algorithm of its 16-bit operands' own exact products with fp32
    sums (jax.nn's BF16_BF16_F32 for a bf16 query's logits), which computes HIGHEST for them
    (`exact_products`)."""
    query, key, value = (part.astype(dtype) for part in
                         jax.random.normal(jax.random.key(1), (3, *BF16_QKV), jnp.float32))
    precisions = dot_precisions(lambda q, k, v: scaled_dot_product_attention(
        q, k, v, implementation="xla", precision=precision), query, key, value)
    if precision is None:
        assert_configured_products(precisions)
    else:
        assert precisions and all(stated == HIGHEST or (isinstance(stated, jax.lax.DotAlgorithmPreset)
                                                        and exact_products(stated, operands))
                                  for stated, operands, _ in precisions)


@pytest.mark.tpu(reason="a TPU flushes subnormal floats, which a CPU keeps")
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16], ids=str)
def test_softplus_keeps_its_tail_on_a_tpu(dtype):
    """Dew's softplus near x = -87 on a TPU, which flushes subnormals: `y = e^x` is a normal float there and
    half of it is not, so a series whose leading term doubled `y / (2 + y)` was zero where float64's softplus
    is a normal float (5895 of 65536 fp32 points over [-87.3, -80] on a v5e, Main's tail review); its
    leading term `y / (1 + y / 2)` is never zero there, and the softplus is on par with JAX's from float64
    (check 1)."""
    from dew.nn import precision

    def draw(seed):
        x = np.random.default_rng(seed).uniform(-87.3, -80.0, 4096).astype(np.float32)
        return (jnp.asarray(x, dtype),)

    (x,) = draw(0)
    normal = np.log1p(np.exp(np.asarray(x, np.float64))) >= float(jnp.finfo(dtype).tiny)
    assert not np.any(np.asarray(jax.jit(precision.softplus)(x))[normal] == 0)
    assert_as_exact(jax.jit(precision.softplus), jax.jit(jax.nn.softplus), draw, f"softplus's tail {dtype}",
                    seeds=8)


def test_a_routes_declaration_is_the_runs_configured_precision_where_the_call_states_none():
    """A run's configured product precision (`Numerics.matmul`, `run_precision`) is each route's declaration
    where a call states none (`dew.nn.precision.effective_precision`): attention hands a call to the
    reference path, which honours it, where whole products of its dtype do not compute the run's
    (`exact_products`: an algorithm narrowing them; a 16-bit or fp32 query at 'highest' keeps the fused
    routes, which multiply whole); a native recurrence keeps an
    fp32 product whole at 'highest' whatever the forms (`rounds_products`), the ports, whose fp32 products
    are TF32 where Triton runs them, take no fp32 call there (off a GPU they interpret, exact under any
    declaration), and the template takes none under an algorithm that narrows its
    operands, each handing the call to XLA, which computes the declaration; a dilated depthwise
    convolution's exact forms take a declaration of exact products alone, not one narrowing the operands;
    and Muon's iteration multiplies in its fast forms in bfloat16 for a 16-bit compute dtype
    (`iteration_dtype`: bf16-mixed's measured default, and 16-mixed's, whose float16 would divide a zero
    update by a zero norm) and in the compute dtype otherwise, float32 under 32-true and float64 under a
    float64 run."""
    from dew.newton_schulz import ns_operands
    from dew.nn import precision
    from dew.nn.attention import reference_only
    from dew.nn.kernels import recurrence_chunk
    from dew.nn.precision import Dtypes

    def admits(supports, dtype) -> bool:
        requirement = next(one for one in supports if one.code == "precision")
        return requirement.analysis(SimpleNamespace(dtype=np.dtype(dtype))) is None

    query = jnp.ones((1, 4, 2, 8), jnp.float32)
    ports = (recurrence_chunk.PORT_SUPPORTS, recurrence_chunk.SSD_SUPPORTS)
    # The suite's lanes configure 'highest' (lane_environment); the run here declares the default.
    with generation.run_precision(Numerics("32-true")), jax.default_matmul_precision("default"):
        assert not reference_only(query, None, None, force_fp32_for_softmax=True)
        assert precision.rounds_products() and recurrence_chunk.fast_rounding(jnp.float32)
        assert all(admits(supports, np.float32) for supports in (*ports, recurrence_chunk.TEMPLATE_SUPPORTS))
    with generation.run_precision(Numerics("32-true", matmul="highest")):
        assert not reference_only(query, None, None, force_fp32_for_softmax=True)
        assert not reference_only(query.astype(jnp.bfloat16), None, None, force_fp32_for_softmax=True)
        assert precision.effective_precision(None) == "highest"
        assert not precision.rounds_products() and not recurrence_chunk.fast_rounding(jnp.float32)
        # A 16-bit call's rounded numbers are its intermediates', mamba_ssm's and fla's, its products whole
        # at any precision: the run's fast forms take them at 'highest' too, and its accurate ones never.
        assert recurrence_chunk.fast_rounding(jnp.bfloat16)
        assert recurrence_chunk.chunk_rounding(delta=True, dtype=jnp.bfloat16)
    with generation.run_precision(Numerics("32-true", forms="accurate", matmul="default")):
        assert not recurrence_chunk.fast_rounding(jnp.bfloat16)
        # Where CUDA Triton runs the ports, their fp32 products are TF32; off one they interpret, exact under
        # any declaration (`recurrence_chunk._port_precision`).
        with generation.assumed("sm90"):
            assert not any(admits(supports, np.float32) for supports in ports)
            assert all(admits(supports, jnp.bfloat16) for supports in ports)
        assert generation.cuda_at_least(8, 0) or all(admits(supports, np.float32) for supports in ports)
        assert admits(recurrence_chunk.TEMPLATE_SUPPORTS, np.float32)
    with generation.run_precision(Numerics("32-true", matmul="TF32_TF32_F32")):
        assert reference_only(query, None, None, force_fp32_for_softmax=True)
        assert not admits(recurrence_chunk.TEMPLATE_SUPPORTS, np.float32)
    # The TPU scan and the selective template widen a 16-bit call's operands and multiply them in fp32,
    # which bf16 parts narrow.
    widening = (recurrence_chunk.TPU_SCAN_SUPPORTS, recurrence_chunk.SELECTIVE_SUPPORTS)
    with generation.run_precision(Numerics("32-true", matmul="BF16_BF16_F32")):
        assert not any(admits(supports, jnp.bfloat16) for supports in widening)
    with generation.run_precision(Numerics("32-true", matmul="highest")):
        assert all(admits(supports, jnp.bfloat16) for supports in widening)
    tf32 = jax.lax.DotAlgorithmPreset.TF32_TF32_F32
    assert precision.exact_products(None, jnp.float32)
    assert precision.exact_products(jax.lax.Precision.HIGHEST, jnp.float32)
    assert precision.exact_products(jax.lax.DotAlgorithmPreset.BF16_BF16_F32, jnp.bfloat16)
    assert not precision.exact_products(tf32, jnp.float32)
    assert not precision.exact_products(jax.lax.DotAlgorithmPreset.BF16_BF16_F32, jnp.float32)
    for numerics, dtype in ((Numerics(), jnp.bfloat16), (Numerics("16-mixed"), jnp.bfloat16),
                            (Numerics("32-true"), jnp.float32),
                            (Numerics(forms="accurate"), jnp.float32),
                            (Numerics(Dtypes(compute="float64")), jnp.float64)):
        with generation.run_precision(numerics):
            assert ns_operands(jnp.float32) == jnp.dtype(dtype), numerics


def test_a_float64_sum_widens_its_subnormal_operands_exactly():
    """`float64_sum`, Dew's wide CPU arithmetic's sum, of fp32 operands below the least normal: `2^-149 2^127`
    and `(2^-126 - 2^-149) 2^127` taken in float64 and rounded once to fp32, `2^-22` and `2 - 2^-22`, where
    widened by a cast XLA:CPU flushed them and each product was 0 (rows 8966, 9780)."""
    lhs = jnp.asarray(np.asarray([[1], [0x7FFFFF]], np.uint32).view(np.float32))
    found = float64_sum(jnp.matmul, lhs, jnp.asarray([[2.0 ** 127]], jnp.float32), dtype=jnp.float32)
    assert found.dtype == jnp.float32
    np.testing.assert_array_equal(np.asarray(found), np.float32([[2.0 ** -22], [2.0 - 2.0 ** -22]]))


def test_a_host_scalar_widens_at_its_destination():
    """`widened_exactly` of a Python integer past int32 (`2^40`) to float32 with x64 off is float32's
    `2^40`, converted at its destination, where staging it as int32 first raised (base review 279405f7f
    F2)."""
    found = widened_exactly(2 ** 40, jnp.float32)
    assert found.dtype == jnp.float32 and float(found) == 2.0 ** 40


def test_an_exact_widening_transposes_as_a_cast():
    """`jax.linear_transpose` of `widened_exactly` from bfloat16 to float32 at a float32 cotangent of 1:
    bfloat16's 1, the cotangent cast back, where the widening's select on its operand's bits took no
    transpose (base review 20ad463a7 F1)."""
    transposed = jax.linear_transpose(lambda x: widened_exactly(x, jnp.float32), jnp.bfloat16(1))
    (pulled,) = transposed(jnp.float32(1))
    assert pulled.dtype == jnp.bfloat16 and float(pulled) == 1.0


def test_an_exact_widening_is_strongly_typed():
    """`widened_exactly` of a weakly typed float32 `2^-25` to float64, added to a strong float32 1 inside
    jit, with x64 on: float64's `1 + 2^-25`, the widening's type strong as an explicit conversion's, where a
    weak float64 yielded to the strong float32 and the sum rounded to 1 (base review 7fa8fe6c2 F2)."""
    weak = jnp.asarray(2.0 ** -25)
    assert weak.weak_type and weak.dtype == jnp.float32
    with jax.enable_x64(new_val=True):
        found = jax.jit(lambda w: widened_exactly(w, jnp.float64) + jnp.float32(1.0))(weak)
    assert found.dtype == jnp.float64 and float(found) == 1.0 + 2.0 ** -25


def test_a_wide_products_cotangent_widens_exactly(monkeypatch):
    """The gradient of a wide CPU product (`accumulated`, Dew's wide arithmetic) of float32 `[[1]]` and
    `[[2^127]]` at the subnormal cotangent `2^-149` (built from its bits): `2^-22`, the cotangent widened
    from its bits into the float64 sum, where XLA:CPU's cast flushed it and the gradient was 0 (base review
    7fa8fe6c2 F3)."""
    from dew.nn.precision import WIDE_CPU_ARITHMETIC, accumulated

    monkeypatch.setenv(WIDE_CPU_ARITHMETIC, "1")
    rhs = jnp.asarray([[2.0 ** 127]], jnp.float32)
    _, pullback = jax.vjp(lambda lhs: accumulated(jnp.matmul, lhs, rhs), jnp.ones((1, 1), jnp.float32))
    (gradient,) = pullback(jnp.asarray(np.asarray([[1]], np.uint32).view(np.float32)))
    np.testing.assert_array_equal(np.asarray(gradient), np.float32([[2.0 ** -22]]))


def test_an_integer_compensated_sum_includes_a_supplied_residual():
    from dew.nn.precision import compensated_sum

    def summed(values, residual):
        return compensated_sum(values, (0,), residual=residual)

    with jax.enable_x64():
        values = np.asarray([[1, 2 ** 31 - 1], [2, -2 ** 31]], np.int32)
        residual = np.asarray([[2, 2 ** 31 - 1], [2, 3]], np.int32)
        np.testing.assert_array_equal(jax.jit(summed)(values, residual), [7, 2 ** 31 + 1])


def test_a_compensated_sum_over_axes_of_one_element_is_its_values():
    """`compensated_sum` over an axis of one element, alone or beside a longer one, and the compensated pair
    reduction under it (`summed_pairs`): the values themselves, both limbs of a pair as they are, with no
    reduction of pairs left in the program, and beside a longer axis the same sum as the reduction over that
    axis alone, bitwise, where XLA:GPU's simplifier rewrote a pair reduction over an axis of one element into
    one array's bitcast and refused its program (row 10674; the GPU's own run in test_gpu_models'
    users-process cells). An axis out of range or a pair of two shapes is refused."""
    from reference_error import equations

    from dew.nn.precision import compensated_sum, summed_pairs

    rng = np.random.default_rng(10674)
    x = jnp.asarray(rng.standard_normal((32, 1, 5)), jnp.float32)
    # Each low limb under half its high one's unit, so the pair is renormalized as it is.
    low = x * jnp.asarray(rng.uniform(-1.0, 1.0, (32, 1, 5)) * 2.0 ** -30, jnp.float32)
    found = jax.jit(lambda x: compensated_sum(x, (1,)))(x)
    np.testing.assert_array_equal(np.asarray(found), np.asarray(x[:, 0]))
    alone = jax.jit(lambda x: compensated_sum(x, (1,)))(x[:, 0])
    beside = jax.jit(lambda x: compensated_sum(x, (1, 2)))(x)
    np.testing.assert_array_equal(np.asarray(beside), np.asarray(alone))
    hi, lo = jax.jit(lambda x, low: summed_pairs((x, low), (1,)))(x, low)
    np.testing.assert_array_equal(np.asarray(hi), np.asarray(x[:, 0]))
    np.testing.assert_array_equal(np.asarray(lo), np.asarray(low[:, 0]))
    traced = jax.make_jaxpr(lambda x, low: summed_pairs((x, low), (1,)))(x, low)
    assert not [eqn for eqn in equations(traced) if eqn.primitive is jax.lax.reduce_p]
    for axes, pair in (((3,), (x, low)), ((1,), (x, low[:1]))):
        with pytest.raises(ValueError):
            summed_pairs(pair, axes)


@pytest.mark.parametrize("activation", ["silu", "sigmoid"])
def test_a_gated_norms_gate_gradient_is_a_number_where_its_exp_overflows(activation):
    """A gated norm's gate on JAX's derivative (the portable path, `norms.gated_rms_normalized`) at gates of
    -100 and -1000, where `e^-gate` overflows fp32: every gradient a number, as the one logistic's declared
    tangent gives it (`activations.GATE_ACTIVATIONS`), where JAX's derivative of the logistic's arithmetic
    made the gate's zero times infinity. Its values are the gated norm's own check 1's
    (tests/test_norm_swiglu.py)."""
    from dew.nn.norms import gated_rms_normalized

    x = jnp.asarray(np.random.default_rng(7609).standard_normal((2, 8)), jnp.float32)
    gate = jnp.asarray([[-100.0, -1000.0, -3.0, 0.5, 17.0, -100.0, 2.0, -50.0]] * 2, jnp.float32)
    scale = jnp.ones((8,), jnp.float32)

    def loss(x, gate):
        return jnp.sum(gated_rms_normalized(x, gate, scale, 1e-6, x.dtype, activation, implementation="xla"))

    grads = jax.grad(loss, argnums=(0, 1))(x, gate)
    assert all(np.all(np.isfinite(np.asarray(grad))) for grad in grads)


@pytest.mark.parametrize("gate", [17.0, 20.0, -17.0])
@pytest.mark.parametrize("forms", ["fast", "accurate"])
def test_a_kernels_logistic_slope_is_the_declared_tangents_past_its_value_rounding_to_one(gate, forms):
    """A kernel's slope of the one logistic (`precision.activation_and_slope`, the recurrence conv's
    backward) is the declared tangent's (`activations.logistic`'s, as JAX differentiates it), bit for bit,
    under either numerics: the fast forms' `s (1 - s)`, JAX's own, and under the accurate forms `s(x) s(-x)`,
    a number past zero at an fp32 gate of 17, where `s(x)` rounds to one and `s (1 - s)` makes the slope zero
    (the extreme range the accurate option holds, BIBLE §6); silu's is `s + g slope`, the product rule over
    it. Their values against float64 are the logistic's contract's (`test_silu_holds_every_order`)."""
    from dew.nn.activations import logistic
    from dew.nn.precision import activation_and_slope, logistic_value

    value = jnp.asarray([gate], jnp.float32)
    with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
        declared = jax.grad(lambda g: logistic(g)[0])(value)
        _, slope = activation_and_slope(value, "sigmoid")
        _, silu_slope = activation_and_slope(value, "silu")
    np.testing.assert_array_equal(np.asarray(slope), np.asarray(declared))
    sigmoid = logistic_value(value)
    if forms == "accurate":
        np.testing.assert_array_equal(np.asarray(slope), np.asarray(sigmoid * logistic_value(-value)))
        assert float(slope[0]) > 0
    else:
        np.testing.assert_array_equal(np.asarray(slope), np.asarray(sigmoid * (1 - sigmoid)))
    np.testing.assert_array_equal(np.asarray(silu_slope), np.asarray(sigmoid + value * slope))


def _ones(digits: int, exponent: int) -> float:
    """A float of `digits` significant bits all ones, times `2^exponent`."""
    return (2 ** digits - 1) / 2 ** (digits - 1) * 2.0 ** exponent


@pytest.mark.parametrize(("dtype", "left", "right"), [
    (jnp.float32, _ones(24, 60), _ones(24, 59) - 2.0 ** (59 - 22)),
    (jnp.float64, _ones(53, 500), _ones(53, 499) - 2.0 ** (499 - 51)),
    (jnp.float64, _ones(53, 1023), _ones(53, -1) - 2.0 ** (-1 - 51)),
    (jnp.float16, _ones(11, 15), _ones(11, -1) - 2.0 ** (-1 - 9)),
    (jnp.bfloat16, _ones(8, 60), _ones(8, 59) - 2.0 ** (59 - 6)),
    (jnp.float64, _ones(53, 511), _ones(53, 511)),
    (jnp.float16, _ones(11, 7), _ones(11, 7)),
], ids=["fp32 edge", "float64 edge", "float64 top", "float16 top", "bfloat16 edge", "float64 top product",
        "float16 top product"])
def test_an_exact_product_at_a_dtypes_edge_keeps_its_residual(dtype, left, right):
    """`precision.two_product`'s range-safe split (`bit_split`) at the top of each dtype's range, its
    operands' significands all ones (and two less): their product and its residual sum to the exact
    rational product, a product in the top binade's too.
    A Veltkamp split multiplies by `2^(p/2) + 1` first and overflows to NaN (past 2^115 in fp32, 2^996 in
    float64; base reviews 9bc4326dd F1, 1fe546a10 F1); an odd significand's truncated cut left its low parts'
    product past `p` bits, rounded (float64's 27 and 26 bits; the precision owner's review); the top binade's
    rounded cut carried past the largest float, and two cuts rounded up a product in it ((2 - 2^-52)
    2^511 squared, 255.875 squared in float16: train 1018's review F1)."""

    with jax.enable_x64(new_val=dtype == jnp.float64):
        a, b = jnp.asarray(left, dtype), jnp.asarray(right, dtype)
        product, residual = two_product(a, b, bit_split=True)
        exact = Fraction(float(a)) * Fraction(float(b))
        assert Fraction(float(product)) + Fraction(float(residual)) == exact


def test_a_raise_and_lowering_by_powers_of_two_are_ieee_from_the_bits_on_a_flushing_cpu():
    """On XLA's CPU, whose fp32 multiply flushes a subnormal operand and result (row 4023):
    `dew.nn.float_bits.raised_exactly` is `x * 2^k` and `lowered_rounded` `x * 2^-k` rounded once to nearest
    even, bitwise numpy's IEEE `ldexp`, across every binade, subnormals both ways, at shifts 0 to 300, zero
    kept zero; and `binade_of` is `floor(log2|x|)`, -1024 at zero, int32 (row 6302's finish,
    `algebra.quotient`, and an initial state's gradient)."""
    values = edge_values(np.float32)
    # The largest int32 shift among them: lowered by it every value is a zero, no exponent's sum wrapping (row
    # 11807's review: a wrapped sum made it the least normal).
    shifts = np.asarray([0, 1, 2, 23, 24, 25, 63, 64, 126, 127, 149, 150, 151, 252, 300, 2**31 - 1], np.int32)
    on_cpu = jax.devices("cpu")[0]
    x, k = (jax.device_put(each, on_cpu) for each in (values[:, None], shifts[None, :]))
    lowered = np.asarray(jax.jit(lowered_rounded)(x, k))
    rounded = np.ldexp(values[:, None], -shifts[None, :]).astype(np.float32)
    np.testing.assert_array_equal(lowered.view(np.uint32), rounded.view(np.uint32))
    raised = np.asarray(jax.jit(raised_exactly)(x, k[:, :-1]))
    assert raised.dtype == np.float32
    exact = np.ldexp(values[:, None].astype(np.float64), shifts[None, :-1])
    held = np.abs(exact) <= np.finfo(np.float32).max
    expected = exact[held].astype(np.float32)
    np.testing.assert_array_equal(raised[held].view(np.uint32), expected.view(np.uint32))
    binades = np.asarray(jax.jit(binade_of)(jax.device_put(values, on_cpu)))
    assert binades.dtype == np.int32
    nonzero = values != 0
    np.testing.assert_array_equal(binades[nonzero],
                                  np.floor(np.log2(np.abs(values[nonzero].astype(np.float64)))).astype(np.int32))
    np.testing.assert_array_equal(binades[~nonzero], -1024)
