"""Products and quotients kept in range: a value's product with others taken over their significands, each
operand divided by its binade's power of two first, the significands' product carried as a double float and
the binades' sum set back last (`balanced`), so no intermediate leaves the range where the result does not
and a normal result rounds once; a product of operands to the powers +1 and -1 entry by entry as one scaled
contraction (`ranged_product`), whose derivatives at every order are the contraction again; the correctly
rounded division's denominator derivative by it (`over_denominator`, `precision.correctly_rounded_divide`'s),
its higher orders the ranged product's; the binade a linear map's seed is normalized by (`largest_binade`);
and a special division's subnormal stand-in from its bits (`stood_in`, `finite_nonzero`)."""
from __future__ import annotations

import functools
import string
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from .derivatives import contracted, surrogate
from .float_bits import exact_power2, float_bits
from .programs import holes


def stood_in(value: jax.Array, sign: jax.Array, biased: jax.Array, fraction: jax.Array) -> jax.Array:
    """An fp32 `value`, a subnormal one (its biased field 0, its fraction not) as a one of its sign."""
    one = jax.lax.bitcast_convert_type(sign | np.int32(0x3F800000), jnp.float32)
    return jnp.where((biased == 0) & (fraction != 0), one, value)


def finite_nonzero(value: jax.Array) -> jax.Array:
    """Whether each of an IEEE float's entries is finite and not zero, read from its bits (`float_bits`), so
    a subnormal counts where a flushing CPU's comparisons read it as zero."""
    _, biased, fraction, _, _ = float_bits(value)
    return _present(value.dtype, biased, fraction)


def _present(dtype: jax.typing.DTypeLike, biased: jax.Array, fraction: jax.Array) -> jax.Array:
    """Whether a float of `dtype` whose biased exponent and fraction (`float_bits`) these are is finite and
    not zero (`finite_nonzero`)."""
    return (biased != (1 << jnp.finfo(dtype).nexp) - 1) & ((biased != 0) | (fraction != 0))


def divided_in(numerator: jax.Array, denominator: jax.typing.ArrayLike) -> jax.Array:
    """`numerator / denominator` correctly rounded (`precision.correctly_rounded_divide`) in float32, a
    subnormal operand and result included; IEEE's division in a wider format."""
    from .division import correctly_rounded_divide

    if jnp.result_type(numerator) == jnp.float32:
        return correctly_rounded_divide(numerator, denominator)
    return numerator / denominator


def normal(value: jax.Array) -> jax.Array:
    """Whether each entry is a finite value no smaller than the format's least normal."""
    return jnp.isfinite(value) & (jnp.abs(value) >= jnp.finfo(value.dtype).tiny)


def _binade(value: jax.Array) -> jax.Array:
    """`floor(log2 |value|)` from its bits (`float_bits`, a subnormal's below the least normal), 0 for a zero
    or a special value, held constant."""
    held = jax.lax.stop_gradient(value)
    return jnp.where(finite_nonzero(held), float_bits(held)[4], 0).astype(jnp.int32)


def largest_binade(value: jax.Array, axis: int = -1) -> jax.Array:
    """The binade (`floor(log2 |v|)`, `_binade`) of `value`'s largest magnitude along `axis`, kept along it
    and held constant: the power of two a map linear in `value` divides it by first and sets back last
    (`precision.power2`, exact), so its intermediates lie at the seed's significands' scale whatever its
    size (row 13232). 0 where that largest is zero, an infinity or a NaN, so such a seed is its own value and
    its arithmetic IEEE's."""
    return _binade(jnp.max(jnp.abs(value), axis=axis, keepdims=True))


def over_power(value: jax.Array, exponent: jax.Array) -> jax.Array:
    """`value / 2^exponent` for an `exponent` from the least subnormal's binade to the largest's, as two
    correctly rounded divisions by exact normal powers of two, each half the exponent, so a subnormal value
    is raised to its significand and a large one lowered, every step normal and exact."""
    first = exponent // 2
    halves = (exact_power2(first, value.dtype), exact_power2(exponent - first, value.dtype))
    return divided_in(divided_in(value, halves[0]), halves[1])


def _scaled_by(value: jax.Array, exponent: jax.Array) -> jax.Array:
    """`value * 2^exponent` for a `value` within a few binades of one: up by two exact products (infinite
    past the largest), down by a division by an exact power that keeps it normal and a last correctly
    rounded division, which rounds a subnormal result once (zero below the least)."""
    limits = jnp.finfo(value.dtype)
    up = jnp.clip(exponent, 0, 2 * (limits.maxexp - 1))
    raised = value * exact_power2(up // 2, value.dtype) * exact_power2(up - up // 2, value.dtype)
    down = jnp.clip(-exponent, 0, -limits.minexp - 4 + limits.nmant + 8)
    first = jnp.minimum(down, -limits.minexp - 4)
    lowered = divided_in(divided_in(value, exact_power2(first, value.dtype)),
                         exact_power2(down - first, value.dtype))
    return jnp.where(exponent >= 0, raised, lowered)


def balanced(value: jax.Array, multipliers: Sequence[jax.Array],
             divisors: Sequence[jax.Array], *, held: bool = False, exponent: jax.typing.ArrayLike = 0
             ) -> jax.Array:
    """`value * prod(multipliers) / prod(divisors) * 2^exponent` for finite operands, the divisors nonzero,
    linear in `value`: each operand over its binade's power of two (`over_power`, its significand in [1, 2)),
    their product and quotients taken over the significands as a double float (each product's and quotient's
    rounding kept, `precision.two_product`), in `[2^-len(divisors), 2^(1 + len(multipliers)))`, and the
    binades' sum and `exponent` (an int32 power broadcast against the result) set back last (`_scaled_by`) on
    that pair rounded once, so no intermediate leaves the range where the result does not (`2^-12 * 2^-149 /
    2^-140 / 2^-140` is `2^119`, where `2^-12 / 2^-140` overflows and `2^-12 * 2^-149` flushes) and a normal
    result is the exact one rounded once (`(1.5 + a) / 4 * 4 (1.5 - a) / (1.5 2^-64)^2` at `a = 5 2^-14` is
    fp32's largest, where the significands' rounded product `2.25` carried it to the infinity: row 13232's
    (e)); a subnormal result rounds again where it is set back. The other operands held constant, no
    derivative taken in them; JAX differentiates `value`'s rounded chain, the pair's low part held, its every
    step a product or a division by a significand or an exact power. With `held`, `value` is held constant
    too, a value no derivative is taken of (a surrogate's own value, `derivatives.surrogate`), its
    significand read from its bits as the others' are. A float64 subnormal is its value only where the
    backend keeps one."""
    from .precision import two_product

    # The other operands held constant: a derivative in them would stage this expression again at every
    # order; a caller's higher orders are its own surrogate's (`ranged_product`, row 13232). Each one's
    # significand is read from its bits (`_held_significand`), the value `over_power` divides out, so only
    # `value`, the operand the result is a map of, divides (row 12769: two correctly rounded divisions an
    # operand, 110 operations each on a CPU, most of a QKClip giant head's derivative).
    multipliers, divisors = jax.lax.stop_gradient((tuple(multipliers), tuple(divisors)))
    if held:
        high, binades = _held_significand(value)
    else:
        binades = _binade(value)
        high = over_power(value, binades)
    low = jnp.zeros_like(high)
    for multiplier in multipliers:
        significand, binade = _held_significand(multiplier)
        binades = binades + binade
        _, error = two_product(jax.lax.stop_gradient(high), significand, bit_split=True)
        low = error + low * significand
        high = high * significand
    for divisor in divisors:
        significand, binade = _held_significand(divisor)
        binades = binades - binade
        quotient = divided_in(high, significand)
        # A correctly rounded quotient's remainder is a float: the product's rounding taken back exactly.
        product, error = two_product(jax.lax.stop_gradient(quotient), significand, bit_split=True)
        low = (((jax.lax.stop_gradient(high) - product) - error) + low) / significand
        high = quotient
    # A special operand's pair is its high part alone, as IEEE's product gives it.
    low = jax.lax.stop_gradient(jnp.where(jnp.isfinite(low), low, 0))
    return _scaled_by(high + low, binades + exponent)


def _held_significand(value: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A held operand's significand `over_power(value, _binade(value))` gives, in [1, 2) with its sign, set
    in its bits (its normalized fraction under the format's own bias, `float_bits`): exactly that quotient, a
    subnormal's raised by its leading bit, with no division; a zero or a special value as it is. And its
    binade (`_binade`), both from one read of its bits."""
    held = jax.lax.stop_gradient(value)
    sign, biased, fraction, normalized, exponent = float_bits(held)
    present = _present(held.dtype, biased, fraction)
    one = jax.lax.bitcast_convert_type(jnp.ones((), held.dtype), sign.dtype)
    significand = jax.lax.bitcast_convert_type(sign | one | normalized, held.dtype)
    return jnp.where(present, significand, held), jnp.where(present, exponent, 0).astype(jnp.int32)


def _flush_safe(seed: jax.Array, coefficient: jax.Array) -> jax.Array:
    """`seed * coefficient` of held values (no derivative), a subnormal factor (either) raised by `2^64`
    through a correctly rounded division by an exact power (`divided_in`, which reads a subnormal from its
    bits) and the other lowered by as much, so a CPU flushing subnormal operands multiplies normal values:
    the value PyTorch's order computes where subnormals are kept."""
    seed, coefficient = jax.lax.stop_gradient((seed, coefficient))
    small_coefficient = finite_nonzero(coefficient) & ~normal(coefficient)
    small_seed = finite_nonzero(seed) & ~normal(seed) & ~small_coefficient
    raised, lowered = (jnp.where(small_coefficient, coefficient, jnp.where(small_seed, seed, coefficient)),
                       jnp.where(small_coefficient, seed, jnp.where(small_seed, coefficient, seed)))
    shift = jnp.where(small_coefficient | small_seed, 64, 0)
    return (lowered * exact_power2(-shift, lowered.dtype)) * divided_in(raised, exact_power2(-shift,
                                                                                         raised.dtype))


def as_plain(plain: Callable[..., jax.Array]) -> Callable:
    """A surrogate's derivative rule (`derivatives.surrogate`, its `symbolic_zeros`) that differentiates
    `plain` at every order: a range-safe value (a balanced product, a flush-safe one) differentiated as
    `plain`'s arithmetic, PyTorch's order where JAX's derivatives of it stay in range (rows 13260, 13261), or
    a ranged product (`ranged_product`) whose derivatives are its own at every order, in range wherever their
    value is (row 13232). An operand no derivative moves adds no term, so a constant beside an infinite factor
    meets no `0 * inf`."""
    from jax.custom_derivatives import SymbolicZero

    def derivative(primals, tangents, value):
        # The live tangents' mask formed once; their operands and tangents taken and refilled by it
        # (`programs.holes`), so the plain arithmetic runs on its own moved operands (row 13279).
        live = [not isinstance(tangent, SymbolicZero) for tangent in tangents]
        if not any(live):
            return jnp.zeros_like(value)
        moving, fill = holes(tuple(primals), live)
        moved, _ = holes(tuple(tangents), live, is_leaf=lambda tangent: isinstance(tangent, SymbolicZero))
        return jax.jvp(lambda *values: plain(*fill(values)), tuple(moving), tuple(moved))[1]
    return derivative


def ranged_product(operands: Sequence[jax.Array], powers: Sequence[int]) -> jax.Array:
    """`prod(operand ** power)` entry by entry, each power +1 or -1, the operands broadcast to one shape:
    one scaled contraction (`kernels.templates.scaled_contraction.contract`), each factor apart from its
    binade and the product landed once, so no intermediate leaves the range where the result does not; its
    derivative at every order, forward and reverse, is the contraction again, every term of the product rule
    in one sum landed once (`2^-149 / 2^-149`'s `+2^150` and `-2^150` cancelling to zero), no `x^2` of a
    divisor formed (row 13232)."""
    from .kernels.templates.scaled_contraction import contract

    operands = jnp.broadcast_arrays(*operands)
    return contract(_entrywise(operands[0].ndim, tuple(powers)), *operands)


@functools.cache
def _entrywise(rank: int, powers: tuple[int, ...]):
    """`ranged_product`'s form: one term, its group the operands to `powers` over one subscript of `rank`."""
    from .kernels.templates.scaled_contraction import Form

    letters = string.ascii_letters[:rank]
    return Form((letters,) * len(powers), ((1, (tuple(enumerate(powers)),)),), letters)


def _over_ranged(quotient, numerator, denominator, moving):
    """`over_denominator`'s map `t n / d^2` as a ranged product (`ranged_product`), whose derivatives it
    takes: in the seed, the numerator and the denominator, the quotient's own none, as its tangent is the
    numerator's and the denominator's, which the product takes whole (`d/dd` of `2^-149 2^-128 / d^2` at
    `d = 2^-128` is `-2^108`, where the quotient's tangent `-2^128` overflowed before the seed brought it
    back: row 13232)."""
    del quotient
    return ranged_product((moving, numerator, denominator, denominator), (1, 1, -1, -1))


def _over_exact(quotient, numerator, denominator, moving):
    """`over_denominator`'s value: PyTorch's order wherever its product is a normal value (its quotients
    subnormal or not, each rounded once as PyTorch's are), or the seed is zero beside a finite coefficient,
    valued as where subnormals are kept (`_flush_safe`); the balanced order where that product overflows or
    flushes, a zero seed beside an infinite coefficient among them (zero, not `0 * inf`)."""
    twice = divided_in(quotient, denominator)
    product = _flush_safe(moving, twice)
    special = ~(finite_nonzero(numerator) & finite_nonzero(denominator)) | ~jnp.isfinite(moving)
    torch = special | normal(product) | (~finite_nonzero(moving) & jnp.isfinite(twice))
    kept_numerator, kept_denominator = (jnp.where(torch, 1, value) for value in (numerator, denominator))
    return jnp.where(torch, jnp.where(special, moving * twice, product),
                     balanced(jnp.where(torch, 0, moving), (kept_numerator,),
                              (kept_denominator, kept_denominator), held=True))


_over_valued = contracted("test_the_precision_seams_hold_every_order")(
    surrogate(_over_exact, as_plain(_over_ranged), symbolic_zeros=True))
"""`over_denominator`'s map, valued range-safe as PyTorch's order where that is in range and differentiated
as a ranged product at every order (`_over_ranged`), held by the division's contract; built once."""


def _over_apply(residuals, moving):
    return _over_valued(*residuals, moving)


def over_denominator(tangent: jax.Array, quotient: jax.Array, numerator: jax.Array,
                     denominator: jax.Array) -> jax.Array:
    """The size of `n / d`'s tangent in its denominator, `t n / d^2`, a linear map of `t` that is its own
    transpose (`generation.linear_map`, so reverse mode evaluates it alike): `t (q / d)` of the division's
    quotient `q` as PyTorch's backward divides, each quotient rounded once, wherever that product is a
    normal value or `t` is zero, or an operand is special (a zero, an infinity, a NaN: IEEE's result);
    else, where PyTorch's product overflows or flushes, `balanced(t, (n,), (d, d))` (2^20 / 2^-60 under
    2^-60 is 2^80; 4 / 2^-128 under 2^-149 is 2^109; 2^-149 / 2^-140 under 2^-12 is 2^119 and pulls 2^-145
    back to 2^-14; 2^-100 / 2^30 under 2^100 is 2^-60; a zero seed is zero beside an infinite `q / d`: the
    2026-11-26 audit and its review). Its contract: every first derivative (the tangent and its pullback)
    finite and exact where PyTorch's is a normal value, as PyTorch's order rounds it, and across fp32's
    range where PyTorch's overflows or flushes; every higher order the ranged product's (`_over_ranged`), its
    tangent one jvp of the map in its seed and its operands together (`traced_tangent`), so a term past the
    range forms nowhere its sum does not lie (row 13232: `d/dd` of `2^-128 / d`'s tangent at `d = 2^-128`
    under `2^-149` is `2^108`, a cotangent `2^-135` pulled back through it `2^-27`, and `2^-149 / 2^-149`'s
    tangent along `(2, 1)` cancels to zero), the derivative in the numerator kept (`2^-126 / 16` under
    `2^40`, differentiated in its numerator, is `2^32`, row 13247; `2^-100 / 2^30` under `2^100`, `2^40`, row
    13261)."""
    from .kernels.generation import linear_map

    return linear_map(_over_apply, _over_apply, (quotient, numerator, denominator), tangent,
                      traced_tangent=True)
