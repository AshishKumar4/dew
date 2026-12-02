"""The aligned sum of exact products and its cotangents.

`aligned_sum` returns the exact sum of its terms' exact products, rounded once to nearest, ties to even. Its
tangent and transpose are formed as its value is. `aligned_cotangents` returns the cotangents its transpose
gives each factor, for a backward that takes no autodiff. Both run integer arithmetic on the factors' bits
(`dew.nn.float_bits`), so a Pallas TPU kernel forms them in place. Their compensated form (`compensated`)
sums the same products aligned in the float, every rounding carried apart and added back once (Dot2): a
sampler's step at a few operations a term, where the exact digits cost it 75 times its time."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.lib.array_utils import normalize_axis_tuple

from dew.nn.derivatives import Protected, contracted, declared_tangent
from dew.nn.float_bits import (
    cast_back,
    exact_power2,
    float_bits,
    split_bits,
    two_factor_reach,
    widened_exactly,
)
from dew.nn.precision import power2, two_product, two_sum

Powers = Sequence[jax.Array | None] | None
"""Each term's power of two (`aligned_sum`'s `powers`): an int32 array a term, broadcasting as its product
does, or None for none; None for every term none."""


def aligned_sum(terms: Sequence[Sequence[jax.Array]], axis: int | tuple[int, ...] | None = None, *,
                pooled: tuple[str, ...] = (), powers: Powers = None, compensated: bool = False) -> jax.Array:
    """The sum of `terms` in float32 or float64 (their widest, at least float32), each the broadcast product
    of its factors, summed over `axis` of each product too where given (kept): the exact sum of the exact
    products, rounded once to nearest, ties to even (`_exact_sum`), so a sum in range is its value though its
    terms leave float32's range and cancel: entry writes of keys of +-2^60 and values of 2^-20 under a weight
    of 2^100, each term 2^140 and their sum zero, where summed as formed it was inf - inf, NaN (base review
    ead11c83a F1), and no order of terms that cancel drops a smaller one, as floats summed did, each sum
    rounding (base reviews 224fcf53a to af2cca564, row 8757). A product a term at a time (`twice_scaled`)
    holds each term's range, not a sum's. Its tangent is its terms' own, each factor's direction times its
    term's other factors, and each factor's gradient the cotangent times its terms' other factors, each summed
    aligned as its value is (`_aligned_directions`): its bits carry none, so differentiated as formed every
    factor's was zero, and summed plainly a cancelling entry write's terms of 2^160 were inf - inf (row 8501).
    A factor several terms share (one array: an entry write's weight) is one factor, its gradient one aligned
    sum over them. Elementwise and over a 2-D array's axes, so a Pallas TPU kernel forms it in place. At most
    `2^31 - 1` products a value in float32 (`2^63 - 1` in float64), else a ValueError (row 8757).

    `pooled` names manual mesh axes its terms' products are summed over too, where they vary over them and
    the sum does not (a replicated weight's cotangent beside split rows in a checked `shard_map`).
    `powers` (`Powers`) scales each term's product by `2^p` exactly, read into its binade, never formed as a
    float: a weight carried as two floats and their power past the float's range (a solved sampler step's,
    `dew.sampling.solvers.common`), each part a term sharing the power; held within twice the format's span
    of binades, past which no product in range is changed.
    `compensated`, the sum and its derivatives at every order are formed in the compensated form: each
    product formed from its factors' bits as its significands' product (`two_product`, exact for two
    factors) under the binade their exponents sum to, the products aligned to the largest binade among them
    less their count's headroom, so no product or partial sum leaves the range where the sum does not,
    summed in the float with every rounding carried apart and added back once (Ogita, Rump and Oishi's
    Dot2): its error at most `u |s| + gamma_2n^2 sum |products|` (`u` the unit roundoff,
    `gamma_k = k u / (1 - k u)`, `n` the products), and a pooled sum's devices' partials each rounded once
    more; values more than its span below the largest summed on a level of their own (`_leveled`), and
    those twice past it lost. A solved sampler's step and its derivatives take it: the exact digits ran
    test_samplers' last shard 916 s against 12 s (UB-6), and its derivatives' 70 to 390 s a shard against
    11 to 21 s; its products exact, a pullback's target-time tangent that cancels reads -3 2^-24 as the
    exact digits do (train 1538's F1: each product rounded first read -2^-22)."""
    return _aligned_terms(terms, ((axis, None),) * len(terms), tuple(pooled), powers=powers,
                          compensated=compensated)


def aligned_segment_sum(terms: Sequence[Sequence[jax.Array]], segments: jax.Array | None, count: int,
                        axes: tuple[str, ...] = ()) -> jax.Array:
    """`aligned_sum`'s exact sum of `terms`' products, each product's rows (its first axis) summed into the
    row `segments` names among `count` (int32, one a row: a gather's table, its transpose summing each route
    into its token; each row its own, placed as it is, where None), then over the manual axes `axes` names
    where its products vary over them (each
    device's routes of a token every device holds), rounded once to nearest, ties to even: routes of +-2^140
    from two devices sum to 0 beside a 2^-38 one, which no order of floats summed keeps. Its value alone: a
    caller declares its derivative. Every device of `axes` walks the same digits, their bounds agreed
    (`_levels`), as each digit's sum is a collective over them."""
    _, flat, shape, spec, _ = _laid_out(terms, ((None, None),) * len(terms))
    return _exact_sum(_regrouped(shape, flat), spec, flat[0].dtype, segments=(segments, count, tuple(axes)))


def _segmented(segments: jax.Array | None, count: int, axes: tuple[str, ...]) -> Callable:
    """`_reduction`'s counterpart for `aligned_segment_sum`: a term's rows scatter-added into `count`
    segments by `segments` (each row its own where None, the term then reduced over its own axes and laid as
    `_reduction` reduces it: a factor's cotangent's terms, `_factor_cotangents`), then summed over each of
    `axes` its sums vary over (each device's sum alone where every device holds the same), and the most
    products one sum holds."""
    from dew.nn.sharding import varying_like

    devices = math.prod(jax.lax.axis_size(axis) for axis in axes)

    def reduction(shape: tuple[int, ...], axis, laid) -> tuple[Callable, int]:
        own, extent = _reduction(shape, axis, laid) if segments is None else (None, shape[0])

        def reduced(x: jax.Array, op: Callable = jnp.sum, **options) -> jax.Array:
            assert op is jnp.sum, "a segment's digits are summed"
            x = jnp.asarray(x, options.get("dtype", jnp.asarray(x).dtype))
            x = jnp.broadcast_to(x, shape)
            if own is not None:
                summed = own(x, op, **options)
            else:
                zeros = varying_like(jnp.zeros((count, *shape[1:]), x.dtype), x, segments)
                summed = zeros.at[segments].add(x)
            over = tuple(axis for axis in axes if axis in jax.typeof(summed).mat.varying)
            return jax.lax.psum(summed, over) if over else summed

        return reduced, extent * devices

    return reduction


def _aligned_terms(terms: Sequence[Sequence[jax.Array]], spec: tuple, pooled: tuple[str, ...] = (),
                   varies: tuple[str, ...] = (), *, powers: Powers = None, compensated: bool = False
                   ) -> jax.Array:
    """`aligned_sum` of `terms`, each product summed over its `spec` entry's axis (kept) and, where it gives
    `(held, shape)`, broadcast to `held` and reshaped to `shape` (a gradient's term in its factor's); with
    `pooled` manual axes, its digits summed over them too before its one rounding (`_segmented`'s axes: a
    replicated factor's cotangent, `_factor_cotangents`); with `varies` manual axes, the sum made to vary over
    them as well (a split factor's cotangent of terms that do not vary there). Every order differentiates it
    by its declared rule (`_aligned_tangent`), the pooled sum's and the varied one's among them, so a
    transpose pools exact products before its one rounding (trains 1470 and 1473's reviews: a pooled sum
    taken bare had no tangent; a cast to vary outside the rule transposed to a float `psum` that
    overflowed). `powers` and `compensated` as `aligned_sum` takes them."""
    _, flat, shape, spec, exponents = _laid_out(terms, spec, powers)
    from dew.nn.kernels.launches import interpreting

    # A compiled kernel's body bare, as Mosaic lowers no symbolic zeros' rule; an interpreted one declared.
    return (_aligned_value if interpreting() is False else _aligned)(shape, spec, pooled, varies, compensated,
                                                                       exponents, *flat)


def _laid_out(terms: Sequence[Sequence[jax.Array]], spec: tuple, powers: Powers = None
              ) -> tuple[list, list, tuple, tuple, tuple[int | None, ...]]:
    """`terms`' distinct factors (one array several terms share, by identity, once, in order of first
    appearance) as given, and as widened exactly to their sum's type followed by their distinct `powers`
    (int32), each term's factors' places among them, `spec` with each term's axes normalized, and each term's
    power's place among them (None for none): what `aligned_sum` and its transpose read."""
    dtype = jnp.result_type(jnp.float32, *(factor for term in terms for factor in term))
    originals = []
    # Each factor once, by identity: a shared factor's gradient sums its terms' together, aligned.
    factors, places, shape = [], {}, []
    for term in terms:
        indices = []
        for factor in term:
            if id(factor) not in places:
                places[id(factor)] = len(factors)
                originals.append(factor)
                # Its tangent the cast's, a subnormal kept where XLA:CPU's cast flushes it (row 8966).
                factors.append(widened_exactly(factor, dtype))
            indices.append(places[id(factor)])
        shape.append(tuple(indices))
    # Each power once, by identity, after the factors: a weight's two parts share one.
    held, exponents, at = [], [], {}
    for power in (powers or [None] * len(terms)):
        if power is not None and id(power) not in at:
            at[id(power)] = len(factors) + len(held)
            held.append(jnp.asarray(power, jnp.int32))
        exponents.append(None if power is None else at[id(power)])
    # Each term's axes checked and made one sorted tuple of nonnegative axes once, as numpy normalizes them
    # (an AxisError, a ValueError, for one out of range or repeated), for its value and transpose alike
    # (rows 8837, 8974).
    ranks = [max(*map(np.ndim, term), 0 if power is None else np.ndim(power))
             for term, power in zip(terms, powers or [None] * len(terms), strict=True)]
    spec = tuple((axis if axis is None else _normalized_axes(axis, rank), laid)
                 for rank, (axis, laid) in zip(ranks, spec, strict=True))
    return originals, factors + held, tuple(shape), spec, tuple(exponents)


def _normalized_axes(axis: int | Sequence[int], rank: int) -> tuple[int, ...]:
    """`axis` of a term of `rank` as numpy normalizes it (`normalize_axis_tuple`), sorted: a ValueError for
    one out of range or repeated, an axis past a C int's range one too, where numpy's conversion of it
    raised an OverflowError (row 9086)."""
    try:
        return tuple(sorted(normalize_axis_tuple(axis, rank)))
    except OverflowError as error:
        raise ValueError(f"axis {axis} is out of bounds for a term of rank {rank}") from error


def _regrouped(shape: tuple[tuple[int, ...], ...], flat: Sequence[jax.Array]) -> list[tuple[jax.Array, ...]]:
    """`aligned_sum`'s terms from its factors, `shape` each term's factors' places among them."""
    return [tuple(flat[at] for at in term) for term in shape]


def _powered(exponents: tuple[int | None, ...], flat: Sequence[jax.Array]) -> list[jax.Array | None] | None:
    """Each term's power from its place among `flat` (`_laid_out`), None for none; None where no term has
    one."""
    if all(place is None for place in exponents):
        return None
    return [None if place is None else flat[place] for place in exponents]


def _aligned_value(shape: tuple[tuple[int, ...], ...], spec: tuple, pooled: tuple[str, ...],
                   varies: tuple[str, ...], compensated: bool, exponents: tuple[int | None, ...],
                   *flat: jax.Array) -> jax.Array:
    """`_aligned_terms` of its terms' factors in a row (`_regrouped`) under their powers (`_powered`), summed
    exactly (`_exact_sum`) or, `compensated`, in its compensated form (`_compensated_sum`), over the `pooled`
    manual axes too where any are given (each term reduced as its own, `_segmented`), and made to vary over
    the `varies` ones."""
    terms, powers, dtype = _regrouped(shape, flat), _powered(exponents, flat), flat[0].dtype
    if compensated:
        summed = _compensated_sum(terms, spec, dtype, pooled, powers)
    else:
        summed = _exact_sum(terms, spec, dtype, segments=(None, 0, pooled) if pooled else None, powers=powers)
    return jax.lax.pcast(summed, varies, to="varying") if varies else summed


class _Product(NamedTuple):
    """A term's product, exactly (`_product`): its limbs, its lowest bit's place, its sign and IEEE class."""

    limbs: tuple[jax.Array, ...]
    place: jax.Array
    negative: jax.Array
    nan: jax.Array
    infinite: jax.Array
    zero: jax.Array


class _Classes(NamedTuple):
    """A term's product's sign and IEEE class (`_classes`): NaN, an infinity, zero."""

    negative: jax.Array
    nan: jax.Array
    infinite: jax.Array
    zero: jax.Array


def _classes(read: Sequence[tuple[jax.Array, ...]], limits) -> _Classes:
    """The sign and class of a product of factors read as `float_bits` reads them: NaN where a factor is one
    or an infinity meets a zero, as IEEE's, no finite factors' rounded product (`2^-75 2^-75` zero) meeting
    the infinity (row 8757)."""
    top = 2 * limits.maxexp - 1
    special = [biased == top for _, biased, *_ in read]
    zeros = [(biased == 0) & (fraction == 0) for _, biased, fraction, *_ in read]
    nan, infinite, zero = (functools.reduce(jnp.logical_or, flags) for flags in (
        [out & (fraction != 0) for out, (_, _, fraction, *_) in zip(special, read, strict=True)],
        [out & (fraction == 0) for out, (_, _, fraction, *_) in zip(special, read, strict=True)], zeros))
    negative = functools.reduce(jnp.logical_xor, [sign != 0 for sign, _, _, _, _ in read])
    return _Classes(negative, nan | (infinite & zero), infinite, zero)


def _power_reach(limits, factors: int) -> int:
    """The most a power (`aligned_sum`'s `powers`) moves a product of `factors` factors, either way: the
    format's span of binades, its subnormals' among them, once a factor and once more, past which no product
    in range is changed."""
    return (factors + 1) * (limits.maxexp - limits.minexp + limits.nmant)


def _product(term: Sequence[jax.Array], ints, power: jax.Array | None = None) -> _Product:
    """`term`'s product (`_Product`), exactly, from its factors' bits, times `2^power` where given (held
    within `_power_reach`): each significand two digits of half its bits, convolved and carried a factor at a
    time (`k` factors `k` limbs); its class `_classes`'."""
    limits = jnp.finfo(term[0].dtype)
    half = split_bits(term[0].dtype)[2]
    low = (1 << half) - 1
    read = [float_bits(factor) for factor in term]
    negative, nan, infinite, zero = _classes(read, limits)
    special = [biased == 2 * limits.maxexp - 1 for _, biased, *_ in read]
    zeros = [(biased == 0) & (fraction == 0) for _, biased, fraction, *_ in read]
    place = functools.reduce(jnp.add, [(exponent - limits.nmant).astype(ints) for *_, exponent in read])
    if power is not None:
        reach = _power_reach(limits, len(term))
        place = place + jnp.clip(power, -reach, reach).astype(ints)
    digits: list[jax.Array] = []
    for (_, _, _, normalized, _), out, nothing in zip(read, special, zeros, strict=True):
        mantissa = jnp.where(out | nothing, 0, normalized | (1 << limits.nmant)).astype(ints)
        pair = (mantissa & low, mantissa >> half)
        if not digits:
            digits = list(pair)
            continue
        sums: list = [0] * (len(digits) + 1)
        for at, digit in enumerate(digits):
            for by, other in enumerate(pair):
                sums[at + by] = sums[at + by] + digit * other
        digits, carry = [], 0
        for total in sums:
            total = total + carry
            digits.append(total & low)
            carry = total >> half
        digits.append(jnp.asarray(carry, ints))
    limbs = tuple(digits[at] | (digits[at + 1] << half) for at in range(0, len(digits), 2))
    shape = jnp.broadcast_shapes(*(np.shape(limb) for limb in limbs), np.shape(place), np.shape(negative))
    return _Product(tuple(jnp.broadcast_to(limb, shape) for limb in limbs), jnp.broadcast_to(place, shape),
                    *(jnp.broadcast_to(marks, shape) for marks in (negative, nan, infinite, zero)))


def _reduction(shape: tuple[int, ...], axis, laid) -> tuple[Callable, int]:
    """A term's reduction over its axes one at a time (Mosaic TPU x64, 8807) and laid, and its count."""
    axes = axis or ()

    def reduced(x: jax.Array, op: Callable = jnp.sum, **options) -> jax.Array:
        for a in axes:
            x = op(x, axis=a, keepdims=True, **options)
        return x if laid is None else jnp.broadcast_to(x, laid[0]).reshape(laid[1])

    return reduced, math.prod(shape[a] for a in axes)


def _packed(terms, spec) -> tuple[list, list]:
    """`terms` and their `spec` with every two or more terms of one factor alike in type (shape, dtype,
    placement, variation) and summed over no axis stacked as one term summed over the axis they are stacked
    on, kept off (its `laid` the term's own shape): the same exact sum, whose digits `_exact_sum` then forms
    once for each stack where it formed them once a term (a softmax tangent's six limbs, theme 89). A term
    with an axis, a laid one or a product stays as it was."""
    alike: dict = {}
    for index, (term, (axis, laid)) in enumerate(zip(terms, spec, strict=True)):
        if len(term) == 1 and axis is None and laid is None:
            alike.setdefault(jax.typeof(term[0]), []).append(index)
    stacks = [indices for indices in alike.values() if len(indices) > 1]
    if not stacks:
        return list(terms), list(spec)
    stacked = {indices[0]: indices for indices in stacks}
    taken = {index for indices in stacks for index in indices}
    packed_terms, packed_spec = [], []
    for index, (term, entry) in enumerate(zip(terms, spec, strict=True)):
        if index in stacked:
            factors = [terms[at][0] for at in stacked[index]]
            shape = factors[0].shape
            packed_terms.append((jnp.stack(factors),))
            packed_spec.append(((0,), ((1, *shape), shape)))
        elif index not in taken:
            packed_terms.append(term)
            packed_spec.append(entry)
    return packed_terms, packed_spec


class _Specials(NamedTuple):
    """What a sum's IEEE result reads beside its finite value (`_finished`): whether any product is NaN, a
    positive infinity, a negative one, and whether any is no negative zero (`live`: a sum of negative zeros
    alone is -0)."""

    nan: jax.Array | bool = False
    positive: jax.Array | bool = False
    negative: jax.Array | bool = False
    live: jax.Array | bool = False

    def taking(self, classes: _Classes, reduced: Callable, ints) -> _Specials:
        """These, a term's products of `classes` taken too, each summed over the term's axes (`reduced`)."""
        # Sum in `ints` (not `jnp.any`, float64 under Mosaic TPU x64, 8807); negative zeros alone stay -0.
        flags = (classes.nan, classes.infinite & ~classes.negative, classes.infinite & classes.negative,
                 ~(classes.zero & classes.negative))
        return _Specials(*(held | (reduced(marks.astype(ints), jnp.sum, dtype=ints) != 0)
                           for held, marks in zip(self, flags, strict=True)))

    def finished(self, value: jax.Array, dtype) -> jax.Array:
        """`value`, a sum's finite value, as IEEE reads the sum: NaN, an infinity or -0 where these state."""
        value = jnp.where(self.live, value, -jnp.zeros_like(value))
        special = jnp.where(self.positive, jnp.asarray(jnp.inf, dtype), jnp.asarray(-jnp.inf, dtype))
        special = jnp.where(self.nan | (self.positive & self.negative), jnp.asarray(jnp.nan, dtype), special)
        return jnp.where(self.nan | self.positive | self.negative, special, value).astype(dtype)


def _exact_sum(terms, spec, dtype, segments: tuple | None = None, powers: Powers = None) -> jax.Array:
    """The sum `_aligned_terms` states, exact: every product exact (`_product`, under its power where given),
    summed as whole digits and rounded once to nearest, ties to even (`_nearest`); IEEE's non-finite sums and
    signed zeros (`_Specials`, row 8757). With `segments` (`aligned_segment_sum`'s table, count and axes),
    each product's rows summed into theirs (`_segmented`); without, and outside a kernel's body (whose
    lowering stacks no arrays), terms of one factor alike and of no power stacked as one (`_packed`)."""
    from dew.nn.kernels.launches import interpreting

    if segments is None and powers is None and interpreting() is None:
        terms, spec = _packed(terms, spec)
    reduction = _reduction if segments is None else _segmented(*segments)
    axes = () if segments is None else segments[2]
    limits = jnp.finfo(dtype)
    ints = jnp.dtype(f"int{limits.bits}")
    factors = max(map(len, terms))
    parts, specials, held = [], _Specials(), False
    for term, power, (axis, laid) in zip(terms, powers or [None] * len(terms), spec, strict=True):
        product = _product(term, ints, power)
        reduced, extent = reduction(product.place.shape, axis, laid)
        parts.append((product, reduced, extent))
        specials = specials.taking(_Classes(product.negative, product.nan, product.infinite, product.zero),
                                   reduced, ints)
        if segments is not None:
            # Whether a segment holds any product: one that holds none sums to +0, as an empty sum does.
            held = held | (reduced(jnp.ones(product.place.shape, ints), jnp.sum, dtype=ints) != 0)
    count = sum(extent for _, _, extent in parts)
    live = True if not count else specials.live
    if segments is not None:
        live = live | ~held
    # The widest digit whose one term's sum `widest (2^w - 1)` the integers hold, its quotient carried apart
    # as it adds (`_nearest`, row 8757).
    widest, most = max(extent for _, _, extent in parts), (1 << (limits.bits - 1)) - 1
    digit = max([0] + [w for w in range(1, limits.bits - 1) if widest * ((1 << w) - 1) <= most])
    if digit < 1 or count > most:  # A level's carry lies in [-count, count - 1] (row 8757).
        raise ValueError(f"an aligned sum of {count} products a value, past its cap of {most}")
    # A power moves its products' places by at most its reach (`_power_reach`), the digits walked with it.
    reach = 0 if powers is None else _power_reach(limits, factors)
    lowest = factors * (limits.minexp - 2 * limits.nmant) - reach
    highest = factors * (limits.maxexp + 1) + count.bit_length() + 2 + reach
    levels = -(-(highest - lowest) // digit)
    exact = _nearest(parts, lowest, digit, levels, limits, axes)
    return specials._replace(live=live).finished(exact, dtype)


_NO_BINADE = jnp.iinfo(jnp.int32).min // 2
"""The binade a zero product stands under (`_compensated_sum`): below every product's, so none is scaled by
it."""


def _headroom(count: int, dtype) -> int:
    """The binade a compensated sum of `count` values aligns its largest to (`_compensated_sum`): below the
    format's top by its count's bits and one more, so no partial sum of them, each under one, passes it."""
    return int(jnp.finfo(dtype).maxexp) - 2 - max(count - 1, 0).bit_length()


def _binade(x: jax.Array) -> jax.Array:
    """The binade `x` is a significand in [1/2, 1) under (`float_bits`), `_NO_BINADE` for zero."""
    _, _, _, _, exponent = float_bits(x)
    return jnp.where(x == 0, _NO_BINADE, exponent + 1).astype(jnp.int32)


def _scales(keep: jax.Array, by: jax.Array, dtype) -> tuple[jax.Array, jax.Array]:
    """The two factors that scale a finite value by `2^by` where `keep`, and to zero elsewhere (`_scaled`):
    two powers of two each among the normal exponents, for a `by` within twice them whose scaled value is
    normal as the value is (a level's values, `_leveled`), so neither product leaves the range. Plain
    multiplies, no branch of `power2`'s, whose per-value cases made a sampler step's program many times its
    size."""
    held = jnp.where(keep, by, 0)
    half = held // 2
    return jnp.where(keep, exact_power2(half, dtype), 0), exact_power2(held - half, dtype)


def _scaled(x: jax.Array, scales: tuple[jax.Array, jax.Array]) -> jax.Array:
    """`x` scaled by `scales` (`_scales`), one factor then the other."""
    return x * scales[0] * scales[1]


def _significands(term: Sequence[jax.Array], power: jax.Array | None, dtype
                  ) -> tuple[jax.Array, jax.Array, jax.Array, _Classes]:
    """`term`'s product as its factors' significands' product, `(high, low)` (`two_product`: exact for two
    factors, a further factor's rounding carried in `low`, the pair brought back to [1/2, 1) after each so
    many factors underflow none of it), its magnitude in [1/4, 1) or zero, the binade its factors' exponents
    and `power` sum to (int32, `_NO_BINADE` where it is zero), and its class (`_classes`), all of the
    product's shape: read from the factors' bits (`float_bits`), so a subnormal factor keeps its digits
    where a process flushes it, and no factor's range bounds the product's."""
    limits = jnp.finfo(dtype)
    read = [float_bits(factor) for factor in term]
    classes = _classes(read, limits)
    # Each significand in [1/2, 1): its biased exponent one below the bias, its fraction normalized.
    halved = (limits.maxexp - 2) << limits.nmant
    significands = [jax.lax.bitcast_convert_type(sign | halved | normalized, dtype)
                    for sign, _, _, normalized, _ in read]
    binade = functools.reduce(jnp.add, [(exponent + 1).astype(jnp.int32) for *_, exponent in read])
    if power is not None:
        reach = _power_reach(limits, len(term))
        binade = binade + jnp.clip(power, -reach, reach).astype(jnp.int32)
    high, low = significands[0], jnp.zeros_like(significands[0])
    for at, factor in enumerate(significands[1:]):
        if at:
            # Back to [1/2, 1), its binade carried, before the next factor halves it again.
            moved = jnp.where(high == 0, 0, _binade(high))
            high, low = high * exact_power2(-moved, dtype), low * exact_power2(-moved, dtype)
            binade = binade + moved
        high, dropped = two_product(high, factor, bit_split=True)
        low = low * factor + dropped
    shape = jnp.broadcast_shapes(jnp.shape(high), jnp.shape(binade))
    classes = _Classes(*(jnp.broadcast_to(marks, shape) for marks in classes))
    out = classes.zero | classes.nan | classes.infinite
    high, low = (jnp.broadcast_to(jnp.where(out, 0, part), shape) for part in (high, low))
    return high, low, jnp.where(high == 0, _NO_BINADE, jnp.broadcast_to(binade, shape)), classes


def _two_summed(values: jax.Array, errors: jax.Array, axes: tuple[int, ...]) -> tuple[jax.Array, jax.Array]:
    """`values` summed over `axes` (kept), each addition's rounding (`two_sum`) carried with `errors` summed
    plainly beside: one reduction of the pairs (`jax.lax.reduce`), so XLA reduces a split axis shard by
    shard, as slicing it in halves could not (an Explicit axis splits no odd half); zero where `axes` hold
    none. Its pairs' combination is not associative, so the order XLA takes moves the result within the
    compensated bound (`aligned_sum`), which holds for any order, each addition's rounding carried."""
    def added(left, right):
        value, dropped = two_sum(left[0], right[0])
        return value, left[1] + right[1] + dropped

    zero = jnp.zeros((), values.dtype)
    summed, carried = jax.lax.reduce((values, errors), (zero, zero), added, tuple(axes))
    return jnp.expand_dims(summed, tuple(axes)), jnp.expand_dims(carried, tuple(axes))


def _laid(x: jax.Array, laid) -> jax.Array:
    """A term's reduced value laid out as its spec entry states (`_reduction`'s `laid`)."""
    return x if laid is None else jnp.broadcast_to(x, laid[0]).reshape(laid[1])


def _span(count: int, dtype) -> int:
    """How many binades below a compensated sum's largest a value of it is summed under that largest
    (`_leveled`): as many as its headroom (`_headroom`) leaves above the least normal and twice its digits
    and their two leading bits, so the value, its low part and its roundings stay normal where a backend
    flushes subnormals."""
    limits = jnp.finfo(dtype)
    return _headroom(count, dtype) - int(limits.minexp) - 2 * (int(limits.nmant) + 1)


def _leveled(tops: Sequence[jax.Array], count: int, dtype,
             largest: Callable[[Sequence[jax.Array]], jax.Array]
             ) -> tuple[tuple[jax.Array, list[jax.Array]], tuple[jax.Array, list[jax.Array]]]:
    """The two levels a compensated sum of `count` values whose binades are `tops` sums apart, the largest of
    them as `largest` reduces them (over a term's axes, `_partial`; across terms, `_compensated_sum`): each
    level's binade to align to, its largest less `count`'s headroom (`_headroom`), and which of `tops` it
    sums, those within `_span` of the largest and those below within the span of their own largest: summed
    under the largest, these flush (the least normal beside cancelling products of 2^127, train 1490's
    P-F1). A value more than twice the span below the largest is lost; a zero is summed on neither."""
    span, room = _span(count, dtype), _headroom(count, dtype)
    top = largest(tops)
    near = [(each >= top - span) & (each > _NO_BINADE) for each in tops]
    below = largest([jnp.where(keep, _NO_BINADE, each) for keep, each in zip(near, tops, strict=True)])
    far = [~keep & (each >= below - span) & (each > _NO_BINADE)
           for keep, each in zip(near, tops, strict=True)]
    return (top - room, near), (below - room, far)


def _partial(high: jax.Array, low: jax.Array, binade: jax.Array, axis, laid
             ) -> list[tuple[jax.Array, jax.Array, jax.Array]]:
    """One term's products (`_significands`) summed over its `axis` (kept) and laid out, as values, their
    roundings and the binade both are under: on each of two levels, as `_leveled` parts them, the products
    aligned to their level's largest binade less their count's headroom, the near level summed with every
    rounding carried (`_two_summed`), the level below plainly: it reads only where the level above cancels,
    its rounding below the bound's (`aligned_sum`); a term of no axis its products as they are."""
    if not axis:
        return [(_laid(high, laid), _laid(low, laid), _laid(binade, laid))]
    count = 2 * math.prod(np.shape(high)[a] for a in axis)

    def largest(tops):
        return jnp.max(tops[0], axis=axis, keepdims=True, initial=_NO_BINADE)

    (shift, [near]), (beneath, [far]) = _leveled([binade], count, high.dtype, largest)
    scales = _scales(near, binade - shift, high.dtype)
    summed, dropped = _two_summed(_scaled(high, scales), _scaled(low, scales), tuple(axis))
    scales = _scales(far, binade - beneath, high.dtype)
    below = jnp.sum(_scaled(high, scales) + _scaled(low, scales), axis=axis, keepdims=True)
    return [(_laid(summed, laid), _laid(dropped, laid), _laid(shift, laid)),
            (_laid(below, laid), _laid(jnp.zeros_like(below), laid), _laid(beneath, laid))]


def _written_scaled(x: jax.Array, k: jax.Array, residual: jax.Array) -> jax.Array:
    """`x 2^k`, `x` a value whose rounding left `residual` (below half its last place), rounded once to
    nearest, ties to even: by `power2` where the result is normal, and written from its bits where it falls
    below the least normal, which a backend that flushes subnormals would make zero, a tie there broken by
    `residual`'s sign (`aligned_sum`'s bound holds down to the least subnormal, an absolute error of half
    of it beside its relative one)."""
    limits = jnp.finfo(x.dtype)
    uints = jnp.dtype(f"uint{limits.bits}")
    sign, _, _, normalized, exponent = float_bits(x)
    # The significand whole, its leading bit set, and how far right the subnormal it makes sits.
    whole = (normalized | (1 << limits.nmant)).astype(uints)
    shift = jnp.clip(limits.minexp - (exponent + k), 1, limits.nmant + 2).astype(uints)
    kept = whole >> shift
    rest = whole & ((jnp.ones((), uints) << shift) - 1)
    half = jnp.ones((), uints) << (shift - 1)
    # A tie is none where the residual leans off it, away from zero or toward it.
    toward = jnp.where(x < 0, -residual, residual)
    up = (rest > half) | ((rest == half) & ((toward > 0) | ((toward == 0) & ((kept & 1) == 1))))
    written = jax.lax.bitcast_convert_type(sign.astype(uints) | (kept + up.astype(uints)), x.dtype)
    below = (x != 0) & (exponent + k < limits.minexp)
    return jnp.where(below, written, power2(x, jnp.where(x == 0, 0, k)))


def _compensated_sum(terms, spec, dtype, pooled: tuple[str, ...] = (), powers: Powers = None) -> jax.Array:
    """The sum `_aligned_terms` states in its compensated form (`aligned_sum`'s `compensated`): each term's
    products summed over its axes (`_partial`), the terms' partials and their roundings aligned, on each of
    two levels (`_leveled`), to the largest binade among them, over the manual `pooled` axes too where a
    term's values or its power vary over them, less their count's headroom, the near level summed with every
    rounding carried apart and added back once (Dot2), the level below plainly, each device's partials
    pooled (`psum`) once aligned, a device's own zeros scaled by nothing; the level below brought under the
    near one's binade before the one rounding (`_written_scaled`); IEEE's non-finite sums and signed zeros
    as the exact sum's (`_Specials`)."""
    from dew.nn.sharding import varying

    limits = jnp.finfo(dtype)
    ints = jnp.dtype(f"int{limits.bits}")
    reduction = _reduction if not pooled else _segmented(None, 0, pooled)
    partials, specials, count = [], _Specials(), 0
    for term, power, (axis, laid) in zip(terms, powers or [None] * len(terms), spec, strict=True):
        high, low, binade, classes = _significands(term, power, dtype)
        reduced, extent = reduction(jnp.shape(high), axis, laid)
        specials = specials.taking(classes, reduced, ints)
        count += extent
        for summed, dropped, shift in _partial(high, low, binade, axis, laid):
            over = tuple(sorted(set(pooled) & varying(summed, dropped, shift)))
            partials.append((summed, dropped, shift, over))
    locals_, tops = [], []
    for summed, dropped, shift, over in partials:
        local = jnp.where((summed == 0) & (dropped == 0), _NO_BINADE,
                          jnp.maximum(_binade(summed), _binade(dropped)) + shift)
        locals_.append(local)
        tops.append(jax.lax.pmax(local, over) if over else local)
    sizes = math.prod(jax.lax.axis_size(a) for a in pooled)
    (shift, near), (beneath, far) = _leveled(tops, 2 * len(partials) * sizes, dtype,
                                             lambda each: functools.reduce(jnp.maximum, each))

    def pooled_where(keeps, to):
        # Each partial under `to`, a device's own zero none (its peers' binade may keep it), pooled.
        for (summed, dropped, own, over), keep, local in zip(partials, keeps, locals_, strict=True):
            scales = _scales(keep & (local > _NO_BINADE), own - to, dtype)
            scaled, error = _scaled(summed, scales), _scaled(dropped, scales)
            yield (jax.lax.psum(scaled, over), jax.lax.psum(error, over)) if over else (scaled, error)

    (value, carried), *rest = pooled_where(near, shift)
    for scaled, error in rest:
        value, dropped = two_sum(value, scaled)
        carried = carried + error + dropped
    below = functools.reduce(jnp.add, [scaled + error for scaled, error in pooled_where(far, beneath)])
    # Each level's surviving sum in [1/2, 1) under its own binade, the lesser brought under the greater's
    # where it reaches it, before the one rounding, its residual beside it (`_written_scaled`).
    near_sum, residual = two_sum(value, carried)
    near_binade, below_binade = _binade(near_sum), _binade(below)
    near_at = jnp.where(near_sum == 0, _NO_BINADE, near_binade + shift)
    below_at = jnp.where(below == 0, _NO_BINADE, below_binade + beneath)
    lead = jnp.maximum(near_at, below_at)
    def unit(part: jax.Array, binade: jax.Array) -> jax.Array:
        return _scaled(part, _scales(part != 0, -binade, dtype))

    near_unit, residual_unit = unit(near_sum, near_binade), unit(residual, near_binade)
    below_unit = unit(below, below_binade)
    reach = two_factor_reach(dtype)
    gap_near, gap_below = near_at - lead, below_at - lead
    merged, dropped = two_sum(_scaled(near_unit, _scales(gap_near >= -reach, gap_near, dtype)),
                              _scaled(below_unit, _scales(gap_below >= -reach, gap_below, dtype)))
    residual = dropped + _scaled(residual_unit, _scales(gap_near >= -reach, gap_near, dtype))
    total = jnp.where(lead == _NO_BINADE, jnp.zeros_like(merged), _written_scaled(merged, lead, residual))
    live = True if not count else specials.live
    return specials._replace(live=live).finished(total, dtype)


def _nearest(parts, lowest: int, digit: int, levels: int, limits, axes: tuple[str, ...] = ()) -> jax.Array:
    """The parts' exact sum as the nearest float, ties to even: each of `levels` digits of `digit` bits from
    bit `lowest` every limb's bits there summed, carried as the number's and its negation's, the last carry
    its sign; the magnitude's highest digits and a sticky bit kept, then written as its bits (`_written`).
    The sticky bit and the bits under the window are integers, zero or one, each read a nonzero test or an
    OR: as bools, a select taking them as values (`jnp.where(nonzero, under, sticky)`, the sign's choice of
    states) took Mosaic TPU an i1 vector of a splat's layout, which its widening to i8 could not relayout,
    every forked TPU scan with an entry write refused (rows 12124, 12125)."""
    from dew.nn.kernels.launches import interpreting

    ints = jnp.dtype(f"int{limits.bits}")
    # A limb's bits, two of `split_bits`' low halves (`_product`).
    bits, mask, width = limits.bits, (1 << digit) - 1, 2 * split_bits(limits.dtype)[2]
    held = 2 + -(-(limits.nmant + 3) // digit)

    def digit_sums(level):
        low = lowest + level * digit
        sums = []
        for product, reduced, _ in parts:
            taken = 0
            for at, limb in enumerate(product.limbs):
                shift = low - (product.place + at * width)
                right = (limb >> jnp.clip(shift, 0, bits - 1)) & mask
                kept = limb & ((1 << jnp.clip(digit + shift, 0, bits - 1)) - 1)
                left = kept << jnp.clip(-shift, 0, bits - 1)
                taken = taken + jnp.where(shift >= 0, right, jnp.where(digit + shift > 0, left, 0))
            sums.append(reduced(jnp.where(product.negative, -taken, taken), jnp.sum, dtype=ints))
        return sums

    def rolled(state, sums, level):
        # Each term's sum carried as added; the window's last into its sticky part; kept where it leads.
        carry, window, under, lead, kept, sticky = state
        value, carry = carry & mask, carry >> digit
        for total in sums:
            value, carry = value + (total & mask), carry + (total >> digit)  # No partial past one term's.
            carry, value = carry + (value >> digit), value & mask
        under = under | (window[-1] != 0).astype(under.dtype)
        window = (value, *window[:-1])
        nonzero = window[0] != 0
        return (carry, window, under, jnp.where(nonzero, level, lead),
                tuple(jnp.where(nonzero, new, old) for new, old in zip(window, kept, strict=True)),
                jnp.where(nonzero, under, sticky))

    def step(level, states):
        sums = digit_sums(level)
        return rolled(states[0], sums, level), rolled(states[1], [-total for total in sums], level)

    zeros = functools.reduce(jnp.add, [reduced(jnp.zeros_like(product.place), jnp.sum, dtype=ints)
                                       for product, reduced, _ in parts])
    start = (zeros, (zeros,) * held, zeros, zeros - 1, (zeros,) * held, zeros)
    first, last = _levels(parts, lowest, digit, levels, limits, axes)
    if interpreting() is not None:
        # In a kernel's body its digits are all of them (`_levels`), walked unrolled: a loop's carry starting
        # from zeros took Mosaic TPU a splat's replicated layout, to which its body's tiled one has no
        # relayout, every forked TPU scan with an entry write refused (rows 12362, 12363). The same steps
        # in the same order: the same bits.
        states = (start, start)
        for level in range(first, last):
            states = step(jnp.asarray(level, ints), states)
    else:
        # A counter of the value's integers: x64 traced a 64-bit index where Mosaic's is 32 (row 8757).
        _, states = jax.lax.while_loop(lambda carried: carried[0] < last,
                                       lambda carried: (carried[0] + 1, step(carried[0], carried[1])),
                                       (jnp.asarray(first, ints), (start, start)))
    negative = states[0][0] < 0
    _, _, _, lead, kept, sticky = jax.tree.map(lambda p, n: jnp.where(negative, n, p), *states)
    return _written(lead, kept, sticky, negative, lowest, digit, limits)


def _levels(parts, lowest: int, digit: int, levels: int, limits, axes: tuple[str, ...] = ()) -> tuple:
    """The digits `_nearest` walks: a kernel's every one, and every one where a limb may lie across devices
    (`_may_split`: the extrema of independent sums' limbs would be a collective across their shards, row
    8841), else the nonzero limbs' and a carry's room, agreed over the manual `axes` its digits' sums are
    collectives over (`aligned_segment_sum`'s), so every device walks the same digits."""
    from dew.nn.kernels.launches import interpreting

    if interpreting() is not None or _may_split(limb for product, _, _ in parts for limb in product.limbs):
        return 0, levels
    ints = jnp.dtype(f"int{limits.bits}")
    width = 2 * split_bits(limits.dtype)[2]
    least, most = jnp.iinfo(ints).max, jnp.iinfo(ints).min
    for product, _, _ in parts:
        for at, limb in enumerate(product.limbs):
            place = product.place + at * width
            least = jnp.minimum(least, jnp.min(jnp.where(limb != 0, place, least), initial=least))
            most = jnp.maximum(most, jnp.max(jnp.where(limb != 0, place + width, most), initial=most))
    if axes:
        # Varying over every one of `axes` first: a bound every device holds alike agrees as it is.
        least, most = (jax.lax.pcast(bound, missing, to="varying") if (missing := tuple(sorted(
            set(axes) - jax.typeof(bound).mat.varying))) else bound for bound in (least, most))
        least, most = jax.lax.pmin(least, axes), jax.lax.pmax(most, axes)
    count = sum(extent for _, _, extent in parts)
    first = jnp.clip((least - lowest) // digit, 0, levels)
    last = jnp.clip((most + count.bit_length() + 2 - lowest) // digit + 2, 0, levels)
    return first, jnp.maximum(first, last)


def _may_split(limbs) -> bool:
    """Whether a limb may lie across devices: its type's sharding names a mesh axis (an Explicit one), or
    the trace's mesh or its type's has an Auto axis of more than one device, which the compiler may split it
    over and its type does not state."""
    def split(mesh) -> bool:
        return any(kind == jax.sharding.AxisType.Auto and size > 1
                   for kind, size in zip(mesh.axis_types, mesh.axis_sizes, strict=True))

    kinds = [jax.typeof(limb).sharding for limb in limbs]
    return split(jax.sharding.get_abstract_mesh()) or any(
        split(kind.mesh) or any(entry is not None for entry in kind.spec) for kind in kinds)


def _written(lead, kept, sticky, negative, lowest: int, digit: int, limits) -> jax.Array:
    """The magnitude's digits from its highest nonzero one at `lead` (`kept`), `sticky` (an integer, zero or
    one) where any under them is nonzero, as the nearest float's bits, ties to even, signed where `negative`,
    rounded in integers."""
    ints = lead.dtype
    bits = jnp.iinfo(ints).bits
    length = bits - jax.lax.clz(kept[0])
    top = lead * digit + length - 1
    least = limits.minexp - limits.nmant
    # The rounding place, two bits below the significand's lowest, relative to the lowest digit's bit.
    place = jnp.maximum(lowest + top - limits.nmant, least) - 2 - lowest
    whole = jnp.zeros_like(lead)
    for at, value in enumerate(kept):
        offset = (lead - at) * digit - place
        up = value << jnp.clip(offset, 0, bits - 1)
        down = value >> jnp.clip(-offset, 0, bits - 1)
        whole = whole + jnp.where(offset >= 0, up, jnp.where(-offset < digit, down, 0))
        below = value & ((1 << jnp.clip(-offset, 0, digit)) - 1)
        dropped = jnp.where(offset >= 0, 0, jnp.where(-offset < digit, below, value))
        sticky = sticky | (dropped != 0).astype(ints)
    whole = whole | sticky
    tail, significand = whole & 3, whole >> 2
    significand = significand + ((tail > 2) | ((tail == 2) & ((significand & 1) == 1))).astype(ints)
    # The float's bits: its significand (a carry into the next binade its exponent's unit) at its place.
    field = lowest + place + 2 - least
    finite = (jnp.clip(field, 0, 2 * limits.maxexp - 3) << limits.nmant) + significand
    infinite = (2 * limits.maxexp - 1) << limits.nmant
    magnitude = jnp.where(lead < 0, 0, jnp.where(field > 2 * limits.maxexp - 3, infinite, finite))
    signed = jnp.where(negative & (lead >= 0), magnitude | np.array(-(1 << (bits - 1)), ints), magnitude)
    return jax.lax.bitcast_convert_type(signed, jnp.dtype(limits.dtype))


def _aligned_tangent(shape: tuple[tuple[int, ...], ...], spec: tuple, pooled: tuple[str, ...],
                     varies: tuple[str, ...], compensated: bool, exponents: tuple[int | None, ...], primals,
                     tangents):
    """`_aligned_terms`' value (`_aligned`'s) and tangent in the factors it reaches (no power: an integer has
    none), over its `pooled` manual axes and varying over its `varies` ones as its value is, its derivative
    maps `compensated` as it is (`aligned_sum`)."""
    from jax.custom_derivatives import SymbolicZero

    value = _aligned(shape, spec, pooled, varies, compensated, exponents, *primals)
    powers = set(exponents)
    live = tuple(index for index, direction in enumerate(tangents)
                 if index not in powers and not isinstance(direction, SymbolicZero))
    if not live:
        return value, jnp.zeros_like(value)
    directions = [tangents[index] for index in live]
    return value, _aligned_directions(shape, spec, pooled, varies, compensated, exponents,
                                      primals, directions, jax.typeof(value), live)


def _transposed_term(term: Sequence[jax.Array], spot: int, axis, cotangent: jax.Array,
                     power: jax.Array | None = None) -> tuple:
    """`aligned_sum`'s cotangent of one term's factor at `spot` as products and that factor's shape in their
    space: summed over the axes the shape is one along, then broadcast to it. The term's product reduced
    over `axis` (its own axes) and broadcast into the value, transposed in reverse: the value's broadcast
    summed, each of the reduction's elements taking the cotangent, the factor's broadcast summed, as one sum
    of the cotangent times the term's other factors in a space holding the value's axes and, beside each
    reduced one, the product's own (row 8501; mixed ranks reduced against another term's axis, base review
    f5e6e678d F2). The term's `power`, where given, laid in that space too."""
    rank = max(*(np.ndim(factor) for factor in term), 0 if power is None else np.ndim(power))
    reduced = set(axis or ())
    lead = cotangent.ndim - rank

    def laid(x):
        # A factor in the space: its reduced axes beside the value's, which it is broadcast along.
        x = jnp.reshape(x, (1,) * (rank - np.ndim(x)) + np.shape(x))
        return x.reshape((1,) * lead + tuple(d for k, size in enumerate(x.shape)
                                             for d in ((1, size) if k in reduced else (size,))))

    spread = cotangent.reshape(cotangent.shape[:lead] + tuple(
        d for k, size in enumerate(cotangent.shape[lead:]) for d in ((size, 1) if k in reduced else (size,))))
    products = (spread, *(laid(factor) for other, factor in enumerate(term) if other != spot))
    return products, laid(term[spot]).shape, None if power is None else laid(power)


def _cotangent_term(term: Sequence[jax.Array], spot: int, axis, cotangent: jax.Array, shape: tuple,
                    power: jax.Array | None = None) -> tuple[tuple, tuple, jax.Array | None]:
    """The factor at `spot` of `term`'s cotangent as one aligned sum's term (`_transposed_term`): its
    products, their spec entry, summed along the axes the factor's shape is one along and laid in `shape`,
    and the term's `power` laid as they are."""
    products, held, laid = _transposed_term(term, spot, axis, cotangent, power)
    along = tuple(d for d, size in enumerate(held) if size == 1)
    return products, (along if along else None, (held, shape)), laid


def aligned_cotangents(terms: Sequence[Sequence[jax.Array]], cotangent: jax.Array,
                       axis: int | tuple[int, ...] | None = None, *, powers: Powers = None,
                       compensated: bool = False) -> list[jax.Array | np.ndarray]:
    """The cotangent `jax.vjp` of `aligned_sum(terms, axis)` gives each distinct factor at `cotangent`, in
    order of first appearance: a factor several terms share (one array, by identity) takes one, its terms'
    products summed together aligned before they round, as the transpose sums them
    (`_factor_cotangents`). Each is in its factor's type and placement, an integer factor's `float0`. A
    backward that takes no autodiff (a Pallas TPU kernel's) forms an entry write's cotangents so (row 8666).
    `powers` and `compensated` as `aligned_sum` takes them, its value the cotangents'.
    """
    originals, flat, shape, spec, exponents = _laid_out(terms, ((axis, None),) * len(terms), powers)
    # The cotangent in the sum's type, as reverse mode hands the transpose its output's cotangent.
    given = jnp.asarray(cotangent, jnp.result_type(*flat[:len(originals)]))
    held = [jax.typeof(jnp.asarray(original)) for original in originals]
    # The factors a cotangent reaches, as the declared rule's `live`: an integer factor takes `float0`.
    live = tuple(place for place, aval in enumerate(held) if jnp.issubdtype(aval.dtype, jnp.inexact))
    pulled = dict(zip(live, _factor_cotangents(shape, spec, flat, given, live, compensated, exponents),
                      strict=True))
    # Each cast back to its factor's type, as the widening's transpose returns it (`float_bits.cast_back`).
    return [cast_back(pulled[place], aval) if place in pulled else np.zeros(aval.shape, jax.dtypes.float0)
            for place, aval in enumerate(held)]


def _factor_cotangents(shape: tuple[tuple[int, ...], ...], spec: tuple, factors, cotangent: jax.Array,
                       live: tuple[int, ...], compensated: bool = False,
                       exponents: tuple[int | None, ...] = ()
                       ) -> list[jax.Array]:
    """Each `live` factor's cotangent of the aligned sum of `shape`'s terms of `factors` at `cotangent`: each
    of the factor's places a term of one aligned sum in its shape (`_transposed_term`), the cotangent inside
    its products, so an overflowing partial sum or one bit-formed is none, in the factor's type and
    placement. Where its terms vary over manual axes the factor does not (a replicated factor beside split
    ones in a checked `shard_map`), their digits are pooled over those axes before the one rounding
    (`_segmented`'s axes, every device walking the same digits): rounded on each device first, `(1 +
    2^-23)(1 - 2^-23)` beside `-1` summed to 0, not `-2^-46` (train 1461's review). The pullback of a declared
    rule (`generation.linear_map`'s, `traced_tangent`), its value alone: reverse mode past it takes `apply`'s
    declared derivatives. Each term's power (`exponents`' places among `factors`) scales its cotangent's
    products as it scaled the term's; `compensated` as `aligned_sum` takes it, its value the cotangents'."""
    from dew.nn.sharding import placed_like, varying

    gradients = []
    for place in live:
        factor = factors[place]
        terms, laid, powers = [], [], []
        for index, term in enumerate(shape):
            axis, value = spec[index]
            given = cotangent if value is None else cotangent.reshape(value[0])
            power = None if not exponents or exponents[index] is None else factors[exponents[index]]
            for spot, at in enumerate(term):
                if at == place:
                    others = [factors[other] for other in term]
                    products, held, raised = _cotangent_term(others, spot, axis, given, factor.shape, power)
                    terms.append(products)
                    laid.append(held)
                    powers.append(raised)
        # The manual axes its terms vary over and the factor does not, its digits pooled over them; and those
        # the factor varies over that its terms do not, the cotangent of each shard its own (a pooled sum's
        # transpose, its cotangent replicated beside a replicated weight: train 1470's review), varied
        # inside the declared rule, so its transpose pools exact products too (train 1473's review).
        held, wanted = varying(terms, [power for power in powers if power is not None]), jax.typeof(
            factor).mat.varying
        pooled, varies = tuple(sorted(held - wanted)), tuple(sorted(wanted - held))
        summed = _aligned_terms(terms, tuple(laid), pooled, varies, compensated=compensated,
                                powers=None if all(power is None for power in powers) else powers)
        gradients.append(placed_like(summed.astype(factor.dtype), jax.typeof(factor)))
    return gradients


def _aligned_directions(shape: tuple[tuple[int, ...], ...], spec: tuple, pooled: tuple[str, ...],
                        varies: tuple[str, ...], compensated: bool, exponents: tuple[int | None, ...],
                        primals,
                        tangents, value, live: tuple[int, ...]):
    """`aligned_sum`'s tangent in its `live` factors' `tangents` (`value` the sum's type alone, row 8757),
    over its `pooled` manual axes as its value is, each moved term under its term's power, its value and its
    transpose `compensated` as `aligned_sum` takes it."""
    from dew.nn.kernels import generation
    from dew.nn.sharding import placed_like

    def applied(factors, directions):
        # A place's terms side by side, the first factor's direction in every term, then the second's...
        moving = dict(zip(live, directions, strict=True))
        placed = [(spot, index) for spot in range(max(map(len, shape)))
                  for index, term in enumerate(shape) if spot < len(term) and term[spot] in moving]
        moved = [(*(factors[at] for at in shape[index][:spot]), moving[shape[index][spot]],
                  *(factors[at] for at in shape[index][spot + 1:])) for spot, index in placed]
        # In the value's layout inside the sum, which reverse mode then sums inside it too (row 8757).
        laid = tuple((axis, (value.shape, value.shape) if held is None else held)
                     for axis, held in (spec[index] for _, index in placed))
        powers = _powered(tuple(exponents[index] if exponents else None for _, index in placed), factors)
        summed = _aligned_terms(moved, laid, pooled, varies, powers=powers, compensated=compensated)
        return placed_like(summed, value)

    def pulled(factors, cotangent):
        return _factor_cotangents(shape, spec, factors, cotangent, live, compensated, exponents)

    return generation.linear_map(applied, pulled, list(primals), list(tangents),
                                 out_aval=value.to_tangent_aval(), traced_tangent=True)


_aligned = contracted("test_an_aligned_sum_holds_every_order")(
    declared_tangent(Protected(), _aligned_value, _aligned_tangent, nondiff_argnums=(0, 1, 2, 3, 4, 5),
                     symbolic_zeros=True))
