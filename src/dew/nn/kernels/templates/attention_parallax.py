"""Parallax attention (XLA-only): softmax over `(q, k)` with second-product weight `1 + c - t`
(`t = r @ k2.T`, `c = sum(w * t)`), giving `out = a - C` via range-safe Chan moments (`walk`, `derivative`,
and higher-order `reference`)."""

import functools
import math
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import zero_from_primal

from dew.algebra import means
from dew.algebra.windows import Units
from dew.nn.derivative_kinds import Protected
from dew.nn.derivatives import Realization, Statement, bind, contracted, surrogate
from dew.nn.float_bits import raised_exactly
from dew.nn.kernels import generation
from dew.nn.kernels.templates.attention import REFERENCE_PRECISION, KeySpans, dense, logit_scale, prescaled
from dew.nn.precision import accurate_exp, float32_einsum, ln2_remainder, power2, two_sum

KEY_TILE = 128
HELD = 125
_ABSENT = -1024
_SPAN = 280
_NONE = -1000


class Moments(NamedTuple):
    """Per-query running moments `[B, Hk, G, Q]`: softmax `(m, total)`, value `mean`, compensated second
    mean `centre = (hi, lo)` in row units, and scaled covariance `spread * 2**spread_power`."""

    m: jax.Array
    total: jax.Array
    mean: jax.Array
    centre: tuple[jax.Array, jax.Array]
    spread: jax.Array
    spread_power: jax.Array


def _exponent(x: jax.Array) -> jax.Array:
    """Stop-gradient `frexp` exponent (`_ABSENT` for zeros)."""
    _, exponent = jnp.frexp(jax.lax.stop_gradient(x))
    return jnp.where(x == 0, _ABSENT, exponent)


def _reach(below: jax.Array) -> jax.Array:
    """Upper-bound power of two of `exp(below)` (`_NONE` when non-finite), clamped against int32 wrap."""
    reach = jnp.maximum(jnp.floor(jax.lax.stop_gradient(below) * np.log2(np.e)) + 1, 2 * _NONE)
    return jnp.where(jnp.isfinite(below), reach, _NONE).astype(jnp.int32)


def exp_scaled(z: jax.Array, exponent: jax.Array, power) -> jax.Array:
    """Range-safe `z * exp(exponent) * 2**power`, combining `exp`'s integer power with `power` at once."""
    exponent = jnp.broadcast_to(exponent, jnp.shape(z))
    return _exp_scaled(z, exponent, jnp.broadcast_to(jnp.asarray(power, jnp.float32), jnp.shape(z)))


def _decay_scale(lifted: jax.Array, exponent: jax.Array, power: jax.Array,
                 extra: jax.Array | float = 0.0) -> jax.Array:
    """Compute `lifted * exp(exponent) * 2**(power + extra)` applying combined powers clipped to `±400`."""
    finite = jnp.isfinite(exponent)
    decay = jnp.where(finite, exponent, 0.0)
    whole = jax.lax.stop_gradient(jnp.floor(decay * (1.0 / np.log(2.0))))
    fraction = jnp.where(jnp.abs(whole) < 2.0 ** 16, ln2_remainder(decay, whole), 0.0)
    total_power = jnp.clip(power + whole + extra, -400.0, 400.0).astype(jnp.int32)
    return jnp.where(finite, power2(lifted * accurate_exp(fraction), total_power), 0.0)


def _exact(z: jax.Array, exponent: jax.Array, power: jax.Array) -> jax.Array:
    """`exp_scaled`'s value: a tiny fp32 `z` raised by `2^64` from its bits, `|z| >= 1` alone halved."""
    up: jax.Array | float = 0.0
    if jnp.dtype(z.dtype) == jnp.float32:
        tiny = jnp.abs(z) < 2.0 ** -100
        z, up = jnp.where(tiny, raised_exactly(z, jnp.int32(64)), z), jnp.where(tiny, 64.0, 0.0)
    big = jnp.abs(z) >= 1
    return _decay_scale(jnp.where(big, z * 0.5, z), exponent, power, jnp.where(big, 1.0, 0.0) - up)


def _halved(z: jax.Array, exponent: jax.Array, power: jax.Array) -> jax.Array:
    """`exp_scaled` in its halved form, `z / 2` taken by `e^f` and every power at once: its derivative, which
    JAX takes of it, both directions summed before the powers, so a cancelling pair cancels."""
    return _decay_scale(z * 0.5, exponent, power, 1.0)


# Its derivatives the halved form's, as JAX takes them of it (`_halved`), every order; its value the exact
# form's (`_exact`), which the halved form's rounding would move.
_exp_scaled = bind(Statement("test_parallax_holds_every_order", meaning=_halved),
                   Realization(_exact, kind=Protected()))


def _pair_bound(left: jax.Array, right: jax.Array) -> jax.Array:
    """Per-pair upper-bound exponent of `left @ right.T` (`_NONE` when all terms vanish)."""
    rows = _exponent(left)[..., None, :]
    keys = jnp.moveaxis(_exponent(right), 1, 2)[:, :, None, None]
    largest = jnp.max(rows + keys, axis=-1, initial=2 * _ABSENT)
    width = (left.shape[-1] - 1).bit_length()
    return jnp.where(largest > _ABSENT // 2, largest + width, _NONE)


def _row_bounds(left: jax.Array, right: jax.Array, spans: KeySpans, tile: int) -> jax.Array:
    """Per-row maximum visible `left @ right.T` exponent across `tile`-sized key tiles."""
    def step(reached, index):
        start = index * tile
        seen = dense(spans, start + jnp.arange(tile))[:, None, None]
        bound = _pair_bound(left, jax.lax.dynamic_slice_in_dim(right, start, tile, axis=1))
        return jnp.maximum(reached, jnp.max(jnp.where(seen, bound, _NONE), axis=-1)), None

    return _tiled(step, jnp.full(left.shape[:-1], _NONE, jnp.int32), right.shape[1] // tile)[0]


def _tiled(step: Callable, start, count: int):
    """Run step 0 outside `lax.scan` so carry sharding matches step output under Explicit/manual meshes."""
    carry, first = step(start, 0)
    carry, rest = jax.lax.scan(step, carry, jnp.arange(1, count))
    # Barrier prevents XLA:CPU fusing step 0's output into concat and leaking int32 sentinel bits.
    first, rest = jax.lax.optimization_barrier((first, rest))
    return carry, jax.tree.map(lambda one, more: jnp.concatenate([one[None], more]), first, rest)


def second_powers(bounds: jax.Array) -> jax.Array:
    """Per-row log2 scale (`<= 0`) keeping visible second products within `2**HELD`."""
    return jnp.clip(HELD - bounds, -300, 0)


def moments(logits: jax.Array, seconds: jax.Array, value: jax.Array, powers: jax.Array) -> Moments:
    """Compute range-safe `Moments` for one key tile, differentiable at every order."""
    tile = _centred_tile(logits, seconds)
    seen, below, total, over = tile.seen, tile.below, tile.total, tile.over
    weights = tile.masses / over

    # The values' mean in two tiers: the weights fp32 holds normally as they are, and those below `e^-80`
    # raised by their row's power first (decayed whole, `exp_scaled`) and the power taken off their sum,
    # so a weight of `e^-128` over a value of `2^127` keeps its product, `2^127 e^-128`, where the weight
    # alone underflowed; the raised weights' products with the row's seen values within `2^126`.
    tail = below < -80.0
    width = (logits.shape[-1] - 1).bit_length()
    valued = jnp.maximum(1, jnp.moveaxis(jnp.max(_exponent(value), axis=-1), 1, -1))[:, :, None, None]
    # Each pair's own: a tail weight's reach beside its own key's value, no other key's value lowering it.
    tail_pairs = jnp.where(seen & tail, _reach(below) + valued, _NONE)
    raised = jnp.clip(126 - width - jnp.max(tail_pairs, axis=-1), 0, 241)[..., None]
    lifted = jnp.where(tail, exp_scaled(jnp.broadcast_to(1.0 / over, below.shape), below, raised), 0.0)
    mean = (_weighed(jnp.where(tail, 0.0, weights), value)
            + _shifted(_weighed, lifted, value, -raised, 0, (0, 0)))
    hi, lo, apart = tile.hi, tile.lo, tile.apart
    # Each value channel taken to its own largest power first (`_channel_powers`), so its values and mean
    # are at most 1 and one channel's `2^127` takes no other's `2^-124` below fp32's least; the row's power
    # then its largest pair `|w (t̂ - c)|` below `2^(G - log2 K)`, so `Σ |ũ| |v| / 2` and `Σ |ũ| |a| / 2`
    # stay within `2^126` in every channel.
    reach = jnp.where(seen & (apart != 0), _reach(below) + _exponent(apart), _NONE)
    channels, rows = _channel_powers(value, mean, reach)
    largest = jnp.max(jnp.where(reach > _NONE, reach + 1, _NONE), axis=-1)
    power = jnp.where(largest > _NONE, largest, 0) + width - 125
    # The call's units' power, `2^(G + 1) / 2^p`: a part below 1 (at most `2^-60` of it, `ũ` kept above
    # fp32's least normal for its values' products) taken into `ũ` before its products, so a derivative's
    # cotangent never meets `2^-179` before the `ũ` of `2^180` it scales (the reference's derivative at a
    # weight of `e^-128` against `2^126`); the rest the covariance's power (`Moments.spread_power`).
    units = power + 1 - powers
    before = jnp.maximum(jnp.minimum(units, 0), -60)
    taken = exp_scaled(apart / over, below, (before - power)[..., None])

    # A key no query sees weighs nothing in the covariance: its value 0, never one past its channel's power.
    # Every key some query sees is the covariance's, its derivative's too (a key whose term is 0 at the
    # centre still moves it); a value the channel's power takes past fp32 held at its largest, its term
    # past fp32's span below the others' (`_channel_powers`), so no 0 meets an infinity.
    seen_keys = jnp.moveaxis(jnp.any(seen, axis=(2, 3)), 1, 2)[..., None]
    largest = np.float32(np.finfo(np.float32).max)
    halves = (jnp.clip(power2(jnp.where(seen_keys, value, 0.0), -channels), -largest, largest) * 0.5,
              power2(mean, -rows) * 0.5)
    # Its power from the covariance at the lifted units, the covariance then taken to it whole (`_shifted`).
    lift = (units - before)[..., None]
    spread_power = _spread_power(jax.lax.stop_gradient(_covariance(taken, halves)), lift + rows)
    spread = _shifted(_covariance, taken, halves, lift, rows - spread_power, ((channels, rows), rows))
    return Moments(jnp.max(logits, axis=-1), total, mean, (hi, lo), spread, spread_power)


class _Tile(NamedTuple):
    """Per-tile softmax masses and compensated second-product centre `(hi, lo)`."""

    seen: jax.Array
    below: jax.Array
    masses: jax.Array
    total: jax.Array
    over: jax.Array
    hi: jax.Array
    lo: jax.Array
    apart: jax.Array


def _centred_tile(logits: jax.Array, seconds: jax.Array) -> _Tile:
    """Compute softmax masses and range-safe two-word centre `(hi, lo)` for one tile."""
    seen = logits > -jnp.inf
    m = jax.lax.stop_gradient(jnp.max(logits, axis=-1))
    below = logits - jnp.where(jnp.isfinite(m), m, 0.0)[..., None]
    masses = jnp.exp(below)
    total = jnp.sum(masses, axis=-1)
    over = jnp.where(total > 0, total, 1.0)[..., None]
    hi = jax.lax.stop_gradient(jnp.sum(exp_scaled(seconds / over, below, 0), axis=-1))
    lo = jnp.sum(exp_scaled((seconds - hi[..., None]) / over, below, 0), axis=-1)
    apart = jnp.where(seen, (seconds - hi[..., None]) - lo[..., None], 0.0)
    return _Tile(seen, below, masses, total, over, hi, lo, apart)


def _weighed(weights: jax.Array, value: jax.Array) -> jax.Array:
    """Module-level contraction `bhgqk,bkhd->bhgqd` so `_shifted`'s surrogate key stays hash-stable."""
    return float32_einsum("bhgqk,bkhd->bhgqd", weights, value, precision=REFERENCE_PRECISION,
                          preferred_element_type=value.dtype)


def _covariance(terms: jax.Array, centred: tuple[jax.Array, jax.Array]) -> jax.Array:
    """Bilinear covariance sum `sum(u * (v/2 - a/2))`."""
    values, means = centred
    return _weighed(terms, values) - jnp.sum(terms, axis=-1)[..., None] * means


def _channel_powers(value: jax.Array, mean: jax.Array, reach: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Per-channel power-of-two scale over keys within `_SPAN` of the channel's max covariance term."""
    keyed = jnp.moveaxis(jnp.max(reach, axis=(2, 3), initial=_NONE), 1, 2)[..., None]
    exponents = _exponent(value)
    pairs = jnp.where((keyed > _NONE) & (exponents > _ABSENT), keyed + exponents, _NONE)
    visible = pairs >= jnp.max(pairs, axis=1, keepdims=True, initial=_NONE) - _SPAN
    found = jnp.max(jnp.where(visible, exponents, _ABSENT), axis=1, keepdims=True, initial=_ABSENT)
    termed = (jnp.max(reach, axis=-1, initial=_NONE) > _NONE)[..., None]
    centred = jnp.max(jnp.where(termed, _exponent(mean), _ABSENT), axis=(2, 3), initial=_ABSENT)
    found = jnp.maximum(found, centred[:, None])
    found = jnp.where(found > _ABSENT, found, 0)
    return found, jnp.moveaxis(found, 2, 1)[:, :, None]


def _spread_power(covariance: jax.Array, power) -> jax.Array:
    """Non-negative exponent `max(exponent(covariance) + power, 0)` for nonzero entries."""
    return jnp.where(covariance != 0, jnp.maximum(_exponent(covariance) + power, 0), 0)


def _shifted_value(product: Callable, rows: jax.Array, by, lift, scale, restored) -> jax.Array:
    del restored
    return power2(product(rows, by), lift + scale)


def _shifted_tangent(product: Callable, primals, tangents, value) -> jax.Array:
    """Tangent of `_shifted`, restoring row/channel scales before tangents meet so lifts do not overflow."""
    del value
    rows, by, lift, scale, (by_powers, out_power) = primals
    drows, dby, _, _, _ = tangents
    largest = jnp.max(_exponent(jax.lax.stop_gradient(rows)), axis=-1, keepdims=True)
    take = jnp.minimum(lift, 125 - largest)
    whole = jax.tree.map(power2, by, by_powers)
    moved = jax.tree.map(power2, dby, by_powers)
    return (power2(product(power2(drows, take), whole), lift - take + scale - out_power)
            + power2(product(power2(rows, take), moved), lift - take + scale - out_power))


_shifted = contracted("test_parallax_holds_every_order")(
    surrogate(_shifted_value, _shifted_tangent, nondiff_argnums=(0,)))


def merged(held: Moments, tile: Moments, powers: jax.Array) -> Moments:
    """Merge two `Moments` via Chan's pairwise law with exponent-scaled shares and covariance."""
    # The softmax's state (maximum, denominator, mean) by the algebra's law of finished means
    # (`means.merged_state`), the anchor its total lands at the merged maximum.
    mean, total, m = means.merged_state(jnp.stack([held.mean, tile.mean]),
                                        jnp.stack([held.total, tile.total]), jnp.stack([held.m, tile.m]),
                                        Units(), 0)
    level = jnp.where(jnp.isfinite(m), m, 0.0)

    def below(part: Moments) -> jax.Array:
        return jnp.where(part.total > 0, part.m - level, 0.0)

    first, second = below(held), below(tile)
    over = jnp.where(total > 0, total, 1.0)
    # Each part's share as its fraction and power of two (a share past 1 where its part's maximum lies
    # below the merged one: 128 at `e^-128`), applied with its decay after the fraction meets the moment.
    (share, own), (other, theirs) = jnp.frexp(held.total / over), jnp.frexp(tile.total / over)

    def column(x):
        return x[..., None]

    (hi, lo), (fraction, exponent) = _merged_centre(held, tile, (share, own, first), (other, theirs, second))
    apart = held.mean * 0.5 - tile.mean * 0.5
    # The three terms' powers, each its decay's reach and its mantissa's bound: the largest their common
    # power, each term taken to it with its decay at once.
    cross_power = own + theirs + exponent + 1 - powers
    # Each channel's own (`Moments.spread`): a zero covariance bounds no merge.
    def part_estimate(part: Moments, decay: jax.Array, own_power: jax.Array) -> jax.Array:
        return jnp.where((part.total > 0)[..., None] & (part.spread != 0),
                         column(_reach(decay) + own_power) + part.spread_power, _NONE)

    estimates = (part_estimate(held, first, own),
                 part_estimate(tile, second, theirs),
                 jnp.where(column((held.total > 0) & (tile.total > 0) & (fraction != 0)),
                           column(_reach(first + second) + cross_power) + _exponent(apart), _NONE))
    common = functools.reduce(jnp.maximum, estimates)
    common = jnp.where(common > _NONE, common, 0)
    summed = (exp_scaled(column(share) * held.spread, column(first), column(own) + held.spread_power - common)
              + exp_scaled(column(other) * tile.spread, column(second),
                           column(theirs) + tile.spread_power - common)
              + exp_scaled(column(share * other * fraction) * apart, column(first + second),
                           column(cross_power) - common))
    spread_power = _spread_power(summed, common)
    return Moments(m, total, mean, (hi, lo), power2(summed, common - spread_power), spread_power)


def _merged_centre(held: Moments, tile: Moments, held_share: tuple, tile_share: tuple):
    """Merge two `(hi, lo)` centres about the larger-share side and return `(centre, (diff_frac, exp))`."""
    def scaled(fraction, power, decay):
        return exp_scaled(fraction, decay, power)

    smaller = scaled(*held_share) <= scaled(*tile_share)

    def pick(held_part, tile_part):
        return jnp.where(smaller, held_part, tile_part)

    small_hi, small_lo = pick(held.centre[0], tile.centre[0]), pick(held.centre[1], tile.centre[1])
    large_hi, large_lo = pick(tile.centre[0], held.centre[0]), pick(tile.centre[1], held.centre[1])
    fraction, power, decay = (pick(mine, theirs) for mine, theirs in zip(held_share, tile_share, strict=True))
    high, rounded = two_sum(small_hi, -large_hi)
    hi, dropped = two_sum(large_hi, exp_scaled(fraction * high, decay, power))
    low = rounded + (small_lo - large_lo)
    lo = dropped + large_lo + exp_scaled(fraction * low, decay, power)
    difference, exponent = jnp.frexp(high + low)
    return (hi, lo), (jnp.where(smaller, difference, -difference), exponent)


class _Call(NamedTuple):
    """Padded, prescaled, and row-scaled operands for tiled parallax walks."""

    query: jax.Array
    second: jax.Array
    key: jax.Array
    second_key: jax.Array
    value: jax.Array
    powers: jax.Array
    scale: float
    spans: KeySpans


def _grouped(x: jax.Array, kv_heads: int) -> jax.Array:
    batch, queries, heads = x.shape[:3]
    return jnp.moveaxis(x.reshape(batch, queries, kv_heads, heads // kv_heads, *x.shape[3:]), 1, 3)


def _ungrouped(x: jax.Array) -> jax.Array:
    batch, kv_heads, group, queries = x.shape[:4]
    return jnp.moveaxis(x, 3, 1).reshape(batch, queries, kv_heads * group, *x.shape[4:])


def _padded(x: jax.Array, tile: int, wide) -> jax.Array:
    pad = -x.shape[1] % tile if x.shape[1] else tile
    return jnp.pad(x.astype(wide), ((0, 0), (0, pad), (0, 0), (0, 0)))


def _called(query, second, key, second_key, value, spans: KeySpans, scale: float, tile: int,
            powers: jax.Array | None = None) -> _Call:
    """Prepare widened, tile-padded `_Call` operands and per-row `second_powers`."""
    kv_heads = key.shape[2]
    # Every operand's dtype, fp32 at least (float64 for a float64 truth): rounding float64 keys to fp32 ties
    # values like `[2^24, 2^24 + 1]`.
    wide = jnp.result_type(*(x.dtype for x in (query, second, key, second_key, value)), jnp.float32)
    # Widened before its power of two: an fp32 query of 2^-126 at a scale of 2^-24 flushes to 0 where
    # float64 keeps it.
    prescaled_query, left, _ = prescaled(query.astype(wide), scale)
    raw = _grouped(second.astype(wide), kv_heads)
    second_key = _padded(second_key, tile, wide)
    query, key = _grouped(prescaled_query.astype(wide), kv_heads), _padded(key, tile, wide)
    powers = second_powers(_row_bounds(raw, second_key, spans, tile)) if powers is None else powers
    return _Call(query, power2(raw, powers[..., None]), key, second_key, _padded(value, tile, wide), powers,
                 left, spans)


def _tile(call: _Call, start, width: int) -> tuple[jax.Array, jax.Array, jax.Array, tuple]:
    """Slice one key tile `[start, start + width)` and compute masked logits and second products."""
    def at(x):
        return jax.lax.dynamic_slice_in_dim(x, start, width, axis=1)

    key, second_key, value = at(call.key), at(call.second_key), at(call.value)
    seen = dense(call.spans, start + jnp.arange(width))[:, None, None]
    # A scale of 0 gives logits of 0, never an overflowing product times it (`inf · 0`).
    scaled = (jnp.zeros((*call.query.shape[:-1], width), call.query.dtype) if call.scale == 0
              else _contracted("bhgqd,bkhd->bhgqk", call.query, key) * call.scale)
    logits = jnp.where(seen, scaled, -jnp.inf)
    seconds = jnp.where(seen, _contracted("bhgqd,bkhd->bhgqk", call.second, second_key), 0.0)
    return logits, seconds, value, (key, second_key)


def walk(query, second, key, second_key, value, spans: KeySpans, *, scale: float,
         tile: int = KEY_TILE) -> tuple[jax.Array, tuple[Moments, jax.Array]]:
    """Tiled parallax forward returning `(output, (moments, second_powers))`."""
    call = _called(query, second, key, second_key, value, spans, scale, tile)

    def own(index) -> Moments:
        logits, seconds, values, _ = _tile(call, index * tile, tile)
        return moments(logits, seconds, values, call.powers)

    def step(held: Moments, index) -> tuple[Moments, None]:
        return merged(held, own(index), call.powers), None

    found, _ = jax.lax.scan(step, own(0), jnp.arange(1, call.key.shape[1] // tile))
    return _output(found, query.dtype), (found, call.powers)


def _output(found: Moments, dtype) -> jax.Array:
    """Compute `mean - spread * 2**spread_power` at a common power and cast to `dtype`."""
    largest = jnp.maximum(found.spread_power + 1, _exponent(found.mean))
    common = jnp.maximum(0, largest - 126)
    difference = power2(found.mean, -common) - power2(found.spread, found.spread_power - common)
    return _ungrouped(power2(difference, common)).astype(dtype)


def _landing(estimate: jax.Array, operand: jax.Array, axis: int | tuple[int, int], summed: int) -> jax.Array:
    """Power-of-two shift keeping a contraction's landed terms and `summed`-term product within `2**HELD`."""
    largest = jnp.max(_exponent(operand), axis=-1)
    if axis == -1:
        paired = estimate + jnp.moveaxis(largest, 1, -1)[:, :, None, None]
    else:
        paired = estimate + largest[..., None]
    live = estimate > _NONE
    # Over no term (a key's of no query, `Q = 0`) `_NONE`.
    reached = jnp.max(jnp.where(live, paired, _NONE), axis=axis, initial=_NONE)
    # No landed term past `2^126` itself, whatever its operand (a zero operand bounds nothing: its terms'
    # `2^400` met it as `inf · 0`).
    largest_term = jnp.max(jnp.where(live, estimate, _NONE), axis=axis, initial=_NONE)
    return jnp.clip(jnp.minimum(HELD - (summed - 1).bit_length() - reached, 126 - largest_term), -250, 250)


def _logit_coefficient(delta, delta_power, fraction, tau_power, against, against_power):
    """Form `(delta - delta * tau + g * C)` as `(mantissa, exponent)`, cancelling `g * C - delta * tau`."""
    moved_tau = delta * fraction
    pair = functools.reduce(jnp.maximum, (delta_power + tau_power + _exponent(moved_tau),
                                          against_power + _exponent(against)))
    pair = jnp.where(pair > _ABSENT // 2, pair, 0)
    difference = (power2(jnp.broadcast_to(against, delta.shape), against_power - pair)
                  - power2(moved_tau, delta_power + tau_power - pair))
    common = jnp.maximum(pair + _exponent(difference), delta_power + _exponent(delta))
    common = jnp.where(common > _ABSENT // 2, common, 0)
    return power2(delta, delta_power - common) + power2(difference, pair - common), common


def _contracted(spec: str, left: jax.Array, right: jax.Array) -> jax.Array:
    """A contraction of `left` with `right`, at the reference's precision and `left.dtype`."""
    return float32_einsum(spec, left, right, precision=REFERENCE_PRECISION, preferred_element_type=left.dtype)


def _on_rows(summed, power, coefficient, at, below, estimated, by, tiles: int):
    """Accumulate `sum_k term * by_k` at a running row power with `log2(tiles)` headroom."""
    landed = _landing(estimated, by, -1, estimated.shape[-1])
    part = _contracted("bhgqk,bkhd->bhgqd", exp_scaled(coefficient, below, at + landed[..., None]), by)
    fresh = jnp.minimum(power, landed - (tiles - 1).bit_length())
    return power2(summed, (fresh - power)[..., None]) + power2(part, (fresh - landed)[..., None]), fresh


def _on_keys(coefficient, at, below, estimated, by, scale: float = 1.0):
    """Contract `sum_q term * by_q` at a per-key landing power and restore `scale` and power together."""
    power = _landing(estimated, by, (2, 3), estimated.shape[2] * estimated.shape[3])
    terms = exp_scaled(coefficient, below, at + power[:, :, None, None])
    return _scaled(_contracted("bhgqk,bhgqd->bkhd", terms, by), scale,
                   -jnp.moveaxis(power, 1, -1)[..., None])


def _scaled(landed: jax.Array, scale: float, power) -> jax.Array:
    """Multiply `landed` by `scale * 2**power` keeping `scale`'s exponent fused with `power`."""
    mantissa, exponent = math.frexp(scale)
    return power2(landed * mantissa, power + exponent)


def _summed_rows(terms: Callable, seed: jax.Array, tiles: int) -> tuple[jax.Array, jax.Array]:
    """Sum `sum_k z * exp(below) * 2**power` across key tiles at a running per-row power."""
    def step(summed, index):
        total, reached = summed
        coefficient, below, power = terms(index)
        bound = jnp.where((coefficient != 0) & jnp.isfinite(below),
                          _reach(below) + power + _exponent(coefficient), _NONE)
        widest = jnp.maximum(reached, jnp.max(bound, axis=-1))
        lifted, before = jnp.clip(100 - widest, -600, 600), jnp.clip(100 - reached, -600, 600)
        part = jnp.sum(exp_scaled(coefficient, below, power + lifted[..., None]), axis=-1)
        return (power2(total, lifted - before) + part, widest), None

    (total, reached), _ = _tiled(step, (seed, jnp.full(seed.shape, _NONE, jnp.int32)), tiles)
    return total, -jnp.clip(100 - reached, -600, 600)


def derivative(query, second, key, second_key, value, spans: KeySpans, held: Moments, dout: jax.Array, *,
               scale: float, tile: int = KEY_TILE, powers: jax.Array | None = None) -> tuple[jax.Array, ...]:
    """Tiled parallax backward returning `(dq, dsecond, dk, dsecond_key, dv)`."""
    call = _called(query, second, key, second_key, value, spans, scale, tile, powers)
    kv_heads = key.shape[2]
    wide = call.query.dtype
    g = _grouped(dout.astype(wide), kv_heads)
    over = jnp.where(held.total > 0, held.total, 1.0)
    level = jnp.where(jnp.isfinite(held.m), held.m, 0.0)
    queries, seconds_query = _grouped(query.astype(wide), kv_heads), _grouped(second.astype(wide), kv_heads)
    # The cotangent's products with the values held at its row's power over the pairs it sees
    # (`_row_bounds`): no operand scaled alone (a cotangent `[2^127, 2^-100]` over values `(0, 2^100)` keeps
    # `g · v = 1`).
    raise_gv = jnp.maximum(0, _row_bounds(g, call.value, spans, tile) - HELD)
    taken_g = power2(g, -raise_gv[..., None])

    def row(x):
        return x[..., None]

    def moving(index):
        # A tile's logits below the rows' maximum, its `g · v` at the held powers, and its keys and values.
        logits, seconds, values, keys = _tile(call, index * tile, tile)
        return logits, seconds, keys, logits - row(level), _contracted("bhgqd,bkhd->bhgqk", taken_g, values)

    def gv(index):
        _, _, _, below, moved = moving(index)
        return moved / row(over), below, jnp.zeros_like(moved, dtype=jnp.int32)

    tiles = call.key.shape[1] // tile
    # `g · a` as the walk's own weights take each `g · v` (`Σ w g · v`, each decayed whole), so a tail
    # weight's `g · v` is kept where the held units flushed it (`_summed_rows`).
    ga, ga_power = _summed_rows(gv, jnp.zeros(over.shape, over.dtype), tiles)

    def paired(logits, seconds, moved):
        # A tile's `τ` as its fraction and power, and `δ = g · v - g · a` at each pair's own power `2^E`
        # above the held units.
        seen = logits > -jnp.inf
        apart = jnp.where(seen, (seconds - row(held.centre[0])) - row(held.centre[1]), 0.0)
        fraction, exponent = jnp.frexp(apart)
        spot = jnp.maximum(_exponent(moved), row(_exponent(ga) + ga_power))
        spot = jnp.where(spot > _ABSENT // 2, spot, 0)
        delta = power2(moved, -spot) - power2(row(ga), row(ga_power) - spot)
        return seen, fraction, exponent - row(call.powers), delta, spot + row(raise_gv)

    def delta_tau(index):
        logits, seconds, _, below, moved = moving(index)
        _, fraction, tau_power, delta, delta_power = paired(logits, seconds, moved)
        return delta * fraction / row(over), below, delta_power + tau_power

    # `g · C = Σ w δ τ`, summed from the very terms the logits' coefficients take, where `g · C` from the
    # forward's covariance rounded apart from them and a row's coefficients summed short of 0.
    against, against_power = _summed_rows(delta_tau, jnp.zeros(over.shape, over.dtype), tiles)

    def step(sums, index):
        (dq, dq_power), (dr, dr_power) = sums
        logits, seconds, (keys, raw_keys), below, moved = moving(index)
        seen, fraction, tau_power, delta, delta_power = paired(logits, seconds, moved)
        logit, common = _logit_coefficient(delta, delta_power, fraction, tau_power, row(against),
                                           row(against_power))
        # A scale of 0 moves no logit: no query's or key's cotangent, never an overflowing coefficient
        # times 0.
        logit = jnp.zeros_like(logit) if scale == 0 else logit / row(over)
        values_power = jnp.maximum(1, tau_power)
        values_coefficient = (
            power2(jnp.ones_like(fraction), -values_power) - power2(fraction, tau_power - values_power)
        ) / row(over)
        second_coefficient = -delta / row(over)
        reach = jnp.where(seen, _reach(below), _NONE)
        terms = ((logit, common), (second_coefficient, delta_power), (values_coefficient, values_power))
        (logit_estimate, second_estimate, values_estimate) = (
            jnp.where(seen & (coefficient != 0), reach + power + _exponent(coefficient), _NONE)
            for coefficient, power in terms)
        # Over the row's keys: `dq` and `dr`, each carried at its row's running power.
        on_rows = (_on_rows(dq, dq_power, logit, common, below, logit_estimate, keys, tiles),
                   _on_rows(dr, dr_power, second_coefficient, delta_power, below, second_estimate, raw_keys,
                            tiles))
        # Over the key's queries: `dk`, `dk2` and `dV`, each at its key's own power.
        on_keys = (_on_keys(logit, common, below, logit_estimate, queries, scale),
                   _on_keys(second_coefficient, delta_power, below, second_estimate, seconds_query),
                   _on_keys(values_coefficient, values_power, below, values_estimate, g))
        return on_rows, on_keys

    def carried(x):
        return jnp.zeros(x.shape, x.dtype), jnp.full(x.shape[:-1], 250, jnp.int32)

    (dq, dr), per_tile = _tiled(step, (carried(call.query), carried(call.second)), tiles)

    def keyed(x):
        # `[tiles, B, tile, Hk, D]` back to `[B, K, Hk, D]`, its key extent stated so a zero-batch call
        # infers no axis from zero elements.
        return jnp.moveaxis(x, 0, 1).reshape(x.shape[1], x.shape[0] * x.shape[2], *x.shape[3:])[
            :, :key.shape[1]]

    dk, dk2, dv = map(keyed, per_tile)
    return (_ungrouped(_scaled(dq[0], scale, -dq[1][..., None])),
            _ungrouped(power2(dr[0], -dr[1][..., None])), dk, dk2, dv)


def attend(query: jax.Array, second: jax.Array, key: jax.Array, second_key: jax.Array, value: jax.Array,
           spans: KeySpans, *, scale: float | None = None) -> jax.Array:
    """Parallax attention (`walk`/`derivative` for primal and 1st-order VJP; `reference` higher orders)."""
    scale = logit_scale(query.shape[-1], scale)

    def primal(query, second, key, second_key, value, spans):
        return walk(query, second, key, second_key, value, spans, scale=scale)[0]

    def forward(query, second, key, second_key, value, spans):
        return walk(query, second, key, second_key, value, spans, scale=scale)

    def backward(saved, operands, dout, live):
        query, second, key, second_key, value, spans = operands
        held, powers = saved
        grads = derivative(query, second, key, second_key, value, spans, held, dout, scale=scale,
                           powers=powers)
        primals = (query, second, key, second_key, value)
        leaves = jax.tree.leaves((*(grad.astype(primal.dtype)
                                    for grad, primal in zip(grads, primals, strict=True)),
                                  zero_from_primal(spans)))
        return tuple(leaves[index] for index in live)

    def portable(query, second, key, second_key, value, spans):
        return reference(query, second, key, second_key, value, spans, scale=scale)

    rule = bind(Statement("test_parallax_holds_every_order", meaning=portable),
                Realization(primal, launch=True, forward=forward, pulled=backward, primal=primal))
    return rule(query, second, key, second_key, value, spans)


def reference(query: jax.Array, second: jax.Array, key: jax.Array, second_key: jax.Array, value: jax.Array,
              spans: KeySpans, *, scale: float | None = None) -> jax.Array:
    """Dense single-tile parallax reference, differentiable at every order."""
    scale = logit_scale(query.shape[-1], scale)
    keys = max(key.shape[1], 1)
    call = _called(query, second, key, second_key, value, spans, scale, keys)
    logits, seconds, values, _ = _tile(call, 0, keys)
    return _dense(jnp.dtype(query.dtype).name, logits, seconds, values, call.powers)


def _dense_value(dtype: str, logits, seconds, values, powers) -> jax.Array:
    return _output(moments(logits, seconds, values, powers), dtype)


def _dense_tangent(dtype: str, primals, tangents, value) -> jax.Array:
    """Combined tangent for `_dense` so value and covariance directions meet before rounding."""
    del value
    logits, seconds, values, powers = primals
    dlogits, dseconds, dvalues, _ = tangents

    def held(logits):
        return _dense_value(dtype, logits, seconds, values, powers)

    _, moved = jax.jvp(held, (logits,), (dlogits,))
    # The values' coefficients `w (1 - τ)`, each pair's product decayed with its weight (`exp_scaled`), held
    # below `2^126` by their row's power `2^E` where they pass it (none where they do not, so a small
    # direction meets them at their size), their contraction with the direction taken back by it after: a
    # coefficient past fp32 (`w τ` of `2^138`) meets a small direction, or its pullback a small cotangent,
    # before it would overflow.
    tile = _centred_tile(logits, seconds)
    seen, below, over, apart = tile.seen, tile.below, tile.over, tile.apart
    rows = powers[..., None]
    reach = jnp.where(seen & (apart != 0), _reach(below) + _exponent(apart) - rows, _NONE)
    power = jnp.maximum(jnp.max(reach, axis=-1, keepdims=True) - 126, 0)
    coefficients = (exp_scaled(jnp.broadcast_to(1.0 / over, below.shape), below, -power)
                    - exp_scaled(apart / over, below, -rows - power))
    valued = power2(_weighed(coefficients, dvalues), power)
    # The second products' direction the output's own contraction `Σ w (a - v) dt` over the values as they
    # are, as plain fp32 forms it, never the moments' values at their channel's power (a value of `2^124`
    # taken past fp32 and clamped moved the tangent below `2^120`).
    # The direction centred before it meets the values, `w (Σ w dt - dt)`, as plain fp32 forms it: one
    # contraction, never a mean's and a weighted sum's products apart (`2^128` before `3 · 2^126` met it).
    weights = jnp.where(seen, tile.masses / over, 0.0)
    wide = dseconds.dtype
    secondly = generation.linear_map(_second_moved, _second_pulled, (weights, values, rows.astype(wide)),
                                     dseconds)
    return moved + _ungrouped(valued + secondly).astype(dtype)


def _second_moved(residuals: tuple, direction: jax.Array) -> jax.Array:
    """Forward tangent `sum(w * (a - v) * dt)` in row-scaled units, restored after meeting `values`."""
    weights, values, rows = residuals
    centred = weights * (jnp.sum(weights * direction, axis=-1, keepdims=True) - direction)
    return power2(_weighed(centred, values), -rows)


def _second_pulled(residuals: tuple, cotangent: jax.Array) -> jax.Array:
    """Transpose of `_second_moved`: weight before centring so large cotangents cancel before rescaling."""
    weights, values, rows = residuals
    weighed = weights * _contracted("bhgqd,bkhd->bhgqk", cotangent, values)
    return power2(weights * jnp.sum(weighed, axis=-1, keepdims=True) - weighed, -rows)


_dense = contracted("test_parallax_holds_every_order")(
    surrogate(_dense_value, _dense_tangent, nondiff_argnums=(0,)))

