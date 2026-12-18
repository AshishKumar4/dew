"""Attention backward tile algebra: score hooks and slopes, off-anchor/split D deltas, dQ accumulators,
and dropout centring."""

import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra import rewritten
from dew.nn.kernels.templates.attention import TILED, Kind, differentiable, floating_params, shifted
from dew.nn.kernels.templates.attention_algebra import (
    PLAIN,
    WEIGHT_SHIFT,
    Parts,
    Recompute,
    anchor_split,
    expand,
    exponent,
    finite,
    hooked,
    inverse,
    normalized_rows,
    split_output,
    tiles_walked,
    weights_parts,
)
from dew.nn.precision import (
    Running,
    added_to,
    compensated_sum,
    compensates_loops,
    power2,
    running_sum,
    running_total,
    two_sum,
    uncontracted,
)


def tile_logits(score_mod, product: jax.Array, seen: jax.Array | None, q_pos, k_pos, params, *, scale: float,
                slopes: bool = False):
    """Scaled, hooked, and masked tile logits plus optional pointwise hook slopes."""
    logits, derivatives = scored(score_mod, product * scale, q_pos, k_pos, params, slopes=slopes)
    return where_seen(seen, logits, -jnp.inf), derivatives


def where_seen(seen: jax.Array | None, entries: jax.Array, unseen: float) -> jax.Array:
    """Replace unseen entries with `unseen`, or return `entries` unchanged when `seen` is None."""
    return entries if seen is None else jnp.where(seen, entries, unseen)


def scored(score_mod, logits, q_pos, k_pos, params, *, slopes: bool):
    """Apply `score_mod` in fp32 and, when `slopes=True`, return pointwise input/parameter slopes."""
    if score_mod is None:
        return logits, None
    if not slopes:
        return hooked(score_mod, logits, q_pos, k_pos, params).astype(jnp.float32), None
    floating = floating_params(params)

    def sloped(*inputs):
        # The hook's value and its slopes, one program the algebra pass rewrites before the tile places it
        # (docs/design/algebra.md §2): a hook's custom derivative is its rule's, applied in the trace.
        out, pull = jax.vjp(differentiable(score_mod, q_pos, k_pos, params, floating), *inputs)
        along = jax.linear_transpose(pull, out)

        def slope(index):
            [entries] = along(tuple(jnp.ones_like(x) if place == index else jnp.zeros_like(x)
                                    for place, x in enumerate(inputs)))
            return entries.astype(jnp.float32)

        differentiated = {index: slope(place + 1) for place, index in enumerate(floating)}
        return out.astype(jnp.float32), (slope(0), *(differentiated.get(index, jnp.zeros_like(logits))
                                                      for index in range(len(params))))
    return rewritten(sloped)(logits, *(params[index] for index in floating))


ROW_SUMS: Mapping[Kind, Callable[[jax.Array], jax.Array]] = MappingProxyType({
    Kind.HEAD: lambda x: x.sum(axis=-1), Kind.QUERY: lambda x: x.sum(axis=-1),
    Kind.KEY: lambda x: x.sum(axis=0)})
"""`pulled`'s sums of a tile `[bq, bk]`: a head's and a query's over its keys, a key's over its queries."""


def pulled(cotangents, slopes, seen, kinds: tuple[Kind, ...],
           sums: Mapping[Kind, Callable[[jax.Array], jax.Array]] = ROW_SUMS):
    """Pull `cotangents` through `score_mod` `slopes`, masking unseen entries before reducing by `kinds`."""
    if slopes is None:
        return cotangents, ()
    logits = where_seen(seen, cotangents * slopes[0], 0.0)
    pieces = []
    for slope, kind in zip(slopes[1:], kinds, strict=True):
        if kind in TILED:
            pieces.append(where_seen(seen, cotangents * slope, 0.0))
        elif kind in sums:
            pieces.append(sums[kind](where_seen(seen, cotangents * slope, 0.0)))
        else:
            pieces.append(None)
    return logits, tuple(pieces)


class OffAnchor(NamedTuple):
    """First-pass backward sums at the forward maximum, keeping the anchor key apart from `others`."""

    total: jax.Array
    others: jax.Array
    others_total: jax.Array
    own: jax.Array


def off_anchor_start(peak0: jax.Array, total0: jax.Array, maximum: jax.Array, width: int,
                     shift: jax.Array) -> tuple[OffAnchor, jax.Array]:
    """Initialize `OffAnchor` sums from the initial softmax state at `maximum` and row `shift`."""
    # The fold's maximum is the state's taken to base 2 and back, which may round it an ulp below.
    carried = jnp.where(peak0 == -jnp.inf, 0.0, jnp.exp(jnp.minimum(peak0 - maximum, 0.0)))
    state_total = total0 * carried
    nothing = jnp.zeros_like(total0)
    first = OffAnchor(power2(state_total, -shift), jnp.zeros((total0.shape[0], width), jnp.float32),
                      nothing, nothing)
    return first, state_total


def off_anchor_weights(logits: jax.Array, maximum: jax.Array, at_anchor: jax.Array,
                       dtype, shift: jax.Array, how: Recompute = PLAIN
                       ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Shifted weights, anchor-zeroed `dtype` weights, anchor weight, and subnormal-tail weights."""
    exponentials = below(logits, maximum, how)
    weight = expand(jnp.minimum(shift, WEIGHT_SHIFT), exponentials)
    small = jnp.where(exponentials < power2(jnp.float32(1.0), weight - 126.0), exponentials, 0.0)
    exponentials = power2(exponentials - small, -weight)
    rest, own = anchor_split(exponentials, at_anchor, dtype)
    return exponentials, rest, own, small.astype(dtype)


def off_anchor(state: OffAnchor, exponentials: jax.Array, rest: jax.Array, own: jax.Array,
               others: jax.Array, shift: jax.Array, small: jax.Array, small_others: jax.Array) -> OffAnchor:
    """Accumulate one key tile into `OffAnchor` at row `shift`."""
    beyond = jnp.minimum(shift, WEIGHT_SHIFT) - shift

    def taken(x, by=beyond):
        return power2(x, by if x.ndim == by.ndim else expand(by, x))

    small_total = taken(small.astype(jnp.float32).sum(axis=-1), -shift)
    return OffAnchor(state.total + taken(exponentials.sum(axis=-1)) + small_total,
                     state.others + taken(others) + taken(small_others, -shift),
                     state.others_total + taken(rest.astype(jnp.float32).sum(axis=-1)) + small_total,
                     state.own + taken(own))


def summed_rows(a: jax.Array, b: jax.Array) -> jax.Array:
    """Dot product of `a` and `b` along the last axis."""
    return jnp.sum(a * b, axis=-1)


def read(sums: jax.Array, cotangent: jax.Array) -> jax.Array:
    """Zero out `sums` where `cotangent == 0` so unseen infinite value columns do not poison `D`."""
    return jnp.where(cotangent == 0, 0.0, sums)


def nearer_centre(anchor: jax.Array, about_anchor: jax.Array, about_zero: jax.Array, key_index: jax.Array
                  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Choose the smaller-magnitude residual between anchor-centred and zero-centred `D`."""
    anchored = jnp.abs(about_anchor) <= jnp.abs(about_zero)
    return (jnp.where(anchored, anchor, 0.0), jnp.where(anchored, about_anchor, about_zero),
            jnp.where(anchored, key_index, -1))


def off_anchor_delta(state: OffAnchor, anchor_value: jax.Array, dout: jax.Array, state_total: jax.Array,
                     mean0: jax.Array, key_index: jax.Array, shift: jax.Array, *,
                     rows: Callable[[jax.Array, jax.Array], jax.Array]
                     ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute `(centre, D - centre, anchor_index)` from `OffAnchor` sums using `rows` for `· dO`."""
    cotangent = dout.astype(jnp.float32)
    anchor_value = anchor_value.astype(jnp.float32)
    anchor = rows(anchor_value, cotangent)
    over = inverse(state.total)
    state_weight = power2(state_total, -shift) * over
    others = state.others * expand(over, state.others)
    own = expand(state.own * over, anchor_value)
    others_total = expand(state.others_total * over, anchor_value)
    about_zero = rows(read(others + own * anchor_value, cotangent), cotangent) + state_weight * mean0
    about_anchor = (rows(read(others - others_total * anchor_value, cotangent), cotangent)
                    + state_weight * (mean0 - anchor))
    return nearer_centre(anchor, about_anchor, about_zero, key_index)


def split_delta(others: jax.Array, own: jax.Array, others_total: jax.Array, total: jax.Array,
                state_total: jax.Array, anchor_value: jax.Array, dout: jax.Array,
                key_index: jax.Array, shift: jax.Array, *,
                rows: Callable[[jax.Array, jax.Array], jax.Array], dropped: float = 1.0, power: float = 1.0,
                together: bool = False) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute `(centre, D - centre, anchor_index)` from forward split residuals; `together=True` stacks the
    three `B` numerators into one XLA reduction."""
    multiplier = np.float32(dropped)
    over = jnp.where(normalized_rows(shift), 1.0, inverse(power2(total, -shift)))
    # The state's weight in one division: past 2^126 a total's inverse is subnormal, which flushes to 0,
    # losing the state's share of D about the anchor.
    state_weight = jnp.where(total > 0, state_total / jnp.where(total > 0, total, 1.0), 0.0)
    cotangent = dout.astype(jnp.float32)
    anchor_value = anchor_value.astype(jnp.float32)
    mean = others * expand(over, others)

    def centred(others: jax.Array, unit) -> tuple[jax.Array, jax.Array, jax.Array]:
        # D's centre and numerators about it and about 0, each term in the units `unit` of `others`, the
        # anchor's product scaled on whichever factor cannot overflow `unit` (2^80 * 2^53 -> inf before a zero
        # or tiny dO, while 2^-126 * 2^-40 rounded to 0 before 2^53).
        own_held, others_held = own * over * unit, others_total * over * unit
        if isinstance(unit, float):
            anchor = rows(read(anchor_value, cotangent), cotangent)
        else:
            scale = expand(unit, anchor_value)
            small = jnp.abs(anchor_value) < 1.0
            lhs = jnp.where(small, anchor_value * scale, anchor_value)
            rhs = jnp.where(small, cotangent, cotangent * scale)
            anchor = rows(read(lhs, rhs), rhs)
        terms = (others, split_output(others, own_held, anchor_value),
                 others - expand(others_held, anchor_value) * anchor_value)
        if together:
            numerators = jnp.stack(terms, axis=-2)
            stacked = jnp.broadcast_to(cotangent[..., None, :], numerators.shape)
            others_dot, about_zero_combined, off_anchor_combined = jnp.moveaxis(
                rows(read(numerators, stacked), stacked), -1, 0)
        else:
            others_dot, about_zero_combined, off_anchor_combined = (
                rows(read(term, cotangent), cotangent) for term in terms)
        about_zero = jnp.where(finite(about_zero_combined), about_zero_combined,
                               others_dot + (own * over) * anchor)
        off_anchor = jnp.where(finite(off_anchor_combined), off_anchor_combined,
                               others_dot - (others_total * over) * anchor)
        return anchor, off_anchor - state_weight * anchor, about_zero

    if dropped == 1.0:
        return nearer_centre(*centred(mean, 1.0), key_index)
    # A dropping call's: in the units its sums hold (its power, `algebra.Forward.units`; a normalized row's,
    # an output's, the multiplier), contracted with dO before they come out, so a mean they take below fp32's
    # least subnormal keeps its bits (2^-126 at a weight of e^-22 and a power of 2^53, where dQ would round
    # to 0 instead of -2.79e-10; a normalized row's divided by 2^53 first); where those pass fp32's largest,
    # the units taken out first, after the total where the mean is finite, else in one division with it
    # (18 * 2^126 over 4).
    held = jnp.where(normalized_rows(shift), multiplier, np.float32(power))
    divisor = jnp.where(normalized_rows(shift), multiplier, power2(total, -shift) * np.float32(power))
    divided = others / expand(jnp.where(finite(divisor) & (divisor > 0), divisor, 1.0), others)
    in_units = centred(mean, held)
    taken = jnp.where(normalized_rows(shift), np.float32(1 / dropped), np.float32(1 / power))
    plain = centred(jnp.where(finite(mean), mean * expand(taken, mean), divided), 1.0)
    kept = finite(in_units[0]) & finite(in_units[1]) & finite(in_units[2])
    centre, about_anchor, about_zero = (jnp.where(kept, held_term, plain_term)
                                        for held_term, plain_term in zip(in_units, plain, strict=True))
    anchor, delta, chosen = nearer_centre(centre, about_anchor, about_zero, key_index)
    factor = jnp.where(kept, multiplier / held, multiplier)
    return anchor * factor, delta * factor, chosen


def output_delta(out: jax.Array, dout: jax.Array, shift: jax.Array, *,
                 rows: Callable[[jax.Array, jax.Array], jax.Array] = summed_rows) -> jax.Array:
    """Each query's `D = rowsum(dO ⊙ O)` `[B, H, Q]` directly from `[B, Q, H, Dv]` output and cotangent,
    taking `out` beneath its head's `shift` `[B, H]` inside one fused reduction without materializing a
    transposed fp32 `output_split` buffer (`split_delta`)."""
    o = shifted(out.astype(jnp.float32), -shift[:, None, :, None])
    d = dout.astype(jnp.float32)
    return jnp.swapaxes(rows(read(o, d), d), 1, 2)


def split_mass(own: jax.Array, others_total: jax.Array, total: jax.Array, shift: jax.Array) -> jax.Array:
    """Keys' share of each query's softmax weight from forward split residuals."""
    over = jnp.where(normalized_rows(shift), 1.0, inverse(power2(total, -shift)))
    return (own + others_total) * over


class DqSums(NamedTuple):
    """Per-query dQ accumulators, cotangent/weight sums, hook grads, and exponent-scaled `keyed` mean."""

    dq: jax.Array
    residual: jax.Array
    mass: jax.Array
    grads: tuple[jax.Array, ...]
    weighed: tuple[jax.Array, ...]
    keyed: jax.Array
    keyed_mass: jax.Array
    keyed_shift: jax.Array


NO_SHIFT = -1024.0
"""Empty-sum exponent below any composed coefficient exponent so `power2(0, NO_SHIFT)` stays zero."""


def no_dq_sums(rows: int, width: int, kinds: int) -> DqSums:
    """Zero-initialized `DqSums` with `NO_SHIFT` for `rows` queries and `kinds` summed hook parameters."""
    nothing = jnp.zeros((rows,), jnp.float32)
    zeros = jnp.zeros((rows, width), jnp.float32)
    params = (nothing,) * kinds
    return DqSums(zeros, nothing, nothing, params, params, zeros, nothing,
                  jnp.full((rows,), NO_SHIFT, jnp.float32))


def _split(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Decompose `x` into `(mantissa in (0.5, 1], power_of_two_exponent)` (zeros map to `(0, 0)`)."""
    exponent = jnp.where(x != 0, jnp.ceil(jnp.log2(jnp.where(x != 0, jnp.abs(x), 1.0))), 0.0)
    return power2(x, -exponent), exponent


def _static_split(x: float) -> tuple[np.float32, np.float32]:
    """Static Python counterpart of `_split` so kernels receive compile-time fp32 constants."""
    value = np.float32(x)
    if value == 0:
        return value, np.float32(0.0)
    exponent = math.ceil(math.log2(abs(float(value))))
    # In Python's double, where 2^-exponent of a subnormal scale is no fp32 overflow.
    return np.float32(math.ldexp(float(value), -exponent)), np.float32(exponent)


def exponent_product(mantissa: jax.Array, exponent: jax.Array) -> jax.Array:
    """`mantissa * 2**exponent`, returning exact zero when `mantissa == 0`."""
    return jnp.where(mantissa == 0, 0.0, power2(mantissa, exponent))


def row_summed(values: jax.Array) -> jax.Array:
    """A tile's sum along its keys (`dq_rows`' `row_sum`'s default): a row's."""
    return values.sum(axis=-1)


def dq_rows(sums: DqSums, weights: jax.Array, cotangents: jax.Array, slopes, seen: jax.Array | None, *,
            kinds: tuple, summed: tuple, row_sum: Callable[[jax.Array], jax.Array] = row_summed) -> DqSums:
    """Accumulate row sums of cotangents, weights, and HEAD/QUERY hook pullbacks into `sums`: the cotangents'
    and the weights' by `row_sum` (a walk's own partial sums, `row_summed` a row's)."""
    def summed_rows(values: jax.Array, totals: tuple[jax.Array, ...]) -> tuple[jax.Array, ...]:
        if slopes is None or not any(summed):
            return totals
        return tuple(
            total + ROW_SUMS[kind](where_seen(seen, values * slope, 0.0)) if row else total
            for total, row, slope, kind in zip(totals, summed, slopes[1:], kinds, strict=True))

    grads = summed_rows(cotangents, sums.grads)
    weighed = summed_rows(weights, sums.weighed)
    residual, mass = sums.residual + row_sum(cotangents), sums.mass + row_sum(weights)
    return sums._replace(residual=residual, mass=mass, grads=grads, weighed=weighed)


def keyed_terms(sums: DqSums, weights: jax.Array, prior: jax.Array, *, scale: float, dtype,
                rows: bool = False) -> tuple[DqSums, Parts]:
    """Unhooked accurate-form keyed sums: normalized weights parts with `scale` kept in mass/shift."""
    scale_mantissa, scale_exponent = _static_split(scale)
    keyed = weights_parts(weights * expand(inverse(prior), weights), dtype, rows)
    return (sums._replace(keyed_mass=jnp.full_like(sums.keyed_mass, scale_mantissa),
                          keyed_shift=jnp.full_like(sums.keyed_shift, scale_exponent)), keyed)


def dq_issued(sums: DqSums, weights: jax.Array, cotangents: jax.Array, slopes, seen: jax.Array | None, dtype,
              prior: jax.Array, *, scale: float, kinds: tuple, summed: tuple, accurate: bool,
              rows: bool = False, row_sum: Callable[[jax.Array], jax.Array] = row_summed
              ) -> tuple[DqSums, jax.Array, tuple[jax.Array | None, Parts] | None]:
    """Update `DqSums` row fields (`dq_rows`, by `row_sum`) and return scaled cotangents plus optional
    `(factor, keyed_parts)`."""
    terms = dq_rows(sums, weights, cotangents, slopes, seen, kinds=kinds, summed=summed, row_sum=row_sum)
    parts = (cotangents if slopes is None else where_seen(seen, cotangents * slopes[0], 0.0)) * scale
    if not accurate:
        return terms, parts, None
    if slopes is None:
        terms, keyed = keyed_terms(terms, weights, prior, scale=scale, dtype=dtype, rows=rows)
        return terms, parts, (None, keyed)
    pulled_weights = where_seen(seen, weights * slopes[0], 0.0)
    # The tile's coefficients against the keys, `pulled weight · scale / prior`, joined into the running
    # mean as a softmax's sums are joined under a running maximum. Each is held at its row's power of two,
    # never formed whole where it would overflow (a hook's slope near fp32's largest): the row's largest
    # weight's exponent plus the scale's and the prior's, its mantissa at most one; the running mass and
    # the tile's are brought to the larger exponent and the mean taken to their sum. One exponent a row,
    # not one an entry: an entry far below its row's largest is far below the correction's rounding.
    row_top = jnp.max(jnp.abs(pulled_weights), axis=-1)
    _, top_exponent = _split(row_top)
    scale_mantissa, scale_exponent = _static_split(scale)
    prior_mantissa, prior_exponent = _split(inverse(prior))
    tile_shift = jnp.where(row_top > 0, top_exponent + scale_exponent + prior_exponent, NO_SHIFT)
    keyed_shift = jnp.maximum(sums.keyed_shift, tile_shift)
    before = power2(sums.keyed_mass, sums.keyed_shift - keyed_shift)
    taken = expand(scale_exponent + prior_exponent - keyed_shift, pulled_weights)
    coefficients = power2(pulled_weights, taken) * expand(scale_mantissa * prior_mantissa, pulled_weights)
    keyed_mass = before + jnp.abs(coefficients).sum(axis=-1)
    over = inverse(keyed_mass)
    return (terms._replace(keyed_mass=keyed_mass, keyed_shift=keyed_shift), parts,
            (before * over, weights_parts(coefficients * expand(over, coefficients), dtype, rows)))


def dq_denominator(prior: jax.Array, state_total: jax.Array, key_mass: jax.Array):
    """The step's denominator and ratio to the forward's, also the fast dQ-only finish."""
    total = jnp.where(prior != prior, prior, state_total + key_mass)
    return total, jnp.where(total > 0, prior / jnp.where(total > 0, total, 1.0), 0.0)


def unit_exponents(dout: jax.Array, value: jax.Array, scale: float, *, accurate: bool, keys: jnp.dtype,
                   reach: float = 1.0, per_head: bool = False) -> jax.Array | None:
    """Per-query (or per-head) negative power-of-two scale lifting small accurate bf16 score cotangents
    above bf16 subnormals; None when not accurate bf16."""
    if not accurate or jnp.dtype(keys) != jnp.bfloat16:
        return None
    largest = jnp.max(jnp.sum(jnp.abs(value.astype(jnp.float32)), axis=-1))
    bound = jnp.max(jnp.abs(dout.astype(jnp.float32)), axis=-1) * (2.0 * abs(scale) * reach) * largest
    if per_head:
        bound = jnp.broadcast_to(jnp.max(bound, axis=1, keepdims=True), bound.shape)
    raised = jnp.minimum(jnp.ceil(jnp.log2(jnp.where(bound > 0, bound, 1.0))), 0.0)
    return jnp.where(finite(raised), raised, 0.0)


def unit_scaled(x: jax.Array, exponent: jax.Array, sign: int = -1) -> jax.Array:
    """Scale `x` by `2**(sign * exponent)` along leading axes, preserving `x.dtype`."""
    raised = jax.lax.broadcast_in_dim(sign * exponent, x.shape, tuple(range(exponent.ndim)))
    return power2(x.astype(jnp.float32), raised).astype(x.dtype)


def unit_restored_grads(grads, kinds, rows: jax.Array) -> list[jax.Array]:
    """Undo `unit_scaled` on HEAD and QUERY hook gradients from a unit-scaled dQ pass."""
    return [unit_scaled(grad, jnp.broadcast_to(rows[None, :, :, 0], grad.shape[:3]), 1) if kind == Kind.HEAD
            else unit_scaled(grad, rows, 1) for grad, kind in zip(grads, kinds, strict=True)]


def dq_finish(sums: DqSums, prior: jax.Array, state_total: jax.Array, peak0: jax.Array,
              shares: tuple[jax.Array, jax.Array], peak: jax.Array, anchor: jax.Array, delta: jax.Array, *,
              accurate: bool, offset: jax.Array | None = None):
    """Finalize `dQ`, one-step refined `(delta, lost)`, denominator, key weight share, and hook gradients:
    `lost`, what the refined D's roundings lost, compensated (`two_sum`) in an `accurate` call alone, zero in
    a fast one, whose D is its plain sum (the reference's)."""
    total, ratio = dq_denominator(prior, state_total, sums.mass)
    over = inverse(total)
    mass, residual = sums.mass * over, sums.residual * ratio
    refined, below = refinement(residual, mass, peak0, shares, peak, total, anchor, delta, accurate=accurate)
    if offset is not None:
        refined = refined - offset
    grads = tuple(grad * ratio - refined * (weighed * over)
                  for grad, weighed in zip(sums.grads, sums.weighed, strict=True))
    if not accurate:
        return (sums.dq * expand(ratio, sums.dq), delta + refined, jnp.zeros_like(delta), total, mass,
                grads)
    refined_delta, lost = two_sum(delta, refined)
    lost = lost + below
    # refined · mass · 2^shift · keyed, each factor's mantissa and exponent apart (`_split`), so no partial
    # product overflows or flushes where the correction is in range.
    refined_mantissa, refined_exponent = _split(refined)
    keyed_mantissa, keyed_exponent = _split(sums.keyed)
    correction = exponent_product(
        expand(refined_mantissa * sums.keyed_mass, sums.keyed) * keyed_mantissa,
        expand(refined_exponent + sums.keyed_shift, sums.keyed) + keyed_exponent)
    dq = (sums.dq - correction) * expand(ratio, sums.dq)
    return dq, refined_delta, lost, total, mass, grads


def safe_peak(peak: jax.Array) -> jax.Array:
    """Map `-inf` (empty row) to `+inf` so unclamped `exp(logits - peak)` evaluates to 0."""
    return jnp.where(peak == -jnp.inf, jnp.inf, peak)


def below(logits: jax.Array, peak: jax.Array, how: Recompute = PLAIN, *, safe: bool = False) -> jax.Array:
    """Recomputed unnormalized weights `exp(logits - peak)` in `how`'s units."""
    return jnp.exp(exponent(logits, peak, how, safe=safe))


def normalized(logits: jax.Array, peak: jax.Array, inverse_total: jax.Array, how: Recompute = PLAIN, *,
               safe: bool = False) -> tuple[jax.Array, jax.Array]:
    """Recomputed `(unnormalized_weights, normalized_weights)` in fp32."""
    exponentials = below(logits, peak, how, safe=safe)
    return exponentials, exponentials * expand(inverse_total, exponentials)


def dropped_products(products: jax.Array, multiplier: jax.Array | None) -> jax.Array:
    """Apply dropout `multiplier` uncontracted so every centre and cotangent sees the same rounding."""
    if multiplier is None:
        return products
    (dropped,) = uncontracted(products * multiplier)
    return dropped


def refinement(residual: jax.Array, mass: jax.Array, peak0: jax.Array, shares: tuple[jax.Array, jax.Array],
               peak: jax.Array, total: jax.Array, anchor: jax.Array, delta: jax.Array, *, accurate: bool
               ) -> tuple[jax.Array, jax.Array]:
    """One-step refinement `(delta_shift, lost_ulp)` driving total score cotangents (keys + state) to 0: the
    state's share of the residual added compensated (`two_sum`, its low part `lost_ulp`) in an `accurate`
    call alone, a fast one's its plain sum, losing none it states."""
    carried = jnp.where(peak0 == -jnp.inf, 0.0, jnp.exp(jnp.minimum(peak0 - peak, 0.0)))
    weight = (shares[0] * carried) * inverse(total)
    state = (shares[1] - (anchor + delta)) * weight
    whole_mass = mass + weight
    held = whole_mass > 0
    divisor = jnp.where(held, whole_mass, 1.0)
    if not accurate:
        return jnp.where(held, (residual + state) / divisor, 0.0), jnp.zeros_like(residual)
    whole_residual, below = two_sum(residual, state)
    return jnp.where(held, whole_residual / divisor, 0.0), jnp.where(held, below / divisor, 0.0)


class Centre(NamedTuple):
    """First-pass dropout centring sums about the anchor product and about zero at `centre_scale`."""

    centre: jax.Array
    residual: Running
    zero: Running
    mass: Running


def centre_scale(keys: int) -> float:
    """Exponent `-(2 + ceil(log2(keys)))` keeping centred dropout sums finite for any finite input."""
    return -(2.0 + math.ceil(math.log2(max(keys, 1))))


def centre_start(centre: jax.Array) -> Centre:
    """Zero-initialized `Centre` about `centre`."""
    return Centre(centre, *(running_sum(centre.shape, jnp.float32) for _ in range(3)))


def centre_step(state: Centre, weights: jax.Array, products: jax.Array, seen: jax.Array,
                at_anchor: jax.Array, exponent: float) -> Centre:
    """Accumulate one key tile into dropout `Centre` at `2**exponent`, zeroing the anchor entry."""
    # The scale a Python float, exact (`centre_scale`'s exponent is within fp32's normal range), so no
    # scalar arithmetic runs in a kernel (Mosaic GPU holds no rank-0 vector).
    factor = 2.0 ** exponent
    scaled = products * factor

    def row_sum(values):
        values = jnp.where(seen, values, 0.0)
        return compensated_sum(values, (values.ndim - 1,)) if compensates_loops() else values.sum(axis=-1)

    centred = jnp.where(at_anchor, 0.0, weights * (scaled - expand(state.centre * factor, scaled)))
    return Centre(state.centre, added_to(state.residual, row_sum(centred)),
                  added_to(state.zero, row_sum(weights * scaled)), added_to(state.mass, row_sum(weights)))


def centre_finish(state: Centre, state_total: jax.Array, initial: jax.Array, exponent: float,
                  key_index: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Finalize dropout `(anchor, D - anchor, chosen_index)` from `Centre` sums."""
    k = jnp.asarray(exponent, jnp.float32)
    total = running_total(state.mass) + state_total
    divisor = jnp.where(total > 0, total, 1.0)
    share = state_total / divisor

    def mean(summed: Running, centre: jax.Array) -> jax.Array:
        # Taken back in the division where the total holds it (a scaled mean below fp32's least normal lost
        # bits, a state of 2^126 beside products of 1), at the scale where it does not.
        direct = running_total(summed) / power2(divisor, k) + share * (initial - centre)
        scaled = running_total(summed) / divisor + share * (power2(initial, k) - power2(centre, k))
        scaled = power2(scaled, -k)
        return jnp.where(total > 0, jnp.where(finite(direct), direct, scaled), 0.0)

    about_anchor, about_zero = mean(state.residual, state.centre), mean(state.zero, jnp.zeros_like(total))
    # A residual past fp32's largest about the centre takes zero's, which holds D whole.
    return nearer_centre(state.centre, jnp.where(finite(about_anchor), about_anchor, jnp.inf), about_zero,
                         jnp.where(total > 0, key_index, -1))


def dropout_centre(lo, hi, terms: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array, jax.Array]],
                   keys: int, centre: jax.Array, key_index: jax.Array, state_total: jax.Array,
                   initial: jax.Array, *,
                   most: int | None = None) -> tuple[jax.Array, jax.Array, jax.Array]:
    """First-pass dropout centring walk over key tiles `[lo, hi)` returning `(anchor, delta, chosen)`."""
    exponent = centre_scale(keys)

    def step(j, state):
        weights, products, seen, columns = terms(j)
        return centre_step(state, weights, products, seen, columns == key_index[:, None], exponent)

    centred = tiles_walked(lo, hi, step, centre_start(centre), most)
    return centre_finish(centred, state_total, initial, exponent, key_index)
