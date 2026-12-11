"""Attention template algebra (kernel-templates.md §3): pure tile-level softmax, scaling,
compensation, merging, and cotangent-product ops shared across all mainloops."""

import dataclasses
import functools
import math
from collections.abc import Callable, Iterator, Mapping
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from dew.algebra import derive, means, scaled, walks, windows
from dew.algebra.forms import Accumulated, Added, Derived, Merged
from dew.algebra.walks import Operand
from dew.nn.float_bits import TWO_FACTOR_REACH, binade_of, raised_exactly, stored_zero
from dew.nn.kernels import tuning
from dew.nn.kernels.templates import bodies, layout, product
from dew.nn.kernels.templates.attention import (
    LN2,
    LOG2E,
    NATURAL,
    REFERENCE_PRECISION,
    Capped,
    Draw,
    Hooks,
    Initial,
    coded,
    dropped_reach,
    drops_in_place,
    kept,
    kept_value,
    saturated,
    within,
)
from dew.nn.kernels.templates.narrowing import narrowing_settled
from dew.nn.precision import (
    correctly_rounded_divide,
    float32_einsum,
    lowered_divide,
    power2,
    scalar_power2,
    two_product,
    two_sum,
)


def _built_in_capped(score_mod) -> Capped | None:
    """`score_mod`'s built-in `Capped` softcap, unwrapping `tuning.Prepared`; None for subclasses."""
    source = score_mod.source if isinstance(score_mod, tuning.Prepared) else score_mod
    return source if isinstance(source, Capped) and type(source) is Capped else None


def folds(scale: float, prescale: float, *, natural: bool, score_mod) -> bool:
    """Whether a call folds log2(e) into its logits' scale for exp2 (`Forward.base2`), from `scale` and
    `prescale`: factor below 1 in fp32, not `natural`, and either no score hook or a bounded built-in
    `Capped` softcap. One owner, read by `attention_mosaic.MosaicForward`."""
    if natural:
        return False
    if (capped := _built_in_capped(score_mod)) is not None:
        cap = abs(float(capped.softcap))
        scaled = abs(float(np.float32(scale * capped.reciprocal))) if cap else 0.0
        return 0.0 < scaled < 1e30 and cap * LOG2E < FOLD_REACH
    factor = abs(float(np.float32(scale * prescale * LOG2E)))
    return score_mod is None and factor < 1.0


@dataclasses.dataclass(frozen=True)
class Forward:
    """Static trace-time specialization for an attention forward walk."""

    form: str
    keys: int
    ids: bool
    scale: float
    score_mod: Callable | None = None
    natural: bool = NATURAL
    headroom: bool = False
    initial: bool = False
    scaled: bool = False
    queries: int | None = None
    compensated: bool = False
    prescale: float = 1.0
    walked_keys: int | None = None
    approximate: bool = True
    rounds: float | None = None
    subtracted: bool = False
    dropped: float = 1.0
    units: float = 1.0
    largest: DTypeLike | None = None
    narrowed: DTypeLike | None = None
    registered: bool = False
    excluded: bool = True

    @property
    def reach(self) -> float:
        return dropped_reach(self.dropped)

    @property
    def raw(self) -> bool:
        """Whether logits stay unscaled until subtraction `(s - m) * scale` so the max weight is exact 1."""
        low, high = RAW_SCALES
        kept = (self.subtracted and self.base2) or (self.natural and not self.initial)
        return kept and not self.scaled and self.score_mod is None and low <= self.scale <= high

    @property
    def reaches(self) -> bool:
        """Whether folded logits can exceed `FOLD_REACH` and require a natural rewalk."""
        cap = _built_in_capped(self.score_mod)
        bounded = cap is not None and abs(float(cap.softcap)) * LOG2E < FOLD_REACH
        return self.base2 and not self.raw and not bounded

    @property
    def base2(self) -> bool:
        """Whether logits fold `log2(e)` for `exp2` (`folds`)."""
        return folds(self.scale, self.prescale, natural=self.natural, score_mod=self.score_mod)

    @property
    def factor(self) -> float:
        return float(np.float32(1.0 if self.raw else self.scale * LOG2E if self.base2 else self.scale))

    @property
    def guarded(self) -> bool:
        return (self.keys == 0 or self.form == "spans" or self.score_mod is not None
                or self.queries is not None)

    @property
    def massless_nan(self) -> bool:
        return not self.excluded and self.keys > 0 and not self.initial

    def power(self, x: jax.Array) -> jax.Array:
        """Step exponential in `spec`'s units (`exp2`/`fold_exp` folded, `jnp.exp`, or `natural_exp`)."""
        if self.base2:
            return fold_exp(x, self.scale * LOG2E) if self.raw else jnp.exp2(x)
        if not self.natural and not self.approximate:
            return jnp.exp(x)
        return natural_exp(x, self.scale) if self.raw else natural_exp(x)

    def raised(self, x: jax.Array, k: jax.Array) -> jax.Array:
        """`power(x) * 2^k` (`k in [0, 63]`) without flushing through fp32 subnormals."""
        if self.base2:
            return jnp.exp2((x * np.float32(self.scale * LOG2E) if self.raw else x) + k)
        if not self.natural and not self.approximate:
            half = jnp.exp(x * np.float32(0.5))
            return power2(half, k, reach=TWO_FACTOR_REACH) * half
        return natural_exp(x, self.scale if self.raw else 1.0, offset=k)

    @property
    def unit(self) -> float:
        return self.scale if self.raw else LN2 if self.base2 else 1.0

    def naturalized(self, m: jax.Array) -> jax.Array:
        return m * self.unit if self.raw or self.base2 else m


class Recompute(NamedTuple):
    factor: float | None = None
    exact: bool = False


def recompute(spec: Forward) -> Recompute:
    return Recompute(spec.scale if spec.raw else None, spec.natural)


PLAIN = Recompute()


def exponent(logits: jax.Array, peak: jax.Array, how: Recompute = PLAIN, *, safe: bool = False) -> jax.Array:
    peak = expand(peak, logits)
    if safe and how == PLAIN:
        return logits - peak
    if how.factor is not None:
        return jnp.minimum(logits - peak, 0.0) * how.factor
    if how.exact:
        return jnp.where(logits < peak, logits - peak, 0.0)
    return jnp.minimum(logits - peak, 0.0)


def finite(x: jax.Array) -> jax.Array:
    # Mosaic GPU warpgroup lowering lacks `is_finite`.
    return jnp.abs(x) < jnp.inf


def largest_of(value_dtype: DTypeLike, hooks: Hooks) -> DTypeLike | None:
    stated = hooks.initial is None or hooks.initial.valueless
    return value_dtype if hooks.drop is None and hooks.rounds is None and stated else None


def infinite(x: jax.Array) -> jax.Array:
    return jnp.abs(x) == jnp.inf


def expand(x: jax.Array, like: jax.Array) -> jax.Array:
    return jax.lax.broadcast_in_dim(x, like.shape, tuple(range(x.ndim)))


def across(x: jax.Array, like: jax.Array) -> jax.Array:
    return jax.lax.broadcast_in_dim(x, like.shape, tuple(range(like.ndim - x.ndim, like.ndim)))


class Coords(NamedTuple):
    """Per-tile coordinates, optional span intervals, document IDs, and dropout draw."""

    q_pos: jax.Array
    k_pos: jax.Array
    spans: tuple[tuple[jax.Array, jax.Array], ...] | None = None
    ids: tuple[jax.Array, jax.Array] | None = None
    drop: Draw | None = None
    keys_first: bool = False
    tile_keys: int | None = None
    key_start: jax.Array | None = None
    key_offsets: jax.Array | None = None
    drop_at: tuple[jax.Array, jax.Array] | None = None

    def queries(self, x: jax.Array, like: jax.Array) -> jax.Array:
        return across(x, like) if self.keys_first else expand(x, like)

    def keys(self, x: jax.Array, like: jax.Array) -> jax.Array:
        return expand(x, like) if self.keys_first else across(x, like)

    def query_places(self) -> jax.Array:
        tile = jnp.broadcast_to(self.q_pos, jnp.broadcast_shapes(self.q_pos.shape, self.k_pos.shape))
        return jnp.max(tile, axis=0 if self.keys_first else -1)

    @property
    def key_axis(self) -> int:
        return 0 if self.keys_first else -1

    def key_count(self, like: jax.Array) -> int:
        return like.shape[self.key_axis] if self.tile_keys is None else self.tile_keys

    def hooked(self, score_mod: Callable | None) -> Callable | None:
        return layout.transposed(score_mod) if self.keys_first and score_mod is not None else score_mod


def intervals(start: jax.Array, end: jax.Array) -> tuple[tuple[jax.Array, jax.Array], ...]:
    if start.ndim == 1:
        return ((start, end),)
    return tuple((start[:, run], end[:, run]) for run in range(start.shape[-1]))


class Low(NamedTuple):
    acc: jax.Array
    total: jax.Array


class Scale(NamedTuple):
    exponent: jax.Array
    bound: jax.Array


class Partial(NamedTuple):
    """Running online-softmax state `(acc, m, total)` with optional `Scale` and compensated `Low`."""

    acc: Any
    m: jax.Array
    total: jax.Array
    scale: Scale | None = None
    low: Low | None = None


SCALED_WALK = None
HEADROOM = 127
BOUND_UNIT = 64
SMALL_SHIFT = 63
WEIGHT_SHIFT = 64
LEAST_NORMAL = float(jnp.finfo(jnp.float32).tiny)


def exponent_of(bound: jax.Array, binades: float = 0.0) -> jax.Array:
    log = jnp.ceil(jnp.log2(jnp.where(bound > 0, bound, 1.0)) + binades) + (BOUND_UNIT - HEADROOM)
    return jnp.where((bound > 0) & finite(log) & (log > 0), log, 0.0)


def no_scale(rows: int) -> Scale:
    nothing = jnp.zeros((rows,), jnp.float32)
    return Scale(nothing, nothing)


ROWS = ("m", "total")


def exported_rows(scaled: bool) -> int:
    return len(ROWS) + (len(Scale._fields) if scaled else 0)


def exported(state: Partial) -> tuple[jax.Array, ...]:
    return state.acc, *(getattr(state, name) for name in ROWS), *(state.scale or ())


def imported(parts: tuple[jax.Array, ...]) -> Partial:
    acc, *rows = parts
    named = dict(zip(ROWS, rows[:len(ROWS)], strict=True))
    scale = rows[len(ROWS):]
    return Partial(acc, **named, scale=Scale(*scale) if scale else None)


LEAST = float(jnp.finfo(jnp.float32).min)


def no_keys(total: jax.Array) -> jax.Array:
    """Whether each row of a state's denominator `total` saw no key: none of its sums, as any key's weight
    at the row's maximum is 1 (a scaled walk's at its row's scale, never to 0; `means.holding` preserves
    subnormal totals on flushing lanes while non-flushing GPU kernels avoid `stop_gradient`)."""
    return bodies.subnormals(lambda *, flushing: ~means.holding(total) if flushing else total == 0,
                             total.dtype)


def nan_massless(spec: Forward, state: Partial) -> Partial:
    """Mark massless rows with NaN total when `spec.massless_nan` holds."""
    return _massless_marked(state) if spec.massless_nan else state


def _massless_marked(state: Partial) -> Partial:
    return state._replace(total=jnp.where(no_keys(state.total), jnp.nan, state.total))


def merged_massless(state: Partial) -> Partial:
    """Mark massless merged rows with NaN total and output before any merged output hook runs."""
    marked = _massless_marked(state)
    unread = expand(marked.total != marked.total, marked.acc)
    return marked._replace(acc=jnp.where(unread, jnp.nan, marked.acc))


def empty(rows: int, width: int, *, scaled: bool = False) -> Partial:
    """Softmax identity before any key (`LEAST` maximum; `no_scale` when `scaled`)."""
    return Partial(jnp.zeros((rows, width), jnp.float32), jnp.full((rows,), LEAST, jnp.float32),
                   jnp.zeros((rows,), jnp.float32), no_scale(rows) if scaled else None)


FOLD_REACH = 2.0 ** 16
"""Largest folded logit kept without a natural rewalk (`walked`): past `2^16`, folded rounding exceeds
`2^-8` and can tie distinct logits or shift weights."""


def unfolded(spec: Forward) -> Forward:
    """Natural scaled rewalk form (`walked`) so backward recomputes weights under `PLAIN`."""
    return dataclasses.replace(spec, natural=True, scaled=True)


def walked[C: (Partial, tuple), O](spec: Forward, walk: Callable[[Forward], C],
                                   finished: Callable[[Forward, C], O]) -> O:
    """Run `walk(spec)` and rewalk any row whose folded maximum reaches `FOLD_REACH` in natural form."""
    carry = walk(spec)
    if not spec.reaches:
        return finished(spec, carry)
    state = carry if isinstance(carry, Partial) else carry[0]
    rows = reached(state.m, unseen=spec.form == "spans") >= FOLD_REACH
    natural = unfolded(spec)

    def rewalked():
        def row_of(folded, rewalk):
            return jnp.where(rows.reshape(rows.shape + (1,) * (folded.ndim - 1)), rewalk, folded)

        return jax.tree.map(row_of, finished(spec, carry), finished(natural, walk(natural)))

    return jax.lax.cond(jnp.any(rows), rewalked, lambda: finished(spec, carry))


def select_row(mask: jax.Array, natural: jax.Array, folded: jax.Array,
               axes: tuple[int, ...]) -> jax.Array:
    """Select `natural` where `mask` holds and `folded` elsewhere, placing `mask`'s axes at `axes`."""
    placed = jnp.transpose(mask, sorted(range(len(axes)), key=axes.__getitem__))
    dims = dict(zip(axes, mask.shape, strict=True))
    return jnp.where(placed.reshape([dims.get(i, 1) for i in range(natural.ndim)]), natural, folded)


def reached(maxima: jax.Array, *, unseen: bool) -> jax.Array:
    """Folded-logit magnitude for `FOLD_REACH`; NaN triggers rewalk, and `-inf` triggers rewalk unless
    `unseen` (`spans` allows empty rows)."""
    reach = jnp.where(jnp.isnan(maxima), jnp.inf, jnp.abs(maxima))
    return jnp.where(maxima == -jnp.inf, 0.0, reach) if unseen else reach


type Launch[O, F] = Callable[
    ..., tuple[O, jax.Array, None] | tuple[O, None, F] | tuple[O, None, None]]
"""Whole launch `(outputs, maxima, flags)` for `walked_launches`."""


def finished_form(spec: Forward) -> Forward:
    """Form in which a walk's finished states merge (`spec` if natural/raw, else `unfolded`)."""
    return spec if spec.natural or spec.raw else unfolded(spec)


def slice_state(spec: Forward | windows.Units, out: jax.Array, maximum: jax.Array, total: jax.Array
                ) -> Partial:
    """Finished slice state `(out, maximum, total)` keeping total separate from `maximum` so large totals do
    not round away in `m + log(total)`. Negative or NaN totals weigh zero."""
    return Partial(out, maximum, jnp.where(total >= 0, total, 0.0))


def initial_state(spec: Forward | windows.Units, initial: Partial, *,
                  raw_scale: float | None = None, normalized: bool = False) -> Partial:
    """Convert an initial state into a finished slice state (`slice_state`), preserving subnormal totals via
    `means.holding` and saturating raw-fold maxima (`raw_maximum`)."""
    held = means.holding(initial.total)
    laid_held = held if initial.acc.ndim == held.ndim else held[..., None]
    out = jnp.where(laid_held, initial.acc if normalized else means.finished(initial.acc, initial.total), 0.0)
    raw = spec.scale if isinstance(spec, Forward) and spec.raw else raw_scale
    maximum = raw_maximum(initial.m, raw) if raw is not None else initial.m
    return slice_state(spec, out, maximum, initial.total)


def merged_state(spec: Forward | windows.Units, out: jax.Array, maximum: jax.Array, total: jax.Array,
                 initial: Initial | None = None, *, raw_scale: float | None = None) -> Partial:
    """Merge split-walk slices (`out`, `maximum`, `total`) and optional `initial` state into one finished
    state."""
    if isinstance(spec, Forward) and finished_form(spec) is not spec:
        raise ValueError("a split walk's merge takes its finished form's states (`finished_form`)")
    state = slice_state(spec, out, *(jnp.transpose(array, (0, 2, 3, 1)) for array in (maximum, total)))
    if initial is not None:
        own = initial_state(spec, Partial(jnp.swapaxes(initial.acc, 1, 2), jnp.swapaxes(initial.m, 1, 2),
                                          jnp.swapaxes(initial.total, 1, 2)), raw_scale=raw_scale,
                            normalized=initial.normalized)
        acc, maximum, total = (jnp.concatenate([mine, theirs[:, None]], axis=1)
                               for mine, theirs in zip(state[:3], own[:3], strict=True))
        state = Partial(acc, maximum, total)
    return finished_merged(spec, state, axis=1)


def units_of(spec: Forward | windows.Units) -> windows.Units:
    """Merge units (`windows.Units`) for `spec`."""
    if isinstance(spec, windows.Units):
        return spec
    if spec.natural:
        return windows.Units(scale=spec.scale if spec.raw else 1.0)
    return windows.Units(scale=spec.scale, compensated=False)


def finished_merged(spec: Forward | windows.Units, stacked: Partial, axis: int) -> Partial:
    """Merge finished slice states stacked on `axis` via `means.merged_state` in `units_of(spec)`."""
    output, total, anchor = means.merged_state(stacked.acc, stacked.total, stacked.m, units_of(spec), axis)
    return Partial(output, anchor, total)


def fast_merge_eligible(units: windows.Units) -> bool:
    """Whether `units` admits the guarded fast merge: folded with normal `scale * log2(e)`."""
    return (not units.compensated and math.isfinite(units.scale)
            and 2.0 ** -60 <= abs(units.scale) <= 2.0 ** 60
            and math.isfinite(float(np.float32(units.scale * LOG2E))))


def _fast_merged_chunked(units: windows.Units, load: Callable[[int | jax.Array], tuple],
                         load_stats: Callable[[int | jax.Array], tuple] | None, chunks: int,
                         exact: Callable[[], Partial],
                         rare: Callable[[jax.Array], jax.Array] | None) -> Partial:
    """Guarded single-pass merge for ordinary finite folded decode slices, falling back to `exact()`
    (`means.merged_state_chunked`) on non-normal/subnormal inputs, huge outputs, extreme underflow gaps,
    severe cancellation, subnormal quotients, or massless rows."""
    scale_log2e = np.float32(units.scale * LOG2E)
    # Normal-range bounds keep `total`, `exp2`, `weights * out`, and `o_max * lo` free of silent flush;
    # `cancel_scale` guards compensated `Sum2` (~48 bits) so at least ~32 > 24 bits survive cancellation.
    lo, hi, w_hi, exp_floor, cancel_scale = (np.float32(2.0 ** -20), np.float32(2.0 ** 20),
                                             np.float32(2.0 ** 30), np.float32(-80.0), np.float32(2.0 ** 16))
    zero, one, neg_inf, pos_inf = np.float32(0.0), np.float32(1.0), np.float32(-jnp.inf), np.float32(jnp.inf)

    def laid(x: jax.Array, ref: jax.Array) -> jax.Array:
        return x if x.ndim == ref.ndim else x[..., None]

    def stats_chunk(maximum, total, valid):
        t_pos = (total >= lo) & (total <= hi)
        m_fin = finite(maximum)
        holds = valid & t_pos & m_fin
        # Bitwise `stored_zero` catches subnormals even on flushing platforms; `reduce_or` lowers on MGPU.
        slot_bad = jnp.any(valid & (~stored_zero(total)) & (~(t_pos & m_fin)), axis=0)
        return slot_bad, jnp.max(jnp.where(holds, maximum, neg_inf), axis=0, keepdims=True)

    def val_chunk(out, maximum, total, valid, top):
        holds = valid & (total >= lo) & (total <= hi) & finite(maximum)
        exp_arg = jnp.where(holds, maximum - top, zero) * scale_log2e
        exp_bad = jnp.any(holds & (~(finite(exp_arg) & (exp_arg <= zero))), axis=0)
        under = jnp.any(holds & (exp_arg < exp_floor), axis=0)
        weights = jnp.where(holds, total * jnp.exp2(exp_arg), zero)
        holds_laid, weights_laid = laid(holds, out), laid(weights, out)
        abs_out = jnp.abs(out)
        out_bad = jnp.any(holds_laid & (~stored_zero(out)) & (~((abs_out >= lo) & (abs_out <= hi))), axis=0)
        out_safe = jnp.where(holds_laid, out, zero)
        terms = weights_laid * out_safe
        sum_hi, sum_lo = (jnp.squeeze(part, axis=0) for part in windows._halved_compensated(terms, (0,)))
        return (jnp.sum(weights, axis=0), sum_hi, sum_lo, jnp.sum(jnp.abs(terms), axis=0),
                jnp.min(jnp.where(holds_laid, out_safe, pos_inf), axis=0),
                jnp.max(jnp.where(holds_laid, out_safe, neg_inf), axis=0), exp_bad, out_bad, under)

    if chunks == 1:
        out0, m0, t0, v0 = load(0)
        slot_bad_1d, top = stats_chunk(m0, t0, v0)
        merged = val_chunk(out0, m0, t0, v0, top)
    else:
        read_stats = load_stats if load_stats is not None else (lambda c: load(c)[1:])
        m0, t0, v0 = read_stats(0)
        bad0, top0 = stats_chunk(m0, t0, v0)

        def chunk_loop(step, init):
            return jax.lax.while_loop(
                lambda s: s[0] < chunks, lambda s: (s[0] + jnp.int32(1), step(s[0], s[1])),
                (jnp.int32(1), init))[1]

        def stats_step(c, carry):
            m_i, t_i, v_i = read_stats(c)
            c_bad, c_top = stats_chunk(m_i, t_i, v_i)
            return jnp.maximum(carry[0], c_top), carry[1] | c_bad

        top, slot_bad_1d = chunk_loop(stats_step, (top0, bad0))

        def val_at(c):
            out_i, m_i, t_i, v_i = load(c)
            return val_chunk(out_i, m_i, t_i, v_i, top)

        def val_step(c, carry):
            w_c, sum_c, err_c, abs_c, lo_c, hi_c, ebad_c, obad_c, u_c = carry
            w_i, sum_i, err_i, abs_i, lo_i, hi_i, ebad_i, obad_i, u_i = val_at(c)
            hi_s, lo_s = scaled.compensated_pair(sum_c, err_c, sum_i, err_i)
            return (w_c + w_i, hi_s, lo_s, abs_c + abs_i, jnp.minimum(lo_c, lo_i),
                    jnp.maximum(hi_c, hi_i), ebad_c | ebad_i, obad_c | obad_i, u_c | u_i)

        merged = chunk_loop(val_step, val_at(0))

    total_w, sum_hi, sum_lo, abs_sum, least, most, exp_bad_1d, out_bad_1d, under_1d = merged
    # A row's largest held output magnitude from its extremes, no reduction of its own (a row holding none
    # reads no `under`).
    o_max = jnp.maximum(jnp.abs(least), jnp.abs(most))
    weighted_sum = sum_hi + sum_lo
    m_out = jnp.squeeze(top, axis=0)
    stat_bad = slot_bad_1d | exp_bad_1d | (~((total_w >= lo) & (total_w <= w_hi) & finite(m_out)))
    abs_weighted = jnp.abs(weighted_sum)
    silent_under = laid(under_1d, weighted_sum) & (~(abs_weighted >= o_max * lo))
    cancelled = ~(abs_weighted * cancel_scale >= abs_sum)
    total_w_laid = laid(total_w, weighted_sum)
    fast_acc = jnp.clip(weighted_sum / jnp.where(total_w_laid > zero, total_w_laid, one), least, most)
    subnormal_out = (abs_sum > zero) & (jnp.abs(fast_acc) < np.float32(2.0 ** -120))
    bad = jnp.any(laid(stat_bad, weighted_sum) | out_bad_1d | silent_under | cancelled | subnormal_out)
    fallback = bad if rare is None else rare(bad)
    return jax.lax.cond(fallback, exact, lambda: Partial(fast_acc, m_out, total_w))


def finished_merged_chunked(spec: Forward | windows.Units, load: Callable[[int | jax.Array], tuple],
                            chunks: int, *,
                            load_stats: Callable[[int | jax.Array], tuple] | None = None,
                            rare: Callable[[jax.Array], jax.Array] | None = None) -> Partial:
    """Chunked `finished_merged` via guarded `_fast_merged_chunked` when `fast_merge_eligible`, else
    `means.merged_state_chunked`."""
    units = units_of(spec)

    def exact() -> Partial:
        def states(c):
            out, maximum, total, valid = load(c)
            state = slice_state(spec, out, maximum, total)
            return state.acc, state.total, state.m, valid

        output, total, anchor = means.merged_state_chunked(states, chunks, units, 0)
        return Partial(output, anchor, total)

    if not fast_merge_eligible(units):
        return exact()
    return _fast_merged_chunked(units, load, load_stats, chunks, exact, rare)


def rewalks(spec: Forward, maxima: jax.Array, rows: jax.Array | None = None) -> tuple[jax.Array, Forward]:
    """The rows a plain launch's fold guard walks again (`walked_launches`), from its rows' running `maxima`
    at their query `rows` (the last axis' own where None: a whole call's), and the form they walk in
    (`rewalked_form`): those of the call's queries whose maximum passes `FOLD_REACH` (`reached`: a row that
    reads nothing, as a slice's of no keys). A query past a full or causal call's own (`padded_queries`, a
    padded tile's) walks nothing again: it sees no key, which `reached` reads, where every row sees one, as a
    row whose products all passed fp32 below zero, which would otherwise trigger an unnecessary natural
    rewalk on padded trailing tiles. A launch's programs state them so of their own rows."""
    walked = reached(maxima, unseen=spec.form == "spans") >= FOLD_REACH
    if spec.queries is not None:
        rows = jax.lax.broadcasted_iota(jnp.int32, maxima.shape, maxima.ndim - 1) if rows is None else rows
        walked = walked & (rows < spec.queries)
    return walked, rewalked_form(spec)


def padded_queries(spec: Forward) -> int | None:
    """The call's own queries where a launch of `spec` walks rows past them that see no key: a full or causal
    call's padding, which `seen` keeps from every key (`Forward.queries`), its rows the walk's own; None for a
    'spans' call, whose rows read their spans, a padded one none, which `reached` reads, or a call of no
    padding."""
    return None if spec.form == "spans" else spec.queries


def rewalked_form(spec: Forward) -> Forward:
    """The form a plain launch's fold guard walks its rows again in (`rewalks`): the natural form."""
    return unfolded(spec)


def walked_launches[O, F](spec: Forward, launch: Launch[O, F], *,
                          select: Callable[[jax.Array, O, O], O], in_place: bool = False,
                          into: O | None = None, active: jax.Array | None = None) -> O:
    """`walked`'s fold guard over whole launches, for a mainloop whose program walks its keys once:
    `launch(form, live)` runs the call in `form` and returns its outputs and row maxima `[..., Q]` (or
    per-row rewalk flags). Where `Forward.reaches` holds and any row passes `FOLD_REACH`, the call walks
    again in `unfolded(spec)`, keeping below-reach rows' folded results via `in_place` masking or `select`
    (row 14087). With `into` and a device `active` predicate (row 15740), Pass 1 writes into `into` when
    `active != 0` and any reaching Pass 2 rewalks masked in place into `into` under `active` (avoiding a
    second full output allocation or outer select when inactive, row 15938). Elsewhere the rare walk runs
    via `once`."""
    held = None if into is None else jax.tree.map(jax.new_ref, into)
    plain = launch(spec, None) if held is None else launch(spec, None, into=held, active=active)
    outputs = plain[0]
    if not spec.reaches:
        return outputs if held is None else jax.tree.map(jax.freeze, held)
    if in_place:
        live, form = (plain[2], rewalked_form(spec)) if plain[1] is None else rewalks(spec, plain[1])
        target = jax.tree.map(jax.new_ref, outputs) if held is None else held
        launch(form, live, into=target, **({} if held is None else {"active": active}))
        return jax.tree.map(jax.freeze, target)
    assert held is None, "a device-active in-place launch that reaches must rewalk in place"
    maxima = plain[1]
    assert maxima is not None, "a launch states its rows' rewalk flags in a masked walk alone"
    live, natural = rewalks(spec, maxima)
    return once(jnp.any(live), lambda folded: select(live, launch(natural, None)[0], folded), outputs)


def once[C](taken: jax.Array, body: Callable[[C], C], carried: C) -> C:
    """`body(carried)` where `taken`, else `carried`: a loop of at most one trip, whose carry XLA keeps in its
    operand's buffer, the rare side of a branch (`walked_launches`' rare walks) with no copy on the common
    one, whose identity a branch copies into its result. Its trips counted from 0 below 1,
    beside `taken`, so a step's FLOP count bounds its body as it bounds a branch's (`instrumentation`'s
    counted trips)."""
    def trip(state):
        return state[0] + 1, body(state[1])

    return jax.lax.while_loop(lambda state: (state[0] < 1) & taken, trip, (jnp.int32(0), carried))[1]


NATURAL_EXPONENT_REACH = 150.0
"""The largest `|k|` `natural_exp` hands `power2`: its reduced exponent's integral part, its argument held to
[-150, 128] (every fp32 exponential outside is zero or infinite), rounded up by at most one."""

def natural_exp(x: jax.Array, scale: float = 1.0, offset: jax.Array | None = None) -> jax.Array:
    """The natural form's forward exponential (`Forward.power`): `exp(x * scale)` as the hardware's
    base-2 exponential of `x * scale * log2(e)`, the logits staying natural. The conversion keeps its
    rounded product and its residual (`two_product`), the factor's own rounding among them, and the
    residual joins the reduced exponent's fractional part (`power2` takes the integral one), so the
    conversion's rounding does not reach a large value under a small weight, where XLA had folded
    `exp2(x * log2(e))` back to `exp(x)` until JAX 0.12 stopped reassociating constant products
    (jax-ml/jax 2d3744395). The joined exponent lies within an ulp of the conversion of [-1/2, 1/2] and
    rounds at its own ulp, at most 2^-25 there, a quarter of the weight's ulp: its error about the base-2
    exponential's there, as libdevice's `exp` reduces its argument, where a correction added after it
    rounded once more. A state's
    factors take it too (`Forward.power`); the backward's weights keep `jnp.exp`, as the reference does."""
    # Normalize the factor before splitting: at a tiny raw scale its residual would be subnormal.
    factor, exponent = np.frexp(scale * LOG2E)
    x = x * np.float32(2.0 ** int(exponent))
    high = np.float32(factor)
    low = np.float32(factor - float(high))
    # Bit splitting avoids overflowing Dekker's splitter where raw logits are large and scale is small.
    hi, error = two_product(x, high, bit_split=True)
    lo = error + x * low
    # Outside these bounds every fp32 exponential is zero or infinite; infinities have no residual. A raise's
    # `offset` (`Forward.raised`) joins the exponent before its bounds, so a weight past them (a key no row
    # sees, -inf) stays 0: exact, a small weight's exponent at most -62 and its offset a whole number at most
    # 63, so the sum is nearer zero on the same ulp's grid. It joins past the clip, never the product: a GPU's
    # compile contracts a product's add into one fused multiply-add, whose sum holds the product's rounding,
    # which the residual `error` then counts again.
    shift = 0.0 if offset is None else offset
    bounded = jnp.clip(hi, -150.0 - shift, 128.0 - shift)
    if offset is not None:
        bounded = bounded + shift
    exponent = jnp.floor(bounded)
    exponent += (bounded - exponent >= 0.5).astype(x.dtype)
    live = (jnp.abs(x) < jnp.inf) & (hi >= -150.0 - shift) & (hi <= 128.0 - shift)
    lo = jnp.where(live, lo, 0.0)
    # The exponent within [-150, 129]: two factors take it (`power2`'s `reach`).
    return power2(jnp.exp2((bounded - exponent) + lo), exponent, reach=NATURAL_EXPONENT_REACH)


def headroom(dtype) -> bool:
    return float(jnp.finfo(dtype).max) * 2 >= 2.0 ** 126


def compensates(dtype) -> bool:
    return jnp.dtype(dtype) == jnp.float32


CHUNK = 16
RAW_SCALES = (2.0 ** -120, 2.0 ** 100)


def carry_factor(x: jax.Array, alpha: jax.Array, drop: jax.Array | None = None) -> jax.Array:
    taken = rescale(x, alpha) if x.ndim > alpha.ndim else alpha * x
    if drop is None:
        return taken
    return power2(taken, drop if taken.ndim == drop.ndim else expand(drop, taken))


def denominator_after(total: jax.Array, factor: jax.Array, weighed: jax.Array, held: "Scaled | None" = None
                      ) -> jax.Array:
    if held is None:
        return carry_factor(total, factor) + weighed
    return carry_factor(total, factor, held.drop) + power2(weighed, -held.exponent, reach=TWO_FACTOR_REACH)


def stepped(state: Partial, m: jax.Array, factor: jax.Array, weighed: jax.Array,
            products: tuple[jax.Array, ...], scale: Scale | None = None, held: "Scaled | None" = None
            ) -> Partial:
    low = state.low
    drop = None if held is None else held.drop
    total, acc = carry_factor(state.total, factor, drop), carry_factor(state.acc, factor, drop)
    weights = (weighed if held is None else power2(weighed, -held.exponent, reach=TWO_FACTOR_REACH),)
    kept = None
    if low is None:
        total, acc = in_turn(total, weights), in_turn(acc, products)
    else:
        total, total_low = kept_in_turn(total, carry_factor(low.total, factor, drop), weights)
        acc, acc_low = kept_in_turn(acc, carry_factor(low.acc, factor, drop), products)
        kept = Low(acc_low, total_low)
    return Partial(acc, m, total, scale, kept)


def in_turn(total: jax.Array, terms: tuple[jax.Array, ...]) -> jax.Array:
    for term in terms:
        total = total + term
    return total


def kept_in_turn(total: jax.Array, dropped: jax.Array, terms: tuple[jax.Array, ...]
                 ) -> tuple[jax.Array, jax.Array]:
    for term in terms:
        total, error = two_sum(total, term)
        dropped = dropped + error
    return total, dropped


def compensated(spec: Forward, state: Partial) -> Partial:
    if not spec.compensated:
        return state
    return state._replace(low=Low(jnp.zeros_like(state.acc), jnp.zeros_like(state.total)))


def settled(state: Partial) -> Partial:
    low = state.low
    if low is None:
        return state

    def joined(total: jax.Array, dropped: jax.Array) -> jax.Array:
        return total + jnp.where(finite(dropped), dropped, 0.0)

    return Partial(joined(state.acc, low.acc), state.m, joined(state.total, low.total), state.scale)


def base2_maximum(m: jax.Array) -> jax.Array:
    return saturated(m * LOG2E, finite(m))


def raw_maximum(m: jax.Array, scale: float) -> jax.Array:
    return saturated(m / np.float32(scale), finite(m))


def resumed(spec: Forward, m: jax.Array, total: jax.Array, acc: jax.Array) -> Partial:
    """Resume online softmax state `(m, total, acc)` in `spec`'s units and optional headroom scale."""
    m, total, acc = (array.astype(jnp.float32) for array in (m, total, acc))
    factor = np.float32(spec.units / spec.dropped)
    if spec.base2:
        m = raw_maximum(m, spec.scale) if spec.raw else base2_maximum(m)
    m = jnp.maximum(m, LEAST)
    if not spec.headroom:
        return Partial(acc * factor if spec.dropped != 1.0 else acc, m, total)
    bound = scale_of(Partial(acc, m, total)).bound * factor
    exponent = exponent_of(bound)
    acc = power2(acc, expand(-exponent, acc), reach=TWO_FACTOR_REACH)
    return Partial(acc * factor if spec.dropped != 1.0 else acc, m,
                   power2(total, -exponent, reach=TWO_FACTOR_REACH), Scale(exponent, bound))


def modify(spec: Forward, s: jax.Array, coords: Coords, params: tuple[jax.Array, ...] = (),
           masked: bool | jax.Array = True) -> jax.Array:
    return logits_of(spec, s, coords, params, masked)[0]


def logits_of(spec: Forward, s: jax.Array, coords: Coords, params: tuple[jax.Array, ...] = (),
              masked: bool | jax.Array = True) -> tuple[jax.Array, jax.Array | None]:
    """Return `(logits, raw_products_or_none)` after scaling, score hook, and visibility masking."""
    factor = spec.factor
    if spec.score_mod is None and (unseen := unseen_product(factor)) is not None:
        products = _chosen(masked, lambda: _masked(spec, s, coords, unseen), lambda: s)
        return (products if spec.raw else products * factor), products
    if (capped := _built_in_capped(spec.score_mod)) is not None and spec.base2:
        cap = capped.softcap
        # `base2_maximum`'s fp32 product: a key at the cap cancels a state resumed there (`resumed`).
        logits = (float(np.float32(cap) * np.float32(LOG2E))
                  * jnp.tanh(s * float(np.float32(spec.scale * capped.reciprocal))))
        return _chosen(masked, lambda: _masked(spec, logits, coords, -jnp.inf), lambda: logits), None
    logits = s * factor
    if spec.score_mod is not None:
        logits = hooked(spec.score_mod, logits, coords.q_pos, coords.k_pos, params)
    return _chosen(masked, lambda: _masked(spec, logits, coords, -jnp.inf), lambda: logits), None


def unseen_product(factor: float) -> float | None:
    """The product `factor` takes to -inf, a hidden key's; None for 0, whose logits mask after scaling."""
    return None if factor == 0 else -jnp.inf if factor > 0 else jnp.inf


def _chosen(masked: bool | jax.Array, mask: Callable[[], jax.Array], whole: Callable[[], jax.Array]):
    """`mask()` where `masked`, else `whole()`: at trace time for a Python flag, at run time for a traced
    one."""
    if isinstance(masked, bool):
        return mask() if masked else whole()
    return jax.lax.cond(masked, mask, whole)


def _masked(spec: Forward, s: jax.Array, coords: Coords, unseen: float) -> jax.Array:
    """`s` `[bq, bk]` at `unseen` at each key the query does not see (`seen`)."""
    visible = seen(spec, coords, s)
    return s if visible is None else jnp.where(visible, s, unseen)


def seen(spec: Forward, coords: Coords, like: jax.Array) -> jax.Array | None:
    """Whether each query of a tile `like` `[bq, bk]` sees each key (`within`), every mainloop's one
    predicate, forward and backward; None where each sees every key. A spans call's intervals, the union
    of its runs' where it has them, and, with documents, ids (its mainloops give each tile its queries'
    intervals and both blocks' ids); a causal call's diagonal; the call's keys, where a tile reaches past
    them or a launch's walk reaches a tile wholly past them (`Forward.walked_keys`: a common walk's holder);
    and, where the spec names them, its queries (a padding row sees no key, so a score hook's derivative
    there, undefined at its padded parameters, reaches no reduction over the rows)."""
    visible = None
    if coords.spans is not None:
        ids = None if coords.ids is None else (coords.queries(coords.ids[0], like),
                                               coords.keys(coords.ids[1], like))
        runs = [within(coords.k_pos, coords.queries(start, like), coords.queries(end, like), ids)
                for start, end in coords.spans]  # counted, not or-ed: one select an entry
        visible = runs[0] if len(runs) == 1 else jnp.asarray(sum(r.astype(jnp.int32) for r in runs)) > 0
    elif spec.form == "causal":
        visible = _keys_before(coords, coords.q_pos + 1)
    if spec.form != "spans" and (spec.keys % coords.key_count(like) or spec.walked_keys is not None):
        # A tile past the call's last key reads padding, a holder of a common walk wholly past it too.
        past = _keys_before(coords, spec.keys)
        visible = past if visible is None else visible & past
    if (queries := padded_queries(spec)) is not None:
        rows = coords.q_pos < queries
        visible = rows if visible is None else visible & rows
    return visible


def _keys_before(coords: Coords, bound) -> jax.Array:
    """Whether each key's place lies before `bound`: against its offsets past the row's start where the
    coordinates split its places (`Coords.key_start`), one subtraction a row."""
    if coords.key_offsets is None:
        return coords.k_pos < bound
    return coords.key_offsets < bound - coords.key_start


def places_read(spec: Forward, *, masked: bool, hooked: tuple[bool, bool], dropped: bool,
                padded: bool) -> tuple[bool, bool]:
    """Whether a tile's step surely reads its queries' places and its keys' (`Coords.q_pos`, `k_pos`): its
    score hook where it reads them (`hooked`, queries' and keys'), its dropout's draw (`dropped`, `drawn`),
    and where `masked` (`seen`) a causal call's diagonal, a spans call's intervals (its keys'), a call's
    padded queries and, where its keys pass a whole tile's (`padded`), its keys."""
    queries = hooked[0] or dropped or (masked and spec.form != "spans"
                                       and (spec.form == "causal" or spec.queries is not None))
    keys = hooked[1] or dropped or (masked and (spec.form in ("spans", "causal") or padded))
    return queries, keys


def peak(spec: Forward, m: jax.Array, s: jax.Array, *, axis: int = -1) -> tuple[jax.Array, jax.Array]:
    return peaked(spec, m, jnp.maximum(m, s.max(axis=axis)))


def peaked(spec: Forward, m: jax.Array, new: jax.Array) -> tuple[jax.Array, jax.Array]:
    return new, carried(spec, m, new)


def carried(spec: Forward, m: jax.Array, safe: jax.Array) -> jax.Array:
    if not spec.natural:
        return spec.power(m - safe)
    return natural_carried(m, safe, raw=spec.raw, scale=spec.scale)


def fold_exp(x: jax.Array, scale: float = 1.0) -> jax.Array:
    return jnp.exp2(x * np.float32(scale))


def natural_carried(m: jax.Array, safe: jax.Array, *, raw: bool, scale: float) -> jax.Array:
    """Accurate compensated `exp(m - safe)` (TwoSum/TwoProduct avoids exponent rounding bias)."""
    difference, error = two_sum(m, -safe)
    if raw:
        product, rounding = two_product(difference, np.float32(scale), bit_split=True)
        alpha = natural_exp(product)
        error = rounding + error * scale
        fallback = natural_exp(difference, scale=scale)
    else:
        alpha = fallback = natural_exp(difference)
    corrected = alpha * (1.0 + error)
    return jnp.where(finite(corrected), corrected, fallback)


def weights(spec: Forward, s: jax.Array, m: jax.Array, coords: Coords | None = None) -> jax.Array:
    return spec.power(_difference(spec, s, m, coords))


def _difference(spec: Forward, s: jax.Array, m: jax.Array, coords: Coords | None) -> jax.Array:
    peak = expand(m, s) if coords is None else coords.queries(m, s)
    if spec.natural and not spec.raw:
        return jnp.where(s < peak, s - peak, 0.0)
    return s - peak


def raised_weights(spec: Forward, s: jax.Array, m: Callable[[], jax.Array], coords: Coords | None = None
                   ) -> Callable[[jax.Array], jax.Array]:
    def raised(k: jax.Array) -> jax.Array:
        shift = expand(k, s) if coords is None else coords.queries(k, s)
        return spec.raised(_difference(spec, s, m(), coords), shift)

    return raised


def narrow(p: jax.Array, dtype) -> jax.Array:
    return p.astype(dtype)


def total(denominator: jax.Array, alpha: jax.Array, p: jax.Array) -> jax.Array:
    return alpha * denominator + p.sum(axis=-1)


def rescale(acc: jax.Array, alpha: jax.Array) -> jax.Array:
    return expand(alpha, acc) * acc


class Argmax(NamedTuple):
    peak: jax.Array
    key: jax.Array
    multiplier: jax.Array | None = None


def no_argmax(rows: int, dropping: bool = False) -> Argmax:
    multiplier = jnp.zeros((rows,), jnp.float32) if dropping else None
    return Argmax(jnp.full((rows,), -jnp.inf, jnp.float32), jnp.zeros((rows,), jnp.int32), multiplier)


def started(spec: Forward, initial: tuple[jax.Array, jax.Array, jax.Array] | None, rows: int,
            width: int) -> Partial:
    if initial is not None:
        return resumed(spec, *initial)
    return empty(rows, width, scaled=spec.headroom)


Parts = tuple[jax.Array | product.Scaled, ...]


class Keys(NamedTuple):
    """Per-tile inputs handed by a mainloop into `plain_step` / `training_step` / `anchored_step`."""

    coords: Coords
    logits: jax.Array
    values: Operand
    dot: Callable[[jax.Array, jax.Array], jax.Array]
    accumulate: Callable[[Any, Callable | None, Parts, jax.Array], Any] | None = None
    products: jax.Array | None = None
    largest: Callable[[], jax.Array] | None = None


Carry = tuple[Partial, Argmax, jax.Array, jax.Array]


def drawn(coords: Coords, queries: jax.Array, keys: jax.Array) -> jax.Array | None:
    """Evaluate dropout multipliers at `queries`, `keys`, hashing query words once per row when possible."""
    if coords.drop is None:
        return None
    if coords.drop_at is not None:
        # The tile's own entries (a Mosaic program's `q_pos` and `k_pos`, each the tile's) at the places its
        # walk read (`Coords.drop_at`): each query's word once, on its vector, its keys' entry for entry.
        query_at, key_at = coords.drop_at
        words = coords.queries(coords.drop.words(query_at), keys)
        return coords.drop.multiplied(coords.drop.kept(words, coords.keys(key_at, keys)))
    # A tile whose rows are its queries reduces along its own rows; one whose rows are its keys (the keys
    # first, `Coords.keys_first`) would reduce across its warps, through scratch its launch holds none of.
    if (queries is coords.q_pos and jnp.shape(queries) == jnp.shape(keys) and jnp.ndim(keys) == 2
            and not coords.keys_first):
        words = coords.queries(coords.drop.words(coords.query_places()), keys)
        return coords.drop.multiplied(coords.drop.kept(words, keys))
    return coords.drop(queries, keys)



def _times(dot: Callable[[jax.Array, jax.Array], jax.Array], value: jax.Array, p: jax.Array, *,
           multiplier: jax.Array | None, chunk: int | None, held: "Scaled | None" = None,
           spec: "Forward | None" = None) -> tuple[jax.Array, ...]:
    """Weights `p` times the tile's `value`s as the mainloop's `dot`, a `chunk` of keys at a time
    (`products_of`), as `tile_parts` gives them, in the sums' units (`in_units`)."""
    reach = 1.0 if spec is None else spec.reach
    products = products_of(tile_parts(p, held, value.dtype, multiplier, reach=reach), value, dot, chunk)
    return products if spec is None else tuple(in_units(spec, x) for x in products)


def tile_parts(p: jax.Array, held: "Scaled | None", dtype, multiplier: jax.Array | None = None, *,
               axis: int = -1, reach: float = 1.0) -> Parts:
    """A tile's weights `p` (keys along `axis`) as the parts of their product with values of `dtype`:
    narrowed, under a dropout draw (`multiplier`) the kept keys' alone at its `reach` (`kept_parts`); on a
    scaled tile (`held`) at their rows' scale in two tiers (`at_scale`, `scaled_parts`)."""
    if held is None:
        return kept_parts(p, multiplier, reach, dtype)
    weights, small = at_scale(p, held, axis=axis)
    return scaled_parts(kept(weights, multiplier, reach), kept(small, multiplier, reach), dtype)


def kept_parts(p: jax.Array, multiplier: jax.Array | None, reach: float, dtype) -> Parts:
    """Weights `p` as the parts of their product with values of `dtype`, a dropout draw's (`multiplier`) kept
    keys' alone taken by its `reach` before the narrowing, past the dtype's largest binade at their row's
    power of two (below that power, small weights round to 0 before scaling). fp16's take two parts at one
    scale (`split_parts`), 22 bits, whose products issue into one accumulator: a dropping call's output is
    no mean of its values, so one rounding of a weight, up to 2^-11 of it, can carry an output past fp16's
    largest where the exact output stays within it."""
    if multiplier is None or jnp.dtype(dtype) != jnp.dtype(jnp.float16):
        return (narrow(kept(p, multiplier, reach), dtype),)
    if drops_in_place(dtype, reach):
        return split_parts(kept(p, multiplier, reach))
    return weights_parts(kept(p, multiplier, reach), dtype, rows=True, split=True)


def in_units(spec: "Forward", products: jax.Array) -> jax.Array:
    """A tile's products of weights narrowed at the call's `reach` in its sums' `units` (`sums_units`)."""
    return products if spec.units == spec.reach else products * np.float32(spec.units / spec.reach)


def products_of(parts: Parts, value: jax.Array, dot: Callable[[jax.Array, jax.Array], jax.Array],
                chunk: int | None) -> tuple[jax.Array, ...]:
    """The weights' `parts` `[bq, bk]` times a tile's `value`s `[bk, Dv]` (`summed_products`): one product,
    or in a compensated walk one a `chunk` of keys (`chunk_of`), each a chain of `chunk` additions, whose
    sum the walk takes with each addition's rounding kept (`kept_in_turn`)."""
    if chunk is None or value.shape[0] <= chunk:
        return (summed_products(parts, value, dot),)
    count = value.shape[0] // chunk
    values = jnp.split(value, count, axis=0)
    def pieces(part):
        # A part's chunks of keys, a scaled one's each at its scale.
        if isinstance(part, product.Scaled):
            return [product.Scaled(piece, part.exponent) for piece in jnp.split(part.value, count, axis=-1)]
        return jnp.split(part, count, axis=-1)

    split = [pieces(part) for part in parts]
    return tuple(summed_products(tuple(chunks[index] for chunks in split), values[index], dot)
                 for index in range(count))


def chunk_of(spec: Forward) -> int | None:
    """The keys a walk in `spec`'s form sums in one chain: `CHUNK` where it compensates its sums, else a
    tile's whole (None)."""
    return CHUNK if spec.compensated else None


def finite_magnitude(x: jax.Array) -> jax.Array:
    """`abs(x)` at `x`'s dtype with nonfinite entries replaced by 0: a nonfinite entry bounds nothing
    (`magnitudes`, `bounded_past`, `bound_initial`)."""
    held = jnp.abs(x)
    return jnp.where(finite(held), held, 0)


def magnitudes(value: jax.Array, *, axis: int = -1) -> jax.Array:
    """Each key's values' largest finite magnitude over `axis` (its columns), `[bk]` of a tile's `[bk, Dv]`,
    fp32 (`weighed_reach`): a nonfinite value weighs nothing in a row's bound, since its column's sums are
    nonfinite at any scale while an infinite magnitude would leave finite columns unscaled."""
    return jnp.max(finite_magnitude(value), axis=axis).astype(jnp.float32)


def weighed_reach(keys: Keys, value: jax.Array, p: jax.Array, *, axis: int = -1) -> jax.Array:
    """Each row's weighted values' bound over a tile, `[bq]` (`rescaled`), at `2^-BOUND_UNIT`: its weights
    `p` (keys along `axis`) times each key's largest value magnitude, summed, a reduction of its own (the
    denominator's sum keeps its one use, so the unscaled walk's arithmetic is compiled as ever); a key the
    row does not see weighs 0 and adds nothing. Each key's magnitude from the mainloop (`Keys.largest`, a
    vector of the keys in a logits tile's keys' layout), else the loaded tile's (`magnitudes`)."""
    largest = keys.largest() if keys.largest is not None else magnitudes(value)
    # At the bound's unit before the product: two weights of 1 over values near fp32's largest pass it.
    keyed = (across(largest, p) if axis % p.ndim == p.ndim - 1 else expand(largest, p)) * np.float32(
        2.0 ** -BOUND_UNIT)
    return (p * keyed).sum(axis=axis)


def rescaled(state: Partial, factor: jax.Array, weighed: Callable[[], jax.Array], drop: Draw | None = None
             ) -> Scale | None:
    """The rows' scale after a tile (`SCALED_WALK`), from the state's before it, the tile's maximum's
    `factor` `[bq]` and its rows' weighted values' bound `weighed()` (`weighed_reach`, at `2^-BOUND_UNIT`):
    the bound taken by the factor with the tile's added, times the most a dropping call's sums take a weight
    by (`drop`'s `reach`), and the exponent the binades it passes `2^HEADROOM` by, never less than the
    state's; None where the walk holds no scale."""
    before = state.scale
    if before is None:
        return None
    term = weighed()
    if drop is None:
        bound = factor * before.bound + term
        return Scale(jnp.maximum(before.exponent, exponent_of(bound)), bound)
    # The bound in the reach's units, its binades added to the exponent, so a bound the reach takes past
    # fp32's largest still takes its exponent; held at fp32's largest past it, as finite as a bound need be.
    binades = math.log2(drop.reach)
    # Static power-of-two host constants via `taken_back`: exact on every backend (no `exp2` approximation)
    # and builds no rank-0 scalar bitcast in Mosaic GPU.
    held = taken_back(factor * before.bound, -binades) + term
    bound = jnp.minimum(taken_back(held, binades), np.float32(np.finfo(np.float32).max))
    return Scale(jnp.maximum(before.exponent, exponent_of(held, binades)), bound)


def scales(scale: Scale | None) -> jax.Array | bool:
    """Whether any row of a tile's scale (`rescaled`) is scaled: a block's one predicate, so a tile of none
    takes the unscaled walk's arithmetic, its bits and its cost as ever (`scaled_step`)."""
    return False if scale is None else jnp.max(scale.exponent) > 0


class Scaled(NamedTuple):
    """A scaled tile's arithmetic (`scaled_step`): the change of each row's exponent `drop` `[bq]` (at most
    0) its state's sums take after their factor (`carry_factor`), its exponent after the tile, `exponent`, at
    which the tile's weights and their sums enter (`at_scale`), and `raised(k)`, the tile's weights times
    `2^k` formed without fp32's subnormals (`raised_weights`), its small weights' tier."""

    drop: jax.Array
    exponent: jax.Array
    raised: Callable[[jax.Array], jax.Array]


def scaled_of(state: Partial, scale: Scale, raised: Callable[[jax.Array], jax.Array]) -> Scaled:
    """The arithmetic of a tile that takes the rows from the state's scale to `scale`, its weights raised by
    `raised` (`Scaled`)."""
    assert state.scale is not None, "a scaled tile's state holds its rows' scale"
    return Scaled(state.scale.exponent - scale.exponent, scale.exponent, raised)


def at_scale(p: jax.Array, held: Scaled, *, axis: int = -1) -> tuple[jax.Array, jax.Array]:
    """A tile's weights `p` (keys along `axis`) at their rows' scale `2^-exponent` (`Scaled`): those it leaves
    at fp32's least normal or more, and the rest raised by `2^SMALL_SHIFT` (`scaled_parts`), each zero where
    the other holds the weight, the small ones formed raised from their exponents (`Scaled.raised`), so one
    below fp32's least normal at the row's maximum keeps its bits. A row of no scale keeps every weight in
    the first."""
    def row(x):
        # A row's quantity along the tile's last axis, or held keys first its first.
        return x if axis % p.ndim == 0 else expand(x, p)

    shifted = power2(p, row(-held.exponent), reach=TWO_FACTOR_REACH)
    tiny = (shifted < LEAST_NORMAL) & row(held.exponent > 0)
    return jnp.where(tiny, 0.0, shifted), jnp.where(tiny, held.raised(SMALL_SHIFT - held.exponent), 0.0)


def scaled_parts(weights: jax.Array, small: jax.Array, dtype) -> Parts:
    """A scaled tile's weights (`at_scale`) as the parts of their product with values of `dtype`
    (`summed_products`): the weights narrowed, and the small ones' parts (`small_parts`)."""
    return narrow(weights, dtype), *small_parts(small, dtype)


def small_parts(small: jax.Array, dtype) -> tuple[product.Scaled, ...]:
    """A scaled tile's small weights (`at_scale`), raised, with their product's static power of two,
    `2^-SMALL_SHIFT` (`taken_back`): fp32's as they are; a 16-bit dtype's as three parts summing to them
    exactly (`product.formed`), each's product exact in fp32, so none loses its bits."""
    if jnp.dtype(dtype) == jnp.dtype(jnp.float32):
        return (product.Scaled(small, float(-SMALL_SHIFT)),)
    return tuple(
        product.Scaled(part, float(-SMALL_SHIFT))
        for part in product.formed(small, product.bf16_part_count(accurate=True))
    )


def taken_back(value: jax.Array, exponent: jax.Array | float) -> jax.Array:
    """A scaled part's product, or a sum of its weights, `value` taken back by its power of two
    (`product.Scaled`): a static one's (`small_parts`, `rescaled`) as exact multiplies by normal float32
    host constants (split past fp32's normal range `[-126, 127]`), no power built in the kernel (Mosaic
    GPU's lowering holds no scalar a constant's arithmetic makes); a traced one's by `power2`."""
    if isinstance(exponent, int | float):
        exp = float(exponent)
        if -126.0 <= exp <= 127.0:
            return value * np.float32(2.0 ** exp)
        # Balanced normal powers of two keep intermediate products normal (no double rounding).
        parts = math.ceil(abs(exp) / 126.0)
        step = float(int(exp / parts))
        out = value
        for _ in range(parts - 1):
            out = out * np.float32(2.0 ** step)
            exp -= step
        return out * np.float32(2.0 ** exp)
    return power2(value, exponent)


def scaled_step[C](state: Partial, scale: Scale | None, step: Callable[[Scaled | None], C], *,
                   raised: Callable[[jax.Array], jax.Array], branched: bool = True) -> C:
    """A tile's step on the scaled walk (`SCALED_WALK`): `step(held)` with the tile's scaled arithmetic
    (`scaled_of`, its weights raised by `raised`) where some row of the block is scaled after it (`scales`),
    else `step(None)`, the unscaled walk's tile, its arithmetic and its cost as ever; that alone where the
    walk holds no scale. A mainloop that holds its sums in an MMA's accumulator (`Keys.accumulate`), whose
    asynchronous products no branch may hold, takes the scaled arithmetic every tile (not `branched`): a row
    of no scale's bits are the unscaled walk's in it too (its weights and sums taken by `2^0`, its small part
    none), at a second product a tile (`may_scale` keeps a compute-bound launch from it)."""
    if scale is None:
        return step(None)
    if not branched:
        return step(scaled_of(state, scale, raised))
    return jax.lax.cond(scales(scale), lambda: step(scaled_of(state, scale, raised)), lambda: step(None))


def may_scale(value: jax.Array, *, keys_axis: int, initial: jax.Array | None = None, amplified: float = 1.0
              ) -> jax.Array:
    """Whether some row of a call over `value` (its keys along `keys_axis`, its columns the last axis), from
    the weighted values `initial` of its initial state where it has one, can be scaled (`SCALED_WALK`): a
    row's bound is at most `K * max(|v|)` (bounding the sum over its `K` keys of each key's largest finite
    value magnitude), times a dropping call's largest multiplier (`amplified`), beside its initial sums'
    largest (`resumed`). Reduced in one native-dtype max pass instead of five per-key fp32 fusions so dense
    decode and compute-bound prefill guards pay one scalar reduction."""
    keys = value.shape[keys_axis]
    if value.size == 0:
        bound = jnp.float32(0.0)
    else:
        peak = jnp.max(finite_magnitude(value), initial=jnp.zeros((), value.dtype)).astype(jnp.float32)
        bound = ((peak * BOUND_SCALE) * np.float32(keys)) * np.float32(amplified)
    if initial is not None:
        bound = bound_initial(bound, initial, axis=None)
    return bound_exceeds(bound)


BOUND_SCALE = np.float32(2.0 ** -BOUND_UNIT)
"""A bound's unit (`bounded_past`, `bound_sum`, `bound_initial`): `2^-BOUND_UNIT`."""

BOUND_CUTOFF = np.float32(2.0 ** (HEADROOM - 1 - BOUND_UNIT))
"""The cutoff a row's bound crosses to require a scaled walk (`bound_exceeds`)."""


def bound_sum(visible: jax.Array, *, axis: int = -1, amplified: float = 1.0) -> jax.Array:
    """Sum visible key magnitudes `visible` along `axis` at `BOUND_SCALE * amplified`."""
    return jnp.sum(visible * np.float32(BOUND_SCALE * amplified), axis=axis)


def bound_initial(bound: jax.Array, initial: jax.Array, *, axis: int | None = -1) -> jax.Array:
    """Add an initial state's finite accumulator magnitude along `axis` (or globally when `axis is None`)
    into `bound` at `BOUND_SCALE`."""
    reduced = (jnp.max(finite_magnitude(initial), initial=0) if axis is None
               else jnp.max(finite_magnitude(initial), axis=axis)).astype(jnp.float32)
    return bound + reduced * BOUND_SCALE


def bound_exceeds(bound: jax.Array) -> jax.Array:
    """Whether `bound` crosses `BOUND_CUTOFF`, requiring a scaled walk."""
    return bound >= BOUND_CUTOFF


def bounded_past(largest: jax.Array, *, keys_axis: int, initial: jax.Array | None = None,
                 amplified: float = 1.0) -> jax.Array:
    """`may_scale` of a call whose keys' largest value magnitudes `largest` (each key's over its columns,
    its keys along `keys_axis`) are given: a cache's, which states each written key's as it writes it
    (`attention_decode.attend`'s `bounds`), so a call over it reads no value to choose its kernel."""
    filtered = finite_magnitude(largest).astype(jnp.float32)
    bound = jnp.max(bound_sum(filtered, axis=keys_axis), initial=0) * np.float32(amplified)
    if initial is not None:
        bound = bound_initial(bound, initial, axis=None)
    return bound_exceeds(bound)


@dataclasses.dataclass(frozen=True)
class Taken:
    """`carry_factor` on a mainloop's own sums (`Keys.accumulate`'s `scale`, called on them): each query's
    factor (none where None) and its change of scale (`held`) broadcast over its sums as the mainloop holds
    them, its factor stated beside the call that applies it."""
    coords: Coords
    factor: jax.Array | None
    held: Scaled | None

    def __call__(self, acc):
        taken = acc if self.factor is None else self.coords.queries(self.factor, acc) * acc
        return taken if self.held is None else power2(taken, self.coords.queries(self.held.drop, acc))

    @property
    def moves(self) -> jax.Array | bool:
        """Whether it moves any row's sums: some row's factor other than 1 (its maximum moved) or some
        row's scale changed, so a mainloop holding its sums apart (tensor memory) skips the pass over them
        where it moves none."""
        moved = False if self.factor is None else jnp.any(self.factor != 1.0)
        return moved if self.held is None else moved | jnp.any(self.held.drop != 0)


Gathered = Callable[[jax.Array], jax.Array]
"""A training walk's value rows gathered by key: each row's `[bq, Dv]` at its anchor key `[bq]`."""


def _split_tile(keys: Keys, p: jax.Array, dtype, anchor: Argmax, multiplier: jax.Array | None,
                held: Scaled | None = None, reach: float = 1.0
                ) -> tuple[Parts, Callable[[], jax.Array], jax.Array, Argmax]:
    """A training step's tile split at each row's `anchor` key (`anchor_split`): the other keys' weights as
    the parts of their product with the values (`dtype`), the other keys' narrowed weights' sum `[bq]` (a
    deferred reduction, which its step takes where it schedules it) and the anchor's own weight, on a
    scaled tile (`held`) at their rows' scale in two tiers (`at_scale`); under dropout (the tile's draw's
    `multiplier`) the other keys' dropped weights at its `reach` (`kept_parts`), the anchor's undropped
    (`own`)."""
    at_anchor = keys.coords.k_pos == expand(anchor.key, keys.logits)
    small = None
    if held is not None:
        p, small = at_scale(p, held)
        # The anchor's weight is its row's largest key's, normal at any scale a call reaches (a row is scaled
        # where its weights' sum times fp32's largest passes 2^127, so that weight is at least 2^-(1 + log2
        # n) of n keys, and the scale at most 2^-(2 + log2 n)): a small weight is another key's.
        small = jnp.where(at_anchor, 0.0, small)
    others, own_tile = anchor_split(p, at_anchor, dtype)
    lowered = () if small is None else small_parts(small, dtype)

    def rest() -> jax.Array:
        # The other keys' narrowed weights' sum: a dropping call's as its products take
        # them (`kept_parts`, every key's as a kept one's, so a kept key's cancels) over its reach, a scaled
        # tile's small ones' taken back beside it.
        if multiplier is None or small is not None:
            summed = others.astype(jnp.float32).sum(axis=-1)
            return summed if small is None else summed + taken_back(small.sum(axis=-1), float(-SMALL_SHIFT))
        taken = kept_parts(jnp.where(at_anchor, 0.0, p), jnp.ones_like(p), reach, dtype)
        parts = [taken_back(part.value.astype(jnp.float32).sum(axis=-1), part.exponent)
                 if isinstance(part, product.Scaled) else part.astype(jnp.float32).sum(axis=-1)
                 for part in taken]
        return functools.reduce(jnp.add, parts) * np.float32(1 / reach)
    if multiplier is None or keys.coords.drop is None:
        return (others, *lowered), rest, own_tile, anchor
    apart = jnp.where(at_anchor, 0.0, p)
    parts = (kept_parts(apart, multiplier, reach, dtype) if small is None
             else scaled_parts(kept(apart, multiplier, reach), kept(small, multiplier, reach), dtype))
    return parts, rest, own_tile, anchor


def training_step(spec: Forward, carry: Carry, keys: Keys, rows: Gathered) -> tuple[Carry, Gathered]:
    """A training walk's carry after a tile `keys`: its state, whose sums are the weighted values kept apart
    from the anchor key's (`B`, with the initial state's), the anchor key, its own weight, and the other
    keys' weights' sum (keys alone). Where the anchor moved to this tile, the old anchor's term (its weight
    times its value row, `rows(key)` each row's at its key `[bq]`) joins `B` and the sum before the rescale
    (`split_term`, `split_rows`), and the new anchor's weight is the tile's; the tile's other keys add their
    product and their narrowed weights. So neither is summed with a key's weight cancelled out of it. On the
    scaled walk every split sum is at its rows' scale (`scaled_step`). Where the mainloop holds the sums
    (`Keys.accumulate`), they take the tile there. Returns the carry and `rows`."""
    state, arg, own, others_total = carry
    m, factor, p, value = _softmax(spec, state, keys)
    weighed = p.sum(axis=-1)
    scale = rescaled(state, factor, lambda: weighed_reach(keys, value, p), keys.coords.drop)
    anchor = argmax(arg, keys.logits, keys.coords.k_pos)
    multiplier = drawn(keys.coords, keys.coords.q_pos, keys.coords.k_pos)
    moved = anchor.peak > arg.peak
    # The old anchor's term as every split sum held it before the tile.
    term = split_term(own, moved, rows(arg.key), arg.multiplier, spec.units)

    def split(held: Scaled | None) -> Carry:
        parts, rest, own_tile, anchored = _split_tile(keys, p, value.dtype, anchor, multiplier, held,
                                                      spec.reach)
        if multiplier is not None:
            # The anchor's multiplier, which the output (`joined`) and the backward read, by its query's
            # vector and its key's, no unit axis. An anchor known before the walk (`anchored_step`) takes its
            # own after it (`anchor_multipliers`).
            anchored = anchored._replace(multiplier=drawn(keys.coords, keys.coords.query_places(),
                                                          anchored.key))
        drop = None if held is None else held.drop
        accumulate = keys.accumulate
        if accumulate is None:
            # `B` takes the old anchor's term before the factor (`split_term`), its rounding kept where the
            # walk compensates (`kept_in_turn`), then the tile's other keys' products as a step takes them.
            low = state.low
            if low is None:
                joined = state._replace(acc=in_turn(state.acc, (term,)))
            else:
                acc, acc_low = kept_in_turn(state.acc, low.acc, (term,))
                joined = state._replace(acc=acc, low=low._replace(acc=acc_low))
            products = tuple(in_units(spec, x) for x in products_of(parts, value, keys.dot, chunk_of(spec)))
            after = stepped(joined, m, factor, weighed, products, scale, held)
        else:
            # The tile's fp32 weights done with before its products, so they hold no registers through them.
            total = denominator_after(state.total, factor, weighed, held)
            acc = accumulate(state.acc, lambda sums: carry_factor(sums + term, factor, drop), parts, value)
            after = Partial(acc, m, total, scale)
        own_after, others_after = split_rows(own, others_total, factor, moved, rest(), own_tile, drop)
        return after, anchored, own_after, others_after

    raised = raised_weights(spec, keys.logits, lambda: m, keys.coords)
    return scaled_step(state, scale, split, raised=raised, branched=keys.accumulate is None), rows


def anchored(spec: Forward, start: Partial, arg: Argmax) -> Carry:
    """A training walk's carry before its first tile at each row's anchor known (`arg`: the first key at the
    keys' largest logit, from a walk of `argmax` over the logits alone, `anchored_step`): the start taken to
    the walk's final maximum, the larger of its own and the keys', which no tile moves, its bound with it
    on the scaled walk, and no key's weight yet."""
    m = jnp.maximum(start.m, arg.peak)
    factor = carried(spec, start.m, m)
    nothing = jnp.zeros_like(start.total)
    scale = None if start.scale is None else start.scale._replace(bound=factor * start.scale.bound)
    return (Partial(expand(factor, start.acc) * start.acc, m, factor * start.total, scale), arg, nothing,
            nothing)


def anchored_step(spec: Forward, carry: Carry, keys: Keys) -> Carry:
    """`training_step` at the anchor and the final maximum known before the walk (`anchored`'s carry): the
    tile's weights at that maximum, so the sums take no maximum's factor and no old anchor's term ever joins
    them; the anchor's own weight from its own tile and the other keys' product and narrowed weights, each
    summed apart, as the gathering walk keeps them. No reduction finds a maximum or an anchor; the sums the
    mainloop holds take the product in place, unscaled (`Keys.accumulate`'s `scale` None), but on a scaled
    tile, whose sums take their rows' change of scale (`scaled_step`)."""
    state, arg, own, others_total = carry
    # The derived forms' weights at the known maximum, which no tile moves, a dropping call's too: its draw
    # multiplies the product's weights alone (`multiplier` below).
    _, _, p, value = _softmax(spec, state, keys)
    # A quantized model's weights in the value product its codes at the row's maximum, each at most
    # `rounds` and exact in the values' dtype; the denominator the weights themselves (`Forward.rounds`).
    taken = p if spec.rounds is None else coded(p, spec.rounds)
    scale = rescaled(state, jnp.ones_like(state.total), lambda: weighed_reach(keys, value, taken),
                     keys.coords.drop)
    multiplier = drawn(keys.coords, keys.coords.q_pos, keys.coords.k_pos)

    def split(held: Scaled | None) -> Carry:
        parts, rest, own_tile, anchor = _split_tile(keys, taken, value.dtype, arg, multiplier, held,
                                                    spec.reach)
        # The tile's fp32 weights' sum and its other keys' narrowed weights' sum taken before its products,
        # so neither the weights nor their narrowed copies widened back stay live across them and cause
        # register spills.
        if held is None:
            total, others = state.total + p.sum(axis=-1), others_total + rest()
            accumulate = keys.accumulate
            acc = (accumulate(state.acc, None, parts, value) if accumulate is not None
                   else state.acc + in_units(spec, summed_products(parts, value, keys.dot)))
            return Partial(acc, state.m, total, scale), anchor, own + own_tile, others
        drop = held.drop
        total = power2(state.total, drop) + power2(p.sum(axis=-1), -held.exponent, reach=TWO_FACTOR_REACH)
        others = power2(others_total, drop) + rest()
        if keys.accumulate is None:
            acc = power2(state.acc, expand(drop, state.acc)) + in_units(spec, summed_products(parts, value,
                                                                                      keys.dot))
        else:
            rescale = Taken(keys.coords, None, held)
            acc = keys.accumulate(state.acc, rescale, parts, value)
        return Partial(acc, state.m, total, scale), anchor, power2(own, drop) + own_tile, others

    raised = raised_weights(spec, keys.logits, lambda: state.m, keys.coords)
    return scaled_step(state, scale, split, raised=raised, branched=keys.accumulate is None)


def tiles_walked[C](lo, hi, step: Callable[[jax.Array, C], C], carry: C, most: int | None = None) -> C:
    """`step(index, carry)` over a program's tiles `lo` to `hi`, from `carry`: `jax.lax.fori_loop`'s, a
    kernel's loop of traced bounds (a Pallas mainloop's, which Triton pipelines); given `most`, the tiles the
    call holds (static), a loop counted from 0 while under `most` and under `hi` past `lo`, so its program
    states at most `most` trips beside the spans' bounds (`dew.telemetry.instrumentation._counted_trips`): a
    program XLA runs whole (the plain-JAX mainloop's), whose loop of traced bounds alone stated no trip count,
    and a CPU training step at 3,072 tokens on that mainloop no FLOPs (`Trainer.step_flops` None)."""
    if most is None:
        return jax.lax.fori_loop(lo, hi, step, carry)

    def stepped(state: tuple[jax.Array, C]) -> tuple[jax.Array, C]:
        trip, carried = state
        return trip + 1, step(lo + trip, carried)

    return jax.lax.while_loop(lambda state: (state[0] < most) & (lo + state[0] < hi), stepped,
                              (jnp.int32(0), carry))[1]


def joined(carry: Carry, rows: Callable[[jax.Array], jax.Array], power: float = 1.0) -> Partial:
    """A training walk's state with its split sums joined, the anchor's term added back (`split_output`, kept
    at `power`, `kept`), the weighted values the output normalizes, at its rows' scale on the scaled walk."""
    split, arg, own, _ = carry
    return split._replace(acc=split_output(split.acc, kept(own, arg.multiplier, power), rows(arg.key)))


def argmax(state: Argmax, logits: jax.Array, k_pos: jax.Array) -> Argmax:
    """`Argmax` after a tile's logits (-inf where unseen) at its keys' indices `k_pos` `[1, bk]`."""
    tile_peak = logits.max(axis=-1)
    first = jnp.min(jnp.where(logits == expand(tile_peak, logits), k_pos, jnp.iinfo(jnp.int32).max), axis=-1)
    return Argmax(jnp.maximum(state.peak, tile_peak),
                  jnp.where(tile_peak > state.peak, first.astype(jnp.int32), state.key))


def anchor_split(p: jax.Array, at_anchor: jax.Array, dtype) -> tuple[jax.Array, jax.Array]:
    """A tile's weights `p` (fp32) split at the anchor key (`at_anchor`): the others narrowed to `dtype`, the
    left operand of the product that adds to `B = sum_{j != c} e_j v_j`, and the anchor's own weight `[bq]`
    as it is, fp32, which enters no product, only the output's join (`joined`) and D (`split_delta`), so no
    narrowing loses it: rounded to fp16, a tiny anchor weight beside a sink flushes to 0 before a dropping
    call's multiplier scales it."""
    return (narrow(jnp.where(at_anchor, 0.0, p), dtype), jnp.where(at_anchor, p, 0.0).sum(axis=-1))


def split_term(own: jax.Array, moved: jax.Array, old_value: jax.Array,
               old_multiplier: jax.Array | None = None, power: float = 1.0) -> jax.Array:
    """The old anchor's term a training step's split sums join where the anchor moved (`moved` `[bq]`): its
    weight `own` before the tile (under dropout kept at `power` by its draw `old_multiplier`, `kept`) times
    its value row `old_value` `[bq, Dv]`; zero elsewhere."""
    old = old_value.astype(jnp.float32)
    return jnp.where(expand(moved, old), expand(kept(own, old_multiplier, power), old) * old, 0.0)


def split_rows(own: jax.Array, others_total: jax.Array, alpha: jax.Array, moved: jax.Array, rest: jax.Array,
               own_tile: jax.Array, drop: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """A training step's row sums after a tile (`training_step`): the anchor's own weight (the tile's where
    the anchor moved to it), and the other keys' weights' sum, the tile's `rest` `[bq]` added and the old
    anchor's weight joining it where it moved, each taken by `alpha` and a scaled tile's `drop`."""
    total = carry_factor(others_total + jnp.where(moved, own, 0.0), alpha, drop) + rest
    return jnp.where(moved, own_tile.astype(jnp.float32), carry_factor(own, alpha, drop)), total


NORMALIZED = -1.0
"""A split row's shift (`Split.shift`) where its sums are normalized over its natural denominator, an output
residual's (`attention.output_split`), not at `2^-shift`: every shift a walk takes (`Scale.exponent`) is at
least 0, so the sentinel needs no residual beside the shift (`normalized_rows`)."""


def normalized_rows(shift: jax.Array) -> jax.Array:
    """Which rows of a split's `shift` hold normalized sums (`NORMALIZED`)."""
    return shift < 0


def split_residuals(split: Partial, own: jax.Array, others_total: jax.Array) -> tuple[jax.Array, ...]:
    """A training walk's split sums for the backward as the walk left them, and their rows' shift
    (`Split.shift`): their scale's exponent on the scaled walk (`SCALED_WALK`), else 0."""
    shift = jnp.zeros_like(own) if split.scale is None else split.scale.exponent
    return split.acc, own, others_total, shift


def split_output(others: jax.Array, own: jax.Array, anchor_value: jax.Array) -> jax.Array:
    """The weighted values of every key, `B` and the anchor's own term (`anchor_value`, its value row)."""
    return others + expand(own, others) * anchor_value.astype(jnp.float32)


def merge(spec: Forward, first: Partial, second: Partial) -> Partial:
    """Two states over disjoint keys as one, `first`'s keys before `second`'s: each taken to the larger
    maximum and summed, in that order. Either may hold no key whatever the call (a slice past a row's
    keys), so `empty` is its identity under every spec. Evaluated by the derived forms (`_stated`'s) over
    the states' rows whatever their leading axes (`_rows`), joining scaled states via `_scaled_merge`."""
    # A state's maximum at the forms' floor (`LEAST`): a residual's row of no key gives it back -inf
    # (`finished_rows`), the forms' arithmetic NaN from it, as `resumed` takes an initial state's.
    floored = [state._replace(m=jnp.maximum(state.m, LEAST).astype(state.m.dtype))
               for state in (first, second)]
    flat, other = _rows(floored[0]), _rows(floored[1])
    key, shapes = _stated(spec, flat)
    fields = _slotted(key, shapes)
    joined: list[Partial] = []

    def own(firsts, seconds, parts):
        del firsts, seconds
        factor = dict(zip(fields, parts, strict=True))["total"]
        assert isinstance(factor, Merged)
        m = jnp.maximum(flat.m, other.m)
        joined.append(_scaled_merge(flat, other, m, (factor.first, factor.second)))
        return tuple(getattr(joined[0], field) if field in ("acc", "total") else None for field in fields)

    scaled = first.scale is not None or second.scale is not None
    merged = derived_forms(*key).merge(tuple(getattr(flat, field) for field in fields),
                                       tuple(getattr(other, field) for field in fields), shapes=shapes,
                                       merged=own if scaled else None)
    found = Partial(**dict(zip(fields, merged, strict=True)))
    if joined:
        found = found._replace(scale=joined[0].scale)
    leading = first.m.shape
    return jax.tree.map(lambda part: part.reshape(*leading, *part.shape[1:]), found)


def _scaled_merge(first: Partial, second: Partial, m: jax.Array, factors: tuple[jax.Array, jax.Array]
                  ) -> Partial:
    """`merge`'s join of two states one of which holds a scale (`Scale`; an unscaled one's from its sums,
    `scale_of`), each taken to the joined maximum `m` by its factor of `factors` and to the joined scale, the
    larger of theirs and the one their joined bound takes, a power of two on the product (`carry_factor`)."""
    ones, others = scale_of(first), scale_of(second)
    a, b = factors
    bound = a * ones.bound + b * others.bound
    exponent = jnp.maximum(jnp.maximum(ones.exponent, others.exponent), exponent_of(bound))
    drops = ones.exponent - exponent, others.exponent - exponent
    acc = carry_factor(first.acc, a, drops[0]) + carry_factor(second.acc, b, drops[1])
    total = carry_factor(first.total, a, drops[0]) + carry_factor(second.total, b, drops[1])
    return Partial(acc, m, total, Scale(exponent, bound))


def scale_of(state: Partial) -> Scale:
    """`state`'s scale: its own, else an unscaled state's, no exponent and its sums' largest magnitude its
    bound (`resumed`'s)."""
    if state.scale is not None:
        return state.scale
    bound = jnp.max(jnp.abs(state.acc), axis=-1) * np.float32(2.0 ** -BOUND_UNIT)
    return Scale(jnp.zeros_like(state.total), bound)


def merged(spec: Forward, stacked: Partial, axis: int) -> Partial:
    """States over disjoint keys stacked on `axis` (a split launch's slices, `imported`) merged pairwise into
    one (`merge` over their rows whatever their leading axes), so `n` slices trace about `log2(n)`
    merges rather than `n - 1`. The derived merge is associative (`tests/test_algebra_laws.py`), so any tree
    of merges matches the fold. A level of an odd count carries its last slice to the next, an empty slice
    (maximum `-inf`) adds nothing, and scaled slices join at their joined scale."""
    def taken(state: Partial, start: int, stop: int, stride: int = 1) -> Partial:
        return jax.tree.map(lambda part: jax.lax.slice_in_dim(part, start, stop, stride, axis), state)

    while (count := stacked.m.shape[axis]) > 1:
        pairs = 2 * (count // 2)
        level = merge(spec, taken(stacked, 0, pairs, 2), taken(stacked, 1, pairs, 2))
        if count % 2:
            level = jax.tree.map(lambda merged, last: jnp.concatenate([merged, last], axis), level,
                                 taken(stacked, pairs, count))
        stacked = level
    return jax.tree.map(lambda part: jnp.squeeze(part, axis), stacked)


def output_of(acc: jax.Array, denominator: jax.Array, *, guarded: bool, held: DTypeLike | None = None
              ) -> jax.Array:
    """The weighted values `acc` over their denominator, any leading axes: zero for a query that saw nothing
    where it may (`guarded`: a walk's whose row may see none, or one from a state), NaN where its denominator
    is (`nan_massless`); a subnormal ratio kept where the arithmetic flushes one, and one past the dtype
    `held`'s largest held there (`quotient`)."""
    if not guarded:
        return quotient(lambda sums: sums / expand(denominator, sums), acc, denominator, held=held)
    safe = jnp.where(denominator > 0, denominator, 1.0)
    out = quotient(lambda sums: sums / expand(safe, sums), acc, safe, held=held)
    return jnp.where(expand(denominator > 0, acc), out, expand(_unheld(denominator), acc))


def quotient(ratio: Callable[[jax.Array], jax.Array], acc: jax.Array, total: jax.Array, *,
             held: DTypeLike | None = None) -> jax.Array:
    """`ratio(acc)`, the weighted values `acc` `[..., Dv]` over their rows' `total` `[...]` as its caller
    divides them; where the arithmetic flushes a subnormal result (`bodies.subnormals`: XLA's CPU, per
    primitive), each element whose quotient may fall below fp32's least normal is divided raised to
    its row's total's binade (`dew.nn.float_bits.raised_exactly`, from its bits) and taken back in the one
    rounding of the correctly rounded division (`lowered_divide`), keeping subnormal results while every
    other element's bits stay the plain ratio's. Wider sums (a float64 truth's) keep their subnormals as they
    are. Where `held` (a dtype: a dropout-free call's values' of no initial state, `Forward.largest`; an fp32
    call's walk's, `MosaicForward.parts`), a quotient of finite sums is a mean of finite values, within
    that dtype's largest, so one past it is its weights' or its sums' rounding, held there by selection: an
    fp16 weight rounds up by as much as 2^-11 of it where the denominator sums it unrounded (pushing a mean
    of 65504 values past fp16's largest), and a scaled row's sums of values at fp32's largest can round up an
    ulp onto 2^127 at total 1/2 (quotient 2^128). An infinite value's sum
    stays infinite or NaN, its quotient as it is; a dropping call's or a state's may pass the values'
    largest, as the reference's does."""
    def divided(*, flushing: bool) -> jax.Array:
        plain = ratio(acc)
        if not flushing:
            return plain
        divisor = expand(total, acc)
        div_binade = binade_of(divisor)
        apart = binade_of(acc) - div_binade
        raised = jnp.where(apart < -124, -apart, 0)
        lifted = raised_exactly(acc, raised)
        # Use correctly_rounded_divide (which preserves tangents) for large totals where XLA:CPU flushes 1/d.
        safe_plain = jnp.where(div_binade >= 126, correctly_rounded_divide(acc, divisor), plain)
        return jnp.where(raised > 0, lowered_divide(lifted, divisor, raised), safe_plain)

    out = bodies.subnormals(divided, acc.dtype)
    return out if held is None else saturated(out, finite(acc), held)


def finished_rows(spec: Forward, state: Partial, *, initial: bool) -> tuple[jax.Array, jax.Array]:
    """The block's residual rows (`finish`'s): the maximum (0 for a query that saw nothing and started from no
    state, as the reference's; -inf for one that saw nothing elsewhere, the walk's start `LEAST` given back
    as the residual's convention) in the units the backward recomputes its logits in, natural, or raw
    products where the forward's are (`Forward.raw`), the products of the query its call's power of two took
    (`Forward.prescale`), and the denominator, natural (a scaled walk's taken back from its rows' scale,
    `SCALED_WALK`)."""
    m = state.m if spec.raw else spec.naturalized(state.m)
    m = jnp.where(no_keys(state.total), 0.0 if spec.guarded or initial else -jnp.inf, m)
    if state.scale is None:
        return m, state.total
    return m, power2(state.total, state.scale.exponent, reach=TWO_FACTOR_REACH)


def finished_quotient(spec: Forward, state: Partial, *,
                      held: bool = False, hooked: bool = False) -> jax.Array:
    """The settled fp32 quotient `[bq, Dv]` before any output hook (`finish` without `finished_rows`)."""
    acc, total = dropped_total(spec, state.acc, state.total)
    state = state._replace(acc=acc, total=total)
    bound = jnp.float32 if held else spec.largest
    out = quotient(lambda acc: _derived_output(spec, state._replace(acc=acc)), state.acc, state.total,
                   held=bound)
    return settled_store(spec, out, state.acc, state.total, hooked=hooked, held=bound)


def finish(spec: Forward, state: Partial, *, initial: bool, output_mod: Callable | None = None,
           output_params: tuple[jax.Array, ...] = (), normalized: bool = False, held: bool = False
           ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The block's fp32 output `[bq, Dv]` (`finished_quotient` or normalized `acc`) and residual rows."""
    m, denominator = finished_rows(spec, state, initial=initial)
    if normalized:
        out = jnp.where(expand(means.holding(state.total), state.acc), state.acc, 0.0)
    else:
        out = finished_quotient(spec, state, held=held, hooked=output_mod is not None)
    if output_mod is not None:
        out = output_mod(out, *map(kept_value, output_params))
    return out, m, denominator


def dropped_total(spec: Forward, acc: jax.Array, total: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`acc` and `total` with the rest of a dropping call's multiplier (`dropped` over `units`) in the one
    division (applying the multiplier after division can overflow fp32's largest): the total's, or where
    that passes fp32's largest the sums'."""
    if spec.dropped == 1.0:
        return acc, total
    rest = np.float32(spec.units / spec.dropped)
    over = expand(~finite(total * rest), acc)
    return jnp.where(over, acc / rest, acc), jnp.where(finite(total * rest), total * rest, total)


def narrowed_of(dtype: DTypeLike) -> DTypeLike | None:
    """`Forward.narrowed` of an output of `dtype`: a 16-bit dtype, which an fp32 output is narrowed to; None
    for fp32's."""
    return dtype if jnp.dtype(dtype).itemsize == 2 else None


def midpoint_settled(out: jax.Array, acc: jax.Array, divisor: jax.Array, dtype: DTypeLike) -> jax.Array:
    """`narrowing_settled` at `dtype`'s overflow midpoint alone (its largest and half an ulp, the one tie
    whose narrowing turns a finite output to inf), at a row's cost, where a whole tile's settle costs
    extra live registers and causes epilogue spills. The exact quotient is below the midpoint where `|acc|`
    is below the midpoint times `divisor`: the row's divisor
    taken to [1/2, 1) by a power of two from its bits, exactly, the midpoint's product with it formed exact
    once a row (`two_product`'s bit split, its residual normal however small the divisor, its rounded part
    within fp32's range at bf16's midpoint), and `|acc|` taken by the same power, an element's one product,
    exact where it is near the midpoint's; there `out` an fp32 ulp nearer zero, which narrows to the
    largest. Every other value `out` as it is: a narrowing in the kernel rounds an ordinary tie twice, its
    bound with its sums' and exponentials' roundings at fp32's resolution (`narrowing_settled`)."""
    found = jnp.finfo(dtype)
    midpoint = np.float32(float(found.max) + float(found.eps) * 2.0 ** (found.maxexp - 2))
    nearer = np.nextafter(midpoint, np.float32(0.0))
    # 2^-(binade + 1) a row from its exponent's bits (a normal divisor's; one past fp32's range is no
    # midpoint's, its product passing fp32's largest).
    power = jax.lax.bitcast_convert_type(
        jnp.left_shift(jnp.clip(126 - binade_of(divisor), 1, 254), 23).astype(jnp.int32), jnp.float32)
    high, low = two_product(divisor * power, jnp.full_like(divisor, midpoint), bit_split=True)
    below = (jnp.abs(acc) * expand(power, acc) - expand(high, acc)) < expand(low, acc)
    within = (jnp.abs(out) == midpoint) & below
    return jnp.where(within, jnp.where(out > 0, nearer, -nearer), out)


def settled_store(spec: Forward, out: jax.Array, acc: jax.Array, divisor: jax.Array, *,
                  hooked: bool, held: DTypeLike | None = None) -> jax.Array:
    """A finished quotient `out` of `acc` over `divisor` as its call stores it, the one policy `finish` and
    the Mosaic split join take: narrowed to 16 bits unhooked (`Forward.narrowed`), settled for it, at the
    overflow midpoint alone in a register epilogue (`midpoint_settled`), else rounded to odd. Where `out` was
    already saturated to a dtype whose largest is within `spec.narrowed`'s (`held`), no finite sum's quotient
    can reach the overflow midpoint (which lies half an ulp above `spec.narrowed`'s largest), and an infinite
    sum's quotient is infinite or NaN, so `midpoint_settled` is an identity."""
    if spec.narrowed is None or hooked:
        return out
    if (spec.registered and held is not None
            and float(jnp.finfo(held).max) <= float(jnp.finfo(spec.narrowed).max)):
        return out
    settle = midpoint_settled if spec.registered else narrowing_settled
    return settle(out, acc, divisor, spec.narrowed)


def inverse(total: jax.Array) -> jax.Array:
    """Each query's `1 / total`, zero where it saw nothing (`means.holding` on flushing lanes, `total > 0`
    in non-flushing GPU kernels where `stop_gradient` does not lower), NaN where its total is
    (a row of no mass its spans do not exclude, `nan_massless`)."""
    held = bodies.subnormals(lambda *, flushing: means.holding(total) if flushing else total > 0,
                             total.dtype)
    return jnp.where(held, 1.0 / jnp.where(held, total, 1.0), _unheld(total))


def _unheld(total: jax.Array) -> jax.Array:
    """What a quotient over a `total` of no mass reads: zero, NaN where the total is NaN (`nan_massless`)."""
    return jnp.where(total != total, total, 0.0)


def hooked(score_mod: Callable, logits: jax.Array, q_pos, k_pos, params) -> jax.Array:
    """Apply `score_mod` (rewritten via `tuning.prepared`) to a tile's logits."""
    return tuning.prepared(score_mod)(logits, q_pos, k_pos, *params)


def _scaled(x: jax.Array, rows: bool = False) -> tuple[jax.Array, jax.Array]:
    # Two 1D max reductions instead of 2D max so Mosaic GPU accumulator layouts lower cleanly.
    largest = jnp.max(jnp.abs(x), axis=-1)
    top = largest if rows else jnp.max(largest)
    exponent = jnp.where(top > 0, jnp.ceil(jnp.log2(jnp.where(top > 0, top, 1.0))), 0.0)
    exponent = jnp.where(finite(exponent), exponent, 0.0)
    return power2(x, expand(14.0 - exponent, x) if rows else 14.0 - exponent), exponent - 14.0


def running_parts(x: jax.Array, exponent: jax.Array, dtype=jnp.float16
                  ) -> tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array]]:
    """Split fp32 tile `x` into two `dtype` parts at a running walk scale `(new_exp, shift, parts)`."""
    new = jnp.maximum(exponent, tile_exponent(x))
    return new, running_shift(exponent, new), parts_at(x, new, dtype)


def tile_exponent(x: jax.Array) -> jax.Array:
    largest = jnp.max(jnp.max(jnp.abs(x), axis=-1))
    tile = jnp.ceil(jnp.log2(jnp.where(largest > 0, largest, 1.0)))
    return jnp.where((largest > 0) & finite(tile), tile, -jnp.inf)


def running_shift(old: jax.Array, new: jax.Array) -> jax.Array:
    return jnp.where(old == -jnp.inf, 0.0, old - jnp.where(new == -jnp.inf, 0.0, new))


def parts_at(x: jax.Array, exponent: jax.Array, dtype=jnp.float16) -> tuple[jax.Array, jax.Array]:
    return split_parts(scalar_power2(x, jnp.where(exponent == -jnp.inf, 0.0, 14.0 - exponent)), dtype)


def split_parts(x: jax.Array, dtype=jnp.float16) -> tuple[jax.Array, jax.Array]:
    high = x.astype(dtype)
    return high, (x - high.astype(jnp.float32)).astype(dtype)


def running_restored(value: jax.Array, exponent: jax.Array) -> jax.Array:
    return scalar_power2(value, jnp.where(exponent == -jnp.inf, 0.0, exponent - 14.0))


def restored(value: jax.Array, exponent: jax.Array | float) -> jax.Array:
    if isinstance(exponent, int | float):
        return taken_back(value, exponent)
    return power2(value, exponent if exponent.ndim == 0 else expand(exponent, value))


def _fp16_scaled(x: jax.Array, rows: bool = False) -> tuple[jax.Array, jax.Array]:
    scaled, exponent = _scaled(x, rows)
    return scaled.astype(jnp.float16), exponent


def cotangent_parts(cotangents: jax.Array, dtype, *, accurate: bool) -> Parts:
    """Split fp32 score cotangents into `dtype` product parts (1/3 bf16, 2 scaled fp16, or fp32)."""
    return tuple(formed_parts(cotangents, dtype, accurate=accurate))


def formed_parts(cotangents: jax.Array, dtype, *, accurate: bool, rows: bool = False
                 ) -> Iterator[jax.Array | product.Scaled]:
    if dtype == jnp.float32:
        yield cotangents
        return
    if dtype == jnp.bfloat16:
        yield from product.bf16_parts(cotangents, product.bf16_part_count(accurate=accurate), saturating=1)
        return
    scaled, high_exponent = _scaled(cotangents, rows)
    high = scaled.astype(dtype)
    yield product.Scaled(high, high_exponent)
    low, low_exponent = _fp16_scaled(scaled - high.astype(jnp.float32), rows)
    yield product.Scaled(low, low_exponent + high_exponent)


def cotangent_product(cotangents: jax.Array, operand: jax.Array,
                      dot: Callable[[jax.Array, jax.Array], jax.Array], *, accurate: bool) -> jax.Array:
    return summed_products(cotangent_parts(cotangents, operand.dtype, accurate=accurate), operand, dot)


def summed_products(parts: Parts, operand: jax.Array,
                    dot: Callable[[jax.Array, jax.Array], jax.Array]) -> jax.Array:
    def taken(part) -> jax.Array:
        if isinstance(part, product.Scaled):
            return restored(dot(part.value, operand), part.exponent)
        return dot(part, operand)

    first, *rest = parts
    total = taken(first)
    for part in rest:
        total = total + taken(part)
    return total


def weights_parts(weights: jax.Array, dtype, rows: bool = False, *, split: bool = False) -> Parts:
    if jnp.dtype(dtype) == jnp.float16:
        if split:
            scaled, exponent = _scaled(weights, rows)
            return tuple(product.Scaled(part, exponent) for part in split_parts(scaled))
        return (product.Scaled(*_fp16_scaled(weights, rows)),)
    return (weights.astype(dtype),)


def narrowed(x: jax.Array, dtype) -> jax.Array:
    (part,) = weights_parts(x, dtype)
    if isinstance(part, product.Scaled):
        return taken_back(part.value.astype(jnp.float32), part.exponent)
    return part.astype(jnp.float32)


def value_weights(exponentials: jax.Array, weights: jax.Array, dtype, dropped: bool = False) -> jax.Array:
    if dtype == jnp.bfloat16:
        return weights.astype(dtype)
    if dropped:
        return narrowed(exponentials, dtype)
    return exponentials.astype(dtype).astype(jnp.float32)


def value_parts(weights: jax.Array, dtype) -> Parts:
    return weights_parts(weights, dtype, rows=True)


def softmax_of(logits: jax.Array, values: jax.Array, *, base2: bool, keys_first: bool = False,
               held: bool = False, raw: float | None = None, guarded: bool = True) -> jax.Array:
    """Whole-tile softmax-value contraction declared to `dew.algebra.derive.Reduction`."""
    exponent = jnp.exp2 if base2 else jnp.exp
    keys_axis = 0 if keys_first else 1
    m = jnp.max(logits, axis=keys_axis)
    safe = jnp.maximum(m, jnp.finfo(logits.dtype).min)
    anchor = safe[None, :] if keys_first else safe[:, None]
    difference = logits - anchor
    if raw is not None:
        difference = difference * np.float32(raw)
    p = exponent(jnp.where(logits < anchor, difference, 0.0) if held else difference)
    total = jnp.sum(p, axis=keys_axis)
    over = jnp.where(total == 0, 1.0, total) if guarded else total
    subscripts, per_query = ("kq,kd->dq", over[None, :]) if keys_first else ("qk,kd->qd", over[:, None])
    summed = float32_einsum(subscripts, p.astype(values.dtype), values, precision=REFERENCE_PRECISION,
                            preferred_element_type=jnp.float32)
    return summed / per_query


def declaration(*, base2: bool, keys_first: bool = False, factor: float | None = None, natural: bool = False,
                raw: float | None = None, guarded: bool = True):
    """Build `derive.Reduction` for `softmax_of` (`derived_forms`)."""
    tile = ("keys", "rows") if keys_first else ("rows", "keys")

    def walked(logits, values):
        scaled = logits if factor is None else logits * np.float32(factor)
        return softmax_of(scaled, values, base2=base2, keys_first=keys_first, held=natural and raw is None,
                          raw=raw, guarded=guarded)

    if natural:
        stated = {"exponential": natural_exp,
                  "rescale": functools.partial(natural_carried, raw=raw is not None,
                                               scale=1.0 if raw is None else raw)}
    else:
        # A raw fold's weights are its products' difference times `raw`, which its exponential and rescale
        # carry (`fold_exp`).
        stated = {} if raw is None else {"exponential": fold_exp,
                                         "rescale": lambda m, safe: fold_exp(m - safe, raw)}
    return derive.Reduction(walked, {"logits": tile, "values": ("keys", "width")}, walked="keys",
                            exponent=2 if base2 else "e", undifferentiated=True, **stated)


@functools.cache
def derived_forms(base2: bool, keys_first: bool = False, factor: float | None = None, natural: bool = False,
                  raw: float | None = None, guarded: bool = True) -> Derived:
    """The forward's derived forms (`declaration`'s), which `plain_step`, `merge` and `finish` compute by; a
    step over raw products, their `factor` (`declaration`). The fast form's are the fast class's; the
    accurate form's (`natural`) the accurate class's, which admits no reordering past the error-free rules."""
    from dew.algebra import SATURATION
    declared = declaration(base2=base2, keys_first=keys_first, factor=factor, natural=natural, raw=raw,
                           guarded=guarded)
    return walks.derive(declared, accurate=natural, saturation=SATURATION)


def _form_key(spec: Forward) -> tuple:
    """The derived forms' key's part past the fold and the products' factor (`derived_forms`): the accurate
    form's natural and a raw product's scale (`Forward.raw`), a raw fold's the factor its difference takes
    (`Forward.subtracted`), the fast form's none; and whether a query may see no key (`Forward.guarded`, or a
    state from an initial one), whose finish holds its total from 0, as the hand finish's (`finish`)."""
    guarded = spec.guarded or spec.initial
    if spec.natural:
        return (True, spec.scale if spec.raw else None, guarded)
    return (False, float(np.float32(spec.scale * LOG2E)) if spec.raw else None, guarded)


def _slotted(key: tuple, shapes: Mapping) -> tuple[str, ...]:
    """The `Partial` field each of the derived forms' (`derived_forms(*key)`) carried states is
    (`Derived.slots`) at a walk of tiles of `shapes`, by its role: its maximum `m`, its sum `total`, its
    contraction (the weights' product with the values) `acc`."""
    slots = derived_forms(*key).slots
    assert slots is not None, "a reduction's derived forms name their slots"
    fields = tuple({"max": "m", "sum": "total", "contraction": "acc"}[role] for role, _ in slots(shapes))
    if sorted(fields) != ["acc", "m", "total"]:
        raise derive.Refused(f"the derived forms carry {fields}, not a softmax's maximum, total and sums")
    return fields


def _stated(spec: Forward, state: Partial) -> tuple[tuple, dict]:
    """The derived forms a merge or a finish of `state` reads, and the walk's tiles it names them by: its
    base's walk, queries first, over tiles of a key per query of the state's own dtypes beside its rows (fp32
    a kernel's; float64 a truth's run, its forms derived apart): a merge's and a finish's forms read the state
    alone, a maximum, a total and a row's sums a query, the same at any keys a tile and any values' dtype (a
    product's sums, `softmax_of`), so the forms of any walk of the state's are these, whatever walk came
    before (a hand-written step's, a dropping walk's, a supplied state)."""
    rows, width = state.m.shape[-1], state.acc.shape[-1]
    tiles = {"logits": ((rows, rows), state.m.dtype), "values": ((rows, width), state.acc.dtype)}
    return (spec.base2, False, None, *_form_key(spec)), tiles


def _step_forms(spec: Forward, keys: Keys):
    """The derived forms of a walk's step over the tile `keys` (`derived_forms`), its tiles by name and its
    states' slots: over the raw products where the mainloop gives them (`logits_of`), their factor the
    declaration's own."""
    raw = keys.products is not None
    key = (spec.base2, bool(keys.coords.keys_first), spec.factor if raw else None, *_form_key(spec))
    tiles = {"logits": keys.products if raw else keys.logits, "values": keys.values}
    return derived_forms(*key), tiles, _slotted(key, {name: (value.shape, value.dtype)
                                                      for name, value in tiles.items()})


def _softmax(spec: Forward, state: Partial, keys: Keys):
    """A tile's softmax by the derived forms: the running maximum the forms' step reaches, the factor the
    state's sums take, the tile's weights (the denominator's terms, before their narrowing for the product)
    and values."""
    forms, tiles, fields = _step_forms(spec, keys)
    taken: list = []

    def own(states, parts, _advanced):
        # The sums kept as they were: the walk takes the tile's weights and values itself, so the forms
        # evaluate no product here.
        taken.append(dict(zip(fields, parts, strict=True)))
        return tuple(held if field in ("acc", "total") else None
                     for field, held in zip(fields, states, strict=True))

    derived = forms.step(tuple(getattr(state, field) for field in fields), tiles, product=keys.dot,
                         stepped=own)
    m = dict(zip(fields, derived, strict=True))["m"]
    accumulated, added = taken[0]["acc"], taken[0]["total"]
    assert isinstance(accumulated, Accumulated) and isinstance(added, Added)
    return m, added.factor, added.terms, accumulated.values


def plain_step(spec: Forward, state: Partial, keys: Keys) -> Partial:
    """The state after a tile `keys` by the derived forms: its logits (-inf where a query does not see a key,
    `modify`'s) and values, its maximum, rescale and weights the forms'; the weighted values'
    sums the mainloop's where it holds them (`Keys.accumulate`), every product the mainloop's (`Keys.dot`), a
    keys-first tile's (`Coords.keys_first`) `[Dv, bq]`. A compensated walk's (`Low`) takes its sums as the
    template's step does (`stepped`), a chunk of keys a product; a scaled walk's (`SCALED_WALK`) its rows'
    scale (`rescaled`, `scaled_step`). A dropping call's draw (`drawn`) takes the product's weights alone,
    never the denominator's (`tile_parts`)."""
    forms, tiles, fields = _step_forms(spec, keys)
    held_by, plain = keys.accumulate, state.low is None
    drop = keys.coords.drop
    multiplier = drawn(keys.coords, keys.coords.q_pos, keys.coords.k_pos)
    after: list[Partial] = []

    def own(states, parts, advanced):
        taken = dict(zip(fields, parts, strict=True))
        accumulated, added = taken["acc"], taken["total"]
        assert isinstance(accumulated, Accumulated) and isinstance(added, Added)
        value, axis = accumulated.values, keys.coords.key_axis
        scale = rescaled(state, added.factor, lambda: weighed_reach(keys, value, added.terms, axis=axis),
                         drop)

        def step(held: Scaled | None) -> Partial:
            if plain and held_by is not None:
                # The denominator from the forms' terms before the product so the tile's fp32 weights die
                # when narrowed; the weighted values' sums the mainloop's accumulators hold.
                weighed = added.terms.sum(axis=axis)
                total = (states[fields.index("total")] * added.factor + weighed if held is None
                         else denominator_after(states[fields.index("total")], added.factor, weighed, held))
                parts = ((accumulated.weights,) if held is None and multiplier is None
                         else tile_parts(added.terms, held, value.dtype, multiplier, axis=axis,
                                         reach=spec.reach))
                # The weighted values' sums taken by their factor, a row's (none where the forms state none),
                # and a scaled tile's change of scale.
                taken = Taken(keys.coords, accumulated.factor, held)
                acc = held_by(states[fields.index("acc")], taken, parts, value)
                return Partial(acc, state.m, total, scale)
            # The template's step over the forms' weights (the denominator's terms, before their narrowing
            # for the product) and rescale.
            products = _times(keys.dot, value, added.terms, multiplier=multiplier, chunk=chunk_of(spec),
                              held=held, spec=spec)
            return stepped(state, state.m, added.factor, added.terms.sum(axis=axis), products, scale, held)

        # Use the same already-advanced anchor as the ordinary weights, including rounded ties.
        maximum = advanced[fields.index("m")]
        raised = raised_weights(spec, keys.logits, lambda: maximum, keys.coords)
        after.append(scaled_step(state, scale, step, raised=raised, branched=held_by is None))
        return tuple(getattr(after[0], field) if field in ("acc", "total") else None for field in fields)

    derived = forms.step(tuple(getattr(state, field) for field in fields), tiles, product=keys.dot,
                         stepped=None if held_by is None and plain and state.scale is None and drop is None
                         else own)
    found = Partial(**dict(zip(fields, derived, strict=True)))
    return found if not after else found._replace(scale=after[0].scale, low=after[0].low)


def _rows(state: Partial) -> Partial:
    """`state` with its leading axes and its rows one axis of rows (`acc` `[rows, Dv]`, `m` and `total`
    `[rows]`, a scale's alike): each row's softmax is its own, so a merge or a finish of a split decode's
    states (`[..., splits, ..., bq]`, `decode_launch._combined`) is the declaration's over all their
    rows."""
    leading = state.m.ndim
    return jax.tree.map(lambda part: part.reshape(-1, *part.shape[leading:]), state)


def _derived_output(spec: Forward, state: Partial) -> jax.Array:
    """`finish`'s output before its hook by the derived forms (`_stated`'s): the weighted values over their
    total, zero for a query that saw nothing, over the state's rows whatever its leading axes (`_rows`)."""
    flat = _rows(state)
    key, shapes = _stated(spec, flat)
    fields = _slotted(key, shapes)
    finished = derived_forms(*key).finish(tuple(getattr(flat, field) for field in fields), shapes=shapes)
    return finished.reshape(state.acc.shape)
