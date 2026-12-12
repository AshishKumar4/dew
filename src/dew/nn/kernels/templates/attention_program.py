"""Shared forward and backward attention programs composed once over `attention_algebra` and
`attention_gradient` for backend schedules (`attention_triton`, `attention_portable`, `attention_mosaic`,
`decode_launch`)."""

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.algebra.forms import Accumulated
from dew.nn.kernels.templates import attention_algebra as algebra, attention_gradient as gradient
from dew.nn.kernels.templates.attention import (
    DQ_GRADS,
    Gradients,
    Hooks,
    Kept,
    KeySpans,
    Kind,
    PaddedCall,
    Split,
    by_power,
    gradients,
    output_split,
    prologues_taken,
    walked_initial,
)
from dew.nn.kernels.templates.attention_backward_algebra import derived_backward
from dew.nn.precision import power2


def padded_initial(call: PaddedCall, initial) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Padded `(m0, total0, acc0)` for `initial` at `call`'s padded shapes, or None."""
    if (state := walked_initial(initial)) is None:
        return None
    widened = ((0, 0),) * 3 + ((0, call.value.shape[-1] - state.acc.shape[-1]),)
    return call.rows(state.m, algebra.LEAST), call.rows(state.total), jnp.pad(call.rows(state.acc), widened)


def unpad_forward(out, kept: Kept, queries: int, value_width: int):
    """Slice padded forward outputs and residuals back to `(queries, value_width)`."""
    if kept is Kept.NONE:
        return out[:, :queries, :, :value_width]
    if kept is Kept.OUTPUT:
        raw, peak, total = out
        raw, peak, total = raw[:, :queries, :, :value_width], peak[:, :, :queries], total[:, :, :queries]
        return raw, peak, total, jnp.full(peak.shape, -1, jnp.int32), output_split(raw)
    raw, peak, total, anchors, others, own, others_total, shift = out
    return (raw[:, :queries, :, :value_width], peak[:, :, :queries], total[:, :, :queries],
            anchors[:, :, :queries],
            Split(others[:, :, :queries, :value_width], own[:, :, :queries], others_total[:, :, :queries],
                  shift[:, :, :queries]))


def recompute_for(scale: float, score_mod, *, natural: bool, initial: bool, prescale: float
                  ) -> algebra.Recompute:
    """Backward weight recomputation form for a forward `(scale, score_mod, natural, initial, prescale)`."""
    return algebra.recompute(algebra.Forward("full", 0, ids=False, scale=scale, score_mod=score_mod,
                                             natural=natural, initial=initial, prescale=prescale))


def unit_scaled_dq(dout: jax.Array, value: jax.Array, offset: jax.Array | None, *, scale: float,
                   accurate: bool, keys_dtype, score_kinds: tuple[Kind, ...], reach: float = 1.0,
                   per_head: bool = False, dq_heads_first: bool = False):
    """Prepare `(queried_dout, scaled_offset, restore, restore_row)` for accurate unit-scaled dQ passes."""
    unit = gradient.unit_exponents(dout, value, scale, accurate=accurate, keys=keys_dtype, reach=reach,
                                   per_head=per_head)
    if unit is None:
        return dout, offset, None, None
    rows = jnp.swapaxes(unit, 1, 2)
    queried = gradient.unit_scaled(dout, unit)
    scaled_offset = None if offset is None else gradient.unit_scaled(offset, rows)
    back = functools.partial(gradient.unit_scaled, sign=1)
    dq_kinds = [kind for kind in score_kinds if kind in DQ_GRADS]
    dq_unit = rows if dq_heads_first else unit

    def restore_row(x: jax.Array) -> jax.Array:
        return back(x, rows)

    def restore(dq: jax.Array, delta: jax.Array, anchor: jax.Array, lost: jax.Array, grads):
        restored_grads = ([back(grad, rows) for grad in grads] if not per_head
                          else gradient.unit_restored_grads(grads, dq_kinds, rows))
        return back(dq, dq_unit), back(delta, rows), back(anchor, rows), back(lost, rows), restored_grads

    return queried, scaled_offset, restore, restore_row


def two_pass_backward(dq_fn: Callable, dkv_fn: Callable, dout: jax.Array, value: jax.Array,
                      offset: jax.Array | None, *, scale: float, accurate: bool, keys_dtype,
                      score_kinds: tuple[Kind, ...], reach: float = 1.0, per_head: bool = False) -> tuple:
    """Run unit-scaled dQ pass, restore unit scaling if active, then run dK/dV pass on refined softmax."""
    queried, scaled_offset, restore, _ = unit_scaled_dq(
        dout, value, offset, scale=scale, accurate=accurate, keys_dtype=keys_dtype,
        score_kinds=score_kinds, reach=reach, per_head=per_head)
    dq_out = dq_fn(queried, scaled_offset)
    if restore is not None:
        dq, delta, anchor, peak_out, total_out, mass, lost, chosen, *grads = dq_out
        dq, delta, anchor, lost, grads = restore(dq, delta, anchor, lost, grads)
        dq_out = (dq, delta, anchor, peak_out, total_out, mass, lost, chosen, *grads)
    delta, anchor, peak, total = dq_out[1:5]
    dkv_out = dkv_fn(peak, total, anchor, delta, dq_out[7])
    return (*dq_out, *dkv_out)


def backward_call(forward_fn: Callable, launch_fn: Callable, query: jax.Array, key: jax.Array,
                  value: jax.Array, spans: KeySpans, hooks: Hooks | None, dout: jax.Array,
                  residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | None, *, block: int,
                  scale: float | None, rounded: bool, offset: jax.Array | None,
                  keep_drop: bool = False) -> Gradients:
    """Apply prologues, recompute split residuals when omitted, and dispatch through `attention.gradients`."""
    query, key, hooks = prologues_taken(query, key, hooks)
    if residuals is None:
        plain = (Hooks() if hooks is None else
                 Hooks(score=hooks.score, initial=hooks.initial, drop=hooks.drop if keep_drop else None))
        _, maxima, totals, anchors, sums = forward_fn(query, key, value, spans, plain)
        residuals = maxima, totals, anchors, sums
    return gradients(launch_fn, query, key, value, spans, hooks, dout, residuals, block=block, scale=scale,
                     rounded=rounded, offset=offset)


def plain_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
               start: algebra.Partial, *, most: int | None = None) -> algebra.Partial:
    """Walk key tiles `lo..hi` with `algebra.plain_step` and settle compensated sums."""
    return algebra.settled(algebra.tiles_walked(
        lo, hi, lambda index, state: algebra.plain_step(spec, state, keys_at(index)),
        algebra.compensated(spec, start), most))


def training_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
                  rows: Callable[[jax.Array], jax.Array], start: algebra.Partial, dropping: bool = False, *,
                  most: int | None = None) -> algebra.Carry:
    """Walk key tiles `lo..hi` carrying anchor keys and split sums via `algebra.training_step`."""
    nothing = jnp.zeros(start.total.shape, jnp.float32)
    state, arg, own, others_total = algebra.tiles_walked(
        lo, hi, lambda index, carry: algebra.training_step(spec, carry, keys_at(index), rows)[0],
        (algebra.compensated(spec, start), algebra.no_argmax(start.total.shape[0], dropping), nothing,
         nothing), most)
    return algebra.settled(state), arg, own, others_total


def anchored_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
                  start: algebra.Partial, *, most: int | None = None) -> algebra.Carry:
    """Two-pass quantized walk: argmax pass over logits followed by `algebra.anchored_step`."""

    def peaked(index, arg):
        keys = keys_at(index)
        return algebra.argmax(arg, keys.logits, keys.coords.k_pos)

    arg = algebra.tiles_walked(lo, hi, peaked, algebra.no_argmax(start.total.shape[0]), most)
    state, arg, own, others_total = algebra.tiles_walked(
        lo, hi, lambda index, carry: algebra.anchored_step(spec, carry, keys_at(index)),
        algebra.anchored(spec, start, arg), most)
    return algebra.settled(state), arg, own, others_total


def walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
         rows: Callable[[jax.Array], jax.Array], resumed: tuple[jax.Array, jax.Array, jax.Array] | None,
         block_q: int, width: int, *, training: bool, dropping: bool = False, most: int | None = None):
    """Dispatch forward key-tile walk (`anchored_walk`, `training_walk`, or `plain_walk`)."""
    start = algebra.started(spec, resumed, block_q, width)
    if training and spec.rounds is not None:
        return anchored_walk(spec, lo, hi, keys_at, start, most=most)
    if training:
        return training_walk(spec, lo, hi, keys_at, rows, start, dropping=dropping, most=most)
    return plain_walk(spec, lo, hi, keys_at, start, most=most)


def finished(spec: algebra.Forward, walked, rows: Callable[[jax.Array], jax.Array],
             resumed: tuple[jax.Array, jax.Array, jax.Array] | None, *, training: bool, output_mod=None,
             output_params: tuple = ()) -> tuple:
    """Finalize walked output, row maxima/denominators, and optional training split residuals."""
    state = algebra.joined(walked, rows, spec.units) if training else walked
    out, m, denominator = algebra.finish(spec, algebra.nan_massless(spec, state), initial=resumed is not None,
                                         output_mod=output_mod, output_params=output_params)
    if not training:
        return out, m, denominator
    split, arg, own, others_total = walked
    return (out, m, denominator, arg.key, *algebra.split_residuals(split, own, others_total))


def off_anchor_pass(lo, hi, formed: Callable[[jax.Array], tuple[jax.Array, jax.Array, jax.Array]],
                    before: gradient.OffAnchor, maximum: jax.Array, chosen: jax.Array, shift: jax.Array,
                    how: algebra.Recompute, dot: Callable[[jax.Array, jax.Array], jax.Array], *,
                    most: int | None = None) -> gradient.OffAnchor:
    """First pass over key tiles `lo..hi` accumulating off-anchor value sums when split sums are absent."""
    def step(index, state):
        k_pos, logits, values = formed(index)
        at_anchor = k_pos == chosen[:, None]
        exponentials, rest, own, small = gradient.off_anchor_weights(logits, maximum, at_anchor, values.dtype,
                                                                    shift, how)
        return gradient.off_anchor(state, exponentials, rest, own, dot(rest, values), shift, small,
                                   dot(small, values))

    return algebra.tiles_walked(lo, hi, step, before, most)


def accurate_sums(dot: Callable) -> Callable:
    """Step callback issuing accurate three-part cotangent products for `Accumulated` dQ terms."""
    def stepped(states, parts, _advanced):
        return tuple(None if not isinstance(part, Accumulated) else
                     (state if part.factor is None else algebra.expand(part.factor, state) * state)
                     + algebra.cotangent_product(part.weights, part.values, dot, accurate=True)
                     for state, part in zip(states, parts, strict=True))

    return stepped


def dq_sums(formed: Callable, q: jax.Array, do: jax.Array, m: jax.Array, anchor: jax.Array, delta: jax.Array,
            total: jax.Array, lo, hi, chosen: jax.Array, keep: Callable | None, *, hooked: bool,
            score_kinds: tuple[Kind, ...], summed: tuple[bool, ...], prescale: float, grad_scale: float,
            how: algebra.Recompute, accurate: bool, dot: Callable[[jax.Array, jax.Array], jax.Array],
            most: int | None = None) -> gradient.DqSums:
    """Walk key tiles `lo..hi` via `derived_backward` accumulating dQ, row stats, and hook gradients."""
    # dV's operands bf16's order where dO is bf16 (`derived_backward`'s `normalized_values`).
    forms = derived_backward(grad_scale, "keys", hooked, keep is not None, how, accurate, anchored=True,
                             normalized_values=do.dtype == jnp.bfloat16)
    call_q = by_power(q, 1.0 / prescale)

    def tiles_at(index):
        k_pos, seen, k_tile, v_tile, logits, slopes = formed(index)
        tiles = {"logits": logits, "q": call_q, "k": k_tile, "values": v_tile, "dout": do, "peak": m,
                 "total": total, "anchor": anchor, "delta": delta, "seen": seen}
        if slopes is not None:
            tiles["slope"] = slopes[0]
        if keep is not None:
            tiles["keep"] = keep(k_pos)
        # Each row's anchor key's own term exactly 0 in either form (`derived_backward`'s `anchored`).
        tiles["at_anchor"] = k_pos == chosen[:, None]
        return tiles, slopes, seen

    def step(index, carry):
        state, sums = carry
        tiles, slopes, seen = tiles_at(index)
        state, (weights, cotangents) = forms.step(state, tiles, product=dot, outputs=(3, 4),
                                                  stepped=accurate_sums(dot) if accurate else None)
        if not accurate:
            sums = gradient.dq_rows(sums, weights, cotangents, slopes, seen, kinds=score_kinds, summed=summed)
            return state, sums
        k_tile = tiles["k"]
        sums, _, issued = gradient.dq_issued(sums, weights, cotangents, slopes, seen, k_tile.dtype, total,
                                             scale=grad_scale, kinds=score_kinds, summed=summed,
                                             accurate=True)
        assert issued is not None  # the accurate form's keyed sums
        factor, keyed = issued
        held = sums.keyed if factor is None else algebra.expand(factor, sums.keyed) * sums.keyed
        return state, sums._replace(keyed=held + algebra.summed_products(keyed, k_tile, dot))

    shapes = {name: (value.shape, value.dtype) for name, value in tiles_at(lo)[0].items()}
    empty = gradient.no_dq_sums(q.shape[0], q.shape[1], len(score_kinds))
    state, sums = algebra.tiles_walked(lo, hi, step, (forms.init(shapes), empty), most)
    return sums._replace(dq=forms.finish(state, shapes=shapes)[0])


class DqRows(NamedTuple):
    """Per-query operands for `dq_program`."""

    q: jax.Array
    do: jax.Array
    peak0: jax.Array
    total0: jax.Array
    mean0: jax.Array
    maximum: jax.Array
    chosen: jax.Array
    shift: jax.Array
    anchor_rows: jax.Array
    sums: tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None
    offset: jax.Array | None = None


class DqFound(NamedTuple):
    """Results of `dq_program`."""

    dq: jax.Array
    delta: jax.Array
    anchor: jax.Array
    peak: jax.Array
    total: jax.Array
    mass: jax.Array
    lost: jax.Array
    chosen: jax.Array
    grads: tuple[jax.Array, ...]


def dq_program(rows: DqRows, lo, hi, formed: Callable, *, score_mod, score_kinds: tuple[Kind, ...],
               prescale: float, grad_scale: float, how: algebra.Recompute, accurate: bool,
               dot: Callable, row_products: Callable, keys: int, value_width: int, split: bool = True,
               draw: Callable | None = None, most: int | None = None) -> DqFound:
    """Compute D (split, off-anchor, or dropout centre), walk `dq_sums`, and refine via `dq_finish`."""
    before, state_total = gradient.off_anchor_start(rows.peak0, rows.total0, rows.maximum, value_width,
                                                    rows.shift)
    maximum, chosen = rows.maximum, rows.chosen

    def logits_of(index):
        k_pos, _, _, values, logits, _ = formed(index)
        return k_pos, logits, values

    if draw is not None:
        assert rows.sums is not None, "a dropping call takes its forward's split sums"
        # Dropout's D: each dropped product centred about its query's heaviest key before any reduction,
        # which split_delta's D from the forward's split sums cannot replace: those sums round before the
        # subtraction, leaving identical keys' dQ nonzero and degrading a tiny kept anchor's product.
        def terms(index):
            k_pos, seen, _, values, logits, _ = formed(index)
            products = gradient.dropped_products(dot(rows.do, values.T), draw(k_pos))
            return gradient.below(logits, maximum, how), products, seen, k_pos

        centre = gradient.dropped_products(row_products(rows.anchor_rows, rows.do)[:, None],
                                           draw(chosen[:, None]))[:, 0]
        prior = rows.sums[3]
        anchor, delta, chosen = gradient.dropout_centre(lo, hi, terms, keys, centre, chosen, state_total,
                                                       rows.mean0, most=most)
    elif rows.sums is None:
        walked = off_anchor_pass(lo, hi, logits_of, before, maximum, chosen, rows.shift, how, dot, most=most)
        prior = power2(walked.total, rows.shift)
        anchor, delta, chosen = gradient.off_anchor_delta(walked, rows.anchor_rows, rows.do, state_total,
                                                         rows.mean0, chosen, rows.shift, rows=row_products)
    else:
        # The forward took the first pass (`algebra.training_step`).
        others, own, others_total, prior = rows.sums
        anchor, delta, chosen = gradient.split_delta(others, own, others_total, prior, state_total,
                                                     rows.anchor_rows, rows.do, rows.chosen, rows.shift,
                                                     rows=row_products)
        if not split:
            # D without the forward's split sums but for the rows whose sums are normalized (shift -1), which
            # the first pass cannot recompute without the forward's denominator.
            walked = off_anchor_pass(lo, hi, logits_of, before, maximum, chosen, rows.shift, how, dot,
                                     most=most)
            first = gradient.off_anchor_delta(walked, rows.anchor_rows, rows.do, state_total, rows.mean0,
                                             rows.chosen, rows.shift, rows=row_products)
            kept = rows.shift < 0
            prior = jnp.where(kept, prior, power2(walked.total, rows.shift))
            anchor, delta, chosen = (jnp.where(kept, ours, theirs)
                                     for ours, theirs in zip((anchor, delta, chosen), first, strict=True))
    if rows.offset is not None:
        delta = delta - rows.offset
    summed = tuple(kind in DQ_GRADS for kind in score_kinds)

    def weighed(index):
        return formed(index, slopes=True)

    found = dq_sums(weighed, rows.q, rows.do, maximum, anchor, delta, prior, lo, hi, chosen,
                    None if draw is None else draw, hooked=score_mod is not None, score_kinds=score_kinds,
                    summed=summed, prescale=prescale, grad_scale=grad_scale, how=how, accurate=accurate,
                    dot=dot, most=most)
    dq, delta, lost, total, mass, grads = gradient.dq_finish(found, prior, state_total, rows.peak0,
                                                            (rows.total0, rows.mean0), maximum, anchor,
                                                            delta, accurate=accurate, offset=rows.offset)
    return DqFound(dq, delta, anchor, maximum, total, mass, lost, chosen, grads)


def _rows_walk(formed: Callable, k_tile: jax.Array, v_tile: jax.Array, lo, hi, extra, step_with: Callable, *,
               hooked: bool, dropped: bool, grad_scale: float, how: algebra.Recompute, accurate: bool,
               most: int | None):
    """Shared `rows`-walked `derived_backward` loop for `fused_sums` and `dkv_sums`."""
    forms = derived_backward(grad_scale, "rows", hooked, dropped, how, accurate, anchored=True,
                             normalized_values=v_tile.dtype == jnp.bfloat16)

    def tiles_of(index):
        tiles, slopes, seen = formed(index)
        return {**tiles, "k": k_tile, "values": v_tile}, slopes, seen

    shapes = {name: (value.shape, value.dtype) for name, value in tiles_of(lo)[0].items()}
    sums, carried = algebra.tiles_walked(
        lo, hi, lambda index, carry: step_with(forms, index, *tiles_of(index), *carry),
        (forms.init(shapes), extra), most)
    dk, dv = forms.finish(sums, shapes=shapes)[1:3]
    return dk, dv, carried


def fused_sums(formed: Callable, k_tile: jax.Array, v_tile: jax.Array, lo, hi, dq: jax.Array,
               add_dq: Callable, *, hooked: bool, grad_scale: float, how: algebra.Recompute,
               dot: Callable[[jax.Array, jax.Array], jax.Array], most: int | None = None):
    """Single-pass fused backward sums over query tiles `lo..hi`, accumulating dQ via `add_dq`."""
    def step(forms, index, tiles, _slopes, _seen, sums, dq_acc):
        sums, (tile,) = forms.step(sums, tiles, product=dot, outputs=(0,))
        return sums, add_dq(index, dq_acc, tile)

    return _rows_walk(formed, k_tile, v_tile, lo, hi, dq, step, hooked=hooked, dropped=False,
                      grad_scale=grad_scale, how=how, accurate=False, most=most)


def query_tiles(logits: jax.Array, slopes, seen: jax.Array, q: jax.Array, do: jax.Array, rows: tuple,
                at_anchor: jax.Array, keep: jax.Array | None = None) -> tuple[dict, tuple | None, jax.Array]:
    """Pack a query tile's operands for `derived_backward` rows walks."""
    peak, total, anchor, delta = rows
    tiles = {"logits": logits, "q": q, "dout": do, "peak": peak, "total": total, "anchor": anchor,
             "delta": delta, "seen": seen, "at_anchor": at_anchor}
    if slopes is not None:
        tiles["slope"] = slopes[0]
    if keep is not None:
        tiles["keep"] = keep
    return tiles, slopes, seen


def dkv_sums(formed: Callable, k_tile: jax.Array, v_tile: jax.Array, lo, hi, pulled: Callable, hooks, *,
             hooked: bool, dropped: bool, grad_scale: float, how: algebra.Recompute, accurate: bool,
             score_kinds: tuple[Kind, ...], dot: Callable[[jax.Array, jax.Array], jax.Array],
             most: int | None = None):
    """Walk query tiles `lo..hi` via `derived_backward` accumulating dK, dV, and pulled hook gradients."""
    def step(forms, index, tiles, slopes, seen, sums, held):
        if slopes is None:
            return forms.step(sums, tiles, product=dot), held
        sums, (cotangents,) = forms.step(sums, tiles, product=dot, outputs=(4,))
        return sums, pulled(index, held, gradient.pulled(cotangents, slopes, seen, score_kinds)[1])

    return _rows_walk(formed, k_tile, v_tile, lo, hi, hooks, step, hooked=hooked, dropped=dropped,
                      grad_scale=grad_scale, how=how, accurate=accurate, most=most)
