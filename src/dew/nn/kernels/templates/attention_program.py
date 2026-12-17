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
    DKV_GRADS,
    DQ_GRADS,
    Hooks,
    Kept,
    KeySpans,
    Kind,
    Split,
    anchor_multipliers,
    block_map,
    by_power,
    gradient_operands,
    kept,
    kept_dtype,
    kinds_of,
    logit_scale,
    output_split,
    prologues_taken,
    restored_gradients,
)
from dew.nn.kernels.templates.attention_backward_algebra import derived_backward
from dew.nn.precision import power2


def score_options(query, spans: KeySpans, hooks: Hooks, scale: float | None, natural: bool) -> dict:
    """Static score operands as held by a launch and its tuning key."""
    return {"form": spans.form, "keys": spans.keys, "scale": logit_scale(query.shape[-1], scale),
            "natural": natural, "score_mod": hooks.score.fn, "score_kinds": kinds_of(hooks.score.sides),
            "score_dtypes": tuple(kept_dtype(p.value.dtype) for p in hooks.score.sides)}


def forward_options(query, spans: KeySpans, hooks: Hooks, scale: float | None, natural: bool,
                    out_dtype, width: int) -> dict:
    """The same score and output types for padded and unpadded calls."""
    return {**score_options(query, spans, hooks, scale, natural), "excluded": spans.excluded,
            "output_mod": hooks.output.fn, "output_kinds": kinds_of(hooks.output.sides),
            "output_dtypes": tuple(kept_dtype(p.value.dtype) for p in hooks.output.sides),
            "output_width": width, "out_dtype": None if out_dtype is None else jnp.dtype(out_dtype).name}


def select_forward(mask, natural, folded):
    """The output is [B,Q,H,D]. Every saved row is [B,H,Q,...]."""
    out = algebra.select_row(mask, natural[0], folded[0], (0, 2, 1))
    rows = jax.tree.map(lambda n, f: algebra.select_row(mask, n, f, (0, 1, 2)), natural[1:], folded[1:])
    return out, *rows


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


def backward_delta(dout, peak, total, maximum, indices, anchors, shift, others, own, rest, denominator,
                   offset, *, rows, drop=None, together=False):
    """D and anchor terms for a launch consuming either the saved output or its split sums."""
    if anchors is None:
        q, width = others.shape[1], others.shape[3]
        raw = gradient.output_delta(others, dout[:, :q, :, :width], shift, rows=rows)
        delta = jnp.pad(raw, ((0, 0), (0, 0), (0, dout.shape[1] - q)))
        anchor, chosen, state_total = jnp.zeros_like(delta), jnp.full(delta.shape, -1, jnp.int32), total
    else:
        _, state_total = gradient.off_anchor_start(peak, total, maximum, dout.shape[-1], shift)
        values = anchors.swapaxes(1, 2)
        if drop is not None:
            values = kept(values, anchor_multipliers(drop, indices)[..., None])
        anchor, delta, chosen = gradient.split_delta(
            others, own, rest, denominator, state_total, values, dout.swapaxes(1, 2).astype(jnp.float32),
            indices, shift, rows=rows, together=together, dropped=1.0 if drop is None else drop.bound,
            power=1.0 if drop is None else drop.reach)
    return anchor, delta if offset is None else delta - offset, chosen, state_total


def backward_program(query, key, value, dout, start, end, query_ids, key_ids, score_params, peak, total,
                     initial_term, maximum, key_index, anchor_value, shift, others, own, others_total,
                     forward_total, offset, *, block_q: int, block_k: int, score_mod, score_kinds: tuple,
                     scale: float, prescale: float, how: algebra.Recompute, accurate: bool, keep_sums: bool,
                     dq: Callable, dkv: Callable, reach: float = 1.0, bits: jax.Array | None = None):
    """One block map drives both walks. Compute dQ in its safe units and restore its
    contributions before the key walk reads the corrected row statistics; `bits` a call's packed keys
    (`KeySpans.bits`), the walks' spans' fifth.
    """
    spans = start, end, query_ids, key_ids, bits
    blocks = block_map(KeySpans(start, end, query_ids, key_ids, key.shape[1], bits=bits), block_q, block_k)
    options = {"blocks": blocks, "score_mod": score_mod, "score_kinds": score_kinds, "scale": scale,
               "prescale": prescale, "grad_scale": scale * prescale, "how": how, "block_q": block_q,
               "block_k": block_k, "accurate": accurate}
    queried, scaled_offset, restore, _ = unit_scaled_dq(
        dout, value, offset, scale=scale * prescale, accurate=accurate, keys_dtype=key.dtype,
        score_kinds=score_kinds, reach=reach, per_head=Kind.HEAD in score_kinds)
    sums = (others, own, others_total, forward_total) if keep_sums else None
    out = dq(query, key, value, queried, peak, total, initial_term, maximum, key_index, anchor_value,
             shift, sums, spans=spans, score_params=score_params, offset=scaled_offset, **options)
    if restore is not None:
        grad, delta, anchor, m, t, mass, lost, chosen, *grads = out
        grad, delta, anchor, lost, grads = restore(grad, delta, anchor, lost, grads)
        out = (grad, delta, anchor, m, t, mass, lost, chosen, *grads)
    delta, anchor, m, t = out[1:5]
    return (*out, *dkv(query, key, value, dout, m, t, anchor, delta, out[7], spans=spans,
                       score_params=score_params, **options))


def bind_backward(forward: Callable, query, key, value, spans, hooks, dout, residuals, *,
                  block: int, scale: float | None, rounded: bool, offset, accurate: bool):
    """Prepare one call for both admission and execution, including the cotangent offset."""
    query, key, hooks = prologues_taken(query, key, hooks or Hooks())
    if residuals is None:
        plain = Hooks(score=hooks.score, initial=hooks.initial, drop=hooks.drop)
        residuals = forward(query, key, value, spans, plain)[1:]
    arrays, params, held = gradient_operands(query, key, value, spans, hooks, dout, residuals,
                                             block=block, scale=scale, offset=offset)

    def finish(outputs):
        return restored_gradients(outputs, query, key, value, held, rounded=rounded, accurate=accurate)[0]

    return arrays, params, finish


def plain_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
               start: algebra.Partial, *, most: int | None = None) -> algebra.Partial:
    """Walk key tiles `lo..hi` with `algebra.plain_step`."""
    return algebra.tiles_walked(lo, hi, lambda index, state: algebra.plain_step(spec, state, keys_at(index)),
                                start, most)


def walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
         rows: Callable[[jax.Array], jax.Array], resumed: tuple[jax.Array, jax.Array, jax.Array] | None,
         block_q: int, width: int, *, training: bool, dropping: bool = False, most: int | None = None):
    """Walk key tiles, finding the anchor before the sum when weights round at each row's maximum."""
    start = algebra.started(spec, resumed, block_q, width)
    if not training:
        return plain_walk(spec, lo, hi, keys_at, start, most=most)
    if spec.rounds is None:
        zero = jnp.zeros_like(start.total)
        initial = (start, algebra.no_argmax(block_q, dropping), zero, zero)

        def step(index, carry):
            return algebra.training_step(spec, carry, keys_at(index), rows)[0]
    else:
        def peaked(index, arg):
            keys = keys_at(index)
            return algebra.argmax(arg, keys.logits, keys.coords.k_pos)

        arg = algebra.tiles_walked(lo, hi, peaked, algebra.no_argmax(block_q), most)
        initial = algebra.anchored(spec, start, arg)

        def step(index, carry):
            return algebra.anchored_step(spec, carry, keys_at(index))

    return algebra.tiles_walked(lo, hi, step, initial, most)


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
        tiles, slopes, seen = query_tiles(
            logits, slopes, seen, call_q, do, (m, total, anchor, delta),
            k_pos == chosen[:, None], None if keep is None else keep(k_pos))
        return {**tiles, "k": k_tile, "values": v_tile}, slopes, seen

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
    """dQ and its row statistics in launch order."""
    dq: jax.Array
    delta: jax.Array
    anchor: jax.Array
    peak: jax.Array
    total: jax.Array
    mass: jax.Array
    lost: jax.Array
    chosen: jax.Array
    grads: tuple[jax.Array, ...]

    def written(self, kinds: tuple[Kind, ...]):
        return tuple(jnp.sum(grad)[None] if kind is Kind.HEAD else grad
                     for grad, kind in zip(self.grads, kinds, strict=True) if kind in DQ_GRADS)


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


def scored_keys(q, key, value, q_pos, k_pos, seen, params, *, dot, scale, score_mod, slopes):
    logits, slope = gradient.tile_logits(score_mod, dot(q, key.T), seen, q_pos, k_pos, params,
                                         scale=scale, slopes=slopes)
    return k_pos, seen, key, value, logits, slope


def scored_query(q, do, key, q_pos, k_pos, seen, params, stats, indices, *, dot, prescale, scale,
                 score_mod, draw=None):
    """The forward applied its power before the score product. dK reads the unscaled query."""
    logits, slopes = gradient.tile_logits(score_mod, dot(by_power(q, prescale), key.T), seen,
                                          q_pos, k_pos, params, scale=scale, slopes=True)
    return query_tiles(logits, slopes, seen, q, do, stats, k_pos == indices[:, None],
                       None if draw is None else draw(q_pos, k_pos))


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


def dkv_sums(formed: Callable, k_tile: jax.Array, v_tile: jax.Array, lo, hi, pulled: Callable, initial, *,
             hooked: bool, dropped: bool, grad_scale: float, how: algebra.Recompute, accurate: bool,
             score_kinds: tuple[Kind, ...], dot: Callable[[jax.Array, jax.Array], jax.Array],
             most: int | None = None, fused: bool = False):
    """Walk query tiles and accumulate dK/dV. A fused walk also adds dQ at each query tile."""
    forms = derived_backward(grad_scale, "rows", hooked, dropped, how, accurate, anchored=True,
                             normalized_values=v_tile.dtype == jnp.bfloat16)

    # dK/dV accumulates only per-key parameters. A matrix or band is written
    # once per query tile, to either a carried array or a backend's output ref.
    graded = {i: kind for i, kind in enumerate(score_kinds) if kind in DKV_GRADS}
    if not fused:
        initial = {i: jnp.zeros(k_tile.shape[0], jnp.float32) if kind is Kind.KEY else initial
                   for i, kind in graded.items()}

    def tiles_of(index):
        tiles, slopes, seen = formed(index)
        return {**tiles, "k": k_tile, "values": v_tile}, slopes, seen

    def step(index, carry):
        sums, held = carry
        tiles, slopes, seen = tiles_of(index)
        if fused:
            sums, (dq,) = forms.step(sums, tiles, product=dot, outputs=(0,))
            return sums, pulled(index, held, dq)
        if slopes is None:
            return forms.step(sums, tiles, product=dot), held
        sums, (cotangents,) = forms.step(sums, tiles, product=dot, outputs=(4,))
        pieces = gradient.pulled(cotangents, slopes, seen, score_kinds)[1]
        return sums, {i: held[i] + pieces[i] if kind is Kind.KEY else pulled(index, i, held[i], pieces[i])
                      for i, kind in graded.items()}

    shapes = {name: (value.shape, value.dtype) for name, value in tiles_of(lo)[0].items()}
    sums, carried = algebra.tiles_walked(lo, hi, step, (forms.init(shapes), initial), most)
    dk, dv = forms.finish(sums, shapes=shapes)[1:3]
    return dk, dv, carried if fused else tuple(carried[i] for i in graded)
