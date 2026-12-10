"""A program of the template's forward and its backward (its first pass, and its dQ and dK/dV walks by the
derived forms, `derived_backward`), as every mainloop that walks a block's tiles in a loop composes them (the
Pallas-Triton one, `attention_triton`, and the plain-JAX one,
`attention_portable`): each mainloop gives its own reads of a key tile (`keys_at`, `formed`) and of a key's
value row (`rows`), and these compose the algebra's steps over them (`attention_algebra`,
`attention_gradient`), once.
"""

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.algebra.forms import Accumulated
from dew.nn.kernels.templates import attention_algebra as algebra, attention_gradient as gradient
from dew.nn.kernels.templates.attention import DQ_GRADS, Kind, by_power
from dew.nn.kernels.templates.attention_backward_algebra import derived_backward
from dew.nn.precision import power2


def plain_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
               start: algebra.Partial, *, most: int | None = None) -> algebra.Partial:
    """A program's walk of its key tiles `lo` to `hi` (`keys_at(index)`, of at most `most`,
    `algebra.tiles_walked`) from `start`, its sums compensated where its form takes them so
    (`algebra.compensated`, `algebra.settled`)."""
    return algebra.settled(algebra.tiles_walked(
        lo, hi, lambda index, state: algebra.plain_step(spec, state, keys_at(index)),
        algebra.compensated(spec, start), most))


def training_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
                  rows: Callable[[jax.Array], jax.Array], start: algebra.Partial, dropping: bool = False, *,
                  most: int | None = None) -> algebra.Carry:
    """A training forward's walk (`plain_walk`), its carry also holding the anchor key and the split
    sums, from none (`algebra.training_step`)."""
    nothing = jnp.zeros(start.total.shape, jnp.float32)
    state, arg, own, others_total = algebra.tiles_walked(
        lo, hi, lambda index, carry: algebra.training_step(spec, carry, keys_at(index), rows)[0],
        (algebra.compensated(spec, start), algebra.no_argmax(start.total.shape[0], dropping), nothing,
         nothing), most)
    return algebra.settled(state), arg, own, others_total


def anchored_walk(spec: algebra.Forward, lo, hi, keys_at: Callable[[jax.Array], algebra.Keys],
                  start: algebra.Partial, *, most: int | None = None) -> algebra.Carry:
    """A training forward's walk (`training_walk`'s carry) at each row's maximum and anchor found before it:
    a walk of `algebra.argmax` over the logits alone, then `algebra.anchored_step`s from `algebra.anchored`'s
    carry, as the Mosaic training launch walks a peak walk's anchors; a quantized call's (`Forward.rounds`),
    whose weights round at that maximum."""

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
    """A program's walk of its key tiles `lo` to `hi` (`keys_at(index)`, in `spec`'s form) from the initial
    state `resumed` `(m0, total0, acc0)` or none (`algebra.started`, at its rows' scale where the walk is
    scaled): the plain walk (`plain_walk`), or with `training` the training walk carrying the anchor
    key and split sums (`training_walk`, `rows(keys)` each key's value row), at each row's maximum
    found first where its weights round there (`anchored_walk`, `Forward.rounds`); its tiles at most
    `most` (`algebra.tiles_walked`)."""
    start = algebra.started(spec, resumed, block_q, width)
    if training and spec.rounds is not None:
        return anchored_walk(spec, lo, hi, keys_at, start, most=most)
    if training:
        return training_walk(spec, lo, hi, keys_at, rows, start, dropping=dropping, most=most)
    return plain_walk(spec, lo, hi, keys_at, start, most=most)


def finished(spec: algebra.Forward, walked, rows: Callable[[jax.Array], jax.Array],
             resumed: tuple[jax.Array, jax.Array, jax.Array] | None, *, training: bool, output_mod=None,
             output_params: tuple = ()) -> tuple:
    """A program's outputs from its walk (`walk`): the normalized output, its rows' maximum and denominator
    (`algebra.finish`; a row of no mass NaN where its spans do not exclude it, `algebra.nan_massless`, a
    padding row's sliced off with the call's), and with `training` its anchor keys and split sums and their
    rows' shift (`algebra.split_residuals`)."""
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
    """A dQ program's first pass over its key tiles `lo` to `hi` without the forward's split sums
    (`gradient.off_anchor`): each tile's weights against the forward's `maximum`, the anchor keys `chosen`'s
    own apart, its products with the tile's values summed from `before` (`gradient.off_anchor_start`);
    `formed(index)` a tile's key positions `[1, bk]`, logits as the forward formed them and values; its tiles
    at most `most` (`algebra.tiles_walked`)."""
    def step(index, state):
        k_pos, logits, values = formed(index)
        at_anchor = k_pos == chosen[:, None]
        exponentials, rest, own, small = gradient.off_anchor_weights(logits, maximum, at_anchor, values.dtype,
                                                                    shift, how)
        return gradient.off_anchor(state, exponentials, rest, own, dot(rest, values), shift, small,
                                   dot(small, values))

    return algebra.tiles_walked(lo, hi, step, before, most)


def accurate_sums(dot: Callable) -> Callable:
    """The accurate form's walked sums of products (`Derived.step`'s `stepped`): each the score cotangents'
    product with the keys (dQ's, `Accumulated`) by their parts (`algebra.cotangent_product`, the accurate
    form's three), added into the sum the step carries; every other sum the derived forms' own."""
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
    """A dQ program's sums by the backward's derived forms (`derived_backward`, in the forward's units `how`
    and the form `accurate` names): dQ the walk's over its key tiles `lo` to `hi` (`formed(index)` a tile's
    key positions `[1, bk]`, mask, keys, values, logits as the forward formed them and their hook's slopes),
    at the pass's D (`anchor`, `delta`, its anchor keys `chosen`) and denominator `total`, dQ at the call's
    whole scale, its query the call's own (`q` the logits' operand, taken by the power of two `prescale`,
    `attention.prescale`: exactly undone), under dropout's multipliers `keep(k_pos)` where it drops; the row
    sums D's refinement and the hook's parameters read (`gradient.dq_rows`) from each tile's weights and
    cotangents. The accurate form's dQ products issued through `dot` (`accurate_sums`), its keyed sums its own
    (`gradient.dq_issued`). Its tiles at most `most` (`algebra.tiles_walked`)."""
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
    """A dQ program's per-query operands as its mainloop reads them for a block of queries: its query (`q`,
    the logits' operand, taken by `prescale`) and cotangent `do`, the initial state's maximum `peak0`,
    denominator `total0` and values' mean term `mean0`, the forward's maxima and anchor keys `chosen`, its
    rows' shifts, each anchor key's value row `anchor_rows` and the forward's split sums `(others, own,
    others_total, prior)` (None where the launch takes none, `TritonBackward.split`)."""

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
    """What a call's cotangent on its denominator takes off each query's D (`dq_finish`'s `offset`)."""


class DqFound(NamedTuple):
    """A dQ program's results (`dq_program`): dQ, the refined `D - c`, `c` (`anchor`), the softmax's maximum
    and denominator, the keys' share of the weights, what the refinement's rounding lost, each query's
    anchor key and the dQ program's hook gradients."""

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
    """A query block's dQ program, as every mainloop that walks its key tiles in a loop runs it (the
    Pallas-Triton one's kernel, the plain-JAX one's program): each query's denominator and `D - c` from the
    forward's split sums (`gradient.split_delta`), or without them from a first pass at the forward's
    maximum and its rows' shift (`gradient.off_anchor_delta`; with them but unsplit, for the rows whose
    split sums are not normalized, shift >= 0, `algebra.normalized_rows`), or under dropout's draw from its
    own centred first pass (`gradient.dropout_centre`); then dQ and its hook gradients by the derived forms
    (`dq_sums`), `D` refined once from its own sums (`gradient.dq_finish`). `formed(index, slopes=)` is a key
    tile's positions `[1, bk]`, mask, keys, values, logits as the forward formed them (at a scale of 1 for
    raw products, `how`), and their hook's slopes where asked; `row_products` D's and the anchor's products
    with dO, summed as `dot` sums dP. A dropping call reads its forward's denominator from its split sums."""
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


def fused_sums(formed: Callable, k_tile: jax.Array, v_tile: jax.Array, lo, hi, dq: jax.Array,
               add_dq: Callable, *, hooked: bool, grad_scale: float, how: algebra.Recompute,
               dot: Callable[[jax.Array, jax.Array], jax.Array], most: int | None = None):
    """A one-pass backward program's sums (the fast form's one launch, FlashAttention's): `dkv_sums`' walk of
    one key block over its query tiles `lo` to `hi`, each tile's own dQ (the derived forms' first output,
    walked keys first) added into the carried `dq` by `add_dq(index, dq, tile)` as it is formed, so dQ,
    dK and dV come from one recomputation of each tile's weights and cotangents, its tiles at most `most`
    (`algebra.tiles_walked`). dK, dV `[bk, ...]` and `dq`."""
    forms = derived_backward(grad_scale, "rows", hooked, dropped=False, how=how, accurate=False,
                             anchored=True, normalized_values=v_tile.dtype == jnp.bfloat16)

    def tiles_of(index):
        tiles, _, _ = formed(index)
        return {**tiles, "k": k_tile, "values": v_tile}

    def step(index, carry):
        sums, dq = carry
        sums, (tile,) = forms.step(sums, tiles_of(index), product=dot, outputs=(0,))
        return sums, add_dq(index, dq, tile)

    shapes = {name: (value.shape, value.dtype) for name, value in tiles_of(lo).items()}
    sums, dq = algebra.tiles_walked(lo, hi, step, (forms.init(shapes), dq), most)
    dk, dv = forms.finish(sums, shapes=shapes)[1:3]
    return dk, dv, dq


def query_tiles(logits: jax.Array, slopes, seen: jax.Array, q: jax.Array, do: jax.Array, rows: tuple,
                at_anchor: jax.Array, keep: jax.Array | None = None) -> tuple[dict, tuple | None, jax.Array]:
    """A query tile's operands as a dK/dV walk's derived forms read them (`dkv_sums`'s `formed`), from its
    logits as the forward formed them and their hook's `slopes`, its mask, queries, cotangents, its rows'
    `(peak, total, anchor, delta)`, its anchor test and dropout's multipliers where it drops."""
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
    """A dK/dV program's sums by the backward's derived forms (`derived_backward`, walked over the query tiles
    `lo` to `hi`, in the forward's units `how`), its keys `k_tile` and values `v_tile` its own:
    `formed(index)`
    a query tile's operands as the forms read them (`q`, `dout`, its mask, its logits as the forward formed
    them, its rows' maximum, denominator, anchor and D, its hook's slopes and dropout's multipliers) and its
    slopes and mask; each tile's score cotangents pulled through the hook (`gradient.pulled`) into `hooks` by
    `pulled(index, hooks, pieces)`; each product issued through the mainloop's `dot`; its tiles at most `most`
    (`algebra.tiles_walked`). dK and dV `[bk, ...]` and the hooks' sums."""
    forms = derived_backward(grad_scale, "rows", hooked, dropped, how, accurate, anchored=True,
                             normalized_values=v_tile.dtype == jnp.bfloat16)

    def tiles_of(index):
        tiles, slopes, seen = formed(index)
        return {**tiles, "k": k_tile, "values": v_tile}, slopes, seen

    def step(index, carry):
        sums, held = carry
        tiles, slopes, seen = tiles_of(index)
        if slopes is None:
            return forms.step(sums, tiles, product=dot), held
        sums, (cotangents,) = forms.step(sums, tiles, product=dot, outputs=(4,))
        return sums, pulled(index, held, gradient.pulled(cotangents, slopes, seen, score_kinds)[1])

    shapes = {name: (value.shape, value.dtype) for name, value in tiles_of(lo)[0].items()}
    sums, hooks = algebra.tiles_walked(lo, hi, step, (forms.init(shapes), hooks), most)
    dk, dv = forms.finish(sums, shapes=shapes)[1:3]
    return dk, dv, hooks
