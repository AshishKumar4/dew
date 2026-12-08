"""The attention template's Mosaic GPU backward (`attention_mosaic.MosaicBackward`'s launches): D about each
query's anchor from a training forward's split sums (`gradient.split_delta`), then a dQ launch (`_dq_launch`)
and a keys-first dK/dV launch (`_dkv_launch`), `dq_finish`'s refinement between them, in either form, or the
fast form's one launch (`attention_mosaic_fused`, `_launch_backward`). Each launch's programs walk the
bundle's streams as the forward's do (`attention_mosaic_program`), the algebra's steps between products."""

import dataclasses
import functools
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.float_bits import stored_zero
from dew.nn.kernels import generation, launches, tuning
from dew.nn.kernels.templates import (
    across,
    attention_algebra as algebra,
    attention_gradient as gradient,
    band,
    bundles,
    mosaic,
    mosaic_sm100,
    outputs,
    placed,
    resources,
    rings,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import (
    DKV_GRADS,
    DQ_GRADS,
    TILED,
    Dropout,
    Hooks,
    Kind,
    PaddedCall,
    anchor_multipliers,
    by_power,
    interpreted_rows,
    kept,
    shared_place,
)
from dew.nn.kernels.templates.attention_mosaic_fused import _coop_launch, _fused_launch
from dew.nn.kernels.templates.attention_mosaic_program import (
    BackwardTiles,
    TileWalk,
    _block,
    _columns,
    _coords,
    _padded,
    _Program,
    _rows,
    _Spans,
    _spans_of,
    _streamed,
    _views_of,
    approximate,
    backward_family,
    band_paired,
    bundle_of,
    column_share,
    head_first,
    head_layout,
    head_slice,
    head_unlayout,
    held_params,
    holders,
    hook_reduces,
    issued_into,
    keys_first_sides,
    modelled,
    padding_for,
    param_types,
    placed_draws,
    placed_scratch,
    reducing,
    refused,
    riding,
    scheduled_roles,
    score_places,
    score_streams,
    score_views,
    split_queries,
    staged_after,
    stages_after_walks,
    stated,
    transposed_swizzles,
)
from dew.nn.kernels.templates.attention_mosaic_registers import BackwardRegisters
from dew.nn.kernels.templates.attention_mosaic_scores import (
    KEY_ROWS,
    _Backward,
    _dq_added,
    _query_program,
    _query_tile_loaded,
    _relay_tiles,
    _relayed,
    _score_cotangents,
    _score_params,
    _score_weights,
    _scores,
    _splits_scores,
    launch_grid,
)
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.precision import correctly_rounded_divide

PART = 16
"""The walked-axis slice a compute warpgroup of a placed backward walk takes of a step at once
(`_placed_dq_step`, `_placed_step`): 32 registers per thread beside the row's statistics."""


def _walk_streams(family: mosaic.Family, blocks: dict, hooked: dict, stages: int, consumers: int,
                  swizzles: dict, products: tuple) -> dict:
    """Open `blocks` and `hooked` streams at `stages` slots, holding streams read only by ahead products
    (`placed.ahead_alone`) in one slot on `places_on_role` families."""
    once = ({name: blocks.pop(name) for name in placed.ahead_alone(products)}
            if family.places_on_role else {})
    streams = family.streams({**blocks, **hooked}, stages, consumers, swizzles=swizzles)
    if once:
        streams = {**streams, **family.streams(once, 1, consumers, swizzles=swizzles)}
    return streams

MIN_FUSED_PRESCALE = 2.0 ** -8
"""Smallest power-of-two `prescale` a fast-form fused launch applies ahead of the kernel
(`prescaled_queries`): covers standard head-width scales (1/8 at d64/d128, 1/16 at d256, down to 1/256)
while leaving tiny custom scales on the unscaled-dK path. Because the cutoff bounds the scale and not
operand exponents, extreme subnormal-borderline queries (such as `2^-126` under `scale = 2^-8`) flush
before dK restoration in the fast default; `accurate=True` retains the unscaled dK operand."""


def _prepared_rows(peak, total, *, accurate: bool):
    """Loop-invariant per-query row statistics for query-walked backward launches (`_Backward.inverted`):
    `safe_peak` (fast form only) and the IEEE reciprocal `1 / where(stored_zero(total), 1, total)` through
    `correctly_rounded_divide`, keeping subnormal reciprocals and subnormal totals even under XLA FTZ."""
    safe_total = jnp.where(stored_zero(total), jnp.float32(1.0), total)
    return (peak if accurate else gradient.safe_peak(peak),
            correctly_rounded_divide(jnp.float32(1.0), safe_total))


def _row_stats(walk: _Backward, peak, total):
    """Per-query row statistics and updated walk for a query-walked launch (`_prepared_rows`), skipping
    the hoist on `places_on_role` families where hoisting alters ptxas unrolling across `PART=16`."""
    if walk.program.family.places_on_role:
        return peak, total, walk
    return *_prepared_rows(peak, total, accurate=walk.accurate), dataclasses.replace(walk, inverted=True)


def _launch_backward(query, key, value, dout, peak0, total0, initial_term, maximum, key_index, anchor_value,
                     shift, others, own, others_total, forward_total, start, end, query_ids, key_ids,
                     score_params, *, score_mod, score_kinds, score_dtypes, scale: float, prescale: float,
                     spec: algebra.Forward, accurate: bool, tiles: BackwardTiles, family: mosaic.Family,
                     interpret: bool, drop: Dropout | None = None, rounded: bool = True,
                     registered: BackwardRegisters | None = None, certify: bool = False,
                     query_only: bool = False):
    """`gradients`' launch on this mainloop: D from the forward's split sums, each query's anchor key as the
    first pass chose it. Two launches: the dQ program's sums, their finish (`gradient.dq_finish`) and the
    dK/dV program under its refined D, whose cotangents sum to 0 where the first pass's do not, the accurate
    form's always, and a score hook's parameters', whose gradients need the refined D (`gradient.dq_issued`).
    The fast form's one launch (`tiles.fused`, a call whose score hook, if any, takes no parameters, an
    initial state's gradient from the first pass's D): the dK/dV program adding each tile's dQ atomically,
    under the first pass's D and the forward's denominator, the derived default of such a call
    (`MosaicBackward.derived`; in deterministic mode a full or causal one's, its adds in turn); two launches,
    in a fixed order, otherwise. Returns what `gradients` takes: dQ, the softmax's
    rows, each query's anchor key, the dQ parameters' gradients (`DQ_GRADS`; a head's as per-query sums `[1,
    B, H, 1]`, which `gradients` sums over the batch), then dK, dV and the dK/dV parameters' (`DKV_GRADS`).
    The query arrives the call's own: its logits are those of the query taken by `prescale` (`by_power`) at
    `scale`, the scale left (`gradients`), which `spec` takes; dK and dV leave fp32 where the caller takes
    them unrounded (`rounded`, `MosaicBackward.rounded`). Each launch states its registers by `registered`
    (`_Backward.registers`). Under `certify` (`MosaicBackward.certify`, off in production) it returns last the
    D about each query's anchor that `split_delta` took, which the dQ program's sums are about."""
    spec = dataclasses.replace(spec, scale=scale, prescale=prescale)
    width, value_width = query.shape[-1], value.shape[-1]
    _, state_total = gradient.off_anchor_start(peak0, total0, maximum, value_width, shift)
    cotangent = jnp.swapaxes(dout, 1, 2).astype(jnp.float32)
    values = jnp.swapaxes(anchor_value, 1, 2)
    if drop is not None:
        # A dropping call's D from the forward's dropped split sums too, about its anchor's value where its
        # draw keeps it (`algebra.kept`; its multiplier `split_delta`'s, as the forward's output takes it).
        values = kept(values, anchor_multipliers(drop, key_index)[..., None])
    # D's and the anchor's products with dO, summed as the launch's issuer sums dP
    # (`gradient.off_anchor_delta`), the numerators that read the split sums in one product (`together`).
    # The forward's split sums hold its multiplier's reach (`algebra.Forward.units`).
    bound, reach = (1.0, 1.0) if drop is None else (drop.bound, drop.reach)
    anchor, delta, chosen = gradient.split_delta(others, own, others_total, forward_total, state_total,
                                                values, cotangent, key_index, shift,
                                                rows=interpreted_rows if interpret else gradient.summed_rows,
                                                dropped=bound, power=reach, together=True)
    # The family's swizzled tiles hold whole rows (`Family.column_unit`).
    query, key, value, dout = (_columns(array, family.column_unit(array.dtype))
                               for array in (query, key, value, dout))
    steps = key.shape[1] // tiles.block_k
    program = _Program(family, tiles, steps, min(tiles.stages, steps), spec.keys, spec.form == "causal",
                       spec.queries)
    hooks = Hooks(score=Hook(score_mod, tuple(map(Side, score_params, score_kinds))))
    # The accurate form's exponentials exact: hardware `ex2.approx` flushes subnormal weights to zero,
    # whose product with a large score cotangent the reference keeps.
    approx_math = not accurate and approximate(hooks, (tiles.block_q, tiles.block_k), value_width,
                                               differentiated=True)
    walk = _Backward(program, spec, accurate, tiles.consumers, interpret, tiles.fused, score_kinds,
                     approx_math, score_places(hooks), drop is not None, hook_reduces(hooks), rounded,
                     registered, query_only=query_only)
    padded = PaddedCall(query, key, value, start, end, query_ids, key_ids, (), (), query.shape[1], spec.keys)
    spans = _spans_of(spec, padded, tiles.block_q, tiles.block_k, readers=not query_only,
                      pair=tiles.consumers * tiles.block_q)
    # The queries taken by the call's power: the logits' operand of the two launches (`_dkv_step`).
    scaled = by_power(query, prescale)
    def key_gradient_walk():
        # The full result alone reads the dK/dV program's backward spans and layout.
        dkv = tiles.dkv
        layout = backward_family(bundles.named(dkv.family, query.dtype, generation.gpu_target()), dkv)
        key_walk = dataclasses.replace(walk, program=dataclasses.replace(program, family=layout, tiles=dkv),
                                       consumers=dkv.consumers)
        same = (dkv.block_q, dkv.block_k) == (tiles.block_q, tiles.block_k)
        return (spans if same else _spans_of(spec, padded, dkv.block_q, dkv.block_k, readers=True)), key_walk
    if walk.fused:
        if tiles.dkv_apart:
            dkv_spans, dkv_walk = key_gradient_walk()
            row_peak, inv_total, dkv_walk = _row_stats(dkv_walk, maximum, forward_total)
            # The fused launch keys first on its own layout (`BackwardTiles.dkv`): its consumers' shares of a
            # slot's queries each a warpgroup MMA's rows, dQ added a tile at a time.
            dq, dk, dv = _dkv_launch(query, key, value, dout, row_peak, inv_total, anchor, delta, chosen,
                                     dkv_spans, score_params, drop, scaled, walk=dkv_walk)
        else:
            row_peak, inv_total, fused_walk = _row_stats(walk, maximum, forward_total)
            prescaled_q = not accurate and MIN_FUSED_PRESCALE <= prescale < 1.0
            fused_query = scaled if prescaled_q else query
            fused_walk = dataclasses.replace(fused_walk, prescaled_queries=prescaled_q)
            dq, dk, dv = (_coop_launch(fused_query, key, value, dout, row_peak, inv_total, anchor, delta,
                                       chosen, spans, walk=fused_walk) if tiles.shared_keys else
                          _fused_launch(fused_query, key, value, dout, row_peak, inv_total, anchor, delta,
                                        chosen, spans, drop, walk=fused_walk))
        mass = gradient.split_mass(own, others_total, forward_total, shift)
        # The forward's D, no refinement of it, so nothing a rounding lost (`gradient.dq_finish`).
        return (dq[..., :width], delta, anchor, maximum, forward_total, mass, jnp.zeros_like(mass), chosen,
                dk[..., :width], dv[..., :value_width], *((delta,) if certify else ()))
    # The dQ program reads its queries for their logits alone.
    dq_sum, keyed, rows = _dq_launch(scaled, key, value, dout, maximum, forward_total,
                                     anchor, delta, chosen, spans, score_params, drop, walk=walk)
    if query_only and not accurate:
        _, ratio = gradient.dq_denominator(forward_total, state_total, rows[0])
        return (dq_sum[..., :width] * jnp.swapaxes(ratio, 1, 2)[..., None],)
    dq_swapped = jnp.swapaxes(dq_sum, 1, 2)
    # The fast form's keyed sums are never read (`dq_finish`): a placeholder there.
    keyed = jnp.zeros_like(dq_swapped) if keyed is None else jnp.swapaxes(keyed, 1, 2)
    sums = dq_sums(dq_swapped, keyed, rows, sum(walk.summed))
    dq, refined, lost, denominator, mass, dq_grads = gradient.dq_finish(
        sums, forward_total, state_total, peak0, (total0, initial_term), maximum, anchor, delta,
        accurate=accurate)
    if query_only:
        return (jnp.swapaxes(dq, 1, 2)[..., :width],)
    dkv_spans, dkv_walk = key_gradient_walk()
    row_peak, inv_denom, dkv_walk = _row_stats(dkv_walk, maximum, denominator)
    dk, dv, *key_tile = _dkv_launch(query, key, value, dout, row_peak, inv_denom, anchor, refined, chosen,
                                    dkv_spans, score_params, drop, scaled, walk=dkv_walk)
    summed_kinds = [kind for kind in score_kinds if kind in DQ_GRADS]
    head_query = tuple(grad.sum(axis=-1)[None, :, :, None] if kind == Kind.HEAD else grad
                       for grad, kind in zip(dq_grads, summed_kinds, strict=True))
    return (jnp.swapaxes(dq, 1, 2)[..., :width], refined, anchor, maximum, denominator, mass, lost, chosen,
            *head_query, dk[..., :width], dv[..., :value_width], *key_tile, *((delta,) if certify else ()))


def launch_gradients[Result](finish: Callable[..., Result], query, key, value, dout, spans, hooks, residuals,
                             *, interpret, config, spec, registered, accurate, rounded, query_only, certify
                             ) -> Result:
    """Run the configured walk and hand its padded outputs to their requested gradient form."""
    family = bundle_of(config, query.dtype)
    if reason := refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=True, family=family):
        raise NotImplementedError(reason)
    padded_queries, padded_keys = _padded(spans.start.shape[1], key.shape[1], config)
    launch = functools.partial(_launch_backward, spec=spec, accurate=accurate, tiles=config, family=family,
                               interpret=interpret,
                               drop=placed_draws(hooks.drop, padded_queries, padded_keys),
                               rounded=rounded, registered=registered, query_only=query_only, certify=certify)
    return finish(launch, query, key, value, spans, hooks, dout, residuals, block=_block(config),
                  scale=spec.scale, prepare=padding_for(family))


DQ_ROWS = ("residual", "mass", "keyed_mass", "keyed_shift")
"""The row sums a dQ launch writes (`gradient.DqSums`' fields, `[B, H, Qp]` fp32 each, in the order of its
rows array), after them each summed dQ parameter's gradient (`DqSums.grads`) and then its weights' pullback
(`DqSums.weighed`): `dq_rows` lays a pass's sums out so, `dq_sums` reads them back."""
DQ_KERNEL = "attention_dq"
"""The dQ launch's kernels' name, each of its columns' a suffix of it: what a price of the backward's launches
reads a kernel's launch by (`MosaicBackward.price_config`)."""


def dq_rows(named: dict, grads: tuple, weighed: tuple, summed: tuple, *, mass_only: bool) -> tuple:
    """A dQ pass's rows in the order its launch writes them (`DQ_ROWS`): its `named` rows, then its summed
    parameters' gradients and pullbacks."""
    if mass_only:
        return (named["mass"],)
    return (*(named[name] for name in DQ_ROWS), *(part for part, on in zip(grads, summed, strict=True) if on),
            *(part for part, on in zip(weighed, summed, strict=True) if on))


def dq_sums(dq: jax.Array, keyed: jax.Array, rows, count: int) -> gradient.DqSums:
    """A dQ launch's sums from its dQ, its keyed sums and its `rows` (`dq_rows`' order), of `count` summed
    parameters."""
    named = dict(zip(DQ_ROWS, rows[:len(DQ_ROWS)], strict=True))
    params = tuple(rows[len(DQ_ROWS):])
    return gradient.DqSums(dq=dq, keyed=keyed, grads=params[:count], weighed=params[count:], **named)


def _dq_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype,
                    stages: int, params: tuple = ()) -> tuple[list, dict, list]:
    """The dQ program's allocations as `Family.scoped` takes them, in `_dq_launch`'s order, and those it
    scopes after its walks: its consumers' query and output-cotangent stages, their dQ output stage (fp32,
    its share of the config's `columns`; after the walks, in their slots, where the family scopes them apart,
    `stages_after_walks`) and their rows' stage, the two loads' barriers, each consumer's relay tile where
    its score cotangents reach dQ's product through shared memory (`Family.relay_shape`, `_relayed`), and its
    key and value streams in `stages` slots (`Family.streams`), beside them the streams of the score hook's
    parameters that ride them (`params`, each its `Kind` and dtype: `score_streams`), staged plain."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    # A family placing its products on a role reads dQ out of tensor memory a stage's columns at a time
    # (`placed.Tcgen05Placed.stored`): its stage that many columns.
    out_width = width // config.columns
    if family.places_on_role:
        out_width = stores.staged_columns(out_width, (jnp.float32,))
    out = family.staged_memory((consumers, block_q, out_width), jnp.float32)
    after = [out] if stages_after_walks(family) else []
    scoped = [family.staged_memory((consumers, block_q, width), dtype),
              family.staged_memory((consumers, block_q, value_width), dtype),
              *([] if after else [out]),
              *family.vector_stage((consumers, block_q), jnp.float32),
              family.load_barriers(consumers), family.load_barriers(consumers),
              *_relay_tiles(family, consumers, block_q, block_k, dtype)]
    blocks = {"keys": ((block_k, width), dtype), "values": ((block_k, value_width), dtype)}
    hooked = score_streams(family, params, "keys", consumers * block_q, block_k)
    # The logits' and dP's products read the keys and values transposed.
    swizzles = {**transposed_swizzles(config, "keys", "values"),
                **dict.fromkeys(hooked, swizzling.UNSWIZZLED),
                **(placed.walked_swizzles(QUERIES_FIRST, dtype, block_k) if family.places_on_role else {})}
    streams = _walk_streams(family, blocks, hooked, stages, consumers, swizzles, QUERIES_FIRST)
    return scoped, streams, after


def _dq_step(walk: _Backward, operands: tuple, stats: tuple, coords_of, params_of, whole, share, tile, index,
             slots, rows, accumulators, *, masked: bool | None = None):
    """A dQ consumer's key tile `index`: its scores and score cotangents from the key and value slots
    (`slots`) and its queries and output cotangents (`operands`) under its rows' statistics (`stats`), the
    tile's coordinates (`coords_of(k_first)`), its hook parameters (`params_of(like, k_first=k_first,
    slots=slots)`, those riding the keys' stream its slots') and
    whether its block sees it whole (`whole(index)`), the step's key tile its index but where the walk is
    indexed (`tile`, `_Program.tile_of`). The row sums are carried (`rows`); dQ's and the keyed sums'
    products are issued into `accumulators` in place (`gradient.dq_issued`)."""
    q, do = operands
    peak, prior, anchor, delta, chosen = stats
    family, tiles, empty = walk.program.family, walk.program.tiles, jnp.zeros((), jnp.float32)
    shape = (tiles.block_q, tiles.block_k)
    k_slot = slots["keys"]
    k_first = (index if tile is None else tile(index)) * tiles.block_k
    # S and dP issued together, each read as its own completes (`Issuer.summed_together`).
    s, dp = (read() for read in family.summed_together(
        (shape, shape), (lambda acc: family.products(acc, q, k_slot.transpose((1, 0))),
                         lambda acc: family.products(acc, do, slots["values"].transpose((1, 0))))))
    slots.release("values")
    params = params_of(s, k_first=k_first, slots=slots)
    residual, mass, grads, weighed, keyed_mass, keyed_shift = rows
    # dQ's and the keyed sums' places stay empty: their products go to the accumulators.
    sums = gradient.DqSums(empty, residual, mass, grads, weighed, empty, keyed_mass, keyed_shift)

    def issued(*, masked_step: bool):
        # A tile every query sees whole (`masked_step` False) takes no mask; the row sums and the parts are
        # taken where the mask is read (`gradient.pulled`).
        # Its places stay tiled on register-budgeted GPUs (`masked is None`), since scalar vector broadcasts
        # add latency without lowering register pressure. Only the segmented TPU walk (`masked is not None`)
        # passes `read` to skip unneeded coordinate tiles.
        coords = (coords_of(k_first) if masked is None
                  else coords_of(k_first, read=walk.places_read(masked=masked_step)))
        exponentials, _, cotangents, slopes, seen = _scores(
            walk, coords, params, s, dp, peak, prior, anchor, delta, chosen, masked=masked_step)
        terms, parts, keyed = gradient.dq_issued(sums, exponentials, cotangents, slopes, seen, k_slot.dtype,
                                                prior, scale=walk.grad_scale, kinds=walk.kinds,
                                                summed=walk.summed, accurate=walk.accurate, rows=True)
        row_sums = (terms.residual, terms.mass, terms.grads, terms.weighed, terms.keyed_mass,
                    terms.keyed_shift)
        return row_sums, parts, keyed
    # one warpgroup accumulator, the first empty, faults on an H100 under jax 0.11.2); segmented on TPU mxu.
    if masked is None:
        rows, scaled, keyed = lax.cond(whole(index), functools.partial(issued, masked_step=False),
                                       functools.partial(issued, masked_step=True))
    else:
        rows, scaled, keyed = issued(masked_step=masked)
    dq_acc, *keyed_accs = accumulators
    # dQ's parts formed past the choice, as each product is issued (`algebra.formed_parts`): the choice's
    parts = algebra.formed_parts(scaled, k_slot.dtype, accurate=walk.accurate, rows=True)
    # dQ's (and the keyed sums') products against the program's share of the keys' columns (`share`).
    k_columns = k_slot.at[:, pl.ds(*share)]
    dq_acc = issued_into(family, dq_acc, parts, k_columns, walk.interpret)
    if keyed is None:
        return rows, (dq_acc,)
    factor, keyed_parts = keyed
    if factor is None:
        keyed_acc = issued_into(family, keyed_accs[0], keyed_parts, k_columns, walk.interpret)
    elif k_slot.dtype == jnp.float16:
        # fp16's parts scaled (`product.Scaled`): the keyed sums rescaled by their row factor first, the
        # tile's products then restored into them (`issued_into`).
        keyed_acc = family.rescaled_products(keyed_accs[0], functools.partial(algebra.rescale, alpha=factor),
                                             (), k_columns, walk.interpret)
        keyed_acc = issued_into(family, keyed_acc, keyed_parts, k_columns, walk.interpret)
    else:
        # The keyed sums rescaled by their row factor, then the tile's products added in place.
        keyed_acc = family.rescaled_products(keyed_accs[0], functools.partial(algebra.rescale, alpha=factor),
                                             keyed_parts, k_columns, walk.interpret)
    return rows, (dq_acc, keyed_acc)


QUERIES_FIRST = (mosaic.Product("keys", placed.SCORES, "queries", transposed=True, ahead=True),
                 mosaic.Product("values", placed.COTANGENTS, "douts", transposed=True, ahead=True),
                 mosaic.Product("keys", placed.DQ, placed.COTANGENTS, accumulate=True))
"""A queries-first walk's products as a family placing them on a role issues them (`placed.walked_products`,
`placed.QUERIES`): its scores `S = Q Kᵀ` from the queries taken by the call's power and their cotangents
`dP = dO Vᵀ`, a step ahead, and dQ's onto its sums, its left the score cotangents the compute warpgroup
writes over the cotangents' turn (`_placed_dq_step`)."""


def _placed_dq_step(walk: _Backward, stats: tuple, coords_of, tile, index, slots, rows, accumulators):
    """The compute warpgroup's key tile `index` of a walk whose family places its products on a role queries
    first (`placed.QUERIES`, `QUERIES_FIRST`): the tile's scores and their cotangents its issuer's
    (`awaited`, a query a thread's row in tensor memory's own layout), `PART` keys at a time under its rows'
    statistics (`stats`) and coordinates (`coords_of(first key, shape=...)`), its key tile `tile(index)`
    where the walk is indexed (`_Program.tile_of`), the row sums carried (`rows`,
    `gradient.dq_issued`) and the scaled score cotangents written narrowed over the part's own columns of the
    cotangents' turn, read already, then given to the issuer for dQ's product (`given`). The plain call's
    alone (`MosaicBackward._walked_legal`)."""
    family, tiles, empty = placed.walked(walk.program.family), walk.program.tiles, jnp.zeros((), jnp.float32)
    peak, prior, anchor, delta, chosen = stats
    k_first = (index if tile is None else tile(index)) * tiles.block_k
    scores, cotangents = family.awaited(slots)
    pulled = family.turn_of(placed.COTANGENTS, slots.turn, narrowed=True)
    residual, mass, grads, weighed, keyed_mass, keyed_shift = rows
    for first in range(0, tiles.block_k, PART):
        s = family.read(scores, first=first, columns=PART, layout=mosaic_sm100.TMEM)
        dp = family.read(cotangents, first=first, columns=PART, layout=mosaic_sm100.TMEM)
        coords = coords_of(k_first + first, shape=(tiles.block_q, PART))
        exponentials, _, scored, slopes, seen = _scores(walk, coords, (), s, dp, peak, prior, anchor, delta,
                                                        chosen, masked=True)
        sums = gradient.DqSums(empty, residual, mass, grads, weighed, empty, keyed_mass, keyed_shift)
        terms, part, _ = gradient.dq_issued(sums, exponentials, scored, slopes, seen, pulled.dtype, prior,
                                            scale=walk.grad_scale, kinds=walk.kinds, summed=walk.summed,
                                            accurate=False, rows=True)
        residual, mass, grads, weighed = terms.residual, terms.mass, terms.grads, terms.weighed
        keyed_mass, keyed_shift = terms.keyed_mass, terms.keyed_shift
        (narrowed,) = algebra.formed_parts(part, pulled.dtype, accurate=False, rows=True)
        family.write(pulled, mosaic.unscaled_part(narrowed), first=first)
    family.given(slots)
    return (residual, mass, grads, weighed, keyed_mass, keyed_shift), accumulators


def _dq_launch(query, key, value, dout, peak, prior, anchor, delta, key_index, spans: _Spans | None,
               score_params: tuple, drop: Dropout | None, *, walk: _Backward):
    """`_dq_columns`' launch of each of the config's `columns`, its share of dQ's (and the keyed sums')
    columns, the rows the first's, the sums joined along their widths."""
    columns = walk.program.tiles.columns
    width = query.shape[-1] // columns
    launched = [_dq_columns(query, key, value, dout, peak, prior, anchor, delta, key_index, spans,
                            score_params, drop, walk=walk, share=(column * width, width),
                            name=DQ_KERNEL + ("" if columns == 1 else f"_columns{column}"))
                for column in range(columns)]
    if columns == 1:
        return launched[0]
    dq = jnp.concatenate([out[0] for out in launched], axis=-1)
    keyed_parts = [out[1] for out in launched if out[1] is not None]
    keyed = jnp.concatenate(keyed_parts, axis=-1) if keyed_parts else None
    return dq, keyed, launched[0][2]


@tuning.lowered_once(("walk", "share", "name"))
def _dq_columns(query, key, value, dout, peak, prior, anchor, delta, key_index, spans: _Spans | None,
                score_params: tuple, drop: Dropout | None, *, walk: _Backward, share: tuple[int, int],
                name: str):
    """The dQ program's sums over its key tiles (`gradient.dq_issued`), unfinished: dQ's and, in the accurate
    form, the keys' product with the weights (`DqSums.keyed`), `[B, Qp, H, D]` fp32 each; and its rows
    (`DQ_ROWS`, `walk.summed`'s parameters after them), `[rows, B, H, Qp]` fp32, which `dq_finish` takes past
    the launch. Each query block of a pair is a consumer's, the key and value tiles
    streamed through a ring each. Its sums are its `share` of their columns (`(first, count)`). Returns dQ,
    the keyed sums (None in the fast form) and the rows."""
    batch, queries, heads, width = query.shape
    kv_heads, value_width = key.shape[2], value.shape[-1]
    program, consumers, kinds, family = walk.program, walk.consumers, walk.kinds, walk.program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    pair, summed = consumers * block_q, walk.summed
    mass_only = walk.query_only and not walk.accurate
    rows_count = 1 if mass_only else len(DQ_ROWS) + 2 * sum(summed)
    leaves, treedef = jax.tree.flatten((spans, score_params, drop))

    def body(*refs, streams, after=None):
        (q_ref, k_ref, v_ref, do_ref, peak_ref, prior_ref, anchor_ref, delta_ref, index_ref), refs = (
            refs[:9], refs[9:])
        (spans_of, score_refs, drop_of), refs = treedef.unflatten(refs[:len(leaves)]), refs[len(leaves):]
        dq_ref, refs = refs[0], refs[1:]
        keyed_ref, refs = (refs[0], refs[1:]) if walk.accurate else (None, refs)
        rows_ref, (q_smem, do_smem, *refs) = refs[0], refs[1:]
        # Its output stage the program's where no scope after the walks holds it (`stages_after_walks`).
        out_smem, refs = (None, refs) if after is not None else (refs[0], refs[1:])
        row_smem, refs = (refs[0], refs[1:]) if family.stages_vectors else (None, refs)
        q_loaded, do_loaded, *relay = refs
        row, head, views, streams, pair_first, streamed = _query_program(
            program, streams, k_ref, v_ref, spans_of, score=(score_refs, kinds), heads=heads,
            kv_heads=kv_heads, queries=queries, consumers=consumers)

        def consumer(index):
            first = pair_first + index * block_q
            _query_tile_loaded(family, (q_ref, do_ref), (q_smem, do_smem), (q_loaded, do_loaded), (row, head),
                               first, index)
            stats = tuple(_rows(family, ref, row, head, first, block_q)
                          for ref in (peak_ref, prior_ref, anchor_ref, delta_ref, index_ref))
            lo, hi, whole = program.reach(first, spans_of, row)
            nothing = family.zeros((block_q,))
            operands = family.held(q_smem.at[index]), family.held(do_smem.at[index])
            # The tile's places formed a step, not held across the walk beside its sums (`_coords`).
            base_coords = functools.partial(
                _coords, family, spans_of, row, first,
                draw=None if drop_of is None else drop_of.draw(row, head))
            # The query tile's parameters held across the walk, read once (`held_params`), each tile's of the
            # keys' stream its step's (`_score_params`).
            params_of = functools.partial(
                _score_params, family, score_refs, kinds, row, head, first,
                held=held_params(family, score_refs, kinds, row, head, first, block_q),
                streamed=riding(family, kinds, "keys"), at=(index * block_q, 0))
            relayed, tile = _relayed(walk, relay, index), program.tile_of(first, spans_of, row)
            step = (functools.partial(_placed_dq_step, relayed, stats, base_coords, tile)
                    if family.places_on_role else functools.partial(
                        _dq_step, relayed, operands, stats,
                        functools.partial(base_coords, shape=(block_q, block_k)),
                        params_of, whole, share, tile))
            start = (nothing, nothing, (nothing,) * len(kinds), (nothing,) * len(kinds), nothing,
                     nothing + gradient.NO_SHIFT)
            run = program.forward_whole_run(first, spans_of) if not family.budgets_registers else None
            # The tiles its partner reads around its own (`Family.walk_own`).
            (residual, mass, grads, weighed, keyed_mass, keyed_shift), accumulated = family.walk_own(
                streams, views, (lo, hi), streamed, index,
                lambda streams, lo, hi, counted: family.walk(
                    streams, program.segmented(step, run, lo, hi), start,
                    ((block_q, share[1]),) * (2 if walk.accurate else 1),
                    walk.interpret, first=counted))
            dq, *keyed = accumulated
            rows = head_slice(family, row, head, pl.ds(first, block_q), dq_ref.dtype, width=dq.shape[1])
            written = [(dq, dq_ref.at[rows]),
                       *([] if keyed_ref is None else [(keyed[0], keyed_ref.at[rows])])]
            staged_after(after, out_smem, index,
                         lambda stage: family.stored(*zip(*written, strict=True), smem=stage))
            # Each row in a row's layout whatever its own (a call without a hook's keyed mass is a constant).
            parts = dq_rows({"residual": residual, "mass": mass, "keyed_mass": keyed_mass,
                             "keyed_shift": keyed_shift}, grads, weighed, summed, mass_only=mass_only)
            family.stored(tuple(family.as_row(part) for part in parts),
                          tuple(rows_ref.at[place, row, head, pl.ds(first, block_q)]
                                for place in range(rows_count)),
                          smem=None if row_smem is None else row_smem.at[index])
        def issued(walked: placed.Tcgen05Walked) -> None:
            walked.issuing(streams, QUERIES_FIRST, *program.reach(pair_first, spans_of, row)[:2],
                           first=streamed[0], lefts=({"queries": q_smem.at[0], "douts": do_smem.at[0]},),
                           ready=(q_loaded.at[0], do_loaded.at[0]), shares={placed.DQ: share})
        scheduled_roles(family, consumers, consumer,
                        functools.partial(family.stream, streams, views, *streamed), issued)

    scoped, rings, after = _dq_allocations(family, program.tiles, width, value_width, query.dtype,
                                           program.stages, params=param_types(map(Side, score_params, kinds)))
    products = placed_scratch(family, block_k, query.dtype, (), (share[1],))
    def entry(*refs):
        family.scoped(functools.partial(body, *refs), *scoped, streams=rings, after_walks=tuple(after),
                      **products)
    # Its outputs as its query's axes (`outputs.Output`): dQ's share of the columns, and its rows' statistics.
    rows, positions, heads_of = (outputs.axis(query, index) for index in range(3))
    sums = outputs.output(jnp.float32, *head_slice(family, rows, heads_of, positions, jnp.float32),
                          column_share(query, share[1]))
    stats_shape = outputs.output(jnp.float32, rows_count, rows, heads_of, positions)
    out_type = (sums, sums, stats_shape) if walk.accurate else (sums, stats_shape)
    grid, grid_names = launch_grid(family, heads, batch, queries // pair, "q_tiles",
                                   causal=walk.spec.form == "causal")
    launch = family.kernel(
        entry, out_type=out_type, grid=grid, grid_names=grid_names, consumers=consumers,
        interpret=walk.interpret, approx_math=walk.approx_math, name=name,
        reducing_warpgroups=reducing(family, consumers, walk.reduces), registers=walk.registers(dq=True),
        # Its walk's statement, its work its emission's (`stated`); its share of dQ's product the model's it
        # owns (`modelled`).
        cost=stated(walk.spec, batch, heads,
                    tile_walk=TileWalk((queries, key.shape[1]), (block_q, block_k), consumers,
                                       common=family.feeds_itself)),
        model_flops=modelled(walk.spec, batch, heads, walk.spec.queries or queries, share[1]))
    query, key, value, dout = (head_layout(family, arr) for arr in (query, key, value, dout))
    out = launch(query, key, value, dout, peak, prior, anchor, delta, key_index, *leaves)
    dq, keyed, rows = out if walk.accurate else (out[0], None, out[1])
    return (head_unlayout(family, dq, heads), None if keyed is None else head_unlayout(family, keyed, heads),
            rows)


def _dkv_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                     stages: int, columns: int = 1, tiled: bool = False,
                     params: tuple = ()) -> tuple[list, dict, list]:
    """The dK/dV program's allocations as `Family.scoped` takes them, in `_dkv_launch`'s order: its consumers'
    resident keys and values; dK's output stage and dV's (the one stage where the widths agree), fp32, each
    its program's share of the `columns`; each consumer's stage for its key gradients' sums; the two loads'
    barriers; a fused launch's (`BackwardTiles.fused`) staged score cotangents and dQ tile each consumer's;
    where its logits' queries are staged (`BackwardTiles.staged_logits`) one slot's of them and their two
    turns; where a score hook's tile parameter is `tiled`, each consumer's stage for its tile gradients'
    stores (`Family.stored`); each consumer's relay tile where its weights and score cotangents reach dV's
    and dK's products through shared memory (`Family.relay_shape`, `_relayed`); and its query and
    output-cotangent streams, and its logits' queries' unless staged, in `stages` slots (`Family.streams`). On
    a layout whose
    consumers feed their rings (`split_queries`) the consumers share one key block, held once, and each takes
    its share of a slot's queries: every block a product of theirs reads staged at the swizzle their share's
    contraction takes (`swizzling.swizzle_for`). The output and key gradients' stages, which no walk reads,
    are scoped after the walks where the family scopes them apart (`stages_after_walks`), in their slots. The
    score hook's parameters that ride the stream of queries (`params`, each its `Kind` and dtype:
    `score_streams`: a tile's keys-first block of the program's key block) take one each, staged plain."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    split = split_queries(family)
    # A family placing its products on a role keys first (`placed.KEYS`) holds one key block its compute
    # warpgroups walk in turn, each a whole slot of queries a step.
    holders, rows = ((1, block_q // consumers) if split else (1, block_q) if family.places_on_role
                     else (consumers, block_q))
    swizzle = swizzling.swizzle_for(dtype, rows, width, value_width) if split else None
    # Each holder's output stages, where it stores its own sums: the consumers sharing a key block store
    # theirs summed once, in a scope of their own after the walk's (`_summed_stored`).
    # A family placing its products on a role reads its sums out of tensor memory a stage's columns at a time
    # (`placed.Tcgen05Placed.stored`, CUTLASS's sub-tiled epilogue) so fused walks fit within shared memory.
    out_width, value_out = width // columns, value_width // columns
    if family.places_on_role:
        out_width = value_out = stores.staged_columns(out_width, (jnp.float32,))
    outputs = [] if split else [
        family.staged_memory((holders, max(block_q, block_k), out_width), jnp.float32),
        *([] if value_width == width
          else [family.staged_memory((holders, block_k, value_out), jnp.float32)]),
        *family.vector_stage((holders, block_k), jnp.float32)]
    after = outputs if stages_after_walks(family) else []
    scoped = [family.staged_memory((holders, block_k, width), dtype, swizzle),
              family.staged_memory((holders, block_k, value_width), dtype, swizzle),
              *([] if after else outputs), family.load_barriers(holders), family.load_barriers(holders)]
    blocks: dict[str, tuple] = {"queries": ((block_q, width), dtype),
                                "douts": ((block_q, value_width), dtype)}
    if config.fused:
        # A fused launch's (`_dkv_step`'s `add_dq`): each consumer's score cotangents staged for dQ's
        # product, their transpose its left operand, and its dQ tile's stage for the add; a placed walk's
        # a ring of `REDUCED` slots of half a stage's columns each, a barrier a slot for its fill (the
        # compute warpgroup's arrival) and one for its free (the reducer's), `_PlacedDq`.
        scoped.append(family.staged_memory((consumers, block_k, rows), dtype))
        if family.places_on_role:
            scoped += [family.staged_memory((consumers, REDUCED, rows, out_width // REDUCED), jnp.float32),
                       *(tuple(plgpu.Barrier(num_arrivals=1, num_barriers=REDUCED) for _ in range(consumers))
                         for _ in range(2))]
        else:
            scoped.append(family.staged_memory((consumers, rows, width), jnp.float32))
    if config.staged_logits:
        # One slot's queries taken by the power, which the first consumer stages for every consumer's share,
        # and the two turns that order its writes against their products' reads (`_staged_logits`): the
        # logits' product reads that stage transposed, at the swizzle a transposed read takes.
        staged = transposed_swizzles(config, "logits").get("logits", swizzle) if swizzle is None else swizzle
        scoped += [family.staged_memory((block_q, width), dtype, staged), family.schedule(consumers),
                   family.schedule(consumers)]
    else:
        blocks["logits"] = ((block_q, width), dtype)
    if tiled:
        query_first = _query_first_grad(family, tuple(kind for kind, _ in params))
        dims = (rows, block_k) if query_first else (block_k, rows)
        scoped.append(family.staged_memory((consumers, *dims), jnp.float32))
    scoped += _relay_tiles(family, consumers, block_k, rows, dtype)
    # Keys first, the logits' and dP's products read their queries (the stream of them by the power where it
    # has one, its stage where staged) and the output cotangents transposed; a launch's own swizzle every
    # stream's.
    transposed = transposed_swizzles(config, *(("logits",) if "logits" in blocks else ()), "douts")
    swizzles = transposed if swizzle is None else dict.fromkeys(blocks, swizzle)
    # A tile parameter's blocks of one key block's, the one holder a launch streaming them takes
    # (`MosaicBackward.legal`).
    hooked = score_streams(family, params, "queries", block_k, block_q)
    swizzles = {**swizzles, **dict.fromkeys(hooked, swizzling.UNSWIZZLED),
                **(placed.walked_swizzles(KEYS_FIRST, dtype, block_q) if family.places_on_role else {})}
    streams = _walk_streams(family, blocks, hooked, stages, consumers, swizzles, KEYS_FIRST)
    return scoped, streams, after


def _dkv_step(walk: _Backward, resident: tuple, rows_of, coords_of, params_of, store_tiles, shares, part,
              logits_stage, add_dq, index, slots, carry, accumulators, *, masked: bool = True):
    """A dK/dV consumer's query tile `index`, its keys the tile's rows (`[bk, bq]`, FlashAttention 3's order,
    hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp's SdP_swapAB): its scores `K Qᵀ` (the call's power taken after
    the product) and score cotangents from the query and output cotangent slots (`slots`) and its resident
    keys and values (`resident`), under the tile's queries' statistics (`rows_of(first query)`, in a column's
    layout), its coordinates (`coords_of(first query)`) and its hook parameters (`params_of(first query,
    like, slots=slots)`, those riding the queries' stream the slots'). The weights and the score cotangents,
    their keys as their rows, are dV's and dK's left operands from the registers (`algebra.value_weights`,
    `cotangent_product`'s `aᵀ @ b`), issued into `accumulators` in place. The key gradients' sums (`carry`)
    take the pulled cotangents' row sums, and the tile gradients go to `store_tiles(first query, pieces)`,
    `[bk, bq]` each. The consumer takes `part` of each slot's queries (`(first, count)`, `split_queries`; the
    whole slot where its keys are its own)."""
    k_smem, v_smem = resident
    family, tiles, kinds = walk.program.family, walk.program.tiles, walk.kinds
    first_row, count = part
    shape = (tiles.block_k, count)
    dk_acc, dv_acc = accumulators
    q_slot, do_slot = slots["queries"], slots["douts"]
    if logits_stage is not None:
        logits_slot = _staged_logits(walk, logits_stage, q_slot, part)
    else:
        logits_slot = slots["logits"]
        logits_slot = logits_slot if count == tiles.block_q else logits_slot.at[pl.ds(first_row, count)]
    if count != tiles.block_q:
        q_slot, do_slot = q_slot.at[pl.ds(first_row, count)], do_slot.at[pl.ds(first_row, count)]
    q_first = index * tiles.block_q + first_row
    # The logits from the queries taken by the call's power, matching the forward's `(Q 2^p) Kᵀ` bit for bit
    # without overflowing fp32 or underflowing bf16 keys: either its own stream, or staged per step from the
    # call's queries (`BackwardTiles.staged_logits`). dK uses the unscaled queries.
    read = walk.places_read(masked=masked)
    fused = add_dq is not None
    coords = coords_of(q_first, shape=shape, read=read)
    rows = rows_of(q_first, count)
    dtypes = (do_slot.dtype, q_slot.dtype)
    if _splits_scores(walk):
        def between(s):
            if logits_stage is not None:
                walk.program.family.turn(logits_stage[2], walk.consumers, wait=False)
            _, weights, slopes, seen = _score_weights(walk, coords, (), s, rows[0], rows[1], masked=masked)
            return weights, slopes, seen

        # S and dP issued together, S's weights made as dP runs on (`Issuer.summed_together`'s `then`).
        (weights, slopes, seen), dp = (read() for read in family.summed_together(
            (shape, shape), (lambda acc: family.products(acc, k_smem, logits_slot.transpose((1, 0))),
                             lambda acc: family.products(acc, v_smem, do_slot.transpose((1, 0)))),
            then=(between, None)))
        cotangents = _score_cotangents(coords, weights, dp, rows[2], rows[3], seen)
        scored = (weights, weights, cotangents, slopes, seen)
    else:
        s, dp = (read() for read in family.summed_together(
            (shape, shape), (lambda acc: family.products(acc, k_smem, logits_slot.transpose((1, 0))),
                             lambda acc: family.products(acc, v_smem, do_slot.transpose((1, 0))))))
        if logits_stage is not None:
            # Staged queries read (products waited): next step's stage may be written.
            walk.program.family.turn(logits_stage[2], walk.consumers, wait=False)
        # Keeping masked/unmasked walks separate avoids holding both branches' tiles and stats live together.
        scored = _scores(walk, coords, params_of(q_first, s, slots=slots), s, dp, *rows, masked=masked)
    narrowed, logits, pieces = _weighed(walk, coords, scored, dtypes, one_part=fused)
    (q0, q_share), (v0, v_share) = shares
    q_columns, do_columns = q_slot.at[:, pl.ds(q0, q_share)], do_slot.at[:, pl.ds(v0, v_share)]
    dv_acc = issued_into(family, dv_acc, narrowed if isinstance(narrowed, tuple) else (narrowed,), do_columns,
                         walk.interpret)
    if not fused:
        # Each part formed as its product is issued (`algebra.formed_parts`).
        parts = algebra.formed_parts(logits * walk.grad_scale, q_slot.dtype, accurate=walk.accurate,
                                     rows=True)
        dk_acc = issued_into(family, dk_acc, parts, q_columns, walk.interpret)
    else:
        # The fused launch's (the fast form's one part, `_weighed`'s): dK's left operand from the registers,
        # and staged, its transpose dQ's (`algebra.cotangent_product`'s `a @ b`), the tile's dQ added into
        # dQ, the query tile's other key blocks adding theirs; a consumer's share of a
        # 128-query slot is 64 rows, warpgroup MMA's least (`MosaicBackward.legal`).
        dk_acc = issued_into(family, dk_acc, (logits,), q_columns, walk.interpret)
        add_dq(logits, q_first)
    if shares[0][0] == 0:
        store_tiles(q_first, [(kind, piece) for kind, piece in zip(kinds, pieces, strict=True)
                              if kind in TILED])
        key_pieces = [piece for kind, piece in zip(kinds, pieces, strict=True) if kind == Kind.KEY]
        carry = tuple(total + piece for total, piece in zip(carry, key_pieces, strict=True))
    return carry, (dk_acc, dv_acc)


def dq_halves(width: int) -> tuple[int, ...]:
    """A fused keys-first walk's dQ's columns as its turns hold them (`placed.DQ`): a 64-row accumulator of
    at most 128 columns over each turn of a step, in their order (width 256 over both)."""
    return tuple(min(128, width - first) for first in range(0, width, 128))


FUSED_DQ = (mosaic.Product("keys", placed.DQ, "staged"),)
"""A fused keys-first walk's dQ product (`placed.WalkedProducts.fused`): `dS K` each step, its left the
step's score cotangents its compute warpgroup stages, its right the resident keys (`_PlacedDq`)."""

KEYS_FIRST = (mosaic.Product("logits", placed.SCORES, "keys", transposed=True, ahead=True),
              mosaic.Product("douts", placed.COTANGENTS, "values", transposed=True, ahead=True),
              mosaic.Product("douts", placed.DV, placed.SCORES, accumulate=True),
              mosaic.Product("queries", placed.DK, placed.COTANGENTS, accumulate=True))
"""A keys-first walk's products as a family placing them on a role issues them (`placed.walked_products`,
FlashAttention 4's backward): its scores `Sᵀ = K Qᵀ` from the queries taken by the call's power and their
cotangents `dPᵀ = V dOᵀ`, a step ahead, and dV's and dK's onto their sums, their lefts the weights and score
cotangents the step's compute warpgroup writes over the scores' and cotangents' turns (`_placed_step`)."""


def _placed_step(walk: _Backward, rows_of, coords_of, dq_added, index, slots, carry, accumulators, *,
                 masked: bool = True):
    """A compute warpgroup's query tile `index` of a walk whose family places its products on a role keys
    first (`placed.KEYS`, `KEYS_FIRST`): the tile's scores and their cotangents its issuer's (`awaited`, a key
    a thread's row in tensor memory's own layout), `PART` queries at a time under their statistics
    (`rows_of(first query, count)`) and coordinates (`coords_of`), the algebra's weights and pulled score
    cotangents (`_weighed`) written narrowed over the part's own columns of the turn (FlashAttention 4's `P`
    over `S`, a part's 16-bit values over its first half, read already), then given to the issuer for dV's
    and dK's products (`given`). The plain call's alone: no hook's parameters, dropout or tile gradients
    (`MosaicBackward._keys_first_legal`). A fused walk's (`dq_added`, `_PlacedDq`) stages its score
    cotangents for its step's dQ product too, and adds that dQ into the call's once the issuer's is done."""
    family, tiles = placed.walked(walk.program.family), walk.program.tiles
    q_first = index * tiles.block_q
    scores, cotangents = family.awaited(slots)
    weights = family.turn_of(placed.SCORES, slots.turn, narrowed=True)
    pulled = family.turn_of(placed.COTANGENTS, slots.turn, narrowed=True)
    read = walk.places_read(masked=masked)
    for first in range(0, tiles.block_q, PART):
        s = family.read(scores, first=first, columns=PART, layout=mosaic_sm100.TMEM)
        dp = family.read(cotangents, first=first, columns=PART, layout=mosaic_sm100.TMEM)
        coords = coords_of(q_first + first, shape=(tiles.block_k, PART), read=read)
        scored = _scores(walk, coords, (), s, dp, *rows_of(q_first + first, PART), masked=masked)
        (narrowed,), logits, _ = _weighed(walk, coords, scored, (weights.dtype, pulled.dtype), one_part=False)
        family.write(weights, mosaic.unscaled_part(narrowed), first=first)
        (cotangent,) = algebra.formed_parts(logits * walk.grad_scale, pulled.dtype, accurate=False, rows=True)
        family.write(pulled, mosaic.unscaled_part(cotangent), first=first)
    if dq_added is not None:
        # Stage score cotangents from tensor memory in swizzled layout (`mosaic_sm100.STORED`), since
        # Mosaic GPU layout inference rejects direct stores from tensor-memory row layout.
        plgpu.commit_tmem()
        dq_added.staged(slots.turn)[...] = family.read(pulled, layout=mosaic_sm100.STORED)
        plgpu.commit_smem()
    family.given(slots)
    if dq_added is not None:
        dq_added.added(family.dq_read(slots), q_first, slots)
    return carry, accumulators


REDUCED = 2
"""The slots of each compute warpgroup's ring of a placed fused walk's dQ (`_PlacedDq`): it writes one while
the reducer's add reads the other (`stores.OUTPUT_BUFFERS`'s two), each half the one stage's columns it
replaces, so the launch's shared memory is unchanged."""


@dataclasses.dataclass(frozen=True)
class _PlacedDq:
    """A fused keys-first walk's dQ (`_placed_step`'s `dq_added`): each compute warpgroup's stage of its
    step's score cotangents (`staged(turn)`, `[bk, bq]`) and its ring of `REDUCED` dQ slots, which it fills
    a slot's columns of its step's dQ at a time (`added`) and the launch's reducer adds into the call's at
    the step's query tile (`reduced`, `handoffs.REDUCER`), each slot's fill and its free a barrier's phase
    (the ring's `filled`, the warpgroup's arrival, and `emptied`, the reducer's, once its add has read the
    slot), so compute warpgroups do not stall waiting on their own add reads before writing the next chunk."""

    walk: _Backward
    dq_ref: Any
    stages: tuple
    place: tuple

    def staged(self, turn: int):
        return self.stages[0].at[turn]

    def pieces(self) -> tuple[tuple[int, int], ...]:
        """A step's dQ a slot's columns at a time, in turn, each its first column and its count: its halves'
        (`dq_halves`), sliced by `stores.column_spans` (one chunk plan shared with `added`)."""
        columns, found, first = self.stages[1].shape[-1], [], 0
        for half in dq_halves(self.dq_ref.shape[-1]):
            found += [(first + at, count) for at, count in stores.column_spans(half, columns)]
            first += half
        return tuple(found)

    def _turn(self, ordinal, piece: int):
        """Piece `piece` of a compute warpgroup's `ordinal`-th step's turn of its ring."""
        return rings.Turn.of(ordinal * len(self.pieces()) + piece, REDUCED)

    def _view(self, q_first, turn: int = 0):
        row, head = self.place
        return self.dq_ref.at[turn, row, pl.ds(q_first, self.walk.program.tiles.block_q), head]

    def added(self, halves: tuple, q_first, slots) -> None:
        """A compute warpgroup's step's dQ `halves` (`slots`' turn its role, its ordinal among its steps the
        walk's over the turns) written into its ring a slot at a time, each slot once the reducer's add has
        read its last fill (`emptied`), its writes fenced for the add's read and the fill published
        (`filled`); interpreted, added into its own copy of the call's (`Family.added`, no reducer)."""
        family, stage = self.walk.program.family, self.stages[1]
        filled, emptied = self.stages[2][slots.turn], self.stages[3][slots.turn]
        if self.walk.interpret:
            first = 0
            for half in halves:
                columns = half.shape[1]
                family.added(half, self._view(q_first, slots.turn).at[:, pl.ds(first, columns)],
                             interpret=True, smem=stage.at[slots.turn, 0])
                first += columns
            return
        ordinal = slots.n // placed.TURNS
        written = [piece for half in halves for _, piece in stores.column_chunks(half, stage.shape[-1])]
        for index, piece in enumerate(written):
            turn = self._turn(ordinal, index)
            before = rings.Turn.of(turn.counter - REDUCED, REDUCED)
            pl.when(turn.counter >= REDUCED)(lambda before=before, slot=turn.slot: plgpu.barrier_wait(
                emptied.at[slot], phase=before.rotation))
            stage.at[slots.turn, turn.slot][...] = piece
            plgpu.commit_smem()
            plgpu.barrier_arrive(filled.at[turn.slot])

    def _steps(self, lo, hi, role: int):
        return lax.div(jnp.maximum(hi - lo - role, 0) + placed.TURNS - 1, placed.TURNS)

    def reduced(self, lo, hi, role: int) -> None:
        """A compute warpgroup's (`role`'s) reducer: the adds of its steps among the walk's `lo` to `hi` (step
        `n` the warpgroup's of its turn, `placed.TURNS`), each piece once filled (`filled`), each slot freed
        once the add after it is issued and its own read done (`emptied`), two adds reading at once; its last
        freed and its adds done before the program ends. A reducer a role: one serving both took each
        role's whole step in turn, the other's filling waiting on it. Interpreted, nothing (`added`)."""
        if self.walk.interpret:
            return
        stage, filled, emptied = self.stages[1], self.stages[2][role], self.stages[3][role]
        block_q, pieces = self.walk.program.tiles.block_q, self.pieces()

        def freed(last) -> None:
            # The add before the one just issued read: its slot free (the walk's first has none before it).
            pl.when(last >= 0)(lambda: plgpu.barrier_arrive(emptied.at[last]))

        def step(ordinal, last):
            # Mark the reducer's step index per turn (`mosaic.step_index`) so emission counts each reducer's
            # trips accurately rather than as a single program-level trip; turns use the raw ordinal.
            marked = ordinal
            for _ in range(placed.TURNS):
                marked = mosaic.step_index(marked)
            view = self._view((lo + role + placed.TURNS * marked) * block_q)
            for index, (first, columns) in enumerate(pieces):
                turn = self._turn(ordinal, index)
                plgpu.barrier_wait(filled.at[turn.slot], phase=turn.rotation)
                plgpu.copy_smem_to_gmem(stage.at[role, turn.slot], view.at[:, pl.ds(first, columns)],
                                        reduction_op="add")
                plgpu.wait_smem_to_gmem(1, wait_read_only=True)
                freed(last)
                last = jnp.asarray(turn.slot, jnp.int32)
            return last

        last = lax.fori_loop(0, self._steps(lo, hi, role), step, jnp.int32(-1))
        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        freed(last)
        plgpu.wait_smem_to_gmem(0)

    def drained(self, lo, hi, role: int) -> None:
        """A compute warpgroup's (`role`'s) last `REDUCED` fills of its ring read by the reducer's adds
        (`emptied`), its walk's steps `lo` to `hi` the walk's in turn: no slot's free left unobserved, and
        no scope after the walk written over a slot an add still reads."""
        if self.walk.interpret:
            return
        rings.drained((self.stages[3][role],), self._steps(lo, hi, role) * len(self.pieces()), REDUCED)


def _weighed(walk: _Backward, coords: algebra.Coords, scored: tuple, dtypes: tuple, *,
             one_part: bool) -> tuple:
    """A keys-first tile's: its weights narrowed for dV in the output cotangents' dtype
    (`algebra.value_weights`, the dropped ones, `algebra.drawn`; the dQ program's sums take them
    undropped), its pulled score cotangents and its hook's pieces (`gradient.pulled`), from its `_scores`
    5-tuple `scored`; the cotangents the fast form's one part in the queries' dtype where the launch takes
    it from the registers (`one_part`, the fused launch's), narrowed as they are formed."""
    values, queries = dtypes
    exponentials, weights, cotangents, slopes, seen = scored
    logits, pieces = gradient.pulled(cotangents, slopes, seen, walk.kinds, KEY_ROWS)
    if one_part:
        parts = algebra.cotangent_parts(logits * walk.grad_scale, queries, accurate=False)
        logits = mosaic.unscaled_part(*parts)
    multiplier = algebra.drawn(coords, coords.q_pos, coords.k_pos)
    if multiplier is not None:
        exponentials, weights = exponentials * multiplier, weights * multiplier
    if one_part:
        # The fused launch stages them for dV's product (bf16 alone, `MosaicBackward.legal`).
        return algebra.value_weights(exponentials, weights, values, multiplier is not None), logits, pieces
    return algebra.value_parts(weights, values), logits, pieces


def _staged_logits(walk: _Backward, stage: tuple, q_slot, part: tuple):
    """A step's logits' queries, the slot `q_slot`'s taken by the call's power, staged in `stage` (its ref,
    its written and read turns, the consumer's index): the first consumer stages the whole slot (a share of
    32 of its 64 rows takes no warpgroup-MMA tile to load and store), once every consumer has read the last
    step's (`read`, which each arrives at past its product and once before its walk, and waits for once
    past it), and every consumer waits for it (`written`); the consumer's share of it, `part`'s rows."""
    ref, written, read, index = stage
    family, consumers = walk.program.family, walk.consumers
    family.turn(read, consumers, arrive=False)

    @pl.when(index == 0)
    def _():
        family.staged(by_power(family.tile_of(q_slot), walk.spec.prescale), ref)

    family.turn(written, consumers)
    first, count = part
    return ref if count == ref.shape[0] else ref.at[pl.ds(first, count)]


def _query_first_grad(family, kinds) -> bool:
    # TILE and BAND share one output stage. Keep its keys-first geometry when a band also writes it.
    return family.copies_tiled_rows and Kind.TILE in kinds and Kind.BAND not in kinds


def _tiles_stored(family: mosaic.Family, refs, stage, place: tuple, k_first, index, first, pieces, *,
                  query_first: bool) -> None:
    """Store each `[bk, rows]` gradient tile once, at its program's keys and live query rows. A TPU
    dense side with a query-major bank transposes the tile into its single VMEM stage. Bands are stored
    keys-first at their queries' band-relative column. Unvisited entries retain the bank's zeros: a
    sole writer stores rather than adds (an A100 red.add.f32 flushed subnormal entries)."""
    row, head = place
    tiles, bands = refs
    tiles, bands = iter(tiles), iter(bands)
    for kind, piece in pieces:
        assert stage is not None
        rows = pl.ds(first, piece.shape[1])
        if kind is Kind.TILE:
            keys = pl.ds(k_first, piece.shape[0])
            ref = next(tiles)
            if query_first:
                family.stored((piece.T,), (ref.at[row, head, rows, keys],), smem=stage.at[index])
            else:
                family.stored((piece,), (ref.at[row, head, keys, rows],), smem=stage.at[index])
            continue
        ref, origins = next(bands)
        origin_row, _ = shared_place(origins.shape, row, 0)
        origin = family.scalar_of(origins.at[origin_row, 0, pl.ds(first, 1)])
        column, inside = band.band_column(origin, k_first, piece.shape[0], ref.shape[-2])

        @pl.when(inside)
        def _(ref=ref, piece=piece, column=column, rows=rows):
            view = ref.at[row, head, pl.ds(column, piece.shape[0]), rows]
            family.stored((piece,), (view,), smem=stage.at[index])


def _dkv_stored(family: mosaic.Family, sums: tuple, views: tuple, stages: tuple, *, index) -> None:
    """A dK/dV consumer's dK and dV of its own keys to their `views`, and its key gradients' sums written to
    theirs, the program's row's and head's (one writer each: an A100's `red.add.f32` into their zeros flushed
    a subnormal sum), through its `stages` (dK's output stage, dV's, the key gradients')."""
    out_smem, dv_smem, rows_smem = stages
    dk, dv, *key_sums = sums
    dk_view, dv_view, *key_views = views
    dk_stage = out_smem.at[index, pl.ds(0, dk.shape[0])]
    if dv_smem is out_smem:
        family.stored((dk, dv), (dk_view, dv_view), smem=dk_stage)
    else:
        family.stored((dk,), (dk_view,), smem=dk_stage)
        family.stored((dv,), (dv_view,), smem=dv_smem.at[index])
    rows_stage = None if rows_smem is None else rows_smem.at[index]
    for key_sum, key_view in zip(key_sums, key_views, strict=True):
        # Each key gradient, the walk's row sums, written to its row's and head's `[B, H, Kp]`.
        family.stored((family.as_row(key_sum),), (key_view,), smem=rows_stage)


def _graded(kinds: tuple, shares: tuple, shape: tuple, keys_padded: int, params: tuple, *, query_first: bool
            ) -> tuple[list[Kind], list[tuple], tuple[tuple[int, ...], ...]]:
    """Hook gradient kinds written by `shares` (`DKV_GRADS`; empty for later column shares), their per-head
    buffer shapes (preserving each row's scale for `template.hook_gradient`), and equal-shape groups
    (`stacked.groups`) for queries of `shape` `[B, Q, H, D]`."""
    graded = [kind for kind in kinds if kind in DKV_GRADS] if shares[0][0] == 0 else []
    columns = iter(param.shape[-1] for param, kind in zip(params, kinds, strict=True)
                   if kind is Kind.BAND and graded)
    tile = (shape[1], keys_padded) if query_first else (keys_padded, shape[1])
    buffers = [(shape[0], shape[2], keys_padded) if kind == Kind.KEY
               else (shape[0], shape[2], next(columns), shape[1]) if kind is Kind.BAND
               else (shape[0], shape[2], *tile) for kind in graded]
    return graded, buffers, stacked.groups(buffers)


def _dkv_refs(refs, treedef, leaves: int, graded: list[Kind], groups: tuple, *, widths: bool, split: bool,
              fused: bool, after: bool, vectors: bool) -> tuple:
    """Unpack the dK/dV program's refs by role: inputs, unflattened spans/params, `(dq, dk, dv)` outputs,
    scoped allocations (`k_smem, v_smem, dk_stage, dv_stage, rows_stage, *rest`), and grouped hook grads."""
    inputs, refs = refs[:9], refs[9:]
    unflattened, refs = treedef.unflatten(refs[:leaves]), refs[leaves:]
    dq_ref, refs = (refs[0], refs[1:]) if fused else (None, refs)
    grad_refs, refs = refs[:len(groups)], refs[len(groups):]
    views = stacked.views(grad_refs, groups)
    dk_ref, dv_ref, *refs = refs
    keyed = tuple([ref for ref, kind in zip(views, graded, strict=True) if kind == wanted]
                  for wanted in DKV_GRADS)
    keys, values, rest = refs[0], refs[1], refs[2:]
    if split or after:
        held = (keys, values, None, None, None, *rest)
    else:
        count = (1 if widths else 2) + vectors
        held = (keys, values, *_output_stages(rest[:count], widths=widths, vectors=vectors), *rest[count:])
    return inputs, unflattened, (dq_ref, dk_ref, dv_ref), held, keyed


def _shared_views(family: mosaic.Family, outputs, grad_refs, graded: list[Kind], block_k: int) -> tuple:
    """dK's and dV's views (`outputs`, the dK/dV launch's) and each key gradient's (`grad_refs`, the program's
    row's and head's, `_graded`) at the program's key block, the one its consumers share
    (`split_queries`)."""
    dk_ref, dv_ref = outputs
    row, head = family.program_index("batch"), family.program_index("heads")
    keys = pl.ds(family.program_index("k_tiles") * block_k, block_k)
    key_views = [ref.at[row, head, keys]
                 for ref, kind in zip(grad_refs, graded, strict=True) if kind == Kind.KEY]
    return dk_ref.at[row, keys, head], dv_ref.at[row, keys, head], *key_views


def _summed_allocations(family: mosaic.Family, shape: tuple[int, ...], consumers: int) -> tuple:
    """The output stage and cross-consumer reduction scratch (`across.summing`) scoped for one summed
    output in `_summed_stored`, shared with resource planning (`_dkv_summed_allocations`)."""
    return family.staged_memory(shape, jnp.float32), across.summing(shape, consumers)


def _dkv_summed_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, *,
                            columns: int = 1, key_grads: int = 0) -> tuple:
    """Each post-walk scope opened by `_summed_stored` when `split_queries(family)` holds: one per output
    (`dK`, `dV`, and any `Kind.KEY` gradient), sharing `_summed_allocations` with emission."""
    if not split_queries(family):
        return ()
    block_k = config.block_k
    shapes = [(block_k, width // columns), (block_k, value_width // columns),
              *((block_k,) for _ in range(key_grads))]
    return tuple(_summed_allocations(family, shape, config.consumers) for shape in shapes)


def _dkv_sibling_scope(scope: resources.Scope, siblings: tuple) -> resources.Scope:
    """Budget post-walk `_summed_stored` scopes as sibling maxima of `scope`'s whole walk allocation."""
    if not siblings:
        return scope
    return dataclasses.replace(scope, program=(), walks=((scope.program, *scope.walks), *siblings))


def _summed_stored(family: mosaic.Family, sums: tuple, views: tuple, consumers: int) -> None:
    """The sums of the `consumers` sharing a key block (each over its share of the queries) added in a fixed
    order and stored once to their `views` (`across.summed_across`), dK's and dV's and the key gradients'
    (the program's row's and head's, one writer each), each in a
    scope after the walk's, whose shared memory it reuses (`across.summing`): wait for the walk's pending
    tile-gradient stores to finish reading their stage before reusing shared memory."""
    family.store_wait(0)
    for place, (value, view) in enumerate(zip(sums, views, strict=True)):
        def written(summed, stage, view=view, place=place):
            family.stored((summed if place < 2 else family.as_row(summed),), (view,), smem=stage)

        def total(stage, value=value, written=written, **scratch):
            across.summed_across(value, scratch, lax.axis_index("wg"), consumers,
                                 lambda summed: written(summed, stage))

        stage, scratch = _summed_allocations(family, value.shape, consumers)
        swizzling.run_scoped(total, stage, **scratch, collective_axes="wg")


def _output_stages(refs, *, widths: bool, vectors: bool) -> tuple:
    """dK's output stage, dV's (dK's where the head `widths` agree) and the key gradients' from the first of
    `refs` (`_dkv_allocations`' outputs)."""
    dk_stage = refs[0]
    dv_stage = refs[0] if widths else refs[1]
    rows_stage = refs[1 if widths else 2] if vectors else None
    return dk_stage, dv_stage, rows_stage


def _keys_last(arrays, kinds, *, transpose_kinds=TILED) -> tuple[jax.Array, ...]:
    """Swap the two matrix axes for entries physically stored keys first."""
    return tuple(jnp.swapaxes(array, -1, -2) if kind in transpose_kinds else array
                 for array, kind in zip(arrays, kinds, strict=True))


def _dkv_kernel(walk: _Backward, entry, query, key, value, dout, shares: tuple, name: str):
    """The dK/dV program `entry`'s launch (`Family.kernel`) over `query` `[B, Qp, H, D]` and `key` and
    `value` `[B, Kp, Hk, D]`: dK and dV `[B, Kp, H, D]` fp32 out, each its share's columns (`shares`), the
    hook's key and tile gradients added into refs of their own (`_dkv_launched`), and a fused walk's dQ; a
    program a query head's key block a consumer, or one its consumers share (`holders`)."""
    batch, queries, heads, width = query.shape
    keys_padded, value_width = key.shape[1], value.shape[-1]
    family, consumers, tiles = walk.program.family, walk.consumers, walk.program.tiles
    # Each a query head's (`outputs.Output`): the query's batch rows and heads, the key's padded keys, a share
    # of the columns.
    rows, keys, heads_of = outputs.axis(query, 0), outputs.axis(key, 1), outputs.axis(query, 2)
    dkv_shape = (rows, heads_of, keys) if head_first(family, jnp.float32) else (rows, keys, heads_of)
    dk, dv = (outputs.output(jnp.float32, *dkv_shape, column_share(array, share))
              for array, (_, share) in zip((key, value), shares, strict=True))
    grid, grid_names = launch_grid(family, heads, batch,
                                   keys_padded // (holders(family, consumers) * tiles.block_k), "k_tiles",
                                   causal=walk.spec.form == "causal")
    return family.kernel(
        entry, out_type=(dk, dv),
        grid=grid,
        grid_names=grid_names, consumers=consumers, interpret=walk.interpret,
        approx_math=walk.approx_math,
        name=name,
        reducing_warpgroups=reducing(family, consumers, walk.reduces),
        registers=walk.registers(dq=False),
        # Its walk's statement, its work and bytes its emission's (`stated`); the model's products it owns
        # (`modelled`): its shares of dK's and dV's, dP's in the first share's and dQ's where it adds it.
        cost=stated(walk.spec, batch, heads,
                    tile_walk=TileWalk((queries, keys_padded), (tiles.block_q, tiles.block_k),
                                       holders(family, consumers), keyed=True,
                                       common=family.feeds_itself or tiles.staged_logits)),
        model_flops=modelled(walk.spec, batch, heads, walk.spec.queries or queries,
                             (width if walk.fused else 0) + shares[0][1] + shares[1][1]
                             + (value_width if shares[0][0] == 0 else 0)))


def _dkv_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                score_params: tuple, drop: Dropout | None, scaled: jax.Array, *, walk: _Backward
                ) -> tuple[jax.Array, ...]:
    """`_dkv_columns`' launch of each of the config's `columns`, its share of dK's and dV's columns (the
    score hook's key and tile gradients the first's), dK and dV joined along their widths; `scaled` the
    queries taken by the call's power, its logits' (`_dkv_step`)."""
    columns = walk.program.tiles.columns
    width, value_width = query.shape[-1] // columns, value.shape[-1] // columns
    name = "attention_dkv_fused" if walk.fused else "attention_dkv"
    launched: list[tuple[jax.Array, ...]] = [
        _dkv_columns(query, key, value, dout, peak, total, anchor, delta, key_index, spans, score_params,
                     drop, scaled, walk=walk,
                     shares=((column * width, width), (column * value_width, value_width)),
                     name=name + ("" if columns == 1 else f"_columns{column}"))
        for column in range(columns)]
    if columns == 1:
        return launched[0]
    dk, dv = (jnp.concatenate([out[place] for out in launched], axis=-1) for place in (0, 1))
    return dk, dv, *launched[0][2:]


def _keys_stored(family: mosaic.Family, sums: tuple, views: tuple, stages: tuple, after: Callable | None, *,
                 index, widths: bool) -> None:
    """A consumer's dK, dV and key gradients `sums` stored to their `views` (`_dkv_stored`) through the
    program's `stages`, or through those a scope `after` the walks holds (`stages_after_walks`, dK's and dV's
    one where the head `widths` agree, `_output_stages`)."""
    stored = functools.partial(_dkv_stored, family, sums, views, index=index)
    if after is None:
        stored(stages)
    else:
        after(lambda *scoped: stored(_output_stages(scoped, widths=widths, vectors=family.stages_vectors)))


@tuning.lowered_once(("walk", "shares", "name"))
def _dkv_columns(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                 score_params: tuple, drop: Dropout | None, scaled: jax.Array, *, walk: _Backward,
                 shares: tuple, name: str) -> tuple[jax.Array, ...]:
    """Keys-first dK/dV launch over column `shares`: each consumer holds its `block_k` keys resident and
    walks reading query tiles (`_dkv_step`), returning fp32 dK/dV `[B, Kp, H, D]` plus key/tile hook
    gradients in `DKV_GRADS` order (written by the first column share only)."""
    _, queries, heads, width = query.shape
    kv_heads, value_width = key.shape[2], value.shape[-1]
    program, consumers, kinds, family = walk.program, walk.consumers, walk.kinds, walk.program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    split, placing = split_queries(family), family.places_on_role
    pair, count = holders(family, consumers) * block_k, block_q // consumers if split else block_q
    q_steps, stages = queries // block_q, min(program.tiles.stages, queries // block_q)
    query_first = _query_first_grad(family, kinds)
    graded, buffers, groups = _graded(kinds, shares, query.shape, key.shape[1], score_params,
                                      query_first=query_first)
    scaled_in = None if program.tiles.staged_logits else head_layout(family, scaled)
    stored = _keys_last(score_params, kinds, transpose_kinds=keys_first_sides(family))
    leaves, treedef = jax.tree.flatten((spans, stored, drop, scaled_in))
    tiled = any(kind in TILED for kind in graded)

    def body(*refs, streams, after=None):
        inputs, unflattened, outputs, held, (key_refs, tile_refs, band_refs) = _dkv_refs(
            refs, treedef, len(leaves), graded, groups, widths=value_width == width, split=split,
            fused=walk.fused, after=after is not None, vectors=family.stages_vectors)
        spans_of, score_refs, drop_of, l_ref = unflattened
        # Each band's gradient ref beside its origins, what its tiles' columns are read by; none where the
        # program writes no hook gradient (a later share's).
        band_origins = [origins for origins, kind in zip(band_paired(score_refs, kinds), kinds, strict=True)
                        if kind is Kind.BAND]
        banded = tuple(zip(band_refs, band_origins, strict=True)) if band_refs else ()
        dq_ref, dk_ref, dv_ref = outputs
        q_ref, k_ref, v_ref, do_ref, *stat_refs = inputs
        k_smem, v_smem, out_smem, dv_smem, rows_smem, k_loaded, v_loaded, *rest = held
        relay, tile_stage, fused_stages, logits_stages = _held_stages(
            rest, relayed=bool(family.relay_shape(block_k, count)), tiled=tiled,
            fused=(4 if placing else 2) if walk.fused else 0)
        row, head = family.program_index("batch"), family.program_index("heads")
        named = {"queries": q_ref, "douts": do_ref, **({} if l_ref is None else {"logits": l_ref})}
        views, streams = _query_streams(family, streams, named, (score_refs, kinds), row, head, heads=heads)
        pair_first = family.program_index("k_tiles") * pair
        streamed = _streamed([program.readers(pair_first + index * block_k, q_steps, spans_of, row)[:2]
                              for index in range(holders(family, consumers))])
        def rows_of(q_first, rows: int) -> tuple:
            return tuple(functools.partial(family.columns_of, ref.at[row, head, pl.ds(q_first, rows)])
                         for ref in stat_refs)
        ring = _PlacedDq(walk, dq_ref, tuple(fused_stages), (row, head)) if placing and walk.fused else None
        def consumer(index):
            holder = 0 if split or placing else index
            k_first = pair_first + holder * block_k
            # Shared between the consumers (`split_queries`, a placed walk's): the first loads them.
            _query_tile_loaded(family, (k_ref, v_ref), (k_smem, v_smem), (k_loaded, v_loaded),
                               (row, lax.div(head, heads // kv_heads)), k_first, holder,
                               issued=index == 0 if split or placing else True)
            # Consumers that meet each step walk every streamed step in step, each masking the queries its own
            # keys do not see: a staged logits tile (one consumer writes it, every one reads it) takes them
            # all.
            lo, hi = (streamed if program.tiles.staged_logits
                      else program.readers(k_first, q_steps, spans_of, row)[:2])
            part = (index * count, count) if split else (0, block_q)
            stage = (*logits_stages, index) if logits_stages else None
            if stage is not None:
                family.turn(stage[2], consumers, wait=False)
            step = _consumer_step(_relayed(walk, relay, index), (row, head), k_first, index, holder, part,
                                  stage, shares, query_first=query_first,
                                  refs=((tile_refs, banded), tile_stage, spans_of, drop_of, score_refs,
                                        k_smem, v_smem, dq_ref, fused_stages),
                                  statistics=rows_of)
            # Each consumer's walk over the key block's readers (`Family.walk_own`).
            run = program.whole_run(k_first, q_steps, spans_of)
            key_sums, (dk, dv) = family.walk_own(
                streams, views, (lo, hi), streamed, index,
                lambda streams, lo, hi, counted: family.walk(
                    streams, program.segmented(step, run, lo, hi),
                    tuple(family.zeros((block_k,)) for _ in key_refs),
                    tuple((block_k, share) for _, share in shares), walk.interpret, first=counted))
            if ring is not None:
                ring.drained(lo, hi, index)
            if stage is not None:
                # The read turn's last phase, past the walk's last product, observed.
                family.turn(stage[2], consumers, arrive=False)
            if split or (placing and index):
                return (dk, dv, *key_sums) if split else None
            span = pl.ds(k_first, block_k)
            outs = tuple(ref.at[head_slice(family, row, head, span, ref.dtype, width=val.shape[1])]
                         for ref, val in ((dk_ref, dk), (dv_ref, dv)))
            key_views = tuple(ref.at[row, head, span] for ref in key_refs)
            _keys_stored(family, (dk, dv, *key_sums), (*outs, *key_views),
                         (out_smem, dv_smem, rows_smem), after, index=index, widths=value_width == width)
            return None
        reached = functools.partial(program.readers, pair_first, q_steps, spans_of, row)
        return scheduled_roles(family, consumers, consumer, functools.partial(
            family.stream, streams, views, *streamed), functools.partial(
            _keys_first_issued, walk, streams, reached, first=streamed[0],
            resident=(k_smem, v_smem, k_loaded, v_loaded), staged=fused_stages, shares=shares),
            reducer=None if ring is None else lambda role: ring.reduced(*reached()[:2], role))

    scoped, rings, after = _dkv_allocations(family, program.tiles, width, value_width, query.dtype,
                                            stages=stages, columns=program.tiles.columns, tiled=tiled,
                                            params=param_types(map(Side, score_params, kinds)))
    products = placed_scratch(family, block_q, query.dtype, dq_halves(width) if walk.fused else (),
                              tuple(share for _, share in shares))
    def entry(*refs):
        summed = family.scoped(functools.partial(body, *refs), *scoped, streams=rings,
                               after_walks=tuple(after), **products)
        if summed is not None:
            first = 9 + len(leaves) + walk.fused
            grads = stacked.views(refs[first:first + len(groups)], groups)
            outputs = refs[first + len(groups):first + len(groups) + 2]
            _summed_stored(family, summed, _shared_views(family, outputs, grads, graded, block_k), consumers)
    dq_shape = (query.shape[0], queries, heads, width)
    launch = _dkv_kernel(walk, entry, query, key, value, dout, shares, name)
    query, key, value, dout = (head_layout(family, arr) for arr in (query, key, value, dout))
    inputs = (query, key, value, dout, peak, total, anchor, delta, key_index, *leaves)
    grads = _dkv_launched(walk, launch, inputs, graded, buffers, groups, dq_shape=dq_shape,
                          query_first=query_first)
    swapped = 3 if walk.fused else 2
    return (*(head_unlayout(family, grad, heads) for grad in grads[:swapped]), *grads[swapped:])


def _held_stages(rest: list, *, relayed: bool, tiled: bool, fused: int) -> tuple:
    """A dK/dV program's stages past its resident blocks and output stages, as `_dkv_allocations` lays them:
    its consumers' relay tiles where `relayed` and its tile gradients' stage where `tiled` (the last), a
    fused launch's `fused` stages and barriers (its placed walk's dQ ring, `_PlacedDq`), then its logits'."""
    relay, rest = (rest[-1:], rest[:-1]) if relayed else ([], rest)
    tile_stage, rest = (rest[-1], rest[:-1]) if tiled else (None, rest)
    return relay, tile_stage, rest[:fused], rest[fused:]


def _keys_first_issued(walk: _Backward, streams, reached: Callable, walked: placed.Tcgen05Walked, *, first,
                       resident: tuple, staged, shares: tuple) -> None:
    """A walk's issuer where it is placed keys first (`placed.Tcgen05Walked.issuing`): its products
    (`KEYS_FIRST`, a fused walk's dQ too, `FUSED_DQ`) over the key block's readers (`reached()`'s first
    two, formed in the issuer's role), a step ahead of the compute warpgroups that read them, its resident
    keys and values (`resident`, their tiles and their loads' barriers) their lefts once in, a fused walk's
    `staged` score cotangents, dK's and dV's `shares` of their columns."""
    k_smem, v_smem, k_loaded, v_loaded = resident
    lefts = {"keys": k_smem.at[0], "values": v_smem.at[0], **({"staged": staged[0]} if walk.fused else {})}
    walked.issuing(streams, KEYS_FIRST + (FUSED_DQ if walk.fused else ()), *reached()[:2], first=first,
                   lefts=(lefts,), ready=(k_loaded.at[0], v_loaded.at[0]),
                   shares={placed.DK: shares[0], placed.DV: shares[1]})


def _query_streams(family: mosaic.Family, streams, named: dict, score: tuple, row, head, *,
                   heads: int) -> tuple[dict, dict]:
    """A dK/dV program's views of its query streams (`named`'s refs, `_views_of`) beside those of its score
    hook's parameters that ride them (`score`, their refs and kinds: `score_views`, at the program's key
    tile), and its streams opened with them."""
    refs, kinds = score
    views = _views_of(family, named, row, head, heads=heads)
    if riding(family, kinds, "queries"):
        views |= score_views(family, refs, kinds, "queries", row, head, family.program_index("k_tiles"))
    return views, family.opened(streams, views)


def _consumer_step(walk: _Backward, place: tuple, k_first, index: int, holder: int, part: tuple, stage,
                   shares: tuple, *, refs: tuple, statistics, query_first: bool) -> Callable:
    """A dK/dV consumer's step over the keys from `k_first` (`_dkv_step`, or `_placed_step` when products
    are placed on a role), binding coordinates, hook parameters, tile gradient stores, resident K/V, and
    fused dQ adds."""
    tile_refs, tile_stage, spans_of, drop_of, score_refs, k_smem, v_smem, dq_ref, fused_stages = refs
    family = walk.program.family
    row, head = place
    if family.places_on_role:
        coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first, keys_first=True,
                                      draw=None)
        added = _PlacedDq(walk, dq_ref, tuple(fused_stages), place) if walk.fused else None
        return functools.partial(_placed_step, walk, statistics, coords_of, added)
    store_tiles = functools.partial(_tiles_stored, family, tile_refs, tile_stage, place, k_first, index,
                                    query_first=query_first)
    coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first, keys_first=True,
                                  draw=None if drop_of is None else drop_of.draw(row, head))
    # The key block's parameters held across the walk, read once (`held_params`), each query tile's of the
    # queries' stream its step's, the consumer's queries of the slot (`_score_params`).
    block_k = walk.program.tiles.block_k
    params_of = functools.partial(
        _score_params, family, score_refs, walk.kinds, row, head, k_first=k_first, keys_first=True,
        held=held_params(family, score_refs, walk.kinds, row, head, k_first, block_k, along="queries"),
        streamed=riding(family, walk.kinds, "queries"), at=(0, part[0]))
    def _adds(part, q_first):
        staged, out_stage = fused_stages
        family.staged(part, staged.at[index])
        held = k_smem.at[holder]
        _dq_added(walk, dq_ref, out_stage, place, index, q_first,
                  family.product(staged.at[index].transpose((1, 0)), held,
                                 (part.shape[1], held.shape[-1])))

    return functools.partial(_dkv_step, walk, (k_smem.at[holder], v_smem.at[holder]), statistics, coords_of,
                             params_of, store_tiles, shares, part, stage, _adds if walk.fused else None)


def _dkv_launched(walk: _Backward, launch, operands: tuple, graded: list[Kind], buffers: list,
                  groups: tuple, *, dq_shape: tuple[int, int, int, int], query_first: bool
                  ) -> tuple[jax.Array, ...]:
    """The dK/dV launch `launch` over `operands`: dK, dV and the hook's key and tile gradients in kind order,
    each into zeros at the call's batch rows and heads (`buffers`, `_graded`) whatever rows its
    parameter shares. A tile is stored by the program that reads its place, without a cross-head sum; the
    shared rows are summed after, each at its own scale (`template.hook_gradient`), rather than summing
    entries at different `value_shift` powers of two in the kernel; a fused one's dQ is added into zeros
    first, one copy or each consumer's own interpreted (`Family.added`). Gradients of one shape (`groups`)
    share one stacked ref (`stacked.zeros`)."""
    grads = stacked.zeros(buffers, groups, *operands[:4])
    if not walk.fused:
        dk, dv = launch(*operands, *grads)
        sides = stacked.read(grads, groups)
        if not query_first:
            sides = _keys_last(sides, graded)
        return dk, dv, *sides
    batch, queries, heads, width = dq_shape
    copies = walk.consumers if walk.interpret else 1
    dq_axes = head_slice(walk.program.family, batch, heads, queries, jnp.float32)
    dq = jax.new_ref(launches.filled((copies, *dq_axes, width), jnp.float32, *operands[:4]))
    dk, dv = launch(*operands, dq, *grads)
    return stacked.added(dq), dk, dv
