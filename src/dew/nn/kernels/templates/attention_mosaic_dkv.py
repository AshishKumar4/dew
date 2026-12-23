"""Mosaic GPU/TPU keys-first dK/dV launch (and fused keys-first dQ/dK/dV launch)."""

import dataclasses
import functools
from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.templates import (
    across,
    attention_algebra as algebra,
    attention_gradient as gradient,
    band,
    handoffs,
    mosaic,
    mosaic_sm100,
    outputs,
    placed,
    refusals,
    resources,
    rings,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import DKV_GRADS, TILED, Dropout, Kind, by_power, shared_place
from dew.nn.kernels.templates.attention_mosaic_program import (
    STATISTICS,
    BackwardTiles,
    TileWalk,
    _coords,
    _padded,
    _Spans,
    _streamed,
    _views_of,
    _width,
    band_paired,
    bundle_of,
    column_share,
    dq_joined,
    head_first,
    head_layout,
    head_slice,
    head_unlayout,
    held_params,
    held_walked,
    holders,
    indexed_views,
    issued_into,
    keys_first_sides,
    launch_scope,
    param_types,
    placed_scratch,
    reducing,
    riding,
    scheduled_roles,
    score_streams,
    score_views,
    split_queries,
    stages_after_walks,
    transposed_swizzles,
    walk_held,
)
from dew.nn.kernels.templates.attention_mosaic_scores import (
    KEY_ROWS,
    RotarySpec,
    _Backward,
    _dq_added,
    _query_tile_loaded,
    _relay_tiles,
    _relayed,
    _score_cotangents,
    _score_params,
    _score_weights,
    _scores,
    _splits_scores,
    apply_paired_dq_rotary,
    batch_head,
    column_launches,
    k_working_bytes,
    launch_grid,
    rotary_register_chunk,
    rotary_stage_columns,
    rotary_stored,
    walk_streams,
)
from dew.nn.kernels.templates.hooks import Side


def dkv_output_dtype(family: mosaic.Family, key_dtype, value_dtype, *, sole_writer: bool,
                     rounded: bool, accurate: bool) -> tuple[jnp.dtype, jnp.dtype]:
    """Direct `bf16` dK/dV outputs when one CTA owns each key head (`sole_writer`) on a placed fast
    rounded launch with sub-tiled output staging, avoiding standalone f32->bf16 conversion fusions."""
    if (sole_writer and rounded and not accurate and family.places_on_role
            and not _stores_whole(family)
            and jnp.dtype(key_dtype) == jnp.dtype(jnp.bfloat16)
            and jnp.dtype(value_dtype) == jnp.dtype(jnp.bfloat16)):
        return jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.bfloat16)
    return jnp.dtype(jnp.float32), jnp.dtype(jnp.float32)


def _dkv_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                     stages: int, columns: int = 1, tiled: bool = False, params: tuple = (),
                     logits: bool = True, dq_columns: int | None = None,
                     stats: "_StatisticsLayout",
                     out_dtypes: tuple[jnp.dtype, jnp.dtype] = (jnp.dtype(jnp.float32),
                                                                jnp.dtype(jnp.float32)),
                     key_rotary: RotarySpec | None = None
                     ) -> tuple[list, dict, list]:
    """Scoped shared-memory, stream, and post-walk allocations for `_dkv_launch`; `logits`, whether its walk
    streams its logits' queries beside its queries (`_Backward.streams_logits`); `stats`, the walk's
    statistics layout (`_statistics_layout`, derived once per family at the pricing/launch entry);
    `dq_columns`, a fused launch's dQ stage's columns (`fused_dq_columns`, its whole width where None)."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    split = split_queries(family)
    dk_dtype, dv_dtype = out_dtypes
    # A family placing its products on a role keys first (`placed.KEYS`) holds one key block its compute
    # warpgroups walk in turn, each a whole slot of queries a step.
    holders, rows = ((1, block_q // consumers) if split else (1, block_q) if family.places_on_role
                     else (consumers, block_q))
    swizzle = swizzling.swizzle_for(dtype, rows, width, value_width) if split else None
    # Each holder's output stages, where it stores its own sums: the consumers sharing a key block store
    # theirs summed once, in a scope of their own after the walk's (`_summed_stored`).
    # A family placing its products on a role reads its sums out of tensor memory a stage's columns at a time
    # (`placed.Tcgen05Placed.stored`, CUTLASS's sub-tiled epilogue) so fused walks fit within shared memory.
    # A walk staging its lefts (`placed.Tcgen05PairedKeys64`) stores each sum whole, read whole in its
    # collective layout: its output stage a key block's every column.
    whole = _stores_whole(family)
    # Each copy of a key's gradient its own stage (`key_copies`).
    keyed = any(kind is Kind.KEY for kind, _ in params)
    out_width, value_out = width // columns, value_width // columns
    dq_out_width = stores.staged_columns(out_width, (jnp.float32,)) if family.places_on_role else out_width
    if family.places_on_role and not whole:
        out_width = rotary_stage_columns(key_rotary, out_width, dk_dtype)
        value_out = (out_width if value_width == width and dk_dtype == dv_dtype
                     else stores.staged_columns(value_out, (dv_dtype,)))
    outputs = [] if split else [
        family.staged_memory((holders, block_k if whole else max(block_q, block_k), out_width), dk_dtype),
        *([] if value_width == width and dk_dtype == dv_dtype
          else [family.staged_memory((holders, block_k, value_out), dv_dtype)]),
        *family.vector_stage((holders * (key_copies(family, consumers) if keyed else 1), block_k),
                             jnp.float32)]
    after = outputs if stages_after_walks(family) else []
    resident = (family.staged_memory((holders, block_k, width), dtype, swizzle),
                family.staged_memory((holders, block_k, value_width), dtype, swizzle))
    if whole and outputs and not after:
        # Its output stages, one alias group apart from each other, over its resident keys and values, the
        # other (`plgpu.RefUnion`): its first compute warpgroup stores once the walk's last products, the
        # last to read them, are done (`finished`, `placed.Tcgen05Walked.walk`).
        resident = (plgpu.RefUnion(resident, tuple(outputs)),)
        outputs = []
    scoped = [*resident, *([] if after else outputs), family.load_barriers(holders),
              family.load_barriers(holders)]
    blocks: dict[str, tuple] = {"queries": ((block_q, width), dtype),
                                "douts": ((block_q, value_width), dtype)}
    if config.fused:
        scoped += _fused_dq_allocations(family, consumers, block_k, rows, width if dq_columns is None
                                        else dq_columns, dq_out_width, dtype)
    if config.staged_logits:
        # One slot's queries taken by the power, which the first consumer stages for every consumer's share,
        # and the two turns that order its writes against their products' reads (`_staged_logits`): the
        # logits' product reads that stage transposed, at the swizzle a transposed read takes.
        staged = transposed_swizzles(config, "logits").get("logits", swizzle) if swizzle is None else swizzle
        scoped += [family.staged_memory((block_q, width), dtype, staged), family.schedule(consumers),
                   family.schedule(consumers)]
    elif logits or family.places_on_role:
        # A placed walk's ahead product reads its logits' queries from a stream of their own (`KEYS_FIRST`):
        # the queries by the power, or as the call took them where it takes each score by the power itself
        # (`_Backward.unscaled_logits`, the folded form's).
        blocks["logits"] = ((block_q, width), dtype)
    blocks |= stats.blocks(block_q)
    if family.pairs_product:
        blocks = _paired_blocks(blocks, family.cluster, columns, stats)
    if tiled:
        # A tile's or a band's gradient its walk stores a step at a time, a placed walk's a part of its step
        # at a time (`placed.Tcgen05Walked.step_part`), as its consumer forms it.
        query_first = _query_first_grad(family, tuple(kind for kind, _ in params))
        stored = placed.walked(family).step_part(block_q) if family.places_on_role else rows
        dims = (stored, block_k) if query_first else (block_k, stored)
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
    products = keys_first(family)
    if family.places_on_role:
        # A pass of a launch apart by output streams what its products read (`placed.by_output`:
        # dV's no queries for dK, dK's every other) beside its rows' statistics.
        read = {product.right for product in products}
        blocks = {name: block for name, block in blocks.items() if name in read or stats.owns(name)}
    swizzles = {**swizzles, **dict.fromkeys(hooked, swizzling.UNSWIZZLED),
                **(placed.walked_swizzles(products, dtype, block_q, blocks) if family.places_on_role else {})}
    streams = walk_streams(family, blocks, hooked, stages, consumers, swizzles, products)
    return scoped, streams, after


def _fused_dq_allocations(family: mosaic.Family, consumers: int, block_k: int, rows: int, width: int,
                          out_width: int, dtype) -> list:
    """A fused launch's scoped allocations (`_dkv_step`'s `add_dq`): each consumer's score cotangents staged
    for dQ's product, their transpose its left operand, and its dQ tile's stage for the add; a placed walk's
    a ring of `REDUCED` slots of half a stage's columns each, a barrier a slot for its fill (the compute
    warpgroup's arrival) and one for its free (the reducer's), `_PlacedDq`. A pair's
    (`placed.Tcgen05PairedKeys.dq_issued`) its score cotangents exchanged in place of staged ones
    (`handoffs.PeerBuffers`, a slot a turn: each CTA's half of the step's queries of both key blocks), its
    ring one slot a consumer of its step's whole dQᵀ (`placed.PAIRED_DQ_WIDTH` rows, each CTA's half: a
    pair's 64-row accumulator's registers stored whole, which Mosaic GPU slices no column of; each consumer
    a step in two, which the reducer's add of the last frees), then each CTA's half of the head's columns of
    both key blocks (`placed.PAIR_KEYS`) and a barrier a block for their copies."""
    if not family.places_on_role:
        return [family.staged_memory((consumers, block_k, rows), dtype),
                family.staged_memory((consumers, rows, width), jnp.float32)]
    depth = 1 if family.pairs_product else REDUCED
    signals = [tuple(plgpu.Barrier(num_arrivals=1, num_barriers=depth) for _ in range(consumers))
               for _ in range(2)]
    if not family.pairs_product:
        return [family.staged_memory((consumers, block_k, rows), dtype),
                family.staged_memory((consumers, depth, rows, out_width // depth), jnp.float32), *signals]
    pair = family.cluster
    return [handoffs.PeerBuffers(placed.TURNS, (pair, block_k, rows // pair), dtype).scratch(),
            family.staged_memory((consumers, depth, placed.PAIRED_DQ_WIDTH // pair, rows), jnp.float32),
            *signals, family.staged_memory((pair, block_k, width // pair), dtype), family.load_barriers(pair)]


DQ_STRIP = 64
"""The columns a keys-first fused launch stages its dQ adds in where its whole width's stage does not fit
(`fused_dq_columns`): a 128B-swizzled fp32 stage's widest rows' half."""


def fused_dq_columns(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                     stages: int, limit: int, columns: int = 1, tiled: bool = False, params: tuple = (),
                     logits: bool = True, stats: "_StatisticsLayout", reduces: bool = False,
                     out_dtypes: tuple[jnp.dtype, jnp.dtype] = (jnp.dtype(jnp.float32),
                                                                jnp.dtype(jnp.float32)),
                     key_rotary: RotarySpec | None = None) -> int:
    """The columns a keys-first fused launch's consumers stage their dQ tiles' adds in
    (`_fused_dq_allocations`, `Family.added` adding a tile a strip at a time through a narrower stage): its
    whole width where its walk's scope at it fits `limit` bytes of shared memory, else `DQ_STRIP` (an H100's
    width-128 walk at 128 x 64 stages 247 KB whole, 215 KB in strips of 64). A launch of no fused dQ or a
    role-placed one stages it its own way (`_fused_dq_allocations`)."""
    if not config.fused or family.places_on_role or width <= DQ_STRIP:
        return width
    allocations = _dkv_allocations(family, config, width, value_width, dtype, stages=stages, columns=columns,
                                   tiled=tiled, params=params, logits=logits, dq_columns=width, stats=stats,
                                   out_dtypes=out_dtypes, key_rotary=key_rotary)
    reduced = reducing(family, config.consumers, reduces)
    whole = resources.shared_bytes(family, launch_scope(family, allocations, reduced))
    return width if whole <= limit else DQ_STRIP


def dkv_launches(family: mosaic.Family, tiles: BackwardTiles, width: int, value_width: int, dtype, *,
                 key_grads: int, folded: bool = False, key_rotary: RotarySpec | None = None,
                 **allocated) -> list[tuple]:
    """The dK/dV launches `MosaicBackward._scopes_with_bytes` prices and bounds, each `(False, family, tiles,
    allocations, summed)` (`dkv_allocations` at `allocated`, `_dkv_summed_allocations`): one, or a launch
    apart by output (`BackwardTiles.outputs`) each pass's, its streams what its products read alone."""
    summed = _dkv_summed_allocations(family, tiles, width, value_width, columns=tiles.columns,
                                     key_grads=key_grads)
    return [(False, each, tiles,
             dkv_allocations(each, tiles, width, value_width, dtype,
                             stats=_statistics_layout(each, folded=folded),
                             key_rotary=key_rotary if placed.DK in kept_outputs(each) else None,
                             **allocated),
             summed)
            for each in placed.launch_walks(family, apart=tiles.outputs)]


def dkv_allocations(family: mosaic.Family, config: BackwardTiles, width: int, value_width: int, dtype, *,
                    stages: int, limit: int | None = None, tiled: bool = False, params: tuple = (),
                    logits: bool = True, stats: "_StatisticsLayout", reduces: bool = False,
                    out_dtypes: tuple[jnp.dtype, jnp.dtype] = (jnp.dtype(jnp.float32),
                                                               jnp.dtype(jnp.float32)),
                    key_rotary: RotarySpec | None = None
                    ) -> tuple[list, dict, list]:
    """`_dkv_allocations` at `config`'s column shares and the dQ stage its walk takes within `limit` bytes of
    shared memory (the GPU in effect's block where None, `fused_dq_columns`): the launch's own and its
    pricing's (`MosaicBackward._scopes_with_bytes`)."""
    limit = targets.shared_budget(generation.gpu_target()) if limit is None else limit
    dq_columns = fused_dq_columns(family, config, width, value_width, dtype, stages=stages, limit=limit,
                                  columns=config.columns, tiled=tiled, params=params, logits=logits,
                                  stats=stats, reduces=reduces, out_dtypes=out_dtypes,
                                  key_rotary=key_rotary)
    return _dkv_allocations(family, config, width, value_width, dtype, stages=stages, columns=config.columns,
                            tiled=tiled, params=params, logits=logits, dq_columns=dq_columns, stats=stats,
                            out_dtypes=out_dtypes, key_rotary=key_rotary)


def _exchange_opened(scoped: tuple) -> handoffs.PeerRef:
    """A fused pair's exchanged score cotangents opened (`_fused_dq_allocations`' first: its slots, their
    full and empty barriers and the leader's ready barrier)."""
    slots, *barriers = scoped
    count, *block = slots.shape
    return handoffs.PeerBuffers(count, tuple(block), slots.dtype).opened(slots, *barriers)


def _paired_blocks(blocks: dict, pair: int, columns: int, stats: "_StatisticsLayout") -> dict:
    """The streams of a pair's keys-first walk (`PAIRED_KEYS_FIRST`) from one CTA's `blocks`, a slot each
    CTA's half of the pair's block (`_paired_views`): its ahead products' (`Sᵀ`'s queries by the power,
    `dPᵀ`'s output cotangents) half of a step's rows, the right operand's columns of products over the pair;
    its kept products' (dK's queries, dV's output cotangents, `DOUT_COLUMNS`) half of the launch's share of
    their columns (`columns` shares), the right operand's columns too; and its rows' statistics whole, each
    CTA's (its compute warpgroups read every query's of the step, `_statistics_layout`)."""
    (rows, width), dtype = blocks["queries"]
    (_, value_width), _ = blocks["douts"]
    return {"logits": ((rows // pair, width), dtype), "douts": ((rows // pair, value_width), dtype),
            "queries": ((rows, width // columns // pair), dtype),
            DOUT_COLUMNS: ((rows, value_width // columns // pair), dtype),
            **{name: block for name, block in blocks.items() if stats.owns(name)}}


def _paired_views(views: dict, shares: tuple, stats: "_StatisticsLayout") -> dict:
    """A pair's stream views (`_paired_blocks`), each step the pair's block (`rings.Paired`: twice a slot
    along its axis) from one CTA's `views` (`_views_of`'s, a step a query tile): its ahead products' along
    their rows, its kept products' its launch's column `shares` of the queries and output cotangents along
    their columns; its rows' statistics each CTA's whole (`_paired_blocks`)."""
    (q_first, q_share), (v_first, v_share) = shares

    def along(name: str, axis: int, columns: tuple[int, int] | None = None):
        ref, _ = views[name]
        ref = ref if columns is None else ref.at[:, pl.ds(*columns)]
        return ref, lambda step: rings.Paired((step, 0), axis)

    return {"logits": along("logits", 0), "douts": along("douts", 0),
            "queries": along("queries", 1, (q_first, q_share)),
            DOUT_COLUMNS: along("douts", 1, (v_first, v_share)),
            **{name: view for name, view in views.items() if stats.owns(name)}}


def _stores_whole(family: mosaic.Family) -> bool:
    """Whether a dK/dV walk on `family` stores each of its sums whole, read whole in its collective layout (a
    walk staging its lefts, `placed.Tcgen05PairedKeys64`): its output stage a key block's every column,
    over its resident keys and values (`_dkv_allocations`)."""
    return isinstance(family, placed.Tcgen05Walked) and family.staged_lefts


def _query_tile(tile: Callable | None, index):
    """The query tile a keys-first walk's step `index` reads: its entry of its program's indexed readers
    (`_Program.reader_walk`), else the step's own index."""
    return index if tile is None else tile(index)


def _dkv_step(walk: _Backward, resident: tuple, rows_of, coords_of, params_of, store_tiles, shares, part,
              logits_stage, add_dq, index, slots, carry, accumulators, *, masked: bool = True,
              tile: Callable | None = None):
    """Keys-first dK/dV (and optional fused dQ) consumer step `index`, over its query tile (`tile(index)`
    where the walk is indexed, `_Program.reader_walk`; else `index`)."""
    k_smem, v_smem = resident
    family, tiles, kinds = walk.program.family, walk.program.tiles, walk.kinds
    first_row, count = part
    shape = (tiles.block_k, count)
    dk_acc, dv_acc = accumulators
    q_slot, do_slot = slots["queries"], slots["douts"]
    if logits_stage is not None:
        logits_slot = _staged_logits(walk, logits_stage, q_slot, part)
    else:
        logits_slot = slots["logits"] if walk.streams_logits else q_slot
        logits_slot = logits_slot if count == tiles.block_q else logits_slot.at[pl.ds(first_row, count)]
    if count != tiles.block_q:
        q_slot, do_slot = q_slot.at[pl.ds(first_row, count)], do_slot.at[pl.ds(first_row, count)]
    q_first = _query_tile(tile, index) * tiles.block_q + first_row
    # The logits from the queries taken by the call's power, matching the forward's `(Q 2^p) Kᵀ` bit for bit
    # without overflowing fp32 or underflowing bf16 keys: either its own stream, or staged per step from the
    # call's queries (`BackwardTiles.staged_logits`). dK uses the unscaled queries.
    read = walk.places_read(masked=masked)
    fused = add_dq is not None
    coords = coords_of(q_first, shape=shape, read=read)
    rows = rows_of(q_first, count, slots)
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
        cotangents = _score_cotangents(coords, weights, dp, rows[2], rows[3], seen, folded=walk.folded)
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
    """Column-slice widths (at most 128 each) for placed fused dQ accumulators."""
    return tuple(min(128, width - first) for first in range(0, width, 128))


FUSED_DQ = (mosaic.Product("keys", placed.DQ, "staged"),)

PAIRED_FUSED_DQ = (mosaic.Product(placed.EXCHANGED, placed.DQ, placed.PAIR_KEYS),)
"""A fused pair's dQᵀ `= Kᵀ dSᵀ` (`placed.Tcgen05PairedKeys.dq_issued`): its left each CTA's half of both
blocks' keys' columns, its right the exchanged score cotangents."""


class ReaderBudget(NamedTuple):
    """A fused placed launch's dQ reader's budget (`dq_reader_budget`): the registers a thread of it needs,
    its weight beside a compute warpgroup's stepped share (`dq_joined`), and its lowered warpgroup's
    registers (`scheduled_roles`, `_Backward.kernel`'s `producer`)."""

    registers: int
    weight: float
    floor: int


def dq_reader_budget(family: mosaic.Family, consumers: int, step: int, width: int,
                     reader: int | None = None, lowered: int | None = None) -> ReaderBudget:
    """The dQ reader's share of a fused placed launch's registers where its roles move them (setmaxnreg,
    `resources.moves_registers`): its own (`dq_reader_registers`, or `reader` where certification climbed
    to it, `BackwardTiles.reader`); the lowered warpgroup an even share of the rest with the compute
    warpgroups but at most the entry share, which it launches with (or `lowered` where certification raised
    it, `BackwardTiles.lowered`); the compute warpgroups what is left. Each moves one way from the entry
    share to its own (`handoffs.Schedule.run`): the reader's weight beside a compute warpgroup's exact
    share, so its split (`resources.role_registers`) gives the reader its own, and what the compute
    warpgroups leave past `resources.raise_ceiling`."""
    granule = resources.facts().raises().step
    reader = dq_reader_registers(family, step, width) if reader is None else reader
    warpgroups = consumers + len(dq_joined(reads=True)) + 1
    pool = resources.entry_registers(warpgroups) * warpgroups
    even = (pool - reader) // (consumers + 1) // granule * granule
    floor = min(even, pool // warpgroups) if lowered is None else lowered
    return ReaderBudget(reader, reader * consumers / (pool - reader - floor), floor)


def dq_reader_registers(family: mosaic.Family, step: int, width: int) -> int:
    """The dQ reader's registers a thread its derivation starts from (`dq_reader_budget`): twice the widest
    accumulator of dQ it reads at once (`dq_read`: the block and its stage's copy) and a setmaxnreg step
    for its ring's addresses."""
    rows = placed.PAIRED_DQ_WIDTH // family.cluster if family.pairs_product else step
    block = rows * max(dq_widths(family, width, step)) // resources.THREADS
    return 2 * block + resources.facts().raises().step


def dq_reader_planned(config: BackwardTiles, query, target: targets.GpuTarget) -> tuple[tuple, int | None]:
    """A fused placed walk's dQ reader warpgroup as its one launch, the dK/dV walk's (`BackwardTiles.dkv`),
    runs it (`_reader_sized`): its joined role at its budget's weight and need (`dq_reader_budget`,
    `dq_joined`) and its lowered warpgroup's registers, which its admission, occupancy and pricing read
    (`MosaicBackward.planned_roles`, `_launch_models`); none where certification took no reader
    (`BackwardTiles.reader` 0, `dq_reader_rungs`) or the launch reads its dQ in its compute warpgroups."""
    family = bundle_of(config.dkv, query.dtype, target=target)
    if not (config.fused and family.places_on_role and config.reader != 0):
        return (), None
    tiles = config.dkv
    width = _width(query.shape[-1], family, query.dtype)
    budget = dq_reader_budget(family, tiles.consumers, tiles.block_q, width, config.reader, config.lowered)
    return dq_joined(reads=True, weight=budget.weight, registers=budget.registers), budget.floor


def dq_reader_rungs(config: BackwardTiles, query, target: targets.GpuTarget) -> Iterator[BackwardTiles]:
    """A fused placed walk's refused `config`'s dQ reader and lowered warpgroup budgets
    (`BackwardTiles.reader`, `.lowered`) past those it took (`dq_reader_budget`'s): its compute warpgroups'
    share held, a setmaxnreg step at a time moved from its reader to its lowered warpgroup, whose warps' need
    the assembler alone knows (cuda13's fused pair at width 128 holds its issuer at 152 a thread, jaxlib's at
    128), up to a compute warpgroup's share and down to the block of dQ the reader reads at once and a step
    (`dq_reader_registers`'s least); then none (`BackwardTiles.reader` 0), its compute warpgroups reading
    their own dQ. None for a launch without a reader."""
    if not (joined := dq_reader_planned(config, query, target)[0]):
        return
    tiles, family = config.dkv, bundle_of(config.dkv, query.dtype, target=target)
    step, consumers = resources.facts().raises().step, tiles.consumers
    width = _width(query.shape[-1], family, query.dtype)
    start = dq_reader_registers(family, tiles.block_q, width)
    budget = dq_reader_budget(family, consumers, tiles.block_q, width, config.reader, config.lowered)
    # What the refused launch's roles were moved to.
    held, *_, reader, lowered = resources.role_registers((*(1,) * consumers, budget.weight, 0),
                                                         floor=budget.floor)
    warpgroups = family.warpgroups(consumers, joined=joined)
    pool = resources.entry_registers(warpgroups) * warpgroups
    least = (start - step) // 2 + step
    max_raised = min(resources.raise_ceiling(), pool - consumers * held - least)
    for raised in range(lowered + step, max_raised + 1, step):
        # The reader what the held compute warpgroups and the raised lowered one leave it, at most its own.
        if least <= (given := min(reader, pool - consumers * held - raised)):
            yield dataclasses.replace(config, reader=given, lowered=raised)
    yield dataclasses.replace(config, reader=0, lowered=None)


def dq_reader_climbed(op, ba, config: BackwardTiles, target: targets.GpuTarget) -> BackwardTiles:
    """`config`, or where certification refused it the first of its reader rungs it has not
    (`dq_reader_rungs`), the one its certification climbed to (`tuning.KernelOp._certified`): a derivation
    reading its refusals (`MosaicBackward.walked`) offers that walk again at that rung, not another in its
    stead (a B200's d128 causal step, its one-CTA walk's reader refused, took the pair, then two launches)."""
    if not refusals.refused(op, ba, config, target):
        return config
    return next((rung for rung in dq_reader_rungs(config, ba.arguments["query"], target)
                 if not refusals.refused(op, ba, rung, target)), config)


def walked_held(family: mosaic.Family, tiles: BackwardTiles, walked: int, dtype, halves: tuple[int, ...],
                widths: tuple[int, int], target: targets.GpuTarget, *, fused: bool) -> bool:
    """Whether a role-placed walk's scratch at `tiles` holds in `target`'s tensor memory (`placed_scratch`, a
    fused walk's dQ `halves` beside it): a keys-first launch apart by output (`BackwardTiles.outputs`, of
    two launches, in no column launches) each pass's, dK's and dV's sums apart (a width-256 head's dK and dV
    past it together)."""
    # A queries-first walk's launch (the dQ one, beside a dK/dV launch apart) walks whole.
    apart = tiles.outputs and family.holds_keys
    if apart and (fused or tiles.columns != 1 or not placed.passes(family)):
        return False
    if fused and _stores_whole(family):
        return False  # A walk staging its lefts adds no dQ a step (its turns no dQ's).
    if placed.walked(family).staged_lefts and walked & (walked - 1):
        # Its turn laid in its collective layout, whose tiles take a power-of-two step of queries: a width-64
        # walk's 192-query step did not lower (its tiling's `(3, 64)` rows).
        return False
    return all(_walk_columns(each, placed_scratch(each, walked, dtype, halves, widths if each.holds_keys
                                                  else widths[:1])["products"]) <= (target.tmem_columns or 0)
               for each in placed.launch_walks(family, apart=apart))


@functools.cache
def _walk_columns(family: mosaic.Family, products: tuple) -> int:
    """`family.product_columns(products)`, the tensor memory its walk's scratch allocates, a function of the
    two alone, formed once: a backward's derivation weighs a few walks' scratch over thousands of candidate
    tilings (`walked_held`: 8762 forms, 18 s of a hooked B200 training step's 46 s trace, each building its
    every turn's tensor-memory refs)."""
    return family.product_columns(products)


def launch_products(layout: mosaic.Family, tiles: BackwardTiles, widths: tuple[int, int], dtype, *,
                     fused: bool) -> tuple | None:
    """A backward launch's product scratch as its walk allocates it on a family placing its products on a
    role (`placed_scratch`'s: its turns' and sums' tensor memory, its hand-offs and, where it stages its
    lefts, their shared memory), each launch's own at its tiles' walk; None elsewhere, whose launch scope
    takes the call's (a cooperative launch's)."""
    if not layout.places_on_role:
        return None
    _, walked = held_walked(layout, tiles)
    width, value_width = (each // tiles.columns for each in widths)
    halves = dq_widths(layout, widths[0], walked) if fused else ()
    kept = (width, value_width) if placed.walked(layout).holds_keys else (width,)
    return placed_scratch(layout, walked, dtype, halves, kept)["products"]


def dq_widths(family: mosaic.Family, width: int, step: int) -> tuple[int, ...]:
    """A fused walk's dQ accumulators' columns (`placed.Tcgen05Walked.product_scratch`'s `widths`): one CTA's
    halves of the head's `width` columns (`dq_halves`), a pair's one dQᵀ of its `step` queries."""
    return (step,) if family.pairs_product else dq_halves(width)


KEYS_FIRST = (mosaic.Product("logits", placed.SCORES, "keys", transposed=True, ahead=True),
              mosaic.Product("douts", placed.COTANGENTS, "values", transposed=True, ahead=True),
              mosaic.Product("douts", placed.DV, placed.SCORES, accumulate=True),
              mosaic.Product("queries", placed.DK, placed.COTANGENTS, accumulate=True))

DOUT_COLUMNS = "dout_columns"
"""A pair's stream of the output cotangents dV's product reads (`PAIRED_KEYS_FIRST`), each CTA half of their
columns, apart from `dPᵀ`'s, each CTA half of their rows (`_paired_blocks`)."""

PAIRED_KEYS_FIRST = (*KEYS_FIRST[:2], mosaic.Product(DOUT_COLUMNS, placed.DV, placed.SCORES, accumulate=True),
                     KEYS_FIRST[3])
"""`KEYS_FIRST` over a pair (`placed.Tcgen05PairedKeys`): its right operands split along the columns of each
product, the output cotangents' two ways (`DOUT_COLUMNS`)."""


def kept_outputs(family: mosaic.Family) -> tuple[str, ...]:
    """The sums of dK and dV `family`'s walk keeps: a pass's of a launch apart by output its one
    (`placed.by_output`), any other's both."""
    return placed.walked(family).kept_sums if family.places_on_role else (placed.DK, placed.DV)


def keys_first(family: mosaic.Family) -> tuple[mosaic.Product, ...]:
    """The products of `family`'s keys-first walk (`placed.Tcgen05KeysFirst`), over a pair's or one CTA's: a
    pass's of a launch apart by output its kept sums' (`placed.by_output`), dV's reading the scores
    alone, so its score cotangents are issued for dK's alone."""
    kept = kept_outputs(family)
    return tuple(product for product in (PAIRED_KEYS_FIRST if family.pairs_product else KEYS_FIRST)
                 if product.into in (*kept, placed.SCORES)
                 or (product.into == placed.COTANGENTS and placed.DK in kept))


def _placed_step(walk: _Backward, rows_of, coords_of, params_of, dq_added, store_tiles, index, slots, carry,
                 accumulators, *, keyed: bool, masked: bool = True, tile: Callable | None = None,
                 stat_rings: Mapping = MappingProxyType({})):
    """Placed-role keys-first dK/dV (and optional fused dQ) consumer step over TMEM slices (`step_part`), its
    hook's parameters read a slice's queries at a time (`_score_params`), a key parameter's slopes summed in
    `carry` (`_dkv_step`'s) and a tile's or a band's gradient stored a part at a time (`store_tiles`) where
    its column share holds them (`keyed`, the first's); the statistics its walk streams read from their
    rings' slot of its step (`stat_rings`, the step's turn its ordinal: `placed.PlacedSlots.n`), whose
    load it waits for, its issuer giving the slot back once its lefts are given (`_keys_first_issued`)."""
    family, tiles = placed.walked(walk.program.family), walk.program.tiles
    # The sums its pass keeps (`placed.by_output`): dV's reads the weights it writes, dK's the score
    # cotangents, which a pass of dV alone neither reads (its scores alone issued ahead) nor forms.
    keys, values = (name in kept_outputs(family) for name in (placed.DK, placed.DV))
    part = family.step_part(tiles.block_q)
    q_first = _query_tile(tile, index) * tiles.block_q
    held = {name: ring.acquire(ring.turn(slots.n)) for name, ring in stat_rings.items()}
    rows_at = functools.partial(rows_of, slots=held or None)
    scores, cotangents = family.awaited(slots)
    weights = family.turn_of(placed.SCORES, slots.turn, narrowed=True)
    pulled = family.turn_of(placed.COTANGENTS, slots.turn, narrowed=True)
    read, layout = walk.places_read(masked=masked), family.step_layout()
    for first in range(0, tiles.block_q, part):
        s = family.read(scores, first=first, columns=part, layout=layout)
        dp = family.read(cotangents, first=first, columns=part, layout=layout) if keys else None
        coords = coords_of(q_first + first, shape=(tiles.block_k, part), read=read)
        params = params_of(q_first + first, s)
        if dp is None:
            peak, total, *_ = rows_at(q_first + first, part, at=first)
            _, alone, _, _ = _score_weights(walk, coords, params, s, peak, total, masked=masked)
            family.write_left(weights, mosaic.unscaled_part(algebra.value_parts(alone, weights.dtype)[0]),
                              first=first)
            continue
        scored = _scores(walk, coords, params, s, dp, *rows_at(q_first + first, part, at=first),
                         masked=masked)
        (narrowed,), logits, pieces = _weighed(walk, coords, scored, (weights.dtype, pulled.dtype),
                                               one_part=False)
        if keyed:
            carry = tuple(total + piece for total, piece in zip(
                carry, (piece for kind, piece in zip(walk.kinds, pieces, strict=True) if kind is Kind.KEY),
                strict=True))
            tiled = [(kind, piece) for kind, piece in zip(walk.kinds, pieces, strict=True) if kind in TILED]
            store_tiles(q_first + first, tiled)
        if values:
            family.write_left(weights, mosaic.unscaled_part(narrowed), first=first)
        (cotangent,) = algebra.formed_parts(logits * walk.grad_scale, pulled.dtype, accurate=False, rows=True)
        family.write_left(pulled, mosaic.unscaled_part(cotangent), first=first)
    paired = isinstance(family, placed.Tcgen05PairedKeys) and dq_added is not None
    if dq_added is not None and not paired:
        # Stage score cotangents from tensor memory in swizzled layout (`mosaic_sm100.STORED`), since
        # Mosaic GPU layout inference rejects direct stores from tensor-memory row layout.
        plgpu.commit_tmem()
        staged = family.read(pulled, layout=mosaic_sm100.STORED)
        # Its read of the turn done before it stages them (`freed`, the reader's, frees the turn apart).
        plgpu.wait_load_tmem()
        dq_added.staged(slots.turn)[...] = staged
        plgpu.commit_smem()
    family.given(slots)
    if dq_added is not None and isinstance(family, placed.Tcgen05PairedKeys):
        # A pair's exchanged past its lefts' hand-off, which the exchange's wait for the peer's stores would
        # hold back (`placed.Tcgen05PairedKeys.exchanged`): its key block's half of the step's queries each
        # CTA's, read from tensor memory as staged.
        half = tiles.block_q // family.cluster
        parts = tuple(family.read(pulled, first=at * half, columns=half, layout=mosaic_sm100.STORED)
                      for at in range(family.cluster))
        # Its reads of the turn done before they leave (`freed`, the reader's, frees the turn apart).
        plgpu.wait_load_tmem()
        family.exchanged(slots, _exchange_opened(dq_added.stages[0]), parts)
    if dq_added is not None and not reads_apart(walk):
        # Its dQ read here where the launch reads it apart nowhere (`reads_apart`): its turn freed once read.
        dq_added.added(family.dq_read(slots), q_first, slots)
    return carry, accumulators


REDUCED = 2


@dataclasses.dataclass(frozen=True)
class _PlacedDq:
    """Ringed dQ staging between compute warpgroups and per-role reducer warps on placed fused walks. Where
    the walk takes its key head's query heads in turn (`walked_group`), `one` is a head's steps: a step past
    the first head's adds into the next's rows (`located`); a step's query tile `tile`'s where the walk is
    indexed (`_Program.reader_walk`)."""

    walk: _Backward
    dq_ref: Any
    stages: tuple
    place: tuple
    one: Any = None
    tile: Callable | None = None
    q_rotary_refs: tuple | None = None

    def staged(self, turn: int):
        return self.stages[0].at[turn]

    @property
    def width(self) -> int:
        """The head's columns of its dQ (`dq_reader_budget`'s): its rows' over a pair (dQᵀ), else its last."""
        return placed.PAIRED_DQ_WIDTH if self.walk.program.family.pairs_product else self.dq_ref.shape[-1]

    @property
    def depth(self) -> int:
        """Its ring's slots a consumer (`_fused_dq_allocations`: `REDUCED`, a pair's one)."""
        return self.stages[1].shape[1]

    def pieces(self) -> tuple[tuple[int, int], ...]:
        """`(first_col, count)` chunks across `dq_halves` matching `stores.column_spans`; a pair's across the
        step's queries, dQᵀ's columns (`placed.Tcgen05PairedKeys.dq_issued`)."""
        columns, found, first = self.stages[1].shape[-1], [], 0
        if self.walk.program.family.pairs_product:
            return tuple(stores.column_spans(self.walk.program.tiles.block_q, columns))
        for half in dq_halves(self.dq_ref.shape[-1]):
            found += [(first + at, count) for at, count in stores.column_spans(half, columns)]
            first += half
        return tuple(found)

    def _turn(self, ordinal, piece: int):
        return rings.Turn.of(ordinal * len(self.pieces()) + piece, self.depth)

    def located(self, lo, index) -> tuple:
        """Step `index` of a walk from `lo` as `(head, index)`: the head whose rows it adds into and its index
        among that head's steps (`one` each)."""
        head = self.place[1]
        if self.one is None:
            return head, index
        passed = lax.div(index - lo, jnp.maximum(self.one, 1))
        return head + passed, index - passed * self.one

    def _view(self, q_first, turn: int = 0, head=None):
        row, own = self.place
        head = own if head is None else head
        family, block_q = self.walk.program.family, self.walk.program.tiles.block_q
        if family.pairs_product:
            # Its CTA's half of the head's columns of dQᵀ (its rows: `_dkv_launched` transposes it).
            half = placed.PAIRED_DQ_WIDTH // family.cluster
            columns = pl.ds(mosaic.cluster_index(family.cluster) * half, half)
            return self.dq_ref.at[turn, row, head, columns, pl.ds(q_first, block_q)]
        return self.dq_ref.at[turn, row, pl.ds(q_first, block_q), head]

    def added(self, halves: tuple, q_first, slots, head=None) -> None:
        """Write dQ `halves` into the reducer ring (or add directly into `head`'s rows, the ring's own head
        where None, under interpret mode: the reducer locates each step's head apart, `reduced`)."""
        family, stage = self.walk.program.family, self.stages[1]
        filled, emptied = self.stages[2][slots.turn], self.stages[3][slots.turn]
        rot_direct = (not family.pairs_product and self.walk.query_rotary is not None
                      and self.q_rotary_refs is not None)
        if self.walk.interpret:
            first = 0
            for half in halves:
                columns = half.shape[1]
                if rot_direct:
                    half = rotary_stored(family, half, self.walk.query_rotary, self.q_rotary_refs,
                                         self.place[0], q_first, share_first=first)
                family.added(half, self._view(q_first, slots.turn, head).at[:, pl.ds(first, columns)],
                             interpret=True, smem=stage.at[slots.turn, 0])
                first += columns
            return
        ordinal = slots.n // placed.TURNS
        chunk_w = stage.shape[-1]
        index, first = 0, 0
        for half in halves:
            for col_start, col_w in stores.column_spans(half.shape[1], chunk_w):
                turn = self._turn(ordinal, index)
                before = rings.Turn.of(turn.counter - self.depth, self.depth)
                pl.when(turn.counter >= self.depth)(lambda before=before, slot=turn.slot: plgpu.barrier_wait(
                    emptied.at[slot], phase=before.rotation))
                if rot_direct:
                    assert self.walk.query_rotary is not None and self.q_rotary_refs is not None
                    piece = rotary_register_chunk(
                        family, half, col_start, col_w, self.walk.query_rotary, self.q_rotary_refs[0],
                        self.q_rotary_refs[1], self.place[0], q_first, share_first=first)
                elif col_start == 0 and col_w == half.shape[1]:
                    piece = half
                else:
                    piece = half[:, col_start:col_start + col_w]
                stage.at[slots.turn, turn.slot][...] = piece
                if (family.pairs_product and self.walk.query_rotary is not None
                        and self.q_rotary_refs is not None):
                    apply_paired_dq_rotary(
                        family, stage.at[slots.turn, turn.slot], self.walk.query_rotary, self.q_rotary_refs,
                        self.place[0], q_first)
                plgpu.commit_smem()
                plgpu.barrier_arrive(filled.at[turn.slot])
                index += 1
            first += half.shape[1]

    def _steps(self, lo, hi, role: int):
        return lax.div(jnp.maximum(hi - lo - role, 0) + placed.TURNS - 1, placed.TURNS)

    def reduced(self, lo, hi, role: int) -> None:
        """Per-role reducer warp draining `filled` dQ ring slots with TMA adds and signalling `emptied`."""
        if self.walk.interpret:
            return
        stage, filled, emptied = self.stages[1], self.stages[2][role], self.stages[3][role]
        block_q, pieces = self.walk.program.tiles.block_q, self.pieces()

        def freed(last) -> None:
            # The add before the one just issued read: its slot free (the walk's first has none before it).
            pl.when(last >= 0)(lambda: plgpu.barrier_arrive(emptied.at[last]))

        # Its adds in flight past the one just issued: the ring's slots but one (a ring of one slot frees
        # each once read, which the consumer's next fill of it awaits).
        pending = self.depth - 1

        def step(ordinal, last):
            # Mark the reducer's step index per turn (`mosaic.step_index`) so emission counts each reducer's
            # trips accurately rather than as a single program-level trip; turns use the raw ordinal.
            marked = ordinal
            for _ in range(placed.TURNS):
                marked = mosaic.step_index(marked)
            head, index = self.located(lo, lo + role + placed.TURNS * marked)
            view = self._view(_query_tile(self.tile, index) * block_q, head=head)
            for index, (first, columns) in enumerate(pieces):
                turn = self._turn(ordinal, index)
                plgpu.barrier_wait(filled.at[turn.slot], phase=turn.rotation)
                plgpu.copy_smem_to_gmem(stage.at[role, turn.slot], view.at[:, pl.ds(first, columns)],
                                        reduction_op="add")
                plgpu.wait_smem_to_gmem(pending, wait_read_only=True)
                if pending:
                    freed(last)
                    last = jnp.asarray(turn.slot, jnp.int32)
                else:
                    plgpu.barrier_arrive(emptied.at[turn.slot])
            return last

        last = lax.fori_loop(0, self._steps(lo, hi, role), step, jnp.int32(-1))
        # The last adds' reads of the ring waited for; no load in the launch reads dQ back, and the adds are
        # reductions, so no wait for their writes follows (a full one an L1 invalidate on a B200).
        plgpu.wait_smem_to_gmem(0, wait_read_only=True)
        freed(last)

    def read(self, lo, hi) -> None:
        """The launch's dQ reader warpgroup (`handoffs.DQ_READER`) over the walk's steps `lo` to `hi`: each
        step's dQ read from tensor memory once the issuer's products of it are done (`dq_read`, the step's
        turn freed for the issuer's next products as soon as it is read), then staged into its role's
        reducer ring (`added`), each step's turn a constant (two steps a trip); then its rings' last adds
        awaited (`drained`). No compute warpgroup waits on dQ's products."""
        family, block_q, count = self.walk.program.family, self.walk.program.tiles.block_q, hi - lo

        def trip(index, carry):
            # Its trip's steps marked (`mosaic.step_index`), so emission counts each step's read as one.
            marked = index
            for _ in range(placed.TURNS):
                marked = mosaic.step_index(marked)
            for turn in range(placed.TURNS):
                n = placed.TURNS * marked + turn

                def step(n=n, turn=turn):
                    slots = placed.PlacedSlots(n, turn, first=False, more=n + 1 < count)
                    head, at = self.located(lo, lo + n)
                    self.added(placed.walked(family).dq_read(slots), _query_tile(self.tile, at) * block_q,
                               slots, head)

                pl.when(n < count)(step)
            return carry

        lax.fori_loop(0, lax.div(count + placed.TURNS - 1, placed.TURNS), trip, None)
        self.drained(lo, hi)

    def drained(self, lo, hi, roles: tuple[int, ...] | None = None) -> None:
        """Await `roles`' rings' final `emptied` signals (every role's where None, the reader's stages into
        them, `read`; a compute warpgroup's own where it stages its own) before exiting or reusing SMEM."""
        if self.walk.interpret:
            return
        for role in range(len(self.stages[3])) if roles is None else roles:
            rings.drained((self.stages[3][role],), self._steps(lo, hi, role) * len(self.pieces()), self.depth)

    def consumed(self, lo, hi, role: int) -> None:
        """A compute warpgroup's last waits before exit: a pair's exchanged slots' give-backs
        (`handoffs.PeerRef.drain`: the leader's commits, which no later step awaits), which its compute
        warpgroups exchange, and its own ring's last adds where it stages its own dQ (`reads_apart`)."""
        if self.walk.interpret:
            return
        if self.walk.program.family.pairs_product:
            _exchange_opened(self.stages[0]).drain(hi - lo)
        if not reads_apart(self.walk):
            self.drained(lo, hi, roles=(role,))


def _weighed(walk: _Backward, coords: algebra.Coords, scored: tuple, dtypes: tuple, *,
             one_part: bool) -> tuple:
    """Narrow keys-first weights for dV, pull score cotangents, and extract hook gradient pieces."""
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
    """Stage prescaled logits queries (as the call took them where the walk scales its scores itself,
    `unscaled_logits`) into shared `stage` via consumer 0 and return `part`'s slice."""
    ref, written, read, index = stage
    family, consumers = walk.program.family, walk.consumers
    family.turn(read, consumers, arrive=False)

    @pl.when(index == 0)
    def _():
        power = 1.0 if walk.unscaled_logits else walk.spec.prescale
        family.staged(by_power(family.tile_of(q_slot), power), ref)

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


def _sums_stored(family: mosaic.Family, sums: tuple, views: tuple, stages: tuple, *, index) -> None:
    """A consumer's dK and dV `sums` stored to their `views` through its output `stages`, either None where a
    pass of a launch apart by output forms the other alone (`placed.by_output`)."""
    (dk, dv), (dk_view, dv_view), (out_smem, dv_smem) = sums, views, stages
    if dk is None:
        family.stored((dv,), (dv_view,), smem=(out_smem.at[index, pl.ds(0, dv.shape[0])]
                                               if dv_smem is out_smem else dv_smem.at[index]))
    elif dv is None:
        family.stored((dk,), (dk_view,), smem=out_smem.at[index, pl.ds(0, dk.shape[0])])
    elif dv_smem is out_smem:
        family.stored((dk, dv), (dk_view, dv_view), smem=out_smem.at[index, pl.ds(0, dk.shape[0])])
    else:
        family.stored((dk,), (dk_view,), smem=out_smem.at[index, pl.ds(0, dk.shape[0])])
        family.stored((dv,), (dv_view,), smem=dv_smem.at[index])


def _dkv_stored(family: mosaic.Family, sums: tuple, views: tuple, stages: tuple, *, index) -> None:
    """Store a consumer's dK, dV, and key-hook gradient sums directly (single writer avoids flush-to-zero)."""
    out_smem, dv_smem, rows_smem = stages
    dk, dv, *key_sums = sums
    dk_view, dv_view, *key_views = views
    # A placed walk's later consumer stores neither sum, its key sums alone (`key_copies`).
    if dk is not None or dv is not None:
        _sums_stored(family, (dk, dv), (dk_view, dv_view), (out_smem, dv_smem), index=index)
    rows_stage = None if rows_smem is None else rows_smem.at[index]
    for key_sum, key_view in zip(key_sums, key_views, strict=True):
        # Each key gradient, the walk's row sums, written to its row's and head's `[B, H, Kp]`.
        family.stored((family.as_row(key_sum),), (key_view,), smem=rows_stage)


def narrower(first: BackwardTiles | None, walked: tuple[int, ...], steps: tuple[int, ...]
             ) -> list[BackwardTiles]:
    """`first`'s two walked launches at each dQ walk of `walked` and dK/dV step of `steps` no wider than its
    own, widest first (`MosaicBackward.walked`'s search for walks their registers hold); none without one."""
    if first is None:
        return []
    dkv = first.dkv
    return [dataclasses.replace(first, block_k=w, dkv_blocks=(s, dkv.block_k))
            for w in walked if w <= first.block_k for s in steps if s <= dkv.block_q]


def key_copies(family: mosaic.Family, consumers: int) -> int:
    """The copies of each key gradient a dK/dV launch stores side by side and sums after it (`_graded`,
    `_dkv_launched`): a placed walk's consumers each walk query steps of their own, each summing its own
    steps' key slopes, and store them each to its own copy, as no scope after their walks is theirs
    together (`after_walk.scoped`); a consumer of another family the key block's own."""
    return consumers if family.places_on_role else 1


def _graded(kinds: tuple, shares: tuple, shape: tuple, keys_padded: int, params: tuple, *, query_first: bool,
            copies: int = 1) -> tuple[list[Kind], list[tuple], tuple[tuple[int, ...], ...]]:
    """Hook gradient kinds written by `shares` (`DKV_GRADS`; empty for later column shares), their per-head
    buffer shapes (preserving each row's scale for `template.hook_gradient`), and equal-shape groups
    (`stacked.groups`) for queries of `shape` `[B, Q, H, D]`; a key's `copies` of its keys side by side
    (`key_copies`)."""
    graded = [kind for kind in kinds if kind in DKV_GRADS] if shares[0][0] == 0 else []
    columns = iter(param.shape[-1] for param, kind in zip(params, kinds, strict=True)
                   if kind is Kind.BAND and graded)
    tile = (shape[1], keys_padded) if query_first else (keys_padded, shape[1])
    buffers = [(shape[0], shape[2], copies * keys_padded) if kind == Kind.KEY
               else (shape[0], shape[2], next(columns), shape[1]) if kind is Kind.BAND
               else (shape[0], shape[2], *tile) for kind in graded]
    return graded, buffers, stacked.groups(buffers)


def _dkv_ref_boundary(refs, *, stats: "_StatisticsLayout", leaves: int, fused: bool, groups: tuple) -> tuple:
    """Partition `refs` at the single dK/dV input/output boundary derived from `stats.operand_count`
    (row 17849): `(inputs, leaf_refs, dq_ref, grad_views, (dk_ref, dv_ref), tail)`."""
    input_count = 4 + stats.operand_count
    inputs, rest = refs[:input_count], refs[input_count:]
    leaf_refs, rest = rest[:leaves], rest[leaves:]
    dq_ref, rest = (rest[0], rest[1:]) if fused else (None, rest)
    grad_refs, rest = rest[:len(groups)], rest[len(groups):]
    dk_ref, dv_ref, *tail = rest
    return inputs, leaf_refs, dq_ref, stacked.views(grad_refs, groups), (dk_ref, dv_ref), tail


def _dkv_refs(refs, treedef, leaves: int, graded: list[Kind], groups: tuple, *, stats: "_StatisticsLayout",
              widths: bool, split: bool, fused: bool, after: bool, vectors: bool, unioned: bool = False
              ) -> tuple:
    """Unpack the dK/dV program's refs by role via `_dkv_ref_boundary`: its input operands (queries, keys,
    values, output cotangents, and `stats.operand_count` statistics refs), unflattened spans/params,
    `(dq, dk, dv)` outputs, scoped allocations (`k_smem, v_smem, dk_stage, dv_stage, rows_stage, *rest`;
    `unioned`, its output stages over its resident keys and values, `_dkv_allocations`'), and grouped hook
    grads."""
    inputs, leaf_refs, dq_ref, views, (dk_ref, dv_ref), tail = _dkv_ref_boundary(
        refs, stats=stats, leaves=leaves, fused=fused, groups=groups)
    unflattened = treedef.unflatten(leaf_refs)
    keyed = tuple([ref for ref, kind in zip(views, graded, strict=True) if kind == wanted]
                  for wanted in DKV_GRADS)
    if unioned:
        # Its output stages over its resident keys and values (`_dkv_allocations`' union).
        (keys, values), stages = tail[0]
        held = (keys, values, *_output_stages(stages, widths=widths, vectors=vectors), *tail[1:])
        return inputs, unflattened, (dq_ref, dk_ref, dv_ref), held, keyed
    keys, values, rest = tail[0], tail[1], tail[2:]
    if split or after:
        held = (keys, values, None, None, None, *rest)
    else:
        count = (1 if widths else 2) + vectors
        held = (keys, values, *_output_stages(rest[:count], widths=widths, vectors=vectors), *rest[count:])
    return inputs, unflattened, (dq_ref, dk_ref, dv_ref), held, keyed

def _shared_views(family: mosaic.Family, outputs, grad_refs, graded: list[Kind], block_k: int, *,
                  heads: int, grid: tuple[int, ...], grid_names: tuple[str, ...]) -> tuple:
    """dK's and dV's views (`outputs`, the dK/dV launch's) and each key gradient's (`grad_refs`, the program's
    row's and head's, `_graded`) at the program's key block, the one its consumers share
    (`split_queries`)."""
    dk_ref, dv_ref = outputs
    row, head = batch_head(family, heads, grid, grid_names)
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


def _summed_stored(family: mosaic.Family, sums: tuple, views: tuple, consumers: int, *,
                   dk_transform: Callable[[jax.Array], jax.Array] | None = None) -> None:
    """Reduce shared-key-block dK/dV/key-hook sums across `consumers` in fixed order and store once."""
    family.store_wait(0)
    for place, (value, view) in enumerate(zip(sums, views, strict=True)):
        def written(summed, stage, view=view, place=place):
            if place == 0 and dk_transform is not None:
                summed = dk_transform(summed)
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

def _dkv_kernel(walk: _Backward, entry, query, key, value, dout, shares: tuple, name: str, *,
                grid: tuple[int, int, int], grid_names: tuple[str, str, str], by_key: bool = False,
                asymmetric: bool = False, tmem: int = 0,
                out_dtypes: tuple[jnp.dtype, jnp.dtype] = (jnp.dtype(jnp.float32),
                                                           jnp.dtype(jnp.float32))):
    """Build the keys-first dK/dV `family.kernel` with `Counted` registers, cost, and model FLOPs; `tmem`, the
    tensor memory its walk allocates (its placed products', `MosaicBackward`'s `_LaunchScope.tmem`)."""
    _, queries, heads, width = query.shape
    keys_padded, kv_heads, value_width = key.shape[1], key.shape[2], value.shape[-1]
    family, consumers, tiles = walk.program.family, walk.consumers, walk.program.tiles
    rows, keys = outputs.axis(query, 0), outputs.axis(key, 1)
    heads_of = outputs.axis(key, 2) if by_key else outputs.axis(query, 2)
    dk, dv = (
        outputs.output(dt, *((rows, heads_of, keys) if head_first(family, dt) else (rows, keys, heads_of)),
                       column_share(array, share))
        for dt, array, (_, share) in zip(out_dtypes, (key, value), shares, strict=True))
    tile_walk = TileWalk((queries, keys_padded), (tiles.block_q, tiles.block_k),
                         holders(family, consumers), keyed=True,
                         common=family.feeds_itself or tiles.staged_logits or family.pairs_product)
    # A pass of a launch apart by output its one sum's products (`placed.by_output`): dV's beside
    # its scores alone, dK's beside them and their cotangents.
    keys, values = (name in kept_outputs(family) for name in (placed.DK, placed.DV))
    widths = ((width if walk.fused else 0) + shares[0][1] * keys + shares[1][1] * values
              + (value_width if shares[0][0] == 0 and keys else 0))
    # Each column launch recomputes its scores and their cotangents whole, beside its shares' products: dK's
    # in each of its cotangents' parts (`algebra.formed_parts`; the fused launch's one), dV's in one.
    dk_parts = 1 if walk.fused else algebra.formed_part_count(query.dtype, accurate=walk.accurate)
    issued = (width + value_width * keys + shares[0][1] * dk_parts * keys + shares[1][1] * values
              + (width if walk.fused else 0))
    # A fused placed walk's dQ read by a warpgroup of its own (`_PlacedDq.read`), its launch sized for it.
    return walk.kernel(entry, query, out_type=(dk, dv), grid=grid, grid_names=grid_names, name=name,
                       tile_walk=tile_walk, widths=widths, issued=issued, tmem=tmem,
                       asymmetric=tiles.staged_logits or asymmetric,
                       group=heads // kv_heads if by_key else 1, **_reader_sized(walk, width))


def reads_apart(walk: _Backward) -> bool:
    """Whether a fused placed launch reads its dQ on a warpgroup of its own (`_PlacedDq.read`): but where
    certification climbed past every reader budget to none (`BackwardTiles.reader` 0, `MosaicBackward.rungs`),
    whose compute warpgroups read their own (`_placed_step`)."""
    return walk.program.family.places_on_role and walk.fused and walk.program.tiles.reader != 0


def _reader_sized(walk: _Backward, width: int) -> dict:
    """A fused placed launch's dQ reader warpgroup and its budget (`dq_reader_budget`) as its kernel is
    sized (`_Backward.kernel`'s `joined`, `producer`), none elsewhere."""
    family, tiles = walk.program.family, walk.program.tiles
    if not reads_apart(walk):
        return {}
    budget = dq_reader_budget(family, walk.consumers, tiles.block_q, width, tiles.reader, tiles.lowered)
    return {"joined": dq_joined(reads=True, weight=budget.weight, registers=budget.registers),
            "producer": budget.floor}


def _dkv_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                score_params: tuple, drop: Dropout | None, scaled: jax.Array | None, *, walk: _Backward,
                query_rotary: tuple | None = None, key_rotary: tuple | None = None
                ) -> tuple[jax.Array, ...]:
    """Launch `_dkv_columns` across `walk.program.tiles.columns` and join column shares; `scaled`, the
    logits' queries by the power where its walk streams them (`_Backward.streams_logits`)."""
    name = "attention_dkv_fused" if walk.fused else "attention_dkv"

    def launched(shares, col, at: _Backward = walk,
                 q_rotary: tuple | None = query_rotary,
                 rotary: tuple | None = key_rotary) -> tuple[jax.Array, ...]:
        stats = _statistics_layout(at.program.family, folded=at.folded)
        statistics = stats.operands(peak, total, anchor, delta, key_index)
        return _dkv_columns(query, key, value, dout, statistics, spans, score_params, drop, scaled,
                            q_rotary, rotary, walk=at, shares=shares, name=col, stats=stats)

    widths = (query.shape[-1], value.shape[-1])
    if not walk.program.tiles.outputs:
        return column_launches(walk.program.tiles.columns, widths, name, launched)
    # Apart by output (`BackwardTiles.outputs`): its passes as every price reads them (`placed.launch_walks`),
    # dK's with its hook gradients and key sums, then dV's.
    whole = tuple((0, width) for width in widths)
    passes = (dataclasses.replace(walk, program=dataclasses.replace(walk.program, family=each),
                                  key_rotary=walk.key_rotary if placed.DK in kept_outputs(each) else None)
              for each in placed.launch_walks(walk.program.family, apart=True))
    keyed, valued = (launched(whole, f"{name}_{output}", each, q_rotary=None,
                              rotary=key_rotary if output == "keys" else None)
                     for each, output in zip(passes, ("keys", "values"), strict=True))
    return keyed[0], valued[1], *keyed[2:]


def _consumer_stored(family: mosaic.Family, sums: tuple, refs: tuple, place: tuple, stages: tuple,
                     after: Callable | None, *, index, shares: tuple, widths: bool, keys: int, block_k: int
                     ) -> None:
    """A keys-first consumer's dK, dV and key gradients `sums` stored to its key block's place in their
    `refs` (`_keys_stored`): a placed walk's later consumer its key gradients alone, to its own copy
    (`key_copies`), the first its walk's dK and dV, which its products hold in tensor memory."""
    (dk_ref, dv_ref, key_refs), (row, head, k_first) = refs, place
    later = family.places_on_role and index
    if later and len(sums) == 2:
        return
    span = pl.ds(k_first, block_k)
    keyed = pl.ds(index * keys + k_first, block_k) if family.places_on_role else span
    outs = ((None, None) if later else
            tuple(ref.at[head_slice(family, row, head, span, ref.dtype, width=share)]
                  for ref, (_, share) in zip((dk_ref, dv_ref), shares, strict=True)))
    _keys_stored(family, ((None, None) if later else sums[:2]) + tuple(sums[2:]),
                 (*outs, *(ref.at[row, head, keyed] for ref in key_refs)), stages, after, index=index,
                 widths=widths)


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


FOLDED_ROWS = "rows"
"""The stream of a placed walk's folded rows (`_statistics_layout`): each query's normalizer above its centre
(`folded_rows`), a query tile's `[2, block_q]` a step, stacked in device memory so a step's are one copy into
one ring, where a ring each took a slot of 1024 bytes (`SMEM_ALIGNMENT`) and a barrier pair, which a B200's
fused width-128 pair walk held 348 bytes past its block."""


@dataclasses.dataclass(frozen=True)
class _StatisticsLayout:
    """Single typed layout for a dK/dV walk's row-statistics operands, rings, stream views, ref boundary, and
    per-tile row readers (`_statistics_layout`, row 17849)."""

    streamed: tuple[str, ...]
    folded_stream: bool

    @property
    def operand_count(self) -> int:
        """Number of statistics operands packed for `_dkv_columns` and unpacked by `_dkv_ref_boundary`."""
        return 2 if self.folded_stream else len(STATISTICS)

    def owns(self, name: str) -> bool:
        """Whether stream `name` is one of this layout's row-statistics rings."""
        return name in self.streamed

    def rings(self, opened: Mapping) -> dict:
        """Opened ring handles owned by this layout."""
        return {name: opened[name] for name in self.streamed}

    def blocks(self, block_q: int) -> dict[str, tuple]:
        """Ring `(shape, dtype)` for each streamed statistics ring of a `block_q`-query tile."""
        if self.folded_stream:
            return {FOLDED_ROWS: ((2, block_q), jnp.float32)}
        return {name: ((block_q,), STATISTICS[name]) for name in self.streamed}

    def operands(self, peak, total, anchor, delta, key_index) -> tuple:
        """Pack the launch's statistics operands in the exact order `_dkv_ref_boundary` unpacks them."""
        if self.folded_stream:
            return jnp.stack((peak, anchor), axis=-2), key_index
        return peak, total, anchor, delta, key_index

    def views(self, stat_refs, row, head) -> dict[str, tuple]:
        """Query-stream `(ref_view, index_fn)` pairs for each streamed statistics ring at `(row, head)`."""
        if self.folded_stream:
            return {FOLDED_ROWS: (stat_refs[0].at[row, head], lambda j: (0, j))}
        return {name: (ref.at[row, head], lambda j: (j,))
                for name, ref in zip(STATISTICS, stat_refs, strict=True) if name in self.streamed}

    def reader(self, family: mosaic.Family, stat_refs, row, head):
        """Per-query-tile row-statistic loader bound to `(row, head)` in `STATISTICS` order."""
        def read(ref, slot_of, q_first, rows: int, slots: Mapping | None, at: int | None):
            if slots is not None and slot_of is not None:
                slot = slot_of(slots)
                return functools.partial(family.columns_of, slot if at is None else slot.at[pl.ds(at, rows)])
            return functools.partial(family.columns_of, ref.at[row, head, pl.ds(q_first, rows)])

        if self.folded_stream:
            stacked_ref, key_index = stat_refs

            def folded_of(q_first, rows: int, slots: Mapping | None = None, at: int | None = None) -> tuple:
                normalizer, centre = (
                    read(stacked_ref.at[:, :, index], lambda held, index=index: held[FOLDED_ROWS].at[index],
                         q_first, rows, slots, at)
                    for index in (0, 1))
                return normalizer, normalizer, centre, centre, read(key_index, None, q_first, rows, slots, at)

            return folded_of

        def rows_of(q_first, rows: int, slots: Mapping | None = None, at: int | None = None) -> tuple:
            return tuple(read(ref, (lambda held, name=name: held[name]) if name in self.streamed else None,
                              q_first, rows, slots, at)
                         for name, ref in zip(STATISTICS, stat_refs, strict=True))

        return rows_of


def _statistics_layout(family: mosaic.Family, *, folded: bool) -> _StatisticsLayout:
    """Derive the single typed `_StatisticsLayout` for a dK/dV walk on `family`."""
    if not family.budgets_registers:
        return _StatisticsLayout(tuple(STATISTICS), folded_stream=False)
    if family.places_on_role and folded:
        return _StatisticsLayout((FOLDED_ROWS,), folded_stream=True)
    return _StatisticsLayout((), folded_stream=False)


def _group_dkv_walk(walk: _Backward, streams, named: dict, score_refs, stat_refs, *, row, kv_head,
                    heads: int, group: int, k_first, lo, hi, run, part, stage, shares: tuple,
                    query_first: bool, relay, refs: tuple, stats: _StatisticsLayout,
                    tile: Callable | None = None) -> tuple[jax.Array, jax.Array]:
    """Walk all `group` query heads sharing `kv_head` into one scoped `(dK, dV)` VMEM pair, ordering
    segments outside query heads so `emission` groups walks by segment; a step's query tile `tile`'s where
    the walk is indexed (`_Program.reader_walk`)."""
    family, program = walk.program.family, walk.program
    block_k = program.tiles.block_k
    shapes = tuple((block_k, share) for _, share in shares)
    group_walks = []
    for g in range(group):
        head_g = kv_head * group + g
        _, streams_g = _query_streams(family, streams, named, (score_refs, walk.kinds), row, head_g,
                                      heads=heads, shares=shares, stats=stats, stat_refs=stat_refs, tile=tile)
        step_g = _consumer_step(
            _relayed(walk, relay, 0), (row, head_g), k_first, 0, 0, part, stage, shares,
            query_first=query_first, refs=refs, statistics=stats.reader(family, stat_refs, row, head_g),
            tile=tile)
        group_walks.append((streams_g, program.segmented(step_g, run, lo, hi)))

    def accumulate(dk_home, dv_home):
        dk_home[...] = jnp.zeros(dk_home.shape, dk_home.dtype)
        dv_home[...] = jnp.zeros(dv_home.shape, dv_home.dtype)
        for seg_idx in range(len(group_walks[0][1])):
            for streams_g, segs in group_walks:
                walk_held(family, streams_g, (segs[seg_idx],), (), shapes, walk.interpret,
                          initial=(dk_home[...], dv_home[...]), held=(dk_home, dv_home))
        return dk_home[...], dv_home[...]

    return swizzling.run_scoped(accumulate, *(family.staged_memory(shape, jnp.float32) for shape in shapes))


def _logits_named(family: mosaic.Family, q_ref, l_ref) -> dict:
    """A keys-first walk's stream of its logits' queries (`_dkv_allocations`' "logits"): by the power where
    its walk streams them (`l_ref`), else a placed walk's queries as the call took them, none elsewhere."""
    logits_ref = q_ref if l_ref is None and family.places_on_role else l_ref
    return {} if logits_ref is None else {"logits": logits_ref}


def walked_steps(steps: tuple, passes: int) -> tuple[jax.Array | int, jax.Array | int]:
    """A walk of `steps` (`(lo, hi)`) taken `passes` times in turn as one walk's steps from `lo`."""
    lo, hi = steps
    return (lo, hi) if passes == 1 else (lo, lo + passes * (hi - lo))


def _group_streamed(streams: dict, viewed: Callable, heads: tuple, steps: tuple) -> None:
    """A placed walk's loads of its key head's group (`heads`: the first query head and their count) in
    turn (`walked_steps`), each step's tiles from its head's views (`_query_views`) at its own index."""
    (first, count), (lo, hi) = heads, steps
    keyed = tuple(streams.values())

    def tiles(index):
        passed = lax.div(index - lo, jnp.maximum(hi - lo, 1))
        views = viewed(first + passed)
        return tuple(ring.viewed(views[name], index - passed * (hi - lo))
                     for name, ring in zip(streams, keyed, strict=True))

    rings.streamed(keyed, tiles, *walked_steps(steps, count))


def _keys_first_roles(walk: _Backward, consumer: Callable, streams, views: tuple, heads: tuple,
                      streamed: tuple, ring: "_PlacedDq | None", *, resident: tuple, staged, shares: tuple,
                      stats: _StatisticsLayout):
    """A keys-first launch's roles (`scheduled_roles`): its `consumer`s; its loader of the walk's query tiles,
    a placed walk of its key head's group (`heads`: the first query head and the walk's passes,
    `walked_group`) each head's in turn (`_group_streamed`); and its issuer and its dQ reducer (`ring`) over
    the whole walk (`walked_steps`), each head's steps in turn."""
    family, (first_views, viewed), passes = walk.program.family, views, heads[1]
    whole = lo, hi = walked_steps(streamed, passes)
    reading = ring if ring is not None and reads_apart(walk) else None
    loader = (functools.partial(family.stream, streams, first_views, *streamed) if passes == 1
              else functools.partial(_group_streamed, streams, viewed, heads, streamed))
    return scheduled_roles(family, walk.consumers, consumer, loader, functools.partial(
        _keys_first_issued, walk, streams, whole, resident=resident, staged=staged, shares=shares,
        stats=stats),
        reducer=None if ring is None else lambda role: ring.reduced(lo, hi, role),
        reader=None if reading is None else lambda: reading.read(lo, hi),
        budget=None if reading is None else dq_reader_budget(
            family, walk.consumers, walk.program.tiles.block_q, reading.width, walk.program.tiles.reader,
            walk.program.tiles.lowered)[1:])


def _heads_walked(walk: _Backward, streams, views: tuple, step_of: Callable, heads: tuple, own: tuple,
                  streamed: tuple, run, index, *, keys: int, shares: tuple) -> tuple[tuple, tuple]:
    """A consumer's walk of its program's query heads (`heads`: the first's index and their count,
    `walked_group`) in turn, each over every streamed step from where the last left its rings' turns, its
    dK/dV carried from one into the next: its key sums and its dK and dV. `views` the first head's and the
    views at any other (`_query_views`), `step_of` a head's step (`_consumer_step`)."""
    family, program, block_k = walk.program.family, walk.program, walk.program.tiles.block_k
    (first_views, viewed), (head, walked) = views, heads
    # Its sums the walk keeps (a pass of a launch apart by output its one, `placed.by_output`), dK
    # and dV in turn, an absent one None.
    kept = kept_outputs(family)
    shapes = tuple((block_k, share) for name, (_, share) in zip((placed.DK, placed.DV), shares, strict=True)
                   if name in kept)

    def outputs(walked_sums: tuple) -> tuple:
        found = dict(zip(kept, walked_sums, strict=True))
        return tuple(found.get(name) for name in (placed.DK, placed.DV))

    if family.places_on_role and walked > 1:
        # Its sums in tensor memory, the issuer's: one walk of each head's steps in turn, a step its pass's
        # head's (`PlacedSlots.repeat`).
        def step(index, slots, carry, accumulators, *, masked=True):
            return step_of(head * walked + slots.repeat)(index, slots, carry, accumulators, masked=masked)

        key_sums, sums = family.walk_own(
            streams, first_views, own, streamed, index, lambda streams, lo, hi, counted: (
                placed.walked(family).walk(streams, program.segmented(step, run, lo, hi), (), shapes,
                                           walk.interpret, first=counted, repeats=walked)))
        return key_sums, outputs(sums)

    def walked_at(at: int, held, at_views, sums: tuple | None) -> tuple[tuple, tuple]:
        step = step_of(held)
        return family.walk_own(
            streams, at_views, own, streamed, index,
            lambda streams, lo, hi, counted: walk_held(
                family, streams, program.segmented(step, run, lo, hi),
                tuple(family.zeros((block_k,)) for _ in range(keys)), shapes, walk.interpret,
                first=counted, initial=sums),
            counted=at * (streamed[1] - streamed[0]))

    # Each head's walk unrolled: a loop over them held a width-128 walk's dK/dV past its registers.
    key_sums, sums = walked_at(0, head * walked if walked > 1 else head, first_views, None)
    for at in range(1, walked):
        key_sums, sums = walked_at(at, head * walked + at, viewed(head * walked + at), sums)
    return key_sums, outputs(sums)


def _dk_rotary_transform(
    family: mosaic.Family, walk: _Backward, k_rotary_refs: tuple | None, *,
    heads: int, grid: tuple[int, ...], grid_names: tuple[str, ...], block_k: int, share_first: int,
) -> Callable[[jax.Array], jax.Array] | None:
    if walk.key_rotary is None or k_rotary_refs is None:
        return None
    row, _ = batch_head(family, heads, grid, grid_names)
    k_first = family.program_index("k_tiles") * block_k

    def rotate_dk(tile: jax.Array) -> jax.Array:
        return rotary_stored(family, tile, walk.key_rotary, k_rotary_refs, row, k_first,
                             share_first=share_first)

    return rotate_dk


def _dkv_entry(family: mosaic.Family, walk: _Backward, body: Callable, scoped, allocated, after, products, *,
               stats: _StatisticsLayout, leaves_n: int, treedef, groups: tuple, graded: list[Kind],
               dkv_heads: int, grid: tuple[int, ...], grid_names: tuple[str, ...], block_k: int,
               consumers: int, share_first: int):
    def entry(*refs):
        summed = family.scoped(functools.partial(body, *refs), *scoped, streams=allocated,
                               after_walks=tuple(after), **products)
        if summed is not None:
            _, leaf_refs, _, grads, outputs, _ = _dkv_ref_boundary(
                refs, stats=stats, leaves=leaves_n, fused=walk.fused, groups=groups)
            dk_transform = _dk_rotary_transform(
                family, walk, treedef.unflatten(leaf_refs)[-1], heads=dkv_heads, grid=grid,
                grid_names=grid_names, block_k=block_k, share_first=share_first)
            _summed_stored(family, summed, _shared_views(
                family, outputs, grads, graded, block_k, heads=dkv_heads, grid=grid,
                grid_names=grid_names), consumers, dk_transform=dk_transform)
    return entry


@tuning.lowered_once(("walk", "shares", "name", "stats"))
def _dkv_columns(query, key, value, dout, statistics: tuple, spans: _Spans | None, score_params: tuple,
                 drop: Dropout | None, scaled: jax.Array | None, query_rotary: tuple | None,
                 key_rotary: tuple | None, *, walk: _Backward, shares: tuple, name: str,
                 stats: _StatisticsLayout) -> tuple[jax.Array, ...]:
    """Keys-first dK/dV launch over column `shares` of its rows' `statistics` (`stats.operands`), its keys
    resident over their query tiles (`_dkv_step`): fp32 dK/dV a key head's (`walked_group`) or a query's."""
    _, queries, heads, width = query.shape
    kv_heads, value_width = key.shape[2], value.shape[-1]
    program, consumers, kinds, family = walk.program, walk.consumers, walk.kinds, walk.program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    split, placing = split_queries(family), family.places_on_role
    pair, count = holders(family, consumers) * block_k, block_q // consumers if split else block_q
    q_steps, stages = queries // block_q, min(program.tiles.stages, queries // block_q)
    query_first, group = _query_first_grad(family, kinds), heads // kv_heads
    graded, buffers, groups = _graded(kinds, shares, query.shape, key.shape[1], score_params,
                                      query_first=query_first, copies=key_copies(family, walk.consumers))
    grid_shape = query.shape[0], key.shape[1] // pair
    group_dkv, walked, by_key = key_head_walks(family, kinds, group, grid_shape[0] * kv_heads * grid_shape[1],
                                               fused=walk.fused)
    dkv_heads = kv_heads if by_key else heads
    out_dtypes = dkv_output_dtype(family, key.dtype, value.dtype, sole_writer=by_key or heads == kv_heads,
                                  rounded=walk.rounded, accurate=walk.accurate)
    same_out = value_width == width and out_dtypes[0] == out_dtypes[1]
    scaled_in = None if program.tiles.staged_logits or scaled is None else head_layout(family, scaled)
    stored = _keys_last(score_params, kinds, transpose_kinds=keys_first_sides(family))
    leaves, treedef = jax.tree.flatten((spans, stored, drop, scaled_in, query_rotary, key_rotary))
    tiled = any(kind in TILED for kind in graded)
    working = k_working_bytes(queries, width, value_width, query.dtype, dout.dtype, fused=walk.fused)
    grid, grid_names = launch_grid(family, dkv_heads, *grid_shape,
                                   "k_tiles", causal=walk.spec.form == "causal", working_bytes=working)
    def body(*refs, streams, after=None):
        inputs, unflattened, outputs, held, (key_refs, tile_refs, band_refs) = _dkv_refs(
            refs, treedef, len(leaves), graded, groups, stats=stats, split=split, widths=same_out,
            fused=walk.fused, after=after is not None, vectors=family.stages_vectors,
            unioned=_stores_whole(family) and not split and after is None)
        spans_of, score_refs, drop_of, l_ref, q_rotary_refs, k_rotary_refs = unflattened
        banded = tuple(zip(band_refs, [origins for origins, kind in zip(band_paired(score_refs, kinds), kinds,
                                                                        strict=True) if kind is Kind.BAND],
                           strict=True)) if band_refs else ()
        dq_ref, dk_ref, dv_ref = outputs
        q_ref, k_ref, v_ref, do_ref, *stat_refs = inputs
        k_smem, v_smem, out_smem, dv_smem, rows_smem, k_loaded, v_loaded, *rest = held
        relay, rest = (rest[-1:], rest[:-1]) if family.relay_shape(block_k, count) else ([], rest)
        tile_stage, rest = (rest[-1], rest[:-1]) if tiled else (None, rest)
        fused_n = ((6 if family.pairs_product else 4) if placing else 2) if walk.fused else 0
        fused_stages, logits_stages = rest[:fused_n], rest[fused_n:]
        row, head = batch_head(family, dkv_heads, grid, grid_names)
        pair_first = family.program_index("k_tiles") * pair
        streamed, tile = _program_walk(walk, spans_of, row, pair_first, q_steps)
        named = {"queries": q_ref, "douts": do_ref, **_logits_named(family, q_ref, l_ref)}
        viewed = functools.partial(_query_views, family, named, (score_refs, kinds), row, heads=heads,
                                   shares=shares, stats=stats, stat_refs=stat_refs, tile=tile)
        views = {} if group_dkv else viewed(head * walked)
        streams_opened = streams if group_dkv else family.opened(streams, views)
        passes, one = (walked, streamed[1] - streamed[0]) if placing and walked > 1 else (1, None)
        ring = (_PlacedDq(walk, dq_ref, tuple(fused_stages), (row, head * walked), one, tile=tile,
                          q_rotary_refs=q_rotary_refs) if placing and walk.fused else None)
        def consumer(index):
            holder, kv_head = 0 if split or placing else index, head if by_key else lax.div(head, group)
            own = mosaic.cluster_index(family.cluster) if family.pairs_product else holder
            k_first, loads = pair_first + own * block_k, index == 0 if split or placing else True
            _resident_loaded(walk, (k_ref, v_ref), (k_smem, v_smem, k_loaded, v_loaded), (row, kv_head),
                             (pair_first, holder), staged=fused_stages, issued=loads)
            lo, hi = (streamed if tile is not None or program.tiles.staged_logits or family.pairs_product
                      else program.readers(k_first, q_steps, spans_of, row)[:2])
            part = (index * count, count) if split else (0, block_q)
            stage = (*logits_stages, index) if logits_stages else None
            if stage is not None:
                family.turn(stage[2], consumers, wait=False)
            run = program.whole_run(k_first, q_steps, spans_of)
            step_refs = ((tile_refs, banded), tile_stage, spans_of, drop_of, score_refs,
                         k_smem, v_smem, dq_ref, fused_stages)
            if group_dkv:
                key_sums: tuple = ()
                dk, dv = _group_dkv_walk(
                    walk, streams, named, score_refs, stat_refs, row=row, kv_head=kv_head, heads=heads,
                    group=group, k_first=k_first, lo=lo, hi=hi, run=run, part=part, stage=stage,
                    shares=shares, query_first=query_first, relay=relay, refs=step_refs, stats=stats,
                    tile=tile)
            else:
                key_sums, (dk, dv) = _heads_walked(
                    walk, streams_opened, (views, viewed), lambda at: _consumer_step(
                        _relayed(walk, relay, index), (row, at), k_first, index, holder, part, stage, shares,
                        query_first=query_first, refs=step_refs,
                        statistics=stats.reader(family, stat_refs, row, at), tile=tile,
                        stat_rings=stats.rings(streams_opened) if placing else {},
                        q_rotary_refs=q_rotary_refs),
                    (head, walked), (lo, hi), streamed, run, index, keys=len(key_refs), shares=shares)
            if ring is not None:
                ring.consumed(*walked_steps((lo, hi), passes), role=index)
            if stage is not None:
                family.turn(stage[2], consumers, arrive=False)
            if split:
                return (dk, dv, *key_sums)
            if dk is not None and not (family.places_on_role and index):
                dk = rotary_stored(family, dk, walk.key_rotary, k_rotary_refs, row, k_first,
                                   share_first=shares[0][0])
            _consumer_stored(family, (dk, dv, *key_sums), (dk_ref, dv_ref, key_refs), (row, head, k_first),
                             (out_smem, dv_smem, rows_smem), after, index=index, shares=shares,
                             widths=same_out, keys=key.shape[1], block_k=block_k)
            return None
        return _keys_first_roles(walk, consumer, streams_opened, (views, viewed), (head * walked, passes),
                                 streamed, ring, resident=(k_smem, v_smem, k_loaded, v_loaded),
                                 staged=fused_stages, shares=shares, stats=stats)

    scoped, allocated, after = dkv_allocations(
        family, program.tiles, width, value_width, query.dtype, stages=stages, tiled=tiled,
        params=param_types(map(Side, score_params, kinds)), logits=walk.streams_logits,
        stats=stats, reduces=walk.reduces, out_dtypes=out_dtypes, key_rotary=walk.key_rotary)
    products = placed_scratch(family, block_q, query.dtype, dq_widths(family, width, block_q) if walk.fused
                              else (), tuple(share for _, share in shares))
    entry = _dkv_entry(family, walk, body, scoped, allocated, after, products, stats=stats,
                       leaves_n=len(leaves), treedef=treedef, groups=groups, graded=graded,
                       dkv_heads=dkv_heads, grid=grid, grid_names=grid_names, block_k=block_k,
                       consumers=consumers, share_first=shares[0][0])
    launch = _dkv_kernel(walk, entry, query, key, value, dout, shares, name, grid=grid, grid_names=grid_names,
                         by_key=by_key, asymmetric=group_dkv,
                         tmem=family.product_columns(products.get("products")), out_dtypes=out_dtypes)
    return _dkv_launched(walk, launch, (query, key, value, dout, *statistics, *leaves), graded, buffers,
                         groups, query_first=query_first, dq_shape=query.shape, dkv_heads=dkv_heads)


def _program_walk(walk: _Backward, spans_of: _Spans | None, row, pair_first, q_steps: int
                  ) -> tuple[tuple, Callable | None]:
    """A keys-first program's streamed steps `(lo, hi)` over its key blocks from `pair_first`, and the query
    tile a step reads: where its readers are indexed (a call read by its bits, `indexed_readers`) its blocks'
    reading tiles alone, a step's tile its program's entry (`_Program.reader_walk`); else every tile any of
    its blocks' readers' envelopes holds, a step its own tile (None), a pair's CTAs walking every tile
    either's keys read (`TileWalk.common`), its products over both's."""
    program, family = walk.program, walk.program.family
    indexed = program.reader_walk(family.program_index("k_tiles"), spans_of, row)
    if indexed is not None:
        count, tile = indexed
        return (jnp.int32(0), count), tile
    block_k = program.tiles.block_k
    return _streamed([program.readers(pair_first + index * block_k, q_steps, spans_of, row)[:2]
                      for index in range(holders(family, walk.consumers))], walked=family.pairs_product), None


def _keys_first_issued(walk: _Backward, streams, streamed: tuple, walked: placed.Tcgen05Walked, *,
                       resident: tuple, staged, shares: tuple, stats: _StatisticsLayout) -> None:
    """Issue keys-first (`keys_first`, and optional `FUSED_DQ`) products ahead on role-placed families over
    the tiles the program streams (`streamed`); a pair's products read their column shares as their views
    take them (`_paired_views`), one CTA's as a share of its slots' columns."""
    k_smem, v_smem, k_loaded, v_loaded = resident
    lefts, fused, ready = {"keys": k_smem.at[0], "values": v_smem.at[0]}, (), [k_loaded.at[0], v_loaded.at[0]]
    if walk.fused and walked.pairs_product:
        # A pair's dQᵀ (`PAIRED_FUSED_DQ`): each CTA's half of both blocks' keys' columns, once copied, and
        # the exchanged score cotangents (`_fused_dq_allocations`' order).
        exchanged, _, _, _, pair_keys, pair_loaded = staged
        lefts |= {placed.PAIR_KEYS: pair_keys, placed.EXCHANGED: _exchange_opened(exchanged)}
        fused, ready = PAIRED_FUSED_DQ, [*ready, *(pair_loaded.at[block] for block in range(walked.cluster))]
    elif walk.fused:
        lefts, fused = lefts | {"staged": staged[0]}, FUSED_DQ
    walked.issuing(streams, keys_first(walked) + fused, *streamed, first=streamed[0], lefts=(lefts,),
                   ready=tuple(ready), given_back=tuple(name for name in streams if stats.owns(name)),
                   shares={} if walked.pairs_product else {placed.DK: shares[0], placed.DV: shares[1]})


def _resident_loaded(walk: _Backward, refs: tuple, held: tuple, place: tuple, at: tuple, *, staged,
                     issued) -> None:
    """A dK/dV program's resident tiles copied in (`issued` by the warpgroup that copies them): its keys and
    values (`refs`, into `held`'s slots against its barriers) at its holder's key block from `at`'s
    `(pair_first, holder)` (`_query_tile_loaded`), and a fused pair's dQᵀ left from its `staged`
    allocations (`_pair_keys_loaded`)."""
    family, (pair_first, holder) = walk.program.family, at
    k_smem, v_smem, k_loaded, v_loaded = held
    _query_tile_loaded(family, refs, (k_smem, v_smem), (k_loaded, v_loaded), place,
                       pair_first + holder * walk.program.tiles.block_k, holder, issued=issued)
    if family.pairs_product and walk.fused:
        _pair_keys_loaded(family, refs[0], tuple(staged[4:]), place, pair_first, issued=issued)


def _pair_keys_loaded(family: mosaic.Family, k_ref, scoped: tuple, place: tuple, pair_first, *,
                      issued=True) -> None:
    """A fused pair's dQᵀ left (`placed.PAIR_KEYS`): each key block of the pair from `pair_first` copied
    into its slot, each CTA its half of the block's columns (`rings.Split` along them) against the block's
    barrier, which the leader's product warp awaits (`_keys_first_issued`)."""
    (pair_keys, loaded), (row, head) = scoped, place
    _, block_k, half = pair_keys.shape

    def view(block: int):
        rows = pl.ds(pair_first + block * block_k, block_k)
        width = half * family.cluster
        return rings.Split(k_ref.at[head_slice(family, row, head, rows, k_ref.dtype, width=width)], 1)

    family.loaded(tuple((view(block), pair_keys.at[block], loaded.at[block])
                        for block in range(family.cluster)), issued=issued)


def _query_streams(family: mosaic.Family, streams, named: dict, score: tuple, row, head, *,
                   heads: int, shares: tuple, stats: _StatisticsLayout, stat_refs,
                   tile: Callable | None = None) -> tuple[dict, dict]:
    """A dK/dV program's views of its query streams at `head` (`_query_views`) and its streams opened with
    them."""
    views = _query_views(family, named, score, row, head, heads=heads, shares=shares, stats=stats,
                         stat_refs=stat_refs, tile=tile)
    return views, family.opened(streams, views)


def _query_views(family: mosaic.Family, named: dict, score: tuple, row, head, *, heads: int, shares: tuple,
                 stats: _StatisticsLayout, stat_refs, tile: Callable | None = None) -> dict:
    """A dK/dV program's views of its query streams at `head` (`named`'s refs, `_views_of`; a pair's at its
    column `shares`, `_paired_views`) beside those of its score hook's parameters that ride them (`score`,
    their refs and kinds: `score_views`, at the program's key tile) and of the query tiles' row statistics
    it streams (`stats.views`); a step's at its query tile `tile`'s where the walk is indexed
    (`indexed_views`, `_Program.reader_walk`)."""
    refs, kinds = score
    views = _views_of(family, named, row, head, heads=heads)
    views |= stats.views(stat_refs, row, head)
    if family.pairs_product:
        views = _paired_views(views, shares, stats)
    if riding(family, kinds, "queries"):
        views |= score_views(family, refs, kinds, "queries", row, head, family.program_index("k_tiles"))
    return indexed_views(views, tile)


def key_head_walks(family: mosaic.Family, kinds: tuple, group: int, programs: int, *, fused: bool
                   ) -> tuple[bool, int, bool]:
    """How a dK/dV launch of `programs` key heads' programs takes its key head's `group` of query heads:
    whether a TPU core's walks them apart into one key head's sums (`group_dkv`), how many a program walks in
    turn (`walked_group`), and whether it writes one copy of dK and dV a key head (`by_key`), else one a query
    head, which XLA sums past it (`summed_heads_seconds`)."""
    group_dkv = group > 1 and not family.budgets_registers and not fused and Kind.KEY not in kinds
    walked = walked_group(family, group, kinds, programs, fused=fused)
    return group_dkv, walked, group_dkv or walked > 1


def summed_heads_seconds(config: BackwardTiles, kinds: tuple, arguments: Mapping, target: targets.GpuTarget
                         ) -> float:
    """The seconds of XLA's pass past the dK/dV launch of `config` and the call's `arguments` writing one
    fp32 copy of dK and dV a query head (`key_head_walks`' `by_key` False) summing each key head's group of
    them: its copies read and its sums written at the device's rate (`GpuTarget.memory_rate`) beside a
    launch's fixed seconds, its keys padded as its launch's are (`_padded`, whose programs `key_head_walks`
    counts); none where it writes one a key head, where its one launch walks its queries first
    (`BackwardTiles.queries_first`: no dK/dV launch of its own) or its target states no rate. A B200's pair
    walk of a full width-128 call (32 query heads over 8, 4096 tokens) took its query heads apart, its key
    heads' 128 programs short of 148 multiprocessors, priced 29% under the one-CTA walk that sums them in its
    walk, and ran 3.9% slower."""
    query, key, value = (arguments[name] for name in ("query", "key", "value"))
    batch, _, heads, width = query.shape
    tiles, (_, keys) = config.dkv, _padded(query.shape[1], key.shape[1], config)
    kv_heads, family = key.shape[2], bundle_of(tiles, query.dtype, target=target)
    pair = holders(family, tiles.consumers) * tiles.block_k
    *_, by_key = key_head_walks(family, kinds, heads // kv_heads, batch * kv_heads * (keys // pair),
                                fused=config.fused)
    if config.queries_first or by_key or heads == kv_heads or not target.memory_rate:
        return 0.0
    columns = width + value.shape[-1]
    read, written = (4 * batch * keys * count * columns for count in (heads, kv_heads))
    return (read + written) / target.memory_rate + (target.fixed_seconds or 0.0)


def walked_group(family: mosaic.Family, group: int, kinds: tuple, programs: int, *, fused: bool) -> int:
    """The query heads a keys-first program walks in turn, one where it walks its own alone: its key head's
    `group` where a fused walk's consumers feed their own rings (`split_queries`, dK/dV summed across them
    in its registers) or its products are placed on a role keys first (`placed.Tcgen05KeysFirst`, summed in
    its tensor memory), stored once a key head, where each head's fp32 copy, summed by XLA past the launch,
    read and wrote the group's (an H100's width-128 GQA step at H32/KV8, B2 S8192: 1.07 GB a layer), and
    its key heads' `programs` alone fill the GPU's multiprocessors, a pair's each of its cluster's CTAs (a
    B200's width-128 call at H32/KV8, B1 S4096: 128 pairs, 256 CTAs on its 148, which its count of pairs
    alone left apart)."""
    target = generation.gpu_target()
    fed = fused and family.budgets_registers and split_queries(family)
    keyed = isinstance(family, placed.Tcgen05KeysFirst)
    ctas = programs * (family.cluster if family.pairs_product else 1)
    takes = (fed or keyed) and Kind.KEY not in kinds and ctas >= (target.multiprocessors or 0)
    return group if group > 1 and takes else 1


def _consumer_step(walk: _Backward, place: tuple, k_first, index: int, holder: int, part: tuple, stage,
                   shares: tuple, *, refs: tuple, statistics, query_first: bool, tile: Callable | None = None,
                   stat_rings: Mapping = MappingProxyType({}),
                   q_rotary_refs: tuple | None = None) -> Callable:
    """A dK/dV consumer's step over the keys from `k_first` (`_dkv_step`, or `_placed_step` when products
    are placed on a role, reading the statistics it streams from `stat_rings`), binding coordinates, hook
    parameters, tile gradient stores, resident K/V, and fused dQ adds; a step's query tile `tile`'s where the
    walk is indexed (`_Program.reader_walk`)."""
    tile_refs, tile_stage, spans_of, drop_of, score_refs, k_smem, v_smem, dq_ref, fused_stages = refs
    family = walk.program.family
    row, head = place
    # The key block's parameters held across the walk, read once (`held_params`), each query tile's of the
    # queries' stream its step's, the consumer's queries of the slot (`_score_params`); a placed walk's
    # stream none (`streams_operands`).
    block_k = walk.program.tiles.block_k
    params_of = functools.partial(
        _score_params, family, score_refs, walk.kinds, row, head, k_first=k_first, keys_first=True,
        held=held_params(family, score_refs, walk.kinds, row, head, k_first, block_k, along="queries"),
        streamed=riding(family, walk.kinds, "queries"), at=(0, part[0]))
    store_tiles = functools.partial(_tiles_stored, family, tile_refs, tile_stage, place, k_first, index,
                                    query_first=query_first)
    if family.places_on_role:
        coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first, keys_first=True,
                                      draw=None)
        added = (_PlacedDq(walk, dq_ref, tuple(fused_stages), place, tile=tile, q_rotary_refs=q_rotary_refs)
                 if walk.fused else None)
        # Its first column share's the key's and the tiles' gradients, as `_dkv_step`'s (`_graded`).
        return functools.partial(_placed_step, walk, statistics, coords_of, params_of, added, store_tiles,
                                 keyed=shares[0][0] == 0, tile=tile, stat_rings=stat_rings)
    coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first, keys_first=True,
                                  draw=None if drop_of is None else drop_of.draw(row, head))
    def _adds(part, q_first):
        staged, out_stage = fused_stages
        family.staged(part, staged.at[index])
        held = k_smem.at[holder]
        _dq_added(walk, dq_ref, out_stage, place, index, q_first,
                  family.product(staged.at[index].transpose((1, 0)), held,
                                 (part.shape[1], held.shape[-1])),
                  q_rotary_refs=q_rotary_refs)

    return functools.partial(_dkv_step, walk, (k_smem.at[holder], v_smem.at[holder]), statistics, coords_of,
                             params_of, store_tiles, shares, part, stage, _adds if walk.fused else None,
                             tile=tile)


def dq_channel_spans(family: mosaic.Family, width: int) -> tuple[tuple[int, int], ...]:
    """Logical `(first_col, count)` channel shares each consumer or CTA writes whole in fused dK/dV
    (`_dkv_step` / `_PlacedDq.added`), shared by backward rotary admission and store geometry."""
    if not family.places_on_role:
        return ((0, width),)
    if family.pairs_product:
        half = placed.PAIRED_DQ_WIDTH // family.cluster
        return tuple((cta * half, half) for cta in range(family.cluster))
    first, spans = 0, []
    for half_w in dq_halves(width):
        spans.append((first, half_w))
        first += half_w
    return tuple(spans)


def _dkv_launched(walk: _Backward, launch, operands: tuple, graded: list[Kind], buffers: list,
                  groups: tuple, *, dq_shape: tuple[int, int, int, int], query_first: bool,
                  dkv_heads: int) -> tuple[jax.Array, ...]:
    """Run `launch` with stacked zero gradient refs (and optional fused dQ ref) and unlayout outputs."""
    family = walk.program.family
    operands = (*(head_layout(family, arr) for arr in operands[:4]), *operands[4:])
    # Each gradient's rows the queries' (`_graded`'s buffers, each a call's row first).
    grads = stacked.zeros(buffers, groups, *operands[:4], rows=0)
    if not walk.fused:
        dk, dv = launch(*operands, *grads)
        sides = stacked.read(grads, groups)
        if (copies := key_copies(family, walk.consumers)) > 1:
            sides = [side.reshape(*side.shape[:-1], copies, -1).sum(-2) if kind is Kind.KEY else side
                     for side, kind in zip(sides, graded, strict=True)]
        if not query_first:
            sides = _keys_last(sides, graded)
        return head_unlayout(family, dk, dkv_heads), head_unlayout(family, dv, dkv_heads), *sides
    batch, queries, heads, width = dq_shape
    copies = walk.consumers if walk.interpret else 1
    dq_axes = head_slice(family, batch, heads, queries, jnp.float32)
    # A pair's dQᵀ, as its reducer adds it, the head's columns before its queries (`_PlacedDq._view`):
    # tensor memory's rows, which no store of the pair's transposes, a TMA add's box its queries innermost.
    restored = (0, 1, 3, 2) if head_first(family, jnp.float32) else (0, 3, 1, 2)
    dq_axes, dq_order = (((batch, heads, width, queries), restored) if family.pairs_product
                         else ((*dq_axes, width), None))
    dq = launches.filled_ref((copies, *dq_axes), jnp.float32, *operands[:4], rows=1)
    dk, dv = launch(*operands, dq, *grads)
    summed = stacked.added(dq)
    return (head_unlayout(family, summed if dq_order is None else jnp.transpose(summed, dq_order), heads),
            head_unlayout(family, dk, dkv_heads), head_unlayout(family, dv, dkv_heads))
