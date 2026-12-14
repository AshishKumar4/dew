"""Mosaic GPU/TPU queries-first fused backward launch (dQ, dK, and dV in one kernel)."""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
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
    flat_adds,
    mosaic,
    mosaic_sm80,
    outputs,
    resources,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import Dropout
from dew.nn.kernels.templates.attention_mosaic_program import (
    PAST_REACH,
    STATISTICS,
    BackwardTiles,
    TileWalk,
    _coords,
    _rows,
    _Spans,
    _streamed,
    _views_of,
    bounding_keys,
    dq_shared,
    head_first,
    head_flat,
    head_layout,
    head_slice,
    head_unlayout,
    launch_scope,
    reducing,
    shared_swizzle,
    staged_parts,
    streamed_statistics_order,
    transposed_swizzles,
)
from dew.nn.kernels.templates.attention_mosaic_registers import dq_strip_width
from dew.nn.kernels.templates.attention_mosaic_scores import (
    _Backward,
    _dq_added,
    _parts_dq,
    _rescaled_parts,
    _splits_scores,
    _tile_scores,
    batch_head,
    k_working_bytes,
    launch_grid,
    uses_anchor_key,
)


@dataclasses.dataclass(frozen=True)
class FusedStaging:
    """Shared-memory staging plan for `_fused_launch` and `MosaicBackward._scopes`. `lent`: where shared
    memory holds one fp32 stage buffer of a chunk of dQ's columns but not two, each consumer's weights' stage
    (a tile of the same bytes) is its adds' second, free once dV, issued before dQ's product, has read it, in
    place of two buffers of half the columns: no chunk waits on another's reduce, each step's weights staged
    once every add before them is read."""

    streamed: int
    typed: bool
    allocations: tuple[list, dict | mosaic_sm80.Pipeline, list]
    shared: bool
    dq_chunk: int
    fused_across: bool = False
    lent: bool = False
    flat: bool = False
    """Its dQ adds a thread's registers at a time into a permuted accumulator (`flat_adds`), compiled and
    lent alone: its stage and the lent view at `flat_adds.STAGED`, the launch's dQ of
    `flat_adds.permuted_shape`."""


def dq_summed(family: mosaic.Family, consumers: int) -> bool:
    """Whether paired consumers sum dQ before one atomic add (element-wise add families without shared
    staging)."""
    return consumers > 1 and family.walks_streamed and not family.adds_through_shared


@dataclasses.dataclass(frozen=True)
class DqShare:
    """A fused consumer's score-cotangent tile, key columns, and optional cross-consumer exchange."""

    tile: Any
    keys: Any
    own: pl.Slice | None = None
    exchange: mosaic.Exchange | None = None

    @property
    def cotangents(self):
        return self.tile if self.own is None else self.tile.at[:, self.own]

    @property
    def columns(self) -> int:
        return self.keys.shape[-1]

    def claim(self) -> None:
        if self.exchange is not None:
            self.exchange.claim()

    def publish(self) -> None:
        if self.exchange is not None:
            self.exchange.publish()


def fused_reduces(family: mosaic.Family, config: BackwardTiles, reduced: int) -> bool:
    """Shared keys need scratch for the exchange. Avoid double-charging implicit warpgroup reductions."""
    return ((config.shared_keys and not family.operands_in_registers)
            or (bool(reduced) and not family.warpgroup_reduction_scratch))


def staging_fits(family: mosaic.Family, config: BackwardTiles, reduced: int,
                 target: targets.GpuTarget | None, products: tuple | None = None) -> Callable[[tuple], bool]:
    limit = (generation.gpu_target() if target is None else target).shared_limit
    reduces = fused_reduces(family, config, reduced)

    def fits(allocations: tuple) -> bool:
        return limit is None or resources.shared_bytes(
            family, launch_scope(family, allocations, reduced, reduces=reduces, products=products)) <= limit

    return fits


def fit_streamed[A: tuple](count: int, allocate: Callable[[int], A],
                           fits: Callable[[tuple], bool]) -> tuple[int, A]:
    """Stream the longest prefix of query statistics the launch can hold."""
    while count:
        if fits(allocations := allocate(count)):
            return count, allocations
        count -= 1
    return 0, allocate(0)


def _coalesced_widths(block_q: int, block_k: int, dq_chunk: int) -> tuple[int, ...]:
    """Whole sectors and whole warpgroup tiles for dQ and dK/dV atomic adds."""
    rows = math.gcd(block_q, block_k)
    widths = dict.fromkeys(math.gcd(dq_chunk, cap) for cap in (64, 32))
    return tuple(cols for cols in widths if cols >= 16 and (rows * cols) % 128 == 0)


def _uses_added_across(family: mosaic.Family, consumers: int, block_q: int,
                       add_width: int | None) -> bool:
    """Whether a paired element-wise fused launch sums and adds dQ through one shared `(8, 8)`-tiled
    staging (`CpAsync.added_across`) instead of `across.summing` plus single-consumer `CpAsync.added`."""
    return (dq_summed(family, consumers) and add_width is not None
            and isinstance(family, mosaic_sm80.CpAsync)
            and family.adds_across((block_q, add_width), consumers))


def fused_staging(family: mosaic.Family, config: BackwardTiles, width: int, dtype, stages: int, *,
                  head: int | None, reduced: int, grouped: bool, rounded: bool, anchored: bool = True,
                  target: targets.GpuTarget | None = None, keys: int | None = None,
                  interpret: bool = False, lends: bool = False, folded: bool = False) -> FusedStaging:
    """Resolve fused backward SMEM staging (coalesced/double-buffered dQ, streamed stats, typed dK/dV);
    `lends`: its steps stage their weights and issue dV ahead of dQ (`_splits_scores`), so a single dQ stage
    buffer takes the weights' stage as its second (`FusedStaging.lent`)."""
    fits = staging_fits(family, config, reduced, target)
    active = streamed_statistics_order(anchored=anchored, folded=folded) if family.copies_vectors else ()
    held = family.adds_through_shared
    stage_width = stores.staged_columns(width, (jnp.float32,)) if held and width <= 128 else width
    # A consumer's add takes its share of dQ's columns where its program shares them (`dq_shared`).
    shared = dq_shared(family, config, width, dtype, head=head, keys=keys)
    added = width // config.consumers if shared else width
    dq_chunk = width if shared else dq_strip_width(family, width, dtype)

    def allocate(count: int, *, depth: int = stages, buffers: int = 1, chunk: int = stage_width,
                 add: int | None = None, typed: bool = False, lent: bool = False):
        return _fused_allocations(family, config, width, dtype, depth, shared=shared, streamed=count,
                                  typed=typed, grouped=grouped, anchored=anchored, buffers=buffers,
                                  stage_width=chunk, add_width=add, dq_chunk=dq_chunk, interpret=interpret,
                                  lent=lent, folded=folded, flat=flat_adds_of(lent))

    def flat_adds_of(lent: bool) -> bool:
        # A step's dQ adds as two buffers' quads, its stage's and the lent one's (`flat_adds`), compiled.
        return lent and not interpret and added == 2 * stage_width

    # The weights' stage a second dQ buffer of the same bytes (its rows' as one chunk's fp32 columns), the
    # union of the two allocating nothing more: half the chunks two narrower buffers take, and none waiting on
    # another's reduce.
    lendable = (lends and held and not shared and stage_width < added and staged_parts(dtype) == 1
                and config.block_k * jnp.dtype(dtype).itemsize == stage_width * 4)
    buffers, chosen_width = 1, stage_width
    add_width: int | None = None
    allocs = None
    streamed = 0
    if not held:
        # Pick the coalesced add at base depth so a deeper ring cannot shrink the add to fit.
        for candidate_add in _coalesced_widths(config.block_q, config.block_k, dq_chunk):
            trial = allocate(0, depth=min(stages, 2), add=candidate_add)
            if fits(trial):
                add_width = candidate_add
                if stages <= 2:
                    allocs = trial
                break
        if allocs is None:
            allocs = allocate(0, add=add_width)
    elif stage_width < added and config.block_q >= config.block_k and not lendable:
        # Two half-width buffers still need a 64-byte swizzle for TMA.
        half = stage_width // 2
        narrow = half >= swizzling.swizzle_columns(jnp.float32, 64)
        for candidate in (stage_width, half) if narrow else (stage_width,):
            trial = allocate(len(active), buffers=2, chunk=candidate)
            if fits(trial):
                buffers, chosen_width, streamed, allocs = 2, candidate, len(active), trial
                break
    lent = lendable and buffers == 1
    if allocs is None:
        streamed, allocs = fit_streamed(len(active), functools.partial(allocate, lent=lent), fits)
    typed = False
    if not grouped and rounded:
        typed_allocs = allocate(streamed, buffers=buffers, chunk=chosen_width, add=add_width, typed=True,
                                lent=lent)
        if fits(typed_allocs):
            typed, allocs = True, typed_allocs
    fused_across = _uses_added_across(family, config.consumers, config.block_q, add_width)
    return FusedStaging(streamed=streamed, typed=typed, allocations=allocs, shared=shared,
                        dq_chunk=dq_chunk, fused_across=fused_across, lent=lent, flat=flat_adds_of(lent))


def walked_sums(walk: _Backward, streams, views, reach: tuple, streamed: tuple, index, segments,
                shapes: tuple, *, scaled: bool, common: bool = False) -> tuple[jax.Array, jax.Array]:
    """Run consumer `index`'s fused/coop walk over `reach`, restoring fp16 scales and query prescale."""
    family = walk.program.family
    start = (jnp.float32(-jnp.inf),) * 2 if scaled else ()
    scales, (dk, dv) = family.walk_own(
        streams, views, reach, streamed, index,
        lambda streams, lo, hi, counted: family.walk(streams, segments(lo, hi), start, shapes, walk.interpret,
                                                     first=counted), common=common)
    if scales:
        dv, dk = (algebra.running_restored(sums, scale) for sums, scale in zip((dv, dk), scales, strict=True))
    if walk.prescaled_queries:
        dk = dk * jnp.float32(1.0 / walk.spec.prescale)
    return dk, dv


def stream_blocks(block_q: int, width: int, dtype, streamed: int, *, anchored: bool,
                  folded: bool = False) -> dict:
    """Stream block specs for queries, output cotangents, and the first `streamed` per-row statistics."""
    return {"queries": ((block_q, width), dtype), "douts": ((block_q, width), dtype),
            **{name: ((block_q,), STATISTICS[name])
               for name in streamed_statistics_order(streamed, anchored=anchored, folded=folded)}}


def refill_names(family: mosaic.Family, stages: int, streamed: int, *, anchored: bool,
                 folded: bool = False) -> tuple[str, ...]:
    """Stream names a one-slot CpAsync step releases before dQ so the next step's copies overlap dQ."""
    if isinstance(family, mosaic_sm80.CpAsync) and stages == 1:
        return ("queries", "douts", *streamed_statistics_order(streamed, anchored=anchored, folded=folded))
    return ()


def add_dq_strips(k_smem, columns: int, dq_chunk: int, compute: Callable, add_dq: Callable, q_first, *,
                  whole: pl.Slice | None = None) -> None:
    """Compute and add a query tile's dQ over `columns` of `k_smem`, in `dq_chunk`-column strips when
    narrower than `columns`; `whole` slices a consumer's columns out of shared keys
    (`attention_mosaic_coop._coop_step`), else `k_smem` already holds the consumer's `columns` from column 0
    (`_fused_step`)."""
    if dq_chunk < columns:
        for col in range(0, columns, dq_chunk):
            span = pl.ds(col, dq_chunk) if whole is None else pl.ds(whole.start + col, dq_chunk)
            strip = span if whole is not None else (span, columns)
            add_dq(q_first, compute(k_smem.at[:, span], dq_chunk), strip)
    else:
        rhs = k_smem if whole is None else k_smem.at[:, whole]
        add_dq(q_first, compute(rhs, columns))


def _fused_allocations(family: mosaic.Family, config: BackwardTiles, width: int, dtype, stages: int, *,
                       shared: bool, stage_width: int, dq_chunk: int, streamed: int = 0,
                       typed: bool = False, grouped: bool = False, anchored: bool = True, buffers: int = 1,
                       add_width: int | None = None, interpret: bool = False, lent: bool = False,
                       folded: bool = False, flat: bool = False
                       ) -> tuple[list, dict | mosaic_sm80.Pipeline, list]:
    """Scoped shared-memory, stream, and post-walk allocations for `_fused_launch` (`lent`: the staged
    weights and cotangents beside their fp32 view, one union, `FusedStaging.lent`; `flat`: the dQ stage and
    that view at `flat_adds.STAGED`, `FusedStaging.flat`)."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    held = family.adds_through_shared
    summed = dq_summed(family, consumers)
    fused_across = _uses_added_across(family, consumers, block_q, add_width)
    # Double buffering lets RingFamily.added overlap consecutive TMA reductions.
    rows = max(block_q, block_k)
    add_consumers = 1 if summed else consumers
    # A flat add's buffers at the swizzle it declares them at (`flat_adds.STAGED`), which its own stores
    # address past and the launch's other stores through them read.
    added_swizzle = flat_adds.STAGED if flat else None
    if held:
        staging = [family.staged_memory((consumers, buffers, rows, stage_width) if buffers > 1
                                        else (consumers, rows, stage_width), jnp.float32, added_swizzle)]
    elif add_width is not None and not fused_across:
        staging = [family.added_staging((add_consumers, block_q, add_width))]
    else:
        staging = []
    kv_swizzles = transposed_swizzles(config, "keys", "values")
    staged_swizzle = (family.relay_swizzle if (family.relay_shape(block_q, block_k)
                      or (family.operands_in_registers and jnp.dtype(dtype).itemsize == 2)) else None)
    keys = ((consumers, block_k), kv_swizzles.get("keys"))
    # A consumer's weights and score cotangents (fp16's two parts each), or where its program shares dQ its
    # weights alone, beside the cotangents' one tile.
    staged_shape = (consumers, 2 * staged_parts(dtype), block_q, block_k)
    staged = [family.staged_memory(staged_shape, dtype, staged_swizzle)]
    if lent:
        staged = [plgpu.RefUnion(staged[0], family.staged_memory((*staged_shape[:-1], stage_width),
                                                                 jnp.float32, added_swizzle))]
    swizzles = None
    if shared:
        # The keys, the cotangents' tile and the queries a product reads beside them at the swizzle their
        # share's slices take (`shared_swizzle`), stated where narrower than inference's widest.
        swizzle = shared_swizzle(config, width, dtype)
        stated_swizzle = None if swizzle == swizzling.SWIZZLE_BYTES else swizzle
        keys = ((consumers * block_k,), stated_swizzle)
        staged = [family.staged_memory((consumers, 1, block_q, block_k), dtype, staged_swizzle),
                  family.staged_memory((block_q, consumers * block_k), dtype, stated_swizzle)]
        swizzles = ({"queries": stated_swizzle}
                    if stated_swizzle is not None and not family.operands_in_registers else None)
    if fused_across and isinstance(family, mosaic_sm80.CpAsync) and add_width is not None:
        sum_allocs = tuple(family.added_across_allocations((block_q, add_width), consumers,
                                                           interpret).values())
    elif summed:
        sum_allocs = tuple(across.summing((block_q, dq_chunk), consumers).values())
    else:
        sum_allocs = ()
    scoped = [family.staged_memory((*keys[0], width), dtype, keys[1]),
              family.staged_memory((consumers, block_k, width), dtype, kv_swizzles.get("values")),
              *staged,
              *staging,
              family.load_barriers(consumers), family.load_barriers(consumers),
              *sum_allocs,
              *(family.exchange(consumers) if shared else ())]
    blocks = stream_blocks(block_q, width, dtype, streamed, anchored=anchored, folded=folded)
    if typed:
        after = [family.staged_memory((consumers, block_k, width), dtype)]
    elif held:
        after = []
    elif grouped:
        reuse_dq = (add_width is not None and not fused_across
                    and add_consumers == consumers and block_q == block_k)
        after = ([] if add_width is None or reuse_dq
                 else [family.added_staging((consumers, block_k, add_width))])
    else:
        after = [family.staged_memory((consumers, block_k, width), jnp.float32)]
    # Every stream a step reads joined under one barrier pair (`rings.joined`, CUTLASS's PipelineTmaAsync):
    # each step's loads awaited once and its slots given back once.
    return scoped, family.streams(blocks, stages, consumers, swizzles=swizzles, joined=tuple(blocks)), after


def _fused_step(walk: _Backward, resident: tuple, rows_of, staged, share: DqShare, coords_of, whole, add_dq,
                dq_chunk: int, release_names: tuple[str, ...], index, slots, carry, accumulators, *,
                masked: bool | None = None, lent: bool = False):
    """Queries-first fused backward step for query tile `index`; `lent`, its weights' stage the last step's
    second dQ buffer (`FusedStaging.lent`), staged once every add is read."""
    family, tiles = walk.program.family, walk.program.tiles
    shape = (tiles.block_q, tiles.block_k)
    dk_acc, dv_acc = accumulators
    q_slot, do_slot = slots["queries"], slots["douts"]
    q_first = index * tiles.block_q
    coords = functools.partial(coords_of, q_first, read=walk.places_read(masked=masked))
    if q_slot.dtype == jnp.float16:
        return _sixteen_step(walk, resident[0], staged, add_dq, dq_chunk, release_names, slots, carry,
                             accumulators, q_first,
                             _tile_scores(walk, (q_slot, do_slot), resident, rows_of(slots, q_first), coords,
                                          whole(index), shape, masked=masked, whole_operands=True))
    cotangents, dq_shape = share.cotangents, (tiles.block_q, share.columns)
    if _splits_scores(walk):
        def weights_staged(narrowed):
            if lent:
                family.store_wait(0)
            family.staged(narrowed, staged.at[0])

        _, part = _tile_scores(
            walk, (q_slot, do_slot), resident, rows_of(slots, q_first), coords, whole(index), shape,
            masked=masked, on_weights=weights_staged,
            after_weights=lambda: family.looped_products(dv_acc, staged.at[0].transpose((1, 0)), do_slot))
        # Split, its consumers' dQ their own (`_Backward.overlapped`: a step sharing dQ holds its scores
        # unsplit), no exchange.
        family.staged(part, cotangents)
        _, dq = family.product_with(
            share.tile, share.keys, dq_shape,
            lambda: family.looped_products(dk_acc, cotangents.transpose((1, 0)), q_slot))
        add_dq(q_first, dq)
        return carry, (dk_acc, dv_acc)
    narrowed, part = _tile_scores(walk, (q_slot, do_slot), resident, rows_of(slots, q_first), coords,
                                  whole(index), shape, masked=masked)
    share.claim()
    # Stage P and dS under one proxy fence so narrowed and part free before their products.
    with family.staged_together():
        family.staged(narrowed, staged.at[0])
        family.staged(part, cotangents)
    share.publish()
    return carry, staged_products(walk, accumulators, (staged.at[0], cotangents), (q_slot, do_slot),
                                  (share.tile, share.keys, share.columns, dq_chunk), add_dq, q_first,
                                  slots, release_names, looped=True)


def staged_products(walk: _Backward, accumulators: tuple, staged: tuple, operands: tuple, dq: tuple, add_dq,
                    q_first, slots, release_names: tuple[str, ...], *, looped: bool,
                    whole: pl.Slice | None = None, overlap_douts: bool = False) -> tuple:
    """Issue a fused tile's three products and add dQ as soon as its columns are ready."""
    family = walk.program.family
    weights, cotangents = (ref.transpose((1, 0)) for ref in staged)
    q_slot, do_slot = (operand if whole is None else operand.at[:, whole] for operand in operands)
    dq_lhs, keys, columns, chunk = dq
    dk, dv = accumulators
    strips = chunk < columns or bool(release_names)
    issue = family.looped_products if looped or strips else family.products
    if not strips and family.products_overlap and not family.operands_in_registers and not walk.interpret:
        # A one-slot dO ring must release its slot once dV finishes. Start dV before dQ
        # so waiting for all but the newest group releases dO while dQ still runs.
        if overlap_douts:
            issue(dv, weights, do_slot)

        def issue_dkv():
            if overlap_douts:
                family.settled(1)
                slots.release("douts")
            else:
                issue(dv, weights, do_slot)
            issue(dk, cotangents, q_slot)

        rhs = keys if whole is None else keys.at[:, whole]
        _, tile = family.product_with(dq_lhs, rhs, (walk.program.tiles.block_q, columns), issue_dkv)
        add_dq(q_first, tile)
        return accumulators

    # On tcgen05, dK and dV stay in tensor memory. Issue them before the fresh dQ
    # product so its commit and wait cover all three before dQ leaves tensor memory.
    dv = issue(dv, weights, do_slot)
    if overlap_douts and not strips:
        slots.release("douts")
    dk = issue(dk, cotangents, q_slot)
    for name in release_names:
        slots.release(name)
    # Once dK and dV release their slots, a shared-keys strip can load all its
    # fragments together without also holding the two other products' operands.
    product = family.looped_product if looped or (chunk == columns and strips) else family.product
    add_dq_strips(keys, columns, chunk, lambda rhs, cols: product(
        dq_lhs, rhs, (walk.program.tiles.block_q, cols)), add_dq, q_first, whole=whole)
    return dk, dv


def _sixteen_step(walk: _Backward, k_smem, staged, add_dq, dq_chunk: int, release_names: tuple[str, ...],
                  slots, carry, accumulators, q_first, operands: tuple[jax.Array, jax.Array]):
    """fp16 fused backward step splitting weights/cotangents into two running-scaled fp16 parts."""
    tiles = walk.program.tiles
    q_slot, do_slot = slots["queries"], slots["douts"]
    (dk_acc, dv_acc), exponents, issued = accumulators, [], []
    for (acc, rhs, first), exponent, left in zip(((dv_acc, do_slot, 0), (dk_acc, q_slot, 2)), carry,
                                                 operands, strict=True):
        exponent, shift, parts = algebra.running_parts(left, exponent)
        issued.append(_rescaled_parts(walk, acc, shift, rhs, (staged.at[first], staged.at[first + 1]),
                                      parts))
        exponents.append(exponent)
    for name in release_names:
        slots.release(name)
    width = k_smem.shape[-1]
    add_dq_strips(
        k_smem, width, dq_chunk,
        lambda rhs, cols: _parts_dq(walk, (staged.at[2], staged.at[3]), rhs,
                                    (tiles.block_q, cols), exponents[1]),
        add_dq, q_first)
    return tuple(exponents), (issued[1], issued[0])


def _fused_out(family: mosaic.Family, sums: tuple, views: tuple, index, rows: int, stage, *, grouped: bool,
               interpret: bool) -> None:
    """Emit a fused consumer's dK and dV sums (atomic add when GQA-grouped, else typed/fp32 store)."""
    if not interpret:
        family.store_wait(0)
    if stage is None:
        smem = None
    elif stage.ndim == 4:
        smem = stage.at[index, :, pl.ds(0, rows)] if grouped else stage.at[index, 0, pl.ds(0, rows)]
    else:
        smem = stage.at[index, pl.ds(0, rows)]
    if grouped:
        for value, view in zip(sums, views, strict=True):
            family.added(value, view, interpret, smem=smem)
    else:
        family.stored(tuple(value.astype(stage.dtype) for value in sums), views, smem=smem)


def _statistics(family: mosaic.Family, refs: list, row, head, block_q: int, *, streamed: int,
                anchored: bool = True, folded: bool = False) -> tuple[dict, Callable]:
    """Build streamed view map and per-tile `rows_of` loader for per-query `STATISTICS`."""
    by_name = dict(zip(STATISTICS, refs, strict=True))
    chosen = streamed_statistics_order(streamed, anchored=anchored, folded=folded)
    views = {name: (by_name[name].at[row, head], lambda j: (j,)) for name in chosen}
    streamed_names = frozenset(chosen)

    def rows_of(slots, first):
        def read(name, ref):
            return (family.rows_of(slots[name]) if name in streamed_names
                    else _rows(family, ref, row, head, first, block_q))
        return tuple(functools.partial(read, name, ref)
                     for name, ref in zip(STATISTICS, refs, strict=True))
    return views, rows_of


def opened_query_streams(family: mosaic.Family, streams, q_ref, do_ref, stat_refs, *, heads: int,
                         kv_heads: int, grid: tuple[int, ...], grid_names: tuple[str, ...], block_q: int,
                         streamed: int, anchored: bool, folded: bool = False) -> tuple:
    """Resolve `(row, head, key_head, rows_of, views, opened_streams)` shared by fused and coop launches."""
    row, head = batch_head(family, heads, grid, grid_names)
    key_head = lax.div(head, heads // kv_heads)
    statistics, rows_of = _statistics(family, stat_refs, row, head, block_q, streamed=streamed,
                                      anchored=anchored, folded=folded)
    views = {**_views_of(family, {"queries": q_ref, "douts": do_ref}, row, head, heads=heads), **statistics}
    return row, head, key_head, rows_of, views, family.opened(streams, views)


class _FusedProgram(NamedTuple):
    """A queries-first fused backward launch as `_fused_program` builds it: the launch, its dQ shape, its
    ungrouped dK/dV outputs' types (`fused_kernel`), whether it stores them typed, and the grouped sums'
    shapes and groups."""

    launch: Callable
    dq_shape: tuple
    kv_type: tuple
    typed: bool
    shapes: list
    groups: tuple
    flat: bool


def _fused_program(query, key, value, dout, spans: _Spans | None, drop: Dropout | None, *, walk: _Backward,
                   gated: bool, rounded: bool) -> _FusedProgram:
    """The queries-first fused backward's launch at `walk` (`_fused_launch`): `gated`, its whole program on
    a device predicate after its operands (`active != 0`), on a device writing dK/dV in place into one ref, a
    leading axis of the two (`fused_called`); `rounded`, dK/dV typed where they fit."""
    batch, queries, heads, width = query.shape
    keys_padded, kv_heads = key.shape[1], key.shape[2]
    program, consumers = walk.program, walk.consumers
    # Interpreted, each consumer adds into its own dQ copy, a leading axis as long as dK/dV's stacked pair:
    # the two refs one shape and dtype where its keys are as many as its queries (`mosaic.checked`).
    in_place = gated and not walk.interpret
    family = program.family
    summed = dq_summed(family, consumers)
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    pair, q_steps = consumers * block_k, queries // block_q
    stages = min(program.tiles.stages, q_steps)
    # A score hook's warpgroups' scratch, or fp16's running scale's (`staged_parts`).
    reduced = reducing(family, consumers, walk.reduces, scaled=staged_parts(query.dtype) > 1)
    anchored = uses_anchor_key(family, walk.dropped)
    grouped = heads != kv_heads
    plan = fused_staging(family, program.tiles, width, query.dtype, stages, reduced=reduced,
                         grouped=grouped, rounded=rounded, anchored=anchored,
                         head=None if walk.registered is None else walk.registered.width,
                         keys=bounding_keys(walk.spec.form, walk.spec.keys), interpret=walk.interpret,
                         lends=_splits_scores(dataclasses.replace(walk, overlapped=True)), folded=walk.folded)
    scoped, rings, after = plan.allocations
    # A step of consumers sharing dQ holds its scores unsplit (`_Backward.overlapped`).
    walk = dataclasses.replace(walk, overlapped=not plan.shared)
    columns = width // consumers if plan.shared else width
    leaves, treedef = jax.tree.flatten((spans, drop))
    kv_shape = ((batch, kv_heads, keys_padded, width) if head_first(family, jnp.float32)
                else (batch, keys_padded, kv_heads, width))
    shapes = [kv_shape] * 2
    groups = stacked.groups(shapes)
    grid, grid_names = launch_grid(
        family, heads, batch, keys_padded // pair, "k_tiles", causal=walk.spec.form == "causal",
        working_bytes=k_working_bytes(queries, width, value.shape[-1], query.dtype, dout.dtype, fused=True))
    def body(*refs, streams, after=None):
        (q_ref, k_ref, v_ref, do_ref, *stat_refs), refs = refs[:9], refs[9:]
        (spans_of, drop_of), refs = treedef.unflatten(refs[:len(leaves)]), refs[len(leaves) + gated:]
        if grouped or in_place:
            dq_ref, dkv_ref, *refs = refs
            dk_ref, dv_ref = stacked.views([dkv_ref], groups)
        else:
            dq_ref, dk_ref, dv_ref, *refs = refs
        held = _held_refs(refs, summed=summed, fused_across=plan.fused_across, shared=plan.shared,
                          lent=plan.lent)
        exchange = held.exchange()
        row, head, key_head, rows_of, views, streams = opened_query_streams(
            family, streams, q_ref, do_ref, stat_refs, heads=heads, kv_heads=kv_heads, grid=grid,
            grid_names=grid_names, block_q=block_q, streamed=plan.streamed, anchored=anchored,
            folded=walk.folded)
        pair_first = family.program_index("k_tiles") * pair
        reaches = [program.readers(pair_first + index * block_k, q_steps, spans_of, row)[:2]
                   for index in range(consumers)]
        # Where every consumer walks every streamed tile, a spans map's empty reach takes no part (a full or
        # causal call's reaches end at one static tile, so their bounds hold it either way): `_streamed`.
        streamed = _streamed(reaches, walked=(family.walks_streamed or plan.shared) and spans is not None)

        def walk_of(role, index):
            # `role` static where its program shares dQ (`mosaic.per_role`), `index` as the program runs it.
            k_first = pair_first + index * block_k
            resident, share = _resident(family, held, (k_ref, v_ref), (row, key_head), pair_first, width,
                                        role, index, columns=columns, exchange=exchange)
            lo, hi, whole = program.readers(k_first, q_steps, spans_of, row)
            if plan.shared:
                # Where its program's consumers share dQ: every step any of them reads, each step's
                # cotangents exchanged among them all, a tile none of its own keys sees masked whole
                # (FlashAttention 3's two warpgroups over one key block).
                lo, hi = streamed
            coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first,
                                          shape=(block_q, block_k),
                                          draw=None if drop_of is None else drop_of.draw(row, head))
            cols = (pl.ds(role * columns, columns), width) if plan.shared else None
            summing = held.summing
            lent = None if held.lent is None else held.lent.at[index, 0]
            adds = ((lambda q_first, dq, cols=cols: _dq_added(walk, dq_ref, held.out, (row, head), index,
                                                              q_first, dq, columns=cols, lent=lent,
                                                              flat=plan.flat))
                    if summing is None else
                    (lambda q_first, dq, cols=cols, s=summing: _dq_summed(walk, dq_ref, held.out, (row, head),
                                                                          s, q_first, dq, columns=cols)))
            release_names = refill_names(family, stages, plan.streamed, anchored=anchored, folded=walk.folded)
            step = functools.partial(_fused_step, walk, resident, rows_of, held.staged.at[index], share,
                                     coords_of, whole, adds, plan.dq_chunk, release_names, lent=plan.lent)
            shapes = ((block_k, width), (block_k, width))
            run = _walked_run(program, consumers, (pair_first, k_first), q_steps, spans_of)
            segments = functools.partial(program.segmented, step, run)

            # Its walk among the program's streamed tiles (`Family.walk_own`: a fed layout's every one, a tile
            # none of its keys sees masked whole); paired consumers' segments the same (`_walked_run`).
            dk, dv = walked_sums(walk, streams, views, (lo, hi), streamed, index, segments, shapes,
                                 scaled=staged_parts(query.dtype) > 1, common=summed)
            out_view = head_slice(family, row, key_head, pl.ds(k_first, block_k), dk_ref.dtype, width=width)
            outs = (dk_ref.at[out_view], dv_ref.at[out_view])
            finished = functools.partial(_fused_out, family, (dk, dv), outs, index, block_k, grouped=grouped,
                                         interpret=walk.interpret)
            (after or (lambda fn: fn(held.out)))(finished)

        def consumer(index):
            mosaic.per_role(index, consumers, walk_of) if plan.shared else walk_of(index, index)

        def producer():
            family.stream(streams, views, *streamed)

        family.scheduled(consumers, consumer, producer)

    def entry(*refs):
        run = functools.partial(family.scoped, functools.partial(body, *refs), *scoped, streams=rings,
                                after_walks=tuple(after))
        if gated:
            pl.when(family.scalar_of(refs[9 + len(leaves)]) != 0)(run)
        else:
            run()
    launch, dq_shape, kv_type = fused_kernel(walk, entry, (query, key, value), reduced, grid=grid,
                                             grid_names=grid_names, grouped=grouped, typed=plan.typed,
                                             shared=plan.shared, in_place=in_place, flat=plan.flat)
    return _FusedProgram(launch, dq_shape, kv_type, plan.typed, shapes, groups, plan.flat)


@tuning.lowered_once(("walk",))
def _fused_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                  drop: Dropout | None, folded: tuple | None = None, *, walk: _Backward
                  ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Queries-first fused backward launch returning fp32 dQ and dK/dV (typed when ungrouped and fitting).
    With `folded` (`(normalizer, centre, far)`, `attention_backward_algebra.folded_rows`), two launches
    into one call's outputs, each its whole program on a device predicate: the folded fast form's
    (`_Backward.folded`) where no row's normalizer reaches `FOLD_REACH`, else the 4-statistic form's at
    the same tiles, `far` choosing on the device, so no host waits on it (an XLA conditional reads its
    predicate on the host) and the untaken launch's programs return at once."""
    heads, kv_heads = query.shape[2], key.shape[2]
    family = walk.program.family
    plain = _fused_program(query, key, value, dout, spans, drop, walk=walk, gated=folded is not None,
                           rounded=walk.rounded)
    laid = tuple(head_layout(family, arr) for arr in (query, key, value, dout))
    leaves = jax.tree.leaves((spans, drop))

    def operands(rows: tuple, *active) -> tuple:
        return (*laid, *rows, key_index, *leaves, *active)

    if folded is None:
        runs = ((plain.launch, operands((peak, total, anchor, delta))),)
        chosen = None
    else:
        normalizer, centre, far = folded
        fold_walk = dataclasses.replace(walk, folded=True)
        fold = _fused_program(query, key, value, dout, spans, drop, walk=fold_walk, gated=True,
                              rounded=walk.rounded)
        if fold.typed != plain.typed:
            # One call's dK/dV, of one dtype: the launch that would type them stores them in fp32 too.
            if plain.typed:
                plain = _fused_program(query, key, value, dout, spans, drop, walk=walk, gated=True,
                                       rounded=False)
            else:
                fold = _fused_program(query, key, value, dout, spans, drop, walk=fold_walk, gated=True,
                                      rounded=False)
        beyond = far.astype(jnp.int32)[None]
        runs = ((fold.launch, operands((normalizer, normalizer, centre, centre), 1 - beyond)),
                (plain.launch, operands((peak, total, anchor, delta), beyond)))
        chosen = far if walk.interpret else None
    dq, dk, dv = fused_called(runs, (plain.shapes, plain.groups),
                              copies=walk.consumers if walk.interpret else 1, grouped=heads != kv_heads,
                              dq_shape=plain.dq_shape, kv_type=plain.kv_type, chosen=chosen)
    # The permuted blocks' rows and columns put back (`flat_adds`), queries ahead of heads.
    dq = (jnp.swapaxes(flat_adds.unpermuted(dq, query.shape[-1])[:, :, :query.shape[1]], 1, 2) if plain.flat
          else head_unlayout(family, dq, heads))
    return dq, head_unlayout(family, dk, kv_heads), head_unlayout(family, dv, kv_heads)


class _Held(NamedTuple):
    """Unpacked scoped refs for `_fused_launch`."""

    keys: Any
    values: Any
    staged: Any
    cotangents: Any
    out: Any
    loads: tuple
    summing: dict | None
    exchanged: tuple
    lent: Any = None

    def exchange(self) -> mosaic.Exchange | None:
        return mosaic.Exchange(*self.exchanged) if self.exchanged else None


def fused_kernel(walk: _Backward, entry: Callable, operands: tuple, reduced: int, *,
                 grid: tuple[int, int, int], grid_names: tuple[str, str, str],
                 grouped: bool, typed: bool, shared: bool, tmem: int = 0, in_place: bool = False,
                 flat: bool = False) -> tuple[Callable, tuple, tuple]:
    """Build the fused or shared-keys kernel, its dQ shape (`flat`: its heads' permuted blocks,
    `flat_adds.permuted_shape`) and its ungrouped dK/dV outputs' types (refs it writes in place,
    `in_place`, where it returns none)."""
    query, key, value = operands
    batch, queries, heads, width = query.shape
    program, consumers = walk.program, walk.consumers
    family, (block_q, block_k) = program.family, (program.tiles.block_q, program.tiles.block_k)
    keys_padded = key.shape[1]
    def grad_out(array: jax.Array):
        dtype = array.dtype if typed else jnp.float32
        b, s, h = (outputs.axis(array, index) for index in range(3))
        if head_flat(family, dtype, width):
            return outputs.output(dtype, b, s, h * width)
        return outputs.output(dtype, *((b, h, s) if head_first(family, dtype, width) else (b, s, h)), width)

    kv_type = () if grouped else (grad_out(key), grad_out(value))
    out_type = () if in_place else kv_type
    coop = program.tiles.shared_keys
    # A flat add's blocks every step's rows, its last tile's whole (`flat_adds.permuted_shape`).
    stepped = -(-queries // block_q) * block_q
    dq_shape = (query.shape if coop else (batch, heads, *flat_adds.permuted_shape(stepped, width)) if flat
                else (*head_slice(family, batch, heads, queries, jnp.float32), width))
    tile_walk = TileWalk((queries, keys_padded), (block_q, block_k), keyed=True,
                         holders=1 if coop else consumers, sharing=consumers if coop else 1,
                         common=not coop and (family.walks_streamed or shared))
    launch = walk.kernel(
        entry, query, out_type=out_type, grid=grid, grid_names=grid_names, tmem=tmem,
        name=("attention_dkv_shared" if coop
              else f"attention_dkv_fused{PAST_REACH}" if in_place and not walk.folded
              else "attention_dkv_fused"), reduced=reduced,
        reduces=fused_reduces(family, program.tiles, reduced), tile_walk=tile_walk,
        asymmetric=shared or grouped, widths=2 * (width + value.shape[-1]))
    return launch, dq_shape, kv_type


def _held_refs(refs: list, *, summed: bool, fused_across: bool, shared: bool, lent: bool) -> _Held:
    """A fused program's allocations, in `_fused_allocations`' order (`_Held`)."""
    exchanged, refs = (tuple(refs[-2:]), refs[:-2]) if shared else ((), refs)
    if fused_across:
        summing, refs = dict(zip(("staging", "meeting"), refs[-2:], strict=True)), refs[:-2]
    elif summed:
        summing, refs = dict(zip(("parts", "ready", "read"), refs[-3:], strict=True)), refs[:-3]
    else:
        summing = None
    k_smem, v_smem, staged, *rest, k_loaded, v_loaded = refs
    staged, lent_view = staged if lent else (staged, None)
    cotangents, *staging = rest if shared else (None, *rest)
    return _Held(k_smem, v_smem, staged, cotangents, staging[0] if staging else None, (k_loaded, v_loaded),
                 summing, exchanged, lent_view)


def _resident(family: mosaic.Family, held: _Held, kv_refs: tuple, place: tuple, pair_first, width: int,
              role, index, *, columns: int, exchange: mosaic.Exchange | None) -> tuple[tuple, DqShare]:
    """Consumer `role`'s resident keys and values (`index` as its program runs it), loaded, and its share of
    dQ (`DqShare`): where consumers share dQ (`exchange`), each awaits every other consumer's key load and
    takes its `columns` of dQ and keys' columns of the cotangents tile; elsewhere its own keys and staged
    cotangents."""
    k_loaded, v_loaded = held.loads
    block_k = held.values.shape[-2]
    row, key_head = place

    def kv_views(consumer):
        span = pl.ds(pair_first + consumer * block_k, block_k)
        return tuple(ref.at[head_slice(family, row, key_head, span, ref.dtype, width=width)]
                     for ref in kv_refs)

    def keys_of(consumer):
        return (held.keys.at[pl.ds(consumer * block_k, block_k)] if exchange is not None
                else held.keys.at[consumer])

    k_view, v_view = kv_views(index)
    family.loaded(((k_view, keys_of(role), k_loaded.at[index]),
                   (v_view, held.values.at[index], v_loaded.at[index])))
    resident = (keys_of(role), held.values.at[index])
    if exchange is None:
        return resident, DqShare(held.staged.at[index].at[1], keys_of(index))
    family.loaded(tuple((kv_views(other)[0], keys_of(other), k_loaded.at[other])
                        for other in range(held.values.shape[0]) if other != role), issued=False)
    return resident, DqShare(held.cotangents, held.keys.at[:, pl.ds(role * columns, columns)],
                             pl.ds(role * block_k, block_k), exchange)


def _walked_run(program, consumers: int, firsts: tuple, q_steps: int, spans_of):
    """Unmasked query-tile run for a consumer, intersected across consumers under `dq_summed`."""
    family, block_k = program.family, program.tiles.block_k
    pair_first, k_first = firsts
    if not dq_summed(family, consumers):
        return program.whole_run(k_first, q_steps, spans_of)
    if not program.causal:
        # A padded full call's paired holders choose each tile's mask at run time, each its own (their runs'
        # intersection masked a holder's valid tiles where its partner's block held padding).
        return None
    runs = [program.whole_run(pair_first + index * block_k, q_steps, spans_of) for index in range(consumers)]
    if any(run is None for run in runs):
        return None
    starts, ends = zip(*runs, strict=True)
    # One call's runs: each reaches its last reader (end None) or none does.
    return (functools.reduce(jnp.maximum, starts),
            None if ends[0] is None else functools.reduce(jnp.minimum, ends))


def _dq_summed(walk: _Backward, dq_ref, out_smem, place: tuple, summing: dict, q_first, dq, *,
               columns: tuple[pl.Slice, int] | None = None) -> None:
    """Sum consumer `dq` tiles across warpgroups and emit one atomic add into `dq_ref`."""
    family = walk.program.family
    if "staging" in summing and isinstance(family, mosaic_sm80.CpAsync):
        row, head = place
        rows = dq.shape[0]
        share, width = (None, dq.shape[1]) if columns is None else columns
        view = dq_ref.at[0, *head_slice(family, row, head, pl.ds(q_first, rows), dq_ref.dtype, width=width)]
        if share is not None:
            view = view.at[:, share]
        family.added_across(dq, view, summing, lax.axis_index("wg"), walk.consumers, walk.interpret)
        return
    across.summed_across(dq, summing, lax.axis_index("wg"), walk.consumers,
                         lambda total: _dq_added(walk, dq_ref, out_smem, place, 0, q_first, total,
                                                 columns=columns))


def fused_called(runs: Sequence[tuple[Callable, tuple]], grads: tuple, *, copies: int | None, grouped: bool,
                 dq_shape: tuple, kv_type: tuple = (), chosen: jax.Array | None = None
                 ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run each launch of `runs` (`(launch, operands)`) in turn into one call's outputs, its own zeros:
    consumers writing disjoint dQ columns need no copy axis. Two launches (each gated on its own device
    predicate, `_fused_launch`) write ungrouped dK/dV in place, one ref of `kv_type`'s (one shape and dtype)
    a leading axis of the two (`stacked`); interpreted (`chosen`, whether the second runs), each returns
    its own, the one that ran chosen."""
    operands = runs[0][1]
    shape = dq_shape if copies is None else (copies, *dq_shape)
    dq = jax.new_ref(launches.filled(shape, jnp.float32, *operands[:4]))
    if grouped:
        shapes, groups = grads
        dkv = stacked.zeros(shapes, groups, *operands[:4])
        for launch, ran in runs:
            launch(*ran, dq, *dkv)
        dk, dv = stacked.read(dkv, groups)
    elif chosen is not None:
        (first, second) = (launch(*ran, dq) for launch, ran in runs)
        dk, dv = (jnp.where(chosen, late, early) for early, late in zip(first, second, strict=True))
    elif len(runs) > 1:
        out = kv_type[0]
        dkv = jax.new_ref(launches.filled((len(kv_type), *out.shape), out.dtype, *operands[:4]))
        for launch, ran in runs:
            launch(*ran, dq, dkv)
        dk, dv = stacked.read([dkv], (tuple(range(len(kv_type))),))
    else:
        ((launch, ran),) = runs
        dk, dv = launch(*ran, dq)
    return jax.freeze(dq) if copies is None else stacked.added(dq), dk, dv
