"""The attention template's Mosaic GPU fused backward queries first (`attention_mosaic_backward`): the fast
form's one launch of a call whose score hook takes no parameters, either each consumer holding its own keys
resident over the query tiles that read them (`_fused_launch`) or consumers sharing one key block and
splitting dK, dV and dQ by columns (`_coop_launch`, FlashAttention 3's sm90 backward at width 256)."""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl

from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.templates import (
    across,
    attention_algebra as algebra,
    mosaic,
    mosaic_sm80,
    outputs,
    resources,
    ring_family,
    stacked,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import Dropout
from dew.nn.kernels.templates.attention_mosaic_program import (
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
    modelled,
    reducing,
    shared_swizzle,
    staged_parts,
    stated,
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
    launch_grid,
    uses_anchor_key,
)


@dataclasses.dataclass(frozen=True)
class FusedStaging:
    """The fused launch's shared-memory staging plan for one target's `shared_limit`: its dQ add stage's
    buffer count, its streamed per-row statistics count, whether dK/dV store typed, and the resulting
    `(scoped, streams, after)` allocations shared by resource planning (`MosaicBackward._scopes`) and
    emission (`_fused_launch`)."""

    buffers: int
    streamed: int
    typed: bool
    allocations: tuple[list, dict | mosaic_sm80.Pipeline, list]
    shared: bool
    """Whether its consumers share dQ by its columns (`dq_shared`'s admission of the call), which its
    allocations' layout holds and its launch's refs, steps and walk follow."""
    dq_chunk: int
    """Column strip width computed and added per dQ strip (`dq_strip_width`); equals `width` when
    unstripped."""
    fused_across: bool = False
    """Whether paired consumers sum and add dQ through one shared tiled staging (`CpAsync.added_across`)."""


def dq_summed(family: mosaic.Family, consumers: int) -> bool:
    """Whether a fused launch's consumers sum each query tile's dQ between them before one add
    (`across.summed_across`): consumers each holding their own keys and walking every streamed step paired
    (`Transport.walks_streamed`), on a family whose adds are element-wise atomics in global memory without a
    shared stage (`Transport.adds_through_shared` false), halving global atomic traffic per query tile (as in
    FlashAttention 2's 128-key block)."""
    return consumers > 1 and family.walks_streamed and not family.adds_through_shared


@dataclasses.dataclass(frozen=True)
class DqShare:
    """A fused consumer's part in its program's dQ (`_fused_step`'s): the tile its score cotangents stage into
    (`tile`, `[bq, keys]`) at its own keys' columns (`own`), the keys its dQ's product reads (`keys`,
    `[keys, columns]`, its share of the head's columns) and the exchange of the tile among its program's
    consumers (`exchange`): where they share dQ (`dq_shared`), every consumer's keys and its share of the
    columns, each step's tile claimed and published at the exchange's barriers; elsewhere its own tile and
    keys, every column, no exchange."""

    tile: Any
    keys: Any
    own: pl.Slice | None = None
    exchange: mosaic.Exchange | None = None

    @property
    def cotangents(self):
        """The consumer's own score cotangents' tile, dK's left operand transposed."""
        return self.tile if self.own is None else self.tile.at[:, self.own]

    @property
    def columns(self) -> int:
        """The columns of dQ the consumer's product takes."""
        return self.keys.shape[-1]

    def claim(self) -> None:
        """Every consumer's reads of the tile's last step done before this one stages its own."""
        if self.exchange is not None:
            self.exchange.claim()

    def publish(self) -> None:
        """Its own cotangents staged, every consumer's awaited before its dQ's product reads them."""
        if self.exchange is not None:
            self.exchange.publish()


def fused_reduces(family: mosaic.Family, reduced: int) -> bool:
    """Whether a fused backward launch passes `reduces=True` to `Family.kernel`: `False` when the family
    budgets implicit reductions via `warpgroup_reduction_scratch` (so `mma.sync.fed` does not double-charge
    `reduction_scratch` + `warpgroup_reduction_scratch`), and `bool(reduced)` on single-warpgroup `mma.sync`
    whose `warpgroup_reduction_scratch` is zero."""
    return bool(reduced) and not family.warpgroup_reduction_scratch


def _fit_streamed[A: tuple](family: mosaic.Family, limit: int | None, reduced: int, max_streamed: int,
                            allocate: Callable[[int], A]) -> tuple[int, A]:
    """Largest `streamed` count in `max_streamed..0` whose `allocate(streamed)` fits `limit`."""
    reduces = fused_reduces(family, reduced)
    for count in range(max_streamed, 0, -1):
        allocs = allocate(count)
        if limit is None or resources.shared_bytes(
                family, launch_scope(family, allocs, reduced, reduces=reduces)) <= limit:
            return count, allocs
    return 0, allocate(0)


def double_stage_width(chunk: int, columns: int) -> int | None:
    """Half of a chunked fp32 add stage's `chunk` columns when it still meets the 64-byte TMA swizzle
    minimum (16 fp32 columns), splitting one buffer into two overlapping buffers at unchanged shared
    memory (`RingFamily.added`, `stores.buffer_waits`); None when unchunked or narrower than 64 bytes."""
    half = chunk // 2
    if chunk < columns and half >= swizzling.swizzle_columns(jnp.float32, 64):
        return half
    return None


def _coalesced_widths(block_q: int, block_k: int, dq_chunk: int) -> tuple[int | None, ...]:
    """Candidate fp32 column-chunk widths for element-wise global atomic adds (`CpAsync.added`): 64 then 32
    columns within `dq_chunk` (whole 128-byte sectors a warp, a whole number of warpgroup lanes for both dQ
    and dK/dV tiles), else None."""
    rows = math.gcd(block_q, block_k)
    candidates: list[int | None] = []
    for cap in (64, 32):
        cols = math.gcd(dq_chunk, cap)
        if cols >= 16 and (rows * cols) % 128 == 0 and cols not in candidates:
            candidates.append(cols)
    candidates.append(None)
    return tuple(candidates)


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
                  interpret: bool = False) -> FusedStaging:
    """Resolve the fused launch's staging plan once against `target`'s `shared_limit` (defaulting to
    `generation.gpu_target()`): double-buffered chunked dQ add stage (full chunk width, else half width at
    unchanged shared memory via `double_stage_width`) when all active streamed statistics still fit, else
    the most streamed statistics that fit at single-buffered staging; on families whose atomic adds write
    global memory directly (`adds_through_shared` false), a dQ strip width (`dq_strip_width`) and the widest
    fp32 column chunk (`_coalesced_widths`) fitting `shared_limit` for coalesced dQ/dK/dV adds; and typed
    dK/dV stores when ungrouped, rounded, and fitting within the same limit; its consumers
    sharing dQ where the call of `keys` and its own head width (`head`; `width` the one it stages) admits it
    (`dq_shared`)."""
    limit = (generation.gpu_target() if target is None else target).shared_limit
    reduces = fused_reduces(family, reduced)

    def fits(allocs: tuple[list, dict | mosaic_sm80.Pipeline, list]) -> bool:
        return limit is None or resources.shared_bytes(
            family, launch_scope(family, allocs, reduced, reduces=reduces)) <= limit
    active = streamed_statistics_order(anchored=anchored) if family.copies_vectors else ()
    held = family.adds_through_shared
    stage_width = stores.staged_columns(width, (jnp.float32,)) if held and width <= 128 else width
    # A consumer's add takes its share of dQ's columns where its program shares them (`dq_shared`).
    shared = dq_shared(family, config, width, dtype, head=head, keys=keys)
    added = width // config.consumers if shared else width
    dq_chunk = width if shared else dq_strip_width(family, width, dtype)
    can_double = held and stage_width < added and max(config.block_q, config.block_k) == config.block_q
    buffers, chosen_width = 1, stage_width
    add_width: int | None = None
    allocs: tuple[list, dict | mosaic_sm80.Pipeline, list] | None = None
    streamed = 0
    if can_double:
        half = double_stage_width(stage_width, added)
        candidates = (stage_width, half) if half is not None else (stage_width,)
        for candidate in candidates:
            trial = _fused_allocations(family, config, width, dtype, stages, shared=shared,
                                       streamed=len(active), typed=False, grouped=grouped, anchored=anchored,
                                       buffers=2, stage_width=candidate, dq_chunk=dq_chunk)
            if fits(trial):
                buffers, chosen_width, streamed, allocs = 2, candidate, len(active), trial
                break
    if allocs is None and not held:
        # Resolve the coalesced add staging width once at the base ring depth (`min(stages, 2)`) so
        # deeper rings never silently drop coalesced whole-sector adds and `staged_bytes` stays strictly
        # monotonic in `stages`.
        base_stages = min(stages, 2)
        for candidate_add in _coalesced_widths(config.block_q, config.block_k, dq_chunk):
            trial = _fused_allocations(family, config, width, dtype, base_stages, shared=shared, streamed=0,
                                       typed=False, grouped=grouped, anchored=anchored, buffers=1,
                                       stage_width=stage_width, add_width=candidate_add, dq_chunk=dq_chunk,
                                       interpret=interpret)
            add_width = candidate_add
            if fits(trial):
                break
        allocs = _fused_allocations(family, config, width, dtype, stages, shared=shared, streamed=0,
                                    typed=False, grouped=grouped, anchored=anchored, buffers=1,
                                    stage_width=stage_width, add_width=add_width, dq_chunk=dq_chunk,
                                    interpret=interpret)
    if allocs is None:
        streamed, allocs = _fit_streamed(
            family, limit, reduced, len(active),
            lambda count: _fused_allocations(family, config, width, dtype, stages, shared=shared,
                                             streamed=count, typed=False, grouped=grouped, anchored=anchored,
                                             buffers=1, stage_width=stage_width, dq_chunk=dq_chunk,
                                             interpret=interpret))
    typed = False
    if not grouped and rounded:
        typed_allocs = _fused_allocations(family, config, width, dtype, stages, shared=shared,
                                          streamed=streamed, typed=True, grouped=grouped, anchored=anchored,
                                          buffers=buffers, stage_width=chosen_width, add_width=add_width,
                                          dq_chunk=dq_chunk, interpret=interpret)
        if fits(typed_allocs):
            typed, allocs = True, typed_allocs
    fused_across = _uses_added_across(family, config.consumers, config.block_q, add_width)
    return FusedStaging(buffers=buffers, streamed=streamed, typed=typed, allocations=allocs, shared=shared,
                        dq_chunk=dq_chunk, fused_across=fused_across)


def streamed_statistics(family: mosaic.Family, config: BackwardTiles, width: int, dtype, stages: int, *,
                        reduced: int, allocations_of: Callable[..., tuple[list, dict]] | None = None,
                        anchored: bool = True, target: targets.GpuTarget | None = None,
                        head: int | None = None) -> int:
    """How many of its query tiles' statistics (`streamed_statistics_order`, `peak`/`total`/`delta` first) a
    fused or shared-keys launch at `config` streams beside them (`_fit_streamed`), the fused one's
    plan its consumers' dQ unshared where its caller states no head width (`head`, `dq_shared`)."""
    if not family.copies_vectors:
        return 0
    if allocations_of is None:
        return fused_staging(family, config, width, dtype, stages, head=head, reduced=reduced,
                             grouped=True, rounded=False, anchored=anchored, target=target).streamed
    limit = (generation.gpu_target() if target is None else target).shared_limit
    active = streamed_statistics_order(anchored=anchored)
    return _fit_streamed(
        family, limit, reduced, len(active),
        lambda count: allocations_of(family, config, width, dtype, stages, streamed=count, reduced=reduced),
    )[0]


def walked_sums(walk: _Backward, streams, views, reach: tuple, streamed: tuple, index, segments,
                shapes: tuple, *, scaled: bool, common: bool = False) -> tuple[jax.Array, jax.Array]:
    """A fused consumer `index`'s dK and dV sums, its walk over `reach` among the tiles its program streams
    (`Family.walk_own`, `segments(lo, hi)` its steps, `shapes` its sums; `common` where every consumer's
    segments are the same steps, `_walked_run`'s paired ones, a pipeline a segment); where `scaled`, fp16's
    running scales carried, dV's and dK's (`_sixteen_step`'s and `_coop_sixteen_step`'s), and its sums
    taken back by them (`algebra.running_restored`)."""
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


def _stream_blocks(block_q: int, width: int, dtype, streamed: int, *, anchored: bool) -> dict:
    """Stream block specs for queries, output cotangents, and the first `streamed` per-row statistics."""
    return {"queries": ((block_q, width), dtype), "douts": ((block_q, width), dtype),
            **{name: ((block_q,), STATISTICS[name])
               for name in streamed_statistics_order(streamed, anchored=anchored)}}


def _refill_names(family: mosaic.Family, stages: int, streamed: int, *, anchored: bool) -> tuple[str, ...]:
    """Stream names a one-slot CpAsync step releases before dQ so the next step's copies overlap dQ."""
    if isinstance(family, mosaic_sm80.CpAsync) and stages == 1:
        return ("queries", "douts", *streamed_statistics_order(streamed, anchored=anchored))
    return ()


def _add_dq_strips(k_smem, columns: int, dq_chunk: int, compute: Callable, add_dq: Callable, q_first, *,
                   whole: pl.Slice | None = None) -> None:
    """Compute and add a query tile's dQ over `columns` of `k_smem`, in `dq_chunk`-column strips when
    narrower than `columns`; `whole` slices a consumer's columns out of shared keys (`_coop_step`), else
    `k_smem` already holds the consumer's `columns` from column 0 (`_fused_step`)."""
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
                       add_width: int | None = None, interpret: bool = False
                       ) -> tuple[list, dict | mosaic_sm80.Pipeline, list]:
    """The fused launch's allocations as `Family.scoped` takes them, in `_fused_launch`'s order: its
    consumers' resident keys and values; a tile's weights and score cotangents staged for the transposed
    products' left operands and dQ's (fp16's two parts each, `_sixteen_step`); dK's and dV's output stage
    (fp32, the head widths equal, `MosaicBackward.legal`), held across the walks where a tile's dQ adds read
    it (`Transport.adds_through_shared`, or a coalesced `add_width`-column fp32 chunk on element-wise global
    add families); the two loads' barriers; its query and output-cotangent streams in `stages` slots
    (`Family.streams`), and the first `streamed` of its query tiles' per-row statistics (`STATISTICS`, chosen
    by `fused_staging`) a stream each beside them, which a step reads from shared memory (elsewhere from
    global memory, `_rows`), loaded ahead with its tile as FlashAttention 3's producer loads LSE and dPsum
    (hopper/mainloop_bwd_sm90_tma_gmma_ws.hpp's `smem_lse`, `smem_dpsum`); and the output stage scoped after
    the walks where no add reads it (chunked at `add_width` columns for grouped atomic adds on element-wise
    families, or in `dtype` where dK and dV leave `typed`); where the consumers sum each tile's dQ before its
    add (`dq_summed`), the sum's parts and barriers (`across.summing` of shape `(block_q, dq_chunk)`) held
    across the walks after the load barriers. Where the consumers share dQ by its columns (`dq_shared`), the
    program's keys one tile, a consumer's its rows, and its score cotangents one tile, a consumer's its
    columns, every consumer's read by each one's dQ (`DqShare`), exchanged at its barriers (`Family.exchange`,
    the last); the bytes the same."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    held = family.adds_through_shared
    summed = dq_summed(family, consumers)
    fused_across = _uses_added_across(family, consumers, block_q, add_width)
    # Double-buffer held chunked fp32 add stages (`stores.staged_columns`, or half-width via
    # `double_stage_width`) when `fused_staging` budgets `buffers == 2`, so `RingFamily.added` overlaps
    # consecutive chunks' TMA reduces via `stores.buffer_waits` without `wait_smem_to_gmem(0)` stalls.
    rows = max(block_q, block_k)
    add_consumers = 1 if summed else consumers
    if held:
        staging = [family.staged_memory((consumers, buffers, rows, stage_width) if buffers > 1
                                        else (consumers, rows, stage_width), jnp.float32)]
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
    staged = [family.staged_memory((consumers, 2 * staged_parts(dtype), block_q, block_k), dtype,
                                   staged_swizzle)]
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
    blocks = _stream_blocks(block_q, width, dtype, streamed, anchored=anchored)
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


def dq_and_dkv(walk: _Backward, accumulators: tuple, weights_ref, cotangents_ref,
               q_rhs, k_rhs, do_rhs, *, looped: bool = False, dq_lhs=None) -> tuple[jax.Array, tuple]:
    """Issue dQ, dV, and dK for a bf16/fp32 backward query tile: on overlapping shared-memory issuers
    (wgmma), issue dV and dK inside dQ's product scope and read dQ with their two groups in flight
    (`Issuer.product_with`) so dQ/dV/dK issue back-to-back with no wait bubble and `add_dq` overlaps dV/dK.
    dQ's left operand `dq_lhs`, every consumer's score cotangents where a fused program's
    consumers share its dQ (`DqShare.tile`), else the cotangents dK's reads."""
    family, tiles = walk.program.family, walk.program.tiles
    dk_acc, dv_acc = accumulators
    dq_lhs = cotangents_ref if dq_lhs is None else dq_lhs
    shape = (tiles.block_q, k_rhs.shape[-1])
    issue = family.looped_products if looped else family.products
    if family.products_overlap and not family.operands_in_registers and not walk.interpret:
        def issue_dkv():
            issue(dv_acc, weights_ref.transpose((1, 0)), do_rhs)
            issue(dk_acc, cotangents_ref.transpose((1, 0)), q_rhs)

        _, dq = family.product_with(dq_lhs, k_rhs, shape, issue_dkv)
    else:
        dq = (None if family.operands_in_registers
              else family.product(dq_lhs, k_rhs, shape))
        dv_acc = issue(dv_acc, weights_ref.transpose((1, 0)), do_rhs)
        dk_acc = issue(dk_acc, cotangents_ref.transpose((1, 0)), q_rhs)
        if dq is None:
            dq = (family.looped_product(dq_lhs, k_rhs, shape) if looped
                  else family.product(dq_lhs, k_rhs, shape))
    return dq, (dk_acc, dv_acc)


def _fused_step(walk: _Backward, resident: tuple, rows_of, staged, share: DqShare, coords_of, whole, add_dq,
                dq_chunk: int, release_names: tuple[str, ...], index, slots, carry, accumulators, *,
                masked: bool | None = None):
    """A fused dK/dV consumer's query tile `index`, queries first (`[bq, bk]`, the fast form's one
    launch): its scores and score cotangents from the query and output cotangent slots (`slots`) and its
    resident keys and values (`resident`), under the tile's queries' statistics (`rows_of(slots, first
    query)`, their slots' where streamed) and
    coordinates (`coords_of(first query)`), a tile every query sees whole (`whole(index)`) unmasked, or
    each tile `masked` or not where the walk's segment says (a run of whole tiles, `whole_run`). Its
    weights staged in `staged` and its score cotangents in its `share` of the cotangents' tile, whose
    transposes are dV's and dK's left operands (`algebra.value_weights`, `cotangent_product`'s `aᵀ @ b`)
    issued into `accumulators` in place, and the cotangents' tile times the share's keys the tile's dQ (every
    consumer's cotangents over its columns where its program shares dQ, `dq_shared`; in `dq_chunk`-column
    strips where narrower than `share.columns`), added into dQ (`add_dq(first query, dQ)`). Where
    `release_names` is non-empty (one-slot CpAsync walk), dV and dK release all streamed slots before dQ."""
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
        _, part = _tile_scores(
            walk, (q_slot, do_slot), resident, rows_of(slots, q_first), coords, whole(index), shape,
            masked=masked,
            on_weights=lambda narrowed: family.staged(narrowed, staged.at[0]),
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
    # Stage P and dS under one proxy fence so narrowed and part free before products (`dq_and_dkv`).
    with family.staged_together():
        family.staged(narrowed, staged.at[0])
        family.staged(part, cotangents)
    share.publish()
    if dq_chunk < share.columns or release_names:
        dv_acc = family.looped_products(dv_acc, staged.at[0].transpose((1, 0)), do_slot)
        dk_acc = family.looped_products(dk_acc, cotangents.transpose((1, 0)), q_slot)
        for name in release_names:
            slots.release(name)
        _add_dq_strips(
            share.keys, share.columns, dq_chunk,
            lambda rhs, cols: family.looped_product(share.tile, rhs, (tiles.block_q, cols)),
            add_dq, q_first)
        return carry, (dk_acc, dv_acc)
    dq, accumulators = dq_and_dkv(walk, (dk_acc, dv_acc), staged.at[0], cotangents,
                                  q_slot, share.keys, do_slot, looped=True, dq_lhs=share.tile)
    add_dq(q_first, dq)
    return carry, accumulators

def _sixteen_step(walk: _Backward, k_smem, staged, add_dq, dq_chunk: int, release_names: tuple[str, ...],
                  slots, carry, accumulators, q_first, operands: tuple[jax.Array, jax.Array]):
    """`_fused_step`'s for fp16 operands, whose fp32 weights and score cotangents (`operands`) pass fp16's
    range: each as two fp16 parts at its walk's running scale (`algebra.running_parts`, the carry's
    exponents, dV's then dK's), dV's and dK's accumulators taken to the new scale before their parts'
    products issue into them, and the tile's dQ, both cotangent parts times the resident keys, taken back by
    its scale (`algebra.running_restored`) before its add."""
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
    _add_dq_strips(
        k_smem, width, dq_chunk,
        lambda rhs, cols: _parts_dq(walk, (staged.at[2], staged.at[3]), rhs,
                                    (tiles.block_q, cols), exponents[1]),
        add_dq, q_first)
    return tuple(exponents), (issued[1], issued[0])


def _fused_out(family: mosaic.Family, sums: tuple, views: tuple, index, rows: int, stage, *, grouped: bool,
               interpret: bool) -> None:
    """A fused consumer `index`'s dK and dV `sums` out to their `views` through its rows of the output
    `stage`: added into the key heads' sums where query heads share them (`grouped`), else stored in the
    stage's dtype (`stores_typed`); once the walk's dQ adds have read the stage, whose slots they took
    (`_dq_added`)."""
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
                anchored: bool = True) -> tuple[dict, Callable]:
    """A program's query tiles' statistics (`STATISTICS`, their `refs` at its batch `row` and `head`):
    the views of the first `streamed` of `_STREAM_ORDER` (omitting dead `chosen` when `not anchored`),
    streamed beside each tile (`streamed_statistics`), and `rows_of(slots, first query)`, a tile's rows in
    `STATISTICS` order, streamed ones from their slots and the rest from global memory (`_rows`)."""
    by_name = dict(zip(STATISTICS, refs, strict=True))
    chosen = streamed_statistics_order(streamed, anchored=anchored)
    views = {name: (by_name[name].at[row, head], lambda j: (j,)) for name in chosen}
    streamed_names = frozenset(chosen)

    def rows_of(slots, first):
        def read(name, ref):
            return (family.rows_of(slots[name]) if name in streamed_names
                    else _rows(family, ref, row, head, first, block_q))
        return tuple(functools.partial(read, name, ref)
                     for name, ref in zip(STATISTICS, refs, strict=True))
    return views, rows_of


@tuning.lowered_once(("walk",))
def _fused_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None,
                  drop: Dropout | None, *, walk: _Backward) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The fast form's fused backward launch (`BackwardTiles.fused`, unparametrized score hook, optional
    `drop`): each consumer holds `block_k` keys resident and streams reading query tiles (`_fused_step`),
    adding dQ atomically (`Family.added`); grouped heads add dK/dV into one stacked ref (`_fused_called`,
    FlashAttention 3's grouped epilogue, avoiding XLA reduction of per-query-head fp32 copies), while
    ungrouped heads store directly. Paired element-wise adds sum dQ across consumers (`dq_summed`); shared-dQ
    launches exchange score cotangents across consumers (`dq_shared`, `DqShare`). Returns fp32 dQ
    `[B, Qp, H, D]` and dK/dV `[B, Kp, KV, D]` (typed where `fused_staging` admits, else fp32)."""
    batch, queries, heads, width = query.shape
    keys_padded, kv_heads = key.shape[1], key.shape[2]
    program, consumers = walk.program, walk.consumers
    family = program.family
    summed = dq_summed(family, consumers)
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    pair, q_steps = consumers * block_k, queries // block_q
    stages = min(program.tiles.stages, q_steps)
    # A score hook's warpgroups' scratch, or fp16's running scale's (`staged_parts`).
    reduced = reducing(family, consumers, walk.reduces, scaled=staged_parts(query.dtype) > 1)
    anchored = uses_anchor_key(family, walk.dropped)
    grouped, group = heads != kv_heads, heads // kv_heads
    plan = fused_staging(family, program.tiles, width, query.dtype, stages, reduced=reduced,
                         grouped=grouped, rounded=walk.rounded, anchored=anchored,
                         head=None if walk.registered is None else walk.registered.width,
                         keys=bounding_keys(walk.spec.form, walk.spec.keys), interpret=walk.interpret)
    scoped, rings, after = plan.allocations
    # A step of consumers sharing dQ holds its scores unsplit (`_Backward.overlapped`).
    walk = dataclasses.replace(walk, overlapped=not plan.shared)
    columns = width // consumers if plan.shared else width
    leaves, treedef = jax.tree.flatten((spans, drop))
    kv_shape = ((batch, kv_heads, keys_padded, width) if head_first(family, jnp.float32)
                else (batch, keys_padded, kv_heads, width))
    shapes = [kv_shape] * 2
    groups = stacked.groups(shapes)
    def body(*refs, streams, after=None):
        (q_ref, k_ref, v_ref, do_ref, *stat_refs), refs = refs[:9], refs[9:]
        (spans_of, drop_of), refs = treedef.unflatten(refs[:len(leaves)]), refs[len(leaves):]
        if grouped:
            dq_ref, dkv_ref, *refs = refs
            dk_ref, dv_ref = stacked.views([dkv_ref], groups)
        else:
            dq_ref, dk_ref, dv_ref, *refs = refs
        held = _held_refs(refs, summed=summed, fused_across=plan.fused_across, shared=plan.shared)
        row, head = family.program_index("batch"), family.program_index("heads")
        exchange = held.exchange()
        key_head = lax.div(head, group)
        statistics, rows_of = _statistics(family, stat_refs, row, head, block_q, streamed=plan.streamed,
                                          anchored=anchored)
        views = {**_views_of(family, {"queries": q_ref, "douts": do_ref}, row, head, heads=heads),
                 **statistics}
        streams = family.opened(streams, views)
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
            adds = _adds_of(walk, dq_ref, held.out, (row, head), index, held.summing,
                            (pl.ds(role * columns, columns), width) if plan.shared else None)
            release_names = _refill_names(family, stages, plan.streamed, anchored=anchored)
            step = functools.partial(_fused_step, walk, resident, rows_of, held.staged.at[index], share,
                                     coords_of, whole, adds, plan.dq_chunk, release_names)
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
        family.scoped(functools.partial(body, *refs), *scoped, streams=rings, after_walks=tuple(after))
    launch, dq_shape = _fused_kernel(walk, entry, (query, key, value), reduced,
                                     grouped=grouped, typed=plan.typed, shared=plan.shared)
    query, key, value, dout = (head_layout(family, arr) for arr in (query, key, value, dout))
    operands = (query, key, value, dout, peak, total, anchor, delta, key_index, *leaves)
    dq, dk, dv = _fused_called(launch, operands, (shapes, groups), copies=consumers if walk.interpret else 1,
                               grouped=grouped, dq_shape=dq_shape)
    return (head_unlayout(family, dq, heads), head_unlayout(family, dk, kv_heads),
            head_unlayout(family, dv, kv_heads))


class _Held(NamedTuple):
    """A fused program's allocations (`_held_refs`)."""

    keys: Any
    """Its consumers' resident keys: a tile each, or one tile of the pair's where they share dQ."""
    values: Any
    """Its consumers' resident values, a tile each."""
    staged: Any
    """Its consumers' staged weights, and score cotangents where each consumer's are its own."""
    cotangents: Any
    """Its consumers' score cotangents' one tile where they share dQ (`dq_shared`), else None."""
    out: Any
    """The output stage where the walks' adds read it, else None (the epilogue's own scoped after them)."""
    loads: tuple
    """The keys' and the values' loads' barriers."""
    summing: dict | None
    """The dQ sum's parts and barriers where its consumers sum it (`dq_summed`, `across.summing`'s)."""
    exchanged: tuple
    """The cotangents' tile's exchange barriers where its consumers share dQ (`Family.exchange`'s)."""

    def exchange(self) -> mosaic.Exchange | None:
        """The cotangents' tile's exchange among its consumers (`mosaic.Exchange`), None where they share
        no dQ."""
        return mosaic.Exchange(*self.exchanged) if self.exchanged else None


def _fused_kernel(walk: _Backward, entry: Callable, operands: tuple, reduced: int, *,
                  grouped: bool, typed: bool, shared: bool) -> tuple[Callable, tuple]:
    """`_fused_launch`'s kernel of `entry` over its `operands` (query, key and value), its warpgroups
    reserving `reduced`'s reduction scratch, its dK and dV its outputs
    (`typed` as `fused_staging` says) unless key heads are shared (`grouped`: added into in place beside dQ),
    its consumers walking every streamed step where they share dQ (`shared`); and dQ's shape
    (`head_slice`'s order, its width last)."""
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

    out_type = () if grouped else (grad_out(key), grad_out(value))
    dq_shape = (*head_slice(family, batch, heads, queries, jnp.float32), width)
    grid, grid_names = launch_grid(family, heads, batch, keys_padded // (consumers * block_k), "k_tiles",
                                   causal=walk.spec.form == "causal")
    launch = family.kernel(
        entry, out_type=out_type, grid=grid,
        grid_names=grid_names, consumers=consumers, interpret=walk.interpret,
        approx_math=walk.approx_math, name="attention_dkv_fused", reducing_warpgroups=reduced,
        reduces=fused_reduces(family, reduced), registers=walk.registers(dq=False),
        # (`modelled`): dQ's, dK's, dV's and dP's.
        cost=stated(walk.spec, batch, heads,
                    tile_walk=TileWalk((queries, keys_padded), (block_q, block_k), consumers, keyed=True,
                                       common=family.walks_streamed or shared)),
        model_flops=modelled(walk.spec, batch, heads, walk.spec.queries or queries,
                             2 * width + 2 * value.shape[-1]))
    return launch, dq_shape


def _held_refs(refs: list, *, summed: bool, fused_across: bool, shared: bool) -> _Held:
    """A fused program's allocations, in `_fused_allocations`' order (`_Held`)."""
    exchanged, refs = (tuple(refs[-2:]), refs[:-2]) if shared else ((), refs)
    if fused_across:
        summing, refs = dict(zip(("staging", "meeting"), refs[-2:], strict=True)), refs[:-2]
    elif summed:
        summing, refs = dict(zip(("parts", "ready", "read"), refs[-3:], strict=True)), refs[:-3]
    else:
        summing = None
    k_smem, v_smem, staged, *rest, k_loaded, v_loaded = refs
    cotangents, *staging = rest if shared else (None, *rest)
    return _Held(k_smem, v_smem, staged, cotangents, staging[0] if staging else None, (k_loaded, v_loaded),
                 summing, exchanged)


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


def _adds_of(walk: _Backward, dq_ref, out_smem, place: tuple, index, summing: dict | None,
             columns: tuple[pl.Slice, int] | None = None) -> Callable:
    """Consumer `index`'s `add_dq(first query, dQ, columns=...)`: its own tile's add (`_dq_added`), of its
    share of the head's columns where its program's consumers share dQ (`columns`, `dq_shared`) or strip dQ,
    or where they sum each tile's dQ (`summing`, `dq_summed`) its part of the sum (`_dq_summed`)."""
    if summing is None:
        return lambda q_first, dq, cols=columns: _dq_added(walk, dq_ref, out_smem, place, index, q_first, dq,
                                                           columns=cols)
    return lambda q_first, dq, cols=columns: _dq_summed(walk, dq_ref, out_smem, place, summing, q_first, dq,
                                                        columns=cols)


def _walked_run(program, consumers: int, firsts: tuple, q_steps: int, spans_of):
    """The run of query tiles a consumer walks unmasked (`whole_run`, its keys from `firsts[1]`): where its
    program's consumers meet at every step to sum its dQ (`dq_summed`), the tiles every consumer's key block
    from `firsts[0]` sees whole (their runs intersected, None where any is), so every consumer walks the same
    segments and meets the other in the same branch of each step (its masked or its whole one): each
    consumer's own run put them in different branches at a step (an A100's two consumers, causal: one
    masked tile before one's run, two before the other's)."""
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
    """A query tile's dQ `dq`, a consumer's part, summed across the program's consumers in their order and
    added into dQ at its queries from `q_first`: through one shared `(8, 8)`-tiled staging across every
    consumer (`CpAsync.added_across`) where `summing` holds it, else `across.summed_across` plus the first
    consumer's `_dq_added`, each consumer calling it at every streamed step (`dq_summed`)."""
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


def _fused_called(launch: Callable, operands: tuple, grads: tuple, *, copies: int, grouped: bool,
                  dq_shape: tuple[int, int, int, int]) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The fused launch called on its `operands` (`_fused_launch`'s): dQ added into zeros in place, and
    grouped dK and dV in one ref of both (`stacked.zeros`, `[2, B, Kp, KV, D]`, `grads` their shapes
    and grouping: preventing XLA dynamic-slice fusion from aliasing two equal zero refs into one buffer):
    one copy of dQ, or each consumer's own interpreted (`Family.added`, `copies`)."""
    dq = jax.new_ref(launches.filled((copies, *dq_shape), jnp.float32, *operands[:4]))
    if not grouped:
        dk, dv = launch(*operands, dq)
        return stacked.added(dq), dk, dv
    shapes, groups = grads
    dkv = stacked.zeros(shapes, groups, *operands[:4])
    launch(*operands, dq, *dkv)
    dk, dv = stacked.read(dkv, groups)
    return stacked.added(dq), dk, dv


def _coop_out_buffers(family: mosaic.Family, config: BackwardTiles, width: int, stages: int) -> int:
    """Output-add staging buffers per consumer in `_coop_allocations`: when a dedicated-producer ring family
    walks `stages >= 2` with chunked fp32 dQ adds, holding `douts` one deep frees a full tile stage for
    ringed `out_smem` buffers (`RingFamily.added`)."""
    columns = width // config.consumers
    chunk = stores.staged_columns(columns, (jnp.float32,))
    if (isinstance(family, ring_family.RingFamily) and family.bulk_exchange
            and not family.operands_in_registers and not family.feeds_itself
            and stages >= 2 and columns > chunk):
        return min(3, columns // chunk)
    return 1


def _coop_allocations(family: mosaic.Family, config: BackwardTiles, width: int, dtype, stages: int, *,
                      reduced: int = 0, streamed: int | None = None,
                      target: targets.GpuTarget | None = None) -> tuple[list, dict]:
    """The shared-keys launch's allocations as `Family.scoped` takes them, in `_coop_launch`'s order: the
    program's resident keys and values; a tile's weights and score cotangents, every consumer's share of
    the keys whole rows of their swizzle (`Family.relay_swizzle` on register-operand families, else the
    widest whose row divides the share and contractions via `swizzling.swizzle_for`), fp16's two parts
    each (`staged_parts`); each consumer's fp32 stage of its adds a chunk of its columns at a time
    (`stores.staged_columns`, tiled via `Family.added_staging` on element-wise add families); the
    two loads' barriers and the exchange's (`Family.exchange`, named hardware barriers); fp16's shares'
    exponents, a row each of the weights' and of the cotangents' (`_coop_sixteen_step`); and its query,
    output-cotangent, and streamed-statistics streams in `stages` slots (`Family.streams`)."""
    consumers, block_q, block_k = config.consumers, config.block_q, config.block_k
    columns = width // consumers
    chunk = stores.staged_columns(columns, (jnp.float32,))
    buffers = _coop_out_buffers(family, config, width, stages)
    out_shape = ((consumers, buffers, max(block_q, block_k), chunk) if buffers > 1
                 else (consumers, max(block_q, block_k), chunk))
    out_stage = family.added_staging(out_shape)
    swizzle = (family.relay_swizzle if family.operands_in_registers
               else swizzling.swizzle_for(dtype, block_k // consumers, block_q, block_k))
    parts = staged_parts(dtype)
    scoped = [family.staged_memory((block_k, width), dtype), family.staged_memory((block_k, width), dtype),
              family.staged_memory((2 * parts, block_q, block_k), dtype, swizzle),
              out_stage,
              family.load_barriers(2), *family.exchange(consumers)]
    if parts > 1:
        scoped.append(family.staged_memory((2, consumers, block_q), jnp.float32))
    if streamed is None:
        streamed = streamed_statistics(family, config, width, dtype, stages, reduced=reduced,
                                       allocations_of=_coop_allocations, anchored=False, target=target)
    blocks = _stream_blocks(block_q, width, dtype, streamed, anchored=False)
    if buffers > 1:
        joined = tuple(name for name in blocks if name != "douts")
        return scoped, family.streams(blocks, stages, consumers, joined=joined, depths={"douts": 1})
    # Joined under one barrier pair, as the fused launch's (`_fused_allocations`).
    return scoped, family.streams(blocks, stages, consumers, joined=tuple(blocks))


def _share_scores(walk: _Backward, share: int | jax.Array, resident: tuple, rows_of, coords_of, whole,
                  index, slots, *, masked: bool | None, whole_operands: bool = False) -> tuple:
    """Consumer `share`'s scores of query tile `index` over its share of the resident keys and values
    (`_tile_scores`, `[bq, bk / consumers]`, `whole_operands` as it takes them), and the shares it reads
    and writes: its keys' `pl.ds` of the block, its columns' of the head, and the tile's first query."""
    k_smem, v_smem = resident
    tiles, consumers = walk.program.tiles, walk.consumers
    keys, columns = tiles.block_k // consumers, k_smem.shape[-1] // consumers
    q_first = index * tiles.block_q
    own = pl.ds(share * keys, keys)
    coords = functools.partial(coords_of, q_first, read=walk.places_read(masked=masked))
    scores = _tile_scores(walk, (slots["queries"], functools.partial(slots.__getitem__, "douts")),
                          (k_smem.at[own], v_smem.at[own]),
                          rows_of(slots, q_first), coords, whole(index), (tiles.block_q, keys),
                          masked=masked, whole_operands=whole_operands)
    return scores, own, pl.ds(share * columns, columns), q_first


def _coop_step(walk: _Backward, share: int | jax.Array, resident: tuple, exchanged, rows_of, coords_of,
               whole, add_dq, exchange: mosaic.Exchange, refill_names: tuple[str, ...], index, slots, carry,
               accumulators, *, overlap_douts: bool = False, masked: bool | None = None):
    """Consumer `share`'s query tile `index` over the program's resident keys and values (`resident`):
    its share of the keys' logits and score cotangents (`_scores`, `[bq, bk / consumers]`) from the query
    and output-cotangent slots, under the tile's queries' statistics (`rows_of`) and coordinates
    (`coords_of`), a tile every query sees whole (`whole(index)`) unmasked, or each tile `masked` or not
    where the walk's segment says; its weights and score cotangents staged into the exchanged block
    (`exchanged`) at its share of the keys once it claims the block (`mosaic.Exchange`: every consumer's
    reads of the last tile's done, awaited only past this tile's products and softmax), then, once every
    consumer's are published, its share of the head's columns of dV, dK and dQ over every key of the block
    (`aᵀ @ b`, `a @ b`), dQ added into dQ (`add_dq`). Where `refill_names` is non-empty (one-slot CpAsync
    walk), dV and dK finish first and release those streamed slots so the next step's copies overlap dQ;
    where `overlap_douts` is set (dedicated-producer ring with 1-deep `douts`), dV -> dQ -> release `douts`
    -> dK overlaps the producer's `douts` refill behind dK and dQ stores."""
    k_smem = resident[0]
    family = walk.program.family
    dk_acc, dv_acc = accumulators
    (narrowed, part), own, mine, q_first = _share_scores(walk, share, resident, rows_of, coords_of, whole,
                                                         index, slots, masked=masked)
    q_slot, do_slot = slots["queries"], slots["douts"]
    weights_ref, cotangents_ref = exchanged.at[0], exchanged.at[1]
    exchange.claim()
    with family.staged_together():
        family.staged(narrowed, weights_ref.at[:, own])
        family.staged(part, cotangents_ref.at[:, own])
    exchange.publish()
    dq_chunk = dq_strip_width(family, mine.size, q_slot.dtype)
    if dq_chunk < mine.size or refill_names:
        dv_acc = family.looped_products(dv_acc, weights_ref.transpose((1, 0)), do_slot.at[:, mine])
        dk_acc = family.looped_products(dk_acc, cotangents_ref.transpose((1, 0)), q_slot.at[:, mine])
        for name in refill_names:
            slots.release(name)
        _add_dq_strips(
            k_smem, mine.size, dq_chunk,
            lambda rhs, cols: family.looped_product(cotangents_ref, rhs, (walk.program.tiles.block_q, cols)),
            add_dq, q_first, whole=mine)
        accumulators = (dk_acc, dv_acc)
    elif overlap_douts:
        if family.products_overlap and not family.operands_in_registers and not walk.interpret:
            family.products(dv_acc, weights_ref.transpose((1, 0)), do_slot.at[:, mine])

            def release_and_dk():
                family.settled(1)
                slots.release("douts")
                family.products(dk_acc, cotangents_ref.transpose((1, 0)), q_slot.at[:, mine])

            _, dq = family.product_with(cotangents_ref, k_smem.at[:, mine],
                                        (walk.program.tiles.block_q, mine.size), release_and_dk)
        else:
            dv_acc = family.products(dv_acc, weights_ref.transpose((1, 0)), do_slot.at[:, mine])
            slots.release("douts")
            dk_acc = family.products(dk_acc, cotangents_ref.transpose((1, 0)), q_slot.at[:, mine])
            dq = family.product(cotangents_ref, k_smem.at[:, mine], (walk.program.tiles.block_q, mine.size))
            accumulators = (dk_acc, dv_acc)
        add_dq(q_first, dq)
    else:
        dq, accumulators = dq_and_dkv(walk, (dk_acc, dv_acc), weights_ref, cotangents_ref,
                                      q_slot.at[:, mine], k_smem.at[:, mine], do_slot.at[:, mine])
        add_dq(q_first, dq)
    family.settled(0)
    return carry, accumulators


def _coop_sixteen_step(walk: _Backward, share: int | jax.Array, resident: tuple, exchanged, exponents,
                       rows_of, coords_of, whole, add_dq, exchange: mosaic.Exchange,
                       refill_names: tuple[str, ...], index, slots, carry, accumulators, *,
                       overlap_douts: bool = False, masked: bool | None = None):
    """`_coop_step`'s for fp16 operands, whose fp32 weights and score cotangents (`_tile_scores`'
    `whole_operands`) pass fp16's range. Every consumer stages its share's exponent of each
    (`algebra.tile_exponent`, a row of it in `exponents`) and publishes it; the walk's running scale of each,
    its last (`carry`, weights' then cotangents') and every share's tile joined, is then every consumer's
    alike; each stages its share of both as two fp16 parts at it (`algebra.parts_at`) and publishes them,
    takes dV's and dK's accumulators to the new scale (`algebra.running_shift`) before their parts'
    products issue into them, and takes the tile's dQ, both cotangent parts over its columns of the keys,
    back by the cotangents' scale (`algebra.running_restored`) before its add."""
    k_smem = resident[0]
    family, tiles, consumers = walk.program.family, walk.program.tiles, walk.consumers
    operands, own, mine, q_first = _share_scores(walk, share, resident, rows_of, coords_of, whole, index,
                                                 slots, masked=masked, whole_operands=True)
    q_slot, do_slot = slots["queries"], slots["douts"]
    exchange.claim()
    with family.staged_together():
        for operand, left in enumerate(operands):
            exponent = jnp.full((tiles.block_q,), algebra.tile_exponent(left), jnp.float32)
            family.staged(family.as_row(exponent), exponents.at[operand, share])
    exchange.publish()
    joined = tuple(functools.reduce(jnp.maximum, (jnp.max(family.rows_of(exponents.at[operand, other]))
                                                  for other in range(consumers)), last)
                   for operand, last in enumerate(carry))
    with family.staged_together():
        for operand, left in enumerate(operands):
            for offset, part in enumerate(algebra.parts_at(left, joined[operand])):
                family.staged(part, exchanged.at[2 * operand + offset, :, own])
    exchange.publish()
    dk_acc, dv_acc = accumulators
    issued = [_rescaled_parts(walk, acc, algebra.running_shift(carry[operand], joined[operand]), rhs,
                              (exchanged.at[2 * operand], exchanged.at[2 * operand + 1]))
              for operand, (acc, rhs) in enumerate(((dv_acc, do_slot.at[:, mine]),
                                                    (dk_acc, q_slot.at[:, mine])))]
    released = (*refill_names, "douts") if overlap_douts and "douts" not in refill_names else refill_names
    if released:
        if not walk.interpret:
            family.settled(0)
        for name in released:
            slots.release(name)
    dq_chunk = dq_strip_width(family, mine.size, q_slot.dtype)
    _add_dq_strips(
        k_smem, mine.size, dq_chunk,
        lambda rhs, cols: _parts_dq(walk, (exchanged.at[2], exchanged.at[3]), rhs,
                                    (tiles.block_q, cols), joined[1]),
        add_dq, q_first, whole=mine)
    return joined, (issued[1], issued[0])


def _load_shared_kv(family: mosaic.Family, k_ref, v_ref, k_smem, v_smem, loads, exchange: mosaic.Exchange,
                    row, k_first, key_head, block_k: int, share: int | jax.Array, consumers: int) -> None:
    """Load a shared-keys program's key and value tiles into shared memory: each consumer copies its own
    slice on CpAsync (where `loaded` takes no shared TMA barrier, published via `exchange`), else consumer 0
    issues one whole TMA load on `loads` for every ring family (including `MmaFed`)."""
    if isinstance(family, mosaic_sm80.CpAsync):
        own_k = block_k // consumers
        own = pl.ds(share * own_k, own_k)
        keys_view = (row, pl.ds(k_first + share * own_k, own_k), key_head)
        family.loaded(((k_ref.at[keys_view], k_smem.at[own], loads.at[0]),
                       (v_ref.at[keys_view], v_smem.at[own], loads.at[1])), issued=True)
        exchange.publish()
    else:
        keys_view = (row, pl.ds(k_first, block_k), key_head)
        family.loaded(((k_ref.at[keys_view], k_smem, loads.at[0]),
                       (v_ref.at[keys_view], v_smem, loads.at[1])), issued=share == 0)


@tuning.lowered_once(("walk",))
def _coop_launch(query, key, value, dout, peak, total, anchor, delta, key_index, spans: _Spans | None, *,
                 walk: _Backward) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The fast form's shared-keys launch (`BackwardTiles.shared_keys`): one resident key block per program
    walked by its reading query tiles (`_coop_step`), with each consumer adding its column share of dQ per
    tile and dK/dV into one shared ref (`stacked.zeros`). Returns fp32 dQ `[B, Qp, H, D]` and dK/dV
    `[B, Kp, KV, D]`."""
    batch, queries, heads, width = query.shape
    keys_padded, kv_heads = key.shape[1], key.shape[2]
    program, consumers = walk.program, walk.consumers
    family = program.family
    block_q, block_k = program.tiles.block_q, program.tiles.block_k
    columns = width // consumers
    q_steps = queries // block_q
    leaves, treedef = jax.tree.flatten(spans)
    # dK's and dV's zeros one ref of both, the program's views and the host's read of one grouping.
    shapes = [(batch, keys_padded, kv_heads, width)] * 2
    groups = stacked.groups(shapes)

    def body(*refs, streams):
        (q_ref, k_ref, v_ref, do_ref, *stat_refs), refs = refs[:9], refs[9:]
        spans_of, refs = treedef.unflatten(refs[:len(leaves)]), refs[len(leaves):]
        dq_ref, dkv_ref, k_smem, v_smem, exchanged, out_smem, loads, staged_meet, read_meet, *exponents = refs
        dk_ref, dv_ref = stacked.views([dkv_ref], groups)
        exchange = mosaic.Exchange(staged_meet, read_meet)
        row, head = family.program_index("batch"), family.program_index("heads")
        key_head = lax.div(head, heads // kv_heads)
        statistics, rows_of = _statistics(family, stat_refs, row, head, block_q, streamed=stats_streamed,
                                          anchored=False)
        views = {**_views_of(family, {"queries": q_ref, "douts": do_ref}, row, head, heads=heads),
                 **statistics}
        streams = family.opened(streams, views)
        k_first = family.program_index("k_tiles") * block_k
        lo, hi, whole = program.readers(k_first, q_steps, spans_of, row)
        streamed = _streamed([(lo, hi)] * consumers, walked=family.walks_streamed and spans is not None)
        run = program.whole_run(k_first, q_steps, spans_of)
        def consumer(index):
            # One walk across consumers: every consumer shares the same loop and barrier sites while slicing
            # its own keys and head columns by `index`.
            own_k = block_k // consumers
            _load_shared_kv(family, k_ref, v_ref, k_smem, v_smem, loads, exchange,
                            row, k_first, key_head, block_k, index, consumers)
            coords_of = functools.partial(_coords, family, spans_of, row, k_first=k_first + index * own_k,
                                          shape=(block_q, own_k), tile_keys=block_k)
            mine = pl.ds(index * columns, columns)
            smem = out_smem.at[index]
            dq_smem = smem.at[:, pl.ds(0, block_q)] if smem.ndim == 3 else smem.at[pl.ds(0, block_q)]
            dkv_smem = smem.at[:, pl.ds(0, block_k)] if smem.ndim == 3 else smem.at[pl.ds(0, block_k)]

            def add_dq(q_first, dq, span=mine):
                family.added(dq, dq_ref.at[row, pl.ds(q_first, block_q), head, span], walk.interpret,
                             smem=dq_smem)

            refill_names = _refill_names(family, stages, stats_streamed, anchored=False)
            overlap_douts = out_buffers > 1
            if exponents:
                step = functools.partial(_coop_sixteen_step, walk, index, (k_smem, v_smem), exchanged,
                                         exponents[0], rows_of, coords_of, whole, add_dq, exchange,
                                         refill_names, overlap_douts=overlap_douts)
            else:
                step = functools.partial(_coop_step, walk, index, (k_smem, v_smem), exchanged, rows_of,
                                         coords_of, whole, add_dq, exchange, refill_names,
                                         overlap_douts=overlap_douts)

            segments = functools.partial(program.segmented, step, run)

            shapes = ((block_k, columns), (block_k, columns))
            dk, dv = walked_sums(walk, streams, views, (lo, hi), streamed, index, segments, shapes,
                                 scaled=bool(exponents), common=family.walks_streamed)
            if not walk.interpret:
                family.store_wait(0)
            for value, ref in ((dk, dk_ref), (dv, dv_ref)):
                family.added(value, ref.at[row, pl.ds(k_first, block_k), key_head, mine], walk.interpret,
                             smem=dkv_smem)

        def producer():
            family.stream(streams, views, *streamed)

        family.scheduled(consumers, consumer, producer)

    stages = min(program.tiles.stages, q_steps)
    out_buffers = _coop_out_buffers(family, program.tiles, width, stages)
    # Its dQ the accumulator it adds into in place, the one shape its launch states and its zeros take.
    dq_shape = (batch, queries, heads, width)
    reduced = reducing(family, consumers, walk.reduces, scaled=staged_parts(query.dtype) > 1)
    stats_streamed = streamed_statistics(family, program.tiles, width, query.dtype, stages, reduced=reduced,
                                         allocations_of=_coop_allocations, anchored=False)
    scoped, rings = _coop_allocations(family, program.tiles, width, query.dtype, stages,
                                      reduced=reduced, streamed=stats_streamed)

    def entry(*refs):
        family.scoped(functools.partial(body, *refs), *scoped, streams=rings)

    grid, grid_names = launch_grid(family, heads, batch, keys_padded // block_k, "k_tiles",
                                   causal=walk.spec.form == "causal")
    launch = family.kernel(
        entry, out_type=(), grid=grid,
        grid_names=grid_names, consumers=consumers, interpret=walk.interpret,
        approx_math=walk.approx_math, name="attention_dkv_shared",
        registers=walk.registers(dq=False),
        # A score hook's warpgroups reserve their reduction scratch, and fp16's running scale's (`reducing`).
        reducing_warpgroups=reduced,
        reduces=fused_reduces(family, reduced) if family.operands_in_registers else True,
        # Its walk's statement, its work its emission's (`stated`); the model's products it owns
        # (`modelled`): dQ's, dK's, dV's and dP's.
        cost=stated(walk.spec, batch, heads,
                    tile_walk=TileWalk((queries, keys_padded), (block_q, block_k), keyed=True,
                                       sharing=consumers)),
        model_flops=modelled(walk.spec, batch, heads, walk.spec.queries or queries,
                             2 * width + 2 * value.shape[-1]))
    # The accumulators' zeros this launch's own (`launches.filled`): unbound, every layer's were one buffer.
    dq = jax.new_ref(launches.filled(dq_shape, jnp.float32, query, dout))
    dkv = stacked.zeros(shapes, groups, query, dout)
    launch(query, key, value, dout, peak, total, anchor, delta, key_index, *leaves, dq, *dkv)
    dk, dv = stacked.read(dkv, groups)
    return jax.freeze(dq), dk, dv
