"""The attention template's Mosaic GPU forward (`attention_mosaic.MosaicForward`'s launches; design §6, one
mainloop per overlap structure): the order of
an instruction family's bundle's steps (`mosaic.Family`: its roles, operand streams, products and layouts)
around the template's algebra (`attention_algebra`), FlashAttention-3's structure on the wgmma family
(`mosaic_sm90.WGMMA`). It holds no instruction, layout or stream barrier of its own: only the overlap
structure, the query block's load and the consumers' schedule.

One program a query head and the family's consumers' query blocks (two warpgroups on wgmma, each a block of
`Tiles.block_q` rows), beside the family's loads streaming the key and value tiles (`Family.stream`,
`Family.walk`), every slot released by every consumer. Two consumers take turns on the tensor cores (a
schedule barrier between them), so one's softmax runs under the other's products. A step issues S = Q·Kᵀ,
releases the key slot, and hands S to the algebra as a tile (`algebra.Keys`) whose values are the value slot
and whose product accumulates the narrowed weights from registers into the running sums in place; while it
runs the consumer waits for its next key tile. A block reads the key tiles its spans reach (a full or causal
call's from its places, a spans call's from its block map, `attention.block_map`) and masks only those it
does not see whole (`algebra.seen`); a consumer keeps releasing the slots its partner alone reads.

The forward over every call form of 16-bit operands under every hook (`Hooks`: the score hook and its
parameters on each tile, the softmax's initial state in the walk's start, the output hook on its output), the
base-2 fold and natural logits, under the default's guards over whole launches (`algebra.walked_launches`: a
program walks its keys once, so the call walks again in the natural form where some row's logits pass the
fold's reach, and its overflowed rows again shifting under headroom). Its legality rule is `refused`."""

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.float_bits import TWO_FACTOR_REACH
from dew.nn.kernels import generation, launches, targets, tuning
from dew.nn.kernels.templates import (
    across,
    after_walk,
    attention_algebra as algebra,
    attention_mosaic_deferred as deferred,
    attention_mosaic_launch as mosaic_launch,
    attention_settled as settled,
    mosaic,
    operands,
    outputs,
    product,
    rings,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import (
    Hooks,
    Kept,
    KeySpans,
    Kind,
    PaddedCall,
    Split,
    anchor_multipliers,
    by_power,
    head_width,
    kept,
    kept_dtype,
    kept_value,
    kind_of,
    kinds_of,
    output_hooked_rows,
    output_split,
    prescale,
    prologued,
    shared_place,
    sums_units,
    walked_initial,
)
from dew.nn.kernels.templates.attention_mosaic_program import (
    Tiles,
    _columns,
    _coords,
    _Hooked,
    _hooked_of,
    _padded,
    _param,
    _Program,
    _Spans,
    _spans_of,
    _width,
    bundle_of,
    entrywise_hook,
    forward_block_plan,
    head_first,
    head_flat,
    head_layout,
    head_slice,
    head_unlayout,
    held_params,
    issued_into,
    issued_pairs,
    output_stage_swizzle,
    padding_for,
    params_read,
    powered_in_kernel,
    query_swizzle,
    ref_width,
    refused,
    riding,
    scopes_products,
    score_places,
    score_stream,
    score_streams,
    stages_after_walks,
    transposed_swizzles,
    value_columns,
)
from dew.nn.kernels.templates.attention_mosaic_registers import ForwardRegisters, staged_prologue
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.hooks import NO_HOOK, Side
from dew.nn.kernels.templates.rings import Ref
from dew.nn.precision import power2
from dew.nn.programs import on_first_read

NATURAL_NAME = "_natural"
"""A natural walk's mark in its launch's kernel's name (`_launched`'s `name`): a fold's rewalk's, a compile's
refusal of which steps the rewalk's tiles alone where it runs apart (`MosaicForward._rewalked_apart`)."""


def _output_shape(batch, rows_out, heads, columns, *, heads_first: bool, heads_flat: bool) -> tuple:
    """The forward output's shape in the family's head layout (`head_flat`, `head_first`, or standard)."""
    if heads_flat:
        return (batch, rows_out, heads * columns)
    if heads_first:
        return (batch, heads, rows_out, columns)
    return (batch, rows_out, heads, columns)


def _out_types(query, value, value_width: int | None, out_dtype, *, parts: int, splits: int, peaks: bool,
               training: bool, finishes: bool, certified: int = 0, flags: bool = False,
               in_place: bool = False, heads_first: bool = False, heads_flat: bool = False) -> tuple:
    """`_launch`'s outputs' types, each stated as its operands' axes (`outputs.Output`): the query's batch
    rows (an fp32 call's `parts` stacked along them), queries and heads, and the value's columns, or a block's
    `value_width` where the launch walks one: a peak walk's maxima and anchor keys (`_peak_consumer`); a
    training walk's status, residual rows, anchor keys and split sums; else its status and output
    `[B, S·Qp, H, Dv]` (a split launch's slices along its query axis), and its finished rows where it
    `finishes`. A launch `in_place` into the plain launch's outputs (`_Read.into`) writes them in place and
    declares none of its own: a masked launch's programs that walk nothing write nothing, and an output they
    could leave unwritten (its rows' status, which none reads) is uninitialized memory (NSNAN-2)."""
    if in_place:
        return ()
    batch = outputs.axis(query, 0) // parts if parts > 1 else outputs.axis(query, 0)
    queries, heads = outputs.axis(query, 1), outputs.axis(query, 2)
    columns = outputs.axis(value, -1) if value_width is None else value_width
    rows_out = queries * splits
    # Its rows' maxima, which the fold's guard reads; a plain launch that `flags` its rows states their
    # rewalk and their block's beside them (`_Flags`).
    status_type = outputs.output(jnp.float32, batch, 3 if flags else 1, heads, rows_out)
    if peaks:
        # Its rows' maxima and anchor keys.
        return (outputs.output(jnp.float32, batch, heads, queries),
                outputs.output(jnp.int32, batch, heads, queries))
    if training:
        return (status_type, outputs.output(jnp.float32, batch, 5, heads, queries),
                outputs.output(jnp.int32, batch, heads, queries),
                outputs.output(jnp.float32, batch, heads, queries, columns))
    out_shape = _output_shape(batch, rows_out, heads, columns, heads_first=heads_first, heads_flat=heads_flat)
    out_type = (status_type, outputs.output(out_dtype, *out_shape))
    if finishes:
        out_type += (outputs.output(jnp.float32, batch, 2, heads, rows_out),)
    if certified:
        # The certify form's state after each of its `certified` key tiles (`certified_walk`).
        out_type += (outputs.output(jnp.float32, 2, batch, heads, certified, rows_out),
                     outputs.output(jnp.float32, batch, heads, certified, rows_out, columns))
    return out_type


def _stores_through_query(family: mosaic.Family, width: int, value_width: int, dtype, out_dtype) -> bool:
    """Whether an inference launch's output stores through its query's stage: where the two are as wide
    and as narrow, and the query's stage is staged as an output's is (`query_swizzle` None; a register
    family's 8-row tiles 32 bytes wide refuse the store ladder's rungs of fewer rows, FS-4324-DIAG1: "slice
    size (4) ... divisible by the tile size (8)" on an A100)."""
    return (value_width == width and out_dtype in (None, jnp.dtype(dtype))
            and query_swizzle(family) is None
            and output_stage_swizzle(family, value_width, out_dtype or dtype) is None)


def forward_products(family: mosaic.Family, tiles: Tiles, value_width: int, dtype, *, peaks: bool = False,
                     parts: int = 1, ahead: bool = False, scaled: bool = False, training: bool = False,
                     query_width: int | None = None, tmem_columns: int | None = None) -> tuple:
    """A forward program's products as its scope takes its issuer's scratch (`Family.scoped`'s `products`):
    each consumer's logits, a key tile wide, and, but a peak walk's, its weighted values, the values' width,
    whose left operand, the weights a key tile deep in the values' dtype (an fp32 call's bf16 parts), is a
    register value (`Issuer.register_products`); the logits issued a step ahead of their read where `ahead`
    (`logits_ahead`), in the two accumulators of those alone. A `training` walk's split sums take no maximum's
    factor (`algebra.anchored_step`), so they stay where the issuer keeps them across the walk
    (`Issuer.accumulated`'s `sums`: tcgen05's chunks, in tensor memory, no step reading them back), its
    product of the weights added onto them in place; beside them, an accumulator of the values' width a
    product that takes its own and is added into them after it: a `scaled` walk's small weights'
    (`algebra.at_scale`) and an fp16 call's (`product.Scaled`, `operands.Issuer.summed`). An inference walk's
    sums, which each step takes by its maximum's factor, a fresh accumulator a step's product, read back onto
    the sums its registers carry (kept in tensor memory and taken by its factor there, an inference forward
    over all 256 value columns of 16 heads over 4 spilled where its registers were priced within budget,
    et-kept-regs; a column block of the kept sums a half-lane tile is no Mosaic GPU layout, et-tmem-b)."""
    logits, ahead_logits = ((), (tiles.block_k,)) if ahead else ((tiles.block_k,), ())
    if peaks:
        return (tiles.consumers, logits, (), ahead_logits)
    lefts = ((tiles.block_k, jnp.bfloat16 if parts > 1 else dtype),)
    # An inference walk's sums kept too where `family`'s issuer takes each step's factor in its own memory
    # (`Issuer.rescales_kept`: tcgen05's rows, a row a lane).
    if not (training or family.rescales_kept):
        return (tiles.consumers, (*logits, value_width), lefts, ahead_logits)
    fresh = (value_width,) if scaled or jnp.dtype(dtype) == jnp.dtype(jnp.float16) else ()
    tail = ((), tmem_columns) if family.places_on_role else ()
    base = (tiles.consumers, (*logits, *fresh), lefts, ahead_logits, (value_width,), *tail)
    if family.places_on_role and query_width is not None and parts == 1:
        with_query = (tiles.consumers, (*logits, *fresh), (*lefts, (query_width, dtype)),
                      ahead_logits, (value_width,), *tail)
        if family.product_columns(with_query) <= (tmem_columns or 0):
            return with_query
    return base


def ring_stages(family: mosaic.Family, tiles: Tiles, keys: int) -> int:
    """Slots for this walk's reachable keys. A placed issuer needs its ahead slots even for one step;
    the producer loads only the steps in its reach, not an extra tile for the second slot."""
    floor = mosaic.ahead_stages(mosaic_launch.declared(ahead=True)) if family.places_on_role else 1
    return min(tiles.stages, max(floor, -(-keys // tiles.block_k)))


def logits_ahead(family: mosaic.Family, tiles: Tiles, value_width: int, dtype, *, stages: int,
                 peaks: bool = False, parts: int = 1, coded: bool = False, scaled: bool = False,
                 training: bool = False, tmem_columns: int | None = None) -> bool:
    """Whether a forward program issues each key tile's logits a step before its softmax reads them, the next
    tile's product running under this one's softmax (FlashAttention 4's S in flight, row 5368: a tile's wait
    for its logits and its softmax otherwise run in series, each longer than the tile's tensor work on a
    B200; FlashAttention 3's intra-warpgroup overlap on an H100's wgmma): where its issuer issues it ahead
    (`Issuer.issues_ahead`), its operands 16-bit and plain (no parts, no codes), its rings two steps deep
    (`mosaic.ahead_stages`), and every consumer's accumulators, the logits' second one among them, within
    the multiprocessor's tensor memory where its issuer keeps them there (`Issuer.product_columns`,
    `GpuTarget.tmem_columns`: two consumers' two 64-column logits and 128 value columns fill 512)."""
    floor = mosaic.ahead_stages(mosaic_launch.declared(ahead=True))
    if not family.issues_ahead or parts > 1 or coded or stages < floor:
        return False
    if not scopes_products(family):
        # A register family defers its weighted values a step instead (`_Program.deferred`, FlashAttention 3's
        # intra-warpgroup overlap: its PV under the next softmax), a plain inference walk's: a pin's alone
        # (`Tiles.ahead`) until an H100's native timing makes it the default (M-NA-86).
        return tiles.ahead is True and not (training or scaled)
    columns = family.product_columns(forward_products(family, tiles, value_width, dtype, peaks=peaks,
                                                      ahead=True, scaled=scaled, training=training,
                                                      tmem_columns=tmem_columns))
    return columns <= (tmem_columns or 0)


def pairs_turns(family: mosaic.Family, tiles: Tiles) -> bool:
    """Whether a launch's two consumers take their turns on the tensor cores in pairs of barriers
    (`Family.meeting`, `mosaic.Turns`): by default, unless its pin says not (`Tiles.turns`), on a family whose
    producer loads every step (`Family.takes_pingpong`). A walk that defers its weighted values takes them so
    (FlashAttention 3's warp-scheduler barriers: on named barriers at parity with the deferring walk alone,
    0.998-1.047x a GH200's d128 forward's, M-NA-126); another takes its turns at the pair's first
    (`Family.turn`)."""
    return tiles.turns is not False and tiles.consumers == 2 and family.takes_pingpong


def turn_barriers(family: mosaic.Family, tiles: Tiles, *, deferred: bool, interpret: bool):
    """A launch's consumers' turns' allocation: two named hardware barriers of the pair where a `deferred`
    walk takes its turns in pairs (`pairs_turns`, `mosaic.Turns`), whose turns arrive and wait in one
    instruction; two shared ones where it is interpreted or another walk's turns arrive and wait apart
    (`Family.turn_barriers`' unnamed, `Family.turn`'s `arrive`/`wait`: a named barrier has no wait of its
    own); else the family's one (`Family.schedule`)."""
    if not pairs_turns(family, tiles):
        return family.schedule(tiles.consumers)
    return family.turn_barriers(tiles.consumers, named=deferred and not interpret)


def _forward_allocations(family: mosaic.Family, tiles: Tiles, width: int, value_width: int, dtype,
                         residuals: bool, stages: int, *, peaks: bool = False, out_dtype=None,
                         page: int | None = None, certified: bool = False, codes=None, parts: int = 1,
                         interpret: bool = False, params: tuple = (), in_key: bool = False,
                         decides: bool = False, deferred: bool = False) -> tuple[list, dict, list]:
    """The forward program's allocations as `Family.scoped` takes them, in `_launch`'s order, and those it
    scopes after its walks (`after_walks`): its consumers' query stages and their rows' status; each one's
    output stage where the value is not as wide as the query and as narrow, `out_dtype`, the query's by
    default (the output stores through the query's stage where it is), a training forward's its split sums'
    fp32 (`_Residuals`), after the walks where the family scopes them apart (`stages_after_walks`); a training
    forward's or a peak walk's anchor keys' stage; the query loads' barriers and the consumers' turns'
    barriers (`turn_barriers`, named where a `deferred` walk pairs them); and its key and value streams in
    `stages` slots (`Family.streams`), a peak walk's keys alone, a paged call's tile of several pages of
    `page` keys loaded as `paged_reads` reads it (`interpret`ed, a gathered tile a copy a row of each of its
    swizzled tiles' columns, `Ring.parts`: the model prices the compiled launch's gather,
    `MosaicForward.staged_bytes` asking no interpretation); the query's stage at its swizzle
    (`query_swizzle`); a certify form's fp32 stage of a step's sums last (`certified_walk`). An fp32 call's
    `parts` (`MosaicForward.parts`) stage each tile's parts one above the other, the query's and each slot's
    rows `parts` times theirs, a part a copy of its own, its query loads a barrier each. The score hook's
    parameters (`params`, each its `Kind` and dtype) that ride the keys' stream take one each
    (`score_streams`: a tile's every consumer's rows of a key tile, a key vector's tile), staged plain, a
    step's block one copy, read where the keys' pages are not (no table gathers them)."""
    consumers, block_q, block_k = tiles.consumers, tiles.block_q, tiles.block_k
    scoped = [family.staged_memory((consumers, parts * block_q, width), dtype, query_swizzle(family)),
              *family.vector_stage((consumers, block_q), jnp.float32)]
    # The output's stage (a training walk's split sums', fp32), which no walk reads: after the walks on a
    # family that scopes them apart, in their slots (`stages_after_walks`).
    stage = None
    if residuals:
        # Stage split sums a chunk of their columns at a time where the family's stores take chunks
        # (`Family.stores_chunks`, `stores.staged_columns`, CUTLASS's sub-tiled epilogue): a wide
        # training program on two consumers fits within shared memory without a whole-width fp32 stage.
        chunk = stores.staged_columns(value_width, (jnp.float32,)) if family.stores_chunks else value_width
        stage = family.staged_memory((consumers, block_q, chunk), jnp.float32)
    elif not peaks and not _stores_through_query(family, width, value_width, dtype, out_dtype):
        out_dt = out_dtype or dtype
        if (swizzle := output_stage_swizzle(family, value_width, out_dt)) is not None:
            chunk = stores.staged_columns(value_width, (out_dt,), swizzle=swizzle)
            stage = family.staged_memory((consumers, block_q, chunk), out_dt, swizzle)
        elif family.stores_chunks:
            # Families whose TMA stores chunk narrower staging (`stores.stored`) need only one
            # swizzle-width chunk (e.g. 32 fp32 columns = 128 B/row), avoiding a whole-width fp32 stage
            # when an output hook widens `out_dtype` on a wide head.
            chunk = stores.staged_columns(value_width, (out_dt,))
            stage = family.staged_memory((consumers, block_q, chunk), out_dt)
        else:
            stage = family.staged_memory((consumers, block_q, value_width), out_dt)
    # Or over its rings' slots where its consumers alone read them (`Family.stages_over_rings`).
    after = [stage] if stage is not None and (stages_after_walks(family) or family.stages_over_rings) else []
    if stage is not None and not after:
        scoped.append(stage)
    if residuals or peaks:
        scoped += family.vector_stage((consumers, block_q), jnp.int32)
    if certified:
        scoped.append(family.staged_memory((consumers, block_q, value_width), jnp.float32))
    if codes is not None:
        # Quantized keys' and values' tiles as the products read them, a consumer's own (`Family.converted`).
        scoped.append(family.staged_memory((consumers, block_k, width), dtype,
                                           transposed_swizzles(tiles, "keys").get("keys")))
        scoped.append(family.staged_memory((consumers, block_k, value_width), dtype))
    if relays(family, tiles, peaks=peaks):
        # The weights' way to the values' product where the family's warps split them (`Family.relaying`).
        scoped.append(family.staged_memory((consumers, *family.relay_shape(block_q, block_k)), dtype,
                                           family.relay_swizzle))
    scoped += [family.load_barriers(consumers * parts),
               turn_barriers(family, tiles, deferred=deferred, interpret=interpret)]
    if decides:
        # A decided walk's verdicts, a word a consumer, and their barrier (`after_walk.Decided`).
        scoped += list(family.decided_scratch(consumers).values())
    # Its rings stage the keys and values as stored: quantized `codes` where given, an fp32 call's parts
    # one above the other.
    stored = dtype if codes is None else codes
    blocks = {"keys": ((parts * block_k, width), stored)}
    if not peaks and not in_key:
        # A value of the keys' leading columns its tile a view of the key slot's (`MosaicForward.in_key`).
        blocks["values"] = ((parts * block_k, value_width), stored)
    keyed = tuple(blocks)
    hooked = score_streams(family, params, "keys", consumers * block_q, block_k)
    blocks.update(hooked)
    # The logits' product reads the keys transposed.
    swizzles = {**transposed_swizzles(tiles, "keys"), **dict.fromkeys(hooked, swizzling.UNSWIZZLED)}
    if page is None or page >= tiles.block_k:
        streams = family.streams(blocks, stages, consumers, swizzles=swizzles,
                                 copies=dict.fromkeys(keyed, parts))
    elif not interpret or family.gathers_interpreted:
        streams = family.streams(blocks, stages, consumers, swizzles=swizzles, gathered=keyed)
    else:
        # Each row's copies as `rings.Ring.parts` makes them where no lane-level copy runs, at the swizzle the
        # slot is staged at (`rings.piece_copies`: none stated, layout inference's, one copy a row), so its
        # load barrier takes the arrivals they make: counted at a 128-byte swizzle the slot was not staged
        # at, a 128-wide step's barrier awaited 128 arrivals of its 64 rows' 64 copies forever (row 13656).
        copies = {name: blocks[name][0][0] * rings.piece_copies(*blocks[name], swizzles.get(name), 1)
                  for name in keyed}
        streams = family.streams(blocks, stages, consumers, swizzles=swizzles, copies=copies)
    return scoped, streams, after


def paged_reads(table: jax.Array, page: int, block_k: int) -> tuple[jax.Array, int]:
    """A paged call's page table `[B, pages]` and its keys a page as its launch reads a key tile through them
    (`_paged_views`): where a tile spans several pages, which its family gathers (`gathered.Ring`: the loading
    warpgroup's cp.async copies, one copy a tile whatever the page; `_pages_hold`), a table of one-key pages,
    each slot's row of the pools (`table[b, s // page] * page + s % page`), so any page that divides the tile
    takes it, one key a page (a page-1 pool's own); else the table and page as they are (whole tiles a
    page)."""
    if page >= block_k:
        return table, page
    rows = table[:, :, None] * page + jnp.arange(page, dtype=table.dtype)
    return rows.reshape(table.shape[0], -1), 1


def relays(family: mosaic.Family, tiles: Tiles, *, peaks: bool = False) -> bool:
    """Whether a forward launch's weights `[block_q, block_k]`, the logits' accumulator, reach the values'
    product through shared memory (`Family.relay_shape`): a decode step's 16-row mma.sync tile, its warps
    along the keys (`attention_mosaic_program.few_rows`); a peak walk takes no values' product."""
    return not peaks and bool(family.relay_shape(tiles.block_q, tiles.block_k))


def _output_spec(hooks: Hooks) -> tuple | None:
    """`(hook, kinds, dtypes)` for `forward_block_plan` / `entrywise_hook`, None when unhooked."""
    if hooks.output.fn is None:
        return None
    return (hooks.output.fn, kinds_of(hooks.output.sides),
            tuple(kept_dtype(side.value.dtype) for side in hooks.output.sides))


def _plain_walk(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                masked: bool = False, **walk):
    """Return `(spec, launch, finished, in_place, select)` for an inference forward walk (`_inference_walk`),
    the one owner of the `in_place` rewalk rule shared by `_fwd` and `_main_launch` (row 10677)."""
    if masked and hooks.output.fn is not None:
        raise ValueError("a masked walk rewalks in place, which an output hook formed past its launch does "
                         "not take")
    # A family that takes no masked rewalk in place (`Issuer.rewalks`: tcgen05's rows) rewalks in the guard's
    # branch, its plain launch's maxima the guard's (`algebra.walked_launches`).
    family = bundle_of(walk["tiles"], query.dtype)
    # A value of the keys' columns rewalks in the guard's branch: its launch reads no value array in place.
    mode = walk["tiles"].mode
    output = _output_spec(hooks) if mode is None else None
    tile = (walk["tiles"].block_q, _width(value.shape[-1], family, query.dtype))
    pointwise = (output is not None and entrywise_hook(output[0], output[1], output[2], tile) is not None)
    in_place = (mode[1] if mode is not None else rewalks_in_place(
        family, query, value, masked=masked, has_output_mod=hooks.output.fn is not None,
        in_key=bool(walk.get("in_key")), pointwise_output=pointwise, tiles=walk["tiles"]))
    spec, launch, finished, select = _inference_walk(query, key, value, spans, hooks, masked=masked,
                                                     flagged=in_place, **walk)
    return spec, launch, finished, in_place, select


class _WalkPlan(NamedTuple):
    """Prepared walk's fold spec, prescale power, active geometry, and padded extents: shared by `_prepared`
    and `scales_into` so fold, padding, layout, and in-place column admission come from one place."""

    spec: algebra.Forward
    taken: float
    geometry: Tiles
    padded_q: int
    value_width: int

    def admits_in_place(self, tiles: Tiles, hooks: Hooks, out_dtype) -> bool:
        """Whether every launch of this walk (main and natural rewalk when reached) has equal-width column
        blocks (`uniform_columns`) and keeps any output hook in-kernel."""
        output = _output_spec(hooks)
        walks = (tiles, tiles.relaunch) if self.spec.reaches else (tiles,)
        return all(
            uniform_columns(self.value_width, at.columns)
            and (output is None or not forward_block_plan(
                self.value_width, at.columns, out_dtype, has_output_mod=True, training=False,
                output=output, rows=at.block_q).split)
            for at in walks)

    def raw_types(self, family: mosaic.Family, batch: int, heads: int, out_dtype, *,
                  rows: bool) -> tuple[tuple[tuple[int, ...], jnp.dtype], ...]:
        """Expected `(shape, dtype)` pairs of the padded raw outputs written by this walk."""
        out_dt = jnp.dtype(out_dtype)
        out_shape = _output_shape(batch, self.padded_q, heads, self.value_width,
                                  heads_first=head_first(family, out_dt, self.value_width),
                                  heads_flat=head_flat(family, out_dt, self.value_width))
        expected: tuple[tuple[tuple[int, ...], jnp.dtype], ...] = ((out_shape, out_dt),)
        if rows:
            expected += (((batch, 2, heads, self.padded_q), jnp.dtype(jnp.float32)),)
        return expected


def _walk_plan(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
               scale: float, natural: bool, tiles: Tiles, family: mosaic.Family, subtracted: bool = False,
               scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = True) -> _WalkPlan:
    """Fold spec, prescale power, active geometry, and padded extents for a forward walk (`_prepared`)."""
    weights = query.dtype if scales is not None else value.dtype
    spec, taken = folded_form(
        spans.form, spans.keys, ids=spans.query_ids is not None, dtype=query.dtype,
        width=query.shape[3], scale=scale, natural=natural, score_mod=hooks.score.fn,
        subtracted=subtracted, excluded=spans.excluded,
        # A quantized model's codes and values, each at most 127, sum far within fp32.
        headroom=scaled and hooks.rounds is None and algebra.headroom(weights),
        initial=hooks.initial is not None, rounds=hooks.rounds,
        dropped=1.0 if hooks.drop is None else hooks.drop.bound,
        # Its sums hold the reach: no state beside a walk of no headroom (`refused`).
        units=sums_units(hooks.drop, headroom=algebra.headroom(weights),
                         initial=hooks.initial is not None),
        largest=algebra.largest_of(weights, hooks))
    geometry = tiles if spec.reaches else tiles.main_walk()
    padded_q = _padded(query.shape[1], key.shape[1], geometry)[0]
    return _WalkPlan(spec, taken, geometry, padded_q, _width(value.shape[3], family, query.dtype))


def scales_into(scaled_op, scaled_config: Tiles, query, key, value, spans: KeySpans, hooks: Hooks, scales,
                raw: tuple[jax.Array, ...], *, rows: bool, target: targets.GpuTarget) -> bool:
    """Whether `scaled_op` at `scaled_config` can overwrite `raw` in place under a device `active` predicate
    with no host-sync branch (row 15740): identical padded output layout, uniform column blocks, in-kernel
    hook, and `rewalks`."""
    scaled_family = bundle_of(scaled_config, query.dtype, target=target)
    if not scaled_family.rewalks or scaled_op.reads_key_slot(scaled_family):
        return False
    plan = _walk_plan(query, key, value, spans, hooks, scale=scaled_op.scale, natural=scaled_op.natural,
                      tiles=scaled_config, family=scaled_family, subtracted=scaled_op.subtracted,
                      scales=scales, scaled=True)
    if not plan.admits_in_place(scaled_config, hooks, scaled_op.out_dtype):
        return False
    batch = query.shape[0] // scaled_op.parts
    expected = plan.raw_types(scaled_family, batch, query.shape[2], scaled_op.out_dtype or query.dtype,
                              rows=rows)
    return tuple((a.shape, jnp.dtype(a.dtype)) for a in raw) == expected


def scaled_forward(scaled_op, scaled_ba, arguments: tuple, *, residuals: Kept, interpret: bool,
                   may: jax.Array, dispatched: Callable, family: mosaic.Family, spans: KeySpans,
                   hooks: Hooks, scales, target: targets.GpuTarget, in_place_eligible: bool):
    """Run `MosaicForward._fwd`'s scaled guard: overwrite the common walk's padded outputs in place under a
    device `active` predicate when eligible and layouts match (row 15740), else `jax.lax.cond`."""
    query, key, value = arguments[:3]
    if in_place_eligible and family.rewalks:
        with tuning.pinned_where_taken(scaled_op, scaled_ba) as taken:
            scaled_config = (taken.completed(scaled_ba, taken.config) if taken.config is not None
                             else taken.taken(scaled_ba))
            if scaled_config is not None:
                spec, launch, finished, in_place, select = dispatched()
                raw = algebra.walked_launches(spec, launch, in_place=in_place, select=select)
                configured = taken.replace(config=scaled_config)
                if scales_into(scaled_op, scaled_config, query, key, value, spans, hooks, scales, raw,
                               rows=residuals is Kept.OUTPUT, target=target):
                    return configured(*arguments, residuals=residuals, interpret=interpret,
                                      into_raw=raw, active=may.astype(jnp.int32)[None])
                return jax.lax.cond(
                    may, lambda: configured(*arguments, residuals=residuals, interpret=interpret),
                    lambda: finished(raw))

    def rare():
        with tuning.pinned_where_taken(scaled_op, scaled_ba) as taken:
            return taken(*arguments, residuals=residuals, interpret=interpret)

    def launched():
        spec, launch, finished, in_place, select = dispatched()
        return finished(algebra.walked_launches(spec, launch, in_place=in_place, select=select))

    return jax.lax.cond(may, rare, launched)


def rewalks_in_place(family: mosaic.Family, query, value, *, tiles: Tiles, masked: bool = False,
                     has_output_mod: bool = False, in_key: bool = False,
                     target: targets.GpuTarget | None = None,
                     pointwise_output: bool = False) -> bool:
    """Whether an inference forward walk's natural rewalk runs in place (`masked=True`, rows 10677, 11852):
    shared by `_plain_walk` and `MosaicForward._relaunched` so emission and register planning agree."""
    if not family.rewalks or in_key:
        return False
    dvp = _width(value.shape[-1], family, query.dtype)
    if not (uniform_columns(dvp, tiles.columns) and uniform_columns(dvp, tiles.relaunch.columns)):
        return False
    if masked:
        return True
    if has_output_mod and not pointwise_output:
        return False
    gpu = generation.gpu_target() if target is None else target
    if gpu.memory_rate is None or gpu.launch_seconds is None:
        return False
    rows = query.shape[0] * query.shape[1] * query.shape[2]
    copied = 2 * rows * value.shape[-1] * jnp.dtype(query.dtype).itemsize
    return copied / gpu.memory_rate > 3 * gpu.launch_seconds


class _Flags(NamedTuple):
    """A masked rewalk's flags (`[B, H, S·Qp]` fp32, nonzero set, a split launch's slice by slice): each row's
    rewalk (`algebra.rewalks`) and its block's of `granule` rows (any of the block's, at each of its rows),
    as a plain launch that flags its rows states them (`_launched`'s `flags`) or its live rows give them in
    XLA (`of`). A program walks where some slice's block among its rows is set, and keeps and guards a row
    set in some slice (`_walked_program`, `_sliced_any`): a row's slices rewalk together."""
    rows: jax.Array
    blocks: jax.Array
    granule: int

    @classmethod
    def of(cls, live: jax.Array, granule: int) -> "_Flags":
        rows = live.astype(jnp.float32)
        blocked = rows.reshape(*rows.shape[:2], -1, granule)
        blocks = jnp.broadcast_to(blocked.max(axis=-1, keepdims=True), blocked.shape)
        return cls(rows, blocks.reshape(rows.shape), granule)

    @classmethod
    def stated(cls, status: jax.Array, granule: int) -> "_Flags":
        return cls(status[:, 1], status[:, 2], granule)


def _inference_walk(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                    scale: float, natural: bool, tiles: Tiles, interpret: bool, rows: bool = False,
                    out_dtype=None, masked: bool = False, splits: int = 1, table: jax.Array | None = None,
                    sources: jax.Array | None = None, subtracted: bool = False,
                    flagged: bool = False, scales: tuple[jax.Array, jax.Array] | None = None,
                    parts: int = 1, scaled: bool = True, counts: bool = True,
                    registered: ForwardRegisters | None = None, in_key: bool = False, decides: bool = False,
                    tmem_columns: int | None = None, products: tuple | None = None):
    """The inference walk's launches: its spec and `launch(form, live, into)` as `algebra.walked_launches`
    takes them and `finished`, its outputs from the walk's: `MosaicForward`'s launch without residuals, at
    `tiles`, under the fold's guard over whole launches (`algebra.walked_launches`), a `scaled` walk's rows'
    sums scaled where they could pass fp32's largest (`algebra.SCALED_WALK`: a walk of a cache's, every
    tile, `MosaicForward`); its launches' work stated to Dew's FLOP count where it `counts` (a rare call's
    scaled op's states none, `MosaicForward.scaled`), but for the fold's rewalk's. A launch a block of the
    value columns where its tiles walk a block (`Tiles.columns`): an output hook reads a row's whole output,
    so where there is one the blocks store theirs in fp32 and the hook runs on the rows they make in XLA
    (`template.output_hooked`, the reference's own), rounded once after it.

    With `rows`, the training forward that keeps its output for the backward's D (`takes_output_residuals`):
    the output and the residuals every mainloop's training forward gives, from the plain launch's finished
    rows, no anchor key and the output as the split sums (`output_split`).

    A `flagged` walk (one that rewalks in place, `algebra.walked_launches`' `in_place`) has its plain launch
    state its rows' rewalk flags (`_launch`'s `flags`, `_Flags`), which the masked rewalk reads as they are:
    no array operation between the two launches. An fp32 call's operands enter as their `parts`
    (`MosaicForward.parts`), stacked along the batch axis, each launch reading them so (`_launch`'s
    `parts`). Its launches state their registers by `registered` (`_launch`'s)."""
    family = bundle_of(tiles, query.dtype)
    call, spec, (raw, k, v), (spans_of, hooked), taken, hooks = _prepared(
        query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles, family=family,
        table=table, subtracted=subtracted, scales=scales, scaled=scaled)
    # A paged call's table, its rows' pages whole blocks of the call's, and its pools' page (`_launch`'s
    # `table`).
    paged = (None if call.table is None or call.page is None
             else paged_reads(call.table, call.page, tiles.block_k))
    def launch(form: algebra.Forward, live: "jax.Array | _Flags | None", into: tuple | None = None,
               active: jax.Array | None = None
               ) -> "tuple[tuple, jax.Array, None] | tuple[tuple, None, _Flags | None]":
        # The natural form's rewalk at its own tiles (`Tiles.relaunch`), its spans' block map of them.
        at, at_spans = _form_tiles(spec, call, form, tiles, spans_of)
        q, form = _rewalked(spec, form, raw, taken, hooks, bundle_of(at, raw.dtype), parts=parts)
        # A rewalk's flags: those the plain launch stated of its rows (`flagged`), else its live rows'.
        flags = (None if live is None else live if isinstance(live, _Flags)
                 else _Flags.of(live.reshape(*live.shape[:2], -1), at.block_q))
        # A rewalk into existing outputs (`algebra.walked_launches`' `in_place` or `active`): masked when
        # `flags` names live rows, else unmasked under `active` (`_Read.into`, `_Read.active`).
        in_place = ({"into": into, "keeping": None if flags is None else flags.rows}
                    if into is not None else {})
        stated = flagged and live is None and (into is None or active is not None)
        # The launch on the family arranged for its own tiles (`bundle_of`), as its derivation priced it: a
        # natural rewalk's key tile its own (`Tiles.relaunch`).
        walk = _InferenceWalk(bundle_of(at, query.dtype), spec, call, hooks, hooked, k, v, interpret, rows,
                              out_dtype, masked, splits, paged, sources, parts, counts, registered, in_key,
                              decides, tmem_columns, products)
        return _plain_launches(walk, q, form, at, at_spans, flags, in_place, stated=stated, into=into,
                               active=active)
    def select(mask: jax.Array, natural: tuple, folded: tuple) -> tuple:
        row_mask = (jnp.broadcast_to(jnp.any(mask, axis=2, keepdims=True), mask.shape)
                    .reshape(*mask.shape[:2], -1) if splits > 1 else mask)
        nat_out = head_unlayout(family, natural[0], query.shape[2])
        fld_out = head_unlayout(family, folded[0], query.shape[2])
        out = head_layout(family, algebra.select_row(row_mask, nat_out, fld_out, (0, 2, 1)))
        return (out, *(algebra.select_row(row_mask, n, f, (0, 2, 3))
                       for n, f in zip(natural[1:], folded[1:], strict=True)))

    return (spec, launch, functools.partial(_walked_outputs, queries=call.queries, heads=query.shape[2],
                                            width=value.shape[3], rows=rows, splits=splits, family=family),
            select)


class _InferenceWalk(NamedTuple):
    """What an inference walk's launches share (`_inference_walk`'s `launch`): its family and form, the padded
    call and its hooks (`_prepared`), its keys and values, and the walk's options: its output's dtype by name
    (`MosaicForward.out_dtype`), the query's where None."""

    family: mosaic.Family
    spec: algebra.Forward
    call: PaddedCall
    hooks: Hooks
    hooked: _Hooked
    k: jax.Array
    v: jax.Array
    interpret: bool
    rows: bool
    out_dtype: str | None
    masked: bool
    splits: int
    paged: tuple | None
    sources: jax.Array | None
    parts: int = 1
    counts: bool = True
    """Whether its launches state their work to Dew's FLOP count (`_launch_flops`)."""
    registered: ForwardRegisters | None = None
    """The call's facts its launches' registers read (`_launch`'s `registered`)."""
    in_key: bool = False
    """Whether its values are its keys' leading columns (`MosaicForward.in_key`), read from the key slot."""
    decides: bool = False
    """Whether its launches' consumers walk again scaled where a row's sums passed fp32's largest
    (`after_walk.Decided`, `MosaicForward.decided`): the fold's rewalk's too, whose rows' sums pass it alike
    (an unscaled rewalk left the decode step's overflowing rows no number)."""
    tmem_columns: int | None = None
    """The target's tensor-memory column capacity (`GpuTarget.tmem_columns`), passed from planning."""
    products: tuple | None = None
    """The placed launch's planned product tuple (`MosaicForward._products`), when preselected by planning."""


def _plain_launches(walk: _InferenceWalk, q: jax.Array, form: algebra.Forward, at: Tiles, at_spans,
                    flags: "_Flags | None", in_place: dict, *, stated: bool, into: tuple | None,
                    active: jax.Array | None = None
                    ) -> "tuple[tuple, jax.Array, None] | tuple[tuple, None, _Flags | None]":
    """An inference walk's launch, or a masked rewalk, at tiles `at` in `form` (`_inference_walk`'s `launch`):
    a launch a block of the value columns where its tiles walk a block (`Tiles.columns`), the blocks' outputs
    side by side, their rows' statistics alike; an output hook of a row's whole output in XLA past them."""
    family, spec, hooks, hooked, k, v = walk.family, walk.spec, walk.hooks, walk.hooked, walk.k, walk.v
    interpret, rows, out_dtype, splits = walk.interpret, walk.rows, walk.out_dtype, walk.splits
    paged, sources, parts = walk.paged, walk.sources, walk.parts
    walks = None if flags is None else flags
    plan = forward_block_plan(v.shape[-1], at.columns, out_dtype, has_output_mod=hooks.output.fn is not None,
                              training=False, output=_output_spec(hooks), rows=at.block_q)
    split = plan.split
    blocks = _column_blocks(v, hooked, at.columns,
                            output_kinds=kinds_of(hooks.output.sides) if not split and into is None else None)
    # A scaled launch's keys' magnitudes the call's (`_largest`) but a cache walk's, which its value slots
    # give (a masked or paged walk's, or one over a cache's rows or codes, whose rows its views gather).
    if form.headroom and not walk.masked and paged is None and sources is None and hooked.scales is None:
        blocks = [(first, values, held._replace(magnitudes=_magnitudes(values, held, parts)))
                  for first, values, held in blocks]
    # In place, a block of the columns reads them where they lie and writes its own of the whole
    # output's (`_launch`'s `column_width`).
    planned = (walk.products if (walk.products is not None and walk.family.places_on_role
                                 and form.natural == spec.natural)
               else (None,) * len(blocks))
    status_ref = (jax.new_ref(jnp.zeros(
        (q.shape[0] // parts, 3 if stated and len(blocks) == 1 else 1, q.shape[2], q.shape[1] * splits),
        jnp.float32)) if into is not None and flags is None and form.reaches else None)
    launched = [mosaic_launch._launch(q, k, v if into is not None and first is not None else values, at_spans,
                        held._replace(output=()) if split else held,
                        spec=form, hooks=_unhooked(hooks) if split else hooks, tiles=at,
                        family=family, training=False, interpret=interpret, parts=parts,
                        counted=walk.counts and form.natural == spec.natural, finishes=rows, columns=first,
                        splits=splits, registered=walk.registered, in_key=walk.in_key,
                        decides=walk.decides, tmem_columns=walk.tmem_columns,
                        products=block_products,
                        table=paged, sources=sources,
                        out_dtype=plan.out_dtype, walks=walks,
                        shared_by=len(blocks),
                        column_width=(values.shape[-1] if into is not None and first is not None
                                      else None), flags=stated and len(blocks) == 1,
                        status=status_ref, active=active, total_value_width=v.shape[-1], **in_place)
                for (first, values, held), block_products in zip(blocks, planned, strict=True)]
    if into is not None:
        if flags is not None:
            return (), None, flags
        assert active is not None, "an unmasked in-place launch requires an active predicate"
        if status_ref is None:
            return (), None, None
        status = jax.freeze(status_ref)
        if stated and len(blocks) == 1:
            return (), None, _Flags.stated(status, at.block_q)
        maxima = status[:, 0]
        return (), maxima.reshape(*maxima.shape[:2], splits, -1) if splits > 1 else maxima, None
    status, _, *finished = launched[0]
    if len(launched) == 1:
        out = launched[0][1]
    else:
        joined = jnp.concatenate([head_unlayout(family, block[1], q.shape[2]) for block in launched], axis=-1)
        out = head_layout(family, _output_whole(joined, hooks, hooked, out_dtype or q.dtype, split))
    if stated and len(blocks) == 1:
        # Its rows' rewalk flags as its programs stated them (`algebra.walked_launches`' contract).
        return (out, *finished), None, _Flags.stated(status, at.block_q)
    # Its rows' maxima a slice at a time, `[B, H, S, Qp]`, as `algebra.walked_launches` reads a launch's
    # (its last axis a slice's queries, which the guard's own rows and padding are positions along).
    maxima = status[:, 0]
    return (out, *finished), maxima.reshape(*maxima.shape[:2], splits, -1) if splits > 1 else maxima, None


class SplitOutput(NamedTuple):
    """A split inference launch's outputs as its launch wrote them, padded (`_walked_outputs`, row 8775):
    its slices' outputs `[B, S, Qp, H, Dvp]` and stacked maxima and denominators `[2, B, H, S, Qp]`,
    which `merged.merged_split` merges where they lie."""

    padded: jax.Array
    stacked: jax.Array


def _walked_outputs(walked: tuple, *, queries: int, heads: int, width: int, rows: bool, splits: int,
                    family: mosaic.Family):
    """The inference walk's outputs from its launches' (`_inference_walk`'s `finished`), unpadded to the
    call's `queries` and value `width`: the output, and with `rows` its finished maxima and denominators, an
    anchor key of none and the output as the split sums. A split launch's are its slices along the query
    axis (`_launch`'s `splits`) as its launch wrote them, padded: `[B, S, Qp, H, Dvp]`, and its maxima and
    denominators stacked, `[2, B, H, S, Qp]`, each slice's its own, which its caller merges where they lie
    (`merged.merged_split`)."""
    out, *rows_of = walked
    out = head_unlayout(family, out, heads)
    if splits > 1:
        stacked = jnp.swapaxes(rows_of[0], 0, 1)
        return SplitOutput(out.reshape(out.shape[0], splits, -1, *out.shape[2:]),
                           stacked.reshape(*stacked.shape[:3], splits, -1))
    out = out[:, :queries, :, :width]
    if not rows:
        return out
    maximum, total = rows_of[0][:, 0, :, :queries], rows_of[0][:, 1, :, :queries]
    return out, maximum, total, jnp.full(maximum.shape, -1, jnp.int32), output_split(out)


def uniform_columns(total: int, columns: int | None) -> bool:
    """Whether `column_slices(total, columns)` produces equal-width blocks, as `_launch`'s block-index
    encoding requires for in-place reads and writes (`total % value_columns(total, columns) == 0`)."""
    return total % value_columns(total, columns) == 0


def column_slices(total: int, columns: int | None) -> list[tuple[int | None, int]]:
    """The `(first, width)` partition of `total` value columns walked `columns` at a time (`value_columns`):
    `[(None, total)]` where one block covers all columns (row 9528)."""
    width = value_columns(total, columns)
    if width >= total:
        return [(None, total)]
    return [(first, min(width, total - first)) for first in range(0, total, width)]


def _column_blocks(value: jax.Array, hooked: _Hooked, columns: int | None, *,
                   output_kinds: tuple[Kind, ...] | None = None
                   ) -> list[tuple[int | None, jax.Array, _Hooked]]:
    """The blocks of `value`'s columns a launch walks `columns` at a time (`column_slices`), each its first
    column, its slice and `hooked` with the initial state's sums (and `Kind.OUTPUT` hook sides where
    `output_kinds` is given) of its own columns: the whole, first None, where a block holds every column."""
    slices = column_slices(value.shape[-1], columns)
    if len(slices) == 1 and slices[0][0] is None:
        return [(None, value, hooked)]

    def held(first: int, width: int) -> _Hooked:
        updated = hooked
        if updated.initial is not None:
            updated = updated._replace(
                initial=(*updated.initial[:2], updated.initial[2][..., first:first + width]))
        if output_kinds is not None and updated.output:
            updated = updated._replace(output=tuple(
                arr[..., first:first + width] if kind is Kind.OUTPUT else arr
                for arr, kind in zip(updated.output, output_kinds, strict=True)))
        return updated

    return [(first, value[..., first:first + width], held(first, width))
            for first, width in slices if first is not None]


def _unhooked(hooks: Hooks) -> Hooks:
    """`hooks` without the output hook, which a launch of a block of the value columns leaves to XLA."""
    return dataclasses.replace(hooks, output=NO_HOOK)


def _output_whole(out: jax.Array, hooks: Hooks, hooked: _Hooked, dtype, hooked_blocks: bool) -> jax.Array:
    """The blocks' output `out` `[B, Qp, H, Dv]` side by side, the output hook run in XLA over each row's
    whole output where the blocks' launches left it (`hooked_blocks`), in `dtype`."""
    if not hooked_blocks:
        return out
    return _output_hooked(out, hooks, hooked).astype(dtype)

def _form_tiles(spec: algebra.Forward, call, form: algebra.Forward, tiles: Tiles, spans_of):
    """The tiles a launch of `form` takes, and its spans' block map: the call's own (`spec`'s form) at
    `tiles`, the natural form's rewalk of a fold's call at `tiles.relaunch`, whose block map counts its own
    key tile (`_spans_of`)."""
    if form.natural == spec.natural:
        return tiles, spans_of
    at = tiles.relaunch
    if (at.block_q, at.block_k, at.consumers) == (tiles.block_q, tiles.block_k, tiles.consumers):
        return at, spans_of
    return at, _spans_of(spec, call, at.block_q, at.block_k, pair=at.consumers * at.block_q)


def _output_hooked(out: jax.Array, hooks: Hooks, hooked: _Hooked) -> jax.Array:
    """The normalized output `out` `[B, Qp, H, Dv]` fp32 under the output hook in XLA, its parameters as the
    launches compute it on them (`hooked`, padded to the call's blocks, `kept_value`;
    `template.output_hooked_rows`)."""
    params = tuple(Side(kept_value(array), param.axes)
                   for array, param in zip(hooked.output, hooks.output.sides, strict=True))
    return output_hooked_rows(out, hooks.output.fn, params)


def _training_walk(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                   scale: float, natural: bool, tiles: Tiles, interpret: bool, scaled: bool = False,
                   counts: bool = True, registered: ForwardRegisters | None = None,
                   tmem_columns: int | None = None, out_dtype):
    """`MosaicForward`'s training launches at `tiles`, two a form: a walk of the logits alone for each row's
    anchor, its first key at the keys' largest logit (`_peak_consumer`), then the algebra's training step
    at that anchor and maximum (`algebra.anchored_step`) taken in place, the split sums `B` and the rows'
    sums its residuals, with no value row kept or picked; the output is `B` and the anchor's own term over the
    denominator (`algebra.split_output`, `output_of`), its value row gathered in XLA. A `scaled` walk's
    sums are at each row's scale (`algebra.SCALED_WALK`, the op a call some row of which can be scaled
    launches, `MosaicForward.scaled`), the split sums and rows' weights of its column blocks joined at the
    largest of their rows' shifts. Returns `(spec, launch, finished, select)` as `_inference_walk` does."""
    family = bundle_of(tiles, query.dtype)
    call, spec, (raw, k, v), (spans_of, hooked), taken, hooks = _prepared(
        query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles, family=family,
        scaled=scaled)
    value_width = value.shape[3]
    def launch(form: algebra.Forward, live: jax.Array | None, into=None, active=None):
        del live, into, active
        # The natural form's rewalk at its own tiles (`Tiles.relaunch`), its spans' block map of them.
        at, at_spans = _form_tiles(spec, call, form, tiles, spans_of)
        q, form = _rewalked(spec, form, raw, taken, hooks, bundle_of(at, raw.dtype))
        counted = counts and form.natural == spec.natural
        # The launches on the family arranged for their own tiles (`bundle_of`), as their derivation priced
        # them: a natural rewalk's key tile its own (`Tiles.relaunch`).
        launching = bundle_of(at, query.dtype)
        found = mosaic_launch._launch(q, k, v, at_spans, hooked, spec=form, hooks=hooks, tiles=at,
                                      family=launching, training=False, interpret=interpret, peaks=True,
                                      counted=counted, registered=registered, tmem_columns=tmem_columns)

        # A training launch a block of the value columns where its tiles walk a block (`Tiles.columns`, row
        # 2526), each block's split sums side by side, their rows alike.
        # A scaled launch's keys' magnitudes the call's (`_largest`).
        launched = [mosaic_launch._launch(q, k, values, at_spans,
                            held._replace(magnitudes=_magnitudes(values, held, 1)) if form.headroom else held,
                            spec=form, hooks=hooks, tiles=at, family=launching, training=True,
                            interpret=interpret, anchors=found, counted=counted, columns=first,
                            registered=registered, tmem_columns=tmem_columns)
                    for first, values, held in _column_blocks(v, hooked, at.columns)]
        status, rows, anchors, _ = launched[0]
        if form.headroom and len(launched) > 1:
            # Each block's rows scale by its own columns' values: its split sums and rows' weights taken to
            # the largest of the blocks' shifts, a power of two on each.
            shift = functools.reduce(jnp.maximum, [block[1][:, 4] for block in launched])
            others = jnp.concatenate([power2(block[3], (block[1][:, 4] - shift)[..., None],
                                             reach=TWO_FACTOR_REACH) for block in launched], axis=-1)
            rows = rows.at[:, 2:4].set(power2(rows[:, 2:4], (rows[:, 4] - shift)[:, None],
                                              reach=TWO_FACTOR_REACH))
            rows = rows.at[:, 4].set(shift)
        else:
            others = jnp.concatenate([block[3] for block in launched], axis=-1)
        split = Split(others, rows[:, 2], rows[:, 3], rows[:, 4])
        # Each row's anchor's value row (`[B, H, Qp, Dv]`): its key head's at its key, gathered.
        batch, kv_heads, keys_count = v.shape[0], v.shape[2], v.shape[1]
        kv_of = jnp.arange(q.shape[2]) // (q.shape[2] // kv_heads)
        places = ((jnp.arange(batch)[:, None, None] * kv_heads + kv_of[None, :, None]) * keys_count + anchors)
        value_rows = jnp.take(jnp.swapaxes(v, 1, 2).reshape(-1, v.shape[-1]), places, axis=0)
        # Under dropout the anchor's own weight where its draw keeps it, by the sums' units, as
        # `algebra.joined` takes it.
        own = (split.own if hooks.drop is None
               else kept(split.own, anchor_multipliers(hooks.drop, anchors), form.units))
        acc = algebra.split_output(split.others, own, value_rows)
        # The joined sums over the denominator at their rows' scale (`algebra.split_residuals`), a dropping
        # call's over the rest of its multiplier too, in the one division (`algebra.dropped_total`), stored as
        # the finish stores it (`algebra.settled_store`), in XLA.
        total = rows[:, 1] if not form.headroom else power2(rows[:, 1], -split.shift, reach=TWO_FACTOR_REACH)
        dropped, divisor = algebra.dropped_total(form, acc, total)
        out = algebra.output_of(dropped, divisor, guarded=form.guarded or hooks.initial is not None,
                                held=form.largest)
        stored = dataclasses.replace(form, narrowed=algebra.narrowed_of(out_dtype), registered=False)
        out = algebra.settled_store(stored, out, dropped, divisor, hooked=hooks.output.fn is not None)
        out = _output_hooked(jnp.swapaxes(out, 1, 2), hooks, hooked)
        return (out.astype(out_dtype), rows[:, 0], rows[:, 1], anchors, split), status[:, 0], None

    def finished(walked):
        out, maximum, total, anchors, split = walked
        queries = call.queries
        split = Split(split.others[:, :, :queries, :value_width], split.own[:, :, :queries],
                      split.others_total[:, :, :queries], split.shift[:, :, :queries])
        return (out[:, :queries, :, :value_width], maximum[:, :, :queries], total[:, :, :queries],
                anchors[:, :, :queries], split)

    def select(mask: jax.Array, natural: tuple, folded: tuple) -> tuple:
        out = algebra.select_row(mask, natural[0], folded[0], (0, 2, 1))
        rest = jax.tree.map(lambda n, f: algebra.select_row(mask, n, f, (0, 1, 2)),
                            natural[1:], folded[1:])
        return (out, *rest)

    return spec, launch, finished, select


def _prepared(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
              scale: float, natural: bool, tiles: Tiles, family: mosaic.Family,
              table: jax.Array | None = None, subtracted: bool = False,
              scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = True):
    """The mainloop's operands: queries padded to whole consumer groups, keys and values to whole key tiles of
    the forward and its rewalk (`Tiles.query_multiple` and `key_multiple`). Padding the keys to the query
    multiple copied 8192 keys and values just for a 192-row query group. Head widths fill whole swizzled rows
    (`_columns`). Its `algebra.Forward` (a `scaled` walk's rows' sums scaled where its values can carry them
    past fp32's largest, `algebra.SCALED_WALK`; every form's fold under its logits' reach,
    `algebra.walked_launches`) and the arrays its programs read beside the operands (`_Spans`, `_Hooked`), and
    the power of two its plain launch took into its scale (1 where none, `_rewalked`). A call it takes none of
    is refused (`refused`, which the op's eligibility reads too). A `subtracted` fold's logits are a
    difference of raw products scaled after it is taken (`algebra.Forward.subtracted`): no fold's reach, so no
    natural rewalk (a decode step's, whose walk the memory bounds, row 1955). A quantized call's keys' and
    values' `scales` (`attention_decode.attend`'s) padded to the call's key tiles, its values' headroom its
    query's dtype's, the dtype it converts them to (`_Codes`)."""
    if reason := refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=False, family=family):
        raise NotImplementedError(reason)
    # The query's power of two before its products (`prescale`). A folding call every row of which sees a
    # key ('full', 'causal') takes it into its launch's scale (`Forward.factor`: the products' factor 2^p
    # times the prescaled query's, so every logit bit for bit the prescaled query's where its products stay
    # in fp32's normal range), no pass of XLA's over the queries before it (0.046 ms of Qwen3-8B's 0.66 ms
    # causal forward, ET-GQA1-h100). Its raw products can pass fp32 where the prescaled query's do not: a
    # row of them all past it below zero reads as a -inf maximum, which such a call's rows take as past the
    # fold's reach (`rewalks`), so it walks again natural on the query taken by the power (`_rewalked`). A
    # subtracted fold's (a decode step's, its full call's rows packed too, `attention_decode.packed`) scales
    # its own raw products, its query taken by nothing (row 8981).
    unit = family.column_unit(query.dtype)
    if hooks.query.fn is not None and query.shape[3] % unit:
        # A query prologue over a width its swizzled rows pad (a norm over the zeros past it is another
        # norm): XLA's program before the launch takes it.
        query = prologued(query, hooks.query.fn, hooks.query.sides)
        hooks = dataclasses.replace(hooks, query=NO_HOOK)
    # The padded query stays unscaled until `_rewalked` decides per launch (plain or natural rewalk, which
    # may switch families) whether its consumers take the power in their stage (`powered_in_kernel`) or
    # XLA multiplies before the launch (row 5274).
    plan = _walk_plan(query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles,
                      family=family, subtracted=subtracted, scales=scales, scaled=scaled)
    spec, taken, geometry = plan.spec, plan.taken, plan.geometry
    call = padding_for(family)(query, key, value, spans, hooks, geometry.key_multiple, table,
                               by_position=True, query_block=geometry.query_multiple, widths=head_width)
    if call.query.shape[1] > call.queries or call.per_span > 1:
        spec = dataclasses.replace(spec, queries=call.queries)
    operands = tuple(_columns(array, unit) for array in (call.query, call.key, call.value))
    hooked = _hooked_of(hooks, call, unit)
    if scales is not None:
        # As long as the call's padded keys (a paged call's slots), which every walk's tiles lie within.
        keys = (call.key.shape[1] if call.table is None or call.page is None
                else call.table.shape[1] * call.page)
        keys = max(keys, whole(scales[0].shape[-1], tiles.block_k))
        hooked = hooked._replace(scales=tuple(
            jnp.pad(array.astype(jnp.float32), ((0, 0), (0, 0), (0, keys - array.shape[-1])))
            for array in scales))
    read = (_spans_of(spec, call, tiles.block_q, tiles.block_k, pair=tiles.consumers * tiles.block_q), hooked)
    return call, spec, operands, read, taken, hooks


def folded_form(form: str, keys: int, *, ids: bool, dtype, width: int, scale: float | None, natural: bool,
                score_mod, subtracted: bool, **fields) -> tuple[algebra.Forward, float]:
    """A forward's form (`algebra.Forward`, `fields` its others) at the scale its launch takes, and the power
    of two (`prescale`'s) it took into that scale, 1 where it takes none: a call every row of which sees a
    key ('full', 'causal') whose fold is no subtracted one (a decode step's scales its own raw products,
    `algebra.Forward.subtracted`) takes it, its prescale the rest. The one builder its launch (`_prepared`),
    its planning (`MosaicForward._unrewalked`) and a decode step's merge (`attention_decode._spec`) take, so
    their scales and prescales are one (the head reviews of 0a8c9658b and 3846f5bfd, F3)."""
    power, factor = prescale(dtype, width, scale)
    folding = algebra.folds(factor, power, natural=natural, score_mod=score_mod)
    taken = power if folding and form != "spans" and not subtracted and score_mod is None else 1.0
    return algebra.Forward(form, keys, ids=ids, scale=factor * taken, score_mod=score_mod, natural=natural,
                           prescale=power / taken, subtracted=subtracted, **fields), taken


def _rewalked(spec: algebra.Forward, form: algebra.Forward, query: jax.Array, taken: float, hooks: Hooks,
              family: mosaic.Family, parts: int = 1) -> tuple[jax.Array, algebra.Forward]:
    """A launch's query operand and form: updates the natural rewalk's scale and prescale where the plain
    launch folded `taken` into its scale, then applies `form.prescale` outside the launch iff `family` does
    not apply it in the query stage (`powered_in_kernel`), so a cross-family rewalk never scales twice."""
    if taken != 1.0 and form.natural != spec.natural:
        form = dataclasses.replace(form, scale=form.scale / taken, prescale=taken)
    if form.prescale == 1.0 or powered_in_kernel(
            family, query.dtype, has_query_mod=hooks.query.fn is not None, parts=parts):
        return query, form
    return by_power(query, form.prescale), form
class _Read(NamedTuple):
    """What a forward launch's programs read beside its operands (`_launch`), its kernel's refs flattened:
    the spans' block map, the hooks' arrays, a training walk's anchors, a paged call's table, a masked
    launch's walked query blocks, the rows' sources and a column block's index."""
    spans: _Spans | None
    hooked: _Hooked
    anchors: tuple | None
    table: jax.Array | None
    walks: jax.Array | None
    sources: jax.Array | None
    block: jax.Array | None
    into: tuple | None = None
    """A masked launch's outputs held in place (`_launch`'s `into`): the plain launch's, refs it writes its
    rows `kept` into, every other row left as it was."""
    kept: jax.Array | None = None
    """The rows a launch `into` the plain launch's outputs writes (`[B, H, S·Qp]` int32, nonzero at a row it
    keeps): the rows it walks, the plain launch's bits at every other row."""
    status: Any = None
    """A launch `into` existing outputs' rows' status ref (`[B, 1 or 3, H, S·Qp]` fp32) where its fold guard
    reads maxima or rewalk flags beside `into`."""
    active: jax.Array | None = None
    """A conditional launch's `[1]` int32 device predicate: where 0, every program exits before setting up
    its rings or writing any output, leaving `into` untouched with no host-sync branch (row 15740)."""


class _Refs(NamedTuple):
    """A forward program's refs as `_launched` lays them out (`_Layout.unpacked`): its operands, what it
    reads (`_Read`), its outputs, the query's, rows' and output's stages and the rest, the query loads'
    barriers and the consumers' turns' barrier (two where they take turns in pairs, `pairs_turns`)."""
    q: Ref
    k: Ref
    v: Ref
    read: _Read
    written: tuple
    q_smem: Ref
    row_smem: Ref | None
    out_smem: Ref | None
    stages: tuple
    q_loaded: Ref
    schedule: Ref
    relay: Ref | None = None
    converted: tuple[Ref, Ref] | None = None
    decided: after_walk.Decided | None = None


class _Layout(NamedTuple):
    """How `_launched` lays its kernel's refs out: its read refs' count and how they make its `_Read` again
    (`unflatten`, its arrays' tree's, `jax.tree.flatten`'s), its outputs' count, the stages' count
    (`_forward_allocations`'), and whether the output stores through the query's stage or one scoped after
    the walks."""
    reads: int
    unflatten: Callable[[Sequence[Ref]], _Read]
    outputs: int
    arrays: int
    reuse: bool
    relays: bool = False
    converts: bool = False
    after: bool = False
    """Whether the output's stage is scoped after the walks (`stages_after_walks`), none of the program's."""
    decides: bool = False
    """Whether its consumers decide a second walk (`after_walk.Decided`), its verdicts' scratch last."""

    def unpacked(self, family: mosaic.Family, q_ref, k_ref, v_ref, *refs) -> _Refs:
        """A program's refs, its kernel's then its scoped allocations': the weights' relay tile last where
        the launch `relays` them (`relays`), a quantized call's converted keys' and values' tiles before it
        where it `converts` them (`_forward_allocations`' `codes`)."""
        read, refs = refs[:self.reads], refs[self.reads:]
        written, refs = refs[:self.outputs], refs[self.outputs:]
        head_refs, (q_loaded, schedule, *verdicts) = refs[:self.arrays], refs[self.arrays:]
        if family.stages_vectors:
            q_smem, row_smem, *stages = head_refs
        else:
            q_smem, *stages = head_refs
            row_smem = None
        words, barrier = verdicts if verdicts else (None, None)
        consumers = 1 if words is None else words.shape[0]
        decided = after_walk.Decided(words, barrier, consumers, family.uniform) if self.decides else None
        relay = stages.pop() if self.relays else None
        converted = (stages[-2], stages[-1]) if self.converts else None
        stages = stages[:-2] if self.converts else stages
        if self.reuse or self.after:
            out_smem = q_smem if self.reuse else None
        else:
            out_smem, stages = stages[0], stages[1:]
        return _Refs(q_ref, k_ref, v_ref, self.unflatten(read), tuple(written), q_smem, row_smem,
                     out_smem, tuple(stages), q_loaded, schedule, relay, converted, decided)

    def read(self, refs: tuple) -> _Read:
        """What a kernel's entry `refs` (its three operands first) read."""
        return self.unflatten(refs[3:3 + self.reads])


class _Block(NamedTuple):
    """A consumer's query block in its launch's outputs: its first query and its rows' statistics' places
    `(row, head, queries)`, a slice's its own along the outputs' query axis (`_Program.splits`)."""
    first: jax.Array
    state: tuple

    @classmethod
    def of(cls, program: _Program, row, head, first, queries: int, *, fresh: bool = False) -> "_Block":
        at = pl.ds(program.split(fresh=fresh) * queries + first, program.tiles.block_q)
        return cls(first, (row, head, at))

    @classmethod
    def afresh(cls, program: _Program, row, head, consumer: int, queries: int) -> "_Block":
        """Consumer `consumer`'s block formed where a row output is stored, its query tile's grid coordinate
        read there (`Family.program_index`'s `fresh`): formed before the walk, its first query was held
        across it and spilled (row 5466)."""
        tiles = program.tiles
        pair = tiles.consumers * tiles.block_q
        first = program.query_tile(queries // pair, fresh=True) * pair + consumer * tiles.block_q
        return cls.of(program, row, head, first, queries, fresh=True)

    def status(self, ref) -> tuple | None:
        """Its rows' maxima in a launch's status `ref` (`walked_launches`), and where the launch flags its
        rows their rewalk and their block's beside them (`_Flags`); None where the launch gives none (a launch
        into the plain launch's outputs, `_Read.into`). Formed at the block a store forms (`afresh`): a
        row's store is a contiguous bulk copy addressed by its first element's 64-bit offset, which the
        compiler formed from the block's first query (the walk reads that too) before the walk and held
        across it, 16 bytes spilled of an H100's fp32 forward at width 64 on three consumers (et-zerorow's
        SASS: the offset's STL.64 before the walk, its LDL.64 at the store)."""
        if ref is None:
            return None
        row, head, queries = self.state
        return tuple(ref.at[row, place, head, queries] for place in range(ref.shape[1]))

    def inference(self, family: mosaic.Family, written: tuple, finishes: bool, *, heads: int) -> tuple:
        """Its status, output and (where the launch `finishes` them) finished rows' views in an inference
        launch's outputs (`_out_types`)."""
        status_ref, out_ref, *finished = written
        row, head, at = self.state
        out_rows = head_slice(family, row, head, at, out_ref.dtype, width=ref_width(out_ref, heads))
        rows = tuple(finished[0].at[row, place, head, at] for place in range(2)) if finishes else None
        return self.status(status_ref), out_ref.at[out_rows], rows

    def certified(self, written: tuple) -> tuple:
        """Its views of a certify form's state after each key tile (`_out_types`' last two): the rows'
        maxima's and denominators' `[tiles, block_q]` and the sums' `[tiles, block_q, Dv]`."""
        rows_ref, sums_ref = written[-2:]
        row, head, queries = self.state
        return (tuple(rows_ref.at[place, row, head, :, queries] for place in range(2)),
                sums_ref.at[row, head, :, queries])


def _walked_program(program: _Program, walks, row, head, queries: int, granule: int) -> jax.Array:
    """Whether a masked launch's program walks (`_launch`'s `walks`, `_Flags.blocks`): some slice's block of
    `granule` rows among its own is set, read at one row a block. Else the program does nothing, its rings'
    barriers not even set: the two empty launches of a decode step at 128 rows of 4096 keys took 8.2 and 8.0
    us of its 0.77 ms where each program set its rings up first (ET-DECODE8-h100)."""
    tiles = program.tiles
    pair = tiles.consumers * tiles.block_q
    pair_first = program.query_tile(queries // pair) * pair
    per = walks.shape[-1] // program.splits
    reads = [walks[row, head, split * per + pair_first + offset] != 0
             for split in range(program.splits) for offset in range(0, pair, granule)]
    return functools.reduce(jnp.logical_or, reads)


def _sliced_any(program: _Program, flags, rows: tuple) -> jax.Array:
    """A consumer's rows set in any of their slices' flags (`_Flags.rows`, `[B, H, S·Qp]`, at its batch row,
    head and queries from `first`), in the family's row layout: a row's slices rewalk together."""
    row, head, first = rows
    per = flags.shape[-1] // program.splits
    block_q = program.tiles.block_q
    found = [program.family.rows_of(flags.at[row, head, pl.ds(split * per + first, block_q)]) > 0
             for split in range(program.splits)]
    return functools.reduce(jnp.logical_or, found)


class _Residuals(NamedTuple):
    """A training forward consumer's residual views and the anchor keys' stage: its rows' maxima,
    denominators, anchor's own weight, other keys' weights' sum and their shift (`[bq]` fp32 views, through
    the consumer's row stage), its anchor keys (`[bq]` int32, through `keys_smem`) and its split sums
    (`[bq, Dv]` fp32, through the consumer's output stage, `_forward_allocations`)."""

    rows: tuple
    keys: object
    others: object
    keys_smem: object


CODES = frozenset(map(jnp.dtype, (jnp.int8, jnp.float8_e4m3fn, jnp.float8_e5m2)))
"""The quantized codes a call's keys and values may be stored as (`_codes_of`)."""


def _codes_of(key: jax.Array, scales: tuple | None):
    """A quantized call's keys' and values' storage dtype, the call's with `scales` (read through `_Codes`),
    else None; codes of another dtype refused."""
    if scales is None:
        return None
    if jnp.dtype(key.dtype) not in CODES:
        raise ValueError(f"a quantized call's codes are int8 or an FP8, not {key.dtype}")
    return key.dtype


class _Codes(NamedTuple):
    """A consumer's reads of a quantized call's keys and values (`_Hooked.scales`): each slot's codes
    converted into its own 16-bit tile (`Family.converted`), the values' rows scaled by their keys' scales as
    they are (`row_scale`), and the keys' scales a key tile's columns, which its logits take before their
    scale and hooks (`_scored`), so the fold's reach and the guards read the logits the dequantized keys
    give. The values' tile is one buffer a consumer, written each step: the step's rescale waits on its last
    P·V before the next conversion, so a walk that defers or overlaps P·V takes no codes
    (`MosaicForward._launch_legal`)."""
    keys: Callable
    values: Callable
    key_scales: Callable

    @classmethod
    def of(cls, family: mosaic.Family, tiles: tuple, scales: tuple, row, head, block_k: int,
           interpret: bool) -> "_Codes":
        key_tile, value_tile = tiles
        key_scale, value_scale = scales

        def at(ref, k_first):
            return ref.at[row, head, pl.ds(k_first, block_k)]

        def values(codes, k_first):
            scaled = family.rows_of(at(value_scale, k_first))
            return family.converted(codes, value_tile, interpret, row_scale=scaled)

        return cls(lambda codes: family.converted(codes, key_tile, interpret), values,
                   lambda k_first: family.columns_of(at(key_scale, k_first)))


def _scored(program: _Program, spec: algebra.Forward, q, index, slots, first, spans: _Spans | None,
            hooked: _Hooked, place: tuple, whole, turn, *, hooks: Hooks, drawn: bool, params_held: tuple,
            share: int = 0, held: tuple | None = None, product: Callable[[], jax.Array] | None = None,
            interpret: bool = False, codes: _Codes | None = None, training: bool = False,
            first_at: Callable | None = None, tile: Callable | None = None,
            masked: bool | None = None) -> tuple:
    """A key tile's first key, coordinates and logits under the score hook (batch row and head `place`, its
    queries from `first`, or from `first_at()` formed at its mask), and their products where the logits are a
    factor of them (`algebra.logits_of`), every walk's (`_consumer`'s, `_peak_consumer`'s), so a peak walk's
    logits are the training walk's to the bit; its places read by the walk's dropout where it draws it
    (`drawn`). A tile every query sees whole takes no mask: one walk, the choice a tile's (a walk of each,
    these rings' waits and arrivals in two loops, faulted on an H100 under jax 0.11.2's lowering). The
    tile's `Q Kᵀ` its own fresh product, or `product()`'s where the walk issues it. A training forward's
    walks' query places (`training`: its peak walk's and its anchored one's), where its hook reads them, are
    in the accumulator's layout (`Family.as_tile`): a hook's term of a slice of them (a row-indexed one's
    `q_pos[:, :1]`) found no layout on mma.sync, whose reductions' inference offers no accumulator layout (row
    5279). The hook's parameters the walk holds (`params_held`, `held_params`) are the tile's as they are; one
    that rides the keys' stream (`score_streams`) is the step's slot's, a tile's from the consumer's rows'
    `share` of it."""
    row, head = place
    family, tiles = program.family, program.tiles
    shape = (tiles.block_q, tiles.block_k)
    if product is not None:
        s = product()
    elif program.ahead:
        # The product it issues ahead, the logits (`declared`), read with the step before's weighted values
        # still running where its walk keeps them past the step (`_runs_past`: FlashAttention 3's PV under
        # the next logits and softmax), its values' slot given back a step late (`RingFamily._walked`).
        s = family.scored(next(product for product in program.products if product.ahead), q, index, slots,
                          shape, pending=0)
        if turn is not None:
            # Its turn once the next logits are issued, as a fresh product's (`product_with`): the partner's
            # softmax under this one's products, FlashAttention 3's both overlaps together.
            turn()
    elif program.parts > 1:
        # An fp32 call's logits its parts' products (`product.terms`), smallest first, into one fresh
        # accumulator in place (`Family.issued`: a term's own accumulator read before the next serializes
        # wgmma's, ptxas C7512), the partner's turn once they are in.
        keys = program.parted(slots["keys"], tiles.block_k)
        s = family.summed(shape, lambda acc: family.issued(acc, q.refs, keys.T.refs, interpret=interpret))
        if turn is not None:
            turn()
    else:
        keys = slots["keys"] if codes is None else codes.keys(slots["keys"])
        s = (family.product_with(q, keys.transpose((1, 0)), shape, turn)[1] if turn is not None
             else family.product(q, keys.transpose((1, 0)), shape))
    if program.value_columns is None:
        # A key slot whose columns are the values' tile is held until the values' product reads it, released
        # at the step's end (`mosaic.Slots`).
        slots.release("keys")
    # The step's key tile, its own index but where the walk is indexed (`_Program.tile_of`).
    k_first = (index if tile is None else tile(index)) * tiles.block_k
    if codes is not None:
        # The quantized keys' products their codes', each key's column scaled to its keys' (`_Codes`).
        s = s * algebra.across(codes.key_scales(k_first), s)
    # The tile's places formed a step, not held across the walk beside its sums (`_coords`).
    # Its mask chosen at run time (`whole`) unless the walk segmented unmasked vs masked tiles (`masked`).
    read_masked = True if masked is None else masked
    read = algebra.places_read(spec, masked=read_masked, hooked=score_places(hooks), dropped=drawn,
                               padded=read_masked and spec.keys % tiles.block_k != 0)
    # The block's first query formed where the mask reads it (`first_at`): carried across the logits'
    # product, which waits on the step's register-A products to retire (`retires_register_products`), an
    # H100's training forward at 128 x 64 on three consumers spilled its two query places, 16 bytes, and
    # its fp32 forward at width 64 8 (row 5416's retirement; armada 20261111140541-04a31d5a).
    if first_at is not None:
        first = first_at()
    coords = _coords(family, spans, row, first, k_first, shape, read=read,
                     draw=None if hooked.drop is None else hooked.drop.draw(row, head), held=held)
    # A local dropout draw reduces these places to one word per query before hashing its keys. Without
    # the tile layout, Hopper's solver exhausts its search through that reduction and the hash.
    if (drawn and coords.drop_at is None) or (training and score_places(hooks)[0]):
        coords = coords._replace(q_pos=family.as_tile(coords.q_pos))
    kinds = kinds_of(hooks.score.sides)
    streamed = riding(family, kinds, "keys")
    params = params_read(hooked.score, kinds, lambda index, ref, kind, origins: _param(
        family, ref, kind, row, head, first, s, k_first, held=params_held[index],
        slot=slots[score_stream(index)] if index in streamed else None, at=(share, 0), origins=origins))
    is_masked = jnp.logical_not(whole(index)) if masked is None else masked
    if masked is None and spec.form in ("full", "causal") and not spec.ids:
        # Masked rarely along a walk: a full call's tile of padded queries, a causal call's diagonal. The
        # run-time choice counted at its common side, whole (`after_walk.rare`), where both its sides were
        # counted every step and a d64 forward's 64 x 128 tile priced behind the 64 x 64 that ran 12% slower
        # (row 14350, M-FS-121b).
        is_masked = after_walk.rare(is_masked)
    logits, products = algebra.logits_of(spec, s, coords, params, masked=is_masked)
    return k_first, coords, logits, products


def _initial(family: mosaic.Family, spec: algebra.Forward, hooked: _Hooked, rows: tuple) -> algebra.Partial:
    """The call's initial state at a consumer's `rows` (batch row, head, queries) in the family's layouts
    (`algebra.resumed`)."""
    assert hooked.initial is not None
    m0, total0, acc0 = hooked.initial
    return algebra.resumed(spec, family.rows_of(m0.at[rows]), family.rows_of(total0.at[rows]),
                           family.tile_of(acc0.at[rows]))


def _empty(family: mosaic.Family, shape: tuple[int, int], *, scaled: bool) -> algebra.Partial:
    """`algebra.started`'s empty state of a walk's `[bq, Dv]` sums (`shape`) in the family's layouts, with
    its rows' scale where the walk is `scaled` (`algebra.SCALED_WALK`)."""
    rows = shape[0]
    scale = algebra.Scale(family.zeros((rows,)), family.zeros((rows,))) if scaled else None
    return algebra.Partial(family.zeros(shape), family.full((rows,), algebra.LEAST), family.zeros((rows,)),
                           scale)


def _value_tile(program: _Program, shape: tuple, dtype, turn, slots, converted=None) -> algebra.Operand:
    """A step's value tile of `shape` and `dtype` from its `slots` (`_consumer`'s): its type beside its slot's
    acquisition, which the step defers to the form reading it, the slot taken once the partner's products
    are issued (its turn on the tensor cores is over when this one's come): a quantized call's the tile its
    codes were `converted` into (`_Codes`), an fp32 call's an fp32 tile, its parts (`_Program.parted`)."""
    def slot():
        turn(wait=False)
        if program.value_columns is not None:
            # The key slot's columns its value tile (`MosaicForward.in_key`).
            value = slots["keys"].at[:, pl.ds(program.value_columns, shape[1])]
        else:
            value = slots["values"] if converted is None else converted
        turn(arrive=False)
        return program.parted(value, shape[0])

    return algebra.Operand(shape, jnp.float32 if program.parts > 1 else dtype, slot)


def _status_stored(family: mosaic.Family, spec: algebra.Forward, state: algebra.Partial,
                   status_views: tuple | None, row_smem, first) -> None:
    """A consumer's rows' status into `status_views` (`_launch`'s): each row's maximum in the walk's units, a
    row that saw no key -inf (`algebra.reached`'s convention), every other its maximum, `LEAST` included,
    which the fold's guard reads; or, where the launch flags its rows (three views, `_Flags`), beside it each
    one's rewalk and its block's, which the masked rewalk reads as they are (`algebra.rewalks`); nothing where
    the launch gives no status (None, `_Block.status`). `first` is its first row's query."""
    if status_views is None:
        return
    maximum = jnp.where(algebra.no_keys(state.total), -jnp.inf, state.m)
    status = (maximum,)
    if len(status_views) == 3:
        # Its rows' queries where it walks padding (`algebra.padded_queries`), formed in the rows' layout
        # (`Family.as_row`): a tile's places reduced along its columns left mma.sync's tile layout for the
        # solver to infer backwards from the row it reduced to, which it does not (a full decode step's
        # packed rows, padded to 16, failed to lower; row 8981).
        queries = (family.as_row(first + family.iota(maximum.shape, 0))
                   if spec.queries is not None else None)
        rewalked = algebra.rewalks(spec, maximum, queries)[0]
        # Its block's flag a vote of its warpgroup's predicates (`bar.red.or.pred`), no reduction scratch.
        live, block = jnp.where(rewalked, 1.0, 0.0), jnp.where(jnp.any(rewalked), 1.0, 0.0)
        status = (maximum, live, jnp.broadcast_to(block, live.shape))
    family.stored(tuple(map(family.as_row, status)), status_views, smem=row_smem)

def _query_of(program: _Program, spec: algebra.Forward, q_view, q_smem, q_loaded, hooks: Hooks,
              hooked: _Hooked, place: tuple, first, *, interpret: bool = False):
    """A consumer's query block loaded from `q_view` into its stage, taken under the query prologue or by
    the launch's power of two where `powered_in_kernel` (`_prologued`, `across.scale_smem`, `spec`'s
    `prescale`), and held (`Family.held`); or an fp32 call's parts (`MosaicForward.parts`, `q_view` their
    `rings.Pieces`, whose prologue its caller took) one above the other, a copy and a barrier each, read
    where they lie (`_Program.parted`)."""
    family, block_q = program.family, program.tiles.block_q
    if program.parts == 1:
        family.loaded(((q_view, q_smem, q_loaded),))
        if hooks.query.fn is not None:
            _prologued(family, hooks.query.fn, hooks, hooked.query, place, first, q_smem, spec.prescale)
        elif spec.prescale != 1.0 and powered_in_kernel(
                family, q_smem.dtype, has_query_mod=hooks.query.fn is not None, parts=program.parts):
            swizzle = query_swizzle(family)
            if swizzle is not None:
                across.scale_smem(q_smem, spec.prescale, swizzle=swizzle, interpret=interpret)
                family.published()
            else:
                family.staged(by_power(family.tile_of(q_smem), spec.prescale), q_smem)
        return family.held(q_smem)
    family.loaded(tuple((view, q_smem.at[pl.ds(part * block_q, block_q)], barrier)
                        for part, (view, barrier) in enumerate(zip(q_view, q_loaded, strict=True))))
    return program.parted(q_smem, block_q)


def _prologued(family: mosaic.Family, mod: Callable, hooks: Hooks, refs: tuple, place: tuple, first, q_smem,
               power: float) -> None:
    """The query block in its stage under the query prologue (`Hooks.query`), once a tile where the
    consumer loads it: read in its family's tile layout (`Family.tile_of`), taken at its rows' indices
    `[rows, 1]` with its parameters, each loaded where the hook first reads it (`programs.on_first_read`): a
    head's scalar and a width's and a query's as the tile's entries, as the hook reads the reference's
    `[1, D]` and `[rows, 1]` (`attention.prologued`), rounded to its dtype as the reference rounds it, taken
    by the launch's power of two (`attention.by_power`, exact), written back and made visible to the
    products that read it (`Family.published`). Mosaic GPU lowers a norm's reduction over the width and a
    rotation's halves so (sm90 and sm100, a 64 x 256 bf16 tile, et-prologue-lowers)."""
    row, head = place[:2]
    rows = q_smem.shape[0]
    tile = family.tile_of(q_smem)

    def param(ref, kind: Kind):
        # Its shape and its load, a width's and a query's broadcast in the tile's layout (`algebra.across`).
        if kind is Kind.HEAD:
            return jax.ShapeDtypeStruct((), ref.dtype), lambda: ref[head]
        if kind is Kind.WIDTH:
            return jax.ShapeDtypeStruct(tile.shape, ref.dtype), lambda: algebra.across(
                family.columns_of(ref.at[head if ref.shape[0] > 1 else 0]), tile)
        if kind is Kind.OUTPUT:
            return jax.ShapeDtypeStruct((rows, ref.shape[-1]), ref.dtype), lambda: family.tile_of(
                ref.at[row if ref.shape[0] > 1 else 0, pl.ds(first, rows), head if ref.shape[2] > 1 else 0])
        shared_row, shared_head = shared_place(ref.shape, row, head)
        return jax.ShapeDtypeStruct(tile.shape, ref.dtype), lambda: algebra.expand(
            family.rows_of(ref.at[shared_row, shared_head, pl.ds(first, rows)]), tile)

    params = [param(ref, kind_of(value)) for ref, value in zip(refs, hooks.query.sides, strict=True)]
    # Its program staged once (`staged_prologue`), its rows' positions built only where it reads them (an
    # unread iota left Mosaic GPU no layout to infer, row 15127).
    program, read = staged_prologue(mod, jax.ShapeDtypeStruct(tile.shape, tile.dtype),
                                    [shape for shape, _ in params])
    reads_positions = read[1]
    positions = ((first + jnp.arange(rows, dtype=jnp.int32))[:, None] if reads_positions
                 else jnp.zeros((rows, 1), jnp.int32))
    taken = on_first_read(program.jaxpr, program.consts, (tile, positions), [load for _, load in params])[0]
    taken = taken.astype(q_smem.dtype)
    q_smem[...] = taken if power == 1.0 else taken * jnp.asarray(power, q_smem.dtype)
    family.published()


def _stream_dtype(view: tuple):
    """A stream's elements' dtype from its view (`rings.viewed`'s): its ref's, or its pieces' first's."""
    ref = view[0]
    return (ref[0] if isinstance(ref, rings.Pieces) else ref).dtype


def _dot(family: mosaic.Family, interpret: bool, lhs: jax.Array, rhs) -> jax.Array:
    """A step's fresh product of a register operand `lhs` with a tile `rhs` (`algebra.Keys.dot`): the
    family's, or with an fp32 call's parts their terms' (`_parted_products`)."""
    if isinstance(rhs, operands.Parts):
        return _parted_products(family, None, None, lhs, rhs, interpret, shape=(lhs.shape[0], rhs.shape[1]))
    return family.registers_product(lhs, rhs)

def _consumer(program: _Program, spec: algebra.Forward, consumer, q_view, stored: Callable,
              q_smem, q_loaded, out_stage: Callable, row_smem, streams, views: dict, turn, streamed: tuple,
              first, spans: _Spans | None, hooked: _Hooked, place: tuple, *, hooks: Hooks, training: bool,
              anchors: tuple | None = None, interpret: bool, certified: tuple | None = None, kept=None,
              relay=None, codes: _Codes | None = None, value_width: int,
              first_at: Callable | None = None, decided: after_walk.Decided | None = None,
              past_walks: Callable | None = None, segmented: bool = False, walking=None,
              reach: tuple | None = None, pingpong: "mosaic.Turns | None" = None, column_offset=None):
    """A consumer's query block (batch row, head and key head `place`): its walk of the key tiles it reads
    through the family's streams (`algebra.plain_step` a step) from the hooks' initial state, the score hook
    on each tile, passing the `streamed` range its partner alone reads; its output under the output hook,
    `value_width` wide, stored through its stage (`out_stage(store)`), and its rows' maxima through
    `row_smem` to its status (`algebra.walked_launches`' fold guard), each into views `stored()` forms
    (`_written_views`). Its running sums are the family's accumulator, at its rows' scale where they could
    pass fp32's largest (`algebra.SCALED_WALK`). `training`: the training step's walk at the `anchors` a peak
    walk found (`algebra.anchored_step`), the accumulator the split sums, stored with the rows, no output
    (`_trained_forward`). `certified`: the plain walk stores its state after each key tile
    (`certified_walk`). `kept`: it writes its rows `kept` alone (`_kept_rows`). `relay`: its weights reach the
    values' product through its own tile (`relays`). `codes`: each step converts its slots' codes (`_Codes`).
    `decided`: its verdict reads its walk's bound too (`_bound_unit`). `walking`: a persistent tile's walk
    (`persistent.PersistentWalk`, `attention_mosaic_launch._persisted`) of the key tiles `reach`, its pair's,
    which it walks whole, its own masked past its reach. `pingpong`: a deferring walk's turns on the tensor
    cores with its partner (`mosaic.Turns`), each step's and each passed one's."""
    row, head, _ = place
    family, tiles = program.family, program.tiles
    if relay is not None:
        # Its weights reach the values' product through its own tile (`relays`).
        family = family.relaying(relay)
    lo, hi, whole, whole_run = program.reach_segmented(first, spans, row)
    if reach is not None:
        lo, hi = reach
    tile = program.tile_of(first, spans, row)
    q = _query_of(program, spec, q_view, q_smem, q_loaded, hooks, hooked, place, first, interpret=interpret)
    # The weighted values' running sums live in the family's accumulator (`Family.walk`), from the initial
    # state's where there is one; the walk carries the maxima and denominators, the state's `acc` an empty
    # place the algebra passes through (`algebra.Keys.accumulate`), a constant no loop may carry.
    state_rows = (row, head, pl.ds(first, tiles.block_q))
    # The queries' intervals and ids, and the score hook's parameters of the query tile, read once, before
    # the walk (`_query_bounds`, `held_params`).
    held = None if spans is None else program.bounds(first, spans, row)
    kinds = kinds_of(hooks.score.sides)
    params_held = held_params(family, hooked.score, kinds, row, head, first, tiles.block_q)

    value_dtype, values, dot = _value_reads(program, family, q_smem.dtype, views, turn, codes=codes,
                                            value_width=value_width, interpret=interpret)

    def walk(spec: algebra.Forward, turns) -> tuple:
        start, merged = _started(program, spec, hooked, state_rows, value_width, training=training)
        unit = _bound_unit(spec, hooks.drop, decided)

        def scored(index, slots, product=None, *, masked: bool | None = None):
            return _scored(program, spec, q, index, slots, first, spans, hooked, (row, head), whole, turn,
                           hooks=hooks, drawn=hooked.drop is not None, held=held, params_held=params_held,
                           share=consumer * tiles.block_q, product=product, tile=tile,
                           interpret=interpret, codes=codes, training=training,
                           first_at=(first_at if family.in_flight and family.retires_register_products
                                     else None), masked=masked)

        deferring = program.deferred and certified is None and unit is None and not spec.headroom
        paired = pingpong if deferring else None

        def step(index, slots, carry, accumulators, *, masked: bool | None = None):
            if deferring:  # FlashAttention 3's PV under the next softmax (`deferred.step`)
                return deferred.step(program, spec, functools.partial(scored, masked=masked), q, index,
                                     slots, carry, accumulators, dot=dot, interpret=interpret,
                                     pingpong=paired)
            k_first, coords, logits, products = scored(index, slots, masked=masked)
            converted = None if codes is None else codes.values(slots["values"], k_first)
            tile = values(slots, converted)
            # The sums are the accumulator's, which the step takes the tile into (`Keys.accumulate`); the
            # rows' maxima, denominators and a scaled walk's scale the carry (`algebra.exported`).
            state = algebra.imported((accumulators[0], *(carry if unit is None else carry[:-1])))
            largest = (_largest(program, hooked, (row, place[2]), k_first, slots, converted,
                                value_width=value_width) if spec.headroom or unit is not None else None)
            accumulate = family.accumulating(mosaic.declared_into(program.products, "sums"), slots,
                                             _accumulated(family, interpret,
                                                          product_scale=spec.units / spec.reach))
            keys = algebra.Keys(coords, logits, tile, dot, accumulate, products, largest)
            state = algebra.plain_step(spec, state, keys)
            if certified is not None:
                _certified_step(family, certified, index, state, row_smem)
            rows = algebra.exported(state)[1:]
            return (rows if unit is None or largest is None
                    else (*rows, _bounded(carry[-1], logits, largest(), unit))), (state.acc,)

        def inference(walk):
            return _inference(walk, step, start, unit, family, (tiles.block_q, tiles.block_k), value_width,
                              value_dtype if deferring else None)

        def walked(streams, lo, hi, counted):
            if not training:
                run = whole_run if (segmented and not program.ahead and certified is None) else None
                return inference(_consumer_walk(program, family, streams, walking, (lo, hi), counted, run,
                                                interpret=interpret))
            assert anchors is not None
            known = algebra.Argmax(family.rows_of(anchors[0].at[state_rows]),
                                   family.rows_of(anchors[1].at[state_rows]))
            return _trained(spec, family, start, known, scored, values, (lo, hi), streams, counted,
                            largest=functools.partial(_largest, program, hooked, (row, place[2]),
                                                      value_width=value_width),
                            interpret=interpret, placed=program.products)

        # The slots its partner reads around its own, the two turns a step would have taken
        # (`Family.walk_own`), a paired step's one, `turns` past the rings' first.
        state, trained = _paired_walk(paired, lambda: (
            walked(streams, lo, hi, 0) if walking is not None else
            family.walk_own(streams, views, (lo, hi), streamed, consumer, walked,
                            between=lambda: (turn(), turn(), paired and paired.passed()), counted=turns)))
        # A bounding walk's second result its bound (`inference`), a training walk's its anchor's terms.
        bound, trained = (None, trained) if unit is None else (trained, None)
        if merged:
            # The initial state merged in at the walk's end, before a decided walk's verdict reads the sums.
            state, bound = _merged_initial(spec, _initial(family, spec, hooked, state_rows), state, bound)
        return state, trained, bound

    store = functools.partial(_store_consumer, program, hooked, (row, head, first), hooks=hooks,
                              training=training, out_stage=out_stage, rows=(stored, row_smem),
                              kept=kept, interpret=interpret, column_offset=column_offset)
    _walks_stored(walk, store, spec, consumer, turn, decided=decided, past=past_walks, streamed=streamed,
                  family=family, first=first)


def _inference(walk, step, start: algebra.Partial, unit, family: mosaic.Family, tile: tuple[int, int],
               value_width: int, deferred_dtype) -> tuple:
    """A consumer's inference walk (`_walk_of`'s): its sums the accumulator's, a bounding walk's bound
    (`_bound_unit`) beside its rows, its second result; a deferring walk's step before's weights (of
    `deferred_dtype`) beside them, zero at its start, its last step's products its drain's."""
    rows = (*algebra.exported(start)[1:], *(() if unit is None else (jnp.zeros_like(start.total),)),
            *(() if deferred_dtype is None else (family.full(tile, 0.0, deferred_dtype),)))
    rows, (acc,) = walk(step, rows, ((tile[0], value_width),), initial=(start.acc,),
                        drain=None if deferred_dtype is None else functools.partial(deferred.drained, family))
    rows = rows if deferred_dtype is None else rows[:-1]
    held = rows if unit is None else rows[:-1]
    return algebra.imported((acc, *held)), None if unit is None else rows[-1]


def _store_consumer(program: _Program, hooked: _Hooked, place: tuple, spec: algebra.Forward,
                    state: algebra.Partial, trained, *, hooks: Hooks, training: bool, out_stage: Callable,
                    rows: tuple, kept, interpret: bool, column_offset=None) -> None:
    """Store a consumer's finished walk state and optional split sums (`_consumer`'s store callback)."""
    family, (stored, row_smem) = program.family, rows
    keep = None if kept is None else _kept_of(program, kept, rows=place)
    if training:
        def split_sums(stage):
            others = stored().residuals.others
            family.stored((_kept_rows(family, keep, state.acc, others),), (others,), smem=stage)

        out_stage(split_sums)
    _status_stored(family, spec, state, stored().status, row_smem, place[2])
    _stored_walk(program, spec, state, trained, hooked, place, hooks=hooks, training=training,
                 out_stage=out_stage, rows=(stored, row_smem), keep=keep, interpret=interpret,
                 column_offset=column_offset)


def _bound_unit(spec: algebra.Forward, drop, decided: after_walk.Decided | None) -> float | None:
    """The amplification factor a deciding launch's unscaled walk passes to `algebra.bound_sum` (the units a
    dropping call's sums hold, `drop`'s reach, else 1.0); None where it decides nothing or walks scaled (row
    8813 F5)."""
    if decided is None or spec.headroom:
        return None
    return 1.0 if drop is None else drop.reach


def _bounded(reached: jax.Array, logits: jax.Array, magnitudes: jax.Array, amplified: float) -> jax.Array:
    """A walk's bound `reached` `[bq]` after a step: supplies visible key magnitudes in the mainloop's layout
    to `algebra.bound_sum` (row 8813 F5)."""
    seen = jnp.where(logits > -jnp.inf, algebra.across(magnitudes, logits), 0.0)
    return reached + algebra.bound_sum(seen, amplified=amplified)


def _merged_initial(spec: algebra.Forward, initial: algebra.Partial, state: algebra.Partial, bound
                    ) -> tuple[algebra.Partial, jax.Array | None]:
    """A walk's `state` with the call's `initial` state merged in past it (`algebra.merge`), and its `bound`
    (`_bounded`'s, where it bounds) updated through `algebra.bound_initial` (row 8813 F5)."""
    state = algebra.merge(spec, initial, state)
    if bound is None:
        return state, None
    return state, algebra.bound_initial(bound, initial.acc)


def _walks_stored(walk: Callable, store: Callable, spec: algebra.Forward, consumer, turn: Callable, *,
                  decided: after_walk.Decided | None, past: Callable | None, streamed: tuple,
                  family: mosaic.Family, first) -> None:
    """A consumer's walk (`walk(spec, turns)`: in `spec`'s form, its steps `turns` past the rings' first) and
    its stores (`store(spec, *walked)`). Every consumer but the first takes a turn ahead of each walk, which
    the first's closing turn at the walk's end matches: each makes as many arrivals as the others at any count
    of consumers (three took one fewer than the first and second, and its partners' last turn waited forever:
    the interpreted hang of row 4840), before any barrier the consumers pass after their walks (a partner's
    last turn waited on it behind the verdicts' barrier otherwise: the ring protocol's rare interleavings
    deadlocked). Each store is past every consumer's walks where its stages lie over the rings' slots (`past`,
    `after_walk.over_rings_scoped`'s `walked`). Where its launch decides (`decided`, `after_walk.Decided`), a
    row whose sums passed fp32's largest (inf, which every later add keeps, or a value's own NaN) has every
    consumer walk its keys again scaled, a walk of `streamed`'s steps on, its stores that walk's; else the
    walk's."""
    def walked(spec: algebra.Forward, turns) -> tuple:
        pl.when(consumer > 0)(turn)
        found = walk(spec, turns)
        pl.when(consumer == 0)(turn)
        return found

    def stored(spec: algebra.Forward, state: algebra.Partial, trained) -> None:
        if past is not None:
            past()
        store(spec, state, trained)

    state, trained, bound = walked(spec, 0)
    if decided is None:
        stored(spec, state, trained)
        return
    # A row's verdict its sums times zero summed along it, no number exactly where one of them is none, or
    # its bound (`walk`'s) where the host's would scale it (`algebra.bounded_past`: sums of 2^127 that
    # cancelled left a weight of e^-100 flushed, the base review of b872d1849, F4); the rows' then the
    # warpgroup's vote (`bar.red.or.pred`, a vector's alone: a tile's own refused layouts).
    rows = jnp.isnan(jnp.sum(state.acc * 0.0, axis=-1))
    if bound is not None:
        rows = rows | algebra.bound_exceeds(bound)
    if spec.queries is not None:
        rows = rows & (family.as_row(first + family.iota(rows.shape, 0)) < spec.queries)
    taken = decided.stated(consumer, jnp.any(rows))
    pl.when(jnp.logical_not(taken))(lambda: stored(spec, state, trained))

    @pl.when(taken)
    def _():
        scaled = dataclasses.replace(spec, headroom=True)
        stored(scaled, *walked(scaled, streamed[1] - streamed[0])[:2])


class _Written(NamedTuple):
    """A consumer's views of its launch's outputs (`_written_views`), None for each it does not write."""
    status: tuple | None
    out: object
    finished: tuple | None
    residuals: _Residuals | None
    certify: tuple | None


def _written_views(family: mosaic.Family, block: _Block, written: tuple, stages: tuple, *, heads: int,
                   training: bool, finishes: bool, columns_at, certified: bool) -> _Written:
    """A consumer's views of its launch's outputs `written` (`_launched`'s) at `block`, its `stages` its
    scratch: a training launch's status and residuals; an inference launch's status, output (its block of
    the columns, `columns_at`) and finished rows and a certified launch's certificate."""
    if training:
        status_ref, rows_ref, keys_ref, others_ref = written
        row, head, queries = block.state
        residuals = _Residuals(tuple(rows_ref.at[row, place, head, queries] for place in range(5)),
                               keys_ref.at[block.state], others_ref.at[block.state],
                               stages[0] if stages else None)
        return _Written(block.status(status_ref), None, None, residuals, None)
    status, out_view, finished = block.inference(family, written, finishes, heads=heads)
    certify = (*block.certified(written), stages[-1]) if certified else None
    if columns_at is not None:
        out_view = out_view.at[:, columns_at]
    return _Written(status, out_view, finished, None, certify)


def _kept_of(program: _Program, kept, *, rows: tuple) -> jax.Array:
    """A consumer's rows a launch into the plain launch's outputs writes (`_Read.kept` at its batch row, head
    and queries from `first`, set in any of the row's slices, `_sliced_any`), in the family's row layout."""
    return _sliced_any(program, kept, rows)


def _kept_rows(family: mosaic.Family, keep: jax.Array | None, value: jax.Array, view) -> jax.Array:
    """`value` (a tile, or a vector of rows) at the rows `keep`, `view`'s own elsewhere (a launch into the
    plain launch's outputs, `_Read.into`: every row it does not walk keeps the plain launch's bits), in
    `view`'s dtype; `value` itself without `keep`."""
    if keep is None:
        return value
    tile = value.ndim == 2
    plain = family.tile_of(view) if tile else family.rows_of(view)
    return jnp.where(keep[:, None] if tile else keep, value.astype(plain.dtype), plain)


def _certified_step(family: mosaic.Family, certified: tuple, index, state: algebra.Partial, row_smem
                    ) -> None:
    """The certify form's state after key tile `index` stored to its views (`_Block.certified`): the rows'
    maxima and denominators through `row_smem`, the sums read from the accumulator once its products are
    done (`Issuer.read`) through the certify stage."""
    (maxima, totals), sums, stage = certified
    family.stored((family.as_row(state.m), family.as_row(state.total)),
                  (maxima.at[index], totals.at[index]), smem=row_smem)
    family.stored((family.read(state.acc),), (sums.at[index],), smem=stage)


def certified_walk(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                   scale: float, natural: bool, tiles: Tiles, interpret: bool, subtracted: bool = False,
                   registered: ForwardRegisters | None = None, tmem_columns: int | None = None):
    """The forward's certify form (off in production; row 2084's native step witness): its plain launch at
    `tiles` alone, no fold's rewalk, whose walk stores its online-softmax state after each key tile j
    (`algebra.Partial`: the rows' running maxima and denominators in the walk's units, the sums before the
    finish's divide). Returns the launch's output `[B, Q, H, Dv]` (the production launch's to the bit), the
    maxima and denominators `[2, B, H, tiles, Q]` and the sums `[B, H, tiles, Q, Dv]` fp32, written in place
    into refs (`_launch`'s `into`) that hold the empty state where a query block walks no key tile (a causal
    call's past its diagonal, `_Program.reach`): the maximum -inf, the denominator and sums zero, so no entry
    is left unwritten. The logits are in the walk's log2 units (`algebra.exponent`: the scale folded, or the
    raw products scaled after the subtraction where `subtracted`), their exponentials `ex2.approx` where the
    launch approximates (`approximate`). A call of one block of the value columns (`Tiles.columns` None), one
    slice, no output hook. Its launch states its registers by `registered` (`_launch`'s)."""
    walked_initial(hooks.initial)
    if tiles.columns is not None or hooks.output.fn is not None:
        raise ValueError("the certify form walks one block of the value columns, no output hook")
    tiles = tiles.main_walk()
    family = bundle_of(tiles, query.dtype)
    call, spec, (raw, k, v), (spans_of, hooked), taken, hooks = _prepared(
        query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles, family=family,
        subtracted=subtracted)
    at, at_spans = _form_tiles(spec, call, spec, tiles, spans_of)
    q, form = _rewalked(spec, spec, raw, taken, hooks, bundle_of(at, raw.dtype))
    batch, padded, heads, _ = q.shape
    value_width, steps = v.shape[-1], k.shape[1] // at.block_k
    rows = (batch, heads, steps, padded)
    out_shape = ((batch, padded, heads * value_width) if head_flat(family, query.dtype, value_width)
                 else (batch, heads, padded, value_width) if head_first(family, query.dtype, value_width)
                 else (batch, padded, heads, value_width))
    held = (jax.new_ref(launches.filled(out_shape, query.dtype, q, k, v)),
            jax.new_ref(jnp.stack([launches.filled(rows, jnp.float32, q, k, v, fill=-jnp.inf),
                                   launches.filled(rows, jnp.float32, q, k, v)])),
            jax.new_ref(launches.filled((batch, heads, steps, padded, value_width), jnp.float32, q, k, v)))
    mosaic_launch._launch(q, k, v, at_spans, hooked, spec=form, hooks=hooks, tiles=at, family=family,
                          training=False, interpret=interpret, certified=True, into=held,
                          registered=registered, tmem_columns=tmem_columns)
    out, rows, sums = (jax.freeze(ref) for ref in held)
    out = head_unlayout(family, out, heads)
    queries, width = call.queries, value.shape[3]
    return out[:, :queries, :, :width], rows[..., :queries], sums[:, :, :, :queries, :width]


def _stored_walk(program: _Program, spec: algebra.Forward, state: algebra.Partial, trained: tuple | None,
                 hooked: _Hooked, place: tuple, *, hooks: Hooks, training: bool, out_stage: Callable,
                 rows: tuple, keep: jax.Array | None = None, interpret: bool = False,
                 column_offset=None) -> None:
    """A consumer's walk's result stored (`_consumer`): its output under the output hook through
    `out_stage`, its finished rows through their stage (`rows`), each view formed where it is written
    (`stored()`, `_written_views`'); a training walk's (`trained`, its anchor's terms) its residual rows and
    anchor keys instead, no output. `place` its batch row, head and first query; with `keep`, each written
    at those rows alone, every other row of its view as it was (`_kept_rows`). An unmasked call's row of no
    mass reads NaN (`algebra.nan_massless`)."""
    family = program.family
    row, head, first = place
    stored, row_smem = rows
    if program.splits == 1:
        # A whole walk's rows of no mass NaN where the call reads them so (`algebra.nan_massless`); a split
        # walk's slices are finished by their merge.
        state = algebra.nan_massless(spec, state)
    if not training or trained is None:
        # The output's view formed where it is stored, its block's indices read afresh (`_Block.afresh`), as
        # its rows' are: formed before the walk, its query block's base was held across it (a B200's scaled
        # fp32 walk at 64 x 64, two consumers, spilled 12 bytes).
        out_view = stored().out

        def out_params(like, column=None):
            # The output hook's parameters at the output tile `like`, its block of columns from `column`.
            at = (column if column_offset is None
                  else column_offset if column is None else column_offset + column)
            return tuple(_param(family, ref, kind_of(param), row, head, first, like, column=at)
                         for ref, param in zip(hooked.output, hooks.output.sides, strict=True))

        if isinstance(state.acc, mosaic.Kept):
            # Sums its issuer keeps past the walk (`Issuer.accumulated`'s `mosaic.Kept`: a plain walk's, its
            # hooks refused and its rows all its own, `MosaicForward._placed_refusal`): the walk's ratio, as
            # `algebra.quotient` takes it (a subnormal kept interpreted, row 6302), its store taking each
            # block of columns in place (`Family.stored`), zero in a row that saw no key, whose sums its walk
            # never wrote.
            maximum, denominator = algebra.finished_rows(spec, state, initial=False)
            total, factor = state.total, algebra.inverse(state.total)
            factor = family.stored_row(factor, row_smem)
            if interpret:
                total = family.stored_row(total, row_smem)
            def ratio(block: jax.Array) -> jax.Array:
                taken = algebra.quotient(lambda held: held * factor[:, None], block, total, held=spec.largest)
                return jnp.where(factor[:, None] != 0, taken, 0.0)

            kept = state.acc.scaled(ratio)
            out_stage(lambda stage: family.stored((kept,), (out_view,), smem=stage))
        elif program.block_plan is not None and (chunk := program.block_plan.epilogue_chunk(
                family, state.acc.shape[-1], out_view.dtype, rows=state.acc.shape[0], masked=keep is not None,
                kept=False)):
            # The launch's one plan (`_launched`), its hook's program traced there alone.
            sliced = program.block_plan.sliced()
            # so `state.acc` and `output` fit without spilling (rows 5272, 10864); the output hook, its
            # program at the whole tile replayed on each chunk with its parameters' block of the chunk's
            # columns (`BlockPlan.sliced`: a d256 gated forward held whole in one launch, where its
            # whole-width finish split it into two launches of 128 columns, each walking every key: 1.51x
            # unhooked and XLA's gate, M-NA-47).
            width = state.acc.shape[-1]
            maximum, denominator = algebra.finished_rows(spec, state, initial=hooked.initial is not None)
            def write_chunks(smem):
                for col in range(0, width, chunk):
                    sl = pl.ds(col, chunk)
                    piece = state._replace(acc=state.acc[:, col:col + chunk])
                    out_chunk = algebra.finish(spec, piece, initial=hooked.initial is not None,
                                               output_mod=None if hooks.output.fn is None else sliced,
                                               output_params=out_params(piece.acc, col),
                                               held=program.parts > 1)[0]
                    if smem is None:
                        out_view[:, sl] = out_chunk.astype(out_view.dtype)
                    elif smem.shape[-1] == chunk:
                        family.stored((out_chunk,), (out_view.at[:, sl],), smem=smem)
                    else:
                        family.stage_output(out_chunk, smem.at[:, sl])

            out_stage(lambda stage: write_chunks(None) if stage is None
                      else write_chunks(stage) if stage.shape[-1] == chunk
                      else family.stored((stores.StagedWriter(write_chunks),), (out_view,), smem=stage))
        else:
            # The hook as the launch traced it once (`BlockPlan.whole`), or replayed on a column block.
            hook = hooks.output.fn
            if hook is not None and program.block_plan is not None:
                hook = (program.block_plan.sliced()
                        if program.block_plan.pointwise and tuple(state.acc.shape) != program.block_plan.tile
                        else program.block_plan.whole(hook))
            initial, held = hooked.initial is not None, program.parts > 1

            def finishing(state=state):
                return algebra.finish(spec, state, initial=initial, output_mod=hook,
                                      output_params=out_params(state.acc), held=held)

            if settled.settles_rarely(spec, state, initial=initial, hooked=hook is not None):
                # Its output a product an element, finish's checks taken where a row may need them.
                maximum, denominator = algebra.finished_rows(spec, state, initial=initial)
                output = settled.rarely_settled(spec, state, lambda: finishing()[0], held=held)
            else:
                output, maximum, denominator = finishing()
            out_stage(lambda stage: family.stored((_kept_rows(family, keep, output, out_view),), (out_view,),
                                                  smem=stage))
        finished = stored().finished
        if finished is not None:
            # Its rows as the backward reads them beside the output (`Output`): the maximum and denominator
            # `finish` leaves.
            family.stored(tuple(_kept_rows(family, keep, family.as_row(part), view)
                                for part, view in zip((maximum, denominator), finished, strict=True)),
                          finished, smem=row_smem)
        return
    maximum, denominator = algebra.finished_rows(spec, state, initial=hooked.initial is not None)
    own, others_total, key = trained
    # The split sums' rows' shift, their scale's exponent, none where the walk holds no scale
    # (`algebra.split_residuals`).
    shift = family.zeros((program.tiles.block_q,)) if state.scale is None else state.scale.exponent
    parts = (maximum, denominator, own, others_total, shift)
    residual_rows = stored().residuals.rows
    family.stored(tuple(_kept_rows(family, keep, family.as_row(part), view)
                        for part, view in zip(parts, residual_rows, strict=True)), residual_rows,
                  smem=row_smem)
    residuals = stored().residuals
    family.stored((_kept_rows(family, keep, family.as_row(key), residuals.keys),), (residuals.keys,),
                  smem=residuals.keys_smem)


def _walk_of(family: mosaic.Family, streams, lo, hi, counted, *, interpret: bool,
             products: Sequence[mosaic.Product] = (), segment: Callable | None = None,
             ahead: tuple[int, int] | None = None) -> Callable:
    """A consumer's walk of its key tiles `lo` to `hi` over its program's `streams` from the program's
    `counted`-th step (`Family.walk`, which places its declared `products`), as `walk(step, start, shapes,
    initial=)` takes it. Where `segment` is given (`_Program.segmented`), delegates masked/unmasked segment
    construction to it (row 10790). A walk issuing its logits `ahead` (their tile's shape) runs within its
    issuer's accumulators of them (`Issuer.ahead_scoped`). A walk `drain`ing its values' products defers
    each step's to the next (`Family.walk`'s `deferred`, `deferred.step`)."""
    def walk(step, start, shapes, initial=None, drain=None):
        segments = ((step, lo, hi),) if segment is None else segment(step, lo, hi)

        def walked():
            return family.walk(streams, segments, start, shapes, interpret, first=counted, initial=initial,
                               products=products, deferred=("values",) if drain else (), drain=drain)

        return walked() if ahead is None else family.ahead_scoped(ahead, walked)

    return walk

def _paired_walk(paired: "mosaic.Turns | None", walk: Callable[[], tuple]) -> tuple:
    """`walk()` between a deferring walk's first and last turns where it takes them in pairs (`mosaic.Turns`'s
    `start` and `end`), so every phase of both barriers is whole at its end; `walk()` alone otherwise."""
    if paired is None:
        return walk()
    paired.start()
    walked = walk()
    paired.end()
    return walked


def _value_reads(program: _Program, family: mosaic.Family, query_dtype, views: dict, turn, *,
                 codes: "_Codes | None", value_width: int, interpret: bool) -> tuple:
    """A consumer's values' dtype, its reader of their tiles as the products read them (`_value_tile`: a
    quantized call's in the query's dtype, `_Codes`, an fp32 call's its parts, `_Program.parted`) and its
    product (`_dot`)."""
    value_dtype = query_dtype if codes is not None else _stream_dtype(views["values" if "values" in views
                                                                           else "keys"])
    return (value_dtype, functools.partial(_value_tile, program, (program.tiles.block_k, value_width),
                                           value_dtype, turn), functools.partial(_dot, family, interpret))


def _consumer_walk(program: _Program, family: mosaic.Family, streams, walking, reach: tuple, counted, run, *,
                   interpret: bool) -> Callable:
    """A consumer's inference walk of key tiles `reach`, its whole run unmasked (`run`, `_Program.segmented`):
    over its program's `streams` (`_walk_of`) or a persistent tile's walk (`walking`, `_persisted_walk`)."""
    ahead = (program.tiles.block_q, program.tiles.block_k) if program.ahead else None

    def segment(step, lo, hi):
        return program.segmented(step, run, lo, hi)

    lo, hi = reach
    if walking is not None:
        return _persisted_walk(family, walking, lo, hi, products=program.products, ahead=ahead,
                               segment=segment)
    return _walk_of(family, streams, lo, hi, counted, interpret=interpret, products=program.products,
                    ahead=ahead, segment=segment)


def _persisted_walk(family: mosaic.Family, walking, lo, hi, *, products: Sequence[mosaic.Product],
                    ahead: tuple[int, int] | None, segment: Callable) -> Callable:
    """`_walk_of`'s walk of key tiles `lo` to `hi` on a persistent tile (`walking`, a
    `persistent.PersistentWalk`): its segments counted from the tile's first step, each step given its key
    tile (`lo` past its index)."""
    def walk(step, start, shapes, initial=None, drain=None):
        segments = tuple((functools.partial(_from, part, lo), first - lo, last - lo)
                         for part, first, last in segment(step, lo, hi))

        def walked():
            return walking(segments, start, shapes, initial=initial, products=products,
                           deferred=("values",) if drain else (), drain=drain)

        return walked() if ahead is None else family.ahead_scoped(ahead, walked)

    return walk


def _from(step: Callable, lo, index, *args, **kwargs):
    """`step` at key tile `lo + index` (`_persisted_walk`'s)."""
    return step(lo + index, *args, **kwargs)


def _started(program: _Program, spec: algebra.Forward, hooked: _Hooked, rows: tuple, value_width: int, *,
             training: bool) -> tuple[algebra.Partial, bool]:
    """A consumer's walk's start at its `rows` (batch row, head, queries): its state and whether the initial
    state merges past the walk instead (`algebra.merge`). A plain inference walk starts empty and merges it:
    read before the walk, the state's rows held live across it beside its products and the walk spilled 296
    bytes at D128's 64 x 128 (the held-term census), where an empty start's are constants."""
    family, block_q = program.family, program.tiles.block_q
    merged = hooked.initial is not None and not training
    start = (_initial(family, spec, hooked, rows) if hooked.initial is not None and not merged
             else _empty(family, (block_q, value_width), scaled=spec.headroom))
    return start, merged


def _parted_products(family: mosaic.Family, acc, scale, weights: jax.Array, values: operands.Parts,
                     interpret: bool, *, shape: tuple[int, int] | None = None):
    """`acc` with an fp32 call's P·V issued into it in place, its factor `scale` first where given, or a
    fresh accumulator of `shape` where `acc` is None: the fp32 `weights`' bf16 parts (`product.bf16_parts`'),
    the largest first, each product with the values' parts (`values`) the pair's orders under their count
    (`product.terms`'), all into the one accumulator (`issued_pairs`). Each part formed as it is taken, from
    the remainder past the last (`product.bf16_parts`; a weight is at most 1, no part of it saturating), so a
    consumer holds that remainder and one part beside the sums."""
    count = len(values.refs)
    taken = set(product.terms(count, count))

    def pairs():
        # Each weight part's pairs as it is formed, the largest part first, as `terms` takes them.
        for i, part in enumerate(product.bf16_parts(weights, count, saturating=0)):
            yield from ((part, values.refs[j]) for j in range(count) if (i, j) in taken)

    if acc is None:
        return issued_pairs(family, None, pairs(), interpret, shape=shape)
    if scale is not None:
        acc = family.rescaled_products(acc, scale, (), None, interpret)
    return issued_pairs(family, acc, pairs(), interpret)


def _accumulated(family: mosaic.Family, interpret: bool, *, product_scale: float = 1.0) -> Callable:
    """`algebra.Keys.accumulate` on the family's accumulator: the tile's products issued into it in place,
    after its factor where the step gives one (`Family.rescaled_products`). A scaled tile's small weights'
    parts (`algebra.small_parts`), traced row-scaled parts (`product.Scaled`, row 9507), or products whose
    sums hold different units (`product_scale != 1`, `algebra.in_units`) take a fresh accumulator each,
    restored or scaled and added in after the step's rescale (`issued_into`)."""
    def accumulate(acc, scale, parts, value):
        if product_scale != 1.0 and not isinstance(value, operands.Parts):
            if scale is not None:
                acc = family.rescaled_products(acc, scale, (), None, interpret)
            first = parts[0].value if isinstance(parts[0], product.Scaled) else parts[0]
            fresh = issued_into(family, None, parts, value, interpret,
                                shape=(first.shape[0], value.shape[-1]))
            return family.added_into(acc, fresh * jnp.float32(product_scale), interpret)
        count = sum(1 for part in parts if _small(part))
        if count:
            acc = accumulate(acc, scale, parts[:-count], value)
            if not isinstance(value, operands.Parts):
                return issued_into(family, acc, parts[-count:], value, interpret)
            for part in parts[-count:]:
                fresh = _parted_products(family, None, None, part.value, value, interpret,
                                         shape=(part.value.shape[0], value.shape[-1]))
                acc = family.added_into(acc, algebra.restored(fresh, part.exponent), interpret)
            return acc
        if isinstance(value, operands.Parts):
            (weights,) = parts
            return _parted_products(family, acc, scale, weights, value, interpret)
        if any(isinstance(part, product.Scaled) for part in parts):
            if scale is not None:
                acc = family.rescaled_products(acc, scale, (), None, interpret)
            return issued_into(family, acc, parts, value, interpret)
        if scale is None:
            return issued_into(family, acc, parts, value, interpret)
        return family.rescaled_products(acc, scale, parts, value, interpret)

    return accumulate


def _small(part) -> bool:
    """Whether a product's part is a scaled walk's small weights' (`algebra.small_parts`): a scaled part whose
    power of two is a static number, where an fp16 part's is traced (`product.Scaled`)."""
    return isinstance(part, product.Scaled) and not isinstance(part.exponent, jax.Array)


def _largest(program: _Program, hooked: _Hooked, place: tuple, k_first, slots, converted=None, *,
             value_width: int) -> Callable[[], jax.Array]:
    """A step's keys' largest value magnitudes (`algebra.Keys.largest`), a key tile's columns' layout: from
    the call's (`_Hooked.magnitudes`, at the batch row and key head `place` and the tile's first key
    `k_first`) where it holds them (a scaled op's launch, whose value tiles' transposed load the
    accumulator's layout need not take: a column block 32 wide is 32 of wgmma's 64 rows), else from its
    value slot (`Family.keys_read`, whose transposed load a cache walk's 16-row tiles take at any value
    width): a quantized call's from the tile its codes were converted into (`_Codes`), an fp32 call's from
    its first part (`_Program.parted`), within its rounding of each value, which the scaled walk's binade
    below fp32's largest takes (`algebra.HEADROOM`)."""
    family = program.family
    if hooked.magnitudes is not None:
        row, kv_head = place
        held = hooked.magnitudes
        return lambda: family.columns_of(held.at[row, kv_head, pl.ds(k_first, program.tiles.block_k)])
    if program.value_columns is not None:
        # The key slot's columns its value tile (`MosaicForward.in_key`).
        tile = slots["keys"].at[:, pl.ds(program.value_columns, value_width)]
    else:
        tile = slots["values"] if converted is None else converted
    if program.parts > 1:
        tile = tile.at[pl.ds(0, program.tiles.block_k)]

    def largest() -> jax.Array:
        # The family's read of its keys' values, reduced by the one rule a nonfinite value weighs nothing by.
        values, axis = family.keys_read(tile)
        return algebra.magnitudes(values, axis=axis)

    return largest


def _magnitudes(value: jax.Array, hooked: _Hooked, parts: int) -> jax.Array:
    """A launch's keys' value magnitudes (`_Hooked.magnitudes`): each key's largest over `value`'s
    columns `[B, K, Hk, Dv]` (an fp32 call's whole, `product.joined`), `[B, Hk, K]` fp32."""
    return jnp.swapaxes(algebra.magnitudes(product.joined(value, parts)), 1, 2)


def _trained(spec: algebra.Forward, family: mosaic.Family, start: algebra.Partial, known: algebra.Argmax,
             scored, values, reach, streams, first, *, largest, interpret: bool,
             placed: Sequence[mosaic.Product] = ()) -> tuple[algebra.Partial, tuple]:
    """A training forward consumer's walk of its key tiles `reach` (`[lo, hi)`, the streams' steps from
    `first`) from `start` at the anchors and keys' largest logits `known` (`algebra.anchored`): each tile
    `algebra.anchored_step`, its split sums the family's accumulator, which takes each tile's product in place
    and no factor but a scaled tile's change of scale. `scored(index, slots)` gives a tile's place,
    coordinates, logits and products, `values(slots)` its value slot as an operand (`algebra.Operand`), and on
    the scaled walk `largest(k_first, slots)` its keys' value magnitudes (`_largest`), its declared products
    `placed` its family's to place (`_Program.products`). Returns the state with the split sums as its sums,
    and what the walk leaves beside them: the anchor's own weight, the other keys' weights' sum and the anchor
    keys, every sum at its rows' scale where the walk is scaled (`algebra.SCALED_WALK`)."""
    state, arg, own, others_total = algebra.anchored(spec, start, known)
    held = () if state.scale is None else tuple(state.scale)

    def dot(lhs, rhs):
        return family.registers_product(lhs, rhs)

    def step(index, slots, carry, accumulators):
        total, own, others_total, *scale = carry
        k_first, coords, logits, products = scored(index, slots)
        accumulate = family.accumulating(mosaic.declared_into(placed, "sums"), slots,
                                         _accumulated(family, interpret,
                                                      product_scale=spec.units / spec.reach))
        keys = algebra.Keys(coords, logits, values(slots), dot, accumulate, products,
                            largest(k_first, slots) if spec.headroom else None)
        # The sums are the accumulator's, which the step takes the tile into (`Keys.accumulate`).
        walked = algebra.Partial(accumulators[0], state.m, total, algebra.Scale(*scale) if scale else None)
        walked, _, own, others_total = algebra.anchored_step(spec, (walked, arg, own, others_total), keys)
        kept = () if walked.scale is None else tuple(walked.scale)
        return (walked.total, own, others_total, *kept), (walked.acc,)

    (total, own, others_total, *scale), (acc,) = family.walk(
        streams, ((step, *reach),), (state.total, own, others_total, *held), (state.acc.shape,), interpret,
        first=first, initial=(state.acc,), products=placed)
    return (algebra.Partial(acc, state.m, total, algebra.Scale(*scale) if scale else None),
            (own, others_total, arg.key))


def _peak_consumer(program: _Program, spec: algebra.Forward, consumer, q_view, stored: Callable, q_smem,
                   q_loaded, row_smem, keys_smem, streams, views: dict, turn, streamed: tuple, first,
                   spans: _Spans | None, hooked: _Hooked, place: tuple, *, hooks: Hooks,
                   interpret: bool) -> None:
    """A peak walk's query block (batch row, head and key head `place`): each row's keys' largest logit, in
    the walk's units, and the first key that holds it (`algebra.argmax`, the training walk's anchor,
    `algebra.anchored`), over the key tiles it reads through the family's key stream, the logits under the
    score hook as the training walk forms them (`_scored`), stored through the row stages to the views
    `stored()` forms where each is stored.
    Its turns on the tensor cores and the slots its partner alone reads are the training walk's own
    (`_consumer`)."""
    family, tiles = program.family, program.tiles
    lo, hi, whole = program.reach(first, spans, place[0])
    tile = program.tile_of(first, spans, place[0])
    q = _query_of(program, spec, q_view, q_smem, q_loaded, hooks, hooked, place, first, interpret=interpret)
    # Every consumer but the first a turn ahead, as `_consumer`'s.
    pl.when(consumer > 0)(turn)
    held = None if spans is None else program.bounds(first, spans, place[0])
    row, head = place[:2]
    kinds = kinds_of(hooks.score.sides)
    params_held = held_params(family, hooked.score, kinds, row, head, first, tiles.block_q)

    def step(index, slots, arg, accumulators):
        # The peak walk's logits draw no dropout.
        _, coords, logits, _ = _scored(program, spec, q, index, slots, first, spans, hooked, place[:2], whole,
                                       turn, hooks=hooks, drawn=False, held=held, params_held=params_held,
                                       share=consumer * tiles.block_q, interpret=interpret, training=True,
                                       tile=tile)
        # The partner's turn, as a training step's value product would take it.
        turn(wait=False)
        turn(arrive=False)
        return algebra.argmax(arg, logits, coords.k_pos), accumulators

    start = algebra.Argmax(family.full((tiles.block_q,), -jnp.inf),
                           family.full((tiles.block_q,), 0, jnp.int32))
    walked, _ = family.walk_own(
        streams, views, (lo, hi), streamed, consumer,
        lambda streams, lo, hi, counted: family.walk(streams, ((step, lo, hi),), start, (), interpret,
                                                     first=counted, products=program.products),
        between=lambda: (turn(), turn()))
    pl.when(consumer == 0)(turn)
    arg = walked
    family.stored((family.as_row(arg.peak),), (stored()[0],), smem=row_smem)
    family.stored((family.as_row(arg.key),), (stored()[1],), smem=keys_smem)
