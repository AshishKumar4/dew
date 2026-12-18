"""Mosaic GPU forward mainloop (`attention_mosaic.MosaicForward`): schedules `mosaic.Family`
operand streams, products, and layouts around `attention_algebra` for 16-bit and parted fp32 forward,
training, peak, and certified walks."""

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from dew.nn.float_bits import TWO_FACTOR_REACH
from dew.nn.kernels import launches, targets, tuning
from dew.nn.kernels.templates import (
    across,
    after_walk,
    attention_algebra as algebra,
    attention_mosaic_launch as mosaic_launch,
    attention_program,
    bodies,
    mosaic,
    operands,
    outputs,
    product,
    refusals,
    rings,
    stores,
    swizzling,
)
from dew.nn.kernels.templates.attention import (
    Hooks,
    Kept,
    KeySpans,
    Kind,
    Split,
    accurate_form,
    anchor_multipliers,
    by_power,
    head_width,
    kept,
    kept_dtype,
    kept_value,
    kind_of,
    kinds_of,
    output_hooked_rows,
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
    peaks_tiles,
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
    walk_held,
)
from dew.nn.kernels.templates.attention_mosaic_registers import ForwardRegisters
from dew.nn.kernels.templates.attention_mosaic_trig import has_trig, prologue_rows
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.hooks import NO_HOOK, Side
from dew.nn.kernels.templates.rings import Ref
from dew.nn.kernels.templates.walks import Kept as KeptSums
from dew.nn.precision import power2
from dew.nn.programs import on_first_read

NATURAL_NAME = "_natural"


def _output_shape(batch, rows_out, heads, columns, *, heads_first: bool, heads_flat: bool) -> tuple:
    if heads_flat:
        return (batch, rows_out, heads * columns)
    if heads_first:
        return (batch, heads, rows_out, columns)
    return (batch, rows_out, heads, columns)


def _out_types(query, value, value_width: int | None, out_dtype, *, parts: int, splits: int, peaks: bool,
               training: bool, finishes: bool, certified: int = 0, flags: bool = False,
               in_place: bool = False, heads_first: bool = False, heads_flat: bool = False,
               queries_padded: int | None = None, query_heads_first: bool = False,
               value_rows: int | None = None) -> tuple:
    """Symbolic `outputs.Output` specs for `_launch` (empty when `in_place`)."""
    if in_place:
        return ()
    batch = outputs.axis(query, 0) // parts if parts > 1 else outputs.axis(query, 0)
    queries_axis, heads_axis = (2, 1) if query_heads_first else (1, 2)
    queries = (queries_padded if queries_padded is not None and queries_padded != query.shape[queries_axis]
               else outputs.axis(query, queries_axis))
    heads = outputs.axis(query, heads_axis)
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
    out_shape = _output_shape(batch, rows_out if value_rows is None else value_rows * splits,
                              heads, columns, heads_first=heads_first, heads_flat=heads_flat)
    out_type = (status_type, outputs.output(out_dtype, *out_shape))
    if finishes:
        out_type += (outputs.output(jnp.float32, batch, 2, heads, rows_out),)
    if certified:
        # The certify form's state after each of its `certified` key tiles (`certified_walk`).
        out_type += (outputs.output(jnp.float32, 2, batch, heads, certified, rows_out),
                     outputs.output(jnp.float32, batch, heads, certified, rows_out, columns))
    return out_type


def _stores_through_query(family: mosaic.Family, width: int, value_width: int, dtype, out_dtype) -> bool:
    return (value_width == width and out_dtype in (None, jnp.dtype(dtype))
            and query_swizzle(family) is None
            and output_stage_swizzle(family, value_width, out_dtype or dtype) is None)


def forward_products(family: mosaic.Family, tiles: Tiles, value_width: int, dtype, *, peaks: bool = False,
                     parts: int = 1, ahead: bool = False, scaled: bool = False, training: bool = False,
                     query_width: int | None = None, tmem_columns: int | None = None) -> tuple:
    """Product accumulator layout for `Family.scoped` (logits, P·V, kept sums, optional Q-in-TMEM)."""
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
    """Whether a forward program issues each key tile's logits a step before its softmax reads them,
    overlapping the next tile's product with this tile's softmax (FlashAttention 4's S in flight /
    FlashAttention 3's intra-warpgroup overlap): requires `Issuer.issues_ahead`, plain 16-bit operands, at
    least `mosaic.ahead_stages` ring slots, and tensor-memory capacity (`GpuTarget.tmem_columns`) where
    products are scoped."""
    floor = mosaic.ahead_stages(mosaic_launch.declared(ahead=True))
    if not family.issues_ahead or parts > 1 or coded or stages < floor:
        return False
    if not scopes_products(family):
        # Register families defer PV one step (`_Program.deferred`) on plain inference and anchored training
        # walks when enabled; a peak walk issues no PV to defer.
        return tiles.ahead is True and not (peaks or scaled)
    columns = family.product_columns(forward_products(family, tiles, value_width, dtype, peaks=peaks,
                                                      ahead=True, scaled=scaled, training=training,
                                                      tmem_columns=tmem_columns))
    return columns <= (tmem_columns or 0)


def pairs_turns(family: mosaic.Family, tiles: Tiles) -> bool:
    return tiles.turns is True and tiles.consumers == 2 and family.takes_pingpong


def turn_barriers(family: mosaic.Family, tiles: Tiles, *, deferred: bool, interpret: bool):
    if not pairs_turns(family, tiles):
        return family.schedule(tiles.consumers)
    return family.turn_barriers(tiles.consumers, named=deferred and not interpret)


def _short_query_swizzle(family: mosaic.Family, rows: int, width: int, dtype) -> int:
    swizzle = query_swizzle(family)
    return swizzling.copied_swizzle((rows, width), dtype) if swizzle is None else swizzle


def forward_stream_blocks(family: mosaic.Family, tiles: Tiles, width: int, value_width: int, dtype, *,
                          parts: int = 1, codes=None, in_key: bool = False, peaks: bool = False,
                          params: tuple = ()):
    stored = dtype if codes is None else codes
    blocks = {"keys": ((parts * tiles.block_k, width), stored)}
    if not peaks and not in_key:
        blocks["values"] = ((parts * tiles.block_k, value_width), stored)
    keyed = tuple(blocks)
    hooked = score_streams(family, params, "keys", tiles.consumers * tiles.block_q, tiles.block_k)
    blocks.update(hooked)
    return blocks, keyed, hooked


def released_barriers(family: mosaic.Family, consumers: int, *, prologue: bool) -> int:
    """The barriers a placed walk's consumers release its issuer at, each once it forms its query's prologue
    in place (`attention_mosaic_launch._query_ready`), past its loads' (`_forward_allocations`): one a
    consumer, none where its consumers read the query themselves."""
    return consumers if prologue and family.places_on_role else 0


def _forward_allocations(family: mosaic.Family, tiles: Tiles, width: int, value_width: int, dtype,
                         residuals: bool, stages: int, *, peaks: bool = False, out_dtype=None,
                         page: int | None = None, certified: bool = False, codes=None, parts: int = 1,
                         interpret: bool = False, params: tuple = (), in_key: bool = False,
                         decides: bool = False, deferred: bool = False, short_query: bool = False,
                         released: int = 0) -> tuple[list, dict, list]:
    """`(scoped, streams, after_walks)` allocations for a forward launch (`released`, `released_barriers`)."""
    consumers, block_q, block_k = tiles.consumers, tiles.block_q, tiles.block_k
    q_swizzle = (_short_query_swizzle(family, parts * block_q, width, dtype) if short_query
                 else query_swizzle(family))
    scoped = [family.staged_memory((consumers, parts * block_q, width), dtype, q_swizzle),
              *family.vector_stage((consumers, block_q), jnp.float32)]
    # The output's stage (a training walk's split sums', fp32), which no walk reads: after the walks on a
    # family that scopes them apart, in their slots (`stages_after_walks`).
    stage = None
    if residuals:
        # Stage split sums a chunk of their columns at a time where the family's stores take chunks
        # (`Family.stores_chunks`, `stores.staged_columns`, CUTLASS's sub-tiled epilogue), or in 128-column
        # halves on wide register-stored heads so two-consumer cp.async training fits SMEM beside Q.
        chunk = (stores.staged_columns(value_width, (jnp.float32,)) if family.stores_chunks
                 else min(value_width, 128) if family.stores_through_registers and value_width % 128 == 0
                 else value_width)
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
    # Each consumer's query loads' barriers, past them those its consumers release its issuer at.
    scoped += [family.load_barriers(consumers * parts + released),
               turn_barriers(family, tiles, deferred=deferred, interpret=interpret)]
    if decides:
        # A decided walk's verdicts, a word a consumer, and their barrier (`after_walk.Decided`).
        scoped += list(family.decided_scratch(consumers).values())
    blocks, keyed, hooked = forward_stream_blocks(family, tiles, width, value_width, dtype, parts=parts,
                                                  codes=codes, in_key=in_key, peaks=peaks, params=params)
    # The logits' product reads the keys transposed.
    swizzles = {**transposed_swizzles(tiles, "keys"), **dict.fromkeys(hooked, swizzling.UNSWIZZLED)}
    if page is None or page >= tiles.block_k:
        streams = family.streams(blocks, stages, consumers, swizzles=swizzles,
                                 copies=dict.fromkeys(keyed, parts))
    elif not interpret or family.gathers_interpreted:
        streams = family.streams(blocks, stages, consumers, swizzles=swizzles, gathered=keyed)
    else:
        # Match load-barrier arrival counts to `rings.Ring.parts`'s actual row-piece copies at the slot's
        # swizzle so interpreted fallback barriers do not deadlock waiting on extra arrivals.
        copies = {name: blocks[name][0][0] * rings.piece_copies(*blocks[name], swizzles.get(name), 1)
                  for name in keyed}
        streams = family.streams(blocks, stages, consumers, swizzles=swizzles, copies=copies)
    return scoped, streams, after


def paged_reads(table: jax.Array, page: int, block_k: int) -> tuple[jax.Array, int]:
    """Expand `table` to 1-key row indices when `page < block_k` so gathered rings read sub-tile pages."""
    if page >= block_k:
        return table, page
    rows = table[:, :, None] * page + jnp.arange(page, dtype=table.dtype)
    return rows.reshape(table.shape[0], -1), 1


def relays(family: mosaic.Family, tiles: Tiles, *, peaks: bool = False) -> bool:
    return not peaks and bool(family.relay_shape(tiles.block_q, tiles.block_k))


def _output_spec(hooks: Hooks) -> tuple[Callable, tuple[Kind, ...], tuple[str, ...]] | None:
    if hooks.output.fn is None:
        return None
    return (hooks.output.fn, kinds_of(hooks.output.sides),
            tuple(kept_dtype(side.value.dtype) for side in hooks.output.sides))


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
        return all(uniform_columns(self.value_width, at.columns) and not forward_block_plan(
            (at.block_q, self.value_width), at.columns, out_dtype, output).split for at in walks)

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


def _walk_plan(query: jax.Array | jax.ShapeDtypeStruct, key: jax.Array | jax.ShapeDtypeStruct,
               value: jax.Array | jax.ShapeDtypeStruct, spans: KeySpans, hooks: Hooks, *,
               scale: float, natural: bool, tiles: Tiles, family: mosaic.Family, subtracted: bool = False,
               scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = True,
               rescued: bool = True, accurate: bool | None = None) -> _WalkPlan:
    """Fold spec, prescale power, active geometry, and padded extents for a forward walk (`_prepared`)."""
    weights = query.dtype if scales is not None else value.dtype
    spec, taken = folded_form(
        spans.form, spans.keys, ids=spans.query_ids is not None, dtype=query.dtype,
        width=query.shape[3], scale=scale, natural=natural, score_mod=hooks.score.fn,
        subtracted=subtracted, excluded=spans.excluded, rescued=rescued, accurate=accurate,
        # A quantized model's codes and values, each at most 127, sum far within fp32.
        headroom=scaled and hooks.rounds is None and algebra.headroom(weights),
        initial=hooks.initial is not None, rounds=hooks.rounds,
        dropped=1.0 if hooks.drop is None else hooks.drop.bound,
        # Its sums hold the reach: no state beside a walk of no headroom (`refused`).
        units=sums_units(hooks.drop, headroom=algebra.headroom(weights),
                         initial=hooks.initial is not None),
        largest=algebra.largest_of(weights, hooks))
    # Every launch's tiles a call walks pads it to: a role-placed family's relaunch beside its walk wherever
    # it runs (its rewalk, a training walk's peaks, `peaks_tiles`).
    geometry = tiles if spec.reaches or family.places_on_role else tiles.main_walk()
    padded_q = _padded(query.shape[1], key.shape[1], geometry)[0]
    return _WalkPlan(spec, taken, geometry, padded_q, _width(value.shape[3], family, query.dtype))


def scales_into(scaled_op, scaled_config: Tiles, query, key, value, spans: KeySpans, hooks: Hooks, scales,
                raw: tuple[jax.Array | jax.ShapeDtypeStruct, ...], *, rows: bool,
                target: targets.GpuTarget) -> bool:
    """Whether `scaled_op` at `scaled_config` can overwrite `raw` in place under a device `active` predicate
    with no host-sync branch: identical padded output layout, uniform column blocks, in-kernel hook, and
    `rewalks`."""
    scaled_family = bundle_of(scaled_config, query.dtype, target=target)
    if not scaled_family.rewalks or scaled_op.reads_key_slot(scaled_family):
        return False
    plan = _walk_plan(query, key, value, spans, hooks, scale=scaled_op.scale, natural=scaled_op.natural,
                      tiles=scaled_config, family=scaled_family, subtracted=scaled_op.subtracted,
                      scales=scales, scaled=True, accurate=scaled_op.accurate)
    if not plan.admits_in_place(scaled_config, hooks, scaled_op.out_dtype):
        return False
    if plan.spec.reaches and not scaled_op.rewalks_in_place(scaled_family, scaled_config, query, value,
                                                            target):
        return False
    batch = query.shape[0] // scaled_op.parts
    expected = plan.raw_types(scaled_family, batch, query.shape[2], scaled_op.out_dtype or query.dtype,
                              rows=rows)
    return tuple((a.shape, jnp.dtype(a.dtype)) for a in raw) == expected


def scaled_forward(scaled_op, scaled_ba, arguments: tuple, *, residuals: Kept, interpret: bool,
                   may: jax.Array, dispatched: Callable, family: mosaic.Family, hooks: Hooks,
                   in_place_eligible: bool):
    """Run `MosaicForward._fwd`'s scaled guard: overwrite the common walk's padded outputs in place under a
    device `active` predicate when eligible and an in-place-legal config holds, else `jax.lax.cond`."""
    query = arguments[0]
    if in_place_eligible and family.rewalks:
        raw, finished = dispatched(raw=True)
        in_place_ba = scaled_op.bind(*arguments, residuals=residuals, interpret=interpret,
                                     into_raw=raw, active=may.astype(jnp.int32)[None])
        with tuning.pinned_where_taken(scaled_op, scaled_ba) as taken:
            def out_of_place():
                return jax.lax.cond(may, lambda: taken.run_bound(scaled_ba), lambda: finished(raw))

            if (taken.config is None and taken.pinned(in_place_ba, exact=True) is None
                    and taken.pinned(scaled_ba, exact=True) is not None):
                return out_of_place()
            pinned = (taken.completed(in_place_ba, taken.config) if taken.config is not None
                      else taken.pinned(in_place_ba))
            if pinned is not None and not taken.pinnable(in_place_ba, pinned):
                return out_of_place()
            try:
                return taken.run_bound(in_place_ba)
            except refusals.Exhausted:
                return out_of_place()

    def rare():
        # When `scaled_op` drops the query prologue (non-in-place calls such as `Kept.SPLIT`), apply it
        # eagerly inside the rare branch so the common walk stays fused and `scaled_op` keeps its plain
        # register budget.
        call_args = ((prologued(query, hooks.query.fn, hooks.query.sides), *arguments[1:])
                     if scaled_op.query_mod is None and hooks.query.fn is not None else arguments)
        with tuning.pinned_where_taken(scaled_op, scaled_ba) as taken:
            return taken(*call_args, residuals=residuals, interpret=interpret)

    return jax.lax.cond(may, rare, dispatched)


class _Flags(NamedTuple):
    """Per-row and per-block rewalk flags (`[B, H, S*Qp]` fp32) for in-place masked rewalks."""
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


def forward_walk(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
                 scale: float, natural: bool, tiles: Tiles, interpret: bool, residuals: Kept,
                 out_dtype=None, masked: bool = False, splits: int = 1, table: jax.Array | None = None,
                 sources: jax.Array | None = None, subtracted: bool = False,
                 flagged: bool = False, scales: tuple[jax.Array, jax.Array] | None = None,
                 parts: int = 1, scaled: bool = True, counts: bool = True,
                 registered: ForwardRegisters | None = None, in_key: bool = False, decides: bool = False,
                 tmem_columns: int | None = None, products: tuple | None = None, rescued: bool = True,
                 accurate: bool | None = None):
    """Bind the call once. Each form uses its own tiles, scale and span map."""
    training = residuals is Kept.SPLIT
    rows = residuals is Kept.OUTPUT
    if training and scales is not None:
        raise NotImplementedError("a quantized cache's keys are read by inference alone")
    if not training and masked and hooks.output.fn is not None:
        raise ValueError("a masked walk rewalks in place, which an output hook formed past its launch does "
                         "not take")
    family = bundle_of(tiles, query.dtype)
    call, spec, (raw, k, v), (spans_of, hooked), taken, hooks = _prepared(
        query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles, family=family,
        table=None if training else table, subtracted=not training and subtracted, scales=scales,
        scaled=scaled, allow_unpadded_query=not training and parts == 1, rescued=rescued, accurate=accurate)
    spec = dataclasses.replace(spec, kept_rows=training or rows)
    paged = (None if call.table is None or call.page is None
             else paged_reads(call.table, call.page, tiles.block_k))

    def run_at(form, at):
        # A launch of `form` at tiles `at`: its query in its family's prescale, its work counted and its
        # registers stated as every launch of the call's are.
        layout = bundle_of(at, raw.dtype)
        q, launched = _rewalked(spec, form, raw, taken, hooks, layout, parts=parts)
        return layout, q, launched, functools.partial(
            mosaic_launch._launch, q, k, spec=launched, tiles=at, family=layout, parts=parts,
            interpret=interpret, counted=counts and launched.natural == spec.natural, registered=registered,
            tmem_columns=tmem_columns)

    def launch(form, live, into=None, active=None):
        at, at_spans = _form_tiles(spec, call, form, tiles, spans_of)
        layout, q, walked, run = run_at(form, at)
        if training:
            peaked = (run, at_spans)
            if (over := peaks_tiles(layout, at)) is not at:
                # Its peaks found on another family's walk at its own tiles and spans' map.
                over_family, *_, over_run = run_at(form, over)
                peaked = (over_run, _spans_of(spec, call, over.block_q, over.block_k, over_family,
                                              pair=over.consumers * over.block_q))
            return _trained_launches(run, v, at_spans, hooked, hooks, walked, at, query.shape[2],
                                     out_dtype or query.dtype, peaked=peaked)
        form = walked
        # A rewalk's flags: those the plain launch stated of its rows (`flagged`), else its live rows'.
        flags = (None if live is None else live if isinstance(live, _Flags)
                 else _Flags.of(live.reshape(*live.shape[:2], -1), at.block_q))
        stated = flagged and live is None and (into is None or active is not None)
        return _plain_launches(run, layout, q, k, v, hooks, hooked, form, at, at_spans, flags,
                               stated=stated, active=active, rows=rows, masked=masked, splits=splits,
                               paged=paged, sources=sources, parts=parts, decides=decides,
                               in_key=in_key, products=products if form.natural == spec.natural else None,
                               out_dtype=out_dtype, into=into)

    if training:
        finish = functools.partial(attention_program.unpad_forward, kept=residuals, queries=call.queries,
                                   value_width=value.shape[-1])
        return spec, launch, finish, False, attention_program.select_forward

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
            flagged, select)


def _plain_launches(run, family, q, k, v, hooks, hooked, form, at, at_spans, flags, *, stated, active, rows,
                    masked, splits, paged, sources, parts, decides, in_key, products, out_dtype,
                    into):
    """Schedule the inference column stores, optionally in place."""
    plan = forward_block_plan((at.block_q, v.shape[-1]), at.columns, out_dtype, _output_spec(hooks))
    split = plan.split
    blocks = _column_blocks(v, hooked, at.columns,
                            output_kinds=kinds_of(hooks.output.sides) if not split and into is None else None)
    # A scaled launch's keys' magnitudes the call's (`_largest`) but a cache walk's, which its value slots
    # give (a masked or paged walk's, or one over a cache's rows or codes, whose rows its views gather).
    if form.headroom and not masked and paged is None and sources is None and hooked.scales is None:
        blocks = [(first, values, held._replace(magnitudes=_magnitudes(values, parts)))
                  for first, values, held in blocks]
    # In place, a block of the columns reads them where they lie and writes its own of the whole
    # output's (`_launch`'s `column_width`).
    planned = products if products is not None and family.places_on_role else (None,) * len(blocks)
    padded_q = whole(max(q.shape[1], 1), at.query_multiple)
    # Anchor the in-place status buffer to the launch's operands (`launches.filled`) so a nested trace
    # (`derivatives.marked` under `lax.scan`) creates and freezes its ref inside that trace and HloCSE never
    # shares one buffer across launches.
    status_ref = (jax.new_ref(launches.filled(
        (q.shape[0] // parts, 3 if stated and len(blocks) == 1 else 1, q.shape[2], padded_q * splits),
        jnp.float32, q, k, v, *(() if active is None else (active,))))
        if into is not None and flags is None and form.reaches else None)
    keeping = flags.rows if into is not None and flags is not None else None
    launched = [run(v if into is not None and first is not None else values, at_spans,
                    held._replace(output=()) if split else held,
                    hooks=dataclasses.replace(hooks, output=NO_HOOK) if split else hooks, training=False,
                    finishes=rows, columns=first, splits=splits, in_key=in_key, decides=decides,
                    products=block_products, table=paged, sources=sources, out_dtype=plan.out_dtype,
                    walks=flags, shared_by=len(blocks), column_width=values.shape[-1]
                    if into is not None and first is not None else None, flags=stated and len(blocks) == 1,
                    status=status_ref, active=active, total_value_width=v.shape[-1], into=into,
                    keeping=keeping)
                for (first, values, held), block_products in zip(blocks, planned, strict=True)]
    if into is not None:
        if flags is not None or status_ref is None:
            return (), None, flags
        status, written = jax.freeze(status_ref), ()
    else:
        status, out, *finished = launched[0]
        if len(launched) > 1:
            joined = jnp.concatenate([head_unlayout(family, block[1], q.shape[2]) for block in launched],
                                     axis=-1)
            if split:
                joined = _output_hooked(joined, hooks, hooked).astype(out_dtype or q.dtype)
            out = head_layout(family, joined)
        written = (out, *finished)
    if stated and len(blocks) == 1:
        return written, None, _Flags.stated(status, at.block_q)
    maxima = status[:, 0]
    return written, maxima.reshape(*maxima.shape[:2], splits, -1) if splits > 1 else maxima, None


class SplitOutput(NamedTuple):
    padded: jax.Array
    stacked: jax.Array


def _walked_outputs(walked: tuple, *, queries: int, heads: int, width: int, rows: bool, splits: int,
                    family: mosaic.Family):
    out, *rows_of = walked
    out = head_unlayout(family, out, heads)
    if splits > 1:
        return SplitOutput(out.reshape(out.shape[0], splits, -1, *out.shape[2:]),
                           rows_of[0].reshape(*rows_of[0].shape[:3], splits, -1))
    if not rows:
        return out[:, :queries, :, :width]
    return attention_program.unpad_forward((out, rows_of[0][:, 0], rows_of[0][:, 1]),
                                           Kept.OUTPUT, queries, width)


def uniform_columns(total: int, columns: int | None) -> bool:
    return total % value_columns(total, columns) == 0


def column_slices(total: int, columns: int | None) -> list[tuple[int | None, int]]:
    width = value_columns(total, columns)
    if width >= total:
        return [(None, total)]
    return [(first, min(width, total - first)) for first in range(0, total, width)]


def _column_blocks(value: jax.Array, hooked: _Hooked, columns: int | None, *,
                   output_kinds: tuple[Kind, ...] | None = None
                   ) -> list[tuple[int | None, jax.Array, _Hooked]]:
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


def _form_tiles(spec: algebra.Forward, call, form: algebra.Forward, tiles: Tiles, spans_of):
    if form.natural == spec.natural:
        return tiles, spans_of
    at = tiles.relaunch
    if (at.block_q, at.block_k, at.consumers) == (tiles.block_q, tiles.block_k, tiles.consumers):
        return at, spans_of
    return at, _spans_of(spec, call, at.block_q, at.block_k, bundle_of(at, call.query.dtype),
                         pair=at.consumers * at.block_q)


def _output_hooked(out: jax.Array, hooks: Hooks, hooked: _Hooked) -> jax.Array:
    params = tuple(Side(kept_value(array), param.axes)
                   for array, param in zip(hooked.output, hooks.output.sides, strict=True))
    return output_hooked_rows(out, hooks.output.fn, params)


def _trained_launches(run, v, at_spans, hooked, hooks, form, at, heads, out_dtype, *, peaked: tuple):
    """Find the anchors once (`peaked`'s launch over its spans' map, `peaks_tiles`) and reuse them across
    every value slice."""
    run = functools.partial(run, hooks=hooks)
    peaks, peak_spans = peaked
    found = peaks(v, peak_spans, hooked, hooks=hooks, training=False, peaks=True)
    launched = [run(values, at_spans, held._replace(magnitudes=_magnitudes(values, 1))
                    if form.headroom else held, training=True, anchors=found, columns=first)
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
    kv_of = jnp.arange(heads) // (heads // kv_heads)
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
    return (out.astype(out_dtype), rows[:, 0], rows[:, 1], anchors, *split), status[:, 0], None


def _unpadded_query(query: jax.Array, hooks: Hooks, plan: _WalkPlan, family: mosaic.Family,
                    unit: int) -> bool:
    """Whether a single-block short-query inference call can load `query` unpadded into its swizzled
    shared-memory stage via `Family.pads_loaded` zero-fill, avoiding XLA query-padding glue."""
    if hooks.query.fn is not None or hooks.drop is not None or hooks.initial is not None:
        return False
    width = query.shape[3]
    if not (0 < query.shape[1] < plan.padded_q and width == head_width(width) and width % unit == 0):
        return False
    geometry = plan.geometry
    configs = (geometry, geometry.relaunch) if plan.spec.reaches else (geometry,)
    for config in configs:
        if config.consumers != 1 or config.block_q != plan.padded_q or config.narrow:
            return False
        at_family = family if config is geometry else bundle_of(config, query.dtype)
        if not at_family.pads_loaded:
            return False
        swizzle = _short_query_swizzle(at_family, config.block_q, width, query.dtype)
        if swizzle == swizzling.UNSWIZZLED or not swizzling.copy_tiles((config.block_q, width),
                                                                       query.dtype, swizzle):
            return False
    return True


def _prepared(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks, *,
              scale: float, natural: bool, tiles: Tiles, family: mosaic.Family,
              table: jax.Array | None = None, subtracted: bool = False,
              scales: tuple[jax.Array, jax.Array] | None = None, scaled: bool = True,
              allow_unpadded_query: bool = False, rescued: bool = True, accurate: bool | None = None):
    """Validate, pad, and prepare `(call, spec, operands, (spans, hooked), taken, hooks)` for a walk."""
    if reason := refused(query.dtype, query.shape[3], value.shape[3], hooks, backward=False, family=family):
        raise NotImplementedError(reason)
    # Fold `prescale`'s power of two into `Forward.scale` on full/causal calls so XLA does not run a separate
    # prescale pass over `query`; rows whose raw products overflow rewalk in natural form (`_rewalked`).
    # Subtracted folds (decode steps) scale raw products directly without prescaling `query`.
    unit = family.column_unit(query.dtype)
    if hooks.query.fn is not None and query.shape[3] % unit:
        # A query prologue over a width its swizzled rows pad (a norm over the zeros past it is another
        # norm): XLA's program before the launch takes it.
        query = prologued(query, hooks.query.fn, hooks.query.sides)
        hooks = dataclasses.replace(hooks, query=NO_HOOK)
    # Keep padded `query` unscaled until `_rewalked` chooses in-kernel (`powered_in_kernel`) vs XLA scaling.
    plan = _walk_plan(query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles,
                      family=family, subtracted=subtracted, scales=scales, scaled=scaled, rescued=rescued,
                      accurate=accurate)
    spec, taken, geometry = plan.spec, plan.taken, plan.geometry
    pad_query = not (allow_unpadded_query and _unpadded_query(query, hooks, plan, family, unit))
    call = padding_for(family)(query, key, value, spans, hooks, geometry.key_multiple, table,
                               by_position=True, query_block=geometry.query_multiple, widths=head_width,
                               pad_query=pad_query)
    if plan.padded_q > call.queries or call.per_span > 1:
        spec = dataclasses.replace(spec, queries=call.queries)
    operands = tuple(_columns(array, unit) for array in (call.query, call.key, call.value))
    hooked = _hooked_of(hooks, call, unit)
    if scales is not None:
        # As long as the call's padded keys (a paged call's slots), which every walk's tiles lie within.
        keys = max(call.key_rows, whole(scales[0].shape[-1], tiles.block_k))
        hooked = hooked._replace(scales=tuple(
            jnp.pad(array.astype(jnp.float32), ((0, 0), (0, 0), (0, keys - array.shape[-1])))
            for array in scales))
    read = (_spans_of(spec, call, tiles.block_q, tiles.block_k, family, pair=tiles.consumers * tiles.block_q),
            hooked)
    return call, spec, operands, read, taken, hooks


def folded_form(form: str, keys: int, *, ids: bool, dtype, width: int, scale: float | None, natural: bool,
                score_mod, subtracted: bool, accurate: bool | None = None,
                **fields) -> tuple[algebra.Forward, float]:
    """A forward's form (`algebra.Forward`, `fields` its others) at the scale its launch takes, and the power
    of two (`prescale`'s) it took into that scale, 1 where it takes none: a call every row of which sees a
    key ('full', 'causal') whose fold is no subtracted one (a decode step's scales its own raw products,
    `algebra.Forward.subtracted`) takes it, its prescale the rest. Shared by launch (`_prepared`), planning
    (`MosaicForward._unrewalked`), and decode merges (`attention_decode._spec`) so scales agree. Its
    accurate form (`algebra.Forward.accurate`) the call's, `accurate` as the call resolved it at its boundary
    (`MosaicForward.accurate`), else the run's: never its rescue's or its staged operands' dtype."""
    power, factor = prescale(dtype, width, scale)
    folding = algebra.folds(factor, power, natural=natural, score_mod=score_mod)
    taken = power if folding and form != "spans" and not subtracted and score_mod is None else 1.0
    return algebra.Forward(form, keys, ids=ids, scale=factor * taken, score_mod=score_mod, natural=natural,
                           prescale=power / taken, subtracted=subtracted, accurate=accurate_form(accurate),
                           **fields), taken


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
    spans: _Spans | None
    hooked: _Hooked
    anchors: tuple | None
    table: jax.Array | None
    walks: jax.Array | None
    sources: jax.Array | None
    block: jax.Array | None
    into: tuple | None = None
    kept: jax.Array | None = None
    status: Any = None
    active: jax.Array | None = None


class _Refs(NamedTuple):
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
    reads: int
    unflatten: Callable[[Sequence[Ref]], _Read]
    outputs: int
    arrays: int
    reuse: bool
    relays: bool = False
    converts: bool = False
    after: bool = False
    decides: bool = False

    def unpacked(self, family: mosaic.Family, q_ref, k_ref, v_ref, *refs) -> _Refs:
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
        return self.unflatten(refs[3:3 + self.reads])


class _Block(NamedTuple):
    first: jax.Array
    state: tuple
    split: jax.Array
    splits: int

    @classmethod
    def of(cls, program: _Program, row, head, first, queries: int, *, fresh: bool = False) -> "_Block":
        split = program.split(fresh=fresh)
        at = pl.ds(split * queries + first, program.tiles.block_q)
        return cls(first, (row, head, at), split, program.splits)

    @classmethod
    def afresh(cls, program: _Program, row, head, consumer: int, queries: int) -> "_Block":
        tiles = program.tiles
        pair = tiles.consumers * tiles.block_q
        first = program.query_tile(queries // pair, fresh=True) * pair + consumer * tiles.block_q
        return cls.of(program, row, head, first, queries, fresh=True)

    def status(self, ref) -> tuple | None:
        if ref is None:
            return None
        row, head, queries = self.state
        return tuple(ref.at[row, place, head, queries] for place in range(ref.shape[1]))

    def inference(self, family: mosaic.Family, written: tuple, finishes: bool, *, heads: int) -> tuple:
        status_ref, out_ref, *finished = written
        row, head, at = self.state
        rows = tuple(finished[0].at[row, place, head, at] for place in range(2)) if finishes else None
        if self.splits > 1 and family.stores_through_registers:
            live = out_ref.shape[1] // self.splits
            if live < at.size:
                at = pl.ds(self.split * live, live)
        out_rows = head_slice(family, row, head, at, out_ref.dtype, width=ref_width(out_ref, heads))
        return self.status(status_ref), out_ref.at[out_rows], rows

    def certified(self, written: tuple) -> tuple:
        rows_ref, sums_ref = written[-2:]
        row, head, queries = self.state
        return (tuple(rows_ref.at[place, row, head, :, queries] for place in range(2)),
                sums_ref.at[row, head, :, queries])


def _walked_program(program: _Program, walks, row, head, queries: int, granule: int) -> jax.Array:
    tiles = program.tiles
    pair = tiles.consumers * tiles.block_q
    pair_first = program.query_tile(queries // pair) * pair
    per = walks.shape[-1] // program.splits
    row_walks = walks.at[row, head]
    reads = [program.family.entry_of(row_walks, split * per + pair_first + offset) != 0
             for split in range(program.splits) for offset in range(0, pair, granule)]
    return functools.reduce(jnp.logical_or, reads)


class _Residuals(NamedTuple):
    rows: tuple
    keys: object
    others: object
    keys_smem: object


CODES = frozenset(map(jnp.dtype, (jnp.int8, jnp.float8_e4m3fn, jnp.float8_e5m2)))


def _codes_of(key: jax.Array, scales: tuple | None):
    if scales is None:
        return None
    if jnp.dtype(key.dtype) not in CODES:
        raise ValueError(f"a quantized call's codes are int8 or an FP8, not {key.dtype}")
    return key.dtype


class _Codes(NamedTuple):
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
    """Compute a key tile's `(k_first, coords, logits, products)` under the score hook and mask."""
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
    # Rematerialize `first` where the mask reads it (`first_at`) so query coordinates do not stay live across
    # `Q K^T` when the family retires register-A products first (`retires_register_products`).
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
        # Masked tiles are rare on full/causal walks (padding/diagonal); price the common unmasked path.
        is_masked = after_walk.rare(is_masked)
    logits, products = algebra.logits_of(spec, s, coords, params, masked=is_masked)
    return k_first, coords, logits, products


def _initial(family: mosaic.Family, spec: algebra.Forward, hooked: _Hooked, rows: tuple) -> algebra.Partial:
    assert hooked.initial is not None
    m0, total0, acc0 = hooked.initial
    return algebra.resumed(spec, family.rows_of(m0.at[rows]), family.rows_of(total0.at[rows]),
                           family.tile_of(acc0.at[rows]))


def _empty(family: mosaic.Family, shape: tuple[int, int], *, scaled: bool) -> algebra.Partial:
    rows = shape[0]
    scale = algebra.Scale(family.zeros((rows,)), family.zeros((rows,))) if scaled else None
    return algebra.Partial(family.zeros(shape), family.full((rows,), algebra.LEAST), family.zeros((rows,)),
                           scale)


def _value_tile(program: _Program, shape: tuple, dtype, turn, slots, converted=None) -> algebra.Operand:
    def slot():
        turn(wait=False)
        if program.value_columns is not None:
            value = slots["keys"].at[:, pl.ds(program.value_columns, shape[1])]
        else:
            value = slots["values"] if converted is None else converted
        turn(arrive=False)
        return program.parted(value, shape[0])

    return algebra.Operand(shape, jnp.float32 if program.parts > 1 else dtype, slot)


def _status_stored(family: mosaic.Family, spec: algebra.Forward, state: algebra.Partial,
                   status_views: tuple | None, row_smem, first) -> None:
    if status_views is None:
        return
    maximum = jnp.where(algebra.no_keys(state.total), -jnp.inf, state.m)
    status = (maximum,)
    if len(status_views) == 3:
        # Form query positions in row layout so register families infer layout cleanly on padded decode steps.
        queries = (family.as_row(first + family.iota(maximum.shape, 0))
                   if spec.queries is not None else None)
        rewalked = algebra.rewalks(spec, maximum, queries)[0]
        live, block = jnp.where(rewalked, 1.0, 0.0), jnp.where(jnp.any(rewalked), 1.0, 0.0)
        status = (maximum, live, jnp.broadcast_to(block, live.shape))
    family.stored(tuple(map(family.as_row, status)), status_views, smem=row_smem)

def _query_of(program: _Program, spec: algebra.Forward, q_view, q_smem, q_loaded, hooks: Hooks,
              hooked: _Hooked, place: tuple, first, *, interpret: bool = False,
              ready: Callable[[], None] | None = None):
    # `ready`: where its issuer reads the query (a placed walk's), its release once its prologue is formed in
    # place.
    family, block_q = program.family, program.tiles.block_q
    if program.parts == 1:
        family.loaded(((q_view, q_smem, q_loaded),))
        if hooks.query.fn is not None:
            assert program.query_program is not None, "query prologue must be staged before _prologued"
            _prologued(family, program.query_program, hooks, hooked.query, place, first, q_smem,
                       spec.prescale)
            if ready is not None:
                ready()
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


def _prologued(family: mosaic.Family, staged: tuple, hooks: Hooks, refs: tuple, place: tuple, first, q_smem,
               power: float) -> None:
    """Apply staged query prologue in place on `q_smem`, then scale by `power`: in its family's register home
    (`Issuer.prologue_home`), its staged rows (`prologue_rows`) at a time."""
    row, head = place[:2]
    home, rows = family.prologue_home, prologue_rows(family, q_smem.shape[0])
    program, read = staged
    assert not has_trig(program.jaxpr), "unrewritten trigonometric op reached _prologued"
    # Its chunks' stores published once, together (`Family.staged_together`), before any reader past them.
    with family.staged_together():
        for start in range(0, q_smem.shape[0], rows):
            chunk = q_smem if rows == q_smem.shape[0] else q_smem.at[pl.ds(start, rows)]
            at = first + start
            tile = family.tile_of(chunk, home.layout)

            def loader(ref, kind: Kind, at=at, tile=tile) -> Callable[[], jax.Array]:
                # Its load, a width's and a query's broadcast in the tile's layout (`algebra.across`).
                if kind is Kind.HEAD:
                    return lambda: ref[head]
                if kind is Kind.WIDTH:
                    return lambda: algebra.across(
                        family.columns_of(ref.at[head if ref.shape[0] > 1 else 0], home.column), tile)
                if kind is Kind.OUTPUT:
                    kept_row, kept_head = (row if ref.shape[0] > 1 else 0), (head if ref.shape[2] > 1 else 0)
                    return lambda: family.tile_of(ref.at[kept_row, pl.ds(at, rows), kept_head], home.layout)
                shared_row, shared_head = shared_place(ref.shape, row, head)
                return lambda: algebra.expand(
                    family.rows_of(ref.at[shared_row, shared_head, pl.ds(at, rows)], home.row), tile)

            loads = [loader(ref, kind_of(value)) for ref, value in zip(refs, hooks.query.sides, strict=True)]
            positions = ((at + jnp.arange(rows, dtype=jnp.int32))[:, None] if read[1]
                         else jnp.zeros((rows, 1), jnp.int32))
            taken = on_first_read(program.jaxpr, program.consts, (tile, positions), loads)[0]
            taken = taken.astype(q_smem.dtype)
            family.staged(taken if power == 1.0 else taken * jnp.asarray(power, q_smem.dtype), chunk,
                          rewritten=True)


def _consumer(program: _Program, spec: algebra.Forward, consumer, q_view, stored: Callable,
              q_smem, q_loaded, out_stage: Callable, row_smem, streams, views: dict, turn, streamed: tuple,
              first, spans: _Spans | None, hooked: _Hooked, place: tuple, *, hooks: Hooks, training: bool,
              anchors: tuple | None = None, interpret: bool, certified: tuple | None = None, kept=None,
              relay=None, codes: _Codes | None = None, value_width: int, first_at: Callable | None = None,
              decided: after_walk.Decided | None = None, past_walks: Callable | None = None, walking=None,
              segmented: bool = False, reach: tuple | None = None, pingpong: "mosaic.Turns | None" = None,
              column_offset=None, ready: Callable[[], None] | None = None):
    """A consumer's query block walk (`algebra.plain_step` or anchored `training` step) over its streamed key
    tiles, storing outputs/residuals (`out_stage`, `row_smem`), optional certified steps (`certified`),
    in-place masked rows (`kept`), relayed weights (`relay`), quantized codes (`codes`), decided rescaling
    (`decided`), persistent walks (`walking`, `reach`), paired turns (`pingpong`), its issuer's `ready`."""
    row, head, _ = place
    family, tiles = program.family, program.tiles
    if relay is not None:
        # Its weights reach the values' product through its own tile (`relays`).
        family = family.relaying(relay)
    lo, hi, whole, whole_run, tile = program.reach(first, spans, row)
    if reach is not None:
        lo, hi = reach
    q = _query_of(program, spec, q_view, q_smem, q_loaded, hooks, hooked, place, first, interpret=interpret,
                  ready=ready)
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
        unit = (None if decided is None or spec.headroom
                else (1.0 if hooks.drop is None else hooks.drop.reach))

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
            if deferring:  # FlashAttention 3's PV under the next softmax (`_deferred_step`)
                return _deferred_step(program, spec, functools.partial(scored, masked=masked), q, index,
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
            if unit is None or largest is None:
                return rows, (state.acc,)
            seen = jnp.where(logits > -jnp.inf, algebra.across(largest(), logits), 0.0)
            return (*rows, carry[-1] + algebra.bound_sum(seen, amplified=unit)), (state.acc,)

        def inference(walk):
            return _inference(walk, step, start, unit, family, (tiles.block_q, tiles.block_k), value_width,
                              value_dtype if deferring else None)

        def walked(streams, lo, hi, counted):
            if not training:
                run = whole_run if (segmented and not program.ahead and certified is None) else None
                consume = _consumer_walk(program, family, streams, walking, (lo, hi), counted, run,
                                         interpret=interpret)
                if deferring and spans is not None:
                    # An empty walk owns no last value slot to drain. The surrounding
                    # walk_own still returns the slots that only the other consumer reads.
                    return jax.lax.cond(lo < hi, lambda: inference(consume), lambda: (start, None))
                return inference(consume)
            assert anchors is not None
            known = algebra.Argmax(family.rows_of(anchors[0].at[state_rows]),
                                   family.rows_of(anchors[1].at[state_rows]))
            return _trained(spec, family, start, known, scored, values, (lo, hi), streams, counted,
                            largest=functools.partial(_largest, program, hooked, (row, place[2]),
                                                      value_width=value_width),
                            interpret=interpret, placed=program.products,
                            deferring=(program, q, value_dtype, paired) if deferring else None)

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
            initial = _initial(family, spec, hooked, state_rows)
            state = algebra.merge(spec, initial, state)
            bound = None if bound is None else algebra.bound_initial(bound, initial.acc)
        return state, trained, bound

    store = functools.partial(_store_consumer, program, hooked, (row, head, first), hooks=hooks,
                              training=training, out_stage=out_stage, rows=(stored, row_smem),
                              kept=kept, interpret=interpret, column_offset=column_offset)
    _walks_stored(walk, store, spec, consumer, turn, decided=decided, past=past_walks, streamed=streamed,
                  family=family, first=first)


def _deferred_step(program: _Program, spec: algebra.Forward, scored: Callable, q, index, slots, carry,
                   accumulators, *, dot: Callable, interpret: bool, pingpong=None) -> tuple:
    """A deferring walk's step (`_Program.deferred`, FlashAttention 3's intra-warpgroup overlap): its logits
    issued, then the step before's weighted values from carried weights (`carry[-1]`) and `Slots.previous`,
    its softmax under that product (`Family.product_with`'s `between`), retiring the product before rescaling
    and carrying the step's weights to the next step (the last step drained by `_inference`). With `pingpong`
    (`mosaic.Turns`), issues both products in one turn so its partner's softmax overlaps them."""
    family, tiles = program.family, program.tiles
    (acc,), weights = accumulators, carry[-1]
    step = _deferred_scored(family, scored, q, index, slots, (tiles.block_q, tiles.block_k), acc, weights,
                            pingpong)
    accumulate = _deferred_accumulate(family, step.taken, interpret, rescales=True)
    keys = algebra.Keys(step.coords, step.logits, step.values, dot, family.accumulating(
        mosaic.declared_into(program.products, "sums"), slots, accumulate), step.products, None)
    state = algebra.plain_step(spec, algebra.imported((step.sums, *carry[:-1])), keys)
    (weighed,) = step.taken
    return (*algebra.exported(state)[1:], weighed), (state.acc,)


class _DeferredStep(NamedTuple):
    """A deferring step's logits issued beside the step before's weighted values (`_issued_deferred`): the
    sums that product went into (a value where interpreted), the step's coordinates, logits and products,
    its values' operand (the step before's read them, so the step's own reads their kind alone) and the
    weights its accumulate narrows for the next step (`taken`, `_deferred_accumulate`)."""

    sums: Any
    coords: algebra.Coords
    logits: jax.Array
    products: Any
    values: algebra.Operand
    taken: list


def _deferred_scored(family: mosaic.Family, scored: Callable, q, index, slots, tile: tuple[int, int], acc,
                     weights, pingpong) -> _DeferredStep:
    """A deferring step's logits (`scored`) issued beside the step before's weighted values from its carried
    `weights`, inference's walk and an anchored training walk's alike."""
    issued_into = []

    def issued():
        sums, logits = _issued_deferred(family, q, slots, tile, acc, weights, pingpong)
        issued_into.append(sums)
        return logits

    _, coords, logits, products = scored(index, slots, product=issued)
    shape = (tile[1], acc.shape[-1])
    values = algebra.Operand(shape, weights.dtype, lambda: jax.ShapeDtypeStruct(shape, weights.dtype))
    return _DeferredStep(issued_into[0], coords, logits, products, values, [])


def _deferred_accumulate(family: mosaic.Family, taken: list, interpret: bool, *, rescales: bool) -> Callable:
    """A deferring step's accumulate: its sums rescaled by the step's factor where the walk `rescales` (an
    inference walk's; an anchored training walk's maximum is known before it), else its product retired
    alone (`Family.settled`), and the step's narrowed weights `taken` for the next step's product."""

    def accumulate(sums, scale, parts, value):
        del value
        if scale is None or not rescales:
            family.settled()
        else:
            sums = family.rescaled_products(sums, scale, (), None, interpret)
        taken.extend(parts)
        return sums

    return accumulate


def _deferred_drain(family: mosaic.Family) -> Callable:
    """A deferring walk's drain: its last step's weighted values, from the weights it carries last and
    `Slots.previous`'s values."""

    def drain(slots, carry, accumulators) -> tuple:
        return carry, (family.deferred_products(accumulators[0], carry[-1], slots.previous("values")),)

    return drain


def _issued_deferred(family: mosaic.Family, q, slots, tile: tuple[int, int], acc, weights, pingpong
                     ) -> tuple:
    """A deferring step's logits issued beside the step before's weighted values, from its carried `weights`
    and `Slots.previous`'s values (FlashAttention 3's intra-warpgroup overlap): the sums that product went
    into and the logits; with `pingpong` (`mosaic.Turns`), both in one turn its partner's softmax overlaps."""
    keys = slots["keys"].transpose((1, 0))
    prev_values = slots.previous("values")

    def deferred():
        # A value only when interpreted: a scoped walk's accumulator is a ref issued into in place.
        sums = family.deferred_products(acc, weights, prev_values)
        if pingpong is not None:
            pingpong.give()
        return sums if isinstance(sums, jax.Array) else None

    if pingpong is not None:
        pingpong.take()
    sums, logits = family.product_with(q, keys, tile, deferred)
    return (acc if sums is None else sums), logits


def _inference(walk, step, start: algebra.Partial, unit, family: mosaic.Family, tile: tuple[int, int],
               value_width: int, deferred_dtype) -> tuple:
    """A consumer's inference walk (`_consumer_walk`'s): its sums the accumulator's, a bounding walk's bound
    (`unit`) beside its rows, its second result; a deferring walk's step before's weights (of
    `deferred_dtype`) beside them, zero at its start, its last step's products its drain's."""
    rows = (*algebra.exported(start)[1:], *(() if unit is None else (jnp.zeros_like(start.total),)),
            *(() if deferred_dtype is None else (family.full(tile, 0.0, deferred_dtype),)))
    rows, (acc,) = walk(step, rows, ((tile[0], value_width),), initial=(start.acc,),
                        drain=None if deferred_dtype is None else _deferred_drain(family))
    rows = rows if deferred_dtype is None else rows[:-1]
    held = rows if unit is None else rows[:-1]
    return algebra.imported((acc, *held)), None if unit is None else rows[-1]


def _store_consumer(program: _Program, hooked: _Hooked, place: tuple, spec: algebra.Forward,
                    state: algebra.Partial, trained, *, hooks: Hooks, training: bool, out_stage: Callable,
                    rows: tuple, kept, interpret: bool, column_offset=None) -> None:
    """Store a consumer's finished walk state and optional split sums (`_consumer`'s store callback)."""
    family, (stored, row_smem) = program.family, rows
    if kept is None:
        keep = None
    else:
        row, head, first = place
        per = kept.shape[-1] // program.splits
        found = [family.rows_of(kept.at[row, head, pl.ds(split * per + first, program.tiles.block_q)]) > 0
                 for split in range(program.splits)]
        keep = functools.reduce(jnp.logical_or, found)
    if training:
        def split_sums(stage):
            others = stored().residuals.others
            if stage is not None and not family.stores_chunks and stage.shape[-1] < others.shape[-1]:
                chunk = stage.shape[-1]
                for col in range(0, others.shape[-1], chunk):
                    view = others.at[:, pl.ds(col, chunk)]
                    family.stored((_kept_rows(family, keep, state.acc[:, col:col + chunk], view),),
                                  (view,), smem=stage)
            else:
                family.stored((_kept_rows(family, keep, state.acc, others),), (others,), smem=stage)

        out_stage(split_sums)
    _status_stored(family, spec, state, stored().status, row_smem, place[2])
    _stored_walk(program, spec, state, trained, hooked, place, hooks=hooks, training=training,
                 out_stage=out_stage, rows=(stored, row_smem), keep=keep, interpret=interpret,
                 column_offset=column_offset)


def _walks_stored(walk: Callable, store: Callable, spec: algebra.Forward, consumer, turn: Callable, *,
                  decided: after_walk.Decided | None, past: Callable | None, streamed: tuple,
                  family: mosaic.Family, first) -> None:
    """A consumer's walk (`walk(spec, turns)`: in `spec`'s form, its steps `turns` past the rings' first) and
    its stores (`store(spec, *walked)`). Every consumer past 0 takes a leading turn matched by consumer 0's
    closing turn so all consumers make equal turn arrivals before any post-walk barrier. Stores run after
    `past()` when stages overlap ring slots (`after_walk.over_rings_scoped`). When `decided`, any row whose
    sums overflow or exceed its bound triggers a scaled second walk for all consumers."""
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
    # Detect non-finite sums or bound overflow (`algebra.bound_exceeds`, catching cancelled extreme sums) and
    # reduce across rows via warpgroup vote (`bar.red.or.pred`, vector-only to satisfy layout inference).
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


def _kept_rows(family: mosaic.Family, keep: jax.Array | None, value: jax.Array, view) -> jax.Array:
    """`value` (a tile, or a vector of rows) at the rows `keep`, `view`'s own elsewhere (a launch into the
    plain launch's outputs, `_Read.into`: every row it does not walk keeps the plain launch's bits), in
    `view`'s dtype; `value` itself without `keep`."""
    if keep is None:
        return value
    tile = value.ndim == 2
    plain = family.tile_of(view) if tile else family.rows_of(view)
    mask = algebra.expand(keep.astype(jnp.int32), plain) != 0 if tile else keep
    return jnp.where(mask, value.astype(plain.dtype), plain)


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
                   scale: float, natural: bool, tiles: Tiles, interpret: bool, scaled: bool,
                   subtracted: bool = False, registered: ForwardRegisters | None = None,
                   tmem_columns: int | None = None):
    """The forward's certify form (off in production; native step witness): its plain launch at
    `tiles` alone, no fold's rewalk, whose walk stores its online-softmax state after each key tile j
    (`algebra.Partial`: the rows' running maxima and denominators in the walk's units, the sums before the
    finish's divide). Returns the launch's output `[B, Q, H, Dv]` (the production launch's to the bit), the
    maxima and denominators `[2, B, H, tiles, Q]`, the sums `[B, H, tiles, Q, Dv]` fp32, written in place
    into refs (`_launch`'s `into`) that hold the empty state where a query block walks no key tile (a causal
    call's past its diagonal, `_Program.reach`): the maximum -inf, the denominator and sums zero, so no entry
    is left unwritten. The logits are in the walk's log2 units (`algebra.exponent`: the scale folded, or the
    raw products scaled after the subtraction where `subtracted`), their exponentials `ex2.approx` where the
    launch approximates (`approximate`). A call of one block of the value columns (`Tiles.columns` None), one
    slice, no output hook. Its launch states its registers by `registered` (`_launch`'s), its form the
    production walk's (`scaled` as the call's common walk takes it: an unscaled fast walk's maximum lags,
    `algebra.Forward.lag`), that lag returned last (NaN where it lags none)."""
    walked_initial(hooks.initial)
    if tiles.columns is not None or hooks.output.fn is not None:
        raise ValueError("the certify form walks one block of the value columns, no output hook")
    tiles = tiles.main_walk()
    family = bundle_of(tiles, query.dtype)
    call, spec, (raw, k, v), (spans_of, hooked), taken, hooks = _prepared(
        query, key, value, spans, hooks, scale=scale, natural=natural, tiles=tiles, family=family,
        subtracted=subtracted, scaled=scaled)
    at, at_spans = _form_tiles(spec, call, spec, tiles, spans_of)
    q, form = _rewalked(spec, spec, raw, taken, hooks, bundle_of(at, raw.dtype))
    batch, padded, heads, _ = q.shape
    value_width, steps = v.shape[-1], k.shape[1] // at.block_k
    rows = (batch, heads, steps, padded)
    out_shape = _output_shape(batch, padded, heads, value_width,
                              heads_first=head_first(family, query.dtype, value_width),
                              heads_flat=head_flat(family, query.dtype, value_width))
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
    lag = jnp.asarray(jnp.nan if form.lag is None else form.lag, jnp.float32)
    return out[:, :queries, :, :width], rows[..., :queries], sums[:, :, :, :queries, :width], lag


def _settles_rarely(spec: algebra.Forward, state: algebra.Partial, *, initial: bool, hooked: bool) -> bool:
    """Whether a register epilogue's finish takes `_rarely_settled`: a plain walk's own sums at its own
    maximum (no scale, no initial state, no drop), either under an output hook (where `settled_store` does
    not narrow) or unhooked with narrowing settled at the overflow midpoint alone (`Forward.registered`)."""
    return not (initial or state.scale is not None or spec.dropped != 1.0
                or (not hooked and spec.narrowed is not None and not spec.registered))


def _rarely_settled[T](spec: algebra.Forward, state: algebra.Partial, run: Callable[[Callable], T], *,
                       held: bool, hooked: bool = False) -> T:
    """Run `run(resolve)` for a register epilogue's finish (`_settles_rarely`): each row's sums times its
    total's inverse (`div.full.f32`, bit-identical at a normal total), falling back to `finished()` via one
    `lax.cond` when any row's total lies outside fp32's normal range or any quotient reaches the hold/narrow
    bound (or is NaN), or when subnormals flush (`bodies.subnormals`, row 6302)."""
    def taken(*, flushing: bool) -> T:
        if flushing:
            return run(lambda _piece, finished: finished())
        factor = algebra.inverse(state.total)
        limits = ((jnp.float32 if held else spec.largest,) if hooked
                  else (jnp.float32 if held else spec.largest, spec.narrowed))
        bounds = [float(jnp.finfo(dtype).max) for dtype in limits if dtype is not None]
        bound = np.float32(min(bounds)) if bounds else np.float32(np.inf)
        total = jnp.abs(state.total)
        normal = (total >= np.float32(2.0 ** -126)) & (total <= np.float32(2.0 ** 126))
        # A row's largest quotient is its largest sum's product with the factor (rounding is monotone), so
        # quotients form only inside the branch; negating `< bound` routes NaN rows to `finished()`.
        reaching = ~(jnp.max(jnp.abs(state.acc), axis=-1) * factor < bound)
        rare = after_walk.rare(jnp.any(((total != 0) & ~normal) | reaching))
        return run(lambda piece, finished: jax.lax.cond(
            rare, finished, lambda: piece.acc * algebra.expand(factor, piece.acc)))

    return bodies.subnormals(taken, state.acc.dtype)


def _with_settled[T](spec: algebra.Forward, state: algebra.Partial, run: Callable[[Callable], T], *,
                     initial: bool, held: bool, hooked: bool) -> T:
    """Invoke `run(resolve)` using `_rarely_settled` fast path when eligible, else `finished_quotient`."""
    if _settles_rarely(spec, state, initial=initial, hooked=hooked):
        return _rarely_settled(spec, state, run, held=held, hooked=hooked)
    return run(lambda _piece, slow: slow())


def _store_chunked_output(program: _Program, spec: algebra.Forward, state: algebra.Partial, out_view,
                          chunk: int, out_stage: Callable, out_params: Callable, *,
                          initial: bool, hook: Callable | None) -> tuple[jax.Array, jax.Array]:
    family = program.family
    assert program.block_plan is not None
    hooked = hook is not None
    sliced = None if hook is None else program.block_plan.replay(hook, (state.acc.shape[0], chunk))
    width, held = state.acc.shape[-1], program.parts > 1
    maximum, denominator = algebra.finished_rows(spec, state, initial=initial)

    def emit_chunks(smem, resolve):
        for col in range(0, width, chunk):
            sl = pl.ds(col, chunk)
            piece = state._replace(acc=state.acc[:, col:col + chunk])
            out_chunk = resolve(
                piece, lambda piece=piece: algebra.finished_quotient(
                    spec, piece, held=held, hooked=hooked))
            if sliced is not None:
                out_chunk = sliced(out_chunk, *map(kept_value, out_params(piece.acc, col)))
            if smem is None:
                out_view[:, sl] = out_chunk.astype(out_view.dtype)
            elif smem.shape[-1] == chunk:
                family.stored((out_chunk,), (out_view.at[:, sl],), smem=smem)
            else:
                # Within the store's own barrier and commit (`stores.StagedWriter.ordered`), as its writer
                # is: no store barriers of Pallas's a chunk where its transport's stores take none.
                family.stage_output(out_chunk, smem.at[:, sl], ordered=True)

    def write_chunks(smem):
        _with_settled(spec, state, functools.partial(emit_chunks, smem),
                      initial=initial, held=held, hooked=hooked)

    out_stage(lambda stage: write_chunks(None) if stage is None
              else write_chunks(stage) if stage.shape[-1] == chunk
              else family.stored((stores.StagedWriter(write_chunks, ordered=True),), (out_view,), smem=stage))
    return maximum, denominator


def _stored_walk(program: _Program, spec: algebra.Forward, state: algebra.Partial, trained: tuple | None,
                 hooked: _Hooked, place: tuple, *, hooks: Hooks, training: bool, out_stage: Callable,
                 rows: tuple, keep: jax.Array | None = None, interpret: bool = False,
                 column_offset=None) -> None:
    family = program.family
    row, head, first = place
    stored, row_smem = rows
    if program.splits == 1:
        state = algebra.nan_massless(spec, state)
    if not training or trained is None:
        out_view = stored().out

        def out_params(like, column=None, layout=None):
            at = (column if column_offset is None
                  else column_offset if column is None else column_offset + column)
            return tuple(_param(family, ref, kind_of(param), row, head, first, like, column=at, layout=layout)
                         for ref, param in zip(hooked.output, hooks.output.sides, strict=True))

        if isinstance(state.acc, KeptSums):
            maximum, denominator = algebra.finished_rows(spec, state, initial=False)
            total, factor = state.total, algebra.inverse(state.total)
            factor = family.stored_row(factor, row_smem)
            if interpret:
                total = family.stored_row(total, row_smem)
            def ratio(block: jax.Array, column: int) -> jax.Array:
                taken = algebra.quotient(lambda held: held * factor[:, None], block, total, held=spec.largest)
                taken = jnp.where(factor[:, None] != 0, taken, 0.0)
                if hooks.output.fn is None:
                    return taken
                # An output hook entry by entry (its launch's legality) on each block as its sums leave,
                # its sides read in the block's layout.
                hook = (hooks.output.fn if program.block_plan is None
                        else program.block_plan.replay(hooks.output.fn, block.shape))
                return hook(taken, *map(kept_value, out_params(taken, column, state.acc.layout)))

            kept = state.acc.scaled(ratio)
            out_stage(lambda stage: family.stored((kept,), (out_view,), smem=stage))
        elif program.block_plan is not None and (chunk := program.block_plan.epilogue_chunk(
                family, state.acc.shape[-1], out_view.dtype, rows=state.acc.shape[0], masked=keep is not None,
                kept=False)):
            maximum, denominator = _store_chunked_output(
                program, spec, state, out_view, chunk, out_stage, out_params,
                initial=hooked.initial is not None, hook=hooks.output.fn)
        else:
            hook = hooks.output.fn
            if hook is not None and program.block_plan is not None:
                hook = program.block_plan.replay(hook, state.acc.shape)
            initial, held = hooked.initial is not None, program.parts > 1
            maximum, denominator = algebra.finished_rows(spec, state, initial=initial)
            output = _with_settled(
                spec, state,
                lambda resolve: resolve(state, lambda: algebra.finished_quotient(
                    spec, state, held=held, hooked=hook is not None)),
                initial=initial, held=held, hooked=hook is not None)
            if hook is not None:
                output = hook(output, *map(kept_value, out_params(state.acc)))
            out_stage(lambda stage: family.stored((_kept_rows(family, keep, output, out_view),), (out_view,),
                                                  smem=stage))
        finished = stored().finished
        if finished is not None:
            family.stored(tuple(_kept_rows(family, keep, family.as_row(part), view)
                                for part, view in zip((maximum, denominator), finished, strict=True)),
                          finished, smem=row_smem)
        return
    maximum, denominator = algebra.finished_rows(spec, state, initial=hooked.initial is not None)
    own, others_total, key = trained
    shift = family.zeros((program.tiles.block_q,)) if state.scale is None else state.scale.exponent
    parts = (maximum, denominator, own, others_total, shift)
    residual_rows = stored().residuals.rows
    family.stored(tuple(_kept_rows(family, keep, family.as_row(part), view)
                        for part, view in zip(parts, residual_rows, strict=True)), residual_rows,
                  smem=row_smem)
    residuals = stored().residuals
    family.stored((_kept_rows(family, keep, family.as_row(key), residuals.keys),), (residuals.keys,),
                  smem=residuals.keys_smem)


def _paired_walk(paired: "mosaic.Turns | None", walk: Callable[[], tuple]) -> tuple:
    if paired is None:
        return walk()
    paired.start()
    walked = walk()
    paired.end()
    return walked


def _value_reads(program: _Program, family: mosaic.Family, query_dtype, views: dict, turn, *,
                 codes: "_Codes | None", value_width: int, interpret: bool) -> tuple:
    ref = views["values" if "values" in views else "keys"][0]
    stream_dtype = (ref[0] if isinstance(ref, rings.Pieces) else ref).dtype
    value_dtype = query_dtype if codes is not None else stream_dtype

    def dot(lhs: jax.Array, rhs) -> jax.Array:
        if isinstance(rhs, operands.Parts):
            return _parted_products(family, None, None, lhs, rhs, interpret,
                                    shape=(lhs.shape[0], rhs.shape[1]))
        return family.registers_product(lhs, rhs)

    return (value_dtype, functools.partial(_value_tile, program, (program.tiles.block_k, value_width),
                                           value_dtype, turn), dot)


def _consumer_walk(program: _Program, family: mosaic.Family, streams, walking, reach: tuple, counted, run, *,
                   interpret: bool) -> Callable:
    ahead = (program.tiles.block_q, program.tiles.block_k) if program.ahead else None
    lo, hi = reach

    def walk(step, start, shapes, initial=None, drain=None):
        segments = program.segmented(step, run, lo, hi)
        deferred = ("values",) if drain else ()

        def walked():
            if walking is not None:
                shifted = tuple((lambda index, *a, part=part, **kw: part(lo + index, *a, **kw),
                                 first - lo, last - lo) for part, first, last in segments)
                return walking(shifted, start, shapes, initial=initial, products=program.products,
                               deferred=deferred, drain=drain)
            return walk_held(family, streams, segments, start, shapes, interpret, first=counted,
                             initial=initial, products=program.products, deferred=deferred, drain=drain)

        return walked() if ahead is None else family.ahead_scoped(ahead, walked)

    return walk


def _started(program: _Program, spec: algebra.Forward, hooked: _Hooked, rows: tuple, value_width: int, *,
             training: bool) -> tuple[algebra.Partial, bool]:
    family, block_q = program.family, program.tiles.block_q
    # A role-placed walk's sums start empty in its issuer's memory (`Issuer.accumulated`), its initial state
    # valueless (sinks, its admission's): its walk starts from the state's rows, none merged past it.
    merged = hooked.initial is not None and not training and not family.places_on_role
    if hooked.initial is None or merged:
        return _empty(family, (block_q, value_width), scaled=spec.headroom), merged
    if family.places_on_role:
        m0, total0, _ = hooked.initial
        return algebra.resumed(spec, family.rows_of(m0.at[rows]), family.rows_of(total0.at[rows]),
                               family.zeros((block_q, value_width))), merged
    return _initial(family, spec, hooked, rows), merged


def _parted_products(family: mosaic.Family, acc, scale, weights: jax.Array, values: operands.Parts,
                     interpret: bool, *, shape: tuple[int, int] | None = None):
    count = len(values.refs)
    taken = set(product.terms(count, count))

    def pairs():
        for i, part in enumerate(product.bf16_parts(weights, count, saturating=0)):
            yield from ((part, values.refs[j]) for j in range(count) if (i, j) in taken)

    if acc is None:
        return issued_pairs(family, None, pairs(), interpret, shape=shape)
    if scale is not None:
        acc = family.rescaled_products(acc, scale, (), None, interpret)
    return issued_pairs(family, acc, pairs(), interpret)


def _accumulated(family: mosaic.Family, interpret: bool, *, product_scale: float = 1.0) -> Callable:
    def accumulate(acc, scale, parts, value):
        if product_scale != 1.0 and not isinstance(value, operands.Parts):
            if scale is not None:
                acc = family.rescaled_products(acc, scale, (), None, interpret)
            first = parts[0].value if isinstance(parts[0], product.Scaled) else parts[0]
            fresh = issued_into(family, None, parts, value, interpret,
                                shape=(first.shape[0], value.shape[-1]))
            return family.added_into(acc, fresh * jnp.float32(product_scale), interpret)
        count = sum(1 for part in parts if isinstance(part, product.Scaled)
                    and not isinstance(part.exponent, jax.Array))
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


def _largest(program: _Program, hooked: _Hooked, place: tuple, k_first, slots, converted=None, *,
             value_width: int) -> Callable[[], jax.Array]:
    family = program.family
    if hooked.magnitudes is not None:
        row, kv_head = place
        held = hooked.magnitudes
        return lambda: family.columns_of(held.at[row, kv_head, pl.ds(k_first, program.tiles.block_k)])
    if program.value_columns is not None:
        tile = slots["keys"].at[:, pl.ds(program.value_columns, value_width)]
    else:
        tile = slots["values"] if converted is None else converted
    if program.parts > 1:
        tile = tile.at[pl.ds(0, program.tiles.block_k)]

    def largest() -> jax.Array:
        values, axis = family.keys_read(tile)
        return algebra.magnitudes(values, axis=axis)

    return largest


def _magnitudes(value: jax.Array, parts: int) -> jax.Array:
    return jnp.swapaxes(algebra.magnitudes(product.joined(value, parts)), 1, 2)


def _trained(spec: algebra.Forward, family: mosaic.Family, start: algebra.Partial, known: algebra.Argmax,
             scored, values, reach, streams, first, *, largest, interpret: bool,
             placed: Sequence[mosaic.Product] = (), deferring: tuple | None = None
             ) -> tuple[algebra.Partial, tuple]:
    """Anchored training walk accumulating split sums in place; with `deferring` (its program, query and
    weights' dtype, `_Program.deferred`), its PV a step late under the next step's softmax
    (`_deferred_trained`)."""
    state, arg, own, others_total = algebra.anchored(spec, start, known)
    if deferring is not None and state.scale is None:
        return _deferred_trained(spec, family, state, arg, own, others_total, scored, reach, streams, first,
                                 deferring, interpret=interpret, placed=placed)
    held = () if state.scale is None else tuple(state.scale)

    def step(index, slots, carry, accumulators):
        total, own, others_total, *scale = carry
        k_first, coords, logits, products = scored(index, slots)
        accumulate = family.accumulating(mosaic.declared_into(placed, "sums"), slots,
                                         _accumulated(family, interpret,
                                                      product_scale=spec.units / spec.reach))
        keys = algebra.Keys(coords, logits, values(slots), family.registers_product, accumulate, products,
                            largest(k_first, slots) if spec.headroom else None)
        # The sums are the accumulator's, which the step takes the tile into (`Keys.accumulate`).
        walked = algebra.Partial(accumulators[0], state.m, total, algebra.Scale(*scale) if scale else None)
        walked, _, own, others_total = algebra.anchored_step(spec, (walked, arg, own, others_total), keys)
        kept = () if walked.scale is None else tuple(walked.scale)
        return (walked.total, own, others_total, *kept), (walked.acc,)

    (total, own, others_total, *scale), (acc,) = walk_held(
        family, streams, ((step, *reach),), (state.total, own, others_total, *held), (state.acc.shape,),
        interpret, first=first, initial=(state.acc,), products=placed)
    return (algebra.Partial(acc, state.m, total, algebra.Scale(*scale) if scale else None),
            (own, others_total, arg.key))


def _deferred_trained(spec: algebra.Forward, family: mosaic.Family, state: algebra.Partial,
                      arg: algebra.Argmax, own, others_total, scored, reach, streams, first, deferring: tuple,
                      *, interpret: bool, placed: Sequence[mosaic.Product]) -> tuple[algebra.Partial, tuple]:
    """An anchored training walk deferring its PV a step (FlashAttention 3's intra-warpgroup overlap, as
    `_deferred_step` defers an inference walk's): each step issues its logits beside the step before's other
    keys' weighted values, from the weights it carried and `Slots.previous`'s values, its softmax at the known
    maximum under that product, and carries its own other keys' narrowed weights to the next step; the last
    step's are the drain's. Its sums take no factor (the maximum is known before the walk), so each step
    retires its product alone. With `pingpong` (`mosaic.Turns`), both products issue in one turn so its
    partner's softmax overlaps them."""
    program, q, dtype, pingpong = deferring
    tiles = program.tiles
    tile = (tiles.block_q, tiles.block_k)

    def step(index, slots, carry, accumulators):
        total, own, others_total, weights = carry
        (acc,) = accumulators
        deferred = _deferred_scored(family, scored, q, index, slots, tile, acc, weights, pingpong)
        keys = algebra.Keys(deferred.coords, deferred.logits, deferred.values, family.registers_product,
                            _deferred_accumulate(family, deferred.taken, interpret, rescales=False),
                            deferred.products, None)
        walked = algebra.Partial(deferred.sums, state.m, total, None)
        walked, _, own, others_total = algebra.anchored_step(spec, (walked, arg, own, others_total), keys)
        (weighed,) = deferred.taken
        return (walked.total, own, others_total, weighed), (walked.acc,)

    def deferred_walk():
        # A deferring program declares no products ahead (`_program_of`): its walk scopes none.
        carried = (state.total, own, others_total, family.full(tile, 0.0, dtype))
        (total, rest, others, _), (acc,) = walk_held(
            family, streams, ((step, *reach),), carried, (state.acc.shape,), interpret, first=first,
            initial=(state.acc,), products=placed, deferred=("values",), drain=_deferred_drain(family))
        return algebra.Partial(acc, state.m, total), (rest, others, arg.key)

    def unwalked():
        return algebra.Partial(state.acc, state.m, state.total), (own, others_total, arg.key)

    lo, hi = reach
    # An empty walk owns no previous value slot to drain: its anchored state as it is (`_consumer`'s).
    return jax.lax.cond(lo < hi, deferred_walk, unwalked)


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
    lo, hi, whole, _, tile = program.reach(first, spans, place[0])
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
    arg, _ = family.walk_own(
        streams, views, (lo, hi), streamed, consumer,
        lambda streams, lo, hi, counted: family.walk(streams, ((step, lo, hi),), start, (), interpret,
                                                     first=counted, products=program.products),
        between=lambda: (turn(), turn()))
    pl.when(consumer == 0)(turn)
    family.stored((family.as_row(arg.peak),), (stored()[0],), smem=row_smem)
    family.stored((family.as_row(arg.key),), (stored()[1],), smem=keys_smem)
