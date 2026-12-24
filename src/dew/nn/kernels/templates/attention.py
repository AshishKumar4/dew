"""Attention template core: visibility (`KeySpans`), tile maps (`BlockMap`), hooks (`Hooks`),
reference arithmetic (`reference`), padding (`padded_call`), and backward dispatch (`gradients`)."""

import dataclasses
import enum
import functools
import math
import operator
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple, Protocol, overload, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike
from numpy.lib.array_utils import normalize_axis_tuple

from dew._hashing import fmix32
from dew.nn.aligned import aligned_sum
from dew.nn.derivatives import Realization, Statement, bind, straight_through
from dew.nn.float_bits import binade_of, raised_exactly
from dew.nn.kernels import generation
from dew.nn.kernels.templates import band, scaled_contraction
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.hooks import NO_HOOK, FieldHook, Hook, Side
from dew.nn.kernels.templates.narrowing import narrowing_settled
from dew.nn.nested import nested
from dew.nn.precision import (
    EXACT_FLOAT32,
    at_least_fp32,
    broadcast_summed,
    float32_einsum,
    lowered_divide,
    power2,
    two_sum,
)
from dew.nn.sharding import row_shards, rows_spec

DTYPES = (jnp.float32, jnp.bfloat16, jnp.float16)
WARPS = 4
ROWS = 32
BLOCK = WARPS * ROWS


def on_gpu() -> bool:
    return generation.cuda_at_least(8, 0)


DROPS_NOT = ("the template's GPU mainloops draw probability dropout over 16-bit operands alone (the Mosaic "
             "dropping walk's, forward and backward; the Triton mainloop takes none): a dropping fp32 call "
             "there would run the plain-JAX mainloop, so the selector leaves it to the reference path")


def drops(dtype) -> bool:
    """Whether the route's own mainloop draws dropout over `dtype` (all off-GPU; 16-bit on GPU)."""
    return not on_gpu() or jnp.dtype(dtype).itemsize == 2


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class KeySpans:
    """Per-query key visibility intervals `[start, end)` (`[B, Q]` or `[B, Q, R]`), optional document IDs,
    static `keys` count and `form` ('full', 'causal', 'spans'), `per_span` grouping, and `excluded` flag;
    `bits`, a call whose keys come packed (`dew.nn.attention_masks.KeyBits`), its words `[B, W, Q]` within
    each query's interval already, which every walk reads in place of runs; `lengths`, a call whose key
    lengths alone bound its keys (a decode step's over its cache), those lengths `[B]` as given, every
    query's interval `[0, min(keys, length))`, which `start` and `end` state formed: a walk reading its
    bounds by position takes them whole (`attention_mosaic._forward_call`), so no XLA op forms them."""

    start: jax.Array
    end: jax.Array
    query_ids: jax.Array | None
    key_ids: jax.Array | None
    keys: int = dataclasses.field(metadata={"static": True})
    form: str = dataclasses.field(default="spans", metadata={"static": True})
    per_span: int = dataclasses.field(default=1, metadata={"static": True})
    excluded: bool = dataclasses.field(default=True, metadata={"static": True})
    bits: jax.Array | None = None
    lengths: jax.Array | None = None

    def per_query(self) -> "KeySpans":
        if self.per_span == 1:
            return self
        start, end = (jnp.repeat(bound, self.per_span, axis=1) for bound in (self.start, self.end))
        return dataclasses.replace(self, start=start, end=end, per_span=1)


def within(keys: jax.Array, start: jax.Array, end: jax.Array,
           ids: tuple[jax.Array, jax.Array] | None = None) -> jax.Array:
    """Visibility predicate for `keys` against `[start, end)` (or multi-run union) and document `ids`."""
    if start.ndim > keys.ndim:
        def sees(i):
            return (keys >= start[..., i]) & (keys < end[..., i])

        seen = jax.lax.fori_loop(1, start.shape[-1], lambda i, mask: mask | sees(i), sees(0))
    else:
        seen = (keys >= start) & (keys < end)
    return seen if ids is None else seen & (ids[0] == ids[1])


def dense(spans: KeySpans, columns: jax.Array | None = None) -> jax.Array:
    """Dense `[B, Q, K]` visibility mask for `spans` (or selected `columns`), each row by its own
    (`row_shards`)."""
    return row_shards(_dense, spans) if columns is None else row_shards(_dense, spans, whole=(columns,))


def _dense(spans: KeySpans, columns: jax.Array | None = None) -> jax.Array:
    spans = spans.per_query()
    every = columns is None
    if not every and not spans.keys:
        return jnp.zeros((*spans.start.shape[:2], columns.shape[0]), bool)
    columns = jnp.arange(spans.keys) if every else columns
    keys = columns[None, None, :]
    key_ids = (spans.key_ids if every or spans.key_ids is None
               else spans.key_ids[:, jnp.minimum(columns, spans.keys - 1)])
    ids = (None if spans.query_ids is None or key_ids is None
           else (spans.query_ids[:, :, None], key_ids[:, None, :]))
    # A run axis stays last (`within`), the keys' axis beside the queries'.
    start, end = ((spans.start[:, :, None, :], spans.end[:, :, None, :]) if spans.start.ndim == 3
                  else (spans.start[:, :, None], spans.end[:, :, None]))
    visible = within(keys, start, end, ids)
    if spans.bits is not None:
        visible = visible & unpacked(spans.bits, columns)
    return visible if every else visible & (keys < spans.keys)


def unpacked(bits: jax.Array, columns: jax.Array) -> jax.Array:
    """Packed keys' bits `[B, W, Q]` (`KeyBits`' words) at the keys `columns` `[C]`, `[B, Q, C]` bool: each
    key's word's bit, a key past the words none."""
    words = bits.shape[1]
    held = jnp.take(bits, jnp.clip(columns // 32, 0, words - 1), axis=1)  # [B, C, Q]
    seen = (jax.lax.shift_right_logical(held, (columns % 32).astype(bits.dtype)[None, :, None]) & 1) != 0
    return jnp.swapaxes(seen & (columns < 32 * words)[None, :, None], 1, 2)


def clipped_bits(words: jax.Array, start: jax.Array, end: jax.Array, valid: jax.Array | None = None
                 ) -> jax.Array:
    """Packed keys' bits `words` `[B, W, Q]` (`KeyBits`) each query's within its interval `[start, end)`
    `[B, Q]` alone, one pass over the words: word w keeps its bits from `start - 32 w` to `end - 32 w`,
    clamped to the word, a shift by 32 clearing all; and the keys `valid` `[B, K]` marks alone where
    given, each word's keys' validity packed as its bits are."""
    first = 32 * jnp.arange(words.shape[1], dtype=jnp.int32)[None, :, None]
    low, high = (jnp.clip(bound[:, None, :] - first, 0, 32).astype(jnp.uint32) for bound in (start, end))
    every = np.uint32(0xFFFFFFFF)
    kept = jax.lax.shift_left(every, low) & ~jax.lax.shift_left(every, high)
    if valid is not None:
        batch, keys = valid.shape
        marked = jnp.pad(valid, ((0, 0), (0, 32 * words.shape[1] - keys))).reshape(batch, -1, 32)
        bit = jax.lax.shift_left(jnp.uint32(1), jnp.arange(32, dtype=jnp.uint32))
        # The bits of a word's keys are distinct powers of two: their sum is their or.
        kept = kept & jnp.sum(jnp.where(marked, bit, jnp.uint32(0)), axis=-1, dtype=jnp.uint32)[..., None]
    return jax.lax.bitcast_convert_type(jax.lax.bitcast_convert_type(words, jnp.uint32) & kept, jnp.int32)


def reads(spans: KeySpans) -> jax.Array:
    """Whether each query sees a key, `[B, Q]`: one of its intervals holds one, of its document where the
    call has ids, counted among that document's keys in index order however the documents lie (`_runs`),
    each row by its own (`row_shards`)."""
    return row_shards(_reads, spans)


def _reads(spans: KeySpans) -> jax.Array:
    spans = spans.per_query()
    if spans.bits is not None:
        # Its bits within each query's interval already (`clipped_bits`): any word holds one where no ids
        # narrow them further.
        if spans.query_ids is None or spans.key_ids is None:
            return jnp.any(spans.bits != 0, axis=1)
        return jnp.any(_dense(spans), axis=-1)
    start, end = spans.start, spans.end
    runs = start.ndim == 3
    if spans.query_ids is None or spans.key_ids is None:
        held = end > start
        return jnp.any(held, axis=-1) if runs else held
    batch, queries = start.shape[:2]
    order, lo, hi = _runs(spans.query_ids, spans.key_ids, batch, queries, spans.keys)
    if runs:
        count = start.shape[2]
        lo, hi = (jnp.repeat(bound, count, axis=1) for bound in (lo, hi))
        start, end = start.reshape(batch, -1), end.reshape(batch, -1)
    held = _searched(order, lo, hi, end, "left") > _searched(order, lo, hi, start, "left")
    return jnp.any(held.reshape(batch, queries, -1), axis=-1) if runs else held


def _runs(query_ids: jax.Array | None, key_ids: jax.Array | None, batch: int, queries: int,
          keys: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Each row's key indices in document order `[B, K]`, and where each query's document runs in it,
    `[lo, hi)` `[B, Q]` int32: a stable sort of the keys' ids (in any order), so a document's keys keep
    their index order; without ids, every key in index order, one run."""
    if key_ids is None:
        order = jnp.broadcast_to(jnp.arange(keys, dtype=jnp.int32)[None, :], (batch, keys))
        return order, jnp.zeros((batch, queries), jnp.int32), jnp.full((batch, queries), keys, jnp.int32)

    order = jnp.argsort(key_ids, axis=1, stable=True)
    ordered = jnp.take_along_axis(key_ids, order, axis=1)

    def searches(*, launched: bool):
        # Unrolled binary search into one fused elementwise kernel where loop trips are GPU launches
        # (`generation.by_trips`, avoiding CUB sort + scatter command-buffer breaks on every layer,
        # row 15740); `method="sort"` elsewhere so XLA:CPU avoids chaining unrolled gathers into
        # `_searched` (tests/test_kv_cache.py's greedy decodes).
        method = "scan_unrolled" if launched else "sort"

        def row(keys_sorted, wanted):
            return (jnp.searchsorted(keys_sorted, wanted, side="left", method=method).astype(jnp.int32),
                    jnp.searchsorted(keys_sorted, wanted, side="right", method=method).astype(jnp.int32))

        return lambda: jax.vmap(row)(ordered, query_ids)

    lo, hi = generation.by_trips(searches)
    return order.astype(jnp.int32), lo, hi


def _indexed(order: jax.Array, at: jax.Array, fill: int) -> jax.Array:
    """`order[b, at[b, q]]` `[B, Q]`, `fill` where `order` has no entries."""
    if order.shape[1] == 0:
        return jnp.full(at.shape, fill, jnp.int32)
    return jnp.take_along_axis(order, jnp.clip(at, 0, order.shape[1] - 1), axis=1)


def _searched(values: jax.Array, lo: jax.Array, hi: jax.Array, wanted: jax.Array, side: str) -> jax.Array:
    """`jnp.searchsorted` of each query's `wanted` `[B, Q]` within its own run `[lo, hi)` of `values`
    `[B, K]`, ascending there: the first position whose value is not below it (`side='left'`) or above
    it (`'right'`), `hi` where none."""
    def step(_, bounds):
        low, high = bounds
        middle = low + (high - low) // 2
        value = _indexed(values, middle, 0)
        right = (value < wanted) if side == "left" else (value <= wanted)
        live = low < high
        return jnp.where(live & right, middle + 1, low), jnp.where(live & ~right, middle, high)

    steps = max(values.shape[1], 1).bit_length()

    def search(*, launched: bool) -> Callable[[], jax.Array]:
        return lambda: jax.lax.fori_loop(0, steps, step, (lo, hi), unroll=launched)[0]

    # Unrolled into one program where a loop's trips are launches of their own (`generation.by_trips`, a
    # GPU's: `dew.nn.documents._searched`), a loop elsewhere: unrolled on a CPU, its steps' shared selects and
    # shifts sent XLA:CPU's LLVM loop vectorizer into a recursion exponential in them (VPlan's
    # `onlyFirstLaneUsed`, a walk of each value's users with no visited set; LLVM 7a1922aff makes it a
    # worklist, past stock jaxlib's LLVM), its compile of a prefix run's step unfinished past 900 s (rolled
    # there, 80 s).
    return generation.by_trips(search)


def spans(queries: int, keys: int, batch: int, *, causal: bool = False, sliding_window: int | None = None,
          chunk: int | None = None, positions: tuple[jax.Array, jax.Array] | None = None, segment_ids=None,
          lengths: jax.Array | None = None, starts: jax.Array | None = None,
          block_groups: jax.Array | None = None, image_groups: jax.Array | None = None,
          valid: jax.Array | None = None, runs=None,
          slots: jax.Array | None = None) -> KeySpans:
    """Build `KeySpans` from attention visibility parameters (causality, window, chunks, documents,
    lengths/starts, block/image groups, key validity, explicit runs or their packed bits (`KeyBits`), and
    cache slots)."""
    from dew.nn.attention_masks import KeyBits
    from dew.nn.documents import CrossDocuments, aligned_places, document_ids
    from dew.nn.visibility import chunk_of, window_sides

    packed = isinstance(runs, KeyBits)
    if packed and (chunk is not None or (sliding_window is not None and positions is not None)
                   or block_groups is not None or image_groups is not None):
        raise ValueError("a call's keys given as bits (`KeyBits`) take no chunk, window over places or block "
                         "and image groups, whose narrowings read each run of keys")

    index = jnp.broadcast_to(jnp.arange(queries, dtype=jnp.int32)[None, :], (batch, queries))
    place = index
    start = jnp.zeros((batch, queries), jnp.int32)
    end = jnp.full((batch, queries), keys, jnp.int32)
    # Each query's document's first key and one past its last, which bound a block's keys; 0 for padding.
    floor, bound = start, end
    query_ids, key_ids = (None, None) if segment_ids is None else document_ids(segment_ids)
    order, run_lo, run_hi = _runs(query_ids, key_ids, batch, queries, keys)
    present = run_hi > run_lo
    if segment_ids is not None:
        # A document's first and last keys in document order are its smallest and largest key index.
        first = jnp.where(present, _indexed(order, run_lo, 0), 0)
        last = jnp.where(present, _indexed(order, run_hi - 1, -1) + 1, 0)
        padding = query_ids == 0
        start = jnp.where(padding, 0, jnp.maximum(start, first))
        end = jnp.where(padding, 0, jnp.minimum(end, last))
        floor, bound = start, end
        if isinstance(segment_ids, CrossDocuments) and (causal or sliding_window is not None) and keys > 0:
            # A cross call's query sits at its rank among its document's keys, counted from the
            # document's first key (`cross_document_mask`).
            place = first + aligned_places(segment_ids).astype(jnp.int32)
    if slots is not None:
        place = jnp.broadcast_to(jnp.asarray(slots, jnp.int32), (batch, queries))
        end = jnp.where(place < 0, 0, end)
        start = jnp.where(place < 0, 0, start)
    if causal:
        end = jnp.minimum(end, place + 1)
    # The query's own key, which its block holds: a query placed before its document's keys has none.
    own = (place >= start) & (place < keys)
    if sliding_window is not None and positions is not None and runs is None:
        # The query's document's keys within the window's places run together in document order, since
        # their places never decrease along it, and their first and last key indices bound the span.
        before, after = window_sides(causal, sliding_window)
        query_places, key_places = widened_places(positions)
        ordered = _least_after(jnp.take_along_axis(key_places, order, axis=1),
                               None if key_ids is None else jnp.take_along_axis(key_ids, order, axis=1))
        start, end = _narrowed(start, end, order, run_lo, run_hi, ordered,
                               moved_places(query_places, -before), moved_places(query_places, after))
    elif sliding_window is not None and positions is None:
        # No two places of the call lie further apart than its queries and keys, so a wider window
        # keeps what that one does, and its bounds stay within int32.
        before, after = window_sides(causal, min(sliding_window, queries + keys + 1))
        start = jnp.maximum(start, place - before)
        end = jnp.minimum(end, place + after + 1)
    if causal and keys > 0:
        start, end = _grouped(start, end, place, own, (floor, bound), block_groups, image_groups)
    # Each narrowing by places a run takes alone: its keys' values in index order, never decreasing within a
    # run, and each query's least and greatest it keeps (`_within_runs`).
    by_places = []
    if chunk is not None:
        # Without places a chunk counts a query by its own key's index (`slots`, a cross call's aligned
        # place, else its own index).
        query_places, key_places = (
            (place, jnp.broadcast_to(jnp.arange(keys, dtype=jnp.int32)[None, :], (batch, keys)))
            if positions is None else positions)
        wanted = chunk_of(query_places, chunk)
        by_places.append((chunk_of(key_places, chunk), wanted, wanted))
        if runs is None:
            # The query's document's keys of its chunk run together in document order, since their places
            # never decrease along it, and their first and last key indices bound the span.
            numbers = jnp.take_along_axis(by_places[-1][0], order, axis=1)
            start, end = _narrowed(start, end, order, run_lo, run_hi, numbers, wanted, wanted)
    if runs is not None and not packed:
        sides = None if sliding_window is None or positions is None else window_sides(causal, sliding_window)
        start, end = _read_runs(jnp.asarray(runs, jnp.int32), start, end, keys,
                                (by_places, sides, positions), (place, own, block_groups))
    # The call's hard bounds last, once, on every path: a block widens a query's keys past its causal and
    # window bounds alone (`_grouped`, `_whole_blocks`), never past its row's lengths or starts.
    if lengths is not None:
        end = jnp.minimum(end, lengths.astype(jnp.int32).reshape(-1, *(1,) * (end.ndim - 1)))
    if starts is not None:
        start = jnp.maximum(start, starts.astype(jnp.int32).reshape(-1, *(1,) * (start.ndim - 1)))
    blocks = True if causal and (block_groups is not None or image_groups is not None) else None
    others = (sliding_window, chunk, segment_ids, starts, blocks, valid, runs, slots)
    form = ("spans" if lengths is not None or any(narrowing is not None for narrowing in others)
            else "causal" if causal else "full")
    if valid is not None:
        query_ids, key_ids = _valid_ids(query_ids, key_ids, jnp.asarray(valid, bool), batch, queries)
    # Packed keys' bits hold the call's key validity themselves (`clipped_bits`); bounded ones hold every
    # bound but given lengths and starts already (`KeyBits.bounded`).
    marked = None if valid is None else jnp.broadcast_to(jnp.asarray(valid, bool), (batch, keys))
    bits = None
    if packed:
        held = runs.bounded and lengths is None and starts is None
        bits = runs.words if held else clipped_bits(runs.words, start, end, marked)
    if packed and (runs.documented or segment_ids is None):
        # Bits holding the call's documents (`KeyBits.documented`), or a call of none: the walks read no
        # ids beside them, a padding query's interval already empty.
        query_ids = key_ids = None
    # The call's lengths as given where they alone bound its keys, its intervals `[0, min(keys, length))`.
    alone = (lengths is not None and not causal and all(x is None for x in others)
             and positions is None and block_groups is None and image_groups is None)
    given = jnp.asarray(lengths, jnp.int32).reshape(-1) if alone else None
    return _by_row(KeySpans(start, end, query_ids, key_ids, keys, form, bits=bits, lengths=given), causal,
                   sliding_window, chunk, segment_ids, valid, runs, slots)


def _by_row(spans: KeySpans, causal: bool, *narrowings) -> KeySpans:
    """`spans` one interval a row (`KeySpans.per_span` its queries) where lengths and starts alone bound a
    call's keys, every query's alike, which a program reads by position, so no block map is formed over its
    queries (a grouped decode step's packed heads, `dew.nn.decode_geometry.grouped_query`); else as they
    are. `narrowings` are the call's others: a window, a chunk, documents, validity, runs and slots."""
    queries = spans.start.shape[1]
    if spans.form != "spans" or queries <= 1 or causal or any(x is not None for x in narrowings):
        return spans
    return dataclasses.replace(spans, start=spans.start[:, :1], end=spans.end[:, :1], query_ids=None,
                               key_ids=None, per_span=queries)


def _grouped(start: jax.Array, end: jax.Array, place: jax.Array, own: jax.Array,
             document: tuple[jax.Array, jax.Array] | None, block_groups, image_groups=None, *,
             runs: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """Widen `[start, end)` by `block_groups` (both ends) and `image_groups` (end only) for each query whose
    own key (`own`, at `place`) lies in a group, clamped to `document` (`(floor, bound)`) or, when `runs`
    `[B, Q, R, 2]` is given, to the run holding `place`."""
    from dew.nn.visibility import block_ends, block_starts

    if runs is not None:
        floor, bound = runs[..., 0], runs[..., 1]
        single = start.ndim == 2
        if single:
            start, end = start[..., None], end[..., None]
    else:
        assert document is not None
        floor, bound = document
        single = False
    for groups, from_start in ((block_groups, True), (image_groups, False)):
        if groups is None:
            continue
        groups = jnp.asarray(groups)
        at = jnp.clip(place, 0, groups.shape[1] - 1)
        inside = own & (jnp.take_along_axis(groups, at, axis=1) >= 0)
        ends = jnp.take_along_axis(block_ends(groups), at, axis=1)
        if runs is not None:
            inside = (floor <= place[..., None]) & (place[..., None] < bound) & inside[..., None]
            ends = ends[..., None]
        end = jnp.where(inside, jnp.maximum(end, jnp.minimum(ends, bound)), end)
        if from_start:
            begins = jnp.take_along_axis(block_starts(groups), at, axis=1)
            if runs is not None:
                begins = begins[..., None]
            start = jnp.where(inside, jnp.minimum(start, jnp.maximum(begins, floor)), start)
    return (start[..., 0], end[..., 0]) if single else (start, end)


def _read_runs(runs: jax.Array, start: jax.Array, end: jax.Array, keys: int, narrowings: tuple,
               blocks: tuple) -> tuple[jax.Array, jax.Array]:
    """`spans`' intervals over its key `runs` (`_within_runs`), each narrowed by places (`narrowings`, the
    spans' `by_places` and a window's sides over the call's `positions`, None for none), then the block
    holding each query's own key whole within its run (`blocks`, `(place, own, block_groups)`,
    `_grouped`) where the call has block groups. No run a query (R = 0, a selection of nothing) is one
    empty run `[0, 0)`, no key, so every path reads one representation of it and no reduction over runs
    (`block_map`'s, the reference's) is over an empty axis."""
    if runs.shape[-2] == 0:
        runs = jnp.zeros((*runs.shape[:-2], 1, 2), runs.dtype)
    by_places, windowed, positions = narrowings
    if windowed is not None:
        before, after = windowed
        query_places, key_places = widened_places(positions)
        by_places = [*by_places, (key_places, moved_places(query_places, -before),
                                  moved_places(query_places, after))]
    start, end = _within_runs(runs, start, end, keys, by_places)
    place, own, block_groups = blocks
    if block_groups is None:
        return start, end
    return _grouped(start, end, place, own, None, block_groups, runs=jnp.clip(runs, 0, keys))


def _narrowed(start: jax.Array, end: jax.Array, order: jax.Array, run_lo: jax.Array, run_hi: jax.Array,
              values: jax.Array, low: jax.Array, high: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Each query's `[start, end)` narrowed to its document's keys whose `values` (`[B, K]` in document
    order, `order`, never decreasing along a document's run `[run_lo, run_hi)`) lie in `[low, high]`: they
    run together, and their first and last key indices bound the span, which is empty where none do. The
    first key at or above `low` bounds the start whether or not any lies within, so a key a block or image
    later adds past the end stays within the lower bound (past every key where none lies at or above it)."""
    inside_lo = _searched(values, run_lo, run_hi, low, "left")
    inside_hi = _searched(values, run_lo, run_hi, high, "right")
    held = inside_hi > inside_lo
    return (jnp.maximum(start, jnp.where(inside_lo < run_hi, _indexed(order, inside_lo, 0), values.shape[1])),
            jnp.where(held, jnp.minimum(end, _indexed(order, inside_hi - 1, -1) + 1), 0))


def _within_runs(runs: jax.Array, start: jax.Array, end: jax.Array, keys: int,
                 by_places: list[tuple[jax.Array, jax.Array, jax.Array]]) -> tuple[jax.Array, jax.Array]:
    """Each query's `runs` `[B, Q, R, 2]` within its interval `[start, end)` `[B, Q]`, `[B, Q, R]` each (one
    run a query `[B, Q]`, the one interval every mainloop walks), and each run's keys within each narrowing
    by places (`by_places`: its keys' values `[B, K]`, a window's places or a chunk's numbers, and each
    query's least and greatest it keeps `[B, Q]`), searched in the run alone, along which a run's places
    never decrease where the call's may restart between runs."""
    lo = jnp.maximum(jnp.clip(runs[..., 0], 0, keys), start[..., None])
    hi = jnp.maximum(jnp.minimum(jnp.clip(runs[..., 1], 0, keys), end[..., None]), lo)
    batch, _, count = lo.shape
    for values, least, greatest in by_places:
        flat_lo, flat_hi = lo.reshape(batch, -1), hi.reshape(batch, -1)
        first = _searched(values, flat_lo, flat_hi, jnp.repeat(least, count, axis=1), "left")
        last = _searched(values, flat_lo, flat_hi, jnp.repeat(greatest, count, axis=1), "right")
        lo, hi = first.reshape(lo.shape), jnp.maximum(last, first).reshape(hi.shape)
    return (lo[..., 0], hi[..., 0]) if count == 1 else (lo, hi)


def _valid_ids(query_ids: jax.Array | None, key_ids: jax.Array | None, valid: jax.Array, batch: int,
               queries: int) -> tuple[jax.Array, jax.Array]:
    """The queries' and keys' ids that hide the keys `valid` `[B, K]` does not mark: a key's own id where it
    is valid, else 0, which no query matches; without documents every query and valid key 1."""
    if query_ids is None or key_ids is None:
        return jnp.ones((batch, queries), jnp.int32), valid.astype(jnp.int32)
    return query_ids, jnp.where(valid, key_ids, jnp.zeros((), key_ids.dtype))


def _least_after(places: jax.Array, ids: jax.Array | None) -> jax.Array:
    """Each of `places` `[B, K]`, in document order, as the least place at or after it in its document's run
    of equal `ids` (the whole row without them): the places themselves where they never decrease along a
    document, and never decreasing however a padding slot was placed."""
    if places.shape[1] == 0:
        return places
    # A run's last key, where the reversed scan starts again.
    rows, keys = places.shape
    changes = jnp.zeros((rows, keys - 1), bool) if ids is None else ids[:, 1:] != ids[:, :-1]
    ends = jnp.concatenate([changes, jnp.ones((rows, 1), bool)], axis=1)

    def least(left, right):
        return jnp.where(right[1], right[0], jnp.minimum(left[0], right[0])), left[1] | right[1]

    return jax.lax.associative_scan(least, (places, ends), reverse=True, axis=1)[0]


def widened_places(positions: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    """The queries' and keys' places in one integer dtype that holds both, in which a window's bounds move
    (`moved_places`): a bound past the narrower one's range is still a place the other may hold. A signed
    and an unsigned dtype that no enabled integer dtype holds both of (int64 beside uint64; int32 beside
    uint32 without x64), whose promotion would leave integers or narrow one, are refused for one dtype."""
    query_places, key_places = (jnp.asarray(places) for places in positions)
    ranges = [jnp.iinfo(places.dtype) for places in (query_places, key_places)]
    least, largest = min(int(bounds.min) for bounds in ranges), max(int(bounds.max) for bounds in ranges)
    for wide in map(jnp.dtype, ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64")):
        holds = jnp.iinfo(wide)
        enabled = jax.dtypes.canonicalize_dtype(wide) == wide
        if enabled and int(holds.min) <= least and largest <= int(holds.max):
            return query_places.astype(wide), key_places.astype(wide)
    raise ValueError(f"query places of {query_places.dtype} and key places of {key_places.dtype} share no "
                     "integer dtype that holds both: pass them in one")


def moved_places(places: jax.Array, by: int) -> jax.Array:
    """`places` moved by `by`, exactly, in their own integer dtype, held at its least and largest rather
    than wrapping: a window's bound past either end of the dtype keeps every place on that side. The move
    runs on the places' distances from the dtype's least, unsigned, which hold any shift a window makes."""
    limits = jnp.iinfo(places.dtype)
    span = int(limits.max) - int(limits.min)
    if by == 0:
        return places
    if abs(by) > span:
        return jnp.full(places.shape, limits.min if by < 0 else limits.max, places.dtype)
    word = jnp.dtype(f"uint{8 * places.dtype.itemsize}")

    def unsigned(value: int) -> jax.Array:
        return jnp.asarray(value, word)

    flip = unsigned(-int(limits.min))
    # A signed place's distance from the least is its two's complement word with the sign bit flipped.
    distance = jax.lax.bitcast_convert_type(places, word) ^ flip
    if by < 0:
        moved = jnp.where(distance < unsigned(-by), unsigned(0), distance - unsigned(-by))
    else:
        moved = jnp.where(distance > unsigned(span - by), unsigned(span), distance + unsigned(by))
    return jax.lax.bitcast_convert_type(moved ^ flip, places.dtype)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class BlockMap:
    """The tiles a launch over `block_q` queries by `block_k` keys visits, both directions, from one
    `KeySpans`: query block i reads key blocks `[lo[b, i], hi[b, i])`, of which `[full_lo, full_hi)` are
    visible in every entry for its every query (the kernel skips the predicate there, where the ids
    agree: `query_doc[b, i] == key_doc[b, j] != 0`, or the call has none); key block j is read by query
    blocks `[q_lo[b, j], q_hi[b, j])`, each of which still checks `lo <= j < hi`. Every visible entry lies
    in a visited tile; a visited tile may hold none (an envelope over a block's spans). Over runs
    (`KeySpans`), query block i reads the union of its runs' tile envelopes, `ranges[b, i]` `[R, 2]`
    sorted, disjoint and nonempty first, `(0, 0)` after, which `[lo, hi)` envelops; `[full_lo, full_hi)`
    are the widest run's tiles every query of the block sees whole. A key block is read where some range
    holds it."""

    lo: jax.Array
    hi: jax.Array
    full_lo: jax.Array
    full_hi: jax.Array
    q_lo: jax.Array
    q_hi: jax.Array
    query_doc: jax.Array | None
    key_doc: jax.Array | None
    block_q: int = dataclasses.field(metadata={"static": True})
    block_k: int = dataclasses.field(metadata={"static": True})
    ranges: jax.Array | None = None


def _blocked(values: jax.Array, block: int, fill) -> jax.Array:
    """`values` `[B, N, ...]` padded with `fill` to whole blocks, `[B, N // block, block, ...]`."""
    pad = -values.shape[1] % block
    widths = ((0, 0), (0, pad), *((0, 0),) * (values.ndim - 2))
    padded = jnp.pad(values, widths, constant_values=fill)
    return padded.reshape(values.shape[0], -1, block, *values.shape[2:])


def _uniform_doc(ids: jax.Array | None, block: int) -> jax.Array | None:
    """Each block's document id where all its entries carry that one, else 0, the padding id, which no
    whole tile carries; a block running past the ids is padded with it."""
    if ids is None:
        return None
    blocks = _blocked(ids, block, 0)
    first = blocks[..., :1]
    return jnp.where(jnp.all(blocks == first, axis=-1), first[..., 0], 0)


def key_tiles(form: str, first_query, block_q: int, block_k: int, keys: int, *,
              minimum: Callable = jnp.minimum, div: Callable = jax.lax.div) -> tuple:
    """The key tiles `[lo, hi)` a query block of `block_q` queries from `first_query` walks in a call of no
    spans, by its form (`attention_algebra.Forward.form`): under the causal one the tiles at or before its
    last query, else every tile of the `keys`, by `minimum` and `div` (a traced walk's; a price's integers'
    `min` and `operator.floordiv`, `attention_mosaic_program.walks`). A call of spans walks its
    `BlockMap`'s (`block_map`)."""
    tiles = -(-keys // block_k)
    if form == "causal":
        # Its queries' first place is no negative number: a truncating division rounds it up, as every
        # kernel language lowers.
        return 0, minimum(div(first_query + block_q + block_k - 1, block_k), tiles)
    return 0, tiles


def _block_map(spans: KeySpans, block_q: int, block_k: int) -> BlockMap:
    """The `BlockMap` of `spans` at `block_q` by `block_k` tiles. One interval a query is a call of one
    run: each run's tile envelope over a block's queries and its tiles every query of the block sees whole,
    the envelopes merged into their sorted union where a call has several (`_merged`), the widest run's
    whole tiles the block's, and each key block read by the query blocks some range of which holds it;
    each row by its own (`row_shards`). A call of packed keys (`KeySpans.bits`) reads its map off them
    (`bits_block_map`)."""
    if spans.bits is not None:
        return _bits_block_map(spans.bits, spans.query_ids, spans.key_ids, block_q, block_k, spans.keys)
    return row_shards(functools.partial(_row_block_map, block_q=block_q, block_k=block_k), spans)


def _row_block_map(spans: KeySpans, block_q: int, block_k: int) -> BlockMap:
    spans = spans.per_query()
    runs = spans.start.ndim == 3
    keys = spans.keys
    key_blocks = -(-keys // block_k)
    big = jnp.iinfo(jnp.int32).max
    start, end = (spans.start, spans.end) if runs else (spans.start[..., None], spans.end[..., None])
    start, end = _blocked(start, block_q, 0), _blocked(end, block_q, 0)
    nonempty = end > start
    # Every bound the map reads of a block's queries in one reduction, their maxima (a minimum as the maximum
    # of its negation), so the combined reduction avoids extra launches. Each run's first start and last end
    # of the queries reading it, whether any reads it and whether all do, and the block's latest start and
    # earliest end.
    read = nonempty.astype(jnp.int32)
    bounds = jnp.stack([jnp.where(nonempty, -start, -big), jnp.where(nonempty, end, 0), read, 1 - read,
                        start, -end], axis=-1)
    first, last, some, missed, latest, earliest = jnp.moveaxis(jnp.max(bounds, axis=2), -1, 0)
    held = some > 0
    # Each run's envelope over the block's queries, `(0, 0)` where none of them reads it.
    lo_r = jnp.where(held, -first // block_k, 0)
    hi_r = jnp.where(held, -(-last // block_k), 0)
    ranges = _merged(lo_r, hi_r, held, key_blocks) if runs else jnp.stack([lo_r, hi_r], axis=-1)
    lo = jnp.where(jnp.any(ranges[..., 1] > ranges[..., 0], axis=-1), ranges[..., 0, 0], 0)
    hi = jnp.max(ranges[..., 1], axis=-1)
    # A run's tile is whole where every query of the block sees all its keys through it: the block's latest
    # start and earliest end bound them, and a query that misses the run leaves none whole.
    whole_lo = -(-latest // block_k)
    whole_hi = jnp.minimum(-earliest, keys) // block_k
    whole = (missed == 0) & (whole_hi > whole_lo)
    widest = jnp.argmax(jnp.where(whole, whole_hi - whole_lo, -1), axis=-1)[..., None]
    some = jnp.any(whole, axis=-1)
    full_lo = jnp.where(some, jnp.take_along_axis(whole_lo, widest, axis=-1)[..., 0], lo)
    full_hi = jnp.where(some, jnp.take_along_axis(whole_hi, widest, axis=-1)[..., 0], full_lo)
    # The first and last query block reading each key block, those some range of which holds it.
    q_lo, q_hi = _readers(ranges, key_blocks)
    return BlockMap(lo, hi, full_lo, full_hi, q_lo, q_hi, _uniform_doc(spans.query_ids, block_q),
                    _uniform_doc(spans.key_ids, block_k), block_q, block_k, ranges if runs else None)


# A nested program (`dew.nn.nested.nested`): traced once per spans geometry and tile within a staged step, so
# every launch over equal spans shares one compiled map program.
block_map = nested(_block_map, static_argnames=("block_q", "block_k"))


def _key_bits(spans: KeySpans, words: int) -> jax.Array:
    """Each query's visible keys over its runs (`KeySpans` `[B, Q, R]`) as bits, `[B, words, Q]` int32: bit b
    of word w whether key `32 w + b` lies in one of its runs; what a walk reads a tile's words of where a run
    list outgrows its registers (`attention_mosaic_program.reads_bits`), the runs read once here rather than
    each step; each row by its own (`row_shards`). In word space, `O(B Q (R + words))`: the words a run
    covers whole from a difference over the words and its sum, then each run's first and last word's own
    bits added in by a bitwise-or scatter (`_ored`), runs that overlap or share a word alike."""
    return row_shards(functools.partial(_row_key_bits, words=words), spans)


_EVERY_BIT = np.uint32(0xFFFFFFFF)


def _row_key_bits(spans: KeySpans, words: int) -> jax.Array:
    spans = spans.per_query()
    start, end = (bound if bound.ndim == 3 else bound[..., None] for bound in (spans.start, spans.end))
    held = end > start
    start, last = jnp.maximum(start, 0), end - 1
    first_word, last_word = start >> 5, last >> 5
    # A run's first word from its start's bit on, its last word to its last key's bit, one word both.
    from_start = jnp.left_shift(_EVERY_BIT, (start & 31).astype(jnp.uint32))
    through_last = jnp.right_shift(_EVERY_BIT, (31 - (last & 31)).astype(jnp.uint32))
    alone = first_word == last_word
    first_bits = jnp.where(alone, from_start & through_last, from_start)
    # The words between a run's first and last whole: +1 past its first, -1 at its last (`words` none's).
    spanning = held & (last_word > first_word + 1)
    rows, queries = (jax.lax.broadcasted_iota(jnp.int32, start.shape, axis) for axis in (0, 1))
    edges = jnp.zeros((*start.shape[:2], words + 1), jnp.int32)
    edges = edges.at[rows, queries, jnp.where(spanning, first_word + 1, words)].add(1)
    edges = edges.at[rows, queries, jnp.where(spanning, last_word, words)].add(-1)
    whole = jnp.where(jnp.cumsum(edges, axis=-1)[..., :words] > 0, _EVERY_BIT, np.uint32(0))
    # Each run's first and last word's own bits, a run of none or one word's last none (past the words).
    at = jnp.stack([jnp.where(held, first_word, words), jnp.where(held & ~alone, last_word, words)])
    bits = _ored(whole, (jnp.broadcast_to(rows, at.shape), jnp.broadcast_to(queries, at.shape), at),
                 jnp.stack([first_bits, through_last]))
    return jax.lax.bitcast_convert_type(jnp.moveaxis(bits, 2, 1), jnp.int32)


def _ored(operand: jax.Array, places: tuple[jax.Array, ...], values: jax.Array) -> jax.Array:
    """`operand` with each of `values` or-ed in at its `places` (one index array an axis), those past its
    bounds dropped: XLA's scatter under a bitwise-or (`lax.scatter_p` with its update program), which no
    `.at[]` update states."""
    update = jax.make_jaxpr(jax.lax.bitwise_or)(np.uint32(0), np.uint32(0))
    indices = jnp.stack([jnp.ravel(place) for place in places], axis=-1)
    axes = tuple(range(len(places)))
    dimensions = jax.lax.ScatterDimensionNumbers(update_window_dims=(), inserted_window_dims=axes,
                                                 scatter_dims_to_operand_dims=axes)
    return jax.lax.scatter_p.bind(operand, indices, jnp.ravel(values), update_jaxpr=update.jaxpr,
                                  update_consts=tuple(update.consts), dimension_numbers=dimensions,
                                  indices_are_sorted=False, unique_indices=False,
                                  mode=jax.lax.GatherScatterMode.FILL_OR_DROP, out_sharding=None)


key_bits = nested(_key_bits, static_argnames=("words",))


def _bits_tiles(bits: jax.Array, block_k: int, keys: int) -> tuple[jax.Array, jax.Array]:
    """Each query's tiles of `block_k` keys over a call's `keys` key rows as its keys' bits (`key_bits`,
    `KeyBits`; `[B, W, Q]`) hold them, `[B, Q, Kb]`: whether it sees a key of the tile, and whether it sees
    every key; a tile of whole words read a word at a time, else key by key (`unpacked`), the words past the
    tiles none's."""
    rows, _, queries = bits.shape
    tiles = -(-keys // block_k)
    if block_k % 32 == 0:
        per = block_k // 32
        held = worded(bits, tiles * per).reshape(rows, tiles, per, queries)
        seen, whole = jnp.any(held != 0, axis=2), jnp.all(held == -1, axis=2)
    else:
        held = jnp.swapaxes(unpacked(bits, jnp.arange(tiles * block_k)), 1, 2)
        held = held.reshape(rows, tiles, block_k, queries)
        seen, whole = jnp.any(held, axis=2), jnp.all(held, axis=2)
    return jnp.moveaxis(seen, 1, 2), jnp.moveaxis(whole, 1, 2)


def key_words(keys: int) -> int:
    """The words holding `keys` keys' bits (`KeyBits`), 32 keys a word: their payload, which a caller keeping
    them counts (`qsa.qsa_bits`' `kept`), beside the word past them `bits_words` lays."""
    return -(-keys // 32)


def bits_words(keys: int) -> int:
    """The words of `keys` keys' bits (`KeyBits`) a call's walks read: each key's word (`key_words`) and one
    past, none set. A selection writing as many (`sparse_selection.selected_bits`) hands a call whose tiles
    end at its last key its bits with no pad between them and the kernel (`worded`)."""
    return key_words(keys) + 1


def worded(bits: jax.Array, words: int) -> jax.Array:
    """Packed keys' bits `[B, W, Q]` at `words` words: their first `words`, or past their own none set."""
    held = bits.shape[1]
    return bits[:, :words] if held >= words else jnp.pad(bits, ((0, 0), (0, words - held), (0, 0)))


def _first_and_past(held: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Over `held`'s last axis, the first place it holds and one past its last, `(0, 0)` where it holds
    none."""
    some = jnp.any(held, axis=-1)
    first = jnp.argmax(held, axis=-1).astype(jnp.int32)
    past = held.shape[-1] - jnp.argmax(held[..., ::-1], axis=-1).astype(jnp.int32)
    return jnp.where(some, first, 0), jnp.where(some, past, 0)


def _bits_block_map(bits: jax.Array, query_ids: jax.Array | None, key_ids: jax.Array | None, block_q: int,
                    block_k: int, keys: int) -> BlockMap:
    """The `BlockMap` of a call whose walks read its keys' bits (`key_bits`, `KeyBits`) at `block_q` by
    `block_k` tiles over its `keys` key rows, read off the bits rather than its runs (`block_map`'s
    envelopes, sorts and tree): a query block reads the key tiles some query of it sees a key of, `[lo, hi)`
    enveloping them, sees whole the longest stretch of tiles its every query sees every key of, and a key
    tile is read by the query blocks reading it; each row by its own (`row_shards`)."""
    blocks = row_shards(functools.partial(_row_bits_map, block_q=block_q, block_k=block_k, keys=keys), bits)
    return dataclasses.replace(blocks, query_doc=_uniform_doc(query_ids, block_q),
                               key_doc=_uniform_doc(key_ids, block_k))


def _row_bits_map(bits: jax.Array, block_q: int, block_k: int, keys: int) -> BlockMap:
    seen, whole = (_blocked(tiles, block_q, fill=False) for tiles in _bits_tiles(bits, block_k, keys))
    read, whole = jnp.any(seen, axis=2), jnp.all(whole, axis=2)  # [B, Qb, Kb]
    lo, hi = _first_and_past(read)
    # The longest stretch of whole tiles: at each tile the whole tiles since the last one not whole.
    counted = jnp.cumsum(whole, axis=-1, dtype=jnp.int32)
    stretch = counted - jax.lax.cummax(jnp.where(whole, 0, counted), axis=whole.ndim - 1)
    longest = jnp.max(stretch, axis=-1)
    full_hi = jnp.where(longest > 0, jnp.argmax(stretch, axis=-1).astype(jnp.int32) + 1, lo)
    full_lo = jnp.where(longest > 0, full_hi - longest, lo)
    q_lo, q_hi = _first_and_past(jnp.swapaxes(read, 1, 2))
    return BlockMap(lo, hi, full_lo, full_hi, q_lo, q_hi, None, None, block_q, block_k)


bits_block_map = nested(_bits_block_map, static_argnames=("block_q", "block_k", "keys"))


def _walk_table(read: jax.Array) -> tuple[jax.Array, jax.Array]:
    """The walk over the key tiles each query block reads (`read` `[B, Qb, Kb]`): each block's tiles in order,
    laid `[B, Qb * Kb]` (a step's tile at its block's first place and the step's index, none past its count),
    which a walk reads a step's tile off, and each block's count, `[B, Qb]`: a tile's share of the keys'
    bits it is read off (`bits_walk`), never a sparse call's whole (its ranges', `indexed_walk`)."""
    rows, blocks, tiles = read.shape
    count = jnp.sum(read, axis=-1, dtype=jnp.int32)
    step = jnp.where(read, jnp.cumsum(read, axis=-1, dtype=jnp.int32) - 1, tiles)
    row, block, tile = (jax.lax.broadcasted_iota(jnp.int32, read.shape, axis) for axis in range(3))
    table = jnp.zeros(read.shape, jnp.int32).at[row, block, step].set(tile, mode="drop")
    return table.reshape(rows, blocks * tiles), count


def _bits_walk(bits: jax.Array, pair: int, block_k: int, keys: int) -> tuple[jax.Array, jax.Array]:
    """A call of runs' walks over the key tiles its query blocks of `pair` queries read (`_walk_table`), off
    its keys' bits (`key_bits`, `KeyBits`) over its `keys` key rows; each row by its own (`row_shards`)."""
    return row_shards(functools.partial(_row_bits_walk, pair=pair, block_k=block_k, keys=keys), bits)


def _row_bits_walk(bits: jax.Array, pair: int, block_k: int, keys: int) -> tuple[jax.Array, jax.Array]:
    seen, _ = _bits_tiles(bits, block_k, keys)
    return _walk_table(jnp.any(_blocked(seen, pair, fill=False), axis=2))


bits_walk = nested(_bits_walk, static_argnames=("pair", "block_k", "keys"))


def _bits_readers(bits: jax.Array, block_q: int, block_k: int, keys: int, walked: int
                  ) -> tuple[jax.Array, jax.Array]:
    """The walk over the query tiles of `block_q` queries each program of a keys-first walk reads
    (`_walk_table`), a program `walked` key blocks of `block_k` keys: those some query of which sees a key of
    one of its blocks, off the keys' bits (`key_bits`, `KeyBits`) over the call's `keys` key rows, a tile
    no query of which sees one never stepped; each row by its own (`row_shards`)."""
    return row_shards(functools.partial(_row_bits_readers, block_q=block_q, block_k=block_k, keys=keys,
                                        walked=walked), bits)


def _row_bits_readers(bits: jax.Array, block_q: int, block_k: int, keys: int, walked: int
                      ) -> tuple[jax.Array, jax.Array]:
    seen, _ = _bits_tiles(bits, block_k, keys)
    read = jnp.swapaxes(jnp.any(_blocked(seen, block_q, fill=False), axis=2), 1, 2)  # [B, Kb, Qb]
    rows, blocks, tiles = read.shape
    programs = -(-blocks // walked)
    read = jnp.pad(read, ((0, 0), (0, programs * walked - blocks), (0, 0)))
    return _walk_table(jnp.any(read.reshape(rows, programs, walked, tiles), axis=2))


bits_readers = nested(_bits_readers, static_argnames=("block_q", "block_k", "keys", "walked"))


def _readers(ranges: jax.Array, key_blocks: int) -> tuple[jax.Array, jax.Array]:
    """Each key block's first query block and one past its last whose ranges `[B, Qb, R, 2]` hold it, `(0, 0)`
    where none does (`BlockMap.q_lo`, `q_hi`): each range an update of the key blocks it holds, never a query
    block by key block relation (docs/design/kernel-templates.md §5, "never a dense map"). A segment tree over
    the key blocks takes each range's least and greatest query block at the O(log Kb) nodes that cover it,
    and a key block reads the nodes above it: O((Qb R + Kb) log Kb) a row."""
    big = jnp.iinfo(jnp.int32).max
    leaves = 1 << max(key_blocks - 1, 0).bit_length()
    levels = leaves.bit_length()
    lo, hi = (ranges[..., side].astype(jnp.int32) for side in (0, 1))
    block = jnp.broadcast_to(jnp.arange(ranges.shape[1], dtype=jnp.int32)[:, None], lo.shape[1:])

    def row(lo: jax.Array, hi: jax.Array) -> tuple[jax.Array, jax.Array]:
        first = jnp.full((2 * leaves,), big, jnp.int32)
        last = jnp.zeros((2 * leaves,), jnp.int32)
        left, right = lo + leaves, jnp.where(hi > lo, hi, lo) + leaves
        # Both ends at this level are independent. Send absent updates to node 0,
        # which is outside every root-to-leaf path.
        for _ in range(levels):
            active = left < right
            nodes = jnp.stack((jnp.where(active & (left % 2 != 0), left, 0),
                               jnp.where(active & (right % 2 != 0), right - 1, 0)))
            first, last = first.at[nodes].min(block), last.at[nodes].max(block + 1)
            left, right = (left + 1) // 2, right // 2
        above = (jnp.arange(key_blocks, dtype=jnp.int32)[:, None] + leaves) >> jnp.arange(levels)[None, :]
        q_hi = jnp.max(last[above], axis=-1)
        return jnp.where(q_hi > 0, jnp.min(first[above], axis=-1), 0), q_hi

    return jax.vmap(row)(lo, hi)


def _merged(lo: jax.Array, hi: jax.Array, held: jax.Array, key_blocks: int) -> jax.Array:
    """Each query block's run envelopes `[lo, hi)` `[B, Qb, R]` (`held` where a query reads the run) merged
    into their union, `[B, Qb, R, 2]`: sorted, disjoint and nonempty first, `(0, 0)` after. A later run's
    envelope may start inside an earlier one's, so they are sorted first; a range opens where an envelope
    starts past every one before it, and runs to its group's last end."""
    big = jnp.iinfo(jnp.int32).max
    lo, hi = jnp.where(held, lo, key_blocks), jnp.where(held, hi, key_blocks)
    order = jnp.argsort(lo, axis=-1, stable=True)
    lo_s, hi_s = (jnp.take_along_axis(bound, order, axis=-1) for bound in (lo, hi))
    covered = jax.lax.cummax(hi_s, axis=hi_s.ndim - 1)
    before = jnp.concatenate([jnp.full_like(covered[..., :1], -1), covered[..., :-1]], axis=-1)
    opens = lo_s > before
    group = jnp.cumsum(opens, axis=-1)
    same = group[..., :, None] == group[..., None, :]
    closes = jnp.max(jnp.where(same, hi_s[..., None, :], 0), axis=-1)
    kept = opens & (closes > lo_s)
    rank = jnp.argsort(jnp.where(kept, lo_s, big), axis=-1, stable=True)
    return jnp.stack([jnp.take_along_axis(jnp.where(kept, bound, 0), rank, axis=-1)
                      for bound in (lo_s, closes)], axis=-1)


def ranges_walk(ranges: jax.Array) -> tuple[jax.Array, Callable[[jax.Array], jax.Array]]:
    """A query block's walk over its tile `ranges` `[R, 2]` (`BlockMap.ranges`): its step count, and each
    step's key tile, the ranges' tiles in turn, by a select over the ranges every mainloop lowers."""
    lo, hi = ranges[..., 0], ranges[..., 1]
    lengths = hi - lo
    offsets = jnp.cumsum(lengths, axis=-1) - lengths

    def tile(step: jax.Array) -> jax.Array:
        inside = (offsets <= step) & (step < offsets + lengths)
        return jnp.sum(jnp.where(inside, lo + step - offsets, 0))

    return jnp.sum(lengths), tile


class Kind(tuple, enum.Enum):
    """Hook side-operand layout vocabulary (`hooks.Side.axes`)."""

    HEAD = ("heads",)
    QUERY = ("batch", "heads", "queries")
    KEY = ("batch", "heads", "keys")
    TILE = ("batch", "heads", "queries", "keys")
    BAND = ("batch", "heads", "queries", "band")
    OUTPUT = ("batch", "queries", "heads", "width")
    WIDTH = ("heads", "width")

    def __repr__(self) -> str:
        # `refusals._identity` keys ops by repr; print enum member name rather than raw axis tuple.
        return f"<{type(self).__name__}.{self.name}: {self.name.lower()!r}>"


def kind_of(side: Side) -> Kind:
    return Kind(side.axes)


def kinds_of(sides: tuple[Side, ...]) -> tuple[Kind, ...]:
    return tuple(map(kind_of, sides))


TILED = (Kind.TILE, Kind.BAND)


def tiled(kind: Kind) -> Kind:
    return Kind.TILE if kind is Kind.BAND else kind


def scored(tile: jax.Array, kind: Kind) -> jax.Array:
    kind = tiled(kind)
    if "queries" not in kind:
        return tile[None, :]
    return tile if "keys" in kind else tile[:, None]


def band_origins_of(kinds: Sequence[Kind]) -> dict[int, int]:
    """Map each `Kind.BAND` index to its following `Kind.QUERY` origins index."""
    pairs = {}
    for index, kind in enumerate(kinds):
        if kind is Kind.BAND:
            if index + 1 >= len(kinds) or kinds[index + 1] is not Kind.QUERY:
                raise ValueError("a band side is followed by its origins, a QUERY side (`Kind.BAND`)")
            pairs[index] = index + 1
    return pairs


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Initial:
    """Initial online-softmax state `(m, total, acc)` (`[B, H, Q]` and `[B, H, Q, Dv]`)."""

    m: jax.Array
    total: jax.Array
    acc: jax.Array
    valueless: bool = dataclasses.field(default=False, metadata={"static": True})
    normalized: bool = dataclasses.field(default=False, metadata={"static": True})


def walked_initial(initial: "Initial | None") -> "Initial | None":
    if initial is not None and initial.normalized:
        raise ValueError("a resumed decode state holds its output, which a walk does not resume from: "
                         "resume it on the template's decode (`attention_decode.attend`), which merges it")
    return initial


def sinks(values: jax.Array, batch: int, queries: int, width: int) -> Initial:
    """Build a valueless `Initial` from per-head `[H]` or per-query `[B, Q, H]` sink logits."""
    wide = at_least_fp32(values.dtype)
    m = (broadcast_summed(values.astype(wide), (batch, values.shape[0], queries), (1,)) if values.ndim == 1
         else jnp.swapaxes(values, -1, -2).astype(wide))
    return Initial(m, jnp.ones_like(m), jnp.zeros((*m.shape, width), wide), valueless=True)


@dataclasses.dataclass(frozen=True)
class Capped(FieldHook):
    """Logit softcap `softcap * tanh(logits / softcap)` using a single fp32 reciprocal multiply."""

    softcap: float

    @property
    def reciprocal(self) -> float:
        return float(np.float32(1) / np.float32(self.softcap))

    def __call__(self, logits: jax.Array, q_pos: jax.Array, k_pos: jax.Array) -> jax.Array:
        del q_pos, k_pos
        if logits.dtype == jnp.float32 and 0 < abs(self.reciprocal) < math.inf:
            return self.softcap * jnp.tanh(logits * self.reciprocal)
        return self.softcap * jnp.tanh(logits / self.softcap)


@dataclasses.dataclass(frozen=True)
class Biased(FieldHook):
    """Optional inner `score_mod` followed by summed additive bias terms."""

    score_mod: Callable | None = None

    def __call__(self, logits: jax.Array, q_pos: jax.Array, k_pos: jax.Array, *terms: jax.Array) -> jax.Array:
        capped = logits if self.score_mod is None else self.score_mod(logits, q_pos, k_pos)
        return capped + functools.reduce(operator.add, terms)


@dataclasses.dataclass(frozen=True)
class Banded(FieldHook):
    """Score hook wrapper stripping the trailing `Kind.BAND` origins argument before calling `score_mod`."""

    score_mod: Callable

    def __call__(self, logits: jax.Array, q_pos: jax.Array, k_pos: jax.Array, band: jax.Array,
                 origins: jax.Array) -> jax.Array:
        del origins
        return self.score_mod(logits, q_pos, k_pos, band)


def biased(score_mod: Callable | None, sides: tuple[Side, ...]) -> Hook:
    """The score hook of `score_mod` (None for none), then the bias `sides` hold added: each a term, or a band
    and the origins it is read by (`Kind.BAND`); of `score_mod` alone without any."""
    if not sides:
        return Hook(score_mod)
    added = Biased(score_mod)
    return Hook(Banded(added) if kind_of(sides[0]) is Kind.BAND else added, sides)


@dataclasses.dataclass(frozen=True)
class Filled(FieldHook):
    """Score hook replacing hidden span entries with a finite `fill` value."""

    fill: float
    runs: int
    documents: bool
    score_mod: Callable | None = None
    inner: int = 0

    def __call__(self, logits: jax.Array, q_pos: jax.Array, k_pos: jax.Array,
                 *params: jax.Array) -> jax.Array:
        inner, own = params[:self.inner], params[self.inner:]
        starts, ends, ids = own[:self.runs], own[self.runs:2 * self.runs], own[2 * self.runs:]
        if self.score_mod is not None:
            logits = self.score_mod(logits, q_pos, k_pos, *inner)
        seen = functools.reduce(operator.or_, (within(k_pos, start, end)
                                               for start, end in zip(starts, ends, strict=True)))
        if self.documents:
            seen = seen & (ids[0] == ids[1])
        return jnp.where(seen, logits, self.fill)

    @classmethod
    def over(cls, spans: KeySpans, fill: float, score_mod: Callable | None,
             params: tuple[Side, ...]) -> tuple["Filled", tuple[Side, ...]]:
        spans = spans.per_query()
        start, end = ((bound[..., None] if bound.ndim == 2 else bound) for bound in (spans.start, spans.end))
        own = [Side(bound[:, None, :, run], Kind.QUERY) for bound in (start, end)
               for run in range(bound.shape[-1])]
        ids = [] if spans.query_ids is None or spans.key_ids is None else [
            Side(spans.query_ids[:, None, :], Kind.QUERY), Side(spans.key_ids[:, None, :], Kind.KEY)]
        return cls(fill, start.shape[-1], bool(ids), score_mod, len(params)), (*params, *own, *ids)


DROP_DOMAIN = 0x6A09E667


@dataclasses.dataclass(frozen=True)
class Draw:
    """Stateless coordinate-hashed dropout mask (`fmix32`) shared across reference and all mainloops."""

    seed: tuple[jax.Array, jax.Array]
    row: jax.Array
    head: jax.Array
    rate: float
    queries: jax.Array | None = None
    keys: jax.Array | None = None

    @property
    def bound(self) -> float:
        return 1.0 / (1.0 - self.rate)

    @property
    def reach(self) -> float:
        return dropped_reach(self.bound)

    def keep(self, queries: jax.Array, keys: jax.Array) -> jax.Array:
        return self.kept(self.words(queries), keys)

    def words(self, queries: jax.Array) -> jax.Array:
        if self.queries is not None and self.queries.shape[0]:
            queries = jnp.take(self.queries, queries)
        word = fmix32(self.seed[0] ^ jnp.uint32(DROP_DOMAIN))
        for part in (self.seed[1], self.row, self.head, queries):
            word = fmix32(word ^ jnp.asarray(part).astype(jnp.uint32))
        return word

    def kept(self, words: jax.Array, keys: jax.Array) -> jax.Array:
        if self.keys is not None and self.keys.shape[0]:
            keys = jnp.take(self.keys, keys)
        bits = fmix32(words ^ jnp.asarray(keys).astype(jnp.uint32))
        return bits >= jnp.uint32(int(self.rate * 2 ** 32))

    def __call__(self, queries: jax.Array, keys: jax.Array) -> jax.Array:
        return self.multiplied(self.keep(queries, keys))

    def multiplied(self, kept: jax.Array) -> jax.Array:
        return jnp.where(kept, jnp.float32(self.bound), jnp.float32(0.0))


def dropout_seed(dropout_rng) -> jax.Array:
    return jax.random.bits(dropout_rng, (2,), jnp.uint32)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DropPlaces:
    """Global row/head/query/key coordinates for sequence- or head-parallel dropout."""

    rows: jax.Array
    heads: jax.Array
    queries: jax.Array | None = None
    keys: jax.Array | None = None


def dropout_keep(seed: jax.Array, rate: float, shape, places: DropPlaces | None = None) -> jax.Array:
    *rows, heads, queries, keys = shape
    if places is None:
        places = DropPlaces(jnp.arange(math.prod(rows)), jnp.arange(heads))
    at_queries = jnp.arange(queries) if places.queries is None else places.queries
    at_keys = jnp.arange(keys) if places.keys is None else places.keys
    draw = Draw((seed[0], seed[1]), places.rows.reshape(*rows, 1, 1, 1), places.heads.reshape(heads, 1, 1),
                rate)
    return draw.keep(at_queries[:, None], at_keys[None, :])


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Dropout:
    """Attention probability dropout hook (`Hooks.drop`)."""

    seed: jax.Array
    rows: jax.Array
    heads: jax.Array
    rate: float = dataclasses.field(metadata={"static": True})
    queries: jax.Array | None = None
    keys: jax.Array | None = None

    def draw(self, row, head) -> Draw:
        return Draw((self.seed[0], self.seed[1]), self.rows[row], self.heads[head], self.rate, self.queries,
                    self.keys)

    @property
    def bound(self) -> float:
        return 1.0 / (1.0 - self.rate)

    @property
    def reach(self) -> float:
        return dropped_reach(self.bound)


def dropped_reach(bound: float) -> float:
    mantissa, exponent = math.frexp(bound)
    return float(2.0 ** (exponent - 1 if mantissa == 0.5 else exponent))


def kept(weights: jax.Array, multiplier: jax.Array | None, power: float = 1.0) -> jax.Array:
    return weights if multiplier is None else jnp.where(multiplier > 0, weights * np.float32(power), 0.0)


def drops_in_place(dtype, reach: float) -> bool:
    return reach <= float(2.0 ** (jnp.finfo(dtype).maxexp - 1))


def sums_units(drop: "Dropout | None", *, headroom: bool, initial: bool) -> float:
    if drop is None:
        return 1.0
    return drop.bound if initial and not headroom else drop.reach


def anchor_multipliers(drop: Dropout, anchors: jax.Array) -> jax.Array:
    batch, heads, queries = anchors.shape
    draw = Draw((drop.seed[0], drop.seed[1]), drop.rows.reshape(batch, 1, 1), drop.heads.reshape(1, heads, 1),
                drop.rate, drop.queries, drop.keys)
    return draw(jnp.arange(queries, dtype=jnp.int32), anchors)


def coded(p: jax.Array, bound: float) -> jax.Array:
    return jnp.minimum(jnp.round(bound * p), math.floor(bound))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Hooks:
    """Attention score, initial-state, output, dropout, quantization-rounding, and Q/K prologue hooks."""

    score: Hook = NO_HOOK
    initial: Initial | None = None
    output: Hook = NO_HOOK
    drop: Dropout | None = None
    rounds: float | None = dataclasses.field(default=None, metadata={"static": True})
    query: Hook = NO_HOOK
    key: Hook = NO_HOOK

    def __post_init__(self):
        for site, hook in (("query", self.query), ("key", self.key)):
            kinds = prologue_kinds(site)
            if any(side.axes not in kinds for side in hook.sides):
                raise ValueError(f"a {site} prologue's side operands are of {[kind.name for kind in kinds]}, "
                                 f"not {[side.axes for side in hook.sides]}")


def prologue_kinds(side: str) -> tuple[Kind, ...]:
    return (Kind.HEAD, Kind.QUERY if side == "query" else Kind.KEY, Kind.WIDTH, Kind.OUTPUT)


@runtime_checkable
class WholePrologue(Protocol):
    """Prologue supporting both per-tile kernel execution (`__call__`) and eager whole-tensor `whole`."""

    def __call__(self, tile: jax.Array, positions: jax.Array, *params: jax.Array) -> jax.Array: ...

    def whole(self, operand: jax.Array, *params: jax.Array) -> jax.Array: ...


def prologued(operand: jax.Array, mod: Callable | None, params: tuple[Side, ...]) -> jax.Array:
    """Apply query/key prologue `mod` to `[B, T, H, D]` operand (rematerialized in backward)."""
    if mod is None:
        return operand
    if isinstance(mod, WholePrologue):
        return mod.whole(operand, *(param.value for param in params)).astype(operand.dtype)
    batch, tokens, heads, _ = operand.shape
    positions = jnp.arange(tokens)[:, None]

    def applied(operand, *values):
        sides = tuple(map(Side, values, (param.axes for param in params)))

        def one(tile, row, head):
            taken = (_prologue_param(side, row, head) for side in sides)
            return mod(tile, positions, *taken).astype(tile.dtype)

        # Mapped over the operand's own axes, its layout kept: no gather of its tiles nor transpose after.
        heads_of = jax.vmap(one, in_axes=(1, None, 0), out_axes=1)
        return jax.vmap(heads_of, in_axes=(0, 0, None))(operand, jnp.arange(batch), jnp.arange(heads))

    # Its intermediates recomputed by a differentiating caller, none kept, as a model's own norm keeps none
    # (`norms.normalized_in_fp32`): keeping them raises peak training memory above eager.
    return jax.checkpoint(applied, policy=jax.checkpoint_policies.nothing_saveable)(
        operand, *(param.value for param in params))


def key_prologue_taken(key: jax.Array, hooks: Hooks) -> tuple[jax.Array, Hooks]:
    """`key` under `hooks`' key prologue (`prologued`), and `hooks` without it: a forward's every query tile
    reads every key tile it walks, so a prologue taken where a program loads them would run once a query
    tile a key, where XLA's program before the launch takes it once."""
    if hooks.key.fn is None:
        return key, hooks
    return (prologued(key, hooks.key.fn, hooks.key.sides),
            dataclasses.replace(hooks, key=NO_HOOK))


@overload
def prologues_taken(query: jax.Array, key: jax.Array, hooks: Hooks) -> tuple[jax.Array, jax.Array, Hooks]:
    ...


@overload
def prologues_taken(query: jax.Array, key: jax.Array, hooks: None) -> tuple[jax.Array, jax.Array, None]:
    ...


def prologues_taken(query: jax.Array, key: jax.Array, hooks: Hooks | None
                    ) -> tuple[jax.Array, jax.Array, Hooks | None]:
    """`query` and `key` under `hooks`' prologues (`prologued`), and `hooks` without them: a mainloop whose
    program is XLA's (the plain-JAX one's) takes them so at its entry, where XLA fuses them with its loads."""
    if hooks is None or (hooks.query.fn is None and hooks.key.fn is None):
        return query, key, hooks
    return (prologued(query, hooks.query.fn, hooks.query.sides),
            prologued(key, hooks.key.fn, hooks.key.sides),
            dataclasses.replace(hooks, query=NO_HOOK, key=NO_HOOK))


def _prologue_param(param: Side, row: jax.Array, head: jax.Array) -> jax.Array:
    """A prologue's `param` as a batch row's and head's tile reads it (`prologued`): a head's scalar, its
    rows' `[T, 1]`, a width's `[1, D]`, a row's width entries `[T, D]` (`Kind.OUTPUT`, a rotation's angles),
    each from the row and head it shares (`shared_place`)."""
    value = param.value
    match kind_of(param):
        case Kind.HEAD:
            return value[head]
        case Kind.WIDTH:
            return value[head if value.shape[0] > 1 else 0][None, :]
        case Kind.OUTPUT:
            return value[row if value.shape[0] > 1 else 0, :, head if value.shape[2] > 1 else 0]
        case _:
            row, head = shared_place(value.shape, row, head)
            return value[row, head][:, None]


def shared_place(shape: tuple[int, ...], row, head) -> tuple:
    """The batch row and head a query, key or tile parameter of `shape` (`[B or 1, H or 1, ...]`) holds for
    a program's batch `row` and query `head`: its own where its extent holds every one, else the one it
    shares (a bias one table for every batch row, T5's `[1, H, Q, K]`), so no caller broadcasts it."""
    return (row if shape[0] > 1 else 0), (head if shape[1] > 1 else 0)


def _per_head(param: Side, row: jax.Array, head: jax.Array, keys: int | None = None,
              origins: Side | None = None) -> jax.Array:
    """`param` as the reference reads it for one batch row and query head, over every query and `keys`
    keys: a band's written out over them from its `origins` (`band_dense`)."""
    value = param.value
    # A band's origins' row the call's own (its values' and its origins' rows each shared apart).
    origin_row = None if origins is None else shared_place(origins.value.shape, row, 0)[0]
    if param.axes in (Kind.QUERY, Kind.KEY, Kind.TILE, Kind.BAND):
        row, head = shared_place(value.shape, row, head)
    if kind_of(param) is Kind.BAND:
        assert origins is not None and origin_row is not None, "a band is read by its origins, after it"
        # Its origins whole keys whatever dtype a truth's draw widened them to (`band_read`'s).
        return band.band_read(value[row, head], origins.value[origin_row, 0],
                              jnp.arange(keys, dtype=jnp.int32))
    match kind_of(param):
        case Kind.HEAD:
            return value[head]
        case Kind.QUERY:
            return value[row, head][:, None]
        case Kind.KEY:
            return value[row, head][None, :]
        case Kind.TILE:
            return value[row, head]
        case Kind.OUTPUT:
            return value[row, :, head]
        case Kind.WIDTH:
            raise ValueError("a width's parameter is a prologue's (`prologued`), no score or output hook's")
    raise ValueError(f"no score or output hook takes a side of kind {kind_of(param)!r} as its tile")


def logit_scale(width: int, scale: float | None) -> float:
    """A call's logit scale: `scale`, else attention's default, the inverse root of its head `width`."""
    return width ** -0.5 if scale is None else scale


def prescale(dtype, width: int, scale: float | None) -> tuple[float, float]:
    """The power of two a call's queries take before their products with the keys, and the scale left after it
    (`scale` the call's, `logit_scale`): where the products of `dtype` operands `width` wide can pass fp32's
    largest (bf16's and fp32's), `scale`'s power of two at or below its magnitude, so no product the reference
    keeps finite overflows here (it scales the query before its products, `dew.nn.attention`): Q 2^127 and K 4
    over a width of 16, a product of 2^129 where the reference's is 2^127; else 1 and `scale` (fp16's products
    never pass it). A power of two scales exactly, so the logits, the weights and the gradients (`gradients`:
    the cotangents at the whole scale against the call's own queries and keys, no product taken back by the
    power) are the unscaled call's bit for bit where every value stays in fp32's normal range and the form is
    the same: a whole scale below `algebra.RAW_SCALES` leaves one that takes the raw form
    (`algebra.Forward.raw`), whose differences round otherwise."""
    scale = logit_scale(width, scale)
    largest = float(jnp.finfo(dtype).max)
    if scale == 0 or largest * largest * width < float(jnp.finfo(jnp.float32).max):
        return 1.0, scale
    # Never above 1: a scale of 1 or more makes the reference's products no smaller than these.
    power = min(2.0 ** math.floor(math.log2(abs(scale))), 1.0)
    return power, scale / power


def by_power(query: jax.Array, power: float) -> jax.Array:
    """`query` taken by its call's power of two (`prescale`) for its products with the keys, in its dtype."""
    return query if power == 1.0 else query * jnp.asarray(power, query.dtype)


def prescaled(query: jax.Array, scale: float | None) -> tuple[jax.Array, float, float]:
    """`query` taken by its call's power of two before its products (`prescale`, `by_power`), the scale
    left after it, and the power."""
    power, left = prescale(query.dtype, query.shape[-1], scale)
    return by_power(query, power), left, power


REFERENCE_PRECISION = EXACT_FLOAT32
"""The precision the template's reference arithmetic multiplies at (`scores`, `reference` and the algebra's
declarations, `attention_algebra.softmax_of` and `attention_backward_algebra.softmax_gradients`): the arm
every gate holds the template's kernels to, so IEEE float32 (`dew.nn.precision.EXACT_FLOAT32`) whatever JAX's
configured precision, whose default runs an fp32 product as TF32 on an A100 where its compiler fuses the
product into Triton (drifting far from fp32/float64). The mainloops' own products (`interpreted_dot`, each
kernel's) follow the run's precision, as every product Dew's runs issue does."""


def scores(query: jax.Array, key: jax.Array, spans: KeySpans, hooks: Hooks | None = None, *,
           scale: float | None = None) -> jax.Array:
    """The scores `[B, H, Q, K]` the template's softmax takes, as `reference` computes them: the products
    of `query` `[B, Q, H, D]` and `key` `[B, K, Hk, D]` accumulated in fp32 (fp64 for fp64 inputs), the
    scale, then `hooks.score.fn`; -inf where `spans` hides the key. The query and key are taken under their
    prologues first (`prologued`)."""
    hooks = Hooks() if hooks is None else hooks
    query = prologued(query, hooks.query.fn, hooks.query.sides)
    key = prologued(key, hooks.key.fn, hooks.key.sides)
    batch, queries, heads, width = query.shape
    kv_heads = key.shape[2]
    wide = jnp.promote_types(query.dtype, jnp.float32)
    scale = logit_scale(width, scale)
    seen = dense(spans)
    grouped = query.reshape(batch, queries, kv_heads, heads // kv_heads, width)
    products = float32_einsum("bqhgd,bkhd->bhgqk", grouped, key, precision=REFERENCE_PRECISION,
                              preferred_element_type=wide).reshape(batch, heads, queries, spans.keys)
    products = products * jnp.asarray(scale, wide)
    return jnp.where(seen[:, None], score_modded(products, hooks), -jnp.inf)


def score_modded(products: jax.Array, hooks: Hooks) -> jax.Array:
    """`hooks.score.fn` over scaled products `[B, H, Q, K]` at their positions, each row and head reading
    its own parameters (`_per_head`); the products where the hooks have no score_mod."""
    score_mod = hooks.score.fn
    if score_mod is None:
        return products
    batch, heads, queries, keys = products.shape
    q_pos, k_pos = jnp.arange(queries)[:, None], jnp.arange(keys)[None, :]

    sides = hooks.score.sides
    pairs = band_origins_of(kinds_of(sides))

    def one(row, head):
        params = (_per_head(p, row, head, keys, sides[pairs[index]] if index in pairs else None)
                  for index, p in enumerate(sides))
        return score_mod(products[row, head], q_pos, k_pos, *params)

    return jax.vmap(jax.vmap(one, in_axes=(None, 0)), in_axes=(0, None))(jnp.arange(batch), jnp.arange(heads))


@overload
def reference(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
              *, scale: float | None = None, residuals: Literal[False] = False, rounded_to=None,
              out_dtype=None) -> jax.Array:
    ...


@overload
def reference(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
              *, scale: float | None = None, residuals: Literal[True], rounded_to=None, out_dtype=None
              ) -> tuple[jax.Array, jax.Array, jax.Array]:
    ...


def reference(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks | None = None,
              *, scale: float | None = None, residuals: bool = False, rounded_to=None, out_dtype=None):
    """The template's arithmetic in XLA ops: `query` `[B, Q, H, D]` over `key` and `value` `[B, K, Hk, D]` and
    `[B, K, Hk, Dv]`, a query head reading the key head it shares with `H // Hk` others, the keys `spans`
    leaves it. As the kernels compute it: products of the inputs accumulated in fp32 (fp64 for fp64
    inputs) as Dew's every product is (`dew.nn.precision.float32_einsum`, which a CPU under Dew's tests
    sums in float64 and rounds once, as the reference path's), the scale and `score_mod` on the fp32
    logits, the softmax from `hooks.initial` in fp32 (or the wider of the inputs' and the state's dtypes),
    the probabilities rounded to the values' dtype for their product, the output normalized in fp32 and
    `output_mod` applied before it rounds to the query's dtype. A query that sees no key and starts from
    no state gives zeros where its spans exclude it (`KeySpans.excluded`); elsewhere one from no state that
    weighs none of its keys (every logit -inf) gives NaN, as jax.nn's softmax does, its denominator NaN.
    With `residuals`, also each query's
    running maximum `m` and denominator `total` `[B, H, Q]` (natural log, unnormalized), in the softmax's
    dtype, a query that sees no key and starts from no state holding 0 for both; a softmax resumed from them
    (`Initial`) starts such a query from `m = -inf`. No hooks where `hooks` is None. `rounded_to`, where
    given, is the dtype the probabilities round to in the values' stead: values a caller widened (its copies'
    gradients summed wide) weighed as their own dtype's (`attention_products._widely`). `out_dtype`, where
    given, is the dtype the output rounds to in the query's stead (a hook past the call takes the normalized
    output, `attention_route.attend`)."""
    hooks = Hooks() if hooks is None else hooks
    rounded_to = value.dtype if rounded_to is None else jnp.dtype(rounded_to)
    walked_initial(hooks.initial)
    batch, queries, heads, _ = query.shape
    kv_heads = key.shape[2]
    wide = jnp.promote_types(query.dtype, jnp.float32)
    positions = jnp.arange(queries)[:, None], jnp.arange(spans.keys)[None, :]
    if hooks.initial is not None:
        for state in (hooks.initial.m, hooks.initial.total, hooks.initial.acc):
            wide = jnp.promote_types(wide, state.dtype)
    logits = scores(query, key, spans, hooks, scale=scale).astype(wide)

    if hooks.initial is None:
        m0 = jnp.full((batch, heads, queries), -jnp.inf, wide)
        total0 = jnp.zeros((batch, heads, queries), wide)
        acc0 = jnp.zeros((batch, heads, queries, value.shape[-1]), wide)
    else:
        m0 = hooks.initial.m.astype(wide)
        total0 = hooks.initial.total.astype(wide)
        acc0 = hooks.initial.acc.astype(wide)
    m = jnp.maximum(m0, jnp.max(logits, axis=-1, initial=-jnp.inf))
    safe = jnp.where(jnp.isfinite(m), m, 0)
    p = jnp.exp(logits - safe[..., None])
    carried = jnp.where(jnp.isfinite(m0), jnp.exp(m0 - safe), 0)
    total = total0 * carried + jnp.sum(p, axis=-1)
    # A row of no mass of a call its spans do not exclude (`KeySpans.excluded`) reads NaN, its value and its
    # derivative, as jax.nn's softmax reads it (`attention_algebra.Forward.massless_nan`): its
    # sums over a NaN, which no other row's derivative meets.
    massless = (total == 0) if not spans.excluded and spans.keys > 0 and hooks.initial is None else None

    def valued(weights: jax.Array, *, bound: float | None = None) -> jax.Array:
        # The weights narrowed to the values' dtype times the values, a query group's over its key head.
        # Values a caller widened (`rounded_to`), and an fp16 dropping call's, take their weights rounded
        # straight through, held wide, so the weights' and the values' cotangents are the wide product's
        # (an fp16 dropping call's product can otherwise exceed fp16's largest before scaling back); where a
        # dropping call's multiplier `bound` can take a weight past fp16's largest, round at each row's
        # power of two as the kernels' scaled parts hold them (`attention_algebra.weights_parts`).
        def product(grouped, operand):
            return float32_einsum("bhgqk,bkhd->bhgqd", grouped, operand, precision=REFERENCE_PRECISION,
                                  preferred_element_type=wide).reshape(batch, heads, queries, value.shape[-1])

        grouped = weights.reshape(batch, kv_heads, heads // kv_heads, queries, spans.keys)
        sixteen = bound is not None and jnp.dtype(rounded_to) == jnp.float16
        if rounded_to == value.dtype and not sixteen:
            return product(grouped.astype(rounded_to), value)
        past = bound is not None and sixteen and bound > float(jnp.finfo(jnp.float16).max)
        rounded = (_narrowed_held(grouped, rounded_to) if past
                   else grouped.astype(rounded_to).astype(grouped.dtype))
        return product(straight_through(grouped, rounded), value.astype(grouped.dtype))

    def nan_massless(normalized: jax.Array, acc: jax.Array) -> jax.Array:
        # A row of no mass its sums over a NaN, its derivative NaN through them (`massless`).
        if massless is None:
            return normalized
        return jnp.where(massless[..., None], acc / jnp.where(massless, jnp.nan, 1.0)[..., None], normalized)

    drop = hooks.drop
    if hooks.rounds is not None:
        # The codes at the row's maximum (`Hooks.rounds`), its denominator the weights' own.
        acc = acc0 * carried[..., None] + valued(coded(p, hooks.rounds))
        normalized = nan_massless(
            jnp.where(total[..., None] > 0, acc / jnp.where(total > 0, total, 1)[..., None], 0), acc)
    elif drop is None:
        acc = acc0 * carried[..., None] + valued(p)
        if hooks.initial is None or hooks.initial.valueless:
            initial = () if hooks.initial is None else (m0, total0, acc0)
            normalized = held_mean(jnp.dtype(rounded_to).name, acc, total, logits, value, *initial)
        else:
            normalized = jnp.where(total[..., None] > 0, acc / jnp.where(total > 0, total, 1)[..., None], 0)
        stored = query.dtype if out_dtype is None else out_dtype
        if hooks.output.fn is None and jnp.dtype(stored).itemsize == 2:
            # Rounded to odd for its narrowing, as the kernels' quotients outside a register epilogue are.
            normalized = narrowing_settled(normalized, acc, total, stored)
        normalized = nan_massless(normalized, acc)
    else:
        # Normalized before the draw's multiplier narrows them, as the kernels take them: a kept weight's z
        # times its normalized weight stays in the values' range where z times the unnormalized one may not
        # (fp16 at a rate of 1 - 2^-16). The state's share is normalized the same way.
        inverse = jnp.where(total > 0, 1 / jnp.where(total > 0, total, 1), 0)

        def multiplier(row, head):
            # The keep bits are the draw's, shared with the kernels; a kept entry takes its own dtype's
            # 1 / (1 - rate), rounded once from its double, so a float64 reference is exact at its rate.
            draw = drop.draw(row, head)
            return jnp.where(draw.keep(*positions), jnp.asarray(draw.bound, p.dtype), 0)

        drawn = jax.vmap(jax.vmap(multiplier, in_axes=(None, 0)), in_axes=(0, None))(jnp.arange(batch),
                                                                                    jnp.arange(heads))
        if massless is not None:
            inverse = jnp.where(massless, jnp.nan, inverse)
        normalized = acc0 * (carried * inverse)[..., None] + valued((p * inverse[..., None]) * drawn,
                                                                   bound=drop.bound)
    if massless is not None:
        total = jnp.where(massless, jnp.nan, total)
    out = output_hooked(normalized, hooks.output.fn, hooks.output.sides)
    out = jnp.swapaxes(out.astype(query.dtype if out_dtype is None else out_dtype), 1, 2)
    return (out, safe, total) if residuals else out


def _narrowed_held(x: jax.Array, dtype) -> jax.Array:
    """`x` rounded to `dtype`, held in `x`'s own dtype; an entry past `dtype`'s range rounded at its row's
    power of two (its last axis', the row's largest at `2^13`) instead, as the kernels' scaled parts hold a
    dropping call's weights (`attention_algebra.weights_parts`), every other entry as it narrows."""
    largest = jnp.max(jnp.abs(x), axis=-1, keepdims=True, initial=0)
    _, exponent = jnp.frexp(jnp.where(largest > 0, largest, 1))
    shift = 14 - exponent
    scaled = power2(power2(x, shift).astype(dtype).astype(x.dtype), -shift)
    past = jnp.abs(x) > float(jnp.finfo(dtype).max)
    return jnp.where(past, scaled, x.astype(dtype).astype(x.dtype))


def saturated(x: jax.Array, finite_operands: jax.Array, dtype=None) -> jax.Array:
    """`x` saturated at `dtype`'s (default `x.dtype`'s) largest magnitude where `finite_operands` holds and
    `|x|` passes it: one rule shared by `base2_maximum`, `raw_maximum`,
    `attention_algebra.quotient` and `held_mean`. A mean of finite values of `dtype` is within `dtype`'s
    largest, so one past it is its weights' or sums' rounding (narrowed to fp16 for their product, the
    weights round up by as much as 2^-11 of each where the denominator sums them unrounded, the mean of 1001
    values of 65504 at 65522, inf in fp16). An infinite or NaN operand's result stays as it is."""
    largest = jnp.finfo(x.dtype if dtype is None else dtype).max
    past = finite_operands & (jnp.abs(x) > largest)
    return jnp.where(past, jnp.where(x > 0, largest, -largest).astype(x.dtype), x)


def _held_mean_value(dtype_name: str, acc: jax.Array, total: jax.Array,
                     *_ignored: jax.Array) -> jax.Array:
    """`acc / total` (zero where `total` is) saturated at `dtype_name`'s largest magnitude (`saturated`)."""
    finite = jnp.abs(acc) < jnp.inf
    held = total[..., None]
    seen = held > 0
    out = jnp.where(seen, acc / jnp.where(seen, held, 1), 0)
    return saturated(out, finite, jnp.dtype(dtype_name))


def _scaled_mean(dtype_name: str, _acc: jax.Array, _total: jax.Array, logits: jax.Array,
                 value: jax.Array, *initial: jax.Array) -> jax.Array:
    """The mean of the values `[B, K, Hk, Dv]` at the logits `[B, H, Q, K]` beside an optional initial state
    `(m0, total0, acc0)`, `[B, H, Q, Dv]`, as the reference forms it (`valued`): each key's mass at the row's
    maximum, held out of the graph, weighing the values narrowed to `dtype_name` (omitted when `dtype_name`
    already matches the accumulation dtype, and initial-state terms omitted when no initial state is given).
    Keep the value contraction factored across keys and channels in its transpose: broadcasting one ratio
    domain over both would form `[B, H, Q, K, D]`. Nonfinite means are masked out so derivatives at infinite
    or NaN values stay zero while `_held_mean_value` preserves the nonfinite primal."""
    batch, heads, queries, keys = logits.shape
    kv_heads, width = value.shape[2], value.shape[3]
    wide = at_least_fp32(value.dtype)
    grouped = (batch, kv_heads, heads // kv_heads, queries)
    m0, total0, acc0 = initial if initial else (None, None, None)
    max_logits = jnp.max(logits, axis=-1, initial=-jnp.inf)
    reached = max_logits if m0 is None else jnp.maximum(m0, max_logits)
    shift = jax.lax.stop_gradient(jnp.where(jnp.isfinite(reached), reached, 0))
    carried = None if m0 is None else jnp.where(jnp.isfinite(m0), jnp.exp(m0 - shift), 0)
    masses = jnp.where(jnp.isfinite(logits), jnp.exp(logits - shift[..., None]), 0)
    target_dtype = jnp.dtype(dtype_name)
    seen_mass = jnp.sum(masses, axis=-1) + (0 if total0 is None or carried is None else total0 * carried)
    seen = jax.lax.stop_gradient(seen_mass) > 0
    subscripts: list[str] = ["bhgqk", "bkhd"]
    operands: list[jax.Array] = [masses.reshape(*grouped, keys), value.astype(wide)]
    terms: list[scaled_contraction.Term] = [(1, (((0, 1),), ((1, 1),)))]
    divisor: list[scaled_contraction.Term] = [(1, (((0, 1),),))]
    if target_dtype != masses.dtype:
        narrowing = jax.lax.stop_gradient(masses.astype(target_dtype).astype(masses.dtype) - masses)
        operands.append(narrowing.reshape(*grouped, keys))
        subscripts.append("bhgqk")
        terms.append((1, (((len(operands) - 1, 1),), ((1, 1),))))
    if acc0 is not None and carried is not None and total0 is not None:
        initial_at = len(operands)
        operands.extend((acc0.reshape(*grouped, width), carried.reshape(grouped), total0.reshape(grouped)))
        subscripts.extend(("bhgqd", "bhgq", "bhgq"))
        terms.append((1, (((initial_at, 1), (initial_at + 1, 1)),)))
        divisor.append((1, (((initial_at + 1, 1), (initial_at + 2, 1)),)))
    narrowed = ((0, 0, jnp.dtype(value.dtype).name),) if jnp.dtype(value.dtype) != jnp.dtype(wide) else ()
    form = scaled_contraction.Form(tuple(subscripts), tuple(terms), "bhgqd", divisor=tuple(divisor),
                                   divided="bhgq", narrowed=narrowed)
    mean = scaled_contraction.contract(form, *operands)
    out = jnp.where(seen[..., None], mean.reshape(batch, heads, queries, width), 0)
    return jnp.where(jnp.isfinite(jax.lax.stop_gradient(out)), out, 0)


held_mean = bind(
    Statement("test_a_fused_attention_kernel_holds_every_order", meaning=_scaled_mean,
              nondiff_argnums=(0,)),
    Realization(_held_mean_value),
)
"""The reference's mean `acc / total` (zero where `total` is) saturated (`saturated`): its primal evaluates
without `scaled_contraction`, and its derivatives at every order follow `_scaled_mean`, one quotient formed
apart from its binades whose every order is that quotient again."""


def output_hooked(out: jax.Array, output_mod: Callable | None, output_params: tuple[Side, ...]) -> jax.Array:
    """The normalized output `out` `[B, H, Q, Dv]` under `output_mod`, each batch row's and head's `[Q, Dv]`
    with its parameters as the reference reads them (`_per_head`); `out` itself where there is no hook.

    Mapped over the arrays themselves, each side along its batch and head axes where it holds every row and
    head, so a batch-sharded output and side stay on their devices: mapped over row and head
    indices, each read a side at a traced index, which the partitioner can only gather whole onto every
    device, an output gate gathered from its batch shard onto every device and its gradient reduce-scattered
    back at every step."""
    if output_mod is None:
        return out

    def mapped(name: str, inner: Callable) -> Callable:
        # `inner` over `name`'s axis of the tile and of each side holding it whole, slicing any extra extent
        # to the call's and re-expanding the mapped axis to 1 inside the vmap so kind axis indices hold.
        def over(tile, *sides: Side):
            sliced: list[Side] = []
            axes: list[int | None] = []
            for side in sides:
                if name not in side.axes:
                    sliced.append(side)
                    axes.append(None)
                    continue
                axis = side.axes.index(name)
                if side.value.shape[axis] not in (1, tile.shape[0]):
                    side = dataclasses.replace(
                        side, value=jax.lax.slice_in_dim(side.value, 0, tile.shape[0], axis=axis))
                sliced.append(side)
                axes.append(axis if side.value.shape[axis] > 1 else None)
            return jax.vmap(
                lambda tile, *values: inner(
                    tile,
                    *(dataclasses.replace(side, value=value if axis is None else jnp.expand_dims(value, axis))
                      for side, value, axis in zip(sliced, values, axes, strict=True)),
                ),
                in_axes=(0, *axes))(tile, *(side.value for side in sliced))
        return over

    def one(tile, *sides):
        # Each side at its mapped axes' one row and head, its shared ones' own (`shared_place`).
        first = jnp.zeros((), jnp.int32)
        return output_mod(tile, *(_per_head(side, first, first) for side in sides))

    return mapped("batch", mapped("heads", one))(out, *output_params)


def output_hooked_rows(out: jax.Array, output_mod: Callable | None, output_params: tuple[Side, ...]
                       ) -> jax.Array:
    """`output_hooked` of an output laid `[B, Q, H, Dv]`, as a call returns it."""
    if output_mod is None:
        return out
    return jnp.swapaxes(output_hooked(jnp.swapaxes(out, 1, 2), output_mod, output_params), 1, 2)


LOG2E = 1.4426950408889634
LN2 = math.log(2)
NATURAL = False
ACCURATE = False


def accurate_form(accurate: bool | None = None) -> bool:
    """A call's accurate form: the one it states (`attention_route.run_forms`' resolved flag), else its
    run's (`generation.numerics`' forms)."""
    return generation.numerics().forms == "accurate" if accurate is None else accurate


def _product(a, b, *, interpret: bool, rows: bool):
    """The dot and its paired row reduction at the declared precision, each over its whole depth in one
    product, its terms summed as the product sums them."""
    rhs = b.ndim - 1 if rows else 0
    if interpret:
        from dew.nn.kernels.templates import product
        from dew.nn.precision import products_dtype

        batch = tuple(range(a.ndim - 1)) if rows else ()
        declared = product.declared(products_dtype(a, b), None, outputs=(jnp.float32,))
        return product.interpreted(declared, a, b, (((a.ndim - 1,), (rhs,)), (batch, batch)))
    from dew.algebra.error import triton_dot

    return jnp.sum(a * b, axis=-1) if rows else triton_dot(a, b, ieee=True)


def kernel_dot(a: jax.Array, b: jax.Array, interpret: bool) -> jax.Array:
    return _product(a, b, interpret=interpret, rows=False)


def kernel_rows(a: jax.Array, b: jax.Array, interpret: bool) -> jax.Array:
    return _product(a, b, interpret=interpret, rows=True)


interpreted_dot = functools.partial(kernel_dot, interpret=True)
interpreted_rows = functools.partial(kernel_rows, interpret=True)


def power_of_two(width: int) -> int:
    """Power-of-two head width padded with floor 16 (`pl.next_power_of_2`)."""
    from jax.experimental import pallas as pl

    return max(16, pl.next_power_of_2(width))


WIDEST_POWER = 256


def head_width(width: int) -> int:
    """TMA padded head width: power of two up to `WIDEST_POWER`, 64-column multiples past it."""
    return power_of_two(width) if width <= WIDEST_POWER else whole(width, 64)


def padded_side(param: Side, queries: int, keys: int, value_width: int, *, widened: bool = True) -> jax.Array:
    value = kept_value(param.value) if widened else param.value
    match kind_of(param):
        case Kind.HEAD:
            return jnp.pad(value, (0, power_of_two(value.shape[0]) - value.shape[0]))
        case Kind.QUERY:
            return jnp.pad(value, ((0, 0), (0, 0), (0, queries - value.shape[2])))
        case Kind.KEY:
            return jnp.pad(value, ((0, 0), (0, 0), (0, keys - value.shape[2])))
        case Kind.TILE:
            return jnp.pad(value, ((0, 0), (0, 0), (0, queries - value.shape[2]), (0, keys - value.shape[3])))
        case Kind.BAND:
            return jnp.pad(value, ((0, 0), (0, 0), (0, queries - value.shape[2]), (0, 0)))
        case Kind.OUTPUT:
            return jnp.pad(value, ((0, 0), (0, queries - value.shape[1]), (0, 0),
                                   (0, value_width - value.shape[3])))
        case Kind.WIDTH:
            return jnp.pad(value, ((0, 0), (0, value_width - value.shape[1])))


@dataclasses.dataclass(frozen=True)
class PaddedCall:
    """Attention call operands, spans, and hook sides padded to kernel block and head-width multiples; a call
    of packed keys' bits (`KeySpans.bits`) padded along its queries, none set past them."""

    query: jax.Array
    key: jax.Array
    value: jax.Array
    start: jax.Array
    end: jax.Array
    query_ids: jax.Array | None
    key_ids: jax.Array | None
    score_params: tuple[jax.Array, ...]
    output_params: tuple[jax.Array, ...]
    queries: int
    keys: int
    table: jax.Array | None = None
    page: int | None = None
    per_span: int = 1
    query_params: tuple[jax.Array, ...] = ()
    bits: jax.Array | None = None

    @property
    def key_rows(self) -> int:
        if self.table is None or self.page is None:
            return self.key.shape[1]
        return self.table.shape[1] * self.page

    def initial(self, start: Initial | None, fill: float) -> tuple | None:
        """Pad the resumed state to the query and value tiles of this walk."""
        if (state := walked_initial(start)) is None:
            return None
        return self.rows(state.m, fill), self.rows(state.total), self.values(state.acc)

    def values(self, array: jax.Array) -> jax.Array:
        return jnp.pad(self.rows(array), ((0, 0),) * 3 + ((0, self.value.shape[-1] - array.shape[-1]),))

    def rows(self, array: jax.Array, fill: float = 0.0) -> jax.Array:
        pad = [(0, 0), (0, 0), (0, self.query.shape[1] - array.shape[2]), *[(0, 0)] * (array.ndim - 3)]
        return jnp.pad(array, pad, constant_values=fill)


def padded_call(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks,
                block: int, table: jax.Array | None = None, *, query_block: int | None = None,
                by_position: bool = False, widths: Callable[[int], int] = power_of_two,
                pad_score: Callable = padded_side, pad_query: bool = True) -> PaddedCall:
    """The operands shared by a mainloop's launches. Keys and values fill whole `block`s; queries fill
    `query_block`s where given and the same blocks as the keys otherwise (unless `pad_query` is False, where
    a single-block short-query launch zero-fills trailing rows on load); score sides by `pad_score` (a
    backend's layout). Head widths round up under `widths` (a TMA family's `head_width`), the spans an
    interval a query unless the caller's programs read them `by_position` (`KeySpans.per_span`). A paged
    call's (`table`, its page table) `key` and `value` are its pools `[KV, P, page, D]`, flattened, padded
    in their widths alone: its keys are its table's slots, whole blocks where its page is."""
    queries, width = query.shape[1], query.shape[3]
    page = None if table is None else key.shape[2]
    keys, value_width = (key.shape[1] if table is None else table.shape[1] * key.shape[2]), value.shape[-1]
    padded_q, padded_k = whole(max(queries, 1), query_block or block), whole(max(keys, 1), block)
    padded_d, padded_dv = widths(width), widths(value_width)
    if table is not None and keys % block:
        # A row's pages padded to whole blocks with page 0, whose slots no span of the call reaches.
        if block % key.shape[2]:
            raise ValueError(f"a paged call's pages of {key.shape[2]} keys pad to no whole {block}-key block")
        table = jnp.pad(table, ((0, 0), (0, whole(keys, block) // key.shape[2] - table.shape[1])))

    def pad(array: jax.Array, count: int, columns: int | None = None) -> jax.Array:
        extra = count - array.shape[1]
        width = 0 if columns is None else columns - array.shape[-1]
        if not (extra or width):
            return array
        dims = [(0, 0)] * array.ndim
        dims[1] = (0, extra)
        if width:
            dims[-1] = (0, width)
        return jnp.pad(array, dims)

    def operand(array, columns):
        if table is None:
            return pad(array, padded_k, columns)
        flat = array.reshape(array.shape[0], -1, array.shape[-1])
        return pad(flat, flat.shape[1], columns)

    padded_key, padded_value = operand(key, padded_d), operand(value, padded_dv)
    # Intervals each of several queries' (a decode step's packed positions) stay a position each where the
    # caller's programs read them by position (`by_position`: the Mosaic forward's); an interval a query
    # elsewhere.
    if not by_position:
        spans = spans.per_query()
    start, end = ((spans.start, spans.end) if spans.per_span > 1
                  else (pad(spans.start, padded_q), pad(spans.end, padded_q)))
    padded_query = pad(query, padded_q, padded_d) if pad_query else query

    def rowed(ids: jax.Array | None, count: int) -> jax.Array | None:
        # One row of ids every row of the call shares, a row apiece: each launch reads a row's by its row,
        # its rows placed as the call's spans' are (an Explicit axis splitting them splits these alike).
        if ids is None or ids.shape[0] == spans.start.shape[0]:
            return None if ids is None else pad(ids, count)
        shape = (spans.start.shape[0], *ids.shape[1:])
        broadcast = jax.lax.broadcast_in_dim(ids, shape, tuple(range(ids.ndim)),
                                             out_sharding=rows_spec(spans.start, len(shape)))
        return pad(broadcast, count)

    return PaddedCall(padded_query, padded_key, padded_value, start, end,
                   rowed(spans.query_ids, padded_q), rowed(spans.key_ids, padded_k),
                   tuple(pad_score(param, padded_q, padded_k, padded_dv) for param in hooks.score.sides),
                   tuple(padded_side(param, padded_q, padded_k, padded_dv, widened=False)
                         for param in hooks.output.sides),
                   queries, keys, table, page, spans.per_span,
                   tuple(padded_side(
                       param, padded_q, padded_k,
                       widths(param.value.shape[-1]) if kind_of(param) is Kind.OUTPUT else padded_d,
                       widened=False) for param in hooks.query.sides),
                   None if spans.bits is None else padded_bits(spans.bits, padded_q))


def padded_bits(bits: jax.Array, queries: int) -> jax.Array:
    """Packed keys' bits `[B, W, Q]` (`KeySpans.bits`) at `queries` queries, a padding query seeing none."""
    return jnp.pad(bits, ((0, 0), (0, 0), (0, queries - bits.shape[2])))


def kept_dtype(dtype) -> str:
    """A hook parameter's dtype in the kernels: fp32 for a floating one (`padded_call`), else its own."""
    return "float32" if jnp.issubdtype(dtype, jnp.floating) else jnp.dtype(dtype).name


def kept_value(value: jax.Array) -> jax.Array:
    """A hook parameter's values as the kernels compute its hook on them, in `kept_dtype`."""
    return value.astype(kept_dtype(value.dtype))


def floating_params(params) -> list[int]:
    """The places of a hook's floating parameters, the ones it differentiates along."""
    return [index for index, param in enumerate(params) if jnp.issubdtype(param.dtype, jnp.floating)]


def differentiable(score_mod: Callable, q_pos, k_pos, params, floating: list[int]) -> Callable:
    """`score_mod` at the tile's coordinates as a function of its logits and its floating parameters
    (`floating`) alone, the others held: what `jax.vjp` takes."""
    def hooked(s, *wide):
        values = list(params)
        for index, value in zip(floating, wide, strict=True):
            values[index] = value
        return score_mod(s, q_pos, k_pos, *values)

    return hooked


class Split(NamedTuple):
    """Training forward split sums (`others`, `own`, `others_total`, `shift`)."""

    others: jax.Array
    own: jax.Array
    others_total: jax.Array
    shift: jax.Array


class Kept(enum.Enum):
    NONE = enum.auto()
    SPLIT = enum.auto()
    OUTPUT = enum.auto()


class OutputResiduals(NamedTuple):
    out: jax.Array
    peak: jax.Array
    total: jax.Array


def output_residuals_split(residuals: OutputResiduals) -> tuple[jax.Array, jax.Array, jax.Array, Split]:
    return (residuals.peak, residuals.total, jnp.full(residuals.peak.shape, -1, jnp.int32),
            output_split(residuals.out))


def output_split(out: jax.Array) -> Split:
    others = jnp.swapaxes(out, 1, 2).astype(jnp.float32)
    rows = jnp.zeros(others.shape[:-1], jnp.float32)
    return Split(others, rows, rows + 1.0, rows - 1.0)


def takes_output_residuals(hooks: Hooks, dtype, *, accurate: bool) -> bool:
    """Whether fast 16-bit training can reuse its forward output for D instead of split anchor sums."""
    return (jnp.dtype(dtype).itemsize == 2 and not accurate and hooks.initial is None and hooks.drop is None
            and hooks.output.fn is None)


DQ_GRADS = (Kind.HEAD, Kind.QUERY)
DKV_GRADS = (Kind.KEY, Kind.TILE, Kind.BAND)


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Gradients:
    query: jax.Array
    key: jax.Array
    value: jax.Array
    score_params: tuple[jax.Array, ...]
    initial: Initial | None


class BackwardRows(NamedTuple):
    anchor: jax.Array
    prior: jax.Array
    chosen: jax.Array
    delta: jax.Array
    lost: jax.Array
    denominator: jax.Array


def launch_cotangent(dout: jax.Array, dtype: DTypeLike, hooks: Hooks, totals: jax.Array) -> jax.Array:
    dout = dout.astype(dtype)
    if hooks.score.fn is None:
        return dout
    return jnp.where(jnp.swapaxes(totals, 1, 2)[..., None] > 0, dout, jnp.zeros((), dout.dtype))


def launch_arguments(query: jax.Array, key: jax.Array, value: jax.Array, call: PaddedCall, hooks: Hooks,
                     dout: jax.Array,
                     residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | OutputResiduals, *,
                     scale: float | None, output_shift: jax.Array | None = None,
                     offset: jax.Array | None = None) -> tuple[tuple, dict, tuple]:
    """Assemble padded `(arrays, params, (starts, cotangent))` for a backward mainloop launch."""
    batch, queries, heads, width = query.shape
    group, value_width = heads // key.shape[2], value.shape[-1]
    # The logits taken as the forward took them (`prescale`): every launch recomputes them from the query
    # taken by the power, at the scale left, and takes the gradients' cotangents at the call's whole scale
    # against the call's own keys and queries, so no factor of the power is taken back from a product.
    power, scale = prescale(query.dtype, width, scale)
    state = hooks.initial
    if state is None:
        nothing = jnp.zeros((batch, heads, queries), jnp.float32)
        starts = nothing - jnp.inf, nothing, nothing
        cotangent = None
    else:
        cotangent = jnp.swapaxes(dout.astype(jnp.float32), 1, 2)
        # The softmax's initial state: its maximum, denominator and its values' mean's product with the
        # cotangent, in fp32 (`attention_gradient.off_anchor_start`): `acc0 · dO` itself overflows where the
        # state's sums are near fp32's largest; its mean does not.
        total0 = state.total.astype(jnp.float32)
        over = jnp.where(total0 > 0, 1.0 / jnp.where(total0 > 0, total0, 1.0), 0.0)
        mean0 = state.acc.astype(jnp.float32) * over[..., None]
        starts = state.m.astype(jnp.float32), total0, jnp.sum(mean0 * cotangent, axis=-1)
    padded_dout = jnp.pad(dout, ((0, 0), (0, call.query.shape[1] - queries), (0, 0),
                                 (0, call.value.shape[-1] - value_width)))
    # Keep span operands before the optional saved tensors so tuning always fills the same intervals.
    operands = (call.query, call.key, call.value, padded_dout, call.start, call.end, call.query_ids,
                call.key_ids, call.score_params, *(call.rows(start) for start in starts))
    kinds = kinds_of(hooks.score.sides)
    dtypes = tuple(kept_dtype(param.value.dtype) for param in hooks.score.sides)
    offset_rows = None if offset is None else call.rows(offset.astype(jnp.float32))
    if isinstance(residuals, OutputResiduals):
        assert output_shift is not None
        maximum = call.rows(residuals.peak.astype(jnp.float32))
        forward_total = call.rows(residuals.total.astype(jnp.float32))
        arrays = (*operands, maximum, None, None, output_shift, residuals.out, None, None, forward_total,
                  offset_rows)
    else:
        maxima, totals, anchors, split = residuals
        key_index = call.rows(anchors.astype(jnp.int32))
        others = call.values(split.others.astype(jnp.float32))
        own, others_total = call.rows(split.own), call.rows(split.others_total)
        shift = call.rows(split.shift.astype(jnp.float32))
        # The anchor key's value row for each query, `[B, Qp, H, Dvp]`, a key head's for its query heads;
        # zero for a query with no anchor key (-1, `output_split`'s).
        places = jnp.swapaxes(key_index, 1, 2)[..., None]
        anchor_value = jnp.take_along_axis(jnp.repeat(call.value, group, axis=2), jnp.maximum(places, 0),
                                           axis=1)
        anchor_value = jnp.where(places >= 0, anchor_value, 0)
        maximum = call.rows(maxima.astype(jnp.float32))
        arrays = (*operands, maximum, key_index, anchor_value, shift, others, own, others_total,
                  call.rows(totals.astype(jnp.float32)), offset_rows)
    params = {"score_mod": hooks.score.fn, "score_kinds": kinds, "score_dtypes": dtypes, "scale": scale,
              "prescale": power}
    if call.bits is not None:
        # A call of packed keys' bits (`KeySpans.bits`): a launch reading them takes them by name, one that
        # reads none refuses the call before it (a mainloop's admission) or fails here, never reads its
        # interval alone.
        params["bits"] = call.bits
    return arrays, params, (starts, cotangent)


def value_shift(dout: jax.Array, value: jax.Array, hooks: Hooks) -> jax.Array:
    """Scale each row and key head by the excess binades of its dO·V bound over 2^126.
    A channel contributes its largest absolute cotangent across grouped heads and queries
    times its largest absolute value across keys and the initial mean. Normalize both
    vectors before their dot so computing the bound itself cannot overflow. The shift is
    common to a key head's queries, allowing one restoration after their gradients sum.
    """
    batch, queries, heads, width = dout.shape
    kv_heads = value.shape[2]
    group = heads // kv_heads

    def channels(x: jax.Array, axes: tuple[int, ...]) -> jax.Array:
        return jnp.max(jnp.abs(x.astype(jnp.float32)), axis=axes, initial=0.0)

    cotangents = channels(dout.reshape(batch, queries, kv_heads, group, width), (1, 3))
    values = channels(value, (1,))
    initial = hooks.initial
    if initial is not None and not initial.valueless:
        total = initial.total.astype(jnp.float32)[..., None]
        mean = initial.acc.astype(jnp.float32) / jnp.where(total > 0, total, 1)
        values = jnp.maximum(values, channels(mean.reshape(batch, kv_heads, group, queries, width), (2, 3)))
    lead_o, lead_v = binade_of(jnp.max(cotangents, axis=-1)), binade_of(jnp.max(values, axis=-1))
    held = jnp.sum(power2(cotangents, -lead_o[..., None]) * power2(values, -lead_v[..., None]), axis=-1)
    shift = jnp.maximum(binade_of(held) + lead_o + lead_v - 126, 0)
    return jax.lax.stop_gradient(shift).astype(jnp.int32)


def shifted(x: jax.Array, shift: jax.Array) -> jax.Array:
    """`x * 2^shift` in `x`'s dtype, `x` itself bit for bit where the shift is 0 (a subnormal on a process
    that flushes them included)."""
    return jnp.where(shift == 0, x, power2(x, shift).astype(x.dtype))


def raised_sum(grad: jax.Array, shift: jax.Array, axes: tuple[int, ...], *, most: int | None = None,
               accurate: bool = ACCURATE) -> jax.Array:
    """`grad` fp32, each part `2^shift` beneath its truth (`shift` int32, at least 0, broadcast against it),
    raised and summed over `axes` (kept): a part apiece exactly (`shifted`) where it sums none; else, in a
    fast call, the raised parts' fp32 sum (the reference's); in an `accurate` one the exact sum of the
    raised parts rounded once (`aligned.aligned_sum`), so parts past fp32's largest that
    cancel give what they cancel to (two rows' `±2^252` under a shared bias 0, where each raised first was
    `±inf` and their sum NaN), a part at its own scale keeps its bits beside a larger one's, and normal parts
    that cancel to a subnormal keep it where fp32's sum flushes it (XLA's CPU, `bodies.subnormals`). Its
    factor `2^shift` three powers of two each within fp32's normals (at most `2^87`: a shift of 258 at most,
    both a row's values and its cotangent infinite, 257 one of them), so a part of 0 raised is 0, never
    `0 * inf`."""
    if not axes:
        return shifted(grad, shift)
    if not accurate:
        return jnp.sum(shifted(grad, shift), axis=axes, keepdims=True)
    shift = jnp.broadcast_to(shift, jnp.broadcast_shapes(shift.shape, (1,) * grad.ndim))
    axes = normalize_axis_tuple(axes, grad.ndim)
    # The sum is elementwise over every other axis: taken a slab of one of them at a time where its digits
    # would hold more than `most` entries at once (`RAISED_ELEMENTS` where None, bounding peak scratch
    # memory for wide tile-bias gradients), along the kept axis whose divisors give the fewest slabs that fit
    # (every slab of one size; the cap best effort where no axis's do).
    most = RAISED_ELEMENTS if most is None else most
    kept = [axis for axis in range(grad.ndim) if axis not in axes and grad.shape[axis] > 1]
    if not kept or grad.size <= most:
        return _raised(grad, shift, axes)
    slabs, axis = _slab_axis(grad.size, {axis: grad.shape[axis] for axis in kept}, most)

    def split(x):
        # `x` in `slabs` along `axis`, the slab its leading axis; one of no extent there each slab's whole.
        if x.shape[axis] == 1:
            return jnp.broadcast_to(x, (slabs, *x.shape))
        return jnp.moveaxis(x.reshape(*x.shape[:axis], slabs, x.shape[axis] // slabs, *x.shape[axis + 1:]),
                            axis, 0)

    # A slab at a time (`lax.map`, a loop), so one slab's digits are live at once.
    pieces = jax.lax.map(lambda parts: _raised(parts[0], parts[1], axes), (split(grad), split(shift)))
    merged = jnp.moveaxis(pieces, 0, axis)
    return merged.reshape(*merged.shape[:axis], -1, *merged.shape[axis + 2:])


RAISED_ELEMENTS = 1 << 24
"""The most entries `raised_sum` sums aligned at once: its digits hold about 44 bytes an entry (`aligned`'s
levels of int32), so 0.7 GiB a slab."""


def _slab_axis(size: int, extents: dict[int, int], most: int) -> tuple[int, int]:
    """The slab count and axis of `extents` (axis: extent) to sum `size` entries in, `most` or fewer a slab:
    the fewest slabs of equal size (a divisor of its extent) that fit, over every axis; where no axis's do,
    the axis of most slabs, each its extent's one, the least a slab holds."""
    wanted = -(-size // most)
    fitting = [(min(count for count in range(wanted, extent + 1) if extent % count == 0), axis)
               for axis, extent in extents.items() if extent >= wanted]
    if fitting:
        return min(fitting)
    axis = max(extents, key=extents.__getitem__)
    return extents[axis], axis


def _raised(grad: jax.Array, shift: jax.Array, axes: tuple[int, ...]) -> jax.Array:
    """`raised_sum`'s exact sum of `grad`'s parts raised by `2^shift` over `axes` (kept)."""
    one = jnp.ones((), jnp.float32)
    third = shift // 3
    factors = (power2(one, third), power2(one, third), power2(one, shift - 2 * third))
    return aligned_sum([(grad, *factors)], axis=axes)


def hook_gradient(grad: jax.Array, shift: jax.Array, param: Side, *, accurate: bool = ACCURATE) -> jax.Array:
    """A score hook parameter's gradient from a launch's fp32 parts, a batch row's and query head's each
    (`[B, H, ...]`; a head's partial sums `[., B, H, 1]`) beneath their shift `[B, H]` (`beneath_shift`):
    raised and summed over the rows and heads `param` shares (`shared_place`; a head's over every row and
    partial sum) at once (`raised_sum`), in its own shape. Every launch writes a row's and head's apiece, so
    no sum across rows precedes the one that takes each at its own scale."""
    if param.axes == Kind.HEAD:
        return raised_sum(grad, shift[None, :, :, None], (0, 1), accurate=accurate)[
            0, 0, :param.value.shape[0], 0]
    laid = shift.reshape(*shift.shape, *(1,) * (grad.ndim - 2))
    shared = tuple(axis for axis in (0, 1) if param.value.shape[axis] == 1 and grad.shape[axis] > 1)
    return raised_sum(grad, laid, shared, accurate=accurate)


def beneath_shift(dout: jax.Array, value: jax.Array,
                  residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | OutputResiduals,
                  hooks: Hooks) -> tuple[jax.Array, jax.Array, tuple, Hooks]:
    """Scale values and saved sums together, once per key head. A compact
    output is scaled inside its row reduction (`attention_gradient.output_delta`).
    """
    shift = value_shift(dout, value, hooks)
    by_head = jnp.repeat(shift, dout.shape[2] // shift.shape[1], axis=1)
    if not isinstance(residuals, OutputResiduals):
        maxima, totals, anchors, split = residuals
        residuals = (maxima, totals, anchors,
                     split._replace(others=shifted(split.others, -by_head[:, :, None, None])))
    if hooks.initial is not None:
        hooks = dataclasses.replace(hooks, initial=dataclasses.replace(
            hooks.initial, acc=shifted(hooks.initial.acc, -by_head[:, :, None, None])))
    # A branch returning V must copy it even on an identity path. Select per head
    # so XLA can consume V directly and keep the original bits at zero shift.
    return by_head, shifted(value, -shift[:, None, :, None]), residuals, hooks


def _initial_gradients(state: Initial, starts: tuple[jax.Array, jax.Array, jax.Array], peak: jax.Array,
                       total: jax.Array, mass: jax.Array, delta: jax.Array, low: jax.Array, lost: jax.Array,
                       cotangent: jax.Array, restored: Callable[[jax.Array], jax.Array]) -> Initial:
    """`gradients`' initial state's gradients from the launch's softmax rows (its maximum `peak`, total,
    the keys' `mass`, D and what its roundings lost) and the state's terms `starts`, those the values read
    raised by `restored` (`beneath_shift`)."""
    # The initial state as one more softmax term, its weight exp(m0 - m) / T and value acc0 / total0:
    # each gradient divides by T first and takes the factor exp(m0 - m) last, so a state that weighs
    # little beside the keys (a subnormal factor) is rounded once there, as the reference rounds it.
    # Bounded as the launch's own carried factor is (`attention_gradient.below`): the forward's
    # maximum is the state's too, whatever its rounding.
    carried = jnp.exp(jnp.minimum(starts[0] - peak, 0.0))
    factor = jnp.where((total > 0) & jnp.isfinite(starts[0]), carried, 0.0)
    inverse = jnp.where(total > 0, 1.0 / jnp.where(total > 0, total, 1.0), 0.0)
    # Its maximum's cotangent, that term's score cotangent, taken whole as the reference's derivative
    # takes it; exactly 0 for a query that read only its state, whose output its maximum leaves unmoved.
    # Its weight before any product, as the launch takes it (`attention_gradient.refinement`).
    # Less D's rounded parts: a state that holds nearly all the weight has `starts[2]` and D equal in fp32
    # where they differ by D's refinement alone.
    moved = (((starts[2] - delta) - low) - lost) * ((starts[1] * factor) * inverse)
    # Its denominator's: D over T in one division, matching the reference's rounding rather than multiplying
    # D by T's rounded inverse.
    share = jnp.where(total > 0, delta / jnp.where(total > 0, total, 1.0), 0.0)
    # Its product with the state's factor, below fp32's least normal where the state's denominator is
    # large or its maximum lies far under the walk's, kept on a CPU, which flushes the share, the factor
    # and their product: split the factor as two normal halves `exp(d / 2)`.
    held = (total > 0) & jnp.isfinite(starts[0])
    half = jnp.where(held, jnp.exp(jnp.minimum(starts[0] - peak, 0.0) * 0.5), 0.0)

    def weighed_by(*, flushing: bool) -> jax.Array:
        if not flushing:
            return share * factor
        # `delta * half * half / total` with D raised from its bits until its products stay normal,
        # divided and lowered in one rounding (`lowered_divide`).
        nonzero = (binade_of(delta) > -1024) & (binade_of(half) > -1024) & (total > 0)
        binades = binade_of(delta) + 2 * binade_of(half)
        ceiling = jnp.maximum(126 - binade_of(delta), 0)
        raised = jnp.where(nonzero, jnp.clip(-124 - binades, 0, ceiling), 0)
        numerator = raised_exactly(delta, raised) * half * half
        divisor = jnp.where(total > 0, total, 1.0)
        return jnp.where(nonzero, lowered_divide(numerator, divisor, raised), 0.0)
    from dew.nn.kernels.templates import bodies

    weighed = bodies.subnormals(weighed_by, delta.dtype)
    # In the state's own structure, its static marks with it (`Initial.valueless`).
    return dataclasses.replace(
        state, m=restored(jnp.where(mass > 0, moved, 0.0)).astype(state.m.dtype),
        total=restored(-weighed).astype(state.total.dtype),
        acc=((cotangent * inverse[..., None]) * factor[..., None]).astype(state.acc.dtype))


def gradient_operands(query, key, value, spans, hooks, dout, residuals, *, block, scale, prepare=padded_call,
                      compact: bool = False, offset: jax.Array | None = None):
    """Prepare backward operands once. Both the query-only and full result restore the same
    per-head powers, query scale, dtype and unpadded boundaries."""
    hooks = Hooks() if hooks is None else hooks
    walked_initial(hooks.initial)
    if hooks.output.fn is not None:
        raise ValueError("the backward takes the output before the output hook (`backward`'s docstring)")
    # A launch takes `OutputResiduals` whole where it is `compact` and the call has no initial state or
    # dropout; elsewhere they go as the split sums they mean.
    whole = compact and hooks.initial is None and hooks.drop is None
    if isinstance(residuals, OutputResiduals) and not whole:
        residuals = output_residuals_split(residuals)
    totals = residuals.total if isinstance(residuals, OutputResiduals) else residuals[1]
    dout = launch_cotangent(dout, query.dtype, hooks, totals)
    shift, value, residuals, hooks = beneath_shift(dout, value, residuals, hooks)
    call = prepare(query, key, value, spans, hooks, block)
    # An offset is in D's units, so it takes the values' shift as D does.
    offset = None if offset is None else shifted(offset.astype(jnp.float32), -shift[..., None])
    arrays, params, (starts, cotangent) = launch_arguments(query, key, value, call, hooks, dout, residuals,
                                                           scale=scale, output_shift=shift, offset=offset)
    return arrays, params, (shift, hooks, starts, cotangent)


def _shifted_heads(shift, *arrays):
    """[B, T, H, D] arrays raised by their heads' shifts, grouped keys by their key head's: an elementwise
    select (`shifted`) that XLA fuses into each array's slice and cast, where a conditional's unshifted side
    copied every gradient whole on an ordinary call."""
    return tuple(shifted(x, shift[:, None, ::shift.shape[1] // x.shape[2], None]) for x in arrays)


def query_gradient(launch, query, key, value, spans, hooks, dout, residuals, *, block, scale, prepare,
                   compact: bool = False, offset: jax.Array | None = None):
    arrays, params, (shift, *_) = gradient_operands(
        query, key, value, spans, hooks, dout, residuals, block=block, scale=scale, prepare=prepare,
        compact=compact, offset=offset)
    dq = launch(*arrays, **params)[0]
    return _shifted_heads(shift, dq)[0][:, :query.shape[1], :, :query.shape[-1]].astype(query.dtype)


@overload
def gradients(launch: Callable, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
              hooks: Hooks | None, dout: jax.Array, residuals: tuple, *, block: int,
              scale: float | None = None, rounded: bool = True, prepare: Callable = padded_call,
              certify: Literal[False] = False, compact: bool = False,
              offset: jax.Array | None = None, accurate: bool = ACCURATE) -> Gradients:
    ...


@overload
def gradients(launch: Callable, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
              hooks: Hooks | None, dout: jax.Array, residuals: tuple, *, block: int,
              scale: float | None = None, rounded: bool = True,
              prepare: Callable = padded_call, certify: Literal[True],
              compact: bool = False, offset: jax.Array | None = None,
              accurate: bool = ACCURATE) -> tuple[Gradients, BackwardRows]:
    ...


def gradients(launch: Callable, query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
              hooks: Hooks | None, dout: jax.Array,
              residuals: tuple[jax.Array, jax.Array, jax.Array, Split] | OutputResiduals, *, block: int,
              scale: float | None = None, rounded: bool = True,
              prepare: Callable = padded_call, certify: bool = False, compact: bool = False,
              offset: jax.Array | None = None, accurate: bool = ACCURATE
              ) -> Gradients | tuple[Gradients, BackwardRows]:
    """Run backward mainloop `launch`, restore per-head shifts, reduce score-hook and initial gradients,
    and slice outputs back to unpadded shapes."""
    arrays, params, held = gradient_operands(
        query, key, value, spans, hooks, dout, residuals, block=block, scale=scale, prepare=prepare,
        compact=compact, offset=offset)
    found, rows = restored_gradients(launch(*arrays, **params), query, key, value, held, rounded=rounded,
                                     certify=certify, accurate=accurate)
    return found if rows is None else (found, rows)


def restored_gradients(outputs, query, key, value, held, *, rounded: bool, certify: bool = False,
                       accurate: bool = ACCURATE):
    """Restore the gradients from a launch prepared by `gradient_operands`, its sums exact in an `accurate`
    call alone (`raised_sum`)."""
    shift, hooks, starts, cotangent = held
    state = hooks.initial
    batch, queries, heads, width = query.shape
    keys, kv_heads, value_width = key.shape[1], key.shape[2], value.shape[-1]
    group = heads // kv_heads
    # A certify form's launch returns last the D `split_delta` took (`BackwardRows.prior`).
    outputs, prior = (outputs[:-1], outputs[-1]) if certify else (outputs, None)
    dq, *softmax, chosen = outputs[:8]
    split = 8 + sum(kind in DQ_GRADS for kind in kinds_of(hooks.score.sides))
    dq_grads = iter(outputs[8:split])
    dk, dv, *key_grads = outputs[split:]
    delta, anchor, peak, total, mass, lost = (array[:, :, :queries] for array in softmax)
    rows = None if prior is None else BackwardRows(
        anchor, prior[:, :, :queries], chosen[:, :, :queries], delta, lost, total)
    if dk.shape[2] != kv_heads:
        # Sum each group's parts in their shared units, then raise dK once.
        dk, dv = (g.reshape(batch, g.shape[1], kv_heads, group, g.shape[-1]).sum(axis=3)
                  for g in (dk, dv))
    dq, dk = _shifted_heads(shift, dq[:, :queries, :, :width], dk[:, :keys, :, :width])
    grads = []
    for param in hooks.score.sides:
        match kind_of(param):
            case Kind.HEAD:
                part = next(dq_grads)
            case Kind.QUERY:
                part = next(dq_grads)[:, :, :queries]
            case Kind.TILE:
                part = key_grads.pop(0)[:, :, :queries, :keys]
            case Kind.BAND:
                part = key_grads.pop(0)[:, :, :queries]
            case Kind.KEY:
                part = key_grads.pop(0)[:, :, :keys]
            case Kind.OUTPUT:
                raise ValueError("a score hook takes no output parameter")
            case _:
                continue
        grads.append(hook_gradient(part, shift, param, accurate=accurate))
    if state is None:
        initial = None
    else:
        assert cotangent is not None
        # D and what its two roundings lost, its refinement's (`lost`, `gradient.dq_finish`) and, in an
        # accurate call, its anchor's sum: the state's gradients alone read them.
        delta, low = two_sum(anchor, delta) if accurate else (anchor + delta, jnp.zeros_like(delta))
        initial = _initial_gradients(
            state, starts, peak, total, mass, delta, low, lost, cotangent,
            functools.partial(shifted, shift=shift[:, :, None]))
    # Unrounded (`rounded` False), dK and dV stay in at least fp32 for a caller that sums them across
    # shards first and rounds once (`attention_route.attend`'s `operand_dtypes`).
    key_dtype, value_dtype = ((key.dtype, value.dtype) if rounded
                              else (at_least_fp32(key.dtype), at_least_fp32(value.dtype)))
    found = Gradients(dq.astype(query.dtype), dk.astype(key_dtype),
                      dv[:, :keys, :, :value_width].astype(value_dtype),
                      tuple(grad.astype(param.value.dtype) for grad, param in zip(grads, hooks.score.sides,
                                                                                  strict=True)),
                      initial)
    return found, rows
