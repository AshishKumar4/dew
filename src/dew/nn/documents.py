"""Packed documents in attention: which keys each query's document holds, as
the mask a dense kernel reads or the offsets of a fused kernel's packed
sequences. A call's own documents are one `[B, S]` array of segment ids,
another sequence's keys numbered apart from its queries a `CrossDocuments`.
"""

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew.layout import document_firsts, document_starts, prefix_max
from dew.mesh import whole_along
from dew.nn.precision import widened

from .scatter import gather_positions
from .sharding import placed_alike, placed_like, row_shards, rows_put
from .visibility import visible


class CrossDocuments(NamedTuple):
    """The packed documents of a call whose keys are not its queries
    (cross-attention): `query` `[B, Q]` and `key` `[B, K]` ids, each query
    reading the keys of its own document, 0 as padding, which reads nothing
    and is read by nothing; ids are nonnegative. FlashAttention runs each
    row's documents as its packed sequences, which needs the keys in
    ascending id order, padding after them; the queries it orders itself.

    Under causality or a window, a document's queries are its last keys, in
    order: the last query reads up to the document's last key, the one before
    it one key less (FlashAttention's alignment of a sequence's queries to the
    bottom right of its keys). A cache call is one: its tokens were appended
    after the keys its row held (`cross_document_mask`)."""

    query: jax.Array
    key: jax.Array


def document_ids(segment_ids) -> tuple[jax.Array, jax.Array]:
    """The query's and the key's ids of `segment_ids`, one `[B, S]` array of a
    call's own documents or a `CrossDocuments`, the two in one dtype (their
    promotion), so an id names one document on both sides however it is
    ordered, and over the rows both share (a side of one row every row's, as
    its other's rows read it)."""
    if isinstance(segment_ids, CrossDocuments):
        queries, keys = jnp.asarray(segment_ids.query), jnp.asarray(segment_ids.key)
        common = jnp.promote_types(queries.dtype, keys.dtype)
        rows = np.broadcast_shapes(queries.shape[:1], keys.shape[:1])
        return (jnp.broadcast_to(queries.astype(common), rows + queries.shape[1:]),
                jnp.broadcast_to(keys.astype(common), rows + keys.shape[1:]))
    return jnp.asarray(segment_ids), jnp.asarray(segment_ids)


def document_begins(segment_ids: jax.Array, real: jax.Array) -> jax.Array:
    """Each token's document's first slot `[B, S]` in rows of `segment_ids` whose documents each run
    together, as a packed row's do, its `real` tokens alone opening one (`layout.document_starts`: a padding
    slot opens none, nor does a document's token after it): the running maximum of the slots one opens
    (`prefix_max`, kept parallel on a mesh splitting the sequence), a row's first slot's 0."""
    ids = jnp.asarray(segment_ids)
    opens = document_starts(ids, jnp.broadcast_to(jnp.asarray(real, bool), ids.shape))
    return jnp.asarray(prefix_max(jnp.where(opens, jnp.arange(ids.shape[1], dtype=jnp.int32), 0), axis=1))


def document_mask(segment_ids) -> jax.Array:
    """Keep each packed document to itself: `[B, Q, K]` boolean.

    A query sees a key when they carry the same segment id (`document_ids`).
    Segment 0 is padding, which sees nothing and is seen by nothing. This is
    the mask every kernel but splash and the pallas flash kernel reads for
    `segment_ids`; those two compare the ids per block.
    """
    return _spanned(segment_ids)


def with_documents(mask, segment_ids):
    """`mask` narrowed to each packed document's own keys, `[B, 1, Q, K]`."""
    inside = document_mask(segment_ids)[:, None]
    return inside if mask is None else jnp.logical_and(mask, inside)


def within_documents(values: jax.Array, begins: jax.Array) -> jax.Array:
    """Each token's sum of `values` `[B, S, ...]` over its document up to it, `begins` `[B, S]` marking each
    document's first token: a sum that restarts at each, one associative scan. A later document's sums never
    pass through an earlier one's, so a difference of two within a document keeps the document's own digits
    (a running sum across documents took them from the row's prefix)."""
    def combined(first: tuple, second: tuple) -> tuple:
        (opened, summed), (opens, adds) = first, second
        restarts = opens.reshape(*opens.shape, *(1,) * (adds.ndim - opens.ndim))
        return opened | opens, jnp.where(restarts, adds, summed + adds)

    return jax.lax.associative_scan(combined, (begins, values), axis=1)[1]


def document_offsets(segment_ids, max_segments: int) -> jax.Array:
    """FlashAttention's cumulative offsets, `[B * (max_segments + 1) + 1]`, of
    packed rows `segment_ids` `[B, S]` whose documents run in ascending id
    order with padding (0) after them: each row's documents 1 to
    `max_segments` in turn, then its padding, a document the row lacks an
    empty sequence. The queries and the keys of `CrossDocuments` so give one
    sequence each for every document, in the same order."""
    ids = jnp.arange(1, max_segments + 2) % (max_segments + 1)
    counts = jnp.sum(segment_ids[:, None, :] == ids[None, :, None], axis=-1, dtype=jnp.int32)
    return jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(counts.reshape(-1), dtype=jnp.int32)])


def own_runs(segment_ids: jax.Array, runs: int) -> tuple[jax.Array, jax.Array]:
    """Each row's runs of one id in a call's own `segment_ids` `[B, S]`, its documents and the padding after
    them, whatever their ids: whether each token begins one `[B, S]`, and each run's first token `[B, runs]`
    (`document_firsts`: `S` past a row's last), at most `runs` a row. The packed sequences FlashAttention and
    cuDNN run a call's own documents as (`attention.flash_attention`, `packed_runs`)."""
    changes = segment_ids[:, 1:] != segment_ids[:, :-1]
    # Each row's first token, placed as its ids lie (an Explicit axis splitting the rows splits it alike).
    begins = jnp.concatenate([jnp.ones_like(segment_ids[:, :1], dtype=bool), changes], axis=1)
    return begins, document_firsts(begins, runs)


def packed_runs(segment_ids: jax.Array, runs: int) -> tuple[jax.Array, jax.Array]:
    """A call's own documents' runs (`own_runs`) as cuDNN's packed sequences take them
    (`fused_attention_stablehlo.dot_product_attention`'s `q_offsets` and `q_seqlen`): each run's first token
    `[B, runs + 1]` and its length `[B, runs]`, in order, -1 past a row's last."""
    length = segment_ids.shape[1]
    firsts = own_runs(segment_ids, runs)[1]
    ends = jnp.concatenate([firsts[:, 1:], jnp.full_like(firsts[:, :1], length)], axis=1)
    held = firsts < length
    offsets = jnp.pad(jnp.where(held, firsts, -1), ((0, 0), (0, 1)), constant_values=-1)
    return offsets, jnp.where(held, ends - firsts, -1)


def _padding_last(ids: jax.Array) -> jax.Array:
    """`ids` ordered with padding (0) after every document: each id less one as an unsigned word of its
    own width, so padding wraps to the largest and no two documents' ids meet."""
    ids = jnp.asarray(ids)
    word = jnp.dtype(f"uint{8 * ids.dtype.itemsize}")
    return ids.astype(word) - jnp.asarray(1, word)


def searched_rows(ordered: jax.Array, wanted: jax.Array, side: str) -> jax.Array:
    """Insertion positions in each ordered row, for that row's keys or keys shared by all rows.

    Unroll the binary search into one program. A loop would launch kernels at every level of the
    search for a query's keys or a chunk's document.
    """
    search = functools.partial(jnp.searchsorted, side=side, method="scan_unrolled")
    return jax.vmap(search, in_axes=(0, None if wanted.ndim == 1 else 0))(ordered, wanted)


def query_order(ids: jax.Array) -> jax.Array:
    """The stable permutation `[B, Q]` that puts each row's queries `ids` in document order, padding
    last: the order FlashAttention's packed sequences take them in, and the one their ranks come
    from (`aligned_places`)."""
    return jnp.argsort(_padding_last(ids), axis=-1, stable=True)


def searched_ids(segment_ids) -> tuple[jax.Array, jax.Array]:
    """The query's and the key's ids (`document_ids`), the keys' whole over the keys where an Explicit axis
    splits them (`mesh.whole_along`), which a search or a sort in their order reads along; the queries' as
    they lie."""
    queries, keys = document_ids(segment_ids)
    return queries, whole_along(keys, 1)


def held_keys(segment_ids: CrossDocuments) -> jax.Array:
    """How many keys each query's document holds in its row, `[B, Q]`, searched in the keys'
    ascending order (`CrossDocuments`), which needs no sort."""
    queries, keys = searched_ids(segment_ids)
    ordered, wanted = _padding_last(keys), _padding_last(queries)
    return searched_rows(ordered, wanted, "right") - searched_rows(ordered, wanted, "left")


def holds_keys(segment_ids: CrossDocuments) -> jax.Array:
    """Whether each query's document holds any key in its row, `[B, Q]`, whatever order the keys stand
    in: the keys sorted first (`held_keys` reads them in ascending order), a padding query (0) holding
    none."""
    queries, keys = searched_ids(segment_ids)
    ordered, wanted = jnp.sort(_padding_last(keys), axis=-1), _padding_last(queries)
    found = searched_rows(ordered, wanted, "right") > searched_rows(ordered, wanted, "left")
    return (queries != 0) & found


def aligned_places(segment_ids: CrossDocuments) -> jax.Array:
    """Each query's place among its document's keys under causality or a window, `[B, Q]`: a document's
    query of rank r among its Q queries sits at rank K - Q + r among its K keys (`CrossDocuments`), its
    document's keys counted (`held_keys`) and its rank read (`query_ranks`)."""
    queries, _ = document_ids(segment_ids)
    return held_keys(segment_ids) + query_ranks(queries)


def query_ranks(queries: jax.Array) -> jax.Array:
    """Each query's rank among its document's queries less their count, `[B, Q]`: r - Q for a document's
    query of rank r among its Q (`aligned_places`). Its rank and its document's count read every query of its
    row, derived over each row's queries whole (`mesh.whole_along`: a sort takes no split dimension), its
    rows as they lie, and laid back as the queries lie (`placed_like`), each device's own queries' ranks
    alone."""
    whole = whole_along(queries, 1)
    order = query_order(whole)
    ordered = jnp.take_along_axis(_padding_last(whole), order, axis=-1)
    first = searched_rows(ordered, ordered, "left")
    count = searched_rows(ordered, ordered, "right") - first
    # A query's rank among its document's queries less their count, put back in the queries' order.
    placed = rows_put(jnp.zeros_like(order), (jnp.arange(whole.shape[0])[:, None], order),
                      jnp.arange(whole.shape[-1])[None, :] - first - count)
    return placed_like(placed, queries)


def cross_document_mask(segment_ids: CrossDocuments, *, causal: bool,
                        sliding_window: int | None) -> jax.Array:
    """`[B, 1, Q, K]`: each query's document's keys (`document_mask`), under causality and a window
    aligned to the document's last key (`aligned_places`); causality keeps the keys at or before a
    query's place, a window of w the w - 1 before it, or without causality those within w - 1 of it
    (`dew.nn.visibility.window_sides`). A key's rank in its document is its distance from the
    document's first key, the keys running in ascending id order."""
    # Elementwise over the keys' ranks, not the spans' sorted search, which takes no batch-sharded ids
    # under explicit sharding (test_parallelism_matrix's data4_explicit).
    _, keys = searched_ids(segment_ids)
    ordered = _padding_last(keys)
    key_rank = jnp.arange(keys.shape[-1])[None, :] - searched_rows(ordered, ordered, "left")
    keep = document_mask(segment_ids) & visible(aligned_places(segment_ids)[:, :, None], key_rank[:, None, :],
                                                 causal=causal, window=sliding_window)
    return keep[:, None]


def _spanned(segment_ids) -> jax.Array:
    """The keys each query of a call of documents `segment_ids` sees by its documents alone, `[B, Q, K]`:
    every key in reach, the ids keeping each query to its own, padding none, as spans
    (`attention_masks.dense`)."""
    from dew.nn.attention_masks import KeySpans, dense

    queries, keys = document_ids(segment_ids)
    end = jnp.where(queries == 0, 0, keys.shape[1]).astype(jnp.int32)
    return dense(KeySpans(jnp.zeros_like(end), end, queries, keys, keys.shape[1], "spans"))


class DocumentWindows(NamedTuple):
    """A packed row's compressed windows document by document (`document_windows`): each document's
    complete windows of `rate` of its real tokens from its first, as the document alone pools them,
    one entry after another, `S // rate` entries a row whatever its documents hold."""

    sources: jax.Array
    """`[B, T, rate]`: the row's index of each entry's tokens."""
    first: jax.Array
    """`[B, T]`: the entry is its document's first window, which overlaps no earlier one."""
    live: jax.Array
    """`[B, T]`: the entry is a document's complete window, not a slot past the row's last."""
    document: jax.Array
    """`[B, T]`: the entry's document."""
    window: jax.Array
    """`[B, T]`: the entry's index among its document's windows."""
    query_document: jax.Array
    """`[B, S]`: each token's document."""
    query_rank: jax.Array
    """`[B, S]`: each token's rank among its document's real tokens."""

    def gathered(self, x):
        """`x` `[B, S, F]` at each entry's tokens, `[B, T, rate, F]`."""
        batch, entries, rate = self.sources.shape
        return gather_positions(x, self.sources.reshape(batch, entries * rate)).reshape(
            batch, entries, rate, x.shape[-1])

    def origins(self, places):
        """Each entry's rotary origin `[B, T]`: its window's first token's place (`Coordinates.places`),
        where its document's queries that read it rotate."""
        held = jnp.broadcast_to(jnp.asarray(places), self.query_rank.shape)
        return jnp.take_along_axis(held, self.sources[:, :, 0], axis=1)

    def visible(self, rate: int):
        """Which entries each query may attend, `[B, S, T]`: its own document's whose window closed at
        or before it, by its rank there, as `entries_visible` reads a document alone."""
        closed = self.window[:, None, :] < (self.query_rank[:, :, None] + 1) // rate
        return self.live[:, None, :] & (self.document[:, None, :] == self.query_document[:, :, None]) & closed


def document_windows(segments, valid, rate: int) -> DocumentWindows:
    """The compressed windows of a row of `segments` `[B, S]`, its real tokens where `valid` marks them,
    each document's pooled from its own first real token on (`DocumentWindows`): the row's real tokens
    in document order, each document's in its own, each window opening at a multiple of `rate` among
    its document's and closed by a real token of it `rate - 1` later; a document's partial last window
    pools nothing, as the stateless path drops a row's."""
    segments = jnp.asarray(segments)
    real = jnp.ones_like(segments, dtype=bool) if valid is None else jnp.broadcast_to(
        jnp.asarray(valid, bool), segments.shape)
    # Each row's sorts, searches and gathers its own: on each shard of rows an Explicit axis splits.
    return row_shards(functools.partial(_document_windows, rate=rate), segments, real)


def _document_windows(segments, real, *, rate: int) -> DocumentWindows:
    """`document_windows` of the rows `segments` `[B, S]` and their real tokens `real` alike."""
    batch, length = segments.shape
    held = jnp.where(real, segments, jnp.iinfo(segments.dtype).max)
    order = jnp.argsort(held, axis=1, stable=True)
    held, kept = (jnp.take_along_axis(field, order, axis=1) for field in (held, real))
    slots = jnp.arange(length)
    previous = jnp.concatenate([jnp.full((batch, 1), -1, held.dtype), held[:, :-1]], axis=1)
    rank = slots - jax.lax.cummax(jnp.where(kept & (held != previous), slots, 0), axis=1)
    last = jnp.minimum(slots + rate - 1, length - 1)
    closes = (slots + rate - 1 < length) & kept[:, last] & (held[:, last] == held)
    opens = kept & (rank % rate == 0) & closes
    # The row's openings in order, an entry each; slots past its last are no window (`live`).
    picked = jnp.argsort(~opens, axis=1, stable=True)[:, :length // rate]
    spans = jnp.minimum(picked[:, :, None] + jnp.arange(rate), length - 1)
    sources = jnp.take_along_axis(order, spans.reshape(batch, -1), axis=1).reshape(spans.shape)
    opened = jnp.take_along_axis(rank, picked, axis=1)
    # Each token's rank back at its place in the row.
    ranks = rows_put(jnp.zeros_like(rank), (jnp.arange(batch)[:, None], order), rank)
    return DocumentWindows(sources, opened == 0, jnp.take_along_axis(opens, picked, axis=1),
                           jnp.take_along_axis(held, picked, axis=1), opened // rate, segments, ranks)


def document_means(values: jax.Array, segment_ids, valid) -> jax.Array:
    """Each token's mean of `values` `[B, S, ...]` over its document's real tokens (`segment_ids`, those
    `valid` marks), at least float32 wide: what a query that reads every key of its document alike reads,
    as the document alone reads its row's."""
    batch, length = values.shape[:2]
    real = jnp.asarray(valid, bool)
    held = jnp.where(real, jnp.asarray(segment_ids), jnp.iinfo(jnp.int32).max)
    order = jnp.argsort(held, axis=1, stable=True)
    held, kept = (jnp.take_along_axis(field, order, axis=1) for field in (held, real))
    wide = widened(values)
    ordered = jnp.take_along_axis(wide, order.reshape(batch, length, *(1,) * (values.ndim - 2)), axis=1)
    weight = kept.reshape(batch, length, *(1,) * (values.ndim - 2))
    place = jnp.arange(length)
    begins = (place == 0) | (held != jnp.roll(held, 1, axis=1))
    sums = within_documents(jnp.where(weight, ordered, 0), begins)
    counts = within_documents(kept.astype(wide.dtype), begins)
    # Each document's whole sum, at its last token, read back at each of its tokens.
    ends = jnp.roll(begins, -1, axis=1).at[:, -1].set(True)
    last = jax.lax.cummin(jnp.where(ends, place, length - 1), axis=1, reverse=True)
    whole = jnp.take_along_axis(sums, last.reshape(batch, length, *(1,) * (values.ndim - 2)), axis=1)
    count = jnp.take_along_axis(counts, last, axis=1).reshape(weight.shape)
    means = whole / jnp.maximum(count, 1)
    return rows_put(jnp.zeros_like(means), (jnp.arange(batch)[:, None], order), means)


def cached_documents(positions, kept, held) -> CrossDocuments:
    """A multi-token cached call's documents: its tokens' at their slots `positions` `[B, S]` (-1 padding, 0)
    of the cache's `kept` `[B, T]` (`kv_cache.DOCUMENTS`, the call's written: a call naming none continues
    its row's last), and its keys' where `held` `[B, T]`, 0 past them, the call's documents numbered from 2
    and the row's earlier ones all 1: ascending over a row's slots with its padding last, as a packed
    sequences' kernel reads them (`CrossDocuments`), whether or not the call names its documents (row 17325:
    an unnamed call's keys of earlier documents read as padding before its own), a row's documents bounded
    by the call's (`cached_segments`, which FlashAttention's packed sequences need)."""
    kept, held = placed_alike((kept, jnp.asarray(held, bool)))
    slots = jnp.asarray(positions, jnp.int32).reshape(kept.shape[0], -1)
    own = jnp.where(slots >= 0, gather_positions(kept, jnp.maximum(slots, 0), like=slots), 0)
    # The call's documents numbered from 2 and every earlier one of its row 1: no query reads an earlier
    # document, so its keys stay one document of their own, before the call's (ascending, padding last),
    # and the call's row holds its own documents and one more (`cached_segments`).
    first = jnp.min(jnp.where(own > 0, own, jnp.iinfo(jnp.int32).max), axis=-1, keepdims=True)

    def numbered(ids):
        return jnp.where(ids >= first, ids - first + 2, jnp.minimum(ids, 1))

    return CrossDocuments(numbered(own), jnp.where(held, numbered(kept), 0))


def cached_segments(calls: int | None) -> int | None:
    """The documents a cached call's row holds (`cached_documents`) of a call of at most `calls` a row (one
    where it names none): its own and its row's earlier ones, one; None where its own are unbounded."""
    return None if calls is None else calls + 1
