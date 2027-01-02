"""Qwen4-Exp's QSA: an attention layer that reads only the key blocks its indexer picks.

`Qwen4ExpTextQSAIndexer` (modeling_qwen4_exp.py:611-718 in transformers 5.16.1) picks, for each query,
the keys its attention reads among those it sees:

1. One projection of the layer's input gives `indexer_n_heads` query heads and one key head, each
   `indexer_head_dim` wide; the query heads are RMS-normed (`(1 + w)`) and turned by the layer's own
   rotary at the query's place.
2. The keys a query sees, in order, fall into blocks of `indexer_compress_ratio`, counted from the first;
   a block's key is the mean of its raw keys, normed and turned at its first key's place.
3. A query scores each complete block `sum_h relu(q_h . k_block) / sqrt(indexer_head_dim)` and keeps
   the best `indexer_budget // indexer_compress_ratio`, every one where it sees fewer, so a query
   seeing up to `indexer_budget` keys reads them all; the keys past its last complete block, fewer than
   a block, it reads whatever their score.

A block scores zero where its every head's agreement is negative; which of several such blocks a query
keeps is the lower one's (`top_k_keys`), an order transformers' `topk` leaves unspecified.

The attention is Qwen3.5's gated attention under that selection, in place of the keys it sees
(`CausalSelfAttention.qsa`). A key's rank is the same for every query that sees it, a causal layer's
visibility running in order over each document's real keys and its fork's ancestors', so each block pools
once, named by its last key (`qsa_selection`); a training call reads its selection as its keys' bits
(`qsa_bits`). The indexer's raw keys and their places wait in the `cache` collection beside the layer's keys,
at the same slots, as `index_keys` and `index_places`; where a query may discard a window, each window's key
waits beside them from the call whose key closes it (`closed_windows`, `window_keys`), so a decode step scores
the cache's windows and reads its kept keys alone (`decode_slots`), no pass over its capacity. The cache holds
what the keys alone define: its windows' membership is their documents' (`call_starts`), their norm the norm's
arithmetic (`QSAIndexer.canonical`), so a call observing or replacing the indexer's norm
(`capture_intermediates`, `nn.intercept_methods`) changes no later call, and reads its own windows from their
raw keys (`window_keys`, traced).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import operator
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew import _facts
from dew.nn.dense import Dense

from .attention_masks import KeyBits
from .derivatives import straight_through
from .documents import document_windows
from .flops import real_lengths
from .joined import members_apart
from .kernels import selection
from .norms import RMSNorm
from .paged_entries import PagedEntries, window_slice
from .precision import at_least_fp32, float32_dot_general, widened
from .protocols import ProjectionGroup
from .residuals import SELECTION
from .sharding import (
    HEADS,
    RESIDUAL,
    automatic_axes,
    explicit_spec,
    manual_map,
    row_shards,
    rows_on_mesh,
    typed_mesh,
)
from .sparse_selection import (
    INDEXER_SCORES,
    _pool_on_shards,
    compact_selected_entries,
    held_scores,
    index_agreements,
    merge_top_k_windows,
    rows_mapped,
    selected_bits,
    selected_slot_bits,
    summed_agreements,
    sums_in_launch,
    taken_keys,
    top_k_chosen,
    top_k_keys,
)

if TYPE_CHECKING:
    from dew.nn.kernels.launches import Mixed

RANK_TILE = 64
"""The windows a pass of a query's ranking scores lays its widths in (`_pass_widths`): the least tile of keys
Rime's scores launch plans (`rime.indexer_scores`, 64 or 128 keys a tile), so a pass ends where a launch's
tile does, but where the room a shard is admitted holds less."""


@dataclasses.dataclass(frozen=True)
class QSA:
    """The indexer's geometry, by Qwen4-Exp's config names (one key head, `indexer_kv_heads` 1)."""

    indexer_n_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int

    def __post_init__(self):
        if min(self.indexer_n_heads, self.indexer_head_dim, self.indexer_budget,
               self.indexer_compress_ratio) < 1:
            raise ValueError(f"QSA's heads, width, budget and block are positive, got {self}")
        if self.indexer_budget % self.indexer_compress_ratio:
            raise ValueError(f"QSA keeps whole blocks: indexer_budget {self.indexer_budget} is a multiple of "
                             f"indexer_compress_ratio {self.indexer_compress_ratio}")

    @property
    def blocks(self) -> int:
        """The complete blocks a query keeps."""
        return self.indexer_budget // self.indexer_compress_ratio

    @property
    def kept_keys(self) -> int:
        """The most keys a query keeps: its complete blocks' and its unfinished prefix's, a block less one."""
        return self.indexer_budget + self.indexer_compress_ratio - 1

    @property
    def projection_width(self) -> int:
        return (self.indexer_n_heads + 1) * self.indexer_head_dim

    def attention_flops(self, lengths, heads: int, key: int, value: int) -> float:
        """Score every complete block, then count QK and AV only for selected keys.
        Sum the staircase of discarded blocks by whole periods and its final partial
        period. Half weight on the final prefix gives the usual L²/2 causal convention."""
        length = real_lengths(lengths)
        size = self.indexer_compress_ratio
        whole, tail = np.divmod(length, size)
        scores = whole * ((whole - 1) * size / 2 + tail + 1)
        excess = np.maximum(whole - self.blocks, 0)
        dropped = excess * ((excess - 1) * size / 2 + tail + 0.5)
        pairs = length**2 / 2 - size * dropped
        return float(2 * (self.indexer_n_heads * self.indexer_head_dim * scores.sum()
                          + heads * (key + value) * pairs.sum()))


def pass_selection(index: int) -> str:
    """The name layer `index`'s first pass publishes its selection under (`Kept`), for the layer's later
    passes to read, where a loop shares it (`dew.nn.backbones.decoder_stack.Loop.share_selection`)."""
    return f"qsa_selection_{index}"


class Kept(NamedTuple):
    """The keys a QSA call's queries read of those they see, as its indexer chose them: each query's own
    slots of its cache `[B, Q, K]` and their counts `[B, Q]` (`decode_slots`, `seen_slots`), or its selection
    over every key as bits (`KeyBits`) or as a mask `[B, 1, Q, T]`; none of them where every query reads every
    key it sees. A serving step's mixed call keeps two, its decoding rows' and its prompt pieces'. What a
    looped block's later passes read of its first's
    (`dew.nn.backbones.decoder_stack.Loop.share_selection`)."""

    slots: jax.Array | None = None
    counts: jax.Array | None = None
    runs: KeyBits | None = None
    mask: jax.Array | None = None

    def gathered(self, rows: Callable[[jax.Array], jax.Array]) -> Kept:
        """This choice for the queries `rows` gathers (`[B, Q, ...]` to `[R, Q, ...]`), each at its own slot
        of another row, as its document's keys are (`loop_stopping.compacted`): a key is named by its slot,
        and none outside its query's document is, so each names the keys it named."""
        def turned(leaf: jax.Array) -> jax.Array:
            return jnp.swapaxes(rows(jnp.swapaxes(leaf, 1, 2)), 1, 2)

        return Kept(None if self.slots is None else rows(self.slots),
                    None if self.counts is None else rows(self.counts),
                    None if self.runs is None else dataclasses.replace(
                        self.runs, words=turned(self.runs.words)),
                    None if self.mask is None else turned(self.mask))


class QSAIndexer(nn.Module):
    """The indexer's own weights and its heads: `index_qk_proj`, `q_layernorm`, `k_layernorm`."""

    spec: QSA
    norm_eps: float = 1e-6
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        self.index_qk_proj = Dense(self.spec.projection_width, use_bias=False, dtype=self.dtype,
                                   precision=self.precision, dot_general=float32_dot_general)
        norm = functools.partial(RMSNorm, epsilon=self.norm_eps, scale_offset=True, dtype=self.dtype)
        self.q_layernorm = norm()
        self.k_layernorm = norm()

    def heads(self, projected: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Normed query heads `[B, S, heads, width]` and raw key `[B, S, width]` from pre-projected
        `index_qk_proj` rows."""
        heads, width = self.spec.indexer_n_heads, self.spec.indexer_head_dim
        query, key = jnp.split(projected, [heads * width], axis=-1)
        return self.q_layernorm(query.reshape(*projected.shape[:2], heads, width), axes=HEADS), key

    def __call__(self, x, keys=None):
        """The normed query heads `[B, S, heads, width]` of `x` and the raw key `[B, S, width]` of `keys`: the
        input of its layer's keys' site where the layer reads them at one of their own (`InputSites`, a
        looped pass's cross-pass merge), `x` where None; each its projection's own columns of its input
        (`members_apart`: one product where both read one)."""
        heads, width = self.spec.indexer_n_heads, self.spec.indexer_head_dim
        group = ProjectionGroup((), 'index_qk_proj', ('query', 'key'), (heads * width, width))
        query, key = members_apart(self.index_qk_proj, group, (x, x if keys is None else keys))
        return self.q_layernorm(query.reshape(*x.shape[:2], heads, width), axes=HEADS), key

    def pooled(self, keys):
        """A block's key from its raw keys' mean, normed: `[B, G, width]`."""
        return self.k_layernorm(keys, axes=(*RESIDUAL[:2], None))

    def canonical(self, keys):
        """`pooled`'s norm by its arithmetic alone (`RMSNorm.rows`' `whole`, the module call's own) of its
        stored weight as the variables hold it, no method of the norm called (its `__call__`, its `weight`)
        that a caller observes or replaces (`capture_intermediates`, `nn.intercept_methods`): what a cache
        keeps of a window, the same bits a call never observed or replaced computes. An initializing call
        declares the weight as the norm's call declares it."""
        norm = self.k_layernorm
        rows = norm.rows(keys.dtype, axes=(*RESIDUAL[:2], None))
        assert rows is not None, "the indexer's key norm is plain RMS arithmetic (`RMSNorm.rows`)"
        if self.is_initializing():
            norm.weight(keys.shape[-1])
        return rows.whole(keys, self.variables["params"]["k_layernorm"]["scale"])


def _block_keys(indexer, mean, first, turn):
    """Blocks' keys `[B, G, width]` from their raw keys' means `mean`, normed (`QSAIndexer.pooled`) and
    turned at their first keys' slots `first` `[B, G]` (the module doc's step 2)."""
    return turn(indexer.pooled(mean), first)


def _scores(spec, query, block_keys: jax.Array | PagedEntries, indexer, *, live=None,
            offset: jax.Array | int = 0, window_count: int | None = None):
    """Each query's blocks' scores `[B, S, chunk]` against their keys `block_keys` `[B, G, width]`, or a
    paged cache's where they lie (`PagedEntries`), over slice `[offset, offset + chunk)` (`chunk = G` when
    `window_count is None`), its heads' agreements with them summed past their relu, summed in a launch of
    their own where one runs (`summed_agreements`: the agreements never in memory, a row's blocks past its
    `live` `[B]` first, which none of its queries keeps, not read), and those agreements `[B, S, heads, G]`
    where a caller opening the selections reads them (`mla.sow_selection`), else None. The scores rank alike
    either way: an observer's are the launch's, their derivative the written agreements' sum's
    (`derivatives.straight_through`), so observing a selection changes none of it."""
    from .mla import SELECTIONS  # mla reads the attention mixers, which read this module

    scale = spec.indexer_head_dim ** -0.5
    summed = summed_agreements(query, block_keys, scale, live=live, offset=offset, window_count=window_count)
    observed = not indexer.is_initializing() and indexer.is_mutable_collection(SELECTIONS)
    if summed is not None and not observed:
        return summed, None

    def written(query, block_keys):
        # XLA's agreements and their sums, the scores' portable arm (`selection.portable`).
        taken, held = taken_keys(block_keys, live=live, offset=offset, window_count=window_count)
        agreements = index_agreements(query, taken)
        return held_scores(agreements, held, scale), agreements

    scores, agreements = selection.portable(INDEXER_SCORES, written, query, block_keys)
    return (scores if summed is None else straight_through(scores, summed)), agreements


def _sown(indexer, scores, agreements, complete, budget: int) -> None:
    """The selection the indexer makes, its `budget` of the `complete` blocks by `scores`, sown whole
    (`mla.sow_selection`), as every indexer sows its own: a caller opening the collection reads how near a
    tie each query's choice is."""
    from .mla import sow_selection  # mla reads the attention mixers, which read this module

    sow_selection(indexer, scores, agreements, complete, budget)


def qsa_bits(spec: QSA, query, keys, documents, valid, turn, indexer: QSAIndexer, *, kept: int) -> KeyBits:
    """Each query's selected keys packed as bits (`KeyBits`, `scaled_dot_product_attention`'s `key_runs`):
    the complete windows of its document it keeps (the module doc), by their scores' sort-free top-k mask
    (`top_k_keys`), and its unfinished prefix, the keys after the last complete window it sees (whether kept
    or not); each key read off its own window's choice (`document_windows`' sources, exact however the
    documents lie), no run list between them (`selected_bits`). Its bits hold the call's documents and key
    validity (`KeyBits.documented`), the prefix's keys of other documents and invalid ones cleared, so the
    attention's walks read no ids beside them; and its causality, each window complete before the query and
    its prefix ending at it, so they read the words as written (`KeyBits.bounded`). Named for every rung to
    keep (`dew.nn.residuals.SELECTION`) while its keys' bits hold at most `kept` bytes (its caller's layer
    input, which every rung saves), as many words as its walks read (`key_words`), so they take them with
    no pad copy: integers no derivative reads, so a backward replays none of the indexer; past
    them (a long context's words grow as its length squared, 2 GiB a row at 131K keys) a rung keeps none and
    forms them again."""
    batch, length = query.shape[:2]
    docs = (jnp.ones_like(query[..., 0, 0], dtype=jnp.int32) if documents is None
            else jnp.asarray(documents))
    real = docs != 0
    if valid is not None:
        real = real & jnp.broadcast_to(valid, real.shape)
    windows = document_windows(docs, real, spec.indexer_compress_ratio)
    mean = windows.gathered(widened(keys)).mean(axis=2)
    block_keys = _block_keys(indexer, mean.astype(keys.dtype), windows.sources[..., 0], turn)
    places = jnp.broadcast_to(jnp.arange(length, dtype=jnp.int32)[None], (batch, length))
    chosen, start = _windows_seen(spec, query, windows, block_keys, places, docs, indexer)
    own = _prefix_runs(start, places)
    words = _windows_packed(windows, chosen, own, (docs, jnp.where(real, docs, 0)))
    # Its keys' bits against `kept`: a call whose layer input holds its bits to the byte (32768 tokens at
    # width 2048 in bf16, 128 MiB each) keeps them, its backward ranking none again.
    held = words.size * words.dtype.itemsize
    return KeyBits(checkpoint_name(words, SELECTION) if held <= kept else words, documented=True,
                   bounded=True, reads=spec.kept_keys)


def _windows_seen(spec: QSA, query, windows, block_keys, places, docs, indexer: QSAIndexer
                  ) -> tuple[jax.Array, jax.Array]:
    """Which of a row's `windows` (`document_windows`', their keys `block_keys` `[B, T, width]`) each query
    `[B, Q, heads, width]` at its key slot `places` `[B, Q]` (-1 none) of document `docs` `[B, Q]` keeps
    `[B, Q, T]`, uint8 nonzero where kept as the search writes it (`top_k_chosen`, which the packer reads as
    written: the module doc's step 3, its document's windows closed at or before it, scored and the best
    kept, their scores and choice sown), and where its unfinished prefix starts `[B, Q]` (`_tail_starts`:
    past its last complete window, kept or not)."""
    from .block_sparse import window_runs

    scores, agreements = _scores(spec, query, block_keys, indexer)
    ends = window_runs(windows)[..., 1]
    complete = (windows.live[:, None] & (ends[:, None] <= places[..., None] + 1)
                & (windows.document[:, None] == docs[..., None]))
    _sown(indexer, scores, agreements, complete, spec.blocks)
    return top_k_chosen(scores, complete, spec.blocks), _tail_starts(windows, ends, docs, places + 1)


def _prefix_runs(start, places) -> jax.Array:
    """Each query's unfinished prefix as its run `[B, Q, 2]`, from `start` to past its own slot `places`
    `[B, Q]`, placed as `start` is (`_tail_starts`', on the shards of rows an Explicit axis splits): its
    places, a call's iota whole on each device, cut to the rows' (`jnp.stack` takes its operands alike)."""
    return jnp.stack((start, jnp.zeros_like(start) + places + 1), axis=-1)


def _tail_starts(windows, ends, docs, places) -> jax.Array:
    """Each query's last complete window's end `[B, Q]` (`_windows_seen`' `complete`: its document's live
    windows closed at or before it; 0 where none), its document `docs` and the key slot past its own
    `places` `[B, Q]`: by binary search over the windows, which `document_windows` lays out by document and
    within one by their ends (`ends` `[B, T]`, `window_runs`'), its count of live windows ordered before
    (its document, its place) less its count before its document, the last of them its own. O(Q log T),
    where the reduction over each query's every window read `[B, Q, T]` (row 16992: 155.6 ms a step at
    32768 tokens on 8x B300), whatever the documents' layout."""
    if not ends.shape[1]:
        return jnp.zeros_like(docs, dtype=jnp.int32)
    # Each row's searches its own: on each shard of rows an Explicit axis splits.
    return row_shards(_tail_starts_of_rows, windows.live, windows.document, ends, docs, places)


def _tail_starts_of_rows(live, document, ends, docs, places) -> jax.Array:
    """`_tail_starts` of rows whose windows' liveness `live`, documents `document` and ends `ends` `[B, T]`
    and queries' documents `docs` and places `places` `[B, Q]` are their own."""
    batch, length = docs.shape
    entries = ends.shape[1]
    live = jnp.sum(live, axis=1, dtype=jnp.int32)[:, None]

    # One rolled binary search finds the first live window strictly past `(docs, places)` (row 20727, 21675);
    # the preceding window (if any and in `docs`) is the query's last complete window.
    lo, hi = jnp.zeros((batch, length), jnp.int32), jnp.broadcast_to(live, (batch, length))

    def step(_, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo_s, hi_s = state
        mid = (lo_s + hi_s) // 2
        at = jnp.minimum(mid, entries - 1)
        doc_at = jnp.take_along_axis(document, at, axis=1)
        end_at = jnp.take_along_axis(ends, at, axis=1)
        taken = (doc_at < docs) | ((doc_at == docs) & (end_at <= places))
        active = lo_s < hi_s
        return jnp.where(active & taken, mid + 1, lo_s), jnp.where(active & ~taken, mid, hi_s)

    upper = jax.lax.fori_loop(0, entries.bit_length(), step, (lo, hi))[0]
    prev = jnp.maximum(upper - 1, 0)
    same_doc = (upper > 0) & (jnp.take_along_axis(document, prev, axis=1) == docs)
    return jnp.where(same_doc, jnp.take_along_axis(ends, prev, axis=1), 0)


def _window_keys(sources, live, *, length: int):
    """Each key's complete window `[B, S]` by the windows' `sources` `[B, T, ratio]` where `live`, -1 a key of
    none: a live window's keys its own alone, a window past the live ones naming none."""
    batch, count, _ = sources.shape
    named = jnp.where(live, jnp.arange(count, dtype=jnp.int32), -1)
    rows = jnp.arange(batch)[:, None, None]
    return jnp.full((batch, length), -1, jnp.int32).at[rows, sources].max(
        jnp.broadcast_to(named[..., None], sources.shape))


def qsa_selection(spec: QSA, query, keys, visible, turn, indexer: QSAIndexer) -> jax.Array:
    """Each query's selected keys `[B, S, T]`, a subset of the `visible` ones `[B, S, T]` (the module doc).

    `query` `[B, S, heads, width]` is turned already; `keys` `[B, T, width]` are the raw keys;
    `turn(block_keys, first)` turns block keys `[B, G, width]` at their first keys' slots `[B, G]`. Every
    query that sees a key sees the same keys before it (its document's, its fork's ancestors'
    `dew.layout.Forks`, less those its call hides), so a key's rank among them is every one's, and a block
    is named by its last key: the `ratio` keys its queries see up to it. Two forks of a prefix share its
    blocks and pool their own apart, where blocks numbered over the row in slot order pooled a key of each
    into one (row 17744)."""
    total = visible.shape[2]
    ratio = spec.indexer_compress_ratio
    first, mean = row_shards(functools.partial(_closed_blocks, ratio=ratio), visible, keys)
    block_keys = _block_keys(indexer, mean, jnp.maximum(first, 0), turn)
    scores, agreements = _scores(spec, query, block_keys, indexer)
    # A block is a candidate for a query that sees its last key, whole: a key at a rank closing one.
    rank = jnp.cumsum(visible, axis=-1, dtype=jnp.int32) - 1  # [B, S, T]
    complete = visible & (rank % ratio == ratio - 1)
    _sown(indexer, scores, agreements, complete, spec.blocks)
    chosen = top_k_keys(scores, complete, spec.blocks)  # [B, S, G]: whether each query keeps each block
    # Each key's block for a query is the one its next key closing one at or after it closes, among the keys
    # the query sees; past its last, the query's unfinished prefix, which it keeps.
    slots = jnp.arange(total, dtype=jnp.int32)
    closer = jax.lax.cummin(jnp.where(complete, slots, total), axis=2, reverse=True)
    picked = jnp.take_along_axis(chosen, jnp.minimum(closer, total - 1), axis=-1)
    return visible & (picked | (closer == total))


def _closed_blocks(visible, keys, *, ratio: int) -> tuple[jax.Array, jax.Array]:
    """`qsa_selection`'s blocks of rows whose queries' visible keys `visible` `[B, S, T]` and raw keys `keys`
    `[B, T, width]` are their own, each named by the key closing it: its first key's slot `[B, T]` and its
    keys' mean `[B, T, width]` (read for keys closing one alone), the `ratio` keys its queries see up to it,
    along each key's previous one as the last query seeing it sees it. Summed by doubling: each key's
    jump `2^j` keys back and the sum of the `2^j` keys from it, its block's `ratio` (and its first key's
    `ratio - 1` back) taken by their binary digits, `log2(ratio)` passes over the row however wide its
    blocks, where a walk a key back a pass took `ratio - 1` (127 at a ratio of 128)."""
    total = visible.shape[2]
    slots = jnp.arange(total, dtype=jnp.int32)
    last = (visible.shape[1] - 1) - jnp.argmax(visible[:, ::-1, :], axis=1)  # the last query seeing each
    upto = jax.lax.cummax(jnp.where(visible, slots, -1), axis=2)
    before = jnp.pad(upto[..., :-1], ((0, 0), (0, 0), (1, 0)), constant_values=-1)
    previous = jnp.take_along_axis(before, last[:, None, :], axis=1)[:, 0]  # [B, T], -1 at the first

    def taken(values, at):
        # A key's entry at its slot `at` `[B, T]` (-1 none: a chain's start, read past by no closing key).
        at = jnp.maximum(at, 0)
        return jnp.take_along_axis(values, at[..., None] if values.ndim == 3 else at, axis=1)

    # None where the walk stands at each key itself.
    jump, spans = previous, widened(keys)
    parts, at, first = [], None, None
    for level in range(ratio.bit_length()):
        if ratio >> level & 1:
            parts.append(spans if at is None else taken(spans, at))
            if ratio >> (level + 1):
                at = jump if at is None else taken(jump, at)
        if (ratio - 1) >> level & 1:
            first = jump if first is None else taken(jump, first)
        if ratio >> (level + 1):
            spans, jump = spans + taken(spans, jump), taken(jump, jump)
    first = jnp.broadcast_to(slots, previous.shape) if first is None else first
    return first, (functools.reduce(operator.add, parts) / ratio).astype(keys.dtype)


def call_starts(slots, own, prior, carried) -> jax.Array:
    """Each key a call writes at `slots` `[B, S]`, its document's first slot `[B, S]`, from its document
    `own` `[B, S]` and its predecessor slot's `prior` `[B, S]` (`kv_cache.DOCUMENTS`, the call's written),
    and the first slot `carried` `[B, 1]` of the slot before the call's first: a key opening a document (at
    slot 0, or of a document not its predecessor slot's) its own slot, else its predecessor's start,
    carried along the call's keys, which take a row's slots in order (a running maximum). It reads the
    call's slots and the one before alone, never the cache's capacity, and a rewound or readmitted row's
    keys start from the slots they write."""
    opens = (slots >= 0) & ((slots == 0) | (own != prior))
    return jnp.maximum(jax.lax.cummax(jnp.where(opens, slots, -1), axis=1), carried)


def closed_windows(spec: QSA, slots, starts) -> jax.Array:
    """The first slot `[B, S]` of the window each key written at `slots` `[B, S]` closes, -1 where it closes
    none (a padding token's slot -1 among them): a key whose rank in its document, counted from the
    document's first slot `starts` `[B, S]`, ends a block of `indexer_compress_ratio` (the module doc's step
    2). A row's windows lie on disjoint runs of its slots, so each takes an entry of its own, its first slot
    over the ratio, in slot order (a top-k's ties to the lower entry fall to the earlier window), and a
    query reads an entry only where its first slot opens a window of its own document that it sees whole
    (`decode_slots`), each of which was written as the document's keys were: none a row's earlier draw or a
    rewound step left is read."""
    ratio = spec.indexer_compress_ratio
    return jnp.where((slots >= 0) & ((slots - starts + 1) % ratio == 0), slots - ratio + 1, -1)


def closed_windows_compact(spec: QSA, slots, starts) -> jax.Array:
    """The first slots `[B, ceil(S / ratio)]` of the windows the keys a call writes at `slots` `[B, S]` close
    (`closed_windows`), -1 past them: a row's closures lie at least `ratio` slots apart (each window's own
    keys after the one before it closed or its document opened), so each takes the place its slot's
    distance from the call's first over the ratio names, and a call pools its windows alone, no window per
    key it writes (`window_means`)."""
    ratio = spec.indexer_compress_ratio
    closing = closed_windows(spec, slots, starts)
    count = -(-slots.shape[1] // ratio)
    first = jnp.min(jnp.where(slots >= 0, slots, jnp.iinfo(jnp.int32).max), axis=1, keepdims=True)
    place = jnp.where(closing >= 0, (slots - first) // ratio, count)

    def placed(place, closing):
        rows = jnp.arange(place.shape[0])[:, None]
        return jnp.full((place.shape[0], count), -1, jnp.int32).at[rows, place].set(closing, mode='drop')

    # Each row's closures placed on its own shard (`rows_mapped`), as its windows are put.
    return rows_mapped(placed, place, closing)


def window_means(keys) -> jax.Array:
    """The means `[B, S, width]` of windows of raw keys `keys` `[B, S, ratio, width]` (the slots from each's
    first, `window_slots`), in fp32 rounded to the keys' dtype, as `qsa_bits` pools a document's windows."""
    return widened(keys).mean(axis=2).astype(keys.dtype)


def window_keys(indexer: QSAIndexer, means, firsts, turn, *, traced: bool = False) -> jax.Array:
    """Windows' keys `[B, S, width]` from their raw keys' means `means` (`window_means`) and first slots
    `firsts` `[B, S]` (-1 none), turned there by `turn`: normed by the norm's arithmetic alone
    (`QSAIndexer.canonical`), what a cache keeps of a window as a call never observed nor replaced computes
    it; or, `traced`, by the call's own norm (`QSAIndexer.pooled`, observed or replaced as its caller asks),
    what a call observing or replacing it scores, from the windows' raw keys."""
    normed = indexer.pooled(means) if traced else indexer.canonical(means)
    return turn(normed, jnp.maximum(firsts, 0))


def window_slots(spec: QSA, firsts) -> jax.Array:
    """The slots `[B, S * ratio]` of the windows from `firsts` `[B, S]` (slot 0's where -1), whose raw keys
    `window_means` pools."""
    ratio = spec.indexer_compress_ratio
    at = jnp.maximum(firsts, 0)[..., None] + jnp.arange(ratio, dtype=jnp.int32)
    return at.reshape(firsts.shape[0], -1)


def _is_observing(indexer: QSAIndexer) -> bool:
    """Whether `indexer` is recording selection tie margins (`mla.SELECTIONS`)."""
    from .mla import SELECTIONS

    return not indexer.is_initializing() and indexer.is_mutable_collection(SELECTIONS)


def _chunk_firsts(firsts: jax.Array | PagedEntries | None, offset: jax.Array | int, count: int,
                  total: int, live: jax.Array, ratio: int) -> jax.Array:
    """Chunk `[offset, offset + count)` of each row's window first slots (`[B, count]`), `-1` past
    `min(total, live[row])` or on failed paged ownership (`PagedEntries.slice_owned`)."""
    if isinstance(firsts, PagedEntries):
        return firsts.slice_owned(offset, count, live)
    entries, in_bounds, safe = window_slice(offset, count, total, live.shape[0], live)
    if firsts is None:
        return jnp.where(in_bounds, entries * ratio, jnp.int32(-1))
    taken = firsts if count == total else jnp.take_along_axis(firsts, safe, axis=1)
    return jnp.where(in_bounds, taken, jnp.int32(-1))


def _obs_bounds(best_s, best_v, next_s, max_s, zero_gap, max_agr, score_dtype
                ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build bounded `[B, Q]` margin statistics `(kept_min, rejected_max, max_score, zero_gap, max_agreement)`
    for `mla.sow_selection_bounds` without materializing or impersonating raw score/agreement tables
    (row 19555)."""
    kept_min = jnp.min(jnp.where(best_v, best_s, jnp.asarray(jnp.inf, score_dtype)), axis=-1)
    return kept_min, next_s, max_s, zero_gap, max_agr


def _chunk_obs_stats(c_scores, c_agr, comp, score_dtype) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-chunk `(max_score, zero_gap, max_agr)` `[B, Q]` from scores `[B, Q, C]` and agreements
    `[B, Q, H, C]`."""
    max_s = jnp.max(jnp.where(comp, jnp.abs(c_scores), jnp.asarray(0.0, score_dtype)), axis=-1)
    agr_max = jnp.max(c_agr, axis=-2)
    agr_abs = jnp.max(jnp.abs(c_agr), axis=-2)
    zero_gap = jnp.min(jnp.where(comp & (c_scores == 0), jnp.abs(agr_max),
                                 jnp.asarray(jnp.inf, score_dtype)), axis=-1)
    max_agr = jnp.max(jnp.where(comp, agr_abs, jnp.asarray(0.0, score_dtype)), axis=-1)
    return max_s, zero_gap, max_agr


def _held_whole(query: jax.Array, blocks: jax.Array | PagedEntries, observing: bool) -> bool:
    """Whether a shard's ranking scores take no more room than the window keys they are made of (a score a
    query and window, or one of each head's where its agreements are written, `sums_in_launch`): a decode
    step's few queries, a verified block's, which rank the table in one pass and no branch, whose end a GPU
    would read back on the host (row 19031), where that pass's scratch fits the room the step is admitted
    (`_rank_local_windows`)."""
    stored = blocks.pool if isinstance(blocks, PagedEntries) else blocks
    tables = query.shape[1] * (query.shape[2] if observing or not sums_in_launch(query, blocks) else 1)
    scores = tables * at_least_fp32(query.dtype).itemsize
    return stored.shape[-1] * stored.dtype.itemsize >= scores


def _pass_widths(total: int, widest: int) -> list[int]:
    """The windows a pass of a ranking over `total` may score, widest first: the least whole tiles of the
    scores' launch (`RANK_TILE`) that take the table in each count of passes, the table's own width where
    one pass takes it (its tail no tile's), each width a count of passes' boundary; those no wider than the
    widest pass the shard's room admits (`widest`, `_widest_pass`: `total` where its room is unbounded), and
    that width itself, a tile's or not, where it is narrower than the table: the room bounds a pass, the
    tiles rank the passes it admits (`_chunk_width`). The narrowest tile's where the room admits no window
    (`widest` 0), its compile's peak the judge."""
    tiles = -(-total // RANK_TILE)
    tiled = {min(total, -(-tiles // passes) * RANK_TILE) for passes in range(1, tiles + 1)}
    fitting = {width for width in tiled if width <= widest} | ({widest} if 0 < widest < total else set())
    return sorted(fitting or {min(tiled)}, reverse=True)


def _pass_scratch(query: jax.Array, blocks: jax.Array | PagedEntries, width: int, kept: int,
                  observing: bool) -> int:
    """The bytes a ranking pass of `width` windows holds on a shard beside its operands: its scores (a score
    a query and window, each head's where its agreements are written, `sums_in_launch`), and its merge's
    candidates, the `kept` running winners and the pass's (`merge_top_k_windows`: each a score, its validity,
    its first slot, its choice and its order in the compaction, `compact_selected_entries`), the winners held
    beside the merged ones."""
    queries = query.shape[0] * query.shape[1]
    score = at_least_fp32(query.dtype).itemsize
    tables = query.shape[2] if observing or not sums_in_launch(query, blocks) else 1
    entry = score + jnp.dtype(jnp.bool_).itemsize + jnp.dtype(jnp.int32).itemsize
    candidate = entry + jnp.dtype(jnp.uint8).itemsize + jnp.dtype(jnp.int32).itemsize
    return queries * (width * tables * score + (kept + width) * candidate + kept * entry)


def _widest_pass(query: jax.Array, blocks: jax.Array | PagedEntries, kept: int, observing: bool, own: int,
                 total: int) -> int:
    """The most windows, at most `total`, a ranking pass may score on a shard within the room it is admitted
    (`_passes_held`): its scratch priced as the program that runs it forms its scores (`_pass_scratch`:
    `least` beside its winners alone, `stride` more each window), beside its operands' `own` bytes."""
    least = _pass_scratch(query, blocks, 0, kept, observing)
    stride = _pass_scratch(query, blocks, 1, kept, observing) - least
    return _passes_held(own, least, stride, total)


def _admitted_workspace():
    """The scope a ranking's pass count answers in (`_passes_held`): its caller's admitted workspace
    (`dew._cache.WORKSPACE`) read whole, so a recording opened around an admitting block holds none of the
    block's answers, as the context's own setting keeps its reads (`FactContext`)."""
    from dew import _cache

    return _cache.WORKSPACE.context.value


@_facts.scoped_fact(_admitted_workspace)
def _passes_held(own: int, least: int, stride: int, total: int) -> int:
    """The most windows, at most `total`, a ranking pass may score within its room, `least` bytes beside its
    winners alone and `stride` more each window: within its caller's admitted workspace
    (`dew._cache.WORKSPACE`, a server's steps' room), else, on its own, beside its operands' `own` bytes on
    its device (`generation.device_memory`, asked as on the GPU a ranking is planned for, `_planned`); 0
    where its winners alone pass it, `total` where no device states its memory. A fact of that count alone,
    its room's bytes read detached from every recording: a host whose memory moves states another figure at
    each start (a CPU server's workspace among them), which moves no count the table's width bounds."""
    from dew import _cache
    from dew.nn.kernels import generation

    with _facts.detached():
        room = _cache.WORKSPACE.value
        if room is None:
            with _planned():
                memory = generation.device_memory()
            room = None if memory is None else memory - own
    return total if room is None else max(0, min(total, (room - least) // stride))


@contextlib.contextmanager
def _planned() -> Iterator[None]:
    """Within the block, Rime's planner asked as on the GPU a ranking's passes are sized for: the assumed
    one's facts where its kernels run interpreted on this process's platform (`generation.assumed`'s
    `interpreted`, whose lowering target is none), the plan alone, its execution staying interpreted."""
    from dew.nn.kernels import generation

    found = generation.assumption()
    if found is None or not found.interpreted:
        yield
        return
    with generation.assumed(found.target or found.generation):
        yield


def _chunk_width(spec: QSA, indexer: QSAIndexer, operands: tuple, *, total: int, observing: bool,
                 widest: int) -> int:
    """The windows a chunked ranking's pass scores (`_rank_local_windows`): of the widths a pass may take
    within the shard's room (`_pass_widths`, `widest`), the one of least time over the table, each priced as
    its routes trace it (`launches.mixed_seconds`: its scores' and merge's launches as Rime's planner quotes
    them, the XLA work around them, Rime's or XLA's as the call's selectors take them), a pass narrower than
    the table as the loop runs it, from a carry of its types and its rows' live windows taken beside it
    (`_ranking_pass`), the whole table as its one pass does, no merge (`_full_table`): the cheapest
    (`_cheapest_width`)."""
    from dew.nn.kernels import launches

    ratio, kept = spec.indexer_compress_ratio, spec.blocks
    # Each pass priced at its shard's types alone, never under the map that runs it.
    specs = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), operands)
    live = jax.eval_shape(functools.partial(_live_windows, ratio=ratio), specs[4])
    carry = jax.eval_shape(functools.partial(_no_winners, kept=kept), specs[0])
    widths = _pass_widths(total, widest)

    def priced(width: int) -> Mixed:
        if width >= total:
            whole = functools.partial(_full_table, spec, indexer, total=total, observing=observing)
            return launches.mixed_seconds(("qsa full table", total, kept, observing), whole, *specs, live)
        ranking = functools.partial(_ranking_pass, spec, indexer, width, total=total, observing=observing)
        return launches.mixed_seconds(("qsa rank pass", width, kept, observing), ranking, *specs, live, carry)

    with _planned():
        return _cheapest_width(widths, total, priced)


def _cheapest_width(widths: Sequence[int], total: int, priced: Callable[[int], Mixed]) -> int:
    """Of `widths` (widest first) a ranking over `total` windows may pass in, the one of least time over the
    table, each pass of a width `priced` as its routes trace it (`launches.mixed_seconds`), a width whose
    launches Rime's planner declines passed over. A pass whose launches or work state no price at one width
    states none at another (Rime's planner prices no scores or top-k launch yet), so none is priced past
    it; where none is priced, the widest the planner takes (fewer passes, each a launch and a merge reading
    the winners again), and the widest of all where it declines every one, whose trace states why."""
    known: dict[int, float] = {}
    taken: int | None = None
    for width in widths:
        found = priced(width)
        if found.declined is not None:
            continue
        taken = width if taken is None else taken
        if found.seconds is not None:
            known[width] = found.seconds * -(-total // width)
        elif width < total:
            break
    if known:
        return min(known, key=lambda width: (known[width], -width))
    return widths[0] if taken is None else taken


def _live_windows(place, ratio: int) -> jax.Array:
    """Each row's live windows `[B]`: those its last query's place closes (`place` `[B, Q]`, -1 none)."""
    return jnp.maximum(jnp.int32(0), (jnp.max(place, axis=1) + 1) // ratio)


def _complete(c_firsts, start, place, ratio: int) -> jax.Array:
    """Whether each query `[B, Q]` at `place` of a document from `start` sees each window of first slots
    `c_firsts` `[B, C]` whole, `[B, Q, C]`."""
    first = c_firsts[:, None, :]
    opened = first - start[..., None]
    return ((place >= 0)[..., None] & (first >= 0) & (opened >= 0) & (opened % ratio == 0)
            & (first + ratio <= place[..., None] + 1))


def _unseen(query: jax.Array) -> tuple[jax.Array, ...]:
    """A ranking's statistics over `query`'s shard where no window was seen (`[B, Q]`: the largest rejected
    score, the largest score, the least zero gap, the largest agreement), each its operation's identity."""
    rows, score = query.shape[:2], at_least_fp32(query.dtype)
    return (jnp.full(rows, -jnp.inf, score), jnp.zeros(rows, score), jnp.full(rows, jnp.inf, score),
            jnp.zeros(rows, score))


def _no_winners(query: jax.Array, kept: int) -> tuple[jax.Array, ...]:
    """A chunked ranking's carry before its first pass (`_ranking_pass`) over `query`'s shard: its offset 0,
    `kept` winners of none (`[B, Q, kept]`: scores, validity, first slots -1), and its statistics where no
    window was seen (`_unseen`)."""
    held = (*query.shape[:2], kept)
    return (jnp.int32(0), jnp.zeros(held, at_least_fp32(query.dtype)), jnp.zeros(held, jnp.bool_),
            jnp.full(held, -1, jnp.int32), *_unseen(query))


def _ranking_pass(spec: QSA, indexer: QSAIndexer, width: int, query, blocks, firsts, start, place, live,
                  carry: tuple, *, total: int, observing: bool) -> tuple[jax.Array, ...]:
    """One pass of a chunked ranking `width` windows wide over `query`'s shard, from `carry` (`_no_winners`'
    layout: its offset, the running winners and their statistics) and its rows' live windows `live` taken
    once beside the loop (`_live_windows`): its scores' launch and its merge's, and the carry they leave. The
    loop's body (`_rank_local_windows`) and what `_chunk_width` prices a pass by."""
    ratio, kept = spec.indexer_compress_ratio, spec.blocks
    offset, best_s, best_v, best_f, next_s, max_s, zero_gap, max_agr = carry
    c_scores, c_agr = _scores(spec, query, blocks, indexer, live=live, offset=offset, window_count=width)
    c_firsts = _chunk_firsts(firsts, offset, width, total, live, ratio)
    comp = _complete(c_firsts, start, place, ratio)
    entries = jnp.broadcast_to(c_firsts[:, None, :], comp.shape)
    after = offset + jnp.int32(width)
    if not observing:
        new_s, new_v, new_f = merge_top_k_windows(best_s, best_v, best_f, c_scores, comp, entries, kept)
        return after, new_s, new_v, new_f, next_s, max_s, zero_gap, max_agr
    assert c_agr is not None
    new_s, new_v, new_f, rej_s = merge_top_k_windows(best_s, best_v, best_f, c_scores, comp, entries, kept,
                                                     return_rejected=True)
    c_ms, c_zg, c_ma = _chunk_obs_stats(c_scores, c_agr, comp, c_scores.dtype)
    return (after, new_s, new_v, new_f, jnp.maximum(next_s, rej_s), jnp.maximum(max_s, c_ms),
            jnp.minimum(zero_gap, c_zg), jnp.maximum(max_agr, c_ma))


def _full_table(spec: QSA, indexer: QSAIndexer, query, blocks, firsts, start, place, live, *, total: int,
                observing: bool) -> tuple[jax.Array, ...]:
    """A ranking of `query`'s shard taking its whole table in one pass, no merge: its winners `(scores,
    validity, first slots)` `[B, Q, kept]`, its statistics `[B, Q]` as `_unseen` lays them (where not
    `observing`, theirs where no window was seen), and which windows it chose `[B, Q, total]`. What
    `_rank_local_windows` runs where a pass takes the table and `_chunk_width` prices that width by."""
    ratio, kept = spec.indexer_compress_ratio, spec.blocks
    c_scores, c_agr = _scores(spec, query, blocks, indexer, live=live)
    c_firsts = _chunk_firsts(firsts, 0, total, total, live, ratio)
    comp = _complete(c_firsts, start, place, ratio)
    picked = top_k_chosen(c_scores, comp, kept) != 0
    best_s, valid, win_f = compact_selected_entries(
        picked, c_scores, jnp.broadcast_to(c_firsts[:, None, :], comp.shape), kept)
    if not observing:
        return best_s, valid, win_f, *_unseen(query), picked
    assert c_agr is not None
    score = c_scores.dtype
    next_s = jnp.max(jnp.where(comp & ~picked, c_scores, jnp.asarray(-jnp.inf, score)), axis=-1)
    return best_s, valid, win_f, next_s, *_chunk_obs_stats(c_scores, c_agr, comp, score), picked


def _rank_local_windows(spec: QSA, q_l, blocks_l, firsts_l, start_l, place_l, indexer: QSAIndexer, *,
                        total: int, observing: bool) -> tuple[jax.Array, ...]:
    """Per-shard bounded live-window ranking (`_windows_winners`): returns `(win_f, win_c)` or, when
    `observing`, `(win_f, win_c, kept_min, rejected_max, max_score, zero_gap, max_agreement)` (`[B, Q]`)."""
    ratio, kept = spec.indexer_compress_ratio, spec.blocks
    operands = (q_l, blocks_l, firsts_l, start_l, place_l)
    own = sum(leaf.size * leaf.dtype.itemsize for leaf in jax.tree.leaves(operands))
    widest = _widest_pass(q_l, blocks_l, kept, observing, own, total)
    # A step's few queries take no branch and no loop whose end a GPU reads back on the host (row 19031): one
    # pass where its scratch fits the room it is admitted, else as many passes as the table takes.
    steady = _held_whole(q_l, blocks_l, observing)
    one_pass = steady and widest >= total
    chunk = total if one_pass else _chunk_width(spec, indexer, operands, total=total, observing=observing,
                                                widest=widest)
    score_dtype = at_least_fp32(q_l.dtype)
    live_l = _live_windows(place_l, ratio)
    max_live = jnp.minimum(jnp.max(live_l), jnp.int32(total))

    def complete_of(c_firsts):
        return _complete(c_firsts, start_l, place_l, ratio)

    def finish(best_s, best_v, best_f, next_s, max_s, zero_gap, max_agr, chosen=None):
        win_c = jnp.sum(best_v if chosen is None else chosen, axis=-1, dtype=jnp.int32)
        if not observing:
            return best_f, win_c
        return best_f, win_c, *_obs_bounds(best_s, best_v, next_s, max_s, zero_gap, max_agr, score_dtype)

    def short_path():
        span = min(total, kept)
        c_firsts = _chunk_firsts(firsts_l, 0, span, total, live_l, ratio)
        comp = complete_of(c_firsts)
        next_s, max_s, zero_gap, max_agr = _unseen(q_l)
        if observing:
            c_scores, c_agr = _scores(spec, q_l, blocks_l, indexer, live=live_l, offset=0, window_count=span)
            assert c_agr is not None
            max_s, zero_gap, max_agr = _chunk_obs_stats(c_scores, c_agr, comp, score_dtype)
        else:
            c_scores = jnp.zeros(comp.shape, score_dtype)
        best_s, valid, win_f = compact_selected_entries(
            comp, c_scores, jnp.broadcast_to(c_firsts[:, None, :], comp.shape), kept)
        return finish(best_s, valid, win_f, next_s, max_s, zero_gap, max_agr)

    def scored_path():
        if total <= chunk:
            # Counted where they were chosen, so a caller observing none places their first slots alone.
            return finish(*_full_table(spec, indexer, q_l, blocks_l, firsts_l, start_l, place_l, live_l,
                                       total=total, observing=observing))
        init = _no_winners(q_l, kept)

        def body(carry):
            return _ranking_pass(spec, indexer, chunk, q_l, blocks_l, firsts_l, start_l, place_l, live_l,
                                 carry, total=total, observing=observing)

        if steady:
            # A step's passes as many as the table takes, those past its rows' live windows masked
            # (`_chunk_firsts`): a trip count of their own, which XLA knows, no predicate read back.
            final = jax.lax.fori_loop(0, -(-total // chunk), lambda _, carry: body(carry), init)
        else:
            # Below `total` too, which `max_live` never passes: the most chunks a step's FLOP count reads.
            final = jax.lax.while_loop(lambda c: (c[0] < max_live) & (c[0] < total), body, init)
        _, final_s, final_v, final_f, final_next, final_ms, final_zg, final_ma = final
        return finish(final_s, final_v, final_f, final_next, final_ms, final_zg, final_ma)

    # A decode step's passes take no branch: a GPU reads its predicate back on the host. Else a row of no
    # more live windows than it keeps takes them all unranked, an observer scoring them within a pass's
    # width alone: past it, the chunked passes state its statistics.
    if steady or (observing and min(total, kept) > chunk):
        return scored_path()
    return jax.lax.cond(max_live <= kept, short_path, scored_path)


def _windows_winners(spec: QSA, query, blocks: jax.Array | PagedEntries,
                     firsts: jax.Array | PagedEntries | None, start, place, indexer: QSAIndexer
                     ) -> tuple[jax.Array, jax.Array]:
    """Select up to `spec.blocks` winning window first slots `[B, Q, kept]` (ascending in slot order, `-1`
    past the count) and their counts `[B, Q]` over each row's live windows `[0, live[row])` without
    allocating or ranking full table width (rows 19335, 19417, 19555): a chunk of the table at a time, each
    row-shard ending at its own `max(live)` with zero collectives. A few queries (a decode step's, a verified
    block's), whose scores, and agreements where they are written (`sums_in_launch`), take no more room than
    the window keys they are made of, rank it in one pass: the
    call reaches no page past twice its rows' own (`KVStore.paged_entries`), its scores read none past a
    row's `live`, and a chunk's launches, and its end read back on the host, cost a query more than its rows
    do (row 19031). When `SELECTIONS` is mutable, collects bounded per-query margin statistics and sows them
    via `mla.sow_selection_bounds`."""
    from jax.sharding import PartitionSpec as P

    from .mla import sow_selection_bounds

    kept = spec.blocks
    total = blocks.count if isinstance(blocks, PagedEntries) else blocks.shape[1]
    batch, queries = place.shape
    observing = _is_observing(indexer)
    if total == 0 or kept == 0:
        win_f = jnp.full((batch, queries, kept), -1, jnp.int32)
        win_c = jnp.zeros((batch, queries), jnp.int32)
        if observing:
            score_dt = at_least_fp32(query.dtype)
            sow_selection_bounds(
                indexer,
                jnp.full((batch, queries), jnp.inf, score_dt),
                jnp.full((batch, queries), -jnp.inf, score_dt),
                jnp.zeros((batch, queries), score_dt),
                jnp.full((batch, queries), jnp.inf, score_dt),
                jnp.zeros((batch, queries), score_dt),
            )
        return win_f, win_c
    local = functools.partial(_rank_local_windows, spec, indexer=indexer, total=total, observing=observing)

    def unpack(ranked: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        if observing:
            win_f, win_c, *bounds = ranked
            sow_selection_bounds(indexer, *bounds)
            return win_f, win_c
        return ranked[0], ranked[1]

    if automatic_axes():
        b_axis, q_axis = rows_on_mesh(query)
        mesh_ctx: contextlib.AbstractContextManager = contextlib.nullcontext()
    else:
        placed = explicit_spec(query)
        if placed is None or not placed.spec.partitions or placed.spec.partitions[0] is None:
            b_in = blocks.ungrouped() if isinstance(blocks, PagedEntries) else blocks
            f_in = firsts.ungrouped() if isinstance(firsts, PagedEntries) else firsts
            return unpack(local(query, b_in, f_in, start, place))
        b_axis = placed.spec.partitions[0]
        q_axis = placed.spec.partitions[1] if len(placed.spec.partitions) > 1 else None
        mesh_ctx = typed_mesh(query)
    out_specs = ((P(b_axis, q_axis, None), P(b_axis, q_axis), *(P(b_axis, q_axis),) * 5)
                 if observing else (P(b_axis, q_axis, None), P(b_axis, q_axis)))
    with mesh_ctx:
        b_held, b_spec = (_pool_on_shards(blocks, b_axis) if isinstance(blocks, PagedEntries)
                          else (blocks, P(b_axis, None, None)))
        if isinstance(firsts, PagedEntries):
            f_held, f_spec = _pool_on_shards(firsts, b_axis)
        elif firsts is None:
            f_held, f_spec = None, None
        else:
            f_held, f_spec = firsts, P(b_axis, None)
        ranked = manual_map(
            local,
            (P(b_axis, q_axis, None, None), b_spec, f_spec, P(b_axis, q_axis), P(b_axis, q_axis)),
            out_specs,
        )(query, b_held, f_held, start, place)
    return unpack(ranked)


def _slots_from_winners(win_firsts, win_count, start, place, *, ratio: int, kept: int):
    """Expand winning window first slots `[B, Q, kept]` and `win_count` `[B, Q]` plus each query's
    unfinished prefix into kept KV slots `[B, Q, kept * ratio + ratio - 1]` and slot counts `[B, Q]`."""
    windows = win_count[..., None] * ratio
    prefix = (start + (place - start + 1) // ratio * ratio)[..., None]
    held = windows + jnp.where(place[..., None] >= 0, place[..., None] + 1 - prefix, 0)
    at = jnp.arange(kept * ratio + ratio - 1, dtype=jnp.int32)
    windowed = win_firsts[..., jnp.minimum(at // ratio, kept - 1)] + at % ratio
    slots = jnp.where(at < windows, windowed, jnp.where(at < held, prefix + at - windows, 0))
    return slots, held[..., 0]


def decode_slots(spec: QSA, query, blocks, firsts, start, place, indexer: QSAIndexer):
    """Each decoding query's keys (the module doc's step 3) as the cache's slots `[B, Q, budget + ratio - 1]`
    it reads and their counts `[B, Q]`, its queries `[B, Q, heads, width]` turned already, each at slot
    `place` `[B, Q]` (-1 none) of a document from slot `start` `[B, Q]`: the windows of its document it sees
    whole among its row's (their keys `blocks` and first slots `firsts`, `closed_windows`' entries, each at
    its own: a paged cache's entry another row left names another; `window_keys`), scored and kept via
    `_windows_winners` (bounded live chunks in both observed and unobserved modes), then its unfinished
    prefix, in slot order, the slots past the count 0."""
    win_firsts, win_count = _windows_winners(spec, query, blocks, firsts, start, place, indexer)
    return _slots_from_winners(win_firsts, win_count, start, place,
                               ratio=spec.indexer_compress_ratio, kept=spec.blocks)


def piece_bits(spec: QSA, query, blocks, firsts, slots, starts, held, indexer: QSAIndexer) -> KeyBits:
    """A prompt piece's selected keys as bits over its row's cache (`KeyBits`, `selected_slot_bits`): its
    queries `[P, Q, heads, width]` turned already, at slots `slots` `[P, Q]` (-1 padding), each keeping the
    windows of its document it sees whole among its row's (keys `blocks` `[P, G, width]`, first slots
    `firsts` `[P, G]`, `window_keys`) via `_windows_winners` (bounded live chunks in both observed and
    unobserved modes), and its unfinished prefix, each key's window its document's (`starts` `[P, T]`, its
    slots' documents' first slots) where the row holds it (`held` `[P, T]`): no `[P, Q, T]` mask formed."""
    ratio = spec.indexer_compress_ratio
    own = jnp.take_along_axis(starts, jnp.maximum(slots, 0), axis=1)
    # A document's id its first slot past zero, a slot the row holds no key at none's.
    documents = (own + 1, jnp.where(held, starts + 1, 0))
    win_firsts, win_count = _windows_winners(spec, query, blocks, firsts, own, slots, indexer)
    kept_slots, kept_count = _slots_from_winners(win_firsts, win_count, own, slots,
                                                 ratio=ratio, kept=spec.blocks)
    return selected_slot_bits(kept_slots, kept_count, documents)


def seen_windows(spec: QSA, query, keys, key_docs, places, query_docs, turn, indexer: QSAIndexer, *,
                 traced: bool = False) -> tuple:
    """A cached call's windows over the keys its queries see, where its call hides some of its row's
    (`attention_key_valid`): a query's windows are its visible keys in turn (the module doc's step 2), where
    the cache keeps each document's every key's (`closed_windows`), so the call pools its own from the keys'
    raw keys `keys` `[B, T, width]`, each of its row's documents' visible keys (`key_docs` `[B, T]`, each
    slot's document's id, 0 where no query sees it) in turn (`document_windows`), normed and turned as the
    cache's windows are (`window_keys`, by the call's own norm where `traced`). A visible key's rank in its
    document is the same for every query of it (a cached call's queries see their own documents' keys up to
    their own), so its queries `[B, Q, heads, width]`, at slots `places` `[B, Q]` (-1 none) of documents
    `query_docs` `[B, Q]`, choose among them as a call's own windows (`_windows_seen`). Returns the windows,
    each query's choice of them `[B, Q, T]` and where its unfinished prefix starts `[B, Q]`."""
    windows = document_windows(key_docs, key_docs != 0, spec.indexer_compress_ratio)
    firsts = windows.sources[..., 0]
    blocks = window_keys(indexer, window_means(windows.gathered(keys)), firsts, turn, traced=traced)
    chosen, tail = _windows_seen(spec, query, windows, blocks, places, query_docs, indexer)
    return windows, chosen, tail


def seen_bits(spec: QSA, windows, chosen, tail, places, key_docs, query_docs) -> KeyBits:
    """A cached call's queries' selections over the keys they see (`seen_windows`') as bits over its row's
    keys (`piece_bits`' words): each chosen window's keys, read off each key's window, and its unfinished
    prefix to its own slot, each key its query's document's and visible alone (`documents`): its words
    within the call's causality, documents and validity, as `qsa_bits`' (`KeyBits.bounded`), so its walks
    read them as written."""
    runs = jnp.where((places >= 0)[..., None], _prefix_runs(tail, places), 0)
    return KeyBits(_windows_packed(windows, chosen, runs, (query_docs, key_docs)), documented=True,
                   bounded=True, reads=spec.kept_keys)


def _windows_packed(windows, chosen, runs, documents) -> jax.Array:
    """The words (`selected_bits`') of each query's chosen `windows` (`chosen` `[B, Q, T]`, each key read off
    its own window, `_window_keys`) and its own run `runs` `[B, Q, 2]` (its unfinished prefix), each key set
    for its query's document alone (`documents`, the queries' and the keys' ids): `qsa_bits`' and a cached
    call's (`seen_bits`), within their causality, documents and validity."""
    _, keys = documents[1].shape
    groups = row_shards(functools.partial(_window_keys, length=keys), windows.sources, windows.live)
    return selected_bits(chosen, groups, runs, documents).words


def seen_slots(spec: QSA, windows, chosen, tail, places, starts, key_docs):
    """A cached call's queries' kept keys over the keys they see (`seen_windows`') as the slots `[B, Q,
    budget + ratio - 1]` each reads and their counts `[B, Q]` (`decode_slots`'): its chosen windows' own
    slots (`DocumentWindows.sources`), then the visible keys of its unfinished prefix, from where it starts
    (`tail`, its document's first slot `starts` `[B, Q]` where it holds no complete window) to its own slot,
    in slot order, the slots past the count 0."""
    kept = functools.partial(_seen_kept, ratio=spec.indexer_compress_ratio, kept=spec.blocks)
    return rows_mapped(kept, chosen != 0, windows.sources, key_docs != 0, jnp.maximum(tail, starts), places)


def _seen_kept(chosen, sources, seen, first, place, *, ratio: int, kept: int):
    """`seen_slots`' slots `[B, Q, kept * ratio + ratio - 1]` and counts `[B, Q]` of each query's kept
    windows `chosen` `[B, Q, T]` (their slots `sources` `[B, T, ratio]`, gathered at the chosen ones' ids),
    then its row's visible keys (`seen` `[B, K]`) from `first` to `place` `[B, Q]`, by their ranks among
    the row's visible ones (each rank's slot read back), the ranks formed once a row."""
    batch, queries, entries = chosen.shape
    keys = seen.shape[1]
    # Each query's chosen windows' ids in order, `kept` past them none.
    order = jnp.where(chosen, jnp.cumsum(chosen, axis=-1, dtype=jnp.int32) - 1, kept)
    rows, lanes = jnp.arange(batch)[:, None, None], jnp.arange(queries)[None, :, None]
    ids = jnp.full((batch, queries, kept), entries, jnp.int32).at[rows, lanes, order].set(
        jnp.broadcast_to(jnp.arange(entries, dtype=jnp.int32), chosen.shape), mode='drop')
    at_ids = jnp.minimum(ids, entries - 1).reshape(batch, queries * kept, 1)
    taken = jnp.take_along_axis(sources, jnp.broadcast_to(at_ids, (batch, queries * kept, ratio)),
                                axis=1).reshape(batch, queries, kept * ratio)
    windows = jnp.sum(chosen, axis=-1, dtype=jnp.int32) * ratio
    # Each visible key's rank among its row's, and each rank's slot, once a row.
    rank = jnp.cumsum(seen, axis=1, dtype=jnp.int32) - seen
    ranked = jnp.zeros_like(rank).at[jnp.arange(batch)[:, None], jnp.where(seen, rank, keys)].set(
        jnp.broadcast_to(jnp.arange(keys, dtype=jnp.int32), rank.shape), mode='drop')
    after = jnp.concatenate([rank, jnp.sum(seen, axis=1, dtype=jnp.int32)[:, None]], axis=1)
    lo = jnp.take_along_axis(after, jnp.clip(first, 0, keys), axis=1)
    hi = jnp.take_along_axis(after, jnp.clip(place + 1, 0, keys), axis=1)
    held = windows + jnp.where(place >= 0, jnp.maximum(hi - lo, 0), 0)
    at = jnp.arange(kept * ratio + ratio - 1, dtype=jnp.int32)
    windowed = taken[..., jnp.minimum(at, kept * ratio - 1)]
    prefixed = jnp.take_along_axis(ranked, jnp.clip(lo[..., None] + at - windows[..., None], 0, keys - 1)
                                   .reshape(batch, -1), axis=1).reshape(batch, queries, -1)
    slots = jnp.where(at < windows[..., None], windowed, jnp.where(at < held[..., None], prefixed, 0))
    return slots, held
