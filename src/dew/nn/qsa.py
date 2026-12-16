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
(`CausalSelfAttention.qsa`). The blocks of a key are the same for every query that sees it, a causal
layer's visibility running in order over each document's real keys, so each block pools once
(`qsa_selection`); a training call reads its selection as its keys' bits (`qsa_bits`). The indexer's raw
keys and their places wait in the `cache` collection beside the layer's keys, at the same slots, as
`index_keys` and `index_places`.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.nn.dense import Dense

from .attention_masks import KeyBits
from .derivatives import straight_through
from .documents import document_windows
from .flops import real_lengths
from .joined import members_apart
from .norms import RMSNorm
from .precision import float32_dot_general
from .protocols import ProjectionGroup
from .residuals import SELECTION
from .sharding import HEADS, RESIDUAL, row_shards
from .sparse_selection import index_agreements, selected_bits, summed_agreements, top_k_keys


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


def _scores(spec, query, mean, first, turn, indexer):
    """Each query's blocks' scores `[B, S, G]`, its heads' agreements with the blocks' keys summed past their
    relu, summed in a launch of their own where one runs (`summed_agreements`, the agreements never in
    memory), and those agreements `[B, S, heads, G]` where a caller opening the selections reads them
    (`mla.sow_selection`), else None. The scores rank alike either way: an observer's are the launch's,
    their derivative the written agreements' sum's (`derivatives.straight_through`), so observing a
    selection changes none of it."""
    from .mla import SELECTIONS  # mla reads the attention mixers, which read this module

    block_keys = turn(indexer.pooled(mean), first)
    scale = spec.indexer_head_dim ** -0.5
    summed = summed_agreements(query, block_keys, scale)
    observed = not indexer.is_initializing() and indexer.is_mutable_collection(SELECTIONS)
    if summed is not None and not observed:
        return summed, None
    agreements = index_agreements(query, block_keys)
    written = jnp.sum(jnp.maximum(agreements, 0), axis=-2) * scale
    return (written if summed is None else straight_through(written, summed)), agreements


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
    input, which every rung saves), the one word past them `bits_words` appends riding along so its walks
    take them with no pad copy: integers no derivative reads, so a backward replays none of the indexer; past
    them (a long context's words grow as its length squared, 2 GiB a row at 131K keys) a rung keeps none and
    forms them again."""
    from .block_sparse import window_runs
    from .kernels.templates.attention import key_words

    batch, length = query.shape[:2]
    docs = jnp.ones((batch, length), jnp.int32) if documents is None else jnp.asarray(documents)
    real = docs != 0
    if valid is not None:
        real = real & jnp.broadcast_to(valid, real.shape)
    windows = document_windows(docs, real, spec.indexer_compress_ratio)
    mean = windows.gathered(keys.astype(jnp.promote_types(keys.dtype, jnp.float32))).mean(axis=2)
    scores, agreements = _scores(spec, query, mean.astype(keys.dtype), windows.sources[..., 0], turn, indexer)
    ends = window_runs(windows)[..., 1]
    slots = jnp.arange(length, dtype=jnp.int32)[None, :, None]
    complete = (windows.live[:, None] & (ends[:, None] <= slots + 1)
                & (windows.document[:, None] == docs[..., None]))
    _sown(indexer, scores, agreements, complete, spec.blocks)
    chosen = top_k_keys(scores, complete, spec.blocks)
    # The tail starts after the last complete window, even when that window was discarded.
    start = _tail_starts(windows, ends, docs)
    own = jnp.stack((start, jnp.broadcast_to(slots[..., 0] + 1, start.shape)), axis=-1)
    groups = row_shards(functools.partial(_window_keys, length=length), windows.sources, windows.live)
    words = selected_bits(chosen, groups, own, (docs, jnp.where(real, docs, 0))).words
    # Its keys' bits against `kept` (`key_words`), not the word past them `bits_words` appends (no key's): a
    # call whose layer input holds its bits to the byte (32768 tokens at width 2048 in bf16, 128 MiB each)
    # kept none, its backward ranking again.
    held = batch * key_words(length) * length * words.dtype.itemsize
    return KeyBits(checkpoint_name(words, SELECTION) if held <= kept else words, documented=True,
                   bounded=True)


def _tail_starts(windows, ends, docs) -> jax.Array:
    """Each query's last complete window's end `[B, S]` (`qsa_bits`' `complete`: its document's live windows
    closed at or before it; 0 where none): by binary search over the windows, which `document_windows` lays
    out by document and within one by their ends (`ends` `[B, T]`, `window_runs`'), its count of live
    windows ordered before (its document, its place + 1) less its count before its document, the last of
    them its own. O(S log T), where the reduction over each query's every window read `[B, S, T]` (row
    16992: 155.6 ms a step at 32768 tokens on 8x B300), whatever the documents' layout."""
    batch, length = docs.shape
    entries = ends.shape[1]
    if not entries:
        return jnp.zeros((batch, length), jnp.int32)
    live = jnp.sum(windows.live, axis=1, dtype=jnp.int32)[:, None]
    places = jnp.arange(1, length + 1, dtype=jnp.int32)[None]

    def counted(before: Callable[[jax.Array, jax.Array], jax.Array]) -> jax.Array:
        # The live windows a prefix of, those `before` holds of: binary search, each step a gather a query.
        lo, hi = jnp.zeros((batch, length), jnp.int32), jnp.broadcast_to(live, (batch, length))
        for _ in range(entries.bit_length()):
            mid = (lo + hi) // 2
            at = jnp.minimum(mid, entries - 1)
            taken = before(jnp.take_along_axis(windows.document, at, axis=1),
                           jnp.take_along_axis(ends, at, axis=1))
            active = lo < hi
            lo, hi = jnp.where(active & taken, mid + 1, lo), jnp.where(active & ~taken, mid, hi)
        return lo

    lower = counted(lambda document, end: document < docs)
    upper = counted(lambda document, end: (document < docs) | ((document == docs) & (end <= places)))
    return jnp.where(upper > lower, jnp.take_along_axis(ends, jnp.maximum(upper - 1, 0), axis=1), 0)


def _window_keys(sources, live, *, length: int):
    """Each key's complete window `[B, S]` by the windows' `sources` `[B, T, ratio]` where `live`, -1 a key of
    none: a live window's keys its own alone, a window past the live ones naming none."""
    batch, count, _ = sources.shape
    named = jnp.where(live, jnp.arange(count, dtype=jnp.int32), -1)
    rows = jnp.arange(batch)[:, None, None]
    return jnp.full((batch, length), -1, jnp.int32).at[rows, sources].max(
        jnp.broadcast_to(named[..., None], sources.shape))


def qsa_selection(spec: QSA, query, keys, visible, turn, indexer: QSAIndexer):
    """Each query's selected keys `[B, S, T]`, a subset of the `visible` ones `[B, S, T]` (the module doc).

    `query` `[B, S, heads, width]` is turned already; `keys` `[B, T, width]` are the raw keys;
    `turn(block_keys, first)` turns block keys `[B, G, width]` at their first keys' slots `[B, G]`. A key's
    rank among the keys a query sees is the same for every query that sees it, so it is read off the last
    query that does."""
    batch, length, total = visible.shape
    ratio = spec.indexer_compress_ratio
    rank = jnp.cumsum(visible, axis=-1, dtype=jnp.int32) - 1  # [B, S, T]
    seen = jnp.any(visible, axis=1)  # [B, T]
    last = (length - 1) - jnp.argmax(visible[:, ::-1, :], axis=1)  # the last query that sees each key
    key_rank = jnp.take_along_axis(rank, last[:, None, :], axis=1)[:, 0]  # [B, T]
    # Blocks numbered over the row in slot order: a seen key at a rank divisible by the block opens one.
    opens = seen & (key_rank % ratio == 0)
    block = jnp.where(seen, jnp.cumsum(opens, axis=-1, dtype=jnp.int32) - 1, total)  # [B, T]; total: none
    slots = jnp.arange(total)
    wide = jnp.promote_types(keys.dtype, jnp.float32)

    def pooled(keys, block, seen):
        count = jax.ops.segment_sum(seen.astype(jnp.int32), block, num_segments=total + 1)[:total]
        summed = jax.ops.segment_sum(jnp.where(seen[:, None], keys.astype(wide), 0), block,
                                     num_segments=total + 1)[:total]
        first = jax.ops.segment_min(jnp.where(seen, slots, total), block, num_segments=total + 1)[:total]
        last_slot = jax.ops.segment_max(jnp.where(seen, slots, -1), block, num_segments=total + 1)[:total]
        return summed / jnp.maximum(count, 1)[:, None], count, first, last_slot

    mean, count, first, last_slot = jax.vmap(pooled)(keys, block, seen)
    scores, agreements = _scores(spec, query, mean.astype(keys.dtype), jnp.minimum(first, total - 1), turn,
                                 indexer)
    # A block is a candidate for a query that sees its last key, whole.
    complete = (count == ratio)[:, None, :] & jnp.take_along_axis(
        visible, jnp.broadcast_to(jnp.maximum(last_slot, 0)[:, None, :], (batch, length, total)), axis=-1)
    _sown(indexer, scores, agreements, complete, spec.blocks)
    chosen = top_k_keys(scores, complete, spec.blocks)  # [B, S, G]: whether each query keeps each block
    key_block = jnp.broadcast_to(jnp.minimum(block, total - 1)[:, None, :], (batch, length, total))
    in_complete = jnp.take_along_axis(complete, key_block, axis=-1) & (block < total)[:, None, :]
    picked = jnp.take_along_axis(chosen, key_block, axis=-1)
    return visible & (picked | ~in_complete)
