"""Block-selected attention: each query reads the keys of the key blocks it selects, the attention template's
indexed form (docs/design/kernel-templates.md §5; its §A rows 36, 37, 59, 60 and 64).

A selection is each query's key blocks `[B, R, Q, S]` (-1 where it selects none; `R` a GQA group's or a
query head's), from a scoring pass the model runs in XLA, selecting through
`dew.nn.sparse_selection.top_k_selection`: MoBA's gate over chunk-mean keys (`moba_selection`), NSA's
compressed branch's weights (`nsa_selection`), MiniMax's learned indexer max-pooled to blocks
(MSA's index branch `MsaIndexer`, its selection `msa_selected`, MiniMax M3's at its forced first and local
blocks, and its loss `msa_query_kls`), InfLLM-V2's two-window pooling
(`infllm_selection`; its attention, dense below 8192 keys, `infllm_attention`); a caller's block mask is a
call's key runs (`block_mask_runs`). `dew.nn.sparse_selection.selected_attention` runs it, each selected
block one of the key runs `scaled_dot_product_attention` takes (`key_runs`), which Rime's launch walks as the
selected blocks alone (`rime.attention`'s spans): work a query block's selected blocks, not its keys. A
selection takes no gradient."""

import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from flax.linen.dtypes import promote_dtype
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.layout import valid_order
from dew.nn.activations import logistic, silu
from dew.nn.attention import AttentionImpl, reference_scores, scaled_dot_product_attention, score_precision
from dew.nn.dense import Dense
from dew.nn.documents import CrossDocuments, DocumentWindows, document_windows
from dew.nn.inspection import INDEXER_COLLECTION, QK
from dew.nn.kv_cache import cached_validity
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import AttentionMixer, CausalSelfAttention, exclusive_self_attention, gated
from dew.nn.mla import indexer_log_target, sow_selection
from dew.nn.precision import at_least_fp32, float32_einsum, fp32_sum
from dew.nn.residuals import Residual
from dew.nn.sparse_selection import (
    SELECTING,
    block_maxima,
    block_runs,
    compressed_agreement,
    forced_blocks,
    selected_attention,
    selection_mask,
    top_k_selection,
)

if TYPE_CHECKING:
    from dew.nn.protocols import IndexedMixer


def _earlier_blocks(queries: int, blocks: int, block: int) -> jax.Array:
    """`[Q, Kb]`: whether key block j lies wholly before query i's own block (a causal selection's
    candidates)."""
    own = jnp.arange(queries)[:, None] // block
    return jnp.arange(blocks)[None, :] < own


class MobaChunks(NamedTuple):
    """A call's keys in MoBA's chunks (`moba_chunks`): each document's complete windows of `block` of its
    real tokens from its first (`dew.nn.documents.document_windows`), the candidates a query's gate ranks,
    and each query's own chunk, the keys of its document's chunk up to it."""

    windows: DocumentWindows
    rank: jax.Array
    """`[B, Q]`: each query's rank among its document's real keys."""
    document: jax.Array
    """`[B, Q]`: each query's document."""
    own: jax.Array
    """`[B, Q, 2]`: each query's own chunk's run, its first key to the key past the query's own."""


def moba_chunks(keys: int, block: int, *, segments: jax.Array | None = None, valid: jax.Array | None = None,
                slots: jax.Array | None = None, rows: int = 1) -> MobaChunks:
    """A call's `keys` keys in MoBA's chunks of `block` (`MobaChunks`; moba_naive.py's varlen form, each
    sequence chunked from its start): its keys' documents `segments` `[B, K]` (one a row where None), their
    real ones where `valid` `[B, K]` marks them (every one where None), each document a run of the row's
    slots (`dew.nn.inputs.document_starts`); `slots` `[B, Q]` each query's own key, its index where None (a
    call whose queries are its keys)."""
    segments = jnp.zeros((rows, keys), jnp.int32) if segments is None else jnp.asarray(segments)
    rows = segments.shape[0]
    windows = document_windows(segments, valid, block)
    real = jnp.ones((rows, keys), bool) if valid is None else jnp.broadcast_to(jnp.asarray(valid, bool),
                                                                               (rows, keys))
    slots = jnp.broadcast_to(jnp.arange(keys), (rows, keys)) if slots is None else slots
    at = jnp.maximum(slots, 0)
    rank, document = (jnp.take_along_axis(field, at, axis=-1)
                      for field in (windows.query_rank, windows.query_document))
    # Each key's chunk's first real key: the last that opens a chunk at or before it, in its own document,
    # its documents each a run of the row's slots.
    opens = real & (windows.query_rank % block == 0)
    first = jax.lax.cummax(jnp.where(opens, jnp.arange(keys), 0), axis=1)
    start = jnp.take_along_axis(first, at, axis=-1)
    own = jnp.stack([jnp.where(slots >= 0, start, 0), jnp.where(slots >= 0, slots + 1, 0)], axis=-1)
    return MobaChunks(windows, rank, document, own)


def window_runs(windows: DocumentWindows) -> jax.Array:
    """`[B, T, 2]`: each window's run, its first key to the key past its last, empty where it is no
    document's complete window (`DocumentWindows.live`)."""
    first, last = windows.sources[..., 0], windows.sources[..., -1]
    return jnp.stack([jnp.where(windows.live, first, 0), jnp.where(windows.live, last + 1, 0)], axis=-1)


def moba_gate(query: jax.Array, key: jax.Array, chunks: MobaChunks,
              block: int) -> tuple[jax.Array, jax.Array]:
    """MoBA's gate (arXiv 2502.13189; moba_naive.py, which widens both its operands to fp32): each query
    head's query `[B, Q, H, D]` against each complete window's mean key of its group (`key`
    `[B, K, G, D]`), fp32, `[B, H, Q, T]`, and the windows it may rank `[B, Q, T]`: its own document's
    before its own chunk."""
    rows, queries, heads, width = query.shape
    groups = key.shape[2]
    windows = chunks.windows
    flat = key.astype(jnp.float32).reshape(rows, key.shape[1], groups * width)
    means = jnp.mean(windows.gathered(flat), axis=2).reshape(rows, -1, groups, width)
    grouped = query.astype(jnp.float32).reshape(rows, queries, groups, heads // groups, width)
    with jax.named_scope(SELECTING):
        gate = float32_einsum("bqghd,btgd->bghqt", grouped, means).reshape(rows, heads, queries, -1)
    keep = (windows.live[:, None, :] & (windows.document[:, None, :] == chunks.document[..., None])
            & (windows.window[:, None, :] < (chunks.rank // block)[..., None]))
    return jax.lax.stop_gradient(gate), keep


def moba_selection(gate: jax.Array, keep: jax.Array, top_k: int) -> jax.Array:
    """MoBA's selection of `gate` `[B, H, Q, T]` among the windows `keep` `[B, Q, T]` lets each query rank
    (`moba_gate`): the `top_k - 1` highest, beside its own chunk, which moba_naive.py forces into its
    `top_k` (`MobaChunks.own`): `[B, H, Q, top_k - 1]`, -1 where fewer."""
    return top_k_selection(gate, keep[:, None], top_k - 1)


class NsaGeometry(NamedTuple):
    """NSA's branches' keys over a call's documents (`nsa_geometry`), each document's from its own first real
    key, as the document alone lays them: its compressed keys `length` keys every `stride` (`pieces` its
    windows of `stride`, a compressed key `length // stride` of them in turn), its blocks of `block`
    (`chunks`, MoBA's, each query's own among them), and each query's window."""

    pieces: DocumentWindows
    chunks: MobaChunks
    reach: jax.Array
    """`[B, Q, C]`: the compressed keys each query reads, its own document's whose last key it reaches."""
    spread: jax.Array
    """`[B, C, T]`: how many of eq. 9's pairs take compressed key c to block t, its own document's."""
    keep: jax.Array
    """`[B, Q, T]`: the blocks each query ranks, its own document's complete ones before its own."""
    forced: jax.Array
    """`[B, Q, initial + local - 1]`: the blocks each query takes whatever their scores, its document's first
    `initial` and the `local - 1` before its own (its own its `chunks.own` run), -1 for none."""
    window: jax.Array
    """`[B, Q, 2]`: each query's window's run, from its document's real key `window - 1` before its own (a
    hole between them the call's key validity hides) to its own."""


def _held(windows: DocumentWindows) -> DocumentWindows:
    """`windows` of at least one entry: a call shorter than one window's keys holds one dead entry (no
    document's complete window, `DocumentWindows.live` False), so its tables, reads and selections keep their
    shapes, its reads gather a slot that no query reads and its selections name an empty run."""
    dead = max(1 - windows.live.shape[1], 0)

    def padded(x, *, fill):
        return jnp.pad(x, ((0, 0), (0, dead), *((0, 0),) * (x.ndim - 2)), constant_values=fill)

    return windows._replace(sources=padded(windows.sources, fill=0), first=padded(windows.first, fill=False),
                            live=padded(windows.live, fill=False), document=padded(windows.document, fill=-1),
                            window=padded(windows.window, fill=0))


def nsa_geometry(keys: int, *, stride: int, length: int, block: int, window: int, initial: int = 1,
                 local: int = 2, segments: jax.Array | None = None, valid: jax.Array | None = None,
                 slots: jax.Array | None = None, rows: int = 1) -> NsaGeometry:
    """`NsaGeometry` of a call's `keys` keys of documents `segments` `[B, K]` (one a row where None), their
    real ones where `valid` marks them, `slots` `[B, Q]` each query's own key (its index where None), as
    `moba_chunks` reads them: compressed keys of `length` keys every `stride` (arXiv 2502.11089 eq. 7), blocks
    of `block` ranked by eq. 9's spread of their weights (`stride` dividing both), the first `initial` and the
    `local` ending at a query's own forced (the paper's n counts them), and its window of `window` keys, its
    document's real ones (a hole `valid` marks in it read by none). A call shorter than a block or a stride
    holds one dead entry of each table (`_held`)."""
    chunks = moba_chunks(keys, block, segments=segments, valid=valid, slots=slots, rows=rows)
    chunks = chunks._replace(windows=_held(chunks.windows))
    rows = chunks.rank.shape[0]
    segments = jnp.zeros((rows, keys), jnp.int32) if segments is None else segments
    pieces = _held(document_windows(segments, valid, stride))
    blocks, steps, count = chunks.windows, length // stride, pieces.live.shape[1]
    # A compressed key `steps` pieces in turn, all of one document's complete windows.
    last = jnp.minimum(jnp.arange(count) + steps - 1, count - 1)
    whole = (pieces.live & pieces.live[:, last] & (pieces.document[:, last] == pieces.document)
             & (jnp.arange(count) + steps - 1 < count))
    own = chunks.rank // block
    document = chunks.document[..., None]
    reach = (whole[:, None] & (pieces.document[:, None] == document)
             & (pieces.window[:, None] * stride + length <= chunks.rank[..., None] + 1))
    # Eq. 9: compressed key c of window w reaches block t of index b `ways[w - (block / stride) b]` times.
    ways = np.convolve(np.ones(block // stride), np.ones(steps))
    offset = pieces.window[:, :, None] - (block // stride) * blocks.window[:, None, :]
    spread = jnp.where(whole[:, :, None] & blocks.live[:, None, :]
                       & (pieces.document[:, :, None] == blocks.document[:, None, :])
                       & (offset >= 0) & (offset < len(ways)),
                       jnp.asarray(ways, jnp.float32)[jnp.clip(offset, 0, len(ways) - 1)], 0.0)
    same = blocks.live[:, None] & (blocks.document[:, None] == document)
    keep = same & (blocks.window[:, None] < own[..., None])
    # Each query's document's first block's entry, its blocks after it in turn.
    first = jnp.argmax(same & (blocks.window[:, None] == 0), axis=-1)
    taken = jnp.concatenate([jnp.broadcast_to(jnp.arange(initial), (*own.shape, initial)),
                             own[..., None] - jnp.arange(local - 1, 0, -1)], axis=-1)
    forced = jnp.where((taken >= 0) & (taken < own[..., None]), first[..., None] + taken, -1)
    slot = jnp.broadcast_to(jnp.arange(keys), own.shape) if slots is None else slots
    # A window's first key the slot of its document's real key `window - 1` before the query's own (its
    # document's first where nearer): the row's real keys in order, a document's a run of them.
    real = jnp.ones((rows, keys), bool) if valid is None else jnp.broadcast_to(jnp.asarray(valid, bool),
                                                                               (rows, keys))
    order, _ = valid_order(real)
    counted = jnp.cumsum(real, axis=1, dtype=jnp.int32) - 1
    first_real = (jnp.take_along_axis(counted, jnp.maximum(slot, 0), axis=1)
                  - jnp.minimum(chunks.rank, window - 1))
    start = jnp.take_along_axis(order, jnp.clip(first_real, 0, keys - 1), axis=1)
    runs = jnp.stack([start, slot + 1], axis=-1)
    return NsaGeometry(pieces, chunks, reach, spread, keep, forced,
                       jnp.where((slot >= 0)[..., None], runs, 0))


def nsa_selection(compressed_weights: jax.Array, geometry: NsaGeometry, *, top_k: int) -> jax.Array:
    """NSA's selection (arXiv 2502.11089 §3.3.2): a GQA group's compressed branch's attention weights
    `[B, G, h, Q, C]` (its `h` heads' softmax over its compressed keys, eq. 8) summed over the group's heads
    (eq. 10), spread onto its document's blocks by eq. 9 (`NsaGeometry.spread`), the `top_k` highest of the
    earlier ones beside those it forces (`NsaGeometry.forced`): block entries `[B, G, Q, top_k + F]`."""
    weights = jax.lax.stop_gradient(compressed_weights).sum(axis=2)
    scores = jnp.einsum("bgqc,bct->bgqt", weights, geometry.spread)
    return top_k_selection(scores, geometry.keep[:, None], top_k,
                           forced=jnp.broadcast_to(geometry.forced[:, None], (*scores.shape[:2],
                                                                              *geometry.forced.shape[1:])))


def nsa_attention(query: jax.Array, key: jax.Array, value: jax.Array, compressed_key: jax.Array,
                  compressed_value: jax.Array, gates: jax.Array, geometry: NsaGeometry, *, stride: int,
                  length: int, top_k: int, window_key: jax.Array | None = None,
                  window_value: jax.Array | None = None, slots: jax.Array | None = None,
                  key_valid: jax.Array | None = None, members: int = 1,
                  own: tuple[jax.Array, jax.Array] | None = None, **options) -> jax.Array:
    """NSA's attention (arXiv 2502.11089 §3), three branches a GQA group over its call's documents
    (`NsaGeometry`), gated: the compressed branch over the compressed keys and values `[B, C, G, D]` each
    query reaches (eq. 7, 8), the selected branch over `key` and `value`'s blocks its weights select
    (`nsa_selection`) and its own, and the window branch over its window of `window_key` and `window_value`
    (each branch its own keys and values, §3.3.3; the selected branch's where not given), each of the last
    two through the template's indexed form (`selected_attention`, `options` its call's), combined by
    `gates` `[B, Q, H, 3]` in XLA (the gate combine a pointwise op, kernel-templates.md §A row 36). `query`
    `[B, Q, G * h, D]`, `key` and `value` `[B, K, G, D]`; `slots` `[B, Q]` each query's own key where the
    call's queries are not its keys (a cache's), `key_valid` `[B, K]` the call's real keys. A group's heads
    are `members` interleaved (`paired_heads`: a differential pass's own heads beside its reference's), each
    member's selecting its blocks apart, as each computes alone. `own`, where given, is each query's own
    value in the selected branch's values and in the window's `[B, Q, G, D]`, whose projection each branch's
    output leaves out (`exclusive_self_attention`; the compressed branch's values the selected's
    compressed)."""
    rows, queries, heads, _ = query.shape
    weights, _ = compressed_agreement(query, compressed_key, stride=stride, length=length,
                                      reach=geometry.reach)
    groups, compressed = weights.shape[1], weights.shape[-1]
    compressed_out = jnp.einsum("bghqc,bcgd->bqghd", weights, compressed_value.astype(weights.dtype))
    # Each member's heads of a group their own selection: the group's heads laid member by member.
    by_member = jnp.swapaxes(weights.reshape(rows, groups, -1, members, queries, compressed), 2, 3)
    selected = nsa_selection(by_member.reshape(rows, groups * members, -1, queries, compressed), geometry,
                             top_k=top_k)
    attend = functools.partial(selected_attention, slots=slots, key_valid=key_valid, **options)
    bounds = window_runs(geometry.chunks.windows)
    laid = functools.partial(_by_member, groups=groups, members=members)
    sinks = options.get("sinks")
    by_member = attend if sinks is None else functools.partial(attend, sinks=laid(sinks, -1))
    selected_out = laid(by_member(laid(query, 2), key, value, selected, bounds, own=geometry.chunks.own), 2,
                        back=True)
    # The window's keys alone: no block a selection names, its run its own.
    sliding_out = attend(query, key if window_key is None else window_key,
                         value if window_value is None else window_value,
                         jnp.full((rows, groups, queries, 1), -1, jnp.int32), bounds, own=geometry.window)
    compressed_out = compressed_out.reshape(rows, queries, heads, -1).astype(selected_out.dtype)
    if own is not None:
        compressed_out, selected_out = (exclusive_self_attention(each, own[0])
                                        for each in (compressed_out, selected_out))
        sliding_out = exclusive_self_attention(sliding_out, own[1])
    branches = jnp.stack([compressed_out, selected_out, sliding_out], axis=-1)
    return jnp.sum(branches * gates[..., None, :].astype(branches.dtype), axis=-1)


def _by_member(x: jax.Array, axis: int, *, groups: int, members: int, back: bool = False) -> jax.Array:
    """`x`'s heads on `axis`, `groups` of them each its heads `members` interleaved (`paired_heads`), laid
    member by member within each group, so each member's heads of a group are one run (or laid back, with
    `back`)."""
    axis %= x.ndim
    split = (groups, members, -1) if back else (groups, -1, members)
    held = x.reshape(*x.shape[:axis], *split, *x.shape[axis + 1:])
    return jnp.swapaxes(held, axis + 1, axis + 2).reshape(x.shape)


class NsaCompression(nn.Module):
    """NSA's compression φ (arXiv 2502.11089 §3.3.1): a learnable MLP over each window's `length` keys (or
    values) `[..., length, G, D]`, each position's learned embedding added within the window, flattened to one
    key a group, `[..., G, D]`: `silu(flatten(x + position) W_1) W_2`, every group's alike."""

    length: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, windows: jax.Array) -> jax.Array:
        width = windows.shape[-1]
        position = self.param("position", nn.initializers.zeros, (self.length, width), jnp.float32)
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision)
        placed = windows + position.astype(windows.dtype)[:, None]
        flat = jnp.moveaxis(placed, -3, -2).reshape(*placed.shape[:-3], placed.shape[-2], self.length * width)
        hidden = silu(dense(width, name="w1", kernel_axes=(None, None))(flat))
        return dense(width, name="w2", kernel_axes=(None, None))(hidden)


def nsa_compressed(windows: DocumentWindows, values: jax.Array, steps: int) -> jax.Array:
    """Each compressed window's keys (or values) `[B, C, steps * stride, G, D]`: `steps` of `windows`' pieces
    of `values` `[B, K, G, D]` in turn from each piece, past the row's last piece its last (a window no query
    reads, `NsaGeometry.reach`)."""
    rows, keys, groups, width = values.shape
    pieces = windows.gathered(values.reshape(rows, keys, groups * width))
    count = pieces.shape[1]
    turns = [pieces[:, jnp.minimum(jnp.arange(count) + turn, count - 1)] for turn in range(steps)]
    return jnp.concatenate(turns, axis=2).reshape(rows, count, -1, groups, width)


class MsaIndexer(nn.Module):
    """MiniMax Sparse Attention's index branch (arXiv 2606.13392 §3, eqs. 5, 6, 11): an index query head a GQA
    group (`wq`, `groups` heads of `width`) and one index key head every group shares (`wk`), both of the
    detached hidden states, so the main loss trains neither (its own, `msa_query_kls`, trains these alone).
    Its scores `[B, G, N, N]` (fp32) are each query's scaled products with every key, -inf past it (eq. 6's
    `j <= i`); `msa_candidates` max-pools them onto blocks, of which `msa_selected` takes each group's top."""

    groups: int
    width: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, hidden: jax.Array) -> jax.Array:
        rows, length, _ = hidden.shape
        hidden = jax.lax.stop_gradient(hidden)
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision)
        query = dense(self.groups * self.width, name="wq", kernel_axes=("embed", "index"))(hidden)
        key = dense(self.width, name="wk", kernel_axes=("embed", "index"))(hidden)
        query = query.reshape(rows, length, self.groups, self.width)
        scores = float32_einsum("bngd,bmd->bgnm", query, key, precision=self.precision) * self.width ** -0.5
        place = jnp.arange(length)
        return jnp.where(place[None, :] <= place[:, None], scores, -jnp.inf)


def msa_candidates(index_scores: jax.Array, *, block: int = 128, initial: int = 0, local: int = 1
                   ) -> tuple[jax.Array, jax.Array, jax.Array]:
    """MSA's blocks as its selection ranks them (`msa_selected`): index scores `[B, G, Q, K]` max-pooled
    onto blocks of `block` (eq. 6), `[B, G, Q, Kb]`; the earlier blocks each query reaches by a finite
    score, which it takes by their scores, `[B, G, Q, Kb]`; and the blocks it forces, `[Q, Kb]` (the first
    `initial` and the `local` ending at its own, each once, those it reaches alone: up to its own), ranked
    ahead of every score."""
    pooled = block_maxima(index_scores, None, block)
    blocks = pooled.shape[-1]
    queries = pooled.shape[-2]
    keep = _earlier_blocks(queries, blocks, block) & (pooled > -jnp.inf)
    # The forced geometry's blocks (`forced_blocks`), those up to its own.
    own = jnp.arange(queries)[:, None] // block
    forced = (selection_mask(forced_blocks(queries, block, initial, local)[None], blocks)[0]
              & (jnp.arange(blocks)[None, :] <= own))
    return pooled, keep & ~forced, forced


def msa_selected(pooled: jax.Array, keep: jax.Array, forced: jax.Array, *, top_k: int) -> jax.Array:
    """MSA's selection (arXiv 2606.13392 eq. 7, §A row 59) and MiniMax M3's (§A row 37a) of its candidates
    (`msa_candidates`): each query's forced blocks first, then the `top_k` of the rest by their pooled
    scores, `[B, G, Q, top_k]` whatever its blocks, -1 past those it holds. MSA forces its own block alone
    (blocks of 128, the top 16); M3 the first block and the two ending at its own, its top 16 counting them,
    a single index head every group shares (`G` 1; the M3 index kernels of github.com/dphnAI/sonar,
    models/minimax_m3/common/ops/index_topk.py: a page's score its tokens' maximum, the forced pages
    prioritized within `topk`)."""
    blocks = pooled.shape[-1]
    # Ranked ahead of every other visible block within the one `top_k`, as M3's index kernels prioritize
    # them: the forced first (lower blocks first), then the rest's top by score (`top_k_selection`), the
    # forced bit ahead of any score, an infinite one too.
    # The forced list is the call's geometry alone: ranked once `[Q, slots]`, every row and group its own.
    slots = min(top_k, blocks)
    first = jax.lax.top_k(forced.astype(jnp.int32), slots, is_stable=True)[1]
    first = jnp.where(jnp.take_along_axis(forced, first, axis=-1), first, -1)
    ordinary = top_k_selection(pooled, keep, slots)
    both = jnp.concatenate([jnp.broadcast_to(first, ordinary.shape), ordinary], axis=-1)
    chosen = jnp.take_along_axis(both, jnp.argsort(both < 0, axis=-1, stable=True)[..., :slots], axis=-1)
    # Its `top_k` slots whatever its blocks: -1 past those it holds.
    return jnp.pad(chosen, ((0, 0),) * 3 + ((0, top_k - chosen.shape[-1]),), constant_values=-1)


def _selected_tokens(selected: jax.Array, keys: int, block: int) -> jax.Array:
    """`[B, G, Q, K]`: whether a query's selection (`selected` `[B, G, Q, S]`, blocks of `block`, -1 none)
    names a key's block and the key is no later than the query: the blocks' mask
    (`sparse_selection.selection_mask`, the groups folded into the batch) widened to their keys."""
    batch, groups, queries, _ = selected.shape
    blocks = selection_mask(selected.reshape(batch * groups, queries, selected.shape[-1]), -(-keys // block))
    chosen = jnp.repeat(blocks, block, axis=-1)[..., :keys].reshape(batch, groups, queries, keys)
    return chosen & (jnp.arange(keys)[None, :] <= jnp.arange(queries)[:, None])


def msa_scores(dtype, precision, *, wide_logits: bool = False) -> Callable:
    """The logits MSA's attention forms of one head's query `[B, S, D]` and keys `[B, T, D]` (`_msa`, its
    selected attention in jax.nn's form, `scale_logits`: each logit the fp32 sum of its product, then the
    scale), as every route forms them (Rime's launch alike) and the reference path states them
    (`attention.reference_scores`): its teacher's (`msa_query_kls`), so the indexer trains toward the weights
    the attention gives (a teacher scaling its query first saw bf16's 0.70703125 where the attention scaled
    after, 0.70710677), at the call's `dtype`, logit width and `score_precision` of its precision, its fp32
    sums (a bf16 teacher's 4096 and 4097 kept apart, audit 2026-11-27 P01). The keys a row weighs
    (`allowed`) take their logits alike."""
    def scores(query: jax.Array, key: jax.Array, allowed: jax.Array) -> jax.Array:
        del allowed
        query, key = promote_dtype(query, key, dtype=dtype)
        return reference_scores(query, key, 'bsd,btd->bst', precision=score_precision(precision),
                                wide_logits=wide_logits, scale_logits=True)

    return scores


def msa_query_kls(index_scores: jax.Array, query: jax.Array, key: jax.Array, selected: jax.Array, *,
                  block: int, scale: float, teacher: Callable | None = None) -> jax.Array:
    """MSA's indexer loss per query (arXiv 2606.13392 eqs. 9, 10), `[B, Q]`, as latent attention's indexer
    objective takes it (the objective's `IndexerTraining`): each group's KL of the index branch's softmax over
    the query's selected tokens from its heads' detached attention there (`mla.indexer_log_target`: their
    softmaxes summed, normalized), averaged over the groups. Its logarithms are taken whole, no epsilon
    (MaxText's, `mla.indexer_kl`'s, caps a token the branch scores far below the attention's at -log(1e-8)
    and stills its gradient), over the selected tokens alone, a token the teacher gives no mass adding
    nothing. `query` `[B, Q, G * h, D]`, `key` `[B, K, G, D]`, `index_scores` `[B, G, Q, K]`. Its teacher's
    logits are `teacher`'s (`mla.indexer_log_target`'s `scores`; the mixer's: `msa_scores`, its attention's
    own)."""
    groups, keys = index_scores.shape[1], index_scores.shape[3]
    per = query.shape[2] // groups
    tokens = _selected_tokens(selected, keys, block)

    def kl(group: int) -> jax.Array:
        keep = tokens[:, group]
        wide = at_least_fp32(jnp.result_type(index_scores, query, key))
        # The teacher's mass in its logarithm (`mla.indexer_log_target`), normalized there.
        logged = jnp.where(keep, indexer_log_target(query[:, :, group * per:(group + 1) * per],
                                                    jnp.repeat(key[:, :, group:group + 1], per, axis=2), keep,
                                                    scale, dtype=wide, scores=teacher), -jnp.inf)
        top = jnp.max(logged, axis=-1, keepdims=True)
        top = jnp.where(jnp.isfinite(top), top, 0)
        shares = jnp.exp(logged - top)
        total = fp32_sum(shares, (shares.ndim - 1,))[..., None]
        # A row of no mass none; a NaN total (an invalid teacher) propagates.
        log_target = jnp.where(total == 0, -jnp.inf, logged - top - jnp.log(jnp.where(total == 0, 1, total)))
        # A key of the teacher's mass, a NaN's too (a teacher's invalid logit surfaces, never read as none).
        taken = keep & (log_target != -jnp.inf)
        target = jnp.exp(log_target)
        # KL = sum t log t + sum t (m - s) + log sum exp(s - m) over the selected keys alone, m their peak; a
        # key it does not select adds nothing, its score however low.
        scores = jnp.where(keep, index_scores[:, group].astype(wide), -jnp.inf)
        peak = jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True))
        peak = jnp.where(jnp.isfinite(peak), peak, 0)
        spread = jnp.log(jnp.sum(jnp.where(keep, jnp.exp(scores - peak), 0), axis=-1))
        # Each key's term at its share of the groups' mean: its weight times its gap below the peak, and its
        # entropy term, as torch's KL of the index branch's softmax forms them.
        held, held_log = jnp.where(taken, scores, 0), jnp.where(taken, log_target, 0)
        gaps = jnp.where(taken, target * (peak - held) / groups, 0)
        entropy = jnp.where(taken, target * held_log / groups, 0)
        divergence = (fp32_sum(gaps, (gaps.ndim - 1,)) + spread / groups
                      + fp32_sum(entropy, (entropy.ndim - 1,)))
        return jnp.where(jnp.any(keep, axis=-1), divergence, 0)

    # The groups' mean: each group's KL already at its share (`kl`'s `weight`), summed.
    return fp32_sum(jnp.stack([kl(group) for group in range(groups)]), (0,))


INFLLM_STRIDE = 16
"""InfLLM-V2's pooling stride (arXiv 2509.24663 §3.3: windows of 32 keys every 16)."""


INFLLM_INITIAL = 1
"""The leading blocks InfLLM-V2's selection forces every query (arXiv 2509.24663 §3.3)."""

INFLLM_LOCAL = 1
"""The blocks ending at a query's own that InfLLM-V2's selection forces it."""


def infllm_selection(query: jax.Array, key: jax.Array, *, block: int, top_k: int = 64, kernel: int = 32,
                     stride: int = INFLLM_STRIDE, initial: int = INFLLM_INITIAL, local: int = INFLLM_LOCAL,
                     key_valid: jax.Array | None = None) -> jax.Array:
    """InfLLM-V2's selection (arXiv 2509.24663 §3.3): keys mean-pooled by a window of `kernel` every `stride`
    into compressed keys (eq. 4), each head's softmax of its query against the compressed keys whose window
    it reaches whole, at the attention's scale `D ** -0.5` (eq. 5, causal), summed over a GQA group's heads
    (eq. 6), max-pooled onto key blocks of `block` over `block / stride` compressed keys every `block /
    stride` and `kernel / stride - 1` more (eq. 7: 5 every 4 at the paper's 64, 32, 16), the highest of
    the earlier blocks beside the first `initial` and the `local` ending at the query's own, forced, `top_k`
    blocks in all (eqs. 2, 3; the paper's 64 counting its forced blocks); a block no window the query
    reaches covers is no candidate. `query` `[B, Q, G * h, D]`, `key` `[B, K, G, D]`; `[B, G, Q, initial +
    local + min(top_k - initial - local, blocks)]`, -1 past the blocks a query holds (its optional slots no
    more than the call's blocks, `top_k_selection`). Its pooling is `reduce_window`'s, each window a key's
    or a score's once, a key `key_valid` `[B, K]` hides pooled as a zero."""
    assert block % stride == 0 and kernel % stride == 0, "InfLLM-V2's pooling takes a stride dividing both"
    if top_k < initial + local:
        raise ValueError(f"InfLLM-V2's selection forces each query's first {initial} and {local} ending at "
                         f"its own, and top_k counts them: a top_k of {initial + local} or more, not {top_k}")
    optional = top_k - initial - local
    rows, keys, groups, width = key.shape
    queries = query.shape[1]
    query = query.reshape(rows, queries, groups, query.shape[2] // groups, width)
    blocks = -(-keys // block)
    earlier = _earlier_blocks(queries, blocks, block)
    forced = jnp.broadcast_to(forced_blocks(queries, block, initial, local),
                              (rows, groups, queries, initial + local))
    windows = (keys - kernel) // stride + 1 if keys >= kernel else 0
    if optional == 0:
        # No pick is optional: the forced blocks alone, no score formed.
        return forced
    if windows == 0:
        # No window holds `kernel` keys: the forced blocks alone.
        nothing = jnp.zeros((rows, groups, queries, blocks), bool)
        return top_k_selection(jnp.zeros(nothing.shape), nothing, optional, forced=forced)
    # A hidden key (`key_valid`) pooled as a zero, so no hidden token moves a pick; a window of none but
    # hidden keys scores nothing, and a block of none is no optional pick (the forced ones stand).
    pooled_keys = key.astype(jnp.float32)
    reach = jnp.arange(windows)[None, :] * stride + kernel <= jnp.arange(queries)[:, None] + 1
    if key_valid is not None:
        valid = jnp.broadcast_to(key_valid, (rows, keys))
        pooled_keys = jnp.where(valid[:, :, None, None], pooled_keys, 0.0)
        held = jax.lax.reduce_window(valid.astype(jnp.int32), np.int32(0), jax.lax.add, (1, kernel),
                                     (1, stride), "VALID") > 0
        reach = reach[None] & held[:, None, :]
        lived = jnp.pad(valid, ((0, 0), (0, blocks * block - keys))).reshape(rows, blocks, block).any(-1)
        earlier = earlier & lived[:, None, None, :]
    summed = jax.lax.reduce_window(pooled_keys, 0.0, jax.lax.add, (1, kernel, 1, 1),
                                   (1, stride, 1, 1), "VALID")
    pooled = summed / kernel
    # A query reaches a window whose last key is at or before its own (and, of a row with hidden keys, one
    # holding a real key: `reach` `[B, Q, W]`).
    agreed, reach = compressed_agreement(query.reshape(rows, queries, -1, width), pooled, stride=stride,
                                         length=kernel, reach=reach)
    # Each window's weight summed over the group's heads, -inf at a window the query does not reach (and in
    # the padding past the last), so a block no reached window covers pools -inf and is no candidate (a
    # weight of 0 there took a slot where padding added a window no query reached), and
    # padding past a row's keys never moves its picks; a reached window of weight 0 stays a candidate.
    reached = reach if reach.ndim == 2 else reach[:, None]
    weights = jnp.where(reached, agreed.sum(axis=2), -jnp.inf)
    step = block // stride
    span = step + kernel // stride - 1
    padded = jnp.pad(weights, ((0, 0), (0, 0), (0, 0), (0, max(0, (blocks - 1) * step + span - windows))),
                     constant_values=-jnp.inf)
    scores = jax.lax.reduce_window(padded, -jnp.inf, jax.lax.max, (1, 1, 1, span), (1, 1, 1, step),
                                   "VALID")[..., :blocks]
    return top_k_selection(scores, earlier & (scores > -jnp.inf), optional, forced=forced)


INFLLM_DENSE_BELOW = 8192
"""The keys below which InfLLM-V2 attends densely (kernel-templates.md §A row 60), the plain causal call: its
short calls' path, a selection of 64 blocks of 64 near every key of them anyway."""


def infllm_attention(query: jax.Array, key: jax.Array, value: jax.Array, *, block: int = 64, top_k: int = 64,
                     kernel: int = 32, stride: int = INFLLM_STRIDE, initial: int = INFLLM_INITIAL,
                     local: int = INFLLM_LOCAL,
                     dense_below: int = INFLLM_DENSE_BELOW, implementation: AttentionImpl = "auto",
                     dtype=None, precision=None, force_fp32_for_softmax: bool = True,
                     wide_logits: bool = False, softcap: float | None = None,
                     scale_logits: bool = False, key_valid: jax.Array | None = None,
                     sinks: jax.Array | None = None) -> jax.Array:
    """InfLLM-V2's attention (kernel-templates.md §A row 60): a call over fewer than `dense_below` keys the
    plain causal call; a longer one each query's selected blocks (`infllm_selection`: `top_k` in all, the top
    of its earlier blocks of `block` by its group's two-window pooled scores, the first `initial` and the
    `local` ending at its own forced) through the template's indexed form (`selected_attention`), reading
    those
    blocks' keys alone. `query` `[B, Q, G * h, D]`, `key` and `value` `[B, K, G, D]`, a causal call whose
    queries are its keys, its rows and heads whole: the call's arguments past them its numerics alone
    (`dtype`, `precision`, `force_fp32_for_softmax`, `wide_logits`, `softcap`, `scale_logits`), which both
    branches take alike; an operand laid by its rows, heads or places it takes none of, the selected
    branch folding each group into the batch. `key_valid` `[B, K]` marks a row's real keys (a right-padded
    row's), which both branches read alone and whose count is the row's for the cut: a row of fewer real keys
    than `dense_below` attends densely within a longer call, as its tokens unpadded do. `sinks` (`[H]`, or
    `[B, Q, H]` a query's own) join both branches' softmaxes. The selection takes no gradient."""
    if top_k < initial + local:
        raise ValueError(f"InfLLM-V2's selection forces each query's first {initial} and {local} ending at "
                         f"its own, and top_k counts them: a top_k of {initial + local} or more, not {top_k}")
    keys = key.shape[1]
    numerics = {"dtype": dtype, "precision": precision, "force_fp32_for_softmax": force_fp32_for_softmax,
                "wide_logits": wide_logits, "softcap": softcap, "scale_logits": scale_logits, "sinks": sinks,
                "key_valid": key_valid}

    def dense():
        return scaled_dot_product_attention(query, key, value, causal=True, implementation=implementation,
                                            **numerics)

    def sparse(short_rows=None, own=None):
        selected = infllm_selection(query, key, block=block, top_k=top_k, kernel=kernel, stride=stride,
                                    initial=initial, local=local, key_valid=key_valid)
        if short_rows is not None:
            # A mixed batch uses the indexed walk for both kinds of row. The dense run is clipped
            # to each query's causal slot by selected_runs; key_valid still hides holes inside it.
            selected = jnp.where(short_rows[:, None, None, None], -1, selected)
        return selected_attention(query, key, value, selected, block_runs(keys, block), own=own,
                                  implementation=implementation, **numerics)

    if keys < dense_below:
        return dense()
    if key_valid is None:
        return sparse()
    # Only a mixed batch constructs dense runs. An all-short or all-long batch keeps its own kernel.
    valid = jnp.broadcast_to(key_valid, (key.shape[0], keys))
    short = jnp.sum(valid, axis=-1) < dense_below

    def mixed():
        last = jnp.max(jnp.where(valid, jnp.arange(keys, dtype=jnp.int32) + 1, 0), axis=-1, initial=0)
        end = jnp.where(short, last, 0)
        own = jnp.broadcast_to(jnp.stack([jnp.zeros_like(end), end], axis=-1)[:, None],
                               (query.shape[0], query.shape[1], 2))
        return sparse(short, own)

    return jax.lax.cond(jnp.all(short), dense, lambda: jax.lax.cond(jnp.any(short), mixed, sparse))


def block_mask_runs(mask: jax.Array, block_q: int, block_k: int, *, queries: int, keys: int) -> jax.Array:
    """A caller's block mask `[B, Qb, Kb]` (FlagAttention's Hy3 block-mask prefill, kernel-templates.md §A
    row 64) as the visibility a call reads (`AttentionMetadata.key_runs`, `[B, Q, R, 2]`): each query its
    query block's selected key blocks, each run of them one key run, its first key to the key past its last
    (clipped at `keys`), in order, `(0, 0)` past them. A row of `Kb` blocks holds at most `ceil(Kb / 2)`
    runs, so `R` is that and every stated block is read."""
    blocks = mask.shape[-1]
    held = jnp.asarray(mask, bool)
    before = jnp.pad(held[..., :-1], ((0, 0), (0, 0), (1, 0)))
    after = jnp.pad(held[..., 1:], ((0, 0), (0, 0), (0, 1)))
    index = jnp.arange(blocks)
    count = -(-blocks // 2)

    def edges(marks):
        # Each row's marked blocks in order, `count` of them, `blocks` past the last.
        return jnp.sort(jnp.where(marks, index, blocks), axis=-1)[..., :count]

    first, last = edges(held & ~before), edges(held & ~after)
    runs = jnp.stack([first * block_k, jnp.minimum((last + 1) * block_k, keys)], axis=-1)
    runs = jnp.where((first < blocks)[..., None], runs, 0).astype(jnp.int32)
    return jnp.repeat(runs, block_q, axis=1)[:, :queries]


BLOCK_SELECTIONS = ("moba", "infllm", "msa", "nsa")
"""The block selections a block-sparse layer runs (`BlockSparseSelfAttention.selection`): MoBA's, InfLLM-V2's,
MSA's and NSA's."""

_VARIANT_FIELDS = {"index_width": ("msa", 64), "dense_below": ("infllm", INFLLM_DENSE_BELOW),
                   "nsa_stride": ("nsa", 16), "nsa_length": ("nsa", 32), "nsa_window": ("nsa", 512)}
"""The fields one selection alone reads, by name: the selection and the field's default, which any other
leaves it at."""


def refuse_selection(held, ctx: MixerContext | None = None) -> None:
    """Raise `ValueError` for a block-sparse layer or kind `held` whose selection would run another, or
    ignore what it is asked, silently: a `selection` none of `BLOCK_SELECTIONS`; a field its selection does
    not read (`_VARIANT_FIELDS`); a block or `top_k` it cannot take (none, InfLLM-V2's pooled stride, its
    forced first and own blocks); and, over the layer's context `ctx` where given, what MSA's indexer loss
    would part from the attention it trains toward (a logit softcap, sinks). The one check of a kind's value,
    its build and a layer built directly (`BlockSparseSelfAttention.setup`)."""
    if held.selection not in BLOCK_SELECTIONS:
        raise ValueError(f"block_sparse_attention selects by one of {BLOCK_SELECTIONS}, got "
                         f"{held.selection!r}")
    stray = sorted(name for name, (reader, default) in _VARIANT_FIELDS.items()
                   if held.selection != reader and getattr(held, name) != default)
    if stray:
        read = "; ".join(f"{name}, {_VARIANT_FIELDS[name][0]}'s alone" for name in stray)
        raise ValueError(f"block_sparse_attention's {held.selection} selection reads no {read}")
    if held.block < 1 or held.top_k < 1:
        raise ValueError(f"block_sparse_attention takes a positive block and top_k, got {held.block} and "
                         f"{held.top_k}")
    if held.selection == "infllm" and held.block % INFLLM_STRIDE:
        raise ValueError(f"InfLLM-V2's selection pools keys every {INFLLM_STRIDE} places into whole "
                         f"blocks, so takes a block of them, got {held.block}")
    if held.selection == "nsa" and (min(held.nsa_stride, held.nsa_length, held.nsa_window) < 1
                                    or held.block % held.nsa_stride or held.nsa_length % held.nsa_stride):
        raise ValueError(f"NSA's eq. 9 spreads compressed keys of {held.nsa_length} every {held.nsa_stride} "
                         f"onto blocks of {held.block} by whole strides: a positive stride dividing both, a "
                         "positive window")
    if held.selection == "infllm" and held.top_k < INFLLM_INITIAL + INFLLM_LOCAL:
        raise ValueError(f"InfLLM-V2's selection forces each query's first and own blocks, and top_k "
                         f"counts them: a top_k of {INFLLM_INITIAL + INFLLM_LOCAL} or more, not {held.top_k}")
    if ctx is not None and held.selection == "msa" and ctx.attn_logit_softcap is not None:
        raise ValueError("MSA's indexer loss takes its heads' plain softmax as its target, which a logit "
                         "softcap would part from the attention it trains toward")
    if ctx is not None and held.selection == "msa" and (ctx.attention_sinks or held.projected_sinks):
        raise ValueError("MSA's indexer loss takes its heads' plain softmax as its target, which sinks "
                         "would part from the attention it trains toward")


class BlockSparseSelfAttention(CausalSelfAttention):
    """`CausalSelfAttention` whose each query reads its own chunk and the earlier chunks of its document its
    selection picks (`selection`: MoBA's, `moba_selection`), `top_k` of them with its own, a chunk `block`
    of its document's real tokens from its first (`moba_chunks`, MoBA's varlen chunks), through the
    template's indexed form (`selected_attention`): a selection a query head's, over its group's keys. A
    cached call selects over its cache's keys, a document a row."""

    selection: Literal["moba", "infllm", "msa", "nsa"] = "moba"
    block: int = 512
    top_k: int = 3
    index_width: int = 64
    """MSA's index heads' width (`MsaIndexer.width`, the paper's d_idx)."""
    dense_below: int = INFLLM_DENSE_BELOW
    """InfLLM-V2's dense cut (`infllm_attention`): fewer keys attend densely."""
    nsa_stride: int = 16
    """NSA's compressed keys' stride (the paper's d)."""
    nsa_length: int = 32
    """NSA's compressed keys' length (the paper's l)."""
    nsa_window: int = 512
    """NSA's window branch's keys (the paper's w)."""

    reads: ClassVar[frozenset[str]] = frozenset()
    prologued: ClassVar[bool] = False
    """Its selection gates on its heads normed and rotated (`moba_gate`, InfLLM's and MSA's), so its call
    takes them so (`CausalSelfAttention.prologued`)."""

    def setup(self):
        refuse_selection(self, self.ctx)
        super().setup()

    def _attended(self, masking, positions, append, sinks, train: bool, *, bias=None, hidden=None,
                  prologues=None, gate=None):
        """`_selection_attended`'s attention, its output gate applied
        after it (`mixers.attention.gated`), as no attention call of its own takes it."""
        attention = self._selection_attended(masking, positions, append, sinks, train, bias=bias,
                                             hidden=hidden, prologues=prologues)
        return attention if gate is None else gated(attention, gate, self.ctx.output_gate_activation)

    def _selection_attended(self, masking, positions, append, sinks, train: bool, *, bias=None, hidden=None,
                            prologues=None):
        """The attention over each query's selected blocks, by its `selection` (`BLOCK_SELECTIONS`:
        `_moba`, `_infllm`, `_msa`, `_nsa`). `sinks` (a head's, or a query's own projected) join each query's
        softmax over its selection. Its heads come normed and rotated (`prologued`), so it is given no
        `prologues`."""
        del positions, train
        assert prologues is None, "a block-selected call's heads are taken normed and rotated"
        query, key, value = masking.query, masking.key, masking.value
        keys = key.shape[1]
        groups = masking.groups
        if (bias is not None or masking.runs is not None or masking.window is not None
                or groups.block_groups is not None or groups.image_groups is not None
                or masking.query_slots is not None
                or (append is None and (masking.mask is not None or keys != query.shape[1]))):
            raise ValueError(f"{self.name}: block-selected attention reads its causal blocks alone, no bias, "
                             "key runs, window, groups, mask or prefix of a call's")
        if not self.is_initializing() and self.is_mutable_collection(QK):
            raise ValueError(f"{self.name}: QK-Clip's logit maxima are a dense call's, which block-selected "
                             "attention forms none of")
        attended = {"moba": lambda: self._moba(query, key, value, masking, append, sinks),
                    "infllm": lambda: self._infllm(query, key, value, masking, append, sinks),
                    "msa": lambda: self._msa(query, key, value, masking, append, hidden),
                    "nsa": lambda: self._nsa(query, key, value, masking, append, sinks, hidden)}
        return checkpoint_name(attended[self.selection](), Residual.CONTEXT)

    def _documents(self, query, key, masking, append):
        """The documents, real keys `[B, K]` and query slots a selection over the call's keys reads, as MoBA's
        and NSA's do: an uncached call's its own tokens, by their documents and validity (its queries its
        keys, no slots); a cached call's its cache's filled slots (`cached_validity`), one document a row, its
        queries at the slots they were written to."""
        rows, keys = key.shape[:2]
        if append is None:
            documents = masking.documents
            if isinstance(documents, CrossDocuments):
                raise ValueError(f"{self.name}: block-selected attention's keys are its own tokens, their "
                                 "documents the queries'")
            slots, valid = None, masking.valid
        else:
            # A cache row holds one document (`BlockSparseAttentionMixer.packed_cache`), its filled slots.
            slots = jnp.asarray(append.positions).reshape(query.shape[:2])
            valid, documents = cached_validity(self, keys), None
        valid = None if valid is None else jnp.broadcast_to(jnp.asarray(valid, bool), (rows, keys))
        return documents, valid, slots

    def _moba(self, query, key, value, masking, append, sinks):
        """MoBA's attention over each query's selected chunks (`selected_attention`), its selection over the
        call's keys in each document's chunks (`moba_chunks`): an uncached call's its own tokens, by their
        documents and validity; a cached call's its cache's filled slots (`cached_validity`), its queries at
        the slots they were written to. The kernel reads the call's real keys alone, so a chunk whose run
        spans a key the call hides reads none of it. The gate's selection is sown (`SELECTIONS`) for a
        caller that opens the collection: its scores, the windows each query may take, its budget."""
        rows, keys = key.shape[:2]
        documents, valid, slots = self._documents(query, key, masking, append)
        chunks = moba_chunks(keys, self.block, segments=documents, valid=valid, slots=slots, rows=rows)
        gate, keep = moba_gate(query, key, chunks, self.block)
        sow_selection(self, gate, None, keep[:, None], self.top_k - 1)
        selected = moba_selection(gate, keep, self.top_k)
        return selected_attention(
            query, key, value, selected, window_runs(chunks.windows), own=chunks.own, slots=slots,
            key_valid=valid, sinks=sinks, dtype=self.ctx.dtype,
            precision=self.ctx.precision, force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
            wide_logits=self.ctx.wide_logits, softcap=self.ctx.attn_logit_softcap)


    def _excluded_values(self, value):
        """None under NSA, whose branches leave their own values out themselves (`_nsa`), each of its
        selected and window heads apart; the layer's values elsewhere."""
        return None if self.selection == "nsa" else value

    def _causal_implies_right_padding(self, metadata, causal: bool) -> bool:
        # InfLLM-V2's dense cut reads the call's keys whole, its padding among them, so a right-padded row's
        # validity reaches it (and its refusal), unelided: a padded row would choose its branch apart from
        # the same real tokens unpadded.
        return self.selection != "infllm" and super()._causal_implies_right_padding(metadata, causal)

    def _infllm(self, query, key, value, masking, append, sinks):
        """InfLLM-V2's attention over the call's own tokens (`infllm_attention`: dense below its cut, its
        selected blocks of `block`, `top_k` of them in all, past it), a row one document: its hidden tokens
        (a right-padded row's, by its validity or its one document's ids) it reads as such, pooled as zeros
        and its cut taken at its real keys' count; a packed row's documents or a cache's slots it refuses.
        `sinks` join both branches."""
        if append is not None or (masking.documents is not None and masking.max_segments != 1):
            raise ValueError(f"{self.name}: InfLLM-V2's selection reads a row of one document's tokens, its "
                             "own: no cache or packed documents")
        # A row's real keys: its validity where stated, else its one document's ids, its padding 0 (a
        # right-padded row of `lm(..., segments=1)`'s).
        # Both where both are stated: a key the validity hides or the ids pad is no real key (a mask hiding
        # one real token beside padding the ids mark counted the padding).
        marks = [jnp.broadcast_to(jnp.asarray(mark, bool), key.shape[:2]) for mark in (
            masking.valid, None if masking.documents is None else jnp.asarray(masking.documents) != 0)
            if mark is not None]
        valid = functools.reduce(jnp.logical_and, marks) if marks else None
        return infllm_attention(query, key, value, block=self.block, top_k=self.top_k,
                                dense_below=self.dense_below, key_valid=valid, sinks=sinks,
                                dtype=self.ctx.dtype,
                                precision=self.ctx.precision,
                                force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                                wide_logits=self.ctx.wide_logits, softcap=self.ctx.attn_logit_softcap)


    def _msa(self, query, key, value, masking, append, hidden):
        """MSA's attention (arXiv 2606.13392 §3): its index branch over the layer's input (`MsaIndexer`, an
        index query head a key head's group beside one shared index key head, the input detached), each
        group's `top_k` blocks of `block` its own forced (`msa_selected`), through the template's indexed
        form (`selected_attention`). Its selection is sown (`SELECTIONS`, `mla.sow_selection`'s record), and
        where an objective trains an indexer its loss per query (`msa_query_kls`, `INDEXER_COLLECTION`),
        which trains the index branch alone. Over the call's own tokens, a row one document: a right-padded
        row's trailing padding it reads as keys past the real ones, which causality keeps every real query
        from (no dense cut to move)."""
        if append is not None or masking.documents is not None or masking.valid is not None:
            raise ValueError(f"{self.name}: MSA's selection reads a row of one document's real tokens, its "
                             "own: no cache, packed documents or hidden token")
        scores = MsaIndexer(groups=key.shape[2], width=self.index_width, dtype=self.ctx.dtype,
                            precision=self.ctx.precision, name="msa_indexer")(hidden)
        pooled, taken, forced = msa_candidates(scores, block=self.block)
        selected = msa_selected(pooled, taken, forced, top_k=self.top_k)
        # Its selection as the gate reads every one (`selection_margins`): each query's blocks by their pooled
        # scores among those it takes by score, at the slots its forced own block leaves.
        sow_selection(self, pooled, None, taken, min(self.top_k, pooled.shape[-1]) - 1)
        if not self.is_initializing() and self.is_mutable_collection(INDEXER_COLLECTION):
            # Its indexer's loss per query, as an objective training an indexer reads it (`IndexerTraining`,
            # `mla.indexer_kl`'s collection), its teacher forming its logits as every route does
            # (`msa_scores`), whichever its dispatch decides.
            teacher = msa_scores(self.ctx.dtype, self.ctx.precision, wide_logits=self.ctx.wide_logits)
            self.sow(INDEXER_COLLECTION, "kl", msa_query_kls(
                scores, query, key, selected, block=self.block, scale=query.shape[-1] ** -0.5,
                teacher=teacher))
        # jax.nn's form (`scale_logits`), the one every route forms its logits in.
        return selected_attention(
            query, key, value, selected, block_runs(key.shape[1], self.block), dtype=self.ctx.dtype,
            precision=self.ctx.precision, force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
            wide_logits=self.ctx.wide_logits, softcap=self.ctx.attn_logit_softcap, scale_logits=True)


    def _nsa(self, query, key, value, masking, append, sinks, hidden):
        """NSA's attention (`nsa_attention`, arXiv 2502.11089 §3) over each document's keys as MoBA's
        (`_documents`, `nsa_geometry`), each branch its own keys and values (§3.3.3): the layer's heads, twice
        its groups (`BlockSparseAttentionMixer.build`), the first half the selected branch's and, compressed
        by φ (`NsaCompression`, eq. 7), the compressed branch's, the second the window's, a group's two heads
        side by side so a split of the heads by whole groups keeps each group's pair on one shard; its three
        gates a sigmoid of a map of the layer's input (`nsa_gate`, eq. 5), one each of its query heads. A
        cached call compresses its cache's keys afresh at each step. Its exclusive self-attention leaves each
        branch's own value out of it before the gates combine them (`_excluded_values`)."""
        rows, queries, heads, _ = query.shape
        keys, groups = key.shape[1], key.shape[2] // 2
        (key, window_key), (value, window_value) = (
            (paired[..., 0, :], paired[..., 1, :])
            for paired in (each.reshape(rows, keys, groups, 2, each.shape[-1]) for each in (key, value)))
        documents, valid, slots = self._documents(query, key, masking, append)
        geometry = nsa_geometry(keys, stride=self.nsa_stride, length=self.nsa_length, block=self.block,
                                window=self.nsa_window, segments=documents, valid=valid, slots=slots,
                                rows=rows)
        steps = self.nsa_length // self.nsa_stride
        compress = functools.partial(NsaCompression, self.nsa_length, dtype=self.ctx.dtype,
                                     precision=self.ctx.precision)
        compressed_key, compressed_value = (
            compress(name=f"nsa_compress_{name}")(nsa_compressed(geometry.pieces, each, steps))
            for name, each in (("key", key), ("value", value)))
        gate = Dense(3 * self.ctx.num_heads, dtype=self.ctx.dtype, precision=self.ctx.precision,
                     name="nsa_gate", kernel_axes=("embed", None))(hidden)
        gates = logistic(gate.astype(at_least_fp32(gate.dtype))).reshape(rows, queries, self.ctx.num_heads, 3)
        # A differential pass's heads each beside its reference's (`paired_heads`), a reference head's gates
        # its own head's, as the call's sinks are (`CausalSelfAttention._call_sinks`).
        members = heads // self.ctx.num_heads
        gates = jnp.repeat(gates, members, axis=2)
        own = None
        if self.exclusive_self_attention:
            # Each query's own values, a cached call's at the slots its queries were written to.
            at = jnp.broadcast_to(jnp.arange(queries), (rows, queries)) if slots is None else slots
            at = jnp.maximum(at, 0)[:, :, None, None]
            own = (jnp.take_along_axis(value, at, axis=1), jnp.take_along_axis(window_value, at, axis=1))
        return nsa_attention(
            query, key, value, compressed_key, compressed_value, gates, geometry, stride=self.nsa_stride,
            length=self.nsa_length, top_k=self.top_k, window_key=window_key, window_value=window_value,
            slots=slots, key_valid=valid, members=members, own=own,
            sinks=sinks, dtype=self.ctx.dtype, precision=self.ctx.precision,
            force_fp32_for_softmax=self.ctx.force_fp32_for_softmax, wide_logits=self.ctx.wide_logits,
            softcap=self.ctx.attn_logit_softcap)


@dataclasses.dataclass(frozen=True)
class BlockSparseAttentionMixer(AttentionMixer):
    """Block-selected attention (`BlockSparseSelfAttention`): each query reads its own block and the earlier
    blocks its `selection` picks, `top_k` in all with its own (InfLLM-V2's first block forced among them),
    blocks of `block` places. MoBA's (the default; arXiv
    2502.13189, blocks of 512 and the top 3) reads the layer's own queries and keys, no parameter of its own,
    over each document's blocks and a cached call's cache. InfLLM-V2's (`"infllm"`, blocks of 16s, dense
    below `dense_below` keys) and MSA's (`"msa"`, an index branch of parameters over the layer's input,
    `index_width` wide, trained by its own loss) read a row of one document, uncached: a packed row, a hidden
    token within it or a cache they refuse. NSA's (`"nsa"`) reads each document's compressed keys of
    `nsa_length` every `nsa_stride`, the blocks their weights select and a window of `nsa_window` keys, each
    branch its own keys and values, gated, over each document's keys and a cached call's cache, as MoBA's
    does."""

    selection: Literal["moba", "infllm", "msa", "nsa"] = "moba"
    block: int = 512
    top_k: int = 3
    index_width: int = 64
    dense_below: int = INFLLM_DENSE_BELOW
    nsa_stride: int = 16
    nsa_length: int = 32
    nsa_window: int = 512

    # It selects over each row's cache whole, one document a row.
    packed_cache = False
    reads_forks = False
    drops_attention = False
    reads_pass_kv = False

    def __post_init__(self):
        super().__post_init__()
        refuse_selection(self)

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        return ("block-selected attention reads each query's blocks as key runs, which a mixed serving step "
                "lays none of")

    @property
    def indexed_mixers(self) -> tuple["IndexedMixer", ...]:
        # MSA's index branch, which an objective trains (`IndexerTraining`), selecting the keys its queries
        # attend (`sparse`).
        return (self,) if self.selection == "msa" else ()

    @property
    def indexed(self) -> bool:
        return self.selection == "msa"

    @property
    def sparse(self) -> bool:
        return self.selection == "msa"

    def generation_refusal(self) -> str | None:
        # InfLLM-V2's and MSA's selections read a row of one document's own tokens, uncached (`_infllm`,
        # `_msa`): a generation step's cache they refuse.
        if self.selection in ("infllm", "msa"):
            return (f"block_sparse_attention's {self.selection} selection reads a row's own tokens, "
                    "uncached, where generation reads a cache")
        return None

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        if not ctx.causal:
            raise ValueError("block_sparse_attention requires causal=True: a query selects the blocks before "
                             "its own")
        refuse_selection(self, ctx)
        _, alibi = self.positions(ctx.position_embedding)
        if alibi or self.bidirectional_images or self.bidirectional_blocks:
            raise ValueError("block_sparse_attention adds no ALiBi bias and reads no image or block whole")
        ctx.refuse("block_sparse_attention", {
            "attention_dropout_rate": ctx.attention_dropout_rate,
            "sliding_window": ctx.sliding_window, "attention_chunk": ctx.attention_chunk,
            "kv_shared": ctx.kv_shared,
        }, "each query head's selection is a row of its call, whose dropout draws a head's across rows, "
           "and it reads its document's blocks from their start, no window, chunk or other layer's keys")
        # NSA's window branch its own keys and values (`BlockSparseSelfAttention._nsa`): the layer's key and
        # value heads twice its groups, projected, normed, rotated and cached as every head is.
        held = dataclasses.replace(ctx, num_kv_heads=2 * ctx.num_kv_heads) if self.selection == "nsa" else ctx
        return functools.partial(BlockSparseSelfAttention, ctx=held, **self.fields_of(ctx))
