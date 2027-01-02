"""DeepSeek V4's attention: shared-KV MQA over a sliding window, extended by
a compressor.

The reference is transformers 5.16.1 `models/deepseek_v4/modeling_deepseek_v4.py`
(`DeepseekV4Attention`, :746-864). The query is low-rank and normed per head
without a weight, one key/value head serves every query head, rotary turns
the trailing `rope_head_dim` of each head in interleaved pairs, a learned
sink sits beside the logits, the values are the rotated keys (so the output
is de-rotated at the query's position), and the output projection is grouped
and low-rank.

A sliding layer attends the last `sliding_window` positions, its own
included. A compressed layer adds the entries its compressor emits, one per
window of `compress_rate` tokens (HCA :353-435, CSA :580-693 with its
indexer :437-578), with a per-query bias: HCA attends every entry whose
window closed before the query, CSA the indexer's top-k of those. A trailing
partial window emits nothing outside a cache (:398, :630) and is buffered
inside one; cached calls never reproject old hidden states (:209-291).

DeepSeek-V4.1-Flash replaces CSA and HCA with CSA2 (arXiv 2609.19969, section
2.3; the release's inference/model.py at the revision
tools/deepseek_v41_reference.py pins, cited as v41:line). Its compressor
pools non-overlapping windows without position bias in fp32, and at rate 1
is the normed projection alone (v41:429-485). Its indexer projects keys from
the compressor's latent before RoPE (v41:488-580). KV, index keys and
selections are shared across layers through the kv_store (`_CSA2_*`): a Full
layer computes all three, a Reindex layer rescores the latest keys, a Reuse
layer attends the latest selection (v41:613-763), and the first Full layer
builds the candidate pool later Reindex layers search (section 2.3.2,
v41:583-610). The query is not normed per head (v41:770-772), and
quantization-aware training rounds the cache as the release stores it
(section 2.4.4), each rounding after its RoPE with a straight-through
gradient: window keys through FP8 E4M3 per 32 channels with power-of-two
scales, compressed entries through FP4 E2M1 per 16 with E4M3 scales, index
queries and keys through FP4 per 32 with power-of-two scales (v41:545-552,
:705-707, :759-760; kernel.py:40-204).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.layout import prefix_sum, real_places, valid_order
from dew.mesh import LogicalAxes
from dew.nn.attention import reference_attention
from dew.nn.attention_masks import causal_attention_mask, visibility_mask
from dew.nn.cross_attention import context_mask
from dew.nn.dense import Dense, DenseGeneral
from dew.nn.documents import DocumentWindows, document_windows
from dew.nn.fake_quant import FakeQuantizing
from dew.nn.flops import cross_attention_flops, projection_flops
from dew.nn.inputs import PLAIN_CALL, MixerCall, coordinates_of, counted_places
from dew.nn.joined import side_by_side
from dew.nn.kv_cache import (
    CURSOR,
    CacheSpec,
    KVCache,
    KVSpec,
    KVStore,
    Opened,
    cache_positions,
    cache_variables,
    cached_validity,
    compute_dtype,
    cursor,
    is_staged,
    kept,
    open_kv_cache,
    reached_entries,
    write_cache,
    written_as,
)
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.mla import IndexerFront, sow_selection
from dew.nn.norms import RMSNorm, unweighted_rmsnorm
from dew.nn.pass_rules import WRITE_CONTROL_KEY, control_attention_write
from dew.nn.precision import at_least_fp32, float32_dot_general, widened
from dew.nn.residuals import ATTENTION_RESIDUALS, Residual
from dew.nn.rope import LongRopeScaling, Scaling, rotary_freqs, rotate
from dew.nn.scatter import gather_positions
from dew.nn.sharding import HEADS, RESIDUAL, constrain, down_projection
from dew.nn.sparse_selection import (
    candidate_pool,
    index_agreements,
    index_scores,
    selection_mask,
    top_k_keys,
    top_k_selection,
)
from dew.nn.visibility import visible

COMPRESSORS = ('csa', 'hca', 'csa2')
CANDIDATES = ('source', 'restrict')
_CSA2_ENTRIES = 'csa2_entries'
_CSA2_INDEX_KEYS = 'csa2_index_keys'
_CSA2_SELECTED = 'csa2_selected'
_CSA2_CANDIDATES = 'csa2_candidates'
"""The kv_store names a CSA2 layer publishes under: the latest Full layer's
rotated entries and index keys, the latest selection and the candidate
pool's entries. One name each, since every layer reads the latest (section
2.3.1)."""
CSA2_INDEX_KEYS = 'index_keys'
"""A CSA2 Full layer's cache leaf of its index keys, one a closed window
(`DeepseekV4Attention._csa2_keys`)."""


_rotate_rope = functools.partial(rotate, pairs='adjacent', span='trailing')
"""V4's rotary: the trailing rope channels of a head or an entry turn in
interleaved pairs that land back in place, the nope channels before them
untouched (modeling_deepseek_v4.py:326-350). The attention output turns
back by the negated sine, the conjugate rotation, which undoes it at a YaRN
amplitude of 1 and scales the slice by its square otherwise, as the
reference's does."""


def gated_sum(kv, gate, axis: int):
    """A window's entry: `kv` summed over its `axis` of positions, each weighted by the softmax of
    its `gate` there, taken in at least fp32 and cast to `kv`'s dtype (modeling_deepseek_v4.py's
    compressor), cached or uncached alike."""
    weights = jax.nn.softmax(widened(gate), axis=axis).astype(kv.dtype)
    return jnp.sum(kv * weights, axis=axis)


def pool_windows(kv, gate, position_bias, rate: int, overlap: bool, windows: DocumentWindows | None = None):
    """The compressor's entries: one softmax-gated sum per window of `rate` tokens.

    `kv` and `gate` are `[B, S, W]` with `W` the entry width, or `[B, S, 2W]`
    for the two-series CSA layout; `position_bias` is `[rate, W or 2W]` and
    adds to the gate of each position inside its window
    (modeling_deepseek_v4.py:405-409 HCA, :636-666 CSA). The trailing
    partial window is dropped, as the reference's stateless path does.

    With `overlap`, entry `w` combines window `w - 1`'s first series (Ca)
    with window `w`'s second series (Cb) over `2 * rate` slots, and window
    0's Ca slots hold zero keys under a `-inf` gate, so they weigh nothing
    (:641-660). `windows` pools a packed row's documents each as it alone
    pools (`document_windows`), a document's first window overlapping none.
    """
    batch, length, features = kv.shape
    if windows is None:
        count = length // rate
        kv = kv[:, :count * rate].reshape(batch, count, rate, features)
        gate = gate[:, :count * rate].reshape(batch, count, rate, features)
    else:
        kv, gate = windows.gathered(kv), windows.gathered(gate)
    if position_bias is not None:
        gate = gate + position_bias
    if overlap:
        width = features // 2
        previous_kv = jnp.concatenate(
            [jnp.zeros_like(kv[:, :1, :, :width]), kv[:, :-1, :, :width]], axis=1)
        previous_gate = jnp.concatenate(
            [jnp.full_like(gate[:, :1, :, :width], -jnp.inf), gate[:, :-1, :, :width]], axis=1)
        if windows is not None:
            alone = windows.first[:, :, None, None]
            previous_kv = jnp.where(alone, 0, previous_kv)
            previous_gate = jnp.where(alone, -jnp.inf, previous_gate)
        kv = jnp.concatenate([previous_kv, kv[..., width:]], axis=2)
        gate = jnp.concatenate([previous_gate, gate[..., width:]], axis=2)
    return gated_sum(kv, gate, axis=2)


def real_first(x, valid):
    """`x` `[B, S, ...]` with each row's real tokens (`valid` `[B, S]`) first, in their order, and
    its padding after them, as a cache appends a row (`cache_positions`): uncached, the compressor
    pools windows of the real tokens' ranks, the places their queries see them at
    (`Coordinates.places`), never a padding token. Unpadded rows come back as they are."""
    if valid is None:
        return x
    order, _ = valid_order(valid)
    return gather_positions(x, order)


def window_origins(places, valid, windows: int, rate: int):
    """Each uncached window's rotary origin, `[windows]` or `[B, windows]`: the logical place of its
    first token among its row's real tokens in order (`real_first`), where the queries that read the
    entry rotate (`Coordinates.places`); `w * rate` where no places are given."""
    if places is None:
        return jnp.arange(windows) * rate
    places = jnp.asarray(places)
    if valid is not None:
        places = real_first(jnp.broadcast_to(places, valid.shape), valid)
    return places[..., :windows * rate:rate]


def entries_visible(positions, entries: int, rate: int):
    """Which compressed entries a query may attend: `[B, S, entries]`, bool.

    Entry `w` covers source positions `w * rate` through `w * rate + rate - 1`
    and is visible once the query sits at or past its last token,
    `w < (position + 1) // rate` (modeling_deepseek_v4.py:426-433).
    """
    threshold = (jnp.asarray(positions) + 1) // rate
    if threshold.ndim == 1:
        threshold = threshold[None]
    return jnp.arange(entries)[None, None, :] < threshold[:, :, None]


def append_windows(kv, gate, slots, places, buffers, previous, origin, rate: int, width: int, *,
                   stepped: bool = False):
    """Pool newly closed windows without reprojecting old tokens.

    The incomplete window survives a call boundary, and so does its rotary
    origin, the logical place (`places`) of its first token. CSA additionally
    keeps the preceding window's Ca series (modeling_deepseek_v4.py:209-243,
    277-291); a first window has no previous Ca contribution. Slots are
    compact per-row cache positions, with -1 marking an invalid token.
    Returns the pooled windows, the window each is (-1 for none) and its
    origin, and the carried buffers, Ca series and origin, or where `stepped`
    those after each token, a leading axis of them (a staged call's,
    `kv_cache.staged`), from the one scan.
    """
    batch, length, _ = kv.shape
    maximum = (length + rate - 1) // rate
    pooled = jnp.zeros((batch, maximum, width), kv.dtype)
    emitted = jnp.full((batch, maximum), -1, jnp.int32)
    origins = jnp.zeros((batch, maximum), jnp.int32)
    counts = jnp.zeros((batch,), jnp.int32)

    def step(carry, inputs):
        buffered, prior, values, indices, starts, origin, count = carry
        key, logits, position, place = inputs
        origin = jnp.where((position >= 0) & (position % rate == 0), place, origin)
        within = jnp.where(position >= 0, position % rate, -1)
        buffered = (write_cache(buffered[0], key[:, None], within[:, None]),
                    write_cache(buffered[1], logits[:, None], within[:, None]))
        closed = (position >= 0) & ((position + 1) % rate == 0)

        def emit(state):
            old, values, indices, starts, count = state
            window_key, window_gate = buffered
            if old is not None:
                window_key = jnp.concatenate([old[0], window_key[..., width:]], axis=1)
                window_gate = jnp.concatenate([old[1], window_gate[..., width:]], axis=1)
            entry = gated_sum(window_key, window_gate, axis=1)
            at = jnp.where(closed, count, -1)[:, None]
            values = write_cache(values, entry[:, None], at)
            indices = write_cache(
                indices[..., None], (position // rate).astype(indices.dtype)[:, None, None], at
            )[..., 0]
            starts = write_cache(starts[..., None], origin.astype(starts.dtype)[:, None, None], at)[..., 0]
            if old is not None:
                old = tuple(jnp.where(closed[:, None, None], current[..., :width], before)
                            for current, before in zip(buffered, old, strict=True))
            return old, values, indices, starts, count + closed.astype(jnp.int32)

        prior, values, indices, starts, count = jax.lax.cond(
            jnp.any(closed), emit, lambda state: state, (prior, values, indices, starts, count))
        carried = (buffered, prior, values, indices, starts, origin, count)
        return carried, (buffered, prior, origin) if stepped else None

    fields = (kv, gate, slots, jnp.broadcast_to(places, slots.shape))
    (buffers, previous, pooled, emitted, origins, origin, _), each = jax.lax.scan(
        step, (buffers, previous, pooled, emitted, origins, origin, counts),
        tuple(jnp.swapaxes(field, 0, 1) for field in fields))
    if each is not None:
        buffers, previous, origin = each
    return pooled, emitted, origins, buffers, previous, origin


class CompressedEntries(FakeQuantizing):
    """The projections behind a compressor's entries: `kv_proj` and
    `gate_proj` into the entry width (twice it for the two-series CSA layout),
    the position bias and the entry norm; `entries` pools the windows and
    rotates each entry at its window's first token's place, `w * rate` where
    the places are the tokens' indices (modeling_deepseek_v4.py:375-413,
    :603-671), so an entry and the queries that read it rotate in one frame
    (`window_origins`). The indexer's compressor sits
    under `compressor/indexer`, as the checkpoint nests it
    (conversion_mapping.py:487).

    V4.1's compressor (v41:429-485) has no position bias and pools in fp32
    (`pool_dtype`); at rate 1 there is no gate and the normed projection is the
    entry. `quantized` rounds the rotated entries through FP4 (v41:759-760).
    """

    width: int
    rate: int
    overlap: bool
    rope_dim: int
    rope_theta: float
    rope_scaling: Scaling | None
    norm_eps: float
    position_bias: bool = True
    pool_dtype: Dtype | None = None
    quantized: bool = False
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @property
    def gated(self) -> bool:
        return self.rate > 1

    def setup(self):
        series = 2 if self.overlap else 1
        projected = self.pool_dtype if self.gated and self.pool_dtype is not None else self.dtype
        dense = functools.partial(Dense, use_bias=False, dtype=projected, precision=self.precision,
                                  dot_general=float32_dot_general)
        # The entry width or twice it: nothing to shard on the output side.
        self.kv_proj = dense(series * self.width, name='kv_proj', kernel_axes=('embed', 'head_dim'))
        if self.gated:
            self.gate_proj = dense(series * self.width, name='gate_proj', kernel_axes=('embed', 'head_dim'))
            if self.position_bias:
                self.bias = self.param(
                    'position_bias', nn.initializers.zeros, (self.rate, series * self.width), jnp.float32)
        self.kv_norm = RMSNorm(epsilon=self.norm_eps, scale_after_cast=True,
                               dtype=self.dtype, name='kv_norm')

    def _projections(self, x):
        """`kv` and the gate over it, in the pooling's dtype (v41:464-465)."""
        if not self.gated:
            return self.kv_proj(x), None
        if self.pool_dtype is not None:
            x = x.astype(self.pool_dtype)
        return self.kv_proj(x), self.gate_proj(x)

    def _normed(self, pooled, dtype):
        """The entry norm over pooled windows, back in the model's `dtype`
        first where the pooling ran in its own (v41:485)."""
        return self.kv_norm(pooled if self.pool_dtype is None else pooled.astype(dtype))

    def latents(self, x, valid=None, windows: DocumentWindows | None = None):
        """The normed entries before RoPE `[B, T, width]`, `T = S // rate`, over each row's real
        tokens alone where `valid` marks them (`real_first`), each document's alone where `windows`
        lays a packed row's (`document_windows`)."""
        kv, gate = self._projections(real_first(x, valid) if windows is None else x)
        if gate is None:
            return self.kv_norm(kv if windows is None else windows.gathered(kv)[:, :, 0])
        bias = self.bias.astype(x.dtype) if self.position_bias else None
        return self._normed(pool_windows(kv, gate, bias, self.rate, self.overlap, windows), x.dtype)

    def rotate(self, latents, origins):
        """Rotate each entry at its window's origin, its first token's place (`window_origins`)."""
        cos, sin = rotary_freqs(origins, self.rope_dim, self.rope_theta, rope_scaling=self.rope_scaling,
                                dtype=at_least_fp32(latents.dtype))
        return _rotate_rope(latents, cos, sin)

    def entries(self, x, valid=None, places=None, windows: DocumentWindows | None = None):
        """The rotated entries `[B, T, width]`, `T = S // rate`, each at its window's first place
        among `places` (`window_origins`, `DocumentWindows.origins`)."""
        return self.entries_and_latents(x, valid, places, windows)[0]

    def entries_and_latents(self, x, valid=None, places=None, windows: DocumentWindows | None = None):
        """The entries, the latents they rotate and each window's origin (`window_origins`), each
        document's alone where `windows` lays a packed row's."""
        latents = self.latents(x, valid, windows)
        origins = (window_origins(places, valid, latents.shape[1], self.rate) if windows is None
                   else windows.origins(jnp.arange(x.shape[1]) if places is None else places))
        return self._stored(latents, origins), latents, origins

    def _stored(self, latents, origins):
        rotated = self.rotate(latents, origins)
        return self.fp4(rotated, 16, e4m3_scale=True) if self.quantized else rotated

    @nn.nowrap
    def entries_spec(self, rows: int, capacity: int) -> CacheSpec:
        """The entry cache for `rows` rows of `capacity` tokens, as a model opens it (`init_cache`): its own
        leaves (`_entries`), a subclass's children's beside them."""
        return self._entries(rows, capacity)

    @nn.nowrap
    def _entries(self, rows: int, capacity: int) -> dict[str, Opened]:
        """The leaves its `cached_entries` keeps for `rows` rows of `capacity` tokens: the rotated entries
        of the closed windows in the entries' dtype, and, where windows pool several tokens, the open
        window's projections and gates in the pooling's dtype, its origin, and under `overlap` the last
        closed window's, its gates -inf where none has closed."""
        projected = compute_dtype(self, self.pool_dtype if self.gated and self.pool_dtype is not None
                                  else self.dtype)
        leaves = {}
        if self.gated:
            series = 2 if self.overlap else 1
            leaves.update(buffer_kv=Opened((rows, self.rate, series * self.width), projected),
                          buffer_gate=Opened((rows, self.rate, series * self.width), projected))
            if self.overlap:
                leaves.update(overlap_kv=Opened((rows, self.rate, self.width), projected),
                              overlap_gate=Opened((rows, self.rate, self.width), projected, -jnp.inf))
            leaves["buffer_origin"] = Opened((rows,), jnp.int32)
        entries = compute_dtype(self, self.dtype)
        leaves["compressed"] = Opened((rows, capacity // self.rate, self.width), entries)
        return leaves

    @nn.compact
    def cached_entries(self, x, slots, capacity: int, places):
        """Append closed windows to the rotated-entry cache (`_entries`).

        Returns the cache's entries within the call's reach, the latents this call closed, the window each one
        is (-1 for none) and its origin, its first token's place among
        `places`. The incomplete window and its origin stay in the cache; a
        window of one token closes with the token, so at rate 1 every valid
        token is an entry at once, at its own place, with no buffer and no
        scan.
        """
        held = cache_variables(self, self._entries(x.shape[0], capacity))
        kv, gate = self._projections(x)
        if gate is None:
            latents, emitted, origins = self.kv_norm(kv), slots, jnp.broadcast_to(places, slots.shape)
        else:
            if self.position_bias:
                gate = gate + self.bias[jnp.maximum(slots, 0) % self.rate].astype(gate.dtype)
            for name, written in (("buffer_kv", kv), ("buffer_gate", gate)):
                written_as(name, held[name].value.dtype, written.dtype)
            prior = (held["overlap_kv"].value, held["overlap_gate"].value) if self.overlap else None
            # A staged call's open window after each token it feeds (`kv_cache.staged`, row 17289), from the
            # one scan that pools its windows.
            pooled, emitted, origins, buffered, prior, origin = append_windows(
                kv, gate, slots, places, (held["buffer_kv"].value, held["buffer_gate"].value), prior,
                held["buffer_origin"].value, self.rate, self.width, stepped=is_staged())
            kept(held["buffer_kv"], buffered[0], "buffer_kv")
            kept(held["buffer_gate"], buffered[1], "buffer_gate")
            kept(held["buffer_origin"], origin, "buffer_origin")
            if prior is not None:
                kept(held["overlap_kv"], prior[0], "overlap_kv")
                kept(held["overlap_gate"], prior[1], "overlap_gate")
            latents = self._normed(pooled, x.dtype)
        stored = self._stored(latents, origins)
        written_as("compressed", held["compressed"].value.dtype, stored.dtype)
        kept(held["compressed"], write_cache(held["compressed"].value, stored, emitted), "compressed",
             positioned=True)
        return reached_entries(held["compressed"].value, self.rate), latents, emitted, origins


class IndexScorer(nn.Module):
    """The lightning indexer's score of every query against every entry:
    `sum_h w_h relu(q_h . k) / sqrt(head_dim)` with `w = weights_proj(x) /
    sqrt(n_heads)`, in fp32 (`DeepseekV4IndexerScorer`,
    modeling_deepseek_v4.py:437-450), from the heads' `agreements` `q_h . k`
    (`index_agreements`) of queries `width` wide."""

    n_heads: int
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.compact
    def __call__(self, agreements, x, width: int):
        weights = Dense(self.n_heads, use_bias=False, dtype=self.dtype, precision=self.precision,
                        name='weights_proj', dot_general=float32_dot_general,
                        kernel_axes=('embed', 'index'))(x)
        return index_scores(agreements, weights, width, self.precision)


class LightningIndexer(CompressedEntries):
    """CSA's lightning indexer: its own compressor at `head_dim` over the same
    windows, queries from the query residual, and the V3.2 score
    (modeling_deepseek_v4.py:453-578). It reads its inputs detached and trains
    no loss, as the reference's.
    """

    n_heads: int = 1
    top_k: int = 1

    def setup(self):
        if self.width <= self.rope_dim:
            raise ValueError(
                f"the indexer rotates a {self.rope_dim}-wide rope slice out of heads "
                f"of width {self.width}, so the heads have to be wider")
        super().setup()
        self.q_b_proj = Dense(self.n_heads * self.width, use_bias=False,
                              dtype=self.dtype, precision=self.precision, name='q_b_proj',
                              dot_general=float32_dot_general, kernel_axes=('qlora', 'index'))
        self.scorer = IndexScorer(n_heads=self.n_heads, dtype=self.dtype, precision=self.precision,
                                  name='scorer')

    def select(self, x, q_resid, positions, places, cos, sin, cache=None, valid=None,
               windows: DocumentWindows | None = None):
        """The entries each query attends: `[B, S, T]`, bool. Uncached, `valid` leaves the
        padding out of the entries (`real_first`), and `windows` reads each document's alone.

        The top-k among the entries whose window closed before the query
        (:568-575: later entries score `-inf`, and a pick past the causal
        threshold is dropped, so a query with fewer than k allowed entries
        attends all of them).
        """
        x = jax.lax.stop_gradient(x)
        q_resid = jax.lax.stop_gradient(q_resid)
        batch, length, _ = x.shape
        keys = (self.entries(x, valid, places, windows) if cache is None
                else self.cached_entries(x, *cache, places=places)[0])
        query = _rotate_rope(
            self.q_b_proj(q_resid).reshape(batch, length, self.n_heads, self.width), cos, sin)
        agreements = index_agreements(query, keys, self.precision)
        scores = self.scorer(agreements, x, self.width)
        seen = (entries_visible(positions, keys.shape[1], self.rate) if windows is None
                else windows.visible(self.rate))
        sow_selection(self, scores, agreements, seen, self.top_k)
        return top_k_keys(scores, seen, self.top_k)


class Compressor(CompressedEntries):
    """The layer's compressor: its entries plus, on a CSA layer, the lightning
    indexer that selects among them (modeling_deepseek_v4.py:580-693); an HCA
    layer attends every entry whose window closed (:353-435)."""

    index_n_heads: int | None = None
    index_head_dim: int | None = None
    index_topk: int | None = None

    def setup(self):
        super().setup()
        if (self.index_n_heads is not None and self.index_head_dim is not None
                and self.index_topk is not None):
            self.indexer = LightningIndexer(
                width=self.index_head_dim, rate=self.rate, overlap=True, rope_dim=self.rope_dim,
                rope_theta=self.rope_theta, rope_scaling=self.rope_scaling, norm_eps=self.norm_eps,
                n_heads=self.index_n_heads, top_k=self.index_topk,
                dtype=self.dtype, precision=self.precision, name='indexer')

    @nn.nowrap
    def entries_spec(self, rows: int, capacity: int) -> CacheSpec:
        """Its entry cache (`CompressedEntries.entries_spec`), and on a CSA layer its lightning indexer's
        beside it, under the indexer's name."""
        own = self._entries(rows, capacity)
        if self.index_topk is None:
            return own
        return {**own, "indexer": self.indexer.entries_spec(rows, capacity)}

    def __call__(self, x, q_resid, positions, places, cos, sin, cache=None, valid=None,
                 windows: DocumentWindows | None = None):
        """The entries `[B, T, width]` and which of them each query attends `[B, S, T]`, by its
        `positions` among the windows' tokens (`entries_visible`), each entry rotated at its window's
        first token's place among `places`; uncached, over each row's real tokens where `valid` marks
        them (`real_first`), each document's alone where `windows` lays a packed row's."""
        entries = (self.entries(x, valid, places, windows) if cache is None
                   else self.cached_entries(x, *cache, places=places)[0])
        if self.index_topk is not None:
            return entries, self.indexer.select(x, q_resid, positions, places, cos, sin, cache, valid,
                                                windows)
        seen = (entries_visible(positions, entries.shape[1], self.rate) if windows is None
                else windows.visible(self.rate))
        return entries, jnp.broadcast_to(seen, (x.shape[0], *seen.shape[1:]))


class Csa2Indexer(IndexerFront, FakeQuantizing):
    """CSA2's indexer (v41:488-580): queries from the query residual, scored
    against index keys a Full layer projects from its compressor's latent (`wk`,
    `k_norm`) and the other layers read from the store, under V3.2's leaf names.
    It reads its inputs detached and trains no loss, as the reference's.
    """

    n_heads: int
    head_dim: int
    rope_dim: int
    owns_keys: bool
    quantized: bool
    norm_eps: float
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        if self.head_dim <= self.rope_dim:
            raise ValueError(
                f"the indexer rotates a {self.rope_dim}-wide rope slice out of heads "
                f"of width {self.head_dim}, so the heads have to be wider")
        dense = self.declare_front()
        if self.owns_keys:
            self.wk = dense(self.head_dim, name='wk', kernel_axes=('embed', 'index'))
            self.k_norm = RMSNorm(epsilon=self.norm_eps, scale_after_cast=True,
                                  dtype=self.dtype, name='k_norm', scale_axes=('index',))

    def _fp4(self, x):
        return self.fp4(x, 32, e4m3_scale=False) if self.quantized else x

    def keys(self, latents, cos, sin):
        """Index keys `[B, T, head_dim]` off the latents, rotated at their
        windows' positions (v41:537-547)."""
        return self._fp4(_rotate_rope(self.k_norm(self.wk(jax.lax.stop_gradient(latents))), cos, sin))

    def agreements(self, q_resid, keys, cos, sin):
        """Each head's agreement of every query with every entry before its relu, `[B, S, H, T]`
        (`index_agreements`), of which `weighed` makes the scores (v41:550-557)."""
        query = _rotate_rope(self.queries(q_resid), cos, sin)
        return index_agreements(self._fp4(query), jax.lax.stop_gradient(keys), self.precision)


def _published(kv_store, name: str, layer: str):
    if kv_store is None or name not in kv_store:
        raise ValueError(
            f"a CSA2 {layer} layer reads {name} from the latest layer that publishes it, "
            "so a Full layer has to come first")
    return kv_store[name]


class DeepseekV4Attention(FakeQuantizing):
    """One V4 attention layer, sliding or compressed (see the module doc).

    `compressor` is None, 'hca', 'csa' or V4.1's 'csa2', with `compress_rate`
    its window; CSA needs `index_n_heads`, `index_head_dim` and `index_topk`.
    `rope_theta` and `rope_scaling` are the layer's rope (`MixerContext.rope_scaling`), shared by
    its compressor and indexer. Compressed windows follow the physical row, so packed documents
    are refused. For 'csa2', `kv_shared` makes a Reuse layer and `reindex` a
    Reindex one, else a Full layer; `candidates` 'source' builds the candidate
    pool and 'restrict' searches it. `query_norm` is V4's per-head query norm,
    and `kv_qat` V4.1's FP8/FP4 rounding.
    """

    reads: ClassVar[frozenset[str]] = frozenset()
    """None of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`): its windows and compressed
    entries read every earlier token of the row, with no mask or bias to narrow them."""

    emb_features: int
    num_heads: int
    head_dim: int
    q_lora_rank: int
    o_groups: int
    o_lora_rank: int
    rope_dim: int
    sliding_window: int
    max_seq_len: int = 8192
    rope_theta: float = 10000.0
    rope_scaling: Scaling | None = None
    compressor: str | None = None
    compress_rate: int | None = None
    index_topk: int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    kv_shared: bool = False
    reindex: bool = False
    candidates: str | None = None
    candidate_blocks: int | None = None
    candidate_block_size: int | None = None
    query_norm: bool = True
    kv_qat: bool = False
    kv_cache: KVCache = dataclasses.field(default_factory=KVCache)
    """The window cache's storage layout (`dew.nn.kv_cache`), paged or quantized: the shared key head
    stored as the attention cache's keys and its values, the keys read back in their own basis. The
    compressor's entries, buffers and index keys stay one compact row each, a row's state."""
    norm_eps: float = 1e-6
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        if self.rope_dim % 2 or not 0 < self.rope_dim <= self.head_dim:
            raise ValueError(
                f"the rope slice rotates pairs inside the head, so rope_dim is even and "
                f"at most head_dim ({self.head_dim}), got {self.rope_dim}")
        if (self.num_heads * self.head_dim) % self.o_groups:
            raise ValueError(
                f"o_groups ({self.o_groups}) has to divide the heads' width "
                f"({self.num_heads * self.head_dim})")
        if self.compressor is not None and self.compressor not in COMPRESSORS:
            raise ValueError(f"compressor is one of {COMPRESSORS} or None, got {self.compressor!r}")
        if (self.compressor is None) != (self.compress_rate is None):
            raise ValueError("a compressor and its compress_rate come together")
        index = (self.index_topk, self.index_n_heads, self.index_head_dim)
        if self.compressor in ('csa', 'csa2') and any(field is None for field in index):
            raise ValueError(f"a {self.compressor} layer selects with the indexer, which "
                             "index_topk, index_n_heads and index_head_dim describe")
        if self.compressor not in ('csa', 'csa2') and any(field is not None for field in index):
            raise ValueError("only a csa or csa2 layer carries the indexer")
        if self.compressor != 'csa2' and (self.kv_shared or self.reindex or self.candidates):
            raise ValueError("sharing entries, reindexing and candidate pools are CSA2's")
        if self.reindex and self.kv_shared:
            raise ValueError("a Reindex layer computes its own selection, which a Reuse "
                             "layer reads instead; a layer is one or the other")
        if self.candidates is not None:
            if self.candidates not in CANDIDATES:
                raise ValueError(f"candidates is one of {CANDIDATES} or None, got {self.candidates!r}")
            if (self.candidate_blocks is None or self.candidate_block_size is None
                    or self.candidate_blocks < 1 or self.candidate_block_size < 1):
                raise ValueError("a candidate pool is candidate_blocks blocks of candidate_block_size, "
                                 "each at least one: a pool of none holds no candidate")
            # A Reuse layer rides its Full layer's kind and computes no selection.
            if not self.kv_shared and (self.candidates == 'source') == self.reindex:
                raise ValueError("a Full layer builds the candidate pool and a Reindex layer "
                                 "searches within it")
            if (self.candidate_blocks - 1) * self.candidate_block_size + 1 < (self.index_topk or 0):
                raise ValueError(
                    f"a pool of {self.candidate_blocks} blocks of {self.candidate_block_size} can "
                    f"hold fewer than index_topk ({self.index_topk}) visible entries, where the "
                    f"reference's top-k falls back on entries outside the pool in tie order")
        if self.kv_qat and (self.head_dim % 32 or (self.index_head_dim or 32) % 32):
            raise ValueError("the cache rounds the keys per 32 channels and the index keys "
                             "per 32, so head_dim and index_head_dim are multiples of 32")
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        norm = functools.partial(RMSNorm, epsilon=self.norm_eps, scale_after_cast=True, dtype=self.dtype)
        self.q_a_proj = dense(self.q_lora_rank, name='q_a_proj', kernel_axes=('embed', 'qlora'))
        self.q_a_norm = norm(name='q_a_norm', scale_axes=('qlora',))
        self.q_b_proj = dense(self.num_heads * self.head_dim, name='q_b_proj',
                              kernel_axes=('qlora', 'attention'))
        # One shared key/value head: nothing to shard on the output side.
        self.kv_proj = dense(self.head_dim, name='kv_proj', kernel_axes=('embed', 'head_dim'))
        self.kv_norm = norm(name='kv_norm')
        # Block-diagonal over the head groups: one `[g, in, o_lora_rank]` kernel, the group its
        # batch dim (`DeepseekV4GroupedLinear`, modeling_deepseek_v4.py:294-323, whose weight
        # `[g * o_lora_rank, in]` is this kernel with each group's block transposed).
        self.o_a_proj = DenseGeneral(self.o_lora_rank, batch_dims=(0,), use_bias=False, dtype=self.dtype,
                                     precision=self.precision, dot_general=float32_dot_general,
                                     name='o_a_proj', kernel_axes=(None, 'attention', None))
        self.o_b_proj = dense(self.emb_features, name='o_b_proj', kernel_axes=(None, 'embed'))
        self.sinks = self.param('sinks', nn.initializers.zeros, (self.num_heads,), jnp.float32)
        if self.compressor == 'csa2':
            rate, index = self._csa2_geometry()
            if not self.kv_shared and not self.reindex:
                self.compress = CompressedEntries(
                    width=self.head_dim, rate=rate, overlap=False,
                    rope_dim=self.rope_dim, rope_theta=self.rope_theta, rope_scaling=self.rope_scaling,
                    norm_eps=self.norm_eps, position_bias=False, pool_dtype=at_least_fp32(self.dtype),
                    quantized=self.kv_qat,
                    dtype=self.dtype, precision=self.precision, name='compressor')
            if not self.kv_shared:
                self.indexer = Csa2Indexer(
                    n_heads=index[1], head_dim=index[2], rope_dim=self.rope_dim,
                    owns_keys=not self.reindex, quantized=self.kv_qat,
                    norm_eps=self.norm_eps, dtype=self.dtype, precision=self.precision, name='indexer')
        elif self.compressor is not None and self.compress_rate is not None:
            self.compress = Compressor(
                width=self.head_dim, rate=self.compress_rate, overlap=self.compressor == 'csa',
                rope_dim=self.rope_dim, rope_theta=self.rope_theta, rope_scaling=self.rope_scaling,
                norm_eps=self.norm_eps, index_n_heads=self.index_n_heads,
                index_head_dim=self.index_head_dim, index_topk=self.index_topk,
                dtype=self.dtype, precision=self.precision, name='compressor')

    @property
    def write_control_shape(self) -> tuple[int, int]:
        """Pre-`o_b_proj` grouped latent shape `(o_groups, o_lora_rank)` for `WriteController`."""
        return (self.o_groups, self.o_lora_rank)

    @nn.nowrap
    def _window(self, rows: int) -> KVSpec:
        """The sliding window's cache for `rows` rows (`KVSpec`): the shared key head as its keys and its
        values, kept once where the layout stores it as given, in the dtype the head's projection gives
        it (`compute_dtype`)."""
        return KVSpec(self.kv_cache, rows, self.max_seq_len, 1, self.head_dim,
                      compute_dtype(self, self.dtype), keys_as_values=True)

    @nn.nowrap
    def _csa2_keys(self, rows: int) -> dict[str, Opened]:
        """A CSA2 Full layer's index keys for `rows` rows, one a closed window, in its entries' dtype."""
        rate, (_, _, width) = self._csa2_geometry()
        return {CSA2_INDEX_KEYS: Opened((rows, self.max_seq_len // rate, width),
                                        compute_dtype(self, self.dtype))}

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """The layer's decode cache for `rows` rows: its window (`_window`) with its cursor, and its
        compressor's entries under the compressor's name where it compresses; a CSA2 Full layer's index
        keys beside them, a Reindex or Reuse layer reading its Full layer's."""
        spec: dict = {**self._window(rows).leaves(), **cursor(rows)}
        if self.compressor == "csa2":
            if not self.kv_shared and not self.reindex:
                spec["compressor"] = self.compress.entries_spec(rows, self.max_seq_len)
                spec.update(self._csa2_keys(rows))
        elif self.compressor is not None and self.compress_rate is not None:
            spec["compressor"] = self.compress.entries_spec(rows, self.max_seq_len)
        return spec

    def _csa2_geometry(self) -> tuple[int, tuple[int, int, int]]:
        """A CSA2 layer's rate and its indexer's (top_k, heads, head width),
        which setup has already required."""
        rate, index = self.compress_rate, (self.index_topk, self.index_n_heads, self.index_head_dim)
        assert rate is not None and index[0] is not None and index[1] is not None and index[2] is not None
        return rate, (index[0], index[1], index[2])

    def _csa2(self, x, q_resid, positions, places, cos, sin, cache, kv_store, valid,
              by_document: DocumentWindows | None):
        """CSA2's entries `[B, T, head_dim]` and the ones each query attends
        `[B, S, T]`, by the layer's mode (section 2.3.1, v41:722-763).

        A Full layer publishes its index keys on every call. The release
        republishes them only when one of the layer's groups closes
        (v41:537-548), so in a call where none does, a Reindex layer after
        it reads the keys of whichever layer last published; Dew does not
        reproduce that."""
        if self.kv_shared:
            return (_published(kv_store, _CSA2_ENTRIES, 'Reuse'),
                    _published(kv_store, _CSA2_SELECTED, 'Reuse'))
        rate, (top_k, _, _) = self._csa2_geometry()
        if self.reindex:
            entries = _published(kv_store, _CSA2_ENTRIES, 'Reindex')
            keys = _published(kv_store, _CSA2_INDEX_KEYS, 'Reindex')
        elif cache is None:
            entries, latents, origins = self.compress.entries_and_latents(x, valid, places, by_document)
            keys = self.indexer.keys(latents, *rotary_freqs(origins, self.rope_dim, self.rope_theta,
                                                            rope_scaling=self.rope_scaling,
                                                            dtype=at_least_fp32(latents.dtype)))
        else:
            slots, capacity = cache
            entries, latents, windows, origins = self.compress.cached_entries(x, slots, capacity, places)
            held = cache_variables(self, self._csa2_keys(x.shape[0]))[CSA2_INDEX_KEYS]
            fresh = self.indexer.keys(latents, *rotary_freqs(origins, self.rope_dim, self.rope_theta,
                                                             rope_scaling=self.rope_scaling,
                                                             dtype=at_least_fp32(latents.dtype)))
            written_as(CSA2_INDEX_KEYS, held.value.dtype, fresh.dtype)
            kept(held, write_cache(held.value, fresh, windows), CSA2_INDEX_KEYS, positioned=True)
            keys = reached_entries(held.value, rate)
        seen = (entries_visible(positions, entries.shape[1], rate) if by_document is None
                else by_document.visible(rate))
        seen = jnp.broadcast_to(seen, (x.shape[0], *seen.shape[1:]))
        if self.candidates == 'restrict':
            # A Reindex layer scores the pool's entries alone, their keys
            # gathered per query (section 2.3.2): O(pool), not O(entries).
            pool = _published(kv_store, _CSA2_CANDIDATES, 'Reindex')
            held = jnp.maximum(pool, 0)
            agreements = self.indexer.agreements(q_resid, keys[jnp.arange(x.shape[0])[:, None, None], held],
                                                 cos, sin)
            scores = self.indexer.weighed(agreements, x)
            allowed = (pool >= 0) & jnp.take_along_axis(seen, held, -1)
            sow_selection(self, scores, agreements, allowed, top_k)
            picks = top_k_selection(scores, allowed, top_k)
            chosen = jnp.where(picks >= 0, jnp.take_along_axis(pool, jnp.maximum(picks, 0), -1), -1)
            selected = selection_mask(chosen, entries.shape[1])
        else:
            agreements = self.indexer.agreements(q_resid, keys, cos, sin)
            scores = self.indexer.weighed(agreements, x)
            blocks, block_size = self.candidate_blocks, self.candidate_block_size
            if self.candidates == 'source' and kv_store is not None:
                # Setup holds a source's pool to at least one block of one entry.
                assert blocks is not None and block_size is not None
                sow_selection(self, scores, agreements, seen, top_k, blocks=blocks, block_size=block_size)
                kv_store[_CSA2_CANDIDATES] = candidate_pool(scores, seen, blocks, block_size)
            else:
                sow_selection(self, scores, agreements, seen, top_k)
            selected = top_k_keys(scores, seen, top_k)
        if kv_store is not None:
            if not self.reindex:
                kv_store[_CSA2_ENTRIES] = entries
                kv_store[_CSA2_INDEX_KEYS] = keys
            kv_store[_CSA2_SELECTED] = selected
        return entries, selected

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL):
        decode, kv_store, attention_metadata = call.decode, call.kv_store, call.metadata
        tokens = coordinates_of(attention_metadata, *x.shape[:2])
        # Each token's logical place (`Coordinates.places`); a cached call's default is its slot.
        positions, segment_ids = tokens.positions if decode else tokens.places(), tokens.segments
        # A packed row's documents each pool their own windows (`document_windows`), uncached; a cached
        # row is one document, its windows its slots', and a candidate pool blocks a row's entries by
        # their index, which its documents would share.
        documents = segment_ids is not None and self.compressor is not None and tokens.max_segments != 1
        if documents and (decode or self.candidates is not None):
            raise ValueError("a deepseek_v4 compressed window reads a packed row's documents uncached and "
                             "without a candidate pool; give a cached call or a candidate-pool layer one "
                             "document a row")
        if attention_metadata is not None and attention_metadata.rotary_positions is not None:
            raise ValueError("the deepseek_v4 mixer does not implement multi-axis rotary positions")
        valid = (None if attention_metadata is None or attention_metadata.valid is None
                 else jnp.asarray(attention_metadata.valid, bool))
        batch, length, _ = x.shape
        cache = None
        append = None
        if decode:
            # The window's shared key head is the attention cache's keys and its values, one head, kept once
            # where the layout stores it as given (`keys_as_values`).
            shape = jax.ShapeDtypeStruct((batch, length, 1, self.head_dim), x.dtype)
            slots, append = open_kv_cache(self, self._window(batch), shape, valid=valid)
            cache = (slots, self.max_seq_len)
            if positions is None:
                positions = slots
        positions = jnp.arange(length) if positions is None else jnp.asarray(positions)
        cos, sin = rotary_freqs(positions, self.rope_dim, self.rope_theta, rope_scaling=self.rope_scaling,
                                dtype=at_least_fp32(x.dtype))

        # The query latent and the shared key head project the residual down,
        # where `down_projection` places them: on each tensor shard's own
        # tokens where the link pays for gathering them back.
        place = down_projection(x, self.q_lora_rank + self.head_dim)
        q_raw, kv_raw = self._down_projected(x, place)
        query, q_resid = (self._queries(x, cos, sin, place) if q_raw is None
                          else self._queries(x, cos, sin, place, q_raw=q_raw))
        # V4.1's window cache keeps FP8, RoPE included (v41:700-707)
        keys = (self._window_keys(x, cos, sin, place) if kv_raw is None
                else self._window_keys(x, cos, sin, place, kv_raw=kv_raw))

        # The sliding window over the row's own positions: key j at or before
        # query i and within the window, its own position included
        # (masking_utils sliding_window_overlay, modeling_deepseek_v4.py:205),
        # inside its document and among the real keys, as the template's spans
        # say them (`visibility_mask`), the window counting each document's real
        # tokens (`counted_places`) where validity is given, as a cache's slots do.
        counted = None if decode or valid is None else counted_places(segment_ids, valid, tokens.positions)
        allowed = jnp.broadcast_to(visibility_mask(
            length, length, causal=True, sliding_window=self.sliding_window, segment_ids=segment_ids,
            key_valid=None if decode else valid, places=counted)[:, 0], (batch, length, length))
        values = keys
        if cache is not None and append is not None:
            slots = cache[0]
            stored, values = append(keys[:, :, None], keys[:, :, None], cut=True)
            keys, values = append.store.plain(stored)[:, :, 0], values[:, :, 0]
            allowed = causal_attention_mask(
                slots, keys.shape[1], self.sliding_window,
                key_valid=cached_validity(self, keys.shape[1]))[:, 0]
            # Each token reads its own document's cached keys alone, as the cache numbers them
            # (`Append.documents`: a call's first document continues its row's last).
            kept = append.documents(segment_ids)[:, :keys.shape[1]]
            own = jnp.take_along_axis(kept, jnp.maximum(slots, 0), axis=1)
            allowed = allowed & (own[:, :, None] == kept[:, None, :])

        if self.compressor is not None:
            # An entry is visible by its window's tokens' order among the row's real tokens, which the
            # windows pool (`real_first`) and a cache's slots count, never by the places a caller gave;
            # it rotates at its window's first place, where the queries that read it rotate.
            ranks = jnp.arange(length) if valid is None else real_places(valid)
            if cache is not None:
                ranks = cache[0]
            assert self.compress_rate is not None
            windows = (document_windows(segment_ids, valid, self.compress_rate)
                       if documents and segment_ids is not None else None)
            if self.compressor == 'csa2':
                entries, selected = self._csa2(x, q_resid, ranks, positions, cos, sin, cache, kv_store, valid,
                                               windows)
            else:
                entries, selected = self.compress(x, q_resid, ranks, positions, cos, sin, cache, valid,
                                                  windows)
            if entries.shape[1]:
                keys = jnp.concatenate([keys, entries], axis=1)
                values = jnp.concatenate([values, entries], axis=1)
                allowed = jnp.concatenate([allowed, selected], axis=-1)

        output = self._attend(query, keys, values, allowed, cos, sin, kv_store=kv_store)
        return output if valid is None else jnp.where(valid[..., None], output, 0)

    def _down_projected(self, x, place: LogicalAxes) -> tuple[jax.Array | None, jax.Array | None]:
        """Join `q_a_proj` and `kv_proj` side by side on `constrain(x, place)` when neither hook is
        overridden."""
        if (type(self)._queries is DeepseekV4Attention._queries
                and type(self)._window_keys is DeepseekV4Attention._window_keys
                and (plan := side_by_side((self.q_a_proj, self.kv_proj), constrain(x, place))) is not None):
            q_raw, kv_raw = plan()
            return q_raw, kv_raw
        return None, None

    def _queries(self, x, cos, sin, place, *, q_raw: jax.Array | None = None):
        """The heads' queries of `x` `[B, S, width]`: the residual projected down to the query latent
        where `place` puts it (`down_projection`), normed, projected up and marked `q_proj` for a
        remat policy, split into heads, normed without a weight where the release does
        (`query_norm`), and rotated by `cos` and `sin` on their trailing channels (None for a read of
        a context, which has no positions): the ordinary forward's and DSpark's draft step's alike.
        Returns them with the normed query latent, which a compressor's indexer reads."""
        q_resid = constrain(self.q_a_norm(
            self.q_a_proj(constrain(x, place)) if q_raw is None else q_raw), place)
        query = checkpoint_name(self.q_b_proj(constrain(q_resid, RESIDUAL)), Residual.Q_PROJ).reshape(
            *x.shape[:2], self.num_heads, self.head_dim)
        if self.query_norm:
            query = unweighted_rmsnorm(query, self.norm_eps, axes=HEADS)
        return (query if cos is None else _rotate_rope(query, cos, sin)), q_resid

    def _window_keys(self, x, cos, sin, place: LogicalAxes, *, kv_raw: jax.Array | None = None):
        """The shared key head, projected where `place` puts it and gathered
        for the query heads the tensor axis splits, rotated by `cos` and `sin` (None for a context's)."""
        projected = checkpoint_name(constrain(self.kv_norm(
            self.kv_proj(constrain(x, place)) if kv_raw is None else kv_raw), place),
                                    Residual.KV_PROJ)
        keys = constrain(projected if cos is None else _rotate_rope(projected, cos, sin), RESIDUAL)
        return self.fp8(keys, 32) if self.kv_qat else keys

    def _attend(self, query, keys, values, allowed, cos, sin, *, kv_store=None):
        # One shared key/value head under every query head, its logits in fp32 scaled after the
        # product, the per-head sink beside them, softmax in fp32 and the sink dropped (:708-736).
        # A quantized cache reads its keys and values back each as stored; otherwise they are one.
        context = reference_attention(query, keys[:, :, None], values[:, :, None], mask=allowed[:, None],
                                      sinks=self.sinks, precision=self.precision, wide_logits=True)
        # The values are the rotated keys, so the rope slice of the output is
        # turned back at the query's position (:853-859).
        return self._output(_rotate_rope(checkpoint_name(context, Residual.CONTEXT), cos, -sin),
                            kv_store=kv_store)

    def _output(self, context, *, kv_store=None):
        """The heads' context `[B, S, H, head_dim]` through the grouped output projection: each head
        group's own `o_a_proj` block, optional DeltaLoop write control, then `o_b_proj` over them all."""
        batch, length = context.shape[:2]
        # The heads joined before they are cut into groups: a reshape of the heads' axes straight into the
        # groups' is no merge or split of whole axes, which JAX places where an Explicit axis splits the rows.
        joined = context.reshape(batch, length, -1)
        grouped = jnp.moveaxis(joined.reshape(batch, length, self.o_groups, -1), 2, 0)
        mixed = jnp.moveaxis(self.o_a_proj(grouped), 0, 2)
        if kv_store is not None and WRITE_CONTROL_KEY in kv_store:
            mixed, kv_store[WRITE_CONTROL_KEY] = control_attention_write(mixed, kv_store[WRITE_CONTROL_KEY])
        return checkpoint_name(self.o_b_proj(mixed.reshape(batch, length, -1)), Residual.O_PROJ)

    @property
    def reads_context(self) -> bool:
        """Whether it projects keys and values of its own to read a context with (`context_keys`): its
        window's key head is its own (`kv_proj`) whatever its compressed entries share, so it always
        does (`dew.nn.cross_attention.AttendsContext`)."""
        return True

    @nn.nowrap
    def context_heads(self) -> tuple[int, int, int]:
        """Its key heads' count and the widths of a key and a value head, as `context_keys` gives them:
        the one shared head its values are too."""
        return 1, self.head_dim, self.head_dim

    def context_query(self, x):
        """Its query heads over `x` `[B, S, E]` as it reads another sequence (`attend_context`): through
        its query latent as its own call projects them, normed per head where the release does,
        unrotated, a context having no positions; no output gate."""
        query, _ = self._queries(x, None, None, RESIDUAL)
        return query, None

    def context_keys(self, context):
        """Its shared key head over a context `[B, C, E]`, which its values are too: projected and
        normed as its window's (`_window_keys`), unrotated, rounded as its cache rounds them. Its
        compressor's entries summarize its own sequence, and read no context."""
        keys = self._window_keys(context, None, None, RESIDUAL)
        return keys[:, :, None], keys[:, :, None]

    def attend_context(self, query, gate, key, value, *, lengths, queries=None, segments=None,
                       max_segments=None, progress=None):
        """Its attention of `query` heads (`context_query`) over a context's shared `key` and `value`
        head (`context_keys`), each row's first `lengths` keys real (its first where it has none, whose
        read its block leaves out) and, where given, each query reading its own document's keys alone
        (`queries` `[B, S]`, `segments` `[B, C]`): its logits in float32 after the product, its per-head
        sink beside them, unmasked by causality, then its grouped output projection (`_output`)."""
        seen = context_mask(query, key, jnp.maximum(lengths, 1), queries, segments)
        context = reference_attention(query, key, value, mask=seen, sinks=self.sinks,
                                      precision=self.precision, wide_logits=True)
        return self._output(checkpoint_name(context, Residual.CONTEXT))

    @nn.nowrap
    def context_flops(self, lengths, context_lengths) -> float:
        """Its read of a context's work over rows of `lengths` tokens reading `context_lengths`
        (`attend_context`): its projections' (`context_projection_flops`) and the attention between them."""
        return self.context_projection_flops(lengths, context_lengths) + cross_attention_flops(
            lengths, context_lengths, self.num_heads, self.head_dim, self.head_dim)

    @nn.nowrap
    def context_projection_flops(self, lengths, context_lengths) -> float:
        """The part of its read of a context done by its own matrices: the query latent's and the
        grouped output projection's over the rows of `lengths` tokens, the key head's over the
        context's `context_lengths`."""
        width = self.num_heads * self.head_dim
        rows = (projection_flops(lengths, self.emb_features, self.q_lora_rank)
                + projection_flops(lengths, self.q_lora_rank, width)
                + projection_flops(lengths, width, self.o_lora_rank)
                + projection_flops(lengths, self.o_groups * self.o_lora_rank, self.emb_features))
        return rows + projection_flops(context_lengths, self.emb_features, self.head_dim)


DRAFT_CONTEXT = 'draft_context'
DRAFT_VALID = 'draft_valid'
"""The kv_store names a DSpark stage hands its attention the target model's
context under, and which of its positions are real (`DSparkAttention`)."""


class DSparkAttention(DeepseekV4Attention):
    """A DSpark drafter stage's attention (V4.1 inference/model.py:1032-1074):
    a sliding V4 layer whose keys are the target's context and the draft
    block's own.

    `kv_store[DRAFT_CONTEXT]` `[B, M, D]` is the target's context up to the
    drafting position and `kv_store[DRAFT_VALID]` `[B, M]` which of it is real;
    its keys come through this layer's `kv_proj` into a sliding window. The
    block `x` `[B, K, D]` attends that window and all of itself, both
    directions. Cached, each call appends the real context to the window cache
    (an empty block only does that, the release's prefill), and a call without
    context drafts after the cache; uncached, the context's real positions are
    read at their ranks, as the cache holds them, and the block drafts after
    the last of them.
    """

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL):
        decode = call.decode
        store = {} if call.kv_store is None else call.kv_store
        main = store.get(DRAFT_CONTEXT)
        batch = x.shape[0]
        if decode:
            # The target's context in the window cache's layout, one shared head as its keys and values,
            # kept once where the layout stores it as given; a call without context reads it and writes
            # nothing.
            held = KVStore.open(self, self._window(batch))
            if main is not None:
                slots = cache_positions(self, batch, main.shape[1], store.get(DRAFT_VALID))
                written = self._window_keys(
                    main, *rotary_freqs(slots, self.rope_dim, self.rope_theta,
                                        rope_scaling=self.rope_scaling, dtype=at_least_fp32(main.dtype)),
                    down_projection(main, self.head_dim))[:, :, None]
                held.write(written, written, slots)
            else:
                cache_variables(self, cursor(batch))
            main_keys, main_values = held.read(cut=True)
            main_keys, main_values = held.plain(main_keys)[:, :, 0], main_values[:, :, 0]
            last = self.get_variable('cache', CURSOR) - 1
            places, real = jnp.arange(main_keys.shape[1])[None], None
        elif main is None:
            raise ValueError(f"uncached, a DSpark stage's attention reads the whole context "
                             f"from kv_store[{DRAFT_CONTEXT!r}]")
        else:
            # Each real context position sits at its rank among its row's real ones, where a
            # cached call writes it (`cache_positions`), and the block drafts after the last.
            real = store.get(DRAFT_VALID)
            places = (jnp.arange(main.shape[1])[None] if real is None
                      else prefix_sum(real, dtype=jnp.int32) - 1)
            main_keys = self._window_keys(main, *rotary_freqs(places, self.rope_dim, self.rope_theta,
                                                              rope_scaling=self.rope_scaling,
                                                              dtype=at_least_fp32(main.dtype)),
                                          down_projection(main, self.head_dim))
            main_values = main_keys
            last = jnp.broadcast_to(places[:, -1], (batch,))
        length = x.shape[1]
        if length == 0:
            return x
        positions = last[:, None] + 1 + jnp.arange(length)
        cos, sin = rotary_freqs(positions, self.rope_dim, self.rope_theta, rope_scaling=self.rope_scaling,
                                dtype=at_least_fp32(x.dtype))
        place = down_projection(x, self.q_lora_rank + self.head_dim)
        q_raw, kv_raw = self._down_projected(x, place)
        query, _ = (self._queries(x, cos, sin, place) if q_raw is None
                    else self._queries(x, cos, sin, place, q_raw=q_raw))
        window = visible(last[:, None], places, causal=True, window=self.sliding_window)
        if real is not None:
            window = window & real
        allowed = jnp.concatenate([
            jnp.broadcast_to(window[:, None], (batch, length, main_keys.shape[1])),
            jnp.ones((batch, length, length), bool)], axis=-1)
        drafted = (self._window_keys(x, cos, sin, place) if kv_raw is None
                   else self._window_keys(x, cos, sin, place, kv_raw=kv_raw))
        keys = jnp.concatenate([main_keys, drafted], axis=1)
        values = jnp.concatenate([main_values, drafted], axis=1)
        return self._attend(query, keys, values, allowed, cos, sin)


@dataclasses.dataclass(frozen=True)
class DeepseekV4Mixer(MixerBase):
    """The `deepseek_v4` kind, by the config's field names.

    The compressed kinds name `compressor` ('csa', 'hca' or V4.1's 'csa2') and
    `compress_rate` on their `LayerKind.mixer`, the csa kind the indexer's three
    fields. The window, rope base and rope scaling are the context's (YaRN or
    Llama 3.1's ramp; LongRoPE is refused), and `rope_head_dim` the rotated
    slice. The context's standard attention dials (`num_kv_heads`, the norms,
    `kv_shared` outside CSA2, sinks and scales) are not read. A V4.1 Reuse
    layer is one listed in `kv_shared_layers`, in the kind of the Full layer
    before it; `reindex` names the Reindex kind and `candidates` the pool's
    role.
    """

    # Its attention the reference's (`reference_attention`), which keeps nothing of a kernel route's.
    residuals = (*ATTENTION_RESIDUALS, Residual.CONTEXT)
    works_by_slot = True

    def fork_refusal(self) -> str | None:
        """Why the layer reads no forks (`MixerBase.fork_refusal`): its compressed kinds pool a document's
        keys into windows of `compress_rate` (HCA, CSA, CSA2), each document's own (`document_windows`), and
        its indexer selects among them, so a fork's document would need its pooling and its visibility to
        continue over its ancestors' windows, its parent's partial window among them, which no path
        builds; its window and full kinds read no forks as any mixer that declares none does."""
        if self.compressor is not None:
            return (f"a DeepSeek V4 {self.compressor} layer pools each document's own windows of keys, which "
                    "no path continues over a fork's ancestors")
        return super().fork_refusal()

    q_lora_rank: int = 1024
    o_groups: int = 8
    o_lora_rank: int = 1024
    rope_head_dim: int = 64
    compressor: str | None = None
    compress_rate: int | None = None
    index_topk: int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    reindex: bool = False
    candidates: str | None = None
    candidate_blocks: int | None = None
    candidate_block_size: int | None = None
    query_norm: bool = True
    kv_qat: bool = False

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        return self._built(DeepseekV4Attention, ctx)

    def publications(self, kv_shared: bool) -> tuple[frozenset[str], frozenset[str]]:
        """`MixerBase.publications`, of the roles a CSA2 layer runs (`DeepseekV4Attention.setup`): a Reuse
        layer (sharing) reads the entries and selection; a Reindex layer reads the entries and index keys,
        and the candidates where it restricts to them, and writes its selection; a Full layer writes its
        entries, index keys and selection, and the candidate pool where it is its source."""
        if self.compressor != 'csa2':
            return frozenset(), frozenset()
        if kv_shared:
            return frozenset({_CSA2_ENTRIES, _CSA2_SELECTED}), frozenset()
        if self.reindex:
            restricted = {_CSA2_CANDIDATES} if self.candidates == 'restrict' else set()
            return frozenset({_CSA2_ENTRIES, _CSA2_INDEX_KEYS, *restricted}), frozenset({_CSA2_SELECTED})
        pooled = {_CSA2_CANDIDATES} if self.candidates == 'source' else set()
        return frozenset(), frozenset({_CSA2_ENTRIES, _CSA2_INDEX_KEYS, _CSA2_SELECTED, *pooled})

    def drafter(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        """This kind's attention as a DSpark stage's (`DSparkAttention`)."""
        if self.compressor is not None:
            raise ValueError("a DSpark stage attends a sliding window: its kind has no compressor")
        return self._built(DSparkAttention, ctx)

    def _built(self, attention: type[DeepseekV4Attention], ctx: MixerContext) -> Callable[..., nn.Module]:
        if not ctx.causal:
            raise ValueError(
                "the deepseek_v4 mixer is causal: its window and compressors read the past alone"
            )
        if ctx.sliding_window is None:
            raise ValueError("every deepseek_v4 layer attends a sliding window, which its kind names")
        if ctx.attention_chunk is not None:
            raise ValueError("a deepseek_v4 layer attends a sliding window, not a chunk")
        if ctx.kv_shared and self.compressor != 'csa2':
            raise ValueError("of the deepseek_v4 kinds only CSA2 shares its entries across layers")
        scaling = ctx.rope_scaling
        if isinstance(scaling, LongRopeScaling):
            raise ValueError("a deepseek_v4 layer takes YaRN or Llama 3.1's ramp, not LongRoPE: LongRoPE "
                             "picks a call's factors by how far its tokens reach, which the compressed "
                             "entries and the drafter, rotated at their windows' and context's own places, "
                             "do not see")
        ctx.refuse("deepseek_v4", {**ctx.policies(), "attention_bias": ctx.attention_bias},
                   "its attention keeps sinks of its own, softmaxes in fp32 and projects out through "
                   "grouped low-rank heads, without a softcap, value scale, bias or dropout")
        return functools.partial(
            attention,
            emb_features=ctx.emb_features,
            num_heads=ctx.num_heads,
            head_dim=ctx.head_dim,
            q_lora_rank=self.q_lora_rank,
            o_groups=self.o_groups,
            o_lora_rank=self.o_lora_rank,
            rope_dim=self.rope_head_dim,
            sliding_window=ctx.sliding_window,
            max_seq_len=ctx.max_seq_len,
            rope_theta=ctx.rope_theta,
            rope_scaling=scaling,
            compressor=self.compressor,
            compress_rate=self.compress_rate,
            index_topk=self.index_topk,
            index_n_heads=self.index_n_heads,
            index_head_dim=self.index_head_dim,
            kv_shared=ctx.kv_shared,
            reindex=self.reindex,
            candidates=self.candidates,
            candidate_blocks=self.candidate_blocks,
            candidate_block_size=self.candidate_block_size,
            query_norm=self.query_norm,
            kv_qat=self.kv_qat,
            kv_cache=ctx.kv_cache,
            norm_eps=ctx.norm_eps,
            dtype=ctx.dtype,
            precision=ctx.precision)
