"""Multi-head latent attention: DeepSeek-V3 MLA and the V3.2 sparse indexer.

The reference is transformers 5.16.1 (deepseek_v3, deepseek_v32, and
glm_moe_dsa, the same block with the indexer rotating interleaved pairs and
IndexShare layers attending the previous full layer's selection). MLA
compresses keys and values into one low-rank latent per token plus a small
decoupled rotary head: `kv_a_proj_with_mqa` maps the hidden states to
`[kv_lora_rank + qk_rope_head_dim]`, the latent is normed, and `kv_b_proj`
expands it to every head's nope keys and values. Queries are low-rank the
same way when `q_lora_rank` is set. Decode caches the compressed latents as
V3 does, and the sparse variant the expanded keys and values as V3.2 does.
The rotary head rotates interleaved pairs, at the plain or YaRN-scaled
frequencies (`dew.nn.rope`).
"""

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike
from jax.ad_checkpoint import checkpoint_name

from dew.mesh import LogicalAxes
from dew.nn.activations import logistic
from dew.nn.attention import chosen_attention, kernel_for_materialized_mask, scaled_dot_product_attention
from dew.nn.attention_masks import causal_attention_mask, chunk_mask, max_attention_logits, visibility_mask
from dew.nn.cross_attention import sow_context_logits, with_context_logits
from dew.nn.dense import Dense
from dew.nn.documents import document_mask, document_means
from dew.nn.flops import MissingFlopsCount, attention_flops, cross_attention_flops, projection_flops
from dew.nn.inputs import (
    PLAIN_CALL,
    MixerCall,
    PredictionPhase,
    coordinates_of,
    counted_places,
    document_reach,
)
from dew.nn.inspection import INDEXER_COLLECTION, QK
from dew.nn.joined import projected_output, side_by_side_group
from dew.nn.kv_cache import (
    CURSOR,
    KVCache,
    KVSpec,
    Opened,
    cache_variables,
    cached_validity,
    compute_dtype,
    cursor,
    kept,
    open_kv_cache,
    write_cache,
    written_as,
)
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.mixers.attention import call_visibility, dense_visibility, group_fields
from dew.nn.norms import LayerNorm, RMSNorm, RmsRead
from dew.nn.precision import at_least_fp32, float32_dot_general, float32_einsum, fp32_sum, widened

# dsa_kpool reads INDEXER and the expanded cache below. Reading the registry
# contracts from base avoids importing the kind hub back during this module's
# initialization, so either kind can be the first imported.
from dew.nn.residuals import ATTENTION_CONTEXT_RESIDUALS, Residual
from dew.nn.rope import (
    LongRopeScaling,
    Scaling,
    YarnScaling,
    deinterleaved,
    rotary_freqs,
    rotate,
    rotation_prologue,
    yarn_query_scale,
)
from dew.nn.sharding import RESIDUAL, constrain, declared, down_projection
from dew.nn.sparse_selection import (
    index_agreements,
    index_scores,
    selection_mask,
    sparse_latent_attention,
    top_k_selection,
)
from dew.quantization import LinearProducts

if TYPE_CHECKING:
    from dew.nn.protocols import IndexedMixer

INDEX_KEYS = "cached_index"
"""A sparse latent attention's cached indexer keys, one compact row a token beside its keys."""


def open_latent_cache(module: nn.Module, store: KVSpec, index: Opened | None, key, *, valid=None):
    """Open a sparse latent attention's decode cache: its expanded keys and values, as DeepSeek V3.2
    stores them, through the attention cache (`open_kv_cache`) as `store` states it, and the sparse
    indexer's keys beside them where `index` states them (None on a layer that owns no indexer and reads
    another layer's selection), one compact row each, which a paged server keeps as a row's state.
    Returns the [B, S] slots of `key`'s tokens, an `append` that writes the new rows and returns the
    cache, the index keys last or None, each of the slots its keys are read at (`kv_cache.reaching`), and
    the attention cache's own append, whose `query` puts a query in the basis the stored keys are in."""
    positions, written = open_kv_cache(module, store, key, valid=valid)
    cached_index = None if index is None else cache_variables(module, {INDEX_KEYS: index})[INDEX_KEYS]

    def append(new_key, new_value, new_index_keys):
        # Each to the slots the call reaches: the indexer scores every key it is handed, and its selection
        # masks as many.
        full_key, full_value = written(new_key, new_value, cut=True)
        if cached_index is not None:
            written_as(INDEX_KEYS, cached_index.value.dtype, new_index_keys.dtype)
            kept(cached_index, write_cache(cached_index.value, new_index_keys, written.positions), INDEX_KEYS,
                 positioned=True)
        index_keys = None if cached_index is None else cached_index.value[:, :full_key.shape[1]]
        return full_key, full_value, index_keys

    return positions, append, written


INDEXER = 'indexer'
"""The indexer's name under its attention layer, which the parameter paths
of the indexer's weights carry and nothing else in the tree does."""

SELECTIONS = 'selections'
"""The collection a lightning indexer sows what it selects by under when a caller opens it, as a
selection's margin does to read how near a tie each key sits: V3.2's its scores and its heads'
agreements before their relu (`SparseIndexer.scores`), DeepSeek V4's each selection whole
(`sow_selection`); never at initialization, so no variable tree holds it."""


def sow_selection(module: nn.Module, scores, agreements, visible, budget: int, **pooled: int) -> None:
    """Sow a top-`budget` selection under SELECTIONS as `selection`, for a caller that opens the
    collection: the `scores` `[B, S, T]` it ranks, its heads' `agreements` `[B, S, H, T]` before their
    relu (`index_agreements`; None for a selection ranking its scores as they are, MoBA's and MSA's), the
    keys each query may take, `visible` (broadcast to the scores), and the budget; with `pooled`, the
    candidate pool's `blocks` and `block_size` the scores rank their blocks by too (`candidate_pool`).
    Never at initialization."""
    if module.is_initializing():
        return
    record = {"scores": scores, "visible": jnp.broadcast_to(visible, scores.shape),
              "budget": jnp.asarray(budget), **({} if agreements is None else {"agreements": agreements})}
    module.sow(SELECTIONS, "selection",
               {**record, **{name: jnp.asarray(value) for name, value in pooled.items()}})


def sow_selection_bounds(module: nn.Module, kept_min, rejected_max, max_score, zero_gap,
                         max_agreement) -> None:
    """Sow bounded per-query selection margin statistics under SELECTIONS as `selection_bounds`, for chunked
    selectors (`qsa.decode_slots`, `qsa.piece_bits`) that rank live windows without materializing full-width
    score/agreement tables. Never at initialization."""
    if module.is_initializing():
        return
    module.sow(SELECTIONS, "selection_bounds", {
        "kept_min": kept_min,
        "rejected_max": rejected_max,
        "max_score": max_score,
        "zero_gap": zero_gap,
        "max_agreement": max_agreement,
    })

INDEXER_EPS = 1e-8
"""MaxText's `EPS` (src/maxtext/utils/globals.py at 538fe7a3), which its
`calculate_indexer_loss` adds to the target's normaliser and inside both
logarithms of the KL."""


def indexer_target(query, key, keep, scale: float, *, dtype=None, precision=None, scores=None):
    """The indexer's teacher's unnormalized mass per key, `[B, S, T]` at least fp32 (float64 for float64
    inputs): the main attention's softmaxes over the keys `keep` allows, summed over its heads,
    detached as the references detach it (arXiv 2512.02556 eq. 3; MSA's, arXiv 2606.13392 eq. 9); 0 at a key
    `keep` hides, and over a row that allows none each head's softmax uniform over every key, as the
    references' masked softmax gives it. `query` `[B, S, H, D]` and `key` `[B, T, H, D]` are the main heads,
    `scale` the kernel's logit scale. Each head's softmax is its logits less their log-sum-exp over the
    allowed keys alone, a hidden key no logit at all: given the least finite logit, it tied an allowed key at
    it and took its share (logits of the least finite twice and of 0 and -128 over one hidden key summed to
    0.8 and 0.2 where they are 0.75 and 0.25, train 1345's F1). The heads' softmaxes are summed as MaxText
    sums them, each head's logits and log-softmax formed once (where a pass for the keys' largest took them
    twice, audit 2026-11-27 K04, row 13996), one head at a time to keep the footprint at `[B, S, T]`. It sums
    in `dtype` where given (at least fp32), its operands' otherwise. Each head's logits are `scores(q, k,
    allowed)` `[B, S, T]` of its query and keys as given (`allowed` the keys each row weighs, `[B, S, T]`, so
    a teacher anchoring its logits reads none it hides), where the attention it trains toward forms its own
    otherwise than MaxText's (MSA's: `block_sparse.msa_scores`, the route's own); else MaxText's, the query
    widened and scaled first, at `precision` (the layer's: under an ambient fp16 preset a layer's fp32 logits
    4096 and 4097 became 4096 and 4096 in the teacher, row 13706)."""
    wide = at_least_fp32(jnp.result_type(query, key) if dtype is None else dtype)
    batch, length, total = query.shape[0], query.shape[1], key.shape[1]
    keep = jnp.broadcast_to(keep, (batch, length, total))
    seen = jnp.any(keep, axis=-1, keepdims=True)
    allowed = keep | ~seen
    query = jnp.moveaxis(jax.lax.stop_gradient(query), 2, 0)
    key = jnp.moveaxis(jax.lax.stop_gradient(key), 2, 0)

    def products(q, k):
        if scores is not None:
            return scores(q, k, allowed).astype(wide)
        return float32_einsum('bsd,btd->bst', q.astype(wide) * scale, k.astype(wide), precision=precision)

    def masses(q, k):
        # A head's log-softmax over the allowed keys, -inf at the others; over a row that allows none, uniform
        # over every key, as MaxText's and the paper's masked softmax gives it (`allowed`).
        logits = jnp.where(allowed, jnp.where(seen, products(q, k), 0), -jnp.inf)
        peak = jnp.max(logits, axis=-1, keepdims=True)
        spread = jnp.log(jnp.sum(jnp.exp(logits - peak), axis=-1, keepdims=True))
        return logits - peak - spread

    def head(summed, projections):
        # A head's softmax over the allowed keys, each mass at most 1, added to the heads' before it.
        return summed + jnp.exp(masses(*projections)), None

    summed, _ = jax.lax.scan(head, jnp.zeros((batch, length, total), wide), (query, key))
    # An allowed key's mass however its heads' logits gave it, a NaN's too (an invalid logit surfaces, never
    # read as a hidden key's none).
    return jnp.where(allowed, summed, 0)


def indexer_log_target(query, key, keep, scale: float, *, dtype=None, precision=None, scores=None):
    """The logarithm of the indexer's teacher's mass per key (`indexer_target`), -inf at a key `keep` hides:
    what MSA's teacher normalizes in log space (`block_sparse.msa_query_kls`)."""
    return jnp.log(indexer_target(query, key, keep, scale, dtype=dtype, precision=precision, scores=scores))


def indexer_kl(scores, query, key, keep, scale: float):
    """Per query, KL of the indexer's softmax from the attention: `[B, S]`, at least fp32 (float64
    for float64 inputs, so a float64 truth computes it in float64).

    The indexer's objective (arXiv 2512.02556, eq. 3 and 4; MaxText
    `calculate_indexer_loss`): the target is the main attention's distribution
    summed over heads and L1-normalised (`indexer_target`), the indexer's the
    softmax of its `[B, S, T]` `scores`, both over the keys `keep` allows (the
    causal mask in the dense warm-up, the top-k selection in sparse training).
    MaxText's `EPS` (1e-8) guards the L1 normalisation and both logarithms, as
    the reference adds it: a key the target gives no mass contributes zero,
    and the gradient is the reference's, which the epsilon moves beyond
    float32 rounding.
    """
    wide = at_least_fp32(jnp.result_type(scores, query, key))
    summed = indexer_target(query, key, keep, scale, dtype=wide)
    keep = jnp.broadcast_to(keep, summed.shape)
    target = summed / (fp32_sum(summed, (summed.ndim - 1,))[..., None] + INDEXER_EPS)
    # The indexer's softmax over the allowed keys alone, a hidden key no score at all (the least finite score
    # tied an allowed key's there and took its share, train 1345's F1); a row that allows none uniform over
    # every key, as the teacher's (`indexer_log_target`) and the reference's.
    seen = jnp.any(keep, axis=-1, keepdims=True)
    indexer = jax.nn.softmax(jnp.where(seen, jnp.where(keep, scores.astype(wide), -jnp.inf), 0), axis=-1)
    divergence = target * (jnp.log(target + INDEXER_EPS) - jnp.log(indexer + INDEXER_EPS))
    return fp32_sum(divergence, (divergence.ndim - 1,))


def _rotate(interleave: bool, part, freqs_cos, freqs_sin):
    """Rotate a rope slice in interleaved pairs (DeepSeek's main head, GLM's
    indexer), left in the reference's half layout, or half-split ones (V3.2's
    indexer)."""
    return rotate(deinterleaved(part) if interleave else part, freqs_cos, freqs_sin)


class IndexerFront:
    """The lightning indexers' shared front end, mixed into each (V3.2's `SparseIndexer`, GLM's
    k-pool, DeepSeek V4's CSA2): the query residual projected by `wq_b` into `n_heads` heads of
    `head_dim`, the hidden state by `weights_proj` into a weight a head, and the queries scored
    against keys by `index_scores`, at least in fp32 and under the indexer's `precision`, the inputs
    detached as the references detach them. Each indexer declares its own keys (`wk` and its
    `k_norm`) beside these, turns its queries as its reference does, and selects as it does."""

    # The fields of the module this mixes into, which declares them; a mixin's annotations are no
    # dataclass fields of their own.
    n_heads: int
    head_dim: int
    dtype: Dtype | None
    precision: PrecisionLike

    def declare_front(self, *, fp32_weights_at_half: bool = True) -> Callable[..., Dense]:
        """Declare `wq_b` and `weights_proj`, from the indexer's `setup`, and return the bias-free
        projection at its `dtype` and `precision` they are, for the indexer's own keys. Where
        `fp32_weights_at_half`, a float16 indexer computes its head weights in float32, its input cast
        to them, as V3.2's and V4's references keep `weights_proj` (`_keep_in_fp32_modules`, which
        transformers honours in a float16 load alone, modeling_utils.py:3826-3830); GLM's k-pool keeps
        it at the model's dtype."""
        dense = functools.partial(Dense, use_bias=False, dtype=self.dtype, precision=self.precision,
                                  dot_general=float32_dot_general)
        self.wq_b = dense(self.n_heads * self.head_dim, name='wq_b', kernel_axes=('qlora', 'index'))
        half = self.dtype is not None and jnp.dtype(self.dtype) == jnp.float16
        # Maps the hidden states onto one weight per indexer head.
        self.weights_proj = dense(self.n_heads, name='weights_proj', kernel_axes=('embed', 'index'),
                                  dtype=jnp.float32 if half and fp32_weights_at_half else self.dtype)
        return dense

    def queries(self, q_resid):
        """The indexer's queries `[B, S, n_heads, head_dim]` of the detached query residual."""
        batch, length = q_resid.shape[:2]
        return self.wq_b(jax.lax.stop_gradient(q_resid)).reshape(batch, length, self.n_heads, self.head_dim)

    def weighed(self, agreements, hidden):
        """Scores `[B, S, T]` of the heads' `agreements` (`index_agreements`), weighted by
        `weights_proj` of the detached `hidden` (`index_scores`)."""
        return index_scores(agreements, self.weights_proj(jax.lax.stop_gradient(hidden)), self.head_dim,
                            self.precision)

    def scored(self, query, keys, hidden):
        """`query`'s scores against `keys` `[B, S, T]` (`weighed`)."""
        return self.weighed(index_agreements(query, keys, self.precision), hidden)


class SparseIndexer(IndexerFront, nn.Module):
    """DeepSeek sparse attention's lightning indexer: a score per query and key.

    `modeling_deepseek_v32.DeepseekV32Indexer`: `wq_b` reads the query residual,
    `wk` the hidden states into cached keys, and `weights_proj` weights the
    heads into one score per key; `select` keeps each query's top-k. The
    indexer reads its inputs detached, so the main loss and the indexer's own
    (`indexer_kl`) each train only their side. V3.2 rotates the indexer's rope
    slice as half-split pairs and GLM as interleaved ones
    (modeling_glm_moe_dsa.py:231-232), which `rope_interleave` selects.
    """

    n_heads: int
    head_dim: int
    rope_head_dim: int
    top_k: int | None = None
    rope_interleave: bool = False
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    def setup(self):
        if self.head_dim <= self.rope_head_dim:
            raise ValueError(
                f"the indexer rotates a {self.rope_head_dim}-wide rope slice "
                f"out of heads of width {self.head_dim}, so the heads have "
                "to be wider")
        dense = self.declare_front()
        self.wk = dense(self.head_dim, name='wk', kernel_axes=('embed', 'index'))
        # A LayerNorm with weight and bias at a hardcoded 1e-6: the reference
        # names no config for it (modeling_deepseek_v32.py, DeepseekV32Indexer);
        # its scale and bias share the indexer width.
        self.k_norm = LayerNorm(epsilon=1e-6, dtype=self.dtype, name='k_norm',
                                scale_init=declared(nn.initializers.ones, ('index',)),
                                bias_init=declared(nn.initializers.zeros, ('index',)))

    def keys(self, hidden):
        """The indexer's keys for these hidden states: `[B, S, head_dim]`."""
        return self.k_norm(self.wk(jax.lax.stop_gradient(hidden)))

    def rotated_keys(self, keys, freqs_cos, freqs_sin):
        """`keys` with their rope slice rotated at their own positions.

        Rotation happens once, before caching, so a cached key keeps the
        angle of its position while later queries rotate at theirs, which is
        what the reference's `update_indexer` ordering does.
        """
        k_rot, k_pass = jnp.split(keys, [self.rope_head_dim], axis=-1)
        k_rot = _rotate(self.rope_interleave, k_rot[:, :, None, :], freqs_cos, freqs_sin)
        return jnp.concatenate([k_rot[:, :, 0, :], k_pass], axis=-1)

    def scores(self, hidden, q_resid, keys, freqs_cos, freqs_sin):
        """Index scores of every query against every key: `[B, S, T]`, fp32.

        `keys` are the rotated keys of every candidate (the cache on
        decode); the query side is computed on each call. Scores run in
        fp32: the head weighting multiplies by `n_heads ** -0.5` in fp32 in
        the reference, and the relu keeps only the positive agreements.
        """
        q_rot, q_pass = jnp.split(self.queries(q_resid), [self.rope_head_dim], axis=-1)
        query = jnp.concatenate(
            [_rotate(self.rope_interleave, q_rot, freqs_cos, freqs_sin), q_pass], axis=-1)
        agreements = index_agreements(query, keys, self.precision)
        scores = self.weighed(agreements, hidden)
        if not self.is_initializing():
            # Kept only where a caller opens the collection, as a selection's margin does.
            self.sow(SELECTIONS, "scores", scores)
            self.sow(SELECTIONS, "agreements", agreements)
        return scores

    def select(self, scores, keep):
        """The top-k keys of each query among those `keep` allows, as
        `top_k_selection` returns them."""
        if self.top_k is None:
            raise ValueError("selecting keys needs the indexer's top_k")
        return top_k_selection(scores, keep, self.top_k)


class MultiHeadLatentAttention(LinearProducts):
    """DeepSeek's multi-head latent attention, dense or sparse.

    decode=True runs against the cache like the standard mixer; `positions` and
    `segment_ids` behave as there. `rope_scaling`, the layer's one rope scaling
    (`MixerContext.rope_scaling`: YaRN, Llama 3.1's ramp or LongRoPE),
    transforms `rope_theta`, the layer's base, at every rotation it makes, and
    a YaRN ramp's mscale pre-scales the query. The two latent norms are the model's RMSNorm, as the
    reference builds them from the layer's one norm class.

    `index_n_heads` and `index_head_dim` put the indexer beside the attention
    and `index_topk` makes it select, the released V3.2 layer; without a top-k
    the indexer only scores, V3.2's dense warm-up (arXiv 2512.02556, section
    2.1.1). With the `indexer` collection open, training sows `indexer_kl`
    under `kl` over the keys the attention used. `index_shared` is GLM's
    IndexShare layer (modeling_glm_moe_dsa.py:313-318, 432-446): no indexer of
    its own, it attends the selection its provider stashed in `kv_store`.

    The query width `qk_nope_head_dim + qk_rope_head_dim` (192 in the released
    V3 configs, past cudnn's tiles) decides the kernel, values padded to it
    (`widen_value_heads`). A mask materialized outside decode (packed
    documents, row validity, the selection) takes 'auto' and 'cudnn' to xla.
    """

    reads: ClassVar[frozenset[str]] = frozenset({"pairwise_mask", "key_positions", "key_runs",
                                                 "key_valid", "position_bias", "forks"})
    """Of the call's `MIXING` fields (`dew.nn.inputs.MixerCall`), a dense layer's pairwise mask or key
    runs, the key positions they are read at, its keys' validity and a position bias, on an uncached call,
    as the standard attention reads them, and its pairwise mask or key runs over its cache on a cached one,
    and its forks' runs on either (`call_visibility`, `_cached_visibility`); an indexed layer
    reads its forks' runs (`call_visibility`, `_cached_visibility`), narrowing its candidates beside the
    documents and the rows' validity before selection, and refuses the others (`_check_call`)."""

    emb_features: int
    num_heads: int
    max_seq_len: int
    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    causal: bool = True
    rope_theta: float = 10000.0
    rope_interleave: bool = True
    rope_scaling: Scaling | None = None
    # DeepSeek and GLM norm the latents at RMSNorm's 1e-6 default whatever
    # the trunk's rms_norm_eps says (modeling_deepseek_v3.py:392,404,
    # modeling_glm_moe_dsa.py:349,361).
    norm_eps: float = 1e-6
    scale_offset: bool = False
    scale_after_cast: bool = False
    attention_bias: bool = False
    index_topk: int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    index_rope_interleave: bool = False
    index_shared: bool = False
    sliding_window: int | None = None
    """A dense layer's window: each query sees the keys within this many of its place, itself included,
    counting its document's real tokens (`dew.nn.attention.visibility_mask`); a non-causal layer windows
    only under `bidirectional_window`. An indexed layer's candidates take no window."""
    bidirectional_window: bool = False
    """Whether a non-causal layer keeps its window on both sides of a query (the layer context's flag of
    the name); otherwise it reads its whole row."""
    attention_chunk: int | None = None
    """A dense layer's chunk: each query sees the keys in its own chunk of this many places
    (`dew.nn.attention.chunk_mask`), as Llama 4's chunked layers do."""
    bidirectional_blocks: bool = False
    """A causal dense layer reads each block of its call's `block_groups` whole, as the standard
    attention's flag of the name does, on an uncached call."""
    bidirectional_images: bool = False
    """A causal dense layer reads each image of its call's `image_groups` whole, on an uncached call."""
    kv_store_key: str | None = None
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    kv_cache: KVCache = dataclasses.field(default_factory=KVCache)
    """The decode cache's storage layout (`dew.nn.kv_cache`), paged or quantized, over the latents
    or, under the sparse layout, the expanded keys."""
    rotary: bool = True
    """False is Kimi K3's MLA (`mla_use_nope`, modeling_kimi_linear.py:396-437
    of moonshotai/Kimi-K3 at f831ab6): the decoupled rope head is kept as
    shared key dims but never rotated, so the layer has no position at all."""
    output_gate: bool = False
    """Kimi K3's `mla_use_output_gate`: the heads' output times
    `sigmoid(g_proj(x))` before `o_proj` (modeling_kimi_linear.py:398-401, 470-472)."""
    query_gate: bool = False
    """A.X-K2's fused query and gate (`attn_gate_fused`, modeling_axk2.py:540-606, 670): one projection,
    `q_gate_proj`, of the normed query latent beside the raw one (`[q_resid, q_compressed]`, twice the
    rank wide) to each head's query and a gate of its value's width; the heads' output times the gate's
    sigmoid in at least float32, rounded once, before `o_proj`. It takes the place of `q_b_proj`."""
    force_fp32_for_softmax: bool = True

    def setup(self):
        if self.qk_rope_head_dim % 2:
            raise ValueError(
                "rotary positions rotate pairs, so the rope head dim must be "
                f"even, got {self.qk_rope_head_dim}")
        if self.qk_nope_head_dim < 1 or self.v_head_dim < 1:
            raise ValueError(
                "the nope head dim and the value head dim must be positive, "
                f"got {self.qk_nope_head_dim} and {self.v_head_dim}")
        if (self.index_n_heads is None) != (self.index_head_dim is None):
            raise ValueError(
                "the indexer needs its head count and head dim together, "
                "both set or both unset")
        if self.index_topk is not None and self.index_n_heads is None:
            raise ValueError(
                "index_topk selects with the indexer, which index_n_heads "
                "and index_head_dim have to describe")
        if self.index_shared and (self.index_n_heads is not None or self.index_topk is not None):
            raise ValueError(
                "index_shared reads another layer's selection, so the layer "
                "carries no indexer of its own: index_n_heads, index_head_dim "
                "and index_topk have to be None")
        if self.index_shared and self.kv_store_key is None:
            raise ValueError(
                "index_shared reads the selection under kv_store_key, which "
                "names the layer type that stashes it")
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        dense = functools.partial(
            Dense, use_bias=self.attention_bias, dtype=self.dtype,
            precision=self.precision, dot_general=float32_dot_general)
        norm = functools.partial(
            RMSNorm, epsilon=self.norm_eps,
            scale_offset=self.scale_offset,
            scale_after_cast=self.scale_after_cast, dtype=self.dtype)
        if self.query_gate and (self.q_lora_rank is None or self.output_gate):
            raise ValueError("query_gate projects a query latent, which q_lora_rank sets, to the queries and "
                             "their gate, which output_gate's g_proj would gate again")
        if self.q_lora_rank is None:
            # The reference's plain q_proj takes no bias, whatever
            # attention_bias says; only the low-rank projections do.
            self.q_proj = Dense(
                self.num_heads * qk_head_dim, use_bias=False, dtype=self.dtype,
                precision=self.precision, name='q_proj', dot_general=float32_dot_general,
                kernel_axes=('embed', 'heads'))
        else:
            self.q_a_proj = dense(self.q_lora_rank, name='q_a_proj', kernel_axes=('embed', 'qlora'))
            self.q_a_layernorm = norm(name='q_a_layernorm', scale_axes=('qlora',))
            if self.query_gate:
                self.q_gate_proj = Dense(
                    self.num_heads * (qk_head_dim + self.v_head_dim), use_bias=False, dtype=self.dtype,
                    precision=self.precision, name='q_gate_proj', dot_general=float32_dot_general,
                    kernel_axes=('qlora', 'attention'))
            else:
                self.q_b_proj = Dense(
                    self.num_heads * qk_head_dim, use_bias=False, dtype=self.dtype,
                    precision=self.precision, name='q_b_proj', dot_general=float32_dot_general,
                    kernel_axes=('qlora', 'attention'))
        # The output concatenates the latent and the decoupled rope head, which ride into the cache
        # together; the name picks the sharded side.
        self.kv_a_proj_with_mqa = dense(self.kv_lora_rank + self.qk_rope_head_dim, name='kv_a_proj_with_mqa',
                                        kernel_axes=('embed', 'kvlora'))
        self.kv_a_layernorm = norm(name='kv_a_layernorm', scale_axes=('kvlora',))
        self.kv_b_proj = Dense(
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            use_bias=False, dtype=self.dtype, precision=self.precision,
            name='kv_b_proj', dot_general=float32_dot_general, kernel_axes=('kvlora', 'attention'))
        self.o_proj = dense(self.emb_features, name='o_proj', kernel_axes=('attention', 'embed'))
        if self.output_gate:
            self.g_proj = Dense(self.num_heads * self.v_head_dim, use_bias=False,
                                dtype=self.dtype, precision=self.precision, name='g_proj',
                                dot_general=float32_dot_general, kernel_axes=('embed', 'heads'))
        if self.index_n_heads is not None and self.index_head_dim is not None:
            if self.q_lora_rank is None:
                raise ValueError(
                    "the indexer reads the query residual, which only exists "
                    "with a q_lora_rank")
            self.indexer = self.make_indexer()

    def make_indexer(self) -> nn.Module:
        """The indexer beside the attention, built in `setup`: V3.2's lightning indexer."""
        assert self.index_n_heads is not None and self.index_head_dim is not None
        return SparseIndexer(
            n_heads=self.index_n_heads, head_dim=self.index_head_dim,
            rope_head_dim=self.qk_rope_head_dim, top_k=self.index_topk,
            rope_interleave=self.index_rope_interleave,
            dtype=self.dtype, precision=self.precision, name=INDEXER)

    @property
    def indexed(self) -> bool:
        """Whether the V3.2 indexer scores the keys beside the attention."""
        return self.index_n_heads is not None

    @nn.nowrap
    def _kv_spec(self, rows: int) -> KVSpec:
        """The layer's attention cache for `rows` rows (`KVSpec`): under the sparse layout the expanded
        keys and values, as DeepSeek V3.2 stores them, else the latent and its rotary part as one head's
        keys and values, in the dtype its projections give them (`compute_dtype`)."""
        latent = (self.kv_a_proj_with_mqa, self.kv_a_layernorm)
        if self.sparse:
            # The keys and values the latent expands into (`_expand`): the latent's modules' and the
            # expansion's.
            producers = (*latent, self.kv_b_proj)
            expanded = jnp.result_type(*(compute_dtype(module, self.dtype) for module in producers))
            return KVSpec(self.kv_cache, rows, self.max_seq_len, self.num_heads,
                          self.qk_nope_head_dim + self.qk_rope_head_dim, expanded, value_dim=self.v_head_dim)
        dtype = jnp.result_type(*(compute_dtype(module, self.dtype) for module in latent))
        return KVSpec(self.kv_cache, rows, self.max_seq_len, 1, self.kv_lora_rank, dtype,
                      value_dim=self.qk_rope_head_dim)

    @nn.nowrap
    def _index_width(self) -> int:
        """The width of the indexer's cached key a token (`_index_keys`)."""
        assert self.index_head_dim is not None
        return self.index_head_dim

    @nn.nowrap
    def _index_spec(self, rows: int) -> Opened | None:
        """The indexer's cached keys for `rows` rows beside the attention's, under the sparse layout of a
        layer with an indexer of its own; None for one reading another layer's selection."""
        if not (self.sparse and self.indexed):
            return None
        return Opened((rows, self.max_seq_len, self._index_width()), compute_dtype(self.indexer, self.dtype))

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """The layer's decode cache for `rows` rows: its attention cache with its cursor, and its
        indexer's keys beside them (`_index_spec`)."""
        index = self._index_spec(rows)
        indexed = {} if index is None else {INDEX_KEYS: index}
        return {**self._kv_spec(rows).leaves(), **cursor(rows), **indexed}

    @property
    def sparse(self) -> bool:
        """Whether each query attends a selection of the keys: this layer's
        indexer's, or the one it shares."""
        return self.index_topk is not None or self.index_shared

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """The latent and expanded projections plus training's QK and AV."""
        if self.indexed or self.index_shared:
            raise MissingFlopsCount("MultiHeadLatentAttention needs indexer selection geometry for train/mfu")
        # Its projections are its read of a context's, over its own sequence (`context_projection_flops`).
        return self.context_projection_flops(lengths, lengths) + attention_flops(
            lengths, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, self.v_head_dim,
            causal=self.causal)

    def _select(self, index_scores, keep, kv_store):
        """The keys each query attends among `keep`, as `top_k_selection`
        returns them: this layer's top-k, stashed for the layers sharing it,
        or the stashed selection read."""
        if self.index_shared:
            if kv_store is None or self.kv_store_key not in kv_store:
                raise ValueError(
                    f"layer shares the index selection under {self.kv_store_key!r} "
                    "but no earlier selecting layer stashed one; the model has to "
                    "pass one kv_store dict down its layer stack")
            indices = kv_store[self.kv_store_key]
            keep = jnp.broadcast_to(keep, (*indices.shape[:2], keep.shape[-1]))
            allowed = jnp.take_along_axis(keep, jnp.maximum(indices, 0), axis=-1)
            return jnp.where(allowed & (indices >= 0), indices, -1)
        selected = self.indexer.select(index_scores, keep)
        if kv_store is not None and self.kv_store_key is not None:
            kv_store[self.kv_store_key] = selected
        return selected

    @property
    def query_scale(self) -> float:
        """The softmax-scale ratio the query carries into the kernel.

        The kernel scales by `1 / sqrt(qk_head_dim)` itself; YaRN's mscale
        rides on the query, so any other rope carries exactly 1.0.
        """
        if not isinstance(self.rope_scaling, YarnScaling):
            return 1.0
        return yarn_query_scale(self.rope_scaling)

    def _queries(self, x, place: LogicalAxes, *, q_raw: jax.Array | None = None):
        """`[B, S, H, nope+rope]` queries, the residual the indexer reads, the query latent computed
        where `place` puts it, and under `query_gate` the output gate's logits `[B, S, H * v]`, else
        None."""
        batch, length, _ = x.shape
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        # The projections carry the names a remat policy saves or offloads
        # (residuals.RESIDUALS); kv_b_proj is the fused K/V one.
        gate = None
        if self.q_lora_rank is None:
            q_resid = None
            queries = self.q_proj(x) if q_raw is None else q_raw
        elif self.query_gate:
            compressed = constrain(self.q_a_proj(constrain(x, place)) if q_raw is None else q_raw, place)
            q_resid = constrain(self.q_a_layernorm(compressed), place)
            fused = self.q_gate_proj(constrain(jnp.concatenate([q_resid, compressed], axis=-1), RESIDUAL))
            per_head = fused.reshape(batch, length, self.num_heads, qk_head_dim + self.v_head_dim)
            queries, gate = jnp.split(per_head, [qk_head_dim], axis=-1)
            gate = gate.reshape(batch, length, self.num_heads * self.v_head_dim)
        else:
            q_resid = constrain(self.q_a_layernorm(
                self.q_a_proj(constrain(x, place)) if q_raw is None else q_raw), place)
            queries = self.q_b_proj(constrain(q_resid, RESIDUAL))
        queries = checkpoint_name(queries, Residual.Q_PROJ)
        return queries.reshape(batch, length, self.num_heads, qk_head_dim), q_resid, gate

    def _latents(self, x, place: LogicalAxes, *, kv_raw: jax.Array | None = None):
        """The normed KV latent and the raw decoupled rope head.

        The tensor axis splits the heads, not the latents, so every tensor
        shard computing the down-projections (and `_queries`' own) over every
        token was 13% more work a device at DeepSeek-V3's shape under
        tensor=8. Where `place` is `SPREAD` they run on each shard's own
        tokens, a slice of a residual every shard holds whole, and the
        latents are gathered for the head-split up-projections."""
        compressed = constrain(self.kv_a_proj_with_mqa(constrain(x, place)) if kv_raw is None else kv_raw,
                               place)
        latent, rot = jnp.split(compressed, [self.kv_lora_rank], axis=-1)
        return constrain(self.kv_a_layernorm(latent), RESIDUAL), constrain(rot, RESIDUAL)

    def _rotated(self, q_rot, rot, positions, reach=None):
        """Rotate the query's and the latent's rope heads at `positions`.

        Returns the rotated pair and the angles, which the indexer rotates
        its own keys with. The decoupled rope head is shared by every query
        head, so it rotates with a head axis added and taken away again. A
        layer without `rotary` returns the heads as they are and no angles.
        """
        if not self.rotary:
            return q_rot, rot, None, None
        freqs_cos, freqs_sin = self._angles(positions, q_rot.dtype, reach)
        return (_rotate(self.rope_interleave, q_rot, freqs_cos, freqs_sin),
                _rotate(self.rope_interleave, rot[:, :, None, :], freqs_cos, freqs_sin)[:, :, 0, :],
                freqs_cos, freqs_sin)

    def _expand(self, latent, rot):
        """Latent and rope head into per-head keys and values."""
        batch, length = latent.shape[0], latent.shape[1]
        width = self.qk_nope_head_dim + self.v_head_dim
        kv = checkpoint_name(self.kv_b_proj(latent), Residual.KV_PROJ).reshape(
            batch, length, self.num_heads, width)
        nope, values = jnp.split(kv, [self.qk_nope_head_dim], axis=-1)
        rot = jnp.broadcast_to(
            rot[:, :, None, :], (batch, length, self.num_heads, self.qk_rope_head_dim))
        return jnp.concatenate([nope, rot], axis=-1), values

    @property
    def reads_context(self) -> bool:
        """Whether it projects keys and values of its own to read a context with (`context_keys`): a
        latent attention always does (`dew.nn.cross_attention.AttendsContext`)."""
        return True

    @nn.nowrap
    def context_heads(self) -> tuple[int, int, int]:
        """Its key heads' count and the widths of a key and a value head, as `context_keys` gives them:
        a key head for each query head, its no-position part and its rope head together."""
        return self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim, self.v_head_dim

    def context_query(self, x):
        """Its query heads over `x` `[B, S, E]` as it reads another sequence (`attend_context`): through
        its query latent as its own call projects them, YaRN's scale on them, their rope parts
        unrotated, a context having no positions to rotate by. What its output gate reads (`_output`):
        with `output_gate`, `x`; with `query_gate`, the gate's logits; else None."""
        queries, _, gate = self._queries(x, RESIDUAL)
        q_pass, q_rot = jnp.split(queries, [self.qk_nope_head_dim], axis=-1)
        return self._scaled_query(q_pass, q_rot), x if self.output_gate else gate

    def context_keys(self, context):
        """Its key and value heads over a context `[B, C, E]`: the context's normed latent expanded by
        its own projection, beside its decoupled rope head unrotated (`_expand`)."""
        return self._expand(*self._latents(context, RESIDUAL))

    def attend_context(self, query, gate, key, value, *, lengths, queries=None, segments=None,
                       max_segments=None, progress=None):
        """Its attention of `query` heads (`context_query`) over a context's `key` and `value` heads
        (`context_keys`), each row's first `lengths` keys real (none for a row without context, whose
        read its block leaves out) and, where given, each query reading its own document's keys alone
        (`queries` `[B, S]`, `segments` `[B, C]`), unmasked by causality, then its output gate and
        projection (`_output`); a latent attention anneals nothing over a run (`progress`)."""
        sow_context_logits(self, query, key, lengths, queries, segments)
        # A row without context reads its first slot, so its softmax stays finite (`CausalSelfAttention`).
        attention = scaled_dot_product_attention(
            query, key, value, dtype=self.dtype, precision=self.precision,
            force_fp32_for_softmax=self.force_fp32_for_softmax,
            key_value_seq_lengths=jnp.maximum(lengths, 1), segment_ids=queries, key_segment_ids=segments,
            max_segments=max_segments, context_named=True)
        return self._output(attention, gate)

    @nn.nowrap
    def context_flops(self, lengths, context_lengths) -> float:
        """Its read of a context's work over rows of `lengths` tokens reading `context_lengths`
        (`attend_context`): its projections' (`context_projection_flops`) and the attention between them."""
        return self.context_projection_flops(lengths, context_lengths) + cross_attention_flops(
            lengths, context_lengths, self.num_heads, self.qk_nope_head_dim + self.qk_rope_head_dim,
            self.v_head_dim)

    @nn.nowrap
    def context_projection_flops(self, lengths, context_lengths) -> float:
        """The part of its read of a context done by its own matrices: the query latent's, the output
        gate's and the output projection's over the rows of `lengths` tokens, the key latent's and its
        expansion's over the context's `context_lengths`; its own call's over its sequence alike
        (`model_flops`)."""
        query = self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim)
        if self.query_gate:
            query = self.num_heads * (self.qk_nope_head_dim + self.qk_rope_head_dim + self.v_head_dim)
        rows = (projection_flops(lengths, self.emb_features, query) if self.q_lora_rank is None else
                projection_flops(lengths, self.emb_features, self.q_lora_rank)
                + projection_flops(lengths, (2 if self.query_gate else 1) * self.q_lora_rank, query))
        rows += projection_flops(lengths, self.num_heads * self.v_head_dim, self.emb_features)
        if self.output_gate:
            rows += projection_flops(lengths, self.emb_features, self.num_heads * self.v_head_dim)
        return rows + projection_flops(context_lengths, self.emb_features,
                                       self.kv_lora_rank + self.qk_rope_head_dim) + projection_flops(
            context_lengths, self.kv_lora_rank, self.num_heads * (self.qk_nope_head_dim + self.v_head_dim))

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns its output projection's rows unchanged."""
        return (type(self).__call__ is MultiHeadLatentAttention.__call__
                and type(self)._attend is MultiHeadLatentAttention._attend
                and type(self)._output is MultiHeadLatentAttention._output)

    def _input_projections(self, x, place: LogicalAxes):
        """Run shared-input down/query/gate projections side by side when hooks are not overridden."""
        q_raw = kv_raw = g_raw = None
        if (type(self)._queries is MultiHeadLatentAttention._queries
                and type(self)._latents is MultiHeadLatentAttention._latents):
            can_gate = (self.output_gate and place == RESIDUAL
                        and type(self)._output is MultiHeadLatentAttention._output
                        and type(self)._attend is MultiHeadLatentAttention._attend)
            placed_x = constrain(x, place)
            if self.q_lora_rank is not None:
                joined = side_by_side_group((self.q_a_proj, self.kv_a_proj_with_mqa),
                                            (self.g_proj,) if can_gate else (), placed_x)
                if joined is not None:
                    q_raw, kv_raw = joined[id(self.q_a_proj)], joined[id(self.kv_a_proj_with_mqa)]
                    g_raw = joined.get(id(self.g_proj)) if can_gate else None
            elif place == RESIDUAL:
                extras = (self.kv_a_proj_with_mqa, *((self.g_proj,) if can_gate else ()))
                joined = side_by_side_group((self.q_proj,), extras, placed_x)
                if joined is not None:
                    q_raw = joined[id(self.q_proj)]
                    kv_raw = joined.get(id(self.kv_a_proj_with_mqa))
                    g_raw = joined.get(id(self.g_proj)) if can_gate else None
        queries, q_resid, gate = (self._queries(x, place) if q_raw is None
                                  else self._queries(x, place, q_raw=q_raw))
        gating = g_raw if g_raw is not None else (x if gate is None else gate)
        latent, rot = (self._latents(x, place) if kv_raw is None
                       else self._latents(x, place, kv_raw=kv_raw))
        return queries, q_resid, gating, latent, rot, g_raw is not None

    def _call_output(self, attention, gating, squares: RmsRead | None, gate_projected: bool):
        """Invoke `_output` without passing new keywords when subclasses override the two-arg signature."""
        if squares is None and not gate_projected:
            return self._output(attention, gating)
        if squares is None:
            return self._output(attention, gating, gate_projected=True)
        if not gate_projected:
            return self._output(attention, gating, squares=squares)
        return self._output(attention, gating, squares=squares, gate_projected=True)

    def _call_attend(self, query, key, value, gating, mask, implementation, *, causal: bool, bias,
                     unselected, documents, prologues, squares: RmsRead | None, gate_projected: bool):
        """Invoke `_attend` without passing new keywords when subclasses override its signature."""
        attend = functools.partial(
            self._attend, query, key, value, gating, mask, implementation, causal=causal, bias=bias,
            unselected=unselected, documents=documents, force_fp32_for_softmax=self.force_fp32_for_softmax,
            prologues=prologues)
        if squares is None and not gate_projected:
            return attend()
        if squares is None:
            return attend(gate_projected=True)
        if not gate_projected:
            return attend(squares=squares)
        return attend(squares=squares, gate_projected=True)

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, prediction_phase: PredictionPhase = "ordinary", *,
                 _squares: RmsRead | None = None):
        """Project, cache and attend through the latent shell with the kind's candidate selection."""
        batch, length, _ = x.shape
        self._check_call(call, batch, length)
        place = down_projection(x, (self.q_lora_rank or 0) + self.kv_lora_rank + self.qk_rope_head_dim)
        queries, q_resid, gating, latent, rot, gate_projected = self._input_projections(x, place)
        decode, attention_metadata = call.decode, call.metadata
        causal, mask, objective, unselected = self.causal, None, None, None
        implementation = chosen_attention()
        tokens = coordinates_of(attention_metadata, batch, length)
        # Each token's logical place (`Coordinates.places`); a cached call's default is its slot.
        positions, segment_ids = tokens.positions if decode else tokens.places(), tokens.segments
        valid = None if attention_metadata is None else attention_metadata.valid
        row_valid = jnp.ones((batch, length), bool) if valid is None else jnp.asarray(valid, bool)
        logical_positions = positions
        # The call's own rotary positions, where it states them, turn its rope heads (`_check_call`).
        rotary = (None if attention_metadata is None or attention_metadata.rotary_positions is None
                  else jnp.asarray(attention_metadata.rotary_positions))
        # jnp splits at indices where torch splits into sizes: one cut point,
        # since the widths add up exactly.
        q_pass, q_rot = jnp.split(queries, [self.qk_nope_head_dim], axis=-1)
        query_basis, own, prologues = None, False, None
        if decode:
            q_rot, key, value, mask, query_basis, own = self._decode_step(
                x, q_rot, rot, latent, q_resid, logical_positions if rotary is None else rotary, valid, call,
                prediction_phase)
            if self.sparse:
                unselected = self._empty_selection(mask[:, 0], row_valid)
            causal = False
        else:
            positions = jnp.arange(length) if positions is None else jnp.asarray(positions)
            # Under LongRoPE a packed document picks its factors by its own furthest place
            # (`document_reach`), so it rotates as it does alone.
            reach = (document_reach(segment_ids, valid, positions)
                     if isinstance(self.rope_scaling, LongRopeScaling) and segment_ids is not None else None)
            turned = positions if rotary is None else rotary
            q_rot, rot, freqs_cos, freqs_sin, prologues = self._placed(q_rot, rot, turned, reach)
            # Windows, chunks and groups count each document's real tokens from its first place
            # (`counted_places`); rotation reads the places as given.
            counted = (jnp.broadcast_to(positions, (batch, length)) if logical_positions is None
                       else counted_places(segment_ids, valid, logical_positions))
            visible, own = self._dense_visibility(attention_metadata, turned, counted, segment_ids, valid,
                                                  causal, batch, length)
            if visible is not None:
                mask, causal = visible, False
            elif segment_ids is not None:
                inside = document_mask(segment_ids)[:, None]
                mask = inside
                if causal:
                    mask = jnp.logical_and(
                        inside, causal_attention_mask(
                            jnp.arange(length), length))
                causal = False
            if self.indexed or self.index_shared:
                # The keys a query may attend before selection: the rows'
                # causal order (packed positions restart per document, so
                # they order nothing here) and the packed base when there
                # is one. The indexer selects among those, and the KL
                # measures over whatever the attention then uses.
                keep = None if mask is None else mask[:, 0]
                if causal:
                    rows = causal_attention_mask(jnp.arange(length), length)[:, 0]
                    keep = rows if keep is None else jnp.logical_and(keep, rows)
                if keep is None:
                    keep = jnp.ones((1, length, length), jnp.bool_)
                # Candidates carry every row even when all its keys are real; pooled indexers
                # gather row-specific slot lists from this visibility.
                keep = jnp.logical_and(keep, row_valid[:, None, :])
                index_keys = (self._rotated_index_keys(self._index_keys(x, row_valid), freqs_cos, freqs_sin)
                              if self.indexed else None)
                selection, index_scores = self._selection(
                    x, q_resid, index_keys, keep, freqs_cos, freqs_sin, call, row_valid,
                    slots=positions, prediction_phase=prediction_phase)
                if self.sparse:
                    if self._attends_sparsely(selection, length):
                        return self._call_output(
                            self._sparse_attention(q_pass, q_rot, latent, rot, selection, index_scores),
                            gating, _squares, gate_projected)
                    keep = selection_mask(selection, length)
                    mask, causal = keep[:, None], False
                    unselected = self._empty_selection(keep, row_valid)
                if (index_scores is not None and not self.is_initializing()
                        and self.is_mutable_collection(INDEXER_COLLECTION)):
                    objective = (index_scores, keep)
            key, value = self._expand(latent, rot)
        if valid is not None and not own:
            # A call's own pairwise mask or key runs replace its validity, as the shared core's do.
            queries_valid = jnp.asarray(valid, bool)[:, None, :, None]
            mask = queries_valid if mask is None else mask & queries_valid
            if not decode:
                mask = mask & jnp.asarray(valid, bool)[:, None, None, :]
        # A deferred rotation's query takes its YaRN scale in its prologue, after it (`_prologues`).
        query = self._scaled_query(q_pass, q_rot, scaled=prologues is None)
        if query_basis is not None:
            query = query_basis(query)
        if mask is not None and not decode:
            # Packed documents, row validity and the indexer's selection all
            # materialize a mask on the training path, so they take the xla
            # kernel, the way the standard mixer's own masks do. Decoding
            # runs no backward pass, so its cache mask keeps the fused path.
            implementation = kernel_for_materialized_mask(
                implementation, query, key, value=value, dtype=self.dtype, precision=self.precision,
                force_fp32_for_softmax=self.force_fp32_for_softmax)
        if objective is not None:
            self._sow_indexer_kl(*objective, query, key)
        bias = None if decode or attention_metadata is None else attention_metadata.position_bias
        if bias is not None:
            implementation = kernel_for_materialized_mask(
                implementation, query, key, value=value, dtype=self.dtype, precision=self.precision,
                force_fp32_for_softmax=self.force_fp32_for_softmax)
        # An unselected query of a packed document reads that document's keys alike (`_attend`).
        documents = None if unselected is None or segment_ids is None else (segment_ids, row_valid)
        return self._call_attend(query, key, value, gating, mask, implementation, causal=causal, bias=bias,
                                 unselected=unselected, documents=documents, prologues=prologues,
                                 squares=_squares, gate_projected=gate_projected)

    def _placed(self, q_rot, rot, positions, reach=None):
        """An uncached call's rope heads at `positions`, their angles and its prologues: the heads as given
        and the rotation left to the attention call's prologues where it defers it (`_defers`,
        `_prologues`), else rotated here (`_rotated`) and no prologues."""
        if not self._defers():
            return *self._rotated(q_rot, rot, positions, reach), None
        freqs_cos, freqs_sin = self._angles(positions, q_rot.dtype, reach)
        return q_rot, rot, freqs_cos, freqs_sin, self._prologues(freqs_cos, freqs_sin, q_rot.shape[1])

    def _defers(self) -> bool:
        """Whether an uncached call leaves its query's and keys' rope heads to the attention call's
        prologues (`_prologues`): a rotary layer whose rope heads rotate by halves (no interleave, whose
        deinterleave reshapes them), no indexer or selection reading them rotated, and no logits probe
        (`_qk_open`) reading the call's heads."""
        return (self.rotary and not self.rope_interleave and not (self.indexed or self.index_shared)
                and not self._qk_open())

    def _angles(self, positions, dtype, reach=None):
        """The rope heads' rotary cos and sin at `positions` (`_rotated`'s), in at least fp32 of `dtype`."""
        return rotary_freqs(positions, self.qk_rope_head_dim, self.rope_theta, rope_scaling=self.rope_scaling,
                            dtype=at_least_fp32(dtype), reach=reach)

    def _prologues(self, freqs_cos, freqs_sin, tokens: int):
        """The query's and keys' prologues (`rope.rotation_prologue`): each head's trailing rope channels
        rotated at its row's angles, its no-position channels passed through, as `_rotated` turns the
        query's rope heads and the latent's shared one before `_expand` broadcasts it; the query then times
        its YaRN scale in its dtype, as `_scaled_query` scales it after the rotation."""
        scale = self.query_scale
        return (rotation_prologue(freqs_cos, freqs_sin, tokens, span='trailing',
                                  after=scale if scale != 1.0 else None),
                rotation_prologue(freqs_cos, freqs_sin, tokens, span='trailing'))

    def _dense_visibility(self, metadata, positions, places, segment_ids, valid, causal: bool, batch: int,
                          length: int) -> tuple[jax.Array | None, bool]:
        """An uncached dense call's visibility `[B, 1, Q, K]` as the shared attention core resolves it
        (`call_visibility`, `dense_visibility`), None where its causality and documents alone give it, and
        whether the call's own pairwise mask or key runs replaced its causality, documents, groups and
        validity. `positions` are its tokens' rotary places, which a call's own visibility reads, and
        `places` their places counted over their documents' real tokens, which the window, the chunk and
        the groups read."""
        own = None if metadata is None else call_visibility(
            metadata, positions, batch=batch, queries=length, keys=length, key_places=places,
            sliding_window=self.sliding_window, groups=self._group_fields())
        groups = {name: jnp.asarray(getattr(metadata, name), jnp.int32) for name in self._group_fields()
                  if metadata is not None and getattr(metadata, name) is not None}
        window = self.sliding_window if causal or self.bidirectional_window else None
        if own is None and not (groups or window is not None or self.attention_chunk is not None):
            return None, False
        if own is not None:
            # The call's own visibility replaces the layer's, its keys' validity with it (`CallVisibility`);
            # its forks' runs reach each token's block's end, which is read whole past a window too.
            mask, runs, window, key_places = own.mask, own.runs, own.window, own.key_places
            causal, segment_ids, valid, places = False, None, own.valid, key_places
            groups = {name: held for name, held in groups.items()
                      if name == "block_groups" and metadata is not None and metadata.forks is not None}
        else:
            mask = runs = None
            key_places = places
        return dense_visibility(mask, segment_ids, causal, window, valid, runs, places, key_places, length,
                                length, self.attention_chunk, **groups), own is not None

    def _check_call(self, call: MixerCall, batch: int, length: int) -> None:
        metadata = call.metadata
        if metadata is not None and metadata.rotary_positions is not None and (
                jnp.ndim(metadata.rotary_positions) != 2):
            raise ValueError("MLA rotates each token at one position, [B, S] rotary positions, not "
                             "multi-axis ones")
        selecting = self.indexed or self.index_shared
        if selecting and (self.sliding_window is not None or self.attention_chunk is not None):
            raise ValueError("an indexed mla layer selects its candidates among every key before it; "
                             "a window or chunk narrows a dense layer's keys")
        own = call.given(self.reads)
        disallowed = [name for name in own if name != "forks"]
        if disallowed and selecting:
            raise ValueError(f"an indexed mla layer selects among each query's visible keys, and reads "
                             f"none of {', '.join(disallowed)}")
        # A cached call's keys are its cache's, whose validity it holds (`cached_validity`).
        uncached = [name for name in own if name in ("position_bias", "key_valid")]
        if uncached and call.decode:
            raise ValueError(f"an mla layer reads {', '.join(uncached)} on a dense layer's uncached call, "
                             "its keys the call's own")
        grouped = [name for name in self._group_fields()
                   if metadata is not None and getattr(metadata, name) is not None]
        if grouped and (selecting or call.decode):
            raise ValueError(f"an mla layer reads {', '.join(grouped)} whole on a dense layer's uncached "
                             "call")
        if call.decode and self.attention_chunk is not None and metadata is not None and (
                coordinates_of(metadata, batch, length).positions is not None):
            raise ValueError("a chunked mla layer decodes at its cache's slots, so it takes no places of "
                             "the call's own")

    def _group_fields(self) -> tuple[str, ...]:
        """The `AttentionMetadata` group fields the layer reads whole (`group_fields`)."""
        return group_fields(self.causal, images=self.bidirectional_images, blocks=self.bidirectional_blocks)

    def _index_keys(self, x, valid):
        return self.indexer.keys(x)

    def _rotated_index_keys(self, keys, freqs_cos, freqs_sin):
        return self.indexer.rotated_keys(keys, freqs_cos, freqs_sin)

    def _selection(self, x, q_resid, index_keys, keep, freqs_cos, freqs_sin, call, row_valid, *,
                    slots: jax.Array, committed=None, prediction_phase: PredictionPhase = "ordinary"):
        """Select candidates and retain the lightning scores for its optional training objective."""
        scores = (self.indexer.scores(x, q_resid, index_keys, freqs_cos, freqs_sin)
                  if self.indexed else None)
        return (self._select(scores, keep, call.kv_store) if self.sparse else None), scores

    def _empty_selection(self, selected, row_valid) -> jax.Array | None:
        return None

    def _decode_step(self, x, q_rot, rot, latent, q_resid, logical_positions, valid, call,
                      prediction_phase: PredictionPhase):
        """One decode step's rotated query heads, its keys and values with the
        cache's joined, the mask over them, what puts the scaled query in the
        basis the cached keys are in (None for none), and whether the call's own
        pairwise mask or key runs gave the mask (`_cached_visibility`), which then
        replaces its queries' validity: the expanded keys and the
        indexer's selection under the sparse layout, or the latents expanded
        after the append under the dense one. `kv_cache`, the cache's layout,
        stores either form paged or quantized."""
        # The cache hands out the slots first, because the rope heads
        # rotate at absolute positions: the queries at this step's slots
        # and the appended latents at theirs, while the cached ones keep
        # the angles of the slots they were written at.
        if self.sparse:
            # Each row's count before the call's tokens join it, none where the call opens the cache.
            committed = self.get_variable("cache", CURSOR)
            row_valid = jnp.ones(x.shape[:2], bool) if valid is None else jnp.asarray(valid, bool)
            # The projection's one interceptor/dropout draw; only the decoupled rope channels change once
            # the cache supplies their slots.
            key, value = self._expand(latent, rot)
            index_keys = self._index_keys(x, row_valid) if self.indexed else None
            positions, append, basis = open_latent_cache(self, self._kv_spec(x.shape[0]),
                                                         self._index_spec(x.shape[0]), key, valid=valid)
            q_rot, rot, freqs_cos, freqs_sin = self._rotated(
                q_rot, rot,
                positions if logical_positions is None else logical_positions)
            if self.rotary:
                key = key.at[..., self.qk_nope_head_dim:].set(rot[:, :, None, :])
            if index_keys is not None:
                index_keys = self._rotated_index_keys(index_keys, freqs_cos, freqs_sin)
            key, value, index_full = append(key, value, index_keys)
            own = self._cached_visibility(call.metadata, positions if logical_positions is None
                                          else logical_positions, x.shape[:2], key.shape[1], positions)
            keep = (self._visible(positions, key.shape[1]) if own is None else own)[:, 0]
            selection, _ = self._selection(
                x, q_resid, index_full, keep, freqs_cos, freqs_sin, call, row_valid, slots=positions,
                committed=committed, prediction_phase=prediction_phase)
            mask = selection_mask(selection, key.shape[1])[:, None]
            query_basis = basis.query
        else:
            # The latent and its rotary part, one head each, as the attention cache's keys and values,
            # the latents read back in their own basis, which the expansion reads.
            positions, append = open_kv_cache(self, self._kv_spec(x.shape[0]), latent[:, :, None],
                                              valid=valid)
            q_rot, rot, _, _ = self._rotated(
                q_rot, rot,
                positions if logical_positions is None else logical_positions)
            # The slots the call reaches alone: each latent read is expanded to its heads' keys and values.
            latent, rot = append(latent[:, :, None], rot[:, :, None], cut=True)
            latent, rot = append.store.plain(latent)[:, :, 0], rot[:, :, 0]
            key, value = self._expand(latent, rot)
            own = self._cached_visibility(call.metadata, positions if logical_positions is None
                                          else logical_positions, x.shape[:2], key.shape[1], positions)
            mask = self._visible(positions, key.shape[1]) if own is None else own
            query_basis = None
        return q_rot, key, value, mask, query_basis, own is not None

    def _cached_visibility(self, metadata, turned, shape: tuple[int, int], total: int,
                           written) -> jax.Array | None:
        """A dense layer's cached call's own visibility `[B, 1, T, total]` over the cache's `total` slots
        (`call_visibility`, `visibility_mask`), None where it states none: its pairwise mask or key runs,
        its forks' each token's cache and ancestors after the call's first slot (`written` `[B, T]`, each
        token's slot), every cached key before it (a layer's cache reads a row's keys together,
        `packed_cache_refusal`), over the slots that hold a token, each key at its slot unless the call
        places it (`attention_key_positions`), each query at its rotary position `turned`, which the window
        and the chunk read."""
        if metadata is None:
            return None
        batch, length = shape
        turned = jnp.broadcast_to(turned, shape)
        slots = jnp.broadcast_to(jnp.arange(total), (batch, total))
        written = jnp.asarray(written, jnp.int32).reshape(batch, length)
        first = jnp.min(jnp.where(written >= 0, written, total), axis=-1)
        # Its groups too, as the dense call's: a forked call's runs reach each token's block's end
        # (`fork_runs`), so a document continuing a kept part reads its own block whole.
        own = call_visibility(metadata, turned, batch=batch, queries=length, keys=total, key_places=slots,
                              sliding_window=self.sliding_window, cached=True,
                              anchor=(first, jnp.zeros_like(first)), groups=self._group_fields())
        if own is None:
            return None
        # The runs index the cache's slots; the queries' and keys' places count a window and a chunk.
        return visibility_mask(length, total, causal=False, sliding_window=own.window, mask=own.mask,
                               key_valid=cached_validity(self, total), key_runs=own.runs,
                               places=(turned, own.key_places), chunk=self.attention_chunk)

    def _visible(self, slots, total: int):
        """`[B, 1, T, total]`: which of the cache's `total` slots each query at `slots` sees, those up
        to its own slot that hold a token, within its window and chunk counted over the cache's
        slots, which hold each row's real tokens in order."""
        seen = causal_attention_mask(slots, total, self.sliding_window,
                                     key_valid=cached_validity(self, total))
        if self.attention_chunk is None:
            return seen
        slots = jnp.asarray(slots)
        return seen & chunk_mask(slots, jnp.broadcast_to(jnp.arange(total), (slots.shape[0], total)),
                                 self.attention_chunk)

    def _attend(self, query, key, value, gating, mask, implementation, *, causal: bool = False, bias=None,
                unselected=None, documents=None, force_fp32_for_softmax: bool = True, prologues=None,
                squares: RmsRead | None = None, gate_projected: bool = False):
        """The attention over `key` and `value` and its output projection, sowing the per-head
        maxima QK-Clip reads where a caller opened the collection. A query `unselected` marks reads
        every key alike, the mean of the values, as a selection that chose nothing does in the
        reference: in a row of packed `documents` (its segment ids and validity), its own document's
        keys (`dew.nn.documents.document_means`), as the document alone reads its row's. And
        `force_fp32_for_softmax` is a k-pool attention's own policy; a latent attention's kind refuses
        any but the default (`latent_refusals`). `prologues`, the query's and keys' (`_prologues`), reach the
        attention call, which takes them on its every route."""
        query_prologue, key_prologue = (None, None) if prologues is None else prologues
        # The per-head maxima the QK-Clip reads, with the nope width the
        # clip needs to split the latent projections: computed only when a
        # caller opened the collection. Under a sparse selection the mask
        # holds the selected keys, so the maximum is over those.
        if self._qk_open():
            # Beside a context this call read through the same projections first (`attend_context`).
            found = with_context_logits(self, max_attention_logits(query, key, causal=causal, mask=mask,
                                                                   bias=bias))
            self.sow(QK, "max_logits", found)
            self.sow(QK, "qk_nope", jnp.asarray(self.qk_nope_head_dim))
        attention = scaled_dot_product_attention(
            query, key, value, dtype=self.dtype, precision=self.precision,
            force_fp32_for_softmax=force_fp32_for_softmax,
            implementation=implementation, causal=causal, mask=mask, bias=bias, query_prologue=query_prologue,
            key_prologue=key_prologue)
        if unselected is not None:
            uniform = (jnp.mean(widened(value), axis=1, keepdims=True)
                       if documents is None else document_means(value, *documents)).astype(attention.dtype)
            attention = jnp.where(unselected, uniform, attention)
        return self._call_output(attention, gating, squares, gate_projected)

    def _qk_open(self) -> bool:
        return not self.is_initializing() and self.is_mutable_collection(QK)

    def _attends_sparsely(self, selection, total: int) -> bool:
        """Whether a whole-sequence pass runs `sparse_latent_attention`: when the
        selection is narrower than the keys. An open `qk` collection keeps the
        masked kernel for its dense maxima, and so does a `kv_b_proj` that is not
        linear in its input (`nonlinear_input`), since the absorbed path applies it
        to the identity, not to the latents.
        """
        return (selection.shape[-1] < total and not self._qk_open()
                and not self.nonlinear_input("kv_b_proj"))

    def _scaled_query(self, q_pass, q_rot, scaled: bool = True):
        """The whole query with YaRN's mscale on it, as every kernel reads it; without `scaled`, the scale
        left to the query's prologue, which takes it after the rotation (`_prologues`)."""
        query = jnp.concatenate([q_pass, q_rot], axis=-1)
        scale = self.query_scale
        return query * scale if scale != 1.0 and scaled else query

    def _sow_indexer_kl(self, index_scores, index_keep, query, key):
        """The indexer's objective, per query, over the keys the attention
        itself attends: dense attention's causal set in the warm-up, the
        selected set under the top-k. The kernel scales the (yarn-prescaled)
        query by the head width, so the target does."""
        self.sow(INDEXER_COLLECTION, "kl", indexer_kl(
            index_scores, query, key, index_keep,
            1.0 / math.sqrt(self.qk_nope_head_dim + self.qk_rope_head_dim)))

    def _sparse_attention(self, q_pass, q_rot, latent, rot, selection, index_scores):
        """Attend the selection in the latent space (`sparse_latent_attention`):
        the heads' context, `[B, S, H, v_head_dim]`.

        `kv_b_proj` applied to the identity is its matrix as the layer
        computes it, dtype policy and any interceptor linear in its input
        (a LoRA adapter without dropout in this call, a rule that quantizes
        the weights alone) included, so the absorbed weights are the ones the
        expanded path multiplies by (`_attends_sparsely`). The indexer's objective, when open, still reads the
        expanded keys over the selection mask.
        """
        heads, nope = self.num_heads, self.qk_nope_head_dim
        matrix = self.kv_b_proj(jnp.eye(self.kv_lora_rank, dtype=latent.dtype)).reshape(
            self.kv_lora_rank, heads, nope + self.v_head_dim)
        key_weight, value_weight = jnp.split(matrix, [nope], axis=-1)
        scale = self.query_scale
        if (index_scores is not None and not self.is_initializing()
                and self.is_mutable_collection(INDEXER_COLLECTION)):
            key, _ = self._expand(latent, rot)
            self._sow_indexer_kl(index_scores, selection_mask(selection, latent.shape[1]),
                                 self._scaled_query(q_pass, q_rot), key)
        return sparse_latent_attention(
            q_pass * scale if scale != 1.0 else q_pass,
            q_rot * scale if scale != 1.0 else q_rot,
            latent, rot, key_weight, value_weight, selection,
            scale=1.0 / math.sqrt(nope + self.qk_rope_head_dim), precision=self.precision)

    def _output(self, attention, gating, *, squares: RmsRead | None = None, gate_projected: bool = False):
        """o_proj over the heads' context, gated where it has a gate: by `sigmoid(g_proj(gating))`, the
        layer's input's, under `output_gate`; by `gating`'s own sigmoid, the gate's logits, under
        `query_gate`, in at least float32 and rounded once (modeling_axk2.py:670)."""
        batch, length = attention.shape[:2]
        context = checkpoint_name(attention, Residual.CONTEXT).reshape(
            batch, length, self.num_heads * self.v_head_dim
        )
        if self.query_gate:
            wide = at_least_fp32(context.dtype)
            context = (context.astype(wide) * logistic(gating.astype(wide))).astype(context.dtype)
        elif self.output_gate:
            context = context * logistic(gating if gate_projected else self.g_proj(gating))
        return projected_output(self.o_proj, context, Residual.O_PROJ, squares)


def latent_refusals(ctx: MixerContext) -> Mapping[str, object]:
    """What a latent attention does not run of its layer's context: the
    attention policies it is asked (`MixerContext.policies`), the standard
    attention's value norm, keys as values, score scale and partial rotation;
    a dense layer takes its window and chunk. Its cache takes the layer's layout (`kv_cache`), paged or
    quantized, over its latents or its expanded keys."""
    return {
        **ctx.policies(),
        "v_norm": ctx.v_norm,
        "k_eq_v": ctx.k_eq_v,
        "attention_scale": ctx.attention_scale,
        "partial_rotary_factor": ctx.partial_rotary_factor,
    }


@dataclasses.dataclass(frozen=True)
class MLAMixer(MixerBase):
    """The `mla` kind: DeepSeek's latent attention under the reference's names.

    `mixer={"name": "mla", "fields": {...}}` takes a DeepSeek config.json's fields, so
    translation renames nothing. The rope base and its scaling are the layer's
    (`MixerContext.rope_theta` and `rope_scaling`, the model's or its kind's). The context's GQA
    geometry and `qk_norm` are not read (the latent norms are always present).
    A `kv_shared` layer is GLM's IndexShare layer, which shares its provider's
    selection and so needs the kind to select. Dials this cannot honour (a
    values norm, a window, an attention scale, a partial rotary) are refused.
    """

    residuals = ATTENTION_CONTEXT_RESIDUALS
    # Dense and indexed layers alike read each token's ancestors' keys and its own (`call_visibility`).
    reads_forks = True
    reads_phase = True
    works_by_slot = True

    q_lora_rank: int | None = None
    kv_lora_rank: int = 512
    qk_nope_head_dim: int = 128
    qk_rope_head_dim: int = 64
    v_head_dim: int = 128
    rope_interleave: bool = True
    index_topk: int | None = None
    index_n_heads: int | None = None
    index_head_dim: int | None = None
    index_rope_interleave: bool = False
    mla_use_nope: bool = False
    mla_use_output_gate: bool = False
    attn_gate_fused: bool = False
    """A.X-K2's fused query and output gate (`MultiHeadLatentAttention.query_gate`), by its config's name."""
    bidirectional_blocks: bool = False
    """A causal dense layer reads each block of a call's `block_groups` whole (the standard kind's flag)."""
    bidirectional_images: bool = False
    """A causal dense layer reads each image of a call's `image_groups` whole."""
    latent_scale_offset: bool | None = None
    latent_scale_after_cast: bool | None = None
    """The latent norms' rounding where it is not the layer's own (`MixerContext.scale_offset`,
    `scale_after_cast`): DeepSeek V3's latents normed by Llama's RMSNorm beside a block of another's
    (OLMo 2's scale-first norms); None follows the layer's."""

    @property
    def indexed(self) -> bool:
        """Whether the layer carries the indexer, selecting or not."""
        return self.index_n_heads is not None

    @property
    def indexed_mixers(self) -> tuple["IndexedMixer", ...]:
        return (self,) if self.indexed else ()

    @property
    def reads_blocks(self) -> bool:
        return self.bidirectional_blocks

    @property
    def sparse(self) -> bool:
        """Whether the indexer selects the keys each query attends."""
        return self.index_topk is not None

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        ctx.refuse("mla", latent_refusals(ctx),
                   "the latent attention scales by its head dims and the yarn mscale, rotates its rope head "
                   "whole, attends the whole sequence with an fp32 softmax and norms its latents, not its "
                   "values")
        if ctx.kv_shared and not self.sparse:
            raise ValueError(
                "a sharing mla layer attends the selection of an earlier "
                "layer's indexer, so the kind has to select: index_topk, "
                "index_n_heads and index_head_dim have to be set")
        return functools.partial(
            MultiHeadLatentAttention,
            emb_features=ctx.emb_features,
            num_heads=ctx.num_heads,
            max_seq_len=ctx.max_seq_len,
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            causal=ctx.causal,
            rope_theta=ctx.rope_theta,
            rope_interleave=self.rope_interleave,
            rope_scaling=ctx.rope_scaling,
            scale_offset=ctx.scale_offset if self.latent_scale_offset is None else self.latent_scale_offset,
            scale_after_cast=(ctx.scale_after_cast if self.latent_scale_after_cast is None
                              else self.latent_scale_after_cast),
            attention_bias=ctx.attention_bias,
            index_topk=None if ctx.kv_shared else self.index_topk,
            index_n_heads=None if ctx.kv_shared else self.index_n_heads,
            index_head_dim=None if ctx.kv_shared else self.index_head_dim,
            index_rope_interleave=self.index_rope_interleave,
            index_shared=ctx.kv_shared,
            sliding_window=ctx.sliding_window,
            bidirectional_window=ctx.bidirectional_window,
            attention_chunk=ctx.attention_chunk,
            bidirectional_blocks=self.bidirectional_blocks,
            bidirectional_images=self.bidirectional_images,
            kv_store_key=ctx.kv_store_key,
            dtype=ctx.dtype,
            precision=ctx.precision,
            rotary=not self.mla_use_nope,
            output_gate=self.mla_use_output_gate,
            query_gate=self.attn_gate_fused,
            kv_cache=ctx.kv_cache)
