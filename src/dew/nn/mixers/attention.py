"""Grouped-query causal attention as a mixer kind.

The `attention` value builds this module: grouped-query projections, rotary
positions, q/k norms and a fixed-size KV cache.
"""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn
from jax.ad_checkpoint import checkpoint_name
from jax.typing import DTypeLike

from dew.batch import Coordinates
from dew.nn.activations import GATE_ACTIVATIONS, logistic
from dew.nn.attention import (
    AttentionImpl,
    attention_case,
    chosen_attention,
    dense_bias,
    dispatched_route,
    mask_kernel,
    reference_only,
    scaled_dot_product_attention,
)
from dew.nn.attention_kernels import ATTENTION
from dew.nn.attention_masks import (
    alibi_bias,
    causal_attention_mask,
    chunk_mask,
    key_spans,
    max_attention_logits,
    repeat_kv_heads,
    visibility_mask,
)
from dew.nn.attention_terms import (
    QKClip,
    RelativeBias,
    RelativeTerms,
    clipped,
    log_ratio_scale,
    relative_logits,
)
from dew.nn.blocks import normal_kernel
from dew.nn.cross_attention import sow_context_logits, with_context_logits
from dew.nn.dense import Dense
from dew.nn.dex import DEX_COLLECTION, DexStart, LayerDex, annealed, differential
from dew.nn.documents import CrossDocuments
from dew.nn.flops import attention_flops, cross_attention_flops, projection_flops
from dew.nn.inputs import (
    PLAIN_CALL,
    Admitted,
    AttentionMetadata,
    MixerCall,
    coordinates_of,
    counted_places,
    document_reach,
    fork_runs,
    fork_slots,
    intersected_runs,
)
from dew.nn.inspection import QK
from dew.nn.joined import members_apart, side_by_side
from dew.nn.kernels import generation
from dew.nn.kernels.generation import Route
from dew.nn.kernels.selection import select
from dew.nn.kernels.templates import band
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.kv_cache import (
    CURSOR,
    DOCUMENTS,
    TABLE,
    Append,
    CacheSpec,
    KVCache,
    KVSpec,
    KVStore,
    Opened,
    PagedKernel,
    cache_variables,
    cached_validity,
    compute_dtype,
    cursor,
    filled_slots,
    kept,
    mixed_counts,
    mixed_positions,
    open_kv_cache,
    rotated,
    written_as,
)
from dew.nn.local_attention import local_attention
from dew.nn.mixer_base import MixerBase, MixerContext
from dew.nn.ngpt import NGPT, gain
from dew.nn.norms import RMSNorm
from dew.nn.precision import at_least_fp32, float32_dot_general, l2norm, rounded_to, scaled
from dew.nn.protocols import ProjectionGroup
from dew.nn.qsa import QSA, QSAIndexer, qsa_selection
from dew.nn.residuals import QKV_RESIDUALS, Residual
from dew.nn.rope import LongRopeScaling, axis_halves, axis_tables, rotary_freqs, rotate, rotation_prologue
from dew.nn.sharding import HEADS, KV_HEADS, LogicalAxes, constrain, declared
from dew.nn.short_conv_site import ShortConvs, ShortConvSite
from dew.nn.value_experts import RoutedValues
from dew.nn.visibility import windowed


def temperature_scale(positions, floor_scale: float, attn_scale: float, *, dtype: DTypeLike):
    """Llama 4's query multiplier at each absolute position (arXiv 2501.19399),
    `log1p(floor((p + 1) / floor_scale)) * attn_scale + 1` in `dtype`, so the
    first `floor_scale` positions scale by 1."""
    positions = jnp.asarray(positions, dtype)
    return jnp.log1p(jnp.floor((positions + 1.0) / floor_scale)) * attn_scale + 1.0


def gated(attention: jax.Array, gate: jax.Array, activation: str) -> jax.Array:
    """The attended values times their gate's activation in their dtype: the sigmoid of its gate, as the
    reference multiplies before its projection (modeling_qwen3_5.py:701, modeling_qwen4_exp.py:836 the
    same), or K2 Horizon's SiLU or softplus at beta log 2 (modeling_k2_horizon.py:500-506 at cca48b66)."""
    return attention * GATE_ACTIVATIONS[activation](gate).astype(attention.dtype)


@functools.cache
def _gate_of(activation: str) -> Callable:
    """`gated` under `activation` as an output hook's function (`CausalSelfAttention._gate_hook`), one an
    activation, so a call's hooks compare equal where their arithmetic is one."""
    def gate_hooked(output, gate):
        return gated(output, gate, activation)
    return gate_hooked


def exclusive_self_attention(attention: jax.Array, value: jax.Array) -> jax.Array:
    """Remove each head's component along its token's own value vector.

    Exclusive self attention (arXiv 2603.09078) as lm-engine implements it
    (`SoftmaxAttention._compute_xsa_output`, softmax_attention/module.py at
    45b6b57b): `y - (<y, v> / <v, v>) v` per token and query head, in fp32
    at least, with the key/value head repeated over its query group. `attention` is
    `[B, S, heads, D]`, `value` `[B, S, kv_heads, D]`.

    lm-engine divides by `<v, v>` with no guard, so a zero value vector
    (padding under a values norm, or a zero-initialised projection) is NaN
    there; here it leaves the output unchanged, which is the limit of the
    projection onto a vanishing direction's span being empty.
    """
    dtype = at_least_fp32(jnp.result_type(attention, value))
    value = repeat_kv_heads(value.astype(dtype), attention.shape[-2])
    work = attention.astype(dtype)
    norm = jnp.sum(value * value, axis=-1, keepdims=True)
    along = jnp.sum(work * value, axis=-1, keepdims=True) / jnp.where(norm > 0, norm, 1)
    return (work - jnp.where(norm > 0, along, 0) * value).astype(attention.dtype)


def held_reads(index: jax.Array, positions: jax.Array) -> jax.Array:
    """The keys each row's decode query reads from a paged cache: the row's
    filled slots `index` `[rows]`, or one where its query is padding
    (`positions` -1), as the dense path's per-row key count reads. A freed
    row keeps its last request's count until the next one is admitted, and
    the paged kernel reads every key under it: on an A100 at 128 slots and
    32 requests a second, with 40 to 50 rows decoding, that was 5.1 ms of
    attention a step against cuDNN's 2.0 over the dense cache."""
    return jnp.where(jnp.asarray(positions) >= 0, index, 1)


def mixed_attention_refusal(ctx: MixerContext, *, alibi: bool) -> str | None:
    """Why attention over `ctx` cannot run a serving step's mixed call
    (`dew.nn.inputs.Admitted`), or None: it reads a cache, dense or one page
    pool, whole and causal, and nothing a row carries besides."""
    layout = ctx.kv_cache
    refusals = {
        "a page pool split into groups": layout.page_size is not None and layout.groups != 1,
        "an attention chunk": ctx.attention_chunk is not None,
        "ALiBi": alibi,
        "keys shared from another layer": ctx.kv_shared,
        "bidirectional attention": not ctx.causal,
    }
    named = [reason for reason, refused in refusals.items() if refused]
    return None if not named else ", ".join(named)


class _Groups(NamedTuple):
    """The keys' block and image groups a layer reads, `[B, keys]` each, None where it reads none or the
    call carries none (`CausalSelfAttention._key_groups`), as `scaled_dot_product_attention` takes them."""

    block_groups: jax.Array | None = None
    image_groups: jax.Array | None = None


def group_fields(causal: bool, *, images: bool, blocks: bool) -> tuple[str, ...]:
    """The `AttentionMetadata` fields of groups a causal layer reads whole: `image_groups` where it reads
    images whole, `block_groups` where it reads blocks whole; a non-causal one reads none, since it sees
    its whole row already."""
    return tuple(name for name, reads in (("image_groups", images), ("block_groups", blocks))
                 if reads and causal)


class CallVisibility(NamedTuple):
    """A call's own visibility over its keys (`call_visibility`), which replaces a layer's causality,
    documents, groups and validity: its mask `[B, 1, queries, keys]`, its key runs `[B, queries, R, 2]`
    (the template's spans), the window the runs are read under, the places its keys are read at, a cached
    call's queries' places (None: the call's own tokens, read at `key_places`),
    and its keys' validity `[B, keys]` (`AttentionMetadata.key_valid`)."""

    mask: jax.Array | None
    runs: jax.Array | None
    window: int | None
    key_places: jax.Array
    query_places: jax.Array | None = None
    valid: jax.Array | None = None


def call_visibility(metadata: AttentionMetadata, rotary_positions, *, batch: int, queries: int, keys: int,
                    key_places, sliding_window: int | None, cached: bool = False,
                    anchor: tuple[jax.Array, jax.Array] | None = None,
                    groups: tuple[str, ...] = ()) -> CallVisibility | None:
    """A call's own visibility, None where it states none: its pairwise mask
    (`AttentionMetadata.pairwise_mask`), a windowed layer keeping each query to the keys within its
    window of the query's rotary position where the call gives the keys' positions; its key runs
    (`AttentionMetadata.key_runs`), a windowed layer windowing each run over the key positions the call
    gives, its queries read at them too where they are its own tokens, or a cached call's at its rotary
    positions through a mask; and its forks' runs (`dew.nn.inputs.fork_runs`): each token its ancestors'
    keys and its own, a cached call's after the row's cache at `anchor` (`fork_anchor`), a token of a group
    the layer reads both ways (`groups`) its group whole. A query reads a
    key where every one of them it states lets it. An uncached call's forks window their runs over the
    tokens' places, which their positions give; a cached call's over the key positions it gives, which a
    windowed layer's cached keys need, held at their slots. `key_places` are where the keys are read
    otherwise."""
    forked = fork_runs(metadata, batch, queries, anchor if cached else None, groups)
    if metadata.pairwise_mask is None and metadata.key_runs is None and forked is None:
        # A validity alone hides its keys from the layer's own visibility (`_masking`), no call's.
        return None
    key_positions, valid = metadata.key_positions, metadata.key_valid
    if key_positions is not None and key_positions.shape != (batch, keys):
        raise ValueError("attention_key_positions must be [B, keys]")
    if valid is not None and (jnp.shape(valid) != (batch, keys) or jnp.asarray(valid).dtype != jnp.bool_):
        raise ValueError("attention_key_valid must be boolean [B, keys]")
    if forked is not None and cached and sliding_window is not None and key_positions is None:
        # A windowed layer reads its cached keys at their places, which forks derive (`fork_key_places`).
        assert anchor is not None, "a cached call over forks follows its row's cache"
        key_positions = fork_key_places(metadata, rotary_positions, anchor[0], batch, queries, keys)
    # A cached call's queries are not its keys: they are read at their rotary positions.
    query_places = jnp.broadcast_to(jnp.asarray(rotary_positions), (batch, queries)) if cached else None
    runs = None
    if metadata.key_runs is not None:
        runs = jnp.asarray(metadata.key_runs)
        if runs.ndim != 4 or runs.shape[:2] != (batch, queries) or runs.shape[-1] != 2:
            raise ValueError("attention_key_runs must be [B, queries, R, 2]")
    if forked is not None:
        runs = forked if runs is None else intersected_runs(forked, runs)
        if not cached and metadata.valid is not None:
            # An uncached call's keys are its tokens: its forks read its real ones alone.
            real = jnp.asarray(metadata.valid, bool)
            valid = real if valid is None else real & jnp.asarray(valid, bool)
    if metadata.pairwise_mask is not None:
        pairwise = jnp.asarray(metadata.pairwise_mask)
        if pairwise.shape != (batch, queries, keys) or pairwise.dtype != jnp.bool_:
            raise ValueError("attention_pairwise_mask must be boolean [B, queries, keys]")
        mask = pairwise[:, None] if valid is None else (pairwise & valid[:, None, :])[:, None]
        if key_positions is not None and sliding_window is not None:
            query_positions = jnp.broadcast_to(jnp.asarray(rotary_positions), (batch, queries))
            mask = mask & windowed(query_positions[:, :, None], key_positions[:, None, :], sliding_window,
                                   causal=False)[:, None]
        if forked is not None:
            # The forks' runs narrow the mask: a key is read where both let it, an uncached windowed
            # layer's within the window of the tokens' places.
            mask = mask & visibility_mask(queries, keys, causal=False, sliding_window=None, key_runs=runs)
            if key_positions is None and not cached and sliding_window is not None:
                query_positions = jnp.broadcast_to(jnp.asarray(rotary_positions), (batch, queries))
                places = jnp.broadcast_to(jnp.asarray(key_places), (batch, keys))
                mask = mask & windowed(query_positions[:, :, None], places[:, None, :], sliding_window,
                                       causal=False)[:, None]
        return CallVisibility(mask, None, None, key_places if key_positions is None else key_positions,
                              query_places)
    window = sliding_window if key_positions is not None or (forked is not None and not cached) else None
    key_places = key_places if key_positions is None else key_positions
    return CallVisibility(None, runs, window, key_places, query_places, valid)


def fork_key_places(metadata: AttentionMetadata, rotary_positions, first: jax.Array, batch: int,
                    queries: int, keys: int) -> jax.Array:
    """Each cache slot's place `[B, keys]` in a cached call over forks, as a windowed layer reads its keys:
    the call's real tokens at the slots the cache stores them from `first` (`fork_anchor`), each at its
    rotary position, and the row's cached tokens before them counted back from the place of the call's
    roots, the least of its tokens' (the cache's last document continuing into them, one token a place)."""
    positions = jnp.broadcast_to(jnp.asarray(rotary_positions, jnp.int32), (batch, queries))
    written = fork_slots(metadata, batch, queries, first)
    real = written >= 0
    slots = jnp.arange(keys, dtype=jnp.int32)[None, :]
    root = jnp.min(jnp.where(real, positions, jnp.iinfo(jnp.int32).max), axis=-1, keepdims=True)
    rows = jnp.arange(batch)[:, None]
    cached = root - first[:, None] + slots
    held = cached.at[rows, jnp.where(real, written, keys)].set(positions, mode="drop")
    return held.astype(jnp.int32)


def fork_anchor(written: jax.Array, documents: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Where a cached call's forks follow its row's cache (`fork_runs`'s `anchor`), `(first, start)` `[B]`
    each: the slot its first token is stored at (`written` `[B, S]`, each token's slot, -1 for padding),
    and the first slot of the row's cached document that the call continues, by the cache's numbering
    (`documents` `[B, keys]`, `dew.nn.kv_cache.DOCUMENTS`), so a packed prompt's earlier documents stay
    unread, as a cached call reads its own document alone (`_cached_call`)."""
    keys = documents.shape[-1]
    written = jnp.asarray(written, jnp.int32)
    first = jnp.min(jnp.where(written >= 0, written, keys), axis=-1)
    slots = jnp.arange(keys, dtype=jnp.int32)[None, :]
    before = slots < first[:, None]
    # The row's last cached document, which the call's first continues (`Append.documents`).
    continued = jnp.max(jnp.where(before, documents, 0), axis=-1, keepdims=True)
    start = jnp.min(jnp.where(before & (documents == continued) & (continued > 0), slots, first[:, None]),
                    axis=-1)
    return first, start


def dense_visibility(mask, documents, causal: bool, window: int | None, valid, runs, places, key_places,
                     queries: int, keys: int, chunk: int | None, *, block_groups=None,
                     image_groups=None, query_slots=None) -> jax.Array:
    """The `[B, 1, queries, keys]` mask of a call's visibility as a kernel reads it: `mask` with its
    documents, causality, window, block and image groups, key validity `valid` and key runs folded in
    (`visibility_mask`, the window counting real tokens where validity is given, or a runs call's from its
    queries' `places` over its keys'),
    joined with the layer's chunks of `chunk` places, each query and key in the chunk of its counted place
    (`places`, `key_places`), never its cache slot."""
    counted = (places, key_places) if runs is not None else None if valid is None else places
    seen = visibility_mask(queries, keys, causal, window, mask, documents, block_groups=block_groups,
                           image_groups=image_groups, key_valid=valid, key_runs=runs, places=counted,
                           query_slots=query_slots)
    return seen if chunk is None else seen & chunk_mask(places, key_places, chunk)


def _own_groups(groups: _Groups, metadata: AttentionMetadata | None, anchor, batch: int, length: int,
                decode: bool) -> tuple[_Groups, jax.Array | None]:
    """The groups a call of its own visibility reads past its window, and its queries' slots: its blocks read
    whole within its runs (the spans' `_whole_blocks`); a cached call's over the cache's keys, from the slots
    its queries are stored at (`fork_slots`), known for a call over forks alone, else none."""
    slots = None if anchor is None else fork_slots(metadata, batch, length, anchor[0])
    kept = _Groups(block_groups=groups.block_groups) if not decode or slots is not None else _Groups()
    return kept, slots


def _decode_reads(positions: jax.Array) -> jax.Array:
    """The keys each decode row reads `[rows]` int32: its filled slots before its token, whose slot is
    `positions` (-1 for padding, which reads one key, so its unused output stays finite as the masked
    kernels leave it)."""
    return jnp.maximum(positions + 1, 1).astype(jnp.int32)


class _StepRoute(NamedTuple):
    """A plain decode step's route decided ahead of it (`CausalSelfAttention._step_route`): its pool's paged
    kernel's where it keeps pages, and its attention call's where no paged kernel takes the step."""

    paged: Route | None
    gathered: Route | None

    @property
    def kernels(self) -> tuple[str | None, str | None]:
        """The kernels the step runs, as two decisions are compared."""
        return (None if self.paged is None else self.paged.kernel,
                None if self.gathered is None else self.gathered.kernel)


class _Masking(NamedTuple):
    """`CausalSelfAttention._masking`'s result: the kernel's operands and
    the visibility they are read under."""

    query: jax.Array
    key: jax.Array
    value: jax.Array
    causal: bool
    window: int | None
    mask: jax.Array | None
    documents: jax.Array | CrossDocuments | None
    """A call's packed documents, or a cache call's (`CausalSelfAttention._cached_documents`)."""
    max_segments: int | None
    """The most documents a row of `documents` holds (`Coordinates.max_segments`)."""
    implementation: AttentionImpl
    cursor: jax.Array | None
    """The decode mask over the cache's filled slots a decode step's kernels stand in for, where this
    call builds it."""
    starts: jax.Array | None
    """Each row's first key under the layer's window, `[rows]`, which the decode kernels read beside
    the rows' key counts in place of the window's mask."""
    key_places: jax.Array
    """Each key's place counted over its document's tokens (`counted_places`), which a chunk and ALiBi
    read: a cached key's where its cache keeps them (`dew.nn.kv_cache.Append.places`), else
    its slot."""
    groups: _Groups
    """The keys' block and image groups the layer reads."""
    valid: jax.Array | None
    """An uncached call's real keys `[B, S]`, which the kernel reads beside its causal flag, documents and
    groups, its window counting `key_places`, the real tokens' (`counted_places`), or None."""
    runs: jax.Array | None
    """The call's key runs `[B, S, R, 2]` (`AttentionMetadata.key_runs`), its window counting
    `key_places`, or None."""
    query_places: jax.Array | None
    """A cached call's queries' places its runs' window counts from (`CallVisibility.query_places`), or
    None where its queries are its keys."""
    query_slots: jax.Array | None = None
    """A cached call over forks's queries' own keys, the slots the cache stores them at (`fork_slots`),
    whose blocks they read whole past their window, or None where its queries are its last keys."""



INDEX_KEYS, INDEX_PLACES = "index_keys", "index_places"
"""QSA's cache leaves beside a layer's keys: each slot's raw indexer key and its rotary place."""

ATTENTION_AXES: dict[str, LogicalAxes] = {
    "q_proj": ("embed", "heads"),
    "k_proj": ("embed", "kv"),
    "v_proj": ("embed", "kv"),
    # The output gate's own projection (`gate_projection='own'`) is per head like the query's.
    "gate_proj": ("embed", "heads"),
    "o_proj": ("attention", "embed"),
}
"""The logical axes of an attention layer's projections, by name, as `CausalSelfAttention` declares them
where it makes them; a packed projection (`qkv_proj`) declares none."""


class CausalSelfAttention(nn.Module):
    """Causal self-attention with grouped-query heads, rotary positions, qk
    RMSNorm and a fixed-size KV cache.

    decode=True runs against the cache: the first call writes the prompt and
    each later call appends, so prefill and decode are one path. Keys are
    rotated before they are cached, so rotary positions come from the cache
    index. causal=False is full attention, which a masked diffusion model reads
    its corrupted sequence with and an encoder reads its input with; with
    `bidirectional_window` a window keeps the keys within window - 1 positions
    on either side (`dew.nn.visibility.window_sides`). Decoding attends a bidirectional canvas
    over the frozen prefix a causal prefill cached, and writes nothing back.
    kv_shared marks a layer without K/V projections (Gemma 3n/4 cross-layer
    sharing): it reads the keys, values and places its provider stashed in
    `kv_store`, post rope and norm, and keeps no cache.
    """
    reads: ClassVar[frozenset[str]] = frozenset({"pairwise_mask", "key_positions", "key_runs", "key_valid",
                                                 "position_bias", "admitted", "forks"})
    """Every `MIXING` field of its call (`dew.nn.inputs.MixerCall`): it masks by a pairwise mask or key
    runs, places keys, adds a position bias and runs a server's mixed step; forks it reads as each
    token's ancestors' keys and its own (`call_visibility`)."""

    prologued: ClassVar[bool] = True
    """Whether its general kernel takes its heads' norm and rotation as the attention call's prologues
    (`_defers`): a kind whose attention reads the heads themselves (a selection gating on them,
    `dew.nn.block_sparse.BlockSparseSelfAttention`) takes them normed and rotated."""

    honours: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType({
        "mixed": frozenset({"admitted"}), "local": frozenset({"key_valid", "key_positions"}),
        "general": reads - {"admitted"}})
    """The fields of `reads` each route of a call honours (`_unhonoured`): a server's mixed step its rows'
    caches alone, `local_attention` the keys' validity (and key positions, which only a call's mask or runs
    read), the general kernel every other. A route given one it does not honour refuses it by name, or
    leaves the call to the general kernel (`_runs_local`)."""

    ctx: MixerContext
    """The layer's geometry and attention policies, as the backbone resolves
    them for its kind (`MixerContext`)."""
    qk_norm_weight: bool = True  # False: Llama 4's weightless L2 norm (Llama4TextL2Norm)
    temperature_tuning: tuple[float, float] | None = None
    """A (floor_scale, attn_scale) that scales each query by its position, rotated or not, in the form
    `temperature_form` names: Llama 4's unrotated layers'."""
    temperature_form: Literal['floored', 'log_ratio'] = 'floored'
    """How `temperature_tuning` grows with the position: Llama 4's floored ratio plus one
    (`temperature_scale`), or the log of the ratio past the floor (`log_ratio_scale`, Inkling 2's global
    layers)."""
    qk_clip: QKClip | None = None
    """Each query and key head's length clipped (`QKClip`), where a head norm (`MixerContext.qk_norm`)
    would sit: after the projections, before any rotation and the temperature; a layer takes one or the
    other."""
    short_convs: ShortConvs | None = None
    """Its causal short convolutions (`ShortConvs`): its projected keys' and values' before their head
    clip and norm, each its own decode history (its output's, on the residual's width, is its block's:
    `LayerKind.mixer_conv`)."""
    projected_sinks: bool = False
    """Each query's own value-free sink logit a head, a bias-free projection of its input (`sink_proj`,
    `[B, Q, H]` in fp32; Inkling 2's), in place of a head's static ones (`MixerContext.attention_sinks`):
    the template's initial state or the portable softmax's column, the kernels taking a head's sinks alone
    declining it (`scaled_dot_product_attention`); a cached step attends it on the masked route."""
    relative_bias: RelativeBias | None = None
    """An input-conditioned relative-position bias (`RelativeBias`): an fp32 `[B, H, Q, K]` dense bias,
    O(Q K) memory at a prefill, added to the call's own before the softmax."""
    gate_projection: Literal['query', 'own', 'head'] = 'query'
    """Where the output gate comes from: the doubled query projection
    (Qwen3.5), a `gate_proj` of its own over the layer's input (Muse
    Glimmer, modeling_muse_glimmer.py:305, 351), or such a `gate_proj` with one
    gate a head, which scales the head's every value (LFM3,
    modeling_lfm3.py:229, 268-269). Either way the branch multiplies by its
    sigmoid."""
    bidirectional_images: bool = False
    """Whether a causal layer lets each token of an image (`AttentionMetadata.image_groups`) see the
    image's later tokens too, within its window (Gemma 3's, and Gemma 4's sliding layers')."""
    bidirectional_blocks: bool = False
    """Whether a causal layer lets each token of a block (`AttentionMetadata.block_groups`) see the whole
    block, whatever its window (transformers' `block_sequence_ids`): a decision prompt's blocks, read both
    ways on the full layers that train so, a unified model's media. A layer reading image groups as well
    sees the union."""
    mrope_section: tuple[int, int, int] | None = None
    rotary_axes: tuple[int, ...] | None = None
    """The channel widths of a rotary over several axes (`dew.nn.rope.axis_tables`),
    a vision tower's patch grid, whose ids `attention_metadata.rotary_positions`
    carries `[B, S, len(rotary_axes)]`; None rotates by the positions."""
    rotary_pairs: Literal['half', 'adjacent'] = 'half'
    """The channels each angle turns (`dew.nn.rope.rotate`): the HF decoders'
    halves, or the adjacent pairs of Llama 4's vision tower."""
    rotary_interleaved: bool = False
    """Whether the `rotary_axes` take their angles in turn, pair by pair, where they otherwise
    each turn their own run of pairs (`dew.nn.rope.axis_tables`): MoonViT's patch grid, a column's
    pair beside a row's."""
    rotary_per_axis: bool = False
    """Whether each of the `rotary_axes` turns its own channels in halves,
    Gemma 4's vision rope (`apply_multidimensional_rope`), where Qwen 3.5's
    turns the axes' angles together over the whole head."""
    qk_norm_after_rotary: bool = False
    """Whether each head's queries and keys are normed after their rotation, not before it:
    Hunyuan's (modeling_hunyuan_v1_moe.py, HunYuanMoEV1Attention), a cached key normed as it is
    written. The query's logit scale then multiplies after its norm, where a rotation folds it in."""
    packed: bool = False
    """Whether the queries, keys and values project through one kernel,
    `qkv_proj`, at init as from a checkpoint that stores them so (the Qwen 3.5
    and DeepSeek-V4.1 vision towers)."""
    linear: Callable[..., Dense] = functools.partial(Dense, dot_general=float32_dot_general)
    """The projections' module: Gemma 4's vision tower clips their inputs and
    outputs (`dew.nn.vision.gemma4.Gemma4ClippableLinear`)."""
    nope: bool = False
    """No positional encoding: q and k enter the kernel unrotated, and the
    logits keep their scale (lm-engine's `position_embedding_type="nope"`)."""
    alibi: bool = False
    """Linear key-position bias added to the logits, after any rotation of the
    queries and keys; BLOOM's are unrotated (`nope`)."""
    exclusive_self_attention: bool = False
    """XSA (arXiv 2603.09078): each head's output loses its component along
    the token's own value vector before the output projection."""
    qsa: QSA | None = None
    """Qwen4-Exp's QSA (`dew.nn.qsa`): the keys each query reads are those its `indexer` picks among the
    ones it sees; None reads them all."""

    def setup(self):
        if self.rotary_per_axis and self.rotary_axes is None:
            raise ValueError('rotary_per_axis turns each of the rotary_axes in its own halves, '
                             'so it needs rotary_axes')
        if self.qsa is not None:
            if self.ctx.kv_shared or not self.ctx.causal or self.ctx.kv_cache != KVCache():
                raise ValueError("QSA's indexer keeps its keys beside a causal layer's own dense cache: "
                                 "no KV sharing, bidirectional reading or other cache layout")
            # Its blocks pool each key once, where every query that sees it counts it at one rank
            # (`qsa_selection`): a query sees its document's real keys from the first on.
            if self.ctx.sliding_window or self.ctx.attention_chunk or self._group_fields():
                raise ValueError("QSA pools each key into one block for every query that sees it, so a "
                                 "query sees its document's keys from the first: no sliding window, "
                                 "chunks or groups read whole")
            self.indexer = QSAIndexer(self.qsa, norm_eps=self.ctx.norm_eps, dtype=self.ctx.dtype,
                                      precision=self.ctx.precision, name='indexer')
        if self.exclusive_self_attention and self.ctx.kv_shared:
            raise ValueError(
                "exclusive self attention subtracts the token's own value, and a "
                "KV-sharing layer projects none of its own")
        if self.value_dim != self.ctx.head_dim and (self.ctx.output_gate or self.ctx.k_eq_v):
            raise ValueError(
                f"values {self.value_dim} wide under {self.ctx.head_dim}-wide heads take no output gate "
                "and are not the keys")
        dense = functools.partial(
            self.linear, use_bias=self.ctx.attention_bias, dtype=self.ctx.dtype, precision=self.ctx.precision,
            **normal_kernel(self.ctx.init_std))
        projections = self.projections()
        if self._packed():
            # A Server packs its constant weights once, not on every decode
            # step. The ordinary parameter tree remains the training layout.
            group = self._group()
            if group is None:
                raise ValueError("a packed qkv_proj holds the layer's own keys and values, which a "
                                 "KV-sharing or keys-are-values layer does not project")
            self.qkv_proj = dense(sum(group.widths), name=group.packed)
        else:
            self.q_proj = dense(projections['q_proj'][1], name='q_proj', kernel_axes=ATTENTION_AXES['q_proj'])
        # A sharing layer reads another layer's keys and values, so it owns
        # no projections or key norm of its own, as the reference skips them
        # (modeling_gemma4.py, Gemma4TextAttention.__init__).
        if not self.ctx.kv_shared and not self._packed():
            self.k_proj = dense(projections['k_proj'][1], name='k_proj', kernel_axes=ATTENTION_AXES['k_proj'])
            if self.ctx.value_experts is not None:
                # K2 Horizon's MoVA: the values are routed experts' projections (`RoutedValues`), run
                # under the layer's routed MLP, without which a decoder's fields refuse them.
                if (mixture := self.ctx.mixture) is None:
                    raise ValueError("routed value experts run under their layer's routed MLP (a Mixture)")
                self.experts = RoutedValues(
                    self.ctx.value_experts, self.ctx.emb_features, self.ctx.num_kv_heads * self.value_dim,
                    mixture=mixture, init_std=self.ctx.init_std, dtype=self.ctx.dtype,
                    precision=self.ctx.precision, name='experts')
            elif not self.ctx.k_eq_v:
                self.v_proj = dense(projections['v_proj'][1], name='v_proj',
                                    kernel_axes=ATTENTION_AXES['v_proj'])
        if 'gate_proj' in projections:
            self.gate_proj = dense(projections['gate_proj'][1], name='gate_proj', use_bias=False,
                                   kernel_axes=ATTENTION_AXES['gate_proj'])
        self.o_proj = dense(projections['o_proj'][1], name='o_proj', kernel_axes=ATTENTION_AXES['o_proj'],
                            use_bias=(
            self.ctx.attention_bias if self.ctx.o_proj_bias is None else self.ctx.o_proj_bias),
            **normal_kernel(self.ctx.init_std if self.ctx.output_init_std is None
                            else self.ctx.output_init_std))
        if self.qk_norm_after_rotary and (not self.ctx.qk_norm or self.ctx.qk_norm_scope != 'head'
                                          or self.nope or self.ctx.kv_shared or self.ctx.ngpt is not None):
            raise ValueError("qk_norm_after_rotary norms each head's rotated queries and keys: it needs a "
                             "per-head qk norm and a rotation of the layer's own keys")
        if self.ctx.qk_norm:
            if self.ctx.qk_norm_scope not in ('head', 'projection'):
                raise ValueError(
                    f"qk_norm_scope is 'head' or 'projection', got {self.ctx.qk_norm_scope!r}")
            norm = functools.partial(
                RMSNorm, epsilon=self.ctx.norm_eps, with_scale=self.qk_norm_weight,
                scale_offset=self.ctx.scale_offset, scale_after_cast=self.ctx.scale_after_cast,
                dtype=self.ctx.dtype)
            self.q_norm = norm(name='q_norm')
            if not self.ctx.kv_shared:
                self.k_norm = norm(name='k_norm')
        self._input_terms(dense)
        if self.ctx.ngpt is not None:
            self._ngpt_gains(self.ctx.ngpt)
        if self.ctx.dex is not None:
            self._dex_variables(self.ctx.dex, self.ctx.dex_start)
        # A head's learned logit beside its keys', which a read of the layer's own sequence and one of
        # a context (`attend_context`) both take.
        self.sinks = (self.param('sinks', nn.initializers.zeros, (self.ctx.num_heads,))
                      if self.ctx.attention_sinks else None)
        if self.ctx.v_norm and not self.ctx.kv_shared:
            # Gemma 4 norms the values with a scale-free RMSNorm before they
            # are cached or shared (modeling_gemma4.py, Gemma4TextAttention).
            # The attribute cannot share the field's name, and it holds no
            # parameters either way.
            self.values_norm = RMSNorm(epsilon=self.ctx.norm_eps, with_scale=False,
                                       dtype=self.ctx.dtype, name='v_norm')

    def _input_terms(self, dense: Callable[..., nn.Module]):
        """The parameters of the terms the layer computes from its input beside its projections (`setup`'s
        `dense` its projections): its head clip's query scale, its projected sinks and its relative bias
        (`dew.nn.attention_terms`)."""
        if self.qk_clip is not None:
            if self.ctx.qk_norm:
                raise ValueError("qk_clip and qk_norm each bound a head's queries and keys: take one")
            if self.qk_clip.query_scale:
                self.q_clip_scale = self.param('q_clip_scale', nn.initializers.ones,
                                               (self.ctx.num_heads, self.ctx.head_dim), jnp.float32)
        if self.projected_sinks:
            if self.ctx.attention_sinks:
                raise ValueError("a layer's sinks are a head's or each query's own: take one")
            self.sink_proj = dense(self.ctx.num_heads, name='sink_proj', use_bias=False,
                                   kernel_axes=ATTENTION_AXES['gate_proj'])
        if self.short_convs is not None:
            self._short_convs(self.short_convs)
        if self.relative_bias is not None and not self.ctx.causal:
            # Its distances are backward ones over the stream's slots, which a bidirectional canvas (and its
            # frozen prefix, whose keys follow the cache's allocation) places otherwise.
            raise ValueError("a relative bias reads each query's backward distance to its keys: a causal "
                             "layer's alone")
        if self.relative_bias is not None:
            bias = self.relative_bias
            self.relative = dense(self.ctx.num_heads * bias.rank, name='relative', use_bias=False,
                                  kernel_axes=ATTENTION_AXES['gate_proj'])
            self.relative_scale = self.param('relative_scale', nn.initializers.ones,
                                             (self.ctx.num_heads, bias.rank), jnp.float32)
            self.relative_bank = self.param('relative_bank', nn.initializers.zeros, (bias.rank, bias.extent),
                                            jnp.float32)

    def _short_convs(self, convs: ShortConvs):
        """Its short convolutions' sites (`short_convs`): its keys' and values' where it projects its own
        (dynamic taps a key head where `convs.dynamic`)."""
        if self.ctx.k_eq_v or self.ctx.value_experts is not None or self.ctx.ngpt is not None:
            raise ValueError("short convolutions run over a layer's own projected keys, values and gated "
                             "output: not keys that are values, routed values or nGPT's normed output")
        heads = self.ctx.num_kv_heads if convs.dynamic else None
        if not self.ctx.kv_shared:
            self.k_conv = ShortConvSite(self.ctx.num_kv_heads * self.ctx.head_dim, convs.kernel, heads,
                                        dtype=self.ctx.dtype, name='k_conv')
            self.v_conv = ShortConvSite(self.ctx.num_kv_heads * self.value_dim, convs.kernel, heads,
                                        dtype=self.ctx.dtype, name='v_conv')

    def _ngpt_gains(self, ngpt: NGPT):
        """nGPT's query gain and, under an output gate, the gate's logit gain, one a feature of the
        heads, each stored from its initializer's scale (`NGPT.start`)."""
        if self.ctx.qk_norm or self.ctx.kv_shared or self.ctx.k_eq_v or self.nope:
            raise ValueError("an nGPT attention unit-norms its own rotated queries and keys: it takes no "
                             "q/k norm, shared or value keys, or unrotated heads")
        width = self.ctx.num_heads * self.ctx.head_dim
        # Float32 whatever the compute dtype, a float64 model's float64 (`at_least_fp32`), as DEX's are.
        self.sqk = self.param('sqk', nn.initializers.constant(ngpt.start), (width,),
                              at_least_fp32(self.ctx.dtype))
        if self.ctx.output_gate:
            if self.gate_projection != 'own':
                raise ValueError("an nGPT attention gates its output by a projection of its own "
                                 "(gate_projection='own')")
            self.s_gate = self.param('s_gate', nn.initializers.constant(ngpt.start), (width,),
                                     at_least_fp32(self.ctx.dtype))

    def _ngpt_rotated(self, ngpt: NGPT, query, key):
        """The rotated query and key heads on the unit sphere, the query times the square of its
        learned gain, in at least fp32 and back to its dtype (dory.py:139-149)."""
        heads = gain(self.sqk, ngpt.query(self.ctx.head_dim), query.dtype)
        heads = heads.reshape(self.ctx.num_heads, self.ctx.head_dim)
        query = (jnp.square(heads) * l2norm(query).astype(at_least_fp32(query.dtype))).astype(query.dtype)
        return query, l2norm(key)

    @property
    def reads_train(self) -> bool:
        """Whether its call takes `train` (`ReadsTrain`): it drops attention
        probabilities while training."""
        return bool(self.ctx.attention_dropout_rate)

    def _packed(self) -> bool:
        """Whether one `qkv_proj` holds the projections: the layer's own
        layout, or a server's packing of the three (`projection_groups`)."""
        return self.packed or self.has_variable('params', 'qkv_proj')

    @property
    def value_dim(self) -> int:
        """The width of one value head."""
        return self.ctx.head_dim if self.ctx.value_head_dim is None else self.ctx.value_head_dim

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Query/output maps, unshared K/V maps and DEX's maps of its chosen heads, plus QK and AV."""
        window = self.ctx.sliding_window if self.ctx.causal or self.ctx.bidirectional_window else None
        return (sum(projection_flops(lengths, *shape) for shape in self.projections().values())
                + self._dex_flops(lengths) + self._value_expert_flops(lengths)
                + attention_flops(lengths, self.ctx.num_heads, self.ctx.head_dim, self.value_dim,
                                  causal=self.ctx.causal, window=window, chunk=self.ctx.attention_chunk))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Learned QKV/output/gate maps, excluding data-dependent attention products."""
        window = self.ctx.sliding_window if self.ctx.causal or self.ctx.bidirectional_window else None
        products = attention_flops(lengths, self.ctx.num_heads, self.ctx.head_dim, self.value_dim,
                                   causal=self.ctx.causal, window=window, chunk=self.ctx.attention_chunk)
        return self.model_flops(lengths) - products

    @nn.nowrap
    def head_outputs(self) -> tuple[int, int]:
        """Its heads' count and each one's output width, which DEX extends (`dew.nn.dex.HeadOutputs`)."""
        return self.ctx.num_heads, self.value_dim

    @nn.nowrap
    def dex_fold_refusal(self) -> str | None:
        """What its heads' outputs pass through before `o_proj`, past DEX's differential, which keeps
        the differential out of the projection (`dew.nn.dex.folded`); None where nothing does."""
        if self.exclusive_self_attention:
            return "exclusive self attention takes each token's own value out of its heads' outputs"
        if self.ctx.output_gate:
            return "its output gate scales its heads' outputs channel by channel"
        if self.ctx.ngpt is not None:
            return "nGPT unit-norms its heads' outputs together"
        return None

    def _dex_variables(self, dex: LayerDex, start: DexStart | None) -> None:
        """DEX's per-head projections of the chosen heads' outputs and its learned lambda, zero at the
        start as the paper's lambda_learn, and the heads and lambda_init the layer holds as constants
        (`DEX_COLLECTION`), which `start` gives where they are drawn (`dew.nn.dex`)."""
        if start is not None and start.heads[-1] >= self.ctx.num_heads:
            raise ValueError(f"DEX names heads {start.heads} of a layer of {self.ctx.num_heads}")

        def held(name: str, value: tuple[int, ...] | float, dtype) -> jax.Array:
            def drawn() -> jax.Array:
                if start is None:
                    raise ValueError("a DEX layer's chosen heads and lambda_init are its variables, which "
                                     "a layer built without them reads from the variables it is given")
                return jnp.asarray(value, dtype)
            # Whole on every device, as DEX's parameters are.
            # A head list is one axis, a scalar none.
            rank = 1 if isinstance(value, tuple) else 0
            return self.variable(DEX_COLLECTION, name, declared(drawn, (None,) * rank)).value

        # DEX's projections of a chosen subset of heads, which no head split divides, and its lambda: whole on
        # every device (`dew.nn.dex`), float32 whatever the compute dtype, a float64 model's float64.
        self.dex_projection = self.param(
            'dex_projection', declared(nn.initializers.lecun_normal(in_axis=-2, out_axis=-1, batch_axis=(0,)),
                                       (None, None, None)),
            (dex.count, self.value_dim, self.value_dim), at_least_fp32(self.ctx.dtype))
        self.dex_lambda = self.param('dex_lambda', declared(nn.initializers.zeros, ()), (),
                                     at_least_fp32(self.ctx.dtype))
        self.dex_heads = held('dex_heads', () if start is None else start.heads, jnp.int32)
        self.dex_lambda_init = held('dex_lambda_init', 0.0 if start is None else start.lambda_init,
                                    at_least_fp32(self.ctx.dtype))

    @nn.nowrap
    def _dex_flops(self, lengths) -> float:
        """DEX's work on each token's chosen heads (`dew.nn.dex`): a `[Dv, Dv]` map of each, none
        without it."""
        if self.ctx.dex is None:
            return 0.0
        return projection_flops(lengths, self.ctx.dex.count * self.value_dim, self.value_dim)

    @nn.nowrap
    def _value_expert_flops(self, lengths) -> float:
        """Routed values' maps (`RoutedValues`): the router's and each token's `top_k` experts'."""
        spec = self.ctx.value_experts
        if spec is None or self.ctx.kv_shared:
            return 0.0
        return (projection_flops(lengths, self.ctx.emb_features, spec.experts)
                + spec.top_k * projection_flops(lengths, self.ctx.emb_features,
                                                self.ctx.num_kv_heads * self.value_dim))

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        """The attention's maps as `{name: (inputs, outputs)}`, keys and
        values absent where the layer shares them or the keys are the values, and values where routed
        experts give them (`_value_expert_flops`):
        what setup builds, the count reads and the packed group
        (`_group`) concatenates."""
        # The gate doubles the query projection: the reference chunks its
        # output in half, one half the query and the other the gate the
        # branch multiplies by (modeling_qwen3_5.py:670-673, 701).
        doubled = self.ctx.output_gate and self.gate_projection == 'query'
        query = self.ctx.num_heads * self.ctx.head_dim * (2 if doubled else 1)
        sites = {'q_proj': (self.ctx.emb_features, query),
                 'o_proj': (self.ctx.num_heads * self.value_dim, self.ctx.emb_features)}
        if self.ctx.output_gate and self.gate_projection != 'query':
            per_head = self.ctx.head_dim if self.gate_projection == 'own' else 1
            sites['gate_proj'] = (self.ctx.emb_features, self.ctx.num_heads * per_head)
        if not self.ctx.kv_shared:
            sites['k_proj'] = (self.ctx.emb_features, self.ctx.num_kv_heads * self.ctx.head_dim)
            if not self.ctx.k_eq_v and self.ctx.value_experts is None:
                sites['v_proj'] = (self.ctx.emb_features, self.ctx.num_kv_heads * self.value_dim)
        return sites

    def _group(self) -> ProjectionGroup | None:
        """Its query, key and value projections of the layer's input, packed
        as `qkv_proj`, where it projects keys and values of its own."""
        if self.ctx.kv_shared or self.ctx.k_eq_v or self.ctx.value_experts is not None:
            return None
        return ProjectionGroup.of(tuple(self.path), 'qkv_proj', ('q_proj', 'k_proj', 'v_proj'),
                                  self.projections())

    def projection_groups(self) -> tuple[ProjectionGroup, ...]:
        """Its group (`_group`) where its variables hold it (`ProjectionSites`),
        which `setup` reads packed in the members' place."""
        group = self._group()
        return (group,) if group is not None and group.held(self.variables.get('params', {})) else ()

    def _rot_dim(self) -> int | None:
        """Head dims the rotary rotates, or None for all of them.

        `partial_rotary_type` says what the fraction means: 'proportional'
        rotates the first rot_dim dims of a head_dim-wide rope and passes the
        rest at frequency zero (Gemma 4), 'default' builds a rot_dim-wide rope
        and leaves the rest unrotated (Qwen3.5); `rotary_freqs` names the
        reference lines. Both rotate `int(head_dim * factor)` dims.
        """
        factor = self.ctx.partial_rotary_factor
        if factor is None:
            return None
        rot_dim = int(self.ctx.head_dim * factor)
        if not 0 < factor <= 1 or rot_dim % 2:
            raise ValueError(
                f"partial_rotary_factor must rotate an even positive number of "
                f"head dims, got {factor} of head_dim {self.ctx.head_dim}")
        return rot_dim

    def _shared_kv(self, kv_store, decode: bool):
        """Read the keys, values, query positions, key places and key groups the provider layer stashed
        (`_kept_groups`).

        The provider ran earlier in the same forward pass and left them
        post-norm and post-rope, so a sharing layer projects, norms,
        rotates and caches nothing of its own. A decode step reads the
        groups its provider's cache keeps, so the provider's kind reads every
        group field this one does.
        """
        if kv_store is None or self.ctx.kv_store_key not in kv_store:
            raise ValueError(
                f"layer shares K/V under {self.ctx.kv_store_key!r} but no provider "
                "stashed them; the model has to pass one kv_store dict down "
                "its layer stack")
        stashed = kv_store[self.ctx.kv_store_key]
        missing = sorted(set(self._group_fields()) - set(stashed[4])) if decode else []
        if missing:
            raise ValueError(f"layer shares K/V under {self.ctx.kv_store_key!r} and reads {missing}, which "
                             "its provider's cache does not keep: the provider's kind reads them too")
        return stashed

    def _projected_kv(self, x, whole: bool, projected=None,
                      sites: Mapping[str, jax.Array] | None = None, call: MixerCall = PLAIN_CALL,
                      normed: bool = True):
        """Project the keys and values, norm them, and split them into heads.

        `whole` norms the key projection before the head split, which is
        OLMo 3's scope. Otherwise the key norm runs per head, after it.
        With `sites` (`MixerCall.site_inputs`) the keys project the 'k' site's input and the values the
        'v' site's, where a looped pass merged its message into each apart. Without `normed` the per-head
        key norm is left to the attention call's key prologue (`_prologues`).
        """
        batch, length, _ = x.shape
        keys = x if sites is None else sites['k']
        values = keys if sites is None else sites.get('v', keys)
        if projected is None:
            key = self.k_proj(keys)
            # Gemma 4's global layers use the raw key projection as the
            # values before its norm (modeling_gemma4.py); MoVA's are routed experts'.
            value = (key if self.ctx.k_eq_v else self.experts(values) if self.ctx.value_experts is not None
                     else self.v_proj(values))
        else:
            key, value = projected
        if self.short_convs is not None:
            # Each convolved over the call's tokens behind its own history, before its norm (`short_convs`).
            dynamic = self.short_convs.dynamic
            key = self.k_conv(key, call, keys if dynamic else None)
            value = self.v_conv(value, call, values if dynamic else None)
        if self.ctx.key_multiplier is not None:
            # Before its norm and rotation, as Falcon-H1's keys (`k_proj(x) * key_multiplier`).
            key = scaled(key, self.ctx.key_multiplier)
        key = checkpoint_name(key, Residual.K_PROJ)
        if not self.ctx.k_eq_v:
            value = checkpoint_name(value, Residual.V_PROJ)
        value = value.reshape(batch, length, self.ctx.num_kv_heads, self.value_dim)
        if self.ctx.value_scale is not None:
            value = scaled(value, self.ctx.value_scale)
        if whole:
            key = self.k_norm(key)
        key = key.reshape(batch, length, self.ctx.num_kv_heads, self.ctx.head_dim)
        if self.ctx.qk_norm and not whole and not self.qk_norm_after_rotary and normed:
            key = self.k_norm(key, axes=KV_HEADS)
        if self.qk_clip is not None:
            key = clipped(key, self.qk_clip.threshold, self.qk_clip.eps)
        if self.ctx.v_norm:
            value = self.values_norm(value, axes=KV_HEADS)
        return constrain(key, KV_HEADS), constrain(value, KV_HEADS)

    def _placed_query(self, query, rotary_positions, places, uncached):
        """The query with its positions applied, and the rotation's angles (None without one): rotated
        by its places, or under NoPE only scaled to the logit scale the checkpoint asks for.
        `uncached` is the call's tokens where it reads no cache."""
        freqs_cos = freqs_sin = None
        if self.nope:
            # NoPE rotates nothing; the query still carries the logit scale
            # the checkpoint asks for, which rotate folds in otherwise.
            if self.ctx.attention_scale is not None:
                query = scaled(query, self.ctx.attention_scale * math.sqrt(self.ctx.head_dim))
        else:
            freqs_cos, freqs_sin = self._rotary_angles(rotary_positions, query, uncached, places)
            # Every kernel path scales the logits by 1/sqrt(head_dim) itself, so the
            # query carries the ratio to the scale the checkpoint asks for.
            ratio = (None if self.ctx.attention_scale is None
                     else self.ctx.attention_scale * math.sqrt(self.ctx.head_dim))
            if self.qk_norm_after_rotary:
                turned = rotate(self._turned(query), freqs_cos, freqs_sin, pairs=self.rotary_pairs)
                query = self.q_norm(turned, axes=HEADS)
                if ratio is not None:
                    query = scaled(query, ratio)
            else:
                query = rotate(self._turned(query), freqs_cos, freqs_sin, pairs=self.rotary_pairs,
                               scale=ratio)
        return query, freqs_cos, freqs_sin

    def _defers(self, decode: bool, kv_store, local: bool) -> bool:
        """Whether this call leaves its query's and keys' per-head norm and rotation to the attention call's
        prologues (`_prologues`): an uncached call (no cache written, whose keys are kept rotated; no store a
        sharing layer reads them from) through the general kernel (not `local` attention, the call's route, a
        selection or a logits probe), its heads rotated by halves leading them (no NoPE, per-axis halves or
        adjacent pairs) and normed per head before it, if at all, with nothing between the norm and the
        rotation nor after it (no QK-Clip, nGPT or temperature); a kind whose attention reads its heads
        themselves takes them normed and rotated (`prologued`)."""
        ctx = self.ctx
        if decode or ctx.kv_shared or (kv_store is not None and ctx.kv_store_key is not None):
            return False
        if self.nope or self.rotary_pairs != 'half' or self.rotary_per_axis:
            return False
        if ctx.qk_norm and (self._whole_norm or self.qk_norm_after_rotary):
            return False
        if (self.qk_clip is not None or ctx.ngpt is not None or self.temperature_tuning is not None
                or self.qsa is not None or self._sows or not self.prologued):
            return False
        return not local

    def _prologues(self, query, key, freqs_cos, freqs_sin, tokens: int
                   ) -> tuple[jax.Array, jax.Array, tuple[Hook, Hook]]:
        """The query's and keys' prologues (`rope.rotation_prologue`: the per-head norm as plain jnp,
        `RMSNorm.rows`, its weight read apart, `RMSNorm.weight`; then the rotation, the query's carrying the
        logit scale its checkpoint asks for, as `_placed_query` folds it), and the heads they take: `query`
        and `key` as given, but a norm whose arithmetic has no rows' form (its output another dtype than
        the heads') taken here as the layer's own call takes it."""
        width = self.ctx.head_dim
        ratio = None if self.ctx.attention_scale is None else self.ctx.attention_scale * math.sqrt(width)
        hooks = []
        for heads, norm, axes, scale in ((query, 'q_norm', HEADS, ratio), (key, 'k_norm', KV_HEADS, None)):
            rows = weight = None
            if self.ctx.qk_norm:
                module = getattr(self, norm)
                weight = module.weight(width)
                rows = module.rows(heads.dtype, weight, axes)
                if rows is None:
                    heads, weight = constrain(module(heads, axes=axes), axes), None
            hooks.append((heads, rotation_prologue(freqs_cos, freqs_sin, width, tokens, norm=rows,
                                                   weight=weight, scale=scale)))
        (query, query_hook), (key, key_hook) = hooks
        return query, key, (query_hook, key_hook)

    def _tuned(self, query, places):
        """The query times its position's temperature (`temperature_tuning`), the last thing done to
        it before it attends: after its rotation and after any normalization (nGPT's unit sphere), so
        no normalization undoes it. A scalar a position, rotated kind or not."""
        if self.temperature_tuning is None:
            return query
        scale = self._temperature(places, at_least_fp32(query.dtype))
        return query * (scale[..., None, None] if scale.ndim == 2
                        else scale[None, :, None, None]).astype(query.dtype)

    def _temperature(self, places, dtype) -> jax.Array:
        """Each place's query multiplier under `temperature_tuning`, in the form `temperature_form` names."""
        assert self.temperature_tuning is not None, "a temperature is read where the layer tunes one"
        form = temperature_scale if self.temperature_form == 'floored' else log_ratio_scale
        return form(places, *self.temperature_tuning, dtype=dtype)

    def _relative_bias(self, x, places, query_slots, key_slots, *, banded: bool = False):
        """`relative_bias`'s bias of the queries' input `x` (its states tuned by the queries' `places` under
        `temperature`) at `query_slots` against the keys at `key_slots`: `[B, H, Q, K]` (`relative_logits`),
        or, where `banded` (a call's places its indices, the only bias: row 13138), the band about each
        query and its writing out both (`RelativeTerms`, an `attention.RouteBias`), the route taking the one
        it reads: a band holds `Q band_width` entries a head where the dense one holds `Q K`."""
        spec = self.relative_bias
        assert spec is not None, "a relative bias is read where the layer computes one"
        B, S, _ = x.shape
        states = self.relative(x).reshape(B, S, self.ctx.num_heads, spec.rank)
        states = (clipped(states, spec.clip, 1e-6, self.relative_scale) if spec.clip is not None
                  else (states.astype(jnp.float32) * self.relative_scale).astype(states.dtype))
        if spec.temperature and self.temperature_tuning is not None:
            scale = self._temperature(places, at_least_fp32(states.dtype))
            states = states * (scale[..., None, None] if scale.ndim == 2
                               else scale[None, :, None, None]).astype(states.dtype)
        if banded:
            return RelativeTerms(states, self.relative_bank, query_slots, key_slots)
        return relative_logits(states, self.relative_bank, query_slots, key_slots)

    def _rotary_angles(self, rotary_positions, heads: jax.Array, tokens: Coordinates | None = None,
                       places=None):
        """Build the rotary cos and sin this layer rotates its heads by, in
        the arithmetic `rotate` rotates `heads` in, rounded to `heads`'
        dtype under `MixerContext.narrow_rotary_tables` (`rounded_to`, which
        compilation keeps). Under LongRoPE an uncached call's packed `tokens`
        give each document's furthest place (`document_reach` over `places`),
        which it picks its factors by, so a document rotates as it does alone."""
        longrope = isinstance(self.ctx.rope_scaling, LongRopeScaling)
        reach = (None if not longrope or tokens is None or tokens.segments is None
                 else document_reach(tokens.segments, tokens.valid, places))
        tables = self._rotary_tables(rotary_positions, at_least_fp32(heads.dtype), reach)
        if not self.ctx.narrow_rotary_tables:
            return tables
        return rounded_to(tables[0], heads.dtype), rounded_to(tables[1], heads.dtype)

    def _rotary_tables(self, rotary_positions, dtype, reach=None):
        """The rotary cos and sin at `dtype`. YaRN ramps the rotated width,
        a whole head or a 'default' partial rotary's (`rotary_freqs`), at its
        own frequencies, so it takes no Llama 3.1 ramp; interleaved M-RoPE
        turns each pair by the id of the axis it reads, at the frequencies and
        amplitude of the rope and its ramp."""
        if self.rotary_axes is not None:
            if rotary_positions is None or rotary_positions.ndim != 3:
                raise ValueError(f"a rotary over {len(self.rotary_axes)} axes reads their ids "
                                 "[B, S, axes] from attention_metadata.rotary_positions")
            return axis_tables(rotary_positions, self.rotary_axes, self.ctx.rope_theta, dtype=dtype,
                               interleaved=self.rotary_interleaved)
        section = None
        if self.mrope_section is not None and rotary_positions is not None and rotary_positions.ndim == 3:
            if self.ctx.partial_rotary_type != "default":
                raise ValueError("M-RoPE requires default partial rotary")
            section = self.mrope_section
        return rotary_freqs(
            rotary_positions, self.ctx.head_dim, self.ctx.rope_theta, rot_dim=self._rot_dim(),
            partial_rotary_type=self.ctx.partial_rotary_type, rope_scaling=self.ctx.rope_scaling,
            dtype=dtype, reach=reach, section=section)

    @nn.nowrap
    def _kv_spec(self, rows: int) -> KVSpec:
        """The layer's key and value storage for `rows` rows (`KVSpec`), its keys and values in the dtype
        its projections give them (`compute_dtype`)."""
        ctx = self.ctx
        return KVSpec(ctx.kv_cache, rows, ctx.max_seq_len, ctx.num_kv_heads, ctx.head_dim,
                      compute_dtype(self, ctx.dtype), value_dim=self.value_dim, places=self._reads_places,
                      groups=self._group_fields())

    @nn.nowrap
    def _indexed(self, rows: int) -> dict[str, Opened]:
        """QSA's leaves beside the keys for `rows` rows: each slot's raw indexer key, in its projection's
        dtype, and its rotary place, on each of the layer's rotary axes where it turns by several
        (M-RoPE's three, `rotary_axes`)."""
        assert self.qsa is not None
        capacity, width = self.ctx.max_seq_len, self.qsa.indexer_head_dim
        axes = ((3,) if self.mrope_section is not None else
                (len(self.rotary_axes),) if self.rotary_axes is not None else ())
        return {INDEX_KEYS: Opened((rows, capacity, width), compute_dtype(self, self.ctx.dtype)),
                INDEX_PLACES: Opened((rows, capacity, *axes), jnp.int32)}

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """The layer's decode cache for `rows` rows: a causal layer's own keys and values with their
        cursor (`open_kv_cache`), and QSA's indexer keys beside them; none for a layer sharing another's
        keys or a bidirectional one, which reads its causal model's. Its short convolutions' histories
        beside them, each under its site's name (`short_convs`)."""
        convs = {} if self.short_convs is None else {
            name: site.cache_spec(rows) for name, site in self._conv_sites().items()}
        if not self.ctx.causal or self.ctx.kv_shared:
            return convs
        indexed = {} if self.qsa is None else self._indexed(rows)
        return {**self._kv_spec(rows).leaves(), **cursor(rows), **indexed, **convs}

    def _conv_sites(self) -> dict[str, ShortConvSite]:
        """Its short convolutions' sites by name (`short_convs`), each holding its own decode history."""
        return {} if self.ctx.kv_shared else {'k_conv': self.k_conv, 'v_conv': self.v_conv}

    def _group_fields(self) -> tuple[str, ...]:
        """The `AttentionMetadata` fields of groups the layer reads (`group_fields`)."""
        return group_fields(self.ctx.causal, images=self.bidirectional_images,
                            blocks=self.bidirectional_blocks)

    def _reads_whole_blocks(self, metadata: AttentionMetadata | None, prefix, append: Append | None,
                            decode: bool) -> bool:
        """Whether an uncached call of the layer (no canvas `prefix`, no `append` and not `decode`) reads
        blocks each its document's whole (`AttentionMetadata.whole_blocks`): the blocks read both ways are
        the documents (the rows where the call names none), the non-causal call by documents, which every
        kernel that takes one (FlashAttention's, cuDNN's) runs. A block's keys are past the window, so it
        bounds none, and its blocks go unread. A cached call reads its cache's groups as before."""
        uncached = prefix is None and append is None and not decode
        reads = "block_groups" in self._group_fields()  # a causal layer's blocks, a non-causal one's none
        return uncached and reads and metadata is not None and metadata.whole_blocks

    def _key_groups(self, metadata: AttentionMetadata | None, history: dict[str, jax.Array], decode: bool,
                    length: int) -> _Groups:
        """The block and image groups the layer reads over its call's keys, those the call carries: an
        uncached call's keys are its own tokens, and a cached call's carry the groups the cache keeps beside
        them (`history`, `_kept_groups`), its own tokens' among them, so a later call's token reads its
        block's earlier keys. A single decode step of `length` 1 reads them through its first key instead
        (`_decode_masks`), since its block's later keys are not yet there."""
        read = {}
        for name in self._group_fields() if not (decode and length == 1) else ():
            groups = None if metadata is None else getattr(metadata, name)
            if groups is not None:
                read[name] = history[name] if decode else jnp.asarray(groups, jnp.int32)
        return _Groups(read.get("block_groups"), read.get("image_groups"))

    def _kept_groups(self, append: Append, metadata: AttentionMetadata | None) -> dict[str, jax.Array]:
        """Every cache slot's groups of the fields the layer reads, `[B, keys]` each, the call's tokens'
        written at their slots first, -1 where it carries none (`Append.groups`): what a later call and a
        layer sharing these keys read them by."""
        return {name: append.groups(name, None if metadata is None else getattr(metadata, name))
                for name in self._group_fields()}

    def _restricts_visibility(self, metadata: AttentionMetadata | None, decode: bool, causal: bool) -> bool:
        """Whether metadata narrows who sees whom, so the mask has to be built.

        Key validity does; rotary positions, block groups and an explicit pairwise
        mask do not. Otherwise causality and the window stay flags beside the
        documents and block groups, since a materialized [B, 1, S, S] mask sends
        the call to the xla kernel (docs/performance.md). A validity array is
        opaque at trace time, so a host that knows a row is unpadded passes none,
        and one that right-pads its rows says so (`AttentionMetadata.right_padded`):
        a `causal` call alone keeps a real query off the padding after it, whose block
        groups are -1. A decode step's mask carries the cache's validity.
        """
        if decode:
            return metadata is not None
        # QK-Clip's logit maxima are taken under the mask (`_attended`), so a
        # layer that sows them keeps it.
        return (metadata is not None and metadata.valid is not None
                and not self._causal_implies_right_padding(metadata, causal))

    @property
    def _sows(self) -> bool:
        """Whether this call sows QK-Clip's per-head logit maxima (`QK`)."""
        return not self.is_initializing() and self.is_mutable_collection(QK)

    def _causal_implies_right_padding(self, metadata: AttentionMetadata | None, causal: bool) -> bool:
        """Whether causality alone keeps each real query off trailing padding (so right-padded validity
        or single-document metadata need not materialize a mask), unless QK-Clip is sowing under it."""
        return metadata is not None and metadata.right_padded and causal and not self._sows

    def _one_document_a_row(self, metadata: AttentionMetadata | None, causal: bool, prefix,
                            append: Append | None, decode: bool) -> bool:
        """Whether an uncached call's own documents are one a row with its padding after it
        (`Coordinates.max_segments` 1, `AttentionMetadata.right_padded`), so its causality alone keeps
        each real query on its row's document, as it keeps a real query off right padding
        (`_restricts_visibility`): the documents then reach no kernel, and the call takes the plain causal
        form every kernel takes (cuDNN's among them, which takes documents only as their dense mask),
        where they asked the packed one (row 5916). A call that reads whole blocks drops its causality
        for its documents (`_reads_whole_blocks`), and a layer that sows QK-Clip's logit maxima takes them
        under the mask, so both keep them."""
        laid = None if metadata is None else metadata.coordinates
        return (not decode and laid is not None and laid.max_segments == 1 and laid.forks is None
                and self._causal_implies_right_padding(metadata, causal)
                and not self._reads_whole_blocks(metadata, prefix, append, decode))

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, train: bool = False):
        decode, kv_store, attention_metadata = call.decode, call.kv_store, call.metadata
        # Wide logits are the reference attention's (`MixerContext.wide_logits`), which a cached call's and a
        # local layer's kernels are not.
        self.ctx.refuse("attention", {"wide_logits": self.ctx.wide_logits and (
            decode or self._runs_local(attention_metadata, decode))},
            "a cached call's and a local layer's kernels form their logits in the inputs' dtype")
        # The run's progress, the call's declared input (`dew.nn.progress`), None at its end.
        progress = None if attention_metadata is None else attention_metadata.progress
        B, S, _ = x.shape
        # The tokens' places and documents: the caller's or a packed batch's, else none given
        # (`Coordinates`).
        tokens = coordinates_of(attention_metadata, B, S)
        # Each token's logical place (`Coordinates.places`); a cached call's default is its slot.
        positions, segment_ids = tokens.positions if decode else tokens.places(), tokens.segments
        logical_positions = positions
        # An uncached call through the general kernel leaves its heads' norm and rotation to the attention
        # call's prologues (`_defers`, `_prologues`), which the template takes where it loads them.
        # The call's route: local attention, which takes no prologues, but under training dropout.
        local = (self._runs_local(attention_metadata, decode)
                 and not (self.ctx.attention_dropout_rate and train))
        deferred = self._defers(decode, kv_store, local)
        query, gate, projected_kv = self._query(x, sites=call.site_inputs, normed=not deferred)
        held = None
        if self.ctx.kv_shared:
            key, value, positions, *held = self._shared_kv(kv_store, decode)
        else:
            key, value = self._projected_kv(x, self._whole_norm, projected_kv, call.site_inputs, call,
                                            normed=not deferred)

        kv_len = key.shape[-3]
        # A whole call whose places are its indices (none given, none counted), its keys more than a band
        # holds and no QK-Clip maxima sown (whose probe writes every logit out): its relative bias in both
        # forms (`RelativeTerms`, rows 13138 and 13503), the route the call resolves to taking the band (the
        # template) or the bias written out (every other, a sequence-sharded call's and forward mode's
        # among them: `scaled_dot_product_attention`).
        indexed = (not decode and positions is None and logical_positions is None and not self.ctx.kv_shared
                   and self.relative_bias is not None and not self._sows
                   and band.band_width(self.relative_bias.extent) < key.shape[-3])
        positions, append, prefix = self._step_positions(key, positions, segment_ids, attention_metadata,
                                                         decode, S)
        # The tokens' logical places (`Coordinates.positions`): the caller's, else the slots a cache
        # writes them at or their indices.
        places = positions if logical_positions is None else logical_positions
        # Windows, chunks and ALiBi count each document's tokens from its first place
        # (`counted_places`); rotation and NoPE's temperature read the places as given. A cached step
        # reads its own.
        counted = places if decode or logical_positions is None else counted_places(
            segment_ids, tokens.valid, logical_positions)
        rotary_positions = places
        if attention_metadata is not None and attention_metadata.rotary_positions is not None:
            rotary_positions = attention_metadata.rotary_positions
        own_value = value
        query, key, prologues = self._placed_heads(query, key, value, positions, places, rotary_positions,
                                                   tokens, deferred, decode, kv_store)
        if decode and attention_metadata is not None and attention_metadata.admitted is not None:
            if self.relative_bias is not None or self.projected_sinks or self.short_convs is not None:
                raise ValueError(f"{self.name}: a server's mixed step attends its rows' caches by pages, "
                                 "which take no dense bias, a head's sinks alone and no convolution's "
                                 "history: serve this layer by the dense cache")
            attention = self._mixed_attended(query, key, value, positions, attention_metadata)
            return self._output(attention, gate, B, S, own_value, progress)
        sinks = self.sink_proj(x).astype(at_least_fp32(x.dtype)) if self.projected_sinks else self.sinks
        if local:
            attention = checkpoint_name(local_attention(
                query, key, value, window=self.ctx.sliding_window, chunk=self.ctx.attention_chunk,
                places=None if logical_positions is None else counted,
                segment_ids=segment_ids,
                max_segments=None if segment_ids is None else tokens.max_segments,
                valid=tokens.valid, right_padded=tokens.right_padded,
                key_valid=self._keys_valid(attention_metadata, B, S),
                dtype=self.ctx.dtype, precision=self.ctx.precision,
                force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                sinks=sinks,
                softcap=self.ctx.attn_logit_softcap), Residual.CONTEXT)
            return self._output(attention, gate, B, S, own_value, progress)
        refused = self._unhonoured(attention_metadata, "general")
        if refused:
            raise ValueError(f"{self.name}: only a serving step's decode reads {', '.join(refused)}")
        masking = self._masking(query, key, value, positions, counted, held, rotary_positions, append,
                                prefix, kv_len, kv_store, segment_ids, attention_metadata, decode)
        if self.qsa is not None:
            masking = self._selected(masking, x, rotary_positions, counted, append, decode)
        bias = self._logit_bias(x, masking, query, key, positions, places, counted, attention_metadata,
                                decode, indexed)
        # The gate taken by the attention call where nothing comes between it and the call (`_gated_here`).
        taken = gate if self._gated_here(gate, own_value) else None
        attention = self._attended(masking, positions, append, sinks, train, bias=bias, hidden=x,
                                   prologues=prologues, gate=taken)
        return self._output(attention, None if taken is not None else gate, B, S, own_value, progress)

    def _placed_heads(self, query, key, value, positions, places, rotary_positions, tokens, deferred: bool,
                      decode: bool, kv_store) -> tuple[jax.Array, jax.Array, tuple[Hook, Hook] | None]:
        """The call's query and keys rotated at their places and normed after it where the layer norms so,
        with the prologues that take their norm and rotation where the call defers them (`_defers`,
        `_prologues`); nGPT's rotated heads; the keys handed to a sharing layer's store post-norm and
        post-rope, as the reference hands them (modeling_gemma4.py, Gemma4TextAttention); and the query
        tuned (`_tuned`)."""
        prologues = None
        if deferred:
            freqs_cos, freqs_sin = self._rotary_angles(rotary_positions, query, tokens, places)
            query, key, prologues = self._prologues(query, key, freqs_cos, freqs_sin, query.shape[1])
        else:
            query, freqs_cos, freqs_sin = self._placed_query(query, rotary_positions, places,
                                                             None if decode else tokens)
        if not self.ctx.kv_shared:
            if freqs_cos is not None and freqs_sin is not None and prologues is None:
                key = rotate(self._turned(key), freqs_cos, freqs_sin, pairs=self.rotary_pairs)
            if self.qk_norm_after_rotary:
                key = self.k_norm(key, axes=KV_HEADS)
            if self.ctx.ngpt is not None:
                query, key = self._ngpt_rotated(self.ctx.ngpt, query, key)
            if kv_store is not None and self.ctx.kv_store_key is not None:
                kv_store[self.ctx.kv_store_key] = (key, value, positions, places, {})
        return self._tuned(query, places), key, prologues

    def _logit_bias(self, x, masking: _Masking, query, key, positions, places, counted,
                    attention_metadata: AttentionMetadata | None, decode: bool, indexed: bool):
        """The bias the call's logits take, or None: ALiBi's at its keys' places, the caller's position bias,
        and a relative bias over the stream's slots, as the reference's (`get_relative_distance`): a cached
        step's write slots against the cache's, a scored row's tokens counted within their documents
        (`counted`) on both sides, whatever places the caller gives; banded where the call is `indexed` and
        nothing else biases it (`RelativeTerms`), written out over the call's own `key`s beside another
        bias."""
        bias = None
        if self.alibi:
            bias = alibi_bias(masking.key_places, self.ctx.num_heads, dtype=query.dtype)
        if attention_metadata is not None and attention_metadata.position_bias is not None:
            position_bias = attention_metadata.position_bias
            bias = position_bias if bias is None else bias + position_bias
        if self.relative_bias is None:
            return bias
        length, keys = x.shape[1], masking.key.shape[-3]
        if decode:
            query_slots, key_slots = positions, jnp.arange(keys)
        elif keys == length:
            # A scored call's keys are its own tokens: the same counted slots, whatever places its
            # visibility counts keys at (`attention_key_positions`).
            query_slots = key_slots = counted
        else:
            raise ValueError(f"{self.name}: a relative bias scores a call's own keys, and this call's "
                             f"{keys} keys are not its {length} tokens")
        relative = self._relative_bias(x, places, query_slots, key_slots, banded=indexed and bias is None)
        return relative if bias is None else bias + dense_bias(relative, key.shape[-3])

    @property
    def _whole_norm(self) -> bool:
        """Whether its q and k norms read the whole projection before the head split, OLMo 3's scope
        (modeling_olmo3.py:162-163, :178-179), where Qwen3 and the Gemmas norm each head after it,
        which the reference marks "unlike olmo, only on the head dim" (modeling_qwen3_moe.py:147)."""
        return self.ctx.qk_norm and self.ctx.qk_norm_scope == 'projection'

    @property
    def input_sites(self) -> tuple[str, ...]:
        """`InputSites`: the query's input, and the keys' and values' where it projects them of its own
        (a keys-are-values layer's one input for both, a sharing layer's none)."""
        if self.ctx.kv_shared:
            return ('q',)
        return ('q', 'k') if self.ctx.k_eq_v else ('q', 'k', 'v')

    def _query(self, x, keys: bool = True, sites: Mapping[str, jax.Array] | None = None,
               normed: bool = True):
        """The query heads of `x` `[B, S, E]`, `[B, S, heads, head_dim]`, normed as the layer norms
        them and column-parallel under a tensor axis (each shard a run of whole heads); the output gate
        where it gates, else None; and the keys and values projected with the query, else None: those
        `qkv_proj` packs beside it, or, where `keys` asks for them, its own three projections' side by
        side (`joined.side_by_side`: one launch, their input gradient chained, where its selector takes
        them). The projections carry the names a remat policy saves or offloads
        (residuals.RESIDUALS). With `sites` (`MixerCall.site_inputs`) the keys and values read their own
        sites' inputs: a packed `qkv_proj` projects each distinct input by its own members' columns
        (`joined.members_apart`), and their own projections read theirs (`_projected_kv`). Without
        `normed` the per-head query norm is left to the attention call's query prologue (`_prologues`)."""
        B, S, _ = x.shape
        projected_kv = None
        group = self._group()
        if group is not None and self._packed():
            if sites is None:
                projected, key, value = group.split(self.qkv_proj(x))
            else:
                # The query's input, then the keys' and values' sites in the group's member order.
                projected, key, value = members_apart(self.qkv_proj, group,
                                                      (x, *(sites[site] for site in ('k', 'v'))))
            projected_kv = (key, value)
        elif sites is not None:
            # The keys and values project their own sites' inputs in `_projected_kv`.
            projected = self.q_proj(x)
        elif keys and group is not None and (
                plan := side_by_side((self.q_proj, self.k_proj, self.v_proj), x)) is not None:
            projected, key, value = plan()
            projected_kv = (key, value)
        else:
            projected = self.q_proj(x)
        projected = checkpoint_name(projected, Residual.Q_PROJ)
        if self._whole_norm:
            projected = self.q_norm(projected)
        gate = None
        if self.ctx.output_gate and self.gate_projection == 'query':
            # The reference views the doubled output as [.., heads, 2*head_dim]
            # and chunks it: query, then gate (modeling_qwen3_5.py:670-673).
            query, gate = jnp.split(
                projected.reshape(B, S, self.ctx.num_heads, 2 * self.ctx.head_dim),
                2, axis=-1)
        else:
            query = projected.reshape(B, S, self.ctx.num_heads, self.ctx.head_dim)
        if self.ctx.output_gate and self.gate_projection != 'query':
            gate = checkpoint_name(self.gate_proj(x), Residual.OUTPUT_GATE)
            gate = gate.reshape(B, S, self.ctx.num_heads, -1)
        if self.ctx.qk_norm and not self._whole_norm and not self.qk_norm_after_rotary and normed:
            query = self.q_norm(query, axes=HEADS)
        if self.qk_clip is not None:
            query = clipped(query, self.qk_clip.threshold, self.qk_clip.eps,
                            self.q_clip_scale if self.qk_clip.query_scale else None)
        # o_proj's sum returns to the residual placement in the block.
        return constrain(query, HEADS), gate, projected_kv

    @property
    def reads_context(self) -> bool:
        """Whether it projects keys and values of its own to read a context with (`context_keys`):
        a KV-sharing layer does not, nor one whose sinks each query projects (`projected_sinks`), which a
        context's softmax (`attend_context`) takes no query's of."""
        return not self.ctx.kv_shared and not self.projected_sinks

    @nn.nowrap
    def context_heads(self) -> tuple[int, int, int]:
        """Its key heads' count and the widths of a key and a value head, as `context_keys` gives them."""
        return self.ctx.num_kv_heads, self.ctx.head_dim, self.value_dim

    def context_query(self, x):
        """Its query heads over `x` `[B, S, E]` as it reads another sequence (`attend_context`):
        projected and normed as its own call does them, scaled to the logit scale its checkpoint asks
        for, and placed nowhere: a context has no positions to rotate by, nor a temperature a place
        tunes. With the output gate, None where it gates none."""
        query, gate, _ = self._query(x, keys=False)
        if self.qk_norm_after_rotary:
            # Normed where a rotation would have turned it, before its scale, as the layer's own call.
            query = self.q_norm(query, axes=HEADS)
        if self.ctx.attention_scale is not None:
            query = scaled(query, self.ctx.attention_scale * math.sqrt(self.ctx.head_dim))
        return query, gate

    def context_keys(self, context):
        """Its key and value heads over a context `[B, C, E]`, projected and normed as its own keys
        and values (`_projected_kv`), unrotated. A KV-sharing layer projects none of its own."""
        if self.ctx.kv_shared:
            raise ValueError("a KV-sharing layer projects no keys or values of its own to read a context "
                             "with")
        if self.short_convs is not None:
            raise ValueError("a layer convolving its keys and values over its own tokens reads no context's")
        group = self._group()
        projected = None
        if group is not None and self._packed():
            _, key, value = group.split(self.qkv_proj(context))
            projected = (key, value)
        key, value = self._projected_kv(context, self._whole_norm, projected)
        if self.qk_norm_after_rotary:
            # Normed where a rotation would have turned them, as the layer's own keys.
            key = constrain(self.k_norm(key, axes=KV_HEADS), KV_HEADS)
        return key, value

    def attend_context(self, query, gate, key, value, *, lengths, queries=None, segments=None,
                       max_segments=None, progress=None):
        """The layer's own attention of `query` heads (`context_query`) over a context's `key` and
        `value` heads (`context_keys`), each row's first `lengths` keys real (none for a row without
        context, whose read its block leaves out) and, where given, each
        query reading its own document's keys alone (`queries` `[B, S]`, `segments` `[B, C]`): its
        unit sphere under nGPT, its sinks, logit softcap and kernel, unmasked by causality, then its
        output gate and projection. A context holds no token's own value, so exclusive self
        attention excludes none."""
        if self.ctx.ngpt is not None:
            query, key = self._ngpt_rotated(self.ctx.ngpt, query, key)
        sow_context_logits(self, query, key, lengths, queries, segments)
        # A row without context reads its first slot, so its softmax stays finite: one over no keys would
        # be NaN, which the block's join drops forward but not from the gradients.
        attention = checkpoint_name(scaled_dot_product_attention(
            query, key, value, dtype=self.ctx.dtype, precision=self.ctx.precision,
            force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
            wide_logits=self.ctx.wide_logits,
            key_value_seq_lengths=jnp.maximum(lengths, 1), segment_ids=queries, key_segment_ids=segments,
            max_segments=max_segments, sinks=self.sinks, softcap=self.ctx.attn_logit_softcap),
            Residual.CONTEXT)
        B, S = query.shape[:2]
        return self._output(attention, gate, B, S, None, progress)

    @nn.nowrap
    def context_flops(self, lengths, context_lengths) -> float:
        """Its read of a context's work over rows of `lengths` tokens reading `context_lengths`
        (`attend_context`): its projections' (`context_projection_flops`) and the attention between
        them."""
        return self.context_projection_flops(lengths, context_lengths) + cross_attention_flops(
            lengths, context_lengths, self.ctx.num_heads, self.ctx.head_dim, self.value_dim)

    @nn.nowrap
    def context_projection_flops(self, lengths, context_lengths) -> float:
        """The part of its read of a context done by its own matrices: the query, gate and output
        projections over the rows of `lengths` tokens, the key and value projections over the context's
        `context_lengths`."""
        maps = self.projections()
        rows = self._dex_flops(lengths) + sum(projection_flops(lengths, *maps[name])
                                              for name in ('q_proj', 'gate_proj', 'o_proj') if name in maps)
        return rows + sum(projection_flops(context_lengths, *maps[name]) for name in ('k_proj', 'v_proj')
                          if name in maps)

    def _turned(self, heads):
        """Query or key heads in the layout their rotation reads: with
        `rotary_per_axis`, each axis's halves gathered into the head's two
        (`dew.nn.rope.axis_halves`), which moves query and key alike."""
        if not self.rotary_per_axis:
            return heads
        assert self.rotary_axes is not None  # setup refuses per-axis halves without axes
        return axis_halves(heads, self.rotary_axes)

    def _step_positions(self, key, positions, segment_ids, attention_metadata: AttentionMetadata | None,
                        decode: bool, S: int):
        """The positions the rotation and the mask read, the cache append that
        writes a decode step's keys, and a bidirectional canvas's frozen encoder
        prefix. Decoding reads positions off the cache slot; a packed batch supplies
        each token's position in its document, so RoPE restarts at boundaries.
        """
        append = None
        prefix = None
        if decode and attention_metadata is not None and attention_metadata.admitted is not None:
            return self._mixed_positions(attention_metadata.admitted, attention_metadata.valid), None, None
        if decode:
            if self.ctx.causal:
                if not self.ctx.kv_shared:
                    positions, append = open_kv_cache(
                        self, self._kv_spec(key.shape[0]), key,
                        valid=None if attention_metadata is None else attention_metadata.valid)
            elif self.ctx.kv_shared:
                raise ValueError(
                    "a bidirectional canvas over a cache shares no keys across "
                    "layers: a sharing layer owns no cache of its own")
            elif not self.has_variable("cache", "cached_key"):
                raise ValueError(
                    "a bidirectional canvas has no KV cache of its own: prefill "
                    "the prompt with the causal model first")
            else:
                # The encoder's frozen prefix: positions continue past it, and
                # the decoder never writes it back.
                prefix = self.get_variable("cache", CURSOR)
                positions = prefix[:, None] + jnp.arange(S)
        elif positions is None and not self.ctx.kv_shared:
            positions = jnp.arange(S)
        elif not self.ctx.kv_shared:
            positions = jnp.asarray(positions)
        return positions, append, prefix

    def _mask_kernel(self, query, key, decode: bool) -> AttentionImpl:
        """The kernel a call that builds its mask runs: xla
        (`kernel_for_materialized_mask`), except a cache call over several
        queries (a prefill, a verified draft) where cuDNN takes the mask
        (`mask_kernel`); an explicit 'xla' stays xla. That call runs
        forward only, where cuDNN takes the mask as its additive bias with
        none of the backward's refusals: 8 prompts of 256 at Qwen3-0.6B's
        widths took 4.0 against xla's 6.2 ms over 28 layers on an RTX 4080.
        It rounds elsewhere, so the prefill is not bitwise xla's: its RMS
        distance from an fp32 forward is 1.04 times xla's on Qwen3-0.6B and
        1.00 on 1.7B (tests/reference_error.py allows 2), and greedy rows part
        only at bf16 near-ties (docs/performance.md)."""
        return mask_kernel(chosen_attention(), query, key, as_bias=decode and query.shape[1] > 1,
                           dtype=self.ctx.dtype, precision=self.ctx.precision,
                           force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                           softcap=self.ctx.attn_logit_softcap,
                           sinks=bool(self.ctx.attention_sinks) or self.projected_sinks,
                           wide_logits=self.ctx.wide_logits)

    def _prefixed(self, query, key, value, places, prefix, attention_metadata: AttentionMetadata | None):
        """A bidirectional canvas's call over its encoder's frozen prefix and its own tokens: the query and
        the keys and values joined, the real keys `[B, alloc + S]` the kernel reads beside the call (its key
        validity, no dense mask) and the keys' places. Every canvas query reads the same retained encoder
        keys and all canvas keys (modeling_diffusion_gemma.py:1399-1401); a local layer retains the last
        window-1 prefix keys. The encoder's keys are read from its cache in whatever layout keeps them
        (`KVStore.read`: paged, quantized, its keys in the layout's rotation, which the canvas's queries
        and keys take too, as a sharing layer's do)."""
        B, S = query.shape[:2]
        store = KVStore.open(self, self._kv_spec(B))
        cached_key, cached_value = store.read()
        rotation = self.ctx.kv_cache.key_rotation(self.ctx.head_dim)
        if rotation is not None:
            query, key = rotated(query, rotation), rotated(key, rotation)
        alloc = cached_key.shape[-3]
        valid_prefix = cached_validity(self, alloc)
        if self.ctx.sliding_window is not None:
            retained = jnp.arange(alloc)[None, :] > prefix[:, None] - self.ctx.sliding_window
            valid_prefix = valid_prefix & retained
        canvas_valid = (jnp.ones((B, S), bool)
                        if attention_metadata is None or attention_metadata.valid is None
                        else attention_metadata.valid)
        key_places = (jnp.concatenate([store.read_places(), jnp.broadcast_to(places, (B, S))], axis=-1)
                      if self._reads_places else jnp.arange(alloc + S))
        return (query, jnp.concatenate([cached_key.astype(key.dtype), key], axis=-3),
                jnp.concatenate([cached_value.astype(value.dtype), value], axis=-3),
                jnp.concatenate([valid_prefix, canvas_valid], axis=-1), key_places)

    def _masking(
        self,
        query,
        key,
        value,
        positions,
        places,
        held,
        rotary_positions,
        append,
        prefix,
        kv_len: int,
        kv_store,
        segment_ids,
        attention_metadata: AttentionMetadata | None,
        decode: bool,
    ) -> _Masking:
        """What the kernel reads beside the rotated query and keys: the keys
        and values with the cache's or the prefix's joined, and the causal
        flag, window, mask, document ids, block groups, kernel and key places the
        layer's visibility comes to (the canvas prefix, a shared or cached decode
        step, packed documents, metadata, a pairwise mask, a chunk). `places` are
        the queries' places counted over their documents' tokens
        (`counted_places`), and `held` a sharing layer's keys' places and groups (`_kept_groups`)."""
        B, S = query.shape[:2]
        causal, mask, documents, implementation = self.ctx.causal, None, None, chosen_attention()
        # An uncached call's keys are its own tokens; a cached call's are at the places and in the groups
        # their cache keeps beside them where the layer reads them (`Append.places`, `_kept_groups`),
        # else at their slots, which nothing reads.
        key_places, history = places, {}
        # A bidirectional layer windows only where its kind keeps the window on
        # both sides; DiffusionGemma's decoder reads its whole canvas
        # (modeling_diffusion_gemma.py:1399-1401), and its prefix branch below
        # bounds the cached keys itself.
        window = (None if decode or not (causal or self.ctx.bidirectional_window)
                  else self.ctx.sliding_window)
        cursor = starts = None  # the decode mask the kernels stand in for, when this call builds it
        prefix_valid = None
        if prefix is not None:
            query, key, value, prefix_valid, key_places = self._prefixed(query, key, value, places, prefix,
                                                                         attention_metadata)
            causal, window = False, None
        elif self.ctx.kv_shared and decode:
            # The provider's stashed keys carry the full history, read as its own cache is.
            key_places, history = held
            if S == 1:
                (mask, _), causal = self._decode_masks(positions, B, kv_len, None, history), False
            else:
                last = jnp.max(jnp.asarray(positions).reshape(B, S), axis=-1, keepdims=True)
                documents, causal, window = self._cached_call(positions, history,
                                                              jnp.arange(kv_len)[None, :] <= last,
                                                              named=segment_ids is not None)
            # A quantized provider stashed its keys in the cache's rotation.
            rotation = self.ctx.kv_cache.key_rotation(self.ctx.head_dim)
            if rotation is not None:
                query = rotated(query, rotation)
        elif append is not None:
            (query, key, value, history, key_places, mask, starts, cursor, documents, causal,
             window) = self._appended(query, key, value, positions, places, append, kv_store, segment_ids,
                                      attention_metadata, (causal, window))
        elif segment_ids is not None and not self._one_document_a_row(attention_metadata, causal, prefix,
                                                                      append, decode):
            # Attention stays inside each packed document. The ids travel to
            # the kernel beside the causal flag and the window: splash compares
            # them per block, and every other kernel builds the document mask
            # from them (`attention_kernel`).
            documents = segment_ids
        groups = _Groups() if prefix is not None else self._key_groups(attention_metadata, history, decode, S)
        if self._reads_whole_blocks(attention_metadata, prefix, append, decode):
            causal, window, groups = False, None, groups._replace(block_groups=None)
        # Over the keys the call reads (the cache's or the prefix's joined), decided only where it is taken.
        masked = functools.partial(self._mask_kernel, query, key, decode)
        cached = isinstance(documents, CrossDocuments)
        if (cached or groups != _Groups()) and chosen_attention() != 'auto':
            implementation = masked()  # a named kernel's handoff (`_mask_kernel`)
        valid = prefix_valid
        if prefix is None and self._restricts_visibility(attention_metadata, decode, causal) and not cached:
            # A decode step's mask and a cache call's documents hold the rows' validity; an uncached
            # call's real keys reach the kernel beside the rest, its window counting real tokens.
            valid = None if decode or attention_metadata is None else attention_metadata.valid
            if decode or chosen_attention() != 'auto':
                implementation = masked()
        runs = query_places = None
        # A cached call's forks follow its row's cache, from the document it continues (`fork_anchor`).
        anchor = None
        anchor = self._fork_anchor(attention_metadata, positions, history, B, S, decode)
        own, implementation = self._overridden(attention_metadata, rotary_positions, B, S, key.shape[-3],
                                               key_places, implementation, masked, decode, anchor)
        query_slots = None
        if own is not None:
            mask, runs, window, key_places, query_places, valid = own
            # The call's runs are its visibility, each token's own group reached (`fork_runs`).
            causal, documents, places = False, None, key_places if query_places is None else query_places
            groups, query_slots = _own_groups(groups, attention_metadata, anchor, B, S, decode)
        elif attention_metadata is not None and attention_metadata.key_valid is not None:
            # The call's keys' validity alone hides the keys it marks out from every query of the layer's own
            # visibility (row 4771): a mask's keys taken from it (a decode step's or a prefix's, read by the
            # masked kernel), else read by the kernel beside the rest.
            mask, valid, implementation = self._key_validity(
                self._keys_valid(attention_metadata, B, key.shape[-3]), mask, valid, implementation, masked)
        if self.ctx.attention_chunk is not None:
            mask = self._chunked(mask, documents, causal, window, valid, runs, groups, places, key_places, S,
                                 key.shape[-3], query_slots=query_slots)
            causal, window, documents, groups, valid, runs = False, None, None, _Groups(), None, None
            implementation = masked()
        # A cache call's one document a row bounds its documents; one naming them, its cache's numbering,
        # none a call states (no varlen kernel's offsets take it).
        max_segments = (None if documents is None or (isinstance(documents, CrossDocuments)
                                                      and segment_ids is not None)
                        else 1 if isinstance(documents, CrossDocuments)
                        else coordinates_of(attention_metadata, B, S).max_segments)
        return _Masking(query, key, value, causal, window, mask, documents, max_segments, implementation,
                        cursor, starts, key_places, groups, valid, runs, query_places, query_slots)

    def _fork_anchor(self, metadata: AttentionMetadata | None, positions, history: dict, batch: int,
                     length: int, decode: bool) -> tuple[jax.Array, jax.Array] | None:
        """Where a cached call's forks follow its row's cache, from the document it continues (`fork_anchor`),
        or None for a call of no forks or no cache."""
        if not decode or metadata is None or metadata.forks is None:
            return None
        if DOCUMENTS not in history:
            raise ValueError(f"{self.name}: a cached call over forks continues its row's cache, which this "
                             "call reads none of")
        return fork_anchor(jnp.asarray(positions).reshape(batch, length), history[DOCUMENTS])

    def _appended(self, query, key, value, positions, places, append, kv_store, segment_ids,
                  attention_metadata: AttentionMetadata | None, visibility: tuple):
        """A cached call's keys and values with the cache's joined (`append`), the history they keep, their
        places, and what the call reads of them: a decode step's mask and starts (the mask its cursor too),
        or several tokens' documents, causality and window over the keys their rows held, each else as
        `visibility` `(causal, window)` gives it; the joined keys stashed for a sharing layer."""
        B, S = query.shape[:2]
        causal, window = visibility
        mask = starts = cursor = documents = None
        key, value = append(key, value)
        query = append.query(query)
        history = {**self._kept_groups(append, attention_metadata), DOCUMENTS: append.documents(segment_ids)}
        if S == 1:
            # A step reads its own document's keys alone, as the cache numbers it (`KVCache.documents`): one
            # naming none continues its row's last, so a row prefilled packed reads that document, never an
            # earlier one, whatever the caller passes.
            (mask, starts), causal = self._decode_masks(
                positions, B, key.shape[-3], cached_validity(self, key.shape[-3]), history), False
            cursor = mask
        else:  # several tokens appended after the keys their rows held
            documents, causal, window = self._cached_call(positions, history,
                                                          cached_validity(self, key.shape[-3]),
                                                          named=segment_ids is not None)
        key_places = append.places(places) if self._reads_places else jnp.arange(key.shape[-3])
        if kv_store is not None and self.ctx.kv_store_key is not None:
            kv_store[self.ctx.kv_store_key] = (key, value, positions, key_places, history)
        return query, key, value, history, key_places, mask, starts, cursor, documents, causal, window

    @staticmethod
    def _keys_valid(metadata: AttentionMetadata | None, batch: int, keys: int) -> jax.Array | None:
        """The call's keys' validity `[B, keys]` (`AttentionMetadata.key_valid`), None where it states
        none."""
        if metadata is None or metadata.key_valid is None:
            return None
        key_valid = jnp.asarray(metadata.key_valid)
        if key_valid.shape != (batch, keys) or key_valid.dtype != jnp.bool_:
            raise ValueError("attention_key_valid must be boolean [B, keys]")
        return key_valid

    def _key_validity(self, key_valid, mask, valid, implementation: AttentionImpl,
                      masked: Callable[[], AttentionImpl]):
        """A call's keys' validity `key_valid` `[B, keys]` (`_keys_valid`) beside the layer's own
        visibility: the `mask` its keys are taken from where it has one (its kernel the masked one,
        `masked()`), else joined to the `valid` keys the kernel reads, each only where both are. Returns the
        mask, the validity and the kernel."""
        if mask is not None:
            return mask & key_valid[:, None, None, :], valid, masked()
        return None, key_valid if valid is None else jnp.asarray(valid, bool) & key_valid, implementation

    def _chunked(self, mask, documents, causal, window, valid, runs, groups: _Groups, places, key_places,
                 queries: int, keys: int, query_slots=None):
        """A chunked layer's visibility as one mask (`dense_visibility`): the call's, each of its `queries`
        and `keys` in the chunk of its place, the queries' `places` and the keys' `key_places`."""
        return dense_visibility(mask, documents, causal, window, valid, runs, places, key_places, queries,
                                keys, self.ctx.attention_chunk, block_groups=groups.block_groups,
                                image_groups=groups.image_groups, query_slots=query_slots)

    def _selected(self, masking: _Masking, x, rotary_positions, places, append, decode: bool) -> _Masking:
        """`masking` reading each query's keys QSA picks among those it sees (`dew.nn.qsa`), as one mask.
        A cached call keeps the indexer's raw keys and their rotary places at its keys' slots."""
        B, S = x.shape[:2]
        query, raw = self.indexer(x)
        cos, sin = self._rotary_angles(rotary_positions, query)
        query = rotate(query, cos, sin)
        # A token's rotary place, or under M-RoPE its place on each axis `[B, S, 3]`.
        rotary = jnp.asarray(rotary_positions, jnp.int32)
        rotary = jnp.broadcast_to(rotary, (B, S, *rotary.shape[2:]) if rotary.ndim == 3 else (B, S))
        keys, key_places = raw, rotary
        if append is not None:
            held = cache_variables(self, self._indexed(B))
            total = held[INDEX_KEYS].value.shape[1]
            rows = jnp.arange(B)[:, None]
            slots = jnp.where(append.positions >= 0, append.positions, total)
            written_as(INDEX_KEYS, held[INDEX_KEYS].value.dtype, raw.dtype)
            # A text token's M-RoPE place is the same on each axis the cache keeps.
            axes = held[INDEX_PLACES].value.shape[2:]
            placed = jnp.broadcast_to(rotary[..., None] if rotary.ndim == 2 and axes else rotary,
                                      (B, S, *axes))
            kept(held[INDEX_KEYS], held[INDEX_KEYS].value.at[rows, slots].set(raw, mode='drop'), INDEX_KEYS)
            kept(held[INDEX_PLACES], held[INDEX_PLACES].value.at[rows, slots].set(placed, mode='drop'),
                 INDEX_PLACES)
            keys, key_places = held[INDEX_KEYS].value, held[INDEX_PLACES].value
        groups = masking.groups
        visible = dense_visibility(masking.mask, masking.documents, masking.causal, masking.window,
                                   masking.valid, masking.runs, places, masking.key_places, S, keys.shape[1],
                                   None, block_groups=groups.block_groups, image_groups=groups.image_groups,
                                   query_slots=masking.query_slots)
        visible = jnp.broadcast_to(visible, (B, 1, S, keys.shape[1]))[:, 0]

        def turn(blocks, first):
            at = first.reshape(*first.shape, *(1,) * (key_places.ndim - 2))
            cos, sin = self._rotary_angles(jnp.take_along_axis(key_places, at, axis=1), blocks)
            return rotate(blocks, cos, sin)

        assert self.qsa is not None
        selected = qsa_selection(self.qsa, query, keys, visible, turn, self.indexer)
        kernel = self._mask_kernel(masking.query, masking.key, decode)
        return masking._replace(mask=selected[:, None], causal=False, window=None, documents=None,
                                max_segments=None, valid=None, runs=None, groups=_Groups(), cursor=None,
                                starts=None, implementation=kernel, query_places=None)

    def _overridden(self, metadata: AttentionMetadata | None, rotary_positions, B: int, S: int, keys: int,
                    key_places, implementation: AttentionImpl, masked: Callable[[], AttentionImpl],
                    decode: bool, anchor: tuple[jax.Array, jax.Array] | None = None):
        """A call's own visibility (`call_visibility`), None where it states none, and the kernel it takes:
        a mask's the masked one (`masked()`), as a cached call's or a named kernel's runs do; an uncached
        call's runs the one the layer chooses ('auto')."""
        own = None if metadata is None else call_visibility(
            metadata, rotary_positions, batch=B, queries=S, keys=keys, key_places=key_places,
            sliding_window=self.ctx.sliding_window, cached=decode, anchor=anchor, groups=self._group_fields())
        if own is not None and (own.mask is not None or decode or chosen_attention() != 'auto'):
            implementation = masked()
        return own, implementation

    @property
    def _reads_places(self) -> bool:
        """Whether the layer reads its keys' places, a chunk or ALiBi, so its cache keeps them."""
        return self.ctx.attention_chunk is not None or self.alibi

    def _attended(self, masking: _Masking, positions, append, sinks, train: bool, *, bias=None,
                  hidden=None, prologues: tuple[Hook, Hook] | None = None, gate=None):
        """The attention output through the kernel the masking chose: the
        paged kernel or a per-row key count for a plain decode step, the
        general kernel otherwise, with the per-head logit maxima sown for
        QK-Clip when a caller opened that collection. `hidden` is the layer's
        input before its projections, which a selection that reads it takes
        (`dew.nn.block_sparse`'s MSA index branch); this kernel reads none of it. `prologues`, the query's
        and keys' (`_prologues`), reach the general kernel's call, which takes them on its every route; a
        `gate` (`_gated_here`) its output hook (`_gate_hook`), or past a plain decode step, which no attention
        call takes."""
        del hidden
        query_prologue, key_prologue = (None, None) if prologues is None else prologues
        output_hook = None if gate is None else self._gate_hook(gate)
        (query, key, value, causal, window, mask, documents, max_segments, implementation, cursor, starts,
         key_places, groups, valid, runs, query_places, query_slots) = masking
        B, S = query.shape[:2]
        # The call's spans past its causal flag, window, mask and documents, as the kernel reads them: its
        # groups, and its real keys with the places its window counts.
        blocks, images = groups.block_groups, groups.image_groups
        # A window counts the keys' places; with none the kernel reads none (`scaled_dot_product_attention`),
        # and a call's keys may outnumber its queries (a canvas over its encoder's prefix, `_prefixed`).
        held = (None if (valid is None and runs is None) or window is None
                else key_places if query_places is None else (query_places, key_places))
        # The per-head maxima the QK-Clip reads. Computed only when a caller
        # opened the collection; the plain forward leaves it closed and its
        # leaves bitwise identical.
        sowing = self._sows
        if sowing:
            # Over the keys the call sees, as its spans say them (`visibility_mask`).
            seen = visibility_mask(S, key.shape[-3], causal, window, mask, documents, block_groups=blocks,
                                   image_groups=images, key_valid=valid, key_runs=runs, places=held,
                                   query_slots=query_slots)
            # Beside a context this call read through the same projections first (`attend_context`).
            found = with_context_logits(self, max_attention_logits(query, key, mask=seen,
                                                                   bias=dense_bias(bias, key.shape[-3])))
            self.sow(QK, "max_logits", found)
            self.sow(QK, "kv_heads", jnp.asarray(key.shape[-2]))
            self.sow(QK, "head_dim", jnp.asarray(query.shape[-1]))
        if self.ctx.attention_dropout_rate and train:
            return checkpoint_name(scaled_dot_product_attention(
                query, key, value, dtype=self.ctx.dtype, precision=self.ctx.precision,
                force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                wide_logits=self.ctx.wide_logits, causal=causal,
                sliding_window=window, mask=mask, bias=bias, sinks=sinks, softcap=self.ctx.attn_logit_softcap,
                segment_ids=documents,
                block_groups=blocks, image_groups=images, key_valid=valid, key_runs=runs, places=held,
                query_slots=query_slots, dropout_rate=self.ctx.attention_dropout_rate,
                dropout_rng=self.make_rng("dropout"),
                deterministic=False, query_prologue=query_prologue, key_prologue=key_prologue,
                output_hook=output_hook), Residual.CONTEXT)
        # A chunk or metadata mask replaces `cursor` and keeps the gather; a window the kernels read
        # as each row's first key (`starts`).
        plain_step = (append is not None and mask is cursor and S == 1 and bias is None and not sowing
                      and not self.projected_sinks)
        assert not (plain_step and prologues), "a cached step's heads are rotated as its cache keeps them"
        if plain_step:
            at = jnp.asarray(positions).reshape(B, S)[:, 0]
            reads = _decode_reads(at)
            step = functools.partial(self._plain_step, append, query, key, value, at, reads, sinks=sinks)
            if starts is not None and (self.ctx.sliding_window is None
                                       or self.ctx.sliding_window >= key.shape[-3]):
                # A start that is the row's own document's alone (`_decode_masks`) narrows only a row
                # holding several: a step whose rows hold one each runs as an unstarted step, through
                # the kernels a start turns away (a TPU's paged kernel, cuDNN's). Where its kernel takes
                # the start, a start of 0 narrows nothing and the step runs as given: no branch, whose
                # predicate the host waited on each layer of each step (57% of a GH200's decode samples,
                # row 6107), nor a second kernel compiled.
                started, unstarted = (self._step_route(append, query, key, value, reads, given, sinks)
                                      for given in (starts, None))
                if started.kernels == unstarted.kernels:
                    attention = step(self, starts, route=started)
                else:
                    attention = nn.cond(jnp.any(starts > 0),
                                        lambda module: step(module, starts, route=started),
                                        lambda module: step(module, None, route=unstarted), self)
            else:
                attention = step(self, starts)
            if gate is not None:
                attention = gated(attention, gate, self.ctx.output_gate_activation)
        else:
            attention = checkpoint_name(scaled_dot_product_attention(
                query, key, value, dtype=self.ctx.dtype, precision=self.ctx.precision,
                force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                implementation=implementation, wide_logits=self.ctx.wide_logits, causal=causal,
                sliding_window=window, mask=mask, bias=bias, sinks=sinks,
                softcap=self.ctx.attn_logit_softcap, segment_ids=documents, max_segments=max_segments,
                block_groups=blocks, image_groups=images, key_valid=valid, key_runs=runs, places=held,
                query_slots=query_slots, query_prologue=query_prologue, key_prologue=key_prologue,
                output_hook=output_hook), Residual.CONTEXT)
        return attention

    @staticmethod
    def _plain_step(append, query, key, value, positions, reads, module, starts, *, sinks,
                    route: _StepRoute | None = None):
        """A plain decode step of `module` (the layer): through the paged kernel where its device's takes
        the step (`_paged_kernel`), else through the layer's attention (`_decode_attention`), from each
        row's first key `starts` where given; as `route` decided it where given (`_step_route`), reported
        here."""
        if route is None:
            kernel = (None if append is None else
                      module._paged_kernel(append.store, query[:, 0], starts is not None, sinks is not None))
        else:
            kernel = (None if route.paged is None
                      else append.store.paged_of(generation.published(route.paged)))
        if kernel is not None:
            return module._paged(append, kernel, query, positions, starts, sinks)
        return module._decode_attention(query, key, value, reads, starts, sinks,
                                        route=None if route is None else route.gathered)

    def _mixed_positions(self, admitted: Admitted, valid) -> jax.Array:
        """Each token's slot in its row, `[1, tokens]`, -1 for padding: a
        decoding row's token at its cursor, a prompt's after its row's start."""
        refusal = mixed_attention_refusal(self.ctx, alibi=self.alibi)
        if refusal is not None:
            raise ValueError(f"a mixed serving step needs plain attention; {self.name}: {refusal}")
        return mixed_positions(self.get_variable("cache", CURSOR), admitted, valid)

    def _mixed_attended(self, query, key, value, positions, metadata: AttentionMetadata):
        """A mixed call's attention: every valid token's keys and values go
        into its row of the cache, then each decoding row's query reads its
        row as a decode step does, and each prompt's queries read their row
        up to their own slot. Its rows' caches are its whole visibility, so a
        call that also carries a field of its own visibility (`honours`) is
        refused by name rather than run without it."""
        carried = self._unhonoured(metadata, "mixed")
        if carried:
            raise ValueError(f"{self.name}: a serving step's mixed call reads each row's cache as a decode "
                             f"step does, and takes no {', '.join(carried)}")
        admitted = metadata.admitted
        assert admitted is not None
        # A mixed call continues the rows its server opened, the cursor among them.
        index = self.variable("cache", CURSOR)
        store = KVStore.open(self, self._kv_spec(index.value.shape[0]))
        rows, pieces = index.value.shape[0], admitted.slots.shape[0]
        width = (query.shape[1] - rows) // pieces
        positions = positions[0]
        if admitted.tables is not None:
            # A paged row reads and writes through the pages its admission assigned.
            self.put_variable("cache", TABLE, self.get_variable("cache", TABLE).at[admitted.slots].set(
                admitted.tables, mode="drop"))
        token_rows = jnp.concatenate([jnp.arange(rows), jnp.repeat(admitted.slots, width)])
        # The call's tokens' groups of the fields the layer reads whole, kept beside their keys (`GROUPS`).
        groups = {name: jnp.asarray(getattr(metadata, name), jnp.int32)[0] for name in self._group_fields()
                  if getattr(metadata, name) is not None}
        store.write_tokens(key[0], value[0], token_rows, positions, groups)
        prompt = positions[rows:].reshape(pieces, width)
        kept(index, mixed_counts(index.value, admitted, positions[None]), CURSOR)
        # A cache keeping its keys rotated (an int8 one's) is read by queries in the same rotation.
        rotation = self.ctx.kv_cache.key_rotation(self.ctx.head_dim)
        if rotation is not None:
            query = rotated(query, rotation)
        # A windowed layer's window where it narrows the cache: each decoding row from its first key under
        # it (`_decode_masks`, a block read whole from its start), each piece's query over its own window.
        window = self.ctx.sliding_window
        window = None if window is None or window >= self.ctx.max_seq_len else window
        history = {name: store.read_groups(name)[:rows] for name in groups}
        starts = (None if window is None else
                  self._decode_masks(positions[:rows, None], rows, self.ctx.max_seq_len, None, history)[1])
        # A piece reading its groups whole sees its group's keys past its own slot (`visibility_mask`), which
        # the work list's spans, each its query's slot, do not state: its keys by the mask below.
        if not groups and self._one_work_list(store, query):
            return self._worked(store, query, index.value, positions[:rows], prompt, admitted.slots, starts,
                                window)
        reads = held_reads(index.value, positions[:rows])
        kernel = self._paged_kernel(store, query[0, :rows], windowed=starts is not None,
                                    sunk=self.sinks is not None)
        if kernel is not None:
            decoded = store.decode(query[0, :rows], reads, kernel, self.ctx.attn_logit_softcap, starts,
                                   self.sinks)
            decoded = checkpoint_name(decoded[:, None], Residual.CONTEXT)
        else:
            decoded = self._decode_attention(query[0, :rows, None], *store.read(),
                                             _decode_reads(positions[:rows]), starts, self.sinks)
        queries = query[0, rows:].reshape(pieces, width, *query.shape[2:])
        # A piece over a quantized or rotated cache reads its keys as the cache keeps them, from its row,
        # as its own prefill reads them back (`KVStore.read_rows`).
        if admitted.continuing or self.ctx.kv_cache.quantized is not None or rotation is not None:
            # A padding piece's row is past the cache's; it reads row 0 and is never drawn from.
            held = jnp.where(admitted.slots < rows, admitted.slots, 0)
            keys, values = store.read_rows(held)
            real, slots = filled_slots(index.value[held], self.ctx.max_seq_len), prompt
            key_groups = {name: store.read_groups(name)[held] for name in groups}
        else:
            # A piece that starts its row reads only its own keys, in its own order.
            keys, values = (x[0, rows:].reshape(pieces, width, *x.shape[2:]) for x in (key, value))
            real = prompt >= 0
            slots = jnp.where(real, jnp.arange(width, dtype=jnp.int32), -1)
            key_groups = {name: held[rows:].reshape(pieces, width) for name, held in groups.items()}
        prefill = functools.partial(
            scaled_dot_product_attention, queries, keys, values, dtype=self.ctx.dtype,
            precision=self.ctx.precision, force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
            softcap=self.ctx.attn_logit_softcap, sinks=self.sinks)
        blocks, images = key_groups.get("block_groups"), key_groups.get("image_groups")
        if chosen_attention() == 'template':
            # A negative query slot reads nothing, as in the work list. These are the piece's own
            # coordinates; _mixed_attended refuses an additional arbitrary mask before writing the cache.
            prefilled = prefill(implementation='template', causal=True, sliding_window=window,
                                key_valid=real, query_slots=slots, block_groups=blocks, image_groups=images)
        else:
            keep = visibility_mask(width, keys.shape[1], causal=True, sliding_window=window, key_valid=real,
                                   query_slots=slots, block_groups=blocks, image_groups=images)
            # A padding query reads one key, so its (unused) output stays finite.
            keep = keep | ((prompt < 0)[:, None, :, None] & (jnp.arange(keep.shape[-1]) == 0))
            prefilled = prefill(implementation=self._mask_kernel(queries, keys, decode=True), mask=keep)
        return jnp.concatenate([decoded.reshape(1, rows, *decoded.shape[2:]),
                                prefilled.reshape(1, -1, *prefilled.shape[2:])], axis=1)

    def _one_work_list(self, store: KVStore, query) -> bool:
        """Whether a mixed call's attention runs as one work list through the attention template (`_worked`):
        where no quantized model's rule owns the call's products (`AttentionCase.quantized`: the work list's
        decode forms them whole, past the rule), the attention selector takes the template for the call's
        queries over its cache (`attention_kernels.ATTENTION`) and the template reads the cache's rows
        (`KVStore.attends_rows`)."""
        if not store.attends_rows(query, self.ctx.attn_logit_softcap):
            return False
        keys = jax.ShapeDtypeStruct((1, self.ctx.max_seq_len, self.ctx.num_kv_heads, self.ctx.head_dim),
                                    query.dtype)
        case = attention_case(query, keys, dtype=self.ctx.dtype, precision=self.ctx.precision,
                              force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                              softcap=self.ctx.attn_logit_softcap, named=chosen_attention())
        return case.quantized is None and select(ATTENTION, case).kernel == 'template'

    def _worked(self, store: KVStore, query, index, positions, prompt, slots, starts=None,
                window: int | None = None) -> jax.Array:
        """A mixed call's attention as one work list (ledger 3623): its decoding rows' one query each and its
        prompt pieces' queries, a batch row each, `[rows + pieces, W]`, through the attention template's
        decode over the cache's rows where they lie (`KVStore.attend_rows`): a decoding row over its row's
        filled slots (`held_reads`) from its window's first key (`starts`), a piece's query over its row's
        slots up to its own (its prefix and its own earlier keys, written this step) within the layer's
        `window`, a padding query over none, each head from its sink where the layer has them. No mask, no
        row copied."""
        from dew.nn.kernels.templates import attention as template

        rows, (pieces, width) = index.shape[0], prompt.shape
        # A padding piece's row is past the cache's; it reads row 0 over no key.
        sources = jnp.concatenate([jnp.arange(rows, dtype=jnp.int32), jnp.where(slots < rows, slots, 0)])
        decoding = jnp.pad(query[0, :rows, None], ((0, 0), (0, width - 1), (0, 0), (0, 0)))
        queries = jnp.concatenate([decoding, query[0, rows:].reshape(pieces, width, *query.shape[2:])])
        decoded = jnp.zeros((rows, width), jnp.int32).at[:, 0].set(held_reads(index, positions))
        ends = jnp.concatenate([decoded, jnp.where(prompt >= 0, prompt + 1, 0)])
        firsts = jnp.zeros_like(ends)
        if window is not None:
            firsts = jnp.concatenate([jnp.zeros((rows, width), jnp.int32).at[:, 0].set(starts),
                                      jnp.maximum(ends[rows:] - window, 0)])
        spans = template.KeySpans(firsts, ends, None, None, keys=self.ctx.max_seq_len)
        out = store.attend_rows(queries, spans, sources, self.ctx.attn_logit_softcap, self.sinks)
        return jnp.concatenate([out[:rows, :1].reshape(1, rows, *out.shape[2:]),
                                out[rows:].reshape(1, pieces * width, *out.shape[2:])], axis=1)

    def _step_route(self, append, query, key, value, reads, starts, sinks) -> _StepRoute:
        """The route a plain decode step (`_plain_step`) takes from `starts`, decided and reported nowhere:
        its pool's paged kernel's (`KVStore.paged_route`), and where none takes the step its attention
        call's (`dispatched_route`)."""
        paged = (None if append is None else
                 self._paged_route(append.store, query[:, 0], starts is not None, sinks is not None))
        if paged is not None and append.store.paged_of(paged) is not None:
            return _StepRoute(paged, None)
        call = self._decode_call(reads, starts, sinks)
        return _StepRoute(paged, dispatched_route(query, key, value, **call))

    def _decode_call(self, reads, starts, sinks) -> dict:
        """A decode step's attention call past its operands (`_decode_attention`)."""
        return {"dtype": self.ctx.dtype, "precision": self.ctx.precision,
                "force_fp32_for_softmax": self.ctx.force_fp32_for_softmax, "causal": False,
                "softcap": self.ctx.attn_logit_softcap, "sinks": sinks,
                "key_value_seq_lengths": reads, "key_value_seq_starts": starts}

    def _decode_attention(self, query, key, value, reads, starts=None, sinks=None, route=None):
        """One query a row `[rows, 1, heads, head_dim]` over its row of the
        cache, reading its first `reads` `[rows]` keys (`_decode_reads`), from
        each row's first key under the layer's window, `starts` `[rows]`
        where it has one, with the layer's `sinks` `[heads]` where it has them.

        The cache is compact, so a decode query reads the filled slots
        before its own: a key count per row, which cuDNN takes as its
        padding lengths (`scaled_dot_product_attention`) and every other
        kernel builds `cursor` from again. With the mask built here, 'auto'
        went to xla's two dense dots over the whole cache: 1.00 against
        cuDNN's 0.30 ms a layer at 128 rows on an RTX 4080. A row whose
        query is padding reads one key, so its (unused) output stays finite
        as the masked kernels leave it.
        """
        # The core reads each key head's query heads as its query positions
        # (`decode_geometry.grouped_query`).
        attention = scaled_dot_product_attention(query, key, value, route=route,
                                                 **self._decode_call(reads, starts, sinks))
        return checkpoint_name(attention, Residual.CONTEXT)

    def _paged_kernel(self, store, query, windowed: bool, sunk: bool = False) -> PagedKernel | None:
        """The paged kernel a decode step's query `[rows, heads, head_dim]` reads the pool `store` through
        (`KVStore.decode`), as the paged selector chooses it (`PAGED`) for the step's one case
        (`KVStore.case`: the pool's widths, the layer's arithmetic and implementation), reported as the
        step's route; None where it reads the gathered rows through the layer's attention, as a compact
        cache keeps no pages. A
        `windowed` step reads each row from its window's first key; a `sunk` one has sinks. A compact
        quantized cache's codes read as they lie where the template's decode takes them
        (`template_quantized`), no dequantized copy of the cache a step."""
        route = self._paged_route(store, query, windowed, sunk)
        return None if route is None else store.paged_of(generation.published(route))

    def _paged_route(self, store, query, windowed: bool, sunk: bool) -> Route | None:
        """`_paged_kernel`'s route, reported nowhere (`KVStore.paged_route`), None where the cache keeps no
        pages."""
        if store.layout.page_size is None and store.layout.quantized is None:
            return None
        return store.paged_route(query, softcap=self.ctx.attn_logit_softcap,
                                 arithmetic=reference_only(query, self.ctx.dtype, self.ctx.precision,
                                                           self.ctx.force_fp32_for_softmax),
                                 named=chosen_attention(), windowed=windowed, sinks=sunk)

    def _decode_masks(self, positions, rows: int, key_length: int, valid, history: dict[str, jax.Array]
                      ) -> tuple[jax.Array, jax.Array | None]:
        """The layer's decode mask over the cache's filled slots (`valid`, None for every slot up to the
        query's), and each row's first key under its window `[rows]`, None where the layer narrows
        nothing: the kernels stand in for the mask with each row's key count and that start
        (`_decode_attention`). A window at least the cache's capacity narrows nothing. A token of a block
        read whole sees its block's earlier keys past the window too, its first key the earlier of the
        window's and the block's (the call's spans over the groups the cache keeps, `history`), so the
        step keeps its decode kernel. Where the cache keeps its keys' documents (`DOCUMENTS` in `history`, as
        `KVCache.documents` numbers them whether or not the call names one; a serving store's pages keep
        none, a request a row), the query reads its own document's keys alone: its row's last, contiguous,
        from its first slot, which bounds the row's first key too. A start that is that alone narrows a
        row only where it holds several documents, which the step decides as it runs (`_attended`).
        """
        from dew.nn.kernels.templates import attention as template

        own_start = None
        if DOCUMENTS in history:
            held = history[DOCUMENTS]
            slot = jnp.maximum(jnp.asarray(positions, jnp.int32).reshape(rows, -1)[:, :1], 0)
            same = held == jnp.take_along_axis(held, slot, axis=1)
            valid = same if valid is None else jnp.asarray(valid, bool) & same
            own_start = jnp.argmax(same, axis=-1).astype(jnp.int32)
        window = self.ctx.sliding_window
        if window is None or window >= key_length:
            return causal_attention_mask(positions, key_length, key_valid=valid), own_start
        # The decode token's keys as the call's spans: its slot's causal window, a block holding it read
        # whole from its start, the filled slots up to its own alone; their first key is the row's start.
        slot = jnp.broadcast_to(jnp.atleast_2d(jnp.asarray(positions, jnp.int32))[:, :1], (rows, 1))
        spans = key_spans(1, key_length, causal=True, sliding_window=window,
                          key_value_seq_lengths=jnp.maximum(slot[:, 0] + 1, 0),
                          block_groups=history.get("block_groups"), query_slots=slot, rows=rows)
        # The filled slots ANDed after the spans, which search no ids then (`causal_attention_mask`).
        seen = template.dense(spans)[:, None]
        if valid is not None:
            seen = seen & jnp.asarray(valid, bool)[:, None, None, :]
        first = spans.start[:, 0]
        return seen, first if own_start is None else jnp.maximum(first, own_start)

    def _cached_call(self, positions, history: dict[str, jax.Array], held, *, named: bool
                     ) -> tuple[CrossDocuments, bool, int | None]:
        """A cache call of several tokens at `positions` `[B, S]` (-1 for padding) over the keys
        `held` `[B, K]` marks filled, as its documents, causality and window, each token's and each held
        key's document as the cache keeps them (`DOCUMENTS`, its `history`'s, which `KVCache.documents`
        numbers whether or not the call names any): a call naming its documents (`named`) by them, in
        ascending order along the slots (`CrossDocuments`); one naming none continues its row's last
        document, so it is one document a row, whose last keys are the call's tokens, the keys of that
        document alone (a row prefilled packed reads none of an earlier one). Causality and the layer's
        window, where it narrows the K keys, align to those keys, which is the cache's own mask
        (`causal_attention_mask` over the slots); flash reads one document a row as packed sequences, and no
        kernel needs a mask for them."""
        window = self.ctx.sliding_window
        held = jnp.asarray(held, bool)
        kept = history[DOCUMENTS]
        slots = jnp.asarray(positions, jnp.int32).reshape(kept.shape[0], -1)
        own = jnp.where(slots >= 0, jnp.take_along_axis(kept, jnp.maximum(slots, 0), axis=1), 0)
        if named:
            documents = CrossDocuments(own, jnp.where(held, kept, 0))
        else:
            # The call's one document, its row's last: its tokens' and its keys', every other key none.
            last = jnp.max(own, axis=-1, keepdims=True)
            documents = CrossDocuments(jnp.asarray(slots >= 0, jnp.int32),
                                       jnp.asarray(held & (kept == last), jnp.int32))
        return documents, True, None if window is None or window >= held.shape[-1] else window

    def _paged(self, append: Append, kernel: PagedKernel, query: jax.Array, positions: jax.Array, starts=None,
               sinks=None) -> jax.Array:
        """One decode step through the paged `kernel` the step's selection gave it (`_paged_kernel`), which
        reads the pool through the page table from each row's `starts` under a window; the gathered keys
        go unread and XLA drops the gather. A row whose query is padding (`positions` -1) reads one key
        (`held_reads`)."""
        reads = held_reads(self.get_variable("cache", CURSOR), positions)
        out = append.store.decode(query[:, 0], reads, kernel, self.ctx.attn_logit_softcap, starts, sinks)
        return checkpoint_name(out[:, None], Residual.CONTEXT)

    def _runs_local(self, metadata: AttentionMetadata | None, decode: bool) -> bool:
        """Whether this call runs `local_attention`, which never builds the
        `[S, S]` mask a window or chunk otherwise costs.

        That is a causal local layer's whole-sequence pass, over row
        validity and packed documents. A cache, a pairwise mask or the image
        or block groups the layer reads keep the general kernel, and so does an
        open `qk` collection, whose maxima read the dense logits anyway.
        """
        if (self.ctx.sliding_window is None and self.ctx.attention_chunk is None) or not self.ctx.causal:
            return False
        # A bias over the logits (ALiBi's, a relative bias's) is the general kernel's, which local
        # attention takes none of.
        if (self.alibi or self.relative_bias is not None or self.projected_sinks or decode
                or (not self.is_initializing() and self.is_mutable_collection(QK))):
            return False
        return metadata is None or (not self._unhonoured(metadata, "local") and all(
            getattr(metadata, name) is None for name in self._group_fields()))

    def _unhonoured(self, metadata: AttentionMetadata | None, route: str) -> tuple[str, ...]:
        """The fields the layer reads (`reads`) that `metadata` sets and `route` does not honour
        (`honours`)."""
        if metadata is None:
            return ()
        return tuple(name for name in sorted(self.reads - self.honours[route])
                     if getattr(metadata, name) is not None)

    def _gated_here(self, gate, own_value) -> bool:
        """Whether the attention call takes the output gate (`_gate_hook`): a gate, and nothing `_output`
        takes between the attention and it (no DEX differential, own value excluded or nGPT's gain)."""
        return (gate is not None and self.ctx.dex is None and self.ctx.ngpt is None
                and not (self.exclusive_self_attention and own_value is not None))

    def _gate_hook(self, gate) -> Hook:
        """The output gate as the attention call's output hook (`scaled_dot_product_attention`'s
        `output_hook`): `gated`'s arithmetic on each output entry, its gate laid as the output is
        (`Kind.OUTPUT`)."""
        from dew.nn.kernels.templates import attention as template

        return Hook(_gate_of(self.ctx.output_gate_activation), (Side(gate, template.Kind.OUTPUT),))

    def _output(self, attention, gate, batch: int, length: int, own_value, progress):
        """Take the differential on the chosen heads where the layer carries DEX (`dew.nn.dex`), its lambda
        annealed over the call's `progress` (`AttentionMetadata.progress`), exclude the own value where
        the layer does and the call has one (None for a read of another sequence), gate the attended
        values where it gates, then project them."""
        if self.ctx.dex is not None:
            # Lambda annealed over the run's updates, one row's apiece (`dew.nn.progress`), its learned value
            # outside a run.
            updates = None if progress is None else progress.reshape(-1, 1, 1, 1)
            strength = annealed(updates, self.ctx.dex, self.dex_lambda_init, self.dex_lambda)
            attention = differential(attention, self.dex_heads, self.dex_projection, strength,
                                     self.ctx.precision)
        if self.exclusive_self_attention and own_value is not None:
            attention = exclusive_self_attention(attention, own_value)
        if gate is not None and self.ctx.ngpt is not None:
            # nGPT scales the gate's logits by the square of their learned gain, gates in at least
            # fp32 and unit-norms the gated heads together (dory.py:154-157).
            wide = at_least_fp32(jnp.result_type(gate, attention))
            scale = gain(self.s_gate, self.ctx.ngpt.gate(self.ctx.emb_features), wide)
            logits = gate.astype(wide) * jnp.square(scale).reshape(self.ctx.num_heads, self.ctx.head_dim)
            attention = (attention.astype(wide) * logistic(logits)).astype(attention.dtype)
        elif gate is not None:
            attention = gated(attention, gate, self.ctx.output_gate_activation)
        attention = constrain(attention, HEADS)
        joined = attention.reshape(batch, length, self.ctx.num_heads * self.value_dim)
        if self.ctx.ngpt is not None:
            joined = l2norm(joined)
        return checkpoint_name(self.o_proj(joined), Residual.O_PROJ)


@dataclasses.dataclass(frozen=True)
class AttentionMixer(MixerBase):
    """Grouped-query attention with optional image- and block-bidirectional masking and M-RoPE.

    Geometry, norms and kernel policy come from the decoder context. Image and
    block bidirectionality, spatial rotary sections, NoPE and exclusive self
    attention are this mixer's own fields, which a hybrid names on its attention
    kind (`{"name": "attention", "fields": {"nope": true}}`).
    """

    residuals = (*QKV_RESIDUALS, Residual.OUTPUT_GATE, Residual.O_PROJ, Residual.CONTEXT,
                 Residual.ATTENTION_KEPT)
    # Each token reads its ancestors' keys and its own (`call_visibility`).
    reads_forks = True
    draws_init_std = True
    drops_attention = True

    bidirectional_images: bool = False
    """Whether a causal layer reads an image whole (`CausalSelfAttention.bidirectional_images`)."""
    bidirectional_blocks: bool = False
    """Whether a causal layer reads a block whole (`CausalSelfAttention.bidirectional_blocks`)."""
    mrope_section: tuple[int, int, int] | None = None
    nope: bool = False
    """No positional encoding: q and k enter the kernel unrotated and the
    logits keep their scale (lm-engine's `position_embedding_type="nope"`,
    Granite 4.0-H)."""
    alibi: bool = False
    """Per-head linear key-position bias (`CausalSelfAttention.alibi`)."""
    exclusive_self_attention: bool = False
    """XSA (arXiv 2603.09078, lm-engine's `exclusive_self_attention`): each
    head's output loses its component along the token's own value
    (`exclusive_self_attention`)."""
    gate_projection: Literal['query', 'own', 'head'] = 'query'
    """Where the decoder's output gate comes from (`CausalSelfAttention.gate_projection`)."""
    qk_norm_weight: bool = True
    """Whether the decoder's qk norm has a weight (`CausalSelfAttention.qk_norm_weight`): Muse
    Glimmer's has none (modeling_muse_glimmer.py:307), nor Llama 4's L2 norm."""
    rotary_pairs: Literal['half', 'adjacent'] = 'half'
    """The channels each rotary angle turns (`CausalSelfAttention.rotary_pairs`): halves, or
    adjacent pairs, as Llama 4's rotated layers turn them."""
    qk_norm_after_rotary: bool = False
    """Whether each head's queries and keys are normed after their rotation
    (`CausalSelfAttention.qk_norm_after_rotary`), as Hunyuan's are."""
    temperature_tuning: tuple[float, float] | None = None
    """A (floor_scale, attn_scale) that scales each query by its position (`temperature_scale`,
    arXiv 2501.19399), as Llama 4's unrotated layers do; None scales none."""
    temperature_form: Literal['floored', 'log_ratio'] = 'floored'
    """How `temperature_tuning` grows (`CausalSelfAttention.temperature_form`)."""
    qk_clip: QKClip | None = None
    """Each head's length clipped in place of a head norm (`CausalSelfAttention.qk_clip`)."""
    relative_bias: RelativeBias | None = None
    """An input-conditioned relative-position bias (`CausalSelfAttention.relative_bias`)."""
    projected_sinks: bool = False
    """Each query's own projected sink (`CausalSelfAttention.projected_sinks`)."""
    short_convs: ShortConvs | None = None
    """Causal short convolutions at its keys and values (`CausalSelfAttention.short_convs`)."""

    # `CausalSelfAttention` reads the mixed call's `Admitted` layout, and its cached keys by their documents.
    mixed_step = True
    packed_cache = True

    def fork_refusal(self) -> str | None:
        """Its short convolutions read each document's own inputs (`ShortConvSite`), where a fork's first
        tokens would read its parent's tail."""
        if self.short_convs is not None:
            return "its short convolutions read each document's own inputs, none of a fork's parent's"
        return super().fork_refusal()

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        if self.relative_bias is not None or self.projected_sinks or self.short_convs is not None:
            return ("a mixed step attends its rows' caches by pages, which take no dense bias, a head's "
                    "sinks alone and no convolution's history")
        return mixed_attention_refusal(ctx, alibi=self.alibi)

    def __post_init__(self):
        if self.temperature_tuning is not None:
            object.__setattr__(self, "temperature_tuning", tuple(self.temperature_tuning))
            if len(self.temperature_tuning) != 2 or self.temperature_tuning[0] <= 0:
                raise ValueError("temperature_tuning is a (floor_scale, attn_scale) with a positive floor")
        if self.mrope_section is not None:
            object.__setattr__(self, "mrope_section", tuple(self.mrope_section))
            if len(self.mrope_section) != 3 or any(value < 0 for value in self.mrope_section):
                raise ValueError("mrope_section must contain three nonnegative section widths")

    @property
    def reads_blocks(self) -> bool:
        return self.bidirectional_blocks

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        # This kind's fields are CausalSelfAttention's own, by name.
        kind = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)}
        return functools.partial(CausalSelfAttention, ctx=ctx, **kind)



class QSASelfAttention(CausalSelfAttention):
    """`CausalSelfAttention` under QSA (`qsa`), which reads no pairwise mask or key runs: either may hide a
    key from one query that sees it from another, where QSA pools each key once (`qsa_selection`)."""

    reads: ClassVar[frozenset[str]] = CausalSelfAttention.reads - {"pairwise_mask", "key_runs", "key_valid"}


@dataclasses.dataclass(frozen=True)
class QSAAttentionMixer(AttentionMixer):
    """Qwen4-Exp's `qwen_sparse_attention` layer: the attention reading the keys its QSA indexer picks
    (`dew.nn.qsa`), the indexer's geometry by the release's config names."""

    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # Its indexer picks a query's keys over the whole cache, its documents unread.
    packed_cache = False

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        return "QSA reads each query's picked keys through a mask, which a mixed serving step builds none of"

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        own = {field.name for field in dataclasses.fields(QSA)}
        kind = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                if field.name not in own}
        qsa = QSA(**{name: getattr(self, name) for name in own})
        return functools.partial(QSASelfAttention, ctx=ctx, qsa=qsa, **kind)
