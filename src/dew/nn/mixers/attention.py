"""Grouped-query causal attention mixer: QKV projections, rotary positions, QK norms, and KV cache."""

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

from dew.layout import Coordinates
from dew.mesh import logical_spec
from dew.nn.activations import Gated, logistic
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
    KeyBits,
    alibi_bias,
    causal_attention_mask,
    chunk_mask,
    key_spans,
    max_attention_logits,
    repeat_kv_heads,
    visibility_mask,
    whole_beside,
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
from dew.nn.dense import Dense, column_product, intercepting, observed, watched_or_owned
from dew.nn.dex import DEX_COLLECTION, DexStart, LayerDex, annealed, differential
from dew.nn.documents import CrossDocuments, document_begins
from dew.nn.flops import attention_flops, cross_attention_flops, projection_flops
from dew.nn.inputs import (
    PLAIN_CALL,
    REFERENCE_START,
    AttentionMetadata,
    MixerCall,
    Reference,
    coordinates_of,
    counted_places,
    document_reach,
    fork_runs,
    fork_slots,
    intersected_runs,
)
from dew.nn.inspection import QK
from dew.nn.joined import members_apart, side_by_side, squared_dense
from dew.nn.kernels import generation
from dew.nn.kernels.generation import Route
from dew.nn.kernels.hooks import Hook, Side
from dew.nn.kernels.selection import select
from dew.nn.kv_cache import (
    CURSOR,
    DOCUMENTS,
    DRAFT_SELECTION,
    INDEX_FIRSTS,
    INDEX_KEYS,
    INDEX_PLACES,
    INDEX_STARTS,
    INDEX_WINDOWS,
    TABLE,
    AdmittedRows,
    CacheSpec,
    KVSpec,
    KVStore,
    PieceTiles,
    SlotLeaf,
    cache_leaf,
    cached_validity,
    compute_dtype,
    cursor,
    filled_slots,
    is_staged,
    kept,
    mixed_counts,
    mixed_positions,
    open_kv_cache,
    rotated,
    within_reach,
    written_as,
)
from dew.nn.local_attention import local_attention
from dew.nn.mixer_base import MixerBase, MixerContext, PassKV
from dew.nn.ngpt import NGPT, gain
from dew.nn.norms import RMSNorm, RmsRead
from dew.nn.paged_entries import GroupedRows, PagedEntries
from dew.nn.precision import at_least_fp32, float32_dot_general, l2norm, rms_statistics, rounded_to, scaled
from dew.nn.protocols import ProjectionGroup
from dew.nn.qsa import (
    QSA,
    Kept,
    QSAIndexer,
    call_starts,
    closed_windows_compact,
    decode_slots,
    piece_bits,
    qsa_bits,
    qsa_selection,
    seen_bits,
    seen_slots,
    seen_windows,
    window_keys,
    window_means,
    window_slots,
)
from dew.nn.residuals import QKV_RESIDUALS, Residual
from dew.nn.rope import LongRopeScaling, axis_halves, axis_tables, rotary_freqs, rotate, rotation_prologue
from dew.nn.scatter import gather_positions
from dew.nn.sharding import (
    HEADS,
    KV_HEADS,
    LogicalAxes,
    auto_part,
    concatenated,
    constrain,
    declared,
    explicit_spec,
    placed_alike,
)
from dew.nn.short_conv_site import ShortConvs, ShortConvSite
from dew.nn.value_experts import RoutedValues
from dew.nn.visibility import window_sides, windowed


def temperature_scale(positions, floor_scale: float, attn_scale: float, *, dtype: DTypeLike):
    """Llama 4 query temperature multiplier `log1p(floor((p + 1) / floor_scale)) * attn_scale + 1`."""
    positions = jnp.asarray(positions, dtype)
    return jnp.log1p(jnp.floor((positions + 1.0) / floor_scale)) * attn_scale + 1.0


def gated(attention: jax.Array, gate: jax.Array, activation: str) -> jax.Array:
    """Scale `attention` by `GATE_ACTIVATIONS[activation](gate)` in `attention.dtype` (`Gated`)."""
    return Gated(activation)(attention, gate)


@functools.cache
def _gate_of(activation: str) -> Gated:
    """The output gate's hook function for `activation`, one a name, declared entrywise
    (`hooks.epilogue_hook`)."""
    from dew.nn.kernels.hooks import epilogue_hook

    return epilogue_hook(Gated(activation))


def exclusive_self_attention(attention: jax.Array, value: jax.Array) -> jax.Array:
    """Remove each head's projection onto its own token's value vector (`y - (<y, v>/<v, v>) v`,
    leaving zero-norm value rows unchanged)."""
    dtype = at_least_fp32(jnp.result_type(attention, value))
    value = repeat_kv_heads(value.astype(dtype), attention.shape[-2])
    work = attention.astype(dtype)
    norm = jnp.sum(value * value, axis=-1, keepdims=True)
    along = jnp.sum(work * value, axis=-1, keepdims=True) / jnp.where(norm > 0, norm, 1)
    return (work - jnp.where(norm > 0, along, 0) * value).astype(attention.dtype)


def paired_heads(own: jax.Array, reference: jax.Array, *, axis: int = -2) -> jax.Array:
    """`own`'s heads on `axis` and `reference`'s (each `H`) as one `2H` of them, each own head `h` beside its
    reference's (`2h`, `2h + 1`), so one attention reads both: grouped-query attention reads a pair at its
    head's key/value head (`2h + s` of `2H / kv_heads` a group, `h` of `H / kv_heads`), and heads split over
    devices (an explicit tensor axis, whatever their key/value heads) keep each pair on its head's device
    (`ReadsReference`, `differenced` taking them apart)."""
    axis %= own.ndim
    paired = jnp.stack([own, reference], axis=axis + 1)
    return paired.reshape(*own.shape[:axis], 2 * own.shape[axis], *own.shape[axis + 1:])


def paired_bias(bias: jax.Array) -> jax.Array:
    """A logit bias `[..., H, Q, K]` over a call's heads as its paired heads read it (`paired_heads`): a
    head's bias its own head's and its reference's alike, a bias every head shares (a head axis of one, or
    none) as it is."""
    if bias.ndim < 3 or bias.shape[-3] == 1:
        return bias
    return paired_heads(bias, bias, axis=-3)


def differenced(attention: jax.Array, strength: jax.Array) -> jax.Array:
    """`attention` `[B, S, 2H, Dv]` of paired heads (`paired_heads`) as each of its own heads `M` less `λ`
    (`strength` `[B, S, H]`) times its reference's `R`, over `1 - λ₀` (`REFERENCE_START`), in at least fp32,
    rounded once: `M + (λ₀ M - λ R) / (1 - λ₀)`, its own heads exactly where the reference reads as they do
    and `λ` is `λ₀`; split over devices as its heads are."""
    batch, length, heads, width = attention.shape
    pairs = attention.reshape(batch, length, heads // 2, 2, width)
    wide = at_least_fp32(attention.dtype)
    own, reference = (pairs[:, :, :, half].astype(wide) for half in (0, 1))
    start = jnp.asarray(REFERENCE_START, wide)
    moved = (start * own - strength.astype(wide)[..., None] * reference) / (1 - start)
    return (own + moved).astype(attention.dtype)


def held_reads(index: jax.Array, positions: jax.Array) -> jax.Array:
    """Filled cache slots per row, clamped to 1 on padding (`positions < 0`) to skip stale pages."""
    return jnp.where(jnp.asarray(positions) >= 0, index, 1)


def mixed_attention_refusal(ctx: MixerContext, *, alibi: bool, relative_bias: bool = False,
                            projected_sinks: bool = False, short_convs: bool = False) -> str | None:
    """Return refusal reason if `ctx` cannot serve a mixed prefill/decode step, else None."""
    refusals = {
        "an attention chunk": ctx.attention_chunk is not None,
        "ALiBi": alibi,
        "keys shared from another layer": ctx.kv_shared,
        "bidirectional attention": not ctx.causal,
        "a relative position bias": relative_bias,
        "projected sinks": projected_sinks,
        "short convolutions": short_convs,
    }
    named = [reason for reason, refused in refusals.items() if refused]
    return None if not named else ", ".join(named)


def _keys_valid(metadata: AttentionMetadata | None, batch: int, keys: int, *, cached: bool = False
                ) -> jax.Array | None:
    """Validate and return `metadata.key_valid` as boolean `[B, keys]`, or None; a `cached` call's over its
    cache's slots, those of its `keys` it reaches (`kv_cache.within_reach`)."""
    if metadata is None or metadata.key_valid is None:
        return None
    valid = jnp.asarray(within_reach(metadata.key_valid, keys) if cached else metadata.key_valid)
    if valid.shape != (batch, keys) or valid.dtype != jnp.bool_:
        raise ValueError("attention_key_valid must be boolean [B, keys]")
    return valid


def _splits_heads(heads: jax.Array, axes: LogicalAxes) -> bool:
    """Whether a mesh axis splits `heads` `[B, S, heads, D]` along its heads: an Explicit one its type places
    there (`explicit_spec`), or an Auto one its constraint does (`logical_spec` over the Auto axes,
    `auto_part`, as `constrain` places it), either beside the other."""
    placed, mesh = explicit_spec(heads), jax.sharding.get_abstract_mesh()
    specs = ((() if placed is None else (placed.spec,))
             + (() if mesh.empty else (auto_part(logical_spec(axes, heads.shape), mesh),)))
    return any((*spec, None, None, None)[2] is not None for spec in specs)


class _Groups(NamedTuple):
    block_groups: jax.Array | None = None
    image_groups: jax.Array | None = None


def group_fields(causal: bool, *, images: bool, blocks: bool) -> tuple[str, ...]:
    """`AttentionMetadata` bidirectional group field names read by a causal layer."""
    return tuple(name for name, reads in (("image_groups", images), ("block_groups", blocks))
                 if reads and causal)


class CallVisibility(NamedTuple):
    """Explicit per-call visibility (pairwise mask, key runs, or forks) overriding default causality."""

    mask: jax.Array | None
    runs: jax.Array | None
    window: int | None
    key_places: jax.Array
    query_places: jax.Array | None = None
    valid: jax.Array | None = None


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


def call_visibility(metadata: AttentionMetadata, rotary_positions, *, batch: int, queries: int, keys: int,
                    key_places, sliding_window: int | None, cached: bool = False,
                    anchor: tuple[jax.Array, jax.Array] | None = None,
                    groups: tuple[str, ...] = ()) -> CallVisibility | None:
    """Resolve call-level pairwise mask, key runs, or fork runs (intersected with sliding window)."""
    forked = fork_runs(metadata, batch, queries, anchor if cached else None, groups)
    if metadata.pairwise_mask is None and metadata.key_runs is None and forked is None:
        # A validity alone hides its keys from the layer's own visibility (`_masking`), no call's.
        return None
    key_positions, pairwise = metadata.key_positions, metadata.pairwise_mask
    if cached:
        # A caller states them over its cache's slots, of which the call may read its rows' first alone.
        key_positions, pairwise = jax.tree.map(lambda held: within_reach(held, keys),
                                               (key_positions, pairwise))
    valid = _keys_valid(metadata, batch, keys, cached=cached)
    if key_positions is not None and key_positions.shape != (batch, keys):
        raise ValueError("attention_key_positions must be [B, keys]")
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
    if pairwise is not None:
        pairwise = jnp.asarray(pairwise)
        if pairwise.shape != (batch, queries, keys) or pairwise.dtype != jnp.bool_:
            raise ValueError("attention_pairwise_mask must be boolean [B, queries, keys]")
        mask = pairwise[:, None] if valid is None else (pairwise & valid[:, None, :])[:, None]
        if forked is not None:
            mask = mask & visibility_mask(queries, keys, causal=False, sliding_window=None, key_runs=runs)
        if sliding_window is not None and (key_positions is not None or (forked is not None and not cached)):
            query_positions = jnp.broadcast_to(jnp.asarray(rotary_positions), (batch, queries))
            places = jnp.broadcast_to(jnp.asarray(key_places if key_positions is None else key_positions),
                                      (batch, keys))
            mask = mask & windowed(query_positions[:, :, None], places[:, None, :], sliding_window,
                                   causal=False)[:, None]
        return CallVisibility(mask, None, None, key_places if key_positions is None else key_positions,
                              query_places)
    window = sliding_window if key_positions is not None or (forked is not None and not cached) else None
    key_places = key_places if key_positions is None else key_positions
    return CallVisibility(None, runs, window, key_places, query_places, valid)


def fork_key_places(metadata: AttentionMetadata, rotary_positions, first: jax.Array, batch: int,
                    queries: int, keys: int) -> jax.Array:
    """Per-cache-slot positions `[B, keys]` for a windowed cached call over forks."""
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
    """Return `(first_written_slot, continued_document_start_slot)` `[B]` each for cached fork calls."""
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
    """Materialize `[B, 1, queries, keys]` visibility mask, intersecting optional `chunk` blocks: a call's
    own places (`places`) count its keys where they are its queries, a cached call's keys theirs
    (`key_places`, its cache's slots past its queries)."""
    own = places if queries == keys else (places, key_places)
    counted = (places, key_places) if runs is not None else None if valid is None else own
    seen = visibility_mask(queries, keys, causal, window, mask, documents, block_groups=block_groups,
                           image_groups=image_groups, key_valid=valid, key_runs=runs, places=counted,
                           query_slots=query_slots)
    return seen if chunk is None else seen & chunk_mask(places, key_places, chunk)


class _Masking(NamedTuple):
    """Resolved attention operands, visibility descriptors, and kernel implementation."""

    query: jax.Array
    key: jax.Array
    value: jax.Array
    causal: bool
    window: int | None
    mask: jax.Array | None
    documents: jax.Array | CrossDocuments | None
    max_segments: int | None
    implementation: AttentionImpl
    cursor: jax.Array | None
    starts: jax.Array | None
    key_places: jax.Array
    groups: _Groups
    valid: jax.Array | None
    runs: jax.Array | KeyBits | None
    query_places: jax.Array | None
    query_slots: jax.Array | None = None
    reads: jax.Array | None = None
    """A cached call's count `[B, S]` of the slots `kept` each query reads alone (`_kept_alone`), in place of
    `key` and `value`."""
    kept: jax.Array | None = None
    """The slots `[B, S, K]` of its row's cache each query reads alone, in their order (a QSA call's kept
    keys, `_kept_read`)."""
    listed: bool = False
    """Whether a cached call reads its rows' keys where they lie, as a mixed step's rows (`_lists`)."""

    def within(self, slots: int) -> _Masking:
        """A cached call over its cache's first `slots` slots alone, where its rows' keys lie
        (`kv_cache.reaching`), its keys, values and every operand of a slot's cut there: a selection written
        out as a mask over those slots is of the keys beside it."""
        if self.key.shape[-3] <= slots:
            return self

        def cut(x):
            return None if x is None else x[..., :slots]

        documents = (self.documents._replace(key=cut(self.documents.key))
                     if isinstance(self.documents, CrossDocuments) else self.documents)
        return self._replace(key=self.key[:, :slots], value=self.value[:, :slots], mask=cut(self.mask),
                             cursor=cut(self.cursor), documents=documents, key_places=cut(self.key_places),
                             valid=cut(self.valid), groups=_Groups(*map(cut, self.groups)))


ATTENTION_AXES: dict[str, LogicalAxes] = {
    "q_proj": ("embed", "heads"),
    "k_proj": ("embed", "kv"),
    "v_proj": ("embed", "kv"),
    "gate_proj": ("embed", "heads"),
    "o_proj": ("attention", "embed"),
}


class CausalSelfAttention(nn.Module):
    """Grouped-query attention with RoPE, QK/V norms, optional gating/DEX/QSA/XSA, and KV cache."""
    reads: ClassVar[frozenset[str]] = frozenset({"pairwise_mask", "key_positions", "key_runs", "key_valid",
                                                 "position_bias", "admitted", "forks"})
    prologued: ClassVar[bool] = True
    honours: ClassVar[Mapping[str, frozenset[str]]] = MappingProxyType({
        "mixed": frozenset({"admitted"}), "local": frozenset({"key_valid", "key_positions"}),
        "general": reads - {"admitted"}})

    ctx: MixerContext
    qk_norm_weight: bool = True  # False: Llama 4's weightless L2 norm
    temperature_tuning: tuple[float, float] | None = None
    temperature_form: Literal['floored', 'log_ratio'] = 'floored'
    qk_clip: QKClip | None = None
    short_convs: ShortConvs | None = None
    projected_sinks: bool = False
    relative_bias: RelativeBias | None = None
    gate_projection: Literal['query', 'own', 'head'] = 'query'
    bidirectional_images: bool = False
    bidirectional_blocks: bool = False
    mrope_section: tuple[int, int, int] | None = None
    rotary_axes: tuple[int, ...] | None = None
    rotary_pairs: Literal['half', 'adjacent'] = 'half'
    rotary_interleaved: bool = False
    rotary_per_axis: bool = False
    qk_norm_after_rotary: bool = False
    packed: bool = False
    linear: Callable[..., Dense] = functools.partial(Dense, dot_general=float32_dot_general)
    nope: bool = False
    alibi: bool = False
    exclusive_self_attention: bool = False
    qsa: QSA | None = None

    def setup(self):
        if self.rotary_per_axis and self.rotary_axes is None:
            raise ValueError('rotary_per_axis turns each of the rotary_axes in its own halves, '
                             'so it needs rotary_axes')
        if self.qsa is not None:
            if self.ctx.kv_shared or not self.ctx.causal:
                raise ValueError("QSA's indexer keeps its keys beside a causal layer's own cache (its slot "
                                 "leaves, dense or paged as the cache is): no KV sharing or bidirectional "
                                 "reading")
            # Every query that sees a key counts it at one rank, its blocks named by their last keys
            # (`qsa_selection`): a query sees its document's real keys from the first on.
            if self.ctx.sliding_window or self.ctx.attention_chunk or self._group_fields():
                raise ValueError("QSA counts each key at one rank for every query that sees it, so a "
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
        """Optional extension parameters: QK-Clip, projected sinks, short convs, relative bias, and nGPT."""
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
        if (convs := self.short_convs) is not None:
            if self.ctx.k_eq_v or self.ctx.value_experts is not None or self.ctx.ngpt is not None:
                raise ValueError("short convolutions run over a layer's own projected keys, values and gated "
                                 "output: not keys that are values, routed values or nGPT's normed output")
            if not self.ctx.kv_shared:
                heads = self.ctx.num_kv_heads if convs.dynamic else None
                self.k_conv = ShortConvSite(self.ctx.num_kv_heads * self.ctx.head_dim, convs.kernel, heads,
                                            dtype=self.ctx.dtype, name='k_conv')
                self.v_conv = ShortConvSite(self.ctx.num_kv_heads * self.value_dim, convs.kernel, heads,
                                            dtype=self.ctx.dtype, name='v_conv')
        if (bias := self.relative_bias) is not None:
            if not self.ctx.causal:
                raise ValueError("a relative bias reads each query's backward distance to its keys: a causal "
                                 "layer's alone")
            self.relative = dense(self.ctx.num_heads * bias.rank, name='relative', use_bias=False,
                                  kernel_axes=ATTENTION_AXES['gate_proj'])
            self.relative_scale = self.param('relative_scale', nn.initializers.ones,
                                             (self.ctx.num_heads, bias.rank), jnp.float32)
            self.relative_bank = self.param('relative_bank', nn.initializers.zeros, (bias.rank, bias.extent),
                                            jnp.float32)
        if (ngpt := self.ctx.ngpt) is not None:
            if self.ctx.qk_norm or self.ctx.kv_shared or self.ctx.k_eq_v or self.nope:
                raise ValueError("an nGPT attention unit-norms its own rotated queries and keys: it takes no "
                                 "q/k norm, shared or value keys, or unrotated heads")
            width = self.ctx.num_heads * self.ctx.head_dim
            self.sqk = self.param('sqk', nn.initializers.constant(ngpt.start), (width,),
                                  at_least_fp32(self.ctx.dtype))
            if self.ctx.output_gate:
                if self.gate_projection != 'own':
                    raise ValueError("an nGPT attention gates its output by a projection of its own "
                                     "(gate_projection='own')")
                self.s_gate = self.param('s_gate', nn.initializers.constant(ngpt.start), (width,),
                                         at_least_fp32(self.ctx.dtype))

    def _ngpt_rotated(self, ngpt: NGPT, query, key):
        """Unit-norm rotated Q and K, scaling Q by its squared learned gain in at least fp32."""
        heads = gain(self.sqk, ngpt.query(self.ctx.head_dim), query.dtype)
        heads = heads.reshape(self.ctx.num_heads, self.ctx.head_dim)
        query = (jnp.square(heads) * l2norm(query).astype(at_least_fp32(query.dtype))).astype(query.dtype)
        return query, l2norm(key)

    @property
    def reads_train(self) -> bool:
        return bool(self.ctx.attention_dropout_rate)

    @property
    def reference_heads(self) -> int:
        """The heads its differential against a looped pass's reference differences (`ReadsReference`)."""
        return self.ctx.num_heads

    @nn.nowrap
    def reference_flops(self, lengths, *, trained: bool = False) -> float:
        """A reference's work beside the call's own (`ReadsReference`): its queries' projection and, but where
        `trained` counts learned matrices' work alone, their products with the keys and values, as many as
        the call's own."""
        query = projection_flops(lengths, *self.projections()['q_proj'])
        if trained:
            return query
        window = self.ctx.sliding_window if self.ctx.causal or self.ctx.bidirectional_window else None
        return query + attention_flops(lengths, self.ctx.num_heads, self.ctx.head_dim, self.value_dim,
                                       causal=self.ctx.causal, window=window, chunk=self.ctx.attention_chunk)

    def _refuse_reference(self, metadata: AttentionMetadata | None, decode: bool) -> None:
        """Refuse a reference (`ReadsReference`) where a term of the attention reads its heads apart from
        their queries, which the reference's pairs double: a relative bias, QSA's selection, nGPT's gains,
        QK-Clip's sown maxima and a serving step's mixed decode. ALiBi's slopes and a caller's position bias
        pair with them (`paired_bias`)."""
        held = metadata if metadata is not None else AttentionMetadata()
        terms = {"relative_bias": self.relative_bias is not None, "qsa": self.qsa is not None,
                 "ngpt": self.ctx.ngpt is not None, "admitted": decode and held.admitted is not None,
                 "qk_clip": self._sows}
        if read := sorted(name for name, given in terms.items() if given):
            raise ValueError(f"{self.name}: a looped pass's differential attention pairs its heads with its "
                             f"reference's, which {', '.join(read)} read apart: run it without them")

    def _referenced(self, attention: jax.Array, reference: Reference | None) -> jax.Array:
        """The call's heads less their reference's (`differenced`) where it reads one, as they are else."""
        if reference is None:
            return attention
        return differenced(attention, reference.strength)

    def _packed(self) -> bool:
        return self.packed or self.has_variable('params', 'qkv_proj')

    @property
    def value_dim(self) -> int:
        return self.ctx.head_dim if self.ctx.value_head_dim is None else self.ctx.value_head_dim

    @nn.nowrap
    def model_flops(self, lengths) -> float:
        """Query/output maps, unshared K/V maps and DEX's maps of its chosen heads, plus QK and AV."""
        if self.qsa is not None:
            return self.parameter_flops(lengths) + self.qsa.attention_flops(
                lengths, self.ctx.num_heads, self.ctx.head_dim, self.value_dim)
        window = self.ctx.sliding_window if self.ctx.causal or self.ctx.bidirectional_window else None
        return (self.parameter_flops(lengths)
                + attention_flops(lengths, self.ctx.num_heads, self.ctx.head_dim, self.value_dim,
                                  causal=self.ctx.causal, window=window, chunk=self.ctx.attention_chunk))

    @nn.nowrap
    def parameter_flops(self, lengths) -> float:
        """Learned QKV/output/gate/DEX/value-expert maps, excluding data-dependent attention products."""
        experts = 0.0
        if (spec := self.ctx.value_experts) is not None and not self.ctx.kv_shared:
            experts = (projection_flops(lengths, self.ctx.emb_features, spec.experts)
                       + spec.top_k * projection_flops(lengths, self.ctx.emb_features,
                                                       self.ctx.num_kv_heads * self.value_dim))
        indexer = (0.0 if self.qsa is None else
                   projection_flops(lengths, self.ctx.emb_features, self.qsa.projection_width))
        return (sum(projection_flops(lengths, *shape) for shape in self.projections().values())
                + self._dex_flops(lengths) + experts + indexer)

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
        if self.ctx.dex is None:
            return 0.0
        return projection_flops(lengths, self.ctx.dex.count * self.value_dim, self.value_dim)

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        """Map projection names to `(in_features, out_features)` for setup, FLOPs, and packing."""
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

    def _projected_kv(self, x, whole: bool, projected=None,
                      sites: Mapping[str, jax.Array] | None = None, call: MixerCall = PLAIN_CALL,
                      normed: bool = True):
        """Project, optionally convolve/norm/clip, and reshape key and value heads."""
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

    def _defers(self, decode: bool, kv_store, local: bool) -> bool:
        """Whether uncached calls defer per-head QK norm and half-pair RoPE to attention prologues."""
        ctx = self.ctx
        if (decode or ctx.kv_shared or (kv_store is not None and ctx.kv_store_key is not None)
                or ctx.pass_kv is not None):
            return False
        if self.nope or self.rotary_pairs != 'half' or self.rotary_per_axis:
            return False
        if ctx.qk_norm and (self._whole_norm or self.qk_norm_after_rotary):
            return False
        if (self.qk_clip is not None or ctx.ngpt is not None or self.temperature_tuning is not None
                or self._sows or not self.prologued):
            return False
        return not local

    def _norms_together(self) -> bool:
        """Whether a decoding token's query and key heads are normed in one step (`_step_normed`): each head's
        alone, before its rotation, by norms whose calls no watch or wrapper takes."""
        return (self.ctx.qk_norm
                and not (self.ctx.kv_shared or self._whole_norm or self.qk_norm_after_rotary)
                and not (watched_or_owned(self.q_norm) or watched_or_owned(self.k_norm)))

    def _step_normed(self, query, key) -> tuple[jax.Array, jax.Array]:
        """A decoding token's query and key heads `[B, 1, heads, D]` as their norms' own calls norm them.
        Where those are plain arithmetic of the rows (`RMSNorm.rows`), every head's mean square is one
        reduction and its division and weight are left to the fusion that rotates the heads: these few
        rows took a launch a norm beside it. Where a mesh axis splits the heads, each side's statistics are
        its own shards' heads': the partitioner replicates a concatenate's own dimension, which gathered
        every head of the token a layer."""
        from dew.nn.kernels.norm_swiglu import rms_kernel

        q_weight, k_weight = (norm.weight(self.ctx.head_dim) for norm in (self.q_norm, self.k_norm))
        read, kept_rows = self.q_norm.rows(query.dtype, q_weight), self.k_norm.rows(key.dtype, k_weight)
        # The joined reduction is a decoding token's norm route, but where a run or a norm names the norm's
        # kernel (`dew.kernels.use(rms_norm=...)`, a norm's `implementation`) and it takes either side: each
        # norm then runs its own call (row 19397: the named kernel was passed over).
        def taken(rows, heads, weight, axes) -> bool:
            return rms_kernel(rows.implementation, heads, weight, heads.dtype, fp32_statistics=True,
                              axes=axes) != 'xla'

        named = (generation.kernel_named(generation.Choice.RMS_NORM) not in (None, 'xla')
                 or any(rows.implementation not in ('auto', 'xla') for rows in (read, kept_rows) if rows))
        if (read is None or kept_rows is None or read.epsilon != kept_rows.epsilon
                or (named and (taken(read, query, q_weight, HEADS)
                               or taken(kept_rows, key, k_weight, KV_HEADS)))):
            return self.q_norm(query, axes=HEADS), self.k_norm(key, axes=KV_HEADS)
        if _splits_heads(query, HEADS) or _splits_heads(key, KV_HEADS):
            of_query, of_key = (rms_statistics(heads, read.epsilon)[1] for heads in (query, key))
        else:
            inverse = rms_statistics(jnp.concatenate([query, key], axis=-2), read.epsilon)[1]
            of_query, of_key = jnp.split(inverse, [query.shape[-2]], axis=-2)
        return (constrain(read(query, q_weight, inverse=of_query), HEADS),
                constrain(kept_rows(key, k_weight, inverse=of_key), KV_HEADS))

    def _prologues(self, query, key, freqs_cos, freqs_sin, tokens: int
                   ) -> tuple[jax.Array, jax.Array, tuple[Hook, Hook]]:
        """Build query/key rotation prologues, folding per-head RMSNorm where `RMSNorm.rows` supports it."""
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

    def _tuned(self, heads: jax.Array, places) -> jax.Array:
        """Scale `heads` `[B, S, H, D]` by `temperature_tuning` at `places` (after rotation and norms)."""
        if self.temperature_tuning is None:
            return heads
        form = temperature_scale if self.temperature_form == 'floored' else log_ratio_scale
        scale = form(places, *self.temperature_tuning, dtype=at_least_fp32(heads.dtype))
        return heads * (scale[..., None, None] if scale.ndim == 2
                        else scale[None, :, None, None]).astype(heads.dtype)

    def _rotary_angles(self, rotary_positions, heads: jax.Array, tokens: Coordinates | None = None,
                       places=None, *, reach=None):
        """Rotary `(cos, sin)` in `at_least_fp32(heads.dtype)`, optionally rounded to `heads.dtype`;
        LongRoPE's factors by `reach` where given (`_phase_reach`), else by its tokens' documents or rows."""
        dtype = at_least_fp32(heads.dtype)
        if self.rotary_axes is not None:
            if rotary_positions is None or rotary_positions.ndim != 3:
                raise ValueError(f"a rotary over {len(self.rotary_axes)} axes reads their ids "
                                 "[B, S, axes] from attention_metadata.rotary_positions")
            tables = axis_tables(rotary_positions, self.rotary_axes, self.ctx.rope_theta, dtype=dtype,
                                 interleaved=self.rotary_interleaved)
        else:
            factor = self.ctx.partial_rotary_factor
            if factor is None:
                rot_dim = None
            else:
                rot_dim = int(self.ctx.head_dim * factor)
                if not 0 < factor <= 1 or rot_dim % 2:
                    raise ValueError(f"partial_rotary_factor must rotate an even positive number of head "
                                     f"dims, got {factor} of head_dim {self.ctx.head_dim}")
            section = None
            if self.mrope_section is not None and rotary_positions is not None and rotary_positions.ndim == 3:
                if self.ctx.partial_rotary_type != "default":
                    raise ValueError("M-RoPE requires default partial rotary")
                section = self.mrope_section
            longrope = isinstance(self.ctx.rope_scaling, LongRopeScaling)
            if reach is None:
                reach = (None if not longrope or tokens is None or tokens.segments is None
                         else document_reach(tokens.segments, tokens.valid, places))
            tables = rotary_freqs(
                rotary_positions, self.ctx.head_dim, self.ctx.rope_theta, rot_dim=rot_dim,
                partial_rotary_type=self.ctx.partial_rotary_type, rope_scaling=self.ctx.rope_scaling,
                dtype=dtype, reach=reach, section=section)
        if not self.ctx.narrow_rotary_tables:
            return tables
        return rounded_to(tables[0], heads.dtype), rounded_to(tables[1], heads.dtype)

    def _phase_reach(self, rotary_positions, tokens: Coordinates | None, places) -> jax.Array | None:
        """The reach LongRoPE picks a call's factors by, as its attention picks them (`_rotary_angles`): each
        token's document's furthest place where the call lays its documents out (`document_reach`), else its
        rows' furthest position `[B, 1]` (`[1, 1]` of one row of places every row shares, an uncached call's
        `arange(S)`); None where the layer takes no LongRoPE or turns M-RoPE's axes. What QSA turns its
        indexer's queries and windows by, written or read, so its windows take the factors its keys take (a
        pass's complete windows short of its last place, a row's whole-prompt rebuild past the switch)."""
        positions = jnp.asarray(rotary_positions, jnp.int32)
        if not isinstance(self.ctx.rope_scaling, LongRopeScaling) or positions.ndim > 2:
            return None
        if tokens is not None and tokens.segments is not None:
            return document_reach(tokens.segments, tokens.valid, places)
        return jnp.max(jnp.atleast_2d(positions), axis=1, keepdims=True)

    @nn.nowrap
    def _kv_spec(self, rows: int) -> KVSpec:
        ctx = self.ctx
        return KVSpec(ctx.kv_cache, rows, ctx.max_seq_len, ctx.num_kv_heads, ctx.head_dim,
                      compute_dtype(self, ctx.dtype), value_dim=self.value_dim, places=self._reads_places,
                      groups=self._group_fields(), slot_leaves=self._indexed())

    @nn.nowrap
    def _indexed(self) -> tuple[tuple[str, SlotLeaf], ...]:
        """QSA's own leaves of its slots, kept as the cache keeps its keys (`KVSpec.slot_leaves`, paged on its
        rows' tables where it is paged): its indexer's raw keys and their rotary places, each slot's
        document's first slot, and each window's key and first slot, an entry a run of
        `indexer_compress_ratio` slots, at every capacity (one whose queries see all their windows too: a
        server's prompt, prefilled at its own width, merges its rows into its resident cache,
        `serving_kernel._placed`, with the windows it closed); none for a layer of no QSA."""
        if self.qsa is None:
            return ()
        ratio, width = self.qsa.indexer_compress_ratio, self.qsa.indexer_head_dim
        axes = ((3,) if self.mrope_section is not None else
                (len(self.rotary_axes),) if self.rotary_axes is not None else ())
        dtype = compute_dtype(self, self.ctx.dtype)
        raw = ((INDEX_KEYS, SlotLeaf((width,), dtype)), (INDEX_PLACES, SlotLeaf(axes, jnp.int32)))
        # Window state where the cache its state lives in may discard a window: its resident cache's
        # (`MixerContext.resident_seq_len`), so a narrow prompt's rows merge into it with their windows and a
        # cache whose queries see every window writes none.
        if (self.ctx.resident_seq_len or self.ctx.max_seq_len) // ratio <= self.qsa.blocks:
            return raw
        windows = (INDEX_WINDOWS, SlotLeaf((width,), dtype, per=ratio))
        if not self.ctx.kv_cache.documents:
            # A row's one document starts at slot 0 and closes a window every `ratio` slots from there.
            return (*raw, windows)
        return (*raw, (INDEX_STARTS, SlotLeaf((), jnp.int32)), windows,
                (INDEX_FIRSTS, SlotLeaf((), jnp.int32, -1, per=ratio)))

    @nn.nowrap
    def cache_spec(self, rows: int) -> CacheSpec:
        """Decode cache leaves for `rows` rows (KV cache, cursor, optional QSA indexer and short convs)."""
        convs = ({} if self.short_convs is None or self.ctx.kv_shared else
                 {'k_conv': self.k_conv.cache_spec(rows), 'v_conv': self.v_conv.cache_spec(rows)})
        if not self.ctx.causal or self.ctx.kv_shared:
            return convs
        return {**self._kv_spec(rows).leaves(), **cursor(rows), **convs}

    def _group_fields(self) -> tuple[str, ...]:
        return group_fields(self.ctx.causal, images=self.bidirectional_images,
                            blocks=self.bidirectional_blocks)

    @property
    def _cursor_step(self) -> bool:
        """Whether a single-token cached step reads its cache through a cursor mask (`_decode_masks`), which
        the decode routes read by identity (`_plain_step`, `_gathers_each`): every layer's but one with a
        relative bias, whose step reads as a cached block's does (`_cached_call`), its bias the band about its
        slot Rime's attention takes (`_logit_bias`), no mask or bias over the cache's every slot."""
        return self.relative_bias is None

    @property
    def _sows(self) -> bool:
        """Whether this call sows QK-Clip's per-head logit maxima (`QK`)."""
        return not self.is_initializing() and self.is_mutable_collection(QK)

    def _causal_implies_right_padding(self, metadata: AttentionMetadata | None, causal: bool) -> bool:
        """Whether causality alone keeps each real query off trailing padding, unless QK-Clip is sowing."""
        return metadata is not None and metadata.right_padded and causal and not self._sows

    @property
    def writes_squares(self) -> bool:
        """Whether the mixer returns the output projection's rows unchanged."""
        return (type(self).__call__ is CausalSelfAttention.__call__
                and type(self)._output is CausalSelfAttention._output)

    @nn.compact
    def __call__(self, x, call: MixerCall = PLAIN_CALL, train: bool = False, *,
                 _squares: RmsRead | None = None):
        decode, kv_store, attention_metadata = call.decode, call.kv_store, call.metadata
        if self.qsa is not None and (unread := call.given(QSA_UNREAD)):
            # A QSA layer reads no pairwise mask or key runs (`QSA_UNREAD`), refused however it is built or
            # called (alone, or by its block, which refuses what `QSASelfAttention.reads` leaves out), where
            # called alone it ran a pairwise mask as its keys' validity within its documents.
            raise ValueError(f"{self.name}: {type(self).__name__} does not read the call's "
                             f"{', '.join(unread)}, and would run it as if unset")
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
                 and not (self.ctx.attention_dropout_rate and train)
                 and not (kv_store is not None and self.ctx.pass_kv in kv_store))
        deferred = self._defers(decode, kv_store, local)
        together = decode and S == 1 and self._norms_together()  # a decoding token's heads (`_step_normed`)
        normed = not (deferred or together)
        query, gate, projected_kv = self._query(x, sites=call.site_inputs, normed=normed)
        reference = call.reference
        if reference is not None:
            # The reference's queries, through the same projection, norms (`_step_normed`'s too) and rotation,
            # each beside the call's own head, so one attention reads both (`ReadsReference`).
            self._refuse_reference(attention_metadata, decode)
            referenced, _, _ = self._query(reference.x, keys=False, normed=normed)
            query = constrain(paired_heads(query, referenced), HEADS)
        held = None
        if self.ctx.kv_shared:
            if kv_store is None or self.ctx.kv_store_key not in kv_store:
                raise ValueError(f"layer shares K/V under {self.ctx.kv_store_key!r} but no provider "
                                 "stashed them; the model has to pass one kv_store dict down its layer stack")
            key, value, positions, *held = kv_store[self.ctx.kv_store_key]
            missing = sorted(set(self._group_fields()) - set(held[1])) if decode else []
            if missing:
                raise ValueError(f"layer shares K/V under {self.ctx.kv_store_key!r} and reads {missing}, "
                                 "which its provider's cache does not keep: the provider's kind reads them "
                                 "too")
        else:
            key, value = self._projected_kv(x, self._whole_norm, projected_kv, call.site_inputs, call,
                                            normed=normed)
            if together:
                query, key = self._step_normed(query, key)

        # Whether a row's queries lie at its keys' indices in turn: a cached call's, or one's given no places.
        in_turn = (S > 1 if decode else positions is None and logical_positions is None
                   and not self.ctx.kv_shared)
        positions, append, prefix = self._step_positions(key, positions, attention_metadata, decode, S)
        places = positions if logical_positions is None else logical_positions
        counted = places if decode or logical_positions is None else counted_places(
            segment_ids, tokens.valid, logical_positions)
        rotary_positions = places
        if attention_metadata is not None and attention_metadata.rotary_positions is not None:
            rotary_positions = attention_metadata.rotary_positions
        own_value = value
        project = functools.partial(self._output, squares=_squares) if _squares else self._output
        query, key, prologues = self._placed_heads(query, key, value, positions, places, rotary_positions,
                                                   tokens, deferred, decode, kv_store)
        shared = self._pass_keys(kv_store, key, value, counted, segment_ids,
                                 cached=decode or append is not None or prefix is not None)
        if decode and attention_metadata is not None and attention_metadata.admitted is not None:
            attention = self._mixed_attended(query, key, value, positions, attention_metadata, x=x,
                                             rotary_positions=rotary_positions,
                                             key_input=(call.site_inputs or {}).get('k'), kv_store=kv_store)
            return project(attention, gate, B, S, own_value, progress)
        sinks = self.sink_proj(x).astype(at_least_fp32(x.dtype)) if self.projected_sinks else self.sinks
        if reference is not None and sinks is not None:
            sinks = paired_heads(sinks, sinks, axis=-1)
        if local:
            attention = checkpoint_name(local_attention(
                query, key, value, window=self.ctx.sliding_window, chunk=self.ctx.attention_chunk,
                places=None if logical_positions is None else counted,
                segment_ids=segment_ids,
                max_segments=None if segment_ids is None else tokens.max_segments,
                valid=tokens.valid, right_padded=tokens.right_padded,
                key_valid=_keys_valid(attention_metadata, B, S),
                dtype=self.ctx.dtype, precision=self.ctx.precision,
                force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                sinks=sinks,
                softcap=self.ctx.attn_logit_softcap), Residual.CONTEXT)
            return project(self._referenced(attention, reference), gate, B, S, own_value, progress)
        if refused := self._unhonoured(attention_metadata, "general"):
            raise ValueError(f"{self.name}: only a serving step's decode reads {', '.join(refused)}")
        masking = self._masking(query, key, value, positions, counted, held, rotary_positions, append,
                                prefix, kv_store, segment_ids, attention_metadata, decode)
        if shared is not None:
            masking = self._sourced(masking, shared)
        if self.qsa is not None:
            # A decode step reads its kept keys alone where its attention reads nothing beside them: no bias
            # over the cache's keys, sown logits, reference or dropout (a query's own sinks it takes).
            gathers = (not self.alibi and self.relative_bias is None and reference is None
                       and not self._sows and not (self.ctx.attention_dropout_rate and train)
                       and (attention_metadata is None or attention_metadata.position_bias is None))
            kept_keys = self._pass_kept(kv_store, lambda: self._selected(
                masking, x, rotary_positions, counted, append, decode,
                key_input=(call.site_inputs or {}).get('k'), gathers=gathers,
                reach=self._phase_reach(rotary_positions, None if decode else tokens, places)))
            masking = self._reads_kept(masking, kept_keys, append, decode)
        masking = masking._replace(listed=append is not None and prologues is None and reference is None
                                   and not (self.ctx.attention_dropout_rate and train)
                                   and self._lists(masking, append.store, attention_metadata))
        bias = self._logit_bias(x, masking, positions, places, counted, attention_metadata, decode, in_turn,
                                paired=reference is not None)
        # A gate the attention's epilogue applies per head reads its own heads, which a reference's pairs
        # double: it is applied past their difference (`_referenced`).
        apart = self.exclusive_self_attention and own_value is not None
        taken = (gate if (gate is not None and self.ctx.dex is None and self.ctx.ngpt is None
                          and reference is None and not apart) else None)
        attention = self._attended(masking, positions, append, sinks, train, bias=bias,
                                   prologues=prologues, gate=taken)
        return project(self._referenced(attention, reference), None if taken is not None else gate, B, S,
                       own_value, progress)

    def _placed_heads(self, query, key, value, positions, places, rotary_positions, tokens, deferred: bool,
                      decode: bool, kv_store) -> tuple[jax.Array, jax.Array, tuple[Hook, Hook] | None]:
        """Rotate/scale Q and K (or defer to prologues), apply post-rotary QK norm/nGPT, and stash KV."""
        prologues = freqs_cos = freqs_sin = None
        if deferred:
            freqs_cos, freqs_sin = self._rotary_angles(rotary_positions, query, tokens, places)
            query, key, prologues = self._prologues(query, key, freqs_cos, freqs_sin, query.shape[1])
        else:
            ratio = (None if self.ctx.attention_scale is None
                     else self.ctx.attention_scale * math.sqrt(self.ctx.head_dim))
            if self.nope:
                if ratio is not None:
                    query = scaled(query, ratio)
            else:
                freqs_cos, freqs_sin = self._rotary_angles(rotary_positions, query,
                                                           None if decode else tokens, places)
                if self.qk_norm_after_rotary:
                    turned = rotate(self._turned(query), freqs_cos, freqs_sin, pairs=self.rotary_pairs)
                    query = self.q_norm(turned, axes=HEADS)
                    if ratio is not None:
                        query = scaled(query, ratio)
                else:
                    query = rotate(self._turned(query), freqs_cos, freqs_sin, pairs=self.rotary_pairs,
                                   scale=ratio)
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

    def _logit_bias(self, x, masking: _Masking, positions, places, counted,
                    attention_metadata: AttentionMetadata | None, decode: bool, in_turn: bool, *,
                    paired: bool = False):
        """Combine ALiBi, caller position_bias, and optional relative bias; over a reference's paired heads
        (`paired`) each head's bias its pair's (`paired_bias`). A relative bias alone is `RelativeTerms`,
        whose form its route takes, where the call is one work list (`_lists`), or its queries, a decode
        step's or ones `in_turn`, lie among more keys than a band holds and no QK-Clip maxima are sown, whose
        probe writes every logit out."""
        bias = (alibi_bias(masking.key_places, self.ctx.num_heads, dtype=masking.query.dtype)
                if self.alibi else None)
        if attention_metadata is not None and attention_metadata.position_bias is not None:
            position_bias = attention_metadata.position_bias
            if decode:
                # Stated over the cache's slots, of which the call may read its rows' first alone.
                position_bias = within_reach(position_bias, masking.key.shape[-3])
            bias = position_bias if bias is None else bias + position_bias
        if paired and bias is not None:
            bias = paired_bias(bias)
        if (spec := self.relative_bias) is None:
            return bias
        batch, length, keys = x.shape[0], x.shape[1], masking.key.shape[-3]
        if decode:
            query_slots, key_slots = positions, jnp.arange(keys)
        elif keys == length:
            query_slots = key_slots = counted
        else:
            raise ValueError(f"{self.name}: a relative bias scores a call's own keys, and this call's "
                             f"{keys} keys are not its {length} tokens")
        states = self.relative(x).reshape(batch, length, self.ctx.num_heads, spec.rank)
        states = (clipped(states, spec.clip, 1e-6, self.relative_scale) if spec.clip is not None
                  else (states.astype(jnp.float32) * self.relative_scale).astype(states.dtype))
        if spec.temperature:
            states = self._tuned(states, places)
        if bias is None and (masking.listed or (
                (in_turn or decode) and not self._sows and spec.extent < keys)):
            return RelativeTerms(states, self.relative_bank, query_slots, key_slots)
        relative = relative_logits(states, self.relative_bank, query_slots, key_slots)
        return relative if bias is None else bias + relative

    @property
    def _whole_norm(self) -> bool:
        return self.ctx.qk_norm and self.ctx.qk_norm_scope == 'projection'

    @property
    def input_sites(self) -> tuple[str, ...]:
        if self.ctx.kv_shared:
            return ('q',)
        return ('q', 'k') if self.ctx.k_eq_v else ('q', 'k', 'v')

    def _query(self, x, keys: bool = True, sites: Mapping[str, jax.Array] | None = None,
               normed: bool = True):
        """Project and norm query heads, optional output gate, and optional packed/fused `(key, value)`."""
        B, S, _ = x.shape
        projected_kv = None
        group = self._group()
        if group is not None and self._packed():
            if not keys:
                # The query's columns alone (`column_product`), where no keys or values are read of `x` (a
                # reference's, `ReadsReference`, a context's query): the packed call's whole product where
                # those are no call's.
                query = column_product(self.qkv_proj, x, [(0, group.widths[0])])
                projected = group.split(self.qkv_proj(x))[0] if query is None else query
            else:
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
        return not self.ctx.kv_shared and not self.projected_sinks

    @nn.nowrap
    def context_heads(self) -> tuple[int, int, int]:
        return self.ctx.num_kv_heads, self.ctx.head_dim, self.value_dim

    def context_query(self, x):
        """Project, norm, and scale unrotated query heads and gate for `attend_context`."""
        query, gate, _ = self._query(x, keys=False)
        if self.qk_norm_after_rotary:
            query = self.q_norm(query, axes=HEADS)
        if self.ctx.attention_scale is not None:
            query = scaled(query, self.ctx.attention_scale * math.sqrt(self.ctx.head_dim))
        return query, gate

    def context_keys(self, context):
        """Project and norm unrotated key and value heads for `attend_context`."""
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
            key = constrain(self.k_norm(key, axes=KV_HEADS), KV_HEADS)
        return key, value

    def attend_context(self, query, gate, key, value, *, lengths, queries=None, segments=None,
                       max_segments=None, progress=None):
        """Attend `query` over external context `(key, value)` of valid `lengths`, then gate and project."""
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

    def _step_positions(self, key, positions, attention_metadata: AttentionMetadata | None,
                        decode: bool, S: int):
        """Resolve token positions, cache `Append`, and bidirectional canvas encoder `prefix`."""
        append = prefix = None
        if decode and attention_metadata is not None and attention_metadata.admitted is not None:
            refusal = mixed_attention_refusal(
                self.ctx, alibi=self.alibi, relative_bias=self.relative_bias is not None,
                projected_sinks=self.projected_sinks, short_convs=self.short_convs is not None)
            if refusal is not None:
                raise ValueError(f"a mixed serving step needs plain attention; {self.name}: {refusal}")
            return mixed_positions(self.get_variable("cache", CURSOR), attention_metadata.admitted,
                                   attention_metadata.valid), None, None
        if decode:
            if self.ctx.causal:
                if not self.ctx.kv_shared:
                    positions, append = open_kv_cache(
                        self, self._kv_spec(key.shape[0]), key,
                        valid=None if attention_metadata is None else attention_metadata.valid)
            elif self.ctx.kv_shared:
                raise ValueError("a bidirectional canvas over a cache shares no keys across layers: "
                                 "a sharing layer owns no cache of its own")
            elif not self.has_variable("cache", "cached_key"):
                raise ValueError("a bidirectional canvas has no KV cache of its own: prefill the prompt "
                                 "with the causal model first")
            else:
                prefix = self.get_variable("cache", CURSOR)
                positions = prefix[:, None] + jnp.arange(S)
        elif positions is None and not self.ctx.kv_shared:
            positions = jnp.arange(S)
        elif not self.ctx.kv_shared:
            positions = jnp.asarray(positions)
        return positions, append, prefix

    def _mask_kernel(self, query, key, decode: bool) -> AttentionImpl:
        """Kernel for materialized masks (`xla`, or cuDNN additive bias on multi-query cached prefills)."""
        return mask_kernel(chosen_attention(), query, key, as_bias=decode and query.shape[1] > 1,
                           dtype=self.ctx.dtype, precision=self.ctx.precision,
                           force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                           softcap=self.ctx.attn_logit_softcap,
                           sinks=bool(self.ctx.attention_sinks) or self.projected_sinks,
                           wide_logits=self.ctx.wide_logits)

    def _prefixed(self, query, key, value, places, prefix, attention_metadata: AttentionMetadata | None):
        """Join frozen cached prefix keys/values with bidirectional canvas tokens and build validity."""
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
        key_places = (concatenated([store.read_places(), jnp.broadcast_to(places, (B, S))], axis=-1)
                      if self._reads_places else jnp.arange(alloc + S))
        return (query, concatenated([cached_key.astype(key.dtype), key], axis=-3),
                concatenated([cached_value.astype(value.dtype), value], axis=-3),
                concatenated([valid_prefix, canvas_valid], axis=-1), key_places)

    def _masking(self, query, key, value, positions, places, held, rotary_positions, append, prefix,
                 kv_store, segment_ids, attention_metadata: AttentionMetadata | None,
                 decode: bool) -> _Masking:
        """Resolve cache/prefix keys and values alongside causality, window, documents, groups, and mask."""
        B, S = query.shape[:2]
        causal, mask, documents, implementation = self.ctx.causal, None, None, chosen_attention()
        key_places, history = places, {}
        window = (None if decode or not (causal or self.ctx.bidirectional_window)
                  else self.ctx.sliding_window)
        cursor = starts = prefix_valid = None
        whole_blocks = (prefix is None and append is None and not decode
                        and "block_groups" in self._group_fields()
                        and attention_metadata is not None and attention_metadata.whole_blocks)
        if prefix is not None:
            query, key, value, prefix_valid, key_places = self._prefixed(query, key, value, places, prefix,
                                                                         attention_metadata)
            causal, window = False, None
        elif self.ctx.kv_shared and decode:
            key_places, history = held
            if S == 1 and self._cursor_step:
                (mask, _), causal = self._decode_masks(positions, B, key.shape[-3], None, history), False
            else:
                last = jnp.max(jnp.asarray(positions).reshape(B, S), axis=-1, keepdims=True)
                documents, causal, window = self._cached_call(
                    positions, history, jnp.arange(key.shape[-3])[None, :] <= last)
            if (rotation := self.ctx.kv_cache.key_rotation(self.ctx.head_dim)) is not None:
                query = rotated(query, rotation)
        elif append is not None:
            (query, key, value, history, key_places, mask, starts, cursor, documents, causal,
             window) = self._appended(query, key, value, positions, places, append, kv_store, segment_ids,
                                      attention_metadata, (causal, window))
        elif segment_ids is not None:
            laid = None if attention_metadata is None else attention_metadata.coordinates
            one_doc = (not decode and laid is not None and laid.max_segments == 1 and laid.forks is None
                       and self._causal_implies_right_padding(attention_metadata, causal)
                       and not whole_blocks)
            if not one_doc:
                documents = segment_ids
        read_groups = ({name: history[name] if decode else jnp.asarray(raw, jnp.int32)
                        for name in self._group_fields()
                        if (raw := getattr(attention_metadata, name)) is not None}
                       if prefix is None and not (decode and S == 1 and self._cursor_step)
                       and attention_metadata is not None
                       else {})
        groups = _Groups(read_groups.get("block_groups"), read_groups.get("image_groups"))
        if whole_blocks:
            causal, window, groups = False, None, groups._replace(block_groups=None)
        masked = functools.partial(self._mask_kernel, query, key, decode)
        cached = isinstance(documents, CrossDocuments)
        if (cached or groups != _Groups()) and chosen_attention() != 'auto':
            implementation = masked()
        valid = prefix_valid
        if (prefix is None and not cached and attention_metadata is not None
                and (decode or (attention_metadata.valid is not None
                                and not self._causal_implies_right_padding(attention_metadata, causal)))):
            valid = None if decode else attention_metadata.valid
            if decode or chosen_attention() != 'auto':
                implementation = masked()
        anchor = None
        if decode and attention_metadata is not None and attention_metadata.forks is not None:
            if DOCUMENTS not in history:
                raise ValueError(f"{self.name}: a cached call over forks continues its row's cache, which "
                                 "this call reads none of")
            anchor = fork_anchor(jnp.asarray(positions).reshape(B, S), history[DOCUMENTS])
        own = None if attention_metadata is None else call_visibility(
            attention_metadata, rotary_positions, batch=B, queries=S, keys=key.shape[-3],
            key_places=key_places, sliding_window=self.ctx.sliding_window, cached=decode, anchor=anchor,
            groups=self._group_fields())
        runs = query_places = query_slots = None
        if own is not None:
            if own.mask is not None or decode or chosen_attention() != 'auto':
                implementation = masked()
            mask, runs, window, key_places, query_places, valid = own
            causal, documents, places = False, None, key_places if query_places is None else query_places
            query_slots = None if anchor is None else fork_slots(attention_metadata, B, S, anchor[0])
            groups = (_Groups(block_groups=groups.block_groups)
                      if not decode or query_slots is not None else _Groups())
        elif (key_valid := _keys_valid(attention_metadata, B, key.shape[-3], cached=decode)) is not None:
            if mask is not None:
                mask, implementation = mask & key_valid[:, None, None, :], masked()
            else:
                valid = key_valid if valid is None else jnp.asarray(valid, bool) & key_valid
        if self.ctx.attention_chunk is not None:
            mask = dense_visibility(mask, documents, causal, window, valid, runs, places, key_places, S,
                                    key.shape[-3], self.ctx.attention_chunk,
                                    block_groups=groups.block_groups, image_groups=groups.image_groups,
                                    query_slots=query_slots)
            causal, window, documents, groups, valid, runs = False, None, None, _Groups(), None, None
            implementation = masked()
        max_segments = (None if documents is None
                        else cached_segments(1 if segment_ids is None else coordinates_of(
                            attention_metadata, B, S).max_segments) if isinstance(documents, CrossDocuments)
                        else coordinates_of(attention_metadata, B, S).max_segments)
        return _Masking(query, key, value, causal, window, mask, documents, max_segments, implementation,
                        cursor, starts, key_places, groups, valid, runs, query_places, query_slots)

    def _appended(self, query, key, value, positions, places, append, kv_store, segment_ids,
                  attention_metadata: AttentionMetadata | None, visibility: tuple):
        """Append KV to cache, update document/group history, and derive decode masks or cached call spans."""
        B, S = query.shape[:2]
        causal, window = visibility
        mask = starts = cursor = documents = None
        key, value = append(key, value)
        query = append.query(query)
        history = {**{name: append.groups(name, None if attention_metadata is None
                                          else getattr(attention_metadata, name))
                      for name in self._group_fields()},
                   DOCUMENTS: append.documents(segment_ids)}
        if S == 1 and self._cursor_step:
            (mask, starts), causal = self._decode_masks(
                positions, B, key.shape[-3], cached_validity(self, key.shape[-3]), history), False
            cursor = mask
        else:
            documents, causal, window = self._cached_call(positions, history,
                                                          cached_validity(self, key.shape[-3]))
        key_places = append.places(places) if self._reads_places else jnp.arange(key.shape[-3])
        if kv_store is not None and self.ctx.kv_store_key is not None:
            kv_store[self.ctx.kv_store_key] = (key, value, positions, key_places, history)
        return query, key, value, history, key_places, mask, starts, cursor, documents, causal, window

    def _pass_keys(self, kv_store: dict | None, key: jax.Array, value: jax.Array, places, documents, *,
                   cached: bool) -> PassKV | None:
        """What a looped block's first pass published of this layer (`MixerContext.pass_kv`), where this call
        is a later pass's, whose queries read it beside their own keys (`_sourced`); else None, a first pass's
        call publishing its own: its keys and values as its kernel reads them (rotated, normed, scaled),
        each key's place and document (`PassKV`)."""
        name = self.ctx.pass_kv
        if name is None or kv_store is None:
            return None
        if cached:
            raise ValueError(f"{self.name}: a cached call of a layer whose later passes read its first "
                             "pass's keys (`pass_kv`) reads them from its passes' caches, which it keeps "
                             "none of")
        if self.qsa is not None:
            raise ValueError(f"{self.name}: a QSA indexer chooses among its call's own keys, and a later "
                             "pass reading its first pass's keys (`pass_kv`) reads two sources of them")
        if name in kv_store:
            return kv_store[name]
        B, S = key.shape[:2]
        kv_store[name] = PassKV(key, value, jnp.broadcast_to(jnp.asarray(places, jnp.int32), (B, S)),
                                None if documents is None else jnp.asarray(documents))
        return None

    def _sourced(self, masking: _Masking, shared: PassKV) -> _Masking:
        """`masking` of a looped block's later pass (the Loop-Pass Transformer's, arXiv 2610.02383): each
        query attends one softmax over two sources of keys laid one after the other, the first pass's
        (`shared`) at the tokens of its causal prefix, and its own pass's at its last `pass_kv_window + 1`
        tokens (its own among them, so a window of 0 reads it still), each within what the call shows it
        (its document, its layer's window, its validity). Each source is its own run of keys (`key_runs`); a
        call whose visibility a pairwise mask, groups or another sequence's slots state reads that mask over
        both, its own source's within the window. The windows count a row's tokens, as a pass's ring of keys
        holds them."""
        query, own = masking.query, masking.key
        B, S, keys = query.shape[0], query.shape[1], own.shape[-3]
        first, width = shared.keys.shape[-3], self.ctx.pass_kv_window or 0
        key = jnp.concatenate([shared.keys, own], axis=-3)
        value = jnp.concatenate([shared.values, masking.value], axis=-3)
        key_places = jnp.concatenate([shared.key_places, jnp.broadcast_to(masking.key_places, (B, keys))],
                                     axis=-1)
        index = jnp.arange(S, dtype=jnp.int32)
        dense = (masking.mask is not None or masking.groups != _Groups() or masking.query_places is not None
                 or masking.query_slots is not None or isinstance(masking.runs, KeyBits))
        if dense:
            # What the call shows each query of its own keys, as its attention would read it (`_attended`).
            held = (None if (masking.valid is None and masking.runs is None) or masking.window is None
                    else masking.key_places if masking.query_places is None
                    else (masking.query_places, masking.key_places))
            seen = visibility_mask(S, keys, masking.causal, masking.window, masking.mask, masking.documents,
                                   block_groups=masking.groups.block_groups,
                                   image_groups=masking.groups.image_groups, key_valid=masking.valid,
                                   key_runs=masking.runs, places=held, query_slots=masking.query_slots)
            near = (index[:, None] - jnp.arange(keys, dtype=jnp.int32)[None, :]) <= width
            return masking._replace(
                key=key, value=value, key_places=key_places, causal=False, window=None,
                mask=jnp.concatenate([seen, seen & near], axis=-1), documents=None, max_segments=None,
                valid=None, runs=None, groups=_Groups(), query_places=None, query_slots=None,
                implementation=self._mask_kernel(query, key, False))
        ids = masking.documents
        begins = jnp.zeros((B, S), jnp.int32) if ids is None else document_begins(ids)
        lo = (begins if masking.window is None
              else jnp.maximum(begins, index - window_sides(True, masking.window)[0]))
        near, end = jnp.maximum(lo, index - width), jnp.broadcast_to(index + 1, (B, S))
        if masking.runs is None:
            runs = jnp.stack([jnp.stack([lo, end], -1), jnp.stack([near + first, end + first], -1)], -2)
        else:
            # The call's own runs over its keys, each read within either source's bounds.
            starts, ends = masking.runs[..., 0], jnp.minimum(masking.runs[..., 1], end[..., None])
            runs = jnp.concatenate([
                jnp.stack([jnp.maximum(starts, lo[..., None]), ends], -1),
                jnp.stack([jnp.maximum(starts, near[..., None]) + first, ends + first], -1)], axis=-2)
        documents = None if ids is None else CrossDocuments(
            ids, jnp.concatenate([ids if shared.documents is None else shared.documents, ids], axis=-1))
        valid = None if masking.valid is None else jnp.concatenate([masking.valid] * 2, axis=-1)
        implementation = (masking.implementation if chosen_attention() == 'auto'
                          else self._mask_kernel(query, key, False))
        return masking._replace(key=key, value=value, key_places=key_places, causal=False, window=None,
                                documents=documents, valid=valid, runs=runs, implementation=implementation)

    def _pass_kept[Chosen](self, kv_store: dict | None, choose: Callable[[], Chosen]) -> Chosen:
        """The keys a QSA call's queries read (`Kept`, `_mixed_kept`): what its indexer chooses (`choose`),
        or, where a looped model's passes share one selection (`MixerContext.pass_selection`), what the
        block's first pass chose at this layer, its later passes running no indexer and writing none of its
        leaves; each pass still projects, caches and reads keys and values of its own."""
        name = self.ctx.pass_selection
        if name is None or kv_store is None:
            return choose()
        if name not in kv_store:
            kv_store[name] = choose()
        return kv_store[name]

    def _reads_kept(self, masking: _Masking, kept: Kept, append, decode: bool) -> _Masking:
        """`masking` whose queries read the keys `kept` names alone, their own documents' and visible ones as
        its choice counted them: each query's own slots of its cache (`_kept_alone`), or every key its cache's
        rows hold through its bits or its mask."""
        if kept.slots is not None:
            return self._kept_alone(masking, kept.slots, kept.counts)
        if kept.mask is None and append is None:
            # A training call's bits beside its own causal, document and validity operands.
            return masking if kept.runs is None else masking._replace(runs=kept.runs)
        if kept.mask is None and kept.runs is None:
            # The call as it came: its decode route tells its mask by identity (`_attended`).
            return masking
        implementation = masking.implementation
        if kept.mask is not None:
            if append is not None:
                # A selection written out as a mask (a layer some interceptor watches, an adapter's; one whose
                # weights are observed or biased), as wide as the slots its keys are read at.
                masking = masking.within(kept.mask.shape[-1])
            implementation = self._mask_kernel(masking.query, masking.key, decode)
        # A choice among the slots its call reaches, read over as many keys as its attention is handed.
        runs = kept.runs.over(masking.key.shape[-3]) if isinstance(kept.runs, KeyBits) else kept.runs
        return masking._replace(mask=kept.mask, runs=runs, causal=False, window=None, documents=None,
                                max_segments=None, valid=None, cursor=None, starts=None, groups=_Groups(),
                                query_places=None, implementation=implementation)

    def _selected(self, masking: _Masking, x, rotary_positions, places, append, decode: bool, *,
                  key_input: jax.Array | None = None, gathers: bool = False, reach=None) -> Kept:
        """The keys QSA's indexer chooses for a call's queries (`Kept`, read by `_reads_kept`): its selected
        windows as its keys' bits on causal training calls (`qsa_bits`). A cache keeps raw keys and their
        rotary places beside its keys (its slot leaves, `_indexed`) and selects among its visible slots, and
        where a query may discard a window, each slot's document's first slot (`call_starts`) and each
        window's key as its document's keys close it (`_windows_closed`, normed by the norm's arithmetic
        alone), whatever the call sees or observes: a decode step whose attention reads its keys alone
        (`gathers`) scores those and names its kept keys' slots (`_kept`), no pass over the cache's
        capacity, a paged cache's through its rows' tables; one observing or replacing the indexer's norm
        scores its own windows, from their raw keys (`_windows_read`). Its indexer's keys read the input its
        layer's keys do (`key_input`, their site's where they read one of their own: `input_sites`), its
        queries `x`.
        """
        B, S = x.shape[:2]
        query, raw = self.indexer(x, key_input)
        # A token's rotary place, or under M-RoPE its place on each axis `[B, S, 3]`.
        rotary = jnp.asarray(rotary_positions, jnp.int32)
        rotary = jnp.broadcast_to(rotary, (B, S, *rotary.shape[2:]) if rotary.ndim == 3 else (B, S))
        keys, key_places, store = raw, rotary, None
        if append is not None:
            store = append.store
            leaves = dict(store.slot_leaves)
            written_as(INDEX_KEYS, leaves[INDEX_KEYS].dtype, raw.dtype)
            # A text token's M-RoPE place is the same on each axis the cache keeps.
            axes = leaves[INDEX_PLACES].shape
            placed = jnp.broadcast_to(rotary[..., None] if rotary.ndim == 2 and axes else rotary,
                                      (B, S, *axes))
            store.put_entries(INDEX_KEYS, raw, append.positions)
            store.put_entries(INDEX_PLACES, placed, append.positions)
            # Every slot's, which a decode step over the cached windows reads none of.
            keys, key_places = store.entries(INDEX_KEYS), store.entries(INDEX_PLACES)
        # Every complete block consumes a disjoint set of slots, and QSA always
        # keeps the tail. A decode query sees the cache's extent, not its own.
        assert self.qsa is not None
        # The indexer's heads turn by the layer's own rotary (`dew.nn.qsa`), its first dims and the rest
        # passed through (`rotate`), so a layer turning more dims than an indexer head holds builds none.
        cos, sin = self._rotary_angles(rotary_positions, query, reach=reach)
        if 2 * cos.shape[-1] > query.shape[-1]:
            raise ValueError(f"QSA's indexer turns its heads by the layer's own rotary, whose "
                             f"{2 * cos.shape[-1]} dims are past its indexer_head_dim of {query.shape[-1]}: "
                             "a partial_rotary_factor within it or a wider indexer_head_dim builds")
        all_visible = keys.shape[1] // self.qsa.indexer_compress_ratio <= self.qsa.blocks
        traced = self._norm_traced
        starts = None
        if store is None:
            turn = self._window_turn(lambda first: gather_positions(key_places, first, like=first), reach)
        else:
            turn = self._window_turn(functools.partial(store.entries, INDEX_PLACES), reach)
            if INDEX_WINDOWS in dict(store.slot_leaves):
                # The cache keeps the windows its keys' documents close, whatever this call sees or observes,
                # however few its own capacity holds (`_indexed`).
                starts = self._starts_written(store, append.positions)
                self._windows_closed(store, append.positions, starts, turn)
        if all_visible and not traced:
            if self.is_initializing():
                self.indexer.pooled(keys[:, :1])
            return Kept()

        query = rotate(query, cos, sin)
        # A cache whose queries see every window reads them densely, observed or not.
        if store is not None and starts is not None and not all_visible:
            if gathers and self._gathers_each(masking, S):
                return self._draft_kept(query, starts, append.positions, store, turn, traced)
            if S > 1 and self._ordinary(masking):
                return self._bits_kept(query, store, append, self._windows_read(store, turn, traced))
            if self._hides_keys(masking, S):
                return self._seen(masking, query, keys, store, append, turn, traced, gathers=gathers)
        if (not decode and append is None and not traced and masking.causal and masking.mask is None
                and masking.runs is None and masking.implementation in ("auto", "rime")):
            return Kept(runs=qsa_bits(self.qsa, query, keys, masking.documents, masking.valid, turn,
                                      self.indexer, kept=x.size * x.dtype.itemsize))

        if store is not None:
            # A selection written out as a mask (a layer some interceptor watches, an adapter's; one whose
            # weights are observed or biased), as wide as the slots its keys are read at.
            masking = masking.within(keys.shape[1])
        groups = masking.groups
        visible = dense_visibility(masking.mask, masking.documents, masking.causal, masking.window,
                                   masking.valid, masking.runs, places, masking.key_places, S, keys.shape[1],
                                   None, block_groups=groups.block_groups, image_groups=groups.image_groups,
                                   query_slots=masking.query_slots)
        visible = jnp.broadcast_to(visible, (B, 1, S, keys.shape[1]))[:, 0]
        selected = qsa_selection(self.qsa, query, keys, visible, turn, self.indexer)
        return Kept() if all_visible else Kept(mask=selected[:, None])

    def _starts_written(self, store: KVStore, slots, rows=None) -> jax.Array:
        """The call's keys' documents' first slots `[B, S]` (`call_starts`, reading the documents of the
        call's slots and the ones before alone), kept at their slots, of `rows` where given (a mixed call's
        pieces')."""
        if not store.layout.documents:
            return jnp.zeros_like(slots)  # A row's one document starts at slot 0.
        capacity = self.ctx.max_seq_len
        first = jnp.min(jnp.where(slots >= 0, slots, capacity), axis=1, keepdims=True)
        starts = call_starts(slots, store.read_slots_at(DOCUMENTS, jnp.maximum(slots, 0), rows),
                             store.read_slots_at(DOCUMENTS, jnp.maximum(slots - 1, 0), rows),
                             store.entries(INDEX_STARTS, jnp.clip(first - 1, 0, capacity - 1), rows))
        store.put_entries(INDEX_STARTS, starts, slots, rows)
        return starts

    def _windows_closed(self, store: KVStore, slots, starts, turn, rows=None) -> None:
        """The windows the call's keys at `slots` close (`closed_windows`, their documents' first slots
        `starts`), their keys (`window_keys`: their raw keys' means, of their slots' raw keys alone, normed by
        the norm's arithmetic and turned by `turn`) kept at their entries, their first slots over the ratio,
        of `rows` where given."""
        assert self.qsa is not None
        closing = closed_windows_compact(self.qsa, slots, starts)
        entries = jnp.where(closing >= 0, closing // self.qsa.indexer_compress_ratio, -1)
        store.put_entries(INDEX_WINDOWS, self._window_keys(store, closing, turn, rows), entries, rows)
        if store.layout.documents:
            store.put_entries(INDEX_FIRSTS, closing, entries, rows)

    @staticmethod
    def _starts_read(store: KVStore, rows: GroupedRows | None = None) -> jax.Array:
        """The first slot of the document of each slot the call reads, `[B, T]` (of `rows` where given): slot
        0's where a row holds one document, which the cache keeps none of."""
        if store.layout.documents:
            return store.entries(INDEX_STARTS, rows=rows)
        return jnp.zeros((store.rows if rows is None else rows.within.shape[0], store.reached), jnp.int32)

    def _windows_read(self, store: KVStore, turn, traced: bool, rows=None
                      ) -> tuple[jax.Array | PagedEntries, jax.Array | PagedEntries | None]:
        """The cache's windows a call scores, their keys `[B, G, width]` and first slots `[B, G]` (of `rows`
        where given): those it keeps (`_windows_closed`), a paged store's where they lie (`PagedEntries`) so
        neither keys nor `INDEX_FIRSTS` gather full table width (rows 19335, 19417), or, where the call
        observes or replaces its indexer's norm (`traced`), its own from their raw keys (`window_keys`,
        traced), turned by `turn`. A row of one document closes a window every ratio slots from slot 0, so
        untraced calls pass `firsts=None` with no full-width broadcast."""
        assert self.qsa is not None
        ratio, paged = self.qsa.indexer_compress_ratio, store.layout.page_size is not None
        if traced:
            own = jnp.arange(store.reached // ratio, dtype=jnp.int32)
            if not store.layout.documents:
                count = store.rows if rows is None else rows.within.shape[0]
                firsts = jnp.broadcast_to(own * ratio, (count, own.size))
            else:
                firsts = store.entries(INDEX_FIRSTS, rows=rows)
                firsts = jnp.where(firsts // ratio == own, firsts, -1) if paged else firsts
            return self._window_keys(store, firsts, turn, rows, traced=True), firsts
        blocks = (store.paged_entries if paged else store.entries)(INDEX_WINDOWS, rows=rows)
        if not store.layout.documents:
            return blocks, None
        firsts = (store.paged_entries if paged else store.entries)(INDEX_FIRSTS, rows=rows)
        return blocks, firsts

    def _window_keys(self, store: KVStore, firsts, turn, rows=None, *, traced: bool = False) -> jax.Array:
        """The keys (`window_keys`) of the windows from slots `firsts` `[B, N]` (-1 none) over the raw keys
        the cache keeps (of `rows` where given)."""
        assert self.qsa is not None
        ratio = self.qsa.indexer_compress_ratio
        raw = store.entries(INDEX_KEYS, window_slots(self.qsa, firsts), rows)
        means = window_means(self.qsa, raw.reshape(*firsts.shape, ratio, -1))
        return window_keys(self.indexer, means, firsts, turn, traced=traced)

    @property
    def _norm_traced(self) -> bool:
        """Whether the call observes or replaces its indexer's key norm (`capture_intermediates`,
        `nn.intercept_methods`), so it scores its windows by that norm (`_windows_read`)."""
        return (observed(self.indexer.k_layernorm) or intercepting(self.indexer)
                or intercepting(self.indexer.k_layernorm))

    def _window_turn(self, places: Callable, reach=None) -> Callable:
        """`dew.nn.qsa`'s `turn`: block keys `[B, G, width]` turned by the places `places(first)` reads at
        their first slots `first` `[B, G]` (the call's own, or those the cache keeps, `INDEX_PLACES`), at the
        LongRoPE reach the call's attention reads (`_phase_reach`: its tokens' `[B, S]`, read at a window's
        first key, or its rows' `[B, 1]`), None where the layer takes no LongRoPE."""
        def turn(blocks, first):
            reached = (None if reach is None else jnp.broadcast_to(reach, first.shape) if reach.shape[1] == 1
                       else gather_positions(reach, jnp.clip(first, 0, reach.shape[1] - 1), like=first))
            cos, sin = self._rotary_angles(places(first), blocks, reach=reached)
            return rotate(blocks, cos, sin)
        return turn

    def _gathers_each(self, masking: _Masking, queries: int) -> bool:
        """Whether a cached call's queries each read the keys they keep alone (`_kept_read`): a decode step's
        one, its cache's decode masks its own; or a cached call's several (a speculative block, a short
        continuation) in documents of their own, no fork's ancestors among their keys, while its queries'
        kept keys are fewer than a row's slots (`[B, S, K]` gathered against `[B, S, capacity]` masked). A
        query sees its own document's keys alone either way, its windows and prefix all of them where its
        document holds no more windows than it keeps."""
        assert self.qsa is not None
        if queries == 1:
            return masking.mask is masking.cursor and masking.valid is None
        return self._ordinary(masking) and queries * self.qsa.kept_keys <= masking.key.shape[-3]

    def _lists(self, masking: _Masking, store: KVStore, metadata: AttentionMetadata | None) -> bool:
        """Read a single-document cache by spans when planning admits the work list.

        A relative band scores each query near its slot, including a single-token decode.
        Otherwise the list is for speculative verification or a prompt that fits a tile.
        """
        queries = masking.query.shape[1]
        sinks = self.sinks if not self.projected_sinks else jax.ShapeDtypeStruct(
            masking.query.shape[:3], jnp.float32)
        if self.relative_bias is None and (queries <= 1 or not (is_staged() or (
                store.layout.page_size is not None
                and store.tile(masking.query, self.ctx.attn_logit_softcap, sinks) == queries))):
            return False
        ordinary = self._ordinary(masking) and not any(field is not None for field in masking.groups)
        width = None if self.relative_bias is None else self.relative_bias.extent
        return (ordinary and masking.kept is None and not self._sows
                and (metadata is None or metadata.position_bias is None)
                and not (self._reads_places or self.ctx.kv_cache.documents)
                and self._one_work_list(store, masking.query, sinks, band_width=width))

    @staticmethod
    def _ordinary(masking: _Masking) -> bool:
        """Whether a cached call's queries see their own documents' keys alone (a speculative block, a
        continuation), no mask, runs, key validity or fork's ancestors among their keys (`_kept_read`,
        `_bits_kept`): the windows its cache keeps are each document's every key in turn
        (`closed_windows`), its queries' windows where they see each one (`_hides_keys` where they do not)."""
        return (masking.mask is None and masking.runs is None and masking.valid is None
                and masking.query_slots is None)

    @staticmethod
    def _hides_keys(masking: _Masking, queries: int) -> bool:
        """Whether a cached call's queries see their own documents' keys but some its call hides
        (`attention_key_valid`, `_seen`): a decode step's one query under a mask past its cursor's, its
        visible keys alone, or several under the keys' validity beside their documents; no runs, window
        or fork's ancestors among them, so a visible key's rank in its document is every query's of it."""
        if masking.runs is not None or masking.window is not None or masking.query_slots is not None:
            return False
        if queries == 1:
            return (masking.mask is not None and masking.mask is not masking.cursor
                    and masking.valid is None)
        return masking.valid is not None and masking.mask is None

    def _seen(self, masking: _Masking, query, keys, store: KVStore, append, turn, traced: bool, *,
              gathers: bool) -> Kept:
        """The keys kept by a cached call whose queries see their own documents' keys but some its call hides
        (`_hides_keys`): its windows those of the keys it sees (`seen_windows`, pooled from their raw keys
        `keys` `[B, T, width]`, where the cache's are each document's every key), each query's kept keys by
        their slots (`seen_slots`) where it reads its kept keys alone (`gathers`) and
        they hold in its row's slots, else its selection packed as bits over its row's keys (`seen_bits`,
        `_bits_kept`'s route): no `[B, S, capacity]` visibility formed, whatever its validity (a 16-token
        verify over 32768 slots)."""
        assert self.qsa is not None
        B, S = query.shape[:2]
        capacity = keys.shape[1]
        places = append.positions
        # Each slot's document's first slot (`_starts_written`), each query's its own.
        firsts = self._starts_read(store)
        own = gather_positions(firsts, jnp.maximum(places, 0), like=places)
        if masking.mask is not None:
            # A decode step's one query: the keys its mask shows it (`_hides_keys`), within the slots its call
            # reaches (`kv_cache.reaching`), where its raw keys lie.
            seen = jnp.broadcast_to(masking.mask[..., :capacity], (B, 1, 1, capacity))[:, 0, 0]
        else:
            assert masking.valid is not None
            seen = (filled_slots(jnp.max(places, axis=1) + 1, capacity)
                    & jnp.asarray(masking.valid, bool)[:, :capacity])
        # A document's id its first slot past zero, a key no query sees none's.
        key_docs = jnp.where(seen, firsts + 1, 0)
        query_docs = jnp.where(places >= 0, own + 1, 0)
        windows, chosen, tail = seen_windows(self.qsa, query, keys, key_docs, places, query_docs, turn,
                                             self.indexer, traced=traced)
        if gathers and (S == 1 or S * self.qsa.kept_keys <= capacity):
            return Kept(*seen_slots(self.qsa, windows, chosen, tail, places, own, key_docs))
        return Kept(runs=seen_bits(self.qsa, windows, chosen, tail, places, key_docs, query_docs))

    def _bits_kept(self, query, store: KVStore, append, windows) -> Kept:
        """An ordinary cached call whose queries' kept keys outnumber a row's slots (`_gathers_each`): each
        query's selection over its row's cache packed as bits (`piece_bits`: the cache's windows it scores,
        `windows`, and its unfinished prefix, each key off its slot's document's first slot), which its
        attention reads over the row's keys, no `[B, S, capacity]` mask formed and no raw keys pooled again
        (a 16-token verify at a budget of 2048, ratio 4, over 32768 slots)."""
        assert self.qsa is not None
        blocks, firsts = windows
        # A row's slots its keys fill, its call's among them, of those its reads reach (`reaching`); a padding
        # row's (all -1) none.
        starts = self._starts_read(store)
        filled = filled_slots(jnp.max(append.positions, axis=1) + 1, starts.shape[1])
        return Kept(runs=piece_bits(self.qsa, query, blocks, firsts, append.positions, starts, filled,
                                    self.indexer))

    def _kept(self, query, start, place, windows) -> Kept:
        """Decoding queries' kept keys by their slots `[B, Q, K]` and counts `[B, Q]` (`decode_slots`), their
        indexer queries `query` `[B, Q, heads, width]` at slots `place` `[B, Q]` of documents from `start`
        `[B, Q]`, over the windows `windows` they score (`_windows_read`)."""
        assert self.qsa is not None
        blocks, firsts = windows
        return Kept(*decode_slots(self.qsa, query, blocks, firsts, jnp.where(place >= 0, start, 0), place,
                                  self.indexer))

    def _draft_kept(self, query, start, place, store: KVStore, turn, traced: bool) -> Kept:
        """A cached call's queries' kept keys, chosen over the windows `store` holds (`_kept`,
        `_windows_read`), but in a draft whose steps share the choice (`Speculative.share_selection`, the
        `DRAFT_SELECTION` its caller holds mutable): the first step of the draft this layer runs chooses, and
        each after it reads what that one kept and, past it, the slots the draft has fed since, its own at
        `place` `[B, 1]` the last (-1 for a row that drafts no more, which reads nothing further). So a draft
        of any length ranks a layer's windows once, and none of its own tokens is hidden from it."""
        # A draft's step feeds each row one candidate.
        shares = (not self.is_initializing() and place.shape[1] == 1
                  and self.is_mutable_collection(DRAFT_SELECTION))
        if shares and self.has_variable(DRAFT_SELECTION, "kept"):
            slots, count, *_ = self.get_variable(DRAFT_SELECTION, "kept")
            at, fed = jnp.arange(slots.shape[-1] + 1, dtype=jnp.int32), place >= 0
            slots = jnp.where(fed[..., None] & (at == count[..., None]), place[..., None],
                              jnp.pad(slots, ((0, 0), (0, 0), (0, 1))))
            kept = Kept(slots, count + fed)
        else:
            kept = self._kept(query, start, place, self._windows_read(store, turn, traced))
        if shares:
            self.put_variable(DRAFT_SELECTION, "kept", kept)
        return kept

    @staticmethod
    def _kept_alone(masking: _Masking, slots, count) -> _Masking:
        """A cached call's attention, each query over the first `count` `[B, S]` of its own `slots` `[B, S,
        K]` alone (`_kept_read`), a query the decode route's row, so neither its selection nor its attention
        passes over the cache's capacity or masks it."""
        return masking._replace(causal=False, window=None, mask=None, documents=None, max_segments=None,
                                cursor=None, starts=None, groups=_Groups(), valid=None, runs=None,
                                query_places=None, reads=count, kept=slots)

    def _kept_read(self, store: KVStore, query, slots, count, sinks, gate=None) -> jax.Array:
        """Each query of `query` `[B, S, heads, width]` over the first `count` `[B, S]` of its own `slots`
        `[B, S, K]` of its row's cache, as a decode step's one reads its row (`_decode_step`): a paged cache's
        where they lie, else their copy (`KVStore.gather`). A query of no key (a padding one, or one whose
        call hides every key from it) is zero, as attention over none gives it (the reference's zero
        row): the slot its launch reads instead is not its own."""
        B, S, K = slots.shape

        def copied() -> tuple[jax.Array, jax.Array]:
            key, value = store.gather(slots.reshape(B, S * K))
            return key.reshape(B * S, K, *key.shape[2:]), value.reshape(B * S, K, *value.shape[2:])

        # A query's own sinks (`projected_sinks`, `[B, S, heads]`) its row's; a head's every row's.
        sunk = sinks if sinks is None or sinks.ndim < 3 else sinks.reshape(B * S, 1, -1)
        reads = jnp.maximum(count, 1).reshape(-1)
        gate = None if gate is None else gate.reshape(B * S, 1, *gate.shape[2:])
        out = self._decode_step(store, query.reshape(B * S, *query.shape[2:]), copied, reads, reads, None,
                                sunk, gate=gate, at=slots)
        out = out.reshape(B, S, *out.shape[2:])
        return jnp.where((count > 0)[..., None, None], out, jnp.zeros_like(out))

    @property
    def _reads_places(self) -> bool:
        return self.ctx.attention_chunk is not None or self.alibi

    def _attended(self, masking: _Masking, positions, append, sinks, train: bool, *, bias=None,
                  prologues: tuple[Hook, Hook] | None = None, gate=None):
        """Run paged/decode-step or general attention (`scaled_dot_product_attention`) and optional QK sow; a
        call `masking` has `listed` as one work list over its rows' keys."""
        query_prologue, key_prologue = (None, None) if prologues is None else prologues
        output_hook = self._gated_hook(gate)
        (query, key, value, causal, window, mask, documents, max_segments, implementation, cursor, starts,
         key_places, groups, valid, runs, query_places, query_slots, reads, kept, listed) = masking
        if kept is not None:
            return self._kept_read(append.store, query, kept, reads, sinks, gate)
        if listed:
            band_bias = None if bias is None else bias.band()
            attention = self._spanned(append.store, query, append.positions, None, self.ctx.sliding_window,
                                      sinks, bias=band_bias)
            if gate is not None:
                attention = gated(attention, gate, self.ctx.output_gate_activation)
            return checkpoint_name(attention, Residual.CONTEXT)
        B, S = query.shape[:2]
        blocks, images = groups.block_groups, groups.image_groups
        held = (None if (valid is None and runs is None) or window is None
                else key_places if query_places is None else (query_places, key_places))
        sowing = self._sows
        if sowing:
            # The probe's visibility formed of its operands whole beside the queries' sequence, as its
            # logits are (`whole_beside`): a key-split pairwise mask or a documents' ids split on both sides.
            seen_mask, seen_documents, seen_valid, seen_runs, seen_places = whole_beside(
                query, (mask, documents, valid, runs, held))
            seen = visibility_mask(S, key.shape[-3], causal, window, seen_mask, seen_documents,
                                   block_groups=blocks, image_groups=images, key_valid=seen_valid,
                                   key_runs=seen_runs, places=seen_places, query_slots=query_slots)
            found = with_context_logits(self, max_attention_logits(query, key, mask=seen,
                                                                   bias=dense_bias(bias, key.shape[-3])))
            self.sow(QK, "max_logits", found)
            self.sow(QK, "kv_heads", jnp.asarray(key.shape[-2]))
            self.sow(QK, "head_dim", jnp.asarray(query.shape[-1]))
        dropping = bool(self.ctx.attention_dropout_rate and train)
        plain_step = (not dropping and append is not None and mask is cursor and S == 1
                      and bias is None and not sowing and not self.projected_sinks)
        assert not (plain_step and prologues), "a cached step's heads are rotated as its cache keeps them"
        if plain_step:
            at = jnp.asarray(positions).reshape(B, S)[:, 0]
            reads = jnp.maximum(at + 1, 1).astype(jnp.int32)
            step = functools.partial(self._plain_step, append, query, key, value, at, reads, sinks=sinks,
                                     gate=gate)
            if starts is not None and (self.ctx.sliding_window is None
                                       or self.ctx.sliding_window >= key.shape[-3]):
                def step_route(given):
                    paged = self._paged_route(append.store, query[:, 0], given is not None, sinks)
                    if paged is not None and append.store.paged_of(paged) is not None:
                        return paged, None
                    return paged, dispatched_route(
                        query, key, value, **self._decode_call(reads, given, sinks))

                started, unstarted = step_route(starts), step_route(None)
                if tuple(None if r is None else r.kernel for r in started) == tuple(
                        None if r is None else r.kernel for r in unstarted):
                    attention = step(self, starts, route=started)
                else:
                    attention = nn.cond(jnp.any(starts > 0),
                                        lambda module: step(module, starts, route=started),
                                        lambda module: step(module, None, route=unstarted), self)
            else:
                attention = step(self, starts)
            return attention
        extra = ({"dropout_rate": self.ctx.attention_dropout_rate, "dropout_rng": self.make_rng("dropout"),
                  "deterministic": False} if dropping else
                 {"implementation": implementation, "max_segments": max_segments})
        return scaled_dot_product_attention(
            query, key, value, dtype=self.ctx.dtype, precision=self.ctx.precision,
            force_fp32_for_softmax=self.ctx.force_fp32_for_softmax, wide_logits=self.ctx.wide_logits,
            causal=causal, sliding_window=window, mask=mask, bias=bias, sinks=sinks,
            softcap=self.ctx.attn_logit_softcap, segment_ids=documents, block_groups=blocks,
            image_groups=images, key_valid=valid, key_runs=runs, places=held, query_slots=query_slots,
            query_prologue=query_prologue, key_prologue=key_prologue, output_hook=output_hook,
            context_named=True, **extra)

    def _decode_step(self, store: KVStore, query_step: jax.Array,
                     dense_kv: tuple[jax.Array, jax.Array] | Callable[[], tuple[jax.Array, jax.Array]],
                     paged_reads: jax.Array, dense_reads: jax.Array, starts, sinks,
                     route: tuple[Route | None, Route | None] | None = None, gate=None, at=None
                     ) -> jax.Array:
        """Run one decode step through a paged kernel when available, else gathered `_decode_attention`,
        its output gated by `gate` where given: the gathered call's template takes it (`output_hook`), the
        paged kernel's output after it. Given `at` `[rows, S, K]`, a row's S queries each read slots of their
        own (`KVStore.decode`'s), `dense_kv` their copy."""
        if route is not None:
            paged = route[0]
        elif sinks is not None and sinks.ndim == 3:
            # A query's own sinks, which no paged kernel takes.
            paged = None
        else:
            paged = self._paged_route(store, query_step, starts is not None, sinks, at)
        kernel = None if paged is None else store.paged_of(generation.published(paged))
        if kernel is not None:
            out = store.decode(query_step, paged_reads, kernel, self.ctx.attn_logit_softcap, starts,
                               sinks, at)[:, None]
            out = out if gate is None else gated(out, gate, self.ctx.output_gate_activation)
            return checkpoint_name(out, Residual.CONTEXT)
        key, value = dense_kv() if callable(dense_kv) else dense_kv
        return self._decode_attention(query_step[:, None], key, value, dense_reads, starts, sinks,
                                      route=None if route is None else route[1], gate=gate)

    @staticmethod
    def _plain_step(append, query, key, value, positions, reads, module, starts, *, sinks, gate=None,
                    route: tuple[Route | None, Route | None] | None = None):
        return module._decode_step(append.store, query[:, 0], (key, value),
                                   held_reads(module.get_variable("cache", CURSOR), positions),
                                   reads, starts, sinks, route=route, gate=gate)

    def _mixed_attended(self, query, key, value, positions, metadata: AttentionMetadata, *, x,
                        rotary_positions, key_input=None, kv_store: dict | None = None):
        """Write mixed serving tokens into the cache, then decode active rows and prefill prompt pieces (a
        QSA layer's each over the keys it keeps, `_mixed_kept`)."""
        carried = self._unhonoured(metadata, "mixed")
        if carried:
            raise ValueError(f"{self.name}: a serving step's mixed call reads each row's cache as a decode "
                             f"step does, and takes no {', '.join(carried)}")
        admitted = metadata.admitted
        assert admitted is not None
        # A mixed call continues the rows its server opened, the cursor among them.
        index = self.variable("cache", CURSOR)
        store = KVStore.open(self, self._kv_spec(index.value.shape[0]))
        layout = AdmittedRows.of(admitted, index.value.shape[0], query.shape[1])
        rows = layout.rows
        live, prompt = layout.apart(positions)
        if admitted.tables is not None:
            # A paged row reads and writes through the pages its admission assigned.
            self.put_variable("cache", TABLE, layout.seated(cache_leaf(self, TABLE), admitted.tables))
        token_rows = layout.token_rows()
        # The call's tokens' groups of the fields the layer reads whole, kept beside their keys (`GROUPS`).
        groups = {name: jnp.asarray(getattr(metadata, name), jnp.int32) for name in self._group_fields()
                  if getattr(metadata, name) is not None}

        def flat(x: jax.Array) -> jax.Array:
            """A token's each of `x` `[groups, T, ...]`, in the order of `token_rows`."""
            return x.reshape(-1, *x.shape[2:])

        store.write_tokens(flat(key), flat(value), token_rows, flat(positions),
                           {name: flat(held) for name, held in groups.items()})
        kept(index, mixed_counts(index.value, admitted, positions), CURSOR)
        # A cache keeping its keys rotated (an int8 one's) is read by queries in the same rotation.
        rotation = self.ctx.kv_cache.key_rotation(self.ctx.head_dim)
        if rotation is not None:
            query = rotated(query, rotation)
        # A windowed layer's window where it narrows the cache.
        window = self.ctx.sliding_window
        window = None if window is None or window >= self.ctx.max_seq_len else window
        if self.qsa is not None:
            chosen = self._pass_kept(kv_store, lambda: self._mixed_kept(
                store, self._indexed_written(store, x, key_input, rotary_positions, flat(positions),
                                             token_rows), live, prompt, index.value, layout))
            if chosen is not None:
                return self._mixed_read(store, query, chosen, live, prompt, index.value, layout)
        queries, prompted = layout.apart(query)

        def continued(queries: jax.Array, slots: jax.Array, owners: GroupedRows | None) -> jax.Array:
            """`queries` at `slots` over the keys their rows `owners` (every row in order where None) hold, as
            the cache keeps them."""
            def owned(held: jax.Array) -> jax.Array:
                return held if owners is None else owners.of(held)

            keys, values = store.read(owners)
            count = keys.shape[1]
            return self._several_read(queries, keys, values, slots, window,
                                      filled_slots(owned(index.value), count),
                                      {name: owned(store.read_groups(name))[:, :count] for name in groups})

        if layout.fed == 1:
            # Under a window each row reads from its first key in it, a block read whole from its start.
            history = {name: store.read_groups(name)[:rows] for name in groups}
            starts = (None if window is None else
                      self._decode_masks(live, rows, store.keys_read, None, history)[1])
            decoded = self._decode_step(
                store, queries[:, 0], store.read, held_reads(index.value, live[:, 0]),
                jnp.maximum(live[:, 0] + 1, 1).astype(jnp.int32), starts, self.sinks)
        elif not groups and self._one_work_list(store, queries, self.sinks):
            decoded = self._spanned(store, queries, live, None, window, self.sinks)
        else:
            decoded = continued(queries, live, None)
        # A piece reading its groups whole sees its group's keys past its own slot (`visibility_mask`), which
        # the work list's spans, each its query's slot, do not state: its keys by the mask below.
        tiles = PieceTiles(layout, store.tile(prompted, self.ctx.attn_logit_softcap, self.sinks))
        tiled = jax.eval_shape(functools.partial(tiles.packed, fill=0), prompted)
        if not groups and self._one_work_list(store, tiled, self.sinks, groups=layout.groups):
            prefilled = self._spanned(store, tiles.packed(prompted, 0), tiles.packed(prompt, -1),
                                      tiles.readers, window, self.sinks)
            return layout.joined(decoded, tiles.joined(prefilled))
        # A piece over a quantized or rotated cache reads its keys as the cache keeps them, from its row,
        # as its own prefill reads them back (`KVStore.read`).
        if admitted.continuing or self.ctx.kv_cache.quantized is not None or rotation is not None:
            prefilled = continued(prompted, prompt, layout.owners)
        else:
            # A piece that starts its row reads only its own keys, in its own order.
            keys, values = (layout.apart(x)[1] for x in (key, value))
            real = prompt >= 0
            slots = jnp.where(real, jnp.arange(layout.width, dtype=jnp.int32), -1)
            own = {name: layout.apart(held)[1] for name, held in groups.items()}
            prefilled = self._several_read(prompted, keys, values, slots, window, real, own)
        return layout.joined(decoded, prefilled)

    def _several_read(self, queries, keys, values, slots, window: int | None, real,
                      groups: Mapping[str, jax.Array]) -> jax.Array:
        """A mixed call's `queries` `[B, Q, H, D]`, several a row, each at its slot `slots` `[B, Q]` over its
        row's `keys` and `values` up to it (`real` `[B, K]` the filled ones, `groups` the ids of the fields
        the layer reads whole); a negative slot is padding, whose output nothing reads."""
        attention = functools.partial(
            scaled_dot_product_attention, queries, keys, values, dtype=self.ctx.dtype,
            precision=self.ctx.precision, force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
            softcap=self.ctx.attn_logit_softcap, sinks=self.sinks)
        blocks, images = groups.get("block_groups"), groups.get("image_groups")
        if chosen_attention() == 'rime':
            # A negative query slot reads nothing, as in the work list. These are the rows' own
            # coordinates; _mixed_attended refuses an additional arbitrary mask before writing the cache.
            return attention(implementation='rime', causal=True, sliding_window=window, key_valid=real,
                             query_slots=slots, block_groups=blocks, image_groups=images)
        keep = visibility_mask(queries.shape[1], keys.shape[1], causal=True, sliding_window=window,
                               key_valid=real, query_slots=slots, block_groups=blocks, image_groups=images)
        # A padding query reads one key, so its (unused) output stays finite.
        keep = keep | ((slots < 0)[:, None, :, None] & (jnp.arange(keep.shape[-1]) == 0))
        return attention(implementation=self._mask_kernel(queries, keys, decode=True), mask=keep)

    def _indexed_written(self, store: KVStore, x, key_input, rotary_positions, positions, token_rows):
        """A QSA layer's mixed call's indexer queries `[groups, T, heads, width]`, turned by their places, its
        keys and places kept at each token's row `token_rows` and slot `positions`, `[groups * T]`
        (`_mixed_attended`)."""
        indexed, raw = self.indexer(x, key_input)
        cos, sin = self._rotary_angles(rotary_positions, indexed)
        rotary = jnp.asarray(rotary_positions, jnp.int32).reshape(-1, *jnp.shape(rotary_positions)[2:])
        axes = dict(store.slot_leaves)[INDEX_PLACES].shape
        placed = jnp.broadcast_to(rotary[..., None] if rotary.ndim == 1 and axes else rotary,
                                  (rotary.shape[0], *axes))
        store.put_entries(INDEX_KEYS, raw.reshape(-1, 1, *raw.shape[2:]), positions[:, None], token_rows)
        store.put_entries(INDEX_PLACES, placed[:, None], positions[:, None], token_rows)
        return rotate(indexed, cos, sin)

    def _mixed_kept(self, store: KVStore, indexed, live, prompt, held, layout: AdmittedRows
                    ) -> tuple[Kept, Kept] | None:
        """The keys a QSA layer's mixed serving step keeps where a query may discard a window
        (`_mixed_attended`'s, its keys and its indexer's written, `_indexed_written`), its rows' tokens at
        slots `live` `[rows, fed]` and its pieces' at `prompt` `[A, W]`, read by `_mixed_read`: the
        documents' first slots and the windows they close written (each decoding row's, each piece's row's);
        each decoding query's kept keys by their slots (`_kept`) while a row's queries keep fewer than its
        slots, and each piece's, or those of a row whose queries keep more, its queries' selections packed as
        bits (`piece_bits`: no `[pieces, width, capacity]` mask). None where no window is discarded: a query
        reads every key it sees, as any layer's does."""
        spec = self.qsa
        assert spec is not None
        if INDEX_WINDOWS not in dict(store.slot_leaves):
            return None
        # A padding piece's slots (-1) write nothing.
        capacity, owners = store.keys_read, layout.owners
        traced = self._norm_traced
        turn = self._window_turn(functools.partial(store.entries, INDEX_PLACES))
        owned = self._window_turn(lambda first: store.entries(INDEX_PLACES, first, owners))
        started = self._starts_written(store, live)
        self._windows_closed(store, live, started, turn)
        self._windows_closed(store, prompt, self._starts_written(store, prompt, owners), owned, owners)
        indexer, piece_indexer = layout.apart(indexed)

        def packed(indexer, places, turn, owners: GroupedRows | None) -> Kept:
            blocks, firsts = self._windows_read(store, turn, traced, owners)
            starts = self._starts_read(store, owners)
            filled = filled_slots(held if owners is None else owners.of(held), starts.shape[1])
            return Kept(runs=piece_bits(spec, indexer, blocks, firsts, places, starts, filled, self.indexer))

        alone = layout.fed == 1 or layout.fed * spec.kept_keys <= capacity
        decoded = (self._kept(indexer, started, live, self._windows_read(store, turn, traced)) if alone
                   else packed(indexer, live, turn, None))
        return decoded, packed(piece_indexer, prompt, owned, owners)

    def _mixed_read(self, store: KVStore, query, chosen: tuple[Kept, Kept], live, prompt, held,
                    layout: AdmittedRows) -> jax.Array:
        """A QSA layer's mixed serving step over the keys it keeps (`_mixed_kept`): its decoding rows' and its
        pieces', each query's read alone where they lie or its row's through its selection's bits."""
        def read(query, kept: Kept, places, owners: GroupedRows | None) -> jax.Array:
            if kept.slots is not None:
                return self._kept_read(store, query, kept.slots, kept.counts, self.sinks)
            assert isinstance(kept.runs, KeyBits)
            keys, values = store.read(owners)
            real = filled_slots(held if owners is None else owners.of(held), keys.shape[1])
            return scaled_dot_product_attention(
                query, keys, values, dtype=self.ctx.dtype, precision=self.ctx.precision,
                force_fp32_for_softmax=self.ctx.force_fp32_for_softmax, softcap=self.ctx.attn_logit_softcap,
                sinks=self.sinks, causal=True, key_valid=real, query_slots=places,
                key_runs=kept.runs.over(keys.shape[1]))

        rows, prompted = layout.apart(query)
        return layout.joined(read(rows, chosen[0], live, None),
                             read(prompted, chosen[1], prompt, layout.owners))

    def _one_work_list(self, store: KVStore, query, sinks, *, groups: int | None = None,
                       band_width: int | None = None) -> bool:
        """Whether `query` can run as one work list via `store.attend_rows` from the `sinks` it launches with
        (a head's, or each query's own by their shape; None without any), its rows by `groups` where they are
        a mixed call's pieces (`PieceTiles`), a relative bias scoring its logits over `band_width` columns."""
        if not store.attends_rows(query, self.ctx.attn_logit_softcap, sinks, groups=groups,
                                  band_width=band_width):
            return False
        keys = jax.ShapeDtypeStruct((1, self.ctx.max_seq_len, self.ctx.num_kv_heads, self.ctx.head_dim),
                                    query.dtype)
        # The work list's launches its store plans (`attends_rows`): the case asks whether its attention is
        # Rime's.
        case = attention_case(query, keys, dtype=self.ctx.dtype, precision=self.ctx.precision,
                              force_fp32_for_softmax=self.ctx.force_fp32_for_softmax,
                              softcap=self.ctx.attn_logit_softcap, sinks=sinks, named=chosen_attention(),
                              planned=False)
        return case.quantized is None and select(ATTENTION, case).kernel == 'rime'

    def _spanned(self, store: KVStore, query, slots: jax.Array, sources: GroupedRows | None,
                 window: int | None, sinks: jax.Array | None, bias=None) -> jax.Array:
        """Read each query's row up to its slot, optionally with a window, sinks and logit bias.
        Negative slots are padding and have no keys.
        """
        from dew.nn.attention_masks import KeySpans

        ends = jnp.maximum(slots + 1, 0)
        firsts = jnp.zeros_like(ends) if window is None else jnp.maximum(ends - window, 0)
        spans = KeySpans(firsts, ends, None, None, keys=store.keys_read)
        return store.attend_rows(query, spans, sources, self.ctx.attn_logit_softcap, sinks, bias=bias)

    def _decode_call(self, reads, starts, sinks) -> dict:
        """A decode call's arguments, its planned route's and its launch's alike: the attention its caller
        names among them (`chosen_attention`, 'auto' the decode route's)."""
        return {"implementation": chosen_attention(), "dtype": self.ctx.dtype,
                "precision": self.ctx.precision,
                "force_fp32_for_softmax": self.ctx.force_fp32_for_softmax, "causal": False,
                "softcap": self.ctx.attn_logit_softcap, "sinks": sinks,
                "key_value_seq_lengths": reads, "key_value_seq_starts": starts}

    def _decode_attention(self, query, key, value, reads, starts=None, sinks=None, route=None, gate=None):
        """One query per row over compact cache slots `[0..reads)` from optional `starts`, gated by `gate`
        (`_gated_hook`) where given, by the attention its caller names (`_decode_call`): no mask's route,
        which a compact read has none of."""
        attention = scaled_dot_product_attention(query, key, value, route=route,
                                                 output_hook=self._gated_hook(gate),
                                                 **self._decode_call(reads, starts, sinks))
        return checkpoint_name(attention, Residual.CONTEXT)

    def _gated_hook(self, gate) -> Hook | None:
        """The output hook gating an attention call by `gate` (`gated`), None without one."""
        if gate is None:
            return None
        from dew.nn.kernels.hooks import Kind

        return Hook(_gate_of(self.ctx.output_gate_activation), (Side(gate, Kind.OUTPUT),))

    def _paged_route(self, store, query, windowed: bool, sinks, at=None) -> Route | None:
        """Select the paged/quantized cache decode route without publishing it, or None if dense, or if each
        query reads its own slots `at` of a cache of no pages."""
        if store.layout.page_size is None and (store.layout.quantized is None or at is not None):
            return None
        return store.paged_route(query, softcap=self.ctx.attn_logit_softcap,
                                 arithmetic=reference_only(query, self.ctx.dtype, self.ctx.precision,
                                                           self.ctx.force_fp32_for_softmax),
                                 named=chosen_attention(), windowed=windowed, sinks=sinks,
                                 kept=None if at is None else at.shape[-1])

    def _decode_masks(self, positions, rows: int, key_length: int, valid, history: dict[str, jax.Array]
                      ) -> tuple[jax.Array, jax.Array | None]:
        """Build single-step decode mask and per-row window/document start slot `[rows]` (or None)."""
        from dew.nn.attention_masks import dense

        own_start = None
        if DOCUMENTS in history and self.ctx.kv_cache.documents:
            held = history[DOCUMENTS]
            slot = jnp.maximum(jnp.asarray(positions, jnp.int32).reshape(rows, -1)[:, :1], 0)
            same = held == gather_positions(held, slot, like=slot)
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
        seen = dense(spans)[:, None]
        if valid is not None:
            seen = seen & jnp.asarray(valid, bool)[:, None, None, :]
        first = spans.start[:, 0]
        return seen, first if own_start is None else jnp.maximum(first, own_start)

    def _cached_call(self, positions, history: dict[str, jax.Array], held
                     ) -> tuple[CrossDocuments, bool, int | None]:
        """Resolve `(CrossDocuments, causal=True, window)` for a multi-token cached call
        (`cached_documents`)."""
        window = self.ctx.sliding_window
        documents = cached_documents(positions, history[DOCUMENTS], held)
        return documents, True, None if window is None or window >= documents.key.shape[-1] else window

    def _runs_local(self, metadata: AttentionMetadata | None, decode: bool) -> bool:
        """Whether this causal local/chunked call runs `local_attention` without materializing `[S, S]`."""
        if (self.ctx.sliding_window is None and self.ctx.attention_chunk is None) or not self.ctx.causal:
            return False
        if self.alibi or self.relative_bias is not None or self.projected_sinks or decode or self._sows:
            return False
        return metadata is None or (not self._unhonoured(metadata, "local") and all(
            getattr(metadata, name) is None for name in self._group_fields()))

    def _unhonoured(self, metadata: AttentionMetadata | None, route: str) -> tuple[str, ...]:
        if metadata is None:
            return ()
        return tuple(name for name in sorted(self.reads - self.honours[route])
                     if getattr(metadata, name) is not None)

    def _output(self, attention, gate, batch: int, length: int, own_value, progress, squares=None):
        """Apply optional DEX, XSA, output gating, nGPT norm, and output projection."""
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
        if squares and (out := squared_dense(self.o_proj, joined, Residual.O_PROJ, squares)) is not None:
            return out
        return checkpoint_name(self.o_proj(joined), Residual.O_PROJ)


@dataclasses.dataclass(frozen=True)
class AttentionMixer(MixerBase):
    """Grouped-query attention mixer config; fields map directly onto `CausalSelfAttention`."""

    residuals = (*QKV_RESIDUALS, Residual.OUTPUT_GATE, Residual.O_PROJ, Residual.CONTEXT,
                 Residual.ATTENTION_KEPT)
    reads_forks = True
    draws_init_std = True
    drops_attention = True

    bidirectional_images: bool = False
    bidirectional_blocks: bool = False
    mrope_section: tuple[int, int, int] | None = None
    nope: bool = False
    alibi: bool = False
    exclusive_self_attention: bool = False
    gate_projection: Literal['query', 'own', 'head'] = 'query'
    qk_norm_weight: bool = True
    rotary_pairs: Literal['half', 'adjacent'] = 'half'
    qk_norm_after_rotary: bool = False
    temperature_tuning: tuple[float, float] | None = None
    temperature_form: Literal['floored', 'log_ratio'] = 'floored'
    qk_clip: QKClip | None = None
    relative_bias: RelativeBias | None = None
    projected_sinks: bool = False
    short_convs: ShortConvs | None = None

    mixed_step = True
    packed_cache = True

    def lane_states(self, ctx: MixerContext, dtype: jnp.dtype) -> frozenset[str]:
        return frozenset()

    def fork_refusal(self) -> str | None:
        """Its short convolutions read each document's own inputs (`ShortConvSite`), where a fork's first
        tokens would read its parent's tail."""
        if self.short_convs is not None:
            return "its short convolutions read each document's own inputs, none of a fork's parent's"
        return super().fork_refusal()

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        return mixed_attention_refusal(
            ctx, alibi=self.alibi, relative_bias=self.relative_bias is not None,
            projected_sinks=self.projected_sinks, short_convs=self.short_convs is not None)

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



QSA_UNREAD = frozenset({"pairwise_mask", "key_runs"})
"""The call's fields a QSA layer reads not (`QSASelfAttention.reads`): either may hide a key from one query
that sees the keys after it from another, where every query that sees a key counts it at one rank."""


class QSASelfAttention(CausalSelfAttention):
    """`CausalSelfAttention` under QSA (`qsa`), which reads no pairwise mask or key runs: either may hide a
    key from one query that sees the keys after it from another, where every query that sees a key counts it
    at one rank (`qsa_selection`). Its keys' validity (`attention_key_valid`) hides a key from every query
    alike, which its windows pool past (`qsa_bits`; a cached call's `_seen`)."""

    reads: ClassVar[frozenset[str]] = CausalSelfAttention.reads - QSA_UNREAD


@dataclasses.dataclass(frozen=True)
class QSAAttentionMixer(AttentionMixer):
    """Qwen4-Exp's `qwen_sparse_attention` layer: the attention reading the keys its QSA indexer picks
    (`dew.nn.qsa`), the indexer's geometry by the release's config names."""

    works_by_slot = True

    indexer_n_heads: int = 4
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    shares_pass_selection = True

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        own = {field.name for field in dataclasses.fields(QSA)}
        kind = {field.name: getattr(self, field.name) for field in dataclasses.fields(self)
                if field.name not in own}
        qsa = QSA(**{name: getattr(self, name) for name in own})
        return functools.partial(QSASelfAttention, ctx=ctx, qsa=qsa, **kind)
