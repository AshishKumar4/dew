"""Token mixers: what a decoder layer mixes across the sequence, by kind.

A mixer is the module a `DecoderBlock` holds as `self_attn`, called `(x, call)
-> x` with one `dew.nn.inputs.MixerCall`, its tokens' places and documents the
call metadata's `Coordinates` (`dew.nn.inputs.coordinates_of`). It declares the
call's `MIXING` fields it reads (`reads`), and the block calls it with no other
one set. Grouped-query
causal attention is the `attention` kind; MLA, the gated delta rule and the
rest sit beside it as frozen dataclass values under the reference's
field names. A kind builds its `DecoderBlock` factory with `mixer.build(ctx)`
from a `MixerContext`, the layer geometry the backbone owns (heads, head
dims, the kind-resolved rotary base, the window, the KV-sharing slot) plus
the run's dtype and kernel choices, so a new kind needs no backbone branch.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.nn.dex import DexStart, LayerDex
from dew.nn.kv_cache import KVCache
from dew.nn.ngpt import NGPT
from dew.nn.rope import Scaling
from dew.nn.value_experts import ValueExperts

if TYPE_CHECKING:
    from dew.nn.backbones.decoder_block import Mixture
    from dew.nn.kernels.hooks import Hook
    from dew.nn.protocols import IndexedMixer

class PassKV(NamedTuple):
    """What a looped block's first pass publishes of an attention layer for its later passes to read
    (`MixerContext.pass_kv`: the Loop-Pass Transformer's shared causal keys, arXiv 2610.02383): the keys and
    values its kernel read, `[B, S, Hkv, D]` and `[B, S, Hkv, Dv]`, after its rotary, norms, value scale and
    `k_eq_v`, but for a norm and rotation the call leaves to its launch (`prologue`); each key's place
    `[B, S]`, what causality and a window count; and each key's document `[B, S]`, None where the call
    packs none. Arrays and a hook's static function alone, so a loop's scan carries it, a remat keeps it and
    a mesh splits it as it splits a call's keys."""

    keys: jax.Array
    values: jax.Array
    key_places: jax.Array
    documents: jax.Array | None
    prologue: Hook | None = None
    """The key prologue the launch applies to the keys (their norm and rotation at their own angles), where
    the call's route leaves it to the launch; None where they arrive as read."""
    valid: jax.Array | None = None
    """Each key's validity `[B, S]` as the first pass's call states it (its tokens' own, `real_tokens`, and
    the keys it hides, `AttentionMetadata.key_valid`): what a later pass reads of the first source beside its
    own call's restrictions; None where every key is valid."""


@dataclasses.dataclass(frozen=True)
class MixerContext:
    """Everything a kind needs from the model and the layer to build its mixer.

    The values are the layer's resolved geometry: `head_dim` and `rope_theta`
    already carry the layer kind's overrides, `partial_rotary_factor` is None
    on a windowed kind (partial rotary belongs to the full-sequence kinds),
    and `kv_shared` with `kv_store_key` mark a layer that reads another
    layer's keys and values. A kind's own record (LoRA ranks, head splits, a
    rope scaling) lives on the kind's value; this holds what the backbone
    configures. `CausalSelfAttention` holds it whole (`ctx`) and reads its
    geometry and policies off it.
    """

    emb_features: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    max_seq_len: int
    resident_seq_len: int | None = None
    """The capacity of the cache a narrower clone's cache merges into (a server's prompt prefilled at its
    width into its resident rows, `CausalTransformer.with_merged_capacity`), whose geometry
    a layer's leaves that depend on the capacity follow; None where `max_seq_len` is the cache's own."""
    value_head_dim: int | None = None
    """The value heads' width; None is `head_dim`. A narrower value is cached
    at its own width and widened only inside the kernel."""
    causal: bool = True
    rope_theta: float = 10000.0
    """The kind-resolved rotary base; a kind's rope scaling transforms it."""
    rope_scaling: Scaling | None = None
    """The kind-resolved rope scaling (Llama 3.1's, LongRoPE's or YaRN's), or None for plain rope."""
    qk_norm: bool = True
    qk_norm_scope: str = 'head'
    """Where the q/k RMSNorm applies: 'head' norms each head after the split
    (Qwen3, the Gemmas), 'projection' the whole projection before it (OLMo 3)."""
    v_norm: bool = False
    k_eq_v: bool = False
    """Gemma 4's attention_k_eq_v on this layer: no value projection, the
    values are the raw keys under the values norm."""
    norm_eps: float = 1e-5
    scale_offset: bool = False
    scale_after_cast: bool = False
    kv_shared: bool = False
    kv_store_key: str | None = None
    pass_selection: str | None = None
    """The name a looped layer's first pass publishes its sparse selection under and its later ones read it
    by (`Loop.share_selection`, `dew.nn.qsa.pass_selection`); None where every call chooses its own."""
    sliding_window: int | None = None
    bidirectional_window: bool = False
    """Whether a non-causal layer keeps `sliding_window` on both sides of a
    query (`LayerKind.bidirectional_window`); without it the window bounds
    only a cached prefix and the layer otherwise reads its whole row."""
    attention_chunk: int | None = None
    """The kind's chunk: a query reads only the keys whose position shares
    its `position // attention_chunk` (`LayerKind.chunk`)."""
    attention_bias: bool = False
    """The q/k/v biases, as config.attention_bias in HF."""
    o_proj_bias: bool | None = None
    """None follows attention_bias; Qwen2 biases q/k/v only (`output_bias`)."""
    attention_scale: float | None = None
    """None is the kernel's own 1/sqrt(head_dim)."""
    value_scale: float | None = None
    """Multiplies the values as projected, before the cache and the kernel
    read them (MiMo-V2-Flash's `attention_value_scale`)."""
    key_multiplier: float | None = None
    """Multiplies the keys as projected, before their norm, rotation and cache
    (Falcon-H1's `key_multiplier`), so a narrow key keeps the range its source's
    does through its rotation."""
    attention_dropout_rate: float = 0.0
    attention_sinks: bool = False
    attn_logit_softcap: float | None = None
    """Gemma 2's tanh on the logits (attn_logit_softcapping)."""
    partial_rotary_factor: float | None = None
    """The share of each head that rotates; None rotates all of it."""
    partial_rotary_type: str = 'proportional'
    """Which convention the partial rotary follows, 'proportional' (Gemma 4)
    or 'default' (Qwen3.5); `dew.nn.rope.rotary_freqs` cites both."""
    narrow_rotary_tables: bool = False
    """Whether the rotary's cos and sin round to the activations' dtype before the rotation, which
    stays fp32: vLLM's rotary casts its cos/sin cache to the query's dtype
    (rotary_embedding/base.py, `_match_cos_sin_cache_dtype`) and its kernel rotates in fp32
    (csrc/pos_encoding_kernels.cu, `apply_token_rotary_embedding`)."""
    dtype: Dtype | None = None
    precision: PrecisionLike = None
    force_fp32_for_softmax: bool = True
    wide_logits: bool = False
    """The logits from the query and keys widened to at least fp32 and scaled after the product, as
    `reference_attention`'s `wide_logits`: arithmetic only the reference attention performs
    (`dew.nn.attention.reference_only`), so a layer asking it trades every fused route for the
    reference's exactness ('auto' takes the reference; a fused kernel the layer names refuses it)."""
    kv_cache: KVCache = dataclasses.field(default_factory=KVCache)
    """The decode cache's storage layout (`dew.nn.kv_cache`)."""
    ngpt: NGPT | None = None
    """The normalized transformer's gains (`dew.nn.ngpt.NGPT`): the attention unit-norms each
    rotated query and key head, scales the query by its learned gain, scales the output gate's
    logits by theirs and unit-norms its gated output; None for none."""
    output_gate: bool = False
    """The attention's output gate (Qwen3.5's attn_output_gate), where the
    kind's projection doubles its query and a sigmoid of the second half
    gates the branch. The delta net's own gate activation is a field of its
    kind (qwen4_exp's output_gate_type), which is the only gate a reference
    varies."""
    output_gate_activation: str = 'sigmoid'
    """What the output gate passes its logits through: 'sigmoid' (Qwen3.5's), 'silu', 'softplus2',
    softplus at beta log 2, log2(1 + 2^x) (K2 Horizon's `attention_gate_func`), or 'softplus' in at
    least float32 (Laguna's)."""
    value_experts: ValueExperts | None = None
    """The layer's routed value experts in place of its value projection (`dew.nn.value_experts`, K2
    Horizon's MoVA), or None."""
    mixture: Mixture | None = None
    """The layer's routed MLP (`dew.nn.backbones.decoder_block.Mixture`), whose kernel, dispatch and
    capacity its routed value experts run under; None for a layer that routes none."""
    dex: LayerDex | None = None
    """The layer's differential extension on its chosen heads' outputs (`dew.nn.dex`), or None."""
    dex_start: DexStart | None = None
    """What the layer's extension holds from its start, its heads and `lambda_init`, which its
    variables keep (`dew.nn.dex.DEX_CONSTANTS`); None for a layer without one, or one built only to
    run variables that hold them."""
    init_std: float | None = None
    """The normal std the mixer's projections draw from; None keeps each
    module's own initializer (`CausalTransformer.initializer_range`)."""
    output_init_std: float | None = None
    """The std of the projection back to the residual stream, which a
    depth-scaled init shrinks; None follows `init_std`."""
    pass_kv: str | None = None
    """The name a looped block's first pass publishes its keys and values under (`PassKV`, in the call's
    `kv_store`) and its later passes read them by, a later pass's query attending one softmax over the first
    pass's keys of its causal prefix and its own pass's keys of its window (`pass_kv_window`):
    `Loop.pass_kv_window`, the Loop-Pass Transformer's; None where every pass attends its own keys alone."""
    pass_kv_window: int | None = None
    """How far back a later pass's query reads its own pass's keys beside the first pass's prefix: those at
    places `[i - pass_kv_window, i]`, its own among them at 0; None where `pass_kv` is."""

    # Appended after the fields a caller may give by position, which keep their places.
    position_embedding: Literal['rotary', 'learned', 'alibi'] = 'rotary'
    """How the model places its tokens (`CausalTransformer.position_embedding`): rotating each layer's
    queries and keys, a learned table added to its embeddings, or ALiBi's bias on each layer's logits. A
    kind follows it where it states no placement of its own (`AttentionMixer.positions`)."""
    num_layers: int | None = None
    """The layers of the model's stack (`CausalTransformer.num_layers`), which a kind whose arithmetic
    follows a layer's place in it reads as its extent (`LightningAttentionMixer.num_hidden_layers`); None
    outside a stack."""

    def policies(self) -> dict[str, bool]:
        """Whether this layer asks each of the attention policies that change
        what a mixer computes, beyond its geometry: a mixer implements each it
        is asked or refuses it by name (`refuse`), never computes without it."""
        return {
            "force_fp32_for_softmax": not self.force_fp32_for_softmax,
            "wide_logits": self.wide_logits,
            "attn_logit_softcap": self.attn_logit_softcap is not None,
            "attention_sinks": self.attention_sinks,
            "value_scale": self.value_scale is not None,
            "key_multiplier": self.key_multiplier is not None,
            "o_proj_bias": self.output_bias,
            "attention_dropout_rate": bool(self.attention_dropout_rate),
            "narrow_rotary_tables": self.narrow_rotary_tables,
            "ngpt": self.ngpt is not None,
            "output_gate_activation": self.output_gate_activation != 'sigmoid',
            "value_experts": self.value_experts is not None,
        }

    @property
    def output_bias(self) -> bool:
        """Whether the projection back to the residual stream adds a bias: `o_proj_bias` where it is
        stated, a `False` among them, else the q/k/v projections' (`attention_bias`)."""
        return self.attention_bias if self.o_proj_bias is None else self.o_proj_bias

    def refuse(self, kind: str, asked: Mapping[str, object], why: str) -> None:
        """Raise `MixerRefused` naming every entry of `asked` this layer sets (a
        truthy value: a flag on, a field given), none of which mixer `kind`
        implements: `why`."""
        names = sorted(name for name, value in asked.items() if value)
        if names:
            raise MixerRefused(kind, tuple(names), why)


class MixerRefused(ValueError):
    """A layer asking mixer `kind` for the context entries `names`, which it does not implement, and
    `why` (`MixerContext.refuse`)."""

    def __init__(self, kind: str, names: tuple[str, ...], why: str):
        super().__init__(f"the {kind} mixer has no {', '.join(names)}: {why}")
        self.kind, self.names, self.why = kind, names, why

    def __reduce__(self):
        # Rebuilt from its own fields, as a pickle or a process boundary carries it.
        return type(self), (self.kind, self.names, self.why)


class MixerBase:
    """One mixer kind's value: its fields, and how it builds its mixer.

    A `{"class": ..., "fields": ...}` record, by alias (`"mla"`) or import
    path, builds it through `mixers.from_record`, which refuses unknown kinds
    and fields. `build` returns the `DecoderBlock` factory called with
    `name='self_attn'`. The backbone types its field as this base, so a kind
    defined outside Dew is taken too; `mixers.union` is the union of the
    aliased kinds, for introspection and tyro.
    """

    keeps_triton_gemm = False
    """Whether a step with this mixer keeps XLA's Triton GEMM fusions where
    the GPU turns them off (`GpuTarget.triton_gemm_fusions`)."""

    works_by_slot = False
    """Whether its cached call's work runs over every slot of the cache it is handed: an indexer's score of
    each key, the expansion of each latent, a mask over them all. A dense cache's step at a shorter reach
    (`dew.nn.kv_cache.reaching`) then computes less; one whose kernels read each row to its count computes as
    much at any."""

    residuals: ClassVar[tuple[str, ...] | None] = None
    """The names (`dew.nn.residuals.RESIDUALS`) the mixer this kind
    builds marks for a remat policy to keep, or every name where None: a
    decoder skips a remat rung that keeps nothing more of its layers' names
    than the next (`CausalTransformer.recompute_more`). The class's default,
    which every reader takes through `marks`."""
    reads_depth = False
    """Whether the mixer computes by its layer's index in the stack (`MixerCall.depth`), which the
    model then hands every layer as data (`LayerInputs.depth`), so like layers still scan as one."""
    reads_phase = False
    """Whether the module this kind builds takes a prediction depth's phase (`prediction_phase`, 'extend'
    or 'draft', `DecoderBlock._mix`): a k-pool's index shared across a depth's iterations
    (`CausalTransformer.index_share_for_mtp_iteration`) or a latent attention's."""
    shares_prediction_index = False
    """Whether the kind shares its sparse selection across a prediction depth's iterations under that
    phase (`CausalTransformer.index_share_for_mtp_iteration`): the k-pool's, or a composed kind's through
    one of its own."""
    shares_pass_selection = False
    """Whether the mixer this kind builds reads its sparse selection from the loop's first pass where the
    context names it (`MixerContext.pass_selection`, `Loop.share_selection`): QSA's."""
    reads_pass_kv = False
    """Whether the mixer this kind builds publishes its keys on a loop's first pass and reads them on its
    later ones beside its own where the context names them (`MixerContext.pass_kv`, `PassKV`): attention's."""

    def pass_selection_names(self, name: str) -> tuple[str, ...]:
        """The names the mixer this kind builds publishes its first pass's selection under for its later
        passes, its layer's being `name` (`MixerContext.pass_selection`): that name where it shares it
        (`shares_pass_selection`), none else; a parallel layer's each branch's own (`ParallelMixer`)."""
        return (name,) if self.shares_pass_selection else ()

    def pass_kv_names(self, name: str) -> tuple[str, ...]:
        """The names the mixer this kind builds publishes its first pass's keys under for its later passes,
        its layer's being `name` (`MixerContext.pass_kv`): that name where it reads them (`reads_pass_kv`),
        none else; a parallel layer's each branch's own (`ParallelMixer`)."""
        return (name,) if self.reads_pass_kv else ()

    def placed(self, placement: str) -> MixerBase:
        """This kind stating the placement it computes under its decoder's `placement` (`MixerContext.
        position_embedding`), so two kinds that place their tokens alike compare alike however each states
        it (`dew.nn.mixers.attention.placed_fields`): itself where it places none of its own, an attention
        kind its resolved positions (`AttentionMixer.placed`), a parallel layer each branch's."""
        return self

    draws_init_std = False
    """Whether the mixer this kind builds draws its projections at the context's `init_std` and
    `output_init_std` (lm-engine's `initializer_range`), as attention, Mamba-2 and a dense feed-forward
    do; another keeps its own initializers, and a model setting the range refuses it (`decoder_fields`)."""
    drops_attention = False
    """Whether the mixer this kind builds drops its attention probabilities at the context's
    `attention_dropout_rate`, as attention does; a model setting the rate refuses another
    (`decoder_fields`)."""

    def publishes(self, kv_shared: bool) -> bool:
        """Whether a layer of this kind leaves in the run's store what later layers read: whether it surely
        writes a key (`publications`, DeepSeek V4's CSA2 layers), which the stack then threads to it."""
        return bool(self.publications(kv_shared)[1])

    def publications(self, kv_shared: bool) -> tuple[frozenset[str], frozenset[str]]:
        """The store's keys a layer of this kind reads and those it surely writes (`kv_store`, beside the
        keys and values a sharing layer reads, `CausalTransformer.kv_sharing`): a loop's coda reads its
        block's where a key's last writer before it lies in the block (`looping._coda_reads_block`). Every
        write a static field decides is declared, a block's hidden writer hiding its coda's read; none by
        default."""
        return frozenset(), frozenset()

    @property
    def indexed_mixers(self) -> tuple[IndexedMixer, ...]:
        """The kinds within this one that carry an indexer an objective trains (latent attention's,
        `MLAMixer.indexed`): none by default, this kind itself where it carries one, a composed kind's
        branches' own."""
        return ()

    keeps_cache = True
    """Whether the mixer this kind builds keeps a decode cache, which a loop's
    shared cache has every pass rewrite (`CausalTransformer.split_prefill_refusal`)."""

    mixed_step = False
    """Whether the mixer this kind builds runs a server's mixed call
    (`dew.nn.inputs.Admitted`) as the separate decode and prefill calls
    would, or keeps no cache for it to read: one that does not read the
    call's layout would take its one row of tokens as one sequence."""

    def marks(self) -> tuple[str, ...] | None:
        """The names this kind's mixer marks (`residuals`): its class's,
        unless its configuration chooses the path it runs."""
        return self.residuals

    packed_cache = False
    """Whether the mixer this kind builds reads a packed row's documents apart over its cache: its keys by
    the documents the cache keeps (`dew.nn.kv_cache.DOCUMENTS`), or its state reset at each document's start
    (`dew.layout.Coordinates.starts`), so a cached call of several documents a row reads each its own."""

    def packed_cache_refusal(self) -> str | None:
        """Why the mixer this kind builds would read a packed row's documents together over its cache, or
        None: unless it declares `packed_cache` or keeps no cache."""
        return (None if self.packed_cache or not self.keeps_cache
                else f"{type(self).__name__}'s cache, which reads a row's documents together")

    def mixed_refusal(self, ctx: MixerContext) -> str | None:
        """Why the mixer this kind builds over `ctx` would not run a server's
        mixed call as the separate calls would, or None: by default, unless
        it declares `mixed_step`."""
        return None if self.mixed_step else f"{type(self).__name__}'s cache, which a mixed step does not run"

    def lane_states(self, ctx: MixerContext, dtype: jnp.dtype) -> frozenset[str] | None:
        """The leaves of a row's own state, by name, that the mixer this kind builds over `ctx`, computing in
        `dtype`, hands from one lane of a prompt to the next where a mixed call lays its prompts in lanes
        (`dew.nn.lanes`), none where it reads earlier tokens from their keys alone; None where it takes each
        piece of a call as a row's own, or would on the kernels the run names."""
        return None

    def generation_refusal(self) -> str | None:
        """Why a generation loop cannot run the mixer this kind builds, or None
        (`dew.nn.protocols.Generating`): by default nothing refuses it."""
        return None

    reads_forks: ClassVar[bool] = False
    """Whether the mixer this kind builds reads a call's forks (`dew.layout.Forks`, the `forks` of its
    `MIXING` fields): each document over its ancestors' keys or the state they leave. A kind that reads
    no other token's input reads them by not reading other tokens at all (`TOKENWISE`)."""

    def fork_refusal(self) -> str | None:
        """Why the mixer this kind builds would not compute a document over its ancestors as its own row
        does, or None (`reads_forks`)."""
        return None if self.reads_forks else f"{type(self).__name__} reads no forks"

    def fork_sharing_refusal(self, linear: bool) -> str | None:
        """Why packing rows over their shared prefixes would cost the mixer this kind builds more than
        laying them whole, where it computes a call over forks (`fork_refusal` None), or None: `linear`,
        whether the model's wrappers keep its products linear in the call
        (`dew.registry.Wrapper.keeps_products_linear`). By default a mixer computes each document once."""
        return None

    @property
    def reads_blocks(self) -> bool:
        """Whether the mixer this kind builds reads each block of a call's `block_groups` whole
        (`dew.nn.protocols.BlockReading`): a prefix run's or a batch's blocks train only through such a
        layer. By default it reads none."""
        return False

    def build(self, ctx: MixerContext) -> Callable[..., nn.Module]:
        """The block's mixer factory for this value at this layer's geometry."""
        raise NotImplementedError(
            f"{type(self).__name__} names a mixer kind but builds no mixer")


def joined_lane_states(mixers: Iterable[tuple[MixerBase, MixerContext]], dtype: jnp.dtype
                       ) -> frozenset[str] | None:
    """The leaves of a row's own state that `mixers`, beside or after one another in a decoder computing in
    `dtype` and each with the context it is built over, hand from one lane of a prompt to the next between
    them (`MixerBase.lane_states`), those that keep no cache aside; None where some one hands none of its own
    on."""
    held: frozenset[str] = frozenset()
    asked: list[tuple[MixerBase, MixerContext]] = []
    for mixer, ctx in mixers:
        if not mixer.keeps_cache or (mixer, ctx) in asked:
            continue
        asked.append((mixer, ctx))
        states = mixer.lane_states(ctx, dtype)
        if states is None:
            return None
        held |= states
    return held
