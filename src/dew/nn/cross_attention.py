"""Gated cross-attention from a conditioning sequence into a decoder's layers.

Flamingo's block (Alayrac et al. 2022, section 2.2) runs before each decoder
layer it names. The layer's residual first reads the conditioning sequence
through attention, then runs a feed-forward, and each output joins the
residual through a tanh gate:

    x = x + tanh(alpha_cross_attn) * cross_attn(input_layernorm(x), context)
    x = x + tanh(alpha_dense) * mlp(post_attention_layernorm(x))

Both gates start at zero, so a pretrained decoder with the block attached
computes its own function until the gates train. The pretrained weights stay
frozen while the block trains (`dew.interop.Pretrained.with_cross_attention`).
The reference layer is IDEFICS's `IdeficsGatedCrossAttentionLayer`
(transformers' modeling_idefics.py), and its names are the names used here.
Its attention is the one every cross-attention runs, a diffusion block's and
Wan's alike (`dew.nn.attention_blocks.NormalAttention`), held in the block's own
scope, over the decoder's grouped key-value heads and keeping a cached call's
keys and values; the gates, the feed-forward and the residual join are the
block's.

A decoder call carries the sequence in its conditioning
(`dew.nn.inputs.CONTEXT`), with each row's count of real tokens
(`CONTEXT_LENGTHS`). A row with no tokens adds nothing through either
branch, so it computes the decoder's own function. IDEFICS still runs the
feed-forward for a token that attends to no image; here the block is absent
for such a row, as it is for a call with no context at all. A cached call
that carries the context keeps its keys and values in the cache, so later
decode steps attend over them without it.

That is one form of a decoder's cross-attention (`CrossBlocks`, which a decoder's
`with_cross_attention` takes): `CrossAttention` names it. `SharedCrossAttention`
is another, which adds no attention of its own: each named layer reads the
conditioning sequence through its own attention's projections and norms,
unrotated and uncausal, and joins the read through one tanh gate, zero at the
start, the only weight it adds:

    x = x + tanh(alpha_cross_attn) * self_attn.read(input_layernorm(x), context)

Any configuration that builds a conforming block per layer is a third.

A block reads and joins whatever residual its decoder carries: the plain
stream (AltUp's active copy among them), mHC's streams, whose mean it reads
and each of which its outputs join, Kimi K3's depth state, whose mixture it
reads and whose partial block its outputs join, and nGPT's unit stream,
which it reads unnormed and which each output joins as a step of its gate
along the sphere, as nGPT's own sublayers do.

A gate multiplies its branch as an outer product, so the gate's gradient,
the sum of the branch times its cotangent over every token, is a dot:
XLA:CPU reduces a broadcast's transpose four times further from float64
than torch's cascade sum over 640 terms, and its dot as close as torch's.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable, Mapping
from typing import TYPE_CHECKING, ClassVar, Literal, NamedTuple, Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from flax import linen as nn
from flax.typing import Dtype, PrecisionLike

from dew.layout import coordinates
from dew.nn.dropout import Dropout
from dew.nn.inspection import QK
from dew.nn.progress import END, Progress, progressed

from .activations import GatedActivation
from .attention_blocks import CROSS_KEY, CROSS_VALUE, NormalAttention, context_cache, kept_context
from .attention_masks import max_attention_logits, visibility_mask
from .documents import CrossDocuments, holds_keys
from .flops import counted_flops
from .inputs import CONTEXT, CONTEXT_LENGTHS, CONTEXT_SEGMENTS, CrossContext
from .kv_cache import Opened, cache_variables, compute_dtype, is_staged, kept
from .norms import NormSite
from .numerics import projection_role
from .precision import L2NORM_EPS, at_least_fp32, float32_dot_general, l2norm, sqrt_or_zero

if TYPE_CHECKING:
    from dew.nn.backbones.causal_transformer import CausalTransformer

NAME = "cross_attention"
"""The module name of a decoder layer's cross-attention block, in every collection."""

CROSS_LENGTHS = "cross_lengths"
"""The cache variable of each row's real context tokens, `[rows]`."""
CROSS_DOCUMENTS = "cross_documents"
"""The cache variable of each kept context token's document, `[rows, context_length]`, numbered on as the
row's documents continue (`_held`), 0 past its real tokens; 1 for every real token of a context that names
no documents, the whole row's."""
CROSS_LAST = "cross_last"
"""The cache variable of each row's last document, `[rows]`, which a later call's first document continues;
0 where the kept context names no documents, every token of the row reading all of it."""
CROSS_CACHE = frozenset({CROSS_KEY, CROSS_VALUE, CROSS_LENGTHS, CROSS_DOCUMENTS, CROSS_LAST})


def crossing(path) -> bool:
    """Whether a variables path runs through a cross-attention block: the filter that trains the
    blocks alone (`dew.batch.PathFilter`)."""
    return NAME in path


def crosses_alone(trained) -> bool:
    """Whether every leaf of `trained`, the trained part of a tree split from its frozen rest
    (`dew.batch.FROZEN`), is a cross-attention block's (`crossing`)."""
    return all(crossing(tuple(entry.key for entry in path))
               for path, _ in jax.tree_util.tree_leaves_with_path(trained))


type ContextEncoder = Literal["table", "backbone"]
"""How a context of token ids becomes the states a model's cross-attention reads (`encode_context`):
`table`, its tokens through the model's own token table, or `backbone`, the model's own final states
over it in a pass of its own."""


def encode_context(model: nn.Module, variables: Mapping, tokens: jax.Array, lengths: jax.Array, *,
                   encoder: ContextEncoder, train: bool = False,
                   rngs: dict[str, jax.Array] | None = None, segments: jax.Array | None = None,
                   max_segments: int = 1, progress: Progress = END,
                   loop_passes: jax.Array | None = None) -> dict[str, jax.Array]:
    """The conditioning a model's cross-attention layers read (`CrossAttending`) for contexts of
    token ids: `tokens` `[B, C]`, each row's first `lengths` real, as `encoder` says, and where a row
    packs the contexts of up to `max_segments` documents, each token's document, `segments` `[B, C]`
    (`CONTEXT_SEGMENTS`), which the backbone pass reads each of alone and the call's own tokens of each
    document read alone.

    `table` gives each token's row of the model's own table at its stream's width (`stream_embeddings`);
    `backbone` the
    model's final states over each context alone (its `hidden_states`, or a native module's own forward:
    `dew.nn.protocols.forward_method`), its real tokens one document, with
    the weights of the model's own pass, an adapter's included, at the run's `progress` where the model
    reads it (`dew.nn.progress`), its loop at `loop_passes` passes where given. Where the model trains
    nothing but its
    cross-attention blocks (`crosses_alone`), which a pass without a context runs none of, that pass
    trains nothing and its gradient is not taken. The states keep the dtype they are computed in, and
    the model casts them to its blocks' (`context_dtype`). `variables` are the model's own, whole or
    split from a frozen rest (`dew.objectives.base.FROZEN`). A model without cross-attention layers is
    refused (TypeError), as is a backbone pass over one without final states; another encoder is
    refused (ValueError)."""
    from dew.batch import thaw
    from dew.nn.protocols import CrossAttending, forward_method

    if not isinstance(model, CrossAttending) or model.cross_attention is None:
        raise TypeError(f"a context is read by cross-attention layers, which a {type(model).__name__} "
                        "does not have")
    whole = thaw(dict(variables))
    if encoder == "table":
        states = model.apply(whole, tokens, method="stream_embeddings")
    elif encoder == "backbone":
        method = forward_method(model, "hidden_states")
        if method is None:
            raise TypeError(f"a context's own pass reads final states, and a {type(model).__name__} "
                            "declares no hidden_states and no forward")
        real = jnp.arange(tokens.shape[1])[None, :] < lengths[:, None]
        documents = real.astype(jnp.int32) if segments is None else jnp.where(real, segments, 0)
        laid = coordinates(segments=documents, max_segments=max_segments if segments is not None else 1,
                           right_padded=True)
        read = functools.partial(model.apply, whole, tokens, train=train, coordinates=laid, method=method,
                                 rngs=rngs, **progressed(model, progress))
        states = read() if loop_passes is None else read(loop_passes=loop_passes)
        if crosses_alone(variables.get("params", {})):
            states = jax.lax.stop_gradient(states)
    else:
        raise ValueError(f"a context is encoded by the model's table or its own pass, not {encoder!r}")
    if not isinstance(states, jax.Array):
        raise TypeError(f"expected an array of context states, got {type(states).__name__}")
    return {CONTEXT: states, CONTEXT_LENGTHS: lengths,
            **({} if segments is None else {CONTEXT_SEGMENTS: segments})}


class CrossBlocks(Protocol):
    """A decoder's cross-attention, which `with_cross_attention` takes: the layers that read a
    conditioning sequence, the most tokens a row's context holds, which a decode cache keeps the keys
    and values of, the width of its tokens (None for the decoder's own), and each layer's block, built
    from the decoder. A block runs before its layer's own sublayers, reads the residual and the
    context and joins the residual (`GatedCrossAttention`'s call); one that reads through its layer's
    own attention says so (`reads_layer`) and is handed it (`LayerReads`). `CrossAttention` (IDEFICS's
    gated block) and `SharedCrossAttention` (each layer's own projections behind one gate) are two;
    any conforming configuration is a third."""

    @property
    def layer_ids(self) -> tuple[int, ...]: ...

    @property
    def context_length(self) -> int: ...

    @property
    def context_features(self) -> int | None: ...

    def block(self, decoder: CausalTransformer, index: int) -> Callable[..., nn.Module]:
        """Layer `index`'s block factory, which takes its module `name` (and flax's `parent`),
        refusing a layer the block cannot read the context at."""
        ...

    def layer_key(self, decoder: CausalTransformer, index: int) -> Hashable:
        """What layer `index`'s block depends on beside the decoder's fields and this configuration:
        layers of equal specs and equal keys build one block, which a scanned run of them runs for each
        (`dew.nn.backbones.layer_plan.LayerSpec.cross`)."""
        ...

    def flops(self, decoder: CausalTransformer, index: int, lengths, context_lengths) -> float:
        """Layer `index`'s block's forward work over rows of `lengths` tokens reading contexts of
        `context_lengths` tokens."""
        ...

    def held_flops(self, decoder: CausalTransformer, index: int, lengths, context_lengths) -> float:
        """The part of `flops` done by matrices the decoder holds, its layer's own, which train as its
        trunk does: a frozen trunk's take no weight gradient (`dew.nn.flops.frozen_training_flops`)."""
        ...


CONTEXT_LOGITS = "context_max_logits"
"""The `qk` collection's entry of each head's largest logit over a context a layer's own attention read
(`AttendsContext.attend_context`), which the layer's own maxima take in (`with_context_logits`)."""


def context_mask(query: jax.Array, key: jax.Array, lengths: jax.Array, queries: jax.Array | None = None,
                 segments: jax.Array | None = None) -> jax.Array:
    """The keys a read of a context sees (`AttendsContext.attend_context`): `query` `[B, S, H, D]` over a
    context's `key` `[B, C, ..., D]`, each row's first `lengths` keys real and, where given, each query
    its own document's keys alone (`queries` `[B, S]`, `segments` `[B, C]`), unmasked by causality."""
    documents = None if queries is None or segments is None else CrossDocuments(queries, segments)
    return visibility_mask(query.shape[1], key.shape[-3], causal=False, sliding_window=None,
                           segment_ids=documents, key_value_seq_lengths=lengths)


def sow_context_logits(module: nn.Module, query: jax.Array, key: jax.Array, lengths: jax.Array,
                       queries: jax.Array | None = None, segments: jax.Array | None = None) -> None:
    """A read of a context's per-head largest logit over the keys it sees (`context_mask`), sown in
    `module`'s `qk` collection (`CONTEXT_LOGITS`) where a caller opened it, so the layer's own call takes
    it in beside its own sequence's (`with_context_logits`) and the QK-Clip bounds both."""
    if not module.is_initializing() and module.is_mutable_collection(QK):
        seen = context_mask(query, key, lengths, queries, segments)
        module.sow(QK, CONTEXT_LOGITS, max_attention_logits(query, key, mask=seen))


def with_context_logits(module: nn.Module, found: jax.Array) -> jax.Array:
    """`found`, a layer's own call's per-head largest logits, beside those of a context the call read
    first through the same projections (`sow_context_logits`)."""
    if module.has_variable(QK, CONTEXT_LOGITS):
        return jnp.maximum(found, module.get_variable(QK, CONTEXT_LOGITS)[-1])
    return found


@runtime_checkable
class AttendsContext(Protocol):
    """A layer's own attention as a read of another sequence (`SharedCrossAttention`): whether it
    projects keys and values of its own to read one with, the key heads' count and the widths of a
    key and a value head, its query heads over the layer's input, its key and value heads over a
    context, its attention of the one over the other through its output projection, and that read's
    work: `dew.nn.mixers.attention.CausalSelfAttention`'s, `dew.nn.mla.MultiHeadLatentAttention`'s (and
    so k-pool's) and `dew.nn.deepseek_v4.DeepseekV4Attention`'s."""

    @property
    def reads_context(self) -> bool: ...

    def context_heads(self) -> tuple[int, int, int]: ...

    def context_flops(self, lengths, context_lengths) -> float: ...

    def context_projection_flops(self, lengths, context_lengths) -> float: ...

    def context_query(self, x: jax.Array) -> tuple[jax.Array, jax.Array | None]: ...

    def context_keys(self, context: jax.Array) -> tuple[jax.Array, jax.Array]: ...

    def attend_context(self, query: jax.Array, gate: jax.Array | None, key: jax.Array,
                       value: jax.Array, *, lengths: jax.Array, queries: jax.Array | None = None,
                       segments: jax.Array | None = None, max_segments: int | None = None,
                       progress: jax.Array | None = None) -> jax.Array: ...


class LayerReads(NamedTuple):
    """What a block that reads through its layer (`reads_layer`) is handed: the layer's attention
    input from the states a sublayer reads, normed as its attention reads it, its attention, and the
    call's progress (`AttentionMetadata.progress`), which that attention may read."""

    normed: Callable[[jax.Array], jax.Array]
    attention: AttendsContext
    progress: jax.Array | None = None


def crossed_flops(decoder: CausalTransformer, lengths, context_lengths, *, held: bool = False) -> float:
    """`decoder`'s cross-attention blocks' work over rows of `lengths` tokens reading contexts of
    `context_lengths` tokens (`CrossBlocks.flops`), or with `held` the part its own matrices do
    (`CrossBlocks.held_flops`), each block on every pass of its layer (`layer_passes`): none without
    cross-attention, and a call without a context runs none of it."""
    cross = decoder.cross_attention
    if cross is None:
        return 0.0
    counted = cross.held_flops if held else cross.flops
    return sum(decoder.layer_passes(index) * counted(decoder, index, lengths, context_lengths)
               for index in cross.layer_ids)


def depth_read_flops(decoder: CausalTransformer, index: int, lengths, *, held: bool = False) -> float:
    """One read of layer `index`'s depth state through its attention's site, as a cross-attention block before
    the layer reads the stream (`DecoderBlock._crossed`'s mixture): the site's score and its weighted sources
    (`DepthAttention.depth_flops`), or with `held` its score alone, the layer's own matrix
    (`depth_parameter_flops`). None without a depth state, or where the layer takes its partial as it is
    (`ResidualSite.reads_alone`)."""
    from dew.nn.attention_residuals import DepthAttention

    depth = decoder.attention_residuals
    if depth is None:
        return 0.0
    site = depth.site(index)
    if site.reads_alone():
        return 0.0
    read = DepthAttention(decoder.emb_features, rectified=site.rectified, parent=None)
    counted = read.depth_parameter_flops if held else read.depth_flops
    return counted(lengths, site.attention_sources)


def named_layers(layer_ids) -> tuple[int, ...]:
    """The layers a cross-attention names as ints, refused unless one or more, each once: every
    `CrossBlocks` configuration's."""
    named = tuple(int(layer) for layer in layer_ids)
    if not named or len(set(named)) != len(named):
        raise ValueError(f"cross-attention names one layer or more, each once, got {named}")
    return named


@dataclasses.dataclass(frozen=True)
class CrossAttention:
    """The decoder layers that read a conditioning sequence, and its geometry.

    Each layer in `layer_ids` runs the gated block before its own sublayers.
    `context_length` is the most tokens a row's context holds, which a decode
    cache keeps the keys and values of. `context_features` is the width of
    the context's tokens; None reads the decoder's own width. `intermediate_size`
    is the block's feed-forward width; None takes the width of the layer's own
    dense feed-forward. `activation` is the feed-forward's gated activation,
    IDEFICS's SiLU unless named, whatever the decoder's own feed-forward runs.
    The attention has the decoder's heads, key-value heads and head width, and
    reads the context without positions.
    """

    layer_ids: tuple[int, ...]
    context_length: int
    context_features: int | None = None
    intermediate_size: int | None = None
    activation: GatedActivation = "swiglu"

    def __post_init__(self):
        object.__setattr__(self, "layer_ids", named_layers(self.layer_ids))
        widths = {"context_length": self.context_length, "context_features": self.context_features,
                  "intermediate_size": self.intermediate_size}
        small = sorted(name for name, width in widths.items() if width is not None and width < 1)
        if small:
            raise ValueError(f"cross-attention's {', '.join(small)} must be positive, got {widths}")

    def block(self, decoder: CausalTransformer, index: int) -> Callable[..., GatedCrossAttention]:
        """Layer `index`'s gated block (`CrossBlocks.block`): the decoder's norms, none under nGPT, a
        gated MLP of the block's own activation at its width (the layer's own unless named), with nGPT's
        gains under nGPT, and the decoder's attention heads, kernel, initializers and dtypes. A layer
        with no feed-forward width to take needs `intermediate_size`."""
        from .backbones.decoder_block import decoder_norm
        from .mlp import GatedMLP

        width = self.intermediate_size or decoder.mlp_widths[index]
        if not width:
            raise ValueError(f"layer {index} has no feed-forward whose width the cross-attention block "
                             "takes; name its intermediate_size")
        init_std, output_init_std = decoder.init_stds
        return functools.partial(
            GatedCrossAttention,
            norm=None if decoder.ngpt is not None else decoder_norm(
                decoder.norm_type, epsilon=decoder.norm_eps, bias=decoder.norm_bias,
                scale_offset=decoder.scale_offset, scale_after_cast=decoder.scale_after_cast,
                dtype=decoder.dtype, precision=decoder.precision, specs=decoder.norms,
                routed=index in decoder.sparse_layers),
            ngpt=decoder.ngpt is not None,
            feedforward=functools.partial(
                GatedMLP, hidden_features=width, out_features=decoder.emb_features,
                activation=self.activation, ngpt=decoder.ngpt, init_std=init_std,
                output_init_std=output_init_std, dtype=decoder.dtype, precision=decoder.precision),
            emb_features=decoder.emb_features, context_features=decoder.context_width,
            context_length=self.context_length, heads=decoder.num_heads, kv_heads=decoder.kv_heads,
            head_dim=decoder.features_per_head, dropout_rate=decoder.dropout_rate,
            force_fp32_for_softmax=decoder.force_fp32_for_softmax,
            dtype=decoder.dtype, precision=decoder.precision)

    def layer_key(self, decoder: CausalTransformer, index: int) -> Hashable:
        """The width of layer `index`'s block's feed-forward, all its block takes of the layer."""
        return self.intermediate_size or decoder.mlp_widths[index]

    def flops(self, decoder: CausalTransformer, index: int, lengths, context_lengths) -> float:
        """Layer `index`'s block's work (`GatedCrossAttention.cross_flops`), its gated norms' maps
        included as the layer routes (`decoder_block.gate_flops`), as its norms are built (`block`), and
        its two reads of a depth state, its attention's input and its feed-forward's (`depth_read_flops`)."""
        from .backbones.decoder_block import gate_flops

        gates = 0.0 if decoder.ngpt is not None else gate_flops(
            decoder.norms, GatedCrossAttention.norms, decoder.emb_features, lengths,
            routed=index in decoder.sparse_layers)
        return (self.block(decoder, index)(parent=None).cross_flops(lengths, context_lengths) + gates
                + 2 * depth_read_flops(decoder, index, lengths))

    def held_flops(self, decoder: CausalTransformer, index: int, lengths, context_lengths) -> float:
        """Its two depth reads' scores (`depth_read_flops`), the layer's own matrix; the block's own
        matrices train with it."""
        return 2 * depth_read_flops(decoder, index, lengths, held=True)


@dataclasses.dataclass(frozen=True)
class SharedCrossAttention:
    """Cross-attention through each named layer's own attention: before its sublayers, the layer in
    `layer_ids` reads the conditioning sequence with its own query, key, value and output projections
    and norms, its logit scale, sinks and softcap, unrotated and uncausal
    (`AttendsContext`), and the read joins the residual through one tanh gate the layer adds, zero
    at the start, so the decoder computes its own function until the gates train. The only weights
    it adds are the gates; the context's tokens are the decoder's width, which the layer's key and
    value projections read. `context_length` is the most tokens a row's context holds, which a
    decode cache keeps the keys and values of. A layer of no attention, or a KV-sharing one, projects
    no keys of its own and is refused.

    Its only new weights are the gates, so what it reads is what the layer's own projections, trained
    for its own sequence, make of the context: over a frozen trunk it learns no read those projections
    do not already make, and a context the trunk must learn to read needs the trunk's adapters (LoRA)
    training beside it. A toy whose answer is the context's first token (row 2320) stays at the no-context
    loss under it whatever the rate, where IDEFICS's block (`CrossAttention`), fresh weights of its own,
    learns the read once they train at their own rate."""

    layer_ids: tuple[int, ...]
    context_length: int

    def __post_init__(self):
        object.__setattr__(self, "layer_ids", named_layers(self.layer_ids))
        if self.context_length < 1:
            raise ValueError(f"cross-attention's context_length must be positive, got {self.context_length}")

    @property
    def context_features(self) -> None:
        """None: the context is the decoder's width, as each layer's own projections read it."""
        return None

    def block(self, decoder: CausalTransformer, index: int) -> Callable[..., SharedGatedCrossAttention]:
        """Layer `index`'s gate over its own attention's read (`CrossBlocks.block`), refused where
        the layer's mixer reads no context (`AttendsContext`)."""
        mixer = self._attention(decoder, index)
        return functools.partial(SharedGatedCrossAttention, context_length=self.context_length,
                                 heads=mixer.context_heads(), ngpt=decoder.ngpt is not None,
                                 dropout_rate=decoder.dropout_rate, dtype=decoder.dtype,
                                 precision=decoder.precision)

    def layer_key(self, decoder: CausalTransformer, index: int) -> Hashable:
        """Nothing: a layer's block takes its geometry from the layer's own attention, which the layer's
        spec builds, and reads through the attention the layer hands it."""
        return ()

    def flops(self, decoder: CausalTransformer, index: int, lengths, context_lengths) -> float:
        """Layer `index`'s attention's read of the context (`AttendsContext.context_flops`), and its read
        of a depth state (`depth_read_flops`)."""
        return (self._attention(decoder, index).context_flops(lengths, context_lengths)
                + depth_read_flops(decoder, index, lengths))

    def held_flops(self, decoder: CausalTransformer, index: int, lengths, context_lengths) -> float:
        """Its read's projections, the layer's own matrices (`AttendsContext.context_projection_flops`):
        all of its work but the attention between them; and its depth read's score, the layer's own."""
        return (self._attention(decoder, index).context_projection_flops(lengths, context_lengths)
                + depth_read_flops(decoder, index, lengths, held=True))

    @staticmethod
    def _attention(decoder: CausalTransformer, index: int) -> AttendsContext:
        mixer = decoder.mixer_of(index)
        if not isinstance(mixer, AttendsContext):
            raise ValueError(f"layer {index}'s mixer ({type(mixer).__name__}) reads no context through its "
                             "own attention (AttendsContext, which standard, latent (MLA, k-pool) and "
                             "DeepSeek V4 attention implement); name layers of those, or read the context "
                             "with CrossAttention's block")
        if not mixer.reads_context:
            raise ValueError(f"layer {index}'s attention reads no context (its `reads_context`): it shares "
                             "its keys and values with an earlier layer, so it projects none of its own, or "
                             "each of its queries projects its own sinks, which a context's softmax takes "
                             "none of")
        return mixer


class GatedCrossAttention(nn.Module):
    """One layer's gated block: a residual with its gated attention over a
    `CrossContext` and its gated feed-forward joined in.

    `norm` and `feedforward` are the decoder's factories, which take a name;
    `ngpt` reads the stream unnormed and joins each output as nGPT's step
    (the module docstring), and `norm` is then None. The projections are
    stored flat, `[inputs, heads * head_dim]`, as the decoder's own attention
    stores them. `force_fp32_for_softmax` is the decoder's.
    """

    reads_layer: ClassVar[bool] = False
    """It reads the context with an attention of its own (`CrossBlocks`)."""
    norms: ClassVar[tuple[str, ...]] = (NormSite.INPUT, NormSite.POST_ATTENTION)
    """The norms the block builds by name (`norm`): before its attention, and before its feed-forward."""

    norm: Callable[..., nn.Module] | None
    feedforward: Callable[..., nn.Module]
    emb_features: int
    context_features: int
    context_length: int
    heads: int
    kv_heads: int
    head_dim: int
    ngpt: bool = False
    dropout_rate: float = 0.0
    force_fp32_for_softmax: bool = True
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def attention(self, **parent) -> NormalAttention:
        """The block's attention over its context: the attention every cross-attention runs
        (`NormalAttention`), its projections flat under the decoder's names, grouped over the
        decoder's key-value heads, keeping a cached call's keys and values. `parent` is flax's: None for
        the unbound description its maps and work are read from."""
        return NormalAttention(self.emb_features, self.heads, self.head_dim, dtype=self.dtype,
                               precision=self.precision, use_bias=False,
                               force_fp32_for_softmax=self.force_fp32_for_softmax,
                               flat=True,
                               names=("q_proj", "k_proj", "v_proj", "o_proj"), kv_heads=self.kv_heads,
                               cache_length=self.context_length, **parent)

    @nn.nowrap
    def projections(self) -> dict[str, tuple[int, int]]:
        """The attention's maps as `{name: (inputs, outputs)}`."""
        return self.attention(parent=None).projections(self.context_features)

    @nn.nowrap
    def cross_flops(self, lengths, context_lengths) -> float:
        """The block's work over rows of `lengths` tokens reading contexts of
        `context_lengths`: the attention's (`NormalAttention.cross_flops`) and
        the feed-forward's per token."""
        return (self.attention(parent=None).cross_flops(lengths, context_lengths, self.context_features)
                + counted_flops(self.feedforward(parent=None), lengths))

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """A cached call's leaves for `rows` rows: the context's bookkeeping (`documents_cache`) and its
        keys and values, which its attention keeps in the block's scope (`NormalAttention.context_spec`),
        in the block's compute dtype."""
        return {**documents_cache(rows, self.context_length),
                **self.attention(parent=None).context_spec(rows, compute_dtype(self, self.dtype))}

    @nn.compact
    def __call__(self, stream: jax.Array, context: CrossContext | None, *,
                 read: Callable[[jax.Array], jax.Array] | None = None, decode: bool = False,
                 train: bool = False, queries: jax.Array | None = None) -> jax.Array:
        """`stream` after the block. `stream` is the residual as the decoder
        carries it, its rows first, and `read` gives the `[B, S, emb_features]`
        states a sublayer reads from it; None reads the stream itself. `queries`
        are the call's tokens' documents (`CrossContext.queries_of`), by which a
        cached call without its context reads the kept one's (`_held`)."""
        read = read or (lambda held: held)
        x = read(stream)
        resolved = _context_state(
            self, x, context, self.context_features, decode=decode, queries=queries,
            error="this cross-attention reads {width}-wide context tokens, got {got}")
        if resolved is None:
            return stream
        context, lengths, documents = resolved
        attention = self.attention()
        nn.share_scope(self, attention)
        # A row without context reads its first slot, so its softmax stays finite: one over no keys
        # would be NaN, which the select below drops forward but not from the gradients.
        embeddings = None if context is None else context.embeddings
        # A context of several documents is read by each document's own tokens alone (`CrossContext`).
        seen = {} if documents is None else {"segment_ids": documents.query, "key_segment_ids": documents.key}
        output = attention(self._normed(self.norms[0], x), embeddings,
                           key_value_seq_lengths=jnp.maximum(lengths, 1), cached=decode,
                           cache_dtype=compute_dtype(self, self.dtype), **seen)
        present = _present(stream, documents, lengths)
        dropout = Dropout(rate=self.dropout_rate)

        def joined(stream: jax.Array, name: str, branch: jax.Array) -> jax.Array:
            return _joined(self, name, stream, dropout(branch, deterministic=not train), present,
                           ngpt=self.ngpt, precision=self.precision)

        stream = joined(stream, "alpha_cross_attn", output)
        with projection_role("mlp"):  # A feed-forward's projections, as a recipe takes them by role.
            hidden = self.feedforward(name="mlp")(self._normed(self.norms[1], read(stream)))
        return joined(stream, "alpha_dense", hidden)

    def _normed(self, name: str, x: jax.Array) -> jax.Array:
        return x if self.norm is None else self.norm(name=name)(x)


class SharedGatedCrossAttention(nn.Module):
    """One layer's read of a conditioning sequence through its own attention
    (`SharedCrossAttention`): the residual's states normed as the layer's attention reads them, its
    query heads over them and its key and value heads over the context (`AttendsContext`), attended
    and projected by the layer's own weights, the read joined through one tanh gate,
    `alpha_cross_attn`, zero at the start. `heads` is the layer's key heads' count and the widths of
    a key and a value head, which a decode cache keeps the context's keys and values at; a cached call
    keeps them and each row's count, so later steps read them without the context. `ngpt` joins the
    read as nGPT's step along the sphere (`gated_join`)."""

    reads_layer: ClassVar[bool] = True
    """It reads the context through its layer's own attention (`CrossBlocks`, `LayerReads`)."""

    context_length: int
    heads: tuple[int, int, int]
    ngpt: bool = False
    dropout_rate: float = 0.0
    dtype: Dtype | None = None
    precision: PrecisionLike = None

    @nn.nowrap
    def cache_spec(self, rows: int) -> dict[str, Opened]:
        """A cached call's leaves for `rows` rows: the context's bookkeeping (`documents_cache`) and its
        keys and values (`_context_spec`)."""
        return {**documents_cache(rows, self.context_length), **self._context_spec(rows)}

    @nn.nowrap
    def _context_spec(self, rows: int) -> dict[str, Opened]:
        """The context's keys and values a cached call keeps for `rows` rows, at the layer's key heads
        (`heads`), in the block's compute dtype (`context_cache`)."""
        key_heads, key_width, value_width = self.heads
        return context_cache(rows, self.context_length, ((key_heads, key_width), (key_heads, value_width)),
                             compute_dtype(self, self.dtype))

    @nn.compact
    def __call__(self, stream: jax.Array, context: CrossContext | None, *, layer: LayerReads,
                 read: Callable[[jax.Array], jax.Array] | None = None, decode: bool = False,
                 train: bool = False, queries: jax.Array | None = None) -> jax.Array:
        """`stream` after the block, as `GatedCrossAttention`'s call, its layer's attention input and
        attention handed it (`layer`)."""
        read = read or (lambda held: held)
        x = read(stream)
        resolved = _context_state(
            self, x, context, x.shape[-1], decode=decode, queries=queries,
            error="a layer's own projections read {width}-wide context tokens, the decoder's width, "
                  "got {got}")
        if resolved is None:
            return stream
        context, lengths, documents = resolved
        attention = layer.attention
        query, gate = attention.context_query(layer.normed(x))
        embeddings = None if context is None else context.embeddings
        if decode:
            key, value = kept_context(self, self._context_spec(x.shape[0]), embeddings,
                                      attention.context_keys)
        else:
            assert embeddings is not None
            key, value = attention.context_keys(embeddings)
        branch = attention.attend_context(query, gate, key, value, lengths=lengths, progress=layer.progress,
                                          queries=None if documents is None else documents.query,
                                          segments=None if documents is None else documents.key)
        branch = Dropout(rate=self.dropout_rate)(branch, deterministic=not train)
        return _joined(self, "alpha_cross_attn", stream, branch, _present(stream, documents, lengths),
                       ngpt=self.ngpt, precision=self.precision)


def _context_state(module: nn.Module, x: jax.Array, context: CrossContext | None, width: int, *,
                   decode: bool, queries: jax.Array | None, error: str
                   ) -> tuple[CrossContext | None, jax.Array, CrossDocuments | None] | None:
    """Prepare context (synthesizing a dummy context on `init`), validate width, and resolve
    `(lengths, documents)`; returns None for an uncached call with no context."""
    if context is None and module.is_initializing():
        context = CrossContext(jnp.zeros((x.shape[0], 1, width), x.dtype), jnp.ones(x.shape[:1], jnp.int32))
    if context is not None and context.embeddings.shape[-1] != width:
        raise ValueError(error.format(width=width, got=context.embeddings.shape[-1]))
    if decode:
        return context, *_held(module, x, context, queries)
    if context is None:
        return None
    return context, *_read(context)


def _read(context: CrossContext) -> tuple[jax.Array, CrossDocuments | None]:
    """Each row's real context tokens an uncached call of a block reads and, where its context names
    documents, each query's and each context token's (`CrossContext`)."""
    if context.segments is None or context.queries is None:
        return context.lengths, None
    return context.lengths, CrossDocuments(context.queries, context.segments)


def _held(module: nn.Module, x: jax.Array, context: CrossContext | None,
          queries: jax.Array | None) -> tuple[jax.Array, CrossDocuments | None]:
    """Each row's real context tokens a cached call of a block reads and each query's and each context
    token's document (`CrossDocuments`; None for a call that carries a context naming none). A call that
    carries a context reads it as an uncached one (`_read`) and keeps its
    count, each token's document (`CROSS_DOCUMENTS`) and the row's last document (`CROSS_LAST`) beside its
    keys and values (`kept_context`), numbered on from the row's as a decoder's cache numbers a call's
    documents (`Append.documents`): its first document continues the row's last. A call without one reads
    what the cache keeps, its tokens' documents `queries` (one document a row where None) numbered on the
    same way and the row's last moved on with them, so a document that continues the row's last reads its
    own context alone and a new one none, then and in every later call; under a kept context that names no
    documents every token of the row reads all of it, as it did. A call of one document a row (`queries`
    None) continues the row's last and writes none; one naming documents keeps the row's last after each
    token, which a staged call (a speculative block's verify) keeps a token at a time (`kv_cache.kept`)."""
    rows = x.shape[0]
    held = cache_variables(module, documents_cache(rows, module.context_length))
    lengths, documented, last = held[CROSS_LENGTHS], held[CROSS_DOCUMENTS], held[CROSS_LAST]
    first = jnp.maximum(last.value, 1)[:, None]
    if context is not None:
        read, documents = _read(context)
        tokens = jnp.arange(context.embeddings.shape[1])[None, :]
        named = (tokens < context.lengths[:, None]).astype(jnp.int32) if documents is None else jnp.where(
            documents.key > 0, first + documents.key - 1, 0)
        kept(lengths, read, CROSS_LENGTHS)
        kept(documented, jnp.pad(named, ((0, 0), (0, documented.value.shape[1] - named.shape[1]))),
             CROSS_DOCUMENTS)
        kept(last, jnp.zeros((rows,), jnp.int32) if documents is None
             else first[:, 0] + jnp.maximum(jnp.max(documents.query, axis=-1), 1) - 1, CROSS_LAST)
        return read, documents
    own = jnp.ones(x.shape[:2], jnp.int32) if queries is None else jnp.asarray(queries, jnp.int32)
    numbered = jnp.where(own > 0, first + own - 1, 0)
    whole = last.value == 0
    if queries is not None:
        # The row's last document moves on with the call's, as the decoder's cache numbers them, after each
        # token.
        moved = jnp.maximum(jax.lax.cummax(numbered, axis=1), last.value[:, None])
        after = jnp.where(whole[:, None], 0, moved)
        kept(last, jnp.moveaxis(after, 1, 0) if is_staged() else after[:, -1], CROSS_LAST)
    return lengths.value, CrossDocuments(jnp.where(whole[:, None], 1, numbered), documented.value)


def documents_cache(rows: int, length: int) -> dict[str, Opened]:
    """A cached call's bookkeeping of its context for `rows` rows of `length` tokens (`_held`): each row's
    count of context tokens, each token's document and the row's last document."""
    return {CROSS_LENGTHS: Opened((rows,), jnp.int32), CROSS_DOCUMENTS: Opened((rows, length), jnp.int32),
            CROSS_LAST: Opened((rows,), jnp.int32)}


def _present(stream: jax.Array, documents: CrossDocuments | None, lengths: jax.Array) -> jax.Array:
    """Where a block's read joins `stream`: each row with context tokens and, where the read names
    documents, each token whose document holds some, as its row alone would skip the block."""
    if documents is not None:
        held = holds_keys(documents)
        return held.reshape(held.shape[:2] + (1,) * (stream.ndim - 2))
    return (lengths > 0).reshape((-1,) + (1,) * (stream.ndim - 1))


def _joined(module: nn.Module, name: str, stream: jax.Array, branch: jax.Array, present: jax.Array, *,
            ngpt: bool, precision: PrecisionLike) -> jax.Array:
    """`stream` with `branch` joined through `module`'s tanh gate `name`, a parameter of one element,
    zero at the start, in at least float32 and in its own float64 where a run widens it, where
    `present` (`gated_join`)."""
    alpha = module.param(name, nn.initializers.zeros, (1,), jnp.float32)
    gate = jnp.tanh(alpha.astype(at_least_fp32(alpha.dtype)))
    return jnp.where(present, gated_join(stream, branch, gate, ngpt=ngpt, precision=precision), stream)


def gated_join(stream: jax.Array, branch: jax.Array, gate: jax.Array, *, ngpt: bool = False,
               precision: PrecisionLike = None) -> jax.Array:
    """`stream` with `branch` joined through `gate`, in at least float32 of the three and rounded once
    to the stream's dtype: added, broadcast over any axis the stream has beside the states', or with
    `ngpt` moved by the step of `gate` from the unit stream toward the unit branch, nGPT's step on the
    unit sphere, at the stream's own length (`_moved_on_the_sphere`). The stream is scaled by its
    largest element first, so no square of a finite stream overflows, and a zero gate leaves it bit for
    bit, whatever its length: before a first layer the input embeddings are not unit."""
    wide = stream.astype(at_least_fp32(jnp.result_type(stream, branch, gate)))
    if ngpt:
        # The move scales back by the length of the scaled stream, then by its largest element, so a
        # zero move adds zero.
        peak = jnp.max(jnp.abs(wide), axis=-1, keepdims=True)
        scaled = wide / jnp.where(peak > 0, peak, 1)
        length = sqrt_or_zero(jnp.sum(jnp.square(scaled), axis=-1, keepdims=True))
        start, end = l2norm(scaled), l2norm(branch).astype(wide.dtype)
        move = _moved_on_the_sphere(start, _gated(end - start, gate, precision))
        return (wide + peak * (length * move)).astype(stream.dtype)
    widened = branch.reshape(branch.shape[:2] + (1,) * (stream.ndim - branch.ndim) + branch.shape[2:])
    return (wide + _gated(widened, gate, precision)).astype(stream.dtype)


def _moved_on_the_sphere(start: jax.Array, step: jax.Array) -> jax.Array:
    """`l2norm(start + step) - l2norm(start)` along the last axis, written so a zero step moves by
    exactly zero: with N = |start|^2 + eps and M = N + 2<start, step> + |step|^2 the two points' squared
    lengths (`L2NORM_EPS`), the difference is step / sqrt(M) less start times (M - N) / (sqrt(M)
    sqrt(N) (sqrt(M) + sqrt(N))), and M - N is formed from the step alone."""
    inner = jnp.sum(start * step, axis=-1, keepdims=True)
    grown = 2 * inner + jnp.sum(jnp.square(step), axis=-1, keepdims=True)
    before = jnp.sum(jnp.square(start), axis=-1, keepdims=True) + L2NORM_EPS
    after = before + grown
    root_before, root_after = jnp.sqrt(before), jnp.sqrt(after)
    return step / root_after - start * grown / (root_after * root_before * (root_after + root_before))


def _gated(branch: jax.Array, gate: jax.Array, precision: PrecisionLike) -> jax.Array:
    """`branch` times the one-element `gate`, both in at least float32, as
    their outer product, whose transpose gives the gate a dot (the module
    docstring)."""
    wide = jnp.promote_types(at_least_fp32(branch.dtype), gate.dtype)
    product = float32_dot_general(branch.astype(wide), gate.astype(wide), (((), ()), ((), ())),
                                  precision=precision)
    return product[..., 0]


__all__ = ["CONTEXT_LOGITS", "CROSS_CACHE", "CROSS_LENGTHS", "NAME", "AttendsContext", "ContextEncoder",
           "CrossAttention", "CrossBlocks", "GatedCrossAttention", "LayerReads", "SharedCrossAttention",
           "SharedGatedCrossAttention", "context_mask", "crossed_flops", "crossing", "encode_context",
           "gated_join", "sow_context_logits", "with_context_logits"]
