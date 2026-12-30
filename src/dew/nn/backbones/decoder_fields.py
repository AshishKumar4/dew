"""The decoder's fields: each read into the value the decoder holds as it is made (`settle_fields`),
and each field, or pair of fields, a `CausalTransformer` cannot build refused when it sets up, by
`refuse_unbuildable`, naming the field the caller set."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping
from typing import TYPE_CHECKING

import flax.core

from dew.registry import from_record, read_arguments

from ..activations import Situ
from ..dex import HeadOutputs
from ..mixers import AttentionMixer, MixerBase
from ..mixers.mlp import MLPMixer
from ..norms import NormSite
from ..pass_rules import residual_reads
from ..rope import rope_scaling_from_record
from .decoder_block import remat_policy

if TYPE_CHECKING:
    from ..cross_pass import CrossPass
    from .causal_transformer import CausalTransformer
    from .layer_plan import ResolvedKind


def _lm_engine(model: CausalTransformer, kinds: Mapping[str, ResolvedKind]):
    """Raise `ValueError` if lm-engine's multipliers or initialisation are set on a model that
    cannot apply them.

    `embedding_multiplier` and `logits_scaling` act at the root, on the embeddings before the
    first layer (`scaled_embeddings`) and on the final states, so any stack of blocks takes
    them; prediction depths and the DSpark drafter embed their own tokens unscaled and score
    their own states. `residual_multiplier` and `initializer_range` act inside lm-engine's
    dense and routed blocks."""
    root = model.embedding_multiplier != 1.0 or model.logits_scaling != 1.0
    block = model.residual_multiplier != 1.0 or model.initializer_range is not None
    if (root or block) and (model.num_nextn_predict_layers or model.drafts_blocks):
        raise ValueError(
            "embedding_multiplier, residual_multiplier, logits_scaling and initializer_range "
            "are lm-engine's; prediction depths and the block drafters do not carry them")
    if block and (model.hyper_connections is not None or model.laurel_rank is not None
                  or model.altup is not None or model.per_layer_input_dim):
        raise ValueError(
            "residual_multiplier and initializer_range are lm-engine's dense and routed "
            "blocks; hyper-connection streams, LAuReL, AltUp and per-layer inputs do not carry them")
    if model.initializer_range is not None and (
            (model.mixture is not None and model.mixture.parallel) or model.mlp == 'swigluoai'):
        raise ValueError("initializer_range draws lm-engine's dense and routed experts; Gemma 4's parallel "
                         "experts and gpt-oss experts draw their own")
    if model.logits_scaling <= 0 or (model.initializer_range is not None
                                    and model.initializer_range <= 0):
        raise ValueError("logits_scaling and initializer_range are positive")
    if model.initializer_range is not None:
        for layer_type, kind in sorted(kinds.items()):
            mixer = kind.mixer or model.mixer
            if mixer is not None and not mixer.draws_init_std:
                raise ValueError(
                    f"initializer_range draws the attention and mamba2 mixers' "
                    f"projections (`MixerBase.draws_init_std`); {layer_type!r} runs "
                    f"{type(mixer).__name__}, which keeps its own initializers")
    elif model.depth_scaled_init:
        raise ValueError("depth_scaled_init scales initializer_range's std; set it")

def _dropout(model: CausalTransformer, kinds: Mapping[str, ResolvedKind]) -> None:
    """Raise `ValueError` for a dropout rate outside [0, 1), or for attention dropout with a mixer that
    cannot drop probabilities."""
    for field in ("embedding_dropout_rate", "attention_dropout_rate"):
        rate = getattr(model, field)
        if not 0 <= rate < 1:
            raise ValueError(f"{field} must be within [0, 1), got {rate}")
    if model.attention_dropout_rate:
        for kind in kinds.values():
            if not (kind.mixer or model.mixer or AttentionMixer()).drops_attention:
                raise ValueError("attention_dropout_rate requires mixers that drop attention probabilities "
                                 "(`MixerBase.drops_attention`): ordinary attention, or layers of it")

def _classic(model: CausalTransformer):
    """Raise `ValueError` for norm, position and feed-forward combinations that no supported
    model uses."""
    if model.norm_type not in ('rms', 'layer'):
        raise ValueError(f'norm_type must be rms or layer, got {model.norm_type!r}')
    if model.norm_type == 'rms' and model.norm_bias:
        raise ValueError('norm_bias requires LayerNorm')
    if not model.first_attention_norm and not model.pre_norms:
        raise ValueError('first_attention_norm=False drops a pre-norm, so it requires pre_norms')
    if model.head_transform not in (None, 'gelu', 'gelu_exact'):
        raise ValueError("head_transform must be None, 'gelu' or 'gelu_exact'")
    if model.position_embedding not in ('rotary', 'learned', 'alibi'):
        raise ValueError('position_embedding must be rotary, learned or alibi')
    if model.position_embedding_size is not None and (
            model.position_embedding != 'learned' or model.position_embedding_size < model.max_seq_len):
        raise ValueError('position_embedding_size requires learned positions and covers max_seq_len')
    if model.position_embedding_offset < 0 or (model.position_embedding_offset and (
            model.position_embedding != 'learned' or model.position_embedding_size is None
            or model.position_embedding_size < model.max_seq_len + model.position_embedding_offset)):
        raise ValueError('position_embedding_offset requires learned table rows past max_seq_len')
    if model.position_embedding != "rotary" and (
        model.partial_rotary_factor is not None or model.rope_scaling is not None
    ):
        raise ValueError('rotary scaling requires rotary positions')
    if model.mixture is not None and (model.mlp_bias or model.mlp in ('gelu', 'gelu_exact', 'relu')):
        raise ValueError('the routed experts require a bias-free gated MLP')
    if model.num_nextn_predict_layers and (model.norm_type != 'rms' or model.position_embedding != 'rotary'):
        raise ValueError('prediction depths require RMSNorm and rotary positions')

def _kinds(model: CausalTransformer, kinds: Mapping[str, ResolvedKind]):
    """Raise `ValueError` for a kind with invalid rotary, local-mask or grouped-head geometry."""
    for layer_type, kind in sorted(kinds.items()):
        if model.position_embedding == 'rotary' and kind.head_dim % 2:
            raise ValueError(
                "rotary positions rotate pairs, so the head dim of "
                f"{layer_type!r} must be even, got {kind.head_dim}")
        if kind.window is not None and kind.window < 1:
            raise ValueError(
                f"the window of {layer_type!r} must be positive, got {kind.window}")
        if kind.chunk is not None and kind.chunk < 1:
            raise ValueError(
                f"the chunk of {layer_type!r} must be positive, got {kind.chunk}")
        if kind.chunk is not None and kind.window is not None:
            raise ValueError(
                f"{layer_type!r} sets a window and a chunk; a local layer "
                f"reads one or the other")
        if kind.chunk is not None and not model.causal:
            raise ValueError(
                f"{layer_type!r} chunks a causal layer's keys, and this model "
                f"is not causal")
        if kind.bidirectional_window and (model.causal or kind.window is None):
            raise ValueError(
                f"{layer_type!r} keeps a window on both sides of a query, which "
                f"needs a window and a model that is not causal")
        if kind.num_heads < 1 or kind.num_kv_heads < 1 or kind.num_heads % kind.num_kv_heads:
            raise ValueError(
                f"the query heads of {layer_type!r} ({kind.num_heads}) must be a positive multiple of "
                f"its key/value heads ({kind.num_kv_heads})")

def _ngpt(model: CausalTransformer, kinds: Mapping[str, ResolvedKind]):
    """Raise `ValueError` for what nGPT's arithmetic does not reach: its gains and unit norms
    live in the attention and the dense gated feed-forward (an MLP mixer's too), so routed or
    parallel experts, another mixer, prediction depths and the DSpark drafter, which would
    compute without them, are refused."""
    if model.ngpt is None:
        return
    if model.mixture is not None or model.num_nextn_predict_layers or model.drafts_blocks:
        raise ValueError("nGPT unit-norms the attention and the dense gated feed-forward; routed or "
                         "parallel experts (mixture), prediction depths and the block drafters take "
                         "none of it")
    for layer_type, kind in sorted(kinds.items()):
        mixer = kind.mixer or model.mixer
        dense = isinstance(mixer, MLPMixer) and mixer.mixture is None
        if mixer is not None and not (isinstance(mixer, AttentionMixer) or dense):
            raise ValueError(f"nGPT's gains and unit norms are the attention's and the dense gated "
                             f"feed-forward's; {layer_type!r} runs {mixer!r}")

def early_exits_refused(model: CausalTransformer) -> str | None:
    """Why no pass of `model`'s loop before its last leaves a state its head reads (an exit, `Loop.exits`),
    None where each may: under attention residuals a loop passing messages carries the depth state, which
    only the last pass collapses through the output site. The one statement of it: the decoder refuses an
    exiting loop by it (`_messaged_blocks`)."""
    loop = model.loop
    if loop is None or loop.messages is None or model.attention_residuals is None:
        return None
    return ("under attention residuals a pass's state is the depth state, which only the last pass "
            "collapses through the output site: a loop passing messages over them exits at its last pass "
            "alone (no exit gate, exits or row stop)")


def _messaged_blocks(model: CausalTransformer, messages: CrossPass) -> None:
    """Refuse a loop passing messages (`Loop.messages`) where its blocks' summaries are not one stream's:
    AltUp carries several copies, which no merge reads one of (hyper-connections' streams summarize by
    their mean, `residual_summary`), a normed residual makes each sublayer's normed input the stream a merge
    would leave as it is, and under attention residuals a block's summary is the depth state's partial sum,
    whole only where the message blocks are the depth blocks. A
    provider's store carries across a pass's message blocks (`looping._passed`, row 12929). The one
    statement of these refusals (row 10858)."""
    residuals, loop = model.attention_residuals, model.loop
    assert loop is not None
    if model.altup is not None or model.normed_residual:
        raise ValueError("a loop passing messages summarizes each block by its residual and merges into a "
                         "sublayer's input, leaving the residual as it is: AltUp carries several copies, and "
                         "a normed residual makes the normed input the stream")
    if loop.exiting and (refused := early_exits_refused(model)) is not None:
        raise ValueError(refused)
    first, _ = loop.span(model.num_layers)
    if residuals is not None and (first % residuals.block_size
                                  or messages.block_size != residuals.block_size):
        raise ValueError(f"under attention residuals a message block's summary is its depth block's partial "
                         f"sum, so the message blocks are the depth blocks: block_size "
                         f"{residuals.block_size} from a layer they open, got block_size "
                         f"{messages.block_size} from layer {first}")


def _ranged_streams(model: CausalTransformer):
    """Streams over a range of layers (`HyperConnections.hc_layers`) lie inside the stack. V4's depths
    read the streams the trunk ends with (`streams_end_stack`), which a range ending before the trunk's
    last layer, or one a loop runs again, leaves plain: no streams for them to read."""
    hc = model.hyper_connections
    if hc is None or hc.hc_layers is None:
        return
    if hc.hc_layers[1] > model.num_layers:
        raise ValueError(f"the streams' layers {hc.hc_layers} end past layer {model.num_layers}")
    if model.mtp_hyper_connections is not None and not model.streams_end_stack:
        raise ValueError(f"V4's prediction depths read the streams the trunk ends with, and streams over "
                         f"layers {hc.hc_layers} of {model.num_layers}"
                         f"{' under a loop' if model.loop is not None else ''} leave it plain")


def _plain_between_passes(model: CausalTransformer, name: str) -> bool:
    """Whether what `name` carries beside the residual leaves it plain at the loop's ends: streams over a
    range of layers inside one of its phases, the layers before its block, the block or those after
    (SenseNova-Loop's `execution_plan`, which refuses a range across a phase boundary)."""
    hc = model.hyper_connections
    if name != "hyper_connections" or hc is None or hc.hc_layers is None or model.loop is None:
        return False
    schedule = model.loop.schedule(model.num_layers)
    bounds = (0, *(bound for block in schedule for bound in block), model.num_layers)
    start, stop = hc.hc_layers
    return any(left <= start and stop <= right for left, right in itertools.pairwise(bounds))


def _shared_passes(model: CausalTransformer, kinds: Mapping[str, ResolvedKind]) -> None:
    """Refuse a loop whose passes share what its block's first pass leaves over a block whose layers leave
    none of it: a selection (`Loop.share_selection`, `MixerBase.shares_pass_selection`) or the first pass's
    keys (`Loop.pass_kv_window`, `MixerBase.reads_pass_kv`)."""
    loop, types = model.loop, model.per_layer_types
    if loop is None:
        return
    block = [kinds[types[index]].mixer or model.layer_mixer for index in range(model.num_layers)
             if loop.repeats(index, model.num_layers)]
    if loop.share_selection and not any(mixer.shares_pass_selection for mixer in block):
        raise ValueError("a loop's passes share the selection of its block's sparse attention "
                         "(Loop.share_selection), and this block holds no layer that chooses its keys "
                         "(QSAAttentionMixer)")
    if loop.pass_kv_window is not None and not any(mixer.reads_pass_kv for mixer in block):
        raise ValueError("a loop's later passes read its first pass's keys beside their own "
                         "(Loop.pass_kv_window), and this block holds no attention layer that reads them")


def refuse_unbuildable(model: CausalTransformer, kinds: Mapping[str, ResolvedKind]):
    """Raise `ValueError` for a field, or a pair of fields, that this model cannot build.

    Each error names the field the caller set and what a model without it
    looks like, so whoever translated the config can see which entry to fix.
    """
    _lm_engine(model, kinds)
    _dropout(model, kinds)
    _classic(model)
    _ngpt(model, kinds)
    mtp_hc = model.mtp_hyper_connections
    if mtp_hc is not None:
        if model.num_nextn_predict_layers != 1:
            raise ValueError("mtp_hyper_connections requires a single prediction depth")
        if mtp_hc.head not in ('weighted', 'gated'):
            raise ValueError("mtp_hyper_connections requires a learned stream-collapse head, V4's weighted "
                             "or Qwen4-Exp's gated")
        if model.hyper_connections is None or mtp_hc.hc_mult != model.hyper_connections.hc_mult:
            raise ValueError("mtp_hyper_connections must match the trunk's residual stream count")
    _kinds(model, kinds)
    _ranged_streams(model)
    messages = None if model.loop is None else model.loop.messages
    # A residual-read loop, and one passing messages, norms nothing between its passes: each evaluation
    # starts from the block's input (and the offsets), hyper-connections' streams whole over the whole stack,
    # so every state of the block holds them (an array, not Single-Pass's carried collapse beside them); a
    # range of layers enters and leaves them at its ends, which `_plain_between_passes` admits within a phase.
    hc = model.hyper_connections
    reads = residual_reads(model.loop)
    looped = model.loop is not None and (reads is not None or messages is not None)
    streamed = looped and hc is not None and hc.hc_layers is None and not hc.single_pass
    carried = [name for name in ("altup", "hyper_connections", "attention_residuals", "dspark")
               if getattr(model, name) is not None and not _plain_between_passes(model, name)
               # A loop passing messages enters every pass at the block's input, so its passes refill the
               # depth state's slots alike (`_messaged_blocks`).
               and not (messages is not None and name == "attention_residuals")
               and not (streamed and name == "hyper_connections")]
    if model.loop is not None and carried:
        raise ValueError(f"a loop norms the one residual between its passes, and {carried} carry "
                         "others beside it; a model with them runs its stack once (loop=None)")
    if messages is not None:
        _messaged_blocks(model, messages)
    if reads is not None and model.loop is not None:
        # Its sub-blocks cut the block evenly (`ResidualReads.sub_blocks`, which refuses another cut).
        reads.sub_blocks(model.loop.span(model.num_layers))
    if model.loop is not None and model.loop.schedule(model.num_layers)[-1][1] > model.num_layers:
        raise ValueError(f"the loop's block {model.loop.schedule(model.num_layers)[-1]} ends past layer "
                         f"{model.num_layers}")
    _shared_passes(model, kinds)
    if model.partial_rotary_factor is not None and not 0 < model.partial_rotary_factor <= 1:
        raise ValueError(
            "partial_rotary_factor must be within (0, 1], "
            f"got {model.partial_rotary_factor}")
    if model.partial_rotary_type not in ('proportional', 'default'):
        raise ValueError(
            "partial_rotary_type names the convention of a partial rotary, "
            f"'proportional' or 'default', got {model.partial_rotary_type!r}")
    sparse = model.sparse_layers
    outside = sorted(index for index in sparse
                     if not 0 <= index < model.num_layers)
    if outside:
        raise ValueError(
            f"the mixture's layers {outside} are outside the "
            f"{model.num_layers} layers of this model")
    hashed = model.hash_layers
    if hashed - set(sparse):
        raise ValueError(
            f"the mixture's hash_layers {sorted(hashed - set(sparse))} are not "
            "among its sparse layers, which are the ones with experts to route")
    inputs = None if model.mixture is None else model.mixture.expert_inputs
    if isinstance(inputs, tuple) and len(inputs) != model.num_layers:
        raise ValueError(f"the mixture's expert_inputs name {len(inputs)} layers of this model's "
                         f"{model.num_layers}")
    sharing = model.kv_sharing
    if model.use_double_wide_mlp and not sharing:
        raise ValueError(
            "use_double_wide_mlp widens the MLP of the layers that share "
            "their keys and values, so it needs kv_shared_layers set")
    ple = model.per_layer_input_dim
    if ple is not None and ple < 1:
        raise ValueError(
            f"per_layer_input_dim is the width of a layer's own input, got "
            f"{ple}; None is a model without them")
    if model.num_nextn_predict_layers < 0:
        raise ValueError(
            f"num_nextn_predict_layers counts prediction depths, got "
            f"{model.num_nextn_predict_layers}; 0 is a model without them")
    widths = model.mlp_widths
    if len(widths) != model.num_layers or min(widths) < 0:
        raise ValueError(
            f"mlp_features names one width per layer of {model.num_layers}, "
            f"0 for a layer without a feed-forward, got {model.mlp_features}")
    sparsity = model.activation_sparsity_pattern
    if sparsity is not None and (len(sparsity) != model.num_layers
                                 or not all(0 <= fraction < 1 for fraction in sparsity)):
        raise ValueError(
            f"activation_sparsity_pattern names one fraction within [0, 1) per "
            f"layer of {model.num_layers}, got {sparsity}")
    if model.altup is not None and model.num_nextn_predict_layers:
        raise ValueError(
            "altup carries a stack of residual copies through the layers and "
            "the prediction depths read one, so a model has one or the other")
    if model.altup is not None and model.hyper_connections is not None:
        raise ValueError(
            "altup and hyper_connections each carry their own stack of residual "
            "copies through the layers, so a model has one or the other")
    _streams(model)
    _cross_attention(model)
    refuse_dex(model)
    _gate_and_values(model)
    if model.swiglu_limit is not None and model.swiglu_limit <= 0:
        raise ValueError(
            f"swiglu_limit caps the gate and up projections, so it is positive, "
            f"got {model.swiglu_limit}; None leaves them unclamped")
    mask = model.mask_token_id
    if mask is not None and (isinstance(mask, bool) or not isinstance(mask, int) or mask < 0):
        raise ValueError(
            f"mask_token_id names a vocabulary id, got {mask!r}; None is a "
            "model trained on plain next-token prediction")

def softmax_attention_layers(model: CausalTransformer) -> frozenset[int]:
    """`model`'s layers whose mixer's heads' outputs DEX extends (`dew.nn.dex.HeadOutputs`, softmax
    attention), by index: those it extends and its recipe trains the projections of."""
    return frozenset(index for index in range(model.num_layers)
                     if isinstance(model.mixer_of(index), HeadOutputs))


def refuse_dex(model: CausalTransformer):
    """Raise `ValueError` where DEX names a layer this model lacks, one whose mixer is no softmax
    attention, which takes no differential (`HeadOutputs`), or a head its layer lacks."""
    if model.dex is None:
        return
    named = {layer for layer, _ in model.dex.layers}
    outside = sorted(named - set(range(model.num_layers)))
    if outside:
        raise ValueError(f"DEX layers {outside} are outside the {model.num_layers} layers")
    for layer, heads in model.dex.layers:
        mixer = model.mixer_of(layer)
        if not isinstance(mixer, HeadOutputs):
            raise ValueError(f"DEX names layer {layer}, whose mixer is no softmax attention; it extends a "
                             "softmax attention layer's heads")
        count, _ = mixer.head_outputs()
        if heads[-1] >= count:
            raise ValueError(f"DEX names heads {heads} of layer {layer}, which has {count}")


def _gate_and_values(model: CausalTransformer):
    """Raise `ValueError` for an output gate activation the attention does not know, one set where no
    output gate is, and value experts (`dew.nn.value_experts`) without the mixture whose routed layers
    they sit on."""
    from dew.nn.activations import GATE_ACTIVATIONS

    if model.output_gate_activation not in GATE_ACTIVATIONS:
        raise ValueError(f"output_gate_activation is one of {sorted(GATE_ACTIVATIONS)}, got "
                         f"{model.output_gate_activation!r}")
    if model.output_gate_activation != 'sigmoid' and not model.output_gate:
        raise ValueError("output_gate_activation shapes the attention's output gate, which output_gate "
                         "turns on")
    if model.value_experts is not None and model.mixture is None:
        raise ValueError("value_experts give the routed layers' values, and a model without a mixture "
                         "routes none")


def _cross_attention(model: CausalTransformer):
    """Raise `ValueError` where `cross_attention` names a layer this model lacks, or one whose block
    it cannot build (`CrossBlocks.block`)."""
    cross = model.cross_attention
    if cross is None:
        return
    outside = sorted(set(cross.layer_ids) - set(range(model.num_layers)))
    if outside:
        raise ValueError(f"cross-attention layers {outside} are outside the {model.num_layers} layers")
    for index in cross.layer_ids:
        cross.block(model, index)

def _streams(model: CausalTransformer):
    """Raise `ValueError` for settings on mHC's residual streams that cannot be
    built: engram's layers, DSpark's stages and the Single-Pass schedule."""
    engram, hc = model.engram, model.hyper_connections
    if engram is not None:
        if hc is None:
            raise ValueError("engram gates its lookup into each of mHC's residual streams, "
                             "so it needs hyper_connections")
        outside = sorted(set(engram.layer_ids) - set(range(model.num_layers)))
        if outside:
            raise ValueError(f"engram layers {outside} are outside the {model.num_layers} layers")
    if model.dspark is not None:
        # The stages are the trunk's mHC blocks, V4.1's Single-Pass ones
        # (v41:1100-1156) or V4's with a learned head on the last stage
        # (V4-Flash-0731 model.py:818-874); a drafter for another trunk's
        # residual is not built here.
        if hc is None or not (hc.single_pass or hc.head == 'weighted') or model.mixture is None:
            raise ValueError("the DSpark drafter chains mHC blocks over routed experts and "
                             "collapses them by Single-Pass's carried pre (V4.1) or by a "
                             "learned head (V4), as the trunk it drafts for does")
        outside = sorted(set(model.dspark.target_layers) - set(range(model.num_layers)))
        if outside:
            raise ValueError(f"DSpark target layers {outside} are outside the {model.num_layers} layers")
        if model.num_nextn_predict_layers:
            raise ValueError("a model drafts with DSpark or with MTP depths, not both")
    if model.block_draft is not None:
        _check_block_draft(model)
    if not model.vocab_head:
        _check_headless(model)
    if hc is not None and hc.single_pass and model.mtp_hyper_connections:
        raise ValueError("Single-Pass mHC carries the next sublayer's collapse beside the "
                         "streams, which no stream prediction depth reads")


def settle_fields(model: CausalTransformer) -> None:
    """`model`'s fields as the decoder holds them, set as it is made (`CausalTransformer.__post_init__`):
    each sequence a tuple, each field a config states as a record read into its value, its norms' and
    kinds' tables frozen (a module's fields are static to jit, so hashable), and its remat a policy;
    a norm the decoder builds none of, a mixer that is no mixer value, and a continuum over nGPT are
    refused."""
    if model.layer_types is not None:
        object.__setattr__(model, "layer_types", tuple(model.layer_types))
    object.__setattr__(model, "embedding_zero_ids", tuple(model.embedding_zero_ids))
    if model.kv_shared_layers is not None:
        object.__setattr__(model, "kv_shared_layers",
                           tuple(int(index) for index in model.kv_shared_layers))
    if isinstance(model.mlp_features, (tuple, list)):
        object.__setattr__(model, "mlp_features", tuple(int(width) for width in model.mlp_features))
    if model.activation_sparsity_pattern is not None:
        object.__setattr__(model, "activation_sparsity_pattern",
                           tuple(float(fraction) for fraction in model.activation_sparsity_pattern))
    # A value arrives as a record from a config and as itself from code,
    # and `models.build` already reads one; reading every field that holds
    # a record here too, as its annotation declares (`read_arguments`),
    # means the plain constructor takes the same records, as a test or a
    # notebook writes them. A bare rotary record and SiTU's betas name no
    # class, so their own readers take them.
    records = {field.name: getattr(model, field.name) for field in dataclasses.fields(model)
               if field.name not in ("rope_scaling", "mlp")
               and isinstance(getattr(model, field.name), Mapping)}
    for name, value in read_arguments(type(model), records).items():
        object.__setattr__(model, name, value)
    if isinstance(model.rope_scaling, Mapping):
        object.__setattr__(model, 'rope_scaling', rope_scaling_from_record(model.rope_scaling))
    if isinstance(model.mlp, Mapping):
        # A config states SiTU's betas as a record in the activation's place.
        object.__setattr__(model, "mlp", from_record(Situ, model.mlp))
    if model.norms is not None:
        unknown = sorted(set(model.norms) - set(NormSite))
        if unknown:
            raise ValueError(f"norms names {unknown}, which are no norms the decoder builds; "
                             f"it builds {[site.value for site in NormSite]}")
        # Frozen, because a module's fields are static to jit and a plain
        # dict cannot be hashed.
        object.__setattr__(model, "norms", flax.core.freeze(dict(model.norms)))
    if model.kinds is not None:
        object.__setattr__(model, "kinds", flax.core.freeze(dict(model.kinds)))
    if model.mixer is not None and not isinstance(model.mixer, MixerBase):
        raise ValueError(
            f"mixer is a mixer value, its record, or None, not {model.mixer!r}")
    if model.continuum is not None and model.ngpt is not None:
        raise ValueError("a continuum level reads the final norm's states, which a normalized "
                         "transformer (ngpt) does not have")
    object.__setattr__(model, "remat", remat_policy(model.remat))


def _check_headless(model: CausalTransformer) -> None:
    """Raise `ValueError` for a decoder keeping no vocabulary head (`vocab_head`) that would read one: tied
    to its embeddings (its head is that table), or scoring the vocabulary past or beside its final states
    (prediction depths, a drafter, a head transform, continuum levels, a head bias or softcap)."""
    reading = {"tie_embeddings": model.tie_embeddings,
               "prediction depths": bool(model.num_nextn_predict_layers),
               "dspark": model.dspark is not None, "block_draft": model.block_draft is not None,
               "head_transform": model.head_transform is not None, "continuum": model.continuum is not None,
               "head_bias": model.head_bias, "final_logit_softcap": model.final_logit_softcap is not None}
    if any(reading.values()):
        raise ValueError(f"a decoder keeping no vocabulary head reads none: "
                         f"{sorted(name for name, held in reading.items() if held)}")


def _check_block_draft(model: CausalTransformer) -> None:
    """Raise `ValueError` for a Markov block drafter its trunk cannot feed: beside another drafter, over a
    loop whose passes exit (each exit's coda a visit of its own), through a head that is not linear in its
    states, or tapping visits past its forward's, the last tap standing for its final states
    (`MarkovBlockDraft.taps`)."""
    spec = model.block_draft
    assert spec is not None
    if model.dspark is not None or model.num_nextn_predict_layers:
        raise ValueError("a model drafts with one drafter: a Markov block drafter, DSpark or MTP depths")
    if model.loop is not None and model.loop.exiting:
        raise ValueError("a Markov block drafter reads its target's visits in a forward's order, which a "
                         "loop whose passes exit runs apart")
    if model.head_bias or model.head_transform is not None or model.continuum is not None:
        raise ValueError("a Markov block drafter scores a place's states and its correction apart with the "
                         "target's head and sums them, which a linear head alone sums as it scores their "
                         "sum: no head bias, head transform or continuum levels")
    depth = model.attention_residuals
    if depth is not None and depth.window is not None and (0 in spec.visits or model.loop is not None):
        # Over a stack visited once, each later visit is handed the entry the layer before appended, as a
        # state kept whole hands it; a loop's pass may enter at its block's saved input, its partial none.
        raise ValueError("a Markov block drafter reads the partial block each visit is handed, which a "
                         "windowed depth state's first visit does not hold (its input enters its first "
                         "slot), nor a looped pass entering at its block's input: its taps start past visit "
                         "0, over a stack its forward visits once")
    visits = len(model.visits())
    if spec.taps[-1] != visits:
        raise ValueError(f"a Markov block drafter's last tap is its target's {visits} visits, standing for "
                         f"its final states, got {spec.taps[-1]}")
