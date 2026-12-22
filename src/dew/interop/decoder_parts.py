"""The parts a decoder family is built from, which imports no family.

The config's shared parts (`decoder_layout`, `translated`), the shared decoder's tensor
names both ways (`DECODER_ROUTES`, `spelled`, `prediction_routes`; a family's
own through `dew.interop.layouts`), tensors a checkpoint stores packed (`Packed`),
the shared export writer (`decoder_tensors`, `leaf_layouts`) and the entry type
(`DecoderFamily`). Each module in `dew.interop.families` builds its entries
from these, `decoder_families` orders the entries, and `hf_decoders` reads
and writes checkpoints through that table: each imports only what precedes it.
"""

import dataclasses
import itertools
import math
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, ClassVar, NamedTuple, NoReturn, NotRequired, Protocol, TypedDict

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict

from dew import _records
from dew._model_types import SANDWICH_NORMS
from dew.batch import unboxed
from dew.interop.codecs import CODEC_FIELDS
from dew.interop.config_records import HF_METADATA, NativeFields, native_fields
from dew.interop.layouts import (
    Condition,
    Config,
    ConfigLayout,
    Copy,
    Rebased,
    Renames,
    Route,
    Routes,
    Slot,
    Spelled,
    Table,
    after,
    nested,
    one_of,
)
from dew.interop.safetensors_io import LazyTensors, tensor_specs
from dew.interop.streaming import HostArray, WeightLayout
from dew.interop.unread import Stored, Unread, equal, valued
from dew.interop.weights import check_tree
from dew.nn.activations import GatedActivation, Situ
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.backbones.decoder_block import Mixture, layer_scalar_mode
from dew.nn.backbones.layer_plan import LayerKind
from dew.nn.hyper_connections import HyperConnections
from dew.nn.mixers import AttentionMixer, MixerBase
from dew.nn.rope import RopeScaling, YarnScaling
from dew.nn.sharding import boxed_axes, drawn_axes
from dew.registry import from_record, to_record

if TYPE_CHECKING:
    from dew.diffusion.discrete import Confident, Unmask

# The KV cache is allocated at the full decode length, so a 128k-context
# checkpoint would allocate one of those whether the caller asked or not.
DEFAULT_MAX_SEQ_LEN = 8192

# hidden_act / hidden_activation values, onto the GatedMLP activations. These
# are the three the covered families use; anything else raises a ValueError
# naming the value.
# 'gelu' is torch's erf gelu (ACT2FN['gelu']), which Gemma's released config
# names, and 'gelu_pytorch_tanh' the approximation the later Gemmas name.
ACTIVATIONS = {'silu': 'swiglu', 'gelu_pytorch_tanh': 'geglu', 'gelu': 'geglu_exact'}
_UNGATED: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ('gelu_exact', 'gelu', ()), ('gelu', 'gelu_new', ('gelu_fast', 'gelu_pytorch_tanh')),
    ('relu', 'relu', ()))
"""The ungated activations the classic families' configs name for an MLP or a head: Dew's name,
the spelling an export writes and the other spellings a config may use. transformers' erf GELU is
Dew's exact one, its tanh approximations Dew's 'gelu'."""
UNGATED_ACTIVATIONS = {spelling: ours for ours, written, others in _UNGATED
                       for spelling in (written, *others)}
"""The ungated activations by every spelling a classic family's config may use, as Dew's (`_UNGATED`)."""
# GPT OSS names its clamped experts 'silu' too; the family's own dial is
# the mlp value, so the export vocabulary maps it back to the reference's.
_HF_ACTIVATIONS = {**{ours: theirs for theirs, ours in ACTIVATIONS.items()}, 'swigluoai': 'silu',
                   **{ours: written for ours, written, _ in _UNGATED}}


def hf_activation(activation: GatedActivation) -> str:
    """The `hidden_act` a family's config names an activation by; Kimi K3's
    SiTU carries its betas in fields of its own and has no such name."""
    if isinstance(activation, Situ):
        refuse_export('mlp', "SiTU is named only by Kimi K3's own config fields")
    return _HF_ACTIVATIONS[activation]


def ungated_mlp(activation: str, accepted: Collection[str], field: str, family: str) -> str:
    """Dew's name for the `activation` a `family` config's `field` names,
    refused unless among the spellings `accepted`, those its reference reads."""
    if activation not in accepted:
        refuse(f'{field}={activation!r}', f'{family} reads only {sorted(accepted)}')
    return UNGATED_ACTIVATIONS[activation]


def as_stored(name: str) -> str:
    """A family's spelling of a stored tensor's name where it reads every name as stored
    (`DecoderFamily.spelling`'s default): the name itself."""
    return name


def without_fixed_buffers(attention: str, sentinels: Collection[float]) -> "WeightPreparer":
    """A classic family's `prepare`: a source's tensors with its fixed attention buffers under its `attention`
    modules checked and dropped (`fixed_attention_buffer`, `sentinels` its releases' mask sentinels)."""
    def prepare(tensors: Mapping[str, Stored],
                _config: Mapping[str, object] | None = None) -> Mapping[str, Stored]:
        return {name: tensor for name, tensor in tensors.items()
                if not fixed_attention_buffer(name, tensor, attention, sentinels)}
    return prepare


def fixed_attention_buffer(name: str, tensor: Stored, attention: str,
                           sentinels: Collection[float]) -> bool:
    """Whether `name` is one of a classic family's fixed attention buffers,
    under its `attention` module: `bias`, the triangular causal mask, or
    `masked_bias`, a mask sentinel among `sentinels`, which each family's
    releases spell their own. They describe the fixed mask, not learned
    biases, so an altered one is refused; of a load without its weights, by its shape alone
    (`valued`)."""
    if name.endswith(f'.{attention}.bias'):
        if (tensor.ndim != 4 or tensor.shape[:2] != (1, 1)
                or tensor.shape[-2] != tensor.shape[-1]
                or (valued(tensor) and not np.array_equal(tensor, np.tril(np.ones_like(tensor))))):
            raise ValueError(f'{name} must hold the fixed triangular causal mask')
        return True
    if name.endswith(f'.{attention}.masked_bias'):
        if tensor.shape != () or (valued(tensor) and float(tensor) not in sentinels):
            raise ValueError(f'{name} must hold a historical mask sentinel, one of {sorted(sentinels)}')
        return True
    return False


def hf_ungated(mlp: GatedActivation | None, family: str, tanh: str = 'gelu_new') -> str:
    """The activation a classic `family`'s config names Dew's ungated `mlp`
    by, its tanh GELU spelled `tanh`; any other `mlp` is refused."""
    if isinstance(mlp, str) and mlp in {ours for ours, _, _ in _UNGATED}:
        return tanh if mlp == 'gelu' else _HF_ACTIVATIONS[mlp]
    return refuse_export('mlp', f'{family} writes only an ungated GELU or ReLU')


GEMMA3_MODEL_TYPE = 'gemma3_text'
QWEN35 = 'qwen3_5_text'

LINEAR_FIELDS = ('linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
                 'linear_value_head_dim', 'linear_conv_kernel_dim')
"""The gated delta net's geometry a Qwen hybrid's config states, each key the mixer's field of its name,
every one required: the mixer's other fields (a DeltaProduct's `num_householder`) no Qwen config states,
which a written config therefore cannot hold (`refuse_lossy_export`)."""

# These fields have no effect on an eval-time forward pass: metadata, token
# ids, or runtime knobs of the reference implementation (Gemma 3 ships
# cache_implementation 'hybrid', which describes transformers' KV cache).
IGNORED_FIELDS = frozenset({
    'attention_dropout', 'attn_implementation', 'auto_map', 'bos_token_id', 'cache_implementation',
    'eos_token_id', 'initializer_range', 'max_window_layers', 'pad_token_id', 'pretraining_tp',
    'use_cache', 'use_sliding_window', 'unk_token_id',
})


# A wrapper's text_config serialized by transformers 4.56.2 carries every
# PreTrainedConfig attribute (moonshotai/Kimi-K2.5 and moonshotai/Kimi-K3).
# Past `IGNORED_FIELDS`, the first group is decoding policy, which no
# forward pass consults, and the second is metadata.
SERIALIZED_TEXT_FIELDS = frozenset({
    'bad_words_ids', 'begin_suppress_tokens', 'decoder_start_token_id',
    'diversity_penalty', 'do_sample', 'early_stopping',
    'encoder_no_repeat_ngram_size', 'exponential_decay_length_penalty',
    'forced_bos_token_id', 'forced_eos_token_id', 'length_penalty',
    'max_length', 'min_length', 'no_repeat_ngram_size', 'num_beam_groups',
    'num_beams', 'num_return_sequences', 'output_scores',
    'remove_invalid_values', 'repetition_penalty', 'return_dict_in_generate',
    'sep_token_id', 'suppress_tokens', 'temperature', 'top_k', 'top_p',
    'typical_p',
    'finetuning_task', 'is_decoder', 'prefix', 'task_specific_params',
    'tf_legacy_loss', 'tokenizer_class', 'torchscript', 'use_bfloat16',
})
# The four the same serialization carries that would name another model if
# they were set, so they are read by value rather than accepted by name.
SERIALIZED_ENCODER_FIELDS = ('add_cross_attention', 'cross_attention_hidden_size',
                              'tie_encoder_decoder', 'pruned_heads')


# Fields released configs carry that the pinned reference (transformers
# 5.16.1) neither declares on the family's config class nor reads in its
# modeling, so the reference computes the same model whatever they hold, and
# so does Dew. The None entry holds the fields no family's reference reads. A
# field in neither place is still refused as unknown.
_INERT_FIELDS: Mapping[str | None, frozenset[str]] = {
    # Tooling records no reference reads: transformers.js's loading hints
    # (SmolLM2-*-Instruct), Unsloth's patch markers (unsloth/* re-uploads) and
    # the source repo names exporters write.
    None: frozenset({'transformers.js_config', 'unsloth_fixed', 'unsloth_version', 'name_or_path',
                     'model_name'}),
    # nanotron's training flags, which SmolLM2 retains, and the embedding and residual dropout
    # probabilities Megatron exports state (Nanbeige's), which LlamaModel never applies.
    'llama': frozenset({'is_llama_config', 'rope_interleaved', 'embd_pdrop', 'resid_pdrop'}),
    # Qwen2.5's text configs state the multimodal rotary, which the qwen2
    # reference never applies.
    'qwen2': frozenset({'use_mrope'}),
    # Released Nemotron-H configs retain these older names. The native
    # reference reads n_groups, ssm_state_size, num_key_value_heads and
    # layer_norm_epsilon, has no rotary positions, and derives dt directly
    # from the Mamba projection.
    'nemotron_h': frozenset({'mamba_num_groups', 'mamba_state_dim', 'num_query_groups', 'rms_norm_eps',
                             'norm_eps', 'time_step_rank', 'rope_theta', 'partial_rotary_factor'}),
    # The published HF ports carry mamba_ssm's own fields. The reference
    # normalizes with MambaRMSNormGated alone and gates before it
    # normalizes (modeling_mamba2.py:417, :477 passes norm_before_gate=False),
    # derives the inner width as expand * hidden_size (:374), and the
    # time-step init fields only seed dt_bias at initialization.
    'mamba2': frozenset({'rms_norm', 'norm_before_gate', 'intermediate_size', 'time_step_init_scheme',
                         'time_step_scale'}),
    # The state-spaces/mamba-*-hf conversions keep mamba_ssm's MambaConfig
    # beside the reference's: width, depth and inner width under their old
    # names, the RMSNorm MambaBlock always applies, layer arguments, a fused
    # kernel's choice, and the multiple vocab_size was already padded to.
    'mamba': frozenset({'d_model', 'n_layer', 'd_inner', 'rms_norm', 'ssm_cfg', 'fused_add_norm',
                        'pad_vocab_size_multiple'}),
    # Ornith's Qwen3.5 wrappers repeat the text width at the top level.
    # Qwen3_5(Moe)Config declares no such field, and the wrapper's model sizes
    # its head from text_config.hidden_size (modeling_qwen3_5.py:1683,
    # modeling_qwen3_5_moe.py:1868).
    'qwen3_5': frozenset({'hidden_size'}),
    'qwen3_5_moe': frozenset({'hidden_size'}),
}


def _unread(hf_config: Mapping[str, object], used: set[str]) -> set[str]:
    """The config's fields that neither the translation read nor the reference
    leaves inert (`_INERT_FIELDS`)."""
    model_type = hf_config.get('model_type')
    inert = _INERT_FIELDS[None] | _INERT_FIELDS.get(model_type if isinstance(model_type, str) else None,
                                                    frozenset())
    return (set(hf_config) - used - HF_METADATA - IGNORED_FIELDS - CODEC_FIELDS - inert
            - {key for key in hf_config if str(key).startswith('_')})


def context_lengths(hf_config: Mapping[str, object], default: int | None = None) -> tuple[int, int | None]:
    """The decode cache's capacity (`CausalTransformer.max_seq_len`), capped at
    `DEFAULT_MAX_SEQ_LEN`, and the context (`max_position_embeddings`, its `context_length`): the
    stated one, else `default`, the source config class's own, None where neither is."""
    stated = hf_config.get('max_position_embeddings', default)
    context = None if stated is None else _records.integer(stated, 'max_position_embeddings')
    return min(context or DEFAULT_MAX_SEQ_LEN, DEFAULT_MAX_SEQ_LEN), context


def refuse(field: str, detail: str) -> NoReturn:
    raise ValueError(f"{field} is not expressible: {detail}")


class DrafterRefused(ValueError):
    """Raised, by design, for a config.json that describes a speculative drafter.

    A drafter reads a target model's hidden states and drafts through the
    target's embedding and head, which its checkpoint does not carry, so it is
    no language model on its own. The message names its architecture, the
    target layers it reads and where its draft arithmetic lives. It is a
    ValueError, so a caller that catches ValueError catches it too.
    """


def refuse_drafter(hf_config: Mapping[str, object]) -> None:
    """Refuse a SpecForge DFlash drafter, DSpark's among them, by the
    `num_target_layers` it places its target layers by (dflash.py:256-298 in
    RadixArk/Kimi-K3-DSpark at 3c5bac3). DFlashDraftModel, DFlash2DraftModel,
    DSparkDraftModel and Qwen3DSparkModel all carry it under model_type qwen3,
    beside the layers they read in dflash_config or at the top level."""
    if 'num_target_layers' not in hf_config:
        return
    nested = hf_config.get('dflash_config')
    taps = (nested.get('target_layer_ids') if isinstance(nested, Mapping) else None) or hf_config.get(
        'target_layer_ids')
    read = f"after its layers {taps}" if taps else "after the layers dflash.py spaces over them"
    raise DrafterRefused(
        f"architectures {hf_config.get('architectures')} is not expressible: it is a speculative "
        f"drafter that reads a {hf_config['num_target_layers']}-layer target's hidden states {read} "
        "and drafts through that target's embedding and head, which its checkpoint does not "
        "carry. The draft arithmetic it is served with lives in SGLang's speculative decoding "
        "(DSPARK, DFLASH), not in a model Dew builds; Dew drafts with a drafter its target's "
        "own checkpoint carries (CausalTransformer.draft)")


def refuse_encoder_fields(text: Mapping[str, object]) -> None:
    """Refuse a serialized text_config whose `SERIALIZED_ENCODER_FIELDS` are set."""
    for key in SERIALIZED_ENCODER_FIELDS:
        if text.get(key):
            refuse(f"text_config {key}={text[key]!r}",
                    "the decoder has no cross attention, no encoder to tie against and no pruned heads")


class ExportRefused(ValueError):
    """A model its family's layout cannot write: a field its config has no spelling for, a computation its
    reference does not run (`refuse_export`), a config that reads back as another model
    (`hf_decoders.refuse_lossy_export`). `dew.interop.layouts.source_layout` reports it as `Unwritable`."""


def refuse_export(field: str, detail: str) -> NoReturn:
    """Refuse to write a model's `field` in its family's layout, saying why (`detail`)."""
    raise ExportRefused(f"{field}: {detail}")


def fixed_fields(model: CausalTransformer, fixed: Mapping[str, object], message: str) -> None:
    """Refuse to write `model` wherever it disagrees with a value its family fixes.

    `message` is formatted with the expected value, so each family's refusal
    names itself and what it computes.
    """
    for name, expected in fixed.items():
        if getattr(model, name) != expected:
            refuse_export(name, message.format(expected))


type Llama3Ramp = NativeFields[RopeScaling]
type YarnRamp = NativeFields[YarnScaling]


# Which ramp a record is, read off the `rope_type` it carries.
type Ramp = Llama3Ramp | YarnRamp


type KindFields = NativeFields[LayerKind]
type MixtureFields = NativeFields[Mixture]
type HyperConnectionsFields = NativeFields[HyperConnections]
type SituFields = NativeFields[Situ]
type DecoderFields = NativeFields[CausalTransformer]


class AudioFields(TypedDict):
    """Describes the audio half of a wrapper record.

    A family without audio carries all four as None; one whose audio is a projector of raw frames
    (Gemma 4 Unified) carries no tower (`audio` None) beside its projector and placeholder id.
    """

    audio: Mapping[str, object] | None
    audio_projector: Mapping[str, object] | None
    audio_token_id: int | None
    audio_soft_tokens: int | None


class WrapperFields(AudioFields):
    """Describes a multimodal wrapper: its decoder, its tower, its
    projector, and where each modality's tokens sit: the image's and the
    video's placeholders, and the further ids the decoder treats as
    placeholders whatever its towers read (`MultimodalTransformer.
    extra_placeholder_ids`)."""

    model_type: str
    text_model_type: str
    text: DecoderFields
    tower: Mapping[str, object] | None
    projector: Mapping[str, object] | None
    image_token_id: int | None
    """None for a bundle without a vision tower, whose config may state none (MiMo-V2.6 with audio alone)."""
    tokens_per_image: int | None
    video_token_id: int | None
    extra_placeholder_ids: tuple[int, ...]
    unported: NotRequired[Mapping[str, str]]
    """The wrapper's media components Dew has no port of, by their tensors' prefix (past `model.`) to
    the reason: a load takes its language model alone (`text_only`), and a multimodal load refuses
    them by name."""
    text_unprefixed: NotRequired[tuple[str, ...]]
    """The prefixes (past `model.`) under which a release saved before transformers nested its language
    model keeps that model's modules at the top (Qwen2.5-VL-7B's `model.layers.*`), routed into it."""


def folder_config(folder: str) -> str:
    """The key a bundle's source config holds `folder`'s config.json under
    (`DecoderFamily.wrapper_folders`)."""
    return f"{folder}/config.json"


def folder_name(folder: str, name: str) -> str:
    """The name a bundle's tensors hold `folder`'s tensor `name` under (`DecoderFamily.wrapper_folders`)."""
    return f"{folder}/{name}"


def kinds_of(config: DecoderFields) -> dict[str, KindFields]:
    """Return the kind records of a translated config, which the shared decoder's layer kinds always
    set (`decoder_layout`), for a family that adds its own to them."""
    kinds = config.get('kinds')
    if kinds is None:
        refuse('kinds', 'the shared decoder fields carry one record per named kind')
    parsed = {name: NativeFields(LayerKind, _records.record(kind, f'kinds.{name}'))
              for name, kind in _records.record(kinds, 'kinds').items()}
    config['kinds'] = parsed
    return parsed


_LLAMA3_FIELDS = tuple(field.name for field in dataclasses.fields(RopeScaling)
                       if field.name != 'rope_type')

@dataclass(frozen=True)
class _Rope:
    """Holds one rope entry as read: its base and, for a scaled entry, the ramp
    record under the reference's names. `theta` is None where the entry
    names no base of its own, and a ramp record carries the `rope_type`
    that says which ramp it is."""

    theta: float | None = None
    scaling: Ramp | None = None


def _rope_entry(entry: Mapping[str, object] | None, field: str,
                yarn_max_pos: int | None = None, *, ramps: tuple[str, ...] | None = None) -> _Rope:
    """Read one rope_parameters entry, if it names a base or a ramp.

    Plain rope ('default' or 'none') and Llama 3.1's 'llama3' map; any other
    variant changes what the model computes, so it refuses with the field
    named. 'type' is the older spelling of rope_type and transformers still
    reads it (modeling_rope_utils.py:785, 839). Plain rope takes no field
    beyond those two and rope_theta, the fields its validator accepts
    (modeling_rope_utils.py:850-857), so a 'factor' or an
    'original_max_position_embeddings' names a scaling whatever the type
    says; llama3 takes exactly its four (modeling_rope_utils.py:987-995).

    YaRN maps too: every rotary class transformers 5.16.1 builds from a
    rope_type dispatches `ROPE_INIT_FUNCTIONS` over it, llama3 and YaRN alike
    (modeling_rope_utils.py:668-674), so a family whose class does takes
    both. `yarn_max_pos` is the caller's max_position_embeddings, which a YaRN
    entry reads where it omits its factor or its original length, as the
    reference does. `ramps` restricts the scaled types to those the caller's
    family computes, for a class that rotates otherwise.
    """
    if entry is None:
        return _Rope()
    rope_type = entry.get('rope_type', entry.get('type', 'default'))
    if ramps is not None and rope_type not in ('default', 'none', *ramps):
        refuse(f"{field} (rope_type {rope_type!r})",
                f"this family applies plain rotary positions or {list(ramps)} ramps")
    theta = entry.get('rope_theta')
    theta = None if theta is None else _records.number(theta, 'rope_theta')
    if rope_type == 'llama3':
        missing = sorted(set(_LLAMA3_FIELDS) - set(entry))
        extra = sorted(set(entry) - set(_LLAMA3_FIELDS) - {'rope_type', 'type', 'rope_theta'})
        if missing or extra:
            refuse(f"{field} (rope_type 'llama3') fields",
                    f"the llama3 ramp reads exactly {list(_LLAMA3_FIELDS)}; "
                    f"missing {missing}, unexpected {extra}")
        return _Rope(
            theta,
            native_fields(RopeScaling)(
                rope_type="llama3",
                factor=_records.number(entry["factor"], "factor"),
                low_freq_factor=_records.number(entry["low_freq_factor"], "low_freq_factor"),
                high_freq_factor=_records.number(entry["high_freq_factor"], "high_freq_factor"),
                original_max_position_embeddings=_records.integer(
                    entry["original_max_position_embeddings"], "original_max_position_embeddings"
                ),
            ),
        )
    if rope_type == 'yarn':
        return _Rope(theta, yarn_record(entry, field, yarn_max_pos))
    if rope_type not in ('default', 'none'):
        refuse(f"{field} (rope_type {rope_type!r})",
                "the backbone applies plain rotary positions at rope_theta, "
                "or Llama 3.1's llama3 ramp over them")
    scaling = sorted(set(entry) - {'rope_type', 'type', 'rope_theta'})
    if scaling:
        refuse(f"{field} scaling fields {scaling}",
                "the backbone applies plain rotary positions at rope_theta")
    return _Rope(theta)


def read_rope_theta(entry: Mapping[str, object] | None, field: str) -> float | None:
    """Read one plain rope base frequency.

    A ramp refuses where only plain rope has a place, as in Gemma 4.
    """
    rope = _rope_entry(entry, field)
    if rope.scaling is not None:
        refuse(f"{field} (rope_type {rope.scaling['rope_type']!r})",
                "this family's rotary positions take no ramp")
    return rope.theta


@dataclass(frozen=True)
class RopeSpelling:
    """How a family's config class turns the stored rope fields into its
    rope records, as its `convert_rope_params_to_dict` does (transformers
    v5.16.1 modeling_rope_utils.py:742-797 and the overrides named below)."""

    theta: float = 10000.0
    """The class's `default_theta`: the base an omitted rope_theta means."""
    per_kind: bool = False
    """The class keeps a record per layer type whatever the file spells, and
    a legacy rope_scaling updates the full_attention record in place
    (configuration_gemma3.py:136-163, configuration_gemma3n.py:179-206,
    configuration_olmo3.py:101-126). Otherwise a rope_scaling replaces
    rope_parameters whole, and a record nests only where its keys are
    layer types."""
    local_theta: float | None = None
    """A per-kind class's default base for its sliding record."""
    legacy_kinds: tuple[str, ...] = ('full_attention',)
    """The records a per-kind class updates from a legacy rope_scaling: the full layers' alone
    (Gemma 3, Gemma 3n, OLMo 3), or both kinds' (ModernBERT, configuration_modernbert.py:134-136)."""
    local_field: str | None = None
    """The flat field a per-kind class reads its sliding base from
    (Gemma 3's rope_local_base_freq)."""


PLAIN_SPELLING = RopeSpelling()
"""The mixin's own spelling, which most config classes keep: one record, at 10000 when unnamed."""


def partial_rope(hf_config: Mapping[str, object], spelling: RopeSpelling | None, *,
                 default_factor: float | None, factor_field: str = 'partial_rotary_factor',
                 theta_field: str = 'rope_theta') -> tuple[float, float, Mapping[str, object]]:
    """(rope_theta, partial_rotary_factor, the rest of the rotary's entry) of a config: the
    `rope_parameters` entry's values, else the flat fields under the family's spellings (GPT-NeoX's
    `rotary_emb_base` and `rotary_pct`), else the config class's defaults: its `spelling`'s base, as
    `rope_records` reads it, and `default_factor`. A None default is a class that has none, whose
    config states the value or is refused. The rest is the entry without its factor, which
    `plain_partial_rope` holds to the plain rotary."""
    entry = _records.record(hf_config.get('rope_parameters') or {}, 'rope_parameters')

    def stated(key: str, field: str, default: float | None) -> float:
        value = entry.get(key, hf_config.get(field, default))
        if value is None:
            refuse(f"a config without {field}", "its config class has no default for it")
        return _records.number(value, field)
    theta = stated('rope_theta', theta_field, None if spelling is None else spelling.theta)
    factor = stated('partial_rotary_factor', factor_field, default_factor)
    return theta, factor, {key: value for key, value in entry.items() if key != 'partial_rotary_factor'}


def plain_partial_rope(hf_config: Mapping[str, object], spelling: RopeSpelling | None, *,
                       default_factor: float | None, reference: str,
                       layout: tuple[str, ...] = (), factor_field: str = 'partial_rotary_factor',
                       theta_field: str = 'rope_theta') -> tuple[float, float]:
    """(rope_theta, partial_rotary_factor) of a config whose rotary is plain (`partial_rope`, its flat
    fields `factor_field` and `theta_field`), with `layout` the entry's fields that place the rotated
    pairs. A scaled type or any other field refuses, naming `reference`'s rotary."""
    theta, factor, rest = partial_rope(hf_config, spelling, default_factor=default_factor,
                                       factor_field=factor_field, theta_field=theta_field)
    rope_type = rest.get('rope_type', rest.get('type', 'default'))
    if rope_type not in ('default', 'none'):
        refuse(f"rope_parameters (rope_type {rope_type!r})", f"{reference} is the plain rotary")
    scaling = sorted(set(rest) - {'rope_type', 'type', 'rope_theta', *layout})
    if scaling:
        refuse(f"rope_parameters scaling fields {scaling}", f"{reference} is the plain rotary")
    return theta, factor


@dataclass(frozen=True)
class Ropes:
    """Holds what the shared rope readers hand a family: the model's base and
    ramp, and the sliding kind's own where a config states one.
    `full_only` marks a nested config whose sliding entry names no ramp
    while the full one does, so the ramp is the full kind's alone."""

    theta: float
    scaling: Ramp | None = None
    local_theta: float | None = None
    local_scaling: Ramp | None = None
    full_only: bool = False


ROPE_SPELLINGS = frozenset({'rope_theta', 'rope_parameters', 'rope_scaling'})
"""The config fields a rotary record is read from (`rope_records`): transformers' `rope_parameters` and the
legacy `rope_theta` and `rope_scaling` its configs still convert (`convert_rope_params_to_dict`,
modeling_rope_utils.py:742-760)."""


def rope_records(hf_config: Mapping[str, object], spelling: RopeSpelling
                  ) -> tuple[tuple[str, dict], tuple[str, dict] | None]:
    """The full layers' and the sliding layers' effective rope records, each
    with the field it is read under and its rope_theta filled in, in the order
    the class resolves them; None where one record serves every layer. A family
    that parses a ramp of its own (Phi-3's LongRoPE) reads its record here."""
    scaling, parameters = hf_config.get('rope_scaling'), hf_config.get('rope_parameters')
    base = hf_config.get('rope_theta')
    stated = hf_config.get('layer_types')
    kinds = {*(_records.strings(stated, 'layer_types') if stated is not None else ()),
             'full_attention', 'sliding_attention'}
    record = _records.record(parameters, 'rope_parameters') if parameters is not None else {}
    nested = not record or set(record) <= kinds
    if spelling.per_kind:
        # A flat record lands on the full layers, as a legacy rope_scaling does.
        full = dict(_records.record(record.get('full_attention') or {'rope_type': 'default'},
                                   'rope_parameters.full_attention') if nested else record)
        if scaling is not None:
            full.update(_records.record(scaling, 'rope_scaling'))
        full.setdefault('rope_theta', spelling.theta if base is None else base)
        sliding = dict(_records.record((record.get('sliding_attention') if nested else None)
                                      or {'rope_type': 'default'}, 'rope_parameters.sliding_attention'))
        if scaling is not None and 'sliding_attention' in spelling.legacy_kinds:
            sliding.update(_records.record(scaling, 'rope_scaling'))
        local = hf_config.get(spelling.local_field) if spelling.local_field is not None else None
        sliding.setdefault('rope_theta', local if local is not None else
                           spelling.local_theta if spelling.local_theta is not None else full['rope_theta'])
        return ('rope_parameters.full_attention', full), ('rope_parameters.sliding_attention', sliding)
    field = 'rope_scaling' if scaling else 'rope_parameters'
    record = _records.record(scaling or parameters or {}, field)
    theta = spelling.theta if base is None else base
    if record and set(record) <= kinds:
        full = dict(_records.record(record.get('full_attention') or {}, f'{field}.full_attention'))
        full.setdefault('rope_theta', theta)
        if record.get('sliding_attention') is None:
            return (f'{field}.full_attention', full), None
        sliding = dict(_records.record(record['sliding_attention'], f'{field}.sliding_attention'))
        sliding.setdefault('rope_theta', theta)
        return (f'{field}.full_attention', full), (f'{field}.sliding_attention', sliding)
    return (field, {**record, 'rope_theta': record.get('rope_theta', theta)}), None


def read_rope(hf_config: Mapping[str, object], used: set, spelling: RopeSpelling, *,
              ramps: tuple[str, ...] | None = None, per_kind: bool = True) -> Ropes:
    """Read the rope of any HF spelling as the family's config class resolves it.

    `spelling` is the class's own (its `default_theta` among it), which every
    family states: no class's default stands in for another's. The class's
    records come first (`RopeSpelling`): flat rope_theta with a
    rope_scaling or rope_parameters beside it, Gemma 3's rope_local_base_freq,
    and per-layer-type records all land as one effective record per kind,
    a record that names its type as plain clearing an earlier ramp. Each is
    then parsed once (`_rope_entry`): the full layers' base and ramp are the
    model's, the sliding layers' their kind's where they differ. YaRN reads
    the config's max_position_embeddings, the class's default among a
    family's `defaults`, as `_rope_entry` describes. `ramps` names the
    scaling types the family computes; `per_kind=False` refuses nested records.
    """
    used.update(ROPE_SPELLINGS)
    stated = hf_config.get('max_position_embeddings')
    yarn_max_pos = None if stated is None else _records.integer(stated, 'max_position_embeddings')
    if spelling.local_field is not None:
        used.add(spelling.local_field)
    (full_field, full_record), sliding = rope_records(hf_config, spelling)
    if not per_kind and '.' in full_field:
        refuse(full_field, 'this family reads one rotary record for every layer')
    full = _rope_entry(full_record, full_field, yarn_max_pos, ramps=ramps)
    theta = _records.number(full_record['rope_theta'], f'{full_field} rope_theta')
    nested = '.' in full_field
    full_ramp = nested_ramp(full.scaling) if nested else full.scaling
    if sliding is None:
        return Ropes(theta, full_ramp)
    sliding_field, sliding_record = sliding
    local = _rope_entry(sliding_record, sliding_field, yarn_max_pos, ramps=ramps)
    sliding_theta = _records.number(sliding_record['rope_theta'], f'{sliding_field} rope_theta')
    sliding_ramp = nested_ramp(local.scaling)
    return Ropes(theta, full_ramp, None if sliding_theta == theta else sliding_theta,
                  None if sliding_ramp == full_ramp else sliding_ramp,
                  full_only=full.scaling is not None and local.scaling is None)


def partial_rope_entry(record: Mapping[str, object], field: str, *, default_factor: float,
                       max_pos: int | None, layout: tuple[str, ...] = ()) -> tuple[float, float, Ramp | None]:
    """(rope_theta, partial_rotary_factor, ramp) of one rope record a rotary class turns a fraction
    of each head by, building its rope_type through `ROPE_INIT_FUNCTIONS` (`_rope_entry`): the
    fraction the record's, else `default_factor`, and the ramp over int(head_dim * factor) dims, as
    `_compute_yarn_parameters` reads it (modeling_rope_utils.py:412-415) and
    `dew.nn.rope.rotary_freqs` computes it under the 'default' partial convention. `layout` names
    the record's fields that place the rotated pairs without changing their angles (Qwen 3.5's
    mRoPE sections over text positions). The record states its base."""
    factor = _records.number(record.get('partial_rotary_factor', default_factor),
                            f'{field} partial_rotary_factor')
    entry = {key: value for key, value in record.items() if key not in ('partial_rotary_factor', *layout)}
    rope = _rope_entry(entry, field, max_pos)
    if rope.theta is None:
        refuse(f"{field} without rope_theta", "the rotary indexes the record's own base")
    return rope.theta, factor, rope.scaling


def read_partial_rope(hf_config: Mapping[str, object], used: set, spelling: RopeSpelling, *,
                      default_factor: float, layout: tuple[str, ...] = ()) -> tuple[Ropes, float]:
    """(the rotary's base and ramp, partial_rotary_factor) of a config whose one rotary record turns
    a fraction of each head (`partial_rope_entry`), as Glm4MoeRotaryEmbedding and
    Qwen3_5TextRotaryEmbedding do: the record as the class resolves it (`rope_records`, a legacy
    rope_scaling replacing rope_parameters whole), its fraction else the config's flat one else
    `default_factor` (`convert_rope_params_to_dict`, modeling_rope_utils.py:742-760)."""
    used.update((*ROPE_SPELLINGS, 'partial_rotary_factor'))
    (field, record), sliding = rope_records(hf_config, spelling)
    if sliding is not None:
        refuse(sliding[0], 'this family reads one rotary record for every layer')
    stated = hf_config.get('max_position_embeddings')
    theta, factor, ramp = partial_rope_entry(
        record, field, layout=layout,
        default_factor=_records.number(hf_config.get('partial_rotary_factor', default_factor),
                                      'partial_rotary_factor'),
        max_pos=None if stated is None else _records.integer(stated, 'max_position_embeddings'))
    return Ropes(theta, ramp), factor


def specified_layer_types(hf_config: Mapping[str, object], used: set[str],
                          pattern: tuple[str, ...] | None = None) -> tuple[str, ...]:
    """The config's `layer_types`, else `pattern` repeated over its `num_hidden_layers`: a family's
    cycle (Gemma 2's sliding then full layer), or one kind per layer; every layer full without one."""
    layers = hf_config.get('layer_types')
    if layers is not None:
        used.add('layer_types')
        return _records.strings(layers, 'layer_types')
    cycle = ("full_attention",) if pattern is None else pattern
    count = _records.integer(hf_config["num_hidden_layers"], "num_hidden_layers")
    return tuple(cycle[index % len(cycle)] for index in range(count))


def kind_a_layer(stated: object, field: str, layers: int, kinds: Collection[str],
                 each: str) -> tuple[str, ...]:
    """The kind `field` states of each of `layers` layers, each one of `kinds`; `each` says, in a refusal,
    what an entry may be."""
    types = _records.strings(stated, field)
    if len(types) != layers:
        refuse(f"{field} of {len(types)} entries", f"the model has {layers} layers, one entry each")
    if unknown := sorted(set(types) - set(kinds)):
        refuse(f"{field} entries {unknown}", each)
    return types


def config_flag(hf_config: Mapping[str, object], name: str, *, default: bool) -> bool:
    """The config's boolean `name`, its class's `default` where it states none or null: a value of
    another type is refused, as the config's typed class refuses it, where truthiness would read the
    string "false" as true (review of ledger 2746)."""
    value = hf_config.get(name)
    return default if value is None else _records.boolean(value, name)


QWEN_WINDOW_DEFAULTS = {'qwen2': (4096, 28), 'qwen3': (4096, 28)}
"""The window and the first windowed layer (`max_window_layers`) Qwen2's and Qwen3's config classes take
where a config states neither (configuration_qwen2.py:75-76, configuration_qwen3.py:78-79)."""


def native_layer_types(hf_config: Mapping[str, object], used: set[str], convention: str) -> tuple[str, ...]:
    """The config's `layer_types`, else the ones the `convention` the family reads it by derives from it,
    as its transformers class builds them (Qwen2Config's and Qwen3Config's `__post_init__`): a window
    from `max_window_layers` on under `use_sliding_window` and a window it states or the class's default
    (`QWEN_WINDOW_DEFAULTS`), full attention elsewhere. Read here, with no transformers import: an export
    of a Dew model reads its own config so (ledger 2746). A config of another type is read by that
    convention's rule, which tier 2 then checks against the type's own class."""
    if hf_config.get('layer_types') is not None:
        return specified_layer_types(hf_config, used)
    used.update(('use_sliding_window', 'sliding_window', 'max_window_layers'))
    window, first = QWEN_WINDOW_DEFAULTS[convention]
    windowed = config_flag(hf_config, 'use_sliding_window', default=False)
    stated = hf_config.get('sliding_window', window)
    if stated is not None:
        stated = _records.integer(stated, 'sliding_window')
    first = _records.integer(hf_config.get('max_window_layers', first), 'max_window_layers')
    count = _records.integer(hf_config['num_hidden_layers'], 'num_hidden_layers')
    return tuple('sliding_attention' if windowed and stated is not None and index >= first
                 else 'full_attention' for index in range(count))


def decoder_kinds(layer_types: tuple[str, ...], window: int | None,
           local_theta: float | None, full_theta: float | None,
           full_head_dim: int | None) -> dict[str, KindFields]:
    """Return what each named kind of the pattern does, as records.

    A family states its window and its local rope base for the sliding
    layers and its own head dim for the global ones; the pattern names
    which layer is which, so each of those lands on that kind and the
    model's own `rope_theta` and `head_dim` stay the defaults.
    """
    kinds: dict[str, KindFields] = {}
    if 'sliding_attention' in layer_types:
        sliding: KindFields = native_fields(LayerKind)(window=window)
        if local_theta is not None:
            sliding['rope_theta'] = local_theta
        kinds['sliding_attention'] = sliding
    if 'full_attention' in layer_types:
        full: KindFields = native_fields(LayerKind)()
        if full_theta is not None:
            full['rope_theta'] = full_theta
        if full_head_dim is not None:
            full['head_dim'] = full_head_dim
        if full:
            kinds['full_attention'] = full
    return kinds


# A rope entry's rope_theta is the base of the layers the ramp rides on, which they read beside it.
_YARN_FIELDS = frozenset(field.name for field in dataclasses.fields(YarnScaling)) | {
    'type', 'partial_rotary_factor', 'rope_theta'}


# vLLM's spelling of a YaRN attention scale, which DeepSeek-R1-0528-Qwen3-8B
# ships. transformers 5.16.1 neither validates nor reads it
# (`_validate_yarn_rope_parameters` lists it nowhere, `_compute_yarn_parameters`
# reads `attention_factor`), so the reference scales cos/sin by its own
# get_mscale(factor) and this ramp follows the reference; vLLM multiplies that
# by attn_factor.
_YARN_INERT = frozenset({'attn_factor'})


def yarn_record(entry: Mapping[str, object], field: str, max_pos: int | None) -> YarnRamp:
    """Read a YaRN rope entry into the mixer's yarn record.

    Keeps the reference's names; the mixer's YarnScaling is built from these
    keys. An explicit `attention_factor` rides along (the reference scales
    cos/sin by it and derives none). A partial rotary is its family's to read
    beside the entry (`read_partial_rope`), which hands the ramp the rotated
    width; inside the entry here it refuses. A missing original length is
    `max_pos`, as the class's `standardize_rope_params` fills it, and a
    missing factor the context ratio off it, as `_compute_yarn_parameters`
    falls back (modeling_rope_utils.py:790-797, 426-427); a config naming
    neither length is refused.
    """
    unknown = sorted(set(entry) - _YARN_FIELDS - _YARN_INERT)
    if unknown:
        refuse(f"{field} fields {unknown}",
                "the YaRN ramp reads no such fields")
    partial = entry.get('partial_rotary_factor')
    if partial not in (None, 1, 1.0):
        refuse(f"{field} partial_rotary_factor {partial}",
                "the family reads its partial rotary beside the ramp, which takes the rotated width")
    original = entry.get('original_max_position_embeddings', max_pos)
    if original is None:
        refuse(f"{field} without original_max_position_embeddings",
                "the config names no max_position_embeddings to stand for it")
    original = _records.integer(original, "original_max_position_embeddings")
    factor = entry.get('factor')
    if factor is None:
        if max_pos is None:
            refuse(f"{field} without a factor",
                   "the config names no max_position_embeddings to derive it from")
        factor = float(max_pos) / original
    return native_fields(YarnScaling)(
        rope_type="yarn",
        factor=_records.number(factor, f"{field} factor"),
        original_max_position_embeddings=original,
        beta_fast=_records.number(entry.get("beta_fast") or 32, "beta_fast"),
        beta_slow=_records.number(entry.get("beta_slow") or 1, "beta_slow"),
        mscale=(None if entry.get("mscale") is None else _records.number(entry["mscale"], "mscale")),
        mscale_all_dim=(
            None
            if entry.get("mscale_all_dim") is None
            else _records.number(entry["mscale_all_dim"], "mscale_all_dim")
        ),
        truncate=bool(entry.get("truncate", True)),
        attention_factor=(
            None
            if entry.get("attention_factor") is None
            else _records.number(entry["attention_factor"], "attention_factor")
        ),
    )


def nested_ramp(ramp: Ramp | None) -> Ramp | None:
    """A ramp read from one layer type's record of nested rope_parameters, as transformers 5.16.1
    computes it: its YaRN truncation is the config's top-level `rope_parameters.get("truncate", True)`
    (modeling_rope_utils.py:474), which a nested dict, keyed by layer type, never states, so the
    correction bounds always truncate whatever the record says."""
    if ramp is None or ramp['rope_type'] != 'yarn':
        return ramp
    return native_fields(YarnScaling)(**{**ramp, 'truncate': True})


def softmax_top_k(hf_config: Mapping[str, object], used: set[str]) -> int:
    """Read the top-k count without treating training-only routing controls
    as model fields. Each family's native Mixture owns its routing options."""
    used.update(('num_experts_per_tok', 'output_router_logits',
                 'router_aux_loss_coef'))
    return _records.integer(hf_config['num_experts_per_tok'], 'num_experts_per_tok')


def translated(hf_config: Mapping[str, object], family: "DecoderFamily") -> DecoderFields:
    """Translate a config as `family` reads it, refusing a drafter and any
    setting Dew does not compute."""
    from dew import _lineage

    refuse_drafter(hf_config)
    # A release of a verified lineage's type read as its family reads its own (`_lineage.read_as`).
    config, unknown = translate_family_config(_lineage.read_as(hf_config), family)
    if unknown:
        refuse(f"config fields {sorted(unknown)}",
                "CausalTransformer has no counterpart, so translating them "
                "would silently change the model")
    return config


def translate_family_config(hf_config: Mapping[str, object],
                            family: "DecoderFamily") -> tuple[DecoderFields, set[str]]:
    """Translate a config as `family` reads it, returning the fields nothing read."""
    # Gemma 4 spells the flag 'vision' for its image tokens alone, and the
    # text decoder is causal (configuration_gemma4.py, only 'all' clears
    # is_causal). True and 'all' change what the decoder computes. A
    # bidirectional family's own translator owns the direction.
    bidirectional = hf_config.get('use_bidirectional_attention', False)
    if not family.bidirectional and bidirectional and bidirectional != 'vision':
        refuse(f"use_bidirectional_attention={bidirectional!r}", "the backbone is causal")
    used = {'model_type', 'use_bidirectional_attention', 'num_hidden_layers'}
    # A field spelled under its class's alias is that field (`DecoderFamily.aliases`); an omitted
    # field is the config class's default, and an explicit null stays null. Both are the family's own
    # class's: a type verified as the family (`dew.interop.verify`) brings a class of its own, whose
    # defaults its probe compares.
    own = hf_config.get('model_type') in family.model_types
    spelled = dict(hf_config)
    for alias, canonical in (family.aliases if own else {}).items():
        if alias in spelled:
            value = spelled.pop(alias)
            if canonical in spelled and spelled[canonical] != value:
                refuse(f"{alias}={value!r} beside {canonical}={spelled[canonical]!r}", "they name one field")
            spelled[canonical] = value
            used.add(alias)
    for legacy, canonical in (family.legacy if own else {}).items():
        if legacy in spelled:
            spelled[canonical] = spelled.pop(legacy)
            used.add(legacy)
    for repeat, canonical in (family.repeated if own else {}).items():
        if repeat in spelled:
            # A rope field transformers 5 writes into rope_parameters is stated there.
            nested = spelled.get('rope_parameters')
            held = spelled.get(canonical, nested.get(canonical) if isinstance(nested, Mapping) else None)
            if held is None or held != spelled[repeat]:
                refuse(f"{repeat}={spelled[repeat]!r} beside {canonical}={held!r}",
                       f"the reference reads {canonical} alone, and the release states {repeat} apart "
                       "from it")
            used.add(repeat)
    stated = {**(family.defaults if own else {}), **spelled}
    config = family.translate_config(stated, used)
    if family.padding_idx:
        used.add('pad_token_id')
        pad = stated.get('pad_token_id')
        config['padding_idx'] = None if pad is None else _records.integer(pad, 'pad_token_id')
    modeling_overrides(hf_config, config, used)

    return config, _unread(hf_config, used)


def modeling_overrides(source: Mapping[str, object], config: DecoderFields, used: set[str]) -> None:
    """Apply the source's overrides: per-kind attention without replacing its other mixer fields (recurrent
    kinds retain their causal recurrence; a block-bidirectional override needs attention), a loop its
    release runs (`loop`, a `Loop` record, built to be checked), and `head: "none"` for a release whose
    checkpoint keeps no vocabulary head (`CausalTransformer.vocab_head`), which a decision release's readout
    replaces (`dew.decision.glide_source`)."""
    if "modeling_overrides" not in source:
        return
    used.add("modeling_overrides")
    overrides = _records.record(source["modeling_overrides"], "modeling_overrides")
    if set(overrides) - {"attention", "loop", "head"}:
        refuse("modeling_overrides", "only its attention, loop and head records are supported")
    if "loop" in overrides:
        if config.get("loop") is not None:
            refuse("modeling_overrides.loop", "the decoder runs a loop of its own already")
        from dew.nn.backbones.decoder_stack import Loop

        held = _records.record(overrides["loop"], "modeling_overrides.loop")
        from_record(Loop, held)
        config["loop"] = dict(held)
    if "head" in overrides:
        if overrides["head"] != "none":
            refuse(f"head override {overrides['head']!r}", "a release states none, a decoder keeping no head")
        config["vocab_head"] = False
    attention = _records.record(overrides.get("attention", {}), "modeling_overrides.attention")
    kinds = kinds_of(config)
    declared = config.get("layer_types")
    declared = ("full_attention",) if declared is None else _records.strings(declared, "layer_types")
    for name, mode in attention.items():
        if name not in declared:
            refuse(f"attention override for {name}", "the decoder has no such layer kind")
        if mode not in ("causal", "block_bidirectional"):
            refuse(f"attention override {mode!r}", "the supported modes are causal and block_bidirectional")
        kind = kinds.get(name, native_fields(LayerKind)())
        specified = kind.get("mixer", config.get("mixer"))
        if mode == "causal" and specified is None:
            continue
        # The family's own mixer, in place before the overrides read it (its translate_config ran, as a
        # record or a built mixer), as its whole record, every field stated: any that reads blocks whole
        # takes the override, a latent attention's as attention's.
        built = (AttentionMixer() if specified is None else specified if isinstance(specified, MixerBase)
                 else from_record(MixerBase, specified))
        whole = _records.record(to_record(built, MixerBase), "mixer")
        fields = dict(_records.record(whole["fields"], "mixer.fields"))
        if "bidirectional_blocks" not in fields:
            if mode != "causal":
                refuse(f"block-bidirectional {name}", "its mixer reads no block whole; a recurrent kind "
                       "remains causal")
            continue
        fields["bidirectional_blocks"] = mode == "block_bidirectional"
        kind["mixer"] = {"class": _records.text(whole["class"], "mixer.class"), "fields": fields}
        kinds[name] = kind


# Every wrapper record carries the audio fields; families without audio carry
# them as None.
NO_AUDIO: AudioFields = {"audio": None, "audio_projector": None,
                          "audio_token_id": None, "audio_soft_tokens": None}


def wrapper_record(model_type: str, text: DecoderFields, tower: Mapping[str, object] | None,
                   projector: Mapping[str, object] | None, image: int | None, *, text_type: str | None = None,
                   tokens: int | None = None, video: int | None = None, extra: tuple[int, ...] = (),
                   audio: AudioFields = NO_AUDIO) -> WrapperFields:
    """A wrapper's record, whatever it does not state none: its decoder read by the family of `text_type`,
    the wrapper's own `model_type` where None."""
    return {'model_type': model_type, 'text_model_type': model_type if text_type is None else text_type,
            'text': text, 'tower': tower, 'projector': projector, 'image_token_id': image,
            'tokens_per_image': tokens, 'video_token_id': video, 'extra_placeholder_ids': extra, **audio}


def _recorded[T](record: Mapping[str, object], field: str, default: T | None, used: set[str] | None,
                 read: Callable[..., T]) -> T:
    """`field`'s value in `record`, or `default`, checked by `read` (`dew._records`' readers); a None
    default makes it required. `used`, when given, takes the field as read (the set
    `translate_family_config` checks the rest against)."""
    if used is not None:
        used.add(field)
    return read(record[field] if default is None else record.get(field, default), field)


def record_int(record: Mapping[str, object], field: str, default: int | None = None, *,
               used: set[str] | None = None) -> int:
    """Read an int field out of a record by name (`_recorded`)."""
    return _recorded(record, field, default, used, _records.integer)


def record_float(record: Mapping[str, object], field: str, default: float | None = None, *,
                 used: set[str] | None = None) -> float:
    """Read a real field out of a record by name (`_recorded`)."""
    return _recorded(record, field, default, used, _records.number)


# Where a layer's norms sit in the two trees: without the sandwich the names
# are the same, and with it they move (`SANDWICH_NORMS`).
_PRE_NORMS = {
    'input_layernorm': 'input_layernorm',
    'post_attention_layernorm': 'post_attention_layernorm',
}
# An attention gate_proj is Muse Glimmer's output gate (`CausalSelfAttention.gate_projection`).
_PROJECTIONS = {'self_attn': ('q_proj', 'k_proj', 'v_proj', 'gate_proj', 'o_proj'),
                'mlp': ('gate_proj', 'up_proj', 'down_proj', 'gate')}
_HEAD_NORMS = ('q_norm', 'k_norm')
# The MLA projections and norms live under self_attn beside the standard
# ones, with no counterpart in another family, so they extend the map by
# pattern. A tensor that is present maps, whatever the family.
_MLA_PROJECTIONS = ('q_a_proj', 'q_b_proj', 'q_gate_proj', 'kv_a_proj_with_mqa',
                    'kv_b_proj', 'o_proj')
_MLA_NORMS = ('q_a_layernorm', 'kv_a_layernorm')
# One leaf per projection for the router and the shared experts; the routed
# experts stack per-expert tensors (see _stack_experts).
MOE_SHARED = ('gate_proj', 'up_proj', 'down_proj')
# Qwen3.5's linear_attn is the block's mixer, so it lands where self_attn
# does; its Linear leaves transpose like any other, and the rest keep the
# checkpoint's names and shapes (GatedDeltaNet in dew.nn.linear). Qwen3-Next
# stores the same projections fused as in_proj_qkvz and in_proj_ba.
type Leaves = Mapping[str, tuple[str, ...]]
"""A family's own tensors, by their dotted names, onto their paths."""

SHORT_CONV_LEAVES: Leaves = {
    **{f'conv.{projection}.{leaf}': ('self_attn', projection, 'kernel' if leaf == 'weight' else 'bias')
       for projection in ('in_proj', 'out_proj') for leaf in ('weight', 'bias')},
    'conv.conv.weight': ('self_attn', 'conv', 'weight'),
    'conv.conv.bias': ('self_attn', 'conv', 'bias'),
}
"""A gated short convolution layer's tensors (LFM2's and LFM3's), by their names past `model.layers.N.`,
under the mixer's slot (`dew.nn.mixers.short_conv.GatedShortConv`): its projections and its `[D, 1, K]`
taps."""

MAMBA_LEAVES: Leaves = {
    **{f'mamba.{leaf}': ('self_attn', leaf) for leaf in ('A_log', 'D', 'dt_bias')},
    'mamba.norm.weight': ('self_attn', 'norm', 'weight'),
    **{f'mamba.{linear}.{leaf}': ('self_attn', linear, 'kernel' if leaf == 'weight' else 'bias')
       for linear in ('in_proj', 'x_proj', 'dt_proj', 'out_proj') for leaf in ('weight', 'bias')},
    **{f'mamba.conv1d.{leaf}': ('self_attn', 'conv1d', leaf) for leaf in ('weight', 'bias')},
    **{f'mamba.{norm}.weight': ('self_attn', norm, 'scale')
       for norm in ('dt_layernorm', 'b_layernorm', 'c_layernorm')},
}
"""A Mamba mixer's tensors, by their names past `model.layers.N.`, under the mixer's slot: Jamba's Mamba-1
(`dew.nn.mixers.mamba.Mamba`), its projections, its `[D, 1, K]` taps, its `A_log` and `D`, and the norms
of its raw step, B and C (`Mamba.step_norm_eps`); Falcon-H1's Mamba-2 (`dew.nn.mixers.mamba2.Mamba2`), its
projections and taps, its heads' `A_log`, `D` and `dt_bias`, and its gated norm's weight."""


GATED_NORM_LEAVES: Leaves = {
    **{f'{site}.norm.weight': (site, 'norm', 'scale') for site in _PRE_NORMS},
    **{f'{site}.mlp.{linear}.weight': (site, 'mlp', linear, 'kernel')
       for site in _PRE_NORMS for linear in ('fc1', 'fc2')},
}
"""A gated block norm's tensors (A.X-K2's), by their names past `model.layers.N.`: its RMS norm's weight
and its gate's two maps (`dew.nn.norms.GatedRMSNorm`)."""


XIELU_LEAVES: Leaves = {f'mlp.act_fn.{name}': ('mlp', 'act_fn', name)
                        for name in ('alpha_p', 'alpha_n', 'beta', 'eps')}
"""An ungated feed-forward's xIELU (Apertus's), by its tensors' names past `model.layers.N.`: its two
learned parameters and its two buffers (`dew.nn.activations.Xielu`), the buffers Dew's constants."""


KDA_LEAVES: Leaves = {
    'self_attn.A_log': ('self_attn', 'A_log'), 'self_attn.dt_bias': ('self_attn', 'dt_bias'),
    'self_attn.o_norm.weight': ('self_attn', 'o_norm', 'weight'),
    **{f'self_attn.{conv}.weight': ('self_attn', conv, 'weight')
       for conv in ('q_conv1d', 'k_conv1d', 'v_conv1d')},
    **{f'self_attn.{projection}.weight': ('self_attn', projection, 'kernel')
       for projection in ('f_a_proj', 'f_b_proj', 'b_proj', 'g_a_proj', 'g_b_proj')},
}
"""Kimi Delta Attention's tensors below its layer, beside the shared q, k and v
projections: the decay, its bias, the output norm, the short convolutions and
the gate projections, which Kimi Linear, Kimi K3 and GLM-5 Next hold alike."""
_LINEAR_PROJECTIONS = ('in_proj_qkv', 'in_proj_z', 'in_proj_b', 'in_proj_a',
                       'in_proj_qkvz', 'in_proj_ba', 'out_proj')
_LINEAR_LEAVES: frozenset[tuple[str, ...]] = frozenset(
    (('conv1d', 'weight'), ('norm', 'weight'), ('A_log',), ('dt_bias',)))
# DeepSeek V4's attention leaves, nested as its modules are: the layer holds
# the query LoRA, the shared key/value head, the grouped output projection
# and the sinks (modeling_deepseek_v4.py:777-786); a compressor its two
# projections, position bias and entry norm (:379-382); the indexer those
# and its query projection (:490-496); and the indexer's scorer the head
# weights (:446-450). mHC's mixing tensors keep the reference's layout, so
# they are leaves of their own rather than kernels.
_V4_PROJECTIONS = ('q_a_proj', 'q_b_proj', 'kv_proj', 'gate_proj', 'o_a_proj',
                   'o_b_proj', 'weights_proj')
_V4_NORMS = ('q_a_norm', 'kv_norm')
_V4_MODULES = ('compressor', 'indexer', 'scorer')
_V4_TENSORS = ('sinks', 'position_bias')
_V4_HC = ('fn', 'base', 'scale')
_V4_HEAD = ('hc_fn', 'hc_base', 'hc_scale')
# The router state a training step moves (V4.1's image-span bias too), beside
# the frozen table a hash router selects by; none is a parameter, so each
# lands where `Router` keeps it (modeling_deepseek_v4.py:1033, :1062).
_MOE_STATE = ('e_score_correction_bias', 'media_bias', 'tid2eid')


# The decoder's tensors outside its layers, read one way on load and the
# other on export (`TRUNK_ROUTES`).
_TRUNK: Mapping[str, tuple[str, ...]] = {
    'model.norm.weight': ('norm', 'scale'), 'model.norm.bias': ('norm', 'bias'),
    'model.embed_tokens.weight': ('embed_tokens', 'embedding'),
    'model.embed_positions.weight': ('embed_positions', 'embedding'),
    'model.embedding_layernorm.weight': ('embedding_layernorm', 'scale'),
    'model.embedding_layernorm.bias': ('embedding_layernorm', 'bias'),
    'model.embed_tokens_per_layer.weight': ('embed_tokens_per_layer', 'embedding'),
    'model.per_layer_model_projection.weight': ('per_layer_model_projection', 'kernel'),
    'model.per_layer_projection_norm.weight': ('per_layer_projection_norm', 'scale'),
}


def dense_modules(layers: int) -> tuple[str, ...]:
    """The modules of the HF dense decoder schema this codec maps, by name: the
    trunk's (`_TRUNK`), the head, and in each of `layers` layers the attention and
    MLP projections, the head norms and the block's norms. A dense HF decoder's
    state dict holds these modules' tensors."""
    block = (*(f'{module}.{part}' for module, parts in _PROJECTIONS.items() for part in parts),
             *(f'self_attn.{norm}' for norm in _HEAD_NORMS), *_PRE_NORMS)
    return (*dict.fromkeys(name.rsplit('.', 1)[0] for name in _TRUNK), 'lm_head',
            *(f'model.layers.{layer}.{name}' for layer in range(layers) for name in block))
# Gemma 4's per-layer residual. Gate and projection are kernels, the post
# norm is a scale. The values norm carries no weight, so it maps nothing.
_PER_LAYER_INPUTS = {'per_layer_input_gate': 'kernel', 'per_layer_projection': 'kernel',
                     'post_per_layer_input_norm': 'scale'}


MOE_NAMES: Renames = (('block_sparse_moe', 'mlp'), ('w1', 'gate_proj'), ('w2', 'down_proj'),
                      ('w3', 'up_proj'))
"""Mixtral's MoE block and its experts' projections, which Kimi and MiniMax keep, onto the shared names."""
GPT_TRUNK: Renames = (
    ('transformer.wte', 'model.embed_tokens'), ('transformer.wpe', 'model.embed_positions'),
    ('transformer.ln_f', 'model.norm'), ('transformer.h', 'model.layers'),
    ('ln_1', 'input_layernorm'), ('ln_2', 'post_attention_layernorm'))
"""GPT-2's embeddings, final norm, layers and block norms, which GPT-Neo, GPT-J and GPTBigCode keep."""
GPT_MLP: Renames = (('mlp.c_fc', 'mlp.up_proj'), ('mlp.c_proj', 'mlp.down_proj'))
"""GPT-2's MLP, which GPT-Neo, GPTBigCode and StarCoder2 keep."""
MEGATRON_MLP: Renames = (('mlp.dense_h_to_4h', 'mlp.up_proj'), ('mlp.dense_4h_to_h', 'mlp.down_proj'))
"""Megatron's MLP, as BLOOM, Falcon and GPT-NeoX name it."""
MEGATRON_NAMES: Renames = (
    ('transformer.word_embeddings', 'model.embed_tokens'), ('transformer.ln_f', 'model.norm'),
    ('transformer.h', 'model.layers'), ('self_attention.dense', 'self_attn.o_proj'), *MEGATRON_MLP)
"""Megatron's trunk, attention output and MLP, as BLOOM and Falcon keep them."""


def own_routes(leaves: Leaves, *, layer: bool = True, when: Condition | None = None) -> tuple[Route, ...]:
    """A family's own tensors (`leaves`, by their names past `model.layers.N.` where `layer`, else whole)
    as routes onto their paths under `params`, a layer's in its own (`layers_N`)."""
    if not layer:
        return tuple(Route(name, 'params/' + '/'.join(path), when=when) for name, path in leaves.items())
    return tuple(in_layer(name, '/'.join(path), when=when) for name, path in leaves.items())


def spelled(renames: Renames, *, leaves: Leaves | None = None, layer_leaves: Leaves | None = None,
            routes: Routes | None = None) -> Routes:
    """The routes of a family whose names differ from the shared ones by `renames` and that holds
    tensors the shared table has no place for: `leaves` by their whole name, `layer_leaves` by their name
    below `model.layers.N.`, each spelled after the renames; any other through `routes` (the shared
    decoder's, `DECODER_ROUTES`, by default)."""
    return Spelled(renames, Table(*own_routes(leaves or {}, layer=False), *own_routes(layer_leaves or {}),
                                  DECODER_ROUTES if routes is None else routes))


def declared_depths(field: str = 'num_nextn_predict_layers') -> Condition:
    """A route's `depth` slot held to one of the depths the record declares in `field`, a model building
    no others."""
    def declared(config: Config, slots: Mapping[str, str]) -> bool:
        return int(slots.get('depth', '0')) < _records.integer(config.get(field) or 0, field)
    return declared


def prediction_routes(stored: str, prefix: str, own: Leaves, block: Routes, *,
                      block_stored: str | None = None, slots: Mapping[str, Slot] | None = None,
                      when: Condition | None = None,
                      base: str = 'model.layers.0.') -> Table:
    """A prediction depth's (or drafting stage's) tensors, its leaves under the variables'
    `{prefix}_{depth}`: its own (`own`, by their names past `stored`, a template holding its `depth`,
    `model.layers.{depth}.`, or none for a single one, `mtp.`), and its block's under `block_stored`
    (`stored` where None), which `block` names as the trunk's layer 0's (`base`, `Rebased`); held where
    `when` holds (`declared_depths`)."""
    held = MappingProxyType(dict(slots or {}))
    under = stored if block_stored is None else block_stored
    depth = '{depth}' if '{depth}' in under else '0'
    return Table(
        *(Route(stored + name, f'params/{prefix}_{depth}/' + '/'.join(path), held, when)
          for name, path in own.items()),
        Rebased(under, f'{prefix}_{depth}/block', block, held, when, base=base))


PREDICTION_INPUTS: Mapping[str, tuple[str, ...]] = {
    'enorm.weight': ('enorm', 'scale'), 'hnorm.weight': ('hnorm', 'scale'),
    'eh_proj.weight': ('eh_proj', 'kernel')}
"""A prediction depth's normed inputs and their fused projection, by the
tensor names DeepSeek-V3 and Nemotron-H's releases share."""
PREDICTION_LEAVES: Mapping[str, tuple[str, ...]] = {
    **PREDICTION_INPUTS, 'shared_head.norm.weight': ('final_norm', 'scale')}
"""A DeepSeek-V3 prediction depth's own leaves, by its tensor names after
`model.layers.{num_layers + d}.` (`layer_depth_routes`)."""
PREDICTION_STEP_END: Mapping[str, tuple[str, ...]] = {'final_layernorm.weight': ('final_norm', 'scale')}
"""A prediction depth's output norm where its release names it `final_layernorm` (Nemotron-H's last
block of a step, HY-3's depth), the leaf DeepSeek-V3's `shared_head.norm` fills."""


def _trunk_layers(config: Config) -> int:
    return _records.integer(config['num_layers'], 'num_layers')


def _depths(config: Config) -> int:
    return _records.integer(config.get('num_nextn_predict_layers') or 0, 'num_nextn_predict_layers')


DEPTH = after(_trunk_layers)
"""A prediction depth stored as the layer past the trunk's, DeepSeek-V3's `model.layers.{num_layers + d}`."""


def prediction_copies(stored: str, slots: Mapping[str, Slot] | None = None,
                      count: Callable[[Config], int] = _depths, *,
                      written: bool = True, declared: bool = True) -> tuple[Routes, ...]:
    """A declared prediction depth's copies of the trunk's table and head, by their names past `stored`
    (`embed_tokens.weight`, `shared_head.head.weight`), which a load checks against the trunk's leaf and,
    where the release stores them (`written`), an export writes from it: a tied trunk keeps the head in
    the embedding, which stores the same [vocab, features] the copy does, an untied one the head's own
    kernel. A copy of a depth the record does not declare is no tensor of it, but where the depths are
    read apart (`declared` False: a type verified from parts reads a released depth's copies as the
    trunk's, leaving the depth itself unread)."""
    held = MappingProxyType(dict(slots or {}))
    within = declared_depths() if declared else None
    routes = (Route(stored + 'embed_tokens.weight', 'params/embed_tokens/embedding', held, within),
              Route(stored + 'shared_head.head.weight', 'params/embed_tokens/embedding', held,
                    both(within, _tied)),
              Route(stored + 'shared_head.head.weight', 'params/lm_head/kernel', held,
                    both(within, _untied)))
    return tuple(Copy(route, 'depth', count) for route in routes) if written else routes


def layer_depth(name: str, config: Mapping[str, object]) -> int | None:
    """The prediction depth of `name` in DeepSeek-V3's layout, the `d` of `model.layers.{num_layers +
    d}.*`, or None for the trunk's (`layer_depth_routes`)."""
    parts = name.split('.')
    trunk = _records.integer(config['num_layers'], 'num_layers')
    if len(parts) >= 4 and parts[:2] == ['model', 'layers'] and parts[2].isdigit() and int(parts[2]) >= trunk:
        return int(parts[2]) - trunk
    return None


def layer_depth_routes(trunk: Routes, *, copies: bool = True) -> Table:
    """The routes of DeepSeek-V3's layout, which GLM's MoE releases share: prediction depth d at
    `model.layers.{num_layers + d}.*`, its own leaves (`PREDICTION_LEAVES`), a block named as a trunk
    layer's, and copies of the trunk's embedding and head (`prediction_copies`), which a release that
    holds none (`copies` False, GLM-5 Next's) reads where present and never writes; any other name is
    the trunk's, `trunk`'s."""
    stored, slots = 'model.layers.{depth}.', {'depth': DEPTH}
    return Table(*prediction_copies(stored, slots, written=copies),
                 prediction_routes(stored, 'mtp', PREDICTION_LEAVES, trunk, slots=slots,
                                   when=declared_depths()),
                 trunk)


def _tied(config: Config, slots: Mapping[str, str]) -> bool:
    return bool(config['tie_embeddings'])


def _untied(config: Config, slots: Mapping[str, str]) -> bool:
    return not config['tie_embeddings']


def in_trunk(config: Config, slots: Mapping[str, str]) -> bool:
    """Whether a route's `layer` is one of the trunk's (a prediction depth stored past them is not); a
    record that states no depth (a block's own, read alone) bounds none."""
    return 'num_layers' not in config or int(slots['layer']) < _trunk_layers(config)


def layer_type(config: Config, layer: str) -> str:
    """The kind of layer `layer` in the record (`layer_types`), full attention where it states none."""
    types = config.get('layer_types')
    return 'full_attention' if types is None else _records.strings(types, 'layer_types')[int(layer)]


def both(*conditions: Condition | None) -> Condition:
    """A condition holding where each of `conditions` holds (None always does)."""
    held = tuple(condition for condition in conditions if condition is not None)
    return lambda config, slots: all(condition(config, slots) for condition in held)


def in_layer(stored: str, leaf: str | None, slots: Mapping[str, Slot] | None = None,
             when: Condition | None = None) -> Route:
    """A route below a trunk layer: `stored` past `model.layers.{layer}.`, `leaf` past its parameters'
    `layers_{layer}` (None for a tensor that fills no leaf)."""
    return Route('model.layers.{layer}.' + stored, None if leaf is None else 'params/layers_{layer}/' + leaf,
                 MappingProxyType(dict(slots or {})), both(in_trunk, when))


def linear_routes(stored: str, leaf: str, slots: Mapping[str, Slot] | None = None,
                  when: Condition | None = None) -> tuple[Route, Route]:
    """A layer's linear maps: torch's `weight` the Dense `kernel` (its two axes swapped, `stored_order`),
    its `bias` the bias."""
    return (in_layer(stored + '.weight', leaf + '/kernel', slots, when),
            in_layer(stored + '.bias', leaf + '/bias', slots, when))


def _hyper(config: Config, slots: Mapping[str, str]) -> bool:
    return config.get('hyper_connections') is not None


def _routed_rows(config: Config, slots: Mapping[str, str]) -> bool:
    """Whether the decoder's mHC sites are SenseNova-Loop's routers (`MHCRouter`), which mix the streams
    as their mix stands (`HyperConnections.hc_mix_transposed`) and store a weight and a bias alone."""
    streams = config.get('hyper_connections')
    return isinstance(streams, Mapping) and bool(streams.get('hc_mix_transposed'))


def _mixed_columns(config: Config, slots: Mapping[str, str]) -> bool:
    return not _routed_rows(config, slots)


def _linear_layer(config: Config, slots: Mapping[str, str]) -> bool:
    return layer_type(config, slots['layer']) == 'linear_attention'


def _sandwich(config: Config, slots: Mapping[str, str]) -> bool:
    return bool(config.get('sandwich_norms'))


def _plain(config: Config, slots: Mapping[str, str]) -> bool:
    return not config.get('sandwich_norms')


V4_NEST = nested(*_V4_MODULES)
"""DeepSeek V4's nested attention modules: a compressor under the layer, an indexer under a compressor
and a scorer under the indexer, each holding projections and norms of the same names
(modeling_deepseek_v4.py:379-382, :446-450, :490-496)."""


TRUNK_ROUTES = Table(
    *(Route(name, 'params/' + '/'.join(path)) for name, path in _TRUNK.items()),
    Route('model.hc_head.{part}', 'params/hc_head/{part}', MappingProxyType({'part': one_of(*_V4_HEAD)})),
    # A tied checkpoint's head is the embedding's copy: no leaf of its own (`DecoderFamily.source_path`).
    Route('lm_head.weight', None, when=_tied),
    Route('lm_head.weight', 'params/lm_head/kernel', when=_untied),
    Route('lm_head.bias', 'params/head_bias'),
    # The router state a training step moves, not a parameter: it lands where `Router` keeps it.
    Route('model.layers.{layer}.mlp.gate.{state}', 'moe/layers_{layer}/mlp/gate/{state}',
          MappingProxyType({'state': one_of(*_MOE_STATE)}), in_trunk),
)
"""The decoder's tensors outside its layers, and its routers' state."""


DELTA_NET_ROUTES = (
    in_layer('linear_attn.{projection}.weight', 'self_attn/{projection}/kernel',
             {'projection': one_of(*_LINEAR_PROJECTIONS)}, _linear_layer),
    *(in_layer('linear_attn.' + '.'.join(leaf), 'self_attn/' + '/'.join(leaf), when=_linear_layer)
      for leaf in sorted(_LINEAR_LEAVES)),
)
"""Qwen3.5's delta net, the block's mixer on a linear layer, under its own names, landing where self_attn
does. A hyper-connected layer's Kimi Delta Attention holds leaves of the same names under self_attn's, which
the shared table writes; a family whose hyper-connected layers hold a delta net instead (Qwen4-Exp) names
these first."""


LAYER_ROUTES = Table(
    # V4's stream mappings and its hyper-connected layers' attention leaves.
    in_layer('hc_{site}_{part}', '{site}_hc/{part}', {'site': one_of('attn', 'ffn'), 'part': one_of(*_V4_HC)},
             _hyper),
    *(in_layer(name, '/'.join(path), when=_hyper) for name, path in KDA_LEAVES.items()),
    in_layer('self_attn.indexer.{part}', 'self_attn/indexer/{part}',
             {'part': one_of('index_kpool_compress_ape', 'index_kpool_compress_gate')}, _hyper),
    # torch Linear holds [out, in]; Dense keeps [in, out].
    *(route for module, projections in _PROJECTIONS.items()
      for route in linear_routes(module + '.{projection}', module + '/{projection}',
                                 {'projection': one_of(*projections)})),
    in_layer('self_attn.{norm}.weight', 'self_attn/{norm}/scale', {'norm': one_of(*_HEAD_NORMS)}),
    *linear_routes('self_attn.{projection}', 'self_attn/{projection}',
                   {'projection': one_of(*_MLA_PROJECTIONS)}),
    in_layer('self_attn.{norm}.weight', 'self_attn/{norm}/scale', {'norm': one_of(*_MLA_NORMS)}),
    # The sparse selector's own tensors.
    in_layer('self_attn.indexer.{projection}.weight', 'self_attn/indexer/{projection}/kernel',
             {'projection': one_of('wq_b', 'wk', 'weights_proj')}),
    in_layer('self_attn.indexer.k_norm.weight', 'self_attn/indexer/k_norm/scale'),
    in_layer('self_attn.indexer.k_norm.bias', 'self_attn/indexer/k_norm/bias'),
    # DeepSeek V4's attention leaves, nested as its modules are (`V4_NEST`).
    in_layer('self_attn.{nest}{tensor}', 'self_attn/{nest}{tensor}',
             {'nest': V4_NEST, 'tensor': one_of(*_V4_TENSORS)}),
    in_layer('self_attn.{nest}{projection}.weight', 'self_attn/{nest}{projection}/kernel',
             {'nest': V4_NEST, 'projection': one_of(*_V4_PROJECTIONS)}),
    in_layer('self_attn.{nest}{norm}.weight', 'self_attn/{nest}{norm}/scale',
             {'nest': V4_NEST, 'norm': one_of(*_V4_NORMS)}),
    # mHC's residual mapping around each sublayer, in the reference's own layout
    # (modeling_deepseek_v4.py:902-913).
    in_layer('{module}.{part}', '{module}/{part}',
             {'module': one_of('attn_hc', 'ffn_hc'), 'part': one_of(*_V4_HC)}, when=_mixed_columns),
    # SenseNova-Loop's routers around each sublayer, a weight and a bias, under the streams' own range
    # (modeling_sensenova_loop.py:86-102, 370-371).
    *(route for theirs, ours in (('mhc_attn', 'attn_hc'), ('mhc_ffn', 'ffn_hc'))
      for route in (in_layer(f'{theirs}.weight', f'{ours}/fn', when=_routed_rows),
                    in_layer(f'{theirs}.bias', f'{ours}/base', when=_routed_rows))),
    # One tensor an expert, stacked by `_stack_experts`; the dense shared experts beside them, one MLP
    # however many the config counts.
    in_layer('mlp.experts.{expert}.{projection}.weight', 'mlp/experts/{expert}/{projection}/kernel',
             {'projection': one_of(*MOE_SHARED)}),
    in_layer('mlp.shared_experts.{projection}.weight', 'mlp/shared_experts/{projection}/kernel',
             {'projection': one_of(*MOE_SHARED)}),
    # The shared expert's scalar gate (`Mixture.shared_gate`).
    in_layer('mlp.shared_expert_gate.weight', 'mlp/shared_expert_gate/kernel'),
    # Qwen3.5's delta net, the block's mixer, lands where self_attn does.
    *DELTA_NET_ROUTES,
    *(in_layer(f'{module}.weight', f'{module}/{leaf}') for module, leaf in _PER_LAYER_INPUTS.items()),
    *(route for theirs, ours in _PRE_NORMS.items()
      for route in (in_layer(f'{theirs}.weight', f'{ours}/scale', when=_plain),
                    in_layer(f'{theirs}.bias', f'{ours}/bias', when=_plain))),
    *(route for theirs, ours in SANDWICH_NORMS.items()
      for route in (in_layer(f'{theirs}.weight', f'{ours}/scale', when=_sandwich),
                    in_layer(f'{theirs}.bias', f'{ours}/bias', when=_sandwich))),
)
"""A decoder layer's tensors, by the names every family's table reads (`DECODER_ROUTES`)."""


DECODER_ROUTES = Table(TRUNK_ROUTES, LAYER_ROUTES)
"""The shared decoder's tensor names, both ways: the HF dense decoder schema and the tensors any family
holds beside it under the same names (MLA's, DeepSeek V4's, Qwen3.5's delta net, the routed experts), so
a tensor that is present maps, whatever the family. The first name is the collection: `params` for a
weight, `moe` for a router's balancing state, which a training step moves."""


DEEPSEEK_ROUTES = layer_depth_routes(DECODER_ROUTES)
"""DeepSeek-V3's names (`layer_depth_routes` over the shared decoder's), which V2, V3.2 and GLM's MoE
releases share."""


def model_record(model: CausalTransformer) -> Mapping[str, object]:
    """The record a family's routes read an export's conditions from, as a load reads them from the
    translated config (`DecoderFields`): the model's own fields, its layer kinds resolved
    (`per_layer_types`)."""
    record = {declared.name: getattr(model, declared.name) for declared in dataclasses.fields(model)
              if declared.name not in ('parent', 'name')}
    record.update(layer_types=model.per_layer_types, head_dim=model.features_per_head,
                  num_kv_heads=model.kv_heads)
    return record


def _native_names(family: "DecoderFamily", record: Mapping[str, object], path: tuple[str, ...], leaf
                  ) -> str | tuple[str, ...] | None:
    """A packed leaf has one name. Otherwise resolve every expert or table shard in order."""
    name = family.tensor_name(path, record)
    if (name is not None or len(path) < 3 or path[-3] not in SLICED
            or path[-1] not in ('kernel', 'embedding') or np.ndim(leaf) == 0):
        return name
    names = []
    for index in range(np.shape(leaf)[0]):
        name = family.tensor_name(expert_path(path, index), record)
        if name is None:
            return None
        names.append(name)
    return tuple(names)


def _export_tree(variables: Mapping[str, object]) -> Mapping[str, object]:
    tree = unboxed(variables)
    if 'params' not in tree:
        return {'params': tree}
    if not isinstance(tree['params'], Mapping):
        raise ValueError('params must contain the decoder parameter tree')
    return tree


def _export_leaves(tree) -> Mapping[tuple[str, ...], object]:
    return {(collection, *path): value for collection, held in tree.items()
            if collection != 'cache' and isinstance(held, Mapping)
            for path, value in flatten_dict(dict(held)).items()}


def _named(family: "DecoderFamily", record: Mapping[str, object], variables: Mapping[str, object]):
    """The export's tree, its leaves and each leaf's source name or names (`_native_names`), resolved once
    for every reader of them (`unrouted`, `decoder_tensors`)."""
    tree = _export_tree(variables)
    leaves = _export_leaves(tree)
    return tree, leaves, {path: _native_names(family, record, path, leaf) for path, leaf in leaves.items()}


def _unwritable(family: "DecoderFamily", names: Mapping[tuple[str, ...], object]) -> str | None:
    """What `family`'s layout cannot hold of a decoder whose leaves `names` names (`_named`): its parameters
    and router state with no source name, other collections derived; None where it holds them all."""
    missing = ['/'.join(path) for path, name in names.items()
               if name is None and path[0] in ('params', 'moe')]
    return f"{', '.join(missing)} has no tensor in the {family.export_model_type} layout" if missing else None


def unrouted(family: "DecoderFamily", model: CausalTransformer,
             variables: Mapping[str, object]) -> str | None:
    """What `family`'s layout cannot hold of `model`'s `variables` (`_unwritable`), None where every
    parameter and router state has a source name: the one answer `decoder_tensors` refuses on and a
    decoder's layout reads (`layouts.source_layout`)."""
    return _unwritable(family, _named(family, model_record(model), variables)[2])


def decoder_tensors(family: "DecoderFamily", model: CausalTransformer, variables: Mapping[str, object],
                    config: Mapping[str, object]) -> LazyTensors:
    """Write every leaf under the name `family`'s routes give it (`DecoderFamily.tensor_name`), and each
    tensor its release stores again beside the leaf it copies (`Routes.copies`), refusing a leaf no
    route writes (`unrouted`).

    Each is bound by `leaf_layouts`, and the family's `packed` tensors are built from their parts.
    Gemma 4's layer scalars are read from the collection `model.layer_scalar` names.
    """
    record = model_record(model)
    tree, leaves, names = _named(family, record, variables)
    if (missing := _unwritable(family, names)) is not None:
        raise ExportRefused(missing)
    layouts = leaf_layouts(leaves, names.__getitem__, family.folded)
    for name, path in family.routes.copies(record):
        if name not in layouts and path in leaves:
            layouts[name] = leaf_layouts({path: leaves[path]}, lambda _, name=name: name)[name]
    derived = {} if family.derived is None else dict(family.derived(record))
    # A packed tensor's geometry is the model's, read as a translated config spells it.
    geometry = {'num_heads': model.num_heads, 'num_kv_heads': model.kv_heads,
                'head_dim': model.features_per_head, 'value_head_dim': model.value_head_dim}
    packed = family.packed if family.packs(config) else ()
    tensors = layout_tensors(packed_layouts(layouts, packed, geometry), tree, model.layer_scalar, derived)
    rows = family.head_rows
    if rows is None:
        return tensors
    return LazyTensors(tensors.specs, lambda name: rows.write(name, tensors[name], record))


def leaf_layouts(leaves: Mapping[tuple[str, ...], object],
                 names: Callable[[tuple[str, ...]], str | tuple[str, ...] | None],
                 folded: Collection[str] = ()) -> dict[str, WeightLayout]:
    """Bind each leaf, by its path collection first, to the source tensor `names` gives it.

    A leaf is stored as the load oriented it (`stored_order`), a matrix
    kernel's two axes swapped, and one whose path ends in a `folded` suffix
    (`DecoderFamily.folded`) as a matrix, its leading axes folded into the
    rows. None writes nothing, as for the tied head. A
    tuple names one source tensor per expert of a stacked leaf, in expert
    order: the slices the load stacked (`expert_slot`).
    """
    layouts: dict[str, WeightLayout] = {}
    for path, value in leaves.items():
        named = names(path)
        if named is None:
            continue
        if not isinstance(value, (jax.Array, np.ndarray, HostArray)):
            raise TypeError(f"{'.'.join(path)} is a {type(value).__name__}, not an array")
        if isinstance(named, str):
            slices, shape = [(named, None)], value.shape
        elif value.shape[:1] == (len(named),):
            slices, shape = [(name, expert) for expert, name in enumerate(named)], value.shape[1:]
        else:
            raise ValueError(f"{'.'.join(path)} holds {value.shape}, not one slice for each of "
                             f"{len(named)} named experts")
        # A tree built natively stores each leaf as it is shaped, but where its release folds it.
        fold = len(shape) > 2 and '/'.join(path).endswith(tuple(folded))
        order = stored_order(path, 2 if fold else len(shape), len(shape))
        stored: tuple[int, ...] = shape if order is None else tuple(shape[axis] for axis in order)
        if fold:
            stored = (math.prod(stored[:-1]), *stored[-1:])
        for target, expert in slices:
            if target in layouts:
                raise ValueError(f"{'.'.join(path)} and {layouts[target].paths[0]} both write {target}")
            layouts[target] = WeightLayout(target, (path,), stored, order, expert_index=expert)
    return layouts


def packed_layouts(layouts: Mapping[str, WeightLayout], packed: Sequence["Packed"],
                   config: Mapping[str, object] | None = None) -> dict[str, WeightLayout]:
    """`layouts` with each `packed` source tensor built from its parts' layouts (`Packed.layout`),
    in the place of its first part, the rest as they are: what an export writes, whether its parts'
    leaves are a decoder's tree or tensors held in memory. A part whose record's other parts nothing
    writes, or a packed tensor written beside its parts, is refused."""
    source: dict[str, WeightLayout] = {}
    for name, layout in layouts.items():
        found = packed_part(packed, name)
        if found is None:
            source[name] = layout
            continue
        packing, part = found
        stem = name.removesuffix(part)
        missing = [stem + other for other in packing.parts if stem + other not in layouts]
        if missing:
            raise ValueError(f'{stem}{packing.name} packs {name} with {missing}, which nothing writes')
        if stem + packing.name in layouts and packing.name not in packing.parts:
            raise ValueError(f'{stem}{packing.name} is written both whole and as its parts {packing.parts}')
        if part == packing.parts[0]:
            source[stem + packing.name] = packing.layout(
                stem + packing.name, [layouts[stem + other] for other in packing.parts], config)
    return source


def packed_part(packed: Sequence["Packed"], name: str) -> tuple["Packed", str] | None:
    """The `packed` record one of whose parts the tensor `name` is, and that part's suffix."""
    return next(((packing, part) for packing in packed for part in packing.parts if name.endswith(part)),
                None)


def packing_of(packed: Sequence["Packed"], name: str) -> "Packed | None":
    """The `packed` record the source tensor `name` is, if any."""
    return next((packing for packing in packed if name.endswith(packing.name)), None)


def bound_tensors(layouts: Sequence[WeightLayout], variables: Mapping[str, object],
                  retained: Mapping[str, Stored]) -> LazyTensors:
    """Write a loaded source through its bindings, including the collection of its first layer scalar."""
    scalar = next((layout.paths[0][1:] for layout in layouts if layout.paths[0][-1] == "layer_scalar"), None)
    mode = layer_scalar_mode(variables, scalar) if scalar is not None else None
    return layout_tensors({layout.name: layout for layout in layouts}, variables, mode, retained)


def layout_tensors(layouts: Mapping[str, WeightLayout], variables: Mapping[str, object],
                    scalar_mode: str | None = None,
                    retained: Mapping[str, Stored] | None = None) -> LazyTensors:
    """The layouts' tensors and `retained` beside them, each built when it is
    read, so a sharded writer holds one shard of the export, not all of it."""
    kept = retained or {}
    specs = {**tensor_specs(kept),
             **{name: jax.ShapeDtypeStruct(layout.shape, layout.stored_dtype(variables, scalar_mode))
                for name, layout in layouts.items()}}
    return LazyTensors(specs, lambda name: (
        layouts[name].export(variables, scalar_mode) if name in layouts else np.asarray(kept[name])))


@dataclass(frozen=True)
class Packed:
    """One source tensor that holds several the path map reads: `parts`,
    concatenated on `axis`, then permuted by `transpose`.

    Each name is a suffix after the stem a tensor and its parts share. A load
    splits the tensor into views of its parts (`DecoderFamily.readings`)
    and an export packs their leaves back (`layout`), so the one entry is
    both directions. With `chunks` the tensor is that many equal runs on
    `axis`, each holding its share of every part in turn, as a checkpoint
    pre-sharded for as many tensor-parallel ranks stores them; each part is
    its shares in run order.
    """

    name: str
    parts: tuple[str, ...]
    axis: int = -1
    transpose: tuple[int, ...] | None = None
    widths: Callable[[Mapping[str, object]], tuple[int, ...]] | None = None
    """Config-derived unequal part widths, as in Phi-3's grouped-query qkv;
    with `chunks`, one run's."""
    chunks: Callable[[Mapping[str, object]], int] | None = None
    """Config-derived count of the runs the parts are interleaved in, as in
    MiMo-V2.6's fused qkv, pre-sharded over its key heads."""
    owner: Callable[[str, Mapping[str, object]], Mapping[str, object]] | None = None
    """The geometry `widths` and `chunks` read for the tensor of a name: the model's, or the layer's that
    holds it where its own differs (a MiMo-V2 prediction layer's kind). None reads the model's."""

    def _geometry(self, name: str, config: Mapping[str, object] | None) -> Mapping[str, object] | None:
        """The config `widths` and `chunks` read for tensor `name` (`owner`)."""
        return config if self.owner is None or config is None else self.owner(name, config)

    @property
    def viewed(self) -> bool:
        """Whether `split` gives views of the source tensor, which a lazy read keeps unread: every
        record but one whose parts are interleaved in runs (`chunks`), which it copies."""
        return self.chunks is None

    def split(self, name: str, tensor: Stored,
              config: Mapping[str, object] | None = None) -> dict[str, Stored]:
        """The parts of the source tensor `name`, as views of it, or copies
        where they are interleaved in runs."""
        stem = name.removesuffix(self.name)
        stored = tensor if self.transpose is None else tensor.transpose(self.transpose)
        if (self.widths is not None or self.chunks is not None) and config is None:
            raise ValueError(f'{name} needs translated geometry to split its projections')
        config = self._geometry(name, config)
        axis = self.axis % stored.ndim
        runs = 1 if self.chunks is None or config is None else self.chunks(config)
        if runs < 1 or stored.shape[axis] % runs:
            raise ValueError(f'{name} has shape {stored.shape}, which {runs} equal runs do not divide')
        run = stored.reshape(*stored.shape[:axis], runs, stored.shape[axis] // runs, *stored.shape[axis + 1:])
        sections: int | np.ndarray = len(self.parts)
        if self.widths is not None and config is not None:
            widths = self.widths(config)
            if len(widths) != len(self.parts) or min(widths) < 1 or sum(widths) != run.shape[axis + 1]:
                raise ValueError(f'{name} has shape {stored.shape}, incompatible with part widths {widths} '
                                 f'in {runs} runs')
            sections = np.cumsum(widths[:-1])
        pieces = np.split(run, sections, axis=axis + 1)
        return {stem + part: piece.reshape(*stored.shape[:axis], -1, *stored.shape[axis + 1:])
                for part, piece in zip(self.parts, pieces, strict=True)}

    def layout(self, name: str, parts: Sequence[WeightLayout],
               config: Mapping[str, object] | None = None) -> WeightLayout:
        """The layout of the source tensor `name`, from each part's one-leaf layout."""
        ndim = len(parts[0].shape)
        # A part's axis k is its leaf's axis order[k].
        order = parts[0].transpose or tuple(range(ndim))
        axis = self.axis % ndim
        shape = [*parts[0].shape]
        shape[axis] = sum(part.shape[axis] for part in parts)
        back = tuple(range(ndim)) if self.transpose is None else tuple(
            int(k) for k in np.argsort(self.transpose))
        transpose = tuple(order[k] for k in back)
        if self.chunks is not None and config is None:
            raise ValueError(f'{name} needs translated geometry to interleave its projections')
        config = self._geometry(name, config)
        runs = None if self.chunks is None or config is None else self.chunks(config)
        return WeightLayout(name, tuple(path for part in parts for path in part.paths),
                            tuple(shape[k] for k in back),
                            None if transpose == tuple(range(ndim)) else transpose,
                            None if len(parts) == 1 else order[axis] - ndim,
                            chunks=None if runs == 1 else runs)


def _held_twice(name: str, part: str, kept: Stored, value: Stored) -> None:
    """Refuse a second tensor for `part`, the stored tensor `name`'s, unless it is the one held.

    A fused tensor and a part stored under its own name, such as Qwen's
    `experts.gate_up_proj` beside `experts.gate_proj`, both hold that part,
    and the tree has one leaf for it, so the two must be the same tensor, of
    one dtype and equal values (of a load without its weights, equal shapes:
    `equal`); any other pair is refused, whichever the checkpoint lists
    first."""
    if kept.dtype != value.dtype or not equal(kept, value):
        raise ValueError(f"{name} holds {part} as {value.dtype}, which another of the "
                         f"checkpoint's tensors holds as a different {kept.dtype} tensor")


class Part(NamedTuple):
    """One tensor the path map reads: a stored tensor as `prepare` leaves it, or one part of a packed
    one (`Packed.split`), and the leaf it fills (`DecoderFamily.source_path`), None where the tree
    has no leaf for it."""

    name: str
    tensor: Stored
    path: tuple[str, ...] | None
    expert: int | None

    def layout(self, name: str, stored: Stored, family: "DecoderFamily", place) -> WeightLayout | None:
        """The prepared part already has the rank of its native leaf past any expert axis.
        A grouped projection keeps that rank even when the stored matrix folds its groups."""
        if self.path is None:
            return None
        order = stored_order(self.path, stored.ndim, self.tensor.ndim)
        dtype = None if jnp.issubdtype(stored.dtype, jnp.floating) else stored.dtype
        padded = stored.shape[0] if self.name.endswith(family.zero_padded) else None
        return WeightLayout(name, (place(self.path),), stored.shape, order, expert_index=self.expert,
                            dtype=dtype, padded=padded)


class Reading(NamedTuple):
    """One tensor as the path map reads it (`DecoderFamily.readings`): its parts, split by its
    `packing` or, unpacked, the one tensor itself, as `prepare` leaves them; and the tensor as the
    checkpoint stores it, which a binding rebuilds (None for a name `prepare` made). `prepare`
    reshapes only unpacked tensors (DeepSeek V4's grouped projection, Kimi's `A_log`), so a packed
    tensor's parts are its stored tensor's."""

    name: str
    stored: Stored | None
    packing: Packed | None
    parts: tuple[Part, ...]


def stored_order(path: tuple[str, ...], stored_ndim: int, leaf_ndim: int) -> tuple[int, ...] | None:
    """The axis order that writes the leaf at `path`, of `leaf_ndim` axes past any expert's, back as the
    tensor the checkpoint stores, of `stored_ndim`: a kernel stored as a matrix, a torch Linear's
    `[out, in]`, is the leaf's `[in, out]` with those two axes swapped, under any the leaf holds ahead
    of them (a grouped projection's groups, which DeepSeek V4's stored rows fold); None for any other
    leaf, and for a kernel stored with more axes, which its pack orders (`Packed.transpose`). The one
    orientation a load reads a part by (`hf_decoders.read_decoder`) and both exports write it back by
    (`Part.layout`, `leaf_layouts`)."""
    if path[-1] != 'kernel' or stored_ndim != 2:
        return None
    lead = leaf_ndim - 2
    return (*range(lead), lead + 1, lead)


SLICED = ('experts', 'shards')
"""The nodes whose digit-keyed children a load stacks on a leaf's first axis (`expert_slot`): a layer's
experts, and a table's equal row shards (Qwen4-Exp's n-gram table, `split_ngram_parts`)."""


def expert_slot(path: tuple[str, ...]) -> tuple[tuple[str, ...], int] | None:
    """The stacked leaf a per-slice `experts/K/<projection>/kernel` (or `shards/K/<table>/embedding`) path
    is a slice of, and K: a load stacks the slices in K's order on the leaf's first axis
    (`read_decoder`), and an export writes each back from its slice
    (`WeightLayout.expert_index`). None for any other path. `expert_path` is its inverse."""
    if (len(path) >= 4 and path[-4] in SLICED and path[-3].isdigit()
            and path[-1] == ('kernel' if path[-4] == 'experts' else 'embedding')):
        return (*path[:-3], path[-2], path[-1]), int(path[-3])
    return None


def expert_path(stacked: tuple[str, ...], expert: int) -> tuple[str, ...]:
    """The per-expert path whose kernel is slice `expert` of the stacked leaf at `stacked`
    (`expert_slot`'s inverse)."""
    return (*stacked[:-2], str(expert), *stacked[-2:])


def decoder_layouts(readings: Iterable[Reading], record: DecoderFields, family: "DecoderFamily", *,
                    place: Callable[[tuple[str, ...]], tuple[str, ...]] = tuple
                    ) -> tuple[tuple[WeightLayout, ...], dict[str, Stored]]:
    """Bind each stored name to its prepared leaves in the enclosing bundle. Entirely
    unused tensors stay in their source format, including unused packed depths."""
    layouts, retained = [], {}
    for name, stored, packing, parts in readings:
        if stored is None:
            continue
        if packing is None:
            layout = parts[0].layout(name, stored, family, place)
        else:
            bound = [slot for part in parts
                     if (slot := part.layout(part.name, part.tensor, family, place)) is not None]
            if bound and len(bound) != len(parts):
                raise ValueError(f"packed tensor {name!r} has no parameter path")
            layout = packing.layout(name, bound, record) if bound else None
        if layout is None:
            retained[name] = stored
        else:
            layouts.append(layout)
    return tuple(layouts), retained


def held_parts(readings: Sequence[Reading]) -> dict[str, Part]:
    """Each part `readings` hold, once: the tree's one leaf for a part a fused tensor and a tensor
    of its own both store (`_held_twice`)."""
    held: dict[str, Part] = {}
    for reading in readings:
        for part in reading.parts:
            kept = held.setdefault(part.name, part)
            if kept is not part:
                _held_twice(reading.name, part.name, kept.tensor, part.tensor)
    return held


def split_packed(tensors: Mapping[str, Stored], packed: Sequence[Packed],
                 config: Mapping[str, object] | None = None) -> dict[str, Stored]:
    """`tensors` with each one a `packed` record names split into its parts
    (`packed_readings`), the rest as they are, each part held once
    (`held_parts`): the readings of a source no decoder's path map reads."""
    return {name: part.tensor for name, part in held_parts(packed_readings(tensors, packed, config)).items()}


def packed_readings(tensors: Mapping[str, Stored], packed: Sequence[Packed],
                    config: Mapping[str, object] | None = None, *,
                    stored: Mapping[str, Stored] | None = None,
                    path: Callable[[str], tuple[str, ...] | None] | None = None) -> tuple[Reading, ...]:
    """`tensors` as a path map reads them, in their order: each one a `packed` record names split into
    its parts (`Packed.split`: views, or copies where parts interleave in runs), the rest whole, each
    part with the leaf `path` says it fills (None without one). `stored` holds the tensors as the
    checkpoint stores them where `tensors` are another's reading of them (`DecoderFamily.prepare`'s);
    by default they are."""
    def held_part(name, value):
        leaf = None if path is None else path(name)
        slot = None if leaf is None else expert_slot(leaf)
        return Part(name, value, *(slot or (leaf, None)))

    readings = []
    for name, tensor in tensors.items():
        packing = packing_of(packed, name)
        parts = {name: tensor} if packing is None else packing.split(name, tensor, config)
        readings.append(Reading(name, tensor if stored is None else stored.get(name), packing,
                                tuple(held_part(part, value) for part, value in parts.items())))
    return tuple(readings)


_QKV = ('q_proj', 'k_proj', 'v_proj')


def qkv_widths(config: Mapping[str, object]) -> tuple[int, int, int]:
    """The contiguous query, key and value row counts of a fused projection."""
    head_dim = _records.integer(config['head_dim'], 'head_dim')
    query = _records.integer(config['num_heads'], 'num_heads') * head_dim
    key = _records.integer(config['num_kv_heads'], 'num_kv_heads') * head_dim
    value = _records.integer(config['num_kv_heads'], 'num_kv_heads') * _records.integer(
        config.get('value_head_dim') or head_dim, 'value_head_dim')
    return query, key, value


def _key_runs(config: Mapping[str, object]) -> int:
    """A grouped qkv's runs: one a key head."""
    return _records.integer(config['num_kv_heads'], 'num_kv_heads')


def _key_run_widths(config: Mapping[str, object]) -> tuple[int, int, int]:
    """One run's query, key and value rows: its key head's group of query heads, then the key and
    value head."""
    head_dim = _records.integer(config['head_dim'], 'head_dim')
    return (_records.integer(config['num_heads'], 'num_heads') // _key_runs(config) * head_dim, head_dim,
            _records.integer(config.get('value_head_dim') or head_dim, 'value_head_dim'))


def grouped_qkv(name: str, owner: Callable[[str, Mapping[str, object]], Mapping[str, object]] | None = None
                ) -> tuple[Packed, Packed]:
    """The weight and bias of a fused q, k and v projection under `name`
    (`.attention.query_key_value`), stored in one run a key head, each run
    its group's query rows, then its key's and its value's. GPT-NeoX's and
    BLOOM's per-head interleave is the run of a model whose every head keys
    itself, Falcon-7B's and GPTBigCode's multi-query [q | k | v] the one run
    of one key head, and MiMo-V2.6's fused qkv the run vLLM pre-shards it in
    (`_shard_fp8_qkv_proj`), a layer's runs its own geometry where `owner` gives one (`Packed.owner`)."""
    weight, bias = (Packed(f'{name}.{leaf}', tuple(f'.self_attn.{part}.{leaf}' for part in _QKV), 0,
                           widths=_key_run_widths, chunks=_key_runs, owner=owner)
                    for leaf in ('weight', 'bias'))
    return weight, bias


# Gemma 4, Qwen3-Next and Qwen 3.5 MoE hold their routed experts as torch
# Linears, `gate_up_proj` `[E, 2 * expert, hidden]` with the gate in the first
# rows and `down_proj` `[E, hidden, expert]`, where dew stacks `[E, in, out]`.
FUSED_EXPERTS = (Packed('.experts.gate_up_proj', ('.experts.gate_proj', '.experts.up_proj'), -1, (0, 2, 1)),
                  Packed('.experts.down_proj', ('.experts.down_proj',), -1, (0, 2, 1)))


type Step = Transposed | Reversed | Split | Inverted
"""One invertible step of a `Stacked` view: each declares both of its directions, and whether its forward
one views what it is given (`views`), which a stored tensor built in place reads."""


@dataclass(frozen=True)
class Transposed:
    """A view's axes in the order `axes` (`numpy.transpose`); its inverse orders them back."""

    axes: tuple[int, ...]
    views: ClassVar[bool] = True

    def forward(self, tensor: Stored) -> Stored:
        return tensor.transpose(self.axes)

    def inverse(self, tensor: Stored) -> Stored:
        return tensor.transpose(tuple(int(axis) for axis in np.argsort(self.axes)))


@dataclass(frozen=True)
class Reversed:
    """A view's axis `axis` in reverse order, which is its own inverse."""

    axis: int
    views: ClassVar[bool] = True

    def forward(self, tensor: Stored) -> Stored:
        return tensor[(slice(None),) * self.axis + (slice(None, None, -1),)]

    def inverse(self, tensor: Stored) -> Stored:
        return self.forward(tensor)


@dataclass(frozen=True)
class Split:
    """A view's axis `axis` as two, runs of `inner` (the whole axis, under a new axis of one, where None);
    its inverse joins the two back."""

    axis: int
    inner: int | None = None
    views: ClassVar[bool] = True

    def forward(self, tensor: Stored) -> Stored:
        shape = tensor.shape
        inner = shape[self.axis] if self.inner is None else self.inner
        if inner < 1 or shape[self.axis] % inner:
            raise ValueError(f"a {shape} tensor's axis {self.axis} holds no whole runs of {inner}")
        return tensor.reshape(*shape[:self.axis], shape[self.axis] // inner, inner, *shape[self.axis + 1:])

    def inverse(self, tensor: Stored) -> Stored:
        shape = tensor.shape
        return tensor.reshape(*shape[:self.axis], shape[self.axis] * shape[self.axis + 1],
                              *shape[self.axis + 2:])


@dataclass(frozen=True)
class Inverted:
    """`step` the other way: a join of two axes as `Inverted(Split(...))`."""

    step: Step

    @property
    def views(self) -> bool:
        # Two axes joined are a view only of some strides: a join is taken as a copy.
        return not isinstance(self.step, Split) and self.step.views

    def forward(self, tensor: Stored) -> Stored:
        return self.step.inverse(tensor)

    def inverse(self, tensor: Stored) -> Stored:
        return self.step.forward(tensor)


@dataclass(frozen=True)
class Stacked:
    """Load and export the parts on a tensor's leading grid through the same ordered view.
    An empty grid denotes a single part. By default the leading axis enumerates all parts."""

    name: str
    parts: tuple[str, ...]
    view: tuple[Step, ...] = ()
    grid: tuple[int, ...] | None = None
    shape: tuple[int, ...] | None = None

    @property
    def _grid(self) -> tuple[int, ...]:
        return (len(self.parts),) if self.grid is None else self.grid

    def _check(self, shape: tuple[int, ...]) -> None:
        if self.shape is not None and shape != self.shape:
            raise ValueError(f"{self.name} stacks parts of shape {shape}, but its record states {self.shape}")

    def _placed(self, tensor: Stored) -> Stored:
        for step in self.view:
            tensor = step.forward(tensor)
        grid = self._grid
        if tensor.shape[:len(grid)] != grid or math.prod(grid) != len(self.parts):
            raise ValueError(f"{self.name} stacks {tensor.shape[:len(grid)]} tensors where its record "
                             f"stacks {grid}, {list(self.parts)}")
        self._check(tensor.shape[len(grid):])
        return tensor

    def _storage(self, tensor: Stored) -> Stored:
        tensor = tensor.reshape(*self._grid, *tensor.shape[1:])
        for step in reversed(self.view):
            tensor = step.inverse(tensor)
        return tensor

    def split(self, tensor: Stored) -> dict[str, Stored]:
        placed = self._placed(tensor)
        return {name: placed[index] for name, index in zip(self.parts, np.ndindex(*self._grid), strict=True)}

    def stored(self, parts: Sequence[jax.ShapeDtypeStruct]) -> jax.ShapeDtypeStruct:
        """Infer storage without allocating one stand-in tensor per expert."""
        if len({(part.shape, part.dtype) for part in parts}) != 1:
            raise ValueError(f"{self.name} needs a common shape and dtype for {list(self.parts)}")
        first = parts[0]
        self._check(first.shape)
        tensor = self._storage(Unread((len(parts), *first.shape), first.dtype))
        return jax.ShapeDtypeStruct(tensor.shape, first.dtype)

    def stacked(self, read: Callable[[str], np.ndarray], stored: jax.ShapeDtypeStruct) -> Stored:
        """Fill views in place so an expert bank needs only one extra part in memory."""
        if not all(step.views for step in self.view):
            return self._storage(np.stack([read(part) for part in self.parts]))
        tensor = np.empty(stored.shape, stored.dtype)
        placed = np.asarray(self._placed(tensor))
        for index, part in zip(np.ndindex(*self._grid), self.parts, strict=True):
            placed[index] = read(part)
        return tensor


@dataclass(frozen=True)
class Restacked:
    """Restore logical tensors on load and rebuild their stored layout lazily on export.
    Reserved names must belong to a stack or to a value the config supplies."""

    stacks: Callable[[Mapping[str, object]], Sequence[Stacked]]
    unstored: Callable[[Mapping[str, object]], Mapping[str, np.ndarray]]
    reserved: re.Pattern[str]

    def prepare(self, tensors: Mapping[str, Stored],
                config: Mapping[str, object] | None = None) -> dict[str, Stored]:
        """The release's tensors as its path map reads them."""
        if config is None:
            raise ValueError("a release's stacked tensors are placed by its decoder's record")
        stacks = {stack.name: stack for stack in self.stacks(config)}
        if missing := sorted(set(stacks) - set(tensors)):
            raise ValueError(f"the release holds none of {missing}, which its record stacks")
        read = (entry for name, tensor in tensors.items() for entry in (
            stacks[name].split(tensor) if name in stacks else {name: tensor}).items())
        prepared: dict[str, Stored] = {}
        for part, value in itertools.chain(read, self.unstored(config).items()):
            if part in prepared:
                raise ValueError(f"two of the release's tensors are read as {part}")
            prepared[part] = value
        return prepared

    def unprepare(self, tensors: Mapping[str, Stored],
                  config: Mapping[str, object] | None = None) -> LazyTensors:
        """The release's tensors from those `prepare` made of them, each built when it is read."""
        if config is None:
            raise ValueError("a release's stacked tensors are placed by its decoder's record")
        specs = tensor_specs(tensors)
        unstored = self.unstored(config)
        for name, value in unstored.items():
            if name not in specs or not np.array_equal(np.asarray(tensors[name]), value):
                raise ValueError(f"{name} holds {specs.get(name)}, not the value no read of the release "
                                 "reaches, which it stores none of")
        owner: dict[str, Stacked] = {}
        for stack in self.stacks(config):
            if missing := [part for part in stack.parts if part not in specs]:
                raise ValueError(f"{stack.name} stacks {missing}, which the tensors miss")
            for part in stack.parts:
                if part in owner:
                    raise ValueError(f"{owner[part].name} and {stack.name} both stack {part}")
                owner[part] = stack
        if stray := sorted(name for name in specs if name not in owner and name not in unstored
                           and self.reserved.fullmatch(name)):
            raise ValueError(f"{stray} name stacked tensors or parts absent from the release's record")
        stored: dict[str, jax.ShapeDtypeStruct] = {}
        sources: dict[str, Stacked] = {}
        for name, spec in specs.items():
            if name in unstored:
                continue
            stack = owner.get(name)
            target = name if stack is None else stack.name
            if target in stored:
                if stack is not None and sources.get(target) is stack:
                    continue
                raise ValueError(f"two of the prepared tensors write back {target}")
            if stack is not None:
                sources[target] = stack
                spec = stack.stored([specs[part] for part in stack.parts])
            stored[target] = spec

        def read(name: str) -> Stored:
            if name not in sources:
                return tensors[name]
            return sources[name].stacked(lambda part: np.asarray(tensors[part]), stored[name])
        return LazyTensors(stored, read)


class WeightPreparer(Protocol):
    """Checkpoint storage transforms, with translated geometry where layout needs it."""

    def __call__(self, tensors: Mapping[str, Stored],
                 config: Mapping[str, object] | None = None, /) -> Mapping[str, Stored]: ...


@dataclass(frozen=True)
class SourceCode:
    """A source's own modeling code, which a save writes beside the weights (`sources.code_modules`) so
    transformers opens the save with it: the `source` holding it (a Hub repo, or a local directory), the
    commit to read it at (None for a directory), and the `auto_map` its config names it by. A family's
    reference release (`DecoderFamily.release_code`), or a loaded source's own (`Pretrained.code`)."""

    source: str | Path
    revision: str | None
    auto_map: Mapping[str, str | list[str | None] | None]
    folder: str | None = None
    """The component folder within a Hub repo the code sits in beside its config, as a load selects it
    (`SourceReference.subfolder`); a directory source is that folder already."""


@dataclass(frozen=True)
class MaskedWalk:
    """How a masked diffusion release generates, its own recipe: its `solver`
    (`dew.diffusion.discrete`'s `Confident` for LLaDA2.0's reveal, `Unmask` for Dream's `origin`),
    `steps` a walk, a block's where the response is walked `block` places at a time (LLaDA2.0's
    `generate`), the time its grid runs to (`DiscreteProcess.endpoint`, Dream's `eps`), None for
    MDLM's, and the generation config's controls it reads (`reads`, Dream's `alg`, `steps`, `eps` and
    the rest), which a task built from it takes as its own and refuses no more (`audit_masked`)."""

    solver: "Unmask | Confident"
    steps: int
    block: int | None = None
    endpoint: float | None = None
    reads: frozenset[str] = frozenset()


@dataclass(frozen=True)
class HeadRows:
    """Stored tensors (by their name's `suffixes`) whose rows a release orders otherwise within each
    attention head than Dew's leaf does: each `[heads * head_dim, ...]`, a head's rows in `order`'s order
    by the record (GPT-J's interleaved rotary pairs, which the shared rotate-half arithmetic reads
    permuted). A load takes each head's rows in that order (`read`), an export puts them back (`write`):
    one declaration, both directions."""

    suffixes: tuple[str, ...]
    order: Callable[[Mapping[str, object]], np.ndarray]

    def _ordered(self, tensor: Stored, config: Mapping[str, object], order: np.ndarray) -> Stored:
        heads = _records.integer(config['num_heads'], 'num_heads')
        width = _records.integer(config['head_dim'], 'head_dim')
        return tensor.reshape(heads, width, *tensor.shape[1:])[:, order].reshape(tensor.shape)

    def read(self, name: str, tensor: Stored, config: Mapping[str, object]) -> Stored:
        return self._ordered(tensor, config, self.order(config)) if name.endswith(self.suffixes) else tensor

    def write(self, name: str, tensor: np.ndarray, config: Mapping[str, object]) -> np.ndarray:
        if not name.endswith(self.suffixes):
            return tensor
        return np.asarray(self._ordered(tensor, config, np.argsort(self.order(config))))


@dataclass(frozen=True)
class DecoderFamily:
    """Holds one family's config, tensor paths and export vocabulary.

    A dew config carries no provenance tag, so `matches` reads the fields
    the backbone would be built from and names the family whose reference
    computes them; the same fields come from a built model at export and
    from a config dict at weight translation. Entries are ordered from the
    most specific layout to the plain dense decoder, and the first match
    wins.
    """

    model_types: tuple[str, ...]
    config: ConfigLayout[CausalTransformer]
    """The family's config, both ways (`dew.interop.layouts.ConfigLayout`): the record a source config
    states (`translate_config`) and the keys a model's fields state in it (`export_fields`), read and
    written by the same parts."""
    matches: Callable[[CausalTransformer], bool]
    export_model_type: str
    architecture: str
    preserve_source_layout: bool = field(kw_only=True)
    """Bind source tensor names/config for export instead of deriving them from the model."""
    routes: Routes = DECODER_ROUTES
    """The family's tensor names, both ways (`dew.interop.layouts`): a load reads each stored tensor into
    its leaf through them (`weight_path`) and an export writes each leaf back under its name
    (`decoder_tensors`); a leaf no route writes is one the family cannot write. The shared decoder's
    (`DECODER_ROUTES`) by default."""
    prediction_depth: Callable[[str, Mapping[str, object]], int | None] = lambda name, config: None
    """The prediction depth (or DSpark stage) a source tensor belongs to, the `d` of the `mtp_{d}` or
    `dspark_{d}` its `routes` place it under, or None for the trunk's: a load keeping fewer
    depths drops the others' tensors by it before any is read (`Pretrained.load(prediction_depths=)`).
    A family whose `routes` place depths names its own; the others hold none."""
    derived: Callable[[Mapping[str, object]], Mapping[str, np.ndarray]] | None = None
    """The tensors a release stores that its record derives, by their names (Qwen4-Exp's n-gram tables'
    lookups): a load checks each against them (`prepare`) and places none, an export writes them from the
    model's record (`decoder_tensors`), one declaration both ways."""
    head_rows: HeadRows | None = None
    """Stored tensors whose rows within each head a release orders otherwise (`HeadRows`), read and written
    through the one declaration."""
    prepare: WeightPreparer = field(default=lambda tensors, _config=None: dict(tensors))
    """Storage the path map cannot read as stored that no `packed` entry
    describes: GPT-2's causal buffers, GPT-NeoX's head-interleaved qkv,
    DeepSeek V4's grouped output projection. A quantized format is undone
    before this, by `Pretrained.load`, which records what it undid for the
    export."""
    unprepare: WeightPreparer | None = None
    """`prepare`'s exact inverse, where a family declares one, both a `Restacked`'s, one declaration: the
    release's tensors, under its own names, from the tensors `prepare` made of them (Inkling 2's restacked,
    split and reversed ones). A source of the
    family binds its tensors as `prepare` made them, and a save writes them through it
    (`Pretrained.export`), so every tensor a load read is written back. Each tensor `prepare` makes is
    consumed, and one missing refused; a tensor `prepare` passed through passes through."""
    holds_extensions: bool = False
    """Whether the family's format holds the decoder extensions no other family's does
    (`layouts.unwritten_extension`): a loop's cross-pass messages and attention residuals that normalize their
    values, as Inkling 2's release stores them. A save of a source of it writes them back, where every other
    export refuses a decoder that carries them."""
    spelling: Callable[[str], str] = field(default=as_stored)
    """The name the family's encoder writes a stored tensor under, where a checkpoint may store it as
    another its `routes` read too: a bare GPT2Model leaves out GPT-2's `transformer.` (`Spelled.leading`
    of the routes' own respelling). A family that spells names otherwise, or whose `prepare` rewrites its
    tensors, binds no raw names, and a quantized source of it is written back under its own names by its
    spelling (`Pretrained.export`)."""
    packed: tuple[Packed, ...] = ()
    """Source tensors that hold several the path map reads, split on load and
    packed again on export: fused experts and GPT-2's Conv1D projections."""
    packs: Callable[[Mapping[str, object]], bool] = lambda _config: True
    """Whether an export under the written config packs them (`packed`): every
    export, but a family whose config states the layout, MiMo-V2's
    `attention_projection_layout`, packs where it says so."""
    tied_head_names: tuple[str, str] = ('lm_head.weight', 'model.embed_tokens.weight')
    """The head and the embedding a tied checkpoint stores two copies of, in
    the source's own names. A wrapper nests both under its language model."""
    zero_padded: tuple[str, ...] = ()
    """Suffixes of the 1-D source tensors a checkpoint stores longer than their
    leaf, zeros past it: Kimi K3's KDA `A_log`. `prepare` checks and
    trims the tail; export writes the zeros back (`WeightLayout.padded`)."""
    folded: tuple[str, ...] = ()
    """Suffixes of the leaves of more than two axes a release stores as a matrix, the leaf's axes after
    its first swapped and the rest folded into its rows: DeepSeek V4's grouped output projection,
    `[groups, in, rank]` stored `[groups * rank, in]` (`deepseek.v4_prepare` reads it back). An export
    writes them so (`decoder_tensors`)."""
    constants: Callable[[Path, Mapping[str, object]], Mapping[str, object]] = lambda directory, record: {}
    """The `constants` entries a family derives from its source directory beside
    the tensors (`with_constants`), which no export writes back: V4.1's engram token map."""
    wrapper: Callable[[Mapping[str, object], set[str]], WrapperFields] | None = None
    """Reads a media bundle released under the family's own model_type, which
    keeps the decoder's tensors unprefixed and `wrapper_projector_names` beside them."""
    wrapper_projector_names: tuple[str, ...] = ()
    wrapper_placeholders: tuple[str, ...] = ()
    """A media bundle's config keys its towers alone read, which its language model's config leaves out
    (`hf_decoders.bundle_text_config`): Inkling 2's `image_token_id`, beside its `text_config`. Kimi K2.5's
    text decoder reads its own placeholder ids (its `embedding_zero_ids`), so they stay."""
    wrapper_folders: tuple[str, ...] = ()
    """Folders of a bundle that each hold a media component of its own, its config.json and its weights,
    which the release's code loads beside the model (MiMo-V2.6's `audio_tokenizer`): a load reads each
    folder's config into the source's under `<folder>/config.json` and its tensors as `<folder>/<name>`
    (`folder_config`, `folder_name`), and a save writes them back into the folder."""
    sidecars: Callable[[Mapping[str, object]], Mapping[str, str]] = lambda config: {}
    """The files beside a source's weights that hold more of the family's tensors, which its config states
    (Inkling 2's `mtp.safetensors` under its `mtp_config`), each by the prefix its tensors are read under:
    a load reads each the source holds beside its weights (`Pretrained.load`), its tensors named
    `<prefix><name>`."""
    wrapper_media_suffixes: tuple[str, ...] = ()
    """Suffixes of a bundle's decoder tensors that serve its media alone, which its language model read
    as its text checkpoint drops (`hf_decoders.language_model_names`): V4.1's routers' image-span bias."""
    defaults: Mapping[str, object] = field(default_factory=dict)
    """The computational fields the family's config class fills where a file
    omits them, which the shared readers would otherwise default for every
    family alike: Gemma's GELU, Gemma 2's caps and query scalar, OLMo 3's
    norm epsilon. Rope bases are the class's `RopeSpelling`."""
    aliases: Mapping[str, str] = field(default_factory=dict)
    """The config class's `attribute_map`: another spelling of a field, read as that field before
    `defaults` fill what neither spells."""
    legacy: Mapping[str, str] = field(default_factory=dict)
    """The config class's legacy names of its fields, each read as its field over the field's own spelling
    where a config states both (NemotronHConfig.__post_init__'s, configuration_nemotron_h.py:145-162);
    written as the field."""
    prediction_counts: tuple[str, ...] = ('num_nextn_predict_layers',)
    """The fields the family's config counts its multi-token prediction depths by, as its config class
    names them; an alias that spells one (`aliases`) counts it too (`kept_depths`)."""
    whole_drafter: Callable[[Mapping[str, object], int], dict] | None = None
    """Where the family's prediction stages draft as one (DSpark's), the fields a config keeping `kept`
    of them states differently (`kept_depths`): the drafter whole or, at 0, none."""
    unread: frozenset[str] = frozenset()
    """Fields a release of the family states that its reference reads nowhere (a nested one by its dotted
    path), admitted unread and named in a load's record (`dew.interop.Pretrained.unread`), not refused:
    Inkling 2's `tool_call_author_name_mode` and `loop_config.is_varloop`, which transformers'
    modeling_inkling2_loop.py reads neither of."""
    release_code: SourceCode | None = None
    """The release whose own code is the family's reference, where transformers has no class for it:
    a model exported natively (`PretrainedDecoder.from_model`) writes its `auto_map` and its modules,
    fetched at that commit, so the export opens through that code as the release does."""
    repeated: Mapping[str, str] = field(default_factory=dict)
    """Fields a release repeats under another name that the config class neither declares nor reads,
    each with the field it repeats: read where the release states that field at the same value, as the
    reference computes from that field alone, and refused where it states another or none, where the
    release's own code may read the repeat (Nanbeige's Llama configs repeat `intermediate_size` as
    `ffn_hidden_size`)."""
    bidirectional: bool = False
    """The family's decoder attends both ways by construction, as the masked diffusion families'
    do (LLaDA's bidirectional bias, Dream's hard-coded is_causal=False, DiffusionGemma's decoder):
    its own translator reads the direction, and no unregistered causal LM is tried as it
    (`dew.interop.verify.CONVENTIONS`)."""
    export_nulls: tuple[str, ...] = ()
    """Config fields whose explicit null disables a component. Other null export fields remove
    a generic field the family does not read; these survive as JSON null instead of taking the
    source config class's default."""
    masked_walk: Callable[[Mapping[str, object], Mapping[str, object], SourceCode | None],
                          MaskedWalk | None] | None = None
    """The release's own generation recipe for a masked diffusion source, by its config, its
    generation config and its own code (`MaskedWalk`), which its task runs
    (`PretrainedMaskedDecoder.masked_walk`); None, or a source it maps to None, unmasks the whole
    response with Dew's MDLM."""
    padding_idx: bool = False
    """Whether the source builds its token embeddings with padding_idx=config.pad_token_id
    (nn.Embedding's, or Gemma's scaled word embedding over it), so the pad row takes no gradient
    from its lookups: `translate_family_config` reads pad_token_id into
    `CausalTransformer.padding_idx`, the class's own default among `defaults`, and the export
    writes it back (ledger 1593). A family whose source passes none (GPT-NeoX, Falcon, BLOOM,
    Nemotron-H, dense LLaDA, MiMo-V2, K2 Horizon) leaves it False and trains the row, and so does
    one whose reader reads the pad id itself from the config its source's table is built from: a
    wrapper's text config (Kimi K2.5's, through DeepSeek V3's reader, and K3's, through the reader
    Kimi Linear shares), or a config of the mixture-of-experts LLaDA sources, whose model_type 'llada'
    also names the dense one."""

    def kept_depths(self, config: Mapping[str, object], kept: int) -> dict:
        """The fields `config`, one scope of a source's config (its top, or a wrapper's `text_config`),
        states differently as the config of a checkpoint holding the family's first `kept` prediction
        depths alone (`Pretrained.load(prediction_depths=)`): each count by the family's spelling, an
        alias or its default (`prediction_counts`, `aliases`, `defaults`) at most `kept`, and a drafter
        the family drafts whole kept whole or not at all (`whole_drafter`)."""
        stated = {**self.defaults, **config}
        counts = {*self.prediction_counts,
                  *(alias for alias, name in self.aliases.items() if name in self.prediction_counts)}
        changed: dict = {}
        # A nested count, by its dotted path, rewritten in its block, the block's other fields kept.
        for name in sorted(counts):
            *parents, field = name.split('.')
            block = changed.get(parents[0], stated.get(parents[0])) if parents else stated
            if not isinstance(block, Mapping):
                continue
            held = _at_path(block, parents[1:])
            if held is not None and type(count := held.get(field)) is int and count > kept:
                if parents:
                    changed[parents[0]] = _with_path(block, [*parents[1:], field], kept)
                else:
                    changed[field] = kept
        return changed if self.whole_drafter is None else {**changed, **self.whole_drafter(stated, kept)}

    def readings(self, tensors: Mapping[str, Stored],
                 config: Mapping[str, object]) -> tuple[Reading, ...]:
        """The checkpoint's tensors as the path map reads them, in its order:
        `prepare`'s, each `packed` one split into its parts (`Packed.split`:
        views, or copies where parts interleave in runs), and the leaf each
        part fills. Loading places them (`hf_decoders.read_decoder`, each part
        once, `held_parts`), and the bindings that adapters, the export and
        input quantization resolve source names through
        (`Pretrained.weight_layouts`) are built from the same readings, so
        the two directions read one plan. A quantized copy reaches this
        decoded at the load's storage dtype (`Pretrained.load`), so a dense
        copy beside it must hold the decoded values in that dtype."""
        # One read of each tensor: a lazy mapping builds a tensor on every access
        # (`LazyTensors`), and `prepare` and the stored tensors share these.
        stored = dict(tensors)
        prepared = self.prepare(stored, config)
        if self.head_rows is not None:
            prepared = {name: self.head_rows.read(name, tensor, config) for name, tensor in prepared.items()}
        # A family that undoes its `prepare` (`unprepare`) binds the tensors as prepared, which a save writes
        # back through it; the others bind the stored ones.
        return packed_readings(prepared, self.packed, config, stored=None if self.unprepare else stored,
                               path=lambda part: self.source_path(part, config))

    def translate_config(self, hf_config: Mapping[str, object], used: set[str]) -> DecoderFields:
        """The record `hf_config`, the family's own spelling of its fields (`translated` reads its aliases,
        defaults and repeats first), states (`config`), each key read added to `used`."""
        return self.config.read(hf_config, used, NativeFields(CausalTransformer, {}))

    def export_fields(self, model: CausalTransformer) -> Mapping[str, object]:
        """The family's own keys `model`'s fields state (`config`), beside the shared ones
        `hf_decoders.export_config` writes."""
        return self.config.write(model)

    def weight_path(self, name: str, config: Mapping[str, object]) -> tuple[str, ...] | None:
        """The leaf the stored tensor `name` fills (`routes`), None for one that fills none of its own (a
        tied head's copy); an unexplained name raises before any checkpoint is accepted."""
        found = self.routes.read(name, config)
        if found is None:
            raise ValueError(f"unknown tensor name {name!r}")
        return found.path

    def tensor_name(self, path: tuple[str, ...], config: Mapping[str, object]) -> str | None:
        """The name the leaf at `path` (its collection first) is stored under (`routes`), None where no
        route writes it, a leaf the family cannot write."""
        return self.routes.write(path, config)

    def packing(self, name: str) -> Packed | None:
        """The `packed` entry the source tensor `name` is, if any."""
        return packing_of(self.packed, name)

    def stored_path(self, name: str, config: Mapping[str, object]) -> tuple[str, ...] | None:
        """The leaf a tensor fills as the checkpoint stores it, before `readings` splits it: None
        for a `packed` one, whose parts fill several leaves."""
        return None if self.packing(name) is not None else self.weight_path(name, config)

    def source_path(self, name: str, config: Mapping[str, object]) -> tuple[str, ...] | None:
        """The leaf the source tensor `name` fills: its own (`weight_path`), or
        for a tied head, which has no leaf of its own, the embedding it copies.
        A checked copy of the embedding beside it is dropped before it is
        placed; a head stored alone, as SFconvertbot's conversion of OPT-125m
        keeps it, fills the embedding."""
        head_name, embedding_name = self.tied_head_names
        if name != head_name or not config['tie_embeddings']:
            return self.weight_path(name, config)
        embedding = self.weight_path(embedding_name, config)
        if embedding is None:
            raise ValueError(f"{embedding_name!r} has no parameter path to tie {name!r} to")
        return embedding


def kind_mixers(fields: CausalTransformer) -> list[MixerBase]:
    """Return the mixer values of the model's named kinds."""
    return [kind.mixer for kind in (fields.kinds or {}).values() if kind.mixer is not None]


def every_layer_windowed(fields: CausalTransformer) -> bool:
    windows = {name: kind.window for name, kind in (fields.kinds or {}).items()}
    return all(windows.get(layer) is not None
               for layer in fields.layer_types or ('full_attention',))


def check_decoder_tree(variables: Mapping[str, object],
                       model) -> dict[tuple[str, ...], tuple[str | None, ...]]:
    """`check_tree` against a decoder or its media wrapper, whose `init` reads one row of token ids
    (a wrapper's conditioners then build the smallest media their towers take), and the axes that one
    draw declares each parameter in (`decoder_axes`'s table, without a second trace)."""
    return boxed_axes(check_tree(variables, model, np.zeros((1, 2), np.int32)))


def decoder_axes(model) -> dict[tuple[str, ...], tuple[str | None, ...]]:
    """The axes a decoder or its media wrapper draws each parameter in, read off its init traced for
    shapes alone over one row of token ids (`boxed_axes`): the table a loaded tree of it is placed by,
    as a run's objective holds its own (`Objective.parameter_axes`)."""
    return drawn_axes(model.init, np.zeros((1, 2), np.int32))


def _at_path(node: Mapping[str, object] | None, path: Sequence[str]) -> Mapping[str, object] | None:
    """`node`'s mapping at the keys `path` names in turn, None where one holds none."""
    for key in path:
        held = node.get(key) if node is not None else None
        node = held if isinstance(held, Mapping) else None
    return node


def _with_path(node: Mapping[str, object], path: Sequence[str], value: int) -> dict:
    """`node` with its count at the keys `path` names in turn `value`, every other entry as it stands."""
    head, *rest = path
    return {**node, head: value if not rest else _with_path(_records.record(node.get(head) or {}, head), rest,
                                                             value)}
