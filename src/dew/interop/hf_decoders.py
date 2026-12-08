"""Read Hugging Face decoder checkpoints into CausalTransformer trees, and back.

translate_config and translate_weights are the map: a decoder config dict into
CausalTransformer kwargs, and HF-named tensors into a dew params tree. The
helpers around them fetch a repo (or read a local directory) and read the
safetensors shards in their stored dtype without torch. Parameter binding
defaults to FP32, independently of compute dtype, so dew.interop.Pretrained.load
builds a model whose variables a forward pass takes straight away, and
`PretrainedDecoder.from_model(...).save` writes one back out in the HF layout.

Each family is one `DecoderFamily` entry in `decoder_families.ENTRIES`, keyed by its
model_type: the config translation, the tensor path rule and the export
vocabulary. Its `Renames` and `Packed` entries are read one way on load and
the other on export. The entry type and the shared readers the families
build on are `dew.interop.decoder_parts`; read the table for the covered
families rather than a copy here.

A multimodal wrapper config raises a ValueError naming its model_type.
A model builds the prediction depths its weights hold (`held_depths`),
whatever depth its config names. A config field
that changes what the model computes and has no dew counterpart raises a
ValueError naming it.
"""

import dataclasses
import fnmatch
import functools
import json
import operator
import os
import re
import tempfile
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Protocol

import numpy as np
from flax import linen as nn

from dew import _lineage, _records
from dew._files import write_atomically
from dew._model_types import WRAPPERS, config_wrapper, wrapper
from dew.batch import Variables
from dew.interop.config_records import NativeFields, native_fields
from dew.interop.decoder_families import ENTRIES
from dew.interop.decoder_parts import (
    NO_AUDIO,
    ROPE_SPELLINGS,
    SLICED,
    AudioFields,
    DecoderFamily,
    DecoderFields,
    ExportRefused,
    Reading,
    SourceCode,
    WrapperFields,
    _unread,
    decoder_tensors,
    folder_config,
    held_parts,
    modeling_overrides,
    part_plan,
    record_float,
    record_int,
    refuse,
    refuse_drafter,
    translated,
)
from dew.interop.layouts import ConfigField, ConfigLayout
from dew.interop.streaming import LazyTree, SourceLeaf, WeightLayout, materialize
from dew.interop.towers import (
    TOWER_LAYOUTS,
    layout_of,
    projector_layout,
    projector_variables,
    tower_layout,
    tower_variables,
)
from dew.interop.towers.audio import audio_config, audio_weights
from dew.interop.towers.gemma3n import translate_gemma3n_projector_config, translate_gemma3n_vision_config
from dew.interop.towers.gemma4 import translate_gemma4_projector_config, translate_gemma4_vision_config
from dew.interop.towers.gemma4_unified import translate_gemma4_unified_vision_config
from dew.interop.towers.lfm3 import translate_lfm3_vl_projector_config, translate_lfm3_vl_vision_config
from dew.interop.towers.llama4 import translate_llama4_projector_config, translate_llama4_vision_config
from dew.interop.towers.muse_glimmer import (
    translate_muse_glimmer_projector_config,
    translate_muse_glimmer_vision_config,
)
from dew.interop.towers.qwen35 import translate_qwen35_projector_config, translate_qwen35_vision_config
from dew.interop.towers.siglip import translate_gemma_projector_config, translate_siglip_vision_config
from dew.interop.unread import Stored, equal, held
from dew.interop.weights import checkpoint_dtype, insert, nested
from dew.interop.wrappers import TextCorrection, WrapperLayout
from dew.nn import audio as audio_nn, vision as vision_nn
from dew.nn.attention_residuals import AttentionResiduals
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.nn.gemma3n import AltUp
from dew.registry import computing_differences, computing_fields, from_record, towers, wrapper_layers

if TYPE_CHECKING:
    from dew.nn.multimodal import MultimodalTransformer

GENERATION_CONFIG_FILE = "generation_config.json"


def _kind_name(record: Mapping[str, object], section: str) -> str:
    """Return the alias a nested value record names its class by."""
    return _records.text(_records.record(record[section], section)['class'], f"{section} class")
type AltUpFields = NativeFields[AltUp]
type AttentionResidualsFields = NativeFields[AttentionResiduals]


def translate_config(hf_config: Mapping[str, object]) -> DecoderFields:
    """Translate one registered family's config, refusing any setting Dew does not compute."""

    refuse_drafter(hf_config)
    model_type = hf_config.get('model_type')
    # A multimodal repo's config.json is a wrapper whose model_type names the
    # whole model and whose text_config holds the decoder;
    # translate_wrapper_config reads the wrappers that load. A wrapper whose
    # own model_type is a registered family (kimi_k25) is read here instead.
    if model_type not in families() and carries_text(hf_config):
        # google/gemma-4-E2B is one of these. The decoder is real and its
        # text_config translates, but the repo is a multimodal model whose
        # weights sit under model.language_model.* beside vision and audio
        # towers. Loading the text half would build something that is not
        # the checkpoint, so the refusal names the text config for a caller
        # who wants the decoder alone.
        refuse(f"model_type {model_type!r}",
                "it is a multimodal wrapper whose vision and audio towers have "
                "no counterpart here; its decoder is the text_config, which "
                "translates on its own, and its weights are the "
                "model.language_model.* half of the checkpoint")
    if model_type not in families():
        refuse(f"model_type {model_type!r}",
                f"expected one of {', '.join(repr(name) for name in families())}")
    return translated(hf_config, families()[_records.text(model_type, 'model_type')])


def _wrapper_text(hf_config: Mapping[str, object], used: set) -> DecoderFields:
    """Translate the wrapper's text_config as the decoder it is."""
    used.update(("text_config", "tie_word_embeddings"))
    return translate_config(_text_config(hf_config))


_WRAPPER_TEXT_SCOPE: Mapping[str, tuple[str, tuple[str, ...]]] = {
    "sensenova_loop": ("sensenova_loop_text", ("loop_settings", "mhc"))}
"""A wrapper whose language model reads settings the wrapper states at its own scope: the type it reads as
and those keys, which join its text_config (`_text_config`): SenseNova-Loop's loop and streams
(`families.sensenova`)."""


_TEXT_TYPES = {"lfm3_vl": "lfm3"}
"""A wrapper's text model type where its config class builds another than `<wrapper>_text`: Lfm3VlConfig
defaults its text_config to Lfm3Config (configuration_lfm3_vl.py, `__post_init__`)."""


def typed_part(hf_config: Mapping[str, object], nested: Mapping[str, object],
               part: str) -> Mapping[str, object]:
    """A wrapper's nested `part` config (text, vision or audio), typed as its wrapper declares it where it
    names no type: `<wrapper model_type>_<part>` (a text config `_TEXT_TYPES`' type), the class the
    wrapper config builds from a raw dict (its `sub_configs`), so a checkpoint's copy need not repeat the
    tag. A stated type stays."""
    wrapper = _records.text(hf_config['model_type'], 'model_type')
    default = _TEXT_TYPES.get(wrapper, f"{wrapper}_text") if part == "text" else f"{wrapper}_{part}"
    return {"model_type": default, **nested}


@functools.cache
def _flat_text_fields(model_type: str) -> frozenset[str]:
    """The decoder fields a Qwen2-VL's or Qwen2.5-VL's config reads off the wrapper's root, as the Hub's flat
    configs state them, as its class reads them (`Qwen2_5_VLConfig.__post_init__`): each field its text
    config's class declares that its own does not, and the rotary record's spellings (`ROPE_SPELLINGS`);
    the text_config where none is nested, else ignored beside the nested one."""
    from transformers import CONFIG_MAPPING

    wrapper = CONFIG_MAPPING[model_type]
    own = {field.name for field in dataclasses.fields(wrapper)}
    text = {field.name for field in dataclasses.fields(wrapper.sub_configs["text_config"])}
    return frozenset(text - own) | ROPE_SPELLINGS


_FLAT_TEXT_TYPES = ("qwen2_vl", "qwen2_5_vl")
_TEXT_VLMS = (*_FLAT_TEXT_TYPES, "qwen3_vl", "qwen3_vl_moe")
"""The VLMs whose text decoder a registered family computes and whose vision tower Dew has no port of
(`TEXT_FAMILIES`, `_text_vlm_wrapper`)."""
"""The VLM wrappers whose config reads a flat root as its text config (`_flat_text_fields`)."""


def text_scope(hf_config: Mapping[str, object]) -> Mapping[str, object]:
    """The scope a wrapper states its decoder's fields in, as its config holds them: its text_config, or the
    root of a bundle that nests none (MiMo-V2.6's, `bundles`)."""
    return _records.record(hf_config.get("text_config", hf_config), "text_config")


def carries_text(hf_config: Mapping[str, object]) -> bool:
    """Whether a config is a wrapper's, its decoder its text config: nested under text_config, or a flat
    Qwen2-VL's or Qwen2.5-VL's root (`vlm_text`)."""
    return "text_config" in hf_config or hf_config.get("model_type") in _FLAT_TEXT_TYPES


def vlm_text(hf_config: Mapping[str, object], used: set[str]) -> Mapping[str, object]:
    """A Qwen VLM's text config as its config class reads it, its root decoder fields counted read: Qwen2-VL's
    and Qwen2.5-VL's from the flat root where no text_config is nested (the published Qwen2.5-VL-7B's),
    the nested one otherwise, the root's then ignored; a Qwen3-VL's nested one. Its head is tied as its
    class decides (`vlm_tied`)."""
    model_type = _records.text(hf_config["model_type"], "model_type")
    flat = model_type in _FLAT_TEXT_TYPES
    fields = _flat_text_fields(model_type) if flat else frozenset()
    used.update(field for field in fields if field in hf_config)
    nested = hf_config.get("text_config")
    if flat and nested is None:
        text = {field: hf_config[field] for field in fields if field in hf_config}
        dtype = hf_config.get("torch_dtype", hf_config.get("dtype"))
        nested = {**text, **({} if dtype is None else {"torch_dtype": dtype})}
    return {**dict(typed_part(hf_config, _records.record(nested, "text_config"), "text")),
            "tie_word_embeddings": vlm_tied(hf_config)}


def vlm_tied(hf_config: Mapping[str, object]) -> bool:
    """Whether a Qwen VLM ties its head to its table, as its config class decides: the root's field,
    False where unset, and for Qwen2-VL's and Qwen2.5-VL's a nested text_config's True where the root's
    is False (pre-v5 saves placed it there, `Qwen2_5_VLConfig.__post_init__`)."""
    tied = _records.boolean(hf_config.get("tie_word_embeddings", False), "tie_word_embeddings")
    nested = hf_config.get("text_config")
    if not tied and hf_config.get("model_type") in _FLAT_TEXT_TYPES and isinstance(nested, Mapping):
        tied = _records.boolean(nested.get("tie_word_embeddings", False), "text_config.tie_word_embeddings")
    return tied


TEXT_FAMILIES = {"qwen2_vl_text": "qwen2", "qwen2_5_vl_text": "qwen2", "qwen3_vl_text": "qwen3",
                 "qwen3_vl_moe_text": "qwen3_vl_moe_text"}
"""A VLM's text decoder type, which transformers builds no causal LM for, by the family its decoder
follows: Qwen2-VL's and Qwen2.5-VL's are Qwen2's, Qwen3-VL's Qwen3's, Qwen3-VL-MoE's Qwen3-MoE's as its
release stores its experts (`families.qwen.QWEN3_VL_MOE_TEXT`), each rotating text by plain positions
(`plain_text_rope`)."""


def plain_text_rope(text: Mapping[str, object]) -> dict:
    """A VLM text decoder's config as its family reads text alone (`TEXT_FAMILIES`): each rope record
    without its M-RoPE layout, since a text-only row puts every rotary axis at the token's position, so
    the sections of `mrope_section`, interleaved or not, rotate every channel pair at that one position,
    the plain table. The sections must cover the rotated pairs."""
    text = dict(text)
    head_dim = _records.integer(text.get("head_dim") or _records.integer(text["hidden_size"], "hidden_size")
                                // _records.integer(text["num_attention_heads"], "num_attention_heads"),
                                "head_dim")
    for key in ("rope_parameters", "rope_scaling"):
        entry = text.get(key)
        if isinstance(entry, Mapping) and "mrope_section" in entry:
            entry = dict(entry)
            section = _records.integers(entry.pop("mrope_section"), "mrope_section")
            _records.boolean(entry.pop("mrope_interleaved", False), "mrope_interleaved")
            if sum(section) != head_dim // 2:
                raise ValueError(f"mrope_section {section} covers {sum(section)} channel pairs, not the "
                                 f"{head_dim // 2} each head rotates: pass a config whose mrope_section "
                                 f"sums to {head_dim // 2}")
            if entry.get("type") == "mrope":
                entry["type"] = "default"
            if entry.get("rope_type") == "mrope":
                entry["rope_type"] = "default"
            text[key] = entry
    return text


def _text_config(hf_config: Mapping[str, object]) -> Mapping[str, object]:
    """The decoder config a wrapper's language model is: its text_config, typed as the wrapper declares
    it (`typed_part`), a VLM text decoder's as the family it follows (`TEXT_FAMILIES`), with the wrapper's own
    head policy."""
    if hf_config.get("model_type") in _TEXT_VLMS:
        text = dict(vlm_text(hf_config, set()))
        family_type = TEXT_FAMILIES[_records.text(text["model_type"], "model_type")]
        return {**plain_text_rope(text), "model_type": family_type}
    text = hf_config.get("text_config")
    if not isinstance(text, Mapping):
        refuse("text_config",
                f"a wrapper carries its decoder under text_config, got {text!r}")
    text = dict(typed_part(hf_config, text, "text"))
    scoped = _WRAPPER_TEXT_SCOPE.get(_records.text(hf_config.get("model_type"), "model_type"))
    if scoped is not None:
        model_type, keys = scoped
        text = {**text, "model_type": model_type, **{key: hf_config[key] for key in keys if key in hf_config}}
    if hf_config.get("model_type") != "llama4":
        # These conditional models own their lm_head at wrapper scope; the
        # nested text model has no head. Llama4 nests a complete causal LM.
        # Transformers ties by the wrapper config's own field (modeling_utils' tie_weights reads
        # `getattr(config, "tie_word_embeddings", False)`), which Qwen 3.5's and Muse Glimmer's
        # configs leave unset.
        default_tied = config_wrapper(hf_config).head_tied_by_default
        tied = hf_config.get("tie_word_embeddings", default_tied)
        if tied is not None and not isinstance(tied, bool):
            refuse("tie_word_embeddings", "the wrapper head takes a boolean tying policy")
        text["tie_word_embeddings"] = bool(tied)
    return text


def _wrapper_token_id(hf_config: Mapping[str, object], used: set, *names: str) -> int:
    """Return a placeholder token id under the first of its spellings that is set."""
    for name in names:
        if hf_config.get(name) is not None:
            used.add(name)
            return _records.integer(hf_config[name], name)
    return refuse(names[0], f"the placeholder positions are marked by {list(names)}, none is set")


def _defaulted_token_id(hf_config: Mapping[str, object], used: set[str], name: str, default: int) -> int:
    """A placeholder id the source's transformers config class defaults: the config's own where it states
    one, else that default, as the config class reads it."""
    used.add(name)
    return _records.integer(hf_config.get(name, default), name)


def _wrapper_fields(model_type: str, used: set[str], text: DecoderFields, tower: Mapping[str, object] | None,
                    projector: Mapping[str, object] | None, image: int, tokens: int | None,
                    audio: AudioFields = NO_AUDIO, *, video: int | None = None,
                    extra: tuple[int, ...] = ()) -> WrapperFields:
    """A wrapper's record, its text decoder typed `<model_type>_text`, with the
    vision section and the wrapper-level keys every multimodal repo carries
    counted as read."""
    used.update(("vision_config", "architectures", "tie_word_embeddings", "torch_dtype",
                 "transformers_version", "initializer_range", "boi_token_id", "boi_token_index",
                 "eoi_token_id", "eoi_token_index", "image_token_id", "image_token_index"))
    return {"model_type": model_type, "text_model_type": f"{model_type}_text", "text": text,
            "tower": tower, "projector": projector, "image_token_id": image, "tokens_per_image": tokens,
            "video_token_id": video, "extra_placeholder_ids": extra, **audio}


def _gemma3_wrapper(hf_config: Mapping[str, object], used: set) -> WrapperFields:
    """Read a Gemma 3 wrapper: SigLIP tower, avg-pool projector, decoder."""
    text = _wrapper_text(hf_config, used)
    tower = translate_siglip_vision_config(hf_config)
    keys = _GEMMA3_LAYOUT.keys.read(hf_config, used, _wrapper_keys())
    projector = translate_gemma_projector_config(
        tower["fields"], _records.integer(text.get("emb_features"), "emb_features"),
        keys["mm_tokens_per_image"])
    image = _records.integer(keys["image_token_id"], "image_token_id")
    return _wrapper_fields("gemma3", used, text, tower, projector, image,
                           record_int(projector["fields"], "tokens_per_side") ** 2)


def _llama4_wrapper(hf_config: Mapping[str, object], used: set) -> WrapperFields:
    """Read a Llama 4 wrapper: MetaCLIP-style tower, shuffle adapter, outer map."""
    text = _wrapper_text(hf_config, used)
    tower = translate_llama4_vision_config(hf_config)
    projector = translate_llama4_projector_config(
        _records.integer(text.get("emb_features"), "emb_features"))
    keys = _LLAMA4_LAYOUT.keys.read(hf_config, used, _wrapper_keys())
    image = _records.integer(keys["image_token_id"], "image_token_id")
    vision = tower["fields"]
    grid = record_int(vision, "image_size") // record_int(vision, "patch_size")
    ratio = record_float(vision, "pixel_shuffle_ratio")
    tokens = grid * grid * ratio ** 2
    if tokens != int(tokens):
        refuse(f"pixel_shuffle_ratio {vision['pixel_shuffle_ratio']!r}",
                f"it leaves {tokens} soft tokens per image, not a whole count")
    return _wrapper_fields("llama4", used, text, tower, projector, image, int(tokens))


def _wrapper_audio(hf_config: Mapping[str, object], used: set, text_width: int,
                   audio_token_id: int) -> AudioFields:
    """Read the optional audio tower and its embedder for a Gemma wrapper, beside the placeholder id
    the wrapper read for it (`audio_token_id`), its audio_config typed as the wrapper declares it
    (`typed_part`).

    Gemma 4 projects encoded frames through the same norm-and-project
    embedder as its images, at the encoder's output width; the processor
    inserts exactly one placeholder per valid encoded frame. Gemma 4 Unified
    has no encoder and projects raw frames through the same embedder. Gemma 3n
    keeps a fixed audio_soft_tokens_per_image slots per clip through its
    vocabulary embedder.
    """
    stated = hf_config.get("audio_config")
    used.update(("audio_config", "audio_soft_tokens_per_image"))
    if stated is None:
        return NO_AUDIO.copy()
    audio = typed_part(hf_config, _records.record(stated, "audio_config"), "audio")
    if audio["model_type"] == "gemma4_unified_audio":
        # No encoder: the embedder projects raw frames of audio_embed_dim samples each, one placeholder
        # a frame (Gemma4UnifiedAudioConfig's default 640, configuration_gemma4_unified.py:46 at 5.17.0).
        frame = _records.integer(audio.get("audio_embed_dim", 640), "audio_embed_dim")
        return {"audio": None, "audio_token_id": audio_token_id, "audio_soft_tokens": None,
                "audio_projector": translate_gemma4_projector_config(audio, text_width, frame)}
    encoder = audio_config(audio)
    slots = None
    projector: Mapping[str, object]
    if isinstance(encoder, audio_nn.Gemma4Audio):
        projector = translate_gemma4_projector_config(
            {"rms_norm_eps": encoder.rms_norm_eps}, text_width)
    else:
        slots = _records.integer(hf_config.get("audio_soft_tokens_per_image"), "audio_soft_tokens_per_image")
        if slots < 1:
            refuse("audio_soft_tokens_per_image", "Gemma 3n audio needs its fixed slot count per clip")
        projector = {"class": "gemma3n", "fields": native_fields(vision_nn.Gemma3nProjector)(
            vision_width=encoder.hidden_size, text_width=text_width,
            vocab_size=_records.integer(audio.get("vocab_size", 128), "vocab_size"),
            vocab_offset=_records.integer(audio.get("vocab_offset", 262272), "vocab_offset"),
            norm_eps=encoder.rms_norm_eps, scales_soft=False)}
    return {"audio": {"class": _records.text(audio["model_type"], "audio_config model_type"), "fields": {
                      **asdict(encoder)}},
            "audio_token_id": audio_token_id, "audio_soft_tokens": slots, "audio_projector": projector}


def _gemma4_placeholders(hf_config: Mapping[str, object], used: set[str]) -> tuple[int, int, int]:
    """A Gemma 4 wrapper's image, video and audio placeholder ids, each read once here. The image's is
    the config's own and refused where it names none, as every wrapper's is; the video's and audio's
    default as Gemma4Config's and Gemma4UnifiedConfig's do, which agree (transformers 5.17.0,
    configuration_gemma4.py:349,352 and configuration_gemma4_unified.py:309,312), and both stay
    placeholders to the decoder whether or not a tower reads them."""
    keys = ConfigLayout(*_GEMMA4_TOKENS).read(hf_config, used, _wrapper_keys())
    return (_records.integer(keys["image_token_id"], "image_token_id"),
            _records.integer(keys["video_token_id"], "video_token_id"),
            _records.integer(keys["audio_token_id"], "audio_token_id"))


def _gemma4_wrapper(hf_config: Mapping[str, object], used: set) -> WrapperFields:
    """Read a Gemma 4 wrapper: 2D-table tower, position pooler, embedder, decoder."""
    text = _wrapper_text(hf_config, used)
    tower = translate_gemma4_vision_config(hf_config)
    projector = translate_gemma4_projector_config(
        tower["fields"], _records.integer(text.get("emb_features"), "emb_features"))
    # The soft-token count follows the image resolution, so the record leaves
    # it open and each call reads it off the tower output. The wrapper's
    # vision_soft_tokens_per_image is the processor's budget, not the count.
    used.update(("vision_soft_tokens_per_image", "boa_token_id", "eoa_token_id", "eoa_token_index"))
    image, video, audio = _gemma4_placeholders(hf_config, used)
    return _wrapper_fields("gemma4", used, text, tower, projector, image, None,
                           _wrapper_audio(hf_config, used, record_int(text, "emb_features"), audio),
                           video=video, extra=(video, audio))


def _gemma4_unified_wrapper(hf_config: Mapping[str, object], used: set[str]) -> WrapperFields:
    """Encoder-free vision patches and raw audio frames projected into the shared decoder."""
    text = _wrapper_text(hf_config, used)
    width = record_int(text, 'emb_features')
    vision = hf_config.get('vision_config')
    tower = projector = None
    if vision is not None:
        vision = typed_part(hf_config, _records.record(vision, 'vision_config'), 'vision')
        tower = translate_gemma4_unified_vision_config(vision)
        projector = translate_gemma4_projector_config(vision, width,
                                                      record_int(tower['fields'], 'mm_embed_dim'))
    used.update(('boa_token_id', 'eoa_token_index'))
    image, video, audio = _gemma4_placeholders(hf_config, used)
    return _wrapper_fields('gemma4_unified', used, text, tower, projector, image, None,
                           _wrapper_audio(hf_config, used, width, audio), video=video, extra=(video, audio))


def _qwen35_wrapper(hf_config: Mapping[str, object], used: set) -> WrapperFields:
    """Read a Qwen 3.5 wrapper: NaViT-style tower, merger, decoder."""
    keys = _QWEN35_KEYS.read(hf_config, used, _wrapper_keys())
    if keys['language_model_only'] is not False:
        refuse('language_model_only', 'the multimodal wrapper requires its vision component')
    family = _records.text(hf_config['model_type'], 'model_type')
    text = _wrapper_text(hf_config, used)
    tower = translate_qwen35_vision_config(hf_config)
    projector = translate_qwen35_projector_config(
        hf_config, _records.integer(text.get("emb_features"), "emb_features"))
    image = _records.integer(keys["image_token_id"], "image_token_id")
    # One resolution per call, so the soft-token count varies with the image
    # and the record leaves it open the way the Gemma 4 wrapper does.
    used.update(("video_token_id", "vision_start_token_id", "vision_end_token_id"))
    video = hf_config.get("video_token_id")
    if video is not None:
        video = _records.integer(video, "video_token_id")
    return _wrapper_fields(family, used, text, tower, projector, image, None, video=video)


def _sensenova_loop_wrapper(hf_config: Mapping[str, object], used: set) -> WrapperFields:
    """Read SenseNova-Loop (sensenova/SenseNova-Loop-9B-Preview's remote code): Qwen 3.5's wrapper, whose
    language model reads the loop and the mHC streams its wrapper states (`families.sensenova`,
    `_text_config`), its tower Qwen 3.5's, a Conv3d patch embedding as `patch_conv3d` states."""
    used.update(("loop_settings", "mhc", "model_name", "auto_map"))
    if hf_config.get("patch_conv3d", True) is not True:
        refuse(f"patch_conv3d {hf_config.get('patch_conv3d')!r}",
               "Qwen 3.5's tower embeds patches by a Conv3d")
    used.add("patch_conv3d")
    return _qwen35_wrapper(hf_config, used)


def _muse_glimmer_wrapper(hf_config: Mapping[str, object], used: set[str]) -> WrapperFields:
    """Read a Muse Glimmer wrapper: its windowed trunk, the merge adapter and projection, the decoder
    (`MuseGlimmerModel`, modeling_muse_glimmer.py:933-941). One resolution per call, so the soft-token
    count varies with the image, as Qwen 3.5's does."""
    text = _wrapper_text(hf_config, used)
    tower = translate_muse_glimmer_vision_config(hf_config)
    projector = translate_muse_glimmer_projector_config(hf_config)
    used.update(("out_hidden_size", "projector_hidden_size", "projector_hidden_act", "video_token_id"))
    # MuseGlimmerConfig's placeholders where a config leaves them out (configuration_muse_glimmer.py:194).
    image = _defaulted_token_id(hf_config, used, "image_token_id", 200092)
    video = _records.integer(hf_config.get("video_token_id", 200091), "video_token_id")
    # MuseGlimmerModel embeds both placeholders as token zero, filled or not (modeling_muse_glimmer.py's
    # forward); its language model alone (`text_only`) reads its own config and looks them up.
    text["embedding_zero_ids"] = (image, video)
    return _wrapper_fields("muse_glimmer", used, text, tower, projector, image, None, video=video)


def _lfm3_vl_wrapper(hf_config: Mapping[str, object], used: set[str]) -> WrapperFields:
    """Read an LFM3-VL wrapper (LiquidAI/LFM3-VL-2B@f83d2b0, modeling_lfm3_vl.py's Lfm3VlModel): its
    trunk of gated grid convolutions between attention over each frame's patches
    (`dew.nn.vision.lfm3.Lfm3VlVision`), its projector of each merge block (`Lfm3VlProjector`) and its
    LFM3 decoder under text_config, whose image and video placeholders the projected patches fill. One
    resolution per call, so the soft-token count varies with the image, as Qwen 3.5's does. d1's
    checkpoints of it (LiquidAI/d1-2B) train their full-attention layers under a visibility of their own
    (`d1_attention`), which no Dew layout reads: a load refuses it, the language model's function being
    that visibility's."""
    attention = hf_config.get("d1_attention")
    if attention is not None:
        refuse(f"d1_attention {attention!r}",
               "d1 trains its full-attention layers to see across a state and its questions as no Dew "
               "decision layout reads yet")
    text = _wrapper_text(hf_config, used)
    tower = translate_lfm3_vl_vision_config(hf_config)
    projector = translate_lfm3_vl_projector_config(hf_config, record_int(text, "emb_features"))
    used.update(("downsample_factor", "projector_bias", "projector_hidden_act", "projector_hidden_size",
                 "projector_layer_norm_eps", "video_token_id", "vision_start_token_id", "vision_end_token_id",
                 "auto_map", "bos_token_id", "eos_token_id", "pad_token_id", "dtype"))
    # Lfm3VlConfig's placeholders where a config leaves them out (configuration_lfm3_vl.py).
    image = _defaulted_token_id(hf_config, used, "image_token_id", 125030)
    video = _defaulted_token_id(hf_config, used, "video_token_id", 125029)
    fields = _wrapper_fields("lfm3_vl", used, text, tower, projector, image, None, video=video)
    fields["text_model_type"] = _records.text(_text_config(hf_config)["model_type"], "text_config.model_type")
    return fields


def _gemma3n_wrapper(hf_config: Mapping[str, object], used: set[str]) -> WrapperFields:
    """Read a Gemma 3n wrapper: MobileNet tower, vocabulary embedders and its audio."""
    text = _wrapper_text(hf_config, used)
    tower = translate_gemma3n_vision_config(hf_config)
    projector = translate_gemma3n_projector_config(hf_config, record_int(text, "emb_features"))
    count = record_int(tower["fields"], "msfa_output_resolution") ** 2
    if hf_config.get("vision_soft_tokens_per_image", count) != count:
        refuse("vision_soft_tokens_per_image", f"the MobileNet adapter produces {count} tokens")
    image = _wrapper_token_id(hf_config, used, "image_token_id")
    used.update(("vision_soft_tokens_per_image", "boa_token_id", "eoa_token_id"))
    # Gemma3nConfig's audio placeholder where the config leaves it out (transformers 5.17.0,
    # configuration_gemma3n.py:460).
    audio = _defaulted_token_id(hf_config, used, "audio_token_id", 262273)
    return _wrapper_fields("gemma3n", used, text, tower, projector, image, count,
                           _wrapper_audio(hf_config, used, record_int(text, "emb_features"), audio))


def _text_vlm_wrapper(hf_config: Mapping[str, object], used: set[str]) -> WrapperFields:
    """Read a VLM whose text decoder a registered family computes and whose vision tower Dew has no port
    of (`TEXT_FAMILIES`: Qwen2-VL's, Qwen2.5-VL's, Qwen3-VL's and Qwen3-VL-MoE's): a load reads its
    language model alone (`text_only`; `WrapperFields.unported`), as the family it follows. A release
    saved before transformers nested it (Qwen2.5-VL-7B's) keeps that model's modules at the top
    (`text_unprefixed`)."""
    vlm_text(hf_config, used)
    text = _wrapper_text(hf_config, used)
    model_type = _records.text(hf_config["model_type"], "model_type")
    used.update(("video_token_id", "vision_start_token_id", "vision_end_token_id", "vision_token_id",
                 "bos_token_id", "eos_token_id", "pad_token_id", "dtype"))
    image = _wrapper_token_id(hf_config, used, "image_token_id")
    fields = _wrapper_fields(model_type, used, text, None, None, image, None,
                             video=_records.integer(hf_config["video_token_id"], "video_token_id")
                             if hf_config.get("video_token_id") is not None else None)
    fields["text_model_type"] = _records.text(_text_config(hf_config)["model_type"], "text_config.model_type")
    fields["unported"] = {"visual.": f"{model_type}'s vision tower has no Dew port"}
    fields["text_unprefixed"] = ("embed_tokens.", "layers.", "norm.")
    return fields


def _token(key: str, field: str, *aliases: str, default: int | None = None,
           value: Callable[["MultimodalTransformer"], int | None] | None = None
           ) -> "ConfigField[MultimodalTransformer]":
    """A placeholder id the wrapper states under `key` (or `aliases`), its config class's `default`
    where it has one (required where None), filling `field` of the wrapper's record, written from the
    model's (`value`, its own field where None)."""
    if default is None:
        return ConfigField(key, field, parse=_records.integer, value=value, aliases=aliases)
    return ConfigField(key, field, default, parse=_records.integer, value=value, aliases=aliases)


def _wrapper_keys() -> "NativeFields[MultimodalTransformer]":
    """An empty record of a wrapper's own keys, which its readers fill (`WrapperLayout.keys`)."""
    from dew.nn.multimodal import MultimodalTransformer

    return NativeFields(MultimodalTransformer, {})


def _projected(field: str) -> Callable[["MultimodalTransformer"], int]:
    """A wrapper's projector's `field`, which the wrapper states at its own scope."""
    return lambda model: getattr(model.projection, field)


def _qwen35_mrope(text: Mapping[str, object]) -> Mapping[str, object]:
    """Qwen3.5's full-attention layers rotate by the three mrope sections of its text_config's
    rope_parameters (modeling_qwen3_5.py, Qwen3_5TextRotaryEmbedding)."""
    rope = _records.record(text.get("rope_parameters") or {}, "rope_parameters")
    sections = rope.get("mrope_section", [11, 11, 10])
    if (not isinstance(sections, (list, tuple)) or len(sections) != 3
            or any(type(value) is not int or value < 0 for value in sections)):
        raise ValueError("mrope_section must contain three nonnegative integer widths")
    return {"mrope_section": list(sections)}


def _qwen35_rope(held: Mapping[str, object], text: Mapping[str, object]) -> Mapping[str, object]:
    """The text_config's rope_parameters, the one record its text family writes (its base, rotated
    fraction and any scaling), with the mrope sections, interleaved as the reference always reads them."""
    return {**text, "rope_parameters": {
        **_records.record(text["rope_parameters"], "rope_parameters"),
        "mrope_section": list(_records.integers(held["mrope_section"], "mrope_section")),
        "mrope_interleaved": True}}


def _bidirectional(fields: Mapping[str, object], *, default: str | None = None
                   ) -> Callable[[Mapping[str, object]], Mapping[str, object] | None]:
    """A correction read where the text_config attends its vision spans both ways
    (`use_bidirectional_attention` 'vision', `default` where unstated)."""
    def read(text: Mapping[str, object]) -> Mapping[str, object] | None:
        return fields if text.get("use_bidirectional_attention", default) == "vision" else None
    return read


def _states_vision(held: Mapping[str, object], text: Mapping[str, object]) -> Mapping[str, object]:
    return {**text, "use_bidirectional_attention": "vision"}


_GEMMA4_TOKENS = (_token("image_token_id", "image_token_id", "image_token_index"),
                  _token("video_token_id", "video_token_id", default=258884,
                         value=lambda model: model.extra_placeholder_ids[0]),
                  _token("audio_token_id", "audio_token_id", default=258881,
                         value=lambda model: model.extra_placeholder_ids[1]))
"""Gemma 4's placeholder ids, the video's and audio's at Gemma4Config's defaults
(configuration_gemma4.py:349,352, and Gemma4UnifiedConfig's alike), held among the decoder's extra
placeholders."""

_QWEN35_KEYS = ConfigLayout(
    _token("image_token_id", "image_token_id"),
    # Qwen 3.5's language-model-only checkpoint drops the tower this wrapper reads.
    ConfigField("language_model_only", "language_model_only", default=False,
                value=lambda model: False))

_QWEN35_ARCHITECTURES = {"qwen3_5": "Qwen3_5ForConditionalGeneration",
                         "qwen3_5_moe": "Qwen3_5MoeForConditionalGeneration",
                         "qwen4_exp": "Qwen4ExpForConditionalGeneration"}
"""The architecture Dew writes each Qwen 3.5-kind wrapper as (`_qwen35_family`): which types are of that
kind is `dew._model_types.WRAPPERS`' to say, and a type of it absent here is read and not written."""


def _qwen35_family(family: str) -> "WrapperFamily":
    """A Qwen 3.5-kind wrapper `family` (`Wrapper.qwen35`): Qwen 3.5's reader, and its release layout where
    Dew writes the type (`_QWEN35_ARCHITECTURES`)."""
    architecture = _QWEN35_ARCHITECTURES.get(family)
    return WrapperFamily(_qwen35_wrapper, None if architecture is None else WrapperLayout(
        architecture, _QWEN35_KEYS, tied_default=False,
        # The merger's output width, which Qwen 3.5's vision_config states (`merger_projector`).
        vision_keys=ConfigLayout(ConfigField("out_hidden_size", "out_hidden_size",
                                             value=_projected("out_width"))),
        corrections=(TextCorrection(("full_attention",), ("mrope_section",), _qwen35_mrope, _qwen35_rope),)))


_GEMMA3_LAYOUT = WrapperLayout(
    "Gemma3ForConditionalGeneration", ConfigLayout(
        _token("image_token_index", "image_token_id", "image_token_id"),
        ConfigField("mm_tokens_per_image", "mm_tokens_per_image", None,
                    value=lambda model: _projected("tokens_per_side")(model) ** 2)),
    vision_type="siglip_vision_model",
    corrections=(TextCorrection(None, ("bidirectional_images",),
                                lambda text: {"bidirectional_images": True}, lambda held, text: text),))
"""Gemma 3's wrapper layout (`WRAPPER_FAMILIES`), its reader's keys too."""

_LLAMA4_LAYOUT = WrapperLayout(
    "Llama4ForConditionalGeneration",
    ConfigLayout(_token("image_token_index", "image_token_id", "image_token_id")),
    root="", nests_head=True, vision_type="llama4_vision_model")
"""Llama 4's wrapper layout (`WRAPPER_FAMILIES`), its reader's keys too."""


@dataclasses.dataclass(frozen=True)
class WrapperFamily:
    """A multimodal wrapper family's translation, by its model_type (`WRAPPER_FAMILIES`): its reader
    (`read`, the config's decoder, tower, projector and placeholder records) and, where Dew writes it, its
    release layout (`dew.interop.wrappers.WrapperLayout`): its writer (`wrappers.wrapper_layout`) and its
    reader's text corrections and placeholder keys (`_wrapper_text_fields`, the readers above) read the one
    declaration. A family with no layout is read and not written: Muse Glimmer's, whose language model holds
    its placeholders; Gemma 3n's MobileNet; LFM3-VL's, whose release is its own code; an audio tower; a text
    VLM."""

    read: Callable[[Mapping[str, object], set[str]], WrapperFields]
    layout: WrapperLayout | None = None


WRAPPER_FAMILIES: Mapping[str, WrapperFamily] = {
    "gemma3": WrapperFamily(_gemma3_wrapper, _GEMMA3_LAYOUT),
    "llama4": WrapperFamily(_llama4_wrapper, _LLAMA4_LAYOUT),
    "gemma4": WrapperFamily(_gemma4_wrapper, WrapperLayout(
        "Gemma4ForConditionalGeneration", ConfigLayout(*_GEMMA4_TOKENS),
        corrections=(TextCorrection(("sliding_attention",), ("bidirectional_images",),
                                    _bidirectional({"bidirectional_images": True}), _states_vision),))),
    "gemma4_unified": WrapperFamily(_gemma4_unified_wrapper, WrapperLayout(
        "Gemma4UnifiedForConditionalGeneration", ConfigLayout(*_GEMMA4_TOKENS),
        corrections=(TextCorrection(None, ("bidirectional_blocks",),
                                    _bidirectional({"bidirectional_blocks": True}, default="vision"),
                                    _states_vision),))),
    **{family: _qwen35_family(family) for family, kind in WRAPPERS.items() if kind.qwen35},
    "gemma3n": WrapperFamily(_gemma3n_wrapper), "sensenova_loop": WrapperFamily(_sensenova_loop_wrapper),
    "muse_glimmer": WrapperFamily(_muse_glimmer_wrapper), "lfm3_vl": WrapperFamily(_lfm3_vl_wrapper),
    **dict.fromkeys(_TEXT_VLMS, WrapperFamily(_text_vlm_wrapper)),
}
"""Every multimodal wrapper family Dew reads, by its model_type (`WrapperFamily`): one declaration its
reader (`translate_wrapper_config`) and, where it has a layout, its writer read."""


def written_layout(family: str) -> WrapperLayout | None:
    """The release layout Dew writes a `family` wrapper in (`WRAPPER_FAMILIES`), None where it writes none."""
    found = WRAPPER_FAMILIES.get(family)
    return None if found is None else found.layout




def translate_wrapper_config(hf_config: Mapping[str, object]) -> WrapperFields:
    """Translate a multimodal wrapper into its decoder, tower and projector records.

    gemma3, llama4, gemma4, gemma4_unified, qwen3_5, qwen3_5_moe, gemma3n, muse_glimmer and
    decoder-family bundles translate. Records retain the decoder, tower, projector, image token ID
    and token count, and for Gemma 3n and Gemma 4 the optional audio tower, its embedder, the
    audio placeholder ID and Gemma 3n's fixed slots per clip. Gemma 4 Unified has neither tower: its
    embedders project vision patches and raw audio frames, either optional. Gemma 3n's
    embedders also embed their hard vocabulary ranges.
    """
    # A release verified to be a registered wrapper's code under a new type reads as that wrapper reads its
    # own (`_lineage.read_as`), its config one lineage.json verified (`_lineage.admitted` refuses others).
    hf_config = _lineage.read_as(hf_config)
    model_type = hf_config.get("model_type")
    read = None
    if isinstance(model_type, str):
        bundled = _bundled(model_type)
        found = WRAPPER_FAMILIES.get(model_type)
        read = found.read if found is not None else None if bundled is None else bundled.wrapper
    if read is None:
        found = structural_candidates(hf_config)
        refuse(f"model_type {model_type!r}", "no supported multimodal wrapper is registered for this model"
                + (f"; {_lineage.unverified(str(model_type), found[0][0], None)}" if found else ""))
    used = {"model_type"}
    record = read(hf_config, used)
    modeling_overrides(hf_config, record["text"], used)
    unknown = _unread(hf_config, used)
    if unknown:
        refuse(f"config fields {sorted(unknown)}",
                "the wrapper has no counterpart, so translating them would "
                "silently change the model")
    return record


def structural_candidates(hf_config: Mapping[str, object]) -> list[tuple[str, str, tuple[str, ...]]]:
    """The registered wrappers whose reader takes an unregistered wrapper's config under their own types,
    each with its text type and the fields it leaves unread, its text config's among them: candidates of
    a lineage (`dew._lineage`), which tools/lineage_reference.py verifies against the release's own code,
    and which a refusal names. Never a load: a match of fields and names says nothing of the code."""
    from dew.interop.decoder_parts import translate_family_config

    readers = {**{name: held.read for name, held in WRAPPER_FAMILIES.items()},
               **{name: family.wrapper for name, family in families().items()
                               if family.wrapper is not None}}
    found = []
    for kind, read in readers.items():
        layout = written_layout(kind)
        text_kind = layout.text_type if layout is not None and layout.text_type else f"{kind}_text"
        text = hf_config.get("text_config")
        unread: set[str] = set()
        renamed = {**hf_config, "model_type": kind,
                   **{key: {**section, "model_type": model_type}
                      for key, model_type in section_types(hf_config, kind).items()
                      if isinstance(section := hf_config[key], Mapping)}}
        if isinstance(text, Mapping):
            if text_kind not in families():
                continue
            text = {**text, "model_type": text_kind}
            try:
                _, unread = translate_family_config(text, families()[text_kind])
            except (ValueError, KeyError, TypeError):
                continue
            renamed["text_config"] = {key: value for key, value in text.items() if key not in unread}
        try:
            used = {"model_type"}
            read(renamed, used)
        except (ValueError, KeyError, TypeError):
            continue
        found.append((kind, text_kind, tuple(sorted({*unread, *_unread(renamed, used)}))))
    return found


def section_types(hf_config: Mapping[str, object], kind: str) -> dict[str, str]:
    """Each section of a release's wrapper config but its text config (`vision_config`) whose own type the
    release states otherwise than the wrapper `kind`'s config class declares that section's
    (`sub_configs`: Qwen4-MoE's `qwen4_moe_vision` where Qwen4-Exp's is `qwen4_exp_vision`), by the
    declared type: the type a candidate reads it under (`structural_candidates`, `dew._lineage.read_as`)."""
    from transformers import CONFIG_MAPPING, PretrainedConfig

    if kind not in CONFIG_MAPPING:
        return {}
    # A section declared by `AutoConfig` (any type, no config class) has no type of its own to read it under.
    declared = {key: sub.model_type for key, sub in CONFIG_MAPPING[kind].sub_configs.items()
                if isinstance(sub, type) and issubclass(sub, PretrainedConfig)}
    return {key: model_type for key, model_type in declared.items()
            if model_type and key != "text_config" and isinstance(section := hf_config.get(key), Mapping)
            and section.get("model_type") not in (None, model_type)}


def release_view(config: Mapping[str, object]) -> Mapping[str, object]:
    """A release's config as the family that reads it reads its own (`dew._lineage.read_as`): a verified
    lineage's release under its candidate's types, its fields admitted unread left out; any other as it
    is."""
    return _lineage.read_as(config)


class ReleaseRecord:
    """A loaded source's record of how its release was read (`dew.interop.Pretrained.lineage`)."""

    config: Mapping[str, object]
    released: Mapping[str, object] | None

    @property
    def lineage(self) -> Mapping[str, object]:
        """How the release was read beside its family's own reading of its own releases
        (`release_record`): of the release's own config (`released`) where the source holds a view of it,
        a wrapper's language model loaded alone, else of `config`."""
        return release_record(self.config if self.released is None else self.released)


def release_record(config: Mapping[str, object]) -> Mapping[str, object]:
    """How a release was read beside its family's own reading of its own releases (`Pretrained.lineage`):
    the fields it states that its reference reads nowhere, admitted unread (`release_unread`), and where it
    is a release of an unregistered type read through a registered family whose reading of it was verified
    against its own code (`dew._lineage`), tier 2, that family, the reference's transformers commit and the
    probe's evidence."""
    held = _lineage.admitted(config)
    return {**({} if held is None else held.record()), "unread": list(release_unread(config))}


def release_unread(config: Mapping[str, object]) -> tuple[str, ...]:
    """The fields a release states that its reference reads nowhere, admitted unread: its verified
    lineage's (`dew._lineage`) and its family's (`DecoderFamily.unread`), each it states, by its dotted
    path in its text config or its own."""
    text = config.get("text_config")
    held = text if isinstance(text, Mapping) else config

    def stated(path: str) -> bool:
        section: object = held
        for key in path.split("."):
            if not isinstance(section, Mapping) or key not in section:
                return False
            section = section[key]
        return True

    family = families().get(str(held.get("model_type")))
    named = {*_lineage.unread(config), *(family.unread if family is not None else ())}
    return tuple(sorted(path for path in named if stated(path) or path in config))


def language_model_name(name: str) -> str | None:
    """A wrapper checkpoint's language-model tensor `name` under its decoder's own (`wrapper_route`'s
    language model): one leading `model.` off, the released nesting, then `language_model.` off, its
    decoder's `model.` kept or restored (`model.language_model.` and `language_model.model.` both become
    `model.`) and its head's and prediction layers' names as they are; the head at the wrapper's root as it
    is. None for a tensor of none of them."""
    bare = name.removeprefix("model.")
    if bare.startswith("language_model."):
        return _language_model_tail(bare)
    return bare if bare == "lm_head.weight" else None


def _language_model_tail(bare: str) -> str:
    """A tensor under a wrapper's `language_model.` (`bare`, its leading `model.` off) under its decoder's
    own name (`language_model_name`)."""
    tail = bare.removeprefix("language_model.")
    return tail if tail.startswith(("model.", "lm_head.weight", "mtp.")) else f"model.{tail}"


def wrapper_route(name: str, record: WrapperFields) -> tuple[str, str]:
    """Return the wrapper component a source tensor belongs to, and its name there.

    A codec's sidecar of a weight (`codecs.SIDECARS`: its scales, its input scale, its packed codes)
    routes as its weight does, the head's beside the head. One leading `model.` comes off first, which
    is the released nesting. Gemma
    4 keeps its embedder under `embed_vision` and Qwen 3.5 its merger inside
    the vision model, so the projector prefix runs before the tower's. Gemma
    3n and Gemma 4 nest their audio encoder and embedder beside the vision
    ones; an audio tower stored under several roots (`TowerLayout.roots`,
    MiMo-V2.6's) keeps its names whole. A family that reads its media bundle
    whole keeps the decoder's tensors unprefixed.
    """
    from dew.interop.codecs import SIDECARS

    # A codec's sidecar (a weight's scales, its input scale, its packed codes) goes where its weight does.
    sidecar = next((suffix for suffix in SIDECARS if name.endswith(suffix)), None)
    if sidecar is not None:
        component, owner = wrapper_route(name[:-len(sidecar)] + ".weight", record)
        return component, owner.removesuffix(".weight") + sidecar
    tower_prefix = (None if record["tower"] is None else
                    tower_layout(_kind_name(record, "tower")).prefix)
    projector_prefix = (None if record["projector"] is None else
                        projector_layout(_kind_name(record, "projector")).prefix)
    audio = record.get("audio_projector") is not None
    audio_layout = (None if record.get("audio") is None
                    else layout_of(TOWER_LAYOUTS, towers[_kind_name(record, "audio")]))
    bundled = _bundled(record["model_type"])
    bare = name.removeprefix("model.")
    for prefix in record.get("unported", {}):
        if bare.startswith(prefix):
            return "unported", bare
    if bare.startswith(tuple(record.get("text_unprefixed", ()))):
        return "language_model", f"model.{bare}"
    if bare.startswith("language_model."):
        return "language_model", _language_model_tail(bare)
    for prefix in (projector_prefix,) if isinstance(projector_prefix, str) else projector_prefix or ():
        if bare.startswith(prefix):
            return "projector", bare[len(prefix):]
    if tower_prefix is not None and bare.startswith(tower_prefix):
        return "tower", bare[len(tower_prefix):]
    if audio_layout is not None and audio_layout.roots and bare.startswith(audio_layout.roots):
        return "audio_tower", bare
    if audio and bare.startswith("embed_audio."):
        return "audio_projector", bare[len("embed_audio."):]
    if record.get("audio") is not None and bare.startswith("audio_tower."):
        return "audio_tower", bare[len("audio_tower."):]
    if ((bare.startswith("mtp.") and wrapper(record["model_type"]).qwen35)
            or bare == "lm_head.weight"):
        return "language_model", bare
    if bundled is not None:
        return ("projector" if bare in bundled.wrapper_projector_names else "language_model"), bare
    raise ValueError(f"unknown tensor name {name!r}")


type Checked = Mapping[str, frozenset[str]]
"""Source names a load has already checked equal, each to its group (`checked_groups`): a reader
that meets two of one group takes them as equal without reading either again."""
NOTHING_CHECKED: Checked = MappingProxyType({})


def checked_groups(aliases: Collection[tuple[str, str]]) -> dict[str, frozenset[str]]:
    """`aliases`, each pair checked equal (`validate_source_aliases`), as each name's group."""
    return {name: group for group in alias_groups(aliases) for name in group}


def _renamed(checked: Checked, names: Mapping[str, str]) -> Checked:
    """`checked` under the local names `names` gives their source names."""
    local = {source: name for name, source in names.items()}
    return {local[name]: frozenset(local[member] for member in group if member in local)
            for name, group in checked.items() if name in local}


def _equal(read: Callable[[str], Stored], first: str, second: str, checked: Checked) -> bool:
    """Whether source tensors `first` and `second` hold equal values: known where `checked` joins
    them, else read and compared; of a load without its weights, whether their shapes and dtypes are
    (`valued`)."""
    return second in checked.get(first, frozenset()) or equal(read(first), read(second))


def refuse_unported(record: WrapperFields) -> None:
    """Refuse a whole load of a wrapper whose media components Dew has no port of (`WrapperFields.unported`),
    naming each and the language model alone a load takes (`text_only`)."""
    unported = record.get("unported", {})
    if unported:
        refuse(f"{record['model_type']}'s {', '.join(sorted(unported))}",
               f"{'; '.join(unported[prefix] for prefix in sorted(unported))}; text_only=True loads its "
               "language model alone")


def _wrapper_sources(names: Collection[str], read: Callable[[str], Stored], record,
                     checked: Checked = NOTHING_CHECKED):
    """Route source names once, checking any names that claim one local leaf.
    The table retains names, not decoded arrays, so read can be a codec accessor. A name of a component
    Dew has no port of refuses the whole load (`refuse_unported`).
    """
    return _sourced([(name, *wrapper_route(name, record)) for name in names], read, record, checked)


def _sourced(routed: Iterable[tuple[str, str, str]], read: Callable[[str], Stored], record,
             checked: Checked) -> tuple[dict[str, dict[str, str]], tuple[tuple[str, str], ...]]:
    """`_wrapper_sources` over names already routed, each `(name, group, local)` (`wrapper_route`)."""
    sources: dict[str, dict[str, str]] = {name: {} for name in (
        "language_model", "tower", "projector", "audio_tower", "audio_projector")}
    aliases: list[tuple[str, str]] = []
    for name, group, local in routed:
        if group == "unported":
            refuse_unported(record)
        previous = sources[group].get(local)
        if previous is not None:
            if not _equal(read, previous, name, checked):
                raise ValueError(f"{name} differs from {previous}, which names the same {group}/{local}")
            aliases.append((previous, name))
        sources[group][local] = name
    return sources, tuple(aliases)


def language_model_config(hf_config: Mapping[str, object]) -> Mapping[str, object]:
    """The config a wrapper's language model states as its text family's own checkpoint: the text_config
    typed as the wrapper's text model, with the wrapper's head policy, the dtype the wrapper states for
    it, and its family's causal-LM class where it names none. What the wrapper declares at its own
    scope governs its language model over the text_config: its modeling overrides (as
    `translate_wrapper_config` applies them), and the token ids generation reads at wrapper scope
    before the text config's (`generation_config`)."""
    text = dict(_text_config(hf_config))
    for field in ("torch_dtype", "dtype"):
        if field in hf_config and field not in text:
            text[field] = hf_config[field]
    for field in ("modeling_overrides", "eos_token_id", "pad_token_id", "bos_token_id"):
        if hf_config.get(field) is not None:
            text[field] = hf_config[field]
    family = families().get(_records.text(text["model_type"], "model_type"))
    if family is not None and "architectures" not in text:
        text["architectures"] = [family.architecture]
    return text


QUANTIZED_MODULE_LISTS = ("modules_to_not_convert", "ignore", "exclude_modules", "ignored_layers")
"""The quantization_config fields of the module selections the formats Dew reads state."""


def language_model_quantization(hf_config: Mapping[str, object], record: WrapperFields,
                                inventory: Callable[[], Collection[str] | None]
                                ) -> Mapping[str, object] | None:
    """A wrapper's quantization_config as its language model's text checkpoint states it: every module
    selection under the text family's names (`wrapper_route`), a tower's or a projector's modules left
    out. The selections are the lists (`QUANTIZED_MODULE_LISTS`), ModelOpt's per-layer table
    (`quantized_layers`, by its keys) and compressed-tensors' groups' `targets`. A name is renamed as its
    `.weight` routes; a pattern (`re:`, matched as compressed-tensors matches it, from a module name's
    start) is resolved over the wrapper's own modules, those of `inventory`'s tensor names, into the
    text names of the language model's it matches, as is a glob (`*`, `?`, `[`); an entry no wrapper
    module is named by (a class, as `Linear`) applies to either checkpoint alike and stays. ModelOpt's
    table is read per weight of the wrapper's inventory, each taking the longest key naming its module or
    a container of it, as the codec reads it (`_modelopt_algo`), and keyed by the text name of the
    language model's. The record
    is the wrapper's or its text_config's (`codecs.quantization_record`); None where it is ModelOpt's
    and no layer of the language model survives, which is a dense text checkpoint."""
    from dew.interop.codecs import quantization_record

    quantization = dict(_records.record(quantization_record(hf_config), "quantization_config"))
    listed: Collection[str] | None = None

    def names() -> Collection[str]:
        nonlocal listed
        if listed is None:
            listed = inventory()
            if listed is None:
                raise ValueError("text_only resolves a quantization selection over the wrapper's tensor "
                                 "names, which this checkpoint states nowhere before its weights load")
        return listed

    def wrapper_modules() -> list[str]:
        return sorted({name.rsplit(".", 1)[0] for name in names() if "." in name})

    def wrapper_weights() -> list[str]:
        return sorted(name.removesuffix(".weight") for name in names() if name.endswith(".weight"))

    def renamed(module: str) -> str | None:
        component, name = wrapper_route(f"{module}.weight", record)
        return name.removesuffix(".weight") if component == "language_model" else None

    def projected(entries: Sequence[str]) -> list[str]:
        out: list[str] = []
        for entry in entries:
            if entry.startswith("re:"):
                pattern = re.compile(entry[3:])
                out.extend(name for module in wrapper_modules() if pattern.match(module)
                           and (name := renamed(module)) is not None)
                continue
            if any(mark in entry for mark in "*?["):
                # A glob over module names (Inkling-2-Small-MXFP8's `model.llm.layers.*.attn.*`), matched
                # whole, `*` across dots, as the release's quantizer matches its modules_to_not_convert.
                out.extend(name for module in wrapper_modules() if fnmatch.fnmatchcase(module, entry)
                           and (name := renamed(module)) is not None)
                continue
            try:
                name = renamed(entry)
            except ValueError:  # no wrapper module's name: a class, or a format's own word
                out.append(entry)
                continue
            if name is not None:
                out.append(name)
        return list(dict.fromkeys(out))

    for field in QUANTIZED_MODULE_LISTS:
        if isinstance(quantization.get(field), list):
            quantization[field] = projected(_records.listed(quantization[field], field, read=_records.text,
                                                            what="module names"))
    if isinstance(quantization.get("quantized_layers"), Mapping):
        layers = {str(module): entry for module, entry in
                  _records.record(quantization["quantized_layers"], "quantized_layers").items()}

        # Each of the wrapper's weights takes the key the codec reads it by (`codecs.governing_layer`),
        # keyed by its text name.
        from dew.interop.codecs import governing_layer

        table: dict[str, object] = {}
        for module in wrapper_weights():
            key = governing_layer(module, layers)
            if key is not None and (name := renamed(module)) is not None:
                table[name] = layers[key]
        if not table:
            return None
        quantization["quantized_layers"] = table
    if isinstance(quantization.get("config_groups"), Mapping):
        groups = {}
        for group, entry in _records.record(quantization["config_groups"], "config_groups").items():
            held = dict(_records.record(entry, f"config_groups.{group}"))
            if isinstance(held.get("targets"), list):
                held["targets"] = projected(_records.listed(held["targets"], f"config_groups.{group}.targets",
                                                            read=_records.text, what="module names"))
            groups[group] = held
        quantization["config_groups"] = groups
    return quantization


def language_model_names(names: Collection[str], read: Callable[[str], Stored], record: WrapperFields,
                         checked: Checked = NOTHING_CHECKED) -> dict[str, str]:
    """Each tensor name of a wrapper's language model, as its text family reads it, to the wrapper's
    name of it (`wrapper_route`). The media towers' names are not among them, nor read, nor a bundle's
    decoder tensors that serve its media alone (`DecoderFamily.wrapper_media_suffixes`): only the
    language model's spellings of one tensor are compared."""
    # Each name routed once, its language model's local name read off that route, every name routed (an
    # unknown one refused) before any payload is read.
    own = [(name, "language_model", local) for name in names
           if (local := _language_local(name, record)) is not None]
    return _sourced(own, read, record, checked)[0]["language_model"]


def language_reads(name: str, record: WrapperFields) -> bool:
    """Whether a wrapper's language model reads its tensor `name` (`_language_local`), which a bundle's
    language model alone keeps the rest by (`bundle_media`)."""
    return _language_local(name, record) is not None


def _language_local(name: str, record: WrapperFields) -> str | None:
    """The language model's own name of a wrapper's tensor `name` where it reads it: one it routes to the
    language model (`wrapper_route`) that serves no media alone (a bundle's
    `DecoderFamily.wrapper_media_suffixes`); None where it does not. The one owner of that line, which a
    wrapper's language model reads by (`language_model_names`) and a bundle's language model alone keeps
    the rest by (`language_reads`)."""
    bundled = _bundled(record["model_type"])
    media = () if bundled is None else bundled.wrapper_media_suffixes
    group, local = wrapper_route(name, record)
    return local if group == "language_model" and not name.endswith(media) else None


def _text_aliases(names: Collection[str], read: Callable[[str], Stored], config,
                  tied_head_names: tuple[str, str] = ('lm_head.weight', 'model.embed_tokens.weight'),
                  checked: Checked = NOTHING_CHECKED) -> tuple[tuple[str, str], ...]:
    """Check tied-head/MTP values and return the verified source relationships.

    `tied_head_names` is the family's own spelling of the head and the
    embedding, which is not `lm_head.weight` everywhere: DeepSeek V4 stores
    its head as `head.weight`, so the depths that share it are checked
    against that tensor. A tied source that stores its one copy under the
    head's name alone has no second copy to check; the head fills the
    embedding (`DecoderFamily.source_path`).
    """
    head_name, embedding_name = tied_head_names
    aliases: list[tuple[str, str]] = []
    if config["tie_embeddings"] and head_name in names and embedding_name in names:
        if not _equal(read, head_name, embedding_name, checked):
            raise ValueError(f"tie_word_embeddings is set but {head_name} is not the "
                             "embedding it claims to copy")
        aliases.append((head_name, embedding_name))
    for name in names:
        parts = name.split(".")
        if (len(parts) >= 4 and parts[:2] == ["model", "layers"]
                and parts[3:] in (["embed_tokens", "weight"], ["shared_head", "head", "weight"])):
            shared = embedding_name if parts[3] == "embed_tokens" else head_name
            reference = shared if shared in names else head_name
            if reference == name:
                # This copy stands in for the trunk's embedding (`_tied_names`),
                # so it is the one the tree takes, not a copy of it.
                continue
            if reference not in names or not _equal(read, name, reference, checked):
                raise ValueError(f"{name} differs from {shared}, which the depth shares")
            aliases.append((name, reference))
    return tuple(aliases)


def _tied_names(family: "DecoderFamily", config, names: Collection[str]) -> tuple[str, str]:
    """Return the family's tied head and embedding, as this source spells them.

    A release need not name the embedding the way the family does: DeepSeek
    V4 ships `embed.weight` where an export of it writes
    `model.embed_tokens.weight`, and both read into the one embedding leaf.
    Where the family's own name is absent, the tensor whose parameter path
    is the embedding's stands in for it, so the tie is checked against the
    values the model would actually load.
    """
    head_name, embedding_name = family.tied_head_names
    if not config["tie_embeddings"] or head_name not in names or embedding_name in names:
        return head_name, embedding_name
    target = family.weight_path(embedding_name, config)
    if target is None:
        raise ValueError(f"{embedding_name} has no embedding parameter to tie")
    found = next((name for name in names if family.stored_path(name, config) == target), None)
    return head_name, embedding_name if found is None else found


def _denoiser_sources(names: Collection[str], read: Callable[[str], Stored], *,
                      text_only: bool, checked: Checked = NOTHING_CHECKED):
    """Return the shared text names, preferring the encoder as the weight map does.
    Alias-only inspection of a complete source leaves media validation to its
    own mapper; the text-only translator still refuses every unknown prefix.
    """
    text, conditioning, decoder = {}, {}, []
    aliases: list[tuple[str, str]] = []
    for name in names:
        if name.startswith("model.encoder.language_model."):
            text["model." + name[len("model.encoder.language_model."):]] = name
        elif name.startswith("model.decoder."):
            rest = name[len("model.decoder."):]
            if rest.startswith("self_conditioning."):
                conditioning[rest] = name
            else:
                local = "model." + rest
                text.setdefault(local, name)
                decoder.append((local, name))
        elif name == "lm_head.weight":
            text[name] = name
        elif text_only:
            raise ValueError(f"unknown tensor name {name!r}")
    for local, name in decoder:
        if text[local] == name:
            continue
        if not _equal(read, text[local], name, checked):
            raise ValueError(f"{local} differs between the encoder and the decoder, "
                             "which share their text weights")
        aliases.append((text[local], name))
    return text, conditioning, tuple(aliases)


def alias_groups(aliases: Collection[tuple[str, str]]) -> tuple[frozenset[str], ...]:
    """The source names `aliases` join, each pair one checked equality (`validate_source_aliases`), as
    groups: every spelling of one tensor together, however the pairs chain."""
    groups: dict[str, frozenset[str]] = {}
    for pair in aliases:
        joined = frozenset(pair).union(*(groups.get(name, frozenset()) for name in pair))
        groups.update(dict.fromkeys(joined, joined))
    return tuple(set(groups.values()))


def validate_source_aliases(names: Collection[str], read: Callable[[str], Stored],
                            config: Mapping[str, object], *, media: bool) -> tuple[tuple[str, str], ...]:
    """Return the pairs of source tensor names that hold equal values.

    `read` decodes one tensor at a time in FP32, so no whole-checkpoint FP32
    copy is built. The pairs are checked before any narrowing cast, so a
    quantized weight and its unquantized copy can share one leaf instead of
    rounding to different values. `media` is the loader's own reading of the
    source as a media wrapper, its decoder under text_config, which a
    registered family reading a nested config whole (Kimi K3) is not.
    """
    if config.get("model_type") == "diffusion_gemma":
        from dew.interop.diffusion_gemma import text_config
        text, _, aliases = _denoiser_sources(names, read, text_only=False)
        tied = _text_aliases(text, lambda name: read(text[name]), translate_config(text_config(config)))
        return aliases + tuple((text[a], text[b]) for a, b in tied)
    if media:
        record = translate_wrapper_config(config)
        sources, aliases = _wrapper_sources(names, read, record)
        text = sources["language_model"]
        tied = _text_aliases(text, lambda name: read(text[name]), record["text"])
        return aliases + tuple((text[a], text[b]) for a, b in tied)
    record = translate_config(config)
    # translate_config refused every model_type but a registered family's name, which
    # spells the tensors: Kimi K2.5 computes DeepSeek V3 under `language_model.` names.
    family = families()[_records.text(config.get("model_type"), "model_type")]
    return _text_aliases(names, read, record, _tied_names(family, record, names))


def source_depths(record: DecoderFields, model_type: str | DecoderFamily | None = None
                  ) -> Callable[[str], int | None]:
    """The prediction depth (or DSpark stage) each decoder source tensor belongs to, by its name, as
    its family, `model_type`'s or else its record's as `read_decoder` reads it, places it
    (`DecoderFamily.prediction_depth`), None for the trunk's; the family resolved once."""
    family = _family_for_config(record) if model_type is None else family_entry(model_type)
    return lambda name: family.prediction_depth(name, record)


def wrapper_source_depths(record: WrapperFields) -> Callable[[str], int | None]:
    """`source_depths` of a wrapper's tensors: its language model's, each routed as `wrapper_route`
    routes it, of the family `read_wrapper` reads it by; None for a tower's or a projector's."""
    language = source_depths(record["text"], language_family(record))

    def depth(name: str) -> int | None:
        component, local = wrapper_route(name, record)
        return language(local) if component == "language_model" else None

    return depth


def language_family(record: WrapperFields) -> DecoderFamily | None:
    """The family a wrapper's language model reads by: a family that reads its media bundle whole and
    names itself its text type reads its decoder too (Kimi K3's, a decoder no family's fields match);
    else None, the family the text record's fields match (`read_decoder`), DeepSeek V3's for Kimi
    K2.5's."""
    bundled = _bundled(record["model_type"])
    return bundled if bundled is not None and record["text_model_type"] == record["model_type"] else None


def read_wrapper(
    hf_tensors: Mapping[str, Stored],
    record: WrapperFields,
    *,
    param_dtype: str = "float32",
    lazy: bool = False,
    checked: Checked = NOTHING_CHECKED,
) -> tuple[Variables, tuple[Reading, ...], tuple[WeightLayout, ...]]:
    """Map wrapper weights into language, tower, projector and audio trees,
    and return them with the language model's readings (`read_decoder`),
    named as the language model reads them (`wrapper_route`'s local names),
    and the layouts the media readers placed their tensors by, under the
    source's own names, at their paths in the wrapper's collections. Each
    name routes by prefix (`wrapper_route`). The language half rides the
    text family's own map, including the top-level tied head copy, and the
    tower and projector halves ride theirs. `lazy` leaves the language
    model's leaves unread; the towers and projectors are small and read
    whole. `checked` names the spellings the load already checked equal.
    """
    sources, aliases = _wrapper_sources(hf_tensors, hf_tensors.__getitem__, record, checked)
    tables = {group: {local: hf_tensors[name] for local, name in held.items()}
              for group, held in sources.items()}
    language, readings = read_decoder(tables["language_model"], record["text"], language_family(record),
                                      param_dtype=param_dtype, lazy=lazy,
                                      checked=_renamed(checked, sources["language_model"]))
    variables = {"language_model": language}
    placed = {}
    if record["tower"] is not None:
        tower, tower_layouts = tower_variables(_kind_name(record, "tower"), tables["tower"],
                                                         param_dtype)
        projector, projector_layouts = projector_variables(
            _kind_name(record, "projector"), tables["projector"], param_dtype)
        variables.update(tower=tower, projector={"params": projector})
        placed.update(tower=tower_layouts, projector=nested(projector_layouts, 0, "params"))
    audio = record.get("audio")
    if audio is not None:
        encoder = towers.from_record(audio)
        # A Gemma tower's tensors are named under its own map; any other's sit where its family declares
        # (`dew.interop.towers`).
        variables["audio_tower"], placed["audio_tower"] = (
            audio_weights(tables["audio_tower"], encoder, param_dtype=param_dtype)
            if isinstance(encoder, (audio_nn.Gemma3nAudio, audio_nn.Gemma4Audio))
            else tower_variables(_kind_name(record, "audio"), tables["audio_tower"], param_dtype))
    if record.get("audio_projector") is not None:
        audio_projector, audio_layouts = projector_variables(
            _kind_name(record, "audio_projector"), tables["audio_projector"], param_dtype)
        variables["audio_projector"] = {"params": audio_projector}
        placed["audio_projector"] = nested(audio_layouts, 0, "params")
    # Each component's collections hold it under its own name in the wrapper's, and every
    # spelling the source stores of one tensor (`_wrapper_sources` checked them equal) writes
    # from its one leaf.
    spellings = checked_groups(aliases)

    def spelled(name: str) -> list[str]:
        return sorted(spellings.get(name, {name}))

    media = tuple(dataclasses.replace(layout, name=name)
                  for group, layouts in placed.items() for layout in nested(layouts, 1, group)
                  for name in spelled(sources[group][layout.name]))
    return variables, readings, media


def _stack_experts(params: LazyTree) -> None:
    """Stack per-expert `experts/K/projection` dicts, and a table's `shards/K/table` row shards, into
    `[E, ...]` leaves (`decoder_parts.expert_slot`).

    A checkpoint names one tensor per expert while the tree keeps one leaf
    per projection stacked on an expert dimension, so after the flat map
    each sparse layer's digit-keyed dicts stack in expert order. A layer
    whose experts do not form a dense `0..E-1` run refuses.
    """
    blocks = [(layer, block) for layer, block in params.items()
              if isinstance(block, dict) and layer.startswith('layers_')]
    # An MTP depth's block routes like the layer before it.
    for depth, block in params.items():
        nested = block.get('block') if isinstance(block, dict) else None
        if depth.startswith(('mtp_', 'dspark_')) and isinstance(nested, dict):
            blocks.append((depth, nested))
    slots = [(f'{layer}.{name}', slot, sliced) for layer, block in blocks for name, slot in block.items()
             if name in ('mlp', 'self_attn', 'engram') and isinstance(slot, dict) for sliced in SLICED]
    for layer, mlp, sliced in slots:
        experts = mlp.get(sliced)
        if not isinstance(experts, dict):
            continue
        if not any(index.isdigit() for index in experts):
            continue
        # The value experts' router sits beside their digit-keyed projections (`RoutedValues`).
        indices = sorted((index for index in experts if index.isdigit()), key=int)
        if ([int(index) for index in indices]
                != list(range(len(indices)))):
            raise ValueError(
                f"{layer} experts {indices} are not a dense 0..E-1 run")
        stacked: LazyTree = {}
        first = experts[indices[0]]
        if not isinstance(first, dict):
            raise ValueError(f"{layer} expert {indices[0]} is a tensor, not projections")
        kind = 'kernel' if sliced == 'experts' else 'embedding'
        for projection in first:
            leaves = []
            for index in indices:
                expert = experts[index]
                node = expert.get(projection) if isinstance(expert, dict) else None
                leaf = node.get(kind) if isinstance(node, dict) else None
                if not isinstance(leaf, SourceLeaf):
                    raise ValueError(f"{layer} {sliced} {index} has no {projection} {kind}")
                leaves.append(leaf)
            stacked[projection] = {kind: SourceLeaf.stack(leaves, f"{layer} {sliced}' {projection}")}
        mlp[sliced] = {**{name: node for name, node in experts.items() if not name.isdigit()}, **stacked}


def held_depths(fields: dict, params: Mapping[str, object]) -> None:
    """Set `fields` to build the prediction depths `params`, translated
    weights, hold. A released config names its depths whether or not its
    checkpoint holds them, and transformers builds and saves the trunk alone
    (re-saves of DeepSeek-V3 and Qwen3.5), so a checkpoint holding none of
    the depths its config names is the trunk it holds; one holding some
    loads them, and refuses a missing one."""
    if fields.get("num_nextn_predict_layers") and not any(str(name).startswith("mtp_") for name in params):
        # The trunk alone: no depth, nor the kinds and residual streams only depths build.
        dspark = fields.get("dspark")
        kept = {*fields.get("layer_types", ()),
                *([dspark["layer_type"]] if isinstance(dspark, Mapping) else [])}
        fields.update(num_nextn_predict_layers=0, mtp_layer_type=None, mtp_feedforward_type=None,
                      mtp_hyper_connections=None)
        if isinstance(fields.get("kinds"), Mapping):
            fields["kinds"] = {name: kind for name, kind in fields["kinds"].items() if name in kept}


def translate_weights(
    hf_tensors: Mapping[str, Stored],
    config: DecoderFields,
    model_type: str | DecoderFamily | None = None,
    *,
    param_dtype: str = "float32",
    lazy: bool = False,
    checked: Checked = NOTHING_CHECKED,
) -> Variables:
    """Map HF tensors into a CausalTransformer tree, with parameters in FP32 by
    default: `read_decoder`'s tree."""
    return read_decoder(hf_tensors, config, model_type, param_dtype=param_dtype, lazy=lazy,
                        checked=checked)[0]


def read_decoder(
    hf_tensors: Mapping[str, Stored],
    config: DecoderFields,
    model_type: str | DecoderFamily | None = None,
    *,
    param_dtype: str = "float32",
    lazy: bool = False,
    checked: Checked = NOTHING_CHECKED,
) -> tuple[Variables, tuple[Reading, ...]]:
    """Map HF tensors into a CausalTransformer tree, with parameters in FP32 by
    default, and return it with the readings it placed (`DecoderFamily.readings`),
    which the source's bindings are built from.

    Each tensor goes through its family's `prepare` and `packed` split and
    `weight_path`. A 2-D kernel is transposed from torch's [out, in] to
    Dense's [in, out], and per-expert tensors are stacked on an expert axis.

    A tied checkpoint also stores lm_head.weight as a copy of the embedding
    (Qwen3-0.6B does). The copy is checked and dropped, because the tree has one
    leaf for both, and a checkpoint whose "tied" head were a different matrix
    would otherwise load as a model that computes something else.

    `param_dtype` sets the storage dtype of floating parameters, separately from
    the compute dtype. Router and frozen state stay in FP32, and integer indices
    keep their own dtype. Each leaf is converted before its layout copy.

    With `lazy`, every leaf is a `SourceLeaf` over the stored tensors that is read
    and cast only when it is placed (`dew.interop.streaming`); `prepare` and an
    interleaved split still run here. Otherwise each leaf is read whole here.

    `model_type` names the source's own family when the caller read it from a
    config.json. Without it, the family comes from the record, which describes
    what the backbone would be built from, so it cannot tell apart two families
    that compute the same thing under different tensor names. Kimi K2.5's
    decoder, for example, is DeepSeek V3's computation nested under
    `language_model.`. A family that is no registered one, as a type verified from parts loads by
    (`dew.interop.parts.family`), is passed itself.
    """
    family = _family_for_config(config) if model_type is None else family_entry(model_type)
    # A tied head and a depth's embedding and head are checked copies of
    # tensors the tree already takes, so they are dropped here; any other
    # second tensor for a filled leaf is refused where it is placed.
    copies = {copy for copy, _ in _text_aliases(hf_tensors, hf_tensors.__getitem__, config,
                                                 _tied_names(family, config, hf_tensors), checked)}
    readings = family.readings(hf_tensors, config)
    # params is always a collection, mapped tensors or not. A checkpoint
    # whose every tensor maps to nothing is an empty tree.
    params: LazyTree = {}
    variables: LazyTree = {'params': params}
    for name, part in held_parts(readings).items():
        path = part.path
        if path is None or name in copies:
            continue
        stored = held(part.tensor)
        dtype = checkpoint_dtype(stored.dtype, param_dtype if path[0] == "params" else "float32", path=path)
        # The part's plan (`part_plan`): torch Linear holds [out, in]; a stacked expert kernel arrives
        # [E, in, out], which is the layout dew keeps. Each expert's slice goes in at its own path
        # until `_stack_experts` stacks them.
        plan = part_plan(part, stored, family)
        transposed = plan is not None and plan.order is not None
        insert(variables, path, SourceLeaf((stored,), dtype, transposed=transposed), name)
    _stack_experts(params)
    return (variables if lazy else materialize(variables)), readings


def translate_denoiser_weights(
    hf_tensors: Mapping[str, Stored],
    config: DecoderFields,
    *,
    param_dtype: str = "float32",
    lazy: bool = False,
    checked: Checked = NOTHING_CHECKED,
) -> Variables:
    """Map a DiffusionGemma text checkpoint into the shared tree plus self-conditioning.

    The encoder (`model.encoder.language_model.*`) and the decoder
    (`model.decoder.*`) share every text weight they have in common, so both
    prefixes route onto the one family map; where both name a leaf the values
    must agree, and a checkpoint whose halves differ refuses naming the leaf.
    The decoder's `self_conditioning.*` rides the module's own map in
    dew.nn.diffusion_gemma, and `lm_head.weight` lands untied or dropped by
    the family's tied-head rule. Vision and audio prefixes have no counterpart
    and raise ValueError with the tensor name.
    """
    from dew.interop.diffusion_gemma import translate_self_conditioning as translate_sc_weights

    text_names, sc_names, _ = _denoiser_sources(hf_tensors, hf_tensors.__getitem__, text_only=True,
                                                checked=checked)
    text = {local: hf_tensors[name] for local, name in text_names.items()}
    sc = {local: hf_tensors[name] for local, name in sc_names.items()}
    return {
        "text": translate_weights(text, config, param_dtype=param_dtype, lazy=lazy,
                                  checked=_renamed(checked, text_names)),
        "self_conditioning": {
            "params": translate_sc_weights(sc, param_dtype=param_dtype)
        },
    }


class ExportTokenizer(Protocol):
    """A tokenizer that writes its own HF files. The byte vocabulary has
    none, so it is recorded by name only."""

    def save_pretrained(self, directory: str, /) -> tuple[str, ...] | None:
        """Return the files it wrote, which transformers returns and this module does not read."""
        ...


GENERATION_DEFAULTS: Mapping[str, object] = MappingProxyType({"do_sample": True, "use_cache": True})
"""The generation_config.json an export writes when nothing names one: sampling
with the KV cache, which is what transformers' generate reads by default."""


def save_export_assets(
    directory,
    *,
    tokenizer: str | ExportTokenizer | None = None,
    generation_config: Mapping[str, object] | None = None,
    named: bool = True,
) -> None:
    """Write the tokenizer files and generation_config.json beside exported weights, where the release
    holds one (`generation_config`, None where its format holds none).

    Readers of the HF layout (transformers, llama.cpp and the runtimes on it) locate the
    vocabulary through tokenizer_config.json, so the tokenizer writes its own files here
    (`save_pretrained`) and the directory is the whole record of it: a name, a hub repo
    or a path on the machine that exported it, is recorded nowhere, and a
    `tokenizer_name` the source's generation config carried is dropped. A name is
    resolved through `tokenizer_for` from local files only. Dew's byte vocabulary has
    no files, so it alone is recorded, as `tokenizer_name: "byte"`; unless `named`,
    where the layout has no such field (or no generation config) and it is refused before anything is
    written.
    """
    byte = False
    writer: ExportTokenizer | None = None
    if isinstance(tokenizer, str):
        from dew.data.text import ByteTokenizer, tokenizer_for

        resolved = tokenizer_for(tokenizer, local_files_only=True)
        byte = isinstance(resolved, ByteTokenizer)
        writer = None if isinstance(resolved, ByteTokenizer) else resolved
    elif tokenizer is not None:
        writer = tokenizer
    if byte and (not named or generation_config is None):
        raise ValueError("the byte vocabulary has no tokenizer files, and this layout's "
                         "generation_config.json has no field to name it by; export a run trained "
                         "on a Hugging Face tokenizer")
    os.makedirs(directory, exist_ok=True)
    if writer is not None:
        # The tokenizer writes its files beside the directory, and each replaces its old one whole at
        # its own path (a processor's chat_templates/ among them), so an engine reading the directory
        # never reads one half written.
        with tempfile.TemporaryDirectory(prefix=".dew-", dir=directory) as staged:
            writer.save_pretrained(staged)
            for written in sorted(Path(staged).rglob("*")):
                if written.is_file():
                    target = Path(directory) / written.relative_to(staged)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(written, target)
    if generation_config is None:
        return
    values = dict(generation_config)
    values.pop('tokenizer_name', None)
    if byte:
        values['tokenizer_name'] = "byte"
    write_atomically(os.path.join(directory, GENERATION_CONFIG_FILE), json.dumps(values, indent=2))


def export_decoder_weights(model: CausalTransformer, variables: Mapping[str, object],
                           config: Mapping[str, object]) -> Mapping[str, np.ndarray]:
    """Encode whole native variables as canonical model.* / lm_head.* tensors.

    The family owns collection packing and any fused tensor geometry. A
    wrapper adds only its naming envelope after this shared inverse.

    A config that carries `tie_word_embeddings` is read exactly as the
    shared decoder reads it (`decoder_layout`), an explicit null included; only an absent key
    asks the family for its own default. A derived config therefore reaches
    its weight encoder without translating geometry that encoder may not
    support.
    """
    model_type = config.get('model_type')
    if not isinstance(model_type, str) or model_type not in families():
        raise ValueError(f'no decoder tensor encoder for model_type {model_type!r}')
    family = families()[model_type]
    tied = (bool(config['tie_word_embeddings']) if 'tie_word_embeddings' in config
            else _records.boolean(family.translate_config(config, set()).get('tie_embeddings'),
                       'tie_embeddings'))
    if tied != model.tie_embeddings:
        raise ValueError('tie_word_embeddings disagrees with the native model')
    return decoder_tensors(family, model, variables, {**config, 'tie_word_embeddings': tied})


def export_config(model) -> Mapping[str, object]:
    """Write a CausalTransformer's fields back into HF vocabulary as its family's config layout states
    them (`DecoderFamily.config`, the one its reader reads), refusing a model the config would read back
    as another computation (`refuse_lossy_export`)."""
    family = _family_of(model)
    exported = family.export_fields(model)
    chunked = sorted(name for name, kind in (model.kinds or {}).items() if kind.chunk is not None)
    if chunked and 'attention_chunk_size' not in exported:
        # Llama 4's attention_chunk_size is the one config field a chunk
        # goes back out under.
        raise ExportRefused(
            f"kinds {chunked} attend by chunk, which the {family.export_model_type} "
            f"config does not carry")
    config: dict[str, object] = {
        'model_type': family.export_model_type,
        'architectures': [family.architecture],
        # The release's own code, which `PretrainedDecoder.from_model` writes beside the export.
        **({} if family.release_code is None else {'auto_map': dict(family.release_code.auto_map)}),
        'use_cache': model.causal,
    }
    from dew.nn.mixers import AttentionMixer

    overrides = {}
    for name in set(model.per_layer_types):
        if (model.kind_of(name).mixer or model.mixer or AttentionMixer()).reads_blocks:
            overrides[name] = "block_bidirectional"
    if overrides:
        config["modeling_overrides"] = {"attention": overrides}
    defaulted = family.defaults.get('pad_token_id') is not None
    if family.padding_idx and (model.padding_idx is not None or defaulted):
        # An explicit null where the class defaults to a pad id, so that id takes no row the model trains.
        config['pad_token_id'] = model.padding_idx
    config.update(exported)
    written = {key: value for key, value in config.items()
               if value is not None or key == 'pad_token_id' or key in family.export_nulls}
    refuse_lossy_export(model, written)
    return written


NUMERICS_FIELDS = frozenset(field.name for field in dataclasses.fields(CausalTransformer)
                            if field.metadata.get(_records.NUMBERS))
"""A module's fields that say in what numbers it computes, not what (`dew._records.NUMBERS`): a
decoder's, and every part of a wrapper's (its towers, projections), which no export's config reads back
as fields."""

_RESOLVED: Mapping[str, Callable[[nn.Module], object]] = {
    "num_kv_heads": lambda model: model.kv_heads,
    # Each layer's width, which an unstated width (four times the residual's) and its export state alike
    # (ledger 3065).
    "mlp_features": lambda model: model.mlp_widths,
    "head_dim": lambda model: model.features_per_head,
    "layer_types": lambda model: model.per_layer_types,
    "kinds": lambda model: tuple(model.kind_of(kind) for kind in sorted(set(model.per_layer_types))),
    "partial_rotary_factor": lambda model: model.partial_rotary_factor or 1.0,
    "per_layer_input_vocab": lambda model: model.per_layer_input_vocab or model.vocab_size,
    "position_embedding_size": lambda model: (
        model.position_embedding_size or model.max_seq_len if model.position_embedding == "learned" else None
    ),
    "loop": lambda model: model.loop and dataclasses.replace(model.loop, backprop_steps=None),
    "context_length": lambda model: model.context_length or model.max_seq_len,
}
"""Fields whose None stands for a value the forward derives, spelled out, and
the loop without `backprop_steps`, which says how it trains."""


def refuse_lossy_export(model: nn.Module, config: Mapping[str, object]) -> None:
    """Refuse an exported config that reads back as a different computation.

    The config is translated again by the family it names, which is the
    reading the parity fixtures hold to transformers. A field the family's
    config does not carry comes back at the backbone default instead of the
    model's value, and the export would load in transformers, and here, as
    another model. The differing fields are named.
    """
    try:
        rebuilt = from_record(CausalTransformer, {**translate_config(config), 'dtype': model.dtype})
    except KeyError as error:
        raise ExportRefused(f"the {config['model_type']} config written for this model lacks {error}, which "
                            f"that family reads: this model's computation (its mixer or experts) has no "
                            f"exported config; no exported family carries it") from error
    except ValueError as error:
        raise ExportRefused(f"the {config['model_type']} config written for this model does not read back: "
                            f"{error}") from error
    refuse_rebuilt(model, rebuilt, str(config['model_type']))


def refuse_rebuilt(model: nn.Module, rebuilt: nn.Module, model_type: str) -> None:
    """Refuse a decoder whose written config reads back as `rebuilt`, another computation than `model`:
    another class (`refuse_another_class`), or fields that differ, which it names."""
    refuse_another_class(model, type(rebuilt), model_type)
    # Each field that says what the model computes (`registry.computing_fields`), read as `_RESOLVED` does.
    names = computing_fields(type(model))
    ours, theirs = ({name: _RESOLVED.get(name, operator.attrgetter(name))(held) for name in names}
                    for held in (model, rebuilt))
    lost = computing_differences(type(model), ours, theirs)
    if lost:
        raise ExportRefused(
            f"{sorted(lost)} would not survive an export as {model_type}: its config reads back "
            f"{', '.join(f'{name}={read!r}' for name, (_, read) in lost.items())} where this model has "
            f"{', '.join(f'{name}={held!r}' for name, (held, _) in lost.items())}, "
            "so transformers would compute "
            "another model; no exported family carries this computation"
        )


def refuse_another_class(model: nn.Module, built: type, model_type: str) -> None:
    """Refuse `model` where the config written for it reads back as another class (`built`) than the one
    Dew's wrappers of it wrap (an adapter's, a quantization's: `registry.wrapper_layers`): a subclass
    computes as its own code does, which no config states, whether or not it declares fields of its own,
    and its fields are no reading of the class the config builds (rows 15940 and 15974)."""
    held = wrapper_layers(type(model))[0]
    if held is not built:
        raise ExportRefused(
            f"a {held.__name__} would not survive an export as {model_type}: its config reads back a "
            f"{built.__name__}, which computes as its own code does, not as the {held.__name__}'s; "
            "no exported family carries this computation")


def _bundled(model_type: str) -> DecoderFamily | None:
    """The family that reads the media bundle released under `model_type`, or None."""
    family = families().get(model_type)
    return family if family is not None and family.wrapper is not None else None


_BUNDLE_MEDIA = ("vision_config", "audio_config")
"""The sections a media bundle's config names its towers in (`bundles`)."""


def sidecars(config: Mapping[str, object]) -> Mapping[str, str]:
    """The files beside a source's weights holding more of its registered family's tensors, each by the
    prefix its tensors are read under (`DecoderFamily.sidecars`); none for another source."""
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in families():
        return {}
    return family_entry(model_type).sidecars(config)


def bundles(config: Mapping[str, object]) -> bool:
    """Whether a source config is a media bundle its own decoder family reads
    whole (`DecoderFamily.wrapper`): one that names a tower (`_BUNDLE_MEDIA`), a section that states
    nothing naming none, as the releases' config classes read an empty one (MiMoV2Config's `{}`)."""
    model_type = config.get("model_type")
    return (isinstance(model_type, str) and _bundled(model_type) is not None
            and any(config.get(section) for section in _BUNDLE_MEDIA))


WHOLE_DECODER = ("text_only takes a media wrapper's language model; DiffusionGemma's decoder is its whole "
                 "model")
"""Why a text-only decoder of DiffusionGemma is refused (`decoder_config`, `Pretrained.load`)."""


def decoder_config(config: Mapping[str, object],
                   inventory: Callable[[], Collection[str] | None] = lambda: None) -> Mapping[str, object]:
    """A checkpoint's config as its decoder reads it, the one routing a load of its language model reads
    (`Pretrained.load(..., text_only=True)`) and a tool that builds a checkpoint's decoder (ledger 3006,
    3138): a media bundle its own family reads whole, without its vision_config (`bundle_text_config`);
    another wrapper's language model as its text family states it, the wrapper's head policy, dtype and
    overrides over its text_config (`language_model_config`), a quantized wrapper's module selection
    renamed with its tensors (`language_model_quantization`, over `inventory`'s tensor names); and any
    other config, a registered family's that reads its whole record among them (kimi_k25's), as it is.
    DiffusionGemma's decoder is its whole model, refused (`WHOLE_DECODER`). A release of a verified lineage
    is read as its candidate first (`_lineage.read_as`), the config whole being the one its lineage admits."""
    from dew.interop.codecs import source_quantization

    config = _lineage.read_as(config)
    if bundles(config):
        return bundle_text_config(config)
    if config.get("model_type") == "diffusion_gemma":
        raise ValueError(WHOLE_DECODER)
    if config.get("model_type") in families() or not carries_text(config):
        return config
    text = language_model_config(config)
    if source_quantization(config) is None:
        return text
    quantization = language_model_quantization(config, translate_wrapper_config(config), inventory)
    text = {key: value for key, value in text.items() if key != "quantization_config"}
    return text if quantization is None else {**text, "quantization_config": quantization}


def bundle_media(config: Mapping[str, object], names: Collection[str]) -> frozenset[str]:
    """The tensors `names` of a media bundle (`bundles`) its language model does not read: its towers' and
    projectors' (`wrapper_route`) and its decoder's that serve its media alone
    (`DecoderFamily.wrapper_media_suffixes`), which a load of its language model alone retains by name
    and writes back byte for byte: those its language model does not read (`language_reads`)."""
    record = translate_wrapper_config(config)
    return frozenset(name for name in names if not language_reads(name, record))


def bundle_text_config(config: Mapping[str, object]) -> Mapping[str, object]:
    """A media bundle's config as its family's text checkpoint states it: the same record without its
    towers' sections (`_BUNDLE_MEDIA`), the keys its towers alone read (`DecoderFamily.wrapper_placeholders`)
    and its folders' configs (`DecoderFamily.wrapper_folders`), which its decoder family reads as text
    alone; a release of a verified lineage read as its candidate first (`_lineage.read_as`), the config
    whole being the one its lineage admits."""
    config = _lineage.read_as(config)
    family = _bundled(_records.text(config["model_type"], "model_type"))
    own = () if family is None else (*family.wrapper_placeholders,
                                     *(folder_config(folder) for folder in family.wrapper_folders))
    left_out = (*_BUNDLE_MEDIA, *own)
    return {name: value for name, value in config.items() if name not in left_out}


@functools.cache
def families() -> dict[str, DecoderFamily]:
    """The single mutable name table, also used for registered source aliases, and the types of releases
    verified to be a registered family's code under a new name (`dew._lineage`), each by its
    family's entry."""
    held = {name: family for family in ENTRIES for name in family.model_types}
    return {**held, **{alias: held[candidate] for alias, candidate in _lineage.aliases().items()
                       if candidate in held}}


def family_entry(family: str | DecoderFamily) -> DecoderFamily:
    """A registered family by its name, or a family given itself (one assembled from parts)."""
    return family if isinstance(family, DecoderFamily) else families()[family]

def _family_of(fields: CausalTransformer) -> DecoderFamily:
    return next(family for family in ENTRIES if family.matches(fields))


def release_code(model: CausalTransformer) -> SourceCode | None:
    """The release whose own code is the exported family's reference (`DecoderFamily.release_code`),
    or None for a family transformers implements."""
    return _family_of(model).release_code


def _family_for_config(config: Mapping[str, object]) -> DecoderFamily:
    # Weight-path probes may state only a layer's fields, with no vocabulary.
    return _family_of(from_record(CausalTransformer, {'vocab_size': 0, **config, 'parent': None}))


def with_constants(variables: Variables, record: DecoderFields, directory: Path) -> Variables:
    """`variables` beside the `constants` entries the record's family derives
    from the source directory (`DecoderFamily.constants`)."""
    derived = _family_for_config(record).constants(directory, record)
    return {**variables, "constants": {**variables.get("constants", {}), **derived}} if derived else variables
