"""Gemma 3n's and Gemma 4's audio towers as a release stores them: their config's fields, read one way, and
their tensors' names, both ways (`TowerLayout`), for the models `dew.nn.audio` computes."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from types import MappingProxyType

from dew.interop.config_records import HF_METADATA
from dew.interop.layouts import SCALE, WEIGHT, Route, Table, mapped, modules, same
from dew.nn.audio import Gemma3nAudio, Gemma4Audio
from dew.registry import from_record

from .common import TowerLayout
from .gemma4 import CLIPS


def audio_config(record: Mapping[str, object]) -> Gemma3nAudio | Gemma4Audio:
    """Validate an HF audio record and retain every encoder computation field."""
    model_type = record.get("model_type")
    if model_type == "gemma3n_audio":
        cls = Gemma3nAudio
        other = {"vocab_size", "vocab_offset"}  # consumed by the shared multimodal embedder
    elif model_type == "gemma4_audio":
        cls = Gemma4Audio
        other = set()
    else:
        raise ValueError(f"audio model_type {model_type!r} is not supported")
    fields = {field.name for field in dataclasses.fields(cls)}
    unknown = (set(record) - fields - HF_METADATA - other
               - {key for key in record if key.startswith("_")})
    if unknown:
        raise ValueError(f"audio config fields {sorted(unknown)} have no counterpart")
    return from_record(cls, {key: value for key, value in record.items() if key in fields})


def _conformer(block: str, maps: Mapping[str, str], norms: tuple[str, ...], attention: str) -> Table:
    """A Conformer block's tensors, both ways: its maps, which hold no bias, its norms, and the per-head
    scale of its attention's queries, a leaf of its own."""
    stored, leaf = f"{block}.{{index}}.", f"{block}_{{index}}/"
    scale = f"{attention}.per_dim_scale"
    return Table(modules(maps, stored, leaf, tensors=WEIGHT),
                 modules(same(*norms), stored, leaf, tensors=SCALE),
                 Route(stored + scale, "params/" + leaf + scale.replace(".", "/")))


def _subsample(layer: str) -> Table:
    """The two strided convolutions the frames enter by, each under `layer` and its number, and the map from
    their channels to the encoder's width."""
    module = "subsample_conv_projection"
    stored, leaf = f"{module}.{layer}{{index}}.", f"{module}/{layer}{{index}}/"
    return Table(modules(same("conv"), stored, leaf, tensors=WEIGHT),
                 modules(same("norm"), stored, leaf, tensors=SCALE),
                 modules(same(f"{module}.input_proj_linear"), tensors=WEIGHT))


GEMMA3N_AUDIO = TowerLayout("audio_tower.", Table(_subsample("conv_"), _conformer(
    "conformer",
    same(*(f"attention.attn.{name}" for name in ("q_proj", "k_proj", "v_proj")),
         "attention.attn.relative_position_embedding.pos_proj", "attention.post",
         *(f"{ffw}.{layer}" for ffw in ("ffw_layer_start", "ffw_layer_end")
           for layer in ("ffw_layer_1", "ffw_layer_2")),
         "lconv1d.linear_start", "lconv1d.depthwise_conv1d", "lconv1d.linear_end"),
    ("attention.pre_attn_norm", "attention.post_norm", "norm", "lconv1d.pre_layer_norm", "lconv1d.conv_norm",
     *(f"{ffw}.{norm}" for ffw in ("ffw_layer_start", "ffw_layer_end")
       for norm in ("pre_layer_norm", "post_layer_norm"))),
    "attention.attn")))
"""Gemma 3n's audio tower, both ways (modeling_gemma3n.py, Gemma3nAudioEncoder)."""


_CLIPPED = same(*(f"self_attn.{name}" for name in ("q_proj", "k_proj", "v_proj", "post")),
                *(f"{feed}.{layer}" for feed in ("feed_forward1", "feed_forward2")
                  for layer in ("ffw_layer_1", "ffw_layer_2")),
                "lconv1d.linear_start", "lconv1d.linear_end")
"""Gemma 4's maps that may clip what they read and give, each a `linear` beside its bounds."""


GEMMA4_AUDIO = TowerLayout("audio_tower.", Table(
    _subsample("layer"),
    _conformer(
        "layers", {**{f"{name}.linear": f"{leaf}/linear" for name, leaf in _CLIPPED.items()},
                   **same("self_attn.relative_k_proj", "lconv1d.depthwise_conv1d")},
        ("norm_pre_attn", "norm_post_attn", "norm_out", "lconv1d.pre_layer_norm", "lconv1d.conv_norm",
         *(f"{feed}.{norm}" for feed in ("feed_forward1", "feed_forward2")
           for norm in ("pre_layer_norm", "post_layer_norm"))),
        "self_attn"),
    Route("layers.{index}.{map}.{clip}", "constants/layers_{index}/{map}/{clip}",
          MappingProxyType({"map": mapped(_CLIPPED), "clip": CLIPS})),
    modules(same("output_proj"))))
"""Gemma 4's audio tower, both ways, its clip bounds in `constants` (modeling_gemma4.py, Gemma4AudioModel)."""
