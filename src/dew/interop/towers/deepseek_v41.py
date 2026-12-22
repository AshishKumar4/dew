"""DeepSeek V4.1's vision tower and projector as a release stores them: their tensors' names and their
config's fields, both ways (`dew.interop.towers.common`), for the models
`dew.nn.vision.deepseek_v41` computes."""

from collections.abc import Mapping

from dew import _records
from dew.interop.config_records import NativeFields
from dew.interop.layouts import (
    SCALE,
    ConfigLayout,
    Table,
    block_routes,
    checked,
    config_fields,
    tensor_routes,
)
from dew.nn.vision.deepseek_v41 import DeepseekV41Projector, DeepseekV41Vision
from dew.registry import Record

from .common import BLOCK_NORMS, ProjectorLayout, TowerLayout, _vision_section, rope_part

# A block's maps as the decoder block names them (`block_routes`).
_BLOCK_MAPS = {"attn.wqkv": "self_attn/qkv_proj", "attn.wo": "self_attn/o_proj",
               "mlp.w1": "mlp/gate_up_proj", "mlp.w2": "mlp/down_proj"}


_DEEPSEEK_V41_VISION_TENSORS = {
    "patch_embed.proj.weight": ("patch_embed", "kernel"),
    "patch_embed.proj.bias": ("patch_embed", "bias"),
    "norm.weight": ("post_norm", "scale"),
}


_DEEPSEEK_V41_ROUTES = Table(*tensor_routes(_DEEPSEEK_V41_VISION_TENSORS),
                             block_routes(_BLOCK_MAPS, BLOCK_NORMS, norm=SCALE))
"""A DeepSeek-V4.1 ViT's tensor names past `vision.`, both ways."""


def translate_deepseek_v41_vision_config(hf_config: Mapping[str, object]) -> Record:
    """A DeepSeek-V4.1 vision_config into a DeepseekV41Vision value's fields.

    The image-size fields (max_image_tokens, min_pixels, max_wh_ratio) plan
    the processor's resize and the downsample ratio is the aligner's, so the
    trunk reads neither.
    """
    vision = _vision_section(hf_config)
    if vision.get("model_type", "deepseek_v41_vision") != "deepseek_v41_vision":
        raise ValueError(f"vision model_type {vision.get('model_type')!r} is not DeepSeek-V4.1's ViT")
    return {"class": "deepseek_v41", "fields": _CONFIG.fields(DeepseekV41Vision, vision)}


def _whole_heads(vision: Mapping[str, object], record: NativeFields[DeepseekV41Vision]) -> None:
    trunk = record.value
    width, heads = trunk.hidden_size, trunk.num_attention_heads
    if width % heads or (width // heads) % 4:
        raise ValueError(f"hidden_size {width} over {heads} heads leaves no head width the 2D rotary "
                         "splits into height and width pairs")


_CONFIG = ConfigLayout(
    config_fields(DeepseekV41Vision, "num_hidden_layers", "hidden_size", "num_attention_heads",
                  "intermediate_size", "patch_size"),
    rope_part(10000.0), checked(_whole_heads))
"""A DeepSeek-V4.1 vision_config's fields, both ways."""


def translate_deepseek_v41_projector_config(hf_config: Mapping[str, object],
                                            text_width: int) -> Record:
    """DeepSeek-V4.1's aligner fields: the ViT width, its downsample ratio and
    the decoder width its rows and span vectors enter."""
    vision = _vision_section(hf_config)
    return {
        "class": "deepseek_v41", "fields": {
        "vision_width": _records.integer(vision["hidden_size"], "hidden_size"),
        "downsample_ratio": _records.integer(vision.get("downsample_ratio", 3), "downsample_ratio"),
        "out_width": int(text_width),
    }}


DEEPSEEK_V41_VISION = TowerLayout("vision.", _DEEPSEEK_V41_ROUTES, config=_CONFIG,
                                  model_type="deepseek_v41_vision")


# The aligner's maps under its `aligner.` prefix, and the span's learned vectors, which the release
# keeps at its top level (model.py:1215-1222).
DEEPSEEK_V41_PROJECTOR = ProjectorLayout("aligner.", {
    "w1.weight": ("w1", "kernel"), "w1.bias": ("w1", "bias"),
    "w2.weight": ("w2", "kernel"), "w2.bias": ("w2", "bias"),
    "image_start": ("image_start",), "image_newline": ("image_newline",), "image_end": ("image_end",),
})

TOWERS = {DeepseekV41Vision: DEEPSEEK_V41_VISION}
"""Where each of these tower kinds' tensors sit in a media checkpoint (`dew.interop.towers.tower_layout`)."""


PROJECTORS = {DeepseekV41Projector: DEEPSEEK_V41_PROJECTOR}
"""Where each of these projector kinds' tensors sit in a media checkpoint
(`dew.interop.towers.projector_layout`)."""
