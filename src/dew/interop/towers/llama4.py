"""Llama 4's vision tower and projector as a release stores them: their tensors' names and their
config's fields, both ways (`dew.interop.towers.common`), for the models `dew.nn.vision.llama4` computes."""

from collections.abc import Mapping

from dew import _records
from dew.interop.layouts import ConfigLayout, Table, block_routes, config_fields, same, tensor_routes
from dew.nn.vision.llama4 import Llama4Projector, Llama4Vision
from dew.registry import Record

from .common import (
    HF_DEPTHS,
    ProjectorLayout,
    TowerLayout,
    _vision_section,
    attention_maps,
    rope_part,
    side_field,
)

_LLAMA4_VISION_TENSORS = {
    "patch_embedding.linear.weight": ("patch_embed", "kernel"),
    "class_embedding": ("class_token",),
    "positional_embedding_vlm": ("position_table", "embedding"),
    "layernorm_pre.weight": ("pre_norm", "scale"),
    "layernorm_pre.bias": ("pre_norm", "bias"),
    "layernorm_post.weight": ("post_norm", "scale"),
    "layernorm_post.bias": ("post_norm", "bias"),
    "vision_adapter.mlp.fc1.weight": ("vision_adapter", "fc1", "kernel"),
    "vision_adapter.mlp.fc2.weight": ("vision_adapter", "fc2", "kernel"),
}


_LLAMA4_ROUTES = Table(*tensor_routes(_LLAMA4_VISION_TENSORS),
                       block_routes({**attention_maps(output="o_proj"), "mlp.fc1": "mlp/up_proj",
                                     "mlp.fc2": "mlp/down_proj"},
                                    same("input_layernorm", "post_attention_layernorm"),
                                    prefix="model.layers"))
"""A Llama 4 trunk's tensor names, both ways."""


def translate_llama4_vision_config(hf_config: Mapping[str, object]) -> Record:
    """A Llama4VisionConfig into a Llama4Vision value's fields.

    Reads the vision_config of a wrapper or a bare vision config. The feature
    selection defaults to the last layer; the concatenated-layer strategy has
    no counterpart and refuses. Rope reads the nested spelling transformers
    writes or the flat theta the released Scout carries.
    """
    vision = _vision_section(hf_config)
    if vision.get("vision_feature_select_strategy", "default") != "default":
        raise ValueError(
            f"vision_feature_select_strategy "
            f"{vision.get('vision_feature_select_strategy')!r} concatenates layers "
            "this trunk never builds")
    if vision.get("vision_feature_layer", -1) not in (-1, None):
        raise ValueError(
            f"vision_feature_layer {vision.get('vision_feature_layer')!r} reads a "
            "middle layer this trunk never returns")
    if vision.get("multi_modal_projector_bias", False):
        raise ValueError("multi_modal_projector_bias=True needs a projector bias this map lacks")
    output_dim = _records.integer(
        vision.get("vision_output_dim", vision.get("projector_output_dim", 0)), "vision_output_dim"
    )
    if output_dim != _records.integer(vision.get("projector_output_dim", output_dim), "projector_output_dim"):
        raise ValueError(
            f"vision_output_dim ({output_dim}) disagrees with projector_output_dim "
            f"({vision.get('projector_output_dim')}), the adapter's width")
    return {"class": "llama4", "fields": _LLAMA4_CONFIG.fields(Llama4Vision, vision)}


_LLAMA4_CONFIG = ConfigLayout(
    config_fields(Llama4Vision, "hidden_size", "intermediate_size", "num_layers", "num_heads",
                  "projector_input_dim", "projector_output_dim",
                  under={**HF_DEPTHS, "layer_norm_eps": ("norm_eps", "layer_norm_eps")},
                  patch_size=14, num_channels=3, layer_norm_eps=1e-5, pixel_shuffle_ratio=0.5),
    side_field("image_size", 336), rope_part(10000.0),
    # The adapter's width, which the vision output's width states again.
    config_fields(Llama4Vision, "projector_output_dim",
                  under={"projector_output_dim": ("vision_output_dim", "projector_output_dim")}))
"""A Llama4VisionConfig's fields, both ways."""


def translate_llama4_projector_config(text_width: int) -> Record:
    """A Llama 4 wrapper's projector fields: the text width."""
    return {"class": "llama4", "fields": {"text_width": int(text_width)}}


LLAMA4_VISION = TowerLayout("vision_model.", _LLAMA4_ROUTES, config=_LLAMA4_CONFIG,
                                      model_type="llama4_vision_model")


LLAMA4_PROJECTOR = ProjectorLayout("multi_modal_projector.",
                                             {"linear_1.weight": ("linear", "kernel")})

TOWERS = {Llama4Vision: LLAMA4_VISION}
"""Where each of these tower kinds' tensors sit in a media checkpoint (`dew.interop.towers.tower_layout`)."""


PROJECTORS = {Llama4Projector: LLAMA4_PROJECTOR}
"""Where each of these projector kinds' tensors sit in a media checkpoint
(`dew.interop.towers.projector_layout`)."""
