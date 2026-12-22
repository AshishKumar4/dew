"""SigLIP and Gemma 3's vision tower and projector as a release stores them: their tensors' names and their
config's fields, both ways (`dew.interop.towers.common`), for the models `dew.nn.vision.siglip` computes."""

from __future__ import annotations

from collections.abc import Mapping

from dew import _records
from dew.interop.layouts import (
    ConfigLayout,
    ConfigPart,
    Table,
    block_routes,
    config_fields,
    tensor_routes,
    unplaced,
)
from dew.interop.text_encoders import CLIP_LAYER_MAPS, CLIP_LAYER_NORMS
from dew.nn.text_encoders import TOWER_ACTIVATIONS
from dew.nn.vision.siglip import GemmaProjector, SiglipVision
from dew.registry import Record

from .common import HF_DEPTHS, ProjectorLayout, TowerLayout, _vision_section, activation_field, side_field

_SIGLIP_TENSORS = {
    "embeddings.patch_embedding.weight": ("patch_embed", "kernel"),
    "embeddings.patch_embedding.bias": ("patch_embed", "bias"),
    "embeddings.position_embedding.weight": ("position_table", "embedding"),
    "post_layernorm.weight": ("post_norm", "scale"),
    "post_layernorm.bias": ("post_norm", "bias"),
}


_SIGLIP_ROUTES = Table(unplaced(r"embeddings\.position_ids|head\..+"), *tensor_routes(_SIGLIP_TENSORS),
                       block_routes(CLIP_LAYER_MAPS, CLIP_LAYER_NORMS, prefix="encoder.layers"))
"""A SigLIP trunk's tensor names, both ways. position_ids is an arange buffer, not a parameter; the
attention pooling head some checkpoints carry maps to nothing, the Gemma path reading the trunk
sequence alone."""


GEMMA_PROJECTOR_TENSORS = {
    "mm_soft_emb_norm.weight": ("mm_soft_emb_norm", "scale"),
    "mm_input_projection_weight": ("mm_input_projection", "kernel"),
}
"""The Gemma 3 projector's tensors past `multi_modal_projector.`, each to its leaf."""


def translate_siglip_vision_config(hf_config: Mapping[str, object]) -> Record:
    """A SiglipVisionConfig into a SiglipVision value's fields.

    Reads the vision_config of a multimodal wrapper or a bare vision config.
    Only square images map, and an activation the trunk does not compute
    (`TOWER_ACTIVATIONS`) refuses with its name. Dropout, which the eval trunk
    never applies, is left unread.
    """
    fields = _SIGLIP_CONFIG.fields(SiglipVision, _vision_section(hf_config))
    return {"class": "siglip", "fields": fields}


_SIGLIP_CONFIG = ConfigLayout(
    config_fields(SiglipVision, "hidden_size", "intermediate_size", "num_layers", "num_heads",
                  under=HF_DEPTHS, num_channels=3, layer_norm_eps=1e-6),
    side_field("image_size", 224), side_field("patch_size", 16),
    activation_field(TOWER_ACTIVATIONS, "gelu_pytorch_tanh", "hidden_act", "hidden_activation"),
    # The pooling head some releases carry, which the trunk does not compute with: a written tower has none.
    ConfigPart(lambda vision, used, record: (used.add("vision_use_head"), record)[1],
               lambda tower: {"vision_use_head": False}))
"""A SiglipVisionConfig's fields, both ways."""


def translate_gemma_projector_config(vision: Mapping[str, object], text_width: int,
                                     mm_tokens_per_image: object) -> Record:
    """A Gemma wrapper's projector fields: decoder width, grids."""
    if isinstance(mm_tokens_per_image, bool) or not isinstance(mm_tokens_per_image, int):
        raise ValueError(
            f"mm_tokens_per_image is {mm_tokens_per_image!r}, the soft-token count "
            "is an int")
    side = int(mm_tokens_per_image ** 0.5)
    if side * side != mm_tokens_per_image:
        raise ValueError(
            f"mm_tokens_per_image ({mm_tokens_per_image}) is not a square, this "
            "projector pools a grid into a grid")
    patches = _records.integer(vision["image_size"], "image_size") // _records.integer(
        vision["patch_size"], "patch_size"
    )
    if patches % side:
        raise ValueError(
            f"{patches} patches per side do not split over {side} soft tokens per side")
    return {
        "class": "gemma", "fields": {
        "text_width": int(text_width),
        "patches_per_side": patches,
        "tokens_per_side": side,
        "norm_eps": _records.number(vision.get("layer_norm_eps", 1e-6), "layer_norm_eps"),
    }}


SIGLIP_VISION = TowerLayout("vision_tower.", _SIGLIP_ROUTES, config=_SIGLIP_CONFIG,
                                      model_type="siglip_vision_model")


GEMMA_PROJECTOR = ProjectorLayout("multi_modal_projector.", GEMMA_PROJECTOR_TENSORS,
                                            kept=frozenset({"mm_input_projection_weight"}), complete=True)

TOWERS = {SiglipVision: SIGLIP_VISION}
"""Where each of these tower kinds' tensors sit in a media checkpoint (`dew.interop.towers.tower_layout`)."""


PROJECTORS = {GemmaProjector: GEMMA_PROJECTOR}
"""Where each of these projector kinds' tensors sit in a media checkpoint
(`dew.interop.towers.projector_layout`)."""
