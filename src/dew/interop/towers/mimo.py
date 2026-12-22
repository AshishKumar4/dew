"""MiMo's vision tower and projector as a release stores them: their tensors' names and their
config's fields, both ways (`dew.interop.towers.common`), for the models `dew.nn.vision.mimo` computes."""

from collections.abc import Mapping

from dew import _records
from dew.interop.layouts import SCALE, Route, Table, block_routes, config_fields, same, unplaced
from dew.nn.vision.mimo import MiMoProjector, MiMoVision
from dew.registry import Record

from .common import (
    BLOCK_NORMS,
    ProjectorLayout,
    TowerLayout,
    _vision_section,
    activation_name,
    merger_projector,
)
from .vit import PATCH_CONVOLUTION, PATCH_SHAPES

_BLOCK_MAPS = {"attn.qkv": "self_attn/qkv_proj", "attn.proj": "self_attn/o_proj",
               **same("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}


_MIMO_ROUTES = Table(
    unplaced(r"merger\..+"), Route(PATCH_CONVOLUTION, "params/patch_embed/kernel"),
    Route("blocks.{index}.attn.sinks", "params/sinks_{index}"),
    block_routes(_BLOCK_MAPS, BLOCK_NORMS, norm=SCALE))
"""A MiMo ViT's tensor names past `visual.`, both ways; the merger maps with the projector."""


def translate_mimo_vision_config(hf_config: Mapping[str, object]) -> Record:
    """A MiMo-V2 vision_config into a MiMoVision value's fields. The trunk computes SwiGLU, as the
    release's silu names it, and no other activation."""
    vision = _vision_section(hf_config)
    activation_name(vision, ("silu",), "silu")
    depth = _records.integer(vision["depth"], "depth")
    stated = {"num_key_value_heads": vision["num_heads"], **vision,
              "vit_window_attn_types": vision.get("vit_window_attn_types") or [-1] * depth}
    return {"class": "mimo", "fields": _MIMO_CONFIG.fields(MiMoVision, stated)}


_MIMO_CONFIG = config_fields(
    MiMoVision, "depth", "hidden_size", "intermediate_size", "num_heads", "num_key_value_heads", "patch_size",
    "temporal_patch_size", "vit_window_attn_types", under={"in_channels": ("in_channels", "in_chans")},
    qk_channels=64, in_channels=3, spatial_merge_size=2, rms_norm_eps=1e-6, fullatt_block_indexes=(),
    use_sink=False, visual_token_window_size=-1)
"""A MiMo-V2 vision_config's fields, both ways."""


def translate_mimo_projector_config(hf_config: Mapping[str, object], text_width: int) -> Record:
    """A MiMo-V2 wrapper's merger fields (`merger_projector`)."""
    return merger_projector(hf_config, text_width, "mimo", bias=False)


MIMO_VISION = TowerLayout("visual.", _MIMO_ROUTES, shapes=PATCH_SHAPES, config=_MIMO_CONFIG)


# MiMo's merger stores no biases (MiMoVisionPatchMerger's released tensors).
MIMO_PROJECTOR = ProjectorLayout("visual.merger.", {
    "ln_q.weight": ("norm", "scale"), "mlp.0.weight": ("fc1", "kernel"), "mlp.2.weight": ("fc2", "kernel"),
}, strip="merger.")

TOWERS = {MiMoVision: MIMO_VISION}
"""Where each of these tower kinds' tensors sit in a media checkpoint (`dew.interop.towers.tower_layout`)."""


PROJECTORS = {MiMoProjector: MIMO_PROJECTOR}
"""Where each of these projector kinds' tensors sit in a media checkpoint
(`dew.interop.towers.projector_layout`)."""
