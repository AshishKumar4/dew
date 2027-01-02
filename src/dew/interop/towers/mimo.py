"""MiMo's vision tower and projector as a release stores them: their tensors' names and their
config's fields, both ways (`dew.interop.towers.common`), for the models `dew.nn.vision.mimo` computes."""

from collections.abc import Mapping

from dew import _records
from dew.interop.config_records import NativeFields, flag
from dew.interop.layouts import (
    SCALE,
    ConfigLayout,
    ConfigPart,
    Route,
    Table,
    block_routes,
    checked,
    config_fields,
    same,
    unplaced,
)
from dew.nn.vision.mimo import MiMoVision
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


def _resolved(vision: Mapping[str, object], used: set[str], record: NativeFields[MiMoVision]
              ) -> NativeFields[MiMoVision]:
    """Read the fields a config may leave out, each as what stands for it: the key heads as the heads, and, a
    null alike, the image channels as `in_chans`, no sinks, and no windowed block."""
    used.update((*_RESOLVED, "in_chans"))
    channels = vision.get("in_channels")
    record["num_key_value_heads"] = _records.integer(
        vision.get("num_key_value_heads", vision["num_heads"]), "num_key_value_heads")
    record["in_channels"] = _records.integer(
        vision.get("in_chans", 3) if channels is None else channels, "in_channels")
    record["use_sink"] = flag(vision, "use_sink", default=False)
    depth = _records.integer(vision["depth"], "depth")
    record["vit_window_attn_types"] = _records.integers(
        vision.get("vit_window_attn_types") or [-1] * depth, "vit_window_attn_types")
    return record


_RESOLVED = ("num_key_value_heads", "in_channels", "use_sink", "vit_window_attn_types")
"""The fields `_resolved` reads, each written under its own name."""


def _swiglu(vision: Mapping[str, object], record: NativeFields[MiMoVision]) -> None:
    """Refuse another activation than the release's silu, which names the trunk's SwiGLU."""
    activation_name(vision, ("silu",), "silu")


_MIMO_CONFIG = ConfigLayout(
    checked(_swiglu),
    config_fields(MiMoVision, "depth", "hidden_size", "intermediate_size", "num_heads", "patch_size",
                  "temporal_patch_size", qk_channels=64, spatial_merge_size=2, rms_norm_eps=1e-6,
                  fullatt_block_indexes=(), visual_token_window_size=-1),
    ConfigPart(_resolved, lambda tower: {name: getattr(tower, name) for name in _RESOLVED}, keys=_RESOLVED))
"""A MiMo-V2 vision_config's fields, both ways."""


def translate_mimo_vision_config(hf_config: Mapping[str, object]) -> Record:
    """A MiMo-V2 vision_config into a MiMoVision value's fields."""
    return {"class": "mimo", "fields": _MIMO_CONFIG.fields(MiMoVision, _vision_section(hf_config))}


def translate_mimo_projector_config(hf_config: Mapping[str, object], tower: Record,
                                    text_width: int) -> Record:
    """A MiMo-V2 wrapper's merger fields (`merger_projector`)."""
    return merger_projector(hf_config, tower, text_width, "mimo", bias=False)


MIMO_VISION = TowerLayout("visual.", _MIMO_ROUTES, shapes=PATCH_SHAPES, config=_MIMO_CONFIG)


# MiMo's merger stores no biases (MiMoVisionPatchMerger's released tensors).
MIMO_PROJECTOR = ProjectorLayout("visual.merger.", {
    "ln_q.weight": ("norm", "scale"), "mlp.0.weight": ("fc1", "kernel"), "mlp.2.weight": ("fc2", "kernel"),
}, strip="merger.")
