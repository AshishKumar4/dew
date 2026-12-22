"""MoonViT's vision tower and projector as a release stores them: their tensors' names and their
config's fields, both ways (`dew.interop.towers.common`), for the models `dew.nn.vision.moonvit` computes."""

from collections.abc import Mapping

from dew import _records
from dew.interop.config_records import NativeFields
from dew.interop.layouts import (
    ConfigField,
    ConfigLayout,
    ConfigPart,
    Route,
    Table,
    block_routes,
    checked,
    config_fields,
    tensor_routes,
)
from dew.nn.vision.moonvit import MoonViT, MoonViTProjector, MoonViTProjectorV2
from dew.registry import Record

from .common import ProjectorLayout, TowerBase, TowerLayout, _vision_section, rope_base, square_side
from .vit import PATCH_CONVOLUTION

_POSITIONS = "patch_embed.pos_emb.weight"
"""The learned position table, `[height, width, features]` as the release stores it."""


_TENSORS = {"patch_embed.proj.bias": ("patch_embed", "bias"),
            "encoder.final_layernorm.weight": ("post_norm", "scale"),
            "encoder.final_layernorm.bias": ("post_norm", "bias")}


_MOONVIT_ROUTES = Table(
    Route(PATCH_CONVOLUTION, "params/patch_embed/kernel"),
    Route(_POSITIONS, "params/position_table/embedding"),
    *tensor_routes(_TENSORS),
    block_routes({"wqkv": "self_attn/qkv_proj", "wo": "self_attn/o_proj", "mlp.fc0": "mlp/up_proj",
                  "mlp.fc1": "mlp/down_proj"},
                 {"norm0": "input_layernorm", "norm1": "post_attention_layernorm"}, prefix="encoder.blocks"))
"""A MoonViT trunk's tensor names past `vision_tower.`, both ways; the patch convolution and the position
table fold into matrices on read and recover their stored shapes on export."""


def _patch(tower: TowerBase) -> tuple[int, ...]:
    assert isinstance(tower, MoonViT)
    return tower.vt_hidden_size, 3, tower.patch_size, tower.patch_size


def _positions(tower: TowerBase) -> tuple[int, ...]:
    assert isinstance(tower, MoonViT)
    side = tower.init_pos_emb_height
    return side, side, tower.vt_hidden_size


_SPELLINGS = {name: (name, other) for name, other in (
    ("vt_hidden_size", "hidden_size"), ("vt_intermediate_size", "intermediate_size"),
    ("vt_num_attention_heads", "num_attention_heads"), ("vt_num_hidden_layers", "num_hidden_layers"),
    ("init_pos_emb_height", "pos_emb_height"), ("init_pos_emb_time", "pos_emb_time"))}
"""MoonViT's vision_config fields under the release's names and, where transformers' port
(`Kimi_K25VisionConfig`) spells one otherwise, under its; either reads the same checkpoint."""


def _check(vision: Mapping[str, object], record: NativeFields[MoonViT]) -> None:
    """Refuse a trunk MoonViT is not: a value beside `_FIXED`'s, or another rotary base."""
    for keys, value in _FIXED.items():
        stated = next((vision[key] for key in keys if key in vision), value)
        if stated != value:
            raise ValueError(f"vision_config {keys[0]} {stated!r} is not MoonViT's {value!r} here")
    if rope_base(vision, 10000.0, axial=True) != 10000.0:
        raise ValueError("MoonViT's rotary turns at a base of 10000")


def _square_table(vision: Mapping[str, object], used: set[str], record: NativeFields[MoonViT]
                  ) -> NativeFields[MoonViT]:
    """Read the position table's width, which this trunk holds as its height."""
    used.update(_TABLE_WIDTH)
    height = record["init_pos_emb_height"]
    if next((vision[key] for key in _TABLE_WIDTH if key in vision), height) != height:
        raise ValueError("MoonViT's position table resamples here as a square only")
    return record


_TABLE_WIDTH = ("init_pos_emb_width", "pos_emb_width")
"""The position table's width under the release's name and transformers'."""


_FIXED = {("merge_type",): "sd2_tpool", ("pos_emb_type",): "divided_fixed",
          ("video_attn_type",): "spatial_temporal", ("mlp_type",): "mlp2",
          ("activation_func", "hidden_act"): "gelu_pytorch_tanh"}
"""What the trunk computes and its config may state again: the 2x2 temporally pooled merge, divided fixed
positions, spatio-temporal attention and the tanh-GELU feed-forward."""

_CONFIG = ConfigLayout(
    config_fields(MoonViT, "vt_hidden_size", "vt_intermediate_size", "vt_num_attention_heads",
                  "vt_num_hidden_layers", under=_SPELLINGS, patch_size=14, init_pos_emb_height=64,
                  init_pos_emb_time=4, pos_emb_interpolation_mode="bicubic", qkv_hidden_size=None,
                  attn_bias=True, linear_bias=True, patch_embed_proj_bias=True, norm_type="layernorm"),
    ConfigField("merge_kernel_size", "merge_kernel_size", 2, parse=square_side,
                spell=lambda side: [side, side]),
    ConfigPart(_square_table, lambda tower: {_TABLE_WIDTH[0]: tower.init_pos_emb_height}, keys=_TABLE_WIDTH),
    checked(_check))
"""A Kimi K2.5 or K3 vision_config's fields, both ways."""


def translate_moonvit_config(hf_config: Mapping[str, object]) -> Record:
    """A Kimi K2.5 or K3 vision_config, the release's or transformers' (`_SPELLINGS`), into a MoonViT
    value's fields, refusing what the trunk does not compute (`_check`)."""
    return {"class": "moonvit", "fields": _CONFIG.fields(MoonViT, _vision_section(hf_config))}


def translate_moonvit_projector_config(hf_config: Mapping[str, object], text_width: int) -> Record:
    """A Kimi K2.5 or K3 wrapper's projector fields (`mm_projector_type` 'patchmerger', K2.5's
    `PatchMergerMLP`, or 'patchmergerv2', K3's `PatchMergerMLPV2`): the merge block's width in and out of
    its first map, the decoder's out of its second, as the release's vision_config states them
    (`mm_hidden_size`, `projector_ln_eps`) or transformers' wrapper config (`projection_hidden_size`,
    `projection_layer_norm_eps`)."""
    vision = _vision_section(hf_config)
    kind = vision.get("mm_projector_type", "patchmerger")
    if kind not in ("patchmerger", "patchmergerv2"):
        raise ValueError(f"mm_projector_type {kind!r} is neither patch merger read here")
    width = _records.integer(vision.get("mm_hidden_size", hf_config.get("projection_hidden_size")),
                             "mm_hidden_size")
    merge = _records.integers(vision.get("merge_kernel_size", [2, 2]), "merge_kernel_size")[0]
    if _records.integer(vision.get("text_hidden_size", text_width), "text_hidden_size") != text_width:
        raise ValueError(f"vision_config text_hidden_size is not the decoder's width {text_width}")
    eps = vision.get("projector_ln_eps", hf_config.get("projection_layer_norm_eps", 1e-5))
    # K3's merger norms after its unbiased maps, and not before them (`MoonViTProjectorV2`).
    after = {"norm": False, "bias": False, "post_norm": True} if kind == "patchmergerv2" else {}
    return {"class": "moonvit_v2" if after else "moonvit", "fields": {
        "hidden_size": width, "spatial_merge_size": merge, "width": width * merge ** 2,
        "out_width": text_width, "norm_eps": _records.number(eps, "projector_ln_eps"), "activation": "gelu",
        **after}}


MOONVIT = TowerLayout("vision_tower.", _MOONVIT_ROUTES, config=_CONFIG,
                      shapes={PATCH_CONVOLUTION: _patch, _POSITIONS: _positions})


MOONVIT_PROJECTOR = ProjectorLayout("mm_projector.", {
    "pre_norm.weight": ("norm", "scale"), "pre_norm.bias": ("norm", "bias"),
    "proj.0.weight": ("fc1", "kernel"), "proj.0.bias": ("fc1", "bias"),
    "proj.2.weight": ("fc2", "kernel"), "proj.2.bias": ("fc2", "bias"),
})


MOONVIT_PROJECTOR_V2 = ProjectorLayout("mm_projector.", {
    "proj.0.weight": ("fc1", "kernel"), "proj.2.weight": ("fc2", "kernel"),
    "post_norm.weight": ("post_norm", "scale"),
})

TOWERS = {MoonViT: MOONVIT}
"""Where each of these tower kinds' tensors sit in a media checkpoint (`dew.interop.towers.tower_layout`)."""


PROJECTORS = {MoonViTProjector: MOONVIT_PROJECTOR, MoonViTProjectorV2: MOONVIT_PROJECTOR_V2}
"""Where each of these projector kinds' tensors sit in a media checkpoint
(`dew.interop.towers.projector_layout`)."""
