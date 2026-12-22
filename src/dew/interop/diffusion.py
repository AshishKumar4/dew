"""Translate published latent diffusion checkpoints into native model values.

Source configurations and safetensors are read as data. No external model or
scheduler implementation is imported by this module.
"""
from __future__ import annotations

import functools
import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from flax import linen as nn
from jax.typing import DTypeLike

from dew import _records
from dew._records import JSON
from dew.interop import weights
from dew.interop.config_records import NativeFields, flag, native_fields
from dew.interop.layouts import (
    NORMS,
    SCALE,
    WEIGHT,
    ConfigField,
    ConfigLayout,
    ConfigPart,
    Route,
    Table,
    checked,
    config_fields,
    modules,
    one_of,
    parameter_at,
    same,
    tensor_routes,
    unplaced,
)
from dew.interop.safetensors_io import LazyTensors, read_weights
from dew.interop.sources import StoredWeights
from dew.interop.unread import Stored, Unread, held as held_stored, unread as unread_map, valued
from dew.interop.weights import ParamTree, checkpoint_dtype, indexed_path, insert, source_alias
from dew.nn.backbones.flux import FluxTransformer
from dew.nn.backbones.flux2 import Flux2Transformer
from dew.nn.backbones.qwen_image import QwenImageTransformer
from dew.nn.backbones.sd3 import SD3Transformer
from dew.nn.backbones.unet_condition import UNet2DCondition, UNetStage
from dew.nn.backbones.wan import WanTransformer
from dew.nn.backbones.z_image import ZImageTransformer
from dew.registry import Configured, resolve_dtype

if TYPE_CHECKING:
    from dew.interop.streaming import LazyTree, WeightLayout


def unet_fields(config: Mapping[str, object], *,
                dtype: DTypeLike | None = "float32") -> NativeFields[UNet2DCondition]:
    """Read a Diffusers UNet config into the fields `UNet2DCondition` takes.

    A control whose active value this UNet cannot compute raises rather than
    being dropped, so a checkpoint cannot load as a model it does not describe.
    """
    raw_widths = config["block_out_channels"]
    if not isinstance(raw_widths, (tuple, list)) or not raw_widths:
        raise ValueError("block_out_channels must be a nonempty sequence")
    widths = tuple(_records.integer(value, "block_out_channels") for value in raw_widths)
    count = len(widths)
    def per_stage(value, name):
        values = tuple(value) if isinstance(value, (list, tuple)) else (value,) * count
        if len(values) != count:
            raise ValueError(f"{name} must have one entry per UNet stage")
        return values
    heads = tuple(_records.integer(value, "attention heads") for value in per_stage(
        config.get("num_attention_heads") or config.get("attention_head_dim", 8), "attention heads"))
    depths = tuple(
        _records.integer(value, "transformer depth")
        for value in per_stage(config.get("transformer_layers_per_block", 1), "transformer depth")
    )
    only_cross = tuple(
        _records.boolean(value, "only_cross_attention")
        for value in per_stage(config.get("only_cross_attention", False), "only_cross_attention")
    )
    down, up = config["down_block_types"], config["up_block_types"]
    if (
        not isinstance(down, (list, tuple))
        or not isinstance(up, (list, tuple))
        or len(down) != count
        or len(up) != count
    ):
        raise ValueError("UNet down/up blocks must have one entry per stage")
    if any(kind not in ("DownBlock2D", "CrossAttnDownBlock2D") for kind in down):
        raise ValueError("Unsupported conditional UNet downsampling stage")
    if any(kind not in ("UpBlock2D", "CrossAttnUpBlock2D") for kind in up):
        raise ValueError("Unsupported conditional UNet upsampling stage")
    cross = tuple(kind == "CrossAttnDownBlock2D" for kind in down)
    if tuple(kind == "CrossAttnUpBlock2D" for kind in up) != cross[::-1]:
        raise ValueError("UNet decoder attention must mirror its encoder stages")
    addition = config.get("addition_embed_type")
    if addition not in (None, "text_time"):
        raise ValueError(f"Unsupported additional UNet condition: {addition}")
    middle = config.get("mid_block_type", "UNetMidBlock2DCrossAttn")
    if middle not in (None, "UNetMidBlock2DCrossAttn"):
        raise ValueError(f"Unsupported UNet middle block: {middle}")
    fixed = {
        "act_fn": "silu", "center_input_sample": False, "downsample_padding": 1,
        "mid_block_scale_factor": 1, "resnet_out_scale_factor": 1.0,
        "resnet_skip_time_act": False, "resnet_time_scale_shift": "default",
        "time_embedding_type": "positional", "time_embedding_act_fn": None,
        "timestep_post_act": None, "time_cond_proj_dim": None,
        "class_embed_type": None, "num_class_embeds": None, "class_embeddings_concat": False,
        "encoder_hid_dim": None, "encoder_hid_dim_type": None, "cross_attention_norm": None,
        "attention_type": "default", "dual_cross_attention": False,
        "reverse_transformer_layers_per_block": None, "upcast_attention": False,
        "conv_in_kernel": 3, "conv_out_kernel": 3,
    }
    for name, expected in fixed.items():
        # A null flag is False to diffusers, the value the UNet computes.
        value = (
            flag(config, name, default=expected) if isinstance(expected, bool) else config.get(name, expected)
        )
        if value != expected:
            raise ValueError(f"Native UNet cannot honor active {name}={config[name]!r}")
    if config.get("time_embedding_dim") not in (None, widths[0] * 4):
        raise ValueError("Native UNet requires a time embedding four times its first width")
    record = _UNET_CONFIG.fields(UNet2DCondition, config)
    groups, epsilon = record["norm_groups"], record["norm_epsilon"]
    assert isinstance(groups, int) and isinstance(epsilon, float)
    if groups < 1 or epsilon <= 0 or any(width < 1 or width % groups for width in widths):
        raise ValueError(
            "UNet normalization requires positive epsilon and widths divisible by its group count"
        )
    if any(
        head < 1 or width % head or depth < 1
        for width, head, depth in zip(widths, heads, depths, strict=True)
    ):
        raise ValueError("UNet stage heads must divide their width and transformer depth must be positive")
    source_name = config.get("_class_name", "UNet2DConditionModel")
    if source_name not in ("UNet2DConditionModel", "FlaxUNet2DConditionModel"):
        raise ValueError(f"Unsupported UNet source class: {source_name}")
    flax_semantics = source_name == "FlaxUNet2DConditionModel"
    if flax_semantics and (groups != 32 or epsilon != 1e-5):
        raise ValueError("The published Flax UNet has fixed normalization groups and epsilon")
    record.update(native_fields(UNet2DCondition)(
        stages=tuple(map(UNetStage, widths, heads, depths, cross, only_cross)),
        linear_projection=flag(config, "use_linear_projection", default=False),
        additional_time_features=_records.integer(config["addition_time_embed_dim"],
                                                  "addition_time_embed_dim") if addition else 0,
        middle_attention=middle is not None,
        cosine_first=flag(config, "flip_sin_to_cos", default=True),
        attention_norm_epsilon=1e-5 if flax_semantics else 1e-6,
        approximate_gelu=flax_semantics, dtype=resolve_dtype(dtype)))
    return record


_UNET_CONFIG = config_fields(
    UNet2DCondition, "in_channels", "out_channels",
    under={"blocks_per_level": "layers_per_block", "frequency_shift": "freq_shift",
           "norm_groups": "norm_num_groups", "norm_epsilon": "norm_eps"},
    blocks_per_level=2, frequency_shift=0.0, dropout=0.0, norm_groups=32, norm_epsilon=1e-5)
"""The UNet config's fields read as they are stated."""


def _unet_routes() -> Table:
    """A Diffusers UNet's tensor names, both ways: its levels' residual blocks, attentions and samplers, its
    middle's, and what stands outside them."""
    levels = [(f"{side}_blocks.{{stage}}.", f"{side}_{{stage}}/") for side in ("down", "up")]
    residuals = [*((f"{stored}resnets.{{index}}.", f"{leaf}residual_{{index}}/") for stored, leaf in levels),
                 ("mid_block.resnets.0.", "middle_in/"), ("mid_block.resnets.1.", "middle_out/")]
    attentions = [*((f"{stored}attentions.{{index}}.", f"{leaf}attention_{{index}}/")
                    for stored, leaf in levels), ("mid_block.attentions.0.", "middle_attention/")]
    # A feed-forward's first map is diffusers' GEGLU projection, the up half first
    # (`dew.nn.mlp.geglu_feed_forward`).
    layer = {**{f"attn{index}.{stored}": f"Attention{index}/{leaf}" for index in (1, 2) for stored, leaf in (
        ("to_q", "to_q"), ("to_k", "to_k"), ("to_v", "to_v"), ("to_out.0", "to_out_0"))},
             "ff.net.0.proj": "ff/gate_up_proj", "ff.net.2": "ff/down_proj"}
    return Table(
        modules({"conv_in": "input", "conv_out": "output", **{
            f"{stored}.linear_{index}": f"{leaf}_linear_{index}" for index in (1, 2)
            for stored, leaf in (("time_embedding", "time"), ("add_embedding", "additional_time"))}}),
        modules({"conv_norm_out": "output_norm"}, tensors=NORMS),
        *(modules({f"{side}samplers.0.conv": "resize"}, *place)
          for side, place in zip(("down", "up"), levels, strict=True)),
        *(route for place in residuals for route in (
            modules({**same("conv1", "conv2"), "time_emb_proj": "temb_projection",
                     "conv_shortcut": "residual_conv"}, *place),
            modules(same("norm1", "norm2"), *place, tensors=NORMS))),
        *(route for stored, leaf in attentions for route in (
            modules({"proj_in": "input", "proj_out": "output"}, stored, leaf),
            modules(same("norm"), stored, leaf, tensors=NORMS),
            modules(layer, f"{stored}transformer_blocks.{{layer}}.", f"{leaf}layer_{{layer}}/"),
            modules(same("norm1", "norm2", "norm3"), f"{stored}transformer_blocks.{{layer}}.",
                    f"{leaf}layer_{{layer}}/", tensors=NORMS))))


_UNET_ROUTES = _unet_routes()


def translate_unet_weights(tensors: Mapping[str, Stored], model: UNet2DCondition, *,
                           param_dtype: str = "float32", lazy: bool = False
                           ) -> tuple[LazyTree, tuple[WeightLayout, ...]]:
    """Map UNet tensors into a parameter tree and the layouts that invert it.

    Attention kernels split their input or output axes into heads. With `lazy`, linear and
    untransposed leaves retain source views through those reshapes and read only when placed;
    convolutions are read whole. Eager kernels cast before transposing and splitting their axes.
    """
    from dew.interop.streaming import SourceLeaf
    parameters: LazyTree = {}
    layouts = []
    owners: dict[tuple[str, ...], str] = {}
    for name, tensor in tensors.items():
        stored = held_stored(tensor)
        layout, order, heads = _unet_leaf(name, stored.shape, model)
        layouts.append(layout)
        path = layout.paths[0][1:]
        source_alias(tensors, owners, path, name)
        if owners[path] != name:
            continue
        dtype = checkpoint_dtype(stored.dtype, param_dtype)
        if lazy and (order is None or stored.ndim == 2) and valued(stored):
            value = SourceLeaf((stored,), dtype, transposed=order is not None)
        else:
            value = weights.copied(stored, dtype, order)
        insert(parameters, path, value if heads is None else value.reshape(heads), name)
    return parameters, tuple(layouts)


def _unet_leaf(name: str, shape: tuple[int, ...], model: UNet2DCondition
               ) -> tuple[WeightLayout, tuple[int, ...] | None, tuple[int, ...] | None]:
    """The export layout, read order and optional per-head shape of an attention kernel."""
    from dew.interop.streaming import WeightLayout

    path = parameter_at(_UNET_ROUTES, name)
    assert path is not None, "every UNet tensor is a parameter"
    order, inverse = weights.orders(path, len(shape))
    heads = None
    if inverse is not None and ("Attention1" in path or "Attention2" in path):
        stage = _unet_stage(model, path)
        width = stage.features // stage.heads
        if path[-2] in ("to_q", "to_k", "to_v"):
            inverse, heads = (1, 2, 0), (shape[1], stage.heads, width)
        else:
            inverse, heads = (2, 0, 1), (stage.heads, width, stage.features)
    return WeightLayout("unet/" + name, (("params", *path),), shape, inverse), order, heads


def _unet_stage(model: UNet2DCondition, path: tuple[str, ...]) -> UNetStage:
    """The stage whose attention a UNet leaf at `path` sits in."""
    root = path[0]
    if root.startswith("down_"):
        return model.stages[int(root.removeprefix("down_"))]
    if root.startswith("up_"):
        return model.stages[::-1][int(root.removeprefix("up_"))]
    return model.stages[-1]


def unet_layouts(shapes: Mapping[str, tuple[int, ...]], model: UNet2DCondition) -> tuple[WeightLayout, ...]:
    """The layouts `translate_unet_weights` returns, from the stored tensors' shapes
    alone: a convolution's kernel transposed back from `[h, w, in, out]`, a
    linear's from `[in, out]`, and an attention kernel from its per-head axes."""
    return tuple(_unet_leaf(name, tuple(shape), model)[0] for name, shape in shapes.items())



@dataclass(frozen=True)
class PublishedTransformer[Model: nn.Module]:
    """A published transformer denoiser as its release stores it (`TRANSFORMERS`): the model it builds, its
    config's fields and its tensors' names, both ways. Every geometry control the source declares is read,
    and one whose active meaning the model does not carry is refused, so a checkpoint that means something
    else cannot load as if it did not."""

    model: type[Model]
    config: ConfigLayout[Model]
    routes: Table

    def fields(self, config: Mapping[str, object], *,
               dtype: DTypeLike | None = "float32") -> NativeFields[Model]:
        """The native fields a published `config` states, computing in `dtype`."""
        fields = self.config.fields(self.model, config)
        fields["dtype"] = resolve_dtype(dtype)
        return fields


_HEADS = {"heads": "num_attention_heads", "head_dim": "attention_head_dim"}


def _written_channels(omitted: int | None = None) -> ConfigPart:
    """The channels a transformer writes: those its config states, its input's where null, `omitted` where
    it states none."""
    def read(config: Mapping[str, object], used: set[str], record: NativeFields) -> NativeFields:
        used.add("out_channels")
        stated = config.get("out_channels", omitted)
        record["out_channels"] = (record["in_channels"] if stated is None
                                  else _records.integer(stated, "out_channels"))
        return record
    return ConfigPart(read, lambda model: {"out_channels": model.out_channels})


def _axes(count: int) -> ConfigPart:
    """A rotary whose `count` axes split a head's channels, each into whole pairs."""
    def check(config: Mapping[str, object], record: NativeFields) -> None:
        axes = _records.integers(record["axes_dims_rope"], "axes_dims_rope")
        if len(axes) != count or any(size % 2 for size in axes) or sum(axes) != record["head_dim"]:
            raise ValueError(f"axes_dims_rope {axes} must split the {record['head_dim']} head channels over "
                             f"{count} axes, each a whole number of channel pairs")
    return checked(check)


def _states(why: str, **values: Configured) -> ConfigPart:
    """Controls the port computes at one value alone, refused at any other a config states, saying `why`."""
    def check(config: Mapping[str, object], record: NativeFields) -> None:
        for key, value in values.items():
            stated = config.get(key, value)
            if (tuple(stated) if isinstance(stated, list) else stated) != value:
                raise ValueError(f"{key} {stated!r} is not {value!r}: {why}")
    return checked(check)


def _embedders(stored: str, *names: str) -> dict[str, str]:
    """The two maps of each timestep, guidance or pooled text embedder of `names` under `stored`, which lie
    flat in Dew (`dew.nn.backbones.joint.embedding`)."""
    return {f"{stored}.{name}.linear_{index}": f"{name}_linear_{index}" for name in names for index in (1, 2)}


def _joint_attention(name: str) -> dict[str, str]:
    """An attention over two streams, its projections and their outputs."""
    maps = ("to_q", "to_k", "to_v", "add_q_proj", "add_k_proj", "add_v_proj", "to_add_out")
    return {**same(*(f"{name}.{projection}" for projection in maps)), f"{name}.to_out.0": f"{name}/to_out_0"}


def _head_norms(*names: str) -> dict[str, str]:
    """The per-head norms of each attention of `names`, both streams'."""
    return same(*(f"{name}.{norm}" for name in names
                  for norm in ("norm_q", "norm_k", "norm_added_q", "norm_added_k")))


_BLOCK = ("transformer_blocks.{index}.", "transformer_blocks_{index}/")
_SINGLE_BLOCK = ("single_transformer_blocks.{index}.", "single_transformer_blocks_{index}/")
_ATTENTION = same("attn.to_q", "attn.to_k", "attn.to_v")
_ATTENTION_NORMS = same("attn.norm_q", "attn.norm_k")


def _joint_blocks(*attentions: str) -> tuple[Route, Route]:
    """The MM-DiT blocks SD3 and Flux share: each stream's modulation and feed-forward, and the joint
    `attentions`, SD3.5's dual blocks carrying a second one."""
    maps = {**same("norm1.linear", "norm1_context.linear"),
            **{f"{name}.net.{stored}": f"{name}/{leaf}" for name in ("ff", "ff_context")
               for stored, leaf in (("0.proj", "up_proj"), ("2", "down_proj"))}}
    for name in attentions:
        maps.update(_joint_attention(name))
    return modules(maps, *_BLOCK), modules(_head_norms(*attentions), *_BLOCK, tensors=SCALE)


def _one_norm(stated: Configured, computed: str) -> None:
    """Refuse a query and key norm beside none and the `computed` one."""
    if stated not in (None, computed):
        raise ValueError(f"the port computes qk_norm {computed!r}, not {stated!r}")


_SD3 = PublishedTransformer(SD3Transformer, ConfigLayout(
    config_fields(SD3Transformer, "patch_size", "in_channels", "num_layers", "heads", "head_dim",
                  "joint_attention_dim", "caption_projection_dim", "pooled_projection_dim", "sample_size",
                  "pos_embed_max_size", under=_HEADS, qk_norm=None),
    _written_channels(),
    ConfigField("dual_attention_layers", "dual_attention_layers", (),
                parse=lambda value, key: _records.integers(value or (), key)),
    checked(lambda config, record: _one_norm(record["qk_norm"], "rms_norm"))), Table(
    # The position embedding is a persistent buffer (`translate_sd3_weights`), not a parameter.
    unplaced(r"pos_embed\.pos_embed"),
    modules({"pos_embed.proj": "pos_embed_proj", **same("context_embedder", "proj_out", "norm_out.linear"),
             **_embedders("time_text_embed", "timestep_embedder", "text_embedder")}),
    *_joint_blocks("attn", "attn2")))


# A single-stream block's fused output projection is `proj_out` in Flux's source, inside its own block; here
# it is `proj_fused`, since the model's own `proj_out` runs the other way round and one name carries one pair
# of axes. Its attention holds neither the context projections nor any output of its own.
_FLUX = PublishedTransformer(FluxTransformer, ConfigLayout(
    config_fields(FluxTransformer, "in_channels", "num_layers", "num_single_layers", "heads", "head_dim",
                  "joint_attention_dim", "pooled_projection_dim", under=_HEADS, patch_size=1,
                  guidance_embeds=False, axes_dims_rope=(16, 56, 56)),
    _written_channels(), _axes(3)), Table(
    modules({**same("x_embedder", "context_embedder", "proj_out", "norm_out.linear"),
             **_embedders("time_text_embed", "timestep_embedder", "guidance_embedder", "text_embedder")}),
    *_joint_blocks("attn"),
    modules({**same("norm.linear", "proj_mlp"), **_ATTENTION, "proj_out": "proj_fused"}, *_SINGLE_BLOCK),
    modules(_ATTENTION_NORMS, *_SINGLE_BLOCK, tensors=SCALE)))

# A single block's fused maps and head norms sit under `attn` in FLUX.2's source, whose parallel attention
# holds the feed-forward too; here they are the block's own, the output map named as Flux's is.
_FLUX2 = PublishedTransformer(Flux2Transformer, ConfigLayout(
    config_fields(Flux2Transformer, under=_HEADS, in_channels=128, num_layers=8, num_single_layers=48,
                  heads=48, head_dim=128, joint_attention_dim=15360, timestep_guidance_channels=256,
                  mlp_ratio=3.0, axes_dims_rope=(32, 32, 32, 32), rope_theta=2000.0, eps=1e-6,
                  guidance_embeds=True),
    _written_channels(), _axes(4),
    _states("FLUX.2's pipeline folds its latent 2x2 itself", patch_size=1)), Table(
    modules({**same("x_embedder", "context_embedder", "proj_out", "norm_out.linear",
                    "double_stream_modulation_img.linear", "double_stream_modulation_txt.linear",
                    "single_stream_modulation.linear"),
             **_embedders("time_guidance_embed", "timestep_embedder", "guidance_embedder")}),
    modules({**_joint_attention("attn"),
             **{f"{name}.{stored}": f"{name}/{leaf}" for name in ("ff", "ff_context")
                for stored, leaf in (("linear_in", "gate_up_proj"), ("linear_out", "down_proj"))}}, *_BLOCK),
    modules(_head_norms("attn"), *_BLOCK, tensors=SCALE),
    modules({"attn.to_qkv_mlp_proj": "to_qkv_mlp_proj", "attn.to_out": "proj_fused"}, *_SINGLE_BLOCK),
    modules({"attn.norm_q": "norm_q", "attn.norm_k": "norm_k"}, *_SINGLE_BLOCK, tensors=SCALE)))

# `QwenImage21SwiGLUFeedForward` is `out(silu(gate_layer(x)) * proj(x))`, bias free: GatedMLP's swiglu under
# its own projection names. The class holds no bias anywhere, so a bias is an unknown name. The text
# projection's norm stores its scale zero-centred, which the native norm reads the same way.
_QWEN_IMAGE = PublishedTransformer(QwenImageTransformer, ConfigLayout(
    config_fields(QwenImageTransformer, under=_HEADS, in_channels=64, num_layers=32, heads=32, head_dim=128,
                  context_in_dim=4096, mlp_ratio=3, axes_dims_rope=(16, 56, 56), eps=1e-6,
                  causal_condition=True),
    _written_channels(omitted=64), _axes(3),
    _states("Qwen-Image 2.1's pipeline reads its latent unpatched", patch_size=1)), Table(
    modules({**same("img_in", "proj_out", "txt_in.in_layer", "txt_in.out_layer"),
             "modulation.1": "modulation", "norm_out.linear": "norm_out_linear",
             **_embedders("time_text_embed", "timestep_embedder")}, tensors=WEIGHT),
    modules(same("txt_in.text_norm"), tensors=SCALE),
    modules({**_ATTENTION, "attn.to_out.0": "attn/to_out_0", "img_mlp.gate_layer": "img_mlp/gate_proj",
             "img_mlp.proj": "img_mlp/up_proj", "img_mlp.out": "img_mlp/down_proj"}, *_BLOCK, tensors=WEIGHT),
    modules(_ATTENTION_NORMS, *_BLOCK, tensors=SCALE)))


def _z_image_axes(config: Mapping[str, object], record: NativeFields[ZImageTransformer]) -> None:
    model = record.value
    if model.n_heads != _records.integer(config.get("n_kv_heads", model.n_heads), "n_kv_heads"):
        raise ValueError("the source's attention has as many key and value heads as query heads")
    if (sum(model.axes_dims) != model.dim // model.n_heads or len(model.axes_dims) != 3
            or len(model.axes_lens) != 3):
        raise ValueError(f"axes_dims {model.axes_dims} must split the {model.dim // model.n_heads} head "
                         f"channels over three axes, each of a length axes_lens {model.axes_lens} states")


_Z_IMAGE_BLOCK = {"stored": "{stack}.{index}.", "leaf": "{stack}_{index}/",
                  "stack": one_of("noise_refiner", "context_refiner", "layers")}
_Z_IMAGE = PublishedTransformer(ZImageTransformer, ConfigLayout(
    config_fields(ZImageTransformer, in_channels=16, dim=3840, n_layers=30, n_refiner_layers=2, n_heads=30,
                  norm_eps=1e-5, cap_feat_dim=2560, rope_theta=256.0, t_scale=1000.0, axes_dims=(32, 48, 48),
                  axes_lens=(1024, 512, 512)),
    _states("the port computes Z-Image's 2x2 patches of one frame", all_patch_size=(2,),
            all_f_patch_size=(1,)),
    _states("the port computes Z-Image with its query and key norms", qk_norm=True),
    _states("the SigLIP stream belongs to Z-Image Omni, which the port does not compute",
            siglip_feat_dim=None),
    checked(_z_image_axes)), Table(
    *tensor_routes({"x_pad_token": ("x_pad_token",), "cap_pad_token": ("cap_pad_token",)}),
    modules({"cap_embedder.0": "cap_norm"}, tensors=SCALE),
    modules({"all_x_embedder.2-1": "x_embedder", "all_final_layer.2-1.linear": "final_linear",
             "all_final_layer.2-1.adaLN_modulation.1": "final_modulation", "t_embedder.mlp.0": "t_embedder_1",
             "t_embedder.mlp.2": "t_embedder_2", "cap_embedder.1": "cap_embedder"}),
    modules({**same("attention.to_q", "attention.to_k", "attention.to_v"),
             "attention.to_out.0": "attention/to_out_0", "feed_forward.w1": "feed_forward/gate_proj",
             "feed_forward.w2": "feed_forward/down_proj", "feed_forward.w3": "feed_forward/up_proj",
             "adaLN_modulation.0": "modulation"}, **_Z_IMAGE_BLOCK),
    modules(same("attention.norm_q", "attention.norm_k", "attention_norm1", "attention_norm2", "ffn_norm1",
                 "ffn_norm2"), **_Z_IMAGE_BLOCK, tensors=SCALE)))


def _wan_patches(config: Mapping[str, object], record: NativeFields[WanTransformer]) -> None:
    model = record.value
    if len(model.patch_size) != 3 or model.attention_head_dim % 2:
        raise ValueError("Wan's patches are (frames, rows, columns) and its heads rotate channel pairs")


_WAN_BLOCK = ("blocks.{index}.", "blocks_{index}/")
# A `qk_norm` of None is normed across heads too, as Diffusers computes it from 0.35.0 on (`WanTransformer`).
_WAN = PublishedTransformer(WanTransformer, ConfigLayout(
    config_fields(WanTransformer, patch_size=(1, 2, 2), num_attention_heads=40, attention_head_dim=128,
                  in_channels=16, text_dim=4096, freq_dim=256, ffn_dim=13824, num_layers=40,
                  cross_attn_norm=True, qk_norm="rms_norm_across_heads", eps=1e-6, rope_max_seq_len=1024),
    _written_channels(),
    _states("it belongs to Wan's image-to-video models, which the port does not compute", image_dim=None,
            added_kv_proj_dim=None, pos_embed_seq_len=None),
    checked(lambda config, record: _one_norm(record["qk_norm"], "rms_norm_across_heads")),
    checked(_wan_patches)), Table(
    *tensor_routes({"scale_shift_table": ("scale_shift_table",)}),
    Route("blocks.{index}.scale_shift_table", "params/blocks_{index}/scale_shift_table"),
    modules({"patch_embedding": "patch_embedding_3d", "proj_out": "proj_out",
             "condition_embedder.time_proj": "time_proj/linear",
             **_embedders("condition_embedder", "time_embedder", "text_embedder")}),
    modules({**_joint_attention("attn1"), **_joint_attention("attn2"), "ffn.net.0.proj": "ffn/up_proj",
             "ffn.net.2": "ffn/down_proj"}, *_WAN_BLOCK),
    modules(_head_norms("attn1", "attn2"), *_WAN_BLOCK, tensors=SCALE),
    modules(same("norm2"), *_WAN_BLOCK, tensors=NORMS)))


TRANSFORMERS: Mapping[str, PublishedTransformer] = MappingProxyType({
    "sd3": _SD3, "flux": _FLUX, "flux2": _FLUX2, "qwen_image": _QWEN_IMAGE, "z_image": _Z_IMAGE, "wan": _WAN})
"""Every published transformer denoiser, by its native family."""


def translate_sd3_weights(tensors: Mapping[str, Stored], *, param_dtype: str = "float32",
                          lazy: bool = False
                          ) -> tuple[LazyTree, dict[str, Stored], tuple[WeightLayout, ...]]:
    """Map SD3 tensors into a parameter tree, its buffers and the inverting layouts.

    The source's position embedding is a persistent sin/cos-initialized
    buffer, so its stored values land in the `buffers` collection: an
    optimizer and an EMA see only `params`, and export writes the stored
    array back unchanged.
    """
    parameters, layouts = read_transformer(tensors, _SD3.routes, param_dtype=param_dtype, lazy=lazy)
    position = tensors.get("pos_embed.pos_embed")
    if position is None:
        raise ValueError("An SD3 transformer stores its position embedding buffer")
    held_pos = held_stored(position)
    if held_pos.ndim != 3 or held_pos.shape[0] != 1:
        raise ValueError(f"The position buffer must be [1, tokens, width], got {held_pos.shape}")
    pos_buf = (
        np.ascontiguousarray(held_pos.astype(np.float32))
        if valued(held_pos)
        else held_pos.astype(np.float32)
    )
    # The parameters' layouts as bound, the position buffer's beside them.
    buffer = sd3_layouts({"pos_embed.pos_embed": held_pos.shape})
    return parameters, {"pos_embed": pos_buf}, (*layouts, *buffer)


def sd3_layouts(shapes: Mapping[str, tuple[int, ...]]) -> tuple[WeightLayout, ...]:
    """The layouts `translate_sd3_weights` returns, from the stored tensors' shapes
    alone, the position buffer's among them."""
    from dew.interop.streaming import WeightLayout

    return (*transformer_layouts(shapes, _SD3.routes),
            *(WeightLayout(f"transformer/{name}", (("buffers", "pos_embed"),), tuple(shape), None)
              for name, shape in shapes.items() if name == "pos_embed.pos_embed"))


def read_transformer(tensors: Mapping[str, Stored], routes: Table, *, param_dtype: str = "float32",
                     lazy: bool = False) -> tuple[LazyTree, tuple[WeightLayout, ...]]:
    """Map a transformer denoiser's tensors into its parameter tree and the layouts that invert it, each
    placed where its family's `routes` say (`PublishedTransformer.routes`)."""
    return weights.record_layouts("transformer", tensors, functools.partial(parameter_at, routes),
                                  ("params",), param_dtype=param_dtype, lazy=lazy)


def transformer_layouts(shapes: Mapping[str, tuple[int, ...]], routes: Table) -> tuple[WeightLayout, ...]:
    """The layouts `read_transformer` returns, from the stored tensors' shapes alone."""
    return weights.source_layouts("transformer", shapes, functools.partial(parameter_at, routes), ("params",))


def component_tensors(
    directory: Path,
    component: str,
    *,
    stored: StoredWeights | None = None,
    weights_loaded: bool = True,
    metadata: Collection[str] = (),
) -> Mapping[str, Stored]:
    """Read one published component's weights: the shards its index names or
    its one weights file, or its `Unread` header specs (plus any small `metadata`
    tensors read by byte slice) when `weights_loaded` is False."""
    if weights_loaded or stored is None:
        return read_weights(directory / component)
    if not stored.files(component):
        return read_weights(directory / component)
    specs = stored.specs(component)
    if specs is None:
        raise FileNotFoundError(
            f"{stored.name_or_dir} at {stored.directory.name}: {component}'s headers were never read online"
        )
    if not metadata:
        return unread_map({name: spec for name, (_, spec) in specs.items()})
    meta_names = frozenset(metadata)
    return LazyTensors(
        {name: spec for name, (_, spec) in specs.items()},
        lambda name: (
            stored.sidecar(specs[name][0], name)
            if name in meta_names
            else Unread(specs[name][1].shape, specs[name][1].dtype)
        ),
    )

def flax_component_parameters(component: str, tensors: Mapping[str, np.ndarray]) -> ParamTree:
    """Map canonical tensor names into the storage tree a Flax checkpoint declares.

    This translates files only; no foreign model implementation is imported.
    """
    parameters: ParamTree = {}
    for name, tensor in tensors.items():
        array = np.asarray(tensor)
        parts = name.split(".")
        leaf = parts[-1]
        if component == "vae":
            from dew.interop.autoencoders.vae import _vae_path
            path = _vae_path(name, array.ndim)
        else:
            if leaf in ("weight", "bias"):
                parts.pop()
                leaf = (
                    "bias"
                    if leaf == "bias"
                    else "embedding"
                    if parts[-1] in ("token_embedding", "position_embedding")
                    else "scale"
                    if array.ndim == 1
                    else "kernel"
                )
            else:
                parts.pop()
            if component == "unet":
                parts = list(indexed_path(parts))
            path = (*parts, leaf)
        if path[-1] == "kernel":
            array = array.transpose(2, 3, 1, 0) if array.ndim == 4 else array.T
        insert(parameters, path, np.ascontiguousarray(array), name)
    return parameters


class Declared(NamedTuple):
    """A pipeline component as its `model_index.json` entry declares it: `[library, class]`."""

    library: str
    name: str

    @classmethod
    def of(cls, entry: JSON, component: str) -> Declared:
        """`component`'s entry read: a pair of names, which a pipeline's index states for each component."""
        library, name = _records.strings(entry, f"model_index {component}")
        return cls(library, name)

    @classmethod
    def read(cls, index: Mapping[str, JSON], component: str, config: Mapping[str, JSON]) -> Declared:
        """`component` as the pipeline's `index` declares it, or, where the index omits it (Dew reads a
        pipeline's denoiser, autoencoder and text encoders by their files, `pipeline_assembly`), as its own
        `config` was written: transformers' configs always state their type (`model_type`, which
        `PretrainedConfig.to_dict` writes), Diffusers' none (an older AutoencoderKL's or UNet's not even its
        class); its class is then none the index names, so no Flax one."""
        entry = index.get(component)
        if entry is not None:
            return cls.of(entry, component)
        return cls("transformers" if "model_type" in config else "diffusers", "")

    @property
    def stem(self) -> str:
        """The stem its weight files are named by, as its library writes them: Diffusers'
        `diffusion_pytorch_model` and `diffusion_flax_model`, transformers' (a text encoder, a safety
        checker) `model` and `flax_model`."""
        return "diffusion_pytorch_model" if self.library == "diffusers" else "model"

    @property
    def flax_file(self) -> str:
        """The msgpack a Flax component of its library ships (`stem`)."""
        return "diffusion_flax_model.msgpack" if self.library == "diffusers" else "flax_model.msgpack"


def write_flax_component(directory: Path, component: str, declared: Declared,
                         tensors: Mapping[str, np.ndarray]) -> None:
    """Write `tensors` as the msgpack file a Flax component of `component`, declared so, ships
    (`Declared.flax_file`).

    A source that declares a Flax class keeps that format beside the
    safetensors, so a reader of either one finds what it expects.
    """
    from flax.serialization import to_bytes
    (directory / component / declared.flax_file).write_bytes(
        to_bytes(flax_component_parameters(component, tensors)))


def save_source(source, values, destination: Path, max_shard_size: int | str) -> None:
    """Write a native diffusion bundle back to its published directory layout, each component's
    weights one file or shards of at most `max_shard_size` and their index, under the stem its
    library reads (`save_sharded`), each tensor built as its shard is written. A component its
    source declares in Flax also gets the msgpack Diffusers' Flax classes read, whole, since
    they read no shards; Diffusers' PyTorch classes read the safetensors beside it, and their
    `from_flax` conversion, which reads the msgpack, takes a folder without them
    (modeling_utils.py:1109-1113, 0.34.0)."""
    from dew.interop.autoencoders.pretrained import written_metadata
    from dew.interop.decoder_parts import layout_tensors
    from dew.interop.safetensors_io import LazyTensors, save_sharded, tensor_specs
    written = {path for layout in source.weight_layouts for path in layout.paths}
    leaves = [tuple(str(key.key) for key in path) for path, _ in jax.tree_util.tree_leaves_with_path(values)]
    unwritten = ["/".join(path) for path in leaves if path not in written]
    if unwritten:
        # A pipeline bound from saved variables takes its layouts from its source's
        # weight headers (`StoredWeights`), so one whose source holds none, or whose
        # headers were never read online for an offline run, has none.
        raise ValueError(f"{len(unwritten)} weights of this pipeline have no source layout to be written "
                         f"under, {unwritten[0]} first; a pipeline bound from saved variables writes its "
                         f"weights by its source's weight headers, which {source.source} does not give: "
                         "bind the variables over a copy that holds the weight files, or, for a Hub source "
                         "read offline, bind it online once, which records the headers for offline runs")
    destination.mkdir(parents=True, exist_ok=True)
    config = dict(source.config)
    index = dict(config.pop("model_index"))
    if source.inputs is not None:
        shape = source.inputs.sample.shape
        index.update(dew_height=shape[-3], dew_width=shape[-2])
        if len(shape) == 4:
            index.update(dew_frames=shape[0])
    (destination / "model_index.json").write_text(json.dumps(index, indent=2))
    component_configs = {name: value for name, value in config.items() if isinstance(value, Mapping)}
    for name, component_config in component_configs.items():
        folder = destination / name
        folder.mkdir(exist_ok=True)
        file = {"scheduler": "scheduler_config.json", "feature_extractor": "preprocessor_config.json"}.get(
            name, "config.json"
        )
        (folder / file).write_text(json.dumps(component_config, indent=2))
    layouts: dict[str, dict[str, WeightLayout]] = {}
    for layout in source.weight_layouts:
        component, _, name = layout.name.partition("/")
        layouts.setdefault(component, {})[name] = layout
    # The autoencoder's metadata tensors as its source stores them, which its registration reads at load.
    vae_stats = {f"vae/{name}": value for name, value in written_metadata(source.autoencoder).items()}
    retained: dict[str, dict[str, str]] = {}
    specifications = {**tensor_specs(source.retained_tensors), **tensor_specs(vae_stats)}
    for source_name in specifications:
        component, _, name = source_name.partition("/")
        if name not in layouts.get(component, {}):
            retained.setdefault(component, {})[name] = source_name
    for component in dict.fromkeys((*layouts, *retained)):
        # Each tensor is built as the shard that holds it is written, so the host
        # holds one shard of the export (`save_sharded`).
        names = retained.get(component, {})
        carried = LazyTensors(
            {name: specifications[original] for name, original in names.items()},
            lambda name, names=names: (
                vae_stats[names[name]]
                if names[name] in vae_stats
                else source.retained_tensors[names[name]]
            ),
        )
        tensors = layout_tensors(layouts.get(component, {}), values, retained=carried)
        declared = Declared.read(index, component, component_configs.get(component, {}))
        save_sharded(tensors, destination / component, max_shard_size, stem=declared.stem)
        if declared.name.startswith("Flax"):
            # Diffusers' Flax classes read one whole msgpack, so it is built whole.
            write_flax_component(destination, component, declared, dict(tensors))
    source.inputs.conditions["conditioning"].encoder.save_assets(destination)
