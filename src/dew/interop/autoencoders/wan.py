"""Wan's VAE as a release stores it: its config's fields and tensors' names, and its loader, for the model
`dew.nn.autoencoders.wan` computes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew.batch import Variables
from dew.interop.components import bind_component
from dew.interop.config_records import NativeFields
from dew.interop.layouts import config_fields
from dew.interop.unread import Stored
from dew.interop.weights import indexed_path
from dew.nn.autoencoders.wan import WanAutoencoder, WanVAE

from .common import published_source

if TYPE_CHECKING:
    from dew.interop.streaming import WeightLayout

PUBLISHED = ("AutoencoderKLWan",)
"""The `_class_name` a published AutoencoderKLWan's config states."""


def wan_vae_fields(config: Mapping[str, object]) -> NativeFields[WanVAE]:
    """Read an `AutoencoderKLWan` config into the fields `WanVAE` takes,
    refusing what the port does not compute."""
    fields = _CONFIG.fields(WanVAE, config)
    model = fields.value
    if len(model.temporal) != len(model.multipliers) - 1:
        raise ValueError(f"temperal_downsample has {len(model.temporal)} entries for "
                         f"{len(model.multipliers)} levels")
    if config.get("attn_scales"):
        raise ValueError(
            "attention inside the levels (attn_scales) is not ported; the published VAEs have none"
        )
    for name in ("is_residual", "patch_size"):
        if config.get(name):
            raise ValueError(f"{name} belongs to Wan 2.2's VAE, which this port does not compute")
    return fields


_CONFIG = config_fields(
    WanVAE, "base", "latent", "multipliers", "blocks", "temporal",
    under={"base": "base_dim", "latent": "z_dim", "multipliers": "dim_mult", "blocks": "num_res_blocks",
           "temporal": "temperal_downsample"})


_LEAF_RANK = {"weight": (4, 5), "bias": (1,), "gamma": (3, 4)}


def wan_vae_path(name: str, ndim: int) -> tuple[str, ...]:
    """The parameter path of one `AutoencoderKLWan` tensor. Digits join the
    name before them; a 4-D or 5-D weight is a convolution kernel, and a gamma
    keeps its stored shape. The attention's output `proj` is `attention_out`:
    a bare `proj` names a sharded projection elsewhere in Dew."""
    parts = name.split(".")
    leaf = parts.pop()
    if parts[0] not in ("encoder", "decoder", "quant_conv", "post_quant_conv") or leaf not in _LEAF_RANK:
        raise ValueError(f"{name!r} is not an AutoencoderKLWan tensor")
    if ndim not in _LEAF_RANK[leaf]:
        raise ValueError(f"{name!r} has {ndim} axes, not {' or '.join(map(str, _LEAF_RANK[leaf]))}")
    path = indexed_path("attention_out" if part == "proj" else part for part in parts)
    return (*path, "kernel" if leaf == "weight" else leaf)


def load_wan_vae(name_or_dir: str | Path, compute=jnp.float32, *, revision: str | None = None,
                 subfolder: str = "vae", param_dtype: str = "float32", params: Variables | None = None,
                 lazy: bool = False, shapes: Mapping[str, tuple[int, ...]] | None = None,
                 tensors: Mapping[str, Stored] | None = None,
                 read: Mapping[str, object] | None = None
                 ) -> tuple[WanAutoencoder, Variables, tuple[WeightLayout, ...], dict]:
    """Build a published Wan 2.1 VAE, its parameters and their source layouts
    from `subfolder` of a pipeline directory or Hub repo, such as
    `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`; only that component downloads. Every
    tensor the module declares must be published, in the shape it declares.

    Supplied `params` are bound unchanged: only the config is read, and no
    source layouts are returned. `lazy` leaves read ones `SourceLeaf`s for a
    placement to read (`dew.interop.weights.record_layouts`)."""
    directory, config = published_source(name_or_dir, revision, subfolder, PUBLISHED,
                                         weights=params is None and tensors is None, read=read)
    model = wan_vae_fields(config).value.clone(dtype=compute)
    video = jax.ShapeDtypeStruct(
        (1, 1 + model.temporal_factor, model.downscale_factor, model.downscale_factor, 3), jnp.float32
    )
    return bind_component(
        directory, "vae", config, model, wan_vae_path,
        lambda bound: WanAutoencoder(model=model, params=bound, latents_mean=config["latents_mean"],
                                     latents_std=config["latents_std"]),
        prefix=("autoencoder",), params=params, param_dtype=param_dtype, lazy=lazy, inputs=(video,),
        shapes=shapes, tensors=tensors)
