"""Wan's VAE as a release stores it: its config's fields and tensors' names, and its loader, for the model
`dew.nn.autoencoders.wan` computes."""

from __future__ import annotations

from collections.abc import Mapping

from dew.interop.config_records import NativeFields
from dew.interop.layouts import config_fields
from dew.interop.weights import indexed_path
from dew.nn.autoencoders.wan import WanAutoencoder, WanVAE

from .common import PublishedAutoencoder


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


load_wan_vae = PublishedAutoencoder(
    ("AutoencoderKLWan",), wan_vae_fields, wan_vae_path,
    lambda model, params, config: WanAutoencoder(
        model=model, params=params, latents_mean=config["latents_mean"], latents_std=config["latents_std"]),
    WanAutoencoder, sample=lambda model: (1, 1 + model.temporal_factor, model.downscale_factor,
                                          model.downscale_factor, 3))
"""Loads a published Wan 2.1 VAE, such as `Wan-AI/Wan2.1-T2V-1.3B-Diffusers`'."""
