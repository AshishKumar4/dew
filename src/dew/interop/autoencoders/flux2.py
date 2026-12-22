"""FLUX.2's VAE as a release stores it: its batch norm's statistics read beside its KL autoencoder's tensors,
and its loader, for the model `dew.nn.autoencoders.flux2` computes."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from dew import _records
from dew.batch import Variables
from dew.interop.config_records import NativeFields
from dew.nn.autoencoders.api import AutoEncoder
from dew.nn.autoencoders.flux2 import Flux2Autoencoder
from dew.nn.autoencoders.kl import AutoencoderKL

from .common import PublishedAutoencoder
from .kl import kl_fields
from .vae import _vae_path

LATENT_STATISTICS = ("bn.running_mean", "bn.running_var")
"""The batch norm's running mean and variance read as latent-normalization metadata, in that order
(`load_flux2_vae`, `latent_statistics`)."""

STATISTICS = (*LATENT_STATISTICS, "bn.num_batches_tracked")
"""The batch norm's buffers: its statistics become the latent normalization,
and it computes nothing else."""


def _fields(config: Mapping[str, object]) -> NativeFields[AutoencoderKL]:
    if _records.integers(config.get("patch_size", (2, 2)), "patch_size") != (2, 2):
        raise ValueError(f"FLUX.2's pipeline folds 2x2 latent blocks, not {config.get('patch_size')}")
    return kl_fields(config)


def latent_statistics(autoencoder: AutoEncoder) -> dict[str, np.ndarray]:
    """The batch norm's running statistics `load_flux2_vae` read into `autoencoder`'s latent normalization,
    under the names its source stores them by (`LATENT_STATISTICS`): what an export writes back beside its
    weights."""
    record = autoencoder.normalization.record
    return dict(zip(LATENT_STATISTICS, (np.asarray(record[key], np.float32) for key in ("mean", "variance")),
                    strict=True))


def _wrapped(model: AutoencoderKL, params: Variables, config: dict) -> Flux2Autoencoder:
    mean, variance = (config[name] for name in LATENT_STATISTICS)
    return Flux2Autoencoder(model=model, params=params, mean=mean, variance=variance,
                            epsilon=config.get("batch_norm_eps", 1e-4))


load_flux2_vae = PublishedAutoencoder(
    ("AutoencoderKLFlux2",), _fields,
    lambda name, rank: None if name in STATISTICS else _vae_path(name, rank), _wrapped, Flux2Autoencoder,
    metadata_tensors=LATENT_STATISTICS, stored_metadata=latent_statistics)
"""Loads a published FLUX.2 VAE. The batch norm's running statistics are read from the weights even where
`params` are supplied, since they are the latent normalization, not parameters."""
