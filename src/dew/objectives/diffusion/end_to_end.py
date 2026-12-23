"""REPA-E: the autoencoder trained together with the diffusion model through REPA.

REPA-E is from Leng et al. 2025, "REPA-E: Unlocking VAE for End-to-End Tuning
with Latent Diffusion Transformers"; the official code is
End2End-Diffusion/REPA-E's `train_repae.py`, `models/sit.py` and
`loss/losses.py`. One step there makes three updates:

1. The VAE, on its own loss (L1 reconstruction, LPIPS, KL and the PatchGAN's
   generator term) plus `vae_align_proj_coeff` times the REPA loss of its
   latent. The diffusion model is frozen, and its batch norm reads the
   running statistics.
2. The discriminator, on its hinge loss against the same reconstruction.
3. The diffusion model, on the denoising and REPA losses of the detached
   latent. Its batch norm normalizes with the batch's statistics and updates
   the running ones.

The three parameter sets are disjoint, and each update reads the others as
they were before the step. So one loss that stops each gradient where the
reference freezes it makes all three updates at once, on the same latent,
times and noise.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn
from jax.typing import ArrayLike

from dew.batch import Batch, Variables
from dew.nn.autoencoders import AutoEncoder, LatentAffine
from dew.nn.autoencoders.kl import posterior_moments
from dew.nn.conv import Conv
from dew.nn.precision import at_least_fp32
from dew.objectives.base import Objective, Pooled, Ratio, Weighted

AUTOENCODER = "autoencoder"
"""Where the trained autoencoder's parameters sit in `params`."""

LATENT_STATS = "latent_statistics"
"""The collection of the latent batch norm's running mean and variance."""

PERCEPTUAL = "perceptual"
"""The collection that holds the frozen LPIPS network's weights."""


class _BatchNorm(nn.Module):
    """torch's `BatchNorm2d` in training mode: channels normalized by the
    batch's mean and biased variance (`epsilon` 1e-5), then scaled by
    `weight` (taming's `weights_init` draws it normal at 1, 0.02) and
    shifted by `bias`. REPA-E never puts its discriminator in evaluation
    mode, so no running statistics are kept. The statistics are `batch`'s
    rows' (`Objective.row_mean`)."""

    @nn.compact
    def __call__(self, hidden: jax.Array, batch: Batch) -> jax.Array:
        width = hidden.shape[-1]
        weight = self.param("weight", lambda key, shape: 1 + 0.02 * jax.random.normal(key, shape), (width,))
        bias = self.param("bias", nn.initializers.zeros, (width,))
        mean, var = Objective.row_moments(hidden, batch, tuple(range(hidden.ndim - 1)))
        return (hidden - mean) / jnp.sqrt(var + 1e-5) * weight + bias


TUNED_WEIGHTS = "weights"
"""Where a `TunedAutoEncoder`'s variables hold the trained autoencoder's weights."""


class TunedAutoEncoder(AutoEncoder):
    """`autoencoder` normalizing its latents by a tuned run's running statistics, read from the
    variables each call takes, `{TUNED_WEIGHTS: weights, LATENT_STATS: statistics}`: shifted by the
    running mean and scaled by the reciprocal square root of the running variance, without the batch
    norm's epsilon, the scale REPA-E's `SiT.extract_latents_stats` gives its sampling to denormalize
    with. The statistics are data, not constants of a compiled walk: one frozen autoencoder's tuned
    copies are equal, so every publication of a run, each with its own statistics, samples through
    the program the first compiled. A run that starts from a tuned run records it (`recorded_fields`) and
    rebinds it around its tree's `autoencoder` collection (`bound_arguments`, ledger 2791)."""

    parameter_collections = (TUNED_WEIGHTS,)

    def __init__(self, autoencoder: AutoEncoder, params: Variables):
        self.autoencoder = autoencoder
        self.model = autoencoder.model
        self.params = params

    def recorded_fields(self) -> dict:
        """The record a run keeps of this autoencoder: the one it wraps, by that one's own record, never
        the tuned weights or the statistics, which the run's tree holds (`bound_arguments`)."""
        return {"autoencoder": self.autoencoder}

    @classmethod
    def bound_arguments(cls, fields: Mapping[str, object], params: Variables) -> Mapping[str, object]:
        """The autoencoder it wraps, rebuilt from its record in `fields` around the tuned weights of
        `params`, its tree's `autoencoder` collection (`AutoEncoder.bound`)."""
        return {"autoencoder": AutoEncoder.bound(fields["autoencoder"], params=params[TUNED_WEIGHTS])}

    def __eq__(self, other) -> bool:
        return isinstance(other, TunedAutoEncoder) and other.autoencoder is self.autoencoder

    def __hash__(self) -> int:
        return hash((TunedAutoEncoder, id(self.autoencoder)))

    def encode_batch(self, params, x, key=None, noise=None):
        return self.autoencoder.encode_batch(params[TUNED_WEIGHTS], x, key=key, noise=noise)

    def decode_batch(self, params, z):
        return self.autoencoder.decode_batch(params[TUNED_WEIGHTS], z)

    def encode_video(self, params, x, key=None, noise=None):
        return self.autoencoder.encode_video(params[TUNED_WEIGHTS], x, key, noise)

    def decode_video(self, params, z):
        return self.autoencoder.decode_video(params[TUNED_WEIGHTS], z)

    @property
    def downscale_factor(self) -> int:
        return self.autoencoder.downscale_factor

    @property
    def stochastic(self) -> bool:
        return self.autoencoder.stochastic

    @property
    def latent_channels(self) -> int:
        return self.autoencoder.latent_channels

    def latent_shape(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        return self.autoencoder.latent_shape(shape)

    def latent_affine(self, params, dtype) -> LatentAffine:
        """The latent shift and scale the running statistics in `params` give, in `dtype`, which the
        base `encode` and `decode` apply."""
        statistics = params[LATENT_STATS]
        return LatentAffine(jnp.asarray(statistics["mean"], dtype),
                            jnp.asarray(jax.lax.rsqrt(statistics["var"]), dtype))

    @property
    def latent_shift(self):
        raise TypeError("a tuned autoencoder's latent shift is its run's running statistics, which each "
                        "call's variables hold (`latent_affine`)")

    @property
    def latent_scale(self):
        raise TypeError("a tuned autoencoder's latent scale is its run's running statistics, which each "
                        "call's variables hold (`latent_affine`)")

    def with_normalization(self, normalization):
        raise TypeError("a tuned autoencoder normalizes by its run's running statistics, which each "
                        "call's variables hold, not by a fixed normalization")


class PatchDiscriminator(nn.Module):
    """pix2pix's PatchGAN, written as taming-transformers' `NLayerDiscriminator`, which REPA-E copies.

    REPA-E's copy is loss/discriminator.py. The network is a 4x4 stride-2
    convolution to `width` channels, then `layers - 1` more stride-2 convolutions
    and one stride-1 convolution, each doubling the width up to 8x and batch
    normalized, every activation a 0.2 leaky ReLU, and a final 4x4 convolution to
    one logit per patch; every convolution pads by one. A fresh network draws its
    kernels from a normal with standard deviation 0.02, as taming's
    `weights_init` does, while REPA-E's recipe starts from a pretrained one
    (`variables_from_torch`). It returns the logits, `[B, h, w, 1]`. Its batch
    norms take their statistics over `batch`'s rows.
    """

    width: int = 64
    layers: int = 3

    @nn.compact
    def __call__(self, images: jax.Array, batch: Batch) -> jax.Array:
        def conv(features: int, stride: int, name: str, *, bias: bool = True) -> Conv:
            return Conv(features, (4, 4), strides=stride, padding=1, use_bias=bias, name=name,
                        kernel_init=nn.initializers.normal(0.02))

        hidden = nn.leaky_relu(conv(self.width, 2, "conv_0")(images), 0.2)
        for index in range(1, self.layers + 1):
            features = self.width * min(2 ** index, 8)
            hidden = conv(features, 2 if index < self.layers else 1, f"conv_{index}", bias=False)(hidden)
            hidden = nn.leaky_relu(_BatchNorm(name=f"norm_{index}")(hidden, batch), 0.2)
        return conv(1, 1, f"conv_{self.layers + 1}")(hidden)

    def variables_from_torch(self, state: Mapping[str, np.ndarray]) -> Variables:
        """Return the variables of a torch `NLayerDiscriminator(ndf=width, n_layers=layers)` state dict.

        Kernels are moved from OIHW to HWIO. The batch norms' running statistics are
        not read, because no step of REPA-E reads them.
        """
        params: dict[str, dict[str, jax.Array]] = {}

        def put(key: str, module: str, name: str) -> None:
            value = np.asarray(state[key])
            params.setdefault(module, {})[name] = jnp.asarray(
                np.transpose(value, (2, 3, 1, 0)) if value.ndim == 4 else value)

        put("main.0.weight", "conv_0", "kernel")
        put("main.0.bias", "conv_0", "bias")
        position = 2
        for index in range(1, self.layers + 1):
            put(f"main.{position}.weight", f"conv_{index}", "kernel")
            put(f"main.{position + 1}.weight", f"norm_{index}", "weight")
            put(f"main.{position + 1}.bias", f"norm_{index}", "bias")
            position += 3
        put(f"main.{position}.weight", f"conv_{self.layers + 1}", "kernel")
        put(f"main.{position}.bias", f"conv_{self.layers + 1}", "bias")
        return {"params": params}


def _applied(module: nn.Module, variables: Variables, *inputs: jax.Array | Batch) -> jax.Array:
    """`module` over `inputs`, which returns one array."""
    output = module.apply(variables, *inputs)
    assert isinstance(output, jax.Array)
    return output


def hinge_charges(real: jax.Array, fake: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A discriminator's hinge charge on each of its logits, unreduced: `relu(1 - D(real))` for the real
    and `relu(1 + D(fake))` for the fake, the law LADD's discriminator (`adversarial.hinge_discriminator`)
    and REPA-E's (`EndToEnd.regularizer`) both reduce, each its own way."""
    return nn.relu(1.0 - real), nn.relu(1.0 + fake)


@dataclass(frozen=True)
class EndToEnd:
    """REPA-E's end-to-end tuning of the autoencoder.

    `align_weight` is `vae_align_proj_coeff`, the REPA loss's weight in the
    autoencoder's update. The autoencoder's own loss is REPA-E's
    `ReconstructionLoss_Single_Stage` with configs/l1_lpips_kl_gan.yaml:

    - the L1 reconstruction, at `reconstruction_weight`;
    - LPIPS between the images and the reconstruction, at `perceptual_weight`
      (`dew.eval.LPIPSNetwork`, its published weights held frozen under
      `PERCEPTUAL`);
    - the posterior's KL, at `kl_weight`, summed over each latent and averaged
      over the batch;
    - the PatchGAN's generator term, minus the mean logit of the reconstruction,
      at `discriminator_weight` from step `discriminator_start`.

    The PatchGAN (`PatchDiscriminator` at `discriminator_width` and
    `discriminator_layers`) trains on the hinge loss of the images against the
    same step's reconstruction, in `params` as `DISCRIMINATOR`. A weight of 0
    leaves its network out. An affine-free batch norm (`momentum`, `epsilon`)
    normalizes the latents per channel; it replaces the autoencoder's fixed
    latent scale and starts from it.
    """

    align_weight: float = 1.5
    reconstruction_weight: float = 1.0
    perceptual_weight: float = 1.0
    kl_weight: float = 1e-6
    discriminator_weight: float = 0.1
    discriminator_start: int = 0
    discriminator_width: int = 64
    discriminator_layers: int = 3
    momentum: float = 0.1
    epsilon: float = 1e-4

    @property
    def discriminator(self) -> PatchDiscriminator | None:
        """The PatchGAN the recipe trains, or None at `discriminator_weight` 0."""
        if not self.discriminator_weight:
            return None
        return PatchDiscriminator(self.discriminator_width, self.discriminator_layers)

    def initial_statistics(self, shift: ArrayLike, scale: ArrayLike, channels: int) -> Variables:
        """Return the running statistics REPA-E's `init_bn` starts from.

        Per channel, the mean is the autoencoder's latent shift and the variance is
        1 / scale^2.
        """
        scale = jnp.asarray(scale, jnp.float32)
        return {"mean": jnp.broadcast_to(jnp.asarray(shift, jnp.float32), (channels,)),
                "var": jnp.broadcast_to(1.0 / scale ** 2, (channels,))}

    def tuned(self, autoencoder: AutoEncoder, variables: Variables) -> tuple[AutoEncoder, Variables]:
        """Return the autoencoder a task over a tuned run's `variables` decodes with, and its variables.

        The trained weights come from `params/autoencoder` and the running
        statistics from `LATENT_STATS`, both under `autoencoder` (`TunedAutoEncoder`).
        """
        tuned = {TUNED_WEIGHTS: variables["params"][AUTOENCODER], LATENT_STATS: variables[LATENT_STATS]}
        return TunedAutoEncoder(autoencoder, tuned), {**variables, "autoencoder": tuned}

    def normalized(self, latents: jax.Array, statistics: Variables) -> jax.Array:
        """Return `latents` normalized by the running statistics, as the batch norm does in eval mode."""
        return (latents - statistics["mean"]) / jnp.sqrt(statistics["var"] + self.epsilon)

    def batch_normalized(self, latents: jax.Array, statistics: Variables, batch: Batch
                         ) -> tuple[jax.Array, Variables]:
        """Return `latents` normalized by their own statistics, and the updated running statistics.

        The statistics are taken over every axis but the channels, over `batch`'s
        rows (`Objective.row_mean`). This is torch's `BatchNorm2d` in training mode,
        whose running variance is unbiased.
        """
        mean, var = Objective.row_moments(latents, batch, tuple(range(latents.ndim - 1)))
        count = Objective.row_mean(latents[..., 0], batch).mass
        following = {"mean": (1 - self.momentum) * statistics["mean"] + self.momentum * mean,
                     "var": (1 - self.momentum) * statistics["var"]
                     + self.momentum * var * count / (count - 1)}
        return (latents - mean) / jnp.sqrt(var + self.epsilon), following

    def regularizer(self, images: jax.Array, reconstruction: jax.Array, moments: jax.Array, *,
                    perceptual: Variables | None, discriminator: Variables | None,
                    step: jax.Array, batch: Batch) -> tuple[jax.Array, jax.Array, dict[str, Pooled]]:
        """Return the autoencoder's own loss, the discriminator's loss, and their terms.

        `perceptual` is the LPIPS network's variables and `discriminator` the
        PatchGAN's, each None when its weight is 0. The generator term reads the
        discriminator frozen, and the discriminator's hinge loss reads the images and
        the reconstruction frozen, so each loss trains only its own network, from
        the values the step began with. Every mean is over `batch`'s rows
        (`Objective.row_mean`).
        """
        def mean_of(values: jax.Array) -> Ratio:
            # Each term the ratio its mean is over the batch's rows, which a split step pools.
            return Objective.row_mean(values, batch)

        # At least float32, and a float64 run stays float64.
        dtype = at_least_fp32(jnp.result_type(moments, reconstruction))
        mean, log_variance = posterior_moments(moments.astype(dtype))
        axes = tuple(range(1, mean.ndim))
        kl = mean_of(0.5 * jnp.sum(jnp.square(mean) + jnp.exp(log_variance) - 1.0 - log_variance, axis=axes))
        reconstruction = reconstruction.astype(dtype)
        reconstruction_error = mean_of(jnp.abs(images - reconstruction))
        total = self.reconstruction_weight * reconstruction_error.mean()[0] + self.kl_weight * kl.mean()[0]
        terms: dict[str, Pooled] = {"reconstruction": reconstruction_error, "kl": kl}
        if perceptual is not None:
            from dew.eval.lpips import LPIPSNetwork

            perceived = mean_of(_applied(LPIPSNetwork(), perceptual, images, reconstruction))
            terms["perceptual"] = perceived
            total = total + self.perceptual_weight * perceived.mean()[0]
        hinge = jnp.zeros((), dtype)
        network = self.discriminator
        if network is not None and discriminator is not None:
            started = (step >= self.discriminator_start).astype(dtype)
            frozen = jax.lax.stop_gradient(discriminator)
            fooled = mean_of(_applied(network, frozen, reconstruction, batch))
            terms["generator"] = Ratio(-fooled.total, fooled.mass)
            total = total - self.discriminator_weight * started * fooled.mean()[0]
            real, fake = (_applied(network, discriminator, jax.lax.stop_gradient(pixels), batch)
                          for pixels in (images, reconstruction))
            charged_real, charged_fake = hinge_charges(real, fake)
            charged = tuple(mean_of(charge) for charge in (charged_real, charged_fake))
            # Half of each side's mean, from the discriminator's start: the two ratios' means summed.
            terms["discriminator"] = Weighted(tuple(Ratio(started * 0.5 * side.total, side.mass)
                                                    for side in charged), (1.0, 1.0))
            hinge = terms["discriminator"].mean()[0]
        return total, hinge, terms


__all__ = ["AUTOENCODER", "LATENT_STATS", "PERCEPTUAL", "TUNED_WEIGHTS", "EndToEnd", "PatchDiscriminator",
           "TunedAutoEncoder"]
