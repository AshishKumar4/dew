"""Adversarial diffusion distillation: LADD, with ADD's distillation term.

LADD (Sauer et al. 2024, "Fast High-Resolution Image Synthesis with Latent
Adversarial Diffusion Distillation") trains a few-step student against a
projected discriminator built on the frozen teacher. The student's clean
prediction and a real sample are both noised again, and the teacher reads
each. Independent heads on the teacher's token sequences after chosen
blocks score them with the hinge loss. The heads are StyleGAN-T's (Sauer et
al. 2023, autonomousvision/stylegan-t `networks/discriminator.py`
`DiscHead`), with LADD's change from 1D to 2D convolutions over the token
grid, and they are conditioned by projection on the noise level and the
pooled text. ADD (Sauer et al. 2023, "Adversarial Diffusion Distillation")
adds the R1 penalty on each head's input, with gamma 1e-5, and a
distillation term that pulls the student's prediction toward the teacher's
denoising of it, with lambda 2.5 and the exponential weighting alpha_t on
the squared L2 distance. Neither paper publishes its training code. The
heads follow StyleGAN-T's, which `tools/stylegan_t_reference.py` runs, and
the losses follow the papers' equations.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.batch import Batch, Variables
from dew.diffusion.presets import Preset
from dew.diffusion.process import Process
from dew.diffusion.transforms import broadcast_rates
from dew.inputs import InputSpec
from dew.nn.activations import logistic
from dew.nn.blocks import sinusoidal_time
from dew.nn.conv import convolution
from dew.nn.dit import TextContext, masked_mean
from dew.nn.norms import l2_normalized
from dew.nn.precision import accumulated, at_least_fp32
from dew.nn.protocols import Lacks
from dew.nn.sharding import rows_taken
from dew.objectives.base import TEACHER, Aux, Objective, Step

from .end_to_end import hinge_charges
from .objective import DISCRIMINATOR, SPECTRAL, FlowDistillationObjective


class SpectralConv(nn.Module):
    """A convolution whose kernel is divided by its largest singular value,
    estimated by one step of power iteration as torch's `spectral_norm` does
    (`dim=0`: the kernel as an `[out, in * taps]` matrix). The iteration's
    `u` lives in the `spectral` collection and advances when `update`."""

    features: int
    kernel_size: tuple[int, int] = (1, 1)
    circular: bool = True

    @nn.compact
    def __call__(self, x: jax.Array, update: bool) -> jax.Array:
        shape = (*self.kernel_size, x.shape[-1], self.features)
        fan_in = math.prod(shape[:-1])
        bound = 1 / math.sqrt(fan_in)
        kernel = self.param("kernel", lambda key: jax.random.uniform(key, shape, minval=-bound, maxval=bound))
        bias = self.param("bias", lambda key: jax.random.uniform(
            key, (self.features,), minval=-bound, maxval=bound))
        u = self.variable(SPECTRAL, "u", lambda: l2_normalized(jax.random.normal(self.make_rng("params"),
                                                                                (self.features,))))
        # torch's [out, in, kh, kw] flattened per output channel.
        matrix = jnp.transpose(kernel, (3, 2, 0, 1)).reshape(self.features, -1)
        held = jax.lax.stop_gradient(matrix)
        v = l2_normalized(accumulated(jnp.matmul, held.T, u.value))
        following = l2_normalized(accumulated(jnp.matmul, held, v))
        sigma = accumulated(jnp.matmul, following, accumulated(jnp.matmul, matrix, v))
        if update and not self.is_initializing():
            u.value = following
        pad = [(size // 2, size // 2) for size in self.kernel_size]
        if self.circular:
            x = jnp.pad(x, [(0, 0), *pad, (0, 0)], mode="wrap")
            pad = [(0, 0), (0, 0)]
        # The library's convolution of the normalized kernel, placed and at the precision its own layers run.
        return convolution(x, (kernel / sigma).astype(x.dtype), pad) + bias


def patch_grid(shape: tuple[int, ...], tokens: int) -> tuple[int, int]:
    """The rows and columns of square patches a teacher lays `tokens` tokens of an image batch `shape`
    `[B, H, W, C]` in, row by row (a DiT's patchify): the patch side whose grid over `H` and `W` holds
    `tokens` patches, as `SimpleDiT.image_lengths` counts them. Refused where no such grid holds them (not
    one image's patches, or patches of another shape)."""
    if len(shape) != 4:
        raise ValueError(f"LADD's 2D heads read an image batch [B, H, W, C], not {shape}")
    height, width = shape[1:3]
    area, held = divmod(height * width, tokens)
    side = math.isqrt(area)
    if held or side * side != area or height % side or width % side:
        raise ValueError(f"LADD's 2D heads read {tokens} tokens as no grid of square patches over a "
                         f"{height}x{width} image")
    return height // side, width // side


class BatchNormLocal(nn.Module):
    """StyleGAN-T's `BatchNormLocal`: each channel normalized over the
    positions and the samples of groups of `virtual_batch`, with an affine
    map and no running statistics. A group's samples are `batch`'s rows
    (`Objective.row_mean`)."""

    virtual_batch: int = 8
    eps: float = 1e-5

    @nn.compact
    def __call__(self, x: jax.Array, batch: Batch) -> jax.Array:
        from dew.batch import VALID_ROWS

        rows, height, width, channels = x.shape
        size = min(self.virtual_batch, rows)
        groups = math.ceil(rows / size)
        padded_rows = groups * size
        pad = padded_rows - rows
        if pad:
            padded_x = jnp.pad(x, ((0, pad), (0, 0), (0, 0), (0, 0)))
            padded_real = jnp.pad(Objective.real_rows(batch, rows), ((0, pad),), constant_values=False)
            moment_batch: Batch = {VALID_ROWS: padded_real}
        else:
            padded_x, moment_batch = x, batch
        grouped = padded_x.reshape(groups, size, height * width, channels)
        mean, var = (jnp.expand_dims(moment, (1, 2))
                     for moment in Objective.row_moments(grouped, moment_batch, (1, 2), rows=(0, 1)))
        normalized = ((grouped - mean) / jnp.sqrt(var + self.eps)).reshape(
            padded_rows, height, width, channels)[:rows]
        weight = self.param("weight", nn.initializers.ones, (channels,))
        bias = self.param("bias", nn.initializers.zeros, (channels,))
        return normalized * weight + bias


class Block(nn.Module):
    """StyleGAN-T's `make_block`: a spectral convolution with circular
    padding, the local batch norm and a leaky ReLU."""

    features: int
    kernel_size: tuple[int, int]

    @nn.compact
    def __call__(self, x: jax.Array, update: bool, batch: Batch) -> jax.Array:
        y = SpectralConv(self.features, self.kernel_size, name="conv")(x, update)
        return nn.leaky_relu(BatchNormLocal(name="norm")(y, batch), 0.2)


class Head(nn.Module):
    """StyleGAN-T's `DiscHead` on a `[B, H, W, C]` token grid: a 1x1 block,
    a residual block of `kernel_size` scaled by 1/sqrt(2), a 1x1 spectral
    convolution to `cmap_dim` channels, and the projection onto the
    condition's map, summed over channels over sqrt(cmap_dim): one logit per
    position. The condition's map is StyleGAN-T's `FullyConnectedLayer`, a
    dense layer whose weight is scaled by 1/sqrt(its input width)."""

    cmap_dim: int = 64
    kernel_size: tuple[int, int] = (9, 9)

    @nn.compact
    def __call__(self, x: jax.Array, condition: jax.Array, update: bool, batch: Batch) -> jax.Array:
        channels = x.shape[-1]
        h = Block(channels, (1, 1), name="block_0")(x, update, batch)
        # IEEE division: XLA takes a division by a constant as a product with its rounded reciprocal.
        h = (Block(channels, self.kernel_size, name="block_1")(h, update, batch) + h) / math.sqrt(2)
        out = SpectralConv(self.cmap_dim, (1, 1), circular=False, name="cls")(
            h, update)
        weight = self.param("cmapper_weight", nn.initializers.normal(1.0),
                            (condition.shape[-1], self.cmap_dim))
        cmap_bias = self.param("cmapper_bias", nn.initializers.zeros, (self.cmap_dim,))
        cmap = accumulated(jnp.matmul, condition, weight / math.sqrt(condition.shape[-1])) + cmap_bias
        return jnp.sum(out * cmap[:, None, None, :], axis=-1) / math.sqrt(self.cmap_dim)


class Heads(nn.Module):
    """One `Head` per teacher feature layer, conditioned on the noise level's
    embedding and the pooled text."""

    layers: int
    cmap_dim: int = 64
    kernel_size: tuple[int, int] = (9, 9)

    @nn.compact
    def __call__(self, features: Sequence[jax.Array], condition: jax.Array, update: bool,
                 batch: Batch) -> list[jax.Array]:
        return [Head(self.cmap_dim, self.kernel_size, name=f"head_{index}")(grid, condition, update, batch)
                for index, grid in enumerate(features)]


def hinge_discriminator(real: Sequence[jax.Array], fake: Sequence[jax.Array]) -> jax.Array:
    """Each row's hinge loss, relu(1 - D(real)) + relu(1 + D(fake)), meaned
    over every head's every logit as StyleGAN-T's concatenated logits are."""
    charged_real, charged_fake = hinge_charges(_logits(real), _logits(fake))
    return jnp.mean(charged_real, axis=-1) + jnp.mean(charged_fake, axis=-1)


def hinge_generator(fake: Sequence[jax.Array]) -> jax.Array:
    """Each row's generator loss, -D(fake), meaned over every logit."""
    return -jnp.mean(_logits(fake), axis=-1)


def _logits(scores: Sequence[jax.Array]) -> jax.Array:
    return jnp.concatenate([score.reshape(score.shape[0], -1) for score in scores], axis=-1)


def r1_penalty(score, features: Sequence[jax.Array], batch: Batch) -> jax.Array:
    """ADD's R1, computed on each head's input: per row, the summed squared
    gradient of that head's mean logit with respect to its input features.
    `score(features)` is the list of each head's logits, summed over
    `batch`'s rows (`Objective.row_mean`)."""
    def total(features):
        return sum(Objective.row_mean(jnp.mean(head.reshape(head.shape[0], -1), axis=-1), batch).total
                   for head in score(features))
    gradients = jax.grad(total)(list(features))
    return jnp.sum(jnp.stack([
        jnp.sum(jnp.square(g).reshape(g.shape[0], -1), axis=-1) for g in gradients]), axis=0)


class AdversarialDistillationObjective(FlowDistillationObjective):
    """Trains LADD, with ADD's R1 penalty and its distillation term.

    The student starts from the teacher's weights (`FlowDistillationObjective`),
    and a `Head` reads the teacher's token grid after each layer in
    `feature_layers`, at least one. The
    student's time is drawn from `student_times`, and the renoising level
    from LADD's logit-normal with `renoise_times` (mean 1, std 1, the
    high-noise setting the paper uses for images).

    The discriminator and the student train in the same step, each through
    its own loss with the other stopped. StyleGAN-T, whose heads these are,
    alternates a generator step and a discriminator step, and neither LADD
    nor ADD says which it does. The heads' spectral norms take one power
    iteration per step. The real pass iterates and keeps its `u`; the held,
    fake and R1 passes iterate from that `u` and keep nothing, while
    StyleGAN-T keeps the `u` of each training pass.

    The discriminator adds `r1_weight` (ADD's gamma, 1e-5) times R1 on its
    real inputs. The student adds `distillation_weight` (ADD's lambda, 2.5)
    times alpha_t ||x_0 - sg(teacher's x_0 of the renoised x_0)||^2, summed
    over the sample. LADD itself drops that term when it trains on synthetic
    data, and on CIFAR-10 at 32 pixels the term at 2.5 dominated and the
    student did better without it. Sampling runs `Consistency`.
    """

    network = DISCRIMINATOR

    def __init__(self, model: nn.Module, process: Process | Preset, inputs: InputSpec, *,
                 feature_layers: tuple[str, ...], student_times: tuple[float, ...] = (1.0, 0.75, 0.5, 0.25),
                 renoise_times: tuple[float, float] = (1.0, 1.0), distillation_weight: float = 2.5,
                 r1_weight: float = 1e-5, cmap_dim: int = 64, kernel_size: tuple[int, int] = (9, 9),
                 time_features: int = 256, steps: int = 2, **kwargs):
        if not feature_layers:
            raise ValueError("the discriminator reads the teacher's tokens after at least one layer")
        super().__init__(model, process, inputs, steps=steps, **kwargs)
        self.feature_layers, self.student_times = feature_layers, student_times
        self.renoise_times = renoise_times
        self.distillation_weight, self.r1_weight = distillation_weight, r1_weight
        self.time_features = time_features
        self.heads = Heads(len(feature_layers), cmap_dim, kernel_size)

    def network_variables(self, key: jax.Array, state: Variables) -> Variables:
        """The heads, drawn on the teacher's token grids."""
        given = jax.tree.map(lambda value: value[:1], self.encode(state["encoders"]))
        x = jnp.zeros((1, *self.latent_shape))
        features = jax.eval_shape(lambda: self._features(state[TEACHER], x, jnp.ones((1,)), given))
        condition = self._condition(jnp.ones((1,)), given, at_least_fp32(x.dtype))
        heads = self.heads.init(jax.random.fold_in(key, 3), [jnp.zeros(f.shape, f.dtype) for f in features],
                                condition, update=False, batch={})
        return {"params": {DISCRIMINATOR: heads["params"]}, SPECTRAL: heads[SPECTRAL]}

    def _condition(self, time: jax.Array, conditions, dtype) -> jax.Array:
        """The heads' condition at `dtype`, the step's (float32 at least): the noise level's sinusoidal
        embedding and, where the model reads text, its pooled states (row 9782: float32 whatever the step's
        precision, so a float64 truth ran the heads in float32)."""
        parts = [sinusoidal_time(time, self.time_features, dtype=dtype)]
        parts += [masked_mean(value.hidden, value.mask).astype(dtype)
                  for value in conditions.values() if isinstance(value, TextContext)]
        return jnp.concatenate(parts, axis=-1)

    def _features(self, teacher: Variables, x, t, conditions) -> list[jax.Array]:
        """The teacher's token grid after each feature layer at `(x, t)`."""
        schedule = self.process.schedule
        layers = self.feature_layers
        _, captured = self.teacher.apply(teacher, x, schedule.model_time(t), **conditions,
                                         capture_intermediates=lambda module, method: (
                                             method == "__call__" and module.name in layers),
                                         mutable=["intermediates"])
        # Flax opens the collection only when a layer was captured.
        kept = dict(captured).get("intermediates", {})
        missing = [name for name in self.feature_layers if name not in kept]
        if missing:
            raise Lacks("features", f"the teacher has no layers {missing} to read features after")
        grids = []
        for name in self.feature_layers:
            tokens = jnp.asarray(kept[name]["__call__"][0])
            grids.append(tokens.reshape(tokens.shape[0], *patch_grid(x.shape, tokens.shape[1]),
                                        tokens.shape[-1]).astype(at_least_fp32(tokens.dtype)))
        return grids

    def loss(self, variables, batch, step: Step):
        # Each example's times, noises and posterior draw are its own (`Step.sample`).
        encode_key, drop_key, _, _, _ = jax.random.split(step.key, 5)
        samples = self.clean_samples(variables, batch, encode_key, step)
        count = samples.shape[0]
        schedule = self.process.schedule
        assert self.process.prediction is not None
        conditions = self._dropped(*self._conditions(variables, batch, drop_key, step), batch, step)
        steps = len(self.student_times)
        indices = step.sample("student times", lambda key: jax.random.randint(key, (), 0, steps, jnp.int32),
                              rows=count)
        t = rows_taken(jnp.asarray(self.student_times), indices)
        # Float32 draws, as the step's others are, at any precision, read at the step's: its samples' and its
        # student's parameters' widest, float32 at least.
        dtype = at_least_fp32(jnp.result_type(samples, *jax.tree.leaves(variables["params"])))
        noise = step.sample("noise", jax.random.normal, samples.shape[1:], dtype=jnp.float32,
                            rows=count).astype(dtype)
        noisy, _, _ = self.process.prediction.forward_diffusion(samples, noise,
                                                                 broadcast_rates(schedule, t, samples))
        # The student's call opens what the step sows (`Step.sown`), the forward the loss trains.
        student = self.process.denoiser(self.model, self.model_variables(variables), conditions,
                                        schedule=schedule, opened=step.sown())
        output, sown = student.raw_observed(noisy, t)
        clean, _ = student.convert(noisy, t, output)

        mean, std = self.renoise_times
        level = logistic(mean + std * step.sample("renoise times", jax.random.normal, (),
                                                        dtype=jnp.float32, rows=count).astype(dtype))
        rates = broadcast_rates(schedule, level, samples)
        renoise = step.sample("renoise", jax.random.normal, samples.shape[1:], dtype=jnp.float32,
                              rows=count).astype(dtype)
        teacher = jax.lax.stop_gradient(variables[TEACHER])

        def renoised(x):
            return rates[0] * x + rates[1] * renoise

        real = self._features(teacher, renoised(samples), level, conditions)
        fake = self._features(teacher, renoised(clean), level, conditions)
        # The discriminator's pass reads the same features without the student's gradient.
        held = jax.tree.map(jax.lax.stop_gradient, fake)
        condition = jax.lax.stop_gradient(self._condition(schedule.model_time(level), conditions,
                                                          jnp.result_type(dtype, *real)))
        heads = variables["params"][DISCRIMINATOR]

        def score(head_params, spectral, features, *, update=False):
            scores, updated = self.heads.apply(
                {"params": head_params, SPECTRAL: spectral}, features, condition,
                update=update, batch=batch, mutable=[SPECTRAL] if step.training else [])
            return scores, updated[SPECTRAL] if step.training else spectral

        real_scores, spectral = score(heads, variables[SPECTRAL], real, update=step.training)
        held_scores, _ = score(heads, spectral, held)
        fake_scores, _ = score(jax.lax.stop_gradient(heads), spectral, fake)
        discriminator = hinge_discriminator(real_scores, held_scores)
        generator = hinge_generator(fake_scores)
        total = discriminator + generator
        metrics = {"discriminator": jnp.mean(discriminator), "generator": jnp.mean(generator)}
        if self.r1_weight > 0:
            r1 = r1_penalty(lambda features: score(heads, spectral, features)[0],
                            [jax.lax.stop_gradient(f) for f in real], batch)
            metrics["r1"] = jnp.mean(r1)
            total = total + self.r1_weight * r1
        if self.distillation_weight > 0:
            target, _ = self.process.denoiser(self.teacher, teacher, conditions, schedule=schedule)(
                renoised(jax.lax.stop_gradient(clean)), level)
            distance = jnp.sum(jnp.square(clean - jax.lax.stop_gradient(target)),
                               axis=tuple(range(1, clean.ndim)))
            distillation = self.distillation_weight * schedule.rates(level)[0] * distance
            metrics["distillation"] = jnp.mean(distillation)
            total = total + distillation
        updates = {SPECTRAL: jax.lax.stop_gradient(spectral)} if step.training else None
        # The student's own call's records: the teacher and the discriminator's heads open none.
        _, inspected, amax = (None, None, None) if sown is None else step.observed(sown)
        return self.row_mean(total, batch), Aux(metrics=metrics, variables=updates, inspected=inspected,
                                                amax=amax)


__all__ = ["AdversarialDistillationObjective"]
