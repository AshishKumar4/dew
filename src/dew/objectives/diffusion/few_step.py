"""Few-step generators trained from scratch: MeanFlow and shortcut models.

MeanFlow (Geng et al. 2025, "Mean Flows for One-step Generative Modeling")
trains a model of the average velocity u(z_t, r, t) over [r, t] through the
MeanFlow identity u = v - (t - r) du/dt, where one JVP takes the total
derivative along the flow. One step of the average velocity then crosses the
whole interval. The official code is Gsunshine/meanflow's `MeanFlow`, in
JAX, which `tools/meanflow_reference.py` runs.

Shortcut models (Frans et al. 2025, "One Step Diffusion via Shortcut
Models") train a velocity conditioned on its step size d. They train flow
matching at the smallest step, and on a fraction of the batch they train
self-consistency: one step of 2d equals two steps of d. The official code is
kvfrans/shortcut-models' `get_targets`, in JAX.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew.batch import Variables
from dew.diffusion.presets import Preset
from dew.diffusion.process import Process
from dew.diffusion.schedules import FlowMatchingScheduler, expand
from dew.diffusion.transforms import FlowMatchPredictionTransform, broadcast_rates
from dew.inputs import InputSpec
from dew.nn.attention import forward_mode_attention
from dew.nn.inspection import INSPECTED
from dew.nn.protocols import IntervalModel, Lacks
from dew.nn.sharding import explicit_spec, rows_taken
from dew.objectives.base import Aux, Step, model_rngs
from dew.sampling.solvers import Euler, Solver

from .objective import DiffusionObjective, _own_loss

Velocity = Callable[[jax.Array, jax.Array, jax.Array], jax.Array]
"""An average velocity u(z, t, r) over [r, t]."""


def intervals(t: jax.Array, r: jax.Array, instantaneous: float, places: jax.Array | None = None,
              total: int | None = None) -> tuple[jax.Array, jax.Array]:
    """Return MeanFlow's (t, r) interval draw from two independent times.

    The later time is t and the earlier is r. The first `instantaneous`
    fraction of the update's `total` examples takes r = t, the plain
    flow-matching case (the reference's `sample_tr`), by each row's place
    among them (`Step.places`; by default the rows, all of the update).
    """
    t, r = jnp.maximum(t, r), jnp.minimum(t, r)
    places = jnp.arange(t.shape[0]) if places is None else places
    total = t.shape[0] if total is None else total
    return t, jnp.where(places < int(total * instantaneous), t, r)


def guided_velocity(v, unconditional, conditional, omega, kappa):
    """Return MeanFlow's training-time guided target velocity (the reference's `guidance_fn`).

    It mixes the sample's v with the model's own unconditional and
    conditional velocities: omega v + (1 - omega - kappa) v_u + kappa v_c.
    With kappa 0 this is v_u + omega (v - v_u).
    """
    return omega * v + (1 - omega - kappa) * unconditional + kappa * conditional


def mean_flow_target(velocity: Velocity, z, t, r, v, trained: Velocity | None = None
                     ) -> tuple[jax.Array, jax.Array]:
    """Return the model's average velocity at (z, t, r) and its regression target v - (t - r) du/dt.

    One JVP, traced for forward mode (`forward_mode_attention`), takes the
    derivative along (dz/dt, dt/dt, dr/dt) = (v, 1, 0); the velocity the loss
    trains comes from the ordinary forward, which a fused attention kernel
    differentiates in reverse, as sCM's student does, `trained`'s where given
    (one that records what its call sows). No gradient flows through the target.
    """
    with forward_mode_attention():
        _, derivative = jax.jvp(velocity, (z, t, r), (v, jnp.ones_like(t), jnp.zeros_like(r)))
    target = v - expand(jnp.clip(t - r, 0.0, 1.0), derivative) * derivative
    return (velocity if trained is None else trained)(z, t, r), jax.lax.stop_gradient(target)


def adaptive_loss(u, target, power: float, epsilon: float) -> jax.Array:
    """Return MeanFlow's adaptively weighted loss for each row.

    Each row's squared error is summed over its entries and divided by the
    stopped (error + epsilon)^power. Power 0 gives the plain error, and
    power 1 gives a loss near one per row.
    """
    error = jnp.sum(jnp.square(u - target), axis=tuple(range(1, u.ndim)))
    return error / jax.lax.stop_gradient((error + epsilon) ** power)


def shortcut_levels(rows: int, sections: int) -> jax.Array:
    """Return the step levels of the self-consistency rows, where level l is a step of 2^-l.

    Each level gets `rows // log2(sections)` rows, starting with the finest
    level, log2(sections) - 1, and ending with level 0. The remaining rows are
    also at level 0, one step across the whole path (the reference's
    `get_targets`).
    """
    count = int(np.log2(sections))
    levels = jnp.repeat(count - 1 - jnp.arange(count), rows // count)
    return jnp.concatenate([levels, jnp.zeros(rows - levels.shape[0], levels.dtype)])


def shortcut_target(velocity: Velocity, x, sigma, step) -> jax.Array:
    """Return the self-consistency target for one step of size `step` from `x` at `sigma`.

    The target is the mean velocity of two steps of half that size, with each
    state clipped to [-4, 4] as the reference clips it.
    `velocity(x, sigma, sigma - step)` is the model's velocity over the
    interval to `sigma - step`.
    """
    half = step / 2
    first = velocity(x, sigma, sigma - half)
    midway = jnp.clip(x - expand(half, x) * first, -4, 4)
    second = velocity(midway, sigma - half, sigma - step)
    return jax.lax.stop_gradient(jnp.clip((first + second) / 2, -4, 4))


_EULER = Euler()

SMOOTH_TIME_SCALE = 0.002
"""The recommended Fourier time scale for losses with time derivatives,
used when a run config names none. On a 2-D two-class toy (RTX 4080),
one-step class accuracy at simple_dit's
default 16 against 0.002 was MeanFlow 23% against 99%, an sCM student 11%
against 98.6%."""


def _interval_velocity(model: nn.Module, process: Process, method: str, preset: str) -> None:
    """Refuse what an interval method cannot train: a process other than the
    unshifted linear path's interval velocity, or a model that embeds no
    duration (`IntervalModel` with `interval` set)."""
    schedule = process.schedule
    if not (process.interval and isinstance(schedule, FlowMatchingScheduler) and schedule.shift == 1.0
            and isinstance(process.prediction, FlowMatchPredictionTransform)):
        raise ValueError(f"{method} trains an interval model of velocity on the unshifted linear path; "
                         f"build the process with {preset}")
    if not (isinstance(model, IntervalModel) and model.interval):
        raise Lacks("interval", f"{method} hands its model each interval's duration, and a "
                        f"{type(model).__name__} embeds none: train an IntervalModel with interval set, "
                        f"as simple_dit(interval=True)")


def _model_velocity(model: nn.Module, schedule, key: jax.Array, variables, conditions, *,
                    train: bool, recorded: list[Variables] | None = None) -> Velocity:
    """`model` at `variables` as a `Velocity`: `(x, t, r)` to its output at `t`'s model time given the
    `conditions` and the interval's model-time duration to `r`, with `key`'s dropout where `train`;
    where `recorded` is given, each call opens what the watched modules sow (`INSPECTED`) and appends
    it, in the trace that calls it."""
    def over(x, t, r) -> jax.Array:
        arguments = (variables, x, schedule.model_time(t))
        keywords = {**conditions, "duration": schedule.model_time(t) - schedule.model_time(r),
                    "train": train, "rngs": model_rngs(key, training=train)}
        if recorded is None:
            output = model.apply(*arguments, **keywords)
        else:
            output, sown = model.apply(*arguments, **keywords, mutable=[INSPECTED])
            recorded.append(dict(sown).get(INSPECTED, {}))
        assert isinstance(output, jax.Array)
        return output
    return over


class MeanFlowObjective(DiffusionObjective):
    """Trains MeanFlow on an interval process (`presets.MeanFlow`).

    `instantaneous` is the fraction of rows trained at r = t (the reference's
    `data_proportion`, 0.75). `omega` and `kappa` set the training-time
    guidance, applied where t lies in `guidance_interval`; omega 1 and kappa
    0 train without guidance. `norm_p` and `norm_eps` are the adaptive
    weighting's power and epsilon.

    The condition is dropped on `unconditional_prob` of the rows, and the
    target of a dropped row is the unguided v. As in the reference's
    `cond_drop`, the dropped rows are the first ones, as many as a draw at
    that rate counts. They therefore fall on the instantaneous rows, which is
    where the training-time guidance reads the unconditional velocity.
    Sampling takes `steps - 1` Euler steps of the average velocity, one by
    default. It uses no guidance, because the guidance is trained into the
    model.

    The loss differentiates the model with respect to time, so the model's
    time embedding must be smooth in time. A run config sets
    `simple_dit(time_scale=0.002)` for this, in place of the default 16.
    """

    def __init__(self, model: nn.Module, process: Process | Preset, inputs: InputSpec, *,
                 instantaneous: float = 0.75, omega: float = 1.0, kappa: float = 0.0,
                 guidance_interval: tuple[float, float] = (0.0, 1.0), norm_p: float = 1.0,
                 norm_eps: float = 0.01, solver: Solver = _EULER, steps: int = 2, **kwargs):
        _own_loss("MeanFlow", kwargs)
        super().__init__(model, process, inputs, solver=solver, steps=steps, **kwargs)
        _interval_velocity(self.model, self.process, "MeanFlow", "presets.MeanFlow")
        self.instantaneous, self.omega, self.kappa = instantaneous, omega, kappa
        self.guidance_interval = guidance_interval
        self.norm_p, self.norm_eps = norm_p, norm_eps

    def _draws(self, step: Step, count: int, shape) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """The loss's randomness, each row's its example's own (`Step.sample`): two training times per
        row, the noise, and a uniform per row, whose count under `unconditional_prob` is how many rows
        drop their condition."""
        schedule = self.process.schedule

        def time(key):
            return schedule.sample_t(key, 1)[0]

        return (step.sample("times", time, rows=count), step.sample("earlier times", time, rows=count),
                step.sample("noise", jax.random.normal, shape[1:], dtype=jnp.float32, rows=count),
                step.sample("condition dropout", jax.random.uniform, (), dtype=jnp.float32, rows=count))

    def loss(self, variables, batch, step: Step):
        encode_key, condition_key, _, dropout_key = jax.random.split(step.key, 4)
        samples = self.clean_samples(variables, batch, encode_key, step)
        count = samples.shape[0]
        schedule = self.process.schedule
        given, blank = self._conditions(variables, batch, condition_key, step)
        first, second, noise, _ = self._draws(step, count, samples.shape)
        # The update's first examples by place take each role, as its whole batch's first rows do.
        places, total = step.places(count)
        t, r = intervals(first, second, self.instantaneous, places, total)
        t, r = step.boundary("interval end", t), step.boundary("interval start", r)
        z, _, v = self.process.prediction.forward_diffusion(
            samples, noise, broadcast_rates(schedule, t, samples)
        )
        velocity = functools.partial(_model_velocity, self.model, schedule, dropout_key,
                                     self.model_variables(variables))

        if self.omega != 1.0 or self.kappa != 0.0:
            start, stop = self.guidance_interval
            inside = (t >= start) & (t <= stop)
            omega = expand(jnp.where(inside, self.omega, 1.0), v)
            kappa = expand(jnp.where(inside, self.kappa, 0.0), v)
            guided = jax.lax.stop_gradient(
                guided_velocity(
                    v,
                    velocity(blank, train=False)(z, t, t),
                    velocity(given, train=False)(z, t, t),
                    omega,
                    kappa,
                )
            )
        else:
            guided = v
        update = step.sample_update("condition dropout", jax.random.uniform, (), dtype=jnp.float32,
                                    rows=count)
        dropped = step.boundary("dropped conditions", places < jnp.sum(update < self.unconditional_prob))
        conditions = jax.tree.map(lambda value, null: jnp.where(expand(dropped, value), null, value),
                                  given, blank)
        guided = jnp.where(expand(dropped, v), v, guided)
        # The forward the loss trains records what the watched modules sow, the JVP's apart.
        recorded: list[Variables] | None = [] if step.watched is not None else None
        trained = None if recorded is None else velocity(conditions, train=step.training, recorded=recorded)
        u, target = mean_flow_target(velocity(conditions, train=step.training), z, t, r, guided,
                                     trained=trained)
        losses = adaptive_loss(u, target, self.norm_p, self.norm_eps)
        inspected = None if recorded is None else recorded[0]
        return self.row_mean(losses, batch), Aux(metrics={}, inspected=inspected)


# The noise a shortcut model's path keeps at the data end, the reference's
# (1 - 1e-5) in x_t = (1 - (1 - 1e-5) t) x_0 + t x_1.
_NOISE_FLOOR = 1e-5


class ShortcutObjective(DiffusionObjective):
    """Trains a shortcut model on an interval process (`presets.Shortcut`).

    `sections` is the finest grid, the reference's `denoise_timesteps` (128),
    a power of two.
    Flow-matching rows train at one step of 1 / sections, on times of that
    grid. One row in `bootstrap_every` (8) trains self-consistency at a level
    from `shortcut_levels`, on times of that level's grid. Its target is two
    half steps of the EMA weights when the run keeps them. The condition is
    dropped on `unconditional_prob` of the flow-matching rows.

    The path is the reference's, whose noise never quite vanishes. The state
    at t is (1 - (1 - 1e-5) t) noise + t data, where Dew's sigma is 1 - t,
    and the velocity toward the noise is (1 - 1e-5) noise - data. Sampling
    takes `steps - 1` equal Euler steps with no guidance. Step counts that
    are powers of two up to `sections` are the ones the model trained at.
    """

    def __init__(self, model: nn.Module, process: Process | Preset, inputs: InputSpec, *,
                 sections: int = 128, bootstrap_every: int = 8, solver: Solver = _EULER, steps: int = 2,
                 **kwargs):
        if sections < 2 or sections & (sections - 1):
            raise ValueError(f"sections is a power of two, not {sections}")
        _own_loss("a shortcut model", kwargs)
        super().__init__(model, process, inputs, solver=solver, steps=steps, **kwargs)
        _interval_velocity(self.model, self.process, "a shortcut model", "presets.Shortcut")
        self.sections, self.bootstrap_every = sections, bootstrap_every

    def _draws(self, step: Step, count: int, grid: jax.Array, shape
               ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """The loss's randomness, each row's its example's own (`Step.sample`): each row's time index
        below its `grid`, an integer below `sections` reduced by the grid, which divides it, the noise,
        and whether a flow-matching row drops its condition."""
        sections = self.sections
        drawn = step.sample("time index", lambda key: jax.random.randint(key, (), 0, sections, jnp.int32),
                            rows=count)
        probability = jnp.float32(self.unconditional_prob)
        return (drawn % grid.astype(jnp.int32),
                step.sample("noise", jax.random.normal, shape[1:], dtype=jnp.float32, rows=count),
                step.sample("condition dropout", lambda key: jax.random.bernoulli(key, probability),
                            rows=count))

    def loss(self, variables, batch, step: Step):
        encode_key, condition_key, _, dropout_key = jax.random.split(step.key, 4)
        samples = self.clean_samples(variables, batch, encode_key, step)
        count = samples.shape[0]
        schedule = self.process.schedule
        given, blank = self._conditions(variables, batch, condition_key, step)

        # The update's first examples by place bootstrap, one in `bootstrap_every`, each at its level.
        places, total = step.places(count)
        rows = total // self.bootstrap_every
        bootstrap = places < rows
        levels = shortcut_levels(max(rows, 1), self.sections)
        level = rows_taken(levels, jnp.clip(places, 0, levels.shape[0] - 1))
        grid = step.boundary("level grid", jnp.where(bootstrap, 2.0 ** level, float(self.sections)))
        index, noise, dropping = self._draws(step, count, grid, samples.shape)
        # Data at t = index / grid in the reference's time, on its path; Dew's sigma is 1 - t.
        t = step.boundary("data times", index / grid)
        sigma = 1 - t
        x = (1 - (1 - _NOISE_FLOOR) * expand(t, samples)) * noise + expand(t, samples) * samples
        v = (1 - _NOISE_FLOOR) * noise - samples
        step_size = jnp.where(bootstrap, 2.0 ** -level, 1 / self.sections)
        dropped = step.boundary("dropped conditions", ~bootstrap & dropping)
        conditions = jax.tree.map(lambda value, null: jnp.where(expand(dropped, value), null, value),
                                  given, blank)

        velocity = functools.partial(_model_velocity, self.model, schedule, dropout_key)
        teacher = self.model_variables(jax.lax.stop_gradient(variables if step.ema is None else step.ema))
        def taught(conditions):
            return velocity(teacher, conditions, train=False)

        # A target computed apart from the model the loss trains, which a whole update and its parts
        # take by different paths (`_bootstrapped`), so each example's is a boundary of its own.
        target = step.boundary("shortcut targets", jnp.where(expand(bootstrap, v), self._bootstrapped(
            taught, given, bootstrap, rows, count, total, x, sigma, step_size), v))
        # The student's own call through its velocity (`_model_velocity`), recording what a watched step
        # sows.
        recorded: list[Variables] | None = [] if step.watched is not None else None
        u = velocity(self.model_variables(variables), conditions, train=step.training,
                     recorded=recorded)(x, sigma, sigma - step_size)
        losses = jnp.square(u - target)
        inspected = None if recorded is None else recorded[0]
        return self.row_mean(losses, batch), Aux(metrics={}, inspected=inspected)

    @staticmethod
    def _bootstrapped(taught, given, bootstrap, rows, count, total, x, sigma, step_size) -> jax.Array:
        """The self-consistency target of every row the update bootstraps (`bootstrap`), any value
        elsewhere, `taught(conditions)` the teacher's velocity. The teacher reads no more rows than the batch
        holds of the update's `rows` bootstrapping ones, gathered where the batch is split by no Explicit
        axis (JAX's gather of one takes its output's placement, which a count of them sets none of), and
        none where a part of an update holds none of them (`lax.cond`, its batch's rows read alike on every
        rank)."""
        size = min(count, rows)
        if not size:
            return jnp.zeros_like(x)

        def target():
            if size == count or explicit_spec(x) is not None:
                return shortcut_target(taught(given), x, sigma, step_size)
            # Past the batch's bootstrapping rows, an index no row holds: read as its last row, set nowhere.
            held = jnp.nonzero(bootstrap, size=size, fill_value=count)[0]

            def picked(value):
                return jnp.take(value, held, axis=0, mode="clip")

            found = shortcut_target(taught(jax.tree.map(picked, given)), picked(x), picked(sigma),
                                    picked(step_size))
            return jnp.zeros_like(x).at[held].set(found, mode="drop")

        if count == total:
            return target()
        # The teacher's target type, its velocity's dtype, placed as the rows are.
        dtype = jax.eval_shape(target).dtype
        return jax.lax.cond(jnp.any(bootstrap), target, lambda: jnp.zeros_like(x, dtype=dtype))


__all__ = ["MeanFlowObjective", "ShortcutObjective", "adaptive_loss", "guided_velocity", "intervals",
           "mean_flow_target", "shortcut_levels", "shortcut_target"]
