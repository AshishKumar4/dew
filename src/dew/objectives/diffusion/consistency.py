"""Continuous-time consistency distillation (sCM) combined with distribution
matching (DMD2), which together make rCM.

sCM (Lu & Song 2025, "Simplifying, Stabilizing and Scaling Continuous-Time
Consistency Models") trains a student F on TrigFlow, x_t = cos(t) x_0 +
sin(t) z, toward the tangent of the teacher's probability-flow ODE. One JVP
gives the student's time derivative along the ODE, and the loss pulls F
toward F plus the normalized tangent g. DMD2 (Yin et al. 2024, "Improved
Distribution Matching Distillation for Fast Image Synthesis") moves the
student's few-step samples along the difference between a fake score,
trained on those samples, and the teacher's score. rCM (Zheng et al. 2025,
"Large Scale Diffusion Distillation via Score-Regularized Continuous-Time
Consistency") combines the two. The official code is NVlabs/rcm's
`T2VDistillModel_rCM`.

Every network here is a rectified-flow velocity model on Dew's `Flow`
process. `trig_prediction` reads one on TrigFlow the way rCM's
`RectifiedFlow_TrigFlowWrapper` does, at rf time sin t / (cos t + sin t).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Sequence
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import linen as nn

from dew.batch import Variables, part
from dew.diffusion.presets import Preset
from dew.diffusion.process import Process
from dew.diffusion.schedules import FlowMatchingScheduler, expand
from dew.diffusion.schedules.flow import static_shift
from dew.held_updates import phased
from dew.inputs import InputSpec
from dew.nn.activations import logistic
from dew.nn.attention import forward_mode_attention
from dew.nn.inspection import INSPECTED
from dew.objectives.base import TEACHER, Aux, EMASpec, ProgramModule, Step
from dew.sampling.guidance import guide

from .objective import FAKE_SCORE, FlowDistillationObjective

Velocity = Callable[[jax.Array, jax.Array], jax.Array]
"""A rectified-flow velocity v(x, rf) at rf time."""


def trigflow_corrupted(clean, noise, t):
    """rCM's TrigFlow corruption of `clean` by `noise` at time `t`: `cos(t) * clean + sin(t) * noise`, the
    time broadcast over each sample (TrigFlow, Lu & Song 2024), the one path every loss here corrupts by."""
    return expand(jnp.cos(t), clean) * clean + expand(jnp.sin(t), clean) * noise


def trig_prediction(velocity: Velocity, x: jax.Array, t: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return (x_0, F) of a velocity model at TrigFlow `(x, t)`.

    The input and the time are first scaled to rf. Then
    x_0 = x / (cos + sin) - rf v, and F = (cos x - x_0) / sin.
    """
    cos, sin = expand(jnp.cos(t), x), expand(jnp.sin(t), x)
    rf = jnp.sin(t) / (jnp.cos(t) + jnp.sin(t))
    scaled = x / (cos + sin)
    clean = scaled - expand(rf, x) * velocity(scaled, rf)
    return clean, (cos * x - clean) / sin


def guided(unconditional: jax.Array, conditional: jax.Array, scale: float) -> jax.Array:
    """Return the teacher's guided prediction (`guide`). Guidance applies only at a scale above one."""
    return conditional if scale <= 1.0 else guide(conditional, unconditional, scale)


def rows(value: jax.Array) -> jax.Array:
    """The sum over every axis but the batch."""
    return jnp.sum(value, axis=tuple(range(1, value.ndim)))


def consistency_loss(
    student: Callable[[jax.Array, jax.Array], jax.Array],
    x,
    t,
    teacher_F,
    warmup: float | jax.Array,
    scale: float,
    trained: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
) -> jax.Array:
    """Return sCM's per-row loss times `scale` (rCM's `_student_scm_step`).

    One JVP gives the student's F-derivative along the teacher's ODE, with
    tangents (cos t sin t F_teacher, cos t sin t). At warmup ratio r the
    tangent is

        g = -cos t sqrt(1 - r^2 sin^2 t) (F_sg - F_teacher) - (r cos t sin t x + dF/dt)

    normalized by its norm plus 0.1, and the loss is ||F - F_sg - g||^2.
    `student(x, t)` returns the student's F; `trained`, where given, is the student whose F the loss
    trains, the JVP's apart (one that records what its call sows). The noised sample and its time, built
    from float32 draws,
    are widened to the teacher's dtype, exactly, so a float64 twin takes its JVP in float64, its
    tangents in the primals' dtypes as `jax.jvp` asks.
    """
    wide = jnp.result_type(x, t, teacher_F)
    x, t = x.astype(wide), t.astype(wide)
    cos, sin = expand(jnp.cos(t), x), expand(jnp.sin(t), x)
    with forward_mode_attention():
        _, derivative = jax.jvp(student, (x, t), (cos * sin * teacher_F, jnp.cos(t) * jnp.sin(t)))
    derivative = jax.lax.stop_gradient(derivative)
    F = (student if trained is None else trained)(x, t)
    held = jax.lax.stop_gradient(F)
    g = (-cos * jnp.sqrt(1 - warmup ** 2 * sin ** 2) * (held - teacher_F)
         - (warmup * cos * sin * x + derivative))
    g = g / expand(jnp.sqrt(rows(jnp.square(g))) + 0.1, g)
    return scale * rows(jnp.square(F - held - g))


def discrete_consistency_loss(student: Callable[[jax.Array, jax.Array], jax.Array],
                              teacher: Callable[[jax.Array, jax.Array], jax.Array], x0, noise, u,
                              steps: int, skip: int, shift: float, scale: float) -> jax.Array:
    """Return rCM's discrete consistency (dCM) per-row loss (rCM's `_student_dcm_step`).

    On a grid of `steps` points in shifted rf time, the loss compares the
    student's x_0 at a point u with its own stopped x_0 after `skip` teacher
    Euler steps of F. `student(x, t)` returns the student's x_0 and
    `teacher(x, t)` the guided teacher's F, both at TrigFlow time.
    """
    def trig(k):
        s = 1.0 - (u + k / steps)
        rf = static_shift(shift, s)
        rf = jnp.clip(rf, 0.0, 1.0 - jnp.finfo(rf.dtype).eps)
        return jnp.arctan(rf / (1 - rf))
    times = [trig(k) for k in range(skip + 1)]
    x = trigflow_corrupted(x0, noise, times[0])
    predicted = student(x, times[0])
    walked = x
    for current, following in itertools.pairwise(times):
        walked = walked - expand(current - following, walked) * teacher(walked, current)
    target = jax.lax.stop_gradient(student(jax.lax.stop_gradient(walked), times[-1]))
    return scale * rows(jnp.square(predicted - target))


def backward_simulation(student: Callable[[jax.Array, jax.Array], jax.Array], x_T, times, noises,
                        live: jax.Array | None = None,
                        trained: Callable[[jax.Array, jax.Array], jax.Array] | None = None) -> jax.Array:
    """Return the student's few-step sample from `x_T`, starting at t = pi/2 (rCM's `backward_simulation`).

    At each time in `times`, capped per row at the time before it, the clean
    prediction is noised again with the next entry of `noises`. The last
    clean prediction is the sample, and only it keeps its gradient.
    `student(x, t)` returns the student's x_0. `live` marks the steps that
    run; the other steps leave the state and the time unchanged, so a traced
    step count can run over a fixed number of draws. `trained`, given, is the
    student for that last prediction, the one call a gradient flows through.
    No `times` (a one-step sample's) walk nothing: the sample is that prediction from `x_T`.
    """
    times, noises = jnp.asarray(times), jnp.asarray(noises)
    live = jnp.ones((len(times),), bool) if live is None else jnp.asarray(live)

    def walked(carried: tuple[jax.Array, jax.Array], drawn) -> tuple[tuple[jax.Array, jax.Array], None]:
        # A step that runs (`live`) calls the student once; one that does not calls nothing.
        time, noise, runs = drawn

        def ran(carried):
            x, current = carried
            following = jnp.minimum(time, current)
            clean = jax.lax.stop_gradient(student(x, current))
            return trigflow_corrupted(clean, noise, following).astype(x.dtype), following

        return jax.lax.cond(runs, ran, lambda carried: carried, carried), None

    (x, current), _ = jax.lax.scan(walked, (x_T, jnp.full(x_T.shape[:1], math.pi / 2, jnp.float32)),
                                   (times, noises, live))
    return (student if trained is None else trained)(x, current)


def distribution_matching_loss(generated, fake, teacher, scale: float) -> jax.Array:
    """Return DMD2's per-row generator loss (rCM's `_student_dmd_step`).

    The target is the sample moved along fake - teacher, normalized by the
    mean distance to the teacher's prediction (at least 1e-5). The loss
    regresses the sample onto that stopped target.
    """
    weight = jnp.maximum(jnp.mean(jnp.abs(generated - teacher), axis=tuple(range(1, generated.ndim)),
                                  keepdims=True), 1e-5)
    target = jax.lax.stop_gradient(generated - (fake - teacher) / weight)
    return scale * rows(jnp.square(generated - target))


def critic_loss(generated, fake, t) -> jax.Array:
    """Return the fake score's per-row denoising loss on the student's samples
    at TrigFlow `t`, divided by sin^2 t (rCM's `training_step_critic`)."""
    return rows(jnp.square(generated - fake) / expand(jnp.sin(t) ** 2, generated))


class _Draws(NamedTuple):
    """Every random value one rCM step reads. A student step reads the
    consistency draws and, past the warmup, the DMD2 ones; a critic step the
    DMD2 ones. Times are standard normals the log-normal time maps."""

    consistency_time: jax.Array
    """sCM's training time, a normal per row, or dCM's grid point, a uniform."""
    consistency_noise: jax.Array
    start: jax.Array
    """The student's sample's starting noise, x_T."""
    simulation_times: jax.Array
    """`max_simulation_steps - 1` rows of time normals, those past a step's count unread."""
    simulation_noises: jax.Array
    critic_time: jax.Array
    critic_noise: jax.Array


class ConsistencyDistillationObjective(FlowDistillationObjective):
    """Trains rCM: sCM distillation of a flow teacher, regularized by DMD2.

    The teacher (`FlowDistillationObjective`) is the model the fake score
    runs too, and the student and the fake score start from its weights.
    `consistency_weight` is sCM's loss scale (100, as
    in rCM; 0 trains DMD2 alone), `dmd_weight` is DMD2's (1; 0 trains sCM
    alone), and `teacher_guidance` is the teacher's classifier-free guidance
    scale in both losses.

    For the first `tangent_warmup` steps, the tangent's warmup ratio rises
    from 0 to 1 and only the student trains. After that, one step in
    `student_update_freq` trains the student and the others train the fake
    score, the way rCM alternates its two optimizers. Each network gets its
    own copy of the optimizer given to the trainer and steps only on its own
    updates (`optimizer`). The EMA averages only the student's updates, and
    its decay reads the student's own update count (`averages`); with
    `ema_decay=dew.averaging.power_decay(0.1)` it is rCM's power EMA at
    rate 0.1. The student's DMD2 sample takes 1 to `max_simulation_steps`
    steps, cycling with the step count. Training times are rCM's log-normals
    in rf time: `student_times` for sCM, and `critic_times` for DMD2 and the
    critic.

    With `consistency="discrete"`, the objective trains rCM's discrete
    consistency (dCM, the consistency distillation of Song et al. 2023) in
    place of sCM. dCM compares the student's x_0 at a point of a
    `discrete_steps` grid in rf time, shifted by `discrete_shift`, with its
    own stopped x_0 `discrete_skip` teacher Euler steps later.

    The loss is the mean over rows, while rCM's trainer backpropagates their
    sum. Under Adam the two take the same steps when the epsilon is rCM's
    divided by the batch size. The phases alternate from one update to the
    next, each read off the committed updates (`Step.updates`), so every
    microbatch an update accumulates is of its phase. Sampling runs the
    student's multistep consistency solver, `Consistency`.

    sCM's loss differentiates the student with respect to time. The
    recommended training default is `simple_dit(time_scale=0.002)`; other
    continuous Fourier scales remain differentiable.
    """

    network = FAKE_SCORE

    def __init__(self, model: nn.Module, process: Process | Preset, inputs: InputSpec, *,
                 consistency_weight: float = 100.0, dmd_weight: float = 1.0, teacher_guidance: float = 1.0,
                 tangent_warmup: int = 0, student_update_freq: int = 5, max_simulation_steps: int = 4,
                 student_times: tuple[float, float] = (-0.8, 1.6),
                 critic_times: tuple[float, float] = (0.0, 1.6),
                 consistency: Literal["continuous", "discrete"] = "continuous", discrete_steps: int = 48,
                 discrete_skip: int = 1, discrete_shift: float = 5.0, steps: int = 3, **kwargs):
        if consistency_weight <= 0 and dmd_weight <= 0:
            raise ValueError("rCM needs a consistency or a distribution-matching loss")
        if consistency not in ("continuous", "discrete"):
            raise ValueError(f"consistency is continuous (sCM) or discrete (dCM), not {consistency!r}")
        super().__init__(model, process, inputs, steps=steps, **kwargs)
        schedule = self.process.schedule
        if isinstance(schedule, FlowMatchingScheduler) and schedule.shift != 1.0:
            raise ValueError("rCM distills a velocity model on the unshifted linear path; build the "
                             "process with presets.Flow()")
        self.consistency_weight, self.dmd_weight = consistency_weight, dmd_weight
        self.teacher_guidance, self.tangent_warmup = teacher_guidance, tangent_warmup
        self.student_update_freq, self.max_simulation_steps = student_update_freq, max_simulation_steps
        self.student_times, self.critic_times = student_times, critic_times
        self.consistency, self.discrete_steps = consistency, discrete_steps
        self.discrete_skip, self.discrete_shift = discrete_skip, discrete_shift
        self.fake_score = self.teacher
        if self.ema is not None:
            decay = self.ema.decay
            # Its base's average stated where that is, on the counts its own settings step (`_effective`,
            # which the key holds), its fake score left out.
            stated = None if self.ema.stated is None else (self.ema.stated, "effective", "no fake score")
            self.ema = EMASpec(decay=lambda count: decay(self._effective(count)),
                               select=lambda path: path[0] == "params" and path[1:2] != (FAKE_SCORE,),
                               stated=stated)

    def _student(self, iteration) -> jax.Array:
        """Whether update `iteration` trains the student (`is_student_phase`)."""
        return ((self.dmd_weight <= 0) | (iteration < self.tangent_warmup)
                | ((iteration - self.tangent_warmup) % self.student_update_freq == 0))

    def _effective(self, iteration) -> jax.Array:
        """The student updates before update `iteration` (`get_effective_iteration`)."""
        if self.dmd_weight <= 0:
            return jnp.asarray(iteration)
        return jnp.where(iteration < self.tangent_warmup, iteration, self.tangent_warmup
                         + (iteration - self.tangent_warmup) // self.student_update_freq)

    def optimizer(self, tx: optax.GradientTransformation) -> optax.GradientTransformation:
        """Return an optimizer that gives the student and the fake score each their own copy of `tx`.

        Each copy steps only on its own network's updates, as rCM's two
        optimizers do. The two alternate update by update, and every
        microbatch an update accumulates is of its update's phase: the loss
        reads the committed updates (`Step.updates`), the clock these masks
        count, however many microbatches an update takes.
        """

        def network(params):
            return {name: FAKE_SCORE if name == FAKE_SCORE else "student" for name in params}

        def student(step, **_):
            return self._student(step)

        def critic(step, **_):
            return ~self._student(step)

        return phased(optax.multi_transform({"student": optax.conditionally_mask(tx, student),
                                             FAKE_SCORE: optax.conditionally_mask(tx, critic)}, network))

    def averages(self, update: jax.Array) -> jax.Array:
        return self._student(update)

    def program_key(self) -> tuple[ProgramModule, ...]:
        """The student, the frozen teacher, then the fake score, which trains."""
        return (*super().program_key(), ProgramModule(self.fake_score, None, trained=True))

    def substitute(self, modules: Sequence[nn.Module]) -> None:
        *student_and_teacher, self.fake_score = modules
        super().substitute(student_and_teacher)

    def network_variables(self, key: jax.Array, state: Variables) -> Variables:
        """The fake score, started as the teacher too."""
        return {collection: {FAKE_SCORE: jax.tree.map(jnp.copy, held)}
                for collection, held in state[TEACHER].items()}

    def _network(self, model: nn.Module, variables: Variables, conditions,
                 recorded: list[Variables] | None = None) -> Velocity:
        """`model` at `variables` as a velocity of TrigFlow's rf; where `recorded` is given and empty, its
        first call records what the watched modules sow (`INSPECTED`), in the trace that calls it."""
        schedule = self.process.schedule

        def velocity(x, rf):
            arguments = (x, schedule.model_time(rf))
            if recorded is not None and not recorded:
                output, sown = model.apply(variables, *arguments, **conditions, mutable=[INSPECTED])
                recorded.append(dict(sown).get(INSPECTED, {}))
            else:
                output = model.apply(variables, *arguments, **conditions)
            assert isinstance(output, jax.Array)
            return output
        return velocity

    def _teacher(self, params, given, blank, x, t) -> tuple[jax.Array, jax.Array]:
        teacher = jax.lax.stop_gradient(params[TEACHER])
        clean, F = trig_prediction(self._network(self.teacher, teacher, given), x, t)
        if self.teacher_guidance <= 1.0:
            return clean, F
        clean_u, F_u = trig_prediction(self._network(self.teacher, teacher, blank), x, t)
        scale = self.teacher_guidance
        return guided(clean_u, clean, scale), guided(F_u, F, scale)

    @staticmethod
    def _times(normal, moments) -> jax.Array:
        """rCM's log-normal training time in rf time, as TrigFlow time, the arctan of rf / (1 - rf)."""
        mean, std = moments
        rf = jnp.clip(logistic(mean + std * normal), 0.0, 1.0)
        return jnp.arctan(rf / (1 - rf))

    def _draws(self, step: Step, count: int, shape) -> _Draws:
        """Every random value the step at `step` reads, each row's its example's own (`Step.sample`)."""
        simulated = self.max_simulation_steps - 1
        row = shape[1:]

        def normal(name, *dims):
            return step.sample(name, jax.random.normal, dims, dtype=jnp.float32, rows=count)

        return _Draws(
            consistency_time=(step.sample("consistency time", jax.random.uniform, (), dtype=jnp.float32,
                                          rows=count)
                              if self.consistency == "discrete" else normal("consistency time")),
            consistency_noise=normal("consistency noise", *row),
            start=normal("start", *row),
            # Each example's simulation draws, laid out step first as the walk reads them.
            simulation_times=normal("simulation times", simulated).T,
            simulation_noises=jnp.moveaxis(normal("simulation noises", simulated, *row), 0, 1),
            critic_time=normal("critic time"),
            critic_noise=normal("critic noise", *row))

    def _generated(self, student_params, given, draws: _Draws, iteration,
                   recorded: list[Variables] | None = None) -> jax.Array:
        """The student's DMD2 sample: `max_simulation_steps` noisings drawn,
        the first `steps - 1` walked, where steps cycles with `iteration`; its last call, the one it trains,
        records what it sows into `recorded` (`_network`)."""
        steps = iteration % self.max_simulation_steps + 1
        times = self._times(draws.simulation_times, self.critic_times)
        # Steps past the drawn count leave the time where it is: from t = 0
        # nothing is noised again.
        live = jnp.arange(self.max_simulation_steps - 1) < steps - 1
        network = self._network(self.model, student_params, given)
        observed = self._network(self.model, student_params, given, recorded)
        return backward_simulation(lambda x, t: trig_prediction(network, x, t)[0], draws.start, times,
                                   draws.simulation_noises, live,
                                   trained=lambda x, t: trig_prediction(observed, x, t)[0])

    def loss(self, variables, batch, step: Step):
        encode_key, drop_key = jax.random.split(jax.random.fold_in(step.key, 1))
        samples = self.clean_samples(variables, batch, encode_key, step)
        count = samples.shape[0]
        given, blank = self._conditions(variables, batch, drop_key, step)
        draws = self._draws(step, count, samples.shape)
        iteration = step.updates
        warm = iteration < self.tangent_warmup
        student_phase = self._student(iteration)
        effective = self._effective(iteration)

        def student_losses(params):
            student_params = self.model_variables(params)
            total = jnp.zeros((count,), jnp.float32)
            # The student's first trained call records what it sows (`_network`): the consistency loss's,
            # or, for distribution matching alone, its simulation's last, the one it trains.
            recorded: list[Variables] | None = [] if step.watched is not None else None
            scored: list[Variables] | None = [] if step.watched is not None else None
            if self.consistency_weight > 0 and self.consistency == "discrete":
                network = self._network(self.model, student_params, given, recorded)
                u = draws.consistency_time * (1 - self.discrete_skip / self.discrete_steps)
                total = total + discrete_consistency_loss(
                    lambda x, t: trig_prediction(network, x, t)[0],
                    lambda x, t: self._teacher(params, given, blank, x, t)[1],
                    samples, draws.consistency_noise, u, self.discrete_steps,
                    self.discrete_skip, self.discrete_shift, self.consistency_weight)
            elif self.consistency_weight > 0:
                t = self._times(draws.consistency_time, self.student_times)
                noise = draws.consistency_noise
                x = trigflow_corrupted(samples, noise, t)
                _, teacher_F = self._teacher(params, given, blank, x, t)
                warmup = self.tangent_warmup
                ratio = 1.0 if warmup == 0 else jnp.minimum(1.0, iteration / warmup)
                network = self._network(self.model, student_params, given)
                observed = self._network(self.model, student_params, given, recorded)
                total = total + consistency_loss(lambda x, t: trig_prediction(network, x, t)[1], x, t,
                                                 teacher_F, ratio, self.consistency_weight,
                                                 trained=lambda x, t: trig_prediction(observed, x, t)[1])
            if self.dmd_weight > 0:
                total = total + self._matched_after_warmup(warm, params, student_params, given, blank, draws,
                                                           effective, recorded, scored)
            return total, self._phase_sown(recorded, scored)

        def critic_losses(params):
            # The student's simulation in a critic phase, under no gradient, records what its last call sows,
            # as does the fake score's call, which trains.
            recorded: list[Variables] | None = [] if step.watched is not None else None
            scored: list[Variables] | None = [] if step.watched is not None else None
            generated = jax.lax.stop_gradient(self._generated(
                self.model_variables(params), given, draws, iteration - effective - 1, recorded))
            t = self._times(draws.critic_time, self.critic_times)
            noise = draws.critic_noise
            x = trigflow_corrupted(generated, noise, t)
            fake, _ = trig_prediction(self._network(self.fake_score, part(params, FAKE_SCORE), given, scored),
                                      x, t)
            return critic_loss(generated, fake, t), self._phase_sown(recorded, scored)

        # Each phase's summaries are its own first call's, returned through the branch that runs it.
        losses, inspected = jax.lax.cond(student_phase, student_losses, critic_losses, variables)
        return self.row_mean(losses, batch), Aux(metrics={}, inspected=inspected)

    def _phase_sown(self, recorded: list[Variables] | None,
                    scored: list[Variables] | None) -> Variables | None:
        """What a phase's watched calls sowed, laid out alike in both phases, which a `lax.cond` between them
        requires: the student's first call's, and with distribution matching, under `FAKE_SCORE`, the fake
        score's first call's, whose cotangent probes its variables' cut takes (`part`). The network a phase
        does not train runs under no gradient, so its cotangent there is zero."""
        if recorded is None or scored is None:
            return None
        fake = {FAKE_SCORE: scored[0]} if self.dmd_weight > 0 and scored else {}
        return {**(recorded[0] if recorded else {}), **fake}

    def _matched_after_warmup(self, warm: jax.Array, params, student_params, given, blank, draws: _Draws,
                              iteration, recorded: list[Variables] | None,
                              scored: list[Variables] | None) -> jax.Array:
        """DMD2's per-row loss (`_distribution_matching`), zero while the consistency loss warms up
        (`tangent_warmup`, `warm`), where its simulation and its critics run not at all: what it sows into
        `recorded` and `scored` where those record a first call is an output of the branch, zeros in the
        warmup, laid out as the branch lays it."""
        records = recorded if recorded is not None and not recorded else None
        scores = scored if scored is not None and not scored else None

        def matched(_):
            held = None if records is None else []
            sown = None if scores is None else []
            loss = self._distribution_matching(params, student_params, given, blank, draws, iteration, held,
                                               sown)
            return loss, held[0] if held else {}, sown[0] if sown else {}

        if not self.tangent_warmup:
            loss, held, sown = matched(None)
        else:
            shapes = jax.eval_shape(matched, None)
            loss, held, sown = jax.lax.cond(
                warm, lambda _: jax.tree.map(lambda shape: jnp.zeros(shape.shape, shape.dtype), shapes),
                matched, None)
        if records is not None:
            records.append(held)
        if scores is not None:
            scores.append(sown)
        return loss

    def _distribution_matching(self, params, student_params, given, blank, draws: _Draws, iteration,
                               recorded: list[Variables] | None = None,
                               scored: list[Variables] | None = None):
        generated = self._generated(student_params, given, draws, iteration, recorded)
        t = self._times(draws.critic_time, self.critic_times)
        noise = draws.critic_noise
        x = trigflow_corrupted(generated, noise, t)
        frozen = jax.lax.stop_gradient(part(params, FAKE_SCORE))
        fake, _ = trig_prediction(self._network(self.fake_score, frozen, given, scored), x, t)
        teacher, _ = self._teacher(params, given, blank, x, t)
        return distribution_matching_loss(generated, jax.lax.stop_gradient(fake), teacher, self.dmd_weight)


__all__ = [
    "FAKE_SCORE",
    "TEACHER",
    "ConsistencyDistillationObjective",
    "backward_simulation",
    "consistency_loss",
    "critic_loss",
    "discrete_consistency_loss",
    "distribution_matching_loss",
    "guided",
    "trig_prediction",
]
