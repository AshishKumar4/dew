"""Training telemetry describes the admitted optimizer work and its checkout."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact

from dew.config import RunConfig, TrainerConfig
from dew.data.dataset import Loader
from dew.objectives import Aux, Objective
from dew.optim import Cosine, OptimConfig
from dew.training import Trainer, Wandb, WandbTracker


class Squared(Objective):
    """A two-coordinate gradient with unit direction (0.6, 0.8)."""

    def fresh_variables(self, key, held):
        return {'params': {'weight': jnp.zeros(2)}}

    def loss(self, variables, batch, step):
        prediction = jnp.vdot(variables['params']['weight'], jnp.array([.6, .8]))
        return jnp.mean((prediction - batch['target']) ** 2), Aux({'probe': prediction})


class ComplexSquared(Objective):
    """A real loss whose optimizer input has `width` complex coordinates, as an SSM's can."""

    def __init__(self, width=2):
        self.width = width

    def fresh_variables(self, key, held):
        return {'params': {'weight': jnp.zeros(self.width, jnp.complex64)}}

    def loss(self, variables, batch, step):
        error = variables['params']['weight'] - batch['target']
        return jnp.mean(jnp.sum(jnp.abs(error) ** 2, axis=-1)), Aux({})


def targets(values):
    return Loader(lambda partition: iter({'target': np.full(8, value, np.float32)}
                                          for value in values), None, None, 8)


class Repeated:
    """One batch over and over, with its position, which a checkpoint saves."""

    def __init__(self, batch):
        self.batch, self.index = batch, 0

    def __iter__(self):
        return self

    def __next__(self):
        self.index += 1
        return self.batch

    def get_state(self):
        return json.dumps(self.index).encode()

    def set_state(self, state):
        self.index = json.loads(state)


COMPLEX_SEEDS = 8
"""Check 1's declared seeds for the complex descent, sized by `seeds_for` (2026-10-21, on armada)."""


COMPLEX_WIDTH = 64
"""The drawn targets' complex coordinates: enough for a few seeds to resolve the factor."""


def complex_target(seed: int) -> tuple[np.ndarray]:
    """A target of COMPLEX_WIDTH complex coordinates, each part drawn from a unit normal."""
    parts = np.random.default_rng(seed).normal(size=(2, COMPLEX_WIDTH))
    return ((parts[0] + 1j * parts[1]).astype(np.complex64),)


def parts(value):
    """A complex array as its real and imaginary parts, stacked: what check 1 compares."""
    value = np.asarray(value)
    return np.stack([value.real, value.imag])


@pytest.mark.parametrize('accumulation', [1, 2])
def test_complex_weights_descend_and_resume_where_the_whole_run_lands(tmp_path, monkeypatch, accumulation):
    """A real loss of complex weights descends. JAX's gradient of a real function of a complex
    weight is the conjugate of its steepest ascent, so the optimizer takes its conjugate: SGD at
    0.1 on |w - t|^2 moves w by -0.2 (w - t) each update, w_k = t (1 - 0.8^k). The committed norm is
    the gradient's Euclidean norm, 2|t| at w = 0, and a run a scheduler's notice reaches at its first
    step stops where its first update's window closes, and resumed from there lands where the whole run
    does."""
    import signal

    import dew.training.trainer as fitting
    from dew.training import Checkpoints
    from dew.training.runtime import Preempted, PreemptionNotice

    class Noticed(PreemptionNotice):
        def reached(self) -> bool:
            signal.raise_signal(signal.SIGTERM)  # the scheduler's notice, before the run's first check
            return super().reached()

    target = np.array([1 + 2j, 3 + 4j], np.complex64)
    untracked = Trainer(ComplexSquared(COMPLEX_WIDTH), optax.sgd(.1), key=0,
                        accumulation=accumulation)

    def fit(steps, target=target, directory=None, sink=None):
        trainer = untracked if directory is None and sink is None else Trainer(
            ComplexSquared(), optax.sgd(.1), key=0, tracker=sink, accumulation=accumulation,
            checkpoints=None if directory is None else Checkpoints(str(directory)))
        batch = {'target': np.broadcast_to(target, (8, len(target)))}
        data = Loader(lambda partition: Repeated(batch), None, None, 8)
        return trainer.fit(data, steps=steps * accumulation, log_every=accumulation,
                           checkpoint_every=None if directory is None else accumulation)

    sink = RecordingTracker()
    weight = np.asarray(fit(4, sink=sink).variables['params']['weight'])

    # The same four updates in Optax's own loop over the same batch, complex64 as the trainer's, and
    # the closed form in complex128, which both are held to over drawn targets (check 1), real and
    # imaginary parts alike. Optax descends a complex weight along its gradient's conjugate, JAX's
    # gradient of a real loss being the conjugate of its steepest ascent (row 4496: unconjugated, the
    # reference ascended).
    @jax.jit
    def optax_descent(target):
        batch = {'target': jnp.broadcast_to(target, (8, COMPLEX_WIDTH))}

        def update(carry, _):
            weight, state = carry
            loss = ComplexSquared().loss
            grads = jnp.conj(jax.grad(lambda w: loss({'params': {'weight': w}}, batch, None)[0])(weight))
            updates, state = optax.sgd(.1).update(grads, state, weight)
            return (optax.apply_updates(weight, updates), state), None

        start = jnp.zeros(COMPLEX_WIDTH, jnp.complex64)
        (weight, _), _ = jax.lax.scan(update, (start, optax.sgd(.1).init(start)), None, length=4)
        return weight

    assert_as_exact(as_given(lambda target: parts(fit(4, target).variables['params']['weight'])),
                    as_given(lambda target: parts(optax_descent(target))), complex_target, "complex descent",
                    seeds=COMPLEX_SEEDS,
                    truth_fn=as_given(
                        lambda target: parts(np.asarray(target, np.complex128) * (1 - 0.8 ** 4))))
    norms = {step: scalars['train/grad_norm'] for step, scalars in sink.scalars
             if 'train/grad_norm' in scalars}
    assert norms[accumulation] == pytest.approx(np.sqrt(120.))
    with monkeypatch.context() as patched, pytest.raises(Preempted) as stopped:
        patched.setattr(fitting, 'PreemptionNotice', Noticed)
        fit(4, directory=tmp_path)
    assert stopped.value.step == accumulation
    resumed = fit(4, directory=tmp_path).variables['params']['weight']
    np.testing.assert_array_equal(np.asarray(resumed), weight)


@pytest.mark.parametrize("shown", [None, "arm 3, stage 2"])
def test_a_runs_wandb_name_is_its_own_and_its_checkpoints_keep_the_runs(tmp_path, monkeypatch, shown):
    """A W&B run shows the name the tracker is given, and the run's own name where it is given none;
    its checkpoints are kept under the run's name either way."""
    import wandb
    from test_publish import TrackedRun

    opened = {}

    def init(**given):
        opened.update(given)
        return TrackedRun()

    monkeypatch.setattr(wandb, 'init', init)
    config = RunConfig(trainer=TrainerConfig(name='kept', steps=2,
                                             checkpoint_dir=str(tmp_path), log_every=1, eval_every=None,
                                             checkpoint_every=None,
                                             wandb=Wandb('dew', offline=True, name=shown)))
    monkeypatch.chdir(tmp_path)
    config.train(Squared(), targets([1., 3.]), name='kept')
    assert opened['name'] == ('kept' if shown is None else shown)
    assert (tmp_path / 'kept').is_dir()


@pytest.mark.parametrize('every', [1, 2])
def test_configured_cosine_rate_is_the_last_applied_update(every, monkeypatch):
    import wandb
    from test_publish import TrackedRun

    run = TrackedRun()
    monkeypatch.setattr(wandb, 'init', lambda **_: run)
    schedule = Cosine(peak_value=.1, init_value=.01, end_value=.005, warmup_steps=1, every=every)
    with WandbTracker('dew', 'scheduled', offline=True) as sink:
        trainer = Trainer(Squared(), OptimConfig(schedule=schedule), key=0, tracker=sink,
                          accumulation=2)
        trainer.fit(targets([1.] * 16), steps=16, log_every=1)
    oracle = optax.warmup_cosine_decay_schedule(
        init_value=.01, peak_value=.1, warmup_steps=1, decay_steps=8 // every, end_value=.005)
    rows = [row for row in run.history if 'train/loss' in row]
    assert len(rows) == 16
    for row in rows:
        update = max(row['train/step'] // 2 - 1, 0)
        assert row['train/learning_rate'] == pytest.approx(float(oracle(update // every)))
