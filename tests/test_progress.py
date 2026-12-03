"""The training step's position, a declared input a module whose computation changes over a run reads
(`dew.nn.progress`, ledgers 2455, 2479 and 2537): a run's training loss passes it to a model that reads
it; a call that passes none, a validation's among them, reads the run's end; a compiled forward keys on
it as on any argument; an objective that passes none refuses a model that reads it."""

import flax.linen as nn
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Replaying

from dew.data.dataset import Loader
from dew.inputs import Field, InputSpec
from dew.nn.progress import END, Progress
from dew.objectives.base import Aux
from dew.objectives.supervised import Supervised
from dew.training import Trainer, TrainerAdvanced


class Annealed(nn.Module):
    """A map whose output is offset by the updates its run committed before the step, or by -1 past
    the run's training: an anneal's schedule, as a module reads it from its call's `progress`."""

    @nn.nowrap
    def reads_progress(self) -> bool:
        return True

    @nn.compact
    def __call__(self, x, progress: Progress = END):
        weight = self.param("weight", nn.initializers.zeros, (x.shape[-1], 1))
        offset = -1.0 if progress.updates is None else progress.updates.astype(jnp.float32)
        return x @ weight + offset


def objective() -> Supervised:
    return Supervised(Annealed(), lambda outputs, batch: jnp.mean(outputs, axis=-1),
                      inputs=InputSpec(Field("x", (2,))))


def data(val: bool = False) -> Loader:
    zeros = {"x": np.zeros((8, 2), np.float32)}
    return Loader(train=lambda partition: Replaying(lambda step: zeros),
                  val=(lambda partition: iter((zeros,))) if val else None, batch=8, records=None)


def test_a_custom_training_step_refuses_a_module_that_reads_the_progress_it_does_not_supply():
    """A training step the trainer traces that does not run an objective's loss (a custom step) and does
    not say it passes the run's progress (`PassesProgress`) refuses a module that reads it, which it would
    train at the run's end (ledger 2634); the same step over a module that reads none trains."""
    def stepping(model):
        def make_step(objective, optimizer):
            def step(state, batch):
                loss = jnp.mean(model.apply(state.variables, batch["x"]))
                return state.replace(microstep=state.microstep + 1, updates=state.updates + 1), loss, Aux({})
            return step
        return make_step

    with pytest.raises(ValueError):
        Trainer(objective(), optax.sgd(0.0), key=0,
                advanced=TrainerAdvanced(step=stepping(Annealed()))).fit(data(), steps=1)
    plain = Supervised(nn.Dense(1), lambda outputs, batch: jnp.mean(outputs, axis=-1),
                       inputs=InputSpec(Field("x", (2,))))
    trained = Trainer(plain, optax.sgd(0.0), key=0,
                      advanced=TrainerAdvanced(step=stepping(nn.Dense(1)))).fit(data(), steps=1)
    assert int(trained.step) == 1


