"""Evaluation ranks precisely the weights saved, with independent best trackers.

Restoring the ranked training state is Dew's lifecycle; Orbax oracles storage and selection.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, dataset, val_batches
from recording import RecordingTracker

from dew.artifacts import TokenScores
from dew.checkpoints import Checkpoints
from dew.objectives.base import Aux, Objective
from dew.training import Best, Trainer


class Overfit(Objective):
    def fresh_variables(self, key, held):
        return {'params': {'w': jnp.zeros(())}}

    def loss(self, variables, batch, step):
        weight = variables['params']['w']
        # Train to 1; validation prefers the halfway weights.
        target = jnp.where(batch['validation'][0], 0.5, 1.0)
        return (weight - target) ** 2, Aux({})

    def evaluate(self, params, batch, step):
        weight = params['params']['w']
        return TokenScores(jnp.broadcast_to(weight, (4, 1)), jnp.ones((4, 1)),
                           correct=jnp.zeros((4, 1), dtype=bool))


def data():
    class Train(Counting):
        def __next__(self):
            batch = super().__next__()
            return {**batch, 'validation': np.zeros(len(batch['x']), bool)}
    def train():
        return Train()
    def validation():
        for batch in val_batches(1)():
            yield {**batch, 'validation': np.ones(len(batch['x']), bool)}
    return dataset(train=train, val=validation)


def trainer(path, keep=1):
    return Trainer(
        Overfit(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=Checkpoints(str(path), keep=keep)
    )


def test_named_config_selector_roundtrips_and_refuses_callable():
    from dew.config import RunConfig, TrainerConfig
    config = RunConfig(trainer=TrainerConfig(best=Best('accuracy', top=2), checkpoint_every='15m'))
    assert RunConfig.from_dict(config.to_dict()) == config
    best = config.trainer.best_policies()[0]
    assert best.metric == 'accuracy' and best.top == 2
    with pytest.raises(TypeError):
        TrainerConfig(best=lambda m: 1.)


def logged(tracker: RecordingTracker, name: str) -> dict[int, float]:
    """Each step's logged value of `name`."""
    return {step: row[name] for step, row in tracker.scalars if name in row}


