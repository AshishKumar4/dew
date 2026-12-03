"""Token behavior-importance correction against pinned verl and real rollouts."""


import jax
import numpy as np
from episode_support import build, trained_batch
from tool_policy import PROMPT, RESPONSE

from dew.objectives.rl import GRPOObjective


def test_corrected_objective_changes_a_real_trainer_update():
    import itertools

    import optax

    from dew.data.dataset import Loader
    from dew.training import Trainer

    original, collector = build()
    assert isinstance(original.objective, GRPOObjective)
    state = original.initial_state()
    batch = trained_batch(collector, state, original.objective)
    batch = {name: np.repeat(value, 2, axis=0) for name, value in batch.items()}
    copies = []
    for cap in (None, 2.):
        objective = GRPOObjective(original.objective.model, PROMPT + RESPONSE - 1,
                                  behavior_importance=cap)
        trainer = Trainer(objective, optax.sgd(.05), key=jax.random.key(19))
        data = Loader(train=lambda partition: itertools.repeat(batch), val=None, records=None,
                       batch=batch["input_ids"].shape[0])
        final = trainer.fit(data, steps=1, log_every=1)
        assert int(final.updates) == 1
        copies.append(np.asarray(final.variables["params"]["table"]).copy())
    assert np.max(np.abs(copies[0] - copies[1])) > 1e-5
