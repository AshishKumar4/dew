"""Exact DiLoCo updates with one replica and per-example statistics across two groups."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, FEATURES, dataset
from flax import linen as nn

from dew.objectives.base import Aux, Objective
from dew.training import DiLoCo, Layout, MeshSpec, Trainer, TrainerAdvanced

RATE = 0.05


class Affine64(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Dense(2, dtype=jnp.float64, param_dtype=jnp.float64)(x.astype(jnp.float64))


class Regression64(Objective):
    """Noisy inputs make a change to the replicated random stream visible in the update."""

    def __init__(self):
        self.model = Affine64()

    def fresh_variables(self, key, held):
        return self.model.init(key, jnp.zeros((1, FEATURES)))

    def loss(self, variables, batch, step):
        x = batch["x"]
        x = x + 0.1 * jax.random.normal(step.key, x.shape, x.dtype)
        return jnp.mean((self.model.apply(variables, x) - batch["y"]) ** 2), Aux({})


def trainer(replicas, *, optimizer, objective, diloco=None, split="auto"):
    advanced = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), diloco=diloco)
    return Trainer(objective, optimizer, key=0, advanced=advanced, split=split,
                   mesh=MeshSpec(diloco=replicas).build(jax.devices()[:replicas]))


class ExampleWeights(Objective):
    """Weight each row by its one-based position within the entire update."""

    def fresh_variables(self, key, held):
        return {"params": {"p": jnp.zeros(())}}

    def batch_statistics(self, variables, part_at, split):
        rows, step = part_at(jnp.int32(0))
        _, count = step.places(rows["x"].shape[0])
        return (jnp.arange(1, count + 1, dtype=jnp.float32),)

    def loss(self, variables, batch, step):
        (weights,) = step.batch_statistics
        rows = step.examples(batch["x"].shape[0])
        return variables["params"]["p"] * jnp.mean(weights[rows]), Aux({})


@pytest.mark.mesh(devices=2)
def test_a_single_replica_diloco_run_between_syncs_trains_as_a_plain_run():
    """One replica between syncs takes the plain run's steps, its draws among them: its inner parameters
    and optimizer state after three steps of a loss its key perturbs, no sync among them, are the plain
    run's to the bit."""
    with jax.enable_x64(new_val=True):
        noisy = Regression64()
        diloco = trainer(1, diloco=DiLoCo(every=8), optimizer=optax.adam(RATE), objective=noisy).fit(
            dataset(), steps=3)
        plain = trainer(1, optimizer=optax.adam(RATE), objective=Regression64()).fit(dataset(), steps=3)
    for field in ("variables", "opt_state"):
        for mine, theirs in zip(jax.tree.leaves(getattr(diloco.inner, field)),
                                jax.tree.leaves(getattr(plain, field)), strict=True):
            np.testing.assert_array_equal(np.asarray(mine)[0], np.asarray(theirs), err_msg=field)
    # Both halves of a group's contiguous share contribute to its update.
    grouped = trainer(2, diloco=DiLoCo(every=2), optimizer=optax.sgd(1.), objective=ExampleWeights(),
                      split=2).fit(dataset(), steps=1)
    expected = -np.arange(1, BATCH + 1).reshape(2, -1).mean(axis=1)
    np.testing.assert_array_equal(grouped.inner.variables["params"]["p"], expected)
    # No save inside a group's update writes its start, which no resume replays (`replays_window`): the
    # groups' windows hold none.
    assert grouped.window is not None and grouped.window.started is None, grouped.window
