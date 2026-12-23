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


@pytest.mark.mesh(devices=2)
def test_a_group_whose_step_overflows_closes_its_window_on_the_step_the_other_group_closes_its_own():
    """Two groups, two steps to an update, under a dynamic loss scale, the second group's rows of the first
    step overflowing: that group drops what its window held and still closes the window at the second step,
    a shorter update, as the first group closes its own (`Accumulation.spanned`), so the run stands at an
    update's end there; each group's window keeps its own start (`dew.state.last_commit`). A window begun
    again after the rejection would close a step off the other group's, every window after it too."""
    from affine_run import Counting, Regression

    class Overflowing(Counting):
        def __next__(self):
            batch = super().__next__()
            if batch["index"][0]:
                return batch
            x = batch["x"].copy()
            x[len(x) // 2:] *= 1e30
            return {**batch, "x": x}

    advanced = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), diloco=DiLoCo(every=4),
                               dynamic_scale=True)
    state = Trainer(Regression(), optax.sgd(RATE), key=0, accumulation=2, advanced=advanced,
                    mesh=MeshSpec(diloco=2).build(jax.devices()[:2])).fit(dataset(Overflowing), steps=2)
    assert state.window is not None and state.inner is not None
    assert np.asarray(state.window.fill).tolist() == [0, 0]
    assert np.asarray(state.inner.updates).tolist() == [1, 1]
    assert state.window.started is not None


@pytest.mark.mesh(devices=2)
def test_groups_meet_at_the_shortened_commit_that_is_their_everyth_update():
    """Two groups, two steps to an update, meeting every two updates, in a run bounded to three batches'
    examples: its second update is a shortened commit of its third step alone, where the groups meet, each
    starting again from the outer parameters (`DiLoCo.step` counts the run's committed updates). Met by the
    attempts' count, they would meet a step later, inside a longer run's next window."""
    from affine_run import Regression

    from dew.data import Memory
    from dew.data.pipeline import Pipeline

    x = np.random.default_rng(0).normal(size=(3 * BATCH, FEATURES)).astype(np.float32)
    data = Pipeline(Memory({"x": x, "y": 2 * x[:, :2]})).read("streamed").batch(BATCH)
    advanced = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0), diloco=DiLoCo(every=2))
    state = Trainer(Regression(), optax.sgd(RATE), key=0, accumulation=2, advanced=advanced,
                    mesh=MeshSpec(diloco=2).build(jax.devices()[:2])).fit(data, examples=3 * BATCH)
    assert state.inner is not None and int(state.updates) == 2
    for inner, outer in zip(jax.tree.leaves(state.inner.variables["params"]),
                            jax.tree.leaves(state.variables["params"]), strict=True):
        for group in np.asarray(inner):
            np.testing.assert_array_equal(group, np.asarray(outer).astype(group.dtype))
