"""Real sampled tool actions, verifier rewards and action-only GRPO updates."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from episode_support import Harness, build, episode_scheduler
from tool_policy import ANSWER_NINE, ANSWER_SIXTEEN, GROUPS, NINE, SIXTEEN, ToolPolicy, transition_logits

from dew.data.dataset import Loader
from dew.objectives.rl.episodes import EpisodeCancelled, EpisodeFailure
from dew.training import Checkpoints


class Tasks:
    def __init__(self):
        self.index = 0

    def __iter__(self):
        return self

    def __next__(self):
        ids = np.arange(jax.device_count(), dtype=np.int32) + self.index * 100
        self.index += 1
        return {"task_id": ids}

    def get_state(self):
        return json.dumps(self.index).encode()

    def set_state(self, state):
        self.index = json.loads(state)


def run(directory, steps, records, accumulation=1):
    trainer, collector = build(record=records.append, accumulation=accumulation)
    trainer.rollout = episode_scheduler(collector, trainer.objective)
    trainer.checkpoints = Checkpoints(str(directory))
    data = Loader(train=lambda partition: Tasks(), val=None, records=None, batch=jax.device_count())
    return trainer.fit(data, steps=steps, log_every=1)


@pytest.mark.parametrize("accumulation", [1, 2])
def test_trainer_update_and_checkpoint_continue_without_replaying_committed_episodes(tmp_path, accumulation):
    """Two updates of sampled episodes, stopped after the first (a step into the second, where an update takes
    two) and resumed: the run lands where one never stopped does, its first update's episodes drawn once and
    the step its stop dropped drawn again alike."""
    complete, resumed = [], []
    continuous = run(tmp_path / "continuous", 2 * accumulation, complete, accumulation)
    first = run(tmp_path / "interrupted", 2 * accumulation - 1, resumed, accumulation)
    assert int(first.step) == accumulation and int(first.updates) == 1
    second = run(tmp_path / "interrupted", 2 * accumulation, resumed, accumulation)
    assert int(second.step) == 2 * accumulation and int(second.updates) == 2
    # The policy's mass on the right answers, trained and as it started, read by one program: an update
    # that moved nothing reads the same bits.
    def answered(variables):
        probabilities = jax.nn.softmax(ToolPolicy().apply(variables, jnp.array([[NINE], [SIXTEEN]]))[:, 0])
        return float(probabilities[0, ANSWER_NINE] + probabilities[1, ANSWER_SIXTEEN])

    assert answered(second.variables) > answered({"params": {"table": jnp.asarray(transition_logits())}})
    for expected, actual in zip(jax.tree.leaves(continuous), jax.tree.leaves(second), strict=True):
        if jnp.issubdtype(expected.dtype, jax.dtypes.prng_key):
            expected, actual = jax.random.key_data(expected), jax.random.key_data(actual)
        np.testing.assert_array_equal(np.asarray(expected), np.asarray(actual))
    kept = {}
    for episode in resumed:
        assert kept.setdefault(episode.identity, episode) == episode
    assert list(kept.values()) == complete and len(kept) == len(complete)
    assert len(resumed) - len(complete) == (accumulation - 1) * len(complete) // (2 * accumulation)
    assert {episode.policy_step for episode in resumed} == {0, 1}


@pytest.mark.parametrize("failure", ["tool", "cancel"])
def test_aborted_episode_leaves_the_previous_trainer_checkpoint_intact(tmp_path, failure):
    directory = tmp_path / "run"
    first = run(directory, 1, [])
    expected = np.asarray(first.variables["params"]["table"]).copy()
    records = []
    trainer, collector = build(Harness(failure), record=records.append)
    trainer.rollout = episode_scheduler(collector, trainer.objective)
    trainer.checkpoints = Checkpoints(str(directory))
    data = Loader(train=lambda partition: Tasks(), val=None, records=None, batch=jax.device_count())
    exception = EpisodeFailure if failure == "tool" else EpisodeCancelled

    with pytest.raises(exception):
        trainer.fit(data, steps=2)

    restored, _, _ = trainer.place()
    assert int(restored.step) == int(restored.updates) == 1
    np.testing.assert_array_equal(restored.variables["params"]["table"], expected)
    assert len(records) == jax.device_count() * GROUPS
    assert all(episode.identity.attempt == 1 and episode.reward is None for episode in records)
