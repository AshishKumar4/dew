"""A student's own steps labelled by a privileged teacher (`dew.rl.aggregation`), written by a Dreamer
rollout beside the actions it took (`DreamerRollout(teacher=)`), imitated in their place
(`DreamerV3Objective(imitates=)`), and a Dreamer agent scored greedy (`DreamerV3Objective.greedy`)."""

import jax
import jax.numpy as jnp
from test_dreamer import Target, pretrained_on, tiny

from dew.objectives.base import Step
from dew.objectives.rl.dreamer import DreamerV3Objective
from dew.rl.aggregation import LABEL, labelled, paired
from dew.rl.env import Batched, Driven, TimeLimit, env_rollout, start
from dew.rl.replay import ReplayBuffer


def pilot(params, observation, key, memory):
    """A privileged pilot steering a target toward 1: twice its distance, scaled by its `gain` and bounded,
    arithmetic every order computes alike."""
    return jnp.clip(params["gain"] * 2 * (1 - observation), -1, 1), {}, None


def prefill(params, observed, key, memory):
    """A Dreamer rollout's prefill policy over a driven step (`DreamerRollout`): each action uniform in
    [-1, 1]."""
    return jax.random.uniform(key, (observed["reward"].shape[0], 1), minval=-1, maxval=1), {}, memory


def driven_pilot(params, observed, key, memory):
    """`pilot` reading the observation a driven step holds, as a rollout's teacher reads it."""
    return pilot(params, observed["observation"], key, memory)


def test_an_agent_trained_to_imitate_labels_learns_the_labels_not_the_actions_taken():
    """An agent pretrained on targets whose steps took uniformly random actions, each labelled with a pilot's,
    imitating the labels gives the pilot's actions more likelihood than it did, and more than it gives the
    actions taken. The replay is a labelled prefill's, 200 steps of 8 walks written as a Dreamer rollout
    writes them (its policy labelled by its teacher, `labelled`, over `Driven` steps), flown as one scan
    rather than through a rollout's first update, which nothing here reads."""
    env = Driven(Batched(TimeLimit(Target(), episode_length=20), 8))
    policy = labelled(prefill, driven_pilot)
    _, flown = jax.jit(lambda params: env_rollout(env, policy, params, start(env, jax.random.key(1)), 200,
                                                  reset=False))(paired({}, {"gain": jnp.asarray(1.0)}))
    steps = {**flown.observation, "action": flown.action, LABEL: flown.extras[LABEL]}
    replay = ReplayBuffer.empty(jax.tree.map(lambda leaf: leaf[0], steps), 400).add(steps)
    objective = DreamerV3Objective(tiny(), scales={"policy": 0.0, "value": 0.0, "replay_value": 0.0},
                                   imitation=1.0, imitates=LABEL)
    initial, final, windows = pretrained_on(objective, replay)

    def imitation(state, field):
        batch = {**windows, LABEL: windows[field]}
        _, aux = objective.loss(state.variables, batch, Step(state.microstep, jax.random.key(9), state.ema))
        return float(aux.metrics["loss_imitation"])

    assert imitation(final, LABEL) < imitation(initial, LABEL)
    assert imitation(final, LABEL) < imitation(final, "action")


