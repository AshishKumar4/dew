"""Environments as pure functions (`dew.rl.env`), their replay (`dew.rl.replay`) and PPO over them
(`dew.objectives.rl.control`): each held to a step-by-step loop, an exact index bookkeeping or a
float64 transcription of the arithmetic, apart from Dew's code."""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from recording import bits

from dew.objectives.rl.control import ActorCritic, ControlPPOObjective, ControlRollout
from dew.rl.env import Batched, TimeLimit, TimeStep
from dew.training import TrainerAdvanced


@struct.dataclass
class Walk:
    """A point on a line pushed by its action toward the origin, paid minus its distance squared, its
    episode terminated where it leaves [-limit, limit]: integer arithmetic on small values, so any
    order computes it exactly. It starts at an integer drawn from [-2, 2]."""

    limit: float = struct.field(pytree_node=False, default=4.0)
    action_size: int = struct.field(pytree_node=False, default=1)

    def reset(self, key):
        x = jax.random.randint(key, (), -2, 3).astype(jnp.float32)
        return x, TimeStep(x[None], jnp.zeros(()), jnp.zeros((), bool), jnp.zeros((), bool))

    def step(self, x, action):
        x = x + jnp.round(2 * action[0])
        return x, TimeStep(x[None], -jnp.square(x), jnp.abs(x) > self.limit, jnp.zeros((), bool))


@pytest.mark.parametrize(("where", "accumulation"), [("persistent", 1), ("local", 1), ("persistent", 2)])
def test_a_control_run_resumed_from_its_checkpoint_ends_as_the_run_that_never_stopped(tmp_path, where,
                                                                                      accumulation):
    """A PPO run on walks, checkpointed every update to its run's directory or to its local one, stopped at
    its third step and resumed from that checkpoint by a fresh rollout over fresh environments: the
    checkpoint holds the rollout's walks mid episode, the collection it serves and its minibatches' order
    (`ControlRollout.saved`), so the resumed run's last state is the uninterrupted run's, every leaf bit
    for bit, the key's as its raw bits. Two steps to an update, saved only where it ends, the third step
    stands inside one: the run ends and saves at the second, its rollout as it stood there
    (`dew.training.rollout.Rewinding`), and serves the third step's minibatch again. A run whose checkpoints
    were written without the rollout's state resumes to another state, its walks begun again."""
    from dew.checkpoints import Checkpoints, Keep
    from dew.config.env import idle
    from dew.training import Trainer

    def walks():
        return Batched(TimeLimit(Walk(limit=50.0), episode_length=8), 16)

    objective = ControlPPOObjective(ActorCritic(1, (16, 16), (32, 32)), 1, discount=0.9, entropy_cost=1e-3)
    data = idle()

    def trained(directory, steps, rollout):
        local = {"local_directory": str(directory / "local"), "local_every": 1} if where == "local" else {}
        trainer = Trainer(objective, optax.adam(3e-3), key=jax.random.key(5), accumulation=accumulation,
                          advanced=TrainerAdvanced(rollout=rollout),
                          checkpoints=Checkpoints(str(directory / "run"), keep=Keep(latest=8), **local))
        # A local run keeps its local checkpoint alone, so the resume reads it; a run of two steps to an
        # update saves where it ends alone, at the update before the step it stops inside.
        every = ({"checkpoint_every": 1} if accumulation == 1 else {}) if where == "persistent" else {
            "checkpoint_final": False}
        return trainer.fit(data, steps=steps, log_every=1, **every)

    def resumed(directory, made):
        trained(directory, 3, made())
        return trained(directory, 6, made())

    def made():
        return ControlRollout(objective, walks(), unroll_length=8, epochs=2, minibatches=2)

    whole = trained(tmp_path / "whole", 6, made())
    again = resumed(tmp_path / "stopped", made)
    for one, other in zip(bits(whole), bits(again), strict=True):
        np.testing.assert_array_equal(one, other)

    class Forgetting(ControlRollout):
        """The rollout saving nothing of what it carries, as one did before checkpoints held it."""

        def saved(self):
            return None

    def forgetting():
        return Forgetting(objective, walks(), unroll_length=8, epochs=2, minibatches=2)

    afresh = resumed(tmp_path / "forgot", forgetting)
    assert not all(np.array_equal(one, other)
                   for one, other in zip(bits(whole), bits(afresh), strict=True))


def test_a_pool_is_refused_a_rollout_that_checkpoints_its_state_as_its_run_starts(tmp_path):
    """A trainer over a rollout that checkpoints the state it carries, made from an integer seed before
    its process joins a pool (made without opening JAX's backend, which a pool forms only before), is
    refused as its fit starts, before it restores or steps, on every process of a pool of two, and
    trains on a pool of one; a pool of two placing the one's checkpointed run is refused it too, before
    its rollout restores: each process holds its own environments, a checkpoint the pool's tree."""
    from pathlib import Path

    from process_support import run_pool

    script = Path(__file__).with_name("rollout_state_worker.py")
    pooled = run_pool("fitted", tmp_path / "two", 2, script=script, devices=1, timeout=300)
    alone = run_pool("fitted", tmp_path / "one", 1, script=script, devices=1, timeout=300)
    assert pooled == [{"processes": 2, "refused": "ValueError"}] * 2
    assert alone == [{"processes": 1, "refused": None}]
    # The one process's run, its rollout's state checkpointed, placed by a pool of two: refused the
    # rollout that would restore that state, where a trainer whose rollout keeps none places it.
    placed = run_pool("placed", tmp_path / "one", 2, script=script, devices=1, timeout=300)
    assert placed == [{"processes": 2, "refused": {"stateful": "ValueError", "stateless": None}}] * 2


def test_a_pools_split_scored_by_its_episodes_agrees_and_fails_together(tmp_path):
    """A pool of two evaluates a split scored by its episodes as one: every process reports process 0's
    scores and one event key; a scorer that fails on one process alone, or reports there fewer scores than
    its split declares, fails the evaluation on both, that process raising its own error and its peer a
    `PeerFailure`, rather than leaving the peer waiting."""
    from pathlib import Path

    from process_support import run_pool

    reports = run_pool("flown", tmp_path, 2, script=Path(__file__).with_name("rollout_state_worker.py"),
                       devices=1, timeout=300)
    assert reports[0]["scores"] == reports[1]["scores"] and set(reports[0]["scores"]) == {"flight/return",
                                                                                          "flight/steps"}
    assert reports[0]["event"] == reports[1]["event"]
    peer, failing = (report["failed"] for report in reports)
    assert peer == {"raising": "PeerFailure", "incomplete": "PeerFailure"}
    assert failing == {"raising": "RuntimeError", "incomplete": "ValueError"}
