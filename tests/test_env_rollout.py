"""Environments as pure functions (`dew.rl.env`), their replay (`dew.rl.replay`) and PPO over them
(`dew.objectives.rl.control`): each held to a step-by-step loop, an exact index bookkeeping or a
float64 transcription of the arithmetic, apart from Dew's code."""

import contextlib
import copy

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import struct
from recording import bits

from dew.objectives.base import Shown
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


@struct.dataclass
class Counter:
    """A count raised by one each step and paid as its value, its episode ended by the environment
    itself: terminated at `stop`, truncated at `cut`."""

    stop: int = struct.field(pytree_node=False)
    cut: int = struct.field(pytree_node=False)
    action_size: int = struct.field(pytree_node=False, default=1)

    def reset(self, key):
        return jnp.zeros(()), TimeStep(jnp.zeros(1), jnp.zeros(()), jnp.zeros((), bool), jnp.zeros((), bool))

    def step(self, x, action):
        x = x + 1
        return x, TimeStep(x[None], x, x == self.stop, x == self.cut)


def pushes(params, observation, key, memory):
    """A policy pushing each point by the sign of a drawn number, half a step a time."""
    return 0.5 * jnp.sign(jax.random.normal(key, (observation.shape[0], 1))), {}, None


@struct.dataclass
class Settled(Walk):
    """`Walk` restarting at 1 every time, so a reset draws nothing."""

    def reset(self, key):
        x = jnp.ones((), jnp.float32)
        return x, TimeStep(x[None], jnp.zeros(()), jnp.zeros((), bool), jnp.zeros((), bool))


class Lent:
    """A buffer a simulator lends through DLPack, another framework's array as it hands it over."""

    def __init__(self, held: np.ndarray):
        self.held = held

    def __dlpack__(self, **options):
        return self.held.__dlpack__(**options)

    def __dlpack_device__(self):
        return self.held.__dlpack_device__()


def aligned(shape: tuple[int, ...]) -> np.ndarray:
    """A float32 buffer of `shape` on a 64-byte boundary, which XLA:CPU reads in place through DLPack
    (an unaligned one it copies)."""
    size = int(np.prod(shape))
    held = np.zeros(size + 16, np.float32)
    start = (-held.ctypes.data % 64) // held.itemsize
    return held[start:start + size].reshape(shape)


@contextlib.contextmanager
def kept_as_left(walks):
    """A host simulator's walks stepped in a cooldown branch, then put back as the run left them: their
    positions, steps and draws (a simulator's `branch`, `dew.rl.simulator.Branching`)."""
    kept = walks.x.copy(), walks.steps.copy(), copy.deepcopy(walks.rng)
    try:
        yield
    finally:
        walks.x, walks.steps, walks.rng = kept


@pytest.mark.parametrize("where", ["persistent", "local"])
def test_a_control_run_resumed_from_its_checkpoint_ends_as_the_run_that_never_stopped(tmp_path, where):
    """A PPO run on walks, checkpointed every update to its run's directory or to its local one, stopped at
    its third update and resumed from that checkpoint by a fresh rollout over fresh environments: the
    checkpoint holds the rollout's walks mid episode, the collection it serves and its minibatches' order
    (`ControlRollout.saved`), so the resumed run's last state is the uninterrupted run's, every leaf bit
    for bit, the key's as its raw bits; a run whose checkpoints were written without the rollout's state
    resumes to another state, its walks begun again."""
    from dew.checkpoints import Checkpoints, Keep
    from dew.config.env import idle
    from dew.training import Trainer

    def walks():
        return Batched(TimeLimit(Walk(limit=50.0), episode_length=8), 16)

    objective = ControlPPOObjective(ActorCritic(1, (16, 16), (32, 32)), 1, discount=0.9, entropy_cost=1e-3)
    data = idle()

    def trained(directory, steps, rollout):
        local = {"local_directory": str(directory / "local"), "local_every": 1} if where == "local" else {}
        trainer = Trainer(objective, optax.adam(3e-3), key=jax.random.key(5),
                          advanced=TrainerAdvanced(rollout=rollout),
                          checkpoints=Checkpoints(str(directory / "run"), keep=Keep(latest=8), **local))
        # A local run keeps its local checkpoint alone, so the resume reads it.
        every = {"checkpoint_every": 1} if where == "persistent" else {"checkpoint_final": False}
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


class Counted(ControlRollout):
    """`ControlRollout`, keeping each collection it makes and each batch it serves."""

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "made", [])
        object.__setattr__(self, "served", [])

    def __call__(self, state, batch, key, *, objective):
        before = self._collected
        out = super().__call__(state, batch, key, objective=objective)
        if self._collected is not before:
            self.made.append(self._collected)
        self.served.append(out)
        return out


@struct.dataclass
class Seen(Walk):
    """`Walk` observed through named views: its `position`, its `distance` from the origin, and the `push`
    it was last given (none at its start), which a policy's weights move continuously."""

    def reset(self, key):
        x, _ = super().reset(key)
        unended = jnp.zeros((), bool)
        return x, TimeStep(self.seen(x, jnp.zeros(1)), jnp.zeros(()), unended, unended)

    def step(self, x, action):
        x, stepped = super().step(x, action)
        return x, TimeStep(self.seen(x, action), stepped.reward, stepped.terminated, stepped.truncated)

    @staticmethod
    def seen(x, push):
        return {"position": x[None], "distance": jnp.abs(x)[None], "push": push}


SHOWN = {"return": Shown(better="higher"), "steps": Shown(better="higher"),
         "distance": Shown(better="lower"), "push": Shown()}
"""How a walk's episode scores show: a longer and better-paid episode, nearer the origin, is better."""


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
