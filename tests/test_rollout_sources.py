"""Session sources over a rollout server: in-process environments and single-turn prompts.

The server is scripted: each draw is fixed ids at the version it was
submitted under, and a held draw waits for the test. The checks: a
multi-turn session records one call per turn with each call's own version,
and its calls merge into one packed chain; the failure policy separates
infrastructure failures (an environment's ERROR or OS error, Dew's own
sandbox past its wall clock or dead, a verifier's or reward's OS error, a
container runtime that starts no container, a draw from an unreachable
engine, a verifier's HTTP transport error reported as an
InfrastructureError) from truncations, which are still scored, and from
contract errors (a non-finite reward, an environment or sandbox worker that
breaks its protocol, a failing decode), which fail the rollout's future; a
cancelled session stops mid-draw and releases its environment; a server
that reports no raw likelihood records none, and its sessions still train;
and the prompt source scores decoded text and components per draw.
"""

import socket
from concurrent.futures import Future
from contextlib import contextmanager

import jax
import numpy as np
import pytest

from dew.inference import Draw
from dew.objectives.rl.episodes import EpisodeStatus, Observation
from dew.objectives.rl.sessions import Status, Task, pack
from dew.objectives.rl.sources import EnvironmentSource
from dew.sampling import Sampling

EOS = 9
SAMPLING = Sampling(temperature=1.0, eos_token_ids=EOS)
KEY = jax.random.key(7)


def words(key):
    return tuple(int(word) for word in jax.random.key_data(key))


class Server:
    """Draws `(5, EOS)`, or `tokens`, at the version served on submission; `hold` keeps draws pending."""

    def __init__(self, tokens=(5, EOS), raw=True, sampling=SAMPLING, hold=False, ending=None):
        self.version, self.tokens, self.raw, self._sampling, self.hold = 0, tokens, raw, sampling, hold
        self.ending = ending
        self.held, self.prompts, self.keys = [], [], []

    @property
    def sampling(self):
        return self._sampling

    def submit(self, prompt, max_new_tokens, *, key):
        self.prompts.append(tuple(prompt))
        self.keys.append(words(key))
        future = Future()
        ending = self.ending
        if ending is None:
            ending = "stop" if self.tokens and self.tokens[-1] == EOS else "length"
        draw = Draw(tuple(prompt), self.tokens, (-.5,) * len(self.tokens),
                    ending, self.version,
                    (-.4,) * len(self.tokens) if self.raw else None)
        if self.hold:
            self.held.append((future, draw))
        else:
            future.set_result(draw)
        return future


class Counter:
    """Appends each action and one tool id to the context; completes after `turns` steps, paying
    `paid[step]` for each step where given."""

    def __init__(self, turns=3, fail=None, on_step=None, paid=None):
        self.turns, self.fail, self.on_step, self.paid = turns, fail, on_step, paid
        self.context, self.steps = (1, 2), 0

    def reset(self):
        return Observation(self.context)

    def step(self, action):
        self.steps += 1
        if self.on_step is not None:
            self.on_step(self.steps)
        if self.fail == "raise":
            raise ConnectionError("sandbox went away")
        if self.fail == "report":
            return Observation((), EpisodeStatus.ERROR, "container exited")
        if self.fail == "malformed":
            return {"context": [1, 2]}
        self.context = action.prompt + action.tokens + (4,)
        reward = None if self.paid is None else self.paid[self.steps - 1]
        if self.steps == self.turns:
            return Observation((), EpisodeStatus.COMPLETED, "tests passed", reward)
        return Observation(self.context, reward=reward)


def factory(entered, exited, **options):
    @contextmanager
    def environment(task, identity):
        entered.append((task.id, identity))
        try:
            yield Counter(**options)
        finally:
            exited.append((task.id, identity))
    return environment


def verifier(task, episode):
    return float(len(episode.transitions))


def source(server, environment, **options):
    options = {"max_prompt_tokens": 64, "max_new_tokens": 4, "max_turns": 5, "workers": 4, **options}
    return EnvironmentSource(server, environment, options.pop("verifier", verifier), **options)


@pytest.mark.parametrize("credit", ["session", "turn"])
def test_step_rewards_credit_each_call_with_the_return_ahead_of_it(credit):
    """An environment that pays each sample its own reward at each of three steps: every call
    records the reward its step paid, and a session's return is the verifier's reward plus every
    step's. With `credit="turn"` each call's advantage is the session's return from that call on,
    centred on the group's members' at the same turn (`estimator="mean"`); with
    `credit="session"` every call takes its session's, the whole return centred."""
    paid = {0: (0.5, 0.0, 0.25), 1: (0.0, 0.25, 0.25), 2: (1.0, 0.0, 0.0), 3: (0.25, 0.25, 0.5)}

    @contextmanager
    def environment(task, identity):
        yield Counter(paid=paid[identity.sample])

    episodes = source(Server(), environment)
    rollouts = [future.result() for future in episodes.submit(Task("3"), 4, version=0, key=KEY)]
    episodes.close()
    assert [[call.reward for call in rollout.calls] for rollout in rollouts] == [
        list(paid[rollout.sample]) for rollout in rollouts]
    batch = pack(rollouts, 16, rows=4, estimator="mean", credit=credit)
    ahead = [[rollout.reward + sum(paid[rollout.sample][turn:]) for turn in range(3)] for rollout in rollouts]
    for index in range(len(rollouts)):
        for turn in range(3):
            at = turn if credit == "turn" else 0
            expected = ahead[index][at] - np.mean([returns[at] for returns in ahead])
            mine = (batch["session_index"] == index) & (batch["call_index"] == turn)
            assert mine.any() and (batch["advantages"][mine] == np.float32(expected)).all()


@pytest.mark.parametrize("fail", ["raise", "report"])
def test_an_environment_failure_is_an_unscored_infra_error(fail):
    entered, exited = [], []
    episodes = source(Server(), factory(entered, exited, fail=fail))
    rollout = episodes.submit(Task("1"), 1, version=0, key=KEY)[0].result(timeout=10)
    episodes.close()
    assert rollout.status == Status.INFRA_ERROR and rollout.reward is None
    assert len(rollout.calls) == 1 and exited == entered


def unreachable():
    """The URL of a local port nothing listens on."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


def text(value):
    """One prompt row's UTF-8 field, as a prompt batch stores it."""
    row = np.zeros((1, 8), np.int32)
    row[0, :len(value)] = list(value.encode())
    return row
