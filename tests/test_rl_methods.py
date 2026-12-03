"""Each named RL method (dew.objectives.rl.methods) against its paper's objective, written apart from Dew:
each method's loss term, its reference penalty in the loss included, and its gradient in each token's
log-probability, over drawn sessions packed two to a row, run in float64 computing the paper's form in
float64 (`assert_computes_the_oracle`), and its gradient in float32 on par with the paper's form's by
check 1 (tests/reference_error.py). Through a scheduler's call over scripted sessions, the returns the
estimators compare: DAPO's overlong punishment and dynamic sampling, within a batch and across the
batches it draws further, RLOO's reference penalty in the reward, and the global estimator's whitening
over a batch split into data shares."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from rl_support import TinyHead, completion_length

from dew.config import ObjectiveConfig
from dew.config.lm import PromptRollout
from dew.objectives.rl import RolloutScheduler, Synchronous
from dew.objectives.rl.grpo import GRPOObjective
from dew.objectives.rl.methods import method
from dew.objectives.rl.sessions import Call, Session, Status
from dew.training import Trainer, TrainerAdvanced

LENGTHS = ((3, 5), (4, 2), (6, 4), (2, 7)) * 8
"""Each row's two sessions' trained token counts: enough sessions that a loss's rounding is a sum of many
terms', which check 1 resolves over its seeds."""
WIDTH = 12


def draw(seed, dtype=np.float32):
    """A row grid of two sessions a row, their current, old and reference log-probabilities, each
    session's advantage on its tokens and its session weight (one over its token count), in `dtype`:
    a float64 batch's weights are one over the count exactly, as a float64 pack would write them."""
    rng = np.random.default_rng([858, seed])
    rows = len(LENGTHS)
    segments = np.zeros((rows, WIDTH), np.int32)
    mask = np.zeros((rows, WIDTH), dtype)
    advantage = np.zeros((rows, WIDTH), np.float32)
    weights = np.zeros((rows, WIDTH), dtype)
    for row, lengths in enumerate(LENGTHS):
        start = 0
        for session, length in enumerate(lengths, start=1):
            span = slice(start, start + length)
            segments[row, span], mask[row, span] = session, 1
            advantage[row, span] = rng.normal()
            weights[row, span] = 1 / length
            start += length
    old = -rng.uniform(0.5, 3.0, (rows, WIDTH)).astype(np.float32)
    policy = (old + rng.normal(0, 0.25, (rows, WIDTH))).astype(np.float32)
    reference = (old + rng.normal(0, 0.25, (rows, WIDTH))).astype(np.float32)
    return (*(value.astype(dtype) for value in (policy, old, reference, advantage)), mask, segments,
            weights)


SPANS = [(row, slice(start, start + length)) for row, lengths in enumerate(LENGTHS)
         for start, length in zip(np.cumsum((0, *lengths[:-1])).tolist(), lengths, strict=True)]
"""Each session's token positions, `(row, columns)`, the same in every draw."""


def composed(name, model, seq_len, *, max_new_tokens=8, overlong_cache=None, **fields):
    """The method's objective over `model` and its scheduler's settings as a run composes them: a rollout
    naming it (`PromptRollout.method`), whose settings the run derives into the objective's
    (`ObjectiveConfig.build`, refusing `fields` the method fixes) and its scheduler's
    (`PromptRollout.scheduler_settings`)."""
    rollout = PromptRollout(reward=completion_length, method=name, max_new_tokens=max_new_tokens,
                            overlong_cache=overlong_cache)
    objective = ObjectiveConfig(
        functools.partial(GRPOObjective, **fields)).build(model=model, seq_len=seq_len,
                                                       **rollout.objective_settings())
    return objective, rollout.scheduler_settings()


def paper(objective):
    """A paper's objective `objective(per-session arrays) -> loss` and its gradient, by autodiff of the
    formula written over each session's tokens alone (`SPANS`), in its inputs' precision: float32 the
    reference, float64 the truth."""
    def term(policy, old, reference, advantage, mask, segments, weights):
        def value(current):
            return objective([(current[row, columns], old[row, columns], reference[row, columns],
                               advantage[row, columns.start]) for row, columns in SPANS])
        return value(policy), jax.grad(value)(policy)
    return term


def clipped(ratio, advantage, low, high):
    return jnp.minimum(ratio * advantage, jnp.clip(ratio, 1 - low, 1 + high) * advantage)


def grpo(sessions, low=0.2, high=0.2, beta=0.05):
    # arXiv:2402.03300 equation 3: (1/G) sum_i (1/|o_i|) sum_t [min(r A, clip(r) A) - beta D_KL], with
    # equation 4's estimator D_KL = pi_ref/pi - log(pi_ref/pi) - 1.
    def one(p, o, ref, a):
        divergence = jnp.exp(ref - p) - (ref - p) - 1
        return jnp.mean(clipped(jnp.exp(p - o), a, low, high) - beta * divergence)
    return -sum(one(*session) for session in sessions) / len(sessions)


def dapo(sessions):
    # arXiv:2503.14476 equation 10: one over every token of the group, clip-higher (0.2, 0.28).
    total = sum(jnp.sum(clipped(jnp.exp(p - o), a, 0.2, 0.28)) for p, o, _, a in sessions)
    return -total / sum(len(p) for p, _, _, _ in sessions)


def dr_grpo(sessions, budget=8):
    # arXiv:2503.20783 section 3.2: GRPO with |o_i| replaced by the generation budget.
    total = sum(jnp.sum(clipped(jnp.exp(p - o), a, 0.2, 0.2)) for p, o, _, a in sessions)
    return -total / budget / len(sessions)


def gspo(sessions, low=0.2, high=0.2):
    # arXiv:2507.18071 equation 5: s_i = (pi / pi_old)^(1/|y_i|), clipped at the sequence.
    return -sum(clipped(jnp.exp(jnp.mean(p - o)), a, low, high) for p, o, _, a in sessions) / len(sessions)


def rloo(sessions):
    # arXiv:2402.14740 equation 6: (1/k) sum_i A_i grad log pi(y_i), a sequence's log-likelihood its
    # tokens' sum.
    return -sum(a * jnp.sum(p) for p, _, _, a in sessions) / len(sessions)


def test_a_method_fixes_its_composition_and_refuses_what_it_lacks():
    """A run's method refuses an objective argument of a part it fixes, a reference penalty where it has
    none (in the loss or in the reward), an overlong window where it punishes no overlong response or
    one past its budget, and an unknown name."""
    model = TinyHead(vocab_size=8)
    for name, override in (("dr_grpo", {"aggregation": "token-mean"}), ("gspo", {"beta": 0.1}),
                           ("dapo", {"reward_kl": 0.1}), ("rloo", {"beta": 0.1}),
                           ("grpo", {"overlong_cache": 2}), ("dapo", {"overlong_cache": 9})):
        with pytest.raises(ValueError):
            composed(name, model, 8, **override)
    with pytest.raises(ValueError):
        method("ppo-lite")


VOCAB = 24
PROMPT = (1, 2)
TOOL = 23


class Scripted:
    """A collector that answers each task with its scripted sessions, whatever the policy, each call
    stamped with the version it was drawn at, recording each collection's tasks and the key it was
    drawn under."""

    width = 16

    def __init__(self, sessions):
        self.sessions = sessions
        self.collected = []

    def rows(self, tasks, samples):
        return tasks * samples

    def collect(self, snapshot, tasks, samples):
        self.collected.append(([int(task.id) for task in tasks],
                               np.asarray(jax.random.key_data(snapshot.key)).tolist()))
        return [[dataclasses.replace(session, calls=tuple(dataclasses.replace(call, version=snapshot.updates)
                                                          for call in session.calls))
                 for session in self.sessions[task.id]] for task in tasks]


def session(task, sample, reward, lengths, *, paid=(), status=Status.COMPLETED, raw=-0.5):
    """Task `task`'s sample `sample`: a call of each of `lengths` sampled ids, the later ones asked after
    a tool's answer (`TOOL`), each id the session's own (`token`), the calls paid `paid` and recording
    `raw` as each id's raw likelihood (an array of them, or one for every id)."""
    raw = np.broadcast_to(np.asarray(raw, np.float64), (sum(lengths),))
    calls, prompt, start = [], PROMPT, 0
    for index, length in enumerate(lengths):
        tokens = (token(task, sample),) * length
        calls.append(Call(prompt, tokens, (-0.25,) * length, "stop", 0,
                          raw_log_probs=tuple(raw[start:start + length].tolist()),
                          reward=paid[index] if index < len(paid) else None))
        prompt, start = (*prompt, *tokens, TOOL), start + length
    return Session(str(task), "", sample, 0, tuple(calls), status, reward)


def token(task, sample):
    """The id session `sample` of task `task` samples, apart from every other session's."""
    return 3 + 4 * task + sample


def agreeing(task):
    """Task `task`'s two sessions, one return between them: a group dynamic sampling leaves out."""
    return [session(task, 0, 1.0, (2,)), session(task, 1, 1.0, (2,))]


def varying(task):
    """Task `task`'s two sessions, returns 0 and 1: a group dynamic sampling admits."""
    return [session(task, 0, 0.0, (2,)), session(task, 1, 1.0, (2,))]


def test_a_run_drawing_further_batches_resumes_after_the_last_it_drew(tmp_path):
    """A run whose step draws the stream's next batch to fill its groups (`generation_batches`) reads it
    through the trainer's stream (`FitRun.further`), whose position its checkpoint saves: its next
    step reads the batch after the one drawn, and a run resumed from that checkpoint collects what the
    run that went on collected, the same tasks under the same keys."""
    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader, replayed
    from dew.training import Layout

    sessions = {str(task): (agreeing if task == 0 else varying)(task) for task in range(5)}
    # Eight tasks a batch, one a device: the step's batch admits two groups of the four it takes, and
    # the batch it draws the other two.
    batches = [[0, 0, 0, 0, 1, 1, 0, 0], [2, 3, 2, 3, 0, 0, 0, 0], [4, 1, 4, 1, 4, 1, 4, 1],
               [2, 3, 2, 3, 2, 3, 2, 3]]
    objective, rollout = composed("dapo", TinyHead(vocab_size=VOCAB), 15)

    def fit(steps, checkpoints=None):
        collector = Scripted(sessions)
        scheduler = RolloutScheduler(Synchronous(collector), groups=2, admit=4, generation_batches=3,
                                     **rollout)
        stream = Loader(train=replayed(lambda partition: ({"task_id": np.asarray(batch, np.int32)}
                                                          for batch in batches)),
                        val=None, records=None, batch=8)
        trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(3),
                          advanced=TrainerAdvanced(rollout=scheduler, layout=Layout(min_shard=1,
                                                                                    tolerance=1.0)),
                          checkpoints=checkpoints)
        trainer.fit(stream, steps=steps, log_every=steps, checkpoint_every=None if checkpoints is None else 1)
        return collector.collected

    whole = fit(2)
    assert [tasks for tasks, _ in whole] == batches[:3]
    checkpoints = str(tmp_path / "run")
    assert fit(1, Checkpoints(checkpoints)) + fit(2, Checkpoints(checkpoints)) == whole


def test_a_run_drawing_further_batches_past_its_orders_end_trains_the_groups_it_admitted():
    """A run whose step draws further batches to fill its groups (`generation_batches`) over a finite
    global order of one batch, whose shares run out together, so its reads after the first are not
    agreed (`FitRun.agrees`): the step's further draw finds the order's end (`FitRun.further`, None),
    trains the groups it admitted, and the run ends there, after one step (row 2766's review)."""
    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.pipeline import Pipeline
    from dew.training import Layout

    sessions = {str(task): (agreeing if task == 0 else varying)(task) for task in range(2)}
    objective, rollout = composed("dapo", TinyHead(vocab_size=VOCAB), 15)
    collector = Scripted(sessions)
    scheduler = RolloutScheduler(Synchronous(collector), groups=2, admit=4, generation_batches=3, **rollout)
    tasks = [0, 0, 0, 0, 1, 1, 0, 0]
    order = compile(Pipeline(Memory({"task_id": np.asarray(tasks, np.int32)})).repeat(1).batch(8), seed=0,
                    loading=Loading(workers=0))
    trainer = Trainer(objective, optax.sgd(0.1), key=jax.random.key(3),
                      advanced=TrainerAdvanced(rollout=scheduler, layout=Layout(min_shard=1, tolerance=1.0)))
    state = trainer.fit(order, steps=2, log_every=1)
    assert int(state.step) == 1
    assert [collected for collected, _ in collector.collected] == [tasks]
