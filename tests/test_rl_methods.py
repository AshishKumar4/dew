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
from concurrent.futures import Future

import jax
import numpy as np
import optax
import pytest
from reference_error import assert_rows_near
from rl_support import TinyHead, completion_length

from dew.config import ObjectiveConfig
from dew.config.lm import PromptRollout
from dew.objectives.rl import RolloutScheduler, Synchronous
from dew.objectives.rl.grpo import GRPOObjective
from dew.objectives.rl.sessions import Call, Session, Status, Task
from dew.training import Trainer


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
                          rollout=scheduler, layout=Layout(min_shard=1,
                                                           tolerance=1.0),
                          checkpoints=checkpoints)
        trainer.fit(stream, steps=steps, log_every=steps, checkpoint_every=None if checkpoints is None else 1)
        return collector.collected

    whole = fit(2)
    assert [tasks for tasks, _ in whole] == batches[:3]
    checkpoints = str(tmp_path / "run")
    assert fit(1, Checkpoints(checkpoints)) + fit(2, Checkpoints(checkpoints)) == whole


class Served:
    """An asynchronous scheduler's session source and the weights it serves (`Asynchronous`): each task
    answered at once with its scripted sessions, each call stamped with the served version, each
    submission's task and its count of a looped model's passes (`loop_passes`) recorded. `began` holds the
    version each unfinished session's first call was drawn under."""

    def __init__(self, sessions, began=None):
        self.sessions, self.submitted, self.version, self.began = sessions, [], -1, began or {}

    def load(self, variables, updates):
        del variables
        self.version = updates

    def submit(self, task, samples, *, version, key, loop_passes=None):
        del key
        self.submitted.append((task.id, loop_passes))
        futures = []
        for drawn in self.sessions[task.id][:samples]:
            future = Future()
            future.set_result(dataclasses.replace(drawn, calls=tuple(
                dataclasses.replace(call, version=version) for call in drawn.calls)))
            futures.append(future)
        return futures

    def cancel(self, futures):
        del futures

    def oldest_version(self, future):
        return self.began.get(future)


def test_a_running_rollout_goes_stale_by_the_weights_that_began_it():
    """Three rollouts submitted under version 0, two updates of lag allowed: at the third update the one
    drawing since version 0 is stale, and neither the one that waited for version 2 to begin nor the one
    still waiting is. A source that says no version its sessions draw by, or a server that says none of its
    draws', has them count from the one they were submitted under (row 19922)."""
    from dew.data.prompts import PromptRecord
    from dew.objectives.rl.scheduler import Asynchronous, _Sample
    from dew.objectives.rl.sources import PromptSource

    class Undated:
        """A session source, or a rollout server, of the methods its protocol asks for alone."""

        def submit(self, task, samples, **named):
            del task, samples, named
            return Future()

        def cancel(self, futures):
            del futures

    began = {Future(): 0, Future(): 2, Future(): None}
    served = Served({}, began)
    objective, _ = composed("dapo", TinyHead(vocab_size=VOCAB), 15, behavior_importance=2.0)
    acquisition = Asynchronous(served, served, objective, width=16, rows=4, max_lag=2)
    samples = [_Sample(index, 0, 0, future) for index, future in enumerate(began)]
    assert [acquisition.stale(sample, 3) for sample in samples] == [True, False, False]

    acquisition = Asynchronous(Undated(), served, objective, width=16, rows=4, max_lag=2)
    assert [acquisition.stale(_Sample(0, 0, version, Future()), 3) for version in (0, 1)] == [True, False]
    prompts = PromptSource(Undated(), lambda text, record: 0.0, decode=str, max_new_tokens=4)
    (rollout,) = prompts.submit(Task("prompt", {"prompt": (1, 3), "record": PromptRecord()}), 1, version=1,
                                key=jax.random.key(0))
    assert prompts.oldest_version(rollout) == 1
    prompts.close()

    # A gateway reporting a future version must fail admission. A
    # transient wrong stamp must not disappear on an unsolicited redraw.
    from test_grpo import trainer_of

    from dew.data.dataset import DataPartition, Loader, replayed

    class Ahead(Served):
        def submit(self, task, samples, *, version, key, loop_passes=None):
            return super().submit(task, samples, version=version + int(not self.submitted), key=key,
                                  loop_passes=loop_passes)

    gateway = Ahead({"1": varying(1)})
    scheduler = RolloutScheduler(Asynchronous(gateway, gateway, objective, width=16, rows=2),
                                 groups=2, scorer=objective)
    loader = Loader(train=replayed(lambda _: iter([{"task_id": np.asarray([1])}])),
                    val=None, records=None, batch=1)
    try:
        batch, = scheduler.tasks(loader).train(DataPartition())
        state = trainer_of(objective).initial_state()
        with pytest.raises(ValueError):
            scheduler(state, batch, jax.random.key(2), objective=objective)
        assert len(gateway.submitted) == 1
    finally:
        scheduler.close()


def prompt_source(reward, draw=Future):
    """A `PromptSource` on one scorer thread over a server whose draws are `draw()`s its test completes, the
    task it draws, those draws as they are submitted, and a draw to complete one by."""
    from dew.data.prompts import PromptRecord
    from dew.inference.rollouts import Draw
    from dew.objectives.rl.sources import PromptSource
    from dew.sampling.text import Sampling

    draws = []

    class Drawing:
        sampling = Sampling(eos_token_ids=(4,))

        def submit(self, prompt, budget, **named):
            del prompt, budget, named
            draws.append(draw())
            return draws[-1]

        def cancel(self, futures):
            del futures

    return (PromptSource(Drawing(), reward, decode=str, max_new_tokens=4, scorers=1),
            Task("prompt", {"prompt": (1, 3), "record": PromptRecord()}), draws,
            Draw((1, 3), (4,), (-0.5,), "stop", 0))


def test_closing_a_prompt_source_finishes_the_running_reward_and_cancels_the_rest():
    """A source closed with one reward running, one draw landed behind it and one still drawing: the running
    one's rollout completes, the others are cancelled with their waiters told and the draw withdrawn, and a
    draw that lands after the close, or a task submitted after it, is scored by nobody."""
    import threading
    from concurrent.futures import wait

    scoring, release = threading.Event(), threading.Event()

    def reward(text, record):
        del text, record
        scoring.set()
        assert release.wait(30)
        return 1.0

    source, task, draws, drawn = prompt_source(reward)
    running, queued, drawing = source.submit(task, 3, version=0, key=jax.random.key(0))
    draws[0].set_result(drawn)
    assert scoring.wait(30)
    draws[1].set_result(drawn)
    closing = threading.Thread(target=source.close)
    closing.start()
    assert not wait([queued, drawing], timeout=30).not_done
    assert queued.cancelled() and drawing.cancelled() and draws[2].cancelled()
    release.set()
    closing.join(30)
    assert not closing.is_alive() and running.result(timeout=30).reward == 1.0
    with pytest.raises(RuntimeError):
        source.submit(task, 1, version=0, key=jax.random.key(1))


def test_a_rollout_its_holder_cancels_is_done_though_its_draw_runs_on():
    """A rollout whose own future is cancelled over a draw no server can withdraw is done for what waits on
    it at once, where it held its waiters until the draw ended."""
    from concurrent.futures import wait

    class Unstoppable(Future):
        def cancel(self):
            return False

    source, task, draws, drawn = prompt_source(lambda text, record: 1.0, Unstoppable)
    dropped, kept = source.submit(task, 2, version=0, key=jax.random.key(0))
    assert dropped.cancel() and not wait([dropped], timeout=10).not_done
    for draw in draws:
        draw.set_result(drawn)
    assert kept.result(timeout=30).reward == 1.0
    source.close()


def test_a_rollout_no_thread_starts_for_raises_that(monkeypatch):
    """A rollout whose reward's thread does not start, its source open, raises what stopped it, where it was
    cancelled as if the source had closed; the job it left queued scores nothing, and the next rollout is
    scored."""
    import threading

    scored, start = [], threading.Thread.start

    def reward(text, record):
        del record
        scored.append(text)
        return 1.0

    def refused(thread):
        if thread.name.startswith("dew-reward"):
            raise RuntimeError("can't start new thread")
        start(thread)

    source, task, draws, drawn = prompt_source(reward)
    unstarted, following = source.submit(task, 2, version=0, key=jax.random.key(0))
    with monkeypatch.context() as patched:
        patched.setattr(threading.Thread, "start", refused)
        draws[0].set_result(drawn)
    with pytest.raises(RuntimeError):
        unstarted.result(timeout=30)
    draws[1].set_result(drawn)
    assert following.result(timeout=30).reward == 1.0
    source.close()
    assert len(scored) == 1


@pytest.mark.parametrize("routed", [(True, False), (False, True), (True, True), (False, False)])
@pytest.mark.parametrize("keyed", [False, True])
def test_a_sessions_rows_keep_which_of_its_calls_recorded_their_routing(routed, keyed):
    """A two-call session written as verl rows and read back: each call holds the experts it recorded, or
    none where it recorded none, whichever of the two did."""
    import json

    from dew.objectives.rl.verl import from_verl, to_verl

    experts = np.arange(6).reshape(6, 1, 1)
    prompts, tokens = ((1, 2, 3), (1, 2, 3, 4, 5, 6)), ((4, 5), (7,))
    calls = tuple(
        Call(prompt, drawn, (-0.5,) * len(drawn), "stop", 1, routed_experts=None if not held else
             {"decoder": experts[:len(prompt) + len(drawn) - 1]} if keyed else
             experts[:len(prompt) + len(drawn) - 1])
        for prompt, drawn, held in zip(prompts, tokens, routed, strict=True))
    written = Session(task="0", group="0", sample=0, attempt=0, calls=calls, status=Status.COMPLETED,
                      reward=1.0)
    rows = json.loads(json.dumps(to_verl([written])))
    (read,) = from_verl(rows)
    assert read.session == written
    for one, other in zip(read.session.calls, calls, strict=True):
        assert (one.routed_experts is None) == (other.routed_experts is None)
        for left, right in zip(jax.tree.leaves(one.routed_experts), jax.tree.leaves(other.routed_experts),
                               strict=True):
            np.testing.assert_array_equal(left, right)


SPLIT_STEPS = 3
"""The steps of the runs whose packed rows are read whole and in microbatches."""

UNEVEN = {"0": [session(0, 0, 0.0, (14,)), session(0, 1, 1.0, (8,))],
          "1": [session(1, 0, 1.0, (7,)), session(1, 1, 0.0, (2,))]}
"""Two tasks' sessions of 31 sampled ids in all, an odd count no split into two microbatches halves."""


def split_run(fields: dict, sampled, key, *, split: int, rescore_chunk: int | None):
    """A GRPO run of a looped policy over two devices, its objective's `fields` stated, its pass count drawn
    by the law `sampled` under `key`, its rollouts asked two batches ahead: `UNEVEN`'s two tasks a batch,
    packed into four rows, each step read in `split` microbatches and each call scoring `rescore_chunk`
    rows at a time. Its first and last parameters as one row each, each call's packed rows and what its
    source was asked for."""
    from jax.flatten_util import ravel_pytree
    from model_support import TINY_DECODER

    from dew.data.dataset import Loader, replayed
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.objectives.rl.scheduler import Asynchronous
    from dew.training import Layout, MeshSpec

    model = CausalTransformer(vocab_size=VOCAB, **TINY_DECODER, dtype="float32",
                              loop=Loop(3, step_norm=False))
    trained = GRPOObjective(model, 15, behavior_importance=2.0, **fields)
    served, packed = Served(UNEVEN), []

    class Recorded(RolloutScheduler):
        def __call__(self, state, batch, key, further=None, *, objective):
            packed.append(super().__call__(state, batch, key, further, objective=objective))
            return packed[-1]

    acquisition = Asynchronous(served, served, trained, width=16, rows=4, ahead=2, max_lag=2)
    scheduler = Recorded(acquisition, groups=2, scorer=trained, rescore_chunk=rescore_chunk)
    tasks = [{"task_id": np.arange(2, dtype=np.int32)} for _ in range(SPLIT_STEPS + 3)]
    stream = scheduler.tasks(Loader(train=replayed(lambda partition: iter(tasks)), val=None, records=None,
                                    batch=2))
    trainer = Trainer(trained, optax.sgd(1.0), key=key, split=split,
                      mesh=MeshSpec().build(jax.devices()[:2]),
                      rollout=scheduler, sampled_passes=sampled,
                                               layout=Layout(min_shard=1, tolerance=1.0))
    try:
        state = trainer.fit(stream, steps=SPLIT_STEPS, log_every=SPLIT_STEPS)
    finally:
        scheduler.close()
    start, end = (np.asarray(ravel_pytree(jax.device_get(held.variables["params"]))[0])[None]
                  for held in (trainer.initial_state(), state))
    return start, end, packed, served.submitted


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("fields", [{}, {"reward_kl": 0.1}], ids=["rescored", "penalized"])
def test_a_rollout_run_read_in_microbatches_trains_as_it_trains_whole(fields):
    """A run whose steps read their packed rows in two microbatches, and whose calls score them two at a time
    (the proximal rescoring and the reward's reference penalty), lands at the weights the run reading and
    scoring them whole does: the loss is one mean over the batch's trained ids, which the microbatches hold
    unevenly, so a mean of their means would part from it. The step cuts the four rows its rollout packed of
    the two tasks its loader read. Every microbatch trains at the one pass count its batch was drawn at, in a
    run whose own draws a microbatch are other counts, and each batch, asked two steps ahead, is asked for
    once, at the count of the step it trains at."""
    from dew.batch import LOOP_PASSES
    from dew.objectives.rl.sessions import OLD_LOG_PROBS_KEY, RESPONSE_MASK_KEY
    from dew.training.phase_passes import SampledPasses

    sampled = SampledPasses(law="discrete", cap=3, choices=(1, 3), weights=(0.5, 0.5))

    def count(key, position):
        words = tuple(int(word) for word in np.asarray(jax.random.key_data(key)).ravel())
        return sampled.count(words, position)

    key = next(key for key in map(jax.random.key, range(64)) if any(
        count(key, 2 * step + part) != count(key, step) for step in range(SPLIT_STEPS) for part in range(2)))
    start, whole, whole_rows, _ = split_run(fields, sampled, key, split=1, rescore_chunk=None)
    _, split, split_rows, asked = split_run(fields, sampled, key, split=2, rescore_chunk=2)
    assert_rows_near(split, whole, "the weights of a run read in microbatches", scaled=1e-4)
    with pytest.raises(AssertionError):
        assert_rows_near(split, start, "the weights the run started from", scaled=1e-4)
    assert len(split_rows) == SPLIT_STEPS and len(asked) >= 2 * SPLIT_STEPS
    assert asked == [(str(place % 2), count(key, place // 2)) for place in range(len(asked))]
    for step, (rows, once) in enumerate(zip(split_rows, whole_rows, strict=True)):
        kept = np.asarray(rows[RESPONSE_MASK_KEY]).sum(axis=1)
        assert kept[0::2].sum() != kept[1::2].sum()
        np.testing.assert_array_equal(rows[LOOP_PASSES], np.full(4, count(key, step)))
        assert_rows_near(rows[OLD_LOG_PROBS_KEY], once[OLD_LOG_PROBS_KEY], f"step {step}'s rescoring",
                         scaled=1e-4)
