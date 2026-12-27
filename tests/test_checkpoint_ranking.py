"""Evaluation ranks the saved weights. Orbax supplies storage and checkpoint selection."""

import dataclasses
import datetime
import itertools
import json
import shutil
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, Counting, dataset
from recording import RecordingTracker

from dew.artifacts import TokenScores
from dew.checkpoints import Checkpoints, Keep, Ranking
from dew.config import RunConfig, TrainerConfig
from dew.data import Memory
from dew.data.pipeline import Pipeline
from dew.objectives.base import Aux, Objective
from dew.scores import Summary
from dew.state import TrainState
from dew.telemetry.records import FitStarted
from dew.training import Best, Observe, Trainer
from dew.training.budget import Pause, Plateau
from dew.training.cadence import AtSteps, parse_step_list
from dew.training.evaluation import EvalSuite


class Overfit(Objective):
    def fresh_variables(self, key, held):
        return {'params': {'w': jnp.zeros(())}}

    def loss(self, variables, batch, step):
        weight = variables['params']['w']
        # Train to 1; validation prefers the halfway weights.
        target = jnp.where(batch['validation'][0], 0.5, 1.0)
        return (weight - target) ** 2, Aux({})

    def evaluate(self, params, batch, step):
        weight = params['params']['w']
        return TokenScores(jnp.broadcast_to(weight, (4, 1)), jnp.ones((4, 1)),
                           correct=jnp.zeros((4, 1), dtype=bool))


class Training(Counting):
    """The training stream, none of whose rows are validation's, run out after `ends` batches."""

    ends: int | None = None

    def __next__(self):
        if self.index == self.ends:
            raise StopIteration
        batch = super().__next__()
        return {**batch, 'validation': np.zeros(len(batch['x']), bool)}


def ending(after: int) -> type[Training]:
    return type("Ending", (Training,), {"ends": after})


def suites(read: dict[str, int] | None = None) -> dict:
    """Two validation suites, `near` and `far`, one batch of eight records a pass, each counted in `read`."""
    read = {} if read is None else read

    def split(name: str):
        def batches(partition):
            read[name] = read.get(name, 0) + 1
            yield {"x": np.repeat(np.arange(8, dtype=np.float32)[:, None], 3, axis=1),
                   "y": np.zeros((8, 2), np.float32), "index": np.arange(8), "validation": np.ones(8, bool)}
        return batches

    return {name: split(name) for name in ("near", "far")}


@dataclasses.dataclass(frozen=True)
class Ran:
    """A run's end: its state, the batches each suite was scored at, and its checkpoints reopened."""

    state: TrainState
    scored: dict[str, list[int]]
    saved: Checkpoints
    started: FitStarted

    @property
    def kept(self) -> list[tuple[int, str]]:
        return sorted((record.step, record.kind) for record in self.saved.kept())

    def record(self, step: int):
        [record] = [record for record in self.saved.kept() if record.step == step]
        return record


def trained(path, keep: int | Keep = 5, *, train=Training, data=None, store=Checkpoints, accumulation=1,
            **fit) -> Ran:
    """Five steps of `Overfit`, or as `fit` states them, saved under `path`, validated on both suites."""
    tracker = RecordingTracker()
    settings = {"steps": 5, "checkpoint_every": None, "eval_every": None, "log_every": 1,
                "validation": suites(), **fit}
    state = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
                    accumulation=accumulation, checkpoints=None if path is None else store(
                        str(path), keep=keep)).fit(dataset(train=train) if data is None else data, **settings)
    scored = {split: sorted({step for step, scalars in tracker.scalars if f"{split}/loss" in scalars})
              for split in ("near", "far")}
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    return Ran(state, scored, Checkpoints(str(path)) if path is not None else None, started)


NEAR, FAR = Best("near/loss", mode="min"), Best("far/loss", mode="min")
CADENCES = {
    # A checkpoint between evaluations scores what its policies read off it alone (row 15980).
    "nothing ranks": ({"checkpoint_every": 2}, [5], [5]),
    "a split ranks": ({"checkpoint_every": 2, "best": "far/loss"}, [5], [2, 4, 5]),
    "a summary ranks": ({"checkpoint_every": 2, "best": "evaluation/summary/board"}, [5], [2, 4, 5]),
    "a training scalar ranks": ({"checkpoint_every": 2, "best": "train/loss"}, [5], [5]),
    # A cadence of its own scores a split, and a save beside it none again (row 18907).
    "evaluations of their own cadence": (
        {"checkpoint_every": 2, "eval_every": 4, "best": NEAR}, [4, 5], [4, 5]),
    "evaluations at each checkpoint": (
        {"checkpoint_every": 2, "eval_every": "checkpoint", "best": NEAR}, [2, 4, 5], [2, 4, 5]),
    # Each ranking's own suites decide (rows 19145, 19330): `near`, of no cadence, is scored at every save,
    # and `far` at its own cadence, where its winner is saved, and at no save `near` alone is scored for.
    "a suite of its own cadence beside one of none": (
        {"checkpoint_every": 2, "best": (NEAR, FAR),
         "validation": {**suites(), "far": EvalSuite(suites()["far"], every=AtSteps((3,)))}}, [2, 4, 5],
         [3, 5]),
    "a ranking in code beside a training scalar": (
        {"checkpoint_every": 2, "eval_every": 3,
         "best": (Best("train/loss"), Best(lambda scores: scores["near/loss"], mode="min"))},
        [3, 5], [3, 5]),
}


@pytest.mark.parametrize("case", CADENCES)
def test_each_suite_is_scored_at_its_cadence_and_at_the_saves_a_policy_ranks_by_it(tmp_path, case):
    """The steps each suite of a run saving every second step is scored at: its cadence's, its end's, and the
    saves of a policy reading the suite where no cadence of its own scores it."""
    settings, near, far = CADENCES[case]
    ran = trained(tmp_path, summaries=(Summary("board", {"far/loss": 1.0}, "lower"),), **settings)
    assert ran.scored == {"near": near, "far": far}


def test_a_save_ranked_by_no_suite_reads_none_and_carries_the_training_scalar(tmp_path):
    """A run whose saves rank nothing warms no suite before it trains (row 15995): it reads its validation as
    often as one that saves none; and a policy of a training scalar, or in code over a run of no validation,
    ranks every save (row 15993)."""
    reads: list[dict[str, int]] = [{}, {}]
    for read, every in zip(reads, (2, None), strict=True):
        trained(tmp_path / f"every-{every}", checkpoint_every=every, validation=suites(read))
    assert reads[0] == reads[1], reads
    ranked = trained(tmp_path / "scalar", checkpoint_every=2, best="train/loss")
    assert [ranked.record(step).ranked_by for step in (2, 4)] == ["train/loss"] * 2
    coded = trained(tmp_path / "coded", checkpoint_every=2, validation=None, best=(
        Best("train/loss"), Best(lambda scores: scores["train/loss"], mode="min")))
    assert {2, 4} <= {record.step for record in coded.saved.kept() if "aggregate:1" in record.rankings}


def test_a_policy_in_code_reads_the_scores_its_cadences_made_and_a_stop_counts_no_others(tmp_path):
    """Two suites of cadences of their own: a policy in code ranks each step that scored what it reads, and a
    stop on a cadenced suite counts that cadence's evaluations, none a save asked for another policy: a flat
    loss stops nothing before the end."""
    read = []

    def near(scores) -> float:
        read.append(scores["near/loss"])
        return read[-1]

    def every(**cadences) -> dict:
        return {name: EvalSuite(split, every=cadences[name]) for name, split in suites().items()}

    trained(tmp_path / "coded", 1, validation=every(near=2, far=3), best=Best(near, mode="min"))
    assert sum(map(np.isfinite, read)) >= 3, read
    stopped = trained(tmp_path / "stopped", 1, checkpoint_every=1, validation=every(near=3, far=None),
                      best=Best(lambda scores: scores["near/loss"] + scores["far/loss"], mode="min"),
                      stop=Plateau("loss", evals=1, min_delta=100.0, split="near"))
    assert int(stopped.state.step) == 5


def test_a_run_keeps_its_best_model_beside_its_latest_state_unless_told_not_to(tmp_path):
    """A run of no `best` ranks its saves by its validation loss and keeps the best, once past its latest, as
    its model alone, so `Keep(latest=1)` holds one optimizer state; with `ranked=False` it keeps none
    (rows 18907, 19146) but an explicit policy's winner, an implicit score sets no bar an explicit one must
    clear (row 19331), and `restore_best` with no policy is refused."""
    each = {"checkpoint_every": 1, "eval_every": 1}
    # Its weight (0.2, 0.36, 0.488, 0.59, 0.67 at steps 1 to 5) is nearest validation's 0.5 at step 3.
    assert trained(tmp_path / "ranked", 1, **each).kept == [(3, "weights"), (5, "state")]
    unranked = Keep(latest=1, ranked=False)
    assert trained(tmp_path / "unranked", unranked, **each).kept == [(5, "state")]
    explicit = trained(tmp_path / "explicit", unranked, best=NEAR, restore_best=True, **each)
    assert any(record.ranked_by == "near/loss" for record in explicit.saved.kept())
    with pytest.raises(ValueError):
        trained(tmp_path / "refused", unranked, restore_best=True, **each)
    with Checkpoints(str(tmp_path / "saves"), keep=unranked) as saves:
        for step, loss in ((1, 0.5), (2, 1.0)):
            saves.save(step, {"w": np.full(2, float(step), np.float32)},
                       ranking=Ranking("train/loss", loss, implicit=True))
        saves.wait()
        assert saves._candidates([Ranking("train/loss", 0.1, implicit=True)]) == ()
        assert (saves.best, [record.step for record in saves.kept()]) == (None, [2])
    with Checkpoints(str(tmp_path / "saves"), keep=unranked) as saves:
        assert saves.would_keep(Ranking("train/loss", 3.0))


def test_a_command_line_names_a_runs_cadences_and_its_policy(tmp_path):
    """`--trainer.eval-every checkpoint` ties a run's evaluations to its saves, `steps:a,b` lists either
    (row 19190), and only an evaluation follows the checkpoints, which a run saving none refuses; a policy by
    name reads back from the run's record, and one in code is refused."""
    def cadences(*arguments: str) -> dict:
        settings, data = RunConfig.cli([f"--trainer.{argument}" for argument in arguments]).trainer, dataset()
        return {"checkpoint_every": settings.checkpoint_interval(data),
                "eval_every": settings.eval_interval(data)}

    tied = trained(tmp_path / "tied", best=NEAR, **cadences("eval-every=checkpoint", "checkpoint-every=2"))
    listed = trained(tmp_path / "listed", Keep(latest=5, ranked=False),
                     **cadences("eval-every=steps:2,4", "checkpoint-every=steps:1,3"))
    assert tied.scored["near"] == listed.scored["near"] == [2, 4, 5]
    assert [step for step, _ in listed.kept] == [1, 3, 5]
    for refused in ("log-every=checkpoint", "checkpoint-every=checkpoint", "log-every=steps:2,4"):
        with pytest.raises((SystemExit, ValueError)):
            cadences(refused)
    for every in (None, datetime.timedelta(seconds=1.0)):
        with pytest.raises(ValueError):
            trained(None, checkpoint_every=every, eval_every="checkpoint")
    config = RunConfig(trainer=TrainerConfig(best=Best("accuracy", top=2), checkpoint_every="15m"))
    assert RunConfig.from_dict(config.to_dict()) == config
    [best] = config.trainer.best_policies()
    assert (best.metric, best.top) == ("accuracy", 2)
    with pytest.raises(TypeError):
        TrainerConfig(best=lambda scores: 1.0)


def test_a_timed_save_falls_due_by_the_last_save_and_not_by_its_evaluation(tmp_path, monkeypatch):
    """Saves a second apart of a run whose steps take 0.6 s and whose evaluations, one a save, 0.9 s: step 3
    saves at 1.2 s, and step 4, at 2.7 s, a second and more past it though not past its evaluation's end
    (row 19147)."""
    clock, near, passes = [0.0], suites()["near"], itertools.count()

    def ticking(state) -> None:
        clock[0] += 0.6

    def scored(partition):
        yield from near(partition)
        clock[0] += 0.9 * (next(passes) > 0)  # The first pass is the one its program is compiled ahead by.

    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    ran = trained(tmp_path, checkpoint_every=datetime.timedelta(seconds=1.0), eval_every="checkpoint",
                  observe=Observe(1, ticking), validation={**suites(), "near": scored})
    assert ([step for step, _ in ran.kept], ran.scored["near"]) == ([3, 4, 5], [3, 4, 5])


def test_a_save_its_evaluation_scores_once_landed_resumes_with_the_count_that_evaluation_left(tmp_path):
    """Both checkpoint copies must carry the evaluation that sets the plateau baseline."""
    def stopped(path, steps=6, resume="require", store=Checkpoints) -> int:
        return int(trained(path, 1, store=store, steps=steps, checkpoint_every=2, checkpoint_final=False,
                           eval_every=2, stop=Plateau("loss", evals=1, min_delta=1.0, split="near"),
                           resume=resume).state.step)

    def local(path, **settings) -> Checkpoints:
        return Checkpoints(path, local_directory=str(tmp_path / "local"), local_every=2, **settings)

    assert stopped(tmp_path / "run", steps=2, resume="never", store=local) == 2
    copy = shutil.copytree(tmp_path / "run", tmp_path / "persistent")
    assert [stopped(tmp_path / "whole", resume="never"), stopped(copy),
            stopped(tmp_path / "run", store=local)] == [4, 4, 4]


def test_a_pause_ranks_its_step_so_a_resume_restoring_the_best_restores_it(tmp_path):
    """A pause saves before scoring and the resumed run can restore the best model at that step."""
    committed: list[list[int]] = []

    def near(partition):
        # The steps on disk as the suite is read.
        committed.append(list(Checkpoints(str(tmp_path)).committed()))
        yield from suites()["near"](partition)

    paused, restored = (trained(tmp_path, 3, checkpoint_every=2, stop=Pause(0.4), restore_best=restore,
                                validation={**suites(), "near": near}) for restore in (False, True))
    assert committed and 2 in committed[0], committed
    assert paused.record(2).ranked_by == "near/loss" and "near/loss" in paused.record(2).metrics
    assert int(restored.state.step) == 2
    jax.tree.map(np.testing.assert_array_equal, restored.state.variables, paused.state.variables)


def test_a_stream_ending_past_a_save_scores_that_save_and_leaves_it_as_it_was_written(tmp_path):
    """A stream that ends just past a save, which had landed before the read that ended it, publishes every
    suite's scores on it (row 15994), whichever it was ranked by when saved: its stored state is not written
    again, a refused overwrite changes nothing, a reader open since and one opened after rank it alike, and
    scores of another save of the step are neither applied nor deleted."""
    landed, waited, readers = threading.Event(), [], []

    class Watched(Checkpoints):
        def save(self, step, *args, **settings):
            super().save(step, *args, **settings)
            if step == 2 and not readers:
                landed.set()
                self.wait()
                (tmp_path / "run" / "2" / "as-saved").write_text("")
                readers.append(Checkpoints(str(tmp_path / "run")))
                readers[0].kept()

    class Stalling(Training):
        def __next__(self):
            if self.index == 2:
                waited.append(landed.wait(timeout=30))
                raise StopIteration
            return super().__next__()

    partial = trained(tmp_path / "partial", 3, train=ending(2), checkpoint_every=2, best="far/loss").record(2)
    ran = trained(tmp_path / "run", 3, train=Stalling, store=Watched, checkpoint_every=2, restore_best=True)
    assert (waited, int(ran.state.step), readers[0].best, ran.saved.best) == ([True], 2, 2, 2)
    for record, ranked_by in ((partial, "far/loss"), (ran.record(2), "near/loss")):
        assert record.ranked_by == ranked_by and {"near/loss", "far/loss"} <= set(record.metrics)
    with pytest.raises(ValueError):
        Checkpoints(str(tmp_path / "run"), keep=3).save(2, ran.state)
    jax.tree.map(np.testing.assert_array_equal, ran.saved.variables(step="best")["params"],
                 ran.state.variables["params"])
    assert (tmp_path / "run" / "2" / "as-saved").exists()
    scores = tmp_path / "run" / "scores" / "2.json"
    scores.write_text(json.dumps({**json.loads(scores.read_text()), "save": "another"}))
    assert (Checkpoints(str(tmp_path / "run")).best, scores.exists()) == (None, True)


def test_a_published_ranking_keeps_its_step(tmp_path):
    """Scores published on a save keep it restorable, whole, when a fresh writer saves newer ones past its
    latest, and where its cadence keeps weights alone."""
    settings = {"steps": 10, "restore_best": True}
    trained(tmp_path / "run", 1, train=ending(7), checkpoint_every=7, **settings)
    later = trained(tmp_path / "run", 1, checkpoint_every=1, **settings)
    assert ([step for step, _ in later.kept], later.saved.best, int(later.state.step)) == ([7, 10], 7, 7)
    assert (tmp_path / "run" / "scores" / "7.json").exists()
    weights = trained(tmp_path / "weights", Keep(latest=0, every=2, weights_only=True), train=ending(2),
                      checkpoint_every=2, best=NEAR)
    assert (weights.kept, weights.record(2).ranked_by) == ([(2, "state")], "near/loss")
    # A result for an earlier step must leave the latest hold in place.
    # Scoring an unranked step after reopening must release its hold.
    with Checkpoints(str(tmp_path / "late"), keep=Keep(latest=0, every=1, weights_only=True)) as saves:
        saves.save(1, dataclasses.replace(weights.state, step=jnp.int32(1)))
        saves.save(2, weights.state, provisional=True)
        saves.scored(1, {"loss": 0.5})
        saves.scored(2, {"loss": 0.1}, [Ranking("loss", 0.1)])
        saves.save(3, dataclasses.replace(weights.state, step=jnp.int32(3)), provisional=True)
        saves.close()
        saves.scored(3, {"loss": 0.4})
        assert [(save.step, save.kind) for save in saves.kept()] == [
            (1, "weights"), (2, "state"), (3, "weights")]
        assert int(saves.restore(weights.state, 2)[0].step) == 2


def test_a_reopened_run_keeps_every_winner_its_published_ranking_names(tmp_path):
    """Reopen the published ranking and keep its winners across the next save."""
    directory = str(tmp_path / "run")

    def saved(step: int, value: float) -> dict:
        return {"step": step, "state": {"w": np.full(2, value, np.float32)}}

    def clocks(step: int) -> dict[str, int]:
        return {"committed_tokens": step * 12, "consumed_examples": step * 3, "consumed_committed": step * 2,
                "dispatched_microbatches": step * 4}

    with Checkpoints(directory, keep=Keep(latest=3)) as first:
        for step in (1, 2, 3):
            first.save(**saved(step, step), control=clocks(step))
        for step, loss in ((1, 0.3), (2, 0.1), (3, 0.2)):
            first.scored(step, {"val/loss": loss}, [Ranking("val/loss", loss, top=2)],
                         {"best_loss": loss, "committed_tokens": 0, "consumed_examples": 1})
    keep = Keep(latest=1, where=lambda kept: kept.mode == "min" and kept.step == 1)
    with Checkpoints(directory, keep=keep) as second:
        assert second.control(2) == {**clocks(2), "best_loss": 0.1}
        second.save(**saved(4, 4.0))
        second.wait()
        assert [kept.step for kept in second.kept()] == [1, 2, 3, 4]
        np.testing.assert_array_equal(second.restore(step=1)[0]["w"], np.ones(2))
    config = TrainerConfig(checkpoint_dir=str(tmp_path))
    with config._reading("run") as prepared:
        assert prepared.selected.step == 4
    # The writer replaces this step while the reader is closed.
    (tmp_path / "run" / "4").rename(tmp_path / "old")
    with Checkpoints(directory) as other:
        other.save(**saved(4, -1.0))
    with pytest.raises(ValueError), config._reading("run", prepared):
        pytest.fail("reopened a replaced persistent step")


def test_a_step_list_falls_on_committed_updates_and_resumes_its_evaluations_exactly(tmp_path):
    """An explicit step list (`AtSteps`) of a run whose update adds up two batches lists committed updates:
    its evaluations fall at the batch each listed update commits at and at the run's end, never on a batch
    an update has not committed (row 19388), beside its periodic saves at their own cadence; and a run paused
    after its second update and resumed evaluates where the run straight through does and ends on its weights
    (row 19371). A list an earlier Dew recorded (`steps:a,b`) falls on the run's steps, one inside an update
    at the step that commits it, one written now names its clock and reads back as written (rows 19461,
    19485), and one of neither is refused until it is stated (row 19531)."""
    def run(directory: str, listed: AtSteps | None = None, **fit) -> Ran:
        return trained(tmp_path / directory, Keep(latest=5, ranked=False), **{
            "eval_every": listed or AtSteps((2, 3)), "accumulation": 2, "steps": 8, "checkpoint_every": 4,
            "log_every": 2, **fit})

    straight = run("straight")
    assert (straight.scored["near"], [step for step, _ in straight.kept]) == ([4, 6, 8], [4, 8])
    paused, resumed = run("resumed", stop=Pause(0.5)), run("resumed", resume="require")
    assert (paused.scored["near"], resumed.scored["near"]) == ([4], [6, 8])
    assert int(resumed.state.step) == int(straight.state.step) == 8
    jax.tree.map(np.testing.assert_array_equal, resumed.state.variables, straight.state.variables)
    legacy = AtSteps((2, 3), "steps")
    assert parse_step_list("steps:2,3") == legacy
    assert parse_step_list(AtSteps((2, 3)).literal) == AtSteps((2, 3))
    for listed, steps, clock in ((AtSteps((1,)), [2, 8], {"updates": [1]}),
                                 (legacy, [2, 4, 8], {"steps": [2, 3]})):
        ran = run(f"listed {listed}", listed)
        assert (ran.scored["near"], ran.started.cadences["eval_every"]) == (steps, clock)
    with pytest.raises(ValueError):
        run("unstated", AtSteps((2, 3), None))
    # A run on the examples clock whose last update its batches end inside commits that update shortened, at
    # its last batch: a step list naming it saves there, no final save beside it (row 19434). Extended from
    # that save to thirteen batches, its third update commits a window past it, at batch 9, where a step list
    # naming it saves (row 19676: the update clock's gate read the third at batch 12, three windows from the
    # run's start, and saved there).
    count = 13 * BATCH
    columns = {"x": np.zeros((count, 3), np.float32), "y": np.zeros((count, 2), np.float32),
               "index": np.arange(count), "validation": np.zeros(count, bool)}
    short = run("short", AtSteps((2,)), accumulation=4, steps=None, examples=5 * BATCH,
                checkpoint_every=AtSteps((2,)), checkpoint_final=False,
                data=Pipeline(Memory(columns)).read("streamed").batch(BATCH))
    assert [step for step, _ in short.kept] == [5]
    extended = run("short", AtSteps((3,)), accumulation=4, steps=None, examples=count,
                   checkpoint_every=AtSteps((3,)), checkpoint_final=False, resume="require",
                   data=Pipeline(Memory(columns)).read("streamed").batch(BATCH))
    assert [step for step, _ in extended.kept] == [5, 9]
