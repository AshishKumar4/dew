"""Evaluation ranks the saved weights. Orbax supplies storage and checkpoint selection."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, Counting, dataset, val_batches
from recording import RecordingTracker

from dew.artifacts import TokenScores
from dew.checkpoints import Checkpoints
from dew.objectives.base import Aux, Objective
from dew.training import Best, Trainer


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
    """The training stream, none of whose rows are validation's."""

    def __next__(self):
        batch = super().__next__()
        return {**batch, 'validation': np.zeros(len(batch['x']), bool)}


class Ending(Training):
    """The training stream run out after its second batch."""

    def __next__(self):
        if self.index == 2:
            raise StopIteration
        return super().__next__()


def data():
    def train():
        return Training()
    def validation():
        for batch in val_batches(1)():
            yield {**batch, 'validation': np.ones(len(batch['x']), bool)}
    return dataset(train=train, val=validation)


def trainer(path, keep=1):
    return Trainer(
        Overfit(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=Checkpoints(str(path), keep=keep)
    )


def test_named_config_selector_roundtrips_and_refuses_callable():
    from dew.config import RunConfig, TrainerConfig
    config = RunConfig(trainer=TrainerConfig(best=Best('accuracy', top=2), checkpoint_every='15m'))
    assert RunConfig.from_dict(config.to_dict()) == config
    best = config.trainer.best_policies()[0]
    assert best.metric == 'accuracy' and best.top == 2
    with pytest.raises(TypeError):
        TrainerConfig(best=lambda m: 1.)


def scored_suites(tracker) -> dict[int, set[str]]:
    """The validation suites (`near`, `far`) each logged step scored."""
    scored: dict[int, set[str]] = {}
    for step, scalars in tracker.scalars:
        scored.setdefault(step, set()).update(name.split("/")[0] for name in scalars
                                              if name.startswith(("near/", "far/")))
    return scored


def two_suites() -> dict:
    """Two validation suites, `near` and `far`, of eight records each, one batch a pass."""
    from dew.data import Memory

    def split():
        rows = [{"x": np.full(3, index, np.float32), "y": np.zeros(2, np.float32),
                 "index": np.asarray(index), "validation": np.ones((), bool)} for index in range(8)]
        return Memory(rows).batch(8)

    return {"near": split(), "far": split()}


@pytest.mark.parametrize(("best", "ranked"), [(None, set()), ("far/loss", {"far"}),
                                              ("evaluation/summary/board", {"far"})])
def test_a_checkpoint_between_evaluations_scores_only_the_suites_its_policies_read(tmp_path, best, ranked):
    """A checkpoint the run's cadence saves between its evaluations scores what its policies read off it and
    no other suite (row 15980): with no `best`, `stop` or `restore_best`, none, a recovery save that waits
    on no validation; a `best`'s split; a summary's weighed splits. The run's last step scores every suite."""
    from dew.scores import Summary

    tracker = RecordingTracker()
    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
                  checkpoints=Checkpoints(str(tmp_path / "run"), keep=3))
    run.fit(data(), steps=5, checkpoint_every=2, eval_every=None, log_every=1, best=best,
            summaries=(Summary("board", {"far/loss": 1.0}, "lower"),), validation=two_suites())
    scored = scored_suites(tracker)
    assert (scored[2], scored[4], scored[5]) == (ranked, ranked, {"near", "far"}), scored


def test_a_save_its_evaluation_scores_once_landed_resumes_with_the_count_that_evaluation_left(tmp_path):
    """Both checkpoint copies must carry the evaluation that sets the plateau baseline."""
    import shutil

    from dew.training.budget import Plateau

    def stopped(saved, steps=6, resume="require"):
        run = Trainer(Overfit(), optax.sgd(0.1), key=0, checkpoints=saved)
        return int(run.fit(dataset(train=Training), steps=steps, checkpoint_every=2, checkpoint_final=False,
                           eval_every=2, stop=Plateau("loss", evals=1, min_delta=1., split="near"),
                           resume=resume, validation=two_suites()).step)

    local = {"local_directory": str(tmp_path / "local"), "local_every": 2}
    path = tmp_path / "run"
    assert stopped(Checkpoints(str(path), **local), steps=2, resume="never") == 2
    copy = shutil.copytree(path, tmp_path / "persistent")
    expected = stopped(Checkpoints(str(tmp_path / "whole")), resume="never")
    assert stopped(Checkpoints(str(copy))) == stopped(Checkpoints(str(path), **local)) == expected == 4


def test_a_pause_ranks_its_step_so_a_resume_restoring_the_best_restores_it(tmp_path):
    """A pause saves before scoring and the resumed run can restore the best model at that step."""
    from dew.training.budget import Pause

    committed: list[list[int]] = []

    def near(partition):
        # `two_suites`' first suite, its one batch, read once a pass: the steps on disk as it is read.
        committed.append(list(Checkpoints(str(tmp_path / "run")).committed()))
        yield {"x": np.repeat(np.arange(8, dtype=np.float32)[:, None], 3, axis=1),
               "y": np.zeros((8, 2), np.float32), "index": np.arange(8), "validation": np.ones(8, bool)}

    def fitted(restore_best: bool):
        return trainer(tmp_path / "run", keep=3).fit(
            dataset(train=Training), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
            stop=Pause(0.4), restore_best=restore_best, validation={**two_suites(), "near": near})

    paused = fitted(restore_best=False)
    assert committed and 2 in committed[0], committed
    (kept,) = [checkpoint for checkpoint in Checkpoints(str(tmp_path / "run")).kept() if checkpoint.step == 2]
    assert kept.ranked_by == "near/loss" and "near/loss" in kept.metrics, dict(kept.metrics)
    restored = fitted(restore_best=True)
    assert int(restored.step) == 2
    jax.tree.map(np.testing.assert_array_equal, restored.variables, paused.variables)


def counted_suites(read: dict[str, int]) -> dict:
    """Two validation suites, `near` and `far`, of four batches of eight records each, every batch either
    yields counted in `read`."""
    def split(name: str):
        def batches(partition):
            for index in range(4):
                read[name] = read.get(name, 0) + 1
                yield {"x": np.full((8, 3), index, np.float32), "y": np.zeros((8, 2), np.float32),
                       "index": np.arange(8) + 8 * index, "validation": np.ones(8, bool)}
        return batches

    return {"near": split("near"), "far": split("far")}


def test_a_checkpoint_cadence_ranking_nothing_warms_no_validation(tmp_path):
    """A run whose checkpoint cadence ranks nothing (no `best`, `stop` or `restore_best`) evaluates nothing
    between its steps, so it warms no suite before it trains (row 15995): it reads its validation as the
    run with no checkpoint cadence does, where its warming read each suite's first batches beside every
    step it compiled."""
    reads = []
    for every in (2, None):
        read: dict[str, int] = {}
        trainer(tmp_path / f"run-{every}", keep=3).fit(
            dataset(train=Training), steps=5, checkpoint_every=every, eval_every=None, log_every=1,
            validation=counted_suites(read))
        reads.append(read)
    assert reads[0] == reads[1], reads


def test_a_cadence_checkpoint_ranked_by_a_training_scalar_is_scored_without_a_suite(tmp_path):
    """A `best` ranking by a training scalar ranks every checkpoint its cadence saves (row 15993):
    the save's evaluation, which scores no suite, carries the scalar, as a save scored by suites does."""
    run = trainer(tmp_path / "run", keep=5)
    run.fit(dataset(train=Training), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
            best="train/loss", validation=two_suites())
    kept = Checkpoints(str(tmp_path / "run")).kept()
    ranked = {checkpoint.step: checkpoint.ranked_by for checkpoint in kept}
    assert (ranked[2], ranked[4]) == ("train/loss", "train/loss"), ranked


def test_a_stream_ending_past_a_save_publishes_the_scores_it_lacked_on_it(tmp_path):
    """A run whose stream ends just past a step its cadence saved scored by `far` alone (its `best`) publishes
    the scores of every suite its last step scored on that checkpoint (row 15994): `near`'s beside `far`'s,
    its ranking kept, and its saved state as it was written, never deleted or written again."""
    from etils import epath

    class Marked(Checkpoints):
        def save(self, step, *args, **kwargs):
            super().save(step, *args, **kwargs)
            if step == 2:
                self.wait()
                (epath.Path(self.path(2)) / "as-saved").write_text("")

    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                  checkpoints=Marked(str(tmp_path / "run"), keep=3))
    run.fit(dataset(train=Ending), steps=5, checkpoint_every=2, eval_every=None, log_every=1, best="far/loss",
            validation=two_suites())
    (kept,) = [checkpoint for checkpoint in Checkpoints(str(tmp_path / "run")).kept() if checkpoint.step == 2]
    assert kept.ranked_by == "far/loss" and {"near/loss", "far/loss"} <= set(kept.metrics), dict(kept.metrics)
    assert (epath.Path(Checkpoints(str(tmp_path / "run")).path(2)) / "as-saved").exists()


def test_a_published_ranking_keeps_its_step_past_the_latest(tmp_path):
    """Published scores keep an earlier winner restorable when a fresh writer saves a newer step."""
    class EndsLater(Training):
        def __next__(self):
            if self.index == 7:
                raise StopIteration
            return super().__next__()

    def fitted(train, every: int):
        return trainer(tmp_path / "run", keep=1).fit(
            dataset(train=train), steps=10, checkpoint_every=every, eval_every=None, log_every=1,
            restore_best=True, validation=two_suites())

    fitted(EndsLater, 7)
    restored = fitted(Training, 1)
    reader = Checkpoints(str(tmp_path / "run"))
    assert ([kept.step for kept in reader.kept()], reader.best, int(restored.step)) == ([7, 10], 7, 7)
    assert (tmp_path / "run" / "scores" / "7.json").exists()


def test_a_stream_ending_past_a_recovery_save_ranks_it_by_every_suites_published_scores(tmp_path):
    """A recovery save must land before a blocking read. When the stream ends, all suites score
    that save. Open and reopened readers agree on its ranking even after a refused overwrite,
    and a reader never applies or deletes scores for another generation."""
    import json
    import threading

    from etils import epath

    saved, waited, readers = threading.Event(), [], []

    class Watched(Checkpoints):
        def save(self, step, *args, **kwargs):
            super().save(step, *args, **kwargs)
            if step == 2:
                saved.set()
                self.wait()
                readers.append(Checkpoints(str(tmp_path / "run")))
                readers[0].kept()

    class Stalling(Training):
        def __next__(self):
            if self.index == 2:
                waited.append(saved.wait(timeout=30))
                raise StopIteration
            return super().__next__()

    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                  checkpoints=Watched(str(tmp_path / "run"), keep=3))
    restored = run.fit(dataset(train=Stalling), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
                       restore_best=True, validation=two_suites())
    assert (waited, int(restored.step), readers[0].best) == ([True], 2, 2)
    (kept,) = [checkpoint for checkpoint in Checkpoints(str(tmp_path / "run")).kept() if checkpoint.step == 2]
    assert kept.ranked_by == "near/loss", kept.ranked_by
    assert {"near/loss", "far/loss"} <= set(kept.metrics), dict(kept.metrics)
    assert run.checkpoints is not None
    with pytest.raises(ValueError):
        run.checkpoints.save(2, restored)
    reopened = Checkpoints(str(tmp_path / "run"))
    assert reopened.best == 2
    jax.tree.map(np.testing.assert_array_equal, reopened.variables(step="best")["params"],
                 restored.variables["params"])
    path = epath.Path(tmp_path / "run" / "scores" / "2.json")
    path.write_text(json.dumps({**json.loads(path.read_text()), "save": "another"}))
    assert (Checkpoints(str(tmp_path / "run")).best, path.exists()) == (None, True)


def test_a_runs_implicit_best_is_kept_as_its_model_alone_once_past_its_latest(tmp_path):
    """A run of no `best` policy ranks its saves by its validation loss and keeps its best step, once no
    longer among its latest, as its model alone (`kind="weights"`), as `restore_best` and an export read it:
    a resume reads the latest whole state, so `Keep(latest=1)` holds one optimizer state, not a second beside
    the best's."""
    from dew.checkpoints import Keep

    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                  checkpoints=Checkpoints(str(tmp_path / "run"), keep=Keep(latest=1)))
    # Its weight (0.2, 0.36, 0.488, 0.59, 0.67 at steps 1 to 5) is nearest validation's 0.5 at step 3.
    run.fit(dataset(train=Training), steps=5, checkpoint_every=1, eval_every=1, log_every=1,
            validation=two_suites())
    kept = sorted((record.step, record.kind) for record in Checkpoints(str(tmp_path / "run")).kept())
    assert kept == [(3, "weights"), (5, "state")], kept
    _check_unranked_opt_out_and_checkpoint_eval_cadence(tmp_path)


def _check_unranked_opt_out_and_checkpoint_eval_cadence(tmp_path) -> None:
    """Row 18907: `Keep(latest=1, ranked=False)` opts out of implicit ranked retention, `eval_every` beside
    `checkpoint_every` prevents periodic recovery saves from forcing extra evals, and
    `eval_every='checkpoint'` shares `run.checkpoint_due` cleanly (including `TrainerConfig`)."""
    from dew.checkpoints import Keep
    from dew.config import RunConfig

    unranked_dir = str(tmp_path / "unranked")
    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
            checkpoints=Checkpoints(unranked_dir, keep=Keep(latest=1, ranked=False))).fit(
        dataset(train=Training), steps=5, checkpoint_every=1, eval_every=1, log_every=1,
        validation=two_suites())
    unranked_kept = sorted((rec.step, rec.kind) for rec in Checkpoints(unranked_dir).kept())
    assert unranked_kept == [(5, "state")], unranked_kept

    # Separate `eval_every=4` beside `checkpoint_every=2` with `Best`: recovery save at step 2 skips eval.
    sep_tracker = RecordingTracker()
    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=sep_tracker,
            checkpoints=Checkpoints(str(tmp_path / "sep"), keep=Keep(latest=2))).fit(
        dataset(train=Training), steps=5, checkpoint_every=2, eval_every=4, log_every=1,
        validation=two_suites(), best=Best("near/loss", mode="min"))
    sep_steps = sorted({at for at, scalars in sep_tracker.scalars if "near/loss" in scalars})
    assert sep_steps == [4, 5], sep_steps

    # Rows 18907, 19190: `--trainer.eval-every checkpoint`, as the command line parses it, couples validation
    # to `run.checkpoint_due`; step lists (`steps:a,b`) cadence evaluations and checkpoints alike, a log's
    # recurring, and only an evaluation follows the checkpoints.
    def cadenced(arguments: list[str], directory: str, keep: Keep, best: Best | None) -> list[int]:
        trainer, data, tracker = RunConfig.cli(arguments).trainer, dataset(train=Training), RecordingTracker()
        Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
                checkpoints=Checkpoints(directory, keep=keep)).fit(
            data, steps=5, checkpoint_every=trainer.checkpoint_interval(data),
            eval_every=trainer.eval_interval(data), log_every=1, validation=two_suites(), best=best)
        return sorted({at for at, scalars in tracker.scalars if "near/loss" in scalars})

    tied_steps = cadenced(["--trainer.eval-every", "checkpoint", "--trainer.checkpoint-every", "2"],
                          str(tmp_path / "tied"), Keep(latest=2), Best("near/loss", mode="min"))
    assert tied_steps == [2, 4, 5], tied_steps
    listed = str(tmp_path / "listed")
    listed_steps = cadenced(["--trainer.eval-every", "steps:2,4", "--trainer.checkpoint-every", "steps:1,3"],
                            listed, Keep(latest=5, ranked=False), None)
    assert listed_steps == [2, 4, 5], listed_steps
    assert sorted(record.step for record in Checkpoints(listed).kept()) == [1, 3, 5]
    for bad in (["--trainer.log-every", "checkpoint"], ["--trainer.checkpoint-every", "checkpoint"],
                ["--trainer.log-every", "steps:2,4"]):
        with pytest.raises((SystemExit, ValueError)):
            RunConfig.cli(bad)
    with pytest.raises(ValueError):
        Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0)).fit(
            dataset(train=Training), steps=3, checkpoint_every=None, eval_every="checkpoint",
            log_every=1, validation=two_suites())
    # Timed `eval_every="checkpoint"` without `Checkpoints` consumes each timed tick once (advancing the
    # virtual checkpoint clock instead of re-evaluating every log step), and `Keep(ranked=False)` keeps
    # explicit `Best` winners while still rejecting `restore_best=True` with no explicit ranking.
    import datetime
    import time

    from dew.training import Observe

    clock_val = [100.0]

    def fake_clock() -> float:
        return clock_val[0]

    def tick_step(_st) -> int:
        clock_val[0] += 0.6
        return int(_st.step)

    timed_tracker = RecordingTracker()
    timed_ckpt = Checkpoints(str(tmp_path / "timed_eval"))
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(time, "perf_counter", fake_clock)
        Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=timed_tracker,
                checkpoints=timed_ckpt).fit(
            dataset(train=Training), steps=5, checkpoint_every=datetime.timedelta(seconds=1.0),
            eval_every="checkpoint", log_every=1, validation=two_suites(),
            observe=Observe(1, tick_step))
    timed_evals = sorted({at for at, scalars in timed_tracker.scalars if "near/loss" in scalars})
    assert 1 <= len(timed_evals) < 5, timed_evals
    with pytest.raises(ValueError):
        Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0)).fit(
            dataset(train=Training), steps=3, checkpoint_every=datetime.timedelta(seconds=1.0),
            eval_every="checkpoint", log_every=1, validation=two_suites())

    explicit_dir = tmp_path / "explicit_unranked"
    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
            checkpoints=Checkpoints(str(explicit_dir), keep=Keep(latest=1, ranked=False))).fit(
        dataset(train=Training), steps=3, checkpoint_every=1, eval_every=1, log_every=1,
        validation=two_suites(), best=Best("near/loss", mode="min"), restore_best=True)
    explicit_kept = Checkpoints(str(explicit_dir)).kept()
    assert any(entry.ranked_by == "near/loss" for entry in explicit_kept), explicit_kept

    with pytest.raises(ValueError):
        Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                checkpoints=Checkpoints(str(tmp_path / "bad_unranked"),
                                        keep=Keep(latest=1, ranked=False))).fit(
            dataset(train=Training), steps=3, checkpoint_every=1, eval_every=1, log_every=1,
            validation=two_suites(), restore_best=True)
    _check_mixed_cadence_unranked_and_timed_drift(tmp_path)


def _check_mixed_cadence_unranked_and_timed_drift(tmp_path) -> None:
    """Verify Train 2020 fix-forwards 19145 (mixed-cadence `Best` scoring), 19146 (unified
    `Keep(ranked=False)` across retention/candidates/best + legacy untagged), and 19147 (no timed-save
    clock drift after evaluation)."""
    _check_mixed_cadence_scoring(tmp_path)
    _check_unranked_keep(tmp_path)
    _check_timed_save_clock(tmp_path)


def _check_mixed_cadence_scoring(tmp_path) -> None:
    """Each policy is scored by the evaluations its own suites' cadences make, and by a save only where it
    ranks nothing before the end otherwise (rows 19145, 19330)."""
    from dew.checkpoints import Keep
    from dew.training.budget import Plateau
    from dew.training.cadence import AtSteps
    from dew.training.evaluation import EvalSuite

    # Rows 19145, 19330: each ranking's own suites decide whether a periodic save scores it. The uncadenced
    # `near`, which no evaluation of its own scores before the end, is scored at each save, a cadenced suite
    # beside it notwithstanding; the cadenced `far` ranks the steps its own cadence evaluates, its winner
    # saved there, and is evaluated at no save the other ranking scores.
    mixed_tracker = RecordingTracker()
    base = counted_suites({})
    mixed_suites = {"near": EvalSuite(base["near"], every=None),
                    "far": EvalSuite(base["far"], every=AtSteps((3,)))}
    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=mixed_tracker,
            checkpoints=Checkpoints(str(tmp_path / "mixed_cadence"), keep=Keep(latest=1))).fit(
        dataset(train=Training), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
        validation=mixed_suites, best=(Best("near/loss", mode="min"), Best("far/loss", mode="min")))
    evaluated = {split: sorted({at for at, sc in mixed_tracker.scalars if f"{split}/loss" in sc})
                 for split in mixed_suites}
    assert evaluated == {"near": [2, 4, 5], "far": [3, 5]}, evaluated
    # A save the training loss's ranking scores evaluates no suite, and a ranking in code over the suite
    # ranks only the steps whose evaluation scored it, never one reading its loss as missing.
    coded_tracker, read = RecordingTracker(), []

    def bucketed(scores) -> float:
        read.append(int(scores["near/loss"] * 100))
        return float(read[-1])

    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=coded_tracker,
            checkpoints=Checkpoints(str(tmp_path / "coded"), keep=Keep(latest=1))).fit(
        dataset(train=Training), steps=5, checkpoint_every=2, eval_every=3, log_every=1,
        validation={"near": two_suites()["near"]}, best=(Best("train/loss"), Best(bucketed, mode="min")))
    coded_evals = sorted({at for at, sc in coded_tracker.scalars if "near/loss" in sc})
    assert coded_evals == [3, 5] and read, (coded_evals, read)
    # At the evaluations its cadences make, a ranking in code ranks each step whose scores it reads: `near`'s
    # every second step, `far`'s every third beside it, the steps scoring `near` (2, 4 and the end's) each
    # ranked by its loss.
    near_reads: list[float] = []

    def near(scores) -> float:
        near_reads.append(scores["near/loss"])
        return near_reads[-1]

    cadenced = {"near": EvalSuite(base["near"], every=2), "far": EvalSuite(base["far"], every=3)}
    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
            checkpoints=Checkpoints(str(tmp_path / "cadenced_code"), keep=Keep(latest=1))).fit(
        dataset(train=Training), steps=5, checkpoint_every=None, eval_every=None, log_every=1,
        validation=cadenced, best=Best(near, mode="min"))
    assert sum(map(np.isfinite, near_reads)) >= 3, near_reads
    # A run validating nothing: a ranking in code reads its training reports alone, which each save's
    # evaluation carries, so it ranks every save as the training loss's ranking does.
    reported = str(tmp_path / "reported")
    Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
            checkpoints=Checkpoints(reported, keep=Keep(latest=5))).fit(
        dataset(train=Training), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
        best=(Best("train/loss"), Best(lambda scores: scores["train/loss"], mode="min")))
    coded_ranks = {kept.step for kept in Checkpoints(reported).kept() if "aggregate:1" in kept.rankings}
    assert {2, 4} <= coded_ranks, coded_ranks
    # A stop reading a cadenced suite counts the evaluations its cadence and the end make, none a save scored
    # for another policy asks: a flat loss stops nothing before the end.
    stopped = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                      checkpoints=Checkpoints(str(tmp_path / "stopped"), keep=Keep(latest=1))).fit(
        dataset(train=Training), steps=5, checkpoint_every=1, eval_every=None, log_every=1,
        validation={"near": EvalSuite(base["near"], every=3), "far": EvalSuite(base["far"], every=None)},
        best=Best(lambda scores: scores["near/loss"] + scores["far/loss"], mode="min"),
        stop=Plateau("loss", evals=1, min_delta=100.0, split="near"))
    assert int(stopped.step) == 5, int(stopped.step)


def _check_unranked_keep(tmp_path) -> None:
    from dew.checkpoints import Keep, Ranking

    # Row 19146: `Keep(ranked=False)` filters implicit and legacy untagged ranks consistently across
    # retention, `_candidates`, and `best`.
    unranked_dir = tmp_path / "legacy_unranked"
    with Checkpoints(str(unranked_dir), keep=Keep(latest=1, ranked=False)) as ck:
        ck.save(1, {"w": np.ones(2, np.float32)}, ranking=Ranking("train/loss", 0.5, implicit=True))
        ck.save(2, {"w": np.full(2, 2.0, np.float32)}, ranking=Ranking("train/loss", 1.0, implicit=True))
        ck.wait()
        assert ck._candidates([Ranking("train/loss", 0.1, implicit=True)]) == ()
        assert ck.best is None
        assert [entry.step for entry in ck.kept()] == [2]
    # Row 19331: reopened with an explicit ranking of the same metric, the implicit score step 2 recorded,
    # which retention and `best` ignore, sets no bar for a worse explicit score to clear.
    with Checkpoints(str(unranked_dir), keep=Keep(latest=1, ranked=False)) as ck:
        assert ck.would_keep(Ranking("train/loss", 3.0))


def _check_timed_save_clock(tmp_path) -> None:
    import datetime
    import time

    from dew.checkpoints import Keep
    from dew.training import Observe
    from dew.training.evaluation import Evaluation

    # Row 19147: timed `last_checkpoint` advances only on persistent save attempts, not after evaluation.

    clock_t = [0.0]
    timed_tracker = RecordingTracker()
    timed_ckpt = Checkpoints(str(tmp_path / "timed_no_drift"), keep=Keep(latest=5))

    def _step_tick(st):
        del st
        clock_t[0] += 0.6

    orig_run = Evaluation.run

    def _timed_run(cls, *args, **kwargs):
        out = orig_run(*args, **kwargs)
        if not kwargs.get("warm") and kwargs.get("split") == "near":
            clock_t[0] += 0.9
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(time, "perf_counter", lambda: clock_t[0])
        mp.setattr(Evaluation, "run", classmethod(_timed_run))
        Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), tracker=timed_tracker,
                checkpoints=timed_ckpt).fit(
            dataset(train=Training), steps=5, checkpoint_every=datetime.timedelta(seconds=1.0),
            eval_every="checkpoint", log_every=1, validation=two_suites(),
            observe=Observe(1, _step_tick))
    saved_steps = sorted(entry.step for entry in Checkpoints(str(tmp_path / "timed_no_drift")).kept())
    # Step 3 saves at t=1.2 (real midway eval advances t to 2.1); step 4 checks at t=2.7 -> 2.7-1.2 >= 1.0
    # saves (whereas resetting `last_checkpoint` after eval to 2.1 would see 2.7-2.1=0.6 < 1.0 and skip 4).
    assert saved_steps == [3, 4, 5], saved_steps


def test_a_step_a_stream_ends_past_is_kept_as_its_published_ranking_keeps_it(tmp_path):
    """A published ranking of the whole state protects it even when a cadence keeps only weights."""
    from dew.checkpoints import Keep

    keep = Keep(latest=0, every=2, weights_only=True)
    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                  checkpoints=Checkpoints(str(tmp_path / "run"), keep=keep))
    run.fit(dataset(train=Ending), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
            validation=two_suites(), best=Best("near/loss", mode="min"))
    (kept,) = Checkpoints(str(tmp_path / "run")).kept()
    assert (kept.step, kept.kind, kept.ranked_by) == (2, "state", "near/loss")


def test_a_reopened_run_keeps_every_winner_its_published_ranking_names(tmp_path):
    """Reopen the published ranking and keep its winners across the next save."""
    from dew.checkpoints import Keep, Ranking
    from dew.config import TrainerConfig

    directory = str(tmp_path / "run")
    def clocks(step):
        return {"committed_tokens": step * 12, "consumed_examples": step * 3,
                "consumed_committed": step * 2, "dispatched_microbatches": step * 4}

    with Checkpoints(directory, keep=Keep(latest=3)) as first:
        for step in (1, 2, 3):
            first.save(step, {"w": np.full(2, float(step), np.float32)}, control=clocks(step))
        for step, loss in ((1, 0.3), (2, 0.1), (3, 0.2)):
            first.scored(step, {"val/loss": loss}, [Ranking("val/loss", loss, top=2)],
                         {"best_loss": loss, "committed_tokens": 0, "consumed_examples": 1})
    keep = Keep(latest=1, where=lambda kept: kept.mode == "min" and kept.step == 1)
    with Checkpoints(directory, keep=keep) as second:
        assert second.control(2) == {**clocks(2), "best_loss": 0.1}
        second.save(4, {"w": np.full(2, 4.0, np.float32)})
        second.wait()
        assert [kept.step for kept in second.kept()] == [1, 2, 3, 4]
        np.testing.assert_array_equal(second.restore(step=1)[0]["w"], np.ones(2))
    config = TrainerConfig(checkpoint_dir=str(tmp_path))
    with config._reading("run") as prepared:
        assert prepared.selected.step == 4
    # The writer replaces this step while the reader is closed.
    (tmp_path / "run" / "4").rename(tmp_path / "old")
    with Checkpoints(directory) as other:
        other.save(4, {"w": np.full(2, -1.0, np.float32)})
    with pytest.raises(ValueError), config._reading("run", prepared):
        pytest.fail("reopened a replaced persistent step")



def test_a_step_list_falls_on_committed_updates_and_resumes_its_evaluations_exactly(tmp_path):
    """An explicit step list (`AtSteps`) of a run whose update adds up two batches lists committed updates:
    its evaluations fall at the batch each listed update commits at and at the run's end, never on a batch
    an update has not committed (row 19388: an evaluation after the first batch read the weights before any
    update), beside its periodic saves at their own cadence; and a run paused after its second update and
    resumed evaluates where the run straight through does and ends on its weights (row 19371)."""
    from dew.checkpoints import Keep
    from dew.telemetry.records import FitStarted
    from dew.training.budget import Pause
    from dew.training.cadence import AtSteps

    started: dict[str, object] = {}

    def run(directory: str, listed: tuple[int, ...] | AtSteps = (2, 3), accumulation=2, steps=8,
            checkpoint_every=4, data=None, **options):
        tracker = RecordingTracker()
        saves = Checkpoints(str(tmp_path / directory), keep=Keep(latest=5, ranked=False))
        state = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0), accumulation=accumulation,
                        tracker=tracker, checkpoints=saves).fit(
            dataset(train=Training) if data is None else data, steps=steps,
            eval_every=listed if isinstance(listed, AtSteps) else AtSteps(listed),
            checkpoint_every=checkpoint_every, log_every=2, validation=two_suites(), **options)
        started[directory] = next(value.cadences["eval_every"] for _, value in tracker.artifacts
                                  if isinstance(value, FitStarted))
        return state, sorted({at for at, scalars in tracker.scalars if "near/loss" in scalars})

    straight, evaluated = run("straight")
    assert evaluated == [4, 6, 8], evaluated
    assert sorted(record.step for record in Checkpoints(str(tmp_path / "straight")).kept()) == [4, 8]
    _, paused = run("resumed", stop=Pause(0.5))
    resumed, again = run("resumed", resume="require")
    assert (paused, again) == ([4], [6, 8]), (paused, again)
    assert int(resumed.step) == int(straight.step) == 8
    np.testing.assert_array_equal(np.asarray(resumed.variables["params"]["w"]),
                                  np.asarray(straight.variables["params"]["w"]))
    _, first = run("first", listed=(1,))
    assert first == [2, 8], first
    # A list an earlier Dew recorded (`steps:a,b`) falls on the run's steps, as it did; one written now names
    # its clock (`updates:a,b`), read back as the run wrote it (row 19461).
    from dew.training.cadence import parse_step_list

    legacy = AtSteps((2, 3), "steps")
    assert parse_step_list("steps:2,3") == legacy
    assert parse_step_list(AtSteps((2, 3)).literal) == AtSteps((2, 3))
    _, stepped = run("legacy", listed=legacy)
    assert stepped == [2, 3, 8], stepped
    # One an earlier Dew saved without its clock trains on neither until it is stated (row 19531).
    with pytest.raises(ValueError):
        run("unstated", listed=AtSteps((2, 3), None))
    # Its record names its clock (row 19485).
    assert (started["first"], started["legacy"]) == ({"updates": [1]}, {"steps": [2, 3]}), started
    # A run on the examples clock (over a chain it bounds) whose last update its batches end inside commits
    # that update shortened, at its last batch: a step list naming it saves there, no final save beside it
    # (row 19434).
    from dew.data import Memory
    from dew.data.pipeline import Pipeline

    count = 13 * BATCH
    columns = {"x": np.zeros((count, 3), np.float32), "y": np.zeros((count, 2), np.float32),
               "index": np.arange(count), "validation": np.zeros(count, bool)}
    run("short", listed=(2,), accumulation=4, steps=None, examples=5 * BATCH, checkpoint_every=AtSteps((2,)),
        checkpoint_final=False, data=Pipeline(Memory(columns)).read("streamed").batch(BATCH))
    assert [record.step for record in Checkpoints(str(tmp_path / "short")).kept()] == [5]
    # Extended from that save to thirteen batches, its third update commits a window past it, at batch 9,
    # where a step list naming it saves, and its fourth at the run's end (row 19676: the update clock's gate
    # read the third at batch 12, three windows from the run's start, and saved there).
    streamed = Pipeline(Memory(columns)).read("streamed").batch(BATCH)
    run("short", listed=(3,), accumulation=4, steps=None, examples=count, checkpoint_every=AtSteps((3,)),
        checkpoint_final=False, resume="require", data=streamed)
    assert [record.step for record in Checkpoints(str(tmp_path / "short")).kept()] == [5, 9]
