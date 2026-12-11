"""Evaluation ranks precisely the weights saved, with independent best trackers.

Restoring the ranked training state is Dew's lifecycle; Orbax oracles storage and selection.
"""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, dataset, val_batches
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


def logged(tracker: RecordingTracker, name: str) -> dict[int, float]:
    """Each step's logged value of `name`."""
    return {step: row[name] for step, row in tracker.scalars if name in row}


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
    """A cadence save its evaluation scores once it has landed (the save before its score) resumes with the
    stop rule's count as that evaluation left it, published with its scores, so a restart from it counts on
    where the run did (row 16173: it resumed with the count before that evaluation, and stopped later), from
    its persistent copy and from the local one written beside it, which a same-host restart reads first
    (16173's review: the local copy kept the count before the evaluation)."""
    from dew.training.budget import Plateau

    local = {"local_directory": str(tmp_path / "local"), "local_every": 2}
    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                  checkpoints=Checkpoints(str(tmp_path / "run"), keep=5, **local))
    run.fit(dataset(train=Training), steps=3, checkpoint_every=2, eval_every=2, log_every=1,
            stop=Plateau("loss", evals=5, split="near"), validation=two_suites())
    for saved in (Checkpoints(str(tmp_path / "run")), Checkpoints(str(tmp_path / "run"), **local)):
        control = saved.control(2)
        assert [held["step"] for name, held in control.items() if name.startswith("plateau:")] == [2], control


def test_a_pause_ranks_its_step_so_a_resume_restoring_the_best_restores_it(tmp_path):
    """A run pausing at a step its checkpoint cadence saves, restoring no best, ranks that checkpoint by the
    suite its run ranks by, its first suite's loss (rows 15980, 15993): fitted again with the same pause and
    `restore_best`, the run is already there and restores the paused step's model, where an unranked pause
    left it no best to read. The pause's checkpoint is written before the evaluation that scores it, which
    then loses no training where it fails: the step is on disk as the suite is read (a run lost its last
    steps to an evaluation that failed before its save)."""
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
    """A step whose ranking was published after its save (its stream ending past it) is kept for that ranking
    once newer steps pass it (row 15994): resumed to train on, keeping one latest step, the run keeps the
    earlier step its validation ranks best beside the latest, its published scores in place, as a fresh
    checkpointer saves on before reading the run's steps, and restores it."""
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
    """A run with no evaluation cadence of its own and `restore_best` whose stream runs out just past a step
    its checkpoint cadence saves (rows 15980, 15994):
    - writes that recovery save before it reads its next batch, where a read ahead of the save (for the
      stream's end) held the save behind a read that may never return;
    - publishes on it the scores of every suite its last step scored, ranks it by its first suite's loss and
      restores it;
    - a reader that read the step before the scores were published reads them once they are, the step its
      best, as for a reader opened after;
    - a save of the step again, which Orbax refuses, leaves its published scores as they were: reopened, the
      run's checkpoints rank the step by them and restore it as their best;
    - a reader neither applies nor removes scores published for another save of the step than its committed
      one: only the process writing the run's checkpoints drops them, so no reader removes what a newer
      save's publication wrote."""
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


def test_a_step_a_stream_ends_past_is_kept_as_its_published_ranking_keeps_it(tmp_path):
    """A step whose stream ends just past its cadence save, which a rule alone would keep the model of (every
    second step's weights), is kept whole by the ranking the scores published for it give (row 15994): held
    whole until the stream's end settles its scores, its retention decided again with them before any of it
    is cut."""
    from dew.checkpoints import Keep

    keep = Keep(latest=0, every=2, weights_only=True)
    run = Trainer(Overfit(), optax.sgd(0.1), key=jax.random.key(0),
                  checkpoints=Checkpoints(str(tmp_path / "run"), keep=keep))
    run.fit(dataset(train=Ending), steps=5, checkpoint_every=2, eval_every=None, log_every=1,
            validation=two_suites())
    (kept,) = Checkpoints(str(tmp_path / "run")).kept()
    assert (kept.step, kept.kind, kept.ranked_by) == (2, "state", "near/loss")


def test_a_reopened_run_keeps_every_winner_its_published_ranking_names(tmp_path):
    """A checkpointer reopened over a run whose ranking reached its steps only as published scores keeps
    as many of them as the ranking names (its `top`) as it saves on (row 15994): its limit and direction
    read from the published scores as from a save's own."""
    from dew.checkpoints import Keep, Ranking
    from dew.config import TrainerConfig

    directory = str(tmp_path / "run")
    first = Checkpoints(directory, keep=Keep(latest=3))
    def clocks(step):
        return {"committed_tokens": step * 12, "consumed_examples": step * 3,
                "consumed_committed": step * 2, "dispatched_microbatches": step * 4}
    for step in (1, 2, 3):
        first.save(step, {"w": np.full(2, float(step), np.float32)}, control=clocks(step))
    first.wait()
    for step, loss in ((1, 0.3), (2, 0.1), (3, 0.2)):
        first.scored(step, {"val/loss": loss}, [Ranking("val/loss", loss, top=2)],
                     {"best_loss": loss, "committed_tokens": 0, "consumed_examples": 1})
    first.close()
    second = Checkpoints(directory, keep=Keep(latest=1))
    assert second.control(2) == {**clocks(2), "best_loss": 0.1}
    second.save(4, {"w": np.full(2, 4.0, np.float32)})
    second.wait()
    assert [kept.step for kept in second.kept()] == [2, 3, 4]
    second.close()
    config = TrainerConfig(checkpoint_dir=str(tmp_path))
    with config._reading("run") as prepared:
        assert prepared.selected.step == 4
    # The writer replaces this step while the reader is closed.
    (tmp_path / "run" / "4").rename(tmp_path / "old")
    with Checkpoints(directory) as other:
        other.save(4, {"w": np.full(2, -1.0, np.float32)})
    with pytest.raises(ValueError), config._reading("run", prepared):
        pytest.fail("reopened a replaced persistent step")

