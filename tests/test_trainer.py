"""The general training loop on a two-output affine model, including resume and custom steps.

Local resume combines Dew's run and data-position policies; Orbax oracles the stored state.
"""

import collections
import dataclasses
import itertools
import os
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from threading import Barrier, current_thread

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, Features, Regression, dataset, raw_leaf, val_batches
from flax.core import freeze as frozen_dict
from recording import RecordingTracker
from reference_error import as_given, assert_as_exact, assert_fp32_reduction_bound
from token_support import write_token_corpus

from dew.data import presets
from dew.data.compile import compile
from dew.data.sources.tokens import TokenFiles
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.objectives.base import Aux, Objective
from dew.objectives.lm import LMObjective
from dew.optim import Muon, OptimConfig
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced


def make_trainer(tmp_path=None, objective=None, optimizer=None, keep=3, advanced=None, **kwargs):
    checkpoints = None if tmp_path is None else Checkpoints(str(tmp_path / "run"), keep=keep)
    return Trainer(
        Regression() if objective is None else objective,
        optax.sgd(0.1) if optimizer is None else optimizer,
        key=jax.random.key(0),
        advanced=dataclasses.replace(advanced or LOOSE, layout=LOOSE.layout),
        checkpoints=checkpoints,
        **kwargs,
    )


class TokenRegression(Regression):
    counts_tokens = True

    def scored_tokens(self, batch):
        return batch["index"] + 1


class PaddedTokenRegression(TokenRegression):
    """`TokenRegression` whose rows each hold four token positions (`row_tokens`, from the batch's shape),
    of which a row of step `k` scores `k + 1`."""

    def row_tokens(self, batch):
        return 4


def test_a_run_records_where_its_optimizers_split_sent_each_parameter():
    """A run whose optimizer splits by Muon's rule records, as it starts, where the split sent each
    parameter (`FitStarted.groups`, `dew.optim.muon_partition`): the regression's kernel to Muon, its bias
    to AdamW. A run of an optimizer it was handed built records none (row 2087)."""
    from dew.telemetry.records import FitStarted

    def started(optimizer):
        tracker = RecordingTracker()
        state = make_trainer(optimizer=optimizer, tracker=tracker).fit(dataset(), steps=1)
        (record,) = [value for _, value in tracker.artifacts if isinstance(value, FitStarted)]
        return record.groups, state.variables["params"]

    groups, params = started(OptimConfig(optimizer=Muon(), lr=1e-2))
    assert groups is not None
    # The affine map's kernel and bias, each by its own name.
    named = {path[-1].key: groups[jax.tree_util.keystr(path)]
             for path, _ in jax.tree_util.tree_leaves_with_path(params)}
    assert named.keys() == {"kernel", "bias"}
    assert named["kernel"] == "muon" and named["bias"].startswith("adamw")
    assert started(None)[0] is None


class Warming(Features):
    """Meet training step two inside the first validation compile, with no live weights."""

    barrier: Barrier | None = None

    def _validation_report(self, variables, batch, step, *, loss, evaluate):
        if self.barrier is not None:
            assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(variables))
            self.barrier.wait()
            self.barrier = None
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)


@pytest.mark.parametrize("saved", [False, True], ids=["unsaved", "saved"])
def test_a_run_whose_validation_cannot_compile_beside_training_compiles_it_at_its_first_evaluation(tmp_path,
                                                                                                    saved):
    """A run whose validation programs cannot compile beside its training (its kernels tuned, as a GPU's
    autotuned launches are; several processes or a profiler alike) holds no step for them, whether or not it
    saves a checkpoint before its first evaluation: its first result is followed by no validation compile in
    the step's place, no warming reported, and its first scheduled evaluation compiles and scores as any does
    (`Trainer._warmed`). An 8 x B300 run's step 1 waited on a live validation pass right after its first,
    which ran out of the memory NCCL's and the collectives' buffers had left outside XLA's pool; one that
    saved first waited a warm out once that checkpoint was persisted (row 17286)."""
    tracker = RecordingTracker()
    trainer = make_trainer(tmp_path if saved else None, tracker=tracker,
                           advanced=dataclasses.replace(LOOSE, tune_kernels=True))
    trainer.fit(dataset(val=val_batches(3)), steps=4, log_every=1, eval_every=3,
                checkpoint_every=1 if saved else None)
    names = {name for _, scalars in tracker.scalars for name in scalars}
    assert not {name for name in names if name.startswith("warm/") or name == "startup/warm_seconds"}, names
    assert any(name.startswith("val/") for name in names), sorted(names)


def test_a_preview_reading_its_batch_on_the_host_is_handed_each_evaluations_live_batch_alone():
    """An objective whose `preview` reads its batch's values on the host is called on each evaluation's live
    first batch alone: the evaluation's warm-up, which compiles its programs beside training over the
    batches' shapes, asks the shape-only hook (`Objective.preview_programs`), never the public `preview`,
    which crashed reading a shape's values and failed the warm (row 19796)."""
    read = []

    class HostPreview(Regression):
        def preview(self, params, batch, step, *, scored=None):
            values = np.asarray(batch["x"], np.float32)
            read.append(values.shape)
            return values

    tracker = RecordingTracker()
    trainer = make_trainer(objective=HostPreview(), tracker=tracker)
    trainer.fit(dataset(val=val_batches(3)), steps=4, log_every=1, eval_every=2, preview=True)
    assert not tracker.failed(), tracker.failed()
    first = np.asarray(next(Counting())["x"], np.float32)
    drawn = [(step, value) for step, value in tracker.artifacts if isinstance(value, np.ndarray)]
    assert {step for step, _ in drawn} == {2, 4} and read == [first.shape] * len(drawn), (drawn, read)
    assert all(np.array_equal(value, first) for _, value in drawn)


@pytest.mark.parametrize(("tuned", "short"), [(True, False), (True, True), (False, False)],
                         ids=["tuned", "tuned landing short", "warmed"])
def test_a_run_whose_validation_compiles_on_the_live_path_lands_its_step_first(tmp_path, tuned, short):
    """A run whose validation programs no warm compiled beside training (its kernels tuned) lands a whole
    save of its step before its first evaluation compiles them on the live path, though no checkpoint is due
    there, and a later evaluation of the suites it compiled at that rung compiles nothing: a failing compile
    then loses no training (row 17535: an 8 x B300 run's first evaluation ran out of memory with only its
    unsaved steps behind it). Where that save landed short of room (`Landing`), the evaluation is not run,
    and the next one lands its own first; every scheduled one scores. A run its warm compiled them for
    compiles none midway, its loop none at all. What had committed, and whether the loop compiled, is read as
    each validation program traces (`validation_loss`), not as each batch is scored: a scored step's save,
    landing as a later evaluation scores, would read as that evaluation's compile (row 17751). What each
    evaluation traces and compiles of them is heard while it scores its batches (`Compiles`): the first
    one's where no warm compiled them, a later one's nothing, a program's trace held or not (row 17777)."""
    from room_support import Landing

    from dew.telemetry.compiles import Compiles

    checkpoints = Landing(str(tmp_path / "run"), {2} if short else set(), keep=10)
    loop, tracker = current_thread(), RecordingTracker()
    traced: list[tuple[tuple[int, ...], bool]] = []

    heard, windows = Compiles("validated_loss"), {}

    class Landed(Regression):
        def validation_loss(self, variables, batch, step):
            traced.append((tuple(checkpoints.committed()), current_thread() is loop))
            return super().validation_loss(variables, batch, step)

        def _validation_report(self, variables, batch, step, *, loss, evaluate):
            # Each live evaluation's programs as it scores a batch, by the step it scores; a warm's apart.
            if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(variables)):
                return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)
            before = len(heard.programs)
            try:
                return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)
            finally:
                windows.setdefault(int(step.step), []).extend(each.kind for each in heard.programs[before:])

    trainer = Trainer(Landed(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=checkpoints,
                      tracker=tracker, advanced=dataclasses.replace(LOOSE, tune_kernels=tuned))
    with heard:
        trainer.fit(dataset(val=val_batches(3)), steps=5, eval_every=2, checkpoint_every=5)
    # The warm's and the midway evaluations' compiles; the final evaluation's follows the run's last save, 5.
    # Each scored step is saved after its evaluation as its keep's candidate, as any run's is.
    midway = [seen for seen in traced if 5 not in seen[0]]
    warmed = {committed for committed, looped in midway if not looped}
    assert ([committed for committed, looped in midway if looped], warmed) == (
        [(4,)] if short else [(2,)] if tuned else [], set() if tuned else {()}), traced
    assert sorted(step for step in windows if step < 5) == ([4] if short else [2, 4]), windows
    assert ("traced" in windows[4 if short else 2], short or not windows[4]) == (tuned, True), windows
    scored = {at for at, scalars in tracker.scalars if "val/loss" in scalars}
    assert scored & {2, 4} == ({4} if short else {2, 4}), scored


class RowMeanRegression(Regression):
    """`Regression` whose loss is a mean over the batch's real rows (`Objective.row_mean`), which adds across
    a batch's parts as across a step's microbatches."""

    def loss(self, variables, batch, step):
        errors = jnp.mean((self.model.apply(variables, batch["x"]) - batch["y"]) ** 2, axis=-1)
        return self.row_mean(errors, batch), Aux({"probe": jnp.asarray(1.0)})


class Microbatched(RowMeanRegression):
    """`RowMeanRegression` whose loss traces no batch of more than eight rows: a 16-row step's microbatch at
    `split=2`, as every validation program of its run must read too."""

    def loss(self, variables, batch, step):
        assert batch["x"].shape[0] <= 8, batch["x"].shape
        return super().loss(variables, batch, step)


def test_a_run_scores_its_validation_a_training_microbatch_at_a_time():
    """A run whose step reads its 16-row batch in two microbatches (`split=2`) scores each 16-row validation
    batch, and a last one of 12 rows, a microbatch at a time (`Evaluator.microbatch`), in the shape its step
    trains in: its objective traces no batch of more than eight rows; its loss is the whole pass's, every row
    once, as float64 reads it from the weights the pass scores (the step's average). An 8 x B300 run's
    validation read twice a microbatch's rows a device."""
    def validated():
        source = Counting(16)
        for _ in range(3):
            yield next(source)
        tail = next(source)
        yield {name: column[:12] for name, column in tail.items()}

    tracker = RecordingTracker()
    state = make_trainer(objective=Microbatched(), tracker=tracker, split=2).fit(
        dataset(train=lambda: Counting(16), val=validated, batch=16), steps=4, log_every=1, eval_every=2)
    (loss,) = [scalars["val/loss"] for at, scalars in tracker.scalars if at == 4 and "val/loss" in scalars]
    dense = {name: np.asarray(value, np.float64)
             for name, value in state.averaged["params"]["Dense_0"].items()}
    errors = np.concatenate([
        np.mean((np.asarray(batch["x"], np.float64) @ dense["kernel"] + dense["bias"]
                 - np.asarray(batch["y"], np.float64)) ** 2, axis=-1) for batch in validated()])
    assert errors.shape == (60,)
    assert_fp32_reduction_bound([loss], [float(np.mean(errors))], [float(np.mean(np.abs(errors)))],
                                terms=60 * 2)


class FailingOnce(Regression):
    """A regression whose first live validation batch fails as a device refusing a program would."""

    failed = False
    seconds = 0.0

    def _validation_report(self, variables, batch, step, *, loss, evaluate):
        if not self.failed and not any(isinstance(leaf, jax.ShapeDtypeStruct)
                                       for leaf in jax.tree.leaves(variables)):
            type(self).failed = True
            time.sleep(self.seconds)
            raise RuntimeError("CUDA_ERROR_INVALID_VALUE at a validation graph's build")
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)


class SlowlyFailing(FailingOnce):
    """`FailingOnce`, its failing batch failing seconds after it is read."""

    seconds = 5.0


def test_a_run_trains_past_a_midway_evaluation_that_fails_unscored():
    """A midway evaluation that fails (`Evaluator.midway`) ends no run: it trains on to its last step, the
    failed evaluation's step unscored and counted to the tracker (`evaluation/failures`), its failure and
    traceback handed to the tracker and to the run's end (`EvaluationFailed`, `FitEnded`: a preview's failure
    left a run with no preview saying nothing of why), a later one scored, and its seconds counted outside
    the run's steps (`goodput/step_fraction`, row 17013); with `evaluation_faults="raise"` the failure ends
    the run."""
    from dew.telemetry.records import FitEnded

    tracker = RecordingTracker()
    SlowlyFailing.failed = False
    began = time.perf_counter()
    state = make_trainer(objective=SlowlyFailing(), tracker=tracker).fit(
        dataset(val=val_batches(3)), steps=6, log_every=1, eval_every=2)
    wall = time.perf_counter() - began
    assert int(state.step) == 6
    failures = [(step, scalars["evaluation/failures"]) for step, scalars in tracker.scalars
                if "evaluation/failures" in scalars]
    scored = [step for step, scalars in tracker.scalars if "val/loss" in scalars]
    assert failures == [(2, 1.0)] and 2 not in scored and 4 in scored, (failures, scored)
    (failed,) = tracker.failed()
    (ended,) = [value for _, value in tracker.artifacts if isinstance(value, FitEnded)]
    assert failed.startswith("midway at 2: Traceback") and "CUDA_ERROR_INVALID_VALUE" in failed, failed
    assert [(each.phase, each.step, each.error) for each in ended.evaluations_failed] == [
        ("midway", 2, "RuntimeError: CUDA_ERROR_INVALID_VALUE at a validation graph's build")], ended
    # The steps' seconds (the fraction of a wall within the test's) hold none of the failed evaluation's.
    fraction = next(scalars["goodput/step_fraction"] for _, scalars in tracker.scalars
                    if "goodput/step_fraction" in scalars)
    assert fraction * wall < SlowlyFailing.seconds, (fraction, wall)
    FailingOnce.failed = False
    raising = dataclasses.replace(LOOSE, evaluation_faults="raise")
    strict = make_trainer(objective=FailingOnce(), advanced=raising)
    with pytest.raises(RuntimeError):
        strict.fit(dataset(val=val_batches(3)), steps=6, log_every=1, eval_every=2)


class Halted(BaseException):
    """A fatal stop of the run's own (as an interrupt is): no evaluation trains past it."""


def test_a_run_whose_validation_fails_and_is_halted_closing_its_read_stops_on_the_halt():
    """A run that goes on past a failed evaluation (`evaluation_faults="continue"`), whose validation the
    admission reads whole (its warm-up's batches, before the first step), and whose live scoring at its
    second step's evaluation then fails to read and is halted as its read closes (an interrupt at the close):
    the halt ends the run at that evaluation, the read's failure noted on it, and no update follows it, never
    a note on the recoverable failure the run trains past (`_close_source`, `Evaluator.survived`; rows 17339,
    17358; row 17462: the witness failed at the admission's second read, before any step, its trace empty)."""
    opened = itertools.count()
    unreadable = "a validation batch this run cannot read"

    class Halting(Counting):
        def __init__(self):
            super().__init__()
            # The admission's read the first opened; each later one live scoring's.
            self.live, self.failed = next(opened) > 0, False

        def __next__(self):
            if self.live:
                self.failed = True
                raise RuntimeError(unreadable)
            return super().__next__()

        def close(self) -> None:
            if self.failed:
                raise Halted

    tracker = RecordingTracker()
    with pytest.raises(Halted) as halted:
        make_trainer(tracker=tracker).fit(dataset(val=Halting), steps=4, log_every=1, eval_every=2)
    assert any(unreadable in note for note in getattr(halted.value, "__notes__", ()))
    logged = {step for step, _ in tracker.scalars}
    assert 1 in logged and max(logged) <= 2, tracker.scalars


class FailingWarm(Regression):
    """A regression whose validation programs fail to compile over shapes (a warm's), as a device refusing a
    program would, and score as any do over the live weights."""

    def _validation_report(self, variables, batch, step, *, loss, evaluate):
        if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(variables)):
            raise RuntimeError("CUDA_ERROR_INVALID_VALUE at a validation graph's build")
        return super()._validation_report(variables, batch, step, loss=loss, evaluate=evaluate)


def test_a_run_trains_past_a_validation_warm_that_fails_and_scores_its_evaluations():
    """A run whose validation warm beside training fails (`Evaluator.warmed`) ends no run: the failure is
    said where the run next waits for its evaluations, counted once to the tracker (`evaluation/failures`),
    and every evaluation then compiles its programs itself and scores."""
    tracker = RecordingTracker()
    state = make_trainer(objective=FailingWarm(), tracker=tracker).fit(
        dataset(val=val_batches(3)), steps=6, log_every=1, eval_every=2)
    assert int(state.step) == 6
    failures = [scalars["evaluation/failures"] for _, scalars in tracker.scalars
                if "evaluation/failures" in scalars]
    scored = [step for step, scalars in tracker.scalars if "val/loss" in scalars]
    assert failures == [1.0] and 2 in scored and 4 in scored, (failures, scored)


@pytest.mark.parametrize("cadence", [
    "persistent",
    "local",
    "local, at the run's last step",
    "local, before cooldown",
    "persistent, before cooldown",
])
def test_a_checkpoint_due_where_a_failed_validation_warm_ends_the_run_lands_first(tmp_path, cadence):
    """A run whose validation warm beside training fails, the failure ending it (`evaluation_faults="raise"`)
    where it next waits for its evaluations, at a step whose checkpoint falls due there, on its persistent
    cadence or its local one alone, midway, before a cooldown branch, or at its last step, its final save not
    asked for: the step's checkpoint lands before the failure ends the run, which loses none of its training,
    a local cadence's copy kept local (rows 17617, 17773, 17837)."""
    from dew.training import Cooldowns

    is_local = cadence.startswith("local")
    cooldown = cadence.endswith("cooldown")
    tiers = {"local_directory": str(tmp_path / "local"), "local_every": 2} if is_local else {}
    checkpoints = Checkpoints(str(tmp_path / "run"), **tiers)
    optimizer = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1) if cooldown else optax.sgd(0.1)
    trainer = Trainer(FailingWarm(), optimizer, key=jax.random.key(0), checkpoints=checkpoints,
                      advanced=dataclasses.replace(LOOSE, evaluation_faults="raise"))
    persistent = {} if is_local else {"checkpoint_every": 2}
    # The last step a stream of two batches ends on, its evaluation then the final one.
    last = cadence.endswith("step")
    train, ending = (val_batches(2), {"checkpoint_final": False}) if last else (Counting, {})
    extra = {"cooldowns": Cooldowns(at=(2,), length=2)} if cooldown else {}
    with pytest.raises(RuntimeError):
        trainer.fit(dataset(train=train, val=val_batches(3)), steps=6, log_every=1,
                    eval_every=4 if cooldown else 2, **ending, **persistent, **extra)
    local = [] if not tiers else sorted(int(held.name) for held in Path(checkpoints.local_path).iterdir()
                                        if held.name.isdigit())
    landed = (list(Checkpoints(str(tmp_path / "run")).committed()), local)
    assert landed == (([], [2]) if is_local else ([2], [])), landed
    if cooldown:
        # Resuming from the landed step-2 checkpoint must run the pending step-2 cooldown branch first and
        # only clear (never rewrite) its persisted marker on completion (rows 17837, 18747).
        tracker = RecordingTracker()
        writes: list[object] = []

        class RecordingCheckpoints(Checkpoints):
            def cooling(self, pending):
                writes.append(pending)
                return super().cooling(pending)

        resumed = Trainer(Regression(), optimizer, key=jax.random.key(0),
                          checkpoints=RecordingCheckpoints(str(tmp_path / "run"), **tiers), tracker=tracker,
                          advanced=LOOSE).fit(
            dataset(train=Counting, val=val_batches(3)), steps=6, log_every=1, eval_every=4,
            **persistent, **extra)
        assert int(resumed.step) == 6
        cooled = [step for step, scalars in tracker.scalars
                  if any(name.startswith("cooldown/") for name in scalars)]
        assert cooled == [2], tracker.scalars
        assert writes == [None], writes
        assert Checkpoints(str(tmp_path / "run")).cooldown(2) is None


def test_a_local_copy_before_a_live_compile_is_one_save_with_the_steps_persistent_one(tmp_path):
    """A run whose validation compiles on the live path (its kernels tuned) at a step its local cadence
    copies: the step's local copy lands first, then its persistent save whole before the evaluation, the two
    one save, so the late scores and the stopping state published for the persistent save are what a resume
    from the local copy reads (row 17772: the local copy was a save of its own, which read none of them)."""
    from dew.training import Plateau

    local = str(tmp_path / "local")
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0),
                      checkpoints=Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=2),
                      advanced=dataclasses.replace(LOOSE, tune_kernels=True))
    trainer.fit(dataset(val=val_batches(3)), steps=3, eval_every=2,
                stop=Plateau("loss", evals=10, split="val"))
    with Checkpoints(str(tmp_path / "run")) as persistent, Checkpoints(
            str(tmp_path / "run"), local_directory=local, local_every=2) as both:
        published, copied = persistent.control(2), both.control(2)
    assert "plateau:val/loss" in published and copied == published, (copied, published)


def test_a_best_step_its_local_cadence_copied_first_is_kept_as_its_policy_says_with_its_copy(tmp_path):
    """A run whose warm compiled its validation, its local cadence copying a step its evaluation then ranks
    best (`Best`, whose winners are kept as weights alone): the step's persistent save keeps its weights
    alone, as its policy says, one save with the local copy, under that copy's id, so a resume from the copy
    reads the late scores published for it (row 17772's review: a save of weights alone replaced the step's
    only resumable local copy, and then it was written whole against its policy)."""
    from dew.training import Best, Plateau

    local = str(tmp_path / "local")
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0),
                      checkpoints=Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=2),
                      advanced=LOOSE)
    trainer.fit(dataset(val=val_batches(3)), steps=3, eval_every=2, checkpoint_final=False,
                best=Best("val/loss", mode="min", weights_only=True),
                stop=Plateau("loss", evals=10, split="val"))
    with Checkpoints(str(tmp_path / "run")) as persistent, Checkpoints(
            str(tmp_path / "run"), local_directory=local, local_every=2) as both:
        kept = {record.step: record.kind for record in persistent.kept()}
        published, copied = persistent.control(2), both.control(2)
    assert (kept.get(2), "plateau:val/loss" in published, copied) == ("weights", True, published), (
        kept, copied, published)


def test_a_local_copy_before_a_live_compile_whose_persistent_save_lands_short_stands(tmp_path):
    """A run whose validation compiles on the live path (its kernels tuned) at a step its local cadence
    copies, whose persistent save for the evaluation lands short of room: the step's local copy, landed
    first, is not written again as that save's partner, a known-good copy replaced by one of a save that
    never landed (row 17772's review), and the evaluation is not run there."""
    from room_support import Landing

    copied: list[int] = []

    class Copying(Landing):
        def save_local(self, step, *args, **kwargs):
            copied.append(step)
            return super().save_local(step, *args, **kwargs)

    checkpoints = Copying(str(tmp_path / "run"), {2}, keep=10, local_directory=str(tmp_path / "local"),
                          local_every=2)
    tracker = RecordingTracker()
    Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=checkpoints, tracker=tracker,
            advanced=dataclasses.replace(LOOSE, tune_kernels=True)).fit(
        dataset(val=val_batches(3)), steps=3, eval_every=2, checkpoint_final=False)
    scored = {at for at, scalars in tracker.scalars if "val/loss" in scalars}
    assert (copied, 2 in scored, checkpoints.committed()) == ([2], False, []), (copied, scored,
                                                                               checkpoints.committed())


@pytest.mark.parametrize("short", ["as it is written", "as it lands"])
def test_a_last_step_whose_save_was_skipped_mid_run_lands_it_before_its_final_validation(tmp_path, short):
    """A run whose stream runs out at a step whose due checkpoint a full disk skipped while the stream read,
    as it was written or as it landed in flight, its final validation then failing (`evaluation_faults=
    "raise"`): the run's last save, its stream closed, waits for room and lands the step before that
    validation runs, which loses none of its training (row 17774's reviews: the save a step mid-run skipped
    was written again only after its final validation, and one landing short, submitted, never before it)."""
    from room_support import Landing, Quoted, nospace, scheduled

    class Failing(FailingOnce):
        failed = False

    directory = str(tmp_path / "run")
    checkpoints = (Quoted(directory, scheduled({2: 1}), nospace, keep=10) if short == "as it is written"
                   else Landing(directory, {2}, keep=10))
    with pytest.raises(RuntimeError):
        Trainer(Failing(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=checkpoints,
                advanced=dataclasses.replace(LOOSE, evaluation_faults="raise")).fit(
            dataset(train=val_batches(2), val=val_batches(3)), steps=6, checkpoint_every=2, eval_every=4)
    assert checkpoints.committed() == [2], checkpoints.committed()


def test_a_due_save_skipped_for_room_before_a_live_compile_is_not_written_again(tmp_path):
    """A run whose validation compiles on the live path (its kernels tuned) at a step whose due checkpoint a
    full disk skips (`faults="continue"`): the skipped save is not written again for the evaluation, which is
    not run there, the next one landing its own save first and scoring (row 17774: the live path wrote the
    skipped save at once again)."""
    from room_support import Quoted, nospace, scheduled

    checkpoints = Quoted(str(tmp_path / "run"), scheduled({2: 1}), nospace, keep=10)
    tracker = RecordingTracker()
    Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=checkpoints, tracker=tracker,
            advanced=dataclasses.replace(LOOSE, tune_kernels=True)).fit(
        dataset(val=val_batches(3)), steps=5, eval_every=2, checkpoint_every=2)
    scored = {at for at, scalars in tracker.scalars if "val/loss" in scalars}
    assert (checkpoints.refused, checkpoints.committed(), scored & {2, 4}) == ([2], [4, 5], {4}), (
        checkpoints.refused, checkpoints.committed(), scored)


def test_a_run_goes_on_past_a_cooldown_or_final_evaluation_that_fails(tmp_path):
    """A cooldown branch's evaluation or a run's final one that fails ends no run, as a midway one's does not
    (`Evaluator.survived`): past a failed cooldown evaluation the run trains on to its last step and scores
    it there; past a failed final one it ends at its last step unscored; each failure counted to the tracker
    (`evaluation/failures`) at its step. With `evaluation_faults="raise"` the final one's failure ends the
    run."""
    from dew.training import Cooldowns

    def outcome(tracker: RecordingTracker) -> tuple[list, list, list]:
        failures = [(step, scalars["evaluation/failures"]) for step, scalars in tracker.scalars
                    if "evaluation/failures" in scalars]
        cooled = [step for step, scalars in tracker.scalars
                  if any(name.startswith("cooldown/") for name in scalars)]
        scored = sorted({step for step, scalars in tracker.scalars if "val/loss" in scalars})
        return failures, cooled, scored

    tracker = RecordingTracker()
    FailingOnce.failed = False
    # A cooldown scales the rate its optimizer's state holds.
    rated = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)
    state = make_trainer(tmp_path, objective=FailingOnce(), optimizer=rated, tracker=tracker).fit(
        dataset(val=val_batches(3)), steps=4, log_every=1, eval_every=100,
        cooldowns=Cooldowns(at=(2,), length=2))
    assert int(state.step) == 4 and outcome(tracker) == ([(2, 1.0)], [], [4]), outcome(tracker)
    tracker = RecordingTracker()
    FailingOnce.failed = False
    state = make_trainer(objective=FailingOnce(), tracker=tracker).fit(dataset(val=val_batches(3)), steps=4,
                                                                       log_every=1, eval_every=100)
    assert int(state.step) == 4 and outcome(tracker) == ([(4, 1.0)], [], []), outcome(tracker)
    FailingOnce.failed = False
    raising = dataclasses.replace(LOOSE, evaluation_faults="raise")
    with pytest.raises(RuntimeError):
        make_trainer(objective=FailingOnce(), advanced=raising).fit(dataset(val=val_batches(3)), steps=4,
                                                                    log_every=1, eval_every=100)


def test_a_runs_start_reports_each_phase_it_took_once(monkeypatch, tmp_path):
    """Compare phase offsets with the first dispatch and with the first result before warming."""
    from affine_run import FEATURES

    from dew.inputs import Field, InputSpec
    from dew.training.observe import Observe

    together, first_pass = Barrier(2, timeout=60), iter([True])
    compile_step = Barrier(2, timeout=60)

    def train():
        together.wait()
        yield from Counting()

    def validate():
        if next(first_pass, False):
            together.wait()
        yield from val_batches(3)()

    monkeypatch.setenv("DEW_RUNG_RECORDS", str(tmp_path / "rungs"))
    tracker, objective = RecordingTracker(), Warming()
    objective.barrier = compile_step
    objective.inputs = InputSpec(Field("x", (FEATURES,)))
    trainer = make_trainer(objective=objective, tracker=tracker)
    trainer.fit(dataset(train=train, val=validate), steps=4, log_every=1, eval_every=3,
                observe=Observe(2, lambda state: compile_step.wait() if int(state.step) == 2 else None))
    reports = [{name.removeprefix("startup/"): value for name, value in scalars.items()
                if name.startswith("startup/")} for _, scalars in tracker.scalars]
    first = reports[0]
    assert not any(reports[1:-1]) and first["start_overlapped"] == 1
    assert first["admit_end_s"] <= first["dispatch_begin_s"]
    assert first["host_read_begin_s"] <= first["admit_end_s"] <= first["read_end_s"]
    assert first["dispatch_end_s"] <= first["wait_begin_s"] <= first["wait_end_s"]
    assert first["compiled_seconds"] >= max(first["built_seconds"], first["loaded_seconds"])
    elapsed = sum(first[phase + "_seconds"] for phase in (
        "data", "start", "initialize", "read", "check", "compile", "place", "dispatch", "admit",
        "wait", "other"))
    late = tracker.scalars[-1][1]
    assert first["wait_end_s"] <= elapsed <= late["warm/begin_s"]
    assert late["warm/end_s"] >= late["warm/begin_s"] and late["startup/warm_seconds"] > 0
    [record] = (tmp_path / "rungs").glob("*.json")
    saved = record.stat().st_mtime_ns
    quiet = RecordingTracker()
    make_trainer(objective=objective, tracker=quiet).fit(dataset(), steps=2, log_every=100)
    assert sum("startup/compile_seconds" in scalars for _, scalars in quiet.scalars) == 1
    assert record.stat().st_mtime_ns == saved


LOOSE = TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0))


@pytest.fixture
def held_lm():
    """Build independent trainers over the same initial arrays, in each source's container."""
    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=1,
                              mlp_features=16, max_seq_len=8)
    weights = jax.jit(LMObjective(model, seq_len=4).init)(jax.random.key(0))

    def build(container=dict, **settings):
        objective = LMObjective(model, seq_len=4, variables=container(weights), ema_decay=0.999)
        return Trainer(objective, optax.adam(1e-3), key=jax.random.key(0), advanced=LOOSE, **settings)

    return build


def test_native_frozen_variables_train_save_and_resume_as_plain_ones(tmp_path, held_lm):
    """Frozen and plain variables have the same placement and resumed training trajectory."""
    batch = {"text": jnp.tile(jnp.arange(1, 6, dtype=jnp.int32)[None], (jax.device_count(), 1))}

    def trained(container, name, steps):
        trainer = held_lm(container, checkpoints=Checkpoints(str(tmp_path / name)))
        state = trainer.place()[0]
        step = trainer.compile(state, batch)
        for _ in range(steps):
            state, *_ = step(state, batch)
        trainer.checkpoints.save(int(state.step), state)
        trainer.checkpoints.wait()
        return state

    def source(weights):
        return jax.tree.map(lambda leaf: leaf.astype(jnp.bfloat16), weights)

    shaped = held_lm(lambda weights: jax.eval_shape(source, weights))
    assert shaped.validate(batch).device_bytes == held_lm(source).validate(batch).device_bytes
    frozen = trained(frozen_dict, "frozen", 2)
    assert type(frozen.variables) is dict and type(frozen.variables["params"]) is dict
    assert_orbax_read(tmp_path / "frozen", frozen)
    resumed = trained(frozen_dict, "frozen", 2)
    plain = trained(dict, "plain", 4)
    assert int(resumed.step) == 4
    for got, want in zip(jax.tree.leaves((resumed.variables, resumed.opt_state)),
                         jax.tree.leaves((plain.variables, plain.opt_state)), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    regression = make_trainer(objective=Regression())
    supplied = regression.initial_state()
    assert int(regression.fit(dataset(), steps=1, state=supplied.replace(
        variables=frozen_dict(supplied.variables))).step) == 1


def assert_orbax_read(directory, state):
    """Restore both items with plain Orbax and decode the typed key and EMA bit for bit."""
    import orbax.checkpoint as ocp

    items = ("model", "resume")
    manager = ocp.CheckpointManager(str(directory), item_handlers={
        name: ocp.PyTreeCheckpointHandler() for name in items})
    read = manager.restore(manager.latest_step(), args=ocp.args.Composite(**{
        name: ocp.args.PyTreeRestore() for name in items}))
    tree = {name: value for item in items for name, value in dict(read[item]).items()}
    custom = manager.metadata(manager.latest_step()).custom_metadata
    manager.close()
    deltas = custom["deltas"]["ema"]
    assert int(tree["step"]) == int(state.step) == 2
    (impl,) = custom["keys"].values()
    key = jax.random.wrap_key_data(tree["key"], impl=impl)
    assert key.dtype == state.key.dtype
    np.testing.assert_array_equal(jax.random.key_data(key), jax.random.key_data(state.key))
    for got, want in zip(jax.tree.leaves(tree["variables"]), jax.tree.leaves(state.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    weights = {jax.tree_util.keystr(path): np.asarray(leaf)
               for path, leaf in jax.tree_util.tree_flatten_with_path(tree["variables"])[0]}
    averages = dict(jax.tree_util.tree_flatten_with_path(state.ema)[0])
    decoded = 0
    encoding = custom.get("delta_encoding", "xor")
    for path, stored in jax.tree_util.tree_flatten_with_path(tree["ema"])[0]:
        name, want = jax.tree_util.keystr(path), np.asarray(averages[path])
        if name in deltas:
            live = weights[name]
            width = live.dtype.itemsize
            unsigned = np.dtype(f"uint{8 * width}")
            planes = np.asarray(stored)
            bits = sum(planes[k].astype(unsigned) << unsigned.type(8 * k) for k in range(len(planes)))
            if encoding == "zigzag":
                sign = unsigned.type(1 << (8 * width - 1))
                ones = unsigned.type((1 << (8 * width)) - 1)
                lu = live.view(unsigned)
                ord_l = lu ^ np.where((lu & sign) != 0, ones, sign)
                diff = (bits >> unsigned.type(1)) ^ np.where((bits & unsigned.type(1)) != 0, ones,
                                                             unsigned.type(0))
                ord_a = ord_l + diff
                raw = ord_a ^ np.where((ord_a & sign) != 0, sign, ones)
            else:
                raw = live.view(unsigned) ^ bits
            stored, decoded = raw.view(live.dtype), decoded + 1
        np.testing.assert_array_equal(np.asarray(stored), want)
    assert decoded == len(deltas) > 0


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def a_cuda_lm_repeats_and_resumes_bit_exactly_with_deterministic_ops(tmp_path, dtype):
    """Repeated token IDs share embedding-gradient updates. CUDA's default
    scatter-add order is not repeatable; conftest enables deterministic ops
    before the backend opens. Check every state leaf, not just parameters.
    bf16 at the default precision runs the head that rounds its logits and
    their gradient to bf16, and resumes bit-exactly too."""
    from dew.data import Loading

    corpus = write_token_corpus(tmp_path / "tokens", np.tile(np.arange(8), 256), tokenizer="symbols",
                                vocab_size=8)
    data = compile(TokenFiles(corpus.train).pipe(presets.token_windows, seq_len=16, batch=8).read(
        "memory").loading(Loading(workers=0)))
    model = CausalTransformer(vocab_size=8, emb_features=16, num_layers=1,
                              num_heads=2, mlp_features=32, max_seq_len=32, dtype=dtype)
    objective = LMObjective(model, seq_len=16, ema_decay=None)

    def trainer(checkpoints=None):
        return Trainer(objective, optax.adamw(1e-3), key=jax.random.key(0),
                       checkpoints=checkpoints)

    baseline = trainer().fit(data, steps=3)
    repeated = trainer().fit(data, steps=3)
    split = trainer(Checkpoints(str(tmp_path / "checkpoints")))
    prefix = split.fit(data, steps=2, checkpoint_every=1)
    restarted = trainer(Checkpoints(str(tmp_path / "checkpoints")))
    restored, _, position = restarted.place()
    assert position is not None
    resumed = restarted.fit(data, steps=3, checkpoint_every=1)
    for actual, expected in ((restored, prefix), (repeated, baseline), (resumed, baseline)):
        assert jax.tree.structure(actual) == jax.tree.structure(expected)
        for left, right in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
            np.testing.assert_array_equal(np.asarray(raw_leaf(left)), np.asarray(raw_leaf(right)))


REPEATED_CONV_STEPS = """
import sys

import jax
import numpy as np
import optax

from dew._cache import enable_compilation_cache
from dew.diffusion import presets
from dew.inputs import Field, InputSpec
from dew.objectives.diffusion import DiffusionObjective
from dew.nn.backbones import SimpleDiT
from dew.sampling import Euler
from dew.training import Trainer

enable_compilation_cache(sys.argv[2])
model = SimpleDiT(patch_size=2, emb_features=64, num_layers=2, num_heads=2, mlp_ratio=2)
objective = DiffusionObjective(model, presets.Flow()(), InputSpec(Field("image", (16, 16, 3))), guidance=None,
                               solver=Euler(), steps=2, ema_decay=None)
trainer = Trainer(objective, optax.adam(1e-3), key=jax.random.key(0))
state = trainer.initial_state()
batch = {"image": np.random.default_rng(0).integers(0, 256, (32, 16, 16, 3)).astype(np.uint8)}
step = trainer.compile(state, batch)
for _ in range(2):
    state, *_ = step(state, batch)
leaves = jax.tree.leaves(jax.tree.map(lambda leaf: jax.random.key_data(leaf)
                                      if jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key)
                                      else leaf, state))
np.savez(sys.argv[1], *[np.asarray(leaf) for leaf in leaves])
"""


def a_conv_model_trains_to_the_bit_again_after_another_run_measured_kernels_into_its_cache(tmp_path):
    """XLA chooses a convolution's cuDNN algorithm and a GEMM's cuBLAS one per
    process, so only a second process shows whether it agrees. Two fresh
    processes train a DiT (a convolution embeds its patches) two Adam steps
    under the cuda lane's flags, with a run between them that measures its
    kernels, as XLA does by default, into their cache; every state leaf of
    the second agrees with the first's. JAX's executable cache is off, so
    each process compiles."""
    from lane_environment import REPEATABLE_GPU_FLAGS, without_flags

    root = Path(__file__).resolve().parents[1]
    # The lane's flags and the picks settings conftest and gpu-run named stay out of the three runs.
    named = (*(flag.split("=")[0] for flag in REPEATABLE_GPU_FLAGS),
             "--xla_gpu_per_fusion_autotune_cache_dir", "--xla_gpu_experimental_autotune_cache_mode")
    flags = without_flags(os.environ.get("XLA_FLAGS", ""), *named).split()
    environment = {**os.environ, "JAX_PLATFORMS": "cuda", "PYTHONPATH": str(root / "src"),
                   "JAX_ENABLE_COMPILATION_CACHE": "false"}
    lane = {**environment, "XLA_FLAGS": " ".join([*flags, *REPEATABLE_GPU_FLAGS])}
    measuring = {**environment, "XLA_FLAGS": " ".join(flags)}
    cache = tmp_path / "cache"

    def trained(name: str, env: dict[str, str]):
        out = tmp_path / f"{name}.npz"
        done = subprocess.run([sys.executable, "-c", REPEATED_CONV_STEPS, str(out), str(cache)], env=env,
                              capture_output=True, text=True, timeout=600)
        assert done.returncode == 0, done.stderr
        return np.load(out)

    first = trained("first", lane)
    trained("measuring", measuring)
    assert any((cache / "autotune").rglob("*.pb"))
    again = trained("again", lane)
    assert first.files == again.files
    for name in first.files:
        np.testing.assert_array_equal(first[name], again[name])


def local_trainer(tmp_path, advanced=None, **kwargs):
    return Trainer(
        Regression(), optax.sgd(0.1), key=jax.random.key(0),
        advanced=dataclasses.replace(advanced or LOOSE, layout=LOOSE.layout),
        checkpoints=Checkpoints(str(tmp_path / "run"), keep=4,
                                local_directory=str(tmp_path / "local"), local_every=2),
        **kwargs)


class Targeted(Objective):
    """A scalar `p` at 0 and the squared error of each row's `target`, the mean over its rows."""

    def fresh_variables(self, key, held):
        return {"params": {"p": jnp.zeros(())}}

    def loss(self, variables, batch, step):
        return jnp.square(batch["target"] - variables["params"]["p"]).mean(), Aux({})


class Counted(Objective):
    """A `stats` collection the loss advances by one every step."""

    ema = None

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.ones((2,))}, "stats": {"seen": jnp.zeros(())}}

    def loss(self, variables, batch, step):
        loss = jnp.sum(variables["params"]["w"] ** 2)
        return loss, Aux({}, variables={"stats": {"seen": variables["stats"]["seen"] + 1}})


def held_counts(mixed, stats=None, increment=0):
    """Exercise each mapping directly and nested in a sequence in the same mutable collection."""
    held = {}
    for kind in (dict, frozen_dict, collections.OrderedDict):
        name = kind.__name__
        make = kind if mixed else dict
        slots = (name, name + "_list", name + "_tuple")
        values = (jnp.zeros(()) if stats is None else jax.tree.leaves(stats[key])[0] + increment
                  for key in slots)
        direct, listed, paired = (make({"count": value}) for value in values)
        held.update(zip(slots, (direct, [listed], (paired,)), strict=True))
    return held


class Kinded(Counted):
    def __init__(self, entry):
        self.entry = entry

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.ones((2,))}, "stats": held_counts(self.entry == "init")}

    def loss(self, variables, batch, step):
        loss = jnp.sum(variables["params"]["w"] ** 2)
        stats = held_counts(self.entry == "write-back", variables["stats"], 1)
        return loss, Aux({}, variables={"stats": stats})


@pytest.mark.parametrize("entry", ["init", "supplied", "write-back"])
def test_a_tree_of_any_kind_of_mapping_is_held_as_dicts_where_it_enters(tmp_path, entry):
    """All three entry paths normalize mutable mappings, including those in lists and tuples."""
    objective = Kinded(entry)
    trainer = make_trainer(tmp_path, objective=objective, optimizer=optax.adamw(1e-2, weight_decay=1.0))
    supplied = None
    if entry == "supplied":
        initial = trainer.initial_state()
        stats = held_counts(mixed=True, stats=initial.variables["stats"])
        supplied = dataclasses.replace(initial, variables={**initial.variables, "stats": stats})
    state = trainer.fit(dataset(), steps=3, log_every=1, state=supplied)
    others = [node for node in jax.tree.leaves(
        state, is_leaf=lambda node: isinstance(node, Mapping) and type(node) is not dict)
        if isinstance(node, Mapping)]
    assert not others
    assert set(state.opt_state[0].mu) == {"w"}
    trainer.checkpoints.wait()
    restored, _ = trainer.checkpoints.restore()
    for variables in (state.variables, restored["variables"]):
        assert [float(x) for x in jax.tree.leaves(variables["stats"])] == [3.0] * 9


@jax.tree_util.register_pytree_node_class
class MomentumRecord(Mapping):
    """An optimizer's state that is a mapping of its own kind, read by attribute: its momentum."""

    def __init__(self, momentum):
        self.momentum = momentum

    def __getitem__(self, key):
        return {"momentum": self.momentum}[key]

    def __iter__(self):
        return iter(("momentum",))

    def __len__(self):
        return 1

    def tree_flatten(self):
        return (self.momentum,), None

    @classmethod
    def tree_unflatten(cls, aux, children):
        return cls(*children)


def recorded_momentum() -> optax.GradientTransformation:
    """Momentum kept in a `MomentumRecord`."""
    def init(params):
        return MomentumRecord(jax.tree.map(jnp.zeros_like, params))

    def update(updates, state, params=None):
        momentum = jax.tree.map(lambda held, gradient: 0.9 * held + gradient, state.momentum, updates)
        return jax.tree.map(lambda held: -1e-2 * held, momentum), MomentumRecord(momentum)

    return optax.GradientTransformation(init, update)


def test_a_supplied_state_keeps_an_optimizer_record_that_is_a_mapping_of_its_own_kind(tmp_path):
    """Only container mappings become dicts where a state enters: an optimizer's record that is a
    mapping of its own kind stays one, its fields read as its update reads them."""
    trainer = make_trainer(tmp_path, objective=Counted(), optimizer=recorded_momentum())
    state = trainer.fit(dataset(), steps=2, log_every=1, state=trainer.initial_state())
    assert int(state.step) == 2 and isinstance(state.opt_state, MomentumRecord)


def test_a_step_compiles_from_its_arrays_shapes_before_they_are_placed(held_lm):
    """Compile with abstract weights, optimizer and PRNG key, keeping window settings concrete."""
    trainer = held_lm()
    state, shardings, _ = trainer.place()

    def shape(leaf, sharding):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)

    abstract = dataclasses.replace(
        state, variables=jax.tree.map(shape, state.variables, shardings.variables),
        opt_state=jax.tree.map(shape, state.opt_state, shardings.opt_state),
        key=shape(state.key, shardings.key))

    compiled = trainer.compile(abstract, {"text": jax.ShapeDtypeStruct((8, 5), jnp.int32)})
    batch = {"text": jnp.zeros((8, 5), jnp.int32)}
    # The same step compiled from placed arrays of the same values: one program, so the step compiled
    # from shapes alone computes its loss and its update bit for bit as it does.
    placed, _, _ = trainer.place()
    concrete = trainer.compile(placed, batch)
    advanced, loss, _, finite, _, _ = jax.block_until_ready(compiled(state, batch))
    again, their_loss, _, _, _, _ = jax.block_until_ready(concrete(placed, batch))
    assert np.array_equal(np.asarray(loss), np.asarray(their_loss))
    assert all(np.array_equal(np.asarray(mine), np.asarray(theirs)) for mine, theirs in
               zip(jax.tree.leaves(advanced.variables), jax.tree.leaves(again.variables), strict=True))
    assert int(advanced.step) == 1 and bool(finite)

    # And its loss is the objective's own: the shape-compiled step against `scalar_loss` on drawn
    # batches from a state placed afresh (check 1), each step on a copy of the state it consumes.
    from dew.objectives.base import Step

    fresh, _, _ = trainer.place()
    key = Step(fresh.microstep, jax.random.fold_in(fresh.key, fresh.step), None)
    weights = jax.device_get(fresh.variables)

    def draw(seed):
        return weights, np.random.default_rng([0x5E9, seed]).integers(0, 32, (8, 5)).astype(np.int32)

    @as_given
    def stepped(variables, text):
        return compiled(jax.tree.map(jnp.copy, fresh), {"text": jnp.asarray(text)})[1]

    def objective(variables, text):
        return trainer.objective.scalar_loss(variables, {"text": text}, key)[0]

    assert_as_exact(stepped, objective, draw, "the shape-compiled step's loss", seeds=8)


def test_a_state_built_from_a_held_tree_steps_without_freeing_the_tree(held_lm):
    """Donation of an eager initial state must leave the source arrays live."""
    trainer = held_lm()
    trainer.device_mesh = MeshSpec().build(jax.devices()[:1])
    state = trainer.initial_state()
    batch = {"text": jnp.arange(1, 6, dtype=jnp.int32)[None]}
    stepped, *_ = trainer.compile(state, batch)(state, batch)
    jax.block_until_ready(stepped)
    assert not any(leaf.is_deleted() for leaf in jax.tree.leaves(trainer.objective.variables))


class PoisonedThird(Counting):
    """`Counting`'s batches, the third's features not finite: its loss and gradient are."""

    def __next__(self):
        batch = super().__next__()
        if batch["index"][0] == 2:
            batch = {**batch, "x": np.full_like(batch["x"], np.nan)}
        return batch


def test_a_subclasss_own_initializer_starts_the_state_a_run_places():
    """An LM objective whose subclass states its own initializer (`Objective.initializer`, which
    `Trainer.initial_state` reads) starts the state a run places (`Trainer.place`; row 19831: the run's start
    rebuilt the base's initializer over the objective's held tree)."""
    from dew.objectives.drawn import bound_draw

    class Zeroed(LMObjective):
        @property
        def initializer(self):
            return bound_draw(self, type(self).zeroed)

        def zeroed(self, key, variables=None):
            return jax.tree.map(jnp.zeros_like, self._drawn(key, variables))

    model = CausalTransformer(vocab_size=32, emb_features=8, num_layers=1, num_heads=1, mlp_features=16,
                              max_seq_len=8)
    trainer = Trainer(Zeroed(model, 8, ema_decay=None), optax.sgd(0.1), key=jax.random.key(0))
    started = trainer.initial_state()
    placed = trainer.place()[0]
    for state in (started, placed):
        assert not any(np.any(np.asarray(leaf)) for leaf in jax.tree.leaves(state.variables["params"]))
