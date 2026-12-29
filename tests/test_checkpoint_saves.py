"""What a checkpoint's save writes of the arrays a run's devices hold: an array its replicas each hold
whole, written by one of them below `REPLICA_SLICE_BYTES` a replica; and a key of any implementation,
whose stored data a restore types as the key it was (row 3512); and a state the save refuses only where
its numbers are not finite, never for an optimizer's control values."""

import dataclasses
import itertools
import json
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, Regression, dataset, val_batches
from test_trainer import PoisonedThird, local_trainer, make_trainer

from dew.checkpoints import Checkpoints, Ranking
from dew.data.dataset import DataPartition
from dew.training import DiLoCo, MeshSpec, TrainerAdvanced


@pytest.mark.parametrize(("nested", "scaled"), [(False, False), (False, True), (True, False)],
                         ids=["unscaled", "scaled", "nested"])
def test_an_optimizer_given_an_infinite_bound_trains_and_saves(tmp_path, nested, scaled):
    """An optimizer handed a hyperparameter of infinity, a clip's bound injected beside its state
    (`optax.inject_hyperparams`), trains finite values and saves them: the bound is a control value no step's
    gradient writes, which neither a step's acceptance under a loss scale nor a save's refusal reads as a
    non-finite state (the base review of 2026-11-15: such a run crashed at its first save, and under a loss
    scale every step was rejected). So at any depth (`nested`): a bound injected inside an injected rate's
    chain, which was read as a state that is not finite, its first save refusing it."""
    def chained(learning_rate):
        return optax.chain(optax.inject_hyperparams(optax.clip_by_global_norm)(max_norm=math.inf),
                           optax.sgd(learning_rate))

    unbounded = (optax.inject_hyperparams(chained)(learning_rate=0.1) if nested else
                 optax.chain(optax.inject_hyperparams(optax.clip)(max_delta=math.inf), optax.sgd(0.1)))
    state = make_trainer(tmp_path, optimizer=unbounded, advanced=TrainerAdvanced(dynamic_scale=scaled)).fit(
        dataset(), steps=3, log_every=100, checkpoint_every=1)
    assert int(state.updates) == 3
    assert Checkpoints(str(tmp_path / "run")).latest == 3


@pytest.mark.parametrize("tier", ["persistent", "local",
                                  pytest.param("diloco", marks=pytest.mark.mesh(devices=2))])
def test_a_run_that_meets_a_non_finite_state_keeps_its_good_checkpoints(tmp_path, tier):
    """A save that meets a state holding a non-finite value writes nothing and rotates nothing out, on either
    tier: the run stops there, and the checkpoint a resume finds is the last finite one, its parameters
    finite (row 6699). A run with no loss scale whose third batch is not finite, checkpointed every step
    and keeping two (`persistent`), saved its non-finite parameters at steps 3 and 4 and rotated its good
    checkpoints out; one that writes a local copy every second step and a persistent one every tenth
    (`local`) wrote its step-4 local copy unchecked, and a resume restored it (train 901's review, F1); a
    DiLoCo run's replicas' inner copies, which its next meeting averages into the outer model, saved
    unchecked between meetings (`diloco`, train 904's review, F3)."""
    def trainer():
        if tier == "diloco":
            # Two replicas meeting every fourth step: the third batch poisons their inner copies mid-period.
            return make_trainer(tmp_path, keep=2, mesh=MeshSpec(diloco=2).build(jax.devices()[:2]),
                                advanced=TrainerAdvanced(diloco=DiLoCo(every=4, rate=0.7, momentum=0.9)))
        return make_trainer(tmp_path, keep=2) if tier == "persistent" else local_trainer(tmp_path)

    with pytest.raises(RuntimeError):
        trainer().fit(dataset(PoisonedThird), steps=5, log_every=100,
                      checkpoint_every=10 if tier == "local" else 1)
    resumed = trainer()
    assert resumed.checkpoints.latest == 2
    restored, *_ = resumed.checkpoints.restore(resumed.initial_state())
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(restored.variables))
    # A direct save of a non-finite state, on either tier, is refused at the writer before anything is
    # written or rotated: the latest step stays the finite one (row 9021: it wrote, and a local save
    # deleted the finite step it replaced).
    poisoned = jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan), restored.variables)
    with pytest.raises(RuntimeError):
        resumed.checkpoints.save(3, dataclasses.replace(restored, variables=poisoned), None)
    if tier == "local":
        with pytest.raises(RuntimeError):
            resumed.checkpoints.save_local(3, dataclasses.replace(restored, variables=poisoned), None)
    # A ranked weights-only save (a best's) whose optimizer state, which it does not write, holds a
    # non-finite value is refused alike: the writer checks the state whole before it selects the model it
    # writes (`stored_fields`), as training.md's checkpoints and resume state.
    moments = jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan)
                           if jnp.issubdtype(leaf.dtype, jnp.inexact) else leaf,
                           optax.adam(0.1).init(restored.variables))
    with pytest.raises(RuntimeError):
        resumed.checkpoints.save(3, dataclasses.replace(restored, opt_state=moments), None, weights_only=True,
                                 ranking=Ranking("train/loss", 0.0, weights_only=True))
    resumed.checkpoints.wait()
    assert resumed.checkpoints.latest == 2
    if tier == "local":
        from pathlib import Path

        header = Path(resumed.checkpoints.local_path) / "2" / "_CHECKPOINT_METADATA"
        header.unlink()
        with pytest.raises(ValueError):
            resumed.checkpoints.control(2)


class Overflowing(Counting):
    """`Counting` whose first batch overflows a float32 loss: a microbatch a dynamic loss scale rejects."""

    def __next__(self):
        batch = super().__next__()
        return {**batch, "x": batch["x"] * 1e30} if batch["index"][0] == 0 else batch


def test_a_run_resumed_from_its_local_copy_alone_saves_its_end_persistently(tmp_path):
    """A run resumed from a step its local tier alone holds (a local copy every second step, a persistent one
    every tenth), whose data then ends at once, saves that step to the persistent store as it ends, one save
    with its local copy, under that copy's id: a local copy is its host's disk's, which a replaced host loses,
    and the run read the step it resumed as saved there, writing nothing; and the scores its end's
    validation publishes for the persistent save (a plateau's count) are the local copy's too, so a resume
    continues alike with its disk or without it. A state handed to a run whose data ends at once promotes
    none of its directory's steps, and its local copy stays."""
    from dew.training.budget import Plateau

    class Two(Counting):
        def __next__(self):
            if self.index == 2:
                raise StopIteration
            return super().__next__()

    first = local_trainer(tmp_path)
    first.fit(dataset(), steps=2, log_every=100, checkpoint_every=10, checkpoint_final=False)
    assert first.checkpoints.latest == 2 and first.checkpoints.committed() == []
    handed = local_trainer(tmp_path)
    handed.fit(dataset(lambda: iter(())), state=handed.initial_state(), steps=4, log_every=100)
    assert handed.checkpoints.latest == 2 and handed.checkpoints.committed() == []
    local_trainer(tmp_path).fit(dataset(Two, val_batches()), steps=4, log_every=100, checkpoint_every=10,
                                eval_every=10, stop=Plateau("val/loss", evals=1))
    durable = Checkpoints(str(tmp_path / "run"))
    assert durable.committed() == [2]
    assert local_trainer(tmp_path).checkpoints.control(2) == durable.control(2)


@pytest.mark.parametrize(("steps", "overflowing", "noticed", "branched"), [(6, True, 4, 4), (3, False, 3, 2)],
                         ids=["inside an update", "inside the run's last update"])
def test_a_cooldown_asked_inside_an_update_runs_where_it_commits_and_again_where_a_preemption_cut_it(
        tmp_path, monkeypatch, steps, overflowing, noticed, branched):
    """A run whose updates pool two steps under a dynamic loss scale. Its first step `overflowing`, the update
    holding the overflow closes at step 2 all the same, with its second step's microbatch
    (`Accumulation.spanned`), and a cooldown asked at step 3, inside an update, runs at the step that commits
    it (4). Where the run's last update holds the cooldown, it runs at the step the run ends on, its last
    commit (2). A preemption inside the branch (the notice's `noticed`th check) saves that step, the branch
    pending there; its resume runs the branch from it once, scored there as the run nobody stopped scores
    it, and the run lands where that one does."""
    import signal

    from recording import RecordingTracker

    import dew.training.trainer as fitting
    from dew.training import Cooldowns
    from dew.training.runtime import Preempted, PreemptionNotice

    class Live(Regression):
        # Scored on the parameters it trains, which a branch's batches move, with no average beside them.
        def __init__(self):
            super().__init__()
            self.ema = None

    asked = [0]

    class Noticed(PreemptionNotice):
        def reached(self) -> bool:
            # Each step's check but the last's, then the branch's after its first step.
            asked[0] += 1
            if asked[0] == noticed:
                signal.raise_signal(signal.SIGTERM)
            return super().reached()

    def run(name: str, tracker: RecordingTracker):
        # A cooldown scales the rate its optimizer's state holds.
        rated = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)
        trainer = make_trainer(tmp_path / name, objective=Live(), optimizer=rated, accumulation=2,
                               tracker=tracker, advanced=TrainerAdvanced(dynamic_scale=True))
        return trainer.fit(dataset(Overflowing if overflowing else Counting, val_batches()), steps=steps,
                           log_every=100, checkpoint_every=1, eval_every=100,
                           cooldowns=Cooldowns(at=(3,), length=2))

    def cooled(tracker: RecordingTracker):
        # The branch's scores (`cooldown/<split>/<name>`) by the step they are logged at.
        scored = [(step, {name: float(score) for name, score in scalars.items()
                          if name.startswith("cooldown/")}) for step, scalars in tracker.scalars]
        return [(step, scores) for step, scores in scored if scores]

    whole_tracker, resumed_tracker = RecordingTracker(), RecordingTracker()
    whole = run("whole", whole_tracker)
    with monkeypatch.context() as patched, pytest.raises(Preempted):
        patched.setattr(fitting, "PreemptionNotice", Noticed)
        run("cut", RecordingTracker())
    cut = Checkpoints(str(tmp_path / "cut" / "run"))
    assert cut.latest == branched and cut.cooldown(branched) is not None
    resumed = run("cut", resumed_tracker)
    assert [step for step, _ in cooled(whole_tracker)] == [branched]
    assert cooled(resumed_tracker) == cooled(whole_tracker), (cooled(resumed_tracker), cooled(whole_tracker))
    jax.tree.map(np.testing.assert_array_equal, resumed.variables, whole.variables)


def test_a_run_that_rolls_back_past_a_batch_it_read_ahead_saves_where_that_batch_begins(tmp_path):
    """Two steps to an update over a stream of eight batches, which may run out, scored every update and saved
    where it ends: at step 2 the run reads its third batch ahead to learn whether the stream ends there
    (`FitRun.ends_here`). Stopped at step 3, inside its next update, it ends and saves at step 2 with the
    cursor that batch carried read ahead (`FitRun.ahead`), before it, so a longer run resumes to the
    parameters of the run nobody stopped."""

    class Eight(Counting):
        def __next__(self):
            if self.index == 8:
                raise StopIteration
            return super().__next__()

    def fit(name: str, steps: int):
        return make_trainer(tmp_path / name, accumulation=2).fit(
            dataset(Eight, val_batches()), steps=steps, log_every=100, checkpoint_every=None, eval_every=2)

    whole = fit("whole", 4)
    assert int(fit("stopped", 3).step) == Checkpoints(str(tmp_path / "stopped" / "run")).latest == 2
    resumed = fit("stopped", 4)
    jax.tree.map(np.testing.assert_array_equal, resumed.variables["params"], whole.variables["params"])


# The split a run of (a stated split, steps an update) steps a handed state at, where it reads its window: its
# own, or the handed state's where it leaves it "auto" (a run of two steps an update at split 2 handed it).
HANDED_SPLITS = {(1, 2): 1, (2, 2): 2, ("auto", 2): 2, ("auto", 1): 4}


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("grouped, split, accumulation, taken", [
    *(pytest.param(grouped, split, accumulation, "saving",
                   id=f"{'DiLoCo' if grouped else 'plain'}, split {split}, {accumulation} steps an update")
      for grouped, split, accumulation in itertools.product((False, True), (1, 2, "auto"), (2, 1, 3))),
    pytest.param(False, "auto", 1, "saving nothing", id="one step an update, saving nothing"),
    pytest.param(False, 1, 2, "after an overflow", id="two steps an update, after an overflow")])
def test_a_run_at_its_cap_rolls_back_a_handed_update_whatever_it_accumulates(tmp_path, grouped, split,
                                                                             accumulation, taken):
    """A state a run of two steps an update returned one step into one, handed to a run at its cap already:
    the run reads its window as a resume reads a checkpoint's (`_windows.resumed_stepping`), before anything
    is written. Where it reads it (`HANDED_SPLITS`: the handed split inherited where the run's is "auto"), it
    rolls back to the weights the handed update's start left, admitted by the state's own window
    (`FitRun.window_handed`), its count of accepted microbatches kept (one where the update before closed
    shortened, its first microbatch overflowing); its final checkpoint resumes in its own trainer an update
    on, and saving nothing, over a stream that fails as it opens, it never opens it (`dew._position.Unread`).
    A window it cannot read, or a part-filled one of another split than it states, is refused, as a resume
    or a step refuses it, and nothing is saved."""

    class Closed(Counting):
        def __init__(self):
            raise AssertionError("a run that reads no batch and saves nothing opened its stream")

    # Two devices, each reading half of a split's rows.
    made = {"accumulation": accumulation, "split": split,
            "mesh": (MeshSpec(diloco=2) if grouped else MeshSpec()).build(jax.devices()[:2])}
    if grouped:
        made |= {"advanced": TrainerAdvanced(diloco=DiLoCo(every=2))}
    if taken == "after an overflow":
        made |= {"advanced": TrainerAdvanced(dynamic_scale=True)}
    handing = 2 if split == "auto" else split
    handed = make_trainer(**made | {"accumulation": 2, "split": handing}).fit(
        dataset(Overflowing if taken == "after an overflow" else Counting), steps=3, log_every=100)
    saving = taken != "saving nothing"
    receiving = make_trainer(tmp_path, **made)
    if (split, accumulation) not in HANDED_SPLITS:
        with pytest.raises(ValueError):
            receiving.fit(dataset(), steps=3, log_every=100, state=handed, checkpoint_final=True)
        assert Checkpoints(str(tmp_path / "run")).latest is None
        return
    weights = jax.device_get(handed.variables["params"])
    accepted = 1 if taken == "after an overflow" else 2 * handing
    ended = receiving.fit(dataset(Counting if saving else Closed), steps=3, log_every=100, state=handed,
                          checkpoint_final=saving)
    assert (int(ended.step), int(ended.microstep)) == (2, accepted)
    jax.tree.map(np.testing.assert_array_equal, ended.variables["params"], weights)
    if saving:
        assert Checkpoints(str(tmp_path / "run")).latest == 2
        resumed = make_trainer(tmp_path, **made).fit(dataset(), steps=2 + accumulation, log_every=100)
        assert (int(resumed.step), int(resumed.microstep)) == (
            2 + accumulation, accepted + accumulation * HANDED_SPLITS[split, accumulation])


@pytest.mark.parametrize("held", [
    "a window", pytest.param("DiLoCo's windows", marks=pytest.mark.mesh(devices=2)), "the optimizer"])
def test_a_save_lands_where_an_update_commits_and_a_run_resumes_as_one_never_stopped(tmp_path, held):
    """Runs whose updates pool two steps: in a window, in each DiLoCo group's, or in the optimizer's own state
    (`optax.MultiSteps`). A save asked inside an update lands at the step that commits it, once however many
    of its steps asked. A run whose steps or data end inside one ends at the last step that committed, its
    window's microbatches let go and its state and data position that step's; an input the optimizer holds is
    its own state's, saved whole where the run ends. A longer run reads on and lands, saved and resumed twice
    over, bit for bit where one never stopped does; no save holds a window."""
    class Three(Counting):
        def __next__(self):
            if self.index == 3:
                raise StopIteration
            return super().__next__()

    holding = held == "the optimizer"
    made = {"optimizer": optax.MultiSteps(optax.sgd(0.1), 2).gradient_transformation()} if holding else {
        "accumulation": 2}
    if held == "DiLoCo's windows":
        made |= {"mesh": MeshSpec(diloco=2).build(jax.devices()[:2]),
                 "advanced": TrainerAdvanced(diloco=DiLoCo(every=2))}
    ended, continued = (3, 5) if holding else (2, 4)

    def run(name: str, steps: int, data=Counting, every: int = 1):
        trainer = make_trainer(tmp_path / name, **made)
        return trainer.fit(dataset(data), steps=steps, log_every=100, checkpoint_every=every)

    def saved(name: str) -> Checkpoints:
        return Checkpoints(str(tmp_path / name / "run"))

    whole = run("whole", 8)
    run("asked at three", 5, every=3)
    assert saved("asked at three").committed() == ([4, 5] if holding else [4])
    for name, stopped in (("steps", lambda: run("steps", 3)), ("data", lambda: run("data", 8, Three))):
        assert int(stopped().step) == saved(name).latest == ended
        assert saved(name).stored(ended)["accumulation"] is None
        run(name, 5)
        assert saved(name).latest == continued
        resumed = run(name, 8)
        for field in ("variables", "opt_state"):
            jax.tree.map(np.testing.assert_array_equal, getattr(resumed, field), getattr(whole, field))


@pytest.mark.parametrize("stop", [4, 5], ids=["at its cap already", "a step on"])
def test_a_run_handed_a_state_inside_an_update_ends_at_that_updates_start_and_resumes_there(tmp_path, stop):
    """A state a run without checkpoints returned one step into an update of three (its fourth step), handed
    to a run with checkpoints that stops inside that same update, at its cap already (opening no stream) or a
    step on: the window began in the run that made the state, whose data this one never read, so the run ends
    and saves at the window's start (`FitRun.window_handed`, as the fit admits it), its weights the last
    update's and its data where its own stream starts, which the save at its cap reads, opening the stream
    only then. A longer run resumes there and reads that stream from its first batch, as a run handed the
    saved state does."""
    handed = make_trainer(accumulation=3).fit(dataset(), steps=4, log_every=100)
    # Read before the fit it is handed to donates it.
    weights = jax.device_get(handed.variables["params"])
    ended = make_trainer(tmp_path, accumulation=3).fit(dataset(), steps=stop, log_every=100, state=handed)
    assert int(ended.step) == Checkpoints(str(tmp_path / "run")).latest == 3
    jax.tree.map(np.testing.assert_array_equal, ended.variables["params"], weights)
    resumed = make_trainer(tmp_path, accumulation=3).fit(dataset(), steps=6, log_every=100)
    again = make_trainer(accumulation=3).fit(dataset(), steps=6, log_every=100, state=ended)
    assert int(resumed.step) == int(again.step) == 6
    jax.tree.map(np.testing.assert_array_equal, resumed.variables["params"], again.variables["params"])


@pytest.mark.parametrize("held", ["the update's start", "its window", "a window a commit emptied"])
def test_a_step_an_earlier_dew_saved_inside_an_update_is_refused_exact_and_begun_again_relaxed(
        tmp_path, monkeypatch, held):
    """An earlier Dew saved a step inside an update too: as the weights its last update left with the data
    position the update began at, or with the window it had pooled so far. No resume continues that update:
    an exact one refuses the step by name, and a relaxed one begins the update again from the position saved,
    so with the update's start it trains what a run never stopped trains, a step late. What its window holds
    decides, not that it holds one: a step the format before saved where a commit had emptied its window,
    kept whole with no occupancy of its own, resumes exactly. A placement of the step for training
    (`Trainer.place`) is admitted as a fit's resume is."""
    import dew.checkpoints

    def earlier(checkpoints: Checkpoints, step: int, state, **saved) -> None:
        """`state` saved as an earlier Dew saved it, as it stood, its window too (`stored_fields`)."""
        with monkeypatch.context() as patched:
            patched.setattr(dew.checkpoints, "stored_fields", lambda state, *, weights_only: state)
            checkpoints.save(step, state, **saved)

    def trainer(resume: str = "exact", **made):
        return make_trainer(tmp_path, accumulation=2, advanced=TrainerAdvanced(data_resume=resume), **made)

    def positioned(count: int) -> bytes:
        return json.dumps({"index": count}).encode()

    whole = make_trainer(tmp_path / "whole", accumulation=2).fit(dataset(), steps=4, log_every=100)
    if held == "a window a commit emptied":
        committed = make_trainer(accumulation=2).fit(dataset(), steps=2, log_every=100)
        assert committed.window is not None
        emptied = dataclasses.replace(committed.window, fill=None)
        with trainer().checkpoints as checkpoints:
            earlier(checkpoints, 2, committed.with_window(emptied), saved=positioned(2),
                    share=DataPartition())
        resumed = trainer().fit(dataset(), steps=4, log_every=100)
        jax.tree.map(np.testing.assert_array_equal, resumed.variables, whole.variables)
        return
    inside = make_trainer(accumulation=2).fit(dataset(), steps=3, log_every=100)
    assert int(inside.window.fill) == 1
    with trainer().checkpoints as checkpoints:
        if held == "its window":
            earlier(checkpoints, 3, inside, saved=positioned(3), share=DataPartition())
        else:
            checkpoints.save(3, inside.with_window(None), saved=positioned(2), share=DataPartition(),
                             control={"window_from": 2, "window_accumulation": 2})
    for exact in (lambda: trainer().fit(dataset(), steps=5, log_every=100), lambda: trainer().place()):
        with pytest.raises(ValueError):
            exact()
    resumed = trainer("relaxed").fit(dataset(), steps=5, log_every=100, checkpoint_every=1)
    after = Checkpoints(str(tmp_path / "run"))
    assert int(resumed.step) == after.latest == 5 and "window_from" not in after.control(5)
    if held == "the update's start":
        jax.tree.map(np.testing.assert_array_equal, resumed.variables, whole.variables)


def test_a_data_position_its_own_process_reads_crosses_no_wire(tmp_path):
    """A resume's data position each process reads of its own step, no copy lost, is the cursor saved, read
    by its own table reader (`position_table`) as host arrays, no wire crossed (`Checkpoints._resumed`; row
    21193: every resume encoded and decoded its table as for a holder's transfer): only a holder's read
    for a process that lost its local copy crosses one."""
    from dew.checkpoints._replicas import _Wire
    from dew.checkpoints._step_records import position_table, read_position

    def crossed(_):
        pytest.fail("a read of its own process crossed the wire")

    state = make_trainer().fit(dataset(), steps=2, log_every=100)
    writer = Checkpoints(str(tmp_path / "run"))
    writer.save(2, state, b"cursor at 2", share=DataPartition())
    writer.wait()
    resumed = Checkpoints(str(tmp_path / "run"))
    table, where = resumed._resumed(2, "data position", position_table, _Wire(crossed, crossed))
    assert read_position(table, where, DataPartition()) == b"cursor at 2"
    assert resumed.position(2, DataPartition()) == b"cursor at 2"
