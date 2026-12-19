"""What a checkpoint's save writes of the arrays a run's devices hold: an array its replicas each hold
whole, written by one of them below `REPLICA_SLICE_BYTES` a replica; and a key of any implementation,
whose stored data a restore types as the key it was (row 3512); and a state the save refuses only where
its numbers are not finite, never for an optimizer's control values."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, Regression, dataset, val_batches
from test_trainer import PoisonedThird, local_trainer, make_trainer

from dew.checkpoints import Checkpoints, Ranking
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
    # writes (`_Laid.held`), as training.md's checkpoints and resume state.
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


def test_a_cooldown_cut_short_at_a_save_inside_an_update_runs_once_its_resume_replays_to_that_step(
        tmp_path, monkeypatch):
    """A run whose updates pool two steps under a dynamic loss scale, its first step overflowing, stands at a
    cooldown's step (2) inside an update; a preemption inside that cooldown saves the step as the update
    began, the branch pending. Its resume replays the update to step 2 before it runs the branch, from the
    state and data position the replay rebuilt: the branch is scored at step 2 as the run nobody stopped
    scores it, and the run lands where that one does (row 16688: the branch ran from the update's start,
    on the batches the replay then read again, its score under step 1)."""
    import signal

    from recording import RecordingTracker

    import dew.training.trainer as fitting
    from dew.checkpoints._step_records import WINDOW_FROM
    from dew.training import Cooldowns
    from dew.training.runtime import Preempted, PreemptionNotice

    class Overflowing(Counting):
        def __next__(self):
            batch = super().__next__()
            return {**batch, "x": batch["x"] * 1e30} if batch["index"][0] == 0 else batch

    class Live(Regression):
        # Scored on the parameters it trains, which a branch's batches move, with no average beside them.
        def __init__(self):
            super().__init__()
            self.ema = None

    asked = [0]

    class Noticed(PreemptionNotice):
        def reached(self) -> bool:
            # Its first check is step 1's; its second, the cooldown branch's after its first step at step 2.
            asked[0] += 1
            if asked[0] == 2:
                signal.raise_signal(signal.SIGTERM)
            return super().reached()

    def run(name: str, tracker: RecordingTracker):
        # A cooldown scales the rate its optimizer's state holds.
        rated = optax.inject_hyperparams(optax.sgd)(learning_rate=0.1)
        trainer = make_trainer(tmp_path / name, objective=Live(), optimizer=rated, accumulation=2,
                               tracker=tracker, advanced=TrainerAdvanced(dynamic_scale=True))
        return trainer.fit(dataset(Overflowing, val_batches()), steps=4, log_every=100, checkpoint_every=1,
                           eval_every=100, cooldowns=Cooldowns(at=(2,), length=2))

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
    assert cut.latest == 2 and cut.control(2)[WINDOW_FROM] is not None, cut.control(2)
    assert cut.cooldown(2) is not None
    resumed = run("cut", resumed_tracker)
    assert cooled(whole_tracker) and cooled(resumed_tracker) == cooled(whole_tracker), (
        cooled(resumed_tracker), cooled(whole_tracker))
    jax.tree.map(np.testing.assert_array_equal, resumed.variables, whole.variables)


def test_a_save_inside_an_update_holds_the_state_the_update_began_with_and_its_resume_replays_it(tmp_path):
    """A run whose updates pool two steps, saving every step, saves each step inside an update as the update
    began, with no window, whose gradient sum, a trainable-size float32 tree, a save holding it held beside
    the state (a lab's 175 GB step wrote 291 GB and its retention ran its disk out), its control naming the
    step the update began at; a run resumed from one replays the update's step, saving nothing at it again,
    and lands where the run nobody stopped does. One asked for fewer steps than the save's, or whose data
    ends before the replay reaches it, is refused, never handed the state the update began with."""
    from dew.checkpoints._step_records import WINDOW_FROM

    class Two(Counting):
        def __next__(self):
            if self.index == 2:
                raise StopIteration
            return super().__next__()

    def run(name: str, steps: int, data=Counting):
        trainer = make_trainer(tmp_path / name, accumulation=2)
        return trainer.fit(dataset(data), steps=steps, log_every=100, checkpoint_every=1)

    whole = run("whole", 4)
    run("cut", 3)
    cut = Checkpoints(str(tmp_path / "cut" / "run"))
    assert (cut.stored(3)["accumulation"], cut.control(3)[WINDOW_FROM]) == (None, 2)
    for steps, data in ((2, Counting), (4, Two)):
        with pytest.raises(ValueError):
            run("cut", steps, data)
    resumed = run("cut", 4)
    jax.tree.map(np.testing.assert_array_equal, resumed.variables, whole.variables)
