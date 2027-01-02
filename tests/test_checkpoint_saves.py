"""What a checkpoint's save writes of the arrays a run's devices hold: an array its replicas each hold
whole, written by one of them below `REPLICA_SLICE_BYTES` a replica; and a key of any implementation,
whose stored data a restore types as the key it was (row 3512); and a state the save refuses only where
its numbers are not finite, never for an optimizer's control values."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Counting, dataset
from test_trainer import PoisonedThird, local_trainer, make_trainer

from dew.checkpoints import Checkpoints, Ranking
from dew.nn.numerics import Numerics
from dew.training import DiLoCo, MeshSpec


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
                                diloco=DiLoCo(every=4, rate=0.7, momentum=0.9))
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
        made |= {"diloco": DiLoCo(every=2)}
    if taken == "after an overflow":
        made |= {"numerics": Numerics(loss_scaling="dynamic")}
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
                 "diloco": DiLoCo(every=2)}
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
