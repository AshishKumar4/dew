"""A run bounded in steps whose cadence reads its passes (`epoch`, or the default `passes`) counts them
(`dew.data.compile`'s `count_passes`): over a decision table, which a memory read makes rows of with no
record count, it evaluates and checkpoints where a run of its epochs does, resumes counting where it
stopped, and a run whose cadences read no pass compiles as it did."""

from pathlib import Path

import jax
import numpy as np
import optax
import pytest
from affine_run import Answering
from recording import RecordingTracker
from run_kinds import decision, scalars, trained

from dew.data import Loading, Memory
from dew.data.compile import compile
from dew.data.dataset import Ramp
from dew.data.ramp import ramped
from dew.training import Checkpoints, Trainer


def evaluated(root: Path, name: str) -> list[int]:
    """The steps the run `name` under `root` logged a validation at."""
    return sorted(step for step, values in scalars(root / "runs" / name).items()
                  if any(key.startswith("val/") for key in values))


def test_a_resumed_run_counts_its_passes_on_from_where_it_stopped(tmp_path):
    """A counting run stopped inside its second pass, or at its first pass's end, and run on to its eight
    steps evaluates where the run nobody stopped does: its count rides in its checkpoint
    (`CONSUMED_EXAMPLES`) and resumes with it."""
    run = decision(tmp_path, drawn=False)
    trained(run, tmp_path, "whole", trainer={"steps": 8, "eval_every": "epoch"})
    whole = evaluated(tmp_path, "whole")
    for stopped in (whole[0], whole[0] + 1):
        name = f"stopped-{stopped}"
        for steps in (stopped, 8):
            trained(run, tmp_path, name, trainer={"steps": steps, "eval_every": "epoch",
                                                  "checkpoint_final": True})
        assert evaluated(tmp_path, name) == sorted({*whole, stopped})


@pytest.mark.parametrize("read", ["memory", "streamed"])
@pytest.mark.parametrize("every", ["epoch", "passes"])
def test_a_direct_fit_evaluates_and_checkpoints_at_each_pass(tmp_path, read, every):
    """`Trainer.fit`'s own cadences take a pass by name, as a configured run's do: 16 rows in batches of 8 are
    two steps a pass, whether the read states its records (`memory`) or its source examples (`streamed`)."""
    x = np.random.default_rng(0).normal(size=(16, 3)).astype(np.float32)
    rows = Memory({"x": x, "y": 2 * x[:, :2], "index": np.arange(16, dtype=np.int32)})
    tracker = RecordingTracker()
    Trainer(Answering(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
            checkpoints=Checkpoints(str(tmp_path / "run"), keep=10)).fit(
                rows.read(read).loading(Loading(workers=0)).batch(8), steps=5, log_every=1, eval_every=every,
                checkpoint_every=every, validation=rows.read("memory").batch(8))
    assert sorted({step for step, scalars in tracker.scalars if "val/loss" in scalars}) == [2, 4, 5]
    assert [*Checkpoints(str(tmp_path / "run")).committed()] == [2, 4, 5]


PASSES = {
    "a ramp": (64, True, "before", 4, [3, 5, 7, 8]),
    "a ramp over passes of no whole batch": (80, True, "before", 5, [4, 6, 9, 11]),
    "passes of no whole batch": (80, False, "before", 4, [3, 5, 8]),
    "a ramp, each pass dropping its short batch": (80, True, "after", 4, [3, 5, 7, 8]),
    "each pass dropping its short batch": (80, False, "after", 3, [2, 4, 6, 8]),
}
"""Reads of rows in batches of 32: how many rows, whether a ramp reads the first 32 in batches of 16, whether the
order repeats before its batch, its leftover rows leading the next pass, or after it, the step a run of it stops
at, and the steps its passes, then the run, end at."""


@pytest.mark.parametrize("case", PASSES)
def test_a_reads_cadences_fall_where_its_passes_end(tmp_path, case):
    """A fit whose cadences are its data's passes evaluates and saves where each pass's own rows are read,
    however unlike the passes' steps, and at its end; so does one stopped and resumed."""
    count, ramps, repeats, stop, ends = PASSES[case]
    x = np.random.default_rng(0).normal(size=(count, 3)).astype(np.float32)
    rows = Memory({"x": x, "y": 2 * x[:, :2], "index": np.arange(count, dtype=np.int32)})
    chain = rows.repeat().batch(32) if repeats == "before" else rows.batch(32).repeat()

    def fitted(name: str, steps: int) -> list[int]:
        """The steps one fit of the run `name` to `steps` evaluated at."""
        tracker, read = RecordingTracker(), compile(chain)
        Trainer(Answering(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
                checkpoints=Checkpoints(str(tmp_path / name), keep=10)).fit(
                    ramped(read, Ramp(16, 16, 32)) if ramps else read, steps=steps, log_every=1,
                    eval_every="epoch", checkpoint_every="epoch", validation=rows.batch(32))
        return sorted({step for step, scalars in tracker.scalars if "val/loss" in scalars})

    resumed = sorted({*ends, stop})
    assert fitted("whole", ends[-1]) == ends
    assert fitted("resumed", stop) + fitted("resumed", ends[-1]) == resumed
    for name, steps in (("whole", ends), ("resumed", resumed)):
        assert [*Checkpoints(str(tmp_path / name)).committed()] == steps
