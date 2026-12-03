"""A run bounded in steps whose cadence reads its passes (`epoch`, or the default `passes`) counts them
(`dew.data.compile`'s `count_passes`): over a decision table, which a memory read makes rows of with no
record count, it evaluates and checkpoints where a run of its epochs does, resumes counting where it
stopped, and a run whose cadences read no pass compiles as it did."""

from pathlib import Path

from run_kinds import decision, scalars, trained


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
