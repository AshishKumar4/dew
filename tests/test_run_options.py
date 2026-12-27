"""Options of the common run layer reach what consumes them in every kind of run, part of row 1901.

Seven of twenty defects a run's consumers found on GPUs were options a kind of run or the command line
did not hand on (rows 1610, 1772, 1786, 1884, 1889, 1894, 1895). Every kind builds its objective, its
data and its metrics from `RunConfig`'s fields (`prepare`), and trains through `RunConfig.train`, where
alone the trainer, `fit`'s arguments, the checkpoints and the tracker are built from its
`TrainerConfig`. Each kind here, a language model's, a decision's, a diffusion model's and a JEPA's, is
set these and observed where each acts, in the scalars and checkpoints its run writes and the state it
ends on: in its record, its name and checkpoint directory, steps, accumulation, cadences of logs,
evaluations and checkpoints, checkpoints kept, dynamic loss scale, learning rate, validation metrics and
summaries; from Python, its key, data seed, mesh, layout and adapter. An option a kind builds nothing
from (source options of a fresh model, a model name its source decides, process options its process
does not carry) is refused before it trains, rather than dropped. The trainer's other options, each kind
over, are row 1901's still. Nothing here reads a config's fields back.

Each option a saved task is built with (its objective's `settings`) is derived from its type and passed
through `dew train` to the task the run saves (row 2285, which would have caught row 1061's blockwise
walk, an option with no public path)."""

import dataclasses
import json

import jax
import numpy as np
import pytest
from model_support import attending
from option_witness import SETTINGS, TASK_RUNS, witnessed_on
from run_kinds import (
    ADAPTED,
    DEFAULT_METRICS,
    KINDS,
    RATE,
    cli_settings,
    saved_record,
    scalars,
    trained,
    trained_record,
)

from dew.batch import FROZEN
from dew.config import Diagnostics
from dew.kernels import Kernels
from dew.lora import LoRA
from dew.objectives.base import ReleasedTask
from dew.registry import objectives
from dew.scores import Summary

pytestmark = pytest.mark.mesh


@attending("xla")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("kind", list(KINDS))
def test_a_kinds_run_set_on_the_command_line_pools_logs_scores_and_keeps_as_set(kind, tmp_path):
    """`dew train` over a kind's run.json with its options set in it (`run_kinds.set_record`): six steps
    pooled two to an update commit at every second's end (`train/grad_norm`), under a dynamic loss scale
    (`train/loss_scale`) and the learning rate set (`train/learning_rate`); every step is logged, and each
    that commits, asked at every step, is scored on the held split, with no metric the kind would score by
    default and the summary named formed from the scores, and saved, the three checkpoints kept where the
    default keeps the latest two and the best, in the directory named. An attempt rejected drops what its
    update's window held, and the window still closes at its update's end, which alone is scored."""
    record = saved_record(KINDS[kind](tmp_path, drawn=False), tmp_path, "set")
    run = trained_record(record, cli_settings(tmp_path, "set", {
        "trainer.steps": "6", "trainer.accumulation": "2", "trainer.log_every": "1",
        "trainer.eval_every": "1", "trainer.checkpoint_every": "1", "trainer.keep.latest": "3",
        "model.dtype": "float16",
        "optim.lr": str(RATE), "val_metrics": "[]",
        "val_summaries": json.dumps([{"name": "board", "weights": {"val/loss": 1}, "better": "lower"}])}))
    logged = scalars(run)
    assert {step for step, row in logged.items() if "train/loss" in row} == set(range(1, 7))
    committed = sorted(step for step, row in logged.items() if "train/grad_norm" in row)
    # Its model computes in float16, which scales the loss (`DynamicScale`): a commit whose gradients
    # overflow skips its update and lowers the scale, as a loaded backbone's first may.
    assert {4, 6} <= set(committed) <= {2, 4, 6}
    if 2 not in committed:
        assert logged[2]["train/loss_scale"] < logged[1]["train/loss_scale"]
    for step in range(1, 7):
        row = logged[step]
        # The optimizer holds its rate in float32, which the log reads back.
        assert row["train/learning_rate"] == float(np.float32(RATE))
        assert "train/loss_scale" in row
        assert row.get(f"{Summary.SPLIT}/board") == row.get("val/loss")
        assert ("val/loss" in row) == (step % 2 == 0)
        if kind in DEFAULT_METRICS:
            assert DEFAULT_METRICS[kind] not in row
    assert sorted(path.name for path in run.iterdir() if path.name.isdigit()) == ["2", "4", "6"]


@pytest.mark.mesh(devices=8)
def test_a_runs_kernel_choices_reach_the_programs_it_traces_and_its_record(tmp_path):
    """`diagnostics.kernels` names the kernel a run runs for an op (`dew.kernels.use`, row 4649), in every
    program it traces: one its devices cannot run for its attention is refused as its step traces, the
    portable one trains, and the run's record keeps the choice, which its resume reads."""
    from run_kinds import lm

    from dew.config import RunConfig
    from dew.kernels import KernelRefused

    run = lm(tmp_path, drawn=False)
    with pytest.raises(KernelRefused):
        trained(dataclasses.replace(run, diagnostics=Diagnostics(kernels=Kernels(attention="cudnn"))),
                tmp_path,
                "refused")
    trained(dataclasses.replace(run, diagnostics=Diagnostics(kernels=Kernels(attention="xla"))), tmp_path,
            "chosen")
    assert RunConfig.load(str(tmp_path / "runs" / "chosen")).diagnostics.kernels == Kernels(attention="xla")


@attending("xla")
@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("kind", list(KINDS))
def test_a_kinds_key_data_seed_mesh_and_adapter_reach_what_it_trains(kind, tmp_path):
    """From Python, a kind's run trains under each option it states: another `trainer.key` is another
    run key in its state, and draws other parameters where the kind draws them fresh (a decision run
    reads its release's), another `data_seed` reads another first batch from parameters drawn alike,
    its mesh and layout split a parameter over its fsdp shards, and a `lora` trains its factors over a
    frozen base."""
    run = KINDS[kind](tmp_path, drawn=True)
    base, first = trained(run, tmp_path, "base", trainer={"key": 1})
    keyed, _ = trained(run, tmp_path, "keyed", trainer={"key": 2})
    _, reordered = trained(run, tmp_path, "seeded", trainer={"key": 1}, data_seed=5)
    held = [np.asarray(leaf) for leaf in jax.tree.leaves(base.variables["params"])]
    assert not np.array_equal(jax.random.key_data(base.key), jax.random.key_data(keyed.key))
    drawn = any(not np.array_equal(mine, np.asarray(theirs))
                for mine, theirs in zip(held, jax.tree.leaves(keyed.variables["params"]), strict=True))
    assert drawn is (kind != "decision")
    assert first["train/loss"] != reordered["train/loss"]
    assert any(len(leaf.sharding.device_set) > 1 and not leaf.sharding.is_fully_replicated
               for leaf in jax.tree.leaves(base.variables["params"]))
    adapted, _ = trained(run, tmp_path, "adapted", trainer={"key": 1},
                         lora=LoRA(rank=2, modules=ADAPTED[kind]))
    assert FROZEN in adapted.variables
    factors = sum(leaf.size for leaf in jax.tree.leaves(adapted.variables["params"]))
    assert 0 < factors < sum(leaf.size for leaf in held)


@pytest.mark.parametrize("kind", ["lm", "diffusion", "jepa"])
def test_a_fresh_adapter_prepares_only_the_shapes_its_real_start_uses(kind, tmp_path):
    from dew._records import scoped
    from dew.config.trainer import SOURCE_SHAPES

    run = KINDS[kind](tmp_path, drawn=False)
    run = dataclasses.replace(run, trainer=dataclasses.replace(run.trainer, key=19, steps=1),
                              lora=LoRA(rank=2, modules=ADAPTED[kind]))
    with scoped(SOURCE_SHAPES, value=True), jax.transfer_guard_host_to_device("disallow_explicit"):
        planned = run.prepare().objective
        shapes = planned.drawn_shapes()
        if kind == "lm":
            from dew.nn.kernels.options import collecting
            from dew.objectives.base import Step

            step = jax.eval_shape(lambda: Step(jax.numpy.int32(0), jax.random.key(19), None, training=False))
            with collecting() as previews:
                planned.preview_programs(shapes, {}, step, scored=False)
            assert previews
    live = run.prepare().objective
    held = live.held_variables()
    assert held and planned.held_variables() == jax.tree.map(
        lambda value: jax.ShapeDtypeStruct(value.shape, value.dtype), held)
    assert shapes == live.drawn_shapes()


# ----------------------------------------------------------- options a saved task is built with (row 2285)

CELLS = [pytest.param(settings, runs,
                      id="-".join((settings.__name__, *(run.builder.__name__ for run in runs))))
         for settings in SETTINGS if settings.__name__ != "ImageSettings"
         for runs in ([(run,) for run in TASK_RUNS[settings.__name__]]
                      if all(run.options for run in TASK_RUNS[settings.__name__])
                      else [TASK_RUNS[settings.__name__]])]
"""Every settings type an objective saves but an image task's, with the runs that witness its options: each
run a cell of its own where the table says which options it witnesses, else its runs in turn, each witnessing
what those before it did not."""


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("settings", "runs"), CELLS)
def test_each_option_a_saved_task_is_built_with_reaches_it_from_the_command_line(settings, runs, tmp_path):
    """Every option a saved task is built with that its settings' types declare alternatives for
    (`alternatives`: a literal's values, an optional's, a flag's, Dew's classes that are one, a saved
    dataclass with one field changed) reaches the task `dew train` saves from its path (`reach`), and the
    loaded task's answers, and its export's where its run exports, turn on it alone (`witnessed_on`). An
    option has no path only where its settings declare it derived from the run (`metadata={"derived": ...}`):
    from its data, which the run fills, or a value the run builds of fields of its own (a decision run's
    layout), whose fields are its options (`options_of`). A field of Dew's types that declares fewer than two
    alternatives fails, unless derived or a record (`unwitnessed`), and so does an option that no run's
    options in the table name."""
    declared = TASK_RUNS[settings.__name__]
    found, done = [], frozenset()
    for run in runs:
        witnessed = witnessed_on(run, settings, tmp_path / run.builder.__name__, done)
        assert set(run.options or ()) <= witnessed.options.keys(), "an option its run holds none of"
        found.append(witnessed)
        done |= witnessed.options.keys() - witnessed.failures.keys()
    missed = {name: [each.failures[name] for each in found if name in each.failures]
              for name in {name for each in found for name in each.options} - done}
    assert not missed, f"{settings.__name__}'s options no run here witnesses: {missed}"
    if all(run.options for run in declared):
        assigned = {name for run in declared for name in run.options}
        assert found[0].held <= assigned, f"options no run is given: {sorted(found[0].held - assigned)}"
    saved_task = objectives[declared[0].objective].saved_task
    if declared[0] in runs and saved_task is not None and issubclass(saved_task, ReleasedTask):
        assert any(each.exports for each in found), f"no run of {settings.__name__}'s exports"
