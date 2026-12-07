"""tools/benchmark_step.py drives the Trainer's step surface directly.

The tool is the reproduction command behind every number in
docs/benchmarks.md and docs/performance.md, and it calls the trainer's
internals (`compile`, `shardings`, `device_mesh`, `DevicePrefetchIterator`)
directly, without `fit`, so every cpu-smoke case runs here, end to end, on
every suite run.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from lane_environment import outside_suite
from tool_support import REPO_ROOT, load, run_from

from tools.benchmark_cases import cpu_smoke_cases

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


FIXTURES = REPO_ROOT / "tests" / "fixtures" / "hf"
"""Tiny checkpoints of registered decoder families, each a directory holding its config.json."""

TRANSLATED = ["qwen35-tiny", "nemotron-h-tiny", "mamba2-tiny"]
"""Families whose translated configs hold records of their layer kinds (Qwen3.5's,
`dew.interop.config_records.NativeFields`) or values already built (Nemotron-H's and Mamba-2's mixers)."""


@pytest.mark.parametrize("name", TRANSLATED)
def test_a_case_of_a_translated_config_is_read_back_as_the_case_it_builds(name):
    """A case whose config is a family's translated config is written as the process measuring its peak reads
    it (`cases_to_json`, `cases_from_json`) and builds the model the case builds: its records and built values
    written as the records of the fields the model declares (rows 3742, 3754)."""
    from dew.interop.hf_decoders import translate_config
    from dew.registry import models, to_record

    step = load("benchmark_step")
    config = translate_config(json.loads((FIXTURES / name / "config.json").read_text()))
    case = step.Case("causal_transformer", dict(config), dtype="float32", batch_size=2, seq_len=8)
    [read] = step.cases_from_json(step.cases_to_json([case]))
    assert (to_record(models.build(read.architecture, **read.config), object)
            == to_record(models.build(case.architecture, **case.config), object))


def test_a_case_of_fewer_layers_than_its_checkpoint_builds_the_checkpoints_first_layers():
    """A case naming a checkpoint (`hf_config`) and fewer layers than it holds builds the model of its first
    layers, its layer pattern cut with them (`first_layers`): Qwen 3.5's four layers, three linear and a
    full attention, at two are its two linear ones; its whole pattern beside two layers was refused when
    the model was built (row 15656)."""
    import functools

    import jax

    from dew.interop.drawn import initialized
    from dew.registry import models

    step = load("benchmark_step")
    whole, cut = (step.Case("causal_transformer", config, hf_config=str(FIXTURES / "qwen35-tiny"),
                            dtype="float32", batch_size=2, seq_len=8) for config in ({}, {"num_layers": 2}))
    model = models.build(cut.trunk, **cut.trunk_fields())
    jax.eval_shape(functools.partial(initialized, model), jax.random.key(0))
    pattern = tuple(whole.trunk_fields()["layer_types"])
    assert len(pattern) == 4 and tuple(model.layer_types) == pattern[:2]


@pytest.mark.parametrize("architecture, fixed_batch", [
    *[(case.architecture, False) for case in cpu_smoke_cases()], ("causal_transformer", True)])
def test_a_cpu_smoke_case_measures_a_finite_step_through_the_trainer(architecture, fixed_batch, monkeypatch):
    """The tool's row is the trainer's own compiled step run for real: a
    finite loss out of it, timed over the steps asked for, for every case of
    the preset, and whether each step reads a fresh placement or reuses one.
    Its MFU numerator is the objective's training FLOPs on the case's batch,
    the trainer's train/mfu count, or None where the model has none."""
    from dew.nn.flops import MissingFlopsCount

    tool = load("benchmark_step")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    import benchmark_models as models  # the objective and batch the tool builds its step from
    config = tool.BenchmarkConfig(preset='cpu-smoke', architectures=[architecture],
                                  warmup=1, steps=2, dtype='float32', fixed_batch=fixed_batch)
    (case,) = tool.build_cases(config)

    row = tool.measure(case, config)

    assert row["finite"] and np.isfinite(row["loss"])
    assert row["measured_steps"] == 2 and row["fixed_batch"] is fixed_batch
    assert row["ms_per_step"] > 0 and row["p50_ms"] > 0
    # The timed window's parts, each read with its host dispatch, and every synced step's own time.
    window, synced = row["window_ms_series"], row["synced_ms_series"]
    assert len(window) == len(row["window_dispatch_ms_series"]) == len(synced) == 2
    assert all(ms > 0 for ms in (*window, *synced))
    try:
        counted = models.build_objective(case).training_flops(None, models.global_batch(case))
    except MissingFlopsCount:
        counted = None
    assert row["training_flops"] == counted
    # The CPU step runs no launch its count leaves out, nor a loop counted at its bound: its count is the
    # step's own; one that does is reported (row 3023).
    assert (row["unsized_kernels"], row["utilization_bound"]) == (0, "")


SMOKE_CASE = ("--preset", "cpu-smoke", "--architectures", "causal_transformer", "--dtype", "float32",
              "--mesh", "{}")
"""The causal_transformer smoke case's arguments to tools/benchmark_step.py: its row's (`peak_row`) and a
prepare's that compiles the same case's program ahead (tests/test_attribute_step.py)."""


def peak_row(tmp_path, platform: str, *arguments: str, settings: dict[str, str] | None = None) -> dict:
    """The causal_transformer smoke case's row, the tool run as a person runs it on one device of
    `platform` with `arguments` and the environment's `settings`, the case measured in processes of its
    own."""
    out = tmp_path / "rows.json"
    environment = outside_suite(os.environ) | (settings or {})
    tool = str(REPO_ROOT / "tools/benchmark_step.py")
    done = subprocess.run([sys.executable, tool, *SMOKE_CASE, "--warmup", "1", "--steps", "2",
                           "--json-out", str(out), *arguments],
                          env={**environment, "JAX_PLATFORMS": platform,
                               "PYTHONPATH": os.pathsep.join((str(REPO_ROOT / "src"), str(tmp_path)))},
                          capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-4000:]
    (row,) = json.loads(out.read_text())
    return row


def a_cases_measured_peak_holds_at_least_the_bytes_xla_planned(tmp_path):
    """On a GPU the measured peak is each device's allocator high-water over the case's run, its native
    workspaces and its profiled steps included (their traces apart): at least what XLA planned."""
    row = peak_row(tmp_path, "cuda", "--profile-dir", str(tmp_path / "traces"), "--profile-steps", "1")
    assert row["peak_device_bytes"] == row["peak_bytes_by_device"][0] >= row["planned_device_bytes"] > 0
    # The measuring process profiles; the one that filled its cache does not.
    (traced,) = (tmp_path / "traces").iterdir()
    assert any(traced.rglob("*.xplane.pb")) and "device_busy_percent" in row


def test_a_case_naming_another_file_than_a_checkpoints_config_is_refused(tmp_path):
    """A checkpoint is named by its directory or its config.json, which a load reads: a case naming another
    file of a directory (a tweaked config beside the checkpoint's own) is refused rather than measured as the
    directory's config.json."""
    step = load("benchmark_step")
    config = json.loads((FIXTURES / "qwen35-tiny" / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps(config))
    (tmp_path / "tweaked.json").write_text(json.dumps({**config, "num_hidden_layers": 1}))
    case = step.Case("causal_transformer", hf_config=str(tmp_path / "tweaked.json"), dtype="float32",
                     batch_size=2, seq_len=8)
    with pytest.raises(ValueError):
        case.trunk_fields()


def test_a_window_reads_invalid_where_any_of_its_steps_went_non_finite_not_only_its_last():
    """A compiled step's windows keep every step's loss and finiteness on the device and read them once the
    window is over: one step that went non-finite (its own flag, or its loss) makes the window's count
    nonzero, though the steps after it recovered; the count is of the steps since the last read (audit,
    2026-11-14: only the last step's finiteness was kept, so a NaN mid-window was timed)."""
    import jax.numpy as jnp

    # Run from tools/, as the script runs, which imports its siblings (`benchmark_cases`).
    with run_from("benchmark_models", "tools") as tool:
        compiled = tool.CompiledStep(None, None, 0.0)
    for loss, finite in ((1.0, True), (float("nan"), True), (2.0, False), (0.5, True)):
        compiled.taken.append((jnp.float32(loss), jnp.asarray(finite)))
    assert compiled.nonfinite() == 2
    compiled.taken.append((jnp.float32(0.4), jnp.asarray(1, dtype=bool)))
    assert compiled.nonfinite() == 0


def test_a_prepare_that_cannot_compile_a_case_ahead_fails_and_a_run_handed_its_directory_refuses_one_missing(
        tmp_path, monkeypatch):
    """`--compile-ahead` keeps each case it compiled and fails where this host refused one (`Unlowerable`),
    so the job's prepare fails; and a run handed a directory of steps compiled ahead refuses a case the
    directory lacks, never compiling its own on the GPU in its place (row 10796: the prepare exited 0 without
    the case's step, and the run compiled it)."""
    from dew.nn.kernels.selection import Unlowerable

    tool = load("benchmark_step")
    ahead = tmp_path / "ahead"
    config = tool.BenchmarkConfig(preset='cpu-smoke', architectures=['causal_transformer', 'simple_dit'],
                                  warmup=1, steps=1, dtype='float32', compile_ahead=str(ahead),
                                  generation="sm90", capacity_gib=80)
    compiled, refused = tool.build_cases(config)

    class Ahead:
        def save(self, path):
            Path(path).write_text("a step")

    def ahead_of(case, *_):
        if case.architecture == refused.architecture:
            raise Unlowerable("attention", "flash", "library unavailable")
        return Ahead()

    monkeypatch.setattr(tool, "ahead_of", ahead_of)
    with pytest.raises(SystemExit):
        tool.main(config)
    assert sorted(path.name for path in ahead.iterdir()) == [tool.ahead_name(compiled)]
    # A run of the refused case, handed the directory, refuses it before it builds a trainer.
    monkeypatch.setattr(tool, "build_trainer", lambda *_, **__: pytest.fail("compiled in its place"))
    run = tool.BenchmarkConfig(preset='cpu-smoke', architectures=[refused.architecture], warmup=1, steps=1,
                               dtype='float32', ahead=str(ahead))
    with pytest.raises(SystemExit):
        tool.measure(*tool.build_cases(run), run)


def test_the_tools_step_is_the_program_a_runs_first_step_compiles(monkeypatch):
    """The step the tool times (`benchmark_models.compiled_step`) is the program a run's first step compiles:
    lowered for a GPU (`lower_for`), the tool's compile and a fit over the same batches lower one program
    (`dew.nn.kernels.options.program_digest`), the tool handing its compile each batch as fit hands its
    step, its rows marked, its work counted and its host fields apart (`dew.training.ahead.step_batch`, row
    3700)."""
    from dew.data.dataset import Loader
    from dew.nn.kernels.options import program_digest
    from dew.training._lowering import Lowered

    tool = load("benchmark_step")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    import benchmark_models as models
    config = tool.BenchmarkConfig(preset='cpu-smoke', architectures=['causal_transformer'], warmup=1, steps=1,
                                  dtype='float32')
    (case,) = tool.build_cases(config)

    def lowered(run) -> str:
        trainer = models.build_trainer(case)
        trainer.lower_for = "sm90"
        with pytest.raises(Lowered) as raised:
            run(trainer)
        return program_digest(raised.value.lowered)

    def timed(trainer):
        with models.compiled_step(case, trainer):
            pass

    def fitted(trainer):
        data = Loader(lambda partition: models.batches(case, trainer.device_mesh), None,
                      batch=case.batch_size, records=None)
        trainer.fit(data, steps=1)

    assert lowered(timed) == lowered(fitted)


def test_a_benchmarks_rows_reach_a_tracker_after_its_cases_one_step_a_case(tmp_path):
    """`--tracked` logs each case's row, its numbers by its architecture, into a tracker once every case is
    measured, one step a case in order: an operational run's MFU and step time where a training run's land
    (row 285); a row's text and flags are no metric, and a row whose steps went non-finite is logged not at
    all (row 11745)."""
    from dew.training.tracker import LocalTracker

    step = load("benchmark_step")
    rows = [{"architecture": "simple_dit", "ms_per_step": 12.5, "mfu": 0.31, "device_kind": "cpu",
             "fixed_batch": False, "finite": True},
            {"architecture": "unet", "ms_per_step": 30.0, "mfu": None, "devices": 1, "finite": True},
            {"architecture": "dit", "ms_per_step": 8.0, "mfu": 0.5, "finite": False}]
    step.tracked(rows, LocalTracker(tmp_path))
    assert LocalTracker(tmp_path).scalars() == [
        (0, {"simple_dit/ms_per_step": 12.5, "simple_dit/mfu": 0.31}),
        (1, {"unet/ms_per_step": 30.0, "unet/devices": 1.0})]
