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

import numpy as np
import pytest
from lane_environment import outside_suite
from tool_support import REPO_ROOT, load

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


