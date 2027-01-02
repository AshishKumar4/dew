"""tools/benchmark_step.py drives the Trainer's step surface directly.

The tool is the reproduction command behind every number in
docs/benchmarks.md and docs/performance.md, and it calls the trainer's
internals (`compile`, `shardings`, `device_mesh`, `DevicePrefetchIterator`)
directly, without `fit`, so every cpu-smoke case runs here, end to end, on
every suite run.
"""

import dataclasses
import json
import os
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from lane_environment import outside_suite
from tool_support import REPO_ROOT, load

from tools.benchmark_cases import cpu_smoke_cases

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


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


def test_the_tools_step_is_the_program_a_runs_first_step_compiles(monkeypatch):
    """The step the tool times (`benchmark_models.compiled_step`) is the program a run's first step compiles:
    lowered for a GPU (`_lower_for`), the tool's compile and a fit over the same batches lower one program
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
        trainer._lower_for = "sm90"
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


def test_decision_case_with_muon_and_loop_measures_and_compiles_ahead_through_the_trainer(
    tmp_path, monkeypatch,
):
    """A decision case with Muon and a looped decoder round-trips through JSON, steps finitely through
    `Trainer` with real packed decision batches and looped training FLOPs, and compiles ahead in prepare
    (`--compile-ahead`) like LM cases: planned and compiled for as many compile-only GPUs of the
    generation named as its run's, its mesh over them, saved under the name its run's `--ahead` reads
    (`ahead_name`), and nothing measured. The planner's own process, outside the suite's settings, is
    tests/test_perf_gate.py's."""
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training.ahead import AheadOfTime

    tool = load("benchmark_step")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "tools"))
    import benchmark_models as models

    # A prelude, a block of one layer looped twice and a coda (`Loop`): the least trunk holding each part.
    trunk = {"vocab_size": 256, "emb_features": 32, "num_layers": 3, "num_heads": 2,
             "mlp_features": 48, "max_seq_len": 160}
    case = tool.Case(
        "causal_transformer", trunk, dtype="float32", batch_size=8, seq_len=160,
        packed_documents=2, decoder_objective="decision",
        optimizer="muon", optimizer_options={"weight_decay": 0.01, "ns_steps": 1},
        loop={"steps": 2, "layers": [1, 2], "implicit": True, "step_norm": False},
        objective={"pass_weights": "mean"},
    )
    [roundtripped] = tool.cases_from_json(tool.cases_to_json([case]))
    assert roundtripped.optimizer == "muon"
    assert roundtripped.optimizer_options["ns_steps"] == 1
    assert roundtripped.decoder_objective == "decision"
    assert roundtripped.loop is not None and roundtripped.loop["steps"] == 2
    resolved = roundtripped.resolved()
    assert resolved.loop is None and resolved.config["loop"] == roundtripped.loop

    with pytest.raises(ValueError):
        tool.Case("causal_transformer", {**trunk, "loop": {"steps": 2}}, loop={"steps": 2}).trunk_fields()

    batch = models.global_batch(roundtripped)
    assert int(np.asarray(batch["segments"]).max()) == 2
    assert tuple(np.asarray(batch["tokens"]).shape) == (8, 160)

    config = tool.BenchmarkConfig(cases=[roundtripped], warmup=1, steps=2, dtype="float32", attention="xla")
    with tool.attended(config):
        row = tool.measure(roundtripped, config)
    assert row["finite"] and np.isfinite(row["loss"])
    assert row["optimizer"] == "muon" and row["decoder_objective"] == "decision"
    expected_flops = models.build_objective(roundtripped).training_flops(None, batch)
    assert row["training_flops"] == expected_flops and expected_flops > 0

    plain = tool.Case("causal_transformer", trunk, dtype="float32", batch_size=8, seq_len=160,
                      packed_documents=2, decoder_objective="decision", optimizer="muon")
    plain_flops = models.build_objective(plain).training_flops(None, models.global_batch(plain))
    assert expected_flops > plain_flops

    ahead_dir = tmp_path / "ahead"
    split = dataclasses.replace(roundtripped, mesh={"fsdp": 2}, device_order=[1, 0])
    prepare = tool.BenchmarkConfig(cases=[split], dtype="float32", attention="xla", devices=2,
                                   compile_ahead=str(ahead_dir), generation="sm90", capacity_gib=80)
    assert tool.main(prepare) == []
    assert [path.name for path in ahead_dir.iterdir()] == [tool.ahead_name(split)]
    assert AheadOfTime.load(ahead_dir / tool.ahead_name(split)).executable.device_ids == (1, 0)
    with pytest.raises(ValueError):
        models.ahead_of(split, "sm90", 80 << 30, 2, "rime-cuda")
    # Two of a larger pool's GPUs take the step compiled for those two in their order; one, or the two the
    # other way round, are refused it. A run that cannot take it never compiles its own in its place.
    kept, pool = AheadOfTime.load(ahead_dir / tool.ahead_name(split)), compile_only_gpus("sm90", 4, 80 << 30)

    def over(**other) -> list:
        ordered = dataclasses.replace(split, **other)
        return list(models.build_trainer(ordered, devices=pool).device_mesh.devices.flat)

    assert kept.held(over()) == [pool[1], pool[0]]
    for other in ({"mesh": {}, "device_order": [1]}, {"device_order": [0, 1]}):
        with pytest.raises(ValueError):
            kept.held(over(**other))
    with pytest.raises(ValueError):
        tool.measure(split, dataclasses.replace(prepare, compile_ahead=None, ahead=str(ahead_dir),
                                                warmup=1, steps=1))
    # A step it compiled itself, a file of XLA's untuned program in hand, is not said to be the file's.
    for ran in (False, True):
        probes = [{"fits": False, "ahead": True}, {"fits": True, "ahead": ran}]
        assert tool.ran_ahead(SimpleNamespace(plan={"probes": probes})) is ran
