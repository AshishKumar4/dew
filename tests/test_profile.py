"""Public native profiling lifecycle and retained capture artifacts."""

import dataclasses
import gzip
import json
import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

import dew
from dew.telemetry import profile
from dew.telemetry.profile import active_profile
from dew.telemetry.trace import trace_files


def work():
    value = jnp.ones((32, 32), jnp.float32)
    return jax.jit(lambda x: jnp.sin(x @ x))(value)


def manifest(capture):
    return json.loads((capture / "manifest.json").read_text())


def event_names(capture):
    names = []
    for path in capture.glob("plugins/profile/*/*.trace.json.gz"):
        with gzip.open(path, "rt") as stream:
            names.extend(event.get("name", "") for event in json.load(stream)["traceEvents"])
    return names


def test_a_profile_counts_overlapped_collectives_once_and_the_gaps_as_idle():
    """Two 10 ms steps with fully overlapped communication and a 5 ms gap span 25 ms on both devices."""
    from dew.training.profiling import ProfileReport, device_figures

    step = [("gemm_fusion_dot", 0, 10_000_000), ("ncclDevKernel_AllReduce_Sum_f32_RING_LL", 0, 10_000_000)]
    later = [(name, start + 15_000_000, end + 15_000_000) for name, start, end in step]
    figures = device_figures([step + later, later + step], steps=2)
    assert figures == {"device_window_ms": 12.5, "compute_ms": 10.0, "communication_ms": 10.0,
                       "exposed_communication_ms": 0.0, "device_idle_ms": 2.5, "input_idle_ms": 0.0,
                       "host_idle_ms": 2.5, "host_copy_ms": 0.0, "exposed_host_copy_ms": 0.0}
    assert device_figures([[], []], steps=2)["device_idle_ms"] is None
    # Opposite copies overlap each other, a collective and compute. Only [0,1] and [4,5]
    # are spent on transfers alone.
    events = [("MemcpyH2D", 0, 6), ("MemcpyD2H", 3, 8), (step[1][0], 1, 4), (step[0][0], 5, 10)]
    times = device_figures([[(name, start * 1e6, end * 1e6) for name, start, end in events]], steps=1)
    assert times["host_copy_ms"] == 8 and times["exposed_host_copy_ms"] == 2
    report = ProfileReport(directory="", steps=1, warmup=1, traced=(1,), capture="", step_ms=10,
                           input_wait_ms=0, compile_s=None, flops=None, mfu=.2, hfu=None,
                           tokens_per_s=None, device=None, **times)
    assert sorted(ms for _, ms in report.step_losses()) == [2, 6]


def a_gpu_window_past_cuptis_cap_reports_no_device_figure_its_kernels_cannot_establish(tmp_path):
    """A window whose kernels pass CUPTI's activity cap keeps only the events before it: its capture is
    partial, the cap its reason, and the report gives no device figure the surviving kernels cannot
    establish, its host figures kept; with no cap (-1) the capture is whole and its device figures measured
    (row 1893: a capped H100 capture reported 0% duty cycle as measured)."""
    pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")
    import autoencoder_experiment

    from dew._cli.main import main

    # A cap of one event: a step's few launches (XLA runs its kernels as command buffers) pass it.
    for cap, partial in ((1, True), (-1, False)):
        out = tmp_path / f"cap{cap}"
        assert main(["profile", autoencoder_experiment.__file__, "--warmup", "2", "--steps", "2", "--out",
                     str(out), "--activity-cap", str(cap)]) == 0
        report = json.loads((out / "report.json").read_text())
        manifest = json.loads((Path(report["capture"]) / "manifest.json").read_text())
        assert (manifest["capture_status"] == "partial") == partial, manifest
        assert (report["device_window_ms"] is None) == partial and report["step_ms"] > 0


def test_a_capture_jax_opened_holds_the_regions_dew_marks(tmp_path):
    """A capture JAX opened around Dew's work (`jax.profiler.trace`, no Dew profiler) holds the spans Dew
    marks (`dew.telemetry.profile.region`), as a Dew capture does (row 15459: only a Dew capture's were
    marked, so a native one showed the device's work and none of Dew's steps or reads)."""
    with jax.profiler.trace(str(tmp_path), create_perfetto_trace=True), profile.region("input.wait"):
        jax.block_until_ready(work())
    assert "input.wait" in event_names(tmp_path)


def test_a_runs_window_without_reports_exports_no_executables_hlo(tmp_path, monkeypatch, caplog):
    """Omit HLO from a run's own trace. If JAX cannot subscribe to CUPTI, keep training."""
    from affine_run import dataset
    from test_trainer import make_trainer

    from dew.config.trainer import TrainerConfig
    from dew.training import RunProfile, profiling

    def held(profiler):
        with profiler:
            jax.block_until_ready(work())
        (capture,) = profiler.captures
        written = manifest(capture)
        assert (written["capture_status"], written["export_status"], written["reports"]) == (
            "completed", "completed", [])
        assert "xprof" not in written["versions"] and not (capture / "reports").exists()
        (plane,) = trace_files(capture, "plugins/profile/*")
        return Path(__file__).name.encode() in plane.read_bytes()

    assert held(dew.Profiler(tmp_path / "guided", reports=False))
    configured = TrainerConfig(run_profile=RunProfile(steps=1, warmup=1))
    requested = configured.window(str(tmp_path), "window")
    window = profiling.owned_capture(requested)
    assert window is not None and not held(window)
    starts = []

    def unavailable(directory, **kwargs):
        starts.append(directory)
        raise RuntimeError("cuptiSubscribeV2 error 15: CUPTI_ERROR_NOT_INITIALIZED")

    monkeypatch.setattr(jax.profiler, "start_trace", unavailable)
    with caplog.at_level(logging.WARNING, logger=profiling.__name__):
        state = make_trainer(profile=requested).fit(dataset(), steps=4)
    assert len(starts) == 1 and active_profile() is None and int(state.updates) == 4
    assert any(row.name == profiling.__name__ and row.levelno == logging.WARNING for row in caplog.records)


@pytest.mark.parametrize("length", [{"epochs": 1}, {"steps": 3, "max_tokens": 1}])
def test_a_run_of_any_length_is_profiled_over_the_profiles_own_steps(tmp_path, length):
    """`RunConfig.profile` runs its warmup and captured steps whatever the run's own length is stated in: its
    epochs, or its steps capped at tokens one step would pass. Over several devices its report says what the
    step's compile exchanges between them, as the planner prices it."""
    from run_kinds import decision

    from dew.config import TrainerConfig
    from dew.training import MeshSpec

    run = dataclasses.replace(decision(tmp_path, drawn=False), trainer=TrainerConfig(
        **length, name="long", checkpoint_dir=str(tmp_path / "runs"), multi_host=False, mesh=MeshSpec()))
    report = run.profile(steps=1, warmup=2, directory=str(tmp_path / "profile"))
    assert report is not None and report.step_ms > 0
    assert (report.warmup, report.steps) == (2, 1) and not (tmp_path / "runs").exists()
    assert isinstance(report.exchanges, dict) and report.text()
    reduced = {entry["kind"]: entry for entry in report.exchanges["step"]}["all-reduce"]
    assert reduced["runs"] > 0 and 0 <= reduced["overlappable"] <= reduced["bytes"] > 0


def test_a_profiled_runs_cleanup_removes_its_raw_traces_whole_and_chunked(tmp_path):
    """A reference run's cleanup removes every raw trace of its capture, whole (`.xplane.pb`) or chunked
    (`.xplane.riegeli`, row 15978), whichever its summary read (`attach_xplane_profile`, over `trace_files`):
    here a CPU capture's whole trace, the newest, which it reads, beside another host's chunked one."""
    import os

    from tools.reference_runs.common import attach_xplane_profile

    with jax.profiler.trace(str(tmp_path)):
        jax.jit(lambda x: x + 1)(jnp.ones(4)).block_until_ready()
    (whole,) = trace_files(tmp_path)
    chunked = whole.parent / "other.xplane.riegeli"
    chunked.write_bytes(b"")
    os.utime(chunked, (1e9, 1e9))
    os.utime(whole, (2e9, 2e9))
    record: dict = {}
    attach_xplane_profile(record, tmp_path, steps=1)
    assert "error" in record["profile"] and not trace_files(tmp_path)
