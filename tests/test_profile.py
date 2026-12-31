"""Public native profiling lifecycle and retained capture artifacts."""

import gzip
import json
import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from export_support import Stalled

import dew
from dew.telemetry import profile
from dew.telemetry.profile import active_profile
from dew.telemetry.trace import host_traces, newest_trace, trace_files


@pytest.fixture
def native_reports():
    return pytest.importorskip("xprof.convert.raw_to_tool_data", reason="optional profile extra")


def work():
    value = jnp.ones((32, 32), jnp.float32)
    return jax.jit(lambda x: jnp.sin(x @ x))(value)


def captures(root):
    return sorted(root.glob("capture-*"))


def manifest(capture):
    return json.loads((capture / "manifest.json").read_text())


def event_names(capture):
    names = []
    for path in capture.glob("plugins/profile/*/*.trace.json.gz"):
        with gzip.open(path, "rt") as stream:
            names.extend(event.get("name", "") for event in json.load(stream)["traceEvents"])
    return names


def test_a_stop_that_does_not_wait_returns_while_its_capture_exports(tmp_path, native_reports, monkeypatch):
    """A capture stopped without waiting (`Profiler.stop(wait=False)`, a training window's) is stopped at
    once, and its caller goes on while its reports and manifest are made: with its export held at its
    start (`Stalled`), the stop returns and no manifest is written until the test releases it, then
    `exported` waits for a whole one (row 2017). One that waits has made them as it returns."""
    stalled = Stalled.under(tmp_path / "stalled", monkeypatch)
    profiler = dew.Profiler(tmp_path / "beside").start()
    work().block_until_ready()
    profiler.stop(wait=False)
    assert not profiler.running and active_profile() is None
    (capture,) = captures(tmp_path / "beside")
    assert not (capture / "manifest.json").exists()
    stalled.release()
    profile.exported(tmp_path / "beside")
    assert stalled.released
    record = manifest(capture)
    assert record["capture_status"] == record["export_status"] == "completed"
    assert any(report["status"] == "completed" for report in record["reports"])
    waited = dew.Profiler(tmp_path / "waited").start()
    work().block_until_ready()
    waited.stop()
    assert manifest(*captures(tmp_path / "waited"))["export_status"] == "completed"


def test_a_capture_another_owner_stopped_leaves_that_owners_next_trace_running(tmp_path, native_reports):
    """A Dew capture whose trace another owner stopped and replaced with its own stops only the trace it
    started, JAX's session it holds: its stop fails, its manifest saying why, and the other owner's trace
    runs on and keeps what it traced (row 3455: Dew stopped the process's trace, whichever it was)."""
    profiler = dew.Profiler(tmp_path / "dew")
    profiler.start()
    with pytest.raises(profile.ProfileRunning):
        dew.Profiler(tmp_path / "second").start()
    jax.profiler.stop_trace()
    native = jax.profiler.start_trace(tmp_path / "native")
    try:
        with pytest.raises(BaseExceptionGroup):
            profiler.stop()
        assert native.is_running
        with pytest.raises(jax.profiler.ProfilerBusyError):
            dew.Profiler(tmp_path / "contended").start()
        assert active_profile() is None
        with jax.profiler.TraceAnnotation("native_survived"):
            work().block_until_ready()
    finally:
        native.stop()
    import importlib

    raw = vars(importlib.import_module("jaxlib._profiler"))["ProfilerSession"]()
    try:
        with pytest.raises(jax.profiler.ProfilerBusyError):
            dew.Profiler(tmp_path / "native_lock").start()
        assert active_profile() is None
    finally:
        raw.stop()
    assert "native_survived" in event_names(tmp_path / "native")
    (manifest,) = (tmp_path / "dew").rglob("manifest.json")
    assert json.loads(manifest.read_text())["capture_status"] == "failed"


@pytest.mark.mesh(devices=2)
def test_a_capture_drains_past_a_live_array_with_a_deleted_buffer(tmp_path, native_reports):
    """An array one of whose shards' buffers its holder deleted, which waiting on raises, held beside a
    capture: the capture's drain waits on the work in flight without waiting on it (jax 0.12.1 deletes such an
    array whole and lists it live no more; on 0.12.0 it listed, and a drain of every live array raised)."""
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = jax.make_mesh((jax.device_count(),), ("data",))
    held = jax.device_put(jnp.asarray(0, jnp.int32), NamedSharding(mesh, P()))
    held.addressable_shards[1].data.delete()
    with pytest.raises(jax.errors.JaxRuntimeError):
        jax.block_until_ready(held)
    stepped = jax.jit(lambda value: value + 1)(jnp.asarray(1, jnp.int32))
    with dew.Profiler(tmp_path):
        stepped = stepped + 1
    assert stepped.is_ready() and int(stepped) == 3


def test_a_trace_it_cannot_read_fails_its_export_after_its_manifest_says_so(tmp_path, caplog):
    """A native tracer that produced nothing warns. An unreadable file is an export failure."""
    from dew.telemetry.profile import ExportFailed, _export

    capture = tmp_path / "capture"
    (capture / "plugins" / "profile" / "run").mkdir(parents=True)
    metadata = {"backend": "gpu", "device_kinds": ["NVIDIA H100"], "options": {}}
    with caplog.at_level(logging.WARNING, logger=profile.__name__):
        _export(capture, None, dict(metadata), [])
    assert manifest(capture)["capture_status"] == "partial"
    assert any(row.name == profile.__name__ and row.levelno == logging.WARNING for row in caplog.records)
    looped = capture / "plugins" / "profile" / "run" / "host.xplane.pb"
    looped.symlink_to(looped)
    with pytest.raises(ExportFailed):
        _export(capture, None, metadata, [])
    written = manifest(capture)
    assert written["capture_status"] == "failed" and written["capture_errors"], written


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


def test_a_capture_that_holds_less_than_its_run_says_why():
    """Count streams without decoding events. Missing tracks and CUPTI drops both imply a partial trace."""
    from types import SimpleNamespace

    from dew.telemetry.profile import held_back, missing_tracks
    from dew.telemetry.trace import device_counts

    def plane(name, **tracks):
        return SimpleNamespace(name=name, lines=[SimpleNamespace(name=k, events=iter(range(n)))
                                                 for k, n in tracks.items()])

    counts = device_counts(SimpleNamespace(planes=[
        plane("/host:CPU", Stream=99), plane("/device:GPU:0", Stream1=960, stream2=1027, **{"XLA Ops": 1987}),
        plane("/device:TPU:0", **{"XLA Ops": 0, "XLA Modules": 100})]))
    assert counts == {"/device:GPU:0": 1987, "/device:TPU:0": 0}
    [untracked, capped] = missing_tracks(counts, 2, 2000)
    assert "1 of 2" in untracked and "1987" in capped and "2000" in capped
    [lost] = missing_tracks({}, 2, None)
    assert "2 GiB" in lost
    assert missing_tracks({"/device:GPU:0": 19160, "/device:GPU:1": 18800}, 2, 2_097_152) == []
    assert missing_tracks({"/device:GPU:0": 1979}, 1, 2000) == []
    assert missing_tracks({"/device:GPU:0": 19160}, 1, -1) == []
    assert held_back(Path("absent"), {"backend": "cpu", "device_kinds": ["cpu"]}) == []
    # A GPU under Rime's PJRT plugin expects its kernels' tracks as one under XLA's client does.
    for backend in ("gpu", "rime_cuda"):
        assert len(held_back(Path("absent"), {"backend": backend, "device_kinds": ["H100"]})) == 1, backend


def test_a_gpu_capture_under_either_client_says_when_its_ops_hold_none_of_its_device_time(tmp_path):
    """A GPU capture whose hlo_stats files its device time under whole modules alone says so under Rime's PJRT
    plugin (`rime_cuda`) as under XLA's client, the command buffers XLA's flag turns off named for XLA's
    alone (row 20289); a CPU's says nothing, nor one that attributes time to an op."""
    from dew.telemetry.profile import COMMAND_BUFFERS, UNKNOWN_ATTRIBUTION, op_attribution

    reports = tmp_path / "reports"
    reports.mkdir()

    def stated(*ops, column="hlo_op_name"):
        rows = [{"c": [{"v": op}]} for op in ops]
        (reports / "hlo_stats.json").write_text(json.dumps([{"cols": [{"id": column}], "rows": rows}]))

    stated("XlaModule:jit_step")
    assert op_attribution(reports, "gpu") == COMMAND_BUFFERS
    assert op_attribution(reports, "rime_cuda") not in (None, COMMAND_BUFFERS)
    assert op_attribution(reports, "cpu") is None
    stated("XlaModule:jit_step", "fusion.3")
    assert op_attribution(reports, "rime_cuda") is None
    stated("fusion.3", column="op_name")
    assert op_attribution(reports, "rime_cuda") == UNKNOWN_ATTRIBUTION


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
    from dew.training import RunProfile, TrainerAdvanced, profiling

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
        state = make_trainer(advanced=TrainerAdvanced(profile=requested)).fit(dataset(), steps=4)
    assert len(starts) == 1 and active_profile() is None and int(state.updates) == 4
    assert any(row.name == profiling.__name__ and row.levelno == logging.WARNING for row in caplog.records)


def test_a_session_holding_a_host_whole_and_chunked_reads_its_chunked_trace_once(tmp_path):
    """A session holding a host's trace both chunked (`.xplane.riegeli`, row 15978) and whole (`.xplane.pb`,
    here the newer) reads that host once, from its chunked file (`host_traces`, which the report conversion
    reads), and so does `newest` (`newest_trace`), a host named as a format's suffix (`worker.xplane.riegeli`)
    apart from the host its own name strips to; every file of either format is a raw trace (`trace_files`).
    No file is decoded: a chunked one's native reading waits on the profiler that writes it."""
    import os

    sessions = tmp_path / "plugins" / "profile"
    names = ("s1/h.xplane.riegeli", "s1/h.xplane.pb", "s1/g.xplane.pb", "s1/worker.xplane.riegeli.xplane.pb",
             "s1/worker.xplane.riegeli", "s2/h.xplane.pb")
    for name in names:
        (sessions / name).parent.mkdir(parents=True, exist_ok=True)
        (sessions / name).write_bytes(b"")
    os.utime(sessions / "s1" / "h.xplane.riegeli", (1.9e9, 1.9e9))
    os.utime(sessions / "s1" / "h.xplane.pb", (2e9, 2e9))
    assert newest_trace(tmp_path) == sessions / "s1" / "h.xplane.riegeli"
    chosen = [path.relative_to(sessions).as_posix() for path in host_traces(tmp_path, "plugins/profile/*")]
    assert chosen == ["s1/g.xplane.pb", "s1/h.xplane.riegeli", "s1/worker.xplane.riegeli",
                      "s1/worker.xplane.riegeli.xplane.pb", "s2/h.xplane.pb"]
    assert len(trace_files(tmp_path, "plugins/profile/*")) == len(names)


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


def test_a_captures_reports_export_into_a_reports_directory_that_stands_already(tmp_path):
    """A capture whose reports directory stands already, as an export of it again or an NFS client's stale
    lookup of it leaves it, exports its reports into it: making it raises no `FileExistsError` (row 21655:
    a run's profile raised one at its tenth step)."""
    session = tmp_path / "plugins" / "profile" / "2026_12_31_00_00_00"
    session.mkdir(parents=True)
    (session / "host.xplane.pb").write_bytes(b"")
    (tmp_path / "reports").mkdir()

    class Converter:
        def xspace_to_tool_names(self, hosts):
            return ["overview_page"]

        def xspace_to_tool_data(self, hosts, tool, options):
            return '{"exported": true}', "application/json"

    profile._reports(tmp_path, Converter(), {})
    assert json.loads((tmp_path / "reports" / "overview_page.json").read_text()) == {"exported": True}
