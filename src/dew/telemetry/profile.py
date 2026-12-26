"""Process-local JAX profile captures, exported as XProf's own reports.

A capture runs only when you start a `Profiler`. Starting and stopping it
wait for the default backend's live arrays and effects, but they do not
synchronize with other processes. When no capture is running, Dew installs
no instrumentation hooks.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import logging
import os
import shlex
import subprocess
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager, nullcontext
from importlib.metadata import version
from pathlib import Path
from types import TracebackType
from typing import Literal, Protocol, Self, runtime_checkable

import jax

from dew._devices import is_gpu
from dew._pool import XLA_GPU_PLATFORMS
from dew._records import JSON
from dew.telemetry.benchmark import UNGRAPHED_FLAG, CuptiHeld


@runtime_checkable
class _Converter(Protocol):
    def xspace_to_tool_names(self, paths: Sequence[str]) -> list[str]: ...

    def xspace_to_tool_data(
        self, paths: Sequence[str], tool: str, params: Mapping[str, object]
    ) -> tuple[bytes | str | None, str]: ...


class ProfileRunning(RuntimeError):
    """A Dew profile capture is already running in this process (`Profiler.start`)."""


_active: Profiler | None = None
_lifecycle = threading.Lock()
_timers = 0
_reading = False
_detach: Callable[[], None] | None = None
_logger = logging.getLogger(__name__)


def require_profile_support() -> _Converter:
    """Resolve the optional native report converter before starting work."""
    try:
        converter = importlib.import_module("xprof.convert.raw_to_tool_data")
    except ImportError as error:
        raise ImportError("Profiling requires XProf; install 'dewml[profile]'.") from error
    if not isinstance(converter, _Converter):
        raise ImportError("Installed XProf lacks native converters; install 'dewml[profile]'.")
    return converter


ACTIVITY_CAP = 2 * 1024 * 1024
"""The CUDA activity events (kernels, copies) a Dew capture keeps on GPU, CUPTI's
`gpu_max_activity_api_events`: past it CUPTI drops whole buffers of events and says so only in a C++
log, so Dew states the cap it set and reads a capture holding that many as cut short (`Profiler`'s
manifest)."""


def held_back(capture: Path, metadata: dict) -> list[str]:
    """Reasons a stopped capture is partial. Only an accelerator expects device tracks, a GPU under Rime's
    PJRT plugin among them, whose kernels XLA's CUDA plugin records where it is open beside it. Check their
    counts here, leaving the kernels and their stats for readers that need them."""
    if (backend := metadata.get("backend", "")) != "tpu" and not is_gpu(backend):
        return []
    from dew.telemetry.trace import device_counts, newest

    try:
        counts = device_counts(newest(capture))
    except FileNotFoundError:
        return ["the capture wrote no trace"]
    advanced = (metadata.get("options") or {}).get("advanced_configuration") or {}
    return missing_tracks(counts, len(metadata["device_kinds"]), advanced.get("gpu_max_activity_api_events"))


def missing_tracks(events: dict[str, int], devices: int, cap: int | None) -> list[str]:
    """`held_back`'s reasons from the number of kernel events each device plane holds (`events`), the
    local `devices` and CUPTI's activity `cap` (None off GPU; a negative cap is XLA's no limit, which
    drops nothing). Within 1% of the cap is the cap reached: CUPTI drops whole buffers (a 2000-event cap
    kept 1987 kernel events of an H100 step's 19160)."""
    reasons = []
    tracked = sum(1 for count in events.values() if count)
    if devices and not events:
        reasons.append(f"none of {devices} local devices has a plane in the trace: the device profiler's "
                       "data, kernels and HLO alike, was dropped whole, as a device tracer's XSpace past "
                       "protobuf's 2 GiB limit is; the process's native log names the cause")
    elif tracked < devices:
        reasons.append(f"{devices - tracked} of {devices} local devices have no kernel track in the trace")
    total = sum(events.values())
    if cap is not None and cap >= 0 and total >= cap * 0.99:
        reasons.append(f"CUPTI's activity cap of {cap} events reached ({total} kept): the events past it "
                       "were dropped, so the trace is cut short (a capture's `activity_cap` raises it)")
    return reasons


@dataclasses.dataclass(frozen=True)
class CaptureOptions:
    """What a Dew capture records, for any JAX trace that should read like one (`profile_options`): host
    events at `host_tracer_level`, Python calls at `python_tracer_level`, and on GPU at most
    `activity_cap` CUDA activity events.

    By default host events at level 2 and the compiled HLO, and no Python
    tracer: it records every Python and C call, which slows Python-heavy host
    work several times over (a server's 512-row settle loop took 0.85 ms a
    step traced against 0.18 ms untraced), so the trace would show host time,
    and the device idle behind it, that the run never spends. On TPU the
    trace also carries compute and sync events.
    """

    host_tracer_level: int = 2
    python_tracer_level: int = 0
    activity_cap: int = ACTIVITY_CAP

    def profile_options(self, *, hlo: bool = True) -> jax.profiler.ProfileOptions:
        """JAX's options for a capture of these (`jax.profiler.start_trace`'s `profiler_options`), the HLO
        of every live executable exported beside the trace where `hlo` asks it: XProf's reports attribute
        device time to HLO by it, and a profile-guided compile reads its modules. A capture read for its
        trace alone exports none (a run's own window, `dew.training.profiling.owned_capture`; row 15450):
        it cost 0.95 s and 3.4 MB for a 4-layer decoder's fit that had evaluated and sampled first (RTX
        4080), and 400 unrelated compiled programs made a CPU capture of small work take 15 s and 75 MB."""
        options = jax.profiler.ProfileOptions()
        options.host_tracer_level = self.host_tracer_level
        options.python_tracer_level = self.python_tracer_level
        options.enable_hlo_proto = hlo
        if jax.default_backend() == "tpu":
            options.advanced_configuration = {"tpu_trace_mode": "TRACE_COMPUTE_AND_SYNC"}
        elif is_gpu(jax.default_backend()):
            options.advanced_configuration = {"gpu_max_activity_api_events": self.activity_cap}
        return options


def active_profile() -> Profiler | None:
    """The explicitly enabled process-local profiler, or None."""
    owner = _active
    return owner if owner is not None and owner._phase == "running" else None


@contextmanager
def cupti_scope(*, reading: bool = False, finalize: Callable[[], None] | None = None) -> Iterator[None]:
    """Share one process attachment across open timers and their reads.

    Only one measurement can be in flight. Release the lock while it waits for the device so another
    thread can leave its session. A capture or an external subscriber can take over between reads.
    """
    global _timers, _reading, _detach
    with _lifecycle:
        if reading:
            if _active is not None:
                raise CuptiHeld(f"the profile capture at {_active.directory} holds CUPTI")
            if _reading:
                raise CuptiHeld("another device timing is reading CUPTI")
            _reading = True
            if finalize is not None:
                _detach = finalize
        _timers += 1
    try:
        yield
    except CuptiHeld:
        if reading:
            with _lifecycle:
                _detach = None
        raise
    finally:
        with _lifecycle:
            if reading:
                _reading = False
            _timers -= 1
            if not _timers and _detach is not None:
                release, _detach = _detach, None
                release()


def _drain() -> None:
    """Wait for the work in flight: every live array, then the effects. An array one of whose buffers its
    holder deleted (a shard's, a donation's) is deleted whole and lists as live no more (jax 0.12.1), so
    none of them raises."""
    jax.block_until_ready(jax.live_arrays())
    jax.effects_barrier()


COMMAND_BUFFERS = (
    "no device time is attributed to HLO ops (reports/hlo_stats.json): the kernels XLA ran as CUDA "
    f"command buffers stay under their module. Profile with XLA_FLAGS={UNGRAPHED_FLAG} for op-level "
    "reports, and time runs without it")


def process_directory(directory: Path) -> Path:
    """Where this process's captures under `directory` go: `directory` itself, or in a pool of processes
    `process-<rank>` within it, since each process captures its own devices."""
    return directory if jax.process_count() == 1 else directory / f"process-{jax.process_index()}"


def report_table(path: Path, index: int = 0) -> tuple[list[str], list[dict[str, JSON]]]:
    """The `index`-th DataTable of an exported XProf report (`reports/hlo_stats.json`,
    `framework_op_stats.json`, ...): its column ids, and its rows as values by column.
    A report that is absent or holds no such table has neither."""
    exported = json.loads(path.read_text()) if path.exists() else []
    tables = exported if isinstance(exported, list) else [exported]
    if index >= len(tables) or not isinstance(tables[index], dict) or "cols" not in tables[index]:
        return [], []
    columns = [column.get("id") for column in tables[index]["cols"]]
    return columns, [{name: (cell.get("v") if isinstance(cell, dict) else cell)
                      for name, cell in zip(columns, row["c"], strict=False)}
                     for row in tables[index].get("rows", [])]


def program_kernels(capture: Path, programs: Sequence[str]) -> dict[str, list[dict[str, JSON]]]:
    """A capture's kernels (one of `Profiler.captures`; XProf's kernel_stats, `report_table`), each row
    filed under the first of `programs`, in their order, whose name its op name holds: the jitted program
    it ran in, which XProf's `op_name` begins with (`jit(<name>)/...`), so callers name each program for
    what it runs (`fn.__name__`). The order decides between names one holds another of (`step` before
    `step_eval` files both under `step`). The rest go under `''`; each list by total time, longest first.
    A capture whose export failed has no kernel_stats: FileNotFoundError naming it."""
    stats = capture / "reports" / "kernel_stats.json"
    if not stats.is_file():
        raise FileNotFoundError(f"capture {capture} has no kernel_stats report (its manifest's "
                                "capture_errors and export_status say why)")
    _, rows = report_table(stats)
    found: dict[str, list[dict[str, JSON]]] = {name: [] for name in (*programs, "")}
    for row in rows:
        op = str(row.get("op_name") or "")
        owner = next((name for name in programs if name in op), "")
        found[owner].append(row)
    for kernels in found.values():
        kernels.sort(key=lambda row: -float(str(row.get("total_duration_us") or 0)))
    return found


UNKNOWN_ATTRIBUTION = "unknown: hlo_stats has no hlo_op_name column"
"""What a GPU capture's manifest says of its ops' device time where its hlo_stats names no op
(`op_attribution`)."""


def op_attribution(reports: Path, backend: str) -> str | None:
    """What a capture on `backend` says of the HLO ops its device time is attributed to (`attributed_ops`),
    None where nothing is amiss or it holds no GPU (`is_gpu`, XLA's or Rime's plugin's): unknown where its
    hlo_stats names no op (`UNKNOWN_ATTRIBUTION`), and where it attributes time to none, why: XLA's CUDA
    command buffers on XLA's own GPU client (`COMMAND_BUFFERS`), which its flag turns off, else the backend
    named, whose launches XProf states no op of."""
    if not is_gpu(backend):
        return None
    attributed = attributed_ops(reports)
    if attributed is None:
        return UNKNOWN_ATTRIBUTION
    if attributed:
        return None
    return (COMMAND_BUFFERS if backend in XLA_GPU_PLATFORMS else
            f"no device time is attributed to HLO ops (reports/hlo_stats.json) on {backend}, whose launches "
            "XProf names no op of")


def attributed_ops(reports: Path) -> int | None:
    """How many HLO ops XProf's hlo_stats in `reports` attributes device time
    to, not counting whole modules (`XlaModule`), as it reports kernels run as
    a command buffer; None where it has no hlo_op_name column to tell by."""
    columns, rows = report_table(reports / "hlo_stats.json")
    if "hlo_op_name" not in columns:
        return None
    return sum(not str(row.get("hlo_op_name") or "").startswith("XlaModule") for row in rows)


def _reports(directory: Path, converter: _Converter, metadata: dict[str, JSON]) -> None:
    from dew.telemetry.trace import host_traces

    paths = host_traces(directory, "plugins/profile/*")
    failures: list[Exception] = []
    records: list[JSON] = []
    metadata["reports"] = records
    reports = directory / "reports"
    reports.mkdir()
    if not paths:
        failures.append(RuntimeError("JAX capture produced no native XPlane files"))
    sessions = sorted({path.parent for path in paths})
    for index, session in enumerate(sessions):
        hosts = [str(path) for path in paths if path.parent == session]
        try:
            tools = converter.xspace_to_tool_names(hosts)
            if not tools:
                raise RuntimeError("Native XProf tool discovery returned no tools")
        except Exception as error:
            records.append({"session": str(session.relative_to(directory)),
                            "status": "error", "error": str(error)})
            failures.append(error)
            continue
        for tool in tools:
            record: dict[str, JSON] = {"tool": tool, "session": str(session.relative_to(directory))}
            records.append(record)
            if tool in ("graph_viewer", "memory_viewer", "trace_viewer@", "trace_viewer"):
                record.update(
                    status="interactive", reason="Use the native XProf viewer and retained trace/HLO files"
                )
                continue
            if not tool or any(
                character not in "abcdefghijklmnopqrstuvwxyz0123456789_" for character in tool
            ):
                error = ValueError(f"Unexpected native tool name: {tool!r}")
                record.update(status="error", error=str(error))
                failures.append(error)
                continue
            groups = [[host] for host in hosts] if tool == "memory_profile" else [hosts]
            artifacts: list[JSON] = []
            record["artifacts"] = artifacts
            record["status"] = "completed"
            for host_index, group in enumerate(groups):
                try:
                    payload, mime = converter.xspace_to_tool_data(group, tool, {})
                    if payload is None:
                        record.update(status="unavailable", reason="Native converter returned no data")
                        continue
                    if not isinstance(payload, (bytes, str)):
                        raise TypeError(
                            f"Native {tool} returned {type(payload).__name__}; expected bytes or str"
                        )
                    extension = {"application/json": ".json", "text/html": ".html",
                                 "text/plain": ".txt", "application/octet-stream": ".bin"}.get(mime, ".bin")
                    suffix = (f"-session-{index}" if len(sessions) > 1 else "")
                    suffix += f"-host-{host_index}" if len(groups) > 1 else ""
                    destination = reports / (tool + suffix + extension)
                    destination.write_bytes(payload.encode("utf-8") if isinstance(payload, str) else payload)
                    artifacts.append(str(destination.relative_to(directory)))
                    record["content_type"] = mime
                except Exception as error:
                    record.update(status="error", error=str(error))
                    failures.append(error)
    attribution = op_attribution(reports, str(metadata.get("backend", "")))
    if attribution is not None:
        metadata["op_attribution"] = attribution
        if attribution != UNKNOWN_ATTRIBUTION:
            _logger.warning("Profile %s: %s", directory, attribution)
    _manifest(directory, metadata, failures)


def _manifest(directory: Path, metadata: dict[str, JSON], failures: list[Exception]) -> None:
    """Write `directory`'s manifest, naming every file it holds, and raise the export's `failures`."""
    written: list[JSON] = [str(path.relative_to(directory))
                           for path in sorted(directory.rglob("*")) if path.is_file()]
    metadata["artifacts"] = written
    metadata["export_status"] = "failed" if failures else "completed"
    (directory / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    if failures:
        raise ExceptionGroup("Native profile report export failed", failures)


class Profiler:
    """Captures a JAX profile of this process, as a context manager or through
    `start` and `stop`.

    One profiler can capture more than once. Each `start` creates a new
    capture directory under `directory`. Without a directory, the first start
    creates a temporary one, which is kept after the run. A capture covers
    only this process, so other processes must start their own. Starting and
    stopping wait for the work on JAX's default backend to finish, without
    copying array values to the host. Only one capture can run in a process
    at a time, and `start` raises `RuntimeError` while another is running.

    A capture includes the HLO of every executable alive in the process, not
    only of the work it traced, and `stop` exports all of it. The op_profile,
    hlo_stats and roofline_model reports are built from that HLO and come out
    nearly empty without it. In a training run's window this costs little.
    A long-lived process that has compiled many other programs pays for each
    of them, so there pass `options` with `enable_hlo_proto` off when the
    trace and kernel reports are enough.

    On a GPU the reports also come out empty for work that already ran before
    the capture, as a Trainer's profile window does: XLA runs a step's
    kernels as CUDA command buffers, and their device time is attributed to
    their module, not their ops (on JAX 0.11.2 an RTX 4080's warmed step
    named no op; 63 when its first run fell inside the capture; 166 with
    command buffers off). XLA means to run command buffers op by op while a
    profiling session is active (command_buffer_thunk.cc, ExecuteOnStream),
    and here does not; why is open, and tools/gpu_profile_check.py records
    whether it does on every GPU session. The manifest's `op_attribution`
    then says so and a warning names the fix, profiling with
    `benchmark.UNGRAPHED_FLAG` in XLA_FLAGS; time runs without that flag,
    since launching kernels one by one costs time. Where hlo_stats has
    no column naming the ops, `op_attribution` records that it could not tell.

    A capture whose reader reads its trace alone (`dew.telemetry.trace`), as a
    benchmark's device timeline or XLA's profile-guided latency estimates do,
    takes `reports=False`: it needs no XProf, and its stop writes its manifest
    alone, not the reports, whose conversion takes minutes for a training
    window's capture (row 2017).
    """

    def __init__(self, directory: str | os.PathLike[str] | None = None, *,
                 options: jax.profiler.ProfileOptions | None = None, reports: bool = True) -> None:
        self._directory = None if directory is None else Path(directory)
        self._options = options
        self._reports = reports
        self._capture: Path | None = None
        self._converter: _Converter | None = None
        self._session: jax.profiler.ProfileSession | None = None
        """The trace this profiler started, JAX's own session, which it stops: never a trace another owner
        started in its process (`jax.profiler.stop_trace` stops whichever is running, row 3455)."""
        self._metadata: dict[str, JSON] = {}
        self._temporary = directory is None
        self._phase: Literal["starting", "running", "stopping"] | None = None
        self._captures: list[Path] = []

    @property
    def directory(self) -> Path | None:
        return self._directory

    @property
    def captures(self) -> tuple[Path, ...]:
        """The capture directories this profiler's stops exported, in order: each holds its manifest and
        its `reports/` (`report_table`, `program_kernels`). Where an export failed (the manifest's
        `capture_errors`, `export_status`) reports/ may lack a report."""
        return tuple(self._captures)

    def region(self, name: str) -> AbstractContextManager[None]:
        """Return a context manager that marks a named span in the trace while
        this profiler is capturing.

        Wrap the work whose device and host time should show under `name`.
        Outside a capture the span does nothing, so the same code runs
        unprofiled without a branch at every call site.
        """
        if not self.running:
            return nullcontext()
        return jax.profiler.TraceAnnotation(name)

    @property
    def running(self) -> bool:
        return active_profile() is self

    def start(self) -> Self:
        global _active, _detach
        with _lifecycle:
            if _active is not None:
                raise ProfileRunning("A Dew profile is already running in this process")
            if _reading:
                raise ProfileRunning("A device timing is using CUPTI in this process")
            _detach = None
            _active = self
            self._phase = "starting"
        session: jax.profiler.ProfileSession | None = None
        try:
            converter = require_profile_support() if self._reports else None
            backend = jax.default_backend()
            options = CaptureOptions().profile_options() if self._options is None else self._options
            _drain()
            if self._directory is None:
                self._directory = Path(tempfile.mkdtemp(prefix="dew-profile-"))
            self._directory = self._directory.expanduser().resolve()
            root = process_directory(self._directory)
            count, rank = jax.process_count(), jax.process_index()
            root.mkdir(parents=True, exist_ok=True)
            capture = Path(tempfile.mkdtemp(prefix="capture-", dir=root))
            metadata: dict[str, JSON] = {
                "versions": {name: version(name)
                             for name in ("jax", "jaxlib", *(("xprof",) if self._reports else ()))},
                "backend": backend, "devices": [str(device) for device in jax.local_devices()],
                "device_kinds": [device.device_kind for device in jax.local_devices()],
                "process_index": rank, "process_count": count,
                "scope": "process-local; default-backend drain; no distributed barrier",
                "default_matmul_precision": jax.config.jax_default_matmul_precision,
                "jax_enable_x64": jax.config.jax_enable_x64,
                "options": {"host_tracer_level": options.host_tracer_level,
                            "python_tracer_level": options.python_tracer_level,
                            "enable_hlo_proto": options.enable_hlo_proto,
                            "advanced_configuration": options.advanced_configuration},
                "XLA_FLAGS": os.environ.get("XLA_FLAGS"),
                "view_command": "xprof --logdir=" + shlex.quote(str(capture)),
            }
            session = jax.profiler.start_trace(capture, profiler_options=options)
            with _lifecycle:
                self._capture, self._converter, self._metadata = capture, converter, metadata
                self._session = session
                self._phase = "running"
        except BaseException as primary:
            try:
                if session is not None:
                    try:
                        session.stop()
                    except BaseException as cleanup:
                        primary.add_note(f"Owned profile start cleanup failed: {cleanup}")
            finally:
                self._released()
            raise
        return self

    def stop(self, *, wait: bool = True) -> None:
        """Stop the capture and export its reports and manifest: at once, or where not `wait`, in a process
        of its own beside the caller's work (`dew.telemetry.export`), the capture already stopped, which
        `exported` waits for. A training run's window stops so, since converting a capture takes far longer
        than the steps it traced (row 2017: minutes for a 3-step window). A stop that failed exports at
        once, so its manifest records why, as it raises."""
        self._stop("completed", wait=wait)

    def _released(self) -> None:
        """Hold no capture, so another profiler may start one in this process."""
        global _active
        with _lifecycle:
            _active = None
            self._phase = None
            self._capture = None
            self._converter = None
            self._session = None
            self._metadata = {}

    def _stop(self, body: str, *, wait: bool = True) -> None:
        failures: list[BaseException] = []
        with _lifecycle:
            if _active is not self or self._phase != "running":
                raise RuntimeError("This profiler does not own a running capture")
            self._phase = "stopping"
            capture, converter, metadata = self._capture, self._converter, self._metadata
            session = self._session
        assert session is not None
        try:
            try:
                _drain()
            except BaseException as error:
                failures.append(error)
            try:
                session.stop()
            except BaseException as error:
                failures.append(error)
        finally:
            self._released()
        assert capture is not None
        self._captures.append(capture)
        metadata["body_status"] = body
        if self._temporary:
            _logger.info("Profile saved under %s", self._directory)
        # A capture without reports writes its manifest alone, at once.
        if wait or failures or converter is None:
            _export(capture, converter, metadata, failures)
            return
        # A fresh interpreter of the exporter alone, never the caller's program again: the conversion reads
        # and writes on its own, and holds no lock the caller's steps take (the converter's native calls
        # may hold the GIL throughout). It reads files alone, so its JAX opens no accelerator, whose
        # memory the run holds; and it imports the Dew this process runs, first on its path.
        source = str(Path(__file__).resolve().parents[2])
        path = os.pathsep.join([source, *filter(None, [os.environ.get("PYTHONPATH")])])
        _exporting[capture] = subprocess.Popen(
            [sys.executable, "-m", "dew.telemetry.export", str(capture), json.dumps(metadata)],
            env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": path})

    def __enter__(self) -> Self:
        return self.start()

    def __exit__(self, exc_type: type[BaseException] | None,
                 exc: BaseException | None, traceback: TracebackType | None) -> None:
        if self.running:
            try:
                self._stop("failed" if exc is not None else "completed")
            except BaseException as error:
                if exc is None:
                    raise
                exc.add_note(f"Profile cleanup/report failure: {error}")


_exporting: dict[Path, subprocess.Popen[bytes]] = {}
"""The captures a stop left exporting in a process of their own (`Profiler.stop`), until `exported`."""


def exported(directory: str | os.PathLike[str] | None = None) -> None:
    """Wait for the exports `Profiler.stop` left running in processes of their own, of every capture or of
    those under `directory`, refusing any that failed: what reads a capture's reports and manifest reads
    them after this (`dew.training.profiling.ProfileReport`)."""
    root = None if directory is None else Path(directory).expanduser().resolve()
    waited = [capture for capture in _exporting if root is None or capture.is_relative_to(root)]
    failed = []
    for capture in waited:
        code = _exporting.pop(capture).wait()
        if code:
            failed.append(f"{capture} (exit {code}; its manifest records why)")
    if failed:
        raise RuntimeError("Profile export failed for " + ", ".join(failed))


class ExportFailed(ExceptionGroup):
    """A capture stopped as it should and its reports or manifest could not be written: what it traced is
    in its directory, what reads it lacks."""


def _export(capture: Path, converter: _Converter | None, metadata: dict[str, JSON],
            failures: list[BaseException]) -> None:
    """Export a stopped `capture`: its status from what it holds (`held_back`), its native reports where
    it has a `converter` and its manifest (`_reports`, `_manifest`), raising every failure of the stop
    (`failures`) and of the export together, or the export's alone as `ExportFailed` where the stop
    failed in nothing."""
    # Its trace read where it stopped cleanly: a trace it cannot read (an OSError past its absence) fails
    # its export, its manifest saying so, which the export writes first (`exported`).
    inspected: list[Exception] = []
    reasons: list[str] = []
    try:
        reasons = [] if failures else held_back(capture, metadata)
    except OSError as error:
        inspected.append(error)
    metadata["capture_status"] = "failed" if failures or inspected else "partial" if reasons else "completed"
    metadata["capture_errors"] = [str(error) for error in [*failures, *inspected]]
    metadata["capture_reasons"] = [*reasons]
    if reasons:
        # A device tracer can decline a subscription without raising from JAX's start_trace.
        _logger.warning("Incomplete profile at %s: %s", capture, "; ".join(reasons))
    stopped = bool(failures)
    try:
        if converter is None:
            metadata["reports"] = []
            _manifest(capture, metadata, [])
        else:
            _reports(capture, converter, metadata)
    except Exception as error:
        if not stopped:
            raise ExportFailed(f"reading {capture}'s trace or writing its reports or manifest failed",
                               [*inspected, error]) from None
        failures.append(error)
    except BaseException as error:
        failures.append(error)
    if failures:
        raise BaseExceptionGroup("Profile cleanup or export failed", [*failures, *inspected])
    if inspected:
        raise ExportFailed(f"reading {capture}'s trace failed", inspected)


def exporting(capture: str, metadata: dict[str, JSON]) -> None:
    """`_export` in an export's own process (`Profiler.stop`, `dew.telemetry.export`), whose exit code says
    whether it failed."""
    _export(Path(capture), require_profile_support(), metadata, [])


def region(name: str) -> AbstractContextManager[None]:
    """Return a context manager that marks a named span in any running capture, Dew's or one JAX opened
    (`jax.profiler.trace`, a profiling server's), and costs a check where none runs (row 15459: only Dew's
    were marked).

    The call site does not need to know whether a profiler is running or
    which one; `with region("input.wait"):` reads the same either way.
    """
    return jax.profiler.TraceAnnotation(name)


__all__ = ["ProfileRunning", "Profiler", "region"]
