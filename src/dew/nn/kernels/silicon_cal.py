"""One-time live GPU online silicon calibration (`probe_node_silicon`) and off-GPU `nvgpu-lean`
top-finalist timing oracle (`oracle_time_finalists`), feeding `rime-facts`'s `NodeSiliconProfile` and
`refine_finalists_with_oracle` on one unified clock and launch-gap basis."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import json
import logging
import os
import pickle
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Callable, Hashable, Mapping, Sequence
from pathlib import Path
from typing import Literal, Protocol

import jax
import jax.export
import jax.numpy as jnp
import numpy as np

from dew import _cache, _cleanup, _devices
from dew._files import write_atomically
from dew._rime import facts as cost
from dew.nn import programs
from dew.nn.kernels import generation, options, targets, tuning

_log = logging.getLogger(__name__)

_HBM_ELEMENTS = 16 * 1024 * 1024  # 64 MiB float32 read + 64 MiB write = 128 MiB streaming copy
_L2_ELEMENTS = 512 * 1024  # 2 MiB float32 fits inside every supported GPU's L2 cache
_L2_ITERS = 16
_GEMM_N = 4096  # 2 * 4096^3 = 137.4 GFLOPs dense BF16 tensor throughput
_PROBE_REPEATS = 3
ORACLE_LOG_SIGMA = 0.05
"""Default log-standard-deviation (~5% MAPE) assigned to `nvgpu-lean` timed-mode cycle readings."""

_ORACLE_CUSTOM_CALLS = ("__gpu$xla.gpu.triton", "__rime$kernel", "rime_ffi")
"""Pallas/Rime custom-call targets allowed through `jax.export` when serializing off-GPU finalists."""


class _DeviceLike(Protocol):
    @property
    def platform(self) -> str: ...
    @property
    def device_kind(self) -> str: ...
    @property
    def local_hardware_id(self) -> int: ...


def _hbm_probe_op(x: jax.Array) -> jax.Array:
    return x + jnp.float32(1.0)


def _l2_probe_op(x: jax.Array) -> jax.Array:
    # Flip-coupled recurrence on 2 MiB prevents register folding while keeping all traffic in L2.
    def body(_, acc):
        return acc * jnp.float32(0.99999) + jnp.flip(acc, 0) * jnp.float32(1e-5)

    return jax.lax.fori_loop(0, _L2_ITERS, body, x)


def _gemm_probe_op(x: jax.Array, y: jax.Array) -> jax.Array:
    return x @ y


def attached_gpu(device: _DeviceLike) -> bool:
    """Whether `device` is an attached physical GPU (excluding compile-only `cuda`/`rime_cuda` handles,
    which carry a `compile_only_runtime` client and cannot execute live probes)."""
    if not _devices.is_gpu(device.platform):
        return False
    return _devices.attached(device) if isinstance(device, jax.Device) else True


def device_bus_id(device: _DeviceLike) -> str | None:
    """PCI bus id of an attached concrete `jax.Device` GPU (`None` on non-GPU, compile-only, or mocks)."""
    if not isinstance(device, jax.Device) or not attached_gpu(device):
        return None
    try:
        return _devices.gpu_place(device.local_hardware_id)
    except RuntimeError as err:
        _log.debug("could not resolve PCI bus id for GPU %s (%s)", device.local_hardware_id, str(err))
        return None


def load_cached_silicon_profile(
    device_kind: str, *, bus_id: str | None = None
) -> cost.NodeSiliconProfile | None:
    """Load this host's cached `NodeSiliconProfile` if present and valid."""
    path = _cache.silicon_profile_path(device_kind, bus_id=bus_id)
    if not path.is_file():
        return None
    try:
        loaded = cost.NodeSiliconProfile.from_dict(json.loads(path.read_text()))
    except (OSError, ValueError, TypeError) as err:
        _log.debug("ignoring unreadable cached silicon profile at %s (%s)", path, str(err))
        return None
    if loaded.sku != cost.sku_for_device(device_kind, pinned_only=True):
        return None
    return loaded


def _save_silicon_profile(
    device_kind: str, profile: cost.NodeSiliconProfile, *, bus_id: str | None = None
) -> None:
    path = _cache.silicon_profile_path(device_kind, bus_id=bus_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(str(path), json.dumps(profile.to_dict(), sort_keys=True).encode())
    except OSError as err:
        _log.debug("could not persist silicon profile at %s (%s)", path, str(err))


def _median_kernel_seconds(timer, fn: Callable, *args, evicted: bool, repeats: int) -> float | None:
    times_ms: list[float] = []
    for _ in range(repeats):
        kernels = timer.kernels(fn, *args, evicted=evicted)
        total_ms = sum(k.milliseconds for k in kernels)
        if total_ms > 0.0:
            times_ms.append(total_ms)
    if not times_ms:
        return None
    return statistics.median(times_ms) * 1e-3


def probe_node_silicon(
    device: _DeviceLike | None = None,
    *,
    force: bool = False,
    read_clock: Callable[[], int | None] | None = None,
    bus_id: str | None = None,
    timing: Callable | None = None,
    use_cache: bool = True,
) -> cost.NodeSiliconProfile | None:
    """One-time ~1-2 s live GPU silicon calibration probe measuring sustained SM clock, HBM streaming
    bandwidth, L2 cache bandwidth, and dense BF16 tensor throughput via CUPTI `device_time` (retaining
    pinned hardware `launch.kernelGapPs` from catalog facts), persisted per `(host, device_kind,
    pci_bus_id)` in Dew's local cache.

    Returns `None` on non-GPU or unpinned devices; degrades cleanly to validated NVML SM-clock
    calibration (or catalog defaults if idle clock is out of range) when CUPTI is held (`CuptiHeld`)."""
    from jax.extend.backend import get_default_device

    from dew.telemetry.benchmark import CuptiHeld, NoKernels, device_time

    target_device: _DeviceLike = get_default_device() if device is None else device
    if not attached_gpu(target_device):
        return None
    kind = target_device.device_kind
    sku = cost.sku_for_device(kind, pinned_only=True)
    if sku is None:
        return None
    resolved_bus = device_bus_id(target_device) if bus_id is None else bus_id
    if use_cache and not force:
        cached = load_cached_silicon_profile(kind, bus_id=resolved_bus)
        if cached is not None:
            return cached

    timer_factory = device_time if timing is None else timing
    dram_bps: float | None = None
    l2_bps: float | None = None
    tensor_fps: float | None = None
    clocks_mhz: list[float] = []
    device_ctx = (
        jax.default_device(target_device)
        if isinstance(target_device, jax.Device)
        else contextlib.nullcontext()
    )

    try:
        with device_ctx, timer_factory() as timer:
            hbm_buf = jnp.ones((_HBM_ELEMENTS,), jnp.float32)
            hbm_s = _median_kernel_seconds(
                timer, _hbm_probe_op, hbm_buf, evicted=True, repeats=_PROBE_REPEATS
            )
            if hbm_s is not None and hbm_s > 0.0:
                dram_bps = (2.0 * _HBM_ELEMENTS * 4.0) / hbm_s

            l2_buf = jnp.ones((_L2_ELEMENTS,), jnp.float32)
            l2_s = _median_kernel_seconds(
                timer, _l2_probe_op, l2_buf, evicted=False, repeats=_PROBE_REPEATS
            )
            if l2_s is not None and l2_s > 0.0:
                l2_bps = (2.0 * _L2_ITERS * _L2_ELEMENTS * 4.0) / l2_s

            a = jnp.ones((_GEMM_N, _GEMM_N), jnp.bfloat16)
            b = jnp.ones((_GEMM_N, _GEMM_N), jnp.bfloat16)
            gemm_times_ms: list[float] = []
            for _ in range(_PROBE_REPEATS):
                kernels = timer.kernels(_gemm_probe_op, a, b, evicted=False)
                total_ms = sum(k.milliseconds for k in kernels)
                if total_ms > 0.0:
                    gemm_times_ms.append(total_ms)
                if (
                    read_clock is not None
                    and (clk := read_clock()) is not None
                    and cost.is_valid_sm_clock(kind, float(clk))
                ):
                    clocks_mhz.append(float(clk))
            if gemm_times_ms:
                tensor_fps = (2.0 * (_GEMM_N ** 3)) / (statistics.median(gemm_times_ms) * 1e-3)
    except (CuptiHeld, NoKernels) as err:
        _log.info("online silicon CUPTI probe skipped on %s (%s); falling back to NVML clock", kind, str(err))
        raw_clk = None if read_clock is None else read_clock()
        return cost.validated_silicon_profile(
            kind, sm_clock_mhz=None if raw_clk is None else float(raw_clk)
        )

    if (
        not clocks_mhz
        and read_clock is not None
        and (clk := read_clock()) is not None
        and cost.is_valid_sm_clock(kind, float(clk))
    ):
        clocks_mhz.append(float(clk))
    measured_clock = statistics.median(clocks_mhz) if clocks_mhz else None
    profile = cost.validated_silicon_profile(
        kind,
        sm_clock_mhz=measured_clock,
        dram_bytes_per_s=dram_bps,
        l2_bytes_per_s=l2_bps,
        tensor16_flops_per_s=tensor_fps,
    )
    if profile is not None and use_cache:
        _save_silicon_profile(kind, profile, bus_id=resolved_bus)
    return profile


def _device_ns_to_cycles(
    delta_ns: int, sim_clock_mhz: float, launch_count: int, spec_launch_gap_s: float
) -> int:
    """Convert `nvgpuLeanDeviceNs` elapsed simulated nanoseconds (which include each launch's
    `launch.kernelGapPs`) into pure device execution cycles at `sim_clock_mhz` for `OracleTiming`."""
    total_s = max(0.0, float(delta_ns) * 1e-9)
    work_s = max(total_s - max(0, int(launch_count)) * max(0.0, float(spec_launch_gap_s)), 0.0)
    return max(1, round(work_s * sim_clock_mhz * 1e6))


_ORACLE_OFF_VALUES = frozenset({"0", "false", "off", "no"})
_ORACLE_ON_VALUES = frozenset({"1", "true", "on", "yes"})
_ORACLE_AUTO_VALUES = frozenset({"", "auto"})


def _oracle_env_mode() -> Literal["off", "on", "auto"]:
    """Parse `DEW_NVGPU_ORACLE` into explicit `'off'`, `'on'`, or `'auto'` before probing or launching
    `nvgpu-lean` (row 19167)."""
    raw = os.environ.get("DEW_NVGPU_ORACLE", "")
    normalized = raw.strip().lower()
    if normalized in _ORACLE_AUTO_VALUES:
        return "auto"
    if normalized in _ORACLE_OFF_VALUES:
        return "off"
    if normalized in _ORACLE_ON_VALUES:
        return "on"
    raise ValueError(
        f"DEW_NVGPU_ORACLE must be 'auto', 'on', or 'off' (or 1/0/true/false), got {raw!r}"
    )


def oracle_target_mismatch(target: targets.GpuTarget) -> str | None:
    """Return an explicit reason if `nvgpu-lean`'s catalog SKU does not match `target`'s hardware
    properties (generation, multiprocessor count, shared memory limit), else `None` (row 19164)."""
    sku = cost.sku_for_device(target.device_kind, pinned_only=True)
    if sku is None:
        return f"no pinned nvgpu-lean SKU for device kind {target.device_kind!r}"
    catalog = generation.gpu_target(target.device_kind)
    if target.generation != catalog.generation:
        return (
            f"target generation {target.generation!r} disagrees with nvgpu-lean {sku} "
            f"catalog ({catalog.generation!r})"
        )
    if (
        target.multiprocessors is not None
        and catalog.multiprocessors is not None
        and target.multiprocessors != catalog.multiprocessors
    ):
        return (
            f"target multiprocessors={target.multiprocessors} disagrees with nvgpu-lean {sku} "
            f"catalog ({catalog.multiprocessors})"
        )
    if (
        target.shared_limit is not None
        and catalog.shared_limit is not None
        and target.shared_limit != catalog.shared_limit
    ):
        return (
            f"target shared_limit={target.shared_limit} disagrees with nvgpu-lean {sku} "
            f"catalog ({catalog.shared_limit})"
        )
    return None


def _should_run_oracle(sku: str, nvgpu_home: Path, mode: Literal["off", "on", "auto"]) -> bool:
    if mode == "off" or not (nvgpu_home / "env.sh").is_file():
        return False
    if mode == "on":
        return True
    try:
        from jax.extend.backend import get_default_device

        dev = get_default_device()
        if attached_gpu(dev):
            live_sku = cost.sku_for_device(dev.device_kind, pinned_only=True)
            if live_sku == sku:
                # Physical target GPU is attached; live hardware timing is orders of magnitude faster.
                return False
    except (RuntimeError, ValueError) as err:
        _log.debug("could not inspect default device for nvgpu-lean oracle gating (%s)", str(err))
    return True


def oracle_enabled_for(
    target_or_kind: targets.GpuTarget | str, *, nvgpu_home: str | Path | None = None
) -> bool:
    """Whether off-GPU `nvgpu-lean` finalist refinement is active for `target_or_kind`."""
    mode = _oracle_env_mode()
    if mode == "off":
        return False
    target = generation.gpu_target(target_or_kind) if isinstance(target_or_kind, str) else target_or_kind
    home_raw = os.environ.get("NVGPU_LEAN_HOME") if nvgpu_home is None else str(nvgpu_home)
    if not home_raw:
        return False
    if (mismatch := oracle_target_mismatch(target)) is not None:
        if (Path(home_raw) / "env.sh").is_file():
            _log.warning("nvgpu-lean finalist oracle unavailable for %r: %s", target, mismatch)
        return False
    sku = cost.sku_for_device(target.device_kind, pinned_only=True)
    assert sku is not None
    return _should_run_oracle(sku, Path(home_raw), mode)


def _export_candidate(
    timed: Callable,
    specs: Sequence[jax.ShapeDtypeStruct],
    *,
    export_platforms: tuple[str, ...],
    target: targets.GpuTarget | None = None,
    placed: tuning.Placement | None = None,
    kind: str | None = None,
) -> bytes:
    """Export one runnable finalist candidate (preserving admitted `target`, placement assumptions,
    hooks, reverse-mode pullbacks, and admitted replays) to serialized StableHLO without concrete
    parent device allocations."""
    checks = tuple(jax.export.DisabledSafetyCheck.custom_call(name) for name in _ORACLE_CUSTOM_CALLS)
    placed_specs = tuple(specs)
    # On the assumed GPU's mesh alone (`programs.meshless`), where its target names one.
    placing: tuple[Callable[[], contextlib.AbstractContextManager[None]], ...] = ()
    if "cuda" in export_platforms:
        resolved = (
            target
            if target is not None
            else (
                placed.assumption.target
                if placed is not None
                and placed.assumption is not None
                and placed.assumption.target is not None
                else generation.gpu_target(kind)
            )
        )
        if generation.capability(resolved.generation) is not None and resolved.shared_limit is not None:
            mesh = generation.gpu_mesh(jax.sharding.AbstractMesh((1,), ("launch",)), resolved)
            sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
            placed_specs = tuple(
                jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=sharding) for s in specs
            )
            assumption = placed.assumption if placed is not None else None
            if assumption is not None and assumption.target == resolved:
                assuming = functools.partial(generation.reassumed, assumption)
            else:
                portable = assumption.portable if assumption is not None else False
                assuming = functools.partial(generation.assumed, resolved, portable=portable)
            placing = (assuming, functools.partial(jax.sharding.use_abstract_mesh, mesh))

    def exported() -> jax.export.Exported:
        return jax.export.export(
            options.owned_program(timed)._jitted(),
            platforms=export_platforms,
            disabled_checks=checks,
        )(*placed_specs)

    return bytes((programs.meshless(exported, within=placing) if placing else exported()).serialize())


class _AvalLike(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...
    @property
    def dtype(self) -> np.dtype: ...


def _write_operand_recipe(op: tuning.KernelOp | None, work_root: Path) -> Path | None:
    """Serialize `op`'s benchmark-input recipe (stripping unpicklable hook/vjp callables) so the
    subprocess worker runs the exact same `op.operands(specs, 0)` without parent device allocations."""
    if op is None or "<locals>" in type(op).__qualname__:
        return None
    field_names = {f.name for f in dataclasses.fields(op)}
    clears = {name: None for name in (*op.HOOKS, "config", "vjp") if name in field_names}
    stripped = dataclasses.replace(op, **clears) if clears else op
    recipe_path = work_root / "operand_op.pkl"
    recipe_path.write_bytes(pickle.dumps(stripped, protocol=pickle.HIGHEST_PROTOCOL))
    return recipe_path


def _load_operand_recipe(spec: Mapping[str, object]) -> tuning.KernelOp | None:
    """Reconstruct the `KernelOp` operand recipe serialized by `_write_operand_recipe`."""
    if isinstance(raw_path := spec.get("op_pickle"), str) and raw_path:
        loaded = pickle.loads(Path(raw_path).read_bytes())
        if isinstance(loaded, tuning.KernelOp):
            return loaded
    return None


def _draw_worker_operands(
    operand_op: tuning.KernelOp | None, in_avals: Sequence[_AvalLike]
) -> list[jax.Array]:
    """Draw benchmark arrays matching `in_avals` inside the oracle subprocess via `op.operands`."""
    specs = [jax.ShapeDtypeStruct(aval.shape, aval.dtype) for aval in in_avals]
    if operand_op is not None:
        return operand_op.operands(specs, 0)
    return tuning.KernelOp.operands(object.__new__(tuning.KernelOp), specs, 0)


def _parse_oracle_timings(
    stdout: str, valid_chosen: Sequence[Hashable]
) -> dict[Hashable, tuple[int, float, float]] | None:
    """Parse the final `NVGPU_ORACLE` JSON payload emitted by the simulator worker."""
    for line in reversed(stdout.splitlines()):
        if not line.startswith("NVGPU_ORACLE "):
            continue
        try:
            parsed = json.loads(line[len("NVGPU_ORACLE "):])
        except json.JSONDecodeError:
            continue
        out: dict[Hashable, tuple[int, float, float]] = {}
        for row in parsed.get("timings", ()):
            candidate_pos, cycles = int(row[0]), int(row[1])
            sim_clk, log_sig = float(row[2]), float(row[3])
            if (
                0 <= candidate_pos < len(valid_chosen)
                and cycles > 0
                and sim_clk > 0.0
                and log_sig > 0.0
            ):
                out[valid_chosen[candidate_pos]] = (cycles, sim_clk, log_sig)
        return out or None
    return None


def _run_oracle_subprocess(
    cmd: Sequence[str],
    env: Mapping[str, str],
    *,
    budget: float,
    sku: str,
    work_root: Path,
) -> tuple[bool, str | None]:
    """Run the oracle worker inside a managed `_cleanup` process group, stopping all descendants
    on every exit and returning `(retain_dir, stdout_on_success)` (row 19238)."""
    proc: subprocess.Popen | None = None
    retain_dir = False
    stdout: str | None = None
    stderr = ""
    try:
        proc = _cleanup.start(
            cmd,
            env=dict(env),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        stdout, stderr = proc.communicate(timeout=budget)
    except (OSError, subprocess.TimeoutExpired) as err:
        _log.warning("nvgpu-lean finalist oracle failed for %s (%s)", sku, str(err))
        stdout = None
    finally:
        if proc is not None:
            survivors = _cleanup.stop([proc], grace=2.0)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
            if survivors:
                retain_dir = True
                _log.warning(
                    "nvgpu-lean finalist oracle left surviving processes %s; retaining %s",
                    survivors,
                    work_root,
                )
    if stdout is None or proc is None:
        return retain_dir, None
    if proc.returncode != 0:
        _log.warning(
            "nvgpu-lean finalist oracle exited %d for %s: %s",
            proc.returncode,
            sku,
            (stderr or stdout).strip()[-400:],
        )
        return retain_dir, None
    return retain_dir, stdout


def oracle_time_finalists(
    timed_by_cfg: Mapping[Hashable, Callable | None],
    specs: Sequence[jax.ShapeDtypeStruct],
    finalists: Sequence[Hashable],
    *,
    kind: str | None = None,
    target: targets.GpuTarget | None = None,
    placed: tuning.Placement | None = None,
    op: tuning.KernelOp | None = None,
    launch_counts: Mapping[Hashable, int] | None = None,
    max_finalists: int | None = None,
    timeout_s: float | None = None,
    nvgpu_home: str | Path | None = None,
    export_platforms: tuple[str, ...] = ("cuda",),
) -> dict[Hashable, tuple[int, float, float]] | None:
    """Time shortlisted candidates on `nvgpu-lean`'s cycle-level simulator by exporting each
    candidate's exact runnable program (preserving admitted `target`, placement assumptions, hooks,
    and replays) over abstract `specs`, returning `{config: (cycles, sim_clock_mhz, log_sigma)}` for
    `dew._rime.facts.refine_finalists_with_oracle`."""
    resolved_target = target if target is not None else generation.gpu_target(kind)
    if len(finalists) < 2 or not oracle_enabled_for(resolved_target, nvgpu_home=nvgpu_home):
        return None
    sku = cost.sku_for_device(resolved_target.device_kind, pinned_only=True)
    assert sku is not None
    home = Path(os.environ["NVGPU_LEAN_HOME"] if nvgpu_home is None else str(nvgpu_home))

    window = finalists if max_finalists is None else finalists[:max_finalists]
    chosen = [cfg for cfg in window if timed_by_cfg.get(cfg) is not None]
    if len(chosen) < 2:
        return None
    budget = float(os.environ.get("DEW_NVGPU_ORACLE_TIMEOUT", "180")) if timeout_s is None else timeout_s
    work_root = Path(tempfile.mkdtemp(prefix="dew-nvgpu-oracle-"))
    retain_dir = False
    try:
        program_files: list[str] = []
        valid_chosen: list[Hashable] = []
        counts: list[int] = []
        for candidate_pos, cfg in enumerate(chosen):
            timed = timed_by_cfg[cfg]
            assert timed is not None
            try:
                raw = _export_candidate(
                    timed, specs, export_platforms=export_platforms, target=resolved_target, placed=placed,
                )
            except (TypeError, ValueError, RuntimeError, NotImplementedError) as err:
                _log.debug("skipping unexportable nvgpu-lean finalist %r (%s)", cfg, str(err))
                continue
            prog_path = work_root / f"cand_{candidate_pos}.bin"
            prog_path.write_bytes(raw)
            program_files.append(str(prog_path))
            valid_chosen.append(cfg)
            counts.append(max(1, int(launch_counts.get(cfg, 1))) if launch_counts is not None else 1)
        if len(valid_chosen) < 2:
            return None
        recipe_path = _write_operand_recipe(op, work_root)
        spec_payload: dict[str, object] = {
            "sku": sku,
            "programs": program_files,
            "launch_counts": counts,
        }
        if recipe_path is not None:
            spec_payload["op_pickle"] = str(recipe_path)
        spec_path = work_root / "spec.json"
        spec_path.write_text(json.dumps(spec_payload))
        env = {
            **os.environ,
            "NVGPU_LEAN_HOME": str(home),
            "NVGPU_LEAN_GPU": sku,
            "NVGPU_LEAN_TIMED": "1",
            "JAX_PLATFORMS": "cuda,cpu",
            "DEW_NVGPU_ORACLE": "0",
        }
        cmd = [
            "bash",
            "-lc",
            '. "$NVGPU_LEAN_HOME/env.sh" && exec "$1" -m dew.nn.kernels.silicon_cal --oracle-spec "$2"',
            "nvgpu-oracle",
            sys.executable,
            str(spec_path),
        ]
        retain_dir, stdout = _run_oracle_subprocess(
            cmd, env, budget=budget, sku=sku, work_root=work_root,
        )
        return None if stdout is None else _parse_oracle_timings(stdout, valid_chosen)
    finally:
        if not retain_dir:
            shutil.rmtree(work_root, ignore_errors=True)


def _run_oracle_worker(
    spec_path: Path, *, read_device_ns: Callable[[], int] | None = None,
) -> list[list[float | int]]:
    """Subprocess worker invoked under `NVGPU_LEAN_HOME/env.sh` with `NVGPU_LEAN_TIMED=1`, compiling
    and warming each exported StableHLO finalist before reading `libcuda.so.1::nvgpuLeanDeviceNs`."""
    spec = json.loads(spec_path.read_text())
    sku = str(spec["sku"])
    catalog = cost.NodeSiliconProfile.catalog(sku)
    sim_clock_mhz = float(catalog.spec_clock_mhz)
    spec_gap_s = float(catalog.spec_launch_gap_seconds)
    if read_device_ns is None:
        lib = ctypes.CDLL("libcuda.so.1")
        lib.nvgpuLeanDeviceNs.restype = ctypes.c_uint64
        lib.nvgpuLeanDeviceNs.argtypes = [ctypes.c_int]

        def device_ns() -> int:
            return int(lib.nvgpuLeanDeviceNs(0))
    else:
        device_ns = read_device_ns

    programs = [Path(p) for p in spec["programs"]]
    launch_counts = [int(n) for n in spec.get("launch_counts", [1] * len(programs))]
    operand_op = _load_operand_recipe(spec)
    cached_args: dict[tuple[tuple[tuple[int, ...], str], ...], list[jax.Array]] = {}
    timings: list[list[float | int]] = []
    for candidate_pos, (prog_path, n_launches) in enumerate(zip(programs, launch_counts, strict=True)):
        exported = jax.export.deserialize(bytearray(prog_path.read_bytes()))
        sig = tuple((tuple(aval.shape), str(aval.dtype)) for aval in exported.in_avals)
        if sig not in cached_args:
            cached_args[sig] = _draw_worker_operands(operand_op, exported.in_avals)
        args = cached_args[sig]
        compiled = options.owned_program(exported.call)
        # Compile and warm once so one-time setup runs outside the simulated timing window.
        jax.block_until_ready(compiled(*args))
        before_ns = device_ns()
        jax.block_until_ready(compiled(*args))
        after_ns = device_ns()
        delta_ns = after_ns - before_ns
        if delta_ns > 0:
            cycles = _device_ns_to_cycles(delta_ns, sim_clock_mhz, n_launches, spec_gap_s)
            timings.append([candidate_pos, cycles, sim_clock_mhz, ORACLE_LOG_SIGMA])
    sys.stdout.write("NVGPU_ORACLE " + json.dumps({"sku": sku, "timings": timings}) + "\n")
    sys.stdout.flush()
    return timings


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--oracle-spec":
        _run_oracle_worker(Path(sys.argv[2]))
        sys.exit(0)
    raise SystemExit("usage: python -m dew.nn.kernels.silicon_cal --oracle-spec SPEC.json")
