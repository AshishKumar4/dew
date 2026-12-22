"""An opt-in tuning run (`tune`): every distinct launch a lowering traces (`tuning.seen`), process 0 deciding
each one's config and the others taking it exactly, so every process compiles the same program. With
`measure`, on a GPU the process has to itself (`dew._cache.measures_picks`), every variant of a launch without
a pick compiles on a thread pool and runs alone, its device time read by CUPTI behind an eviction
(`dew.telemetry.benchmark.behind`); the fastest is kept, and a win over the derived config is a gap in the
derivation (`gaps`). The picks persist in their store (`dew.nn.kernels.pick_store`), which a launch reads
without this module: outside a tuning run, nothing here is loaded."""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import json
import logging
import math
import statistics
import time
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax
import tokamax
from jax._src import core as jax_core
from jax.extend import core as jcore
from jax.extend.backend import get_default_device
from tokamax._src import config as tokamax_config

from dew import _cache, _coordination, _records
from dew._records import JSON
from dew.nn import programs
from dew.nn.kernels import generation, targets, tuning_evidence
from dew.nn.kernels.options import UNGRAPHED_OPTIONS, owned_program
from dew.nn.kernels.pick_store import _described, _launch_json, _read, _store, _timings, _timings_json
from dew.nn.kernels.templates import compiling, refusals
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.tuning import (
    _TIMINGS,
    KernelOp,
    Observed,
    Placement,
    Seen,
    Timings,
    Unreadable,
    _identity,
    _key,
    _launch_key,
    _live_bucket,
    _pick,
    _Picks,
    decoded,
    encoded,
    reading,
    seen,
    shapes,
)

if TYPE_CHECKING:
    from rime._rime import ScheduleGraphDict

    from dew._rime import facts as cost
    from dew.nn.kernels.pick_store import _Fresh, _Store
    from dew.nn.kernels.templates import assembled

_log = logging.getLogger(__name__)


REPEATS = 5
"""The timed launches of each config."""

CALIBRATED = 8
"""The configs of a GPU model's family its calibration holds measured beside their prices before it ranks a
sweep (`_ranked`): fewer, and every candidate is measured."""

LIKELY = 0.05
"""The least chance of being the fastest a candidate's calibrated price leaves it for a sweep to measure it
(`_ranked`, rime's `select_candidates`): on the cost-model benchmark's 63 candidate groups (row 17602),
measuring those kept 4.5 of 7.2 a group at a 1.4% mean regret, against 6% trusting the price's pick."""


class Untunable(ValueError):
    """A tuning run (`tune`'s `measure`) of a step none of whose kernel launches is Dew's (`KernelOp`):
    its kernels are another library's, which keep their heuristic, so it could measure no configs."""

    def __init__(self, kernels: tuple[str, ...]):
        named = ", ".join(kernels[:4]) + (", ..." if len(kernels) > 4 else "")
        super().__init__(
            f"tune_kernels measures Dew's own kernel launches, and this step launches none: its kernels "
            f"({named}, each named by its compiler) are another library's, which keep their heuristic. Route "
            "its attention to Dew's template (dew.kernels.use(attention='template'), a run's "
            "diagnostics.kernels) to measure it, or run without tune_kernels.")
        self.kernels = kernels

    def __reduce__(self):
        return type(self), (self.kernels,)


@dataclasses.dataclass(frozen=True)
class Gap:
    """A stored launch whose fastest config is not its derived one: a gap in the derivation, which a
    maintainer fixes for the whole family (kernel-templates.md §7). `derived_ms` is None where the derived
    config did not run."""

    kernel: str
    key: str
    derived: Hashable
    picked: Hashable
    derived_ms: float | None
    picked_ms: float

    @property
    def gain(self) -> float | None:
        """The derived config's time over the pick's."""
        return None if self.derived_ms is None else self.derived_ms / self.picked_ms


def gaps(device_kind: str) -> list[Gap]:
    """The launches stored for GPUs of `device_kind` under this jax whose derived config lost
    (`Gap`), each named once."""
    return _gaps(_read(_cache.kernel_picks_path(device_kind))[0])


def _gaps(stored: _Store) -> list[Gap]:
    found = []
    for launch, entry, timings in stored.values():
        if not timings or "derived" not in entry:
            continue
        try:
            derived = _key(decoded(entry["derived"]))
        except Unreadable:
            # A previous checkout's derivation may have retired while its measurements are still usable.
            continue
        fastest = timings.fastest_config
        if fastest != derived:
            time = timings.get(derived)
            key = str(dict(launch.autotuning_cache_key))
            found.append(Gap(type(launch.op).__name__, key, derived, fastest,
                             None if time is None else time.median_evaluation_time_ms,
                             timings[fastest].median_evaluation_time_ms))
    return found


def _mesh_kind(placed: Placement) -> str:
    """The GPU model a launch traced at `placed` keys its picks by, matching tokamax's cache lookup
    (`Placement.device_kind`)."""
    return placed.device_kind()


@contextlib.contextmanager
def _placed_in(placed: Placement) -> Iterator[None]:
    """The placement `placed` in effect, whose GPU a launch traced at it was chosen for: its picks read, its
    space and derived config taken there (`Observed.placed`), its concrete mesh's devices' and assumed
    target's own facts among them (`generation.reassumed`: the target `assumed` held as it traced, whatever
    the caller assumes), entered from no mesh but its own (`programs.meshless`: the caller's may be of
    another size, which JAX refuses to swap for it, or a concrete one whose devices
    `generation.placed_device` would read first), then its abstract mesh (`jax.sharding.use_abstract_mesh`);
    an empty one no mesh at all (a launch traced under none, the default device's)."""
    concrete = None if placed.concrete.empty else placed.concrete
    with (programs.meshless(concrete), jax.sharding.use_abstract_mesh(placed.abstract),
          generation.reassumed(placed.assumption)):
        yield


def _resource_exhausted(payloads: Mapping[str, bytes]) -> bool:
    """Whether a config's compile failed for a block's shared memory past the GPU's own, as a config of a
    launch's space may on a GPU it was not declared for (XLA's refusal, its error's `payloads`:
    `report.shared_asked`). Its
    registers and threads past a block's are judged before it launches (`past_block`). Any other failure,
    device memory's included, is the kernel's or the tuner's, and propagates."""
    from dew.nn.kernels.templates.report import shared_asked

    return shared_asked(payloads) is not None


def past_block(binaries: Sequence[assembled.Binary], multiprocessor) -> list[str]:
    """Each of `binaries` whose block no `multiprocessor` launches: its threads past a block's, or its
    registers, in the allocator's steps, times its threads past a block's. The driver refuses such a
    launch (CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES), which XLA passes on as an internal error's text alone
    (`ToStatusSlow`, no payload), so a config whose kernel asks it is refused before it runs."""
    return [binary.kernel for binary in binaries if binary.threads and (
        binary.threads > multiprocessor.block_threads
        or whole(binary.registers, multiprocessor.register_step) * binary.threads
        > multiprocessor.block_registers)]


def materialized(op: KernelOp, ba: tokamax.BoundArguments):
    """The arrays the tuner times `ba` on and `fill(arrays) -> (args, kwargs)`, its arguments with those
    arrays (or traced ones) in their places (`KernelOp.drawn`: its traced operands' stand-ins drawn, a
    host constant as the call states it)."""
    return op.drawn(ba)


def _candidates(op: KernelOp, ba: tokamax.BoundArguments) -> list[Hashable]:
    """The configs of `ba`'s launch (at its key's shapes) the tuner times (`_measured`): each of the op's
    space the call takes (`KernelOp.pinnable`: one it refuses, measured, raises `Unpinnable`) and the GPU's
    assembler does not refuse alone, as a derivation certifies a config (`report.certified`: it spills, or
    serializes its warpgroup MMAs). A config certification cannot compile alone stays for its own compile."""
    return list(_candidate_compiles(op, ba, (), lambda _: True))


def _timeable(op: KernelOp, ba: tokamax.BoundArguments, config: Hashable) -> bool:
    """Whether the tuner may time `config` for `ba`'s launch (`_candidates`): the launch takes it as a pin
    (`KernelOp.pinnable`), and the GPU's assembler does not refuse it alone (`report.certified`)."""
    from dew.nn.kernels.templates import report

    completed = op.completed(ba, config)
    return op.pinnable(ba, completed) and not report.certified(op, ba, completed)


DEFAULT_GBDT_RANKING_WEIGHT = 0.25
"""Default within-group pairwise LambdaMART ranking weight for grouped local sweep calibration."""

DEFAULT_GBDT_RANKING_SIGMA = 2.0
"""Default LambdaMART logistic slope for grouped local sweep calibration."""

type _CalibrationRow = (
    tuple[str, str, float, float]
    | tuple[str, str, float, float, Sequence[float] | None]
    | tuple[str, str, float, float, Sequence[float] | None, bool | None, str | None]
)


class _Priced(NamedTuple):
    """A candidate's traced analytical price (`_priced`), keeping its native launch time, non-native XLA
    replay time, canonical 23-feature residual vector, native launch count, and per-launch `ScheduleGraph`
    apart so Layer 2 GBDT + `GraphScheduleRanker` hybrid ranking and online silicon calibration adjust
    native launches accurately."""

    seconds: float
    native_seconds: float
    xla_seconds: float
    features: tuple[float, ...] | None = None
    launch_count: int = 1
    graph: ScheduleGraphDict | None = None


def _sku(kind: str) -> str:
    """Canonical SKU id for `kind` when in Rust's catalog (`'b200'`, `'h100'`, ...), else `kind` itself."""
    from dew._rime import facts as cost

    return cost.sku_for_device(kind) or kind


def _normalized_row(row: _CalibrationRow) -> _CalibrationRow:
    sku = _sku(row[0])
    if len(row) == 4:
        return sku, row[1], row[2], row[3]
    if len(row) == 5:
        return sku, row[1], row[2], row[3], row[4]
    return sku, row[1], row[2], row[3], row[4], row[5], row[6]


@dataclasses.dataclass(frozen=True)
class _CellPolicy:
    """Per-sweep calibration policy for one active `(sku, family)` cell, resolved once per sweep."""

    fallback: tuple[cost.ResidualCalibrator, bool]
    local: tuple[cost.ResidualCalibrator, tuple[float, ...], tuple[float, ...]] | None = None

    def resolve(self, features: tuple[float, ...] | None) -> tuple[cost.ResidualCalibrator, bool]:
        """Select `(calibrator, use_features)` for candidate `features` in O(dim)."""
        if self.local is not None and features is not None:
            local_gbdt, lo, hi = self.local
            if len(features) == len(lo) and all(
                a <= x <= b for a, x, b in zip(lo, features, hi, strict=True)
            ):
                return local_gbdt, True
        return self.fallback


class _Calibration:
    """A GPU model's calibration of Dew's prices over a process's tuning runs: seeded by Dew's shipped
    pre-calibrated Layer 2 GBDT `baseline` (`facts.default_calibrator`, omitted when tokamax's cache is
    ignored), with local store and sweep rows (`_stored_rows`, `measured`) taking over a family once native
    fitting activates Layer 2 with real splits (and matches shipped cell coverage on pre-calibrated cells)."""

    def __init__(
        self,
        rows: list[_CalibrationRow],
        *,
        baseline: cost.ResidualCalibrator | None = None,
        profile: cost.NodeSiliconProfile | None = None,
        ranker: cost.GraphScheduleRanker | None = None,
    ):
        self.rows = [_normalized_row(row) for row in rows]
        self.baseline = baseline
        self.profile = profile
        self.ranker = ranker
        self._fitted: cost.ResidualCalibrator | None = None
        self._policies: dict[tuple[str, str], _CellPolicy | None] = {}

    def observe_clock(self, kind: str, sm_clock_mhz: float | None) -> cost.NodeSiliconProfile | None:
        """Update and return this device's live `NodeSiliconProfile` from a measured SM clock (MHz),
        discarding out-of-range idle readings while preserving previously probed bandwidth, tensor
        throughput, and launch-gap scales."""
        from dew._rime import facts as cost

        probed = cost.validated_silicon_profile(kind, sm_clock_mhz=sm_clock_mhz, base=self.profile)
        if probed is not None:
            self.profile = probed
        return self.profile

    def counted(self, family: str) -> int:
        """The configs of `family` measured locally beside their prices."""
        return sum(row[1] == family for row in self.rows)

    def fitted(self) -> cost.ResidualCalibrator:
        """The calibration of its local rows (with within-group LambdaMART ranking when grouped rows
        are present); `baseline` or pure physics where none is measured locally."""
        from dew._rime import facts as cost

        if self._fitted is None:
            if self.rows:
                has_groups = any(len(row) == 7 and row[6] is not None for row in self.rows)
                if has_groups:
                    self._fitted = cost.ResidualCalibrator.fit(
                        self.rows,
                        gbdt_ranking_weight=DEFAULT_GBDT_RANKING_WEIGHT,
                        gbdt_ranking_sigma=DEFAULT_GBDT_RANKING_SIGMA,
                    )
                else:
                    self._fitted = cost.ResidualCalibrator.fit(self.rows)
            elif self.baseline is not None:
                self._fitted = self.baseline
            else:
                self._fitted = cost.ResidualCalibrator.pure_physics()
        return self._fitted

    def _policy_for(self, sku: str, family: str) -> _CellPolicy | None:
        """Resolve fitted calibrators, distinct-feature threshold, and local feature bounding box ONCE
        per `(sku, family)` until `measured()` adds new rows; `None` when the cell is uncalibrated."""
        key = (sku, family)
        if key in self._policies:
            return self._policies[key]
        local_fitted = self.fitted() if self.counted(family) >= CALIBRATED else None
        shipped_active = self.baseline is not None and self.baseline.gbdt_active_for(sku=sku, family=family)
        fallback: tuple[cost.ResidualCalibrator, bool] | None = None
        if shipped_active:
            assert self.baseline is not None
            fallback = (self.baseline, True)
        elif local_fitted is not None:
            fallback = (local_fitted, False)
        elif self.baseline is not None:
            pair = self.baseline.pair_cells.get(key)
            if pair is not None and pair[2] >= CALIBRATED:
                fallback = (self.baseline, False)
        if fallback is None:
            self._policies[key] = None
            return None
        local: tuple[cost.ResidualCalibrator, tuple[float, ...], tuple[float, ...]] | None = None
        if local_fitted is not None and local_fitted.gbdt_active_for(sku=sku, family=family):
            min_distinct = (
                max(CALIBRATED, self.baseline.feature_cell_counts.get(key, 0))
                if shipped_active and self.baseline is not None
                else CALIBRATED
            )
            vectors = [
                tuple(row[4])
                for row in self.rows
                if row[0] == sku and row[1] == family and len(row) != 4 and row[4] is not None
            ]
            if len(set(vectors)) >= min_distinct:
                width = len(vectors[0])
                local = (
                    local_fitted,
                    tuple(min(vec[i] for vec in vectors) for i in range(width)),
                    tuple(max(vec[i] for vec in vectors) for i in range(width)),
                )
        policy = _CellPolicy(fallback=fallback, local=local)
        self._policies[key] = policy
        return policy

    def calibrator_for(
        self, sku: str, family: str, *, features: tuple[float, ...] | None = None
    ) -> tuple[cost.ResidualCalibrator, bool] | None:
        """`(calibrator, use_features)` for `(sku, family)` at candidate `features`."""
        policy = self._policy_for(sku, family)
        return None if policy is None else policy.resolve(features)

    def measured(self, rows: Sequence[_CalibrationRow]) -> None:
        """`rows` measured here, the next local fit's."""
        if rows:
            self.rows = [*self.rows, *(_normalized_row(row) for row in rows)]
            self._fitted = None
            self._policies.clear()


_CALIBRATIONS: dict[tuple[str, str | None, bool], _Calibration] = {}
"""Each physical GPU `(kind, bus_id)` calibration (`_calibration`), its stores read once a process;
a process ignoring tokamax's cache its own apart."""


def _calibration(kind: str, *, bus_id: str | None = None) -> _Calibration:
    """The calibration of Dew's prices on physical device `(kind, bus_id)`, seeded by Dew's shipped
    pre-calibrated GBDT + `GraphScheduleRanker` bundle and its pick stores on its first sweep; where
    tokamax's cache is ignored (`--tokamax_ignore_autotuning_cache`), neither is read."""
    from dew._rime import facts as cost

    ignored = bool(tokamax_config.ignore_autotuning_cache.value)
    cache_key = (kind, bus_id, ignored)
    if (held := _CALIBRATIONS.get(cache_key)) is None:
        held = _CALIBRATIONS[cache_key] = (
            _Calibration([], baseline=None) if ignored
            else _Calibration(
                _stored_rows(kind),
                baseline=cost.default_calibrator(),
                ranker=cost.default_schedule_ranker(),
            )
        )
    return held


def _calibration_code_of(op_type: type[KernelOp]) -> str | None:
    """Content digest tying stored calibration timings to `op_type`'s native lowering code, the
    analytical quote engine (`emission` + `_rime`), the installed JAX/jaxlib/CUDA/libtpu build and
    compiler env (`verdict_store.sealed_key`), and backend compiler/assembler builds (`assemblers.named`
    on GPU, `_builds.tpu_compiler_identity` on TPU), excluding stale binary timings while leaving stored
    picks readable. Returns `None` when the installation or backend compiler cannot be sealed."""
    from dew import _builds, _code
    from dew.nn.kernels import verdict_store
    from dew.nn.kernels.templates import assemblers

    roots: list[str] = ["dew.nn.kernels.templates.emission"]
    for base in op_type.__mro__:
        if base.__module__.startswith("dew."):
            roots.append(base.__module__)
            break

    def stated() -> tuple | None:
        backend = jax.default_backend()
        if backend == "gpu":
            if (compiler := assemblers.named(("mosaic_gpu", "triton"))) is None:
                return None
        elif backend == "tpu":
            if (compiler := _builds.tpu_compiler_identity()) is None:
                return None
        else:
            compiler = []
        return _code.code_digest(*roots), compiler

    return verdict_store.sealed_key(stated)


def _calibration_code(op: KernelOp) -> str | None:
    return _calibration_code_of(type(op))


def _sweep_group_id(ba: tokamax.BoundArguments) -> str:
    """Canonical persisted-launch group ID shared between `_stored_rows` and `_measured`, derived from
    the exact persisted launch identity (`_launch_json`: op identity including `pulled` mode, static
    options, traced hooks, and keyed arguments)."""
    from dew import _rime

    payload = json.dumps(_launch_json(ba), sort_keys=True)
    return _rime.blake3_domain_bytes("dew.tuning.sweep_group.v1", payload.encode())


def _stored_rows(kind: str) -> list[_CalibrationRow]:
    """Every config the stores of GPUs of `kind` hold measured beside its price (`_benchmarks`'
    `priced_seconds`) whose native program, quote, and compiler build provenance still match the live op
    (`_measured_row`), grouped by the exact persisted launch identity (`_sweep_group_id`)."""
    if not _cache.keeps_picks():
        return []
    stored, _ = _read(_cache.kernel_picks_path(kind))
    rows: list[_CalibrationRow] = []
    for pick in stored.values():
        op = pick.launch.op
        if not isinstance(op, KernelOp) or not pick.timings:
            continue
        code = _calibration_code(op)
        if code is None:
            continue
        group_id = _sweep_group_id(pick.launch)
        for _, timing in pick.timings._ran():
            row = _measured_row(
                kind,
                op.resolved_calibration_family,
                timing,
                expected_code=code,
                group_id=group_id,
            )
            if row is not None:
                rows.append(row)
    return rows


PRICE_VERSION = 3
"""Schema version of `priced_seconds` in `BenchmarkData.metadata`: v2 added XLA replay work via
`algebra.program.priced`; v3 adds canonical `(sku, family)` keys, native-only calibration separation via
`xla_seconds`, and 23-d `residual_features` so Layer 2 GBDT refits on local sweeps while legacy entries stay
usable as picks."""


def _valid_features(raw: JSON) -> tuple[float, ...] | None:
    from dew._rime import facts as cost

    if not isinstance(raw, (list, tuple)) or len(raw) != len(cost.RESIDUAL_FEATURE_NAMES):
        return None
    values: list[float] = []
    for entry in raw:
        if isinstance(entry, bool) or not isinstance(entry, (int, float)):
            return None
        value = float(entry)
        if not math.isfinite(value):
            return None
        values.append(value)
    rime_idx = cost.RESIDUAL_FEATURE_NAMES.index("rime_priced")
    if values[rime_idx] not in (0.0, 1.0):
        return None
    return tuple(values)


def _profile_from_metadata(
    kind: str,
    metadata: Mapping[str, JSON],
    fallback: cost.NodeSiliconProfile | None = None,
) -> cost.NodeSiliconProfile | None:
    """Restore the `NodeSiliconProfile` recorded alongside a timed pick (else `fallback`), refined
    with any validated per-config `sm_clock_after_mhz` so stale pre-sweep clocks never mis-scale."""
    from dew._rime import facts as cost

    base_profile = fallback
    raw_profile = metadata.get("silicon_profile")
    if isinstance(raw_profile, Mapping):
        try:
            restored = cost.NodeSiliconProfile.from_dict(raw_profile)
            if restored.sku == cost.sku_for_device(kind, pinned_only=True):
                base_profile = restored
        except (ValueError, TypeError) as err:
            _log.debug("ignoring unreadable silicon_profile metadata on %s (%s)", kind, err)
    raw_clk = metadata.get("sm_clock_after_mhz")
    if isinstance(raw_clk, (int, float)) and not isinstance(raw_clk, bool) and raw_clk > 0:
        return cost.validated_silicon_profile(kind, sm_clock_mhz=float(raw_clk), base=base_profile)
    return base_profile


def _native_calibration_row(
    kind: str,
    family: str,
    timing: tokamax.BenchmarkData,
    *,
    group_id: str | None = None,
    profile: cost.NodeSiliconProfile | None = None,
) -> _CalibrationRow | None:
    """Pure-native calibration row `(sku, family, priced seconds, catalog-normalized median seconds[,
    features[, None, group_id]])` for a timed config; None where unpriced, predating `PRICE_VERSION`,
    or mixed with non-native XLA replay work (`xla_seconds > 0`)."""
    from dew._rime import facts as cost

    if timing.metadata.get("price_version") != PRICE_VERSION:
        return None
    xla_seconds = timing.metadata.get("xla_seconds")
    if isinstance(xla_seconds, (int, float)) and not isinstance(xla_seconds, bool) and xla_seconds > 0:
        return None
    priced = timing.metadata.get("priced_seconds")
    if not isinstance(priced, float) or priced <= 0 or not timing.evaluation_times_ms:
        return None
    ran = sorted(timing.evaluation_times_ms)
    measured = ran[len(ran) // 2] * 1e-3
    sku = _sku(kind)
    features = _valid_features(timing.metadata.get("residual_features"))
    row_profile = _profile_from_metadata(kind, timing.metadata, profile)
    if row_profile is not None:
        raw_lc = timing.metadata.get("launch_count")
        lc = raw_lc if isinstance(raw_lc, int) and not isinstance(raw_lc, bool) and raw_lc > 0 else 1
        measured = cost.normalize_measured_to_catalog(
            measured, row_profile, features=features, launch_count=lc
        )
    if group_id is not None:
        return sku, family, priced, measured, features, None, group_id
    if features is not None:
        return sku, family, priced, measured, features
    return sku, family, priced, measured


def _measured_row(
    kind: str,
    family: str,
    timing: tokamax.BenchmarkData,
    *,
    expected_code: str,
    group_id: str | None = None,
) -> _CalibrationRow | None:
    """Persisted pure-native calibration row requiring exact `calibration_code == expected_code`
    provenance (excluding stale native programs or compiler builds across process restarts)."""
    if timing.metadata.get("calibration_code") != expected_code:
        return None
    return _native_calibration_row(kind, family, timing, group_id=group_id)


NVML_CLOCK_SM = 1
"""`nvmlClockType_t`'s SM clock (nvml.h)."""


@functools.cache
def _nvml() -> ctypes.CDLL | None:
    """NVML, loaded and started once a process; None where it loads or starts none (a CPU's, a TPU's
    process)."""
    try:
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
    except OSError as error:
        _log.debug("no NVML library loads here (%s): its measurements record no SM clock", error)
        return None
    if status := nvml.nvmlInit_v2():
        _log.info("NVML starts none here (status %d): its measurements record no SM clock", status)
        return None
    return nvml


def _clock_reader(device, *, nvml=None,
                  place_of: Callable[[int], str | None] | None = None) -> Callable[[], int | None] | None:
    """A reading of the SM clock (MHz) of the GPU `device` is, through NVML (`nvmlDeviceGetClockInfo`) at the
    PCI bus `_devices.gpu_place` reports for its ordinal (under `CUDA_VISIBLE_DEVICES`, where NVML's own
    index counts every GPU); None where no NVML or driver loads here, or either places the GPU nowhere."""
    from dew import _devices

    if device.platform != "gpu":
        return None
    nvml = _nvml() if nvml is None else nvml
    if nvml is None:
        return None
    resolve = _devices.gpu_place if place_of is None else place_of
    try:
        place = resolve(device.local_hardware_id)
    except RuntimeError as error:
        _log.info("no PCI bus of %s (%s): its measurements record no SM clock", device, error)
        return None
    if place is None:
        return None
    gpu = ctypes.c_void_p()
    if status := nvml.nvmlDeviceGetHandleByPciBusId_v2(place.encode(), ctypes.byref(gpu)):
        _log.info("no NVML handle of %s (status %d): its measurements record no SM clock", device, status)
        return None

    def read() -> int | None:
        clock = ctypes.c_uint()
        return None if nvml.nvmlDeviceGetClockInfo(gpu, NVML_CLOCK_SM, ctypes.byref(clock)) else clock.value
    return read


def _timed(op: KernelOp, fill: Callable, config: Hashable, replays: Mapping | None) -> Callable | None:
    """The program a sweep times `config` of `op`'s launch by, on the arrays `fill` places (`materialized`):
    the launch as its call runs it, a pulled op's forward and pullback together (`report.reversed_run`, as
    certification compiles it), or with `replays` (an admitted call's, `tuning_evidence.bound_replays`) its
    replay of the call's own program, None where it holds none. The one program a config is priced by
    (`_price`) and measured by (`_measured`)."""
    from dew.nn.kernels.templates import report

    if replays is not None:
        return replays.get(config)
    configured = op.replace(config=config)

    def run(*arrays):
        args, kwargs = fill(list(arrays))
        return configured(*args, **kwargs)
    return report.reversed_run(run) if op.pulled else run


_VIEW_PRIMITIVES = frozenset((
    jax.lax.squeeze_p, jax.lax.bitcast_convert_type_p, jax.lax.stop_gradient_p,
    jax.lax.optimization_barrier_p,
))
"""Non-native primitives that launch no XLA GPU kernel of their own."""

_UNPRICEABLE_REARRANGES = frozenset((
    jax.lax.gather_p, jax.lax.sort_p, jax.lax.dynamic_slice_p, jax.lax.dynamic_update_slice_p,
))
"""Data-dependent rearrangements excluded from memory-bound XLA replay pricing."""

_REDUCE_JAXPR_PRIMITIVES = frozenset((jax.lax.reduce_window_p, jax.lax.reduce_p))
"""Reduction/window primitives carrying an elementwise combine sub-jaxpr (`_entrywise_combine`)."""


def _entrywise_combine(equation: jcore.JaxprEqn) -> bool:
    """Whether every sub-jaxpr of a reduction/window primitive flattens to entrywise/view operations."""
    from dew.nn.kernels.templates import emission

    for body in jcore.jaxprs_in_params(equation.params):
        try:
            flat, _, _ = programs.flattened(body, _open_for_pricing)
        except emission.Unpriced as error:
            _log.debug("unpriced combine platform choice (%s)", error)
            return False
        for inner in flat.eqns:
            if any(jcore.jaxprs_in_params(inner.params)):
                return False
            if not (programs.positionwise(inner.primitive) or inner.primitive in _VIEW_PRIMITIVES
                    or inner.primitive.name in programs.MOVES):
                return False
    return True


def _priceable_xla(equation: jcore.JaxprEqn) -> bool:
    """Whether a flattened non-native XLA equation can be priced by `algebra.program.priced`."""
    from dew.algebra import terms

    prim = equation.primitive
    if any(jcore.jaxprs_in_params(equation.params)):
        return prim in _REDUCE_JAXPR_PRIMITIVES and _entrywise_combine(equation)
    if (prim in terms.OPERATIONS or programs.positionwise(prim) or programs.reduction(prim)
            or programs.cumulative(prim) or programs.generated(prim)):
        return True
    return programs.rearranges(prim) and prim not in _UNPRICEABLE_REARRANGES


def _aval_elements(atom: jcore.Var | jcore.Literal) -> int:
    aval = atom.aval
    return math.prod(aval.shape) if isinstance(aval, jax_core.ShapedArray) else 0


def _zero_cost_xla(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` is a zero-cost view, metadata op, identity op, or host-folded scalar constant."""
    prim = equation.primitive
    if prim in _VIEW_PRIMITIVES or prim.name in programs.MOVES or programs.ordered_reshape(equation):
        return True
    if (all(_aval_elements(out) <= 1 for out in equation.outvars)
            and all(isinstance(atom, jcore.Literal) or _aval_elements(atom) <= 1
                    for atom in equation.invars)):
        return True
    if prim is jax.lax.pad_p:
        return all(lo == 0 and hi == 0 and interior == 0
                   for lo, hi, interior in equation.params["padding_config"])
    in_aval = equation.invars[0].aval if equation.invars else None
    out_aval = equation.outvars[0].aval if equation.outvars else None
    if not isinstance(in_aval, jax_core.ShapedArray) or not isinstance(out_aval, jax_core.ShapedArray):
        return False
    if prim is jax.lax.slice_p:
        strides = equation.params.get("strides")
        return (all(start == 0 for start in equation.params["start_indices"])
                and tuple(equation.params["limit_indices"]) == in_aval.shape
                and (strides is None or all(step == 1 for step in strides)))
    if prim is jax.lax.transpose_p:
        perm = tuple(equation.params["permutation"])
        return perm == tuple(range(len(perm)))
    if prim is jax.lax.convert_element_type_p:
        return in_aval.dtype == out_aval.dtype
    if prim is jax.lax.broadcast_in_dim_p:
        return not isinstance(equation.invars[0], jcore.Literal) and in_aval.shape == out_aval.shape
    return False


def _open_for_pricing(equation: jcore.JaxprEqn):
    """Expand inlined calls, high-level ops, and platform choices while keeping native launches opaque."""
    from dew.nn.kernels.templates import emission

    if equation.primitive in programs.NATIVE_KERNELS:
        return None
    if (opened := programs._called_opening(equation)) is not None:
        return opened
    if (expanded := emission._expanded(equation)) is not None:
        body, consts, taken = expanded
        operands = equation.invars if taken is None else [equation.invars[at] for at in taken]
        return body, consts, operands, None
    if (equation.primitive is jax.lax.cond_p
            and (platforms := equation.params.get("branches_platforms")) is not None):
        branch = programs.branches(equation)[emission._platform_branch(platforms)]
        return branch, tuple(branch.consts), list(equation.invars[1:]), None
    return None


def _flattened_live(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr | None:
    """Flatten inlined calls, high-level ops, and known-platform choices once and prune dead equations."""
    from dew.nn.kernels.templates import emission

    try:
        flat, _, _ = programs.flattened(jaxpr, _open_for_pricing)
    except emission.Unpriced as error:
        _log.debug("unpriced XLA platform choice (%s)", error)
        return None
    return flat.replace(eqns=programs.live(flat.eqns, flat.outvars))


def _xla_seconds(flat: jcore.Jaxpr, target: targets.GpuTarget) -> float | None:
    """Seconds of non-native XLA work in a flattened live `flat` priced via `algebra.program.priced`
    across each contiguous XLA segment between native launches; `0.0` where only zero-cost views sit around
    native launches, or `None` where an unpriceable XLA op appears or `target` leaves any work unpriced."""
    from dew._rime import facts as cost
    from dew.algebra import cost as algebra_cost, program as algebra_program

    # Partition live equations into contiguous XLA segments separated by opaque native launches.
    segments: list[tuple[list[jcore.JaxprEqn], set[jcore.Var]]] = []
    cur: list[jcore.JaxprEqn] = []
    later: set[jcore.Var] = {v for v in flat.outvars if isinstance(v, jcore.Var)}
    for eq in reversed(flat.eqns):
        if eq.primitive in programs.NATIVE_KERNELS:
            if cur:
                cur.reverse()
                segments.append((cur, set(later)))
                later.update(v for step in cur for v in step.invars if isinstance(v, jcore.Var))
                cur = []
            later.update(v for v in eq.invars if isinstance(v, jcore.Var))
        else:
            cur.append(eq)
    if cur:
        cur.reverse()
        segments.append((cur, set(later)))
    if not any(not _zero_cost_xla(eq) for seg, _ in segments for eq in seg):
        return 0.0
    if not target.memory_rate or target.memory_rate <= 0:
        return None
    xla = algebra_cost.fused(target)
    total = 0.0
    for seg, escaping in segments:
        if all(_zero_cost_xla(eq) for eq in seg):
            continue
        if not all(_zero_cost_xla(eq) or _priceable_xla(eq) for eq in seg):
            return None
        produced = {v for eq in seg for v in eq.outvars
                    if isinstance(v, jcore.Var) and not isinstance(v, jcore.DropVar)}
        seg_invars = list(dict.fromkeys(
            atom for eq in seg for atom in eq.invars
            if isinstance(atom, jcore.Var) and atom not in produced))
        seg_outvars = list(dict.fromkeys(
            v for eq in seg for v in eq.outvars
            if isinstance(v, jcore.Var) and not isinstance(v, jcore.DropVar) and v in escaping))
        if not seg_outvars:
            continue
        sub = jcore.Jaxpr([], seg_invars, seg_outvars, seg, debug_info=flat.debug_info)
        priced = algebra_program.priced(sub, target)
        written = sum(cost.stored_bytes(v.aval.shape, v.aval.dtype) for v in seg_outvars
                      if isinstance(v.aval, jax_core.ShapedArray))
        work = priced.work + cost.Work(device_bytes=written)
        if any(priced.schedule.unpriced(work)):
            return None
        seconds = xla(work) + priced.extra
        if not math.isfinite(seconds) or seconds < 0:
            return None
        total += seconds
    return total


def _priced(timed: Callable | None, specs: Sequence[jax.ShapeDtypeStruct]) -> _Priced | None:
    """Analytical price and canonical 23-d residual features (`_Priced`) of `timed` on `specs` for the active
    GPU target: flattens calls and known-platform choices once (`_flattened_live`), quotes every emitted
    native launch via `emission.quote_launches`, adds non-native XLA segment work (`_xla_seconds`), and
    extracts dimensionless residual features on pinned SKUs."""
    from dew._rime import facts as cost
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import emission

    if timed is None:
        return None
    try:
        traced = launches.priced_trace(timed, *specs).jaxpr
        flat = _flattened_live(traced)
        found = None if flat is None else emission.launched_kernels(flat)
    except ValueError as error:
        _log.info("no price of %s (%s): its sweep ranks no config", timed, error)
        return None
    if flat is None or not found:
        return None
    target = generation.gpu_target()
    xla = _xla_seconds(flat, target)
    if xla is None:
        return None
    quote = emission.quote_launches(found, target)
    features = cost.extract_quote_features(target, quote.launches, quote.seconds)
    graph = (
        None
        if features is None
        else cost.schedule_graph_of(target, quote.launches, quote.seconds, agg_features=features)
    )
    return _Priced(xla + quote.seconds, quote.seconds, xla, features, max(1, len(quote.launches)), graph)


def _estimate_priced(
    fitted: cost.ResidualCalibrator,
    price: _Priced,
    sku: str,
    family: str,
    *,
    use_features: bool = True,
    profile: cost.NodeSiliconProfile | None = None,
    ranker: cost.GraphScheduleRanker | None = None,
) -> cost.ResidualEstimate:
    """Calibrated runtime distribution for `price`, applying Layer 2 GBDT features, optional
    `GraphScheduleRanker` hybrid blending, and optional live `NodeSiliconProfile` adjustment on native
    launches and moment-matching additive non-native XLA replay work without distorting it by native
    residual bias."""
    from dew._rime import facts as cost

    if price.xla_seconds == 0.0 or price.native_seconds <= 0.0:
        feats = price.features if (use_features and price.xla_seconds == 0.0) else None
        est = fitted.predict(price.seconds, sku=sku, family=family, features=feats)
        if feats is not None and ranker is not None and price.graph is not None:
            est = cost.blend_with_schedule_ranker(
                fitted, sku, family, price.seconds, est, price.graph, ranker=ranker
            )
        if profile is not None and price.xla_seconds == 0.0:
            est = profile.adjust_estimate(est, features=price.features, launch_count=price.launch_count)
        return est
    native_feats = price.features if use_features else None
    native = fitted.predict(price.native_seconds, sku=sku, family=family, features=native_feats)
    if native_feats is not None and ranker is not None and price.graph is not None:
        native = cost.blend_with_schedule_ranker(
            fitted, sku, family, price.native_seconds, native, price.graph, ranker=ranker
        )
    if profile is not None:
        native = profile.adjust_estimate(native, features=price.features, launch_count=price.launch_count)
    mean = native.mu_seconds + price.xla_seconds
    log_var = math.log1p((native.sigma_seconds / mean) ** 2)
    return cost.ResidualEstimate.from_lognormal(
        price.seconds, math.log(mean) - 0.5 * log_var, math.sqrt(log_var)
    )


def _fuse_oracle_estimates(
    configs: Sequence[Hashable],
    prices: Mapping[Hashable, _Priced | None],
    oracle_timings: Mapping[Hashable, tuple[int, float, float]],
    calibration: _Calibration,
    policy: _CellPolicy | None,
    sku: str,
    family: str,
    *,
    profile: cost.NodeSiliconProfile | None,
) -> tuple[list[cost.ResidualEstimate], cost.CandidateSelection]:
    """Assemble priors, `nvgpu-lean` oracle cycle readings, 23-d features, and launch counts once
    and fuse them through `rime-facts.refine_finalists_with_oracle` (shared by `_ranked` and
    `_oracle_measured`)."""
    from dew._rime import facts as cost

    priors: list[cost.ResidualEstimate | None] = []
    oracles: list[tuple[int, float, float] | None] = []
    feats: list[Sequence[float] | None] = []
    counts: list[int] = []
    for cfg in configs:
        entry = prices[cfg]
        assert entry is not None
        oracle_entry = oracle_timings.get(cfg)
        if policy is not None:
            fitted, use_features = policy.resolve(entry.features)
            priors.append(_estimate_priced(
                fitted, entry, sku, family, use_features=use_features, ranker=calibration.ranker,
            ))
        elif oracle_entry is None:
            priors.append(
                cost.ResidualEstimate.from_lognormal(entry.seconds, math.log(entry.seconds), 0.35)
            )
        else:
            priors.append(None)
        oracles.append(oracle_entry)
        feats.append(entry.features)
        counts.append(entry.launch_count)
    return cost.refine_finalists_with_oracle(
        priors,
        oracles,
        profile=profile,
        candidate_features=feats,
        launch_counts=counts if profile is not None else None,
        min_prob_best=LIKELY,
    )


def _prior_estimate(
    entry: _Priced,
    policy: _CellPolicy | None,
    sku: str,
    family: str,
    *,
    profile: cost.NodeSiliconProfile | None = None,
    ranker: cost.GraphScheduleRanker | None = None,
) -> cost.ResidualEstimate:
    """Calibrated Layer 2/hybrid prior for `entry` when `policy` is active, else analytical prior."""
    from dew._rime import facts as cost

    if policy is not None:
        fitted, use_features = policy.resolve(entry.features)
        return _estimate_priced(
            fitted, entry, sku, family, use_features=use_features, profile=profile, ranker=ranker,
        )
    return cost.ResidualEstimate.from_lognormal(entry.seconds, math.log(entry.seconds), 0.35)


def _ranked(
    space: Sequence[Hashable],
    prices: Mapping[Hashable, _Priced | None],
    derived: Hashable,
    calibration: _Calibration,
    kind: str,
    family: str,
    *,
    profile: cost.NodeSiliconProfile | None = None,
    oracle_timings: Mapping[Hashable, tuple[int, float, float]] | None = None,
    oracle_provider: Callable[[Sequence[Hashable]], Mapping[Hashable, tuple[int, float, float]] | None]
    | None = None,
) -> tuple[list[Hashable], int]:
    """`space` in the order a sweep measures it, and how many of it the sweep measures (`_swept`): shortlists
    the priced subset via rime's `select_candidates` (`LIKELY`), adjusts native launches with the live
    `NodeSiliconProfile` when probed, optionally refines top finalists through `nvgpu-lean` via
    `refine_finalists_with_oracle`, always keeps `derived` and every unpriced candidate, and places
    dominated priced configs in reserve ordered by expected relative regret."""
    from dew._rime import facts as cost

    sku = _sku(kind)
    priced_at = [at for at, config in enumerate(space) if prices.get(config) is not None]
    unpriced_at = [at for at, config in enumerate(space) if prices.get(config) is None]
    if not space or not priced_at:
        return list(space), len(space)
    active_profile = calibration.profile if profile is None else profile
    policy = calibration._policy_for(sku, family)
    native_idx = [
        i for i, at in enumerate(priced_at)
        if (p := prices[space[at]]) is not None and p.xla_seconds == 0.0
    ]
    chosen = None
    if policy is not None:
        estimates = []
        for at in priced_at:
            entry = prices[space[at]]
            assert entry is not None
            fitted, use_features = policy.resolve(entry.features)
            estimates.append(_estimate_priced(
                fitted, entry, sku, family, use_features=use_features,
                profile=active_profile, ranker=calibration.ranker,
            ))
        chosen = cost.select_candidates(estimates, min_prob_best=LIKELY)
        if oracle_timings is None and oracle_provider is not None and len(chosen.shortlist) >= 2:
            finalists = [
                space[priced_at[i]] for i in chosen.shortlist
                if (p := prices[space[priced_at[i]]]) is not None and p.xla_seconds == 0.0
            ]
            if len(finalists) >= 2:
                oracle_timings = oracle_provider(finalists)
    elif oracle_timings is None and oracle_provider is not None and len(native_idx) >= 2:
        oracle_timings = oracle_provider([space[priced_at[i]] for i in native_idx])

    has_oracle = bool(oracle_timings) and any(space[priced_at[i]] in oracle_timings for i in native_idx)
    if policy is None and not has_oracle:
        return list(space), len(space)
    if has_oracle:
        assert oracle_timings is not None
        oracle_profile = active_profile if active_profile is not None else cost.silicon_profile(kind)
        fused_native, native_chosen = _fuse_oracle_estimates(
            [space[priced_at[i]] for i in native_idx],
            prices,
            oracle_timings,
            calibration,
            policy,
            sku,
            family,
            profile=oracle_profile,
        )
        if len(native_idx) == len(priced_at):
            chosen = native_chosen
        else:
            fused_by_i = dict(zip(native_idx, fused_native, strict=True))
            mixed: list[cost.ResidualEstimate] = []
            for i, at in enumerate(priced_at):
                if i in fused_by_i:
                    mixed.append(fused_by_i[i])
                else:
                    entry = prices[space[at]]
                    assert entry is not None
                    mixed.append(_prior_estimate(
                        entry, policy, sku, family, profile=active_profile, ranker=calibration.ranker,
                    ))
            chosen = cost.select_candidates(mixed, min_prob_best=LIKELY)
    assert chosen is not None
    regret = {priced_at[i]: chosen.expected_regret[i] for i in range(len(priced_at))}
    kept_priced = {priced_at[i] for i in chosen.shortlist} | {
        at for at in priced_at if space[at] == derived
    }
    reserve_priced = sorted((at for at in priced_at if at not in kept_priced), key=lambda at: regret[at])
    order = [*sorted(kept_priced, key=lambda at: regret[at]), *unpriced_at, *reserve_priced]
    return [space[at] for at in order], len(kept_priced) + len(unpriced_at)


def _swept[Compiled](op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed],
                     compiled: Callable[[Hashable], Compiled], ranked: Sequence[Hashable], wanted: int,
                     measure: Callable[[dict[Hashable, Compiled]], int]) -> None:
    """Compile and measure `ranked`'s configs in turn (`_candidate_compiles`; `measure`, how many of those
    compiled it measured): its first `wanted`, then as many more of the rest, in order, as those before were
    refused (certification's spill, or the measurement's own refusal), until `wanted` are measured or none
    remain: a refused pick and derived config never empty a sweep a viable config remains to."""
    pending, held = list(ranked), 0
    while pending and held < wanted:
        batch, pending = pending[:wanted - held], pending[wanted - held:]
        held += measure(_candidate_compiles(op, ba, calls, compiled, batch))


def _shortlist(op: KernelOp, ba: tokamax.BoundArguments, space: Sequence[Hashable],
               prices: Mapping[Hashable, _Priced | None], *,
               admission: tuning_evidence.Admission | None, placed: Placement, kind: str,
               family: str, profile: cost.NodeSiliconProfile | None = None,
               bus_id: str | None = None,
               timed_by_cfg: Mapping[Hashable, Callable | None] | None = None,
               specs: Sequence[jax.ShapeDtypeStruct] | None = None,
               oracle_timings: Mapping[Hashable, tuple[int, float, float]] | None = None
               ) -> tuple[list[Hashable], int]:
    """Rank `space` by calibrated `prices`, keeping the normalized derived baseline (`admission.derived` when
    admitted, else `op.tuning_config(heuristics_config)` under `placed`) and refining top finalists through
    `nvgpu-lean` when `NVGPU_LEAN_HOME` is provisioned for an off-GPU target."""
    from dew.nn.kernels import silicon_cal

    with _placed_in(placed):
        target = generation.gpu_target()
        derived = (admission.derived if admission is not None
                   else op.tuning_config(_live_bucket(op, ba).heuristics_config))
    launch_counts = {
        cfg: max(1, entry.launch_count)
        for cfg, entry in prices.items()
        if entry is not None
    }
    provider = (
        None
        if timed_by_cfg is None or specs is None
        else lambda finalists: silicon_cal.oracle_time_finalists(
            timed_by_cfg,
            specs,
            finalists,
            kind=kind,
            target=target,
            placed=placed,
            op=op,
            launch_counts=launch_counts,
        )
    )
    return _ranked(
        space,
        prices,
        derived,
        _calibration(kind, bus_id=bus_id),
        kind,
        family,
        profile=profile,
        oracle_timings=oracle_timings,
        oracle_provider=provider,
    )


def _abstract_specs_and_fill(
    ba: tokamax.BoundArguments,
) -> tuple[list[jax.ShapeDtypeStruct], Callable]:
    """Abstract operand specs of `ba`'s traced operands and `fill(arrays) -> (args, kwargs)`,
    with zero concrete device allocations."""
    from dew.nn.kernels import tuning as tuning_mod

    return programs.holes((ba.args, ba.kwargs), tuning_mod._standing_in, is_leaf=tuning_mod._standing_in)


class _OracleSelection(NamedTuple):
    """Result of off-GPU `nvgpu-lean` finalist refinement: observed simulator timings (only timed
    candidates) and the settled `winner` (`None` when the incumbent could not be compared or an untimed
    candidate still leads under `CandidateSelection`)."""

    observations: Timings
    winner: Hashable | None


def _oracle_measured(
    op: KernelOp,
    ba: tokamax.BoundArguments,
    calls: Sequence[Observed] = (),
    *,
    export_platforms: tuple[str, ...] = ("cuda",),
) -> _OracleSelection:
    """Off-GPU target-driven finalist ranking through `nvgpu-lean` (`silicon_cal.oracle_time_finalists`
    + `facts.refine_finalists_with_oracle`) using abstract `ShapeDtypeStruct` specs alone — zero parent
    device allocation and zero CUPTI. Keeps the incumbent and `xla_seconds > 0` candidates in ranking with
    their priors, and leaves the incumbent installed whenever the oracle could not compare it or an untimed
    candidate still leads (rows 19241, 19269)."""
    from dew._rime import facts as cost
    from dew.nn.kernels import silicon_cal

    placed = calls[0].placed if calls else Placement.current()
    admission = calls[0].admission if calls else None
    replays = tuning_evidence.bound_replays(admission) if admission is not None else None
    with _placed_in(placed):
        target = generation.gpu_target()
        kind, family = target.device_kind, op.resolved_calibration_family
        derived = (admission.derived if admission is not None
                   else op.tuning_config(_live_bucket(op, ba).heuristics_config))
        specs, fill = _abstract_specs_and_fill(ba)
        space = _space(op, ba, calls)
        timed_by_cfg = {cfg: _timed(op, fill, cfg, replays) for cfg in space}
        prices = {cfg: _priced(timed_by_cfg[cfg], specs) for cfg in space}
    if not silicon_cal.oracle_enabled_for(target):
        return _OracleSelection(Timings({}), None)
    sku, cal = _sku(kind), _calibration(kind)
    policy = cal._policy_for(sku, family)
    ranked, wanted = _shortlist(
        op, ba, space, prices, admission=admission, placed=placed, kind=kind, family=family,
        oracle_timings={},
    )
    shortlist = [cfg for cfg in ranked[:wanted] if prices.get(cfg) is not None]
    if derived in prices and prices[derived] is not None and derived not in shortlist:
        shortlist.insert(0, derived)
    sim_pool = [
        cfg for cfg in shortlist
        if (entry := prices.get(cfg)) is not None and entry.xla_seconds == 0.0
    ]
    if policy is None and len(sim_pool) >= 2:
        # Uncalibrated SKU: derive the oracle finalist set via `select_candidates` (row 19165).
        prior_estimates = [
            _prior_estimate(entry, None, sku, family)
            for cfg in sim_pool if (entry := prices[cfg]) is not None
        ]
        prior_sel = cost.select_candidates(prior_estimates, min_prob_best=LIKELY)
        narrowed = [sim_pool[i] for i in prior_sel.shortlist]
        sim_pool = (
            [derived, *(c for c in narrowed if c != derived)] if derived in sim_pool else narrowed
        )
    elif derived in sim_pool:
        sim_pool = [derived, *(c for c in sim_pool if c != derived)]
    if len(sim_pool) < 2:
        return _OracleSelection(Timings({}), None)
    launch_counts = {
        cfg: max(1, entry.launch_count) for cfg in sim_pool if (entry := prices.get(cfg)) is not None
    }
    oracle = silicon_cal.oracle_time_finalists(
        timed_by_cfg, specs, sim_pool, kind=kind, target=target, placed=placed, op=op,
        launch_counts=launch_counts, export_platforms=export_platforms,
    )
    if not oracle:
        return _OracleSelection(Timings({}), None)
    profile = cost.silicon_profile(kind)
    fused_sim, _ = _fuse_oracle_estimates(
        sim_pool, prices, oracle, cal, policy, sku, family, profile=profile,
    )
    fused_by_cfg = dict(zip(sim_pool, fused_sim, strict=True))
    mixed_estimates: list[cost.ResidualEstimate] = []
    for cfg in shortlist:
        if cfg in fused_by_cfg:
            mixed_estimates.append(fused_by_cfg[cfg])
        else:
            entry = prices[cfg]
            assert entry is not None
            mixed_estimates.append(_prior_estimate(
                entry, policy, sku, family, profile=cal.profile, ranker=cal.ranker,
            ))
    selection = cost.select_candidates(mixed_estimates, min_prob_best=LIKELY)
    # Admit ONLY candidates that actually received observed simulator timings as BenchmarkData;
    # untimed candidates keep their analytical priors without fabricating timings (row 19165).
    observations = Timings({
        cfg: tokamax.BenchmarkData(
            compile_time_ms=0.0,
            lower_time_ms=0.0,
            metadata={
                "oracle": "nvgpu-lean",
                **({"program": admission.programs[cfg]}
                   if admission is not None and cfg in admission.programs else {}),
            },
            evaluation_times_ms=(math.exp(fused_by_cfg[cfg].log_mu) * 1e3,),
        )
        for cfg in sim_pool
        if cfg in oracle
    })
    chosen = shortlist[selection.best_regret_index]
    # Never replace an incumbent the oracle could not compare (`derived not in oracle`), nor install
    # a simulated candidate when an untimed candidate still leads under `CandidateSelection` (19241).
    winner = chosen if (derived in oracle and chosen in oracle) else None
    return _OracleSelection(observations, winner)


def _space(op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed]) -> list[Hashable]:
    """The configs a launch's sweep takes: those every one of `calls` takes (`_takes`), else its bucket's."""
    return _takes(calls) if calls else list(_live_bucket(op, ba).autotuning_configs)


def _candidate_compiles[Compiled](op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed],
                                  compiled: Callable[[Hashable], Compiled],
                                  configs: Sequence[Hashable] | None = None) -> dict[Hashable, Compiled]:
    """As soon as a config of `configs` (the launch's space where None, `_space`) passes certification at
    each placement, compile it at the first. The tuner takes the results in proposal order after all
    compiles finish."""
    bucket = _live_bucket(op, ba)
    configs = _space(op, ba, calls) if configs is None else configs
    placed = calls[0].placed if calls else Placement.current()

    def candidate(config):
        # A candidate cannot claim a pending slot in the enclosing trace.
        with refusals.unblocked():
            if not (all(_timeable_at(call, config) for call in calls) if calls
                    else _timeable(op, bucket, config)):
                return None
            with _placed_in(placed):
                return config, compiled(config)

    return dict(pair for future in compiling.submitted(configs, candidate)
                if (pair := future.result()) is not None)


def _timeable_at(call: Observed, config: Hashable) -> bool:
    """`_timeable` of `call`'s keyed launch at its placement."""
    if call.admission is not None:
        return tuning_evidence.replay(call.admission.programs[config]) is not None
    with _placed_in(call.placed):
        return _timeable(call.op, _live_bucket(call.op, call.keyed), config)


def _device_calibration(
    device, kind: str, read_clock: Callable[[], int | None] | None,
) -> tuple[_Calibration, str | None]:
    """Resolve the PCI-scoped `_Calibration` for `device` and populate `cal.profile` on the first
    live sweep via the host-cached CUPTI micro-probe (or validated NVML clock fallback)."""
    from dew.nn.kernels import silicon_cal

    bus_id = silicon_cal.device_bus_id(device)
    cal = _calibration(kind, bus_id=bus_id)
    if cal.profile is None:
        probed = silicon_cal.probe_node_silicon(
            device,
            read_clock=read_clock,
            bus_id=bus_id,
            use_cache=not bool(tokamax_config.ignore_autotuning_cache.value),
        )
        if probed is not None:
            cal.profile = probed
        elif read_clock is not None:
            cal.observe_clock(kind, read_clock())
    return cal, bus_id


def _record_measured_calibration(
    cal: _Calibration,
    kind: str,
    family: str,
    calls: Sequence[Observed],
    op: KernelOp,
    ba: tokamax.BoundArguments,
    measured: Mapping[Hashable, tokamax.BenchmarkData],
    clocks: Mapping[Hashable, float | None],
) -> None:
    """Update live clock drift (filtering out idle P8 spikes before taking the median) and feed
    catalog-normalized grouped pure-native timings into in-process LambdaMART refitting."""
    from dew._rime import facts as cost

    observed_clocks = [
        float(clock) for clock in clocks.values()
        if clock is not None and cost.is_valid_sm_clock(kind, float(clock))
    ]
    if observed_clocks:
        cal.observe_clock(kind, float(statistics.median(observed_clocks)))
    keyed = calls[0].keyed if calls else op.keyed(ba)
    sweep_group = _sweep_group_id(keyed)
    cal.measured([
        row for timing in measured.values()
        if (
            row := _native_calibration_row(
                kind, family, timing, group_id=sweep_group, profile=cal.profile,
            )
        ) is not None
    ])


def _measured(op: KernelOp, ba: tokamax.BoundArguments, calls: Sequence[Observed] = ()) -> Timings:
    """Time admitted candidates individually on the device, with an eviction before each run.
    Each configuration pays for its own kernels (`dew.telemetry.benchmark.device_time`)."""
    from dew._rime import facts as cost
    from dew.telemetry.benchmark import CuptiHeld, NoKernels, behind, device_time, eviction

    arrays, fill = materialized(op, ba)
    flush = eviction()
    admission = calls[0].admission if calls else None
    replays = tuning_evidence.bound_replays(admission) if admission is not None else None
    placed = calls[0].placed if calls else Placement.current()
    device = get_default_device()
    kind, family, read_clock = device.device_kind, op.resolved_calibration_family, _clock_reader(device)

    def compiled(config):
        # A pulled op's call timed as reverse mode runs it, as certification compiles it: backward's kernels
        # beside forward's, since a forward's time alone picks its backward unseen; an admitted call's replay.
        timed = _timed(op, fill, config, replays)
        assert timed is not None  # an admitted call's configs certified are those it replays (`_timeable_at`)

        def launched(arrays):
            return timed(*arrays)

        start = time.perf_counter()
        # A candidate's lowering and its compile timed apart, the compile of its config as it is, never
        # refused and lowered afresh (`OuterProgram.compiled`). The launch runs behind the flush, which reads
        # the whole buffer through the cache. A GPU's without command buffers, which CUPTI does not read whole
        # (`benchmark.Ungraphed`); a TPU runs none.
        ungraphed = UNGRAPHED_OPTIONS if jax.default_backend() == "gpu" else None
        lowered = owned_program(behind(launched), step=ungraphed).lower(flush, (arrays,))
        # Through Dew's one call of XLA's compile (`compiling.xla_compiled`): in one of this process's compile
        # slots, a step's launch waiting on its measurement, under the options its target takes (`targeted`).
        middle = time.perf_counter()
        executable = compiling.xla_compiled(lowered, None)
        return executable, (middle - start) * 1e3, (time.perf_counter() - middle) * 1e3

    def attempted(config):
        try:
            return compiled(config)
        except jax.errors.JaxRuntimeError as error:
            return error

    # Each config priced as the program it is timed by, at the call's placement, and the space ranked by its
    # calibrated prices: a sweep measures the configs it leaves a chance, a refused one's place the next's.
    space = _space(op, ba, calls)
    specs = [jax.ShapeDtypeStruct(array.shape, array.dtype) for array in arrays]
    cal, bus_id = _device_calibration(device, kind, read_clock)
    with _placed_in(placed):
        timed_by_cfg = {config: _timed(op, fill, config, replays) for config in space}
        prices = {config: _priced(timed_by_cfg[config], specs) for config in space}
    ranked, wanted = _shortlist(op, ba, space, prices, admission=admission, placed=placed, kind=kind,
                                family=family, profile=cal.profile, bus_id=bus_id,
                                timed_by_cfg=timed_by_cfg, specs=specs)
    timings: dict[Hashable, tokamax.BenchmarkData | Exception] = {}
    read = {}
    clocks: dict[Hashable, float | None] = {}
    def timed_on(timer, candidates) -> None:
        for config, built in candidates.items():
            try:
                if isinstance(built, Exception):
                    raise built
                executable, lowering, compiled_ms = built
                # Judge the actual replay executable, not a certification at a different shape or
                # a queued verdict from the enclosing capture. Never time a spilling candidate.
                if jax.default_backend() == "gpu":
                    # Its binaries read on a GPU alone: a CPU run or a server settling its picks loads no
                    # binary reader.
                    from dew.nn.kernels.templates import assembled

                    binaries = assembled.binaries(executable)
                    if past := past_block(binaries, generation.gpu_target().multiprocessor):
                        timings[config] = ValueError(f"candidate binaries no block launches: {past}")
                        continue
                    refused = [b.kernel for b in binaries if b.refused] if admission is not None else []
                    if refused:
                        timings[config] = ValueError(f"candidate binaries refused: {refused}")
                        continue
                runs, after = [], []
                for _ in range(REPEATS):
                    runs.append(timer.behind(executable, flush, arrays))
                    # Read as each timed run returns, discarding idle P8 spikes before aggregation.
                    if (
                        read_clock is not None
                        and (clock := read_clock()) is not None
                        and cost.is_valid_sm_clock(kind, float(clock))
                    ):
                        after.append(float(clock))
                clocks[config] = statistics.median(after) if after else None
            except jax.errors.JaxRuntimeError as error:
                if not _resource_exhausted(error.payloads):
                    raise
                timings[config] = error
                continue
            except NoKernels as error:
                # The device read none of the config's own kernels: its time would read as zero, so no
                # pick.
                timings[config] = error
                continue
            read[config] = runs, lowering, compiled_ms

    try:
        _swept(op, ba, calls, attempted, ranked, wanted, _measuring(read, timings, timed_on, device_time))
    except CuptiHeld as error:
        # The session's profiler held: the configs read before it kept, the batch it held marked (`measure`),
        # the reserve's never compiled.
        _log.info("%s's sweep stopped at a held profiler (%s): %d configs read", type(op).__name__, error,
                  len(read))
    evidence = {} if admission is None else admission.programs
    cal_code = _calibration_code(op)
    measured = _benchmarks(
        read, evidence, prices, clocks, calibration_code=cal_code, profile=cal.profile, kind=kind,
    )
    _record_measured_calibration(cal, kind, family, calls, op, ba, measured, clocks)
    return Timings({**timings, **measured})


def _measuring(read: Mapping, timings: dict, timed_on: Callable, timing: Callable) -> Callable[[dict], int]:
    """The batch measurement a sweep takes (`_swept`'s `measure`): a batch's compiled candidates timed under
    one of `timing`'s sessions (`device_time`: the device reads every run, the flush's own first) by
    `timed_on`, which fills `read`; how many it read. CUPTI takes one subscriber, a TPU one capture, so where
    a profile capture holds it (`CuptiHeld`) the batch's unread candidates take its error into `timings`
    and it passes on: the sweep stops, no later config compiled, every config read before it kept."""
    from dew.telemetry.benchmark import CuptiHeld

    def measure(candidates) -> int:
        before = len(read)
        try:
            with timing() as timer:
                timed_on(timer, candidates)
        except CuptiHeld as error:
            timings.update(dict.fromkeys((config for config in candidates if config not in read), error))
            raise
        return len(read) - before
    return measure


def _benchmarks(read: Mapping, programs: Mapping,
                prices: Mapping[Hashable, _Priced | None] | None = None,
                clocks: Mapping | None = None,
                *,
                calibration_code: str | None = None,
                profile: cost.NodeSiliconProfile | None = None,
                kind: str | None = None) -> dict[Hashable, tokamax.BenchmarkData]:
    """The configs `_measured` timed, each run's time the sum of its own kernels' (`DeviceTime.behind`),
    the kernels it ran named in its metadata (`kernels`: a pulled op's backward among them), and Dew's price
    of it where it prices it (`priced_seconds`, `launch_count`, optional `xla_seconds` or
    `residual_features`, per-config clock-refined `silicon_profile`, and `calibration_code` provenance for
    `_measured_row`) and the median SM clock NVML read as each of its runs returned (`sm_clock_after_mhz`)."""
    from dew._rime import facts as cost

    prices, clocks = prices or {}, clocks or {}
    clk_target = kind if kind is not None else (None if profile is None else profile.sku)
    built: dict[Hashable, tokamax.BenchmarkData] = {}
    for config, (runs, lowering, compiled_ms) in read.items():
        metadata: dict[str, JSON] = {"kernels": sorted({kernel.name for run in runs for kernel in run})}
        if config in programs:
            metadata["program"] = programs[config]
        if (entry := prices.get(config)) is not None:
            metadata["priced_seconds"] = float(entry.seconds)
            metadata["price_version"] = PRICE_VERSION
            metadata["launch_count"] = int(entry.launch_count)
            if calibration_code is not None:
                metadata["calibration_code"] = calibration_code
            if entry.xla_seconds > 0.0:
                metadata["xla_seconds"] = float(entry.xla_seconds)
            elif entry.features is not None:
                metadata["residual_features"] = list(entry.features)
        clk = clocks.get(config)
        cfg_profile = profile
        if (
            clk_target is not None
            and isinstance(clk, (int, float))
            and not isinstance(clk, bool)
            and clk > 0
        ):
            cfg_profile = cost.validated_silicon_profile(
                clk_target, sm_clock_mhz=float(clk), base=profile
            )
        if cfg_profile is not None:
            metadata["silicon_profile"] = {
                str(k): v
                for k, v in cfg_profile.to_dict().items()
                if isinstance(v, (str, int, float, bool)) or v is None
            }
        if clk is not None:
            metadata["sm_clock_after_mhz"] = clk
        built[config] = tokamax.BenchmarkData(
            compile_time_ms=compiled_ms, lower_time_ms=lowering, metadata=metadata,
            evaluation_times_ms=tuple(sum(kernel.milliseconds for kernel in run) for run in runs),
        )
    return built


def _on_its_tpu() -> bool:
    """Whether a trace here targets the TPU a measurement here runs on: the default device
    (`get_default_device`, where `_measured` makes its operands) is the process's default backend's own
    (whose options, eviction and device time a measurement takes, `dew.telemetry.benchmark`) and a TPU of
    the trace's generation (`generation.backend`, `generation.device_target`), so a measurement times
    its traced launches on the device they target."""
    device = get_default_device()
    return (generation.backend() == device.platform == jax.default_backend() == "tpu"
            and generation.device_target(device).generation == generation.gpu_target().generation)


def tune(lower: Callable[[], jax.stages.Lowered], *,
         measure: bool = False, collective: bool = True) -> jax.stages.Lowered:
    """`tuned`'s program: what `lower()` lowers with every launch's config settled across the pool (or
    locally when `collective=False` for a single-process server)."""
    return tuned(lower, measure=measure, collective=collective).lowered


class Tuned(NamedTuple):
    """A tuning run's program and what a run of it may launch (`tuned`)."""

    lowered: jax.stages.Lowered
    reached: Reach | None
    """The program's reach (`reach`), its last lowering's; None where it is lowered as it is, untuned."""


def tuned_compiled(program, *args, measure: bool = False, collective: bool = True, **kwargs
                   ) -> jax.stages.Compiled:
    """Compile `program` after settling its tuned lowering through `tune`, compiling the settled lowering
    directly without discarding it or pulling `tuning_run` into `options.py`'s store digest (row 18968). A
    program lowered again past a refused config reads the picks its first lowering did (`_picks_read`)."""
    return program.compiled_with(
        args, kwargs,
        lower_with=functools.partial(tune, measure=measure, collective=collective),
        relower_context=_picks_read(collective=collective),
    )


def _picks_read(*, collective: bool) -> Callable[[], contextlib.AbstractContextManager[None]]:
    """What a tuning run's lowerings read their picks under: over several processes settling together, those
    their stream has settled alone (`settled_only`), which are every rank's; else this process's own."""
    from dew.nn.kernels.tuning import settled_only

    return settled_only if collective and _coordination.pool_size() > 1 else reading


def oracle_enabled(target: targets.GpuTarget | None = None, *, collective: bool = True) -> bool:
    """Whether rank 0 has off-GPU `nvgpu-lean` finalist refinement active for `target` (or the current
    target when None), agreed across all ranks when `collective=True` so every process enters or skips
    `tuned` collectives together."""
    from dew.nn.kernels import silicon_cal

    resolved = generation.gpu_target() if target is None else target
    if not collective:
        return bool(silicon_cal.oracle_enabled_for(resolved))
    _, votes = _coordination.agreed_values(
        "nvgpu-lean finalist oracle eligibility",
        lambda: silicon_cal.oracle_enabled_for(resolved) if jax.process_index() == 0 else False,
        lambda enabled: bool(enabled),
    )
    return bool(votes[0])


def tuning_mode(
    *,
    tune_kernels: bool,
    physical: bool,
    target: targets.GpuTarget | None = None,
) -> Literal["off", "physical", "oracle"]:
    """Single shared policy resolving kernel tuning (`'physical'`, `'oracle'`, or `'off'`) once the
    target is established, shared by `_candidates`, `lower_for`, `compile_ahead`, and
    `dew lower ... target:ahead` (row 19166)."""
    if not tune_kernels:
        return "off"
    if physical:
        return "physical"
    return "oracle" if oracle_enabled(target) else "off"


def tuned(lower: Callable[[], jax.stages.Lowered], *, measure: bool = False,
          collective: bool = True) -> Tuned:
    """An opt-in tuning run's program and what it may launch (`reach`, its last lowering's): what `lower()`
    lowers with every launch's config settled across the pool (or locally when `collective=False`). In a
    multi-process pool, lowering reads only previously settled picks (`settled_only`) before `_settle`
    broadcasts rank 0's picks and loops to fixed point so divergent local disk caches never break
    `_agreed_reach` (row 19118)."""
    oracle_active = oracle_enabled(collective=collective)
    if not (generation.triton_runs() or _on_its_tpu() or oracle_active):
        return Tuned(lower(), None)
    from dew.nn.kernels.tuning import settled_only

    local_rank = not collective or jax.process_index() == 0
    measurer = _measurer(measure) if local_rank else None
    evidence_target = (
        measurer.target
        if measurer is not None
        else (generation.gpu_target() if oracle_active and local_rank else None)
    )
    picks_read = _picks_read(collective=collective)
    with reading(), tuning_evidence.measuring(evidence_target):
        while True:
            with picks_read(), seen() as found:
                lowered = lower()
            reached = reach(found, lowered)
            # Every process the same reach before any returns or raises: one settles only beside its peers.
            settlement = _settle(reached, measurer=measurer, collective=collective,
                                 record_settled=picks_read is settled_only)
            if measure and not reached.observed and reached.foreign:
                raise Untunable(reached.foreign)
            # What this settlement changed on any rank, as each heard it: the count of tunes is the process's,
            # which another thread's settlement moves on one rank before its peer reads it.
            if not settlement.changed:
                break
    return Tuned(lowered, reached)


TUNED_COMPILERS = ("triton", "mosaic_gpu", "mosaic_tpu")
"""The kernel compilers whose launches the tuner times (`tune`): a GPU's Triton and Mosaic GPU, a TPU's
Mosaic TPU."""


class Reach(NamedTuple):
    """What a run of a lowered step may launch (`reach`)."""

    observed: tuple[Observed, ...]
    """Every reached launch as observed: each call of one launch, at each placement and with its own
    arguments, which its pick must hold for (`_settle`)."""
    foreign: tuple[str, ...]
    """Kernels a run may reach of a compiler the tuner times (`TUNED_COMPILERS`) that no Dew launch traced
    (no launch's digest on the call, `KernelCall.launched`), each named with its compiler: another library's,
    outside the tuner."""

    @property
    def launches(self) -> list[Observed]:
        """The first call of every launch, in trace order, as counted by `tools/kernel_picks.py`."""
        distinct = {}
        for call in self.observed:
            distinct.setdefault(_distinct_key(call), call)
        return list(distinct.values())


def reach(found: Seen, lowered: jax.stages.Lowered) -> Reach:
    """The launches of `found` and the foreign kernels a run of `lowered` may make, read in one walk of its
    reached calls (`lowered.reached_calls`): a call carrying a launch's digest is Dew's, one carrying none
    foreign. A call stating its caller (`KernelCall.caller`: a Mosaic GPU or FFI kernel's) reaches the
    launch of that digest alone, its mode among it (`launch_names.launch_digest`: a scan's reverse launch is
    not its forward's, however alike their shapes and config); one naming its launch by its kernel's name
    alone (a Triton or TPU call's, `launch_names.named`), which states no mode, reaches the launches of its
    identity and config in either."""
    from dew.nn.kernels.lowered import reached_calls

    called, named, foreign = set(), set(), {}
    for call in reached_calls(lowered):
        # Its digest read once: a Triton or TPU call's parsed from its kernel's name.
        digest = call.launched
        if digest is None:
            if call.kind in TUNED_COMPILERS:
                foreign[f"{call.kind}: {call.name}"] = None
        elif call.caller is not None:
            called.add(digest)
        elif (launch := refusals.traced(digest)) is not None:
            named.add((launch.identity, launch.config))
    reached = [observed for observed in found if observed.digest is not None and (
        observed.digest in called or ((launch := refusals.traced(observed.digest)) is not None
                                      and (launch.identity, launch.config) in named))]
    return Reach(tuple(reached), tuple(foreign))


def _distinct_key(observed: Observed) -> tuple[str, tokamax.Op, Hashable]:
    """A launch is shared only within one GPU model's store."""
    return _mesh_kind(observed.placed), _identity(observed.keyed.op), observed.keyed.autotuning_cache_key


def _agreed_reach(reached: Reach, *, collective: bool = True) -> tuple[str | None, list[list[Observed]]]:
    """Agree on the launch order and every call a pick must satisfy before any rank settles or leaves.
    Construct the groups inside the agreement so that a failure to name a launch reaches all ranks."""
    calls: dict[tuple[str, tokamax.Op, Hashable], dict[tuple[Placement, str], Observed]] = {}

    def stated() -> list:
        for call in reached.observed:
            group = calls.setdefault(_distinct_key(call), {})
            group.setdefault((call.placed, _call_signature(call)), call)
        launches = []
        for group in calls.values():
            first = next(iter(group.values()))
            signatures = {(signature, _placement_facts(placed)) for placed, signature in group}
            launches.append([_launch_json(first.keyed), sorted(signatures)])
        return [launches, sorted({kind for kind, _, _ in calls}), list(reached.foreign)]

    _, kinds, _ = (_coordination.agreed_same("a tuning run's reach", stated) if collective else stated())
    if len(kinds) > 1:
        raise ValueError(f"a lowering's reached launches were chosen for GPUs of several models: {kinds}")
    return (kinds[0] if kinds else None), [list(group.values()) for group in calls.values()]


def _call_signature(observed: Observed) -> str:
    """A call as the store names a launch (`_launch_json`), what its taking a pick reads: its key's op and
    hooks (their traced keys, the same on every process, `KernelOp.keyed`, none traced again) and every other
    argument its own, its operands at their own shapes however nested (a row count its key buckets, a
    gathered table's length within a tuple)."""
    own, hooks = observed.arguments.arguments, observed.op.HOOKS
    arguments = {name: value if name in hooks or name not in own else shapes(own[name])
                 for name, value in observed.keyed.arguments.items()}
    signature = _launch_json(tokamax.BoundArguments(observed.keyed.op, arguments))
    if observed.admission is not None:
        signature["programs"] = {json.dumps(encoded(c), sort_keys=True): digest
                                 for c, digest in observed.admission.programs.items()}
    return json.dumps(signature, sort_keys=True)


def _placement_facts(placed: Placement) -> str:
    """The facts of the GPU a launch traced at `placed` was chosen for (`_placed_in`: its assumed target's
    and its concrete devices' own), stated as a pool's processes compare them (`_agreed_reach`)."""
    with _placed_in(placed):
        return generation.gpu_target()._rime_handle.semantic_key()


def _usable(timings: Timings, calls: Sequence[Observed]) -> Timings | None:
    """The fastest of `timings` that ran at a config every one of `calls` takes as its pick (`_takes`),
    pruned to it; None where none does: a call that could not take the pick falls back to its own derivation
    (`KernelOp.taken`), its config then differing from its peers'."""
    ran = timings.prune_errors()
    held = Timings({config: ran[config] for config in _takes(calls, list(ran))
                    if all(call.admission is None or ran[config].metadata.get("program")
                           == call.admission.programs[config]
                           for call in calls)})
    return held.prune() if held else None


def _takes(calls: Sequence[Observed], configs: Sequence[Hashable] | None = None) -> list[Hashable]:
    """Those of `configs` (the first call's space in its order where None) every one of `calls` takes as its
    pick, as `KernelOp.taken` reads one at the call's placement: in its key's space there (`_pick`; each space
    read once, every space's before any legality), and taken by the call's own arguments
    (`KernelOp.pinnable`)."""
    spaces = []
    for call in calls:
        with _placed_in(call.placed):
            if call.admission is not None:
                spaces.append(list(call.admission.programs))
            elif call.op.candidate_dependent():
                spaces.append([])  # No trace-owned evidence to apply to this observation.
            else:
                spaces.append(list(_live_bucket(call.op, call.keyed).autotuning_configs))
    held = [set(space) for space in spaces]
    common = [config for config in (spaces[0] if configs is None else configs)
              if all(config in space for space in held)]
    return [config for config in common if all(_legal(call, config) for call in calls)
            and len({call.admission.programs[config] for call in calls if call.admission is not None}) <= 1]


def _legal(call: Observed, config: Hashable) -> bool:
    """Whether `call`'s own arguments take `config` at its placement (`KernelOp.pinnable`)."""
    if call.admission is not None:
        return config in call.admission.programs
    with _placed_in(call.placed):
        return call.op.pinnable(call.arguments, call.op.completed(call.arguments, config))


def _effective(call: Observed) -> Hashable | None:
    """The pick `call` takes at its placement, as `KernelOp.taken` reads one (`_pick`, legal by its own
    arguments); None where it takes its own derivation."""
    with _placed_in(call.placed):
        if call.op.candidate_dependent():
            stored = call.keyed.cached_autotuning_data
            pick = _usable(stored, [call]) if isinstance(stored, Timings) else None
        else:
            pick = _pick(call.op, call.keyed)
        return call.op._measured_pick(call.arguments, pick)


def _is_oracle_timing(reading: tokamax.BenchmarkData | Exception) -> bool:
    """Whether `reading` is an off-GPU `nvgpu-lean` simulator estimate rather than a physical timing."""
    return isinstance(reading, tokamax.BenchmarkData) and reading.metadata.get("oracle") == "nvgpu-lean"


def _filtered_timings(timings: Timings, *, allow_oracle: bool) -> Timings | None:
    if allow_oracle:
        return timings
    physical = {cfg: reading for cfg, reading in timings.items() if not _is_oracle_timing(reading)}
    return Timings(physical) if physical else None


def _timings_of(observed: Observed, *, allow_oracle: bool = True) -> Timings | None:
    """Every timing that ran of `observed`'s launch on its GPU model (`_TIMINGS`: its store's and this
    process's measurements, whatever pick a settlement installed since), else its cached pick's, whichever
    its space at its placement holds, which `_usable` filters by every call; none where tokamax's cache is
    ignored (`--tokamax_ignore_autotuning_cache`), as a launch's own read takes none. When `allow_oracle` is
    False (physical silicon measurement on an attached GPU), off-GPU simulator estimates are excluded so
    they never satisfy a native `measure=True` sweep."""
    if tokamax_config.ignore_autotuning_cache.value:
        return None
    kind, (op, key) = _mesh_kind(observed.placed), _launch_key(observed.keyed)
    observed.op.get_autotuning_cache(kind)  # its store read in
    if ((held := _TIMINGS.get((op, kind), {}).get(key)) is not None
            and (kept := _filtered_timings(held, allow_oracle=allow_oracle)) is not None):
        return kept
    with _placed_in(observed.placed):
        stored = observed.keyed.cached_autotuning_data
    return _filtered_timings(stored, allow_oracle=allow_oracle) if isinstance(stored, Timings) else None


class Measurer(NamedTuple):
    """The GPU a process measures launches on (`_settle`): its model (`kind`, the store its picks key by), its
    facts (`target`: the attached GPU's, which a launch is timed for only where its placement chose it,
    `_chosen_for`), its timing of a launch's configs every call takes (`measured`, `_measured`'s) and its
    store of the timings (`store`, `_store`'s)."""

    kind: str
    target: targets.GpuTarget
    measured: Callable[[KernelOp, tokamax.BoundArguments, Sequence[Observed]], Timings]
    store: Callable[[str, _Fresh], None]


def _measurer(measure: bool) -> Measurer | None:
    """This process's measurer (`Measurer`) where `measure` and it has its GPU to itself
    (`_cache.measures_picks`): its attached GPU's, timing and storing; None where it measures none."""
    if not (measure and _cache.measures_picks()):
        return None
    # The device that runs the timing, its own facts whatever the caller assumes or its mesh names.
    device = get_default_device()
    return Measurer(device.device_kind, generation.device_target(device), _measured, _store)


def _chosen_for(placed: Placement, target: targets.GpuTarget) -> bool:
    """Whether a launch traced at `placed` was chosen for `target`: the GPU its placement states
    (`gpu_target` within it: the device it assumed, else its mesh's or the attached one's) is `target`,
    its kernels compiled for it, not interpreted. A launch an assumed device chose is never timed on another
    GPU, nor its timings stored in that GPU's picks."""
    with _placed_in(placed):
        chosen = generation.gpu_target()
    return (placed.assumption is None or not placed.assumption.interpreted) and chosen == target


class Settlement(NamedTuple):
    """What a settlement left (`_settle`): how many launches hold a call no pick fits, and whether it changed
    a launch's config on any rank, on which every rank lowers again."""

    pickless: int
    changed: bool


def _settle(reached: Reach, *, measurer: Measurer | None, collective: bool = True,
            record_settled: bool = False) -> Settlement:
    """Install rank zero's choices for the agreed launches and count those with a pickless call.
    Every call must accept the chosen config at its own placement. A change on any rank relowers all."""
    from dew.nn.kernels.tuning import settled_only, settled_picks

    kind, calls = _agreed_reach(reached, collective=collective)
    if kind is None:
        return Settlement(0, changed=False)

    def decided() -> list[JSON] | None:
        if collective and jax.process_index() != 0:
            return None
        decisions: list[JSON] = [None] * len(calls)
        timed = {}
        measuring = measurer if measurer is not None and measurer.kind == kind else None
        for index, group in enumerate(calls):
            observed = group[0]
            op, ba = observed.launch
            held = _timings_of(observed, allow_oracle=measuring is None)
            fastest = None if held is None else _usable(held, group)
            # Timed only at the placement of the first-traced call choosing it for the attached GPU, where its
            # candidates compile (`_candidate_compiles`), with each call's legality checked there.
            timing = None if fastest is not None or measuring is None else next(
                (call for call in group if _chosen_for(call.placed, measuring.target)), None)
            if timing is not None and measuring is not None:
                ordered = [timing, *(call for call in group if call is not timing)]
                measured = measuring.measured(timing.op, _live_bucket(timing.op, timing.keyed), ordered)
                if not (fresh := measured.prune_errors()):
                    _log.warning("no config of %s compiled or ran; it keeps its heuristic: %s",
                                 type(op).__name__, next(iter(measured.values()), None))
                    continue
                # Merged into those held, each config measured again replaced: this group's space is narrower
                # than another's whose pick the held timings still give. `_store` merges only what was
                # measured into what it holds as written, another writer's since kept.
                timings = Timings({**(held.prune_errors() if held is not None else {}), **fresh})
                identity, key = _launch_key(ba)
                _TIMINGS.setdefault((identity, kind), _Picks())[key] = timings
                # Stored at the placement they were measured at, its derivation theirs.
                with _placed_in(timing.placed):
                    timed[identity, key] = _described(timing.keyed, timing.admission), fresh
                fastest = _usable(timings, group)
            elif fastest is None and timing is None:
                from dew.nn.kernels import silicon_cal

                with _placed_in(observed.placed):
                    oracle_target = generation.gpu_target()
                    oracle_ba = _live_bucket(observed.op, observed.keyed)
                if silicon_cal.oracle_enabled_for(oracle_target):
                    oracle_sel = _oracle_measured(observed.op, oracle_ba, group)
                    fresh = oracle_sel.observations.prune_errors()
                    if oracle_sel.winner is not None and oracle_sel.winner in fresh:
                        identity, key = _launch_key(ba)
                        winner_entry = Timings({oracle_sel.winner: fresh[oracle_sel.winner]})
                        physical_held = (
                            {}
                            if held is None
                            else {
                                cfg: reading
                                for cfg, reading in held.prune_errors().items()
                                if not _is_oracle_timing(reading)
                            }
                        )
                        _TIMINGS.setdefault((identity, kind), _Picks())[key] = Timings({
                            **physical_held,
                            **winner_entry,
                        })
                        fastest = _usable(winner_entry, group)
            if fastest is not None:
                decisions[index] = _timings_json(fastest)
        if timed and measuring is not None:
            measuring.store(kind, timed)
        return decisions

    # All ranks already agreed on the ordered launch identities. Only the chosen timings cross the wire.
    if collective:
        _, votes = _coordination.agreed_values("settling kernel configs", decided, lambda choices: choices)
        chosen_decisions = votes[0]
    else:
        chosen_decisions = decided()
    settled = _records.listed(chosen_decisions, "decisions", what="one decision per launch",
                              read=lambda choice, _: None if choice is None else _timings(choice))

    def launched() -> list[list[Hashable | None]]:
        with settled_only() if record_settled else contextlib.nullcontext():
            return [[_effective(call) for call in group] for group in calls]

    traced = launched()
    for group, fastest in zip(calls, settled, strict=True):
        op, ba = group[0].launch
        picks, key = op.get_autotuning_cache(kind), ba.autotuning_cache_key
        agreed_picks = settled_picks(_identity(op), kind, _coordination.agreement_stream())
        if fastest is None:
            picks.pop(key, None)
            if record_settled:
                agreed_picks.pop(key, None)
        else:
            picks[key] = fastest
            if record_settled:
                agreed_picks[key] = fastest
    installed = launched()
    changed = installed != traced
    if collective:
        # A round that hears a peer's failure too, where the peer's settlement ended before it.
        changed = any(_coordination.agreed_values("settled kernel configs", lambda: installed != traced,
                                                  bool)[1])
    if changed:
        _cache.KERNEL_TUNES.set_global(_cache.KERNEL_TUNES.get_global() + 1)
    return Settlement(sum(any(config is None for config in group) for group in installed), changed=changed)
