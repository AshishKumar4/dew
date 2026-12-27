"""GPU and TPU hardware facts backed by Rust `rime-facts` (`dew._rime.facts`).

Single source of truth: all architecture legality, per-clock throughput rates, multiprocessor
limits, control costs, and SKU catalog rows live in Rust `rime-facts` with target-qualified
provenance. This module stays 100% JAX-free so non-JAX reference environments (`_dew_torch`)
import it without loading JAX.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Iterable, Iterator, Mapping
from types import MappingProxyType

from dew._rime import facts as _facts
from dew._rime.facts import (
    CUDA_EXPONENTIALS,
    INTEGER_PER_CLOCK,
    SETMAXNREG,
    SHARED_BUDGET,
    Architecture,
    Control,
    Multiprocessor,
    RegisterRaises,
    capability,
    family_for as family,
)


@dataclasses.dataclass(frozen=True)
class Measured:
    """Measured deployment telemetry for one GPU model, round-tripped by field name with Rust."""

    fixed: float | None = None
    bytes_per_second: float | None = None
    launch: float | None = None
    handoff: float | None = None
    loaded_clock: float | None = None
    l2_bytes_per_second: float | None = None
    copy: tuple[float, float] | None = None
    summed_walks: bool = False


@dataclasses.dataclass(frozen=True)
class Clocked:
    """Clocked per-die instruction and transfer latencies, round-tripped by field name with Rust."""

    step: float | None = None
    kernel_step: float | None = None
    product: tuple[float, float] | None = None
    barrier: float | None = None
    copy: tuple[float, float] | None = None
    mma: tuple[float, float] | None = None
    fence: tuple[float, float] | None = None
    store: tuple[float, float] | None = None
    store_reduce: tuple[float, float] | None = None
    gather: tuple[float, float] | None = None
    tmem_load: tuple[float, float] | None = None


UNCLOCKED = Clocked()


WARP_PRODUCT_ROWS = 16
"""The rows of a warp's tensor-core product (`mma.sync`'s `m16`, at every operand dtype: PTX ISA, Warp
Level Matrix Multiply-Accumulate), which every CUDA target from sm80 issues (`Architecture.issuers`): the
fewest rows a product's launch walks a tile of."""


MMA = "mma.sync"
MMA_FED = "mma.sync.fed"
MMA_PRODUCED = "mma.sync.produced"
WGMMA = "wgmma"
WGMMA_FED = "wgmma.fed"


def register_bundles(device: Architecture, issuer: str, *, produced: bool = False) -> tuple[str, ...]:
    """Register-accumulator bundles for one issuer, in launch order. WGMMA reads TMA rings.
    Warp MMA can instead use cp.async on a device without TMA."""
    if issuer == WGMMA:
        return (WGMMA, WGMMA_FED) if device.tma else ()
    if issuer != MMA:
        return ()
    if not device.tma:
        return (MMA,)
    return (MMA_FED, MMA_PRODUCED) if produced else (MMA_FED,)


@functools.cache
def architecture(generation: str) -> Architecture | None:
    """Strict instruction-family lookup from Rust `rime-facts` (never guesses unknown future SMs)."""
    return _facts.architecture_for(generation)


class Frozen(Mapping):
    """Immutable mapping backed by a private `MappingProxyType`, picklable for cache keys."""

    __slots__ = ("_items",)

    def __new__(cls, entries: Mapping | Iterable = ()):
        made = super().__new__(cls)
        object.__setattr__(made, "_items", MappingProxyType(dict(entries)))
        return made

    def __init__(self, entries: Mapping | Iterable = ()):
        del entries

    def __setattr__(self, name: str, value) -> None:
        raise TypeError(f"a Frozen mapping's {name} is never set")

    def __delattr__(self, name: str) -> None:
        raise TypeError(f"a Frozen mapping's {name} is never deleted")

    def __getitem__(self, key):
        return self._items[key]

    def __iter__(self) -> Iterator:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def __repr__(self) -> str:
        return f"Frozen({self._items!r})"

    def __reduce__(self) -> tuple:
        return Frozen, (dict(self._items),)


def _frozen(value):
    if isinstance(value, Mapping):
        return Frozen({key: _frozen(entry) for key, entry in value.items()})
    return value


_NATIVE_SCALAR_FIELDS = frozenset({
    "generation",
    "device_kind",
    "shared_limit",
    "aliases",
    "multiprocessors",
    "clock_hz",
    "memory_bandwidth",
    "memory",
    "l2_bytes",
    "l2_partitions",
    "int8_triton_gemm",
    "triton_gemm_fusions",
    "dot_merger",
    "vmem_rate",
    "compile_topology",
})


_GPU_TARGET_PICKLE_VERSION = 1


def _restore_gpu_target(version: int, state: object) -> GpuTarget:
    """Reconstruct a `GpuTarget` from a versioned, module-independent pure-Python state dict."""
    if version != _GPU_TARGET_PICKLE_VERSION or not isinstance(state, dict):
        raise ValueError(
            f"unsupported serialized GpuTarget format version {version} "
            f"(expected {_GPU_TARGET_PICKLE_VERSION}): compile it ahead again"
        )
    normalized = state if "schema_version" in state else {"schema_version": 1, **state}
    return GpuTarget._from_handle(_facts.TargetHandle.from_state_dict(normalized))


class GpuTarget(_facts.TargetView):
    """Native-backed view over Rust `rime_facts::TargetHandle` (zero eager Python field copies,
    single provenance-preserving override path via `replace`/`copy.replace`, single serialization
    path via `TargetHandle`)."""

    __slots__ = ("_native_target", "_views")

    generation: str
    device_kind: str
    shared_limit: int | None
    dense_peaks: Mapping[str, Mapping[str, float]]
    aliases: tuple[str, ...]
    multiprocessors: int | None
    clock_hz: float | None
    memory_bandwidth: float | None
    memory: int | None
    l2_bytes: int | None
    l2_partitions: int | None
    measured: Mapping[str, Measured]
    clocked: Mapping[str, Clocked]
    int8_triton_gemm: bool
    triton_gemm_fusions: bool
    dot_merger: bool
    vmem_rate: float | None
    compile_topology: str | None
    host_links: Mapping[str, float]
    clocks: Clocked

    def __setattr__(self, name: str, value) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot assign to field {name!r}")

    def __delattr__(self, name: str) -> None:
        raise dataclasses.FrozenInstanceError(f"cannot delete field {name!r}")

    def __init__(
        self,
        generation: str,
        device_kind: str,
        shared_limit: int | None = None,
        dense_peaks: Mapping[str, Mapping[str, float]] | None = None,
        aliases: tuple[str, ...] = (),
        multiprocessors: int | None = None,
        clock_hz: float | None = None,
        memory_bandwidth: float | None = None,
        memory: int | None = None,
        l2_bytes: int | None = None,
        l2_partitions: int | None = None,
        measured: Mapping[str, Measured] | None = None,
        clocked: Mapping[str, Clocked] | None = None,
        int8_triton_gemm: bool = False,
        triton_gemm_fusions: bool = True,
        dot_merger: bool = False,
        vmem_rate: float | None = None,
        compile_topology: str | None = None,
        *,
        host_links: Mapping[str, float],
    ) -> None:
        handle = _facts.TargetHandle(
            generation,
            device_kind,
            shared_limit,
            dense_peaks or None,
            list(aliases),
            multiprocessors,
            clock_hz,
            memory_bandwidth,
            memory,
            l2_bytes,
            l2_partitions,
            measured,
            clocked,
            int8_triton_gemm,
            triton_gemm_fusions,
            dot_merger,
            vmem_rate,
            compile_topology,
            host_links,
        )
        object.__setattr__(self, "_native_target", handle)
        object.__setattr__(self, "_views", {})

    @classmethod
    def _from_handle(cls, handle: _facts.TargetHandle) -> GpuTarget:
        made = object.__new__(cls)
        object.__setattr__(made, "_native_target", handle)
        object.__setattr__(made, "_views", {})
        return made

    def replace(self, **changes) -> GpuTarget:
        return GpuTarget._from_handle(self._native_target.replace(**changes))

    __replace__ = replace

    def __getattr__(self, name: str):
        handle: _facts.TargetHandle = object.__getattribute__(self, "_native_target")
        if name in _NATIVE_SCALAR_FIELDS:
            return getattr(handle, name)
        views: dict[str, object] = object.__getattribute__(self, "_views")
        if name in views:
            return views[name]
        if name == "dense_peaks":
            views[name] = _frozen(handle.dense_peaks)
        elif name == "measured":
            views[name] = _frozen({k: Measured(**v) for k, v in handle.measured.items()})
        elif name == "clocked":
            views[name] = _frozen({k: Clocked(**v) for k, v in handle.clocked.items()})
        elif name == "host_links":
            views[name] = _frozen(handle.host_links)
        elif name == "clocks":
            views[name] = Clocked(**handle.clocks())
        else:
            raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")
        return views[name]

    def __reduce__(self) -> tuple:
        return (
            _restore_gpu_target,
            (_GPU_TARGET_PICKLE_VERSION, self._native_target.to_state_dict()),
        )

    def __setstate__(self, state: dict) -> None:
        if "_native_target" in state:
            handle = state["_native_target"]
        else:
            handle = _facts.TargetHandle(
                state["generation"],
                state["device_kind"],
                state.get("shared_limit"),
                state.get("dense_peaks") or None,
                list(state.get("aliases", ())),
                state.get("multiprocessors"),
                state.get("clock_hz"),
                state.get("memory_bandwidth"),
                state.get("memory"),
                state.get("l2_bytes"),
                state.get("l2_partitions"),
                state.get("measured") or None,
                state.get("clocked") or None,
                state.get("int8_triton_gemm", False),
                state.get("triton_gemm_fusions", True),
                state.get("dot_merger", False),
                state.get("vmem_rate"),
                state.get("compile_topology"),
                state.get("host_links") or None,
            )
        object.__setattr__(self, "_native_target", handle)
        object.__setattr__(self, "_views", {})

    def __eq__(self, other) -> bool:
        if not isinstance(other, GpuTarget):
            return NotImplemented
        return self._native_target == other._native_target

    def __hash__(self) -> int:
        return hash(self._native_target)

    def __repr__(self) -> str:
        return f"GpuTarget({self.generation!r}, {self.device_kind!r})"

    @property
    def _rime_handle(self) -> _facts.TargetHandle:
        return self._native_target

    @property
    def architecture(self) -> Architecture:
        return architecture(self.generation) or Architecture(())

    @property
    def reference_workspace(self) -> int | None:
        return self._rime_handle.reference_workspace()

    @property
    def wgmma(self) -> bool:
        return self.architecture.wgmma

    @property
    def tmem_columns(self) -> int | None:
        return self.architecture.tmem_columns

    @property
    def scoped_vmem(self) -> int | None:
        return self.architecture.scoped_vmem

    @property
    def float16(self) -> bool:
        return self.architecture.float16

    @property
    def accurate_exp(self) -> bool:
        return self._rime_handle.accurate_exp()

    @property
    def fp32_by_bf16_precise(self) -> bool:
        return self.architecture.fp32_by_bf16_precise

    @property
    def vmem_bytes(self) -> int | None:
        return self.architecture.vmem_bytes

    @property
    def deep_left_copy(self) -> float:
        return self.architecture.deep_left_copy

    @property
    def multiprocessor(self) -> Multiprocessor:
        if self.architecture.multiprocessor is None:
            raise ValueError(f"a {self.generation} target has no CUDA multiprocessor")
        return self.architecture.multiprocessor

    @property
    def device_kind_prefixes(self) -> tuple[str, ...]:
        return tuple(self.dense_peaks)

    @property
    def peaks(self) -> Mapping[str, float]:
        key = self._rime_handle.peaks_key()
        return self.dense_peaks[key] if key is not None else {}

    @property
    def host_link_rate(self) -> float | None:
        return self._rime_handle.host_link_rate()

    @property
    def part(self) -> Measured | None:
        raw = self._rime_handle.part()
        return None if raw is None else Measured(**raw)

    @property
    def memory_rate(self) -> float | None:
        return self._rime_handle.memory_rate()

    @property
    def loaded_clock_hz(self) -> float | None:
        return self._rime_handle.loaded_clock_hz()

    @property
    def step_seconds(self) -> float | None:
        return self.clocks.step

    @property
    def kernel_step_seconds(self) -> float | None:
        return self.clocks.kernel_step

    @property
    def mma_latency(self) -> tuple[float, float] | None:
        return self.clocks.mma

    @property
    def store_latency(self) -> tuple[float, float] | None:
        """A waited TMA store's fixed seconds and seconds a byte on this die at its clock (`Clocked.store`);
        None where unmeasured."""
        return self.clocks.store

    @property
    def store_reduce_latency(self) -> tuple[float, float] | None:
        """A waited TMA reduction's fixed seconds and seconds a byte on this die at its clock
        (`Clocked.store_reduce`); None where unmeasured."""
        return self.clocks.store_reduce

    @property
    def gather_latency(self) -> tuple[float, float] | None:
        """A TMA gather4's fixed seconds and seconds an instruction on one multiprocessor of this die at
        its clock (`Clocked.gather`); None where unmeasured."""
        return self.clocks.gather

    @property
    def tmem_load_latency(self) -> tuple[float, float] | None:
        """A waited tcgen05.ld's fixed seconds and seconds per byte moved from tensor memory into one
        warpgroup's registers (32x32b loads of a chunk's columns) on one multiprocessor at its clock
        (`Clocked.tmem_load`); None where unmeasured."""
        return self.clocks.tmem_load

    @property
    def fence_latency(self) -> tuple[float, float] | None:
        return self.clocks.fence

    @property
    def l2_rate(self) -> float | None:
        return self._rime_handle.l2_rate()

    @property
    def copy_latency(self) -> tuple[float, float] | None:
        return self._rime_handle.copy_latency()

    @property
    def fixed_seconds(self) -> float | None:
        return self._rime_handle.fixed_seconds()

    @property
    def launch_seconds(self) -> float | None:
        return self._rime_handle.launch_seconds()

    @property
    def summed_walks(self) -> bool:
        return self._rime_handle.summed_walks()

    @property
    def handoff_seconds(self) -> float | None:
        return self._rime_handle.handoff_seconds()

    @property
    def bf16_peak(self) -> float | None:
        return self.peaks.get("bf16")

    @property
    def fp8_peak(self) -> float | None:
        return self.peaks.get("fp8")

    def tensor_rate(self, mode: str) -> float | None:
        return self._rime_handle.tensor_rate(mode)


TARGETS: dict[str, GpuTarget] = {
    gen: GpuTarget._from_handle(handle) for gen, handle in _facts.catalog_targets().items()
}
SKU_TARGETS: dict[tuple[str, str], GpuTarget] = {
    key: GpuTarget._from_handle(handle) for key, handle in _facts.sku_catalog().items()
}
_SKU_BY_ID: dict[str, GpuTarget] = {sku_id: target for (sku_id, _isa), target in SKU_TARGETS.items()}


@functools.lru_cache
def pricing_key(target: GpuTarget) -> GpuTarget:
    """`target` as a price reads it: every fact but the memory a launch is fitted to, which prices no work,
    schedule or extraction (a GPU of one family and rates at any memory prices alike)."""
    return target if target.memory is None else target.replace(memory=None)


def sku_target(identifier: str) -> GpuTarget | None:
    """Resolves a target-qualified SKU directly from the unified Rust `SKU_TARGETS` catalog by
    exact device kind, case-insensitive SKU id, or longest SKU `device_kind` prefix."""
    sku_id = _facts.sku_for_device(identifier)
    if sku_id is None:
        return None
    target = _SKU_BY_ID[sku_id]
    if identifier == target.device_kind or identifier.lower() == sku_id:
        return target
    # A host can report a different name for the same compute part. Use its own
    # link and any name-specific rates, and carry the SKU's other rates with it
    # into the native handle used for pricing and serialization.
    part = target._rime_handle
    named = part.replace(device_kind=identifier)
    inherited = {}
    for field, key in (("dense_peaks", _facts.TargetHandle.peaks_key),
                       ("measured", _facts.TargetHandle.measured_key),
                       ("clocked", _facts.TargetHandle.clocked_key)):
        if key(named) is None and (source := key(part)) is not None:
            rates = getattr(part, field)
            inherited[field] = {**rates, identifier: rates[source]}
    if inherited:
        named = part.replace(device_kind=identifier, **inherited)
    return GpuTarget._from_handle(named)


def tpu(target: GpuTarget) -> bool:
    """Whether `target` is a TPU target."""
    return target.device_kind.startswith("TPU")


def shared_budget(target: GpuTarget) -> int:
    """Scratch memory budget in bytes for a program on `target`."""
    return target._rime_handle.shared_budget()


__all__ = [
    "CUDA_EXPONENTIALS",
    "INTEGER_PER_CLOCK",
    "MMA",
    "MMA_FED",
    "MMA_PRODUCED",
    "SETMAXNREG",
    "SHARED_BUDGET",
    "SKU_TARGETS",
    "TARGETS",
    "UNCLOCKED",
    "WGMMA",
    "WGMMA_FED",
    "Architecture",
    "Clocked",
    "Control",
    "Frozen",
    "GpuTarget",
    "Measured",
    "Multiprocessor",
    "RegisterRaises",
    "architecture",
    "capability",
    "family",
    "register_bundles",
    "shared_budget",
    "sku_target",
    "tpu",
]
