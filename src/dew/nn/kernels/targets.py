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


@dataclasses.dataclass(frozen=True)
class GpuTarget:
    """One generation's device prefixes, peaks, block memory, and measured deployment telemetry."""

    generation: str
    device_kind: str
    shared_limit: int | None = None
    dense_peaks: Mapping[str, Mapping[str, float]] = dataclasses.field(default_factory=dict, hash=False)
    aliases: tuple[str, ...] = ()
    multiprocessors: int | None = None
    clock_hz: float | None = None
    memory_bandwidth: float | None = None
    memory: int | None = None
    l2_bytes: int | None = None
    l2_partitions: int | None = None
    measured: Mapping[str, Measured] = dataclasses.field(default_factory=dict, hash=False)
    clocked: Mapping[str, Clocked] = dataclasses.field(default_factory=dict, hash=False)
    int8_triton_gemm: bool = False
    triton_gemm_fusions: bool = True
    dot_merger: bool = False
    vmem_rate: float | None = None
    compile_topology: str | None = None
    host_links: Mapping[str, float] = dataclasses.field(kw_only=True, hash=False)
    clocks: Clocked = dataclasses.field(init=False, repr=False, compare=False, hash=False, default=UNCLOCKED)

    @classmethod
    def _from_handle(cls, handle: _facts.TargetHandle) -> GpuTarget:
        made = object.__new__(cls)
        object.__setattr__(made, "_native_target", handle)
        object.__setattr__(made, "generation", handle.generation)
        object.__setattr__(made, "device_kind", handle.device_kind)
        object.__setattr__(made, "shared_limit", handle.shared_limit)
        object.__setattr__(made, "dense_peaks", _frozen(handle.dense_peaks))
        object.__setattr__(made, "aliases", handle.aliases)
        object.__setattr__(made, "multiprocessors", handle.multiprocessors)
        object.__setattr__(made, "clock_hz", handle.clock_hz)
        object.__setattr__(made, "memory_bandwidth", handle.memory_bandwidth)
        object.__setattr__(made, "memory", handle.memory)
        object.__setattr__(made, "l2_bytes", handle.l2_bytes)
        object.__setattr__(made, "l2_partitions", handle.l2_partitions)
        object.__setattr__(
            made, "measured", _frozen({k: Measured(**v) for k, v in handle.measured.items()})
        )
        object.__setattr__(
            made, "clocked", _frozen({k: Clocked(**v) for k, v in handle.clocked.items()})
        )
        object.__setattr__(made, "int8_triton_gemm", handle.int8_triton_gemm)
        object.__setattr__(made, "triton_gemm_fusions", handle.triton_gemm_fusions)
        object.__setattr__(made, "dot_merger", handle.dot_merger)
        object.__setattr__(made, "vmem_rate", handle.vmem_rate)
        object.__setattr__(made, "compile_topology", handle.compile_topology)
        object.__setattr__(made, "host_links", _frozen(handle.host_links))
        object.__setattr__(made, "clocks", Clocked(**handle.clocks()))
        return made

    def __post_init__(self) -> None:
        object.__setattr__(self, "dense_peaks", _frozen(self.dense_peaks))
        object.__setattr__(self, "measured", _frozen(self.measured))
        object.__setattr__(self, "clocked", _frozen(self.clocked))
        object.__setattr__(self, "host_links", _frozen(self.host_links))
        object.__setattr__(self, "clocks", Clocked(**self._rime_handle.clocks()))

    def __getstate__(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "_native_target"}

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)

    @property
    def _rime_handle(self) -> _facts.TargetHandle:
        held = self.__dict__.get("_native_target")
        if held is not None:
            return held
        handle = _facts.TargetHandle(
            self.generation,
            self.device_kind,
            self.shared_limit,
            {k: dict(v) for k, v in self.dense_peaks.items()},
            list(self.aliases),
            self.multiprocessors,
            self.clock_hz,
            self.memory_bandwidth,
            self.memory,
            self.l2_bytes,
            self.l2_partitions,
            self.measured,
            self.clocked,
            self.int8_triton_gemm,
            self.triton_gemm_fusions,
            self.dot_merger,
            self.vmem_rate,
            self.compile_topology,
            dict(self.host_links),
        )
        object.__setattr__(self, "_native_target", handle)
        return handle

    @property
    def architecture(self) -> Architecture:
        return architecture(self.generation) or Architecture(())

    @property
    def reference_workspace(self) -> int | None:
        return self._rime_handle.reference_workspace()

    @property
    def tensor_rates(self) -> Mapping[str, int]:
        return self.architecture.tensor_rates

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
    def kernel_vmem(self) -> int | None:
        return None if self.vmem_bytes is None else self.vmem_bytes // 2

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
    def product_latency(self) -> tuple[float, float] | None:
        return self.clocks.product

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
    def barrier_seconds(self) -> float | None:
        return self.clocks.barrier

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
    key: GpuTarget._from_handle(handle) for key, handle in _facts.catalog_skus().items()
}


def sku_target(identifier: str) -> GpuTarget | None:
    """Resolves a target-qualified SKU directly from the unified Rust `SKU_TARGETS` catalog by
    exact device kind, case-insensitive SKU id, or longest SKU `device_kind` prefix."""
    for target in SKU_TARGETS.values():
        if identifier == target.device_kind:
            return target
    lowered = identifier.lower()
    for (sku_id, _isa), target in SKU_TARGETS.items():
        if lowered == sku_id:
            return target
    prefix_matches = [
        (len(target.device_kind), target)
        for target in SKU_TARGETS.values()
        if identifier.startswith(target.device_kind)
    ]
    if prefix_matches:
        best = max(prefix_matches, key=lambda entry: entry[0])[1]
        return dataclasses.replace(best, device_kind=identifier)
    return None


def tpu(target: GpuTarget) -> bool:
    """Whether `target` is a TPU target."""
    return target.device_kind.startswith("TPU")


def shared_budget(target: GpuTarget) -> int:
    """Scratch memory budget in bytes for a program on `target`."""
    return target._rime_handle.shared_budget()


__all__ = [
    "CUDA_EXPONENTIALS",
    "INTEGER_PER_CLOCK",
    "SETMAXNREG",
    "SHARED_BUDGET",
    "SKU_TARGETS",
    "TARGETS",
    "UNCLOCKED",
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
    "shared_budget",
    "sku_target",
    "tpu",
]
