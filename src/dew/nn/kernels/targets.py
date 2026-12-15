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
    Control,
    Multiprocessor,
    RegisterRaises,
    capability,
    family_for as family,
)


@dataclasses.dataclass(frozen=True)
class Architecture:
    """Instruction-family legality, per-clock throughput rates, multiprocessor limits, and control costs."""

    issuers: tuple[str, ...]
    tensor_rates: Mapping[str, int] = dataclasses.field(default_factory=dict)
    multiprocessor: Multiprocessor | None = dataclasses.field(default_factory=Multiprocessor)
    vector_per_clock: float | None = None
    exponentials_per_clock: float | None = None
    integer_per_clock: float | None = None
    integer_multiply_adds_per_clock: float | None = None
    global_reduction_requests_per_clock: float | None = None
    whole_reduction_requests_per_clock: float | None = None
    pair_reduction_requests_per_clock: float | None = None
    l2_reduction_bytes_per_clock: float | None = None
    l2_shares_reductions: bool = False
    control: Control | None = None
    tma: bool = False
    dependent_launch: bool = False
    tmem_columns: int | None = None
    scoped_vmem: int | None = None
    vmem_bytes: int | None = None
    deep_left_copy: float = 1.0
    cluster: int = 1
    portable_max_cluster_ctas: int = 1
    nonportable_max_cluster_ctas: int = 1
    block_scales: bool = False
    float16: bool = True
    fp32_by_bf16_precise: bool = True
    accurate_exp: bool = True

    @property
    def family(self) -> str | None:
        return self.issuers[0] if self.issuers else None

    @property
    def wgmma(self) -> bool:
        return "wgmma" in self.issuers

    @property
    def fp8(self) -> bool:
        return "8bit" in self.tensor_rates


@functools.cache
def architecture(generation: str) -> Architecture | None:
    """Strict instruction-family lookup from Rust `rime-facts` (never guesses unknown future SMs)."""
    raw = _facts.architecture_raw(generation)
    if raw is None:
        return None
    return Architecture(
        issuers=raw["issuers"],
        tensor_rates=MappingProxyType(dict(raw["tensor_rates"])),
        multiprocessor=raw["multiprocessor"],
        vector_per_clock=raw["vector_per_clock"],
        exponentials_per_clock=raw["exponentials_per_clock"],
        integer_per_clock=raw["integer_per_clock"],
        integer_multiply_adds_per_clock=raw["integer_multiply_adds_per_clock"],
        global_reduction_requests_per_clock=raw["global_reduction_requests_per_clock"],
        whole_reduction_requests_per_clock=raw["whole_reduction_requests_per_clock"],
        pair_reduction_requests_per_clock=raw["pair_reduction_requests_per_clock"],
        l2_reduction_bytes_per_clock=raw["l2_reduction_bytes_per_clock"],
        l2_shares_reductions=raw["l2_shares_reductions"],
        control=raw["control"],
        tma=raw["tma"],
        dependent_launch=raw["dependent_launch"],
        tmem_columns=raw["tmem_columns"],
        scoped_vmem=raw["scoped_vmem"],
        vmem_bytes=raw["vmem_bytes"],
        deep_left_copy=raw["deep_left_copy"],
        cluster=raw["cluster"],
        portable_max_cluster_ctas=raw["portable_max_cluster_ctas"],
        nonportable_max_cluster_ctas=raw["nonportable_max_cluster_ctas"],
        block_scales=raw["block_scales"],
        float16=raw["float16"],
        fp32_by_bf16_precise=raw["fp32_by_bf16_precise"],
        accurate_exp=raw["accurate_exp"],
    )


@dataclasses.dataclass(frozen=True)
class Measured:
    """Part-specific measured memory-system and launch telemetry."""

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
    """Die-specific step and in-kernel dependent-path latencies at its measured clock."""

    step: float | None = None
    kernel_step: float | None = None
    product: tuple[float, float] | None = None
    barrier: float | None = None
    copy: tuple[float, float] | None = None
    mma: tuple[float, float] | None = None
    fence: tuple[float, float] | None = None
    store: tuple[float, float] | None = None
    store_reduce: tuple[float, float] | None = None


UNCLOCKED = Clocked()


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

    def __post_init__(self) -> None:
        object.__setattr__(self, "dense_peaks", _frozen(self.dense_peaks))
        object.__setattr__(self, "measured", _frozen(self.measured))
        object.__setattr__(self, "clocked", _frozen(self.clocked))
        object.__setattr__(self, "host_links", _frozen(self.host_links))
        object.__setattr__(self, "clocks", self._part(self.clocked) or UNCLOCKED)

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
            {
                k: (
                    m.fixed,
                    m.bytes_per_second,
                    m.launch,
                    m.handoff,
                    m.loaded_clock,
                    m.l2_bytes_per_second,
                    m.copy,
                    m.summed_walks,
                )
                for k, m in self.measured.items()
            },
            {
                k: (
                    c.step,
                    c.kernel_step,
                    c.product,
                    c.barrier,
                    c.copy,
                    c.mma,
                    c.fence,
                    c.store,
                    c.store_reduce,
                )
                for k, c in self.clocked.items()
            },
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
        found = capability(self.generation)
        if found is None:
            return None
        return (32 if found >= (9, 0) else 4) * 2**20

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
        if architecture(self.generation) is None and (tpu(self) or self.generation == "tpu"):
            return False
        return self.architecture.accurate_exp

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

    def _part[Fact](self, by_part: Mapping[str, Fact]) -> Fact | None:
        keys = [prefix for prefix in by_part if self.device_kind.startswith(prefix)]
        return by_part[max(keys, key=len)] if keys else None

    @property
    def peaks(self) -> Mapping[str, float]:
        return self._part(self.dense_peaks) or {}

    @property
    def host_link_rate(self) -> float | None:
        return self._part(self.host_links)

    @property
    def part(self) -> Measured | None:
        return self._part(self.measured)

    def _measured_or(self, field: str, fallback: float | None) -> float | None:
        measured = None if self.part is None else getattr(self.part, field)
        return fallback if measured is None else measured

    @property
    def memory_rate(self) -> float | None:
        return self._measured_or("bytes_per_second", self.memory_bandwidth)

    @property
    def loaded_clock_hz(self) -> float | None:
        return self._measured_or("loaded_clock", self.clock_hz)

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
    def fence_latency(self) -> tuple[float, float] | None:
        return self.clocks.fence

    @property
    def barrier_seconds(self) -> float | None:
        return self.clocks.barrier

    @property
    def l2_rate(self) -> float | None:
        return None if self.part is None else self.part.l2_bytes_per_second

    @property
    def copy_latency(self) -> tuple[float, float] | None:
        measured = None if self.part is None else self.part.copy
        return measured if measured is not None else self.clocks.copy

    @property
    def fixed_seconds(self) -> float | None:
        part = self.part
        return None if part is None else part.fixed

    @property
    def launch_seconds(self) -> float | None:
        part = self.part
        return None if part is None else part.launch

    @property
    def summed_walks(self) -> bool:
        part = self.part
        return part is not None and part.summed_walks

    @property
    def handoff_seconds(self) -> float | None:
        part = self.part
        return None if part is None else part.handoff

    @property
    def bf16_peak(self) -> float | None:
        return self.peaks.get("bf16")

    @property
    def fp8_peak(self) -> float | None:
        return self.peaks.get("fp8")

    def tensor_rate(self, mode: str) -> float | None:
        rate = self.tensor_rates.get(mode)
        peak = self.bf16_peak
        if rate is None or not (peak and self.multiprocessors and self.clock_hz):
            return rate
        return rate * min(1.0, peak / (self.tensor_rates["16bit"] * self.multiprocessors * self.clock_hz))


def _target_from_row(row: Mapping) -> GpuTarget:
    return GpuTarget(
        row["generation"],
        row["device_kind"],
        row["shared_limit"],
        dense_peaks=row["dense_peaks"],
        aliases=row["aliases"],
        multiprocessors=row["multiprocessors"],
        clock_hz=row["clock_hz"],
        memory_bandwidth=row["memory_bandwidth"],
        memory=row["memory"],
        l2_bytes=row["l2_bytes"],
        l2_partitions=row["l2_partitions"],
        measured={k: Measured(*vals) for k, vals in row["measured"].items()},
        clocked={k: Clocked(*vals) for k, vals in row["clocked"].items()},
        int8_triton_gemm=row["int8_triton_gemm"],
        triton_gemm_fusions=row["triton_gemm_fusions"],
        dot_merger=row["dot_merger"],
        vmem_rate=row["vmem_rate"],
        compile_topology=row["compile_topology"],
        host_links=row["host_links"],
    )


def _build_catalog() -> dict[str, GpuTarget]:
    return {gen: _target_from_row(row) for gen, row in _facts.catalog_targets_raw().items()}


def _build_sku_catalog() -> dict[tuple[str, str], GpuTarget]:
    return {key: _target_from_row(row) for key, row in _facts.catalog_skus_raw().items()}


TARGETS: dict[str, GpuTarget] = _build_catalog()
SKU_TARGETS: dict[tuple[str, str], GpuTarget] = _build_sku_catalog()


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
    if tpu(target) and target.scoped_vmem is not None:
        return target.kernel_vmem or target.scoped_vmem
    return target.shared_limit or SHARED_BUDGET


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
