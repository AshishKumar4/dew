"""Unified hardware facts, multiprocessor model, `Work`/`Chain`/`Rates`/`UnitSeconds`, and
shared cost-pricing engine backed directly by Rust `rime-facts` (`_rime`).

100% JAX-free at import time so `dew.nn.kernels.targets` and `_dew_torch` import this module
without loading JAX or NumPy. All pricing math executes natively in Rust.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import _rime

if TYPE_CHECKING:
    import numpy as np
    from jax.experimental import pallas as pl

CUDA_EXPONENTIALS: float = _rime.CUDA_EXPONENTIALS
INTEGER_PER_CLOCK: float = _rime.INTEGER_PER_CLOCK
SHARED_BUDGET: int = _rime.SHARED_BUDGET
SETMAXNREG: _rime.RegisterRaises = _rime.SETMAXNREG
SUMMED_UNITS: tuple[str, ...] = tuple(_rime.SUMMED_UNITS)
ISSUED_UNITS: tuple[str, ...] = tuple(_rime.ISSUED_UNITS)
RESIDUAL_FEATURE_NAMES: tuple[str, ...] = tuple(_rime.RESIDUAL_FEATURE_NAMES)

RegisterRaises = _rime.RegisterRaises
Control = _rime.Control
Multiprocessor = _rime.Multiprocessor
Architecture = _rime.Architecture
CandidateSelection = _rime.CandidateSelection
ResidualEstimate = _rime.ResidualEstimate
ResidualCalibrator = _rime.ResidualCalibrator
Chain = _rime.Chain
Work = _rime.Work
Rates = _rime.Rates
UnitSeconds = _rime.UnitSeconds
Serial = _rime.Serial
TargetHandle = _rime.TargetHandle

VALUE_TYPES: tuple[type, ...] = (
    RegisterRaises,
    Control,
    Multiprocessor,
    Architecture,
    ResidualCalibrator,
    Chain,
    Work,
    Rates,
    UnitSeconds,
    Serial,
)
VALUE_TYPES_BY_NAME: dict[str, type] = {cls.__name__: cls for cls in VALUE_TYPES}

capability = _rime.facts_capability
architecture_for = _rime.facts_architecture_for
family_for = _rime.facts_family_for
catalog_targets = _rime.facts_catalog_targets
catalog_skus = _rime.facts_catalog_skus
target_by_sku = _rime.facts_target_by_sku
sku_bounds_summary = _rime.facts_sku_bounds_summary
sku_roofline_bound = _rime.facts_sku_roofline_bound
select_candidates = _rime.facts_select_candidates
extract_residual_features = _rime.facts_extract_residual_features
is_free_primitive_name = _rime.facts_is_free_primitive
reconcile_nvgpu_lean_facts = _rime.reconcile_nvgpu_lean_facts

followed = _rime.facts_followed
repeated = _rime.facts_repeated
most = _rime.facts_most
multiplied = _rime.facts_multiplied
issued = _rime.facts_issued
nvfp4_product = _rime.facts_nvfp4_product
units = _rime.facts_units
latency_bound = _rime.facts_latency_bound
spanned = _rime.facts_spanned
step_latency = _rime.facts_step_latency
path = _rime.facts_path
chained = _rime.facts_chained
waited_whole = _rime.facts_waited_whole
core_computed = _rime.facts_core_computed
copy_exposed = _rime.facts_copy_exposed
grouped = _rime.facts_grouped
overlapped = _rime.facts_overlapped
walked = _rime.facts_walked
seconds = _rime.facts_seconds
wave = _rime.facts_wave
waved_spans = _rime.facts_waved_spans
sharing = _rime.facts_sharing
busiest_programs = _rime.facts_busiest_programs
streamed = _rime.facts_streamed
launch_seconds = _rime.facts_launch_seconds
fused_pieces = _rime.facts_fused_pieces
fused_unpriced = _rime.facts_fused_unpriced
walk_pieces = _rime.facts_walk_pieces
walk_unpriced = _rime.facts_walk_unpriced
walk_tiebreak = _rime.facts_walk_tiebreak
cheaper_values = _rime.facts_cheaper_values

MOSAIC_DIVISION: Work = _rime.facts_mosaic_division()
IEEE_DIVISION: Work = _rime.facts_ieee_division()
SOFTWARE_DIVISION: dict[tuple[bool, str | None], Work] = {
    (is_cuda, kind): _rime.facts_software_division(is_cuda, kind)
    for is_cuda in (True, False)
    for kind in (None, "approximate", "accurate")
}
TPU_PASSES: dict[str, int] = {
    name: passes
    for name in ("DEFAULT", "HIGH", "HIGHEST")
    if (passes := _rime.facts_tpu_passes(name)) is not None
}


class TargetView:
    """Slotted base marker for Python views backed by a single native `TargetHandle`."""

    __slots__ = ()

    @property
    def _rime_handle(self) -> TargetHandle:
        raise NotImplementedError


type TargetLike = TargetHandle | TargetView


def target_handle_of(value) -> TargetHandle | None:
    """Native `TargetHandle` backing `value` (`TargetHandle` or exact slotted `TargetView`), else None."""
    if isinstance(value, TargetHandle):
        return value
    if isinstance(value, TargetView) and not type(value).__dictoffset__:
        return value._rime_handle
    return None


@functools.cache
def rates(target: TargetLike, *, device: bool) -> Rates:
    """Cached per-second unit rates for `target` (per-SM or whole-device), computed in Rust."""
    return _rime.facts_rates(target, device=device)


@functools.cache
def core_rates(target: TargetLike) -> Rates:
    """Cached single-program rates on `target` (including TPU core HBM share), computed in Rust."""
    return _rime.facts_core_rates(target)


def by_buffer(combined: Callable[[float, float], float], *reads: tuple[float, ...]) -> tuple[float, ...]:
    """Combines per-buffer device-read tuples element-wise with 0.0 fill for shorter tuples."""
    return tuple(functools.reduce(combined, each) for each in itertools.zip_longest(*reads, fillvalue=0.0))


def spread[Count: (int, "np.ndarray")](programs: Count, over: int) -> Count:
    """Ceiling division of `programs` across `over` slots (supports both `int` and `np.ndarray`)."""
    if isinstance(programs, int):
        return _rime.facts_spread_int(programs, over)
    return -(-programs // over)


@dataclasses.dataclass(frozen=True)
class SegmentSteps:
    """Actual steps of each segment, summed over all roles and programs (not per-role shares)."""

    counts: tuple[int, ...]


class Unpriced(ValueError):
    """A primitive in a kernel's body no rule of a count prices (`emission.emitted`), or a product or copy of
    no array (`transfer_work.unreffed`)."""


@dataclasses.dataclass(frozen=True)
class Stated:
    """Launch cost statement beside a kernel's emission (`emission.costed`)."""

    steps: float
    bytes_accessed: int | None = None
    longest: float | None = None
    tiles: float | None = None
    issued: float | None = None
    segments: tuple[float, ...] | SegmentSteps | None = None
    bounded: bool = False
    common: bool = False
    streamed: float | None = None
    alike: tuple[tuple[int, ...], ...] | None = None

    @property
    def segment_shares(self) -> tuple[float, ...] | None:
        """Weights for issue and endpoints. Only `SegmentSteps` also constrains the aggregate reads."""
        if isinstance(self.segments, SegmentSteps):
            return tuple(count / self.steps for count in self.segments.counts) if self.steps else None
        return self.segments


@functools.cache
def itemsize_bits(dtype) -> int:
    """Bit width of a JAX/NumPy dtype, cached per dtype."""
    import jax

    return jax.dtypes.itemsize_bits(dtype)


def stored_bytes(shape: tuple, dtype) -> int:
    """Bytes an array of `shape` and `dtype` occupies in memory (packed sub-byte dtypes included)."""
    return math.prod(shape) * itemsize_bits(dtype) // 8


def stored(*arrays) -> int:
    """Total bytes occupied once by non-extended arrays (`stored_bytes`)."""
    import jax
    import jax.numpy as jnp

    return int(
        sum(
            stored_bytes(array.shape, array.dtype)
            for array in arrays
            if not jnp.issubdtype(array.dtype, jax.dtypes.extended)
        )
    )


def estimate(flops: float, *arrays, transcendentals: float = 0) -> pl.CostEstimate:
    """Pallas custom-call `CostEstimate` from FLOPs, transcendentals, and array footprints."""
    from jax.experimental import pallas as pl

    return pl.CostEstimate(
        flops=round(flops),
        transcendentals=round(transcendentals),
        bytes_accessed=stored(*arrays),
    )
