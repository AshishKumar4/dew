"""Unified hardware facts, multiprocessor model, `Work`/`Chain`/`Rates`/`UnitSeconds`, and
shared cost-pricing engine backed directly by Rust `rime-facts` (`_rime`).

100% JAX-free at import time so `dew.nn.kernels.targets` and `_dew_torch` import this module
without loading JAX or NumPy. All pricing math executes natively in Rust.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import gzip
import itertools
import json
import logging
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import rime as _rime

if TYPE_CHECKING:
    import numpy as np
    from jax.experimental import pallas as pl
    from rime._rime import LaunchFeatureDict, ScheduleGraphDict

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
GraphScheduleRanker = _rime.GraphScheduleRanker
NodeSiliconProfile = _rime.NodeSiliconProfile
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
    NodeSiliconProfile,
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
refine_finalists_with_oracle = _rime.facts_refine_finalists_with_oracle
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
def sku_catalog() -> Mapping[tuple[str, str], TargetHandle]:
    """Single cached catalog snapshot shared by `targets.SKU_TARGETS` and SKU resolution."""
    return catalog_skus()


@functools.cache
def _sku_index() -> tuple[tuple[str, str, bool], ...]:
    """Lightweight `(sku_id, device_kind, has_pinned_facts)` index derived once from `sku_catalog()`."""
    return tuple(
        (sku_id, handle.device_kind, any(row[0] == "clockMHz" for row in handle.provenance))
        for (sku_id, _isa), handle in sku_catalog().items()
    )


@functools.cache
def sku_for_device(identifier: str, *, pinned_only: bool = False) -> str | None:
    """Canonical SKU id (`'b200'`, `'h100'`, `'gh200'`, ...) for `identifier`, or `None` if unknown
    (or lacking pinned hardware facts when `pinned_only=True`)."""
    entries = _sku_index()
    matched: tuple[str, bool] | None = None
    for sku_id, device_kind, pinned in entries:
        if identifier == device_kind:
            matched = (sku_id, pinned)
            break
    if matched is None:
        lowered = identifier.lower()
        for sku_id, _device_kind, pinned in entries:
            if lowered == sku_id:
                matched = (sku_id, pinned)
                break
    if matched is None:
        prefix_matches = [
            (len(device_kind), sku_id, pinned)
            for sku_id, device_kind, pinned in entries
            if identifier.startswith(device_kind)
        ]
        if prefix_matches:
            _, sku_id, pinned = max(prefix_matches, key=lambda entry: entry[0])
            matched = (sku_id, pinned)
    if matched is None or (pinned_only and not matched[1]):
        return None
    return matched[0]


def _device_kind_of(target: TargetLike | str) -> str:
    if isinstance(target, str):
        return target
    if isinstance(target, TargetHandle):
        return target.device_kind
    return target._rime_handle.device_kind


HYBRID_RANKER_WEIGHT: float = 0.30
"""Blending weight for `default_schedule_ranker` over Layer 1 + GBDT log-runtime predictions
(10-fold group-disjoint multi-GPU CV: cuts top-1 regret from 6.64% to 2.20% and P95 from 30.34% to 11.04%)."""


def _load_packaged_json(filename: str):
    return json.loads(gzip.decompress(Path(__file__).with_name(filename).read_bytes()))


@functools.cache
def default_calibrator() -> ResidualCalibrator:
    """Pre-calibrated Layer 2 GBDT `ResidualCalibrator` shipped with Dew."""
    return ResidualCalibrator.from_dict(_load_packaged_json("residual_calibrator.json.gz"))


@functools.cache
def default_schedule_ranker() -> GraphScheduleRanker:
    """Pre-calibrated listwise `GraphScheduleRanker` neural IR ranker shipped with Dew."""
    return GraphScheduleRanker.from_dict(_load_packaged_json("schedule_ranker.json.gz"))


def blend_with_schedule_ranker(
    calibrator: ResidualCalibrator,
    sku: str,
    family: str,
    physics_seconds: float,
    estimate: ResidualEstimate,
    graph: ScheduleGraphDict | None,
    *,
    ranker: GraphScheduleRanker | None,
    weight: float = HYBRID_RANKER_WEIGHT,
) -> ResidualEstimate:
    """Blend a catalog-basis Layer 2 GBDT `estimate` with `ranker`'s listwise `ScheduleGraph` residual
    prediction over Layer 1 when `(sku, family)` has active Layer 2 calibration."""
    if ranker is None or graph is None or weight <= 0.0:
        return estimate
    if not calibrator.gbdt_active_for(sku=sku, family=family):
        return estimate
    layer1_mu = calibrator.predict(physics_seconds, sku=sku, family=family, features=None).log_mu
    gnn_mu = layer1_mu + float(ranker.predict_log_residual(graph))
    blended_mu = (1.0 - weight) * estimate.log_mu + weight * gnn_mu
    return ResidualEstimate.from_lognormal(estimate.physics_seconds, blended_mu, estimate.log_sigma)


def launch_feature_input(
    work: Work,
    programs: int,
    resident: int,
    warps: float,
    live: Sequence[int] = (),
    *,
    shared_bytes_cta: int | None = None,
) -> LaunchFeatureDict:
    """Canonical per-launch summary dict accepted by `extract_residual_features`, preserving
    unknown `shared_bytes_cta=None` (omitted) distinctly from explicit `shared_bytes_cta=0`."""
    out: LaunchFeatureDict = {
        "work": work,
        "programs": max(1, int(programs)),
        "resident": max(1, int(resident)),
        "warps": float(warps),
        "live_regs": float(max(live)) if live else 0.0,
    }
    if shared_bytes_cta is not None:
        out["shared_bytes_cta"] = int(shared_bytes_cta)
    return out


def has_lean_work(work: Work) -> bool:
    """Whether `work` has any positive resource demand extractable by `extract_residual_features`."""
    return (
        work.device_bytes > 0
        or work.l2_bytes > 0
        or work.shared_bytes > 0
        or work.flops > 0
        or work.tf32_flops > 0
        or work.fp8_flops > 0
        or work.nvfp4_flops > 0
        or work.nvfp4_k96_flops > 0
        or work.exponentials > 0
        or work.operations > 0
        or work.conversions > 0
        or work.integer_operations > 0
        or work.integer_multiply_adds > 0
        or work.shuffles > 0
        or work.control > 0
        or work.issue_excess > 0
    )


def extract_quote_features(
    target: TargetLike | str,
    launches: Sequence[LaunchFeatureDict],
    physics_seconds: float,
    *,
    sm_clock_mhz: float | None = None,
) -> tuple[float, ...] | None:
    """Extract canonical 23-d residual features for a pinned-SKU native quote, or `None` when the
    target has no pinned hardware facts or zero extractable work."""
    if physics_seconds <= 0 or not launches:
        return None
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    if sku is None or not any(has_lean_work(launch["work"]) for launch in launches):
        return None
    _, features = extract_residual_features(
        sku, launches, rime_seconds=physics_seconds, sm_clock_mhz=sm_clock_mhz
    )
    return tuple(features)


def calibration_active(
    target: TargetLike | str,
    family: str,
    *,
    calibrator: ResidualCalibrator | None = None,
) -> bool:
    """Whether Layer 2 GBDT residual calibration is active for `(target, family)`."""
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    if sku is None:
        return False
    cal = default_calibrator() if calibrator is None else calibrator
    return bool(cal.gbdt_active_for(sku=sku, family=family))


def silicon_profile(
    target: TargetLike | str,
    *,
    sm_clock_mhz: float | None = None,
    dram_bytes_per_s: float | None = None,
    l2_bytes_per_s: float | None = None,
    tensor16_flops_per_s: float | None = None,
    launch_gap_seconds: float | None = None,
) -> NodeSiliconProfile | None:
    """Resolve a pinned-SKU `NodeSiliconProfile` from live probe measurements or catalog defaults,
    returning `None` for non-pinned SKUs."""
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    if sku is None:
        return None
    if (
        sm_clock_mhz is None
        and dram_bytes_per_s is None
        and l2_bytes_per_s is None
        and tensor16_flops_per_s is None
        and launch_gap_seconds is None
    ):
        return NodeSiliconProfile.catalog(sku)
    clock = (
        float(sm_clock_mhz)
        if sm_clock_mhz is not None
        else NodeSiliconProfile.catalog(sku).spec_clock_mhz
    )
    return NodeSiliconProfile.from_probe(
        sku,
        clock,
        dram_bytes_per_s=dram_bytes_per_s,
        l2_bytes_per_s=l2_bytes_per_s,
        tensor16_flops_per_s=tensor16_flops_per_s,
        launch_gap_seconds=launch_gap_seconds,
    )


_log = logging.getLogger(__name__)


def is_valid_sm_clock(target: TargetLike | str, sm_clock_mhz: float | None) -> bool:
    """Whether `sm_clock_mhz` is a physically valid operating clock for `target`'s pinned SKU
    (rejecting idle P8 spikes and non-finite readings via `NodeSiliconProfile.from_probe`)."""
    if sm_clock_mhz is None or not math.isfinite(sm_clock_mhz) or sm_clock_mhz <= 0.0:
        return False
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    if sku is None:
        return False
    try:
        NodeSiliconProfile.from_probe(sku, float(sm_clock_mhz))
    except ValueError:
        return False
    return True


def validated_silicon_profile(
    target: TargetLike | str,
    *,
    sm_clock_mhz: float | None = None,
    base: NodeSiliconProfile | None = None,
    dram_bytes_per_s: float | None = None,
    l2_bytes_per_s: float | None = None,
    tensor16_flops_per_s: float | None = None,
    launch_gap_seconds: float | None = None,
) -> NodeSiliconProfile | None:
    """Build or update a pinned-SKU `NodeSiliconProfile` through native physical-range validation,
    discarding out-of-range idle clock or throughput samples cleanly while retaining prior valid
    `base` scales (or catalog defaults) instead of raising `ValueError`."""
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    if sku is None:
        return None
    catalog = NodeSiliconProfile.catalog(sku)
    prior = base if base is not None and base.sku == sku else None
    fallback_clock = prior.measured_clock_mhz if prior is not None else catalog.spec_clock_mhz
    valid_clock = fallback_clock
    if is_valid_sm_clock(sku, sm_clock_mhz):
        assert sm_clock_mhz is not None
        valid_clock = float(sm_clock_mhz)
    elif sm_clock_mhz is not None:
        _log.debug("discarding out-of-range SM clock %s MHz for %s", sm_clock_mhz, sku)

    def _reclock(existing: NodeSiliconProfile, clock_mhz: float) -> NodeSiliconProfile:
        new_scale = clock_mhz / float(existing.spec_clock_mhz)
        ratio = new_scale / float(existing.clock_scale)
        updated = dict(existing.to_dict())
        updated["measured_clock_mhz"] = clock_mhz
        updated["clock_scale"] = new_scale
        # L2 and tensor units are SM-clocked; HBM DRAM bandwidth and launch gap stay independent.
        # Validate each projected scale independently so one out-of-range rate never discards valid
        # HBM DRAM, launch gap, or sibling scales.
        for field, base_val in (("l2_scale", existing.l2_scale), ("tensor_scale", existing.tensor_scale)):
            scaled = float(base_val) * ratio
            candidate = dict(updated)
            candidate[field] = scaled
            try:
                NodeSiliconProfile.from_dict(candidate)
                updated[field] = scaled
            except ValueError:
                updated[field] = new_scale
        return NodeSiliconProfile.from_dict(updated)

    has_rates = any(
        val is not None
        for val in (dram_bytes_per_s, l2_bytes_per_s, tensor16_flops_per_s, launch_gap_seconds)
    )
    if prior is not None and not has_rates:
        return _reclock(prior, valid_clock)
    if has_rates:
        try:
            return NodeSiliconProfile.from_probe(
                sku,
                valid_clock,
                dram_bytes_per_s=dram_bytes_per_s,
                l2_bytes_per_s=l2_bytes_per_s,
                tensor16_flops_per_s=tensor16_flops_per_s,
                launch_gap_seconds=launch_gap_seconds,
            )
        except ValueError as err:
            _log.debug("discarding out-of-range silicon probe rates for %s (%s)", sku, err)
    if prior is not None:
        return _reclock(prior, valid_clock)
    return NodeSiliconProfile.from_probe(sku, valid_clock)


def normalize_measured_to_catalog(
    measured_seconds: float,
    profile: NodeSiliconProfile,
    *,
    features: Sequence[float] | None = None,
    launch_count: int = 1,
) -> float:
    """Map a live-device pure-kernel CUPTI duration (`DeviceTime.behind`, excluding inter-launch
    host gaps) onto the pinned catalog operating point (`catalog_work + launch_count *
    spec_launch_gap_seconds`) so locally fitted calibrators match `profile.adjust_estimate`."""
    if not math.isfinite(measured_seconds) or measured_seconds <= 0.0:
        return measured_seconds
    n_launches = max(0, int(launch_count))
    mult = (
        float(profile.runtime_multiplier_for_features(features))
        if features is not None
        else 1.0 / float(profile.clock_scale)
    )
    if not math.isfinite(mult) or mult <= 0.0:
        return measured_seconds
    catalog_s = measured_seconds / mult + n_launches * float(profile.spec_launch_gap_seconds)
    return catalog_s if math.isfinite(catalog_s) and catalog_s > 0.0 else measured_seconds


def schedule_graph_of(
    target: TargetLike | str,
    launches: Sequence[LaunchFeatureDict],
    physics_seconds: float,
    *,
    sm_clock_mhz: float | None = None,
    agg_features: Sequence[float] | None = None,
) -> ScheduleGraphDict | None:
    """Build a canonical per-launch `ScheduleGraph` dict (`node_features`, `edges`, `global_features`)
    for `GraphScheduleRanker` from emitted native launches on a pinned SKU."""
    agg = (
        tuple(agg_features)
        if agg_features is not None
        else extract_quote_features(target, launches, physics_seconds, sm_clock_mhz=sm_clock_mhz)
    )
    if agg is None:
        return None
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    if sku is None:
        return None
    node_features: list[list[float]] = []
    for launch in launches:
        try:
            _, nf = extract_residual_features(
                sku, [launch], rime_seconds=None, sm_clock_mhz=sm_clock_mhz
            )
            node_features.append(list(nf))
        except ValueError:
            node_features.append(list(agg))
    edges = [(i, i + 1) for i in range(len(node_features) - 1)]
    return {
        "node_features": node_features,
        "edges": edges,
        "global_features": list(agg),
    }


def calibrated_seconds(
    target: TargetLike | str,
    family: str,
    launches: Sequence[LaunchFeatureDict],
    physics_seconds: float,
    *,
    calibrator: ResidualCalibrator | None = None,
    ranker: GraphScheduleRanker | None = None,
    sm_clock_mhz: float | None = None,
    profile: NodeSiliconProfile | None = None,
) -> float:
    """Calibrated expected runtime in seconds when Layer 2 GBDT (+ shipped `GraphScheduleRanker`
    hybrid blend) is active for `(sku, family)` or a live `NodeSiliconProfile` adjusts the estimate;
    returns `physics_seconds` unchanged otherwise."""
    if physics_seconds <= 0 or not launches:
        return physics_seconds
    gbdt_active = calibration_active(target, family, calibrator=calibrator)
    if not gbdt_active and profile is None:
        return physics_seconds
    sku = sku_for_device(_device_kind_of(target), pinned_only=True)
    cal = default_calibrator() if calibrator is None else calibrator
    effective_ranker = default_schedule_ranker() if (calibrator is None and ranker is None) else ranker
    features = extract_quote_features(target, launches, physics_seconds, sm_clock_mhz=sm_clock_mhz)
    if gbdt_active and features is not None:
        assert sku is not None
        est = cal.predict(physics_seconds, sku=sku, family=family, features=features)
        if effective_ranker is not None:
            graph = schedule_graph_of(
                target, launches, physics_seconds, sm_clock_mhz=sm_clock_mhz, agg_features=features
            )
            est = blend_with_schedule_ranker(
                cal, sku, family, physics_seconds, est, graph, ranker=effective_ranker
            )
    elif profile is not None:
        est = ResidualEstimate.from_lognormal(physics_seconds, math.log(physics_seconds), 0.0)
    else:
        return physics_seconds
    if profile is not None:
        est = profile.adjust_estimate(est, features=features, launch_count=len(launches))
    return est.mu_seconds


class EmittedLaunch(NamedTuple):
    """Single typed emitted-launch record shared by `quote_emitted`, `emission.quote_launches`, `merged`,
    and `attention_mosaic` (rows 18914, 18984)."""

    name: str
    work: Work
    programs: int
    resident: int
    warps: float
    live: tuple[int, ...] = ()
    shared_bytes_cta: int | None = None


class NativeQuote(NamedTuple):
    """Single canonical analytical quote and residual feature inputs for a sequence of emitted native
    launches on a GPU target."""

    seconds: float
    launches: tuple[LaunchFeatureDict, ...]
    per_kernel: tuple[tuple[str, float], ...]

    def by_kernel(self) -> dict[str, float]:
        """Analytical seconds summed by kernel name."""
        grouped: dict[str, float] = collections.defaultdict(float)
        for name, seconds in self.per_kernel:
            grouped[name] += seconds
        return dict(grouped)

    def calibrated(
        self,
        target: TargetLike,
        family: str,
        *,
        profile: NodeSiliconProfile | None = None,
    ) -> float:
        """Calibrated whole-product seconds on `target` for `family`."""
        if profile is None:
            return calibrated_seconds(target, family, self.launches, self.seconds)
        return calibrated_seconds(target, family, self.launches, self.seconds, profile=profile)


def quote_emitted(launches: Sequence[EmittedLaunch], target: TargetLike) -> NativeQuote:
    """Price each `EmittedLaunch` on `target` once, returning total native seconds, canonical residual
    feature inputs, and per-kernel `(name, seconds)` entries (row 18914)."""
    total = 0.0
    launch_inputs: list[LaunchFeatureDict] = []
    per_kernel: list[tuple[str, float]] = []
    for launch in launches:
        seconds = launch_seconds(
            launch.work, launch.programs, target, resident=launch.resident, warps=launch.warps
        )
        total += seconds
        launch_inputs.append(
            launch_feature_input(
                launch.work,
                launch.programs,
                launch.resident,
                launch.warps,
                launch.live,
                shared_bytes_cta=launch.shared_bytes_cta,
            )
        )
        per_kernel.append((launch.name, seconds))
    return NativeQuote(total, tuple(launch_inputs), tuple(per_kernel))


def price_emitted(launches: Sequence[EmittedLaunch], target: TargetLike, family: str | None) -> float:
    """Price `launches` on `target` through one analytical/residual path, constructing residual feature
    quotes only when `(target, family)` has an active Layer 2 model (row 18948)."""
    if family is not None and calibration_active(target, family):
        return quote_emitted(launches, target).calibrated(target, family)
    return sum(
        launch_seconds(emitted.work, emitted.programs, target, warps=emitted.warps, resident=emitted.resident)
        for emitted in launches
    )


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
