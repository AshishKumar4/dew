"""Extraction (docs/design/algebra.md §6.5): thin Python view over Rime's native Rust greedy
DAG extractor, branch-and-bound exact extractor, in-process HiGHS MILP solver, and BLAKE3
`RIMEMLP1` verdict store (`rime_algebra::egraph::driver` + `rime_highs`)."""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Mapping
from typing import Protocol, Self

import _rime
from dew._cache import ALGEBRA
from dew._rime import algebra as _rime_algebra
from dew._rime.algebra import ArenaValue, Chunk
from dew._rime.facts import Work
from dew.algebra import records, stored

type CostLevelPayload = _rime.CostLevelDict


@dataclasses.dataclass(frozen=True)
class Level:
    """One level of a node's price (`Linear`): its `summed` pieces, each summed over the chosen nodes, its
    `peak`, the most of which any chosen node holds counts, and what it `added` beside them, summed."""

    summed: tuple[float, ...] = ()
    peak: float = 0.0
    added: float = 0.0


class Linear(Protocol):
    """A price extraction composes from its nodes' and compares level by level, in order (`levels`)."""

    def __lt__(self, other: Self) -> bool: ...
    def __le__(self, other: Self) -> bool: ...
    def __gt__(self, other: Self) -> bool: ...
    def __ge__(self, other: Self) -> bool: ...
    def __add__(self, other: Self) -> Self: ...
    def levels(self) -> tuple[Level, ...]: ...


Dearer = _rime.GreedyDearerError
"""A greedy extraction priced above the exact optimum where the oracle holds it to it."""


def valued(level: Level) -> float:
    """A composed price's `level` as one value: the larger of its pieces and its peak, plus its additions."""
    return max([*level.summed, level.peak]) + level.added


FEASIBLE = 1e-6
"""The relative slack a solved level's bound keeps for the next: above HiGHS's primal feasibility tolerance
(1e-7), below any price difference a level resolves (a millionth of its unit)."""

HIGHS_DEFAULTS = ("random_seed", "parallel", "threads", "time_limit", "mip_max_nodes",
                  "mip_abs_gap", "mip_feasibility_tolerance",
                  "primal_feasibility_tolerance", "dual_feasibility_tolerance",
                  "simplex_iteration_limit", "ipm_iteration_limit")
"""HiGHS's options a solve runs under that the oracle's (`Passes.oracle`) do not set."""


def oracle() -> tuple:
    """What a verdict of the oracle is a function of beside its program and Rime's code: HiGHS's version,
    the options the solves set (`Passes.oracle`) and HiGHS's own for the rest (`HIGHS_DEFAULTS`),
    the slack a level keeps (`FEASIBLE`), and Rime's checker version."""
    return _oracle(ALGEBRA.value.oracle)


def solver(*, exact: bool) -> tuple | None:
    """The identity of the HiGHS solves an extraction makes (`oracle`), wherever it makes them: under the
    oracle (`Passes.checked`) or an exact extraction (`derive.Reduction.exact`); None where it solves none."""
    return oracle() if exact or ALGEBRA.value.checked else None


@functools.cache
def _oracle(options: tuple[tuple[str, float | bool], ...]) -> tuple:
    identity = _rime.native_algebra_oracle_identity(list(options))
    if identity is None:
        raise RuntimeError("Rime was built without an in-process MILP oracle")
    return identity


def verdict_cache_dirs() -> tuple[str | None, list[str]]:
    """Returns `(writable_dir, fallback_dirs)` for Rust's BLAKE3 `RIMEMLP1` verdict cache.

    Never writes into the read-only shipped/`DEW_DERIVATIONS` store when both resolve to one directory.
    """
    cache_root = stored.directory()
    shipped_root = stored.shipped()
    shipped_dir = os.path.join(shipped_root, stored.VERDICTS)
    if stored._one_directory(cache_root, shipped_root):
        return None, [shipped_dir]
    writable = os.path.join(cache_root, stored.VERDICTS)
    return writable, [shipped_dir]


def record_verdict_telemetry(telemetry: _rime.VerdictTelemetryDict | Mapping[str, int] | None) -> None:
    """Replays Rust's per-outcome MILP verdict counters into `records.record_verdict`."""
    if not telemetry:
        return
    outcomes: tuple[records.VerdictOutcome, ...] = ("held", "solved", "refused", "unkeyable")
    for kind in outcomes:
        for _ in range(int(telemetry.get(kind, 0))):
            records.record_verdict(kind)


def resolve_native_outcome(
    outcome: _rime.NativeExtractedRegionDict,
) -> tuple[ArenaValue, list[CostLevelPayload], Work, Work, float]:
    """Resolves a `NativeExtractedRegionDict` into `(node, levels, main_work, seq_work, extra)`."""
    record_verdict_telemetry(outcome["verdict_telemetry"])
    return (
        _rime_algebra.decode_checked_dag(outcome["dag"]),
        list(outcome["total_cost"]),
        outcome["total_work"],
        outcome["total_seq_work"],
        float(outcome["total_extra"]),
    )


def resolve_native_chunk_outcome(
    outcome: _rime.NativeScanChunkDict,
) -> tuple[Chunk, Work]:
    """Resolves a native Rust `NativeScanChunkDict` into `(chunk_node, critical_work)`."""
    record_verdict_telemetry(outcome["verdict_telemetry"])
    node = _rime_algebra.decode_checked_dag(outcome["dag"])
    if not isinstance(node, Chunk):
        raise TypeError(f"expected Chunk root from chunk extraction, got {type(node).__name__}")
    return node, outcome["critical_work"]
