"""Extraction (docs/design/algebra.md §6.5): thin HiGHS solver driver over Rime's native Rust
greedy DAG extractor, branch-and-bound exact extractor, and stateful `RimeMilpSession`
(`rime_algebra::engine::MilpSession`). All MILP level construction, exact reachable-DAG pricing,
oracle comparison, and DAG reconstruction live exclusively in Rust."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, Self

import numpy as np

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
                  "simplex_iteration_limit", "ipm_iteration_limit")
"""HiGHS's options a solve runs under that the oracle's (`Passes.oracle`) do not set."""


def oracle() -> tuple:
    """What a verdict of the oracle is a function of beside its program and Dew's code: SciPy's and HiGHS's
    versions, the options the solves set (`Passes.oracle`) and HiGHS's own for the rest (`HIGHS_DEFAULTS`),
    and the slack a level keeps (`FEASIBLE`)."""
    return _oracle(ALGEBRA.value.oracle)


def solver(*, exact: bool) -> tuple | None:
    """The identity of the HiGHS solves an extraction makes (`oracle`), wherever it makes them: under the
    oracle (`Passes.checked`) or an exact extraction (`derive.Reduction.exact`); None where it solves none."""
    return oracle() if exact or ALGEBRA.value.checked else None


@functools.cache
def _oracle(options: tuple[tuple[str, float | bool], ...]) -> tuple:
    import scipy

    core = importlib.import_module("scipy.optimize._highspy._core")
    solver_inst = core._Highs()
    defaults = tuple((name, solver_inst.getOptionValue(name)[1]) for name in HIGHS_DEFAULTS
                     if name not in dict(options))
    version = (core.HIGHS_VERSION_MAJOR, core.HIGHS_VERSION_MINOR, core.HIGHS_VERSION_PATCH)
    return scipy.__version__, version, options, defaults, FEASIBLE


def _drive_milp_session(
    session: _rime.RimeMilpSession,
) -> tuple[ArenaValue, list[CostLevelPayload], Work, Work, float]:
    """Drives a native Rust `RimeMilpSession` by forwarding each sparse CSR step to verdict-cached HiGHS."""
    from scipy.sparse import csr_array

    while (step := session.next_step()) is not None:
        width = int(step["width"])
        cost_vec = np.asarray(step["cost_vec"], dtype=np.float64)
        row_data = np.asarray(step["row_data"], dtype=np.float64)
        row_indices = np.asarray(step["row_indices"], dtype=np.int32)
        row_indptr = np.asarray(step["row_indptr"], dtype=np.int32)
        row_lower = np.asarray(step["row_lower"], dtype=np.float64)
        row_upper = np.asarray(step["row_upper"], dtype=np.float64)
        integrality = np.asarray(step["integrality"], dtype=np.float64)
        var_lower = np.asarray(step["var_lower"], dtype=np.float64)
        var_upper = np.asarray(step["var_upper"], dtype=np.float64)
        matrix = csr_array((row_data, row_indices, row_indptr), shape=(len(row_lower), width))
        arrays = (
            cost_vec,
            matrix.data,
            matrix.indices,
            matrix.indptr,
            row_lower,
            row_upper,
            integrality,
            var_lower,
            var_upper,
        )
        solved = _solved(
            _verdict_name(arrays),
            width,
            cost_vec,
            matrix,
            row_lower,
            row_upper,
            integrality,
            (var_lower, var_upper),
        )
        opt_value, sol = solved
        dual_bound = solved.dual_bound if isinstance(solved, _SolvedResult) else None
        session.submit_solution(float(opt_value), sol.tolist(), dual_bound)

    resolved = session.finish()
    return (
        _rime_algebra.decode_arena(resolved["arena"]),
        list(resolved["total_cost"]),
        resolved["total_work"],
        resolved["total_seq_work"],
        float(resolved["total_extra"]),
    )


def verdict_cache_dirs() -> tuple[str | None, list[str]]:
    """Returns `(writable_dir, fallback_dirs)` for Rust's BLAKE3 `RIMEMLP1` verdict cache."""
    writable = os.path.join(stored.directory(), stored.VERDICTS)
    shipped_dir = os.path.join(stored.shipped(), stored.VERDICTS)
    fallbacks = [shipped_dir] if shipped_dir != writable else []
    return writable, fallbacks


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
    """Resolves a native Rust `NativeExtractedRegionDict` into `(node, levels, main_work, seq_work, extra)`."""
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


def resolve_outcome(
    outcome: _rime.ExtractedRegionOutcomeDict,
    *,
    exact: bool = False,
    checked: bool = False,
    carry_mode: bool = False,
) -> tuple[ArenaValue, list[CostLevelPayload], Work, Work, float]:
    """Resolves a Rust `ExtractedRegionOutcome` dict into `(node, levels, main_work, seq_work, extra)`.

    When Rust branch-and-bound exhausts its step budget (`status == "needs_external_milp"`), drives
    the Rust `RimeMilpSession` through verdict-cached HiGHS; Rust enforces `Dearer` and reconstructs
    the verified arena natively.
    """
    del exact, checked, carry_mode
    if outcome["status"] == "complete":
        return (
            _rime_algebra.decode_arena(outcome["arena"]),
            list(outcome["total_cost"]),
            outcome["total_work"],
            outcome["total_seq_work"],
            float(outcome["total_extra"]),
        )
    if outcome["status"] == "needs_external_milp":
        return _drive_milp_session(outcome["session"])
    raise ValueError(f"unknown extraction outcome status {outcome['status']!r}")


def resolve_chunk_outcome(
    outcome: _rime.ScanChunkOutcomeDict, *, checked: bool = False
) -> tuple[Chunk, Work]:
    """Resolves a Rust `ChunkDeriveOutcome` dict into `(chunk_node, critical_work)`."""
    del checked
    if outcome["status"] == "complete":
        node = _rime_algebra.decode_arena(outcome["arena"])
        critical_work = outcome["critical_work"]
    elif outcome["status"] == "needs_external_milp":
        node, _, critical_work, _, _ = _drive_milp_session(outcome["session"])
    else:
        raise ValueError(f"unknown chunk extraction outcome status {outcome['status']!r}")
    if not isinstance(node, Chunk):
        raise TypeError(f"expected Chunk root from chunk extraction, got {type(node).__name__}")
    return node, critical_work


class _SolvedResult(tuple[float, np.ndarray]):
    """2-tuple `(opt_value, sol)` carrying HiGHS's optional verified `dual_bound`."""

    dual_bound: float | None

    def __new__(cls, opt_value: float, sol: np.ndarray, dual_bound: float | None) -> _SolvedResult:
        inst = super().__new__(cls, (opt_value, sol))
        inst.dual_bound = dual_bound
        return inst


def _solved(name: str | None, width: int, cost: np.ndarray, matrix, lower: np.ndarray, upper: np.ndarray,
            integrality: np.ndarray, bounds: tuple[np.ndarray, np.ndarray], *,
            read: Callable[[str, int], stored.Verdict] = stored.verdict) -> tuple[float, np.ndarray]:
    """An integer program's optimum and its `width` variables' values: the verdict `name` where the store
    holds it (`read`, `stored.verdict`), else HiGHS's under the oracle's options (`scipy.optimize.milp`),
    kept (`stored.keep_verdict`). Each solve is recorded by its outcome (`records.record_verdict`)."""
    from scipy.optimize import milp

    if name is None:
        records.record_verdict("unkeyable")
    else:
        found = read(name, width)
        if found.held is not None:
            records.record_verdict("held")
            return _SolvedResult(found.held[0], found.held[1], found.dual_bound)
        records.record_verdict("refused" if found.refused else "solved")
    optimum = milp(cost, constraints=(matrix, lower, upper), integrality=integrality, bounds=bounds,
                   options=dict(ALGEBRA.value.oracle))
    if optimum.status == 2:
        raise ValueError(f"no DAG of the e-graph's nodes holds its root: {optimum.message}")
    if not optimum.success or optimum.x is None:
        raise RuntimeError(f"HiGHS proved no optimum of the extraction (status {optimum.status}): "
                           f"{optimum.message}")
    opt_val = float(optimum.fun)
    raw_db = optimum.get("mip_dual_bound")
    dual_bound: float | None = (
        float(raw_db) if isinstance(raw_db, (int, float)) and math.isfinite(float(raw_db)) else None
    )
    if name is not None:
        stored.keep_verdict(name, opt_val, optimum.x, dual_bound=dual_bound)
    return _SolvedResult(opt_val, optimum.x, dual_bound)


def _verdict_name(arrays: Sequence[np.ndarray]) -> str | None:
    """The name of the oracle's verdict on the integer program `arrays` state: their bytes, each with its
    type and shape, the solver's identity (`oracle`), and the code that writes and reads a verdict
    (`stored.verdict_code` of `_solved`); None where that code is unread."""
    code = stored.verdict_code(_solved)
    if code is None:
        return None
    digest = hashlib.blake2b(repr((oracle(), code)).encode(), digest_size=20)
    for array in arrays:
        held = np.ascontiguousarray(array)
        digest.update(f"{held.dtype.str}{held.shape}".encode())
        digest.update(memoryview(held).cast("B"))
    return digest.hexdigest()
