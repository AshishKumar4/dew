"""Extraction (docs/design/algebra.md §6.5): thin Python view over Rime's native Rust greedy
DAG extractor, branch-and-bound exact extractor, in-process HiGHS MILP solver, and BLAKE3
`RIMEMLP1` verdict store (`rime_algebra::egraph::driver` + `rime_highs`)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, TypedDict

import rime as _rime

from dew._cache import ALGEBRA
from dew._rime import algebra as _rime_algebra
from dew._rime.algebra import ArenaValue, Chunk
from dew._rime.facts import Work
from dew.algebra import stored
from dew.telemetry import derivations

if TYPE_CHECKING:
    from rime._rime import CostLevelDict, NativeExtractedRegionDict, NativeScanChunkDict, VerdictTelemetryDict


def oracle() -> tuple:
    """What a verdict of the oracle is a function of beside its program and Rime's code: HiGHS's version,
    the options the solves set (`Passes.oracle`) and HiGHS's effective defaults for the rest,
    the slack a level keeps (Rime's `FEASIBLE_SLACK`), and Rime's checker version."""
    return _oracle(ALGEBRA.value.oracle)


def solver(*, exact: bool) -> tuple | None:
    """The identity of the HiGHS solves an extraction makes (`oracle`), wherever it makes them: under the
    oracle (`Passes.checked`) or an exact extraction (`derive.Reduction.exact`); None where it solves none."""
    return oracle() if exact or ALGEBRA.value.checked else None


@functools.cache
def _oracle(options: tuple[tuple[str, float | bool], ...]) -> tuple:
    identity = _rime.native_algebra_oracle_identity(options)
    if identity is None:
        raise RuntimeError("Rime was built without an in-process MILP oracle")
    return identity


class OracleInputs(TypedDict):
    oracle_options: tuple[tuple[str, float | bool], ...]
    verdict_writable_dir: str | None
    verdict_fallback_dirs: tuple[str, ...]


def oracle_inputs() -> OracleInputs:
    """All runtime solves use the run's options and stores. A cache naming the shipped store is read-only."""
    cache, shipped = stored.directory(), stored.shipped()
    return OracleInputs(oracle_options=ALGEBRA.value.oracle,
                        verdict_writable_dir=None if stored._one_directory(cache, shipped) else cache,
                        verdict_fallback_dirs=(shipped,))


def record_verdict_telemetry(telemetry: VerdictTelemetryDict) -> None:
    """Record the native solver's outcomes with this derivation."""
    outcomes: tuple[derivations.VerdictOutcome, ...] = (
        "held", "solved", "refused", "unkeyable", "write_failed")
    for kind in outcomes:
        for _ in range(telemetry[kind]):
            derivations.record_verdict(kind)


def resolve_native_outcome(
    outcome: NativeExtractedRegionDict,
) -> tuple[ArenaValue, list[CostLevelDict], Work, Work, float]:
    """Resolves a `NativeExtractedRegionDict` into `(node, levels, main_work, seq_work, extra)`."""
    record_verdict_telemetry(outcome["verdict_telemetry"])
    return (
        _rime_algebra.decode_checked_dag(outcome["dag"]),
        outcome["total_cost"],
        outcome["total_work"],
        outcome["total_seq_work"],
        outcome["total_extra"],
    )


def resolve_native_chunk_outcome(
    outcome: NativeScanChunkDict,
) -> tuple[Chunk, Work]:
    """Resolves a native Rust `NativeScanChunkDict` into `(chunk_node, critical_work)`."""
    record_verdict_telemetry(outcome["verdict_telemetry"])
    node = _rime_algebra.decode_checked_dag(outcome["dag"])
    if not isinstance(node, Chunk):
        raise TypeError(f"expected Chunk root from chunk extraction, got {type(node).__name__}")
    return node, outcome["critical_work"]
