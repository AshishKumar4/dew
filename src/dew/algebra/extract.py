"""Extraction (docs/design/algebra.md §6.5): native Rust greedy DAG extraction and exact branch-and-bound
DAG extraction (`rime_algebra::extract`), with one shared HiGHS sparse-CSR MILP fallback (`resolve_outcome`)
when branch-and-bound exhausts its step budget on a large cyclic e-graph. Every HiGHS solve is keyed and
cached through `_solved` (`stored.verdict`, `records.record_verdict`)."""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Protocol, Self

import numpy as np

import _rime
from dew._cache import ALGEBRA
from dew._rime import algebra as _rime_algebra
from dew._rime.facts import Work
from dew.algebra import records, stored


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


def _dearer_levels(mine_levels: Sequence[Mapping[str, object]],
                   best_levels: Sequence[Mapping[str, object]]) -> bool:
    """Whether `mine_levels` is strictly dearer than `best_levels` beyond `FEASIBLE`."""
    for mine, best in zip(mine_levels, best_levels, strict=True):
        ours, theirs = float(mine["valued"]), float(best["valued"])
        if math.isinf(ours) and math.isinf(theirs) and (ours > 0) == (theirs > 0):
            continue
        if ours > theirs + FEASIBLE * abs(theirs):
            return True
        if theirs > ours + FEASIBLE * abs(ours):
            return False
    return False


def _is_dearer_before(mine: Sequence[Mapping[str, object]],
                      best: Sequence[Mapping[str, object]], depth: int) -> bool:
    """Whether `mine` is dearer than `best` at a level before `depth`, the first where they differ."""
    for level in range(depth):
        ours, theirs = float(mine[level]["valued"]), float(best[level]["valued"])
        if ours != theirs:
            return ours > theirs
    return False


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


def _build_level_problem(candidates: Sequence[Mapping[str, object]], greedy_level: Mapping[str, object],
                         depth: int, bound_var: int, width: int, var_upper: np.ndarray):
    """Builds the sparse level constraints and objective vector for lexicographic MILP level `depth`."""
    from scipy.sparse import csr_array

    near_summed = list(greedy_level["summed"])
    near_peak = float(greedy_level["peak"])
    near_added = float(greedy_level["added"])
    unit = max([*near_summed, near_peak], default=0.0) + (
        near_added if math.isfinite(near_added) else 0.0
    )
    scale = unit if unit > 0.0 and math.isfinite(unit) else 1.0
    pieces_count = max((len(cand["cost"][depth]["summed"]) for cand in candidates), default=0)

    indptr = [0]
    indices: list[int] = []
    values: list[float] = []
    lowers: list[float] = []
    uppers: list[float] = []

    for piece_idx in range(pieces_count):
        for col, cand in enumerate(candidates):
            summed = cand["cost"][depth]["summed"]
            amount = float(summed[piece_idx]) if piece_idx < len(summed) else 0.0
            if amount != 0.0:
                indices.append(col)
                values.append(-amount / scale)
        indices.append(bound_var)
        values.append(1.0)
        indptr.append(len(indices))
        lowers.append(0.0)
        uppers.append(np.inf)

    for col, cand in enumerate(candidates):
        peak = float(cand["cost"][depth]["peak"])
        if peak > 0.0:
            if math.isinf(peak):
                var_upper[col] = 0.0
            else:
                indices.extend((col, bound_var))
                values.extend((-peak / scale, 1.0))
                indptr.append(len(indices))
                lowers.append(0.0)
                uppers.append(np.inf)

    objective = np.zeros(width, dtype=np.float64)
    objective[bound_var] = 1.0
    infinite_cols = [col for col, cand in enumerate(candidates)
                     if math.isinf(float(cand["cost"][depth]["added"]))]
    for col, cand in enumerate(candidates):
        added = float(cand["cost"][depth]["added"])
        if added != 0.0 and math.isfinite(added):
            objective[col] = added / scale

    rows = (
        csr_array(
            (
                np.asarray(values, dtype=np.float64),
                np.asarray(indices, dtype=np.int32),
                np.asarray(indptr, dtype=np.int32),
            ),
            shape=(len(lowers), width),
        )
        if lowers
        else None
    )
    return (
        objective,
        rows,
        np.asarray(lowers, dtype=np.float64),
        np.asarray(uppers, dtype=np.float64),
        infinite_cols,
    )


def _price_chosen_levels(candidates: Sequence[Mapping[str, object]], mask: np.ndarray,
                         num_levels: int) -> list[dict[str, object]]:
    out: list[dict[str, object]] = []
    for depth in range(num_levels):
        summed: list[float] = []
        peak = 0.0
        added = 0.0
        for col, selected in enumerate(mask):
            if not selected:
                continue
            level_cost = candidates[col]["cost"][depth]
            terms_summed = level_cost["summed"]
            if len(terms_summed) > len(summed):
                summed.extend([0.0] * (len(terms_summed) - len(summed)))
            for idx, entry in enumerate(terms_summed):
                summed[idx] += float(entry)
            level_peak = float(level_cost["peak"])
            if level_peak > peak:
                peak = level_peak
            added += float(level_cost["added"])
        valued_level = max([*summed, peak], default=0.0) + added
        out.append({"summed": summed, "peak": peak, "added": added, "valued": valued_level})
    return out


def _reconstruct_chosen_dag(candidates: Sequence[Mapping[str, object]], kept_mask: np.ndarray,
                            root_class: int, *, carry_mode: bool = False
                            ) -> tuple[object, Work, Work, float]:
    """Reconstructs the MILP-selected DAG in iterative O(V+E) postorder and sums its exact `Work`."""
    chosen_by_class: dict[int, Mapping[str, object]] = {}
    for col, selected in enumerate(kept_mask):
        if selected:
            node = candidates[col]
            chosen_by_class[int(node["owner"])] = node

    rebuilt: dict[int, object] = {}
    main_work = Work()
    seq_work = Work()
    total_extra = 0.0
    stack: list[tuple[int, bool]] = [(root_class, False)]
    while stack:
        cls_id, ready = stack.pop()
        if cls_id in rebuilt:
            continue
        node = chosen_by_class[cls_id]
        children_cls: list[int] = list(node["children"])
        if ready:
            rebuilt[cls_id] = _rime_algebra._decode_node(
                str(node["op"]), tuple(rebuilt[child] for child in children_cls)
            )
            node_work = node.get("work")
            if isinstance(node_work, Work):
                if carry_mode and bool(node.get("reads_state")):
                    seq_work = seq_work + node_work.replace(span=max(node_work.span, 1.0))
                else:
                    main_work = main_work + node_work
                total_extra += float(node.get("extra", 0.0))
        else:
            stack.append((cls_id, True))
            for child_cls in reversed(children_cls):
                if child_cls not in rebuilt:
                    stack.append((child_cls, False))
    return rebuilt[root_class], main_work, seq_work, total_extra


def _solve_milp_base(outcome: Mapping[str, object], *, carry_mode: bool = False
                     ) -> tuple[object, list[dict[str, object]], Work, Work, float]:
    """Solves a Rust-built `SparseMilpBase` lexicographically through `_solved` (HiGHS + verdict cache)."""
    from scipy.sparse import csr_array, vstack

    milp_base = outcome["milp"]
    extract_nodes = outcome["extract_nodes"]
    root_class = int(outcome["root_class"])
    greedy_cost = outcome["greedy_cost"]
    cand_ids: list[int] = list(milp_base["candidate_node_ids"])
    num_nodes = len(cand_ids)
    num_order = int(milp_base["num_order_vars"])
    num_levels = int(milp_base["num_levels"])
    width = int(milp_base["width"])

    node_by_id = {int(entry["id"]): entry for entry in extract_nodes}
    candidates = [node_by_id[nid] for nid in cand_ids]

    base_matrix = csr_array(
        (
            np.asarray(milp_base["row_data"], dtype=np.float64),
            np.asarray(milp_base["row_indices"], dtype=np.int32),
            np.asarray(milp_base["row_indptr"], dtype=np.int32),
        ),
        shape=(len(milp_base["row_lower"]), width),
    )
    lowers: list[np.ndarray] = [np.asarray(milp_base["row_lower"], dtype=np.float64)]
    uppers: list[np.ndarray] = [np.asarray(milp_base["row_upper"], dtype=np.float64)]
    extra_rows: list[csr_array] = []

    var_upper = np.asarray(milp_base["var_upper"], dtype=np.float64).copy()
    integrality = np.zeros(width, dtype=np.float64)
    integrality[:num_nodes] = 1.0
    var_lower = np.zeros(width, dtype=np.float64)

    def least(cost_vec: np.ndarray) -> tuple[float, np.ndarray]:
        matrix = vstack([base_matrix, *extra_rows], format="csr") if extra_rows else base_matrix
        lo = np.concatenate(lowers)
        hi = np.concatenate(uppers)
        bounds = (var_lower, var_upper)
        arrays = (cost_vec, matrix.data, matrix.indices, matrix.indptr, lo, hi, integrality, *bounds)
        return _solved(_verdict_name(arrays), width, cost_vec, matrix, lo, hi, integrality, bounds)

    kept_mask: np.ndarray | None = None
    kept_levels: list[dict[str, object]] | None = None

    for depth in range(num_levels):
        bound_var = num_nodes + num_order + depth
        objective, level_rows, level_lo, level_hi, infinite_cols = _build_level_problem(
            candidates, greedy_cost[depth], depth, bound_var, width, var_upper
        )
        if infinite_cols:
            inf_obj = np.zeros(width, dtype=np.float64)
            for col in infinite_cols:
                inf_obj[col] = 1.0
            inf_opt, inf_sol = least(inf_obj)
            if inf_opt > 0.5:
                mask = inf_sol[:num_nodes] > 0.5
                cand_levels = _price_chosen_levels(candidates, mask, num_levels)
                if kept_mask is None:
                    kept_mask, kept_levels = mask, cand_levels
                continue
            for col in infinite_cols:
                var_upper[col] = 0.0

        if level_rows is not None:
            extra_rows.append(level_rows)
            lowers.append(level_lo)
            uppers.append(level_hi)

        opt_value, sol = least(objective)
        mask = sol[:num_nodes] > 0.5
        cand_levels = _price_chosen_levels(candidates, mask, num_levels)
        if kept_levels is not None and _is_dearer_before(cand_levels, kept_levels, depth):
            break
        kept_mask = mask
        kept_levels = cand_levels

        pin_cols = [col for col in range(width) if objective[col] != 0.0]
        pin_vals = [float(objective[col]) for col in pin_cols]
        extra_rows.append(
            csr_array(
                (
                    np.asarray(pin_vals, dtype=np.float64),
                    np.asarray(pin_cols, dtype=np.int32),
                    np.asarray([0, len(pin_cols)], dtype=np.int32),
                ),
                shape=(1, width),
            )
        )
        lowers.append(np.asarray([-np.inf], dtype=np.float64))
        uppers.append(np.asarray([opt_value + FEASIBLE * max(abs(opt_value), 1.0)], dtype=np.float64))

    if kept_mask is None or kept_levels is None:
        _, sol = least(np.zeros(width, dtype=np.float64))
        kept_mask = sol[:num_nodes] > 0.5
        kept_levels = _price_chosen_levels(candidates, kept_mask, num_levels)
    form, main_work, seq_work, total_extra = _reconstruct_chosen_dag(
        candidates, kept_mask, root_class, carry_mode=carry_mode
    )
    return form, kept_levels, main_work, seq_work, total_extra


def resolve_outcome(outcome: Mapping[str, object], *, exact: bool = False, checked: bool = False,
                    carry_mode: bool = False
                    ) -> tuple[object, list[dict[str, object]], Work, Work, float]:
    """Resolves a Rust `ExtractedRegionOutcome` dict into `(node, levels, main_work, seq_work, extra)`.

    When Rust branch-and-bound exhausts its step budget (`status == "needs_external_milp"`), solves
    the exact sparse CSR MILP through `_solved` (verdict-cached HiGHS) with zero silent fallback:
    raises `Dearer` when `checked and not exact` and greedy exceeds the exact optimum.
    """
    status = outcome["status"]
    if status == "complete":
        return (
            _rime_algebra.decode_arena(outcome["arena"]),
            list(outcome["total_cost"]),
            outcome["total_work"],
            outcome["total_seq_work"],
            float(outcome["total_extra"]),
        )
    if status != "needs_external_milp":
        raise ValueError(f"unknown extraction outcome status {status!r}")
    form, opt_levels, main_work, seq_work, total_extra = _solve_milp_base(
        outcome, carry_mode=carry_mode
    )
    if exact:
        return form, opt_levels, main_work, seq_work, total_extra
    greedy_cost = list(outcome["greedy_cost"])
    if checked and _dearer_levels(greedy_cost, opt_levels):
        raise Dearer(
            f"greedy extraction priced {greedy_cost[0]['valued']:.6e} above exact optimum "
            f"{opt_levels[0]['valued']:.6e}: extract it exactly (derive.Reduction.exact)"
        )
    return (
        _rime_algebra.decode_arena(outcome["greedy_arena"]),
        greedy_cost,
        outcome["greedy_work"],
        outcome["greedy_seq_work"],
        float(outcome["greedy_extra"]),
    )


def resolve_chunk_outcome(outcome: Mapping[str, object], *, checked: bool = False) -> tuple[object, Work]:
    """Resolves a Rust `ChunkDeriveOutcome` dict into `(chunk_node, critical_work)`.

    When Rust branch-and-bound exhausts its step budget under `checked=True`, solves the exact
    sparse CSR MILP through `_solved` and raises `Dearer` if greedy exceeds the exact optimum.
    """
    status = outcome["status"]
    if status == "complete":
        return _rime_algebra.decode_arena(outcome["arena"]), outcome["critical_work"]
    if status != "needs_external_milp":
        raise ValueError(f"unknown chunk extraction outcome status {status!r}")
    _, opt_levels, _, _, _ = _solve_milp_base(outcome)
    greedy_cost = list(outcome["greedy_cost"])
    if checked and _dearer_levels(greedy_cost, opt_levels):
        raise Dearer(
            f"greedy extraction priced {greedy_cost[0]['valued']:.6e} above exact optimum "
            f"{opt_levels[0]['valued']:.6e}: extract it exactly"
        )
    return _rime_algebra.decode_arena(outcome["greedy_arena"]), outcome["critical_work"]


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
            return found.held
        records.record_verdict("refused" if found.refused else "solved")
    optimum = milp(cost, constraints=(matrix, lower, upper), integrality=integrality, bounds=bounds,
                   options=dict(ALGEBRA.value.oracle))
    if optimum.status == 2:
        raise ValueError(f"no DAG of the e-graph's nodes holds its root: {optimum.message}")
    if not optimum.success or optimum.x is None:
        raise RuntimeError(f"HiGHS proved no optimum of the extraction (status {optimum.status}): "
                           f"{optimum.message}")
    if name is not None:
        stored.keep_verdict(name, float(optimum.fun), optimum.x)
    return float(optimum.fun), optimum.x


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
