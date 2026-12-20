"""How tools/armada/ci.py's plan cuts a test file heavier than its target into groups (`weighed`): from
the cut armada measured its rows at (`measured_cut`), whose seconds past the file's recorded tests are
what each group of that cut paid besides them (`split`), else from an estimate of its seconds alone,
spread over its tests. The standard library alone, loaded by ci.py by its path: the runs of consecutive
tests a task cuts a file by are session.py's (`session.groups`), which ci.py hands each function that cuts
(`session`)."""

import math
import re
import statistics
from collections.abc import Mapping
from typing import NamedTuple

CUT = re.compile(r"(\d+)/(\d+)")
"""A row's group that is one of a file's cut: `G/N`; a collection's, a site's judge's or a GPU lane's process
variant's is none (`measured_cut`)."""


def _keep_limit(session, target: float) -> float:
    """Heaviest group weight a retained cut may hold: within `KEPT` of `target`, never past the wall
    budget (`WALL_CAP * WALL_FILL`)."""
    return min(session.KEPT * target, session.WALL_CAP * session.WALL_FILL)


def cut_setup(tests: list[float], seconds: float, cut: int, *,
              measured_tests: float | None = None) -> float:
    """Per-group setup seconds beyond recorded test work (`measured_tests`, else `sum(tests)`) for a file
    that took `seconds` across `cut` groups."""
    basis = sum(tests) if measured_tests is None else measured_tests
    return max(seconds - basis, 0.0) / cut


def _observed_prior(
    tests: list[float],
    raw_prior: list[range],
    setup: float,
    measured_shards: Mapping[int, float] | None,
) -> tuple[list[range], list[float], list[float], list[tuple[range, float]]]:
    """For a prior multi-shard cut's `raw_prior` ranges (preserving 1-based indices across empty
    trailing ranges after test deletions), return `(non_empty_runs, est_weights, obs_weights,
    indexed_observations)` where each non-empty run's observed weight is `max(est, obs)`."""
    runs: list[range] = []
    est_weights: list[float] = []
    obs_weights: list[float] = []
    observed: list[tuple[range, float]] = []
    for index, run in enumerate(raw_prior, start=1):
        if not run:
            continue
        est = sum(tests[run.start:run.stop]) + setup
        obs = measured_shards.get(index) if measured_shards else None
        runs.append(run)
        est_weights.append(est)
        if obs is not None:
            observed.append((run, obs))
            obs_weights.append(max(est, obs))
        else:
            obs_weights.append(est)
    return runs, est_weights, obs_weights, observed


def _coarse_floor(run: range, observed: list[tuple[range, float]]) -> float:
    """Lower bound on a coarsened group `run` from any overlapping or contained observed prior shards."""
    contained = sum(obs for prior, obs in observed if run.start <= prior.start and prior.stop <= run.stop)
    overlapping = max(
        (obs for prior, obs in observed if run.start < prior.stop and prior.start < run.stop),
        default=0.0,
    )
    return max(contained, overlapping)


def split(session, tests: list[float], seconds: float, target: float, cut: int = 1, *,
          measured_tests: float | None = None,
          measured_shards: Mapping[int, float] | None = None) -> list[float]:
    """The weights of the groups a file that took `seconds` as `cut` groups runs as. Of those
    seconds, what its recorded tests on the same warm/cold basis (`measured_tests`, else `sum(tests)`)
    leave is what each group paid besides its tests (its module's fixtures, imports and compiles, which
    a test's least recorded time does not hold), so each group weighs its `tests` plus that setup. The
    file is cut (`session.groups` over unscaled `tests`, matching `split.py` and `run_keys.members`)
    into the fewest runs whose tests fit what the setup leaves of `target`, at least half of it,
    capped at `WALL_CAP - setup`, so a file whose setup is most of a group is not cut into slivers
    that each pay it again while still staying within the wall cap; a heavier test runs alone.
    Counting the setup once a group, rather than scaling every test by the file's total, keeps a file
    from being cut finer each run for the setup its last cut added. A file keeps the cut it ran as
    while that cut's heaviest group (applying `measured_shards` when provided, complete or partial),
    setup included, stays within `_keep_limit` and it is no finer than twice what its seconds need,
    `KEPT` of the target left to each group (`needed`), provided coarsening does not exceed
    `_keep_limit` against observed shard floors. When an observed shard exceeds `_keep_limit` without
    recorded per-test weights explaining the excess, the known cut is retained once with its exact
    observed shard weights so the unresolved deadline stays visible without cloning additive work.
    With no standing node durations, observed indexed shard durations are preserved directly."""
    test_total = sum(tests)
    if test_total <= 0:
        if cut > 1 and measured_shards:
            known = {idx: val for idx, val in measured_shards.items() if 1 <= idx <= cut}
            if known:
                missing = cut - len(known)
                fill = max(seconds - sum(known.values()), 0.0) / missing if missing > 0 else 0.0
                return [known.get(idx, fill) for idx in range(1, cut + 1)]
        count = math.ceil(seconds / target)
        return [seconds / count] * count
    basis = test_total if measured_tests is None else measured_tests
    setup = cut_setup(tests, seconds, cut, measured_tests=basis)
    total = max(seconds, test_total + cut * setup) if measured_tests is not None and basis < test_total else seconds
    keep_limit = _keep_limit(session, target)
    raw_prior = session.groups(tests, cut) if cut > 1 else []
    prior_runs, est_prior, obs_prior, observed = _observed_prior(
        tests, raw_prior, setup, measured_shards if cut > 1 else None,
    )
    needed = math.ceil(session.KEPT * total / target)
    if cut > 2 * needed:
        coarse_runs = [run for run in session.groups(tests, needed) if run]
        coarse_weights = [
            max(total * sum(tests[run.start:run.stop]) / test_total, _coarse_floor(run, observed))
            for run in coarse_runs
        ]
        if coarse_weights and (not observed or max(coarse_weights) <= keep_limit):
            return coarse_weights
    if prior_runs and max(obs_prior) <= keep_limit:
        return obs_prior
    # Recorded per-test times do not prove a recut improves an unattributed shard timeout: keep the
    # known cut once with its exact observed shard weights so `told_over_cap` surfaces it directly.
    if prior_runs and max(est_prior) <= keep_limit:
        return obs_prior
    room = min(max(target - setup, target / 2), max(session.WALL_CAP - setup, 0.0))
    count = len(session.starts(session.milliseconds(tests), round(room * 1000)))
    if prior_runs and count <= len(prior_runs):
        return obs_prior
    return [sum(tests[run.start:run.stop]) + setup for run in session.groups(tests, count) if run]



def measured_rows(groups: Mapping[str, float]) -> list[float] | None:
    """The seconds of the rows a file's measure is taken from (`measured_cut`), by their `groups` (a whole
    file's row under ""): each group's of a count every group of which has its row (the most groups if
    several counts do), in group order, else its whole row's, else None. A collection's row, a site's
    judge's and a GPU lane's process variant's are no group of a cut (`CUT`)."""
    counts: dict[int, dict[int, float]] = {}
    for group, seconds in groups.items():
        if found := CUT.fullmatch(group):
            counts.setdefault(int(found[2]), {})[int(found[1])] = seconds
    complete = [count for count, held in counts.items() if len(held) == count]
    if complete:
        held = counts[max(complete)]
        return [held[index] for index in sorted(held)]
    return [groups[""]] if "" in groups else None


def measured_cut(groups: Mapping[str, float]) -> tuple[float, int] | None:
    """What a file took at the cut its rows name, and that cut's count, from its rows' seconds by their
    `groups` (ci.py's `measured_cut` reads them from armada's timings): its `measured_rows` summed. A row's
    estimate is measured at the cut its name holds, unlike the file's, which mixes the cuts of the runs it
    remembers."""
    rows = measured_rows(groups)
    return None if rows is None else (sum(rows), len(rows))


class Imputed(NamedTuple):
    """A file's estimated seconds where no run measured every group of one cut of it (`imputed_cut`, ci.py's
    `estimated`): the cut its estimate is of (None where it is its tests' record alone), how many of that
    cut's groups no run measured (each imputed), the heaviest measured group's seconds if any, and the
    known 1-indexed shard durations for that cut."""

    seconds: float
    cut: int | None
    imputed: int
    heaviest: float | None = None
    shard_times: Mapping[int, float] | None = None


def _imputed_for(session, count: int, held: Mapping[int, float], tests: list[float]) -> Imputed:
    recorded = [sum(tests[run.start:run.stop]) for run in session.groups(tests, count)] if tests else []
    their = sum(recorded[index - 1] for index in held) if recorded else 0.0
    pace = sum(held.values()) / their if their > 0 else None
    middle = statistics.median(held.values())
    missing = [index for index in range(1, count + 1) if index not in held]
    imputed = [recorded[index - 1] * pace if pace is not None else middle for index in missing]
    return Imputed(
        sum(held.values()) + sum(imputed),
        count,
        len(missing),
        max(held.values()),
        dict(held) if count > 1 else None,
    )


def imputed_cut(session, groups: Mapping[str, float], tests: list[float]) -> Imputed | None:
    """A file some groups of a cut of which armada measured, but no cut whole (`measured_rows` reads none), by
    its rows' seconds by their `groups`: the cut most of whose groups have rows (the finer of two alike), each
    group of it no row measured weighing its recorded `tests`' seconds there (cut as the plan cuts them,
    `session.groups`) at the pace the measured groups ran their own recorded tests, or the measured groups'
    median where the record gives it none to scale. A red, killed or unrun group records no seconds, so a
    file whose groups go red loses its measure a group at a time; read as never timed, it ran whole, past the
    15-minute cap (train b98ce365249: four whole files from cuts measured 11 of 16, 63 of 80 and 22 of
    26 groups, each past 1,600 s). None where no group of any cut has a row."""
    counts: dict[int, dict[int, float]] = {}
    for group, seconds in groups.items():
        if found := CUT.fullmatch(group):
            counts.setdefault(int(found[2]), {})[int(found[1])] = seconds
    if not counts:
        return None
    count = max(counts, key=lambda each: (len(counts[each]), each))
    return _imputed_for(session, count, counts[count], tests)


def heavier_partial_cut(
    session,
    groups: Mapping[str, float],
    tests: list[float],
    *,
    heavier_than: float,
    exclude_cut: int | None = None,
) -> Imputed | None:
    """Return an imputed cut for a multi-shard partial observation in `groups` (other than `exclude_cut`)
    whose heaviest observed shard exceeds `heavier_than` and either comes from a finer cut than
    `exclude_cut` or exceeds the wall budget, so older whole-file or complete-cut rows never mask a
    newer shard deadline (rows 19049, 19056)."""
    counts: dict[int, dict[int, float]] = {}
    for group, seconds in groups.items():
        if found := CUT.fullmatch(group):
            total = int(found[2])
            if total > 1 and total != exclude_cut:
                counts.setdefault(total, {})[int(found[1])] = seconds
    wall_budget = session.WALL_CAP * session.WALL_FILL
    candidates = [
        (max(held.values()), count, held)
        for count, held in counts.items()
        if max(held.values()) > heavier_than
        and (exclude_cut is None or count > exclude_cut or max(held.values()) > wall_budget)
    ]
    if not candidates:
        return None
    _, count, held = max(candidates, key=lambda item: (item[0], item[1]))
    return _imputed_for(session, count, held, tests)


def weighed(session, tests: list[float], seconds: float, target: float,
            measured: tuple[float, int] | None, *, measured_tests: float | None = None,
            measured_shards: Mapping[int, float] | None = None) -> list[float]:
    """The weights of the groups the plan runs a file as, from its recorded `tests`: cut from the seconds and
    the cut its rows were `measured` at (`measured_cut`, `split`), deriving per-group setup against
    `measured_tests` when the prior cut was timed on a different warm/cold basis and applying
    `measured_shards` to retained-cut admission. Where no run measured it at
    a cut of two groups or more, from the `seconds` it is estimated or measured whole at (ci.py's `weights`),
    spread over its tests as one group that paid nothing besides: an estimate's excess over the record is no
    one group's setup, and taken for one, every group the file was then cut into paid it again (2026-11-12:
    tests/test_model_protocols.py's 10,537 s of tests were planned as 195 groups of 6,500 s, 354 task-hours,
    and train 772's CI ran out its deadline). A whole run's excess over its tests' record is its pace as much
    as its setup, which one group alone cannot tell apart: the record times each test's setup, its module's
    fixtures among them, and read as setup a group pays again, a file that ran whole at twice its record was
    cut into groups each weighed past the cap (test_recurrence_forked_gate: one whole run of 1,690 s over a
    record of 809 s, nine groups of 932 to 996 s)."""
    if measured is not None and measured[1] > 1:
        return split(session, tests, measured[0], target, measured[1],
                     measured_tests=measured_tests, measured_shards=measured_shards)
    seconds = seconds if measured is None else measured[0]
    total = sum(tests)
    return split(session, [each * seconds / total for each in tests] if total > 0 else tests, seconds, target)


def complete(rows: Mapping[str, list[dict]]) -> dict[str, list[dict]]:
    """Each test file main's CI ran whole or as every group of one cut, from its rows by file (ci.py's
    `verdict_rows`), every row green: its rows in group order (one, its whole row, where it ran whole)."""
    found: dict[str, list[dict]] = {}
    for name, held_ in rows.items():
        if any(row["exitCode"] != 0 for row in held_):
            continue
        groups = {row["name"].partition("#")[2]: row for row in held_}
        if set(groups) == {""}:
            found[name] = [groups[""]]
            continue
        matched = {CUT.fullmatch(group) for group in groups}
        counts = {int(each[2]) for each in matched if each}
        if None not in matched and len(counts) == 1 and len(groups) == (count := counts.pop()):
            found[name] = [groups[f"{group}/{count}"] for group in range(1, count + 1)]
    return found


def ran(rows: Mapping[str, list[dict]]) -> dict[str, list[float]]:
    """How main's CI ran each test file (`complete`): each group's seconds in order (one, its whole row's,
    where it ran whole); none where a row is red or a group is missing."""
    return {name: [row["seconds"] for row in held_] for name, held_ in complete(rows).items()}


def stale(session, own: dict[str, float], observed: dict[str, float], seconds: float, cut: int,
          target: float) -> bool:
    """Whether a file's record `own` no longer cuts it as it runs: its tests differ from those its rows
    `observed` (one added, removed or renamed); a file within `target` (it took `seconds`), or one with no
    tests to cut, is recorded past it, so the plan would split what runs whole; or, for a file past it (as
    `cut` groups), the groups the plan cuts from the record (`split`) run a group past `session.KEPT` of
    the target as its tests ran, setup included, and those it would cut from what they took run their
    heaviest shorter. A cut that fits is kept whatever its tests' times drift, as the plan keeps it, and so
    is one whose heaviest group no cut shortens (a test heavier than the budget, which runs alone either
    way): a fold rewrites a file only where its plan changes for the better, or where its tests together
    took more than `session.KEPT` times what its record sums or less than that sum over it, either past a
    quarter of `target`: the record is what the plan weighs each task by and the slow list reads, and one
    kept only because its cut still fits read a test of 15 s as 200 s (2026-11-16: test_moe_exchange.py's
    record summed 601 s against 213 s observed), while a light file's noise rewrites nothing."""
    if own.keys() != observed.keys():
        return True
    listed, ran_whole = sum(own.values()), sum(observed.values())
    if max(listed, ran_whole) > session.KEPT * min(listed, ran_whole) and max(listed, ran_whole) > target / 4:
        return True
    if seconds <= target or not own:
        return sum(own.values()) > target
    nodes = sorted(own)
    recorded = session.unit_seconds(nodes, [own[node] for node in nodes])
    ran = session.unit_seconds(nodes, [observed[node] for node in nodes])
    setup = cut_setup(ran, seconds, cut)

    def heaviest(weights: list[float]) -> float:
        count = len(split(session, weights, seconds, target, cut))
        return max(sum(ran[run.start:run.stop]) + setup for run in session.groups(weights, count) if run)

    return heaviest(recorded) > _keep_limit(session, target) and heaviest(ran) < heaviest(recorded)
