"""How tools/armada/ci.py's plan cuts a test file heavier than its target into groups (`weighed`): from
the cut armada measured its rows at (`measured_cut`), whose seconds past the file's recorded tests are
what each group of that cut paid besides them (`split`), else from an estimate of its seconds alone,
spread over its tests. The standard library alone, loaded by ci.py by its path: the runs of consecutive
tests a task cuts a file by are session.py's (`session.groups`), which ci.py hands each function that cuts
(`session`)."""

import math
import re
import statistics
from collections.abc import Collection, Mapping, Sequence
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
    keep_limit: float,
    measured_shards: Mapping[int, float] | None,
    unit_nodes: list[frozenset[str]] | None = None,
    shard_members: Mapping[int, Collection[str]] | None = None,
) -> tuple[list[range], list[float], list[float], list[tuple[range, float]],
           float | None, list[tuple[frozenset[str], float]]]:
    """Map prior `measured_shards` onto current `raw_prior` ranges without falsely assigning a shifted
    deadline to a different surviving test (row 19072):
    - When `shard_members` provides original node membership for shard `index`, resolve that shard against
      `unit_nodes` by actual surviving member IDs (`member_deadlines`) rather than numeric index.
    - When `shard_members` is absent and `raw_prior` has any empty range (test deletion shifted indices),
      retain every over-budget observation as file-scope `orphaned_deadline` instead of binding it to a
      shifted index.
    - Otherwise (intact shard count without explicit member history), match positionally."""
    runs: list[range] = []
    est_weights: list[float] = []
    obs_weights: list[float] = []
    observed: list[tuple[range, float]] = []
    orphaned: list[float] = []
    member_deadlines: list[tuple[frozenset[str], float]] = []
    shifted = any(not run for run in raw_prior)
    handled: set[int] = set()
    if measured_shards and shard_members and unit_nodes:
        for index, obs in measured_shards.items():
            if index not in shard_members:
                continue
            handled.add(index)
            if obs <= keep_limit:
                continue
            surviving = frozenset(
                node for unit in unit_nodes for node in unit if node in shard_members[index]
            )
            if surviving:
                member_deadlines.append((surviving, obs))
    for index, run in enumerate(raw_prior, start=1):
        obs = None if index in handled else (measured_shards.get(index) if measured_shards else None)
        if not run:
            if obs is not None and obs > keep_limit:
                orphaned.append(obs)
            continue
        est = sum(tests[run.start:run.stop]) + setup
        runs.append(run)
        est_weights.append(est)
        if obs is not None:
            if shifted and obs > keep_limit:
                orphaned.append(obs)
                obs_weights.append(est)
            else:
                observed.append((run, obs))
                obs_weights.append(max(est, obs))
        else:
            obs_weights.append(est)
    if measured_shards:
        for index, obs in measured_shards.items():
            if index not in handled and (index < 1 or index > len(raw_prior)) and obs > keep_limit:
                orphaned.append(obs)
    return runs, est_weights, obs_weights, observed, max(orphaned, default=None), member_deadlines


def _coarse_floor(run: range, observed: list[tuple[range, float]]) -> float:
    """Lower bound on a coarsened group `run` from any overlapping or contained observed prior shards."""
    contained = sum(obs for prior, obs in observed if run.start <= prior.start and prior.stop <= run.stop)
    overlapping = max(
        (obs for prior, obs in observed if run.start < prior.stop and prior.start < run.stop),
        default=0.0,
    )
    return max(contained, overlapping)


class CutGroup(NamedTuple):
    """One planned shard's additive work weight and optional non-additive unresolved over-cap observation
    carried when a finer recut splits an over-budget shard whose culprit node is unknown."""

    weight: float
    unresolved_deadline: float | None = None


class CutHistory(NamedTuple):
    """Indexed shard history of one file's row timings parsed once from `G/N` group names."""

    whole: float | None
    complete: dict[int, dict[int, float]]
    partial: dict[int, dict[int, float]]


class DeadlineObservation(NamedTuple):
    """Heavier observed multi-shard cut (`cut`, exact `shard_times`, and `heaviest` observed seconds)
    that an older baseline cut or whole-file timing must not mask."""

    cut: int
    shard_times: dict[int, float]
    heaviest: float


def history(groups: Mapping[str, float]) -> CutHistory:
    """Parse `groups` once into `CutHistory` (ignoring collection, site-judge, and variant rows)."""
    whole = groups.get("")
    counts: dict[int, dict[int, float]] = {}
    for group, seconds in groups.items():
        if found := CUT.fullmatch(group):
            total = int(found[2])
            if total > 1:
                counts.setdefault(total, {})[int(found[1])] = seconds
    complete = {count: held for count, held in counts.items() if len(held) == count}
    partial = {count: held for count, held in counts.items() if len(held) < count}
    return CutHistory(whole, complete, partial)


def _split_unrecorded(seconds: float, target: float, cut: int, keep_limit: float,
                      measured_shards: Mapping[int, float] | None) -> list[CutGroup]:
    """Cut weights when no standing per-node durations exist, preserving observed shard durations without
    subtracting an over-budget deadline from an independent baseline."""
    if cut > 1 and measured_shards:
        known = {idx: val for idx, val in measured_shards.items() if 1 <= idx <= cut}
        if known:
            if len(known) == cut:
                return [CutGroup(known[idx]) for idx in range(1, cut + 1)]
            normal = [val for val in known.values() if val <= keep_limit]
            if normal:
                fill = (
                    max(seconds - sum(normal), 0.0) / (cut - len(normal))
                    if seconds > sum(normal)
                    else statistics.median(normal)
                )
            else:
                fill = seconds / cut
            return [CutGroup(known.get(idx, fill)) for idx in range(1, cut + 1)]
    count = max(math.ceil(seconds / target), 1)
    return [CutGroup(seconds / count)] * count


def baseline_setup(session, tests: list[float], seconds: float, cut: int, *,
                   limit: float | None = None, measured_tests: float | None = None,
                   measured_shards: Mapping[int, float] | None = None,
                   shard_basis: Mapping[int, float] | None = None,
                   raw_prior: list[range] | None = None) -> float:
    """Reusable per-group setup derived strictly from matched non-over-budget shard observations when a
    cut mixes normal and over-budget shards (honoring per-shard warm/cold `shard_basis` on mixed cuts,
    row 19073), otherwise `cut_setup` against `measured_tests`."""
    cap = session.WALL_CAP * session.WALL_FILL if limit is None else limit
    if cut > 1 and measured_shards and (measured_tests is None or shard_basis is not None):
        prior = session.groups(tests, cut) if raw_prior is None else raw_prior
        normal = [
            (
                obs,
                shard_basis[idx] if shard_basis is not None and idx in shard_basis
                else sum(tests[run.start:run.stop]),
            )
            for idx, run in enumerate(prior, start=1)
            if run and (obs := measured_shards.get(idx)) is not None and obs <= cap
        ]
        if normal and any(obs > cap for obs in measured_shards.values()):
            return max(sum(obs - work for obs, work in normal), 0.0) / len(normal)
    return cut_setup(tests, seconds, cut, measured_tests=measured_tests)


def _apply_member_deadlines(
    runs: list[range],
    groups: list[CutGroup],
    unit_nodes: list[frozenset[str]] | None,
    member_deadlines: list[tuple[frozenset[str], float]],
) -> list[CutGroup]:
    """Attach exact surviving-member deadlines onto `runs`: full containment floors the single owning
    group's weight; split membership attaches non-additive `unresolved_deadline` to overlapping groups."""
    if not member_deadlines or not unit_nodes:
        return groups
    run_sets = [frozenset().union(*unit_nodes[run.start:run.stop]) for run in runs]
    weights = [g.weight for g in groups]
    unresolved = [g.unresolved_deadline for g in groups]
    for members, obs in member_deadlines:
        hit = [idx for idx, nodes in enumerate(run_sets) if nodes & members]
        if len(hit) == 1:
            weights[hit[0]] = max(weights[hit[0]], obs)
        elif len(hit) > 1:
            for idx in hit:
                unresolved[idx] = max(unresolved[idx] or 0.0, obs)
    return [CutGroup(w, u) for w, u in zip(weights, unresolved, strict=True)]


def _with_orphan(groups: list[CutGroup], orphaned_deadline: float | None) -> list[CutGroup]:
    """Attach a file-scope `orphaned_deadline` when a deletion shifted or emptied an over-budget shard."""
    if orphaned_deadline is None:
        return groups
    return [
        CutGroup(g.weight, max(g.unresolved_deadline or 0.0, orphaned_deadline))
        for g in groups
    ]


def _finer_groups(tests: list[float], runs: list[range], setup: float, keep_limit: float,
                  observed: list[tuple[range, float]],
                  orphaned_deadline: float | None = None,
                  unit_nodes: list[frozenset[str]] | None = None,
                  member_deadlines: Sequence[tuple[frozenset[str], float]] = ()) -> list[CutGroup]:
    """Build finer-recut groups preserving contained floors on additive weights and attaching non-additive
    `unresolved_deadline` provenance whenever an over-cap observed shard is split or orphaned."""
    kept_runs = [run for run in runs if run]
    groups: list[CutGroup] = []
    for run in kept_runs:
        est = sum(tests[run.start:run.stop]) + setup
        contained = sum(obs for prior, obs in observed if run.start <= prior.start and prior.stop <= run.stop)
        unresolved = max(
            (
                obs for prior, obs in observed
                if obs > keep_limit
                and run.start < prior.stop and prior.start < run.stop
                and not (run.start <= prior.start and prior.stop <= run.stop)
            ),
            default=None,
        )
        groups.append(CutGroup(max(est, contained), unresolved))
    groups = _apply_member_deadlines(kept_runs, groups, unit_nodes, list(member_deadlines))
    return _with_orphan(groups, orphaned_deadline)


def split_plan(session, tests: list[float], seconds: float, target: float, cut: int = 1, *,
               measured_tests: float | None = None,
               measured_shards: Mapping[int, float] | None = None,
               shard_basis: Mapping[int, float] | None = None,
               unit_nodes: list[frozenset[str]] | None = None,
               shard_members: Mapping[int, Collection[str]] | None = None) -> list[CutGroup]:
    """The planned groups (`CutGroup`: additive weight plus optional non-additive `unresolved_deadline`
    provenance) for a file that took `seconds` as `cut` groups."""
    keep_limit = _keep_limit(session, target)
    test_total = sum(tests)
    if test_total <= 0:
        return _split_unrecorded(seconds, target, cut, keep_limit, measured_shards)
    basis = test_total if measured_tests is None else measured_tests
    raw_prior = session.groups(tests, cut) if cut > 1 else []
    setup = baseline_setup(
        session, tests, seconds, cut, limit=keep_limit,
        measured_tests=measured_tests, measured_shards=measured_shards,
        shard_basis=shard_basis, raw_prior=raw_prior,
    )
    total = (
        max(seconds, test_total + cut * setup)
        if measured_tests is not None and basis < test_total
        else seconds
    )
    prior_runs, est_prior, obs_prior, observed, orphaned, member_deadlines = _observed_prior(
        tests, raw_prior, setup, keep_limit, measured_shards if cut > 1 else None,
        unit_nodes=unit_nodes, shard_members=shard_members,
    )
    needed = math.ceil(session.KEPT * total / target)
    if cut > 2 * needed:
        coarse_runs = [run for run in session.groups(tests, needed) if run]
        coarse_weights = [
            max(total * sum(tests[run.start:run.stop]) / test_total, _coarse_floor(run, observed))
            for run in coarse_runs
        ]
        if (coarse_weights and orphaned is None and not member_deadlines
                and (not observed or max(coarse_weights) <= keep_limit)):
            return [CutGroup(weight) for weight in coarse_weights]
    if prior_runs and (max(obs_prior) <= keep_limit or max(est_prior) <= keep_limit):
        groups = _apply_member_deadlines(
            prior_runs, [CutGroup(weight) for weight in obs_prior], unit_nodes, member_deadlines,
        )
        return _with_orphan(groups, orphaned)
    room = min(max(target - setup, target / 2), max(session.WALL_CAP - setup, 0.0))
    count = len(session.starts(session.milliseconds(tests), round(room * 1000)))
    if prior_runs and count <= len(prior_runs):
        groups = _apply_member_deadlines(
            prior_runs, [CutGroup(weight) for weight in obs_prior], unit_nodes, member_deadlines,
        )
        return _with_orphan(groups, orphaned)
    return _finer_groups(
        tests, session.groups(tests, count), setup, keep_limit, observed, orphaned,
        unit_nodes=unit_nodes, member_deadlines=member_deadlines,
    )


def split(session, tests: list[float], seconds: float, target: float, cut: int = 1, *,
          measured_tests: float | None = None,
          measured_shards: Mapping[int, float] | None = None) -> list[float]:
    """The additive group weights of `split_plan`."""
    return [group.weight for group in split_plan(
        session, tests, seconds, target, cut,
        measured_tests=measured_tests, measured_shards=measured_shards,
    )]


def measured_rows(groups: Mapping[str, float] | CutHistory) -> list[float] | None:
    """The seconds of the rows a file's measure is taken from (`measured_cut`), by their `groups` or parsed
    `CutHistory`: each group's of a count every group of which has its row (the most groups if several counts
    do), in group order, else its whole row's, else None."""
    hist = groups if isinstance(groups, CutHistory) else history(groups)
    if hist.complete:
        held = hist.complete[max(hist.complete)]
        return [held[index] for index in sorted(held)]
    return [hist.whole] if hist.whole is not None else None


def measured_cut(groups: Mapping[str, float] | CutHistory) -> tuple[float, int] | None:
    """What a file took at the cut its rows name, and that cut's count, from its rows' seconds by their
    `groups` (ci.py's `measured_cut` reads them from armada's timings): its `measured_rows` summed."""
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
    wall_budget = session.WALL_CAP * session.WALL_FILL
    normal = {index: seconds for index, seconds in held.items() if seconds <= wall_budget}
    their = sum(recorded[index - 1] for index in normal) if recorded else 0.0
    pace = sum(normal.values()) / their if their > 0 else None
    middle = statistics.median(normal.values()) if normal else 0.0
    missing = count - len(held)
    # Build baseline total strictly from non-over-budget evidence so timeout observations never inflate
    # reusable setup projected onto siblings or finer cuts (while `heaviest` & `shard_times` retain them).
    baseline_parts = [
        normal[index] if index in normal else (
            recorded[index - 1] * pace if pace is not None
            else (recorded[index - 1] if recorded else middle)
        )
        for index in range(1, count + 1)
    ]
    return Imputed(
        sum(baseline_parts),
        count,
        missing,
        max(held.values()),
        dict(held) if count > 1 else None,
    )


def imputed_cut(session, groups: Mapping[str, float] | CutHistory, tests: list[float]) -> Imputed | None:
    """A file some groups of a cut of which armada measured, but no cut whole (`measured_rows` reads none), by
    its rows' seconds by their `groups` or parsed `CutHistory`: the cut most of whose groups have rows (the
    finer of two alike), each unmeasured group weighed from non-deadline sibling pace (or recorded tests when
    only deadline rows exist). None where no multi-shard cut has a row."""
    hist = groups if isinstance(groups, CutHistory) else history(groups)
    all_cuts = {**hist.complete, **hist.partial}
    if not all_cuts:
        return None
    count = max(all_cuts, key=lambda each: (len(all_cuts[each]), each))
    return _imputed_for(session, count, all_cuts[count], tests)


def deadline_observation(
    session,
    hist: CutHistory,
    *,
    heavier_than: float,
    exclude_cut: int | None = None,
) -> DeadlineObservation | None:
    """From one parsed `CutHistory`, return the heaviest multi-shard cut (other than `exclude_cut`) whose
    heaviest observed shard exceeds `heavier_than` and either comes from a finer cut than `exclude_cut` or
    exceeds the wall budget (`WALL_CAP * WALL_FILL`), so older baselines never mask a newer shard deadline."""
    wall_budget = session.WALL_CAP * session.WALL_FILL
    candidates = [
        (max(held.values()), count, held)
        for table in (hist.complete, hist.partial)
        for count, held in table.items()
        if count != exclude_cut
        and max(held.values()) > heavier_than
        and (exclude_cut is None or count > exclude_cut or max(held.values()) > wall_budget)
    ]
    if not candidates:
        return None
    heaviest, count, held = max(candidates, key=lambda item: (item[0], item[1]))
    return DeadlineObservation(count, dict(held), heaviest)


def weighed_groups(session, tests: list[float], seconds: float, target: float,
                   measured: tuple[float, int] | None, *, measured_tests: float | None = None,
                   measured_shards: Mapping[int, float] | None = None,
                   shard_basis: Mapping[int, float] | None = None,
                   unit_nodes: list[frozenset[str]] | None = None,
                   shard_members: Mapping[int, Collection[str]] | None = None) -> list[CutGroup]:
    """The planned groups (`CutGroup`) the plan runs a file as, from its recorded `tests`."""
    if measured is not None and measured[1] > 1:
        return split_plan(
            session, tests, measured[0], target, measured[1],
            measured_tests=measured_tests, measured_shards=measured_shards,
            shard_basis=shard_basis, unit_nodes=unit_nodes, shard_members=shard_members,
        )
    seconds = seconds if measured is None else measured[0]
    total = sum(tests)
    return split_plan(
        session, [each * seconds / total for each in tests] if total > 0 else tests, seconds, target,
    )


def weighed(session, tests: list[float], seconds: float, target: float,
            measured: tuple[float, int] | None, *, measured_tests: float | None = None,
            measured_shards: Mapping[int, float] | None = None) -> list[float]:
    """The additive group weights of `weighed_groups`."""
    return [group.weight for group in weighed_groups(
        session, tests, seconds, target, measured,
        measured_tests=measured_tests, measured_shards=measured_shards,
    )]


def complete_rows(held_: list[dict], *, require_tests: bool = False) -> list[dict] | None:
    """One canonical complete-cut classifier (shared by `complete`, warm `verdicts.folded`, and cold
    `fold.entries`, row 19078): returns `held_` in group order iff every row is green (and carries
    `tests` when `require_tests=True`) and covers either the whole file (`""`) or exact `1/N..N/N`."""
    if not held_ or any(row["exitCode"] != 0 or (require_tests and "tests" not in row) for row in held_):
        return None
    groups = {row["name"].partition("#")[2]: row for row in held_}
    if set(groups) == {""}:
        return [groups[""]]
    matched = {CUT.fullmatch(group) for group in groups}
    counts = {int(each[2]) for each in matched if each}
    if None not in matched and len(counts) == 1 and len(groups) == (count := counts.pop()):
        return [groups[f"{group}/{count}"] for group in range(1, count + 1)]
    return None


def complete(rows: Mapping[str, list[dict]]) -> dict[str, list[dict]]:
    """Each test file main's CI ran whole or as every group of one cut, from its rows by file (ci.py's
    `verdict_rows`), every row green: its rows in group order (one, its whole row, where it ran whole)."""
    found: dict[str, list[dict]] = {}
    for name, held_ in rows.items():
        if (ordered := complete_rows(held_)) is not None:
            found[name] = ordered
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
