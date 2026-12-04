"""How tools/armada/ci.py's plan cuts a test file heavier than its target into groups (`weighed`): from
the cut armada measured its rows at (`measured_cut`), whose seconds past the file's recorded tests are
what each group of that cut paid besides them (`split`), else from an estimate of its seconds alone,
spread over its tests. The standard library alone, loaded by ci.py by its path: the runs of consecutive
tests a task cuts a file by are session.py's (`session.groups`), which ci.py hands each function that cuts
(`session`)."""

import math
import re
from collections.abc import Mapping

CUT = re.compile(r"(\d+)/(\d+)")
"""A row's group that is one of a file's cut: `G/N`; a collection's, a site's judge's or a GPU lane's process
variant's is none (`measured_cut`)."""


def split(session, tests: list[float], seconds: float, target: float, cut: int = 1) -> list[float]:
    """The weights of the groups a file that took `seconds` as `cut` groups runs as. Of those
    seconds, what its recorded `tests`' times leave is what each group paid besides its tests (its
    module's fixtures, imports and compiles, which a test's least recorded time does not hold), so
    each group weighs its tests plus that setup. The file is cut (`session.groups`) into the fewest runs
    whose tests fit what the setup leaves of `target`, at least half of it, so a file whose setup
    is most of a group is not cut into slivers that each pay it again; a heavier test runs alone.
    Counting the setup once a group, rather than scaling every test by the file's total, keeps a
    file from being cut finer each run for the setup its last cut added. A file keeps the cut it
    ran as while that cut's heaviest group, setup included, stays within `KEPT` of `target` and it
    is no finer than twice what its seconds need: a group's compiled programs are cached under its
    cut (tests/remote_cache.py), so a new cut compiles every group from nothing, and the setup that
    measures moves the next cut again (armada dew-20261020144644-dceff433: a new cut fetched no
    programs, and 14 of its 20 split files would have been cut again). A file with no recorded time
    runs as equal counts of its tests."""
    if sum(tests) <= 0:
        count = math.ceil(seconds / target)
        return [seconds / count] * count
    needed = math.ceil(seconds / target)
    if cut > 2 * needed:
        # Cut finer than twice what its measured seconds need: as the fewest groups the target holds, each
        # its share of those seconds by its tests' record, every group of the old cut having paid its setup
        # again and the fleet's tests running at their own pace, not the record's (829caf4ff's cold suite:
        # 3,401 groups ran a median 26 to 70 s against a 240 s target, each re-paying imports and compiles).
        return [seconds * sum(tests[run.start:run.stop]) / sum(tests)
                for run in session.groups(tests, needed) if run]
    setup = max(seconds - sum(tests), 0.0) / cut
    heaviest = max(sum(tests[run.start:run.stop]) for run in session.groups(tests, cut)) if cut > 1 else None
    if heaviest is not None and heaviest + setup <= session.KEPT * target:
        count = cut
    else:
        room = max(target - setup, target / 2)
        count = len(session.starts(session.milliseconds(tests), round(room * 1000)))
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
    median is measured at the cut its name holds, unlike the file's median, which mixes the cuts of the runs
    it remembers."""
    rows = measured_rows(groups)
    return None if rows is None else (sum(rows), len(rows))


def weighed(session, tests: list[float], seconds: float, target: float,
            measured: tuple[float, int] | None) -> list[float]:
    """The weights of the groups the plan runs a file as, from its recorded `tests`: cut from the seconds and
    the cut its rows were `measured` at (`measured_cut`, `split`). Where no run measured it at a cut, from the
    `seconds` it is estimated at (ci.py's `weights`), spread over its tests as one group that paid nothing
    besides: an estimate's excess over the record is no one group's setup, and taken for one, every group the
    file was then cut into paid it again (2026-11-12: tests/test_model_protocols.py's 10,537 s of tests were
    planned as 195 groups of 6,500 s, 354 task-hours, and train 772's CI ran out its deadline)."""
    if measured is not None:
        return split(session, tests, measured[0], target, measured[1])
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
    setup = max(seconds - sum(ran), 0.0) / cut

    def heaviest(weights: list[float]) -> float:
        count = len(split(session, weights, seconds, target, cut))
        return max(sum(ran[run.start:run.stop]) + setup for run in session.groups(weights, count) if run)

    return heaviest(recorded) > session.KEPT * target and heaviest(ran) < heaviest(recorded)
