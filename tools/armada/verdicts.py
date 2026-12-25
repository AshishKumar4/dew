"""What a run's verdict tells: its rows by file, the durations it folds into tests/test_durations.json, its
coverage items, gangs and Pythons, and its slow tests. Loaded by tools/armada/ci.py by its path
(`ci._sibling`), which hands itself here as `ci`: the names ci.py's code shares are read through it, so one
replaced there is replaced for every caller."""

import ast
import collections
import json
import os
import re
import statistics
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


if TYPE_CHECKING:
    from session import Entry


def verdict_rows(verdict: dict) -> dict[str, list[dict]]:
    """Main's CI `verdict`'s rows by test file, as its floor Python ran each file's groups or whole: no
    collection's, site's or variant's row, and none of a file the checkout no longer has or has changed since
    the verdict's commit, whose rows observed tests it may no longer hold (`folded`, `cuts.ran`)."""
    changed = set(subprocess.run(["git", "diff", "--name-only", verdict["sha"], "--", "tests"], check=True,
                                 capture_output=True, text=True).stdout.split())
    rows: dict[str, list[dict]] = {}
    for row_ in verdict["rows"]:
        if ":" not in row_["name"] or row_.get("execution_mode") not in (None, "cpu"):
            continue
        python, name, split_ = ci.parsed_row(row_["name"])
        if (python == ci.PYTHONS[0] and split_ != ci.COLLECT and not ci.invocation.SITE.fullmatch(split_)
                and ci.VARIED not in split_ and Path(name).is_file() and name not in changed):
            rows.setdefault(name, []).append(row_)
    return rows


def folded_entries(record: dict[str, "Entry"], verdict: dict, target: float,
                   rows: dict[str, list[dict]]) -> dict:
    """The durations `record`'s entries with main's CI `verdict` folded in, its `rows` (`verdict_rows`): each
    file whole (`folded`), each cold-timed test seen at its warm record where it has one, a cold run moving
    no warm time (a test no warm run has timed takes its cold time as its warm one, which a warm run lowers),
    each test's warm time lowered first to what its green runs take (fold.py's `lowered`, so the same verdict
    folded again moves nothing), then its cold time and peak (fold.py's `entries`); each file's sites read
    once for both."""
    marks = {name: ci.run_keys.sites(name) for name in rows}
    warm = ci.fold.lowered(ci.session, {node: ci.session.warm_cold(held)[0] for node, held in record.items()},
                           rows, marks, target)
    # A green row that is no planning evidence (fold.py's `evidence`: reused, or run alone after a failure
    # beside other tasks) and each test a row timed cold keep its record's time: they count for whether a
    # file is whole, never as its time; a red row's raises, isolated or not, as `raised` takes them (review).
    calm = {name: [{**row_, "tests": {node: warm[node] if node in warm and (
        node in row_.get("cold", ()) or (row_["exitCode"] == 0 and not ci.fold.evidence(row_))) else seconds
        for node, seconds in row_.get("tests", {}).items()}} for row_ in held] for name, held in rows.items()}
    # Classify each file's complete green timing-bearing cut ONCE and share across warm and cold folds.
    complete_by_file = {
        name: ordered
        for name, held in rows.items()
        if (ordered := ci.cuts.complete_rows(held, require_tests=True)) is not None
    }
    warm_folded = ci.folded(warm, verdict, target, calm, marks, complete_by_file=complete_by_file)
    return ci.fold.entries(
        ci.session, record, warm_folded, rows, ci.grading.owning,
        target=target, cuts=ci.cuts, complete_by_file=complete_by_file,
    )


def folded(record: dict[str, float], verdict: dict, target: float, rows: dict[str, list[dict]] | None = None,
           marks: dict[str, dict] | None = None,
           complete_by_file: dict[str, list[dict]] | None = None) -> dict[str, float]:
    """The durations `record` with main's CI `verdict` (`armada verdict <sha> --json`) folded in, one test
    file at a time, each whole, as its floor Python's rows ran it."""
    read: dict[str, list[dict]] = ci.verdict_rows(verdict) if rows is None else rows
    kept = {node: seconds for node, seconds in record.items() if Path(ci.grading.owning(node)).is_file()}
    for name, held in read.items():
        ordered = (
            complete_by_file.get(name) if complete_by_file is not None
            else ci.cuts.complete_rows(held, require_tests=True)
        )
        marked = marks[name] if marks is not None else ci.run_keys.sites(name)
        if ordered is None:
            kept.update(ci.fold.raised(ci.session, kept, held, marked))
            continue
        observed = {node: seconds for row_ in held for node, seconds in row_["tests"].items()}
        own = {node: seconds for node, seconds in kept.items() if ci.grading.owning(node) == name
               and ci.session.site_name(node, marked) not in marked}
        took = sum(float(row_.get("seconds", 0.0)) for row_ in held)
        if ci.cuts.stale(ci.session, own, observed, took, len(ordered), target):
            kept = {node: seconds for node, seconds in kept.items() if node not in own}
            kept.update({node: round(seconds, 3) for node, seconds in observed.items()})
    return dict(sorted(kept.items()))


def coverage_items(target: float, timings: dict, scenarios: bool = False) -> list[str]:
    """The coverage pass's armada map items (`coverage_report.items`): the plan's tasks for the oldest Python,
    but its collections and a check-1 site's judge, which pools its map tasks' draws and has none to pool
    here."""
    entries = [entry for entry in ci.plan(target, timings)
               if entry["python"] == ci.PYTHONS[0] and entry["split"] != ci.COLLECT and "after" not in entry]
    return ci.coverage_report.items(entries, ci.ARTIFACTS, scenarios)


GANG = 4
"""Ranks of each multi-host gang: four containers, one host each."""


def gangs(source: Path = Path("tests/test_multihost.py")) -> list[dict]:
    """The multi-host gangs CI runs side by side, as armada map items: one a model of `source`'s
    MODELS, for its layouts across hosts, and one for every other test, so each case runs in
    exactly one of them and a model added there is a gang of its own. Read from the source, as
    the CI runner has no Dew to import it."""
    models = next(ast.literal_eval(node.value) for node in ast.parse(source.read_text()).body
                  if isinstance(node, ast.Assign) and [target.id for target in node.targets
                                                       if isinstance(target, ast.Name)] == ["MODELS"])
    own = [f"layouts and {model}" for model in models]
    return [{"gang": ci.GANG, "select": select} for select in own] + [
        {"gang": ci.GANG, "select": " and ".join(f"not ({select})" for select in own)}]


def pythons(*, check: bool) -> int:
    """Print the tested versions, one a line; with `check`, refuse the files that name them apart."""
    if not check:
        print(*ci.PYTHONS, sep="\n")
        return 0
    problems = []
    pinned = (ci.REPO / ".python-version").read_text().strip()
    if pinned != ci.PYTHONS[0]:
        problems.append(f".python-version is {pinned}, and the oldest tested version is {ci.PYTHONS[0]}")
    smoke = json.loads((ci.REPO / ".armada.json").read_text())["environment"]["smoke"]
    smoked = tuple(re.findall(r"\.venv-(\d+\.\d+)/", smoke))
    if smoked != ci.PYTHONS:
        problems.append(f".armada.json's smoke imports dew in {smoked}; the tested versions are {ci.PYTHONS}")
    gates = [line.split("\t", 1) for line in (ci.REPO / "tools" / "check_gates").read_text().splitlines()
             if line.startswith("collect-")]
    collected = tuple(name.removeprefix("collect-") for name, command in gates
                      if f".venv-{name.removeprefix('collect-')}/" in command)
    if collected != ci.PYTHONS or len(gates) != len(ci.PYTHONS):
        problems.append(f"tools/check_gates collects on {collected}; the tested versions are {ci.PYTHONS}")
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


BESIDE = "DEW_VERDICTS_BESIDE"
"""The files of recent whole verdicts a slow test's machine is judged by (`paces`), as `slow`'s caller names
them: a variable, never a flag, as a commit's ci.py from before it refuses one it lacks."""
FELT, PAIRS = 5.0, 20
"""The least seconds a test takes for its time to say its machine's pace, and the least such tests a class
shares with another for its own to be known (`paces`)."""


def paces(verdicts: Sequence[dict]) -> dict[str, float]:
    """How many times as long a test takes on each CPU class that ran `verdicts`' rows as on the fastest: the
    median over the tests both it and one common class ran green, warm. A class that shares too few is left
    out (nine verdicts of 2026-12-25: 2.05 on the class with half the runners' containers; with the paces, 65
    tests of 18 files past the target where 173 of 41 were, each of them on the fastest class)."""
    took: dict[str, dict[str, list[float]]] = {}
    for verdict in verdicts:
        for row_ in verdict["rows"]:
            if row_.get("host") is None or row_.get("cached") or row_["exitCode"]:
                continue
            for test in (row_.get("tests") or {}).keys() - set(row_.get("cold", ())):
                took.setdefault(test, {}).setdefault(row_["host"], []).append(row_["tests"][test])
    timed = [{host: statistics.median(each) for host, each in hosts.items()}
             for hosts in took.values() if len(hosts) > 1]
    shared = collections.Counter(host for hosts in timed for host in hosts)
    if not shared:
        return {}
    common = min(shared, key=lambda host: (-shared[host], host))
    ratios = {host: [hosts[host] / hosts[common] for hosts in timed
                     if min(hosts.get(host, 0.0), hosts.get(common, 0.0)) >= FELT] for host in shared}
    known = {host: statistics.median(each) for host, each in ratios.items() if len(each) >= PAIRS}
    return {host: pace / min(known.values()) for host, pace in known.items()}


def slow(verdict: dict, target: float, base: dict[str, float] | None = None,
         paced: Mapping[str, float] | None = None) -> list[dict]:
    """Each test of `verdict`'s rows (`armada verdict <sha> --json`) whose own seconds pass `target`, the
    group target, slowest first: no cut brings its group within the target (every test past the
    target is reported). Its seconds are as the fastest class would take them (`paced`, its own class's
    `paces`; a reused row's, its green run's), as a slow machine makes no test slow: one of 95 s took 250 on
    one. A test past what a task may take (`planning.wall_budget`) is reported as it ran, whatever ran it.
    With `base` (main's durations record), only the tests it lacks: a new slow test.
    A check-1 site's map task past the plan's bound on one (`cut_draws`: four
    targets) is reported whatever the record holds (its test is recorded whole): its mark gives a task too
    many units, which fewer a task (per_task, conditioning_per_task) bring within it (row 3729: 1,366 s)."""
    found, budget = [], ci.planning.wall_budget()
    for row_ in verdict["rows"]:
        drawn = ci.invocation.SITE.fullmatch(ci.parsed_row(row_["name"])[2]) if "name" in row_ else None
        mapped = drawn is not None and drawn["start"] is not None
        host = (row_.get("result_pointer") or {}).get("class") or row_.get("host")
        for test, ran in (row_.get("tests") or {}).items():
            seconds = ran / (paced or {}).get(host, 1.0)
            most = target * ci.costs.SITE_TARGETS if mapped else target
            if seconds <= most and ran > budget and not mapped:
                seconds, most = ran, budget
            if seconds <= most or (base is not None and test in base and not mapped):
                continue
            found.append({"test": test, "file": ci.grading.owning(test), "seconds": round(seconds, 1),
                          "target": most,
                          **({"took": round(ran, 1), "host": host} if seconds != ran else {}),
                          **({"map_task": row_["name"], "fix": "fewer units a task (per_task, "
                              "conditioning_per_task)"} if mapped else {})})
    return sorted(found, key=lambda item: (-item["seconds"], item["test"]))


def flagged(verdict: Path, new: Path | None) -> int:
    """`slow` on the verdict at `verdict` and this checkout's group target, each test a line of JSON; with
    `new` (a durations record), 1 where any test that record lacks passes the target. Its machines' paces are
    its own and `BESIDE`'s verdicts' (`paces`)."""
    target = json.loads(Path(".armada.json").read_text())["target"]
    base = json.loads(new.read_text()) if new is not None else None
    graded, *beside = (json.loads(Path(each).read_text())
                       for each in (verdict, *os.environ.get(BESIDE, "").split()))
    found = ci.slow(graded, target, base, paces([graded, *beside]))
    for item in found:
        print(json.dumps(item))
    return 1 if found and base is not None else 0
