"""What a run's verdict tells: its rows by file, the durations it folds into tests/test_durations.json, its
coverage items, gangs and Pythons, and its slow tests. Loaded by tools/armada/ci.py by its path
(`ci._sibling`), which hands itself here as `ci`: the names ci.py's code shares are read through it, so one
replaced there is replaced for every caller."""

import ast
import json
import re
import subprocess
import sys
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
        if ":" not in row_["name"]:
            continue
        python, name, split_ = ci.parsed_row(row_["name"])
        if (python == ci.PYTHONS[0] and split_ != ci.COLLECT and not ci.session.SITE.fullmatch(split_)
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
    return ci.fold.entries(ci.session, record, ci.folded(warm, verdict, target, calm, marks), rows,
                           ci.grading.owning)


def folded(record: dict[str, float], verdict: dict, target: float, rows: dict[str, list[dict]] | None = None,
           marks: dict[str, dict] | None = None) -> dict[str, float]:
    """The durations `record` with main's CI `verdict` (`armada verdict <sha> --json`) folded in, one test
    file at a time, each whole, as its floor Python's rows ran it. A file whose rows are all green and
    complete (its whole row, or every group of its cut) takes the times they observed where its record is
    stale (`stale`, its total drifted among it). A group's key holds its tests, not their seconds
    (`cache_key`), and its cut stays as stored while its groups hold (`session.stored_bounds`), so a refreshed
    file reruns only the groups whose tests move, and every group of it where its group count changes. A file
    with a red or missing row keeps its entries, but for what its rows timed past them (fold.py's `raised`),
    as does a file the verdict did not run, and one the checkout has changed since the verdict's commit, whose
    rows observed tests it may no longer hold (2026-10-31: train 370's fold replaced a head's 66 renamed test
    ids with main's old ones); a file the checkout no longer has loses them. A file a task's deadline cut off
    takes the times its rows observed of the tests it finished (all but the last, which the deadline stopped)
    where its record lacks them: no green run would ever time it, and the plan cuts it by them, a test it
    never reached weighing their mean (2026-11-02: base/kernels' test_algebra_laws, recorded nowhere, ran 46
    of its ~70 tests and was cut off every run). A reused row (the test cache) carries the times of the run
    that recorded it. Each train folds main's CI so (the land queue), and nothing else writes the record. A
    site its file's marks shard (`sites`) keeps its entries: its judge's row times its pooling, no measure of
    its draws, so its map tasks are weighed by armada's measures of them, never by the record
    (`site_entries`), and a judge armada did not run is a row of its task's name. Its `rows` and each file's
    sites (`marks`) are read where not handed in."""
    read: dict[str, list[dict]] = ci.verdict_rows(verdict) if rows is None else rows
    kept = {node: seconds for node, seconds in record.items() if Path(ci.grading.owning(node)).is_file()}
    for name, held in read.items():
        splits = {ci.parsed_row(row_["name"])[2] for row_ in held}
        counts = {int(split_.split("/")[1]) for split_ in splits if split_}
        complete = splits == {""} or (len(counts) == 1 and splits == {f"{group}/{count}" for count in counts
                                                                      for group in range(1, count + 1)})
        marked = marks[name] if marks is not None else ci.run_keys.sites(name)
        if not complete or any(row_["exitCode"] != 0 or "tests" not in row_ for row_ in held):
            kept.update(ci.fold.raised(ci.session, kept, held, marked))
            continue
        observed = {node: seconds for row_ in held for node, seconds in row_["tests"].items()}
        own = {node: seconds for node, seconds in kept.items() if ci.grading.owning(node) == name
               and ci.session.site_name(node, marked) not in marked}
        took = sum(row_["seconds"] for row_ in held)
        if ci.cuts.stale(ci.session, own, observed, took, max(counts, default=1), target):
            kept = {node: seconds for node, seconds in kept.items() if node not in own}
            kept.update({node: round(seconds, 3) for node, seconds in observed.items()})
    return dict(sorted(kept.items()))


def coverage_items(target: float, timings: dict, scenarios: bool = False) -> list[str]:
    """The coverage pass's armada map items (`coverage_report.items`): the plan's tasks for the oldest Python,
    but its collections, a check-1 site's judge, which pools its map tasks' draws and has none to pool here,
    and a dry prepare, which runs no test of its file (`dry_prepared`)."""
    entries = [entry for entry in ci.plan(target, timings)
               if entry["python"] == ci.PYTHONS[0] and entry["split"] != ci.COLLECT and "after" not in entry
               and not entry["tests"].startswith(ci.prepares.TOKEN)]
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


def slow(verdict: dict, target: float, base: dict[str, float] | None = None) -> list[dict]:
    """Each test of `verdict`'s rows (`armada verdict <sha> --json`) whose own seconds pass `target`, the
    group target, slowest first: no cut brings its group within the target (bible §7: every test past the
    target is reported). With `base` (main's durations record), only the tests it lacks: a new slow test
    (owner, 2026-10-28). A check-1 site's map task past the plan's bound on one (`cut_draws`: four
    targets) is reported whatever the record holds (its test is recorded whole): its mark gives a task too
    many units, which fewer a task (per_task, conditioning_per_task) bring within it (row 3729: 1,366 s). A
    dry prepare's row (`dry_prepared`) times its tests' prepares, not their runs, and reports none."""
    found = []
    for row_ in verdict["rows"]:
        if "name" in row_ and ci.prepared_row(row_["name"]):
            continue
        drawn = ci.session.SITE.fullmatch(ci.parsed_row(row_["name"])[2]) if "name" in row_ else None
        mapped = drawn is not None and drawn["start"] is not None
        most = target * ci.costs.SITE_TARGETS if mapped else target
        for test, seconds in (row_.get("tests") or {}).items():
            if seconds <= most or (base is not None and test in base and not mapped):
                continue
            found.append({"test": test, "file": ci.grading.owning(test), "seconds": round(seconds, 1),
                          "target": most,
                          **({"map_task": row_["name"], "fix": "fewer units a task (per_task, "
                              "conditioning_per_task)"} if mapped else {})})
    return sorted(found, key=lambda item: (-item["seconds"], item["test"]))


def flagged(verdict: Path, new: Path | None) -> int:
    """`slow` on the verdict at `verdict` and this checkout's group target, each test a line of JSON; with
    `new` (a durations record), 1 where any test that record lacks passes the target."""
    target = json.loads(Path(".armada.json").read_text())["target"]
    base = json.loads(new.read_text()) if new is not None else None
    found = ci.slow(json.loads(verdict.read_text()), target, base)
    for item in found:
        print(json.dumps(item))
    return 1 if found and base is not None else 0
