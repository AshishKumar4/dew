"""A task's run (`task`): its files' pytest processes, watched and recycled, their rows graded, their records
kept, and a site's map and judge environment. Loaded by tools/armada/ci.py by its path (`ci._sibling`), which
hands itself here as `ci`: the names ci.py's code shares are read through it, so one replaced there is
replaced for every caller."""

import dataclasses
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


if TYPE_CHECKING:
    from run_keys import Reading


def targeted(python: str, arguments: list[str], report: Path, tests: Sequence[str] = (),
             split: str = "", deadline: float = ci.session.DEADLINE) -> int:
    """pytest's exit status on `arguments` (files, node ids and options) and `tests` in `split`'s group, run
    as a CI task runs them (`invocation.pytest_run`, `selection`, `site_environment`): a lane's targeted run
    (tmp/run_tests.py) and the gangs select as CI does, and an option of their own (a `-m` after CI's)
    chooses instead. A file's group sets aside its sites as CI's does (`selected`), which run in their own
    tasks alone (2026-11-02: a targeted group ran a site's every seed itself, 2233 s against CI's 8); a node
    id named with no split runs what it names, a site too (row 8963: it selected nothing). Its pytest is
    stopped past `deadline` seconds as a task's is (`stopped_at_deadline`), so a run that hangs says where."""
    site, named = ci.invocation.SITE.fullmatch(split), any("::" in each for each in arguments) and not split
    run = ci.invocation.selected(ci.invocation.pytest_run(python, report), network=False,
                              site=site is not None or named)
    environment = ci.site_child(ci.invocation.pytest_environment(ci.site_environment(site, tests)), site)
    chosen, beside = cell_selected(tests, split, site)
    elig_plug = (
        ["-p", "eligibility"]
        if os.environ.get("DEW_SKIP_ELIGIBILITY") and "eligibility" not in arguments
        else []
    )
    return ci.stopped_at_deadline(
        [*run, *elig_plug, *arguments, *ci.invocation.selection(list(tests), chosen), *beside],
        environment, deadline, python,
    )


PID_ARTIFACT = "pytest.pid"
"""Where among a targeted run's artifacts its pytest's process id is written, whole, as it starts
(`stopped_at_deadline`): the one process whose stacks are read from outside it (py-spy, `stalls.dumped`), by
the run past its deadline or by armada's agent before it kills the task. A task's own run writes its pytest's
beside its verdict (executed.py), and its map tasks' artifacts are its judge's inputs, so it writes none here."""


def marked_pid(pid: int) -> Path:
    """`pid`, the pytest a task runs, written whole among its artifacts (`PID_ARTIFACT`), where armada's
    agent reads its stacks from before it kills the task: the file."""
    marked = ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS) / PID_ARTIFACT
    marked.parent.mkdir(parents=True, exist_ok=True)
    part = marked.with_name(f"{marked.name}.part")
    part.write_text(str(pid))
    part.replace(marked)
    return marked


def stopped_at_deadline(command: list[str], environment: Mapping[str, str], deadline: float,
                        python: str) -> int:
    """`command`, a pytest run (lifetime.py's boot runs pytest in the process it starts), to `deadline`
    seconds: its exit status. Its output is the caller's own. Past the deadline it stands as a task's does
    (`stalls.stood`: its threads' activity, every thread's stack read by py-spy from outside it, and the
    host), printed and kept among the artifacts (`stalls.kept`), and is then interrupted and its group
    killed past `GRACE` (2026-12-04: a gang's rank 0 blocked before its rendezvous for 30 minutes with no
    deadline of its own, and armada's kill left no stack and an empty log). An exit status of a run stopped
    so that is none, or 0, is 1."""
    began = time.monotonic()
    done = ci.child_groups.start(command, env=dict(environment))
    root = ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS)
    pid = ci.marked_pid(done.pid)
    try:
        return done.wait(deadline)
    except subprocess.TimeoutExpired:
        record = ci.stalls.stood(pid, Path(f".venv-{python}/bin/py-spy"), ci.host.state)
        kept = ci.stalls.kept(root, "targeted", record, time.time() - (time.monotonic() - began))
        print(f"\n== past its {deadline:.0f} s deadline, as it stood (kept as {kept.name})\n{record}",
              flush=True)
        ci.child_groups.stop([done], grace=ci.session.GRACE, interrupt=signal.SIGINT, settle=ci.SETTLE)
        return done.returncode or 1


def task(python: str, tests: list[str], split: str, out: Path, deadline: float, cache: str = "on",
         grace: float = ci.session.GRACE, coverage: Path | None = None, census: bool = False) -> int:
    """Run `tests` and write one verdict row a file, interrupting them past `deadline` seconds, killing
    their process group `grace` seconds after that, and giving it `SETTLE` seconds to be gone.

    A row's seconds are its share of the task's wall time, in proportion to its tests' own times:
    the plan weighs a file by what it costs a container (its import, its collection, the
    container's pace), which pytest's case times leave out. Weighed by case times, tasks planned
    at 300 seconds ran a median of 392. A task that ran out of time times its rows otherwise
    (`deadline_shares`): the file its tests were running in at least what it needs, a file that never
    started none. With `coverage`, pytest runs under coverage.py, whose data file goes there
    (`coverage_items`)."""
    # Before any test writes under tests/, the inputs as the plan saw them; the rows its plan kept read
    # where it found their green runs (`kept_of`), a heavy file's kept groups each its own, and run where
    # their green run is not found there.
    began = time.monotonic()
    common = ci.shared(python)
    names, kept = ci.kept_of(tests)
    whole_files = {name: at for (name, group), at in kept.items() if not group}
    # The census's tests run under check 1's CENSUS (tests/check1_wire.py, where the gate reads it), which
    # also keeps their rows from the records (`tested`).
    environ = {ci.check1_wire().CENSUS: "1"} if census else {}
    # Each pytest the task starts, in order: the files one process runs together where they share one (a
    # group's, a site's, coverage's, the census's) or there is one; else each whole file its own, so its
    # record holds what its own process ran, never what files before it imported or executed (2026-11-23:
    # tests/test_records.py imports 9 dew modules, and a packed process's record of it held 802); then each
    # kept group its own. One process start a file, about 2 s (armada, 25/17).
    together = bool(split) or coverage is not None or census or len(names) < 2
    runs = ([(names, split, whole_files)] if together
            else [([name], "", {name: whole_files[name]} if name in whole_files else {}) for name in names])
    runs += [([name], group, {name: at}) for (name, group), at in kept.items() if group]
    # Every reuse found before any of them starts: a process may leave the checkout changed, and a later
    # key read after it would hash what it left (row 3924's review).
    reading = ci.run_keys.Reading()
    found = [ci.unrun(python, files, public, site, cache, common, network=False, kept=held, judged=None,
                      deadline=deadline, reading=reading, afford=False)
             for files, group, held in runs for site, public in [ci.split_site(group)]]
    rows = [each for reused, _ in found for each in reused]
    code, spent, written = 0, "", []
    for index, ((_, group, held), (_, left_tests)) in enumerate(zip(runs, found, strict=True)):
        # A kept row whose record was not found runs where its cold cost fits what is left now (`afforded`).
        spare = deadline - (time.monotonic() - began)
        stale_rows: list[dict] = []
        if held:
            left_tests, stale_rows = ci.afforded(python, left_tests, group, held, spare)
        rows += stale_rows
        if not left_tests:
            continue
        # The checkout's untracked entries, scanned only where a later process will run (`restored`).
        later = index < len(runs) - 1
        before = ci.untracked() if later else set()
        if (left := deadline - (time.monotonic() - began)) <= 0:
            # Never started: stale, run again, at no seconds armada weighs a plan by (`unobserved`), as a
            # process's file it never reached is (`tested`).
            why = (f"not graded: its task's {deadline:.0f} s were spent {spent or 'finding reuse'}, "
                   "before it began")
            rows += [{**ci.stale_row(python, name, ci.split_site(group)[1], f"{why}; it runs again"),
                      "unobserved": True} for name in left_tests]
            continue
        spent = "in " + " ".join(left_tests) + (f" ({group})" if group else "")
        part = out.with_name(f"{out.name}.{index}")
        recycle_at = None if coverage is not None or census else ci.PLAIN_RECYCLE_AT
        code = max(code, ci.tested(python, left_tests, group, part, left, "off", grace, common, environ,
                                   coverage, written=written, recycle_at=recycle_at,
                                   on_local_verdict=ci.running.requests_told(out, rows, part)))
        rows += json.loads(part.read_text())["rows"]
        # The next process sees the commit's checkout, not what this one left in it (row 3932's review).
        if later:
            ci.restored(written[-1] if written else set(), before, out)
    ci.running.write_verdict(out, rows)
    # A map task's red row fails its task: armada runs no judge on draws a map task did not pass, and reads
    # the judge red, naming it (`site_entries`).
    site = ci.invocation.SITE.fullmatch(split)
    if site and site["start"] is not None and any(found["exitCode"] for found in rows):
        return ci.told(out, 1)
    return ci.told(out, code)


def told(out: Path, code: int) -> int:
    """`code`, else its commit's .armada.json's task.redExit (0 where it names none: the rows its verdict),
    which armada reads as the rows written, a packed task rerun alone, where a row is red; the task's verdict
    `out` said last: each red row, its name and its output's first lines (why it is red, its signal and the
    file it reached: `tested`) and last (what pytest said last). armada keeps a task's log tail beside its
    exit, and a map task's verdict reaches no report but its judge's red row, which names that tail (a
    map task "exited 1 after 437 s", its row's "pytest exited -9" kept in its output alone)."""
    rows = json.loads(out.read_text())["rows"]
    for found in rows:
        if found["exitCode"]:
            lines = (found.get("output") or "").strip().splitlines()
            shown = (lines if len(lines) <= 2 * ci.TOLD_LINES
                     else [*lines[:ci.TOLD_LINES], "...", *lines[-ci.TOLD_LINES:]])
            print("\n".join([f"RED {found['name']}", *(f"  | {line}" for line in shown)]), flush=True)
    config = ci.REPO / ".armada.json"
    red = int(json.loads(config.read_text()).get("task", {}).get("redExit", 0)) if config.is_file() else 0
    return code or (red if any(found["exitCode"] for found in rows) else 0)


TOLD_LINES = 5
"""The first and the last lines of a red row's output a task says (`told`)."""


def split_site(split: str) -> tuple[re.Match | None, str]:
    """A task's `split` as its site (`invocation.SITE`, None where it is none) and the group its rows are
    named by: a site run inline (`<test>.inline`, planning.py's `site_entries`) is its site's row,
    `file#test`, as its judge's is, so its verdict is the site's wherever it ran; any other split its own."""
    site = ci.invocation.SITE.fullmatch(split)
    return site, site["test"] if site is not None and site["inline"] else split


def site_child(environment: dict[str, str], site: re.Match | None) -> dict[str, str]:
    """`environment`, a task's pytest's whole, without the map and judge roles' variables
    (tests/check1_wire.py's DRAWS, RECORDS, POOL, LATER and STAGES) where its site runs inline
    (`split_site`): inherited from the supervisor's own environment (`invocation.pytest_environment`), a
    DRAWS would make the run a map task's, which judges nothing and passes, and a POOL would judge records not
    its own."""
    if site is None or not site["inline"]:
        return environment
    wire = ci.check1_wire()
    roles = {wire.DRAWS, wire.RECORDS, wire.POOL, wire.LATER, wire.STAGES}
    return {name: value for name, value in environment.items() if name not in roles}


def site_environment(site: re.Match | None, tests: Sequence[str] = ()) -> dict[str, str]:
    """What a check-1 site's own task runs its test under (`site`, its group's match of `invocation.SITE`): a
    map task draws its seeds into its artifacts, a cell's alone saying which (CELL, `run_keys.drawn_cell`),
    and its judge pools every map task's from its inputs, its ask for its later map tasks (LATER) none before
    it runs; nothing for any other group."""
    if site is None or site["inline"]:
        # A site run inline draws and judges in its own process (`split_site`): no draws handed it, no pool
        # read, no ask for more.
        return {}
    if site["start"] is None:
        # A judge's ask for its later map tasks (`ask_later`), and its stages (`stopped`), are its own
        # run's alone.
        ci.later_file().unlink(missing_ok=True)
        ci.stages_file().unlink(missing_ok=True)
        # Check 1 appends to its log where the directory is (`_logged`).
        ci.stages_file().parent.mkdir(parents=True, exist_ok=True)
        wire = ci.check1_wire()
        return {wire.POOL: str(ci.run_keys.armada_dir("ARMADA_INPUTS", ci.INPUTS)),
                wire.LATER: str(ci.later_file()), wire.STAGES: str(ci.stages_file())}
    wire = ci.check1_wire()
    cell = ci.run_keys.drawn_cell(site["test"], tests)
    return {wire.DRAWS: f"{site['start']}:{site['stop']}",
            wire.RECORDS: str(ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS)),
            **({wire.CELL: cell} if cell is not None else {})}


def cell_selected(tests: Sequence[str], split: str, site: re.Match | None) -> tuple[str, list[str]]:
    """The split a task's pytest selects by (`invocation.selection`) and the options beside it: `split` as
    it is, but for a cell's own map task (`run_keys.drawn_cell`) the site's test whole and the cells plugin
    keeping its one cell (cells.py), so a cell the test no longer holds is skipped, never a node pytest finds
    none of (row 15550)."""
    cell = None if site is None or site["start"] is None else ci.run_keys.drawn_cell(site["test"], tests)
    if cell is None:
        return split, []
    return split.replace(f"[{cell}]", "", 1), ["-p", "cells", f"--ci-cell={cell}"]


def judging(python: str, name: str, site: re.Match | None, row: str, seconds: float) -> dict:
    """A task's row's timings, its own `seconds` under `row`; a judge's, beside its pooling, what its map
    tasks' records say they paid (`site_costs`) and the CPU classes of the draws it pooled (`site_classes`),
    where known, which the queue grades a red site on."""
    if not (site and site["start"] is None):
        return {"timings": {row: seconds}}
    task = ci.run_keys.site_task(python, name, site["test"])
    if site["inline"]:
        # Under its own word (`costs.INLINE`): its row's name, which its judge's pooling is timed under too,
        # prices neither kind of run by the other's; as the slowest class would take it (`costs.on_slowest`),
        # which the plan holds to its cap; the judge's own seconds seeded where the plan read none
        # (`costs.seeded_judgement`), before its row's are this run's.
        files = ci.run_keys.armada_dir("ARMADA_FILES", ci.costs.FILES)
        slow = ci.costs.on_slowest(seconds, ci.run_keys.cpu_class(), ci.costs.planned(files))
        return {"timings": {ci.costs.costed(task, ci.costs.INLINE): slow,
                            **ci.costs.seeded_judgement(task, row, files)}, "inline": True}
    classes = ci.site_classes(python, name, site["test"])
    return {"timings": {row: seconds, ci.costs.costed(task, ci.costs.JUDGED): seconds,
                        **ci.site_costs(python, name, site["test"])},
            **({"draw_classes": classes} if classes else {})}


def asked(site: re.Match | None) -> dict[str, bool]:
    """A row's ask for more, where its task is a check-1 site's judge that asked for its later map tasks
    (`ask_later`): armada runs them and it judges again (its `more`); nothing else."""
    asking = site and site["start"] is None and not site["inline"] and ci.later_file().is_file()
    return {"more": True} if asking else {}


def later_file() -> Path:
    """Where a judge writes that its judgement needs its later map tasks (LATER, `ask_later`)."""
    return ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS) / "check1-later.json"


def stopped(site: re.Match | None) -> dict[str, object]:
    """A check-1 site judge's row's `STOPPED`: the look its judgements stopped at, the latest of those it
    completed (its stages log, STAGES, each judgement's `look`), which the row's record keeps (`record`) and
    the next plan's first wave draws to (`stopped_sites`); and where they judged two cells of its test or more
    (each judgement's `site`, its test's node id, `test[id]`), each cell's latest (`CELL_STOPS`), which that
    plan draws each to (`site_entries`). Nothing where it completed none (it asked, LATER) or for any other
    row."""
    if not site or site["start"] is not None or site["inline"] or not ci.stages_file().is_file():
        return {}
    entries = [entry for line in ci.stages_file().read_text().splitlines() if line.strip()
               for entry in [json.loads(line)] if isinstance(entry.get("look"), int)]
    if not entries:
        return {}
    cells: dict[str, int] = {}
    for entry in entries:
        _, bracket, cell = entry.get("site", "").partition("[")
        if bracket and cell.endswith("]"):
            cells[cell[:-1]] = max(cells.get(cell[:-1], 0), entry["look"])
    return {ci.STOPPED: max(entry["look"] for entry in entries),
            **({ci.CELL_STOPS: cells} if len(cells) > 1 else {})}


def stages_file() -> Path:
    """Where a judge's check 1 logs each judgement it completes (STAGES)."""
    return ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS) / "check1-stages.jsonl"


def reused_rows(python: str, tests: list[str], group: str, common: str, network: bool,
                kept: Mapping[str, tuple[str, str]] | None = None,
                named: dict[str, tuple[str, str]] | None = None,
                reading: "Reading | None" = None, *, inline: bool = False,
                held_class: str | None = None, until: float | None = None) -> list[dict]:
    """The green rows of `tests` in `group` recorded on these inputs on this host's class (`reused`), those
    its plan kept read where it found them (`kept`), said, each one's run (its class and key) in `named` by
    its row's name. They are looked up before any test runs, from one reading of the checkout (`Reading`)."""
    kept = kept or {}
    reading = ci.run_keys.Reading() if reading is None else reading
    rows = [found for name in tests
            if (found := ci.reused(python, name, group, common, network, kept.get(name), reading, named,
                                   inline=inline, replacement=True, held_class=held_class, until=until))]
    if rows:
        classes = ci.reused_classes(network, held_class=held_class)
        print(f"{len(rows)} files ran green on these inputs on {', '.join(classes)}; "
              "their rows are reused")
    return rows


SIDECARS = ("lifetime.log", "collected.json", "junit.xml", "unrecorded.json", "pid")
"""What a task's pytest writes beside its verdict, each `<out>.<sidecar>` (`task_files`): the recorder's log
(its children's in `<log>.children`), collection's record, pytest's report, the files the durations record
does not wholly name, and its process id."""


def task_files(out: Path) -> tuple[Path, Path, Path, Path, Path]:
    """The files beside a task's verdict `out` that its pytest writes, none left from an earlier run: the
    recorder's log of the process's whole life (lifetime.py), its children's beside it, read once the group
    has exited (`record`); how collection found each file (executed.py); pytest's report; the files the
    durations record does not wholly name (split.py); and its process id, whose stacks are read at its
    deadline (executed.py, `stalls.dumped`)."""
    log, collection, report, unrecorded, pid = (out.with_name(f"{out.name}.{suffix}")
                                                for suffix in ci.SIDECARS)
    for stale in (report, log, collection, unrecorded, pid):
        stale.unlink(missing_ok=True)
    shutil.rmtree(log.with_name(f"{log.name}.children"), ignore_errors=True)
    return log, collection, report, unrecorded, pid


def ran_pytest(command: list[str], environment: Mapping[str, str], deadline: float, grace: float,
               pid: Path, spy: Path) -> tuple[int | None, str, bool, str, set[str] | None, set[str]]:
    """A task's pytest `command` run to its `deadline`: its exit code, output, whether it passed the deadline,
    its threads' stacks then (`stalls.dumped`), the data files it opened (`watched`), none where its group
    outlived the kill, and the checkout's files it wrote (`watched.changed`). pytest leads its own process
    group; its output streams through a reader nothing waits on past its end, so a child holding the pipe
    open cannot keep the verdict from being written."""
    lines: list[str] = []
    # Every data file the task's processes open, held from before pytest starts until its group stopped
    # (`watched`): each is the input of every file the task runs; and every file of the checkout as it stood
    # then, so a file the run wrote is told from one it read alone (`watched.changed`, `record`).
    before = ci.watched.stamps(os.getcwd(), ci.followed.HIDDEN_INPUTS)
    opens = ci.watched.Opens(os.getcwd(), frozenset({str(ci.invocation.DURATIONS)}))
    done = ci.child_groups.start(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 env=dict(environment))

    def read() -> None:
        for line in done.stdout or ():
            sys.stdout.write(line)
            sys.stdout.flush()
            lines.append(line)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    expired, dump, spent = False, "", 0.0
    try:
        done.wait(deadline)
    except subprocess.TimeoutExpired:
        # pytest as it stands at its deadline, before the interrupt below: its threads' activity, every
        # thread's stack and the host it stood on (`stalls.stood`), read within its grace, so a stalled
        # task's whole stop stays inside armada's own timeout (`SETTLE`'s sum).
        reading = time.monotonic()
        expired, dump = True, ci.stalls.stood(pid, spy, ci.host.state)
        spent = time.monotonic() - reading
    # Past the deadline ^C first, so pytest reports what ran; a test stuck in C ignores it. Then the group is
    # killed, what pytest's tests left running with it, and given `SETTLE` to be gone.
    if left := ci.child_groups.stop([done], grace=max(grace - spent, 0.0) if expired else 0.0,
                                    interrupt=signal.SIGINT, settle=ci.SETTLE):
        print(f"processes {left} of the task's group still ran {ci.SETTLE:.0f} s after SIGKILL", flush=True)
    # A process of the group still running may yet open a file: no record of this task keeps a key.
    closed = opens.closed()
    reader.join(10)
    wrote = ci.watched.changed(before, ci.watched.stamps(os.getcwd(), ci.followed.HIDDEN_INPUTS))
    return done.returncode, "".join(lines), expired, dump, None if left else closed, wrote


def evidence_name(python: str, tests: list[str], group: str) -> str:
    """The name a run's evidence is kept under among the task's artifacts: the rows it grades, so a task's
    several runs (a GPU lane's) each keep their own."""
    graded = "\n".join(ci.row(python, name, group) for name in tests)
    return f"{python}-{hashlib.sha256(graded.encode()).hexdigest()[:16]}"


def watched_pytest(command: list[str], environment: dict[str, str], deadline: float, grace: float, pid: Path,
                   python: str, name: str, began: float
                   ) -> tuple[int | None, str, bool, str, set[str] | None, set[str], dict]:
    """pytest run as a task runs it (`ran_pytest`), with the task environment's py-spy reading a stalled run's
    stacks (`stalls.dumped`) and a collector outside it reading those of any process of it a signal ends
    (`natives.Capture`): its exit, output, whether it expired, a stall's stacks, the files it opened and
    wrote, and what a red row of it says of its evidence: its capture's (`Capture.evidence`), and among the
    task's artifacts, named `name`, a stall's record, or a red run's whole output with the native stacks where
    a signal ended it or a process of it (a worker its test started), as one record (`stalls.kept`)."""
    spy = Path(f".venv-{python}/bin/py-spy")
    capture = ci.natives.Capture(spy, dict(environment), start=ci.child_groups.start)
    try:
        returncode, output, expired, dump, opened, wrote = ci.ran_pytest(
            command, {**environment, **capture.variables}, deadline, grace, pid, spy)
    finally:
        stacks = capture.stacks()
    root, evidence = ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS), capture.evidence()
    if expired:
        kept = ci.stalls.kept(root, name, dump, time.time() - (time.monotonic() - began))
    elif returncode not in (None, 0) and (returncode is not None and returncode < 0
                                          or capture.signalled or capture.recorded):
        kept = ci.stalls.kept(root, f"signalled-{name}", f"{output}\n== native stacks\n{stacks}",
                              time.time() - (time.monotonic() - began))
    else:
        return returncode, output, expired, dump, opened, wrote, evidence
    return returncode, output, expired, dump, opened, wrote, {**evidence,
                                                              "artifacts": [str(kept.relative_to(root))]}


def unrun(python: str, tests: list[str], group: str, site: re.Match[str] | None, cache: str, common: str,
          network: bool, kept: Mapping[str, tuple[str, str]] | None,
          judged: Callable[[list[dict]], list[dict]] | None, deadline: float,
          reading: "Reading | None" = None, afford: bool = True,
          publish_by: float | None = None, held_class: str | None = None) -> tuple[list[dict], list[str]]:
    """`tested`'s rows it need not run (reused, no site's map task; kept, `afforded` where `afford`),
    graded by `judged`, and the tests it must, from `reading`; a reused row named the commit's only as its
    grade leaves it green, its writes within `publish_by` where one is given (`tested`)."""
    began = time.monotonic()
    named: dict[str, tuple[str, str]] = {}
    # A check-1 site's judge or map task reuses no row of its own: its draws are judged afresh beside
    # them. Only a judge row its plan kept whole (`kept`: found green at its key, every draw's inputs
    # among them) is read here.
    rows = ([] if cache == "off" or site is not None and not site["inline"] and not kept
            else ci.reused_rows(python, tests, group, common, network, kept, named, reading,
                                inline=bool(site and site["inline"]),
                                held_class=held_class, until=publish_by))
    tests = [name for name in tests if ci.row(python, name, group) not in {found["name"] for found in rows}]
    if kept and afford:
        tests, stale_rows = ci.afforded(python, tests, group, kept, deadline - (time.monotonic() - began))
        rows += stale_rows
    rows = judged(rows) if judged else rows
    # Reused rows publish through the result outbox only where the run keeps records.
    if os.environ.get("DEW_XLA_CACHE_TOKEN") and os.environ.get(ci.RECORDS) != "off":
        unnamed = {found["name"] for found in rows if found["name"] in named and found["exitCode"] == 0
                   and not ci.run_keys.baselined(python, found["name"], named[found["name"]][0], found,
                                                 green=named[found["name"]][1])}
        for found in rows:
            if found["name"] in named and found["exitCode"] == 0 and not ci.run_keys.due(found):
                ci.run_keys.result_pointer(found, *named[found["name"]])
        rows = ci.unbaselined(python, rows, unnamed)
    return rows, tests


def write_verdict(out: Path, rows: list[dict]) -> None:
    """Atomically replace `out` with verdict `rows` so readers never see torn JSON."""
    tmp = out.with_name(f"{out.name}.tmp")
    tmp.write_text(json.dumps({"rows": rows}))
    tmp.replace(out)


def requests_told(out: Path, rows: list[dict], part: Path) -> Callable[[], None]:
    """What a task does as one of its processes writes its first verdict `part` (`tested`'s
    `on_local_verdict`), before its rows are recorded: the task's own verdict `out`, the one the agent reads
    of an attempt it ends, written with them after its earlier processes' `rows`, where a red among them asks
    trainci's outbox to begin its epochs (`run_keys.requested`)."""
    def tell() -> None:
        ran = json.loads(part.read_text())["rows"]
        if any("pending_revocations" in found for found in ran):
            ci.running.write_verdict(out, rows + ran)
    return tell


def _emit_verdict(out: Path, rows: list[dict], on_local_verdict: Callable[[], None] | None) -> None:
    ci.running.write_verdict(out, rows)
    if on_local_verdict is not None:
        on_local_verdict()


def _record_and_flush(
    python: str, rows: list[dict], ran: list[dict], out: Path, files: tuple[Path, Path],
    common: str, network: bool, began_in: Mapping[str, str | None] | None, recording: bool,
    reads: tuple[set[str] | None, set[str], list[set[str]] | None], publish_by: float | None,
    held_class: str | None, on_local_verdict: Callable[[], None] | None, ends: float,
    seal_progress: tuple[Path, int] | None = None,
) -> None:
    """Seal recall progress, keep what each red ran on (`run_keys.evidenced`), persist unit verdict, and
    notify the lane BEFORE `kept_records`, ensuring a failure in any of them never skips later writes or
    mandatory red revocation. Under trainci's outbox (`run_keys.outboxed`) a red's revocation is a request its
    verdict carries from its first write, which the controller answers wherever the task then ends: so its
    evidence is kept before that write, holding it back EPOCH_SECONDS at most and never past the task's end
    (`ends`), what is left after which is its verdict's (ci.py's SETTLE)."""
    failures: list[BaseException] = []
    if seal_progress is not None:
        pid_path, exit_code = seal_progress
        try:
            ci.progress.ended(ci.read_text(pid_path), exit_code)
        except BaseException as error:
            failures.append(error)
    reds = ci.run_keys.revocations(python, ran, ci.pinned_classes(), network, held_class) if recording else {}
    try:
        opened, wrote, written = reads
        ci.run_keys.evidenced(python, ran, reds, files[0], opened, wrote.union(*(written or [])),
                              min(time.monotonic() + ci.EPOCH_SECONDS, ends))
    except BaseException as error:
        failures.append(error)
    if ci.run_keys.outboxed():
        ci.run_keys.requested(python, ran, reds, common)
    try:
        ci.running.write_verdict(out, rows + ran)
        if on_local_verdict is not None:
            on_local_verdict()
    except BaseException as error:
        failures.append(error)
        # No verdict carries its reds' requests: the task begins their epochs itself (`run_keys.revokers`).
        for found in ran:
            found.pop("pending_revocations", None)
    updated = ci.kept_records(
        python, rows, ran, out, files, common, network, began_in, recording,
        reads, reds, publish_by, held_class=held_class,
    )
    if failures:
        raise failures[0]
    if updated and on_local_verdict is not None:
        on_local_verdict()


def unstarted(out: Path, rows: list[dict], python: str, tests: list[str], group: str) -> int:
    """`rows`, and each of `tests` stale (never red for time not given), where the task's time went first."""
    why = "its task's time was spent before pytest began (its reuse and epochs read), so it ran no test"
    ci.running.write_verdict(out, rows + [ci.stale_row(python, name, group, why) for name in tests])
    return 0


def epochs_first(python: str, tests: list[str], group: str, common: str, network: bool, ends: float,
                 recording: bool, held_class: str | None = None) -> Mapping[str, str | None] | None:
    """A recording run's rows' epochs (`epochs_of`) within EPOCH_SECONDS and its task's end (`ends`)."""
    if not recording:
        return None
    held = ci.run_keys.device_class(network) if held_class is None else held_class
    return ci.epochs_of(python, [ci.row(python, name, group) for name in tests], common,
                        held, min(time.monotonic() + ci.EPOCH_SECONDS, ends))


@dataclasses.dataclass
class Processes:
    """A task's pytest runs (`ran_in_processes`): its last's `watched_pytest` result, each earlier one's
    reported cases and output, how many ran, what its first selected (recycle.py's `SELECTED`), and its
    first segment's post-deselection skip eligibility (`tools/armada/eligibility.py`)."""
    last: tuple[int | None, str, bool, str, set[str] | None, set[str], dict]
    earlier: list[ET.Element]
    outputs: list[str]
    segments: int
    first_selected: list[str]
    first_elig: dict[str, Any] = dataclasses.field(default_factory=dict)


RECORDS = "DEW_RECORDS"
"""Where a task's run is told to keep no record ("off"): a suspect's (ops queue/suspect.sh), whose cache-off
and repeated runs wrote each row's records again on keys a train's run holds."""


PLAIN_RECYCLE_AT = 4 << 30
"""The resident bytes past which a task's pytest ends between two tests and runs the rest in a fresh process
(recycle.py, `ran_in_processes`), a dry prepare's aside (prepares.py's `RECYCLE_AT`): a 10 GiB container
holds 4 GiB a process kept beside its next test's 5.2 GiB at most (row 13063's cold cases: 3.5 to 5.2 GiB
each; train 1299's test_contracts_algebra.py#1/5 killed for memory beside its own earlier tests, green
alone), what it holds after glibc returns its free pages (recycle.py's `trimmed`). A test that needs more is
marked `fresh_process` (recycle.py's `FRESH`). A row run past a recycle is
recorded as a blind watch's (`run_keys.record`), so a train runs it again; one that never passes the bound
is one process's, as before. Coverage's runs are one process each, its data file whole, and the census's,
whose files' selections a recycle would read as their own."""


def ran_in_processes(base: list[str], resumes: bool,
                     environment_of: Callable[[Path | None], dict[str, str]], recycle_at: int | None,
                     root: Path, ends: float, grace: float, files: tuple[Path, Path, Path],
                     named: tuple[str, list[str], str], began: float, aside: Path,
                     done_before: Mapping[str, float], out: Path) -> Processes | None:
    """A task's pytest command (`base`, its set-aside and recycling plugins added), run again in a fresh
    process after each that recycle.py ended past `recycle_at` resident (its files beside the task's
    temporary ones in `root`, never in its checkout, whose writes a row's record weighs), the tests each
    reported set aside from the next (progress.py's SET_ASIDE file, `aside`), each on the commit's checkout,
    not what the one before it left (`restored`, beside the task's verdict `out`; row 13000); None where its
    time ran out before its first began. Only a process that ended as recycle.py ends one (pytest's
    interrupted exit, its report holding the test it ended after) is run past: any other end (a crash after
    its report, a kill) is the last."""
    report, pid, collection = files
    python, tests, group = named
    # A resuming task's, or a dry prepare's, tests set aside as they pass; a dry prepare's run past a recycle.
    sets_aside = resumes or recycle_at is not None
    elig_file = root / "eligibility.json"
    command = [*base, "-p", "eligibility", *(["-p", "progress"] if sets_aside else []),
               *(["-p", "recycle"] if recycle_at is not None else [])]
    environment = {**environment_of(aside if sets_aside else None), "DEW_SKIP_ELIGIBILITY": str(elig_file)}
    recycled, selected = root / "recycled", root / "recycle-selected.json"
    if recycle_at is not None:
        environment = {**environment, ci.recycle.RECYCLE_AT: str(recycle_at),
                       ci.recycle.RECYCLED: str(recycled), ci.recycle.SELECTED: str(selected)}
    earlier: list[ET.Element] = []
    outputs: list[str] = []
    last: tuple[int | None, str, bool, str, set[str] | None, set[str], dict] | None = None
    first_selected: list[str] = []
    first_elig: dict[str, Any] = {}
    recycles = 0
    before = ci.untracked() if recycle_at is not None else set()
    while True:
        # Each process's own sidecars: none an earlier one left reads as this one's.
        for sidecar in (recycled, report, pid, collection, elig_file):
            sidecar.unlink(missing_ok=True)
        # What is left of the task's end, read once as its pytest starts.
        if (left := ends - time.monotonic()) <= 0:
            if last is None:
                return None
            # Its time spent before the tests left could start: they are the deadline's, its last report
            # (cleared above) none.
            returncode, output, _, dump, opened, wrote, evidence = last
            last = (returncode, output, True, dump, opened, wrote, evidence)
            outputs.pop()
            break
        ran: tuple[int | None, str, bool, str, set[str] | None, set[str], dict] = ci.watched_pytest(
            command, environment, left, grace, pid, python, ci.evidence_name(python, tests, group), began)
        last = ran
        returncode, output, expired = last[0], last[1], last[2]
        if not recycles:
            first_selected = (ci.read_json(selected) or {}).get("selected", [])
            first_elig = (ci.read_json(elig_file) or {}).get("by_file", {})
        done, _ = ci.reported_cases(report)
        stopped = recycled.read_text() if recycled.is_file() else None
        if (expired or stopped is None or returncode != ci.INTERRUPTED
                or stopped not in {ci.grading.node_of(case) for case in done}):
            break
        earlier += done
        outputs.append(output)
        recycles += 1
        ci.restored(last[5], before, out)
        aside.write_text(json.dumps(sorted({*done_before, *(ci.grading.node_of(case) for case in earlier)})))
    # Its last's result, its output every process's.
    returncode, output, expired, dump, opened, wrote, evidence = last
    last = (returncode, "\n".join([*outputs, output]), expired, dump, opened, wrote, evidence)
    return ci.Processes(last, earlier, outputs, recycles + 1, first_selected, first_elig)


def graded_across(name: str, red: list[str], failed: list, own: list[ET.Element],
                  processes: Processes, done_before: Mapping[str, float] = MappingProxyType({})
                  ) -> tuple[list[str], list, list[ET.Element]]:
    """Row `name`'s grade (`red`, `failed`) by its last process's own cases (`own`), joined by its earlier
    processes' (`ran_in_processes`, run past a recycle): red unless every test its first process selected
    (recycle.py's `SELECTED`) was reported by one of them, whatever a later collection found (a test a later
    import no longer defines, or one a later collection dropped unreported, never ran); each earlier one's
    failures its too, and their cases its tests, timings and cells beside the last's."""
    file = ci.grading.owning(name)
    before = [case for case in processes.earlier if ci.grading.of(case, name)]
    chosen = {node for node in processes.first_selected if ci.grading.owning(node) == file}
    # A test a recalled attempt passed, which this attempt set aside (`progress.resumed`), ran.
    never_ran = sorted(chosen - {ci.grading.node_of(case) for case in [*before, *own]} - set(done_before))
    if not chosen or never_ran:
        red = [*red, "its processes, run past a recycle, reported not every test its first selected: "
               + (", ".join(never_ran[:6]) if chosen else "its first process's selection unread")]
    if not before:
        return red, failed, own
    red_before, failed_before, _ = ci.grading.graded(name, before, processes.earlier, {}, True, 0, None, None)
    return red_before + red, failed_before + failed, before + own


def row_tests(name: str, own: list[ET.Element], done_before: Mapping[str, float],
              collection_info: Mapping[str, Any] = MappingProxyType({})) -> dict:
    """Row `name`'s tests, each by its node with its seconds (`tests`): its cases `own`, a run past a
    recycle's earlier ones among them (`graded_across`), and the tests a recalled attempt passed, which it
    set aside (`progress.resumed`); those of them pytest skipped (`skipped`); and the post-deselection
    `cpu_eligible`/`device_only` node IDs recorded during collection so fresh and cached rows alike carry
    skip eligibility without re-collecting (rows 14313, 18996)."""
    recalled = {node: seconds for node, seconds in done_before.items() if ci.grading.holds(name, node)}
    own_times = {ci.grading.node_of(case): float(case.get("time") or 0) for case in own}
    out: dict[str, Any] = {
        "tests": {**recalled, **own_times},
        "skipped": sorted({ci.grading.node_of(case) for case in own if case.find("skipped") is not None}),
        "attempt_scope": "resumed" if recalled else "full",
    }
    if recalled:
        # Attempt-scoped test duration for setup inference after recall (row 19084): `row['seconds']`
        # measures only the current attempt's wall time while `tests` merges recalled cases for grading.
        out["attempt_test_seconds"] = round(sum(own_times.values()), 3)
    if "cpu_eligible" in collection_info or "device_only" in collection_info:
        out["cpu_eligible"] = sorted(
            node for node in collection_info.get("cpu_eligible", ()) if ci.grading.holds(name, node)
        )
        out["device_only"] = sorted(
            node for node in collection_info.get("device_only", ()) if ci.grading.holds(name, node)
        )
    return out


def tested(python: str, tests: list[str], split: str, out: Path, deadline: float, cache: str, grace: float,
           common: str, environ: Mapping[str, str], coverage: Path | None = None,
           network: bool = False, kept: Mapping[str, tuple[str, str]] | None = None, recorded: bool = True,
           variant: str = "", judged: Callable[[list[dict]], list[dict]] | None = None,
           written: list[set[str]] | None = None, recycle_at: int | None = None,
           publish_by: float | None = None, held_class: str | None = None,
           on_local_verdict: Callable[[], None] | None = None) -> int:
    """`task` on the inputs `common` hashes, its pytest under `environ` beside this process's, a green row
    reused as the cache's policy (`policy`) allows. With `network`, the network-marked tests alone, with the
    Hub open, recorded on the network lane's class (`device_class`). A check-1 site's map task
    (`invocation.SITE`) is never reused: its draws, among its artifacts, are what its judge reads. A run that
    is no test of its files (a GPU lane's prepare, `recorded` false) records no row. A process of the files
    under other flags than the lane's (`variant`, a GPU lane's `VARIANTS`) runs the same cut of them, its rows
    and their records named apart (`varied`); `judged` grades its rows first. `written`: each earlier
    process's checkout writes; `publish_by`: when its records' writes end by (a dry prepare's budget, row
    13014)."""
    began = time.monotonic()
    ends = began + deadline  # The task's one end: its reuse's lookups, its epochs and its pytest within it.
    site, group = ci.split_site(ci.varied(split, variant))
    recycle_at = None if site is not None else recycle_at  # A site's task: one test, its draws its artifacts.
    rows, tests = ci.unrun(python, tests, group, site, cache, common, network, kept, judged, deadline,
                           publish_by=publish_by, held_class=held_class)
    if not tests:
        _emit_verdict(out, rows, on_local_verdict)
        return 0
    log, collection, report, unrecorded, pid = ci.task_files(out)
    # coverage.py follows the processes the tests start (pyproject.toml's patch), into COVERAGE_FILE.
    measured = [] if coverage is None else ["coverage", "run"]
    environ = environ if coverage is None else {**environ, "COVERAGE_FILE": str(coverage / ".coverage")}
    run = ci.invocation.selected(ci.invocation.pytest_run(python, report, *measured), network,
                                 site is not None)
    # A resuming task sets aside the tests its recalled attempt passed (`resumed`); a site's map task, a trace
    # and a run that records none (a prepare's, whose tests still prepare into this store) resume none.
    resumes = recorded and site is None and coverage is None and not variant.startswith(ci.prepares.PREPARE)
    done_before, cold_before, peak_before = (
        ci.progress.resumed(tests, ci.grading.owning, not group) if resumes else ({}, set(), None))
    (aside := out.with_name(f"{out.name}.set-aside.json")).write_text(json.dumps(sorted(done_before)))
    # A traced run's rows, timed under tracing, are no rows to reuse, nor the census's, nor a resumed one's,
    # whose earlier attempt's opens no record holds; no other read their epochs (`epochs_first`).
    recording = (recorded and coverage is None and not (environ and ci.check1_wire().CENSUS in environ)
                 and not done_before and os.environ.get(ci.RECORDS) != "off")
    began_in = ci.epochs_first(python, tests, group, common, network, ends, recording, held_class=held_class)
    chosen, beside = cell_selected(tests, split, site)
    with ci.temp_roots.temp_root() as root:
        processes = ci.ran_in_processes(
            [*ci.invocation.pytest_command(run, tests, chosen), *beside], resumes,
            lambda aside_at: ci.task_environment(
                environ, site, root, (log, collection, unrecorded, pid), aside_at, group, network, tests),
            recycle_at, Path(root), ends, grace, (report, pid, collection), (python, tests, group), began,
            aside, done_before, out)
    if processes is None:
        code = ci.unstarted(out, rows, python, tests, group)
        if on_local_verdict:
            on_local_verdict()
        return code
    returncode, output, expired, dump, opened, wrote, evidence = processes.last
    # This attempt's isolated peak (progress.task_peak returns None on shared cgroups), plus any task-scoped
    # peak carried from a recalled earlier attempt (`progress.resumed`).
    peak = max((found for found in (ci.progress.task_peak(ci.host), peak_before) if found is not None),
               default=None)
    terminal, reported = ci.reported_cases(report)
    cases = processes.earlier + terminal
    # How collection found each file: a file with no row is green only where every test it holds was set aside
    # by the selection, as pytest reported it (executed.py); a run that wrote no report greens nothing.
    counts = ci.read_json(collection) or {}
    elig_counts = processes.first_elig
    ran = []
    stood = ci.followed.visited(ci.followed.log_events(log)) if expired or not reported else []
    # The file its tests were in where it stopped; a process of one file stalled before any test, that file.
    running = stood[-1] if stood else (ci.grading.owning(tests[0]) if expired and len(tests) == 1 else None)
    shares = ci.task_shares(tests, cases, time.monotonic() - began, running if expired else None, expired,
                            ci.grading)
    # Where the task ran out of time, the file whose test started last is the one it was spent in (executed.py
    # logs each visit): its row is the deadline's red; a file pytest reported is graded by its own cases, the
    # exit the interrupt's, not its; and one with none is not graded but run again (`grading.STALE`), never
    # a red of its tests (train 745 filed six files packed beside a hung one as reds
    # "at 0.0 s").
    # A task stalled before any test started (its collection) has no such file: each row is the deadline's.
    # A row named by a test node (`file::test`) is graded by its own cases (`grading.of`), its file's
    # collection and visits its own: a GPU lane runs each such row in a task of its own (`lane_units`).
    for name in tests:
        own = [case for case in terminal if ci.grading.of(case, name)]
        owner = ci.grading.owning(name)
        red, failed, cause = ci.grading.graded(name, own, terminal, counts.get(owner, {}),
                                               reported, returncode, deadline if expired else None,
                                               running, pid.is_file(), running)
        if processes.segments > 1:
            red, failed, own = ci.graded_across(name, red, failed, own, processes, done_before)
        unobserved, seconds = name not in shares, shares.get(name, 0.0)
        ran.append({"name": ci.row(python, name, group), "exitCode": 1 if red else 0, "seconds": seconds,
                    "output": "\n".join(red + ([dump[:12000]] if dump else [])
                                            + ([output[-12000:]] if red else [])),
                    **(evidence if red else {}),
                    **({"first_failure": failed[0][2].get("message") or ""} if failed else {}),
                    **({"unobserved": True} if unobserved else {}),
                    **({"signal": -returncode} if red and not expired and returncode is not None
                       and returncode < 0 else {}),
                    **ci.row_tests(name, own, done_before, elig_counts.get(owner, {})),
                    **({"cold": cold} if (cold := sorted(set(ci.grading.compiled_cold(own)) | {
                        node for node in cold_before if ci.grading.holds(name, node)})) else {}),
                    "ynn_switched": ci.grading.ynn_switched(own), "cells": ci.grading.flow_cells(own),
                    **({"peak": peak, "peak_scope": "task"} if peak is not None else {}),
                    **judging(python, name, site, ci.row(python, name, group if site or variant.startswith(
                        ci.prepares.PREPARE) else ""), seconds), **cause, **ci.asked(site),
                    **ci.stopped(site)})
    ran = judged(ran) if judged else ran
    seal = (pid, int(any(found["exitCode"] for found in ran))) if resumes else None
    _record_and_flush(
        python, rows, ran, out, (log, unrecorded), common, network, began_in, recording,
        (opened if processes.segments == 1 else None, set(wrote), written), publish_by,
        held_class, on_local_verdict, ends, seal_progress=seal,
    )
    return 0


def kept_records(python: str, rows: list[dict], ran: list[dict], out: Path, files: tuple[Path, Path],
                 common: str, network: bool, began_in: Mapping[str, str | None] | None, recording: bool,
                 reads: tuple[set[str] | None, set[str], list[set[str]] | None],
                 reds: Mapping[str, tuple[str, dict[str, str]]], until: float | None = None,
                 held_class: str | None = None) -> bool:
    """A task's graded rows `ran`, where it is `recording`, recorded (`run_keys.record`), its reds' epochs
    begun by the names in `reds` (`run_keys.revocations`), with what its pytest read (`files`: its executed
    log and its unrecorded files' list; `reads`: what it opened, what it wrote, and each earlier process's
    checkout writes, `written`, which it adds its own to whether it records or not), `out` written again where
    a green row's baseline was not taken (`unbaselined`). A row run in more than one process (what it opened
    None, as a blind watch's) keeps no key, what each read being no one record's; its red still begins its
    next epoch and its green still writes its baseline. Its records' reads and writes within `until` where one
    is given. Not recording, it writes only the baselines the land queue's stale-row pass asks of this commit
    (`run_keys.BASELINES`). Returns whether `out` changed."""
    opened, wrote, written = reads
    carried = wrote.union(*(written or []))
    if written is not None:
        written.append(wrote)
    if recording:
        log, unrecorded = files
        unlisted = set(json.loads(unrecorded.read_text())) if unrecorded.is_file() else set()
        unnamed = ci.run_keys.record(python, ran, log, common, network, opened, unlisted, carried, began_in,
                                     until, reds=reds, held_class=held_class)
    else:
        # No record kept (a suspect's run, `RECORDS`), but the baselines the land queue's stale-row pass
        # asks of the commit it tests (`run_keys.BASELINES`). Resolve `device_class` only when needed.
        unnamed = (
            ci.run_keys.baselines(
                python, ran, ci.run_keys.device_class(network) if held_class is None else held_class,
            )
            if ci.run_keys.baselines_asked()
            else set()
        )
    if unnamed or any("prepare_publication" in r or "result_pointer" in r for r in ran):
        ci.running.write_verdict(out, rows + ci.unbaselined(python, ran, unnamed))
        return True
    return False


INTERRUPTED = 2
"""pytest's exit where a plugin stopped its session (`session.shouldstop`, pytest's ExitCode.INTERRUPTED)."""


def task_environment(environ: Mapping[str, str], site: re.Match[str] | None, root: str,
                     files: tuple[Path, Path, Path, Path], aside: Path | None, group: str,
                     network: bool, tests: Sequence[str] = ()) -> dict[str, str]:
    """The environment of the pytest `tested` starts under `environ` over test files `tests`: its task's
    `files` (`task_files`: the recorder's log, collection's, the unrecorded files' and its process id), its
    temporary root `root`, and `aside`, the tests a resumed attempt sets aside, where it resumes; with
    `network`, the Hub open."""
    log, collection, unrecorded, pid = files
    environment = ci.site_child(ci.invocation.pytest_environment({
        **environ, **ci.site_environment(site, tests), "DEW_EXECUTED_LOG": str(log),
        "PYTEST_DEBUG_TEMPROOT": root,
        "DEW_COLLECTED": str(collection), "DEW_UNRECORDED": str(unrecorded), "DEW_PYTEST_PID": str(pid),
        "DEW_STACKS_READER": str(os.getpid()), **({ci.progress.SET_ASIDE: str(aside)} if aside else {}),
        **({ci.invocation.SPLIT_EVENLY: "1"} if ci.prepares.prepared_group(group, ci.VARIED) else {})}), site)
    if network:
        return {key: value for key, value in environment.items() if key not in ci.invocation.CLOSED_HUB}
    return environment


def reported_cases(report: Path) -> tuple[list[ET.Element], bool]:
    """The test cases of a pytest's JUnit `report`, and whether it wrote one: a report its killed pytest left
    cut short is none, its files graded as if none was written (`tested`)."""
    try:
        return (list(ET.parse(report).getroot().iter("testcase")), True) if report.is_file() else ([], False)
    except ET.ParseError:
        return [], False


def read_json(path: Path) -> dict | None:
    """The JSON object at `path`, or None where none is or what is there is no whole object (a write its
    killed process cut short, said): no evidence, never a task's end."""
    if not path.is_file():
        return None
    try:
        found = json.loads(path.read_text())
    except json.JSONDecodeError as cut:
        print(f"ci: {path} holds no whole JSON ({cut}): read as none", flush=True)
        return None
    return found if isinstance(found, dict) else None


def read_text(path: Path) -> str | None:
    """`path`'s text stripped, None where it has none."""
    return path.read_text().strip() if path.is_file() else None


def untracked() -> set[str]:
    """The checkout's entries its repository neither tracks nor ignores (none where it is no repository):
    each file, and each such directory as `name/` (an empty one among them)."""
    found: set[str] = set()
    for collapsed in ([], ["--directory"]):
        listed = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", *collapsed, "-z"],
                                capture_output=True, text=True, check=False)
        found |= set(listed.stdout.split("\0")) - {""} if listed.returncode == 0 else set()
    return found


def restored(wrote: set[str], before: set[str], out: Path) -> None:
    """The checkout as its commit holds it again after a process that wrote `wrote` (`tested`'s), so the next
    process runs on the commit's files, not on what this one left (row 3932's review: a file rewriting a
    later file's source, or making a conftest.py or a link under it, ran it green on code the commit does
    not hold): each tracked file it wrote checked out again, and each entry the checkout neither tracks nor
    ignores that was not there before it (`before`, `untracked`) removed, then each directory it made that
    this leaves empty (one imports as a namespace package), but the task's own outputs: its verdict `out`,
    each process's beside it (`out.N`), the runner's files beside each (`SIDECARS`) and its
    artifacts (ARMADA_ARTIFACTS), which outlive it. Each module it checks out loses the bytecode cached for
    it."""
    listed = subprocess.run(["git", "ls-files", "-z", "--", *sorted(wrote)], capture_output=True, text=True,
                            check=False) if wrote else None
    tracked = set(listed.stdout.split("\0")) - {""} if listed and listed.returncode == 0 else set()
    if tracked:
        subprocess.run(["git", "checkout", "-q", "--", *sorted(tracked)], check=True)
    # A restored module's bytecode, which the process that rewrote it may have cached (its source's size and
    # second matching the restored one's), gone too, so the next process compiles the commit's source.
    for name in sorted(each for each in tracked if each.endswith(".py")):
        for cached in (Path(name).parent / "__pycache__").glob(f"{Path(name).stem}.*.pyc"):
            cached.unlink(missing_ok=True)
    artifacts = os.environ.get("ARMADA_ARTIFACTS")
    roots = [Path(artifacts).resolve()] if artifacts else []
    verdicts = out.resolve()
    # Its verdict, each process's numbered one, and the runner's own files beside each (`SIDECARS`, the
    # recorder's children, the set-aside list): no other file sharing the verdict's name (a `<out>.py`).
    own = "|".join(re.escape(name) for name in (*ci.SIDECARS, "lifetime.log.children", "set-aside.json"))
    ours = re.compile(rf"{re.escape(verdicts.name)}(\.\d+)*(\.({own}))?")
    checkout = Path.cwd().resolve()
    emptied: set[Path] = set()
    for made in sorted(ci.untracked() - before):
        # The entry itself, a link among them, not what it names; a directory's own entry (`name/`) aside.
        place = Path(made).parent.resolve() / Path(made).name
        beside = place.relative_to(verdicts.parent).parts[0] if verdicts.parent in place.parents else None
        if made.endswith("/") or any(place == root or root in place.parents for root in roots) or \
                (beside is not None and ours.fullmatch(beside)):
            continue
        Path(made).unlink(missing_ok=True)
        emptied.update(parent for parent in place.parents if checkout in parent.parents)
    for directory in sorted(emptied, key=lambda each: len(each.parts), reverse=True):
        if f"{directory.relative_to(checkout).as_posix()}/" not in before and not any(directory.iterdir()):
            directory.rmdir()
