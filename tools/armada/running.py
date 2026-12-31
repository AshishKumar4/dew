"""A task's run (`task`): its files' pytest processes, watched and recycled, their rows graded, their records
kept, and a site's map and judge environment. Loaded by tools/armada/ci.py by its path (`ci._sibling`), which
hands itself here as `ci`: the names ci.py's code shares are read through it, so one replaced there is
replaced for every caller."""

import contextlib
import dataclasses
import fcntl
import hashlib
import io
import json
import os
import re
import select
import shutil
import signal
import socket
import stat
import subprocess
import threading
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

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
    id named with no split runs what it names, a site too (row 8963: it selected nothing). An option may be
    an installed plugin's (a drawn test's `--hypothesis-seed`, row 19547), so it loads them, as a task's
    pytest, whose arguments are fixed, does not (`invocation.pytest_environment`). Its pytest is stopped past
    `deadline` seconds as a task's is (`stopped_at_deadline`), so a run that hangs says where."""
    site, named = ci.invocation.SITE.fullmatch(split), any("::" in each for each in arguments) and not split
    run = ci.invocation.selected(ci.invocation.pytest_run(python, report), network=False,
                              site=site is not None or named)
    environment = ci.site_child(ci.invocation.pytest_environment(ci.site_environment(site, tests)), site)
    del environment["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]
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
beside its verdict (executed.py). Its map tasks' artifacts feed the judge, so it writes none here."""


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
    spy = Path(f".venv-{python}/bin/py-spy")
    with _console() as console:
        status, output, expired, record, *_ = _run_group(
            command, environment, deadline, ci.session.GRACE, None, spy, console)
        if not expired:
            return status
        root = ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS)
        kept = ci.stalls.kept(root, "targeted", record, time.time() - (time.monotonic() - began),
                              streamed=output)
        console.say(f"\n== past its {deadline:.0f} s deadline, as it stood (kept as {kept.name})\n{record}")
        return status or 1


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
    rows, pending = [], []
    for files, group, held in runs:
        site, public = ci.split_site(group)
        reused, missing = ci.unrun(python, files, public, site, cache, common, network=False, kept=held,
                                   reading=reading)
        rows.extend(reused)
        pending.append((group, missing))
    code, spent, written = 0, "", []
    work = ci.afforded(python, pending, kept, reading, began + deadline)
    for index, (group, left_tests, stale_rows) in enumerate(work):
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
            _say("\n".join([f"RED {found['name']}", *(f"  | {line}" for line in shown)]))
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
    where known, which the queue grades a red site on, beside its own host's (`judge_class`)."""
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
            **({"draw_classes": classes, "judge_class": ci.run_keys.cpu_class()} if classes else {})}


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
    completed (its stages log, STAGES: the units of the plan's that each had `drawn`, else its `look`), which
    the row's record keeps (`record`) and the next plan's first wave draws to where it passed
    (`stopped_sites`); and where they judged two cells of its test or more (each judgement's `site`, its
    test's node id, `test[id]`), each cell's latest (`CELL_STOPS`), which that plan draws each to
    (`site_entries`). Nothing where it completed none (it asked, LATER) or for any other row."""
    if not site or site["start"] is not None or site["inline"] or not ci.stages_file().is_file():
        return {}
    entries = [entry for line in ci.stages_file().read_text().splitlines() if line.strip()
               for entry in [json.loads(line)] if isinstance(entry.get("look"), int)]
    if not entries:
        return {}

    def reached(entry: dict) -> int:
        return entry.get("drawn") or entry["look"]

    cells: dict[str, int] = {}
    for entry in entries:
        _, bracket, cell = entry.get("site", "").partition("[")
        if bracket and cell.endswith("]"):
            cells[cell[:-1]] = max(cells.get(cell[:-1], 0), reached(entry))
    return {ci.STOPPED: max(map(reached, entries)),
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
    its row's name. They are looked up before any test runs, from one reading of the checkout (`Reading`), its
    modules' units those its commit's table holds (`read_tables`): digested again by each task, they took it
    six seconds, a train's thousand tasks two core-hours."""
    kept = kept or {}
    if (token := os.environ.get("DEW_XLA_CACHE_TOKEN")) and "DEW_XLA_CACHE_URL" in os.environ:
        ci.run_keys.read_tables(token, until)
    reading = ci.run_keys.Reading() if reading is None else reading
    rows = [found for name in tests
            if (found := ci.reused(python, name, group, common, network, kept.get(name), reading, named,
                                   inline=inline, replacement=True, held_class=held_class, until=until))]
    if rows:
        classes = ci.reused_classes(network, held_class=held_class)
        _say(f"{len(rows)} files ran green on these inputs on {', '.join(classes)}; their rows are reused")
    return rows


SIDECARS = ("lifetime.log", "collected.json", "junit.xml", "pid")
"""What a task's pytest writes beside its verdict, each `<out>.<sidecar>` (`task_files`): the recorder's log
(its children's in `<log>.children`), collection's record, pytest's report and its process id."""


def task_files(out: Path) -> tuple[Path, Path, Path, Path]:
    """The files beside a task's verdict `out` that its pytest writes, none left from an earlier run: the
    recorder's log of the process's whole life (lifetime.py), its children's beside it, read once the group
    has exited (`record`); how collection found each file (executed.py); pytest's report; and its process
    id, whose stacks are read at its deadline (executed.py, `stalls.dumped`)."""
    log, collection, report, pid = (out.with_name(f"{out.name}.{suffix}") for suffix in ci.SIDECARS)
    for stale in (report, log, collection, pid):
        stale.unlink(missing_ok=True)
    shutil.rmtree(log.with_name(f"{log.name}.children"), ignore_errors=True)
    return log, collection, report, pid


class Finished(NamedTuple):
    """What a task's pytest came to."""
    returncode: int | None
    output: str = ""
    expired: bool = False
    """Whether it passed its deadline."""
    dump: str = ""
    """Its threads' stacks as it did (`stalls.dumped`)."""
    opened: set[str] | None = None
    """The data files it opened (`watched`), None where its group outlived the kill."""
    wrote: Set[str] = frozenset()
    """The checkout's files it wrote (`watched.changed`)."""
    ended: float | None = None
    """When it ended, before what is read, stopped and removed after it; None where no kill ended it."""
    evidence: Mapping[str, Any] = MappingProxyType({})
    """What a red row of it says of its evidence (`watched_pytest`)."""


def ran_pytest(command: list[str], environment: Mapping[str, str], deadline: float, grace: float,
               pid: Path, spy: Path) -> Finished:
    """A task's pytest `command` run to its `deadline`. pytest leads its own process group; its output streams
    through a reader nothing waits on past its end, so a child holding the pipe open cannot keep the verdict
    from being written."""
    # Every data file the task's processes open, held from before pytest starts until its group stopped
    # (`watched`): each is the input of every file the task runs; and every file of the checkout as it stood
    # then, so a file the run wrote is told from one it read alone (`watched.changed`, `record`).
    before = ci.watched.stamps(os.getcwd(), ci.followed.HIDDEN_INPUTS)
    opens = ci.watched.Opens(os.getcwd(), frozenset({str(ci.invocation.DURATIONS)}))
    with _console() as console:
        status, output, expired, dump, left, ended = _run_group(
            command, environment, deadline, grace, pid, spy, console)
    # A process of the group still running may yet open a file: no record of this task keeps a key.
    closed = opens.closed()
    wrote = ci.watched.changed(before, ci.watched.stamps(os.getcwd(), ci.followed.HIDDEN_INPUTS))
    return Finished(status, output, expired, dump, None if left else closed, wrote, ended)


@dataclasses.dataclass
class _Console:
    """Retain every byte. Forward what the launcher can take without waiting for it to read."""
    fd: int
    write: Callable[[memoryview], int]
    output: bytearray = dataclasses.field(default_factory=bytearray)
    sent: int = 0

    def flush(self) -> bool:
        """Whether more can be sent when the launcher becomes writable again."""
        with memoryview(self.output) as buffered:
            while self.sent < len(buffered):
                try:
                    self.sent += self.write(buffered[self.sent:])
                except BlockingIOError:
                    return True
                except (BrokenPipeError, ConnectionResetError):
                    # A launcher that has gone away cannot receive the report. Keep the artifact.
                    self.sent = len(buffered)
        return False

    def say(self, message: str) -> None:
        self.output.extend(f"{message}\n".encode())
        self.flush()

    def relay(self, pipe: io.FileIO, finished: int) -> None:
        """Read through backpressure. At shutdown take the pipe's remaining bytes in one read,
        even if a descendant holds its writer and the last diagnostic has no newline."""
        fd = pipe.fileno()
        os.set_blocking(fd, False)
        capacity = fcntl.fcntl(fd, fcntl.F_GETPIPE_SZ)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        poller.register(finished, select.POLLIN)
        while True:
            ready = dict(poller.poll())
            if fd in ready or finished in ready:
                chunk = pipe.read(capacity)
                if chunk:
                    self.output.extend(chunk)
                elif fd in ready:
                    poller.unregister(fd)
            pending = self.flush()
            if finished in ready:
                return
            if pending:
                poller.register(self.fd, select.POLLOUT)
            elif self.fd in ready:
                poller.unregister(self.fd)


@contextlib.contextmanager
def _console() -> Iterator[_Console]:
    """Do not change the launcher's inherited file status flags or acquire Python's stdout lock.
    A pipe or terminal gets its own open file description. A socket has nonblocking sends.
    A regular file must keep the caller's offset."""
    fd = 1  # The launcher's stdout, even when Python is capturing output in memory.
    mode = os.fstat(fd).st_mode
    if stat.S_ISSOCK(mode):
        with socket.socket(fileno=os.dup(fd)) as sock:
            yield _Console(sock.fileno(), lambda data: sock.send(data, socket.MSG_DONTWAIT))
    elif stat.S_ISFIFO(mode) or os.isatty(fd):
        private = os.open(f"/proc/self/fd/{fd}", os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY)
        try:
            yield _Console(private, lambda data: os.write(private, data))
        finally:
            os.close(private)
    else:
        yield _Console(fd, lambda data: os.write(fd, data))


def _say(message: str) -> None:
    """A supervisor message outside the relay, even when a preceding run filled the launcher's pipe."""
    with _console() as console:
        console.say(message)


def _run_group(command: list[str], environment: Mapping[str, str], deadline: float, grace: float,
               pid: Path | None, spy: Path, console: _Console
               ) -> tuple[int, str, bool, str, bool, float | None]:
    """Run and reap a pytest group: its exit, output, whether it passed `deadline`, how it stood then, whether
    any of it outlived the kill, and when pytest itself ended, whatever it left running and however long its
    stop took, None where no kill ended it. Retain its pipe for the artifact even when pytest captures
    nothing."""
    ended: list[float] = []

    def leader_ended(leader: int, finished: int) -> None:
        """Told by the kernel as pytest itself ends, whoever reaps it and whatever it leaves running, or as
        the run is `finished`: one that outlives its kill may never end."""
        poller = select.poll()
        poller.register(leader, select.POLLIN)
        poller.register(finished, 0)
        if leader in dict(poller.poll()):
            ended.append(time.time())

    expired, dump, spent = False, "", 0.0
    # Each is held from when it is made, and let go last to first: a thread this process may not start leaves
    # neither the group nor a descriptor behind.
    with contextlib.ExitStack() as held:
        finished, signal_end = os.pipe()
        held.callback(os.close, finished)
        finishing = held.enter_context(io.FileIO(signal_end, "wb"))
        done = ci.child_groups.start(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, bufsize=0,
                                     env=dict(environment))
        held.callback(done.stdout.close)
        try:
            if pid is None:
                pid = ci.marked_pid(done.pid)
            reader = threading.Thread(target=console.relay, args=(done.stdout, finished))
            reader.start()
            held.callback(reader.join)
            leader = os.pidfd_open(done.pid)
            held.callback(os.close, leader)
            watcher = threading.Thread(target=leader_ended, args=(leader, finished))
            watcher.start()
            held.callback(watcher.join)
            watcher.join(deadline)
            expired = watcher.is_alive()
            # pytest as it stands at its deadline, before the interrupt below: its threads' activity, every
            # thread's stack and the host it stood on (`stalls.stood`), read within its grace, so a stalled
            # task's whole stop stays inside armada's own timeout (`SETTLE`'s sum).
            if expired:
                reading = time.monotonic()
                dump = ci.stalls.stood(pid, spy, ci.host.state)
                spent = time.monotonic() - reading
        finally:
            # Keep draining through ^C and group shutdown, even if the supervisor itself is interrupted.
            try:
                left = ci.child_groups.stop([done], grace=max(grace - spent, 0.0) if expired else 0.0,
                                            interrupt=signal.SIGINT, settle=ci.SETTLE)
            finally:
                finishing.close()
    if left:
        message = f"processes {left} of the task's group still ran {ci.SETTLE:.0f} s after SIGKILL"
        dump += f"\n{message}"
        console.say(message)
    return (done.returncode, console.output.decode(errors="replace"), expired, dump, bool(left),
            ended[0] if ended else None)


def evidence_name(python: str, tests: list[str], group: str) -> str:
    """The name a run's evidence is kept under among the task's artifacts: the rows it grades, so a task's
    several runs (a GPU lane's) each keep their own."""
    graded = "\n".join(ci.row(python, name, group) for name in tests)
    return f"{python}-{hashlib.sha256(graded.encode()).hexdigest()[:16]}"


def watched_pytest(command: list[str], environment: dict[str, str], deadline: float, grace: float, pid: Path,
                   python: str, name: str, began: float) -> Finished:
    """pytest run as a task runs it (`ran_pytest`), with the task environment's py-spy reading a stalled run's
    stacks (`stalls.dumped`) and a collector outside it reading those of any process of it a signal ends
    (`natives.Capture`), and what a red row of it says of its evidence: its capture's (`Capture.evidence`),
    and among the task's artifacts, named `name`, a stall's record, or a red run's whole output with the
    native stacks where a signal ended it or a process of it (a worker its test started), as one record
    (`stalls.kept`)."""
    spy = Path(f".venv-{python}/bin/py-spy")
    capture = ci.natives.Capture(spy, dict(environment))
    try:
        ran = ci.ran_pytest(command, {**environment, **capture.variables}, deadline, grace, pid, spy)
    finally:
        stacks = capture.stacks()
    root = ci.run_keys.armada_dir("ARMADA_ARTIFACTS", ci.ARTIFACTS)
    signalled = ran.returncode is not None and ran.returncode < 0
    evidence = capture.evidence((ci.read_text(pid) or "") if signalled else None)
    if "natives" in evidence:
        name, record = f"signalled-{name}", f"{ran.dump}\n== native stacks\n{stacks}"
    elif ran.expired:
        record = ran.dump
    else:
        return ran._replace(evidence=evidence)
    kept = ci.stalls.kept(root, name, record, time.time() - (time.monotonic() - began), streamed=ran.output)
    return ran._replace(evidence={**evidence, "artifacts": [str(kept.relative_to(root))]})


def unrun(python: str, tests: list[str], group: str, site: re.Match[str] | None, cache: str, common: str,
          network: bool, kept: Mapping[str, tuple[str, str]] | None = None, reading: "Reading | None" = None,
          publish_by: float | None = None, held_class: str | None = None) -> tuple[list[dict], list[str]]:
    """`tested`'s rows it need not run (reused, no site's map task), and
    the tests it must, from `reading`; a reused row named the commit's, its writes within `publish_by` where
    one is given (`tested`)."""
    named: dict[str, tuple[str, str]] = {}
    # A check-1 site's judge or map task reuses no row of its own: its draws are judged afresh beside
    # them. Only a judge row its plan kept whole (`kept`: found green at its key, every draw's inputs
    # among them) is read here.
    rows = ([] if cache == "off" or (site is not None and not site["inline"] and not kept)
            else ci.reused_rows(python, tests, group, common, network, kept, named, reading,
                                inline=bool(site and site["inline"]),
                                held_class=held_class, until=publish_by))
    tests = [name for name in tests if ci.row(python, name, group) not in {found["name"] for found in rows}]
    # Reused rows publish through the result outbox only where the run keeps records.
    if os.environ.get("DEW_XLA_CACHE_TOKEN") and os.environ.get(ci.RECORDS) != "off":
        for found in rows:
            if found["name"] in named and found["exitCode"] == 0:
                ci.run_keys.result_pointer(found, *named[found["name"]])
    return rows, tests


def write_verdict(out: Path, rows: list[dict]) -> None:
    """Atomically replace `out` with verdict `rows` so readers never see torn JSON, each row that ran naming
    what computed it (host.py's `arithmetic`): a check of rounding red on one is no red of another's."""
    here = ci.digests.host().arithmetic()
    tmp = out.with_name(f"{out.name}.tmp")
    tmp.write_text(json.dumps({"rows": [found if "cached" in found else {**found, "arithmetic": here}
                                        for found in rows]}))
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
    python: str, rows: list[dict], ran: list[dict], out: Path, log: Path,
    common: str, network: bool, began_in: Mapping[str, str | None] | None, recording: bool,
    reads: tuple[set[str] | None, set[str], list[set[str]] | None], ended: float | None,
    publish_by: float | None,
    held_class: str | None, on_local_verdict: Callable[[], None] | None,
) -> None:
    """Persist unit verdict and notify the lane BEFORE `kept_records`, ensuring a failure in either never
    skips later writes or mandatory red revocation. Under trainci's outbox
    (`run_keys.outboxed`) a red's revocation is a request its verdict carries from its first write, which the
    controller answers wherever the task then ends. Nothing is read, hashed or sent before that write: a red
    lost would leave an earlier green standing, where one whose evidence is lost only revokes too much."""
    failure: BaseException | None = None
    reds = ci.run_keys.revocations(python, ran, ci.pinned_classes(), network, held_class) if recording else {}
    if ci.run_keys.outboxed():
        ci.run_keys.requested(python, ran, reds, common)
    try:
        ci.running.write_verdict(out, rows + ran)
        if on_local_verdict is not None:
            on_local_verdict()
    except BaseException as error:
        failure = error
        # No verdict carries its reds' requests: the task begins their epochs itself (`run_keys.revokers`).
        for found in ran:
            found.pop("pending_revocations", None)
    updated = ci.kept_records(
        python, rows, ran, out, log, common, network, began_in, recording,
        reads, reds, ended, publish_by, held_class=held_class,
    )
    if failure is not None:
        raise failure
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
    last: Finished
    earlier: list[ET.Element]
    outputs: list[str]
    segments: int
    first_selected: list[str]
    first_elig: dict[str, Any] = dataclasses.field(default_factory=dict)
    import_skips: set[tuple[str, str]] = dataclasses.field(default_factory=set)


RECORDS = "DEW_RECORDS"
"""Where a task's run is told to keep no record ("off"): a suspect's (ops queue/suspect.sh), whose cache-off
and repeated runs wrote each row's records again on keys a train's run holds."""


PLAIN_RECYCLE_AT = 4 << 30
"""The resident bytes past which a task's pytest ends between two tests and runs the rest in a fresh process
(recycle.py, `ran_in_processes`): a 10 GiB container
holds 4 GiB a process kept beside its next test's 5.2 GiB at most (row 13063's cold cases: 3.5 to 5.2 GiB
each; train 1299's test_contracts_algebra.py#1/5 killed for memory beside its own earlier tests, green
alone), what it holds after glibc returns its free pages (recycle.py's `trimmed`). A test that needs more is
marked `fresh_process` (recycle.py's `FRESH`). Coverage's runs are one process each, its data file whole, and
the census's, whose files' selections a recycle would read as their own."""


def ran_in_processes(base: list[str], environment_of: Callable[[Path | None], dict[str, str]],
                     recycle_at: int | None, root: Path, ends: float, grace: float,
                     files: tuple[Path, Path, Path], named: tuple[str, list[str], str], began: float,
                     aside: Path, out: Path) -> Processes | None:
    """A task's pytest command (`base`, its set-aside and recycling plugins added), run again in a fresh
    process after each that recycle.py ended past `recycle_at` resident (its files beside the task's
    temporary ones in `root`, never in its checkout, whose writes a row's record weighs), the tests each
    reported set aside from the next (progress.py's SET_ASIDE file, `aside`), each on the commit's checkout,
    not what the one before it left (`restored`, beside the task's verdict `out`; row 13000); None where its
    time ran out before its first began. Only a process that ended as recycle.py ends one (pytest's
    interrupted exit, its report holding the test it ended after) is run past: any other end (a crash after
    its report, a kill) is the last. What they opened and wrote is all of theirs."""
    report, pid, collection = files
    python, tests, group = named
    elig_file = root / "eligibility.json"
    tier = os.environ.get(ci.TIER_GPU)
    command = [*base, "-p", "eligibility", *(["-p", "pins", f"--tier-gpu={tier}"] if tier else []),
               *(["-p", "progress", "-p", "recycle"] if recycle_at is not None else [])]
    environment = {**environment_of(aside if recycle_at is not None else None),
                   "DEW_SKIP_ELIGIBILITY": str(elig_file)}
    recycled, selected = root / "recycled", root / "recycle-selected.json"
    if recycle_at is not None:
        aside.write_text("[]")
        environment = {**environment, ci.recycle.RECYCLE_AT: str(recycle_at),
                       ci.recycle.RECYCLED: str(recycled), ci.recycle.SELECTED: str(selected)}
    earlier: list[ET.Element] = []
    outputs: list[str] = []
    last: Finished | None = None
    first_selected: list[str] = []
    first_elig: dict[str, Any] = {}
    import_skips: set[tuple[str, str]] = set()
    captures = []
    recycles = 0
    opens: list[set[str] | None] = []
    writes: set[str] = set()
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
            last = last._replace(expired=True)
            outputs.pop()
            break
        ran: Finished = ci.watched_pytest(command, environment, left, grace, pid, python,
                                          ci.evidence_name(python, tests, group), began)
        last = ran
        opens.append(ran.opened)
        writes |= ran.wrote
        captures.append(ran.evidence)
        provenance = (ci.read_json(collection) or {}).get("import_skips")
        if not recycles:
            first_selected = (ci.read_json(selected) or {}).get("selected", [])
            first_elig = (ci.read_json(elig_file) or {}).get("by_file", {})
        done, _ = ci.reported_cases(report)
        if isinstance(provenance, list):
            import_skips.update((node, reason) for node, reason in provenance)
        else:
            for case in done:
                if case.find("skipped") is not None:
                    node = ci.grading.node_of(case) if case.get("classname") else ci.grading.file_of(case)
                    import_skips.add((node, "skipped without a collection record"))
        stopped = recycled.read_text() if recycled.is_file() else None
        if (ran.expired or stopped is None or ran.returncode != ci.INTERRUPTED
                or stopped not in {ci.grading.node_of(case) for case in done}):
            break
        earlier += done
        outputs.append(ran.output)
        recycles += 1
        ci.restored(ran.wrote, before, out)
        aside.write_text(json.dumps(sorted({ci.grading.node_of(case) for case in earlier})))
    # Its last's result, its output and what it opened and wrote every process's.
    opened = None if None in opens else {path for each in opens for path in each or ()}
    last = last._replace(output="\n".join([*outputs, last.output]), opened=opened, wrote=writes,
                         evidence=ci.natives.combined(captures))
    return ci.Processes(last, earlier, outputs, recycles + 1, first_selected, first_elig, import_skips)


def row_tests(name: str, own: list[ET.Element],
              collection_info: Mapping[str, Any] = MappingProxyType({})) -> dict:
    """Row `name`'s tests, each by its node with its seconds (`tests`): its cases `own`, a run past a
    recycle's earlier ones among them (`ran_in_processes`); those pytest skipped (`skipped`); that they
    are the whole attempt's (`attempt_scope`), as trainci's timings read it; and the post-deselection
    `cpu_eligible`/`device_only` node IDs recorded during collection so fresh and cached rows alike carry
    skip eligibility without re-collecting (rows 14313, 18996)."""
    out: dict[str, Any] = {
        "tests": {ci.grading.node_of(case): float(case.get("time") or 0) for case in own},
        "skipped": sorted({ci.grading.node_of(case) for case in own if case.find("skipped") is not None}),
        "attempt_scope": "full",
    }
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
           network: bool = False, recorded: bool = True,
           variant: str = "", written: list[set[str]] | None = None, recycle_at: int | None = None,
           publish_by: float | None = None, held_class: str | None = None,
           on_local_verdict: Callable[[], None] | None = None) -> int:
    """`task` on the inputs `common` hashes, its pytest under `environ` beside this process's, a green row
    reused as the cache's policy (`policy`) allows. With `network`, the network-marked tests alone, with the
    Hub open, recorded on the network lane's class (`device_class`). A check-1 site's map task
    (`invocation.SITE`) is never reused: its draws, among its artifacts, are what its judge reads. A run that
    is no test of its files (a GPU lane's prepare, `recorded` false) records no row. A process of the files
    under other flags than the lane's (`variant`, a GPU lane's `VARIANTS`) runs the same cut of them, its rows
    and their records named apart (`varied`). `written`: each earlier process's checkout writes;
    `publish_by`: when its records' writes end by."""
    began = time.monotonic()
    ends = began + deadline  # The task's one end: its reuse's lookups, its epochs and its pytest within it.
    site, group = ci.split_site(ci.varied(split, variant))
    if site is not None and site["start"] is None and not site["inline"]:
        held_class = ci.pooled_class(python, tests[0], site["test"], held_class)
    recycle_at = None if site is not None else recycle_at  # A site's task: one test, its draws its artifacts.
    rows, tests = ci.unrun(python, tests, group, site, cache, common, network,
                           publish_by=publish_by, held_class=held_class)
    if not tests:
        _emit_verdict(out, rows, on_local_verdict)
        return 0
    log, collection, report, pid = ci.task_files(out)
    # coverage.py follows the processes the tests start (pyproject.toml's patch), into COVERAGE_FILE.
    measured = [] if coverage is None else ["coverage", "run"]
    environ = environ if coverage is None else {**environ, "COVERAGE_FILE": str(coverage / ".coverage")}
    run = ci.invocation.selected(ci.invocation.pytest_run(python, report, *measured), network,
                                 site is not None)
    # A traced run's rows, timed under tracing, are no rows to reuse, nor the census's; no other read their
    # epochs (`epochs_first`).
    recording = (recorded and coverage is None and not (environ and ci.check1_wire().CENSUS in environ)
                 and os.environ.get(ci.RECORDS) != "off")
    began_in = ci.epochs_first(python, tests, group, common, network, ends, recording, held_class=held_class)
    chosen, beside = cell_selected(tests, split, site)
    with ci.temp_roots.temp_root() as root:
        processes = ci.ran_in_processes(
            [*ci.invocation.pytest_command(run, tests, chosen), *beside],
            lambda aside_at: ci.task_environment(
                environ, site, root, (log, collection, pid), aside_at, network, tests),
            recycle_at, Path(root), ends, grace, (report, pid, collection), (python, tests, group), began,
            out.with_name(f"{out.name}.set-aside.json"), out)
    if processes is None:
        code = ci.unstarted(out, rows, python, tests, group)
        if on_local_verdict:
            on_local_verdict()
        return code
    returncode, output, expired, dump, opened, wrote, ended, evidence = processes.last
    peak = ci.peaks.task_peak(ci.host)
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
        own = [case for case in cases if ci.grading.of(case, name)]
        owner = ci.grading.owning(name)
        red, failed, cause = ci.grading.graded(name, own, terminal, counts.get(owner, {}),
                                               reported, returncode, deadline if expired else None,
                                               running, pid.is_file(), running,
                                               processes.first_selected if processes.segments > 1 else None,
                                               [(node, reason) for node, reason in processes.import_skips
                                                if node == owner or ci.grading.holds(name, node)])
        unobserved, seconds = name not in shares, shares.get(name, 0.0)
        ran.append({"name": ci.row(python, name, group), "exitCode": 1 if red else 0, "seconds": seconds,
                    "output": "\n".join(red + ([dump[:12000]] if dump else [])
                                            + ([output[-12000:]] if red else [])),
                    **(evidence if red else {}),
                    **({"first_failure": failed[0][2].get("message") or ""} if failed else {}),
                    **({"unobserved": True} if unobserved else {}),
                    **({"signal": -returncode} if red and not expired and returncode is not None
                       and returncode < 0 else {}),
                    **ci.row_tests(name, own, elig_counts.get(owner, {})),
                    **({"cold": cold} if (cold := sorted(set(ci.grading.compiled_cold(own)))) else {}),
                    "ynn_switched": ci.grading.ynn_switched(own), "cells": ci.grading.flow_cells(own),
                    **({"peak": peak, "peak_scope": "task"} if peak is not None else {}),
                    **judging(python, name, site, ci.row(python, name, group if site else ""), seconds),
                    **cause, **ci.asked(site), **ci.stopped(site)})
    _record_and_flush(
        python, rows, ran, out, log, common, network, began_in, recording,
        (opened, set(wrote), written), ended, publish_by,
        held_class, on_local_verdict,
    )
    return 0


def kept_records(python: str, rows: list[dict], ran: list[dict], out: Path, log: Path,
                 common: str, network: bool, began_in: Mapping[str, str | None] | None, recording: bool,
                 reads: tuple[set[str] | None, set[str], list[set[str]] | None],
                 reds: Mapping[str, tuple[str, dict[str, str]]], ended: float | None,
                 until: float | None = None, held_class: str | None = None) -> bool:
    """A task's graded rows `ran`, whose pytest ended at `ended`, where it is `recording`, recorded
    (`run_keys.record`), its reds' epochs begun by the names in `reds` (`run_keys.revocations`), with what its pytest read (`log`: its executed
    log; `reads`: what it opened, what it wrote, and each earlier process's checkout writes, `written`, which
    it adds its own to whether it records or not), `out` written again where a green row says what it
    publishes (`run_keys.result_pointer`). A row run in more than one process is keyed by what all of them ran
    and read (`ran_in_processes`). Its records' reads and writes within `until` where one is given. Returns
    whether `out` changed."""
    opened, wrote, written = reads
    carried = wrote.union(*(written or []))
    if written is not None:
        written.append(wrote)
    if recording:
        ci.run_keys.record(python, ran, log, common, network, opened, carried, began_in, until, reds=reds,
                           ended=ended, held_class=held_class)
    if any("result_pointer" in found for found in ran):
        ci.running.write_verdict(out, rows + ran)
        return True
    return False


INTERRUPTED = 2
"""pytest's exit where a plugin stopped its session (`session.shouldstop`, pytest's ExitCode.INTERRUPTED)."""


def task_environment(environ: Mapping[str, str], site: re.Match[str] | None, root: str,
                     files: tuple[Path, Path, Path], aside: Path | None, network: bool,
                     tests: Sequence[str] = ()) -> dict[str, str]:
    """The environment of the pytest `tested` starts under `environ` over test files `tests`: its task's
    `files` (`task_files`: the recorder's log, collection's and its process id), its temporary root `root`,
    and `aside`, the tests a run past a recycle sets aside, where it recycles; with `network`, the Hub
    open."""
    log, collection, pid = files
    return ci.site_child(ci.invocation.pytest_environment({
        **environ, **ci.site_environment(site, tests), "DEW_EXECUTED_LOG": str(log),
        "PYTEST_DEBUG_TEMPROOT": root,
        "DEW_COLLECTED": str(collection), "DEW_PYTEST_PID": str(pid),
        "DEW_STACKS_READER": str(os.getpid()), ci.run_keys.RAN: "",
        **({ci.progress.SET_ASIDE: str(aside)} if aside else {})}, network=network), site)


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
        _say(f"ci: {path} holds no whole JSON ({cut}): read as none")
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


def restored(wrote: Set[str], before: set[str], out: Path) -> None:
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
