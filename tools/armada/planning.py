"""The plan (`plan`): the rows a run keeps from a green run on exactly its inputs, a check-1 site's map tasks
and judge, the collect entries, and what a task affords of the rows it kept. Loaded by tools/armada/ci.py by
its path (`ci._sibling`), which hands itself here as `ci`: the names ci.py's code shares are read through it,
so one replaced there is replaced for every caller."""

import concurrent.futures
import dataclasses
import functools
import hashlib
import json
import math
import os
import pickle
import signal
import sys
import tempfile
import threading
import time
import traceback
from collections import Counter
from collections.abc import Callable, Collection, Container, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, NoReturn, TypeGuard

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


if TYPE_CHECKING:
    from costs import Cost, Mark
    from cuts import Imputed
    from run_keys import Reading


CLASSES = ("GenuineIntel-6-106", "AuthenticAMD-25-17", "AuthenticAMD-25-1", "AuthenticAMD-26-2",
           "GenuineIntel-6-173", "GenuineIntel-6-207")
"""The CPU classes CI's tasks land on where .armada.json pins none (the train CI's A10s, and the GitHub
runners its stateless shards run on), as `cpu_class` names them: a row green on any of them is reused on any
(a GPU/TPU library's CI is held by no CPU model), each row still recorded under the class it ran on. A class
its tasks land on that is not here records rows no plan finds, which then run again each train."""


CPU_CLASSES = "DEW_CPU_CLASSES"
"""Comma-separated CPU classes admitted for result-cache reuse (empty for none), overriding
`.armada.json` and `CLASSES` when a runner isolates verdicts per host `cpu_class`."""


def pinned_classes() -> list[str]:
    """The CPU classes a row's green run is looked up under: `CPU_CLASSES` when explicitly set by the runner,
    else those .armada.json pins its tasks to (task.cpu, one or a list), as `cpu_class` names them, else every
    class CI's tasks land on (CLASSES); none where the tasks run on a CUDA lane, whose class (`device_class`)
    the plan cannot know."""
    if "cuda" in os.environ.get("JAX_PLATFORMS", "").split(","):
        return []
    if (explicit := os.environ.get(CPU_CLASSES)) is not None:
        return [item.strip() for item in explicit.split(",") if item.strip()]
    config = Path(".armada.json")
    if not config.is_file():
        return []
    cpu = json.loads(config.read_text()).get("task", {}).get("cpu")
    if not cpu:
        return list(ci.CLASSES)
    return [f"{each['vendor']}-{each['family']}-{each['model']}" for each in
            ([cpu] if isinstance(cpu, dict) else cpu)]


class KeyCoverage:
    """Intersection of the named inputs in observed ordinary green records, not an inference about missing rows."""

    def __init__(self) -> None:
        self.parts: set[str] | None = None
        self.rows = 0
        self.lock = threading.Lock()

    def observe(self, parts: Collection[str] | None, rows: int = 1) -> None:
        """The inputs `parts` that `rows` records each name, and none of them others."""
        if parts is None:
            return
        with self.lock:
            if self.parts is None:
                self.parts = set(parts)
            else:
                self.parts.difference_update([part for part in self.parts if part not in parts])
            self.rows += rows


def input_path(part: str) -> str | None:
    """Physical file behind a literal or code-unit input; synthetic limits and lookup names are not files."""
    path = part.removeprefix("shared: ").partition("::")[0]
    return path if path.startswith(("src/", "tests/", "tools/", "locks/")) or path in ci.SHARED or path in (
        ".armada.json", ".python-version") else None


def _primary_miss(reasons: Sequence[str]) -> str:
    """Prefer an active class's concrete miss reason over an inactive class lacking a shared epoch."""
    return next((why for why in reasons if why != ci.records.MISSED["shared"]), reasons[0])


def _primary_change(diffs: Sequence[list[str]]) -> list[str]:
    """Prefer a class on these shared inputs over an inactive class whose record predates them."""
    if (same_shared := next((parts for parts in diffs
                             if parts and not any(part.startswith("shared: ") for part in parts)), None)) is not None:
        return same_shared
    unrecorded = {ci.run_keys.UNRECORDED, "shared: " + ci.run_keys.UNRECORDED}
    return next((parts for parts in diffs if parts and not set(parts) <= unrecorded), diffs[0])


LOOKED_AT_ONCE = 32
"""How many rows a plan looks up at once in the R2 Worker's store (`looking`), whatever processes they are
dealt over: more made its reads time out, each a row said not read, and run (2026-12-22: 240 at once, 20 rows
of a plan)."""
EACH_AT_ONCE = 4
"""The rows one process looks up at once, a thread each: a lookup waits on the store about four times as long
as it computes (2026-12-22: a plan of 4,003 entries on one thread waited 307 s and computed 79), so four keep
a process computing, and more only wait for its interpreter."""
FILES_AT_ONCE = 16
"""As many, where the store is files: a lookup on a mount waits a hundred times as long as it computes, and
eight processes read 138 records a second at four each, 256 at 16 and 268 at 32 (2026-12-30, Modal's
Volume, 135 KB a record)."""


def _over_processes(work: Callable[[list[tuple[str, str]]], tuple], rows: list[tuple[str, str]],
                    most: float = math.inf) -> list[tuple]:
    """`work` over `rows` dealt to as many processes as this one may use CPUs, `most` at most, each given
    `EACH_AT_ONCE` of them at least: a row's key is hashed in Python, a thread
    at a time however many there are (2026-12-22: a plan's 32 threads kept 1.1 of its node's 30 cores busy
    for 80 of its 115 s). Each is forked from this one as it stands, which runs no other thread then, and
    leaves what its share came to in a file, in Python's own types: no import finds this module's, which `ci`
    loads by its path. A pipe to each is more than the 1,024 files a process may open where a machine has 360
    CPUs. Rows enough for one process stay in this one."""
    host = ci.digests.host()
    count = int(min(host.cgroups().usable_cpus(root=host.cgroup_root()), most,
                    math.ceil(len(rows) / EACH_AT_ONCE)))
    if count <= 1:
        return [work(rows)]
    with tempfile.TemporaryDirectory() as shares:
        answers = [Path(shares, str(at)) for at in range(count)]
        running: list[int] = []
        # From the first child made to the last reaped an interrupt waits, and is waited for beside their ends:
        # one that came between a child's end and its note left the others running, and as another error.
        stops = {each for each in (signal.SIGINT, signal.SIGTERM) if signal.getsignal(each) != signal.SIG_IGN}
        before, came = signal.pthread_sigmask(signal.SIG_BLOCK, ()), None
        try:
            signal.pthread_sigmask(signal.SIG_BLOCK, {*stops, signal.SIGCHLD})
            for at, answer in enumerate(answers):
                if (child := os.fork()) == 0:
                    _answered(work, rows[at::count], answer, stops, before)
                running.append(child)
            # Ended and not reaped: its number is no other process's until all are, at once.
            ended = os.WEXITED | os.WNOWAIT | os.WNOHANG
            while came not in stops and any(os.waitid(os.P_PID, child, ended) is None for child in running):
                told = signal.sigtimedwait({*stops, signal.SIGCHLD}, 1)
                came = None if told is None else told.si_signo
        finally:
            for child in running:
                os.kill(child, signal.SIGKILL)
            exits = [os.waitstatus_to_exitcode(os.waitpid(child, 0)[1]) for child in running]
            signal.pthread_sigmask(signal.SIG_SETMASK, before)
        if came is not None and came in stops:
            signal.raise_signal(came)
        if any(exits):
            raise RuntimeError(f"processes of the plan's lookups exited {sorted(set(exits) - {0})} with no "
                               "answer: their errors are above")
        return [pickle.loads(answer.read_bytes()) for answer in answers]


def _answered(work: Callable[[list[tuple[str, str]]], tuple], some: list[tuple[str, str]],
              answer: Path, stops: set[signal.Signals], mask: set[int | signal.Signals]) -> NoReturn:
    """A forked process's whole life: `work` over `some`, pickled at `answer`; its error told where it raised,
    if anything reads it.
    It ends at one of `stops` where it stands, `mask` its signals' again: an interrupt raised here, as in the
    plan, would come out in the plan's own code, which ends the other processes and takes their answers."""
    code = 1
    try:
        for each in stops:
            signal.signal(each, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        answer.write_bytes(pickle.dumps(work(some)))
        code = 0
    finally:
        try:
            if code:
                traceback.print_exc()
            sys.stderr.flush()
        finally:
            os._exit(code)


def looking(token: str) -> tuple[float, int]:
    """The processes that may look rows up at once with the store's `token`, and how many each: what the
    Worker answers in time (`LOOKED_AT_ONCE`), and as many as there are where the store is files, whose every
    call is a process's own work (2026-12-30: eight took 415 s over a plan's reads, each a core's whole
    time), `FILES_AT_ONCE` each."""
    files = isinstance(ci.run_keys.store(token), ci.records.r2.FileStore)
    return (math.inf, FILES_AT_ONCE) if files else (LOOKED_AT_ONCE // EACH_AT_ONCE, EACH_AT_ONCE)


def prepared() -> "Reading":
    """The plan's one reading of the checkout, which the key of each row and site of every Python reads its
    inputs from: each Python file of src/, tests/ and tools/ read once and digested once, but those whose text
    its commit's table or its mainline's holds (`run_keys.digest_table`), over as many processes as this one
    may use CPUs, before those the lookups are dealt to are forked from it; and what this checkout's texts are
    digested to kept for its commit's tasks (2026-12-30: six times a plan, for each Python's rows and sites,
    every file was read and the table fetched, and each process digested what it lacked)."""
    writes = os.environ.get("DEW_XLA_CACHE_TOKEN")
    keep = ci.run_keys.digest_table(writes or os.environ[ci.READ_TOKEN])
    digests, reading = ci.digests, ci.run_keys.Reading()
    files = {str(path): path.read_bytes() for root in ("src", "tests", "tools")
             for path in Path(root).rglob("*.py")}
    texts = {path: hashlib.sha256(data).digest() for path, data in files.items()}
    lacked = {text: path for path, text in texts.items() if text not in digests.DIGESTS}

    def made(some: list[tuple[str, str]]) -> tuple:
        return tuple((texts[path], *digests.digested(files[path], path)) for path, _ in some)

    for each in _over_processes(made, [(path, "") for path in lacked.values()]):
        digests.DIGESTS.update({text: digests.Digested(*made) for text, *made in each})
    for text in digests.DIGESTS.keys() - texts.values():
        del digests.DIGESTS[text]
    # What a module's `from` imports find of the others (`digests.found`) is this checkout's.
    digests.TEXTS.clear()
    digests.TEXTS.update({os.path.abspath(path): text for path, text in texts.items()})
    digests.finished.cache_clear()
    if writes:
        keep()
    for path, text in texts.items():
        held = digests.DIGESTS[text]
        reading.modules[path] = text if held.units is None else digests.finished(os.path.abspath(path), text)
        reading.parts[f"{path}{ci.followed.CODE}{ci.followed.WHOLE}"] = held.code
    return reading


def unlooked() -> str | None:
    """Why this plan can look no row up in the test cache, or None where it can: it holds the read token and
    the store's address, and names a class its tasks run on."""
    return ("no read token" if not os.environ.get(ci.READ_TOKEN) else
            "no cache endpoint" if "DEW_XLA_CACHE_URL" not in os.environ else
            "no class the tasks run on" if not ci.pinned_classes() else None)


def reusable(python: str, rows: list[tuple[str, str]], common: str, missed: dict[str, int],
             changed: dict[str, float] | None = None, weights: Mapping[tuple[str, str], float] | None = None,
             alone: dict[str, float] | None = None,
             impact: dict | None = None, proved: dict[str, dict] | None = None,
             reading: "Reading | None" = None) -> dict[tuple[str, str], str]:
    """The rows of `rows` (each a file and its group, "" for the whole file) that ran green on exactly these
    inputs (`common`, and each file's own, `fresh`) on any class the tasks run on (`pinned_classes`),
    which a task of theirs could land on, read at plan time with the cache's read token (`READ_TOKEN`): a
    task of their own would only look each up and exit. A heavy file's groups are rows like any other,
    each looked up by its own (2026-10-30: the plan looked up whole files alone, and a docs-only change's
    1,034 green groups of heavy files each booted a container to read its record). Each with where its
    green run is kept (`green_key`'s class and key, `session.KEPT_AT`'s token), which the plan hands the
    task that holds it, so no run of another commit replacing a row's last record between plan and task
    can hide it (2026-10-30: a kept task found 23 of its 259 files and ran the rest). None where the plan
    has no token or no class (a lane run with most files unchanged booted a
    container a task; the suite pinned to 25/17 and 26/17). Why each other row was not,
    counted in `missed` (`green_record`'s word); and, where `changed` is given, what changed for it since its
    last run (`green_record`'s `changed`, its first class's), each by the seconds of the rows it reran
    (`weights`, a row's planned seconds, one where none is given). `proved`, where given, takes each kept row
    by its name, as its green run left it (`hit_row`), for a caller that would else read every one again
    (2026-12-25: 1,275 of a warm plan's 8,638 reads, 0.8 of its 2.8 GB). `reading`, the plan's (`prepared`),
    is given what the lookups' processes find of the checkout, for the lookups after them."""
    # A lookup the plan cannot make is said, each row counted under why (2026-12-13: a plan with no read token
    # kept nothing and said nothing).
    if refused := unlooked():
        if rows:
            missed[refused] = missed.get(refused, 0) + len(rows)
        return {}
    token, held = os.environ[ci.READ_TOKEN], ci.pinned_classes()
    most, at_once = looking(token)
    mine: Reading = ci.run_keys.Reading() if reading is None else reading
    known = frozenset(mine.parts)

    def looked(some: list[tuple[str, str]]) -> tuple:
        """The rows of `some` kept, and each one's misses, changes and probes; what the kept records name in
        common, and of how many (`KeyCoverage`); and the parts of keys `reading` found here."""
        coverage = KeyCoverage()
        greens: dict[str, dict] = {}
        misses: dict[tuple[str, str], list[str]] = {each: [] for each in some}
        changes: dict[tuple[str, str], list[list[str]]] = {each: [] for each in some}
        probes: dict[tuple[str, str], list[dict[str, str]]] = {each: [] for each in some}

        def hit(each_row: tuple[str, str]) -> str | None:
            name, group = each_row
            # An unplaced lookup proves the exact current-epoch green once on `mine`.
            found = ci.green_record(python, name, group, common, token, held, mine, misses[each_row],
                                    changes[each_row], probes[each_row], placed=False)
            if found is None:
                return None
            exact, each = found
            if impact is not None and not ci.invocation.SITE.fullmatch(group):
                coverage.observe(exact.get("parts"))
            greens[ci.row(python, name, group)] = hit_row(exact, each, None)
            return f"{each}:{exact['key']}"

        with concurrent.futures.ThreadPoolExecutor(at_once) as pool:
            kept = {each: at for each, at in zip(some, pool.map(hit, some), strict=True) if at}
        found = {path: part for path, part in mine.parts.items() if path not in known}
        return kept, misses, changes, probes, coverage.parts, coverage.rows, greens, found

    kept: dict[tuple[str, str], str] = {}
    misses: dict[tuple[str, str], list[str]] = {}
    changes: dict[tuple[str, str], list[list[str]]] = {}
    probes: dict[tuple[str, str], list[dict[str, str]]] = {}
    coverage = KeyCoverage()
    for each_kept, each_misses, each_changes, each_probes, parts, observed, greens, read in _over_processes(
            looked, rows, most):
        kept.update(each_kept)
        mine.parts.update(read)
        if proved is not None:
            proved.update(greens)
        misses.update(each_misses)
        changes.update(each_changes)
        probes.update(each_probes)
        coverage.observe(parts, observed)
    found = {each: kept[each] for each in rows if each in kept}
    primary_changes = {row: [_primary_change(diffs)] for row, diffs in changes.items() if diffs}
    if impact is not None:
        ordinary = [r for r in rows if not ci.invocation.SITE.fullmatch(r[1])]
        misses_by_file: Counter[str] = Counter()
        for row in ordinary:
            if row not in found and (why := primary_changes.get(row)):
                misses_by_file.update({path for part in why[0] if (path := input_path(part)) is not None})
        impact.update(planned=len(ordinary), kept=sum(r in found for r in ordinary), observed=coverage.rows,
                      universal_files=sorted({path for part in coverage.parts or () if (path := input_path(part))}),
                      missed_by_file=dict(misses_by_file),
                      placement_deferred=[ci.row(python, *r) for r in ordinary
                                          if r not in found and PLACEMENT in misses.get(r, [])])
    missed.update(Counter(_primary_miss(misses[e]) for e in rows if e not in found))
    if changed is not None:
        unkept = [each for each in rows if each not in found]
        ci.run_keys.tally_changes(unkept, primary_changes, weights or {}, changed, alone)
        print(*ci.run_keys.probe_misses(python, unkept, probes), sep="", end="", file=sys.stderr)
    return found


class Stop(NamedTuple):
    """Where a check-1 site's judge last passed (`stopped_sites`): the latest look of its judgements
    (`STOPPED`), and each of its test's cells' by its parameter id (`CELL_STOPS`), none where it judged
    one."""

    look: int
    cells: Mapping[str, int] = {}


def stopped_sites(python: str, sites: Sequence[tuple[str, str]]) -> dict[tuple[str, str], Stop]:
    """The check-1 sites of `sites` (each its file and test) by the look their judge's last run on a class the
    tasks run on (`pinned_classes`) passed at (`STOPPED`), and each cell's (`CELL_STOPS`), the later look of
    the two classes whose judge ran last (its record's `at`), which the plan's first wave then draws to
    (`costs.waves_of`, `site_entries`): the latest of every class's kept one's 2,560 of the morning for each
    of the day's trains, whose judges all passed at 512 on another (over 2,687 judgements of 2026-12-30,
    168,000 units past the stop and 49 looks short of it, by the two 105,000 and 74). Read with the
    plan's read token from each class's last-run record (`record_key`, whatever inputs it ran on and whatever
    its key), apart from reuse, which it never grants. A red judge's stop says nothing of where its site
    passes once mended (2026-12-30: three sites red at their last look were drawn whole in each train after,
    106,000 of one's 138,000 CPU-seconds of draws, where 128 to 1,280 of 2,880 units decided them). A site no
    class's record names a passing stop of, a record or field missing, or a Worker that did not answer, draws
    its first look first."""
    token, held = os.environ.get(ci.READ_TOKEN), ci.pinned_classes()
    if not sites or not token or not held or "DEW_XLA_CACHE_URL" not in os.environ:
        return {}
    most, at_once = looking(token)

    def looked(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    def stop(site: tuple[str, str]) -> tuple[int, dict[str, int]]:
        found = [ci.recorded(ci.record_key(python, ci.row(python, *site), each), token) for each in held]
        green = [record for record in found if record is not None and record["row"]["exitCode"] == 0]
        rows = [record["row"] for record in sorted(green, key=lambda record: record.get("at", 0.0))[-2:]]
        cells: dict[str, int] = {}
        for row in rows:
            for cell, look in (row.get(ci.CELL_STOPS) or {}).items():
                if looked(look):
                    cells[cell] = max(cells.get(cell, 0), look)
        return max((row[ci.STOPPED] for row in rows if looked(row.get(ci.STOPPED))), default=0), cells

    def stops(some: list[tuple[str, str]]) -> tuple:
        with concurrent.futures.ThreadPoolExecutor(at_once) as pool:
            return tuple(zip(some, pool.map(stop, some), strict=True))

    return {site: Stop(look, cells) for each in _over_processes(stops, list(sites), most)
            for site, (look, cells) in each if look}


PLACEMENT = "awaiting the executing task's resource limits"
UNIFORM_LIMITS = "DEW_UNIFORM_LIMITS"
"""Comma-separated limit names (`followed.LIMITS.values()`) the runner guarantees identical across the
planner, kept-row tasks, and executing tasks (e.g. `limit:memory` where task cgroups set no MemoryMax).
Any other observed limit defers reuse until the executing task runs on its actual cgroup."""


def deferred_limits() -> set[str]:
    """The observed cgroup limits that defer plan-time and kept-bundle reuse to the executing task."""
    uniform = {item.strip() for item in os.environ.get(UNIFORM_LIMITS, "").split(",") if item.strip()}
    return set(ci.run_keys.followed.LIMITS.values()) - uniform


def usable_record(record, *, placed: bool, inline: bool, why: list[str] | None = None,
                  epoch: Callable[[], str | None] | None = None) -> TypeGuard[dict]:
    """A planner has no destination cgroup, save any limit `UNIFORM_LIMITS` declares invariant across tasks;
    nor has any lookup its draws' (`run_keys.site_inputs`), which run in tasks of their own. An inline site
    owns its draws; a pooled row does not."""
    if record is None or record.get("depends") is None:
        return False
    if any(limit in (record.get("drew") or ()) or not placed and limit in record["depends"]
           for limit in deferred_limits()):
        if why is not None and epoch is not None and record.get("key") and ci.standing(record, epoch()):
            why.append(PLACEMENT)
        return False
    return not inline or bool(record["row"].get("inline"))


def green_record(python: str, name: str, split: str, common: str, token: str, classes: list[str],
                 reading: "Reading | None", why: list[str],
                 changed: list[list[str]] | None = None,
                 probed: list[dict] | None = None, *, placed: bool = True,
                 inline: bool = False, until: float | None = None) -> tuple[dict, str] | None:
    """The record of test file `name`'s row (in `split`'s group) that ran green on exactly these inputs on one
    of `classes`, the first found, with its class; else None. The plan (`reusable`) and a task (`reused`) read
    it alike, from one reading of the inputs (`Reading`). A row's key hashes the inputs its run executed, so
    these inputs are keyed with the executed set of the last run on these shared inputs: its own record where
    its key holds here, else the green run of exactly that key (`green_key`), whatever ran since; and where
    neither holds, with the set of main's own run of it at this checkout's main (`mainline`, `main_key`),
    which a lane's later run on its branch re-recording the row hides from the last record (a
    walk over each row's earlier sets found it, at about seven reads a row, 139 s of a plan;
    two reads now). A hit is sound: its key equals a green run's only where every input that run executed,
    its units among them, holds here what it held then. A miss says why in `why`, a class at a time
    (records.py's `MISSED`), and, where `changed` is given, what changed since its last run: every one of its
    key's parts that differ (`run_keys.changed_parts`), or of what every row shares where no class has a run
    on these shared inputs, `shared: ` before its name; and in `probed`, a probe its sole change, both answers
    stated (`run_keys.probe_miss`).

    The shared store gives 450 reads a second, however many ask (2026-12-24: 57 of a plan's 66 s went to
    20,476 of them), so one listing names the classes the row ran on, and each is asked only what can change
    its answer: its epoch once a green run may stand in it, and no green run whose key is known not to hold
    here."""
    reading = ci.run_keys.Reading() if reading is None else reading
    place = ci.row(python, name, split)
    base = os.environ.get("DEW_GRADED_RESULT_BASE") or ci.mainline()
    try:
        ran = ci.records.ran_on(python, place, common, token, until=until)
    except ci.Unread:
        why.append(ci.records.MISSED["unread"])
        return None

    def on(each: str) -> dict | None:
        """The green record of a run on class `each` that stands here, if any."""
        found = ci.recorded(ci.record_key(python, place, each, common), token, until=until)
        epoch = functools.cache(lambda: ci.epoch(python, place, each, common, token, until)[0])
        # The last run's inputs hashed once: its own key where fresh (`fresh`), else the green run of exactly
        # these, kept by that key (`green_key`) whatever ran since; why it was not, the class's word.
        admitted = usable_record(found, placed=placed, inline=inline, why=why, epoch=epoch)
        parts = ci.run_keys.record_parts(name, split, found, reading) if admitted else None
        key = None if parts is None else ci.run_keys.hashed(common, parts)
        why.append("task placement or inline provenance required" if found and not admitted
                   else ci.records.missed(found, key, epoch() if found and key == found["key"] else None))
        if found is None:
            return None
        if changed is not None and why[-1] == ci.records.MISSED["inputs"]:
            changed.append(ci.run_keys.changed_parts(found.get("parts"), ci.run_keys.part_digests(parts)))
            if probed is not None and (miss := ci.run_keys.probe_miss(changed[-1], found, parts or [])):
                probed.append(miss)

        def stands(record: dict | None, at: str) -> TypeGuard[dict]:
            return (usable_record(record, placed=placed, inline=inline, why=why, epoch=epoch)
                    and (at == key and (record["depends"], record.get("drew")) == (
                        found["depends"], found.get("drew"))
                         or ci.run_keys.kept_key(common, name, split, record, reading) == at)
                    and _valid_green(record, place, at, epoch(), placed=placed, inline=inline,
                                     lookup=(each, token, reading), until=until))

        def green(at: str) -> dict | None:
            return ci.recorded(ci.green_key(python, place, each, at), token, until=until)

        if key is not None:
            if (placed and os.environ.get("DEW_PUBLISH_RESULT_POINTERS") != "1" and key == found["key"]
                    and stands(found, key)):
                return found
            if stands(kept := green(key), key):
                return kept
        # The last green run on these shared inputs, where the last run, a red, executed another set: named
        # by its key alone (`last_green_key`), read where every green is (`green_key`), and standing where
        # every red since it ran on inputs some part of which differs here (`outlasts`).
        asked = {key, found["key"]}
        hint = (ci.recorded(ci.last_green_key(python, place, each, common), token, until=until)
                if found["key"] is None else None)
        last_key = hint.get("key") if isinstance(hint, dict) else None
        if isinstance(last_key, str) and last_key not in asked:
            if stands(last := green(last_key), last_key):
                return last
            asked.add(last_key)
        # A direct-main gate has no result of its own yet. Its last graded ancestor is the lookup hint;
        # the epoch, executed inputs and key still decide the hit.
        named = {} if base is None else ci.recorded(
            ci.main_key(base, python, place, each), token, until=until,
        ) or {}
        if named and named["key"] not in asked and stands(main_run := green(named["key"]), named["key"]):
            return main_run
        return None

    for each in classes:
        if each not in ran:
            why.append(ci.records.MISSED["shared"])
            continue
        try:
            if (record := on(each)) is not None:
                return record, each
        except ci.Unread:
            why.append(ci.records.MISSED["unread"])
    if changed is None or not ran.isdisjoint(classes):
        return None
    for each in classes:
        # What every row shares, and the row's own parts at the same boundary: its last run's executed
        # set read here against the parts that run kept, so a shared change and an edit of the row's
        # own files at once name both. Where that run kept neither, its own change is unknown
        # (`run_keys.UNRECORDED`), and no part is its sole one.
        last = ci.recorded(ci.record_key(python, place, each), token, until=until) or {}
        unrecorded = last.get("parts") is None or not usable_record(last, placed=placed, inline=inline)
        own = ([ci.run_keys.UNRECORDED] if unrecorded else
               ci.run_keys.changed_parts(last["parts"], ci.run_keys.part_digests(
                   ci.run_keys.record_parts(name, split, last, reading))))
        changed.append(["shared: " + part for part in ci.run_keys.changed_parts(
            last.get("shared"), ci.run_keys.SHARED_PARTS.get(common, {}))] + own)
        if not unrecorded:
            break
    return None


def reused_classes(network: bool = False, *, held_class: str | None = None) -> list[str]:
    """The classes whose green rows a task on this host reuses: every class the plan looked rows up under
    (`pinned_classes`), as it counted a row green on any of them reusable (`reusable`), so the task holding
    the files it kept reuses them wherever it lands; this host's class first where it is none of them, or
    strictly this host's class alone when `CPU_CLASSES` isolates verdicts by host class."""
    own = ci.run_keys.device_class(network) if held_class is None else held_class
    held = ci.pinned_classes()
    if not network and os.environ.get(CPU_CLASSES) is not None:
        return [own] if own in held else []
    return held if own in held else [own, *held]


def _valid_green(record, place: str, key: str, epoch: str | None, *, placed: bool,
                 inline: bool, lookup: "tuple[str, str, Reading | None] | None" = None,
                 until: float | None = None) -> TypeGuard[dict]:
    """Whether `record` is a standing, admitted green for `place` at `key` on `epoch`: recorded in it,
    or, where `lookup` (its class, the cache's token, the reading) is given, in an earlier one every red
    since outlasts; its draws its class's where verdicts are isolated by class (`drawn_on`).
    """
    return (isinstance(record, dict) and isinstance(record.get("row"), dict)
            and usable_record(record, placed=placed, inline=inline) and record.get("key") == key
            and record["row"].get("name") == place and record["row"].get("exitCode") == 0
            and drawn_on(record, place, None if lookup is None else lookup[0])
            and (ci.standing(record, epoch)
                 or (lookup is not None
                     and outlasts(record, epoch, place, *lookup, placed=placed, until=until))))


def drawn_on(record: dict, place: str, held: str | None) -> bool:
    """Whether green `record` of row `place` holds class `held`'s draws alone where verdicts are isolated by
    host class (`CPU_CLASSES`): a check-1 site judge's pools draws of whichever class its map tasks ran on,
    and its record is kept under theirs where they ran on one, else under its own host's (`pooled_class`), so
    the classes its draws ran on (`draw_classes`) must be `held` alone, none named a miss. A site run inline (its row `inline`) drew
    on its own host; it, any other row, or any green where verdicts are not isolated, stands as it is."""
    if os.environ.get(CPU_CLASSES) is None:
        return True
    site = ci.invocation.SITE.fullmatch(ci.parsed_row(place)[2])
    if site is None or site["start"] is not None or record["row"].get("inline"):
        return True
    classes = record["row"].get("draw_classes")
    return held is not None and isinstance(classes, list) and bool(classes) and set(classes) <= {held}


def outlasts(record: dict, epoch: str | None, place: str, held: str, token: str,
             reading: "Reading | None", *, placed: bool, until: float | None = None) -> bool:
    """Whether green `record` of row `place`, recorded in an earlier epoch than `epoch`, still stands:
    each red that began an epoch since (`records.Epoch.reds`) ran on inputs some part of which differs
    here, as that red kept them (`records.red_key`), so none of them ran on what this green ran on. A red
    of another tree's change (a train's breaking head) never revokes main's green, where a red on these
    inputs, whatever path it took (a flaky test's early exit), a red that kept nothing, or one past the
    chain, still does, as does a red whose evidence names no input this lookup reads otherwise (its digests
    lost or none kept). Unplaced (the planner, a kept task), a limit read here is no destination's
    (`deferred_limits`): a red differing only there ran on these inputs as far as can be known, and
    revokes. A check-1 site's draws and judge run on hosts of their own, so nothing read of a host (a limit,
    its linker cache) tells a red of one from this lookup's tree, wherever it is made."""
    since, reds = record.get("epoch"), getattr(epoch, "reds", ())
    if not isinstance(since, str) or not reds:
        return False
    if since == getattr(epoch, "base", None):
        after = reds
    elif since in reds:
        after = reds[reds.index(since) + 1:]
    else:
        return False
    python, name, split = ci.parsed_row(place)
    followed = ci.run_keys.followed
    hosts = (tuple(f"{led}{each}" for each in (*followed.LIMITS.values(), followed.LINKER_CACHE)
                   for led in ("", ci.run_keys.DRAWN)) if ci.invocation.SITE.fullmatch(split) else
             () if placed else tuple(deferred_limits()))
    for red in after:
        kept = ci.recorded(ci.red_key(python, place, held, red), token, until=until)
        if (not isinstance(kept, dict) or not isinstance(kept.get("depends"), list)
                or not isinstance(kept.get("parts"), dict)):
            return False
        try:
            now = ci.run_keys.part_digests(ci.run_keys.record_parts(name, split, kept, reading))
        except (OSError, ValueError):
            return False
        # Proof it ran on other inputs: an input both name whose digests differ; one missing is no proof.
        if not {part for part, digest in now.items() if not part.startswith(hosts) and isinstance(
                kept["parts"].get(part), str) and kept["parts"][part] != digest}:
            return False
    return True


def exact_hit(record, name: str, place: str, common: str, key: str, epoch: str | None,
              reading: "Reading | None", *, inline: bool,
              lookup: "tuple[str, str, Reading | None] | None" = None,
              until: float | None = None) -> TypeGuard[dict]:
    """The keyed green both the planner and the task are entitled to reuse, on the observed epoch."""
    return (_valid_green(record, place, key, epoch, placed=False, inline=inline, lookup=lookup, until=until)
            and ci.fresh(record, name, common, reading))


def hit_row(record: dict, held: str, named: dict[str, tuple[str, str]] | None) -> dict:
    """Green record `record`'s row, reused, its run's class and key in `named` by its name."""
    if named is not None:
        named[record["row"]["name"]] = (held, record["key"])
    return {**record["row"], "cached": record["key"]}


def reused(python: str, name: str, split: str, common: str, network: bool = False,
           kept: tuple[str, str] | None = None, reading: "Reading | None" = None,
           named: dict[str, tuple[str, str]] | None = None, *, inline: bool = False,
           replacement: bool = False, held_class: str | None = None,
           until: float | None = None) -> dict | None:
    """The green row of test file `name` (in `split`'s group) recorded on a class this host reuses
    (`reused_classes`), if it ran green there on exactly these inputs, `cached` with that run's key (armada
    counts it reused and times no file by it); else None. A file its plan kept
    (`kept`: its green run's class and key, `reusable`) reads that run, fresh here; any other, the record of
    the last run on these shared inputs: a key hashes them (`cache_key`), so no run on others, whose record
    the last run's may be, can be fresh here, all from one reading of the inputs (`Reading`). The run it
    reads is the commit's to name (`named_at_commit`) once its row is graded: `named` takes its row's name to
    that run's class and key (`reused_rows`)."""
    token = os.environ.get("DEW_XLA_CACHE_TOKEN")
    if not token or "DEW_XLA_CACHE_URL" not in os.environ:
        return None
    place = ci.row(python, name, split)

    if kept is not None:
        if os.environ.get(CPU_CLASSES) is None or kept[0] in (
            ci.reused_classes(network, held_class=held_class) if replacement else ci.pinned_classes()
        ):
            found, current = ci.recorded(ci.green_key(python, place, *kept), token, until=until), None
            try:
                current = ci.epoch(python, place, kept[0], common, token, until)[0]
            except ci.Unread:
                found = None
            if exact_hit(found, name, place, common, kept[1], current, reading, inline=inline,
                         lookup=(kept[0], token, reading), until=until):
                return hit_row(found, kept[0], named)
        # The read-only fleet planner resolves the exact, placement-independent token it emitted.
        # A kept task may replace it only with another placement-independent hit. Untagged execution
        # tasks alone check records against the resources of the real run.
        if not replacement:
            return None
    hit = ci.green_record(
        python, name, split, common, token, ci.reused_classes(network, held_class=held_class),
        reading, [], placed=kept is None, inline=inline, until=until,
    )
    if hit is None:
        return None
    record, held = hit
    return hit_row(record, held, named)


def fresh(recorded: dict, name: str, common: str, reading: "Reading | None" = None) -> bool:
    """Whether test file `name`'s record was made by a green run on exactly these inputs, as `reading` finds
    them (`cache_key`). A run that keeps no key (`record`: a red one among them) is fresh on none."""
    return recorded["key"] is not None and recorded["key"] == ci.run_keys.kept_key(
        common, name, ci.parsed_row(recorded["row"]["name"])[2], recorded,
        ci.run_keys.Reading() if reading is None else reading)


STOPPED = "check1_stop"
"""A check-1 site judge's row's word for the look its judgement stopped at, the latest of its references',
in the plan's units, its weighed check's past its unweighted one's (`stopped`), which the next plan's first
wave draws to where it passed (`stopped_sites`)."""

CELL_STOPS = "check1_cell_stops"
"""A check-1 site judge's row's word for the look each cell of its test stopped at, by the cell's parameter
id, where it judged two cells or more (`stopped`): the next plan draws the site whole to its cells' lowest,
and a cell stopped past it to its own look alone (`site_entries`; test_attention_mosaic's hook site drew
its 12 cells to 640 for one, the rest deciding at 64, 5,217 of a train's 34,241 draw-seconds)."""


def rate(python: str, name: str, test: str, spans: Sequence[tuple[int, int]], measured: Mapping[str, float],
         timings: Mapping[str, float], *, weighed: bool) -> "Cost | None":
    """What a map task of test file `name`'s site `test` takes under `python`: its setup and a unit's draws as
    its last judge timed them from its map tasks' records (`timings`, armada's file timings, `site_costs`),
    whatever their sizes; else over those of its map tasks' `spans` that armada measured (under their task
    names, `site_task`, `costs.fitted`); None where it measured none. Tasks of one size, cut by their seconds
    over units, charged each draw the setup, so a site was cut finer and measured at one size again, run after
    run (2026-11-11: 565 map tasks to 1,344), which the records' setup ends. Once a site runs as map tasks,
    the durations record holds no whole run of it (its test's seconds are one task's, its judge's pooling
    among them), so its map tasks are what tell its cost."""
    found = ci.costs.recorded(ci.run_keys.site_task(python, name, test), timings, weighed=weighed)
    return found or ci.costs.fitted([
        (stop - start, seconds) for start, stop in spans
        if (seconds := measured.get(ci.run_keys.site_task(python, name, test, (start, stop))))])


def site_rate(python: str, name: str, test: str, mark: "Mark", timings: Mapping[str, Mapping[str, float]], *,
              weighed: bool) -> "Cost | None":
    """What a map task of test file `name`'s site `test` takes under `python` (`rate`), by its judge's records
    of its map tasks (`timings`' files), else over its map tasks of any cut armada measured, by their names
    (`site_task`), each span read from its name's end: its weighed check's units apart from the rest
    (`weighed`), as they cost their own."""
    measured = timings.get("rows", {})
    prefix = f"{ci.run_keys.site_task(python, name, test)}-draws-"
    spans = [(int(start), int(stop)) for task in measured if task.startswith(prefix)
             for start, _, stop in [task[len(prefix):].partition("-")]]
    return ci.rate(python, name, test, [span for span in spans if (span[0] >= mark.units) == weighed],
                   measured, timings.get("files", {}), weighed=weighed)


def site_costs(python: str, name: str, test: str) -> dict[str, float]:
    """A judge's timings of its site's map tasks (`costs.timed`), from their records
    (`run_keys.site_records`), an earlier run's told rate kept (`costs.kept_told`); nothing where its inputs
    hold none of the site's."""
    held = ci.run_keys.sites(name)
    if test not in held:
        return {}
    # Each record's own words, those of what its draws paid once among them where it keeps them.
    words = ci.costs.Drawn.__annotations__
    records = [ci.costs.Drawn(**{word: record[word] for word in words if word in record})
               for record in ci.run_keys.site_records(python, name, test)]
    task = ci.run_keys.site_task(python, name, test)
    before = ci.costs.planned(ci.run_keys.armada_dir("ARMADA_FILES", ci.costs.FILES))
    found = ci.costs.timed(task, records, held[test].units)
    return ci.costs.kept_told(task, found, before)


def site_classes(python: str, name: str, test: str) -> list[str]:
    """The CPU classes the draws a judge pooled were drawn on, each as `host.cpu_class` names it, from its map
    tasks' records (`run_keys.site_records(..., include_cells=True)`, their `host`): what its verdict's
    numerics belong to, never its own host's, which the queue's isolation grades the site on where they are
    one. None where any record names none (one of a client from before), as a part of the pool's classes is
    no account of them."""
    records = ci.run_keys.site_records(python, name, test, include_cells=True)
    if not records or any("host" not in record for record in records):
        return []
    return sorted({record["host"] for record in records})


def pooled_class(python: str, name: str, test: str, held: str | None) -> str | None:
    """The class that the verdict of the judge of site `test`, which runs on `held` (its host's own where
    None), begins its epoch and is kept under: where verdicts are isolated by class (`CPU_CLASSES`) and every
    draw it pooled ran on one, that one, as a lookup there takes no other's (`drawn_on`): under its host's,
    neither class found it. One of draws of two classes is kept under its host's, where none takes it."""
    classes = ci.site_classes(python, name, test) if os.environ.get(CPU_CLASSES) is not None else []
    return classes[0] if len(classes) == 1 else held


def kept_sites(python: str, marked: "Mapping[str, Mapping[str, Mark]]", common: str | None,
               proved: dict[str, dict] | None, reading: "Reading"
               ) -> tuple[list[tuple[str, str]], dict[tuple[str, str], str]]:
    """The check-1 sites of `marked` (`sites`, by its file) under `python`, and those kept whole: a site whose
    verdict ran green on exactly these inputs, its map tasks' among them (its judge's key covers every draw's
    executed inputs, `run_keys.site_inputs`), its judge's row read where it was found, no draw and no judge
    planned (`reusable`). A kept task that does not find it says it stale and never judges it there
    (`afforded`), so the queue runs the site again whole."""
    sites = [(name, test) for name, held in marked.items() for test in held]
    missed: dict[str, int] = {}
    found = (ci.reusable(python, sites, common, missed, proved=proved, reading=reading)
             if common is not None else {})
    if sites:
        print(f"plan: {python}: sites kept {len(found)} of {len(sites)}; not kept: {missed}", file=sys.stderr)
    return sites, found


def site_entries(python: str, marked: "Mapping[str, Mapping[str, Mark]]",
                 timings: dict, target: float,
                 stops: Mapping[tuple[str, str], Stop] = {}, ceiling: float | None = None,
                 heavy: Container[str] = ()) -> list[dict]:
    """The plan's entries for each site of `marked` (`sites`, by its file) under `python`: a map task each
    `per_task` of its units, or as many as two of `target` hold once their rate is told (`cut_draws`,
    `costs.slowest`), which runs its test over them alone, records their draws among its artifacts and judges
    nothing; and its judge, which runs once they all passed (armada's `after`), pools
    their draws from its inputs and reports the site's row as a run that drew every unit itself would. A site
    needs its map artifacts as well as its row; the row cache does not retain those artifacts, so its whole
    graph is planned. A map task weighs what armada measured it at, under its task's name
    (`site_task`), else its setup and units as the site's map tasks of its kind that armada measured cost
    (`rate`: its first wave runs every time, so a later task its judge has not asked for since weighs what
    its seeds take), else the target: armada keeps the measures of the tasks a run named, so a site the last
    run reused has none, and the durations record times its judge's pooling, no measure of its draws
    (`folded_entries`); a judge, its row's pooling as armada measured it, else the target. A judge
    names no row: armada reads one whose map tasks did not all pass red under its task's name, naming them,
    which a named row would leave not graded. A check-1 site's tasks past its first wave are later, each
    wave's (`costs.waves_of`, its `later` the wave) run only where its judge asks for it past the waves
    before, its weighed check's after them all; its first wave draws to its first look, or to the look its
    judge last passed at (`stops`, `stopped_sites`): its judge judges each look over that look's seeds alone
    (`parity.staged_site`), so its verdict is the one it reaches asking, and it asks for nothing its pool
    holds. Where its judge stopped its test's cells at looks apart (`CELL_STOPS`), the site draws whole to
    their lowest, and each cell stopped past it draws each later wave its look reaches in the first wave, by
    itself (`cell_entries`). No map task holds more work than
    `ceiling` seconds (`wall_budget`), where given. A check-1 site whose whole run fits it runs inline, one
    task and no judge (`inline_entry`)."""
    measured = timings.get("rows", {})
    pace = ci.costs.slowest(timings.get("files", {}))
    print(f"plan: {python}: the slowest serving CPU class at {pace:.2f}x (`costs.slowest`)", file=sys.stderr)
    entries = []
    for name, held in sorted(marked.items()):
        for test in sorted(held):
            mark = held[test]
            rates = {weighed: ci.site_rate(python, name, test, mark, timings, weighed=weighed)
                     for weighed in (False, True)}
            if (inline := inline_entry(python, name, test, mark, rates, timings, pace, ceiling,
                                       heavy)) is not None:
                entries.append(inline)
                continue
            stop = stops.get((name, test), Stop(0))
            # A site whose cells stopped apart draws whole to their lowest look (`cell_entries`).
            cells = (stop.cells if len(stop.cells) > 1 and "[" not in test
                     and all(ci.invocation.CELL_ID.fullmatch(cell) for cell in stop.cells) else {})
            stopped = min(cells.values()) if cells else stop.look
            spans = ci.costs.cut_draws(mark, rates, target, pace, ceiling, stopped)
            maps = []
            for start, stop in spans:
                group = f"{test}.draws-{start}-{stop}"
                task_name = ci.run_keys.site_task(python, name, test, (start, stop))
                # A weighed check's units cost their own, as those of them armada measured did.
                cost = rates[start >= mark.units]
                weight = measured.get(task_name) or (
                    cost.seconds(start, stop) if cost is not None else target)
                # A check-1 site's seeds past its first wave, drawn only where its judge asks for their
                # wave past the waves before (armada's `later`, the wave's number).
                wave = ci.costs.wave_of(mark, start, stopped)
                maps.append({"name": task_name, "python": python, "tests": name, "split": group,
                             "rows": [ci.row(python, name, group)], "weight": weight,
                             **({"later": wave} if wave else {})})
            alone = cell_entries(python, name, test, mark, cells, stopped, rates[False], target, pace,
                                 ceiling)
            if len(maps) + len(alone) <= ci.costs.MAX_INPUTS:
                maps += alone
            task = ci.run_keys.site_task(python, name, test)
            # Keep the site's recorded timings (scalars, measured spans, pace, judged, and any inline veto)
            # across runs that emit no new judge timings so `costs.recorded()` preserves `told`.
            kept_site = kept_words(task, timings.get("files", {}))
            entries += [*maps, {"name": task, "python": python, "tests": name, "split": test,
                                "after": [each["name"] for each in maps],
                                "weight": measured.get(ci.row(python, name, test)) or target,
                                **({"keep": kept_site} if kept_site else {})}]
    return entries


def cell_entries(python: str, name: str, test: str, mark: "Mark", cells: Mapping[str, int], stopped: int,
                 cost: "Cost | None", target: float, pace: float, ceiling: float | None) -> list[dict]:
    """The first wave's map tasks of each cell of site `test` (its parameter id, `cells` by the look its judge
    last stopped it at) stopped past `stopped`, the site's lowest: each later wave of the site's
    (`costs.waves_of` past `stopped`) its look reaches, within its check-1 units, drawn by the cell alone
    (`test[cell]`, check1_wire's CELL), cut by the cell's share of the site's measured `cost` (its units the
    site's over its cells), else as the site declares. A wave whole, its own bounds the
    site's later tasks' ones, so a later wave its judge asks for again draws those units once more and its
    pool reads each once (`map_judge.pooled_units`)."""
    if not cells:
        return []
    most = ci.costs.site_most(target, ceiling)
    share = None if cost is None else dataclasses.replace(
        cost, unit=cost.unit / len(cells),
        spans=tuple((start, stop, rate / len(cells)) for start, stop, rate in cost.spans))
    entries = []
    for cell, look in sorted(cells.items()):
        for first, end in ci.costs.waves_of(mark, stopped)[1:]:
            if first >= min(look, mark.units):
                break
            spans = (share.cut(first, end, mark.per_task, most, 1, pace, ceiling, target) if share is not None
                     else ci.costs.evenly(first, end, mark.per_task))
            for start, stop in spans:
                group = f"{test}[{cell}].draws-{start}-{stop}"
                task_name = ci.run_keys.site_task(python, name, f"{test}[{cell}]", (start, stop))
                entries.append({"name": task_name, "python": python, "tests": name, "split": group,
                                "rows": [ci.row(python, name, group)],
                                "weight": share.seconds(start, stop) if share is not None else target})
    return entries


def inline_entry(python: str, name: str, test: str, mark: "Mark", rates: "Mapping[bool, Cost | None]",
                 timings: dict, pace: float, ceiling: float | None, heavy: Container[str]) -> dict | None:
    """Test file `name`'s site `test` planned as one task that draws and judges it in one process (its split
    `<test>.inline`, `invocation.SITE`) under the site's own row, where the slow side of its whole run fits
    `ceiling` (`costs.inline_seconds`: every stage and its weighed check at the slowest class's `pace`, and
    its judgement, its judge's word `costs.JUDGED`, else its row's seconds where no run of it inline has
    timed that row too) and no run of it inline took longer (`costs.INLINE`'s word, which can only bar it:
    a run that decided at its first look drew none of the rest). Its use is its own (`keyed`), apart from its
    judge's. None, the site keeping its map tasks and judge, where any of that is unknown or past `ceiling`,
    or where its file's tests peak past what a medium container holds (`session.heavy_files`). Its 176 sites
    of 211 drawing within 450 s ran 213 map tasks and 176 judges, each paying its own start (train
    20261204T062755Z)."""
    if ceiling is None or name in heavy:
        return None
    task = ci.run_keys.site_task(python, name, test)
    files = timings.get("files", {})
    timed = files.get(ci.costs.costed(task, ci.costs.INLINE))
    judged = files.get(ci.costs.costed(task, ci.costs.JUDGED))
    if judged is None and timed is None:
        judged = timings.get("rows", {}).get(ci.row(python, name, test))
    worst = ci.costs.inline_seconds(mark, rates, judged, pace)
    if worst is None or worst > ceiling or (timed is not None and timed > ceiling):
        return None
    return {"name": f"{task}-inline", "python": python, "tests": name,
            "split": f"{test}{ci.invocation.INLINE}", "rows": [ci.row(python, name, test)],
            "weight": max(worst, timed or 0.0), "inline": True,
            "keep": kept_words(task, files, ci.costs.INLINE)}


def kept_words(task: str, files: Mapping[str, float], observed: str | None = None) -> list[str]:
    """The timings of site task `task` among the plan's `files` that its task does not observe (all, or all
    but its `observed` word), which armada keeps unobserved for it (an entry's `keep`): a run keeps only the
    timings it reports, so an inline run, timing itself alone, would lose the rates that qualified it, and a
    cached or failed judge run would lose its site's scalars, spans and inline veto, swinging the next plan
    between cuts."""
    prefix = ci.costs.costed(task, "")
    excluded = None if observed is None else ci.costs.costed(task, observed)
    return sorted(key for key in files if key.startswith(prefix) and key != excluded)


def execution_seconds(python: str, census: str, rows: list[tuple[str, str]], timings: dict,
                      reading: "Reading", *,
                      file_samples: Mapping[str, Any] | None = None) -> float | None:
    """Price executed pytest nodes, independent of their cut names and cache policy."""
    work = timings.get("pytest_work", {})
    samples = (
        file_samples
        if file_samples is not None
        else ci.packing.whole_file_samples([name for name, group in rows if not group], timings, python)
    )
    prefix = f"{python}:{census}:"
    members = []
    parts = []
    complete = True
    for name, group in rows:
        nodes = (ci.run_keys.members(name, group, reading) if group else reading.named(name)) if work else []
        members.extend(nodes)
        complete = complete and bool(nodes)
        whole_sample = samples.get(name) if not group else None
        if whole_sample is not None and whole_sample.is_proven_complete():
            # The record of named nodes can lag collection; the whole file's measured cost includes new nodes.
            parts.append(whole_sample.seconds)
        elif nodes and all(prefix + n in work for n in nodes):
            parts.append(sum(work[prefix + n] for n in nodes))
        else:
            parts.append(None)
    if complete and members:
        exact = prefix + "=" + hashlib.sha256("\0".join(sorted(members)).encode()).hexdigest()
        if exact in work:
            return work[exact]
    return sum(v for v in parts if v is not None) if parts and None not in parts else None


def _plan_scope(census: bool, selected: tuple[str, Sequence[str]] | None
                ) -> tuple[list[str], tuple[str, ...], dict[str, list[tuple[str, str]]]]:
    """Resolve `(every_files, pythons, emulated_rows)` once before mark validation and packing.
    Emulated-GPU execution applies only on the floor Python (`PYTHONS[0]`) outside census runs, so
    scoped and full plans assign the exact same files to CPU vs emulated GPUs for every Python."""
    every = ci.test_files()
    if selected is not None:
        sel_python, sel_files = selected
        wanted = set(sel_files)
        every = [name for name in every if name in wanted]
        emulated = (
            emulated_rows(sel_python, [f for f in emulated_files() if f in wanted])
            if not census and sel_python == ci.PYTHONS[0]
            else {}
        )
        return every, (sel_python,), emulated
    emulated = emulated_rows(ci.PYTHONS[0], emulated_files()) if not census else {}
    return every, ci.PYTHONS, emulated


def _task_entries(
    python: str,
    tasks: Sequence[tuple[list[tuple[str, str]], float, float]],
    found: Mapping[tuple[str, str], tuple[str, str]],
    unresolved: Mapping[tuple[str, str], float],
    timings: dict,
    reading: Any,
    stamped: dict,
    file_samples: Mapping[str, Any],
    timed: Mapping[str, float | None] | None = None,
) -> list[dict]:
    """Assemble planned matrix task dicts from packed `(held_rows, weight, fallback_weight)` groups."""
    entries: list[dict] = []
    for index, (held_rows, weight, fallback) in enumerate(tasks, start=1):
        # A kept row says where its green run is kept, and its group where it has one (`kept_of`); a task
        # of one file's group runs that group (`split`).
        alone = held_rows[0][1] if len(held_rows) == 1 and held_rows[0] not in found else ""
        deadline = (
            unresolved.get(held_rows[0])
            if len(held_rows) == 1 and held_rows[0] not in found
            else None
        )
        tokens = [ci.kept_token(name, group, found[(name, group)]) if (name, group) in found else name
                  for name, group in held_rows]
        seconds = (
            execution_seconds(
                python, stamped["census"], held_rows, timings, reading, file_samples=file_samples,
            )
            if not any(row in found for row in held_rows)
            else None
        )
        row_weights = (
            {
                ci.row(python, name, group): float(row_s)
                for name, group in held_rows
                if not group and (row_s := timed.get(name)) is not None
            }
            if timed is not None and len(held_rows) > 1 and not any(r in found for r in held_rows)
            else {}
        )
        entries.append({"name": f"{python}-{index}", "python": python, "tests": " ".join(tokens),
                        "split": alone, **({"work_seconds": seconds} if seconds is not None else {}),
                        **({"unresolved_deadline": deadline} if deadline is not None else {}),
                        **({"fallback_weight": fallback} if fallback > weight else {}),
                        **({"row_weights": row_weights} if row_weights else {}),
                        "rows": [ci.row(python, name, group) for name, group in held_rows],
                        "weight": weight,
                        **stamped})
    return entries


def plan(target: float, timings: dict, census: bool = False, reach: dict | None = None,
         key_impact: dict | None = None, proved: dict[str, dict] | None = None,
         selected: tuple[str, Sequence[str]] | None = None) -> list[dict]:
    """The matrix's entries: about `target` seconds of files each, for each Python (or strictly `selected`
    `(python, files)` before mark validation and packing so unrelated files never block a scoped query).
    `proved`, where given, takes the rows it kept (`reusable`)."""
    cache = "off" if census else os.environ.get("DEW_TEST_CACHE") or "on"
    stamped = {"cache": cache, "census": "1" if census else "0", "main": ci.mainline() or ""}
    budget, began = wall_budget(), time.monotonic()
    every, pythons, on_emulated = _plan_scope(census, selected)
    shards = {name: held for name in every if (held := ci.run_keys.sites(name))}
    if (refusal := ci.costs.refused_sites(shards)) is not None:
        raise ci.session.Unplannable(refusal)
    for name in every:
        ci.session.shared_setups(name)
    recorded = ci.recorded_plan(set(every) if selected is not None else None)
    reading = prepared() if cache != "off" and unlooked() is None else ci.run_keys.Reading()
    laps = [f"digests {time.monotonic() - began:.0f}"]
    heavy = ci.session.heavy_files()
    entries = []
    for python in pythons:
        emulated_here = on_emulated if python == ci.PYTHONS[0] else {}
        files = ([name for name in every if name not in emulated_here]
                 if selected is not None or python == ci.PYTHONS[0] or census
                 else [name for name in every if name in ci.NEWEST_FILES])
        timings = ci.borrowed(timings, python)
        held = min(target, budget)
        row_obs = ci.packing.row_observations(timings, python, files)
        file_samples = ci.packing.whole_file_samples(files, timings, python)
        planned_files = file_weights(files, timings, python, recorded, target=held,
                                     file_samples=file_samples, observations=row_obs)
        timed = {name: item.seconds for name, item in planned_files.items()}
        groups = file_groups(planned_files, held, recorded)
        # Each check-1 site its file's marks shard is a row of its own, its judge's.
        marked = {name: shards[name] for name in files if name in shards}
        rows_of = [(name, "") for name in timed if name not in groups] + [
            (name, group.split) for name, cut in groups.items() for group in cut]
        missed: dict[str, int] = {}
        changed: dict[str, float] = {}
        sole: dict[str, float] = {}
        weighed = {**{(name, ""): seconds or 0.0 for name, seconds in timed.items() if name not in groups},
                   **{(name, group.split): group.weight for name, cut in groups.items() for group in cut}}
        unresolved = {
            (name, group.split): group.unresolved_deadline
            for name, cut in groups.items()
            for group in cut
            if group.unresolved_deadline is not None
        }
        impact = {} if key_impact is not None else None
        common = ci.shared(python, reading=reading) if cache != "off" else None
        found = ci.reusable(python, rows_of, common, missed, changed, weighed, sole, impact, proved,
                            reading) if common is not None else {}
        laps.append(f"{python}'s rows {time.monotonic() - began:.0f}")
        if impact is not None and key_impact is not None and common is not None:
            key_impact[python] = {**impact, "declared": ci.run_keys.SHARED_PARTS[common]}
        print(f"plan: {python}: kept {len(found)} of {len(rows_of)}; not kept: {missed}", file=sys.stderr)
        # What changed since each row's last run, by the seconds of the rows it reran: every part that changed
        # (a row under each of its parts), and the parts that alone changed, whose cut would keep their rows
        # (the first part alone once blamed what sorts first).
        for said, seconds_of in (("every changed input", changed), ("the sole changed input", sole)):
            if seconds_of:
                ranked = sorted(seconds_of.items(), key=lambda item: -item[1])
                print(f"plan: {python}: {said} of the rows not kept, by their seconds: "
                      + json.dumps({part: round(seconds) for part, seconds in ranked[:25]}), file=sys.stderr)
        sites, site_found = kept_sites(python, marked, common, proved, reading)
        laps.append(f"its sites {time.monotonic() - began:.0f}")
        # Export the possible cost of misses and active deadline bounds for scheduling. Only
        # the task knows which rows missed and can price them together. Site judges are lookup-only
        # (`afforded` emits stale on miss), so keep them under lookup-count and byte budgets (`19255`).
        kept_cold = {row: max(weighed.get(row, 0.0), unresolved.get(row, 0.0)) for row in found}
        tasks: list[tuple[list[tuple[str, str]], float, float]] = [
            (held, float(len(held)), cold)
            for held, cold in ci.kept_tasks(python, found, target, weighed=kept_cold)
        ] + [
            (held, float(len(held)), 0.0)
            for held, _ in ci.kept_tasks(python, site_found, target)
        ]
        found = {**found, **site_found}
        if reach is not None:  # reach.py's: the rows and those kept (None off "on")
            there = [row for held in on_emulated.values() for row in held] if python == ci.PYTHONS[0] else []
            reach[python] = (rows_of + sites + there, found if cache == "on" else None)
        marked = {name: {test: mark for test, mark in held.items() if (name, test) not in site_found}
                  for name, held in marked.items()}
        tasks += [([(name, "")], target, 0.0) for name, seconds in timed.items()
                  if seconds is None and name not in groups and (name, "") not in found]
        tasks += [([(name, group.split)], group.weight, 0.0) for name, cut in groups.items() for group in cut
                  if (name, group.split) not in found]
        tasks += [
            (held_rows, weight, 0.0)
            for held_rows, weight in light_tasks(timed, groups, found, min(target, budget))
        ]
        entries += _task_entries(
            python, tasks, found, unresolved, timings, reading, stamped, file_samples, timed=timed,
        )
        # The sites to run whose judge last stopped past its first look draw to that look at once
        # (`stopped_sites`).
        stops = ci.stopped_sites(python, [(name, test) for name, held in marked.items() for test in held])
        laps.append(f"their last stops {time.monotonic() - began:.0f}")
        entries += [{**entry, **stamped}
                    for entry in ci.site_entries(python, marked, timings, target, stops, budget,
                                                 heavy)]
        if python == ci.PYTHONS[0] and not census and on_emulated:
            entries += emulated_entries(python, on_emulated, timings, stamped, target=held)
    # What the newest Python runs no test of, it imports (`COLLECT`): on a pushed run, every file but its
    # own, those that run apart among them.
    rest = [] if census or selected is not None else [name for name in (*every, *sorted(ci.SKIPPED))
                                                      if name not in ci.NEWEST_FILES]
    collecting = ci.collect_entries(rest, timings, target)
    planned = entries + [{**entry, **stamped} for entry in collecting]
    told_over_cap(planned)
    keyed = ci.keyed([ci.session.sized(entry, heavy) for entry in planned])
    # Which part of a slow plan was slow: one of 415 s could not be told (2026-12-30).
    print(f"plan: done by its second: {', '.join(laps)}, all {time.monotonic() - began:.0f}", file=sys.stderr)
    return keyed


def _measured_basis(
    timings: dict, python: str, name: str, cut: int, recorded, *, source: str = "rows",
) -> tuple[float | None, dict[int, float] | None]:
    """The recorded test-work sum and per-shard warm/cold basis for `name`'s prior measured `cut` rows:
    `(None, None)` when every prior row of the cut is marked cold, else `(total_basis, shard_basis)` so
    mixed warm/cold cuts exclude over-budget shards using each normal shard's own basis (row 19073)."""
    if name not in recorded.warm_units:
        return None, None
    cold_rows = set(timings.get("cold_rows", ()))
    warm = recorded.warm_units[name]
    if cut <= 1:
        key = ci.row(python, name, "")
        cold_whole = set(timings.get("cold_files", ())) if source == "files" else cold_rows
        return (None, None) if key in cold_whole else (sum(warm), None)
    cold = recorded.units[name]
    raw_groups = ci.session.groups(cold, cut)
    all_cold = True
    basis = 0.0
    shard_basis: dict[int, float] = {}
    for index, run in enumerate(raw_groups, start=1):
        is_cold = ci.row(python, name, f"{index}/{cut}") in cold_rows
        if not is_cold:
            all_cold = False
        if not run:
            continue
        part = sum(cold[run.start:run.stop]) if is_cold else sum(warm[run.start:run.stop])
        shard_basis[index] = part
        basis += part
    return (None, None) if all_cold else (basis, shard_basis)


class ResolvedCut(NamedTuple):
    """Final split-pricing record consumed directly by `file_groups`."""

    seconds: float
    shards: int
    basis: float | None
    samples: Mapping[int, Any] | None = None
    fallback_setup: float | None = None


class PlannedFile(NamedTuple):
    """Single resolved planning record with separated additive work (`seconds`) and risk observations
    (`whole`, `cut.samples`, `extra_deadlines`) consumed by one group selector (row 19112)."""

    seconds: float | None
    cut: ResolvedCut | None
    whole: Any = None
    extra_deadlines: tuple[Any, ...] = ()

    def needs_groups(self, held: float) -> bool:
        """Whether this file enters `file_groups`: additive `seconds > held`, or any untrusted/over-limit
        risk observation under `cuts.keep_limit(session, held)` (short-circuiting)."""
        if self.seconds is not None and self.seconds > held:
            return True
        limit = ci.cuts.keep_limit(ci.session, held)
        if (
            self.whole is not None
            and not self.whole.is_proven_complete()
            and self.whole.risk_seconds(limit) is not None
        ):
            return True
        if self.cut is not None and self.cut.samples and any(
            sample.risk_seconds(limit) is not None for sample in self.cut.samples.values()
        ):
            return True
        return any(sample.risk_seconds(limit) is not None for sample in self.extra_deadlines)


def _with_basis(
    samples: Mapping[int, Any] | None, shard_basis: Mapping[int, float] | None,
) -> dict[int, Any] | None:
    """Attach per-shard warm/cold basis onto `ShardSample` records without splitting parallel maps."""
    if not samples:
        return None
    if not shard_basis:
        return dict(samples)
    return {
        idx: ci.cuts.ShardSample(
            sample.seconds, shard_basis.get(idx), sample.members, sample.deadline, sample.unproven,
        )
        for idx, sample in samples.items()
    }


def _resolved_cut(seconds: float, shards: int, basis: float | None,
                  cold_floor: float | None,
                  samples: Mapping[int, Any] | None = None,
                  shard_basis: Mapping[int, float] | None = None,
                  fallback_setup: float | None = None) -> ResolvedCut | None:
    """Build one cold-floored `ResolvedCut` for a multi-shard cut, or None for single-task histories."""
    if shards <= 1:
        return None
    floored = max(seconds, cold_floor) if basis is None and cold_floor is not None else seconds
    return ResolvedCut(floored, shards, basis, _with_basis(samples, shard_basis), fallback_setup)


def _project_whole(seconds: float, cut: int, units: list[float] | None, *,
                   basis: float | None, heaviest: float | None, cold_floor: float | None,
                   samples: Mapping[int, Any] | None = None,
                   whole_sample: Any = None,
                   limit: float | None = None) -> float | None:
    """Project a `cut`-shard total onto one whole-file run, lower-bounded by `heaviest` observed shard
    and any applicable cold floor without deriving setup or additive totals from deadline/unproven runs.
    With neither verified completions nor standing node durations, what its shards took is the estimate where
    it is past `limit`, the file then cut by it, and None otherwise: the planner runs the file alone, as one
    never measured."""
    if cut > 1:
        if units:
            setup = ci.cuts.baseline_setup(
                ci.session, units, seconds, cut, limit=limit, measured_tests=basis, samples=samples,
                allow_all_over=(samples is not None and len(samples) == cut),
            )
            all_proven = not samples or all(sample.is_proven_complete() for sample in samples.values())
            base_total = seconds if all_proven else (sum(units) + cut * setup)
            proven_heaviest = (
                max((s.seconds for s in samples.values() if s.is_proven_complete()), default=0.0)
                if samples
                else (heaviest or 0.0)
            )
            whole = max(base_total - (cut - 1) * setup, proven_heaviest)
            if cold_floor is not None:
                return max(whole, cold_floor + (setup if basis is not None else 0.0))
            return whole
        if samples and not all(sample.is_proven_complete() for sample in samples.values()):
            proven = [sample.seconds for sample in samples.values() if sample.is_proven_complete()]
            cap = ci.session.WALL_CAP * ci.session.WALL_FILL if limit is None else limit
            if not proven:
                return seconds if seconds > cap else None
            trusted = [sample.seconds for sample in samples.values() if sample.is_trusted_complete(cap)]
            fill = ci.cuts.statistics.median(trusted) if trusted else 0.0
            return sum(proven) + (cut - len(proven)) * fill
        return seconds
    if whole_sample is not None and not whole_sample.is_proven_complete():
        return sum(units) if units else None
    if cold_floor is not None:
        extra = ci.cuts.cut_setup(units, seconds, 1, measured_tests=basis) if basis is not None and units else 0.0
        return max(seconds, cold_floor + extra)
    return seconds


class PlannedGroup(NamedTuple):
    """One planned group for a file (`file_groups`): split token, additive weight, and optional
    non-additive unresolved deadline provenance."""

    split: str
    weight: float
    unresolved_deadline: float | None = None


def file_weights(files: list[str], timings: dict, python: str, recorded, *,
                 target: float | None = None,
                 file_samples: Mapping[str, Any] | None = None,
                 observations: Any = None) -> dict[str, PlannedFile]:
    """Resolve each of `files` once under `python` from one parsed `CutHistory` map into one whole-file
    projection and one optional `ResolvedCut`, resolving alternate shard deadlines under the effective
    target limit without using a timeout pace to impute siblings."""
    histories = ci.cut_histories(files, timings, python, observations=observations)
    timed = ci.measured_weights(files, timings, python, histories, file_samples=file_samples)
    misses = [name for name, item in timed.items() if item is None]
    guessed = ci.estimated(misses, recorded.units, histories) if misses else {}
    if guessed:
        print(f"plan: {python}: {len(guessed)} files weighed by estimate, no measure of theirs whole: "
              + json.dumps({name: [round(each.seconds), each.cut, each.imputed]
                            for name, each in sorted(guessed.items())}), file=sys.stderr)
    resolved: dict[str, PlannedFile] = {}
    budget = wall_budget()
    eff_limit = ci.cuts.keep_limit(ci.session, budget if target is None else target)
    for name in files:
        measured_item = timed.get(name)
        units = recorded.units.get(name)
        cold_floor = recorded.cold_floors.get(name)
        whole: float | None = None
        whole_basis: float | None = None
        whole_sample = None
        cut_rec: ResolvedCut | None = None
        exclude_cut: int | None = None
        heaviest_seen = 0.0
        if measured_item is None:
            guess = guessed.get(name)
            if guess is not None:
                cut_n = guess.cut or 1
                whole = _project_whole(
                    guess.seconds, cut_n, units, basis=None,
                    heaviest=guess.heaviest, cold_floor=cold_floor,
                    samples=guess.samples, limit=eff_limit,
                )
                cut_rec = _resolved_cut(guess.seconds, cut_n, None, cold_floor, guess.samples)
                if guess.cut is not None and guess.cut > 1:
                    exclude_cut = guess.cut
                heaviest_seen = guess.heaviest or 0.0
        else:
            basis, shard_basis = (
                _measured_basis(timings, python, name, measured_item.cut, recorded, source=measured_item.source)
                if cold_floor is not None else (None, None)
            )
            whole_basis = basis
            whole_sample = measured_item.whole
            whole_samples = (
                _with_basis(measured_item.row_shards, shard_basis)
                if measured_item.cut > 1
                else None
            )
            whole = _project_whole(
                measured_item.seconds, measured_item.cut, units, basis=basis,
                heaviest=measured_item.heaviest, cold_floor=cold_floor,
                samples=whole_samples, whole_sample=whole_sample, limit=eff_limit,
            )
            if measured_item.row_shards is not None:
                row_sec = sum(sample.seconds for sample in measured_item.row_shards.values())
                row_shards = len(measured_item.row_shards)
                exclude_cut = row_shards
                heaviest_seen = max(sample.seconds for sample in measured_item.row_shards.values())
                if measured_item.source == "rows":
                    row_basis, row_shard_basis = basis, shard_basis
                elif cold_floor is not None:
                    row_basis, row_shard_basis = _measured_basis(timings, python, name, row_shards, recorded)
                else:
                    row_basis, row_shard_basis = None, None
                cut_rec = _resolved_cut(
                    row_sec, row_shards, row_basis, cold_floor, measured_item.row_shards,
                    shard_basis=row_shard_basis,
                )
        # Resolve observed shard deadlines across every baseline branch (whole, complete, all-partial),
        # pricing unobserved siblings strictly from non-over-budget setup (rows 19061-19083).
        obs = ci.cuts.deadline_observation(
            ci.session, histories[name], heavier_than=heaviest_seen,
            exclude_cut=exclude_cut, limit=eff_limit,
        )
        if obs is not None:
            if cut_rec is not None and units:
                trusted_setup = ci.cuts.baseline_setup(
                    ci.session, units, cut_rec.seconds, cut_rec.shards,
                    measured_tests=cut_rec.basis, samples=cut_rec.samples,
                    fallback_setup=cut_rec.fallback_setup,
                )
            elif (
                whole is not None
                and (whole_sample is None or whole_sample.is_proven_complete())
                and whole <= budget
                and units
            ):
                trusted_setup = ci.cuts.cut_setup(units, whole, 1, measured_tests=whole_basis)
            else:
                trusted_setup = 0.0
            proj_seconds = (sum(units) + obs.cut * trusted_setup) if units else (whole or 0.0)
            obs_basis, obs_shard_basis = (
                _measured_basis(timings, python, name, obs.cut, recorded)
                if cold_floor is not None else (None, None)
            )
            proven_peak = max(
                (sample.seconds for sample in obs.samples.values() if sample.is_proven_complete()),
                default=None,
            )
            if proven_peak is not None:
                whole = max(whole or 0.0, proven_peak)
            cut_rec = _resolved_cut(
                proj_seconds, obs.cut, obs_basis, cold_floor, obs.samples,
                shard_basis=obs_shard_basis, fallback_setup=trusted_setup,
            )
        chosen_cut = cut_rec.shards if cut_rec is not None else None
        extra_deadlines = histories[name].extra_deadlines_for(chosen_cut)
        resolved[name] = PlannedFile(whole, cut_rec, whole_sample, extra_deadlines)
    return resolved


def file_groups(planned: Mapping[str, PlannedFile], held: float, recorded
                ) -> dict[str, list[PlannedGroup]]:
    """Cut each file of `planned` selected by `PlannedFile.needs_groups` using its `ResolvedCut`."""
    groups: dict[str, list[PlannedGroup]] = {}
    for name, item in planned.items():
        if item.needs_groups(held):
            measured = None if item.cut is None else (item.cut.seconds, item.cut.shards)
            basis = None if item.cut is None else item.cut.basis
            samples = None if item.cut is None else item.cut.samples
            fallback_setup = None if item.cut is None else item.cut.fallback_setup
            needs_nodes = any(
                sample.members
                for sample in (*(samples.values() if samples else ()), *item.extra_deadlines)
            )
            unit_nodes = recorded.unit_nodes_for(name) if needs_nodes else None
            cut = ci.cuts.weighed_groups(
                ci.session, recorded.units.get(name, []), item.seconds or 0.0, held, measured,
                measured_tests=basis, samples=samples, unit_nodes=unit_nodes,
                fallback_setup=fallback_setup, whole_sample=item.whole,
                extra_deadlines=item.extra_deadlines,
            )
            if len(cut) == 1:
                weight = cut[0].weight if item.seconds is None else max(cut[0].weight, item.seconds)
                unresolved = (
                    None
                    if cut[0].unresolved_deadline is not None and weight >= cut[0].unresolved_deadline
                    else cut[0].unresolved_deadline
                )
                groups[name] = [PlannedGroup("", weight, unresolved)]
            else:
                groups[name] = [
                    PlannedGroup(f"{group}/{len(cut)}", part.weight, part.unresolved_deadline)
                    for group, part in enumerate(cut, start=1)
                ]
    return groups


def told_over_cap(planned: list[dict]) -> None:
    """Name on stderr the tasks the plan could not hold within the wall cap's budget (`session.WALL_FILL` of
    `WALL_CAP`), including finer-recut shards carrying an unresolved over-cap deadline observation."""
    limit = ci.session.WALL_CAP * ci.session.WALL_FILL
    over = sorted(
        (round(max(entry["weight"], entry.get("unresolved_deadline") or 0.0)), entry["name"])
        for entry in planned
        if entry["weight"] > limit or (entry.get("unresolved_deadline") or 0.0) > limit
    )
    if over:
        print(f"plan: {len(over)} tasks weighed past {ci.session.WALL_FILL:.0%} of the "
              f"{ci.session.WALL_CAP:.0f} s cap: " + json.dumps(over[-25:]), file=sys.stderr)


def wall_budget() -> float:
    """The seconds of work one task holds: `WALL_FILL` of the wall cap (`session.WALL_CAP`), its estimate
    measured on the fleet as its runs ran, cold or warm (`weights`)."""
    return ci.session.WALL_CAP * ci.session.WALL_FILL


def light_tasks(timed: Mapping[str, float | None], groups: Mapping[str, object],
                found: Mapping[tuple[str, str], object],
                target: float) -> list[tuple[list[tuple[str, str]], float]]:
    """The plan's tasks of the files lighter than `target` it runs whole and keeps no row of (`plan`): packed
    into the fewest tasks of at most `target` seconds each (`packed`, more tasks where the fewest their
    seconds fill would put one past it: train 1632's cold suite packed eleven files into a task weighed under
    600 s that ran 1,320 s), the files `APART` marks in tasks of their own, each task's rows and weight."""
    light = {name: seconds for name, seconds in timed.items()
             if seconds is not None and name not in groups and (name, "") not in found}
    apart = {name for name in light if ci.APART.search(Path(name).read_text())}
    tasks = []
    for family in (sorted(set(light) - apart), sorted(apart)):
        weights = {name: light[name] for name in family}
        count = max(math.ceil(sum(weights.values()) / target), 1)
        while count < len(family) and max(held for held, _ in ci.packed(weights, count)) > target:
            count += 1
        tasks += [([(name, "") for name in names], held)
                  for held, names in ci.packed(weights, count) if names]
    return tasks


USED_ALIKE = {"cold": "on"}
EMULATED_LIST = "tools/emulated_ci.txt"
"""The test files a train runs on emulated GPUs alone (`emulated_entries`), one a line, # a comment: a
checkout without the list runs none so."""
EMULATED_GPU = "h100x2"
"""The emulated GPUs a train's emulated rows run on (nvgpu-lean's NVGPU_LEAN_GPU)."""
EMULATED_SIZE = "large"
"""The container an emulated row's task runs on: the emulator holds the device's whole state in the host's
memory, the lane's process some 7.5 GiB at its peak (a two-H100 fit of the frontier decoder)."""
EMULATED_SECONDS = 600.0
"""An emulated row's weight before the fleet measured it (`emulated_entries`)."""


def emulated_files() -> list[str]:
    """The test files `EMULATED_LIST` names."""
    path = Path(EMULATED_LIST)
    if not path.is_file():
        return []
    lines = map(str.strip, path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def emulated_rows(python: str, files: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Each of `files`' rows on emulated GPUs, as CI's GPU lane runs it (`lane_units`): the file's own, and
    one for each process variant whose marked tests it holds (`<file>#@users`); none for no file, whose
    collection would be every file's."""
    rows: dict[str, list[tuple[str, str]]] = {name: [] for name in files}
    for name, group, variant in (ci.lane_units(python, files).values() if files else ()):
        rows[name].append((name, ci.varied(group, variant)))
    return rows


def _emulated_row_price(
    python: str,
    file_name: str,
    group: str,
    obs: Any,
    file_sample: Any,
    hist: Any,
    limit: float,
) -> tuple[float | None, float | None]:
    """Resolve one emulated-GPU component `(file_name, group)` into `(proven_seconds, risk_seconds)`
    using shared `packing.row_observations` and `ShardSample` completion/risk rules."""
    risk: float | None = None

    def note(sample: Any) -> None:
        nonlocal risk
        if sample is None or sample.is_proven_complete():
            return
        bound = sample.risk_seconds(limit)
        if bound is not None:
            risk = bound if risk is None else max(risk, bound)

    if group:
        for active in obs.active_by_group.get((python, file_name, group), ()):
            note(active)
        sample = obs.row_sample(python, file_name, group)
        if sample is not None:
            if sample.is_proven_complete():
                return sample.seconds, risk
            note(sample)
        return None, risk

    # Base whole-file component: record risk from every unproven/deadline sample across emulated `files`,
    # `rows`, active deadlines, and split cuts, then resolve proven completed work without mixing modes.
    note(file_sample)
    if hist is not None:
        note(hist.whole)
        for active in hist.active_deadlines:
            note(active)
        for table in (hist.complete, hist.partial):
            for held in table.values():
                for sample in held.values():
                    note(sample)
        if hist.whole is not None and hist.whole.is_proven_complete():
            return hist.whole.seconds, risk
    if file_sample is not None and file_sample.is_proven_complete():
        return file_sample.seconds, risk
    if hist is not None:
        for count in sorted(hist.complete, reverse=True):
            shards = hist.complete[count]
            if all(s.is_proven_complete() for s in shards.values()):
                return sum(s.seconds for s in shards.values()), risk
    return None, risk


def emulated_entries(python: str, rows: Mapping[str, list[tuple[str, str]]], timings: dict,
                     stamped: dict, *, target: float | None = None) -> list[dict]:
    """Each file of `rows` (`emulated_rows`) a task of its own on emulated GPUs (`EMULATED_GPU`), which its
    CPU tasks do not run (`plan`): CI's GPU lane over the file (`gpu-lane`), its rows recorded and reused on
    the emulated GPU's class and the emulator's inputs (`lane_inputs`), run inside the pinned bundle
    (tools/nvgpu_lean_run.sh), its kernels lifted onto the node's own GPU, on a node with a GPU to give it
    (`gpu`), one such task a GPU. Its rows are the lane's of the file, which no other task of the plan
    names. Reads exclusively execution-mode-scoped `timings['emulated']` observations and composes serial
    component wall risk across the task's sequential components."""
    if not rows:
        return []
    files = list(rows)
    raw_emu = timings.get("emulated")
    emu_timings = raw_emu if isinstance(raw_emu, Mapping) else {}
    obs = ci.packing.row_observations(emu_timings, python, files)
    histories = ci.cut_histories(files, emu_timings, python, observations=obs)
    file_samples = ci.packing.whole_file_samples(files, emu_timings, python)
    limit = ci.cuts.keep_limit(ci.session, wall_budget() if target is None else target)
    command_base = ["env", f"NVGPU_LEAN_GPU={EMULATED_GPU}", "bash", "tools/nvgpu_lean_run.sh",
                    "python3", "tools/armada/ci.py", "gpu-lane", "--tests={tests}", "--out={out}",
                    "--cache={cache}", "--processes=1", f"--task-deadline={int(ci.session.DEADLINE)}"]
    entries = []
    for index, name in enumerate(files, start=1):
        component_rows = [ci.row(python, *row) for row in rows[name]]
        command = [*command_base, f"--expected-rows={' '.join(component_rows)}"]
        file_sample = file_samples.get(name)
        hist = histories.get(name)
        parts = [
            _emulated_row_price(python, row_file, row_group, obs, file_sample, hist, limit)
            for row_file, row_group in rows[name]
        ]
        weight = sum(EMULATED_SECONDS if proven is None else proven for proven, _ in parts)
        unresolved = (
            sum(
                max(proven or 0.0, dl) if dl is not None
                else (EMULATED_SECONDS if proven is None else proven)
                for proven, dl in parts
            )
            if any(dl is not None for _, dl in parts)
            else None
        )
        entries.append({"name": f"{python}-emulated-{index}", "python": python, "tests": name, "split": "",
                        "rows": component_rows, "weight": weight or EMULATED_SECONDS,
                        **({"unresolved_deadline": unresolved} if unresolved is not None else {}),
                        "gpu": 1, "size": EMULATED_SIZE, "command": command, **stamped})
    return entries
"""The cache policies whose tasks run alike what they run (`keyed`): a cold plan's rows are looked up as
under 'on' and none is kept, so each task runs the rows 'on' would run had it kept none."""


def keyed(entries: list[dict]) -> list[dict]:
    """`entries`, each with the `key` armada keeps its recorded use under (its `keyOf`): the rows it runs (a
    site's judge by its name), whether it was kept (it looks its rows up and runs none) and how it runs them
    (the cache's policy and the census's compiles, each its own use), never an entry's
    name or weight, which each plan cuts anew. A task that recurs then packs on what it used, not on its
    class's estimate (2026-11-07: no record of a task ever matched the next plan's, and each container's
    CPU was about a quarter used). The 'cold' policy runs a row the cache does not keep as 'on' does, only
    finding none kept, so its tasks' use is keyed as 'on''s (`USED_ALIKE`): keyed apart, none of a cold
    plan's 3,133 tasks matched one of the 1,816 the store had measured, and each was packed on the fleet's
    default (main 90109fc1ee5; under 'on' 1,250 matched). The entry's own policy, which its task runs and
    its rows record under, is unchanged. Hashed: a kept task's entry, which travels whole as one
    environment string, holds up to `KEPT_BYTES` of row names already."""
    def key(entry: dict) -> str:
        cache = entry.get("cache")
        identity = {"rows": entry.get("rows") or [entry["name"]],
                    "kept": ci.session.KEPT_AT in entry["tests"],
                    "cache": USED_ALIKE.get(cache, cache) if isinstance(cache, str) else cache,
                    "census": entry.get("census"),
                    # A site run inline draws and judges its row's every unit, a use apart from its judge's.
                    **({"inline": True} if entry.get("inline") else {}),
                    # A row run on emulated GPUs, a use apart from its file's CPU tasks' (`emulated_entries`).
                    **({"gpu": entry["gpu"]} if entry.get("gpu") else {})}
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return [{**entry, "key": key(entry)} for entry in entries]


def collect_entries(names: list[str], timings: dict, target: float) -> list[dict]:
    """The newest Python's tasks that import `names` without running them (`collect`): each at most
    `target` seconds of files at the slowest per-file rate armada recorded for a collection (else
    `COLLECT_SECONDS`), and weighed at that. A collect task's rows split its seconds evenly, and the same
    files collect five times as long on one host class as on another, so the slowest rate keeps every task
    within the target on any host; weighed at the target, train 459's four tasks of 140 files started last
    and ran 485-910 s on Genoa hosts, and the run ended with them."""
    rates = [seconds for name, seconds in timings.get("rows", {}).items()
             if ":" in name and ci.parsed_row(name)[0] == ci.PYTHONS[-1]
             and ci.parsed_row(name)[2] == ci.COLLECT]
    rate = max(rates, default=ci.COLLECT_SECONDS)
    # The files a task holds within the target, one where a file alone takes longer; and no task holds none:
    # armada cannot grade a row its entry names that its task never reports.
    each = max(math.floor(target / rate), 1)
    count = math.ceil(len(names) / each)
    return [{"name": f"{ci.PYTHONS[-1]}-{ci.COLLECT}-{index + 1}", "python": ci.PYTHONS[-1],
             "tests": " ".join(held),
             "split": ci.COLLECT, "rows": [ci.row(ci.PYTHONS[-1], name, ci.COLLECT) for name in held],
             "weight": len(held) * rate}
            for index, held in enumerate(names[at::count] for at in range(count))]


KEPT_UNFOUND = "stale, not run: the plan kept it on a record this task did not find, "
"""How a kept row this task did not find or could not run begins what it says (`stale_row`)."""


def stale_row(python: str, name: str, group: str, why: str) -> dict:
    """Row `name` (in `group`'s group) with no verdict of its tests (`grading.STALE`), not run, saying `why`:
    a kept row this task did not find, which the queue runs again, or a unit its GPU lane cannot hold
    (`gpu_lane`), which the harness evidence says, never a red of a test nor its file's verdict (row
    7614: as a red of its own kind, the tier read it as its file's verdict and its tests' red)."""
    return {"name": ci.row(python, name, group), "exitCode": 1, "seconds": 0.0, "output": why,
            "tests": {}, "ynn_switched": [], "cells": {}, "timings": {ci.row(python, name, ""): 0.0},
            **ci.grading.red_as(ci.grading.STALE, [])}


def stale_cost(name: str, group: str, reading: "Reading") -> float:
    """What a kept row of test file `name` (in `group`'s group) costs a task that runs it, its record not
    found: its tests' recorded seconds, its check-1 sites' aside, which run apart (`own_tests`; a group's,
    `members`), each its recorded cost; a file the record does not name, nothing."""
    nodes = ci.run_keys.members(name, cut, reading) if (cut := ci.cut_of(group)) else reading.named(name)
    seconds = (reading.durations or {}).get(name, {})
    return sum(seconds[node] for node in nodes)


def sited(group: str) -> bool:
    """Whether a row's `group` is a check-1 site's judge's (`invocation.SITE`, its test's own, not a map
    task's draws span): never a file's whole ("") or a cut file's part (`k/n`)."""
    site = ci.invocation.SITE.fullmatch(group)
    return site is not None and site["start"] is None


def afforded(python: str, pending: list[tuple[str, list[str]]], kept: Container[tuple[str, str]],
             reading: "Reading", ends: float) -> Iterator[tuple[str, list[str], list[dict]]]:
    """For each process, the files to run here and the stale rows the queue runs in parallel.

    A lookup task can hold hundreds of files. After every lookup, price just its misses
    together against the same wall budget as a cold task. Even when they fit, each process
    still needs time left on the clock when its turn comes.
    """
    costs = {(name, group): ci.stale_cost(name, group, reading)
             for group, tests in pending for name in tests
             if (name, group) in kept and not ci.sited(group)}
    total = sum(costs.values())
    budget = wall_budget()
    for group, tests in pending:
        fitting, stale = [], []
        left = ends - time.monotonic()
        for name in tests:
            if (name, group) not in kept:
                fitting.append(name)
                continue
            if ci.sited(group):
                why = "a check-1 site's judge runs only beside its maps"
            elif total > budget:
                why = f"its task's misses total {total:.0f} s past the {budget:.0f} s cold budget"
            elif (cost := costs[name, group]) > left:
                why = f"its {cost:.0f} s past the {left:.0f} s left"
            else:
                fitting.append(name)
                left -= cost
                continue
            stale.append(ci.stale_row(python, name, group, ci.KEPT_UNFOUND + why))
        yield group, fitting, stale


def collect(python: str, tests: list[str], out: Path, deadline: float) -> int:
    """Import `tests` under `python` without running them and write one verdict row a file: red
    where collecting it errs or skips on a missing import, which running it would have."""
    began = time.monotonic()
    found, done = ci.collection.collected(python, tests, deadline, tolerant=True)
    output = done.stdout + done.stderr
    errors: dict[str, str] = {}
    skipped: dict[str, dict[str, str]] = {}
    collectors: dict[str, list[str]] = {}
    if isinstance(found, ci.collection.Selection):
        for node in found.collectors:
            collectors.setdefault(ci.grading.owning(node), []).append(node)
        for name in found.errors:
            if name in tests:
                errors[name] = found.diagnostics.get(name, "")
        for node, reason in found.skipped_imports.items():
            if (owner := ci.grading.owning(node)) in tests:
                skipped.setdefault(owner, {})[node] = reason
    if (not isinstance(found, ci.collection.Selection)
            or not (done.returncode == 1 or ci.grading.clean_exit(done.returncode, selected=bool(found.nodes)))
            or (found.errors and not set(found.errors).issubset(tests))):
        why = f" ({found})" if isinstance(found, str) else ""
        fallback = f"pytest --collect-only exited {done.returncode}{why}\n{output[-4000:]}"
        for name in tests:
            errors.setdefault(name, fallback)
    elif done.returncode == 1 and not (errors or skipped):
        errors = dict.fromkeys(tests, f"pytest --collect-only exited {done.returncode}\n{output[-4000:]}")
    seconds = (time.monotonic() - began) / len(tests)
    # A collection runs no test, so it moved no site onto YNNPACK's fusions: counted, not unknown.
    rows = []
    for name in tests:
        causes = ci.grading.import_causes(skipped.get(name, {}).items())
        if name in errors:
            causes.append({"node": name, "kind": "collect", "message": errors[name]})
        nodes = sorted({item["node"] for item in causes})
        rows.append({"name": ci.row(python, name, ci.COLLECT), "exitCode": int(bool(causes)),
                     "seconds": seconds, "output": "\n".join(item["message"] for item in causes),
                     "collectors": collectors.get(name, []),
                     "ynn_switched": [], "cells": {},
                     **({**ci.grading.red_as(ci.COLLECT, nodes), "failure_causes": causes} if causes else {})})
    ci.running.write_verdict(out, rows)
    return 0
