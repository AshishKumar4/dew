"""The inputs, keys and records of a test run (ci.py's): what a row's key is made of (`Reading`,
`cache_key`, `inputs`, the host's class), the record a green run writes and main's name for it (`record`,
`baselined`, `result_pointer`), and a check-1 site's marks and artifacts (`sites`, `site_inputs`). Loaded
by ci.py by its path, as its neighbours are; it loads the neighbours these read (session.py, records.py and
the rest), which ci.py takes from it: one module of each serves both files, so a test that patches one
patches every caller's."""

import collections
import concurrent.futures
import dataclasses
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from collections.abc import Callable, Collection, Container, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from costs import Mark

HERE = Path(__file__).resolve().parent
PARITY_STAGES = HERE.parents[1] / "src" / "dew" / "parity_stages.py"


@functools.cache
def loaded(path: Path):
    """The module at `path`, loaded once by its path: ci.py and this file run as a script or are loaded by the
    tests, and put nothing on sys.path. ci.py's one loader (`ci._loaded`), of its neighbours here and the
    gate's standard-library contract the plan shares (tests/check1_wire.py), as of this file's."""
    spec = importlib.util.spec_from_file_location(f"armada_{path.stem}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


session, records, followed, digests, grading, costs, cuts, rows = (
    loaded(HERE / f"{name}.py")
    for name in ("session", "records", "followed", "digests", "grading", "costs", "cuts", "rows"))
invocation = session.invocation
(store, record_key, green_key, main_key, baseline_key, Unread, UNREAD, epoch, begun, recorded, written,
 red_key, revoked) = (
    records.store, records.record_key, records.green_key, records.main_key, records.baseline_key,
    records.Unread, records.UNREAD, records.epoch, records.begun, records.recorded, records.written,
    records.red_key, records.revoked)
parsed_row, cut_of, units = rows.parsed_row, rows.cut_of, digests.units
prepares = loaded(HERE / "prepares.py")
VARIED = rows.VARIED



COLLECT = "collect"
"""The split of a task that imports test files without running them."""


@dataclasses.dataclass
class Reading:
    """One reading of the checkout's inputs (`cache_key`): each input's part by its path, and each module's
    units by its path, read once, by whichever of the threads looking rows up asks first. A reading lasts
    while the checkout stands still: a plan's lookups, gpu_tier's, a task's before its tests run (2026-10-31:
    train 368's plan read each of a row's ~3,000 inputs again for each of 1,682 rows, 9.5 minutes before its
    first task)."""

    parts: dict[str, bytes] = dataclasses.field(default_factory=dict)
    modules: dict[str, dict[str, bytes] | bytes] = dataclasses.field(default_factory=dict)
    durations: dict[str, dict[str, float]] | None = None
    cuts: dict[tuple[str, int, bool], list[list[str]]] = dataclasses.field(default_factory=dict)
    lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
    making: dict[tuple[str, str], threading.Lock] = dataclasses.field(default_factory=dict)
    """Each part's and module's own lock (`once`), made under `lock`."""

    def cut(self, name: str, count: int, *, evenly: bool = False) -> list[list[str]]:
        """File `name`'s tests cut into `count` groups (`members`), a dry prepare's by their count where
        `evenly` (prepares.py's `prepared_cut`), the record parted by file once a reading and each cut once
        (train 662's plan: 3,620 group keys each parsed the record, a minute of two)."""
        # Under the lock: the plan's threads share a reading (train 679: a half-parted record cut empty).
        with self.lock:
            if self.durations is None:
                self.durations = parted_record(session.cut_record())
            if (name, count, evenly) not in self.cuts:
                own = own_tests(name, self.durations.get(name, {}))
                self.cuts[(name, count, evenly)] = (
                    prepares.prepared_cut(list(own), count) if evenly
                    else session.planned(name, list(own), list(own.values()), count))
            return self.cuts[(name, count, evenly)]

    def named(self, name: str) -> list[str]:
        """Every test of file `name` the cut's record names (`cut`), whatever group holds it."""
        return [node for group in self.cut(name, 1) for node in group]

    def once[T](self, table: dict[str, T], kind: str, key: str, make: Callable[[], T]) -> T:
        """`table`'s `key`, made by `make` once: a thread asking for it while another makes it waits for
        that one, never for another key's (a plan's 32 lookup threads waited 2,245 thread-seconds on one
        lock while each input was read in turn under it, its file system reads among them)."""
        found = table.get(key)
        if found is None:
            with self.lock:
                own = self.making.setdefault((kind, key), threading.Lock())
            with own:
                found = table.get(key)
                if found is None:
                    found = table[key] = make()
        return found

    def part(self, path: str) -> bytes:
        """Input `path`'s part of a key: a unit's digest (`unit`), or its contents' (`digests.contents`)."""
        return self.once(self.parts, "part", path, lambda: self.read(path))

    def read(self, path: str) -> bytes:
        module, _, executed = path.partition(followed.CODE)
        if not executed or executed == followed.WHOLE or not Path(module).is_file():
            return digests.contents(path)
        found = self.once(self.modules, "module", module, lambda: units(module))
        return (found.get(executed) or digests.MISSING) if isinstance(found, dict) else found


APART = b"\0each whole file in a pytest of its own"
"""What a whole file's key holds beside its inputs: that its run was its process's alone (`cache_key`)."""


def cache_key(common: str, name: str, split: str, depends: list[str],
              reading: Reading | None = None) -> str:
    """The key of test file `name`'s row in `split`'s group whose run executed or read `depends`
    (executed.py): its `inputs`' contents, its directories' entries, `common`, and for a group of a split
    file, the group, the tests split.py cuts into it from the durations record (`members`) and the names of
    all it holds for the file (`Reading.named`), the record's only part a run's outcome depends on: not
    their seconds, which each train's fold of main's durations moves (every
    train re-keyed its split files and reran them cold, row 2000).
    A check-1 site's judge is keyed by its test, its inputs its map tasks' with its own (`site_inputs`): the
    site's key; a map task's, by its seeds besides (`sites`). The inputs as `reading` finds them: the keys of
    one reading read each input once, however many rows name it. The parts it hashes are `key_parts`'."""
    return hashed(common, key_parts(name, split, depends, reading))


def hashed(common: str, parts: Sequence[tuple[str, bytes]]) -> str:
    """The key of a row whose run shares `common` and whose own `parts` are these (`key_parts`)."""
    digest = hashlib.sha256(common.encode())
    for _, part in parts:
        digest.update(part)
    return digest.hexdigest()


JUDGED_CELLS = b"\0its cells' draws among its inputs"
"""What a check-1 site judge's `site` part holds beside its split: its inputs cover the draws of each cell
drawn alone (`site_inputs`), so a judge's green recorded while they did not keys otherwise and stands no
more."""


def key_parts(name: str, split: str, depends: list[str], reading: Reading | None = None,
              stated: Mapping[str, str] | None = None) -> list[tuple[str, bytes]]:
    """What a row's key (`cache_key`) hashes beside what every row's run shares, in its order, each part
    named: each input by its path (`inputs`, its path and what `reading` finds of it, or, of a run on another
    host, what that host `stated` of it: `left_ran`), a test node by `node`,
    a whole file's run apart by `apart`, a check-1 site by `site`, and a group by `group` (its split, and for
    a cut group the tests split.py cuts into it and those the record names for the file). The names are what a
    lookup that misses says changed (`changed_parts`)."""
    reading = Reading() if reading is None else reading
    # A test node's (`file::test`) inputs are its file's, the node named beside them.
    parts = [(path, path.encode() + (bytes.fromhex(stated[path]) if stated is not None and path in stated
                                     else reading.part(path)))
             for path in inputs(grading.owning(name), depends)]
    if "::" in name:
        parts.append(("node", name.encode()))
    if not split:
        # A whole file's run is its own process's (ci.py's `task`): a green run beside others, which may
        # have passed on what they left in it, is none of its (row 3924's review).
        parts.append(("apart", APART))
    if site := invocation.SITE.fullmatch(split):
        judge = site["start"] is None and not site["inline"]
        parts.append(("site", split.encode() + (JUDGED_CELLS if judge else b"")))
    elif split and split != COLLECT:
        # A process variant's (`varied`) by its name beside its cut's tests; a whole file's variant, its name.
        # And every test its record names for the file: one it drops joins a group by the collection alone
        # (`session.kept`), a group whose own tests, and key, stood (review: its row reused, the test unrun).
        cut = cut_of(split)
        evenly = prepares.prepared_group(split, VARIED)
        # Measured dry-prepare cuts encode the complete collected variant digest and its slice.
        held = ([members(name, cut, reading, evenly=evenly), reading.named(name)]
                if cut and not (evenly and cut.startswith("p")) else [])
        parts.append(("group", split.encode() + (json.dumps(held).encode() if cut else b"")))
    return parts


def part_digests(parts: Sequence[tuple[str, bytes]]) -> dict[str, str]:
    """Each named part's digest, in its order, as a record keeps them (`record`) and a miss compares them
    (`changed_parts`)."""
    return {name: hashlib.sha256(part).hexdigest()[:16] for name, part in parts}


FIXTURE_PROBES = f"{followed.PROBED}tests/fixtures/fetched/"
"""The probes whose answers a record keeps (`probe_answers`): a fetched fixture's, those alone."""


def probe_answers(parts: Sequence[tuple[str, bytes]]) -> dict[str, str]:
    """Each fetched fixture's probe answer (`FIXTURE_PROBES`), in its order (`digests.probed`: "missing",
    "directory", or "file" with its size and whether it executes), by its part's name: what a record keeps of
    those probes beside their digests (`record`), so a later lookup that misses on one alone states what was
    answered then and now (a fixture probe's record answer could not be told from its
    digest). Never a file's bytes, which a probe reads none of, and no other path's answer."""
    return {name: part[len(name.encode()):].decode(errors="replace")
            for name, part in parts if name.startswith(FIXTURE_PROBES)}


UNRECORDED = "unrecorded"
"""What a row's lookup that missed names as changed where its last run kept no parts to compare (`changed_parts`):
no input, so no part's sole change (ci.py's `reusable`)."""


def changed_parts(kept: Mapping[str, str] | None, now: Mapping[str, str]) -> list[str]:
    """Every part of `now` (parts' digests in their order, `part_digests`) whose digest is not the one a
    record `kept`, then every part `kept` holds that `now` lacks: what a row's lookup that missed found
    changed since its last run (ci.py's `green_record`), so the inputs that rerun rows are named from data,
    each of them (2026-12-01: naming only the first in key order blamed the parts that sort first, `limit:`
    and `lookup:`, for rows other parts changed too). `["unrecorded"]` where the record kept none."""
    if kept is None:
        return [UNRECORDED]
    return [name for name, found in now.items() if kept.get(name) != found] + [
        name for name in kept if name not in now]


def tally_changes(rows_: Sequence[tuple[str, str]], changes: Mapping[tuple[str, str], list[list[str]]],
                  weights: Mapping[tuple[str, str], float], changed: dict[str, float],
                  alone: dict[str, float] | None) -> None:
    """What changed since the last run of each of `rows_` (rows a plan did not keep), by the seconds of the
    rows it reran (`weights`, one where none is given): every part that changed (`changes`, each row's first
    class's, `changed_parts`) into `changed`, and the parts that alone changed into `alone`."""
    for each in rows_:
        if changes.get(each):
            parts, weight = changes[each][0], weights.get(each, 1.0)
            for part in parts:
                changed[part] = changed.get(part, 0.0) + weight
            # A change none can name (`UNRECORDED`) is no part's sole one.
            if alone is not None and len(parts) == 1 and parts[0] != UNRECORDED:
                alone[parts[0]] = alone.get(parts[0], 0.0) + weight


PROBES_SAID = 3
"""How many probe-only misses a plan states for each Python (`probe_misses`): bounded, a row each."""


def probe_miss(changed: list[str], found: Mapping,
               parts: Sequence[tuple[str, bytes]]) -> dict[str, str] | None:
    """Where a row's lookup changed only a fetched fixture's probe (`changed`, `changed_parts`,
    `FIXTURE_PROBES`): its part, the path it probes normalized, what it answers here and what its record
    (`found`) kept answered (`probe_answers`; "not kept" by a record written before its answers were), and
    its part's digest here and at the record; else None."""
    if len(changed) != 1 or not changed[0].startswith(FIXTURE_PROBES):
        return None
    part = changed[0]
    return {"part": part, "path": os.path.normpath(part.removeprefix(followed.PROBED)),
            "here": probe_answers(parts).get(part, "not probed here"),
            "then": (found.get("probes") or {}).get(part, "not kept"),
            "digest here": part_digests(parts).get(part, ""),
            "digest then": (found.get("parts") or {}).get(part, "")}


def probe_misses(python: str, rows_: Sequence[tuple[str, str]],
                 probes: Mapping[tuple[str, str], list[dict[str, str]]]) -> list[str]:
    """A plan's statement of the first `PROBES_SAID` of `rows_` a fixture's probe alone reran (`probe_miss`,
    their first class's), each a line ending its own: the answer behind each digest and the record schema it
    was read in, so such a miss is attributed from data."""
    said = [(each, probes[each][0]) for each in rows_ if probes.get(each)][:PROBES_SAID]
    return [f"plan: {python}: a probe alone changed for {rows.row(python, name, group)}: {miss['part']} "
            f"(path {miss['path']}) answers {miss['here']!r} here and answered {miss['then']!r} at its "
            f"record; its part {miss['digest here']} here, {miss['digest then']} recorded "
            f"({records.CACHE_PREFIX}/{python})\n" for (name, group), miss in said]


def kept_token(name: str, group: str, at: str) -> str:
    """The token of file `name`'s row in `group` ("" for the whole file), kept where `at` says
    (`session.KEPT_AT`)."""
    return f"{name}{session.GROUP_AT + group if group else ''}{session.KEPT_AT}{at}"


KEPT_BYTES = 64 * 1024
"""The most bytes of tokens and row names a kept task holds: its entry travels whole as one environment
string (armada's ARMADA_ITEM) and its tokens as one argument (--tests), each of which Linux starts no process
with past 131,071 bytes (MAX_ARG_STRLEN); half of that, for the entry's other fields (2026-10-31: main
de315f9a05's kept rows were one task, whose 149,515-byte argument started none)."""


def kept_tasks(
    python: str,
    found: Mapping[tuple[str, str], str],
    target: float,
    weighed: Mapping[tuple[str, str], float] | None = None,
) -> list[tuple[list[tuple[str, str]], float]]:
    """The rows `found` kept (`reusable`), packed into `(rows, cold_total)` lookup tasks of at most
    `target` lookups and `KEPT_BYTES` of tokens and names so unchanged files share one container rather
    than scaling containers with total suite size. When `weighed` is supplied for rows that can run cold
    on miss, `cold_total` accumulates their non-additive fallback cost (capped at `session.DEADLINE`) so
    the scheduler runs kept bundles early instead of at the end of LPT queues (row 19236); lookup-only
    callers omit `weighed` (`cold_total == 0.0`)."""
    tasks: list[tuple[list[tuple[str, str]], float]] = []
    held: list[tuple[str, str]] = []
    size, cold_sum = 0, 0.0
    for name, group in sorted(found):
        # Its token, its row's name, and the JSON quotes and separators around them.
        token = kept_token(name, group, found[(name, group)])
        cost = len(f"{token} {rows.row(python, name, group)}".encode()) + 6
        row_cold = max(float(weighed.get((name, group), 1.0)), 1.0) if weighed is not None else 0.0
        if held and (len(held) >= max(int(target), 1) or size + cost > KEPT_BYTES):
            tasks.append((held, min(cold_sum, float(session.DEADLINE))))
            held, size, cold_sum = [], 0, 0.0
        held.append((name, group))
        size += cost
        cold_sum += row_cold
    return tasks + ([(held, min(cold_sum, float(session.DEADLINE)))] if held else [])


def kept_of(tests: list[str]) -> tuple[list[str], dict[tuple[str, str], tuple[str, str]]]:
    """A task's `tests`, each a file's name, or a kept row's token, its file's name with its group where
    it has one and where its green run is kept (`session.KEPT_AT`): the files the task runs whole, those
    kept among them, and each kept row's class and key by its file and group."""
    names, kept = [], {}
    for test in tests:
        # Where its green run is kept follows the last mark: a row's group may hold one of its own (a process
        # variant's, `varied`).
        at_row, _, at = test.rpartition(session.KEPT_AT) if session.KEPT_AT in test else (test, "", "")
        name, _, group = at_row.partition(session.GROUP_AT)
        if not group:
            names.append(name)
        if at:
            held, _, key = at.partition(":")
            kept[(name, group)] = (held, key)
    return names, kept




SHARED_PARTS: dict[str, dict[str, str]] = {}
"""What every row's run shares (ci.py's `shared`, `lane_inputs`, `prepare_shared`), by its hash: its parts'
digests (`part_digests`), which a record keeps beside its own (`record`) for a lookup that finds no run on
these shared inputs to name the part that changed."""


def inputs(name: str, depends: list[str]) -> list[str]:
    """What test file `name`'s key covers, given that its run executed or read `depends`: those, its own code
    whole (followed.py's `WHOLE`), and the import lookups that found each module it executed under src/ or
    tools/ (`digests.lookups`): a module or package of its name added beside one it imported (which
    shadows it), or an __init__.py added to a namespace package on the way to one, which executes as the
    import passes, changes its key; a module of another name added beside it does not, unless an import its
    run tried and failed looks for that name (followed.py's `missed`). tools/ is searched so, as a test puts
    it, or a directory under it, on sys.path and imports a tool by its name; src/'s own entries every key
    covers (`shared`). The
    harness's own modules (tools/armada/, which runs every test process and records it, `SHARED`) are no
    import of a test's, so their lookups are none of its inputs (train 296's one
    added tool reran 1,794 of 1,795; train 668: one module added to nn/backbones re-keyed 589 rows)."""
    own = f"{name}{followed.CODE}{followed.WHOLE}"
    return sorted({own, *(path for path in depends if not digests.built_input(path)),
                   *(looked for path in depends
                     for looked in digests.lookups(path.partition(followed.CODE)[0]))})


def cpu_class() -> str:
    """This host's CPU microarchitecture, the one class the records, the tests' compilation cache and
    the shared XLA bundles key it by (`digests.host`)."""
    return digests.host().cpu_class()


def device_class(network: bool = False, *, timeout: float | None = None) -> str:
    """The class a task's results belong to (host.py's `device_class`)."""
    return digests.host().device_class(network, cpu=cpu_class(), timeout=timeout)


gpu_query = digests.host().gpu_query


@functools.cache
def head_commit() -> str | None:
    """The commit this checkout is at, which a task's records of it name (`main_key`), or None outside git."""
    found = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    return (found.stdout.strip() or None) if found.returncode == 0 else None


BASELINES = "DEW_BASELINES"
"""The commit a task's run with its records off (`ci.RECORDS`) writes its green dry prepares' baselines
of (`baselines`), named only by the land queue's stale-row pass (ops queue/land.sh, suspect.sh
--baselines), which runs on the very commit CI graded the rows CI left unrun, so a train that publishes
has its baseline whole: its stale rows wrote none (row 13049). A suspect's comparisons name none, and read
baselines alone: one written between two of their lookups would grade the same omission two ways.
Written only where it is this checkout's commit, keyed by it; the rows are graded against the mainline as
ever (`records.MAINLINE`)."""


def baselines_asked() -> bool:
    """Whether this run is told to write its commit's baselines with its records off (`BASELINES`)."""
    return (given := os.environ.get(BASELINES)) is not None and given == head_commit()


def baselines(python: str, rows: list[dict], held: str) -> set[str]:
    """Rows whose required baseline could not be sealed into the task's durable result outbox."""
    return {r["name"] for r in rows if not baselined(python, r["name"], held, r)}


def due(ran: Mapping) -> bool:
    """Whether this green dry prepare owes its commit a baseline."""
    return ran.get("exitCode") == 0 and "unprepared" in ran


def baseline_target(python: str, place: str, held: str = "__worker__") -> str:
    """An assignment's expected shared name, with its worker CPU class supplied at verified completion."""
    commit = head_commit()
    if commit is None:
        raise ValueError("a required prepare needs its submitted commit")
    return baseline_key(commit, python, place, held)


HELD_TO_MAIN = "DEW_OUTBOX_PREPARES"
"""Set where the controller that plans publishes a kept prepare's baseline from main's: a plan then keeps a
prepare unchanged since main (`has_prepare_baseline`), as one that publishes none never may."""


def has_prepare_baseline(python: str, place: str, held: str, row: dict, token: str, *,
                         until: float | None = None, mains: bool = False) -> bool:
    """Whether the cells a reused prepare's `row` left unprepared are this commit's baseline, or with `mains`,
    where it has none, main's (`mainline`), which the controller then publishes for this commit from main's
    own, checked again (`HELD_TO_MAIN`): a reused prepare establishes none itself."""
    commit = head_commit()
    if commit is None:  # no commit baseline is required outside a checkout
        return True
    if not isinstance(row.get("unprepared"), list):
        return False
    for each in (commit, records.mainline() if mains else None):
        if each is None:
            continue
        try:
            baseline = recorded(baseline_key(each, python, place, held), token, until=until)
        except ValueError:  # a malformed baseline establishes no cells
            return False
        if baseline is not None:
            return (isinstance(baseline, dict) and baseline.get("unprepared") == row["unprepared"]
                    and baseline.get("unprepared_cells") == row.get("unprepared_cells"))
    return False


def baselined(python: str, place: str, held: str, ran: dict, *, green: str | None = None) -> bool:
    """Attach the publication request to the actual result row; its cells already travel in the durable outbox."""
    if not due(ran) or head_commit() is None or "cached" in ran:
        return True
    owned = os.environ.get("DEW_REQUIRED_OUTBOX_STORE")
    if not owned or owned != os.environ.get("DEW_XLA_CACHE_URL"):
        return False
    ran["prepare_publication"] = {"key": baseline_target(python, place, held),
                                  **({"green": green} if green is not None else {})}
    return True


def result_pointer(row_: dict, held: str, key: str, *, retry: bytes | None = None) -> None:
    """The existing result outbox, rather than a best-effort worker PUT, owns pointer publication."""
    if os.environ.get("DEW_PUBLISH_RESULT_POINTERS") == "1":
        ref: dict = {"class": held, "green": key}
        if retry is not None:
            # Only a failed seal needs the exact record in the durable result. The row is already beside it.
            record = json.loads(retry)
            del record["row"]
            ref["record"] = record
        row_["result_pointer"] = ref


def parted_record_with_cold(
    path: Path = invocation.DURATIONS,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]], frozenset[str]]:
    """The durations record by test file, each file's tests in node-id order (cold-floored `cost` and warm
    seconds), alongside the node ids whose entry carries a recorded cold time (`session.costs_and_warm`)."""
    parted: dict[str, dict[str, float]] = {}
    warmed: dict[str, dict[str, float]] = {}
    record, warm, cold = session.costs_and_warm(path)
    for node in sorted(record):
        owner = grading.owning(node)
        parted.setdefault(owner, {})[node] = record[node]
        warmed.setdefault(owner, {})[node] = warm[node]
    return parted, warmed, cold


def parted_record(path: Path = invocation.DURATIONS) -> dict[str, dict[str, float]]:
    """The durations record by test file, each file's tests in node-id order; `path`, the record a task's
    groups are cut by where it is another's (`session.cut_record`: a GPU tier's own seconds)."""
    return parted_record_with_cold(path)[0]


def own_tests(name: str, tests: dict[str, float]) -> dict[str, float]:
    """Of file `name`'s recorded `tests`, those the file still defines (`session.standing`) but its check-1
    sites', which run apart (`sites`)."""
    return session.own(session.standing(name, tests), sites(name))


def members(name: str, split: str, reading: Reading | None = None, *, evenly: bool = False) -> list[str]:
    """The node ids split.py cuts into group `split` ("G/N") of test file `name`'s recorded tests but its
    sites' (`own_tests`), once a reading (`Reading.cut`): as the task's groups are cut, by their record's
    seconds (`session.cut_record`: a GPU tier's, its GPUs'), a dry prepare's by their count where `evenly`
    (`invocation.SPLIT_EVENLY`), so a row stands for no other cut's group."""
    index, count = (int(part) for part in split.split("/"))
    return (Reading() if reading is None else reading).cut(name, count, evenly=evenly)[index - 1]


SITE_MARK = re.compile(r"\bmark\.(?:" + "|".join(invocation.SHARDS) + r")\b")
"""A site's mark as a test file's source spells it (`sites`), which a file that holds none never parses."""


INPUTS = "/armada/inputs"
"""Where a judge's task finds its map tasks' artifacts (armada's `{inputs}`), each task's under
`<job>/<index>`, where armada names none (`armada_dir`)."""


def armada_dir(variable: str, default: str) -> Path:
    """The directory armada names to a task by `variable` (ARMADA_ARTIFACTS, ARMADA_INPUTS), which every task
    it starts holds, else where its container keeps it (`default`)."""
    return Path(os.environ.get(variable) or default)


def sites(name: str) -> "dict[str, Mark]":
    """Test file `name`'s tests marked one of `invocation.SHARDS`, each by its name in the file (a class's
    method's `Class.test_name`) with its mark (`Mark`). Read from the source, as `gangs` reads its models: the
    plan runs under a Python with no pytest (`pinned`) and imports no test, so it reads the mark on the test's
    own decorator, `@pytest.mark.check1_shards(seeds=S, per_task=P)` or `@pytest.mark.shards(units=N,
    per_task=P)`, of literal counts above zero, one a test, or a parameter's of the test's one literal
    parametrize list, `pytest.param(..., id="<id>", marks=pytest.mark.check1_shards(...))`, its site
    `test[id]`. A mark written otherwise (on a class or a module, on a parameter with no literal id or of a
    test parametrized twice, of counts computed, two on one test) would set its site aside from its file's
    tasks (`selected`) and plan none of its own, so nothing would run it: its file is refused, by the lines
    that hold it."""
    path = Path(name)
    text = path.read_text() if path.is_file() else ""
    return marked_sites(name, text) if SITE_MARK.search(text) else {}


@functools.cache
def marked_sites(name: str, text: str) -> "dict[str, Mark]":
    """`sites` of test file `name`, whose source is `text`, read once a text: each site's mark as its source
    declares it (`session.declared_marks`), its units staged and its looks as check 1 draws and judges them
    (`PARITY_STAGES`)."""
    stages = loaded(PARITY_STAGES)
    return {site: costs.Mark(stages.staged_units(declared) if check1 else declared, counts["per_task"],
                       line, declared, stages.staged_units(counts.get("conditioning", 0)),
                       counts.get("conditioning_per_task", 0), check1,
                       stages.looks(declared) if check1 else ())
            for site, (kind, counts, line) in session.declared_marks(name, text).items()
            for declared, check1 in [(counts[invocation.SHARDS[kind]], kind == "check1_shards")]}


def site_task(python: str, name: str, test: str, span: tuple[int, int] | None = None) -> str:
    """The task name of test file `name`'s site `test` under `python`: its judge's, or with `span` its map
    task's that draws those seeds. armada keeps a task's name where it is at most 80 of [A-Za-z0-9._-],
    which a judge waits on its map tasks by (`after`) and armada keeps a map task's seconds under, so it stays
    one from plan to plan: its file's stem and a digest of the file and test."""
    digest = hashlib.sha256(f"{name}::{test}".encode()).hexdigest()[:12]
    drawn = "" if span is None else f"-draws-{span[0]}-{span[1]}"
    return f"{python}-{Path(name).stem[:40]}-{digest}{drawn}"


def native_inputs(opened: set[str], recorded: set[str]) -> set[str]:
    """The fixture directories, each up to tests/fixtures, of what a task's processes opened natively
    (`watched`: an open no Python process recorded, as a tokenizer's Rust code makes): a native reader's
    probe beside what it opened is no record's, as followed.py's `PROBES` are Python's. The fetched store
    is none: its payloads are content-addressed, and a planner, which never downloads them, keys them as a
    task does (`digests.contents`)."""
    store = digests.FIXTURES / "fetched"
    return {str(parent) for name in opened - recorded if digests.FIXTURES in (path := Path(name)).parents
            and store != path and store not in path.parents
            for parent in path.parents if parent == digests.FIXTURES or digests.FIXTURES in parent.parents}


def wrote_inputs(depends: list[str], changed: Collection[str]) -> list[str]:
    """The inputs among a run's `depends` (followed.py's records, as `inputs` expands them for its key) that a
    file `changed` (`watched.changed`: written, removed or made) names: a file read, probed or run as a
    module, or the entries an import's lookup finds of its name (`followed.LOOKUP`, `digests.looked_up`). A
    directory's listing is weighed by none: a file made in it is new to every checkout a plan reads, so no
    plan finds the key it leaves."""
    written = []
    for item in depends:
        if item.startswith(followed.LOOKUP):
            looked = item[len(followed.LOOKUP):]
            if any(looked_entry(path, looked) for path in changed):
                written.append(looked)
        elif (path := item.removeprefix(followed.PROBED).partition(followed.CODE)[0]) in changed:
            written.append(path)
    return written


def looked_entry(path: str, looked: str) -> bool:
    """Whether `path` is an entry the import lookup of `looked` lists (`digests.looked_up`): its name, a
    module or package of any suffix beside it, or a package's own __init__ of any suffix; no file of another
    name (review: `held/__init__report.json` is none of `held`'s)."""
    parent, _, entry = path.rpartition("/")
    directory, _, name = looked.rpartition("/")
    return ((parent == directory and (entry == name or entry.startswith(f"{name}.")))
            or (parent == looked and entry.partition(".")[0] == "__init__"))


def drawn_inputs(python: str, row_name: str, depends: list[str] | None) -> None:
    """Keep what check-1 map task `row_name` ran on (`depends`, None where that is not known) among its
    artifacts, for its judge (`site_inputs`)."""
    _, name, group = parsed_row(row_name)
    site = invocation.SITE.fullmatch(group)
    assert site is not None and site["start"] is not None, row_name
    test, span = site["test"], (int(site["start"]), int(site["stop"]))
    cell = drawn_cell(test, [name])
    task = (site_task(python, name, test, span) if cell is None
            else f"{cell_task(python, name, test.partition('[')[0], cell)}-draws-{span[0]}-{span[1]}")
    kept = armada_dir("ARMADA_ARTIFACTS", ARTIFACTS) / f"{task}.inputs.json"
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps(depends))


def site_inputs(python: str, row_name: str, depends: list[str] | None) -> list[str] | None:
    """What row `row_name` of a check-1 site's task ran on (`invocation.SITE`), given what its own run
    executed and read (`depends`, None where that is not known): a judge's is its own and every one of its map
    tasks' (`drawn_inputs`), which it keys on with its own (`cache_key`), so the site's key covers what its
    draws ran, which the judge runs none of (an arm run as given, a branch of a later seed): its first wave's
    map tasks', and its later waves' where they ran (`costs.waves_of`), and each cell's drawn alone
    (`cell_task`), every draw its pool holds keyed; None where one of those is not known or not found. Any
    other row's, a map task's among them, as it is."""
    _, name, group = parsed_row(row_name)
    site = invocation.SITE.fullmatch(group)
    if site is None or site["start"] is not None:
        return depends
    test = site["test"]
    # Each map task's inputs, an attempt again's beside the first's, by the directory its artifacts are in,
    # the cell it drew alone ("" for the site whole, `cell_task`) and the span it drew, whatever cut the plan
    # made of its units (`cut_draws`).
    task, suffix = site_task(python, name, test), ".inputs.json"
    attempts: dict[tuple[Path, str, tuple[int, ...]], list[str] | None] = {}
    for path in armada_dir("ARMADA_INPUTS", INPUTS).rglob(f"{task}-*{suffix}"):
        drawn = path.name[len(task) + 1:-len(suffix)]
        cell, _, span = drawn.removeprefix("cell-").partition("-draws-") if drawn.startswith("cell-") else (
            "", "", drawn.removeprefix("draws-"))
        attempts[path.parent, cell, tuple(int(end) for end in span.split("-"))] = json.loads(path.read_text())
    mark = sites(name).get(test)
    # A judge's waves past its first ran only where it asked for them (`site_entries`), each whole: one that
    # judged without some judged over the waves before alone, its units drawn end to end from 0 to a look,
    # or to its last unit, its weighed check's among them. A map task missing from those is not known.
    spans = sorted({span for _, cell, span in attempts if not cell})
    ends = {*(look for look in mark.looks if look < mark.units), mark.units + mark.weighed} if mark else set()
    if (depends is None or not spans or not drawn_whole(spans, 0, spans[-1][1]) or spans[-1][1] not in ends
            or any(paths is None for paths in attempts.values())):
        return None
    # Every draw its pool holds keyed: each record a map task wrote beside its draws (`drawn_records`), a
    # cell's among them, has that task's own inputs beside it, or the judge keys nothing (a map task's inputs
    # lost, a tail of draws past an earlier look, an attempt again whose inputs another's would stand for).
    for path, record in drawn_records(python, name, test):
        cell = cell_digest(record["cell"]) if "cell" in record else ""
        if (path.parent, cell, (record["task_start"], record["task_stop"])) not in attempts:
            return None
    return sorted({*depends, *(path for paths in attempts.values() for path in paths or ())})


def site_records(python: str, name: str, test: str, *, include_cells: bool = False) -> list[dict]:
    """The records a judge's site's map tasks wrote among their artifacts beside their draws
    (`drawn_records`). Cell-only records (planning.py's `cell_entries`, drawing one cell alone) are excluded
    by default so cost estimation prices whole sites, and kept when `include_cells=True` for CPU-class
    provenance (planning.py's `site_classes`)."""
    return [record for _, record in drawn_records(python, name, test)
            if include_cells or "cell" not in record]


def drawn_records(python: str, name: str, test: str) -> list[tuple[Path, dict]]:
    """Each record a judge's site's map tasks wrote among their artifacts beside their draws (map_judge's
    `record_units`: `<site>.<start>-<stop>.seconds.json`), which its inputs hold (ARMADA_INPUTS), with where
    it is, a cell's drawn alone among them (check1_wire's CELL): what the judge's key keys (`site_inputs`)."""
    held = sites(name)
    if test not in held:
        return []
    found = []
    for path in armada_dir("ARMADA_INPUTS", INPUTS).rglob("*.seconds.json"):
        record = json.loads(path.read_text())
        python_, _, rest = record["site"].partition("::")
        node = rest.rpartition("::")[0]
        if (python_, grading.owning(node)) == (python, name) and session.site_name(node, held) == test:
            found.append((path, record))
    return found


def drawn_cell(test: str, names: Sequence[str]) -> str | None:
    """The cell a site's map task drawing `test` (`invocation.SITE`'s) draws alone (planning.py's
    `cell_entries`): `test[id]`'s parameter id, where its files (`names`) mark `test` the site and not
    `test[id]`, a parameter's own site (`sites`); None otherwise."""
    site, bracket, cell = test.partition("[")
    marked = [sites(name) for name in names]
    if not bracket or any(test in held for held in marked) or not any(site in held for held in marked):
        return None
    return cell.removesuffix("]")


def cell_digest(cell: str) -> str:
    """Cell `cell`'s name in its map tasks' inputs (`cell_task`)."""
    return hashlib.sha256(cell.encode()).hexdigest()[:12]


def cell_task(python: str, name: str, test: str, cell: str) -> str:
    """Where the map tasks of site `test`'s cell `cell` drawn alone keep their inputs for its judge
    (`site_inputs`): under the judge's task name (`site_task`), which finds them by it, the cell by its
    digest (`cell_digest`)."""
    return f"{site_task(python, name, test)}-cell-{cell_digest(cell)}"


def _site_judge(python: str, row_name: str) -> str:
    """The check-1 judge row name corresponding to a map task's `row_name`."""
    _, name, group = parsed_row(row_name)
    site = invocation.SITE.fullmatch(group)
    assert site is not None and site["start"] is not None, row_name
    test = site["test"]
    return rows.row(python, name, test.partition("[")[0] if drawn_cell(test, [name]) else test)


def revocation_targets(
    python: str,
    entry: Mapping[str, object],
    common: str,
    *,
    prepare_common: str | None = None,
) -> dict[str, list[str]]:
    """Controller-authorized epoch key templates (with `__worker__` placeholder) keyed by verdict row name.

    Shared by the trainci planner and recorder so every red row can only request outbox revocation of its own
    assigned epoch keys. Emulated GPU entries return empty because their device class is resolved on the GPU node.
    """
    if entry.get("gpu") or not python:
        return {}
    tokens = str(entry.get("tests") or "").split()
    if not tokens:
        return {}
    raw_rows = entry.get("rows")
    row_names: list[str] = []
    if isinstance(raw_rows, Sequence) and not isinstance(raw_rows, (str, bytes)):
        for item in raw_rows:
            if isinstance(item, str):
                row_names.append(item)
            elif isinstance(item, Mapping):
                row_name = item.get("name")
                if isinstance(row_name, str):
                    row_names.append(row_name)
    if any(t.startswith(prepares.TOKEN) for t in tokens):
        if not prepare_common or not row_names:
            return {}
        return {r: [records.epoch_key(python, r, "__worker__", prepare_common)] for r in row_names}
    split = str(entry.get("split") or "")
    if ".draws-" in split:
        if len(tokens) != 1:
            return {}
        site = invocation.SITE.fullmatch(split)
        if site is None or site["start"] is None:
            return {}
        map_row = rows.row(python, tokens[0], split)
        judge = _site_judge(python, map_row)
        return {map_row: [records.epoch_key(python, judge, "__worker__", common)]}
    if not row_names and entry.get("after") and len(tokens) == 1:
        row_names = [rows.row(python, tokens[0], split)]
    return {r: [records.epoch_key(python, r, "__worker__", common)] for r in row_names}


def revocation(python: str, row_: Mapping, held: str, classes: Iterable[str]) -> tuple[str, dict[str, str]]:
    """The row whose earlier greens red run `row_` revokes, and the name of the epoch it is to begin there on
    each class it revokes them on, a fresh one, known before anything begins it: itself, on its own class
    `held` and every other a lookup reads (`classes`), as a green of any stands for them all. A check-1 site's
    red (a map task's, its judge's, its run inline) revokes the site's verdict, its judge's row
    (`_site_judge`). A judge that asks for its later map tasks (`more`) has given no verdict of the site's
    yet, and revokes its own class's."""
    name = row_["name"]
    site = invocation.SITE.fullmatch(parsed_row(name)[2])
    asks = site is not None and site["start"] is None and row_.get("more")
    place = name if site is None or site["start"] is None else _site_judge(python, name)
    return place, {each: uuid.uuid4().hex for each in ([held] if asks else [held, *classes])}


Reds = Mapping[str, tuple[str, dict[str, str]]]
"""A task's reds, each by its row: the row it revokes and the epochs it is to begin there (`revocation`)."""


def revocations(python: str, rows: list[dict], classes: Iterable[str], network: bool,
                held_class: str | None) -> dict[str, tuple[str, dict[str, str]]]:
    """Each red of `rows`' `revocation`, by its row; none where the task keeps no records."""
    reds = [row_ for row_ in rows if row_["exitCode"] != 0]
    if not reds or not os.environ.get("DEW_XLA_CACHE_TOKEN") or "DEW_XLA_CACHE_URL" not in os.environ:
        return {}
    held = device_class(network) if held_class is None else held_class
    return {row_["name"]: revocation(python, row_, held, classes) for row_ in reds}


def outboxed() -> bool:
    """Whether trainci's controller begins the epochs of this task's reds under the names they ask
    (`DEW_OUTBOX_EPOCHS`, which a controller that reads no names never sets): its outbox is then their one
    writer, which each red asks (`requested`), and the task begins none of its own."""
    owned = os.environ.get("DEW_REQUIRED_OUTBOX_STORE")
    return bool(owned) and owned == os.environ.get("DEW_XLA_CACHE_URL") and (
        os.environ.get("DEW_OUTBOX_EPOCHS") == "1")


def requested(python: str, rows: list[dict], reds: Reds, common: str) -> None:
    """Give each red of `rows` its request to trainci's outbox (`outboxed`): the key of each epoch it ends and
    the name of the one to begin there (`reds`, `revocations`). Asked before its verdict is first written, so
    no red reaches the controller without it."""
    for row_ in rows:
        if row_["name"] in reds:
            place, names = reds[row_["name"]]
            row_["pending_revocations"] = [
                {"key": records.epoch_key(python, place, each, common), "epoch": name}
                for each, name in names.items()]


def revokers(python: str, row_: Mapping, place: str, names: dict[str, str], common: str,
             token: str) -> dict[str, str]:
    """The epoch red run `row_` begins on each class it revokes row `place` on (`names`, `revocation`): the
    one it asked trainci's outbox for (`requested`), else begun here (`records.revoked`; `UNREAD` where the
    Worker took none), whatever the time: a red not ending its row's epoch would leave an earlier green
    standing, reused as if no red had run."""
    if "pending_revocations" in row_:
        return names
    return {each: revoked(python, place, each, common, token, name) for each, name in names.items()}


def drawn_whole(spans: Sequence[tuple[int, ...]], start: int, stop: int) -> bool:
    """Whether sorted `spans` draw units `start` to `stop` each once, end to end."""
    at = start
    for begin, end in spans:
        if begin != at:
            return False
        at = end
    return at == stop and bool(spans)


def digest_key(commit: str) -> str:
    """Where commit `commit`'s table of module units (digests.py's `table`) is kept: under the digests' own
    version (`digests.VERSION`), so a table made by other digest code is never read."""
    return f"{records.CACHE_PREFIX}-digests/{digests.VERSION}/{commit}"


def read_tables(token: str, until: float | None = None) -> tuple[str, object] | None:
    """The table of module units and code digests (digests.py's `table`) kept of this checkout's commit read
    into digests.py's UNITS and CODES, else its mainline's (records.py's `mainline`: a train's base, most of
    whose modules it holds unchanged), which a commit's own holds once a task of it kept one. Each entry is
    read for the text whose digest names it alone, so a table of another commit, kept partly, or by a task
    that raced another, makes no key wrong, and spares only the digesting of the texts it shares (a plan
    digested every module afresh, 21 s of a plan's reads). One not read costs only the digesting. The commit
    whose table was read and the table; None where none was."""
    for commit in dict.fromkeys(each for each in (head_commit(), records.mainline()) if each):
        try:
            found = store(token).get(digest_key(commit), until=until)
            if found is not None:
                table = json.loads(found)
                digests.seeded(table)
                return commit, table
        except (OSError, ValueError, records.r2.R2Error) as failure:
            print(f"run_keys: commit {commit[:12]}'s digest table not read, its units digested again: "
                  f"{failure!r}", file=sys.stderr)
    return None


def digest_table(token: str, until: float | None = None) -> Callable[[], None]:
    """This commit's table of module units and code digests, else its mainline's, read into digests.py's UNITS
    and CODES (`read_tables`), and the call that keeps this commit's, grown by what this task's keys
    digested, once they are made: a commit's every task keys its rows on the same modules' units, which each
    digested again (11.7 s of a task's 24 s outside pytest), and a train's first tasks find none of their own
    commit's kept yet. One not written costs only the digesting. Nothing where the checkout names no
    commit."""
    commit = head_commit()
    if commit is None:
        return lambda: None
    read = read_tables(token, until)
    # Kept already is what this commit's own table holds alone: every other entry, its mainline's table's and
    # what this task's earlier lookups digested (its reused rows', a miss among them) among them, is kept.
    held = digests.texts(read[1]) if read is not None and read[0] == commit else (set(), set())

    def kept() -> None:
        table = digests.table()
        if set(table["units"]) <= held[0] and set(table["codes"]) <= held[1]:
            return
        body = json.dumps(table, separators=(",", ":")).encode()
        if len(body) > records.r2.MAX_BYTES:
            return
        try:
            store(token).put(digest_key(commit), body, until=until)
        except (OSError, ValueError, records.r2.R2Error) as failure:
            print(f"run_keys: commit {commit[:12]}'s digest table not kept: {failure!r}", file=sys.stderr)

    return kept


def installed(python: str) -> dict[str, list[str]]:
    """Each top-level module the tests' environment of `python` installs, with the distributions that own it,
    as its own interpreter reads its metadata (importlib.metadata's `packages_distributions`): the supervisor
    runs under another Python, whose packages are not the tests' (followed.py's `distributions`). Read once a
    process for each environment, which every file of a packed task records under (`_installed`)."""
    return _installed(Path(f".venv-{python}").resolve())


@functools.cache
def _installed(venv: Path) -> dict[str, list[str]]:
    read = subprocess.run([str(venv / "bin" / "python"), "-c", "import importlib.metadata, json; "
                           "print(json.dumps(importlib.metadata.packages_distributions()))"],
                          check=True, capture_output=True, text=True)
    return json.loads(read.stdout)


def record(python: str, rows: list[dict], log: Path, common: str, network: bool = False,
           opened: set[str] | None = None, unkeyed: Container[str] = (),
           changed: Collection[str] = (), began_in: Mapping[str, str | None] | None = None,
           until: float | None = None, *, reds: Reds,
           held_class: str | None = None) -> set[str]:
    """`_record`, its rows' keys made on this commit's table of module units where one is kept, the table
    kept again where they digested more (`digest_table`)."""
    token = os.environ.get("DEW_XLA_CACHE_TOKEN")
    if not token or "DEW_XLA_CACHE_URL" not in os.environ:
        if os.environ.get(RAN):
            left_ran(python, rows, log, common, opened, unkeyed, changed)
        return {r["name"] for r in rows if due(r) and head_commit() is not None}
    kept = digest_table(token, until)
    try:
        return _record(python, rows, log, common, network, opened, unkeyed, changed, began_in, until,
                       reds=reds, held_class=held_class)
    finally:
        kept()


RAN = "DEW_RAN"
"""The directory where a task whose host holds no token of the cache's (a public runner's, shard_task.py)
leaves what each green row of it ran on (`left_ran`)."""


def left_ran(python: str, rows: list[dict], log: Path, common: str, opened: set[str] | None,
             unkeyed: Container[str], changed: Collection[str]) -> None:
    """Leave in `RAN`, a file a row, what each green row's run read, by which a task of this commit that holds
    the cache's token records it (`keep`): each input its key would name, what this host finds of those no
    other can (`HOSTS`), and of the rest a digest a kind (`beside_code`), as a run on other packages or files
    than that task's is no plan's to reuse: with every input's own, a train's 571 rows came to 65 MB. Its
    peak is left out, as it is the runner's whole, other tasks' beside it."""
    executed = followed.recorded(log, installed(python), MIRRORED)
    if opened is not None:
        read = {read for ran in executed.values() for read in ran["depends"] or ()}
        opened = opened | native_inputs(opened, read)
    reading, into = Reading(), Path(os.environ[RAN])
    for row_ in (each for each in rows if each["exitCode"] == 0):
        file = grading.owning(parsed_row(row_["name"])[1])
        run = run_of(python, row_, row_["name"], executed, opened, changed)
        if file in unkeyed or run.ran["depends"] is None:
            continue
        stated = {path: reading.part(path).hex() for path in run.ran["depends"] if path.startswith(HOSTS)}
        into.mkdir(parents=True, exist_ok=True)
        part = into / f"{hashlib.sha256(row_['name'].encode()).hexdigest()[:16]}.part"
        part.write_text(json.dumps(
            {"python": python, "common": common, "class": device_class(), "ran": run.ran,
             "row": {field: value for field, value in row_.items() if field not in ("peak", "peak_scope")},
             "stated": stated, "beside": beside_code(file, run.ran["depends"], stated, reading)}))
        part.replace(part.with_suffix(".json"))


HOSTS = ("limit:", followed.LINKER_CACHE, followed.PROBED)
"""The inputs whose answer is the host's own, whatever the commit and its locks: its limits, the libraries it
links, and what stood where a run probed."""


def beside_code(file: str, depends: list[str], stated: Container[str], reading: Reading) -> dict[str, str]:
    """What `reading` finds of test file `file`'s inputs, given that its run executed or read `depends`, but
    its code units, which are the commit's text, and those its host `stated`: a digest of each kind's."""
    found = collections.defaultdict(hashlib.sha256)
    for path in inputs(file, depends):
        if followed.CODE not in path and path not in stated:
            kind, named, _ = path.partition(":")
            found[kind if named else "file"].update(path.encode() + reading.part(path))
    return {kind: digest.hexdigest() for kind, digest in found.items()}


def keep(left: Sequence[Mapping], shared: Callable[[str], str], classes: Sequence[str],
         since: float) -> tuple[list[dict], collections.Counter[str]]:
    """Take what another host's runs of this commit's rows came to, as their own tasks would have. Each red,
    of which `left` holds the row and its Python alone, ends its row's epoch on every class a lookup reads
    (`classes`). Each green (`left_ran`) is recorded on that host's class and named the commit's
    (`main_key`): its inputs digested here, but those only that host could tell. One that shared other inputs
    than this checkout's rows (`shared`, by Python) or ran on others beside its code is not, nor one whose
    epoch cannot be read or began after `since`, the time of its plan, as a red of it may have begun that.
    Returns the reds' rows, with what they ask of trainci's outbox (`requested`), and how many greens were
    kept, and how many not, by why."""
    token, reading = os.environ["DEW_XLA_CACHE_TOKEN"], Reading()
    commons = {python: shared(python) for python in {each["python"] for each in left}}
    greens, reds = [], []
    for each in left:
        python, row_ = each["python"], each["row"]
        if row_["exitCode"] == 0:
            greens.append(each)
            continue
        reds.append(row_)
        place, names = revocation(python, row_, classes[0], classes)
        if outboxed():
            requested(python, [row_], {row_["name"]: (place, names)}, commons[python])
        if UNREAD in revokers(python, row_, place, names, commons[python], token).values():
            raise Unread(f"no epoch revoked for {row_['name']}: an earlier green of it may stand")
    kept = digest_table(token)

    def one(each: Mapping) -> str:
        python, row_, common = each["python"], each["row"], each["common"]
        if common != commons[python]:
            return "other shared inputs"
        file = grading.owning(parsed_row(row_["name"])[1])
        here = beside_code(file, each["ran"]["depends"], each["stated"], reading)
        if differ := {kind for kind, _ in here.items() ^ each["beside"].items()}:
            return f"other inputs of kind {', '.join(sorted(differ))}"
        run = Run(row_["name"], each["ran"], [], None, reading, each["stated"])
        key = hashed(common, run.parts or [])
        current = epoch_ran_in(python, row_["name"], each["class"], common, token, None, None)
        if current in (None, UNREAD):
            return "no epoch of its own"
        if getattr(current, "at", 0.0) > since:  # One begun here just now is a bare name.
            return "an epoch begun since its plan"
        _, green = recorded_run(python, row_, run, key, each["class"], common, current, token, None)
        if green and (commit := head_commit()):
            # Whatever run of the row a later tree records, a plan on this commit finds this one by it.
            named = main_key(commit, python, row_["name"], each["class"])
            written(named, token, json.dumps({"key": key}).encode())
        return "kept" if green else "not written"

    try:
        with concurrent.futures.ThreadPoolExecutor(16) as pool:
            return reds, collections.Counter(pool.map(one, greens))
    finally:
        kept()


def recorded_run(python: str, row_: Mapping, run: "Run", key: str | None, held: str, common: str,
                 current: str | None, token: str, until: float | None) -> tuple[bytes, bool]:
    """Row `row_`'s record of its `run` on class `held`, in epoch `current`, written where its key, its last
    run's and its shared inputs' are read (`write_result`), and its key by itself for a green: its body, and
    whether the store took it."""
    ran, parts, green = run.ran, run.parts, row_["exitCode"] == 0
    stated = (run.why or None) if key is None and green else None
    # A pending publication or outbox revocation belongs to this execution, not to a reusable stored row.
    kept_row = {k: v for k, v in row_.items() if k not in ("prepare_publication", "pending_revocations")}
    body = json.dumps({"key": key, "why": stated,
                       "depends": ran["depends"], "row": kept_row, "reads": ran["reads"],
                       "parts": run.digests,
                       **({"probes": answers} if parts is not None and (answers := probe_answers(parts))
                          else {}),
                       "shared": SHARED_PARTS.get(common),
                       **({"read": run.read} if ran["depends"] is None and run.read is not None else {}),
                       "peak": ran["peak"], "shares": ran["shares"], "pools": ran["pools"],
                       "arena": ran.get("arena") if green else None,
                       "epoch": current}).encode()
    ran_on = key if key is not None else None if parts is None or green else hashed(common, parts)
    kept_green = write_result(python, row_["name"], held, common, ran_on, token, body, until)
    if kept_green and key is not None:
        # Its key alone: the green itself is read where every green is (`green_key`), validated there.
        written(records.last_green_key(python, row_["name"], held, common), token,
                json.dumps({"key": key}).encode(), until=until)
    return body, kept_green


MIRRORED = (
    "tools/armada/prepares.py",
    "tools/armada/eligibility.py::pytest_collection_finish",
    "tools/armada/eligibility.py::pytest_sessionfinish",
    "tools/armada/eligibility.py::_write",
    *(f"tools/armada/session.py::{unit}" for unit in (
        "<module>", "_beside", "entry", "warm_cold", "peak", "peak_scoped", "cost", "costs",
        "declared_marks", "declared", "drawn_from", "site_name", "unit_seconds", "cut", "planned",
        "bound", "standing", "own", "cut_record", "starts", "milliseconds", "groups", "entries",
        "moved_peak", "heavy_files", "sized",
    )),
)
"""Planner-only helpers whose decisions do not change pass/fail test execution; kept
outside `invocation.WHOLE_HARNESS` so updating them never forces a shared result-cache rebuild."""


def _record(python: str, rows: list[dict], log: Path, common: str, network: bool = False,
            opened: set[str] | None = None, unkeyed: Container[str] = (),
            changed: Collection[str] = (), began_in: Mapping[str, str | None] | None = None,
            until: float | None = None, *, reds: Reds,
            held_class: str | None = None) -> set[str]:
    """Keep each row a task ran with the files its tests executed and read, every data file the task's
    processes opened (`opened`, the task's watch: None where it was blind, and no row keeps a key), where
    they read the backend and its peak memory on a GPU and its children's pools: `gpu_tier` reads the
    reads, `gpu_needs` the memory. A green row keeps its key too, which `reused` reads it back by; a red
    row has none, so a later run never reuses an earlier green row of its file; nor has one that read a file
    the task's processes wrote (`changed`, `watched.changed`), whose key would hash the bytes they left, not
    those it read (row 2559). A check-1 site's judge keeps its map tasks' inputs with its own
    (`site_inputs`). A row whose key keeps no inputs keeps what its run read (`read`, reach.py's). A green
    row is written only within the epoch it began in (`began_in`, `epochs_of`): one a red run rotated while
    it ran is an older verdict, and is kept nowhere (row 12180). Every green row's read and write within
    `until` where one is given (a dry prepare's task's shared budget, row 13014), a write past it not made;
    each red row's epoch ended first, whatever the time, on each class it revokes (`reds`, `revokers`), and
    `Unread` raised where the Worker took a red's revocation nowhere; then what each red ran on sealed
    (`sealed`) and kept by its epochs (`kept_evidence`), before any other record is made.
    Returns the green rows whose baseline the store did not take (`baselined`), which stand stale
    (`unbaselined`)."""
    token = os.environ.get("DEW_XLA_CACHE_TOKEN")
    if not token or "DEW_XLA_CACHE_URL" not in os.environ:
        return set()
    # Each green dry prepare's baseline first, whatever of its admission to reuse below (record, key,
    # epoch): a prepare's main pointer cannot precede its required baseline.
    held = device_class(network) if held_class is None else held_class
    unnamed = baselines(python, rows, held)
    # Before any input is read: one a red cannot read never leaves an earlier green standing.
    ended = [revokers(python, row_, *reds[row_["name"]], common, token) if row_["exitCode"] != 0 else {}
             for row_ in rows]
    unrevoked = [f"{reds[row_['name']][0]} on {each}" for row_, began in
                 zip(rows, ended, strict=True) for each, name in began.items() if name == UNREAD]
    executed = followed.recorded(log, installed(python), MIRRORED)
    if opened is not None:
        recorded = {read for ran in executed.values() for read in ran["depends"] or ()}
        opened = opened | native_inputs(opened, recorded)
    # Each red's run first, what it ran on sealed, then sent, before the store is asked for anything else.
    runs: dict[str, Run] = {}
    for row_ in (each for each in rows if each["name"] in reds):
        place, names = reds[row_["name"]]
        runs[row_["name"]] = run_of(python, row_, place, executed, opened, changed)
        sealed(python, runs[row_["name"]], names)
    for row_, began in zip(rows, ended, strict=True):
        if row_["name"] in runs:
            kept_evidence(python, runs[row_["name"]], began, token, until)
    for row_, began in zip(rows, ended, strict=True):
        run = runs.get(row_["name"]) or run_of(python, row_, row_["name"], executed, opened, changed)
        # A test node's row (`file::test`) keeps its file's record, the one its process's log holds.
        file = grading.owning(parsed_row(row_["name"])[1])
        ran, why = run.ran, run.why
        # A check-1 site's map task is never reused (ci.py's `unrun`): its inputs are its judge's, kept among
        # its artifacts, and a record of it is read by none (2026-11-25: ~196,000 a day).
        site = invocation.SITE.fullmatch(parsed_row(row_["name"])[2])
        if site is not None and site["start"] is not None:
            drawn_inputs(python, row_["name"], ran["depends"])
            continue
        if ran["depends"] is not None and file in unkeyed:
            why.append("its dry prepare collected otherwise than the durations record (unkeyed)")
        if row_["exitCode"] == 0 and file not in executed:
            continue
        green = row_["exitCode"] == 0 and ran["depends"] is not None
        parts = run.parts
        # A dry prepare's group of a file whose collection is not its record's (`unkeyed`, split.py) keeps no key:
        # the plan, which cuts by the record alone, cuts the file otherwise (`prepares.prepared_cut`).
        key = hashed(common, parts) if green and file not in unkeyed and parts is not None else None
        if began:
            if began[held] == UNREAD:
                continue
            current = None
        elif (current := epoch_ran_in(python, row_["name"], held, common, token, began_in, until)) is None:
            continue
        body, kept_green = recorded_run(python, row_, run, key, held, common, current, token, until)
        if key is not None and row_["name"] not in unnamed:
            if due(row_):
                if kept_green and not baselined(python, row_["name"], held, row_, green=key):
                    unnamed.add(row_["name"])
            elif current not in (None, UNREAD):
                result_pointer(row_, held, key, retry=None if kept_green else body)
    if unrevoked:
        # The task fails for it, so its run is tried again, never taken for one whose revocation stands.
        raise Unread(f"no epoch revoked for {', '.join(unrevoked)}: an earlier green of each may stand")
    return unnamed


@dataclasses.dataclass
class Run:
    """A row's run, resolved once (`run_of`) for its record and, where it is red, for its evidence."""

    place: str
    """The row whose key covers its inputs: its own, or the one it revokes (`revocation`)."""
    ran: dict
    """Its file's run as its process logged it, its `depends` every input that key covers, None if unknown."""
    why: list[str]
    """Each reason those are unknown."""
    read: list[str] | None
    """What the run read, for a row that keys on nothing."""
    reading: Reading | None = None
    """What reads its inputs here, one its own where none is given."""
    stated: Mapping[str, str] | None = None
    """What the host it ran on stated of its inputs, where that is another (`left_ran`)."""

    @functools.cached_property
    def parts(self) -> list[tuple[str, bytes]] | None:
        """Its key's parts, None where its inputs are unknown."""
        _, name, split = parsed_row(self.place)
        return None if self.ran["depends"] is None else key_parts(
            name, split, self.ran["depends"], self.reading, self.stated)

    @functools.cached_property
    def digests(self) -> dict[str, str] | None:
        """Its parts' digests, by which a later lookup that misses names the part that changed."""
        return None if self.parts is None else part_digests(self.parts)

    @functools.cached_property
    def evidence(self) -> bytes | None:
        """What a red ran on, on its own tree: a later lookup lets an earlier green stand past it only where
        some of it differs there (planning.py's `outlasts`); none kept, it revokes."""
        return None if self.digests is None else json.dumps(
            {"depends": self.ran["depends"], "parts": self.digests}).encode()


def run_of(python: str, row_: Mapping, place: str, executed: Mapping[str, dict], opened: set[str] | None,
           changed: Collection[str]) -> Run:
    """Row `row_`'s run, whose inputs row `place`'s key covers: what its file's process logged that it ran
    (`executed`), what the task's watch saw opened (`opened`) and what the task wrote (`changed`)."""
    _, name, split = parsed_row(row_["name"])
    file = grading.owning(name)
    ran = executed.get(file, {"depends": None, "reads": [], "peak": None, "shares": 0, "pools": 0})
    why: list[str] = [*(ran.get("why") or ())]  # Each reason the row keeps no key, as its record says.
    # A check-1 judge reads not as its site; a site run inline (its row `inline`, running.py's `judging`) is
    # its own process's run of every draw, read as any row's.
    site = None if row_.get("inline") else invocation.SITE.fullmatch(split)
    read = (None if ran["depends"] is None or (site is not None and site["start"] is None) else
            sorted({*ran["depends"], *(opened or ())}))
    if ran["depends"] is not None:
        inputs_ = None if opened is None else sorted({*ran["depends"], *opened})
        # Its writes weighed against what it read and ran, then against the import lookups its key covers
        # besides (`inputs`), each as the key reads it (a lookup by its entries' names; row 10800).
        wrote = [] if inputs_ is None else sorted({*wrote_inputs(inputs_, changed), *wrote_inputs(
            [item for item in inputs(file, inputs_) if item.startswith(followed.LOOKUP)], changed)})
        why += (["its task's watch of the checkout was blind"] if inputs_ is None
                else [f"its task wrote its input {path}" for path in wrote[:6]])
        ran = {**ran, "depends": None if inputs_ is None or wrote else inputs_}
    judged = ran["depends"] if site is None else site_inputs(python, row_["name"], ran["depends"])
    if ran["depends"] is not None and judged is None:
        why.append("its check-1 site's judge ran over map tasks not drawn whole")
    return Run(place, {**ran, "depends": judged}, why, read)


def sealed(python: str, run: Run, names: Mapping[str, str]) -> None:
    """Leave red run `run`'s evidence for its node's agent (`records.left`) by each epoch it is to begin
    (`names`, by class), which publishes it wherever the task ends from here on: cancelled, or out of time
    before its own upload (`kept_evidence`). Left nowhere, it is that upload's alone."""
    if run.evidence is None:
        return
    for each, name in names.items():
        try:
            records.left(red_key(python, run.place, each, name), run.evidence)
        except OSError as error:
            print(f"run_keys: what {run.place}'s red ran on was not left for its node to publish: {error}",
                  file=sys.stderr)


def kept_evidence(python: str, run: Run, began: Mapping[str, str], token: str, until: float | None) -> None:
    """Keep red run `run`'s evidence by each epoch it begins (`began`, by class, `revokers`), and take back
    what `sealed` left for the node's agent where it is kept. Its parts are its `place`'s, whose lookups weigh
    them: by a map task's own split, every judge would read as run on other inputs than it."""
    for each, name in began.items():
        if name == UNREAD or run.evidence is None:
            continue
        key = red_key(python, run.place, each, name)
        if written(key, token, run.evidence, until=until) and (left := records.spooled(key)) is not None:
            try:
                left.unlink(missing_ok=True)
            except OSError as error:
                print(f"run_keys: {left} stays for the node's agent, which writes it again: {error}",
                      file=sys.stderr)


def epoch_ran_in(python: str, row_name: str, held: str, common: str, token: str,
                 began_in: Mapping[str, str | None] | None, until: float | None) -> str | None:
    """The epoch green run `row_name` records, or None where it records none that stands: the one it ran in,
    begun where the row has none, `UNREAD` where neither was read or written; None where it is not the epoch
    it began in (a red's rotation while it ran, or one unread: `began_in`)."""
    try:
        current = epoch(python, row_name, held, common, token, until)[0]
    except Unread:
        current = UNREAD
    if began_in is not None and (began_in.get(row_name, UNREAD) == UNREAD or began_in[row_name] != current):
        return None
    if current is None:
        current = begun(python, row_name, held, common, token, fresh_only=True, until=until)
    return current


def write_result(python: str, place: str, held: str, common: str, ran_on: str | None, token: str,
                 body: bytes, until: float | None) -> bool:
    """Update the shared-input and last-run records before publishing the exact key a main pointer may name."""
    if not written(record_key(python, place, held, common), token, body, until=until):
        return False
    written(record_key(python, place, held), token, body, until=until)
    return ran_on is not None and written(green_key(python, place, held, ran_on), token, body, until=until)


ARTIFACTS = "/armada/task/artifacts"
"""Where an armada task's files are kept for `armada map --artifacts`."""
