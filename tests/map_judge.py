"""A test's work sharded across armada map tasks and judged by one task that pools them (tools/armada/ci.py's
`check1_shards` and `shards` marks): each map task does units `start` to `stop` of a site's work and records
what it found, judging nothing; the judge pools every map task's records and decides, as the site would over
all its units in one process. Check 1 (tests/reference_error.py's `assert_as_exact`) records its draws so, a
witness of run options its outcomes; each reads and writes through `record_units` and `pooled_units` alone.
"""

import functools
import hashlib
import json
import os
import pickle
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import psutil
from check1_wire import CELL, DRAWS, LATER, POOL, RECORDS, STAGES, judged
from tool_support import load

HOST = load("host", "tools/armada")


class PoolRefused(AssertionError):
    """A judge's pool (POOL) short of what the site asks (no record of it, a gap, too few units, or map
    tasks that disagree on what they ran), never judged; `held`, the units it holds from 0 on."""

    def __init__(self, message: str, held: int = 0):
        super().__init__(message)
        self.held = held


REACHED: list[tuple[str, object]] = []
"""The sites the running test has reached as a map task, in order: each its label and what its verdict reads
(`check1_judge.Verdict`), None for a site whose test judges its own units (`sharded`) or decides its verdict
itself (`judged_in_its_body`). Written beside their records as the test's manifest once its call is done
(`manifested`)."""


@functools.cache
def commit() -> str:
    """The commit this checkout holds, read once a process: every record and manifest carries it, a judge
    pooling a map task's records only where they are its own commit's, and a model flow's stored truths
    are read only at it (`model_flows.stamp`)."""
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, capture_output=True,
                          text=True, check=True).stdout.strip()


def marked_seeds(request) -> int:
    """The seeds a sharded site declares: its test's `check1_shards` mark's, which CI's plan reads, the one
    count its check draws (pytest's `request`)."""
    return request.node.get_closest_marker("check1_shards").kwargs["seeds"]


def drawing() -> bool:
    """Whether this process is a map task (DRAWS): it records a site's units and judges nothing, so a site
    that draws alone (`reference_error`'s deferred checks) leaves its judgement to the judge; a site whose
    tasks run checks of their own beside their draws records each task's word (`record_units`,
    `test_architectures.assert_fits_as_drawn`), which the judge pools (`sharded`)."""
    return bool(os.environ.get(DRAWS))


def judging() -> bool:
    """Whether this process is a sharded site's judge (POOL): its draws are its map tasks' records, so it
    draws none of its own and sizes nothing they carry already."""
    return bool(os.environ.get(POOL))


def site_id(label: str) -> str:
    """A site's identity across its map tasks and its judge: the Python it runs on, its test's id (pytest's,
    the same test in each task) and its label, so neither two tests' sites of one label nor one site's runs
    on two Pythons pool each other's records, whatever directory holds them (a run plans a site on each
    Python, their judges one job)."""
    return f"{python()}::{os.environ.get('PYTEST_CURRENT_TEST', '').rsplit(' (', 1)[0]}::{label}"


def python() -> str:
    return ".".join(map(str, sys.version_info[:2]))


@functools.cache
def host_class() -> str:
    """The class this process's results belong to, as CI classes a task's (tools/armada/host.py's
    `device_class`: the GPUs' models on a CUDA lane, before its CPU's microarchitecture, whose estimate
    instructions round apart): a map task records it with its draws, and a judge pooling draws of several
    names them (`check1_judge._pooled_draws`)."""
    return HOST.device_class()


def _file(site: str) -> str:
    return hashlib.sha256(site.encode()).hexdigest()[:16]


def record_units(label: str, payload: Callable[[int, int], object], upto: int | None = None,
                 phases: Callable[[], dict] | None = None, offset: int = 0, verdict: object = None) -> bool:
    """Where DRAWS names a range `start:stop`, `payload(start, stop)` written to RECORDS as the site's record
    of those units (pickled whole, then moved into place), and True; else False. With `upto`, the units
    the site takes at most (a check's own, reference_error's `conditioning`): the range is cut there, and a
    task whose range starts past it records nothing. With `offset`, where its units start in the plan's (a
    weighed check's past its unweighted one's, tools/armada/ci.py `draws_of`): DRAWS is read that far on, a
    task before them recording nothing. Beside
    it, the plan's span its task draws (`task_start`, `task_stop`, DRAWS's), the seconds from the task's
    process's start to its units (`before`: its imports, collection, the site's setup and compiles) and those
    its units took (`draws`), so a run's map tasks say what each paid
    before any draw (the map task's fixed cost measured before it is cut), the CPU class
    it ran on (`host`: the plan reports how much longer a slower class takes, `costs.slowest`), the
    algebra's stored derivations its units read and derived afresh (`stored_hits`, `stored_misses`,
    `_stored`: the plan cuts a site whose draws read the store past its declared count only by what they
    cost cold, `costs.Cost.cold`), and the
    seconds of each named phase within its units' (`phases`, read once they are done): what a task pays
    once inside its draws, whatever it draws, which the plan counts with its setup (a check-1 site's
    `first` draw with the compiles within it, and its `weighing`; tools/armada/costs.py's `timed`). Each
    record carries the commit it was drawn at (`commit`). The site is noted in the test's manifest
    (REACHED) with `verdict`, what its judgement reads beside these units (a check-1 site's), whether or not
    this task's range holds any of them."""
    span = os.environ.get(DRAWS)
    if not span:
        return False
    REACHED.append((label, verdict))
    # The site's units sit at `offset` in the plan's (a weighed check's past its unweighted one's).
    start, stop = (max(int(part) - offset, 0) for part in span.split(":"))
    stop = stop if upto is None else min(stop, upto)
    if start >= stop:
        return True
    records = os.environ.get(RECORDS)
    if not records:
        raise ValueError(f"{label}: a map task ({DRAWS}={span}) writes its records to {RECORDS}, which is "
                         f"unset")
    site = site_id(label)
    # The process's start is on the wall clock; the draws' seconds on one that only moves forward.
    began, drawing = time.time(), time.perf_counter()
    looked = _stored()
    found = payload(start, stop)
    hits, misses = (after - before for after, before in zip(_stored(), looked, strict=True))
    # Beside its own units, the plan's span its task draws (DRAWS), which a weighed check's units sit past.
    task_start, task_stop = (int(part) for part in span.split(":"))
    # The CPU class its units were drawn on (`host`), which its judge says of the draws it pooled (ci.py's
    # `site_classes`): a check-1 verdict is its draws' class's, never its judge's own host's.
    seconds = {"site": site, "start": start, "stop": stop, "task_start": task_start, "task_stop": task_stop,
               "draws": time.perf_counter() - drawing, "before": began - psutil.Process().create_time(),
               "host": HOST.cpu_class(), "stored_hits": hits, "stored_misses": misses,
               **(phases() if phases else {}), **({"cell": cell} if (cell := os.environ.get(CELL)) else {})}
    path = Path(records) / f"{_file(site)}.{start}-{stop}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    _published(path.with_suffix(".seconds.json"), json.dumps(seconds).encode())
    _published(path, pickle.dumps({"site": site, "start": start, "stop": stop, "commit": commit(),
                                   "payload": found}))
    return True


def _stored() -> tuple[int, int]:
    """The algebra's stored derivations this process read and derived afresh so far
    (`dew.telemetry.derivations.stored`'s hits and misses); none where it looked up none (the algebra
    unloaded)."""
    algebra = sys.modules.get("dew.telemetry.derivations")
    counted = algebra.stored() if algebra is not None else {}
    return counted.get("hit", 0), counted.get("miss", 0)


def sharded[P](label: str, payload: Callable[[int, int], P], units: int | None = None, *,
                upto: int | None = None,
                held: Callable[[int, int, P], object] | None = None) -> list[P] | None:
    """A site's units over armada's map tasks, each `payload(start, stop)`: a map task records its units'
    (`record_units`, cut at `upto` where a site takes at most that many) and gets None, the judge gets the
    tasks' payloads in order (`pooled_units`, refused short of `units`, the units it lacks asked of its
    site's later map tasks, `ask_later`), and a run whole gets `[payload(0, units)]`. With `held`, each
    payload is held to the units it was drawn for (`held(start, stop, payload)`, which raises where it is
    not): a map task's before it publishes it, and each pooled one before the judge reads it, so no shard's
    surplus fills another's gap (row 9047)."""
    def drawn(start: int, stop: int) -> P:
        found = payload(start, stop)
        if held is not None:
            held(start, stop, found)
        return found

    if record_units(label, drawn, upto=upto):
        return None
    try:
        pooled = pooled_units(label, units)
    except PoolRefused as short:
        # Units past its site's first wave (a test of check-1 cells drawn whole to their lowest stop,
        # tools/armada/planning.py's `site_entries`; train 1642: a cell's fit held beside its last declared
        # seed), which its later map tasks draw where its judge asks for them.
        if units is not None and short.held < units:
            ask_later(label, short.held, units)
        raise
    if pooled is not None:
        if held is not None:
            for start, stop, found in pooled:
                held(start, stop, found)
        if units is not None:
            judged(os.environ.get(STAGES), label=label, look=units)
        return [found for _, _, found in pooled]
    if units is None:
        raise ValueError(f"{label}: a run whole of a sharded site takes its units' count")
    return [drawn(0, units)]


def _published(path: Path, data: bytes) -> None:
    """`data` at `path` whole: written beside it, then moved into place, so no reader sees part of it."""
    written = path.with_name(path.name + ".partial")
    written.write_bytes(data)
    written.rename(path)


def pooled_units(label: str, units: int | None = None) -> list[tuple[int, int, object]] | None:
    """Where POOL names a directory, the site's records under it (`pool_records`) as (start, stop, payload),
    each unit read once (`pooled`'s pieces), to `units` where it is given; None where POOL is unset."""
    records = pool_records(label)
    return None if records is None else pooled(label, records, units)[0]


def pool_records(label: str) -> list[tuple[int, int, object]] | None:
    """Where POOL names a directory, every record of the site's under it (`record_units`) as (start, stop,
    payload), a range recorded twice (an attempt again, a cell's own task beside its site's later wave)
    each time, refused (PoolRefused) where one was drawn at another commit than this judge's; None where
    POOL is unset."""
    root = os.environ.get(POOL)
    if not root:
        return None
    site, found = site_id(label), []
    for path in sorted(Path(root).rglob(f"{_file(site)}.*.pkl")):
        record = pickle.loads(path.read_bytes())
        if record["site"] != site:
            continue
        if record["commit"] != commit():
            raise PoolRefused(f"{label}: {path}, units {record['start']} to {record['stop']}, was drawn at "
                              f"commit {record['commit']}; this judge runs {commit()}")
        found.append((record["start"], record["stop"], record["payload"]))
    return found


def pooled(label: str, records: list[tuple[int, int, object]], units: int | None = None
           ) -> tuple[list[tuple[int, int, object]], list[tuple[int, int, object]]]:
    """`records` (`pool_records`) as their pieces, each unit read once, in order, and the records the pieces
    read past: from unit 0 on, the longest range starting where the pieces read end, the first of those
    recorded alike, so a range recorded twice is read once, as is a cell's own map task's range beside its
    site's later wave's over the same units (tools/armada/planning.py's `cell_entries`). A judge reads the
    records past as well as the pieces for what no draw may hold (check1_judge's `_judged_pooled`). Refused
    (PoolRefused) unless the pieces hold every unit from 0 on without a gap, a record past them held only
    in part by the rest none, to `units` where it is given."""
    root = os.environ.get(POOL)
    held, pieces, past = 0, [], []
    left = list(records)
    while starting := [record for record in left if record[0] == held]:
        piece = max(starting, key=lambda record: record[1])
        pieces.append(piece)
        left.remove(piece)
        held = piece[1]
    for start, stop, payload in sorted(left, key=lambda record: record[:2]):
        if stop > held:
            raise PoolRefused(f"{label}: the map tasks' records under {root} hold units 0 to {held}, and "
                              f"then {start} to {stop}; a pool holds every unit from 0 on, once", held)
        past.append((start, stop, payload))
    if not pieces:
        raise PoolRefused(f"{label}: no map task's records under {root}")
    if units is not None and held < units:
        raise PoolRefused(f"{label}: the map tasks' records under {root} hold units 0 to {held} of {units}",
                          held)
    return pieces, past


def judged_in_its_body(label: str) -> None:
    """In a map task, the running test's note that its body decides site `label`'s verdict itself (a site
    it expects to fail, under `pytest.raises`): the site is noted in its manifest as one whose test judges
    it (REACHED, no verdict), so its judge runs the body (`check1_judge.judged_from_records`)."""
    if drawing():
        REACHED.append((label, None))


def manifested(test: str) -> None:
    """Where DRAWS names a range, the sites `test` reached as a map task (REACHED), written to RECORDS as its
    manifest beside their records and then forgotten: its judge judges the test from them (`manifests`). A
    test that reached none writes none."""
    reached, REACHED[:] = list(REACHED), []
    span = os.environ.get(DRAWS)
    if not span or not reached:
        return
    named = f"{python()}::{test}"
    path = Path(os.environ[RECORDS]) / f"{_file(named)}.manifest.{span.replace(':', '-')}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    _published(path, pickle.dumps({"test": named, "commit": commit(), "sites": reached}))


def manifests(test: str) -> list[tuple[str, object]] | None:
    """Where POOL names a directory, the sites `test`'s map tasks reached, each its label and verdict
    (`manifested`): the one list every map task's manifest holds, refused (PoolRefused) where two tasks
    reached different sites or a manifest is another commit's. None where POOL is unset or no map task wrote
    one."""
    root = os.environ.get(POOL)
    if not root:
        return None
    named, found = f"{python()}::{test}", []
    for path in sorted(Path(root).rglob(f"{_file(named)}.manifest.*.pkl")):
        held = pickle.loads(path.read_bytes())
        if held["test"] != named:
            continue
        if held["commit"] != commit():
            raise PoolRefused(f"{test}: its manifest {path} was written at commit {held['commit']}; this "
                              f"judge runs {commit()}")
        found.append((path, held["sites"]))
    if not found:
        return None
    first, sites = found[0]
    for path, other in found[1:]:
        if other != sites:
            raise PoolRefused(f"{test}: its map tasks reached different sites, {first} "
                              f"{[label for label, _ in sites]} and {path} {[label for label, _ in other]}")
    return sites


class LaterUnits(AssertionError):
    """A judge's judgement needs units its pool does not hold yet, which it asked for (`ask_later`): its row
    reads red until it judges again over them."""


def ask_later(label: str, held: int, stop: int) -> None:
    """Where LATER names a file, raise `LaterUnits` for site `label`, whose judgement needs units `held` to
    `stop` it does not hold (a judge's pool), its ask appended to the
    file first, a line a site, so a process that asks for several keeps each; else nothing (the pool is
    short, `PoolRefused`)."""
    asked = os.environ.get(LATER)
    if asked:
        Path(asked).parent.mkdir(parents=True, exist_ok=True)
        with open(asked, "a", encoding="utf-8") as file:
            file.write(json.dumps({"site": site_id(label), "from": held, "to": stop}) + "\n")
        raise LaterUnits(f"{label}: its judgement needs units {held} to {stop}, which a later job draws")
