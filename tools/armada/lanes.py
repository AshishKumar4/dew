"""The GPU tier: its files and records, and a GPU lane's prepare and run of its rows.
Loaded by tools/armada/ci.py by its path (`ci._sibling`), which hands itself here as `ci`: the names ci.py's
code shares are read through it, so one replaced there is replaced for every caller."""

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Container, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


if TYPE_CHECKING:
    pass


def gpu_tier(python: str) -> dict[str, list[str]]:
    """The test files that take another path on a GPU, each with its evidence: where its tests read the
    backend and its marks of `invocation.MARKS`, over every record of its rows, on every class, a split file's
    under each count of groups it was planned as. A file is out only where every record is of these inputs
    (`fresh`), a CPU task's (`shared`) or a GPU lane's (`lane_inputs`), and says neither, so a file whose
    inputs changed since it ran is in as "changed", and one without a record, or with one the Worker did not
    return, as "unrecorded": a new file, or one no green run of these tools has recorded."""
    token = os.environ.get("DEW_XLA_CACHE_TOKEN")
    if not token or "DEW_XLA_CACHE_URL" not in os.environ:
        raise SystemExit("the GPU tier is chosen from the test cache's records, which need its URL and token")
    inputs = (ci.shared(python), ci.lane_inputs(python))
    prefix = f"{ci.CACHE_PREFIX}/{python}/"
    # One reading of the checkout, which every record's key reads its inputs from.
    reading = ci.run_keys.Reading()

    def evidence_of(key: str) -> tuple[str, list[str]]:
        _, name, _ = ci.key_parts(key)
        # A test node's record (a GPU lane's, `rows.row_place`) is no file's evidence: its file's runs are.
        if "::" in name:
            return name, []
        found = ci.recorded(f"{prefix}{key}", token)
        if found is None:
            return name, ["unrecorded"]
        current = any(ci.fresh(found, name, common, reading) for common in inputs)
        return name, found["reads"] or ([] if current else ["changed"])

    try:
        keys = ci.listed(prefix, token)
    # The tier is chosen from the records: none listed, none is chosen.
    except ci.r2.R2Error as error:
        raise SystemExit(f"the test cache did not list {prefix}: {error}") from error
    evidence: dict[str, set[str]] = {}
    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        for name, found in pool.map(evidence_of, keys):
            evidence.setdefault(name, set()).update(found)
    every = ci.test_files()
    unrecorded = {name: ["unrecorded"] for name in every if name not in evidence}
    return {name: sorted(evidence[name]) for name in every if evidence.get(name)} | unrecorded


def marked(python: str) -> tuple[dict[str, int], dict[str, dict[str, bool]]]:
    """Each test file of this checkout with tests marked one of `invocation.MARKS`, and how many, as pytest
    collects it on the CPU: what a batch's GPU run holds, whatever the records say; and the GPUs each file's
    marked tests need (pins.py's `gpus`), with whether a run there reads what its prepare made
    (`prepares`)."""
    found = ci.collection.selected(python, " or ".join(ci.invocation.MARKS), ci.test_files())
    return found.counts(), found.gpu


def test_files() -> list[str]:
    """The checkout's test files CI's tasks run (`SKIPPED` run apart)."""
    return sorted(str(path) for path in Path("tests").glob("test_*.py") if str(path) not in ci.SKIPPED)


def network_files(python: str) -> dict[str, int]:
    """Each test file of this checkout with tests marked network, and how many: what the network lane runs
    (`gpu_lane`)."""
    return ci.collected(python, "network")


def collected(python: str, marks: str, files: list[str] | None = None,
              within: float | None = None) -> dict[str, int]:
    """Each test file of this checkout (of `files`, where given) with tests pytest's `-m marks` selects, and
    how many, as pytest collects it on the CPU (collection.py): of `files`, one that does not collect has
    none and stops no other's reading, within `within` seconds where a lane has a deadline."""
    return ci.collection.selected(python, marks, ci.test_files() if files is None else files, within,
                                  tolerant=files is not None).counts()


def file_keys(prefix: str, files: list[str], token: str, *, held: str = "", exclude: str = "",
              strict: bool = False, until: float | None = None) -> list[str]:
    """Only each requested file's object subtree, across the recorded GPU classes (or just `held`): a CPU
    class's runs measured no GPU, and a file's listing in each took seconds."""
    if not files:
        return []
    store = ci.store(token)
    # A GPU class names its models before the CPU's three fields (host.py's `device_class`).
    classes = [held + "/"] if held else [
        at for at in store.prefixes(prefix, until=until) if at.count("-") > 2]
    parents = [at + file + "/" for at in classes if at[:-1] != exclude for file in files]

    def listed(parent: str) -> list[str]:
        return [parent + key for key in store.keys(prefix + parent, until=until, strict=strict)]

    with concurrent.futures.ThreadPoolExecutor(min(8, len(parents) or 1)) as pool:
        return [key for keys in pool.map(listed, parents) for key in keys]


def largest_records(python: str, token: str, measures, files: list[str], *, held: str = "", exclude: str = "",
                    strict: bool = False, until: float | None = None) -> dict:
    """For each thing `measures` says a record's class, test file and group (`key_parts`) measures (None:
    nothing asked for), the largest recorded requirement across the selected classes and files (measures.py's
    `largest`); none
    where the Worker does not list its records. With `strict`, a read the Worker does not answer is an
    `r2.R2Error`, never a file taken for unmeasured: what sizes a job before it runs (gpu_holds.py) is read
    whole or not at all (2026-11-11: one record's read did not come back as a GPU tier was composed, its part
    took the default for a file measured at 5.9 GiB, and the file ran out of a 4 GiB lane)."""
    prefix = f"{ci.CACHE_PREFIX}/{python}/"
    try:
        keys = file_keys(prefix, files, token, held=held, exclude=exclude, strict=strict, until=until)
    # The Worker did not list its records: a measure only packs a lane, so each such file runs alone with the
    # lane's whole share, as one measured on no class does.
    except ci.r2.R2Error as error:
        if strict:
            raise
        print(f"the test cache did not list {prefix}: {error}; files unmeasured here run alone",
              file=sys.stderr)
        return {}

    def read(key: str) -> dict | None:
        if strict:
            return ci.records.strict_record(f"{prefix}{key}", token)
        return ci.recorded(f"{prefix}{key}", token, until=until)

    return ci.gpu_measures.largest(keys, read, lambda key: measures(*ci.key_parts(key)))


def borrowed_records(names: list[str], python: str, held: str, token: str,
                     strict: bool = False, *, until: float | None = None) -> dict[str, dict]:
    """For each of `names`, test files no run on class `held` measured, the most its last records on the
    other classes measured (`largest_records`), any group's and any of its processes' (`varied`: a file's
    process under a user's flags may hold more than the lane's own): what a file has taken on a GPU, which
    a first lane on a class takes as its share. One no class measured is absent. Its run on `held`
    records its own, which every later lane reads."""
    if not names:
        return {}
    return ci.largest_records(python, token, lambda _, name, group: ci.grading.owning(name),
                              names, exclude=held, strict=strict, until=until)


VARIANTS = {"users": ("users_process", {"DEW_TEST_USERS_ARITHMETIC": "1"})}
"""A GPU lane's processes of a file beside its own, by name: the mark of the tests one runs and the
environment it runs under. XLA reads a process's flags once, so tests that must open under a user's flags
(no deterministic ops, JAX's own matmul precision) are a process of their own: under its word the suite's
conftest runs the marked GPU tests and skips the others, as without it it skips the marked ones, so both
processes select and cut a file alike and each test runs in one."""


def booked_cpus() -> int:
    """The CPUs this task's threads may use: the count its node booked it (the fleet agent sets OMP_NUM_THREADS
    from the task's booked cores), else every CPU its affinity spans, which a task its node leaves unpinned
    would read as the whole node's."""
    return int(os.environ.get("OMP_NUM_THREADS") or 0) or max(1, len(os.sched_getaffinity(0)))


def lane_units(python: str, tests: list[str], within: float | None = None) -> dict[str, tuple[str, str, str]]:
    """Each process a GPU lane runs for `tests`, by its name, as its file, its group and its variant: each
    test's own, and after it one for each of `VARIANTS` whose marked tests its file holds, as pytest collects
    the lane's files on the CPU, once a mark. A file with none of a variant's tests starts no process for it;
    one that holds some never goes without it (a variant no lane ran is tests that ran nowhere, silently)."""
    files = sorted({name.partition("#")[0] for name in tests})
    holding = {variant: ci.collected(python, mark, files, within)
               for variant, (mark, _) in ci.VARIANTS.items()}
    units = {}
    for name in tests:
        file, _, group = name.partition("#")
        units[name] = (file, group, "")
        # A test node's (`file::test`) collection counts under its file.
        units |= {f"{file}#{ci.varied(group, variant)}": (file, group, variant)
                  for variant, files_ in holding.items() if ci.grading.owning(file) in files_}
    return units


def _emit_fixture_infra(
    out: Path, python: str, tests: list[str], expected_rows: list[str] | None, error: BaseException,
) -> None:
    """Write typed `fixture_infra` rows for every planned unit/file before pytest or prepare starts."""
    names = expected_rows or [ci.row(python, file, "") for file in tests]
    ci.running.write_verdict(out, [
        {"name": row_name, "exitCode": 75, "kind": "fixture_infra", "output": str(error)}
        for row_name in names
    ])


def gpu_prepared(python: str, tests: list[str], out: Path, *, processes: int, deadline: float,
                 expected_rows: list[str] | None = None) -> int:
    """A GPU lane's prepare, on its node's CPU before its files' GPU run (`gpu_lane`) and with no GPU drawn:
    each of `tests` run once in a process of its own on the CPU alone, under the prepare's word
    (tests/tier_wire.py's PREPARE, under which tests/conftest.py has each test prepare its check-1 sites'
    truths and arms for the node's GPU rather than run, one that prepares none skipped) and its unit's name
    (UNIT): every test of the part, so a site its run reaches never goes unprepared, and its run calls stored
    executables and compiles nothing while it holds the GPU (the day's GPU jobs left 2034 of
    3238 held GPU-minutes idle, tracing and compiling on the host), at most `processes` at once, as its run
    will select and cut it (a group `<file>#G/N` holds in its prepare the tests it holds in its run: the same
    selection, the same weights, DEW_SPLIT_DURATIONS), so each such test computes what its run reads and must
    not compute while it holds the GPU, its float64 truths and its programs compiled for the GPU the node's
    topology names (DEW_NODE_TOPOLOGY), into the store its environment names (DEW_TIER_TRUTHS), which the run
    is given too. Their rows are written to `out` and nothing is recorded, no test having run to its end: a
    prepare that fails is said in its row and exit; its run is red for what it lacks, never computing it on
    the GPU. A file's process under other flags (`lane_units`) prepares apart, under them, as it runs. First
    the pinned fixtures the tests read offline are fetched, as the run fetches them
    (tools/fetched_fixtures.py), so the run finds each whole and waits on no download with the GPU held.
    `deadline` is the whole prepare's: each process is given what is left of it as its turn comes, its own
    end's allowance kept back, so the prepare ends within it however many files and waves it holds, and a file
    it leaves no time is a red row of its own, never started (review: a deadline a process let five files
    outlast the job's own prepare bound, whose session then ended the job and every file's prepare with it);
    its fetch and its collection are within it too."""
    began = time.monotonic()

    def left() -> float:
        return deadline - (time.monotonic() - began)

    try:
        ci.session.fetch_fixtures(python, max(1.0, left()))
    except ci.session.FixtureFetchInfra as error:
        _emit_fixture_infra(out, python, tests, expected_rows, error)
        return 1
    units = ci.lane_units(python, tests, max(1.0, left()))
    verdicts = {name: out.with_name(f"{out.name}.{index}") for index, name in enumerate(units)}
    threads, wire = str(max(1, ci.booked_cpus() // processes)), ci.tier_wire()

    def prepared(name: str, verdict: Path) -> int:
        """`name`'s process, within what is left of the prepare less what its own end may take past its deadline
        (its grace, its group's settling, its reader's last ten seconds); with none left it is not started, its
        row saying so."""
        file, group, variant = units[name]
        if (mine := left() - ci.session.GRACE - ci.SETTLE - 10.0) <= 0:
            why = "not prepared: its lane's prepare had no time left for it"
            ci.running.write_verdict(verdict, [ci.stale_row(python, file, ci.varied(group, variant), why)])
            return 0
        return ci.tested(python, [file], group, verdict, mine, "off", ci.session.GRACE, "",
                         {"JAX_PLATFORMS": "cpu", wire.PREPARE: "1", "OMP_NUM_THREADS": threads,
                          **(ci.VARIANTS[variant][1] if variant else {}), wire.UNIT: name},
                         recorded=False, variant=variant)

    with concurrent.futures.ThreadPoolExecutor(processes) as pool:
        for done in [pool.submit(prepared, name, verdict) for name, verdict in verdicts.items()]:
            done.result()
    rows = [row_ for verdict in verdicts.values() for row_ in json.loads(verdict.read_text())["rows"]]
    ci.running.write_verdict(out, rows)
    return int(any(row_["exitCode"] != 0 for row_ in rows))  # Row 9541: an uncollected file's exit 0 hid it.


def lane_measures(python: str, units: dict[str, tuple[str, str, str]], held: str,
                  token: str, *, until: float | None = None) -> dict[str, dict | None]:
    """What each of a GPU lane's processes (`lane_units`: its file, group and variant) has held on class
    `held`, a record `gpu_needs` reads: its last run's there, a group the tier cut the most its file's runs
    measured there; else its file's on the other classes (`borrowed_records`); None where no run measured
    it."""
    # A group the tier cut by its own seconds holds tests another cut's group of its name did not, so its own
    # last record is not its measure (2026-11-10: a group measured holding two tests was given their pool when
    # it held five, one asking more than the pool): it reads its file's whole run's.
    cut = bool(os.environ.get("DEW_SPLIT_DURATIONS"))

    def last(file: str, group: str) -> dict | None:
        """The last record of `group` of `file`, none where it is an older one, its `pools` summed over its
        run's GPUs: no measure of one, nor a run that measured nothing."""
        found = ci.recorded(ci.record_key(python, ci.row(python, file, group), held), token, until=until)
        return None if found is not None and "pools" in found else found

    def needs(name: str) -> dict | None:
        file, group, variant = units[name]
        found = last(file, ci.varied("" if cut else group, variant))
        # A test node (`file::test`) no run measured holds no more than its file's process.
        if found is None and (whole := ci.grading.owning(file)) != file:
            found = last(whole, ci.varied("", variant))
        return found

    with concurrent.futures.ThreadPoolExecutor(32) as pool:
        records = dict(zip(units, pool.map(needs, units), strict=True))
    # Nor is the whole run alone such a group's measure, which a test added since has outgrown (2026-11-11: a
    # whole run's 3.92 GiB gave a newer test a 5.9 GiB lane, which ran out): it is the most the runs of its
    # file's process on this class measured, whole or a group of any cut. A whole run that measured nothing (a
    # child it did not follow, no report) stays the file's, which so takes the lane's whole share.
    if cut:
        files = {ci.grading.owning(file) for file, _, _ in units.values()}
        # A test node's records (`file::test`) among its file's: the most any of its runs held.
        most = ci.largest_records(
            python, token, lambda _, name, group: (ci.grading.owning(name), ci.place_variant(group)),
            sorted(files), held=held, until=until,
        )
        records = {name: found if found is not None and not ci.gpu_measures.measured(found)
                   else most.get((ci.grading.owning(units[name][0]), units[name][2]), found)
                   for name, found in records.items()}
    # A group no run on this class measured borrows the most its file held on another, which holds at least
    # its own; a file's process under other flags, its tests a part of the file's, the lane's own's first.
    unmeasured = sorted({
        ci.grading.owning(units[name][0]) for name, found in records.items() if found is None
    })
    borrowed = ci.borrowed_records(unmeasured, python, held, token, until=until)
    return {name: records[name] or records.get(f"{file}#{group}" if group else file)
            or borrowed.get(ci.grading.owning(file)) for name, (file, group, _) in units.items()}


def _write_lane_verdict(
    out: Path,
    python: str,
    units: Mapping[str, tuple[str, str, str]],
    tests: list[str],
    rows_by_unit: Mapping[str, list[dict]],
    unheld: Mapping[str, str],
    short: Mapping[str, str],
    unstarted_why: str,
) -> None:
    """Atomically write the combined lane verdict `out` from cached per-unit rows plus stale placeholders
    for not-yet-completed units and `unheld` units (row 19207)."""
    rows = [{**verdict, "output": f"{short[name]}\n{verdict.get('output', '')}"} if name in short else verdict
            for name in tests if name in rows_by_unit
            for verdict in rows_by_unit[name]]
    rows += [ci.stale_row(python, units[name][0], ci.varied(units[name][1], units[name][2]), unstarted_why)
             for name in tests if name not in rows_by_unit]
    rows += [ci.stale_row(python, file, ci.varied(group, variant), unheld[name])
             for name, (file, group, variant) in units.items() if name in unheld]
    ci.running.write_verdict(out, rows)


def _run_lane_units(
    python: str,
    units: Mapping[str, tuple[str, str, str]],
    tests: list[str],
    holds: Mapping[str, float],
    shares: Mapping[str, float],
    verdicts: Mapping[str, Path],
    *,
    budget: float,
    total: float,
    processes: int,
    threads: str,
    deadline: float,
    task_ends: float | None,
    cache: str,
    common: str,
    network: bool,
    held_class: str,
    on_unit_verdict: Callable[[str], None],
    on_unit_done: Callable[[str], None],
) -> None:
    """Run `tests` within `budget` and optional shared `task_ends`, reusing preflight `held_class` and
    flushing changed snapshots through the lane's single aggregate verdict owner (row 19207)."""
    waiting = sorted(tests, key=lambda name: -holds[name])
    running: dict[concurrent.futures.Future, str] = {}
    with concurrent.futures.ThreadPoolExecutor(processes) as pool:
        while waiting or running:
            rem = None if task_ends is None else task_ends - time.monotonic()
            if waiting and rem is not None and rem <= 0:
                waiting.clear()
            free = budget - sum(holds[name] for name in running.values())
            fits = next((name for name in waiting if holds[name] <= free), None)
            if fits is not None and len(running) < processes:
                waiting.remove(fits)
                # Its pool taken at its first op, or grown where it holds the whole share, as this lane
                # says whatever its own environment does: a GPU node's session grows every job's pool.
                environ = {"XLA_PYTHON_CLIENT_MEM_FRACTION": str(shares[fits] / total),
                           "XLA_PYTHON_CLIENT_PREALLOCATE": "false" if shares[fits] >= budget else "true",
                           "OMP_NUM_THREADS": threads}
                file, group, variant = units[fits]
                unit_deadline = deadline if rem is None else min(deadline, rem)
                running[pool.submit(ci.tested, python, [file], group, verdicts[fits], unit_deadline, cache,
                                    ci.session.GRACE, common,
                                    {**environ, **(ci.VARIANTS[variant][1] if variant else {})}, None,
                                    network, variant=variant, publish_by=task_ends,
                                    held_class=held_class,
                                    on_local_verdict=lambda name=fits: on_unit_verdict(name))] = fits
                continue
            if not running:
                break
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                name = running.pop(future)
                future.result()
                on_unit_done(name)


def _remaining_task_budget(task_deadline: float | None) -> float | None:
    """Remaining seconds of `task_deadline`, honoring an absolute epoch deadline stamped once in
    `DEW_TASK_DEADLINE_AT` (by `tools/nvgpu_lean_run.sh`) so bootstrap and lane share one parser/clock."""
    raw_at = os.environ.get("DEW_TASK_DEADLINE_AT")
    env_rem: float | None = None
    if raw_at:
        try:
            env_rem = max(0.0, float(raw_at) - time.time())
        except ValueError:
            env_rem = None
    if task_deadline is None:
        return env_rem
    return task_deadline if env_rem is None else min(task_deadline, env_rem)


def _emit_unstarted_lane(
    out: Path, python: str, files: list[str], expected_rows: list[str] | None, why: str,
) -> int:
    if expected_rows:
        rows = [ci.stale_row(*ci.parsed_row(row_name), why) for row_name in expected_rows]
    else:
        rows = [ci.stale_row(python, file, "", why) for file in files]
    ci.running.write_verdict(out, rows)
    return 0


def _lane_preflight(
    python: str, tests: list[str], network: bool, task_ends: float | None,
) -> tuple[float, float, str, dict[str, tuple[str, str, str]]] | None:
    """Run fixture fetch, GPU memory/class probes, and `lane_units` under one shared `task_ends` budget,
    returning `(total, budget, device_class, units)` or `None` if the budget expires at any stage."""
    def left() -> float | None:
        return None if task_ends is None else task_ends - time.monotonic()

    try:
        if (rem := left()) is not None and rem <= 0:
            return None
        ci.session.fetch_fixtures(python, rem)
        if (rem := left()) is not None and rem <= 0:
            return None
        mem_answers = ci.run_keys.gpu_query("memory.total,memory.reserved", timeout=rem)
        total = min((int(whole) - int(kept)) * 2 ** 20 for whole, kept in
                    (answer.split(",") for answer in mem_answers))
        budget = float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", ci.WHOLE_GPU)) * total
        if (rem := left()) is not None and rem <= 0:
            return None
        held = ci.run_keys.device_class(network, timeout=rem)
        if (rem := left()) is not None and rem <= 0:
            return None
        units = ci.lane_units(python, tests, rem)
    except subprocess.TimeoutExpired as error:
        print(f"gpu lane preflight timed out before starting units: {error}", file=sys.stderr)
        return None
    return total, budget, held, units


def gpu_lane(python: str, tests: list[str], out: Path, *, cache: str, processes: int,
             deadline: float, network: bool = False, task_deadline: float | None = None,
             expected_rows: list[str] | None = None) -> int:
    """Run `tests` on this process's share of the one GPU it sees, each once, as a task of its own
    (`tested`), and write their verdict rows to `out`: a test file, or one group of one as CI names it
    (`<file>#G/N`, the Gth of N runs of the tests the file's collection here finds, split.py), whose row is
    that group's, so every test of a file cut into groups runs once, whatever an earlier run of it held
    (audit, 2026-11-08: the GPU tier's parts named tests an earlier tier ran, so a new one never ran, and a
    test named apart read "no evidence ran"). With `network`, the network lane: each file's
    network-marked tests alone, which every other task deselects (`invocation.SELECTION`), run with the Hub
    open on a node that reaches it, their records on a class of their own (`device_class`), so the test
    cache reruns only those whose inputs changed (no CI run reached the published
    checkpoints' parity tests).

    A file that shares the lane with none, the only one or one at a time (`processes`), takes its whole
    share. Else a file's process is given the share its last run on this GPU's class measured, green or
    red (a group the tier cut, the most any run of its file on the class did), and files start heaviest
    first while what they hold with their children (`gpu_needs`) fits the share this process was given
    (`XLA_PYTHON_CLIENT_MEM_FRACTION`, as gpu-run sets it), at most `processes` at once. A file that runs
    out of a measured share is red: it took more than its last run, whose peak its next run is given. A
    file no run on this class measured borrows its share from the largest any other GPU class's last run
    measured (`borrowed`), so a first lane on a class packs its files as a measured one does; one red
    under it is red, run once, as every red is (a red under sharing is a red), and its measured peak is
    the next lane's. A file given the lane's whole share (alone, measured on no class, measured that
    large, or with a child the lane did not follow, as the fla reference's in another environment's
    Python) grows its pool as it uses it rather than taking the share at its first GPU op
    (`XLA_PYTHON_CLIENT_PREALLOCATE`), so such a child has what the file has not yet taken; a file that
    grows to the whole share still leaves its child none. Each file's process takes its share of the CPUs
    this process may use, as of the files that run at once (`OMP_NUM_THREADS`): a torch reference arm's
    small ops on all of a node's 30 CPUs ran 13 times slower than on 4 (test_gemma3n's gradient reference
    on an A100 node, 1175 s against armada's 326 s), and the more so as files share them.

    First the pinned fixtures the tests read offline are fetched while the Hub is reachable
    (tools/fetched_fixtures.py): a store file already whole is kept, and a pin whose upload is due stops
    the lane before any file runs."""
    began = time.monotonic()
    remaining_budget = _remaining_task_budget(task_deadline)
    task_ends = None if remaining_budget is None else began + remaining_budget
    unstarted_why = "its task's deadline was reached before this unit began"
    try:
        preflight = _lane_preflight(python, tests, network, task_ends)
    except ci.session.FixtureFetchInfra as error:
        _emit_fixture_infra(out, python, tests, expected_rows, error)
        return ci.running.told(out, 0)
    if preflight is None:
        return _emit_unstarted_lane(out, python, tests, expected_rows, unstarted_why)
    total, budget, held, units = preflight
    token = os.environ["DEW_XLA_CACHE_TOKEN"]
    threads = str(max(1, ci.booked_cpus() // processes))
    tests = list(units)

    measures = ci.lane_measures(python, units, held, token, until=task_ends)
    if task_ends is not None and time.monotonic() >= task_ends:
        return _emit_unstarted_lane(
            out, python, tests,
            expected_rows or [ci.row(python, f, ci.varied(g, v)) for f, g, v in units.values()],
            unstarted_why,
        )
    # No less than its programs' need, nor below it.
    prepared = ci.gpu_measures.prepared_needs(python, tests, ci.tier_wire())
    # The per-unit process pool is not the entire job allowance; keep the separate reservation for its
    # children. The outer scheduler retained both, even when this GPU's own cache has no such record.
    carried = ci.gpu_measures.carried_needs()
    floors = {name: carried.get(ci.grading.owning(file), (0.0, 0.0)) for name, (file, _, _) in units.items()}
    minimum = {name: max(prepared.get(name, 0.0), floors[name][1]) for name in tests}
    unheld = ci.gpu_measures.unschedulable(prepared, budget, float(ci.WHOLE_GPU) * total, held)
    for name in tests:
        if name not in unheld and minimum[name] > budget:
            unheld[name] = (f"unschedulable on {held}: the measured unit and its children need "
                            f"{minimum[name] / 2 ** 30:.2f} GiB, past this lane's {budget / 2 ** 30:.2f} GiB")
    ci.filed_needs(python, units, prepared, unheld, held, token, until=task_ends)
    if task_ends is not None and time.monotonic() >= task_ends:
        return _emit_unstarted_lane(
            out, python, tests,
            expected_rows or [ci.row(python, f, ci.varied(g, v)) for f, g, v in units.values()],
            unstarted_why,
        )
    tests = [name for name in tests if name not in unheld]
    # Alone, a file takes the whole share: its last peak and headroom, 4.7 GB of a free A10's 24, left no
    # block of the 2.5 GiB its next run asked for.
    alone = processes == 1 or len(tests) == 1
    needed = {name: (budget, budget) if alone else
              ci.gpu_needs(measures[name], budget, max(prepared.get(name, 0.0), floors[name][0]))
              for name in tests}
    shares = {name: share for name, (share, _) in needed.items()}
    holds = {name: max(hold, floors[name][1]) for name, (_, hold) in needed.items()}
    short = ci.gpu_measures.measured_short({name: measures[name] for name in tests}, budget)
    # Before any test writes under tests/, the inputs every file's key hashes.
    common = ci.lane_inputs(python)
    verdicts = {name: out.with_name(f"{out.name}.{index}") for index, name in enumerate(tests)}
    verdict_lock = threading.Lock()
    rows_by_unit: dict[str, list[dict]] = {}
    wrote_aggregate = False

    def publish_unit(name: str) -> None:
        nonlocal wrote_aggregate
        unit_rows = json.loads(verdicts[name].read_text())["rows"]
        with verdict_lock:
            if rows_by_unit.get(name) == unit_rows and wrote_aggregate:
                return
            rows_by_unit[name] = unit_rows
            _write_lane_verdict(
                out, python, units, tests, rows_by_unit, unheld, short, unstarted_why,
            )
            wrote_aggregate = True

    def ensure_unit(name: str) -> None:
        if name not in rows_by_unit:
            publish_unit(name)

    _run_lane_units(
        python, units, tests, holds, shares, verdicts,
        budget=budget, total=total, processes=processes, threads=threads,
        deadline=deadline, task_ends=task_ends, cache=cache, common=common, network=network,
        held_class=held, on_unit_verdict=publish_unit, on_unit_done=ensure_unit,
    )
    if not wrote_aggregate:
        _write_lane_verdict(out, python, units, tests, rows_by_unit, unheld, short, unstarted_why)
    return 0


def filed_needs(python: str, units: Mapping[str, tuple[str, str, str]], prepared: Mapping[str, float],
                unheld: Container[str], held: str, token: str, *, until: float | None = None) -> None:
    """Each GPU lane unit of `units` whose prepared need (`prepared`) the lane could not hold (`unheld`) filed
    where a GPU tier sizes its next part by it (records.py's `need_key`, gpu_holds.py), and each one filed
    before that it held filed again at its need now: a run's measured peak is no admission's need, so a held
    unit's need stands while its programs do, and one shrunk is filed smaller; one no lane runs again retires
    at `NEED_DAYS`. Each write tried once: one not made sizes the next part as before."""
    if not prepared:
        return
    within = f"{ci.CACHE_PREFIX}-need/{python}/{held}/"
    try:
        prefix = f"{ci.CACHE_PREFIX}-need/{python}/"
        files = sorted({ci.grading.owning(units[name][0]) for name in prepared})
        keys = file_keys(prefix, files, token, held=held, until=until)
        filed = {key.removeprefix(held + "/") for key in keys}
    except ci.r2.R2Error:
        filed = set()  # None read: only the unheld filed.
    for name, need in prepared.items():
        if until is not None and time.monotonic() >= until:
            break
        file, group, variant = units[name]
        key = ci.records.need_key(python, ci.row(python, file, ci.varied(group, variant)), held)
        if name in unheld or key.removeprefix(within) in filed:
            ci.written(key, token, json.dumps({"need": need, "at": time.time()}).encode(),
                       tries=1, until=until)


def lane_asked(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """`gpu-lane` as its arguments ask: a lane's prepare, the network lane, or a CUDA lane over its files."""
    if args.tests is None and not args.network:
        parser.error("gpu-lane names its --tests; only the network lane (--network) takes every file "
                     "holding a network-marked test by default")
    if args.prepare:
        if args.network or args.cache is not None:
            parser.error("gpu-lane --prepare names its --tests, and takes neither --network nor --cache")
        prepare_budget = _remaining_task_budget(args.task_deadline)
        prepare_deadline = args.deadline if prepare_budget is None else min(args.deadline, prepare_budget)
        expected = args.expected_rows.split() if args.expected_rows else None
        return ci.gpu_prepared(ci.PYTHONS[0], args.tests.split(), args.out, processes=args.processes,
                               deadline=prepare_deadline, expected_rows=expected)
    if args.cache is None:
        parser.error("gpu-lane names the test cache's policy (--cache)")
    tests = args.tests.split() if args.tests is not None else list(ci.network_files(ci.PYTHONS[0]))
    expected = args.expected_rows.split() if args.expected_rows else None
    return ci.gpu_lane(ci.PYTHONS[0], tests, args.out, cache=args.cache, processes=args.processes,
                       deadline=args.deadline, network=args.network, task_deadline=args.task_deadline,
                       expected_rows=expected)
