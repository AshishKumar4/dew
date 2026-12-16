"""The GPU tier: its files and records, a file's dry prepare on the CPU, and a GPU lane's run of its rows.
Loaded by tools/armada/ci.py by its path (`ci._sibling`), which hands itself here as `ci`: the names ci.py's
code shares are read through it, so one replaced there is replaced for every caller."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from collections.abc import Container, Mapping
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


def marked(python: str) -> tuple[dict[str, int], dict[str, list[str]]]:
    """Each test file of this checkout with tests marked one of `invocation.MARKS`, and how many, as pytest
    collects it on the CPU: what a batch's GPU run holds, whatever the records say; and each such file's
    GPU generations, those its marked tests are pinned to (the mark `generations`, pins.py), none where a
    test of it runs on every one."""
    found = ci.collection.selected(python, " or ".join(ci.invocation.MARKS), ci.test_files())
    return found.counts(), found.generations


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
              strict: bool = False) -> list[str]:
    """Only each requested file's object subtree, across the recorded device classes (or just `held`)."""
    if not files:
        return []
    store = ci.store(token)
    classes = [held + "/"] if held else store.prefixes(prefix)
    parents = [at + file + "/" for at in classes if at[:-1] != exclude for file in files]

    def listed(parent: str) -> list[str]:
        return [parent + key for key in store.keys(prefix + parent, strict=strict)]

    with concurrent.futures.ThreadPoolExecutor(min(8, len(parents) or 1)) as pool:
        return [key for keys in pool.map(listed, parents) for key in keys]


def largest_records(python: str, token: str, measures, files: list[str], *, held: str = "", exclude: str = "",
                    strict: bool = False) -> dict:
    """For each thing `measures` says a record's class, test file and group (`key_parts`) measures (None:
    nothing asked for), the largest recorded requirement across the selected classes and files (measures.py's
    `largest`); none
    where the Worker does not list its records. With `strict`, a read the Worker does not answer is an
    `r2.R2Error`, never a file taken for unmeasured: what sizes a job before it runs (gpu_holds.py) is read
    whole or not at all (2026-11-11: one record's read did not come back as a GPU tier was composed, its part
    took the default for a file measured at 5.9 GiB, and the file ran out of a 4 GiB lane)."""
    prefix = f"{ci.CACHE_PREFIX}/{python}/"
    try:
        keys = file_keys(prefix, files, token, held=held, exclude=exclude, strict=strict)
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
        return ci.recorded(f"{prefix}{key}", token)

    return ci.gpu_measures.largest(keys, read, lambda key: measures(*ci.key_parts(key)))


def borrowed_records(names: list[str], python: str, held: str, token: str,
                     strict: bool = False) -> dict[str, dict]:
    """For each of `names`, test files no run on class `held` measured, the most its last records on the
    other classes measured (`largest_records`), any group's and any of its processes' (`varied`: a file's
    process under a user's flags may hold more than the lane's own): what a file has taken on a GPU, which
    a first lane on a class takes as its share. One no class measured is absent. Its run on `held`
    records its own, which every later lane reads."""
    return ci.largest_records(python, token, lambda _, name, group: ci.grading.owning(name),
                              names, exclude=held, strict=strict) if names else {}


def prepare_shared(python: str) -> str:
    """What every dry prepare's row shares: every row's (`shared`) and the prepare's own recipe
    (`prepares.RECIPE`), which runs beside what its tests record."""
    common = ci.shared(python)
    digest = hashlib.sha256(common.encode())
    recipe = hashlib.sha256()
    for path in ci.prepares.RECIPE:
        read = path.encode() + Path(path).read_bytes()
        digest.update(read)
        recipe.update(read)
    prepared = digest.hexdigest()
    ci.run_keys.SHARED_PARTS[prepared] = {**ci.run_keys.SHARED_PARTS[common],
                                          "the prepare's recipe": recipe.hexdigest()[:16]}
    return prepared


def prepared_row(name: str) -> bool:
    """Whether a verdict's row `name` is a dry prepare's (`dry_prepared`), no run of its file's tests."""
    return ":" in name and ci.prepares.prepared_group(ci.parsed_row(name)[2], ci.VARIED)


def dry_prepared(python: str, tests: list[str], split: str, out: Path, deadline: float, cache: str) -> int:
    """A task's dry prepares of GPU tier files on this CPU (prepares.py's `run`)."""
    return ci.prepares.run(ci, python, tests, split, out, deadline, cache)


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


def gpu_prepared(python: str, tests: list[str], out: Path, *, processes: int, deadline: float) -> int:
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

    subprocess.run([f".venv-{python}/bin/python", "tools/fetched_fixtures.py", "fetch"], check=True,
                   timeout=max(1.0, left()))
    units = ci.lane_units(python, tests, max(1.0, left()))
    verdicts = {name: out.with_name(f"{out.name}.{index}") for index, name in enumerate(units)}
    threads = str(max(1, ci.prepares.booked_cpus() // processes))

    def prepared(name: str, verdict: Path) -> int:
        file, group, variant = units[name]
        return ci.prepares.process(ci, python, file, group, verdict, left(), unit=name,
                                   threads=threads, users=bool(variant), variant=variant)

    with concurrent.futures.ThreadPoolExecutor(processes) as pool:
        for done in [pool.submit(prepared, name, verdict) for name, verdict in verdicts.items()]:
            done.result()
    rows = [row_ for verdict in verdicts.values() for row_ in json.loads(verdict.read_text())["rows"]]
    out.write_text(json.dumps({"rows": rows}))
    return int(any(row_["exitCode"] != 0 for row_ in rows))  # Row 9541: an uncollected file's exit 0 hid it.


def lane_measures(python: str, units: dict[str, tuple[str, str, str]], held: str,
                  token: str) -> dict[str, dict | None]:
    """What each of a GPU lane's processes (`lane_units`: its file, group and variant) has held on class
    `held`, a record `gpu_needs` reads: its last run's there, a group the tier cut the most its file's runs
    measured there; else its file's on the other classes (`borrowed_records`); None where no run measured
    it."""
    # A group the tier cut by its own seconds holds tests another cut's group of its name did not, so its own
    # last record is not its measure (2026-11-10: a group measured holding two tests was given their pool when
    # it held five, one asking more than the pool): it reads its file's whole run's.
    cut = bool(os.environ.get("DEW_SPLIT_DURATIONS"))

    def needs(name: str) -> dict | None:
        file, group, variant = units[name]
        place = ci.row(python, file, ci.varied("" if cut else group, variant))
        found = ci.recorded(ci.record_key(python, place, held), token)
        # A test node (`file::test`) no run measured holds no more than its file's process.
        if found is None and (whole := ci.grading.owning(file)) != file:
            found = ci.recorded(ci.record_key(python, ci.row(python, whole, ci.varied("", variant)), held),
                                token)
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
            python,
            token,
            lambda _, name, group: (ci.grading.owning(name), ci.place_variant(group)),
            sorted(files),
            held=held,
        )
        records = {name: found if found is not None and not ci.gpu_measures.measured(found)
                   else most.get((ci.grading.owning(units[name][0]), units[name][2]), found)
                   for name, found in records.items()}
    # A group no run on this class measured borrows the most its file held on another, which holds at least
    # its own; a file's process under other flags, its tests a part of the file's, the lane's own's first.
    borrowed = ci.borrowed_records(sorted({ci.grading.owning(units[name][0])
                                           for name, found in records.items() if found is None}),
                                   python, held, token)
    return {name: records[name] or records.get(f"{file}#{group}" if group else file)
            or borrowed.get(ci.grading.owning(file)) for name, (file, group, _) in units.items()}


def gpu_lane(python: str, tests: list[str], out: Path, *, cache: str, processes: int,
             deadline: float, network: bool = False) -> int:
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

    A file's process is given the share its last run on this GPU's class measured, green or red (a group
    the tier cut, the most any run of its file on the class did), and files start heaviest first while
    what they hold with their children (`gpu_needs`) fits the share this process was given
    (`XLA_PYTHON_CLIENT_MEM_FRACTION`, as gpu-run sets it), at most `processes` at once. A file that runs
    out of a measured share is red: it took more than its last run, whose peak its next run is given. A
    file no run on this class measured borrows its share from the largest any other GPU class's last run
    measured (`borrowed`), so a first lane on a class packs its files as a measured one does; one red
    under it is red, run once, as every red is (a red under sharing is a red), and its
    measured peak is the next lane's. A file given the lane's whole share (measured on no class, measured
    that large, or with a child the lane did not follow, as the fla reference's in another environment's
    Python) grows its pool as it uses it rather than taking the share at its first GPU op
    (`XLA_PYTHON_CLIENT_PREALLOCATE`), so such a child has what the file has not yet taken; a file that
    grows to the whole share still leaves its child none. Each file's process takes its share of the CPUs
    this process may use, as of the files that run at once (`OMP_NUM_THREADS`): a torch reference arm's
    small ops on all of a node's 30 CPUs ran 13 times slower than on 4 (test_gemma3n's gradient reference
    on an A100 node, 1175 s against armada's 326 s), and the more so as files share them.

    First the pinned fixtures the tests read offline are fetched while the Hub is reachable
    (tools/fetched_fixtures.py): a store file already whole is kept, and a pin whose upload is due stops
    the lane before any file runs."""
    subprocess.run([f".venv-{python}/bin/python", "tools/fetched_fixtures.py", "fetch"], check=True)
    token = os.environ["DEW_XLA_CACHE_TOKEN"]
    # The memory the GPU gives a process, less what its driver and firmware keep: the total XLA and a node's
    # session take this lane's fraction of (within nvidia-smi's MiB). Of the GPU's whole memory, a share was
    # a pool short by what the driver keeps (2026-11-11: a GH200's 1,103 of 97,871 MiB made a 5.91 GiB share
    # a 5.84 GiB pool, which ran out). XLA takes the fraction of each GPU the lane sees, so of several (two
    # emulated H100s, a node's GPUs) it is the least, which every one of them holds.
    total = min((int(whole) - int(kept)) * 2 ** 20 for whole, kept in
                (answer.split(",") for answer in ci.run_keys.gpu_query("memory.total,memory.reserved")))
    # A job holding the whole GPU is given no fraction (a node sets one for a part of a GPU alone, its
    # session's settings): its processes may take what one process takes by JAX's own default (row 2570).
    budget = float(os.environ.get("XLA_PYTHON_CLIENT_MEM_FRACTION", ci.WHOLE_GPU)) * total
    held = ci.run_keys.device_class(network)
    threads = str(max(1, ci.prepares.booked_cpus() // processes))

    # Each process the lane runs (`lane_units`): a test's file and group (`<file>#G/N`; none, a whole
    # file), and its file's process under other flags, where it holds tests for one.
    units = ci.lane_units(python, tests)
    tests = list(units)

    measures = ci.lane_measures(python, units, held, token)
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
    ci.filed_needs(python, units, prepared, unheld, held, token)
    tests = [name for name in tests if name not in unheld]
    needed = {name: ci.gpu_needs(measures[name], budget, max(prepared.get(name, 0.0), floors[name][0]))
              for name in tests}
    shares = {name: share for name, (share, _) in needed.items()}
    holds = {name: max(hold, floors[name][1]) for name, (_, hold) in needed.items()}
    short = ci.gpu_measures.measured_short({name: measures[name] for name in tests}, budget)
    # Before any test writes under tests/, the inputs every file's key hashes.
    common = ci.lane_inputs(python)
    verdicts = {name: out.with_name(f"{out.name}.{index}") for index, name in enumerate(tests)}

    waiting = sorted(tests, key=lambda name: -holds[name])
    running: dict[concurrent.futures.Future, str] = {}
    with concurrent.futures.ThreadPoolExecutor(processes) as pool:
        while waiting or running:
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
                running[pool.submit(ci.tested, python, [file], group, verdicts[fits], deadline, cache,
                                    ci.session.GRACE, common,
                                    {**environ, **(ci.VARIANTS[variant][1] if variant else {})}, None,
                                    network, variant=variant)] = fits
                continue
            done, _ = concurrent.futures.wait(running, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                future.result()
                del running[future]
    rows = [{**verdict, "output": f"{short[name]}\n{verdict.get('output', '')}"} if name in short else verdict
            for name in tests for verdict in json.loads(verdicts[name].read_text())["rows"]]
    rows += [ci.stale_row(python, file, ci.varied(group, variant), unheld[name])
             for name, (file, group, variant) in units.items() if name in unheld]
    out.write_text(json.dumps({"rows": rows}))
    return 0


def filed_needs(python: str, units: Mapping[str, tuple[str, str, str]], prepared: Mapping[str, float],
                unheld: Container[str], held: str, token: str) -> None:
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
        filed = {key.removeprefix(held + "/") for key in file_keys(prefix, files, token, held=held)}
    except ci.r2.R2Error:
        filed = set()  # None read: only the unheld filed.
    for name, need in prepared.items():
        file, group, variant = units[name]
        key = ci.records.need_key(python, ci.row(python, file, ci.varied(group, variant)), held)
        if name in unheld or key.removeprefix(within) in filed:
            ci.written(key, token, json.dumps({"need": need, "at": time.time()}).encode(), tries=1)


def lane_asked(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    """`gpu-lane` as its arguments ask: a lane's prepare, the network lane, or a CUDA lane over its files."""
    if args.tests is None and not args.network:
        parser.error("gpu-lane names its --tests; only the network lane (--network) takes every file "
                     "holding a network-marked test by default")
    if args.prepare:
        if args.network or args.cache is not None:
            parser.error("gpu-lane --prepare names its --tests, and takes neither --network nor --cache")
        return ci.gpu_prepared(ci.PYTHONS[0], args.tests.split(), args.out, processes=args.processes,
                               deadline=args.deadline)
    if args.cache is None:
        parser.error("gpu-lane names the test cache's policy (--cache)")
    tests = args.tests.split() if args.tests is not None else list(ci.network_files(ci.PYTHONS[0]))
    return ci.gpu_lane(ci.PYTHONS[0], tests, args.out, cache=args.cache, processes=args.processes,
                       deadline=args.deadline, network=args.network)
