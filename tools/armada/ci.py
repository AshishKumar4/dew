#!/usr/bin/env python3
"""Dew's CI on armada (.armada.json): the plan, and each task it maps.

    python3 tools/armada/ci.py plan --target=SECONDS --timings=FILE
    python3 tools/armada/ci.py task --python=3.12 --tests="tests/a.py tests/b.py" --split=[G/N] --out=FILE
    python3 tools/armada/ci.py durations VERDICT
    python3 tools/armada/ci.py gpu-tier [--evidence] [--shards=N]
    python3 tools/armada/ci.py gpu-lane --tests="tests/b.py#1/2" --out=FILE --cache=on --processes=N
    python3 tools/armada/ci.py gpu-lane --network [--tests=...] --out=FILE --cache=on --processes=N
    python3 tools/armada/ci.py gpu-lane --prepare --tests="tests/b.py#1/2" --out=FILE --processes=N
    python3 tools/armada/ci.py coverage items --target=SECONDS --timings=FILE [--scenarios] > ITEMS
    python3 tools/armada/ci.py coverage report DIR
    python3 tools/armada/ci.py gangs

The plan prints a task matrix for each Python CI proves. Whole test files are
packed heaviest first into the lightest of the tasks, each near `target`
seconds, so a task imports only its own modules. A file heavier than that runs
as groups of its tests (`session.groups`, tools/armada/split.py): runs of consecutive
tests in node-id order, each as light as that many runs let it be, a heavier
test alone. Each group also pays the file's setup (its module's fixtures,
imports and compiles), which is what armada measured the file at beyond its
tests' times in tests/test_durations.json, at the cut its rows were last timed
at and shared among that cut's groups (`measured_cut`), so the file takes the
fewest groups whose heaviest, setup included, holds to `target` (`cuts.split`). A file weighs armada's
estimate of its last green runs (dew-ops' `Timings.estimates`), whole or at a cut every group of which they
measured; else an estimate (`estimated`): a cut some groups of which they measured, the rest imputed from
tests/test_durations.json, or that record alone; else it runs alone.
Each entry names its rows, one a file (or a file's group), so armada grades a task that leaves
one out as not green, and armada queues the heaviest entries first.

A task runs its files under its Python's environment (tools/armada/install.sh)
with CI's selection, and writes a verdict row for each. A row is red on a
failed or erroring test, on a test skipped because its import failed (a file
CI would never have run), or when pytest left no report of it. A task still
running at its deadline, short of armada's own timeout, is interrupted and
every row it holds is red (`kind` "deadline"), so a hang is graded, with what
pytest reports as it is interrupted, rather than leaving the task without a
verdict. Its rows' seconds, which armada times the next plan by, are what the
task knows of each file (`deadline_shares`): the file its tests were running
at the deadline, the one whose test started last, carries its own tests'
seconds and the task's wall time no file's tests account for, at least what
the file needs, so the next plan cuts it finer; a file that finished its tests'
own seconds; and a file that never started has none: its row says
`"unobserved": true`, with `seconds` 0, and armada weighs no plan by it (its
`timings` still name its file, at 0, so a file it shares with other rows is not
timed by those alone). A check-1 site too long for one task, marked
check1_shards(seeds, per_task) on its test
(`sites`), runs apart from its file's tasks as armada's map and judge
(`site_entries`): map tasks of per_task of its seeds each, or as many as two group
targets hold once their seconds are measured (`cut_draws`), which draw them into
their artifacts and judge nothing, and a judge that waits on them, pools their
draws from its inputs and reports the site's row, `<file>#<test>`, as a run
that drew every seed itself would; a map task that does not pass exits 1, and
armada reads its judge red, naming it. Other work too long for one task, marked
shards(units, per_task), runs so too, its map tasks taking per_task of its
units each. A check-1 site that also declares a weighed check (reference_error's
`conditioning`), check1_shards(seeds, per_task, conditioning,
conditioning_per_task), draws its weighed units in map tasks of their own,
conditioning_per_task each, past its unweighted ones, every one a later task
its judge asks for. Each row
also carries its tests' own times, which `durations` folds into tests/test_durations.json from main's CI
(`armada verdict <sha> --json`): a file whose record no longer cuts it as it
runs takes what its tests took (`folded`). The land queue folds main's CI so
at each train, as a head of its own, and no hand edits the record.

The test cache reuses a file's row when its inputs are unchanged since it ran green. A
green row records the checkout's Python files its tests executed
(tools/armada/executed.py) and its key, a hash of those files, the
directories under src/ that hold them, however deep (so a module added
beside one, or an __init__.py on the way to one, changes it), the file
itself and what every file shares (`shared`: the environment's locks, the
CI tools, the names of the non-Python files under tests/ but its fixtures and
under src/, of the Python files under tests/ but the test modules, and src/'s
entries). A fixture is the input of the runs that opened, listed or probed it.
A test module, or a module in a package a file never imported, is no input
of that file's: a train that loses a head reruns only the files the head's
modules reached (the land queue's recompose after a pull). A task
recomputes each of its files' keys from the record made on its own class
(`device_class`: float32 results differ by CPU microarchitecture, and by GPU)
and reports the recorded green row
instead of running a file whose key matches, which ran green on exactly these
inputs there. A row keeps no key, and is never reused, where its run was red,
where its task's watch of the files it opened was blind, where it read a file
its own processes wrote, or where it is a dry prepare's group of a file whose
collection is not its record's (`record`). The fleet keeps records under `CACHE_PREFIX`
in its shared filesystem. With DEW_TEST_CACHE=off where the plan runs, which its
entries carry to their tasks (`--cache`), or without a configured result store,
a task runs every file; with 'cold', it looks rows up as with 'on',
its plan weighing every task it runs cold (`policy`).

A row's record also says where its tests read the backend and which are
marked to run on a GPU (`gpu-tier --evidence` reports it); `gpu-tier` names the
files marked to run on a GPU, a day's and a batch's alike: the behavioural flows
(tests/test_gpu_*.py; no unit test runs on a GPU, ledger 2452), and after them,
on a line of JSON, the GPU generations each file's tests are pinned to (the
mark `generations`; none, a file every generation runs). A GPU
node runs them with `gpu-lane`, each as a task of a CUDA lane, whose rows are
recorded and reused on the GPU's class as a CPU task's are on the CPU's. With `--prepare`, a lane's files
run first on the node's CPU, no GPU drawn, for what their GPU run reads and must not compute while it holds
the GPU (`gpu_prepared`: every test of its part, under the prepare's word, each preparing its float64
truths and its programs compiled for the node's GPU or skipped, as tests/conftest.py decides), nothing of it
recorded. With `--network`, a GPU node that
reaches the Hub runs every file's network-marked tests, which every other task sets aside, as one lane of
their own, recorded on a class of their own, so each train reruns only the files whose inputs changed.

`coverage` measures src/dew's branch coverage over the suite, on demand and never
per batch: `items` prints the plan's tasks for the oldest Python as armada map
items, each running its files under coverage.py (pyproject.toml's
[tool.coverage.run], the Python processes its tests start included) with the
test cache off, since a reused row covers nothing, and writing its data among
the task's artifacts; a traced task records nothing in the cache either.
`report` combines the artifacts' data under DIR and writes DIR/coverage.json and
DIR/coverage.md, a module a line, the least covered first. `items --scenarios` measures the
scenario suite alone (coverage_report.py's `SCENARIO_SUITE`, docs/design/testing.md: a short run a cell
of each scenario):

    armada map --commit=SHA --artifacts=DIR --items=ITEMS --timeout=6000 \
        -- sh -c {item}

A task reads the fleet's shared XLA cache and runs in the commit's environment.
It has coverage_report.py's `DEADLINE` and armada's timeout past it; a pass with a task
cut short is refused (`report`), its coverage partial. A target well under CI's keeps tasks short.
"""

import base64
import functools
import hashlib
import importlib.util
import json
import lzma
import os
import re
import sys
import tomllib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    pass


HERE = Path(__file__).resolve().parent
# The inputs, keys and records of a run (run_keys.py), by its path, and its loader (`run_keys.loaded`), which
# loads every other neighbour here, once each.
_spec = importlib.util.spec_from_file_location("armada_run_keys", HERE / "run_keys.py")
assert _spec is not None and _spec.loader is not None
run_keys = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run_keys)
_loaded = run_keys.loaded


@functools.cache
def check1_wire():
    """Check 1's map and judge contract, its one owner (tests/check1_wire.py): what runs a site's test as a
    map task (DRAWS, RECORDS), as their judge (POOL), a judge's ask for its later map tasks (LATER) and its
    stages log (STAGES). Loaded where a plan shards a site, so a checkout of the harness alone (a page
    generator's scratch copy) imports this file."""
    return _loaded(HERE.parents[1] / "tests" / "check1_wire.py")


@functools.cache
def tier_wire():
    """The GPU tier's prepare-to-lane contract, its one owner (tests/tier_wire.py): the prepare's word and
    unit, and where its truths and needs are filed. Loaded where a lane prepares, as `check1_wire` is."""
    return _loaded(HERE.parents[1] / "tests" / "tier_wire.py")


# The neighbours run_keys.py loaded, which this file takes from it, one module of each serving both.
session, records, followed, digests, grading, costs, cuts, rows = (
    run_keys.session, run_keys.records, run_keys.followed, run_keys.digests, run_keys.grading, run_keys.costs,
    run_keys.cuts, run_keys.rows)
invocation = run_keys.invocation
child_groups = _loaded(HERE / "child_groups.py")
coverage_report = _loaded(HERE / "coverage_report.py")
r2 = records.r2
watched = _loaded(HERE / "watched.py")
progress, peaks = (_loaded(HERE / f"{name}.py") for name in ("progress", "peaks"))
recycle = _loaded(HERE / "recycle.py")
natives = _loaded(HERE / "natives.py")
host, stalls, temp_roots = (_loaded(HERE / f"{name}.py") for name in ("host", "stalls", "temp_roots"))
partition = _loaded(HERE / "partition.py")
prepares = _loaded(HERE / "prepares.py")
VARIANTS = prepares.VARIANTS
fold = _loaded(HERE / "fold.py")
narrowing = _loaded(HERE / "narrowing.py")
command_line = _loaded(HERE / "arguments.py")
row, parsed_row, row_place, key_parts = rows.row, rows.parsed_row, rows.row_place, rows.key_parts
# How a plan hands a task the rows it kept (run_keys.py's `kept_token`, `kept_tasks`, `kept_of`).
kept_token, kept_tasks, kept_of = run_keys.kept_token, run_keys.kept_tasks, run_keys.kept_of
# The test cache's records (records.py), by the names this file and its tests read them.
(store, record_key, green_key, main_key, baseline_key, epoch_key, Unread, UNREAD, epoch, begun, standing,
 recorded, record_of, written, listed, CACHE_PREFIX, RECORD_TRIES, epochs_of, EPOCH_SECONDS, MAINLINE,
 mainline, merge_base, given_mainline, red_key, last_green_key) = (
    records.store, records.record_key, records.green_key, records.main_key, records.baseline_key,
    records.epoch_key, records.Unread, records.UNREAD, records.epoch, records.begun, records.standing,
    records.recorded, records.record_of, records.written, records.listed, records.CACHE_PREFIX,
    records.RECORD_TRIES, records.epochs_of, records.EPOCH_SECONDS, records.MAINLINE, records.mainline,
    records.merge_base, records.given_mainline, records.red_key, records.last_green_key)
# run_keys.py's names the land queue's tools read from this module (red_rows.py's and suspect_items.py's
# `sites`, `site_task`), and the constants this file's code reads by name; every other reader reads
# run_keys.py's names there.
(sites, site_task, COLLECT, SITE_MARK, INPUTS, ARTIFACTS) = (
    run_keys.sites, run_keys.site_task, run_keys.COLLECT, run_keys.SITE_MARK, run_keys.INPUTS,
    run_keys.ARTIFACTS)
VARIED, varied, cut_of, place_variant = rows.VARIED, rows.varied, rows.cut_of, rows.place_variant
shares, collection = (_loaded(HERE / f"{name}.py") for name in ("shares", "collection"))
gpu_measures = _loaded(HERE / "measures.py")
GPU_HEADROOM, gpu_needs = gpu_measures.GPU_HEADROOM, gpu_measures.gpu_needs
apportioned, deadline_shares, task_shares = shares.apportioned, shares.deadline_shares, shares.task_shares
# The names the land queue's tools read from this module at every commit they run (land.sh's `ci.STALE`,
# run_tests.py's `node_of`), older commits' and newer alike.
STALE, node_of = grading.STALE, grading.node_of
code_of, unit, units = digests.code_of, digests.unit, digests.units
SETTLE = 30.0
"""Seconds a task's process group has, after SIGKILL, to be reaped and gone: inside armada's own timeout
with the default deadline and grace (session.DEADLINE + session.GRACE + 30 + the reader's 10 < .armada.json's
1800)."""

REPO = Path(__file__).resolve().parents[2]
HASHED_BY = "3.13"
"""The Python this file runs under wherever it runs, the plan's and every task's alike (`pinned`), so a key
the plan computes is the one a task recorded: a module's units are what this Python's parser and compiler
make of its text (`digested`), which each release changes (2026-10-30: plans under the PC's 3.14 and a GitHub
runner's 3.12 found none of the 3.13 tasks' records fresh, and every file took a task of its own). It is the
Python the tasks' image runs this file under, so a task runs it as it is."""
_CLASSIFIERS = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["classifiers"]
_PREFIX = "Programming Language :: Python :: "
PYTHONS = tuple(sorted((classifier.removeprefix(_PREFIX) for classifier in _CLASSIFIERS
                        if re.fullmatch(re.escape(_PREFIX) + r"\d+\.\d+", classifier)),
                       key=lambda version: tuple(int(part) for part in version.split("."))))
"""The tested versions pyproject.toml's classifiers declare, oldest first: the floor runs every test on every
run, the newest every test on the census and on a pushed run, whatever its cache's policy, the files whose
behaviour changed with it (`NEWEST_FILES`). `pythons` prints them for tools/armada/install.sh, and `pythons
--check` holds .python-version and the environment's smoke (.armada.json) to them."""
NEWEST_FILES = (
    # Annotations, which 3.14 evaluates lazily (PEP 649): records and their config (ec3c5fb54).
    "tests/test_config.py", "tests/test_encoders.py", "tests/test_registry_records.py",
    "tests/test_records.py", "tests/test_record_keys.py", "tests/test_linen_records.py",
    "tests/test_run_records.py",
    # The command line, through tyro's reading of those annotations.
    "tests/test_config_cli.py", "tests/test_tpu_cli.py",
    # Data loading: providers without TensorFlow (5cec9cc9d, ee7fa9ee0, 20294b686) and a
    # fetcher pool under 3.14's forkserver start (1b8a67804).
    "tests/test_data.py", "tests/test_hf_data.py", "tests/test_data_mixtures.py",
    "tests/test_online_loader.py",
    # Threads at interpreter exit, which 3.14 ends differently (e8fececd5, 72caf7ed6), and the
    # compilation cache's codec (931d6f2e1).
    "tests/test_iterator_lifecycle.py", "tests/test_distribution.py",
    "tests/test_instrumentation.py",
    # Host memory a test bounds or records: a pool's export, once bounded by tracemalloc's peak, which moved
    # on 3.14 past half its model in CI's process alone and never saw XLA's buffers, now by resident pages
    # (ledger 3794); and a mixture's compile, its tracemalloc peak recorded.
    "tests/test_saved_pool_exports.py", "tests/test_mixture_scale.py",
)
"""The files the newest Python runs whole on a pushed run, its cache's policy on or off: those its changes
broke before, and the ones around the same machinery. It imports every other test file there (`COLLECT`), and
runs every file on the census: a policy-off train ran every file on both Pythons, doubling its suite (train
542's 3.14 rows were 43 container-hours of 87). The list is kept by hand, from those breaks, because no record
can derive it: the test cache records the checkout's files a run executed and read (executed.py), while each
break lived in the standard library's or a dependency's behaviour under the new Python (PEP 649's lazy
annotations read through tyro, forkserver as the default start method, threads ended at interpreter exit, a
process's allocations under tracemalloc), which no record sees; and the plan runs where the records' token is
not. A file red on the newest Python alone (the census's, a lane's run) joins the list."""
COLLECT_SECONDS = 6.0
"""A file's collection where armada recorded none: past the slowest rate it has run at (train 459: 5.1 s a
file on a Genoa host, 1.0 on a Turin one)."""
SKIPPED = {"tests/test_multihost.py"}
"""CI runs it in the multihost job, across the containers of an armada gang."""


SHARED = ("pyproject.toml", "src/dew/_cleanup.py", *invocation.WHOLE_HARNESS)
"""The files every test file's key covers, each as digests.py's `shared_part` reads it (a Python module by
its code, pyproject.toml by what a test process runs under), beside its environment's locks (`shared`:
their indexes and shared distributions' pins, each other pin its importers' alone), the environment's own
inputs, which .armada.json names (`environment_files`), and .armada.json's parts a test process sees
(`armada_seen`): what every test process runs or reads, what it is started with and runs under
(invocation.py), the process group it runs as and the plugins loaded into it among them. The plan's own
code (this file, session.py's weights, deadlines and cuts, split.py's selection, whose tests a group's key
holds itself, `members`) runs outside the tests or decides only which of them a run holds, so a change to it
reruns none of them; nor does the durations record (`invocation.DURATIONS`), which only a split file's
groups are cut from, so a group's key covers its own file's entries alone (`cache_key`); nor does a fixture
or a package's data, which is the input of the files whose runs opened it, however they opened it
(executed.py's `Opens`)."""
PREPARE_SIZE = "large"
"""The container every dry prepare task runs on, a kept one's among them (`prepares.entries`), which
compiles a kept row its lookup misses (`unrun`): a prepare compiles a GPU group's programs on the CPU,
which a medium's 10 GiB does not hold (test_gpu_recurrence.py#9/11's peaked at the whole 10 GiB, alone in
1,431 s, and was killed beside other tasks in train 1269). Its tests' recorded peaks are their CPU runs'
and size none of it (`session.sized`). Here, in the plan's code, not in the prepare's recipe
(`prepares.RECIPE`), so placing it keys no prepare's row."""
WHOLE_GPU = "0.75"
"""The share of a GPU a lane given the whole of it hands its files (`gpu_lane`): what JAX's client
preallocates where no XLA_PYTHON_CLIENT_MEM_FRACTION is set."""
ARMADA_SEEN = ("environment", "environments", "env")
""".armada.json's parts a test process runs in, beside its task's command and secrets (`armada_seen`):
its pool, size, target, plan and the task's deadline and mode decide where and when tasks run, never
what a test sees (a pool change once reran every file)."""


def armada_seen(text: str | None) -> str:
    """The parts of .armada.json (`text`, or None where there is none) a test process sees: its
    environments, their variables (`ARMADA_SEEN`), and its task's command and secrets, as one text."""
    if text is None:
        return "missing"
    config = json.loads(text)
    task = config.get("task", {})
    return json.dumps({**{part: config.get(part) for part in ARMADA_SEEN},
                       "command": task.get("command"), "secrets": task.get("secrets")}, sort_keys=True)


UNKEYED_ENVIRONMENT = ("tools/armada/fixtures.epoch",)
"""Environment key files no row's key covers: the fixture pins' epoch says only which pins the image's store
was filled with (tools/armada/install.sh), and a pin's file is the input of the runs that open it already
(`shared_parts`), so writing it anew rebuilds the image and reruns no row."""


def environment_files() -> list[str]:
    """The files .armada.json builds the tasks' environments from (digests.py's `environment_files`), but
    those that key no row (`UNKEYED_ENVIRONMENT`). A shell script runs no Python a record could see."""
    return [name for name in digests.environment_files() if name not in UNKEYED_ENVIRONMENT]


def shared(python: str, locks: tuple[str, ...] = ()) -> str:
    """The hash of what every test file's run shares (`shared_parts`), its parts' digests kept by it
    (`run_keys.SHARED_PARTS`) for the records its tasks write."""
    parts = shared_parts(python, locks)
    common = run_keys.hashed("", parts)
    run_keys.SHARED_PARTS[common] = run_keys.part_digests(parts)
    return common


def shared_parts(python: str, locks: tuple[str, ...] = ()) -> list[tuple[str, bytes]]:
    """What every test file's run shares, each part named: `python`, the `SHARED` files, `locks` beside the
    environment's own (a GPU lane's every lock, `lane_inputs`; a CPU task's lock is its environment's),
    .armada.json's parts a test process sees (`armada_seen`), and the names of tests/'s conftest.py and
    __init__.py files and of src/'s own entries, whose arrival can change what an import finds (a conftest.py
    or a top-level package that shadows another), and of every data file under tests/ but its fixtures and
    under src/ (an existence probe before the recorder starts). A module within a package under src/ is its
    importers' input alone, with its package's other modules (`inputs`), a helper module under tests/ the
    input of each run that imported a module of its name (followed.py's `shadowing`), a test module no other
    file's, and a fixture is its openers', listers' and probers' (executed.py's `Opens`, followed.py's
    `PROBES`): so a train that loses a head runs again only what that head's files reached
    (8 fixtures changed reran all 485 tasks of train 222's second round)."""
    parts = [("python", python.encode())]
    # A conftest.py, which pytest loads by its path for every test beside and below it, and a package's
    # __init__.py; a helper module is the input of each run that imported a module of its name, which it
    # would shadow (followed.py's `shadowing`, digests.py's `looked_up`), so a helper of a new name reruns
    # no file (train 315's one new helper under tests/ reran all 2490 tasks).
    parts.append(("tests' conftest.py and __init__.py names", b"".join(
        str(path).encode() for path in sorted(Path("tests").rglob("*.py"))
        if "__pycache__" not in path.parts and path.name in ("conftest.py", "__init__.py"))))
    # The names of every data file under tests/ but its fixtures, and of every package's data: an existence
    # probe a library makes at import, before the recorder starts, is no record's. A fixture is its openers',
    # listers' and probers' alone, as a run records every probe it makes (followed.py's `PROBES`;
    # 2026-10-29: train 277 reused 2 of 1967 rows once a head added fixtures). A build's output and a fetched
    # payload, which a planner's checkout lacks, are not named: they are their build's and their manifest's
    # (`digests.built`, fetched_fixtures' `manifest`, `digests.contents`), whose names are.
    parts.append(("data file names", b"".join(
        b"fixture:" + str(path).encode()
        for root in ("tests", "src") for path in sorted(Path(root).rglob("*"))
        if (path.is_file() and path.suffix != ".py" and not digests.built(path)
            and digests.FIXTURES not in path.parents and not digests.fetched.manifest(path).is_file()))))
    armada = Path(".armada.json")
    parts.append((".armada.json", armada_seen(armada.read_text() if armada.is_file() else None).encode()))
    # A lock the environment is not built from (a GPU lane's CUDA lock, `lane_inputs`) is keyed whole: its
    # rows' distributions are the environment's locks' alone (digests.py's `distribution`).
    built = digests.environment_locks()
    for name in sorted({*SHARED, *locks, *environment_files(), "src"}):
        shaped = Path(name).is_file() and (name in built or not name.startswith("locks/"))
        parts.append((name, name.encode() + (digests.shared_part(name, Path(name).read_bytes()) if shaped
                                             else digests.contents(name))))
    return parts


GPU_LANE = ("tools/armada/ci.py", "tools/armada/prepares.py", "tools/armada/lanes.py",
            "tools/armada/running.py")
"""The modules a GPU lane's file runs under beyond what every file's run shares (`SHARED`), each by its code
(`code_of`): the environment a file runs in on a GPU (a user's process's, `VARIANTS`; its pool's fraction,
preallocation and threads, `lanes.gpu_lane`), its share and deadline, its prepare (prepares.py) and the
process that runs it (`running.tested`), where a CPU task's are the session's (row 15331: the lane's
environment moved to lanes.py, which its key did not read, and an edit to it reused a green row)."""


EMULATOR = ("tools/nvgpu_lean.json", "tools/nvgpu_lean_run.sh", "tools/nvgpu_lean_cudnn.py")
"""What a lane on emulated GPUs runs under beyond a GPU lane's own (`lane_inputs`): the nvgpu-lean bundle
tools/nvgpu_lean.json pins, the wrapper that runs a lane in it, which names the emulated GPUs
(NVGPU_LEAN_GPU), and the cuDNN it gives the lane (tools/nvgpu_lean_cudnn.py), so a new pin or a change to
either runs every emulated row again."""


def lane_inputs(python: str) -> str:
    """The hash of what a GPU lane's file shares (`gpu_lane`): what every test file's run shares (`shared`),
    and the modules that set its environment and run it (`GPU_LANE`); under a tier's word
    (`tier_wire.GPU_TIER`, its caller's), that its files run their gpu-marked tests alone, so a submitted
    job's run of every test it names is never a tier's row of the same file, nor a tier's a job's; and on
    emulated GPUs (NVGPU_LEAN_GPU, which tools/nvgpu_lean_run.sh sets), the emulator (`EMULATOR`)."""
    locks = tuple(map(str, Path("locks").glob("*.txt")))
    own = "".join(code_of(name).hex() for name in GPU_LANE)
    if os.environ.get(tier_wire().GPU_TIER) == "1":
        own += "\0gpu-marked"
    if os.environ.get("NVGPU_LEAN_GPU"):
        own += "".join(hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in EMULATOR)
    common = shared(python, locks)
    lane = hashlib.sha256((common + own).encode()).hexdigest()
    run_keys.SHARED_PARTS[lane] = {**run_keys.SHARED_PARTS[common],
                                   "the GPU lane's own": hashlib.sha256(own.encode()).hexdigest()[:16]}
    return lane


READ_TOKEN = "DEW_XLA_CACHE_READ_TOKEN"
"""The test cache's read-only token, which the plan reads records with (`reusable`): it never writes them."""


class _Names:
    """This file's names as its siblings read them (`_sibling`): each read from this module's globals as it
    is used, so a name replaced here (`ci.X = ...`, as the tests patch it) is the one every sibling reads,
    however this file was loaded (run as a script, or by its path, registered as a module or not:
    gpu_holds.py)."""

    def __getattr__(self, name: str):
        try:
            return globals()[name]
        except KeyError:
            raise AttributeError(name) from None


def _sibling(name: str):
    """This file's sibling module `name` by its path, handed this file's names (`_Names`) as its `ci`, its
    spec's loader state: the names this file's code shares, its siblings' among them, read through it, so
    one replaced here is replaced for every caller."""
    spec = importlib.util.spec_from_file_location(f"armada_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    spec.loader_state = _Names()
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The definitions this file's code shares, by concern, each in a module of its own.
packing = _sibling("packing")
(recorded_plan, recorded_tests, cut_histories, measured_weights, estimated, APART, packed,
 PLACED, PLACED_FILES, policy, same_shared, at_commit, borrowed) = (
    packing.recorded_plan, packing.recorded_tests, packing.cut_histories, packing.measured_weights,
    packing.estimated, packing.APART, packing.packed, packing.PLACED,
    packing.PLACED_FILES, packing.policy, packing.same_shared, packing.at_commit, packing.borrowed)
planning = _sibling("planning")
(CLASSES, pinned_classes, reusable, stopped_sites, green_record, reused_classes, reused, fresh, STOPPED,
 CELL_STOPS, rate, site_rate, site_costs, site_classes, site_entries, plan, keyed, collect_entries,
 KEPT_UNFOUND, stale_row, unbaselined, stale_cost, sited, afforded, collect) = (
    planning.CLASSES, planning.pinned_classes, planning.reusable, planning.stopped_sites,
    planning.green_record, planning.reused_classes, planning.reused, planning.fresh,
    planning.STOPPED, planning.CELL_STOPS, planning.rate, planning.site_rate, planning.site_costs,
    planning.site_classes,
    planning.site_entries, planning.plan, planning.keyed, planning.collect_entries, planning.KEPT_UNFOUND,
    planning.stale_row,
    planning.unbaselined, planning.stale_cost, planning.sited, planning.afforded, planning.collect)
running = _sibling("running")
(targeted, task, told, TOLD_LINES, split_site, site_child, site_environment, asked, later_file, stopped,
 stages_file, reused_rows, SIDECARS, task_files, ran_pytest, evidence_name, watched_pytest, unrun, unstarted,
 epochs_first, Processes, RECORDS, PLAIN_RECYCLE_AT, ran_in_processes, graded_across, row_tests, tested,
 kept_records, INTERRUPTED, task_environment, reported_cases, read_json, read_text, untracked, restored,
 stopped_at_deadline, PID_ARTIFACT, marked_pid) = (
    running.targeted, running.task, running.told, running.TOLD_LINES, running.split_site, running.site_child,
    running.site_environment,
    running.asked, running.later_file, running.stopped, running.stages_file, running.reused_rows,
    running.SIDECARS, running.task_files, running.ran_pytest, running.evidence_name,
    running.watched_pytest, running.unrun, running.unstarted, running.epochs_first, running.Processes,
    running.RECORDS, running.PLAIN_RECYCLE_AT, running.ran_in_processes, running.graded_across,
    running.row_tests, running.tested, running.kept_records, running.INTERRUPTED,
    running.task_environment, running.reported_cases, running.read_json, running.read_text,
    running.untracked, running.restored, running.stopped_at_deadline,
    running.PID_ARTIFACT, running.marked_pid)
lanes = _sibling("lanes")
(gpu_tier, marked, test_files, network_files, collected, largest_records, borrowed_records, prepare_shared,
 prepared_row, dry_prepared, lane_units, gpu_prepared, lane_measures, gpu_lane, filed_needs, lane_asked) = (
    lanes.gpu_tier, lanes.marked, lanes.test_files, lanes.network_files, lanes.collected,
    lanes.largest_records, lanes.borrowed_records, lanes.prepare_shared, lanes.prepared_row,
    lanes.dry_prepared, lanes.lane_units, lanes.gpu_prepared, lanes.lane_measures, lanes.gpu_lane,
    lanes.filed_needs, lanes.lane_asked)
verdicts = _sibling("verdicts")
(verdict_rows, folded_entries, folded, coverage_items, GANG, gangs, pythons, slow, flagged) = (
    verdicts.verdict_rows, verdicts.folded_entries, verdicts.folded, verdicts.coverage_items,
    verdicts.GANG, verdicts.gangs, verdicts.pythons, verdicts.slow, verdicts.flagged)


PLAN_REFUSED = 4
"""A plan's exit where its commit's own source is refused (`session.Unplannable`), its text on stderr: the
commit's red, which a caller grading the commit reads as no other exit of the planner."""


def _fixture_infra_verdict(python: str, tests: list[str], split: str, out: Path, message: str) -> int:
    """Emit typed `fixture_infra` verdict rows for every row of a task whose absent fixture fetch failed
    transiently before pytest started, then exit with the commit's `redExit` via `running.told`."""
    _, group = running.split_site(split)
    names, kept = run_keys.kept_of([token.removeprefix(prepares.TOKEN) for token in tests])
    targets: list[tuple[str, str]] = list(kept)
    seen = set(targets)
    for name in names:
        if (name, group) not in seen and (name, "") not in seen:
            targets.append((name, group))
            seen.add((name, group))
    rows = [
        {
            "name": row(python, name, row_group),
            "exitCode": 75,
            "kind": "fixture_infra",
            "output": message,
        }
        for name, row_group in targets
    ]
    running.write_verdict(out, rows)
    return running.told(out, 0)


def main() -> int:
    parser = command_line.parser(PYTHONS, session.DEADLINE)
    args = parser.parse_args()
    if args.operation in ("task", "pytest", "gpu-tier"):  # each collects tests: the pins they read, fetched
        try:
            lacking = digests.fetched.absent(Path())
            args.deadline -= session.fetched_absent(args.python, args.deadline, lacking)
        except session.FixtureFetchInfra as error:
            if args.operation == "task":
                return _fixture_infra_verdict(
                    args.python, args.tests.split(), args.split, args.out, str(error),
                )
            print(f"fetched_fixtures: {error}", file=sys.stderr)
            return 75
    if args.operation == "pythons":
        return pythons(check=args.check)
    if args.operation == "gangs":
        print(json.dumps(gangs()))
        return 0
    if args.operation == "keep":
        listed = lzma.decompress(base64.b64decode(args.ran.read_text())).decode().splitlines()
        left = [json.loads(line) for line in listed]
        with given_mainline(args.main):
            reds, kept = run_keys.keep(left, shared, pinned_classes(), args.since)
        args.out.write_text(json.dumps({"rows": reds}))
        print("green runs of other hosts:",
              ", ".join(f"{count} {why}" for why, count in kept.most_common()) or "none")
        return 0
    if args.operation == "slow":
        return flagged(args.verdict, args.new)
    if args.operation == "partition":
        nodes = partition.collected(line for listed in args.collected
                                    for line in listed.read_text().splitlines())
        wrong = partition.compared(nodes, [found for found in json.loads(args.verdict.read_text())["rows"]
                                           if not prepared_row(found["name"])], PYTHONS[0], SKIPPED)
        print(f"{sum(map(len, nodes.values()))} tests of {len(nodes)} files collected: "
              + ("each in one row" if not wrong else f"{len(wrong)} lines of rows that are not their tests"),
              *wrong, sep="\n")
        return 1 if wrong or not nodes else 0
    if args.operation == "durations":
        target = json.loads(Path(".armada.json").read_text())["target"]
        before, verdict = session.entries(), json.loads(args.verdict.read_text())
        recorded = folded_entries(before, verdict, target, verdict_rows(verdict))
        if recorded != before:
            invocation.DURATIONS.write_text(json.dumps(recorded, indent=0) + "\n")
        changed = sorted({grading.owning(node) for node in before.keys() ^ recorded.keys()}
                         | {grading.owning(node) for node in before.keys() & recorded.keys()
                            if before[node] != recorded[node]})
        print(f"{len(changed)} files refolded in {invocation.DURATIONS}: {' '.join(changed) or 'none'}")
        return 0
    if args.operation == "gpu-tier":
        # A GPU runs its marked files alone, a batch's and a day's alike (ledger 2452); --evidence prints that
        # tier, each file with its records' backend reads beside its marked tests.
        tier, pinned = marked(args.python)
        if args.evidence:
            reads = gpu_tier(args.python)
            for name, count in tier.items():
                evidence = [item for item in reads.get(name, []) if not item.startswith("mark:")]
                print(name, f"{count} marked", *evidence, sep="\t")
            return 0
        # Each shard's files on a line, spread by their tests' recorded times.
        recorded = recorded_tests()
        for _, names in packed({name: sum(recorded.get(name, [1.0])) for name in tier}, args.shards):
            print(*names)
        # And each file's pinned generations, one line of JSON: what a tier's composer cuts each kind's by.
        print(json.dumps(pinned))
        return 0
    if args.operation == "pytest":  # argparse keeps the `--` that sets pytest's arguments apart from these
        arguments = args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        return targeted(args.python, arguments, args.report, args.tests.split(), args.split, args.deadline)
    if args.operation == "gpu-lane":
        return lane_asked(parser, args)
    if args.operation == "coverage":
        if args.stage == "report":
            return coverage_report.report(args.directory)
        timings = json.loads(args.timings.read_text()) if args.timings.is_file() else {}
        print(json.dumps(coverage_items(args.target, timings, args.scenarios)))
        return 0
    if args.operation == "policy":
        print(policy(args.base))
        return 0
    if args.operation == "plan":
        if args.planned is not None:
            taken = frozenset(args.without.read_text().split()) if args.without is not None else frozenset()
            given = json.loads(args.planned.read_text())["include"]
            print(json.dumps({"include": narrowing.narrowed(given, taken)}))
            return 0
        impact: dict = {}
        timings = json.loads(args.timings.read_text()) if args.timings.is_file() else {}
        try:
            entries = plan(args.target, timings, census=args.census, key_impact=impact)
        except session.Unplannable as refusal:
            print(refusal.code, file=sys.stderr)
            return PLAN_REFUSED
        print(json.dumps({"include": entries, "key_impact": impact, "result_pointer_outbox": 1}))
        return 0
    if args.split == COLLECT:
        return collect(args.python, args.tests.split(), args.out, args.deadline)
    # A dry prepare's task, or its row run again by its file and its group, as the land queue runs one.
    with given_mainline(args.main):
        if args.tests.startswith(prepares.TOKEN) or prepares.prepared_group(args.split, VARIED):
            return dry_prepared(args.python, args.tests.split(), args.split, args.out, args.deadline,
                                args.cache)
        return task(args.python, args.tests.split(), args.split, args.out, args.deadline, args.cache,
                    coverage=args.coverage, census=args.census == "1")


def pinned(argv: list[str]) -> None:
    """This file run again under HASHED_BY, as uv finds or fetches it, with `argv`, where another Python
    runs it: on a planner's machine, a GitHub runner or a GPU node. Not `coverage report`, which keys nothing
    and reads coverage.py's data under the interpreter its caller installed coverage.py in
    (`coverage_report.report`)."""
    running = f"{sys.version_info.major}.{sys.version_info.minor}"
    if argv[:2] != ["coverage", "report"] and running != HASHED_BY:
        os.execvp("uv", ["uv", "run", "--no-project", "--python", HASHED_BY, "python",
                         str(Path(__file__).resolve()), *argv])


if __name__ == "__main__":
    pinned(sys.argv[1:])
    raise SystemExit(main())
