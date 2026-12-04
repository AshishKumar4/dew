"""How the plan weighs and packs a file's rows into tasks: their recorded and measured seconds, the cut a
file's rows were timed at, and the placement and policy a task's environment holds. Loaded by
tools/armada/ci.py by its path (`ci._sibling`), which hands itself here as `ci`: the names ci.py's code shares
are read through it, so one replaced there is replaced for every caller."""

import heapq
import re
import subprocess
from pathlib import Path
from typing import Any

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


def recorded_tests() -> dict[str, list[float]]:
    """Each file's tests' times recorded (`own_tests`), one shared setup's one weight (`session.units`)."""
    found = {name: ci.run_keys.own_tests(name, tests) for name, tests in ci.run_keys.parted_record().items()}
    return {name: ci.session.unit_seconds(list(own), list(own.values()))
            for name, own in found.items() if own}


def stored_weights() -> dict[str, list[float]]:
    """Each split file's stored cut (`session.CUTS`) that still holds its recorded tests (`own_tests`,
    `session.holds`) as its groups' recorded seconds, which the plan runs it as (`cuts.weighed`)."""
    stored, parted, held = ci.session.stored_cuts(), ci.run_keys.parted_record(), {}
    for name, bounds in stored.items():
        if (own := ci.run_keys.own_tests(name, parted.get(name, {}))) and ci.session.holds(
                groups := ci.session.cut_by(list(own), bounds), own, ci.session.held_seconds()):
            held[name] = [sum(own[node] for node in group) for group in groups]
    return held


def weights(files: list[str], timings: dict, python: str = ci.PYTHONS[0]) -> dict[str, float | None]:
    """Each file's seconds on armada under `python`: its median, which armada sums over a split file's groups
    (`task`), or its tests' sum in tests/test_durations.json where that is more: each test's record is its
    recorded time (`durations`), so a sum past the median may mean the measured runs predate the file's
    current tests, and the sum is a floor on what it takes. base/kernels' route census, 1,576 tests recorded
    at 2,654 s in a file main ran in 6 s, was packed by that median with six other files into one task, which
    ran past its deadline (train 18). Else the recorded sum, scaled by how much slower armada ran the files
    measured both ways, and never below it, a floor as a measured file's is (a test's cold time outweighs a
    warm run's measure); else None, for a file nothing has timed."""
    recorded = {name: sum(tests) for name, tests in ci.recorded_tests().items()}
    # A file armada holds no timing of weighs its rows' sum at the cut they name (`measured_cut`), which is
    # what its timing would say: armada keeps a plan's rows from run to run, and drops the file timings a run
    # did not itself measure (ledger 5579).
    measured = {}
    for name in files:
        held = timings.get("files", {}).get(ci.row(python, name, ""))
        cut = ci.measured_cut(timings, python, name) if held is None else None
        if held is not None or cut is not None:
            measured[name] = held if cut is None else cut[0]
    ratios = sorted(measured[name] / recorded[name] for name in files
                    if name in measured and recorded.get(name, 0) > 1)
    slower = ratios[len(ratios) // 2] if ratios else 1.0
    return {name: max(measured[name], recorded.get(name, 0.0)) if name in measured
            else recorded[name] * max(slower, 1.0) if name in recorded else None for name in files}


def measured_cut(timings: dict, python: str, name: str) -> tuple[float, int] | None:
    """What `name` took under `python` at the cut its rows in `timings` name, and that cut's count
    (`cuts.measured_cut`, over its rows by their groups, `grouped_rows`)."""
    return ci.cuts.measured_cut(ci.grouped_rows(timings.get("rows", {})).get((python, name), {}))


APART = re.compile(r"\bpytest\.mark\.torchax\b")
"""A file marked `torchax` imports torchax, which renames torch's privateuse1 backend to "jax" for
the whole process, so a torch.compile in a later file of its task fails (test_reference_helpers'
MXFP4, armada dew-20261011231242-dd32ac90): its tasks hold only files so marked."""


def packed(weights: dict[str, float], count: int) -> list[tuple[float, list[str]]]:
    """The names of `weights` packed heaviest first into the lightest of `count` bins: each bin's
    weight and its names, sorted, in bin order."""
    bins: list[tuple[float, int, list[str]]] = [(0.0, index, []) for index in range(count)]
    for name in sorted(weights, key=lambda name: (-weights[name], name)):
        held, index, names = heapq.heappop(bins)
        heapq.heappush(bins, (held + weights[name], index, [*names, name]))
    return [(held, sorted(names)) for held, _, names in sorted(bins, key=lambda bin_: bin_[1])]


PLACED = ("src/", "tests/", "tools/", "examples/", "recipes/", "docs/", "tutorials/", "site/", ".github/",
          "kernels/", "stubs/", "licenses/", "images/", ".thresh/")
"""Where a changed file is placed by the records (executed.py): a Python file a test ran, a page, a notebook
or a workflow it read (followed.py's `HIDDEN_INPUTS`), a fixture its openers read. A native kernel package's
sources (kernels/), which the environment installs as a built wheel, never as these files, a type stub, a
license, an image and thresh's annotations are placed alike: each is the input of the files whose runs read
it, of none where none does. A change elsewhere is placed by none, and runs the whole suite (`policy`): a
workflow change reran every file while no record placed it (the maintainer, 2026-10-28: 5 of 10 trains ran
with the cache off, 0.75% of rows reused), and a change to a kernel package's wrapper ran train 537's whole
suite on both Pythons."""


PLACED_FILES = ("README.md", "CONTRIBUTING.md", "AGENTS.md", "LICENSE", "CHANGELOG.md", "MANIFEST.in",
                ".gitattributes")
"""The checkout's own files at its root that tests read as a page is read, and the changelog, which no test
reads (test_changelog_merge writes its own) and most heads add an entry to: placed by none, it turned the
cache off for every train holding such a head, which then ran its whole suite on every round (train 149: 30
task-hours, twice)."""


def policy(base: str) -> str:
    """The test cache's policy (DEW_TEST_CACHE) for this checkout's change from `base`: 'off', every file run,
    for a change to a file the records do not place (`PLACED`), which no key covers; 'cold' for a change to
    what every test process runs or reads (`SHARED`, a Python module of it by its code; a lock, the
    environment's files), which every key covers (`shared`), so no row of main's is found and every file runs,
    the plan weighing each task cold, while a train composed again on the same inputs, and the next on them,
    finds the rows the first ran green (owner, 2026-11-13: train 793's second round reran all 4,113 tasks its
    first had run under the same inputs); else 'on', each file run where its inputs changed. A tool is such an
    input of each file whose run executed or read it, which its key hashes, so a changed tool runs those files
    again and no other (train 115 reran its whole suite for five tools no pulled head had touched, under a
    policy that reran every file that read any tool)."""
    changed = subprocess.run(["git", "diff", "--name-only", "--no-renames", f"{base}...HEAD"], check=True,
                             capture_output=True, text=True).stdout.split()
    if ".armada.json" in changed:
        before = ci.at_commit(base, ".armada.json")
        armada = Path(".armada.json")
        if ci.armada_seen(None if before is None else before.decode()) == ci.armada_seen(
                armada.read_text() if armada.is_file() else None):
            changed.remove(".armada.json")  # where and when tasks run, never what a test sees
    whole = {*ci.SHARED, *ci.environment_files(), ".armada.json", ".python-version"}
    # A lock the environment is not built from is a GPU lane's alone (`lane_inputs`): it reruns no CPU file.
    changed = [name for name in changed if not name.startswith("locks/") or name in whole]
    # A SHARED module whose code `base` holds as it is (a docstring's or a comment's edit) keys every row as
    # it did (`code_of`, `shared`), so it leaves the cache on (Main, 2026-11-07: 12 of the queue's last 20
    # train runs ran cold on harness edits).
    changed = [name for name in changed
               if not (name in ci.SHARED and name.endswith(".py") and ci.same_code(base, name))]
    if any(not (name.startswith(ci.PLACED) or name in ci.PLACED_FILES)
           for name in changed if name not in whole):
        return "off"
    return "cold" if any(name in whole for name in changed) else "on"


def same_code(base: str, name: str) -> bool:
    """Whether Python file `name` is the same code at commit `base` as in this checkout (`code_of`): a file
    added or removed since is not."""
    before = ci.at_commit(base, name)
    return (before is not None and Path(name).is_file()
            and ci.digests.code_digest(before, name) == ci.code_of(name))


def at_commit(commit: str, name: str) -> bytes | None:
    """File `name`'s bytes at `commit`, or None where it holds none."""
    found = subprocess.run(["git", "show", f"{commit}:{name}"], capture_output=True, check=False)
    return found.stdout if found.returncode == 0 else None


def borrowed(timings: dict, python: str) -> dict:
    """`timings` with each file's and row's time `python` has none of taken from another Python's
    (the most of theirs): 3.14 runs every file only on the census, and a file weighed by its
    tests' least recorded times instead is dispatched late by armada's longest-first order (train
    143: 3.14 tasks of 500-800 s started 550-760 s into the run)."""
    def filled(times: dict) -> dict:
        others: dict[str, float] = {}
        # A map task's seconds are its own Python's, under its task's name (`site_task`).
        for name, seconds in times.items():
            if ":" not in name:
                continue
            other, rest = name.split(":", 1)
            if other != python and f"{python}:{rest}" not in times:
                others[f"{python}:{rest}"] = max(seconds, others.get(f"{python}:{rest}", 0.0))
        return {**times, **others}
    return {**timings, **{key: filled(timings.get(key, {})) for key in ("files", "rows")}}


COLD_SECONDS = 360.0
"""What a task that runs a file adds to its estimate when it runs cold, the test cache's policy off or cold (a
lock, JAX's build or the recorder changed): the compiles and imports no warm run paid. Train 254's cold suite
ran about 470 s a task where its plan estimated about 120 (1,389 tasks in 2,700 s on 242 containers,
2026-10-28)."""
