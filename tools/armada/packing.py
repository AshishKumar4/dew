"""How the plan weighs and packs a file's rows into tasks: their recorded and measured seconds, the cut a
file's rows were timed at, and the placement and policy a task's environment holds. Loaded by
tools/armada/ci.py by its path (`ci._sibling`), which hands itself here as `ci`: the names ci.py's code shares
are read through it, so one replaced there is replaced for every caller."""

import heapq
import re
import subprocess
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from cuts import CutHistory, Imputed

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


class RecordedPlan(NamedTuple):
    """Standing non-site unit weights, cold-time floors, and warm-basis unit weights by file."""

    units: dict[str, list[float]]
    cold_floors: dict[str, float]
    warm_units: dict[str, list[float]]


def recorded_plan(only: Collection[str] | None = None) -> RecordedPlan:
    """Each file's standing non-site tests' recorded unit weights (`own_tests`, `session.units` computed once
    per file) and, for each file with at least one standing cold entry, its cold-time floor (sum of
    `max(warm, cold)` unit weights) and its warm-basis per-unit weights so setup inferred from prior warm or
    mixed fleet cuts is measured on each prior row's actual warm/cold basis before adding cold test weights.
    When `only` is given, unrelated files in the duration record are skipped before reading marks or shared
    setups."""
    parted, warmed, cold = ci.run_keys.parted_record_with_cold()
    recorded: dict[str, list[float]] = {}
    cold_floors: dict[str, float] = {}
    warm_units: dict[str, list[float]] = {}
    for name, tests in parted.items():
        if only is not None and name not in only:
            continue
        if not (own := ci.run_keys.own_tests(name, tests)):
            continue
        nodes = list(own)
        unit_groups = ci.session.units(nodes)
        cold_vals = list(own.values())
        units = [sum((float(cold_vals[index]) for index in group), 0.0) for group in unit_groups]
        recorded[name] = units
        if any(node in cold for node in own):
            cold_floors[name] = sum(units)
            warm_map = warmed[name]
            warm_units[name] = [
                sum((float(warm_map[nodes[index]]) for index in group), 0.0) for group in unit_groups
            ]
    return RecordedPlan(recorded, cold_floors, warm_units)


def recorded_tests() -> dict[str, list[float]]:
    """Each file's tests' times recorded (`own_tests`), one shared setup's one weight (`session.units`)."""
    return recorded_plan().units


class MeasuredWeight(NamedTuple):
    """A file's measured fleet duration paired with its winning source table (`'files'` or `'rows'`),
    cut count, heaviest individual shard duration, and optional complete 1-indexed shard durations."""

    seconds: float
    source: str
    cut: int
    heaviest: float | None = None
    row_shards: Mapping[int, float] | None = None


def measured_weights(
    files: list[str], timings: dict, python: str = ci.PYTHONS[0],
    grouped: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
    histories: Mapping[str, "CutHistory"] | None = None,
) -> dict[str, MeasuredWeight | None]:
    """Each file's seconds on the fleet under `python`, paired with the source table (`'files'` or `'rows'`),
    cut count, heaviest observed shard, and any complete multi-shard row timings from one grouped index (or
    pre-parsed `CutHistory` map): armada's estimate of its whole runs, or its rows' sum at the cut they name
    where the timings hold none (`measured_cut`); None for a file the fleet has not timed whole or at every
    group of a cut, which the plan estimates (`estimated`)."""
    measured: dict[str, MeasuredWeight | None] = {}
    whole_files = timings.get("files", {})
    by_row = None if histories is not None else (
        ci.grouped_rows(timings.get("rows", {})) if grouped is None else grouped
    )
    for name in files:
        source_hist = (
            histories[name] if histories is not None
            else ci.cuts.history((by_row or {}).get((python, name), {}))
        )
        rows = ci.cuts.measured_rows(source_hist)
        row_shards = (
            {index: value for index, value in enumerate(rows, start=1)}
            if rows is not None and len(rows) > 1
            else None
        )
        held = whole_files.get(ci.row(python, name, ""))
        if held is not None:
            measured[name] = MeasuredWeight(held, "files", 1, held, row_shards)
        else:
            measured[name] = (
                None if rows is None else MeasuredWeight(sum(rows), "rows", len(rows), max(rows), row_shards)
            )
    return measured


def measured_cut(timings: dict, python: str, name: str) -> tuple[float, int] | None:
    """What `name` took under `python` at the cut its rows in `timings` name, and that cut's count
    (`cuts.measured_cut`, over its rows by their groups, `grouped_rows`)."""
    return ci.cuts.measured_cut(ci.grouped_rows(timings.get("rows", {})).get((python, name), {}))


def estimated(files: list[str], timings: dict, python: str,
              recorded: Mapping[str, list[float]],
              grouped: Mapping[tuple[str, str], Mapping[str, float]] | None = None,
              histories: Mapping[str, "CutHistory"] | None = None,
              ) -> dict[str, "Imputed"]:
    """For each of `files`, which no run measured whole or at every group of one cut (`weights` gives None),
    an estimate of its seconds under `python`, never taken for a measure: the cut some of whose groups its
    rows in `timings` measured, its other groups imputed (`cuts.imputed_cut`, from its tests' times
    `recorded`), else its tests' times recorded summed. A file of neither is absent, and runs alone."""
    by_row = None if histories is not None else (
        ci.grouped_rows(timings.get("rows", {})) if grouped is None else grouped
    )
    found = {}
    for name in files:
        tests = recorded.get(name, [])
        source_hist = (
            histories[name] if histories is not None
            else ci.cuts.history((by_row or {}).get((python, name), {}))
        )
        if (cut := ci.cuts.imputed_cut(ci.session, source_hist, tests)) is not None:
            found[name] = cut
        elif sum(tests) > 0:
            found[name] = ci.cuts.Imputed(sum(tests), None, 0)
    return found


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
          "kernels/", "stubs/", "licenses/", "images/", ".thresh/", "rust/")
"""Where a changed file is placed by the records (executed.py): a Python file a test ran, a page, a notebook
or a workflow it read (followed.py's `HIDDEN_INPUTS`), a fixture its openers read. A native kernel package's
sources (kernels/), which the environment installs as a built wheel, never as these files, a type stub, a
license, an image and thresh's annotations are placed alike: each is the input of the files whose runs read
it, of none where none does. rust/ is placed by its extension (digests.py's `NATIVE_BUILD`, owned by
tools/rust_inputs.py): Cargo sources and licenses/highs-LICENSE key rows whose runs read `_rime.abi3.so`
(`native_build`), while rust/lean/ is placed without re-keying normal CI rows or rebuilding Cargo. A change
elsewhere is placed by none, and runs the whole suite (`policy`): a workflow change reran every file while no
trains ran with the cache off, 0.75% of rows reused), a change to a kernel package's wrapper ran a train's
whole suite on both Pythons, and a Rust head ran every train holding one cold."""


PLACED_FILES = ("README.md", "CONTRIBUTING.md", "AGENTS.md", "LICENSE", "CHANGELOG.md", "MANIFEST.in",
                ".gitattributes", "constraints.txt", "rust-toolchain.toml")
"""The checkout's own files at its root that tests read as a page is read, and the changelog, which no test
reads (test_changelog_merge writes its own) and most heads add an entry to: placed by none, it turned the
cache off for every train holding such a head, which then ran its whole suite on every round (train 149: 30
task-hours, twice); and constraints.txt, which a run reads only where a test opens it, its effect the locks
it resolves into, which are keyed (2026-12-13)."""


def policy(base: str) -> str:
    """The test cache's policy (DEW_TEST_CACHE) for this checkout's change from `base`: 'off', every file run,
    for a change to a file the records do not place (`PLACED`), which no key covers; 'cold' for a change to
    what every test process runs or reads (`SHARED`, a Python module of it by its code; a lock, the
    environment's files), which every key covers (`shared`), so no row of main's is found and every file runs,
    the plan weighing each task cold, while a train composed again on the same inputs, and the next on them,
    finds the rows the first ran green (train 793's second round reran all 4,113 tasks its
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
    # A shared file whose part every key holds is as it was (`same_shared`: a Python module's code, a lock's
    # shared pins, pyproject.toml's run fields) changes no key of every row: a bump of one package runs its
    # importers alone (2026-12-13).
    changed = [name for name in changed if not (name in whole and ci.same_shared(base, name))]
    if any(not (name.startswith(ci.PLACED) or name in ci.PLACED_FILES)
           for name in changed if name not in whole):
        return "off"
    return "cold" if any(name in whole for name in changed) else "on"


def same_shared(base: str, name: str) -> bool:
    """Whether file `name` holds at commit `base` what every key holds of it in this checkout (digests.py's
    `shared_part`): a file added or removed since does not."""
    before = ci.at_commit(base, name)
    return (before is not None and Path(name).is_file()
            and ci.digests.shared_part(name, before) == ci.digests.shared_part(name, Path(name).read_bytes()))


def at_commit(commit: str, name: str) -> bytes | None:
    """File `name`'s bytes at `commit`, or None where it holds none."""
    found = subprocess.run(["git", "show", f"{commit}:{name}"], capture_output=True, check=False)
    return found.stdout if found.returncode == 0 else None


def borrowed(timings: dict, python: str) -> dict:
    """`timings` with each file's and row's time `python` has none of taken from another Python's
    (the most of theirs), carrying `cold_rows`/`cold_files` provenance separately from the winning donor
    key: secondary Pythons run every file only on the census, and a file weighed by its tests' least
    recorded times instead is dispatched late by armada's longest-first order."""
    def filled(times: dict, cold_key: str) -> tuple[dict, list[str]]:
        cold_source = set(timings.get(cold_key, ()))
        borrowed_cold = set(cold_source)
        others: dict[str, tuple[float, str]] = {}
        # A map task's seconds are its own Python's, under its task's name (`site_task`).
        for name, seconds in times.items():
            if ":" not in name:
                continue
            other, rest = name.split(":", 1)
            target = f"{python}:{rest}"
            if other != python and target not in times:
                prev = others.get(target)
                if prev is None or seconds > prev[0]:
                    others[target] = (seconds, name)
        for target, (_, donor) in others.items():
            if donor in cold_source:
                borrowed_cold.add(target)
        return {**times, **{target: seconds for target, (seconds, _) in others.items()}}, sorted(borrowed_cold)

    files, cold_files = filled(timings.get("files", {}), "cold_files")
    rows, cold_rows = filled(timings.get("rows", {}), "cold_rows")
    updated = {**timings, "files": files, "rows": rows}
    if cold_files:
        updated["cold_files"] = cold_files
    if cold_rows:
        updated["cold_rows"] = cold_rows
    return updated


