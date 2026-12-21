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
    from cuts import CutHistory, Imputed, ShardSample

ci: Any = __spec__.loader_state
"""tools/armada/ci.py's names, read as each is used (`ci._Names`), which ci.py hands as this file's spec's
loader state as it loads it (`ci._sibling`)."""


class RecordedPlan(NamedTuple):
    """Standing non-site unit weights, cold-time floors, warm-basis unit weights, and lazy unit
    membership backing."""

    units: dict[str, list[float]]
    cold_floors: dict[str, float]
    warm_units: dict[str, list[float]]
    own_units: dict[str, tuple[list[str], list[list[int]]]]

    def unit_nodes_for(self, name: str) -> list[frozenset[str]] | None:
        """Materialize per-unit member node sets for `name` only when a historical observation needs them."""
        pair = self.own_units.get(name)
        if pair is None:
            return None
        nodes, unit_groups = pair
        return [frozenset(nodes[index] for index in group) for group in unit_groups]


def recorded_plan(only: Collection[str] | None = None) -> RecordedPlan:
    """Each file's standing non-site tests' recorded unit weights (`own_tests`, `session.units` computed once
    per file), lazy unit-membership indices, and for files with standing cold entries their cold-time floor
    and warm-basis per-unit weights."""
    parted, warmed, cold = ci.run_keys.parted_record_with_cold()
    recorded: dict[str, list[float]] = {}
    cold_floors: dict[str, float] = {}
    warm_units: dict[str, list[float]] = {}
    own_units: dict[str, tuple[list[str], list[list[int]]]] = {}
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
        own_units[name] = (nodes, unit_groups)
        if any(node in cold for node in own):
            cold_floors[name] = sum(units)
            warm_map = warmed[name]
            warm_units[name] = [
                sum((float(warm_map[nodes[index]]) for index in group), 0.0) for group in unit_groups
            ]
    return RecordedPlan(recorded, cold_floors, warm_units, own_units)


def recorded_tests() -> dict[str, list[float]]:
    """Each file's tests' times recorded (`own_tests`), one shared setup's one weight (`session.units`)."""
    return recorded_plan().units


class MeasuredWeight(NamedTuple):
    """A file's measured fleet duration paired with its winning source table (`'files'` or `'rows'`),
    cut count, heaviest individual shard duration, optional complete 1-indexed shard samples, and typed
    whole-file observation (`ShardSample`) when an uncut whole-file timing is present."""

    seconds: float
    source: str
    cut: int
    heaviest: float | None = None
    row_shards: Mapping[int, "ShardSample"] | None = None
    whole: "ShardSample | None" = None


def _grouped_flags(
    raw_keys: object, python: str, wanted: Collection[str] | None = None,
) -> dict[tuple[str, str], set[str]]:
    found: dict[tuple[str, str], set[str]] = {}
    if isinstance(raw_keys, Collection) and not isinstance(raw_keys, (str, bytes)):
        for row_name in raw_keys:
            if isinstance(row_name, str) and ":" in row_name:
                row_py, row_file, row_group = ci.parsed_row(row_name)
                if row_py == python and (wanted is None or row_file in wanted):
                    found.setdefault((row_py, row_file), set()).add(row_group)
    return found


class RowObservations(NamedTuple):
    """Single typed index of `timings['rows']`, `row_members`, `deadline_rows`, `unproven_rows`, and
    `active_deadlines` decoded once into `ShardSample` records under one Python, shared by both
    `cut_histories` (CPU ordinary/cut groups) and `planning.emulated_entries` (emulated GPU rows)."""

    samples: dict[tuple[str, str], dict[str, "ShardSample"]]
    active_by_group: dict[tuple[str, str, str], tuple["ShardSample", ...]]

    def file_samples(self, python: str, file_name: str) -> Mapping[str, "ShardSample"]:
        return self.samples.get((python, file_name), {})

    def row_sample(self, python: str, file_name: str, group: str) -> "ShardSample | None":
        return self.samples.get((python, file_name), {}).get(group)


def row_observations(
    timings: Mapping[str, Any], python: str, files: Collection[str] | None = None,
) -> RowObservations:
    """Decode per-row timings, membership, deadline/unproven flags, and active deadlines once into
    typed `ShardSample` records under `python`, scoped to `files` when supplied."""
    wanted = set(files) if files is not None else None
    if wanted is not None and not wanted:
        return RowObservations({}, {})
    grouped: dict[tuple[str, str], dict[str, float]] = {}
    for row_name, seconds in timings.get("rows", {}).items():
        if ":" in row_name:
            row_py, row_file, row_group = ci.parsed_row(row_name)
            if row_py == python and (wanted is None or row_file in wanted):
                grouped.setdefault((row_py, row_file), {})[row_group] = seconds
    raw_members = timings.get("row_members")
    grouped_members: dict[tuple[str, str], dict[str, list[str]]] = {}
    if isinstance(raw_members, Mapping):
        for row_name, members in raw_members.items():
            if ":" in row_name and isinstance(members, list):
                row_py, row_file, row_group = ci.parsed_row(row_name)
                if row_py == python and (wanted is None or row_file in wanted):
                    grouped_members.setdefault((row_py, row_file), {})[row_group] = [
                        str(m) for m in members
                    ]
    grouped_deadlines = _grouped_flags(timings.get("deadline_rows", ()), python, wanted)
    grouped_unproven = _grouped_flags(timings.get("unproven_rows", ()), python, wanted)
    decoded: dict[tuple[str, str], dict[str, Any]] = {}
    for (row_py, row_file), by_group in grouped.items():
        file_members = grouped_members.get((row_py, row_file), {})
        file_deadlines = grouped_deadlines.get((row_py, row_file), ())
        file_unproven = grouped_unproven.get((row_py, row_file), ())
        decoded[(row_py, row_file)] = {
            group: ci.cuts.ShardSample(
                float(seconds),
                None,
                (
                    frozenset(file_members[group])
                    if group in file_members and file_members[group] and ci.cuts.multi_shard(group)
                    else None
                ),
                group in file_deadlines,
                group in file_unproven,
            )
            for group, seconds in by_group.items()
        }
    raw_active_by_group: dict[tuple[str, str, str], list[Any]] = {}
    if isinstance(raw_active := timings.get("active_deadlines"), Mapping):
        for row_name, entry in raw_active.items():
            if ":" in row_name and isinstance(entry, Mapping):
                row_py, row_file, row_group = ci.parsed_row(row_name)
                if row_py == python and (wanted is None or row_file in wanted):
                    for sub in (entry, entry.get("graded")):
                        if isinstance(sub, Mapping) and "seconds" in sub:
                            raw_m = sub.get("members")
                            mems = (
                                frozenset(str(m) for m in raw_m)
                                if isinstance(raw_m, list) and raw_m and ci.cuts.multi_shard(row_group)
                                else None
                            )
                            raw_active_by_group.setdefault((row_py, row_file, row_group), []).append(
                                ci.cuts.ShardSample(float(sub["seconds"]), None, mems, deadline=True),
                            )
    active_by_group = {key: tuple(vals) for key, vals in raw_active_by_group.items()}
    return RowObservations(decoded, active_by_group)


def cut_histories(
    files: list[str],
    timings: dict,
    python: str,
    *,
    observations: RowObservations | None = None,
) -> dict[str, "CutHistory"]:
    """Build one canonical `CutHistory` per file under `python` from shared typed `RowObservations`,
    filtering `active_deadlines` to ordinary whole-file and numeric cut rows so process variants
    (`@prepare-*`, `@users`) never taint ordinary CPU planning."""
    obs = row_observations(timings, python, files) if observations is None else observations
    grouped_active: dict[tuple[str, str], list[Any]] = {}
    for (row_py, row_file, row_group), samples in obs.active_by_group.items():
        if row_py == python and (row_group == "" or ci.cuts.CUT.fullmatch(row_group)):
            grouped_active.setdefault((row_py, row_file), []).extend(samples)
    return {
        name: ci.cuts.history_from_samples(
            obs.file_samples(python, name),
            grouped_active.get((python, name), ()),
        )
        for name in files
    }


def whole_file_samples(
    files: Collection[str], timings: Mapping[str, Any], python: str,
) -> dict[str, "ShardSample"]:
    """Decode `timings['files']` paired with `deadline_files` and `unproven_files` once per Python plan,
    shared by `measured_weights` and `planning.execution_seconds`."""
    if not files:
        return {}
    whole_files = timings.get("files", {})
    deadline_files = set(timings.get("deadline_files", ()))
    unproven_files = set(timings.get("unproven_files", ()))
    samples: dict[str, ShardSample] = {}
    for name in files:
        file_key = ci.row(python, name, "")
        held = whole_files.get(file_key)
        if held is not None:
            samples[name] = ci.cuts.ShardSample(
                held, None, None, file_key in deadline_files, file_key in unproven_files,
            )
    return samples


def measured_weights(
    files: list[str],
    timings: dict,
    python: str,
    histories: Mapping[str, "CutHistory"],
    *,
    file_samples: Mapping[str, "ShardSample"] | None = None,
) -> dict[str, MeasuredWeight | None]:
    """Each file's seconds on the fleet under `python`, paired with the source table (`'files'` or `'rows'`),
    cut count, heaviest observed shard, any complete multi-shard row samples, and whole-file deadline flag
    from one pre-parsed `CutHistory` index: armada's estimate of its whole runs, or its rows' sum at the cut
    they name where the timings hold none (`measured_cut`); None for a file the fleet has not timed whole or
    at every group of a cut, which the plan estimates (`estimated`)."""
    measured: dict[str, MeasuredWeight | None] = {}
    samples = whole_file_samples(files, timings, python) if file_samples is None else file_samples
    for name in files:
        hist = histories[name]
        row_shards = hist.best_complete()
        rows = ci.cuts.measured_rows(hist)
        whole_sample = samples.get(name)
        if whole_sample is not None:
            measured[name] = MeasuredWeight(
                whole_sample.seconds, "files", 1, whole_sample.seconds, row_shards, whole_sample,
            )
        else:
            measured[name] = (
                None if rows is None else MeasuredWeight(
                    sum(rows), "rows", len(rows), max(rows), row_shards, hist.whole,
                )
            )
    return measured


def measured_cut(timings: dict, python: str, name: str) -> tuple[float, int] | None:
    """What `name` took under `python` at the cut its rows in `timings` name, and that cut's count
    (`cuts.measured_cut`, over its rows by their groups, `grouped_rows`)."""
    return ci.cuts.measured_cut(ci.grouped_rows(timings.get("rows", {})).get((python, name), {}))


def estimated(files: list[str], recorded: Mapping[str, list[float]],
              histories: Mapping[str, "CutHistory"]) -> dict[str, "Imputed"]:
    """For each of `files`, which no run measured whole or at every group of one cut (`measured_weights`
    gives None), an estimate of its seconds from one pre-parsed `CutHistory` index: the cut some of whose
    groups its rows measured, its other groups imputed (`cuts.imputed_cut`, from its tests' times `recorded`),
    else its tests' times recorded summed. A file of neither is absent, and runs alone."""
    found = {}
    for name in files:
        tests = recorded.get(name, [])
        if (cut := ci.cuts.imputed_cut(ci.session, histories[name], tests)) is not None:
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


def _borrowed_mode(timings: Mapping[str, Any], python: str) -> dict:
    """Borrow missing per-Python timings and provenance strictly within one execution mode."""
    def filled(times: dict, cold_key: str) -> tuple[dict, list[str], dict[str, str]]:
        cold_source: set[str] = set(timings.get(cold_key, ()))
        borrowed_cold: set[str] = set(cold_source)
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
        donors: dict[str, str] = {}
        for target, (_, donor) in others.items():
            donors[target] = donor
            if donor in cold_source:
                borrowed_cold.add(target)
        return (
            {**times, **{target: seconds for target, (seconds, _) in others.items()}},
            sorted(borrowed_cold),
            donors,
        )

    files, cold_files, file_donors = filled(timings.get("files", {}), "cold_files")
    rows, cold_rows, row_donors = filled(timings.get("rows", {}), "cold_rows")
    updated = {**timings, "files": files, "rows": rows}
    if cold_files:
        updated["cold_files"] = cold_files
    if cold_rows:
        updated["cold_rows"] = cold_rows
    if isinstance(raw_members := timings.get("row_members"), Mapping) and row_donors:
        borrowed_members = {
            **raw_members,
            **{
                target: raw_members[donor]
                for target, donor in row_donors.items()
                if donor in raw_members and target not in raw_members
            },
        }
        updated["row_members"] = borrowed_members
    for flag_key, donors in (
        ("deadline_rows", row_donors),
        ("unproven_rows", row_donors),
        ("deadline_files", file_donors),
        ("unproven_files", file_donors),
    ):
        if (raw_flags := set(timings.get(flag_key, ()))) and donors:
            updated[flag_key] = sorted(
                raw_flags | {target for target, donor in donors.items() if donor in raw_flags}
            )
    if isinstance(raw_active := timings.get("active_deadlines"), Mapping):
        all_donors = {**file_donors, **row_donors}
        if all_donors:
            updated["active_deadlines"] = {
                **raw_active,
                **{
                    target: raw_active[donor]
                    for target, donor in all_donors.items()
                    if donor in raw_active and target not in raw_active
                },
            }
    return updated


def borrowed(timings: dict, python: str) -> dict:
    """`timings` with each file's and row's time `python` has none of taken from another Python's
    within the same execution mode (CPU and `emulated` borrowed separately so CPU evidence never
    crosses into emulated-GPU planning)."""
    updated = _borrowed_mode(timings, python)
    if isinstance(raw_emulated := timings.get("emulated"), Mapping):
        updated["emulated"] = _borrowed_mode(raw_emulated, python)
    return updated


