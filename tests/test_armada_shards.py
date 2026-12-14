"""A check-1 site run as armada's map and judge by Dew's CI (tools/armada/ci.py `sites`, `site_entries`): its
seeds sharded across map tasks that record their draws, and one judge that pools them, on small test files
written here: the plan, and each task as armada starts it, in the directories armada names it; armada's own
suite carries its runner's half, the judges' wait on their map tasks and their grading."""

import json
import re
import shutil
import sys
from pathlib import Path

import pytest
from armada_support import TASK, cached, graded_exit, interpreter, loaded, task_argv, written

from dew.parity_stages import looks, staged_units

ROOT = Path(__file__).resolve().parents[1]

SITE = """import os
import sys
from pathlib import Path

import pytest


def test_light():
    with Path("runs-light").open("a") as runs:
        runs.write("x")


@pytest.mark.check1_shards(seeds=4, per_task=8)
def test_site():
    # A check-1 site as the gate runs one (tests/reference_error.py): a map task draws its seeds into its
    # records, and the judge pools every map task's, refusing a pool that misses a seed.
    if os.environ.get("DEW_CHECK1_DRAWS"):
        sys.path.insert(0, "src")
        from draws import drawn

        start, stop = (int(part) for part in os.environ["DEW_CHECK1_DRAWS"].split(":"))
        records = Path(os.environ["DEW_CHECK1_RECORDS"])
        records.mkdir(parents=True, exist_ok=True)
        (records / f"site.{start}-{stop}.pkl").write_text(drawn(start, stop))
        with Path("runs-draws").open("a") as runs:
            runs.write("x")
        return
    with Path("runs-judge").open("a") as runs:
        runs.write("x")
    held = sorted(tuple(int(seed) for seed in path.name.split(".")[1].split("-"))
                  for path in Path(os.environ["DEW_CHECK1_POOL"]).rglob("site.*.pkl"))
    assert [start for start, _ in held] == [0, *(stop for _, stop in held[:-1])] and held[-1][1] == 20, held
"""
"""A file of a light test and a site of 4 declared seeds, 8 draws a map task: its maps draw seeds 0 to 20, the
seeds of check 1's two stages, from src/draws.py, which its judge never runs."""

WITNESS = SITE.replace("@pytest.mark.check1_shards(seeds=4, per_task=8)",
                       "@pytest.mark.shards(units=20, per_task=8)")
"""The same file, its site work of 20 units of its own, 8 a map task (`shards`): its maps take units 0 to 20,
given them as a check-1 site's map tasks are given their seeds."""
KINDS = pytest.mark.parametrize("site", [SITE, WITNESS], ids=["check1_shards", "shards"])
"""Each kind of site, the same file."""

RED_SITE = """

@pytest.mark.check1_shards(seeds=2, per_task=5)
def test_red_site():
    assert os.environ.get("DEW_CHECK1_DRAWS") != "2:7", "this map task's draws failed"
"""
"""A second site of the file, of 10 draws, its first stage's 2 a map task and its second's 5, whose first
later map task fails."""

DRAWS = "def drawn(start, stop):\n    return ' '.join(str(seed) for seed in range(start, stop))\n"


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def site_checkout(root: Path, site: str = SITE) -> Path:
    """The site's file, the module its draws run and its durations record (the site 40 s, a whole run's of
    its 4 declared seeds), with the 3.12 environment: where its verdict is written, beside the checkout's
    entries."""
    written(root, {"test_site.py": site})
    (root / "src").mkdir()
    (root / "src/draws.py").write_text(DRAWS)
    (root / "tests/test_durations.json").write_text(json.dumps(
        {"tests/test_site.py::test_light": 1.0, "tests/test_site.py::test_site": 40.0}))
    interpreter(root, "3.12")
    (root / ".verdict").mkdir()
    return root / ".verdict/verdict.json"


def entry_task(ci, monkeypatch, entry: dict, out: Path, artifacts: Path | None = None,
               inputs: Path | None = None, files: Path | None = None) -> int:
    """Plan entry `entry`'s task as armada starts it: .armada.json's command filled from the entry, with the
    directories armada names to every task (ARMADA_ARTIFACTS, ARMADA_INPUTS) here, and the run's small files
    (ARMADA_FILES: the timings its plan read) at `files`, else none; its exit status, 0 where it
    graded its rows: its red exit (.armada.json's task.redExit) exactly where a row it wrote is
    red, which armada reads as its rows (any other exit returned as it is)."""
    for name, path in (("ARMADA_ARTIFACTS", artifacts), ("ARMADA_INPUTS", inputs)):
        # A place of the test's own where it gives none, empty, never the container's default
        # (run_keys' /armada/...), which the train CI's fleet lacks (ledger 15231).
        if path is None:
            path = out.parent / f"{name.lower()}-unnamed"
            path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("ARMADA_FILES", str(files or out.parent / "no-files"))
    monkeypatch.setattr(sys, "argv", task_argv(entry, out))
    code = ci.main()
    if code in (0, TASK["redExit"]):
        assert graded_exit(code, json.loads(out.read_text())["rows"] if out.is_file() else []), code
        return 0
    return code


def planned(ci, target: float = 300.0, timings: dict | None = None) -> dict[str, dict]:
    """The plan's 3.12 entries by their task names, under armada's measures `timings` (none by default)."""
    return {entry["name"]: entry for entry in ci.plan(target, timings or {}) if entry["python"] == "3.12"}


def runs(root: Path) -> list[int]:
    """How many times the light test, a map task's draws and the judge ran."""
    return [len(path.read_text()) if path.exists() else 0
            for path in (root / "runs-light", root / "runs-draws", root / "runs-judge")]


def site_task(ci, test: str = "test_site", span: tuple[int, int] | None = None) -> str:
    """The 3.12 task of tests/test_site.py's site `test`: its judge's, or of `span` its map task's."""
    return ci.site_task("3.12", "tests/test_site.py", test, *([span] if span else []))


def draw_tasks(ci, target: float, timings: dict) -> list[tuple[str, float]]:
    """The 3.12 plan's map tasks under armada's measures `timings`: each one's split and weight."""
    return [(entry["split"], entry["weight"]) for entry in ci.plan(target, timings)
            if entry["python"] == "3.12" and ".draws-" in entry["split"]]


def spans_of(ci, mark, cost, target: float = 120.0, *bounds: float) -> list[tuple[int, int]]:
    """`mark`'s spans cut by `cost` at `target`, its unweighted check's alone, within `bounds` (pace, cap)."""
    return ci.costs.cut_draws(mark, {False: cost, True: None}, target, *bounds)


def drawn(task: tuple[int, int], **record: float | str) -> dict:
    """A map task's record of the units `task` holds: what it says it paid (`costs.Drawn`'s words)."""
    return {"task_start": task[0], "task_stop": task[1], **record}


def row_of(out: Path) -> dict:
    """The one row a task wrote to its verdict `out`."""
    [row] = json.loads(out.read_text())["rows"]
    return row


def failure(row: dict) -> str:
    """The name of the exception a red row's first failure raised."""
    return (row.get("first_failure") or "").partition(":")[0].rpartition(".")[2]


@KINDS
def test_a_plan_given_again_without_the_fleets_entries_and_those_entries_hold_every_row_once(ci, tmp_path,
                                                                                            site):
    """`plan --from PLAN --without KEYS` gives a plan made already again without the entries the train CI's
    fleet takes, by key, looking nothing up: those entries and the narrowed plan hold every entry of the whole
    once, every check-1 site whole on one side; a site taken whole (its judge and every map it reads) leaves
    none of it, and taking part of one is refused, as is an unknown key."""
    site_checkout(tmp_path, site)
    whole = ci.plan(30.0, {})
    plain = [entry for entry in whole if not entry.get("after")
             and entry["name"] not in {name for each in whole for name in each.get("after") or []}]
    taken = frozenset(entry["key"] for entry in plain[::2])
    narrowed = ci.narrowing.narrowed(whole, taken)
    fleet = [entry for entry in whole if entry["key"] in taken]
    assert sorted(entry["key"] for entry in fleet + narrowed) == sorted(entry["key"] for entry in whole)
    assert all(entry in narrowed for entry in whole if entry.get("after"))
    judge = next(entry for entry in whole if entry.get("after"))
    site_keys = frozenset(entry["key"] for entry in whole
                          if entry["name"] == judge["name"] or entry["name"] in judge["after"])
    left = ci.narrowing.narrowed(whole, site_keys)
    assert not {entry["key"] for entry in left} & site_keys and len(left) == len(whole) - len(site_keys)
    for part in (frozenset({judge["key"]}), site_keys - {judge["key"]}, frozenset({"nokey"})):
        with pytest.raises(SystemExit):
            ci.narrowing.narrowed(whole, part)


def test_a_cold_plans_tasks_are_keyed_as_the_same_tasks_under_the_cache_on(ci, tmp_path, monkeypatch):
    """A plan under the cache's 'cold' policy runs each row it keeps none of as 'on' does, so each of its
    tasks is keyed as the same task under 'on' (`keyed`), and packs on what that task used: keyed apart,
    none of a cold plan's 3,133 tasks matched a measured one (main 90109fc1ee5). 'off', which looks nothing
    up, and the census keep keys of their own."""
    site_checkout(tmp_path)

    def keys(policy: str, census: bool = False) -> list[str]:
        monkeypatch.setenv("DEW_TEST_CACHE", policy)
        return sorted(entry["key"] for entry in ci.plan(30.0, {}, census=census))

    on, off = keys("on"), set(keys("off"))
    assert keys("cold") == on
    assert not off & set(on)
    assert not set(keys("on", census=True)) & off


def test_judges_sharing_a_later_map_are_one_site_taken_whole_or_refused_and_another_stays_apart(ci):
    """Two judges reading one later map hold one site between them: narrowing takes it only with both judges
    and every map either reads, refusing any part, while a site of its own stays wholly on the other side."""
    def entry(name: str, after: list[str] | None = None) -> dict:
        return {"name": name, "key": f"key-{name}", **({"after": after} if after else {})}

    whole = [entry("a1"), entry("a2"), entry("shared"), entry("j1", ["a1", "shared"]),
             entry("j2", ["a2", "shared"]), entry("b1"), entry("j3", ["b1"]), entry("plain")]
    site = frozenset(f"key-{name}" for name in ("a1", "a2", "shared", "j1", "j2"))
    left = ci.narrowing.narrowed(whole, site | {"key-plain"})
    assert [each["name"] for each in left] == ["b1", "j3"]
    for part in (site - {"key-j2"}, site - {"key-shared"}, frozenset({"key-j3"})):
        with pytest.raises(SystemExit):
            ci.narrowing.narrowed(whole, part)


@KINDS
def test_a_marked_site_plans_a_map_task_each_per_task_draws_and_a_judge_that_waits_on_them(
        ci, tmp_path, monkeypatch, site):
    """A test marked check1_shards(seeds=4, per_task=8) plans map tasks of at most 8 of the 20 seeds check
    1's two stages draw (seeds 0 to (1 + REDRAW) times 4), its first stage's 4 apart and its second's
    later, run only where its judge's first judgement asks for them (armada's `later`), and one marked
    shards(units=20, per_task=8) of at most 8 of its 20 units, none later, each its test's own group,
    `<test>.draws-<start>-<stop>`, and one judge waiting on them by their names, whose row is the site's,
    `<file>#<test>`; the file's own row sets the site aside, cut without its seconds and, unmeasured,
    weighed by an estimate, its other tests' record (`packing.estimated`). A map task weighs what armada
    measured it at, else its units at the rate of the site's measured map tasks, else the target; the judge,
    its row's pooling as armada measured it, else the target; a cold plan weighs them alike, the fleet's
    measure being of the runs as they ran."""
    site_checkout(tmp_path, site)
    entries = [entry for entry in ci.plan(30.0, {}) if entry["python"] == "3.12"]
    check1 = site is SITE
    spans = [(0, 4), (4, 12), (12, 20)] if check1 else [(0, 8), (8, 16), (16, 20)]
    names = [site_task(ci, span=span) for span in spans]
    assert [(entry["name"], entry["tests"], entry["split"], entry.get("rows"), entry.get("after"),
             entry["weight"], entry.get("later", False)) for entry in entries] == [
        ("3.12-1", "tests/test_site.py", "", ["3.12:tests/test_site.py"], None, 1.0, False),
        *((name, "tests/test_site.py", f"test_site.draws-{start}-{stop}",
           [f"3.12:tests/test_site.py#test_site.draws-{start}-{stop}"], None, 30.0, check1 and start >= 4)
          for name, (start, stop) in zip(names, spans, strict=True)),
        (site_task(ci), "tests/test_site.py", "test_site", None,
         names, 30.0, False)]
    assert all(re.fullmatch(r"[A-Za-z0-9._-]{1,80}", entry["name"]) for entry in entries)
    # Weighed by what armada measured: a map task under its task's name, the judge under its row's, and an
    # unmeasured map task at the measured ones' rate, 7 s a unit, at which two targets hold the declared 8.
    first = spans[0][1] - spans[0][0]
    measured = {names[0]: 7.0 * first, "3.12:tests/test_site.py#test_site": 3.0}
    # A run of the site inline measured past the wall cap's budget keeps it sharded (`inline_entry`).
    task = site_task(ci)
    past = {ci.costs.costed(task, ci.costs.INLINE): ci.session.WALL_CAP}
    weighed = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {"rows": measured, "files": past})}
    assert [weighed[name] for name in names] == [7.0 * (stop - start) for start, stop in spans]
    assert weighed[site_task(ci)] == 3.0
    monkeypatch.setenv("DEW_TEST_CACHE", "off")
    cold = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {}) if entry["python"] == "3.12"}
    assert [cold[name] for name in names] == [30.0] * len(spans)


def test_a_site_past_the_floor_plans_its_later_draws_by_waves_of_its_looks_and_its_last_stop(ci, tmp_path):
    """A site declaring more seeds than check 1's floor (128: looks 64, 128, 256, 384, 512 and 640,
    `parity_stages.looks`) plans its map tasks by waves of its looks (`costs.waves_of`): its first to its
    first look, then each look a wave, the looks past the third later wave's start one wave (`LATER_ROUNDS`),
    each map task's `later` its wave; and where its judge's last run stopped at a look (`check1_stop`), its
    first wave draws to that look, the waves past it each look's. Folding looks never folds past its
    declared seeds: a site of 512 undecided at 128 draws to its declared 512 next, where its two stages drew
    them, not to its last (test_loop's saturated gate drew 2,560 where 512 decided it). A site of the floor
    or fewer plans its two stages, as before (the 16-seed sites of the tests above)."""
    written(tmp_path, {"test_site.py": SITE.replace("@pytest.mark.check1_shards(seeds=4, per_task=8)",
                                                    "@pytest.mark.check1_shards(seeds=128, per_task=64)")})
    mark = ci.sites("tests/test_site.py")["test_site"]
    assert mark.looks == looks(128) == (64, 128, 256, 384, 512, 640)

    assert ci.costs.waves_of(mark) == [(0, 64), (64, 128), (128, 256), (256, 640)]
    assert ci.costs.waves_of(mark, 256) == [(0, 256), (256, 384), (384, 512), (512, 640)]
    assert ci.costs.waves_of(mark, 640) == [(0, 640)]
    wide = ci.costs.Mark(units=staged_units(512), per_task=64, line=2, timed=512, check1=True,
                         looks=looks(512))
    assert ci.costs.waves_of(wide) == [(0, 64), (64, 128), (128, 512), (512, 2560)]
    spans = [(entry["split"], entry.get("later")) for entry in ci.plan(30.0, {})
             if entry["python"] == "3.12" and ".draws-" in entry["split"]]
    assert spans == [("test_site.draws-0-64", None), ("test_site.draws-64-128", 1),
                     ("test_site.draws-128-192", 2), ("test_site.draws-192-256", 2),
                     *((f"test_site.draws-{start}-{start + 64}", 3) for start in range(256, 640, 64))]


def test_a_sites_unmeasured_map_tasks_weigh_its_measured_ones_rate_not_a_record_of_its_judge(ci, tmp_path):
    """Once a site runs as map tasks, the durations record holds no whole run of it: its test's seconds are
    what one of its tasks took, its judge's pooling among them. A map task armada has not measured (a later
    one its judge has not asked for since) weighs its units at the rate of the site's map tasks armada
    measured, which its first stage, run every time, always is; so a later wave's 8-seed tasks of a site
    whose first 4 seeds took 100 s weigh 200 s each, and armada gives the wave containers for what they
    take, never the 2 s judge's seconds over the site's seeds."""
    site_checkout(tmp_path)
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {"tests/test_site.py::test_light": 1.0, "tests/test_site.py::test_site": 2.0}))
    spans = [(0, 4), (4, 12), (12, 20)]
    names = [site_task(ci, span=span) for span in spans]
    weighed = {entry["name"]: entry["weight"] for entry in ci.plan(100.0, {"rows": {names[0]: 100.0}})}
    assert [weighed[name] for name in names] == [100.0, 200.0, 200.0]


def test_a_sites_map_tasks_hold_as_many_units_as_two_targets_hold_at_its_measured_rate(ci, tmp_path):
    """A site's map tasks hold as many units as two of the plan's targets hold at its measured rate
    (`costs.SITE_TARGETS`), more or fewer than its mark declares: every map task pays the site's setup
    again, so cut down to one target, sites declared at 8 to 64 draws a task ran as 640 tasks of one or two
    draws, and a third of the suite's check-1 seconds were their setups (2026-11-12: 56 of 167 task-hours),
    and held to their declared count, train 1598's held a fraction of what fit; and its chain, its longest
    map task then its judge, holds within a train's wall bound (2026-11-14). One whose declared task passes
    two targets is cut finer, each weighed at its rate, its later stage later still (row 4376: a 64-seed
    shard of test_recurrence_template_stability ran 966 s, the train's critical path, where every other
    group took 256 s or less)."""
    site_checkout(tmp_path)
    first = site_task(ci, span=(0, 4))

    def maps(target: float, seconds: float) -> list[tuple[str, float, bool]]:
        return [(entry["split"], entry["weight"], entry.get("later", False))
                for entry in ci.plan(target, {"rows": {first: seconds}})
                if entry["python"] == "3.12" and ".draws-" in entry["split"]]

    declared = ["test_site.draws-0-4", "test_site.draws-4-12", "test_site.draws-12-20"]
    # 4 seeds in 28 s: 7 s a seed, so a task of the declared 8 takes 56 s: past the 30 s target, within two.
    assert [split for split, _, _ in maps(30.0, 28.0)] == declared
    # 4 seeds in 80 s: 20 s a seed, the declared 8 at 160 s past two targets: 3 a task within their 60 s, the
    # first stage's 4 too.
    assert maps(30.0, 80.0) == [
        ("test_site.draws-0-3", 60.0, False), ("test_site.draws-3-4", 20.0, False),
        *((f"test_site.draws-{start}-{min(start + 3, 20)}", 20.0 * (min(start + 3, 20) - start), True)
          for start in range(4, 20, 3))]
    # 4 seeds in 4 s with recorded store-free costs (1 s/seed, store_observed=True): the later stage's 16 fit
    # one task within two targets (60 s), twice the declared 8. With row-only durations (`fitted`,
    # store_observed=False), cold headroom expands past declared 8 to 13 (4..17, 17..20) and merges all 16
    # at 0.5 s/seed (4 seeds in 2 s).
    site = site_task(ci)
    recorded = {"files": {ci.costs.costed(site, "setup"): 0.0, ci.costs.costed(site, "unit"): 1.0}}
    assert [split for split, _ in draw_tasks(ci, 30.0, recorded)] == [
        "test_site.draws-0-4", "test_site.draws-4-20"]
    assert [split for split, _, _ in maps(30.0, 4.0)] == [
        "test_site.draws-0-4", "test_site.draws-4-17", "test_site.draws-17-20"]
    assert [split for split, _, _ in maps(30.0, 2.0)] == ["test_site.draws-0-4", "test_site.draws-4-20"]


def test_no_task_of_a_plan_is_weighed_past_the_wall_caps_budget(ci, tmp_path):
    """No task runs past 15 minutes of wall (`session.WALL_CAP`), so no task's estimate
    passes `WALL_FILL` of it: a site's map task holds no more of its draws than the budget, where two targets
    of draws passed the cap (829caf4ff's cold suite: test_linear_attention's draws 80-120, weighed 828 s, ran
    1,003 s); and light files are packed into as many tasks as hold each within the target, where the fewest
    their seconds fill put one past it (an eleven-file task weighed under 600 s ran 1,320 s)."""
    site_checkout(tmp_path)
    light = {f"3.12:tests/test_{name}.py" for name in "abc"}
    written(tmp_path, {f"test_{name}.py": "def test_it():\n    pass\n" for name in "abc"})
    first = site_task(ci, span=(0, 4))
    # 4 seeds in 400 s, 100 s a seed: two targets of 600 s would hold the later stage's 12 in one task.
    timings = {"rows": {first: 400.0}, "files": dict.fromkeys(light, 60.0)}

    def weights(target: float, rows: set[str] | None = None) -> list[float]:
        """The 3.12 map tasks' weights, or those of the tasks holding one of `rows`."""
        return [entry["weight"] for entry in ci.plan(target, timings) if entry["python"] == "3.12"
                and (".draws-" in entry["split"] if rows is None else set(entry.get("rows", ())) & rows)]

    assert max(weights(600.0)) <= ci.session.WALL_CAP * ci.session.WALL_FILL
    # Three files of 60 s beside the site's own light test (1 s) at a 100 s target: two tasks would hold one
    # of 120 s, so three, none past it.
    packed = weights(100.0, light)
    assert len(packed) == 3 and max(packed) <= 100.0


def heavy_file(root: Path) -> None:
    """A file of twelve tests the record times at 10 s each, with the 3.12 environment."""
    written(root, {"test_heavy.py": "".join(f"def test_{index}():\n    pass\n" for index in range(12))})
    (root / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/test_heavy.py::test_{index}": [10.0, None, 0] for index in range(12)}))
    interpreter(root, "3.12")


def heavy_file_groups(ci, rows: dict[str, float]) -> list[tuple[str, float]]:
    """At a 100 s target, the 3.12 tasks of `heavy_file`'s file, its rows' seconds `rows`: each task's split
    and weight."""
    return [(entry["split"], entry["weight"]) for entry in ci.plan(100.0, {"rows": rows})
            if entry["python"] == "3.12" and entry["tests"] == "tests/test_heavy.py"]


def test_a_file_cut_finer_than_its_measured_seconds_need_is_cut_afresh(ci, tmp_path):
    """A file its rows measured at a cut more than twice as fine as its seconds need is cut afresh into the
    fewest groups the target holds with `KEPT` of it to spare, each its share of those seconds (`cuts.split`):
    every group of the old cut paid its setup again (829caf4ff's cold suite: 3,401 groups ran a median 26 to
    70 s against a 240 s target); a cut within twice what it needs is kept, its groups' compiled programs
    cached under it, never recut to groups at the bare target, which a group's tests run past at the fleet's
    pace (tests/test_step_memory.py's 16 groups of 95 to 297 s recut to 7 of 473 s ran 450 to 1,016 s)."""
    heavy_file(tmp_path)

    def groups(count: int, each: float) -> list[float]:
        rows = {f"3.12:tests/test_heavy.py#{group}/{count}": each for group in range(1, count + 1)}
        return [weight for _, weight in heavy_file_groups(ci, rows)]

    # Twelve groups of 20 s, 240 s in all at a 100 s target: four groups of 60 s.
    assert groups(12, 20.0) == [60.0] * 4
    # Twelve groups of 40 s: within twice the eight its seconds need, kept, never five groups of 96 s.
    assert len(groups(12, 40.0)) == 12
    # Four groups of 60 s: kept.
    assert len(groups(4, 60.0)) == 4


def test_a_file_whose_cut_some_groups_of_measured_is_that_cut_never_one_whole_task(ci, tmp_path):
    """A file whose last cut's groups some went unmeasured (a red, killed or unrun group records nothing) is
    weighed by the groups that ran, the rest imputed at the pace those ran their recorded tests
    (`cuts.imputed_cut`), and keeps that cut, never one whole task at the target, which ran past the
    15-minute cap (train b98ce365249: four whole files of cuts measured 11 of 16, 63 of 80 and 22 of 26)."""
    heavy_file(tmp_path)
    # Three of four groups ran 60 s each, twice their 30 s record: the fourth's 30 s are 60 s at that pace.
    rows = {f"3.12:tests/test_heavy.py#{group}/4": 60.0 for group in range(1, 4)}
    assert heavy_file_groups(ci, rows) == [(f"{group}/4", 60.0) for group in range(1, 5)]


def test_a_file_no_run_measured_is_cut_by_its_record(ci, tmp_path):
    """A file no run of which has a row is weighed by its tests' recorded seconds and cut by them within the
    target, not run whole at the target's weight (train b98ce365249: test_recurrence_forked_gate, recorded
    809 s, ran whole past 1,600 s)."""
    heavy_file(tmp_path)
    assert heavy_file_groups(ci, {}) == [("1/2", 60.0), ("2/2", 60.0)]


def test_a_file_measured_whole_is_cut_at_its_pace_its_excess_no_group_setup(ci, tmp_path):
    """A file one run measured whole at four times its tests' record is cut at that pace within the target:
    one whole run cannot tell its setup from its pace, and charged to each group as setup, its excess weighed
    every group past the target (test_recurrence_forked_gate: one whole run of 1,690 s over a record of
    809 s planned as nine groups of 932 to 996 s)."""
    heavy_file(tmp_path)
    cut = heavy_file_groups(ci, {"3.12:tests/test_heavy.py": 480.0})
    assert [weight for _, weight in cut] == [80.0] * 6


def test_a_sites_map_tasks_are_cut_by_their_setup_and_draws_apart_never_task_seconds_over_units(ci, tmp_path):
    """A map task pays its setup once (its environment, imports and compiles before its first draw) and each
    draw after it, which armada's measures of a site's tasks of two sizes tell apart. A site whose setup
    alone passes the target keeps its declared cut, a finer one paying the setup again for nothing, and an
    unmeasured task weighs its setup and its draws (2026-11-09: a task of one draw and one of two both took
    516 s, and task seconds over units, charging each draw the setup a task pays once, cut such sites a draw
    a task)."""
    site_checkout(tmp_path)

    def maps(measured: dict[tuple[int, int], float]) -> list[tuple[str, float]]:
        """The map tasks where armada measured the site's tasks of `measured`'s spans at its seconds."""
        rows = {site_task(ci, span=span): seconds for span, seconds in measured.items()}
        return draw_tasks(ci, 256.0, {"rows": rows})

    # 400 s of setup and 2 s a draw: 408 s for 4 draws, 416 s for 8; even under row-only cold headroom
    # (400 + 16 * 6 = 496 <= 512), separating setup from draws merges the 16 into one 432 s task.
    assert maps({(0, 4): 408.0, (4, 12): 416.0}) == [
        ("test_site.draws-0-4", 408.0), ("test_site.draws-4-20", 432.0)]
    # 480 s of setup and 2 s a draw: leaves no 3x cold draw headroom past declared 8 for a blind row fit
    # (480 + 16 * 6 = 576 > 512), so row-only stays at 8 while recorded store-free costs merge all 16.
    assert maps({(0, 4): 488.0, (4, 12): 496.0}) == [
        ("test_site.draws-0-4", 488.0), ("test_site.draws-4-12", 496.0), ("test_site.draws-12-20", 496.0)]
    site = site_task(ci)
    recorded = {"files": {ci.costs.costed(site, "setup"): 480.0, ci.costs.costed(site, "unit"): 2.0}}
    assert draw_tasks(ci, 256.0, recorded) == [
        ("test_site.draws-0-4", 488.0), ("test_site.draws-4-20", 512.0)]
    # 600 s of setup, past two targets alone, and 60 s a draw: a finer cut would pay its setup again for
    # nothing, so the declared one stands.
    assert maps({(0, 4): 840.0, (4, 12): 1080.0}) == [
        ("test_site.draws-0-4", 840.0), ("test_site.draws-4-12", 1080.0), ("test_site.draws-12-20", 1080.0)]


def test_a_sites_map_tasks_are_cut_by_what_their_records_say_they_paid_whatever_their_sizes(ci, tmp_path):
    """Each map task records the seconds before its first draw and its draws' (map_judge's
    `record_units`), and its judge times the site's (`site_costs`), which the next plan cuts it by
    (`rate`): tasks of one size, whose seconds alone cannot tell a setup from its draws, are cut by them,
    never by task seconds over units, which charged each draw the setup, cut a site finer, and measured it
    at one size again, run after run (2026-11-11: test_recurrence_mosaic's sites from 4-16 seeds a task to
    1-2, 565 tasks to 1,344)."""
    site_checkout(tmp_path)
    task = site_task(ci)
    first = site_task(ci, span=(0, 4))
    # Each task of 4 seeds took 300 s, 280 s of it before its first draw and 5 s a draw: the later stage's
    # 16 seeds fit one task within two targets, weighed at its setup and draws.
    recorded = {"rows": {first: 300.0},
                "files": {ci.costs.costed(task, "setup"): 280.0, ci.costs.costed(task, "unit"): 5.0}}
    assert draw_tasks(ci, 256.0, recorded) == [
        ("test_site.draws-0-4", 300.0), ("test_site.draws-4-20", 360.0)]


def test_a_site_whose_last_run_drew_warm_is_cut_by_the_slower_of_its_runs_rates(ci):
    """A site's units are priced at the slower of their span's rate, one run's, and the site's unit rate,
    armada's slow side of its retained runs (`Cost.unit_at`): suite 175108Z cut test_algebra_laws'
    backward units 27 to 67 into one task of 674 s by the last run's warm spans (16.6 and 15.3 s a unit),
    which drew them cold at 22.9 s a unit, 949 s, past the 15-minute rule. Cut by its runs' slower rate,
    drawn at those cold rates, no task passes the rule."""
    from costs import Cost, Mark

    planned = Cost(17.27, 19.77, ((0, 28, 23.61), (28, 56, 16.58), (56, 82, 15.33), (82, 106, 24.62),
                                  (106, 120, 19.77)))
    cold = Cost(19.09, 19.77, ((0, 27, 16.59), (27, 67, 22.89), (67, 99, 17.17), (99, 120, 18.49)))
    mark = Mark(units=120, per_task=6, line=1, timed=120)
    spans = spans_of(ci, mark, planned, 480.0, 1.0, 675.0)
    assert all(planned.seconds(start, stop) <= 675.0 for start, stop in spans)
    assert max(cold.seconds(start, stop) for start, stop in spans) <= ci.session.WALL_CAP


def test_a_sites_heavy_units_are_a_task_alone_and_its_light_ones_merge_by_each_spans_own_cost(ci):
    """A site whose units cost unlike is cut by each measured span's own seconds a unit (`costs.timed`'s
    `unit-<start>-<stop>`, `Cost.cut`), its declared per_task a ceiling: a rung walk whose first three places
    took 190 s each and the rest 60 s, past two targets of 120 s with a 10 s setup, draws each heavy place in
    a task alone and three light ones a task, where a cut at the spans' median rate held every task to three
    places, the heavy ones' a 580 s task (row 8611: the mark capped at two a task by hand)."""
    # The heavy places measured alone, the light ones three a task (a cut measured by no task of two units or
    # more is cut at the declared, `Cost.told`).
    timings = {"site.setup": 10.0, "site.unit": 60.0,
               **{f"site.unit-{unit}-{unit + 1}": 190.0 for unit in range(3)},
               **{f"site.unit-{start}-{start + 3}": 60.0 for start in range(3, 18, 3)}}
    cost = ci.costs.recorded("site", timings, weighed=False)
    mark = ci.costs.Mark(units=18, per_task=6, line=1, timed=18)
    spans = spans_of(ci, mark, cost, 120.0)
    assert spans == [(0, 1), (1, 2), (2, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 18)]
    assert max(cost.seconds(start, stop) for start, stop in spans) <= 120.0 * ci.costs.SITE_TARGETS
    # Its median rate alone, as before each span's was kept: every task three places, the first 580 s.
    median = ci.costs.Cost(10.0, 60.0)
    assert spans_of(ci, mark, median, 120.0)[0] == (0, 3)
    # A span measured past the bound draws each of its units alone, never one beside a neighbour's: its rate
    # is its units' mean, and a 60 s unit beside a 190 s one read at 125 s each would join the next span's
    # 60 s unit, the cut swinging between two that both pass the bound.
    swung = ci.costs.recorded("site", {"site.setup": 10.0, "site.unit": 60.0, "site.unit-0-2": 125.0,
                                       "site.unit-2-3": 60.0}, weighed=False)
    assert swung.cut(0, 3, 6, 240.0) == [(0, 1), (1, 2), (2, 3)]
    # A weighed check's spans are its own: the unweighted check's rates are no weighed unit's.
    weighed = ci.costs.recorded("site", {**timings, "site.weighed_unit": 30.0}, weighed=True)
    assert weighed is not None and weighed.spans == ()


def test_a_site_whose_map_tasks_drew_one_unit_each_is_cut_no_finer_than_it_declares(ci):
    """A site no task of two units or more measured keeps its declared cut (`Cost.told`): a task of one unit
    has no later draw, so what its first draw paid once (traces, lowerings, a kernel's certification, past
    JAX's own compile seconds) reads as its unit's, the plan cuts to one unit a task, and a cut of one never
    measures a later draw again (train 1598: test_attention_mosaic's hook site, declared 8 seeds a task, ran
    128 tasks of one, 8.8 of check 1's 38 task-hours; one seed a task took 493 s, eight 515 s). Once its
    tasks of the declared cut measure a later draw, it is cut by that rate again, finer where it is heavy;
    armada's measures of tasks of one unit each tell no rate either, and a cost recorded with no span of its
    own is cut by its rate as it was."""
    def paid(task: tuple[int, int], before: float, draws: float, first: float, compiled: float) -> dict:
        return drawn(task, before=before, draws=draws, first=first, compiled=compiled, weighing=0.0)

    def cut(cost) -> set[int]:
        return {stop - start for start, stop in spans_of(ci, mark, cost, 120.0)}

    mark = ci.costs.Mark(units=128, per_task=8, line=1, timed=128)
    # The hook site's tasks of one seed, 493 s each: 27 s before its draws, a first draw of 466 s of which JAX
    # reported 37 s of backend compiles.
    alone = ci.costs.timed("site", [paid((seed, seed + 1), 27.0, 466.0, 466.0, 37.0) for seed in range(128)],
                           units=128)
    assert cut(ci.costs.recorded("site", alone, weighed=False)) == {8}
    # Its tasks of eight then, 515 s each: 3 s a later seed past the first, its setup alone past two targets.
    eights = ci.costs.timed("site", [paid((seed, seed + 8), 27.0, 488.0, 466.0, 37.0)
                                     for seed in range(0, 128, 8)], units=128)
    assert cut(ci.costs.recorded("site", eights, weighed=False)) == {8}
    # A setup just within two targets: its tasks of eight are past them for their count alone, so they are
    # cut by their rate, three a task, never to units alone, and three a task measured are cut so again.
    edge = ci.costs.timed("site", [paid((seed, seed + 8), 10.0, 244.0, 223.0, 37.0)
                                   for seed in range(0, 128, 8)], units=128)
    assert max(cut(ci.costs.recorded("site", edge, weighed=False))) == 3
    threes = ci.costs.timed("site", [paid((seed, min(seed + 3, 128)), 10.0, 229.0, 223.0, 37.0)
                                     for seed in range(0, 128, 3)], units=128)
    assert max(cut(ci.costs.recorded("site", threes, weighed=False))) == 3
    # A site whose tasks of eight measured 57.5 s a seed past a 10 s setup is cut by that rate, finer than
    # declared: four seeds a task within two targets.
    heavy = ci.costs.timed("site", [paid((seed, seed + 8), 10.0, 460.0, 40.0, 30.0)
                                    for seed in range(0, 128, 8)], units=128)
    assert cut(ci.costs.recorded("site", heavy, weighed=False)) == {4}
    # Armada's measures of tasks of one unit each, and a cost recorded with no span of its own.
    assert cut(ci.costs.fitted([(1, 493.0)] * 16)) == {8}
    assert max(cut(ci.costs.recorded("site", {"site.setup": 10.0, "site.unit": 60.0}, weighed=False))) == 3


def test_a_told_sites_tasks_draw_past_their_declared_count_what_the_slowest_class_fits(ci):
    """A site whose cost is told draws past its mark's declared count as many units as fit two targets on the
    slowest CPU class serving its tasks, `pace` times its measured seconds (`costs.slowest`), and a task of
    its declared count or fewer is cut by its measured seconds alone, as before: a task drawn past the
    declared count lengthens no chain wherever it lands (train 1598 replayed on its tasks' placements: cut
    past it by the common class's seconds alone, chains of 843 to 1,033 s against its 671 s)."""
    mark = ci.costs.Mark(units=64, per_task=4, line=1, timed=64)

    def cut(cost, pace: float) -> list[tuple[int, int]]:
        return spans_of(ci, mark, cost, 120.0, pace)

    light = ci.costs.Cost(10.0, 5.0)
    assert cut(light, 1.0) == [(0, 46), (46, 64)]
    assert cut(light, 2.0) == [(0, 22), (22, 44), (44, 64)]
    most = 120.0 * ci.costs.SITE_TARGETS
    assert all(light.seconds(start, stop) * 2.0 <= most for start, stop in cut(light, 2.0))
    # Its declared 4 at 210 s, past two targets on a class twice as slow but within them by its seconds: cut
    # as declared, never finer for the slower class.
    heavy = ci.costs.Cost(10.0, 50.0)
    assert cut(heavy, 2.0) == ci.costs.evenly(0, 64, 4)


def test_the_slowest_classs_pace_is_read_against_the_class_most_tasks_ran_on_never_a_named_one(ci):
    """Each map task's record names the CPU class it ran on (map_judge's `host`), and its judge times its
    tasks of each count of units on each class (`costs.took_word`): the slowest class's pace is the median of
    its tasks' seconds over the same sites' and counts' on the class that ran the most sites' tasks
    (`costs.slowest`), which the timings say and no name fixes, so a class that comes to run most of them is
    the one the others are read against."""
    def ran(task: tuple[int, int], seconds: float, host: str) -> dict:
        return drawn(task, before=5.0, draws=seconds - 5.0, host=host)

    def timings(common: str, other: str, ratio: float) -> dict[str, float]:
        # Three sites ran tasks of four units on the common class, two of them one on the other too.
        found = {}
        for index, base in enumerate((40.0, 60.0, 90.0)):
            found.update(ci.costs.timed(f"site{index}", [
                ran((0, 4), base, common), ran((4, 8), base, common),
                *([ran((8, 12), base * ratio, other)] if index < 2 else [])], units=12))
        return found

    assert ci.costs.slowest(timings("AuthenticAMD-25-17", "AuthenticAMD-25-1", 2.0)) == 2.0
    # The slower class running most tasks: the faster one reads at half, and no class is slower than it.
    assert ci.costs.slowest(timings("AuthenticAMD-25-1", "AuthenticAMD-25-17", 0.5)) == 1.0
    assert ci.costs.slowest({}) == 1.0


def test_a_site_run_inline_reports_its_seconds_as_the_slowest_class_would_take_them(ci, tmp_path,
                                                                                   monkeypatch):
    """A site's run inline reports its seconds under `costs.INLINE` as the slowest class serving the sites'
    map tasks would take them (`costs.on_slowest`), which the plan holds to its cap: a run on the common class
    reports its seconds at the slowest's pace, one on the slowest class its own, and one on a class no site's
    tasks were timed on as the common class's, so a run on a fast class never clears a site a slower class
    runs past the cap (row 16571)."""
    timings = {}
    for index, base in enumerate((40.0, 60.0)):
        timings.update(ci.costs.timed(f"site{index}", [
            drawn((0, 4), before=5.0, draws=base - 5.0, host="fast"),
            drawn((4, 8), before=5.0, draws=2 * base - 5.0, host="slow")], units=8))
    files = tmp_path / "files"
    files.mkdir()
    (files / "timings.json").write_text(json.dumps({"files": timings}))
    monkeypatch.setenv("ARMADA_FILES", str(files))
    site = ci.invocation.SITE.fullmatch("test_site.inline")
    task = ci.run_keys.site_task("3.12", "tests/test_x.py", "test_site")
    for host, reported in (("fast", 400.0), ("slow", 200.0), ("unseen", 400.0)):
        monkeypatch.setattr(ci.run_keys, "cpu_class", lambda host=host: host)
        said = ci.running.judging("3.12", "tests/test_x.py", site, "row", 200.0)
        assert said["timings"][ci.costs.costed(task, ci.costs.INLINE)] == reported, host


def test_a_heavy_site_cut_to_units_alone_keeps_its_told_rate_and_its_cut(ci):
    """A heavy site whose tasks of its declared count measured each unit past two targets beside the setup
    is cut to units alone; their records, each of one unit, tell no rate (`Cost.told`), so its judge reports
    the rate the timings its plan read held (`costs.kept_told`) and the next plan cuts it to units alone
    again, where it drew the declared count once more, a task past two targets, swinging between the two
    (row 15204: four declared units of 150 s past a 10 s setup). A site no earlier run told a rate of keeps
    its declared cut."""
    def paid(task: tuple[int, int], draws: float) -> dict:
        return drawn(task, before=10.0, draws=draws, first=150.0, compiled=0.0, weighing=0.0)

    mark = ci.costs.Mark(units=4, per_task=4, line=1, timed=4)

    def cut(timings: dict[str, float]) -> list[tuple[int, int]]:
        cost = ci.costs.recorded("site", timings, weighed=False)
        return spans_of(ci, mark, cost, 120.0)

    declared = ci.costs.timed("site", [paid((0, 4), 600.0)], units=4)
    assert cut(declared) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    alone = ci.costs.timed("site", [paid((unit, unit + 1), 150.0) for unit in range(4)], units=4)
    assert cut(ci.costs.kept_told("site", alone, declared)) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert cut(ci.costs.kept_told("site", alone, {})) == [(0, 4)]


def test_a_site_whose_draws_read_the_algebras_store_draws_past_its_declared_count_only_by_its_cold_rate(ci):
    """A site whose draws read the algebra's stored derivations (map_judge's `stored_hits` and
    `stored_misses`) expands past its mark's declared count conservatively before a cold run measures its
    cold rate (`Cost.cold_untold`: reserving `COLD_SETUP_SHARE` of the budget for setup plus
    `COLD_UNIT_FACTOR` times its warm draw seconds), then cuts by its measured cold rate (`Cost.cold`):
    train 1633 cut test_algebra_laws' forward units 0 to 50 into one task by its last run's warm 13 s a
    unit, 671 s, and drew them cold at 28 to 32 s under a change that keyed the store afresh, 1,594 CPU-s.
    Told cold once, the rate is kept through the warm runs after it (`costs.kept_cold`); a site whose draws
    read no stored derivation is cut by its rate as before."""
    def timed(draws: float, hits: int, misses: int) -> dict[str, float]:
        return ci.costs.timed("site", [drawn((start, start + 3), before=7.4, draws=draws, stored_hits=hits,
                                             stored_misses=misses) for start in range(0, 60, 3)], units=60)

    mark = ci.costs.Mark(units=60, per_task=3, line=1, timed=60)

    def cut(timings: dict[str, float]) -> list[tuple[int, int]]:
        cost = ci.costs.recorded("site", timings, weighed=False)
        return spans_of(ci, mark, cost, 480.0, 1.0, 675.0)

    # Its tasks of three drawn warm, every lookup read from the store: 13.3 s a unit.
    # Conservative cold expansion (225 s setup floor + 3x warm draws <= 675 s) cuts 11 units a task instead
    # of 20 tasks of 3, staying well under 675 s even at train 1633's 32 s cold rate (7.4 + 11 * 32 = 359 s),
    # while `inline_seconds` still waits for observed cold telemetry.
    warm = timed(40.0, 120, 0)
    warm_cost = ci.costs.recorded("site", warm, weighed=False)
    assert warm_cost is not None and warm_cost.cold_untold
    assert cut(warm) == [(0, 11), (11, 22), (22, 33), (33, 44), (44, 55), (55, 60)]
    assert ci.costs.inline_seconds(mark, {False: warm_cost, True: None}, 5.0) is None
    # The same rate where the draws read no stored derivation: train 1633's cut, as before.
    assert cut(timed(40.0, 0, 0)) == [(0, 50), (50, 60)]
    # Drawn cold, most lookups derived afresh (a task beside it on the node wrote some it read): cut by that
    # rate, past the declared count, 23 units a task at 28 s each within the budget's 675 s.
    cold = timed(84.0, 10, 110)
    assert cut(cold) == [(0, 23), (23, 46), (46, 60)]
    # A warm run after it keeps the cold rate its plan's timings held, and is cut as the cold run was.
    assert cut(ci.costs.kept_cold("site", warm, cold)) == [(0, 23), (23, 46), (46, 60)]
    # A fallback fit over row durations alone never observed store telemetry (`store_observed=False`),
    # so it expands past `declared` only under the same conservative cold bound while cutting finer when slow.
    warm_fit = ci.costs.fitted([(10, 134.0)] * 6)
    assert warm_fit is not None and warm_fit.cold_untold
    warm_spans = spans_of(ci, mark, warm_fit, 480.0, 1.0, 675.0)
    assert warm_spans == [(0, 11), (11, 22), (22, 33), (33, 44), (44, 55), (55, 60)]
    slow_fit = ci.costs.fitted([(10, 3500.0)] * 6)
    assert slow_fit is not None
    slow_spans = spans_of(ci, mark, slow_fit, 480.0, 1.0, 675.0)
    assert max(b - a for a, b in slow_spans) == 1


def test_cold_untold_sites_expand_past_small_declared_cuts_with_cold_setup_and_draw_headroom(ci):
    """A `cold_untold` site with small declared `per_task` expands past `declared` without repeating cold
    setup across tiny tasks, while reserving `COLD_SETUP_SHARE` of the budget for unmeasured cold setup
    (critical when a single-size row fit sets `setup=0`) and `COLD_UNIT_FACTOR` on warm draw seconds."""
    # Heavy cold setup + mid warm draw (mosaic fp32 forward: draws-0-51=494s, draws-51-64=117s, declared=4;
    # real cold setup ~286s, cold draw ~22.7s). Both multi-size and single-size row fits stay under 675s cold.
    mosaic_mark = ci.costs.Mark(units=64, per_task=4, line=1, timed=64)
    mosaic_two = ci.costs.fitted([(51, 494.0), (13, 117.0)])
    mosaic_one = ci.costs.fitted([(64, 611.0)])
    assert mosaic_two is not None and mosaic_two.cold_untold
    assert mosaic_one is not None and mosaic_one.cold_untold and mosaic_one.setup == 0.0
    two_spans = spans_of(ci, mosaic_mark, mosaic_two, 480.0, 1.0, 675.0)
    one_spans = spans_of(ci, mosaic_mark, mosaic_one, 480.0, 1.0, 675.0)
    assert two_spans == [(0, 15), (15, 30), (30, 45), (45, 60), (60, 64)]
    assert one_spans == [(0, 15), (15, 30), (30, 45), (45, 60), (60, 64)]
    mosaic_cold = ci.costs.Cost(setup=286.0, unit=22.7)
    assert all(mosaic_cold.seconds(a, b) < 675.0 for a, b in two_spans)
    assert all(mosaic_cold.seconds(a, b) < 675.0 for a, b in one_spans)

    # Heavy setup + cheap draw (recurrence chunk: setup=108s, unit=3.3s, declared=4, 64 draws): merges into 2.
    chunk_mark = ci.costs.Mark(units=64, per_task=4, line=1, timed=64)
    chunk_cost = ci.costs.Cost(setup=108.0, unit=3.3, lookups=1.0, cold=None)
    assert chunk_cost.cold_untold
    chunk_spans = spans_of(ci, chunk_mark, chunk_cost, 480.0, 1.0, 675.0)
    assert chunk_spans == [(0, 45), (45, 64)]
    chunk_cold = ci.costs.Cost(setup=108.0, unit=3.3 * 2.4)
    assert all(chunk_cold.seconds(a, b) < 675.0 for a, b in chunk_spans)

    # Small setup + cheap draw (selective 48-token: setup=32s, unit=3.1s, declared=2, 8 draws): one task.
    sel_mark = ci.costs.Mark(units=8, per_task=2, line=1, timed=8)
    sel_cost = ci.costs.Cost(setup=32.0, unit=3.1, lookups=1.0, cold=None)
    assert spans_of(ci, sel_mark, sel_cost, 480.0, 1.0, 675.0) == [(0, 8)]

    # Heavy cold setup hidden under a single-size row fit (loop decoding-coda: ~210s cold setup, fast draws)
    # and mid-size setup (mixers packed row: setup=31.1s, unit=6.1s, declared=8): both expand past declared
    # while keeping every task under 675s at measured cold setup + 2.4x draw rate.
    loop_mark = ci.costs.Mark(units=64, per_task=8, line=1, timed=64)
    loop_fit = ci.costs.fitted([(16, 215.0)])
    assert loop_fit is not None and loop_fit.cold_untold and loop_fit.setup == 0.0
    loop_spans = spans_of(ci, loop_mark, loop_fit, 480.0, 1.0, 675.0)
    assert len(loop_spans) < len(ci.costs.evenly(0, 64, 8))
    loop_cold = ci.costs.Cost(setup=210.0, unit=0.5 * 2.4)
    assert all(loop_cold.seconds(a, b) < 675.0 for a, b in loop_spans)

    mixers_mark = ci.costs.Mark(units=64, per_task=8, line=1, timed=64)
    mixers_cost = ci.costs.Cost(setup=31.1, unit=6.1, lookups=1.0, cold=None)
    mixers_spans = spans_of(ci, mixers_mark, mixers_cost, 480.0, 1.0, 675.0)
    assert mixers_spans == [(0, 24), (24, 48), (48, 64)]
    mixers_cold = ci.costs.Cost(setup=71.0, unit=6.1 * 2.4)
    assert all(mixers_cold.seconds(a, b) < 675.0 for a, b in mixers_spans)

    # Slow serving CPU class (`pace=2.0`) scales both setup and cold draws on a `cold_untold` site,
    # clamping back to `declared` when `pace * setup` already exceeds the ceiling.
    paced_spans = spans_of(ci, mixers_mark, mixers_cost, 480.0, 2.0, 675.0)
    assert paced_spans == [(0, 12), (12, 24), (24, 36), (36, 48), (48, 60), (60, 64)]
    heavy_setup = ci.costs.Cost(setup=400.0, unit=1.0, lookups=1.0, cold=None)
    assert spans_of(ci, mixers_mark, heavy_setup, 480.0, 2.0, 675.0) == ci.costs.evenly(0, 64, 8)


def test_a_sites_cost_counts_what_its_draws_paid_once_with_its_setup(ci):
    """A site's arms compile at their first call, inside its first draw: a map task's record says that
    draw's seconds, the backend compiles JAX reported within it and its weighed check's weighing, and the
    site's cost counts what the draws paid once with the task's setup, a unit's seconds being a later
    draw's (`costs.timed`). Read as draws, a task of 2 units with a 300 s compile cost 155 s a unit, the
    plan cut it to the fewest units a task, and each finer task paid the compile again (row 5492). A task of
    one unit has no later draw, and tells its draw from JAX's own compile seconds; one whose compiles are
    reported at its whole draw tells nothing, and keeps its draw's seconds as its unit, never none."""
    found = ci.costs.timed("task", [
        # Five units: a first draw of 300 s and four later of 10 s each.
        drawn((0, 5), before=60.0, draws=340.0, first=300.0, compiled=280.0, weighing=0.0),
        # One unit: its 310 s draw held 300 s of compiles.
        drawn((5, 6), before=60.0, draws=310.0, first=310.0, compiled=300.0, weighing=0.0),
        # A weighed task of four units: 30 s of weighing, a first draw of 40 s and three later of 10 s.
        drawn((20, 24), before=50.0, draws=100.0, first=40.0, compiled=25.0, weighing=30.0)], units=20)
    # Its weighed check's setup its own: 50 s before its draws and what they paid once, 30 s more than a
    # later draw's 10 s and its 30 s of weighing.
    assert found == {"task.setup": 355.0, "task.weighed_setup": 110.0, "task.unit": 10.0,
                     "task.weighed_unit": 10.0, "task.unit-0-5": 10.0, "task.unit-5-6": 10.0,
                     "task.weighed_unit-20-24": 10.0}
    weighed = ci.costs.recorded("task", found, weighed=True)
    assert (weighed.setup, ci.costs.recorded("task", found, weighed=False).setup) == (110.0, 355.0)
    # Timed before a weighed check's setup was its own, it costs the site's.
    earlier = {"task.setup": 355.0, "task.weighed_unit": 10.0}
    assert ci.costs.recorded("task", earlier, weighed=True).setup == 355.0
    first_alone = drawn((0, 1), before=60.0, draws=310.0, first=310.0, compiled=310.0, weighing=0.0)
    alone = ci.costs.timed("task", [first_alone], units=20)
    assert alone == {"task.setup": 60.0, "task.unit": 310.0, "task.unit-0-1": 310.0}


def test_a_map_tasks_record_says_its_first_draw_and_the_compiles_within_it(monkeypatch, tmp_path):
    """A check-1 site run as a map task (tests/reference_error.py) writes, beside its draws, its first
    draw's seconds and the backend compiles JAX reported within it: its arms, compiled here by their first
    call, are compiled in that draw and no later one, so the site's cost from the record
    (`costs.timed`, as CI's judge reads it) charges a unit less than the draws' seconds over its units. It
    writes each arm's seconds too, over its draws and over its first (`arms`, `arms_first`: the float64
    truth, Dew's arm, the reference and its further ones), within its draws', which one train measures
    before any arm is reused across trains."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from check1_wire import DRAWS, RECORDS
    from reference_error import assert_as_exact
    from tool_support import load

    def draw(seed):
        rng = np.random.default_rng([0x5492, seed])
        return rng.standard_normal((4, 16)).astype(np.float32), rng.standard_normal(16).astype(np.float32)

    monkeypatch.setenv(DRAWS, "0:8")
    monkeypatch.setenv(RECORDS, str(tmp_path))
    assert_as_exact(jax.jit(lambda x, w: jnp.tanh(x) @ w), jax.jit(lambda x, w: jnp.dot(jnp.tanh(x), w)),
                    draw, "a site compiled in its first draw", seeds=8)
    (record,) = (json.loads(path.read_text()) for path in tmp_path.rglob("*.seconds.json"))
    assert 0 < record["compiled"] <= record["first"] <= record["draws"]
    assert set(record["arms"]) == set(record["arms_first"]) >= {"truth", "dew", "reference"}
    assert sum(record["arms"].values()) <= record["draws"]
    assert all(0 < record["arms_first"][arm] <= record["arms"][arm] for arm in record["arms"])
    costs = load("costs", "tools/armada")
    found = costs.timed("task", [costs.Drawn(**{word: record[word] for word in costs.Drawn.__annotations__
                                                if word in record})], units=8)
    assert found["task.unit"] < record["draws"] / 8


def test_a_followed_rounding_sites_record_charges_dews_run_and_each_decision_sets_truth(monkeypatch,
                                                                                          tmp_path):
    """At a site of followed roundings (`assert_as_exact`'s `followed`) a draw runs Dew's arm first, the truth
    of its decisions, then the reference and the truth of the reference's own: a map task's record charges
    Dew's run to Dew's arm and each decision set's truth to the truth (row 15203: Dew's run was charged to
    the truth, Dew's arm none, and the reference's truth to no arm). Each arm and each truth here, run as
    given, waits a known time, so each arm's seconds hold at least what its runs waited."""
    import time

    import numpy as np
    from arm_forms import as_given
    from check1_wire import DRAWS, RECORDS
    from reference_error import Followed, Rounded, assert_as_exact

    waits = {"dew": 0.01, "reference": 0.01, "truth": 0.05}

    def rounding(values):
        return np.asarray(values, np.float32).astype(np.float16).astype(np.float32)

    def arm(name: str):
        def run(x):
            time.sleep(waits[name])
            judged = {"output": 2 * rounding(x), "rounded": np.asarray(x, np.float32)}
            return Rounded(judged, {"q": rounding(x)})
        return as_given(run)

    def truth(decisions, x):
        time.sleep(waits["truth"])
        return {"output": 2 * np.asarray(decisions["q"], np.float64), "rounded": np.asarray(x, np.float64)}

    def draw(seed):
        return (np.random.default_rng([0x15203, seed]).standard_normal(64).astype(np.float32),)

    monkeypatch.setenv(DRAWS, "0:8")
    monkeypatch.setenv(RECORDS, str(tmp_path))
    assert_as_exact(arm("dew"), arm("reference"), draw, "a followed site's arms timed", seeds=8,
                    followed=Followed(as_given(truth), lambda judged: {"q": rounding(judged["rounded"])}))
    (record,) = (json.loads(path.read_text()) for path in tmp_path.rglob("*.seconds.json"))
    assert record["arms"]["dew"] >= 8 * waits["dew"]
    assert record["arms"]["reference"] >= 8 * waits["reference"]
    assert record["arms"]["truth"] >= 2 * 8 * waits["truth"]
    assert sum(record["arms"].values()) <= record["draws"]


GENERATED = """import pytest
CHECK1_SHARDS = {"test_form[heavy-one]": {"seeds": 128, "per_task": 16}}


def cells():
    held = {form: CHECK1_SHARDS.get(f"test_form[{form}]") for form in ("heavy-one", "light")}
    return [pytest.param(form, id=form, marks=[pytest.mark.check1_shards(**counts)] if counts else [])
            for form, counts in held.items()]


@pytest.mark.parametrize("form", cells())
def test_form(form):
    pass
"""
"""A test whose parameters are generated, one marked from the module's CHECK1_SHARDS literal (row 6444)."""


def test_a_generated_cell_is_a_site_its_files_check1_shards_literal_declares(ci, tmp_path):
    """A generated parameter marked in code from the file's module-level `CHECK1_SHARDS` literal is a site of
    its own, its counts the literal's, its line the literal's; an entry of an id the plan cannot name (a
    space) or of counts but seeds and per_task refuses the file (the per-shard cells, row
    6444)."""
    written(tmp_path, {"test_site.py": GENERATED})
    assert ci.sites("tests/test_site.py") == {
        "test_form[heavy-one]": ci.costs.Mark(units=staged_units(128), per_task=16, line=2, timed=128,
                                              check1=True, looks=looks(128))}
    judges = [entry for entry in ci.plan(30.0, {}) if entry["python"] == "3.12" and "after" in entry]
    assert [entry["split"] for entry in judges] == ["test_form[heavy-one]"]
    for entry in ('"test_form[heavy one]": {"seeds": 128, "per_task": 16}',
                  '"test_form[heavy-one]": {"seeds": 128, "per_task": 16, "units": 4}',
                  '"test_form[heavy-one]": {"seeds": 0, "per_task": 16}',
                  '**{"test_form[heavy-one]": {"seeds": 128, "per_task": 16}}'):
        written(tmp_path, {"test_site.py": GENERATED.replace(
            '"test_form[heavy-one]": {"seeds": 128, "per_task": 16}', entry)})
        with pytest.raises(SystemExit):
            ci.plan(30.0, {})


def test_a_mark_built_from_counts_of_its_own_beside_the_literal_refuses_its_file(ci, tmp_path):
    """A `check1_shards(**...)` mark whose counts are not drawn from the file's `CHECK1_SHARDS` refuses the
    file: CI's selection sets every marked test aside, and no site would plan it (row 6595: an empty dict
    beside `**{"seeds": 128, "per_task": 16}` left test_unplanned unrun, its body never judged)."""
    written(tmp_path, {"test_site.py": "import pytest\nCHECK1_SHARDS = {}\n\n\n"
                                       "@pytest.mark.check1_shards(**{'seeds': 128, 'per_task': 16})\n"
                                       "def test_unplanned():\n    assert False\n"})
    with pytest.raises(SystemExit):
        ci.plan(30.0, {})


def test_a_map_task_draws_into_the_artifacts_armada_names_it_and_exits_1_where_its_draws_fail(
        ci, tmp_path, monkeypatch):
    """A map task draws its seeds into the artifacts directory armada names it (ARMADA_ARTIFACTS); one whose
    draws fail writes its red row and exits 1, which armada reads as a map task that did not pass."""
    out = site_checkout(tmp_path, SITE + RED_SITE)
    entries = planned(ci)
    first = entries[site_task(ci, span=(0, 4))]
    assert entry_task(ci, monkeypatch, first, out, artifacts=tmp_path / ".verdict/first") == 0
    red = entries[site_task(ci, "test_red_site", (2, 7))]
    assert entry_task(ci, monkeypatch, red, out, artifacts=tmp_path / ".verdict/red") == 1
    row = row_of(out)
    assert (row["name"], row["exitCode"], row["kind"]) == (
        "3.12:tests/test_site.py#test_red_site.draws-2-7", 1, "nodes")


PRODUCT = f"""import sys
from pathlib import Path

sys.path.insert(0, {str(ROOT / "tests")!r})
import numpy as np
import pytest
from reference_error import as_given, assert_as_exact


def draw(seed):
    rng = np.random.default_rng([2641, seed])
    return (rng.standard_normal((16, 64)).astype(np.float32),
            rng.standard_normal((64, 8)).astype(np.float32))


def exact(x, w):
    return np.matmul(np.asarray(x, np.float64), np.asarray(w, np.float64))


def rounded(x, w):
    return exact(x, w).astype(np.float32)
"""
"""A file's check-1 product: its draws, the float64 truth and the float32 rounding its sites' arms read."""



def test_a_judge_judges_its_map_tasks_pooled_draws_from_its_inputs_and_refuses_a_pool_short_of_them(
        ci, tmp_path, monkeypatch):
    """Check 1 itself (tests/reference_error.py), as a task runs it: a product on par, marked to draw its 80
    seeds 40 a map task, plans two map tasks, each drawing its seeds into its artifacts and judging nothing,
    and a judge that pools whatever its inputs hold (ARMADA_INPUTS) and passes, the site's row green and
    timing, beside its pooling (under its row's name and its own word, `costs.JUDGED`), what its map tasks'
    records say they paid before their first draw and each unit they drew (`site_costs`), which the next plan
    cuts the site by (`rate`); the file's own row runs the
    rest of the file alone. A judge whose inputs miss a map task's seeds is refused (the gate's
    PoolRefused), never judged."""
    out = site_checkout(tmp_path, PRODUCT + """

def test_light():
    with Path("runs-light").open("a") as runs:
        runs.write("x")


@pytest.mark.check1_shards(seeds=16, per_task=64)
def test_site():
    assert_as_exact(as_given(rounded), as_given(rounded), draw, "a product sharded across map tasks",
                    seeds=16, truth_fn=as_given(exact))
""")
    entries = planned(ci)
    judge = entries[site_task(ci)]
    inputs = tmp_path / ".verdict/inputs"
    assert entry_task(ci, monkeypatch, entries["3.12-1"], out) == 0
    own = row_of(out)
    row = _judge_pool(ci, monkeypatch, out, judge, [entries[name] for name in judge["after"]], inputs=inputs)
    assert [(found["name"], found["exitCode"], sorted(found["tests"])) for found in (own, row)] == [
        ("3.12:tests/test_site.py", 0, ["tests/test_site.py::test_light"]),
        ("3.12:tests/test_site.py#test_site", 0, ["tests/test_site.py::test_site"])]
    task = site_task(ci)
    costs = {key: seconds for key, seconds in row["timings"].items() if key != row["name"]}
    spans = [entries[name]["split"].rpartition(".draws-")[2].split("-") for name in judge["after"]]
    from map_judge import HOST

    words = {"setup", "unit", ci.costs.JUDGED,
             *(ci.costs.span_word(int(start), int(stop), weighed=False) for start, stop in spans),
             *(ci.costs.took_word(int(stop) - int(start), HOST.cpu_class(), weighed=False)
               for start, stop in spans)}
    assert sorted(costs) == sorted(ci.costs.costed(task, word) for word in words)
    assert all(seconds > 0 for seconds in costs.values()), costs
    # The judge says the class its pooled draws were drawn on, here this host's, never its own as such.
    assert row["draw_classes"] == [ci.run_keys.cpu_class()]
    shutil.rmtree(inputs / "job/0")
    row = _judge_pool(ci, monkeypatch, out, judge, [], inputs=inputs)
    assert (row["name"], row["exitCode"]) == ("3.12:tests/test_site.py#test_site", 1)
    assert failure(row) == "PoolRefused"


def _judge_pool(ci, monkeypatch, out: Path, judge: dict, drawn: list[dict], *,
                inputs: Path, judge_artifacts: Path | None = None, start_index: int = 0) -> dict:
    """Run `drawn` map tasks into `inputs/job/<index>` from `start_index`, run `judge`, and return its row."""
    for index, entry in enumerate(drawn, start=start_index):
        assert entry_task(ci, monkeypatch, entry, out, artifacts=inputs / "job" / str(index)) == 0
    assert entry_task(ci, monkeypatch, judge, out, artifacts=judge_artifacts, inputs=inputs) == 0
    return row_of(out)


GATED = PRODUCT + """

def halved(x, w):
    return np.matmul(x.astype(np.float16).astype(np.float32),
                     w.astype(np.float16).astype(np.float32)).astype(np.float32)


@pytest.mark.check1_shards(seeds=16, per_task=64)
def test_on_par():
    assert_as_exact(as_given(rounded), as_given(rounded), draw, "a product on par", seeds=16,
                    truth_fn=as_given(exact))


@pytest.mark.check1_shards(seeds=16, per_task=64)
def test_halved():
    assert_as_exact(as_given(halved), as_given(rounded), draw, "a halved product", seeds=16,
                    truth_fn=as_given(exact))
"""
"""Two check-1 sites of 16 seeds, each a map task of 40: a product on par, which its first stage decides,
and a halved one, which its first stage finds something in, so its judge asks for its second stage and then
fails it."""


UNDECIDED = """


def mixed(x, w):
    # Rounded once and its error scaled 0.8 or 2.4 times by the draw: about PARITY pooled, and spread.
    reference = rounded(x, w)
    scale = 1.4 if int(abs(float(np.asarray(x, np.float64).sum())) * 1e3) % 2 else -0.2
    return (reference + scale * (reference - exact(x, w))).astype(np.float32)


@pytest.mark.check1_shards(seeds=8, per_task=40)
def test_undecided():
    assert_as_exact(as_given(mixed), as_given(rounded), draw, "a mixed product", seeds=8,
                    truth_fn=as_given(exact))
"""
"""`GATED`'s file's third site: a product rounded once to float32 (its error the same on every host), its
arm's error that reference's 0.8 or 2.4 times as each draw's inputs choose, about PARITY pooled and spread
across its 8 seeds and its second stage's 40, which check 1 leaves undecided (Inconclusive)."""


INLINE_SITE = SITE.replace(
    '''    with Path("runs-judge").open("a") as runs:''',
    '''    if not os.environ.get("DEW_CHECK1_POOL"):
        # Inline: every seed of both stages drawn here, and judged here.
        sys.path.insert(0, "src")
        from draws import drawn

        assert drawn(0, 20).split() == [str(seed) for seed in range(20)]
        with Path("runs-inline").open("a") as runs:
            runs.write("x")
        return
    with Path("runs-judge").open("a") as runs:''')
"""`SITE` whose test, run with neither draws handed it nor a pool to judge, draws every seed itself."""


def inline_timings(ci, test: str = "test_site", unit: float = 1.0, judged: float | None = 1.0,
                   told: bool = True, **more: float) -> dict:
    """Armada's file timings of `test`'s site as its judge reported its map tasks: a setup of 10 s, `unit`
    seconds a unit (told by a task of two units or more where `told`, else by one of one unit alone), its own
    pooling `judged` where given, and `more` of the site's words."""
    task = site_task(ci, test)
    files = {ci.costs.costed(task, "setup"): 10.0, ci.costs.costed(task, "unit"): unit,
             **({} if told else {ci.costs.costed(task, ci.costs.span_word(0, 1, weighed=False)): unit}),
             **({} if judged is None else {ci.costs.costed(task, ci.costs.JUDGED): judged}),
             **{ci.costs.costed(task, word): seconds for word, seconds in more.items()}}
    return {"files": files}


def site_tasks(ci, timings: dict) -> list[dict]:
    """The 3.12 plan's entries of tests/test_site.py's site under `timings`, its file's own row aside."""
    return [entry for entry in ci.plan(30.0, timings) if entry["python"] == "3.12"
            and entry["split"].startswith("test_site")]


def test_a_check1_site_whose_whole_run_fits_a_task_runs_inline_under_its_own_row(ci, tmp_path, monkeypatch):
    """A check-1 site whose every stage, at its measured setup and unit and its judge's own pooling, fits the
    wall cap's budget on the slowest class (`costs.inline_seconds`) is one task (`<test>.inline`), with no map
    task and no judge: its row the site's, `file#test`, exactly; its use keyed apart from its judge's, its map
    tasks' and a kept lookup of its row (`keyed`); and the site's timings its task does not observe kept for
    it (`keep`). Its task draws and judges every seed in one process, given neither draws nor a pool, and
    times its run under its own word (`costs.INLINE`), never its row's name, beside the judge's own seconds
    where its plan read them only under that name, seeded once (`costs.seeded_judgement`); the file's own row
    leaves the site to it."""
    out = site_checkout(tmp_path, INLINE_SITE)
    task = site_task(ci)
    row_name = "3.12:tests/test_site.py#test_site"
    # A judge from before its own word timed its pooling under its row's name alone.
    timings = {**inline_timings(ci, judged=None), "rows": {row_name: 4.0}}
    [inline] = site_tasks(ci, timings)
    assert (inline["name"], inline["split"], inline["rows"], inline["weight"], inline.get("after")) == (
        f"{task}-inline", "test_site.inline", [row_name], 34.0, None)
    assert inline["keep"] == [ci.costs.costed(task, "setup"), ci.costs.costed(task, "unit")]
    sharded = site_tasks(ci, {})
    kept = {"name": "kept", "tests": "tests/test_site.py#test_site@class:key", "split": "",
            "rows": inline["rows"], "cache": "on", "census": "0"}
    keys = [entry["key"] for entry in ci.keyed([kept, *sharded])]
    assert inline["key"] not in keys and len(sharded) == 4
    files = tmp_path / ".verdict/files"
    files.mkdir()
    (files / "timings.json").write_text(json.dumps(timings))
    assert entry_task(ci, monkeypatch, inline, out, files=files) == 0
    row = row_of(out)
    assert (row["name"], row["exitCode"], row["inline"]) == (row_name, 0, True)
    judged = ci.costs.costed(task, ci.costs.JUDGED)
    assert sorted(row["timings"]) == [ci.costs.costed(task, ci.costs.INLINE), judged]
    assert row["timings"][judged] == 4.0
    own = next(entry for entry in ci.plan(30.0, timings) if entry["name"] == "3.12-1")
    assert entry_task(ci, monkeypatch, own, out) == 0
    row = row_of(out)
    assert row["name"] == "3.12:tests/test_site.py"
    assert runs(tmp_path) == [1, 0, 0] and (tmp_path / "runs-inline").read_text() == "x"


@pytest.mark.parametrize("case", ["heavy", "untold", "unjudged", "long", "slow-inline", "shards"])
def test_a_site_whose_whole_run_may_not_fit_a_task_keeps_its_map_tasks_and_judge(ci, tmp_path, case):
    """A site keeps its map tasks and judge where its whole run inline is not known to fit: its file's tests
    peak past a medium container (`session.heavy_files`); a rate it needs untold (a task of one unit); its
    judge's pooling unmeasured; its slow side past the budget; a run of it inline measured past the budget,
    which bars it whatever its estimate (and never qualifies it, its first stage maybe all it drew); or a
    `shards` test's units of its own work, which one process might hold all at once."""
    site_checkout(tmp_path, WITNESS if case == "shards" else SITE)
    if case == "heavy":
        (tmp_path / "tests/test_durations.json").write_text(json.dumps(
            {"tests/test_site.py::test_light": [1.0, None, 0],
             "tests/test_site.py::test_site": [40.0, None, ci.session.LARGE_FROM + 1]}))
    timings = inline_timings(ci, told=case != "untold", judged=None if case == "unjudged" else 1.0,
                             unit=100.0 if case == "long" else 1.0,
                             **({ci.costs.INLINE: 700.0} if case == "slow-inline" else {}))
    entries = site_tasks(ci, timings)
    assert not any(entry.get("inline") for entry in entries)
    [judge] = [entry for entry in entries if entry.get("after")]
    # A judge keeps all of its site's recorded timings (scalars, measured spans, pace, judged, and any inline
    # veto) across runs with no new judge timings so `recorded()` preserves `told`, `cold_untold`, and vetoes.
    task = site_task(ci)
    assert judge.get("keep") == ci.planning.kept_words(task, timings["files"])
    retained = {"files": {word: timings["files"][word] for word in judge["keep"]}}
    if case == "untold":
        rec = ci.costs.recorded(task, retained["files"], weighed=False)
        assert rec is not None and not rec.told
    assert not any(entry.get("inline") for entry in site_tasks(ci, retained))


def test_a_check1_site_run_inline_judges_as_its_map_tasks_and_judge_do(ci, tmp_path, monkeypatch):
    """Check 1 itself (tests/reference_error.py) run inline and as map tasks and a judge over every seed, on
    the same draws, with the same verdict and the same finding: a product on par passes at its first stage;
    a halved one, which its first stage finds something in, draws its second stage inline as its later map
    tasks do and fails it; and a product whose error is about PARITY the reference's, spread by draw
    (`UNDECIDED`), is left undecided (Inconclusive) either way, all on one host's draws. The inline task's
    verdict stands under a supervisor whose own environment names draws, records, a pool, an ask and a
    stages log (`running.site_child`): inherited, a draw would have made it a map task's run, which
    passes."""
    out = site_checkout(tmp_path, GATED + UNDECIDED)
    sharded = planned(ci)
    wire = ci.check1_wire()
    expected_failures = {"test_on_par": "", "test_halved": "GateFailure", "test_undecided": "Inconclusive"}
    for test, expected in expected_failures.items():
        judge = sharded[site_task(ci, test)]
        inputs = tmp_path / f".verdict/inputs-{test}"
        maps = judge["after"][:1] if test == "test_on_par" else judge["after"]
        pooled = _judge_pool(ci, monkeypatch, out, judge, [sharded[name] for name in maps], inputs=inputs)
        [inline] = [entry for entry in ci.plan(30.0, inline_timings(ci, test)) if entry.get("inline")]
        poisoned = {wire.DRAWS: "0:4", wire.RECORDS: str(tmp_path / "records"), wire.POOL: str(inputs),
                    wire.LATER: str(tmp_path / "later.json"), wire.STAGES: str(tmp_path / "stages.jsonl")}
        for environment in (({}, poisoned) if test == "test_on_par" else (poisoned,)):
            with monkeypatch.context() as inherited:
                for name, value in environment.items():
                    inherited.setenv(name, value)
                assert entry_task(ci, monkeypatch, inline, out) == 0
            row = row_of(out)
            assert (row["name"], row["exitCode"], row.get("first_failure")) == (
                pooled["name"], pooled["exitCode"], pooled.get("first_failure"))
        assert failure(pooled) == expected


def test_a_site_whose_last_judgement_needed_its_later_draws_draws_them_in_the_first_wave(
        ci, tmp_path, monkeypatch, cache_worker):
    """Check 1 as armada runs a site with the test cache on, each task recording its row on its class: a
    judge over its first stage alone passes where that stage passes, asking nothing, and where it finds
    something writes its ask (LATER, `ask_later`: seeds 16 to 80) and is red asking for more (armada's
    `more`), the judge over every seed then judging as one that drew them all (GateFailure). A
    judge's row names the look its judgement stopped at (`check1_stop`, its stages log's), one that asked for
    its later map tasks none until it judged them all, and the next plan of its file, its inputs changed,
    draws its first wave to that look (`stopped_sites`), the halved site's every seed beside its first
    stage's, the judge then asking for nothing; a site its first look decided keeps its later ones later. The
    halved site's judge is red, its record keyed by nothing, and the plan reads it all the same."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, GATED)

    def maps(entries: dict[str, dict], test: str) -> list[dict]:
        return [entries[name] for name in entries[site_task(ci, test)]["after"]]

    def waves(entries: dict[str, dict], test: str) -> list[bool]:
        return [bool(entry.get("later")) for entry in maps(entries, test)]

    entries = planned(ci)
    assert waves(entries, "test_on_par") == waves(entries, "test_halved") == [False, True]
    on_par_judge = entries[site_task(ci, "test_on_par")]
    first = _judge_pool(ci, monkeypatch, out, on_par_judge, maps(entries, "test_on_par")[:1],
                        inputs=tmp_path / ".verdict/inputs-first-test_on_par",
                        judge_artifacts=tmp_path / ".verdict/judge-first-test_on_par")
    assert (first["exitCode"], first.get("more"), first.get(ci.STOPPED)) == (0, None, 16)
    halved_judge = entries[site_task(ci, "test_halved")]
    halved = maps(entries, "test_halved")
    halved_inputs = tmp_path / ".verdict/inputs-first-test_halved"
    halved_dir = tmp_path / ".verdict/judge-first-test_halved"
    asked = _judge_pool(ci, monkeypatch, out, halved_judge, halved[:1],
                        inputs=halved_inputs, judge_artifacts=halved_dir)
    assert (asked["exitCode"], asked.get("more"), asked.get(ci.STOPPED)) == (1, True, None)
    assert failure(asked) == "LaterUnits"
    ask = json.loads((halved_dir / "check1-later.json").read_text())
    assert (ask["from"], ask["to"]) == (16, 80)
    whole = _judge_pool(ci, monkeypatch, out, halved_judge, halved[1:],
                        inputs=halved_inputs, judge_artifacts=halved_dir, start_index=1)
    assert (whole["exitCode"], whole.get("more"), whole.get(ci.STOPPED)) == (1, None, staged_units(16))
    assert failure(whole) == "GateFailure"
    # The file changed, so both sites run again: the halved site's later draws are in the first wave.
    source = tmp_path / "tests/test_site.py"
    source.write_text(source.read_text() + "\nCHANGED = 1\n")
    again = planned(ci)
    assert waves(again, "test_on_par") == [False, True] and not any(waves(again, "test_halved"))
    # Its judge over them all asks for nothing, and judges as the one that asked did.
    again_judge = again[site_task(ci, "test_halved")]
    eager = _judge_pool(ci, monkeypatch, out, again_judge, maps(again, "test_halved"),
                        inputs=tmp_path / ".verdict/inputs-again-test_halved",
                        judge_artifacts=tmp_path / ".verdict/judge-again-test_halved")
    assert (eager["exitCode"], eager.get("more"), eager.get(ci.STOPPED)) == (1, None, staged_units(16))
    assert eager["first_failure"].partition(":")[0] == whole["first_failure"].partition(":")[0]


CELLED = GATED.split("\n\n@pytest.mark.check1_shards")[0] + """


@pytest.mark.check1_shards(seeds=16, per_task=64)
@pytest.mark.parametrize("arm", [rounded, halved], ids=["par", "matmul+halved.2"])
def test_cells(arm):
    assert_as_exact(as_given(arm), as_given(rounded), draw, "a product", seeds=16, truth_fn=as_given(exact))
"""
"""One check-1 site of two cells, 16 seeds a map task of 40: a product on par, which its first stage
decides, and a halved one, whose judge asks for its second stage and then fails it, its id a case name's
(`+`, `.`)."""

SLOW = "matmul+halved.2"
"""`CELLED`'s halved cell's id."""


def test_a_cell_its_judge_stopped_past_its_sites_other_cells_draws_to_its_own_look_alone(
        ci, tmp_path, monkeypatch, cache_worker):
    """Check 1 as armada runs a site of two cells with the test cache on: its judge's row names the look each
    cell stopped at (`check1_cell_stops`: the cell on par its first, the halved one its last), and the next
    plan of its file draws the site whole to the first, the halved cell's later seeds drawn in the first
    wave by that cell alone over the site's own later spans, its records saying so and pricing no draw of
    the whole site; its judge over them asks for nothing and judges as the one that asked did. Its test's
    cells stopping apart drew all of them to the latest (test_attention_mosaic's hook site: twelve cells to
    640 for one, the rest deciding at 64)."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, CELLED)
    name, judge = "tests/test_site.py", site_task(ci, "test_cells")

    def judged(drawn: list[dict], entries: dict[str, dict], run: str) -> dict:
        inputs = tmp_path / f".verdict/inputs-{run}-{len(drawn)}"
        return _judge_pool(ci, monkeypatch, out, entries[judge], drawn, inputs=inputs,
                           judge_artifacts=tmp_path / f".verdict/judge-{run}")

    entries = planned(ci)
    maps = [entries[each] for each in entries[judge]["after"]]
    whole = judged(maps, entries, "first")
    assert (whole["exitCode"], whole.get(ci.STOPPED), whole.get(ci.CELL_STOPS)) == (
        1, staged_units(16), {"par": 16, SLOW: staged_units(16)})
    source = tmp_path / "tests/test_site.py"
    source.write_text(source.read_text() + "\nCHANGED = 1\n")
    again = planned(ci)
    drawn = [again[each] for each in again[judge]["after"]]
    assert [(entry["split"], entry.get("later")) for entry in drawn] == [
        ("test_cells.draws-0-16", None), ("test_cells.draws-16-80", 1),
        (f"test_cells[{SLOW}].draws-16-80", None)]
    first = [entry for entry in drawn if not entry.get("later")]
    eager = judged(first, again, "again")
    assert (eager["exitCode"], eager.get("more"), eager.get(ci.CELL_STOPS)) == (
        1, None, {"par": 16, SLOW: staged_units(16)})
    assert eager["first_failure"].partition(":")[0] == whole["first_failure"].partition(":")[0]
    alone = [json.loads(path.read_text()) for path in
             (tmp_path / ".verdict/inputs-again-2/job/1").rglob("*.seconds.json")]
    assert alone
    assert {(record["cell"], f"[{SLOW}]" in record["site"]) for record in alone} == {(SLOW, True)}
    monkeypatch.setenv("ARMADA_INPUTS", str(tmp_path / ".verdict/inputs-again-2"))
    assert {record["task_start"] for record in ci.run_keys.site_records("3.12", name, "test_cells")} == {0}
    # The halved cell renamed since its judge stopped it: the plan still names it off that row, and its task
    # selects the site's test whole, skips every cell it holds and draws nothing, where pytest found no node
    # of the name and the task failed (row 15550).
    source.write_text(source.read_text().replace(f'ids=["par", "{SLOW}"]', 'ids=["par", "matmul+half.2"]'))
    renamed = planned(ci)
    [stale, *_] = [renamed[each] for each in renamed[judge]["after"] if f"[{SLOW}]" in renamed[each]["split"]]
    drew = tmp_path / ".verdict/stale"
    assert entry_task(ci, monkeypatch, stale, out, artifacts=drew) == 0
    assert not list(drew.rglob("*.pkl"))


def cached_checkout(ci, tmp_path: Path, monkeypatch, cache_worker, site: str) -> Path:
    """Site `site`'s checkout (`site_checkout`) with the test cache on at the Worker standing in, its tasks
    pinned to one CPU class and the plan reading with its read token, as CI runs it: where its verdict is
    written."""
    out = site_checkout(tmp_path, site)
    url, _, _ = cache_worker
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    cached(monkeypatch, url)
    monkeypatch.setenv("DEW_XLA_CACHE_READ_TOKEN", "token")
    config = json.loads((ROOT / ".armada.json").read_text())
    config["task"]["cpu"] = {"vendor": "GenuineIntel", "family": 6, "model": 143}
    (tmp_path / ".armada.json").write_text(json.dumps(config))
    return out


def run_cached(ci, tmp_path: Path, monkeypatch, cache_worker, site: str, later: bool, target: float = 300.0,
               timings: dict | None = None) -> None:
    """Site `site`'s run as armada runs it with the test cache on, each task recording its rows: its map
    tasks, its later ones too where `later` (its judge's first stage asked for them), then its judge over
    those, and the file's own row, as the plan for `target` under armada's measures `timings` cuts them."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, site)
    entries = list(planned(ci, target, timings).values())
    [judge] = [entry for entry in entries if "after" in entry]
    inputs = tmp_path / ".verdict/inputs"
    drawn = [entry for name in judge["after"] for entry in entries
             if entry["name"] == name and (later or not entry.get("later", False))]
    for index, entry in enumerate(drawn):
        assert entry_task(ci, monkeypatch, entry, out, artifacts=inputs / "job" / str(index)) == 0
    for entry in entries:
        if not entry["split"] or entry is judge:
            assert entry_task(ci, monkeypatch, entry, out, inputs=inputs) == 0


def test_a_site_whose_verdict_ran_green_on_these_inputs_is_kept_whole_and_judged_only_beside_its_maps(
        ci, tmp_path, monkeypatch, cache_worker):
    """A check-1 site whose judge ran green on exactly these inputs, every map task's among them, is kept
    whole: the plan reads its verdict where it was found and plans no draw and no judge, its kept task reading
    it without running either. A module only its draws ran, changed, plans its maps and judge again; a kept
    verdict its task does not find is said stale and never judged there, without the maps it pools; and a
    judge run with its maps never takes an earlier green for a verdict its current maps do not hold."""
    first = site_task(ci, span=(0, 4))
    run_cached(ci, tmp_path, monkeypatch, cache_worker, SITE, later=True, target=30,
               timings={"rows": {first: 35.0}})
    assert runs(tmp_path) == [1, 4, 1]
    entries = list(planned(ci).values())
    kept = {key for entry in entries for key in ci.kept_of(entry["tests"].split())[1]}
    assert kept == {("tests/test_site.py", ""), ("tests/test_site.py", "test_site")}
    assert not [entry for entry in entries if entry.get("after") or ".draws-" in entry["split"]]
    out = tmp_path / ".verdict/verdict.json"
    [site] = [entry for entry in entries if "#test_site@" in entry["tests"]]
    assert entry_task(ci, monkeypatch, site, out) == 0
    assert row_of(out)["exitCode"] == 0 and runs(tmp_path) == [1, 4, 1]
    # A module its draws alone ran, changed after its plan kept it: its kept task finds no green on
    # these inputs, says it stale and judges nothing without the maps it pools.
    (tmp_path / "src/draws.py").write_text(DRAWS.replace("' '", "','"))
    assert entry_task(ci, monkeypatch, site, out) == 0
    stale = row_of(out)
    assert (stale["exitCode"], stale["kind"], stale["failed"], stale["tests"]) == (1, ci.STALE, [], {})
    assert runs(tmp_path) == [1, 4, 1]
    # Planned again: the site's maps and judge, the file's own row kept.
    entries = list(planned(ci).values())
    kept = {key for entry in entries for key in ci.kept_of(entry["tests"].split())[1]}
    assert kept == {("tests/test_site.py", "")}
    judge, = [entry for entry in entries if entry.get("after")]
    maps = {entry["name"] for entry in entries if ".draws-" in entry["split"]}
    assert maps and set(judge["after"]) == maps
    # That judge, run over no maps' draws, is red: an earlier green never stands in for its current maps.
    empty = tmp_path / ".verdict/empty"
    empty.mkdir()
    assert entry_task(ci, monkeypatch, judge, out, inputs=empty) == 0
    failed = row_of(out)
    assert failed["exitCode"] != 0 and not failed.get("cached")


FLAKY = SITE.replace('.split(":"))\n',
                     '.split(":"))\n        assert not os.environ.get("SITE_FLAKES"), "a flaky draw"\n')
"""The same file, its draws failing where SITE_FLAKES is set, on the same inputs: a flaky draw."""


def kept_rows(ci) -> set[tuple[str, str]]:
    """The rows the 3.12 plan keeps, each its file and group (`kept_of`)."""
    return {key for entry in planned(ci).values() for key in ci.kept_of(entry["tests"].split())[1]}


def other_class(ci, tmp_path: Path, monkeypatch) -> None:
    """The site checkout's tasks pinned to its Intel class and an AMD one, this host the AMD one: a judge's
    green kept under the Intel class looked up beside it."""
    config = json.loads((tmp_path / ".armada.json").read_text())
    config["task"]["cpu"] = [config["task"]["cpu"], {"vendor": "AuthenticAMD", "family": 25, "model": 1}]
    (tmp_path / ".armada.json").write_text(json.dumps(config))
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "AuthenticAMD-25-1")


def test_a_red_map_task_revokes_its_sites_green_on_every_class_so_the_next_plan_draws_and_judges_it_again(
        ci, tmp_path, monkeypatch, cache_worker):
    """A check-1 site kept whole on its green verdict, then one of its map tasks red on those same inputs (a
    flaky draw, in a run with the cache off) on another class than the green's: its judge, its draws failing,
    never runs to say so, so the map task's red revokes the site's verdict on every class a lookup reads, a
    read of its epoch the Worker drops once notwithstanding, and the next plan draws and judges the site
    again. A revocation the Worker takes nowhere fails its task, never taken for one that stands."""
    first = site_task(ci, span=(0, 4))
    run_cached(ci, tmp_path, monkeypatch, cache_worker, FLAKY, later=True, target=30,
               timings={"rows": {first: 35.0}})

    assert ("tests/test_site.py", "test_site") in kept_rows(ci)
    other_class(ci, tmp_path, monkeypatch)
    assert ("tests/test_site.py", "test_site") in kept_rows(ci)
    read, dropped = ci.run_keys.records.epoch, []

    def dropping(python: str, row_name: str, *rest, **named):
        if row_name.endswith("#test_site") and not dropped:
            dropped.append(row_name)
            raise ci.run_keys.Unread("dropped")
        return read(python, row_name, *rest, **named)

    monkeypatch.setenv("DEW_TEST_CACHE", "off")
    [draw, *_] = [entry for entry in planned(ci).values() if ".draws-" in entry["split"]]
    monkeypatch.setattr(ci.run_keys.records, "epoch", dropping)
    monkeypatch.setenv("SITE_FLAKES", "1")
    out = tmp_path / ".verdict/flaky.json"
    entry_task(ci, monkeypatch, draw, out, artifacts=tmp_path / ".verdict/flaky")
    assert row_of(out)["exitCode"] != 0 and dropped
    monkeypatch.setattr(ci.run_keys.records, "epoch", read)
    monkeypatch.delenv("SITE_FLAKES")
    monkeypatch.delenv("DEW_TEST_CACHE")
    assert kept_rows(ci) == {("tests/test_site.py", "")}
    assert [entry for entry in planned(ci).values() if ".draws-" in entry["split"]]
    monkeypatch.setenv("SITE_FLAKES", "1")
    monkeypatch.setattr(ci.run_keys.records, "begun", lambda *args, **named: ci.run_keys.UNREAD)
    with pytest.raises(ci.run_keys.Unread):
        entry_task(ci, monkeypatch, draw, out, artifacts=tmp_path / ".verdict/unrevoked")


def test_a_sites_judge_red_on_another_class_revokes_its_green_on_every_class(ci, tmp_path, monkeypatch,
                                                                             cache_worker):
    """A check-1 site kept whole on its judge's green on one class, then its judge red on another, its maps
    green (a cache-off run whose pooled verdict failed): the judge's red revokes the site's verdict on every
    class a lookup reads, not its own alone, and the next plan draws and judges the site again."""
    first = site_task(ci, span=(0, 4))
    run_cached(ci, tmp_path, monkeypatch, cache_worker, SITE, later=True, target=30,
               timings={"rows": {first: 35.0}})

    other_class(ci, tmp_path, monkeypatch)
    assert ("tests/test_site.py", "test_site") in kept_rows(ci)
    monkeypatch.setenv("DEW_TEST_CACHE", "off")
    [judge] = [entry for entry in planned(ci).values() if entry.get("after")]
    empty = tmp_path / ".verdict/empty"
    empty.mkdir()
    out = tmp_path / ".verdict/judged.json"
    entry_task(ci, monkeypatch, judge, out, inputs=empty)
    assert row_of(out)["exitCode"] != 0 and not row_of(out).get("more")
    monkeypatch.delenv("DEW_TEST_CACHE")
    assert kept_rows(ci) == {("tests/test_site.py", "")}


def test_a_sites_inline_red_on_another_class_revokes_its_pooled_green_on_every_class(
        ci, tmp_path, monkeypatch, cache_worker):
    """A check-1 site kept whole on its judge's pooled green on one class, then run inline on another and red
    there (a later plan's timing moving it inline): the inline red is the site's final verdict, revoking its
    green on every class a lookup reads, so the next plan draws and judges it again."""
    first = site_task(ci, span=(0, 4))
    run_cached(ci, tmp_path, monkeypatch, cache_worker, SITE, later=True, target=30,
               timings={"rows": {first: 35.0}})
    other_class(ci, tmp_path, monkeypatch)
    assert ("tests/test_site.py", "test_site") in kept_rows(ci)
    judge = ci.row("3.12", "tests/test_site.py", "test_site")
    red = {"name": judge, "exitCode": 1, "inline": True}
    revoked = ci.run_keys.revokers_of("3.12", red, "AuthenticAMD-25-1", "began", ci.pinned_classes(),
                                      ci.shared("3.12"), "token")
    assert sorted(revoked) == ["AuthenticAMD-25-1", "GenuineIntel-6-143"]
    assert ci.run_keys.UNREAD not in revoked.values()
    assert kept_rows(ci) == {("tests/test_site.py", "")}


def test_a_sites_green_isolated_by_class_is_kept_only_where_its_draws_ran_on_that_class(
        ci, tmp_path, monkeypatch, cache_worker):
    """Where verdicts are isolated by host class (DEW_CPU_CLASSES), a check-1 site's green, kept under its
    judge's class, is kept only where every draw it pooled ran on that class (`draw_classes`): one pooling
    another class's draws, or naming none, is a miss; unisolated, it stands as it is."""
    _, stored, _ = cache_worker
    first = site_task(ci, span=(0, 4))
    run_cached(ci, tmp_path, monkeypatch, cache_worker, SITE, later=True, target=30,
               timings={"rows": {first: 35.0}})
    judge = ci.row("3.12", "tests/test_site.py", "test_site")

    def drawn(classes: list[str] | None, inline: bool = False) -> None:
        for key, body in list(stored.items()):
            try:
                record = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(record, dict) and isinstance(record.get("row"), dict) and record["row"].get(
                    "name") == judge:
                row = {word: value for word, value in record["row"].items()
                       if word not in ("draw_classes", "inline")}
                said = {**({"draw_classes": classes} if classes else {}),
                        **({"inline": True} if inline else {})}
                stored[key] = json.dumps({**record, "row": {**row, **said}}).encode()

    drawn(None)
    assert ("tests/test_site.py", "test_site") in kept_rows(ci)
    monkeypatch.setenv("DEW_CPU_CLASSES", "GenuineIntel-6-143")
    assert ("tests/test_site.py", "test_site") not in kept_rows(ci)
    drawn(["AuthenticAMD-25-1"])
    assert ("tests/test_site.py", "test_site") not in kept_rows(ci)
    drawn(["GenuineIntel-6-143"])
    assert ("tests/test_site.py", "test_site") in kept_rows(ci)
    # A site run inline drew on its own host: its green, naming no draws' classes, stands isolated.
    drawn(None, inline=True)
    assert ("tests/test_site.py", "test_site") in kept_rows(ci)


def test_a_sites_judge_keys_every_draw_its_pool_holds_a_cells_drawn_alone_among_them(
        ci, tmp_path, monkeypatch):
    """A check-1 site's judge keys on what each map task whose draws its pool holds ran, those of a cell drawn
    alone among them (`cell_entries`) and of each attempt again: a module only that cell's draws ran is among
    its inputs, so a change to it misses the site's green. A draw its pool holds whose own map task's inputs
    are not beside it (a cell's only map task's lost, the site's later wave's though its draws before end at
    a look, or an attempt's though another's of that span are there), or a map task's inputs unknown, keys
    none."""
    site_checkout(tmp_path, CELLED)
    name, drawn = "tests/test_site.py", tmp_path / ".verdict/drawn"

    def draw(where: Path, group: str, cell: str | None, depends: list[str]) -> None:
        """A map task's run of `group` (its `cell` drawn alone) whose artifacts are `where`: its inputs, and
        the record its draws are written beside (map_judge's `record_units`), which the judge pools."""
        monkeypatch.setenv("ARMADA_ARTIFACTS", str(where))
        ci.run_keys.site_inputs("3.12", ci.row("3.12", name, group), depends)
        start, stop = (int(end) for end in group.rpartition(".draws-")[2].split("-"))
        record = {"site": f"3.12::{name}::test_cells[{cell or 'par'}]::a product", "task_start": start,
                  "task_stop": stop, **({"cell": cell} if cell else {})}
        (where / f"{group}.seconds.json").write_text(json.dumps(record))

    draw(drawn, "test_cells.draws-0-16", None, ["src/draws.py"])
    draw(drawn, "test_cells.draws-16-80", None, ["src/later.py"])
    draw(drawn, f"test_cells[{SLOW}].draws-16-80", SLOW, ["src/halved.py"])
    monkeypatch.setenv("ARMADA_INPUTS", str(drawn))
    judge = ci.row("3.12", name, "test_cells")
    assert ci.run_keys.site_inputs("3.12", judge, [name]) == sorted(
        [name, "src/draws.py", "src/later.py", "src/halved.py"])
    cell = f"{ci.run_keys.cell_task('3.12', name, 'test_cells', SLOW)}-draws-16-80"
    for lost in (cell, site_task(ci, "test_cells", (16, 80))):
        sidecar = drawn / f"{lost}.inputs.json"
        held = sidecar.read_text()
        sidecar.unlink()
        assert ci.run_keys.site_inputs("3.12", judge, [name]) is None
        sidecar.write_text("null")
        assert ci.run_keys.site_inputs("3.12", judge, [name]) is None
        sidecar.write_text(held)
    # The cell's map task again, in artifacts of its own: both its attempts' inputs keyed, neither standing
    # for the other's.
    draw(drawn / "again", f"test_cells[{SLOW}].draws-16-80", SLOW, ["src/retried.py"])
    assert ci.run_keys.site_inputs("3.12", judge, [name]) == sorted(
        [name, "src/draws.py", "src/later.py", "src/halved.py", "src/retried.py"])
    first = drawn / f"{cell}.inputs.json"
    first.write_text("null")
    assert ci.run_keys.site_inputs("3.12", judge, [name]) is None
    first.unlink()
    assert ci.run_keys.site_inputs("3.12", judge, [name]) is None


def test_a_sites_map_task_past_the_target_is_reported_though_its_test_is_recorded(ci):
    """A check-1 site's map task that runs past the plan's bound on one (two targets, `cut_draws`) is a slow
    test to report, though main's record holds the site's test (its whole run's time): it names its map task
    and the fix, fewer units a task, where a map task within the bound, the site's judge and a recorded test
    of a file's own row pass unreported (row 3729: a map task ran 1,366 s, and nothing said so), as does a dry
    prepare's test, whose seconds are its prepare's."""
    test = "tests/test_site.py::test_site"
    rows = [{"name": "3.12:tests/test_site.py#test_site.draws-0-512", "tests": {test: 600.0}},
            {"name": "3.12:tests/test_site.py#test_site.draws-512-1024", "tests": {test: 240.0}},
            {"name": "3.12:tests/test_site.py#test_site", "tests": {test: 240.0}},
            {"name": "3.12:tests/test_other.py", "tests": {"tests/test_other.py::test_old": 240.0}},
            {"name": "3.12:tests/test_gpu_vae.py#@prepare-sm90",
             "tests": {"tests/test_gpu_vae.py::test_a": 400.0}}]
    base = {test: 700.0, "tests/test_other.py::test_old": 240.0}
    assert ci.slow({"rows": rows}, 120.0, base) == [
        {"test": test, "file": "tests/test_site.py", "seconds": 600.0, "target": 240.0,
         "map_task": "3.12:tests/test_site.py#test_site.draws-0-512",
         "fix": "fewer units a task (per_task, conditioning_per_task)"}]
