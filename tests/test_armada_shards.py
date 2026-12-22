"""A check-1 site run as armada's map and judge by Dew's CI (tools/armada/ci.py `sites`, `site_entries`): its
seeds sharded across map tasks that record their draws and one judge that pools them, on small test files
written here, each task run as armada starts it."""

import json
import os
import re
import shutil
import sys
from pathlib import Path

import pytest
from armada_support import TASK, cached, graded_exit, interpreter, loaded, task_argv, written
from tool_support import load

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
"""A light test and a site of 4 declared seeds, 8 draws a map task: its maps draw seeds 0 to 20 (check 1's two
stages) from src/draws.py, which its judge never runs."""

WITNESS = SITE.replace("@pytest.mark.check1_shards(seeds=4, per_task=8)",
                       "@pytest.mark.shards(units=20, per_task=8)")
"""The same file, its site work 20 units of its own, 8 a map task (`shards`)."""
KINDS = pytest.mark.parametrize("site", [SITE, WITNESS], ids=["check1_shards", "shards"])

RED_SITE = """

@pytest.mark.check1_shards(seeds=2, per_task=5)
def test_red_site():
    assert os.environ.get("DEW_CHECK1_DRAWS") != "2:7", "this map task's draws failed"
"""
"""A second site of 10 draws, its first stage's 2 a map task and its second's 5, whose first later task
fails."""

DRAWS = "def drawn(start, stop):\n    return ' '.join(str(seed) for seed in range(start, stop))\n"


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def site_checkout(root: Path, site: str = SITE) -> Path:
    """The site's file, its draws' module and its durations record (the site 40 s), with the 3.12 environment:
    where its verdict is written."""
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
    """Plan entry `entry`'s task as armada starts it, the directories armada names every task here and the
    run's small files (ARMADA_FILES) at `files`: its exit, 0 where it graded its rows (its red exit exactly
    where a row it wrote is red)."""
    for name, path in (("ARMADA_ARTIFACTS", artifacts), ("ARMADA_INPUTS", inputs)):
        # Never the container's default (run_keys' /armada/...), which the train CI's fleet lacks.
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
    """The plan's 3.12 entries by their task names, under armada's measures `timings`."""
    return {entry["name"]: entry for entry in ci.plan(target, timings or {}) if entry["python"] == "3.12"}


def runs(root: Path) -> list[int]:
    """How many times the light test, a map task's draws and the judge ran."""
    return [len(path.read_text()) if path.exists() else 0
            for path in (root / "runs-light", root / "runs-draws", root / "runs-judge")]


def site_task(ci, test: str = "test_site", span: tuple[int, int] | None = None) -> str:
    """The 3.12 task of tests/test_site.py's site `test`: its judge's, or of `span` its map task's."""
    return ci.site_task("3.12", "tests/test_site.py", test, *([span] if span else []))


def draw_tasks(ci, target: float, timings: dict) -> list[tuple[str, float]]:
    """The 3.12 plan's map tasks under `timings`: each one's split and weight."""
    return [(entry["split"], entry["weight"]) for entry in ci.plan(target, timings)
            if entry["python"] == "3.12" and ".draws-" in entry["split"]]


def spans_of(ci, mark, cost, target: float = 120.0, *bounds: float) -> list[tuple[int, int]]:
    """`mark`'s spans cut by `cost` at `target`, its unweighted check's alone, within `bounds` (pace, cap)."""
    return ci.costs.cut_draws(mark, {False: cost, True: None}, target, *bounds)


def drawn(task: tuple[int, int], **record: float | str) -> dict:
    """A map task's record of the units `task` holds (`costs.Drawn`'s words)."""
    return {"task_start": task[0], "task_stop": task[1], **record}


def row_of(out: Path) -> dict:
    [row] = json.loads(out.read_text())["rows"]
    return row


def failure(row: dict) -> str:
    """The name of the exception a red row's first failure raised."""
    return (row.get("first_failure") or "").partition(":")[0].rpartition(".")[2]


@KINDS
def test_a_plan_narrowed_by_the_fleets_entries_holds_every_row_once_its_sites_whole_on_one_side(ci, tmp_path,
                                                                                               site):
    """`plan --from PLAN --without KEYS` gives a made plan again without the entries the train CI's fleet
    takes, looking nothing up: those and the narrowed plan hold every entry once, each check-1 site whole on
    one side (judges sharing a later map one site); taking part of one, or an unknown key, is refused."""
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

    def entry(name: str, after: list[str] | None = None) -> dict:
        return {"name": name, "key": f"key-{name}", **({"after": after} if after else {})}

    shared = [entry("a1"), entry("a2"), entry("shared"), entry("j1", ["a1", "shared"]),
              entry("j2", ["a2", "shared"]), entry("b1"), entry("j3", ["b1"]), entry("plain")]
    one = frozenset(f"key-{name}" for name in ("a1", "a2", "shared", "j1", "j2"))
    assert [each["name"] for each in ci.narrowing.narrowed(shared, one | {"key-plain"})] == ["b1", "j3"]
    for part in (one - {"key-j2"}, one - {"key-shared"}, frozenset({"key-j3"})):
        with pytest.raises(SystemExit):
            ci.narrowing.narrowed(shared, part)


def test_a_cold_plans_tasks_are_keyed_as_the_same_tasks_under_the_cache_on(ci, tmp_path, monkeypatch):
    """A plan under the cache's 'cold' policy keys each task as 'on' does, so it packs on what that task used
    (keyed apart, none of a cold plan's 3,133 tasks matched a measured one); 'off' and the census keep keys of
    their own."""
    site_checkout(tmp_path)

    def keys(policy: str, census: bool = False) -> list[str]:
        monkeypatch.setenv("DEW_TEST_CACHE", policy)
        return sorted(entry["key"] for entry in ci.plan(30.0, {}, census=census))

    on, off = keys("on"), set(keys("off"))
    assert keys("cold") == on
    assert not off & set(on)
    assert not set(keys("on", census=True)) & off


@KINDS
def test_a_marked_site_plans_a_map_task_each_per_task_draws_and_a_judge_that_waits_on_them(
        ci, tmp_path, monkeypatch, site):
    """check1_shards(seeds=4, per_task=8) plans map tasks of at most 8 of check 1's 20 seeds, its first
    stage's 4 apart and its second's later (armada's `later`), shards(units=20, per_task=8) at most 8 of its
    20 units, none later, each `<test>.draws-<start>-<stop>`, and one judge waiting on them whose row is the
    site's; the file's own row sets the site aside. A map task weighs what armada measured it at, else the
    site's measured rate, else the target; the judge its pooling as measured, else the target; a cold plan
    weighs them alike."""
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
    # An unmeasured map task at the measured ones' rate, 7 s a unit; a run inline measured past the wall
    # cap's budget keeps the site sharded (`inline_entry`).
    first = spans[0][1] - spans[0][0]
    measured = {names[0]: 7.0 * first, "3.12:tests/test_site.py#test_site": 3.0}
    past = {ci.costs.costed(site_task(ci), ci.costs.INLINE): ci.session.WALL_CAP}
    weighed = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {"rows": measured, "files": past})}
    assert [weighed[name] for name in names] == [7.0 * (stop - start) for start, stop in spans]
    assert weighed[site_task(ci)] == 3.0
    monkeypatch.setenv("DEW_TEST_CACHE", "off")
    cold = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {}) if entry["python"] == "3.12"}
    assert [cold[name] for name in names] == [30.0] * len(spans)


def test_a_site_past_the_floor_plans_its_later_draws_by_waves_of_its_looks_and_its_last_stop(ci, tmp_path):
    """A site declaring more seeds than check 1's floor plans its map tasks by waves of its looks
    (`costs.waves_of`), the looks past the third later wave's start one wave, and from the look its judge's
    last run stopped at (`check1_stop`); folding looks never folds past its declared seeds (test_loop's
    saturated gate drew 2,560 where 512 decided it)."""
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


def test_a_sites_map_tasks_are_cut_and_weighed_by_what_its_tasks_measured(ci, tmp_path):
    """A site's map tasks hold as many units as two targets hold at its measured rate (`costs.SITE_TARGETS`),
    more or fewer than declared, every task paying the setup again (56 of 167 task-hours were setups); its
    setup and draws are told apart by tasks of two sizes or by their records, never task seconds over units
    (a draw a task: 565 tasks became 1,344); a setup past two targets keeps the declared cut; no
    task's estimate passes the wall cap's budget (`WALL_FILL`) and light files pack within the target; an
    unmeasured map task weighs its units at the measured ones' rate, never the judge's seconds."""
    site_checkout(tmp_path)
    site, first = site_task(ci), site_task(ci, span=(0, 4))

    def maps(target: float, seconds: float) -> list[tuple[str, float, bool]]:
        return [(entry["split"], entry["weight"], entry.get("later", False))
                for entry in ci.plan(target, {"rows": {first: seconds}})
                if entry["python"] == "3.12" and ".draws-" in entry["split"]]

    def measured(spans: dict[tuple[int, int], float]) -> list[tuple[str, float]]:
        rows = {site_task(ci, span=span): seconds for span, seconds in spans.items()}
        return draw_tasks(ci, 256.0, {"rows": rows})

    def recorded(setup: float, unit: float, **rows: float) -> dict:
        return {"files": {ci.costs.costed(site, "setup"): setup, ci.costs.costed(site, "unit"): unit}, **rows}

    # 7 s a seed: the declared 8 at 56 s, within two 30 s targets.
    assert [split for split, _, _ in maps(30.0, 28.0)] == [
        "test_site.draws-0-4", "test_site.draws-4-12", "test_site.draws-12-20"]
    # 20 s a seed: 3 a task within the two targets' 60 s, the first stage's 4 too.
    assert maps(30.0, 80.0) == [
        ("test_site.draws-0-3", 60.0, False), ("test_site.draws-3-4", 20.0, False),
        *((f"test_site.draws-{start}-{min(start + 3, 20)}", 20.0 * (min(start + 3, 20) - start), True)
          for start in range(4, 20, 3))]
    # Recorded store-free costs merge the later 16 in one task; row-only durations (`fitted`) expand past the
    # declared 8 only by the cold headroom.
    assert [split for split, _ in draw_tasks(ci, 30.0, recorded(0.0, 1.0))] == [
        "test_site.draws-0-4", "test_site.draws-4-20"]
    assert [split for split, _, _ in maps(30.0, 4.0)] == [
        "test_site.draws-0-4", "test_site.draws-4-17", "test_site.draws-17-20"]
    assert [split for split, _, _ in maps(30.0, 2.0)] == ["test_site.draws-0-4", "test_site.draws-4-20"]
    # 400 s of setup and 2 s a draw, told by tasks of 4 and 8: one 432 s task for the 16.
    assert measured({(0, 4): 408.0, (4, 12): 416.0}) == [
        ("test_site.draws-0-4", 408.0), ("test_site.draws-4-20", 432.0)]
    # 480 s of setup: no cold headroom past the declared 8 for a blind row fit; recorded costs merge the 16.
    assert measured({(0, 4): 488.0, (4, 12): 496.0}) == [
        ("test_site.draws-0-4", 488.0), ("test_site.draws-4-12", 496.0), ("test_site.draws-12-20", 496.0)]
    assert draw_tasks(ci, 256.0, recorded(480.0, 2.0)) == [
        ("test_site.draws-0-4", 488.0), ("test_site.draws-4-20", 512.0)]
    # 600 s of setup, past two targets alone: the declared cut stands.
    assert measured({(0, 4): 840.0, (4, 12): 1080.0}) == [
        ("test_site.draws-0-4", 840.0), ("test_site.draws-4-12", 1080.0), ("test_site.draws-12-20", 1080.0)]
    # Tasks of one size, told apart by their records: 280 s before the first draw and 5 s a draw.
    assert draw_tasks(ci, 256.0, recorded(280.0, 5.0, rows={first: 300.0})) == [
        ("test_site.draws-0-4", 300.0), ("test_site.draws-4-20", 360.0)]
    # 100 s a seed: no map task past the wall cap's budget, and three 60 s files beside the site's light test
    # at a 100 s target pack into three tasks, none past it.
    light = {f"3.12:tests/test_{name}.py" for name in "abc"}
    written(tmp_path, {f"test_{name}.py": "def test_it():\n    pass\n" for name in "abc"})
    capped = {"rows": {first: 400.0}, "files": dict.fromkeys(light, 60.0)}
    heaviest = max(weight for _, weight in draw_tasks(ci, 600.0, capped))
    assert heaviest <= ci.session.WALL_CAP * ci.session.WALL_FILL
    packed = [entry["weight"] for entry in ci.plan(100.0, capped)
              if entry["python"] == "3.12" and set(entry.get("rows", ())) & light]
    assert len(packed) == 3 and max(packed) <= 100.0
    # The record holds no whole run of a sharded site: a later 8-seed task of a site whose first 4 took 100 s
    # weighs 200 s, never the 2 s judge's seconds over its seeds.
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {"tests/test_site.py::test_light": 1.0, "tests/test_site.py::test_site": 2.0}))
    names = [site_task(ci, span=span) for span in ((0, 4), (4, 12), (12, 20))]
    weighed = {entry["name"]: entry["weight"] for entry in ci.plan(100.0, {"rows": {first: 100.0}})}
    assert [weighed[name] for name in names] == [100.0, 200.0, 200.0]


def _assert_cold_setup_and_census_cuts(ci, tmp_path, monkeypatch, capsys) -> None:
    """Warm, cold, mixed, and census-borrowed prior cuts all derive the same per-group setup on each
    row's own warm/cold basis before adding cold test weights."""
    written(tmp_path, {
        "test_setup_cold.py": "".join(f"def test_{index}():\n    pass\n" for index in range(8)),
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/test_setup_cold.py::test_{index}": [15.0, 80.0, 0] for index in range(8)}))
    setup_warm = [
        (e["split"], e["weight"])
        for e in ci.plan(675.0, {"rows": {"3.12:tests/test_setup_cold.py#1/2": 710.0,
                                          "3.12:tests/test_setup_cold.py#2/2": 710.0}})
        if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert len(setup_warm) == 3 and max(weight for _, weight in setup_warm) <= ci.session.WALL_CAP
    setup_cold = [
        (e["split"], e["weight"])
        for e in ci.plan(675.0, {
            "rows": {"3.12:tests/test_setup_cold.py#1/2": 970.0, "3.12:tests/test_setup_cold.py#2/2": 970.0},
            "cold_rows": ["3.12:tests/test_setup_cold.py#1/2", "3.12:tests/test_setup_cold.py#2/2"],
        })
        if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert setup_cold == setup_warm
    setup_mixed = [
        (e["split"], e["weight"])
        for e in ci.plan(675.0, {
            "rows": {"3.12:tests/test_setup_cold.py#1/2": 710.0, "3.12:tests/test_setup_cold.py#2/2": 970.0},
            "cold_rows": ["3.12:tests/test_setup_cold.py#2/2"],
        })
        if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert setup_mixed == setup_warm
    interpreter(tmp_path, "3.14")
    census_314 = [
        (e["split"], e["weight"])
        for e in ci.plan(675.0, {
            "rows": {"3.12:tests/test_setup_cold.py#1/2": 970.0, "3.12:tests/test_setup_cold.py#2/2": 970.0},
            "cold_rows": ["3.12:tests/test_setup_cold.py#1/2", "3.12:tests/test_setup_cold.py#2/2"],
        }, census=True)
        if e["python"] == "3.14" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert census_314 == setup_warm
    # A warm whole-file `files` timing stays on the warm basis even when `cold_rows` holds a cold whole row,
    # while a `cold_files` tag keeps the whole-file timing on the cold basis across census borrowing too.
    whole_cold = [
        (e["split"], e["weight"])
        for e in ci.plan(675.0, {
            "files": {"3.12:tests/test_setup_cold.py": 1290.0},
            "cold_files": ["3.12:tests/test_setup_cold.py"],
        }, census=True)
        if e["python"] == "3.14" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert len(whole_cold) == 2 and all(weight == 645.0 for _, weight in whole_cold)
    # When timings holds BOTH a warm whole-file `files` timing (150 s vs 120 s warm tests -> 30 s setup)
    # and historical cold split rows, `files` wins in `ci.weights` so its own warm basis (not cold_rows)
    # applies: 640 + 30 = 670 s > 650 s target must split instead of being kept whole at 640 s.
    warm_file_with_cold_split = [
        (e["split"], e["weight"])
        for e in ci.plan(650.0, {
            "files": {"3.12:tests/test_setup_cold.py": 150.0},
            "rows": {"3.12:tests/test_setup_cold.py#1/2": 970.0, "3.12:tests/test_setup_cold.py#2/2": 970.0},
            "cold_rows": ["3.12:tests/test_setup_cold.py#1/2", "3.12:tests/test_setup_cold.py#2/2"],
        })
        if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert len(warm_file_with_cold_split) == 3
    assert all(weight <= ci.session.WALL_CAP for _, weight in warm_file_with_cold_split)
    _assert_one_setup_and_emulated_pricing(ci, tmp_path, monkeypatch, capsys)


def _assert_one_setup_and_emulated_pricing(ci, tmp_path, monkeypatch, capsys) -> None:
    """Verify one-setup whole-file projection (mixed and warm-only splits) and partial emulated timings."""
    emu_f = "tests/test_setup_cold.py"

    def _plan_cold(t: float, m: dict) -> list[tuple[str, float]]:
        return [
            (e["split"], e["weight"]) for e in ci.plan(t, m)
            if e["python"] == "3.12" and e["tests"] == emu_f
        ]

    mixed_timings = {
        "rows": {f"3.12:{emu_f}#1/2": 90.0, f"3.12:{emu_f}#2/2": 350.0},
        "cold_rows": [f"3.12:{emu_f}#2/2"],
    }
    assert _plan_cold(650.0, mixed_timings) == [("1/2", 350.0), ("2/2", 350.0)]
    assert _plan_cold(680.0, mixed_timings) == [("", 670.0)]
    (tmp_path / "tests/test_durations.json").write_text(
        json.dumps({f"{emu_f}::test_{i}": [15.0, 50.0, 0] for i in range(8)})
    )
    one_setup_timings = {
        "rows": {f"3.12:{emu_f}#1/2": 260.0, f"3.12:{emu_f}#2/2": 400.0},
        "cold_rows": [f"3.12:{emu_f}#2/2"],
    }
    assert _plan_cold(650.0, one_setup_timings) == [("", 600.0)]
    assert _plan_cold(550.0, one_setup_timings) == [("1/2", 400.0), ("2/2", 400.0)]
    (tmp_path / "tests/test_durations.json").write_text(
        json.dumps({f"{emu_f}::test_{i}": [50.0, None, 0] for i in range(8)})
    )
    warm_only = {"rows": {f"3.12:{emu_f}#1/2": 400.0, f"3.12:{emu_f}#2/2": 400.0}}
    assert _plan_cold(650.0, warm_only) == [("", 600.0)]
    with monkeypatch.context() as mp:
        obs_calls: list[str] = []
        orig_obs = ci.packing.row_observations
        mp.setattr(
            ci.packing, "row_observations",
            lambda t, py, f=None: (obs_calls.append(py), orig_obs(t, py, f))[1],
        )
        ci.plan(650.0, {"rows": {f"3.12:{emu_f}": 200.0, "3.12:tests/test_other_ignored.py": 90.0}})
        assert obs_calls == list(ci.PYTHONS)
        scoped_obs = orig_obs(
            {"rows": {f"3.12:{emu_f}": 200.0, "3.12:tests/test_other_ignored.py": 90.0}},
            "3.12", [emu_f],
        )
        assert list(scoped_obs.samples) == [("3.12", emu_f)]
    _assert_deadline_floor_and_scoped_plan(ci, tmp_path, monkeypatch, capsys)


def _assert_deadline_floor_and_scoped_plan(ci, tmp_path, monkeypatch, capsys):
    """Heaviest observed shard floors both whole-file projection and single-task recuts; scoped plans ignore
    unrelated malformed siblings even when previously timed."""
    mid_3 = [f"tests/test_setup_cold.py::test_{index}" for index in (3, 4, 5)]
    deadline_rows = {
        "rows": {
            "3.12:tests/test_setup_cold.py#1/3": 50.0,
            "3.12:tests/test_setup_cold.py#2/3": 900.0,
            "3.12:tests/test_setup_cold.py#3/3": 50.0,
        },
        "row_members": {"3.12:tests/test_setup_cold.py#2/3": mid_3},
    }
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"tests/test_setup_cold.py::test_{index}": [18.75, None, 0] for index in range(8)
    }))
    deadline_cut = [
        (e["split"], e["weight"])
        for e in ci.plan(480.0, deadline_rows)
        if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
    ]
    # Unattributed 900 s shard #2/3 retains the known 3-way cut with the exact 900 s weight ONCE on #2/3
    # (never retaining it at ~340 s, never cloning 900 s into 3x additive work, and never letting rolling
    # historical green `pytest_work` discharge an unattributed timeout; rows 19033, 19053, 19058).
    assert len(deadline_cut) == 3 and deadline_cut[1][1] >= 900.0
    assert sum(weight for _, weight in deadline_cut) < 1700.0
    green_work_timings = {
        **deadline_rows,
        "pytest_work": {f"3.12:0:tests/test_setup_cold.py::test_{idx}": 200.0 for idx in range(3, 6)},
    }
    green_work_cut = [
        (e["split"], e["weight"])
        for e in ci.plan(480.0, green_work_timings)
        if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
    ]
    assert green_work_cut == deadline_cut
    # Inclusive `pytest_work` (225 s/node) beside two measured 450 s shards over four 80 s recorded cases
    # must never double-count setup and force four singletons (row 19054).
    written(tmp_path, {
        "test_four_balanced.py": "".join(f"def test_{index}():\n    pass\n" for index in range(4)),
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        **{f"tests/test_setup_cold.py::test_{index}": [18.75, None, 0] for index in range(8)},
        **{f"tests/test_four_balanced.py::test_{index}": [80.0, None, 0] for index in range(4)},
    }))
    try:
        balanced_two = [
            (e["split"], e["weight"])
            for e in ci.plan(
                480.0,
                {
                    "rows": {
                        "3.12:tests/test_four_balanced.py#1/2": 450.0,
                        "3.12:tests/test_four_balanced.py#2/2": 450.0,
                    },
                    "pytest_work": {
                        f"3.12:0:tests/test_four_balanced.py::test_{index}": 225.0 for index in range(4)
                    },
                },
                selected=("3.12", ["tests/test_four_balanced.py"]),
            )
            if e["python"] == "3.12" and e["tests"] == "tests/test_four_balanced.py"
        ]
        assert balanced_two == [("1/2", 450.0), ("2/2", 450.0)]
    finally:
        (tmp_path / "tests/test_four_balanced.py").unlink(missing_ok=True)
    _assert_partial_and_cross_cut_deadlines(ci, tmp_path, monkeypatch, capsys)


def _planned_file(ci, target: float, timings: dict, file: str = "tests/test_setup_cold.py",
                  *, python: str = "3.12", selected: bool = True) -> list[dict]:
    kw = {"selected": (python, [file])} if selected else {}
    return [e for e in ci.plan(target, timings, **kw) if e["python"] == python and e["tests"] == file]


def _assert_partial_and_cross_cut_deadlines(ci, tmp_path, monkeypatch, capsys) -> None:
    """Partial, all-partial, and cross-cut deadline histories keep the 900 s bound without inflating
    siblings from any timeout pace."""
    f = "tests/test_setup_cold.py"
    mid_3 = [f"{f}::test_{index}" for index in (3, 4, 5)]
    mid_4 = [f"{f}::test_{index}" for index in (2, 3)]
    partial_deadline = {
        "rows": {f"3.12:{f}#1/3": 50.0, f"3.12:{f}#2/3": 900.0},
        "row_members": {f"3.12:{f}#2/3": mid_3},
    }
    complete_plus_partial = {
        "rows": {f"3.12:{f}#1/2": 300.0, f"3.12:{f}#2/2": 300.0, f"3.12:{f}#2/3": 900.0},
        "row_members": {f"3.12:{f}#2/3": mid_3},
    }
    for timing_case in (
        partial_deadline,
        {**partial_deadline, "files": {f"3.12:{f}": 450.0}},
        complete_plus_partial,
    ):
        partial_cut = [
            (e["split"], e["weight"])
            for e in _planned_file(ci, 480.0, timing_case, selected=False)
        ]
        assert len(partial_cut) == 3 and partial_cut[1][1] >= 900.0
        assert partial_cut[0][1] < 350.0 and partial_cut[2][1] < 350.0
    all_partial = {
        "rows": {f"3.12:{f}#1/3": 150.0, f"3.12:{f}#2/3": 150.0, f"3.12:{f}#2/4": 900.0},
        "row_members": {f"3.12:{f}#2/4": mid_4},
    }
    all_partial_cut = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, all_partial)]
    assert len(all_partial_cut) == 4 and all_partial_cut[1][1] >= 900.0
    assert max(all_partial_cut[idx][1] for idx in (0, 2, 3)) < 250.0
    cross_cut = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {
        "rows": {f"3.12:{f}#1/3": 50.0, f"3.12:{f}#2/3": 800.0, f"3.12:{f}#2/4": 900.0},
        "row_members": {f"3.12:{f}#2/4": mid_4},
    })]
    assert len(cross_cut) == 4 and cross_cut[1][1] >= 900.0
    assert max(cross_cut[idx][1] for idx in (0, 2, 3)) < 60.0
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{f}::test_{index}": [18.75, 25.0, 0] for index in range(8)
    }))
    mixed_cross = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {
        "rows": {
            f"3.12:{f}#1/3": 50.0, f"3.12:{f}#2/3": 800.0,
            f"3.12:{f}#3/3": 50.0, f"3.12:{f}#2/4": 900.0,
        },
        "cold_rows": [f"3.12:{f}#2/3"],
        "row_members": {f"3.12:{f}#2/4": mid_4},
    })]
    assert len(mixed_cross) == 4 and mixed_cross[1][1] >= 900.0
    assert max(mixed_cross[idx][1] for idx in (0, 2, 3)) < 70.0
    _assert_all_over_budget_setup(ci, tmp_path)
    _assert_fine_and_unrecorded_deadlines(ci, tmp_path, monkeypatch, capsys)


def _assert_all_over_budget_setup(ci, tmp_path) -> None:
    """All-over-budget, deadline, and unproven observations (split and whole-file) never supply reusable
    setup or pace to siblings or finer cuts (row 19083, 19099)."""
    f = "tests/test_setup_cold.py"
    mid_3 = [f"{f}::test_{index}" for index in (3, 4, 5)]
    all_over_cut = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {
        "rows": {f"3.12:{f}#1/2": 800.0, f"3.12:{f}#2/2": 800.0, f"3.12:{f}#2/3": 900.0},
        "cold_rows": [f"3.12:{f}#1/2"],
        "row_members": {f"3.12:{f}#2/3": mid_3},
    })]
    assert len(all_over_cut) == 3 and all_over_cut[1][1] >= 900.0
    assert max(all_over_cut[0][1], all_over_cut[2][1]) < 100.0
    # Complete-cut all-deadline & unproven (row 19099): eight 100 s warm cases with two 900 s deadline or
    # unproven rows never fabricate 500 s setup per child (4x700=2800 s); forced finer cut ([100, 200])
    # emits four exact 400 s groups carrying unresolved_deadline=900 s.
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{f}::test_{index}": [100.0, None, 0] for index in range(8)
    }))
    two_900 = {f"3.12:{f}#1/2": 900.0, f"3.12:{f}#2/2": 900.0}
    two_keys = [f"3.12:{f}#1/2", f"3.12:{f}#2/2"]
    two_members = {
        f"3.12:{f}#1/2": [f"{f}::test_{i}" for i in range(4)],
        f"3.12:{f}#2/2": [f"{f}::test_{i}" for i in range(4, 8)],
    }
    dl_retained = _planned_file(
        ci, 480.0, {"rows": two_900, "deadline_rows": two_keys, "row_members": two_members},
    )
    assert len(dl_retained) == 2 and [e["weight"] for e in dl_retained] == [900.0, 900.0]
    unp_retained = _planned_file(ci, 480.0, {"rows": two_900, "unproven_rows": two_keys})
    assert len(unp_retained) == 2
    assert all(e["weight"] == 400.0 and e.get("unresolved_deadline") == 900.0 for e in unp_retained)
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{f}::test_{index}": [100.0, 200.0, 0] for index in range(8)
    }))
    for extra in ({"deadline_rows": two_keys, "row_members": two_members}, {"unproven_rows": two_keys}):
        refined = _planned_file(ci, 480.0, {"rows": two_900, **extra})
        assert len(refined) == 4
        assert all(e["weight"] == 400.0 and e.get("unresolved_deadline") == 900.0 for e in refined)
    # Below-cap unproven shards never supply setup (mixed cut, entirely below-cap unproven cut, or partial
    # pace imputation) and unproven whole-file measurements (both `rows` fallback and `files`) never scale
    # tests up or supply `trusted_setup` to newer splits.
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{f}::test_{index}": [25.0, None, 0] for index in range(8)
    }))
    mid_members = {f"3.12:{f}#2/3": mid_3}
    for case in (
        {
            "rows": {f"3.12:{f}#1/2": 900.0, f"3.12:{f}#2/2": 400.0, f"3.12:{f}#2/3": 900.0},
            "deadline_rows": [f"3.12:{f}#1/2", f"3.12:{f}#2/3"],
            "unproven_rows": [f"3.12:{f}#2/2"],
            "row_members": mid_members,
        },
        {
            "rows": {f"3.12:{f}#1/2": 400.0, f"3.12:{f}#2/2": 400.0, f"3.12:{f}#2/3": 900.0},
            "unproven_rows": two_keys,
            "deadline_rows": [f"3.12:{f}#2/3"],
            "row_members": mid_members,
        },
        {
            "rows": {f"3.12:{f}#1/3": 400.0, f"3.12:{f}#2/3": 900.0},
            "unproven_rows": [f"3.12:{f}#1/3"],
            "deadline_rows": [f"3.12:{f}#2/3"],
            "row_members": mid_members,
        },
        {
            "rows": {f"3.12:{f}": 450.0, f"3.12:{f}#2/3": 900.0},
            "unproven_rows": [f"3.12:{f}"],
            "row_members": mid_members,
        },
        {
            "files": {f"3.12:{f}": 450.0},
            "unproven_files": [f"3.12:{f}"],
            "rows": {f"3.12:{f}#2/3": 900.0},
            "row_members": mid_members,
        },
    ):
        sib = _planned_file(ci, 480.0, case)
        assert len(sib) == 3 and sib[1]["weight"] >= 900.0
        assert max(sib[0]["weight"], sib[2]["weight"]) < 100.0
    _assert_whole_and_alternate_deadlines(ci, tmp_path)


def _assert_whole_and_alternate_deadlines(ci, tmp_path) -> None:
    """Whole-file recuts, split overlays, effective-target risk, and localized alternate deadlines."""
    f = "tests/test_setup_cold.py"
    for whole_case in (
        {"files": {f"3.12:{f}": 900.0}, "deadline_files": [f"3.12:{f}"]},
        {"files": {f"3.12:{f}": 900.0}, "unproven_files": [f"3.12:{f}"]},
        {"rows": {f"3.12:{f}": 900.0}, "unproven_rows": [f"3.12:{f}"]},
    ):
        recut = _planned_file(ci, 480.0, whole_case)
        assert len(recut) == 2
        assert all(e["weight"] == 100.0 and e.get("unresolved_deadline") == 900.0 for e in recut)
    # Whole-file deadline coexisting with an older complete green split preserves `unresolved_deadline=900`
    # on BOTH `files` and `rows` fallback without hiding the timeout behind the split.
    for split_overlay in (
        {
            "files": {f"3.12:{f}": 900.0},
            "deadline_files": [f"3.12:{f}"],
            "rows": {f"3.12:{f}#1/2": 200.0, f"3.12:{f}#2/2": 200.0},
        },
        {
            "rows": {f"3.12:{f}": 900.0, f"3.12:{f}#1/2": 200.0, f"3.12:{f}#2/2": 200.0},
            "deadline_rows": [f"3.12:{f}"],
        },
    ):
        whole_plus_split = _planned_file(ci, 480.0, split_overlay)
        assert len(whole_plus_split) == 2
        assert all(e["weight"] == 200.0 and e.get("unresolved_deadline") == 900.0 for e in whole_plus_split)
    # Short unproven whole-file fragment below target never blocks a recut required by recorded work,
    # and effective-target risk (`keep_limit(300)=450`) triggers recut on 500 s unproven whole or
    # sub-limit tagged shard deadline.
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{f}::test_{index}": [100.0, None, 0] for index in range(8)
    }))
    short_unp = _planned_file(ci, 480.0, {"rows": {f"3.12:{f}": 200.0}, "unproven_rows": [f"3.12:{f}"]})
    assert len(short_unp) == 2 and all(e["weight"] == 400.0 for e in short_unp)
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        f"{f}::test_{index}": [12.5, None, 0] for index in range(8)
    }))
    t300_unp = _planned_file(ci, 300.0, {"rows": {f"3.12:{f}": 500.0}, "unproven_rows": [f"3.12:{f}"]})
    assert len(t300_unp) == 2
    assert all(e["weight"] == 50.0 and e.get("unresolved_deadline") == 500.0 for e in t300_unp)
    sub_dl = _planned_file(ci, 480.0, {
        "rows": {f"3.12:{f}#1/3": 50.0, f"3.12:{f}#2/3": 400.0, f"3.12:{f}#3/3": 50.0},
        "deadline_rows": [f"3.12:{f}#2/3"],
    })
    assert len(sub_dl) == 3 and all(e.get("unresolved_deadline") == 400.0 for e in sub_dl)
    # Finer partial tagged 400 s deadline survives both beside an older 500 s completed 2-way cut AND
    # beside a third 550 s partial cut: unverified members stay file-wide, verified members localize.
    for extra_rows, want_len in (({}, 3), ({f"3.12:{f}#1/4": 550.0}, 4)):
        finer_sub_dl = _planned_file(ci, 480.0, {
            "rows": {f"3.12:{f}#1/2": 500.0, f"3.12:{f}#2/2": 500.0, f"3.12:{f}#2/3": 400.0, **extra_rows},
            "deadline_rows": [f"3.12:{f}#2/3"],
        })
        assert len(finer_sub_dl) == want_len
        assert all(e.get("unresolved_deadline") == 400.0 for e in finer_sub_dl)
    localized_alt = _planned_file(ci, 480.0, {
        "rows": {
            f"3.12:{f}#1/2": 500.0, f"3.12:{f}#2/2": 500.0,
            f"3.12:{f}#2/3": 900.0, f"3.12:{f}#1/4": 950.0,
        },
        "deadline_rows": [f"3.12:{f}#2/3"],
        "row_members": {
            f"3.12:{f}#2/3": [f"{f}::test_3", f"{f}::test_4"],
            f"3.12:{f}#1/4": [f"{f}::test_0", f"{f}::test_1"],
        },
    })
    assert [e.get("unresolved_deadline") for e in localized_alt] == [None, 900.0, 900.0, None]
    assert localized_alt[0]["weight"] >= 950.0 and localized_alt[3]["weight"] < 500.0
    # Active newer 900 s deadline with changed members beside older 950 s completed p90 localizes,
    # while process-variant deadlines (`#@prepare-sm90`, `#1/2@prepare-sm90`) never taint ordinary planning.
    active_dl = _planned_file(ci, 480.0, {
        "rows": {f"3.12:{f}#1/4": 50.0, f"3.12:{f}#2/4": 950.0, f"3.12:{f}#3/4": 50.0, f"3.12:{f}#4/4": 50.0},
        "row_members": {f"3.12:{f}#2/4": [f"{f}::test_2", f"{f}::test_3"]},
        "active_deadlines": {
            f"3.12:{f}#2/4": {
                "seconds": 900.0, "members": [f"{f}::test_3", f"{f}::test_4"],
                "graded": {"seconds": 850.0, "members": [f"{f}::test_6", f"{f}::test_7"]},
            },
            f"3.12:{f}#@prepare-sm90": {"seconds": 900.0}, f"3.12:{f}#1/2@prepare-sm90": {"seconds": 900.0},
        },
    })
    assert [e.get("unresolved_deadline") for e in active_dl] == [None, 900.0, 900.0, None]
    assert active_dl[3]["weight"] >= 850.0 and active_dl[0]["weight"] < 100.0
    borrowed_dl = ci.borrowed({
        "files": {f"3.12:{f}": 400.0},
        "active_deadlines": {f"3.12:{f}": {"seconds": 700.0}, f"3.14:{f}": {"seconds": 950.0}},
    }, "3.14")
    assert borrowed_dl["active_deadlines"][f"3.14:{f}"]["seconds"] == 950.0


def _assert_nonempty_shifted_members(ci, tmp_path) -> None:
    """Six equal cases cut into 3 shards (`#2/3 = 900`), then deleting `test_0` leaves 5 cases across 3
    nonempty shards: without `row_members` or with an untimed new test all 3 shards carry file-scope
    `unresolved_deadline=900`; with verified timed `row_members`, only overlapping shards carry risk."""
    f = "tests/test_six_shift.py"
    written(
        tmp_path,
        {"test_six_shift.py": "".join(f"def test_{index}():\n    pass\n" for index in range(1, 6))},
    )
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        **{f"{f}::test_{index}": [50.0, None, 0] for index in range(1, 6)},
        **{f"tests/test_sixteen_units.py::test_{index}": [10.0, None, 0] for index in range(16)},
    }))
    six_rows = {f"3.12:{f}#1/3": 50.0, f"3.12:{f}#2/3": 900.0, f"3.12:{f}#3/3": 50.0}
    try:
        unverified = _planned_file(ci, 480.0, {"rows": six_rows}, file=f)
        assert len(unverified) == 3 and all(e.get("unresolved_deadline") == 900.0 for e in unverified)
        verified = _planned_file(ci, 480.0, {
            "rows": six_rows,
            "row_members": {f"3.12:{f}#2/3": [f"{f}::test_2", f"{f}::test_3"]},
        }, file=f)
        assert [e.get("unresolved_deadline") for e in verified] == [900.0, 900.0, None]
        # Newly added untimed test in `row_members` keeps file-scope unresolved deadline (row 19097).
        untimed = _planned_file(ci, 480.0, {
            "rows": six_rows,
            "row_members": {f"3.12:{f}#2/3": [f"{f}::test_new_timeout"]},
        }, file=f)
        assert len(untimed) == 3 and all(e.get("unresolved_deadline") == 900.0 for e in untimed)
    finally:
        (tmp_path / f).unlink(missing_ok=True)


def _assert_shifted_member_deadlines(ci, tmp_path) -> None:
    """Deleting `test_0` from 3 one-test shards shifts `test_1` from `#2/3` into `#1/2`: without
    `row_members`, both surviving shards carry file-scope `unresolved_deadline=900`; with `row_members`,
    the 900 s floor follows surviving `test_1` directly onto `#1/2` while `#2/2` stays 50 s."""
    written(tmp_path, {
        "test_three_units.py": "def test_1():\n    pass\ndef test_2():\n    pass\n",
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        "tests/test_three_units.py::test_1": [50.0, None, 0],
        "tests/test_three_units.py::test_2": [50.0, None, 0],
        **{f"tests/test_sixteen_units.py::test_{index}": [10.0, None, 0] for index in range(16)},
    }))
    f3 = "tests/test_three_units.py"
    three_rows = {f"3.12:{f3}#1/3": 50.0, f"3.12:{f3}#2/3": 900.0, f"3.12:{f3}#3/3": 50.0}
    shifted_unverified = _planned_file(ci, 480.0, {"rows": three_rows}, file=f3)
    assert len(shifted_unverified) == 2
    assert all(e.get("unresolved_deadline") == 900.0 for e in shifted_unverified)
    shifted_matched = _planned_file(ci, 480.0, {
        "rows": three_rows, "row_members": {f"3.12:{f3}#2/3": [f"{f3}::test_1"]},
    }, file=f3)
    assert shifted_matched[0]["weight"] >= 900.0 and shifted_matched[1]["weight"] < 100.0
    assert shifted_matched[1].get("unresolved_deadline") is None
    _assert_nonempty_shifted_members(ci, tmp_path)


def _assert_unrecorded_deadlines(ci, tmp_path) -> None:
    """Verify unrecorded node-duration deadline bounds, unproven fills, and whole-file fallbacks."""
    uf = "tests/test_unrecorded_deadline.py"
    written(tmp_path, {"test_unrecorded_deadline.py": "def test_a(): pass\ndef test_b(): pass\n"})
    try:
        u_rows = {f"3.12:{uf}#1/3": 50.0, f"3.12:{uf}#2/3": 900.0, f"3.12:{uf}#3/3": 50.0}
        assert [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {"rows": u_rows}, file=uf)] == [
            ("1/3", 50.0), ("2/3", 900.0), ("3/3", 50.0)]
        for rows_in in (u_rows, {f"3.12:{uf}#1/3": 50.0, f"3.12:{uf}#2/3": 900.0}):
            res = _planned_file(ci, 480.0, {"rows": rows_in, "deadline_rows": [f"3.12:{uf}#2/3"]}, file=uf)
            assert [(e["split"], e["weight"], e.get("unresolved_deadline")) for e in res] == [
                ("1/3", 50.0, 900.0), ("2/3", 50.0, 900.0), ("3/3", 50.0, 900.0)]
        unrec_unp = _planned_file(ci, 480.0, {
            "rows": {f"3.12:{uf}#1/3": 200.0, f"3.12:{uf}#2/3": 400.0},
            "unproven_rows": [f"3.12:{uf}#2/3"]}, file=uf)
        assert [(e["split"], e["weight"], e.get("unresolved_deadline")) for e in unrec_unp] == [
            ("1/3", 200.0, None), ("2/3", 200.0, None), ("3/3", 200.0, None)]
        assert [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {
            "files": {f"3.12:{uf}": 900.0}, "rows": {f"3.12:{uf}#1/3": 80.0}}, file=uf)] == [
            ("1/3", 80.0), ("2/3", 410.0), ("3/3", 410.0)]
        for unp_in in (
            {"rows": {f"3.12:{uf}": 120.0}, "unproven_rows": [f"3.12:{uf}"]},
            {"rows": {f"3.12:{uf}#1/2": 45.0, f"3.12:{uf}#2/2": 45.0},
             "unproven_rows": [f"3.12:{uf}#1/2", f"3.12:{uf}#2/2"]},
        ):
            got = [(e["split"], e["weight"], e.get("unresolved_deadline"))
                   for e in _planned_file(ci, 480.0, unp_in, file=uf)]
            assert got == [("", 480.0, None)]
        for dl_whole in (
            {"rows": {f"3.12:{uf}": 900.0}, "deadline_rows": [f"3.12:{uf}"]},
            {"files": {f"3.12:{uf}": 900.0}, "deadline_files": [f"3.12:{uf}"]},
        ):
            got = [(e["split"], e["weight"], e.get("unresolved_deadline"), e.get("work_seconds"))
                   for e in _planned_file(ci, 480.0, dl_whole, file=uf)]
            assert got == [("", 480.0, 900.0, None)]
    finally:
        (tmp_path / uf).unlink(missing_ok=True)
    # One-unit file with 900 s deadline keeps additive weight 150 s and never exports 900 s `work_seconds`.
    of = "tests/test_one_unit_dl.py"
    written(tmp_path, {"test_one_unit_dl.py": "def test_only(): pass\n"})
    dur_path = tmp_path / "tests/test_durations.json"
    old_dur = dur_path.read_text()
    try:
        dur_path.write_text(json.dumps({f"{of}::test_only": [150.0, None, 0]}))
        for work_in, want_work in (({}, None), ({f"3.12:0:{of}::test_only": 140.0}, 140.0)):
            got = _planned_file(ci, 480.0, {
                "files": {f"3.12:{of}": 900.0}, "deadline_files": [f"3.12:{of}"],
                **({"pytest_work": work_in} if work_in else {})}, file=of)
            assert [(e["split"], e["weight"], e.get("unresolved_deadline"), e.get("work_seconds"))
                    for e in got] == [("", 150.0, 900.0, want_work)]
    finally:
        dur_path.write_text(old_dur)
        (tmp_path / of).unlink(missing_ok=True)


def _assert_fine_and_unrecorded_deadlines(ci, tmp_path, monkeypatch, capsys) -> None:
    """Verify unrecorded node durations, indivisible cuts, and fine-cut deadline coarsening."""
    _assert_unrecorded_deadlines(ci, tmp_path)
    # With 3 indivisible units matching the 3-way cut, recutting cannot improve on 3 and #2/3 keeps 900 s.
    written(tmp_path, {
        "test_three_units.py": "".join(f"def test_{index}():\n    pass\n" for index in range(3)),
        "test_sixteen_units.py": "".join(f"def test_{index}():\n    pass\n" for index in range(16)),
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        **{f"tests/test_three_units.py::test_{index}": [50.0, None, 0] for index in range(3)},
        **{f"tests/test_sixteen_units.py::test_{index}": [10.0, None, 0] for index in range(16)},
    }))
    try:
        unsplit = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {
            "rows": {
                "3.12:tests/test_three_units.py#1/3": 50.0,
                "3.12:tests/test_three_units.py#2/3": 900.0,
                "3.12:tests/test_three_units.py#3/3": 50.0,
            },
            "row_members": {"3.12:tests/test_three_units.py#2/3": ["tests/test_three_units.py::test_1"]},
        }, file="tests/test_three_units.py")]
        assert len(unsplit) == 3 and unsplit[1][1] >= 900.0
        _assert_shifted_member_deadlines(ci, tmp_path)
        coarse_rows = {
            f"3.12:tests/test_sixteen_units.py#{idx}/16": (900.0 if idx == 1 else 5.0)
            for idx in range(1, 17)
        }
        kept_fine = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {
            "rows": coarse_rows,
            "row_members": {"3.12:tests/test_sixteen_units.py#1/16": ["tests/test_sixteen_units.py::test_0"]},
        }, file="tests/test_sixteen_units.py")]
        assert len(kept_fine) == 16 and kept_fine[0][1] >= 900.0
        written(tmp_path, {
            "test_sixteen_units.py": "".join(f"def test_{index}():\n    pass\n" for index in range(15)),
        })
        sixteen_f = "tests/test_sixteen_units.py"
        kept_after_delete = _planned_file(ci, 480.0, {"rows": coarse_rows}, file=sixteen_f)
        assert len(kept_after_delete) == 15
        assert all(e.get("unresolved_deadline") == 900.0 for e in kept_after_delete)
        tail_rows = {
            f"3.12:{sixteen_f}#{idx}/16": (900.0 if idx == 16 else 5.0)
            for idx in range(1, 17)
        }
        kept_tail = _planned_file(ci, 480.0, {"rows": tail_rows}, file=sixteen_f)
        assert len(kept_tail) == 15 and all(e.get("unresolved_deadline") == 900.0 for e in kept_tail)
        assert all(e["weight"] < 50.0 for e in kept_tail)
        # Sixteen unproven 40 s shards over 150 s recorded work never inflate coarsening to 2x320 s.
        unp_16 = {
            "rows": {f"3.12:{sixteen_f}#{idx}/16": 40.0 for idx in range(1, 17)},
            "unproven_rows": [f"3.12:{sixteen_f}#{idx}/16" for idx in range(1, 17)],
        }
        assert [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, unp_16, file=sixteen_f)] == [
            ("", 150.0),
        ]
        coarse_100 = _planned_file(ci, 100.0, unp_16, file=sixteen_f)
        assert sum(e["weight"] for e in coarse_100) == 150.0
        assert all(e["weight"] <= 100.0 for e in coarse_100)
    finally:
        (tmp_path / "tests/test_three_units.py").unlink(missing_ok=True)
        (tmp_path / "tests/test_sixteen_units.py").unlink(missing_ok=True)
    _assert_grouped_deadline_and_scoped_plan(ci, tmp_path, monkeypatch, capsys)


def _assert_grouped_deadline_and_scoped_plan(ci, tmp_path, monkeypatch, capsys) -> None:
    """Shared-setup collapse preserves heaviest shard floor and scoped plans ignore broken siblings."""
    written(tmp_path, {
        "test_grouped_deadline.py": (
            "import pytest\n"
            + "".join(
                f"@pytest.mark.shared_setup('one')\ndef test_{index}():\n    pass\n"
                for index in range(8)
            )
        ),
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        **{f"tests/test_setup_cold.py::test_{index}": [18.75, None, 0] for index in range(8)},
        **{f"tests/test_grouped_deadline.py::test_{index}": [18.75, None, 0] for index in range(8)},
        "tests/test_broken_setup.py::test_x": [10.0, None, 0],
    }))
    written(tmp_path, {
        "test_broken_setup.py": (
            "import pytest\npytestmark = pytest.mark.shared_setup(123)\ndef test_x(): pass\n"
        ),
    })
    try:
        gf = "tests/test_grouped_deadline.py"
        g_rows = {f"3.12:{gf}#1/3": 50.0, f"3.12:{gf}#2/3": 900.0, f"3.12:{gf}#3/3": 50.0}
        collapsed = [(e["split"], e["weight"]) for e in _planned_file(ci, 480.0, {"rows": g_rows}, file=gf)]
        # Orphaned tagged 900 s split deadline on one-group file keeps additive weight separate (19109).
        orphaned_one = _planned_file(
            ci, 480.0, {"rows": g_rows, "deadline_rows": [f"3.12:{gf}#2/3"]}, file=gf,
        )
        assert [(e["split"], e["weight"], e.get("unresolved_deadline")) for e in orphaned_one] == [
            ("", 150.0, 900.0),
        ]
        assert len(collapsed) == 1 and collapsed[0][0] == "" and collapsed[0][1] >= 900.0
        scoped = ci.plan(650.0, {}, selected=("3.12", ["tests/test_setup_cold.py"]))
        assert [e["tests"] for e in scoped] == ["tests/test_setup_cold.py"]
        # Finer recut driven by cold records across a timed-out shard (`150/900/150` over eight 50 s warm /
        # 240 s cold tests, middle cold) emits 8 singletons without cloning 900 s into additive work, attaches
        # `unresolved_deadline=900` strictly to the split `#2/3` members (`4/8..6/8`), and surfaces them in
        # `told_over_cap` stderr output.
        (tmp_path / "tests/test_durations.json").write_text(json.dumps({
            f"tests/test_setup_cold.py::test_{index}": [50.0, 240.0, 0] for index in range(8)
        }))
        capsys.readouterr()
        finer = [
            e for e in ci.plan(
                480.0,
                {
                    "rows": {
                        "3.12:tests/test_setup_cold.py#1/3": 150.0,
                        "3.12:tests/test_setup_cold.py#2/3": 900.0,
                        "3.12:tests/test_setup_cold.py#3/3": 150.0,
                    },
                    "cold_rows": ["3.12:tests/test_setup_cold.py#2/3"],
                    "row_members": {
                        "3.12:tests/test_setup_cold.py#2/3": [
                            f"tests/test_setup_cold.py::test_{index}" for index in (3, 4, 5)
                        ],
                    },
                },
                selected=("3.12", ["tests/test_setup_cold.py"]),
            )
            if e["python"] == "3.12" and e["tests"] == "tests/test_setup_cold.py"
        ]
        finer_err = capsys.readouterr().err
        assert len(finer) == 8 and all(e["weight"] < 400.0 for e in finer)
        flagged = [e["split"] for e in finer if e.get("unresolved_deadline") == 900.0]
        assert flagged == ["4/8", "5/8", "6/8"]
        over_lines = [
            line for line in finer_err.splitlines()
            if line.startswith("plan: ") and line.endswith("]")
        ]
        assert len(over_lines) == 1
        assert json.loads(over_lines[0].rsplit(": ", 1)[1]) == [
            [900, e["name"]] for e in finer if e["split"] in {"4/8", "5/8", "6/8"}
        ]
        _assert_fold_cold_deadband_and_shared_peak(ci, tmp_path, monkeypatch)
    finally:
        (tmp_path / "tests/test_broken_setup.py").unlink(missing_ok=True)
        (tmp_path / "tests/test_grouped_deadline.py").unlink(missing_ok=True)


def _assert_fold_cold_deadband_and_shared_peak(ci, tmp_path, monkeypatch) -> None:
    """Green cold jitter within deadband does not churn durations, aggregate cold drift, stale cold
    cuts, and first/real changes do (idempotently), only task-scoped uncached rows update peaks, legacy
    un-scoped >LARGE_FROM peaks are purged, and shared-cgroup samplers omit peak everywhere."""
    import xml.etree.ElementTree as ET

    f = "tests/test_setup_cold.py"
    record = {
        f"{f}::test_0": [10.0, 20.0, 600_000_000, "task"],
        f"{f}::test_1": [10.0, 20.0, 4_800_000_000],
        f"{f}::test_2": [10.0, 150.0, 15_548_448_768],
        f"{f}::test_3": [10.0, None, 6_000_000_000, "task"],
        **{f"tests/test_drift.py::test_{i}": [2.0, 2.0, 400_000_000] for i in range(20)},
        **{f"tests/test_redist.py::test_{i}": [10.0, 140.0, 400_000_000] for i in range(8)},
        **{f"tests/test_mixed_cold.py::test_{i}": [100.0, 140.0, 4_800_000_000] for i in range(8)},
        **{f"tests/test_recalled_cold.py::test_{i}": [100.0, 140.0, 4_000_000_000, "task"] for i in range(8)},
    }
    kept = {node: ci.session.warm_cold(val)[0] for node, val in record.items()}
    recalled_own = [
        ET.Element("testcase", classname="tests.test_recalled_cold", name=f"test_{i}", time="162.5")
        for i in (2, 3)
    ]
    recalled_done = {f"tests/test_recalled_cold.py::test_{i}": 162.5 for i in (0, 1)}
    recalled_payload = ci.running.row_tests("tests/test_recalled_cold.py", recalled_own, recalled_done)
    assert recalled_payload["attempt_test_seconds"] == 325.0
    rows = {
        f: [
            {
                "name": f"3.12:{f}", "exitCode": 0,
                "tests": {f"{f}::test_0": 26.0, f"{f}::test_1": 70.0, f"{f}::test_2": 40.0,
                          f"{f}::test_3": 12.0},
                "cold": [f"{f}::test_0", f"{f}::test_1", f"{f}::test_2", f"{f}::test_3"],
                "peak": 15_800_000_000, "peak_scope": "task", "cached": "stale-gha-key",
            },
            {
                "name": f"3.12:{f}#1/2", "exitCode": 0,
                "tests": {f"{f}::test_0": 26.0, f"{f}::test_1": 70.0, f"{f}::test_2": 40.0,
                          f"{f}::test_3": 12.0},
                "cold": [f"{f}::test_0", f"{f}::test_1", f"{f}::test_2", f"{f}::test_3"],
                "peak": 15_548_448_768,
            },
        ],
        "tests/test_drift.py": [{
            "name": "3.12:tests/test_drift.py", "exitCode": 0,
            "tests": {f"tests/test_drift.py::test_{i}": 15.0 for i in range(20)},
            "cold": [f"tests/test_drift.py::test_{i}" for i in range(20)],
        }],
        "tests/test_redist.py": [
            {
                "name": "3.12:tests/test_redist.py#1/2", "exitCode": 0, "seconds": 720.0,
                "tests": {f"tests/test_redist.py::test_{i}": 180.0 for i in range(4)},
                "cold": [f"tests/test_redist.py::test_{i}" for i in range(4)],
                "peak": 800_000_000, "peak_scope": "task",
            },
            {
                "name": "3.12:tests/test_redist.py#2/2", "exitCode": 0, "seconds": 400.0,
                "tests": {f"tests/test_redist.py::test_{i}": 100.0 for i in range(4, 8)},
                "cold": [f"tests/test_redist.py::test_{i}" for i in range(4, 8)],
                "peak": 800_000_000, "peak_scope": "task",
            },
        ],
        "tests/test_mixed_cold.py": [
            {
                "name": "3.12:tests/test_mixed_cold.py#1/2", "exitCode": 0, "seconds": 700.0,
                "tests": {f"tests/test_mixed_cold.py::test_{i}": 162.5 for i in range(4)},
                "cold": [f"tests/test_mixed_cold.py::test_{i}" for i in range(4)],
                "peak": 4_000_000_000, "peak_scope": "task",
            },
            {
                "name": "3.12:tests/test_mixed_cold.py#2/2", "exitCode": 0, "seconds": 450.0,
                "tests": {f"tests/test_mixed_cold.py::test_{i}": 100.0 for i in range(4, 8)},
                "peak": 4_000_000_000, "peak_scope": "task",
            },
        ],
        "tests/test_recalled_cold.py": [
            {
                "name": "3.12:tests/test_recalled_cold.py#1/2", "exitCode": 0, "seconds": 375.0,
                **recalled_payload,
                "cold": [f"tests/test_recalled_cold.py::test_{i}" for i in range(4)],
                "peak": 4_000_000_000, "peak_scope": "task",
            },
            {
                "name": "3.12:tests/test_recalled_cold.py#2/2", "exitCode": 0, "seconds": 450.0,
                "tests": {f"tests/test_recalled_cold.py::test_{i}": 100.0 for i in range(4, 8)},
                "peak": 4_000_000_000, "peak_scope": "task",
            },
        ],
    }
    folded = ci.fold.entries(ci.session, record, kept, rows, ci.grading.owning, target=480.0, cuts=ci.cuts)
    assert ci.session.warm_cold(folded[f"{f}::test_0"])[1] == 20.0
    assert ci.session.warm_cold(folded[f"{f}::test_1"])[1] == 70.0
    assert ci.session.warm_cold(folded[f"{f}::test_2"])[1] == 40.0
    assert ci.session.warm_cold(folded[f"{f}::test_3"])[1] == 12.0
    # Un-scoped legacy >5 GiB peak purged, task-scoped >5 GiB peak kept, un-scoped verdict peak ignored.
    assert ci.session.peak(folded[f"{f}::test_0"]) == 600_000_000
    assert ci.session.peak(folded[f"{f}::test_2"]) is None
    assert ci.session.peak(folded[f"{f}::test_3"]) == 6_000_000_000
    assert ci.session.peak(folded["tests/test_redist.py::test_0"]) == 800_000_000
    assert ci.session.peak_scoped(folded["tests/test_redist.py::test_0"]) is True
    assert ci.session.peak(folded["tests/test_mixed_cold.py::test_0"]) == 4_000_000_000
    assert ci.session.peak_scoped(folded["tests/test_mixed_cold.py::test_0"]) is True
    assert [ci.session.warm_cold(folded[f"tests/test_mixed_cold.py::test_{i}"])[1] for i in range(4)] == (
        [162.5] * 4
    )
    assert [
        ci.session.warm_cold(folded[f"tests/test_recalled_cold.py::test_{i}"])[1] for i in range(4)
    ] == [162.5] * 4
    assert all(ci.session.warm_cold(folded[f"tests/test_drift.py::test_{i}"])[1] == 15.0 for i in range(20))
    # Equal-total cold redistribution (`140*8` -> `180*4 + 100*4`) refreshes stale 2-way cut idempotently.
    assert [ci.session.warm_cold(folded[f"tests/test_redist.py::test_{i}"])[1] for i in range(8)] == (
        [180.0] * 4 + [100.0] * 4
    )
    assert ci.fold.entries(
        ci.session, folded, kept, rows, ci.grading.owning, target=480.0, cuts=ci.cuts,
    ) == folded
    _assert_task_peak_attestation(ci, tmp_path, monkeypatch)


def _assert_task_peak_attestation(ci, tmp_path, monkeypatch) -> None:
    """Affirmative worker attestation (`DEW_TASK_CGROUP=1`) is required for `task_peak` and
    `peak_scope='task'`; unset omits peak everywhere."""
    from types import SimpleNamespace

    fake_cg = SimpleNamespace(own=lambda _root: "cg", memory_peak=lambda _cg: 15_800_000_000)
    written(tmp_path, {"test_shared_peak.py": "def test_ok():\n    pass\n"})
    try:
        out_unattested = tmp_path / "unattested.json"
        out_fleet = tmp_path / "fleet.json"
        with monkeypatch.context() as mp:
            mp.setattr(ci.host, "cgroups", lambda: fake_cg)
            mp.delenv("DEW_TASK_CGROUP", raising=False)
            assert ci.progress.task_peak(ci.host) is None
            ci.task("3.12", ["tests/test_shared_peak.py"], "", out_unattested, 120.0, cache="off")
            mp.setenv("DEW_TASK_CGROUP", "1")
            assert ci.progress.task_peak(ci.host) == 15_800_000_000
            ci.task("3.12", ["tests/test_shared_peak.py"], "", out_fleet, 120.0, cache="off")
        unattested_row = json.loads(out_unattested.read_text())["rows"][0]
        fleet_row = json.loads(out_fleet.read_text())["rows"][0]
        assert "peak" not in unattested_row and "peak_scope" not in unattested_row
        assert fleet_row["peak"] == 15_800_000_000 and fleet_row["peak_scope"] == "task"
    finally:
        (tmp_path / "tests/test_shared_peak.py").unlink(missing_ok=True)


def test_a_file_is_cut_by_its_measured_groups_its_record_or_its_whole_runs_pace(
        ci, tmp_path, monkeypatch, capsys):
    """A file of twelve 10 s tests at a 100 s target: a cut more than twice as fine as its seconds need is cut
    afresh into the fewest groups (`cuts.split`; 3,401 groups ran a median 26 to 70 s against 240 s), one
    within twice is kept (test_step_memory recut to fewer groups ran past the cap); a cut some groups of which
    went unmeasured keeps its cut, the rest imputed at the measured pace (`cuts.imputed_cut`); a file no run
    measured is cut by its record; one measured whole is cut at its pace, its excess no group's setup."""
    written(tmp_path, {"test_heavy.py": "".join(f"def test_{index}():\n    pass\n" for index in range(12))})
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/test_heavy.py::test_{index}": [10.0, None, 0] for index in range(12)}))
    interpreter(tmp_path, "3.12")

    def cut(rows: dict[str, float]) -> list[tuple[str, float]]:
        return [(entry["split"], entry["weight"]) for entry in ci.plan(100.0, {"rows": rows})
                if entry["python"] == "3.12" and entry["tests"] == "tests/test_heavy.py"]

    def groups(count: int, each: float) -> list[float]:
        return [weight for _, weight in cut({f"3.12:tests/test_heavy.py#{group}/{count}": each
                                             for group in range(1, count + 1)})]

    assert groups(12, 20.0) == [60.0] * 4
    assert len(groups(12, 40.0)) == 12
    assert len(groups(4, 60.0)) == 4
    assert cut({f"3.12:tests/test_heavy.py#{group}/4": 60.0 for group in range(1, 4)}) == [
        (f"{group}/4", 60.0) for group in range(1, 5)]
    assert cut({}) == [("1/2", 60.0), ("2/2", 60.0)]
    assert [weight for _, weight in cut({"3.12:tests/test_heavy.py": 480.0})] == [80.0] * 6

    # Recorded cold durations floor warm fleet measures so a file that ran warm within the target is still
    # split and weighed for cold runs (both whole-file and warm-cut timings), light cold files do not
    # over-pack together, and a sharded check-1 site's cold entry never inflates its file's own row.
    written(tmp_path, {
        "test_light_cold_a.py": "def test_a():\n    pass\n",
        "test_light_cold_b.py": "def test_b():\n    pass\n",
        "test_site_only.py": SITE,
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps({
        **{f"tests/test_heavy.py::test_{index}": [5.0, 30.0, 0] for index in range(12)},
        "tests/test_light_cold_a.py::test_a": [20.0, 80.0, 0],
        "tests/test_light_cold_b.py::test_b": [20.0, 80.0, 0],
        "tests/test_site_only.py::test_light": [1.0, None, 0],
        "tests/test_site_only.py::test_site": [10.0, 400.0, 0],
    }))
    warm_whole = {
        "files": {
            "3.12:tests/test_heavy.py": 60.0,
            "3.12:tests/test_light_cold_a.py": 20.0,
            "3.12:tests/test_light_cold_b.py": 20.0,
            "3.12:tests/test_site_only.py": 1.0,
        },
    }
    plan_whole = [entry for entry in ci.plan(100.0, warm_whole) if entry["python"] == "3.12"]
    heavy_whole = [(e["split"], e["weight"]) for e in plan_whole if e["tests"] == "tests/test_heavy.py"]
    assert heavy_whole == [(f"{group}/4", 90.0) for group in range(1, 5)]
    light_bins = [
        e for e in plan_whole
        if "3.12:tests/test_light_cold_a.py" in e.get("rows", ())
        or "3.12:tests/test_light_cold_b.py" in e.get("rows", ())
    ]
    assert len(light_bins) == 2 and all(e["weight"] >= 80.0 for e in light_bins)
    site_own = next(e for e in plan_whole if "3.12:tests/test_site_only.py" in e.get("rows", ()))
    assert site_own["split"] == "" and site_own["weight"] < 100.0
    assert cut({"3.12:tests/test_heavy.py#1/2": 30.0, "3.12:tests/test_heavy.py#2/2": 30.0}) == [
        (f"{group}/4", 90.0) for group in range(1, 5)
    ]
    assert cut({f"3.12:tests/test_heavy.py#{group}/3": 20.0 for group in range(1, 4)}) == [
        (f"{group}/3", 120.0) for group in range(1, 4)
    ]

    # Even at the 675 s wall budget (where KEPT * target = 1,012.5 s > 900 s WALL_CAP), an old 2-group warm
    # cut whose cold groups would weigh 960 s each must recut within the wall budget.
    written(tmp_path, {
        "test_wide_cold.py": "".join(f"def test_{index}():\n    pass\n" for index in range(24)),
    })
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {f"tests/test_wide_cold.py::test_{index}": [10.0, 80.0, 0] for index in range(24)}))
    wide_cut = [
        (e["split"], e["weight"])
        for e in ci.plan(675.0, {"rows": {"3.12:tests/test_wide_cold.py#1/2": 120.0,
                                          "3.12:tests/test_wide_cold.py#2/2": 120.0}})
        if e["python"] == "3.12" and e["tests"] == "tests/test_wide_cold.py"
    ]
    assert wide_cut == [(f"{group}/3", 640.0) for group in range(1, 4)]
    _assert_cold_setup_and_census_cuts(ci, tmp_path, monkeypatch, capsys)


def test_a_site_whose_last_run_drew_warm_is_cut_by_the_slower_of_its_runs_rates(ci):
    """Units are priced at the slower of their span's rate, one run's, and the site's (`Cost.unit_at`): a cut
    by the last run's warm spans drew test_algebra_laws' units 27 to 67 cold at 949 s, past the cap."""
    Cost, Mark = ci.costs.Cost, ci.costs.Mark
    planned = Cost(17.27, 19.77, ((0, 28, 23.61), (28, 56, 16.58), (56, 82, 15.33), (82, 106, 24.62),
                                  (106, 120, 19.77)))
    cold = Cost(19.09, 19.77, ((0, 27, 16.59), (27, 67, 22.89), (67, 99, 17.17), (99, 120, 18.49)))
    spans = spans_of(ci, Mark(units=120, per_task=6, line=1, timed=120), planned, 480.0, 1.0, 675.0)
    assert all(planned.seconds(start, stop) <= 675.0 for start, stop in spans)
    assert max(cold.seconds(start, stop) for start, stop in spans) <= ci.session.WALL_CAP


def test_a_sites_heavy_units_are_a_task_alone_and_its_light_ones_merge_by_each_spans_own_cost(ci):
    """Each measured span is cut at its own rate (`unit-<start>-<stop>`, `Cost.cut`), its per_task a ceiling:
    a heavy place a task alone, three light ones a task, where the median rate held every task to three, the
    heavy ones' 580 s; a span past the bound draws its units alone, never swinging; a weighed
    check's spans are its own."""
    timings = {"site.setup": 10.0, "site.unit": 60.0,
               **{f"site.unit-{unit}-{unit + 1}": 190.0 for unit in range(3)},
               **{f"site.unit-{start}-{start + 3}": 60.0 for start in range(3, 18, 3)}}
    cost = ci.costs.recorded("site", timings, weighed=False)
    mark = ci.costs.Mark(units=18, per_task=6, line=1, timed=18)
    spans = spans_of(ci, mark, cost, 120.0)
    assert spans == [(0, 1), (1, 2), (2, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 18)]
    assert max(cost.seconds(start, stop) for start, stop in spans) <= 120.0 * ci.costs.SITE_TARGETS
    assert spans_of(ci, mark, ci.costs.Cost(10.0, 60.0), 120.0)[0] == (0, 3)
    swung = ci.costs.recorded("site", {"site.setup": 10.0, "site.unit": 60.0, "site.unit-0-2": 125.0,
                                       "site.unit-2-3": 60.0}, weighed=False)
    assert swung.cut(0, 3, 6, 240.0) == [(0, 1), (1, 2), (2, 3)]
    weighed = ci.costs.recorded("site", {**timings, "site.weighed_unit": 30.0}, weighed=True)
    assert weighed is not None and weighed.spans == ()


def test_a_site_whose_map_tasks_drew_one_unit_each_is_cut_no_finer_than_it_declares(ci):
    """A site no task of two units or more measured keeps its declared cut (`Cost.told`): a one-unit task's
    first draw holds what it paid once, and a cut of one never measures a later draw again (128 one-seed tasks
    took 8.8 of 38 task-hours). Measured at the declared cut it is cut by that rate, finer where
    heavy; one-unit fits tell no rate; a cost of no span of its own is cut by its rate."""
    def paid(task: tuple[int, int], before: float, draws: float, first: float, compiled: float) -> dict:
        return drawn(task, before=before, draws=draws, first=first, compiled=compiled, weighing=0.0)

    def cut(timings: dict) -> set[int]:
        cost = timings if isinstance(timings, ci.costs.Cost) else ci.costs.recorded("site", timings,
                                                                                   weighed=False)
        return {stop - start for start, stop in spans_of(ci, mark, cost, 120.0)}

    def tasks(width: int, before: float, draws: float, first: float, compiled: float) -> dict:
        return ci.costs.timed("site", [paid((seed, min(seed + width, 128)), before, draws, first, compiled)
                                       for seed in range(0, 128, width)], units=128)

    mark = ci.costs.Mark(units=128, per_task=8, line=1, timed=128)
    assert cut(tasks(1, 27.0, 466.0, 466.0, 37.0)) == {8}
    assert cut(tasks(8, 27.0, 488.0, 466.0, 37.0)) == {8}
    assert max(cut(tasks(8, 10.0, 244.0, 223.0, 37.0))) == 3
    assert max(cut(tasks(3, 10.0, 229.0, 223.0, 37.0))) == 3
    assert cut(tasks(8, 10.0, 460.0, 40.0, 30.0)) == {4}
    assert cut(ci.costs.fitted([(1, 493.0)] * 16)) == {8}
    assert max(cut({"site.setup": 10.0, "site.unit": 60.0})) == 3


def test_a_told_sites_tasks_draw_past_their_declared_count_what_the_slowest_class_fits(ci):
    """A told site draws past its declared count what fits two targets on the slowest class serving it,
    `pace` times its seconds (`costs.slowest`); its declared count or fewer is cut by its seconds alone,
    never finer for a slower class."""
    mark = ci.costs.Mark(units=64, per_task=4, line=1, timed=64)
    light = ci.costs.Cost(10.0, 5.0)
    assert spans_of(ci, mark, light, 120.0, 1.0) == [(0, 46), (46, 64)]
    assert spans_of(ci, mark, light, 120.0, 2.0) == [(0, 22), (22, 44), (44, 64)]
    assert all(light.seconds(start, stop) * 2.0 <= 120.0 * ci.costs.SITE_TARGETS
               for start, stop in spans_of(ci, mark, light, 120.0, 2.0))
    assert spans_of(ci, mark, ci.costs.Cost(10.0, 50.0), 120.0, 2.0) == ci.costs.evenly(0, 64, 4)


def test_the_slowest_class_paces_a_site_against_the_class_most_tasks_ran_on_and_its_inline_run(
        ci, tmp_path, monkeypatch):
    """The slowest class's pace is its tasks' seconds over the same sites' and counts' on the class that ran
    the most sites' tasks (`costs.slowest`), which no name fixes; a site's inline run reports its seconds as
    that class would take them (`costs.on_slowest`), so a fast class never clears it."""
    def timings(common: str, other: str, ratio: float) -> dict[str, float]:
        found = {}
        for index, base in enumerate((40.0, 60.0, 90.0)):
            found.update(ci.costs.timed(f"site{index}", [
                drawn((0, 4), before=5.0, draws=base - 5.0, host=common),
                drawn((4, 8), before=5.0, draws=base - 5.0, host=common),
                *([drawn((8, 12), before=5.0, draws=base * ratio - 5.0, host=other)] if index < 2 else [])],
                units=12))
        return found

    assert ci.costs.slowest(timings("AuthenticAMD-25-17", "AuthenticAMD-25-1", 2.0)) == 2.0
    assert ci.costs.slowest(timings("AuthenticAMD-25-1", "AuthenticAMD-25-17", 0.5)) == 1.0
    assert ci.costs.slowest({}) == 1.0
    inline = {}
    for index, base in enumerate((40.0, 60.0)):
        inline.update(ci.costs.timed(f"site{index}", [
            drawn((0, 4), before=5.0, draws=base - 5.0, host="fast"),
            drawn((4, 8), before=5.0, draws=2 * base - 5.0, host="slow")], units=8))
    files = tmp_path / "files"
    files.mkdir()
    (files / "timings.json").write_text(json.dumps({"files": inline}))
    monkeypatch.setenv("ARMADA_FILES", str(files))
    site = ci.invocation.SITE.fullmatch("test_site.inline")
    task = ci.run_keys.site_task("3.12", "tests/test_x.py", "test_site")
    for host, reported in (("fast", 400.0), ("slow", 200.0), ("unseen", 400.0)):
        monkeypatch.setattr(ci.run_keys, "cpu_class", lambda host=host: host)
        said = ci.running.judging("3.12", "tests/test_x.py", site, "row", 200.0)
        assert said["timings"][ci.costs.costed(task, ci.costs.INLINE)] == reported, host


def test_a_heavy_site_cut_to_units_alone_keeps_its_told_rate_and_its_cut(ci):
    """A site whose declared task measured each unit past two targets is cut to units alone; their one-unit
    records tell no rate, so its judge keeps the rate its plan read (`costs.kept_told`), never swinging back;
    a site never told keeps its declared cut."""
    def paid(task: tuple[int, int], draws: float) -> dict:
        return drawn(task, before=10.0, draws=draws, first=150.0, compiled=0.0, weighing=0.0)

    mark = ci.costs.Mark(units=4, per_task=4, line=1, timed=4)

    def cut(timings: dict[str, float]) -> list[tuple[int, int]]:
        return spans_of(ci, mark, ci.costs.recorded("site", timings, weighed=False), 120.0)

    declared = ci.costs.timed("site", [paid((0, 4), 600.0)], units=4)
    alone = ci.costs.timed("site", [paid((unit, unit + 1), 150.0) for unit in range(4)], units=4)
    assert cut(declared) == cut(ci.costs.kept_told("site", alone, declared)) == [(0, 1), (1, 2), (2, 3),
                                                                                (3, 4)]
    assert cut(ci.costs.kept_told("site", alone, {})) == [(0, 4)]


def test_a_site_whose_draws_read_the_algebras_store_draws_past_its_declared_count_only_by_its_cold_rate(ci):
    """A site whose draws read stored derivations expands past its declared count only within the cold bound
    (`Cost.cold_untold`: `COLD_SETUP_SHARE` of the budget for setup and `COLD_UNIT_FACTOR` its warm draws)
    until a cold run tells its cold rate (`Cost.cold`), kept through warm runs after (`costs.kept_cold`): a
    warm-cut task drew cold for 1,594 CPU-s. Cold-untold sites of small declared cuts expand past them, every
    task within the cap at their measured cold setup and 2.4x draw rate, and a slow class scales the bound."""
    def timed(draws: float, hits: int, misses: int) -> dict[str, float]:
        return ci.costs.timed("site", [drawn((start, start + 3), before=7.4, draws=draws, stored_hits=hits,
                                             stored_misses=misses) for start in range(0, 60, 3)], units=60)

    mark = ci.costs.Mark(units=60, per_task=3, line=1, timed=60)

    def cut(timings: dict[str, float]) -> list[tuple[int, int]]:
        return spans_of(ci, mark, ci.costs.recorded("site", timings, weighed=False), 480.0, 1.0, 675.0)

    warm = timed(40.0, 120, 0)
    warm_cost = ci.costs.recorded("site", warm, weighed=False)
    assert warm_cost is not None and warm_cost.cold_untold
    elevens = [(0, 11), (11, 22), (22, 33), (33, 44), (44, 55), (55, 60)]
    assert cut(warm) == elevens
    assert ci.costs.inline_seconds(mark, {False: warm_cost, True: None}, 5.0) is None
    assert cut(timed(40.0, 0, 0)) == [(0, 50), (50, 60)]
    cold = timed(84.0, 10, 110)
    assert cut(cold) == cut(ci.costs.kept_cold("site", warm, cold)) == [(0, 23), (23, 46), (46, 60)]
    warm_fit = ci.costs.fitted([(10, 134.0)] * 6)
    assert warm_fit is not None and warm_fit.cold_untold
    assert spans_of(ci, mark, warm_fit, 480.0, 1.0, 675.0) == elevens
    slow_fit = ci.costs.fitted([(10, 3500.0)] * 6)
    assert max(b - a for a, b in spans_of(ci, mark, slow_fit, 480.0, 1.0, 675.0)) == 1

    def held(units: int, per_task: int, cost, cold, pace: float = 1.0) -> list[tuple[int, int]]:
        spans = spans_of(ci, ci.costs.Mark(units=units, per_task=per_task, line=1, timed=units), cost, 480.0,
                         pace, 675.0)
        assert all(cold.seconds(a, b) < 675.0 for a, b in spans)
        return spans

    # Measured cases: mosaic fp32 forward (multi- and single-size fits), recurrence chunk, selective 48-token,
    # loop decoding-coda (single-size fit), mixers packed row, each at its observed cold setup and draw rate.
    fifteens = [(0, 15), (15, 30), (30, 45), (45, 60), (60, 64)]
    mosaic_cold = ci.costs.Cost(setup=286.0, unit=22.7)
    two_sizes = ci.costs.fitted([(51, 494.0), (13, 117.0)])
    assert two_sizes.cold_untold and held(64, 4, two_sizes, mosaic_cold) == fifteens
    single = ci.costs.fitted([(64, 611.0)])
    assert single.cold_untold and single.setup == 0.0 and held(64, 4, single, mosaic_cold) == fifteens
    chunk = ci.costs.Cost(setup=108.0, unit=3.3, lookups=1.0, cold=None)
    assert held(64, 4, chunk, ci.costs.Cost(setup=108.0, unit=3.3 * 2.4)) == [(0, 45), (45, 64)]
    selective = ci.costs.Cost(setup=32.0, unit=3.1, lookups=1.0, cold=None)
    assert held(8, 2, selective, ci.costs.Cost(setup=32.0, unit=3.1 * 2.4)) == [(0, 8)]
    loop_fit = ci.costs.fitted([(16, 215.0)])
    assert loop_fit.cold_untold and loop_fit.setup == 0.0
    cold = ci.costs.Cost(setup=210.0, unit=0.5 * 2.4)
    assert len(held(64, 8, loop_fit, cold)) < len(ci.costs.evenly(0, 64, 8))
    mixers = ci.costs.Cost(setup=31.1, unit=6.1, lookups=1.0, cold=None)
    mixers_cold = ci.costs.Cost(setup=71.0, unit=6.1 * 2.4)
    assert held(64, 8, mixers, mixers_cold) == [(0, 24), (24, 48), (48, 64)]
    assert held(64, 8, mixers, mixers_cold, 2.0) == [(0, 12), (12, 24), (24, 36), (36, 48), (48, 60),
                                                     (60, 64)]
    heavy_setup = ci.costs.Cost(setup=400.0, unit=1.0, lookups=1.0, cold=None)
    assert spans_of(ci, ci.costs.Mark(units=64, per_task=8, line=1, timed=64), heavy_setup, 480.0, 2.0,
                    675.0) == ci.costs.evenly(0, 64, 8)


def test_a_sites_cost_counts_what_its_draws_paid_once_with_its_setup(ci):
    """A map task's record says its first draw's seconds, the compiles JAX reported in it and its weighed
    check's weighing; the site's cost counts what the draws paid once with the setup, a unit a later draw's
    (`costs.timed`; read as draws, a 300 s compile cut tasks to one unit, each paying it again). A one-unit
    task tells its draw from JAX's compile seconds; one whose compiles are its whole draw keeps it."""
    found = ci.costs.timed("task", [
        drawn((0, 5), before=60.0, draws=340.0, first=300.0, compiled=280.0, weighing=0.0),
        drawn((5, 6), before=60.0, draws=310.0, first=310.0, compiled=300.0, weighing=0.0),
        drawn((20, 24), before=50.0, draws=100.0, first=40.0, compiled=25.0, weighing=30.0)], units=20)
    assert found == {"task.setup": 355.0, "task.weighed_setup": 110.0, "task.unit": 10.0,
                     "task.weighed_unit": 10.0, "task.unit-0-5": 10.0, "task.unit-5-6": 10.0,
                     "task.weighed_unit-20-24": 10.0}
    weighed = ci.costs.recorded("task", found, weighed=True)
    assert (weighed.setup, ci.costs.recorded("task", found, weighed=False).setup) == (110.0, 355.0)
    unweighed = {"task.setup": 355.0, "task.weighed_unit": 10.0}
    assert ci.costs.recorded("task", unweighed, weighed=True).setup == 355.0
    first_alone = drawn((0, 1), before=60.0, draws=310.0, first=310.0, compiled=310.0, weighing=0.0)
    assert ci.costs.timed("task", [first_alone], units=20) == {
        "task.setup": 60.0, "task.unit": 310.0, "task.unit-0-1": 310.0}


def test_a_map_tasks_record_says_its_first_draw_the_compiles_within_it_and_each_arms_seconds(monkeypatch,
                                                                                            tmp_path):
    """A check-1 site run as a map task writes its first draw's seconds and the compiles JAX reported in it,
    so `costs.timed` charges a unit less than draws over units, and each arm's seconds over its draws and its
    first; at a site of followed roundings Dew's run is charged to Dew's arm and each decision set's truth to
    the truth, each arm's seconds holding at least what its runs waited."""
    import time

    import jax
    import jax.numpy as jnp
    import numpy as np
    from arm_forms import as_given
    from check1_wire import DRAWS, RECORDS
    from reference_error import Followed, Rounded, assert_as_exact
    from tool_support import load

    def records(where: Path) -> dict:
        (record,) = (json.loads(path.read_text()) for path in where.rglob("*.seconds.json"))
        return record

    def draw(seed):
        rng = np.random.default_rng([0x5492, seed])
        return rng.standard_normal((4, 16)).astype(np.float32), rng.standard_normal(16).astype(np.float32)

    monkeypatch.setenv(DRAWS, "0:8")
    (tmp_path / "compiled").mkdir()
    monkeypatch.setenv(RECORDS, str(tmp_path / "compiled"))
    assert_as_exact(jax.jit(lambda x, w: jnp.tanh(x) @ w), jax.jit(lambda x, w: jnp.dot(jnp.tanh(x), w)),
                    draw, "a site compiled in its first draw", seeds=8)
    record = records(tmp_path / "compiled")
    assert 0 < record["compiled"] <= record["first"] <= record["draws"]
    assert set(record["arms"]) == set(record["arms_first"]) >= {"truth", "dew", "reference"}
    assert sum(record["arms"].values()) <= record["draws"]
    assert all(0 < record["arms_first"][arm] <= record["arms"][arm] for arm in record["arms"])
    costs = load("costs", "tools/armada")
    found = costs.timed("task", [costs.Drawn(**{word: record[word] for word in costs.Drawn.__annotations__
                                                if word in record})], units=8)
    assert found["task.unit"] < record["draws"] / 8

    waits = {"dew": 0.01, "reference": 0.01, "truth": 0.05}

    def rounding(values):
        return np.asarray(values, np.float32).astype(np.float16).astype(np.float32)

    def arm(name: str):
        def run(x):
            time.sleep(waits[name])
            return Rounded({"output": 2 * rounding(x), "rounded": np.asarray(x, np.float32)},
                           {"q": rounding(x)})
        return as_given(run)

    def truth(decisions, x):
        time.sleep(waits["truth"])
        return {"output": 2 * np.asarray(decisions["q"], np.float64), "rounded": np.asarray(x, np.float64)}

    (tmp_path / "followed").mkdir()
    monkeypatch.setenv(RECORDS, str(tmp_path / "followed"))
    assert_as_exact(arm("dew"), arm("reference"),
                    lambda seed: (np.random.default_rng([0x15203, seed]).standard_normal(64)
                                  .astype(np.float32),),
                    "a followed site's arms timed", seeds=8,
                    followed=Followed(as_given(truth), lambda judged: {"q": rounding(judged["rounded"])}))
    record = records(tmp_path / "followed")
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
"""A test whose parameters are generated, one marked from the module's CHECK1_SHARDS literal."""


def test_a_generated_cell_is_a_site_its_files_check1_shards_literal_declares(ci, tmp_path, monkeypatch,
                                                                           capsys):
    """A generated parameter marked from the file's `CHECK1_SHARDS` literal is a site of its own, its counts
    and line the literal's; an id the plan cannot name, counts but seeds and per_task, or a mark whose counts
    are not drawn from the literal (a test left unrun) refuses the file, as the commit's own source
    (`session.Unplannable`): a plan exits PLAN_REFUSED with the refusal's text, which a train grades as the
    commit's red rather than its machine's (2026-12-16: a mark the planner could not read held three trains
    as infra)."""
    written(tmp_path, {"test_site.py": GENERATED})
    assert ci.sites("tests/test_site.py") == {
        "test_form[heavy-one]": ci.costs.Mark(units=staged_units(128), per_task=16, line=2, timed=128,
                                              check1=True, looks=looks(128))}
    judges = [entry for entry in ci.plan(30.0, {}) if entry["python"] == "3.12" and "after" in entry]
    assert [entry["split"] for entry in judges] == ["test_form[heavy-one]"]
    for entry in ('"test_form[heavy one]": {"seeds": 128, "per_task": 16}',
                  '"test_form[heavy-one]": {"seeds": 128, "per_task": 16, "units": 4}',
                  '"test_form[heavy-one]": {"seeds": 0, "per_task": 16}',
                  '**{"test_form[heavy-one]": {"seeds": 128, "per_task": 16}}',
                  '5: {"seeds": 128, "per_task": 16}', '[1]: {"seeds": 128, "per_task": 16}'):
        written(tmp_path, {"test_site.py": GENERATED.replace(
            '"test_form[heavy-one]": {"seeds": 128, "per_task": 16}', entry)})
        with pytest.raises(ci.session.Unplannable):
            ci.plan(30.0, {})
    written(tmp_path, {"test_site.py": "import pytest\nCHECK1_SHARDS = {}\n\n\n"
                                       "@pytest.mark.check1_shards(**{'seeds': 128, 'per_task': 16})\n"
                                       "def test_unplanned():\n    assert False\n"})
    with pytest.raises(ci.session.Unplannable):
        ci.plan(30.0, {})
    # A mark whose own map tasks pass what one judges' job takes (`costs.MAX_INPUTS`) is refused alike.
    written(tmp_path, {"test_site.py": GENERATED})
    over = ci.costs.MAX_INPUTS + 1
    written(tmp_path, {"test_over.py": "import pytest\n\n\n"
                                       f"@pytest.mark.shards(units={over}, per_task=1)\n"
                                       "def test_over():\n    pass\n"})
    with pytest.raises(ci.session.Unplannable):
        ci.plan(30.0, {})
    (tmp_path / "tests/test_over.py").unlink()
    written(tmp_path, {"test_site.py": "import pytest\nCHECK1_SHARDS = {}\n\n\n"
                                       "@pytest.mark.check1_shards(**{'seeds': 128, 'per_task': 16})\n"
                                       "def test_unplanned():\n    assert False\n"})
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["ci.py", "plan", "--target=30", f"--timings={tmp_path / 'none.json'}"])
    assert ci.main() == ci.PLAN_REFUSED
    assert not capsys.readouterr().out


def test_a_map_task_draws_into_the_artifacts_armada_names_it_and_exits_1_where_its_draws_fail(
        ci, tmp_path, monkeypatch):
    """A map task draws its seeds into ARMADA_ARTIFACTS; one whose draws fail writes its red row and exits
    1."""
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
    """Check 1 itself as tasks run it: a product on par, 80 seeds 40 a map task, plans two map tasks drawing
    into their artifacts and a judge that pools its inputs (ARMADA_INPUTS) and passes, timing beside its
    pooling (`costs.JUDGED`) what its map tasks paid before their first draw and each unit (`site_costs`) and
    naming the class its draws ran on; the file's own row runs the rest; a pool missing a map task's seeds is
    refused."""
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
    row = judge_pool(ci, monkeypatch, out, judge, [entries[name] for name in judge["after"]], inputs=inputs)
    assert [(found["name"], found["exitCode"], sorted(found["tests"])) for found in (own, row)] == [
        ("3.12:tests/test_site.py", 0, ["tests/test_site.py::test_light"]),
        ("3.12:tests/test_site.py#test_site", 0, ["tests/test_site.py::test_site"])]
    from map_judge import HOST

    spans = [entries[name]["split"].rpartition(".draws-")[2].split("-") for name in judge["after"]]
    words = {"setup", "unit", ci.costs.JUDGED,
             *(ci.costs.span_word(int(start), int(stop), weighed=False) for start, stop in spans),
             *(ci.costs.took_word(int(stop) - int(start), HOST.cpu_class(), weighed=False)
               for start, stop in spans)}
    costs = {key: seconds for key, seconds in row["timings"].items() if key != row["name"]}
    assert sorted(costs) == sorted(ci.costs.costed(site_task(ci), word) for word in words)
    assert all(seconds > 0 for seconds in costs.values()), costs
    assert row["draw_classes"] == [ci.run_keys.cpu_class()]
    shutil.rmtree(inputs / "job/0")
    row = judge_pool(ci, monkeypatch, out, judge, [], inputs=inputs)
    assert (row["name"], row["exitCode"], failure(row)) == ("3.12:tests/test_site.py#test_site", 1,
                                                            "PoolRefused")


def judge_pool(ci, monkeypatch, out: Path, judge: dict, maps: list[dict], *,
               inputs: Path, judge_artifacts: Path | None = None, start_index: int = 0) -> dict:
    """Run `maps` into `inputs/job/<index>` from `start_index`, then `judge`: its row."""
    for index, entry in enumerate(maps, start=start_index):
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
"""Two sites of 16 seeds, a map task of 40 each: one on par, which its first stage decides, and a halved one,
whose judge asks for its second stage and fails it."""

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
"""`GATED`'s third site, whose error is about PARITY the reference's, spread by draw: check 1 leaves it
undecided (Inconclusive)."""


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
"""`SITE` whose test, given neither draws nor a pool, draws and judges every seed itself."""


def inline_timings(ci, test: str = "test_site", unit: float = 1.0, judged: float | None = 1.0,
                   told: bool = True, **more: float) -> dict:
    """Armada's file timings of `test`'s site as its judge reported its map tasks: a 10 s setup, `unit`
    seconds a unit (told by a task of two units or more where `told`), its pooling `judged`, and `more`
    words."""
    task = site_task(ci, test)
    files = {ci.costs.costed(task, "setup"): 10.0, ci.costs.costed(task, "unit"): unit,
             **({} if told else {ci.costs.costed(task, ci.costs.span_word(0, 1, weighed=False)): unit}),
             **({} if judged is None else {ci.costs.costed(task, ci.costs.JUDGED): judged}),
             **{ci.costs.costed(task, word): seconds for word, seconds in more.items()}}
    return {"files": files}


def site_tasks(ci, timings: dict) -> list[dict]:
    """The 3.12 plan's entries of the site under `timings`, its file's own row aside."""
    return [entry for entry in ci.plan(30.0, timings) if entry["python"] == "3.12"
            and entry["split"].startswith("test_site")]


def test_a_check1_site_whose_whole_run_fits_a_task_runs_inline_under_its_own_row(ci, tmp_path, monkeypatch):
    """A site whose every stage at its measured setup, unit and pooling fits the cap's budget on the slowest
    class (`costs.inline_seconds`) is one task, `<test>.inline`, its row the site's, keyed apart from its
    judge's, its maps' and a kept lookup, keeping the site's timings it does not observe (`keep`); it draws
    and judges every seed in one process and times its run under `costs.INLINE` beside the judge's seconds
    seeded once (`costs.seeded_judgement`); the file's own row leaves the site to it."""
    out = site_checkout(tmp_path, INLINE_SITE)
    task = site_task(ci)
    row_name = "3.12:tests/test_site.py#test_site"
    timings = {**inline_timings(ci, judged=None), "rows": {row_name: 4.0}}
    [inline] = site_tasks(ci, timings)
    assert (inline["name"], inline["split"], inline["rows"], inline["weight"], inline.get("after")) == (
        f"{task}-inline", "test_site.inline", [row_name], 34.0, None)
    assert inline["keep"] == [ci.costs.costed(task, "setup"), ci.costs.costed(task, "unit")]
    sharded = site_tasks(ci, {})
    kept = {"name": "kept", "tests": "tests/test_site.py#test_site@class:key", "split": "",
            "rows": inline["rows"], "cache": "on", "census": "0"}
    assert inline["key"] not in [entry["key"] for entry in ci.keyed([kept, *sharded])] and len(sharded) == 4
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
    assert row_of(out)["name"] == "3.12:tests/test_site.py"
    assert runs(tmp_path) == [1, 0, 0] and (tmp_path / "runs-inline").read_text() == "x"


@pytest.mark.parametrize("case", ["heavy", "untold", "unjudged", "long", "slow-inline", "shards"])
def test_a_site_whose_whole_run_may_not_fit_a_task_keeps_its_map_tasks_and_judge(ci, tmp_path, case):
    """A site keeps its map tasks and judge where its run inline is not known to fit: its file peaks past a
    medium container, a rate untold, its pooling unmeasured, its slow side past the budget, an inline run
    measured past it, or a `shards` test's own units; its judge keeps the site's recorded timings
    (`planning.kept_words`)."""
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
    task = site_task(ci)
    assert judge.get("keep") == ci.planning.kept_words(task, timings["files"])
    retained = {"files": {word: timings["files"][word] for word in judge["keep"]}}
    if case == "untold":
        rec = ci.costs.recorded(task, retained["files"], weighed=False)
        assert rec is not None and not rec.told
    assert not any(entry.get("inline") for entry in site_tasks(ci, retained))


def test_a_site_asks_for_its_later_draws_draws_them_first_once_asked_and_judges_inline_as_pooled(
        ci, tmp_path, monkeypatch, cache_worker):
    """Check 1 as armada runs it with the test cache on: a judge over its first stage passes where it decides
    (`check1_stop` its first look), and where it finds something asks for the later draws (`ask_later`, seeds
    16 to 80) and is red asking (armada's `more`); the judge over every seed fails as one that drew them all.
    The next plan of its changed file draws the asked site's later draws in its first wave (`stopped_sites`),
    whose judge asks nothing and judges alike; a site its first look decided keeps its later ones later. Each
    site run inline, under a supervisor whose environment names draws, records, a pool, an ask and a stages
    log (`running.site_child`), judges as pooled: on par passes, halved fails (GateFailure), and a product
    about PARITY spread by draw is undecided (Inconclusive)."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, GATED + UNDECIDED)

    def maps(entries: dict[str, dict], test: str) -> list[dict]:
        return [entries[name] for name in entries[site_task(ci, test)]["after"]]

    def waves(entries: dict[str, dict], test: str) -> list[bool]:
        return [bool(entry.get("later")) for entry in maps(entries, test)]

    def pool(entries: dict[str, dict], test: str, drawn: list[dict], run: str, start: int = 0) -> dict:
        return judge_pool(ci, monkeypatch, out, entries[site_task(ci, test)], drawn,
                          inputs=tmp_path / f".verdict/inputs-{run}-{test}",
                          judge_artifacts=tmp_path / f".verdict/judge-{run}-{test}", start_index=start)

    entries = planned(ci)
    assert waves(entries, "test_on_par") == waves(entries, "test_halved") == [False, True]
    on_par = pool(entries, "test_on_par", maps(entries, "test_on_par")[:1], "first")
    assert (on_par["exitCode"], on_par.get("more"), on_par.get(ci.STOPPED)) == (0, None, 16)
    asked = pool(entries, "test_halved", maps(entries, "test_halved")[:1], "first")
    assert (asked["exitCode"], asked.get("more"), asked.get(ci.STOPPED), failure(asked)) == (
        1, True, None, "LaterUnits")
    ask = json.loads((tmp_path / ".verdict/judge-first-test_halved/check1-later.json").read_text())
    assert (ask["from"], ask["to"]) == (16, 80)
    whole = pool(entries, "test_halved", maps(entries, "test_halved")[1:], "first", start=1)
    assert (whole["exitCode"], whole.get("more"), whole.get(ci.STOPPED), failure(whole)) == (
        1, None, staged_units(16), "GateFailure")
    source = tmp_path / "tests/test_site.py"
    source.write_text(source.read_text() + "\nCHANGED = 1\n")
    again = planned(ci)
    assert waves(again, "test_on_par") == [False, True] and not any(waves(again, "test_halved"))
    eager = pool(again, "test_halved", maps(again, "test_halved"), "again")
    assert (eager["exitCode"], eager.get("more"), eager.get(ci.STOPPED), failure(eager)) == (
        1, None, staged_units(16), "GateFailure")
    wire = ci.check1_wire()
    poisoned = {wire.DRAWS: "0:4", wire.RECORDS: str(tmp_path / "records"),
                wire.POOL: str(tmp_path / ".verdict/inputs-first-test_on_par"),
                wire.LATER: str(tmp_path / "later.json"), wire.STAGES: str(tmp_path / "stages.jsonl")}
    for test, pooled in (("test_on_par", on_par), ("test_halved", eager), ("test_undecided", None)):
        [inline] = [entry for entry in ci.plan(30.0, inline_timings(ci, test)) if entry.get("inline")]
        with monkeypatch.context() as inherited:
            for name, value in poisoned.items():
                inherited.setenv(name, value)
            assert entry_task(ci, monkeypatch, inline, out) == 0
        row = row_of(out)
        if pooled is None:
            assert (row["exitCode"], failure(row)) == (1, "Inconclusive"), row
            continue
        assert (row["name"], row["exitCode"], row.get("first_failure")) == (
            pooled["name"], pooled["exitCode"], pooled.get("first_failure"))


CELLED = GATED.split("\n\n@pytest.mark.check1_shards")[0] + """


@pytest.mark.check1_shards(seeds=16, per_task=64)
@pytest.mark.parametrize("arm", [rounded, halved], ids=["par", "matmul+halved.2"])
def test_cells(arm):
    assert_as_exact(as_given(arm), as_given(rounded), draw, "a product", seeds=16, truth_fn=as_given(exact))
"""
"""One site of two cells, 16 seeds a map task of 40: one on par and one halved, its id a case name's."""

SLOW = "matmul+halved.2"


def test_a_cell_its_judge_stopped_past_its_sites_other_cells_draws_to_its_own_look_alone(
        ci, tmp_path, monkeypatch, cache_worker):
    """A site's judge names the look each cell stopped at (`check1_cell_stops`), and the next plan draws the
    halved cell's later seeds in the first wave alone over the site's later spans, its records saying so and
    pricing no draw of the whole site (a hook site's twelve cells drew to 640 for one); its judge then asks
    nothing and judges alike; a cell renamed since its judge stopped it selects the site's test, skips every
    cell and draws nothing."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, CELLED)
    name, judge = "tests/test_site.py", site_task(ci, "test_cells")

    def judged(drawn: list[dict], entries: dict[str, dict], run: str) -> dict:
        return judge_pool(ci, monkeypatch, out, entries[judge], drawn,
                          inputs=tmp_path / f".verdict/inputs-{run}-{len(drawn)}",
                          judge_artifacts=tmp_path / f".verdict/judge-{run}")

    entries = planned(ci)
    whole = judged([entries[each] for each in entries[judge]["after"]], entries, "first")
    assert (whole["exitCode"], whole.get(ci.STOPPED), whole.get(ci.CELL_STOPS)) == (
        1, staged_units(16), {"par": 16, SLOW: staged_units(16)})
    source = tmp_path / "tests/test_site.py"
    source.write_text(source.read_text() + "\nCHANGED = 1\n")
    again = planned(ci)
    drawn = [again[each] for each in again[judge]["after"]]
    assert [(entry["split"], entry.get("later")) for entry in drawn] == [
        ("test_cells.draws-0-16", None), ("test_cells.draws-16-80", 1),
        (f"test_cells[{SLOW}].draws-16-80", None)]
    eager = judged([entry for entry in drawn if not entry.get("later")], again, "again")
    assert (eager["exitCode"], eager.get("more"), eager.get(ci.CELL_STOPS), failure(eager)) == (
        1, None, {"par": 16, SLOW: staged_units(16)}, failure(whole))
    alone = [json.loads(path.read_text()) for path in
             (tmp_path / ".verdict/inputs-again-2/job/1").rglob("*.seconds.json")]
    assert alone and {(record["cell"], f"[{SLOW}]" in record["site"]) for record in alone} == {(SLOW, True)}
    monkeypatch.setenv("ARMADA_INPUTS", str(tmp_path / ".verdict/inputs-again-2"))
    assert {record["task_start"] for record in ci.run_keys.site_records("3.12", name, "test_cells")} == {0}
    source.write_text(source.read_text().replace(f'ids=["par", "{SLOW}"]', 'ids=["par", "matmul+half.2"]'))
    renamed = planned(ci)
    [stale, *_] = [renamed[each] for each in renamed[judge]["after"] if f"[{SLOW}]" in renamed[each]["split"]]
    assert entry_task(ci, monkeypatch, stale, out, artifacts=tmp_path / ".verdict/stale") == 0
    assert not list((tmp_path / ".verdict/stale").rglob("*.pkl"))


def cached_checkout(ci, tmp_path: Path, monkeypatch, cache_worker, site: str) -> Path:
    """Site `site`'s checkout with the test cache on at the Worker standing in, its tasks pinned to one CPU
    class and the plan reading with its read token: where its verdict is written."""
    out = site_checkout(tmp_path, site)
    url, _, _ = cache_worker
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "GenuineIntel-6-143")
    cached(monkeypatch, url)
    monkeypatch.setenv("DEW_XLA_CACHE_READ_TOKEN", "token")
    config = json.loads((ROOT / ".armada.json").read_text())
    config["task"]["cpu"] = {"vendor": "GenuineIntel", "family": 6, "model": 143}
    (tmp_path / ".armada.json").write_text(json.dumps(config))
    return out


def run_cached(ci, tmp_path: Path, monkeypatch, cache_worker, site: str = SITE) -> None:
    """Site `site`'s whole run with the test cache on, each task recording its rows: its map tasks (4 seeds in
    35 s, so the later ones apart at a 30 s target), its judge over them and the file's own row."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, site)
    entries = list(planned(ci, 30, {"rows": {site_task(ci, span=(0, 4)): 35.0}}).values())
    [judge] = [entry for entry in entries if "after" in entry]
    inputs = tmp_path / ".verdict/inputs"
    drawn = [entry for name in judge["after"] for entry in entries if entry["name"] == name]
    for index, entry in enumerate(drawn):
        assert entry_task(ci, monkeypatch, entry, out, artifacts=inputs / "job" / str(index)) == 0
    for entry in entries:
        if not entry["split"] or entry is judge:
            assert entry_task(ci, monkeypatch, entry, out, inputs=inputs) == 0


def kept_rows(ci) -> set[tuple[str, str]]:
    """The rows the 3.12 plan keeps, each its file and group (`kept_of`)."""
    return {key for entry in planned(ci).values() for key in ci.kept_of(entry["tests"].split())[1]}


def other_class(ci, tmp_path: Path, monkeypatch) -> None:
    """The checkout's tasks pinned to its Intel class and an AMD one, this host the AMD one."""
    config = json.loads((tmp_path / ".armada.json").read_text())
    config["task"]["cpu"] = [config["task"]["cpu"], {"vendor": "AuthenticAMD", "family": 25, "model": 1}]
    (tmp_path / ".armada.json").write_text(json.dumps(config))
    monkeypatch.setattr(ci.run_keys, "cpu_class", lambda: "AuthenticAMD-25-1")


SITE_ROW = ("tests/test_site.py", "test_site")


def test_a_sites_green_on_these_inputs_is_kept_whole_where_its_draws_ran_and_never_stands_for_its_maps(
        ci, tmp_path, monkeypatch, cache_worker):
    """A site whose judge ran green on these inputs, every map task's among them, is kept whole: no draw and
    no judge planned, its kept task reading the verdict; isolated by class (DEW_CPU_CLASSES) only where every
    draw it pooled ran on that class (`draw_classes`), an inline run's on its own host. A module only its
    draws ran, changed, plans its maps and judge again, the kept task saying it stale; a judge run without its
    maps never takes the earlier green for its verdict."""
    _, stored, _ = cache_worker
    run_cached(ci, tmp_path, monkeypatch, cache_worker)
    assert runs(tmp_path) == [1, 4, 1]
    judge_row = ci.row("3.12", "tests/test_site.py", "test_site")
    held = dict(stored)

    def classed(classes: list[str] | None, inline: bool = False) -> None:
        for key, body in held.items():
            try:
                record = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                continue
            if isinstance(record, dict) and isinstance(record.get("row"), dict) and record["row"].get(
                    "name") == judge_row:
                row = {word: value for word, value in record["row"].items()
                       if word not in ("draw_classes", "inline")}
                said = {**({"draw_classes": classes} if classes else {}),
                        **({"inline": True} if inline else {})}
                stored[key] = json.dumps({**record, "row": {**row, **said}}).encode()

    classed(None)
    assert SITE_ROW in kept_rows(ci)
    monkeypatch.setenv("DEW_CPU_CLASSES", "GenuineIntel-6-143")
    assert SITE_ROW not in kept_rows(ci)
    classed(["AuthenticAMD-25-1"])
    assert SITE_ROW not in kept_rows(ci)
    classed(["GenuineIntel-6-143"])
    assert SITE_ROW in kept_rows(ci)
    classed(None, inline=True)
    assert SITE_ROW in kept_rows(ci)
    monkeypatch.delenv("DEW_CPU_CLASSES")
    stored.update(held)
    entries = list(planned(ci).values())
    assert {key for entry in entries for key in ci.kept_of(entry["tests"].split())[1]} == {
        ("tests/test_site.py", ""), SITE_ROW}
    assert not [entry for entry in entries if entry.get("after") or ".draws-" in entry["split"]]
    out = tmp_path / ".verdict/verdict.json"
    [site] = [entry for entry in entries if "#test_site@" in entry["tests"]]
    assert entry_task(ci, monkeypatch, site, out) == 0
    assert row_of(out)["exitCode"] == 0 and runs(tmp_path) == [1, 4, 1]
    (tmp_path / "src/draws.py").write_text(DRAWS.replace("' '", "','"))
    assert entry_task(ci, monkeypatch, site, out) == 0
    stale = row_of(out)
    assert (stale["exitCode"], stale["kind"], stale["failed"], stale["tests"]) == (1, ci.STALE, [], {})
    assert runs(tmp_path) == [1, 4, 1]
    assert kept_rows(ci) == {("tests/test_site.py", "")}
    entries = list(planned(ci).values())
    judge, = [entry for entry in entries if entry.get("after")]
    assert set(judge["after"]) == {entry["name"] for entry in entries if ".draws-" in entry["split"]} != set()
    empty = tmp_path / ".verdict/empty"
    empty.mkdir()
    assert entry_task(ci, monkeypatch, judge, out, inputs=empty) == 0
    failed = row_of(out)
    assert failed["exitCode"] != 0 and not failed.get("cached")


FLAKY = SITE.replace('.split(":"))\n',
                     '.split(":"))\n        assert not os.environ.get("SITE_FLAKES"), "a flaky draw"\n')
"""The same file, its draws failing where SITE_FLAKES is set: a flaky draw."""


def test_a_red_map_task_revokes_its_sites_green_on_every_class_so_the_next_plan_draws_and_judges_it_again(
        ci, tmp_path, monkeypatch, cache_worker):
    """A site kept whole on its green, then one of its map tasks red on the same inputs on another class (its
    judge never runs to say so): the map task's red revokes the verdict on every class a lookup reads, a read
    of its epoch the Worker drops once notwithstanding, and the next plan draws and judges it again; a
    revocation the Worker takes nowhere fails its task."""
    run_cached(ci, tmp_path, monkeypatch, cache_worker, FLAKY)
    assert SITE_ROW in kept_rows(ci)
    other_class(ci, tmp_path, monkeypatch)
    assert SITE_ROW in kept_rows(ci)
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
    begun = ci.run_keys.records.begun
    monkeypatch.setattr(ci.run_keys.records, "begun", lambda *args, **named: ci.run_keys.UNREAD)
    with pytest.raises(ci.run_keys.Unread):
        entry_task(ci, monkeypatch, draw, out, artifacts=tmp_path / ".verdict/unrevoked")
    monkeypatch.setattr(ci.run_keys.records, "begun", begun)
    # Under trainci's durable outbox the controller alone begins a red's epochs: the task asks for each, by a
    # fresh name, and writes none.
    _, stored, _ = cache_worker
    epochs = {key: body for key, body in stored.items() if "-epochs/" in key}
    outbox_out = tmp_path / ".verdict/outbox.json"
    monkeypatch.setenv("DEW_REQUIRED_OUTBOX_STORE", os.environ["DEW_XLA_CACHE_URL"])
    monkeypatch.setenv("DEW_OUTBOX_REVOCATION", "1")
    assert entry_task(ci, monkeypatch, draw, outbox_out, artifacts=tmp_path / ".verdict/outbox") == 1
    outbox_row = row_of(outbox_out)
    site_row, shared = ci.row("3.12", *SITE_ROW), ci.shared("3.12")
    epoch_key = ci.run_keys.records.epoch_key
    classes = [ci.run_keys.device_class(network=False), *ci.pinned_classes()]
    asked = outbox_row["pending_revocations"]
    assert outbox_row["exitCode"] != 0 and len(asked) == len(set(classes))
    assert {each["key"] for each in asked} == {epoch_key("3.12", site_row, cls, shared) for cls in classes}
    names = {each["epoch"] for each in asked}
    assert len(names) == len(asked) and all(re.fullmatch("[0-9a-f]{32}", name) for name in names)
    assert {key: body for key, body in stored.items() if "-epochs/" in key} == epochs
    assert ci.run_keys.revocation_targets("3.12", draw, shared) == {
        outbox_row["name"]: [epoch_key("3.12", site_row, "__worker__", shared)]}
    assert ci.run_keys.revocation_targets("3.12", {**draw, "gpu": True}, shared) == {}
    prep_row = "3.12:tests/test_site.py#@prepare-sm90"
    prep_entry = {"tests": f"{ci.prepares.TOKEN}tests/test_site.py", "rows": [prep_row]}
    assert ci.run_keys.revocation_targets("3.12", prep_entry, shared, prepare_common="p" * 64) == {
        prep_row: [epoch_key("3.12", prep_row, "__worker__", "p" * 64)]}


@pytest.mark.parametrize("red", ["judge", "inline"])
def test_a_sites_final_red_on_another_class_revokes_its_green_on_every_class(ci, tmp_path, monkeypatch,
                                                                            cache_worker, red):
    """A site kept whole on its judge's green on one class, then its final verdict red on another (its judge
    over no draws in a cache-off run, or its run inline): the red revokes the verdict on every class a lookup
    reads, not its own alone, and the next plan draws and judges it again."""
    run_cached(ci, tmp_path, monkeypatch, cache_worker)
    other_class(ci, tmp_path, monkeypatch)
    assert SITE_ROW in kept_rows(ci)
    if red == "judge":
        monkeypatch.setenv("DEW_TEST_CACHE", "off")
        [judge] = [entry for entry in planned(ci).values() if entry.get("after")]
        empty = tmp_path / ".verdict/empty"
        empty.mkdir()
        out = tmp_path / ".verdict/judged.json"
        entry_task(ci, monkeypatch, judge, out, inputs=empty)
        assert row_of(out)["exitCode"] != 0 and not row_of(out).get("more")
        monkeypatch.delenv("DEW_TEST_CACHE")
    else:
        failed = {"name": ci.row("3.12", "tests/test_site.py", "test_site"), "exitCode": 1, "inline": True}
        revoked = ci.run_keys.revokers("3.12", failed, "AuthenticAMD-25-1", ci.pinned_classes(),
                                       ci.shared("3.12"), "token")
        assert sorted(revoked) == ["AuthenticAMD-25-1", "GenuineIntel-6-143"]
        assert ci.run_keys.UNREAD not in revoked.values()
    assert kept_rows(ci) == {("tests/test_site.py", "")}


def test_a_sites_judge_keys_every_draw_its_pool_holds_a_cells_drawn_alone_among_them(
        ci, tmp_path, monkeypatch):
    """A site's judge keys on what each map task whose draws its pool holds ran, a cell drawn alone and each
    attempt again among them (`cell_entries`); a pooled draw whose own task's inputs are missing (a cell's
    only task lost, a later wave's, an attempt's) or unknown keys none."""
    site_checkout(tmp_path, CELLED)
    name, drawn = "tests/test_site.py", tmp_path / ".verdict/drawn"

    def draw(where: Path, group: str, cell: str | None, depends: list[str]) -> None:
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
    draw(drawn / "again", f"test_cells[{SLOW}].draws-16-80", SLOW, ["src/retried.py"])
    assert ci.run_keys.site_inputs("3.12", judge, [name]) == sorted(
        [name, "src/draws.py", "src/later.py", "src/halved.py", "src/retried.py"])
    first = drawn / f"{cell}.inputs.json"
    first.write_text("null")
    assert ci.run_keys.site_inputs("3.12", judge, [name]) is None
    first.unlink()
    assert ci.run_keys.site_inputs("3.12", judge, [name]) is None


def test_a_sites_map_task_past_the_target_is_reported_though_its_test_is_recorded(ci):
    """A map task past the plan's bound on one (two targets) is a slow test to report, naming it and the fix,
    where one within it, the judge, a file's own recorded test and a dry prepare's test pass unreported (row
    3729: a map task ran 1,366 s and nothing said so)."""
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


def _live(stat: Path) -> bool:
    """Whether the process whose /proc stat file is `stat` is alive and not a zombie."""
    try:
        return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def _ends(stat: Path, seconds: float = 10.0) -> bool:
    """Whether the process whose /proc stat file is `stat` ends within `seconds`: one killed but not yet
    reaped (a zombie, state Z) runs no more."""
    import time

    gone = time.monotonic() + seconds
    while _live(stat) and time.monotonic() < gone:
        time.sleep(0.1)
    return not _live(stat)


def _reaped(stat: Path, seconds: float = 10.0) -> bool:
    """Whether the process whose /proc stat file is `stat` is completely reaped (`stat` gone, never left as
    a lingering zombie `Z`) within `seconds`."""
    import time

    gone = time.monotonic() + seconds
    while stat.exists() and time.monotonic() < gone:
        time.sleep(0.05)
    return not stat.exists()


def _published_pid(path: Path, seconds: float = 10.0) -> Path:
    """Wait up to `seconds` for `path` to hold a non-empty PID and return its `/proc/<pid>/stat` path."""
    import time

    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if path.is_file():
            text = path.read_text().strip()
            if text.isdigit():
                return Path("/proc") / text / "stat"
        time.sleep(0.05)
    raise AssertionError(f"PID file never published within {seconds}s: {path}")


def test_a_capture_naming_no_owner_arms_under_child_groups_and_its_collector_dies_with_its_process(tmp_path):
    """natives.Capture called as ops' gang watcher calls it (`Capture(spy)`, tools/armada on its path, no
    `start`) arms its collector under the process owner beside it (child_groups): the collector is live while
    the owner runs and ends once the process that started it is killed."""
    import signal
    import subprocess

    collector_file = tmp_path / "collector"
    watcher = tmp_path / "watcher.py"
    watcher.write_text(f"""import sys, time
from pathlib import Path
sys.path.insert(0, {str(ROOT / "tools" / "armada")!r})
from natives import Capture
capture = Capture(Path(sys.executable))
assert capture.collector is not None and not capture.why, capture.why
tmp = Path({str(collector_file)!r} + ".tmp")
tmp.write_text(str(capture.collector.pid))
tmp.replace(Path({str(collector_file)!r}))
time.sleep(600)
""")
    owner = subprocess.Popen([sys.executable, str(watcher)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             text=True)
    try:
        collector = _published_pid(collector_file)
        assert _live(collector), "the watcher's collector was not live before owner termination"
        owner.send_signal(signal.SIGKILL)
        owner.wait(30)
    finally:
        owner.kill()
        owner.wait(30)
    assert _ends(collector), "the watcher's collector outlived it"


def _write_sleeper(script: Path, pid_file: Path, *, burn: float = 0.0) -> None:
    """Write a child script that optionally burns CPU, publishes its PID atomically, then sleeps 600 s."""
    burn_code = (
        f"end = time.process_time() + {burn!r}\nwhile time.process_time() < end:\n    pass\n"
        if burn > 0 else ""
    )
    script.write_text(
        f"import os, time\nfrom pathlib import Path\n{burn_code}"
        f"tmp = Path({str(pid_file)!r} + '.tmp')\ntmp.write_text(str(os.getpid()))\n"
        f"tmp.replace(Path({str(pid_file)!r}))\ntime.sleep(600)\n",
    )


def test_a_shards_task_past_its_bound_is_reaped_with_its_collector_and_a_finished_ones_cpu_kept(tmp_path):
    """A GitHub shard runs its tasks as tools/armada/shard_task.py runs each: a finished task keeps its exit,
    output, and CPU; a SIGKILL-terminated task preserves negative signal exit `-9` for OOM receipt detection;
    and a timed-out task whose native capture collector (`child_groups.start`) and non-cooperative lifeline-
    free separate-session worker (`start_new_session=True`) both run are killed, completely reaped (no
    zombies), and accounted in full subtree CPU (row 17701)."""
    import concurrent.futures
    import os
    import subprocess
    import time

    shard_task = load("shard_task", "tools/armada")
    finished = tmp_path / "finished.py"
    finished.write_text("import time\nend = time.process_time() + 0.3\nwhile time.process_time() < end:\n"
                        "    pass\nprint('done', flush=True)\n")
    killed_script = tmp_path / "killed.py"
    killed_script.write_text("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)\n")
    collector_file = tmp_path / "collector"
    worker_file = tmp_path / "worker"
    burner_file = tmp_path / "burner"
    burner = tmp_path / "burner.py"
    _write_sleeper(burner, burner_file, burn=0.45)
    middle = tmp_path / "middle.py"
    middle.write_text(f"""import os, subprocess, sys
from pathlib import Path
grandchild = subprocess.Popen([sys.executable, {str(burner)!r}], start_new_session=True)
tmp = Path({str(worker_file)!r} + ".tmp")
tmp.write_text(str(os.getpid()))
tmp.replace(Path({str(worker_file)!r}))
grandchild.wait()
""")
    expired = tmp_path / "expired.py"
    expired.write_text(f"""import subprocess, sys
from pathlib import Path
sys.path.insert(0, {str(ROOT / "tools" / "armada")!r})
import child_groups, natives
capture = natives.Capture(Path(sys.executable), {{}}, start=child_groups.start)
assert capture.collector is not None and not capture.why, capture.why
# Launch a 2-level chain of lifeline-free separate-session descendants (`expired -> middle -> burner`):
# subreaper kills each generation via pinned direct-child PIDs and reaps all through ECHILD.
worker = subprocess.Popen([sys.executable, {str(middle)!r}], start_new_session=True)
tmp = Path({str(collector_file)!r} + ".tmp")
tmp.write_text(str(capture.collector.pid))
tmp.replace(Path({str(collector_file)!r}))
worker.wait()
""")
    kill_rc, _, kill_timed_out, kill_cpu = shard_task.ran(
        [sys.executable, str(killed_script)], cwd=str(tmp_path), env=dict(os.environ), seconds=30,
    )
    assert (kill_rc, kill_timed_out) == (-9, False) and kill_rc in (137, -9) and kill_cpu is not None

    # Row 17980: when the deadline arrives after the child has already died (e.g. SIGKILL/OOM), observing
    # the pinned unreaped child prevents latching 124 and preserves `-9`. Run inside an isolated child
    # process so `_enable_subreaper()` does not alter the pytest worker itself.
    race_probe = (
        f"import json, os, sys; sys.path.insert(0, {str(ROOT / 'tools' / 'armada')!r}); "
        "import shard_task; orig = shard_task._wait_exited_unreaped; "
        "shard_task._wait_exited_unreaped = lambda pid, timeout=None: (orig(pid, None), False)[1]; "
        "r, w = os.pipe(); "
        f"shard_task._subreaper_main(0.0, w, [sys.executable, {str(killed_script)!r}]); "
        "print(json.dumps(shard_task._read_pipe_json(r)))"
    )
    raced_out = subprocess.run([sys.executable, "-c", race_probe], check=True, capture_output=True, text=True)
    raced_meta = json.loads(raced_out.stdout)
    assert raced_meta.get("expired") is False and raced_meta.get("returncode") == -9, raced_meta

    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        began = time.monotonic()
        done = pool.submit(shard_task.ran, [sys.executable, str(finished)], cwd=str(tmp_path),
                           env=dict(os.environ), seconds=60)
        stuck = pool.submit(shard_task.ran, [sys.executable, str(expired)], cwd=str(tmp_path),
                            env=dict(os.environ), seconds=6)
        collector = _published_pid(collector_file)
        worker_stat = _published_pid(worker_file)
        burner_stat = _published_pid(burner_file)
        assert _live(collector) and _live(worker_stat) and _live(burner_stat)
        rc, output, timed_out, cpu = done.result()
        assert (rc, timed_out) == (0, False) and "done" in output and cpu is not None and cpu >= 0.2
        rc, _, timed_out, expired_cpu = stuck.result()
    assert (rc, timed_out) == (124, True)
    assert expired_cpu is not None and expired_cpu >= 0.35, f"missed separate-session CPU: {expired_cpu}"
    assert time.monotonic() - began < 6 + shard_task.DRAIN_SECONDS
    assert _reaped(collector), "the expired task's collector was not reaped"
    assert _reaped(worker_stat), "the expired task's separate-session worker was not reaped"
    assert _reaped(burner_stat), "the expired task's separate-session grandchild was not reaped"


def _assert_launch_failure_cleanup(shard_task, tmp_path: Path, monkeypatch) -> None:
    """Missing payloads, helper fork errors, outer wrapper spawn failures, and reader thread start
    failures all fail explicitly with zero leaked FDs and zero surviving separate-session descendants."""
    import contextlib
    import errno
    import os

    with pytest.raises(shard_task.PayloadLaunchError):
        shard_task.ran(
            [str(tmp_path / "does-not-exist-binary")], cwd=str(tmp_path), env=dict(os.environ), seconds=10.0,
        )

    status_r, status_w = os.pipe()
    ctrl_r, ctrl_w = os.pipe()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(shard_task.os, "fork", lambda: (_ for _ in ()).throw(OSError(errno.EAGAIN, "busy")))
            assert shard_task._scope_main(10.0, status_w, ctrl_r, ["true"]) == 0
        meta = shard_task._read_pipe_json(status_r)
    finally:
        with contextlib.suppress(OSError):
            os.close(ctrl_w)
    assert meta.get("launch_failed") is True and meta.get("returncode") is None

    before_fds = set(os.listdir("/proc/self/fd"))
    with monkeypatch.context() as mp:
        mp.setattr(
            shard_task.subprocess, "Popen",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EAGAIN, "busy")),
        )
        with pytest.raises(OSError):
            shard_task.ran(["true"], cwd=str(tmp_path), env=dict(os.environ), seconds=10.0)
    assert set(os.listdir("/proc/self/fd")) == before_fds

    start_fail_dir = tmp_path / "reader-start-fail"
    start_fail_dir.mkdir()
    descendant_pid = start_fail_dir / "descendant_pid"
    descendant_py = start_fail_dir / "descendant.py"
    _write_sleeper(descendant_py, descendant_pid)
    launcher_py = start_fail_dir / "launcher.py"
    launcher_py.write_text(
        "import subprocess, sys\n"
        f"child = subprocess.Popen([sys.executable, {str(descendant_py)!r}], start_new_session=True)\n"
        "child.wait()\n",
    )
    descendant_stat: Path | None = None

    wrapper_pids: list[int] = []
    real_popen = shard_task.subprocess.Popen

    def track_popen(*args, **kwargs):
        proc = real_popen(*args, **kwargs)
        wrapper_pids.append(proc.pid)
        return proc

    def fail_after_descendant_live(_self) -> None:
        nonlocal descendant_stat
        descendant_stat = _published_pid(descendant_pid)
        assert _live(descendant_stat)
        raise RuntimeError("can't start new thread")

    with monkeypatch.context() as mp:
        mp.setattr(shard_task.subprocess, "Popen", track_popen)
        mp.setattr(
            shard_task.threading, "Thread",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("cannot allocate reader thread")),
        )
        with pytest.raises(RuntimeError):
            shard_task.ran(["true"], cwd=str(tmp_path), env=dict(os.environ), seconds=10.0)
    assert not wrapper_pids
    assert set(os.listdir("/proc/self/fd")) == before_fds

    with monkeypatch.context() as mp:
        mp.setattr(shard_task.subprocess, "Popen", track_popen)
        mp.setattr(shard_task.threading.Thread, "start", fail_after_descendant_live)
        with pytest.raises(RuntimeError) as exc_info:
            shard_task.ran(
                [sys.executable, str(launcher_py)],
                cwd=str(start_fail_dir), env=dict(os.environ), seconds=10.0,
            )
    # Keep `exc_info` (whose traceback pins `proc`) alive across the FD check so an unclosed
    # `proc.stdout` pipe cannot be hidden by early GC.
    assert len(wrapper_pids) == 1 and _reaped(Path(f"/proc/{wrapper_pids[0]}/stat"))
    assert descendant_stat is not None and _reaped(descendant_stat)
    assert set(os.listdir("/proc/self/fd")) == before_fds
    assert isinstance(exc_info.value, RuntimeError)


def test_a_shards_outer_failsafe_kills_and_reaps_descendants_when_helper_stalls(tmp_path, monkeypatch):
    """When the inner helper stalls (SIGSTOP before its inner timer fires) or dies externally (SIGKILL with
    a live separate-session descendant), the outer per-task subreaper scope kills/adopts and reaps every
    generation through ECHILD, reports `cpu_seconds=None`, and preserves `-9` on external SIGKILL; missing
    payload executables and helper/reader startup failures clean up FDs and descendants cleanly."""
    import concurrent.futures
    import contextlib
    import os
    import signal

    shard_task = load("shard_task", "tools/armada")
    _assert_launch_failure_cleanup(shard_task, tmp_path, monkeypatch)

    for mode in ("stall", "sigkill"):
        case_dir = tmp_path / mode
        case_dir.mkdir()
        helper_file = case_dir / "helper_pid"
        payload_file = case_dir / "payload_pid"
        worker_file = case_dir / "outer_worker_pid"
        worker = case_dir / "outer_worker.py"
        _write_sleeper(worker, worker_file)
        stuck = case_dir / "outer_stuck.py"
        stuck.write_text(f"""import os, subprocess, sys
from pathlib import Path
child = subprocess.Popen([sys.executable, {str(worker)!r}], start_new_session=True)
for target, pid in (({str(payload_file)!r}, os.getpid()), ({str(helper_file)!r}, os.getppid())):
    tmp = Path(target + ".tmp")
    tmp.write_text(str(pid))
    tmp.replace(Path(target))
child.wait()
""")
        helper_stat: Path | None = None
        with concurrent.futures.ThreadPoolExecutor(1) as pool:
            fut = pool.submit(
                shard_task.ran, [sys.executable, str(stuck)], cwd=str(case_dir), env=dict(os.environ),
                seconds=3.0 if mode == "stall" else 30.0, outer_grace=1.5,
            )
            try:
                helper_stat = _published_pid(helper_file)
                payload_stat = _published_pid(payload_file)
                worker_stat = _published_pid(worker_file)
                assert _live(helper_stat) and _live(payload_stat) and _live(worker_stat)
                helper_pid = int(helper_stat.parent.name)
                os.kill(helper_pid, signal.SIGSTOP if mode == "stall" else signal.SIGKILL)
                rc, _, timed_out, cpu = fut.result()
            finally:
                if helper_stat is not None and _live(helper_stat):
                    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                        os.kill(int(helper_stat.parent.name), signal.SIGCONT)
                        os.kill(int(helper_stat.parent.name), signal.SIGKILL)
        if mode == "stall":
            assert (rc, timed_out, cpu) == (124, True, None)
        else:
            assert (rc, timed_out, cpu) == (-9, False, None)
        assert _reaped(helper_stat), f"{mode}: inner helper was not reaped by outer scope"
        assert _reaped(payload_stat), f"{mode}: payload survived outer scope cleanup"
        assert _reaped(worker_stat), f"{mode}: separate-session worker survived outer scope cleanup"
