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
from armada_support import cached, interpreter, loaded, written
from tool_support import git

from dew.parity_stages import staged_units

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
    command = json.loads((ROOT / ".armada.json").read_text())["task"]["command"]
    values = {**entry, "out": out}
    filled = [re.sub(r"\{(\w+)\}", lambda field, values=values: str(values[field[1]]), word)
              for word in command]
    for name, path in (("ARMADA_ARTIFACTS", artifacts), ("ARMADA_INPUTS", inputs)):
        # A place of the test's own where it gives none, empty, never the container's default
        # (run_keys' /armada/...), which the train CI's fleet lacks (ledger 15231).
        if path is None:
            path = out.parent / f"{name.lower()}-unnamed"
            path.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv(name, str(path))
    monkeypatch.setenv("ARMADA_FILES", str(files or out.parent / "no-files"))
    monkeypatch.setattr(sys, "argv", ["ci.py", *filled[2:]])
    code = ci.main()
    red = out.is_file() and any(row["exitCode"] for row in json.loads(out.read_text())["rows"])
    red_exit = json.loads((ROOT / ".armada.json").read_text())["task"]["redExit"]
    if code in (0, red_exit):
        assert code == (red_exit if red else 0), (code, red)
        return 0
    return code


def planned(ci, target: float = 300.0, timings: dict | None = None) -> dict[str, dict]:
    """The plan's 3.12 entries by their task names, under armada's measures `timings` (none by default)."""
    return {entry["name"]: entry for entry in ci.plan(target, timings or {}) if entry["python"] == "3.12"}


def runs(root: Path) -> list[int]:
    """How many times the light test, a map task's draws and the judge ran."""
    return [len(path.read_text()) if path.exists() else 0
            for path in (root / "runs-light", root / "runs-draws", root / "runs-judge")]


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
def test_a_sites_kept_rows_are_packed_apart_marked_as_the_sites_and_never_taken(ci, tmp_path, site,
                                                                              monkeypatch):
    """A check-1 site's kept rows are packed in tasks apart from other kept rows, each such task marked
    `site`, so no executor but the site's runs them (on a lookup's miss they run its judge); narrowing refuses
    to take one."""
    site_checkout(tmp_path, site)
    monkeypatch.setenv("DEW_TEST_CACHE", "on")
    monkeypatch.setattr(ci, "reusable",
                        lambda python, rows, *rest: dict.fromkeys(rows, "AuthenticAMD-25-17:abc"))
    whole = ci.plan(30.0, {})
    site_row = "3.12:tests/test_site.py#test_site"
    holding = [entry for entry in whole if site_row in (entry.get("rows") or [])]
    assert holding and all(entry.get("site") for entry in holding)
    assert all(row == site_row or "#" in row for entry in holding for row in entry["rows"])
    assert any(not entry.get("site") for entry in whole if entry["python"] == "3.12")
    with pytest.raises(SystemExit):
        ci.narrowing.narrowed(whole, frozenset({holding[0]["key"]}))


def test_a_sites_kept_row_a_task_did_not_find_is_stale_never_run_without_its_maps(ci):
    """A check-1 site's kept row whose record a task did not find is said stale, however much time is left,
    and never run there, where its judge would read no maps' draws; a cut file's or whole file's kept row
    that fits still runs."""
    kept = {"tests/test_site.py": ("AuthenticAMD-25-17", "abc")}
    runs, stale = ci.afforded("3.12", ["tests/test_site.py"], "test_site", kept, 1e9)
    assert runs == [] and [row["name"] for row in stale] == ["3.12:tests/test_site.py#test_site"]
    assert ci.sited("test_site") and ci.sited("test_site[fp8]")
    assert not any(ci.sited(group) for group in ("", "2/4", "2/4@prepare-sm90", "test_site.draws-0-64"))


@KINDS
def test_a_marked_site_plans_a_map_task_each_per_task_draws_and_a_judge_that_waits_on_them(
        ci, tmp_path, monkeypatch, site):
    """A test marked check1_shards(seeds=4, per_task=8) plans map tasks of at most 8 of the 20 seeds check
    1's two stages draw (seeds 0 to (1 + REDRAW) times 4), its first stage's 4 apart and its second's
    later, run only where its judge's first judgement asks for them (armada's `later`), and one marked
    shards(units=20, per_task=8) of at most 8 of its 20 units, none later, each its test's own group,
    `<test>.draws-<start>-<stop>`, and one judge waiting on them by their names, whose row is the site's,
    `<file>#<test>`; the file's own row sets the site aside, weighed and cut without its seconds. A map
    task weighs what armada measured it at, else its units at the rate of the site's measured map tasks,
    else the target; the judge, its row's pooling as armada measured it, else the target; a cold plan adds
    what a cold task pays to each."""
    site_checkout(tmp_path, site)
    entries = [entry for entry in ci.plan(30.0, {}) if entry["python"] == "3.12"]
    check1 = site is SITE
    spans = [(0, 4), (4, 12), (12, 20)] if check1 else [(0, 8), (8, 16), (16, 20)]
    names = [ci.site_task("3.12", "tests/test_site.py", "test_site", span) for span in spans]
    assert [(entry["name"], entry["tests"], entry["split"], entry.get("rows"), entry.get("after"),
             entry["weight"], entry.get("later", False)) for entry in entries] == [
        ("3.12-1", "tests/test_site.py", "", ["3.12:tests/test_site.py"], None, 1.0, False),
        *((name, "tests/test_site.py", f"test_site.draws-{start}-{stop}",
           [f"3.12:tests/test_site.py#test_site.draws-{start}-{stop}"], None, 30.0, check1 and start >= 4)
          for name, (start, stop) in zip(names, spans, strict=True)),
        (ci.site_task("3.12", "tests/test_site.py", "test_site"), "tests/test_site.py", "test_site", None,
         names, 30.0, False)]
    assert all(re.fullmatch(r"[A-Za-z0-9._-]{1,80}", entry["name"]) for entry in entries)
    # Weighed by what armada measured: a map task under its task's name, the judge under its row's, and an
    # unmeasured map task at the measured ones' rate, 7 s a unit, at which two targets hold the declared 8.
    first = spans[0][1] - spans[0][0]
    measured = {names[0]: 7.0 * first, "3.12:tests/test_site.py#test_site": 3.0}
    weighed = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {"rows": measured})}
    assert [weighed[name] for name in names] == [7.0 * (stop - start) for start, stop in spans]
    assert weighed[ci.site_task("3.12", "tests/test_site.py", "test_site")] == 3.0
    monkeypatch.setenv("DEW_TEST_CACHE", "off")
    cold = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {}) if entry["python"] == "3.12"}
    assert [cold[name] for name in names] == [30.0 + ci.COLD_SECONDS] * len(spans)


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
    names = [ci.site_task("3.12", "tests/test_site.py", "test_site", span) for span in spans]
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
    first = ci.site_task("3.12", "tests/test_site.py", "test_site", (0, 4))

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
    # 4 seeds in 4 s: the later stage's 16 fit one task within two targets, twice the declared 8.
    assert [split for split, _, _ in maps(30.0, 4.0)] == ["test_site.draws-0-4", "test_site.draws-4-20"]


def test_no_task_of_a_cold_plan_is_weighed_past_the_wall_caps_budget(ci, tmp_path, monkeypatch):
    """No task runs past 15 minutes of wall (`session.WALL_CAP`, the owner's rule), so no task's estimate
    passes `WALL_FILL` of it: a cold plan's map task holds no more of its site's draws than the budget less
    what a cold task adds (`COLD_SECONDS`), where two targets of draws held at a warm plan's cut ran past the
    cap cold (829caf4ff's cold suite: test_linear_attention's draws 80-120, weighed 828 s, ran 1,003 s); and
    light files are packed into as many tasks as hold each within the target, where the fewest their seconds
    fill put one past it (an eleven-file task weighed under 600 s ran 1,320 s)."""
    site_checkout(tmp_path)
    light = {f"3.12:tests/test_{name}.py" for name in "abc"}
    written(tmp_path, {f"test_{name}.py": "def test_it():\n    pass\n" for name in "abc"})
    first = ci.site_task("3.12", "tests/test_site.py", "test_site", (0, 4))
    # 4 seeds in 160 s, 40 s a seed: two targets of 400 s hold the later stage's 16 in one 640 s task.
    timings = {"rows": {first: 160.0}, "files": dict.fromkeys(light, 60.0)}

    def weights(target: float, rows: set[str] | None = None) -> list[float]:
        """The 3.12 map tasks' weights, or those of the tasks holding one of `rows`."""
        return [entry["weight"] for entry in ci.plan(target, timings) if entry["python"] == "3.12"
                and (".draws-" in entry["split"] if rows is None else set(entry.get("rows", ())) & rows)]

    budget = ci.session.WALL_CAP * ci.session.WALL_FILL
    warm = weights(400.0)
    # Three files of 60 s beside the site's own light test (1 s) at a 100 s target: two tasks would hold one
    # of 120 s, so three, none past it.
    packed = weights(100.0, light)
    assert len(packed) == 3 and max(packed) <= 100.0
    monkeypatch.setenv("DEW_TEST_CACHE", "off")
    cold = weights(400.0)
    assert max(warm) > budget - ci.COLD_SECONDS and max(cold) <= budget and len(cold) > len(warm)


def test_a_sites_map_tasks_are_cut_by_their_setup_and_draws_apart_never_task_seconds_over_units(ci, tmp_path):
    """A map task pays its setup once (its environment, imports and compiles before its first draw) and each
    draw after it, which armada's measures of a site's tasks of two sizes tell apart. A site whose setup
    alone passes the target keeps its declared cut, a finer one paying the setup again for nothing, and an
    unmeasured task weighs its setup and its draws (2026-11-09: a task of one draw and one of two both took
    516 s, and task seconds over units, charging each draw the setup a task pays once, cut such sites a draw
    a task)."""
    site_checkout(tmp_path)

    def task(span: tuple[int, int]) -> str:
        return ci.site_task("3.12", "tests/test_site.py", "test_site", span)

    def maps(measured: dict[str, float]) -> list[tuple[str, float]]:
        return [(entry["split"], entry["weight"]) for entry in ci.plan(256.0, {"rows": measured})
                if entry["python"] == "3.12" and ".draws-" in entry["split"]]

    # 480 s of setup and 2 s a draw: 488 s for 4 draws, 496 s for 8; the later stage's 16 in 512 s, within
    # two targets.
    assert maps({task((0, 4)): 488.0, task((4, 12)): 496.0}) == [
        ("test_site.draws-0-4", 488.0), ("test_site.draws-4-20", 512.0)]
    # 600 s of setup, past two targets alone, and 60 s a draw: a finer cut would pay its setup again for
    # nothing, so the declared one stands.
    assert maps({task((0, 4)): 840.0, task((4, 12)): 1080.0}) == [
        ("test_site.draws-0-4", 840.0), ("test_site.draws-4-12", 1080.0), ("test_site.draws-12-20", 1080.0)]


def test_a_sites_map_tasks_are_cut_by_what_their_records_say_they_paid_whatever_their_sizes(ci, tmp_path):
    """Each map task records the seconds before its first draw and its draws' (map_judge's
    `record_units`), and its judge times the site's (`site_costs`), which the next plan cuts it by
    (`rate`): tasks of one size, whose seconds alone cannot tell a setup from its draws, are cut by them,
    never by task seconds over units, which charged each draw the setup, cut a site finer, and measured it
    at one size again, run after run (2026-11-11: test_recurrence_mosaic's sites from 4-16 seeds a task to
    1-2, 565 tasks to 1,344)."""
    site_checkout(tmp_path)
    task = ci.site_task("3.12", "tests/test_site.py", "test_site")
    first = ci.site_task("3.12", "tests/test_site.py", "test_site", (0, 4))
    # Each task of 4 seeds took 300 s, 280 s of it before its first draw and 5 s a draw: the later stage's
    # 16 seeds fit one task within two targets, weighed at its setup and draws.
    recorded = {"rows": {first: 300.0},
                "files": {ci.costs.costed(task, "setup"): 280.0, ci.costs.costed(task, "unit"): 5.0}}
    assert [(entry["split"], entry["weight"]) for entry in ci.plan(256.0, recorded)
            if entry["python"] == "3.12" and ".draws-" in entry["split"]] == [
        ("test_site.draws-0-4", 300.0), ("test_site.draws-4-20", 360.0)]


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
    spans = ci.costs.cut_draws(mark, {False: cost, True: None}, 120.0)
    assert spans == [(0, 1), (1, 2), (2, 3), (3, 6), (6, 9), (9, 12), (12, 15), (15, 18)]
    assert max(cost.seconds(start, stop) for start, stop in spans) <= 120.0 * ci.costs.SITE_TARGETS
    # Its median rate alone, as before each span's was kept: every task three places, the first 580 s.
    median = ci.costs.Cost(10.0, 60.0)
    assert ci.costs.cut_draws(mark, {False: median, True: None}, 120.0)[0] == (0, 3)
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
    def drawn(task: tuple[int, int], before: float, draws: float, first: float, compiled: float) -> dict:
        return {"task_start": task[0], "task_stop": task[1], "before": before, "draws": draws, "first": first,
                "compiled": compiled, "weighing": 0.0}

    def cut(cost) -> set[int]:
        return {stop - start for start, stop in ci.costs.cut_draws(mark, {False: cost, True: None}, 120.0)}

    mark = ci.costs.Mark(units=128, per_task=8, line=1, timed=128)
    # The hook site's tasks of one seed, 493 s each: 27 s before its draws, a first draw of 466 s of which JAX
    # reported 37 s of backend compiles.
    alone = ci.costs.timed("site", [drawn((seed, seed + 1), 27.0, 466.0, 466.0, 37.0) for seed in range(128)],
                           units=128)
    assert cut(ci.costs.recorded("site", alone, weighed=False)) == {8}
    # Its tasks of eight then, 515 s each: 3 s a later seed past the first, its setup alone past two targets.
    eights = ci.costs.timed("site", [drawn((seed, seed + 8), 27.0, 488.0, 466.0, 37.0)
                                     for seed in range(0, 128, 8)], units=128)
    assert cut(ci.costs.recorded("site", eights, weighed=False)) == {8}
    # A setup just within two targets: its tasks of eight are past them for their count alone, so they are
    # cut by their rate, three a task, never to units alone, and three a task measured are cut so again.
    edge = ci.costs.timed("site", [drawn((seed, seed + 8), 10.0, 244.0, 223.0, 37.0)
                                   for seed in range(0, 128, 8)], units=128)
    assert max(cut(ci.costs.recorded("site", edge, weighed=False))) == 3
    threes = ci.costs.timed("site", [drawn((seed, min(seed + 3, 128)), 10.0, 229.0, 223.0, 37.0)
                                     for seed in range(0, 128, 3)], units=128)
    assert max(cut(ci.costs.recorded("site", threes, weighed=False))) == 3
    # A site whose tasks of eight measured 57.5 s a seed past a 10 s setup is cut by that rate, finer than
    # declared: four seeds a task within two targets.
    heavy = ci.costs.timed("site", [drawn((seed, seed + 8), 10.0, 460.0, 40.0, 30.0)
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
        return ci.costs.cut_draws(mark, {False: cost, True: None}, 120.0, pace)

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
    def drawn(task: tuple[int, int], seconds: float, host: str) -> dict:
        return {"task_start": task[0], "task_stop": task[1], "before": 5.0, "draws": seconds - 5.0,
                "host": host}

    def timings(common: str, other: str, ratio: float) -> dict[str, float]:
        # Three sites ran tasks of four units on the common class, two of them one on the other too.
        found = {}
        for index, base in enumerate((40.0, 60.0, 90.0)):
            found.update(ci.costs.timed(f"site{index}", [
                drawn((0, 4), base, common), drawn((4, 8), base, common),
                *([drawn((8, 12), base * ratio, other)] if index < 2 else [])], units=12))
        return found

    assert ci.costs.slowest(timings("AuthenticAMD-25-17", "AuthenticAMD-25-1", 2.0)) == 2.0
    # The slower class running most tasks: the faster one reads at half, and no class is slower than it.
    assert ci.costs.slowest(timings("AuthenticAMD-25-1", "AuthenticAMD-25-17", 0.5)) == 1.0
    assert ci.costs.slowest({}) == 1.0


def test_a_heavy_site_cut_to_units_alone_keeps_its_told_rate_and_its_cut(ci):
    """A heavy site whose tasks of its declared count measured each unit past two targets beside the setup
    is cut to units alone; their records, each of one unit, tell no rate (`Cost.told`), so its judge reports
    the rate the timings its plan read held (`costs.kept_told`) and the next plan cuts it to units alone
    again, where it drew the declared count once more, a task past two targets, swinging between the two
    (row 15204: four declared units of 150 s past a 10 s setup). A site no earlier run told a rate of keeps
    its declared cut."""
    def drawn(task: tuple[int, int], draws: float) -> dict:
        return {"task_start": task[0], "task_stop": task[1], "before": 10.0, "draws": draws, "first": 150.0,
                "compiled": 0.0, "weighing": 0.0}

    mark = ci.costs.Mark(units=4, per_task=4, line=1, timed=4)

    def cut(timings: dict[str, float]) -> list[tuple[int, int]]:
        cost = ci.costs.recorded("site", timings, weighed=False)
        return ci.costs.cut_draws(mark, {False: cost, True: None}, 120.0)

    declared = ci.costs.timed("site", [drawn((0, 4), 600.0)], units=4)
    assert cut(declared) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    alone = ci.costs.timed("site", [drawn((unit, unit + 1), 150.0) for unit in range(4)], units=4)
    assert cut(ci.costs.kept_told("site", alone, declared)) == [(0, 1), (1, 2), (2, 3), (3, 4)]
    assert cut(ci.costs.kept_told("site", alone, {})) == [(0, 4)]


def test_a_sites_cost_counts_what_its_map_tasks_paid_between_draws_and_their_weighed_draws_apart(ci):
    """A site's cost from its map tasks' records (`costs.timed`), each a label's draws within its task's
    planned span: a task's setup is all it paid outside its draws, so a layout compiled between two labels'
    draws is setup (tools/layout_parity.py compiles each layout's step before its draws); and a weighed
    check's records, written at their own units (map_judge's `offset`), cost its weighed units by the span
    its task drew, apart from the unweighted ones whose local units they repeat (review of the site costs)."""
    def drawn(task: tuple[int, int], local: tuple[int, int], before: float, draws: float) -> dict:
        return {"site": "3.12::tests/test_site.py::test_site::label", "start": local[0], "stop": local[1],
                "task_start": task[0], "task_stop": task[1], "before": before, "draws": draws}

    found = ci.costs.timed("task", [
        # A task of 4 units: 30 s before its first label's draws (8 s), its second layout compiled for 50 s
        # before its second label's (12 s).
        drawn((0, 4), (0, 4), 30.0, 8.0), drawn((0, 4), (0, 4), 88.0, 12.0),
        # A weighed task drawing the plan's units 20 to 22, written at its check's own 0 to 2.
        drawn((20, 22), (0, 2), 40.0, 30.0)], units=20)
    assert found == {"task.setup": 60.0, "task.unit": 5.0, "task.weighed_unit": 15.0, "task.unit-0-4": 5.0,
                     "task.weighed_unit-20-22": 15.0}


def test_a_sites_cost_counts_what_its_draws_paid_once_with_its_setup(ci):
    """A site's arms compile at their first call, inside its first draw: a map task's record says that
    draw's seconds, the backend compiles JAX reported within it and its weighed check's weighing, and the
    site's cost counts what the draws paid once with the task's setup, a unit's seconds being a later
    draw's (`costs.timed`). Read as draws, a task of 2 units with a 300 s compile cost 155 s a unit, the
    plan cut it to the fewest units a task, and each finer task paid the compile again (row 5492). A task of
    one unit has no later draw, and tells its draw from JAX's own compile seconds; one whose compiles are
    reported at its whole draw tells nothing, and keeps its draw's seconds as its unit, never none."""
    def drawn(task: tuple[int, int], before: float, draws: float, **once: float) -> dict:
        return {"task_start": task[0], "task_stop": task[1], "before": before, "draws": draws, **once}

    found = ci.costs.timed("task", [
        # Five units: a first draw of 300 s and four later of 10 s each.
        drawn((0, 5), 60.0, 340.0, first=300.0, compiled=280.0, weighing=0.0),
        # One unit: its 310 s draw held 300 s of compiles.
        drawn((5, 6), 60.0, 310.0, first=310.0, compiled=300.0, weighing=0.0),
        # A weighed task of four units: 30 s of weighing, a first draw of 40 s and three later of 10 s.
        drawn((20, 24), 50.0, 100.0, first=40.0, compiled=25.0, weighing=30.0)], units=20)
    assert found == {"task.setup": 350.0, "task.unit": 10.0, "task.weighed_unit": 10.0, "task.unit-0-5": 10.0,
                     "task.unit-5-6": 10.0, "task.weighed_unit-20-24": 10.0}
    alone = ci.costs.timed("task", [drawn((0, 1), 60.0, 310.0, first=310.0, compiled=310.0, weighing=0.0)],
                           units=20)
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


def test_a_site_whose_map_tasks_armada_has_no_measure_of_weighs_the_target_not_its_judges_record(
        ci, tmp_path):
    """A site the last run reused ran no map task, so armada keeps no measure of any (it keeps what a run
    named); the durations record holds its judge's pooling, 2 s here, no measure of its draws. Each of its
    map tasks then weighs the target, never the record's seconds over its seeds, which would size a later
    wave of 85 s tasks as if each took a second."""
    site_checkout(tmp_path)
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(
        {"tests/test_site.py::test_light": 1.0, "tests/test_site.py::test_site": 2.0}))
    spans = [(0, 4), (4, 12), (12, 20)]
    names = [ci.site_task("3.12", "tests/test_site.py", "test_site", span) for span in spans]
    weighed = {entry["name"]: entry["weight"] for entry in ci.plan(30.0, {})}
    assert [weighed[name] for name in names] == [30.0, 30.0, 30.0]


def test_a_weighed_sites_units_are_map_tasks_of_their_own_past_its_unweighted_ones(ci, tmp_path):
    """A check-1 site that declares a weighed check, check1_shards(seeds=4, per_task=8, conditioning=2,
    conditioning_per_task=3), plans its unweighted units as without it (0 to 20, in tasks of at most 8) and
    its weighed check's 10 units past them (20 to 30, (1 + REDRAW) times 2) in tasks of at most 3, every one
    later (armada's `later`, drawn only where its judge asks), each unmeasured task of them weighing the
    target, and one judge waiting on all of them."""
    written(tmp_path, {"test_site.py": "import pytest\n"
                                       "@pytest.mark.check1_shards(seeds=4, per_task=8, conditioning=2, "
                                       "conditioning_per_task=3)\n"
                                       "def test_site():\n    pass\n"})
    assert ci.sites("tests/test_site.py") == {
        "test_site": ci.costs.Mark(units=20, per_task=8, line=2, timed=4, weighed=10, weighed_per_task=3)}
    entries = [entry for entry in ci.plan(30.0, {}) if entry["python"] == "3.12" and entry["split"]]
    spans = [(0, 4), (4, 12), (12, 20), (20, 23), (23, 26), (26, 29), (29, 30)]
    maps = [entry for entry in entries if "after" not in entry]
    assert [(entry["split"], entry.get("later", False)) for entry in maps] == [
        (f"test_site.draws-{start}-{stop}", start >= 4) for start, stop in spans]
    assert all(entry["weight"] == 30.0 for entry in maps[3:])
    (judge,) = [entry for entry in entries if "after" in entry]
    assert judge["after"] == [ci.site_task("3.12", "tests/test_site.py", "test_site", span) for span in spans]


def test_a_mark_the_plan_cannot_read_from_its_tests_decorator_is_refused(ci, tmp_path):
    """The plan reads a site's mark from the source, on the test's own decorator of literal counts, one a
    test: a mark of either kind written any other way, which its file's tasks would set aside with no task of
    its own planned, so that nothing ran its site, is refused, naming its line; a `shards` that is no mark (a
    mesh's) is no site. A class's method marked on its own decorator is a site, `Class.test`, whose tasks
    run its node alone."""
    test = "def test_site():\n    pass\n"
    for marks in ("pytestmark = pytest.mark.check1_shards(seeds=4, per_task=8)\n",
                  "pytestmark = pytest.mark.shards(units=20, per_task=8)\n",
                  "SEEDS = 4\n@pytest.mark.check1_shards(seeds=SEEDS, per_task=8)\n",
                  "UNITS = 20\n@pytest.mark.shards(units=UNITS, per_task=8)\n",
                  "@pytest.mark.check1_shards(seeds=4, per_task=0)\n",
                  "@pytest.mark.shards(units=0, per_task=8)\n",
                  "@pytest.mark.shards(seeds=4, per_task=8)\n",
                  "@pytest.mark.check1_shards(units=20, per_task=8)\n",
                  "@pytest.mark.shards\n",
                  "@pytest.mark.check1_shards(seeds=4, per_task=8)\n"
                  "@pytest.mark.shards(units=20, per_task=8)\n"):
        written(tmp_path, {"test_site.py": f"import pytest\n{marks}{test}"})
        with pytest.raises(SystemExit):
            ci.plan(30.0, {})
    written(tmp_path, {"test_site.py": f"import pytest\nmesh = layout.shards\n"
                                       f"@pytest.mark.shards(units=20, per_task=8)\n{test}"})
    assert ci.sites("tests/test_site.py") == {
        "test_site": ci.costs.Mark(units=20, per_task=8, line=3, timed=20)}
    written(tmp_path, {"test_site.py": "import pytest\nclass TestSite:\n"
                                       "    @pytest.mark.check1_shards(seeds=4, per_task=8)\n"
                                       "    def test_site(self):\n        pass\n"
                                       "    @pytest.mark.shards(units=30, per_task=8)\n"
                                       "    def test_work(self):\n        pass\n"})
    assert ci.sites("tests/test_site.py") == {
        "TestSite.test_site": ci.costs.Mark(units=20, per_task=8, line=3, timed=4),
        "TestSite.test_work": ci.costs.Mark(units=30, per_task=8, line=6, timed=30)}
    judges = [entry for entry in ci.plan(30.0, {}) if entry["python"] == "3.12" and "after" in entry]
    assert [(entry["split"], len(entry["after"])) for entry in judges] == [("TestSite.test_site", 3),
                                                                          ("TestSite.test_work", 4)]
    assert ci.session.pytest_command(["pytest"], ["tests/test_site.py"],
                                     "TestSite.test_work.draws-24-30") == [
        "pytest", "-p", "executed", "tests/test_site.py::TestSite::test_work"]


PARAMETERS = """import os
from pathlib import Path

import pytest


@pytest.mark.parametrize("form", [
    pytest.param("one", id="one", marks=pytest.mark.check1_shards(seeds=2, per_task=8)),
    pytest.param("two", id="two-rated", marks=[pytest.mark.check1_shards(seeds=4, per_task=8)]),
    "plain"])
def test_form(form):
    with Path(f"runs-{form}").open("a") as runs:
        runs.write(os.environ.get("DEW_CHECK1_DRAWS", "whole") + " ")
"""
"""A test of three parameters, two marked as check-1 sites of their own seeds (one in a list of marks), one
unmarked."""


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
        "test_form[heavy-one]": ci.costs.Mark(units=staged_units(128), per_task=16, line=2, timed=128)}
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


def test_a_marked_parameter_is_a_site_of_its_own_whose_tasks_run_it_alone(ci, tmp_path, monkeypatch):
    """A parameter marked check1_shards in its test's one literal parametrize list, `pytest.param(...,
    id="<id>", marks=...)`, is a site of its own, `test[id]`: its own map tasks and judge, which run its node
    alone, while the file's own row runs its unmarked parameters and none of its marked ones (Main's ruling,
    2026-11-09: test_recurrence's hook combinations each a check-1 site of its own seeds); a marked parameter
    with no literal id, or of a test parametrized twice, is refused, naming its line."""
    out = site_checkout(tmp_path, PARAMETERS)
    recorded = {"tests/test_site.py::test_form[plain]": 1.0}
    (tmp_path / "tests/test_durations.json").write_text(json.dumps(recorded))
    assert ci.sites("tests/test_site.py") == {
        "test_form[one]": ci.costs.Mark(units=staged_units(2), per_task=8, line=8, timed=2),
        "test_form[two-rated]": ci.costs.Mark(units=staged_units(4), per_task=8, line=9, timed=4)}
    entries = planned(ci, 30.0)
    judges = {entry["split"]: entry for entry in entries.values() if "after" in entry}
    assert sorted(judges) == ["test_form[one]", "test_form[two-rated]"]
    whole = next(entry for entry in entries.values() if entry["split"] == "" and "3.12:tests/test_site.py"
                 in entry["rows"])
    assert entry_task(ci, monkeypatch, whole, out) == 0
    first = entries[judges["test_form[one]"]["after"][0]]
    assert first["split"] == "test_form[one].draws-0-2"
    assert entry_task(ci, monkeypatch, first, out, artifacts=tmp_path / ".verdict/first") == 0
    ran = {form: (tmp_path / f"runs-{form}").read_text().split() for form in ("one", "two", "plain")
           if (tmp_path / f"runs-{form}").exists()}
    assert ran == {"plain": ["whole"], "one": ["0:2"]}
    mark = "marks=pytest.mark.check1_shards(seeds=2, per_task=8)"
    for parameters in (f'pytest.param("one", {mark})', f'pytest.param("one", id="o.ne", {mark})'):
        written(tmp_path, {"test_site.py": "import pytest\n"
                                           f"@pytest.mark.parametrize('form', [{parameters}])\n"
                                           "def test_form(form):\n    pass\n"})
        with pytest.raises(SystemExit):
            ci.plan(30.0, {})
    written(tmp_path, {"test_site.py": "import pytest\n@pytest.mark.parametrize('side', [1, 2])\n"
                                       "@pytest.mark.parametrize('form', [pytest.param('one', id='one', "
                                       "marks=pytest.mark.check1_shards(seeds=2, per_task=8))])\n"
                                       "def test_form(form, side):\n    pass\n"})
    with pytest.raises(SystemExit):
        ci.plan(30.0, {})


def test_sites_past_one_judges_jobs_inputs_together_are_planned_and_one_past_it_alone_is_refused(
        ci, tmp_path, monkeypatch):
    """armada cuts the judges of one environment and size into as many judges' jobs as keep each within
    the map tasks' artifacts one job takes (MAX_INPUTS, armada's MAX_INPUT_RUNS; its `judgeChunks`), so
    marks whose map tasks pass it together are planned, every judge waiting on all of its own (Dew's
    base/kernels, 2026-11-02: 1,050 map tasks were refused). A site whose map tasks alone pass it would be
    a judge no job takes, and is refused by the plan before any task runs, naming its line."""
    def marked(mark: str) -> str:
        return f"import pytest\n\n@pytest.mark.{mark}\ndef test_site():\n    pass\n"

    # Two sites a Python, each within one job's inputs and past them together on every Python.
    seeds = ci.costs.MAX_INPUTS // (2 * staged_units(1))
    units = ci.costs.MAX_INPUTS - 1
    written(tmp_path, {"test_a.py": marked(f"check1_shards(seeds={seeds}, per_task=1)"),
                       "test_b.py": marked(f"shards(units={units}, per_task=1)")})
    # Cold, as the census plans every site on every Python.
    judges = [entry for entry in ci.plan(120.0, {}, census=True) if "after" in entry]
    assert len(judges) == 2 * len(ci.PYTHONS)
    assert sum(len(entry["after"]) for entry in judges) > ci.costs.MAX_INPUTS
    assert max(len(entry["after"]) for entry in judges) <= ci.costs.MAX_INPUTS
    written(tmp_path, {"test_b.py": marked(f"shards(units={ci.costs.MAX_INPUTS + 1}, per_task=1)")})
    with pytest.raises(SystemExit):
        ci.plan(120.0, {})
    assert ci.sites("tests/test_b.py")["test_site"].line == 3


def test_a_map_task_draws_into_the_artifacts_armada_names_it_and_exits_1_where_its_draws_fail(
        ci, tmp_path, monkeypatch):
    """A map task draws its seeds into the artifacts directory armada names it (ARMADA_ARTIFACTS); one whose
    draws fail writes its red row and exits 1, which armada reads as a map task that did not pass."""
    out = site_checkout(tmp_path, SITE + RED_SITE)
    entries = planned(ci)
    first = entries[ci.site_task("3.12", "tests/test_site.py", "test_site", (0, 4))]
    assert entry_task(ci, monkeypatch, first, out, artifacts=tmp_path / ".verdict/first") == 0
    assert sorted(path.name for path in (tmp_path / ".verdict/first").iterdir()) == ["site.0-4.pkl"]
    red = entries[ci.site_task("3.12", "tests/test_site.py", "test_red_site", (2, 7))]
    assert entry_task(ci, monkeypatch, red, out, artifacts=tmp_path / ".verdict/red") == 1
    [row] = json.loads(out.read_text())["rows"]
    assert (row["name"], row["exitCode"], row["kind"]) == (
        "3.12:tests/test_site.py#test_red_site.draws-2-7", 1, "nodes")


def test_a_judge_judges_its_map_tasks_pooled_draws_from_its_inputs_and_refuses_a_pool_short_of_them(
        ci, tmp_path, monkeypatch):
    """Check 1 itself (tests/reference_error.py), as a task runs it: a product on par, marked to draw its 80
    seeds 40 a map task, plans two map tasks, each drawing its seeds into its artifacts and judging nothing,
    and a judge that pools whatever its inputs hold (ARMADA_INPUTS) and passes, the site's row green and
    timing, beside its pooling, what its map tasks' records say they paid before their first draw and each
    unit they drew (`site_costs`), which the next plan cuts the site by (`rate`); the file's own row runs the
    rest of the file alone. A judge whose inputs miss a map task's seeds is refused (the gate's
    PoolRefused), never judged."""
    out = site_checkout(tmp_path, f"""import sys
from pathlib import Path

sys.path.insert(0, {str(ROOT / "tests")!r})
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact


def draw(seed):
    rng = np.random.default_rng([2641, seed])
    return (jnp.asarray(rng.standard_normal((16, 64)), jnp.float32),
            jnp.asarray(rng.standard_normal((64, 8)), jnp.float32))


def test_light():
    with Path("runs-light").open("a") as runs:
        runs.write("x")


@pytest.mark.check1_shards(seeds=16, per_task=40)
def test_site():
    assert_as_exact(jnp.matmul, jnp.matmul, draw, "a product sharded across map tasks", seeds=16)
""")
    entries = planned(ci)
    judge = entries[ci.site_task("3.12", "tests/test_site.py", "test_site")]
    inputs = tmp_path / ".verdict/inputs"
    for index, name in enumerate(judge["after"]):
        assert entry_task(ci, monkeypatch, entries[name], out, artifacts=inputs / "job" / str(index)) == 0
    assert entry_task(ci, monkeypatch, entries["3.12-1"], out) == 0
    [own] = json.loads(out.read_text())["rows"]
    assert entry_task(ci, monkeypatch, judge, out, inputs=inputs) == 0
    [row] = json.loads(out.read_text())["rows"]
    assert [(found["name"], found["exitCode"], sorted(found["tests"])) for found in (own, row)] == [
        ("3.12:tests/test_site.py", 0, ["tests/test_site.py::test_light"]),
        ("3.12:tests/test_site.py#test_site", 0, ["tests/test_site.py::test_site"])]
    task = ci.site_task("3.12", "tests/test_site.py", "test_site")
    costs = {key: seconds for key, seconds in row["timings"].items() if key != row["name"]}
    spans = [entries[name]["split"].rpartition(".draws-")[2].split("-") for name in judge["after"]]
    from remote_cache import HOST

    words = {"setup", "unit",
             *(ci.costs.span_word(int(start), int(stop), weighed=False) for start, stop in spans),
             *(ci.costs.took_word(int(stop) - int(start), HOST.cpu_class(), weighed=False)
               for start, stop in spans)}
    assert sorted(costs) == sorted(ci.costs.costed(task, word) for word in words)
    assert all(seconds > 0 for seconds in costs.values()), costs
    # The judge says the class its pooled draws were drawn on, here this host's, never its own as such.
    assert row["draw_classes"] == [ci.run_keys.cpu_class()]
    shutil.rmtree(inputs / "job/0")
    assert entry_task(ci, monkeypatch, judge, out, inputs=inputs) == 0
    [row] = json.loads(out.read_text())["rows"]
    assert (row["name"], row["exitCode"]) == ("3.12:tests/test_site.py#test_site", 1)
    assert row["first_failure"].partition(":")[0].rpartition(".")[2] == "PoolRefused"


def test_a_judge_asks_for_its_later_draws_only_where_its_first_stage_finds_something(ci, tmp_path,
                                                                                     monkeypatch):
    """Check 1 as armada runs a site with later map tasks: the first stage's map task draws the declared
    seeds, and the judge over them alone passes where the first stage passes, its row green and asking
    nothing, and where it finds something writes its ask (LATER, `ask_later`) and its row is red and asks
    for more (armada's `more`); once the later map tasks have drawn, the judge over them all judges as one
    that drew every seed (Main, 2026-11-02: the second stage drawn every run, read only where the first
    found something)."""
    out = site_checkout(tmp_path, GATED)
    entries = planned(ci)

    def judged(test: str, drawn: list[dict]) -> dict:
        inputs = tmp_path / f".verdict/inputs-{test}-{len(drawn)}"
        for index, entry in enumerate(drawn):
            assert entry_task(ci, monkeypatch, entry, out, artifacts=inputs / "job" / str(index)) == 0
        judge = entries[ci.site_task("3.12", "tests/test_site.py", test)]
        assert entry_task(ci, monkeypatch, judge, out, artifacts=tmp_path / f".verdict/judge-{test}",
                          inputs=inputs) == 0
        [row] = json.loads(out.read_text())["rows"]
        return row

    for test in ("test_on_par", "test_halved"):
        judge = entries[ci.site_task("3.12", "tests/test_site.py", test)]
        maps = [entries[name] for name in judge["after"]]
        assert [entry.get("later", False) for entry in maps] == [False, True, True]
        first = judged(test, maps[:1])
        if test == "test_on_par":
            assert (first["exitCode"], first.get("more")) == (0, None)
            continue
        assert (first["exitCode"], first.get("more")) == (1, True)
        assert first["first_failure"].partition(":")[0].rpartition(".")[2] == "LaterUnits"
        asked = json.loads((tmp_path / ".verdict/judge-test_halved/check1-later.json").read_text())
        assert (asked["from"], asked["to"]) == (16, 80)
        whole = judged(test, maps)
        assert (whole["exitCode"], whole.get("more")) == (1, None)
        assert whole["first_failure"].partition(":")[0].rpartition(".")[2] == "GateFailure"


GATED = f"""import sys

sys.path.insert(0, {str(ROOT / "tests")!r})
import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import assert_as_exact


def draw(seed):
    rng = np.random.default_rng([2641, seed])
    return (jnp.asarray(rng.standard_normal((16, 64)), jnp.float32),
            jnp.asarray(rng.standard_normal((64, 8)), jnp.float32))


def halved(x, w):
    return (x.astype(jnp.bfloat16) @ w.astype(jnp.bfloat16)).astype(jnp.float32)


@pytest.mark.check1_shards(seeds=16, per_task=40)
def test_on_par():
    assert_as_exact(jnp.matmul, jnp.matmul, draw, "a product on par", seeds=16)


@pytest.mark.check1_shards(seeds=16, per_task=40)
def test_halved():
    assert_as_exact(halved, jnp.matmul, draw, "a halved product", seeds=16)
"""
"""Two check-1 sites of 16 seeds, each a map task of 40: a product on par, which its first stage decides,
and a halved one, which its first stage finds something in, so its judge asks for its second stage and then
fails it."""


def test_a_site_whose_last_judgement_needed_its_later_draws_draws_them_in_the_first_wave(
        ci, tmp_path, monkeypatch, cache_worker):
    """Check 1 as armada runs a site with the test cache on, each task recording its row on its class: a
    judge that needed its later map tasks (it asked for them, then judged them all) says so in its row, and
    the next plan of its file, its inputs changed, draws them in the first wave beside its first stage's, the
    judge then asking for nothing; a site its first stage decided keeps them later. The halved site's judge is
    red, its record keyed by nothing, and the plan reads it all the same."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, GATED)

    def judged(test: str, drawn: list[dict], entries: dict[str, dict], run: str) -> dict:
        inputs = tmp_path / f".verdict/inputs-{run}-{test}-{len(drawn)}"
        for index, entry in enumerate(drawn):
            assert entry_task(ci, monkeypatch, entry, out, artifacts=inputs / "job" / str(index)) == 0
        judge = entries[ci.site_task("3.12", "tests/test_site.py", test)]
        assert entry_task(ci, monkeypatch, judge, out, artifacts=tmp_path / f".verdict/judge-{run}-{test}",
                          inputs=inputs) == 0
        [row] = json.loads(out.read_text())["rows"]
        return row

    def maps(entries: dict[str, dict], test: str) -> list[dict]:
        return [entries[name] for name in entries[ci.site_task("3.12", "tests/test_site.py", test)]["after"]]

    def waves(entries: dict[str, dict], test: str) -> list[bool]:
        return [entry.get("later", False) for entry in maps(entries, test)]

    entries = planned(ci)
    assert waves(entries, "test_on_par") == waves(entries, "test_halved") == [False, True, True]
    first = judged("test_on_par", maps(entries, "test_on_par")[:1], entries, "first")
    assert (first["exitCode"], first.get("check1_later")) == (0, False)
    halved = maps(entries, "test_halved")
    asked = judged("test_halved", halved[:1], entries, "first")
    assert (asked["exitCode"], asked.get("more"), asked.get("check1_later")) == (1, True, True)
    whole = judged("test_halved", halved, entries, "first")
    assert (whole["exitCode"], whole.get("more"), whole.get("check1_later")) == (1, None, True)
    # The file changed, so both sites run again: the halved site's later draws are in the first wave.
    source = tmp_path / "tests/test_site.py"
    source.write_text(source.read_text() + "\nCHANGED = 1\n")
    again = planned(ci)
    assert (waves(again, "test_on_par"), waves(again, "test_halved")) == ([False, True, True],
                                                                          [False, False, False])
    # Its judge over them all asks for nothing, and judges as the one that asked did.
    eager = judged("test_halved", maps(again, "test_halved"), again, "again")
    assert (eager["exitCode"], eager.get("more"), eager.get("check1_later")) == (1, None, True)
    assert eager["first_failure"].partition(":")[0] == whole["first_failure"].partition(":")[0]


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


def replanned_once_its_draws_change(ci, tmp_path: Path) -> list[dict]:
    """The site's file kept whole by the plan after its cached run, its site among it, none of its tasks
    run; then, a module only its draws ran (src/draws.py) changed, its site planned again and the file's
    own row kept: the entries the plan then runs."""
    kept, ran = planned_now(ci)
    assert kept == {("tests/test_site.py", ""), ("tests/test_site.py", "test_site")} and ran == []
    (tmp_path / "src/draws.py").write_text(DRAWS.replace("' '", "','"))
    kept, ran = planned_now(ci)
    assert kept == {("tests/test_site.py", "")}
    return ran


def planned_now(ci) -> tuple[set[tuple[str, str]], list[dict]]:
    """The rows the plan keeps, and the entries it runs, each holding a row no kept task reads."""
    entries = list(planned(ci).values())
    kept = {held for entry in entries for held in ci.kept_of(entry["tests"].split())[1]}
    return kept, [entry for entry in entries if ci.session.KEPT_AT not in entry["tests"]]


@KINDS
def test_a_kept_judge_plans_no_map_task_and_its_key_covers_what_its_draws_ran(
        ci, tmp_path, monkeypatch, cache_worker, site):
    """A site's judge green on exactly these inputs is kept whole, a check-1 site's and a `shards` test's
    alike: the plan runs none of its map tasks and not its judge, whose row a kept task reads. Its key is the
    site's, its map tasks' inputs (each among its artifacts) with its own, so a module only its draws ran
    (src/draws.py), changed, plans that site's map tasks and judge again and nothing else: the file's own
    row, which never ran it, stays kept."""
    run_cached(ci, tmp_path, monkeypatch, cache_worker, site, later=True)
    assert runs(tmp_path) == [1, 3, 1]
    ran = replanned_once_its_draws_change(ci, tmp_path)
    [again] = [entry for entry in ran if "after" in entry]
    maps = [entry for entry in ran if "after" not in entry]
    assert {ci.session.SITE.fullmatch(entry["split"])["test"] for entry in ran} == {"test_site"}
    assert maps and set(again["after"]) == {entry["name"] for entry in maps}


PARAMETERED = SITE.replace("@pytest.mark.check1_shards(seeds=4, per_task=8)\ndef test_site():",
                           "@pytest.mark.parametrize(\"form\", [pytest.param(\"dense\", id=\"dense\", "
                           "marks=pytest.mark.check1_shards(seeds=4, per_task=8))])\ndef test_site(form):")
"""The site of one parameter, `test_site[dense]`: its group's name holds brackets, outside the Worker's key
alphabet."""


def test_a_parametrized_sites_row_is_kept_under_a_key_the_worker_takes_and_reused_cached(
        ci, tmp_path, monkeypatch, cache_worker):
    """A site of one parameter (`test_site[dense]`) records its judge's row under a place the Worker takes
    (`rows.spelled`), so an unchanged rerun keeps it, its tasks unrun, and the task that reads it reports it
    `cached` (2026-11-18: every such row's record was refused before any request, 19,218 lookups from 11-13
    on, and none was reused)."""
    assert PARAMETERED != SITE
    run_cached(ci, tmp_path, monkeypatch, cache_worker, PARAMETERED, later=True)
    kept, ran = planned_now(ci)
    assert ("tests/test_site.py", "test_site[dense]") in kept and ran == []
    out = tmp_path / ".verdict/verdict.json"
    rows = []
    for entry in planned(ci).values():
        assert entry_task(ci, monkeypatch, entry, out) == 0
        rows += json.loads(out.read_text())["rows"]
    [judged] = [row for row in rows if row["name"] == "3.12:tests/test_site.py#test_site[dense]"]
    assert judged["exitCode"] == 0 and judged["cached"]


def test_a_judge_after_a_cut_finer_than_declared_is_kept_on_what_its_map_tasks_drew(
        ci, tmp_path, monkeypatch, cache_worker):
    """A site cut finer than its mark declares (its measured rate past two targets, `cut_draws`) is judged
    over the map tasks that ran, and its judge keys on their inputs whatever their spans, so it is kept whole
    as a judge after its declared cut is, and a module only its draws ran, changed, plans it again (the review
    of row 4376: a judge read its declared cut's map tasks alone, found none, and kept no key)."""
    first = ci.site_task("3.12", "tests/test_site.py", "test_site", (0, 4))
    run_cached(ci, tmp_path, monkeypatch, cache_worker, SITE, later=True, target=30.0,
               timings={"rows": {first: 160.0}})
    # 40 s a seed: 1 a task within two targets' 60 s, 20 map tasks where the declared cut makes 3.
    assert runs(tmp_path) == [1, 20, 1]
    ran = replanned_once_its_draws_change(ci, tmp_path)
    assert {ci.session.SITE.fullmatch(entry["split"])["test"] for entry in ran} == {"test_site"}


def test_a_judge_green_on_its_first_stage_is_kept_though_its_later_map_tasks_never_ran(
        ci, tmp_path, monkeypatch, cache_worker):
    """A check-1 site whose judge's first stage finds nothing, as armada runs it: its later map tasks never
    run, and its judge, green over its first stage's draws alone, keys on those map tasks' inputs with its
    own, so it is kept whole on them: the plan runs none of its map tasks and not its judge. A module its
    draws ran (src/draws.py), changed, plans them again."""
    run_cached(ci, tmp_path, monkeypatch, cache_worker,
               SITE.replace("held[-1][1] == 20", "held[-1][1] == 4"), later=False)
    assert runs(tmp_path) == [1, 1, 1]
    ran = replanned_once_its_draws_change(ci, tmp_path)
    [again] = [entry for entry in ran if "after" in entry]
    assert len(again["after"]) == 3 and len(ran) == 4


def test_a_sites_judge_and_map_tasks_leave_its_files_cut_and_recorded_times_as_they_were(ci, tmp_path):
    """The durations fold sets a site's judge row aside, its pooling no measure of its draws, and keeps the
    site's recorded seconds as they were; a judge armada did not run
    (a row of its task's name) is no file's. The file's cut reads its own rows, neither a map task's seconds,
    which armada keeps under the task's name, nor its judge's, and a Python without them borrows none. The
    verdict is of the checkout's own commit, so the fold reads its file as unchanged since the verdict ran."""
    site_checkout(tmp_path)
    git(tmp_path, "init", "-q")
    git(tmp_path, "add", "tests")
    git(tmp_path, "commit", "-qm", "the site")
    record = json.loads((tmp_path / "tests/test_durations.json").read_text())
    judge = ci.site_task("3.12", "tests/test_site.py", "test_site")
    verdict = {"sha": git(tmp_path, "rev-parse", "HEAD").strip(), "rows": [
        {"name": "3.12:tests/test_site.py", "exitCode": 0, "seconds": 2.0,
         "tests": {"tests/test_site.py::test_light": 2.0}},
        {"name": "3.12:tests/test_site.py#test_site", "exitCode": 0, "seconds": 5.0,
         "tests": {"tests/test_site.py::test_site": 5.0}},
        {"name": judge, "exitCode": 1, "output": "its map tasks did not all pass"}]}
    assert ci.folded(record, verdict, 30.0) == record
    verdict["rows"][0]["tests"]["tests/test_site.py::test_new"] = 1.0
    assert ci.folded(record, verdict, 30.0) == {**record, "tests/test_site.py::test_light": 2.0,
                                                "tests/test_site.py::test_new": 1.0}
    timings = {"rows": {"3.12:tests/test_site.py": 2.0, "3.12:tests/test_site.py#test_site": 5.0,
                        ci.site_task("3.12", "tests/test_site.py", "test_site", (0, 8)): 70.0}}
    assert ci.measured_cut(timings, "3.12", "tests/test_site.py") == (2.0, 1)
    assert ci.borrowed(timings, "3.14")["rows"] == {**timings["rows"], "3.14:tests/test_site.py": 2.0,
                                                    "3.14:tests/test_site.py#test_site": 5.0}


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
