"""A check-1 site run as armada's map and judge by Dew's CI (tools/armada/ci.py `sites`, `site_entries`): its
seeds sharded across map tasks that record their draws and one judge that pools them, on small test files
written here, each task run as armada starts it."""

import json
import os
import re
import shutil
import sys
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import NamedTuple

import pytest
from armada_support import TASK, cached, dealt, graded_exit, interpreter, loaded, task_argv, written
from tool_support import descriptors, load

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
"""A light test and a site of 4 declared seeds, 8 draws a map task: its maps draw seeds 0 to 20 (check 1's two
stages) from src/draws.py, which its judge never runs."""

WITNESS = SITE.replace("@pytest.mark.check1_shards(seeds=4, per_task=8)",
                       "@pytest.mark.shards(units=20, per_task=8)")
"""The same file, its site work 20 units of its own, 8 a map task (`shards`)."""
KINDS = pytest.mark.parametrize("site", [SITE, WITNESS], ids=["check1_shards", "shards"])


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


CUT = "tests/test_cut.py"


def taking(warm: float | None, cold: float | None = None, tests: Iterable[int] = range(8)) -> dict:
    """`CUT`'s `tests`, each recorded at its `warm` and `cold` seconds; unrecorded at None."""
    return {at: None if warm is None else [warm, cold, 0] for at in tests}


def groups(*seconds: float | None) -> dict[str, float]:
    """A whole cut's groups by their splits, each what it ran; one of None went unmeasured."""
    return {f"{at}/{len(seconds)}": ran for at, ran in enumerate(seconds, start=1) if ran is not None}


def timed(rows: dict[str, float] | None = None, whole: float | None = None,
          members: dict[str, tuple[int | str, ...]] | None = None, work: dict[int, float] | None = None,
          **tagged: str) -> dict:
    """armada's timings of `CUT` on 3.12: its `rows` by their splits ("" its whole file's), its file's
    `whole`, the tests a group held (`members`) and each took (`work`), and the splits `tagged` cold, deadline
    or unproven ("file" its file's, "row" its whole row's)."""
    def key(split: str) -> str:
        return f"3.12:{CUT}#{split}" if split not in ("", "file", "row") else f"3.12:{CUT}"

    held: dict[str, dict | list] = {"rows": {key(split): seconds for split, seconds in (rows or {}).items()}}
    if whole is not None:
        held["files"] = {key(""): whole}
    for tag, splits in tagged.items():
        for kind in ("files", "rows"):
            held[f"{tag}_{kind}"] = [key(split) for split in splits.split()
                                     if (split == "file") == (kind == "files")]
    if members is not None:
        held["row_members"] = {key(split): [f"{CUT}::test_{at}" for at in tests]
                               for split, tests in members.items()}
    if work is not None:
        held["pytest_work"] = {f"3.12:0:{CUT}::test_{at}": seconds for at, seconds in work.items()}
    return held


class Late(NamedTuple):
    """A task whose tests an earlier run timed out at `by`: its own `weight`, the open deadline beside it."""

    weight: float | tuple[float, float]
    by: float = 900.0


class Planned(NamedTuple):
    """`CUT`, its tests recorded at `record`, planned for `target` seconds by `timings`: each task's weight,
    or the bounds of it."""

    record: dict
    target: float
    timings: dict
    expected: list
    source: str = "def test_{}():\n    pass\n"
    census: bool = False
    gone: dict | None = None
    """The tests `CUT` no longer has, as recorded."""


def under(seconds: float) -> tuple[float, float]:
    return 0.0, seconds


OVER = (900.0, 1000.0)
"""The one task that carries a 900 s timeout nothing has attributed, once."""

COLD_SETUP = [Late(890.0, 970.0), Late(890.0, 970.0), Late(810.0, 970.0)]
"""Eight tests of 15 s warm and 80 s cold cut in three past a setup of 650 s, whose halves ran 970 s cold."""

MIDDLE = {"2/3": (3, 4, 5)}
"""What the second of three groups of eight tests held."""

TIMED_OUT = groups(50.0, 900.0, 50.0)
SIXTEEN = {f"{at}/16": 5.0 for at in range(1, 17)}
SHARED = "@pytest.mark.shared_setup('one')\ndef test_{}():\n    pass\n"

CUTS = {
    # A cut more than twice as fine as its seconds need is cut afresh into the fewest groups, one within twice
    # kept; what went unmeasured is imputed at the measured pace; a file no run measured is cut by its record,
    # one measured whole at its pace, its excess no group's setup.
    "too fine": Planned(taking(10, tests=range(12)), 100, timed(groups(*[20.0] * 12)), [60.0] * 4),
    "fine enough": Planned(taking(10, tests=range(12)), 100, timed(groups(*[40.0] * 12)), [under(100)] * 12),
    "kept": Planned(taking(10, tests=range(12)), 100, timed(groups(*[60.0] * 4)), [60.0] * 4),
    "one group unmeasured": Planned(taking(10, tests=range(12)), 100, timed(groups(60, 60, 60, None)),
                                    [60.0] * 4),
    "unmeasured": Planned(taking(10, tests=range(12)), 100, timed(), [60.0] * 2),
    "measured whole": Planned(taking(10, tests=range(12)), 100, timed({"": 480.0}), [80.0] * 6),
    # Recorded cold seconds floor a warm measure, whole or cut, also at the wall budget.
    "warm whole, cold tests": Planned(taking(5, 30, range(12)), 100, timed(whole=60.0), [90.0] * 4),
    "warm halves, cold tests": Planned(taking(5, 30, range(12)), 100, timed(groups(30, 30)), [90.0] * 4),
    "warm thirds, cold tests": Planned(taking(5, 30, range(12)), 100, timed(groups(20, 20, 20)), [120.0] * 3),
    "past the wall when cold": Planned(taking(10, 80, range(24)), 675, timed(groups(120, 120)), [640.0] * 3),
    # A group's setup is told on its own row's basis, warm or cold, before cold tests are added, on another
    # interpreter's census too; a warm whole run wins over older cold groups.
    "a warm setup": Planned(taking(15, 80), 675, timed(groups(710, 710)),
                            [Late(890.0, 710.0)] * 2 + [Late(810.0, 710.0)]),
    "a cold setup": Planned(taking(15, 80), 675, timed(groups(970, 970), cold="1/2 2/2"), COLD_SETUP),
    "a setup of each": Planned(taking(15, 80), 675, timed(groups(710, 970), cold="2/2"), COLD_SETUP),
    "a borrowed setup": Planned(taking(15, 80), 675, timed(groups(970, 970), cold="1/2 2/2"),
                                COLD_SETUP, census=True),
    "a borrowed cold whole": Planned(taking(15, 80), 675, timed(whole=1290.0, cold="file"), [645.0] * 2,
                                     census=True),
    "a warm whole over cold halves": Planned(taking(15, 80), 650,
                                             timed(groups(970, 970), 150.0, cold="1/2 2/2"),
                                             COLD_SETUP),
    # One setup joins groups into a whole within the target.
    "halves of 670 s past 650": Planned(taking(15, 80), 650, timed(groups(90, 350), cold="2/2"), [350.0] * 2),
    "halves of 670 s within 680": Planned(taking(15, 80), 680, timed(groups(90, 350), cold="2/2"), [670.0]),
    "one setup within 650": Planned(taking(15, 50), 650, timed(groups(260, 400), cold="2/2"), [600.0]),
    "one setup past 550": Planned(taking(15, 50), 550, timed(groups(260, 400), cold="2/2"), [400.0] * 2),
    "warm halves joined": Planned(taking(50), 650, timed(groups(400, 400)), [600.0]),
    # Seconds a test's work includes never count its group's setup again (row 19054).
    "work beside its groups": Planned(taking(80, tests=range(4)), 480, timed(
        groups(450, 450), work=dict.fromkeys(range(4), 225.0)), [450.0] * 2),
    # A timeout keeps its 900 s once, on the group that held its tests, and paces no other (rows 19033, 19053,
    # 19058): over a whole cut, a partial one, one beside an older cut, and one across another cut's groups.
    "a timeout": Planned(taking(18.75), 480, timed(TIMED_OUT, members=MIDDLE),
                         [under(350), OVER, under(350)]),
    "a timeout, its tests since green": Planned(taking(18.75), 480, timed(
        TIMED_OUT, members=MIDDLE, work=dict.fromkeys((3, 4, 5), 200.0)), [under(350), OVER, under(350)]),
    "a timeout in a partial cut": Planned(taking(18.75), 480, timed(groups(50, 900, None), members=MIDDLE),
                                          [under(350), OVER, under(350)]),
    "a timeout beside a whole run": Planned(taking(18.75), 480, timed(
        groups(50, 900, None), 450.0, members=MIDDLE), [under(350), OVER, under(350)]),
    "a timeout beside older halves": Planned(taking(18.75), 480, timed(
        groups(300, 300) | {"2/3": 900.0}, members=MIDDLE), [under(350), OVER, under(350)]),
    "a timeout across partial cuts": Planned(taking(18.75), 480, timed(
        groups(150, 150, None) | {"2/4": 900.0}, members={"2/4": (2, 3)}),
        [under(250), OVER, under(250), under(250)]),
    "a timeout across a slow cut": Planned(taking(18.75), 480, timed(
        groups(50, 800, None) | {"2/4": 900.0}, members={"2/4": (2, 3)}),
                                           [under(60), OVER, under(60), under(60)]),
    "a timeout across a slow cold group": Planned(taking(18.75, 25), 480, timed(
        groups(50, 800, 50) | {"2/4": 900.0}, members={"2/4": (2, 3)}, cold="2/3"),
        [under(70), OVER, under(70), under(70)]),
    # Runs past the budget, timed out or unproven supply no setup and no pace to other groups or finer cuts
    # (rows 19083, 19099): the work stays the record's, the deadline stands beside it.
    "every older half past the budget": Planned(taking(18.75, 25), 480, timed(
        groups(800, 800) | {"2/3": 900.0}, members=MIDDLE, cold="1/2"), [under(100), OVER, under(100)]),
    "both halves timed out": Planned(taking(100), 480, timed(
        groups(900, 900), members={"1/2": (0, 1, 2, 3), "2/2": (4, 5, 6, 7)}, deadline="1/2 2/2"),
                                     [900.0] * 2),
    "both halves unproven": Planned(taking(100), 480, timed(groups(900, 900), unproven="1/2 2/2"),
                                    [Late(400.0)] * 2),
    "both halves timed out, cut finer": Planned(taking(100, 200), 480, timed(
        groups(900, 900), members={"1/2": (0, 1, 2, 3), "2/2": (4, 5, 6, 7)}, deadline="1/2 2/2"),
        [Late(400.0)] * 4),
    "both halves unproven, cut finer": Planned(taking(100, 200), 480, timed(
        groups(900, 900), unproven="1/2 2/2"), [Late(400.0)] * 4),
    "a timed-out and an unproven half beside a timeout": Planned(taking(25), 480, timed(
        groups(900, 400) | {"2/3": 900.0}, members=MIDDLE, deadline="1/2 2/3", unproven="2/2"),
        [Late(under(100)), Late(OVER), Late(under(100))]),
    **{f"{name} beside a timeout": Planned(taking(25), 480,
                                           timed(rows | {"2/3": 900.0}, whole, MIDDLE, **tagged),
                                           [under(100), OVER, under(100)])
       for name, rows, whole, tagged in (
           ("two unproven halves", groups(400, 400), None, {"deadline": "2/3", "unproven": "1/2 2/2"}),
           ("an unproven third", groups(400, None, None), None, {"deadline": "2/3", "unproven": "1/3"}),
           ("an unproven whole row", {"": 450.0}, None, {"unproven": "row"}),
           ("an unproven whole file", {}, 450.0, {"unproven": "file"}))},
    # A whole file's timeout is cut by its record, beside older green halves too.
    "a whole file timed out": Planned(taking(25), 480, timed(whole=900.0, deadline="file"),
                                      [Late(100.0)] * 2),
    "a whole file unproven": Planned(taking(25), 480, timed(whole=900.0, unproven="file"), [Late(100.0)] * 2),
    "a whole row unproven": Planned(taking(25), 480, timed({"": 900.0}, unproven="row"), [Late(100.0)] * 2),
    "a whole file timed out over green halves": Planned(taking(25), 480, timed(
        groups(200, 200), 900.0, deadline="file"), [Late(200.0)] * 2),
    "a whole row timed out over green halves": Planned(taking(25), 480, timed(
        {"": 900.0} | groups(200, 200), deadline="row"), [Late(200.0)] * 2),
    "a short unproven whole": Planned(taking(100), 480, timed({"": 200.0}, unproven="row"), [400.0] * 2),
    "an unproven whole past the target's bound": Planned(taking(12.5), 300,
                                                         timed({"": 500.0}, unproven="row"),
                                                         [Late(50.0, 500.0)] * 2),
    # A deadline whose tests are known stays with them; one whose are not is every task's.
    "a short deadline": Planned(taking(12.5), 480, timed(groups(50, 400, 50), deadline="2/3"),
                                [Late(under(500), 400.0)] * 3),
    "a short deadline over older halves": Planned(taking(12.5), 480, timed(
        groups(500, 500) | {"2/3": 400.0}, deadline="2/3"), [Late(under(500), 400.0)] * 3),
    "a short deadline over older halves and a quarter": Planned(taking(12.5), 480, timed(
        groups(500, 500) | {"2/3": 400.0, "1/4": 550.0}, deadline="2/3"), [Late(under(600), 400.0)] * 4),
    "a deadline of known tests over a slow quarter": Planned(taking(12.5), 480, timed(
        groups(500, 500) | {"2/3": 900.0, "1/4": 950.0}, members={"2/3": (3, 4), "1/4": (0, 1)},
        deadline="2/3"),
        [(950.0, 1000.0), Late(under(500)), Late(under(500)), under(500)]),
    "a timeout, its first test since deleted": Planned(taking(50, tests=range(1, 6)), 480, timed(TIMED_OUT),
                                                       [Late(under(500))] * 3),
    "a timeout of known tests, its first test since deleted": Planned(
        taking(50, tests=range(1, 6)), 480, timed(TIMED_OUT, members={"2/3": (2, 3)}),
        [Late(under(500)), Late(under(500)), under(500)]),
    "a timeout of a test since added": Planned(  # Row 19097.
        taking(50, tests=range(1, 6)), 480, timed(TIMED_OUT, members={"2/3": ("new",)}),
                                               [Late(under(500))] * 3),
    "a timeout over two tests left": Planned(taking(50, tests=(1, 2)), 480, timed(TIMED_OUT),
                                             [Late(under(500))] * 2),
    "a timeout of the first of two tests left": Planned(
        taking(50, tests=(1, 2)), 480, timed(TIMED_OUT, members={"2/3": (1,)}), [OVER, under(100)]),
    "a timeout no finer cut divides": Planned(taking(50, tests=range(3)), 480, timed(
        TIMED_OUT, members={"2/3": (1,)}), [under(100), OVER, under(100)]),
    "a timeout in a sixteenth": Planned(taking(10, tests=range(16)), 480, timed(
        SIXTEEN | {"1/16": 900.0}, members={"1/16": (0,)}), [OVER, *[under(50)] * 15]),
    "a timeout in a sixteenth, one test deleted": Planned(taking(10, tests=range(15)), 480, timed(
        SIXTEEN | {"1/16": 900.0}), [Late(under(50))] * 15),
    "a timeout in the last sixteenth, one test deleted": Planned(taking(10, tests=range(15)), 480, timed(
        SIXTEEN | {"16/16": 900.0}), [Late(under(50))] * 15),
    "sixteen unproven": Planned(taking(10, tests=range(15)), 480, timed(
        dict.fromkeys(SIXTEEN, 40.0), unproven=" ".join(SIXTEEN)), [150.0]),
    "sixteen unproven past the target": Planned(taking(10, tests=range(15)), 100, timed(
        dict.fromkeys(SIXTEEN, 40.0), unproven=" ".join(SIXTEEN)), [50.0] * 3),
    # Tests of one setup are one task.
    "a timeout of one shared setup": Planned(taking(18.75), 480, timed(TIMED_OUT), [OVER], SHARED),
    "a deadline of one shared setup": Planned(  # Row 19109.
        taking(18.75), 480, timed(TIMED_OUT, deadline="2/3"), [Late(150.0)], SHARED),
    # Tests no run recorded keep their cut.
    "unrecorded": Planned(taking(None, tests=range(2)), 480, timed(TIMED_OUT), [50.0, 900.0, 50.0]),
    "unrecorded, a deadline": Planned(taking(None, tests=range(2)), 480, timed(TIMED_OUT, deadline="2/3"),
                                      [Late(50.0)] * 3),
    "unrecorded, a deadline in a partial cut": Planned(taking(None, tests=range(2)), 480, timed(
        groups(50, 900, None), deadline="2/3"), [Late(50.0)] * 3),
    "unrecorded, an unproven group": Planned(taking(None, tests=range(2)), 480, timed(
        groups(200, 400, None), unproven="2/3"), [200.0] * 3),
    "unrecorded, one group beside a whole run": Planned(taking(None, tests=range(2)), 480, timed(
        groups(80, None, None), 900.0), [80.0, 410.0, 410.0]),
    "unrecorded, an unproven whole": Planned(taking(None, tests=range(2)), 480,
                                             timed({"": 120.0}, unproven="row"),
                                             [480.0]),
    "unrecorded, unproven halves": Planned(taking(None, tests=range(2)), 480, timed(
        groups(45, 45), unproven="1/2 2/2"), [480.0]),
    "unrecorded, a whole row timed out": Planned(taking(None, tests=range(2)), 480, timed(
        {"": 900.0}, deadline="row"), [Late(480.0)]),
    "unrecorded, a whole file timed out": Planned(taking(None, tests=range(2)), 480, timed(
        whole=900.0, deadline="file"), [Late(480.0)]),
    # A file rewritten since its record, most of whose seconds were tests' it no longer has, is cut by what
    # its rows took, proven or not: by the 20 s left of its record one ran 1,707 s in a task planned at 333.
    **{f"rewritten{name}": Planned(taking(20, tests=(0,)) | taking(None, tests=(1, 2, 3)), 480,
                                   timed(groups(*[240.0] * 4), **tagged), [weight] * 4,
                                   gone=taking(450, tests=(8, 9)))
       for name, weight, tagged in (("", 240.0, {}), (", unproven", 480.0, {"unproven": "1/4 2/4 3/4 4/4"}))},
}
"""How a file is cut and weighed, by what its tests are recorded at and what its last runs measured."""


def cut_of(ci, root: Path, case: Planned) -> list[dict]:
    """`CUT`'s tasks under `case`."""
    written(root, {"test_cut.py": "import pytest\n" + "".join(case.source.format(at) for at in case.record)})
    (root / "tests/test_durations.json").write_text(json.dumps(
        {f"{CUT}::test_{at}": held for at, held in (case.record | (case.gone or {})).items()
         if held is not None}))
    python = "3.14" if case.census else "3.12"
    return [entry for entry in ci.plan(case.target, case.timings, census=case.census)
            if (entry["python"], entry["tests"]) == (python, CUT)]


def test_a_file_is_cut_by_its_measured_groups_its_record_or_its_whole_runs_pace(ci, tmp_path):
    """Every case of `CUTS`: a file's tasks, each its weight, and beside it the deadline an earlier run of its
    tests passed, where one is still open. The whole plan and one of the file alone cut it alike."""
    for python in ("3.12", "3.14"):
        interpreter(tmp_path, python)
    wrong = []
    for name, case in CUTS.items():
        found = cut_of(ci, tmp_path, case)
        splits = [f"{at}/{len(case.expected)}" for at in range(1, len(case.expected) + 1)]
        agrees = [entry["split"] for entry in found] == (splits if len(splits) > 1 else [""])
        for entry, expected in zip(found, case.expected, strict=False):
            weight, by = expected if isinstance(expected, Late) else (expected, None)
            low, high = weight if isinstance(weight, tuple) else (weight, weight)
            agrees &= low <= entry["weight"] <= high and entry.get("unresolved_deadline") == by
        if not agrees:
            wrong.append(f"{name}: " + str([(entry["split"], entry["weight"],
                                             entry.get("unresolved_deadline"))
                                             for entry in found]))
        elif not case.census:
            assert [entry for entry in ci.plan(case.target, case.timings, selected=("3.12", [CUT]))
                    if entry["tests"] == CUT] == found, name
    if wrong:
        pytest.fail("\n".join(wrong), pytrace=False)


def test_a_green_runs_seconds_are_recorded_where_its_file_is_cut_badly_and_its_peaks_where_its_own(ci):
    """What a green run folds into the recorded durations (`fold.entries`): a file whose cut still fits what
    its tests took keeps its record whole, so none of its groups moves, however one test drifted; one that
    drifted over the file, or between its groups past what one may take, is written whole, and a second fold
    of the same run changes nothing. A file that ran in part raises its record alone. A peak is written only
    where the task's own cgroup told it, and a large one recorded before peaks said so is dropped."""
    def recorded(name: str, warm: float, cold: float | None, *peak, count: int = 8) -> dict:
        return {f"tests/test_{name}.py::test_{at}": [warm, cold, *peak] for at in range(count)}

    def ran(name: str, tests: dict[int, float], split: str = "", *, cold: bool = True, **said) -> dict:
        nodes = {f"tests/test_{name}.py::test_{at}": seconds for at, seconds in tests.items()}
        return {"name": f"3.12:tests/test_{name}.py{split}", "exitCode": 0, "tests": nodes,
                **({"cold": list(nodes)} if cold else {}), **said}

    def task(peak: int) -> dict:
        return {"peak": peak, "peak_scope": "task"}

    first, second = range(4), range(4, 8)
    record = {"tests/test_own.py::test_0": [10.0, 20.0, 600_000_000, "task"],
              "tests/test_own.py::test_1": [10.0, 20.0, 4_800_000_000],
              "tests/test_own.py::test_2": [10.0, 150.0, 15_548_448_768],
              "tests/test_own.py::test_3": [10.0, None, 6_000_000_000, "task"],
              **recorded("fits", 10.0, 60.0, 400_000_000),
              **recorded("drift", 2.0, 2.0, 400_000_000, count=20),
              **recorded("moved", 10.0, 140.0, 400_000_000),
              **recorded("mixed", 100.0, 140.0, 4_800_000_000)}
    own = {0: 26.0, 1: 70.0, 2: 40.0, 3: 12.0}
    rows = {
        "tests/test_own.py": [ran("own", own, **task(15_800_000_000), cached="stale-key"),
                              ran("own", own, "#1/2", peak=15_548_448_768)],
        "tests/test_fits.py": [ran("fits", {0: 110.0, 1: 20.0, 2: 60.0, 3: 60.0}, "#1/2", seconds=260.0),
                               ran("fits", dict.fromkeys(second, 70.0), "#2/2", seconds=290.0)],
        "tests/test_drift.py": [ran("drift", dict.fromkeys(range(20), 15.0))],
        "tests/test_moved.py": [
            ran("moved", dict.fromkeys(first, 180.0), "#1/2", seconds=720.0, **task(800_000_000)),
            ran("moved", dict.fromkeys(second, 100.0), "#2/2", seconds=400.0, **task(800_000_000))],
        "tests/test_mixed.py": [
            ran("mixed", dict.fromkeys(first, 162.5), "#1/2", seconds=700.0, **task(4_000_000_000)),
            ran("mixed", dict.fromkeys(second, 100.0), "#2/2", cold=False, seconds=450.0,
                **task(4_000_000_000))]}

    def folded(held: dict) -> dict:
        return ci.fold.entries(ci.session, ci.cuts, held, rows, {name: {} for name in rows},
                               ci.grading.owning, 480.0)

    found = folded(record)

    def cold(name: str, tests: Iterable[int]) -> list[float]:
        return [ci.session.warm_cold(found[f"tests/test_{name}.py::test_{at}"])[1] for at in tests]

    assert cold("own", range(4)) == [26.0, 70.0, 150.0, 12.0] and cold("drift", range(20)) == [15.0] * 20
    assert cold("fits", range(8)) == [60.0] * 8
    assert cold("moved", range(8)) == [180.0] * 4 + [100.0] * 4 and cold("mixed", first) == [162.5] * 4
    peaks = {node: (ci.session.peak(found[node]), ci.session.peak_scoped(found[node])) for node in found}
    assert [peaks[f"tests/test_own.py::test_{at}"][0] for at in (0, 2, 3)] == [600_000_000, None,
                                                                               6_000_000_000]
    assert peaks["tests/test_moved.py::test_0"] == (800_000_000, True)
    assert peaks["tests/test_mixed.py::test_0"] == (4_000_000_000, True)
    assert folded(found) == found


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


def test_a_site_asks_for_its_later_draws_draws_them_first_once_asked_and_judges_inline_as_pooled(
        ci, tmp_path, monkeypatch, cache_worker):
    """Check 1 as armada runs it with the test cache on: a judge over its first stage passes where it decides
    (`check1_stop` its first look), and where it finds something asks for the later draws (`ask_later`, seeds
    16 to 80) and is red asking (armada's `more`); the judge over every seed fails as one that drew them all.
    The next plan of its changed file draws the later draws of a site that passed over them in its first wave
    (`stopped_sites`), whose judge asks nothing and judges alike; a site its first look decided, or one red at
    its last, keeps its later ones later. Each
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
    assert waves(again, "test_on_par") == waves(again, "test_halved") == [False, True]
    passed(cache_worker, ci.STOPPED, staged_units(16))
    again = planned(ci)
    assert waves(again, "test_on_par") == [False, True] and not any(waves(again, "test_halved"))
    with monkeypatch.context() as asked:
        dealt(ci, asked)
        assert planned(ci) == again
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


def passed(cache_worker, word: str, stop: object) -> None:
    """The records of the red judge whose row says it stopped at `stop` (`word`), as had it passed there."""
    _, stored, _ = cache_worker
    for at, body in stored.items():
        found = json.loads(body)
        if isinstance(found, dict) and (row := found.get("row") or {}).get(word) == stop:
            stored[at] = json.dumps({**found, "row": {**row, "exitCode": 0}}).encode()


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


def run_cached(ci, tmp_path: Path, monkeypatch, cache_worker, site: str = SITE,
               drawn_by: Callable[[], object] = lambda: None) -> Path:
    """Site `site`'s whole run with the test cache on, each task recording its rows: its map tasks (4 seeds in
    35 s, so the later ones apart at a 30 s target), its judge over them, once every one was `drawn_by` its
    host, and the file's own row; where its verdicts are written."""
    out = cached_checkout(ci, tmp_path, monkeypatch, cache_worker, site)
    entries = list(planned(ci, 30, {"rows": {site_task(ci, span=(0, 4)): 35.0}}).values())
    [judge] = [entry for entry in entries if "after" in entry]
    inputs = tmp_path / ".verdict/inputs"
    drawn = [entry for name in judge["after"] for entry in entries if entry["name"] == name]
    for index, entry in enumerate(drawn):
        assert entry_task(ci, monkeypatch, entry, out, artifacts=inputs / "job" / str(index)) == 0
    drawn_by()
    for entry in entries:
        if not entry["split"] or entry is judge:
            assert entry_task(ci, monkeypatch, entry, out, inputs=inputs) == 0
    return out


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
    """A site kept whole on its green, then one of its map tasks red on another class (its judge never runs to
    say so): red on another tree's change, its inputs kept by the judge's new epoch, it leaves this tree's
    verdict; red on the same inputs, it revokes the verdict on every class a lookup reads, a read of its epoch
    the Worker drops once notwithstanding, and the next plan draws and judges it again; a revocation the
    Worker takes nowhere fails its task."""
    run_cached(ci, tmp_path, monkeypatch, cache_worker, FLAKY)
    other_class(ci, tmp_path, monkeypatch)
    assert SITE_ROW in kept_rows(ci)
    read, dropped, out = ci.run_keys.records.epoch, [], tmp_path / ".verdict/flaky.json"

    def dropping(python: str, row_name: str, *rest, **named):
        if row_name.endswith("#test_site") and not dropped:
            dropped.append(row_name)
            raise ci.run_keys.Unread("dropped")
        return read(python, row_name, *rest, **named)

    ran = "import os\n\n\n" + DRAWS  # a line the red draw ran: its import, before the draw fails
    for tree, reading in ((ran, read), (DRAWS, dropping)):
        assert SITE_ROW in kept_rows(ci)
        with monkeypatch.context() as red:
            red.setenv("DEW_TEST_CACHE", "off")
            red.setenv("SITE_FLAKES", "1")
            red.setattr(ci.run_keys.records, "epoch", reading)
            (tmp_path / "src/draws.py").write_text(tree)
            [draw, *_] = [entry for entry in planned(ci).values() if ".draws-" in entry["split"]]
            entry_task(ci, monkeypatch, draw, out, artifacts=tmp_path / ".verdict/flaky")
            assert row_of(out)["exitCode"] != 0
        (tmp_path / "src/draws.py").write_text(DRAWS)
    assert dropped and kept_rows(ci) == {("tests/test_site.py", "")}
    assert [entry for entry in planned(ci).values() if ".draws-" in entry["split"]]
    monkeypatch.setenv("SITE_FLAKES", "1")
    with monkeypatch.context() as unread, pytest.raises(ci.run_keys.Unread):
        unread.setattr(ci.run_keys.records, "begun", lambda *args, **named: ci.run_keys.UNREAD)
        entry_task(ci, monkeypatch, draw, out, artifacts=tmp_path / ".verdict/unrevoked")
    # Under trainci's outbox the controller begins a red's epochs: the task asks for each, writing none.
    epochs = {key: body for key, body in cache_worker[1].items() if "-epochs/" in key}
    monkeypatch.setenv("DEW_REQUIRED_OUTBOX_STORE", os.environ["DEW_XLA_CACHE_URL"])
    monkeypatch.setenv("DEW_OUTBOX_EPOCHS", "1")
    assert entry_task(ci, monkeypatch, draw, out, artifacts=tmp_path / ".verdict/outbox") == 1
    outbox_row = row_of(out)
    site_row, shared = ci.row("3.12", *SITE_ROW), ci.shared("3.12")
    epoch_key = ci.run_keys.records.epoch_key
    classes = [ci.run_keys.device_class(network=False), *ci.pinned_classes()]
    asked = outbox_row["pending_revocations"]
    assert outbox_row["exitCode"] != 0 and {each["key"] for each in asked} == {
        epoch_key("3.12", site_row, cls, shared) for cls in classes}
    assert len({each["epoch"] for each in asked}) == len(asked) == len(set(classes))
    assert {key: body for key, body in cache_worker[1].items() if "-epochs/" in key} == epochs
    assert ci.run_keys.revocation_targets("3.12", draw, shared) == {
        outbox_row["name"]: [epoch_key("3.12", site_row, "__worker__", shared)]}
    assert ci.run_keys.revocation_targets("3.12", {**draw, "gpu": True}, shared) == {}


def _live(stat: Path) -> bool:
    """Whether the process whose /proc stat file is `stat` is alive and not a zombie."""
    try:
        return stat.read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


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


def test_a_shards_task_runs_on_a_tree_of_its_own_with_the_bytecode_its_host_compiled(tmp_path):
    """Each task of a bundle has a tree of its own of the commit, and there the bytecode its host compiled."""
    import os
    import subprocess

    repo = tmp_path / "dew"
    (repo / "tools/armada").mkdir(parents=True)
    (repo / "tools/armada/ci.py").write_text(
        "import os\nprint(os.getcwd(), *os.listdir('src/__pycache__'))\n")
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "a tree"]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *command], cwd=repo, check=True)
    (repo / "src/__pycache__").mkdir(parents=True)
    (repo / "src/__pycache__/a.pyc").touch()
    ran = load("shard_task", "tools/armada").run_shard(
        base_repo=repo, input_sha="HEAD", shard_id=3, mainline="", runner_tmp=tmp_path / "temp", workers=2,
        cpu_class="c", base_env=dict(os.environ),
        tasks=[{"idx": idx, "name": "a", "python": "3.12", "tests": "tests/test_a.py"} for idx in range(2)])
    trees, compiled = zip(*(ran[idx]["tail"].split() for idx in "01"), strict=True)
    assert compiled == ("a.pyc", "a.pyc") and len({*trees, str(repo)}) == 3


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
import natives
capture = natives.Capture(Path(sys.executable), {{}})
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

    before = descriptors()
    with monkeypatch.context() as mp:
        mp.setattr(
            shard_task.subprocess, "Popen",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EAGAIN, "busy")),
        )
        with pytest.raises(OSError):
            shard_task.ran(["true"], cwd=str(tmp_path), env=dict(os.environ), seconds=10.0)
    assert not descriptors() - before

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
    assert not descriptors() - before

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
    assert not descriptors() - before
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
