"""A CI task's processes (tools/armada/ci.py's `task`): every reuse found before any process starts, a file
whose process ended red set aside by no resumed attempt, and a report a killed pytest cut short graded as
none."""

import json
import os
import subprocess
import sys
import time

import pytest
from armada_support import commit, interpreter, lifetime_task, loaded, written


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_tasks_reuse_is_found_before_any_of_its_files_changes_the_checkout(ci, tmp_path, monkeypatch,
                                                                            cache_worker):
    """A task finds every row it reuses before its first file runs: a file that leaves the checkout as an
    earlier green run of a later file read it makes no reuse of that row, which the commit's own checkout
    keys (row 3924's review: file A writing a fixture back to `good`, B's run on `good` was reused though the
    commit holds `bad`)."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data/state.txt").write_text("good")
    lifetime_task(ci, tmp_path, monkeypatch, cache_worker,
                  {"test_b.py": "def test_b():\n    assert open('data/state.txt').read() == 'good'\n"}, {})
    (tmp_path / "data/state.txt").write_text("bad")
    written(tmp_path, {"test_a.py": "def test_a():\n    open('data/state.txt', 'w').write('good')\n"})
    ci.task("3.12", ["tests/test_a.py", "tests/test_b.py"], "", tmp_path / "verdict.json", 600.0)
    rows = {row["name"]: row for row in json.loads((tmp_path / "verdict.json").read_text())["rows"]}
    assert "cached" not in rows["3.12:tests/test_b.py"]


def test_a_resumed_task_runs_whole_a_file_whose_process_ended_red_after_its_tests_passed(ci, tmp_path,
                                                                                         monkeypatch):
    """A file whose tests passed in a process that then ended red (its exit's crash) keeps none of them for
    the next attempt of a recalled task, which runs the file whole again rather than grade it green on the
    passes of a process that failed (row 3924's review)."""
    written(tmp_path, {
        "test_crashing.py": "import atexit, os\nfrom pathlib import Path\n"
                            "atexit.register(lambda: None if Path('healed').exists() else os._exit(3))\n"
                            "def test_passes():\n    with Path('ran').open('a') as ran: ran.write('ran ')\n",
        "test_other.py": "def test_other():\n    pass\n"})
    interpreter(tmp_path, "3.12")
    tests = ["tests/test_crashing.py", "tests/test_other.py"]
    out = tmp_path / "verdict.json"
    monkeypatch.setenv("ARMADA_ARTIFACTS", str(tmp_path / "first"))
    ci.task("3.12", tests, "", out, 600.0, cache="off")
    rows = {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]}
    assert rows == {"3.12:tests/test_crashing.py": 1, "3.12:tests/test_other.py": 0}
    (tmp_path / "healed").write_text("")
    (tmp_path / "ran").unlink()
    monkeypatch.setenv("ARMADA_RESUME", str(tmp_path / "first"))
    monkeypatch.setenv("ARMADA_ARTIFACTS", str(tmp_path / "second"))
    ci.task("3.12", tests, "", out, 600.0, cache="off")
    assert (tmp_path / "ran").read_text() == "ran "
    rows = {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]}
    assert rows == {"3.12:tests/test_crashing.py": 0, "3.12:tests/test_other.py": 0}


def test_a_plain_task_runs_its_tests_past_its_recycle_bound_in_fresh_processes(ci, tmp_path, monkeypatch):
    """A plain task (`task`, no dry prepare's) runs its pytest under `PLAIN_RECYCLE_AT`, so a process holding
    more than it after a test ends and the tests left run in a fresh one, its row one and green (row 13063:
    a group's compiles held 10 GiB of a 10 GiB container in one process, each green alone); but past a dry
    prepare's time cap (tests/tier_wire.py's `PREPARE_BY`) the tests left skip in its process."""
    monkeypatch.setattr(ci, "PLAIN_RECYCLE_AT", 1)
    monkeypatch.delenv("DEW_RECORDS", raising=False)
    monkeypatch.setattr(ci.run_keys, "record", lambda *args, **_kw: set())
    # Outside the checkout, which each later process finds as the commit holds it (`restored`).
    pids = tmp_path.parent / f"{tmp_path.name}-pids"
    plain = (f"import os\ndef ran():\n    open({str(pids)!r}, 'a').write(f'{{os.getpid()}} ')\n"
             "def test_a():\n    ran()\ndef test_b():\n    ran()\n")
    written(tmp_path, {"test_plain.py": plain, "conftest.py": "import tier_wire\n",
                       "tier_wire.py": 'PREPARE_BY = "DEW_TIER_PREPARE_BY"\n'})
    commit(tmp_path, "the commit")
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    for cap, processes in (("", 2), ("0", 1)):
        pids.unlink(missing_ok=True)
        monkeypatch.setenv("DEW_TIER_PREPARE_BY", cap)
        ci.task("3.12", ["tests/test_plain.py"], "", out, 600.0, "off")
        [row] = json.loads(out.read_text())["rows"]
        assert row["exitCode"] == 0, row["output"]
        assert len(set(pids.read_text().split())) == processes


def test_a_recycled_rows_later_process_runs_on_the_commits_checkout(ci, tmp_path, monkeypatch):
    """A dry prepare's later process of one row (past its recycle bound) runs on the commit's checkout, not on
    what the process before it left: a tracked file it changed checked out again and a file it made removed
    (`restored`), so the row's green, which publishes its baseline, never ran on a checkout the commit does
    not hold (row 13000)."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data/state.txt").write_text("good")
    written(tmp_path, {"test_recycled.py": (
        "from pathlib import Path\ndef test_a():\n    Path('data/state.txt').write_text('bad')\n"
        "    Path('left.txt').write_text('x')\ndef test_b():\n"
        "    assert Path('data/state.txt').read_text() == 'good'\n"
        "    assert not Path('left.txt').exists()\n")})
    commit(tmp_path, "the commit")
    interpreter(tmp_path, "3.12")
    monkeypatch.delenv("DEW_RECORDS", raising=False)
    monkeypatch.setattr(ci.run_keys, "record", lambda *args, **_kw: set())
    out = tmp_path / "verdict.json"
    ci.tested("3.12", ["tests/test_recycled.py"], "", out, 600.0, "off", 5.0, "", {}, recycle_at=1,
              recorded=True)
    [row] = json.loads(out.read_text())["rows"]
    assert row["exitCode"] == 0, row["output"]


def test_a_restored_modules_cached_bytecode_goes_with_its_rewrite(ci, tmp_path):
    """A module a process rewrote and imported, checked out again (`restored`), leaves none of the bytecode
    that process cached for it: its rewrite's size and second may match the restored source's, so the next
    process would run the rewrite (row 13000's review)."""
    (tmp_path / "tests/helper.py").write_text("WORD = 'good'\n")
    commit(tmp_path, "the commit")
    (tmp_path / "tests/helper.py").write_text("WORD = 'evil'\n")
    subprocess.run([sys.executable, "-c", "import helper"], cwd=tmp_path / "tests", check=True)
    assert list((tmp_path / "tests/__pycache__").glob("helper.*.pyc"))
    ci.restored({"tests/helper.py"}, ci.untracked(), tmp_path / "verdict.json")
    assert (tmp_path / "tests/helper.py").read_text() == "WORD = 'good'\n"
    assert not list((tmp_path / "tests/__pycache__").glob("helper.*.pyc"))


def test_a_restore_keeps_the_runners_files_beside_the_verdict_and_no_other_of_its_name(ci, tmp_path):
    """A checkout restored after a process (`restored`) keeps the task's verdict, each process's numbered one,
    and the runner's own files beside each (`SIDECARS`, the recorder's children), and removes any other entry
    the process made, one named as the verdict but for its suffix among them: a later process importing a
    `<out>.py` would run a module the commit does not hold (row 13000's review)."""
    written(tmp_path, {"test_kept.py": ""})
    commit(tmp_path, "the commit")
    before = ci.untracked()
    out = tmp_path / "tests/result"
    kept = [out.with_name(f"result.0.{name}") for name in ci.SIDECARS] + [tmp_path / "tests/result.0"]
    for path in [*kept, out.with_name("result.py"), out.with_name("result.0.py")]:
        path.write_text("")
    (tmp_path / "tests/result.0.lifetime.log.children").mkdir()
    (tmp_path / "tests/result.0.lifetime.log.children/1.log").write_text("")
    ci.restored(set(), before, out)
    assert all(path.exists() for path in kept)
    assert (tmp_path / "tests/result.0.lifetime.log.children/1.log").exists()
    assert not out.with_name("result.py").exists() and not out.with_name("result.0.py").exists()


def test_a_report_its_killed_pytest_cut_short_greens_nothing_and_the_tasks_other_files_are_graded(
        ci, tmp_path, monkeypatch):
    """A file whose pytest left its JUnit report and its collection's record cut short (killed as it wrote
    them) is graded as a run that wrote none, a red of the file whole, and the task's other files are graded
    each by its own process."""
    (tmp_path / "tests/cut").mkdir(parents=True)
    cutting = ("import os\n"
               "def pytest_unconfigure(config):\n"
               "    for cut in (config.option.xmlpath, os.environ['DEW_COLLECTED']):\n"
               "        with open(cut, 'r+') as kept:\n"
               "            kept.truncate(5)\n")
    written(tmp_path, {"cut/conftest.py": cutting,
                       "cut/test_cut.py": "def test_cut():\n    pass\n",
                       "test_whole.py": "def test_whole():\n    pass\n"})
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", ["tests/cut/test_cut.py", "tests/test_whole.py"], "", out, 600.0, cache="off")
    rows = {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]}
    assert rows == {"3.12:tests/cut/test_cut.py": 1, "3.12:tests/test_whole.py": 0}
    # Each process sealed as graded, the cut one red though it exited 0: a recall reruns its file whole
    # (row 3944's review).
    ended = [json.loads(line) for line in (tmp_path / "artifacts/progress.jsonl").read_text().splitlines()]
    assert [line["code"] for line in ended if "ended" in line] == [1, 0]


def test_each_file_of_a_task_runs_on_the_commits_checkout_whatever_an_earlier_file_wrote(ci, tmp_path):
    """A file that rewrites a later file of its task (here its source), or makes entries beside it (a
    conftest.py that skips it, a link to a directory holding a package it imports, a package it removes
    again whose directory stays), leaves nothing for it: the next process runs on the checkout its commit
    holds, so a file failing there is red and one passing there green, never the other on a checkout the
    commit does not hold (row 3932's, 3944's and 3953's reviews)."""
    skipping = "import pytest\\ndef pytest_runtest_setup(item):\\n    pytest.skip()\\n"
    passing = "def test_b():\\n    pass\\n"
    # A package outside the checkout, which a link the earlier file makes would put on the later's path.
    outside = tmp_path.parent / f"{tmp_path.name}-helper"
    outside.mkdir()
    (outside / "__init__.py").write_text("PRESENT = True\n")
    (tmp_path / "tests/sub").mkdir(parents=True)
    written(tmp_path, {"test_a.py": "import os\nfrom pathlib import Path\n"
                                    "def test_a():\n"
                                    f"    Path('tests/sub/test_b.py').write_text('{passing}')\n"
                                    f"    Path('tests/sub/conftest.py').write_text('{skipping}')\n"
                                    f"    os.symlink({str(outside)!r}, 'tests/helper')\n"
                                    "    Path('tests/optional').mkdir()\n"
                                    "    Path('tests/optional/__init__.py').write_text('')\n",
                       "sub/test_b.py": "def test_b():\n    assert False\n",
                       "test_c.py": "import importlib.util\ndef test_c():\n"
                                    "    assert importlib.util.find_spec('helper') is None\n"
                                    "    assert importlib.util.find_spec('optional') is None\n"})
    interpreter(tmp_path, "3.12")
    commit(tmp_path, "the commit")
    out = tmp_path / "verdict.json"
    ci.task("3.12", ["tests/test_a.py", "tests/sub/test_b.py", "tests/test_c.py"], "", out, 600.0,
            cache="off")
    rows = {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]}
    assert rows == {"3.12:tests/test_a.py": 0, "3.12:tests/sub/test_b.py": 1, "3.12:tests/test_c.py": 0}


def test_a_targeted_run_past_its_deadline_says_where_it_stood_and_is_stopped(ci, tmp_path, monkeypatch):
    """A targeted run (a gang's or a lane's pytest, `targeted`) that hangs past its deadline is read as it
    stood (`stalls.stood`, its stacks read from outside it at the process its pid marker names), that record
    printed and kept among its artifacts, and its group then stopped, its exit red; a run within its deadline
    exits as it exits. Its pytest's pid is written among the artifacts as it starts (`PID_ARTIFACT`), for
    armada's agent to read its stacks too (2026-12-04: a gang's rank 0 blocked for 30 minutes before its
    rendezvous, and armada's kill left an empty log)."""
    read = []

    def stood(pid, spy, host) -> str:
        read.append(int(pid.read_text()))
        return "STOOD"

    monkeypatch.setattr(ci.stalls, "stood", stood)
    hanging = [sys.executable, "-c", "import time; time.sleep(600)"]
    began = time.monotonic()
    status = ci.stopped_at_deadline(hanging, dict(os.environ), 1.0, "3.12")
    assert status != 0 and time.monotonic() - began < ci.session.GRACE
    marked = int((tmp_path / "artifacts" / ci.PID_ARTIFACT).read_text())
    assert read == [marked]
    with pytest.raises(ProcessLookupError):
        os.kill(marked, 0)
    [kept] = (tmp_path / "artifacts" / "stalls").iterdir()
    assert kept.read_text().endswith("STOOD")
    assert ci.stopped_at_deadline([sys.executable, "-c", "raise SystemExit(5)"], dict(os.environ), 60.0,
                                  "3.12") == 5


def test_a_tests_progress_is_cold_as_its_row_is_graded(ci, tmp_path, monkeypatch):
    """A test's progress record, which a recalled attempt's successor sets aside, is cold as its row is graded
    (`grading.cold`): a case that only derived what the store lacked as well as one that compiled."""
    from pathlib import Path
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "tools" / "armada"))
    monkeypatch.setitem(ci.progress._session, "artifacts", str(tmp_path))
    marked = {"t.py::warm": [], "t.py::derived": [("derived", 2)], "t.py::compiled": [("compiled", 1)]}
    for node, marks in marked.items():
        for when in ("setup", "call", "teardown"):
            ci.progress.pytest_runtest_logreport(SimpleNamespace(when=when, passed=True, nodeid=node,
                                                                 duration=1.0, user_properties=marks))
    kept = [json.loads(line) for line in (tmp_path / ci.progress.PROGRESS).read_text().splitlines()]
    assert [entry.get("cold", False) for entry in kept] == [False, True, True]
