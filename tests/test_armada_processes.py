"""A CI task's processes (tools/armada/ci.py's `task`): every reuse found before any process starts, each on
the commit's checkout, and a report a killed pytest cut short graded as none."""

import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from armada_support import (
    ON_SRC,
    cached,
    commit,
    fetcher,
    interpreter,
    lifetime_task,
    loaded,
    reusable_now,
    written,
)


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


DEEP = """import resource
def leaf(a=0, b=0, c=0, d=0, e=0, f=0, g=0, h=0, i=0, j=0, k=0, l=0, m=0, n=0, o=0, p=0):
    pass
def faults(depth):
    before = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    for _ in range(2000):
        leaf()
    made = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - before
    return max(made, faults(depth - 1)) if depth else made
def test_deep():
    assert faults(200) < 1000
"""
"""A test that calls a function 2,000 times at each of 200 depths counting the pages first touched."""


def test_a_tasks_calls_map_no_memory_however_deep_they_are_made(ci, tmp_path, monkeypatch):
    """At no depth does a call map memory each time it is made, as CPython 3.12's do where a chunk of its
    frames ends: a task's frames stand in one (lifetime.py's `run`)."""
    monkeypatch.setattr(ci.run_keys, "record", lambda *args, **_kw: set())
    written(tmp_path, {"test_deep.py": DEEP})
    commit(tmp_path, "the commit")
    interpreter(tmp_path, "3.12")
    ci.task("3.12", ["tests/test_deep.py"], "", tmp_path / "verdict.json", 600.0)
    assert [row["exitCode"] for row in json.loads((tmp_path / "verdict.json").read_text())["rows"]] == [0]


def test_a_plain_task_runs_its_tests_past_its_recycle_bound_in_fresh_processes(ci, tmp_path, monkeypatch):
    """A task (`task`) runs its pytest under `PLAIN_RECYCLE_AT`, so a process holding
    more than it after a test ends and the tests left run in a fresh one, its row one and green (row 13063:
    a group's compiles held 10 GiB of a 10 GiB container in one process, each green alone)."""
    monkeypatch.setattr(ci, "PLAIN_RECYCLE_AT", 1)
    monkeypatch.delenv("DEW_RECORDS", raising=False)
    monkeypatch.setattr(ci.run_keys, "record", lambda *args, **_kw: set())
    # Outside the checkout, which each later process finds as the commit holds it (`restored`).
    pids = tmp_path.parent / f"{tmp_path.name}-pids"
    plain = (f"import os\ndef ran():\n    open({str(pids)!r}, 'a').write(f'{{os.getpid()}} ')\n"
             "def test_a():\n    ran()\ndef test_b():\n    ran()\n")
    written(tmp_path, {"test_plain.py": plain})
    commit(tmp_path, "the commit")
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", ["tests/test_plain.py"], "", out, 600.0, "off")
    [row] = json.loads(out.read_text())["rows"]
    assert row["exitCode"] == 0, row["output"]
    assert len(set(pids.read_text().split())) == 2


def test_a_row_run_past_a_recycle_is_keyed_by_what_each_of_its_processes_ran(ci, tmp_path, monkeypatch,
                                                                             cache_worker):
    """A row whose tests ran in two processes is reused, and runs again where code either of them, or a child
    the first started, ran has changed: such a row kept no key, and the longest prepare ran in every train."""
    monkeypatch.setattr(ci, "PLAIN_RECYCLE_AT", 1)
    cached(monkeypatch, cache_worker[0])
    module = "".join(f"def f{n}():\n    return {n}\n\n\n" for n in range(1, 5))
    (tmp_path / "src").mkdir()
    (tmp_path / "src/m.py").write_text(module)
    written(tmp_path, {
        "test_plain.py": ON_SRC + "import subprocess, m\ndef test_a():\n    m.f1()\n"
                         "    subprocess.run([sys.executable, 'tests/child.py'], check=True)\n"
                         "def test_b():\n    m.f2()\n",
        "child.py": ON_SRC + "import m\nm.f3()\n"})
    commit(tmp_path, "the commit")
    interpreter(tmp_path, "3.12")
    ci.task("3.12", ["tests/test_plain.py"], "", tmp_path / "verdict.json", 600.0)
    assert reusable_now(ci, ["tests/test_plain.py"]) == [True]
    for ran, held in ((4, True), (1, False), (2, False), (3, False)):
        (tmp_path / "src/m.py").write_text(module.replace(f"return {ran}", "return 0"))
        assert reusable_now(ci, ["tests/test_plain.py"]) == [held], ran


@pytest.mark.parametrize("fail", [(), ("a",), ("a", "b"), ("a", "launch")])
def test_a_recycled_rows_later_process_runs_on_the_commits_checkout(ci, tmp_path, monkeypatch, fail):
    """A later process of one row (past its recycle bound) runs on the commit's checkout, not on
    what the process before it left: a tracked file it changed checked out again and a file it made removed
    (`restored`), so the row's green never ran on a checkout the commit does not hold (row 13000)."""
    (tmp_path / "data").mkdir()
    (tmp_path / "data/state.txt").write_text("good")
    written(tmp_path, {"test_recycled.py": (
        "from pathlib import Path\ndef test_a():\n    Path('data/state.txt').write_text('bad')\n"
        "    Path('left.txt').write_text('x')\n"
        f"    assert 'a' not in {fail!r}\ndef test_b():\n"
        "    assert Path('data/state.txt').read_text() == 'good'\n"
        "    assert not Path('left.txt').exists()\n"
        f"    assert 'b' not in {fail!r}\n")})
    commit(tmp_path, "the commit")
    interpreter(tmp_path, "3.12")
    monkeypatch.delenv("DEW_RECORDS", raising=False)
    monkeypatch.setattr(ci.run_keys, "record", lambda *args, **_kw: set())
    if fail:
        watched = ci.watched_pytest
        starts = 0

        def launch(*args):
            nonlocal starts
            starts += 1
            if starts == 2 and "launch" in fail:
                return ci.Finished(1)
            return watched(*args)._replace(evidence={
                "capture": "armed" if starts > 1 else "denied",
                "natives": "read" if starts > 1 else "unread", "artifacts": [f"log-{starts}"]})

        monkeypatch.setattr(ci, "watched_pytest", launch)
    out = tmp_path / "verdict.json"
    ci.tested("3.12", ["tests/test_recycled.py"], "", out, 600.0, "off", 5.0, "", {}, recycle_at=1,
              recorded=True)
    [row] = json.loads(out.read_text())["rows"]
    assert row["exitCode"] == int(bool(fail)), row["output"]
    if fail:
        assert row["capture"] != "armed" and row["natives"] == "unread"
        assert set(row["artifacts"]) == ({"log-1"} if "launch" in fail else {"log-1", "log-2"})
    if "launch" in fail:
        assert row["kind"] == "whole" and row["failed_cases"] == ["tests/test_recycled.py::test_a"]
    elif fail:
        assert row["kind"] == "nodes"
        assert set(row["failed"]) == {f"tests/test_recycled.py::test_{node}" for node in fail}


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
               "    paths = [os.environ['DEW_COLLECTED']]\n"
               "    if 'test_cut' in config.option.file_or_dir[0]: paths.append(config.option.xmlpath)\n"
               "    for cut in paths:\n"
               "        with open(cut, 'r+') as kept:\n"
               "            kept.truncate(5)\n")
    written(tmp_path, {"cut/conftest.py": cutting,
                       "cut/test_cut.py": "def test_cut():\n    pass\n",
                       "cut/test_import.py": "import pytest\npytest.importorskip('no_such_package')\n",
                       "test_whole.py": "def test_whole():\n    pass\n"})
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", ["tests/cut/test_cut.py", "tests/test_whole.py", "tests/cut/test_import.py"],
            "", out, 600.0, cache="off")
    rows = {row["name"]: row["exitCode"] for row in json.loads(out.read_text())["rows"]}
    assert rows == {"3.12:tests/cut/test_cut.py": 1, "3.12:tests/test_whole.py": 0,
                    "3.12:tests/cut/test_import.py": 1}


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

    def dumped(pid, spy) -> str:
        read.append(int(pid.read_text()))
        return f"thread dump for {read[-1]}"

    monkeypatch.setattr(ci.stalls, "dumped", dumped)
    # The fleet's launcher supplies pipes. Inherit neither this test's regular capture files nor
    # their contents, which would let a missing pipe reader go unnoticed.
    start = ci.child_groups.start

    def piped(command, **options):
        return start(command, **{"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT, **options})

    monkeypatch.setattr(ci.child_groups, "start", piped)
    # A watchdog can write a report longer than a row's summary with pytest capture disabled.
    report = "\n".join(f"stream {n} waits for event {n + 1} on device {n % 4}" for n in range(512))
    marker = tmp_path / "test.pid"
    hanging = [sys.executable, "-c", "import os, signal, sys, time\n"
               "with open(sys.argv[1], 'w') as f: f.write(str(os.getpid()))\n"
               "signal.signal(signal.SIGINT, signal.SIG_DFL)\n"
               "print(sys.argv[2], file=sys.stderr, end='', flush=True)\ntime.sleep(600)",
               str(marker), report]
    began = time.monotonic()
    status = ci.stopped_at_deadline(hanging, dict(os.environ), 1.0, "3.12")
    assert status != 0 and time.monotonic() - began < ci.session.GRACE
    marked = int((tmp_path / "artifacts" / ci.PID_ARTIFACT).read_text())
    assert read == [marked]
    with pytest.raises(ProcessLookupError):
        os.kill(marked, 0)
    [kept] = (tmp_path / "artifacts" / "stalls").iterdir()
    saved = kept.read_text()
    assert f"thread dump for {marked}" in saved and report in saved
    assert ci.stopped_at_deadline([sys.executable, "-c", "raise SystemExit(5)"], dict(os.environ), 60.0,
                                  "3.12") == 5

    # Another session inherited the child's output. Keep a writer open beyond the worker's exit
    # without leaving a child process behind in the test itself.
    writers = []

    def inherited(command, **options):
        process = start(command, **options)
        writers.append(os.open(f"/proc/{process.pid}/fd/2", os.O_WRONLY))
        return process

    # Its child outlives it, as the kill of their group is slow to come.
    beat, groups = tmp_path / "beat", ci.child_groups._cleanup()
    beat.touch()
    leaving = [*hanging[:2], "import os, signal, sys, time\nif os.fork() == 0:\n"
               "    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
               "    while True:\n        os.utime(sys.argv[3])\n        time.sleep(0.01)\n" + hanging[2],
               *hanging[3:], str(beat)]
    signalled = groups.signal_group
    monkeypatch.setattr(groups, "signal_group", lambda group, sent: (
        time.sleep(0.5 if sent == signal.SIGKILL else 0), signalled(group, sent))[1])
    monkeypatch.setattr(ci.child_groups, "start", inherited)
    asked = time.time()
    try:
        ran = ci.watched_pytest(
            leaving, dict(os.environ), 1.0, ci.session.GRACE, marker, "3.12", "streamed", time.monotonic())
    finally:
        for writer in writers:
            os.close(writer)
    [path] = ran.evidence["artifacts"]
    assert ran.expired and report in (tmp_path / "artifacts" / path).read_text()
    # It ended when it did, past its deadline, and not once its group was gone.
    assert asked + 1 < ran.ended < beat.stat().st_mtime


def test_a_run_that_outlives_its_kill_leaves_its_supervisor_no_thread_and_no_descriptor(
        ci, tmp_path, monkeypatch):
    """A pytest in uninterruptible I/O ends no sooner for its kill, and may never: a worker, which runs task
    after task, kept a thread and a pidfd for each."""
    monkeypatch.setattr(ci.stalls, "dumped", lambda pid, spy: "")
    survivors, stop = [], ci.child_groups.stop

    def killed(processes, **_):
        survivors.extend(processes)
        return [process.pid for process in processes]

    def refused(_) -> None:
        raise RuntimeError("can't start new thread")

    def ran_out():
        with ci.running._console() as console:
            return ci.running._run_group([sys.executable, "-c", "import time; time.sleep(600)"],
                                         dict(os.environ), 0.5, 0.0, tmp_path / "test.pid", None, console)

    def watching(*kinds: str) -> tuple[set[threading.Thread], int]:
        """The threads and the descriptors of these kinds this process holds."""
        links = [os.readlink(each) for each in Path("/proc/self/fd").iterdir() if each.is_symlink()]
        return {*threading.enumerate()}, sum(any(kind in link for kind in kinds) for link in links)

    # Nor does one whose reader this process may not start: its group ends with it, and every pipe to it.
    before = watching("pidfd", "pipe:")
    started, start = [], ci.child_groups.start
    monkeypatch.setattr(ci.child_groups, "start", lambda *given, **options: started.append(
        start(*given, **options)) or started[-1])
    with monkeypatch.context() as full:
        full.setattr(threading.Thread, "start", refused)
        with pytest.raises(RuntimeError):
            ran_out()
    assert started[0].poll() is not None and watching("pidfd", "pipe:") == before
    monkeypatch.setattr(ci.child_groups, "stop", killed)
    before = watching("pidfd")
    try:
        ran = ci.watched_pytest([sys.executable, "-c", "import time; time.sleep(600)"], dict(os.environ), 0.5,
                                0.0, tmp_path / "test.pid", "3.12", "left", time.monotonic())
        assert (ran.returncode, ran.expired, ran.ended) == (None, True, None) and survivors[0].poll() is None
        assert watching("pidfd") == before
    finally:
        stop(survivors)


def test_a_launcher_that_stops_reading_cannot_hold_pytest_past_its_deadline(ci, tmp_path):
    """The launcher waits for exit before it reads a byte, including the deadline message."""
    interpreter(tmp_path, "3.12")
    fetcher(tmp_path)
    written(tmp_path, {"test_stall.py": (
        "import time\ndef test_stall():\n"
        "    print('running' * 22000, end='', flush=True)\n    time.sleep(600)\n")})
    script = Path(ci.__file__)
    command = [sys.executable, str(script), "pytest", "--python=3.12", "--report=out.xml", "--deadline=3",
               "--", "-s", "tests/test_stall.py::test_stall"]
    with subprocess.Popen(command, stdout=subprocess.PIPE, pipesize=4096) as process:
        try:
            assert process.wait(timeout=ci.session.GRACE) > 0
        finally:
            if process.poll() is None:
                process.kill()
    [record] = (tmp_path / "artifacts" / "stalls").iterdir()
    assert "running" * 22000 in record.read_text()
