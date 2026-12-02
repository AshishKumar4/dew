"""A CI task's deadline (tools/armada/ci.py's `tested`): a task past it interrupts its pytest, names every row
it holds red, and says where every thread of its pytest stood."""

import contextlib
import json
import os
import re
import signal
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from armada_support import interpreter, loaded, written


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


def test_a_task_past_its_deadline_is_interrupted_its_hung_file_red_and_the_rest_run_again(ci, tmp_path):
    """A hang is graded: the task interrupts pytest at its deadline, short of
    armada's own timeout, kills its process group where the interrupt is not
    heard, and writes the file it was spent in red, the deadline's; a file
    pytest left no report of, before the hang or after it, is not graded but
    said stale, which the queue runs again, never a red of its tests (Main,
    2026-11-09: train 745 filed six files packed beside a hung one as reds)."""
    (tmp_path / "tests/test_quick.py").write_text("def test_ok(): pass\n")
    (tmp_path / "tests/test_zlast.py").write_text("def test_after(): pass\n")
    # A hang that ignores ^C, beside a child that holds pytest's output open:
    # neither may keep the task from writing its verdict.
    (tmp_path / "tests/test_hangs.py").write_text(
        "import signal, subprocess, sys, time\n"
        "def test_forever():\n"
        "    subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(600)'])\n"
        "    signal.signal(signal.SIGINT, signal.SIG_IGN)\n"
        "    time.sleep(600)\n")
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    began = time.monotonic()
    ci.task("3.12", ["tests/test_quick.py", "tests/test_hangs.py", "tests/test_zlast.py"], "", out, 3.0,
            grace=2.0)
    # The deadline, the interrupt's grace, one settle budget and the reader's join, with room to spare.
    assert time.monotonic() - began < 3.0 + 2.0 + ci.SETTLE + 10 + 15
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    # Each file runs in a process of its own (ci.py's `task`): the one before the hang is graded green.
    assert {name: (row["exitCode"], row.get("kind")) for name, row in rows.items()} == {
        "3.12:tests/test_quick.py": (0, None), "3.12:tests/test_hangs.py": (1, "deadline"),
        "3.12:tests/test_zlast.py": (1, ci.STALE)}
    assert "spent in tests/test_hangs.py" in rows["3.12:tests/test_zlast.py"]["output"]


def test_a_file_cut_short_by_another_files_deadline_is_run_again_not_green(ci):
    """Where tests of two files interleave (A[0], B[0], A[1]) and the deadline falls in B[0], file A has a
    case, but not every test its collection selected reported: it is not graded green but said stale and run
    again (`grading.graded`, row 12179); with every selected test reported (its set-aside ones among the
    deselected) it is green, and a failed case is still its red."""
    import xml.etree.ElementTree as ET

    def case(name: str, failed: bool = False) -> ET.Element:
        found = ET.Element("testcase", classname="tests.test_a", name=name, file="tests/test_a.py")
        if failed:
            ET.SubElement(found, "failure", message="assert 1 == 2")
        return found

    def grade(own: list, collected: int, deselected: int = 0) -> tuple:
        counted = {"collected": collected, "deselected": deselected}
        red, _, cause = ci.grading.graded("tests/test_a.py", own, own, counted, reported=True, returncode=-2,
                                          expired=3.0, running="tests/test_b.py")
        return bool(red), cause.get("kind")

    assert grade([case("test_0")], collected=2) == (True, ci.STALE)
    assert grade([case("test_0")], collected=3, deselected=2) == (False, None)
    assert grade([case("test_0", failed=True)], collected=2) == (True, "nodes")
    # A case skipped on a missing import says the file red whole, cut short or not.
    skipped = case("test_0")
    ET.SubElement(skipped, "skipped", message="could not import 'absent'")
    red, _, cause = ci.grading.graded("tests/test_a.py", [skipped], [skipped],
                                      {"collected": 2, "deselected": 0}, reported=True, returncode=-2,
                                      expired=3.0, running="tests/test_b.py")
    assert red and cause["kind"] == "whole"


STALLS = {
    "in the interpreter": ("import time\n\n\ndef stalled_reading():\n    time.sleep(60)\n\n\n"
                           "stalled_reading()\n", "stalled_reading"),
    # A mutex its own thread locks again waits in the kernel for good, and no signal wakes it: through
    # ctypes.CDLL without the GIL, as an XLA compile or a wait on a device holds a thread; through PyDLL
    # holding it, which no thread of the process can then take (row 4828).
    "in native code": ("import ctypes\n\nlibc = ctypes.CDLL(None)\nheld = ctypes.create_string_buffer(64)\n"
                       "libc.pthread_mutex_lock(held)\n\n\n"
                       "def stalled_natively():\n    libc.pthread_mutex_lock(held)\n\n\n"
                       "stalled_natively()\n", "stalled_natively"),
    "in native code holding the GIL": (
        "import ctypes\n\nlibc = ctypes.PyDLL(None)\nheld = ctypes.create_string_buffer(64)\n"
        "libc.pthread_mutex_lock(held)\n\n\n"
        "def stalled_holding_the_gil():\n    libc.pthread_mutex_lock(held)\n\n\n"
        "stalled_holding_the_gil()\n", "stalled_holding_the_gil")}
"""A stall at collection, by where its thread waits, and the function it waits in."""


@pytest.mark.parametrize("stall", STALLS)
def test_a_task_past_its_deadline_says_where_every_thread_of_its_pytest_was(ci, tmp_path, stall):
    """A task interrupted at its deadline reports its pytest's every thread as it stood then, its Python
    frames and the native ones under them, a stall before any test ran included, which pytest's own report of
    an interrupt cannot give (2026-11-03: a group stalled 28 minutes in a read with no deadline during
    collection, its row saying only that no tests ran): a thread stalled in the interpreter, or in native code
    holding the GIL or not (an XLA compile, a wait on a device, a collective), read from outside the process.
    The row names the stall's whole record among its evidence in the task's artifacts (`stalls.kept`), its
    stacks and the host's cgroup quota beside them, the host read while the stalled pytest still ran (rows
    5452, 5454)."""
    source, stalled = STALLS[stall]
    artifacts = tmp_path / "artifacts"
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_stalls.py": f"{source}\n\ndef test_never():\n    pass\n"})
    ci.task("3.12", ["tests/test_stalls.py"], "", tmp_path / "rows.json", 3.0, cache="off", grace=5.0)
    [interrupted] = json.loads((tmp_path / "rows.json").read_text())["rows"]
    assert interrupted["kind"] == "deadline"
    # py-spy's frame of the stalled function, by its file and line.
    assert f"{stalled} (test_stalls.py:" in interrupted["output"]
    [kept] = interrupted["artifacts"]
    record = (artifacts / kept).read_text()
    assert f"{stalled} (test_stalls.py:" in record and "cpu.max" in record
    # The host read before the interrupt: the stalled pytest (py-spy's dumped process) among its processes.
    [stalled_pid] = re.findall(r"^Process (\d+):", record, re.M)
    assert any(line.split()[:1] == [stalled_pid] for line in record.split("--- ps")[1].splitlines())


def test_each_stall_of_a_tasks_runs_of_the_same_rows_keeps_its_own_record(ci, tmp_path):
    """A task's two runs of the same rows past their deadlines (a rerun after a deadline) each keep their own
    stall record (`stalls.kept`), neither the other's."""
    first, second = (ci.stalls.kept(tmp_path, "3.12-same", f"stacks of run {run}", time.time())
                     for run in (1, 2))
    assert first != second
    assert first.read_text().endswith("stacks of run 1")
    assert second.read_text().endswith("stacks of run 2")


def test_a_stalled_pytests_threads_say_which_still_compute(ci, tmp_path):
    """A stalled pytest's record tells a process still computing from a stalled one (`stalls.activity`): its
    main thread waiting on another's result, as pytest waits on an XLA computation's buffer, sleeps in the
    kernel and uses next to no CPU over the watch, the thread computing it does (rows 5452, 5454: a dump of
    Python threads alone showed the wait, never whether XLA's threads computed). The computing thread is named
    past the kernel's 15 bytes (prctl's PR_SET_NAME, 15), its name cut mid-character, as a thread's may be."""
    source = ("import ctypes, sys, threading\n\n\ndef spin(started):\n"
              "    ctypes.CDLL(None).prctl(15, ('\\u00e9' * 9).encode())\n    started.set()\n"
              "    while True:\n        pass\n\n\n"
              "started = threading.Event()\n"
              "spinning = threading.Thread(target=spin, args=(started,), daemon=True)\n"
              "spinning.start()\nstarted.wait()\nprint(spinning.native_id, flush=True)\nsys.stdin.read()\n")
    process = subprocess.Popen([sys.executable, "-c", source], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True)
    try:
        computing = int(process.stdout.readline())
        pid = tmp_path / "pid"
        pid.write_text(str(process.pid))
        threads = {thread.tid: thread for thread in ci.stalls.activity(pid)}
    finally:
        process.kill()
        process.wait()
    # The waiting thread sleeps in the kernel, and the computing one used ten times its CPU at least: a
    # sleeping thread may be charged a clock tick (0.01 s) on a busy host, so no reading of its time is
    # exactly none (train 805: 0.01 s against the computing thread's 1.0).
    waiting, spinning = threads[process.pid], threads[computing]
    assert (waiting.state, waiting.waits != "0") == ("S", True), waiting
    assert spinning.cpu >= 10 * max(waiting.cpu, 0.01), (spinning, waiting)


def test_a_task_within_its_deadline_writes_no_stacks(ci, tmp_path):
    """A run that ends within its deadline is never dumped, however close to it it ends: the stacks are the
    deadline's alone, never a timer's before it, which could kill a healthy multithreaded run mid-dump and
    read it red as a whole-file failure (row 3738). A test failing at 7 s of a 10 s deadline keeps its own
    failure in its row, and no thread's stack."""
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_close.py": "import time\n\n\ndef test_close():\n    time.sleep(7)\n"
                                        "    assert False, 'its own failure'\n"})
    ci.task("3.12", ["tests/test_close.py"], "", tmp_path / "rows.json", 10.0, cache="off")
    [row] = json.loads((tmp_path / "rows.json").read_text())["rows"]
    assert row["kind"] == "nodes" and "its own failure" in row["output"]
    assert "(test_close.py:" not in row["output"]


def test_a_task_past_its_deadline_times_the_file_it_stopped_in_at_the_least_it_needs(ci, tmp_path):
    """Dew's base CI run 42382371599 packed tests/test_stacked_blocks.py, which takes over 1,744 s, with four
    short files into a task of a 1,680 s deadline, and the task was red on it run after run: the plan weighed
    the file at its old green time, as its row held what its task's wall time gave a file in proportion to its
    tests' times, none of which the interrupted test had. Past its deadline a task times the file its tests
    were running in at its own tests' seconds and the wall time no file's tests account for, at least what the
    file needs; a file that finished, at its tests' own seconds, graded by them; and a file that never
    started, at none: its row says `unobserved`, for armada to weigh no plan by, names its file at 0 in its
    timings, so armada leaves out of its file timings a file it shares with other rows, and is stale, run
    again, never a red of its tests (Main, 2026-11-09)."""
    deadline = 8.0
    written(tmp_path, {"test_first.py": "import time\n\n\ndef test_first():\n    time.sleep(0.5)\n",
                       "test_stuck.py": "import time\n\n\ndef test_stuck():\n    time.sleep(600)\n",
                       "test_never.py": "def test_never():\n    pass\n"})
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    began = time.monotonic()
    ci.task("3.12", ["tests/test_first.py", "tests/test_stuck.py", "tests/test_never.py"], "", out, deadline,
            cache="off", grace=5.0)
    wall = time.monotonic() - began
    rows = {row["name"]: row for row in json.loads(out.read_text())["rows"]}
    first, stuck, never = (rows[f"3.12:tests/test_{name}.py"] for name in ("first", "stuck", "never"))
    slept = first["tests"]["tests/test_first.py::test_first"]
    assert (first["exitCode"], stuck["kind"], never["kind"]) == (0, "deadline", ci.STALE)
    # Each file runs in a process of its own (ci.py's `task`), timed at its process's wall time, its start
    # among it, which the file costs a container.
    assert slept >= 0.5 and first["seconds"] >= slept
    # The file the deadline stopped holds the wall time the finished file's own did not.
    assert stuck["seconds"] + first["seconds"] >= deadline
    assert stuck["timings"] == {"3.12:tests/test_stuck.py": stuck["seconds"]}
    # The rows claim no more than the task took, and a file that never started none of it.
    assert sum(row["seconds"] for row in rows.values()) <= wall
    assert (never["unobserved"], never["seconds"], never["timings"]) == (
        True, 0.0, {"3.12:tests/test_never.py": 0.0})
    assert "unobserved" not in first and "unobserved" not in stuck
    # The stall's record among this task's own artifacts (`stalls.kept`), never an enclosing task's.
    [kept] = stuck["artifacts"]
    assert (tmp_path / "artifacts" / kept).is_file()


def test_a_files_process_that_stalls_before_any_test_holds_its_tasks_time(ci, tmp_path):
    """A file whose own process stalls before any test begins (its import, its collection) is the deadline's
    red and holds the time its task spent, never a file that never started, which armada weighs no plan by
    (row 3924's review)."""
    (tmp_path / "tests").mkdir(exist_ok=True)
    (tmp_path / "tests/test_importing.py").write_text(
        "import time\ntime.sleep(60)\ndef test_never():\n    pass\n")
    interpreter(tmp_path, "3.12")
    out = tmp_path / "verdict.json"
    ci.task("3.12", ["tests/test_importing.py"], "", out, 3.0, cache="off", grace=2.0)
    [row] = json.loads(out.read_text())["rows"]
    assert (row["exitCode"], row["kind"]) == (1, "deadline")
    assert "unobserved" not in row and row["seconds"] >= 3.0


def test_a_pytest_that_never_began_runs_again_and_one_a_signal_ended_is_red_with_its_signal(ci, tmp_path):
    """A task whose pytest never began (its interpreter would not start: the environment, the launch, an
    install before pytest) has no verdict of any test: its row is said stale and run again, never a red of
    its tests. One whose pytest began and a signal ended, its report never written, is its file's red whole,
    the signal kept on its row for whoever it routes to (Main, 2026-11-09: a write the runner could not make
    before pytest began filed 43 GPU tier parts' files as reds)."""
    interpreter(tmp_path, "3.12")
    python = tmp_path / ".venv-3.12/bin/python"
    kept = python.read_text()
    python.write_text("#!/bin/sh\nexit 3\n")
    written(tmp_path, {"test_any.py": "def test_ok():\n    pass\n"})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "rows.json", 30.0, cache="off")
    [unstarted] = json.loads((tmp_path / "rows.json").read_text())["rows"]
    assert (unstarted["exitCode"], unstarted["kind"]) == (1, ci.STALE)
    python.write_text(kept)
    written(tmp_path, {"test_any.py": "import os\nimport signal\n\n\ndef test_dies():\n"
                                      "    os.kill(os.getpid(), signal.SIGKILL)\n"})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "killed.json", 30.0, cache="off")
    [killed] = json.loads((tmp_path / "killed.json").read_text())["rows"]
    assert (killed["exitCode"], killed["kind"], killed.get("signal")) == (1, "whole", 9)


def test_a_task_says_each_red_row_last_where_armada_keeps_its_tail(ci, tmp_path, capsys):
    """A task's red rows end what it says, each its name, why it is red and what pytest said last: armada
    keeps a task's log tail beside its exit, and a map task's verdict reaches no report but its judge's red
    row, which names that tail (Main, 2026-11-09: a map task "exited 1 after 437 s", its row's "pytest
    exited -9" kept in its output alone)."""
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_any.py": "import os\nimport signal\n\n\ndef test_dies():\n"
                                      "    os.kill(os.getpid(), signal.SIGKILL)\n"})
    capsys.readouterr()
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "killed.json", 30.0, cache="off")
    said = capsys.readouterr().out.rstrip().splitlines()
    red = said.index("RED 3.12:tests/test_any.py")
    assert said[red + 1].startswith("  | pytest was killed by signal 9 with no report of tests/test_any.py")
    # A failure whose report runs long: why its row is red is said, before what pytest said last.
    written(tmp_path, {"test_any.py": "def test_fails():\n"
                                      "    print('\\n'.join(f'line {at}' for at in range(40)))\n"
                                      "    assert False, 'the sum is wrong'\n"})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "failed.json", 30.0, cache="off")
    said = capsys.readouterr().out.rstrip().splitlines()
    red = said.index("RED 3.12:tests/test_any.py")
    assert "the sum is wrong" in said[red + 1] and "  | ..." in said[red:]


ABORTS = """import ctypes, os


class Found(ctypes.Structure):
    _fields_ = [("file", ctypes.c_char_p), ("base", ctypes.c_void_p), ("symbol", ctypes.c_char_p),
                ("address", ctypes.c_void_p)]


def test_aborts():
    print('before the abort')
    os.write(2, b'F1201 a native library: the reason it aborts\\n')
    os.write(2, b'a worker ended by signal 6 before this one\\n')
    libc, found = ctypes.CDLL(None), Found()
    assert libc.dladdr(ctypes.cast(libc.abort, ctypes.c_void_p), ctypes.byref(found))
    os.write(2, f'abort at {found.address:#x} in {found.file.decode()} loaded at {found.base:#x}\\n'.encode())
    os.abort()
"""
"""A test that aborts, having written a native library's fatal line and where the dynamic loader holds abort
(the file, its load base, abort's address: dladdr's) to its stderr."""


def test_a_pytest_a_signal_ends_keeps_its_whole_output_and_its_native_stacks(ci, tmp_path, monkeypatch):
    """A pytest an abort ends (a native library's, here os.abort) keeps its whole output and its processes'
    native stacks among the task's artifacts, named on its red row, so the cause is read from what it left
    (row 5801: train 788's abort left faulthandler's Python stacks and no native frame; owner, 2026-11-13).
    The capture's own scratch (its pipe and what it read) goes once the stacks are read (review of train 791,
    F7)."""
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_any.py": ABORTS})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "aborted.json", 30.0, cache="off")
    [aborted] = json.loads((tmp_path / "aborted.json").read_text())["rows"]
    assert (aborted["exitCode"], aborted.get("signal")) == (1, 6)
    [kept] = aborted["artifacts"]
    record = (tmp_path / "artifacts" / kept).read_text()
    # pytest's own output whole: its Python stacks, then every signalled process's native stacks, read from
    # outside it.
    assert "Fatal Python error: Aborted" in record and "test_any.py" in record
    natives = record.split("== native stacks", 1)[1]
    assert "ended by signal 6" in natives
    # What the test wrote to its stdout and stderr, which pytest's fd capture held in files its death removes:
    # read through /proc while the handler held the process, a native library's fatal message among it (train
    # 1583, 2026-12-01: an XLA worker's abort left faulthandler's stacks alone).
    assert "before the abort" in natives and "F1201 a native library: the reason it aborts" in natives
    # Every native frame located with its file's GNU build ID, so a frame read as ??? is symbolized after the
    # run (row 15042): abort's own frame lies in the file the dynamic loader says holds abort, at the base it
    # loaded that file, its offset within abort's code.
    loader = re.search(r"abort at (0x[0-9a-f]+) in (\S+) loaded at (0x[0-9a-f]+)\n", natives)
    frame = re.search(r"#\d+ (0x[0-9a-f]+) (\S+) base (0x[0-9a-f]+) offset (0x[0-9a-f]+) "
                      r"build-id ([0-9a-f]{16,})  (?:__GI_)?abort\n", natives)
    assert loader and frame, natives
    entry, loaded, base, offset = (int(text, 16) for text in (loader[1], loader[3], frame[3], frame[4]))
    assert os.path.realpath(frame[2]) == os.path.realpath(loader[2]) and base == loaded
    assert entry - loaded <= offset < entry - loaded + 0x1000
    assert not list(scratch.glob("dew-capture-*"))
    # The row says its capture was armed and the stacks were read: what the land queue publishes a red that
    # does not repeat on (bible §88).
    assert (aborted["capture"], aborted["natives"]) == ("armed", "read")


def test_a_files_gnu_build_id_is_read_from_its_note_segment(ci, tmp_path):
    """The build ID a frame's offset is symbolized against is the file's NT_GNU_BUILD_ID note, read from its
    PT_NOTE segment past a note of another kind; a file with none says none, and one not an ELF says so."""
    def elf(*notes: tuple[int, bytes]) -> bytes:
        segment = b"".join(struct.pack("<III", 4, len(desc), kind) + b"GNU\0" + desc for kind, desc in notes)
        header = b"\x7fELF\x02\x01\x01" + bytes(9) + struct.pack(
            "<HHIQQQIHHHHHH", 3, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
        return header + struct.pack("<IIQQQQQQ", 4, 4, 120, 0, 0, len(segment), len(segment), 4) + segment

    build = bytes(range(7, 27))
    for name, data, said in (("built.so", elf((5, bytes(8)), (3, build)), build.hex()),
                             ("unbuilt.so", elf((5, bytes(8))), "none"),
                             ("text.so", b"not an ELF file at all, longer than its header" * 2,
                              "unread (not a 64-bit little-endian ELF)")):
        (tmp_path / name).write_bytes(data)
        assert ci.natives.build_id(str(tmp_path / name)) == said


def test_a_red_whose_capture_could_not_be_armed_says_why(ci, tmp_path, monkeypatch):
    """A red row whose task could not arm the native-stack capture says why on its row (`capture`), so the
    land queue never takes it for a red whose signal would have been read (bible §88: a red that does not
    repeat publishes only where CI keeps a native backtrace of any task a signal ends)."""
    interpreter(tmp_path, "3.12")
    monkeypatch.setattr(ci.natives, "built", lambda: (None, "no C compiler in the container"))
    written(tmp_path, {"test_any.py": "def test_fails():\n    assert False\n"})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "unarmed.json", 30.0, cache="off")
    [red] = json.loads((tmp_path / "unarmed.json").read_text())["rows"]
    assert red["exitCode"] == 1 and "natives" not in red
    assert red["capture"] == "no C compiler in the container"


def test_a_signalled_process_the_collector_never_read_leaves_its_rows_natives_unread(ci, tmp_path):
    """A process a signal ends whose word the collector never reads (the collector gone, as one ended with
    words still queued) marks itself signalled from its own handler, so the row says its native stacks are
    `unread`: the land queue never takes such a run for one that kept them (review, 2026-11-13)."""
    capture = ci.natives.Capture(Path(sys.executable).with_name("py-spy"))
    assert capture.variables, capture.why
    capture.collector.kill()
    capture.collector.wait()
    subprocess.run([sys.executable, "-c", "import os; os.abort()"], env={**os.environ, **capture.variables},
                   check=False, timeout=60)
    capture.stacks()
    assert capture.evidence() == {"capture": "armed", "natives": "unread"}


def test_a_signalled_processs_outcome_is_the_collectors_record_never_its_output(ci, tmp_path):
    """Whether a signalled process's stacks were read is the collector's record of that process, never words
    in its output, which the stacks' text carries: a process whose stacks no reader could read stays unread
    though its stderr wrote a read's very header (audit, 2026-12-02; the aborting pytest above, whose stderr
    names another process's signal, stays read)."""
    tools = tmp_path / "bin"
    tools.mkdir()
    for name in ("py-spy", "pystack"):
        (tools / name).write_text("#!/bin/sh\nexit 1\n")
        (tools / name).chmod(0o755)
    capture = ci.natives.Capture(tools / "py-spy")
    assert capture.variables, capture.why
    mimic = f"): {ci.natives.HELD}\n"
    aborts = f"import os, sys; sys.stderr.write({mimic!r}); sys.stderr.flush(); os.abort()"
    with (tmp_path / "stderr").open("w") as stderr:
        subprocess.run([sys.executable, "-c", aborts], env={**os.environ, **capture.variables}, stderr=stderr,
                       check=False, timeout=120)
    stacks = capture.stacks()
    assert ci.natives.UNREAD in stacks and mimic in stacks
    assert capture.evidence() == {"capture": "armed", "natives": "unread"}


def test_a_collector_stopped_before_its_record_is_closed_leaves_its_process_unread(ci, tmp_path):
    """A process whose stacks the collector read, but whose record it had not yet written and closed when it
    was stopped, is unread and its stacks are in no record: the collector marks how it read a process only
    once that process's record is closed (audit, 2026-12-02: the read mark preceded the record, so a collector
    stopped between them said read and kept no stack)."""
    tools = tmp_path / "bin"
    tools.mkdir()
    # pystack reads the process's frames at once; locating their addresses then holds the collector until the
    # capture stops it, the dying process having stopped waiting for it after 3 s.
    for name, text in (("py-spy", "exit 1"), ("pystack", "echo 'Thread 1: its native frames'"),
                       ("python", "sleep 60")):
        (tools / name).write_text(f"#!/bin/sh\n{text}\n")
        (tools / name).chmod(0o755)
    capture = ci.natives.Capture(tools / "py-spy")
    assert capture.variables, capture.why
    environment = {**os.environ, **capture.variables, "DEW_NATIVE_SECONDS": "3"}
    subprocess.run([sys.executable, "-c", "import os; os.abort()"], env=environment, check=False, timeout=120)
    stacks = capture.stacks()
    assert capture.signalled == 1 and "Thread 1: its native frames" not in stacks
    assert capture.evidence() == {"capture": "armed", "natives": "unread"}


SECOND_FAULT = """import ctypes, faulthandler, os, threading, time
faulthandler.enable()
seen = os.path.join(os.environ["DEW_NATIVE_DONE"], f"seen.{os.getpid()}")


def faults(after_the_first):
    while after_the_first and not os.path.exists(seen):
        time.sleep(0.01)
    ctypes.memset(0, 0, 1)


threads = [threading.Thread(target=faults, args=(second,)) for second in (False, True)]
[thread.start() for thread in threads]
[thread.join() for thread in threads]
"""
"""A process two of whose threads fault: the second once the first's handler has marked it seen
(`natives.SHIM`)."""


def test_a_process_two_threads_of_which_a_signal_ends_keeps_its_native_stacks(ci):
    """A process whose second thread faults while its first's fault is being reported lives until the
    collector has read every thread's stacks, then dies by the signal: the second waits in its handler rather
    than ending the process before the read (train 928, 2026-11-16: an XLA compile's SIGSEGV left no stack
    read). The collector is held stopped until both threads are inside their handlers (SIGSEGV blocked in
    each), so the two overlap."""
    capture = ci.natives.Capture(Path(sys.executable).with_name("py-spy"))
    assert capture.variables, capture.why
    os.kill(capture.collector.pid, signal.SIGSTOP)
    child = subprocess.Popen([sys.executable, "-c", SECOND_FAULT], env={**os.environ, **capture.variables},
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        def handling() -> int:
            blocked = 0
            for status in Path(f"/proc/{child.pid}/task").glob("*/status"):
                with contextlib.suppress(OSError):
                    mask = re.search(r"^SigBlk:\s*([0-9a-f]+)", status.read_text(), re.MULTILINE)
                    blocked += bool(mask and int(mask[1], 16) & 1 << (signal.SIGSEGV - 1))
            return blocked

        until = time.monotonic() + 60
        while handling() < 2 and child.poll() is None and time.monotonic() < until:
            time.sleep(0.05)
        overlapped = child.poll() is None and handling() == 2
    finally:
        os.kill(capture.collector.pid, signal.SIGCONT)
        try:
            ended = child.wait(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            ended = child.wait()
        capture.stacks()
    assert overlapped, "the second fault ended the process before its stacks were read"
    assert ended == -signal.SIGSEGV
    assert capture.evidence() == {"capture": "armed", "natives": "read"}


def test_a_worker_a_signal_ends_keeps_its_native_stacks_though_pytest_exits_red(ci, tmp_path):
    """A process a test starts (a worker, here in another directory) that a signal ends keeps its native
    stacks with the run's whole output, though pytest itself exits red rather than by the signal (review,
    2026-11-13: the capture kept a signal-ended pytest's alone, and a worker's paths were relative to where it
    ran)."""
    interpreter(tmp_path, "3.12")
    written(tmp_path, {"test_any.py": "import subprocess\nimport sys\n\n\ndef test_worker_aborts():\n"
                                      "    done = subprocess.run([sys.executable, '-c',"
                                      " 'import os; os.abort()'], cwd='/')\n"
                                      "    assert done.returncode == 0\n"})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "worker.json", 30.0, cache="off")
    [red] = json.loads((tmp_path / "worker.json").read_text())["rows"]
    assert red["exitCode"] == 1 and "signal" not in red
    [kept] = red["artifacts"]
    assert "ended by signal 6" in (tmp_path / "artifacts" / kept).read_text().split("== native stacks", 1)[1]


def test_a_thread_with_no_python_state_that_aborts_keeps_its_own_native_stack(ci, tmp_path):
    """A native thread Python never knew (a C library's worker, as XLA's) that aborts keeps its own stack
    among the native stacks, read from outside the process by an unwinder of every OS thread (review,
    2026-11-13: py-spy's native mode reads only the threads Python knows)."""
    interpreter(tmp_path, "3.12")
    (tmp_path / "aborting.c").write_text(
        "#include <pthread.h>\n#include <stdlib.h>\n#include <unistd.h>\n"
        "void *aborting_worker(void *x) { usleep(200000); abort(); return x; }\n"
        "void start(void) { pthread_t t; pthread_create(&t, 0, aborting_worker, 0); }\n")
    subprocess.run(["cc", "-shared", "-fPIC", "-g", "-o", str(tmp_path / "aborting.so"),
                    str(tmp_path / "aborting.c"), "-lpthread"], check=True)
    written(tmp_path, {"test_any.py": "import ctypes\nimport time\n\n\ndef test_native_abort():\n"
                                      f"    ctypes.CDLL({str(tmp_path / 'aborting.so')!r}).start()\n"
                                      "    time.sleep(30)\n"})
    ci.task("3.12", ["tests/test_any.py"], "", tmp_path / "native.json", 60.0, cache="off")
    [red] = json.loads((tmp_path / "native.json").read_text())["rows"]
    [kept] = red["artifacts"]
    # The worker's own frame, by its source line (the unwinder names a frame by its debug line where the
    # library's symbols are sparse): line 4, the worker's abort.
    record = (tmp_path / "artifacts" / kept).read_text()
    assert 'aborting.c", line 4' in record.split("== native stacks", 1)[1]
