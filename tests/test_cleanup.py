"""dew._cleanup: its teardown, every step run and each failure saying which step it was, and its process
groups, real processes, each the leader of a session of its own, ended as the library and the CI harness end
them."""

import contextlib
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from test_process_support import gone_within
from tool_support import descriptors

from dew._cleanup import attempted, start, stop


@contextlib.contextmanager
def started(program: str, **options):
    """`program` as a group of its own that nothing owns, ended by the test whatever it asserts."""
    process = subprocess.Popen([sys.executable, "-c", program], start_new_session=True,
                               stdout=subprocess.PIPE, text=True, **options)
    try:
        yield process
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        process.stdout.close()


def test_a_group_whose_owner_is_killed_before_its_lifeline_knows_it_ends_with_its_owner(tmp_path):
    """An owner killed between its group's start and its lifeline's reading the group's id (the window an
    owner busy elsewhere, its other thread holding the interpreter, keeps open while its command already
    runs) takes the group with it: the command runs only once its lifeline holds the group (row 4395),
    where the group had outlived its owner in its session of its own. The command here kills the owner
    itself, as soon as it runs."""
    recorded = tmp_path / "pid"
    command = ["sh", "-c", f'echo $$ > {recorded}; kill -9 "$PPID"; exec sleep 600']
    program = ("import random, sys, threading, time\n"
               "from dew._cleanup import start\n"
               "numbers = [random.random() for _ in range(2_000_000)]\n"
               "def busy():\n"
               "    while True:\n"
               "        sorted(numbers)\n"
               "threading.Thread(target=busy, daemon=True).start()\n"
               f"start({command!r})\n"
               "time.sleep(600)\n")
    owner = subprocess.Popen([sys.executable, "-c", program], start_new_session=True)
    try:
        assert owner.wait(timeout=120) == -signal.SIGKILL
        command_pid = int(recorded.read_text())
        try:
            assert gone_within(command_pid, 30)
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.kill(command_pid, signal.SIGKILL)
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(owner.pid, signal.SIGKILL)
        owner.wait()


class Interrupted(Exception):
    """What a caller's deadline, or a Ctrl-C, raises in a start under way."""


def lifelines() -> int:
    """How many lifelines this process has started that still run (zombies, which have no command line,
    aside)."""
    found = 0
    for entry in Path("/proc").iterdir():
        with contextlib.suppress(OSError, IndexError):
            parent = int((entry / "stat").read_text().rpartition(")")[2].split()[1])
            found += parent == os.getpid() and b"_cleanup.py" in (entry / "cmdline").read_bytes()
    return found


def test_a_start_interrupted_before_its_command_runs_leaves_nothing_behind(tmp_path):
    """An interruption that reaches `start` while its group starts (in its lifeline's or its gate's Popen,
    or while its gate is released and executes the command) leaves nothing of it: its command, once it
    runs, does not outlive the start that raised, though its owner, the test, runs on, and no lifeline of
    it nor descriptor it opened is left. Alarms a millisecond apart land across the start's steps. The
    command writes its id whole (a write beside it renamed into place), so a command stopped as it wrote
    leaves none to read, never a part."""
    armed = {"on": False}

    def interrupt(number: int, frame: object) -> None:
        if armed["on"]:
            raise Interrupted

    previous = signal.signal(signal.SIGALRM, interrupt)
    interrupted, survivors = 0, []
    opened, held = descriptors(), lifelines()
    try:
        for step in range(40):
            recorded = tmp_path / f"{step}.pid"
            armed["on"] = True
            signal.setitimer(signal.ITIMER_REAL, 0.001 * (step + 1))
            try:
                started = start(["sh", "-c", f"echo $$ > {recorded}.part && mv {recorded}.part {recorded}; "
                                              "exec sleep 600"])
                armed["on"] = False
            except Interrupted:
                interrupted += 1
            else:
                stop([started])
                continue
            finally:
                armed["on"] = False
                signal.setitimer(signal.ITIMER_REAL, 0)
            time.sleep(0.5)
            if recorded.exists() and not gone_within(pid := int(recorded.read_text()), 5):
                survivors.append(pid)
                os.kill(pid, signal.SIGKILL)
    finally:
        signal.signal(signal.SIGALRM, previous)
    # A lifeline let go ends on its own pipe's close, a moment after.
    deadline = time.monotonic() + 30
    while lifelines() > held and time.monotonic() < deadline:
        time.sleep(0.1)
    assert interrupted and not survivors
    assert (descriptors() - opened, lifelines()) == (set(), held)


def test_every_step_runs_and_each_failure_carries_its_own_step():
    """Two failing steps around one that passes: all three run, the first failure is raised, and it
    carries each failed step's label, its own and the later one's; the passing step's label is on none."""
    ran = []

    def failing(name):
        def step():
            ran.append(name)
            raise OSError(name)

        return step

    with pytest.raises(OSError) as raised:
        attempted([("closing the rollout", failing("rollout")),
                   ("closing the log", lambda: ran.append("log")),
                   ("closing the tracker", failing("tracker"))])
    assert ran == ["rollout", "log", "tracker"]
    notes = " ".join(raised.value.__notes__)
    assert "closing the rollout" in notes and "closing the tracker" in notes
    assert "closing the log" not in notes
