"""A CI task's deadline (tools/armada/ci.py's `tested`): a task past it interrupts its pytest, names every row
it holds red, and says where every thread of its pytest stood."""

import subprocess
import sys

import pytest
from armada_support import loaded


@pytest.fixture
def ci(tmp_path, monkeypatch):
    return loaded(tmp_path, monkeypatch)


"""A stall at collection, by where its thread waits, and the function it waits in."""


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


"""A test that aborts, having written a native library's fatal line and where the dynamic loader holds abort
(the file, its load base, abort's address: dladdr's) to its stderr."""


"""A process two of whose threads fault: the second once the first's handler has marked it seen
(`natives.SHIM`)."""


