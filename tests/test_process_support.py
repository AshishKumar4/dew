"""Worker reports and cleanup survive failed starts, failed exits and timeouts."""

import errno
import os
import select
import subprocess
import sys
import time
from pathlib import Path

import pytest
from process_support import ProcessGroup, drained, output, run_pool, running, start_process


def test_finalizer_kills_descendants_after_the_session_leader_exits():
    code = (
        "import os, time\n"
        "pid = os.fork()\n"
        "if pid == 0:\n"
        "    time.sleep(600)\n"
        "else:\n"
        "    print(pid, flush=True)\n"
    )
    with ProcessGroup() as pool:
        process = start_process([sys.executable, "-c", code], devices=1)
        pool.running.append(process)
        descendant = int(drained(process).line(0, timeout=60))
        process.wait(timeout=5)
        os.kill(descendant, 0)
    assert not running(descendant)


def test_a_worker_ends_with_its_owner_however_the_owner_dies(tmp_path):
    """A worker in a session of its own, and what it started, end when the harness that owns them dies, by
    SIGKILL from outside as by any signal that unwinds nothing: their ownership outlives no owner (the
    maintainer, 2026-10-28: a worker outlived its killed owner 43 hours at 195% CPU on the VM; armada job
    20261028061537-7e66486a)."""
    owner = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "from process_support import drained, start_process\n"
        "code = ('import os, time\\npid = os.fork()\\n'\n"
        "        'if pid:\\n    print(os.getpid(), pid, flush=True)\\ntime.sleep(600)\\n')\n"
        "worker = start_process([sys.executable, '-c', code], devices=1)\n"
        "print(drained(worker).line(0, timeout=60).strip(), flush=True)\n"
        "time.sleep(600)\n"
    )
    for signal_number in (9, 15):
        harness = subprocess.Popen([sys.executable, "-c", owner], stdout=subprocess.PIPE, text=True,
                                   start_new_session=True)
        assert harness.stdout is not None
        workers = [int(pid) for pid in harness.stdout.readline().split()]
        assert len(workers) == 2
        os.kill(harness.pid, signal_number)
        harness.wait(timeout=30)
        for worker in workers:
            assert gone_within(worker, 30), (signal_number, worker)


def test_a_worker_that_ends_by_itself_leaves_its_owner_nothing_running(tmp_path):
    """A worker that ends on its own, its owner reading its output and never stopping it (a rank that
    finishes), leaves no process of its ownership running beside the owner: its lifeline ends with it and
    kills nothing, as the group's id is then free for another process."""
    before = children()
    process = start_process([sys.executable, "-c", "print('done')"], devices=1)
    assert output(process, 60).strip() == "done"
    assert all(gone_within(pid, 30) for pid in children() - before), children() - before


def children() -> set[int]:
    """This process's live children, every thread's (/proc's children lists)."""
    return {int(pid) for task in Path("/proc/self/task").iterdir()
            for pid in (task / "children").read_text().split()}


def gone_within(pid: int, seconds: float) -> bool:
    """Whether process `pid` has ended (gone, or a zombie no one reaps yet) within `seconds`: its pidfd is
    readable once it ends. A number that names a thread of another process by now (`pidfd_open`'s EINVAL)
    held a process that ended, its number taken again (a busy fleet node, row 15341's run)."""
    try:
        ended = os.pidfd_open(pid)
    except ProcessLookupError:
        return True
    except OSError as error:
        if error.errno == errno.EINVAL:
            return True
        raise
    try:
        return bool(select.select([ended], [], [], seconds)[0])
    finally:
        os.close(ended)


def test_a_pool_fails_at_its_first_failed_worker_whatever_an_earlier_one_still_runs(tmp_path):
    """A pool of two ranks, the first of which runs on while the second fails at once: the pool fails as
    the second does, by its failure (an AssertionError naming it, never the timeout's `Stuck`), within one
    deadline for both, where waiting on the first under its own deadline before the second held the pool
    its whole timeout and named a stuck rank in place of the failed one."""
    def start(mode, out, *, processes, process_id, coordinator):
        code = "import time; time.sleep(120)" if process_id == 0 else "raise SystemExit(1)"
        return start_process([sys.executable, "-c", code], devices=1)

    began = time.monotonic()
    with pytest.raises(AssertionError):
        run_pool("none", tmp_path, 2, timeout=60, start=start)
    assert time.monotonic() - began < 30
