"""`dew launch`: the pool it starts, the commands it writes, and how it stops.

Each test runs the launcher as its own process against small Python
programs on this machine, so what is checked is what a shell sees: the exit
code, the output, and which processes are left alive.
"""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from lane_environment import outside_any_cluster
from process_support import drained, owned

REPO_ROOT = Path(__file__).resolve().parents[1]
# The launches below stand in for Slurm, Open MPI or a plain host with
# variables of their own, on a machine in no cluster of its own.
ENV = {**outside_any_cluster(os.environ), "PYTHONPATH": str(REPO_ROOT / "src")}

def launcher(*arguments: str, env: dict[str, str] = ENV) -> subprocess.Popen[str]:
    """`dew launch` as a group the test holds (`process_support.owned`), so a test killed while a launch
    runs takes the launch with it."""
    return owned([sys.executable, "-m", "dew._cli.main", "launch", *arguments], env)


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def started_ranks(tmp_path: Path, count: int, seconds: float = 60) -> list[int]:
    """The pids the ranks wrote, once all `count` have written one."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        pids = [path.read_text() for path in tmp_path.glob("rank*")]
        if len(pids) == count and all(pids):
            return [int(pid) for pid in pids]
        time.sleep(0.1)
    raise AssertionError(f"{count} ranks did not start")


# Each rank records its pid and then waits the way one blocked in a
# collective does.
WAITING_RANK = ("import os, pathlib, sys, time\n"
                "pathlib.Path(sys.argv[1], 'rank' + os.environ['DEW_PROCESS_ID'])"
                ".write_text(str(os.getpid()))\n"
                "time.sleep(600)\n")


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP, signal.SIGINT])
def test_a_signalled_launch_stops_its_pool_and_reports_the_signal(tmp_path, signum):
    """A scheduler's SIGTERM, a closed terminal's SIGHUP and a Ctrl-C all
    stop every rank, which sit in sessions of their own that no terminal
    signal reaches, and the launch exits 128 plus the signal."""
    launch = launcher("--processes-per-host", "2", "--port", "1", "--",
                      sys.executable, "-c", WAITING_RANK, str(tmp_path))
    ranks = started_ranks(tmp_path, 2)
    launch.send_signal(signum)
    assert launch.wait(timeout=60) == 128 + signum
    deadline = time.monotonic() + 10
    while any(alive(pid) for pid in ranks) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not any(alive(pid) for pid in ranks)


def test_a_ranks_lines_reach_the_launch_while_the_rank_runs():
    """A Python rank's print arrives while the rank runs on. Its stdout is
    the launcher's pipe, which Python fills in blocks, so without unbuffered
    output a run's step lines would reach the log only when the run ends.
    The launch runs without PYTHONUNBUFFERED, as from a plain shell."""
    program = "import time\nprint('ready')\ntime.sleep(600)\n"
    shell = {name: value for name, value in ENV.items() if name != "PYTHONUNBUFFERED"}
    launch = launcher("--port", "1", "--", sys.executable, "-c", program, env=shell)
    seen = []
    deadline = time.monotonic() + 30
    try:
        while "[0] ready" not in seen:
            left = max(0.0, deadline - time.monotonic())
            seen.append(drained(launch).line(len(seen), timeout=left).rstrip())
    except TimeoutError:
        pytest.fail(f"the rank's line had not arrived after 30 s; the launch printed {seen}")
    finally:
        launch.send_signal(signal.SIGTERM)
        launch.wait(timeout=60)


# ssh -tt as the launcher runs it, to a host that is this machine: the remote command runs under a
# terminal of its own whose input is ssh's, and closing the connection, as ssh exiting does, hangs that
# terminal up.
def launched(*arguments: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-m", "dew._cli.main", "launch", *arguments],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True, timeout=120)


