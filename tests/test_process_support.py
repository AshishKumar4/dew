"""Worker reports and cleanup survive failed starts, failed exits and timeouts; a worker forked from a fork
server runs as a fresh interpreter does."""

import errno
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest
from process_support import REPO_ROOT, ProcessGroup, Stuck, output, run_pool, start_process


@pytest.mark.parametrize("forked", [False, True], ids=["owned", "forked"])
def test_a_worker_ends_with_its_owner_however_the_owner_dies(tmp_path, forked):
    """A worker in a session of its own, or forked by the fork server (a script's), and what it started, end
    when the harness that owns them dies, by SIGKILL from outside as by any signal that unwinds nothing: their
    ownership outlives no owner (a worker once outlived its killed owner 43 hours at 195% CPU on the VM;
    armada job 20261028061537-7e66486a). A forked worker's lifeline kills its group, and it dies with its
    fork server."""
    code = ("import os, time\npid = os.fork()\nif pid:\n    print(os.getpid(), pid, flush=True)\n"
            "time.sleep(600)\n")
    command = [str(script(tmp_path, "forks.py", code))] if forked else ["-c", code]
    owner = (
        "import sys, time\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "from process_support import drained, start_process\n"
        f"worker = start_process([sys.executable, *{command!r}], devices=1)\n"
        "print(drained(worker).line(0, timeout=300).strip(), worker.pid, flush=True)\n"
        "time.sleep(600)\n"
    )
    for signal_number in (signal.SIGKILL, signal.SIGTERM):
        harness = subprocess.Popen([sys.executable, "-c", owner], stdout=subprocess.PIPE, text=True,
                                   start_new_session=True)
        assert harness.stdout is not None
        *workers, leader = (int(pid) for pid in harness.stdout.readline().split())
        assert len(workers) == 2 and (workers[0] == leader or not forked)
        os.kill(harness.pid, signal_number)
        harness.wait(timeout=30)
        for worker in workers:
            assert gone_within(worker, 30), (signal_number, worker)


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


@pytest.mark.parametrize("case", ["failed", "slow", "jax_slow", "stalled"])
def test_a_pool_waits_on_each_rank_by_its_own_milestones_and_fails_at_its_first_failure(tmp_path, case):
    """A pool of two ranks, each waited on by its own milestones (`progress_of`, `Waited`): the first runs on
    while the second fails at once, and the pool fails as the second does (an AssertionError naming it, never
    `Stuck`), where a deadline of the first's own held the pool its whole timeout; the first works past the
    timeout marking milestones (directly or via `join_pool`'s JAX monitoring listeners), and the pool waits
    on it; or it stalls while the second keeps marking, and the pool is stuck within its timeout, its peer's
    work no reprieve (a graded run's pool, working on a loaded host, failed on its total time)."""
    def marking(out: Path, seconds: float) -> str:
        return (f"import pathlib, time\np = pathlib.Path({str(out)!r})\n"
                f"for _ in range({int(seconds * 2)}):\n    progress_of = p.with_name(p.name + '.progress')\n"
                "    progress_of.touch()\n    time.sleep(0.5)\np.write_text('{}')")

    def jax_marking(out: Path, steps: int) -> str:
        ready = out.with_name(out.name + ".ready")
        go = out.with_name(out.name + ".go")
        return (
            f"import pathlib, sys, time\nsys.path.insert(0, {str(REPO_ROOT / 'tests')!r})\n"
            "import jax, jax.numpy as jnp\nfrom process_support import join_pool, progress_of\n"
            "jax.devices()\n"
            f"out = pathlib.Path({str(out)!r})\njoin_pool(0, 1, '', out)\n"
            "assert not progress_of(out).exists()\n"
            f"pathlib.Path({str(ready)!r}).touch()\n"
            f"go = pathlib.Path({str(go)!r})\n"
            "while not go.exists():\n    time.sleep(0.02)\n"
            "assert not progress_of(out).exists()\n"
            f"for n in range({steps}):\n"
            "    jax.jit(lambda x, k=n: x + k)(jnp.ones((n + 1,))).block_until_ready()\n"
            "    time.sleep(1.1)\n"
            "assert progress_of(out).exists()\nout.write_text('{}')"
        )

    if case == "jax_slow":
        from process_support import ProcessGroup, pool_reports, progress_of

        outs = [tmp_path / "process0.json", tmp_path / "process1.json"]
        ready = outs[0].with_name(outs[0].name + ".ready")
        go = outs[0].with_name(outs[0].name + ".go")
        # Register both workers with ProcessGroup BEFORE waiting for readiness so any timeout or early
        # crash cleans up all children, warm JAX before signaling readiness, and release via `.go` only
        # after `Waited` is armed inside `pool_reports` (row 18001).
        with ProcessGroup() as group:
            group.running.append(start_process([sys.executable, "-c", jax_marking(outs[0], 4)], devices=1))
            group.running.append(start_process([sys.executable, "-c", marking(outs[1], 0)], devices=1))
            deadline = time.monotonic() + 60.0
            while not ready.exists():
                assert group.running[0].poll() is None, (
                    f"jax_slow worker exited early ({group.running[0].returncode})"
                )
                assert time.monotonic() < deadline, "jax_slow worker did not become ready within 60s"
                time.sleep(0.05)
            assert not progress_of(outs[0]).exists()
            armed_at = [0.0]

            def release() -> None:
                armed_at[0] = time.monotonic()
                go.touch()

            assert pool_reports(group.running, outs, timeout=3, on_armed=release) == [{}, {}]
            assert time.monotonic() - armed_at[0] > 3
        return

    def start(mode, out, *, processes, process_id, coordinator):
        sleeping = "import time; time.sleep(120)"
        codes = {"failed": (sleeping, "raise SystemExit(1)"), "slow": (marking(out, 6), marking(out, 0)),
                 "stalled": (sleeping, marking(out, 120))}[case]
        return start_process([sys.executable, "-c", codes[process_id]], devices=1)

    began = time.monotonic()
    if case == "slow":
        assert run_pool("none", tmp_path, 2, timeout=3, start=start) == [{}, {}]
        assert time.monotonic() - began > 3
        return
    with pytest.raises(Stuck if case == "stalled" else AssertionError):
        run_pool("none", tmp_path, 2, timeout=3 if case == "stalled" else 60, start=start)
    assert time.monotonic() - began < 30


FORKED_REPORT = """\
import json, os, sys, time
import jax
print("to stderr", file=sys.stderr, flush=True)
json.dump({"argv": sys.argv, "orig_argv": sys.orig_argv, "name": __name__, "path": sys.path[0],
           "cwd": os.getcwd(), "zone": time.strftime("%z", time.localtime(0)), "parent": os.getppid(),
           "leads": os.getsid(0) == os.getpid(), "rank": os.environ.get("DEW_PROCESS_ID"),
           "devices": jax.device_count(), "x64": jax.config.jax_enable_x64, "dev": sys.flags.dev_mode,
           "hash": hash("dew")}, sys.stdout)
"""
"""A worker script's view of how it was started, printed as JSON."""


def report(process) -> dict:
    """The JSON a worker printed last, once it exited 0."""
    text = output(process, 300)
    assert process.returncode == 0, text
    return json.loads(text.splitlines()[-1])


def script(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text)
    return path


def test_forked_workers_hold_their_own_environments_devices_and_hash_seeds(tmp_path):
    """Workers forked at once come from fork servers of their own, so each has a fresh interpreter's hash
    seed, as a pool's processes each have theirs; a worker whose environment sets what JAX reads as it
    imports (`JAX_ENABLE_X64`), or other devices (XLA_FLAGS), comes from a server of that environment, and
    holds what it set."""
    hold = tmp_path / "hold"
    held = script(tmp_path, "held.py", FORKED_REPORT.replace(
        "import jax\n", "import jax\nwhile not os.path.exists(sys.argv[1]):\n    time.sleep(0.05)\n"))
    with ProcessGroup() as pool:
        pool.running.extend(start_process([sys.executable, str(held), str(hold)], devices=4)
                            for _ in range(2))
        hold.touch()
        first, second = (report(process) for process in pool.running)
    assert first["parent"] != second["parent"] and first["hash"] != second["hash"], (first, second)
    worker = script(tmp_path, "worker.py", FORKED_REPORT)
    wide = report(start_process([sys.executable, str(worker)], devices=1,
                                environment={"JAX_ENABLE_X64": "1"}))
    narrow = report(start_process([sys.executable, str(worker)], devices=1))
    assert (wide["x64"], narrow["x64"], wide["devices"], first["devices"]) == (True, False, 1, 4)
    assert os.getpid() not in (wide["parent"], narrow["parent"]) and wide["parent"] != narrow["parent"]
