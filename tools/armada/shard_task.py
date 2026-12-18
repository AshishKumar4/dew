"""One task of a GitHub shard (.github/workflows/train-gha.yml's `ran`), run as the shard runs each: in a session of
its own, its output read as it comes, its leader reaped (`os.wait4`) for the CPU it and the descendants it waited for
spent, then the rest of its group killed. Its output's end decides nothing: a process that left the group and kept the
output open (a native capture's collector started in a session of its own held a shard on the pipe past its task's
kill, the shard and every task's receipt in it lost) costs the task the output it still held after `DRAIN_SECONDS`,
never the shard."""

import contextlib
import os
import signal
import subprocess
import threading

DRAIN_SECONDS = 30
"""How long a task's output is read after its leader ended and its group was killed."""


def ran(command: list[str], *, cwd: str, env: dict[str, str], seconds: float) -> tuple[int, str, bool, float]:
    """`command`'s exit (124 where it ran past `seconds`, its whole group killed then), its output, whether it ran
    past `seconds`, and the CPU-seconds, user and system, it and the descendants it waited for spent."""
    proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            errors="replace", start_new_session=True)
    lines: list[str] = []

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    expired = threading.Event()

    def killed() -> None:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)

    def expire() -> None:
        expired.set()
        killed()

    timer = threading.Timer(seconds, expire)
    timer.start()
    try:
        _, status, usage = os.wait4(proc.pid, 0)
    finally:
        timer.cancel()
    # Its leader gone, what it left in its group goes with it; the output is read for a bounded while after.
    killed()
    reader.join(DRAIN_SECONDS)
    proc.returncode = os.waitstatus_to_exitcode(status)
    return (124 if expired.is_set() else proc.returncode), "".join(lines), expired.is_set(), \
        round(usage.ru_utime + usage.ru_stime, 2)
