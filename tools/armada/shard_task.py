"""One task of a GitHub shard (.github/workflows/train-gha.yml's `ran`), run inside a dedicated two-layer
per-task subreaper (`PR_SET_CHILD_SUBREAPER` on Linux) so its output streams as it runs, its leader and every
descendant — including separate-session processes launched without a `child_groups` lifeline — are killed and
reaped through `ECHILD` on exit, inner timeout, or hard outer failsafe while preserving PID-lifetime safety
(`WNOWAIT` before signaling, zero unpinned or post-reap PID signals), exact signal termination status (e.g.
`-9` for SIGKILL/OOM) is preserved, and `os.wait4` reports full subtree CPU or `None` when accounting is
incomplete (row 17701). Its output's end decides nothing: an escaped process keeping stdout open costs only
the unread tail past `DRAIN_SECONDS`, never the shard."""

import contextlib
import ctypes
import errno
import json
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

DRAIN_SECONDS = 30
"""How long a task's output is read after its subreaper ended and its tree was killed."""
REAP_GRACE_SECONDS = 10.0
"""How long a subreaper drives SIGKILL + `wait4(-1, WNOHANG)` sweeps to reap all adopted descendants through
`ECHILD`; if any descendant still cannot be reaped or subreaper setup failed, CPU accounting is reported as
`None` (incomplete) rather than returning a partial number."""
_PR_SET_CHILD_SUBREAPER = 36


def _kill_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGKILL)


def _enable_subreaper() -> bool:
    if not sys.platform.startswith("linux"):
        return False
    try:
        return ctypes.CDLL(None).prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0
    except (OSError, AttributeError):
        return False


def _direct_child_pids(my_pid: int) -> list[int] | None:
    """Direct (immediate) children of `my_pid` via `/proc/{my_pid}/task/{tid}/children`, or `None` if
    `/proc` cannot be inspected. Because `my_pid` is their sole parent and holds the single reap loop, none
    of these PIDs can be reaped or recycled before this caller invokes `os.wait4`."""
    task_dir = f"/proc/{my_pid}/task"
    try:
        tids = os.listdir(task_dir)
    except OSError as exc:
        print(f"shard_task: /proc scan failed ({task_dir}): {exc}", file=sys.stderr, flush=True)
        return None
    found: list[int] = []
    seen: set[int] = set()
    for tid in tids:
        try:
            raw = Path(f"{task_dir}/{tid}/children").read_text()
        except FileNotFoundError:
            continue
        except OSError as exc:
            print(f"shard_task: /proc children read failed ({my_pid}/{tid}): {exc}",
                  file=sys.stderr, flush=True)
            return None
        for tok in raw.split():
            if tok.isdigit():
                child = int(tok)
                if child not in seen:
                    seen.add(child)
                    found.append(child)
    return found


def _reap_all_children() -> tuple[bool, bool]:
    """Non-blocking reap sweep; returns `(reached_echild, reaped_any)`."""
    reaped_any = False
    while True:
        try:
            pid, _, _ = os.wait4(-1, os.WNOHANG)
        except ChildProcessError:
            return True, reaped_any
        if pid <= 0:
            return False, reaped_any
        reaped_any = True


def _reap_direct_children(my_pid: int, grace: float) -> tuple[bool, bool]:
    """Kill and reap every generation of direct/adopted children of `my_pid` through `ECHILD`. Returns
    `(reached_echild, had_any_children)`. Every PID signaled is a direct unreaped child of `my_pid`, so
    Linux cannot recycle it before `_reap_all_children()` runs; killing each generation reparents its
    children directly to `my_pid` under `PR_SET_CHILD_SUBREAPER`."""
    echild, reaped_any = _reap_all_children()
    if echild:
        return True, reaped_any
    reap_until = time.monotonic() + grace
    while True:
        children = _direct_child_pids(my_pid)
        if children:
            for pid in children:
                with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                    os.kill(pid, signal.SIGKILL)
        echild, _ = _reap_all_children()
        if echild:
            return True, True
        if time.monotonic() >= reap_until:
            return False, True
        time.sleep(0.02)


def _open_pidfd(pid: int) -> int | None:
    if not hasattr(os, "pidfd_open"):
        return None
    try:
        return os.pidfd_open(pid, 0)
    except OSError as exc:
        if exc.errno in (errno.ENOSYS, errno.EPERM):
            return None
        raise


def _exited_unreaped(pid: int) -> bool:
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def _wait_exited_unreaped(pid: int, timeout: float | None = None) -> bool:
    """Wait until direct child `pid` has exited WITHOUT reaping it (keeping `pid` owned and unrecyclable
    until the caller finishes signaling its process group and calls `os.wait4(pid, 0)`). With `timeout`,
    returns True iff `pid` exited within `timeout` seconds and False iff it is still live at expiry."""
    if timeout is None:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT)
        return True
    if _exited_unreaped(pid):
        return True
    deadline = time.monotonic() + max(0.0, timeout)
    pidfd = _open_pidfd(pid)
    if pidfd is not None:
        try:
            while True:
                remaining = deadline - time.monotonic()
                ready, _, _ = select.select([pidfd], [], [], max(0.0, remaining))
                if ready:
                    return True
                if time.monotonic() >= deadline:
                    return _exited_unreaped(pid)
        finally:
            os.close(pidfd)
    while True:
        if _exited_unreaped(pid):
            return True
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return _exited_unreaped(pid)
        time.sleep(min(0.05, remaining))


def _read_pipe_json(fd: int) -> dict[str, object]:
    raw = bytearray()
    try:
        while chunk := os.read(fd, 4096):
            raw.extend(chunk)
    except OSError as exc:
        print(f"shard_task: status pipe read failed: {exc}", file=sys.stderr, flush=True)
    finally:
        os.close(fd)
    try:
        parsed = json.loads(raw.decode()) if raw else {}
    except (UnicodeDecodeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _write_pipe_json(fd: int, payload: dict[str, object]) -> None:
    encoded = json.dumps(payload).encode()
    with contextlib.suppress(OSError):
        os.write(fd, encoded)
        os.close(fd)


def _wait_helper_or_ctrl(helper_pid: int, ctrl_r: int) -> bool:
    """Wait until either `helper_pid` exits (left unreaped) or `ctrl_r` becomes readable/EOF (outer failsafe
    triggered or parent died). Returns True iff `ctrl_r` triggered first."""
    pidfd = _open_pidfd(helper_pid)
    if pidfd is not None:
        try:
            ready, _, _ = select.select([pidfd, ctrl_r], [], [])
            return ctrl_r in ready and pidfd not in ready
        finally:
            os.close(pidfd)
    while True:
        if _exited_unreaped(helper_pid):
            return False
        ready, _, _ = select.select([ctrl_r], [], [], 0.05)
        if ready:
            return True


def _subreaper_main(seconds: float, status_fd: int, command: list[str]) -> int:
    subreaper_ok = _enable_subreaper()
    my_pid = os.getpid()
    child = subprocess.Popen(command, start_new_session=True)
    exited = _wait_exited_unreaped(child.pid, timeout=seconds)
    # Decide expiry strictly before signaling/reaping while `child.pid` is pinned unreaped so an
    # already-exited child (including `-9`/OOM) is never misclassified as 124 (row 17980).
    expired = not exited and not _exited_unreaped(child.pid)
    _kill_group(child.pid)
    _, status, _ = os.wait4(child.pid, 0)
    child.returncode = os.waitstatus_to_exitcode(status)
    reached_echild, _ = _reap_direct_children(my_pid, REAP_GRACE_SECONDS)
    _write_pipe_json(status_fd, {
        "expired": expired,
        "returncode": child.returncode,
        "complete": reached_echild and subreaper_ok,
    })
    return 0


def _kill_process_and_group(pid: int) -> None:
    """Signal both the pinned direct child `pid` and its process group `pid` (handles the pre-`setsid`
    window where process group `pid` does not yet exist)."""
    _kill_group(pid)
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.kill(pid, signal.SIGKILL)


def _scope_main(seconds: float, status_fd: int, ctrl_r: int, command: list[str]) -> int:
    """Outer per-task subreaper scope: stays alive even if the inner helper hangs or dies, so killing the
    inner helper reparents the payload and all separate-session descendants directly to this scope for
    kernel-pinned direct-child termination and reaping through `ECHILD`."""
    scope_subreaper_ok = _enable_subreaper()
    helper_r, helper_w = os.pipe()
    helper_pid = os.fork()
    if helper_pid == 0:
        os.close(ctrl_r)
        os.close(status_fd)
        os.close(helper_r)
        code = 127
        try:
            os.setsid()
            code = _subreaper_main(seconds, helper_w, command)
        except BaseException as exc:
            print(f"shard_task: helper launch failed: {exc}", file=sys.stderr, flush=True)
            code = 127
        finally:
            os._exit(code)
    os.close(helper_w)
    try:
        outer_triggered = _wait_helper_or_ctrl(helper_pid, ctrl_r)
    finally:
        os.close(ctrl_r)
    if outer_triggered:
        _kill_process_and_group(helper_pid)
        _wait_exited_unreaped(helper_pid)
    # `helper_pid` is exited and still unreaped: kill its PID/group, then reap it so Linux reparents any
    # surviving payload/separate-session descendants directly to this outer subreaper scope.
    _kill_process_and_group(helper_pid)
    _, helper_status, _ = os.wait4(helper_pid, 0)
    strays_cleared, had_strays = _reap_direct_children(os.getpid(), REAP_GRACE_SECONDS)
    helper_meta = _read_pipe_json(helper_r)
    clean_helper = not outer_triggered and not had_strays
    raw_helper_rc = helper_meta.get("returncode")
    if isinstance(raw_helper_rc, int) and not isinstance(raw_helper_rc, bool):
        helper_rc: int | None = raw_helper_rc
    else:
        wait_rc = os.waitstatus_to_exitcode(helper_status)
        # Missing helper status on an otherwise exit-0 helper fails closed rather than turning a launch
        # failure into exit 0; external signals (e.g. -9) are preserved verbatim even when strays remained.
        helper_rc = wait_rc if wait_rc != 0 else 1
    _write_pipe_json(status_fd, {
        "expired": bool(helper_meta.get("expired")) or outer_triggered,
        "returncode": None if outer_triggered else helper_rc,
        "complete": bool(helper_meta.get("complete")) and scope_subreaper_ok and clean_helper
        and strays_cleared,
    })
    return 0


def ran(command: list[str], *, cwd: str, env: dict[str, str], seconds: float,
        outer_grace: float = REAP_GRACE_SECONDS + 15.0) -> tuple[int, str, bool, float | None]:
    """`command`'s exact exit code (`124` on timeout; negative `-sig` preserved for signal termination such
    as `-9` on SIGKILL/OOM), its output, whether it ran past `seconds`, and the CPU-seconds spent by the
    task and all its reaped descendants (or `None` when subtree reaping could not be confirmed complete)."""
    status_r, status_w = os.pipe()
    ctrl_r, ctrl_w = os.pipe()
    os.set_inheritable(status_w, True)
    os.set_inheritable(ctrl_r, True)
    wrapper_cmd = [sys.executable, str(Path(__file__).resolve()), "--scope", str(seconds), str(status_w),
                   str(ctrl_r), "--", *command]
    proc = subprocess.Popen(
        wrapper_cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        errors="replace", start_new_session=True, pass_fds=(status_w, ctrl_r),
    )
    os.close(status_w)
    os.close(ctrl_r)
    lines: list[str] = []

    def read() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    outer_expired = False
    try:
        exited = _wait_exited_unreaped(proc.pid, timeout=seconds + outer_grace)
        if not exited and not _exited_unreaped(proc.pid):
            outer_expired = True
            os.close(ctrl_w)
            ctrl_w = -1
            if not _wait_exited_unreaped(proc.pid, timeout=REAP_GRACE_SECONDS + 5.0):
                _kill_group(proc.pid)
    finally:
        if ctrl_w >= 0:
            os.close(ctrl_w)
    _kill_group(proc.pid)
    _, status, usage = os.wait4(proc.pid, 0)
    proc.returncode = os.waitstatus_to_exitcode(status)
    meta = _read_pipe_json(status_r)
    reader.join(DRAIN_SECONDS)
    timed_out = bool(meta.get("expired")) or outer_expired
    raw_rc = meta.get("returncode")
    if timed_out:
        rc = 124
    elif isinstance(raw_rc, int) and not isinstance(raw_rc, bool):
        rc = raw_rc
    else:
        wait_rc = os.waitstatus_to_exitcode(status)
        rc = wait_rc if wait_rc != 0 else 1
    complete = bool(meta.get("complete")) and not outer_expired
    cpu_seconds = round(usage.ru_utime + usage.ru_stime, 2) if complete else None
    proc.returncode = rc
    return rc, "".join(lines), timed_out, cpu_seconds


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--scope" and sys.argv[5] == "--":
        sys.exit(_scope_main(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[6:]))
    raise SystemExit(2)
