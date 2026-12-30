"""The test tasks a train runs on GitHub (.github/workflows/train-gha.yml, mode shards), in bundles its
runners take (.github/actions/bundle; `main`). Each task (`ran`) runs inside a dedicated two-layer
per-task subreaper (`PR_SET_CHILD_SUBREAPER`) so its output streams as it runs, its leader and every
descendant — including separate-session processes launched without a `child_groups` lifeline — are killed and
reaped through `ECHILD` on exit, inner timeout, or hard outer failsafe while preserving PID-lifetime safety
(`WNOWAIT` before signaling, zero unpinned or post-reap PID signals), exact signal termination status (e.g.
`-9` for SIGKILL/OOM) is preserved, and `os.wait4` reports full subtree CPU or `None` when accounting is
incomplete (row 17701). Its output's end decides nothing: an escaped process keeping stdout open costs only
the unread tail past `DRAIN_SECONDS`, never the shard."""

import base64
import concurrent.futures
import contextlib
import ctypes
import dataclasses
import datetime
import errno
import gzip
import hashlib
import io
import json
import math
import os
import select
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

DRAIN_SECONDS = 30
"""How long a task's output is read after its subreaper ended and its tree was killed."""
REAP_GRACE_SECONDS = 10.0
"""How long a subreaper drives SIGKILL + `wait4(-1, WNOHANG)` sweeps to reap all adopted descendants through
`ECHILD`; if any descendant still cannot be reaped, CPU accounting is reported as `None` (incomplete) rather
than returning a partial number."""
_PR_SET_CHILD_SUBREAPER = 36


def _kill_group(pgid: int) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
        os.killpg(pgid, signal.SIGKILL)


def _enable_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "could not become a child subreaper")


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
    _enable_subreaper()
    my_pid = os.getpid()
    try:
        child = subprocess.Popen(command, start_new_session=True)
    except OSError as exc:
        print(f"shard_task: payload spawn failed: {exc}", file=sys.stderr, flush=True)
        _write_pipe_json(status_fd, {
            "expired": False,
            "returncode": None,
            "launch_failed": True,
            "complete": False,
        })
        return 0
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
        "launch_failed": False,
        "complete": reached_echild,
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
    _enable_subreaper()
    helper_r = helper_w = -1
    try:
        helper_r, helper_w = os.pipe()
        helper_pid = os.fork()
    except OSError as exc:
        print(f"shard_task: helper fork failed: {exc}", file=sys.stderr, flush=True)
        for fd in (helper_r, helper_w, ctrl_r):
            if fd >= 0:
                with contextlib.suppress(OSError):
                    os.close(fd)
        _write_pipe_json(status_fd, {
            "expired": False,
            "returncode": None,
            "launch_failed": True,
            "complete": False,
        })
        return 0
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
            _write_pipe_json(helper_w, {
                "expired": False,
                "returncode": None,
                "launch_failed": True,
                "complete": False,
            })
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
    launch_failed = bool(helper_meta.get("launch_failed"))
    raw_helper_rc = helper_meta.get("returncode")
    if launch_failed:
        helper_rc: int | None = None
    elif isinstance(raw_helper_rc, int) and not isinstance(raw_helper_rc, bool):
        helper_rc = raw_helper_rc
    else:
        wait_rc = os.waitstatus_to_exitcode(helper_status)
        # Missing helper status on an otherwise exit-0 helper fails closed rather than turning a launch
        # failure into exit 0; external signals (e.g. -9) are preserved verbatim even when strays remained.
        helper_rc = wait_rc if wait_rc != 0 else 1
    _write_pipe_json(status_fd, {
        "expired": bool(helper_meta.get("expired")) or outer_triggered,
        "returncode": None if outer_triggered else helper_rc,
        "launch_failed": launch_failed and not outer_triggered,
        "complete": bool(helper_meta.get("complete")) and clean_helper and strays_cleared,
    })
    return 0


class PayloadLaunchError(OSError):
    """Raised when the per-task subreaper could not spawn the payload process itself."""


def _close_fds(*fds: int) -> None:
    for fd in fds:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def ran(command: list[str], *, cwd: str, env: dict[str, str], seconds: float,
        outer_grace: float = REAP_GRACE_SECONDS + 15.0) -> tuple[int, str, bool, float | None]:
    """`command`'s exact exit code (`124` on timeout; negative `-sig` preserved for signal termination such
    as `-9` on SIGKILL/OOM), its output, whether it ran past `seconds`, and the CPU-seconds spent by the
    task and all its reaped descendants (or `None` when subtree reaping could not be confirmed complete).
    Raises `PayloadLaunchError` if the payload process itself could not be spawned."""
    lines: list[str] = []
    proc: subprocess.Popen[str] | None = None

    def read() -> None:
        assert proc is not None and proc.stdout is not None
        try:
            for line in proc.stdout:
                lines.append(line)
        finally:
            with contextlib.suppress(OSError):
                proc.stdout.close()

    reader = threading.Thread(target=read, daemon=True)
    status_r = status_w = ctrl_r = ctrl_w = -1
    try:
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
    except BaseException:
        _close_fds(status_r, status_w, ctrl_r, ctrl_w)
        raise
    reader_started = outer_expired = reaped = False
    try:
        _close_fds(status_w, ctrl_r)
        status_w = ctrl_r = -1
        reader.start()
        reader_started = True
        try:
            exited = _wait_exited_unreaped(proc.pid, timeout=seconds + outer_grace)
            if not exited and not _exited_unreaped(proc.pid):
                outer_expired = True
                _close_fds(ctrl_w)
                ctrl_w = -1
                _wait_exited_unreaped(proc.pid, timeout=REAP_GRACE_SECONDS + 5.0)
        finally:
            _close_fds(ctrl_w)
            ctrl_w = -1
        _kill_group(proc.pid)
        _, status, usage = os.wait4(proc.pid, 0)
        reaped = True
        proc.returncode = os.waitstatus_to_exitcode(status)
        meta = _read_pipe_json(status_r)
        status_r = -1
    except BaseException:
        _close_fds(status_w, ctrl_r, ctrl_w)
        ctrl_w = -1
        if not reaped:
            # Closing `ctrl_w` signals EOF on `ctrl_r` so the outer subreaper scope kills and reaps
            # separate-session helper/payload descendants before we force-kill the scope itself.
            with contextlib.suppress(OSError):
                _wait_exited_unreaped(proc.pid, timeout=REAP_GRACE_SECONDS + 5.0)
            _kill_group(proc.pid)
            with contextlib.suppress(ChildProcessError, ProcessLookupError, OSError):
                os.wait4(proc.pid, 0)
        _close_fds(status_r)
        if not reader_started and proc.stdout is not None:
            with contextlib.suppress(OSError):
                proc.stdout.close()
        raise
    finally:
        if reader.is_alive():
            reader.join(DRAIN_SECONDS)
    output = "".join(lines)
    if bool(meta.get("launch_failed")) and not outer_expired:
        raise PayloadLaunchError(output.strip() or f"failed to spawn {command[0]!r}")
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
    return rc, output, timed_out, cpu_seconds


MAX_TASK_ARTIFACT_BYTES = 10 * 1024 * 1024
MAX_SHARD_ARTIFACT_BYTES = 50 * 1024 * 1024
MAX_TASK_ARTIFACT_FILES = 256
MAX_SHARD_ARTIFACT_FILES = 2048


def _collect_task_artifacts(
    task_art: Path,
    *,
    shard_artifact_bytes: int,
    shard_artifact_files: int,
) -> tuple[list[tuple[str, bytes]], bool, int]:
    """Scan `task_art` incrementally under per-task and per-shard caps, rejecting symlinks and
    oversized trees so bounded evidence never exhausts runner memory."""
    pending_files: list[tuple[str, bytes]] = []
    task_bytes = 0
    artifact_ok = True
    file_limit = min(MAX_TASK_ARTIFACT_FILES, MAX_SHARD_ARTIFACT_FILES - shard_artifact_files)
    entry_limit = max(0, MAX_TASK_ARTIFACT_FILES * 2)
    scanned_entries = 0
    stack = [task_art]
    while stack and artifact_ok:
        cur_dir = stack.pop()
        try:
            with os.scandir(cur_dir) as it:
                for entry in it:
                    scanned_entries += 1
                    if scanned_entries > entry_limit or entry.is_symlink():
                        artifact_ok = False
                        break
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(Path(entry.path))
                        continue
                    if not entry.is_file(follow_symlinks=False):
                        continue
                    if len(pending_files) >= file_limit:
                        artifact_ok = False
                        break
                    path = Path(entry.path)
                    rel = path.relative_to(task_art).as_posix()
                    if not rel or rel.startswith("/") or ".." in Path(rel).parts:
                        artifact_ok = False
                        break
                    remaining = min(
                        MAX_TASK_ARTIFACT_BYTES - task_bytes,
                        MAX_SHARD_ARTIFACT_BYTES - shard_artifact_bytes - task_bytes,
                    )
                    try:
                        st_size = entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        artifact_ok = False
                        break
                    if st_size > remaining:
                        artifact_ok = False
                        break
                    try:
                        with path.open("rb") as fh:
                            raw = fh.read(remaining + 1)
                    except OSError:
                        artifact_ok = False
                        break
                    if len(raw) > remaining:
                        artifact_ok = False
                        break
                    task_bytes += len(raw)
                    pending_files.append((rel, raw))
        except OSError:
            artifact_ok = False
            break
    if not artifact_ok:
        return [], False, 0
    pending_files.sort(key=lambda item: item[0])
    return pending_files, True, task_bytes


@dataclasses.dataclass(frozen=True)
class _TaskOutcome:
    """Single typed outcome of one shard task: either a completed exit code or a `lost_reason`."""

    out_file: Path
    task_art: Path
    elapsed: float
    output: str
    exit_code: int | None = None
    timed_out: bool = False
    cpu_seconds: float | None = None
    lost_reason: str | None = None


def _run_one_shard_task(
    task: Mapping[str, Any],
    *,
    base_repo: Path,
    input_sha: str,
    mainline: str,
    runner_tmp: Path,
    base_env: Mapping[str, str],
    venv_links: Mapping[str, Path],
    fetched_src: Path,
    base_src_caches: Sequence[Path],
    worktrees: threading.Lock,
    task_seconds: float,
) -> _TaskOutcome:
    """Execute one shard task inside an isolated detached worktree, converting any setup/spawn
    exception once into a `_TaskOutcome(lost_reason=...)` while always removing its worktree."""
    idx = int(task["idx"])
    task_root = runner_tmp / f"task-{idx}"
    task_tmp = task_root / "tmp"
    task_art = task_root / "artifacts"
    task_tree = task_root / "dew"
    out_file = task_root / "verdict.json"
    t0 = time.monotonic()
    try:
        task_tmp.mkdir(parents=True, exist_ok=True)
        task_art.mkdir(parents=True, exist_ok=True)
        env = {
            **base_env,
            "JAX_PLATFORMS": "cpu",
            "PYTHONFAULTHANDLER": "1",
            "DEW_TEST_CACHE": "off",
            "DEW_MAINLINE": str(task.get("main") or mainline),
            "TMPDIR": str(task_tmp),
            "ARMADA_ARTIFACTS": str(task_art),
            # What its green rows ran on, for a task on the fleet to record them by (run_keys.py's `left_ran`):
            # with no record of a runner's green, the next train ran the row again, none of its inputs changed.
            "DEW_RAN": str(task_art / "ran"),
        }
        cmd = [
            "python3",
            "tools/armada/ci.py",
            "task",
            f"--python={task['python']}",
            f"--tests={task['tests']}",
            f"--split={task.get('split') or ''}",
            f"--out={out_file}",
            "--cache=off",
            f"--census={task.get('census') or ''}",
            f"--main={task.get('main') or mainline}",
        ]
        # Its files are written outside the lock: 2 s a tree on a slow disk, which the others waited in turn.
        with worktrees:
            subprocess.run(["git", "-C", str(base_repo), "worktree", "add", "-q", "--detach", "--no-checkout",
                            str(task_tree), input_sha], check=True)
        subprocess.run(["git", "-C", str(task_tree), "reset", "-q", "--hard"], check=True)
        for name, target in venv_links.items():
            link_path = task_tree / name
            if not os.path.lexists(link_path):
                os.symlink(target, link_path)
        if fetched_src.exists():
            fetched_dst = task_tree / "tests" / "fixtures" / "fetched"
            fetched_dst.parent.mkdir(parents=True, exist_ok=True)
            if not os.path.lexists(fetched_dst):
                os.symlink(fetched_src, fetched_dst)
        for cache_dir in base_src_caches:
            if cache_dir.is_dir():
                rel_cache = cache_dir.relative_to(base_repo)
                shutil.copytree(cache_dir, task_tree / rel_cache, copy_function=os.link, dirs_exist_ok=True)
        rc, output, timed_out, cpu_seconds = ran(cmd, cwd=str(task_tree), env=env, seconds=task_seconds)
        return _TaskOutcome(
            out_file=out_file,
            task_art=task_art,
            elapsed=round(time.monotonic() - t0, 2),
            output=output,
            exit_code=rc,
            timed_out=timed_out,
            cpu_seconds=cpu_seconds,
        )
    except Exception as exc:
        reason = f"shard task setup/launch failed: {exc!r}"
        return _TaskOutcome(
            out_file=out_file,
            task_art=task_art,
            elapsed=round(time.monotonic() - t0, 2),
            output=reason,
            lost_reason=reason,
        )
    finally:
        with worktrees:
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["git", "-C", str(base_repo), "worktree", "remove", "--force", str(task_tree)],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            shutil.rmtree(task_tree, ignore_errors=True)
            with contextlib.suppress(OSError, subprocess.SubprocessError):
                subprocess.run(
                    ["git", "-C", str(base_repo), "worktree", "prune"],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )


def _flush_shard_verdicts(out_dir: Path, shard_id: int, tasks_out: Mapping[str, dict[str, Any]]) -> None:
    """Atomically persist all completed verdicts in `tasks_out` so an interrupted step or later sibling
    failure never loses finished tasks."""
    part = out_dir / f"shard-{shard_id}.json.part"
    part.write_text(json.dumps(tasks_out, indent=1) + "\n")
    part.replace(out_dir / f"shard-{shard_id}.json")


def _lost_verdict(
    *, shard_id: int, task: Mapping[str, Any], cpu_class: str, elapsed: float, reason: str
) -> dict[str, Any]:
    idx = int(task["idx"])
    tail = "\n".join(reason.splitlines()[-120:])
    print(f"=== shard {shard_id} idx={idx} {task['name']} LOST ({elapsed:.1f} s)", flush=True)
    if tail:
        print(tail, flush=True)
    return {
        "exit": None,
        "lost": True,
        "seconds": elapsed,
        "tail": tail,
        "cpu_class": cpu_class,
        "rows": None,
        "artifacts": [],
        "artifact_files": {},
        "artifacts_complete": False,
        "timed_out": False,
        "oom_killed": False,
        "cpu_seconds": None,
    }


def _record_shard_task_outcome(
    *,
    shard_id: int,
    task: Mapping[str, Any],
    outcome: _TaskOutcome,
    cpu_class: str,
    out_dir: Path,
    shard_artifact_bytes: int,
    shard_artifact_files: int,
) -> tuple[dict[str, Any], int, int]:
    """Assemble one task's durable verdict dict and atomically publish its closed bounded archive
    (`shard-<shard>-task-<idx>-artifacts.tar.gz`) BEFORE the caller flushes `shard-<shard>.json`."""
    idx = int(task["idx"])
    if outcome.lost_reason is not None:
        return (
            _lost_verdict(
                shard_id=shard_id,
                task=task,
                cpu_class=cpu_class,
                elapsed=outcome.elapsed,
                reason=outcome.output or outcome.lost_reason,
            ),
            shard_artifact_bytes,
            shard_artifact_files,
        )
    tail = "\n".join(outcome.output.splitlines()[-120:])
    rows_obj = None
    if outcome.out_file.is_file():
        try:
            rows_obj = json.loads(outcome.out_file.read_text())
        except (OSError, ValueError):
            rows_obj = None
    pending_files, artifact_ok, task_bytes = (
        _collect_task_artifacts(
            outcome.task_art,
            shard_artifact_bytes=shard_artifact_bytes,
            shard_artifact_files=shard_artifact_files,
        )
        if outcome.task_art.is_dir()
        else ([], True, 0)
    )
    artifact_files: dict[str, dict[str, Any]] = {}
    if artifact_ok and pending_files:
        tar_path = out_dir / f"shard-{shard_id}-task-{idx}-artifacts.tar.gz"
        tar_part = out_dir / f"shard-{shard_id}-task-{idx}-artifacts.tar.gz.part"
        try:
            with tarfile.open(tar_part, "w:gz") as task_tar:
                for rel, raw in pending_files:
                    info = tarfile.TarInfo(name=f"task-{idx}/{rel}")
                    info.size = len(raw)
                    info.mode = 0o644
                    task_tar.addfile(info, io.BytesIO(raw))
                    artifact_files[rel] = {"size": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
            tar_part.replace(tar_path)
        except BaseException:
            tar_part.unlink(missing_ok=True)
            raise
        shard_artifact_bytes += task_bytes
        shard_artifact_files += len(pending_files)
    rc = outcome.exit_code
    print(f"=== shard {shard_id} idx={idx} {task['name']} exit={rc} ({outcome.elapsed:.1f} s)", flush=True)
    if rc != 0 and tail:
        print(tail, flush=True)
    return (
        {
            "exit": rc,
            "seconds": outcome.elapsed,
            "tail": tail,
            "cpu_class": cpu_class,
            "rows": rows_obj,
            "artifacts": sorted(artifact_files),
            "artifact_files": artifact_files,
            "artifacts_complete": artifact_ok,
            "timed_out": outcome.timed_out,
            "oom_killed": rc in (137, -9),
            "cpu_seconds": outcome.cpu_seconds,
        },
        shard_artifact_bytes,
        shard_artifact_files,
    )


def run_shard(
    *,
    base_repo: Path,
    input_sha: str,
    shard_id: int,
    tasks: Sequence[Mapping[str, Any]],
    mainline: str,
    runner_tmp: Path,
    workers: int,
    cpu_class: str,
    base_env: Mapping[str, str],
    task_seconds: float = 1200.0,
) -> dict[str, dict[str, Any]]:
    """Run every task of one bundle in its own isolated detached worktree, atomically committing each
    completed task's closed artifact archive BEFORE flushing its verdict (`as_completed`) so an
    interrupted step or sibling failure never leaves an unreadable archive or loses finished siblings."""
    out_dir = runner_tmp / f"bundle-{shard_id}"
    out_dir.mkdir(parents=True, exist_ok=True)
    venv_links = {p.name: p.resolve(strict=True) for p in base_repo.glob(".venv*")}
    fetched_src = base_repo / "tests" / "fixtures" / "fetched"
    base_src_caches = sorted((base_repo / "src").rglob("__pycache__")) if (base_repo / "src").is_dir() else []
    worktrees = threading.Lock()

    tasks_out: dict[str, dict[str, Any]] = {}
    shard_artifact_bytes = 0
    shard_artifact_files = 0
    with concurrent.futures.ThreadPoolExecutor(max(1, workers)) as pool:
        future_to_task = {
            pool.submit(
                _run_one_shard_task,
                task,
                base_repo=base_repo,
                input_sha=input_sha,
                mainline=mainline,
                runner_tmp=runner_tmp,
                base_env=base_env,
                venv_links=venv_links,
                fetched_src=fetched_src,
                base_src_caches=base_src_caches,
                worktrees=worktrees,
                task_seconds=task_seconds,
            ): task
            for task in tasks
        }
        for future in concurrent.futures.as_completed(future_to_task):
            task = future_to_task[future]
            try:
                outcome = future.result()
                entry, shard_artifact_bytes, shard_artifact_files = _record_shard_task_outcome(
                    shard_id=shard_id,
                    task=task,
                    outcome=outcome,
                    cpu_class=cpu_class,
                    out_dir=out_dir,
                    shard_artifact_bytes=shard_artifact_bytes,
                    shard_artifact_files=shard_artifact_files,
                )
            except Exception as exc:
                entry = _lost_verdict(
                    shard_id=shard_id,
                    task=task,
                    cpu_class=cpu_class,
                    elapsed=0.0,
                    reason=f"shard task recording failed: {exc!r}",
                )
            tasks_out[str(int(task["idx"]))] = entry
            _flush_shard_verdicts(out_dir, shard_id, tasks_out)

    if not tasks_out:
        _flush_shard_verdicts(out_dir, shard_id, tasks_out)
    return tasks_out


def payload() -> dict[str, Any]:
    """The bundles the land queue gave this run, longest first (dewops/trainci/gha_shards.py's
    `encode_shards_payload`): each its tasks and the `seconds` it is planned to take a runner; and the time
    they `ends` by."""
    return json.loads(gzip.decompress(base64.b64decode(os.environ["INPUT_SHARDS_JSON"])))


def listed(what: str, jq: str, *request: str) -> list[list[str]] | None:
    """The rows `jq` makes of GitHub's answer to `request`, which lists `what`; None where it does not answer,
    which is said."""
    answer = subprocess.run(["gh", "api", *request, "--jq", f"{jq}|@tsv"], capture_output=True, text=True,
                            check=False)
    if answer.returncode:
        print(f"::warning::{what} could not be listed: {answer.stderr.strip()}", file=sys.stderr)
        return None
    return [line.split("\t") for line in answer.stdout.splitlines()]


def this_run() -> str:
    """Where GitHub answers of the run this runner is of."""
    return f"repos/{os.environ['GITHUB_REPOSITORY']}/actions/runs/{os.environ['GITHUB_RUN_ID']}"


def uploaded(prefix: str, *, name: str = "") -> list[tuple[str, int, int]] | None:
    """The artifacts this run holds so far whose name starts with `prefix`, or those of one `name`: each when
    it was made, its id and the number its name ends with, first the one made first; None where GitHub does not
    answer, which is said."""
    rows = listed("the bundles taken", ".artifacts[]|[.created_at,.id,.name]", "--paginate",
                  f"{this_run()}/artifacts?per_page=100{name and f'&name={name}'}")
    return None if rows is None else sorted((made, int(number), int(each.removeprefix(prefix)))
                                            for made, number, each in rows if each.startswith(prefix))


RELEASES = "repos/AshishKumar4/jax/actions"
"""Where GitHub answers of Dew's JAX fork, whose releases (build-plugin.yml) build on runners of the same
account's, which gives no more than 40 at once to all it runs."""


def release_waits() -> bool:
    """Whether a job of a JAX release waits for a runner (`RELEASES`), as far as GitHub answers."""
    begun = listed("the JAX releases", '.workflow_runs[]|select(.status!="completed")|[.id]',
                   f"{RELEASES}/workflows/build-plugin.yml/runs?per_page=10")
    return any(listed("a JAX release's jobs", '.jobs[]|select(.status=="queued")|[.id]',
                      f"{RELEASES}/runs/{run}/jobs?per_page=100") for [run] in begun or ())


def moment(said: str) -> float:
    """The time GitHub `said`, in seconds since the epoch."""
    return datetime.datetime.fromisoformat(said).timestamp()


TURNS = """.jobs[]|select(.status=="in_progress")
|[.steps[]|select(.name|endswith("/actions/bundle"))] as $turns
|[.name,.started_at,($turns|length),($turns|any(.status=="in_progress"))
,([$turns[]|select(.started_at)|.started_at]|join(" "))]"""
"""Of each runner at work: its name, when its job started, how many turns at a bundle that has (the steps of
.github/actions/bundle), whether one is under way, and when each that it has come to began."""


def left_to_owners(given: Mapping[str, Any], runners: int, claims: Mapping[int, float]) -> set[int]:
    """The bundles that the runner each was cut for is at work to take and to end in time, by the plan's
    seconds and as far as it has come by its own turns (`TURNS`): one that has begun none is starting, though
    another took a bundle of its own. What it is at is read off when its turns began, as it `pick`ed by then,
    and `claims`, when each bundle was first claimed: one claimed before its turn was another's, which costs
    it that turn and no time. Its turns that are left, the train's time and its job's own (`JOB_MINUTES`)
    bound the rest."""
    now, ends, job = time.time(), given.get("ends", math.inf), os.environ["GITHUB_JOB"]
    seconds = {bundle["id"]: bundle.get("seconds", 0) for bundle in given["shards"]}
    working = {name: rest for name, *rest in listed("this run's runners", TURNS,
                                                    f"{this_run()}/jobs?per_page=100") or ()}
    left: set[int] = set()
    for owner in range(runners):
        begun, turns, running, came = working.get(f"{job} ({owner})", ("", "0", "false", ""))
        starts = [moment(start) for start in came.split()]
        if not starts:
            continue
        own, asked = [each for each in seconds if each % runners == owner], list[int]()
        for start in starts:
            asked += [each for each in own if each not in asked and start + seconds[each] <= ends][:1]
        free, more = now, int(turns) - len(starts)
        if running == "true" and len(asked) == len(starts) and claims.get(asked[-1], math.inf) >= starts[-1]:
            free = max(now, starts[-1] + seconds[asked[-1]])
        for each in own:
            if each in asked or not more or free + seconds[each] > ends:
                continue
            more -= 1
            if each not in claims:
                free += seconds[each]
                if free <= moment(begun) + 60 * float(os.environ["JOB_MINUTES"]):
                    left.add(each)
    return left


def pick(runner: int, asked: list[int], taken: Callable[[], Mapping[int, float]]) -> int | None:
    """The bundle runner `runner` asks for next, of those it has not `asked` for that end in time if begun
    now, the longest first; None where there is none. First those cut for it, every `runners`th, which
    others ask for only once their own are done: runners that start together ask for different ones, and
    only one that is to run another's asks GitHub which are `taken`, and when each was: its token answers a
    repository 1,000 requests an hour. While a JAX release waits for a runner (`release_waits`) it leaves to
    another what that one is at work to end in time (`left_to_owners`), and its own machine to the release."""
    given = payload()
    left = [bundle["id"] for bundle in given["shards"] if bundle["id"] not in asked
            and time.time() + bundle.get("seconds", 0) <= given.get("ends", math.inf)]
    runners = given.get("runners") or len(given["shards"])
    if own := [bundle for bundle in left if bundle % runners == runner]:
        return own[0]
    claims = taken() if left else {}
    left = [bundle for bundle in left if bundle not in claims]
    if left and release_waits():
        owned = left_to_owners(given, runners, claims)
        left = [bundle for bundle in left if bundle not in owned]
    return left[runner % len(left)] if left else None


def main(argv: Sequence[str]) -> None:
    """One step of a runner (.github/actions/bundle): the `pythons` the bundles need, the bundle it is to
    `pick`, whether its `claim` on one, the artifact of that id, was the first, or its `run`. `asked.json`
    keeps those it asked for, got or not, or None once none was left, which no later step finds otherwise."""
    temp = Path(os.environ["RUNNER_TEMP"])
    state = temp / "asked.json"
    match argv:
        case ["pythons"]:
            given = payload()
            runners = given.get("runners") or len(given["shards"])
            asked = json.loads(os.environ["INPUT_RUNNERS"])
            if asked != [*range(runners)]:
                # Fewer would run the bundles late, or never, and say nothing of it.
                raise SystemExit(f"the bundles were cut for runners 0 to {runners - 1}; this run has {asked}")
            tasks = [task for bundle in given["shards"] for task in bundle["tasks"]]
            print(*sorted({str(task["python"]) for task in tasks}))
        case ["pick", runner, prefix]:
            asked = json.loads(state.read_text()) if state.is_file() else []
            # Of two claims on one, the first made is its runner's (`claim`).
            bundle = None if asked is None else pick(int(runner), asked, lambda: {
                number: moment(made) for made, _, number in reversed(uploaded(prefix) or [])})
            state.write_text(json.dumps(None if bundle is None else [*asked, bundle]))
            print(f"bundle={'' if bundle is None else bundle}")
        case ["claim", prefix, number, claim]:
            # Where GitHub does not say, the bundle is run: run twice it costs a runner its time, and run by
            # none the train.
            claims = uploaded(prefix, name=prefix + number) if claim else []
            first = bool(claim) and (not claims or claims[0][1] == int(claim))
            print(f"first={str(first).lower()}")
            if not first:
                print(f"{prefix}{number}: another runner has it" if claim else
                      f"::warning::{prefix}{number} could not be uploaded: another's to take, or the fleet's",
                      file=sys.stderr)
        case ["run", number, cpu_class]:
            given = payload()
            [bundle] = [each for each in given["shards"] if each["id"] == int(number)]
            run_shard(base_repo=Path.cwd().resolve(), input_sha=os.environ["INPUT_SHA"],
                      shard_id=bundle["id"], tasks=bundle["tasks"], mainline=str(given.get("mainline") or ""),
                      runner_tmp=temp, workers=int(os.environ["DEW_SHARD_WORKERS"]), cpu_class=cpu_class,
                      base_env=os.environ)
        case _:
            raise SystemExit(2)


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--scope" and sys.argv[5] == "--":
        sys.exit(_scope_main(float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[6:]))
    main(sys.argv[1:])
