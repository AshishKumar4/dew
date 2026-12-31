"""CPU worker sessions, pool reports, process-group cleanup and the local HTTP server a pool reads."""

import argparse
import atexit
import contextlib
import functools
import http.server
import io
import json
import os
import queue
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import warnings
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from pathlib import Path
from types import CodeType, FrameType, TracebackType
from typing import IO, NamedTuple
from unittest import mock

import pytest
from lane_environment import MESH_DEVICES, without_deterministic_ops
from tool_support import load

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKER = Path(__file__).with_name("multiprocess_worker.py")
POLL_SECONDS = 0.05
"""How often a pool's workers are looked at for an exit (`pool_reports`)."""
groups = load("child_groups", "tools/armada")
"""The children's group ownership Dew's CI uses too."""


READ_ONLY = "--xla_gpu_experimental_autotune_cache_mode=AUTOTUNE_CACHE_MODE_READ"
"""The flag `gpu-run -n 0.5` adds beside other work on a GPU, under which no process measures."""

def keeping_picks() -> str:
    """This process's XLA flags without the cuda lane's deterministic-ops flag: a process keeps and
    measures picks only without it (`dew._cache.keeps_picks`)."""
    return without_deterministic_ops(os.environ.get("XLA_FLAGS", ""))


def fresh_environment(cache_dir=None, flags: str | None = None, source: Path = REPO_ROOT / "src",
                      platforms: str | None = None,
                      variables: Mapping[str, str] | None = None) -> dict[str, str]:
    """A fresh interpreter's environment (`fresh`, `Primed`): the package at `source` (this checkout's) and
    these tests, compiling into `cache_dir` under XLA `flags` where given, else into this process's cache
    under its flags, seeing the platforms `platforms` names where given (`JAX_PLATFORMS`), else this
    process's, and the environment `variables` set over this process's."""
    return {**os.environ, "PYTHONPATH": os.pathsep.join((str(source), str(REPO_ROOT / "tests"))),
            **({} if cache_dir is None else {"JAX_COMPILATION_CACHE_DIR": str(cache_dir)}),
            **({} if flags is None else {"XLA_FLAGS": flags}),
            **({} if platforms is None else {"JAX_PLATFORMS": platforms}), **(variables or {})}


def fresh(script: str | Path, *arguments: str, cache_dir=None, flags: str | None = None,
          source: Path = REPO_ROOT / "src", cwd: Path | None = None, platforms: str | None = None,
          variables: Mapping[str, str] | None = None):
    """`script`'s last printed JSON, run by a fresh interpreter in the environment `fresh_environment` makes
    of the rest: its text, or the file at its path, in `cwd` where given."""
    with contextlib.ExitStack() as stack:
        if cache_dir is None and os.environ.get("DEW_TEST_NO_CACHE"):
            cache_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="dew-cold-child-"))
        environment = fresh_environment(cache_dir, flags, source, platforms, variables)
        command = [str(script)] if isinstance(script, Path) else ["-c", script]
        run = subprocess.run([sys.executable, *command, *arguments], env=environment, check=False,
                             capture_output=True, text=True, cwd=cwd)
    # Whole: XLA puts the stack of the program it refused after the reason it gives.
    assert run.returncode == 0, run.stderr
    return json.loads(run.stdout.splitlines()[-1])


HANDED = "DEW_PRIMED_ARGUMENTS_{pid}"
"""Where a primed interpreter keeps the arguments its call handed it (`Primed`), under its own process id: a
process that runs itself again with other XLA flags (`dew._devices.hold_xla_flags`, `os.execve` of its own
command line, which holds no handed argument) keeps its id and finds them there, and no process it starts
reads them as its own."""


class Primed:
    """A fresh interpreter, in the environment `fresh_environment` makes of `options`, started at once: it
    runs `prelude`, then waits for its call (`call`), whose arguments become its `sys.argv` for `body`, whose
    last printed JSON the call returns. What the prelude imports runs beside whatever runs before the call,
    where `fresh` would import it after (a scenario's resumed run beside the runs it resumes, a repeated
    sampling beside the first). Its group is owned (`dew._cleanup.owned_group`): it ends, and its pipes close,
    as the interpreter closes, called or not, however the block it closes with ends."""

    def __init__(self, prelude: str, body: str, **options):
        from dew._cleanup import owned_group

        waits = ("import json as _json, os as _os, sys as _sys\n"
                 f"_handed = {HANDED!r}.format(pid=_os.getpid())\n"
                 "if _handed not in _os.environ:\n"
                 "    _os.environ[_handed] = _sys.stdin.readline()\n"
                 "_sys.argv[1:] = _json.loads(_os.environ[_handed])\n")
        self._owned = contextlib.ExitStack()
        if options.get("cache_dir") is None and os.environ.get("DEW_TEST_NO_CACHE"):
            cold = tempfile.TemporaryDirectory(prefix="dew-cold-child-")
            options["cache_dir"] = self._owned.enter_context(cold)
        self._process = self._owned.enter_context(owned_group(
            [sys.executable, "-c", f"import rare_collection\n{prelude}\nrare_collection.freeze_imports()\n"
             f"{waits}{body}"], env=fresh_environment(**options),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True))
        self._called = False

    def call(self, *arguments: str):
        """The interpreter's `body` run with `arguments` as its `sys.argv`: its last printed JSON, once it has
        exited 0. Called once."""
        assert not self._called, "a primed interpreter runs one call"
        self._called = True
        out, err = self._process.communicate(json.dumps(arguments) + "\n")
        assert self._process.returncode == 0, err[-3000:]
        return json.loads(out.splitlines()[-1])

    def __enter__(self) -> "Primed":
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 traceback: TracebackType | None) -> None:
        self._owned.__exit__(kind, error, traceback)


def prepare_worker(args, *, multi_host: bool | None = False) -> None:
    """Join a test pool through the same Open MPI detection as a launched run."""
    if args.coordinator:
        os.environ.update({
            "OMPI_MCA_orte_hnp_uri": f"0.0;tcp://{args.coordinator}",
            "OMPI_COMM_WORLD_SIZE": str(args.processes),
            "OMPI_COMM_WORLD_RANK": str(args.process_id),
            "OMPI_COMM_WORLD_LOCAL_RANK": str(args.process_id),
            "JAX_COORDINATOR_ADDRESS": args.coordinator,
        })
    from dew import _coordination
    from dew.training.runtime import prepare_process

    if getattr(args, "failure_grace", None) is not None:
        _coordination.FAILURE_GRACE_SECONDS = args.failure_grace
    prepare_process(multi_host=True if args.coordinator else multi_host)


class _WorkerParser(argparse.ArgumentParser):
    """A worker's command line, whose options a mode requires a shared pool's worker (`SERVE`) is started
    without: each run it serves states its own (`serve_runs`)."""

    def add_argument(self, *names: str, **options: object) -> argparse.Action:
        if sys.argv[1:2] == [SERVE] and options.get("required"):
            options = {**options, "required": False}
        return super().add_argument(*names, **options)


def placement_axes(sharding) -> list:
    """`sharding`'s partition spec as a worker reports it to its test in JSON: each of its dimensions' mesh
    axes, None where none splits it, else their names in order."""
    return [None if part is None else list(part) if isinstance(part, tuple) else [part]
            for part in sharding.spec]


def split_by(leaves) -> list[str]:
    """The mesh axes that split any of `leaves`, each named once, in order."""
    return sorted({name for leaf in leaves for part in placement_axes(leaf.sharding) if part
                   for name in part})


def worker_parser(modes: Mapping[str, Callable], doc: str | None) -> argparse.ArgumentParser:
    """A worker's command line: the `modes` it runs, the file its JSON result goes to, and its place in
    the pool (`prepare_worker`). A worker adds its modes' own options."""
    parser = _WorkerParser(description=doc)
    parser.add_argument("mode", choices=sorted({*modes, SERVE}))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coordinator", help="host:port of the jax.distributed service")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--process-id", type=int, default=0)
    parser.add_argument("--fsdp-size", type=int, default=1)
    parser.add_argument("--failure-grace", type=float,
                        help="seconds a published failure may go unheard before the process ends "
                             "(`dew._coordination.FAILURE_GRACE_SECONDS`)")
    _PARSERS[:] = [parser]
    return parser


_PARSERS: list[argparse.ArgumentParser] = []
"""The command line this worker process built (`worker_parser`), every option its modes add among it: what a
shared pool's worker reads each run it is asked by (`serve_runs`)."""


def serve_mode(modes: Mapping[str, Callable], args) -> None:
    """In a worker: join the pool and write the mode's result as JSON to `args.out`; or, a shared pool's
    (`SERVE`), each run asked of it in turn, read by the command line the worker built (`serve_runs`). Its
    work's milestones marked where its pool waits on them (`marking_progress`)."""
    prepare_worker(args)
    marking_progress(args.out)
    if args.mode == SERVE:
        serve_runs(modes, args, _PARSERS[0].parse_args)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(modes[args.mode](args)))


SERVE = "serve"
"""The mode of a shared pool's worker (`SharedPool`), which runs the modes asked of it (`serve_runs`)."""


def serve_runs(modes: Mapping[str, Callable], args, parse: Callable[[list[str]], argparse.Namespace]) -> None:
    """In a shared pool's worker, joined to its pool (`SharedPool`): each run asked of it, in turn, its
    request `<n>.json` in its channel (`args.out`, a directory) read as a command line `parse` reads, its
    place in the pool this worker's, under the Dew settings its test runs under (`DEW_` variables, read
    where they are used, as a forked worker's are, `reapplied`), its result written where the run says and
    `<n>.done` beside the request once it is. A run that raises ends the worker, its traceback its output."""
    place = ["--processes", str(args.processes), "--process-id", str(args.process_id),
             *([] if args.coordinator is None else ["--coordinator", args.coordinator])]
    applied: set[str] = set()
    number = 0
    while True:
        request = args.out / f"{number}.json"
        if not request.exists():
            time.sleep(POLL_SECONDS)
            continue
        asked = json.loads(request.read_text())
        for name in applied - asked["settings"].keys():
            os.environ.pop(name, None)
        os.environ.update(asked["settings"])
        applied = set(asked["settings"])
        run = parse([*asked["argv"], *place])
        print(f"--- run {number}: {run.mode}", flush=True)
        run.out.parent.mkdir(parents=True, exist_ok=True)
        run.out.write_text(json.dumps(modes[run.mode](run)))
        written = args.out / f"{number}.done.part"
        written.write_text("")
        written.rename(args.out / f"{number}.done")
        number += 1


@contextlib.contextmanager
def serving(handle):
    """A local HTTP server answering each GET with `handle(request)`, and its address."""
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            handle(self)

        def log_message(self, *arguments):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def device_flags(devices: int, flags: str | None = None) -> str:
    """XLA's `flags` (this process's where none are given) with `devices` CPU devices, the one way a worker of
    the suite sets its device count: the lane's other flags kept (`lane_environment`: its memory-optimized
    schedule, which the memory cells read, and no excess precision), which a count set alone drops."""
    from lane_environment import without_flags

    count = "--xla_force_host_platform_device_count"
    given = os.environ.get("XLA_FLAGS", "") if flags is None else flags
    return f"{without_flags(given, count)} {count}={devices}".strip()


VOTE_TIMEOUT_MS = 240_000
"""How long a worker waits on its peers' statements of what their persistent compilation caches hold before
JAX's own error names the program and vote it waited on (`jax_agree_cache_reads_between_hosts_timeout_ms`,
whose 20 minutes outlast a pool's 600 s without progress, which kills its ranks with no such word: row
16850, two ranks each waiting in a vote on `jit_step`)."""


def worker_env(devices: int) -> dict[str, str]:
    """This checkout's source, `devices` CPU devices (`device_flags`) and faulthandler in each worker, which
    reaches this host's own servers (a test's, `serving`) past any proxy its environment names: so a worker
    reading one needs no environment of its own, and runs on a shared pool (`shares`). Its cache votes wait
    `VOTE_TIMEOUT_MS`."""
    loopback = {name: ",".join(filter(None, (os.environ.get(name), "127.0.0.1")))
                for name in ("NO_PROXY", "no_proxy")}
    return {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONFAULTHANDLER": "1", "XLA_FLAGS": device_flags(devices),
            "JAX_AGREE_CACHE_READS_BETWEEN_HOSTS_TIMEOUT_MS": str(VOTE_TIMEOUT_MS), **loopback}


class Drained:
    """An owned process's merged output (`owned`), read by a thread of its own as it is written and kept,
    each line passed to `sink` too where one is given: no process's pipe fills while its owner waits on
    another, as an owner reading one rank to its end before the next would leave a rank that writes past
    a pipe's 64 KiB blocked mid-write, and its peers waiting on it for ever (row 5434: a rank's 142 KB of
    XLA warnings, its peer in a collective it never reached)."""

    def __init__(self, process: "Worker", sink: Callable[[str], None] | None = None):
        self.lines: list[str] = []
        self.closed = False
        """Whether its output has closed: every process holding it has ended."""
        # Its command alone, for a timeout's error: the map that holds it is weakly keyed by the process.
        self._command = process.args
        self._written = threading.Condition()
        self._reader = threading.Thread(target=self._read, args=(process, sink), daemon=True)
        self._reader.start()

    def _read(self, process: "Worker", sink: Callable[[str], None] | None) -> None:
        try:
            for line in process.stdout or ():
                with self._written:
                    self.lines.append(line)
                    self._written.notify_all()
                if sink is not None:
                    sink(line)
        finally:
            with self._written:
                self.closed = True
                self._written.notify_all()

    def line(self, index: int, timeout: float) -> str:
        """The `index`th line it writes, once written; a TimeoutError where none is within `timeout`, an
        EOFError where its output closes first."""
        with self._written:
            if not self._written.wait_for(lambda: len(self.lines) > index or self.closed, timeout):
                raise TimeoutError(f"no line {index} within {timeout:.0f} s")
            if len(self.lines) <= index:
                raise EOFError(f"the process ended after {len(self.lines)} lines")
            return self.lines[index]

    def text(self, timeout: float | None = None) -> str:
        """Everything it wrote, once its output has closed (every process holding it ended, a descendant
        that kept it included); `subprocess.TimeoutExpired` where it is still open after `timeout`, as
        `Popen.communicate` raises it."""
        with self._written:
            if not self._written.wait_for(lambda: self.closed, timeout):
                raise subprocess.TimeoutExpired(self._command, timeout or 0.0, "".join(self.lines))
            return "".join(self.lines)


_DRAINED: "weakref.WeakKeyDictionary[Worker, Drained]" = weakref.WeakKeyDictionary()


def owned(command: Sequence[str], environment: Mapping[str, str],
          sink: Callable[[str], None] | None = None) -> subprocess.Popen[str]:
    """`command` from the checkout under `environment`, its merged output read as it comes (`drained`), as a
    group its owner holds (tools/armada/child_groups.py's `start`): its lifeline kills it as its owner dies,
    however it dies."""
    process = groups.start(command, cwd=REPO_ROOT, env=cold(environment), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    _DRAINED[process] = Drained(process, sink)
    return process


def cold(environment: Mapping[str, str]) -> dict[str, str]:
    """`environment`, under a cold yardstick (`DEW_TEST_COLD_ROOT`) with a compilation cache directory of its
    own where it names none: a worker's, which compiles cold, as each interpreter does."""
    environment = dict(environment)
    if (root := environment.get("DEW_TEST_COLD_ROOT")) and not environment.get("JAX_COMPILATION_CACHE_DIR"):
        # Parent pytest owns the lifetime of this root, including a child that has to be killed.
        environment["JAX_COMPILATION_CACHE_DIR"] = tempfile.mkdtemp(dir=root, prefix="worker-")
    return environment


FORK_SERVER = Path(__file__).with_name("fork_server.py")
"""The interpreter a worker is forked from (`ForkServer`)."""
PRELOADED = ("jax", "numpy", "dew.training.trainer")
"""What a fork server imports before it forks a worker: what each worker of the suite's pools imports before
its first computation, 5.7 CPU-s of each one's start on the CPU lane."""
REAPPLIED = frozenset({"JAX_COMPILATION_CACHE_DIR", "TZ", "NO_PROXY", "no_proxy", "JAX_COORDINATOR_ADDRESS",
                       "PYTEST_CURRENT_TEST"})
"""The variables a forked worker's environment may hold apart from its server's, beside Dew's own
(`reapplied`): JAX's compilation cache and the time zone, which the worker reads again as it starts
(fork_server.py's `became`), and the rest, which are read where they are used (a proxy as a request opens, a
pool's coordinator as the process joins it, the test pytest runs). A worker whose environment differs from a
server's in any other variable is forked from a server of its own environment's."""


@contextlib.contextmanager
def selected_platforms(platforms: str | None) -> Iterator[None]:
    """Within the block, this process's platform selection `platforms` (None: none named), its environment's
    JAX_PLATFORMS and JAX's live `jax_platforms` alike, as a process started with it holds them: the one
    selection Dew reads (`dew._devices.platform_env`), which the environment alone, changed past JAX's
    import, no longer states. Both restored after."""
    import jax

    given, live = os.environ.get("JAX_PLATFORMS"), jax.config.jax_platforms
    if platforms is None:
        os.environ.pop("JAX_PLATFORMS", None)
    else:
        os.environ["JAX_PLATFORMS"] = platforms
    jax.config.update("jax_platforms", platforms)
    try:
        yield
    finally:
        if given is None:
            os.environ.pop("JAX_PLATFORMS", None)
        else:
            os.environ["JAX_PLATFORMS"] = given
        jax.config.update("jax_platforms", live)


def reapplied(name: str) -> bool:
    """Whether a forked worker's environment may hold variable `name` apart from its server's (`REAPPLIED`):
    one of those, or one of Dew's own, which Dew reads where it uses it (`dew._environment.read`: a test's own
    rung records, data cache and Hub answers, `lane_environment.per_test_settings`; a pool's place), but the
    policy flags `import dew` marks as its own as it imports (`dew._devices.APPLIED`, `POLICY_FLAGS`) and
    what a server CI's test cache follows reads as it starts (tools/armada/followed.py's
    `DEW_EXECUTED_CHILDREN`): unfollowed, it leaves the file whose workers it forks no key, and the file runs
    in every train."""
    return name in REAPPLIED or (name.startswith("DEW_") and not name.startswith("DEW_XLA_POLICY_")
                                 and not name.startswith("DEW_EXECUTED_"))
SERVERS = 6
"""The fork servers kept at most: each holds what it imported, which every worker it forks shares."""
READY_SECONDS = 300.0
"""How long a fork server may take to import `PRELOADED`."""
LEAVES_SECONDS = 20.0
"""How long a fork server whose channel closed may take to end, what it was importing imported, before it is
killed."""


class ForkRefused(UserWarning):
    """Workers of an environment start as fresh interpreters, their fork server refused (`forked`)."""


class Forked:
    """A worker a fork server forked for this process (`forked`), read as `subprocess.Popen` reads one: its
    pid, command line (`args`), merged output (`stdout`) and exit (`poll`, `wait`, `returncode`, -N for
    death by signal N). Its parent is its server, which keeps it unreaped, its pid and its group's id its
    own, until `poll` or `wait` reads its exit; its group is a session of its own with a lifeline
    (`dew._cleanup.adopt`), as an owned process's (`owned`)."""

    def __init__(self, server: "ForkServer", pid: int, args: list[str], stdout: IO[str]):
        self.pid, self.args, self.stdout = pid, args, stdout
        self.returncode: int | None = None
        self._server = server

    def poll(self) -> int | None:
        """Its exit code once it has ended, reaped then; None while it runs."""
        if self.returncode is None:
            code = self._server.exit_of(self.pid, 0.0)
            if code is not None:
                self._server.reap(self.pid)
                self.returncode = code
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        """Its exit code once it ends, within `timeout` seconds where given (`subprocess.TimeoutExpired`)."""
        if self.returncode is None and self._server.exit_of(self.pid, timeout) is None:
            raise subprocess.TimeoutExpired(self.args, timeout or 0.0)
        code = self.poll()
        assert code is not None
        return code


type Worker = subprocess.Popen[str] | Forked
"""A worker of the suite's: an owned process (`owned`) or a forked one (`forked`)."""


class ForkServer:
    """An interpreter that has imported `PRELOADED` in `environment`, which forks the workers asked of it, one
    running at a time (tests/fork_server.py): each starts without importing them again. Workers that run at
    once come from servers of their own and so hold hash seeds of their own, as a pool's processes do; one
    server's workers in turn share its seed. It is an owned group, its lifeline killing it as this process
    ends, its workers dying with it."""

    def __init__(self, environment: Mapping[str, str]):
        self.environment = dict(environment)
        ours, theirs = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        try:
            self.process = groups.start([sys.executable, str(FORK_SERVER), str(theirs.fileno()), *PRELOADED],
                                        cwd=REPO_ROOT, env=self.environment, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, text=True, pass_fds=(theirs.fileno(),))
        finally:
            theirs.close()
        _DRAINED[self.process] = Drained(self.process)
        self._channel = ours
        self._heard = threading.Condition()
        self._asking = threading.Lock()
        self.ready: dict | None = None
        """What the server said once it imported `PRELOADED`: whether it forks, why not where it refused."""
        self.gone = False
        """Whether its channel has closed: the server ended."""
        self.live: set[int] = set()
        """The workers it forked that are not yet reaped."""
        self.claimed = False
        """Whether a fork is being asked of it (`forked`)."""
        self.used = time.monotonic()
        self._started: list[int] = []
        self._exits: dict[int, int] = {}
        self._reaped: set[int] = set()
        threading.Thread(target=self._listen, daemon=True).start()

    def _listen(self) -> None:
        """Read what the server says until its channel closes; the workers it left running then are dead
        (their parent-death signal)."""
        while message := self._heard_from():
            said = json.loads(message)
            with self._heard:
                if "ready" in said:
                    self.ready = said
                elif "started" in said:
                    self._started.append(said["started"])
                    self.live.add(said["started"])
                elif "exited" in said:
                    self._exits[said["exited"]] = said["code"]
                elif "reaped" in said:
                    self._reaped.add(said["reaped"])
                self._heard.notify_all()
        with self._heard:
            self.gone = True
            for pid in self.live:
                self._exits.setdefault(pid, -signal.SIGKILL)
            self._heard.notify_all()

    def _heard_from(self) -> bytes:
        """The server's next message; none once its channel has closed, or failed, as the server ends."""
        with contextlib.suppress(OSError):
            return self._channel.recv(1 << 16)
        return b""

    @property
    def usable(self) -> bool:
        """Whether it forks, or may once it has imported: neither refused nor gone."""
        return not self.gone and (self.ready is None or bool(self.ready["ready"]))

    def fork(self, command: Sequence[str], environment: Mapping[str, str]) -> Forked | None:
        """`command` (an interpreter and the script it runs, with its arguments) forked in `environment`, its
        output merged on one pipe, released once its lifeline watches it; None where the server refused."""
        with self._heard:
            self._heard.wait_for(lambda: self.ready is not None or self.gone, READY_SECONDS)
            if self.ready is None or not self.ready["ready"]:
                return None
        output, written = os.pipe()
        held, release = os.pipe()
        try:
            with self._asking:
                request = {"argv": list(command[1:]), "env": dict(environment), "cwd": str(REPO_ROOT)}
                socket.send_fds(self._channel, [json.dumps(request).encode()], [written, held])
                with self._heard:
                    self._heard.wait_for(lambda: bool(self._started) or self.gone)
                    if not self._started:
                        raise OSError("the fork server ended before it forked the worker")
                    pid = self._started.pop(0)
        except BaseException:
            os.close(output)
            os.close(release)
            raise
        finally:
            os.close(written)
            os.close(held)
        # Read as Popen's text mode reads a pipe: buffered, decoded in the locale's encoding.
        process = Forked(self, pid, list(command), io.TextIOWrapper(io.BufferedReader(io.FileIO(output))))
        try:
            _DRAINED[process] = Drained(process)
            # The lifeline table `start` and `stop` keep: the module child_groups loaded by its path, under
            # the name `dew._cleanup`, as the server started (tools/armada/child_groups.py's `_cleanup`).
            sys.modules["dew._cleanup"].adopt(pid)
        except BaseException:
            os.close(release)  # unreleased, it exits
            process.wait()
            raise
        # A worker that ended before its release (its server's parent-death check) is handed on ended.
        with contextlib.suppress(BrokenPipeError):
            os.write(release, b"1")
        os.close(release)
        return process

    def exit_of(self, pid: int, timeout: float | None) -> int | None:
        """Worker `pid`'s exit code once it ends, within `timeout` seconds; None while it runs."""
        with self._heard:
            self._heard.wait_for(lambda: pid in self._exits, timeout)
            return self._exits.get(pid)

    def reap(self, pid: int) -> None:
        """Have the server reap worker `pid`, which has ended, freeing its pid: once."""
        with self._asking:
            if pid not in self.live:
                return
            with contextlib.suppress(OSError):  # a server gone reaps nothing: its workers' new parent does
                self._channel.send(json.dumps({"reap": pid}).encode())
                with self._heard:
                    self._heard.wait_for(lambda: pid in self._reaped or self.gone)
            # Its records go with it: its pid is free for the server's next child.
            with self._heard:
                self.live.discard(pid)
                self._exits.pop(pid, None)
                self._reaped.discard(pid)
            self.used = time.monotonic()

    def close(self) -> None:
        """End the server: its channel shut, which it ends at, within `LEAVES_SECONDS`, closing the record
        CI's test cache keeps of it (tools/armada/followed.py), then its group stopped."""
        self.leave()
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(LEAVES_SECONDS)
        groups.stop([self.process])
        self._channel.close()

    def leave(self) -> None:
        """Have the server end: its channel shut."""
        with contextlib.suppress(OSError):  # a channel the server already closed
            self._channel.shutdown(socket.SHUT_RDWR)


_SERVERS: list[ForkServer] = []
"""The fork servers this process started (`forked`), the least recently used first."""
_SEATS = threading.Lock()
"""`_SERVERS`' and `_REFUSED`'s, as threads ask workers at once."""
_REFUSED: list[dict[str, str]] = []
"""The environments whose fork server refused, or ended before it forked: their workers start fresh."""


def served_environment(environment: Mapping[str, str]) -> dict[str, str]:
    """The environment of the fork server a worker of `environment` is forked from (`reapplied` aside)."""
    return {name: value for name, value in environment.items() if not reapplied(name)}


def warm(environment: Mapping[str, str], count: int) -> None:
    """Start fork servers of `environment`'s (`served_environment`) until `count` of them run no worker, each
    importing as it starts, so a pool's ranks find their servers imported at once rather than one after
    another; within `SERVERS`, servers of other environments that run no worker ended to make room."""
    served = served_environment(environment)
    with _SEATS:
        if served in _REFUSED:
            return
        # A server that refused or ended holds no seat.
        for ended in [each for each in _SERVERS if not each.usable and not each.live and not each.claimed]:
            _SERVERS.remove(ended)
            ended.close()
        idle = [each for each in _SERVERS if not each.live and not each.claimed]
        needed = count - len([each for each in idle if each.environment == served and each.usable])
        # Room made by ending the least recently used servers of other environments that run no worker.
        others = sorted((each for each in idle if each.environment != served), key=lambda each: each.used)
        for ended in others[:max(len(_SERVERS) + needed - SERVERS, 0)]:
            _SERVERS.remove(ended)
            ended.close()
        _SERVERS.extend(ForkServer(served) for _ in range(min(needed, SERVERS - len(_SERVERS))))


def forked(command: Sequence[str], environment: Mapping[str, str]) -> Forked | None:
    """`command` forked from a fork server of `environment` (`ForkServer`, `reapplied` aside) where it runs a
    Python script as a fresh interpreter does, with no interpreter option before it: an idle server's, else
    a new one's, the servers past `SERVERS` that run no worker ended; None for any other command. A server
    that refuses, or ends before it forks, leaves the worker to start fresh (`owned`), which is warned
    (`ForkRefused`): a fork server's environment that opens a backend or starts a thread as it imports."""
    if len(command) < 2 or command[0] != sys.executable or not command[1].endswith(".py"):
        return None
    served = served_environment(environment)
    with _SEATS:
        if served in _REFUSED:
            warnings.warn("a worker starts fresh, its environment's fork server refused", ForkRefused,
                          stacklevel=2)
            return None
        server = next((each for each in _SERVERS if each.environment == served and each.usable
                       and not each.live and not each.claimed), None)
        if server is None:
            server = ForkServer(served)
            _SERVERS.append(server)
        server.claimed = True
        idle = [each for each in _SERVERS if not each.live and not each.claimed]
        for ended in sorted(idle, key=lambda each: each.used)[:max(len(_SERVERS) - SERVERS, 0)]:
            _SERVERS.remove(ended)
            ended.close()
    process: Forked | None = None
    reason = "did not import"
    try:
        process = server.fork(command, cold(environment))
        reason = (server.ready or {}).get("refused") or reason
    except OSError as error:
        reason = str(error)
    finally:
        # A server that refused, failed, never readied or was interrupted readying holds no seat: retired
        # while still claimed, so no other caller takes it as it readies; else released. An interruption goes
        # on.
        retired = None
        with _SEATS:
            if process is None:
                if served not in _REFUSED:
                    _REFUSED.append(served)
                if server in _SERVERS:
                    _SERVERS.remove(server)
                    retired = server
            server.claimed = False
        if retired is not None:
            retired.close()
    if process is None:
        said = "".join(drained(server.process).lines)
        warnings.warn(f"a worker starts fresh, its fork server refused: {reason}\n{said}", ForkRefused,
                      stacklevel=2)
    return process


@atexit.register
def _ended() -> None:
    """Every fork server ended with this process, together."""
    for server in _SERVERS:
        server.leave()
    for server in _SERVERS:
        server.close()


def drained(process: "Worker") -> Drained:
    """The output an owned process writes (`owned`), as it is read."""
    return _DRAINED[process]


def output(process: Worker, timeout: float | None = None) -> str:
    """An owned process's whole output once it exits and its output closes, as `Popen.communicate` reads
    it; `subprocess.TimeoutExpired` where either runs past `timeout`."""
    started = time.monotonic()
    process.wait(timeout)
    left = None if timeout is None else max(0.0, timeout - (time.monotonic() - started))
    return drained(process).text(left)


class Relayed(NamedTuple):
    """A relayed child's exit and its merged output (`relayed`)."""

    returncode: int
    output: str


def said(line: str) -> None:
    """`line` on this process's stdout at once: a rank's log, where its gang runs with -s."""
    print(line, end="", flush=True)


def relayed(command: Sequence[str], environment: Mapping[str, str], *, timeout: float,
            sink: Callable[[str], None] = said) -> Relayed:
    """`command` as an owned group (`owned`), every line it writes passed to `sink` as it comes and kept, its
    exit and output once it ends: a rank of a gang that runs with -s logs how far its child got though the
    gang's deadline kill it (row 4686: trains 670 and 671's lost gangs logged nothing of their children). One
    that runs past `timeout` is aborted for its faulthandler stacks, which pass through too, its group ended,
    and the test failed with its output's tail."""
    process = owned(command, environment, sink)
    try:
        written = output(process, timeout)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGABRT)
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(60)
        terminate([process])
        tail = drained(process).text()[-12000:]
        pytest.fail(f"{' '.join(command)} did not end within {timeout:.0f} s\n{tail}")
    return Relayed(process.returncode, written)


def start_process(command: Sequence[str], devices: int, *,
                  environment: Mapping[str, str] | None = None) -> Worker:
    """`command` on `devices` CPU devices (`worker_env`): forked from a fork server where it runs a Python
    script (`forked`), else as an owned group (`owned`)."""
    environment = {**worker_env(devices), **(environment or {})}
    return forked(command, environment) or owned(command, environment)


def spawn(mode: str, out: Path, processes: int = 1, process_id: int = 0,
          coordinator: str | None = None, devices: int | None = None, *,
          script: Path = WORKER, environment: Mapping[str, str] | None = None,
          **flags) -> Worker:
    command = [sys.executable, str(script), mode, "--out", str(out),
               "--processes", str(processes), "--process-id", str(process_id)]
    if coordinator is not None:
        command += ["--coordinator", coordinator]
    command += flag_arguments(flags)
    devices = MESH_DEVICES // processes if devices is None else devices
    if process_id == 0 and processes > 1:
        # A server for each rank, importing at once (`warm`).
        warm({**worker_env(devices), **(environment or {})}, processes)
    return start_process(command, devices, environment=environment)


@contextlib.contextmanager
def compiled_while(owner: object, name: str, apart: str | None = None) -> Iterator[list[str]]:
    """The programs XLA compiles, by name, while `owner`'s function `name` runs in this process, each call of
    it the block makes, but within its calls of `owner`'s `apart`."""
    import jax

    compiled: list[str] = []
    running = [False]
    held = getattr(owner, name)

    def listened(event: str, seconds: float, **named: object) -> None:
        if event == "/jax/core/compile/backend_compile_duration" and running[0]:
            compiled.append(str(named.get("fun_name")))

    def counting(function: Callable, counted: bool) -> Callable:
        @functools.wraps(function)
        def called(*args, **kwargs):
            before, running[0] = running[0], counted
            try:
                return function(*args, **kwargs)
            finally:
                running[0] = before
        return called

    aside = None if apart is None else (apart, getattr(owner, apart))
    if aside is not None:
        setattr(owner, aside[0], counting(aside[1], counted=False))
    jax.monitoring.register_event_duration_secs_listener(listened)
    setattr(owner, name, counting(held, counted=True))
    try:
        yield compiled
    finally:
        # A shared pool's worker runs other tests' runs after this one.
        setattr(owner, name, held)
        if aside is not None:
            setattr(owner, *aside)
        jax.monitoring.unregister_event_duration_listener(listened)


@contextlib.contextmanager
def compiled_on_this_thread() -> Iterator[list[str]]:
    """The programs XLA compiles, by name, on the thread that enters the block, while it runs: a server's
    steps' own, none of what it compiles behind them."""
    import jax

    compiled: list[str] = []
    stepping = threading.get_ident()

    def heard(event: str, seconds: float, **named: object) -> None:
        if event == "/jax/core/compile/backend_compile_duration" and threading.get_ident() == stepping:
            compiled.append(str(named.get("fun_name")))

    jax.monitoring.register_event_duration_secs_listener(heard)
    try:
        yield compiled
    finally:
        jax.monitoring.unregister_event_duration_listener(heard)


def flag_arguments(flags: Mapping[str, object]) -> list[str]:
    """`flags` as a worker's command line reads them: each its option, a true one alone, a None one none."""
    command: list[str] = []
    for name, value in flags.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            command.append(flag)
        elif value is not None:
            command += [flag, str(value)]
    return command


def terminate(processes: Sequence[Worker]) -> None:
    """Kill every session `processes` lead, together, even where a leader already exited and left
    descendants, and return once none of them still runs (tools/armada/child_groups.py's `stop`): a pool's
    workers killed one after another's settling saw a peer gone and ended on their own (row 7678)."""
    running = groups.stop(processes, settle=120.0)
    assert not running, f"sessions {[process.pid for process in processes]} still run {running} after SIGKILL"


class ProcessGroup:
    """Own started workers, including those launched before a later start fails."""

    def __init__(self) -> None:
        self.running: list[Worker] = []

    def __enter__(self) -> "ProcessGroup":
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None,
                 traceback: TracebackType | None) -> None:
        terminate(self.running)
        if error is not None:
            print(worker_outputs(self.running))
        else:
            for process in self.running:
                output(process, 60)


def worker_outputs(pool: Sequence[Worker]) -> str:
    outputs = []
    for index, process in enumerate(pool):
        outputs.append(f"--- process {index}, exit {process.returncode}\n{output(process, 60)}")
    return "\n".join(outputs)


PROGRESS_MARKED_EVERY = 1.0
"""Seconds between a worker's milestone marks at most (`marking_progress`)."""


def progress_of(out: Path) -> Path:
    """Where a worker writing to `out` (its report, or a shared pool's channel) marks its milestones."""
    return out.with_name(out.name + ".progress")


def marking_progress(out: Path) -> None:
    """In a worker: each JAX event this process records (a trace, a lowering, a compile, a cache read)
    marks `progress_of(out)`, once a `PROGRESS_MARKED_EVERY` at most: the milestones its pool's deadline
    waits on, rank by rank (`Waited`)."""
    import jax

    path, last = progress_of(out), [0.0]

    def marked(*_: object, **__: object) -> None:
        if time.monotonic() - last[0] >= PROGRESS_MARKED_EVERY:
            last[0] = time.monotonic()
            path.touch()

    jax.monitoring.register_event_listener(marked)
    jax.monitoring.register_event_duration_secs_listener(marked)


def join_pool(rank: int, processes: int, coordinator: str, output: Path, *,
              initialization_timeout: int = 30) -> None:
    """Join a multi-process CPU test pool and mark JAX progress milestones on `output` so `pool_reports`
    only aborts genuinely stalled ranks and never kills a slow working rank mid-compile."""
    if processes > 1:
        import jax

        jax.distributed.initialize(
            coordinator_address=coordinator, num_processes=processes,
            process_id=rank, local_device_ids=[0], initialization_timeout=initialization_timeout,
        )
    marking_progress(output)


class Waited:
    """A pool's ranks waited on for one request, each by a deadline of its own, `timeout` seconds from the
    request or from its own last milestone (`progress_of` its `outs`), so a rank stalled fails the pool
    within `timeout` whatever its peers or another request do, and one slow but working never does."""

    def __init__(self, outs: Sequence[Path], timeout: float):
        self.paths, self.timeout = [progress_of(out) for out in outs], timeout
        self.marked = [self._mark(path) for path in self.paths]
        self.since = [time.monotonic()] * len(self.paths)

    @staticmethod
    def _mark(path: Path) -> int | None:
        with contextlib.suppress(FileNotFoundError):
            return path.stat().st_mtime_ns
        return None

    def advanced(self, rank: int) -> None:
        """`rank` advanced past what its milestones mark (one of several runs asked of it, finished): its
        deadline from now."""
        self.since[rank] = time.monotonic()

    def stalled(self, running: Sequence[int]) -> list[int]:
        """The ranks of `running` whose deadline has passed, none of their own milestones within it."""
        now = time.monotonic()
        for rank, path in enumerate(self.paths):
            if (mark := self._mark(path)) != self.marked[rank]:
                self.marked[rank], self.since[rank] = mark, now
        return [rank for rank in running if now - self.since[rank] >= self.timeout]


class Stuck(pytest.fail.Exception):
    """A pool that did not `what` in time (`stuck`): its message every worker's output, and `exits` each
    worker's exit status once aborted, in the pool's order, a worker's place its rank."""

    def __init__(self, message: str, exits: tuple[int | None, ...]):
        super().__init__(message)
        self.exits = exits


def stuck(pool: Sequence[Worker], what: str) -> Stuck:
    """The failure of a pool that did not `what` in time, to raise: its workers aborted for their faulthandler
    stacks before their whole sessions are killed."""
    for process in pool:
        with contextlib.suppress(ProcessLookupError):
            os.kill(process.pid, signal.SIGABRT)
    deadline = time.monotonic() + 60
    for process in pool:
        with contextlib.suppress(subprocess.TimeoutExpired):
            process.wait(timeout=max(deadline - time.monotonic(), 0.0))
    terminate(pool)
    return Stuck(f"the pool did not {what}\n" + worker_outputs(pool),
                 tuple(process.returncode for process in pool))


def report_of(process: Worker, out: Path, timeout: float = 600,
              pool: Sequence[Worker] | None = None) -> dict:
    try:
        log = output(process, timeout)
    except subprocess.TimeoutExpired as late:
        raise stuck([process] if pool is None else pool, f"let {out.name} finish within {timeout}s") from late
    assert process.returncode == 0, f"{out.name} exited {process.returncode}\n{log}"
    return json.loads(out.read_text())


def run_worker(mode: str, out: Path, **flags) -> dict:
    """`mode`'s report from one worker on every device (`spawn`'s), a shared one's where it may run there
    (`shared_runs`)."""
    if shares(flags):
        return shared_runs([(mode, [out], 1, flags)], 600)[0][0]
    with ProcessGroup() as pool:
        pool.running.append(spawn(mode, out, **flags))
        return report_of(pool.running[0], out)


def run_pool(mode: str | Path, directory: Path, processes: int, *, timeout: float = 600,
             start: Callable[..., Worker] = spawn, **flags) -> list[dict]:
    """Launch each rank and return reports in rank order, retaining all failure logs."""
    return run_pools((mode, directory, processes, flags), timeout=timeout, start=start)[0]


def run_pools(*pools: tuple[str | Path, Path, int, Mapping], timeout: float = 600,
              start: Callable[..., Worker] = spawn) -> list[list[dict]]:
    """Each pool `(mode, directory, processes, flags)` launched at once, each its own coordinator, and
    each one's reports in rank order (`run_pool`): runs that read nothing of one another's, as a resumed
    run and the run nobody stopped that it is compared with. Pools of `spawn`'s workers run on shared pools
    (`shared_runs`), runs of one shape on one pool in turn, the later taking what the earlier compiled."""
    if start is spawn and all(shares(flags) for *_, flags in pools):
        return shared_runs([(mode, [directory / f"process{index}.json" for index in range(processes)],
                             processes, flags) for mode, directory, processes, flags in pools], timeout)
    with ProcessGroup() as group:
        launched = []
        for mode, directory, processes, flags in pools:
            directory.mkdir(parents=True, exist_ok=True)
            from dew._cli.launch import coordinator_port

            coordinator = f"127.0.0.1:{coordinator_port()}"
            outs = [directory / f"process{index}.json" for index in range(processes)]
            for index, out in enumerate(outs):
                group.running.append(start(mode, out, processes=processes, process_id=index,
                                           coordinator=coordinator, **flags))
            launched.append(outs)
        reports = iter(pool_reports(group.running, [out for outs in launched for out in outs], timeout))
        return [[next(reports) for _ in outs] for outs in launched]


def pool_reports(pool: Sequence[Worker], outs: Sequence[Path], timeout: float,
                 *, on_armed: Callable[[], None] | None = None) -> list[dict]:
    """Each of `pool`'s workers' report, written to its place in `outs`, in their order, once all have ended:
    the first to exit non-zero fails the pool at once, with its output, and one still running with no
    milestone of its own for `timeout` seconds (`Waited`) aborts the pool for its stacks (`stuck`), a slow
    worker still working waited on. Each worker waited for in turn under a deadline of its own let a hung
    later worker hold the pool for its own `timeout` past an earlier one's, and an early failure wait behind
    an earlier worker still running."""
    _ended(pool, outs, timeout, failing=True, on_armed=on_armed)
    return [json.loads(out.read_text()) for out in outs]


def pool_outputs(pool: Sequence[Worker], outs: Sequence[Path], timeout: float = 600) -> list[str]:
    """Each of `pool`'s workers' output once all have ended, whatever each exits with: a pool a failure
    ends, one still running with no milestone of its own for `timeout` seconds (`Waited`) aborting the pool
    for its stacks (`stuck`), as `pool_reports` waits, so a slow worker still starting or working is waited
    on and a hung one fails within `timeout` (row 19281: a fixed bound on the pool's whole run counted a
    slow runner's start against the ending it judged)."""
    _ended(pool, outs, timeout, failing=False)
    return [output(process, 60) for process in pool]


def _ended(pool: Sequence[Worker], outs: Sequence[Path], timeout: float, *, failing: bool,
           on_armed: Callable[[], None] | None = None) -> None:
    """Wait until every worker of `pool` has ended (`pool_reports`, `pool_outputs`): with `failing`, the
    first to exit non-zero failing the pool at once with its output; one still running with no milestone
    of its own (`progress_of` its place in `outs`) for `timeout` seconds aborting the pool (`stuck`)."""
    waited = Waited(outs, timeout)
    if on_armed is not None:
        on_armed()
    while True:
        exits = [process.poll() for process in pool]
        failed = next((index for index, code in enumerate(exits) if code), None) if failing else None
        assert failed is None, f"{outs[failed].name} exited {exits[failed]}\n{output(pool[failed], 60)}"
        if None not in exits:
            return
        if stalled := waited.stalled([rank for rank, code in enumerate(exits) if code is None]):
            names = ", ".join(outs[rank].name for rank in stalled)
            raise stuck(pool, f"progress: {names} marked no milestone in {timeout}s")
        time.sleep(POLL_SECONDS)


SHARED_AT_MOST = 3
"""The shared pools (`SharedPool`) kept at most, those past it that run nothing ended, the least recently
used first: each rank holds what it traced and compiled."""


class SharedPool:
    """`processes` workers of `script` on `devices` CPU devices each, in one pool (one coordinator, where
    there are several), started once and kept, each serving the runs asked of it in turn (`serve_runs`):
    a test's run on a pool of its shape and environment (`shared_pool`) takes what a run the pool ran before
    traced and compiled, in memory, as one process's runs do, and starts no interpreter and joins no pool
    (a fit's resumed run and the run it resumes, a pool's run and one process's, a test's cases and a task's
    tests). A run that fails, or does not end in time, ends its pool, every worker's output the failure's;
    the next run starts another."""

    def __init__(self, key: Hashable, script: Path, processes: int, devices: int):
        self.key, self.processes = key, processes
        self.directory = Path(tempfile.mkdtemp(prefix="dew-pool-"))
        for index in range(processes):
            (self.directory / f"rank{index}").mkdir()
        from dew._cli.launch import coordinator_port

        coordinator = None if processes == 1 else f"127.0.0.1:{coordinator_port()}"
        self.workers = [spawn(SERVE, self.directory / f"rank{index}", processes, index, coordinator, devices,
                              script=script) for index in range(processes)]
        self.asked = 0
        self.busy = False
        self.used = time.monotonic()

    def ask(self, mode: str | Path, outs: Sequence[Path], flags: Mapping[str, object]) -> int:
        """Ask each worker to run `mode` under `flags`, writing its report to its place in `outs`, under this
        process's Dew settings (`serve_runs`); the run's number."""
        number, self.asked = self.asked, self.asked + 1
        settings = {name: value for name, value in os.environ.items()
                    if name.startswith("DEW_") and reapplied(name)}
        for index, out in enumerate(outs):
            request = {"argv": [str(mode), "--out", str(out), *flag_arguments(flags)], "settings": settings}
            written = self.directory / f"rank{index}" / f"{number}.json.part"
            written.write_text(json.dumps(request))
            written.rename(written.with_name(f"{number}.json"))
        return number

    def done(self, number: int) -> bool:
        """Whether every worker has run run `number`."""
        return all(self.ran(number, index) for index in range(self.processes))

    def ran(self, number: int, index: int) -> bool:
        """Whether worker `index` has run run `number`."""
        return (self.directory / f"rank{index}" / f"{number}.done").exists()

    def close(self) -> None:
        """End its workers and its channels."""
        terminate(self.workers)
        shutil.rmtree(self.directory, ignore_errors=True)


_SHARED: list[SharedPool] = []
"""The shared pools this process keeps (`shared_pool`)."""


def shares(flags: Mapping[str, object]) -> bool:
    """Whether a run under `flags` may run on a shared pool (`SharedPool`): a worker script's (`WORKER`'s
    where it names none), in the environment its pool's workers start in (none of its own)."""
    script = flags.get("script", WORKER)
    return (isinstance(script, str | Path) and Path(script).name not in OWN_PROCESS
            and flags.get("environment") is None)


OWN_PROCESS = frozenset({"rollout_state_worker.py"})
"""The worker scripts a shared pool serves none of: each sets process-wide state its run reads (a rollout's
trainer made before its process joins the pool, for the one mode it starts in)."""


def shared_pool(script: Path, processes: int, devices: int) -> SharedPool:
    """An idle shared pool of `processes` workers on `devices` devices each, started in this environment
    (`served_environment`), a new one where none is, those past `SHARED_AT_MOST` that run nothing ended."""
    key = (script, processes, devices, frozenset(served_environment(worker_env(devices)).items()))
    pool = next((each for each in _SHARED if each.key == key and not each.busy), None)
    if pool is None:
        pool = SharedPool(key, script, processes, devices)
        _SHARED.append(pool)
        idle = sorted((each for each in _SHARED if not each.busy and each is not pool),
                      key=lambda each: each.used)
        for ended in idle[:max(len(_SHARED) - SHARED_AT_MOST, 0)]:
            _SHARED.remove(ended)
            ended.close()
    pool.busy, pool.used = True, time.monotonic()
    return pool


def shared_runs(runs: Sequence[tuple[str | Path, Sequence[Path], int, Mapping[str, object]]],
                timeout: float) -> list[list[dict]]:
    """Each run `(mode, outs, processes, flags)` on a shared pool (`shared_pool`), asked at once, runs of one
    shape on one pool in turn, and each one's reports in rank order, once all have run: a second pool of a
    shape would start its processes and trace and compile again what the first holds, where the run after
    another on its pool takes what that one compiled. A worker that exits fails its run at once, with its
    output, and a run one of whose ranks has marked no milestone of its own for `timeout` seconds
    (`Waited`) aborts its pool for its stacks (`stuck`), its peers' and the other runs' work no reprieve;
    either pool is let go, the rest kept."""
    asked: list[tuple[SharedPool, int, Sequence[Path]]] = []
    shaped: dict[tuple[Path, int, int], SharedPool] = {}
    try:
        for mode, outs, processes, flags in runs:
            devices = flags.get("devices")
            shape = (Path(str(flags.get("script", WORKER))), processes,
                     MESH_DEVICES // processes if devices is None else int(str(devices)))
            pool = shaped.get(shape) or shared_pool(*shape)
            shaped[shape] = pool
            for out in outs:
                out.parent.mkdir(parents=True, exist_ok=True)
            given = {name: value for name, value in flags.items() if name not in ("devices", "script")}
            asked.append((pool, pool.ask(mode, outs, given), outs))
        # Each pool's ranks waited on once, through every run asked of it in turn: a rank's deadline runs from
        # its last milestone or the last run it finished, so a run queued behind one that stalls is not
        # reported stalled beside it, and each pool stuck is aborted once.
        last = {pool: number for pool, number, _ in asked}
        waits = {pool: Waited([pool.directory / f"rank{index}" for index in range(pool.processes)], timeout)
                 for pool in last}
        finished = {pool: [0] * pool.processes for pool in last}
        while not all(pool.done(number) for pool, number in last.items()):
            for pool, number in last.items():
                exits = [worker.poll() for worker in pool.workers]
                failed = next((index for index, code in enumerate(exits) if code is not None), None)
                if failed is not None and not pool.done(number):
                    _let_go(pool)
                    terminate(pool.workers)
                    outs = next(outs for held, ran, outs in asked if held is pool and not pool.done(ran))
                    raise AssertionError(f"{outs[failed].name} exited {exits[failed]}\n"
                                         f"{output(pool.workers[failed], 60)}")
            stalled = []
            for pool, number in last.items():
                for rank in range(pool.processes):
                    ran = sum(pool.ran(each, rank) for held, each, _ in asked if held is pool)
                    if ran > finished[pool][rank]:
                        finished[pool][rank] = ran
                        waits[pool].advanced(rank)
                if ranks := waits[pool].stalled([rank for rank in range(pool.processes)
                                                 if not pool.ran(number, rank)]):
                    stalled.append((pool, ranks))
            if stalled:
                running = [pool for pool, number in last.items() if not pool.done(number)]
                for pool in running:
                    _let_go(pool)
                raise stuck([worker for pool in running for worker in pool.workers],
                            f"progress on its shared pool: ranks {[ranks for _, ranks in stalled]} marked no "
                            f"milestone in {timeout}s")
            time.sleep(POLL_SECONDS)
        return [[json.loads(out.read_text()) for out in outs] for _, _, outs in asked]
    finally:
        for pool in shaped.values():
            pool.busy = False


def _let_go(pool: SharedPool) -> None:
    """`pool` asked nothing again (a run on it failed)."""
    if pool in _SHARED:
        _SHARED.remove(pool)


@atexit.register
def _shared_ended() -> None:
    """Every shared pool ended with this process."""
    for pool in _SHARED:
        pool.close()


def assert_exits_cleanly(program: str) -> None:
    """`program` runs to its end in a fresh CPU interpreter over this checkout's source and exits 0;
    its output is the failure's message. A worker left running at exit aborts it in finalization."""
    done = subprocess.run([sys.executable, "-c", program], cwd=REPO_ROOT, capture_output=True, text=True,
                          timeout=300, env={**os.environ, "JAX_PLATFORMS": "cpu",
                                            "PYTHONPATH": str(REPO_ROOT / "src")})
    assert done.returncode == 0, done.stdout + done.stderr


def dew_train(directory, environment: Mapping[str, str], *arguments: str) -> None:
    """`dew train *arguments` run from `directory` in `environment`, as a user types it; it must succeed."""
    finished = subprocess.run([sys.executable, "-m", "dew._cli.main", "train", *arguments],
                              cwd=directory, env=environment, capture_output=True, text=True, timeout=900)
    assert finished.returncode == 0, f"--- stdout ---\n{finished.stdout}\n--- stderr ---\n{finished.stderr}"


def raised(done: subprocess.CompletedProcess) -> dict[str, list[str]]:
    """The errors the processes of `done` ended with, by type, each with its messages: every traceback's
    closing line (Python's `Type: message` after its frames, a chained error's cause among them), read from
    stdout and stderr with a rank's `[N] ` prefix (`dew launch`'s) taken off; none where no traceback was
    printed. A line another thread of the process wrote amid a traceback's frames, naming no error (a
    coordination agent's log of its service gone, as a pool's process 0 that ended first leaves its peers),
    is passed over, the traceback closing at the line that names one. A refusal's test reads its error here,
    where its exit status alone a crash would pass."""
    found: dict[str, list[str]] = {}
    within: set[str] = set()
    for raw in (done.stdout + "\n" + done.stderr).splitlines():
        ranked = re.match(r"^\[(\d+)\] (.*)$", raw)
        rank, line = ranked.groups() if ranked else ("", raw)
        if line == "Traceback (most recent call last):":
            within.add(rank)
        elif rank in within and line and not line.startswith(" "):
            # The traceback's closing line, past its frames: its error's type, any class's dotted name
            # (`ValueError`, `socket.gaierror`, `grpc._channel._InactiveRpcError`), and its message.
            named, _, message = line.partition(": ")
            if re.fullmatch(r"(\w+\.)*\w+", named):
                within.remove(rank)
                found.setdefault(named, []).append(message)
    return found


def running(pid: int) -> bool:
    """Whether process `pid` runs: it exists and has not ended. A zombie has ended: it waits only for its
    reaper, which for an orphan may be a child subreaper that reaps when its own job ends, as a GPU node's
    job runner does. One that ends between the open of its state and the read fails the read with ESRCH,
    and has ended too."""
    try:
        status = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return status.rsplit(")", 1)[1].split()[0] != "Z"


def grid_refusals(mesh) -> dict[str, str | None]:
    """A sampler's endpoint check's refusals of a grid ending at sigma 0: one process 0 holds alone, checked
    by it while no other enters (`alone`), then one laid across every device of `mesh`, by all (`laid`)."""
    import jax
    import numpy as np
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.diffusion import DirectPredictionTransform, FlowMatchingScheduler, Process
    from dew.sampling.solvers.common import _check_endpoint_domain

    process, points, said = Process(FlowMatchingScheduler(), DirectPredictionTransform()), np.linspace(
        0.9, 0.0, mesh.devices.size, dtype=np.float32), {}
    laid = jax.make_array_from_callback(points.shape, NamedSharding(mesh, P(tuple(mesh.axis_names))),
                                        lambda index: points[index])
    alone = jax.numpy.asarray(points) if jax.process_index() == 0 else None
    for name, grid in (("alone", alone), ("laid", laid)):
        try:
            if grid is not None:
                _check_endpoint_domain(process, grid, target=True, reason="the grid ends at sigma 0")
        except ValueError as refusal:
            said[name] = str(refusal)
    return {"alone": said.get("alone"), "laid": said.get("laid")}


def refusal(error: BaseException) -> dict:
    """A pool's refusal as its type states it (`dew._coordination`): its type, the agreement it was made
    at, and the process it names (the rank that failed, the one that found otherwise, how many ran out)."""
    kind = type(error).__name__
    named = {"PeerFailure": "rank", "PoolDiffers": "process", "StreamsEnded": "ended"}.get(kind)
    return {"type": kind, "phase": getattr(error, "phase", None), "named": named and getattr(error, named)}


SEEN_WITHIN = 60.0
"""The seconds a sweep gives the main thread to block in a wait of Dew's, or to go on (`waits_told`)."""


@contextlib.contextmanager
def waits_told[T](seen: Callable[[threading.Condition], T | None]) -> Iterator[queue.SimpleQueue[T | None]]:
    """A queue told what `seen` gives of the condition each wait of Dew's (`dew._waits`) within the block
    waits on, where it gives anything, and None as the block ends. The main thread tells it itself, in the
    call that blocks it (`select.poll`'s), so what `seen` reads there is all it ran before it blocked. A wait
    of another kind, which no interrupt wakes as Dew's, tells nothing."""
    from dew import _waits

    told: queue.SimpleQueue[T | None] = queue.SimpleQueue()
    polling = select.poll

    class Told:
        """A poll object whose blocking polls are told."""

        def __init__(self):
            self._poll = polling()
            self.register = self._poll.register

        def poll(self, timeout: float | None = None) -> list[tuple[int, int]]:
            if timeout != 0:
                for wake in _waits._WAKES[-1:]:
                    if wake._on is not None and (found := seen(wake._on)) is not None:
                        told.put(found)
            return self._poll.poll(timeout)

    with mock.patch.object(select, "poll", Told):
        try:
            yield told
        finally:
            told.put(None)


def once_waiting(act: Callable[[], object], told: queue.SimpleQueue[threading.Condition | None],
                 *past: threading.Condition) -> bool:
    """`act()`, from another thread, once the main thread blocks on a condition other than `past`, or its
    block ends without (`told`, a `waits_told` of the conditions): what a wait is for happens as it blocks,
    and never where it is skipped. Whether it did either: where neither came in time, `act` ends a wait of
    another kind, which its test fails."""
    try:
        while (on := told.get(timeout=SEEN_WITHIN)) is not None and on in past:
            pass
    except queue.Empty:
        waited = False
    else:
        waited = True
        if on is None:
            told.put(None)  # The block has ended for whatever waits on it next too.
    act()
    return waited


RESTED_AFTER = 1000
"""The events of other functions' frames in a row past which `an_interrupt_at` rests its profile: about what
resting it once costs, so a call that makes few is never slower for it and one that makes millions pays for
these alone."""


@contextlib.contextmanager
def an_interrupt_at(landing: int, *functions: Callable[..., object],
                    handler: Callable[[int, FrameType | None], None] = signal.default_int_handler,
                    from_held: bool = False, once: bool = False) -> Iterator[list[int]]:
    """A SIGINT raised at the `landing`-th event of `functions`' own frames, Python's own handler taking it,
    where Python runs a signal's handler: as a call one makes begins, as a builtin one calls begins (where
    one pending runs, `signal.signal` among them) and returns, and on each backward jump, a loop's back edge
    (`sys.monitoring`'s JUMP, raised as the jump's own). The events are counted in the list it gives, so a
    block that saw no more than `landing` ran whole. The program's handler is `handler` within the block,
    Python's own by default. With `from_held`, the events count from the first a hold keeps an interrupt at
    (`dew._interrupts.interrupts_held`), none in work a hold lets them into (`interrupts_let`), where one
    lands as it would outside any: one landing sooner is as one landing before the call (the review of the
    swept reads' fix: a read of a local tier, its scope held and the read let in, counted its first events,
    before any of its agreements, as held). `once`, each
    place in the code counts the first time the block reaches it: a block that makes its calls over and over
    is swept over what they are, not how many.

    The calls are read off a profile, which Python runs at every call of the thread: a fit swept at its reads
    ran it at each call of its traces and lowerings. It rests past `RESTED_AFTER` events of other frames,
    until the call of `functions`' frames they run in ends or one of `functions` begins within it, before
    either of which none of its events is theirs."""
    from dew._interrupts import _Interrupts

    codes = {function.__code__ for function in functions}
    calls, counting = [0], not from_held
    met: set[tuple[str, CodeType, int]] = set()
    monitoring, on, thread = sys.monitoring, sys.monitoring.events, threading.get_ident()
    others, dropped = 0, False
    # The calls the profile rests in, by their frames' identities (each its frame's until it ends), a call
    # that rests within another's last; and their codes, whose ends are watched for.
    resting: list[int] = []
    watched: set[CodeType] = set()

    def counted(event: str, code: CodeType, offset: int) -> None:
        nonlocal counting
        standing = signal.getsignal(signal.SIGINT)
        counting = counting or (isinstance(standing, _Interrupts) and standing.keeps)
        if not counting or (once and (event, code, offset) in met):
            return
        met.add((event, code, offset))
        calls[0] += 1
        if calls[0] == landing + 1:
            signal.raise_signal(signal.SIGINT)

    def interrupting(frame: FrameType, event: str, _: object) -> None:
        nonlocal others, dropped
        if event not in ("call", "c_call", "c_return"):
            return
        caller = frame.f_back if event == "call" else frame
        if caller is not None and caller.f_code in codes:
            others = 0
            try:
                counted(event, caller.f_code, caller.f_lasti)
            except BaseException:
                dropped = True  # Python runs a profile that raised no more.
                raise
            return
        others += 1
        if others >= RESTED_AFTER and event != "c_return" and frame.f_code not in codes:
            rested(frame)

    def rested(frame: FrameType) -> None:
        # The call of theirs this frame runs in, none where none of theirs is under way.
        while frame.f_back is not None and frame.f_back.f_code not in codes:
            frame = frame.f_back
        if frame.f_back is not None and id(frame) not in resting:
            resting.append(id(frame))
            if frame.f_code not in watched:
                watched.add(frame.f_code)
                monitoring.set_local_events(tool, frame.f_code, on.PY_RETURN | on.PY_YIELD)
        sys.setprofile(None)

    def woken() -> None:
        nonlocal others
        others = 0
        if not dropped and sys.getprofile() is None:
            sys.setprofile(interrupting)

    def began(code: CodeType, *_: object) -> None:
        if code in codes and threading.get_ident() == thread:
            woken()

    def ended(*_: object) -> None:
        if resting and threading.get_ident() == thread and id(sys._getframe(1)) == resting[-1]:
            resting.pop()
            woken()

    def jumped(code: CodeType, offset: int, destination: int) -> None:
        # A backward jump, where Python runs a signal's handler (`JUMP_BACKWARD`'s periodic check): raised
        # here, the interrupt is the jump's own, whatever handler its offset has.
        if destination < offset:
            counted("jump", code, offset)

    tool = next(each for each in range(6) if monitoring.get_tool(each) is None)
    monitoring.use_tool_id(tool, "an interrupt sweep")
    events = {on.JUMP: jumped, on.PY_START: began, on.PY_RESUME: began, on.PY_THROW: began,
              on.PY_RETURN: ended, on.PY_YIELD: ended, on.PY_UNWIND: ended}
    for event, called in events.items():
        monitoring.register_callback(tool, event, called)
    for code in codes:
        monitoring.set_local_events(tool, code, on.JUMP | on.PY_START | on.PY_RESUME)
    # A throw into a frame and a raise out of one are no code's own events, and each comes seldom.
    monitoring.set_events(tool, on.PY_THROW | on.PY_UNWIND)
    previous = signal.signal(signal.SIGINT, handler)
    sys.setprofile(interrupting)
    try:
        yield calls
    finally:
        sys.setprofile(None)
        monitoring.set_events(tool, 0)
        for code in codes | watched:
            monitoring.set_local_events(tool, code, 0)
        for event in events:
            monitoring.register_callback(tool, event, None)
        monitoring.free_tool_id(tool)
        signal.signal(signal.SIGINT, previous)


def interrupted_at(landing: int, functions: Sequence[Callable[..., object]], called: Callable[..., object],
                   *given, **named) -> bool:
    """`called(*given, **named)`, an interrupt landing at the `landing`-th event of `functions`' own frames
    (`an_interrupt_at`): whether it ended the call, as it does wherever it landed, and nothing else does."""
    with an_interrupt_at(landing, *functions) as calls:
        try:
            called(*given, **named)
        except KeyboardInterrupt:
            interrupted = True
        else:
            interrupted = False
    assert interrupted == (calls[0] > landing)
    return interrupted


def interrupted_wait(landing: int, functions: Sequence[Callable[..., object]], release: threading.Event,
                     waited: Callable[[threading.Condition], bool], called: Callable[..., object],
                     *given) -> bool:
    """`interrupted_at` for a call that waits, on a condition `waited` holds of, for what comes once `release`
    is set: whether the interrupt ended it. One landing before the wait blocks ends it there, `release` still
    unset. So `release` is set, from another thread, as the wait blocks where none did, which nothing else
    would end, and otherwise only once the call has ended, or once its wait is overdue (`SEEN_WITHIN`), which
    is noted first and fails: an interrupt held through the wait, raised as what it waited for came, or a
    wait Dew's wake never hears of. An uninterrupted call that goes on without waiting fails too."""
    counted: list[list[int]] = []
    blocked: list[tuple[int | None, bool]] = []

    def let_go(told: queue.SimpleQueue[int | None]) -> None:
        ends, at, overdue = time.monotonic() + SEEN_WITHIN, None, False
        try:
            # The event the wait blocked at, None where the call went on without.
            at = told.get(timeout=SEEN_WITHIN)
            ended = at is None or landing >= at
            while not ended:
                # Told again where the interrupt woke the wait and did not end it.
                ended = told.get(timeout=max(0.0, ends - time.monotonic())) is None
        except queue.Empty:
            overdue = True
        blocked.append((at, overdue))
        release.set()

    with waits_told(lambda on: counted[0][0] if waited(on) else None) as told:
        # Started before the sweep, which may be over what a thread's start waits by.
        letting = threading.Thread(target=let_go, args=(told,), daemon=True)
        letting.start()
        with an_interrupt_at(landing, *functions) as calls:
            counted.append(calls)
            try:
                called(*given)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        unreleased = not release.is_set()
    letting.join(SEEN_WITHIN)
    ((at, overdue),) = blocked
    assert not overdue, f"the wait at {landing} ended only as what it waited for came"
    assert interrupted == (calls[0] > landing)
    if at is not None and landing < at:
        assert interrupted and unreleased, f"an interrupt at {landing} did not end the wait it landed before"
    if not interrupted:
        assert at is not None and not unreleased, "the call went on without waiting"
    return interrupted
