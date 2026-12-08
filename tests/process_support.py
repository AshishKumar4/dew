"""CPU worker sessions, pool reports, process-group cleanup and the local HTTP server a pool reads."""

import argparse
import contextlib
import http.server
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import TracebackType
from typing import NamedTuple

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
    assert run.returncode == 0, run.stderr[-3000:]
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
            [sys.executable, "-c", f"{prelude}\n{waits}{body}"], env=fresh_environment(**options),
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
    from dew.training.runtime import prepare_process

    prepare_process(multi_host=True if args.coordinator else multi_host)


def worker_parser(modes: Mapping[str, Callable], doc: str | None) -> argparse.ArgumentParser:
    """A worker's command line: the `modes` it runs, the file its JSON result goes to, and its place in
    the pool (`prepare_worker`). A worker adds its modes' own options."""
    parser = argparse.ArgumentParser(description=doc)
    parser.add_argument("mode", choices=sorted(modes))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--coordinator", help="host:port of the jax.distributed service")
    parser.add_argument("--processes", type=int, default=1)
    parser.add_argument("--process-id", type=int, default=0)
    parser.add_argument("--fsdp-size", type=int, default=1)
    return parser


def serve_mode(modes: Mapping[str, Callable], args) -> None:
    """In a worker: join the pool and write the mode's result as JSON to `args.out`."""
    prepare_worker(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(modes[args.mode](args)))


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


_COORDINATORS: list[socket.socket] = []
"""The ports this process reserved for a pool's coordinator (`coordinator_port`), each held while it lives."""


def coordinator_port() -> int:
    """A port for a pool's coordinator (JAX's coordination service, a gRPC server that binds with
    SO_REUSEPORT), held by a socket of this process's bound with SO_REUSEPORT too, not listening, for the
    rest of its life: the coordinator binds it beside the hold, and no other bind for a free port on the host
    is handed it meanwhile, as one released at once (`free_port`) may be: two pools on one host could take
    one port between its release and their coordinators' binds, and a coordinator see another pool's task
    connect. Row 6856's abort ("1 unexpectedly tried to connect with a different incarnation") is such a
    connection; that this race made it is not proven. Held where the coordinator binds, on every address of
    both families (`[::]`, dual-stack): a hold on 127.0.0.1 alone left the port free to another process's
    bind of it on any other address, which the coordinator's bind of `[::]` then met (EADDRINUSE, then a
    segfault; test_multiprocess's four-process topology). A host with no IPv6 holds it on every IPv4
    address."""
    try:
        held = socket.socket(socket.AF_INET6)
        held.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        address: tuple = ("::", 0)
    except OSError:
        held, address = socket.socket(), ("0.0.0.0", 0)
    held.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    held.bind(address)
    _COORDINATORS.append(held)
    return held.getsockname()[1]


def device_flags(devices: int, flags: str | None = None) -> str:
    """XLA's `flags` (this process's where none are given) with `devices` CPU devices, the one way a worker of
    the suite sets its device count: the lane's other flags kept (`lane_environment`: its memory-optimized
    schedule, which the memory cells read, and no excess precision), which a count set alone drops."""
    from lane_environment import without_flags

    count = "--xla_force_host_platform_device_count"
    given = os.environ.get("XLA_FLAGS", "") if flags is None else flags
    return f"{without_flags(given, count)} {count}={devices}".strip()


def worker_env(devices: int) -> dict[str, str]:
    """This checkout's source, `devices` CPU devices (`device_flags`) and faulthandler in each worker."""
    return {**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(REPO_ROOT / "src"),
            "PYTHONFAULTHANDLER": "1", "XLA_FLAGS": device_flags(devices)}


class Drained:
    """An owned process's merged output (`owned`), read by a thread of its own as it is written and kept,
    each line passed to `sink` too where one is given: no process's pipe fills while its owner waits on
    another, as an owner reading one rank to its end before the next would leave a rank that writes past
    a pipe's 64 KiB blocked mid-write, and its peers waiting on it for ever (row 5434: a rank's 142 KB of
    XLA warnings, its peer in a collective it never reached)."""

    def __init__(self, process: subprocess.Popen[str], sink: Callable[[str], None] | None = None):
        self.lines: list[str] = []
        self.closed = False
        """Whether its output has closed: every process holding it has ended."""
        # Its command alone, for a timeout's error: the map that holds it is weakly keyed by the process.
        self._command = process.args
        self._written = threading.Condition()
        self._reader = threading.Thread(target=self._read, args=(process, sink), daemon=True)
        self._reader.start()

    def _read(self, process: subprocess.Popen[str], sink: Callable[[str], None] | None) -> None:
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


_DRAINED: "weakref.WeakKeyDictionary[subprocess.Popen[str], Drained]" = weakref.WeakKeyDictionary()


def owned(command: Sequence[str], environment: Mapping[str, str],
          sink: Callable[[str], None] | None = None) -> subprocess.Popen[str]:
    """`command` from the checkout under `environment`, its merged output read as it comes (`drained`), as a
    group its owner holds (tools/armada/child_groups.py's `start`): its lifeline kills it as its owner dies,
    however it dies."""
    environment = dict(environment)
    if (root := environment.get("DEW_TEST_COLD_ROOT")) and not environment.get("JAX_COMPILATION_CACHE_DIR"):
        # Parent pytest owns the lifetime of this root, including a child that has to be killed.
        environment["JAX_COMPILATION_CACHE_DIR"] = tempfile.mkdtemp(dir=root, prefix="worker-")
    process = groups.start(command, cwd=REPO_ROOT, env=environment, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
    _DRAINED[process] = Drained(process, sink)
    return process


def drained(process: subprocess.Popen[str]) -> Drained:
    """The output an owned process writes (`owned`), as it is read."""
    return _DRAINED[process]


def output(process: subprocess.Popen[str], timeout: float | None = None) -> str:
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
                  environment: Mapping[str, str] | None = None) -> subprocess.Popen[str]:
    """`command` as an owned group (`owned`) on `devices` CPU devices (`worker_env`)."""
    return owned(command, {**worker_env(devices), **(environment or {})})


def spawn(mode: str, out: Path, processes: int = 1, process_id: int = 0,
          coordinator: str | None = None, devices: int | None = None, *,
          script: Path = WORKER, environment: Mapping[str, str] | None = None,
          **flags) -> subprocess.Popen[str]:
    command = [sys.executable, str(script), mode, "--out", str(out),
               "--processes", str(processes), "--process-id", str(process_id)]
    if coordinator is not None:
        command += ["--coordinator", coordinator]
    for name, value in flags.items():
        flag = "--" + name.replace("_", "-")
        if value is True:
            command.append(flag)
        elif value is not None:
            command += [flag, str(value)]
    return start_process(command, MESH_DEVICES // processes if devices is None else devices,
                         environment=environment)


def terminate(processes: Sequence[subprocess.Popen[str]]) -> None:
    """Kill every session `processes` lead, together, even where a leader already exited and left
    descendants, and return once none of them still runs (tools/armada/child_groups.py's `stop`): a pool's
    workers killed one after another's settling saw a peer gone and ended on their own (row 7678)."""
    running = groups.stop(processes, settle=120.0)
    assert not running, f"sessions {[process.pid for process in processes]} still run {running} after SIGKILL"


class ProcessGroup:
    """Own started workers, including those launched before a later start fails."""

    def __init__(self) -> None:
        self.running: list[subprocess.Popen[str]] = []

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


def worker_outputs(pool: Sequence[subprocess.Popen[str]]) -> str:
    outputs = []
    for index, process in enumerate(pool):
        outputs.append(f"--- process {index}, exit {process.returncode}\n{output(process, 60)}")
    return "\n".join(outputs)


class Stuck(pytest.fail.Exception):
    """A pool that did not `what` in time (`stuck`): its message every worker's output, and `exits` each
    worker's exit status once aborted, in the pool's order, a worker's place its rank."""

    def __init__(self, message: str, exits: tuple[int | None, ...]):
        super().__init__(message)
        self.exits = exits


def stuck(pool: Sequence[subprocess.Popen[str]], what: str) -> Stuck:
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


def report_of(process: subprocess.Popen[str], out: Path, timeout: float = 600,
              pool: Sequence[subprocess.Popen[str]] | None = None) -> dict:
    try:
        log = output(process, timeout)
    except subprocess.TimeoutExpired as late:
        raise stuck([process] if pool is None else pool, f"let {out.name} finish within {timeout}s") from late
    assert process.returncode == 0, f"{out.name} exited {process.returncode}\n{log}"
    return json.loads(out.read_text())


def run_worker(mode: str, out: Path, **flags) -> dict:
    with ProcessGroup() as pool:
        pool.running.append(spawn(mode, out, **flags))
        return report_of(pool.running[0], out)


def run_pool(mode: str | Path, directory: Path, processes: int, *, timeout: float = 600,
             start: Callable[..., subprocess.Popen[str]] = spawn, **flags) -> list[dict]:
    """Launch each rank and return reports in rank order, retaining all failure logs."""
    return run_pools((mode, directory, processes, flags), timeout=timeout, start=start)[0]


def run_pools(*pools: tuple[str | Path, Path, int, Mapping], timeout: float = 600,
              start: Callable[..., subprocess.Popen[str]] = spawn) -> list[list[dict]]:
    """Each pool `(mode, directory, processes, flags)` launched at once, each its own coordinator, and
    each one's reports in rank order (`run_pool`): runs that read nothing of one another's, as a resumed
    run and the run nobody stopped that it is compared with, take the longer one's time, not the sum."""
    with ProcessGroup() as group:
        launched = []
        for mode, directory, processes, flags in pools:
            directory.mkdir(parents=True, exist_ok=True)
            coordinator = f"127.0.0.1:{coordinator_port()}"
            outs = [directory / f"process{index}.json" for index in range(processes)]
            for index, out in enumerate(outs):
                group.running.append(start(mode, out, processes=processes, process_id=index,
                                           coordinator=coordinator, **flags))
            launched.append(outs)
        reports = iter(pool_reports(group.running, [out for outs in launched for out in outs], timeout))
        return [[next(reports) for _ in outs] for outs in launched]


def pool_reports(pool: Sequence[subprocess.Popen[str]], outs: Sequence[Path], timeout: float) -> list[dict]:
    """Each of `pool`'s workers' report, written to its place in `outs`, in their order, once all have ended
    within one deadline, `timeout` seconds from now: the first to exit non-zero fails the pool at once, with
    its output, and a pool one of whose workers still runs at the deadline is aborted for its stacks
    (`stuck`). Each worker waited for in turn under a deadline of its own let a hung later worker hold the
    pool for its own `timeout` past an earlier one's, and an early failure wait behind an earlier worker
    still running."""
    deadline = time.monotonic() + timeout
    while True:
        exits = [process.poll() for process in pool]
        failed = next((index for index, code in enumerate(exits) if code), None)
        assert failed is None, f"{outs[failed].name} exited {exits[failed]}\n{output(pool[failed], 60)}"
        if None not in exits:
            return [json.loads(out.read_text()) for out in outs]
        if time.monotonic() >= deadline:
            running = ", ".join(out.name for out, code in zip(outs, exits, strict=True) if code is None)
            raise stuck(pool, f"let {running} finish within {timeout}s")
        time.sleep(POLL_SECONDS)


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


def logged_losses(run_directory) -> list[float]:
    """The training losses a run in `run_directory` logged, in step order (its tracking's scalars,
    `LocalTracker.scalars`)."""
    from dew.training import LocalTracker

    reports = LocalTracker(Path(run_directory) / "tracking").scalars()
    return [values["train/loss"] for _, values in reports if "train/loss" in values]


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


def refusal(error: BaseException) -> dict:
    """A pool's refusal as its type states it (`dew._coordination`): its type, the agreement it was made
    at, and the process it names (the rank that failed, the one that found otherwise, how many ran out)."""
    kind = type(error).__name__
    named = {"PeerFailure": "rank", "PoolDiffers": "process", "StreamsEnded": "ended"}.get(kind)
    return {"type": kind, "phase": getattr(error, "phase", None), "named": named and getattr(error, named)}
