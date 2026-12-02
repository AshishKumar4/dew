"""Run untrusted programs and tool sessions in bounded Linux subprocesses.

`SubprocessEnvironment` is an episode environment whose worker runs under
the caller's OS permissions with bounded CPU, memory, time and IO. It has no
filesystem or network isolation, so hostile code needs an outer boundary.
Dew never selects or executes it by default.

A `Program` holds the files to write into a fresh temporary directory, an
argv to run there without a shell, and the text to feed to its stdin. A
runner executes one program under `SandboxLimits` and reports an
`Outcome`: how it ended, its exit code, its capped output and the seconds
it took. `SandboxFleet` runs programs on `workers` threads at once, each
program in its own process, and a verifiable reward uses it to score
completions.

Dew has two runners. `ProcessRunner` starts the program through the same
launcher as `SubprocessEnvironment`. The program gets RLIMIT_CPU and
RLIMIT_AS, no core dumps, its own session, SIGKILL on parent death and a
minimal environment, and its process group is killed at the wall deadline.
It keeps the caller's user, filesystem and network, so a program can read
and reach whatever you can. `ContainerRunner` runs the program in a fresh
Docker or Podman container with no network, a read-only root, the job
directory mounted read-only, no capabilities, an unprivileged user, and
limits on memory, CPU, process count and CPU time. Use it for hostile code.

A program that fails returns an `Outcome`, and the reward decides what a
timeout or a crash is worth. A runner raises only when it cannot start a
program at all: an `OSError` when the process cannot start, and an
`InfrastructureError` when a container runtime starts no container or
stalls removing one. A session source retries either as an infrastructure
failure.

`MathReward` is a verifiable reward that runs no program. It reads the
completion's final answer and compares it with the record's reference as an
exact rational number.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import selectors
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from collections.abc import Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import Enum
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType
from typing import Protocol

from dew import _cgroups, _cleanup
from dew._cleanup import exit_code, groups_ended, owned_group
from dew._files import inside
from dew._records import JSON, finite
from dew.data.prompts import PromptRecord
from dew.inference.rollouts import Draw, InfrastructureError
from dew.objectives.rl.episodes import Environment, EpisodeId, EpisodeStatus, Observation
from dew.objectives.rl.records import messages


@dataclass(frozen=True)
class SandboxLimits:
    """Limits for one worker: RLIMIT_CPU and RLIMIT_AS, plus session and IO limits the parent enforces.

    `cpu_seconds` and `memory_bytes` set RLIMIT_CPU and RLIMIT_AS.
    `wall_seconds` is the wall-clock deadline. `message_bytes` caps one JSON
    message to or from a `SubprocessEnvironment` worker, and a program's
    stdout and stderr together.

    Forked children inherit the resource limits, which apply to each process
    separately; they are not a cgroup limit on the group's total. Killing
    the process group cleans up the descendants that stay in that group.
    """

    wall_seconds: float = 30.
    cpu_seconds: int = 10
    memory_bytes: int = 256 * 1024 ** 2
    message_bytes: int = 1024 ** 2

    def __post_init__(self) -> None:
        if not math.isfinite(self.wall_seconds) or self.wall_seconds <= 0:
            raise ValueError("sandbox wall_seconds must be finite and positive")
        for name in ("cpu_seconds", "memory_bytes", "message_bytes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"sandbox {name} must be a positive integer")


def _observation(value: object) -> Observation:
    """Read one decoded JSON response as an `Observation`."""
    if not isinstance(value, Mapping):
        raise ValueError("sandbox response must be an observation object")
    context, status, detail = value.get("context"), value.get("status"), value.get("detail", "")
    reward = value.get("reward")
    if not isinstance(context, list) or not isinstance(status, str) or not isinstance(detail, str):
        raise ValueError("sandbox observation needs context ids, a status name and string detail")
    try:
        state = EpisodeStatus[status.upper()]
    except KeyError:
        raise ValueError(f"unknown sandbox observation status {status!r}") from None
    compacted, request = value.get("compacted", False), value.get("request")
    if not isinstance(compacted, bool) or not (request is None or isinstance(request, Mapping)):
        raise ValueError("sandbox observation's compacted is a boolean and its request an object or null")
    return Observation(tuple(context), state, detail, None if reward is None else finite(reward, "reward"),
                       messages(value.get("messages", []), "messages"), compacted, request)


def launched(command: tuple[str, ...], limits: SandboxLimits,
             directory: str) -> contextlib.AbstractContextManager[subprocess.Popen[bytes]]:
    """`command` started in `directory` under `limits`, in its own session, with piped streams, whose
    process group ends and whose streams close with the block, however it ends, and outlives no owner, a
    killed one's too (`owned_group`: its lifeline ends the group, what the worker forked among it, where a
    parent-death signal, which a fork clears, ended the worker alone, row 12172, and fired as the thread that
    started it ended, the models review).

    The launcher applies RLIMIT_CPU, RLIMIT_AS and no core dumps, then execs the command with a minimal
    environment, which carries a measured parent's coverage startup alone. Refused on Windows before
    anything starts: Windows enforces neither those limits nor a process group the sandbox owns, and a
    sandboxed command never runs unbounded.
    """
    if sys.platform == "win32":
        raise NotImplementedError(
            "the RL sandbox runs on POSIX alone: its command's CPU time and memory are bounded by "
            "RLIMIT_CPU and RLIMIT_AS before exec, and its processes ended as a group the sandbox owns, "
            "neither of which Windows enforces")
    launcher = str(Path(__file__).with_name("_sandbox_exec.py"))
    # A measured parent's coverage startup passes on (`_sandbox_exec.saved_coverage`); nothing else does.
    traced = {name: os.environ[name] for name in ("COVERAGE_PROCESS_CONFIG", "COVERAGE_PROCESS_START")
              if name in os.environ}
    return owned_group(
        [sys.executable, "-I", launcher, str(limits.cpu_seconds), str(limits.memory_bytes), *command],
        cwd=directory,
        env={"PATH": os.defpath, "LANG": "C.UTF-8", "PYTHONUNBUFFERED": "1", **traced},
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class _ProcessEnvironment:
    """Drive one sandboxed worker process over a line-delimited JSON protocol."""

    def __init__(self, process: subprocess.Popen[bytes], limits: SandboxLimits, identity: EpisodeId):
        self.identity, self.limits = identity, limits
        self.deadline = time.monotonic() + limits.wall_seconds
        self.output = bytearray()
        self.process = process
        assert (
            self.process.stdin is not None
            and self.process.stdout is not None
            and self.process.stderr is not None
        )
        self.stdin, self.stdout, self.stderr = self.process.stdin, self.process.stdout, self.process.stderr
        for stream in (self.stdin, self.stdout, self.stderr):
            os.set_blocking(stream.fileno(), False)

    def _decoded(self) -> JSON:
        """Take the first complete line out of the read buffer as JSON."""
        line, _, rest = self.output.partition(b"\n")
        self.output = rest
        try:
            return json.loads(line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ValueError("sandbox returned malformed JSON") from error

    def _pump(self, ready: selectors.BaseSelector, event: selectors.SelectorKey, request: bytes,
              sent: int, diagnostic: bytearray) -> int:
        """Write the pending request to one ready stream, or read a chunk from it.

        Returns how much of the request has been written. A stream with
        nothing left is unregistered, so the selector itself reports when
        the worker can no longer answer.
        """
        sent, _ = _pumped(ready, event, request, sent, self.output, diagnostic)
        if len(self.output) + len(diagnostic) > self.limits.message_bytes:
            raise ValueError("sandbox response exceeds message_bytes")
        return sent

    def _request(self, operation: str, payload: Mapping[str, object]) -> JSON:
        """Send one request and return the worker's decoded reply.

        The loop selects over all three streams at once, because a worker
        that never reads its input can still fill the pipe with output,
        and a deadlock there would outlive the wall clock. It carries how
        much of the request is `sent`, the undecoded `self.output`, and the
        stderr `diagnostic` an exit reports.
        """
        request = json.dumps({"operation": operation, **payload}, allow_nan=False).encode() + b"\n"
        if len(request) > self.limits.message_bytes:
            raise ValueError("sandbox request exceeds message_bytes")
        sent = 0
        diagnostic = bytearray()
        with selectors.DefaultSelector() as ready:
            ready.register(self.stdin, selectors.EVENT_WRITE, "stdin")
            ready.register(self.stdout, selectors.EVENT_READ, "stdout")
            ready.register(self.stderr, selectors.EVENT_READ, "stderr")
            while True:
                remaining = self.deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("sandbox exceeded wall_seconds")
                if sent == len(request) and b"\n" in self.output:
                    return self._decoded()
                for event, _ in ready.select(min(remaining, .1)):
                    sent = self._pump(ready, event, request, sent, diagnostic)
                # Read unreaped, so the sandbox's group keeps its id until `launched` ends it.
                code = exit_code(self.process)
                if code is not None and not ready.get_map():
                    raise ChildProcessError(
                        f"sandbox exited with code {code}: {diagnostic.decode('utf-8', errors='replace')}")

    def reset(self) -> Observation:
        return _observation(self._request("reset", {"episode": asdict(self.identity)}))

    def step(self, action: Draw) -> Observation:
        record = {"context": list(action.prompt), "tokens": list(action.tokens),
                  "terminated": action.terminated, "policy_step": action.version}
        return _observation(self._request("step", {"action": record}))

    def get_state(self) -> bytes:
        reply = self._request("get_state", {})
        state = reply.get("state") if isinstance(reply, Mapping) else None
        if not isinstance(state, str):
            raise ValueError("sandbox get_state must return a base64 state string")
        return base64.b64decode(state, validate=True)

    def set_state(self, state: bytes) -> None:
        reply = self._request("set_state", {"state": base64.b64encode(state).decode("ascii")})
        if not isinstance(reply, Mapping) or reply.get("restored") is not True:
            raise ValueError("sandbox set_state must acknowledge restored state")


@dataclass(frozen=True)
class SubprocessEnvironment:
    """Runs an episode environment as a JSON-lines worker process that you choose.

    The worker implements reset and step. `command` is its argv tuple, run
    without a shell in a temporary working directory. Each request has an
    operation and either an episode identity or an action record. Each
    reply holds `context` (integer ids), `status` (running, completed,
    truncated, cancelled or error), an optional string `detail`, an
    optional number `reward`, the step's reward (`Observation.reward`), and
    an optional list `messages` of the chat messages it added
    (`Observation.messages`). It runs on Linux only.

    Leaving the session kills the process group, whether the episode
    succeeded, failed or was cancelled. The worker itself also gets SIGKILL
    if its parent dies. Neither replaces filesystem and network isolation,
    and neither stops descendants that deliberately leave the group.
    """

    command: tuple[str, ...]
    limits: SandboxLimits = SandboxLimits()

    def __post_init__(self) -> None:
        if sys.platform != "linux":
            raise NotImplementedError(
                "SubprocessEnvironment currently requires Linux resource and parent-death limits"
            )
        if not self.command or any(not isinstance(part, str) or not part for part in self.command):
            raise ValueError("sandbox command must be a nonempty argv tuple")

    @contextmanager
    def __call__(self, identity: EpisodeId) -> Iterator[Environment]:
        with (tempfile.TemporaryDirectory(prefix="dew-episode-") as directory,
              launched(self.command, self.limits, directory) as process):
            yield _ProcessEnvironment(process, self.limits, identity)

class Verdict(Enum):
    """How a program ended."""

    COMPLETED = "completed"
    """The program exited with status zero."""
    FAILED = "failed"
    """The program exited with a nonzero status, including after an uncaught exception or a MemoryError."""
    TIMEOUT = "timeout"
    """The program ran past the wall deadline or its CPU-time limit and was killed."""
    CRASHED = "crashed"
    """The program was killed by a signal it did not ask for."""
    OUTPUT_LIMIT = "output_limit"
    """The program wrote more than `message_bytes` to stdout and stderr together and was killed."""


@dataclass(frozen=True)
class Program:
    """The files to write, the argv to run beside them, and the text for its stdin.

    File names must be relative paths inside the job directory, and
    `command` must be a nonempty argv tuple; anything else raises
    ValueError.
    """

    files: Mapping[str, str]
    command: tuple[str, ...]
    stdin: str = ""

    def __post_init__(self) -> None:
        if not self.command or any(not isinstance(part, str) or not part for part in self.command):
            raise ValueError("a program command is a nonempty argv tuple")
        for name in self.files:
            if not inside(name, directory=False):
                raise ValueError(f"program file {name!r} must be a relative path inside the job directory")
        object.__setattr__(self, "files", MappingProxyType(dict(self.files)))


@dataclass(frozen=True)
class Outcome:
    verdict: Verdict
    exit_code: int | None
    stdout: str
    stderr: str
    seconds: float


class Runner(Protocol):
    """Runs one program to its end under `limits`, and raises only when it cannot start it.

    `python` is the argv that runs a Python file in the place this runner
    runs programs.
    """

    @property
    def python(self) -> tuple[str, ...]: ...

    def __call__(self, program: Program, limits: SandboxLimits) -> Outcome: ...


def _written(program: Program, directory: str) -> None:
    for name, text in program.files.items():
        path = Path(directory, name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)


def _pumped(ready: selectors.BaseSelector, key: selectors.SelectorKey, request: bytes, sent: int,
            stdout: bytearray, stderr: bytearray) -> tuple[int, bool]:
    """One ready stream's turn of a bounded byte-stream pump over a process's three pipes, each
    registered under its name: the rest of `request` written to stdin, which is unregistered once
    all of it is written or its reader is gone (True, so a caller may close it), or a chunk of
    stdout read into `stdout` or of stderr into `stderr`, a stream unregistered at its end. Returns
    how much of `request` is written, and whether stdin finished on this turn."""
    if key.data == "stdin":
        try:
            sent += os.write(key.fd, request[sent:])
        except BrokenPipeError:
            ready.unregister(key.fileobj)
            return sent, True
        if sent == len(request):
            ready.unregister(key.fileobj)
            return sent, True
        return sent, False
    chunk = os.read(key.fd, 65536)
    if not chunk:
        ready.unregister(key.fileobj)
    else:
        (stdout if key.data == "stdout" else stderr).extend(chunk)
    return sent, False


@dataclass
class _Streams:
    stdout: bytearray = field(default_factory=bytearray)
    stderr: bytearray = field(default_factory=bytearray)


def _collected(process: subprocess.Popen[bytes], stdin: bytes, deadline: float,
               limit: int) -> tuple[_Streams, Verdict | None]:
    """Feed stdin until it is all written or its reader is gone, read both output streams until
    they close, and wait for the exit.

    Returns what was read, and TIMEOUT or OUTPUT_LIMIT when the process had
    to be stopped for it, else None. The caller kills and reaps.
    """
    assert process.stdin is not None and process.stdout is not None and process.stderr is not None
    streams = _Streams()
    sent = 0
    with selectors.DefaultSelector() as ready:
        if stdin:
            os.set_blocking(process.stdin.fileno(), False)
            ready.register(process.stdin, selectors.EVENT_WRITE, "stdin")
        else:
            process.stdin.close()
        ready.register(process.stdout, selectors.EVENT_READ, "stdout")
        ready.register(process.stderr, selectors.EVENT_READ, "stderr")
        while ready.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return streams, Verdict.TIMEOUT
            for key, _ in ready.select(remaining):
                sent, finished = _pumped(ready, key, stdin, sent, streams.stdout, streams.stderr)
                if finished:
                    process.stdin.close()
                if len(streams.stdout) + len(streams.stderr) > limit:
                    return streams, Verdict.OUTPUT_LIMIT
    # Closed streams are not an exit: wait for it, so a kill that follows never lands between a
    # program's last write and its exit status, and unreaped, so its group keeps its id for that kill.
    groups_ended((process,), max(deadline - time.monotonic(), 0))
    return streams, Verdict.TIMEOUT if exit_code(process) is None else None


def _outcome(process: subprocess.Popen[bytes], streams: _Streams, stopped: Verdict | None,
             started: float, deadline: float) -> Outcome:
    """Reap the process and name how it ended."""
    code = process.wait(timeout=max(deadline - time.monotonic(), 0) + 5)
    seconds = time.monotonic() - started
    if stopped is not None:
        verdict = stopped
    elif code == 0:
        verdict = Verdict.COMPLETED
    elif code in (-signal.SIGXCPU, -signal.SIGKILL):
        # The fleet kills only after an exit or a stop it reports itself, so
        # a SIGKILL here is the kernel's: the launcher sets RLIMIT_CPU's soft
        # and hard limits equal, and the hard limit kills with SIGKILL.
        verdict = Verdict.TIMEOUT
    elif code < 0:
        verdict = Verdict.CRASHED
    else:
        verdict = Verdict.FAILED
    return Outcome(verdict, None if stopped is not None else code,
                   streams.stdout.decode("utf-8", errors="replace"),
                   streams.stderr.decode("utf-8", errors="replace"), seconds)


def _closed(process: subprocess.Popen[bytes]) -> None:
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            stream.close()


@dataclass(frozen=True)
class ProcessRunner:
    """Runs each program as a resource-limited Linux process in a temporary directory.

    The runner kills the whole process group at the wall deadline, on
    excess output, and after a normal exit, so no child the program forked
    outlives it unless the child left the group on purpose. `python` is this
    interpreter, isolated from the environment, site-packages and user site.
    """

    python: tuple[str, ...] = (sys.executable, "-I", "-S")

    def __call__(self, program: Program, limits: SandboxLimits) -> Outcome:
        with tempfile.TemporaryDirectory(prefix="dew-fleet-") as directory:
            _written(program, directory)
            started = time.monotonic()
            deadline = started + limits.wall_seconds
            with launched(program.command, limits, directory) as process:
                streams, stopped = _collected(process, program.stdin.encode(), deadline, limits.message_bytes)
            return _outcome(process, streams, stopped, started, deadline)


_REMOVAL_SECONDS = 60
"""How long `rm --force` may take: a responsive daemon removes a container in seconds, so a runtime
that takes a minute is wedged."""


@dataclass(frozen=True)
class ContainerRunner:
    """Runs each program in a fresh container of `image` with no network.

    `runtime` is the Docker-compatible CLI (`docker` or `podman`). The job
    directory is mounted read-only at `/work`, which is the working
    directory, and `/tmp` is a small writable tmpfs. The container caps
    memory at `memory_bytes` with no swap, CPU time at `cpu_seconds`
    (SIGXCPU, then SIGKILL a second later), the processor share at `cpus`
    and the process count at `pids`, and it runs as `user`. At the wall
    deadline the runner kills the client process, then force-removes the
    container by name. A runtime that exits without creating the container
    (no daemon, no permission, no image), or that stalls removing it,
    raises `InfrastructureError`.
    """

    image: str
    runtime: str = "docker"
    cpus: float = 1.0
    pids: int = 64
    user: str = "65534:65534"
    python: tuple[str, ...] = ("python", "-I", "-S")
    """The image's own interpreter, since the host's path does not exist in the container."""

    def command(
        self, program: Program, limits: SandboxLimits, directory: str, name: str, cidfile: str
    ) -> list[str]:
        """Return the runtime argv that runs `program` from `directory` in a container called `name`.

        The runtime writes the container's id to `cidfile` once it creates one.
        """
        return [self.runtime, "run", "--rm", "-i", "--name", name, "--cidfile", cidfile, "--network", "none",
                "--memory", str(limits.memory_bytes), "--memory-swap", str(limits.memory_bytes),
                "--cpus", str(self.cpus), "--pids-limit", str(self.pids),
                "--ulimit", f"cpu={limits.cpu_seconds}:{limits.cpu_seconds + 1}", "--ulimit", "core=0",
                "--read-only", "--tmpfs", "/tmp:size=64m", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--user", self.user,
                "--volume", f"{directory}:/work:ro", "--workdir", "/work",
                "--env", "PYTHONDONTWRITEBYTECODE=1", self.image, *program.command]

    def __call__(self, program: Program, limits: SandboxLimits) -> Outcome:
        with tempfile.TemporaryDirectory(prefix="dew-fleet-") as scratch:
            # The job is mounted; the id file beside it is not.
            directory, cidfile = os.path.join(scratch, "job"), os.path.join(scratch, "cid")
            os.mkdir(directory)
            _written(program, directory)
            # The container user is not the caller, so it needs to read the files.
            os.chmod(directory, 0o755)
            for path in Path(directory).rglob("*"):
                os.chmod(path, 0o755 if path.is_dir() else 0o644)
            name = f"dew-fleet-{uuid.uuid4().hex}"
            started = time.monotonic()
            # The pull and the container start count against the deadline, so
            # a cold image is a timeout, not an unbounded wait.
            deadline = started + limits.wall_seconds
            # The client's group has a lifeline (`_cleanup.start`): a trainer killed however it dies takes the
            # client with it, where a group of its own alone outlived it (row 12772).
            process = _cleanup.start(self.command(program, limits, directory, name, cidfile),
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            stalled: subprocess.TimeoutExpired | None = None
            try:
                streams, stopped = _collected(process, program.stdin.encode(), deadline, limits.message_bytes)
            finally:
                running = exit_code(process) is None
                # The client's group ends, and its lifeline with it, whichever way the run ended; a running
                # client dies first so it makes no further API call.
                _cleanup.stop([process], settle=0.0)
                if running:
                    # `rm --force` then removes the container whether it is still being created, created or
                    # running.
                    try:
                        subprocess.run([self.runtime, "rm", "--force", name], capture_output=True,
                                       timeout=_REMOVAL_SECONDS, check=False)
                    except subprocess.TimeoutExpired as error:
                        # A wedged runtime: raised once the client below is reaped and its pipes closed.
                        stalled = error
            try:
                outcome = _outcome(process, streams, stopped, started, deadline)
            finally:
                _closed(process)
            if stalled is not None:
                raise InfrastructureError(
                    f"{self.runtime} rm --force did not return in {_REMOVAL_SECONDS} s; "
                    f"container {name} may still run"
                ) from stalled
            if stopped is None and not (os.path.exists(cidfile) and Path(cidfile).read_text().strip()):
                # The client ended without creating a container: the runtime
                # failed, and the program never ran to be scored.
                raise InfrastructureError(f"{self.runtime} created no container (exit {outcome.exit_code}): "
                                          f"{outcome.stderr.strip()}")
            # `docker run` exits with 128 plus the signal that ended the
            # container's process. The CPU soft limit sits one second under
            # the hard one, so running out of CPU time is SIGXCPU; SIGKILL is
            # the memory cgroup's OOM killer.
            code = outcome.exit_code
            if code is not None and code > 128 and outcome.verdict is Verdict.FAILED:
                verdict = Verdict.TIMEOUT if code == 128 + signal.SIGXCPU else Verdict.CRASHED
                return Outcome(verdict, code, outcome.stdout, outcome.stderr, outcome.seconds)
            return outcome


_DEFAULT_RUNNER = ProcessRunner()
_DEFAULT_LIMITS = SandboxLimits()


class SandboxFleet:
    """Runs programs on `workers` sandboxed workers at once.

    `runner` defaults to a `ProcessRunner` and `workers` to the CPUs this process may use, its affinity and
    container quota (`dew._cgroups.usable_cpus`), read where the fleet is built.
    Use it as a context manager, or call `close`, which waits for the
    running programs and cancels the queued ones. `submit` returns a future
    at once, and programs wait in a queue while every worker is busy.
    """

    def __init__(self, runner: Runner = _DEFAULT_RUNNER, *, limits: SandboxLimits = _DEFAULT_LIMITS,
                 workers: int | None = None):
        workers = _cgroups.usable_cpus() if workers is None else workers
        if type(workers) is not int or workers < 1:
            raise ValueError("a fleet needs at least one worker")
        self.runner, self.limits = runner, limits
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="dew-fleet")

    def submit(self, program: Program) -> Future[Outcome]:
        return self._pool.submit(self.runner, program, self.limits)

    def run(self, programs: Iterable[Program]) -> list[Outcome]:
        """Run every program concurrently and return their outcomes in input order."""
        futures = [self.submit(program) for program in programs]
        return [future.result() for future in futures]

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)

    def __enter__(self) -> SandboxFleet:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def outputs_match(outcome: Outcome, expected: str) -> bool:
    """Return whether the program completed and its stdout equals `expected`.

    Whitespace around the whole output and at the end of each line is
    ignored.
    """
    def lines(text: str) -> list[str]:
        return [line.rstrip() for line in text.strip().splitlines()]

    return outcome.verdict is Verdict.COMPLETED and lines(outcome.stdout) == lines(expected)


_BOXED = re.compile(r"\\boxed\{")
_GROUPED = r"-?\d{1,3}(?:,\d{3})+(?:\.\d+)?"
"""A number written with thousands-group commas, the only commas read as part of one."""
_NUMBER = re.compile(rf"{_GROUPED}|-?\d+(?:\.\d+)?(?:/\d+)?|-?\.\d+")


def _boxed(text: str) -> str | None:
    """The contents of the last `\\boxed{...}`, braces balanced."""
    starts = [match.end() for match in _BOXED.finditer(text)]
    if not starts:
        return None
    depth, start = 1, starts[-1]
    for index in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[index], 0)
        if depth == 0:
            return text[start:index]
    return None


def _rational(text: str) -> Fraction | None:
    """Read a decimal, integer or `a/b` answer, allowing thousands separators and `\\frac{a}{b}`.

    Any other comma or inner space leaves the text unreadable as one number,
    so a list such as `1,2` or `2 3` never collapses into `12` or `23`.
    """
    cleaned = text.replace("$", "").strip()
    if re.fullmatch(_GROUPED, cleaned):
        cleaned = cleaned.replace(",", "")
    fraction = re.fullmatch(r"-?\\[dt]?frac\{(-?\d+)\}\{(-?\d+)\}", cleaned)
    if fraction is not None:
        numerator, denominator = int(fraction[1]), int(fraction[2])
        sign = -1 if cleaned.startswith("-") else 1
        return None if denominator == 0 else sign * Fraction(numerator, denominator)
    number = re.fullmatch(r"-?(?:\d+(?:\.\d*)?|\.\d+)(?:/(\d+))?", cleaned)
    if number is None or (number[1] is not None and int(number[1]) == 0):
        return None
    return Fraction(cleaned)


@dataclass(frozen=True)
class MathReward:
    """Scores 1.0 when the final answer equals the reference as a rational number, and 0.0 otherwise.

    The answer is the last `\\boxed{}` in the completion. With
    `require_boxed=False`, a completion without one uses its last number
    instead. Integers, decimals, `a/b` and `\\frac{a}{b}` compare exactly, so
    `0.5`, `1/2` and `\\frac{1}{2}` agree. The reference is the record's
    `ground_truth`; one that is not a number is compared as trimmed text.
    """

    require_boxed: bool = True

    def __call__(self, completion: str, record: PromptRecord) -> float:
        answer = _boxed(completion)
        if answer is None and not self.require_boxed:
            numbers = _NUMBER.findall(completion)
            answer = numbers[-1] if numbers else None
        if answer is None:
            return 0.0
        reference = record.ground_truth
        expected = _rational(reference)
        if expected is None:
            return float(answer.strip() == reference.strip())
        return float(_rational(answer) == expected)


__all__ = [
    "ContainerRunner",
    "MathReward",
    "Outcome",
    "ProcessRunner",
    "Program",
    "Runner",
    "SandboxFleet",
    "SandboxLimits",
    "SubprocessEnvironment",
    "Verdict",
    "outputs_match",
]
