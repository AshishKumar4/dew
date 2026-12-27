"""A run's native fault record (row 6497): Python's fault handler for every thread, the process's one owner of
its fatal signals from its start (`owned`), its stacks written into a file of the run's directory while a fit
runs (`recording`), so a fatal signal in it (a segfault in any thread, native code's or Python's) leaves each
thread's Python stack, and on Python 3.14 the faulting thread's C frames by library and offset
(`faulthandler`'s `c_stack`), where the run's checkpoints are. Nothing runs until a fatal signal.

The handler is enabled once, as the process is prepared, before its pool's join
(`dew.training.runtime.prepare_process`), readied (`dew._process.ready_process`) or a fit records
(`recording`), whichever comes first, and never disabled: a handler installed over it (UCX's, as NCCL's
transport starts, each saving the one it replaced and, on a signal, putting it back and raising again) hands
each signal back to it, which writes its stacks and hands on to what it found. A fit re-points it at the
run's file and back at standard error after, which installs nothing. The process's policy asks UCX for no
handler of its own where its environment names none
(`UCX_ERROR_SIGNALS` empty, read once as UCX starts: a transport already started keeps the policy it read),
as Dew's other environment defaults are; a process whose fault handler another owner enabled (pytest,
`PYTHONFAULTHANDLER`) keeps it, and records nothing."""

import contextlib
import ctypes
import faulthandler
import logging
import multiprocessing
import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import TextIO

from dew import _environment
from dew._pool import ANSWERS, STACKS_SIGNAL, STALLS
from dew.clusters import PROCESS_ID

_log = logging.getLogger(__name__)

_OWNED: list[TextIO | None] = []
"""The stream this process's fault handler writes to where it is Dew's, None where something else enabled it,
decided once (`owned`)."""


PR_SET_PTRACER = 0x59616D61
"""prctl's PR_SET_PTRACER: the one process (and its descendants) this one allows to trace it where Yama limits
tracing to a process's own ancestors (ptrace_scope 1), as a reader of its native stacks it started does."""

READERS = (
    'if [ -x "$b/pystack" ]; then "$b/pystack" remote --native-all "$p"; '
    'elif command -v pystack >/dev/null 2>&1; then pystack remote --native-all "$p"; '
    'elif [ -x "$b/py-spy" ]; then "$b/py-spy" dump --native --pid "$p"; '
    'elif command -v py-spy >/dev/null 2>&1; then py-spy dump --native --pid "$p"; '
    'elif command -v gdb >/dev/null 2>&1; then gdb -p "$p" -batch -nx -ex "thread apply all bt"; '
    'elif command -v eu-stack >/dev/null 2>&1; then eu-stack -p "$p"; '
    'else echo "no reader of native stacks on this host: install pystack (pip), py-spy, gdb or elfutils"; fi')
"""The shell that reads process `$p`'s native stacks, every OS thread's (XLA's device threads hold no Python
state), by the first reader there is: pystack beside the rank's interpreter (`$b`) or on the path, py-spy,
gdb, or elfutils' eu-stack."""

READER = """
import os, signal, subprocess, sys
rank, folder, readers, answers = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[5]
python = int(sys.argv[4])

def say(text):
    os.write(1, (text + "\\n").encode(errors="replace"))

signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGUSR1])
say(f"{answers} {rank} reader {os.getpid()}")
while os.getppid() == rank:
    if signal.sigtimedwait([signal.SIGUSR1], 1.0) is None:
        continue
    os.kill(rank, python)
    try:
        done = subprocess.run(["sh", "-c", readers], env={**os.environ, "p": str(rank), "b": folder},
                              capture_output=True, text=True, errors="replace", timeout=60)
        lines = (done.stdout + done.stderr).splitlines()
    except (OSError, subprocess.TimeoutExpired) as error:
        lines = [f"not read: {error}"]
    say(f"native stacks of pid {rank}, {len(lines)} lines:")
    for line in lines:
        say(f"| {line}")
"""
"""A rank's reader of its stacks (`answers_stacks`), its child and the one process it lets trace it: on
SIGUSR1 (its launcher's ask, `dew._cli.launch.StackWatch`) it signals the rank for its Python stacks
(`STACKS_SIGNAL`) and reads its native ones (`READERS`), written to the rank's standard error, which it
shares; it ends with the rank. It says its rank's pid and its own (`ANSWERS`) once its ask is blocked for it
to wait on, as an ask before then would end it (SIGUSR1's default). Each line it says is one write, its
newline with it, so no write of the rank's lands inside it on the pipe they share (an unbuffered print
writes its text and its newline apart: row 19359)."""

_READER: list[subprocess.Popen] = []

_STALLS: list[socket.socket] = []
"""The channel this rank's stall records go out on (`reports_stalls`), held for the process's life."""


def answers_stacks() -> None:
    """Where `dew launch` started this process (its rank in the environment) and it is no worker of another
    (a data loader's spawned process runs this too): its Python stacks, every thread's, written to standard
    error on `STACKS_SIGNAL` by Python's fault handler, from the signal itself, so a main thread blocked in a
    collective answers; a reader of its stacks started beside it (`READER`), the one process it allows to
    trace it (`PR_SET_PTRACER`, no other of its user's), which says its pid and its own once it can be
    asked, so its launcher asks for both when the pool may be stuck (2026-12-03: a two-node start's ranks
    waited 40 s at their first collective and were aborted, and nothing named the thread each device waited
    on)."""
    if (STACKS_SIGNAL is None or _environment.read(PROCESS_ID) is None
            or multiprocessing.parent_process() is not None):
        return
    if (stream := sys.__stderr__) is None:
        return
    reports_stalls()
    faulthandler.register(STACKS_SIGNAL, file=stream, all_threads=True, chain=False)
    reader = subprocess.Popen(
        [sys.executable, "-c", READER, str(os.getpid()), str(Path(sys.executable).parent), READERS,
         str(int(STACKS_SIGNAL)), ANSWERS], stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
    _READER.append(reader)
    if sys.platform.startswith("linux"):
        with contextlib.suppress(OSError, AttributeError):
            ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PTRACER, ctypes.c_ulong(reader.pid), 0, 0, 0)


def reports_stalls() -> None:
    """This process's runtime's rendezvous stall records, a line of JSON each, written where its rank's
    launcher reads them (`STALLS`), as XLA writes them on `XLA_RENDEZVOUS_STALL_FD` from the thread that
    waits: a channel of its own, connected once, non-blocking, as XLA's write to it must be, never a wait of
    the thread it reports on; each Dew process of the rank's command connects its own, one after another or
    one another's. Its launcher's ask for every rank's stacks reads them (`dew._cli.launch.StackWatch`),
    none of the rank's output, so no line an application prints asks."""
    if (path := _environment.read(STALLS)) is None:
        return
    channel = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    channel.connect(path)
    channel.settimeout(0.0)
    _STALLS.append(channel)
    os.environ["XLA_RENDEZVOUS_STALL_FD"] = str(channel.fileno())


def owned() -> None:
    """The process's fatal signals Python's fault handler's, for every thread, to standard error, and UCX
    asked for none where the environment names its own policy (`UCX_ERROR_SIGNALS`): once a process,
    before NCCL starts. Where another owner enabled the handler, it stays theirs. A rank of `dew launch`
    answers for its stacks from here on (`answers_stacks`)."""
    if _OWNED:
        return
    answers_stacks()
    if faulthandler.is_enabled() or (stream := sys.__stderr__) is None:
        _OWNED.append(None)
        return
    os.environ.setdefault("UCX_ERROR_SIGNALS", "")
    faulthandler.enable(stream, all_threads=True)
    _OWNED.append(stream)


def record_path(directory: str) -> Path:
    """This process's fault record in the run directory `directory`: by host and process id, which every
    process of a job knows before its JAX starts (no rank read initializes it early)."""
    return Path(directory) / "faults" / f"{socket.gethostname()}-{os.getpid()}.txt"


@contextlib.contextmanager
def recording(directory: str | None):
    """The process's fault handler writing to its record in the run directory `directory` for the block,
    to standard error again after it: re-pointed, nothing installed, the handler the process's from here
    on where nothing made it so before (`owned`: no JAX read). None where the handler is another owner's,
    the run keeps no directory on this host's file system (no checkpoints, or a bucket's), or its record
    cannot be made there, which a warning names; an error of the block is the block's own."""
    owned()
    if (stream := _OWNED[0]) is None or directory is None or "://" in directory:
        yield None
        return
    path = record_path(directory)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        record = path.open("a")
    except OSError as error:
        # A run directory it cannot keep a record in (a regular file named as its directory beside the
        # checkpoints, a read-only mount): the fit runs, its faults on standard error (row 13017).
        _log.warning("no fault record at %s (%s): a fatal signal's stacks go to standard error",
                     path, str(error))
        yield None
        return
    with record:
        faulthandler.enable(record, all_threads=True)
        try:
            yield path
        finally:
            faulthandler.enable(stream, all_threads=True)
