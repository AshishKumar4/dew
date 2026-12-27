"""The native stacks of a test process a signal ends (SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE), kept with the
run's whole output among the task's artifacts, so an abort inside a native library is read from what it left
and not guessed at (row 5801: train 788's pytest died by SIGABRT inside an executable's run, and
faulthandler's Python stacks named no native frame; a red that does not repeat publishes
only where CI keeps the whole output and a native backtrace of any task a signal ends).

A collector (`collect`) starts before pytest, outside it. A small library preloaded into every test process
(`SHIM`) catches those signals after faulthandler has written the Python stacks (faulthandler puts back the
action it found and raises the signal again) and does only what is safe in a dying process: it writes its id
to the collector's pipe and waits, bounded, for the collector's word that pystack (py-spy where it reads none)
has read every thread's native and Python frames from outside it; then it dies by the same signal, so the exit
is unchanged. A fatal signal another thread takes meanwhile waits in its handler, bounded, so the process
lives until it is read. Nothing runs in the faulting process that could need a lock it holds (no fork, no
allocation, no unwinding in it). The library is built with the container's C compiler once a process; where
none builds it, or no collector runs, the task says so and runs as before."""

import atexit
import functools
import importlib.util
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

SHIM = r"""
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifndef PR_SET_PTRACER
#define PR_SET_PTRACER 0x59616d61
#endif

static const int SIGNALS[] = {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE};
static char pipe_path[4096], done_dir[4096];
static int armed_waits, collector, reporting;  /* the id of the process whose thread reports */

static size_t digits(char *out, long value) {
    char reversed[24];
    size_t count = 0;
    do {
        reversed[count++] = (char)('0' + value % 10);
        value /= 10;
    } while (value > 0 && count < sizeof reversed);
    for (size_t index = 0; index < count; index++) out[index] = reversed[count - 1 - index];
    return count;
}

/* done_dir/<name><this process's id>: the path a signalled process's marks are at. */
static size_t marked(char *out, const char *name) {
    size_t at = strlen(done_dir), named = strlen(name);
    memcpy(out, done_dir, at);
    memcpy(out + at, name, named);
    at += named;
    at += digits(out + at, (long)getpid());
    out[at] = '\0';
    return at;
}

/* Dies by `signum`, as the process would have without the handler. */
static void died(int signum) {
    struct sigaction action;
    memset(&action, 0, sizeof action);
    action.sa_handler = SIG_DFL;
    sigaction(signum, &action, NULL);
    raise(signum);
}

static void caught(int signum) {
    /* One thread reports; any other thread a fatal signal reaches meanwhile (an XLA pool's next faulting
       worker) waits here, so the process lives until it is read, and dies with it as the first re-raises:
       with the handler reset once taken, a second fault ended the process before pystack attached, and no
       stack was read (train 928, 2026-11-16). It waits for the collector's word (or as long as the first
       waits for it) and a second more for the first to re-raise, then dies by its own signal: a signal
       nested in the reporting thread's handler ends there once the stacks are read. The election is the
       process's own, so a child forked meanwhile reports its own signal (review). */
    int self = (int)getpid();
    if (__atomic_exchange_n(&reporting, self, __ATOMIC_SEQ_CST) == self) {
        char done[4200];
        marked(done, "/done.");
        struct timespec pause = {0, 100000000};
        struct stat held;
        int wait = 0;
        while (wait < armed_waits && stat(done, &held) != 0) wait++, nanosleep(&pause, NULL);
        for (int after = 0; after < 10; after++) nanosleep(&pause, NULL);
        died(signum);
        return;
    }
    /* Seen first, whatever comes of its read: one never read (its word left in the pipe as the collector
       ended) counts as unread (review, 2026-11-13). */
    char seen[4200];
    marked(seen, "/seen.");
    int mark = open(seen, O_CREAT | O_WRONLY, 0644);
    if (mark >= 0) close(mark);
    /* Where Yama limits tracing, the last tracer a process named, and its children, are its only ones: the
       collector here, in place of the reader a rank of `dew launch` named (dew/_faults.py) or pytest's task
       (executed.py). */
    prctl(PR_SET_PTRACER, (unsigned long)collector, 0, 0, 0);
    int fd = open(pipe_path, O_WRONLY | O_NONBLOCK);
    if (fd >= 0) {
        char line[64], done[4200];
        size_t length = digits(line, (long)getpid());
        line[length++] = ' ';
        length += digits(line + length, signum);
        line[length++] = '\n';
        ssize_t ignored = write(fd, line, length);
        (void)ignored;
        close(fd);
        marked(done, "/done.");
        struct timespec pause = {0, 100000000};
        struct stat held;
        for (int wait = 0; wait < armed_waits && stat(done, &held) != 0; wait++) nanosleep(&pause, NULL);
    }
    died(signum);
}

__attribute__((constructor)) static void armed(void) {
    const char *pipe_given = getenv("DEW_NATIVE_PIPE"), *done_given = getenv("DEW_NATIVE_DONE");
    const char *collected_by = getenv("DEW_NATIVE_COLLECTOR");
    if (pipe_given == NULL || done_given == NULL || collected_by == NULL
            || strlen(pipe_given) >= sizeof pipe_path || strlen(done_given) >= sizeof done_dir - 32)
        return;
    strcpy(pipe_path, pipe_given);
    strcpy(done_dir, done_given);
    const char *seconds = getenv("DEW_NATIVE_SECONDS");
    armed_waits = 10 * (seconds != NULL ? atoi(seconds) : 60);
    collector = atoi(collected_by);
    for (size_t index = 0; index < sizeof SIGNALS / sizeof SIGNALS[0]; index++) {
        struct sigaction action;
        memset(&action, 0, sizeof action);
        action.sa_handler = caught;
        sigaction(SIGNALS[index], &action, NULL);
    }
}
"""
"""The preloaded library's source: its handler, armed as each process loads it, before Python's faulthandler.
"""
COLLECT_SECONDS = 60
"""How long a dying process waits for its stacks to be read (`SHIM`), and pystack or py-spy has to read them
(`collect`)."""


@functools.cache
def built() -> tuple[Path | None, str]:
    """The library (`SHIM`) built once a process with the container's C compiler, kept until the process ends,
    or None and why not."""
    compiler = shutil.which("cc") or shutil.which("gcc")
    if compiler is None:
        return None, "no C compiler in the container"
    where = Path(tempfile.mkdtemp(prefix="dew-natives-"))
    atexit.register(shutil.rmtree, where, ignore_errors=True)
    source = where / "natives.c"
    source.write_text(SHIM)
    library = where / "natives.so"
    made = subprocess.run([compiler, "-shared", "-fPIC", "-O1", "-o", str(library), str(source)],
                          capture_output=True, text=True, check=False)
    if made.returncode != 0:
        return None, f"the library did not build: {made.stderr.strip()[-300:]}"
    return library, ""


@functools.cache
def _child_groups():
    """child_groups.py beside this file, loaded by its path: whichever loaded it, a process has one lifeline
    table (`child_groups._cleanup`)."""
    beside = Path(__file__).with_name("child_groups.py")
    spec = importlib.util.spec_from_file_location("armada_child_groups", beside)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Capture:
    """One run's capture: its collector (`collect`) started before the run and ended after it, and the
    variables that arm the run's processes (`variables`; none, and `why`, where it cannot be armed). Its
    stacks are read after the run (`stacks`)."""

    def __init__(self, spy: Path, environment: dict[str, str] | None = None) -> None:
        self.where = Path(tempfile.mkdtemp(prefix="dew-capture-")).resolve()
        self.pipe, self.done = self.where / "pipe", self.where / "done"
        self.stacks_file = self.where / "stacks.txt"
        self.variables: dict[str, str] = {}
        self.collector: subprocess.Popen | None = None
        self.signalled: set[str] = set()
        self.read: set[str] = set()
        self.recorded: set[str] = set()
        library, self.why = built()
        spy = spy.resolve()
        if library is None:
            return
        if not spy.is_file():
            self.why = f"no py-spy at {spy}"
            return
        os.mkfifo(self.pipe)
        self.done.mkdir()
        # A process group of its own (child_groups.start), whose lifeline kills it once the task is gone
        # however it went, and holding none of the task's output: a collector of a session of its own on the
        # task's stderr outlived a shard task's kill and held the shard on its output (row 17591).
        self.collector = collector = _child_groups().start(
            [sys.executable, str(Path(__file__).resolve()), "collect", str(self.pipe), str(self.done),
             str(self.stacks_file), str(spy)],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        # Armed only once the collector reads its pipe: a dying process finds no reader before then, and dies
        # unread (a process aborting at once raced a collector still starting).
        ready = time.monotonic() + 10
        while (not (self.done / "ready").exists() and time.monotonic() < ready
               and collector.poll() is None):
            time.sleep(0.02)
        if not (self.done / "ready").exists():
            self.why = "the collector did not start"
            return
        given = (environment or os.environ).get("LD_PRELOAD", "")
        self.variables = {"LD_PRELOAD": " ".join(part for part in (given, str(library)) if part),
                          "DEW_NATIVE_PIPE": str(self.pipe), "DEW_NATIVE_DONE": str(self.done),
                          "DEW_NATIVE_COLLECTOR": str(collector.pid),
                          "DEW_NATIVE_SECONDS": str(COLLECT_SECONDS)}

    def stacks(self) -> str:
        """The collector ended, and what it read: every signalled process's native stacks, or why none."""
        if self.collector is not None:
            _child_groups().stop([self.collector])
        read = self.stacks_file.read_text(errors="replace") if self.stacks_file.is_file() else (
            f"no native stacks were captured: {self.why}\n" if self.why else "")
        # Each process a signal ended, read or not: its handler marks it first (`SHIM`); and the collector's
        # record of each it took (`collect`), whose stacks it read or did not. Counted from those marks, never
        # from the text, which holds what each process wrote too (`captured`).
        def marked(word: str) -> set[str]:
            return {path.name.partition(".")[2] for path in self.done.glob(f"{word}.*")}
        self.signalled, self.read = marked("seen"), marked("read")
        self.recorded = self.read | marked("unread")
        shutil.rmtree(self.where, ignore_errors=True)
        return read

    def evidence(self, terminated_pid: str | None = None) -> dict[str, str]:
        """What a red row says of its capture, once `stacks` has ended it: `capture`, "armed", or why it was
        not; and where a signal ended a process of it, `natives`, "read" where the collector read every such
        process's stacks and closed its record, else "unread" (a process seen whose record the collector never
        closed among them), by the marks each process's handler and the collector made, never by words in the
        stacks' text, which carries each process's own output (audit, 2026-12-02: an abort whose stderr said
        "worker ended by signal 6" read as unread, and output could mimic a read). A mark says how the
        collector read a process, not that its stacks are kept: an exception that rests on them rests on the
        record itself. The land queue publishes a red that does not repeat only on both."""
        # A signal without a handler (SIGKILL) leaves no mark. Reading a child of that interpreter
        # cannot stand for the interpreter's own stacks.
        ended = self.signalled | self.recorded
        if terminated_pid is not None:
            ended.add(terminated_pid)
        complete = self.read == ended
        return {"capture": "armed" if self.variables else self.why or "not armed",
                **({"natives": "read" if complete else "unread"} if ended else {})}


def combined(captures: list[dict]) -> dict:
    """A recycled task is armed only if every process was, with a record for every signalled process."""
    evidence: dict = {"capture": next((part.get("capture", "not armed") for part in captures
                                       if part.get("capture") != "armed"), "armed")}
    signals = [part for part in captures if "natives" in part]
    if signals:
        read = all(part["natives"] == "read" and part.get("artifacts") for part in signals)
        evidence["natives"] = "read" if read else "unread"
    if paths := [path for part in captures for path in part.get("artifacts", [])]:
        evidence["artifacts"] = paths
    return evidence


UNREAD = "no native stack was read"
"""What the collector's header says of a signalled process none of whose stacks it read (`collect`)."""
HELD = "its threads' native stacks"
"""What it says of one whose stacks it read."""


def read(pid: str, spy: Path, began: float) -> tuple[str, bool]:
    """Every thread's stack of the stopped process `pid`, read from outside it within the time its handler
    waits (`COLLECT_SECONDS` from `began`): Bloomberg's pystack's, beside py-spy (`spy`) in the task
    environment (pyproject's test extra; train 791's review F7: no fetch of its own a run), each OS thread's
    native and Python frames, a thread with no Python state too (an XLA worker's abort), which py-spy's
    native mode does not read (review, 2026-11-13); py-spy's, Python's threads alone, with what time is left
    where pystack read none; and whether either read them."""
    def left() -> float:
        return COLLECT_SECONDS - 5 - (time.monotonic() - began)

    said = []
    pystack = spy.with_name("pystack")
    for command in ([str(pystack), "remote", "--native-all", pid],
                    [str(spy), "dump", "--native", "--pid", pid]):
        if left() < 1:
            said.append(f"no time left to read with {command[0]}")
            break
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=left(), check=False)
        except (subprocess.TimeoutExpired, OSError) as error:
            said.append(f"{command[:7]} read nothing: {error}")
            continue
        if done.returncode == 0 and done.stdout.strip():
            return done.stdout, True
        said.append(f"{command[:7]} read nothing: {done.stderr.strip()[-300:]}")
    return "\n".join(said), False


def addresses(pid: str, spy: Path, began: float) -> tuple[str, bool]:
    """Every native frame's address in the stopped process `pid`, each with the file it lies in, that file's
    load base, its offset into the file's image and the file's GNU build ID (`located`), so a frame read as
    `???` is symbolized after the run against that library's own build (row 15042: train 1583's abort left 14
    frames of jaxlib read as `in ???`, no address kept). Read by pystack's engine under the task environment's
    interpreter, beside py-spy (`spy`), within the time the dying process's handler still waits; and whether
    they were read."""
    left = COLLECT_SECONDS - 5 - (time.monotonic() - began)
    python = spy.with_name("python")
    if left < 1:
        return "no time left to read them", False
    try:
        done = subprocess.run([str(python), str(Path(__file__).resolve()), "located", pid],
                              capture_output=True, text=True, timeout=left, check=False)
    except (subprocess.TimeoutExpired, OSError) as error:
        return f"{python} read none: {error}", False
    if done.returncode == 0 and done.stdout.strip():
        return done.stdout, True
    return f"{python} read none: {done.stderr.strip()[-300:]}", False


def mapped(pid: int) -> list[tuple[int, int, int, str]]:
    """The process's file-backed mappings: each one's start, end, file offset and path (/proc/PID/maps)."""
    held = []
    for line in Path(f"/proc/{pid}/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and parts[5].startswith("/"):
            start, end = (int(bound, 16) for bound in parts[0].split("-"))
            held.append((start, end, int(parts[2], 16), parts[5]))
    return held


@functools.cache
def _gnu_build_id_from_notes() -> Callable[..., str | None]:
    """Load `gnu_build_id_from_notes` from `src/dew/_builds.py` without importing the full `dew` package."""
    builds_path = Path(__file__).resolve().parents[2] / "src" / "dew" / "_builds.py"
    spec = importlib.util.spec_from_file_location("_dew_builds_notes", builds_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.gnu_build_id_from_notes


def build_id(path: str) -> str:
    """The GNU build ID of the 64-bit little-endian ELF file at `path` (its NT_GNU_BUILD_ID note, from its
    PT_NOTE segments), "none" where it carries none, or why it was not read."""
    decode_notes = _gnu_build_id_from_notes()
    try:
        with open(path, "rb") as elf:
            header = elf.read(64)
            if len(header) < 64 or header[:4] != b"\x7fELF" or header[4:6] != b"\x02\x01":
                return "unread (not a 64-bit little-endian ELF)"
            table, = struct.unpack_from("<Q", header, 0x20)
            size, count = struct.unpack_from("<HH", header, 0x36)
            for index in range(count):
                elf.seek(table + index * size)
                kind, _, offset, _, _, length, _, align = struct.unpack("<IIQQQQQQ", elf.read(56))
                if kind != 4:  # PT_NOTE
                    continue
                elf.seek(offset)
                found = decode_notes(elf.read(length), align=align)
                if found is not None:
                    return found
    except (OSError, struct.error) as error:
        return f"unread ({error})"
    return "none"


def located(pid: int) -> str:
    """Each thread's native frames as pystack's engine reads them (`NativeReportingMode.ALL`), in its order
    (the innermost last), one line a frame: its address (a caller's frame holds its return address), the file
    it lies in, that file's load base (the least of its mappings' start less file offset: its first mapping's
    start for a shared library or a PIE), the offset into it (address less base: the address a symbolizer
    reads, `addr2line -e FILE`, for such files), the file's GNU build ID, and pystack's symbol. Run in the
    task environment, where pystack is installed."""
    from pystack.engine import NativeReportingMode, get_process_threads

    maps = mapped(pid)
    bases: dict[str, int] = {}
    for start, _, offset, path in maps:
        bases[path] = min(bases.get(path, start - offset), start - offset)
    ids: dict[str, str] = {}
    lines = ["== its native frames' addresses: address, file, load base, offset, GNU build ID, symbol"]
    for thread in get_process_threads(pid, stop_process=True, native_mode=NativeReportingMode.ALL):
        lines.append(f"thread {thread.tid}" + (f" ({thread.name})" if thread.name else ""))
        for depth, frame in enumerate(thread.native_frames):
            path = next((path for start, end, _, path in maps if start <= frame.address < end), None)
            if path is None:
                lines.append(f"  #{depth} {frame.address:#x} in no mapped file  {frame.symbol}")
                continue
            if path not in ids:
                ids[path] = build_id(path)
            base = bases[path]
            lines.append(f"  #{depth} {frame.address:#x} {path} base {base:#x} "
                         f"offset {frame.address - base:#x} build-id {ids[path]}  {frame.symbol}")
    return "\n".join(lines) + "\n"


CAPTURED_BYTES = 65536
"""How much of the end of each file a signalled process's stdout or stderr held a record keeps
(`captured`)."""


def captured(pid: str) -> str:
    """What a signalled process's stdout and stderr held where each is a file, neither a pipe nor a
    terminal: its last `CAPTURED_BYTES`, read through /proc while its handler holds it, the file's type read
    before it is opened. pytest's fd capture holds a test's output, a native library's fatal message among
    it, in a file the process's death removes unread (train 1583, 2026-12-01: an XLA worker's abort left no
    diagnostic in the run's output, faulthandler's alone, written to pytest's own stderr)."""
    said = []
    for fd, stream in ((1, "stdout"), (2, "stderr")):
        held = Path(f"/proc/{pid}/fd/{fd}")
        try:
            if not stat.S_ISREG(held.stat().st_mode):
                continue
            target = os.readlink(held)
            with held.open("rb") as file:
                size = os.fstat(file.fileno()).st_size
                file.seek(max(0, size - CAPTURED_BYTES))
                text = file.read(CAPTURED_BYTES).decode(errors="replace")
        except OSError as error:
            said.append(f"== its {stream} could not be read: {error}\n")
            continue
        said.append(f"== its {stream}, a file ({target}): its last {len(text)} of {size} bytes\n{text}\n")
    return "".join(said)


def collect(pipe: Path, done: Path, stacks: Path, spy: Path) -> None:
    """The collector: each process that writes `<pid> <signal>` to `pipe` as a signal ends it (`SHIM`) gets
    every thread's stack read (`read`), every native frame's address located (`addresses`) and what its stdout
    and stderr held where those are files (`captured`), appended to `stacks`; once that record is closed, its
    own mark of the process, `done/read.<pid>` or `done/unread.<pid>` (`Capture.evidence`); then
    `done/done.<pid>`, its word that it may die. Opened for reading and writing, so the pipe never reads its
    end between writers."""
    with open(os.open(pipe, os.O_RDWR), encoding="ascii", errors="replace") as said:
        (done / "ready").touch()
        for line in said:
            began = time.monotonic()
            parts = line.split()
            if len(parts) != 2 or not all(part.isdigit() for part in parts):
                continue
            pid, signum = parts
            frames, held = read(pid, spy, began)
            where, _ = addresses(pid, spy, began)
            output = captured(pid)
            with stacks.open("a") as out:
                at = time.strftime("%H:%M:%SZ", time.gmtime())
                header = HELD if held else UNREAD
                out.write(f"== process {pid} ended by signal {signum} ({at}): {header}\n"
                          f"{frames}\n{where}\n{output}")
            # The collector's own mark of how it read the process (`Capture.evidence`), made only once the
            # process's record is written and closed: a collector stopped before then leaves it seen and
            # unread.
            (done / f"{'read' if held else 'unread'}.{pid}").touch()
            (done / f"done.{pid}").touch()


if __name__ == "__main__":
    if sys.argv[1:2] == ["collect"]:
        collect(*map(Path, sys.argv[2:6]))
        sys.exit(0)
    if sys.argv[1:2] == ["located"]:
        print(located(int(sys.argv[2])), end="")
        sys.exit(0)
    # A check of the capture where it runs: a child that aborts, its stacks printed.
    capture = Capture(Path(sys.executable).with_name("py-spy"))
    print(capture.why or "armed")
    subprocess.run([sys.executable, "-c", "import faulthandler, os; faulthandler.enable(); os.abort()"],
                   env={**os.environ, **capture.variables}, check=False)
    print(capture.stacks())
