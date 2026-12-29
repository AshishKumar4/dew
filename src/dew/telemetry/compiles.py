"""JAX's events of a trace, a lowering and a backend compile, and their one listener in this process: the
blocks that count the programs jitted functions need (`Compiles`) and the threads held to running loaded
programs alone (`executable_only`)."""

import contextlib
import contextvars
import inspect
import os
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, NamedTuple, Self

import jax

from dew import _cache, _xla_flags
from dew._interrupts import interrupts_held
from dew._records import scoped


def executable_device(executable: jax.stages.Compiled):
    """A device a compiled `executable` targets: a loaded one's first (`communicators.loaded_program`, its
    runtime's, no tree of its rebuilt), else, for one compiled for devices this process has not (a
    compile-only GPU's), its arguments' or results' first placement's, whose reading rebuilds its trees (whose
    nodes may refuse leaves of another kind: a dataclass validating its fields); None where it places
    neither."""
    from dew.communicators import loaded_program

    loaded = loaded_program(executable)
    if loaded is not None and loaded.devices:
        return loaded.devices[0]
    placed = [*jax.tree.leaves(executable.input_shardings), *jax.tree.leaves(executable.output_shardings)]
    return next(iter(placed[0].device_set)) if placed else None


def executable_platform(executable: jax.stages.Compiled) -> str:
    """The backend a compiled `executable` targets ('cpu', 'cuda', 'rocm', 'tpu'), its device's
    (`executable_device`); "none" for one that places none."""
    device = executable_device(executable)
    return "none" if device is None else device.platform


class Took(NamedTuple):
    """The seconds a program's traces and lowerings took, and its compile."""

    lowering: float
    compiling: float


class Span:
    """A compile through Dew's compile point (`dew.nn.kernels.options.OuterProgram`) and the work JAX does
    for it, wherever its context runs (a thread it is copied to among them): the program it compiles
    (`called`, `OuterProgram.called`), whether it traced that program's function (`traced`, `tracing`: not
    run as an earlier process traced it, `dew.nn.kernels.restarts`), whether it built its own executable
    (`built`: compiled or read from JAX's persistent cache, not handed by its fingerprint,
    `dew.nn.kernels.options.taking`), and that executable once compiled (`executable`), which states the
    backend it targets (`platform`). What that work took (`worked`), and what reading a compile from JAX's
    persistent cache saved of it (`saved`)."""

    __slots__ = ("_compiles", "_lowerings", "built", "called", "executable", "saved", "traced")

    def __init__(self, called: str) -> None:
        self.called = called
        self.traced = self.built = False
        self.executable: jax.stages.Compiled | None = None
        self.saved = 0.0
        self._lowerings, self._compiles = list[tuple[float, float]](), list[tuple[float, float]]()

    def heard(self, kind: str, seconds: float) -> None:
        """JAX has just ended a trace, a lowering or a compile of its (`EVENTS`), which took `seconds`."""
        now = time.perf_counter()
        (self._compiles if kind == "compiled" else self._lowerings).append((now - seconds, now))

    @property
    def worked(self) -> Took:
        """What JAX has worked on it here, each moment once: a trace within another is a part of it, and two
        compiles beside each other one stretch. What it waited for a compile's turn is none of it."""
        return Took(_covered(self._lowerings), _covered(self._compiles))

    @property
    def platform(self) -> str | None:
        """The backend its executable targets (`executable_platform`), read where a ledger asks; None before
        it is compiled."""
        return None if self.executable is None else executable_platform(self.executable)


class Owner:
    """A block whose work JAX's events are told by (`owning`): equal to itself alone."""


_SPAN: contextvars.ContextVar[Span | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_span", default=None))
_OWNER: contextvars.ContextVar[Owner | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_owner", default=None))


def spanning(called: str) -> contextlib.AbstractContextManager[Span]:
    """Within the block, the work JAX does in this context is the compile of the program `called` the
    `Span` it yields stands for: each program a block hears there carries it (`Program.span`). Dew's
    compile point opens one for exactly the span of a compile (`OuterProgram._compiled_digested`)."""
    return spanned(Span(called))


@contextlib.contextmanager
def spanned(span: Span) -> Iterator[Span]:
    """`spanning` for a `span` whose program is lowered in one block and compiled in another, beside others
    (`dew.nn.kernels.options.compiled_together`)."""
    _listening()
    with scoped(_SPAN, span):
        yield span


class Making:
    """What the programs of a block take to make (`making`)."""

    __slots__ = ("_began", "_spared", "ended")

    def __init__(self) -> None:
        self._began, self._spared = time.perf_counter(), list[float]()
        self.ended: float | None = None

    def spared(self, seconds: float) -> None:
        """Programs of the block were read, which take `seconds` more to make than this process worked on
        it."""
        self._spared.append(max(seconds, 0.0))

    @property
    def seconds(self) -> float:
        """The seconds the block has run for, and those its programs would have taken it had none been
        kept."""
        return (self.ended or time.perf_counter()) - self._began + sum(self._spared)


_MAKING: contextvars.ContextVar[Making | None] = _cache.untraced(
    contextvars.ContextVar("dew_compile_making", default=None))


@contextlib.contextmanager
def making() -> Iterator[Making]:
    """Within the block, what each program compiled here takes to make, though this process only reads it:
    one an earlier process traced and kept (`dew.nn.kernels.restarts`), by what that one's record says, and
    an executable of JAX's persistent cache, by what JAX keeps of its compile. A read's own seconds, a tenth
    of a compile's or less, say nothing of what a program none kept would take."""
    block = Making()
    with scoped(_MAKING, block):
        try:
            yield block
        finally:
            block.ended = time.perf_counter()


def made(programs: Sequence[tuple[Span, Took | None]], threads: int = 1) -> list[Took]:
    """What making each of `programs` takes, now that they are compiled, up to `threads` of them at once:
    what an earlier process that traced it says (its second), else the work done here and what a read of its
    compile saved. The open block hears what of them together this process was spared (`making`)."""
    worked = [span.worked for span, _ in programs]
    took = [here._replace(compiling=here.compiling + span.saved) if kept is None else kept
            for here, (span, kept) in zip(worked, programs, strict=True)]
    if (block := _MAKING.get()) is not None and programs:
        block.spared(_together(took, threads) - _together(worked, threads))
    return took


def _covered(stretches: Sequence[tuple[float, float]]) -> float:
    """The seconds `stretches`, each from when to when, cover, those two share once."""
    covered, until = 0.0, float("-inf")
    for began, ended in sorted(stretches):
        covered, until = covered + max(0.0, ended - max(began, until)), max(until, ended)
    return covered


def _together(programs: Sequence[Took], threads: int) -> float:
    """The seconds `programs` take made together, each lowered in turn and then `threads` compiled at once: no
    less than the longest compile, nor than the threads' even share of them all."""
    compiles = [program.compiling for program in programs]
    return sum(program.lowering for program in programs) + max(*compiles, sum(compiles) / threads)


def tracing() -> None:
    """The compile open in this context (`spanning`), if any, traced its program's function (`Span.traced`):
    what a run of the function a compile point's jit traces states (`dew.nn.kernels.options._fresh`)."""
    if (span := _SPAN.get()) is not None:
        span.traced = True


@contextlib.contextmanager
def owning() -> Iterator[Owner]:
    """Within the block, the work JAX does in this context, and in every context copied from it (a compile
    begun on a thread of its own, a certification's), is the block's own: each program a block hears there
    carries the `Owner` it yields (`Program.owner`), which another block's work, a concurrent run's or
    another thread's own, never does. What a host step's startup and its steps read their own compiles by
    (`dew.training.compiler.HostStartup`, `HostRun`)."""
    owner = Owner()
    with scoped(_OWNER, owner):
        yield owner


def called_name(name: str) -> str:
    """JAX names a trace directly and wraps a backend call in jit(...)."""
    return name[4:-1] if name.startswith("jit(") and name.endswith(")") else name


@dataclass(frozen=True)
class Program:
    """One trace, lowering or backend operation with its caller, thread and compile scope.
    A backend operation can be a persistent cache load, a miss or an uncached compilation."""

    kind: str
    name: str
    seconds: float
    where: str
    thread: str = ""
    span: Span | None = None
    owner: Owner | None = None
    cache: str | None = None

    @property
    def called(self) -> str:
        return called_name(self.name)

    @property
    def built(self) -> bool:
        """Whether it is a backend compile XLA made here, not a program JAX's persistent cache served
        (`cache` "loaded"), whose backend event JAX times alike: what a run compiled ahead makes none of."""
        return self.kind == "compiled" and self.cache != "loaded"


BACKEND = "/jax/core/compile/backend_compile_duration"
EVENTS: Mapping[str, str] = {"/jax/core/compile/jaxpr_trace_duration": "traced",
                              "/jax/core/compile/jaxpr_to_mlir_module_duration": "lowered",
                              BACKEND: "compiled"}
"""JAX's events of a trace, a lowering and a backend compile (`jax.monitoring`'s durations), by what each is.
This module's one listener (`_heard`) hears them for every open `Compiles` and `executable_only` block, and
for the program each is of (`Span`)."""
SAVED = "/jax/compilation_cache/compile_time_saved_sec"
"""JAX's event of a compile read from its persistent cache: the seconds it took the process that kept it, in
whole ones, less the read's own."""

CACHE_EVENTS = {"/jax/compilation_cache/compile_requests_use_cache": "missed",
                "/jax/compilation_cache/cache_hits": "loaded",
                "/jax/compilation_cache/cache_misses": "written"}
"""An eligible request is a miss unless followed by a hit. JAX reports cache_misses only on writes."""

_open: list["Compiles"] = []
"""The `Compiles` blocks open in this process, which `_heard` tells each event."""
_open_lock = threading.Lock()


class ExecutableOnly(RuntimeError):
    """A trace, lowering or compile in a process held to running loaded programs alone (`executable_only`)."""


class _CompileThread(threading.local):
    """The per-thread state of a compile listener."""
    depth = 0
    outcome: str | None = None


class CacheReads:
    """Count JAX cache requests, hits and writes, retaining each thread's pending lookup outcome."""

    def __init__(self):
        self._current = _CompileThread()
        self._lock = threading.Lock()
        self._counts = dict.fromkeys(CACHE_EVENTS.values(), 0)

    def event(self, event: str, **_) -> None:
        if (kind := CACHE_EVENTS.get(event)) is not None:
            with interrupts_held(), self._lock:
                self._counts[kind] += 1
            if kind != "written":
                self._current.outcome = kind

    def take(self) -> str | None:
        outcome = self._current.outcome
        self._current.outcome = None
        return outcome

    def counts(self) -> tuple[int, int, int]:
        """Eligible requests (including pending requests), hits and writes."""
        with interrupts_held(), self._lock:
            return self._counts["missed"], self._counts["loaded"], self._counts["written"]


_reads = CacheReads()
_baseline: tuple[int, int, int] | None = None


def count_compilation_cache() -> None:
    """Start the process's training counters on the first call."""
    global _baseline
    _listening()
    with _listener_lock:
        if _baseline is None:
            _baseline = _reads.counts()


def compilation_cache_counts() -> dict[str, float]:
    """Historical training totals count cache loads and writes, excluding misses below the write threshold."""
    baseline = _baseline
    _, hits, writes = _reads.counts()
    _, before, saved = baseline or (0, hits, writes)
    return {"train/cache_hits": float(hits - before), "train/cache_misses": float(writes - saved)}


def _heard(event: str, duration_secs: float, **metadata: str | int) -> None:
    """`EVENTS`' one listener: an event is told to every open `Compiles`, as JAX records it once the work is
    done, and then raises `ExecutableOnly` on a thread within `executable_only`. It is told under the lock a
    block closes under, so a block closes once the events told to it are held."""
    span = _SPAN.get()
    if event == SAVED and span is not None:
        span.saved += max(duration_secs, 0.0)
    kind = EVENTS.get(event)
    if kind is None:
        return
    if span is not None:
        span.heard(kind, duration_secs)
    cache = _reads.take() if kind == "compiled" else None
    with _open_lock:
        for compiles in _open:
            compiles.heard(kind, duration_secs, metadata, cache)
    if _cache.in_executable_only():
        raise ExecutableOnly(f"{event} in a process held to loaded programs alone (executable_only): a "
                             "program compiled ahead was missing, or code traced around it")


_listener_lock = threading.Lock()
_listener: list[bool] = []
"""Whether `_heard` is registered with JAX, which appends a listener each time it is given one."""


def _listening() -> None:
    """`_heard` registered with JAX once a process, however many threads first open a block at once."""
    with _listener_lock:
        if not _listener:
            jax.monitoring.register_event_listener(_reads.event)
            jax.monitoring.register_event_duration_secs_listener(_heard)
            _listener.append(True)


@contextlib.contextmanager
def executable_only() -> Iterator[None]:
    """Within the block, on this thread, a trace, a lowering or a backend compile raises `ExecutableOnly` as
    JAX records it (`EVENTS`), and a loaded program (`dew.training.ahead.AheadPrograms.loaded`) runs: a GPU
    node measuring programs compiled ahead stops where one is missing (ledger 2716). JAX records an event as
    its step ends, so this stops a run, not the step itself; that no compile ran anywhere in a run, children
    included, is its compilers' own dumps left empty (`dumps`, `compiled_in`)."""
    _listening()
    with _cache.enter_executable_only():
        yield


class Compiles:
    """Record JAX trace and backend events for one function, or all functions when given None."""

    COUNTED: ClassVar[frozenset[str]] = frozenset({"traced", "compiled"})
    """The kinds of `EVENTS` it holds a program for."""

    def __init__(self, name: str | None) -> None:
        self.name = name
        self.programs: list[Program] = []
        """Each program it heard, in the order they were needed."""

    @property
    def seconds(self) -> list[float]:
        """Each compiled program's seconds, in the order they were needed."""
        return [program.seconds for program in self.programs if program.kind == "compiled"]

    @property
    def count(self) -> int:
        return len(self.seconds)

    def __enter__(self) -> Self:
        _listening()
        with _open_lock:
            _open.append(self)
        return self

    def __exit__(self, *_) -> None:
        with _open_lock:
            _open.remove(self)

    def heard(self, kind: str, duration_secs: float, metadata: Mapping[str, str | int],
              cache: str | None = None) -> None:
        """An event of kind `kind` (`EVENTS`') that took `duration_secs`, as JAX's metadata names it, a
        compile's read of the persistent cache `cache` (`Program.cache`)."""
        function = str(metadata.get("fun_name"))
        named = self.name is None or self.name in (function, called_name(function))
        if kind in self.COUNTED and named:
            # Its callers' frames walked bare from this one's caller, no source line read for any
            # (`traceback.extract_stack` stats each frame's file and reads its line: up to 0.9 s a step of
            # compile events, row 5556); unbounded, whatever `sys.tracebacklimit` limits a traceback to.
            frame = inspect.currentframe()
            frame = None if frame is None else frame.f_back
            while frame is not None and ("/jax/" in (name := frame.f_code.co_filename) or "/jaxlib/" in name
                                         or name == __file__ or "contextlib" in name):
                frame = frame.f_back
            where = "?" if frame is None else f"{frame.f_code.co_filename}:{frame.f_lineno}"
            self.programs.append(Program(kind, function, duration_secs, where,
                                         threading.current_thread().name, _SPAN.get(), _OWNER.get(), cache))


class Ledger(Compiles):
    """Every JAX trace, lowering and backend event, with its owner and span."""

    COUNTED = frozenset(EVENTS.values())


class Costs(Ledger):
    """Sum JAX and executable loading costs without holding source frames or executable spans."""

    def __init__(self, owner: Owner | None = None) -> None:
        super().__init__(None)
        self.owner = owner
        self.elapsed: dict[str, float] = {}
        self.hits = self.misses = self.built = 0

    def heard(self, kind: str, duration_secs: float, metadata: Mapping[str, str | int],
              cache: str | None = None) -> None:
        if self.owner is not None and self.owner is not _OWNER.get():
            return
        self.elapsed[kind] = self.elapsed.get(kind, 0.) + duration_secs
        if kind == "compiled":
            self.backend_call(duration_secs, metadata, cache)

    def backend_call(self, seconds: float, metadata: Mapping[str, str | int], cache: str | None) -> None:
        self.hits += cache == "loaded"
        self.misses += cache == "missed"
        self.built += cache != "loaded"
        route = "loaded" if cache == "loaded" else "built"
        self.elapsed[route] = self.elapsed.get(route, 0.) + seconds

    @property
    def totals(self) -> dict[str, float]:
        return {**{name + "_seconds": self.elapsed.get(name, 0.) for name in
                   ("traced", "lowered", "compiled", "built", "loaded", "verified", "deserialized")},
                "compiled_programs": self.built, "loaded_programs": self.hits, "missed_programs": self.misses}


@contextlib.contextmanager
def measured(kind: str) -> Iterator[None]:
    """Charge verification and deserialization separately from the backend's own cache events."""
    began = time.perf_counter()
    try:
        yield
    finally:
        seconds = time.perf_counter() - began
        with _open_lock:
            for ledger in _open:
                if isinstance(ledger, Costs):
                    ledger.heard(kind, seconds, {})


DUMP_FLAGS = ("--xla_dump", "--xla_gpu_dump")
"""XLA_FLAGS that decide whether and what XLA dumps, which `dumps` sets for a run alone."""


def dumps(directory: Path, environment: Mapping[str, str]) -> dict[str, str]:
    """`environment` for a run whose every compile, in it or any process it starts from any directory, its
    compilers write under `directory`: XLA's (`--xla_dump_to`, unfiltered, whatever the environment said of
    XLA's dumping) and Mosaic GPU's own (`MOSAIC_GPU_DUMP_TO`, whose PTX-to-cubin compile writes
    nothing of XLA's). A run of programs compiled ahead leaves both empty (`compiled_in`). Refused where
    either cannot be written, as a compiler that cannot write its dump compiles on."""
    root = directory.resolve()
    for part in ("xla", "mosaic"):
        (root / part).mkdir(parents=True, exist_ok=True)
        if (root / part).is_symlink():
            raise ValueError(f"{root / part} is a link, whose writes compiled_in would not read")
        # A file written and removed, as a compiler's dump would be: a full or read-only filesystem refuses
        # it.
        with tempfile.NamedTemporaryFile(dir=root / part, prefix=".written-"):
            pass
    dumping = _xla_flags.appended(environment.get("XLA_FLAGS", ""), f"--xla_dump_to={root / 'xla'}",
                                  dropping=lambda name: name.startswith(DUMP_FLAGS))
    kept = {name: value for name, value in environment.items() if not name.startswith("MOSAIC_GPU_DUMP")}
    return {**kept, "XLA_FLAGS": dumping, "MOSAIC_GPU_DUMP_TO": str(root / "mosaic")}


def compiled_in(directory: Path) -> list[Path]:
    """What the compilers of a run given `dumps(directory, ...)` wrote of the modules they compiled: none
    where nothing compiled. XLA writes each module it compiles before and after its passes
    (`*.before_optimizations*`, `*.after_optimizations*`) beside the rest of its dump, and of an executable a
    run loads compiled (one compiled ahead, one its persistent cache serves) the thunks alone; Mosaic GPU
    writes only what it compiles. Refused where `directory` is not one `dumps` made, or cannot be read,
    never read as empty."""
    root = directory.resolve()
    if linked := [part for part in ("xla", "mosaic") if (root / part).is_symlink()]:
        raise ValueError(f"{root}'s {', '.join(linked)} dump directory is a link, whose writes go unread")
    if missing := [part for part in ("xla", "mosaic") if not (root / part).is_dir()]:
        raise FileNotFoundError(f"{root} holds no {', '.join(missing)} dump directory: dumps made none here")

    def unreadable(error: OSError) -> None:
        raise error

    written = [Path(top) / name for top, _, names in os.walk(root, onerror=unreadable) for name in names]
    xla = root / "xla"
    # XLA names each file of a module's dump `module_<id>.<name>.<what>`: a module compiled is one whose
    # passes it wrote.
    compiled = {path.name.split(".", 1)[0] for path in written if path.parent == xla
                and (".before_optimizations" in path.name or ".after_optimizations" in path.name)}
    return sorted(path for path in written
                  if path.parent != xla or path.name.split(".", 1)[0] in compiled)
