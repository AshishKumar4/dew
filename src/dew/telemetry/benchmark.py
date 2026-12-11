"""Wall-clock timing of calls: `samples`, which every benchmark tool in Dew measures independent
calls with, `carried`, which times calls that carry a state from one to the next, `benchmark`,
which lays out many calls' timings as a table, and `compared`, which reads two calls against each
other by their paired ratio; a GPU call's own kernels' device time, as CUPTI reads it
(`device_time`), which the kernel tuner and the kernel benchmarks read; the process's resident
memory as the kernel counts it page by page (`resident_memory`) and the most a region holds
(`resident_peak`), which the memory benchmarks read; and
`exclusive_window`, which holds a job's measured region alone on its node's GPUs where a node's
session runs the job.

A run is timed from the call to the moment its output is ready on the devices
(`jax.block_until_ready`), so an asynchronous dispatch is timed as the work it
starts, and reading the output back to the host is not timed. The warm-up runs,
which compile what the call traces, are not kept. The caller passes what is
timed, a jitted function bound to its inputs: nothing is jitted here.
"""

from __future__ import annotations

import contextlib
import ctypes
import dataclasses
import functools
import html
import math
import os
import re
import runpy
import select
import statistics
import threading
import time
import uuid
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew import _environment

if TYPE_CHECKING:
    from dew.telemetry import hlo


@dataclasses.dataclass(frozen=True)
class Benchmark[T]:
    """What `benchmark` measured: each call's timed runs in seconds, in order, and its last output.

    `table()` and a notebook's display show each call's median. Labels that are all pairs,
    `(row, column)`, lay out as a grid of rows by columns, a sampler against its step counts say.
    """

    seconds: Mapping[Hashable, tuple[float, ...]]
    outputs: Mapping[Hashable, T]

    def median(self, label: Hashable) -> float:
        return statistics.median(self.seconds[label])

    def _grid(self) -> tuple[list[str], list[tuple[str, list[float | None]]]]:
        """The column names and each row's medians: a grid for pair labels, one column otherwise."""
        labels = list(self.seconds)
        pairs = [label for label in labels if isinstance(label, tuple) and len(label) == 2]
        if labels and len(pairs) == len(labels):
            rows = list(dict.fromkeys(row for row, _ in pairs))
            columns = list(dict.fromkeys(column for _, column in pairs))
            return [str(column) for column in columns], [
                (str(row), [self.median((row, column)) if (row, column) in self.seconds else None
                            for column in columns]) for row in rows]
        return ["median"], [(str(label), [self.median(label)]) for label in labels]

    def _cells(self) -> tuple[list[str], list[tuple[str, list[str]]]]:
        """The grid's medians written in one unit: milliseconds, or seconds once any reaches ten."""
        columns, rows = self._grid()
        known = [value for _, values in rows for value in values if value is not None]
        scale, unit = (1.0, "s") if known and max(known) >= 10 else (1000.0, "ms")
        return columns, [(name, ["" if value is None else f"{value * scale:,.1f} {unit}" for value in values])
                         for name, values in rows]

    def table(self) -> str:
        """The medians as aligned plain text, one row a label (or a row of pair labels)."""
        columns, rows = self._cells()
        first = max([len(name) for name, _ in rows] + [0])
        widths = [max([len(column)] + [len(values[index]) for _, values in rows])
                  for index, column in enumerate(columns)]
        def line(name: str, cells: list[str]) -> str:
            return f"{name:<{first}}" + "".join(f"  {cell:>{width}}" for cell, width in zip(cells, widths,
                                                                                            strict=True))

        return "\n".join([line("", columns), *(line(name, values) for name, values in rows)])

    def _repr_html_(self) -> str:
        columns, rows = self._cells()
        head = "".join(f"<th>{html.escape(column)}</th>" for column in columns)
        body = "".join(f"<tr><th>{html.escape(name)}</th>" + "".join(
            f'<td style="text-align:right">{html.escape(value)}</td>' for value in values) + "</tr>"
            for name, values in rows)
        return f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{body}</tbody></table>"

    def __str__(self) -> str:
        return self.table()


_SMAPS_NON_ADDITIVE = frozenset({b"KernelPageSize", b"MMUPageSize"})


def resident_memory(proc: Path | None = None) -> dict[str, int]:
    """This process's resident memory as the kernel counts it page by page, /proc/self/smaps_rollup's
    fields (Rss, Anonymous, Pss_File, Swap, ...), falling back to summing /proc/self/smaps' additive
    counters where smaps_rollup is absent (omitting per-VMA page sizes and rollup-only Pss_* breakdowns),
    each in bytes under the kernel's names: a walk of its page tables, exact where /proc/self/status's
    running counters (VmRSS, RssAnon) lag the pages just written, since Linux 6.2 by a batch for each
    CPU the writing threads ran on, on a machine of many CPUs tens of MiB (a 31 MB tree held home read
    as 9 MB, train 742). A benchmark keeps the fields and unit it reports; the most a region holds is
    `resident_peak`'s."""
    try:
        smaps_bytes = (Path("/proc/self/smaps_rollup").read_bytes() if proc is None
                       else (proc / "smaps_rollup").read_bytes())
        skipped: frozenset[bytes] = frozenset()
    except FileNotFoundError:
        smaps_bytes = (Path("/proc/self/smaps").read_bytes() if proc is None
                       else (proc / "smaps").read_bytes())
        skipped = _SMAPS_NON_ADDITIVE
    fields: dict[str, int] = {}
    for line in smaps_bytes.splitlines():
        name, sep, value = line.partition(b":")
        if not sep or not name[:1].isalpha() or b" " in name or not name.isascii() or name in skipped:
            continue
        match value.split():
            case [amount, b"kB"] if amount.isdigit():
                key = name.decode("ascii")
                fields[key] = fields.get(key, 0) + int(amount) * 1024
    return fields


class _Mallinfo2(ctypes.Structure):
    """glibc's `struct mallinfo2` (malloc.h), its fields in bytes."""
    _fields_: ClassVar = [(name, ctypes.c_size_t) for name in (
        "arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks", "uordblks", "fordblks",
        "keepcost")]


def allocated_memory() -> dict[str, int]:
    """The bytes glibc's allocator holds allocated, in every arena and every mapped chunk (`mallinfo2`'s
    `uordblks` and `hblkhd`), as `Allocated`: NumPy's arrays and XLA CPU's buffers, a tensor read home
    among them, live however their pages were come by. Resident pages (`resident_memory`) do not count
    what the allocator serves from pages freed earlier in the process: a tree held home after an
    identical one was freed rose by under a fiftieth of itself (rows 5266, 5562)."""
    mallinfo2 = ctypes.CDLL(None).mallinfo2
    mallinfo2.restype = _Mallinfo2
    counts = mallinfo2()
    return {"Allocated": counts.uordblks + counts.hblkhd}


def _memory() -> dict[str, int]:
    """The process's memory as `resident_peak` reads it: its resident pages (`resident_memory`) and the
    bytes its allocator holds (`allocated_memory`)."""
    return {**resident_memory(), **allocated_memory()}


@dataclasses.dataclass
class ResidentPeak:
    """What `resident_peak` read of the process's memory (`resident_memory`'s fields and
    `allocated_memory`'s): at the block's start (`before`), and the most of each field it saw within it
    (`most`), whole once the block ends."""

    before: dict[str, int]
    most: dict[str, int]

    def rise(self, field: str = "Rss") -> int:
        """How far `field` rose above the block's start at its most."""
        return self.most[field] - self.before[field]


@contextlib.contextmanager
def resident_peak(interval: float = 0.002) -> Iterator[ResidentPeak]:
    """The process's memory, its resident pages read exactly (`resident_memory`) and the bytes its
    allocator holds (`allocated_memory`), at the block's start and the most of each field within it
    (`ResidentPeak`), read every `interval` seconds on a thread of its own and once as the block ends,
    however it ends: a region's high-water, which the kernel's own (VmHWM) keeps for the process's whole
    life alone. What the region holds for less than an interval may be missed."""
    before = _memory()
    peak = ResidentPeak(before, dict(before))
    finished = threading.Event()

    def held() -> None:
        now = _memory()
        peak.most.update({name: max(peak.most.get(name, value), value) for name, value in now.items()})

    def sample() -> None:
        while not finished.wait(interval):
            held()

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    try:
        yield peak
    finally:
        finished.set()
        sampler.join()
        held()


def largest_difference(left, right) -> float:
    """The largest elementwise difference between two pytrees of arrays, in fp32: how far one
    implementation's outputs sit from another's."""
    return max(float(jnp.max(jnp.abs(a.astype(jnp.float32) - b.astype(jnp.float32))))
               for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True))


class KernelTime(NamedTuple):
    """One kernel a call launched and its device time, as CUPTI read it (`DeviceTime.kernels`)."""

    name: str
    milliseconds: float


class CuptiHeld(RuntimeError):
    """CUPTI's one subscription is another subscriber's, a profile capture's or Nsight's, so no device
    time is read (`device_time`): the kernel tuner keeps a launch's derived config until a later compile,
    and a benchmark reports it."""


EVICTION_BYTES = 256 << 20
"""The bytes an eviction reads (`eviction`, `behind`): over twice the L2 of every GPU Dew targets (an
H100's 50 MB, a B200's 126 MB), so a read of them leaves none of a timed call's operands in it."""


def eviction() -> jax.Array:
    """The buffer an eviction reads: `EVICTION_BYTES` of zeros, on the default device; on a TPU none (an
    empty buffer): an eviction empties a GPU's L2, and Dew states no TPU cache a call's operands stay warm in
    between its runs, so a TPU's call runs as it is (`behind`)."""
    if jax.default_backend() == "tpu":
        return jnp.zeros(0, jnp.float32)
    return jnp.zeros(EVICTION_BYTES // 4, jnp.float32)


EVICTION_KERNEL = "dew_eviction"
"""The name of the one kernel an eviction reads its buffer by (`evicting_read`), which no call's kernel takes,
so a timing leaves it out by name (`DeviceTime.behind`): a call's own sum is named as an XLA sum of the buffer
would be (a B200's read of 512 MiB timed at 4.9 us, its own sum's kernel left out with the eviction's)."""

EVICTION_BLOCK = 4096
"""The elements of the buffer each program of the eviction's kernel reads (`evicting_read`)."""


def evicting_read(evicting: jax.Array) -> jax.Array:
    """Every element of `evicting` read by one kernel of its own name (`EVICTION_KERNEL`), each of its
    programs summing its block into its element of the result."""
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import triton as pltriton

    from dew.nn.kernels.launches import pallas_call

    def summed(block, total):
        total[...] = jnp.sum(block[...], keepdims=True)

    blocks = evicting.size // EVICTION_BLOCK
    return pallas_call(summed, out_shape=jax.ShapeDtypeStruct((blocks,), jnp.float32), grid=(blocks,),
                       in_specs=[pl.BlockSpec((EVICTION_BLOCK,), lambda i: (i,))],
                       out_specs=pl.BlockSpec((1,), lambda i: (i,)), name=EVICTION_KERNEL,
                       compiler_params=pltriton.CompilerParams())(evicting)


def behind(call: Callable) -> Callable:
    """The program that runs `call(*args)` behind an eviction, a read of `evicting` (`eviction`,
    `evicting_read`): called as `(evicting, args)`, the call waits for the read (an optimization barrier)
    and both outputs are returned, so the compiler keeps it. A timing that needs its operands out of the
    cache times this program and leaves the read's kernel out (`DeviceTime.behind`): CUPTI reads a call
    after an untimed run of it, which refills a cache an eviction run before the call emptied."""
    def run(evicting, args):
        if not evicting.size:  # a TPU's (`eviction`)
            return evicting, call(*args)
        evicted, args = jax.lax.optimization_barrier((evicting_read(evicting), args))
        return evicted, call(*args)
    return run


class NoKernels(ValueError):
    """A call CUPTI read none of its own kernels of (`DeviceTime`), whose time would read as zero."""


class Ungraphed(ValueError):
    """A jitted call timed in a process whose XLA:GPU runs programs as command buffers (`DeviceTime.kernels`):
    CUPTI does not record a command buffer's conditional node's taken branch (a B32 decode's attention on an
    RTX PRO 6000 read 1.47 ms with command buffers, its reduces alone, and 4.27 ms without, G4-LF-2), and on
    an A100 a measured call after a run of recurrence calls failed outright with them ("Failed to check
    stream capturing status", none without, the same calls memcheck-clean: row 4880). A timed call runs as a
    program compiled without them (`options_of(UNGRAPHED_FLAG)`), or in a process that runs none
    (`UNGRAPHED_FLAG`): a call compiled already (a `jax.stages.Compiled`) is refused in one that runs
    them."""


UNGRAPHED_FLAG = "--xla_gpu_enable_command_buffer="
"""The XLA_FLAGS entry of a process that runs no command buffers (`Ungraphed`), stated here, as this module
loads into a timing worker beside any tree's Dew (tools/timing.py's `instrument`), the one statement of it a
program's options read too (`options_of`)."""


@functools.cache
def _lexer() -> dict:
    """Dew's XLA flag lexer (src/dew/_xla_flags.py) beside this file, its names as running it leaves them
    (`runpy.run_path`): the instrument loads by its path into an arm's process, whose Dew may be a checkout
    that states none (row 12063)."""
    return runpy.run_path(str(Path(__file__).resolve().parents[1] / "_xla_flags.py"))


def options_of(flags: str) -> dict[str, str]:
    """The XLA options `flags`, in XLA_FLAGS' form, name: a program compiled with them runs as a process
    given them does (`UNGRAPHED_FLAG`'s, `dew.nn.kernels.options.UNGRAPHED_OPTIONS`)."""
    return dict(token.removeprefix("--").split("=", 1) for token in flags.split())


def graphs() -> bool:
    """Whether this process's XLA:GPU may run programs as command buffers: unless its XLA_FLAGS leave it
    none, each occurrence of the flag taken in turn as XLA's parser takes it (a list of kinds replacing the
    one before it, a list of `+KIND`s and `-KIND`s amending it), XLA's defaults where no list is given. Read
    here, not through `dew._devices`: the instrument loads by its path into an arm's process, whose Dew may be
    a checkout that states none of its own reader (row 12063: an older baseline raised ImportError)."""
    name = UNGRAPHED_FLAG.removesuffix("=")
    kinds: set[str] | None = None
    for named, span in _lexer()["spans"](os.environ.get("XLA_FLAGS", "")):
        if named != name:
            continue
        value = _lexer()["value"](named, span)
        listed = [kind.strip().upper() for kind in value.split(",") if kind.strip()]
        if not (listed and all(kind[0] in "+-" for kind in listed)):
            kinds = set(listed)
        elif kinds is not None:  # amending XLA's defaults leaves some kind running
            for kind in listed:
                (kinds.add if kind[0] == "+" else kinds.discard)(kind[1:])
    return kinds is None or bool(kinds)


class DeviceTime:
    """The device time of each GPU call `device_time`'s session reads: its own kernels' as CUPTI times
    them, from their start to their end on the device, which no host dispatch or other process's work
    enters. The caller composes the operands each call reads and the statistic it reports.

    CUPTI reads a call after running it once untimed (Mosaic GPU's profiler warms what it times), so a
    call is timed warm; one timed out of the cache runs behind an eviction in one program (`behind`)."""

    def __init__(self, cupti):
        self._cupti = cupti
        self._subscribed = False
        self._joined: dict[tuple[Callable, bool], Callable] = {}
        self._evicting: jax.Array | None = None

    def kernels(self, fn: Callable, *args, evicted: bool = False) -> tuple[KernelTime, ...]:
        """Each kernel one call of `fn(*args)` launched, in launch order, with its device milliseconds,
        once its output is ready. A call that launched none is refused (`NoKernels`): its time would read
        as zero. In a process that runs command buffers (`graphs`), which CUPTI does not read whole, the
        call runs as one program compiled without them (`program`), and a call compiled already (a
        `jax.stages.Compiled`) is refused (`Ungraphed`). `evicted` runs the call behind the session's
        eviction in one such program (`behind`), its kernels left out, so its operands are read from memory,
        not the cache."""
        if evicted:
            if self._evicting is None:
                self._evicting = eviction()
            return self.behind(self.program(fn, evicted=True), self._evicting, *args)
        if not graphs():
            return self._read(fn, *args)
        if isinstance(fn, jax.stages.Compiled):
            raise Ungraphed(f"{fn} was compiled to run as this process's command buffers, which CUPTI does "
                            f"not read whole: set XLA_FLAGS={UNGRAPHED_FLAG} "
                            "before JAX starts, or time the function it compiles")
        return self._read(self.program(fn, evicted=False), *args)

    def program(self, fn: Callable, evicted: bool) -> Callable:
        """`fn`'s timed program (`kernels`): its call, behind an eviction where `evicted` (`behind`), compiled
        without command buffers (`dew.nn.kernels.options.UNGRAPHED_OPTIONS`), once a session."""
        if (fn, evicted) not in self._joined:
            from dew.nn.kernels.options import UNGRAPHED_OPTIONS, owned_program

            self._joined[fn, evicted] = owned_program(behind(fn) if evicted else fn, step=UNGRAPHED_OPTIONS)
        return self._joined[fn, evicted]

    def behind(self, program: Callable, evicting: jax.Array, *args) -> tuple[KernelTime, ...]:
        """The kernels of one call of `program`, a call run behind a read of `evicting` (`behind`,
        compiled by its caller: the kernel tuner compiles one a config), but the read's own, which its name
        gives (`EVICTION_KERNEL`). A call none of whose own CUPTI read is refused (`NoKernels`)."""
        timed = tuple(kernel for kernel in self._read(program, evicting, args)
                      if EVICTION_KERNEL not in kernel.name)
        if not timed:
            raise NoKernels(f"{program} launched no kernel CUPTI timed apart from its eviction's")
        return timed

    def seconds(self, fn: Callable, *args, evicted: bool = False) -> float:
        """One call's device seconds, its kernels' summed (`kernels`)."""
        return sum(kernel.milliseconds for kernel in self.kernels(fn, *args, evicted=evicted)) / 1e3

    def _read(self, fn: Callable, *args) -> tuple[KernelTime, ...]:
        """CUPTI's reading of one call (`kernels`), refusing a call of no kernel, and refusing before it
        subscribes where this process's own profile capture holds CUPTI (`dew.telemetry.profile`'s
        `active_profile`): what CUPTI raises there is the extension's to word, and on a GH200 the CUDA
        plugin's Mosaic GPU extension (jax 0.12.2.post10) raised every error of its CUPTI calls as an
        untranslated nanobind SystemError, its words lost (row 15015)."""
        from dew.telemetry.profile import active_profile

        if (capture := active_profile()) is not None:
            raise CuptiHeld(f"this process's profile capture ({capture.directory}) holds CUPTI's one "
                            "subscription: read device time outside it, or read the capture's kernels")
        # Each read subscribes CUPTI, which only a finalizing read detaches from the process (`_detach`),
        # whether this one reads, launches nothing or fails.
        self._subscribed = True
        try:
            _, read = self._cupti.measure(fn, aggregate=False)(*args)
        except RuntimeError as error:
            if "another subscriber" in str(error):
                raise CuptiHeld(str(error)) from error
            raise
        if not read:
            raise NoKernels(f"{fn} launched no kernel CUPTI timed, so it has no device time")
        return tuple(KernelTime(name, milliseconds) for name, milliseconds in read)

    def _detach(self) -> None:
        """Detach CUPTI from the process with a finalizing read of a call that runs nothing, so a profiler
        can subscribe after and no call of the caller's runs again; a session that read nothing, or whose
        subscription another holds (`CuptiHeld`), has nothing to detach."""
        from jax.experimental.mosaic.gpu import profiler

        if not self._subscribed:
            return
        try:
            profiler.Cupti().measure(_nothing, aggregate=False)()
        except RuntimeError as error:
            if "another subscriber" not in str(error):
                raise


def _nothing() -> None:
    """A call that launches no kernel, which a session's finalizing read runs (`DeviceTime._detach`)."""


class CaptureHeld(CuptiHeld):
    """The profiler's one capture is another's (a run's `jax.profiler` trace), so a TPU's call is read
    nowhere (`TpuTime`): a TPU's `CuptiHeld`, which the kernel tuner and a benchmark take alike."""


class AmbiguousCapture(NoKernels):
    """A TPU call whose ops a capture does not tell apart (`tpu_ops`): its program ran more than once while
    it ran, or which program or devices it ran on cannot be named. It times nothing, as a call of no kernel
    does (`NoKernels`)."""


def tpu_ops(directory: str | Path, devices: Iterable[int], module: str, *, annotation: str,
            instructions: Mapping[str, str]) -> tuple[KernelTime, ...]:
    """The ops one call of the program `module` names ran on the TPU `devices` (their ids), as the newest
    capture under `directory` holds them (`dew.telemetry.trace.device_events`): its one run on each device
    (an `XLA Modules` event of its name, `jit_run` or `jit_run(7)`, a TPU's run naming its program so), the
    one the host enqueued within the call's `annotation` (`trace.enqueued`: its run id, which no identity of
    an executable JAX states gives, and a same-named executable's run does not carry), and
    every op within that run's span on the device's `XLA Ops` line, each its device milliseconds. A TPU core
    runs one program at a time, so the ops inside a run's span are its own: a v5e's XProf names a run's
    program in its name alone and its ops state none; a run stating its program by stat takes the
    ops stating it, no host transfer. Either way, each op inside the run is read as the instruction of the
    call's module it names (`instructions`, each instruction's opcode by name as it runs, `_opcodes`: a
    generic async op's its wrapped op's; an op's name the instruction's, or its HLO text, `%name = ...`,
    `_opcode_of`): one no instruction of the module names is
    another's, refused (`AmbiguousCapture`), and a run of ops that move data alone (`trace.moves_only`:
    copies, infeeds, outfeeds and collectives that reduce nothing, async or not) times no kernel of the
    call's (`NoKernels`), never scored as its kernels' time. A capture whose runs name no program, or not
    one program on every device, or where another program's run overlaps the call's on a device, or an op
    inside it states another program, is refused (`AmbiguousCapture`). A run its call did not enqueue is no
    run of the call's, whatever its name, so none stands in for one the capture lacks; two runs the call
    enqueued on one device, or another run overlapping the call's, are ambiguous (`AmbiguousCapture`). The
    call ran on every one of `devices`, so a capture holding no run of it, or no op of its run, on any one
    of them holds part of the call and is refused (`NoKernels`), never read as the whole."""
    from dew.telemetry import trace

    # One read of the capture: its runs, its ops and the host's enqueues, each a view of it.
    capture = trace.newest(directory)
    modules, _ = trace.planes_of(capture, "XLA Modules")
    own = re.compile(re.escape(module) + r"(\.\d+)?(\((\d+)\))?")
    launched = trace.enqueued(capture, annotation)
    runs = {device: [run for run in modules.get(f"/device:TPU:{device}", [])
                     if own.fullmatch(run.name) and trace.run_of(run) in launched.get(device, ())]
            for device in sorted(set(devices))}
    if not runs:
        raise NoKernels(f"a call of {module} names no TPU its run is read on")
    if missing := [device for device, each in runs.items() if not each]:
        raise NoKernels(f"the capture under {directory} holds no run of {module} on TPU {missing} of the "
                        f"call's {sorted(runs)}")
    if any(len(each) > 1 for each in runs.values()):
        raise AmbiguousCapture(f"the capture under {directory} holds {module} run more than once on a device "
                               f"of TPU {sorted(runs)}, which no one call's own are told apart from")
    programs = {device: trace.program_of(run) or (found[3] if (found := own.fullmatch(run.name)) else None)
                for device, (run,) in runs.items()}
    if None in programs.values() or len(set(programs.values())) > 1:
        raise AmbiguousCapture(f"{module}'s runs under {directory} name programs {programs}, not the one "
                               "program one call runs on each of its devices")
    planes, _ = trace.planes_of(capture)
    timed = []
    for device, (run,) in runs.items():
        plane = f"/device:TPU:{device}"
        if beside := [other.name for other in modules[plane]
                      if other is not run and other.start_ns < run.end_ns and run.start_ns < other.end_ns]:
            raise AmbiguousCapture(f"{module}'s run under {directory} overlaps {beside} on TPU {device}, so "
                                   "the ops within it are not told apart")
        within = [op for op in planes.get(plane, [])
                  if run.start_ns <= op.start_ns and op.end_ns <= run.end_ns]
        if foreign := [op.name for op in within if trace.program_of(op) not in (None, programs[device])]:
            raise AmbiguousCapture(f"{module}'s run under {directory} holds ops {foreign} of another program "
                                   f"on TPU {device}")
        # A run stating its program by stat has ops stating it too, a host transfer none; a v5e's names it in
        # its name alone, its ops none, each op within its span its own, as the instruction it names.
        stated = trace.program_of(run) is not None
        inside = [op for op in within if not stated or trace.program_of(op) == programs[device]]
        if not inside:
            raise NoKernels(f"{module}'s run under {directory} holds no op on TPU {device} of the call's "
                            f"{sorted(runs)}")
        # Each op the instruction it names, whichever way its run states its program (row 14120: a run of
        # ops stating it by stat was timed whole, transfers alone among them).
        named = [_opcode_of(op.name, instructions) for op in inside]
        opcodes = [opcode for opcode in named if opcode is not None]
        if len(opcodes) < len(named):
            unnamed = [op.name for op, opcode in zip(inside, named, strict=True) if opcode is None]
            raise AmbiguousCapture(f"{module}'s run under {directory} holds ops on TPU {device} no "
                                   f"instruction of its module names: {unnamed}")
        if all(trace.moves_only(opcode) for opcode in opcodes):
            raise NoKernels(f"{module}'s run under {directory} holds transfers alone on TPU {device}: "
                            f"{[op.name for op in inside]}")
        timed += [KernelTime(op.name, op.duration_ns / 1e6) for op in inside]
    return tuple(timed)


def _opcode_of(op: str, instructions: Mapping[str, str]) -> str | None:
    """The opcode of the instruction of `instructions` (opcodes by name) a TPU op's name states: the name
    whole, or, where it is an instruction's HLO text (`%name = ...`, a v5e's XProf's), the name it assigns;
    None for any other label, though its first word name an instruction."""
    if op in instructions:
        return instructions[op]
    assigned = HLO_ASSIGNMENT.match(op)
    return instructions.get(assigned.group(1)) if assigned else None


HLO_ASSIGNMENT = re.compile(r"%([^\s=]+) = ")
"""An HLO instruction's text, its name assigned (`%name = ...`)."""


class TpuTime:
    """The device time of each TPU call `device_time`'s session reads, as `DeviceTime` reads a GPU's: the
    ops its program ran on its devices in its one run, as one profiler capture of the call holds them
    (`tpu_ops`, through Dew's one reading of a capture), each its duration on the device, which no host
    dispatch enters. The call runs once untimed before it, warm as CUPTI reads a GPU's; a capture starts and
    stops a call, a second or so a read. A TPU's call runs unevicted (`eviction`). A call is a compiled
    program called with its dynamic operands, or the one Dew's `OuterProgram` runs (`_program_of`), whose
    module names its runs, read once for a program read again in turn (the tuner's repeats of one config),
    its run the one its call enqueued
    within an annotation of its own (`tpu_ops`' `annotation`); a call of another kind, or whose devices its
    arrays do not name, is refused (`AmbiguousCapture`)."""

    def __init__(self):
        # The last program read and its module's name: no earlier program held past its reads.
        self._named: tuple[jax.stages.Compiled, str, dict[str, str]] | None = None

    def kernels(self, fn: Callable, *args, evicted: bool = False) -> tuple[KernelTime, ...]:
        """The ops one call of `fn(*args)` ran (`tpu_ops`); `evicted` is a GPU's (`DeviceTime.kernels`), whose
        L2 a TPU has none of."""
        del evicted
        return self._read(fn, *args)

    def behind(self, program: Callable, evicting: jax.Array, *args) -> tuple[KernelTime, ...]:
        """The ops of one call of `program`, compiled by its caller to run behind `evicting` (`behind`, which
        a TPU's empty eviction leaves out), called as `DeviceTime.behind` calls it, its arguments one
        tuple."""
        return self._read(program, evicting, args)

    def seconds(self, fn: Callable, *args, evicted: bool = False) -> float:
        """One call's device seconds, its ops' summed (`kernels`)."""
        return sum(op.milliseconds for op in self.kernels(fn, *args, evicted=evicted)) / 1e3

    def _read(self, fn: Callable, *args) -> tuple[KernelTime, ...]:
        """One capture of `fn(*args)` after an untimed call, by Dew's profiler (`dew.telemetry.profile
        .Profiler`: no reports and no HLO, its trace alone read), on the devices the untimed call's output
        is on (its arguments' where it holds no array), its program named by its module."""
        import tempfile

        from dew.telemetry.profile import CaptureOptions, Profiler

        program, call = _program_of(fn, args)
        if self._named is None or self._named[0] is not program:
            self._named = (program, *_module_of(program))
        module, instructions = self._named[1:]
        warm = jax.block_until_ready(call())
        devices = (_devices_of(warm) or _devices_of(args))
        if not devices:
            raise AmbiguousCapture(f"{fn}'s call names no device its arrays are on, so its ops are not told "
                                   "apart from another device's")
        with tempfile.TemporaryDirectory() as directory:
            # Its trace alone read: no live executable's HLO exported beside it.
            profiler = Profiler(directory, options=CaptureOptions().profile_options(hlo=False), reports=False)
            try:
                profiler.start()
            except RuntimeError as error:
                raise CaptureHeld(str(error)) from error
            # The call's enqueue named apart from any other's in the capture (`tpu_ops`' `annotation`).
            annotation = f"dew.tpu_read.{uuid.uuid4().hex}"
            try:
                with profiler.region(annotation):
                    jax.block_until_ready(call())
            finally:
                profiler.stop()
            (capture,) = profiler.captures
            return tpu_ops(capture, devices, module, annotation=annotation, instructions=instructions)


def _devices_of(tree) -> set[int]:
    """The ids of the devices the arrays of `tree` are on."""
    return {device.id for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array)
            for device in leaf.devices()}


def _program_of[R](fn: Callable[..., R], args: tuple) -> tuple[jax.stages.Compiled, Callable[[], R]]:
    """The one executable a TPU call of `fn(*args)` is timed as, and the call that runs it, so the program its
    module names is the one that runs: `fn` itself, compiled (`jax.stages.Compiled`, the kernel tuner's),
    called with its dynamic operands; or the executable Dew's `OuterProgram` `fn` runs for `args`
    (`OuterProgram.resolved`), called on their dynamic part as its own call is (`OuterProgram.invoked`;
    row 14249: tools/benchmark_recurrence.py's jax arms on a TPU). Any other callable is refused
    (`AmbiguousCapture`): a jitted function's call may run no program (under `jax.disable_jit`), and its
    compile takes other operands than its call (static arguments)."""
    from dew.nn.kernels.options import OuterProgram

    if isinstance(fn, jax.stages.Compiled):
        return fn, lambda: fn(*args)
    if isinstance(fn, OuterProgram):
        if jax.config.jax_disable_jit:
            # Its call runs its Python body, no program a capture names.
            raise AmbiguousCapture(f"{fn} runs no program with JIT disabled, so no TPU run of it is timed")
        # The executable its call runs and the operands it takes, its static arguments dropped as its own
        # call drops them (`OuterProgram.resolved`; row 14273).
        executable, dynamic, named = fn.resolved(*args)
        return executable, lambda: fn.invoked(executable, args, {}, *dynamic, **named)
    raise AmbiguousCapture(f"{fn} is no compiled program: a TPU call is timed as one (`jax.stages.Compiled`, "
                           "or the executable an `OuterProgram` runs), called with its dynamic operands")


def _module_of(program: jax.stages.Compiled) -> tuple[str, dict[str, str]]:
    """The module name `program`'s runs carry in a TPU capture (`tpu_ops`), its executable's module's own
    (`instrumentation.hlo_module`, read typed, never printed), and each of its instructions' opcodes by name
    (`dew.telemetry.hlo.instructions`), which its ops name."""
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import hlo_module

    module = hlo_module(program)
    if module is None:
        raise AmbiguousCapture(f"{program} holds no module")
    return module.name, _opcodes(list(hlo.instructions(module)))


def _opcodes(instructions: Sequence[hlo.Instruction]) -> dict[str, str]:
    """Each instruction's opcode by its name as it runs: a generic async op's (`async-start`, `async-update`
    or `async-done`, over a computation holding the op itself, as XLA wraps some collectives,
    `trace.COLLECTIVES`) its wrapped op's, as `<op>-start` or `<op>-done`: the root of the computation it
    calls, as XLA reads it first, else, an update's or a done's that names none, the op of the async
    instruction whose handle it reads (`_Handles`: through tuples, their elements and a loop's state, a
    handle a loop carries); so a run of a generic async all-to-all is the transfer it is
    (`trace.moves_only`). Every other its own."""
    handles = _Handles(instructions)

    def wrapped(each: hlo.Instruction) -> str | None:
        if each.opcode not in _ASYNC:
            return None
        roots = handles.roots
        if (own := next((roots[called] for called in each.called if called in roots), None)) is not None:
            return own.opcode
        producer = handles.made(each.operands[0]) if each.opcode != "async-start" and each.operands else None
        return None if producer is None else wrapped(producer)

    found = {}
    for each in instructions:
        op = wrapped(each)
        found[each.name] = (each.opcode if op is None
                            else f"{op}-start" if each.opcode == "async-start" else f"{op}-done")
    return found


class _Handles:
    """Where a module's values come from (`made`), read through the instructions that only move them, as
    XLA's own async-chain reader follows them (`HloAsyncInstruction`'s): a tuple's elements, an element
    taken from one (`get-tuple-element`), a copy and an optimization barrier of a value (`_FORWARDING`), a
    while loop's state, its body's parameter its initial state and its result its body's root: the async
    instruction an `async-done`'s handle is, however a loop carries it there. Each computation's root by its
    name (`roots`), which a callee's op is read from too (`_opcodes`)."""

    def __init__(self, instructions: Sequence[hlo.Instruction]):
        self.named = {each.name: each for each in instructions}
        self.roots = {each.computation: each for each in instructions if each.root}
        # Each while loop's body by the loop running it (`HloInstruction::while_body`, its first callee).
        self.loops = {each.called[0]: each for each in instructions if each.opcode == "while" and each.called}

    def made(self, name: str, path: tuple[int, ...] = ()) -> hlo.Instruction | None:
        """The instruction whose result `name` is, at its tuple elements' `path` (each a tuple index), or
        None where no instruction that only moves values leads to one."""
        for _ in range(len(self.named) + 1):
            each = self.named.get(name)
            if each is None:
                return None
            if each.opcode == "get-tuple-element" and each.operands:
                name, path = each.operands[0], (each.proto.tuple_index, *path)
            elif each.opcode == "tuple" and path and path[0] < len(each.operands):
                name, path = each.operands[path[0]], path[1:]
            elif each.opcode in _FORWARDING and each.operands:
                name = each.operands[0]
            elif each.opcode == "while" and each.called and each.called[0] in self.roots:
                name = self.roots[each.called[0]].name
            elif each.opcode == "parameter" and each.computation in self.loops:
                name = self.loops[each.computation].operands[0]
            else:
                return each if not path else None
        return None


_FORWARDING = ("copy", "opt-barrier")
"""The instructions whose result is their one operand, element for element (`_Handles.made`)."""

_ASYNC = ("async-start", "async-update", "async-done")
"""XLA's generic async ops, each over a computation holding the op it runs (`_opcodes`)."""


@contextlib.contextmanager
def device_time() -> Iterator[DeviceTime | TpuTime]:
    """A session of device timing: on a GPU `DeviceTime`, CUPTI subscribed for each call it reads and
    detached from the process when it ends, however it ends, so a profile capture or Nsight can
    subscribe after (CUPTI takes one subscriber; where another holds it, a read raises `CuptiHeld`), Dew's
    one reader of CUPTI (Mosaic GPU's profiler's `Cupti`); on a TPU `TpuTime`, a capture a call."""
    if jax.default_backend() == "tpu":
        yield TpuTime()
        return
    from jax.experimental.mosaic.gpu import profiler

    session = DeviceTime(profiler.Cupti(finalize=False))
    try:
        yield session
    finally:
        session._detach()


class WindowRefused(RuntimeError):
    """The node's session cannot give the window a job asked for (`exclusive_window`), and says why."""


IN_CREATE, IN_DELETE, IN_MOVED_TO = 0x100, 0x200, 0x80
"""Linux's inotify events for a file made, removed or renamed into a watched directory (`sys/inotify.h`)."""


def _synchronize() -> None:
    """Every device of this process done with the work dispatched to it: each array still held, and one more
    computation on each device, which a GPU runs after the work queued before it on its one compute stream, so
    work whose output was dropped is waited for as well."""
    jax.block_until_ready(jax.live_arrays())
    jax.block_until_ready([jax.device_put(0.0, device) + 0.0 for device in jax.local_devices()])


def _wake(session: str) -> None:
    """A byte to the session's wake FIFO, which has the session read its jobs' windows again."""
    with open(Path(session) / "wake", "wb") as wake:
        wake.write(b"x")


class _Watch:
    """The files of a directory another process writes, watched by inotify so that a wait on one is woken by
    the change, not repeated until it shows."""

    def __init__(self, directory: Path):
        libc = ctypes.CDLL(None, use_errno=True)
        self.fd = libc.inotify_init1(os.O_NONBLOCK | os.O_CLOEXEC)
        if self.fd < 0 or libc.inotify_add_watch(self.fd, os.fsencode(directory),
                                                 IN_CREATE | IN_DELETE | IN_MOVED_TO) < 0:
            raise OSError(ctypes.get_errno(), f"inotify cannot watch {directory}")

    def until(self, done: Callable[[], bool]) -> None:
        """Waits until `done()` holds, looking again at each change to the directory. The watch is made before
        the first look, so no change is missed."""
        while not done():
            select.select([self.fd], [], [])
            os.read(self.fd, 4096)

    def close(self) -> None:
        os.close(self.fd)


@contextlib.contextmanager
def exclusive_window(cores: Iterable[int] | None = None) -> Iterator[None]:
    """The block of a job a node's session runs that is measured alone on the node's GPUs, which the job holds
    exclusively only for the block, not for its whole run. The job writes its request (`$OUT/window`, naming
    `cores`, the CPU cores it measures on, if it names any) and wakes the session (`$SESSION/wake`). The
    session admits no other job from then. Once nothing else runs on the GPUs it makes the job's GPU lock
    exclusive, locks the GPUs' clocks, pins the job's processes to `cores` and every other process it runs off
    them, and writes `$OUT/window.granted`. This waits for that file and synchronizes the device before it
    runs the block. On exit it synchronizes, removes the request, wakes the session and waits until the
    session has put all of it back and removed its grant. A session that cannot give the window (cores that
    are no CPUs of the node or all of them) refuses it, and this raises `WindowRefused`. It asks only where
    the session says the job runs packed and may (`DEW_WINDOW`); a job that holds its GPU for its whole run,
    or runs off a node (a laptop, CI), has the block to itself already, and this does nothing."""
    if _environment.read("DEW_WINDOW") != "1":
        yield
        return
    session = os.environ["SESSION"]
    out = Path(os.environ["OUT"])
    request, granted, refused = out / "window", out / "window.granted", out / "window.refused"
    with contextlib.closing(_Watch(out)) as watch:
        written = out / "window.part"
        written.write_text(",".join(str(core) for core in sorted(cores or ())))
        written.replace(request)
        _wake(session)
        watch.until(lambda: granted.exists() or refused.exists())
        if not granted.exists():
            reason = refused.read_text().strip()
            refused.unlink()
            raise WindowRefused(reason)
        try:
            _synchronize()
            yield
        finally:
            try:
                _synchronize()
            finally:
                request.unlink()
                _wake(session)
                watch.until(lambda: not granted.exists())


def samples[T](fn: Callable[..., T], *args, warmup: int = 3, repeats: int = 10,
               calls: int = 1) -> list[float]:
    """Seconds per call of `fn(*args)`, one sample a synchronized group of
    `calls` calls, after `warmup` groups. With one call a group each sample is
    a call's latency, and its result is released before the next call starts,
    so no two calls' outputs are ever held at once; more calls a group queue
    their dispatches and synchronize once, which measures throughput. The
    caller takes the statistic and units it reports."""
    for _ in range(warmup):
        jax.block_until_ready(fn(*args))
    measured = []
    for _ in range(repeats):
        start = time.perf_counter()
        outputs = fn(*args)
        for _ in range(calls - 1):
            outputs = fn(*args)
        jax.block_until_ready(outputs)
        measured.append((time.perf_counter() - start) / calls)
        del outputs
    return measured


def carried[S](step: Callable[[S], S], state: S, count: int, *, each: bool = False) -> tuple[S, list[float]]:
    """`count` calls of `step`, each handed the state the last returned (a training step's state, a
    decoder's cache), and the seconds they took, with the state the last call returned. With `each`,
    one sample a call, synchronized before the next starts, which times every call alone; otherwise
    one sample the window, its calls dispatched as a run dispatches them and synchronized once at its
    end, which times their throughput. A carried state is never released between calls, so its
    windows are timed apart from `samples`, whose calls are independent. Refuses no call."""
    if count < 1:
        raise ValueError(f"a measured window takes at least one call, not {count}")
    if each:
        seconds = []
        for _ in range(count):
            start = time.perf_counter()
            state = jax.block_until_ready(step(state))
            seconds.append(time.perf_counter() - start)
        return state, seconds
    start = time.perf_counter()
    for _ in range(count):
        state = step(state)
    state = jax.block_until_ready(state)
    return state, [time.perf_counter() - start]


@dataclasses.dataclass(frozen=True)
class Comparison:
    """A call's paired ratios to its reference judged (`judged`): each pair's ratio of the call's seconds to
    the reference's, the median ratio and its interval (`_median_rank`), and the reference against itself
    (its A/A), whose interval is the placement's own noise: a difference is one where `interval` lies apart
    from 1 and outside `alone` (`differs`)."""

    ratios: tuple[float, ...]
    ratio: float
    interval: tuple[float, float]
    alone: tuple[float, float]

    @property
    def differs(self) -> bool:
        """Whether the call's time differs from its reference's: its interval apart from 1 and outside the
        A/A's, so neither chance nor the placement's own noise accounts for it."""
        low, high = self.interval
        return (low > 1 or high < 1) and (low > self.alone[1] or high < self.alone[0])


def _median_rank(count: int, level: float) -> int:
    """The rank k whose k-th smallest and k-th largest of `count` values hold their median with chance at
    least `level`: the largest k with 2 P(Bin(count, 1/2) < k) <= 1 - level, the sign test inverted, which
    holds wherever each value falls on either side of the median as an independent fair coin. Raises
    `ValueError` where no rank does: `count` values hold their median at most at 1 - 2^(1 - count)."""
    allowed = (1 - Fraction(level)) * 2 ** count
    below, rank = 0, 0
    for k in range(1, (count + 1) // 2 + 1):
        below += math.comb(count, k - 1)
        if 2 * below > allowed:
            break
        rank = k
    if rank == 0:
        raise ValueError(f"{count} values hold their median at most at level {1 - 2.0 ** (1 - count):.6g} "
                         f"(their least and greatest), short of {level}: take more of them")
    return rank


def judged(ratios: Sequence[float], alone: Sequence[float], *, level: float = 0.95) -> Comparison:
    """Paired ratios of a call to its reference (each pair's seconds of the call over the reference's), judged
    against the reference's own A/A ratios at `level`: their median and the interval the pairs' order
    statistics give it (`_median_rank`), beside the A/A's, the placement's noise (`Comparison.differs`). The
    one judgment of a time against another: `compared`'s, and the timing harness's windows'
    (tools/timing.py), whose pairs a window's interleaved rounds make. Raises `ValueError` where `ratios` or
    `alone` hold too few pairs to reach an interval at `level`."""

    def bounds(values: Sequence[float]) -> tuple[float, float]:
        rank, ordered = _median_rank(len(values), level), sorted(values)
        return float(ordered[rank - 1]), float(ordered[len(ordered) - rank])

    interval, noise = bounds(ratios), bounds(alone)
    return Comparison(tuple(float(ratio) for ratio in ratios), float(np.median(ratios)), interval, noise)


def compared[T](first: Callable[[], T], second: Callable[[], T], *, pairs: int = 400, warmup: int = 3,
                level: float = 0.95) -> Comparison:
    """`first` against `second`, each timed as `samples` times one call, in `pairs` interleaved pairs whose
    order a fair coin picks each pair (a call that runs second in a pair runs on whatever the first left),
    and `second` against itself in as many pairs, read as the median of each pair's ratio of seconds and
    the interval its pairs' order statistics give it at `level` (`_median_rank`): only paired ratios carry
    from one machine to another, and one-sided runs of an unchanged call moved -0.6% to +0.6% (the kernel
    challenge's measurements, row 3616). The coin makes the A/A's ratios fall above and below 1 as
    independent fair coins, however the timings depend on one another, so its interval holds 1 with chance
    at least `level`, exactly; the pair's holds its median ratio so where its pairs are independent. The
    caller binds each call to fresh inputs where its time depends on its data (a MoE's routing). Raises
    `ValueError` where `pairs` reach no interval at `level`."""
    _median_rank(pairs, level)
    coins = np.random.default_rng()
    for _ in range(warmup):
        jax.block_until_ready(first())
        jax.block_until_ready(second())

    def timed(call: Callable[[], T]) -> float:
        start = time.perf_counter()
        jax.block_until_ready(call())
        return time.perf_counter() - start

    def paired(left: Callable[[], T], right: Callable[[], T]) -> np.ndarray:
        ratios = []
        for flipped in coins.integers(0, 2, pairs):
            if flipped:
                right_seconds, left_seconds = timed(right), timed(left)
            else:
                left_seconds, right_seconds = timed(left), timed(right)
            ratios.append(left_seconds / right_seconds)
        return np.asarray(ratios)

    ratios = paired(first, second)
    return judged(ratios.tolist(), paired(second, second).tolist(), level=level)


def benchmark[T](calls: Mapping[Hashable, Callable[[], T]], *, warmup: int = 1,
                 repeats: int = 3) -> Benchmark[T]:
    """Time each of `calls`, in order, `repeats` times after `warmup` untimed runs (`samples`), and
    return the runs' seconds and each call's last output (`Benchmark`); no two of a call's outputs
    are held at once. Raises `ValueError` for no timed run or a negative warm-up."""
    if repeats < 1 or warmup < 0:
        raise ValueError(f"a benchmark times at least one run after none or more warm-ups, not "
                         f"repeats={repeats} and warmup={warmup}")
    seconds: dict[Hashable, tuple[float, ...]] = {}
    outputs: dict[Hashable, T] = {}
    for label, call in calls.items():
        ran = 0

        def kept(label=label, call=call):
            # The last run's output stays: `samples` releases each one before the next run.
            nonlocal ran
            ran += 1
            output = call()
            if ran == warmup + repeats:
                outputs[label] = output
            return output

        seconds[label] = tuple(samples(kept, warmup=warmup, repeats=repeats))
    return Benchmark(seconds, outputs)


__all__ = ["EVICTION_BYTES", "Benchmark", "Comparison", "CuptiHeld", "DeviceTime", "KernelTime", "NoKernels",
           "ResidentPeak", "WindowRefused", "behind", "benchmark", "carried", "compared", "device_time",
           "eviction", "exclusive_window", "resident_memory", "resident_peak", "samples"]
