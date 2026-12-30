"""A training step lowered for a CUDA GPU on a host without one.

Dew's Pallas GPU kernels lower to Triton only for a GPU: on a CPU the suite
interprets them, so a kernel whose Triton lowering fails passes every CPU test
and fails the run's first compile on the GPU. `dew.training.ahead.Lowered`
names a CUDA generation, and the run then builds as it would and lowers its
first step as on that GPU: every kernel choice and refusal reads the
generation (`dew.nn.kernels.generation.assumed`), the step traces on an
abstract mesh of that GPU's devices, the mesh JAX's Pallas lowering reads the
GPU from, and lowers for CUDA, which runs every Pallas-Triton lowering in the
step. XLA's own compile of the lowered step, and Triton's of each kernel,
still need the GPU.

A choice keyed on the platform reads `generation.backend()`, the assumed
generation's platform, and takes the GPU's path here. Attention's cuDNN and
FlashAttention calls are CUDA libraries, not Pallas kernels: their trace asks
this host for the library (cuDNN's, the FlashAttention wheel's code for the
target), and a host without it refuses the step (`selection.Unlowerable`,
`attention_kernels.unlowered`) rather than lowering another kernel in their
place, which would not be the GPU's program.
"""

from __future__ import annotations

import functools
import io
import json
import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, NoReturn

import jax

from dew._coordination import agreed, agreed_outcome, agreed_same
from dew._files import Entries, local_directory, swapped
from dew._interrupts import interrupts_held, interrupts_let
from dew._records import JSON, listed, record as read_record
from dew.nn.kernels import generation, refusals, targets
from dew.nn.kernels.generation import Route
from dew.nn.kernels.lowered import KernelCall, compiled_launches, kernel_launches
from dew.telemetry.instrumentation import Launched, launching, sizes

if TYPE_CHECKING:
    from concurrent.futures import Future

    from dew._coordination import Produced
    from dew.training.candidate import ProgramRole
    from dew.training.planning import Planned

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class KernelReport:
    """Which kernels a step runs: each dispatch's decision over the step's trace (`routes`: its choice,
    kernel, the kernel it preferred and why that refused, its site; `generation.routes`) beside its program's
    kernel calls (`calls`: how many of each kernel, its config and the FLOPs it states). A lowering's calls
    are candidates (`kernel_launches`): a Rime composite among them is the launch its trace planned, which
    XLA's Rime pass may still leave to XLA after partitioning (a cuBLAS GEMM in its place); a compiled
    program's are its launches (`launched`, `realized`), each tagged with the composite it was planned as.
    The run log, the run record (`StepCompiled.plan`'s candidates, `StepLaunched`'s launches) and the
    lowering tool (`Lowered.kernels`, tools/kernel_picks.py) read this one report, and the FLOP count sizes
    each call as its `unsized` does (`instrumentation.sizes`)."""

    routes: tuple[Route, ...]
    calls: tuple[tuple[KernelCall, float], ...]
    """Each kernel call the program makes, once, with the times it runs (`kernel_launches`,
    `lowered.compiled_launches`)."""
    launched: bool = False
    """Whether `calls` are a compiled program's launches, or its lowering's candidates."""

    def record(self) -> KernelRecord:
        """Its JSON: each distinct route with its count, and its calls (`launches` where `launched`, else
        `candidates`), each kernel's by the composite it was planned as (`planned`), with its calls, configs,
        stated FLOPs (None where any of its calls states none) and `padded`, the share of its launches' tile
        grids their tails pad, over its calls (`refusals.Launch.padded`; None where any states none), and
        `unsized`, the calls whose work the FLOP count cannot size (`instrumentation.sizes`); a count a loop
        of no static trip count leaves unknown is None, as the FLOP count's is."""
        routes = Counter(self.routes)
        launches: dict[tuple[str, str, str], dict] = {}
        for call, runs in self.calls:
            entry = launches.setdefault((call.kind or "", call.name, call.planned or ""), {
                "kind": call.kind, "name": call.name, "planned": call.planned, "calls": 0.0, "configs": [],
                "flops": 0.0, "padded": 0.0})
            entry["calls"] += runs
            if call.config not in entry["configs"]:
                entry["configs"].append(call.config)
            stated, flops = entry["flops"], call.flops
            entry["flops"] = stated + flops * runs if stated is not None and flops is not None else None
            traced = refusals.called(call)
            share = None if traced is None else traced.padded
            held = entry["padded"]
            entry["padded"] = None if held is None or share is None else held + share * runs
        for entry in launches.values():
            entry["calls"] = int(entry["calls"]) if math.isfinite(entry["calls"]) else None
            if entry["flops"] is not None and not math.isfinite(entry["flops"]):
                entry["flops"] = None
            # The padded share over the kernel's calls, each by its runs.
            padded, calls = entry["padded"], entry["calls"]
            entry["padded"] = padded / calls if padded is not None and calls else None

        def order(counted) -> tuple:
            route, _ = counted
            return route.choice, route.site, route.kernel

        return {"routes": [{**asdict(route), "count": count}
                           for route, count in sorted(routes.items(), key=order)],
                (LAUNCHES if self.launched else CANDIDATES): [launches[key] for key in sorted(launches)],
                "unsized": _known(sum(runs for call, runs in self.calls
                                      if not sizes(call.kind, call.flops)))}

    def summary(self) -> str:
        """One line for the run log (`kernel_summary`)."""
        return kernel_summary(self.record())


KernelRecord = dict[str, JSON]
"""A program's kernels as a run records them (`KernelReport.record`): `routes`, each distinct route with its
count; `launches` (a compiled program's) or `candidates` (a lowering's), each kernel's calls; `unsized`, the
calls the FLOP count cannot size."""

LAUNCHES, CANDIDATES = "launches", "candidates"
"""A record's calls (`KernelReport.record`): a compiled program's launches, or a lowering's candidates."""


def kernel_summary(record: KernelRecord) -> str:
    """One line of a program's kernels from its record (`KernelReport.record`), as the run log and a
    profile's report print it: each kernel's launches (or a lowering's candidates), the Rime composites a
    kernel of another ran in Rime's place, and the dispatches off their preferred kernel."""
    named = LAUNCHES if LAUNCHES in record else CANDIDATES
    entries, routes = (listed(record[name], name, read=read_record, what=f"kernel {name}")
                       for name in (named, "routes"))
    launches = ", ".join(f"{entry['name']} x{'?' if entry['calls'] is None else entry['calls']}"
                         for entry in entries)
    elsewhere = sorted({f"{entry['planned']} by {entry['name']}" for entry in entries
                        if entry.get("planned") and entry["kind"] != "rime"})
    off = sorted({f"{route['choice']}: {route['kernel']} not {route['preferred']}"
                  for route in routes if route["kernel"] != route["preferred"]})
    return (f"{'kernels' if named == LAUNCHES else 'kernel candidates'}: {launches or 'none'}"
            + (f"; planned on Rime, run by another: {'; '.join(elsewhere)}" if elsewhere else "")
            + (f"; off their preferred: {'; '.join(off)}" if off else ""))


def _known(count: float) -> int | None:
    """A count of launches as a record holds it: None where a loop of no static trip count leaves it
    unknown."""
    return int(count) if math.isfinite(count) else None


def kernel_report(routes, *lowered: jax.stages.Lowered) -> KernelReport:
    """The `KernelReport` of a step whose trace reported `routes` and lowered to `lowered`, its one program
    or each of its several (a host step's, each program's launches once a call of it), its calls without
    their kernels' IR, which nothing that reads a report reads: a run keeps the report after it releases
    the program (`planning.Planned.released`)."""
    return KernelReport(tuple(routes), tuple((replace(call, ir=b""), runs) for program in lowered
                                             for call, runs in kernel_launches(program)))


def launched_report(routes, *launched: Sequence[Launched]) -> KernelReport:
    """The `KernelReport` of a step whose trace reported `routes` and whose compiled programs launch
    `launched`, each program's (`instrumentation.launched_calls`): what it runs, each call tagged with the
    Rime composite it was planned as (`lowered.compiled_launches`)."""
    return KernelReport(tuple(routes), tuple(call for each in launched for call in compiled_launches(each)),
                        launched=True)


def realized(report: KernelReport, *compiled: jax.stages.Compiled) -> KernelReport:
    """`report`'s routes beside what `compiled`, the programs its step lowered, launch once compiled
    (`launched_report`), each read by its FLOP count's own read of its module (`instrumentation.launching`),
    waited for: a lowering's Rime candidate run by another kernel shows as what ran it. `report` as it is,
    its lowering's candidates, where a program's launches are unread (Rime's plan, or an executable holding
    no module)."""
    read = [launching(each).result() for each in compiled]
    known = [each for each in read if each is not None]
    return report if len(known) < len(read) else launched_report(report.routes, *known)


class LaunchedStep(NamedTuple):
    """A compiled step's routes and what each program it dispatches launches, by its role in the plan
    (`Planned.inventory`: the step, its prepare, its sampled step, its commit), as each program's FLOP count's
    read gives them (`launched_step`)."""

    routes: tuple[Route, ...]
    launches: tuple[tuple[ProgramRole, Produced[tuple[Launched, ...] | None]], ...]

    def report(self) -> KernelReport | None:
        """Its `KernelReport` over every role's launches (`launched_report`), each waited for; None where a
        role's are unread (`instrumentation.launching`), which no report states as none."""
        read = [launches.result() for _, launches in self.launches]
        known = [each for each in read if each is not None]
        return None if len(known) < len(read) else launched_report(self.routes, *known)


def launched_step(planned: Planned | None, executable: jax.stages.Compiled) -> LaunchedStep:
    """What a run's step launches, each program it dispatches by its role (`Planned.inventory`; a host step's
    `executable` alone, which plans none) read by its FLOP count's read (`instrumentation.launching`, begun
    here where its plan's count is not, never on this thread), beside its plan's routes, each role's logged
    once read."""
    routes = () if planned is None else planned.candidate.kernels.routes
    programs: tuple[tuple[ProgramRole, jax.stages.Compiled], ...] = (
        (("step", executable),) if planned is None else planned.inventory())
    launched = LaunchedStep(routes, tuple((role, launching(each)) for role, each in programs))
    for role, launches in launched.launches:
        launches.add_done_callback(functools.partial(_logged, routes, role))
    return launched


def _logged(routes: tuple[Route, ...], role: ProgramRole, read: Future[tuple[Launched, ...] | None]) -> None:
    """A role's launches logged once read, where a module states them."""
    if read.exception() is None and (launches := read.result()) is not None:
        _log.info("the step's %s %s", role, launched_report(routes, launches).summary())


def routed[Made, *Arguments](lower: Callable[[*Arguments], Made], *arguments: *Arguments
                              ) -> tuple[Made, list[Route]]:
    """`lower(*arguments)`'s program, traced or lowered, and the routes its dispatches reported as it
    traced (`generation.routes`)."""
    with generation.routes() as found:
        lowered = lower(*arguments)
    return lowered, found


class Routed:
    """A step's lowering, `lower()`, that keeps the routes and program of its last call (`routed`): a
    tuning run lowers again where a config moved (`tuning_run.tune`), and the last is the one compiled."""

    def __init__(self, lower: Callable[[], jax.stages.Lowered]):
        self._lower = lower
        self._last: tuple[jax.stages.Lowered, list[Route]] | None = None

    def __call__(self) -> jax.stages.Lowered:
        self._last = routed(self._lower)
        return self._last[0]

    def report(self) -> KernelReport:
        """The last lowering's `KernelReport`."""
        assert self._last is not None, "a report reads a lowering the step made"
        lowered, found = self._last
        return kernel_report(found, lowered)


PROGRAM_SUFFIX = ".mlirbc"
"""A lowered program's file's suffix (`Lowered.write`): StableHLO bytecode."""

PROGRAMS_FILE = "programs.json"
"""The record an export publishes beside its programs (`Lowered.write`): `{"programs": [...]}`, the file name
of each, which a later export into the same directory retires with it (`_foreign`)."""


def _foreign(written: Entries, held: Entries, directory: Path) -> set[Path]:
    """What an earlier export at `directory` holds that `Lowered.write` does not own: where it holds an
    export's record (`PROGRAMS_FILE`), everything but the programs it names and the record, a file of the
    name the new export writes among it, which it would overwrite (row 20842's review: a suffix, or a name a
    later export writes, names no writer, and another's bytecode was taken away); where it holds none (an
    export before records were written), what the new export does not write, as the same kind of entry. A
    program file no record names refuses the export, as anything else does."""
    if held.get(Path(PROGRAMS_FILE)) == "file":
        owned = {Path(PROGRAMS_FILE), *map(Path, _exported(directory / PROGRAMS_FILE))}
        return {entry for entry, kind in held.items() if not (kind == "file" and entry in owned)}
    return {entry for entry, kind in held.items() if written.get(entry) != kind}


def _exported(path: Path) -> tuple[str, ...]:
    """The program file names an export's record at `path` holds (`PROGRAMS_FILE`), refused where it holds
    anything else."""
    return listed(read_record(json.loads(path.read_text()), str(path)).get("programs"),
                  f"{path}'s programs", read=_named_file, what="a list of the export's program files")


def _named_file(value: JSON, key: str) -> str:
    if not isinstance(value, str) or Path(value).name != value or not value.endswith(PROGRAM_SUFFIX):
        raise ValueError(f"{key}={value!r}: an export's program is a file of its directory, {PROGRAM_SUFFIX}")
    return value


@interrupts_held()
def published_lowering[T](lower: Callable[[], T], path: str | None) -> NoReturn:
    """`lower()`, a run lowered for its target, which ends by raising what it lowered (`Lowered`), its
    programs published at `path` (`Lowered.write`) and the lowering raised on. A pool's processes agree on
    the path before anything lowers, refused where one names another or none, or where it names a store's
    location, read as the string it is (`dew._files.local_directory`, row 20868); then on every process's
    lowering, a failure or an interrupt on any raised on all, before any publishes (row 20867: an
    interrupted process left its peer publishing, then waiting for it at the export's agreement).

    Interrupts are held from before the first agreement to past the publication's (`interrupts_held`, the
    call's whole), and let in for the lowering alone (`interrupts_let`), where one is the lowering's failure
    every process agrees on: one landing at an agreement or a handoff between them, which no process agreed
    on, left the others waiting there for it (row 20867's review). One kept past the lowering is raised as
    the call returns, on this process alone, every process having published."""
    destination = agreed_same("a lowering's destination", lambda: path)
    directory = None if destination is None else local_directory(destination, "lowering's export")
    lowered: Lowered | None = None
    failed: BaseException | None = None
    try:
        interrupts_let(lower)
        failed = AssertionError("a run lowered for a target ends by raising")
    except Lowered as raised:
        lowered = raised
    except BaseException as error:
        failed = error
    agreed_outcome(failed, phase="a lowering", survives=False)
    assert lowered is not None
    if directory is not None:
        lowered.write(directory)
    raise lowered


class Lowered(SystemExit):
    """Raised by `Trainer.fit` under `lower_for` once the run's first step has lowered for its target.

    Lowering was the whole run, so uncaught it ends the program with status 0
    and no traceback, the step's kernels logged (`dew lower` target:check's dry run). `programs` are the
    step's programs, each lowered with its name: a device step's one, a host step's each (the CPU's and the
    accelerator's, `dew.training.compiler.HostRun`, as its steady steps call them); `kernels` is their
    kernel report (`KernelReport`: the dispatches' routes and the lowering's candidates, which no compile here
    realizes); `options` the XLA options a device step's plan compiles it under at its base rung, a
    compile's limit aside, under which its
    program is the step compiled ahead's (`dew.training.ahead.AheadOfTime.program`). A step for devices
    this host is not compiles ahead (`dew.training.ahead`).
    """

    def __init__(self, target: str | targets.GpuTarget, programs: Sequence[tuple[str, jax.stages.Lowered]],
                 routes=(), *, options: jax.stages.CompilerOptions | None = None):
        super().__init__(0)
        # The generation lowered for: a target's own (an attached GPU's SKU, `TrainerAdvanced.lower_for`).
        self.generation = target if isinstance(target, str) else target.generation
        self.programs = tuple(programs)
        self.options = options
        self.kernels = kernel_report(routes, *(lowered for _, lowered in self.programs))
        _log.info("the step lowered for %s; its %s", self.generation, self.kernels.summary())

    def write(self, directory: Path) -> list[Path]:
        """Each of the step's programs as JAX hands it to its PJRT client, StableHLO bytecode with its CHLO
        operations as lowered (a client legalizes them and serializes VHLO for a plugin), published at
        `<directory>/<name>.mlirbc`, a name a host step's bodies call again numbered past its first
        (`<name>-1.mlirbc`): what an offline compiler compiles for the target (`LowerFor.path`). The paths,
        on every process of a pool.

        The programs are written whole into a directory beside `directory` and put in its place in one call
        (`dew._files.swapped`), by the pool's first process alone, the others waiting on its outcome
        (`agreed`): an earlier export's programs this one does not write go with it (a host step's
        companions, where a device step's one replaces them), an export cut short leaves the earlier one
        whole, and no two processes write one path. Beside them, the record of their names (`PROGRAMS_FILE`),
        by which a later export knows the programs its own. A `directory` holding anything an export neither
        writes nor owns (`_foreign`: an entry no earlier export's record names, a program file among them) is
        refused before anything is written, those named."""
        named = self._named()
        agreed("a lowering's export", lambda: self._published(directory, named))
        return [directory / name for name in named]

    def _published(self, directory: Path, named: Sequence[str]) -> None:
        """`write`'s publication of the programs as `named`, made by the pool's first process alone."""
        if jax.process_index():
            return

        def written(staging: Path) -> None:
            for (_, lowered), name in zip(self.programs, named, strict=True):
                module = lowered.compiler_ir("stablehlo")
                assert module is not None, "a lowered program holds its StableHLO module"
                held = io.BytesIO()
                module.operation.write_bytecode(held)
                (staging / name).write_bytes(held.getvalue())
            (staging / PROGRAMS_FILE).write_text(json.dumps({"programs": list(named)}))

        swapped(directory, _foreign, written)

    def _named(self) -> list[str]:
        """Each program's file name (`write`), a name called again numbered past its first."""
        named, seen = [], Counter()
        for name, _ in self.programs:
            again, seen[name] = seen[name], seen[name] + 1
            named.append(f"{name}-{again}{PROGRAM_SUFFIX}" if again else f"{name}{PROGRAM_SUFFIX}")
        return named

    @property
    def lowered(self) -> jax.stages.Lowered:
        """The step's program, where it is one (a device step's): a host step's are several (`programs`)."""
        if len(self.programs) != 1:
            raise ValueError(f"the step lowered {len(self.programs)} programs (a host step's): read programs")
        return self.programs[0][1]
