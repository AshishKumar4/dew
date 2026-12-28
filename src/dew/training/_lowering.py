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

import io
import logging
import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax

from dew._records import JSON, listed, record as read_record
from dew.nn.kernels import generation, refusals, targets
from dew.nn.kernels.generation import Route
from dew.nn.kernels.lowered import KernelCall, kernel_launches
from dew.telemetry.instrumentation import sizes

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class KernelReport:
    """Which kernels a step runs: each dispatch's decision over the step's trace (`routes`: its choice,
    kernel, the kernel it preferred and why that refused, its site; `generation.routes`) beside the
    launches its lowered program makes (`calls`, `kernel_launches`: how many of each kernel, its config and
    the FLOPs it states). The run log, the run record (`StepCompiled.kernels`, through `Planned`'s) and
    the lowering tool (`Lowered.kernels`, tools/kernel_picks.py) read this one report, and the FLOP count
    sizes each call as its `unsized` does (`instrumentation.sizes`)."""

    routes: tuple[Route, ...]
    calls: tuple[tuple[KernelCall, float], ...]
    """Each kernel call the lowered program makes, once, with the times it runs (`kernel_launches`)."""

    def record(self) -> KernelRecord:
        """Its JSON: each distinct route with its count, each kernel's launches, configs, stated FLOPs
        (None where any of its launches states none) and `padded`, the share of its launches' tile grids
        their tails pad, over its calls (`refusals.Launch.padded`; None where any states none), and
        `unsized`, the launches whose work the FLOP count cannot size (`instrumentation.sizes`); a count
        a loop of no static trip count leaves unknown is None, as the FLOP count's is."""
        routes = Counter(self.routes)
        launches: dict[tuple[str, str], dict] = {}
        for call, runs in self.calls:
            entry = launches.setdefault((call.kind or "", call.name), {
                "kind": call.kind, "name": call.name, "calls": 0.0, "configs": [], "flops": 0.0,
                "padded": 0.0})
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
                "launches": [launches[key] for key in sorted(launches)],
                "unsized": _known(sum(runs for call, runs in self.calls
                                      if not sizes(call.kind, call.flops)))}

    def summary(self) -> str:
        """One line for the run log (`kernel_summary`)."""
        return kernel_summary(self.record())


KernelRecord = dict[str, JSON]
"""A lowered program's kernels as a run records them (`KernelReport.record`): `routes`, each distinct route
with its count; `launches`, each kernel's launches; `unsized`, the launches the FLOP count cannot size."""


def kernel_summary(record: KernelRecord) -> str:
    """One line of a program's kernels from its record (`KernelReport.record`), as the run log and a
    profile's report print it: each kernel's launches, and the dispatches off their preferred kernel."""
    entries, routes = (listed(record[name], name, read=read_record, what=f"kernel {name}")
                       for name in ("launches", "routes"))
    launches = ", ".join(f"{entry['name']} x{'?' if entry['calls'] is None else entry['calls']}"
                         for entry in entries)
    off = sorted({f"{route['choice']}: {route['kernel']} not {route['preferred']}"
                  for route in routes if route["kernel"] != route["preferred"]})
    return f"kernels: {launches or 'none'}" + (f"; off their preferred: {'; '.join(off)}" if off else "")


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


class Lowered(SystemExit):
    """Raised by `Trainer.fit` under `lower_for` once the run's first step has lowered for its target.

    Lowering was the whole run, so uncaught it ends the program with status 0
    and no traceback, the step's kernels logged (`dew lower` target:check's dry run). `programs` are the
    step's programs, each lowered with its name: a device step's one, a host step's each (the CPU's and the
    accelerator's, `dew.training.compiler.HostRun`, as its steady steps call them); `kernels` is their
    kernel report (`KernelReport`: the dispatches' routes and the lowered launches); `options` the XLA options
    a device step's plan compiles it under at its base rung, a compile's limit aside, under which its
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
        operations as lowered (a client legalizes them and serializes VHLO for a plugin), written to
        `<directory>/<name>.mlirbc`, a name a host step's bodies call again numbered past its first
        (`<name>-1.mlirbc`): what an offline compiler compiles for the target (`LowerFor.path`)."""
        directory.mkdir(parents=True, exist_ok=True)
        written, seen = [], Counter()
        for name, lowered in self.programs:
            module = lowered.compiler_ir("stablehlo")
            assert module is not None, "a lowered program holds its StableHLO module"
            held = io.BytesIO()
            module.operation.write_bytecode(held)
            again, seen[name] = seen[name], seen[name] + 1
            path = directory / (f"{name}-{again}.mlirbc" if again else f"{name}.mlirbc")
            path.write_bytes(held.getvalue())
            written.append(path)
        return written

    @property
    def lowered(self) -> jax.stages.Lowered:
        """The step's program, where it is one (a device step's): a host step's are several (`programs`)."""
        if len(self.programs) != 1:
            raise ValueError(f"the step lowered {len(self.programs)} programs (a host step's): read programs")
        return self.programs[0][1]
