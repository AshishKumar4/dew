"""The plan of a training step: the microbatches it reads its batch in and the rung of the fit ladder it
compiles at (`Trainer.compile`).

A step that does not fit its devices whole is read in microbatches, an even split of every row shard's own
rows, before it recomputes anything: recomputing costs every token, where a smaller microbatch at the same
rung costs little (`FitSearch`). Compiles are the measurement, XLA's memory analysis of each candidate against
each device's free bytes (`dew.training.memory`), and the search bounds how many a step takes.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import gc
import json
import logging
import threading
import time
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NamedTuple, Protocol

import jax
import numpy as np
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

from dew import communicators, newton_schulz
from dew._coordination import from_every_process
from dew._devices import device_memory, is_gpu
from dew._records import JSON
from dew.batch import Batch, at_path
from dew.data.dataset import rows_of
from dew.distributed.placement import Layout, device_bytes, parameter_axes
from dew.mesh import FSDP_AXIS, LayoutRefused
from dew.nn.backbones import decoder_stages
from dew.nn.kernels import assembled, compiling, refusals
from dew.nn.kernels.options import compiler_options
from dew.objectives.base import Objective
from dew.objectives.lm.head import HeadedObjective
from dew.state import TrainState, WindowCount, apart
from dew.telemetry.derivations import Recorded, recording
from dew.telemetry.instrumentation import compiled_memory, roofline, weight_gathers, weight_gathers_apart
from dew.telemetry.room import placeable, placed_beside
from dew.training import keeping
from dew.training.ahead import handed, stepping_whole
from dew.training.candidate import (
    Candidate,
    ExecutableKey,
    Held,
    ProbeCosts,
    ProgramRole,
    compiled_key,
    is_simulated_pool,
    role_memory,
)
from dew.training.distributed import batch_divisor
from dew.training.guided import guided_compile
from dew.training.ladder import Ask, Ladder, Parted, Rung, Tiled, placed, predicted_short, priced, released
from dew.training.live_buffers import STATED_ROWS
from dew.training.memory import (
    LIMIT_EXIT,
    MEMORY_STATS,
    CodeBounded,
    LiveProfile,
    LiveSet,
    MemoryMiss,
    admitted_or_missed,
    at_effort,
    ceiling_headroom,
    code_bytes,
    compile_limit,
    compiled_if_it_fits,
    extent,
    gathered_rise,
    limit_exited,
    local_devices,
    offloads,
    pipelines,
    pool_record,
    recompute_more,
    recompute_record,
    remat_offloaded,
    remat_stated,
    remat_topmost,
    remat_topped,
    rewrite_record,
    step_fits_admitted,
    unlimited,
)
from dew.training.policy import Remat
from dew.training.rollout import rows_split
from dew.training.stages import gathering_planned

if TYPE_CHECKING:
    from dew.nn.kernels.targets import GpuTarget
    from dew.training.ahead import AheadOfTime
    from dew.training.rollout import Rollout
    from dew.training.trainer import StepFn

_log = logging.getLogger(__name__)

def read_whole(split: int | None, step: Callable[..., StepFn] | None, layout: Layout,
               rollout: Rollout | None) -> str | None:
    """Why every step of a trainer reads its batch whole, or None where a plan may split it (`splits`): a
    custom `step`, a layout that keeps the variables on the host where the run states no split (no plan splits
    the host's step: it reads its batch in the split stated, `StepCompiler._compile_host`), or a `rollout`
    that does not state its batches split by row (`dew.training.rollout.RowSplit`). Refuses the arguments no
    Trainer takes together."""
    whole = ("a custom step owns its execution" if step is not None else
             "the layout keeps the variables on the host" if "variables" in layout.host and split is None else
             "the rollout states no batch a step may split by row (RowSplit)"
             if rollout is not None and not rows_split(rollout) else None)
    if split is not None and whole is not None and split > 1:
        raise ValueError(f"split reads each step's batch in that many microbatches, only 1 where {whole}; "
                         f"got {split}")
    if step is not None and "variables" in layout.host:
        raise ValueError(
            "Parameter-streamed training requires the trainer objective transaction; "
            "custom steps own their execution"
        )
    return whole



def splits(rows: Sequence[int] | None, batch: Batch, mesh: Mesh | AbstractMesh, microbatches: int,
           fixed: int | None) -> list[int]:
    """Splits that leave each shard whole rows in every batch shape, or the one the run chose."""
    rows, divisor = rows or (rows_of(batch),), batch_divisor(mesh, microbatches)
    whole = [split for split in range(1, min(rows) // divisor + 1)
             if all(count % (split * divisor) == 0 for count in rows)]
    if fixed is None:
        return [1, *(split for split in whole if split > 1)]
    if fixed > 1 and fixed not in whole:
        raise LayoutRefused(
            f"this run reads each step's batch in {fixed} microbatches, and the batches it reads, of "
            f"{sorted(set(rows))} rows over {divisor} row shards of {dict(mesh.shape)}, cut into whole rows "
            f"on every device only in {whole}; read them in one of those, or leave the split to the plan")
    return [fixed]


class Relowered:
    """Remember the replacement candidate when a spilled kernel forces relowering."""

    def __init__(self, lower: Callable[[], Candidate]):
        self.lower, self.last = lower, None

    def __call__(self) -> jax.stages.Lowered:
        self.last = self.lower()
        return self.last.lowered

    def candidate(self, compiled: Candidate) -> Candidate:
        """The candidate the executable compiled from: `compiled`, the one first lowered, where the compile
        lowered none afresh."""
        return compiled if self.last is None else self.last


class Companion(NamedTuple):
    """A sampled or commit program admitted with the step. Release its lowering before training."""

    lowered: jax.stages.Lowered | None
    executable: jax.stages.Compiled


class Room(NamedTuple):
    """Admission of the step (its sampled variant when checked), preparation and window commit."""

    fit: bool
    headroom: int | None
    commit: int | None = None
    prepare: int | None = None
    admitted: tuple[int, int, int] | None = None

    def margins(self) -> dict[str, JSON]:
        return {"headroom": self.headroom, **({} if self.commit is None else {"commit": self.commit}),
                **({} if self.prepare is None else {"prepare": self.prepare})}

    @property
    def tightest(self) -> int | None:
        """The least headroom of the programs checked: a refused plan's shortfall."""
        return min((room for room in (self.headroom, self.prepare, self.commit) if room is not None),
                   default=None)


TRACING_COLLECTIONS = 50_000
"""The allocations between collections of Python's youngest generation while a plan search runs
(`held_objects`), past CPython's 700: its traces allocate millions of short-lived objects."""

_HELD = 0
"""The blocks of `held_objects` open, across nesting and threads."""

_HELD_GUARD = threading.Lock()

_THRESHOLDS: list[int] = []
"""Python's collection thresholds as the first open block of `held_objects` found them."""


@contextlib.contextmanager
def held_objects() -> Iterator[None]:
    """Within the block, the youngest generation of Python's collector collects every `TRACING_COLLECTIONS`
    allocations: a plan search's traces, compiles and bookkeeping make millions of short-lived objects, and
    each full collection their collections led to walked the long-lived ones beside them (row 2440). The
    process's permanent generation is no part of it: a freeze is the process's own to make and undo (one made
    before Dew was imported reads as CPython 3.12's own immortal objects do, which each collection returns to
    it), so the block never freezes nor unfreezes. Nested and concurrent blocks share one threshold; the last
    to leave restores the process's."""
    global _HELD
    with _HELD_GUARD:
        if not _HELD:
            _THRESHOLDS[:] = gc.get_threshold()
            gc.set_threshold(TRACING_COLLECTIONS, *_THRESHOLDS[1:])
        _HELD += 1
    try:
        yield
    finally:
        with _HELD_GUARD:
            _HELD -= 1
            if not _HELD:
                gc.set_threshold(*_THRESHOLDS)



def walked(candidates: Sequence[int], first: int, fits: Callable[[int], bool],
           after: Callable[[int], int | None], *, coarsest: int | None = None) -> int | None:
    """Start at the saved or forecast split and follow each measured miss up the ladder.

    A fit can expose a coarser fit because XLA reschedules each shape. Descend to the first
    measured miss or the start's lower bound. A jump from another rung has no measured lower
    bound on this rung and sets `coarsest` to zero.
    """
    index, missed = first, (first if coarsest is None else coarsest) - 1
    while index is not None:
        if fits(candidates[index]):
            while index - 1 > missed and fits(candidates[index - 1]):
                index -= 1
            return candidates[index]
        missed, index = index, after(index)
    return None


SEARCHED = "the step's search compiled %s at a split of %d (%d rows a microbatch) in %.0f s: %s"
"""What the search logs of each compile as it judges it (`FitSearch.fits_here`): the rung, the split, its
microbatch's rows, the compile's seconds and its `Probe` (a search stopped before its end said nothing of
the rungs it had refused, 2026-12-03); a miss as a warning, as every compile it costs is said, a fit as
information."""


def gib(value: int | None) -> str:
    """`value` bytes in GiB as the search says them, "unknown" for none."""
    return "unknown" if value is None else f"{value / 2**30:.2f} GiB"


@dataclasses.dataclass(frozen=True)
class Probe:
    """One measured candidate, including allocator headroom, compilation work and the next split forecast."""
    split: int
    rows: int
    rung: Mapping[str, JSON]
    fits: bool
    headroom: int | None
    temp: int | None
    argument: int | None
    ahead: bool = False
    """Reused from an earlier search or supplied ahead of time."""
    whole: bool = False
    """Whether each of its programs was built in this process (`ProbeCosts.whole`), certifications aside."""
    compile_seconds: float = 0.0
    """Time spent compiling or loading this program, apart from its shape trace and lowering."""
    spent: Mapping[str, float] = dataclasses.field(default_factory=dict)
    """JAX durations, including all attempts after a spill."""
    beside: int | None = None
    """Additional bytes beside temporaries, including outputs that cannot alias their inputs."""
    admitted: tuple[int, int, int] | None = None
    """Resident, additional and temporary bytes of the program that determined the fit."""
    commit: int | None = None
    """The separate optimizer commit's headroom. Both it and the step must fit."""
    prepare: int | None = None
    """The batch preparation's headroom (`Candidate.prepare`), compiled where its step fit. Both must fit."""
    weight_gathers: Mapping[str, float] | None = None
    """Weight bytes gathered per microbatch by phase on the offline frontier."""

    stopped: bool = False
    refusal: str | None = None
    work: dict[str, JSON] = dataclasses.field(default_factory=dict)

    @functools.cached_property
    def rung_key(self) -> str:
        """The search key used for this probe's measured shortfall and retained live buffers."""
        return json.dumps(self.rung, sort_keys=True)

    @property
    def kind(self) -> str:
        if self.fits:
            return "fits"
        if self.refusal is not None:
            return "refused"
        return "stopped" if self.stopped else "short"

    def __str__(self) -> str:
        if self.fits:
            return f"fits, {gib(self.headroom)} to spare"
        if self.refusal is not None:
            return f"refused before its memory was read: {self.refusal[:400]}"
        short = None if self.headroom is None else -self.headroom
        terms = "" if self.admitted is None else (
            f"; admitted as {gib(self.admitted[0])} resident, {gib(self.admitted[1])} beside and "
            f"{gib(self.admitted[2])} of temporaries")
        stopped = " (XLA stopped it past the limit it compiled under)" if self.stopped else ""
        return (f"short by {gib(short)}{stopped}: temporaries {gib(self.temp)}, arguments "
                f"{gib(self.argument)}, beside {gib(self.beside)}{terms}")

    @classmethod
    def read(cls, split: int, candidate: Candidate, rung: Mapping[str, JSON], fit: bool,
             headroom: int | None, executable: jax.stages.Compiled | None, held: int, *,
             gathers: Mapping[str, float] | None = None) -> Probe:
        """The compile of `candidate` at `rung`, its memory as XLA reads it where it compiled, `held` the
        bytes its fit check held beside it (`FitSearch.fitting`), and the weights its step gathers where they
        were read (`gathers`, `weight_gathers`)."""
        stats = None if executable is None else compiled_memory(executable)
        beside = None if stats is None else placed_beside(stats, held)
        return cls(split, rows_of(candidate.micro), rung, fit, headroom,
                   None if stats is None else stats.temp, None if stats is None else stats.argument,
                   beside=beside, weight_gathers=gathers, stopped=stats is not None and stats.stopped)

    def regathered(self) -> float | None:
        """The bytes its backward gathers of the step's weights (`weight_gathers`), None where none were read
        or some gather's phase was not (its `unknown` bytes)."""
        if self.weight_gathers is None or self.weight_gathers.get("unknown", 0) > 0:
            return None
        return self.weight_gathers["backward"]

    def record(self) -> dict[str, JSON]:
        return {"split": self.split, "rows": self.rows, **self.rung, "fits": self.fits,
                "headroom": self.headroom, "temp": self.temp, "argument": self.argument,
                "ahead": self.ahead, "outcome": self.kind, "work": dict(self.work),
                **({} if self.refusal is None else {"refusal": self.refusal}),
                "compile_seconds": self.compile_seconds,
                "beside": self.beside, "admitted": None if self.admitted is None else list(self.admitted),
                "spent": dict(self.spent), **({} if self.commit is None else {"commit": self.commit}),
                **({} if self.prepare is None else {"prepare": self.prepare}),
                **({} if self.weight_gathers is None else {"weight_gathers": dict(self.weight_gathers)})}

    def named(self) -> str:
        tile = ("" if self.rung["head_tile"] is None else ", the head tiled" if self.rung["head_fused"]
                else ", the head tiled, its gradient in the backward")
        defaults = (", XLA's default options" if self.rung["xla_defaults"]
                    else ", XLA's default effort" if not self.rung.get("pipelined") else "")
        return f"{self.split} x {self.rows} rows at remat {self.rung['remat']!r}{tile}{defaults}"


def unplanned(probes: Sequence[Probe]) -> str:
    """Why no candidate fits: every candidate the plan compiled, and the closest, the most headroom, with its
    numbers; where none read any, the last, as its compiler refused it (`Probe.refusal`, its own words: XLA's
    or a PJRT plugin's, a compile's limit or an allocation's)."""
    gib = 1024 ** 3
    known = [probe for probe in probes if probe.headroom is not None]
    closest = max(known, key=lambda probe: probe.headroom or 0) if known else probes[-1]
    if closest.headroom is None or closest.temp is None or closest.argument is None:
        said = f"the last, {closest.named()}, its compile refused ({closest.refusal})"
    else:
        placed = "" if closest.beside is None else (
            f" and {closest.beside / gib:.2f} GiB more beside them (outputs no donated argument holds, and "
            "what the loop keeps outside the step)")
        said = (f"the closest, {closest.named()}, needs {closest.temp / gib:.2f} GiB of temporaries"
                f"{placed}, with {closest.argument / gib:.2f} GiB of arguments in use, "
                f"{-closest.headroom / gib:.2f} GiB more than its tightest device has")
    return (f"the training step fits no plan of its batch: {said}. Tried "
            f"{'; '.join(probe.named() for probe in probes)}. Shard the state over more devices "
            "(fsdp), train fewer parameters or shorter rows, or use a device with more memory")


class PlanRefused(RuntimeError):
    """No candidate fits. `probes` holds every program the search compiled, including refusals, so an offline
    gate reads failed admission evidence as objects rather than parsing the message, and `allocators` what
    each local device's allocator stated as the search refused (`device_memory`): its limit, its bytes in use,
    its largest free block and its pool, which the closest's headroom read."""

    def __init__(self, probes: Sequence[Probe], allocators: Sequence[Mapping[str, int]] = (),
                 candidates: Sequence[int] = (), variants: bool = True,
                 asked: Sequence[Mapping[str, JSON]] = (), jump: Mapping[str, JSON] | None = None,
                 alone: Mapping[int, int] | None = None):
        self.probes, self.allocators = tuple(probes), tuple(allocators)
        # The splits its arguments alone ruled out, and by how much (`FitSearch.alone`).
        self.alone = dict(alone or {})
        # Each rung the search asked past its start, in order, with what it found there (`FitSearch.said`).
        self.asked = tuple(asked)
        # What its jump read off the start's schedule, or why it read none (`FitSearch.jump`).
        self.jump = dict(jump or {})
        # The splits the search asked of each rung, and whether a rung it measured has a lighter form it did
        # not (its Newton-Schulz stacks parted, its narrow copies dropped), which a search on more room may
        # reach (`FitSearch.unmeasured_lighter`, `dew.training.compiler.StepCompiler.refuse_unplaced`).
        self.candidates, self.variants = tuple(candidates), variants
        # Whether the search began at a rung a record or a resumed checkpoint named (`StepCompiler._planned`).
        self.recorded_start = False
        gib = 1024 ** 3
        read = [memory for memory in self.allocators if 'bytes_limit' in memory and 'bytes_in_use' in memory]
        said = ""
        if read:
            tightest = min(read, key=placeable)
            said = " Its tightest device's allocator: " + ", ".join(
                f"{name} {tightest[name] / gib:.2f} GiB" for name in MEMORY_STATS if name in tightest) + "."
        for split, over in sorted(self.alone.items()):
            said += (f" At a split of {split}, its arguments alone (its state"
                     f"{' and what its update window keeps' if split > 1 else ''}, at no temporary, narrow "
                     f"copy or batch) took {over / gib:.2f} GiB past the devices' room, which no remat "
                     f"frees{'' if split > 1 else ', nor any split'}; hold its optimizer state on the host "
                     "(Layout(host=('opt_state',))), keep narrower optimizer state, or spread it over more "
                     "devices.")
        super().__init__(unplanned(self.probes) + said)


def update_seconds(candidate: Candidate, split: int, target: GpuTarget) -> float | None:
    """The seconds an update of `candidate`'s step at `split` microbatches takes a device at most (`roofline`
    at its rows' `Candidate.share`): its microbatch's program each, plus `Candidate.prepare` and
    `Candidate.commit` once per logical step; None where `target` prices none, or its program is let go
    (row 19026)."""
    program = None if candidate.program is None else roofline(candidate.program, target, candidate.share)
    prepare = None if candidate.prepare is None else roofline(candidate.prepare(), target, candidate.share)
    commit = None if candidate.commit is None else roofline(candidate.commit(), target, candidate.share)
    if (program is None
            or (candidate.prepare is not None and prepare is None)
            or (candidate.commit is not None and commit is None)):
        return None
    return split * program + (prepare or 0.0) + (commit or 0.0)


class Priced(NamedTuple):
    """A fit's update as the search prices others against it (`FitSearch.repriced`): its device's `target`,
    `split`, `seconds` (`update_seconds` with its gathers) and each microbatch's FSDP gather (`gathered`)."""

    target: GpuTarget
    split: int
    seconds: float
    gathered: float


class Updated(NamedTuple):
    """A fitted step's update (`FitSearch.update_priced`): the seconds its roofline updates in
    (`update_seconds`, which prices no link) and a microbatch's weight gathers' seconds over the FSDP link,
    those its schedule runs as one op (`synchronous`, which no launch overlaps) and those it starts and
    completes apart (`asynchronous`, which the launches between may overlap: `weight_gathers_apart`)."""

    seconds: float
    synchronous: float
    asynchronous: float

    def least(self, split: int) -> float:
        """The fewest seconds it updates in at `split` microbatches: its synchronous gathers beside the
        longer of its roofline and its asynchronous gathers, those at best all overlapped."""
        return split * self.synchronous + max(self.seconds, split * self.asynchronous)

    def most(self, split: int) -> float:
        """The seconds it updates in at `split` microbatches with none of its gathers overlapped."""
        return self.seconds + split * (self.synchronous + self.asynchronous)


@dataclasses.dataclass(frozen=True)
class Planned:
    """A plan `FitSearch` found: `split`, `candidate`, `executable`, `options`, `rung`, `at`, optional
    AutoPGLE `profiled`, companion executables (`sampled`, `commit`, `prepare`), and whether this process
    built them all (`Probe.whole`)."""
    split: int
    candidate: Candidate
    executable: jax.stages.Compiled
    options: jax.stages.CompilerOptions | None
    rung: Mapping[str, JSON]
    at: Rung
    profiled: tuple[int, int] | None = None
    sampled: Companion | None = None
    commit: Companion | None = None
    prepare: Companion | None = None
    whole: bool = False

    @property
    def judged(self) -> jax.stages.Compiled:
        """The executable its fit is read by: its sampled step's where it samples, else its own."""
        return self.executable if self.sampled is None else self.sampled.executable

    def inventory(self, *, sampled: bool = True) -> tuple[tuple[ProgramRole, jax.stages.Compiled], ...]:
        """The plan's compiled executables paired with their lifecycle roles."""
        companions: tuple[tuple[ProgramRole, Companion | None], ...] = (
            ("prepare", self.prepare), ("sampled", self.sampled if sampled else None),
            ("commit", self.commit))
        return (("step", self.executable), *((r, c.executable) for r, c in companions if c is not None))

    def fits(self, mesh: Mesh, held: int, built: int = 0, *, sampled: bool = True,
             placed: bool = True) -> Room:
        """Record the same role-specific measurements as a search of the live programs."""
        measured, simulated = Room(fit=True, headroom=None), is_simulated_pool(mesh)
        for role, executable in self.inventory(sampled=sampled):
            role_held, role_built = role_memory(
                role, held, built, self.candidate.prepared_live, state_resident=self.candidate.state_resident,
                prepared_arg=self.candidate.prepared_arg, simulated=simulated, placed=placed)
            fit, room, terms = step_fits_admitted(executable, mesh, role_held, role_built, placed=placed)
            if role in ("prepare", "commit"):
                measured = measured._replace(fit=fit, **{role: room})
            else:
                measured = measured._replace(fit=fit, headroom=room, admitted=terms)
            if not fit:
                break
        return measured

    def record(self) -> dict[str, JSON]:
        record: dict[str, JSON] = {"split": self.split, "rows": rows_of(self.candidate.micro), **self.rung}
        if self.profiled is not None:
            runs, profile = self.profiled
            record["pgle"] = {"runs": runs, "bytes": profile}
        return record

    def parts(self, mesh: Mesh) -> list[jax.Array]:
        """The microbatch index of each of the step's `split` calls, on every device of `mesh`."""
        return [jax.device_put(np.int32(part), NamedSharding(mesh, P())) for part in range(self.split)]

    def dispatch(self, moving: TrainState, frozen, batch: Batch, parts: Sequence[jax.Array],
                 count: WindowCount | None, *, sampled: bool = False,
                 outputs: list[tuple] | None = None) -> TrainState:
        """Run a step's microbatches. AutoPGLE records these same calls without the metrics reduction."""
        from dew.training.transaction import Committed

        executable = self.judged if sampled else self.executable
        prepared_slots: list[Batch | None] | None = None
        step_admitted = None
        if self.prepare is not None:
            prepared_tuple, step_admitted = communicators.called(
                self.prepare.executable, functools.partial(self.prepare.executable, batch, moving.updates))
            prepared_slots = None if prepared_tuple is None else list(prepared_tuple)
            del prepared_tuple
        out_last = self.executable.output_shardings[5]
        device_gated = self.commit is not None and (
            step_admitted is not None or (isinstance(out_last, Committed) and out_last.admitted is not None))
        if count is not None and not device_gated:
            count.read(moving.accumulation)
        for index, part in enumerate(parts):
            pre_micro = None
            if prepared_slots is not None:
                pre_micro, prepared_slots[index] = prepared_slots[index], None
            if self.prepare is not None:
                args = (moving, frozen, batch, pre_micro, part, step_admitted)
            else:
                args = (moving, frozen, batch, part)
            moving, loss, metrics, finite, accepted, last = communicators.called(
                executable, functools.partial(executable, *args))
            del args, pre_micro
            admitted = None if last is None else last.admitted
            filled = count is not None and not device_gated and count.filled()
            if self.commit is not None and executable is self.executable and (device_gated or filled):
                commit = self.commit.executable
                moving, loss, finite, committed = communicators.called(
                    commit, functools.partial(commit, moving, frozen, loss, finite, admitted))
                if outputs is not None:
                    last = committed if last is None else dataclasses.replace(
                        committed, own=last.own, unfinite_layer=last.unfinite_layer, admitted=admitted)
            if outputs is not None:
                outputs.append((loss, metrics, finite, accepted, last))
        if count is not None and not device_gated:
            if executable is self.executable:
                count.returned(moving.accumulation)
            else:
                count.fence = None
        return moving

    def guided(self, profile: bytes, runs: int, mesh: Mesh, relower: Callable[[], Candidate]) -> Planned:
        """Recompile under `profile` (`fdo_profile`), keeping the same fit check and spill relowering."""
        if not profile:
            return dataclasses.replace(self, profiled=(runs, 0))
        from dew.training._candidates import keeping_last

        relowered = Relowered(relower)
        executable = keeping_last(lambda: guided_compile(self.candidate.lowered, unlimited(self.options),
                                                         profile, relowered), lambda _: None)
        candidate = relowered.candidate(self.candidate)
        room = dataclasses.replace(self, executable=executable).fits(mesh, candidate.held)
        if not room.fit:
            short = -(room.tightest or 0)
            raise RuntimeError(f"the step guided by its profile (jax_enable_pgle) needs {short} bytes more "
                               "than its tightest device has, where unguided it fits; train it without "
                               "AutoPGLE")
        return dataclasses.replace(self, candidate=candidate, executable=executable,
                                   profiled=(runs, len(profile)))

    def released(self) -> Planned:
        """Drop lowered programs so JAX releases unchosen cached executables."""
        sampled = None if self.sampled is None else self.sampled._replace(lowered=None)
        commit = None if self.commit is None else self.commit._replace(lowered=None)
        prepare = None if self.prepare is None else self.prepare._replace(lowered=None)
        candidate = dataclasses.replace(self.candidate, program=None, commit=None, prepare=None)
        return dataclasses.replace(self, candidate=candidate, sampled=sampled, commit=commit, prepare=prepare)


HeldExecutables = CodeBounded[ExecutableKey, Held]
"""Device-code budget shared by a run's searches and refits. Eviction also drops the lowering that
keeps a compiled executable alive. An admitted plan retains the program it is running."""


def settled(planned: Planned, probes: Sequence[Probe], search: FitSearch,
            frontier: Sequence[Probe] | None = None,
            lighter: Sequence[Probe] | None = None) -> dict[str, JSON]:
    """The admitted plan and its measured probes, with the optional offline frontier."""
    _log.info("the step's %s", planned.candidate.kernels.summary())
    above: dict[str, JSON] = {} if frontier is None else {"frontier": [probe.record() for probe in frontier]}
    if lighter is not None:
        above["lighter"] = [probe.record() for probe in lighter]
    return {**planned.record(), "kernels": planned.candidate.kernels.record(),
            "probes": [probe.record() for probe in probes], **search.kernels,
            **({"jump": search.jump} if search.jump else {}),
            "pool": pool_record(local_devices(search.mesh)),
            # Read at autotune 0 where compiled offline for a GPU kind (`compiling.autotuned`): its memory
            # XLA's default choices', which a tuned one on the device may exceed.
            "autotuned": compiling.autotuned(local_devices(search.mesh)), **above}



def refusal_record(identity: str, config: Hashable, names: frozenset[str]) -> dict[str, JSON]:
    """A launch config refused for its kernels' spills (`refusals.refused_launches`), the config by its
    text."""
    kernels: list[JSON] = [*sorted(names)]
    return {"launch": identity, "config": repr(config), "kernels": kernels}


def spill_record(miss: refusals.Miss) -> dict[str, JSON]:
    """A kernel a compile refused, or a launch whose program's block XLA refused (`refusals.Miss`): every
    field the miss holds, read from its declaration so a field it gains is saved with the plan too (a typed
    one, its block's need, `assembled.BlockNeed`, by its fields), its launch's config by its text."""
    record = {field.name: dataclasses.asdict(value) if isinstance(value, assembled.BlockNeed) else value
              for field in dataclasses.fields(miss) if field.name != "config"
              for value in (getattr(miss, field.name),)}
    return {**record, "config": None if miss.config is None else repr(miss.config)}


class _NoneFits(Exception):
    """A search ended where the whole batch's arguments alone were read past the devices' room
    (`FitSearch.ruled_out`): no rung or split fits."""


@dataclasses.dataclass
class Parting:
    """Try parting the Newton-Schulz stacks early only if it could cover the miss on every rank.
    A measured pair replaces the joined-byte estimate. A spectral update can need SVD workspace
    beyond that estimate, so keep every deferred variant available before refusing a run."""
    estimate: int
    gather: Callable[[object], list]
    deferred: list[Rung] = dataclasses.field(default_factory=list)
    futile: bool = False
    sets: tuple[newton_schulz.JoinedSet, ...] = ()
    """The stacks the step joins (`FitSearch.stacks_agreed`), which say what joining fewer at a time frees."""

    def frees(self, group: int, current: int | None = None) -> int:
        """What joining `group` stacks at a time frees, where the step joins `current` at a time (all where
        None, a resumed plan's partial group else), of what the joined stacks hold (`estimate`, a count or a
        parted rung's measure): the share of the joins' copies a join of `current` holds and one of `group`
        no more (`JoinedSet.held`), none where it holds as much."""
        whole = sum(joined.held(None) for joined in self.sets)
        if not whole:
            return self.estimate
        held = [sum(joined.held(at) for joined in self.sets) for at in (current, group)]
        return max(0, self.estimate * (held[0] - held[1]) // whole)

    def group(self, shortfall: int | None, below: int | None = None) -> int:
        """The most stacks joined at a time, fewer than `below` (all where None), whose release covers
        `shortfall`, the most any process fell short by (`gather`), so every process parts alike: the fewest,
        longest batched products that fit (row 19914: a step parted one stack at a time ran each of its
        thousands of small products apart); one where none covers it or a process measured no shortfall."""
        shortfalls = self.gather(shortfall)
        if any(short is None for short in shortfalls):
            return 1
        short = max(shortfalls)
        most = max((joined.stacks for joined in self.sets), default=1) if below is None else below
        return next((group for group in range(most - 1, 1, -1) if self.frees(group, below) >= short), 1)

    def after(self, rung: Rung, shortfall: int | None, updating: int | None = None) -> Rung | None:
        """Only the update's buffers at the peak can shrink when the optimizer parts its stacks: `rung` with
        them joined as many at a time as cover `shortfall`, fewer than it joins (`group`), deferred where
        none covers it; none where it joins one at a time, or its run states its group (no joined sets)."""
        if not self.estimate or rung.ns_group == 1:
            return None
        group = self.group(shortfall, rung.ns_group)
        parted = dataclasses.replace(rung, ns_group=group)
        frees = self.frees(group, rung.ns_group)
        frees = frees if updating is None else min(frees, updating)
        if self.futile or any(self.gather(shortfall is None or shortfall > frees)):
            self.deferred.append(dataclasses.replace(rung, ns_group=1))
            return None
        return parted

    def measured(self, joined: int | None, parted: int | None, current: int | None = None) -> None:
        """A rung's variant parted one at a time missed by `parted` where the rung, joining `current` stacks
        at a time (all where None, a resumed plan's partial group else), missed by `joined` at the same split
        (None where either measured nothing there): what parting freed, the least any process measured, stands
        in for the count, as all joined would have freed it, by the share of the joins' copies a join of
        `current` holds (`JoinedSet.held`); none freed on some process makes parting futile; a process that
        measured nothing leaves both as they were, every process alike."""
        freed = self.gather(None if joined is None or parted is None else joined - parted)
        if any(value is None for value in freed):
            return
        if any(value <= 0 for value in freed):
            self.futile = True
            return
        whole, held = (sum(joined.held(at) for joined in self.sets) for at in (None, current))
        self.estimate = min(freed) * whole // held if held else min(freed)


type Quotes = dict[tuple[int, int], tuple[int, int, int]]
"""Places and splits (each by its index among the places and the candidate splits) by a quote of them: what
the place frees, the split whose profile priced it and what the start was short by there
(`FitSearch.quoted`)."""


class Shortfall(NamedTuple):
    """A miss's read of the remats it may climb (`FitSearch.by_shortfall`): them in the order to ask them,
    the lightest read as fitting first (None where none is), and whether every process priced them
    (`FitSearch.priced_drops`), so a read of none is a measured read that none fits only where it did."""

    ordered: list[Rung]
    read: Rung | None
    priced: bool


class Jump(NamedTuple):
    """The place a start's schedule reads as fitting (`FitSearch.jumped`): its rung, the index among the
    candidate splits of the split it reads it at (where its walk begins, `walked`'s `first`), what the
    schedule prices it to free and what the start fell short by there, which a miss at it is read against
    (`FitSearch.moved`)."""

    rung: Rung
    first: int
    freed: int
    short: int
    coarsest: int = 0
    """Its walk's lowest split past a fit: above the finest below `first` a process priced short."""
    closest: bool = False
    """Whether no place cleared its shortfall where the schedule priced every one: this the place priced to
    free the most, asked once, a miss of it the search's refusal (row 19633)."""
    defaults: tuple[Rung, ...] = ()
    """A closest place's own at each other options setting the ladder holds, which no schedule prices
    (`kept_at`: a pair of compiles measures what options change): XLA's default effort first, then XLA's
    defaults, each asked where those before it miss, before the search refuses (`asked_closest`)."""


class Lower(Protocol):
    """A search's step at a split, whether it keeps its narrow copies, the Newton-Schulz stacks it joins at a
    time (`ns_group`) and whether it keeps its gathered weights (`gathered`), at the objective's rung, lowered
    (`FitSearch.lower`)."""

    def __call__(self, split: int, narrow: bool, ns_group: int | None, gathered: bool = False,
                 loop_gathered: bool = False) -> Candidate: ...


def batch_rows(candidate: Candidate) -> frozenset[tuple[int, int]]:
    """The (argument, axis) pairs of the batch's rows among `candidate`'s step's arguments (its state's moving
    and frozen trees, its batch, its part, `step_program`): each batch leaf's leading axis, by its flat index
    among them; and the rows a value states of the call it serves (`live_buffers.STATED_ROWS`)."""
    offset, leaves = len(jax.tree.leaves(apart(candidate.prepared))), len(jax.tree.leaves(candidate.micro))
    return frozenset({STATED_ROWS, *((offset + index, 0) for index in range(leaves))})


type Restoring = Callable[[], tuple[TrainState, bytes | None]]


@dataclasses.dataclass
class FitSearch[LossT, EffectsT](Ladder[LossT, EffectsT]):
    """Choose a device plan and keep each lowered program and its admission evidence for this search.
    Forecasts order attempts. XLA and the allocator decide each fit, and the walk checks coarser splits.
    A checkpoint or recorded plan takes precedence over a cold trace forecast. Host placement and the
    offloaded frontier use their own memory models."""
    lower: Lower
    options: Callable[[Candidate], jax.stages.CompilerOptions | None]
    objective: Objective[LossT, EffectsT]
    mesh: Mesh
    xla_defaults: bool
    narrow: bool
    ns_group: int | None
    base: tuple[int, int] | None
    resumed: JSON
    gathered: bool = False
    """Whether the step it lowers keeps each layer's gathered compute weights (`Rung.gathered`)."""
    loop_gathered: bool = False
    """Whether the step it lowers reads its looped decoder's block gathered once (`Rung.loop_gathered`)."""
    pipelined: bool = True
    """Whether the step it lowers compiles its own options at XLA's effort (`Rung.pipelined`)."""
    token_axes: tuple[str, ...] = ()
    """The mesh axes the run's layout may split a step's tokens over (`loop_gathering.stream_axes`), which a
    gathered
    loop's passes may hold its block whole over beside FSDP's: what `gathered_copy` prices over."""
    staged: bool = False
    """Whether the run's state holds a stacked run of the objective's layers on its stages
    (`dew.training.stages.StageLocal.sites`): a gathered loop's passes read its block by its stored layers,
    which such a state holds none of, so the search reads no block gathered there."""
    remat: Remat = "auto"
    """What the step may recompute (`FitPolicy.remat`): "auto" its whole ladder, "selective" short of each
    module's whole recomputation, "none" and "full" its start's remat alone, its head's rungs above it."""
    probes: list[Probe] = dataclasses.field(default_factory=list)
    refusals: list[Exception] = dataclasses.field(default_factory=list)
    lowered: dict[tuple[int, str], Candidate] = dataclasses.field(default_factory=dict)
    gather: Callable[[object], list] = from_every_process
    """How every process's figure is read (`from_every_process`), so each asks the same split."""
    misses: dict[tuple[str, int], MemoryMiss] = dataclasses.field(default_factory=dict)
    """What each compile that did not fit read, by its rung and split (`MemoryMiss`), which names the split
    the search asks next (`after`)."""
    alone: dict[int, int] = dataclasses.field(default_factory=dict)
    """What the arguments a step holds whatever it recomputes take past the devices' room at no temporary,
    narrow copy or batch (`held_alone`), by the split it was read at, each split's from its own arguments (a
    split step holds its update window's sums beside its state, and an objective that keeps each microbatch's
    records holds more of them the finer its split): a split so ruled out is compiled at no rung
    (`fits_here`), the whole batch's ruling out every split, which holds at least its state; absent where none
    was read over."""
    outcomes: list[dict[str, JSON]] = dataclasses.field(default_factory=list)
    """Each rung its climb asked, its start's first, in the order asked, with what it found there: fitting at
    a split, short by bytes, or refused with no shortfall measured (`said`), which its refusal states
    (`PlanRefused.asked`)."""
    live: dict[tuple[str, int], LiveSet] = dataclasses.field(default_factory=dict)
    """The live set at the peak of each compile that did not fit, by its rung and split, where its backend
    states one: what a release or a remat rung would free of it (`short`, `searched`); the start's with its
    whole schedule (`LiveSet.profile`), which its jump prices (`jumped`)."""
    banked: dict[tuple[str, int], int] = dataclasses.field(default_factory=dict)
    """By rung and split, a batch preparation's misses: the copies resident beside it (`released`)."""
    unproven: list[Rung] = dataclasses.field(default_factory=list)
    """The copy-free releases a GPU miss priced at nothing, asked last (`deferred_release`)."""
    jump: dict[str, JSON] = dataclasses.field(default_factory=dict)
    """What its jump read (`jumped`): the place and split every process read as fitting off the start's
    schedule, what the start was short by there and what the place frees, or why it read none; empty where its
    start fit. Its plan records it (`settled`)."""
    chosen: jax.stages.CompilerOptions | None = None
    fits_at: dict[str, tuple[int, tuple[Candidate, jax.stages.Compiled, jax.stages.CompilerOptions | None],
                             Companion | None, Companion | None,
                             Companion | None]] = dataclasses.field(default_factory=dict)
    sampled: Companion | None = None
    commit: Companion | None = None
    prepare: Companion | None = None
    whole: set[tuple[int, str]] = dataclasses.field(default_factory=set)
    """The splits, each at its rung (`rung`), whose commit apart did not fit (`measured`), each lowered since
    with its commit in its step's program (`stepping_whole`), a relowering's past a spill among them; another
    rung's (its Newton-Schulz groups, its options) tries its own apart."""
    ahead: AheadOfTime | None = None
    """A step compiled ahead (`dew.training.ahead`), run in place of the search's first compile where it is
    that program (`AheadOfTime.taken`), lowered as its own compile lowered it (`handed`: within its refusals,
    for its GPU, `fits_here`)."""
    provisional: bool = False
    """Whether the search judges devices other than the ones the step runs on as they will stand: before the
    state is placed (`unplaced`) or off the loop while an earlier phase holds them
    (`dew.training.ahead.LaterPlans`). It holds every executable it compiles (`executables`), one that missed
    among them, for the plan made on the devices as they stand to judge again in place of compiling it; a
    search that is not holds those that fit alone, and drops a held one that misses on its devices, which no
    plan after it asks for."""
    stated_remat: bool | None = None
    """Whether any module the run trains stated its own remat before a saved plan moved it (`remat_stated`),
    read from `objective` as it stands where None."""
    unplaced: int | None = None
    """The bytes a device holds of the state the search plans over that the devices hold none of yet, None
    where they hold it (`dew.training.compiler.StepCompiler.planned_unplaced`): each candidate is judged with
    them beside it, which its step's first call needs as it needs the copies and accumulators it builds, on
    the devices' free bytes in all (`room.available`), not on their allocators' largest block, which placing
    the state reshapes, so a state its pool's largest block cannot hold beside the step still fits. A
    candidate holds none of them (`Candidate.held`), so one cached for a placed state serves an unplaced
    one."""
    restoring: Restoring | None = None
    """Finish the state read before measuring the allocator. Its arrays can already be resident during
    compilation, so the compiler's upper limit credits them as arguments (`unplaced=0`)."""
    parting: Parting | None = None
    """How its search parted its joined Newton-Schulz stacks (`searched`), None before it climbed."""
    jumping: Rung | None = None
    """The place a jump is asking (`asked_jump`), whose miss's whole schedule is read as the start's is."""
    copies: bool = True
    """Whether a narrow rung's step reads narrow copies at all (`dew.training._candidates.copies_narrow`), the
    same on every process: where it reads none, a rung and its copy-free form lower one program, and a
    frontier reads one of them (`below`)."""
    frontier: bool = False
    """Whether the search is the offline frontier's (`dew.training.ahead.compile_ahead`), which reads the
    weights each compile gathers (`Probe.weight_gathers`): a module's text read for each, which a run's own
    search spares its start."""
    gather_rate: float | None = None
    """The bytes a second one device receives in an FSDP all-gather, where the run states its FSDP link
    (`TrainerAdvanced(links=...)`): what a microbatch more costs in the weights it gathers again (`lighter`);
    None where unstated, where the search prices a lighter place by its own step alone."""
    asked: list[Rung] = dataclasses.field(default_factory=list)
    """The rungs its search asked past the one it stood on first (`searched`), which a plan made offline asks
    none of again (`below`)."""
    folded: dict[int, Rung | None] = dataclasses.field(default_factory=dict)
    """The splits a walk steps down to past a miss whose forecast quotes room for its looped block read
    gathered (`fold_gathered`), each with the gathered rung once asked so (`fits_folded`), in place of the
    sharded fit's gathered ask after it (`gathered_beside`); none of the rungs the climb names (`asked`)."""
    executables: HeldExecutables = dataclasses.field(default_factory=HeldExecutables)
    """The run's bounded executable store. Another trainer uses JAX's persistent cache."""
    holding: set[ExecutableKey] = dataclasses.field(default_factory=set)
    """The keys of the executables it put among `executables`: each a plan may step on, until the search
    settles and drops every one but its plan's (`released_unplanned`)."""
    initial: tuple[ProbeCosts, Recorded] | None = None
    """Work the first candidate owes to the cold trace used to choose it."""
    costs: ProbeCosts = dataclasses.field(default_factory=ProbeCosts)
    """The backend work of the candidate it measures (`measured`)."""
    kernels: dict[str, JSON] = dataclasses.field(default_factory=dict)
    """What the templates' reports found where the search compiled (`admitted`): each kernel its compiles
    found spilling (`refusals.misses`, `spill_record`), each launch config they refused
    (`refusals.refused_launches`) and each region the algebra rewrote (`records.rewrites`), none the registry
    held before it searched."""

    def __post_init__(self):
        if self.remat == "full":
            # Every module at the top of its ladder, its whole recomputation, before the search starts there.
            remat_topmost(self.objective)
        self.started = json.dumps(recompute_record(self.objective), sort_keys=True)
        # Whether the run sets its remat, which it compiles at alone: a module's own, or "none" or "full".
        explicit = remat_stated(self.objective) if self.stated_remat is None else self.stated_remat
        self.remat_set = self.remat in ("none", "full") or explicit
        # The modules at their ladders' tops as the search starts, past which a "selective" one climbs none.
        self.topped = remat_topped(self.objective)
        # Every rung keeps, XLA's defaults' included, the options the modules need to compute right, as the
        # step's own (`options`) are made; the target's own policy is the compile point's
        # (`compiling.targeted`).
        self.required = compiler_options() or None

    def released_unplanned(self, planned: Planned | None, *, settled: bool = False) -> None:
        """Once a provisional plan settles, release the losing candidates' executables (a live one reserves
        communication space first) and every candidate's lowering, GBs a large step's, kept as its trace
        alone, which a trainer built anew lowers again (`forget_unplanned`); the plan's whole if none is."""
        if self.provisional and not settled:
            return
        from dew.training._candidates import forget_unplanned

        stepped = set()
        if planned is not None:
            if planned.candidate.program is not None:
                stepped.add(self.compiled_key(planned.candidate.program, planned.options))
            for companion in (planned.sampled, planned.commit, planned.prepare):
                if companion is not None and companion.lowered is not None:
                    stepped.add(self.compiled_key(companion.lowered, planned.options))
        for key in self.holding - stepped:
            self.executables.pop(key, None)
        self.holding &= stepped
        programs = [each.program for each in self.lowered.values() if each.program is not None]
        forget_unplanned(programs, None if planned is None else planned.candidate.program)

    def past_selective(self) -> bool:
        """Whether a "selective" run's climb has put a module at the top of its ladder (`remat_topped`), its
        whole recomputation, which the run asks none of (`remat`)."""
        return self.remat == "selective" and remat_topped(self.objective) > self.topped

    def admitted(self, candidates: Sequence[int], first: int, *,
                 cold: bool = False) -> tuple[Planned, tuple[Probe, ...]]:
        """The first fitting plan the split-and-rung search finds (`searched`), and every compile it made:
        each candidate compiled and judged by XLA's memory analysis of it on the devices' allocators
        (`step_fits`), the ladder walked from its first rung, each compile that misses naming the split asked
        next (`after`). Once admission succeeds, no optional alternate policy is compiled."""
        held = set(refusals.refused_launches())
        with refusals.recording() as recorded:
            split = self.searched(candidates, first, cold=cold)
        spills: list[JSON] = [spill_record(miss) for miss in recorded.missed]
        refused: list[JSON] = [refusal_record(*refusal) for refusal in refusals.refused_launches()
                               if refusal not in held]
        rewrites: list[JSON] = [rewrite_record(made) for made in recorded.rewritten]
        self.kernels.update(spills=spills, refused=refused, rewrites=rewrites)
        if split is None:
            allocators = [device_memory(device) for device in local_devices(self.mesh)]
            raise PlanRefused(self.probes, allocators, candidates, self.unmeasured_lighter(),
                              self.outcomes, self.jump, self.alone
                              ) from (self.refusals[-1] if self.refusals else None)
        return self.found(split), tuple(self.probes)

    def above(self, candidates: Sequence[int], split: int) -> tuple[Probe, ...]:
        """List frontier rungs that fit at fewer microbatches than all preceding fits.
        Remat restores the model's original head, so check higher rungs even after a miss. Try
        offloading at the last fitting top rung with its exact head settings restored."""
        # A frontier rung that misses is no checkpoint's rung missing (`fits_here`).
        self.resumed = None
        admitted, plan = self.rung_now(), self.current()
        regathered = next((probe.regathered() for probe in reversed(self.probes)
                           if probe.fits and probe.split == split and probe.rung == plan), None)
        fewer, found = list(candidates[:candidates.index(split)]), []
        top = (split, self.rung_now()) if offloads(self.objective) else None
        while fewer and recompute_more(self.objective, self.base) and not self.past_selective():
            asked = len(self.probes)
            fewest = walked(fewer, 0, self.fits_here, functools.partial(self.after, fewer))
            if fewest is not None:
                found.append(next(probe for probe in self.probes[asked:]
                                  if probe.fits and probe.split == fewest))
                fewer = fewer[:fewer.index(fewest)]
                if offloads(self.objective):
                    top = (fewest, self.rung_now())
        if top is not None:
            self.at(top[1])
            if remat_offloaded(self.objective) and self.fits_here(top[0]):
                found.append(self.probes[-1])
        if regathered and not admitted.gathered and not self.staged and not decoder_stages.scanned():
            # Where the plan's compile gathers weights again in its backward, the plan keeping each layer's
            # gathered compute weights for it, at its split and rung: another program, its speed and room its
            # compile's to tell (row 14441), listed where its backward is read to gather less, else holding
            # more for no fewer gathers. None where the plan keeps them already, whatever it gathers again (a
            # split vector, which no product names): that sibling is the plan. An unrolled stack's alone, its
            # state's layers stored apart (`staged`, which a scan follows): a scanned run's products are the
            # partitioner's, which gather through no kept copy.
            self.at(dataclasses.replace(admitted, gathered=True))
            kept = self.probes[-1].regathered() if self.fits_here(split) else None
            if kept is not None and kept < regathered:
                found.append(self.probes[-1])
        return tuple(found)

    def fitting(self, executable: jax.stages.Compiled | None, candidate: Candidate,
                options: jax.stages.CompilerOptions | None = None, *,
                role: ProgramRole = "step",
                ) -> tuple[bool, int | None, tuple[int, int, int] | None]:
        """`step_fits_admitted` of `executable` through shared `role_memory` (rows 18939, 18942, 19021)."""
        if self.restoring is not None:
            self.restoring()
            self.restoring = None
        placed = self.unplaced is None
        held, built = role_memory(
            role, candidate.held, candidate.built, candidate.prepared_live,
            unplaced=self.unplaced or 0, state_resident=candidate.state_resident,
            prepared_arg=candidate.prepared_arg, simulated=is_simulated_pool(self.mesh), placed=placed)
        return step_fits_admitted(executable, self.mesh, held, built, placed=placed,
                                  options=options, refusals=self.refusals)

    def held(self, candidate: Candidate) -> int:
        """The bytes the fit check holds beside `candidate`'s step: its own (`Candidate.held`), and the
        state's `unplaced` bytes where the devices hold none of it yet."""
        return candidate.held + (self.unplaced or 0)

    def lowering(self, split: int) -> Candidate:
        """Lower once, certifying launches; one refused configurations replaced let go (`keeping_last`)."""
        from dew.training._candidates import keeping_last

        lower = functools.partial(self.relowering, split)
        return keeping_last(lambda: refusals.lowered_aside(lower, lower, lambda candidate: candidate.program),
                            lambda candidate: candidate.program)

    def relowering(self, split: int) -> Candidate:
        """The step at `split` lowered afresh past a kernel that spilled (`Relowered`), its commit in its own
        program where its commit apart did not fit (`whole`)."""
        with stepping_whole() if (split, self.rung()) in self.whole else contextlib.nullcontext():
            return self.lower(split, self.narrow, self.ns_group, self.gathered, self.loop_gathered)

    def after(self, candidates: Sequence[int], index: int) -> int | None:
        """The split `forecast` asks after `candidates[index]` missed."""
        return self.forecast(candidates, index)[0]

    def forecast(self, candidates: Sequence[int], index: int) -> tuple[int | None, bool]:
        """Record the pool's choice and each rank's estimate. Only a measured miss excludes a split."""
        if index + 1 >= len(candidates):
            return None, False
        rung = self.rung()
        miss = self.misses.get((rung, candidates[index]))
        computed, room = index + 1, None
        if miss is not None:
            for computed in range(index + 1, len(candidates)):
                room = miss.room_at(candidates[computed])
                if room >= 0:
                    break
        read = self.gather([computed, room is not None and room >= 0])
        chosen, predicted = max(each[0] for each in read), all(each[1] for each in read)
        # The pool chooses one split. The room at it is local to the rank that made this probe.
        probe = self.last_probe(rung, candidates[index])
        if probe is not None and not probe.fits:
            split = candidates[chosen]
            if chosen != computed and miss is not None:
                room = miss.room_at(split)
            probe.work["forecast"] = {"split": split, "fits": predicted,
                                       "scaled": None if miss is None else miss.scaled, "headroom": room}
        return chosen, predicted

    def rung(self) -> str:
        return json.dumps(self.current(), sort_keys=True)

    def compiled_options(self, candidate: Candidate) -> jax.stages.CompilerOptions | None:
        """The options the search compiles `candidate` under: `required` at a rung of XLA's defaults, else the
        step's own (`options`), so a step whose options are its towers' own is that rung's program (`ladder`
        asks none such); the compile point adds the target's own (`compiling.targeted`). On a GPU, each
        compile stops after buffer assignment past the bytes no step fits in (`limited`)."""
        return self.limited(candidate, self.required if self.xla_defaults
                            else at_effort(self.options(candidate), pipelined=self.pipelined))

    def limited(self, candidate: Candidate, options: jax.stages.CompilerOptions | None
                ) -> jax.stages.CompilerOptions | None:
        """`options` with the limit past which a GPU compile of `candidate` stops after buffer assignment
        (`LIMIT_EXIT`, `compile_limit`): an attempt that cannot fit costs its assignment, not its compile. As
        given where a device states no limit or is no GPU."""
        devices = local_devices(self.mesh)
        # The fit check's own held and built bytes (`fitting`): the state's unplaced bytes count in both.
        # Before the state is placed its admission reads every argument in use already but those the state
        # places and the step builds (`fitting`): the frozen arrays its build keeps as they are, and the
        # batch, which an unplaced state's shapes hold none of (row 12882).
        resident = candidate.resident if self.unplaced is None else {
            device: max(candidate.arguments.get(device, 0) - candidate.built - self.unplaced, 0)
            for device in devices}
        limit = (compile_limit(devices, candidate.held, candidate.built, resident)
                 if all(device.platform == "gpu" for device in devices) else None)
        return options if limit is None else {**(options or {}), LIMIT_EXIT: limit}

    def compiled_key(self, lowered: jax.stages.Lowered,
                     options: jax.stages.CompilerOptions | None) -> ExecutableKey:
        """`lowered`'s executable's key under `options` on the search's devices (`compiled_key`), but its
        compile's limit (`LIMIT_EXIT`), which reads the allocator as each compile starts and stops no
        executable the search holds (`limit_exited`): one program's key, whatever the devices held beside
        it."""
        return compiled_key(lowered, unlimited(options), local_devices(self.mesh))

    def measured(self, split: int, candidate: Candidate) -> tuple[
            jax.stages.CompilerOptions | None, Candidate, jax.stages.Compiled | None, Probe,
            jax.stages.Compiled | None]:
        """Compile or load a candidate. Admission includes its sampled step and any separate commit.
        Return the actual lowering and executable after spill handling, along with the measured program."""
        from dew.training._candidates import forget_unplanned, keeping_last

        options = self.compiled_options(candidate)
        taken, ahead = self.ahead is not None, self.ahead
        began = time.perf_counter()
        early, firsts, relowered = None, [], None
        looked = self.compiled_key(candidate.lowered, options)
        # Taken where every process holds it alone: each holds its own by its own code's bytes, and one
        # compiling while a peer takes its own would wait on XLA's compile as the peer steps on.
        kept = self._taken(looked)
        assignment = tuple(self.mesh.devices.flat) if ahead is not None else ()
        if ahead is not None:
            self.costs.whole = False
            executable, self.ahead = admitted_or_missed(
                lambda: ahead.taken(candidate.lowered, options, devices=assignment), self.refusals), None
        elif kept is not None:
            executable, taken = kept, True
        else:
            # Start the sampled compile alongside the first step. After a miss, admit the step first.
            missed = any(not probe.fits for probe in self.probes)
            early = None if candidate.sampled is None or missed else candidate.sampled()
            programs = [(candidate.lowered, options)] + ([] if early is None else [(early, options)])
            with self.costs.compiling(len(programs)):
                firsts = compiling.attempts(programs)
            relower, first = Relowered(lambda: self.relowering(split)), candidate
            # Each step a spill relowered but the last let go (`keeping_last`), every one where it raises.
            executable = keeping_last(lambda: compiled_if_it_fits(first.lowered, options, self.refusals,
                                                                  relower=relower, first=firsts[0]),
                                      lambda _: relower.candidate(first).program)
            relowered, candidate = relower, relower.candidate(first)
            if candidate is not first:  # Its first lowering let go too.
                forget_unplanned([first.lowered])
        fit, headroom, admitted = self.fitting(executable, candidate, options)
        judged = executable
        # Its lowering's own key, derived again only where a spill relowered it.
        key = looked if relowered is None or relowered.last is None else self.compiled_key(
            candidate.lowered, options)
        if ahead is None:
            self._retain(key, executable, fit=fit, cached=kept is not None)
        self.sampled = None
        if fit and candidate.sampled is not None:
            if ahead is not None and ahead.sampled is not None:
                # The sampled step compiled ahead with the step, lowered and loaded as its compile lowered it
                # (`handed`, its runtime probes held), which its target compiles none of.
                with handed(ahead):
                    sampled = candidate.sampled()
                    sampled_ahead = ahead.sampled
                    loaded = admitted_or_missed(
                        lambda: sampled_ahead.taken(sampled, assignment, options), self.refusals)
                self.sampled = None if loaded is None else Companion(sampled, loaded)
                fit, headroom, admitted = self.fitting(loaded, candidate, options)
            else:
                beside = early if relowered is not None and relowered.last is None else None
                self.sampled, (fit, headroom, admitted) = self._companion(
                    split, candidate, candidate.sampled() if beside is None else beside, options,
                    sampled=True, first=None if beside is None else firsts[1])
            judged = None if self.sampled is None else self.sampled.executable
            if not fit:
                self.sampled = None
        self.prepare, prep_room = None, None
        if fit and candidate.prepare is not None:
            if ahead is not None and ahead.prepare is not None:
                with handed(ahead):
                    prep_lowered = candidate.prepare()
                    prep_ahead = ahead.prepare
                    loaded_prep = admitted_or_missed(
                        lambda: prep_ahead.taken(prep_lowered, assignment, options), self.refusals)
                self.prepare = None if loaded_prep is None else Companion(prep_lowered, loaded_prep)
                prep_fit, prep_room, prep_admitted = self.fitting(
                    loaded_prep, candidate, options, role="prepare")
            else:
                self.prepare, (prep_fit, prep_room, prep_admitted) = self._companion(
                    split, candidate, candidate.prepare(), options, kind="prepare")
            if not prep_fit:
                # Its preparation's miss, judged by its own memory, admission and room (none where refused).
                judged = None if self.prepare is None else self.prepare.executable
                fit, self.prepare, admitted, headroom = False, None, prep_admitted, prep_room
                self.banked[(self.rung(), split)] = candidate.freed
        self.commit, commit_room = None, None
        if fit and candidate.commit is not None:
            self.commit, (committed, commit_room, _) = self._companion(
                split, candidate, candidate.commit(), options, kind="commit")
            if not committed:
                # Commit apart does not fit: fall back to committing inside the step (`stepping_whole`).
                self.whole.add((split, self.rung()))
                self.commit = None
                forget_unplanned([candidate.lowered])  # Its step whole another program, this let go.
                retry = self.measured(split, self.lowering(split))
                retried = dataclasses.replace(retry[3], compile_seconds=time.perf_counter() - began)
                return *retry[:3], retried, retry[4]
        seconds = time.perf_counter() - began
        # Its memory the executable's whose fit it states, the sampled step's where it stood for the step: one
        # measurement its refusal, its diagnostics and its splits' forecast all read.
        probe = Probe.read(split, candidate, self.current(), fit, headroom, judged, self.held(candidate),
                           gathers=self.gathers(executable))
        probe = dataclasses.replace(probe, ahead=taken, compile_seconds=seconds,
                                    admitted=admitted, commit=commit_room, prepare=prep_room)
        return options, candidate, executable, probe, judged

    def _taken(self, key: ExecutableKey | None) -> jax.stages.Compiled | None:
        """The executable the run's searches hold at `key`, where every process holds its own; None where a
        process asks for none."""
        held = None if key is None else self.executables.get(key)
        if not all(self.gather(held is not None)) or held is None:
            return None
        self.costs.whole &= held.whole
        return held.executable

    def _retain(self, key: ExecutableKey, executable: jax.stages.Compiled | None, *,
                fit: bool, cached: bool) -> None:
        """Only a provisional search can reuse a miss when the state is placed."""
        if not fit and not self.provisional:
            # A peer's miss can force a fresh compile despite a local entry.
            self.executables.pop(key, None)
        elif not cached and executable is not None and not limit_exited(executable):
            self.executables.hold(key, Held(executable, self.costs.whole), code_bytes(executable))
            self.holding.add(key)

    def _companion(self, split: int, candidate: Candidate, lowered: jax.stages.Lowered,
                   options: jax.stages.CompilerOptions | None, *, sampled: bool = False,
                   kind: Literal["sampled", "commit", "prepare"] | None = None,
                   first: compiling.Attempt | None = None):
        """Load or compile a companion program and admit it under the same policy as the step."""
        role = "sampled" if sampled else (kind or "commit")
        key = self.compiled_key(lowered, options)
        kept = self._taken(key if first is None else None)

        def again():
            nonlocal lowered, key
            from dew.training._candidates import keeping_last

            step = keeping_last(lambda: self.relowering(split), lambda _: None)  # For its companion alone.
            lower = step.sampled if role == "sampled" else step.prepare if role == "prepare" else step.commit
            assert lower is not None
            lowered = lower()
            key = self.compiled_key(lowered, options)
            return lowered

        with self.costs.compiling(int(kept is None and first is None)):
            compiled = kept if kept is not None else compiled_if_it_fits(
                lowered, options, self.refusals, relower=again, first=first)
        admission = self.fitting(compiled, candidate, options, role=role)
        self._retain(key, compiled, fit=admission[0], cached=kept is not None)
        return (None if compiled is None else Companion(lowered, compiled)), admission

    def fits_here(self, split: int) -> bool:
        if self.ruled_out(split):
            # Its arguments alone are past the devices' room at every rung: no compile asks it again.
            return False
        rung = self.current()
        key = (split, json.dumps(rung, sort_keys=True))
        # Returning from a speculative walk to the base can cross an earlier miss. A refusal is
        # common to the pool even where only one rank's allocator reported a shortfall.
        if key in self.lowered and any(probe.split == split and probe.rung == rung
                                       and not probe.fits for probe in self.probes):
            return False
        # A forecast alone never skips the coarser check. Even with no scratch and perfect
        # donation it needs the same queued batches as the measured fit. Placement can free
        # buffers, so this shortcut applies only to the placed search, never its first probe.
        if self.unplaced is None and not self.frontier:
            finer = next((program[0] for n, program, *_ in self.fits_at.values() if n > split), None)
            if finer is not None:
                room = ceiling_headroom(local_devices(self.mesh), 0, finer.queued, 0)
                if any(self.gather(room is not None and room < 0)):
                    _log.info("split %d cannot hold even the queued inputs", split)
                    return False
        ledger, recorded = self.initial or (ProbeCosts(), Recorded())
        self.initial, self.costs = None, ledger
        with recording(recorded), ledger.measuring():
            if key not in self.lowered:
                with handed(self.ahead):
                    self.lowered[key] = self.lowering(split)
            refused = len(self.refusals)
            self.chosen, candidate, executable, probe, judged = self.measured(split, self.lowered[key])
        failure = self.refusals[-1] if len(self.refusals) > refused else None
        refused_by = (None if probe.fits or (failure is None and judged is not None)
                      else "no executable" if failure is None else f"{type(failure).__name__}: {failure}")
        work: dict[str, JSON] = {
            "verdicts": {str(outcome): count for outcome, count in recorded.verdicts.items()},
            "cache_hits": ledger.hits, "cache_misses": ledger.misses, "backend": ledger.backend()}
        probe = dataclasses.replace(probe, refusal=refused_by, work=work, spent=ledger.elapsed,
                                    whole=ledger.whole)
        self.lowered[key] = candidate
        fit, headroom = probe.fits, probe.headroom
        self.probes.append(probe)
        _log.log(logging.INFO if fit else logging.WARNING, SEARCHED, key[1], split, probe.rows,
                 probe.compile_seconds, probe)
        if not fit and headroom is not None and probe.temp is not None:
            # The measured program's peak, the sampled variant's too; none of a preparation's, whose schedule
            # no remat or step place reads (`banked`): its temporaries, each microbatch's, scale whole.
            prepared = (key[1], split) in self.banked
            live = None if judged is None or prepared else LiveSet.of(
                judged, batch_rows(candidate), profiled=not self.asked or self.rung_now() == self.jumping)
            # Its temporaries a microbatch's rows scale, as its live set states them, those it states no
            # provenance of among them (the most a split can free of them); every one where it states none.
            scaled = probe.temp if live is None else live.scaled + live.unknown
            self.misses[(key[1], split)] = MemoryMiss(split, scaled, -headroom,
                                                      None if live is None else live.profile)
            if live is not None:
                self.live[(key[1], split)] = live
                work["temporary_bytes"] = {**live.allocation,
                                           "outside_assignment": probe.temp - live.allocation["allocated"]}
                work["schedule"] = "complete" if live.profile is not None else (
                    "missing" if not self.asked or self.rung_now() == self.jumping else "not_requested")
                # A miss says what its peak holds: its heaviest buffers by the op and names that made them.
                heaviest = live.heaviest(12)
                work["peak_buffers"] = [{"bytes": size, "buffers": buffers, "op": op, "names": list(names)}
                                        for size, buffers, op, names in heaviest]
                held = live.allocation["allocated"]
                said = (f"{gib(size)} ({buffers}x {', '.join(names) or 'unnamed'} @ {op[-64:]})"
                        for size, buffers, op, names in heaviest)
                _log.warning("%s at %d microbatches: %s of temporaries assigned, %s outside; its heaviest "
                             "buffers at the peak: %s", key[1], split, gib(held), gib(probe.temp - held),
                             "; ".join(said))
            else:
                work["schedule"] = "no_assignment"
        if fit:
            assert executable is not None
            self.fits_at[key[1]] = (
                split, (candidate, executable, self.chosen), self.sampled, self.commit, self.prepare)
            return True
        from dew.training._candidates import forget_unplanned

        forget_unplanned([candidate.lowered])  # A miss's MLIR holds each kernel's module: GBs.
        self.lowered[key] = candidate = dataclasses.replace(candidate, program=None, commit=None)
        self.held_alone(split, candidate)
        if self.resumed is not None:
            _log.warning("the step does not fit the devices at the rung its checkpoint trained on (%s); from "
                         "here the resumed run computes otherwise than the run it continues", self.resumed)
            self.resumed = None
        return False

    def held_alone(self, split: int, candidate: Candidate) -> None:
        """Rule out `split`, a compile of which missed, where some process's devices cannot hold its arguments
        alone (`alone`): the bytes its prepared state places on a device (`placed_bytes`: its trees and this
        split's update window, no narrow copy or batch) past that device's allocator limit (`bytes_limit`),
        whatever else it holds now, which no later reading can fit. No remat or parting of its stacks frees
        an argument, so no rung fits at that split, and, read at the whole batch, at none (row 15669); each
        split by its own arguments, every process alike."""
        over = None
        devices = local_devices(self.mesh)
        limits = [(device, limit) for device in devices
                  if (limit := device_memory(device).get("bytes_limit")) is not None]
        if devices and len(limits) == len(devices):
            state = apart(dataclasses.replace(candidate.prepared, compute=None))
            sizes = device_bytes(state, devices, memory="device")
            over = max(sizes[device] - limit for device, limit in limits)
        read = [value for value in self.gather(over) if value is not None]
        if read and max(read) > 0:
            self.alone[split] = max(read)

    def ruled_out(self, split: int) -> bool:
        """Whether `split` is ruled out by arguments alone (`alone`): its own read over, or the whole batch's,
        which every split holds at least."""
        return 1 in self.alone or split in self.alone


    def told(self, admitted: Planned) -> None:
        """Tell a run that kept the remat it set itself how to learn what else fits: a run compiles its own
        rung alone (row 2111), and planning it ahead at each policy, with each GPU's memory stated
        (`--target.capacity-gib`), compiles the others offline."""
        remat = admitted.rung["remat"]
        if self.remat_set and json.dumps(remat, sort_keys=True) == self.started:
            _log.info("the run sets remat %r and compiles at it alone; dew lower target:ahead with "
                      "--target.capacity-gib plans it on its GPUs offline, at each remat "
                      "policy asked, to tell what else fits", remat)

    def own_defaults(self) -> tuple[tuple[bool, bool], ...]:
        """The XLA options each place of the ladder is asked under, in order (`Rung.options`, which `ladder`
        reads against its start's): the step's own at XLA's effort, then at XLA's default effort, which holds
        less, then XLA's defaults where those are another program (`compiled_options`): the step's own options
        as its program reads them, the compile's stop past the limit no option of the program's (`limited`),
        are XLA's defaults or not."""
        own = ((False, True), (False, False))
        return (*own, (True, False)) if unlimited(self.chosen) != self.required else own

    def tiers(self, start: Rung, defaults: Sequence[tuple[bool, bool]]) -> list[tuple[bool, bool]]:
        """`defaults` (`own_defaults`) as `start`'s ladder asks them: the effort a step over these devices
        compiles at none of (`memory.pipelines`) read as `start` reads it, one program; and a start compiled
        at XLA's default effort, as a run resumed from a record before efforts, climbing at it."""
        pipelining = pipelines(self.mesh.devices.size)
        tiers: list[tuple[bool, bool]] = []
        for on, effort in defaults:
            if not on and not pipelining:
                effort = start.pipelined
            elif not on and effort and not start.pipelined:
                continue
            if (on, effort) not in tiers:
                tiers.append((on, effort))
        return tiers

    def ladder(self, start: Rung, narrow: bool, ns_group: int | None, *, remat_set: bool,
               defaults: Sequence[tuple[bool, bool]]) -> list[list[Rung]]:
        """Group unasked head and XLA alternatives by increasing remat, restoring the objective
        afterwards. A user-pinned policy allows only the head changes within that policy, and, short of a run
        recomputing nothing ("none"), the places its `auto` loops' passes move to on its rungs
        (`keeping.same_rungs`, row 17771)."""
        tiers = self.tiers(start, defaults)
        self.at(start)
        places = [Rung.of(self.objective, xla_defaults=False, narrow=narrow, ns_group=ns_group)]
        while recompute_more(self.objective, self.base) and not self.past_selective():
            place = Rung.of(self.objective, xla_defaults=False, narrow=narrow, ns_group=ns_group)
            if remat_set and (self.remat == "none" or not keeping.same_rungs(place.modules, start.modules)):
                continue
            places.append(place)
        ladder: list[list[Rung]] = []
        for place in places:
            if not ladder or ladder[-1][0].modules != place.modules:
                ladder.append([])
            ladder[-1].extend(dataclasses.replace(place, xla_defaults=on, pipelined=effort)
                              for on, effort in tiers)
        self.at(start)
        own = (start.modules, start.tile, start.fused, start.options)
        ladder = [[rung for rung in rungs if (rung.modules, rung.tile, rung.fused, rung.options) != own]
                  for rungs in ladder]
        return [rungs for rungs in ladder if rungs]

    def prospective(self, start: Rung, candidates: Sequence[int]) -> tuple[Rung, int] | None:
        """Price named residuals before the first GPU compile, XLA's or Rime's plugin's (`is_gpu`). Their
        logical bytes guide ordering only. XLA can fuse them, keep unnamed values, change their placement
        or rematerialize them."""
        devices = local_devices(self.mesh)
        if not is_gpu(self.mesh.devices.flat[0].platform):
            return None
        split = candidates[0]
        ledger = ProbeCosts()
        with recording(Recorded()) as algebra, ledger.measuring():
            candidate = self.lowering(split)
        self.lowered[split, self.rung()] = candidate
        self.initial = ledger, algebra
        limits = [device_memory(device).get("bytes_limit") for device in devices]
        named = ({} if candidate.traced is None or None in limits else
                 keeping.named_saves(candidate.traced, candidate.share))
        room = min((limit - candidate.arguments.get(device, 0)
                    for device, limit in zip(devices, limits, strict=True) if limit is not None), default=0)
        # Leave a roomy start alone. Every rank enters the same ladder or none does.
        if not all(self.gather(bool(named) and 0 < room < sum(size for size, _ in named.values()))):
            return None
        rungs = [start, *self.recomputing(start, start.narrow, start.ns_group)]
        offers = []
        for at, rung in enumerate(rungs):
            if (policy := keeping.stated(rung.trained)) is None:
                continue
            held = sum(size for name, (size, _) in named.items()
                       if not policy.drops(policy.scope, (name,)))
            offers.extend((at, index) for index, finer in enumerate(candidates)
                          if held * split <= room * finer)
        common = set.intersection(*(set(map(tuple, each)) for each in self.gather(offers)))
        if not common:
            return None
        at, index = min(common)
        self.kernels["trace_forecast"] = {"rung": at, "split": candidates[index], "room": room}
        return rungs[at], index

    def searched(self, candidates: Sequence[int], first: int, *, cold: bool = False) -> int | None:
        """Try the cold trace forecast or the saved start, then use each miss's buffer assignment.
        A failed forecast leaves the original ladder intact."""
        start = self.rung_now()
        stated = keeping.stated(start.trained)
        if cold and not self.remat_set and not self.loop_gathered and stated is not None:
            picked = self.prospective(start, candidates)
            if picked is not None:
                rung, index = picked
                self.at(rung)
                if (split := walked(candidates, index, self.fits_here,
                                    functools.partial(self.after, candidates), coarsest=0)) is not None:
                    self.asked = [rung]
                    split = self.repriced(candidates, start, split, [])
                    return self.gathered_beside(self.rung_now(), split)
                self.at(start)
        self.folded, self.unproven = {}, []
        split, resumed = self.start_walked(candidates, first)
        if split is None and start.loop_gathered:
            start, (split, resumed) = self.sharded(start), self.start_walked(candidates, first)
        # The rungs walked already: none is asked again; and each as its record names it (a start missed read
        # gathered no place the climb reads, its name the sharded one's). A walk's gathered fold is none of
        # the climb's (`folded`).
        self.asked = [start]
        if split is not None:
            split = self.repriced(candidates, start, split, [])
            return self.gathered_beside(self.rung_now(), split)
        named = [self.rung()]
        try:
            if self.ruled_out(1):
                raise _NoneFits
            split = self.climbed(candidates, start, resumed, named)
            if split is not None:
                split = self.repriced(candidates, start, split, named)
        except _NoneFits:
            split = None
        self.said(named)
        # The rung the climb fit at asks its looped block read gathered as a fitting start's does (row 16021).
        return None if split is None else self.gathered_beside(self.rung_now(), split)

    def at_default_effort(self, place: Rung, ask: Ask) -> int | None:
        """A place missing at XLA's effort, the start or the one its jumps reached (`jumps`), asked at the
        default effort: the same program, scheduled without the buffers its pipelined collectives and
        twice-unrolled loops hold. The split it fits at, else None."""
        if not place.pipelined or place.xla_defaults or not pipelines(self.mesh.devices.size):
            return None
        return ask(dataclasses.replace(place, pipelined=False), "the step does not fit the devices at XLA's "
                   "effort O1; compiling it again at XLA's default effort (%s)")

    def climbed(self, candidates: Sequence[int], start: Rung, resumed: tuple[int, int] | None,
                named: list[str]) -> int | None:
        """`searched`'s climb past its start's walk, which missed (`start_walked`: where it stopped,
        `resumed`), each rung it asks named in `named` as its record names it; `_NoneFits` where the whole
        batch's arguments alone are read past the devices' room as it climbs (`ruled_out`)."""
        after = functools.partial(self.after, candidates)

        def ask(rung: Rung, said: str, first: int = 0, coarsest: int = 0, *,
                once: bool = False) -> int | None:
            # From `candidates[first]` past a fit down to `candidates[coarsest]`, or there alone (`once`); the
            # search ended where the whole batch's arguments alone were read past the devices' room.
            if self.ruled_out(1):
                raise _NoneFits
            self.asked.append(rung)
            self.at(rung)
            named.append(self.rung())
            _log.warning(said, named[-1])
            return self.kept_walked(candidates, first, rung, (lambda _: None) if once else after,
                                    first if once else coarsest)

        narrow, group = self.narrow, self.ns_group
        # A run that states its own group notes no joined sets, so it parts nothing (`Parting.after`); a
        # search resumed at a group a plan chose parts on from it.
        parting = self.parting = Parting(self.stacks_count(), self.gather, sets=self.stacks_agreed())

        def parted(rung: Rung, first: int = 0, *, once: bool = False) -> int | None:
            return self.parted(rung, parting, named, ask, candidates[first], first, once=once)

        # A start whose miss peaks in its update (`peaks_in_update`) moves with the update alone: XLA's effort
        # and recomputation schedule the forward and the backward, and a jump's dropped copies are the step's
        # reads, none of the update's values. Its stacks parted, as many joined at a time as cover the miss
        # (`Parting.after`), are its second compile, its narrow copies and XLA effort kept (row 19914: a
        # looped MoE step on 2 x H100 compiled at XLA's default effort, then a jump without its copies, then
        # parted).
        if parting.estimate and self.peaks_in_update(named[0]) and (split := parted(start)) is not None:
            return split
        # Try the most promising place first. Every split left untried remains available below.
        split, jumped = self.jumps(start, narrow, group, candidates, named, ask, parted, resumed)
        if split is not None:
            return split
        missed = self.short(named[0])
        if (split := parted(start)) is not None:
            return split
        ordered, read, _ = self.by_shortfall(self.recomputing(start, narrow, group), missed)
        for rung in ordered:
            if rung in self.asked:
                continue
            split = ask(rung, "the step does not fit the devices; compiling it again recomputing more at %s")
            said = keeping.stated(rung.trained)
            if split is None and rung == read and missed is not None and said is not None:
                self.moved(named[-1], None, missed[1].frees(said.drops), missed[0])
            if split is None:
                split = parted(rung)
            if split is not None:
                return split

        def alternatives(defaults):
            return (rung for places in self.ladder(start, narrow, group, remat_set=self.remat_set,
                                                    defaults=defaults) for rung in places)

        if narrow and any(candidate.copies for candidate in self.lowered.values()):
            # Where even removing the entire copy bank and all its casts would leave the
            # measured peak over budget, try the unmeasured heads before the copy-only variant.
            dropped = dataclasses.replace(start, narrow=False)
            if dropped not in self.asked and any(self.gather(self.copies_short(named[0]))):
                owned = alternatives(self.own_defaults()[:2])
                for rung in (place for place in owned if place not in self.asked):
                    split = ask(rung, "trying a smaller head before dropping copies: %s") or parted(rung)
                    if split is not None:
                        return split
            split, narrow = self.without_copies(start, named, ask, parted)
            if split is not None:
                return split
        rungs = list(alternatives(self.own_defaults()))
        if (split := self.past_copies(rungs, start, named, ask, parted)) is not None:
            return split
        # Parting estimates only change the order. Try every deferred variant before refusing.
        for variant in parting.deferred:
            if variant in self.asked:
                continue
            split = ask(variant, "no rung fits the devices with its Newton-Schulz stacks joined; compiling "
                        "one again joining them one at a time (%s)")
            if split is not None:
                return split
        split = self.untried(candidates, jumped, self.fits_here)
        return split if split is not None else self.unproven_asked(ask, parted)

    def repriced(self, candidates: Sequence[int], start: Rung, split: int, named: list[str]) -> int:
        """The split the search fit at (`split`, at the place it stands on), or another place's where its
        update is the faster (row 16509): the fit's split at a lighter remat compiled at XLA's default
        effort where the fit's is XLA's effort (`unpipelined`), then a coarser split at the heavier remat its
        miss there reads as fitting (`by_shortfall`), then finer splits at the lighter remats that keep a
        recurrence the fit replays (`lighter`); each compiled only where its update's roofline is below the
        fit's (`Priced`), every process alike, the first taken that fits. A GPU's step alone, its weights
        split on a stated FSDP link's alone (`parameter_axes`), its gathers read (none past 2 GiB, the fit
        kept); after fits."""
        from dew.nn.kernels.generation import device_target

        fit, device = self.rung_now(), self.mesh.devices.flat[0]
        coarse = max((each for each in candidates if each < split and not self.ruled_out(each)), default=None)
        finer = [each for each in candidates if each > split and not self.ruled_out(each)]
        if not is_gpu(device.platform):
            return split
        places = [start, *self.recomputing(start, self.narrow, self.ns_group)]
        # The ladder is read from the start, the search put back at the fit it prices against.
        self.at(fit)
        at = next((at for at, place in enumerate(places) if place.modules == keeping.unkept(fit.modules)), 0)
        heavier = [] if coarse is None else places[at + 1:]
        dropped = keeping.recurrent_drops(fit.trained)
        lighter = [place for place in places[:at] if finer and dropped
                   and (kept := keeping.recurrent_drops(place.trained)) is not None and kept < dropped]
        # A fit at XLA's effort, whose pipelined collectives and twice-unrolled loops hold buffers a lighter
        # remat's step at XLA's default effort does not: a jump from a miss at XLA's effort prices no effort
        # change (`ladder.predicted_short`), so a looped hybrid's step over several GPUs that fit 'minimal'
        # at the default effort stood on 'save_dot_except_mlpwi', recomputing every MLP's input projections
        # (row 20922).
        effortless = fit.pipelined and pipelines(self.mesh.devices.size)
        unpipelined = [dataclasses.replace(fit, modules=place.modules, pipelined=False)
                       for place in places[:at]] if effortless else []
        if not heavier and not lighter and not unpipelined:
            return split
        target = device_target(device)
        weights = parameter_axes(self.mesh.axis_names)
        mixed = self.gather_rate and any(self.mesh.shape[axis] > 1 for axis in weights if axis != FSDP_AXIS)
        read = self.update_priced(split, target)
        if not all(self.gather(read is not None and not mixed)) or read is None:
            return split
        priced = Priced(target, split, read.most(split), read.synchronous + read.asynchronous)
        # A schedule overlaps the gathers it starts apart with its compute, at most all of them, and none it
        # runs as one op: at XLA's effort those it pipelines among them (`memory.EFFORT`), at the default
        # effort fewer. Each update is priced so, the fit's and each place's at the default effort by its
        # own compile's gathers (`Updated.least`, `unpipelined`).
        taken = (None if not unpipelined else self.unpipelined(
            unpipelined, split, named, priced._replace(seconds=read.least(split))))
        if taken is None and coarse is not None:
            taken = self.coarser(coarse, heavier, split, named, priced)
        return taken if taken is not None else self.lighter(finer, lighter, split, named, priced)

    def unpipelined(self, lighter: Sequence[Rung], split: int, named: list[str], priced: Priced
                    ) -> int | None:
        """`split` at the lightest of `lighter`, the places lighter than a fit at XLA's effort, each at XLA's
        default effort, that fits and updates faster than the fit `priced` (its bound, `Updated.least`:
        `repriced`): asked while its roofline alone is faster (`cheaper`), taken where its own update is,
        read of its own compile's gathers as the fit's are (`update_priced`, `Updated.least`). The lightest
        first, whose miss measures the default effort's schedule no quote at XLA's effort read, then the
        lightest its live set reads as fitting (`by_shortfall`, none lighter than it asked), each miss's own
        read naming the next, in the ladder's order where some process's miss prices them not
        (`priced_drops`: no live set, or a place stating no recompute); None, the search put back at the fit,
        where every process's miss prices the rest and reads none as fitting, or the next is no faster."""
        fit, rungs = self.rung_now(), list(lighter)
        while rungs:
            place = rungs.pop(0)
            self.at(place)
            if not self.cheaper(split, priced._replace(gathered=0.0)):
                break
            if place not in self.asked:
                self.asked.append(place)
                named.append(self.rung())
            if self.fits_here(split):
                read = self.update_priced(split, priced.target)
                cost = None if read is None else read.least(split)
                if all(self.gather(cost is not None and cost < priced.seconds)):
                    return split
                _log.info("the step fits at %s at %d microbatches but updates in %s s beside its gathers, "
                          "the fit at XLA's effort in no less than %.3g s", self.rung(), split,
                          "unread" if cost is None else f"{cost:.3g}", priced.seconds)
                break
            _, read, measured = self.by_shortfall(rungs, self.short(self.rung()))
            if read is not None:
                rungs = rungs[rungs.index(read):]
            elif measured:
                break
        self.at(fit)
        return None

    def update_priced(self, split: int, target: GpuTarget) -> Updated | None:
        """The update of the step that fit at the place the search stands on (`fits_at`), at `split`
        microbatches (`Updated`): its roofline, and its compile's weight gathers at `gather_rate`
        (`weight_gathers_apart`; none where the run states no link); None where either is unread."""
        from dew.training._candidates import step_weights

        _, (candidate, executable, _), _, commit, prepare = self.fits_at[self.rung()]
        if commit is not None and (kept := commit.lowered) is not None:  # Its commit's lowering, not again.
            candidate = dataclasses.replace(candidate, commit=lambda: kept)
        if prepare is not None and (kept_p := prepare.lowered) is not None:
            candidate = dataclasses.replace(candidate, prepare=lambda: kept_p)
        seconds = update_seconds(candidate, split, target)
        gathers = weight_gathers_apart(executable, step_weights(executable)) if self.gather_rate else (0, 0)
        if seconds is None or gathers is None:
            return None
        fsdp = self.mesh.shape.get(FSDP_AXIS, 1)  # Each device gathers the shards it does not hold.
        return Updated(seconds, *(0.0 if not each else each * (fsdp - 1) / fsdp / self.gather_rate
                                  for each in gathers))

    def cheaper(self, split: int, priced: Priced) -> bool:
        """Whether the step at the place the search stands on, at `split` microbatches (lowered here), updates
        faster than the fit `priced` reads (`Priced`), every process alike."""
        key, measured = (split, self.rung()), None
        if key in self.lowered and self.lowered[key].program is None:
            return True  # A miss whose lowering was let go, crossed: `fits_here` reads its miss again.
        if key not in self.lowered:  # Its lowering's work its compile's probe's (`initial`).
            measured = ProbeCosts(), Recorded()
            with recording(measured[1]), measured[0].measuring(), handed(self.ahead):
                lowered = self.lowering(split)
                if lowered.commit is not None:  # Its commit lowered once, priced and compiled alike.
                    commit = lowered.commit()
                    lowered = dataclasses.replace(lowered, commit=lambda: commit)
                if lowered.prepare is not None:  # Its prepare lowered once, priced and compiled alike.
                    prepared = lowered.prepare()
                    lowered = dataclasses.replace(lowered, prepare=lambda: prepared)
                self.lowered[key] = lowered
        seconds = update_seconds(self.lowered[key], split, priced.target)
        cost = None if seconds is None else seconds + split * priced.gathered
        if not all(self.gather(cost is not None and cost < priced.seconds)):
            return False
        if measured is not None:
            self.initial = measured
        _log.info("the step fit at %d microbatches updates in %.3g s by its roofline; compiling it at %s at "
                  "%d, %.3g s", priced.split, priced.seconds, self.rung(), split, cost)
        return True

    def coarser(self, coarse: int, heavier: Sequence[Rung], split: int, named: list[str],
                priced: Priced) -> int | None:
        """`coarse`, the next coarser split than the fit's, at a `heavier` remat, at the fit's head and
        options: from the one its miss there reads as fitting (`by_shortfall`: the lightest whose named drops
        cover the shortfall), each heavier in turn while it updates faster (`cheaper`); the first that fits
        taken, None where none is read, priced so or fits."""
        fit = self.rung_now()
        miss, live = self.misses.get((self.rung(), coarse)), self.live.get((self.rung(), coarse))
        missed = None if miss is None or live is None else (miss.shortfall, live)
        rungs = [dataclasses.replace(fit, modules=place.modules) for place in heavier]
        _, read, _ = self.by_shortfall(rungs, missed)
        if read is None:
            return None
        for place in rungs[rungs.index(read):]:
            self.at(place)
            if not self.cheaper(coarse, priced):
                break
            if place not in self.asked:
                self.asked.append(place)
                named.append(self.rung())
            if self.fits_here(coarse):
                return coarse
        self.at(fit)
        return None

    def lighter(self, finer: Sequence[int], lighter: Sequence[Rung], split: int, named: list[str],
                priced: Priced) -> int:
        """The fit's split, or one of the `finer` at a `lighter` remat, each keeping more of a recurrence's
        values the fit recomputes (`keeping.RECURRENT`), whose replay reads memory more than it computes:
        each, lightest first, at the fit's head and options, over the finer splits from the coarsest, each
        miss's forecast naming the next (`after`), while it updates faster (`cheaper`); the first that fits
        taken."""
        fit = self.rung_now()
        for place in (dataclasses.replace(fit, modules=place.modules) for place in lighter):
            self.at(place)
            index: int | None = 0
            while index is not None and self.cheaper(finer[index], priced):
                if place not in self.asked:
                    self.asked.append(place)
                    named.append(self.rung())
                if self.fits_here(finer[index]):
                    return finer[index]
                index = self.after(finer, index)
        self.at(fit)
        return split

    def jumps(self, start: Rung, narrow: bool, group: int | None,
              candidates: Sequence[int], named: list[str], ask: Ask,
              parted: Parted, resumed: tuple[int, int] | None = None) -> tuple[int | None, list[Rung]]:
        """Price one jump from the starting miss, at the split and narrow copies it missed with, and ask it:
        its place walked past a fit (`asked_jump`), its Newton-Schulz stacks parted where its miss leaves
        them so (`parted`). On a miss, price remaining places from its schedule. A jump priced closest
        where none cleared is the last the search asks (`asked_closest`). Past the jumps' misses, or where no
        jump reads a place, the place they reached at XLA's default effort (`at_default_effort`: an effort
        change only past the remat jump's miss, row 19657), then the climb (`climbed`)."""
        jumped: list[Rung] = []
        source = start
        # Each successful quote adds a previously unasked rung. The search is
        # exhausted when the schedules have no common unasked candidate.
        while True:
            jump = self.jumped(source, narrow, group, candidates, named[self.asked.index(source)])
            if jump is None and resumed is not None:
                # The deferred walk measures the missing product at the finer split.
                # Use that schedule before changing XLA options or climbing every rung.
                source = self.jumping = start
                self.at(start)
                split = walked(candidates, resumed[0], self.fits_here,
                               functools.partial(self.after, candidates), coarsest=resumed[1] + 1)
                self.jumping = resumed = None
                if split is not None:
                    return split, jumped
                continue
            if jump is None:
                break
            if jump.closest:
                return self.asked_closest(jump, start, candidates, named, ask, parted), jumped
            if (split := self.asked_jump(jump, candidates, named, ask)
                    or parted(jump.rung, jump.first)) is not None:
                return split, jumped
            jumped.append(jump.rung)
            # A release of the copies alone that missed gives them back: the next jump is priced from their
            # source, where one from the release charged a place keeping them their whole bank, whatever less
            # the release measured them to hold (a GPU's step casts its weights whole without them).
            if jump.rung != dataclasses.replace(source, narrow=False):
                source = jump.rung
        if (split := self.at_default_effort(source, ask)) is not None:
            return split, jumped
        self.at(start)
        return None, jumped

    def asked_closest(self, jump: Jump, start: Rung, candidates: Sequence[int], named: list[str], ask: Ask,
                      parted: Parted) -> int:
        """The split a jump to the place priced closest where none cleared (`Jump.closest`) fits at: the
        start's stacks parted first where its miss reads that clearing it, which no schedule prices and which
        recomputes nothing; then that place, its parting fed that place's own miss, and that place at each
        other options setting the ladder holds (`Jump.defaults`), each once at the split it was priced at
        (row 19658: their walks compiled finer splits, which the price had read); a miss of all refuses
        (`_NoneFits`; row 19659: a Muon run its parting cleared refused): compiles measured them, where a
        refusal on the price alone would refuse whenever the price erred (row 19633)."""
        if (split := parted(start)) is not None:
            return split
        if (split := self.asked_jump(jump, candidates, named, ask)
                or parted(jump.rung, jump.first, once=True)) is not None:
            return split
        twins: list[JSON] = []
        for place in jump.defaults:
            self.at(place)
            twins.append(self.current())
            self.jump["defaults"] = twins
            if (split := self.asked_jump(jump._replace(rung=place), candidates, named, ask)) is not None:
                return split
        if (split := self.unproven_asked(ask, parted)) is not None:
            return split
        raise _NoneFits

    def gathers(self, executable: jax.stages.Compiled | None) -> Mapping[str, float] | None:
        """The weights a frontier's compile gathers (`weight_gathers`), the variables among its step's
        arguments read off the arguments it traced (`step_weights`); None off the frontier (a module's text
        read for each compile, which a run's own search spares its start) or uncompiled."""
        from dew.training._candidates import step_weights

        if not self.frontier or executable is None:
            return None
        return weight_gathers(executable, step_weights(executable))

    def tiled(self, candidate: Candidate | None) -> Tiled | None:
        """What a head tiled holds at the split `candidate`'s step was lowered at: by the product its head
        took as it traced (`Candidate.head_product`); None, its tile priced by none, where the objective tiles
        no head, no step was lowered there, or its trace stated no one product (no table, two, or none
        observed)."""
        if (not isinstance(self.objective, HeadedObjective) or candidate is None
                or candidate.head_product is None):
            return None
        return functools.partial(self.objective.tiled_logits, product=candidate.head_product)

    def asked_jump(self, jump: Jump, candidates: Sequence[int], named: list[str], ask: Ask) -> int | None:
        """The split `jump`'s place fits at, asked from the split it was read at (`ask`, `named` naming each
        rung asked; a closest place's there alone, `Jump.closest`), None where it fits at none; where its own
        split misses, what its assumption moved, recorded beside it (`moved`, `jump`'s `missed_by`), whatever
        compile follows."""
        self.jumping = jump.rung
        # A closest probe starts at the finest possible split. If it fits
        # despite the forecast, measure coarser splits just as for a cold walk.
        split = ask(jump.rung, "the step does not fit the devices; compiling it again at the place its "
                    "schedule reads as fitting, %s", jump.first, jump.coarsest)
        self.jumping = None
        at = named[self.asked.index(jump.rung)]
        if (missed := self.shortfall_at(at, candidates[jump.first])) is not None:
            self.jump["missed_by"] = missed
            self.moved(at, candidates[jump.first], jump.freed, jump.short)
        return split

    def kept(self, place: Rung, candidate: Candidate | None, room: int,
             ratio: float) -> list[tuple[str, int]]:
        """What `place`, a remat that saves by a list of names, keeps beside its saves within `room` (what a
        measured miss of it reads as left, a device's bytes, `kept_walk`): each name the traced step of
        `candidate` marks values by and each residual its producers offered as they traced it, making none
        of it here (`keeping.priced_saves`, `keeping.unmade`), both at `ratio` of its rows at the place's,
        that the place recomputes, chosen within `room` (`keeping.chosen`), sorted, each process's bytes its
        own. Every process calls it and chooses alike: among what all of them offer, within the room of each
        (`gather`). The walk lowers the place keeping them alone, no step lowered to price them (row 19356).
        Empty where the place saves by no list; with no room, its step's names unread, an empty offer still
        gathered (row 15919)."""
        kept = keeping.saved(place.modules)
        named, offered = ({}, {}) if kept is None or candidate is None or candidate.traced is None or (
            room <= 0) else keeping.priced_saves(candidate.traced, candidate.share, ratio)
        made = {name: offered[name] for name in keeping.unmade(named, kept or frozenset(), offered)}
        mine = {name: priced for name, priced in {**made, **named}.items() if name not in (kept or ())}
        rooms, offers = zip(*self.gather([room, mine]), strict=True)
        shared = [keeping.Offer(name, max(each[name][1] for each in offers),
                                tuple(each[name][0] for each in offers))
                  for name in sorted(mine) if all(name in each for each in offers)]
        return [(name, mine[name][0]) for name in keeping.chosen(shared, rooms)]

    def kept_walked(self, candidates: Sequence[int], first: int, place: Rung,
                    after: Callable[[int], int | None], coarsest: int = 0) -> int | None:
        """`walked` over `place` (`kept_walk`) down to `candidates[coarsest]` (`Jump.coarsest`), the search
        then at the rung its split fitted at: a coarser split's probe past that fit, which missed, leaves
        another installed, where the plan the walk found was not (`found`'s `fits_at`; row 15914)."""
        won: dict[int, Rung] = {}
        split = walked(candidates, first, self.kept_walk(place, won), after, coarsest=coarsest)
        if split is not None:
            self.at(won[split])
        return split

    def kept_walk(self, place: Rung, won: dict[int, Rung]) -> Callable[[int], bool]:
        """`fits_here` for a walk of `place` (`kept_walked`), each compile's place its evidence alone: `place`
        first; past a miss, its base keeping what that miss reads room for (`MemoryMiss.room_at`, `kept`: its
        step's names at the split's rows), chosen before the compile the walk makes, none after a fit (row
        15751); a kept program that misses asks its split again as its base. A run's own remat (`remat_set`),
        which it compiles at alone, is its own base, nothing kept beside it. Each split that fits is noted in
        `won` with the rung it fitted at."""
        keeps, missed = not self.remat_set, []
        base = dataclasses.replace(place, modules=keeping.unkept(place.modules)) if keeps else place

        def fits(split: int) -> bool:
            last, kept = next(((at, name) for at, name in reversed(missed) if at < split), None), []
            if last is not None and keeps:  # each process gathers (`kept`); one with no miss read offers none
                miss = self.misses.get(last[::-1])
                room = 0 if miss is None else miss.room_at(split)
                kept = [name for name, _ in self.kept(base, self.lowered.get(last), room, last[0] / split)]
            asked = (place if last is None else base if not kept else
                     dataclasses.replace(base, modules=keeping.saving(base.modules, kept)))
            self.at(asked)
            fit = self.fits_here(split)
            if not fit and kept:
                asked = base
                self.at(asked)
                fit = self.fits_here(split)
            if fit:
                won[split] = asked
            else:
                missed.append((split, self.rung()))
            return fit
        return fits

    def gathered_copy(self, candidate: Candidate, profile: LiveProfile | None = None) -> int | None:
        """The bytes a device of this process holds more where the step reads its looped decoder's block
        gathered once (`planned_gathering`, row 15418): each parameter its passes read gathered
        (`LoopGathering.gathered_reads`) whole over FSDP and the axes the step's tokens may split over
        (`token_axes`), in the dtype the step reads, and the partial sum of each one they sum
        (`summed_reads`), past the shard each holds: what they raise `profile`'s peak by (`gathered_rise`, a
        bound below, for an ask; whole without one, as a jump prices it). None where the search may not read
        it gathered: the run states its gathering, the state holds stacked runs (`staged`), the decoder loops
        no block twice, or its passes may not gather (`loop_gathering.gatherable`)."""
        prepared = candidate.prepared
        looped = None if self.loop_gathered else gathering_planned(
            self.objective, prepared.variables, self.mesh, token_axes=self.token_axes)
        if looped is None:
            return None
        read = None if prepared.compute is None else self.objective.looped(prepared.compute)
        reads = {} if read is None else read[1].get("params", {})
        copied = summed = 0
        gathered: set[tuple[int, ...]] = set()
        for leaf in looped.leaves:
            gathered.add(extent(leaf.shape))
            copy = at_path(reads, leaf.path)
            size = (copy.dtype.itemsize if isinstance(copy, jax.Array | jax.ShapeDtypeStruct)
                    else leaf.itemsize)
            copied += leaf.extra * size
            if leaf.summed:
                summed += leaf.extra * leaf.itemsize
        return copied + summed if profile is None else gathered_rise(
            profile, looped.span, copied, summed, frozenset(gathered))

    def sharded(self, start: Rung) -> Rung:
        """`start`, a rung its plan read gathered (a checkpoint's, a saved plan's) that misses here, with its
        block read where it lies, the search put at it to ask it from its first split before any lighter
        place: the gathered copy a choice of room its plan made where it held more (row 15418)."""
        place = dataclasses.replace(start, loop_gathered=False)
        self.at(place)
        return place

    def gathered_beside(self, start: Rung, split: int) -> int:
        """Try one gathered read at the winning split, then use the measured executable's fit.
        When the entire copy exceeds current headroom, estimate its incremental scheduled peak
        instead. Neither estimate admits a program. A saved gathered fit starts there directly."""
        fit, rung = self.fits_at.get(self.rung()), self.current()
        gathered = dataclasses.replace(start, loop_gathered=True)
        # A resume's rung that read its block gathered stands there (`start.loop_gathered`, as its record
        # states it); one whose record states no gathered read, the plan's choice or a checkpoint's from
        # before the read was recorded, is asked it as any start is (row 17557).
        if (fit is None or fit[0] != split or start.loop_gathered
                or gathered in self.asked or gathered in self.folded.values()):
            return split
        (candidate, executable, _), sampled = fit[1], fit[2]
        headroom = next((probe.headroom for probe in reversed(self.probes)
                         if probe.fits and probe.split == split and probe.rung == rung), None)
        # Its copy quoted only where a compile at the rung measured its room (a probe that fitted there).
        full = None if headroom is None else self.gathered_copy(candidate)
        copy = full
        if copy is not None and headroom is not None and 0 <= headroom < copy:
            # Past its whole charge, priced where it lives in the schedule its headroom was measured on.
            judged = executable if sampled is None else sampled.executable
            live = LiveSet.of(judged, batch_rows(candidate), profiled=True)
            copy = copy if live is None else self.gathered_copy(candidate, live.profile)
        # Each process's headroom against its copy.
        holds = copy is not None and headroom is not None and headroom >= copy
        if full is not None:
            self.kernels["loop_gather"] = {"full": full, "peak_rise": copy, "headroom": headroom}
        if not all(self.gather(holds)):
            return split
        self.at(gathered)
        self.asked.append(gathered)
        _log.info("the step fits with %s to spare; trying the looped block gathered "
                  "(%s full copy and partial sum, %s estimated peak rise before allocator margin)",
                  gib(headroom), gib(full), gib(copy))
        if not self.fits_here(split):
            self.at(start)
        return split

    def start_walked(self, candidates: Sequence[int], first: int
                     ) -> tuple[int | None, tuple[int, int] | None]:
        """Walk finer splits first while any is predicted to fit without remat.
        Otherwise try the priced jump and keep the next split and measured lower bound for later."""
        resumed: tuple[int, int] | None = None

        def after(index: int) -> int | None:
            nonlocal resumed
            following, predicted = self.forecast(candidates, index)
            if following is not None and not predicted:
                resumed = following, index
                return None
            if following is not None and following == index + 1:
                # The next split, no coarser one between for the walk to ask back up at the sharded place.
                self.fold_gathered(candidates[index], candidates[following])
            return following

        return walked(candidates, first, self.fits_folded, after), resumed

    def fold_gathered(self, missed: int, split: int) -> None:
        """Ask `split`, the next split a walk steps down to past its miss at `missed`, with its looped block
        read gathered first (`fits_folded`) where that miss quotes room at `split` for the gathered copy on
        every process, its temporaries `factor` times (`MemoryMiss.room_at` against `gathered_copy`): the ask
        `gathered_beside` makes past the sharded fit there, made in its place, one compile fewer where it
        fits. A miss reads the block where it lies at `split` next, as the walk would have."""
        rung, start = self.rung(), self.rung_now()
        miss, candidate = self.misses.get((rung, missed)), self.lowered.get((missed, rung))
        gathered = dataclasses.replace(start, loop_gathered=True)
        asked = gathered in self.asked or gathered in self.folded.values()
        copy = (None if miss is None or candidate is None or start.loop_gathered or asked
                else self.gathered_copy(candidate))
        room = None if copy is None or miss is None else miss.room_at(split)
        if all(self.gather(room is not None and copy is not None and room >= copy)):
            self.folded[split] = None
            self.kernels["loop_gather_folded"] = {"split": split, "full": copy, "room": room}

    def fits_folded(self, split: int) -> bool:
        """`fits_here` at `split`, its looped block read gathered first where the walk folded that read into
        its step down (`fold_gathered`), and read where it lies where gathered it misses."""
        if split not in self.folded or self.folded[split] is not None:
            return self.fits_here(split)
        start = self.rung_now()
        self.folded[split] = gathered = dataclasses.replace(start, loop_gathered=True)
        self.at(gathered)
        _log.info("the walk steps down to %d microbatches with room quoted for its looped block read "
                  "gathered; asking it so first", split)
        if self.fits_here(split):
            return True
        self.at(start)
        return self.fits_here(split)

    def untried(self, candidates: Sequence[int], jumped: Sequence[Rung], fits: Callable[[int], bool]
                ) -> int | None:
        """The split a place the jump asked fits at among the legal splits its walk left untried (`lowered`
        keeps each split a rung was measured at), coarsest first, the objective left at it; None where none
        fits: XLA schedules each split anew, so a prediction rules none out, and a jump's walk can pass over a
        split that fits (a forecast from a finer split's miss)."""
        for rung in jumped:
            self.at(rung)
            for split in candidates:
                if (split, self.rung()) not in self.lowered and fits(split):
                    return split
        return None

    def copies_short(self, rung: str) -> bool:
        """Whether every measured split of this rung misses still, its narrow copies released (`released`)."""
        found = released(self.probes, self.live, rung, self.banked)
        return bool(found) and all(freed < short for freed, short in found)

    def copies_measured(self, rung: str) -> bool:
        """Whether a GPU's release of `rung`'s copies frees none of its peaks on any process (`released`)."""
        found = released(self.probes, self.live, rung, self.banked)
        gpu = is_gpu(self.mesh.devices.flat[0].platform)
        return all(self.gather(gpu and bool(found) and not any(freed for freed, _ in found)))

    def bank(self, begun: str) -> bool:
        """Whether the step at `begun` holds a bank of narrow copies (its lowerings' `Candidate.copies`)."""
        return self.copies and any(each.copies for (_, rung), each in self.lowered.items() if rung == begun)

    def deferred_release(self, start: Rung, begun: str) -> bool:
        """Whether the release of `start`'s narrow copies, a bank its step at `begun` holds (`bank`), which
        its miss there priced at nothing (`copies_measured`), is asked last (`unproven`)."""
        deferred = start.narrow and self.bank(begun) and self.copies_measured(begun)
        if deferred and (release := dataclasses.replace(start, narrow=False)) not in self.unproven:
            self.unproven.append(release)
        return deferred

    def unproven_asked(self, ask: Ask, parted: Parted) -> int | None:
        """The split the first release deferred (`unproven`) fits at, each asked last, once (row 20352)."""
        return next((split for release in self.unproven if release not in self.asked and (split := ask(
            release, "no other rung fits the devices; compiling it again without its narrow copies (%s)")
            or parted(release)) is not None), None)

    def without_copies(self, start: Rung, named: list[str], ask: Callable[[Rung, str], int | None],
                       parted: Parted) -> tuple[int | None, bool]:
        """Try the copy-only release once. Its measured benefit decides whether later rungs keep copies; one
        its start's miss priced at nothing (`copies_measured`) is asked last (`unproven`)."""
        dropped = dataclasses.replace(start, narrow=False)
        if dropped not in self.asked and self.deferred_release(start, named[0]):
            _log.warning("the step's narrow copies free nothing at its peak: it keeps them, released last")
            return None, True
        split = None if dropped in self.asked else ask(
            dropped, "the step does not fit the devices with its narrow copies; compiling it again without "
            "them (%s)")
        if split is not None:
            return split, True
        narrow = not self.freed(named[0], named[self.asked.index(dropped)])
        if narrow:
            # Dropped, the step fell no less short at the split both missed at: on a GPU the step casts its
            # weights whole either way, so the copies come back, their share of a step kept, and the ladder
            # climbs with them.
            _log.warning("the step's narrow copies free nothing it needs: it keeps them and climbs on")
        return parted(dropped), narrow

    def past_copies(self, rungs: list[Rung], start: Rung, named: list[str],
                    ask: Callable[[Rung, str], int | None],
                    parted: Parted) -> int | None:
        """The split the first of `rungs` that fits fits at, in the ladder's order, each place the search's
        measurements predict short (`predicted_short`) asked after the rest; None where none fits. `named`
        names each rung asked so far (`asked`), `ask` asks one and `parted` its parted variant."""
        deferred: list[Rung] = []

        def tried(rung: Rung) -> int | None:
            split = ask(rung, "the step does not fit the devices; compiling it again at %s")
            return parted(rung) if split is None else split

        for rung in rungs:
            if rung in self.asked:
                continue
            measured = [(asked, short) for asked, name in zip(self.asked, named, strict=True)
                        if (short := self.least_short(name)) is not None]
            predicted = predicted_short(rung, measured, start)
            # Deferred where any process predicts it short (its least room the place's judge), every process
            # agreeing before it asks, as each compiles the place's program with the rest (`gather`).
            if any(self.gather(predicted is not None and predicted > 0)):
                deferred.append(rung)
            elif (split := tried(rung)) is not None:
                return split
        return next((split for rung in deferred if rung not in self.asked
                     if (split := tried(rung)) is not None), None)

    def below(self, candidates: Sequence[int], origin: Rung, plan: Rung) -> tuple[Probe, ...]:
        """Each rung the ladder reads before the plan's from `origin`, the rung the run was configured at,
        cheapest first, that no search asked (`asked`), at the coarsest of `candidates` it fits at, compiled:
        the copies' drop at `origin`'s rung, then each rung the one climb visits (`ladder`) before the plan's,
        for a plan made offline to tell (`dew.training.ahead.compile_ahead`'s frontier). `plan` is the
        admitted rung (`above`). Every rung's twin under XLA's defaults is read. None where the plan is no
        rung of that climb. Where the step joins Newton-Schulz stacks its run states no group for, each place
        is read joined and parted (`Parting`, row 12463). The objective is left at the last rung read."""
        self.at(origin)
        # The climb as the configured run reads it: one that set its own remat climbs its head alone, whatever
        # remat a record then moved it to (`stated_remat`, the configured run's where its compiler states it).
        explicit = remat_stated(self.objective) if self.stated_remat is None else self.stated_remat
        # Every process reads the same places: the count gathered, as the search gathers it.
        # Joined, at the plan's own group where it parted them partly, and one at a time.
        joined = origin.ns_group is None and self.stacks_count()
        groups = tuple(dict.fromkeys((None, plan.ns_group, 1))) if joined else (plan.ns_group,)
        start = dataclasses.replace(origin, ns_group=groups[0])
        ladder = self.ladder(start, start.narrow, start.ns_group, remat_set=explicit,
                             defaults=((False, True), (False, False), (True, False)))
        places = placed(start, [rung for places in ladder for rung in places])
        order = [*(dataclasses.replace(start, ns_group=group) for group in groups[1:]),
                 *(dataclasses.replace(place, ns_group=group) for place in places for group in groups)]
        # A plan read gathered stands at its sharded place of the ladder (`Rung.loop_gathered`).
        sharded = dataclasses.replace(plan, loop_gathered=False)
        if sharded not in order:
            return ()
        # A rung read here that misses is no checkpoint's rung missing (`fits_here`).
        self.resumed = None
        found = []
        # Where no step copies, a rung and its copy-free form are one program: each read once, by its
        # copy-free form, none the search asked in either form, and none past the plan's first form, a warm
        # plan's own among them (row 14072). Compared by equality: a rung's modules need not hash.
        same = (lambda rung: rung) if self.copies else (lambda rung: dataclasses.replace(rung, narrow=False))
        read = [same(rung) for rung in self.asked]
        end = next(index for index, rung in enumerate(order) if same(rung) == same(sharded))
        for rung in order[:end]:
            if same(rung) in read:
                continue
            read.append(same(rung))
            self.at(rung)
            # Every split in turn, coarsest first, to the first that fits: no forecast passes one over
            # (`walked` may, its miss's figures no bound on what the compiler allocates), as this report
            # states the coarsest split each fits at.
            if next((split for split in sorted(candidates) if self.fits_here(split)), None) is not None:
                found.append(self.probes[-1])
        return tuple(found)

    def unmeasured_lighter(self) -> bool:
        """Whether a rung the search measured has a lighter form a search on more room may reach that it did
        not measure, at any split it asked (`PlanRefused.variants`): the rung without its narrow copies where
        the step reads them, or with its joined Newton-Schulz stacks parted, each rung's own whatever another
        rung measured."""
        measured = {probe.rung_key for probe in self.probes}
        copies = any(candidate.copies for candidate in self.lowered.values())
        parts = self.parting is not None and (self.parting.estimate > 0 or self.parting.futile)
        for probe in self.probes:
            lighter = [*([{**probe.rung, "narrow": False}] if copies and probe.rung.get("narrow") else []),
                       *([{**probe.rung, "ns_group": 1}] if parts and probe.rung.get("ns_group") != 1
                         else [])]
            if any(json.dumps(rung, sort_keys=True) not in measured for rung in lighter):
                return True
        return False

    def parted(self, rung: Rung, parting: Parting, named: list[str], ask: Callable[..., int | None],
               asked_at: int, first: int = 0, *, once: bool = False) -> int | None:
        """`rung`, asked joined and missed, asked parted at once where its last attempt's miss leaves it so
        (`Parting.after`), from `candidates[first]` (there alone, `once`): joining as many stacks at a time as
        the count says cover its miss at that split (`asked_at`), there alone, then each alone as before,
        straight away where it measured no miss at that split. A miss of each alone
        measures what parting freed against the joined rung's at the same split (`Parting.measured`), none
        where either measured nothing there; a rung parted one at a time already parts no further."""
        alone = dataclasses.replace(rung, ns_group=1)
        if alone in self.asked:
            return None
        at = named[self.asked.index(rung)]
        short, updating = self.missed_with_update(at)
        variant = parting.after(rung, short, updating)
        if variant is None or variant in self.asked:
            return None
        if variant.ns_group != 1:
            # Joined as many as cover the miss at the split it is asked at, which may not be the last it
            # missed at; each alone where that split measured none.
            here = self.shortfall_at(at, asked_at)
            variant = dataclasses.replace(rung, ns_group=parting.group(here, rung.ns_group))

        def said(group: int | None) -> str:
            # Said with what it was asked on: the miss, what parting frees by count (or as a parted rung
            # measured it) and what the miss's peak held of the update's own values.
            return (f"the step does not fit the devices with its Newton-Schulz stacks joined, short by "
                    f"{gib(short)}, within the {gib(parting.estimate)} they hold and the {gib(updating)} its "
                    f"miss's peak holds of the update; compiling it again joining {group} at a time (%s)")

        # A partial join at the miss's own split alone: walked to a finer one, it could settle the plan there
        # where each stack alone at this split was never asked.
        if variant.ns_group != 1 and variant not in self.asked and (
                split := ask(variant, said(variant.ns_group), first, first, once=True)) is not None:
            return split
        split = ask(alone, said(1), first, first if once else 0, once=once)
        if split is None and (last := self.last_probe(named[-1])) is not None:
            parting.measured(self.shortfall_at(at, last.split), self.shortfall_at(named[-1], last.split),
                             rung.ns_group)
        return split

    def stacks_joined(self) -> tuple[newton_schulz.JoinedSet, ...]:
        """The Newton-Schulz stacks the step's updates join (`Candidate.joined`), those of the step this
        search lowered that hold the most; none where they join none."""
        return max((candidate.joined for candidate in self.lowered.values()), default=(),
                   key=lambda sets: sum(joined.held(None) for joined in sets))

    def stacks_held(self) -> int:
        """What the Newton-Schulz stacks the step's updates join hold by count (`stacks_joined`); 0 where they
        join none."""
        return sum(joined.held(None) for joined in self.stacks_joined())

    def stacks_count(self) -> int:
        """`stacks_held` as every process reads it, the largest any holds (`gather`): a trace JAX's cache
        answered notes none on its process, so a process's own count is no verdict every process shares, and
        whether a rung's parted step is asked is one (`Parting`, `below`)."""
        return max(self.gather(self.stacks_held()))

    def stacks_agreed(self) -> tuple[newton_schulz.JoinedSet, ...]:
        """`stacks_joined` as every process reads it: those of the process whose hold the most (`gather`), so
        every process parts them alike (`Parting.group`)."""
        joined = newton_schulz.JoinedSet
        every = [tuple(joined(tuple(held_at)) for (held_at,) in held)
                 for held in self.gather([list(sets) for sets in self.stacks_joined()])]
        return max(every, key=lambda sets: sum(stack.held(None) for stack in sets))

    def last_probe(self, rung: str, split: int | None = None) -> Probe | None:
        return next((probe for probe in reversed(self.probes)
                     if (split is None or probe.split == split) and probe.rung_key == rung), None)

    def missed_with_update(self, rung: str) -> tuple[int | None, int | None]:
        """The last attempt's shortfall and the update's share of its temporary memory."""
        joined = self.last_probe(rung)
        if joined is None:
            return None, None
        live = self.live.get((rung, joined.split))
        held = None if live is None else live.updating()
        if joined.temp is not None:
            held = joined.temp if held is None else min(held, joined.temp)
        return self.shortfall_at(rung, joined.split), held

    def peaks_in_update(self, rung: str) -> bool:
        """Whether `rung`'s last miss peaks in its optimizer's update on every process: the values its update
        made that its peak holds (`LiveSet.updating`, none of a peak within the forward or the backward)
        cover what it fell short by there; False where any process stated no live set at that miss."""
        probe = self.last_probe(rung)
        live = None if probe is None else self.live.get((rung, probe.split))
        short = None if probe is None else self.shortfall_at(rung, probe.split)
        return all(self.gather(live is not None and short is not None and live.updating() >= short))

    def shortfall_at(self, rung: str, split: int) -> int | None:
        """What the search fell short by at `rung` at `split`, None where it measured no miss there."""
        miss = self.misses.get((rung, split))
        return None if miss is None else miss.shortfall

    def least_short(self, rung: str) -> int | None:
        """The least the search fell short by at `rung` (`MemoryMiss.shortfall`, in bytes) at any split, None
        where it measured no miss there."""
        missed = [miss.shortfall for (at, _), miss in self.misses.items() if at == rung]
        return min(missed, default=None)

    def short(self, rung: str) -> tuple[int, LiveSet] | None:
        """The least the search fell short by at `rung` (`MemoryMiss.shortfall`, in bytes) among its misses
        whose live set its backend stated, with that live set; None where none stated one."""
        found = [(miss.shortfall, self.live[key]) for key, miss in self.misses.items()
                 if key[0] == rung and key in self.live]
        return min(found, key=lambda pair: pair[0]) if found else None

    def jumped(self, start: Rung, narrow: bool, ns_group: int | None, candidates: Sequence[int],
               begun: str) -> Jump | None:
        """Price each rung over every available schedule, then compile the first common choice.
        A single buffer can have several names or aliases. Count it once wherever the peak moves."""
        # A jump asked before this one that missed: its place, quote and miss kept, whatever this one reads,
        # so a second jump that reads no place keeps the first's miss.
        missed = {"missed": self.jump} if self.jump is not None and self.jump.get("jumped") else {}
        ladder = self.ladder(start, narrow, ns_group, remat_set=self.remat_set, defaults=self.own_defaults())
        # Each place once (`placed`, row 14129); a copy-free twin priced at nothing last (`deferred_release`).
        places = placed(start, [rung for rungs in ladder for rung in rungs], self.bank(begun),
                        released=not self.deferred_release(start, begun))
        profiles = {split: live.profile for (rung, split), live in self.live.items()
                    if rung == begun and live.profile is not None}
        quotes, nearest = self.quoted(start, places, profiles, candidates, begun)
        # Each place and split read as fitting with what its quote clears the shortfall by.
        fitting = sorted([at, index, frees - short] for (at, index), (frees, _, short) in quotes.items())
        read = self.gather(fitting if profiles else None)
        if any(verdict is None for verdict in read):
            absent: list[JSON] = [rank for rank, verdict in enumerate(read) if verdict is None]
            self.jump = {"jumped": False, "why": "no common buffer schedule", "missing": absent,
                         "outcomes": [probe.kind for probe in self.probes], **missed}
            _log.warning("the start's schedule prices no place for its next compile: %s", self.jump["why"])
            return None
        common = sorted(set.intersection(*({(at, index) for at, index, _ in verdict} for verdict in read)))
        closest = not common
        if closest:
            pair = self.nearest_place(start, places, nearest, missed, candidates)
            if pair is None:
                return None
            common, quotes = [pair], {pair: nearest[pair]}
        if start.tile is None and not closest:
            # A head's route the run left to the search: among the places of one recomputation (the same
            # remat, split, options and NS group), copies kept first, an unfused tile's chunked backward last
            # where the head may fuse, then the one whose quote clears the shortfall by most on the process
            # that reads it least, as a tile that clears it barely may miss on XLA's heap.
            fusing = any(place.tile is not None and place.fused for place in places)
            least = {pair: min(clear for verdict in read for *read_at, clear in verdict
                               if tuple(read_at) == pair) for pair in common}
            # Each class numbered as its first place stands, told apart by equality: a config may hold lists.
            classes: list[tuple] = []
            numbered: dict[tuple[int, int], int] = {}
            for pair in common:
                place = places[pair[0]]
                stated = (place.modules, place.options, place.ns_group, pair[1])
                if stated not in classes:
                    classes.append(stated)
                numbered[pair] = classes.index(stated)
            common.sort(key=lambda pair: (numbered[pair], start.narrow and not places[pair[0]].narrow, fusing
                                          and places[pair[0]].tile is not None and not places[pair[0]].fused,
                                          -least[pair]))
        # The first place every process reads as fitting that no compile asked, a jump's miss among them.
        unasked = [(at, index) for at, index in common if places[at] not in self.asked]
        at, index = unasked[0] if unasked else common[0]
        # Below its split, the finest a process priced it short at, where a compile misses on that process.
        below = [] if closest else sorted(split for place, split in nearest.keys() - quotes.keys()
                                          if place == at and split < index)
        coarsest = max((max(each, default=-1) for each in self.gather(below)), default=-1) + 1 if index else 0
        jump = places[at]
        self.at(jump)
        frees, priced_at, short = quotes[(at, index)]
        # Its looped block read gathered where what the place clears the shortfall by holds the copy whole
        # (`gathered_copy`) on every process, the copy's room taken from the quote.
        copy = (None if (candidate := self.lowered.get((priced_at, begun))) is None
                else self.gathered_copy(candidate))
        if all(self.gather(copy is not None and frees - short >= copy)):
            jump, frees = dataclasses.replace(jump, loop_gathered=True), frees - (copy or 0)
            self.at(jump)
        # A jump keeps nothing beside its place's saves: its quote, a forecast off another program's schedule,
        # overprices the place's frees by the buffers it cannot name, and a keep spent from it can cost the
        # place its fit. A walk keeps what a measured miss of the same place reads room for (`kept_walk`).
        # With the copy its block's gathered read is priced at (None where the place may not read it so),
        # which the quote held or not.
        # The splits below its own this process priced it short at (`below`), which its walk asks none of.
        self.jump = {"jumped": jump not in self.asked, "rung": self.current(), "split": candidates[index],
                     "priced_at": priced_at, "short": short, "freed": frees, "copy": copy, "closest": closest,
                     "short_at": [candidates[at_split] for at_split in below], **missed}
        self.at(start)
        if jump in self.asked:
            self.jump["why"] = "asked already"
            return None
        _log.info("the start's schedule reads as %s the place recomputing %s, its head's tile %s, %s narrow "
                  "copies, at %d microbatches: %s", "nearest fitting" if closest else "fitting",
                  keeping.stated(jump.trained), jump.tile, "with" if jump.narrow else "without",
                  candidates[index], json.dumps(self.jump, sort_keys=True))
        # The closest place as the ladder holds it at each other options setting, unasked: XLA's default
        # effort first (its options but the effort), then XLA's defaults.
        defaults = tuple(sorted((place for place in places
                                 if closest and place.options != jump.options and place not in self.asked
                                 and dataclasses.replace(place, xla_defaults=jump.xla_defaults,
                                                         pipelined=jump.pipelined) == jump),
                                key=lambda place: place.xla_defaults != jump.xla_defaults))
        return Jump(jump, index, frees, short, coarsest, closest, defaults)

    def quoted(self, start: Rung, places: list[Rung], profiles: Mapping[int, LiveProfile],
               candidates: Sequence[int], begun: str) -> tuple[Quotes, Quotes]:
        """Each place and split (its index among `candidates`) `jumped` prices off the start's schedules at
        `begun`, `profiles` by the split each read: those read as fitting by the quote that clears its
        shortfall most, then every one priced, fitting or short, by the quote nearest clearing it; each quote
        what the place frees, the split whose profile priced it and what the start was short by there."""
        quotes: Quotes = {}
        nearest: Quotes = {}
        # A tile priced by the product the head takes at the split it is priced for, as that split's step
        # traced (trains 1580 and 1582: one product kept for the search, then the profile's own split's,
        # priced a finer split's tile by another's); none where that split's trace states none.
        tiled_at = {finer: self.tiled(self.lowered.get((finer, begun))) for finer in candidates}
        for split, profile in profiles.items():
            short = self.shortfall_at(begun, split)
            # Each split as fine as the profile's or finer, by the whole times as many microbatches. None its
            # arguments alone rule out (`ruled_out`).
            finer = [(index, finer // split) for index, finer in enumerate(candidates)
                     if finer >= split and finer % split == 0 and not self.ruled_out(finer)]
            for at, place in enumerate(places):
                for index, ratio in finer:
                    frees = priced(place, start, profile, tiled_at[candidates[index]], ratio)
                    if frees is not None and short is not None and (
                            (near := nearest.get((at, index))) is None or frees - short > near[0] - near[2]):
                        nearest[(at, index)] = (frees, split, short)
                    held = quotes.get((at, index))
                    if (short is not None and frees is not None and frees >= short
                            and (held is None or frees - short > held[0] - held[2])):
                        quotes[(at, index)] = (frees, split, short)
        return quotes, nearest

    def nearest_place(self, start: Rung, places: list[Rung], nearest: Quotes,
                      missed: Mapping[str, JSON], candidates: Sequence[int]) -> tuple[int, int] | None:
        """Verify a predicted miss at the finest split the arguments permit. A head tile may have a
        price only at the split that traced its product. A miss there cannot rule out the smaller
        microbatches. Without a common price at the finest split, resume the ordinary walk."""
        finest = max((i for i, split in enumerate(candidates) if not self.ruled_out(split)), default=None)
        margins = self.gather(sorted([at, frees - short] for (at, i), (frees, _, short) in nearest.items()
                                     if i == finest))
        common = set.intersection(*({at for at, _ in each} for each in margins))
        unpriced = sorted(at for at, place in enumerate(places)
                          if place.options == start.options and at not in common)
        if finest is None or unpriced or not common:
            why = "incomplete prices at the finest legal split"
            self.jump = {"jumped": False, "why": why,
                         "unpriced": [self.stated_place(places[at]) for at in unpriced], **missed}
            _log.warning("the start's schedule prices no place for its next compile: %s", why)
            return None
        least = {at: min(dict(each)[at] for each in margins) for at in common}
        # Of places priced alike, the start's copies kept first, as `jumped` orders the places that fit: their
        # release frees no more than their casts' buffers (`priced`), the bank held again by the reads in
        # their place, so a place and its copy-free twin are often priced alike.
        at = max(sorted(common), key=lambda index: (places[index] not in self.asked, least[index],
                                                     places[index].narrow == start.narrow))
        return at, finest

    def stated_place(self, place: Rung) -> dict[str, JSON]:
        """`place` as a record states a rung (`current`), the search left where it stood."""
        standing = self.rung_now()
        self.at(place)
        stated = self.current()
        self.at(standing)
        return stated

    def by_shortfall(self, rungs: list[Rung], missed: tuple[int, LiveSet] | None) -> Shortfall:
        """Start with the lightest remat whose named drops cover the measured deficit on every rank.
        Use the original order if any rank lacks evidence. A miss still leaves lighter rungs available."""
        dropped = self.priced_drops(rungs, missed)
        local = None if dropped is None or missed is None else next(
            (at for at, freed in enumerate(dropped) if freed >= missed[0]), None)
        # One order on every process: where each reads a rung, the heaviest of them, which covers what each
        # was short of; where any reads none, the ladder's own.
        said = self.gather([local, dropped is not None])
        firsts, priced = [first for first, _ in said], all(known for _, known in said)
        if None in firsts:
            return Shortfall(rungs, None, priced)
        first = max(firsts)
        stated = keeping.stated(rungs[first].trained)
        assert stated is not None and missed is not None and dropped is not None
        _log.info("the step's miss reads first the rung keeping %s: dropping its forward's values frees %d "
                  "bytes of the peak (%s), the step %d short", sorted(stated.save) if stated.save is not None
                  else f"all but {sorted(stated.recompute)}", dropped[first],
                  "over its schedule" if missed[1].profile is not None else "at it", missed[0])
        return Shortfall([*rungs[first:], *rungs[:first]], rungs[first], priced)

    @staticmethod
    def priced_drops(rungs: Sequence[Rung], missed: tuple[int, LiveSet] | None) -> list[int] | None:
        """What dropping each of `rungs`' named values frees of the peak a miss's live set reads (`missed`,
        `LiveSet.frees`), in their order; None, no evidence, where the miss states no live set or a rung
        states no recompute (`keeping.stated`), which no live set prices (`by_shortfall`'s `priced`)."""
        stated = [keeping.stated(rung.trained) for rung in rungs]
        if missed is None or None in stated:
            return None
        return [missed[1].frees(said.drops) for said in stated if said is not None]

    def moved(self, rung: str, split: int | None, predicted: int, short: int) -> None:
        """Say what the miss at `rung` (as `rung` names it), a place the start's miss read as fitting (the
        jump's at its `split`, `jumped`, or the remat read first at its least miss, `by_shortfall`), moved, a
        third compile following it: the bytes the start's schedule priced the place to free, what the start
        fell short by, what the place fell short by and what its own peak holds by checkpoint name where its
        compile states its live set (which buffer assumption moved whenever a third attempt is needed)."""
        if split is None:
            least = self.short(rung)
            missed, live = (None, None) if least is None else least
        else:
            missed, live = self.shortfall_at(rung, split), self.live.get((rung, split))
        if missed is None:
            return
        held: dict[str, int] = {}
        for size, _, names, _ in () if live is None else live.made:
            held[",".join(names) or "-"] = held.get(",".join(names) or "-", 0) + size
        _log.warning("the place priced to free %d of the %d bytes the start missed by fell short by %d: XLA "
                     "scheduled its peak otherwise, which holds by name %s", predicted, short, missed,
                     json.dumps(dict(sorted(held.items(), key=lambda named: -named[1])[:8])))

    def recomputing(self, start: Rung, narrow: bool, ns_group: int | None) -> list[Rung]:
        """The ladder's remat rungs above `start`'s, each at the run's own head and the step's own options
        (each remat place's first, `ladder`), least recomputation first, reading the narrow copies where
        `narrow` and joining the Newton-Schulz stacks `ns_group` at a time: none for a run that states its
        remat, whose ladder is its head's rungs alone."""
        return [group[0] for group in self.ladder(start, narrow, ns_group, remat_set=self.remat_set,
                                                  defaults=self.own_defaults())
                if group[0].modules != start.modules and not group[0].xla_defaults]

    def said(self, named: list[str]) -> None:
        """Record and log every rung the search asked (`named`, as `rung` names each), in the order it asked
        them (`outcomes`): as fitting at the split it fit at (`fits_at`), whatever other splits of it missed;
        else with the least it was short by (its misses' figures, `misses`); else as refused with no shortfall
        measured, an admission that refused it (`dew.communicators.CommunicatorRoom`) or a compile that read
        no memory."""
        def outcome(rung: str) -> dict[str, JSON]:
            if rung in self.fits_at:
                return {"rung": json.loads(rung), "outcome": "fits", "split": self.fits_at[rung][0]}
            if (short := self.least_short(rung)) is not None:
                return {"rung": json.loads(rung), "outcome": "short", "bytes": short}
            return {"rung": json.loads(rung), "outcome": "refused"}
        self.outcomes = [outcome(rung) for rung in named]
        _log.info("the rungs the step's search asked, in the order it asked them: %s",
                  json.dumps(self.outcomes, sort_keys=True))

    def freed(self, kept: str, dropped: str) -> bool:
        """Whether a release (the narrow copies dropped, the Newton-Schulz stacks parted) brought the step
        nearer to fitting: at `dropped`, the rung released, at the split it last missed at, it fell less short
        than at `kept`, the rung before it, at that split, what was released and the temporaries its absence
        changes counted together; True where either compile read no memory. Every process gathers its verdict,
        as at every miss (`after`), so all keep it or none."""
        latest = next((miss for (rung, _), miss in reversed(self.misses.items()) if rung == dropped), None)
        before = None if latest is None else self.misses.get((kept, latest.split))
        held = before is not None and latest is not None and latest.shortfall >= before.shortfall
        return not any(self.gather(held))

    def found(self, split: int) -> Planned:
        """The plan at `split` on the rung the search stands at, as it fitted there (`fits_at`)."""
        at = self.rung_now()
        fitted, (candidate, executable, options), sampled, commit, prepare = self.fits_at[self.rung()]
        assert fitted == split, (fitted, split)
        whole = [probe.whole for probe in self.probes
                 if probe.fits and probe.split == split and probe.rung_key == self.rung()]
        return Planned(split, candidate, executable, options, self.current(), at, sampled=sampled,
                       commit=commit, prepare=prepare, whole=bool(whole) and all(whole))
