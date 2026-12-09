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
import itertools
import json
import logging
import math
import tempfile
import threading
import time
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
import jax.extend.core as jcore
import numpy as np
from flax import linen as nn
from jax.experimental.profiler import get_profiled_instructions_proto
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

from dew._coordination import from_every_process
from dew._devices import device_memory, pool_share, pool_statement, stated_share
from dew._records import JSON
from dew.batch import FROZEN, Batch, at_path
from dew.data.dataset import rows_of
from dew.distributed.host import snapshot
from dew.distributed.placement import Layout, MeshSpec, Placement, explicit_axes, placed_bytes
from dew.mesh import FSDP_AXIS, LayoutRefused
from dew.nn.backbones import decoder_stages
from dew.nn.kernels.options import OuterProgram, compiler_options, program_key, running, shapes_of
from dew.nn.kernels.templates import compiling, report
from dew.nn.protocols import (
    COPIES_SCOPE,
    HEAD_SCOPE,
    WHOLE_LOGITS,
    Looped,
    RecomputeStatement,
    StatesRecompute,
)
from dew.objectives.base import Objective, head_fused_of, head_tile_of
from dew.objectives.lm.head import HeadedObjective
from dew.state import TrainState, WindowCount, apart, local_count, together
from dew.telemetry.compiles import Ledger
from dew.telemetry.instrumentation import compiled_memory, weight_gathers
from dew.telemetry.profile import Profiler, active_profile
from dew.training import keeping
from dew.training.ahead import handed, stepping_whole
from dew.training.distributed import batch_divisor
from dew.training.live_buffers import Fused
from dew.training.memory import (
    LIMIT_EXIT,
    CodeBounded,
    Held,
    LiveProfile,
    LiveSet,
    MemoryMiss,
    admitted_or_missed,
    backward_made,
    code_bytes,
    compile_limit,
    compiled_if_it_fits,
    forward_made,
    limit_exited,
    local_devices,
    offloads,
    placeable,
    placed_beside,
    recompute_more,
    recompute_record,
    remat_offloaded,
    remat_stated,
    remat_topmost,
    remat_topped,
    rung_record,
    step_fits,
    step_fits_admitted,
    temporaries_factor,
    unlimited,
)
from dew.training.policy import Remat
from dew.training.profiling import PGLE_CAPTURE

if TYPE_CHECKING:
    from dew.training._lowering import KernelReport
    from dew.training.ahead import AheadOfTime
    from dew.training.rollout import Rollout
    from dew.training.trainer import StepFn

_log = logging.getLogger(__name__)

def read_whole(accumulation: int, split: int | None, step: Callable[..., StepFn] | None, layout: Layout,
               rollout: Rollout | None, mesh: MeshSpec | Mesh) -> str | None:
    """Why every step of a trainer reads its batch whole, or None where a plan may split it (`splits`): a
    custom `step`, a layout that keeps the variables on the host where the run states no split (no plan splits
    the host's step: it reads its batch in the split stated, `StepCompiler._compile_host`), a `rollout` or an
    Explicit mesh axis. Refuses the arguments no Trainer takes together."""
    if accumulation < 1:
        raise ValueError(f"accumulation must be at least 1, got {accumulation}")
    # Split under an Explicit axis, a step met a cotangent the split typed float32[16@data,16,16] against its
    # forward's float32[16,16,16].
    whole = ("a custom step owns its execution" if step is not None else
             "the layout keeps the variables on the host" if "variables" in layout.host and split is None else
             "a rollout writes a batch of its own" if rollout is not None else
             "an Explicit mesh axis types the step's rows" if explicit_axes(mesh) else None)
    if split is not None and (split < 1 or (whole is not None and split > 1)):
        raise ValueError(f"split reads each step's batch in that many microbatches, at least 1, and "
                         f"only 1 where {whole}; got {split}")
    if step is not None and "variables" in layout.host:
        raise ValueError(
            "Parameter-streamed training requires the trainer objective transaction; "
            "custom steps own their execution"
        )
    return whole


def splits(rows: Sequence[int] | None, batch: Batch, mesh: Mesh | AbstractMesh, microbatches: int,
           fixed: int | None) -> list[int]:
    """The splits a plan may read `batch` in on `mesh`, ascending: `fixed` where the run fixes one, else 1,
    the batch whole, and every count that cuts each batch the run reads, of `rows` (`batch`'s own where None),
    into microbatches whose rows the mesh's row shards divide (`batch_divisor`), every device holding whole
    rows of each; a batch of step-wide fields alone is read whole. A fixed split that leaves some device
    without whole rows is refused."""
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


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A step a plan compiles: the shapes of the microbatch it reads, the loss's shapes, the narrow copies,
    the state's placement and shapes as it traces them, the bytes held beside it, the program lowered, None
    once its plan is admitted (`Planned.released`), and its kernel report
    (`dew.training._lowering.KernelReport`: its dispatches' routes and lowered launches)."""
    micro: Batch
    shapes: object
    copies: dict
    shardings: Placement[TrainState]
    prepared: TrainState
    held: int
    built: int
    """The bytes the step's arguments hold of what `held` charges, as XLA counts them, one allocation's
    rounding short of their charge (`allocated_bytes`): the copies and accumulator its first call builds."""
    program: jax.stages.Lowered | None
    kernels: KernelReport
    sampled: Callable[[], jax.stages.Lowered] | None = None
    """The same step summarizing what the run inspects at its commit, lowered on call
    (`dew.training.inspection`); None in a run that inspects nothing."""
    commit: Callable[[], jax.stages.Lowered] | None = None
    """The commit of the window its step's microbatches pool apart, lowered on call
    (`dew.training._candidates.commit_program`); None where the step commits in its own program."""
    spent: Mapping[str, float] = dataclasses.field(default_factory=dict)
    """The seconds JAX recorded of its step's work so far, by kind (`dew.telemetry.compiles.EVENTS`: traced,
    lowered, compiled), its lowering's (`FitSearch.lowering`), which its probe adds its compile to
    (`Probe.spent`)."""
    spread: tuple[str, ...] = ()
    """The mesh axes a projection of its step spread over as it traced (`dew.nn.sharding.Link.spread`), which
    a step kept apart from its trace (`dew.training._candidates.candidate_for`) sets again on the links of the
    trace that reads it."""
    joined: int = 0
    """What the Newton-Schulz stacks of one shape its updates join two or more of where its run states no
    group hold by count (`dew.newton_schulz.joined_held`), every Muon transform's together, 0 where they join
    none: an estimate that orders its plan's release (`Parting`) and rules none out."""
    head_product: jax.lax.PrecisionLike | None = None
    """The product its head took as its step traced (`dew.objectives.lm.chunked.head_products`: the states its
    table reads, past its projection and input quantizer), by which a tile is priced off its schedule
    (`FitSearch.tiled`); None where it scored no head through a table, two at other products, or its trace was
    JAX's cache's."""
    resident: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """The bytes the state it was lowered from held on each of this process's devices as it was lowered
    (`resident_on`), read off the placed arrays before their shapes stood for them (`prepared`): the arguments
    its step reuses where they lie, which its compile's limit gives back (`FitSearch.limited`)."""
    arguments: Mapping[Hashable, int] = dataclasses.field(default_factory=dict)
    """The bytes its step's arguments take of each of this process's devices as XLA counts them (its prepared
    state's trees and its batch, placed), which a search before the state is placed reads its compile's limit
    by (`FitSearch.limited`)."""
    traced: jcore.Jaxpr | None = None
    """Its step's own traced program, the last trace, whose names a jump prices keeping beside its place's
    saves (`FitSearch.kept`, `keeping.named_saves`), read only by a jump."""
    share: float = 1.0
    """The share of a microbatch's rows a device holds, its batch's leading leaf as placed."""

    @property
    def lowered(self) -> jax.stages.Lowered:
        """The program, which a plan's search and its guided compile read before it is released."""
        assert self.program is not None, "a plan's program is released once the plan is admitted"
        return self.program


class Relowered:
    """What a compile lowered afresh where a kernel spilled (`report.compiled`'s `relower`): each candidate
    `lower` gives, the last the one the executable compiled from, its lowering and kernel report the
    executable's."""

    def __init__(self, lower: Callable[[], Candidate]):
        self.lower, self.last = lower, None

    def __call__(self) -> jax.stages.Lowered:
        self.last = self.lower()
        return self.last.lowered

    def candidate(self, compiled: Candidate) -> Candidate:
        """The candidate the executable compiled from: `compiled`, the one first lowered, where the compile
        lowered none afresh."""
        return compiled if self.last is None else self.last


class SampledStep(NamedTuple):
    """A step that also summarizes what the run inspects (`Candidate.sampled`): the program it compiled from
    (its lowering), which a run compiled ahead names it by (`program_digest`), and its executable. A plan the
    run steps by lets the lowering go (`Planned.released`): JAX holds every executable compiled from a
    lowering while the lowering lives, so a kept one held the sampled module resident through the run (base
    review of 2ffc61c8c, F2)."""

    lowered: jax.stages.Lowered | None
    executable: jax.stages.Compiled


class CommitStep(NamedTuple):
    """The commit of the window a step's microbatches pool apart (`Candidate.commit`), compiled beside its
    step under the plan's options and admitted with it: the program it compiled from, which its plan lets go
    as it lets the step's go (`Planned.released`), and its executable, which the run calls once a step after
    its microbatches (`dew.training.compiler.StepCompiler.runner`)."""

    lowered: jax.stages.Lowered | None
    executable: jax.stages.Compiled


class Room(NamedTuple):
    """Whether a plan fits the devices (`Planned.fits`), and the headroom of each program it runs that was
    checked: its step's as its fit is read (`Planned.judged`: its sampled step's where it samples and that is
    checked), and its window's commit's where it commits apart (row 15740), None where it commits in its
    step's program or no check reached it; a program's None too where its devices state no memory."""

    fit: bool
    headroom: int | None
    commit: int | None = None

    @property
    def tightest(self) -> int | None:
        """The least headroom of the programs checked: a refused plan's shortfall."""
        return min((room for room in (self.headroom, self.commit) if room is not None), default=None)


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
    """The split a step reads its batch in at the rung the objective stands on, or None where none of
    `candidates` (ascending: the batch read in that many equal microbatches) fits there.

    `fits(split)`, a compile at the rung, is asked of `candidates[first]` first (the batch whole, a plan
    recorded or one a search before it found); past a miss, of the split that compile computes as the first
    that can fit (`after`, an index into `candidates`, from what it read: `MemoryMiss`), the finest where they
    compute none, and so on from each compile that misses, upward, until one fits or the finest misses. A
    split that fits past one not asked is asked of the split before it, down to one that misses; the split
    before `first` is taken as missed, by the record the start read or the miss that computed `first`, unless
    `coarsest` names the coarsest the walk may descend to past a fit at `first` (a place asked first at the
    split its pricing read, none coarser asked there). XLA fuses and schedules each split's program again, so
    its temporaries can fall faster than its rows and a coarser split fit that the figures said would not; no
    figure bounds what a split frees, and the compile at each is the judge. A tight start at one rung is two
    compiles where the split computed is the fewest that fit.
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
microbatch's rows, the compile's seconds and its `Verdict` (a search stopped before its end said nothing of
the rungs it had refused, 2026-12-03); a miss as a warning, as every compile it costs is said, a fit as
information."""


def gib(value: int | None) -> str:
    """`value` bytes in GiB as the search says them, "unknown" for none."""
    return "unknown" if value is None else f"{value / 2**30:.2f} GiB"


@dataclasses.dataclass(frozen=True)
class Verdict:
    """Why the search took or refused a compile (`judged`): "fits", with its headroom; "short", by its least
    headroom, with XLA's temporaries and arguments, what the fit check placed beside them and the terms it
    admitted by (resident, beside, temporaries); "stopped", XLA's compile stopped past the limit it compiled
    under (`limit_exited`), short as it states; or "refused", no memory read, a compile that failed, with the
    refusal it raised."""

    kind: str
    headroom: int | None = None
    temp: int | None = None
    argument: int | None = None
    beside: int | None = None
    admitted: tuple[int, int, int] | None = None
    refusal: str | None = None

    @classmethod
    def judged(cls, probe: Probe, executable: jax.stages.Compiled | None,
               refusal: BaseException | None) -> Verdict:
        """`probe`'s verdict, the executable its fit was judged on, and the refusal its compile raised."""
        if probe.fits:
            return cls("fits", probe.headroom)
        if executable is None:
            return cls("refused", refusal=None if refusal is None else f"{type(refusal).__name__}: {refusal}")
        return cls("stopped" if limit_exited(executable) else "short", probe.headroom, probe.temp,
                   probe.argument, probe.beside, probe.admitted)

    def __str__(self) -> str:
        if self.kind == "fits":
            return f"fits, {gib(self.headroom)} to spare"
        if self.kind == "refused":
            return f"refused before its memory was read: {(self.refusal or 'no compile')[:400]}"
        short = None if self.headroom is None else -self.headroom
        terms = "" if self.admitted is None else (
            f"; admitted as {gib(self.admitted[0])} resident, {gib(self.admitted[1])} beside and "
            f"{gib(self.admitted[2])} of temporaries")
        stopped = " (XLA stopped it past the limit it compiled under)" if self.kind == "stopped" else ""
        return (f"short by {gib(short)}{stopped}: temporaries {gib(self.temp)}, arguments "
                f"{gib(self.argument)}, beside {gib(self.beside)}{terms}")


@dataclasses.dataclass(frozen=True)
class Probe:
    """One compile of a plan's search (`searched`, `walked`): the split, the rows of its microbatch and the
    rung (`rung_record`) it compiled at, what the fit check read, this process's tightest headroom and XLA's
    temporaries and arguments and what the step places beside its temporaries (`beside`), None where none were
    read."""
    split: int
    rows: int
    rung: Mapping[str, JSON]
    fits: bool
    headroom: int | None
    temp: int | None
    argument: int | None
    ahead: bool = False
    """Whether the executable was compiled before this search, not by it: the step compiled ahead
    (`FitSearch.ahead`), or one a search before it compiled (`FitSearch.executables`)."""
    compile_seconds: float = 0.0
    """Time spent compiling or loading this program, apart from its shape trace and lowering."""
    spent: Mapping[str, float] = dataclasses.field(default_factory=dict)
    """The seconds JAX recorded of the candidate's work, its traces, lowerings and backend compile by kind
    (`Candidate.spent` and its compile's), which the compiled-step record and the perf gate read."""
    beside: int | None = None
    """The bytes the fit check placed beside the step's temporaries (`placed_beside`): its outputs that write
    over no donated argument and what the loop holds outside the step (copies, accumulators, a state not
    placed yet). None where none were read."""
    admitted: tuple[int, int, int] | None = None
    """The terms the fit check admitted by (`memory.admission`: resident, beside, temporaries), the
    executable's whose fit it states (the sampled step's where it stands for the step, `FitSearch.measured`);
    None where it read none."""
    commit: int | None = None
    """This process's tightest headroom beside its window's commit, where the step commits it in a program of
    its own that fits (`Candidate.commit`, row 15740): the plan runs both, so its room is the lesser of this
    and `headroom`. None where the step commits in its own program."""
    weight_gathers: Mapping[str, float] | None = None
    """The bytes one call of its step's executable, a microbatch's (an update calls it `split` times),
    all-gathers of the step's weights in its forward, in its backward and in neither it can tell
    (`dew.telemetry.instrumentation.weight_gathers`): read where its search is the offline frontier's
    (`FitSearch.frontier`), of the step's own program, never an inspecting run's sampled twin; else None."""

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
                   beside=beside, weight_gathers=gathers)

    def regathered(self) -> float | None:
        """The bytes its backward gathers of the step's weights (`weight_gathers`), None where none were read
        or some gather's phase was not (its `unknown` bytes)."""
        if self.weight_gathers is None or self.weight_gathers.get("unknown", 0) > 0:
            return None
        return self.weight_gathers["backward"]

    def record(self) -> dict[str, JSON]:
        return {"split": self.split, "rows": self.rows, **self.rung, "fits": self.fits,
                "headroom": self.headroom, "temp": self.temp, "argument": self.argument,
                "ahead": self.ahead,
                "compile_seconds": self.compile_seconds,
                "beside": self.beside, "admitted": None if self.admitted is None else list(self.admitted),
                "spent": dict(self.spent), **({} if self.commit is None else {"commit": self.commit}),
                **({} if self.weight_gathers is None else {"weight_gathers": dict(self.weight_gathers)})}

    def named(self) -> str:
        tile = ("" if self.rung["head_tile"] is None else ", the head tiled" if self.rung["head_fused"]
                else ", the head tiled, its gradient in the backward")
        defaults = ", XLA's default options" if self.rung["xla_defaults"] else ""
        return f"{self.split} x {self.rows} rows at remat {self.rung['remat']!r}{tile}{defaults}"


def unplanned(probes: Sequence[Probe]) -> str:
    """Why no candidate fits: every candidate the plan compiled, and the closest, the most headroom, with its
    numbers; where none read any, the last, which XLA refused."""
    gib = 1024 ** 3
    known = [probe for probe in probes if probe.headroom is not None]
    closest = max(known, key=lambda probe: probe.headroom or 0) if known else probes[-1]
    if closest.headroom is None or closest.temp is None or closest.argument is None:
        said = f"the last, {closest.named()}, XLA refused for memory"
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
            names = ('bytes_limit', 'bytes_in_use', 'largest_free_block_bytes', 'pool_bytes')
            said = " Its tightest device's allocator: " + ", ".join(
                f"{name} {tightest[name] / gib:.2f} GiB" for name in names if name in tightest) + "."
        for split, over in sorted(self.alone.items()):
            said += (f" At a split of {split}, its arguments alone (its state"
                     f"{' and what its update window keeps' if split > 1 else ''}, at no temporary, narrow "
                     f"copy or batch) took {over / gib:.2f} GiB past the devices' room, which no remat "
                     f"frees{'' if split > 1 else ', nor any split'}; hold its optimizer state on the host "
                     "(Layout(host=('opt_state',))), keep narrower optimizer state, or spread it over more "
                     "devices.")
        super().__init__(unplanned(self.probes) + said)


@dataclasses.dataclass(frozen=True)
class Rung:
    """A place on the fit ladder (`FitSearch.ladder`): the modules the objective runs (their remat), its
    head's tile and fusion, whether the step compiles under XLA's defaults (`required` alone) and whether it
    reads narrow copies, all `FitSearch.at` puts the objective and the search at; and whether its step keeps
    each layer's gathered compute weights for its backward (`gathered`, `StepSettings.gathered`), a place the
    offline frontier alone asks (`FitSearch.above`); and whether its looped decoder reads its block gathered
    once (`loop_gathered`, `StepSettings.loop_gathered`), a place the search asks beside the one its ladder
    names (`FitSearch.gathered_beside`, `FitSearch.jumped`)."""
    modules: tuple[nn.Module, ...]
    tile: tuple[int, int] | None
    fused: bool
    xla_defaults: bool
    narrow: bool
    ns_group: int | None = None
    gathered: bool = False
    loop_gathered: bool = False

    @staticmethod
    def of(objective, xla_defaults: bool, narrow: bool, ns_group: int | None = None,
           gathered: bool = False, loop_gathered: bool = False) -> Rung:
        """Where `objective` stands, under XLA's defaults or not, reading narrow copies or not, joining its
        Newton-Schulz stacks `ns_group` at a time (all where None), keeping its gathered weights or not, and
        reading its looped block gathered or not."""
        return Rung(tuple(entry.module for entry in objective.program_key()), head_tile_of(objective),
                    head_fused_of(objective), xla_defaults, narrow, ns_group, gathered, loop_gathered)

    def put(self, objective) -> None:
        """`objective` at this rung: its modules and its head's tile and fusion. The options and copies are
        its compiler's or its search's to set (`FitSearch.at`, `StepCompiler._planned`)."""
        objective.substitute(list(self.modules))
        objective.restore_head(self.tile, fused=self.fused)


def _stated(rung: Rung) -> RecomputeStatement | None:
    """What `rung`'s model recomputes (`StatesRecompute`), None where none of its modules states it or two
    state otherwise: their values share one scope (`RUNG_SCOPE`), which tells no module's from another's."""
    stated = {module.recompute_statement() for module in rung.modules if isinstance(module, StatesRecompute)}
    return next(iter(stated)) if len(stated) == 1 else None


def kept_at(rung: Rung, start: Rung) -> tuple[Callable[[Held], bool], Callable[[Held], bool]] | None:
    """Which of the buffers the step held at `start` it holds at `rung` (`LiveProfile.peak`'s `kept`), and
    which of those it does not it recomputes, made by its forward all the same (`recomputed`), each dropped at
    most once: none of the residuals `rung`'s recomputation drops (`RecomputeStatement`, `Held.residual`),
    none of its whole head's logits where `rung` tiles a head `start` held whole, fused or not (`HEAD_SCOPE`;
    what the tile holds in their place is `priced`'s), none of its narrow copies' casts where `rung` reads
    none (`COPIES_SCOPE`; the copies themselves are arguments, `priced`'s bank). None where `rung` changes
    what no buffer's name tells: a remat no statement names, another tile or fusion of a tiled head, XLA's
    other options or another stacks' group."""
    said = None if rung.modules == start.modules else _stated(rung)
    tiles = start.tile is None and rung.tile is not None
    if ((said is None and rung.modules != start.modules) or rung.xla_defaults != start.xla_defaults
            or rung.ns_group != start.ns_group or (rung.narrow and not start.narrow)
            or (not tiles and (rung.tile, rung.fused) != (start.tile, start.fused))):
        return None
    copies = start.narrow and not rung.narrow

    def gone(buffer: Held) -> bool:
        return (tiles and HEAD_SCOPE in buffer.op_name) or (copies and COPIES_SCOPE in buffer.op_name)

    def recomputed(buffer: Held) -> bool:
        return (said is not None and buffer.residual and said.drops(buffer.op_name, buffer.names)
                and not gone(buffer))

    return (lambda buffer: not (gone(buffer) or recomputed(buffer))), recomputed


Tiled = Callable[[tuple[int, int], tuple[int, int], bool, int], int | None]
"""The bytes of logits a head tiled at a tile, fused or not, holds at once, given the shape of the whole
logits a device held and their bytes each (`dew.objectives.lm.head.HeadedObjective.tiled_logits`); None where
it does not price that move."""


def priced(rung: Rung, start: Rung, profile: LiveProfile, bank: int, tiled: Tiled | None,
           ratio: int = 1) -> int | None:
    """What the step at `rung` frees of the peak it held at `start`, priced over `start`'s whole schedule
    (`profile`), at `ratio` times the microbatches the profile's compile read (a microbatch's rows' buffers at
    their share, `LiveProfile.peak`): its peak less the peak of the buffers `rung` keeps (`kept_at`) with the
    logits each head call `rung` tiles holds at once in their place (`tiled`, from the shape of that call's
    whole logits, `WHOLE_LOGITS`, over the positions they held: a step's main head and its next-token heads
    apart), plus the narrow copies' `bank` (their bytes among the step's arguments on a device, in the units
    the shortfall reads) where `rung` drops them. A buffer `rung` recomputes whose readers made a value its
    remat saves by name inside their fusions (`Held.fused`: a short convolution fused into its projection's
    readers at the start, which a rung saving 'conv' makes a buffer of its own) holds that value in its place,
    made at the buffer's forward's last read and held to the buffer's end, at its share of a finer split where
    the rows scale it by its own provenance, whole otherwise (row 15547). None where `kept_at` reads none, or
    where `rung` tiles a head whose whole logits the schedule names no buffer of under the head's scope
    (`HEAD_SCOPE`), or whose tile `tiled` does not price."""
    kept = kept_at(rung, start)
    if kept is None:
        return None
    keeps, recomputed = kept
    said = _stated(rung)
    # Each value once, however many recomputed buffers its maker reads: made where its forward last reads the
    # first of them, held as long as that buffer was.
    made: dict[tuple[int, str], tuple[Held, Fused, bool]] = {}
    for buffer in profile.held:
        for value, scaled in buffer.fused if recomputed(buffer) else ():
            if said is not None and not said.drops(buffer.op_name, (value.name,)):
                made.setdefault((buffer.trace, value.maker), (buffer, value, scaled))
    added: list[Held] = [
        Held(value.bytes, buffer.op_name, (value.name,), scaled=scaled, residual=False, trace=buffer.trace,
             start=(buffer.until or buffer.start + 1) - 1, end=buffer.end, buffer=-1, storage=-1 - index)
        for index, (buffer, value, scaled) in enumerate(made.values())]
    if start.tile is None and rung.tile is not None:
        calls = [buffer for buffer in profile.held if WHOLE_LOGITS in buffer.names]
        if tiled is None or not calls or any(HEAD_SCOPE not in call.op_name or len(call.shape) != 2
                                             for call in calls):
            return None
        for call in calls:
            tokens, columns = call.shape
            itemsize = call.bytes // (tokens * columns)
            held = tiled((-(-tokens // ratio), columns), rung.tile, rung.fused, itemsize)
            if held is None:
                return None
            added.append(Held(held, call.op_name, (), scaled=False, residual=False, trace=call.trace,
                              start=call.start, end=call.end, buffer=-1, storage=-1 - len(added)))
    released = bank if start.narrow and not rung.narrow else 0
    return profile.most - profile.peak(keeps, ratio, added, recomputed) + released


def predicted_short(rung: Rung, measured: Sequence[tuple[Rung, int]], start: Rung) -> int | None:
    """What `rung`, a place of the ladder past the start's narrow copies (their drop, a head's tile, XLA's
    defaults), is predicted to fall short by from what the search measured (`measured`: each rung asked and
    the least it fell short by): its remat's shortfall at the start's copies, head and options, less what each
    way it differs from those frees, as measured at another remat asked both ways. None where any of it is
    unmeasured: the place is asked as the ladder orders it. A place predicted short is asked after every other
    (`FitSearch.searched`), never dropped: XLA schedules each place anew, so a prediction orders the search
    and decides nothing (row 12463)."""
    def short(at: Rung) -> int | None:
        return next((bytes_ for asked, bytes_ in measured if asked == at), None)

    plain = dataclasses.replace(start, modules=rung.modules, ns_group=rung.ns_group)
    predicted = short(plain)
    if predicted is None:
        return None
    resets: tuple[Callable[[Rung], Rung], ...] = (
        lambda at: dataclasses.replace(at, narrow=start.narrow),
        lambda at: dataclasses.replace(at, tile=start.tile, fused=start.fused),
        lambda at: dataclasses.replace(at, xla_defaults=start.xla_defaults))
    for undone in resets:
        made = _changed(rung, undone)
        if not made:
            continue
        # What the change frees: a rung asked with it, against the same rung asked without it.
        found = next((other - bytes_ for asked, bytes_ in measured
                      if _changed(asked, undone) == made and (other := short(undone(asked))) is not None),
                     None)
        if found is None:
            return None
        predicted -= max(found, 0)
    return predicted


def _changed(rung: Rung, undone: Callable[[Rung], Rung]) -> tuple[tuple[str, JSON], ...]:
    """The fields `undone` resets on `rung`, as `rung` holds them: the change `rung` makes of that kind."""
    back = undone(rung)
    return tuple((name, getattr(rung, name)) for name in ("tile", "fused", "narrow", "xla_defaults")
                 if getattr(rung, name) != getattr(back, name))


@dataclasses.dataclass(frozen=True)
class Planned:
    """A plan `FitSearch` found: the step reading its batch in `split` microbatches, its executable and the
    options it compiled under, and the rung it compiled at, as a record (`rung`) and as the place on the
    ladder the objective and its compiler stand at (`at`: its modules, head tile and fusion, XLA's default
    options or not, narrow copies or not). `profiled` is the runs and the bytes of the profile that guided its
    executable (`guided`), None where none did."""
    split: int
    candidate: Candidate
    executable: jax.stages.Compiled
    options: jax.stages.CompilerOptions | None
    rung: Mapping[str, JSON]
    at: Rung
    profiled: tuple[int, int] | None = None
    sampled: SampledStep | None = None
    """The step that also summarizes what the run inspects (`Candidate.sampled`), compiled under the plan's
    options and admitted with it (`FitSearch.measured`); None in a run that inspects nothing."""
    commit: CommitStep | None = None
    """The commit of the window the step's microbatches pool apart (`Candidate.commit`), compiled under the
    plan's options and admitted with it (`FitSearch.measured`); None where the step commits in its own
    program."""

    @property
    def judged(self) -> jax.stages.Compiled:
        """The executable its fit is read by: its sampled step's where it samples, else its own."""
        return self.executable if self.sampled is None else self.sampled.executable

    def fits(self, mesh: Mesh, held: int, built: int = 0, *, sampled: bool = True) -> Room:
        """`step_fits` of every program the plan runs, `held` bytes beside each, `built` of them among its
        arguments, each checked where those before it fit: its step, its sampled step where `sampled` and it
        samples, and its commit (rows 15985, 15740), each's headroom read apart (`Room`)."""
        fit, headroom = step_fits(self.executable, mesh, held, built)
        if fit and sampled and self.sampled is not None:
            fit, headroom = step_fits(self.sampled.executable, mesh, held, built)
        if not fit or self.commit is None:
            return Room(fit, headroom)
        committed, commit = step_fits(self.commit.executable, mesh, held, built)
        return Room(committed, headroom, commit)

    def record(self) -> dict[str, JSON]:
        record: dict[str, JSON] = {"split": self.split, "rows": rows_of(self.candidate.micro), **self.rung}
        if self.profiled is not None:
            runs, profile = self.profiled
            record["pgle"] = {"runs": runs, "bytes": profile}
        return record

    def parts(self, mesh: Mesh) -> list[jax.Array]:
        """The microbatch index of each of the step's `split` calls, on every device of `mesh`."""
        return [jax.device_put(np.int32(part), NamedSharding(mesh, P())) for part in range(self.split)]

    def guided(self, profile: bytes, runs: int, mesh: Mesh, relower: Callable[[], Candidate]) -> Planned:
        """This plan with its program compiled again under the options its executable compiled under, guided
        by `profile` of `runs` runs (`Trials.profiled`) as JAX's jit guides AutoPGLE's (XLA's
        feedback-directed `fdo_profile`, which JAX shares across a pool's processes under AutoPGLE), and held
        to the fit check the plan passed: a schedule the profile guides may keep more alive at once, and one
        that no longer fits is refused. It compiles through the kernel templates' reports (`report.compiled`),
        the plan's step lowered afresh where a kernel spills (`relower`, `Relowered`). An empty profile, of a
        backend XLA profiles none of, leaves the executable as it is. The plan given up holds the executable
        it replaces, which goes with it and its program (`released`)."""
        if not profile:
            return dataclasses.replace(self, profiled=(runs, 0))
        relowered = Relowered(relower)
        # Whole, never stopped at the limit the plan's compile read before its profile ran (`unlimited`): the
        # fit check below judges it, its runnable binary alone handed on.
        executable = guided_compile(self.candidate.lowered, unlimited(self.options), profile, relowered)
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
        """This plan as the run keeps it once admitted: its executables without the programs they were lowered
        from. JAX keeps each executable compiled from a lowering while the lowering lives (its in-memory
        compilation cache), so releasing them lets go every executable but those the run steps."""
        sampled = None if self.sampled is None else self.sampled._replace(lowered=None)
        commit = None if self.commit is None else self.commit._replace(lowered=None)
        return dataclasses.replace(self, candidate=dataclasses.replace(self.candidate, program=None),
                                   sampled=sampled, commit=commit)


def released(trees) -> None:
    """Delete every buffer of `trees`, which nothing reads again: what a step lets go of before the next is
    planned or built, so the devices hold none of it beside what replaces it. An array already deleted stays
    so (`Array.delete` returns at once)."""
    for leaf in jax.tree.leaves(trees):
        leaf.delete()


@dataclasses.dataclass
class Trials:
    """Trial runs of a plan's steps on `batch` from `state`, each on a copy of the state as it stood (`run`),
    used to profile the admitted plan under AutoPGLE (`profiled`). A state the trials own (`owned`, `fit`'s)
    is stepped by the first trial and deleted, each later trial stepping a fresh copy from the host, so the
    devices hold one state at a time, and `state` is then a copy as it stood, for the run to go on from. One
    they borrow (a compile given none, `Trainer.compile`) is never stepped and stays `state`: each trial steps
    a copy beside it, freed as the trial ends, for which the devices must hold room (`profiled`)."""
    state: TrainState
    batch: Batch
    owned: bool = True
    restored: Callable[[], TrainState] | None = None
    """The moving state as it stood, copied to the host at the first trial (`snapshot`)."""

    def run[R](self, trial: Callable[[TrainState], R]) -> R:
        """`trial` on a copy of the state as it stood, which it may step and donate."""
        # The frozen tree is no step's to change or donate, and the objective's held tree shares it: it is
        # kept as it is, and the moving state alone is copied, freed and restored.
        moving, frozen = apart(self.state)
        if self.restored is None:
            self.restored = snapshot(moving)
        stepped = moving if self.owned else self.restored()
        outcome = trial(together(stepped, frozen))
        # What the trial did not donate of the state it stepped is freed too, so nothing holds a reference to
        # a state handed to a trial, on any backend.
        released(stepped)
        if self.owned:
            self.state = together(self.restored(), frozen)
        return outcome

    def profiled(self, step: Callable, planned: Planned, mesh: Mesh, runs: int) -> bytes:
        """XLA's profile of `runs` runs of `planned`'s executable, each over the microbatches of `batch` and
        waited on, as JAX's AutoPGLE waits on the runs it profiles
        (`jax.experimental.profiler.get_profiled_instructions_proto`), on a trial, which `step` steps once
        first, untraced, so what a step builds at its first call (its window, its narrow copies) is built and
        the trace holds the executable alone; empty on a backend XLA profiles none of. A process holds one
        profiling session at a time, so a capture of the caller's own running (`dew.Profiler`) is refused
        (`PGLE_CAPTURE`), as a fit's window is under AutoPGLE. Borrowed trials first hold the step and its
        commit, which they run, unsampled, to room for the copy they step beside the caller's state, refused
        where there is none."""
        if active_profile() is not None:
            raise RuntimeError(PGLE_CAPTURE)
        if not self.owned:
            # The copy a borrowed trial steps sits beside the caller's state, which the plan admitted alone.
            copy = placed_bytes(apart(self.state)[0])
            room = planned.fits(mesh, planned.candidate.held + copy, sampled=False)
            if not room.fit:
                raise RuntimeError(
                    "AutoPGLE (jax_enable_pgle) profiles a step compiled with no trials on a copy of the "
                    f"state beside the caller's, which needs {-(room.tightest or 0)} bytes more than "
                    "its tightest device has; compile it with Trials(state, batch), which steps the state "
                    "itself as fit does, and step on from trials.state")

        def profile(state: TrainState) -> bytes:
            stepped, *_ = step(state, self.batch)
            current, held = apart(stepped)
            parts = planned.parts(mesh)

            # The window its microbatches pool apart committed as the run commits it, once it fills
            # (`WindowCount`, the runner's).
            count = None if planned.commit is None else WindowCount(local_count(stepped.window_size))

            def once() -> None:
                nonlocal current
                if count is not None:
                    count.read(current.accumulation)
                for part in parts:
                    current, *stepped = planned.executable(current, held, self.batch, part)
                    if planned.commit is not None and count is not None and count.filled():
                        loss, _, finite, *_ = stepped
                        current, *_ = planned.commit.executable(current, held, loss, finite)
                if count is not None:
                    count.returned(current.accumulation)
                jax.block_until_ready(current)

            return profile_of(once, runs)

        return self.run(profile)

    def profiled_programs(self, step: Callable, runs: int, platform: Callable[[jax.stages.Compiled], bool]
                          ) -> tuple[bytes, list[Ran]]:
        """XLA's profile of `runs` steps of `step` (a host step, whose programs are each an executable of its
        own run through Dew's compile point) on a trial (`profile_of`), after one untraced, as `profiled`'s;
        with each executable those steps ran that `platform` takes (an accelerator's), its program and its
        lowering, traced as the call traced it (`options.running`), which a guided compile reads
        (`guided_compile`). One profile serves every program: XLA keys each instruction's cost by its module's
        fingerprint. A trial borrowed on the host holds its copy in host memory, no device's."""
        if active_profile() is not None:
            raise RuntimeError(PGLE_CAPTURE)
        ran: dict[int, Ran] = {}

        @contextlib.contextmanager
        def recorded(program: OuterProgram, executable: jax.stages.Compiled, args: tuple, kwargs: dict):
            if id(executable) not in ran and platform(executable):
                # Over its arguments' shapes, which a later lowering (a spill's) reads after the trial donated
                # them; lowered here, under the contexts the call traced in.
                shaped, named = jax.tree.map(
                    lambda leaf: shapes_of(leaf) if isinstance(leaf, jax.Array) else leaf, (args, kwargs))
                lower = functools.partial(program.lower, *shaped, **named)
                ran[id(executable)] = (program, executable, lower(), lower)
            yield

        def profile(state: TrainState) -> bytes:
            current, *_ = step(state, self.batch)

            def once() -> None:
                nonlocal current
                current, *_ = step(current, self.batch)
                jax.block_until_ready(current)

            with running(recorded):
                return profile_of(once, runs)

        return self.run(profile), list(ran.values())


type Ran = tuple[OuterProgram, jax.stages.Compiled, jax.stages.Lowered, Callable[[], jax.stages.Lowered]]
"""An executable a profiled trial ran (`Trials.profiled_programs`): its program, it, its lowering and what
lowers it again (a spill's relowering, `report.compiled`)."""


def profile_of(run: Callable[[], None], runs: int) -> bytes:
    """XLA's profile of `runs` calls of `run`, each waiting on what it ran, as JAX's AutoPGLE waits on the
    runs it profiles, in one profiling session of its own (`jax.experimental.profiler
    .get_profiled_instructions_proto`): empty on a backend XLA profiles none of. The one place Dew reads JAX's
    profile of a trial (`Trials`)."""
    with tempfile.TemporaryDirectory() as directory:
        # XLA reads the trace alone, so the capture writes no XProf reports.
        with Profiler(directory, reports=False) as profiler:
            for _ in range(runs):
                run()
        (capture,) = profiler.captures
        (session,) = capture.glob("plugins/profile/*")
        return get_profiled_instructions_proto(str(session))


def guided_compile(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None, profile: bytes,
                   relower: Callable[[], jax.stages.Lowered]) -> jax.stages.Compiled:
    """`lowered` compiled again under `options` guided by `profile` (`profile_of`), as JAX's jit guides
    AutoPGLE's (XLA's feedback-directed `fdo_profile`), through the kernel templates' reports
    (`report.compiled`, `relower` lowering afresh where a kernel spills): a device plan's step
    (`Planned.guided`) and each program of a host step (`StepCompiler._guided_host`) alike."""
    return report.compiled(lowered, {**(options or {}), "fdo_profile": profile}, relower=relower)


class ExecutableKey(NamedTuple):
    """An executable's key among those a run's searches hold (`compiled_key`): its program within this process
    (`program_key`), its options as text and the devices it loads on."""

    program: Hashable
    options: str
    devices: tuple


def compiled_key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None,
                 devices: Sequence) -> ExecutableKey:
    """The key of the executable a plan compiles from `lowered` under `options` for `devices`, which a run's
    searches hold for each other (`FitSearch.executables`): the program within this process (`program_key`),
    one for a lowering over a state's shapes before it is placed and over the placed state, the options as
    text, and the devices it loads on."""
    return ExecutableKey(program_key(lowered), repr(sorted((options or {}).items())), tuple(devices))


HeldExecutables = CodeBounded[ExecutableKey, jax.stages.Compiled]
"""The executables a run's searches hold for each other and its refits (`FitSearch.executables`), by key
(`compiled_key`), each charged its device code (`code_bytes`) within the run's bound (`CodeBounded`): each let
go handed to the table's `released`, which drops what else of the process holds it (the run's compiler's: the
traced steps it keeps of that program, `dew.training._candidates.forget_program`). Letting one go frees it
where nothing else holds it, a plan stepping on it holding its own (`Planned`), so a refit of a shape let go
compiles again, or reads its program back from the persistent cache."""


def settled(planned: Planned, probes: Sequence[Probe], search: FitSearch,
            frontier: Sequence[Probe] | None = None,
            lighter: Sequence[Probe] | None = None) -> dict[str, JSON]:
    """The admitted plan, its kernel report, every compile needed to find it, and the kernels those compiles
    found spilling and the launch configs refused where it searched (`FitSearch.kernels`), which the run's
    telemetry reports with it (`StepCompiled`); planned ahead with its `frontier`, each rung above the plan
    that fits at fewer microbatches (`FitSearch.above`), and each rung below it that the search passed over
    and that fits (`FitSearch.below`, `lighter`). There is no alternative-policy timing or selection in the
    record."""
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


def pool_record(devices: Sequence) -> dict[str, JSON]:
    """The allocator's limit a plan was made against, its tightest device's (`device_memory`), with the pool's
    share and its source (`dew._devices.pool_statement`): a plan held to JAX's 75% of the device, its backend
    opened before Dew sized the pool, is visible as such. Devices this process does not attach plan against
    the memory stated for them (`compile_only`), at the share their loading run takes."""
    limits = [limit for device in devices if (limit := device_memory(device).get("bytes_limit")) is not None]
    attached = set(jax.local_devices())
    # Devices this process does not attach plan at the share their loading run states (`stated_share`).
    shares = [pool_share() if (share := stated_share(device)) is None else share
              for device in devices if device not in attached]
    stated = {"share": min(shares), "source": "compile_only"} if shares else pool_statement()
    return {"limit": min(limits, default=None), **stated}


def refusal_record(identity: str, config: Hashable, names: frozenset[str]) -> dict[str, JSON]:
    """A launch config refused for its kernels' spills (`report.refused_launches`), the config by its text."""
    kernels: list[JSON] = [*sorted(names)]
    return {"launch": identity, "config": repr(config), "kernels": kernels}


def rewrite_record(made) -> dict[str, JSON]:
    """A region the algebra pass rewrote as a compile traced its program (`dew.algebra.engine.AlgebraReport`,
    `report.rewrites`): its equations, the sets admitted and the matches each fired, its iterations, nodes and
    limits, its price before and after, its seconds, the roots its splice took, and whether an earlier window
    of its structure derived it."""
    fired: dict[str, JSON] = dict(made.fired)
    limits: list[JSON] = list(made.limits)
    admitted: list[JSON] = list(made.admitted)
    return {"equations": made.equations, "admitted": admitted, "fired": fired, "iterations": made.iterations,
            "nodes": made.nodes, "limits": limits, "limited": made.limited, "before": made.before,
            "after": made.after, "seconds": made.seconds, "spliced": made.spliced, "reused": made.reused}


def spill_record(miss: report.Miss) -> dict[str, JSON]:
    """A kernel a compile refused, or a launch whose program's block XLA refused (`report.Miss`): every field
    the miss holds, read from its declaration so a field it gains is saved with the plan too, its launch's
    config by its text."""
    record = {field.name: getattr(miss, field.name) for field in dataclasses.fields(miss)}
    return {**record, "config": None if miss.config is None else repr(miss.config)}


class _NoneFits(Exception):
    """A search ended where the whole batch's arguments alone were read past the devices' room
    (`FitSearch.ruled_out`): no rung or split fits."""


@dataclasses.dataclass
class Parting:
    """Where a climb asks a rung with its joined Newton-Schulz stacks parted (`released(1)`), as each rung
    asked joined misses: at once where no process fell short there by more than the stacks hold by count
    (`estimate`, `dew.newton_schulz.joined_bytes`), else once every rung asked joined has missed (`deferred`,
    `FitSearch.searched`), as a count orders the asks and rules none out (XLA's buffers can hold more than it
    counts: a spectral preconditioning's SVD). Each rung's own: one parted leaves the next rung asked joined
    first, which may fit as it is, and one whose parting freed nothing leaves the next rung's to its own miss
    (row 12463). A parted rung's miss measures what parting freed (`measured`), which then stands in for the
    count: parting that freed nothing is asked at no later rung at once, every joined rung asked first, so a
    climb that fits joined higher up asks no parted step past its start."""
    estimate: int
    """What the step's joined stacks free where parted: their count (`joined_bytes`), every process's the
    same, until a parted rung measures it (`measured`); 0 where it joins none."""
    gather: Callable[[object], list]
    """How every process's verdict is read (`FitSearch.gather`), so each asks the same rungs."""
    deferred: list[Rung] = dataclasses.field(default_factory=list)
    """The parted variants a miss past the count left for the climb's end, in the order it reached them."""
    futile: bool = False
    """Whether a parted rung's miss measured parting to free nothing on some process (`measured`)."""

    def after(self, rung: Rung, shortfall: int | None, updating: int | None = None) -> Rung | None:
        """`rung`, asked joined and missed by `shortfall` (None where it measured no miss), parted, where it
        is asked at once: every process's miss measured and within what parting frees, which no parted rung
        measured to free nothing, and which is no more than the miss's peak holds of the update's own values
        (`updating`, `LiveSet.updating`: the stacks are the update's, so a peak in the forward or the backward
        holds none of them, and parting lowers no such peak; row 12463); None where its parted variant is
        deferred, or where the step joins no stacks or its rung parts them already."""
        if not self.estimate or rung.ns_group is not None:
            return None
        parted = dataclasses.replace(rung, ns_group=1)
        frees = self.estimate if updating is None else min(self.estimate, updating)
        if self.futile or any(self.gather(shortfall is None or shortfall > frees)):
            self.deferred.append(parted)
            return None
        return parted

    def measured(self, joined: int | None, parted: int | None) -> None:
        """A rung's parted variant missed by `parted` where the rung joined missed by `joined` at the same
        split (None where either measured nothing there): what parting freed, the least any process measured,
        stands in for the count; none freed on some process makes parting futile; a process that measured
        nothing leaves both as they were, every process alike."""
        freed = self.gather(None if joined is None or parted is None else joined - parted)
        if any(value is None for value in freed):
            return
        if any(value <= 0 for value in freed):
            self.futile = True
        else:
            self.estimate = min(freed)


class Jump(NamedTuple):
    """The place a start's schedule reads as fitting (`FitSearch.jumped`): its rung, the index among the
    candidate splits of the split it reads it at (where its walk begins, `walked`'s `first`), what the
    schedule prices it to free and what the start fell short by there, which a miss at it is read against
    (`FitSearch.moved`)."""

    rung: Rung
    first: int
    freed: int
    short: int


class Lower(Protocol):
    """A search's step at a split, whether it keeps its narrow copies, the Newton-Schulz stacks it joins at a
    time (`ns_group`) and whether it keeps its gathered weights (`gathered`), at the objective's rung, lowered
    (`FitSearch.lower`)."""

    def __call__(self, split: int, narrow: bool, ns_group: int | None, gathered: bool = False,
                 loop_gathered: bool = False) -> Candidate: ...


@contextlib.contextmanager
def spending(candidate: Candidate | None = None) -> Iterator[dict[str, float]]:
    """The seconds JAX records of the work within the block, by kind (`EVENTS`: traced, lowered, compiled),
    added to `candidate`'s (`Candidate.spent`), in the dict it yields once the block ends."""
    held = dict({} if candidate is None else candidate.spent)
    with Ledger(None) as compiles:
        yield held
    for made in compiles.programs:
        held[made.kind] = held.get(made.kind, 0.0) + made.seconds


def _extent(shape: Sequence[int]) -> tuple[int, ...]:
    """`shape`'s sizes past its unit axes, in order of size: a parameter's and a buffer XLA lays it or its
    gradient out in (a grouped matmul's `[1, out, in]`) alike."""
    return tuple(sorted(size for size in shape if size != 1))


def _held_in_loop(profile: LiveProfile, span: tuple[int, int], copied: int, summed: int,
                  gathered: frozenset[tuple[int, ...]] = frozenset()) -> int:
    """What a sharded compile's peak (`profile`, its schedule as XLA's buffer assignment states it) rises
    by where its looped block of layers `span` is read gathered once: the block's copy (`copied` bytes) held
    from the first of its forward's buffers to the last of its backward's, and its gradient's partial sum
    (`summed`) over its backward, each in memory of its own, at the most the schedule then holds at any
    position (the peak may move into the loop); in place of what each pass gathers and reduces of the block
    apart where `gathered` names a parameter's extent (`_extent`): its buffers of one (a pass's gathered
    weights, however laid out, and its unreduced gradient, which XLA holds until its reduce-scatter), which
    a block read from the copy aliases to it and to the partial sum, though XLA's own schedule of the
    gathered program may hold some (a bound below its rise). The bytes whole where no buffer of the block's
    states its span."""
    layers = {f"layers_{index}" for index in range(*span)}
    block = [buffer for buffer in profile.held if layers & set(buffer.op_name.split("/"))]
    forward = [buffer for buffer in block if forward_made(buffer.op_name)]
    backward = [buffer for buffer in block if backward_made(buffer.op_name)]
    if not forward:
        return copied + summed
    start, end = min(buffer.start for buffer in forward), max(buffer.end for buffer in [*forward, *backward])
    begun = min((buffer.start for buffer in backward), default=end)
    added = [Held(held, "", (), False, False, 0, first, end, -index, -index)
             for index, (held, first) in enumerate(((copied, start), (summed, begun)), 1) if held]
    apart = {id(buffer) for buffer in block if _extent(buffer.shape) in gathered}
    return max(profile.peak(lambda buffer: id(buffer) not in apart, added=added) - profile.most, 0)


def batch_rows(candidate: Candidate) -> frozenset[tuple[int, int]]:
    """The (argument, axis) pairs of the batch's rows among `candidate`'s step's arguments (its state's moving
    and frozen trees, its batch, its part, `step_program`): each batch leaf's leading axis, by its flat index
    among them."""
    moving, frozen = apart(candidate.prepared)
    offset = len(jax.tree.leaves(moving)) + len(jax.tree.leaves(frozen))
    return frozenset((offset + index, 0) for index in range(len(jax.tree.leaves(candidate.micro))))


@dataclasses.dataclass
class FitSearch[LossT, EffectsT]:
    """A step's search over the fit ladder: the first of the run's split candidates (`splits`) and the
    objective's rungs that fit the devices, each lowered by `lower` at the rung once, compiled under its
    `options` or XLA's defaults, the head at the run's tile `base` at each remat rung (`ladder`). It holds
    what it lowered, compiled and measured, and the plan each rung fitted at.

    It asks rungs and splits in `searched`'s order, the rung it starts at first (`walked`: most runs fit
    there), until one fits. Each attempt is one compile which, on a GPU, stops after buffer assignment where
    the step cannot fit (`LIMIT_EXIT`), so a miss costs its assignment and no code generation, and states its
    live set (`LiveSet`, a miss read from JAX's persistent cache as a fresh compile's:
    `live_buffers.peak_live`), from which the split asked next is computed (`MemoryMiss`, `after`). What a
    rung keeps orders its residuals, not XLA's allocated peak, so no rung is passed over on a figure, and the
    log names every rung asked with what it needed. The plan is the first rung of that order that fits, at the
    coarsest split seen to fit there; the objective is left at its rung. `resumed`, a checkpoint's rung, is
    warned of where it misses; where nothing fits the search raises with the closest candidate's numbers.

    The live ladder chooses no host placement: a run places its commit state in pinned host memory by its
    layout (`Layout.host`, staged by `Transaction.past`), and a rung whose residuals rest there
    ('minimal_offloaded') is the offline frontier's alternative to 'full' (`above`), never a live rung."""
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
    token_axes: tuple[str, ...] = ()
    """The mesh axes the run's layout may split a step's tokens over (`looping.stream_axes`), which a gathered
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
    jump: dict[str, JSON] = dataclasses.field(default_factory=dict)
    """What its jump read (`jumped`): the place and split every process read as fitting off the start's
    schedule, what the start was short by there and what the place frees, or why it read none; empty where its
    start fit. Its plan records it (`settled`)."""
    chosen: jax.stages.CompilerOptions | None = None
    fits_at: dict[str, tuple[int, tuple[Candidate, jax.stages.Compiled, jax.stages.CompilerOptions | None],
                             SampledStep | None, CommitStep | None]] = dataclasses.field(default_factory=dict)
    """Each rung a split fitted at, by its record (`rung`, as `misses` holds a rung: a rung's modules are Flax
    modules, which need not hash), the last that fitted there (a walk's descent ends at its fewest): the
    split, its candidate, executable and the options it compiled under, its sampled step and its commit. The
    plan is the one at the rung `searched` settles on (`found`)."""
    sampled: SampledStep | None = None
    """The last measured candidate's sampled step (`measured`), which summarizes what the run inspects."""
    commit: CommitStep | None = None
    """The last measured candidate's commit, where its microbatches pool its window apart (`measured`)."""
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
    the devices' free bytes in all (`memory.available`), not on their allocators' largest block, which placing
    the state reshapes, so a state its pool's largest block cannot hold beside the step still fits. A
    candidate holds none of them (`Candidate.held`), so one cached for a placed state serves an unplaced
    one."""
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
    asked: list[Rung] = dataclasses.field(default_factory=list)
    """The rungs its search asked past the one it stood on first (`searched`), which a plan made offline asks
    none of again (`below`)."""
    executables: HeldExecutables = dataclasses.field(default_factory=HeldExecutables)
    """The executables its run's searches hold for each other, by key (`compiled_key`), the run's compiler's
    (`dew.training.compiler.StepCompiler`): a plan of the same program on the same devices, a provisional
    search's in a placed one's or a refit's, steps on one compiled before, and none is held past the run, a
    later trainer of the process reading its step back from the persistent compilation cache (row 12131's
    leak: a process-wide store kept a dropped run's device code and its collectives' room)."""
    holding: set[ExecutableKey] = dataclasses.field(default_factory=set)
    """The keys of the executables it put among `executables`: each a plan may step on, until the search
    settles and drops every one but its plan's (`released_unplanned`)."""
    kernels: dict[str, JSON] = dataclasses.field(default_factory=dict)
    """What the templates' reports found where the search compiled (`admitted`): each kernel its compiles
    found spilling (`report.misses`, `spill_record`), each launch config they refused
    (`report.refused_launches`), each region the algebra pass read (`report.rewrites`) and each traced
    program's whole pass in seconds (`report.passes`), none the registry held before it searched."""

    def __post_init__(self):
        self.factor = temporaries_factor(self.mesh)
        if self.remat == "full":
            # Every module at the top of its ladder, its whole recomputation, before the search starts there.
            remat_topmost(self.objective)
        self.started = self.remat_rung()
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
        """Drop what the search kept of every program it compiled but the plan's, now it settled on `planned`:
        each executable it held but the plan's step's and its sampled step's (`executables`), and each traced
        step it kept for a refit but the plan's (`dew.training._candidates.forget_unplanned`), every losing
        rung's and every frontier rung's (`above`, `below`) among them. A loaded executable holds its device
        code and, over several GPUs, its collectives' room outside XLA's pool for as long as it lives (row
        12131). A provisional search keeps them, for the plan made on the devices as they stand to take
        (`provisional`), until a plan is taken in its place (`settled`): its own, or the one a search on the
        placed devices made, whose programs it then keeps where it compiled them too; none (`planned` None),
        every one dropped (a later phase's search its run abandoned, `dew.training.ahead.LaterPlans`)."""
        if self.provisional and not settled:
            return
        from dew.training._candidates import forget_unplanned

        if planned is None:
            for key in self.holding:
                self.executables.pop(key, None)
            self.holding.clear()
            forget_unplanned([candidate.lowered for candidate in self.lowered.values()], None)
            return
        sampled = planned.sampled
        lowered = [planned.candidate.lowered, *([] if sampled is None or sampled.lowered is None
                                                 else [sampled.lowered])]
        stepped = {self.compiled_key(program, planned.options) for program in lowered}
        for key in self.holding - stepped:
            self.executables.pop(key, None)
        self.holding &= stepped
        forget_unplanned([candidate.lowered for candidate in self.lowered.values()],
                         planned.candidate.lowered)

    def past_selective(self) -> bool:
        """Whether a "selective" run's climb has put a module at the top of its ladder (`remat_topped`), its
        whole recomputation, which the run asks none of (`remat`)."""
        return self.remat == "selective" and remat_topped(self.objective) > self.topped

    def admitted(self, candidates: Sequence[int], first: int) -> tuple[Planned, tuple[Probe, ...]]:
        """The first fitting plan the split-and-rung search finds (`searched`), and every compile it made:
        each candidate compiled and judged by XLA's memory analysis of it on the devices' allocators
        (`step_fits`), the ladder walked from its first rung, each compile that misses naming the split asked
        next (`after`). Once admission succeeds, no optional alternate policy is compiled."""
        seen, held, traced = len(report.misses()), set(report.refused_launches()), len(report.rewrites())
        passed = len(report.passes())
        # The search's own stored derivations' lookups, in its context alone (`report.recording`): an ahead
        # planner's concurrent searches (`ahead`) count theirs apart.
        with report.recording() as recorded:
            split = self.searched(candidates, first)
        spills: list[JSON] = [spill_record(miss) for miss in report.misses()[seen:]]
        refused: list[JSON] = [refusal_record(*refusal) for refusal in report.refused_launches()
                               if refusal not in held]
        rewrites: list[JSON] = [rewrite_record(made) for made in report.rewrites()[traced:]]
        # Each program the search traced, its whole algebra pass in seconds (`report.passes`), beside the
        # regions' own: what the pass cost this plan's compiles.
        passes: list[JSON] = list(report.passes()[passed:])
        # Its stored derivations' lookups by outcome (`dew.algebra.records.record_stored`): a miss, an entry
        # that failed to read or a derivation not stored is a cold derivation's seconds this plan's traces
        # paid.
        stored: dict[str, JSON] = {str(outcome): count for outcome, count in recorded.stored.items()}
        self.kernels = {"spills": spills, "refused": refused, "rewrites": rewrites, "passes": passes,
                        "stored": stored}
        if split is None:
            allocators = [device_memory(device) for device in local_devices(self.mesh)]
            raise PlanRefused(self.probes, allocators, candidates, self.unmeasured_lighter(),
                              self.outcomes, self.jump, self.alone
                              ) from (self.refusals[-1] if self.refusals else None)
        return self.found(split), tuple(self.probes)

    def above(self, candidates: Sequence[int], split: int) -> tuple[Probe, ...]:
        """Past the admitted plan at `split`, each rung above it that fits at fewer of `candidates` than every
        plan before it, at the fewest that fit there, compiled: the plans a run's speed is chosen among
        offline (`dew.training.ahead.compile_ahead`'s frontier). A rung at as many microbatches as one below
        it recomputes more for none fewer, which no speed favours, so it is not compiled; a remat rung takes
        the run's own head again (`recompute_more`), so a rung may fit at fewer than the one before it, and
        the search reads the ladder to its end, or until a rung fits at the fewest. Where the ladder's top
        fits, the plan or a rung found (its head policies after it moving `current` on), its sibling that
        offloads the residuals it would recompute (`remat_offloaded`) is compiled at the last top that fit,
        its modules and head policy put back first: as many device bytes, another speed (row 1932). The
        objective is left at the last rung read, the run's to restore."""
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
        if regathered and not admitted.gathered and not decoder_stages.scanned():
            # Where the plan's compile gathers weights again in its backward, the plan keeping each layer's
            # gathered compute weights for it, at its split and rung: another program, its speed and room its
            # compile's to tell (row 14441), listed where its backward is read to gather less, else holding
            # more for no fewer gathers. None where the plan keeps them already, whatever it gathers again (a
            # split vector, which no product names): that sibling is the plan. An unrolled stack's alone: a
            # scanned run's products are the partitioner's, which gather through no kept copy.
            self.at(dataclasses.replace(admitted, gathered=True))
            kept = self.probes[-1].regathered() if self.fits_here(split) else None
            if kept is not None and kept < regathered:
                found.append(self.probes[-1])
        return tuple(found)

    def fitting(self, executable: jax.stages.Compiled | None, candidate: Candidate,
                options: jax.stages.CompilerOptions | None = None
                ) -> tuple[bool, int | None, tuple[int, int, int] | None]:
        """`step_fits` of `executable`, `candidate`'s compiled step or its sampled twin, with the state's
        `unplaced` bytes beside it where the devices hold none of it yet, and the terms it admitted by
        (`admission`), None where its executable states no memory: one XLA stopped past its limit in the
        `options` it compiled under fits nowhere (`step_fits_admitted`)."""
        return step_fits_admitted(executable, self.mesh, self.held(candidate),
                                  candidate.built + (self.unplaced or 0), placed=self.unplaced is None,
                                  options=options)

    def held(self, candidate: Candidate) -> int:
        """The bytes the fit check holds beside `candidate`'s step: its own (`Candidate.held`), and the
        state's `unplaced` bytes where the devices hold none of it yet."""
        return candidate.held + (self.unplaced or 0)

    def lowering(self, split: int) -> Candidate:
        """The step at `split` at the objective's rung and the search's `narrow`, lowered, the launches its
        trace reaches certified aside and the step lowered afresh while it launches a refused config
        (`report.lowered_aside`)."""
        from dew.nn.kernels.templates import report

        with spending() as spent:
            lowered = report.lowered_aside(lambda: self.relowering(split), lambda: self.relowering(split),
                                           lambda candidate: candidate.program)
        return dataclasses.replace(lowered, spent=spent)

    def relowering(self, split: int) -> Candidate:
        """The step at `split` lowered afresh past a kernel that spilled (`Relowered`), its commit in its own
        program where its commit apart did not fit (`whole`)."""
        with stepping_whole() if (split, self.rung()) in self.whole else contextlib.nullcontext():
            return self.lower(split, self.narrow, self.ns_group, self.gathered, self.loop_gathered)

    def after(self, candidates: Sequence[int], index: int) -> int | None:
        """The split `forecast` asks after `candidates[index]` missed."""
        return self.forecast(candidates, index)[0]

    def forecast(self, candidates: Sequence[int], index: int) -> tuple[int | None, bool]:
        """The index into `candidates` of the split asked after the compile of `candidates[index]` at the
        objective's rung missed: the first above it that compile computes fits (`MemoryMiss.fits_at`), the
        latest any process computes so every process asks the same; the next above it where the compile read
        no memory (an executable XLA refused for memory as it compiled, or one whose memory this process
        states none of); the last where none is computed to fit, XLA's compile the judge of the finest before
        the rung is left: the figures take every temporary as scaled by a microbatch's rows, and a split's
        temporaries can fall faster than its rows (`walked`), so they rule no split out; None past the last.
        Every process gathers at every miss, whatever its own compile read, so their rounds stay in step;
        beside it, whether every process's compile computes a split above it as fitting, read in the same
        round."""
        if index + 1 >= len(candidates):
            return None, False
        miss = self.misses.get((self.rung(), candidates[index]))
        above = range(index + 1, len(candidates))
        found = None if miss is None else next((at for at in above if miss.fits_at(candidates[at])), None)
        computed = index + 1 if miss is None else len(candidates) - 1 if found is None else found
        read = self.gather([computed, found is not None])
        return max(each[0] for each in read), all(each[1] for each in read)

    def current(self) -> dict[str, JSON]:
        return rung_record(self.objective, self.xla_defaults, narrow=self.narrow, ns_group=self.ns_group,
                           gathered=self.gathered, loop_gathered=self.loop_gathered)

    def rung(self) -> str:
        return json.dumps(self.current(), sort_keys=True)

    def remat_rung(self) -> str:
        return json.dumps(recompute_record(self.objective), sort_keys=True)

    def compiled_options(self, candidate: Candidate) -> jax.stages.CompilerOptions | None:
        """The options the search compiles `candidate` under: `required` at a rung of XLA's defaults, else the
        step's own (`options`), so a step whose options are its towers' own is that rung's program (`ladder`
        asks none such); the compile point adds the target's own (`compiling.targeted`). On a GPU, each
        compile stops after buffer assignment past the bytes no step fits in (`limited`)."""
        return self.limited(candidate, self.required if self.xla_defaults else self.options(candidate))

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
        """`candidate`, the step at `split` at the objective's rung, compiled under the rung's options where
        it fits the devices, or for the search's first compile the step compiled ahead (`ahead`); the
        candidate its executable compiled from, lowered afresh where a kernel spilled (`compiled_if_it_fits`,
        `Relowered`); and the measure of its fit (`Probe`), the search's state else untouched. A run that
        inspects compiles the candidate's sampled step too (`Candidate.sampled`): at once with the step
        (`compiling.attempts`) until the search has missed, after which only once the step fits; or takes the
        one compiled ahead with the step (`AheadOfTime.sampled`), which must fit as the step must, so a rung
        fits only where both do; it is `sampled` until the next measure."""
        options = self.compiled_options(candidate)
        taken, ahead = self.ahead is not None, self.ahead
        with spending(candidate) as spent:
            began = time.perf_counter()
            early, firsts, relowered = None, [], None
            looked = self.compiled_key(candidate.lowered, options)
            # Taken where every process holds it alone: each holds its own by its own code's bytes, and one
            # compiling while a peer takes its own would wait on XLA's compile as the peer steps on.
            kept = self.executables.get(looked)
            kept = kept if all(self.gather(kept is not None)) else None
            if ahead is not None:
                executable, self.ahead = admitted_or_missed(lambda: ahead.taken(candidate.lowered, options),
                                                            self.refusals), None
            elif candidate.sampled is None and kept is not None:
                executable, taken = kept, True
            else:
                # A run that inspects compiles its sampled step beside the step, at once
                # (`compiling.attempts`), its compile kept only where the step fits, as the step's own is kept
                # first: until the search has missed once, past which most of its compiles miss and the
                # sampled step is lowered and compiled for a step that fits alone (below), where each missed
                # rung lowered, traced and compiled it for nothing (rows 8411, 10960).
                missed = any(not probe.fits for probe in self.probes)
                early = None if candidate.sampled is None or missed else candidate.sampled()
                firsts = compiling.attempts([(candidate.lowered, options)]
                                         + ([] if early is None else [(early, options)]))
                relowered = Relowered(lambda: self.relowering(split))
                executable = compiled_if_it_fits(candidate.lowered, options, self.refusals, relower=relowered,
                                                 first=firsts[0])
                candidate = relowered.candidate(candidate)
            fit, headroom, admitted = self.fitting(executable, candidate, options)
            judged = executable
            # Its lowering's own key, derived again only where a spill relowered it.
            key = looked if relowered is None or relowered.last is None else self.compiled_key(
                candidate.lowered, options)
            if (relowered is not None and executable is not None and (fit or self.provisional)
                    and not limit_exited(executable)):
                # Under the program it compiled: the relowered one past a spill, which a plan after it lowers
                # directly, the spill's refusal held for the process. One that misses on the devices the step
                # runs on is no step's, its device code held for nothing; one XLA stopped at its limit runs
                # nowhere, a provisional search's miss sized alone.
                self.executables.hold(key, executable, code_bytes(executable))
                self.holding.add(key)
            elif kept is not None and executable is kept and not fit and not self.provisional:
                self.executables.pop(key, None)
            self.sampled = None
            if fit and candidate.sampled is not None:
                if ahead is not None and ahead.sampled is not None:
                    # The sampled step compiled ahead with the step, lowered as its compile lowered it
                    # (`handed`), which its target compiles none of.
                    with handed(ahead):
                        sampled = candidate.sampled()
                    sampled_ahead = ahead.sampled
                    loaded = admitted_or_missed(
                        lambda: sampled_ahead.taken(sampled, jax.devices(), options), self.refusals)
                    self.sampled = None if loaded is None else SampledStep(sampled, loaded)
                else:
                    # The one compiled beside the step's, but where the step was lowered afresh past a spill,
                    # which its sampled step is then too, as one lowered after the step's compile would be.
                    beside = early if relowered is not None and relowered.last is None else None
                    lowered = [candidate.sampled() if beside is None else beside]

                    def resampled() -> jax.stages.Lowered:
                        """The sampled step lowered afresh, its launches derived past a spilled one's
                        config."""
                        again = self.relowering(split).sampled
                        assert again is not None
                        lowered.append(again())
                        return lowered[-1]
                    compiled = compiled_if_it_fits(lowered[0], options, self.refusals, relower=resampled,
                                                   first=None if beside is None else firsts[1])
                    self.sampled = (None if compiled is None
                                    else SampledStep(lowered[-1], compiled))
                # Admitted by the plan whichever compiled it, ahead or here (training.md: the sampled step is
                # admitted by the same memory plan).
                judged = None if self.sampled is None else self.sampled.executable
                fit, headroom, admitted = self.fitting(judged, candidate, options)
            self.commit, commit_room = None, None
            if fit and candidate.commit is not None:
                # The commit of the window its microbatches pool apart, compiled under the step's options and
                # admitted by the same memory plan: the run holds it beside the step and calls it once a step,
                # over the step's state, its window full and its optimizer's temporaries its own.
                committing = candidate.commit()
                compiled = compiled_if_it_fits(committing, options, self.refusals,
                                               relower=functools.partial(self._recommitted, split))
                committed, commit_room, _ = self.fitting(compiled, candidate, options)
                if compiled is None or not committed:
                    # Where its commit apart does not fit beside the state as the devices hold it now, the
                    # step commits in its own program, measured as any other (`stepping_whole`): its fit, its
                    # forecast and a later placement's or rung's search read that program's need, never the
                    # commit's alone (row 15740).
                    self.whole.add((split, self.rung()))
                    return self.measured(split, self.lowering(split))
                self.commit = CommitStep(committing, compiled)
        seconds = time.perf_counter() - began
        # Its memory the executable's whose fit it states, the sampled step's where it stood for the step: one
        # measurement its refusal, its diagnostics and its splits' forecast all read.
        probe = Probe.read(split, candidate, self.current(), fit, headroom, judged, self.held(candidate),
                           gathers=self.gathers(executable))
        probe = dataclasses.replace(probe, ahead=taken, compile_seconds=seconds, spent=spent,
                                    admitted=admitted, commit=commit_room)
        return options, candidate, executable, probe, judged

    def _recommitted(self, split: int) -> jax.stages.Lowered:
        """The commit lowered afresh past a kernel that spilled (`Relowered`), its step's beside it."""
        again = self.relowering(split).commit
        assert again is not None
        return again()

    def fits_here(self, split: int) -> bool:
        if self.ruled_out(split):
            # Its arguments alone are past the devices' room at every rung: no compile asks it again.
            return False
        key = (split, self.rung())
        if key not in self.lowered:
            # A step compiled ahead, its first compile, is lowered as its own compile lowered it (`handed`):
            # within its refusals, for its GPU; every other compile within this process's, for this GPU.
            with handed(self.ahead):
                self.lowered[key] = self.lowering(split)
        refused = len(self.refusals)
        self.chosen, candidate, executable, probe, judged = self.measured(split, self.lowered[key])
        self.lowered[key] = candidate
        fit, headroom = probe.fits, probe.headroom
        self.probes.append(probe)
        # Each candidate's verdict as it is reached, its refusal this compile's own where it raised one: a
        # miss, which costs the start another compile, said as a warning with the evidence it was refused on.
        _log.log(logging.INFO if fit else logging.WARNING, SEARCHED, self.rung(), split, probe.rows,
                 probe.compile_seconds,
                 Verdict.judged(probe, judged, self.refusals[-1] if len(self.refusals) > refused else None))
        if not fit and headroom is not None and probe.temp is not None:
            # The live set of the executable its probe's memory is (`measured`'s `judged`), as its shortfall
            # (row 11833: the step's own, beside its sampled twin's miss). The start's whole schedule read
            # beside, which its jump prices (`jumped`), and its jump's, which prices the places past it where
            # it misses; no later miss's.
            live = None if judged is None else LiveSet.of(
                judged, batch_rows(candidate), profiled=not self.asked or self.rung_now() == self.jumping)
            # Its temporaries a microbatch's rows scale, as its live set states them, those it states no
            # provenance of among them (the most a split can free of them); every one where it states none.
            scaled = probe.temp if live is None else live.scaled + live.unknown
            self.misses[(self.rung(), split)] = MemoryMiss(split, scaled, -headroom, self.factor)
            if live is not None:
                self.live[(self.rung(), split)] = live
        if fit:
            assert executable is not None
            self.fits_at[self.rung()] = (split, (candidate, executable, self.chosen), self.sampled,
                                         self.commit)
            return True
        self.held_alone(split, candidate)
        if self.resumed is not None:
            _log.warning("the step does not fit the devices at the rung its checkpoint trained on (%s); from "
                         "here the resumed run computes otherwise than the run it continues", self.resumed)
            self.resumed = None
        return False

    def held_alone(self, split: int, candidate: Candidate) -> None:
        """Rule out `split`, a compile of which missed, where some process's devices cannot hold its arguments
        alone (`alone`): the bytes its prepared state places on a device (`placed_bytes` of the state's own
        placed leaves: its trees and the update window this split keeps, no narrow copy, which a rung may
        drop, and no batch), past that device's allocator limit (`bytes_limit`), what it can give a step
        whatever else it holds now: buffers a start frees as it places its state (`Start.freed`) and every
        other reading of the devices aside, so a search before the state is placed rules out only what no
        later reading can fit. No remat or parting of its stacks frees an argument, so no rung fits at that
        split, and, read over at the whole batch, at no split (row 15669). Another split holds other
        arguments, an objective's microbatch records among them, so each is ruled out by its own. Every
        process reads every miss, so each rules out the same splits."""
        over = None
        devices = local_devices(self.mesh)
        limits = [(device, limit) for device in devices
                  if (limit := device_memory(device).get("bytes_limit")) is not None]
        if devices and len(limits) == len(devices):
            state = apart(dataclasses.replace(candidate.prepared, compute=None))
            over = max(placed_bytes(state, device=device, memory="device") - limit
                       for device, limit in limits)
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

    def rung_now(self) -> Rung:
        """Where on the ladder the objective and the search stand (`Rung`)."""
        return Rung.of(self.objective, self.xla_defaults, self.narrow, self.ns_group, self.gathered,
                       self.loop_gathered)

    def at(self, rung: Rung) -> None:
        """Put the objective and the search at `rung`."""
        rung.put(self.objective)
        self.xla_defaults, self.narrow, self.ns_group, self.gathered = (rung.xla_defaults, rung.narrow,
                                                                         rung.ns_group, rung.gathered)
        self.loop_gathered = rung.loop_gathered

    def own_defaults(self) -> tuple[bool, ...]:
        """Whether each place of the ladder is asked under the step's options alone, or under XLA's defaults
        too where those are another program (`compiled_options`): the step's own options as its program reads
        them, the compile's stop past the limit no option of the program's (`limited`), are XLA's defaults or
        not."""
        return (False, True) if unlimited(self.chosen) != self.required else (False,)

    def ladder(self, start: Rung, narrow: bool, ns_group: int | None, *, remat_set: bool,
               defaults: tuple[bool, ...]) -> list[list[Rung]]:
        """The rungs above `start`, where the search began, by remat rung, least recomputation first: the
        places the one climb visits from `start` (`recompute_more`: at each remat rung its head's rungs, then
        the next remat rung with its head back at the run's tile), each under the step's options and then
        under XLA's defaults where those are another program (`compiled_options`: the Triton GEMM fusions they
        keep can take fewer temporaries, sm89), each reading the narrow copies where `narrow` and joining its
        Newton-Schulz stacks `ns_group` at a time. A run that states its remat has its head's rungs alone
        (docs/design/training.md, every choice can be overridden). The rungs at `start`'s remat and head are
        left out, asked already; the objective is read from `start` and left there, wherever the search stood
        before. `remat_set` states whether the run set its remat (`remat_stated`) and `defaults` the options
        each place is asked under (`own_defaults`): the search's own, or another run's state's where a caller
        reads the ladder for it (`below`)."""
        self.at(start)
        places = [Rung.of(self.objective, xla_defaults=False, narrow=narrow, ns_group=ns_group)]
        while recompute_more(self.objective, self.base) and not self.past_selective():
            place = Rung.of(self.objective, xla_defaults=False, narrow=narrow, ns_group=ns_group)
            if remat_set and place.modules != start.modules:
                break
            places.append(place)
        ladder: list[list[Rung]] = []
        for place in places:
            if not ladder or ladder[-1][0].modules != place.modules:
                ladder.append([])
            ladder[-1].extend(dataclasses.replace(place, xla_defaults=on) for on in defaults)
        self.at(start)
        own = (start.modules, start.tile, start.fused, start.xla_defaults)
        ladder = [[rung for rung in rungs if (rung.modules, rung.tile, rung.fused, rung.xla_defaults) != own]
                  for rungs in ladder]
        return [rungs for rungs in ladder if rungs]

    def searched(self, candidates: Sequence[int], first: int) -> int | None:
        """The split the step fits at, the objective and the search left at its rung (`FitSearch`), or None
        where no rung fits: the rung it stands on first, from `candidates[first]` (`walked`, `after`); the
        place the start's schedule reads as fitting second (`jumped`), before the start's finer splits where
        its first miss computes no split that fits (`start_walked`), else past them; then each remat rung at
        the run's own head and options, least recomputation first (`recomputing`), the rung every process's
        miss reads as dropping what it was short of first (`by_shortfall`), so a tight start whose miss reads
        it right fits in two compiles, `climbed` going on past a miss; then the rest of the ladder in its
        order, from the start's rung without its narrow copies (`freed`) to every rung's head tiles and XLA's
        defaults, until one fits. A rung that misses with its updates' Newton-Schulz stacks joined is asked
        again parted as `Parting` orders it (rows 5669, 5889). No rung is asked twice; every process asks the
        same."""
        start = self.rung_now()
        split, resumed = self.start_walked(candidates, first)
        if split is None and start.loop_gathered:
            start, (split, resumed) = self.sharded(start), self.start_walked(candidates, first)
        # The rungs walked already: none is asked again; and each as its record names it (a start missed read
        # gathered no place the climb reads, its name the sharded one's).
        self.asked = [start]
        if split is not None:
            return self.gathered_beside(start, split)
        named = [self.rung()]
        try:
            if self.ruled_out(1):
                raise _NoneFits
            split = self.climbed(candidates, start, resumed, named)
        except _NoneFits:
            # The whole batch's arguments alone past the devices' room (`ruled_out`): no rung or split fits,
            # and the search ends, every rung it asked recorded.
            self.said(named)
            return None
        # The rung the climb fit at asks its looped block read gathered beside it as the start's does: a 9B
        # looped decoder that fit at a remat rung with 29 GiB to spare gathered its core's weights again on
        # every pass of every microbatch (25.5% of its kernels' time in collectives).
        return None if split is None else self.gathered_beside(self.rung_now(), split)

    def climbed(self, candidates: Sequence[int], start: Rung, resumed: tuple[int, int] | None,
                named: list[str]) -> int | None:
        """`searched`'s climb past its start's walk, which missed (`start_walked`: where it stopped,
        `resumed`), each rung it asks named in `named` as its record names it; `_NoneFits` where the whole
        batch's arguments alone are read past the devices' room as it climbs (`ruled_out`)."""
        after = functools.partial(self.after, candidates)

        def ask(rung: Rung, said: str, first: int = 0) -> int | None:
            # From `candidates[first]`, a split its pricing read, past a fit down to the batch whole; the
            # search ended where the whole batch's arguments alone were read past the devices' room.
            if self.ruled_out(1):
                raise _NoneFits
            self.asked.append(rung)
            self.at(rung)
            named.append(self.rung())
            _log.warning(said, json.dumps(self.current(), sort_keys=True))
            return self.kept_walked(candidates, first, rung, after)

        narrow, group = self.narrow, self.ns_group
        # What its joined Newton-Schulz stacks hold by count, every process's the same (0: it joins none, or
        # its run states their group): what orders each rung's parted variant (`Parting`).
        parting = self.parting = Parting(self.stacks_count() if group is None else 0, self.gather)

        def parted(rung: Rung) -> int | None:
            # `rung`, asked joined and missed, asked parted at once where its last attempt's miss leaves it
            # so; a miss of it measures what parting freed against the joined rung's at the same split
            # (`Parting.measured`), none where either measured nothing there.
            at = named[self.asked.index(rung)]
            short, updating = self.missed_with_update(at)
            variant = parting.after(rung, short, updating)
            if variant is None or variant in self.asked:
                return None
            # Said with what it was asked on: the miss, what parting frees by count (or as a parted rung
            # measured it) and what the miss's peak held of the update's own values.
            split = ask(variant, f"the step does not fit the devices with its Newton-Schulz stacks joined, "
                        f"short by {gib(short)}, within the {gib(parting.estimate)} they hold and the "
                        f"{gib(updating)} its miss's peak holds of the update; compiling it again joining "
                        "one at a time (%s)")
            if split is None and (last := self.last_shortfall(named[-1])) is not None:
                parting.measured(self.shortfall_at(at, last[0]), last[1])
            return split

        # The place the start's whole schedule reads as fitting, at the split it read, asked second (the
        # fitting place in the second compile), before the start's stacks parted by their count alone; the
        # climb on past it where it misses, its splits left untried asked at the search's end (`untried`), and
        # the start's finer splits its first miss left.
        split, jumped = self.jumps(start, narrow, group, candidates, named, ask, parted)
        if split is not None:
            self.said(named)
            return split
        if resumed is not None:
            # On from where the start's walk stopped: its next split, down past a fit to the one after its
            # miss, as its walk would have gone on.
            self.at(start)
            if (split := walked(candidates, resumed[0], self.fits_here, after,
                                coarsest=resumed[1] + 1)) is not None:
                self.said(named)
                return split
        missed = self.short(named[0])
        if (split := parted(start)) is not None:
            self.said(named)
            return split
        ordered, read = self.by_shortfall(self.recomputing(start, narrow, group), missed)
        for rung in ordered:
            if rung in self.asked:
                continue
            split = ask(rung, "the step does not fit the devices; compiling it again recomputing more at %s")
            if split is None and rung == read and missed is not None and (said := _stated(rung)) is not None:
                self.moved(named[-1], None, missed[1].frees(said.drops), missed[0])
            if split is None:
                split = parted(rung)
            if split is not None:
                self.said(named)
                return split
        if narrow and any(candidate.copies for candidate in self.lowered.values()):
            split, narrow = self.without_copies(start, named, ask, parted)
            if split is not None:
                self.said(named)
                return split
        rungs = [rung for places in self.ladder(start, narrow, group, remat_set=self.remat_set,
                                                defaults=self.own_defaults()) for rung in places]
        if (split := self.past_copies(rungs, start, named, ask, parted)) is not None:
            self.said(named)
            return split
        # Every rung asked joined missed: each parted variant a miss past the stacks' count, or parting
        # measured futile, deferred, in the climb's order, before the search gives up (the count and the
        # measure order, and rule none out: a refusal before the state is placed needs each measured,
        # `unmeasured_lighter`).
        for variant in parting.deferred:
            if variant in self.asked:
                continue
            split = ask(variant, "no rung fits the devices with its Newton-Schulz stacks joined; compiling "
                        "one again joining them one at a time (%s)")
            if split is not None:
                self.said(named)
                return split
        split = self.untried(candidates, jumped, self.fits_here)
        self.said(named)
        return split

    def jumps(self, start: Rung, narrow: bool, group: int | None, candidates: Sequence[int], named: list[str],
              ask: Callable[[Rung, str, int], int | None], parted: Callable[[Rung], int | None]
              ) -> tuple[int | None, list[Rung]]:
        """The split the place `start`'s schedule reads as fitting fits at (`jumped`, `asked_jump`), asked
        joined and then parted (`parted`), and where it misses, the next place past it that its own schedule
        reads as fitting, once; with the places asked, the objective left at `start` where both missed. Its
        compile states the schedule the start's priced, with what it moved, against what it fell short by
        (#5015)."""
        jumped: list[Rung] = []
        jump = self.jumped(start, narrow, group, candidates, named[0])
        if jump is None:
            return None, jumped
        if (split := self.asked_jump(jump, candidates, named, ask) or parted(jump.rung)) is not None:
            return split, jumped
        jumped.append(jump.rung)
        again = self.jumped(jump.rung, narrow, group, candidates, named[self.asked.index(jump.rung)])
        self.at(start)
        if again is None:
            return None, jumped
        if (split := self.asked_jump(again, candidates, named, ask) or parted(again.rung)) is not None:
            return split, jumped
        jumped.append(again.rung)
        return None, jumped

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

    def asked_jump(self, jump: Jump, candidates: Sequence[int], named: list[str],
                   ask: Callable[[Rung, str, int], int | None]) -> int | None:
        """The split `jump`'s place fits at, asked from the split it was read at (`ask`, `named` naming each
        rung asked), None where it fits at none; where its own split misses, what its assumption moved,
        recorded beside it (`moved`, `jump`'s `missed_by`), whatever compile follows."""
        self.jumping = jump.rung
        split = ask(jump.rung, "the step does not fit the devices; compiling it again at the place its "
                    "schedule reads as fitting, %s", jump.first)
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
        `candidate` marks values by (`keeping.named_saves`, `ratio` of its rows at the place's) that the place
        recomputes, chosen within `room` (`keeping.chosen`), those every process keeps (`gather`, which every
        process calls), sorted, each process's bytes its own. Empty where the place saves by no list; with no
        room, its step's names unread, an empty offer still gathered (row 15919)."""
        kept = keeping.saved(place.modules)
        named = ({} if kept is None or candidate is None or candidate.traced is None or room <= 0
                 else keeping.named_saves(candidate.traced, candidate.share, ratio))
        taken = keeping.chosen([(name, held, made) for name, (held, made) in named.items()
                                if name not in (kept or ())], room)
        common = set.intersection(*(set(each) for each in self.gather([name for name, _ in taken])))
        return sorted((name, held) for name, held in taken if name in common)

    def kept_walked(self, candidates: Sequence[int], first: int, place: Rung,
                    after: Callable[[int], int | None]) -> int | None:
        """`walked` over `place` (`kept_walk`), the search then put back at the rung its split fitted at: a
        coarser split's probe past that fit, which missed, leaves another installed (the bare base past a kept
        fit), where the plan the walk found was not (`found`'s `fits_at`; row 15914)."""
        won: dict[int, Rung] = {}
        split = walked(candidates, first, self.kept_walk(place, won), after, coarsest=0)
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
                room = 0 if miss is None else miss.room_at(split) // self.factor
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

    def gathered_copy(self, candidate: Candidate, profile: LiveProfile | None = None, aliased: bool = False
                      ) -> int | None:
        """The bytes a device of this process holds more where the step reads its looped decoder's block
        gathered once (`planned_gathering`: one reduce-scatter of its gradient a layer where each pass reduced
        its own, row 15418): each parameter of the decoder as the step runs it (`Objective.looped`) that its
        passes read gathered (`LoopGathering.gathered_reads`), held whole over FSDP and the axes the layout
        may split the step's tokens over (`token_axes`, at most) as its placement holds it over every other
        axis, in the dtype the step reads (its narrow copy's where it holds one), and the gradient's partial
        sum of each one its passes sum (`LoopGathering.summed_reads`) in its own dtype, past the shard each
        holds: added to `profile`, a sharded compile's schedule as XLA's buffer assignment states it, on the
        loop's own span (`_held_in_loop`), what its peak rises by, less what each pass gathers and reduces
        apart where `aliased` (a bound below it, for an ask its own compile measures; above it where none, for
        a jump a mispriced gathered read misses); their bytes whole where it states none.
        None where the search may not read it gathered: the run states its gathering, the state holds stacked
        runs (`staged`), the decoder loops no one block twice or more, or its passes may not gather
        (`looping.gatherable`)."""
        from dew.nn.backbones.looping import gatherable, gathered_axes

        prepared = candidate.prepared
        looped = None if self.loop_gathered or self.staged else self.objective.looped(prepared.variables)
        if looped is None:
            return None
        decoder, variables = looped
        # Read off the stated loop and the store's layout, the decoder unbound: a store an adapter wraps holds
        # its base apart (frozen), which only the adapted step's view binds.
        if (decoder.loop_gathered() is not False or not isinstance(decoder, Looped) or decoder.loop is None
                or decoder.loop.steps < 2
                or not gatherable(decoder.loop, variables, decoder.gathered_span(),
                                  self.mesh.shape.get(FSDP_AXIS, 1))):
            return None
        read = None if prepared.compute is None else self.objective.looped(prepared.compute)
        reads = {} if read is None else read[1].get("params", {})
        dropped = gathered_axes(tuple(axis for axis in self.token_axes if self.mesh.shape.get(axis, 1) > 1))
        copied = summed = 0
        gathered: set[tuple[int, ...]] = set()
        # The trained parameters and the frozen ones an adapter's store holds apart (its base), which its view
        # thaws into the parameters the passes read and gather alike (`dew.batch.thaw`): each gathered copy
        # counted once, a gradient's partial sum only for what trains (row 15766).
        leaves = [(path, leaf, trained) for collection, trained in (("params", True), (FROZEN, False))
                  for path, leaf in jax.tree_util.tree_leaves_with_path(variables.get(collection, {}))]
        for path, leaf, trained in leaves:
            keys = tuple(str(key.key) for key in path if isinstance(key, jax.tree_util.DictKey))
            if not decoder.gathered_reads(keys):
                continue
            spec = leaf.sharding.spec if isinstance(leaf.sharding, NamedSharding) else P()
            sharded, held = [], []
            for size, entry in itertools.zip_longest(leaf.shape, spec):
                axes = () if entry is None else (entry,) if isinstance(entry, str) else tuple(entry)
                sharded.append(size // math.prod(self.mesh.shape[axis] for axis in axes))
                held.append(size // math.prod(self.mesh.shape[axis] for axis in axes if axis not in dropped))
            shard, whole = math.prod(sharded), math.prod(held)
            gathered.add(_extent(held))
            copy = at_path(reads, keys)
            extra = whole - shard
            source = copy if isinstance(copy, jax.Array | jax.ShapeDtypeStruct) else leaf
            copied += extra * source.dtype.itemsize
            summed += extra * leaf.dtype.itemsize if trained and decoder.summed_reads(keys, leaf.ndim) else 0
        if not copied + summed:
            return None
        return copied + summed if profile is None else _held_in_loop(
            profile, decoder.gathered_span(), copied, summed, frozenset(gathered) if aliased else frozenset())

    def sharded(self, start: Rung) -> Rung:
        """`start`, a rung its plan read gathered (a checkpoint's, a saved plan's) that misses here, with its
        block read where it lies, the search put at it to ask it from its first split before any lighter
        place: the gathered copy a choice of room its plan made where it held more (row 15418)."""
        place = dataclasses.replace(start, loop_gathered=False)
        self.at(place)
        return place

    def gathered_beside(self, start: Rung, split: int) -> int:
        """`split`, where `start`, the rung the search fit at (its start's at its one compile, or the one its
        climb reached), fits there at its last compile: its looped block read gathered (`gathered_copy`) asked
        beside it, one compile more, where every process's headroom holds the copy, and taken where it fits;
        `start`'s own, compiled, where it misses or is not asked (row 15418). A start that is a checkpoint's
        rung asks none: its run trained so; nor a rung read gathered already, or asked."""
        fitted = self.probes[-1]
        gathered = dataclasses.replace(start, loop_gathered=True)
        if (not fitted.fits or fitted.split != split or self.resumed is not None or start.loop_gathered
                or gathered in self.asked):
            return split
        candidate, executable, _ = self.fits_at[self.rung()][1]
        live = LiveSet.of(executable, batch_rows(candidate), profiled=True)
        copy = self.gathered_copy(candidate, None if live is None else live.profile, aliased=True)
        # Each process's own headroom against its own copy, the copy and partial sum the step's temporaries,
        # which its allocator holds `factor` times; asked where every process holds it.
        holds = copy is not None and fitted.headroom is not None and fitted.headroom >= copy * self.factor
        if not all(self.gather(holds)):
            return split
        self.at(gathered)
        self.asked.append(gathered)
        _log.info("the step fits with %.2f GiB to spare; compiling it again reading its looped block "
                  "gathered, %.2f GiB more", (fitted.headroom or 0) / 2 ** 30, (copy or 0) / 2 ** 30)
        if not self.fits_here(split):
            self.at(start)
        return split

    def start_walked(self, candidates: Sequence[int], first: int
                     ) -> tuple[int | None, tuple[int, int] | None]:
        """The split the start's rung fits at from `candidates[first]` (`walked`, `after`), or None and where
        its walk goes on. The policy: split first, no recomputation before remat. A finer split of the start's
        rung recomputes nothing (a remat rung pays about a third of a forward again), so where every process's
        miss computes a split above it as fitting (`MemoryMiss.fits_at`), that split is the next compile,
        itself a predicted fit; at its first miss that some process computes none so, the walk stops there for
        the place the start's schedule reads as fitting (`jumped`: its remat, tile and copies priced jointly),
        its next split (`after`'s) left to ask past that place's miss, with the index that missed; None where
        it walked every split it reaches."""
        resumed: list[tuple[int, int]] = []

        def after(index: int) -> int | None:
            following, predicted = self.forecast(candidates, index)
            if following is not None and not resumed and not predicted:
                resumed.append((following, index))
                return None
            return following

        return walked(candidates, first, self.fits_here, after), next(iter(resumed), None)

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

    def without_copies(self, start: Rung, named: list[str], ask: Callable[[Rung, str], int | None],
                       parted: Callable[[Rung], int | None]) -> tuple[int | None, bool]:
        """The split the start's rung fits at without its narrow copies, two bytes a parameter held all run
        for 1-2% of a step, where no recomputation fits with them, and whether the climb past it reads them:
        asked once (the jump may have asked it already, `jumped`'s copy-only release), then parted (`parted`);
        `named` names each rung asked (`asked`), `ask` asks one."""
        dropped = dataclasses.replace(start, narrow=False)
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
                    parted: Callable[[Rung], int | None]) -> int | None:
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

    @staticmethod
    def placed(start: Rung, rungs: Sequence[Rung], copies: bool = True) -> list[Rung]:
        """The places past `start` in the order a search reads them, the jump's (`jumped`) and the frontier's
        (`below`) alike: the start's copy-only release where it reads narrow copies, then each of `rungs` and,
        where it reads them, its form without them, so a frontier reads a copy-free plan as its own. Where the
        step reads no copies (`copies`, `FitSearch.copies`), a rung and its copy-free form lower one program:
        each is read once, as it stands, and no release of copies none holds (row 14129)."""
        if not copies:
            return list(rungs)
        return [*([dataclasses.replace(start, narrow=False)] if start.narrow else []),
                *(place for rung in rungs for place in
                  ((rung, dataclasses.replace(rung, narrow=False)) if rung.narrow else (rung,)))]

    def below(self, candidates: Sequence[int], origin: Rung, plan: Rung) -> tuple[Probe, ...]:
        """Each rung the ladder reads before the plan's from `origin`, the rung the run was configured at,
        cheapest first, that no search asked (`asked`; a plan taken from its record asked none), at the
        coarsest of `candidates` it fits at, compiled: the copies' drop at `origin`'s rung, then each rung the
        one climb visits (`ladder`) before the plan's, a head's tile or XLA's defaults at less recomputation,
        which a run settled recomputing in its fewest compiles (`searched`) leaves for a plan made offline to
        tell (`dew.training.ahead.compile_ahead`'s frontier). `plan` is the admitted rung, whatever the
        frontier above it asked since (`above`). Every rung's twin under XLA's defaults is read, whichever
        split's options it differs from (`step_options` reads a microbatch's size): where it is the step's own
        program at its split, its entry states the same figures as the own one's. None where the plan is no
        rung of that climb (the run's own, or one past a release the climb does not read). Where the step
        joins Newton-Schulz stacks its run states no group for, each place is read joined and then with them
        parted (`Parting`), the configured rung's own parted step among them, as the search may settle joined
        above a parted step that fits (row 12463). The objective is left at the last rung read, the run's to
        restore."""
        self.at(origin)
        # The climb as the configured run reads it: one that set its own remat climbs its head alone, whatever
        # remat a record then moved it to (`stated_remat`, the configured run's where its compiler states it).
        explicit = remat_stated(self.objective) if self.stated_remat is None else self.stated_remat
        # Every process reads the same places: the count gathered, as the search gathers it.
        groups = (None, 1) if origin.ns_group is None and self.stacks_count() else (plan.ns_group,)
        start = dataclasses.replace(origin, ns_group=groups[0])
        ladder = self.ladder(start, start.narrow, start.ns_group, remat_set=explicit, defaults=(False, True))
        places = self.placed(start, [rung for places in ladder for rung in places])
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
        measured = {json.dumps(probe.rung, sort_keys=True) for probe in self.probes}
        copies = any(candidate.copies for candidate in self.lowered.values())
        parts = self.parting is not None and (self.parting.estimate > 0 or self.parting.futile)
        for probe in self.probes:
            lighter = [*([{**probe.rung, "narrow": False}] if copies and probe.rung.get("narrow") else []),
                       *([{**probe.rung, "ns_group": 1}] if parts and probe.rung.get("ns_group") is None
                         else [])]
            if any(json.dumps(rung, sort_keys=True) not in measured for rung in lighter):
                return True
        return False

    def stacks_held(self) -> int:
        """What the Newton-Schulz stacks the step's updates join hold by count (`Candidate.joined`), the most
        of any step this search lowered; 0 where they join none."""
        return max((candidate.joined for candidate in self.lowered.values()), default=0)

    def stacks_count(self) -> int:
        """`stacks_held` as every process reads it, the largest any holds (`gather`): a trace JAX's cache
        answered notes none on its process, so a process's own count is no verdict every process shares, and
        whether a rung's parted step is asked is one (`Parting`, `below`)."""
        return max(self.gather(self.stacks_held()))

    def last_shortfall(self, rung: str) -> tuple[int, int | None] | None:
        """The split of the last attempt the search made at `rung` and what it fell short by there
        (`MemoryMiss.shortfall`, in bytes), None for a miss that measured nothing (an allocation refusal with
        no figure); None where it attempted none there."""
        split = next((probe.split for probe in reversed(self.probes)
                      if json.dumps(probe.rung, sort_keys=True) == rung), None)
        return None if split is None else (split, self.shortfall_at(rung, split))

    def missed_with_update(self, rung: str) -> tuple[int | None, int | None]:
        """The last miss `rung` measured (`last_shortfall`), and what its miss's peak held of the update's own
        values (`LiveSet.updating`), each None where it measured none: what a rung's parting is read against
        (`Parting.after`)."""
        joined = self.last_shortfall(rung)
        if joined is None:
            return None, None
        live = self.live.get((rung, joined[0]))
        # Both a device's bytes: the miss is read per device already (`shortfall_at`), as a live set is.
        # Parting frees temporaries alone, at most what the miss held of them: a miss its arguments made, a
        # compile XLA stopped holding none, is none of parting's (row 15669).
        temporaries = next(probe.temp for probe in reversed(self.probes)
                           if json.dumps(probe.rung, sort_keys=True) == rung and probe.split == joined[0])
        held = None if live is None else live.updating()
        if temporaries is not None:
            held = temporaries if held is None else min(held, temporaries)
        return joined[1], held

    def shortfall_at(self, rung: str, split: int) -> int | None:
        """What the search fell short by at `rung` at `split`, None where it measured no miss there."""
        miss = self.misses.get((rung, split))
        return None if miss is None else miss.shortfall // self.factor

    def least_short(self, rung: str) -> int | None:
        """The least the search fell short by at `rung` (`MemoryMiss.shortfall`, in bytes) at any split, None
        where it measured no miss there."""
        missed = [miss.shortfall // self.factor for (at, _), miss in self.misses.items() if at == rung]
        return min(missed, default=None)

    def short(self, rung: str) -> tuple[int, LiveSet] | None:
        """The least the search fell short by at `rung` (`MemoryMiss.shortfall`, in bytes) among its misses
        whose live set its backend stated, with that live set; None where none stated one."""
        found = [(miss.shortfall // self.factor, self.live[key]) for key, miss in self.misses.items()
                 if key[0] == rung and key in self.live]
        return min(found, key=lambda pair: pair[0]) if found else None

    def jumped(self, start: Rung, narrow: bool, ns_group: int | None, candidates: Sequence[int],
               begun: str) -> Jump | None:
        """The first place of the ladder past `start`, and the split, that every process reads as fitting off
        the start's whole schedules: each split the start (named `begun`) missed at whose compile states its
        schedule (`LiveSet.profile`, read for the start's misses alone: `fits_here`) prices each place at that
        split and each finer one (`priced`), the place fitting at a split where what it frees covers what the
        start fell short by at the profile's. The places are the start's copy-only release, then the ladder's
        (`ladder`, its speed order: least recomputation first, each place reading the narrow copies `narrow`
        keeps before it drops them). Every process states each place and split it reads as fitting (`gather`),
        and the jump is the first, by the places' order then the coarsest split, that every one reads so: one
        process can read a place as fitting that another does not (a tiled head at one, a later remat's whole
        head at another). None where some process prices none, none is common, or the common one was asked;
        why is recorded (`jump`). Its compile is the judge (XLA schedules each place anew and recomputes what
        it drops), the climb going on past a miss."""
        # A jump asked before this one that missed: its place, quote and miss kept, whatever this one reads,
        # so a second jump that reads no place keeps the first's miss.
        missed = {"missed": self.jump} if self.jump is not None and self.jump.get("jumped") else {}
        ladder = self.ladder(start, narrow, ns_group, remat_set=self.remat_set, defaults=self.own_defaults())
        # Each place once where the step reads no copies (`placed`, row 14129).
        places = self.placed(start, [rung for places in ladder for rung in places], self.copies)
        profiles = {split: live.profile for (rung, split), live in self.live.items()
                    if rung == begun and live.profile is not None}
        # Each place and split read as fitting, by the quote that clears its shortfall most: what it frees,
        # the split the start missed at whose profile priced it, and what the start was short by there.
        quotes: dict[tuple[int, int], tuple[int, int, int]] = {}
        # A tile priced by the product the head takes at the split it is priced for, as that split's step
        # traced (trains 1580 and 1582: one product kept for the search, then the profile's own split's,
        # priced a finer split's tile by another's); none where that split's trace states none.
        tiled_at = {finer: self.tiled(self.lowered.get((finer, begun))) for finer in candidates}
        for split, profile in profiles.items():
            short = self.shortfall_at(begun, split)
            candidate = self.lowered.get((split, begun))
            # The copies' bank is no temporary, which the shortfall's units scale (`MemoryMiss.shortfall`).
            bank = (0 if candidate is None or candidate.prepared.compute is None
                    else placed_bytes(candidate.prepared.compute) // self.factor)
            # Each split as fine as the profile's or finer, by the whole times as many microbatches. None its
            # arguments alone rule out (`ruled_out`).
            finer = [(index, finer // split) for index, finer in enumerate(candidates)
                     if finer >= split and finer % split == 0 and not self.ruled_out(finer)]
            for at, place in enumerate(places):
                for index, ratio in finer:
                    frees = priced(place, start, profile, bank, tiled_at[candidates[index]], ratio)
                    held = quotes.get((at, index))
                    if (short is not None and frees is not None and frees >= short
                            and (held is None or frees - short > held[0] - held[2])):
                        quotes[(at, index)] = (frees, split, short)
        # Each place and split read as fitting with what its quote clears the shortfall by.
        fitting = sorted([at, index, frees - short] for (at, index), (frees, _, short) in quotes.items())
        read = self.gather(fitting if profiles else None)
        if any(verdict is None for verdict in read):
            self.jump = {"jumped": False, "why": "a process's start states no schedule", **missed}
            _log.warning("the start's schedule prices no place for its next compile: %s", self.jump["why"])
            return None
        common = sorted(set.intersection(*({(at, index) for at, index, _ in verdict} for verdict in read)))
        if not common:
            self.jump = {"jumped": False, "why": "no place every process reads as fitting", **missed}
            _log.warning("the start's schedule prices no place for its next compile: %s", self.jump["why"])
            return None
        if start.tile is None:
            # A head's route the run left to the search: among the places of one recomputation (the same
            # remat, split, copies, options and Newton-Schulz group), the one whose quote clears the shortfall
            # by most on the process that reads it least first, no compile having told their speeds apart, as
            # a tile that clears it barely may miss on XLA's heap where one that clears it widely fits.
            # Classes stay in the ladder's order.
            least = {pair: min(clear for verdict in read for *read_at, clear in verdict
                               if tuple(read_at) == pair) for pair in common}
            # Each class numbered in the order its first place stands, told apart by equality: a module's
            # configuration may hold lists, as a checkpoint's config gives a decoder's layer kinds, which no
            # hash holds.
            classes: list[tuple] = []
            numbered: dict[tuple[int, int], int] = {}
            for pair in common:
                place = places[pair[0]]
                stated = (place.modules, place.narrow, place.xla_defaults, place.ns_group, pair[1])
                if stated not in classes:
                    classes.append(stated)
                numbered[pair] = classes.index(stated)
            common = sorted(common, key=lambda pair: (numbered[pair], -least[pair]))
        # The first place every process reads as fitting that no compile asked, a jump's miss among them.
        unasked = [(at, index) for at, index in common if places[at] not in self.asked]
        at, index = unasked[0] if unasked else common[0]
        jump = places[at]
        self.at(jump)
        frees, priced_at, short = quotes[(at, index)]
        # Its looped block read gathered where what the place clears the shortfall by holds the copy on every
        # process, each its own quote against its own copy (`gathered_copy`, temporaries, the shortfall's
        # units), the copy's room taken from the quote.
        copy = (None if (candidate := self.lowered.get((priced_at, begun))) is None
                else self.gathered_copy(candidate, profiles.get(priced_at)))
        if all(self.gather(copy is not None and frees - short >= copy)):
            jump, frees = dataclasses.replace(jump, loop_gathered=True), frees - (copy or 0)
            self.at(jump)
        # A jump keeps nothing beside its place's saves: its quote, a forecast off another program's schedule,
        # overprices the place's frees by the buffers it cannot name, and a keep spent from it can cost the
        # place its fit. A walk keeps what a measured miss of the same place reads room for (`kept_walk`).
        self.jump = {"jumped": jump not in self.asked, "rung": self.current(), "split": candidates[index],
                     "priced_at": priced_at, "short": short, "freed": frees, **missed}
        self.at(start)
        if jump in self.asked:
            self.jump["why"] = "asked already"
            return None
        _log.info("the start's schedule reads as fitting the place recomputing %s, its head's tile %s, %s "
                  "narrow copies, at %d microbatches: %s", _stated(jump), jump.tile,
                  "with" if jump.narrow else "without", candidates[index],
                  json.dumps(self.jump, sort_keys=True))
        return Jump(jump, index, frees, short)

    def by_shortfall(self, rungs: list[Rung], missed: tuple[int, LiveSet] | None
                     ) -> tuple[list[Rung], Rung | None]:
        """`rungs`, least recomputation first, from the first whose statement (`RecomputeStatement`) frees at
        least what the start was short by (`missed`): repriced over the start's whole schedule where its
        compile states it, the values its forward made that the rung drops taken out of every position
        (`LiveSet.frees`, the second-compile target: the peak they leave is wherever it then falls), else
        those values' bytes at its peak. The rungs before it, which free less, are asked after the rest, so
        the climb asks first the one the miss reads as fitting, its compile the judge. As they are where the
        miss read no live set or a rung states nothing, on any process (`gather`); with the rung the miss read
        first, None where it read none."""
        stated = [_stated(rung) for rung in rungs]
        dropped = ([] if missed is None or None in stated
                   else [missed[1].frees(said.drops) for said in stated if said is not None])
        local = next((at for at, freed in enumerate(dropped) if missed is not None and freed >= missed[0]),
                     None)
        # One order on every process: where each reads a rung, the heaviest of them, which covers what each
        # was short of; where any reads none, the ladder's own.
        firsts = self.gather(local)
        if None in firsts:
            return rungs, None
        first = max(firsts)
        said = stated[first]
        assert said is not None and missed is not None
        _log.info("the step's miss reads first the rung keeping %s: dropping its forward's values frees %d "
                  "bytes of the peak (%s), the step %d short", sorted(said.save) if said.save is not None
                  else f"all but {sorted(said.recompute)}", dropped[first],
                  "over its schedule" if missed[1].profile is not None else "at it", missed[0])
        return [*rungs[first:], *rungs[:first]], rungs[first]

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
        for size, _, names in () if live is None else live.made:
            held[",".join(names) or "-"] = held.get(",".join(names) or "-", 0) + size
        _log.warning("the place priced to free %d of the %d bytes the start missed by missed by %d: XLA "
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
            missed = [miss.shortfall // self.factor for (at, _), miss in self.misses.items() if at == rung]
            if missed:
                return {"rung": json.loads(rung), "outcome": "short", "bytes": min(missed)}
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
        fitted, (candidate, executable, options), sampled, commit = self.fits_at[self.rung()]
        assert fitted == split, (fitted, split)
        return Planned(split, candidate, executable, options, self.current(), at, sampled=sampled,
                       commit=commit)
