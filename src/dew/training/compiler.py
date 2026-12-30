"""A run's step compiler (`StepCompiler`): where the fit ladder stands for the run, rung by rung and shape by
shape, and the links of its mesh's axes, and the compile of its step from what the run states of it
(`StepSettings`) and reads (`Stepping`), its result one value (`Compiled`)."""
from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import functools
import gc
import json
import logging
import threading
import time
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
import numpy as np
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

from dew import _facts
from dew._cache import Carried, untraced
from dew._cleanup import attempted
from dew._coordination import Produced, agreed, agreed_count, agreed_values, from_every_process
from dew._devices import cuda_lowering, deviceless
from dew._interrupts import interrupts_held
from dew._records import JSON, boolean, integer, json_value, listed, record, scoped
from dew.batch import CLOSES_WINDOW, LOOP_PASSES, Batch, Variables, at_path, placed_at
from dew.data.dataset import rows_of
from dew.data.pipeline import DeviceStep
from dew.distributed.batches import batch_layout, batch_shardings, batch_signature, prefetched_bytes
from dew.distributed.host import released
from dew.distributed.placement import Validation, allocation, link_topology, placed_shapes
from dew.mesh import SEQUENCE_AXIS, TENSOR_AXIS
from dew.nn.backbones.loop_gathering import stream_axes
from dew.nn.kernels import compiling, restarts
from dew.nn.kernels.generation import assumed, device_target, gpu_mesh, gpu_target
from dew.nn.kernels.options import (
    OuterProgram,
    abstract_signature,
    collecting,
    lowering,
    owned_program,
    shapes_of,
    trace_context,
)
from dew.nn.kernels.targets import GpuTarget
from dew.nn.protocols import GATHERED_COPY
from dew.nn.sharding import Link, Schedule
from dew.objectives.base import Objective
from dew.state import (
    Accumulation,
    TrainState,
    WindowCount,
    apart,
    kept_window,
    taken as window_taken,
    together,
    update_open,
)
from dew.telemetry.compiles import Compiles, Costs, Ledger, Program, Span, owning
from dew.telemetry.hlo import modules_held
from dew.telemetry.instrumentation import CountedFlops, StepFlops, compiled_memory
from dew.training import kept_steps
from dew.training._candidates import (
    PlanTraces,
    RunShape,
    Stepping,
    _arguments,
    _rows_share,
    _shaped,
    as_placed,
    candidate_for,
    copies_narrow,
    forget,
    forget_program,
    head_templated,
    lowered_for,
    objective_rung,
    split_preparation,
)
from dew.training._lowering import KernelReport, Lowered, routed
from dew.training._windows import allocated_window, laid_out, resumed_stepping, window_shapes
from dew.training.ahead import handed as handed_ahead, pretrace_key_for, reproducing, stepping_whole
from dew.training.distributed import (
    link_axes,
    link_figure,
    link_figures,
    microbatch,
    microbatch_shapes,
    placed_figures,
    resumed_link_figures,
    stated_gathers,
)
from dew.training.guided import Trials, guided_compile
from dew.training.memory import (
    LiveSet,
    MemoryMiss,
    admitted_or_missed,
    climb_to,
    code_bytes,
    layer_gathers,
    local_devices,
    memory_record,
    pipelines,
    pool_record,
    remat_admits,
    remat_stated as remat_stated_by,
    remat_topmost,
    resident_on,
    step_options,
    tiled_start,
)
from dew.training.model_flops import batch_consumed, batch_tokens, model_batch, model_inputs
from dew.training.narrow import handed_in, holds_copies, narrowing
from dew.training.phase_passes import PhasePasses
from dew.training.planning import (
    Candidate,
    Companion,
    FitSearch,
    HeldExecutables,
    Ladder,
    Planned,
    PlanRefused,
    Probe,
    Restoring,
    Room,
    Rung,
    settled,
    splits,
)
from dew.training.policy import Remat
from dew.training.profiling import pgle_runs
from dew.training.refused import beyond, carried, keep_refusal, measured_whole, past_refusal
from dew.training.repricing import reprices
from dew.training.rungs import (
    fingerprint,
    kept_counted,
    plan_flops,
    recorded_rung,
    search_policy,
    step_digest,
)
from dew.training.stages import gathering_planned
from dew.training.transaction import outcome_of
from dew.training.whole_step import whole_step_program

if TYPE_CHECKING:
    from pathlib import Path

    from dew._facts import Facts
    from dew.nn.kernels.begun import Compiling
    from dew.training.ahead import AheadOfTime
    from dew.training.candidate import ProgramRole
    from dew.training.execution import HostExecution, HostPlan
    from dew.training.interval import Interval
    from dew.training.transaction import Committed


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


_log = logging.getLogger(__name__)

UNPLACED_REFUSED = "the step fits no plan before its state is placed, planned once it is: %s"
"""What a fresh run's search of its first step before its state is placed logs where it finds no plan
(`StepCompiler.planned_unplaced`): once a fit (`FitRun.searched`)."""

PLACED_AS_CALLED = functools.partial(placed_shapes, weak=True)
"""A host step's pass over shapes moves each leaf as its shape placed where the move would place it, weakly
typed as the array its call takes is (`placed_shapes`'s `weak`)."""


_HOST_ADMITTED: contextvars.ContextVar[bool] = untraced(contextvars.ContextVar(
    "dew_training_host_admitted", default=False))
"""Whether `fit`'s host pipeline already admitted the batch before calling the compiled step (row 17832),
which no trace reads."""


def host_admitted() -> contextlib.AbstractContextManager[None]:
    """Mark batches entering a compiled step as already host-admitted by `Trainer.fit`."""
    return scoped(_HOST_ADMITTED, value=True)


def admit_batch[L, E](objective: Objective[L, E], batch: Batch, updates: jax.Array, *,
                      has_device_steps: bool, under: Carried) -> None:
    """Share concrete batch admission between `Trainer.fit`, `Trainer.compile`, and returned compiled steps
    without adding host reads to abstract compilation or duplicating host syncs inside `fit` (row 17832).
    Made under the trace states `under` holds (the compile's, `Stepping.admitting`), not the caller's: a
    verdict on device rows is a program, which a caller's other layout rules, mesh or placing would
    compile again."""
    from jax._src import core as jax_core

    if _HOST_ADMITTED.get() or has_device_steps:
        return
    if any(isinstance(leaf, (jax.ShapeDtypeStruct, jax_core.Tracer)) for leaf in jax.tree.leaves(batch)):
        objective.admit_shapes(batch)
        return
    def admit() -> None:
        objective.admit(batch)
        if (valid := objective.admit_at(batch, updates)) is not None and not bool(valid):
            raise ValueError("the batch is not valid at this update")

    with under():
        agreed("batch admission", admit)


def freshly_held(state: TrainState) -> TrainState:
    """`state` as a fresh state holds it at an update's end (a phase of other passes planned afresh,
    `dew.training.trainer.Trainer._compiled_for`), its narrow copies released, their buffers deleted, for
    the run holds the state it hands over until the new step returns: only dropped, they stayed on the
    devices while the new step was planned."""
    released([state.compute])
    return fresh(state)


def fresh(state: TrainState) -> TrainState:
    """`state` as a fresh state holds it at an update's end, its arrays or its shapes: without the narrow
    copies another program's step made (`TrainState.compute`, made again from the variables, a pure function
    of them), its empty window kept, which the new step's window is built over, its buffers donated
    (`laid_out`), so a plan counts none of the window built beside the step but its leaves of other shapes
    (`taken`), where building one afresh beside the old one refused a run's later phase. The boundary's state
    (`freshly_held`) and a later phase's planned off the loop (`dew.training.ahead.LaterPlans`) alike."""
    return dataclasses.replace(state, compute=None)


def windowless(state: TrainState) -> TrainState:
    """`state` without what a step builds beside it for itself, its window and its narrow copies
    (`held_beside`): what a run started afresh and one resumed hold alike."""
    return dataclasses.replace(state, compute=None).with_window(None)


def held_beside(candidate: Candidate, current: TrainState, window: int,
                donor: Accumulation | None) -> TrainState:
    """`current` holding what `candidate`'s program reads beside the state a step leaves, built before it
    runs: its narrow copies and its window (`window` microbatches an update, built over `donor`, the one
    `laid_out` let go), what a fit check counts as built (`Candidate.built`): each call of the step's
    (`StepCompiler.runner`), copies a fresh run's first plan built already reused (`Building`)."""
    # Each program plans its copies (`at_base_rung`), and a step reads the state with its own: a state
    # another program's step left holds that program's (a phase of other passes, row 5560), which are made
    # again from its variables, a pure function of them.
    handed = handed_in(candidate.shardings.compute)
    if not candidate.copies and handed is None:
        # Copies the step reads none of, let go with their buffers: the state the run holds would keep them
        # through the step's first call.
        released([current.compute])
        current = dataclasses.replace(current, compute=None)
    elif not holds_copies(current.compute, candidate.copies,
                          (candidate.prepared.compute or {}).get(GATHERED_COPY)):
        # The copies another program planned, which the step consumes with the state, are let go before its
        # own are made: the plan's fit counts its own alone (`_candidates`). A run handed a step compiled
        # ahead runs the program compiled with it: `fit` runs its steps within the hand (`Trainer._taking`).
        released([current.compute])
        copies = narrowing(candidate.copies, candidate.shardings.compute, handed)
        current = dataclasses.replace(current, compute=copies(current.variables))
    if (expected := candidate.new_window(current)) is not None:
        # The window, and with it the split, is the state's from here on, built over the one it replaces (a
        # window laid out for another split, or a ramp's stage's of other shapes), the moving state alone
        # placed (the frozen tree stays the arrays the run holds).
        pending = allocated_window(expected, candidate.shardings.window,
                                   current.window if donor is None else donor)
        made = dataclasses.replace(current.with_window(pending),
                                   window_size=jax.device_put(np.int32(window)))
        moving, frozen = apart(made)
        return together(jax.device_put(moving, apart(candidate.shardings)[0]), frozen)
    if donor is not None:
        # A step that keeps no window (one microbatch an update) lets the one it was handed go.
        released([donor])
    return current


@dataclasses.dataclass
class Building:
    """A fresh run's state (its owned `trials`', which its loop steps, holding no copies), on which its first
    step's plan, made before the state was placed, builds its narrow copies (`narrowing`, a pure function of
    its variables) and is judged on the allocators holding them where they landed, beside its step what they
    do not hold yet (its window, its batches) at worst (`room.placeable_beside`): a step admitted before its
    copies were built had its copies take the one block its temporaries were admitted to. Their making is
    agreed across processes (`_coordination.agreed_count`: an allocator's refusal anywhere a miss everywhere,
    any other failure, an interrupt among them, the compile's end everywhere); a miss deletes them on every
    process, the state as it was handed (nothing of it was touched); a fit's first step runs on them
    (`Trials.state`, `held_beside` reusing copies it holds). Its window is the runner's to lay out, as every
    step's is."""
    stepping: Stepping
    trials: Trials
    before: TrainState | None = None
    """The state as it was handed, where its copies were taken (`release`)."""
    charged: tuple[int, int] = (0, 0)
    """The bytes its fit held beside the step and, of them, among its arguments built in place (`fits`)."""

    def release(self) -> None:
        """Delete the copies a fit built (a plan searched again after it, `StepCompiler.compile`), the state
        as it was handed."""
        if self.before is not None:
            released([self.trials.state.compute])
            self.trials.state, self.before = self.before, None

    def fits(self, planned: Planned) -> Room:
        """Whether `planned` fits the devices, its narrow copies built where it reads any, every program it
        runs, and each's headroom (`Planned.fits`)."""
        candidate, mesh, state = planned.candidate, self.stepping.settings.device_mesh, self.trials.state
        handed = handed_in(candidate.shardings.compute)
        if not candidate.copies and handed is None:
            self.charged = (candidate.held, candidate.built)
            return planned.fits(mesh, *self.charged)
        made: list = []

        def built() -> tuple[Variables, int, int] | None:
            """The copies, their bytes on a device as its pool charges them (`allocated_bytes`) and as the
            step's arguments count them (`placed_bytes`), or None where an allocator refused them, registered
            as made as soon as they are returned (a refusal while they are placed deletes them too)."""
            try:
                with self.stepping.traced_on(mesh):
                    made.append(narrowing(candidate.copies, candidate.shardings.compute,
                                          handed)(state.variables))
                jax.block_until_ready(made[-1])
            except jax.errors.JaxRuntimeError as error:
                if not compiling.out_of_device_memory(error.error_code_string, error.payloads,
                                                      local_devices(mesh)):
                    raise
                return None
            return made[-1], *allocation(made[-1])

        # One owner of the copies until the state takes them: every way out but that one deletes them, the
        # state holding them the mark of their transfer.
        try:
            outcome, refused = agreed_count("a fresh step's narrow copies", built, lambda held: held is None)
            if refused or outcome is None:
                return Room(fit=False, headroom=None)
            copies, charge, payload = outcome
            # Their bytes, which the allocators now hold: no longer beside the step, nor among the bytes its
            # arguments build in place.
            self.charged = (candidate.held - charge, candidate.built - payload)
            room = planned.fits(mesh, *self.charged)
            if room.fit:
                self.before, self.trials.state = state, dataclasses.replace(state, compute=copies)
            return room
        finally:
            if not made or self.trials.state.compute is not made[-1]:
                released(made)


def settled_probe(plan: JSON, planned: Planned) -> tuple[tuple[Mapping[str, object], ...], int]:
    """The probes of the search that `plan` records and the index of `planned`'s own (`Unplaced.probes`)."""
    probes = listed(record(plan, "plan")["probes"], "probes", read=record, what="probes")
    # The record omits false gathering flags. A probe with an extra true flag is a different
    # rung too, even when the selected plan omits it.
    fields = planned.rung.keys() | {"loop_gathered", "gathered"}
    return probes, max(index for index, probe in enumerate(probes)
                       if probe["fits"] is True and probe["split"] == planned.split
                       and all(probe.get(name) == planned.rung.get(name) for name in fields))


def placed_plan(compiled: Compiled, planned: Planned, probes: Sequence[Mapping[str, object]], own: int,
                room: Room, charged: tuple[int, int], mesh: Mesh) -> Compiled:
    """`compiled`, planned while the state was built (`planned_unplaced`) and judged once it is placed
    (`Building.fits`, `room`): the search's probes, its own read at the headroom the placed devices hold
    (what a step's need is read from), its commit apart's beside it (row 15740), with the bytes that
    judgement placed beside the step, not the unplaced search's charge of a state the devices held none of
    (row 8962: a headroom and a charge of two judgements in one record); and the placed judgement whole
    (`placed`): those headrooms with its copies built, and the bytes it held beside the step that the
    allocators did not."""
    held_out, _ = charged
    admitted = None if room.admitted is None else list(room.admitted)
    placed = room.margins()
    probes = [*probes[:own], {**probes[own], **placed, "beside": None if admitted is None else admitted[1],
                              "admitted": admitted}, *probes[own + 1:]]
    memory = memory_record(planned.executable, local_devices(mesh), held_out, fits=True)
    plan = {**record(compiled.plan, "plan"), "probes": probes, "placed": {**placed, "held": held_out}}
    return dataclasses.replace(compiled, plan=plan, memory=memory)


class Plan(NamedTuple):
    """A checkpoint's rung alone, or the split and policy a local search measured beside its rung."""

    rung: JSON
    split: int | None = None
    policy: tuple | None = None


class HostStartup(NamedTuple):
    """What a host step's startup compiled over its state's shapes before its first step
    (`StepCompiler._compile_host`): JAX's work for each compile through Dew's compile point that was the
    startup's own (`telemetry.compiles.Ledger`'s programs of its `owning` block, each of its compile's
    `Span`; a thread its context is copied to among it, a concurrent run's or another thread's own none of
    it), and the seconds it took; its programs, each one compile (`Span.called`), how many, and by backend
    (its CPU companion's, its accelerator's) their seconds tracing and lowering, and compiling: the run's own
    compiles of a step whose steps then compile nothing."""

    spent: tuple[Program, ...]
    seconds: float
    pgle: Mapping[str, int] | None = None
    """Under JAX's AutoPGLE (`pgle_runs`), the trial steps its profile ran, its bytes and the accelerator's
    programs compiled again guided by it (`StepCompiler._guided_host`); None where it is off."""

    @classmethod
    def joined(cls, passes: Sequence[HostStartup]) -> HostStartup:
        """One startup of several passes' (a run that inspects steps over its sampled body too): their
        programs and seconds together."""
        return cls(tuple(each for passed in passes for each in passed.spent),
                   sum(passed.seconds for passed in passes))

    @property
    def spans(self) -> list[Span]:
        """Its compiles, each once, in the order their work was heard: those that built their executable,
        a program handed its executable (`options.taking`) none of them, whatever its lowering compiled to
        certify its launches."""
        return list({id(each.span): each.span for each in self.spent
                     if each.span is not None and each.span.built}.values())

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(sorted({span.called for span in self.spans}))

    @property
    def programs(self) -> int:
        return len(self.spans)

    @property
    def by_backend(self) -> dict[str, dict[str, float]]:
        """By the backend each compile targets, how many it compiled and their seconds tracing and lowering,
        and compiling."""
        by_backend: dict[str, dict[str, float]] = {}
        platforms: dict[int, str] = {}
        for span in self.spans:
            platform = span.platform
            assert platform is not None, "a startup's compiles have all returned"
            platforms[id(span)] = platform
            held = by_backend.setdefault(platform, {"programs": 0, "lowered": 0.0, "compiled": 0.0})
            held["programs"] += 1
        for each in self.spent:
            if each.span is not None and id(each.span) in platforms:
                held = by_backend[platforms[id(each.span)]]
                held["compiled" if each.kind == "compiled" else "lowered"] += each.seconds
        return by_backend

    def record(self) -> dict[str, JSON]:
        return {"names": list(self.names), "programs": self.programs, "seconds": self.seconds,
                "by_backend": {name: dict(held) for name, held in self.by_backend.items()},
                "pgle": None if self.pgle is None else dict(self.pgle)}


class HostRun:
    """A step that keeps its variables on the host, as its run calls it (`StepCompiler._compile_host`): each
    step's microbatches through the transaction's phases (`body`) and the glue between them, every
    program of which a startup pass compiled over its shapes (`startup`), so its steps compile nothing; a
    batch of shapes no pass stepped over (a ramp's stage's), or a step called in a trace context none
    stepped in (a float64 replay's precision), has a pass of its own before its step. A step that still
    traces or compiles (an input no pass foresaw) does, and says so: each program named in a warning and
    counted in the fit's record (`StepCompiler.counting`, `train/step_misses`), never silent; a run held
    to its loaded programs alone refuses it by its own `executable_only` (training.md §6)."""

    def __init__(self, stepping: Stepping, bodies: Mapping[bool, Callable], placement, prepared: TrainState,
                 split: int, window: int, empty, whole: Callable, frozen: tuple,
                 execution: HostExecution | None = None):
        # Its step's body, by whether the step is sampled (a run that inspects: `Trainer.inspection`), and
        # the paths of the frozen trees its state keeps beside the accelerator (`execution.resident`).
        self.stepping, self.bodies, self.placement, self.prepared = stepping, bodies, placement, prepared
        self.frozen, self.execution = frozen, execution
        self.split, self.window, self.whole = split, window, whole
        # The window built with the step, which its first step takes (`windowed`).
        self.empty = empty
        # Its glue between the transaction's phases, a program of its own as the transaction's is
        # (`Transaction.step`): a microbatch's reading of the batch, and its outcome.
        self.opened = owned_program(functools.partial(_opened, split=split))
        self.ended = owned_program(functools.partial(outcome_of, split=split))
        self.started: set[Hashable] = set()
        # Where its steps' misses are counted: the fit's interval (`StepCompiler.counting`).
        self.counted: Callable[[], Interval | None] = lambda: None

    def __call__(self, current, batch, sampled: bool = False):
        from dew.distributed.host import transfer

        admit_batch(self.stepping.settings.objective, batch, current.updates,
                    has_device_steps=bool(self.stepping.device), under=self.stepping.admitting)
        cpu = self.stepping.settings.state_mesh
        with self.stepping.traced_on(cpu):
            batch = transfer(batch, batch_shardings(cpu, batch))
            current = self.windowed(current)
            sampled = sampled and True in self.bodies
            if (abstract_signature(batch), trace_context(), sampled) not in self.started:
                self.startup(current, batch, sampled)
            with Compiles(None) as compiles, owning() as owner:
                stepped = self.stepped(current, batch, transfer, sampled)
        # What the step itself traced or compiled (`owning`): a steady host step traces nothing, so any of its
        # programs is a miss, one whose executable a kept file handed it too (`options.taking`), each named
        # once; a program another thread compiled meanwhile (a checkpoint's restore beside it) is none of it.
        missed = sorted({program.called for program in compiles.programs if program.owner is owner})
        if missed:
            interval = self.counted()
            if interval is not None:
                interval.step_misses = (interval.step_misses or 0) + len(missed)
            _log.warning("a host step traced %d programs its startup pass did not (%s): an input no pass "
                         "stepped over; %d so far", len(missed), ", ".join(missed),
                         0 if interval is None else interval.step_misses)
        return stepped

    def windowed(self, current: TrainState) -> TrainState:
        """Take the initial window, or build the one planned for this host program's inputs."""
        pending = self.prepared.window
        if pending is None or kept_window(current.window, pending, read=True):
            return current
        if current.window is None and self.empty is not None:
            allocated, self.empty = self.empty, None
        else:
            allocated = allocated_window(pending, self.placement.window, current.window)
        return dataclasses.replace(current.with_window(allocated),
                                   window_size=jax.device_put(np.int32(self.window)))

    def stepped(self, current: TrainState, batch: Batch, moved: Callable, sampled: bool = False) -> tuple:
        """One step over `current` and `batch`, values or shapes, each move made by `moved`; `sampled`, the
        step whose commit summarizes what the run inspects."""
        split, body = self.split, self.bodies[sampled]
        # Every step reads the state where its placement puts it, as the step before it returned it: the
        # programs its startup compiled over those placements are the ones each step calls.
        current = moved(current, self.placement)
        has_batch_stats = (split > 1 and current.window is not None
                           and current.window.batch_statistics is not None)
        pooled = model_inputs(self.stepping.device, batch) if has_batch_stats else None
        keeps_batches = current.window is not None and current.window.batches is not None
        prepared_micros = step_admitted = None
        if self.execution is not None and self.execution._pre_transformed:
            prepared_micros, step_admitted = self.execution.prepare_split(
                batch, current.updates, keep_on_device=not keeps_batches)
        outputs = []
        # Each microbatch an attempt of its own, its device work the accelerator's forward
        # (`HostExecution`), the step counted at its last.
        for part in range(split):
            at = np.int32(part)
            micro, tokens, closes, consumed = _microbatch_of(self.opened, batch, part, split)
            host_micro = micro if (prepared_micros is None or not keeps_batches) else prepared_micros[part]
            dev_micro = None if (prepared_micros is None or keeps_batches) else prepared_micros[part]
            advanced, loss, aux, committed = body(
                current, host_micro, at, tokens, closes, pooled, step_admitted, device_batch=dev_micro)
            count, clock, *output = self.ended(current.step, current.consumed, current.microstep,
                                               advanced.microstep, loss, aux, committed, batch,
                                               np.int32(part == split - 1), consumed)
            current = dataclasses.replace(advanced, step=count, consumed=clock)
            outputs.append(tuple(output))
        # A leaf already where its placement says stays the array it
        # is: the resident frozen collection crosses no boundary.
        return moved(current, self.placement), *(self.whole(outputs) if split > 1 else outputs[0])

    def startup(self, held: TrainState, batch: Batch, sampled: bool = False) -> HostStartup:
        """The step over `held`'s and `batch`'s shapes within `collecting` (the `sampled` step's, where it is
        one; a run that inspects steps over both at its start): every program it calls compiled
        there as it calls them over arrays, each of them its steps then run (`OuterProgram`'s `_shaped`); a
        pass that reads and writes nothing of the run. Its first step reads the state as given, each later
        one the state the step before returned, whose types its programs state (a weak type among them):
        the pass steps on its own results' shapes until they are the shapes it stepped from. What it
        compiled (`HostStartup`)."""
        began = time.perf_counter()
        with collecting(), Ledger(None) as ledger, owning() as owner:
            self.settled(held, batch, sampled, contextlib.nullcontext)
        self.started.add((abstract_signature(batch), trace_context(), sampled))
        passed = HostStartup(tuple(each for each in ledger.programs if each.owner is owner),
                             time.perf_counter() - began)
        _log.info("a host step's startup compiled %d programs over its state's shapes in %.1f s (%s): %s",
                  passed.programs, passed.seconds, passed.by_backend, ", ".join(passed.names))
        return passed

    def settled(self, held: TrainState, batch: Batch, sampled: bool,
                each: Callable[[], contextlib.AbstractContextManager]) -> None:
        """Step over `held`'s and `batch`'s shapes, each step within `each()`: its first step reads the state
        as given, each later one the state the step before returned, whose types its programs state (a weak
        type among them), until a step returns the shapes it stepped from, its steady steps' programs; a
        state whose types never settle is refused."""
        inputs = shapes_of(batch)

        def transfer(shaped):
            with each():
                return self.stepped(shaped, inputs, PLACED_AS_CALLED, sampled)[0]

        _settle(shapes_of(held), transfer)

    def lowered(self, held: TrainState, batch: Batch, platforms: tuple[str, ...]
                ) -> list[tuple[str, jax.stages.Lowered]]:
        """Each program its steady steps call (`settled`), a sampled step's beside an unsampled one's where
        the run inspects, lowered over `held`'s and `batch`'s shapes for `platforms` where it runs on the
        accelerator and for the CPU where on its companion (`options.lowering`), none compiled: the step
        `TrainerAdvanced(lower_for=)` lowers for a target this host is not."""
        programs: list[tuple[str, jax.stages.Lowered]] = []
        for sampled in self.bodies:
            last: list[tuple[str, jax.stages.Lowered]] = []
            self.settled(held, batch, sampled, functools.partial(_lowered_into, last, platforms))
            programs.extend(last)
        return programs


def _settle(shaped, transfer: Callable) -> None:
    """Follow a host transaction through its distinct signatures.

    An update selects between the previous and next state (`transaction._chosen`). Each
    leaf can therefore acquire leading axes or expand singleton axes, for instance a scalar
    initial moment becoming one value per channel. At a host array's representable ranks
    this broadcast order has finite height.
    """
    signature = abstract_signature(shaped)
    seen = {signature}
    while True:
        returned = transfer(shaped)
        following = abstract_signature(returned)
        if following == signature:
            return
        before, structure = jax.tree_util.tree_flatten_with_path(shaped)
        after, next_structure = jax.tree_util.tree_flatten_with_path(returned)
        if next_structure != structure:
            raise ValueError(f"a host step changed its state structure from {structure} to {next_structure}")
        pairs = zip(before, after, strict=True)
        if following in seen:
            changed = [jax.tree_util.keystr(path) for (path, left), (_, right) in pairs
                       if abstract_signature(left) != abstract_signature(right)]
            raise ValueError(f"a host step cycles between state types at {', '.join(changed)}")
        for (path, left), (_, right) in pairs:
            if left.shape != right.shape and np.broadcast_shapes(left.shape, right.shape) != right.shape:
                raise ValueError(f"a host step cannot broadcast state{jax.tree_util.keystr(path)} "
                                 f"from shape {left.shape} to {right.shape}")
        seen.add(following)
        shaped, signature = returned, following


@contextlib.contextmanager
def _lowered_into(last: list[tuple[str, jax.stages.Lowered]], platforms: tuple[str, ...]):
    """A pass of `HostRun.lowered`'s, its lowerings `last`'s in place of an earlier pass's."""
    with lowering(platforms) as lowered:
        yield
    last[:] = lowered


def _opened(batch: Batch, part: jax.Array, *, split: int) -> tuple:
    """A host step's `part`th microbatch of `batch` (`microbatch`), its real tokens and the source examples
    it consumes (`_microbatch_of`)."""
    micro = microbatch(batch, part, split)
    return micro, batch_tokens(micro), batch_consumed(micro)


def _microbatch_of(opened: Callable, batch: Batch, part: int, split: int) -> tuple:
    """A host step's `part`th microbatch of `batch` (`_opened`, its program), the objective's batch of it,
    its real tokens, whether it closes the window and the source examples it consumes. A field with no rows
    is the batch's own array, which every microbatch reads whole, and the whole batch is its one microbatch:
    those the program would hand back as given, which the arrays a call is keyed by keep as they are."""
    micro, tokens, consumed = opened(batch, np.int32(part))
    micro = batch if split == 1 else jax.tree.map(
        lambda sliced, given: sliced if np.ndim(given) else given, micro, batch)
    return model_batch(micro), tokens, micro.get(CLOSES_WINDOW), consumed


def planned_over(batch: Batch, shape: RunShape) -> Hashable:
    """What a step's plan is planned over beside the state: its batch's shapes and the run's shape (how its
    batches are cut and counted, which every compile of its step reads)."""
    return batch_signature(batch), shape


def searched_from(recorded: JSON, source: Path | str | None, record_path: Path | None) -> str:
    """Where a step's plan search starts, as its log says it: at the plan `recorded` from its `source` (a rung
    record at `record_path`, the ahead step's, this process's own search), or afresh, and why: no record at
    its path that every process of its pool holds alike (`recorded_rung`), or a step that keeps none."""
    if recorded is not None:
        return f"at the plan from {source}"
    if record_path is not None:
        return f"afresh: no rung record at {record_path}" + (
            ", or another rung than a peer's" if jax.process_count() > 1 else "")
    return "afresh: the step keeps no rung record (`rung_records`, `rung_key`)"


class Unplaced(NamedTuple):
    """A fresh run's first step planned before its state was placed (`StepCompiler.planned_unplaced`): what
    it was planned over (`planned_over`: its batch's signature and the run's shape), its plan and what its
    compile found, and the record of its rung (`keep_rung`), kept only once the devices hold it with the
    state placed (`Building.fits`)."""

    signature: Hashable
    planned: Planned
    compiled: Compiled
    keep: Callable[[], None]
    release: Callable[[Planned | None], None]
    """Drop what its search kept but the plan a compile takes, its own or one searched on the placed devices
    (`FitSearch.released_unplanned`)."""
    ahead: bool = False
    """Whether this provisional plan was admitted from an `AheadOfTime` pre-trace artifact."""

    def probes(self) -> tuple[tuple[Mapping[str, object], ...], int]:
        """Its search's probes (`dew.training.planning.Probe.record`) and the index of its own: the last that
        fit at its split and rung (a walk past it may have missed after, a descent's split before it)."""
        return settled_probe(self.compiled.plan, self.planned)


class CompiledStep(Protocol):
    """A call returns the stepped state, the scalar loss, the objective's whole
    report (`Aux.metrics`), whether that loss was finite, and whether the
    step's microbatches were accepted, and the transaction's commit telemetry (None for a custom step);
    `sampled`, the commit telemetry also summarizes what the run inspects (`Committed.inspected`): the state
    it is handed laid out for its window first (`laid_out`)."""

    def __call__(self, state: TrainState, batch: Batch, /, sampled: bool = False) -> tuple[
            TrainState, jax.Array, dict[str, jax.Array], jax.Array, jax.Array, Committed | None]: ...


@dataclasses.dataclass(frozen=True)
class Compiled:
    """What a compile of a run's step found: the microbatches it reads a batch in (`split`), the record of
    its plan (`plan`, every compile its search made), the check that it fits (`memory`, `memory_record`),
    the executable it compiled and its FLOPs (`step_flops`), the links of the axes it traced with, the state
    it holds between steps as the layout validates it (`validation`), and the step itself (`step`), none
    where a compile ahead reads its plan alone. A CPU-owned run's compile plans nothing, and finds none of
    the rest."""

    split: int | None
    plan: JSON = None
    memory: JSON = None
    executable: jax.stages.Compiled | None = None
    counted: CountedFlops | None = None
    """The FLOPs of a step, its split's microbatches, as their count gives them once done (`plan_flops`)."""
    links: Mapping[str, Link] = dataclasses.field(default_factory=dict)
    validation: Validation | None = None
    step: CompiledStep | None = None
    planned: Planned | None = None
    """The plan the step runs, as the run keeps it (`Planned.released`); none where a compile ahead reads its
    plan alone."""

    @property
    def step_flops(self) -> StepFlops | None:
        """A step's FLOPs (`counted`), their count waited for; none where it planned none."""
        return None if self.counted is None else self.counted.result()

    @property
    def prepare_executable(self) -> jax.stages.Compiled | None:
        """Compiled split `prepare` companion when present (`Planned.prepare`; row 18946)."""
        if self.planned is None or self.planned.prepare is None:
            return None
        return self.planned.prepare.executable


@dataclasses.dataclass
class DrawingStep:
    """The step of a run that draws its looped model's pass count per microbatch (`draw`): the one
    program at its cap (`run`), each of a call's `split` microbatches handed its drawn count as its rows'
    `LOOP_PASSES`, which the model runs its block that many times by (row 11951's design: one program
    where each count was one, compiled serially for hours at 4B), a batch that holds its rows' own (a
    rollout's, `dew.training.rollout.PassDrawing`) kept at them. Each call's counts are drawn at the
    global positions of its microbatches under the run's key (`PhasePasses.draw`), from the position
    it holds (`position`): a fit draws them before the call from the microbatches the run dispatched
    (`drawn`), and a call no fit drew for, as `Trainer.compile`'s caller makes (`dew inspect`, a step
    called by hand), draws its own from where it stands, its first at its state's step's microbatches.
    Its hardware FLOPs are the cap's program's, a bound on a count's (`StepFlops.bounded`); its model's
    are each microbatch's at its count (`dew.training.model_flops.step_counts`)."""

    split: int
    draw: Callable[[int], int]
    """The run's count at a microbatch's global position (`PhasePasses.draw`)."""
    flops: CountedFlops | None
    """The cap's program's FLOPs a step."""
    run: CompiledStep | None = None
    counts: list[int] = dataclasses.field(default_factory=list)
    """The counts of the call in hand: the next call's where `pending`, else the last call's."""
    pending: bool = False
    position: int | None = None
    """The global position of the next draw's first microbatch; None until a fit or the first call sets it."""
    bound: Callable[[TrainState], None] | None = None
    """What binds each state a call returns to the key its counts draw under (`phase_passes.DrawBindings`), so
    a state this step made draws on as it drew (row 17806)."""

    def drawn(self, interval: Interval, step: int) -> CountedFlops | None:
        """The counts of the next call's microbatches at the run's dispatched microbatches
        (`Interval.microbatches`, the interval's count past them): a run's first step, its fresh start's
        microbatch 0, a checkpoint's microbatches where it counted them, else (a checkpoint of a run that drew
        none) its `step`'s, said; and the call's FLOPs, the cap's program's, a bound on its counts'."""
        if interval.microbatches is None:
            interval.microbatches = step * self.split
            if interval.resumable is not None:
                _log.info("the run's checkpoint counted none of its dispatched microbatches: its pass counts "
                          "draw on from step %d's, microbatch %d", step, interval.microbatches)
        self.position = interval.microbatches
        interval.microbatches += self.split
        self._draw()
        self.pending = True
        return None if self.flops is None else dataclasses.replace(self.flops, bounded=True)

    def _draw(self) -> None:
        """The next call's counts, drawn at `position`, which moves past them."""
        assert self.position is not None
        self.counts = [self.draw(self.position + part) for part in range(self.split)]
        self.position += self.split

    def __call__(self, state: TrainState, batch: Batch, /, sampled: bool = False):
        assert self.run is not None
        if not self.pending:
            # A call no fit drew for draws its own, its first at its state's step's microbatches.
            if self.position is None:
                self.position = int(state.step) * self.split
            self._draw()
        self.pending = False
        # A batch a rollout drew at its own count (`dew.training.rollout.PassDrawing`) trains at it.
        out = self.run(state, batch if LOOP_PASSES in batch else loop_passes(batch, self.counts), sampled)
        if self.bound is not None:
            self.bound(out[0])
        return out


def loop_passes(batch: Batch, counts: Sequence[int]) -> Batch:
    """`batch` with each of its microbatches' rows holding the pass count it runs (`LOOP_PASSES`): `counts`
    one a microbatch, in order, its rows dealt among them as a step reads them; shapes alone where `batch`
    is shapes."""
    rows = rows_of(batch)
    each, left = divmod(rows, len(counts))
    if left:
        raise ValueError(f"{rows} rows split into {len(counts)} microbatches unevenly")
    if any(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(batch)):
        return {**batch, LOOP_PASSES: jax.ShapeDtypeStruct((rows,), np.int32)}
    # A step's microbatch is every `split`th row from its own (`dew.training.distributed.microbatch`).
    return {**batch, LOOP_PASSES: np.tile(np.asarray(counts, np.int32), each)}


def _ahead_identity(ahead: AheadOfTime | None, has_sampled: bool,
                    has_prepare: bool = False) -> dict[str, JSON] | None:
    """JSON-comparable identity of a local `AheadOfTime` artifact: its canonical `AheadArtifactKey`
    (binding target, ordered mesh, build compatibility, program, companion/startup bundle, topology,
    and XLA flags), its programs' fingerprints, and planned split (rows 18790, 18939)."""
    if ahead is None:
        return None
    sampled = None if not has_sampled or ahead.sampled is None else ahead.sampled.program
    prepare = None if not has_prepare or ahead.prepare is None else ahead.prepare.program
    commit = None if ahead.commit is None else ahead.commit.program
    raw_split = None if ahead.plan is None else record(ahead.plan, "plan").get("split", 1)
    split: JSON = raw_split if isinstance(raw_split, int) and not isinstance(raw_split, bool) else None
    return {
        "artifact": ahead.artifact_key(has_sampled=has_sampled, has_prepare=has_prepare),
        "program": ahead.program,
        "sampled": sampled,
        "prepare": prepare,
        "commit": commit,
        "split": split,
    }


def _gather_sizer(objective, placed_vars: Variables, devices: int) -> Callable[[Mapping], int | None]:
    """Memoize `layer_gathers` per distinct copy map within one `_planned` call so `FitSearch` and
    `_record_pretrace` reuse the accepted candidate's gather size without re-tracing (row 18880)."""
    cached: dict[tuple[tuple[tuple[str, ...], str], ...], int | None] = {}

    def sized(copies: Mapping) -> int | None:
        cache_key = tuple(sorted((tuple(path), jax.numpy.dtype(dt).name) for path, dt in copies.items()))
        if cache_key not in cached:
            cached[cache_key] = layer_gathers(objective, placed_vars, devices, copies=copies)
        return cached[cache_key]

    return sized


def _log_frontier_probes(above, below) -> None:
    """Log frontier rungs discovered above and below the accepted plan."""
    for probe in above or ():
        _log.info("above the plan, fitting at fewer microbatches: %s", probe.named())
    for probe in below or ():
        _log.info("below the plan, a lighter rung its search passed over that fits: %s", probe.named())


class _PretraceInfo(NamedTuple):
    """Typed pre-trace metadata saved by `StepCompiler._planned` for `compile_ahead` packaging."""

    digest: str | None
    gathered: int | None
    examples: int | None
    inspection: bool
    sampled_passes: bool
    staging_sites: tuple[str, ...]
    rung: dict[str, JSON]

    def key(self, *, target: GpuTarget, mesh: Mesh, links: Mapping[str, Link], split: int
            ) -> dict[str, JSON] | None:
        """The key a start matches before it traces (`pretrace_key_for`), of the step planned in `split`
        microbatches over `links` for `mesh`'s devices, a run's `own` that it keeps or a build's."""
        return pretrace_key_for(
            self.digest, target=target, devices=list(mesh.devices.flat), mesh_shape=mesh.shape, links=links,
            gathered=self.gathered, inspection=self.inspection, sampled_passes=self.sampled_passes,
            staging_sites=self.staging_sites, split=split, rung=self.rung, examples=self.examples)


type Kept = Produced[None] | Produced[StepFlops | None]
"""What a run's end waits for (`StepCompiler.steps_kept`): a kept step's or a rung record's write, or a plan's
FLOP count."""


class StepCompiler[L, E](Ladder[L, E]):
    """Track the selected program per input layout and share the run's executables and link measurements."""

    def __init__(self, objective: Objective[L, E], links: Mapping[str, Link] | None,
                 ahead: AheadOfTime | None, phase_passes: PhasePasses[L, E], remat: Remat = "auto",
                 executables: HeldExecutables | None = None, *, remat_stated: bool | None = None,
                 run: str | None = None, keeps: list[Kept] | None = None):
        self.objective = objective
        # The run its steps are kept for, by the directory a start resumes it from; None for one none resumes.
        self.run = run
        # Only the configured remat is a pin. A resumed run may climb past any plan Dew chose.
        self.remat_stated = remat_stated_by(objective) if remat_stated is None else remat_stated
        # What the step may recompute (`FitPolicy.remat`), which each search climbs its ladder within; a
        # later phase's planner takes the objective as a climb left it (`dew.training.ahead`).
        self.remat: Remat = remat
        self.phase_passes = phase_passes
        self.ahead = ahead
        self.stated_links = dict(links or {})
        self._bandwidths: dict[tuple[Mesh, str], float | None] = {}
        self._calibrated: dict[Mesh, dict[str, float | None]] = {}
        self.narrow, self.xla_defaults, self.pipelined = True, False, True
        self.ns_group = None
        self.gathered = self.loop_gathered = False
        self._resumed_rung: JSON = None
        # Preserve both the live modules and the checkpoint record as the first compile found them.
        self._base_rung: tuple[Rung, dict[str, JSON]] | None = None
        self._resumed_links: dict[str, float | None] = {}
        self._executables = (HeldExecutables(released=lambda key: forget_program(key.program))
                             if executables is None else executables)
        # A pre-placement search retains its plan or refusal until the first placed compile.
        self._unplaced: Unplaced | None = None
        self._refused: tuple[Hashable, PlanRefused] | None = None
        # The misses of another layout's search (`anew`), which this compiler's first reads.
        self._known: Mapping[tuple[str, int], tuple[Probe, MemoryMiss, LiveSet]] = {}
        # Transfer each provisional release to the compile that selects the winning executable.
        self._settle: Callable[[Planned | None], None] | None = None
        self._settles: list[Callable[[Planned | None], None]] = []
        self._counted: Interval | None = None
        self.host_startup: HostStartup | None = None
        # A saved layout can apply to any pass count. A measured plan also keys on its phase program.
        self._plans: dict[tuple[str, Hashable], Plan] = {}
        # Whether the next compile plans a phase afresh at an update's end
        # (`dew.training.trainer.Trainer._compiled_for`): the empty window its state holds binds no split
        # (`resumed_stepping`), the new step's window built over it.
        self.afresh = False
        # The loss's shape-only traces (`loss_shaped`), until the next plan is made: the run's fit check's
        # (`Trainer._whole_validated`) and its plan's candidates' read one trace.
        self._loss_shapes: dict[Hashable, tuple[tuple, bool]] = {}
        self._plan_traces: PlanTraces = {}
        # Pre-trace cache metadata, recorded where a build packages its step or a run keeps its own
        # (`recording_pretrace`, row 18880), and any pre-trace AOT plan admitted during `Trainer._opened`
        # before state placement.
        self._last_pretrace: _PretraceInfo | None = None
        self._recording_pretrace = False
        self._host_plan: HostPlan | None = None
        # The rung the run was configured at, whatever a checkpoint's climbed it to: what the run's own step
        # is named at (`_kept_name`), so a resume finds what the first run kept.
        self._configured = self.rung_now()
        # What each plan's step was looked for by, among those the run's earlier processes kept, None where a
        # step cannot be named, by what it is planned over (`_kept`).
        self._kept_names: dict[Hashable, str | None] = {}
        self._keeps: list[Kept] = [] if keeps is None else keeps
        """What the run's end waits for (`steps_kept`): the writes of the steps this process keeps for the
        run's next one, and the FLOP count of each plan made for the run (`_counting`), shared with a
        compiler planning for it under another layout (`anew`'s); a later data phase's planner off the loop
        waits for its own (`dew.training.ahead`)."""

    @contextlib.contextmanager
    def recording_pretrace(self) -> Iterator[None]:
        """Enable `_last_pretrace` metadata capture for a `compile_ahead` packaging call (row 18880), or a
        run's plan it keeps for its next process (`_kept`)."""
        previous = self._recording_pretrace
        self._recording_pretrace = True
        try:
            yield
        finally:
            self._recording_pretrace = previous

    def checkpoint_rung(self) -> dict[str, JSON]:
        """The rung a checkpoint records: the run's own, which every newly met
        shape starts from (`rung`'s fields as the first compile found them),
        and under `shapes` the rung each shape compiled at, by its layout
        (`batch_layout`), and under `programs` that of each whose step runs a program its phases tell apart
        (`PhasePasses.program`), with its layout and program, so an A/B/A run resumes A at A's rung, not
        the last-saved B's; under `splits` each plan's split by its layout and program (a contest's winner,
        `dew.training.contest`), which a resume's search of it starts at, its first compile's the state's
        (`window_size`); and its link figures by placement (`link_figures`), a resume's own there."""
        base = self.current() if self._base_rung is None else self._base_rung[1]
        links = link_figures(self._bandwidths)
        shapes: dict[str, JSON] = {layout: plan.rung for (layout, program), plan in self._plans.items()
                                   if program is None}
        programs: list[JSON] = [[layout, json.loads(json.dumps(program)), plan.rung]
                                for (layout, program), plan in self._plans.items() if program is not None]
        splits: list[JSON] = [[layout, json.loads(json.dumps(program)), plan.split]
                              for (layout, program), plan in self._plans.items() if plan.split is not None]
        return {**base, 'shapes': shapes, **({'programs': programs} if programs else {}),
                **({'splits': splits} if splits else {}), **({'links': links} if links else {})}

    def resume_rung(self, rung: JSON) -> None:
        """Take a checkpoint's rung (`checkpoint_rung`): the objective climbs
        to the run's own rung, and each shape the checkpoint names climbs to
        its own when it is compiled (`at_base_rung`). A rung recorded before
        shapes had their own names none, so every shape starts at it. A rung the run's remat contradicts
        (`remat_admits`: its fit policy changed since), the run's own or a shape's, each judged against the
        objective as the run authored it, is not climbed to, the run or that shape searching its own."""
        if rung is not None and not remat_admits(self.objective, record(rung, 'rung'), self.remat):
            _log.warning("the checkpoint's rung recomputes otherwise than the run's remat %r asks; searching "
                         "its own", self.remat)
            rung = None
        held = {} if rung is None else record(rung, 'rung')
        # Each shape's rung by its layout, any program's, and those of programs its phases told apart.
        shapes: dict[tuple[str, Hashable], JSON] = {
            (name, None): json_value(shape, f'rung of {name}')
            for name, shape in record(held.get('shapes', {}), 'rung shapes').items()}
        programs = listed(held.get('programs', []), 'rung programs', read=json_value, what="a list of rungs")
        for entry in programs:
            match entry:
                case [str(layout), list() as program, dict() as shape]:
                    shapes[(layout, tuple(program))] = shape
                case [str(layout), int() as passes, dict() as shape]:
                    shapes[(layout, passes)] = shape
                case _:
                    raise ValueError(f"a program's rung is its layout, program and rung, got {entry!r}")
        # Each plan's split by its key (`checkpoint_rung`); a checkpoint written before splits were saved
        # states none, its shapes searched from their rungs as they were.
        splits: dict[tuple[str, Hashable], int] = {}
        for entry in listed(held.get('splits', []), 'rung splits', read=json_value, what="a list of splits"):
            match entry:
                case [str(layout), None | int() as program, int() as split]:
                    splits[(layout, program)] = split
                case [str(layout), list() as program, int() as split]:
                    splits[(layout, tuple(program))] = split
                case _:
                    raise ValueError(f"a plan's split is its layout, program and split, got {entry!r}")
        admitted = {key: shape for key, shape in shapes.items()
                    if remat_admits(self.objective, record(shape, f'rung of {key[0]}'), self.remat)}
        if len(admitted) < len(shapes):
            refused = sorted({layout for layout, _ in set(shapes) - set(admitted)})
            _log.warning("the checkpoint's rungs of %s recompute otherwise than the run's remat %r asks; "
                         "those shapes search their own", refused, self.remat)
        self.climb_to(rung)
        self._resumed_links = {} if rung is None else resumed_link_figures(rung)
        self._plans.update({key: Plan(shape, splits.get(key)) for key, shape in admitted.items()})

    def stated_gathering(self, stepping: Stepping, variables) -> bool:
        """Whether the step reads its looped block gathered once as the rung it stands on says
        (`loop_gathered`): never where its state holds its runs stacked (`StageLocal`), nor where its loop
        states its own reading (`Loop.gathered`, gathered or "sharded"), which its passes read as stated
        whatever a checkpoint's or a saved plan's rung recorded; the plan chooses only for a loop that
        leaves it the choice (`FitSearch.gathered_copy`)."""
        return self.loop_gathered and self._may_gather(stepping, variables)

    def _may_gather(self, stepping: Stepping, variables) -> bool:
        return gathering_planned(self.objective, variables, stepping.staging.mesh,
                                 layout=stepping.settings.layout) is not None

    def at_base_rung(self, batch: Batch) -> JSON:
        """Start each new layout at its own saved rung or the run's original settings.
        Otherwise a short bucket inherits recomputation needed only by earlier long buckets."""
        if self._base_rung is None:
            self._base_rung = (self.rung_now(), self.current())
        else:
            self.at(self._base_rung[0])
            # The base modules at the pass count the step being compiled runs, whatever they were taken at.
            self.phase_passes.restored(self.objective)
        recorded = self.plan_of(batch)
        if recorded is None or recorded.policy is not None:  # None, or this process's own search
            return None
        self.climb_to(recorded.rung)
        return self.current()

    def climb_to(self, rung: JSON) -> None:
        """A resume may need more recomputation than its checkpoint, but never drops below it."""
        if rung is None:
            return
        fields = record(rung, 'rung')
        climb_to(self.objective, fields)
        self.xla_defaults = self.xla_defaults or boolean(
            fields.get("xla_defaults", False), "rung xla_defaults")
        self.narrow = self.narrow and boolean(fields.get("narrow", True), "rung narrow")
        # A record before efforts compiled at XLA's default effort (`Rung.pipelined`).
        self.pipelined = self.pipelined and boolean(fields.get("pipelined", False), "rung pipelined")
        if (group := fields.get("ns_group")) is not None:
            self.ns_group = integer(group, "rung ns_group")
        # The plan chooses the gathered views independently of the remat ladder.
        self.gathered = boolean(fields.get("gathered", False), "rung gathered")
        self.loop_gathered = boolean(fields.get("loop_gathered", False), "rung loop_gathered")
        self._resumed_rung = self.current()

    @property
    def _ahead_links(self) -> dict[str, Link]:
        """The links the step compiled ahead traced with (`AheadOfTime.over`), cleared immediately whenever
        `self.ahead` is dropped or consumed (row 18878)."""
        return {} if self.ahead is None else self.ahead.over(self.stated_links)

    def calibrated(self, mesh: Mesh, stepping: Stepping, state: TrainState, candidates: Sequence[int]
                   ) -> dict[str, float | None]:
        """The rate of each link a step's weight gathers over `mesh` may cross (`link_axes`), read by every
        process in one order before its search compiles any step (`link_rate`), so pricing a gather
        (`FitSearch.links`) allocates and waits on no device (row 21131); none where it never reprices."""
        priced = reprices(mesh, candidates, self.pipelined)
        axes = link_axes(mesh, stepping.shardings(state)) if priced else []
        self._calibrated[mesh] = {axis: self.link_rate(mesh, axis) for axis in axes}
        return self._calibrated[mesh]

    def links(self, mesh: Mesh) -> dict[str, Link]:
        """The links of `mesh`'s tensor and sequence axes, those it splits, for one trace, one figure agreed
        across the pool (`link_bandwidth`), so every process compiles the same program, at the fastest
        device's peak, where a spread's FLOPs take least. Each axis's measured once per mesh, never for a
        device the peak table does not name (a CPU's), where it decides nothing, nor over a compile-only GPU,
        which no process holds; a stated link as stated, a step compiled ahead's over it (`AheadOfTime`)."""
        devices = list(mesh.devices.flat)
        peaks = [peak for device in devices if (peak := gpu_target(device.device_kind).bf16_peak) is not None]
        peak = max(peaks) if len(peaks) == len(devices) else None
        links = {}
        for axis in (TENSOR_AXIS, SEQUENCE_AXIS):
            if mesh.shape.get(axis, 1) == 1:
                continue
            stated = self._stated_link(axis)
            # Measured only where the peak table names the devices: elsewhere the figure decides nothing.
            rate = None if stated is None and peak is None else self.link_rate(mesh, axis)
            links[axis] = Link(rate, peak if stated is None else stated.flops_per_second)
        return links

    def link_rate(self, mesh: Mesh, axis: str) -> float | None:
        """The bytes a second of `mesh`'s `axis`'s link: stated, or a step compiled ahead's, as stated; else
        its figure for the placement it spans (`link_figure`: a resumed run's, or measured once a mesh), none
        over a compile-only GPU no resumed run states it of. Read as the mesh is placed (`calibrated`), before
        any step compiles; a trace's choices read it through `links`, where the peak table names devices."""
        stated = self._stated_link(axis)
        if stated is not None:
            if axis not in self._ahead_links:
                self._bandwidths[mesh, axis] = stated.bytes_per_second
            return stated.bytes_per_second
        if (mesh, axis) not in self._bandwidths:
            if deviceless(mesh.devices.flat[0]) and link_topology(mesh, axis) not in self._resumed_links:
                return None
            self._bandwidths[mesh, axis] = link_figure(mesh, axis, self._resumed_links)
        return self._bandwidths[mesh, axis]

    def _stated_link(self, axis: str) -> Link | None:
        """`axis`'s link as the run states it (`stated_links`), a step compiled ahead's over it first."""
        return self._ahead_links.get(axis, self.stated_links.get(axis))

    def compile(self, stepping: Stepping, state: TrainState, batch: Batch,
                trials: Trials | None = None) -> Compiled:
        """`_compiled`, every search this compile's plan is taken in place of (`_settles`: the plan made
        before the state was placed, `Unplaced`, and each off the loop, `settle_with`) released by it, with
        the plan it takes, or with no winner where it raises (its placed search refused), so none outlives
        it."""
        if self._unplaced is not None:
            self._settles.append(self._unplaced.release)
        try:
            return self._compiled(stepping, state, batch, trials)
        except BaseException:
            self._settled(None)
            raise

    def _settled(self, planned: Planned | None) -> None:
        """Release every search `_settles` holds, with `planned`, the plan taken in their place, or none."""
        settles, self._settles = self._settles, []
        for settle in settles:
            settle(planned)

    def _compiled(self, stepping: Stepping, state: TrainState, batch: Batch,
                  trials: Trials | None = None) -> Compiled:
        """Honor a partially filled window and compile the phase over a produced global batch.
        Each new layout searches independently. An owned trial can take the pre-placement plan,
        while a public compile borrows the caller's state and profiles on a copy."""
        settings = stepping.settings
        # A run drawing its count per microbatch lowers, plans and profiles its cap's counted program, which
        # reads each microbatch's count among its rows, and its lowering for another GPU is that one too.
        batch, trials = self.counted(batch), self.counted_trials(trials)
        if (target := settings.lower_for) is not None:
            # Shapes are all a lowering reads, so the state may be abstract (`jax.eval_shape`); a device step
            # lowers at the base rung, a host step as its compile builds it, each at the split its plan takes.
            stepping = self._resolved(stepping, batch)
            if settings.host_master:
                raise Lowered(target, *routed(lambda: self._lowered_host(stepping, state, batch, target)))
            self.at_base_rung(batch)
            # The rung the run's policy starts its step at, which its search would compile (`FitSearch`),
            # its looped block read as that rung reads it.
            self.unsearched_rung(self.objective)
            stepping = dataclasses.replace(stepping, settings=dataclasses.replace(
                settings, loop_gathered=self.stated_gathering(stepping, state.variables)))
            (programs, options), routes = routed(
                lambda: lowered_for(stepping, self.objective, state, batch, target, self.narrow,
                                    self.xla_defaults, self.pipelined))
            raise Lowered(target, programs, routes, options=options)
        # A state inside an update binds its window's split. Read on the host: a reduction on the devices
        # compiles a program of the window's placement, a restored one's another than a fresh one's.
        pools = bool(update_open(state, "a step's split"))
        afresh, self.afresh = self.afresh, False
        stepping = self._resolved(resumed_stepping(
            stepping, int(state.window_size), held=state.window is not None, pools=pools,
            replicas=state.inner is not None and int(state.step) > 0, afresh=afresh), batch)
        if (state.scale is not None) != settings.dynamic_scale:
            raise ValueError("checkpoint dynamic-scaler configuration differs from this trainer")
        if settings.host_master:
            if self.ahead is not None:
                raise ValueError("a step compiled ahead runs where the devices hold the state; this layout "
                                 "keeps the variables on the host")
            run = self._compile_host(stepping, state, batch)
            if runs := pgle_runs():
                self._guided_host(stepping, run, state, batch, trials, runs)
            # Its startup's record, AutoPGLE's outcome among it, the fit's compile report's plan
            # (`StepCompiled.plan`): a host step plans no rung, and its startup is what its compile did.
            assert self.host_startup is not None, "a host step's compile runs its startup pass"
            self._settled(None)
            return Compiled(stepping.shape.split, plan={"startup": self.host_startup.record()}, step=run)
        held, self._unplaced = self._unplaced, None
        if held is not None and held.signature == self.plan_signature(batch, stepping.shape):
            if trials is not None and trials.owned and trials.state.compute is None:
                judging = Building(stepping, trials)
                room = judging.fits(held.planned)
                charged = judging.charged
            elif held.ahead:
                judging = None
                charged = (held.planned.candidate.held, held.planned.candidate.built)
                room = held.planned.fits(settings.device_mesh, *charged)
            else:
                judging, charged, room = None, (0, 0), None
            if room is not None and room.fit:
                if held.ahead:
                    if self._base_rung is None:
                        self._base_rung = (self.rung_now(), self.current())
                    self.at(held.planned.at)
                    self.ahead = None
                probes, own = held.probes()
                # Compare the same step before and after placement. The commit has its own headroom.
                before = probes[own]["headroom"]
                more = (room.headroom - before
                        if room.headroom is not None and isinstance(before, int) else None)
                # Each probe that missed, as this process saw it: None where it fell short here by nothing (it
                # missed on another process), else whether what placement freed here covers its shortfall.
                coverage = [None if probe["fits"] is not False
                            or not isinstance(missed := probe["headroom"], int) or missed >= 0
                            else more is not None and -missed <= more for probe in probes]
                _log.info("placement freed %s bytes beside the step, the probes short here by %s", more,
                          [probe["headroom"] for probe, covers in zip(probes, coverage, strict=True)
                           if covers is not None])
                # A probe is searched again where some process fell short at it and placement covered every
                # such process's shortfall; all processes enter the search together, including ranks without
                # allocator readings.
                every = [] if held.ahead else from_every_process(coverage)
                reopened = [] if len({len(each) for each in every}) != 1 else [
                    probes[index] for index, column in enumerate(zip(*every, strict=True))
                    if any(covers is not None for covers in column) and False not in column]
                if not reopened:
                    held.keep()
                    compiled = placed_plan(held.compiled, held.planned, probes, own, room,
                                           charged, settings.device_mesh)
                    return self._taken(stepping, held.planned, compiled)
                _log.warning("searching again after placement freed %s bytes, enough for %s", more,
                             "; ".join(f"split {probe['split']} at remat {probe['remat']}"
                                       for probe in reopened))
                if judging is not None:
                    judging.release()
                self._plans.pop(self.plan_key(batch), None)
            elif held.ahead:
                # The placed devices did not admit the pre-traced AOT binary; consume it so `plan` searches
                # cleanly from the configured base rung.
                self.ahead = None
        return self._taken(stepping, *self.plan(stepping, state, batch, trials))

    def _taken(self, stepping: Stepping[L, E], planned: Planned, compiled: Compiled) -> Compiled:
        """`compiled` stepping by the plan `compile` took: every search it was made in place of released
        while the plan's programs are still read (the plan made before the state was placed, `Unplaced`, and
        each off the loop, `settle_with`), then the plan's own lowerings let go (`Planned.released`), its
        runner holding no challenger (`dew.training.contest`). Its links' figures are the run's from here,
        which a checkpoint records and a resume traces (`checkpoint_rung`), an ahead step's once taken."""
        self._settled(planned)
        kept, mesh = planned.released(), stepping.settings.device_mesh
        for axis, link in compiled.links.items():
            self._bandwidths[mesh, axis] = link.bytes_per_second
        runner = self.runner(stepping, dataclasses.replace(kept, challenger=None), mesh)
        return dataclasses.replace(compiled, step=runner, planned=kept)

    def abandoned(self) -> None:
        """Drop all pending plans when this compiler loses the layout decision."""
        if self._unplaced is not None:
            self._settles.append(self._unplaced.release)
            self._unplaced = None
        if (settle := self._provisional()) is not None:
            self._settles.append(settle)
        self._settled(None)

    def _provisional(self) -> Callable[[Planned | None], None] | None:
        """Transfer the provisional plan's release callback to its caller."""
        settle, self._settle = self._settle, None
        return settle

    def settle_with(self, release: Callable[[Planned | None], None]) -> None:
        """Settle this background search when the next compile chooses a step."""
        self._settles.append(release)

    def anew(self, freed: int | None = None) -> StepCompiler[L, E]:
        """Reuse the trace settings under another layout without carrying over its plan. One that differs by
        holding up to `freed` fewer bytes on each device reads, in its first search, what this one's refusal
        measured to miss by more (`carried`)."""
        other = StepCompiler(self.objective, self.stated_links, self.ahead, self.phase_passes, self.remat,
                             remat_stated=self.remat_stated, run=self.run, keeps=self._keeps)
        if freed is not None and self._refused is not None:
            other._known = carried(self._refused[1], freed)
        return other

    @property
    def unplaced(self) -> Planned | None:
        """The plan a fresh run's first step took before its state was placed (`planned_unplaced`), None
        where its devices held none or none was made."""
        return None if self._unplaced is None else self._unplaced.planned

    @property
    def refused_unplaced(self) -> PlanRefused | None:
        """The refusal of a fresh run's first step before its state was placed (`planned_unplaced`), its
        candidates' misses read where a layout is chosen (`dew.training.streaming`); None where none was."""
        return None if self._refused is None else self._refused[1]

    def plan_signature(self, batch: Batch, shape: RunShape) -> Hashable:
        """Canonical signature a step's plan is keyed on (`planned_over` after `counted`), shared across
        unplaced planning, layout validation, fresh compile reuse, and placed compilation (row 18762)."""
        return planned_over(self.counted(batch), self.resolved(shape, batch))

    def _agreed_pretrace_ready(self, stepping: Stepping, look: Callable[[], None] = lambda: None) -> bool:
        """Agree across ranks on one shared `AheadOfTime` artifact identity (step/sampled/prepare
        fingerprints + split) and pre-trace readiness, each once it has taken a `look` for one (`_kept`),
        whose failure on a rank raises on all; drops `self.ahead` on every rank when artifacts
        disagree so all ranks fall back together to one shared planning path (rows 18790, 18939, 19024)."""
        def held() -> dict[str, JSON]:
            look()
            ahead = self.ahead
            ready = ahead is not None and ahead.pretrace_key is not None and ahead.target is not None
            return {"ready": ready, "id": _ahead_identity(
                ahead, stepping.settings.inspection is not None,
                split_preparation(stepping.device, stepping.settings.objective))}

        own, votes = agreed_values("the step compiled ahead", held, lambda vote: vote)
        if any(not isinstance(vote, dict) or vote.get("id") != own["id"] for vote in votes):
            _log.warning("ranks hold different ahead-of-time artifacts; falling back to shared planning")
            self.ahead = None
            return False
        return all(bool(vote.get("ready")) for vote in votes if isinstance(vote, dict))

    def _probe_pretrace(
        self, stepping: Stepping[L, E], state: TrainState, batch: Batch, mesh: Mesh,
        candidates: Sequence[int], links: Mapping[str, Link], placed: Variables, *,
        unplaced: int | Restoring | None, consume: bool,
    ) -> tuple[Planned, Produced[StepFlops | None], JSON, Validation, Callable[[], None]] | None:
        """Probe pre-trace AOT admission without tracing loss or mutating the compiler rung on miss
        (rows 18790, 18791, 18878)."""
        saved_rung, saved_resumed = self.rung_now(), self._resumed_rung
        hit = None
        try:
            with stepping.traced_on(mesh, links):
                record_path, key, recorded, source, policy = self._search_start(
                    stepping, state, batch, candidates, mesh, examples=stepping.shape.examples)
                recorded = self._replayable(recorded, str(source), stepping, state.variables)
                self.climb_to(recorded)
                self.loop_gathered = self.stated_gathering(stepping, state.variables)
                first = None if recorded is None else record(recorded, 'recorded plan').get('split', 1)
                placement = batch_shardings(mesh, batch)
                hit = self._try_pretrace_ahead(
                    stepping, state, batch, mesh, placement, candidates, first, placed, policy,
                    record_path, key, recorded, frontier=False, unplaced=unplaced, consume=consume,
                    agreed_ready=True, links=links)
        finally:
            if hit is None or not consume:
                self.at(saved_rung)
                self.phase_passes.restored(self.objective)
                self._resumed_rung = saved_resumed
        return hit

    def pretrace_admit(self, stepping: Stepping[L, E], state: TrainState, batch: Batch,
                       placed: Variables,
                       unplaced: int | Restoring | None = None) -> Validation | None:
        """Admit a matching `AheadOfTime` artifact at `Trainer._opened`, one handed to the run or the one an
        earlier process of its own kept (`_kept`), without tracing the loss, caching the provisional plan in
        `_unplaced` under unplaced byte accounting and restoring all ladder/objective state on miss or until
        placed acceptance (rows 18790, 18791, 18878)."""
        settings = stepping.settings
        if (settings.host_master or settings.lower_for is not None
                or pgle_runs() or settings.tune_kernels):
            return None
        counted = self.counted(batch)
        mesh, stepping = settings.device_mesh, self._resolved(stepping, counted)
        candidates = splits(stepping.shape.cut, counted, mesh, settings.microbatches, stepping.shape.split)
        with self._kept(stepping, state, counted, candidates) as look:
            if not self._agreed_pretrace_ready(stepping, look):
                return None
            links = self.links(mesh)
            hit = self._probe_pretrace(stepping, state, counted, mesh, candidates, links, placed,
                                       unplaced=unplaced, consume=False)
        if hit is None:
            return None
        planned, flops, plan_dict, validation, keep = hit
        split = planned.split
        extra = 0 if unplaced is None or callable(unplaced) else unplaced
        memory = memory_record(planned.executable, local_devices(mesh), planned.candidate.held + extra,
                               fits=True)
        compiled = Compiled(split, plan_dict, memory, planned.executable, CountedFlops(flops, split),
                            links, validation)
        signature = self.plan_signature(counted, stepping.shape)
        self._unplaced = Unplaced(signature, planned, compiled, keep, lambda _: None, ahead=True)
        return validation

    def unplaced_validation(self, signature: Hashable) -> Validation | None:
        """The state the held plan of a fresh run's first step (`unplaced`) holds between steps as the layout
        validates it, where that plan was made over `signature` (`plan_signature`); None else."""
        held = self._unplaced
        return held.compiled.validation if held is not None and held.signature == signature else None

    def planned_unplaced(self, stepping: Stepping, state: TrainState, batch: Batch,
                         unplaced: int | Restoring, placed: Variables) -> Hashable:
        """Plan the first step against abstract state and return the signature the fit searched.
        Once placed, the allocator may reject the provisional choice. Resume the search at its rung
        and split and reuse the executables this search already compiled."""
        batch = self.counted(batch)
        stepping = self._resolved(stepping, batch)
        signature = self.plan_signature(batch, stepping.shape)
        # Each search's outcome alone is kept, an earlier fit's refusal dropped with it (row 11712's review).
        self._refused = None
        try:
            planned, compiled, keep = self._plan(stepping, state, batch, None, unplaced=unplaced,
                                                 placed=placed)
        except BaseException as raised:
            settle = self._provisional()
            if not isinstance(raised, PlanRefused):
                # Its search's programs dropped where it failed (`_provisional`).
                if settle is not None:
                    settle(None)
                raise
            # A refusal the placed devices may overturn (`refuse_unplaced`): the misses its search retained
            # for them (`FitSearch._retain`) are kept for the placed search to reuse, released with the plan a
            # compile takes, or with none where it refuses or the run turns from it (`_settles`).
            if settle is not None:
                self._settles.append(settle)
            _log.info(UNPLACED_REFUSED, str(raised))
            self._unplaced, self._refused = None, (signature, raised)
            return signature
        settle = self._provisional() or (lambda _: None)
        self._unplaced = Unplaced(signature, planned, compiled, keep, settle)
        return signature

    def refuse_unplaced(self, signature: Hashable, freed: Callable[[], int | None], mesh: Mesh,
                        begun: Compiling | None) -> None:
        """Refuse a fresh run whose first step over `signature` (`planned_over`) fit no plan before its state
        was placed (`planned_unplaced`) where the placed devices could hold none either: placing the state
        gives each device at most the room the search read beside its bytes and what the held arrays the
        start copies let go (`freed`, `Start.freed`), and a placed plan is judged on no more than its
        devices' free bytes (their largest block), so a candidate the search saw miss by more than that misses
        there. Refused only where the search measured every candidate a search on the placed devices could
        reach: each rung it asked at every split (`PlanRefused.candidates`), none passed over, each lighter
        form of them measured or measured to free nothing (`PlanRefused.variants`,
        `FitSearch.unmeasured_lighter`) or bound to free too little (`PlanRefused.releasable`), its search
        begun at the base rung (no record or checkpoint naming one, which a placed search of other shardings
        may not read, `PlanRefused.recorded_start`), what the start frees known (none where an aliased held
        array leaves it unknown, `Start.freed`), every miss measured and each beyond that room on some
        process (a candidate's room is its tightest device's; row 11712: a 4B step on two H100s at its one
        split, short by 70 GiB of 72.71 free at each of four rungs, searched them all again once its state
        was placed, 1.5 h). Else the placed devices are searched again (`compile`). Every process decides
        together, each reading its own devices within one agreement (`agreed`)."""
        kept, self._refused = self._refused, None
        # The search's outcome is every process's (`FitSearch.gather`), and so is the batch it was over.
        if kept is None or kept[0] != signature:
            return
        refusal = kept[1]
        probes = refusal.probes

        def report() -> tuple[bool, list[bool], int | None]:
            """This process's answer: whether its search measured every candidate a placed search could
            reach (`refused.measured_whole`), whether each candidate misses by more than placing frees
            here (`refused.beyond`), and what it frees; read within one agreement, so a process whose read
            fails ends every process's with its error."""
            room = freed() if measured_whole(refusal) else None
            if room is None:
                # Searched again on the placed devices: the start's compile keeps its overlap.
                return False, [False] * len(probes), None
            # The start's own compile, begun beside the search (`begun`), ended: its scratch held in the
            # allocators no more, which a reading during it counts (row 11712's review).
            if begun is not None:
                begun.attempt.ended()
            devices = local_devices(mesh)
            return True, [beyond(refusal, probe, devices, room) for probe in probes], room

        whole, misses, room = agreed("a step's refusal before its state is placed", report)
        every = from_every_process([whole, misses])
        if len({len(each[1]) for each in every}) != 1:
            return
        blocked = [any(column) for column in zip(*(each[1] for each in every), strict=True)]
        if all(each[0] for each in every) and all(blocked):
            _log.warning("the step fits no plan before its state is placed, each candidate short by more "
                         "than placing it frees (%s bytes): refused without searching again", room)
            raise refusal

    def plan(self, stepping: Stepping, state: TrainState, batch: Batch,
             trials: Trials | None, frontier: bool = False, placed: Variables | None = None
             ) -> tuple[Planned, Compiled]:
        """The shared device-step planner: the plan it admitted and what its compile found (`Compiled`, its
        step none: the caller reads its lowering before releasing it, `compile`, or serializing its
        executable, `compile_ahead`), with `frontier` the rungs above it (`FitSearch.above`), its rung
        recorded (`keep_rung`); `placed`, the variables as placed, where `state` holds their shapes alone
        (`_plan`)."""
        resolved = self._resolved(stepping, self.counted(batch))
        planned, compiled, keep = self._plan(resolved, state, batch, trials, frontier, placed=placed)
        keep()
        return planned, compiled

    def drawing(self, compiled: Compiled, words: tuple[int, ...],
                bound: Callable[[TrainState], None] | None = None) -> CompiledStep:
        """`compiled`'s step, or where the run draws its pass count per microbatch (`PhasePasses.sampled`)
        its every count's step at its cap's plan, drawing under the key `words` its state's placement draws
        under, each state it returns `bound` to them (`sampled_step`)."""
        assert compiled.step is not None
        if self.phase_passes.sampled is None:
            return compiled.step
        return self.sampled_step(compiled, words, bound)

    @staticmethod
    def drawn(held: tuple[CompiledStep, CountedFlops | None], interval: Interval,
              step: int) -> tuple[CompiledStep, CountedFlops | None]:
        """A compiled step and its FLOPs (`held`), a drawing step's (`DrawingStep`) its next call's counts
        drawn at the microbatches `interval` counted, its FLOPs bound by its cap's."""
        compiled, flops = held
        if isinstance(compiled, DrawingStep):
            flops = compiled.drawn(interval, step)
        return compiled, flops

    def sampled_step(self, cap: Compiled, words: tuple[int, ...],
                     bound: Callable[[TrainState], None] | None = None) -> DrawingStep:
        """The step of a run that draws its pass count per microbatch (`PhasePasses.sampled`): `cap`, the one
        program at its cap (`compile`, which plans it with a count a microbatch, `_plan`), drawing under the
        key `words` its state's placement draws under. A window that replays its microbatches replays each at
        the count it drew, which its held batch carries (`dew.batch.LOOP_PASSES`), as one that pools them by
        their mean; statistics of a step's whole batch read each part at its own count, cut from the whole
        batch that carries them (`Transaction._step_attempt`'s `part_at`; row 12867, where both were refused,
        rows 7884 and 10770)."""
        draw, planned = self.phase_passes.draw(words), cap.planned
        assert draw is not None and planned is not None and cap.step is not None
        return DrawingStep(planned.split, draw, cap.counted, run=cap.step, bound=bound)

    def whole_program(self) -> OuterProgram:
        """The program a split step's whole runs on its microbatches' outputs (`whole_step_program`), each
        microbatch counting its own work where the run draws its pass count per microbatch, as both the
        runner and a build ahead compile it (`dew.training.ahead`, row 7983)."""
        return whole_step_program(self.objective, parted_work=self.phase_passes.sampled is not None)

    def _plan(self, stepping: Stepping, state: TrainState, batch: Batch, trials: Trials | None,
              frontier: bool = False, *, unplaced: int | Restoring | None = None, provisional: bool = False,
              placed: Variables | None = None) -> tuple[Planned, Compiled, Callable[[], None]]:
        """`plan`, over a state whose devices hold `unplaced` bytes a device holds of it none of yet where
        given (`FitSearch.unplaced`), and the record of its rung, which the caller keeps once it takes the
        plan (`keep_rung`); a plan before its state is placed, or one `provisional` (a later phase's off the
        loop), holds each executable it compiles for the plan made on the devices as they stand
        (`FitSearch.provisional`)."""
        settings = stepping.settings
        mesh = settings.device_mesh
        batch, trials = self.counted(batch), self.counted_trials(trials)
        # Agree on `self.ahead` across ranks before reading `self.links(mesh)` so mismatched ranks drop
        # `self.ahead` together and never enter divergent `link_figure` collectives or cache rejected
        # artifact links into live planning (row 18878). A build that packages its step reads its lowering.
        untraced = (not frontier and not settings.host_master and settings.lower_for is None
                    and not pgle_runs() and not settings.tune_kernels)
        keeps = untraced and not self._recording_pretrace
        candidates = splits(stepping.shape.cut, batch, mesh, settings.microbatches, stepping.shape.split)
        # Each program's reads (its modules, its memory analysis) made once within the plan, whichever entry
        # asks it (`plan`, `planned_unplaced`, a later phase's): `hlo.modules_held`.
        with (self._kept(stepping, state, batch, candidates) if keeps else
              contextlib.nullcontext(lambda: None)) as look, modules_held():
            if self._agreed_pretrace_ready(stepping, look) and untraced:
                ahead_links = self.links(mesh)
                placed_vars = state.variables if placed is None else placed
                if (hit := self._probe_pretrace(stepping, state, batch, mesh, candidates, ahead_links,
                                                placed_vars, unplaced=unplaced, consume=True)) is not None:
                    planned, flops, plan, validation, keep = hit
                    memory = memory_record(planned.executable, local_devices(mesh), planned.candidate.held,
                                           fits=True)
                    return planned, Compiled(planned.split, plan, memory, planned.executable,
                                             CountedFlops(flops, planned.split), ahead_links,
                                             validation), keep
        name = self._kept_names.get(self._kept_key(batch, stepping.shape)) if keeps else None
        began = time.perf_counter()
        links = self.links(mesh)
        shaped = self.at_base_rung(batch)
        resumed, self._resumed_rung = self._resumed_rung if shaped is None else shaped, None
        try:
            recording = contextlib.nullcontext() if name is None else self.recording_pretrace()
            with (stepping.traced_on(mesh, links) as schedule, held_objects(), modules_held(), recording,
                  _facts.recording() as reads):
                planned, flops, plan, validation, keep = self._planned(
                    stepping, state, batch, mesh, schedule, resumed, trials, frontier, unplaced,
                    provisional or unplaced is not None, placed)
                split, candidate = planned.split, planned.candidate
                memory = memory_record(planned.executable, local_devices(mesh), candidate.held, fits=True)
        finally:
            # Neither loss shapes nor option-only replays outlive a search.
            self._loss_shapes.clear()
            self._plan_traces.clear()
        if (name is not None and self._last_pretrace is not None
                and time.perf_counter() - began >= jax.config.jax_persistent_cache_min_compile_time_secs):
            keep = self._keeping(name, stepping, state, batch, planned, plan, links, reads, keep)
        return planned, Compiled(split, plan, memory, planned.executable, CountedFlops(flops, split), links,
                                 validation), keep

    def _keeping(self, asked: str, stepping: Stepping, state: TrainState, batch: Batch, planned: Planned,
                 plan: JSON, links: Mapping[str, Link], reads: Facts, keep: Callable[[], None]
                 ) -> Callable[[], None]:
        """`keep`, called as a compile takes the plan, that also keeps its step for the run's next process
        (`kept_steps.keep`), with the facts its traces `reads`, by the split and rung it took: what a resume
        asks by. A start afresh finds it by `asked`, as this one did, where the first candidate fit: one that
        searched past a miss leaves the next its own search, over the memory it finds. The plan it is kept
        with holds the one probe that start takes, supplied it ahead (`Probe.ahead`). Its executables alone
        are held till then, no lowering."""
        assert self._last_pretrace is not None, "a plan that keeps its step records what its trace read"
        mesh, taken = stepping.settings.device_mesh, self.plan_of(batch)
        assert taken is not None, "a plan made is held (`keep_plan`)"
        name = self._kept_name(stepping, state, batch, [planned.split], taken.rung)
        key = self._last_pretrace.key(target=device_target(next(iter(mesh.devices.flat))), mesh=mesh,
                                      links=links, split=planned.split)
        if name is None or key is None:
            return keep
        companions = {role: each for role, each in planned.inventory() if role != "step"}
        probes, own = settled_probe(plan, planned)
        taken_ahead = {**record(plan, "plan"), "probes": [probes[own]]}
        packaged = functools.partial(kept_steps.packaged, planned.executable, companions, key=key,
                                     plan=taken_ahead, links=links, copies=dict(planned.candidate.copies),
                                     mesh=mesh)
        first = all(probe["fits"] is True for probe in probes)

        def kept() -> None:
            keep()
            # Handed to the drain as its thread begins (`_keep_rung`).
            with interrupts_held():
                written = kept_steps.keep(name, packaged, mesh, reads, asked=asked if first else name)
                if written is not None:
                    self._keeps.append(written)
        return kept

    def _counting(self, recorded: JSON, executable: jax.stages.Compiled, named: str | None
                  ) -> Produced[StepFlops | None]:
        """The FLOP count of a plan's step (`plan_flops`), waited for at the end of the run it is planned for
        (`steps_kept`) from the moment it begins, whether the run takes the plan or not: a provisional plan
        searched again or abandoned, or one whose recording raised, leaves no count running past the run."""
        # Handed to the drain as it begins (`_keep_rung`).
        with interrupts_held():
            flops = plan_flops(recorded, executable, named)
            self._keeps.append(flops)
        return flops

    def _rung_kept(self, record_path: Path | None, key: Mapping[str, JSON], rung: dict[str, JSON],
                   named: str | None, flops: Produced[StepFlops | None]) -> Callable[[], None]:
        """What keeps the plan's `rung` with its step's FLOPs at `record_path` (`kept_counted`), called as a
        run takes the plan: written as their count is done, which a run's first steps do not wait for, and
        waited for at its end beside the steps it keeps (`steps_kept`)."""
        if record_path is None:
            return lambda: None
        return functools.partial(self._keep_rung, record_path, key, rung, named, flops)

    def _keep_rung(self, record_path: Path, key: Mapping[str, JSON], rung: dict[str, JSON],
                   named: str | None, flops: Produced[StepFlops | None]) -> None:
        """`kept_counted`'s write, handed to the run's drain (`steps_kept`) as it is registered, interrupts
        held (`interrupts_held`): one landing between left the drain waiting on the count alone, the run
        unwinding while its record was written and its failure lost (row 20811's review)."""
        with interrupts_held():
            self._keeps.append(kept_counted(record_path, key, rung, named, flops))

    def steps_kept(self) -> None:
        """Wait for every step kept for the run's next process to be written or to fail, and every plan's
        FLOP count (`_counting`), then raise the first failure: a cache's whose errors JAX is asked to raise
        (`kept_steps.keep`), a count's. A run's cleanup, which its processes agree on, so each raises, and
        which leaves none of its threads writing or counting. Taken and waited for with interrupts held
        (`interrupts_held`), handed on once all have ended, after the first failure where one raises: one
        landing between would unwind the run with its work still running, and its failures lost."""
        with interrupts_held():
            # Taken in place: the compilers planning for the run share the list, and one may add to it
            # meanwhile.
            writing = self._keeps[:]
            del self._keeps[:len(writing)]
            # Each ended before any raises (`Future.exception` waits and returns its error), so none runs on.
            for written in writing:
                written.exception()
            for written in writing:
                written.result()

    def drained[*Given, T](self, compile: Callable[[*Given], T], *given: *Given) -> T:
        """A public compile's step (`Trainer.compile`, `compile(*given)`) once what its plans began is done
        (`kept_after`: their FLOP counts, the steps and records they keep), a failure of theirs its
        own, none left for a later compile, fit or build; its outcome agreed by every process (`agreed`), so
        one whose drain failed alone is heard by its peers, not left to hang them at a first collective."""
        return agreed("compile", lambda: self.kept_after(lambda: compile(*given)))

    def kept_after[T](self, build: Callable[[], T]) -> T:
        """`build()`, a build (`dew.training.ahead.compile_ahead`, a public compile, a fit), its end, failed
        or not, waiting for what its plans kept and counted (`steps_kept`): a failed build's own failure stays
        the one raised, theirs noted on it, and none is left to fail the trainer's next build. Interrupts are
        held from before the build begins anything, the build run held too and letting them in only where it
        waits (a compile, its data) and between a fit's updates (`interrupts_landed`, row 20864), the drain in
        this same frame, so one lands in the build or past its drain, never between, where it would leave the
        build's work, and its failure, to the next build's drain (row 20823): a block's exit would begin as a
        call still letting them in, raised there before its drain (row 20855)."""
        with interrupts_held():
            try:
                built = build()
            except BaseException as failed:
                attempted([("Kept step", self.steps_kept)], primary=failed)
                raise
            self.steps_kept()
            return built

    @contextlib.contextmanager
    def _kept(self, stepping: Stepping, state: TrainState, batch: Batch, candidates: Sequence[int]
              ) -> Iterator[Callable[[], None]]:
        """Within it a run handed no step compiled ahead takes the one an earlier process of its own kept for
        this batch (`kept_steps.found`), as it takes the look yielded, once, in the round its processes agree
        on one step in (`_agreed_pretrace_ready`): a resume's at the split and rung its checkpoint holds, a
        run's started afresh as its first candidate fit (`_keeping`). Let go after, taken or not, so the
        run's start and its later plans are those of a run handed none."""
        asked = self._kept_key(batch, stepping.shape)
        if self.ahead is not None or asked in self._kept_names:
            yield lambda: None
            return

        def look() -> None:
            held, mesh = self.plan_of(batch), stepping.settings.device_mesh
            name = self._kept_names[asked] = (
                self._kept_name(stepping, state, batch, candidates) if held is None else
                self._kept_name(stepping, state, batch, [stepping.shape.split or 1], held.rung))
            with stepping.traced_on(mesh, self.stated_links):
                self.ahead = None if name is None else kept_steps.found(name, mesh)
        try:
            yield look
        finally:
            self.ahead = None

    def _kept_key(self, batch: Batch, shape: RunShape) -> Hashable:
        """What a step this process looks for is known by: its batch and shape, and its phase's program, as
        two phases read batches of one shape."""
        return self.plan_signature(batch, shape), self.phase_passes.program

    def _kept_name(self, stepping: Stepping, state: TrainState, batch: Batch, candidates: Sequence[int],
                   rung: JSON = None) -> str | None:
        """What this batch's step is kept by for the run's next process (`kept_steps.name`), in one of the
        `candidates` splits, at `rung` where a plan or a checkpoint settled one: by its digest as the run was
        configured and over the links it states, which a resume and another process's own measure of a link
        leave as they are, whether its state is placed yet and holds a window or not (`windowless`).
        None for a run no start resumes (`run`), where JAX keeps no executables here, its devices are no
        process's (a compile-only GPU's), or nothing states the step."""
        settings, mesh, climbed = stepping.settings, stepping.settings.device_mesh, self.rung_now()
        if self.run is None or restarts.kept_here() is None or deviceless(mesh.devices.flat[0]):
            return None
        shapes = jax.eval_shape(lambda *held: held, windowless(state), batch)
        self.at(self._configured)
        self.phase_passes.restored(self.objective)
        try:
            with stepping.traced_on(mesh, self.stated_links):
                digest = step_digest(
                    self.objective.program_key(), shapes, candidates, mesh, settings.step, self.remat,
                    settings=settings, policy=search_policy(), device=self.phase_passes.device,
                    links=stated_gathers(self.stated_links), examples=stepping.shape.examples)
                return None if digest is None else kept_steps.name(digest, mesh, rung, run=self.run)
        finally:
            self.at(climbed)
            self.phase_passes.restored(self.objective)

    def counted(self, batch: Batch) -> Batch:
        """`batch` as a run drawing its pass count per microbatch steps it (`PhasePasses.sampled`): at its
        cap's one program, each microbatch's count among its rows (`DrawingStep`, `LOOP_PASSES`); as it is
        otherwise, or where it holds its counts already."""
        sampled = self.phase_passes.sampled
        return batch if sampled is None or LOOP_PASSES in batch else loop_passes(batch, [sampled.cap])

    def counted_trials(self, trials: Trials | None) -> Trials | None:
        """`trials` over their batch `counted`, so a profile of the counted program reads the arguments it
        was compiled for (AutoPGLE's `Trials.profiled`)."""
        if trials is not None:
            trials.batch = self.counted(trials.batch)
        return trials

    def unsearched_rung(self, objective: Objective[L, E]) -> None:
        """Put `objective` at the rung the run's remat policy starts a step at where no fit search climbs it
        (`FitPolicy.remat`): a host step's, which streams, priced and compiled alike
        (`dew.training.streaming`), and a lowering's for another GPU: every module recomputed whole under
        "full" (`remat_topmost`), its own otherwise, which "none" and "selective" admit."""
        if self.remat == "full":
            remat_topmost(objective)

    def plan_key(self, batch: Batch) -> tuple[str, Hashable]:
        """Key checkpoints by the input layout and phase program. Drawn pass counts are step inputs."""
        read = {name: value for name, value in batch.items() if name != LOOP_PASSES}
        return batch_layout(read), self.phase_passes.program

    def _resolved(self, stepping: Stepping, batch: Batch) -> Stepping:
        """`stepping` at the split its plan of `batch` takes (`resolved`)."""
        return dataclasses.replace(stepping, shape=self.resolved(stepping.shape, batch))

    def resolved(self, shape: RunShape, batch: Batch) -> RunShape:
        """`shape` at the split its plan of `batch` takes, which every plan, its signature and a step compiled
        ahead read alike: the run's own where it states one (stated, or a window inside an update's), else the
        one a checkpoint states of the step's program (`resume_rung`), else the one the state's closed window
        was laid out at (`RunShape.laid`), which yields to this process's own plan of the step too, the one
        its search made before the state was placed (`planned_unplaced`), else the run's last plan's
        (`RunShape.taken`): another layout's plan binds none of these (row 21277)."""
        held = self.plan_of(batch)
        stated = (held.split if held is not None and (held.policy is None or shape.laid is not None)
                  else None)
        split = next((each for each in (shape.split, stated, shape.laid) if each is not None), shape.taken)
        return dataclasses.replace(shape, split=split)

    def plan_of(self, batch: Batch) -> Plan | None:
        """Where the step over `batch` stands (`_plans`): its own plan, or its layout's rung a resumed
        checkpoint recorded; None where neither."""
        layout, passes = self.plan_key(batch)
        return self._plans.get((layout, passes), self._plans.get((layout, None)))

    def runner(self, stepping: Stepping, planned: Planned, mesh: Mesh) -> CompiledStep:
        """Use the admitted executables directly. Re-entering the jit loses the chosen compiler options."""
        parts = planned.parts(mesh)
        window = planned.split * stepping.settings.accumulation
        count = None if planned.commit is None else WindowCount(window)
        whole = self.whole_program()
        returned: jax.Array | None = None

        def run(current, batch, sampled: bool = False):
            nonlocal returned
            admit_batch(stepping.settings.objective, batch, current.updates,
                        has_device_steps=bool(stepping.device), under=stepping.admitting)
            # A restored window or one from another program may need a different layout.
            donor = None
            if current.inner is None and current.window_size is not returned:
                current, donor = laid_out(current, window)
            with stepping.traced_on(mesh):
                current = held_beside(planned.candidate, current, window, donor)
                moving, frozen = apart(current)
                outputs = []
                moving = planned.dispatch(moving, frozen, batch, parts, count,
                                          sampled=sampled, outputs=outputs)
                stepped = together(moving, frozen)
                returned = stepped.window_size
                return (stepped, *(whole(outputs) if planned.split > 1 else outputs[0]))
        return run

    def loss_shaped(self, stepping: Stepping, schedule: Schedule) -> Stepping:
        """`stepping` whose loss's shape-only trace (`Trainer._loss_shape`) is made once for what decides
        it: the window and split, the objective's rung, the device steps its batch runs (`Stepping.device`,
        by their objects), the trace's context (`options.trace_context`) and the state's and batch's types;
        read again by the run's fit check and its plan's candidates (a
        candidate lowered again past a spilled kernel, `Relowered`, or at its narrow copies). Kept until the
        next plan is made (`_planned`). Row 6320: nine identical traces of one start (LF-PROMO3); the fit
        check's and the plan's were two of a CPU start's. Each trace is kept with
        what it told the `schedule` it ran under, whether a pipeline ran (`Schedule.pipelined`), which a read
        of it tells the schedule it is read under: a stage axis is refused where no pipeline ran
        (`StageLocal.refuse_unpipelined`), and a kept trace runs nothing."""
        traced = self._loss_shapes

        def loss_shape(view, rows, window: int, split: int, *, held=stepping.loss_shape) -> tuple:
            key = (window, split, objective_rung(self.objective), DeviceStep.identity_of(stepping.device),
                   trace_context(), _shaped(view), _shaped(rows))
            if key not in traced:
                before, schedule.pipelined = schedule.pipelined, False
                shapes = held(view, rows, window, split)
                traced[key] = shapes, schedule.pipelined
                schedule.pipelined = before or schedule.pipelined
            shapes, pipelined = traced[key]
            schedule.pipelined = schedule.pipelined or pipelined
            return shapes

        return dataclasses.replace(stepping, loss_shape=loss_shape)

    def _plan_policy(self, policy: tuple, mesh: Mesh) -> tuple:
        return policy, tuple(sorted(placed_figures(mesh, self._calibrated[mesh]).items()))

    @contextlib.contextmanager
    def plan_kept(self, batch: Batch, kept: bool) -> Iterator[None]:
        """Where `kept`, the plans of `batch`'s layout (`_plans`, which a checkpoint states) as they stand
        through a compile of its step at the split of an update another step opened (row 21280,
        `dew.training._fit.FitRun.keyed`): a resume replays each layout's plan, as the run stepped it."""
        layout, _ = self.plan_key(batch)
        held = {key: plan for key, plan in self._plans.items() if key[0] == layout}
        try:
            yield
        finally:
            if kept:
                self._plans = {**{key: plan for key, plan in self._plans.items() if key[0] != layout}, **held}

    def keep_plan(self, key: tuple[str, Hashable], rung: JSON, split: int, policy: tuple | None) -> None:
        """Keep a plan of the step under `key` (`plan_key`: its batch's layout and program, its phase's): this
        process's search's, under its `policy`, else (None) one replayed as a checkpoint's (`contest`)."""
        layout, passes = key
        # This process's plan of the step, in place of a resumed checkpoint's rung for its layout.
        self._plans.pop((layout, None), None)
        self._plans[(layout, passes)] = Plan(rung, split, policy)

    def _search_start(self, stepping: Stepping, state: TrainState, batch: Batch, candidates: Sequence[int],
                      mesh: Mesh, *, examples: int | None = None, unplaced: bool = False
                      ) -> tuple[Path | None, dict[str, JSON], JSON, Path | str | None, tuple]:
        """Where the step's search starts: the plan compiled ahead, else this process's own search, else the
        rung record its key keeps (`recorded_rung`, read only where neither is held), each reused only under
        the policy and link figures that priced it (`search_policy`, `calibrated`, read here; row 21137); with
        where that record is kept and its key (`keep_rung`), the start's source and the policy a plan of it
        is kept under (`keep_plan`). A record of a search that found no plan is that refusal, raised where
        this one is made before its state is placed too (`unplaced`) and it holds still (`past_refusal`)."""
        settings, policy = stepping.settings, search_policy()
        self.calibrated(mesh, stepping, state, candidates)
        plan_policy = self._plan_policy(policy, mesh)
        ahead = None if self.ahead is None else self.ahead.plan
        searched = self.plan_of(batch) if ahead is None else None
        own = searched is not None and searched.policy == plan_policy
        # A checkpoint's plan stating its split (`resume_rung`), the run's own as this process's search is.
        resumed = searched is not None and searched.policy is None and searched.split is not None
        record_path, key, recorded = recorded_rung(self.objective.program_key(), (state, batch), candidates,
                                                   mesh, settings.step, self.remat, settings=settings,
                                                   policy=policy, device=self.phase_passes.device,
                                                   links=placed_figures(mesh, self._calibrated[mesh]),
                                                   consult=ahead is None and not (own or resumed),
                                                   examples=examples)
        recorded = past_refusal(recorded, mesh, record_path, unplaced=unplaced)
        source: Path | str | None = record_path
        if ahead is not None:
            recorded, source = ahead, "the ahead step"
        elif own or resumed:
            assert searched is not None
            recorded = {**record(searched.rung, 'plan'), 'split': searched.split}
            source = "this process's search of the step" if own else "the checkpoint's plan of the step"
        _log.info("the step's search starts %s", searched_from(recorded, source, record_path))
        return record_path, key, recorded, source, plan_policy

    def _planned(self, stepping: Stepping, state: TrainState, batch: Batch,
                 mesh: Mesh, schedule: Schedule, resumed: JSON, trials: Trials | None,
                 frontier: bool, unplaced: int | Restoring | None, provisional: bool,
                 placed: Variables | None = None
                 ) -> tuple[Planned, Produced[StepFlops | None], JSON, Validation, Callable[[], None]]:
        """Plan the step from its saved rung, report its FLOPs and validate the state it keeps."""
        settings = stepping.settings
        replicated = NamedSharding(mesh, P())
        placement = batch_shardings(mesh, batch)
        candidates = splits(stepping.shape.cut, batch, mesh, settings.microbatches, stepping.shape.split)
        stepping = self.loss_shaped(stepping, schedule)

        def lower(split: int, narrow: bool, ns_group: int | None, gathered: bool = False,
                  loop_gathered: bool = False) -> Candidate:
            # Its Newton-Schulz stacks joined, its gathered weights kept and its looped block read gathered
            # as the rung asked (`StepSettings.ns_group`, `.gathered`, `.loop_gathered`).
            grouped = dataclasses.replace(stepping, settings=dataclasses.replace(
                stepping.settings, ns_group=ns_group, gathered=gathered, loop_gathered=loop_gathered))
            return candidate_for(grouped, state, batch, schedule, placement, replicated, split, narrow,
                                 plan=self._plan_traces)

        record_path, key, recorded, source, policy = self._search_start(
            stepping, state, batch, candidates, mesh, examples=stepping.shape.examples,
            unplaced=unplaced is not None and resumed is None)
        # The effort its devices compile its options at (`memory.pipelines`), which its records state as run.
        self.pipelined = self.pipelined and pipelines(mesh.devices.size)
        before = self.current()
        # Where the run stands before this record moves it: the ladder a frontier reads below its plan.
        # Whether the run itself stated a remat policy is the configured run's (`remat_stated`), not one a
        # checkpoint or a saved plan climbed to.
        origin = Rung.of(self.objective, self.xla_defaults, self.narrow, self.ns_group,
                         pipelined=self.pipelined)
        stated = self.remat_stated
        recorded = self._replayable(recorded, str(source), stepping, state.variables)
        self.climb_to(recorded)
        # A checkpoint's or a saved plan's gathered block, which a state holding its runs stacked or a loop
        # stating its own reading reads none of.
        self.loop_gathered = self.stated_gathering(stepping, state.variables)
        self._resumed_rung = None
        if self.current() != before:
            _log.warning("taking the saved plan, from %s", source)
        first = None if recorded is None else record(recorded, 'recorded plan').get('split', 1)
        placed_vars = state.variables if placed is None else placed
        index = candidates.index(first) if isinstance(first, int) and first in candidates else 0
        cold = recorded is None and resumed is None and self.ahead is None
        templated = functools.partial(head_templated, stepping, state, batch, placement, candidates[index])
        start = tiled_start(self.objective, templated) if cold else None
        if start is not None and self._base_rung is not None:
            # Its head starts at its tile, read off its start's loss trace before any step is lowered
            # (`memory.tiled_start`): its search's base, and each later layout's start.
            (tile, fused), (rung, fields) = start, self._base_rung
            self._base_rung = (dataclasses.replace(rung, tile=tile, fused=fused), {
                **fields, 'head_tile': None if tile is None else list(tile), 'head_fused': fused})
        gathered_for = _gather_sizer(self.objective, placed_vars, mesh.devices.size)
        search = FitSearch(
            lower, lambda candidate: step_options(
                self.objective, candidate.micro, candidate.prepared.variables, mesh,
                gathered_for(candidate.copies), hosted=stepping.resting(candidate.shardings)),
            self.objective, mesh, self.xla_defaults, self.narrow, self.ns_group,
            None if self._base_rung is None else self._base_rung[0].tile, resumed,
            remat=self.remat, relaid=settings.diloco is None, contests=stepping.contests, ahead=self.ahead,
            provisional=provisional, stated_remat=stated, executables=self._executables,
            unplaced=0 if callable(unplaced) else unplaced,
            restoring=unplaced if callable(unplaced) else None,
            copies=copies_narrow(settings, state), gathered=self.gathered, loop_gathered=self.loop_gathered,
            pipelined=self.pipelined, tuned=settings.tune_kernels, accumulation=settings.accumulation,
            staged=bool(stepping.staging.sites), token_axes=stream_axes(settings.layout.axis_rules),
            frontier=frontier, links=self._calibrated[mesh], known=self._known)
        self._known = {}
        if search.provisional:
            # Its programs held until a plan is taken in its place, or its run abandons it, even where it
            # refuses (`Unplaced.release`, `dew.training.ahead.LaterPlans`).
            self._settle = functools.partial(search.released_unplanned, settled=True)
        try:
            planned, probes = search.admitted(candidates, index, cold=cold)
        except PlanRefused as refusal:
            # Begun where a record or a checkpoint named, which a search of other shardings may not read.
            refusal.recorded_start = recorded is not None or resumed is not None
            if unplaced is not None:
                keep_refusal(record_path, key, refusal)
            if not search.provisional:
                # A placed search that took no plan keeps none of what it compiled; a provisional one's
                # is released by its owner (`_provisional`).
                search.released_unplanned(None)
            raise
        # The rungs above the plan are read for their memory alone, no device ever running them: offline
        # within a prepare too, as no device run has tuned their programs (`compiling.read_offline`).
        with compiling.read_offline():
            above = search.above(candidates, planned.split) if frontier else None
            below = search.below(candidates, origin, planned.at) if frontier else None
        _log_frontier_probes(above, below)
        # Consume the artifact only after its program was accepted; a refusal leaves it pending.
        self.ahead = search.ahead
        self.at(planned.at)
        trials = Trials(state, batch, owned=False) if trials is None else trials
        planned = self._guided(stepping, planned, mesh, search, trials, lower)
        # Every executable and traced step the search kept but the plan's dropped (row 12131); a provisional
        # search's once a plan is taken in its place (`Unplaced.release`).
        search.released_unplanned(planned)
        # The state the chosen plan holds between steps, its accumulator and copies included; the
        # plan's fit check counted them before any is built (`Candidate.held`).
        validation = stepping.validation(planned.candidate.prepared)
        rung = self.current()
        self.keep_plan(self.plan_key(batch), rung, planned.split, policy)
        named = fingerprint(planned.executable)
        flops = self._counting(recorded, planned.executable, named)
        keep = self._rung_kept(record_path, key, {**rung, 'split': planned.split}, named, flops)
        plan = settled(planned, probes, search, above, below)
        if stepping.staging.read_whole:
            # A transformation given built that kept every layer whole on every stage (`StageLocal.of`).
            plan = {**plan, "layers_whole_for": list(stepping.staging.read_whole)}
        search.told(planned)
        if planned.split != candidates[0]:
            _log.info("the step fits the devices in the plan %s", plan)
        if self._recording_pretrace:
            self._record_pretrace(stepping, state, batch, mesh, placement, planned.split,
                                  gathered_for(planned.candidate.copies), rung)
        else:
            self._last_pretrace = None
        return planned, flops, plan, validation, keep

    def _pretrace_digest(self, stepping: Stepping, state: TrainState, batch: Batch, mesh: Mesh, placement,
                         split: int, target: GpuTarget) -> str | None:
        """The digest a step compiled at `split` is matched by before it is traced (`step_digest`), as every
        start of its run states it: whichever other splits it may plan, and whatever window its state holds
        (`windowless`), which a step builds its own over (`held_beside`). On an accelerator it is the step as
        a run handed it reproduces it for `target` (`ahead.reproducing`), whether a build for absent devices
        states it, a run that keeps its own for its next process, or the start that takes it."""
        settings, on_cpu = stepping.settings, next(iter(mesh.devices.flat)).platform == "cpu"
        placed = as_placed(stepping, windowless(state)), placed_shapes(batch, placement)
        with contextlib.nullcontext() if on_cpu else reproducing(target):
            return step_digest(
                self.objective.program_key(), placed, [split], mesh, settings.step, self.remat,
                settings=settings, device=self.phase_passes.device, links=stated_gathers(self.stated_links),
                device_independent=True, examples=stepping.shape.examples)

    def _record_pretrace(self, stepping: Stepping, state: TrainState, batch: Batch, mesh: Mesh, placement,
                         split: int, gathered: int | None, rung: dict[str, JSON]) -> None:
        sites = tuple("/".join((*site.root, *site.namespace)) for site in stepping.staging.sites)
        self._last_pretrace = _PretraceInfo(
            digest=self._pretrace_digest(stepping, state, batch, mesh, placement, split, gpu_target()),
            gathered=gathered,
            examples=stepping.shape.examples,
            inspection=stepping.settings.inspection is not None,
            sampled_passes=stepping.sampled_passes,
            staging_sites=sites,
            rung=rung,
        )

    @staticmethod
    def _pretraced_candidate(
        stepping: Stepping, state: TrainState, batch: Batch, placement, first: int,
        ahead: AheadOfTime, in_moving: TrainState, in_shardings: TrainState,
        prepare_exe: jax.stages.Compiled | None = None,
    ) -> tuple[Candidate, TrainState]:
        """Reconstruct `Candidate` and `prepared` shapes from a deserialized AOT executable's input avals
        and shardings without re-tracing the step (row 18761)."""
        def laid_out(tree, shard_tree, fallback_tree) -> list:
            # Each leaf's sharding as the executable states it, else the fallback's where it states none.
            laid = jax.tree.structure(tree).flatten_up_to(shard_tree)
            fallbacks = jax.tree.leaves(fallback_tree) if fallback_tree is not None else [None] * len(laid)
            return [fb if sh is None else sh for sh, fb in zip(laid, fallbacks, strict=True)]

        def placed_from(tree, shard_tree, fallback_tree):
            if tree is None:
                return None
            return jax.tree.unflatten(jax.tree.structure(tree), [
                jax.ShapeDtypeStruct(aval.shape, aval.dtype, sharding=sharding)
                for aval, sharding in zip(jax.tree.leaves(tree), laid_out(tree, shard_tree, fallback_tree),
                                          strict=True)])

        def merge_shardings(tree, shard_tree, fallback_tree):
            if tree is None:
                return fallback_tree
            return jax.tree.unflatten(jax.tree.structure(tree), laid_out(tree, shard_tree, fallback_tree))

        base_state = as_placed(stepping, state)
        # Its window, the run's own or its DiLoCo groups' (`TrainState.window`).
        base_shardings = stepping.shardings(dataclasses.replace(
            base_state, compute=in_moving.compute).with_window(in_moving.window))
        prepared = dataclasses.replace(base_state, compute=placed_from(
            in_moving.compute, in_shardings.compute, base_shardings.compute)).with_window(
                placed_from(in_moving.window, in_shardings.window, base_shardings.window))
        shardings = dataclasses.replace(base_shardings, compute=merge_shardings(
            in_moving.compute, in_shardings.compute, base_shardings.compute)).with_window(
                merge_shardings(in_moving.window, in_shardings.window, base_shardings.window))
        copies = {tuple(path): jax.numpy.dtype(dtype_name) for path, dtype_name in ahead.copies}
        fresh = [] if prepared.window is None else window_taken(state.window, prepared.window)[0]
        made = ([] if prepared.compute is None or holds_copies(
            state.compute, copies, prepared.compute.get(GATHERED_COPY)) else [prepared.compute])
        held, built = allocation((made, fresh))
        queued = prefetched_bytes(batch, placement, stepping.shape.prefetch)
        prepared_live = prepared_arg = 0
        if prepare_exe is not None and stepping.device and first > 1:
            prep_mem = compiled_memory(prepare_exe)
            if prep_mem is not None:
                prepared_arg = prep_mem.output // first
                prepared_live = prepared_arg * (first - 1)
        micro = microbatch_shapes(batch, first)
        rows = placed_shapes(batch, placement)
        candidate = Candidate(
            micro, None, copies, shardings, prepared, held + queued, built, None, KernelReport((), ()),
            queued=queued, prepared_live=prepared_live, prepared_arg=prepared_arg,
            resident=resident_on(state, batch), share=_rows_share(rows))
        arguments = _arguments(candidate, rows, stepping.settings.device_mesh)
        return dataclasses.replace(candidate, arguments=arguments), prepared

    def _try_pretrace_ahead(
        self, stepping: Stepping, state: TrainState, batch: Batch, mesh: Mesh, placement,
        candidates: Sequence[int], first, placed_vars: Variables, policy: tuple,
        record_path, key, recorded: JSON, frontier: bool, *,
        unplaced: int | Restoring | None = None, consume: bool = True, agreed_ready: bool = False,
        links: Mapping[str, Link] | None = None,
    ) -> tuple[Planned, Produced[StepFlops | None], JSON, Validation, Callable[[], None]] | None:
        """Load a validated `AheadOfTime` executable without tracing JAX, Rime, or Mosaic when its
        `pretrace_key` matches live inputs, topology, autotune state, links, examples budget, and rung
        (rows 18761, 18790, 18875, 18878, 18879)."""
        ahead = self.ahead
        settings = stepping.settings
        if frontier or pgle_runs() or settings.tune_kernels:
            return None
        if not agreed_ready and not self._agreed_pretrace_ready(stepping):
            return None
        ahead = self.ahead
        assert ahead is not None and ahead.target is not None
        devices = list(mesh.devices.flat)
        on_cpu = bool(devices) and devices[0].platform == "cpu"
        has_sampled = settings.inspection is not None
        has_prepare = (isinstance(first, int) and first > 1
                       and split_preparation(stepping.device, settings.objective))
        resolved_links = self.links(mesh) if links is None else links

        def build_local_choice() -> dict[str, JSON] | None:
            if not (isinstance(first, int) and first in candidates):
                return None
            ahead_target = ahead.target
            assert ahead_target is not None
            scope = contextlib.nullcontext() if on_cpu else handed_ahead(ahead)
            sites = tuple("/".join((*site.root, *site.namespace)) for site in stepping.staging.sites)
            ahead_copies = {path: jax.numpy.dtype(name) for path, name in ahead.copies}
            gathered = layer_gathers(self.objective, placed_vars, mesh.devices.size, copies=ahead_copies)
            with scope:
                live_digest = self._pretrace_digest(stepping, state, batch, mesh, placement, first,
                                                    ahead_target)
                live_key = pretrace_key_for(
                    live_digest, target=ahead_target, devices=devices, mesh_shape=mesh.shape,
                    links=resolved_links, gathered=gathered, inspection=has_sampled,
                    sampled_passes=stepping.sampled_passes, staging_sites=sites,
                    split=first, rung=self.current(), examples=stepping.shape.examples)
                if not ahead.pretrace_admits(live_key, devices=devices, has_sampled=has_sampled,
                                             has_prepare=has_prepare):
                    return None
                assert live_key is not None
                return {
                    "id": _ahead_identity(ahead, has_sampled, has_prepare),
                    "split": first,
                    "key": json.dumps(live_key, sort_keys=True),
                }

        # Compute and vote on local key validation inside `agreed_values` so a rank-local autotune I/O
        # failure propagates to peers instead of stranding them (row 18879); on artifact/split disagreement,
        # drop `self.ahead` so every rank falls back together to one shared live plan (row 18790).
        local_choice, choices = agreed_values("pre-trace key", build_local_choice, lambda choice: choice)
        if local_choice is None or any(choice != local_choice for choice in choices):
            selected = {
                json.dumps({"id": choice.get("id"), "split": choice.get("split")}, sort_keys=True)
                for choice in choices if isinstance(choice, dict)
            }
            if len(selected) > 1:
                self.ahead = None
            return None
        assert isinstance(first, int)
        began = time.perf_counter()
        with owning() as owner, Costs(owner) as costs:
            loaded = self._load_pretraced(ahead, devices, has_sampled, has_prepare, on_cpu)
        seconds = time.perf_counter() - began
        if loaded is None:
            # Actual communicator/memory load refusal on an admitted artifact: retire it and its links so
            # live planning measures fresh links and never retries the rejected binary (rows 18878, 18907).
            self.ahead = None
            return None
        step_exe = loaded["step"]
        in_moving, in_shardings = step_exe.in_avals[0][0], step_exe.input_shardings[0][0]
        if not all(from_every_process(isinstance(in_moving, TrainState)
                                      and isinstance(in_shardings, TrainState))):
            self.ahead = None
            return None
        assert isinstance(in_moving, TrainState) and isinstance(in_shardings, TrainState)
        candidate, prepared = self._pretraced_candidate(
            stepping, state, batch, placement, first, ahead, in_moving, in_shardings,
            prepare_exe=loaded.get("prepare"))
        companions = {role: Companion(None, held) for role, held in loaded.items()}
        rung = self.current()
        planned = Planned(first, candidate, step_exe, None, rung, self.rung_now(),
                          sampled=companions.get("sampled"), commit=companions.get("commit"),
                          prepare=companions.get("prepare"))
        # Land any in-flight checkpoint restore before judging the allocator (matching `FitSearch.fitting`),
        # so live allocator stats include restored model/optimizer bytes without double-counting (row 18907).
        if callable(unplaced):
            unplaced()
            extra, is_placed = 0, True
        else:
            extra, is_placed = (0, True) if unplaced is None else (unplaced, False)
        room = planned.fits(mesh, candidate.held + extra, candidate.built + extra, placed=is_placed)
        if not room.fit:
            self.ahead = None
            return None
        validation = stepping.validation(prepared)
        named = fingerprint(step_exe)
        flops = self._counting(recorded, step_exe, named)
        write_rung = self._rung_kept(record_path, key, {**rung, 'split': first}, named, flops)
        if consume:
            self.ahead = None
            self.keep_plan(self.plan_key(batch), rung, first, policy)
            keep = write_rung
        else:
            def keep() -> None:
                self.keep_plan(self.plan_key(batch), rung, first, policy)
                write_rung()
        plan = self._loaded_plan(ahead, planned, mesh, room, extra, seconds, costs)
        return planned, flops, plan, validation, keep

    @staticmethod
    def _loaded_plan(ahead: AheadOfTime, planned: Planned, mesh: Mesh, room: Room, extra: int,
                     seconds: float, costs: Costs) -> dict[str, JSON]:
        """The file describes its builder's search. This run loaded one candidate,
        under its own allocator and with no trace or compile to charge to it."""
        probe = Probe.read(planned.split, planned.candidate, planned.rung, room.fit, room.headroom,
                           planned.judged, planned.candidate.held + extra)
        probe = dataclasses.replace(probe, ahead=True, compile_seconds=seconds, spent=costs.elapsed,
                                    admitted=room.admitted, commit=room.commit, prepare=room.prepare,
                                    beside=None if room.admitted is None else room.admitted[1])
        plan = planned.record()
        if isinstance(ahead.plan, dict):
            for name in ("kernels", "autotuned", "layers_whole_for"):
                if name in ahead.plan:
                    plan[name] = ahead.plan[name]
        return {**plan, "probes": [probe.record()], "pool": pool_record(local_devices(mesh))}

    @staticmethod
    def _load_pretraced(
        ahead: AheadOfTime, devices: list, has_sampled: bool, has_prepare: bool, on_cpu: bool,
    ) -> dict[ProgramRole, jax.stages.Compiled] | None:
        """Deserialize an admitted AOT step and companions via `AheadOfTime.load_pretraced` under
        `agreed_values` (rows 18939, 18941)."""
        scope = contextlib.nullcontext() if on_cpu else handed_ahead(ahead)

        def load_admitted() -> dict[ProgramRole, jax.stages.Compiled] | None:
            refusals: list[Exception] = []
            return ahead.load_pretraced(
                devices=devices, has_sampled=has_sampled, has_prepare=has_prepare,
                load_exe=lambda exe, devs: admitted_or_missed(lambda: exe.loaded(devs), refusals))

        with scope:
            loaded_bundle, loaded_ok = agreed_values(
                "pre-trace ahead load", load_admitted, lambda bundle: bundle is not None)
        return loaded_bundle if loaded_bundle is not None and all(loaded_ok) else None

    def _replayable(self, recorded: JSON, source: str, stepping: Stepping, variables) -> JSON:
        """`recorded`, a saved plan (an ahead step's, a checkpoint's), where this run may take it; None, its
        search afresh from where the run was configured, where its recomputation contradicts the run's
        (`remat_admits`), or where it reads a looped block gathered that this run's state cannot, holding
        its runs stacked or reading every weight replicated."""
        if recorded is None:
            return None
        plan = record(recorded, 'plan')
        if not remat_admits(self.objective, plan, self.remat):
            _log.warning("the saved plan, from %s, recomputes otherwise than the run's remat %r asks; "
                         "searching its own", source, self.remat)
            return None
        if plan.get('loop_gathered') is True and not self._may_gather(stepping, variables):
            if self.ahead is not None and recorded is self.ahead.plan:
                # An executable given ahead, which no search of this run can take in its place.
                raise ValueError("the step compiled ahead gathers its looped block, which this run's "
                                 "layout does not gather. Compile it ahead under this run's layout")
            _log.warning("the saved plan from %s gathers a block this layout does not gather. "
                         "Searching this run's own layout", source)
            return None
        return recorded

    def _guided(self, stepping: Stepping, planned: Planned, mesh: Mesh, search: FitSearch, trials: Trials,
                lower: Callable[[int, bool, int | None, bool, bool], Candidate]) -> Planned:
        """`planned` guided under AutoPGLE where the process asks it (`pgle_runs`, `Planned.guided`): its
        profiled runs over `trials` and the step lowered again (`lower`), as it is otherwise."""
        if not (runs := pgle_runs()):
            return planned
        run = self.runner(stepping, planned, mesh)
        lowered = functools.partial(lower, planned.split, planned.at.narrow, planned.at.ns_group,
                                    planned.at.gathered, planned.at.loop_gathered)

        def relower() -> Candidate:
            # Lowered again as the plan's step was: its commit in its own program where it has none apart.
            with stepping_whole() if planned.commit is None else contextlib.nullcontext():
                return lowered()

        unguided, replaced = planned.candidate.lowered, planned.executable
        asked = search.compiled_key(unguided, planned.options)
        planned = planned.guided(trials.profiled(run, planned, mesh, runs), runs, mesh, relower)
        if planned.executable is not replaced:
            # The guided executable in the unguided one's place, as JAX's jit keeps its program's under
            # AutoPGLE: the one the run steps, the unguided one freed with the search and the step kept
            # for a refit. An empty profile replaces nothing, and every kept lowering stays.
            self._executables.hold(asked, planned.executable, code_bytes(planned.executable))
            forget(unguided)
        return planned

    def counting(self, interval: Interval, *, host: bool) -> Interval:
        """`interval`, a fit's first, which its host steps (`host`) count the programs they compile past
        their startup passes in from here on (`HostRun`, `Interval.step_misses`, zero at its start); a fit
        whose steps are no host's counts none."""
        self._counted = interval if host else None
        interval.step_misses = 0 if host else None
        return interval

    def prepared_host(self, stepping: Stepping, state: TrainState, batch: Batch) -> HostStartup:
        """A fresh host step's startup over `state`'s and `batch`'s shapes (`_compile_host`), nothing placed:
        what a build host compiles to warm the shared cache (`dew.training.ahead.prepare_host_step`)."""
        self._compile_host(stepping, state, batch)
        assert self.host_startup is not None, "a host step's compile runs its startup pass"
        return self.host_startup

    def _compile_host(self, stepping: Stepping, state: TrainState, batch: Batch) -> HostRun:
        """The host step over `state` and `batch` (`_host_run`), its startup run before its first step: each
        of its steps' bodies, a sampled step's as well where the run inspects (`HostRun.startup`)."""
        from dew.distributed.host import transfer

        # A host step compiles at XLA's default effort (`HostExecution.step_options`), as its records state.
        self.pipelined = False
        run, held, cpu_batch = self._host_run(stepping, state, batch, stepping.settings.device_mesh, transfer)
        with stepping.traced_on(stepping.settings.state_mesh):
            passes = [run.startup(held, cpu_batch, sampled) for sampled in run.bodies]
        self.host_startup = HostStartup.joined(passes)
        return run

    def _guided_host(self, stepping: Stepping, run: HostRun, state: TrainState, batch: Batch,
                     trials: Trials | None, runs: int) -> None:
        """Under JAX's AutoPGLE, `run`'s steps profiled `runs` times on a trial (`trials`', or a copy of
        `state` beside it, in host memory: `Trials.profiled_programs`), after its startup, as a device plan
        is profiled before its run (`Planned.guided`); each program they ran on the accelerator compiled
        again guided by the profile (`guided_compile`) and run in its executable's place
        (`OuterProgram.guided`), so the run's steps run the guided programs and compile nothing. An empty
        profile, a backend XLA profiles none of, guides nothing. Its count is the startup's record
        (`HostStartup.pgle`)."""
        accelerator = {device.platform for device in stepping.settings.device_mesh.devices.flat} - {"cpu"}

        def on_accelerator(executable: jax.stages.Compiled) -> bool:
            return any(device.platform in accelerator
                       for sharding in (*jax.tree.leaves(executable.input_shardings),
                                        *jax.tree.leaves(executable.output_shardings))
                       for device in sharding.device_set)

        trials = Trials(state, batch, owned=False) if trials is None else trials
        # The trial steps a window of its own: the one built with the step stays the run's first step's
        # (`HostRun.windowed`), which then traces nothing (row 8503).
        kept = run.empty
        run.empty = None if kept is None else jax.tree.map(lambda leaf: leaf.copy(), kept)
        try:
            profile, ran = trials.profiled_programs(run, runs, on_accelerator)
        finally:
            run.empty = kept
        guided = ran if profile else []
        for program, executable, lowered, relower in guided:
            program.guided(executable, guided_compile(lowered, program.options, profile, relower))
        assert self.host_startup is not None, "a host step's compile runs its startup pass"
        self.host_startup = self.host_startup._replace(
            pgle={"runs": runs, "bytes": len(profile), "programs": len(guided)})
        # Zero included: an empty profile (a backend XLA profiles none of) guides nothing, said so.
        _log.info("AutoPGLE's profile of a host step's %d trial steps (%d bytes) guided %d of its %d "
                  "accelerator programs", runs, len(profile), len(guided), len(ran))

    def _lowered_host(self, stepping: Stepping, state: TrainState, batch: Batch, target: str | GpuTarget
                      ) -> list[tuple[str, jax.stages.Lowered]]:
        """The host step's programs lowered for a GPU of the CUDA `target` this host is not (`lower_for`):
        built as `_compile_host` builds it, under the target's choices (`generation.assumed`) and over an
        abstract mesh of its devices (`gpu_mesh`) where its realizations run, its companion this host's CPUs,
        each program its steady steps call lowered and none compiled (`HostRun.lowered`)."""
        settings = stepping.settings
        # Shapes alone, a placed state's too: a lowering builds nothing (a window an array state's first
        # step would build among it).
        state, batch = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype),
                                    (state, batch))
        with assumed(target):
            accelerator = gpu_mesh(settings.device_mesh, target)
            run, held, cpu_batch = self._host_run(stepping, state, batch, accelerator, PLACED_AS_CALLED)
            # The frozen trees beside the target's devices, as beside this host's (`execution.resident`).
            variables = run.placement.variables
            for path in run.frozen:
                variables = placed_at(variables, path, jax.tree.map(
                    lambda held: NamedSharding(accelerator, held.spec, memory_kind=held.memory_kind),
                    at_path(variables, path)))
            run.placement = dataclasses.replace(run.placement, variables=variables)
            with stepping.traced_on(settings.state_mesh):
                return run.lowered(held, cpu_batch, (cuda_lowering(),))

    def _host_run(self, stepping: Stepping, state: TrainState, batch: Batch, accelerator: Mesh | AbstractMesh,
                  moved: Callable) -> tuple[HostRun, TrainState, Batch]:
        """The host step over `state` and `batch`, its realizations on `accelerator`: the run, the state its
        startup steps from (with the window its first step builds) and the batch on its CPU companion, placed
        there by `moved` (`transfer`, or `PLACED_AS_CALLED` for a batch of shapes, a lowering's). It runs at
        the rung its remat policy starts a step at, no search climbing it (`FitPolicy.remat`): every module
        recomputed whole under "full" (`remat_topmost`), the run's own otherwise, which "none" and "selective"
        admit."""
        settings = stepping.settings
        self.unsearched_rung(self.objective)
        from dew.training.execution import HostExecution, frozen_trees, stack_sites
        cpu = settings.state_mesh
        sites = stack_sites(self.objective, state.variables)
        split = stepping.shape.split or 1
        cpu_batch = moved(batch, batch_shardings(cpu, batch))
        plan_key = (self.objective, settings.layout, accelerator, cpu, sites, stepping.device, split)
        if self._host_plan is not None and self._host_plan.key == plan_key:
            execution = self._host_plan.execution
        else:
            execution = HostExecution(
                self.objective, settings.layout, accelerator, cpu, sites,
                device=stepping.device,
                gathered=layer_gathers(self.objective, state.variables, accelerator.size),
                split=split)
            execution.admits_split_batch(cpu_batch, state.updates)
        # The batch read in the split the run states (no plan chooses one: the step is the host's), its window
        # that many microbatches an update times the run's accumulation, as a device step's (`step_program`).
        window = split * settings.accumulation
        with stepping.traced_on(cpu) as schedule:
            micro = microbatch_shapes(cpu_batch, split)
            _, shapes, records, _ = stepping.loss_shape(state, micro, window, split)
            stepping.staging.refuse_unpipelined(schedule, self.objective)
            prepared = window_shapes(state, micro, shapes, records, window=window, split=split,
                                     objective=self.objective, sampled=stepping.sampled_passes)
            placement = stepping.shardings(prepared)
            frozen = tuple(path for path, _, _ in frozen_trees(state.variables, sites))
            # Its step's body, and where the run inspects, a sampled step's (`Trainer.inspection`): the
            # one whose commit summarizes what it inspects, its forward differentiating the watched
            # outputs' probes beside its parameters (`HostExecution`), as a device run's sampled step.
            bodies = {
                sampled: stepping.transaction(shapes, split, sampled=sampled).step(
                    realize=execution.realize, host=True, frozen=frozen)
                for sampled in ((False, True) if settings.inspection is not None else (False,))}
        # A state of shapes alone (a build host's, warming the shared cache: `dew.training.ahead
        # .prepare_host_step`) holds its window's shapes.
        concrete = not isinstance(jax.tree.leaves(state.variables)[0], jax.ShapeDtypeStruct)
        # The window a run's first step builds (`builds_window`), built here, with the step: its first
        # step reads it as built, compiling and tracing nothing (`executable_only`).
        empty = None
        if prepared.window is not None and state.window is None:
            empty = allocated_window(prepared.window, placement.window) if concrete else prepared.window
        run = HostRun(stepping, bodies, placement, prepared, split, window, empty,
                      whole_step_program(self.objective), frozen, execution=execution)
        run.counted = lambda: self._counted
        win_size = (jax.device_put(np.int32(window)) if concrete
                    else jax.ShapeDtypeStruct((), np.dtype(np.int32),
                                              sharding=getattr(state.window_size, "sharding", None)))
        held = state if empty is None else dataclasses.replace(
            state, accumulation=empty, window_size=win_size)
        return run, held, cpu_batch

    # ------------------------------------------------------------------ The loop
    # ------------------------------------------------------------------
