"""The step a fit search lowers at each candidate (`dew.training.planning.FitSearch`): the loss traced
once for its shapes and the narrow copies it reads (`prepared_for`), the state its window of microbatches
pools, its program over one microbatch (`step_program`), lowered, with what the fit check holds beside it
(`candidate_for`), and the same step lowered for a GPU this process lacks (`lowered_for`). The trainer
reads each one's (`StepCompiler._planned`)."""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import functools
import json
import logging
import operator
import threading
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

from dew import _cache, newton_schulz
from dew._devices import cuda_lowering, deviceless
from dew._records import scoped
from dew.batch import CLOSES_WINDOW, Batch, loop_passes_given
from dew.data.dataset import Stage
from dew.data.pipeline import DeviceStep
from dew.distributed.batches import PREFETCH_DEPTH, batch_shardings, prefetched_bytes
from dew.distributed.placement import (
    Placement,
    Validation,
    allocation,
    device_bytes,
    placed_bytes,
    placed_shapes,
)
from dew.held_updates import holds_back
from dew.mesh import bound_rules
from dew.nn.backbones.decoder_block import forward_module_key
from dew.nn.backbones.loop_gathering import planned_gathering
from dew.nn.kernels.generation import Route, assumed, gpu_mesh
from dew.nn.kernels.options import (
    compiler_options,
    held_context,
    held_until_release,
    known_program_key,
    laid_lowering,
    owned_program,
    program_key,
    trace_context,
)
from dew.nn.kernels.targets import GpuTarget
from dew.nn.programs import calls_the_host, traced_as
from dew.nn.protocols import GATHERED_COPY
from dew.nn.residuals import keeping_gathered
from dew.nn.sharding import Link, Schedule, handed_spec, spread_axes, spread_over, stacked_axes, stored_at
from dew.objectives.base import head_fused_of, head_tile_of
from dew.objectives.drawn import owner_kept, owning
from dew.objectives.lm.chunked import head_products
from dew.state import Count, TrainState, apart, taken, together
from dew.telemetry.instrumentation import Origins, entry_weights
from dew.training._lowering import Routed, kernel_report, routed
from dew.training._windows import window_shapes
from dew.training.ahead import stepping_whole, whole_steps
from dew.training.candidate import Candidate
from dew.training.diloco import group_of
from dew.training.distributed import microbatch, microbatch_shapes
from dew.training.memory import (
    at_effort,
    layer_gathers,
    local_devices,
    resident_on,
    rung_record,
    step_options,
    unlimited,
)
from dew.training.model_flops import batch_consumed, batch_tokens, model_inputs
from dew.training.narrow import (
    HandedCopies,
    at_copies,
    dict_keys,
    forward_copies,
    handed_in,
    holds_copies,
    narrow_copies,
    projected_anew,
    state_reads,
    stored_root,
)
from dew.training.planning import splits
from dew.training.repricing import Contests
from dew.training.stages import StageLocal
from dew.training.staging import fetched_state
from dew.training.transaction import (
    COMMIT_FIELDS,
    Committed,
    PassesProgress,
    Transaction,
    outcome,
    pooled_by_mean,
    refuse_unpassed_progress,
)

if TYPE_CHECKING:
    import optax

    from dew.distributed.placement import Layout
    from dew.objectives.base import Objective
    from dew.optim import OptimConfig
    from dew.training.diloco import DiLoCo
    from dew.training.inspection import Inspection


class TracedOn(Protocol):
    """What a traced step reads from context, on `mesh`, with the links of the axes it measured, none by
    default (`Trainer._traced_on`)."""

    def __call__(self, mesh: Mesh | AbstractMesh, links: Mapping[str, Link] | None = None, /
                 ) -> contextlib.AbstractContextManager[Schedule]: ...


@dataclasses.dataclass(frozen=True)
class RunShape:
    """How a fit's batches are cut and counted, which every compile of its step reads: the rows the batches it
    reads hold, each phase's (`rows`, `Loader.batches`), whether a rollout makes each step's batch of the one
    read (`made`), the batches it prefetches (`prefetch`), the examples clock
    it runs on (`examples`, `clocked`), the stages of its batch ramp and the steps each begins at (`ramp`,
    `stage_starts`), the microbatches a step's batch is read in once decided (`split`: a split the run or its
    ramp states, or a state's window inside an update), those its last plan took (`taken`,
    `Trainer._took`), which bind no other layout's plan (row 21277: a resume of two layouts' plans compiled
    the second at the first's split), those a resumed or handed state's closed window was laid out at
    (`laid`, `dew.training._windows.resumed_stepping`), which bind no plan, and the updates its optimizer
    was built for (`updates`). A fit holds one, each part replaced as the run decides it; the device steps
    its batches run are their phases' (`PhasePasses.devices`)."""

    rows: tuple[int, ...] | None = None
    prefetch: int = PREFETCH_DEPTH
    examples: int | None = None
    ramp: tuple[Stage, ...] = ()
    stage_starts: frozenset[int] = frozenset()
    split: int | None = None
    taken: int | None = None
    laid: int | None = None
    updates: int | None = None
    made: bool = False

    @property
    def decided(self) -> int | None:
        """The microbatches the run reads a step's batch in as decided: its split, else its last plan's."""
        return self.split if self.split is not None else self.taken

    @property
    def windowed(self) -> int | None:
        """The microbatches of the window the run's state holds: as decided (`decided`), else, before its
        first plan is taken, the one its window was laid out at (`laid`)."""
        return self.decided if self.decided is not None else self.laid

    @property
    def cut(self) -> tuple[int, ...] | None:
        """The rows a split cuts, each phase's batch's (`rows`); None where a rollout makes the step's
        batches, whose own rows a plan reads off the batch it plans over (`dew.training.planning.splits`)."""
        return None if self.made else self.rows

    @property
    def microbatch(self) -> int | None:
        """The rows of the least microbatch a step of the run reads (its least phase's batch over its split),
        over every data share, which its evaluations score a validation batch a part at a time in
        (`dew.training.evaluation.Evaluator.microbatch`); a rollout's reads whole, which no split cuts; None
        until both are known."""
        if self.rows is None or not (split := self.windowed):
            return None
        return min(self.rows) // (1 if self.made else split)


@dataclasses.dataclass(frozen=True)
class StepSettings[LossT, EffectsT]:
    """What a run states of the step it compiles, as its trainer holds it when it compiles
    (`Trainer._settings`): its objective, its optimizer once built (`optimizer`), its layout and device
    mesh, the steps a commit pools (`accumulation`), a custom step, its loss scaler, DiLoCo, whether it
    tunes its kernels, its inspection, the microbatches a pipelined step feeds, whether its steps record
    what they read, the CUDA generation its first step lowers for in place of compiling it (`lower_for`),
    where a CPU-owned run keeps its state (`state_mesh`, the device mesh otherwise) and whether its steps skip
    one that is not finite (`skip_nonfinite`)."""

    objective: Objective[LossT, EffectsT]
    built_optimizer: optax.GradientTransformation | None
    layout: Layout
    device_mesh: Mesh
    accumulation: int
    step: Callable | None
    dynamic_scale: bool
    diloco: DiLoCo | None
    tune_kernels: bool
    inspection: Inspection | None
    microbatches: int
    record: bool
    lower_for: str | GpuTarget | None
    state_mesh: Mesh
    skip_nonfinite: bool = False
    """Whether a step with no loss scale that is not finite is skipped (`Trainer(skip_nonfinite=)`),
    else taken as formed (`Transaction.skip`)."""
    ns_group: int | None = None
    """The stacks of one shape the step's Newton-Schulz joins at a time where the run states none, its plan's
    (`dew.newton_schulz.released`, `FitSearch`'s release): None joins them all."""
    optimizer_source: OptimConfig | optax.GradientTransformation | None = None
    """What the run's optimizer was made from: its config (`OptimConfig`), which states its code by the
    classes it holds, or the transformation a run handed in, whose code its functions are
    (`dew.training.rungs`)."""
    gathered: bool = False
    """Whether the step keeps each layer's gathered compute weights from its forward for its backward and
    recompute (`dew.nn.residuals.keeping_gathered`), its plan's choice (`Rung.gathered`): gathered once a
    step, not again in the recompute (row 14441)."""
    loop_gathered: bool = False
    """Whether the step's looped decoder reads its block gathered once, its plan's choice
    (`Rung.loop_gathered`, `dew.nn.backbones.loop_gathering.planned_gathering`): its gradient reduced once a
    layer, not once a pass (row 15418)."""

    @property
    def optimizer(self) -> optax.GradientTransformation:
        """The optimizer a step commits with, once the run built it over its length."""
        if self.built_optimizer is None:
            raise ValueError("an OptimConfig is built over the run's length, which only fit(steps=...) gives")
        return self.built_optimizer

    @property
    def host_master(self) -> bool:
        """Whether the host holds the variables themselves (a CPU-owned run)."""
        return "variables" in self.layout.host


@dataclasses.dataclass(frozen=True)
class Stepping[LossT, EffectsT]:
    """The phase's immutable inputs and the trainer operations needed to lower one candidate."""

    settings: StepSettings[LossT, EffectsT]
    step_key: Callable[[], Hashable | None]
    shardings: Callable[[TrainState], Placement[TrainState]]
    loss_shape: Callable[..., tuple]
    staging: StageLocal
    sampled_passes: bool
    device: tuple[DeviceStep, ...]
    traced_on: TracedOn
    shape: RunShape
    validation: Callable[[TrainState], Validation]
    admitting: _cache.Carried
    contests: Contests = dataclasses.field(default_factory=Contests)
    """The contests the fit running the step admits of its plans (`dew.training.contest.admitted`)."""
    """The trace states the compile this step is made in stood in (`_cache.carried`), which every admission
    of its batches is made under (`dew.training.compiler.admit_batch`): its compile's, its AutoPGLE trial's
    inside the search, and each call's after, whatever the caller holds then, so its verdict's program is
    compiled once."""

    def resting(self, shardings: Placement[TrainState] | None) -> Mapping[str, object]:
        """The host fields a commit fetches and stores, by their actual leaf placements."""
        return {} if shardings is None else {
            name: getattr(shardings, name) for name in COMMIT_FIELDS if name in self.settings.layout.host}

    def transaction(self, shapes, split: int, *, sampled: bool = False, separate: bool = False,
                    copies: dict | None = None, shardings: Placement[TrainState] | None = None,
                    once: frozenset[tuple[str, ...]] = frozenset()) -> Transaction:
        """The host, device and separate commit all apply one update policy. `once` are the copies one
        narrowing read reads once (`Reads.once`), whose gradients the step takes at them (`at_copies`)."""
        settings = self.settings
        return Transaction(settings.objective, settings.optimizer, split * settings.accumulation, shapes,
                           copies, split=split, record=settings.record, examples=self.shape.examples,
                           inspection=settings.inspection if sampled else None, skip=settings.skip_nonfinite,
                           apart=separate, resting=self.resting(shardings), calls=self.sampled_passes,
                           tables=self.staging.tables,
                           placed=None if shardings is None else shardings.variables["params"],
                           handed=None if shardings is None else handed_in(shardings.compute,
                                                                           shardings.variables["params"]),
                           copy_gradients=at_copies(once, copies or {}, window=split * settings.accumulation,
                                             scaled=settings.dynamic_scale, apart=separate))

    def fetched(self, current, shardings):
        """Custom steps read every field up front. The transaction fetches its own commit fields."""
        layout = self.settings.layout
        early = [name for name in layout.host if self.settings.step is not None or name not in COMMIT_FIELDS]
        return fetched_state(current, shardings, early, layout=layout)


KEPT_CANDIDATES = 32
"""The traced steps a process keeps for a trainer built anew to read (`candidate_for`), the latest: each
holds its lowered module, the step's inputs (its batch, its state) as shapes, though the module may hold
constants of its own, and its live module keys JAX's loaded executable of it, its device code included,
until `dew.nn.kernels.options.release` drops them (`_Kept`). A fit's ladder traces up to 15 (a streamed
decoder's layout choice on stand-in H100s, row 8411), so 32 keep two fits' whole, a resumed or refit run's,
where 4 kept none and each fit traced its ladder again."""


class _Traced(NamedTuple):
    """A kept step's trace (`_candidate`'s untuned one) and the routes its dispatches reported as it traced:
    what lowers the step again, its routes reported over the new lowering (`kernel_report`)."""

    traced: jax.stages.Traced
    routes: tuple[Route, ...]


class _Held(NamedTuple):
    """A kept step (`_CANDIDATES`): its candidate, and its trace where keeping it keeps no device buffer
    (`_bufferless`), which it keeps once its lowering is let go (`_LOWERABLE`)."""

    candidate: Candidate
    traced: _Traced | None


type PlanTraces = dict[Hashable, tuple[Candidate, _Traced]]
"""Detached step traces for the compiler options of a single fit search."""


_CANDIDATES: collections.OrderedDict[Hashable, _Held] = collections.OrderedDict()
_BY_PROGRAM: dict[Hashable, set[Hashable]] = {}
"""The keys of the kept steps (`_CANDIDATES`) by their program (`program_key`), read as each is kept, so a
program let go drops its steps without reading any other's (`forget_program`)."""
_BY_LOWERING: dict[int, Hashable] = {}
"""The key of each kept step by its lowering's identity (`forget_unplanned`)."""
_KEEPING = threading.Lock()
type _Made = list[tuple[Hashable, weakref.ref[jax.stages.Lowered]]]
_MADE: contextvars.ContextVar[_Made | None] = _cache.untraced(
    contextvars.ContextVar("made_steps", default=None))
"""The steps kept while `keeping_last` runs, its caller's, each its key and the lowering it kept there (an
equal step another thread compiles may replace it): no trace reads it (`untraced`)."""
_LOWERABLE: collections.OrderedDict[Hashable, tuple[Candidate, _Traced]] = collections.OrderedDict()
"""The kept steps whose lowerings were let go (`forget_unplanned`, `forget_program`), the latest
`KEPT_CANDIDATES`, each its candidate without its program and its trace: a candidate an equal trainer asks for
again lowers it from its trace (`candidate_for`), tracing nothing. A trace holds its program's IR, its
arguments' types and the host constants its lowering held in its module too, never a device array
(`_bufferless`), so no executable or device buffer outlives its step's release (row 12131)."""


def _bufferless(traced: _Traced) -> bool:
    """Whether keeping `traced` keeps no device buffer: none of the values its trace captured
    (`closure_convert`'s constants) is a device array, and its program calls the host nowhere
    (`calls_the_host`), whose function may hold one no constant names (an Optax update's
    `jax.pure_callback`), in a branch another platform takes among them (`jax.lax.platform_dependent`),
    which a lowering for this one holds none of. A host array among its constants (a NumPy value, which JAX
    holds as a `TypedNdArray` as it traces, as a training step's trace does) is no buffer of a device's: the
    lowering kept in its place held it in its module too."""
    constants, _ = traced.traced.closure_convert()
    if any(isinstance(leaf, jax.Array) for leaf in jax.tree.leaves(constants)):
        return False
    return not calls_the_host(traced.traced.jaxpr.jaxpr)


def _kept(key: Hashable, candidate: Candidate, traced: _Traced | None) -> None:
    """Keep `candidate` under `key` and its indexes, with its trace where keeping it keeps no device buffer
    (`_bufferless`), under `_KEEPING`, the oldest past `KEPT_CANDIDATES` let go."""
    _dropped(key)
    _LOWERABLE.pop(key, None)
    lowerable = traced is not None and _bufferless(traced)
    _CANDIDATES[key] = _Held(candidate, traced if lowerable else None)
    if (made := _MADE.get()) is not None:
        made.append((key, weakref.ref(candidate.lowered)))
    _BY_PROGRAM.setdefault(program_key(candidate.lowered), set()).add(key)
    _BY_LOWERING[id(candidate.lowered)] = key
    while len(_CANDIDATES) > KEPT_CANDIDATES:
        _dropped(next(iter(_CANDIDATES)))


def _dropped(key: Hashable, *, lowerable: bool = False) -> None:
    """Let the step kept at `key` go, with its indexes, under `_KEEPING`; nothing where none is kept. Its
    trace stays where `lowerable` (`_LOWERABLE`, the latest `KEPT_CANDIDATES`), detached from its lowering
    (`_detached`): a step let go for its executables, whose trace then holds none."""
    held = _CANDIDATES.pop(key, None)
    if held is None:
        return
    candidate, traced = held
    program = known_program_key(candidate.lowered)
    keys = _BY_PROGRAM.get(program, set())
    keys.discard(key)
    if not keys:
        _BY_PROGRAM.pop(program, None)
    _BY_LOWERING.pop(id(candidate.lowered), None)
    if lowerable and traced is not None and not owning(key):
        _LOWERABLE[key] = _replay(candidate, traced)
        while len(_LOWERABLE) > KEPT_CANDIDATES:
            _LOWERABLE.popitem(last=False)


def keeping_last[T](make: Callable[[], T], kept: Callable[[T], jax.stages.Lowered | None]) -> T:
    """`make()`, every step it kept (`_kept`) but the one whose lowering `kept` reads off its value let go
    (`_dropped`, its trace kept to lower it again): a lowering its launches' refusals replaced, a relowering
    after a spill, whose module holds every kernel's, gigabytes a step of a large model's, which no reader
    asks again; the one it leaves counted its caller's, where one keeps the steps it makes too. A step
    another thread kept at one of its keys since (an equal trainer's compile) is that thread's to keep."""
    made: _Made = []
    last = None
    try:
        with scoped(_MADE, made):
            value = make()
            last = kept(value)
        return value
    finally:
        # Every step it made let go where it raised, past its block: an outer one's (`_MADE`) takes the last.
        with _KEEPING:
            for key, published in made:
                held = _CANDIDATES.get(key)
                if held is None or held.candidate.program is not published():
                    continue
                if last is None or held.candidate.program is not last:
                    _dropped(key, lowerable=True)
                elif (outer := _MADE.get()) is not None:
                    outer.append((key, published))


def _replay(candidate: Candidate, traced: _Traced) -> tuple[Candidate, _Traced]:
    """The program's trace without its lowering or any executable the lowering keeps."""
    return dataclasses.replace(candidate, program=None), traced._replace(traced=_detached(traced.traced))


def _detached(traced: jax.stages.Traced) -> jax.stages.Traced:
    """`traced` over a jaxpr of its own, equal to its own, which lowers to the same program and holds none of
    the executables compiled from `traced`'s lowerings: JAX keeps a lowering, and with it every executable
    compiled from it, for as long as the jaxpr it lowered lives (its lowering cache, `pjit._pjit_lower`, is
    keyed by the jaxpr object), so a trace kept over that jaxpr would keep them past the step's release."""
    return traced_as(traced, traced.jaxpr.replace())


class _Kept:
    """The kept traced steps as the process releases its programs (`options.held_until_release`, registered
    as the first is kept): each dropped with the executables their lowerings key, its trace too."""

    def released(self) -> None:
        with _KEEPING:
            _CANDIDATES.clear()
            _BY_PROGRAM.clear()
            _BY_LOWERING.clear()
            _LOWERABLE.clear()


_KEPT = _Kept()


def _shaped(tree) -> Hashable:
    """`tree`'s structure and each leaf's abstract value and placement (an array's, a NumPy array's, a
    shape's, a scalar's beside its type, which tells True from 1), or the leaf itself where it is none."""
    def leaf(value) -> Hashable:
        if isinstance(value, jax.Array | jax.ShapeDtypeStruct | np.ndarray | np.generic | bool | int | float
                      | complex):
            aval = jax.typeof(value)
            return type(value), aval.shape, aval.dtype, aval.weak_type, getattr(value, "sharding", None)
        return value
    leaves, structure = jax.tree.flatten(tree)
    return structure, tuple(map(leaf, leaves))


def _shapes(tree):
    """`tree` with each array leaf as its shape, dtype and placement, as a kept step holds a batch it
    traced over and none of its values."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(np.shape(leaf), leaf.dtype,
                                                          sharding=getattr(leaf, "sharding", None))
                        if hasattr(leaf, "dtype") else leaf, tree)


def as_placed[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState) -> TrainState:
    """`state`'s shapes as the run places it (`Stepping.shardings`), whether placed yet or not: what a fit
    check and a plan's candidates prepare and trace over alike (row 12465). As it is where its placement
    lays it out otherwise (a CPU-owned run's frozen layers, which the step stacks)."""
    shardings = stepping.shardings(state)
    if jax.tree.structure(shardings) != jax.tree.structure(state):
        return state
    return placed_shapes(state, shardings)


def copies_narrow(settings: StepSettings, state: TrainState) -> bool:
    """Whether a narrow rung's step over `state` under `settings` reads narrow copies at all: none where its
    loss is scaled, nor under DiLoCo, whose groups read their own parameters, which no copy shadows, nor in
    a custom step, which traces no loss to read its casts from (train 1437), nor where the device or the
    state reads none (`narrow_copies`). The same on every process (its settings, its backend and its
    state's collections), so a search may read a rung and its copy-free form as one."""
    return (settings.step is None and not settings.dynamic_scale and settings.diloco is None
            and narrow_copies(state))


def step_weights(executable: jax.stages.Compiled) -> Origins:
    """The origins of the entry parameters of a compiled program of a step's plan (`entry_weights`,
    `Planned.inventory`), read off the arguments it traced in their layout (`Planned.dispatch`): a step's,
    sampled or not, the state apart from its frozen trees, those trees, the batch and the microbatch's
    part, a prepared step's its prepared microbatch and admission between; a commit's the state, its frozen
    trees and the step's loss, verdict and admission; a prepare's the batch and the update count. The
    model's variables are a state's own (`variables`), its narrow copies (`compute`), its replicas'
    (`ReplicaState.variables`) and the frozen trees that follow it; its optimizer's state, averages, sums,
    counters, key and scale and every other argument are not (row 21453: a prepared step's six arguments
    read as unknown, its gathers of rows as its weights'). Every origin unknown for keyword arguments,
    which no program of a plan takes."""
    arguments, keywords = jax.tree.unflatten(executable.in_tree, range(executable.in_tree.num_leaves))
    if keywords:
        return lambda number, element: None
    leaves: list[bool] = []
    for index, argument in enumerate(arguments):
        if isinstance(argument, TrainState):
            leaves.extend(jax.tree.leaves(_state_weights(argument)))
        else:  # The frozen trees follow the state they were split from (`apart`).
            held = index > 0 and isinstance(arguments[index - 1], TrainState)
            leaves.extend([held] * len(jax.tree.leaves(argument)))
    return entry_weights(executable, leaves)


def _state_weights(state: TrainState) -> TrainState:
    """`state`'s leaves marked True where they are the model's variables (`step_weights`), False else."""
    marks = jax.tree.map(lambda _: False, state)
    variables = {"variables": jax.tree.map(lambda _: True, state.variables),
                 "compute": jax.tree.map(lambda _: True, state.compute)}
    if state.inner is not None:
        variables["inner"] = dataclasses.replace(marks.inner, variables=jax.tree.map(lambda _: True,
                                                                                     state.inner.variables))
    return dataclasses.replace(marks, **variables)


_log = logging.getLogger(__name__)


def objective_rung(objective) -> str:
    """The head and rematerialization a search put the objective at, independent of compile options."""
    return json.dumps(rung_record(objective, xla_defaults=False, narrow=True), sort_keys=True)


def forward_loss_key(objective) -> Hashable:
    """Canonical key for `StepCompiler.loss_shaped` (`self._loss_shapes`), collapsing only backward-only
    remat distinctions while preserving every forward-affecting remat choice, head setting, and `repr=False`
    model field."""
    entries = objective.program_key()
    modules = tuple(forward_module_key(entry.module) for entry in entries)
    if any(key is None for key in modules):
        return ("rung", objective_rung(objective), tuple(id(entry.module) for entry in entries))
    return ("stated", head_tile_of(objective), head_fused_of(objective),
            tuple((key, entry.trained) for key, entry in zip(modules, entries, strict=True)))


def loss_shaped_stepping(
    objective, stepping: Stepping, schedule: Schedule,
    traced: dict[Hashable, tuple[tuple, bool]],
    trunks: collections.OrderedDict[Hashable, tuple],
) -> Stepping:
    """Wrap `stepping.loss_shape` so shape-only loss traces cache by `forward_loss_key` and replay
    `LMObjective._trunk` via `caching_trunks` across `head_tile` changes."""
    from dew.objectives.lm.chunked import caching_trunks

    def loss_shape(view, rows, window: int, split: int, *, held=stepping.loss_shape) -> tuple:
        key = (window, split, forward_loss_key(objective), DeviceStep.identity_of(stepping.device),
               trace_context(), _shaped(view), _shaped(rows))
        if key not in traced:
            before, schedule.pipelined = schedule.pipelined, False
            with caching_trunks(trunks):
                shapes = held(view, rows, window, split)
            traced[key] = shapes, schedule.pipelined
            schedule.pipelined = before or schedule.pipelined
        shapes, pipelined = traced[key]
        schedule.pipelined = schedule.pipelined or pipelined
        return shapes

    return dataclasses.replace(stepping, loss_shape=loss_shape)


def candidate_for[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, batch: Batch,
                                   schedule: Schedule, placement, replicated, split: int, narrow: bool, *,
                                   plan: PlanTraces | None = None,
                                   mesh: Mesh | AbstractMesh | None = None,
                                   platforms: tuple[str, ...] | None = None) -> Candidate:
    """Reuse an equal trainer's lowering over the same shapes, schedule and mesh when the step has a key."""
    # Read as the candidate is made, at the rung the search put the objective at (row 3873).
    stated = stepping.step_key()
    # What the state's and batch's arrays hold where they lie, the step's arguments XLA counts; a step
    # lowered for other devices none of this process's.
    resident = resident_on(state, batch) if mesh is None else {}
    # Prepared, traced and kept over the shapes the run places them as, whether placed yet or not, so a
    # search before the state is placed and one after it trace and lower one step (row 12465: a 4B search
    # traced 2 to 4.5 minutes a candidate, again once placed); a step lowered for other devices over its own.
    shaped, rows = (state, batch) if mesh is not None else (as_placed(stepping, state),
                                                            placed_shapes(batch, placement))
    # What the step traces from beside its arguments and the trainer's settings: the compiles' refusals
    # its kernels' derivation reads (a relowering after a spill reads its proposal's), and the context.
    variant = (split, narrow, stepping.settings.ns_group, stepping.settings.gathered,
               stepping.settings.loop_gathered, whole_steps(), held_context())
    candidate = lowerable = key = None
    if stated is not None:
        key = (stated, _shaped(shaped), _shaped(rows), _shaped(placement), replicated, variant, mesh,
               platforms, stepping.shape.rows, stepping.shape.split, stepping.shape.prefetch,
               stepping.shape.examples)
        with _KEEPING:
            held = _CANDIDATES.get(key)
            if held is not None:
                _CANDIDATES.move_to_end(key)
                candidate = held.candidate
            lowerable = None if held is not None else _LOWERABLE.pop(key, None)
    elif plan is not None:
        # Even an unkeyed user step has fixed inputs within one search. Its effort
        # and XLA option changes lower the same trace. Never share it between fits.
        key = (objective_rung(stepping.settings.objective), variant)
        lowerable = plan.pop(key, None)
    if candidate is not None:
        spread_over(candidate.spread)
    else:
        if lowerable is None:
            candidate, traced = _candidate(stepping, shaped, rows, schedule, placement, replicated, split,
                                           narrow, mesh=mesh, platforms=platforms)
            saved = dataclasses.replace(candidate, micro=_shapes(candidate.micro), spread=spread_axes(),
                                        prepare=None)
        else:
            previous, traced = lowerable
            lowered = traced.traced.lower(lowering_platforms=platforms)
            saved = candidate = dataclasses.replace(previous, program=lowered,
                                                     kernels=kernel_report(traced.routes, lowered))
            spread_over(candidate.spread)
        if stated is not None:
            with _KEEPING:
                held_until_release(_KEPT)
                _kept(key, saved, traced)
        elif plan is not None and traced is not None and _bufferless(traced):
            plan[key] = _replay(saved, traced)

    # Bind both companion lowerings to this reader's trainer. Cached candidates carry neither
    # callbacks nor device arrays, and a companion must not retain its parent lowering.
    def companion(program, *inputs):
        return lambda: program.trace(*inputs).lower(lowering_platforms=platforms)

    sampled = commit = prepare = None
    prep_micro_aval = prep_admitted_aval = None
    prep_micro_sharding = prep_admitted_sharding = None
    prepares_apart = candidate.prepare_signature is not None
    given = placed_shapes(batch, placement)
    if candidate.prepare_signature is not None:
        prep_prog = prepare_program(stepping, placement, replicated, split)
        prep_micro_aval, prep_admitted_aval = candidate.prepare_signature
        prep_micro_sharding = jax.tree.map(lambda leaf: leaf.sharding, prep_micro_aval)
        prep_admitted_sharding = None if prep_admitted_aval is None else replicated
        # The one its shapes were read off, or, where no lowering says them (`_candidate`) or the step was
        # kept, one made as it is asked for.
        prepare = candidate.prepare or functools.partial(prepared_lowering, prep_prog, given,
                                                         candidate.prepared.updates, platforms)
    if stepping.settings.inspection is not None:
        watched = step_program(stepping, candidate.shapes, candidate.copies, candidate.shardings,
                               placement, replicated, split, sampled=True, once=candidate.once,
                               prepares_apart=prepares_apart, micro_sharding=prep_micro_sharding,
                               admitted_sharding=prep_admitted_sharding)
        part = jax.ShapeDtypeStruct((), jnp.int32, sharding=replicated)
        sampled_args = ((*apart(candidate.prepared), given, prep_micro_aval, part, prep_admitted_aval)
                        if prepares_apart else (*apart(candidate.prepared), given, part))
        sampled = companion(watched, *sampled_args)
    if commits_apart(stepping, candidate.shapes, candidate.shardings, placement, split):
        committing = commit_program(stepping, candidate.shapes, candidate.copies, candidate.shardings,
                                    replicated, split)
        # The step returns state, loss, metrics, finiteness, accepted, and Committed (`last`).
        loss, finite = (jax.ShapeDtypeStruct(output.shape, output.dtype, sharding=replicated)
                        for output in operator.itemgetter(1, 3)(candidate.lowered.out_info))
        last_admitted = candidate.lowered.out_info[5].admitted
        admitted_arg = (None if last_admitted is None
                        else jax.ShapeDtypeStruct(last_admitted.shape, last_admitted.dtype,
                                                  sharding=replicated))
        commit = companion(committing, *apart(candidate.prepared), loss, finite, admitted_arg)
    state_resident = (
        0 if mesh is not None or any(
            isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) and leaf.sharding is None
            for leaf in jax.tree.leaves(shaped))
        else placed_bytes(shaped, memory="device")
    )
    arguments = _arguments(candidate, rows, stepping.settings.device_mesh) if mesh is None else {}
    return dataclasses.replace(candidate, resident=resident, arguments=arguments,
                               sampled=sampled, commit=commit, prepare=prepare,
                               state_resident=state_resident)


def forget(lowered: jax.stages.Lowered) -> None:
    """Drop every step this process keeps for a trainer built anew (`candidate_for`) whose program is
    `lowered`'s (`program_key`): one whose executable a compile guided by a profile supersedes
    (`Planned.guided`), whether compiled from `lowered` or taken from its run's compiler's executables
    (`FitSearch.executables`), so no kept lowering holds the superseded executable alive beside the guided
    one (JAX keeps each executable of a lowering while it lives)."""
    forget_program(program_key(lowered))


def forget_program(target: Hashable) -> None:
    """Drop every step this process keeps for a trainer built anew (`candidate_for`) whose program is `target`
    (`program_key`): one whose executable its run's compiler let go (`dew.training.planning.HeldExecutables`),
    so no kept lowering holds its device code past that bound, or which a guided compile supersedes
    (`forget`). By the program's own index, no other step read; each one's trace kept to lower it again
    (`_LOWERABLE`)."""
    with _KEEPING:
        for key in list(_BY_PROGRAM.get(target, ())):
            _dropped(key, lowerable=True)


def forget_unplanned(lowerings: Sequence[jax.stages.Lowered],
                     planned: jax.stages.Lowered | None = None) -> None:
    """Drop every step this process keeps for a trainer built anew (`candidate_for`) whose program is one of
    `lowerings`, by the lowering itself: a search's candidates once it settles, its misses as they miss
    (`dew.training.planning.FitSearch.released_unplanned`), whose lowerings hold every kernel's module and key
    their executables while they live. Each one's trace is kept to lower it again (`_LOWERABLE`): a later fit
    in the process that asks for it, a refit or a resume after a refused plan, traces none of them again. The
    plan's own step (`planned`) whose trace keeps a device buffer (`_bufferless`) stays whole, which a trainer
    built anew would trace again; never one under a key holding a transformation given built (`owner_kept`),
    which it would keep alive past its trainer, no new one reaching its identity (row 16003)."""
    with _KEEPING:
        for lowered in lowerings:
            if (key := _BY_LOWERING.get(id(lowered))) is None:
                continue
            held = _CANDIDATES.get(key)
            if lowered is planned and held is not None and held.traced is None and not owner_kept(key):
                continue
            _dropped(key, lowerable=True)



def _arguments(candidate: Candidate, rows: Batch, mesh: Mesh) -> dict[Hashable, int]:
    """The bytes of the prepared state and batch arguments on each local device of the step's mesh."""
    arguments = [*apart(candidate.prepared), rows]
    return device_bytes(arguments, local_devices(mesh), memory="device")


def _rows_share(given: Batch) -> float:
    """The share of a microbatch's rows a device holds, as its batch's first placed leaf of rows (`given`) is
    split: a scalar beside them, an examples clock's window flag, holds none."""
    leaf = next((leaf for leaf in jax.tree.leaves(given)
                 if getattr(leaf, "shape", ()) and getattr(leaf, "sharding", None) is not None), None)
    if leaf is None:
        return 1.0
    return leaf.sharding.shard_shape(leaf.shape)[0] / leaf.shape[0]


def _candidate[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, batch: Batch,
                                schedule: Schedule, placement, replicated, split: int, narrow: bool, *,
                                mesh: Mesh | AbstractMesh | None = None,
                                platforms: tuple[str, ...] | None = None) -> tuple[Candidate, _Traced | None]:
    """The step reading `batch` in `split` microbatches, lowered at the objective's current rung, with what
    the fit check holds beside it, and its trace with the routes it reported (`_Traced`), None where the run
    tunes its launches. Each launch takes its derived config, but where the run measures configs
    (`tune_kernels`), whose lowering settles them (`tune`). `mesh` and `platforms` lower it for other
    devices, untuned (`lowered_for`)."""
    settings = stepping.settings
    micro = microbatch_shapes(batch, split)
    shapes, copies, prepared, _, once = prepared_for(stepping, state, micro, schedule, split, narrow)
    shardings = stepping.shardings(prepared)
    if mesh is not None:
        shardings = jax.tree.map(lambda s: NamedSharding(mesh, s.spec, memory_kind=s.memory_kind),
                                 shardings)
    prepared = placed_shapes(prepared, shardings)
    # The check reads the state's arguments as already on the devices. The copies and accumulators
    # `run` builds on the first call are not yet, so they count with the prefetched batches beside
    # the step: a window it builds over the one the state holds (a split's other than the state's, a ramp
    # stage's of other shapes) donates that one's leaves of its shapes, and builds the rest (`taken`).
    fresh = [] if prepared.window is None else taken(state.window, prepared.window)[0]
    # A step lowered for other devices is checked against none of this process's.
    # The copies the runner makes where the state holds another program's, or none (`holds_copies`).
    made = ([] if prepared.compute is None or holds_copies(state.compute, copies,
                                                           prepared.compute.get(GATHERED_COPY))
            else [prepared.compute])
    held = built = queued = prepared_live = prepared_arg = 0
    if mesh is None:
        held, built = allocation((made, fresh))
        queued = prefetched_bytes(batch, placement, stepping.shape.prefetch)
    given = placed_shapes(batch, placement)
    prepares_apart = split > 1 and split_preparation(stepping.device, settings.objective)
    preparing = prep_micro_aval = prep_admitted_aval = None
    prep_micro_sharding = prep_admitted_sharding = None
    if prepares_apart:
        prep_prog = prepare_program(stepping, placement, replicated, split)
        # Its lowering says where the parts it makes lie, which the step takes them by, and is the one it
        # compiles, on one device or many (rows 21092, 21157: it was traced and lowered again).
        preparing, (prep_micros_aval, prep_admitted_aval) = laid_lowering(
            prep_prog.trace(given, prepared.updates), platforms)
        prep_micro_aval = None if prep_micros_aval is None else prep_micros_aval[0]
        prep_micro_sharding = jax.tree.map(lambda leaf: leaf.sharding, prep_micro_aval)
        prep_admitted_sharding = None if prep_admitted_aval is None else replicated
        if mesh is None and prep_micro_aval is not None:
            # Sibling prepared microbatches stay live while one part trains; exclude the active part
            # already counted in `step_prepared`'s arguments (row 18942).
            with bound_rules(settings.layout.axis_rules):
                fallback = batch_shardings(replicated.mesh, prep_micro_aval)
            placed_micro = jax.tree.map(
                lambda leaf, sh: leaf if leaf.sharding is not None else jax.ShapeDtypeStruct(
                    leaf.shape, leaf.dtype, sharding=sh),
                prep_micro_aval, fallback,
            )
            prepared_arg = allocation((placed_micro,))[0]
            prepared_live = prepared_arg * (split - 1)
    jitted = step_program(stepping, shapes, copies, shardings, placement, replicated, split, once=once,
                          prepares_apart=prepares_apart, micro_sharding=prep_micro_sharding,
                          admitted_sharding=prep_admitted_sharding)
    part = jax.ShapeDtypeStruct((), jnp.int32, sharding=replicated)
    step_args = ((*apart(prepared), given, prep_micro_aval, part, prep_admitted_aval)
                 if prepares_apart else (*apart(prepared), given, part))
    # Each trace's notes (`_Noted`); a trace JAX's cache answered notes none of them.
    notes: list[_Noted] = []

    def noted[T](trace: Callable[[], T]) -> T:
        (traced, joined), product = head_products(lambda: newton_schulz.joined_held(trace))
        notes.append(_Noted(joined, product))
        return traced

    # The step's own traced program, the last traced: where a derivative rule's forward makes the
    # residuals it names, which its loss's forward alone never makes (`keeping.named_saves`, read off
    # it by a jump alone). A copy of it, equal to it, which keys none of JAX's caches: the program it is
    # keys its lowering (`partial_eval.lower_jaxpr`, and through it pjit's), and every executable compiled
    # of that lowering lives while it does, the one a profile-guided compile replaces among them.
    programs: list[jcore.Jaxpr] = []

    def kept_trace(*arguments):
        made = jitted.trace(*arguments)
        programs[:] = [made.jaxpr.jaxpr.replace()]
        return made

    lower = Routed(functools.partial(
        lambda *arguments: noted(lambda: kept_trace(*arguments).lower(lowering_platforms=platforms)),
        *step_args))
    mode = "off"
    if settings.tune_kernels:
        from dew.nn.kernels.tuning_run import tuning_mode

        mode = tuning_mode(physical=mesh is None and platforms is None and isinstance(replicated.mesh, Mesh)
                           and not deviceless(replicated.mesh.devices.flat[0]))
    traced = None
    if mode != "off":
        from dew.nn.kernels.tuning_run import tune

        lowered, kernels = tune(lower, measure=mode == "physical"), lower.report()
    else:
        # The tuner is off: each launch takes its derived config, nothing settled or read.
        made, found = routed(lambda: noted(lambda: kept_trace(*step_args)))
        lowered = made.lower(lowering_platforms=platforms)
        kernels = kernel_report(found, lowered)
        traced = _Traced(made, tuple(found))
    candidate = Candidate(micro, shapes, copies, shardings, prepared, held + queued, built, lowered, kernels,
                          queued=queued, prepared_live=prepared_live, prepared_arg=prepared_arg, once=once,
                          prepare=None if preparing is None else lambda: preparing,
                          joined=max((note.joined for note in notes), default=(),
                                     key=lambda sets: sum(joined.held(None) for joined in sets)),
                          head_product=notes[-1].product if notes else None,
                          traced=programs[-1] if programs else None, share=_rows_share(given),
                          prepare_signature=((prep_micro_aval, prep_admitted_aval)
                                             if prepares_apart else None))
    return candidate, traced


class _Noted(NamedTuple):
    """What one trace of a step noted as it traced (`_candidate`'s `noted`): the stacks its updates joined,
    which a plan's release would part, a set each of its Muon transforms' (`newton_schulz.joined_held`), and
    the product its head took (`head_products`)."""

    joined: tuple[newton_schulz.JoinedSet, ...]
    product: jax.lax.PrecisionLike | None


def head_templated[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, batch: Batch,
                                    placement, split: int) -> bool:
    """Whether the step over `batch` in `split` microbatches, its heads scored whole, would take the
    template's gradients tiled, read off its loss's shape-only trace over the shapes `candidate_for` prepares
    (`Trainer._loss_shape`, `chunked.templated_heads`), the trace its lowering at that rung reads again
    (`prepared_for`): what a cold fit search moves its start's head by before it lowers any step
    (`memory.tiled_start`). None of a custom step, which traces no loss."""
    if stepping.settings.step is not None:
        return False
    micro = microbatch_shapes(placed_shapes(batch, placement), split)
    with group_of(as_placed(stepping, state), micro) as (view, rows):
        return stepping.loss_shape(view, rows, split * stepping.settings.accumulation, split)[3]


class Prepared(NamedTuple):
    """A step's state prepared over microbatches of a batch's shapes (`prepared_for`): the loss's shapes and
    its forward program (`traced`; None under a custom step), the narrow copies, the state, and the copies
    one narrowing read reads once (`Reads.once`)."""

    shapes: tuple | None
    copies: dict
    prepared: TrainState
    traced: jcore.Jaxpr | None
    once: frozenset[tuple[str, ...]] = frozenset()


def prepared_for[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, batch: Batch,
                                  schedule: Schedule, split: int, narrow: bool) -> Prepared:
    """One loss trace supplies the copies, input geometry and window for this microbatch."""
    settings = stepping.settings
    window = split * settings.accumulation
    if settings.step is not None:
        return Prepared(None, {}, dataclasses.replace(state, compute=None), None)
    with group_of(state, batch) as (view, rows):
        traced, shapes, records, _ = stepping.loss_shape(view, rows, window, split)
        stepping.staging.refuse_unpipelined(schedule, settings.objective)
        handed = handed_of(stepping, state, records, window, shared=pooled_by_mean(shapes[0]))
        narrowing, copies, once = narrow and copies_narrow(settings, state), {}, frozenset()
        if narrowing or handed is not None:
            # How the loss reads the state's parameters, read once off its trace: its narrow copies, and
            # where a window may hand its looped block's matrices, those it reads beside its rows.
            reads = state_reads(state, traced, mixed=handed is not None)
            # None of a parameter the step's projection computes anew (`projected_anew`).
            anew = projected_anew(settings.objective, state.variables["params"])
            copies = {path: dtype for path, dtype in reads.casts.items() if narrowing and path not in anew}
            once = reads.once
            handed = None if handed is None else handed.apart(reads.mixed | anew)
        compute = jax.eval_shape(lambda variables: forward_copies(variables, copies, handed),
                                 state.variables) if copies or handed is not None else None
        if compute is not None and handed is not None and GATHERED_COPY in compute:
            # Stamp stacking and released-axis placements on abstract handed copies so Auto/mixed meshes
            # preserve both per-leaf stacking axes and storage-only released axes (rows 17651, 21802).
            param_specs = {
                dict_keys(p): sh.spec if isinstance(sh := getattr(leaf, "sharding", None), NamedSharding)
                else None
                for p, leaf in jax.tree_util.tree_leaves_with_path(view.variables["params"])
            }
            stamped = jax.tree_util.tree_map_with_path(
                lambda path, x: jax.ShapeDtypeStruct(
                    x.shape, x.dtype,
                    sharding=NamedSharding(
                        handed.mesh,
                        handed_spec(param_specs.get(key := dict_keys(path)), x.ndim - 1,
                                    handed.axes_for(key), handed.released_for(key)))),
                compute[GATHERED_COPY],
            )
            compute = {**compute, GATHERED_COPY: stamped}
        prepared = dataclasses.replace(state, compute=compute)
        single = view if state.inner is not None else prepared
        held = window_shapes(single, rows, shapes, records, window=window, split=split,
                             objective=settings.objective, sampled=stepping.sampled_passes)
    if state.inner is None:
        prepared = held
    elif held.window is not view.window:
        groups = jax.tree.leaves(state.inner.variables)[0].shape[0]
        prepared = prepared.with_window(jax.tree.map(
            lambda x: jax.ShapeDtypeStruct((groups, *x.shape), x.dtype), held.window))
    return Prepared(shapes, copies, prepared, traced, once)


def handed_of[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, records: Batch,
                               window: int, *, shared: bool) -> HandedCopies | None:
    """Gather eligible matrices once per update and reduce their partial sums at commit.
    The decoder selects matrices relative to its own parameters. The window holds them at
    their paths in the objective, so other modules' gradients retain their normal placement.
    Every matrix its passes sum: `prepared_for` keeps none the loss reads beside its rows
    (`HandedCopies.apart`)."""
    from dew.nn.backbones.loop_gathering import gathered_axes, gathered_passes, stream_axes

    settings = stepping.settings
    watched = None if settings.inspection is None else settings.inspection.watched
    if (window < 2 or settings.step is not None or settings.diloco is not None or settings.host_master
            or (watched is not None and watched.cotangents)):
        return None
    looped = settings.objective.looped(state.variables)
    if looped is None or "params" not in looped[1]:
        return None
    decoder, variables = looped
    mesh = settings.device_mesh
    if gathered_passes(decoder, variables, mesh, planned=settings.loop_gathered) is None:
        return None
    # The decoder sees shifted, transformed inputs; refrain from handing a shared stack when the call's
    # trunk geometry is unknown (such as chunk-stepped layer adaptation).
    if (shape := settings.objective.loop_input_shape(records)) is None:
        return None
    tokens = stream_axes(settings.layout.axis_rules, token_shape=shape, mesh=mesh)
    gathered = gathered_axes(tokens)
    axes = stacked_axes(mesh, gathered)
    if not axes:
        return None
    params = variables["params"]
    # Stop at the subtree the objective returned. A rebuilt tree or an alias at two paths
    # does not identify a unique place for the accumulated gradient.
    if (root := stored_root(state.variables, variables)) is None:
        return None
    if root and not shared:
        # A replayed loss may call the same decoder with different exits. Its readers need different
        # matrices. A window holding sums laid out otherwise is relaid as the step's (`_windows.relaid`).
        return None
    # Read where the decoder's parameters are stored (`stored_at`), retaining non-`axes` shards (row 17651)
    # and per-leaf non-exchange handoff axes when exchange-owned axes stay in place.
    from dew.mesh import STATE_AXES, spec_axes
    from dew.nn.expert_parameters import retained_expert_axes
    from dew.nn.sharding import stored_on

    stored_mesh, axes_set = stored_on(mesh), frozenset(axes)
    state_only = frozenset(a for a in STATE_AXES if mesh.shape.get(a, 1) > 1 and a not in axes_set)
    prefix = tuple(jax.tree_util.DictKey(k) for k in ("params", *root))
    with stored_at(*root):
        entries = list(jax.tree_util.tree_leaves_with_path(params))
        leaf_info = [
            (prefix + tuple(path), leaf.shape,
             settings.layout.leaf_spec(stored_mesh, prefix + tuple(path), leaf),
             decoder.summed_reads(dict_keys(path), leaf.ndim))
            for path, leaf in entries
        ]
        retained = retained_expert_axes(leaf_info, stored_mesh, axes_set)
        paths: list[tuple[str, ...]] = []
        per_path: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        released: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        for (path, _), (_, _, spec, summed), owned in zip(entries, leaf_info, retained, strict=True):
            if not summed:
                continue
            leaf_axes = tuple(a for a in axes if a not in owned.owned)
            if not leaf_axes:
                continue
            rel_set = (spec_axes(spec) & (state_only - owned.owned)) | owned.release
            leaf_rel = tuple(a for a in mesh.axis_names if a in rel_set)
            full = root + dict_keys(path)
            paths.append(full)
            if leaf_axes != axes:
                per_path.append((full, leaf_axes))
            if leaf_rel:
                released.append((full, leaf_rel))
    return HandedCopies(tuple(paths), axes, mesh, tuple(per_path), tuple(released)) if paths else None


def commits_apart[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], shapes,
                                   shardings: Placement[TrainState], placement, split: int,
                                   sampled: bool = False) -> bool:
    """Whether a step reading its batch in `split` microbatches commits its window in a program of its own
    (`commit_program`, `Transaction.apart`), which the host calls after the microbatch that fills the window,
    so no conditional of the device's chooses the commit on each microbatch's call (row 15740): a step of the
    transaction's own (no custom step, no DiLoCo), whose window holds more than one microbatch (its step's
    several, or several steps' an update, `accumulation`), pooled by a shared mean, with no loss scale, no
    optimizer holding its updates back, no skipped step, no bound in examples (whose batches each may close
    the window, `CLOSES_WINDOW`, and whose commit reads its progress, `Transaction.progress`), no batch its
    stream ends inside the window at (`CLOSES_WINDOW`) and nothing inspected (a sampled step commits in its
    own program), lowered for this process's GPUs and none compiled ahead (`dew.training.ahead.whole_steps`: a
    step compiled ahead, reproduced from one or lowered for other GPUs is its one program)."""
    settings = stepping.settings
    return (split * settings.accumulation > 1 and not whole_steps() and settings.step is None
            and settings.diloco is None and stepping.shape.examples is None
            and not settings.dynamic_scale and not settings.skip_nonfinite and not sampled
            and CLOSES_WINDOW not in placement
            and pooled_by_mean(shapes[0]) and not holds_back(shardings.opt_state))


def split_preparation(device, objective) -> bool:
    """Whether a part depends on the other parts' transforms or on a whole-step clocked verdict."""
    return bool(device) or objective.clocked_admission is not None


def prepare_split_batch(device: tuple[DeviceStep, ...], objective, batch: Batch, updates,
                        split: int) -> tuple[tuple[Batch, ...] | None, jax.Array | None]:
    """Transform each of `batch`'s `split` microbatches once through `device` and compute one logical
    step admission verdict at the opening update count across all parts: one body mapped over the
    parts (`jax.lax.map`, each its own rows, `microbatch`), traced, lowered and compiled once, where a
    part apiece traced the device steps and the admission `split` times over for the plan and again for
    the lowering."""
    if not device:
        # A clocked check alone needs no second copy of the untransformed batch.
        return None, objective.admit_at(model_inputs(device, batch), updates)

    def part(index: jax.Array) -> tuple[Batch, jax.Array | None]:
        micro = model_inputs(device, microbatch(batch, index, split))
        return micro, objective.admit_at(micro, updates, objective.admit_device(micro))

    parts, verdicts = jax.lax.map(part, jnp.arange(split))
    prepared = tuple(jax.tree.map(lambda leaf, at=index: leaf[at], parts) for index in range(split))
    return prepared, None if verdicts is None else jnp.all(verdicts)


def prepare_program(stepping: Stepping, placement, replicated, split: int):
    """Compiled companion transforming `batch` into `(prepared_micros, step_admitted)` once per logical
    split step (`prepare_split_batch`, row 18804)."""
    objective = stepping.settings.objective
    return owned_program(
        lambda batch, updates: prepare_split_batch(stepping.device, objective, batch, updates, split),
        in_shardings=(placement, replicated),
    )


def prepared_lowering(program, given: Batch, updates, platforms: tuple[str, ...] | None):
    """`program` (`prepare_program`) lowered over the batch `given`, stating where the parts it makes lie as
    the step beside it takes them (`laid_lowering`)."""
    return laid_lowering(program.trace(given, updates), platforms)[0]


def step_program[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], shapes, copies: dict,
                                  shardings: Placement[TrainState], placement, replicated: NamedSharding,
                                  split: int, sampled: bool = False,
                                  once: frozenset[tuple[str, ...]] = frozenset(), *,
                                  prepares_apart: bool = False, micro_sharding=None,
                                  admitted_sharding=None):
    """The step over one of the `split` microbatches of a batch
    (`microbatch`), which counts the step at its last microbatch. It takes the state apart
    (`apart`): the moving state, which it donates and returns advanced, and the frozen tree, which
    it reads and neither donates nor returns, so the frozen arrays stay the ones the run (and the
    objective's held tree) holds, and no output copies them."""
    settings = stepping.settings
    body: Callable
    if settings.step is None:
        separate = commits_apart(stepping, shapes, shardings, placement, split, sampled)
        body = stepping.transaction(shapes, split, sampled=sampled, separate=separate,
                                    copies=copies, shardings=shardings, once=once).step()
    else:
        refuse_unpassed_progress(settings.objective, passes=isinstance(settings.step, PassesProgress))
        custom = settings.step(settings.objective, settings.optimizer)

        def run(state, batch, part, tokens, closes=None, whole=None, admitted=None):
            advanced, loss, aux = custom(state, batch)
            # A call no device verdict judges (`Objective.admit_device`) is admitted, and counted as an
            # admitted call is, its verdict stated as none (row 21656: it stated no commit, so a call before
            # its update's last charged its tokens as it ran, and a token budget ended a fit mid-update).
            accepted = jnp.asarray(a=True) if admitted is None else admitted
            kept = advanced if admitted is None else jax.tree.map(
                lambda new, old: jnp.where(admitted, new, old), advanced, state)
            # Where admitted, the updates it committed, as many as its state counts past the one it read
            # (`TrainState.updates`: it owns its clocks, an update of several calls committed at its last),
            # and its attempt kept, whether or not it committed (`Committed.kept`); no gradient norm stated.
            # Its batch's tokens (`tokens`, the whole batch it reads, unsplit) wait with its update's earlier
            # calls' (`TrainState.deferred`) till a call commits it, stated committed then, all of them (row
            # 21525: it stated none committed, which a contest read as a window dropped; row 21597: an update
            # of two calls counted at both; row 21618: its tokens stated committed before its update, which a
            # run's token budget ended it at).
            commits = jnp.where(accepted, advanced.updates - state.updates, 0).astype(jnp.int32)
            none = jnp.zeros((2,), jnp.uint32)
            given = jnp.where(accepted, tokens, none)
            if state.deferred is None:
                # A state holding no record of tokens waiting, a checkpoint's an earlier Dew wrote or one a
                # program built, reads on by the accounting it was kept under: each admitted call's tokens
                # charged as it runs, none held back to charge again (the review of row 21618).
                return kept, loss, aux, Committed(None, commits, given, admitted=admitted, kept=accepted)
            window = Count.add(state.deferred, given)
            committing = commits > 0
            kept = dataclasses.replace(kept, deferred=jnp.where(committing, none, window))
            return kept, loss, aux, Committed(None, commits, jnp.where(committing, window, none),
                                              admitted=admitted, kept=accepted)

        body = run
    body = body if settings.diloco is None else settings.diloco.step(body, settings.device_mesh)
    moving, frozen = apart(shardings)

    def stepped(current, held, batch, part, pre_micro=None, pre_admitted=None):
        # The body sees every field on the device; the out shardings
        # return the host-resident ones to pinned host memory.
        current = together(current, held)
        micro = microbatch(batch, part, split)
        has_batch_stats = (split > 1 and current.window is not None
                           and current.window.batch_statistics is not None)
        whole = model_inputs(stepping.device, batch) if has_batch_stats else None
        transformed = model_inputs(stepping.device, micro) if pre_micro is None else pre_micro
        if prepares_apart:
            admitted = pre_admitted
        else:
            admitted = settings.objective.admit_device(transformed) if stepping.device else None
            admitted = settings.objective.admit_at(transformed, current.updates, admitted)
        advanced, loss, aux, committed = body(stepping.fetched(current, shardings),
                                              transformed, part, batch_tokens(micro),
                                              micro.get(CLOSES_WINDOW), whole, admitted)
        stepped, *rest = outcome(current, advanced, loss, aux, committed, batch, part == split - 1,
                                 batch_consumed(micro), split=split, part=micro,
                                 passes=loop_passes_given(micro))
        return (apart(stepped)[0], *rest)

    returned = (moving, replicated, replicated, replicated, replicated, replicated)
    if prepares_apart:
        def step_prepared(current, held, batch, pre_micro, part, pre_admitted):
            with (newton_schulz.released(settings.ns_group), keeping_gathered(settings.gathered),
                  planned_gathering(settings.loop_gathered)):
                return stepped(current, held, batch, part, pre_micro, pre_admitted)

        return owned_program(
            step_prepared,
            in_shardings=(moving, frozen, placement, micro_sharding, replicated, admitted_sharding),
            out_shardings=returned, donate_argnums=0)

    def step(current, held, batch, part):
        with (newton_schulz.released(settings.ns_group), keeping_gathered(settings.gathered),
              planned_gathering(settings.loop_gathered)):
            return stepped(current, held, batch, part)

    return owned_program(step, in_shardings=(moving, frozen, placement, replicated),
                         out_shardings=returned, donate_argnums=0)


def commit_program[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], shapes, copies: dict,
                                    shardings: Placement[TrainState], replicated: NamedSharding, split: int):
    """The commit of the window a step's `split` microbatches pooled apart (`commits_apart`,
    `Transaction.commit_window`), as the step's program takes the state apart (`step_program`): the moving
    state, which it donates and returns committed, and the frozen tree, which it reads; with the step's last
    microbatch's loss, finiteness, and optional device admission verdict, the step's own after its commit.
    Its fields resting in host memory are fetched a chunk at a time as the step's commit fetches them
    (`Transaction.past`)."""
    settings = stepping.settings
    commit = stepping.transaction(shapes, split, separate=True, copies=copies,
                                  shardings=shardings).commit_window
    moving, frozen = apart(shardings)

    def committing(current, held, loss, finite, admitted=None):
        with newton_schulz.released(settings.ns_group):
            current = together(current, held)
            fetched = stepping.fetched(current, shardings)
            advanced, loss, finite, committed = commit(fetched, loss, finite, admitted)
            return apart(advanced)[0], loss, finite, committed

    return owned_program(committing, in_shardings=(moving, frozen, replicated, replicated, replicated),
                         out_shardings=(moving, replicated, replicated, replicated), donate_argnums=0)


def lowered_for[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], objective: Objective[LossT, EffectsT],
                                 state: TrainState, batch: Batch, generation: str | GpuTarget, narrow: bool,
                                 xla_defaults: bool = False, pipelined: bool = True
                                 ) -> tuple[list[tuple[str, jax.stages.Lowered]],
                                            jax.stages.CompilerOptions | None]:
    """The step (and optional split `prepare` companion; row 18949) `compile` builds first, traced as on a
    GPU of the CUDA `generation` and lowered for one (`dew.training._lowering`) on this process's devices, on
    the CUDA platform the run's own step would compile on (`cuda_lowering`: Rime's PJRT plugin's or XLA's).
    It traces on an abstract mesh of that GPU's devices, from which JAX's Pallas lowering reads the GPU, at
    the base rung its trainer put the objective at (`StepCompiler.at_base_rung`), its narrow copies where
    that rung keeps them (`narrow`), and the plan's first split: a run that does not fit splits its batch
    or recomputes more, no other kernel. A step whose state the host holds lowers its programs apart
    (`StepCompiler._lowered_host`). Beside it, the XLA options its plan compiles it under, a compile's limit
    aside (`unlimited`): the step's own (`step_options`), at XLA's effort where its rung is `pipelined`
    (`at_effort`), or at a rung of XLA's defaults (`xla_defaults`) those its modules need alone
    (`compiler_options`), as `FitSearch.compiled_options` chooses them; a
    step's fingerprint is its program under them (`dew.training.ahead._fingerprint`)."""
    settings = stepping.settings
    mesh = gpu_mesh(settings.device_mesh, generation)
    with assumed(generation), stepping.traced_on(mesh) as schedule, stepping_whole():
        state, batch = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), (state, batch))
        split = splits(stepping.shape.cut, batch, mesh, settings.microbatches, stepping.shape.split)[0]
        placement, replicated = batch_shardings(mesh, batch), NamedSharding(mesh, P())
        candidate = candidate_for(stepping, state, batch, schedule, placement, replicated, split, narrow,
                                  mesh=mesh, platforms=(cuda_lowering(),))
        # The plan's sizing of its largest layer over the variables as the target's mesh places them, using
        # the candidate's canonical per-leaf narrow copy dtypes (`candidate.copies`, row 18762).
        variables = candidate.prepared.variables
        gathered = layer_gathers(objective, variables, mesh.size, copies=candidate.copies)
        own = None if xla_defaults else step_options(
            objective, candidate.micro, variables, mesh, gathered,
            hosted=stepping.resting(candidate.shardings))
        options = compiler_options() or None if xla_defaults else at_effort(own, pipelined=pipelined)
        programs = [("step", candidate.lowered)]
        if candidate.prepare is not None:
            programs.append(("prepare", candidate.prepare()))
        return programs, unlimited(options)
