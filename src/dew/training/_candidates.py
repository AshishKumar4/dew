"""The step a fit search lowers at each candidate (`dew.training.planning.FitSearch`): the loss traced
once for its shapes and the narrow copies it reads (`prepared_for`), the state its window of microbatches
pools, its program over one microbatch (`step_program`), lowered, with what the fit check holds beside it
(`candidate_for`), and the same step lowered for a GPU this process lacks (`lowered_for`). The trainer
reads each one's (`StepCompiler._planned`)."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import operator
import threading
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple, Protocol

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

from dew import newton_schulz
from dew.algebra.program import traced_as
from dew.batch import CLOSES_WINDOW, LOOP_PASSES, Batch, loop_passes_given
from dew.data.dataset import Stage
from dew.data.pipeline import DeviceStep
from dew.distributed.batches import PREFETCH_DEPTH, batch_shardings, prefetched_bytes
from dew.distributed.placement import Placement, Validation, allocated_bytes, placed_bytes, placed_shapes
from dew.held_updates import holds_back
from dew.mesh import FSDP_AXIS
from dew.nn.backbones.looping import planned_gathering
from dew.nn.kernels import tuning
from dew.nn.kernels.generation import Route, assumed, gpu_mesh
from dew.nn.kernels.options import (
    compiler_options,
    held_context,
    held_until_release,
    known_program_key,
    owned_program,
    program_key,
)
from dew.nn.kernels.targets import GpuTarget
from dew.nn.programs import calls_the_host
from dew.nn.protocols import GATHERED_COPY, Looped
from dew.nn.residuals import keeping_gathered
from dew.nn.sharding import Link, Schedule, splits_beside, spread_axes, spread_over, stacked_axes
from dew.objectives.drawn import owning
from dew.objectives.lm.chunked import head_products
from dew.state import Accumulation, TrainState, apart, taken, together
from dew.telemetry.instrumentation import Origins, entry_weights
from dew.training._lowering import Routed, kernel_report, routed
from dew.training.ahead import stepping_whole, whole_steps
from dew.training.diloco import group_of, windowed
from dew.training.distributed import microbatch, microbatch_shapes
from dew.training.memory import layer_gathers, resident_on, step_options, unlimited
from dew.training.model_flops import batch_consumed, batch_tokens, model_inputs
from dew.training.narrow import (
    HandedCopies,
    dict_keys,
    forward_copies,
    handed_in,
    holds_copies,
    narrow_copies,
    state_reads,
)
from dew.training.planning import Candidate, splits
from dew.training.stages import StageLocal
from dew.training.transaction import COMMIT_FIELDS, outcome, pooled_by_mean
from dew.training.whole_step import whole_step

if TYPE_CHECKING:
    import optax

    from dew.distributed.placement import Layout, Placement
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
    """How a fit's batches are cut and counted, which every compile of its step reads: the rows its batches
    hold, each phase's (`rows`, `Loader.batches`), the batches it prefetches (`prefetch`), the examples clock
    it runs on (`examples`, `clocked`), the stages of its batch ramp and the steps each begins at (`ramp`,
    `stage_starts`), the microbatches a step's batch is read in once decided (`split`: a pooling state's
    window or the first plan), and the updates its optimizer was built for (`updates`). A fit holds one, each
    part replaced as the run decides it; the device steps its batches run are their phases'
    (`PhasePasses.devices`)."""

    rows: tuple[int, ...] | None = None
    prefetch: int = PREFETCH_DEPTH
    examples: int | None = None
    ramp: tuple[Stage, ...] = ()
    stage_starts: frozenset[int] = frozenset()
    split: int | None = None
    updates: int | None = None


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
    """Whether a step with no loss scale that is not finite is skipped (`TrainerAdvanced(skip_nonfinite=)`),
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
    (`Rung.loop_gathered`, `dew.nn.backbones.looping.planned_gathering`): its gradient reduced once a layer,
    not once a pass (row 15418)."""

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
    """What a fit search's candidates read of the run, as it stands as it plans (`Trainer._stepping`): the
    run's settings (`StepSettings`), the value its step traces from beside its arguments, read as each
    candidate is made at the rung the search stands at (`step_key`, `Trainer._step_key`), where it places
    a state (`shardings`), its loss's traced shapes (`loss_shape`), where its step keeps a pipelined run
    (`staging`), its window's accumulation (`initialize_accumulation`), the device steps its batch runs
    before its model (`device`: its phase's, `PhasePasses.device`), its step's body (`step_body`) and the
    fields it fetches (`fetched`), the mesh it traces on (`traced_on`), how its batches are cut and counted
    (`shape`), how
    the layout validates a state it holds between steps (`validation`) and whether and how a step lays out
    its window (`builds_window`, `window_of`): read here, none off the trainer itself (row 4555)."""

    settings: StepSettings[LossT, EffectsT]
    step_key: Callable[[], Hashable | None]
    shardings: Callable[[TrainState], Placement[TrainState]]
    loss_shape: Callable[..., tuple]
    staging: StageLocal
    initialize_accumulation: Callable[..., TrainState]
    device: tuple[DeviceStep, ...]
    step_body: Callable[..., Callable]
    fetched: Callable[..., TrainState]
    traced_on: TracedOn
    shape: RunShape
    validation: Callable[[TrainState], Validation]
    builds_window: Callable[[TrainState, Candidate, int], bool]
    window_of: Callable[[TrainState, Candidate, int, Accumulation | None], TrainState]
    commit_body: Callable[..., Callable] | None = None
    """The commit of a window its step's microbatches pool apart (`commits_apart`,
    `Transaction.commit_window`); None where a run's step is its own (a custom one's)."""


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


_CANDIDATES: collections.OrderedDict[Hashable, _Held] = collections.OrderedDict()
_BY_PROGRAM: dict[Hashable, set[Hashable]] = {}
"""The keys of the kept steps (`_CANDIDATES`) by their program (`program_key`), read as each is kept, so a
program let go drops its steps without reading any other's (`forget_program`)."""
_BY_LOWERING: dict[int, Hashable] = {}
"""The key of each kept step by its lowering's identity (`forget_unplanned`)."""
_KEEPING = threading.Lock()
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
        _LOWERABLE[key] = (dataclasses.replace(candidate, program=None),
                           traced._replace(traced=_detached(traced.traced)))
        while len(_LOWERABLE) > KEPT_CANDIDATES:
            _LOWERABLE.popitem(last=False)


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
    """The origins of a compiled step's entry parameters (`entry_weights`), read off the arguments it traced
    (`_candidate`: the state apart from its frozen trees, those trees, the batch and the microbatch's part):
    the model's variables are the state's own (`variables`), its narrow copies (`compute`), its replicas'
    (`ReplicaState.variables`) and its frozen trees; its optimizer's state, averages, sums, counters, key
    and scale, the batch and the part are not. Every origin unknown for an executable over other
    arguments."""
    arguments, keywords = jax.tree.unflatten(executable.in_tree, range(executable.in_tree.num_leaves))
    if keywords or len(arguments) != 4 or not isinstance(arguments[0], TrainState):
        return lambda number, element: None
    moving, held, batch, part = arguments
    marks = jax.tree.map(lambda _: False, moving)
    variables = {"variables": jax.tree.map(lambda _: True, moving.variables),
                 "compute": jax.tree.map(lambda _: True, moving.compute)}
    if moving.inner is not None:
        variables["inner"] = dataclasses.replace(marks.inner, variables=jax.tree.map(lambda _: True,
                                                                                     moving.inner.variables))
    leaves = [*jax.tree.leaves(dataclasses.replace(marks, **variables)), *[True] * len(jax.tree.leaves(held)),
              *[False] * len(jax.tree.leaves((batch, part)))]
    return entry_weights(executable, leaves)


def candidate_for[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, batch: Batch,
                                   schedule: Schedule, placement, replicated, split: int, narrow: bool, *,
                                   mesh: Mesh | AbstractMesh | None = None,
                                   platforms: tuple[str, ...] | None = None) -> Candidate:
    """`_candidate`'s step, or the one an equal trainer traced in this process over the same shapes
    (`Trainer._step_key`; row 3873: each fit of a resumed run traced its step again, 6.5 to 12.9 s, and
    lowered it, 9 s), its pipeline's schedule the one its microbatches make; a trainer whose step no value
    states traces its own."""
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
    key = None if stated is None else (
        stated, _shaped(shaped), _shaped(rows), _shaped(placement), replicated, split, narrow,
        stepping.settings.ns_group, stepping.settings.gathered, stepping.settings.loop_gathered, mesh,
        whole_steps(),
        platforms, stepping.shape.rows,
        stepping.shape.split, stepping.shape.prefetch, stepping.shape.examples, held_context())
    if key is not None:
        with _KEEPING:
            lowerable = None if key in _CANDIDATES else _LOWERABLE.pop(key, None)
        if lowerable is not None:
            # Let go of its lowering, its trace kept (`_LOWERABLE`): lowered again, its routes reported over
            # the new lowering, and kept as it was, tracing nothing.
            unlowered, traced = lowerable
            lowered = traced.traced.lower(lowering_platforms=platforms)
            with _KEEPING:
                held_until_release(_KEPT)
                _kept(key, dataclasses.replace(unlowered, program=lowered,
                                               kernels=kernel_report(traced.routes, lowered)), traced)
        with _KEEPING:
            if (held := _CANDIDATES.get(key)) is not None:
                kept = held.candidate
                _CANDIDATES.move_to_end(key)
                # Its links decide as its trace decided them: the key holds their figures (`held_context`).
                spread_over(kept.spread)
                sampled = _sampled(stepping, kept, batch, placement, replicated, split, platforms)
                return dataclasses.replace(kept, sampled=sampled, resident=resident,
                                           commit=_committed(stepping, kept, placement, replicated,
                                                             split, platforms),
                                           arguments=_arguments(kept, rows, mesh))
    candidate, traced = _candidate(stepping, shaped, rows, schedule, placement, replicated, split, narrow,
                                   mesh=mesh, platforms=platforms)
    candidate = dataclasses.replace(candidate, resident=resident, arguments=_arguments(candidate, rows, mesh))
    if key is not None:
        # Kept detached from this trainer: its batch as shapes, its inspection's step none (`_sampled`
        # builds the reader's own).
        with _KEEPING:
            # Registered as it is published, under one lock, so no release clears the cache between them.
            held_until_release(_KEPT)
            _kept(key, dataclasses.replace(candidate, micro=_shapes(candidate.micro), sampled=None,
                                           commit=None, spread=spread_axes()), traced)
    return candidate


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
                     planned: jax.stages.Lowered | None) -> None:
    """Drop every step this process keeps for a trainer built anew (`candidate_for`) whose program is one of
    `lowerings` but `planned`'s (every one, where None), by the lowering itself: a search's losing and
    frontier rungs, whose lowerings key their executables while they live
    (`dew.training.planning.FitSearch.released_unplanned`). Each one's trace is kept to lower it again
    (`_LOWERABLE`): a later fit in the process that asks for it, a refit or a resume after a refused plan,
    traces none of them again."""
    with _KEEPING:
        for lowered in lowerings:
            if lowered is not planned and (key := _BY_LOWERING.get(id(lowered))) is not None:
                _dropped(key, lowerable=True)


def _sampled[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], candidate: Candidate, batch: Batch,
                              placement, replicated, split: int, platforms: tuple[str, ...] | None
                              ) -> Callable[[], jax.stages.Lowered] | None:
    """The sampled step `candidate`'s reader lowers (`Candidate.sampled`), its own trainer's, as the step
    lowers, over the same arguments, for the same platforms: none without an inspection."""
    if stepping.settings.inspection is None:
        return None
    watched = step_program(stepping, candidate.shapes, candidate.copies, candidate.shardings, placement,
                           replicated, split, sampled=True)
    part = jax.ShapeDtypeStruct((), jnp.int32, sharding=replicated)
    given = placed_shapes(batch, placement)
    return functools.partial(lambda *arguments: watched.trace(*arguments).lower(lowering_platforms=platforms),
                             *apart(candidate.prepared), given, part)


def _committed[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], candidate: Candidate, placement,
                                replicated, split: int, platforms: tuple[str, ...] | None
                                ) -> Callable[[], jax.stages.Lowered] | None:
    """The commit of the window `candidate`'s microbatches pool apart (`Candidate.commit`,
    `commits_apart`), lowered as the step lowers, over its state and the step's last microbatch's loss and
    finiteness, for the same platforms; none where the step commits in its own program."""
    if (not commits_apart(stepping, candidate.shapes, candidate.shardings, placement, split)
            or (candidate.scanned and stepping.settings.accumulation == 1)):
        return None
    committing = commit_program(stepping, candidate.shapes, candidate.copies, candidate.shardings,
                                replicated, split)
    # The step's loss and finiteness as its program returns them (its state, loss, metrics, finiteness).
    loss, finite = (jax.ShapeDtypeStruct(output.shape, output.dtype, sharding=replicated)
                    for output in operator.itemgetter(1, 3)(candidate.lowered.out_info))
    return functools.partial(
        lambda *arguments: committing.trace(*arguments).lower(lowering_platforms=platforms),
        *apart(candidate.prepared), loss, finite)


def _arguments(candidate: Candidate, rows: Batch, mesh: Mesh | AbstractMesh | None) -> dict[Hashable, int]:
    """The bytes `candidate`'s step's arguments (its prepared state's trees and the batch, `rows`, as
    placed) take of each of this process's devices' own memory, as XLA counts them; none for a step lowered
    for other devices (`mesh`)."""
    if mesh is not None:
        return {}
    arguments = [*apart(candidate.prepared), rows]
    return {device: placed_bytes(arguments, device=device, memory="device") for device in jax.local_devices()}


def _rows_share(given: Batch) -> float:
    """The share of a microbatch's rows a device holds, its batch's leading leaf as placed (`given`)."""
    leaf = next(iter(jax.tree.leaves(given)), None)
    if leaf is None or not leaf.shape or getattr(leaf, "sharding", None) is None:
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
    shapes, copies, prepared, _ = prepared_for(stepping, state, micro, schedule, split, narrow)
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
    # Their bytes among the step's arguments as XLA counts them (`placed_bytes`), and beside it as the
    # pools charge them, one allocation a shard (`allocated_bytes`).
    built = 0 if mesh is not None else placed_bytes([*made, *fresh])
    held = 0 if mesh is not None else (prefetched_bytes(batch, placement, stepping.shape.prefetch)
                                       + allocated_bytes([*made, *fresh]))
    jitted = step_program(stepping, shapes, copies, shardings, placement, replicated, split)
    part = jax.ShapeDtypeStruct((), jnp.int32, sharding=replicated)
    # The batch as shapes with the placement it is read under, whoever lowers it: a lowering over the host
    # arrays a step compiled ahead reads (`first_step_batch`) and one over the placed arrays a run steps
    # are two texts of one program (`dew.nn.kernels.options.program_digest`), the types of a helper call's
    # arguments, their shardings among them, telling its functions apart in the module.
    given = placed_shapes(batch, placement)
    # What its updates' joined stacks a plan's release would part hold by count, each trace's summed over
    # its Muon transforms (`newton_schulz.joined_held`), and the product its head took (`head_products`),
    # each trace's; a trace JAX's cache answered notes neither.
    joined: list[int] = []
    products: list[jax.lax.PrecisionLike | None] = []

    def noted[T](trace: Callable[[], T]) -> T:
        (traced, count), product = head_products(lambda: newton_schulz.joined_held(trace))
        joined.append(count)
        products.append(product)
        return traced

    # The step's own traced program, the last traced: where a derivative rule's forward makes the
    # residuals it names, which its loss's forward alone never makes (`keeping.named_saves`, read off
    # it by a jump alone).
    programs: list[jcore.Jaxpr] = []

    def kept_trace(*arguments):
        made = jitted.trace(*arguments)
        programs[:] = [made.jaxpr.jaxpr]
        return made

    lower = Routed(functools.partial(
        lambda *arguments: noted(lambda: kept_trace(*arguments).lower(lowering_platforms=platforms)),
        *apart(prepared), given, part))
    tuned = settings.tune_kernels and platforms is None
    traced = None
    if tuned:
        lowered, kernels = tuning.tune(lower, measure=True), lower.report()
    else:
        # The tuner is off: each launch takes its derived config, nothing settled or read.
        made, found = routed(lambda: noted(lambda: kept_trace(*apart(prepared), given, part)))
        lowered = made.lower(lowering_platforms=platforms)
        kernels = kernel_report(found, lowered)
        traced = _Traced(made, tuple(found))
    candidate = Candidate(micro, shapes, copies, shardings, prepared, held, built, lowered, kernels,
                          joined=max(joined, default=0), head_product=products[-1] if products else None,
                          traced=programs[-1] if programs else None, share=_rows_share(given),
                          scanned=scans_window(stepping, shapes, shardings, placement, split))
    return dataclasses.replace(candidate, sampled=_sampled(stepping, candidate, batch, placement, replicated,
                                                           split, platforms),
                               commit=_committed(stepping, candidate, placement, replicated, split,
                                                 platforms)), traced


class Prepared(NamedTuple):
    """A step's state prepared over microbatches of a batch's shapes (`prepared_for`): the loss's shapes and
    its forward program (`traced`; None under a custom step), the narrow copies, and the state."""

    shapes: tuple | None
    copies: dict
    prepared: TrainState
    traced: jcore.Jaxpr | None


def prepared_for[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, batch: Batch,
                                  schedule: Schedule, split: int, narrow: bool) -> Prepared:
    """The loss's shapes (None under a custom step), the narrow copies and the state's shapes with the
    accumulation of an update's window, `split` microbatches a step (DiLoCo's groups' `windowed`), and
    the copies the step builds, as it traces them over microbatches of `batch`'s shapes, none where
    `narrow` is off; and the loss's forward program that trace made (None under a custom step)."""
    settings = stepping.settings
    window = split * settings.accumulation
    with group_of(state, batch) as (view, rows):
        traced, shapes = (None, None) if settings.step is not None else stepping.loss_shape(
            view, rows, window, split)
    if shapes is not None:
        stepping.staging.refuse_unpipelined(schedule, settings.objective)
    # A step the trainer composes narrows, from the loss it traced; a custom step's traces none (`traced`
    # None).
    narrows = narrow and copies_narrow(settings, state)
    reads = state_reads(state, traced) if traced is not None and narrows else None
    copies = reads.casts if reads is not None else {}
    handed = handed_of(stepping, state, window)
    compute = jax.eval_shape(lambda variables: forward_copies(variables, copies, handed),
                             state.variables) if copies or handed is not None else None
    # Its window over its own copies, whose handed ones' stacked partial sums it pools (`empty_window`).
    prepared = windowed(lambda state, rows, *, shape_only: stepping.initialize_accumulation(
        state, rows, shapes, window=window, split=split, shape_only=shape_only),
        dataclasses.replace(state, compute=compute), batch)
    return Prepared(shapes, copies, prepared, traced)


def handed_of[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], state: TrainState, window: int
                               ) -> HandedCopies | None:
    """The matrices of a looped block a step's window holds a whole copy of on each device of its gathered
    axes, made once a window (`narrow.forward_copies`) where its passes read the block gathered
    (`StepSettings.loop_gathered`) and its window pools more than one microbatch: each pass's gather of
    them, and each one's reduce-scatter of their gradient, one a window, their partial sums pooled and
    reduced at its commit (row 16021). None for a step of its own (a custom step, DiLoCo's, a host's), a
    run whose sampled steps probe its modules' cotangents (`Inspection.watched`, `probed_loss`, which
    differentiates the parameters and the probes alone), a decoder not the model's whole
    (`Objective.looped`), passes that read the block where it lies (as
    `looping.gathered_passes` decides: neither its loop nor its plan gathers, or it may not,
    `looping.gatherable`), or a mesh whose gathered axes hold one device or another axis of which splits
    the block (`sharding.splits_beside`: its passes gather it a microbatch, as before)."""
    from dew.nn.backbones.looping import gatherable, gathered_axes, stream_axes

    settings = stepping.settings
    watched = None if settings.inspection is None else settings.inspection.watched
    if (window < 2 or settings.step is not None or settings.diloco is not None or settings.host_master
            or (watched is not None and watched.cotangents)):
        return None
    looped = settings.objective.looped(state.variables)
    if looped is None or looped[1].get("params") is not state.variables.get("params"):
        return None
    decoder, variables = looped
    mesh = settings.device_mesh
    loop = decoder.loop if isinstance(decoder, Looped) else None
    if (loop is None or loop.blocks is not None or not (loop.gathered or settings.loop_gathered)
            or not gatherable(loop, variables, decoder.gathered_span(), mesh.shape.get(FSDP_AXIS, 1))):
        return None
    gathered = gathered_axes(stream_axes(settings.layout.axis_rules))
    axes = stacked_axes(mesh, gathered)
    if not axes or splits_beside(mesh, gathered):
        return None
    paths = tuple(keys for keys, leaf in ((dict_keys(path), leaf) for path, leaf in
                                          jax.tree_util.tree_leaves_with_path(variables["params"]))
                  if decoder.summed_reads(keys, leaf.ndim))
    return HandedCopies(paths, axes, mesh) if paths else None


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
            and stepping.commit_body is not None and CLOSES_WINDOW not in placement
            and pooled_by_mean(shapes[0]) and not holds_back(shardings.opt_state))


def scans_window[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], shapes,
                                  shardings: Placement[TrainState], placement, split: int,
                                  sampled: bool = False) -> bool:
    """Whether a step reading its batch in `split` microbatches scans them in its one program, the host
    calling it once a step (row 15740: each microbatch's call paused the device between calls, and a commit
    chosen by a conditional synced its predicate to the host): a window committed apart where it is read a
    microbatch a call (`commits_apart`), and no pass count sampled a microbatch, whose work each counts
    apart. A window its step's alone (no `accumulation` of several steps) commits at the program's end; one
    of several steps commits apart once a step's call fills it (`WindowCount.filled_by`)."""
    return (split > 1 and LOOP_PASSES not in placement
            and commits_apart(stepping, shapes, shardings, placement, split, sampled))


def step_program[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], shapes, copies: dict,
                                  shardings: Placement[TrainState], placement, replicated: NamedSharding,
                                  split: int, sampled: bool = False):
    """The step over one of the `split` microbatches of a batch
    (`microbatch`), which counts the step at its last microbatch. It takes the state apart
    (`apart`): the moving state, which it donates and returns advanced, and the frozen tree, which
    it reads and neither donates nor returns, so the frozen arrays stay the ones the run (and the
    objective's held tree) holds, and no output copies them."""
    settings = stepping.settings
    # The transaction brings the optimizer state and the EMA the layout keeps on the host to the device
    # once its gradient is ready (`Transaction.past`); a custom step, and every other field, reads them
    # from its start.
    late = () if settings.step is not None else tuple(set(COMMIT_FIELDS) & set(settings.layout.host))
    resting = {field: getattr(shardings, field) for field in late}
    handed = handed_in(shardings.compute)
    body = stepping.step_body(shapes, copies, split, resting, sampled, shardings.variables["params"],
                              commits_apart(stepping, shapes, shardings, placement, split, sampled),
                              handed=handed)
    body = body if settings.diloco is None else settings.diloco.step(body, settings.device_mesh, split)
    moving, frozen = apart(shardings)
    scanned = scans_window(stepping, shapes, shardings, placement, split, sampled)
    # A window its step's alone commits at the scan's end; one of several steps apart (`_committed`).
    params = shardings.variables["params"]
    commit = (stepping.commit_body(shapes, copies, split, resting, params, handed=handed)
              if scanned and settings.accumulation == 1 and stepping.commit_body is not None else None)

    def step(current, held, batch, part):
        with (newton_schulz.released(settings.ns_group), keeping_gathered(settings.gathered),
              planned_gathering(settings.loop_gathered)):
            return window(current, held, batch) if scanned else stepped(current, held, batch, part)

    def window(current, held, batch):
        # Every microbatch of the step in one loop (its body traced and compiled once), each pooling the
        # window as a call of its own did, a window its step's alone committed after the last, as the host
        # committed it apart, and the step's outputs its microbatches' whole (`whole_step`): one call, no
        # conditional.
        # The state carried strongly typed, as a scan's carry holds its types across its iterations.
        held_types = jax.tree.map(lambda leaf: jax.lax.convert_element_type(leaf, leaf.dtype), current)

        def microbatch_step(carry, part):
            advanced, *output = stepped(carry, held, batch, part)
            return jax.tree.map(lambda leaf: jax.lax.convert_element_type(leaf, leaf.dtype), advanced), \
                tuple(output)

        carried, outputs = jax.lax.scan(microbatch_step, held_types, jnp.arange(split, dtype=jnp.int32))
        parts = [jax.tree.map(lambda leaf, at=at: leaf[at], outputs) for at in range(split)]
        objective = settings.objective
        if commit is None:
            return (carried, *whole_step(parts, reduce=objective.reduce_loss,
                                         shown=frozenset(objective.shown)))
        loss, metrics, finite, accepted, last = parts[-1]
        state = together(carried, held)
        early = [field for field in settings.layout.host if field not in late]
        advanced, loss, finite, committed = commit(stepping.fetched(state, shardings, early), loss, finite)
        parts[-1] = (loss, metrics, finite, accepted, dataclasses.replace(
            committed, own=last.own, unfinite_layer=last.unfinite_layer))
        return (apart(advanced)[0], *whole_step(parts, reduce=objective.reduce_loss,
                                                shown=frozenset(objective.shown)))

    def stepped(current, held, batch, part):
        # The body sees every field on the device; the out shardings
        # return the host-resident ones to pinned host memory.
        current = together(current, held)
        micro = microbatch(batch, part, split)
        early = [field for field in settings.layout.host if field not in late]
        has_batch_stats = (split > 1 and current.window is not None
                           and current.window.batch_statistics is not None)
        whole = model_inputs(stepping.device, batch) if has_batch_stats else None
        advanced, loss, aux, committed = body(stepping.fetched(current, shardings, early),
                                              model_inputs(stepping.device, micro), part, batch_tokens(micro),
                                              micro.get(CLOSES_WINDOW), whole)
        stepped, *rest = outcome(current, advanced, loss, aux, committed, batch, part == split - 1,
                                 batch_consumed(micro), split=split, part=micro,
                                 passes=loop_passes_given(micro))
        return (apart(stepped)[0], *rest)

    returned = (moving, replicated, replicated, replicated, replicated, replicated)
    return owned_program(step, in_shardings=(moving, frozen, placement, replicated),
                         out_shardings=returned, donate_argnums=0)


def commit_program[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], shapes, copies: dict,
                                    shardings: Placement[TrainState], replicated: NamedSharding, split: int):
    """The commit of the window a step's `split` microbatches pooled apart (`commits_apart`,
    `Transaction.commit_window`), as the step's program takes the state apart (`step_program`): the moving
    state, which it donates and returns committed, and the frozen tree, which it reads; with the step's last
    microbatch's loss and finiteness, the step's own after its commit. Its fields resting in host memory are
    fetched a chunk at a time as the step's commit fetches them (`Transaction.past`)."""
    settings = stepping.settings
    assert stepping.commit_body is not None
    late = tuple(set(COMMIT_FIELDS) & set(settings.layout.host))
    commit = stepping.commit_body(shapes, copies, split, {field: getattr(shardings, field) for field in late},
                                  shardings.variables["params"], handed=handed_in(shardings.compute))
    moving, frozen = apart(shardings)

    def committing(current, held, loss, finite):
        with newton_schulz.released(settings.ns_group):
            current = together(current, held)
            early = [field for field in settings.layout.host if field not in late]
            fetched = stepping.fetched(current, shardings, early)
            advanced, loss, finite, committed = commit(fetched, loss, finite)
            return apart(advanced)[0], loss, finite, committed

    return owned_program(committing, in_shardings=(moving, frozen, replicated, replicated),
                         out_shardings=(moving, replicated, replicated, replicated), donate_argnums=0)


def lowered_for[LossT, EffectsT](stepping: Stepping[LossT, EffectsT], objective: Objective[LossT, EffectsT],
                                 state: TrainState, batch: Batch, generation: str | GpuTarget, narrow: bool,
                                 xla_defaults: bool = False
                                 ) -> tuple[jax.stages.Lowered, jax.stages.CompilerOptions | None]:
    """The step `compile` builds first, traced as on a GPU of the CUDA `generation` and lowered for one
    (`dew.training._lowering`) on this process's devices. It traces on an abstract mesh of that GPU's
    devices, from which JAX's Pallas lowering reads the GPU, at the base rung its trainer put the
    objective at (`StepCompiler.at_base_rung`), its narrow copies where that rung keeps them (`narrow`), and
    the plan's first split: a run that does not fit splits its batch or recomputes more, no other kernel.
    A step whose state the host holds lowers its programs apart (`StepCompiler._lowered_host`). Beside it,
    the XLA options its plan compiles it under, a compile's limit aside (`unlimited`): the step's own
    (`step_options`), or at a rung of XLA's defaults (`xla_defaults`) those its modules need alone
    (`compiler_options`), as `FitSearch.compiled_options` chooses them; a step's fingerprint is its program
    under them (`dew.training.ahead._fingerprint`)."""
    settings = stepping.settings
    mesh = gpu_mesh(settings.device_mesh, generation)
    with assumed(generation), stepping.traced_on(mesh) as schedule, stepping_whole():
        state, batch = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype), (state, batch))
        split = splits(stepping.shape.rows, batch, mesh, settings.microbatches, stepping.shape.split)[0]
        placement, replicated = batch_shardings(mesh, batch), NamedSharding(mesh, P())
        candidate = candidate_for(stepping, state, batch, schedule, placement, replicated, split, narrow,
                                  mesh=mesh, platforms=('cuda',))
        # The plan's sizing of its largest layer over the variables as the target's mesh places them, as a
        # run's search sizes it over its placed ones (`StepCompiler`'s `gathered`).
        variables = candidate.prepared.variables
        gathered = layer_gathers(objective, variables, mesh.size)
        options = (compiler_options() or None if xla_defaults
                   else step_options(objective, candidate.micro, variables, mesh, gathered))
        return candidate.lowered, unlimited(options)
