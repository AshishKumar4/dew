"""The trainer: mesh, compiled step, EMA, checkpoints and logging.

What is learned is up to the objective (`dew.objectives.base`). The trainer creates the objective's variables
on the mesh, compiles one step over the global batch, and updates the EMA copy once per optimizer update. Side
effects go to the objects it was given: a `Checkpoints` for disk and a `Tracker` for numbers and artifacts.

Constructing a trainer opens nothing; the mesh, the compiled step and those objects' resources are created in
`fit`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import datetime
import functools
import hashlib
import logging
import os
import sys
import time
import types
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Generic, Literal, Unpack

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training import dynamic_scale as dynamic_scale_lib
from jax._src import core as jax_core
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P
from typing_extensions import TypeVar as DefaultTypeVar

from dew import _position
from dew._cleanup import attempted
from dew._coordination import agree_process_phase, agreed, agreed_same, broadcast_from_process_zero
from dew._records import JSON
from dew.batch import Batch, Variables, at_path, owned_dicts, placed_at, select, unboxed
from dew.checkpoints import Checkpoints, Resume
from dew.data.dataset import (
    Checkpointable,
    Closeable,
    DataPartition,
    Loader,
    PhasedStream,
    Position,
    ReadsInProcess,
    StepPhases,
    stream_identity,
)
from dew.data.handed import Handed
from dew.data.pipeline import Dataset, DeviceStep
from dew.data.plan import DataResume, PlanChanged, environment_changes
from dew.data.ramp import RampedStream
from dew.distributed.batches import (
    PREFETCH_DEPTH,
    DevicePrefetchIterator,
    batch_layout,
    batch_shardings,
    batch_signature,
    placed_abstract,
    shard_batch,
    split_fields,
)
from dew.distributed.host import snapshot
from dew.distributed.placement import Layout, MeshSpec, Placement, Validation, device_mesh, placed_shapes
from dew.held_updates import holds_back, waiting
from dew.inputs import Field, InputSpec
from dew.mesh import STAGE_AXIS, LayoutRefused, LogicalAxes
from dew.nn.backbones.looping import gathered_axes, stream_axes
from dew.nn.dense import NVFP4_HISTORY, NVFP4_PENDING, pending_amax
from dew.nn.finite import checked
from dew.nn.flops import MissingFlopsCount
from dew.nn.kernels.options import Compiling, attempting, shapes_of
from dew.nn.kernels.targets import GpuTarget
from dew.nn.kernels.templates import report
from dew.nn.numerics import Numerics
from dew.nn.protocols import GATHERED_COPY
from dew.nn.sharding import Link, Schedule, boxed, stacked_axes, tracing
from dew.objectives.base import (
    Aux,
    Initializer,
    Metric,
    Objective,
    Ratio,
    Recorded,
    TrainingScalar,
    taken_record,
)
from dew.objectives.drawn import Held, OwnedDraws, drawn_once, traced_draw
from dew.optim import OptimConfig, OptimizerSpec, declaring, layerwise, with_bounds
from dew.optim_schedules import (
    ScheduleBase,
    held_rates,
    scaled_rates,
    schedule_states,
    settable_rates,
    with_horizons,
    with_rates,
)
from dew.registry import Unrecordable
from dew.scores import Summary
from dew.state import MODEL_STATE, Accumulation, TrainState, apart, drawn_in, occupied, together
from dew.telemetry.instrumentation import StepFlops
from dew.telemetry.profile import region
from dew.telemetry.records import AxisLink, DataRestarted, FitStarted, Record, StepCompiled
from dew.training import faults, streaming
from dew.training._candidates import RunShape, Stepping, StepSettings, as_placed, prepared_for
from dew.training._fit import (
    Emptied,
    FitArguments,
    FitPlan,
    FitRun,
    HandedSplits,
    Resumed,
    Start,
    _rollout_admitted,
    _rollout_resumed,
    afresh,
    check_inputs,
    clocked,
    committed_resume,
    consumption_counted,
    counted_step,
    declarations,
    first_batch,
    fit_policies,
    handed,
    handed_splits,
    pooled_first,
    read_batch,
    restarted,
    restored,
    restored_or_restarted,
    resumed_on,
    settled_heap,
    stage_reached,
    staged,
    stages_of,
    unrecorded_parts,
    validation_read,
    waited_read,
)
from dew.training._windows import Windowing, empty_window
from dew.training._written import read_taken, reported_outcome, saved_checkpoint, saved_local_checkpoint
from dew.training.budget import Horizon, Pause, Plateau
from dew.training.cadence import Counted
from dew.training.compiler import Compiled, CompiledStep, StepCompiler, freshly_held, planned_over
from dew.training.cooldown import Cooldowns, Pending, check_branches, decay, resolved, schedule_ended
from dew.training.diloco import DiLoCo, dropped, grouped, rated, rates_set, windowed
from dew.training.display import TRAINER_SHOWN, TrainingDisplay
from dew.training.distributed import (
    HELD_APART,
    Produced,
    check_batch,
    check_stream,
    marked,
    microbatch_shapes,
    numbered,
    placed_start,
    ruled,
    stage_microbatches,
    start_compiling,
    step_reads,
    transferred_copy,
)
from dew.training.evaluation import EvalSuite, Evaluator, episodic
from dew.training.inspection import Inspection
from dew.training.interval import Interval, TokenClock, committed_tokens, copied, leaf_paths
from dew.training.memory import (
    CodeBounded,
    first_run,
    first_run_failed,
    recompute_record,
    refuse_wide_floats,
    remat_stated,
    split_share,
)
from dew.training.model_flops import TOKENS, TRAINING_FLOPS, model_shapes, prepare_counts, uncounted
from dew.training.narrow import HandedCopies
from dew.training.observe import Observe
from dew.training.phase_passes import PhasePasses, SampledPasses
from dew.training.planning import Candidate, Planned, Trials, read_whole, released, splits
from dew.training.policy import FitPolicy, Remat, UpdateBatch
from dew.training.profiling import ProfileWindow, owned_capture, pgle_runs, waited_export
from dew.training.reading import UNTIMED, reopenable, retimed
from dew.training.restoring import refuse_lost_reference, refuse_lost_waiting, waiting_restored
from dew.training.rollout import Rollout, _branched, _reported, _rollout_metrics
from dew.training.runtime import Preempted, PreemptionNotice, ready_process, signal_wake
from dew.training.selection import Best, rankings
from dew.training.stages import StageLocal
from dew.training.staging import fetched_state
from dew.training.startup import Startup, refuse_other_computation, resumed_step, run_data
from dew.training.tracker import Tracker
from dew.training.transaction import (
    PassesProgress,
    Transaction,
    loss_scale,
    numerics_read,
    refuse_unpassed_progress,
    traced_loss,
)

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dew.telemetry.profile import Profiler
    from dew.training.ahead import AheadOfTime, LaterPlans

StepFn = Callable[[TrainState, Batch], tuple[TrainState, jax.Array, Aux]]
"""A compiled step's body: the state and the global batch in, the new state,
the loss and the objective's report out."""

Loss = DefaultTypeVar("Loss", default=Ratio | jax.Array | float)
Effects = DefaultTypeVar("Effects", default=None)

_DEFAULT_MESH = MeshSpec()


def _closer(stream: Iterator[Batch]) -> Callable[[], None] | None:
    """`stream`'s close, where it states one."""
    return stream.close if isinstance(stream, Closeable) else None


def _closed(stream: Iterator[Batch]) -> None:
    """Close `stream`, where it states a close."""
    if (close := _closer(stream)) is not None:
        close()


def signature_digest(signature: Hashable) -> str:
    """The digest of a step's batch signature (`batch_signature`, keyed by its phase's passes), which names
    the step compiled for it in a run's records (`StepCompiled.signature`, `ProfileTraced.signature`),
    computed once a compile."""
    return hashlib.sha256(repr(signature).encode()).hexdigest()[:16]


def _refuse_two_remats[L, E](objective: Objective[L, E], fit: FitPolicy) -> None:
    """Refuse a run's remat (`FitPolicy.remat`) beside a model that states its own, as configured, before any
    climb: one states the step's recomputation, which a later phase's planner then takes as climbed."""
    if fit.remat != "auto" and remat_stated(objective):
        raise ValueError(f"a model that states its own remat trains at it; a run's remat {fit.remat!r} "
                         "states it for every module (FitPolicy.remat): state one")


def _custom_step_refusal(step, record: bool, inspection, rollout: Rollout | None,
                         sampled: SampledPasses | None) -> None:
    """Refuse what a custom step cannot serve (records of its Steps, an inspection of its update), and a
    rollout beside per-microbatch pass counts, sampling at the cap what each trains at its own (row 8272)."""
    if rollout is not None and sampled is not None:
        raise ValueError("a rollout samples one policy a step, not sampled_passes' count a microbatch")
    if step is not None and (record or inspection is not None):
        raise ValueError("a custom step builds its own Steps, which TrainerAdvanced(record=True) cannot "
                         "reach, and commits no update an inspection reads: build Step(record=True), report "
                         "its arrays")


@dataclasses.dataclass(frozen=True)
class TrainerAdvanced(Generic[Loss, Effects]):
    """What a `Trainer` sets beyond its everyday settings: where its state lives, how it steps, what it
    measures, inspects or compiles ahead, each the trainer's default where unset."""

    layout: Layout | None = None
    """Where the state lives (`Layout`), whose rules name the mesh's axes (`Layout.data_axes` its rows');
    None, the run's layout chooser decides (`dew.training.streaming.laid_start`)."""
    rollout: Rollout | None = None
    """Runs once per batch read, before the step and outside replay."""
    data_resume: DataResume = "relaxed"
    """How a resume treats its data: "relaxed" starts it again where its plan differs, "exact" refuses."""
    skip_nonfinite: bool = False
    """Skip a step that is not finite, which a run otherwise takes and stops at (training.md)."""
    step: Callable[[Objective[Loss, Effects], optax.GradientTransformation], StepFn] | None = None
    """Replaces the built-in transaction. A custom step then owns the clocks, the scaler, the EMA and the
    mutable writes, and the compiled wrapper owns only the attempted-step counter; it passes a model that
    reads the run's progress it (`PassesProgress`)."""
    dynamic_scale: bool | dynamic_scale_lib.DynamicScale = False
    """Scale the loss dynamically, as a float16 compute needs (`loss_scale`)."""
    profile: ProfileWindow | None = None
    """The steps a profiler traces (`ProfileWindow`)."""
    lower_for: str | GpuTarget | None = None
    """A CUDA generation the first step is lowered for in place of compiling it (`_lowering.Lowered`), or a
    GPU's own target (`generation.gpu_target()`: an attached GH200's SKU, its facts its own, where a
    generation names its canonical GPU's: the kernel tuner's, `tools/kernel_picks.py`)."""
    ahead: AheadOfTime | None = None
    """A step compiled ahead (`dew.training.ahead`), run as the first step where it is that program; one
    compiled without its GPU kind's tuned choices (`AheadOfTime.tuned`) is not run: the run compiles its
    step as without it, said once (`AheadOfTime.runnable`)."""
    tune_kernels: bool = False
    """Opts in to the tuner (`dew.nn.kernels.tuning.tune`), else each launch takes its derived config. It
    measures each of Dew's own launches that declares variants to time (`KernelOp`); tokamax's flash kernel
    runs at tokamax's heuristic config, which it does not measure."""
    record: bool = False
    """Each step returns in its metrics what each evaluation sampled or passed (`taken_record`)."""
    links: Mapping[str, Link] | None = None
    """An axis's `Link` by name, in place of measuring it (`_links`)."""
    inspection: Inspection | None = None
    """What the run watches at its sampled steps (`dew.training.inspection`)."""
    param_dtype: str | None = None
    """The dtype fresh parameters are stored in (Flax's `param_dtype`); None, each module's own."""
    diloco: DiLoCo | None = None
    """Trains the mesh's diloco groups apart, every few updates averaged (`dew.training.diloco`)."""
    phase_passes: Sequence[int] | None = None
    """A looped model's count of passes a phase of the run's data (`dew.training.phase_passes`)."""
    sampled_passes: SampledPasses | None = None
    """A looped model's pass count drawn per microbatch (`dew.training.phase_passes`)."""
    numerics: Numerics | None = None
    """The run's numerics (`dew.nn.numerics.Numerics`), a run config's `trainer.precision`: every program
    the trainer traces runs under its products, forms, low-precision recipe and outputs
    (`generation.run_precision`), its entry points' and a step compiled ahead's (`under_numerics`), the
    parameters it draws fresh are stored in its `dtypes.params` and its `loss_scaling` scales the loss
    (`numerics_read`); a model it trains computing in another dtype than its `dtypes.compute` is refused.
    It states what `param_dtype` and `dynamic_scale` state, so it is set without them."""


def _objective_axes(objective: Objective[Loss, Effects]) -> Callable[[], dict[tuple[str, ...], LogicalAxes]]:
    """Read `objective`'s declared parameter axes (`Objective.parameter_axes`) without closing over its
    `Trainer`, so `declaring` never pins a dropped trainer and its compiled executables through its
    optimizer."""
    return lambda: objective.parameter_axes


class Trainer(Generic[Loss, Effects]):
    """Runs an `Objective`: gradients, sharding, EMA, checkpoints and logging."""

    _examples: int | None = None  # the bound of a run on the examples clock (`TrainState.consumed`)
    layout: Layout
    """Where the run's state lives (`Layout`): the one it was given, or the one a fresh run chose
    (`layout_choice`), as its objective places its trees (`_laid_out`)."""
    layout_choice: streaming.Choice | None = None
    """The plans a fresh run chose its layout among (`dew.training.streaming.laid_start`), None before its
    start."""

    _counting = False
    """Whether its read counts its passes on the host for a cadence of them (`_reading`), set as it reads."""

    def __init__(
        self,
        objective: Objective[Loss, Effects],
        optimizer: OptimizerSpec | OptimConfig | optax.GradientTransformation,
        *,
        key: int | jax.Array = 0,
        lr: float | None = None,
        schedule: ScheduleBase | None = None,
        clip: float = 0.0,
        accumulation: int | None = None,
        update_tokens: int | None = None,
        split: int | Literal["auto"] = "auto",
        remat: Remat = "auto",
        microbatches: int | None = None,
        mesh: MeshSpec | Mesh = _DEFAULT_MESH,
        checkpoints: Checkpoints | None = None,
        tracker: Tracker | None = None,
        advanced: TrainerAdvanced[Loss, Effects] | None = None,
    ):
        """Hold everything a run needs, without opening any of it.

        The mesh, the compiled step and the capabilities' resources come into being in `fit`, so constructing
        a Trainer allocates nothing.

        `optimizer` is an optimizer's spec (`Muon()`, `AdamW(b2=0.95)`), run at `lr`, or along `schedule`, its
        peak `lr` where it names none, its gradient's norm clipped to `clip` where that is above 0
        (`OptimConfig`, which each `fit` builds over its updates); an `OptimConfig`, which states those
        itself; or an optax transformation, which states its own rate. The run steps the objective's
        (`Objective.optimizer`), made from it. One optimizer update adds up `accumulation` batches, or the
        batches of `update_tokens` tokens, a whole number of the data's token batches, which `fit` reads its
        steps from; neither named, one batch (`UpdateBatch`). `split` is the microbatches each step's batch
        is read in, its rows split evenly, and `remat` what the step recomputes, each "auto", the planner's
        (`compile`), by default; under a mesh of pipeline stages `microbatches` is those the stages feed, a
        multiple of them, None one a stage (`FitPolicy`). `mesh` is a `MeshSpec` or a native
        `jax.sharding.Mesh` of any axes. `advanced` holds the rest, what a run sets where it lays its state
        out, steps, measures or inspects otherwise than by default (`TrainerAdvanced`).
        """
        advanced = TrainerAdvanced() if advanced is None else advanced
        if isinstance(optimizer, OptimizerSpec):
            optimizer = OptimConfig(optimizer=optimizer, lr=lr, schedule=schedule, clip=clip)
        elif lr is not None or schedule is not None or clip:
            raise ValueError(f"lr, schedule and clip set an optimizer spec's run (Trainer(objective, Muon(), "
                             f"lr=3e-4)); {type(optimizer).__name__} states its own")
        update = UpdateBatch(batches=accumulation, tokens=update_tokens)
        fit = FitPolicy(split=split, remat=remat, microbatches=microbatches)
        layout, rollout, step, record = advanced.layout, advanced.rollout, advanced.step, advanced.record
        inspection, diloco, sampled_passes = advanced.inspection, advanced.diloco, advanced.sampled_passes
        dynamic_scale, links, data_resume = advanced.dynamic_scale, advanced.links, advanced.data_resume
        param_dtype, self.numerics = advanced.param_dtype, advanced.numerics
        if self.numerics is not None:
            if param_dtype is not None or dynamic_scale is not False:
                raise ValueError("a run's numerics name its parameter dtype and loss scaling: set "
                                 "TrainerAdvanced's numerics, or its param_dtype and dynamic_scale")
            dynamic_scale, param_dtype = numerics_read(objective, self.numerics)
        self.objective = objective
        # A config's groups take what the objective draws fresh (`OptimConfig.claiming`); a built one keys.
        self._given = optimizer if isinstance(optimizer, optax.GradientTransformation) else None
        if isinstance(optimizer, optax.GradientTransformation):
            given = objective.optimizer(optimizer)
            # A transformation built by a layer-wise config that the objective runs as given (`layerwise`).
            self._layerwise = layerwise(given)
            self._config, self._optimizer = None, declaring(given, _objective_axes(objective))
        else:
            self._layerwise = False
            self._config, self._optimizer = optimizer.claiming(*objective.fresh_trained()), None
        from dew.nn.inputs import seed_of
        # A seed's key is made when first read, after `fit` readies the process (`key`).
        self.seed, self._given_key, self._key = seed_of(key), key, None
        self.mesh = mesh
        # An update's steps are its batches, or one until `fit` reads its tokens' (`UpdateBatch.of_tokens`).
        self.update, self.fit_policy, self.accumulation = update, fit, update.stated_batches
        self._update_read = update.tokens is None
        self.split = stated = fit.stated_split
        # How a resume treats its data (`DataResume`): relaxed starts it again where its plan differs.
        self.data_resume: DataResume = data_resume
        self.skip_nonfinite = advanced.skip_nonfinite
        self._microbatches, self._loss_scale = fit.microbatches, loss_scale(dynamic_scale)
        self.dynamic_scale = self._loss_scale is not None
        # A loss scale stated by a flag alone is a value a step's trace can be kept by (`_step_key`).
        self._scaled = dynamic_scale if isinstance(dynamic_scale, bool) else None
        self.checkpoints = checkpoints
        self.tracker, self.step, self.rollout = tracker, step, rollout
        _custom_step_refusal(step, record, inspection, rollout, sampled_passes)
        _refuse_two_remats(objective, fit)
        self.record = record
        self.records: list[Recorded] = []
        self.profile = advanced.profile
        self.lower_for, self.tune_kernels = advanced.lower_for, advanced.tune_kernels
        self.inspection, self.param_dtype, self.diloco = inspection, param_dtype, diloco
        self.phase_passes = PhasePasses.of(objective, advanced.phase_passes, sampled_passes)
        # The later data phases' steps of the fit in progress, planned off its loop (`LaterPlans`).
        self._later: LaterPlans | None = None
        if diloco is not None:
            diloco.admits(() if layout is None else layout.host, record)
        # Where the fit ladder stands and the links its traces read (`StepCompiler`), and what the last
        # compile found (`Compiled`), which `plan`, `memory`, `executable`, `step_flops` and `links` read.
        # A step compiled ahead is taken once the process is readied (`_handed_ahead`): constructing a trainer
        # opens no backend.
        self._ahead_handed = advanced.ahead
        self._compiler = StepCompiler(objective, links, None, self.phase_passes, fit.remat)
        self._compiled: Compiled | None = None
        # Whether a step has run since the last compile proved its plan fits (`memory`).
        self._unproven = False
        # The last validation of the state between steps (`validate`): as placed, then as each step holds it.
        self.validation: Validation | None = None
        self._display, self._draws = TrainingDisplay(), OwnedDraws()
        self._refusal: str | None = None
        # Why this run's checkpoints describe no model to load, said once.
        self._unrecorded: str | None = None
        # The run's batches' cut (`RunShape`); a layout stated is kept, `Layout()` too (row 9016).
        self._shape, self._layout_stated = RunShape(split=stated), layout is not None
        self._given_layout = Layout() if layout is None else layout
        self._laid_out(self._given_layout)

    @property
    def optimizer(self) -> optax.GradientTransformation:
        """The optimizer the run's steps commit with, once built over its length
        (`StepSettings.optimizer`)."""
        return self._settings().optimizer

    def _settings(self, objective: Objective[Loss, Effects] | None = None) -> StepSettings[Loss, Effects]:
        """What this trainer states of the step it compiles, as it stands (`StepSettings`): the one place a
        compile reads them from."""
        return StepSettings(self.objective if objective is None else objective, self._optimizer, self.layout,
                            self.device_mesh, self.accumulation, self.step, self.dynamic_scale, self.diloco,
                            self.tune_kernels, self.inspection, self.microbatches, self.record,
                            self.lower_for, self.state_mesh, self.skip_nonfinite, self._compiler.ns_group,
                            self._config if self._config is not None else self._given,
                            gathered=self._compiler.gathered, loop_gathered=self._compiler.loop_gathered)

    # ------------------------------------------------------------------ The state
    # ------------------------------------------------------------------

    @numbered
    def initial_state(self, initializer: Initializer | None = None,
                      key: int | jax.Array | None = None) -> TrainState:
        """Build the state a fresh run starts from, a DiLoCo run's with its groups' copies (`DiLoCo.started`),
        every layer whole, which a stage-local step stacks by stage (`_staged_start`). It is pure, so `fit`
        traces it once for its shapes and once, sharded, for its values.

        Both inputs default to the run's own, and `place` passes them explicitly so that what it compiles
        takes them as arguments. A held checkpoint then reaches the device as an argument instead of a
        constant embedded in the executable. This is the only implementation of the state, so a subclass
        overrides it here and every path sees the override. An update of tokens is refused before a loader
        states its batches, which size the state's window (`_update_known`).
        """
        self._update_known()
        initializer = self.objective.initializer if initializer is None else initializer
        from dew.nn.inputs import request_key
        ready_process()  # A key given here opens the backend as the run's does (`key`).
        key = self.key if key is None else request_key(key)
        if not self.host_master and jax_core.trace_state_clean():
            # One program of this body (`drawn_once`), kept by the class only over the objective's own
            # initializer, the one its key states (rows 8985, 9092), in its own draws where that key owns it.
            own = jax.tree.structure(initializer) == jax.tree.structure(self.objective.initializer)
            stated = self._step_key(self.objective, self._compiler) if own else None
            return drawn_once(self._fresh_state, initializer, key, HELD_APART,
                              kept=stated and (stated, type(self), "fresh"), owner=self._draws)
        return self._fresh_state(initializer, key)

    def _fresh_state(self, initializer: Initializer, key: jax.Array) -> TrainState:
        """`initial_state`'s body, which an override reaches through the base alone (`super()`)."""
        init_key, run_key = jax.random.split(key)
        initialized = initializer(init_key)
        # The state's trees as dicts of its own, whichever Flax container they came in, so its placement,
        # updates, written-back collections (`write_back`) and restores share one structure.
        params = drawn_in(owned_dicts(unboxed(initialized)), self.param_dtype, self.objective, self.numerics)
        if "params" not in params:
            raise ValueError(
                f"the objective's tree has no params collection, only {sorted(params)}; "
                "the optimizer moves params and treats every other collection as state")
        # The optimizer reads the axes the tree boxes (`optim.declaring`), Muon's grouping among them, each
        # rule a stage-local run's leaves as its layers (`StageLocal.held`).
        with self._staging.held():
            opt_state = self.optimizer.init(params["params"])
        ema = self.objective.ema
        reference = ema is not None and self.objective.ema_is_reference
        if NVFP4_HISTORY in params and holds_back(opt_state):
            # What the calls an optimizer applies no update in record waits for the one that does (row 12994).
            params = {**params, NVFP4_PENDING: pending_amax(params[NVFP4_HISTORY])}
        state = TrainState(
            step=jnp.zeros((), jnp.int32),
            microstep=jnp.zeros((), jnp.int32),
            updates=jnp.zeros((), jnp.int32),
            # A state of its own, the given scale's leaves copied by the transfer, compiling no program: the
            # step donates the state.
            scale=None if self._loss_scale is None else jax.tree.map(transferred_copy, self._loss_scale),
            window_size=jnp.asarray(self.accumulation, jnp.int32),
            variables=params, opt_state=opt_state,
            # The average starts equal to the parameters but as its own buffers, copied by the transfer: the
            # step donates the state, and a buffer can be donated once. No amax history is averaged: an
            # averaged forward reads the committed one (`with_ema`); but a frozen reference
            # (`Objective.ema_is_reference`: DPO's, GRPO's) holds its start's histories with its start's
            # weights (row 12993). What waits to roll (`NVFP4_PENDING`) is the live run's, never averaged.
            ema=None if ema is None else jax.tree.map(transferred_copy, select(
                params, lambda path: path[0] != NVFP4_PENDING and (path[0] != NVFP4_HISTORY or reference)
                and ema.select(path))),
            key=run_key,
            consumed=None if self._shape.examples is None else jnp.zeros((), jnp.int32),
            deferred=waiting(opt_state))
        return state if not self.diloco else self.diloco.started(state, self.device_mesh)

    def _as_step(self, state: TrainState) -> TrainState:
        """`state` (`initial_state`'s, `stored`'s) held and placed as the step holds it, as `fit` starts."""
        return self._staging.supplied(self._staging.received(self.objective, state), self.shardings)[0]

    def stored(self, state: TrainState) -> TrainState:
        """`state` with a stage-local run's layers back on `layers_N`, whole on every stage, every mirror
        alike: for a reader by layer name (an export), at the cost of every layer on every device."""
        return self._staging.stored(state)

    def _staged_start(self, initializer: Initializer | None = None, key: int | jax.Array | None = None
                      ) -> TrainState:
        """`initial_state` as the step holds it, a stage-local run's layers stacked by stage (`_as_step`): the
        state built first, so the layout reads the shapes its draw recorded (`Objective.drawn_shapes`)."""
        state = self.initial_state(initializer, key)
        return self._staging.state(state, self._staging.staged)

    @property
    def key(self) -> jax.Array:
        """The run's PRNG key: the one it was given, or its seed's, made when first read, which every
        path that builds state does, after readying the process (`ready_process`) and outside any
        trace: constructing a trainer opens no backend before its flags and cache are set."""
        if self._key is None:
            from dew.nn.inputs import request_key
            ready_process()
            with jax.ensure_compile_time_eval():
                self._key = request_key(self._given_key)
        return self._key

    def _reading(self, loader: Loader, prefetch: int = PREFETCH_DEPTH, *, examples=None, steps=None) -> None:
        """Take `loader`'s device steps, each phase's (`PhasePasses.read`), prefetch and clock (`clocked`),
        and the batches its steps read, each phase's (`Loader.batches`), which every split a plan takes cuts
        (`splits`), as fit and compile-ahead do."""
        progress = self._config is not None and self._config.reads_progress()
        # An update of tokens pools as many of the loader's token batches (`UpdateBatch.of_tokens`), known
        # from here on, for every step a fit or a caller's own compile takes.
        self.accumulation = self.update.of_tokens(loader.each_token_batch)
        self._update_read = True
        self.phase_passes.read(loader.each_device)
        examples = clocked(examples, steps, bound_ends=loader.bound_ends,
                           custom_progress=self.step is not None and progress)
        if (examples is None) != (self._shape.examples is None):
            vars(self).pop("_staging", None)  # read for the other clock's commit (`_staging`)
        # Unstaged until its stream is read (`staged`): no ramp of a fit before, nor its batches read whole.
        self._shape = dataclasses.replace(
            self._shape, prefetch=prefetch, rows=loader.batches or (loader.batch,), ramp=(),
            stage_starts=frozenset(), split=self._given_split if self._shape.ramp else self._shape.split,
            examples=examples)
        # A read counting its passes for a cadence (`Loader.pass_examples`, no epochs bound), on the host.
        self._counting = (self._shape.examples is None and loader.epochs is None
                          and loader.pass_examples is not None)

    @functools.cached_property
    def device_mesh(self) -> Mesh:
        """The device mesh (`device_mesh`), built on first use."""
        return device_mesh(self.mesh)

    @property
    def microbatches(self) -> int:
        """The microbatches a pipelined step feeds through the stage axis (`stage_microbatches`)."""
        return stage_microbatches(self.device_mesh, self._microbatches)

    def _laid_out(self, layout: Layout) -> None:
        """Lay the state out by `layout` as the objective places its trees (`Objective.placement`; ledger
        2777): the one construction of a trainer's layout, given or chosen (`streaming.laid_start`). A step
        reads its batch whole where the layout, the run or its ramp asks (`read_whole`, `staged`), else in
        the split stated,
        which a phase planned afresh plans under (`_compiled_for`; None where the planner chooses), until a
        pooling window or the first plan decides; what was derived of a layout before is derived again; a
        host state beside per-microbatch pass counts refused, however the layout came (rows 8400, 8440)."""
        if self.phase_passes.sampled is not None and "variables" in layout.host:
            raise ValueError("sampled_passes runs each count at its cap's plan where devices hold the state")
        self.layout = self.objective.placement(layout)
        whole = read_whole(self.accumulation, self.split, self.step, self.layout, self.rollout, self.mesh)
        self._given_split = 1 if whole is not None else self.split
        self._shape = self._afresh_shape()
        for derived in ("state_mesh", "_staging"):
            vars(self).pop(derived, None)

    @property
    def host_master(self) -> bool:
        return "variables" in self.layout.host

    @functools.cached_property
    def state_mesh(self) -> Mesh:
        if not self.host_master:
            return self.device_mesh
        from dew.distributed.host import companion_mesh
        return companion_mesh(self.device_mesh)

    def _step_key(self, objective: Objective[Loss, Effects], compiler: StepCompiler) -> Hashable | None:
        """A value of everything this trainer's step traces from beside its arguments, equal for two trainers
        whose steps trace alike, so a refit or a resume in the same process reads the step its equal traced
        (`dew.training._candidates.candidate_for`; row 3873), and the start it traced (`traced_draw`): the
        objective's own (`Objective.trace_key`, its EMA among it) at its current rung, the optimizer's config
        and the updates or examples it was built for, or an Optax transformation given built by the object
        given (`Held`: a trainer handed it again reads the step, PF03), the device steps of the step
        `compiler` builds (`PhasePasses.device`), and every setting the step reads, its mesh by its value (a
        `MeshSpec`, or a mesh given built by its devices and axes, which `frozen_value` refused as a context
        decorator's callable, so a trainer given one traced its step at every fit and every plan's rung
        again); its links the candidate's key's (row 6022). None where a value states none of it: an
        objective that states no trace, a custom step, a device step or a setting compared by identity
        (`frozen_value`), a loss scale given built, stated links, a run measuring its kernels' configs, or a
        key that hashes by nothing (a module whose field holds a mapping)."""
        from dew.objectives.base import UNKEYED, frozen_value, stated_trace

        stated = stated_trace(objective)
        if (stated is None or self.step is not None or self._scaled is None or compiler.stated_links
                or self.tune_kernels):
            return None
        settings = frozen_value((self._config, compiler.phase_passes.device, self.layout, self.inspection,
                                 self.param_dtype, self.diloco))
        if settings is UNKEYED:
            return None
        given = None if self._given is None else Held(self._given)
        key = (type(objective), stated, settings, self.mesh, given, self._shape.updates,
               self._shape.examples, self._microbatches, self.accumulation, self.split, self._scaled,
               self.lower_for, compiler.narrow, self.record, self.skip_nonfinite, self.phase_passes.sampled)
        try:
            hash(key)
        except TypeError as unhashable:
            # A module the objective states by itself whose field holds an open value (a mapping a layer
            # kind names) hashes by none of it: the step states no value it is kept by, and traces again.
            _log.debug("a step keyed by no value is traced at each compile: %s", unhashable)
            return None
        return key

    def _stepping(self, objective: Objective[Loss, Effects] | None = None,
                  compiler: StepCompiler | None = None) -> Stepping[Loss, Effects]:
        """What a fit search's candidates read of this trainer beside its public fields, as it stands
        (`dew.training._candidates.Stepping`): its step built from `objective` and climbed on `compiler`,
        the trainer's own where not given (a later phase's off the loop, `dew.training.ahead.LaterPlans`), at
        the device steps of the step it builds (`PhasePasses.device`, `compiler`'s)."""
        objective = self.objective if objective is None else objective
        compiler = self._compiler if compiler is None else compiler
        bound, device = functools.partial, compiler.phase_passes.device
        return Stepping(self._settings(objective), bound(self._step_key, objective, compiler), self.shardings,
                        bound(self._loss_shape, objective=objective, device=device), self._staging,
                        bound(empty_window, self._windowing(device), objective=objective), device,
                        bound(self._step_body, objective=objective),
                        bound(fetched_state, layout=self.layout), self._traced_on, self._shape,
                        self._validation, self._builds_window,
                        bound(self._window_of, objective=objective, device=device),
                        bound(self._commit_body, objective=objective))

    @functools.cached_property
    def _staging(self) -> StageLocal:
        """Where the step keeps each pipelined run stacked by stage (`StageLocal.of`); none for a CPU-owned
        state, which streams its stack's banks, nor a DiLoCo run, whose groups' copies stack apart. An
        optimizer read layer by layer (`OptimConfig.stacked`, `layerwise`) is trusted to; any other is read as
        its commit calls it, handed the run's progress where it is bounded in examples."""
        built = self._config.stacked() if self._config is not None else self._layerwise
        local = self.layout.stage_local and self.diloco is None and not self.host_master
        return StageLocal.of(self.objective, self.device_mesh, optimizer=None if built else self.optimizer,
                             local=local, progressed=self._shape.examples is not None)

    def _groups(self, state: TrainState) -> dict[str, str] | None:
        """Where the optimizer's split sent each parameter (`OptimConfig.groups`), read under the axes the
        modules boxed, as the optimizer's state was initialized; None for an optimizer given built."""
        if self._config is None:
            return None
        with self._declared():
            return self._config.groups(state.variables["params"])

    @ruled
    def shardings(self, state: TrainState) -> Placement[TrainState]:
        """Return where each field of `state` is placed, on the axes that suit its kind.

        Parameter gradients follow parameters, replay records follow batches, and the layout's host-resident
        fields go in pinned host memory. Under a CPU-owned state, the frozen collection is the exception: it
        stays where the realization reads it (`execution.resident`) for the whole run.
        """
        with self._declared():
            return self._staging.placed(state, self._shardings)

    def _declared(self):
        """The context in which the layout, the optimizer and the step read the axes the objective's
        modules box: every one, which placement filters by its rules (`Layout._declared`), each rule a
        stage-local run's leaves as its layers (`StageLocal.held`)."""
        return self._staging.held(boxed(self.objective.parameter_axes))

    def _shardings(self, state: TrainState) -> Placement[TrainState]:
        mesh = self.state_mesh
        if state.inner is not None:  # DiLoCo's groups' copies, each on its own devices (`grouped`)
            return grouped(self._shardings, state)
        params, frozen = dict(state.variables), ()
        if self.host_master:
            from dew.training.execution import frozen_trees, stack_sites
            frozen = tuple(frozen_trees(params, stack_sites(self.objective, params)))
            for path, _, _ in frozen:
                params = placed_at(params, path, {})
        handed = None if state.compute is None else state.compute.get(GATHERED_COPY)
        compute = None if state.compute is None else (
            {name: tree for name, tree in state.compute.items() if name != GATHERED_COPY} or None)
        placed = self.layout.shardings(mesh, dataclasses.replace(state, variables=params, accumulation=None,
                                                                 compute=compute))
        placed = placed if self.host_master else self.layout.hosted(placed, state)
        stacked = NamedSharding(mesh, P(stacked_axes(
            mesh, gathered_axes(stream_axes(self.layout.axis_rules)))))
        if handed is not None:
            # A window's handed copies of its looped block, stacked over the gathered axes' devices
            # (`looping.handed_copy`).
            copies = jax.tree.map(lambda _: stacked, handed)
            placed = dataclasses.replace(placed, compute={**(placed.compute or {}), GATHERED_COPY: copies})
        for path, tree, sites in frozen:
            placed = dataclasses.replace(placed, variables=placed_at(
                placed.variables, path, self._frozen_shardings(state, path, tree, sites)))
        accumulation = state.accumulation
        if accumulation is None:
            return placed
        replicated = NamedSharding(mesh, P())
        pending = jax.tree.map(lambda _: replicated, accumulation)
        def buffered_shardings(tree, batches):
            if tree is None:
                return None
            sample = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape[1:], x.dtype), tree)
            layout = batch_shardings(mesh, sample) if batches else self.layout.shardings(mesh, sample)
            return jax.tree.map(lambda s: NamedSharding(mesh, P(None, *s.spec)), layout)
        # A handed copy's partial sum (a leaf of one more axis than its parameter) stacked as the copy is.
        pending = dataclasses.replace(pending,
            gradient=None if accumulation.gradient is None else jax.tree.map(
                lambda spec, held, param: stacked if held.ndim == param.ndim + 1 else spec,
                placed.variables["params"], accumulation.gradient, state.variables["params"]),
            batches=buffered_shardings(accumulation.batches, batches=True),
            variables=buffered_shardings(accumulation.variables, batches=False))
        return dataclasses.replace(placed, accumulation=pending)

    @numbered
    @ruled
    def validate(self, batch: Batch | None = None, *, steps: int | None = None) -> Validation:
        """What `fit` checks of the state before it places it (`Layout.validate`), read without
        placing anything, so a run is checked on a CPU host before a costly launch.

        The state is a fresh run's: its parameters, optimizer state and EMA, and, given one global `batch` as
        the run reads it (its arrays as the run places them, `placed_abstract`, as a fit's check and plan read
        its first), the accumulation its steps pool where `accumulation` is above 1, read in the first of the
        splits its plan may take whose devices hold it, the trainer's own where it fixes one (`splits`). It
        leaves out the narrow copies a step may read (`TrainState.compute`), which the plan drops first where
        the step does not fit with them. An `OptimConfig` is built over `steps`, as `fit(steps=...)` builds
        it. A trainer on compile-only GPUs (`dew.nn.kernels.generation.compile_only_gpus`) checks it against
        the memory stated for them, on a host that holds none.

        Raises what `fit` raises before placing the state: `LayoutRefused` for a state over a device's memory
        or a layout that replicates too much of the model, and ValueError for rules that name an axis the
        mesh lacks.
        """
        self._horizon(None if steps is None else steps // self.accumulation)
        state = jax.eval_shape(self._staged_start)
        if batch is None:
            return self._validated(state)[1]
        return self._fitting(state, placed_abstract(
            self.device_mesh, marked(DataPartition(), self._counted_batch)(batch), whole=True))

    def _validated(self, state: TrainState) -> tuple[Placement[TrainState], Validation]:
        """`state`'s placement and what `Layout.validate` reads of the state it places, as the
        layout placed it, once every refusal before a placement passed: a float the devices
        cannot hold, a layout that replicates too much and a state over a device's memory."""
        refuse_wide_floats(state, self.device_mesh)
        shardings = self.shardings(state)
        variables, placement = state.variables, shardings.variables
        if self.host_master:
            # A CPU-owned run's frozen banks, read as the layers the layout placed.
            from dew.inference.banks import row_sharding, shape_rows, spread
            from dew.training.execution import frozen_trees, stack_sites
            for path, tree, _ in tuple(frozen_trees(variables, stack_sites(self.objective, variables))):
                variables = placed_at(variables, path, spread(tree, shape_rows))
                placed = at_path(placement, path)
                assert isinstance(placed, Mapping), path
                placement = placed_at(placement, path, spread(
                    placed, lambda sharding, count: [row_sharding(sharding)] * count))
        with self._declared():
            self._staging.check(self.layout, variables, placement, self.device_mesh)
        self.validation = self._validation(placed_shapes(dataclasses.replace(state, variables=variables),
                                                         dataclasses.replace(shardings, variables=placement)))
        _log.info("the state holds %.2f GiB on its fullest device between steps",
                  max(self.validation.device_bytes.values()) / 2 ** 30)
        if self.validation.by_shape:
            # A parameter whose module declares no axes keeps the shape heuristic (training.md, the layout).
            _log.info("the layout placed %d parameters by their shape, their modules declaring no axes: %s",
                      len(self.validation.by_shape), ", ".join(self.validation.by_shape))
        return shardings, self.validation

    def _validation(self, placed: TrainState) -> Validation:
        """`Layout.validate` of `placed`, read in every axis the modules box, which every process
        agrees, each reading its own devices' memory."""
        with self._declared():
            return agreed("state placement", functools.partial(
                self.layout.validate, self.device_mesh, placed))

    @numbered
    @ruled
    def place(self) -> tuple[TrainState, Placement[TrainState], bytes | None]:
        """Put the state on the mesh, fresh or restored, once `validate`'s checks pass.

        It returns the state with its shardings and the data position a resume continues from, the state as
        the step holds it, which `compile` takes: a pipelined run's layers stacked by stage, and a one-stage
        scan's runs of parameters stacked as the scan reads them; `stored` reads it on its stored layers.
        """
        return self._placed(self._started(), positioned=True)

    def _taking(self) -> contextlib.AbstractContextManager[None]:
        """The block a run builds its start and its first step's copies in: a run handed a step compiled
        ahead runs the programs compiled with it as compiled (`AheadOfTime.taking`), compiling none."""
        return contextlib.nullcontext() if self._compiler.ahead is None else self._compiler.ahead.taking()

    def _handed_ahead(self) -> None:
        """Take the step compiled ahead this trainer was handed, once the process is readied
        (`ready_process`, the backend opened at the run's share): the compiler runs it where it is tuned or
        the run's compile would tune nothing either, a step of another target refused
        (`AheadOfTime.runnable`), again at each try; a fit takes it before it reads a batch, a placement
        before it places, a compile before it compiles."""
        if self._ahead_handed is None:
            return
        ready_process()
        # Held until it is taken: a step refused here is refused again at the next fit or compile.
        self._compiler.ahead = self._ahead_handed.runnable(list(self.device_mesh.devices.flat))
        self._ahead_handed = None

    def _started(self, resume: Resume = "auto", known: Resumed | None = None) -> Start:
        """What placing the state reads before it places anything: the objective's held tree and the key,
        resolved once (the shapes and the values one input through one overridable method, the objective
        asked once for what it holds); the state's shapes; the checkpoint a run resumes from as `resume` says
        (`Checkpoints.resumed`), every process's alike; and its placement once checked (`_validated`)."""
        initializer, key = self.objective.initializer, self.key
        self._handed_ahead()
        if self.host_master:
            from dew.distributed.host import transfer
            key = transfer(key, NamedSharding(self.state_mesh, P()))
        # Its kernels certified on the GPU the run targets, outside the mesh its step traces under (row 6824);
        # a host step's start traced on the CPU companion it is built on (`placed_host`, row 10569).
        with report.targeting(self.device_mesh), (jax.default_device(self.state_mesh.local_devices[0])
                                                  if self.host_master else contextlib.nullcontext()):
            stated = self._step_key(self.objective, self._compiler)
            # The kept trace's owner: the class, or the instance where it overrides `initial_state`, which may
            # read its own fields (row 8956: two instances of one subclass shared the first's).
            owner = Held(self) if type(self).initial_state is not Trainer.initial_state else type(self)
            draw = traced_draw(self._staged_start, initializer, key, HELD_APART, stated and (stated, owner),
                               owner=self._draws)
        abstract, checkpoints = draw.abstract, self.checkpoints
        # Each process lists the checkpoints itself, one listing may lag another's: all resume or none.
        # The step a fit's start read already (`known`, `_resumed`), else as `resume` asks.
        step = known.step if known is not None else resumed_step(self, resume)
        if checkpoints is not None and step is not None:
            abstract = self._staging.state(abstract.with_window(checkpoints.accumulation_template(step)),
                                          self._staging.staged_shapes)
        shardings, validation = self._validated(abstract)
        return Start(initializer, key, abstract, draw.through, draw.built, step, shardings, draw.replay,
                     validation.device_bytes, kept=stated is not None,
                     numerics_admitted=known is not None and known.numerics_admitted,
                     training=None if known is None else known.training)

    def _placed(self, start: Start, *, positioned: bool
                ) -> tuple[TrainState, Placement[TrainState], bytes | None]:
        """The state `start` describes on the mesh, fresh or restored, with its shardings and, where
        `positioned`, the data position a resume continues from; `fit` reads that alone, before it
        places the state (`Checkpoints.position`), and restores the state alone. A run handed a step
        compiled ahead builds it with the programs compiled with the step (`_taking`)."""
        with self._taking():
            state, shardings, position = self._placing(start, positioned=positioned)
        return self._configured(state), shardings, position

    def _configured(self, state: TrainState) -> TrainState:
        """`state` with the operands its optimizer holds of each param group this run configures, set
        together: its rates (`OptimConfig.rates`, `with_rates`), its bounds (`OptimConfig.bounds`,
        `with_bounds`) and its scheduled solvers' step horizons (`OptimConfig.horizons`, `with_horizons`),
        which its step reads as operands: its step and its start are one program at any length of run, a
        rehearsal's or a restart's served from the persistent cache, and a resumed or supplied state trains at
        the rate and within the bounds this run states, not the ones it held. Set on the state a run places,
        fresh, restored or supplied, and on a restore's template (`_placing`), which holds them made, so a
        checkpoint saved without them restores. A trainer given an Optax transformation keeps its own."""
        config = self._config
        if config is None:
            return state
        steps = self._shape.updates
        horizons = config.horizons(steps, clocked=self._shape.examples is not None)
        schedules = {group: rate for group, (rate, _) in config.grouped_rates().items()
                     if isinstance(rate, ScheduleBase)}
        rates, bounds = config.rates(), config.bounds()
        return rates_set(state, lambda held: with_horizons(with_bounds(with_rates(held, rates), bounds),
                                                           horizons, schedules, steps))

    def _placing(self, start: Start, *, positioned: bool
                 ) -> tuple[TrainState, Placement[TrainState], bytes | None]:
        initializer, key, abstract, shardings, resume = (start.initializer, start.key, start.abstract,
                                                         start.shardings, start.resume)
        checkpoints = self.checkpoints
        if checkpoints is None or resume is None:
            if self.host_master:
                from dew.training.execution import placed_host
                return (placed_host(self.objective, lambda: self._staged_start(initializer, key),
                                    self.state_mesh, self.device_mesh, shardings), shardings, None)
            return (placed_start(start.placing, initializer, key, abstract, shardings, self.device_mesh),
                    shardings, None)
        if self.host_master:
            from dew.training.execution import banked_frozen
            abstract = dataclasses.replace(abstract, variables=banked_frozen(
                self.objective, abstract.variables,
                lambda rows, path: jax.ShapeDtypeStruct((len(rows), *rows[0].shape), rows[0].dtype)))
        share = DataPartition.of(self.device_mesh) if positioned else None
        template = waiting_restored(self._configured(placed_shapes(abstract, shardings)))
        refuse_lost_reference(template, checkpoints, resume)
        state, position = self._staging.restore(checkpoints, template, resume, share)
        refuse_lost_waiting(state, checkpoints, resume)
        state = restored(state, resume, self._shape.examples)
        _rollout_resumed(self.rollout, checkpoints, resume, state.key.sharding)
        self._compiler.resume_rung(checkpoints._rung(resume))
        # At the rung it trained on, the run's computation is the checkpoint's or the resume is refused.
        refuse_other_computation(self, checkpoints, resume, numerics_admitted=start.numerics_admitted)
        # The phases its checkpoint trained, which every later checkpoint of the run records (`read`): as its
        # run admitted them, where it read them (`Start.training`).
        self.phase_passes.resumed(checkpoints.training(resume) if start.training is None else start.training)
        # The code and machine that wrote the step's data position, which decide none of its rows: warned of.
        wrote = checkpoints.environment(resume)
        if wrote is not None:
            environment_changes(wrote)
        # A step an earlier Dew wrote records no key's implementation (`key_record`): its key data is the
        # run's own key's.
        key = state.key if jnp.issubdtype(state.key.dtype, jax.dtypes.prng_key) else (
            jax.random.wrap_key_data(state.key, impl=jax.random.key_impl(self.key)))
        state = dataclasses.replace(state, key=jax.device_put(key, shardings.key))
        if int(state.window_size) % self.accumulation:
            raise ValueError("checkpoint accumulation window_size differs from this trainer")
        self._display.note(f"Resumed from step {resume} in {checkpoints.source(resume)}")
        return state, shardings, position

    def _artifact(self) -> JSON:
        """The objective's inference record, which a checkpoint carries for loaders. Training and resuming
        never read it, so a model or component no record can describe (`dew.registry.Unrecordable`: one
        defined where no import path reaches it, `__main__` or a function, or holding what no record carries)
        still checkpoints: the record says why, a loader raises that, and the first checkpoint warns it. Any
        other error is the record's own bug, and raises."""
        from dew.interop.saved_sources import with_release_sources

        artifact: JSON
        reason = None
        try:
            # The releases of saved runs its paths lie within, each mapped to the saved run it holds, so a
            # host lacking one writes its own (`dew.interop.saved_sources.with_release_sources`).
            artifact = with_release_sources(self.objective.inference_record())
        except Unrecordable as error:
            reason = f"{type(self.objective).__name__}: {error}"
            artifact = {'unrecorded': reason}
        if reason is not None and reason != self._unrecorded:
            self._unrecorded = reason
            _log.warning("this run's checkpoints resume, but no loader can rebuild their model "
                         "(TextGeneration.from_run, dew.pipeline) until it is fixed: %s", reason)
        return artifact

    def _frozen_shardings(self, state: TrainState, path: tuple[str, ...], frozen, sites):
        """Return where a frozen tree at `path` of the variables (`execution.frozen_trees`), with the
        stacks `sites` over it, sits for a CPU-owned run.

        Before placement the layout names each row's shards, and `resident` moves the stack's rows to bank
        memory, a scanned run's shared rows as one bank. Once placed, the tree holds those banks, whose
        leading layer axis the layout's rules do not name, and its arrays say where they sit."""
        leaves = jax.tree.leaves(frozen)
        if leaves and all(isinstance(leaf, jax.Array) for leaf in leaves):
            return jax.tree.map(lambda leaf: leaf.sharding, frozen)
        from dew.training.execution import resident
        rows = self.layout.shardings(
            self.state_mesh,
            dataclasses.replace(state, variables=placed_at({}, path, frozen), accumulation=None))
        return resident(at_path(rows.variables, path), sites, self.device_mesh)

    # ------------------------------------------------------------------ The step
    # ------------------------------------------------------------------

    def _loss_shape(self, state: TrainState, batch: Batch, window: int, split: int = 1, *,
                    objective: Objective[Loss, Effects], device: tuple[DeviceStep, ...]):
        """The loss's program (`dew.training.transaction.traced_loss`, which narrow copies read) and its
        shapes, drawn (`generation.drawing`): every selector its generic program, so no launch is derived,
        traced or certified here that the step's own trace makes again, the parameters read as a templated
        trace reads them (tests/test_narrow.py; row 11803: the loss's trace was a third of an every-template
        ahead compile's main thread, its compile 264 s to 112 s drawn, FS-11803-LOSSDRAWN), over the batch
        its `device` steps make."""
        from dew.nn.kernels.generation import drawing

        loss, (variables, *rest) = traced_loss(objective, state, window, split)
        with drawing():
            return jax.make_jaxpr(loss, return_shape=True)(variables, model_shapes(device, batch), *rest)

    def _builds_window(self, state: TrainState, candidate: Candidate, window: int) -> bool:
        """Whether a step of `window` microbatches over `state` builds its window first (`_window_of`): a
        state that holds none, or one whose window replays other shapes, as a ramp's stage's or a phase's
        of other device steps does, each beginning where an update does, or sums its gradient laid out
        otherwise (`Accumulation.sums`: an earlier Dew's, holding no looped block's copies)."""
        held, laid = state.window, candidate.prepared.window
        return window > 1 and self.step is None and (held is None or not held.replays(laid)
                                                     or not held.sums(laid))

    def _windowing(self, device: tuple[DeviceStep, ...]) -> Windowing:
        """What its runs' empty windows are built by (`empty_window`), the records its `device` steps make."""
        return Windowing(self.step is not None, functools.partial(model_shapes, device), self.shardings,
                         self.phase_passes.sampled is not None)

    def _window_of(self, state: TrainState, candidate: Candidate, window: int,
                   donor: Accumulation | None = None, *, objective: Objective[Loss, Effects] | None = None,
                   device: tuple[DeviceStep, ...] | None = None) -> TrainState:
        """`state` with the accumulation `window` microbatches of `candidate`'s pool in, empty, on its shards
        (`windowed`), built over `donor`, the empty window it replaces, where given: what a run's first step
        of a window builds, and a run compiled ahead compiles (`dew.training.ahead.started`), its records
        those its `device` steps make, the step being compiled's where not given (`PhasePasses.device`)."""
        return windowed(lambda state, rows, *, shape_only: empty_window(
            self._windowing(self.phase_passes.device if device is None else device), state, rows,
            candidate.shapes, window=window,
            split=window // self.accumulation, shape_only=shape_only, donor=donor,
            objective=self.objective if objective is None else objective), state, candidate.micro,
            self.shardings)

    @contextlib.contextmanager
    def _traced_on(self, mesh: Mesh | AbstractMesh,
                   links: Mapping[str, Link] | None = None) -> Iterator[Schedule]:
        """What a traced step reads from context: the mesh, and what every program of the run traces under
        (`dew.nn.sharding.tracing`) with the axes the modules declared (`_declared`) and the links of the
        axes the step measured, none by default. An abstract mesh is a GPU's this process lacks
        (`_candidates.lowered_for`)."""
        from dew.training.execution import on_mesh
        with on_mesh(mesh), tracing(self.layout, self.layout.axis_rules, self.microbatches,
                         {} if links is None else links, self._declared()) as schedule:
            yield schedule

    def _transaction(self, shapes, copies, split: int, resting: Mapping[str, object] | None = None,
                     sampled: bool = False, placed=None, apart: bool = False, *,
                     objective: Objective[Loss, Effects], handed: HandedCopies | None = None) -> Transaction:
        """The objective transaction over a step's batch read in `split` microbatches (`_step_body`), its
        window committed in a program of its own where `apart` (`Transaction.apart`), its state holding
        `handed`'s copies a window (`Transaction.handed`)."""
        return Transaction(objective, self.optimizer, split * self.accumulation, shapes, copies, split=split,
                           record=self.record, resting=resting, examples=self._shape.examples,
                           inspection=self.inspection if sampled else None, placed=placed,
                           skip=self.skip_nonfinite, calls=self.phase_passes.sampled is not None, apart=apart,
                           handed=handed)

    def _step_body(self, shapes, copies, split: int, resting: Mapping[str, object] | None = None,
                   sampled: bool = False, placed=None, apart: bool = False, *,
                   objective: Objective[Loss, Effects], handed: HandedCopies | None = None):
        """The objective transaction over a step's batch read in `split` microbatches, which brings the
        state's fields `resting` places in host memory to the device only once its gradient is ready, a
        chunk at a time (`Transaction.past`), and, `sampled`, summarizes what the run inspects at its
        commit, its window committed apart where `apart` (`_commit_body`); or a custom step with no
        invented commit telemetry, which reads it whole."""
        if self.step is None:
            return self._transaction(shapes, copies, split, resting, sampled, placed, apart,
                                     objective=objective, handed=handed).step()
        # A custom step need not run the objective's loss, which passes a model the run's progress.
        refuse_unpassed_progress(objective, passes=isinstance(self.step, PassesProgress))
        custom = self.step(objective, self.optimizer)

        def run(current, batch, part, tokens, closes=None, whole=None):
            advanced, loss, aux = custom(current, batch)
            return advanced, loss, aux, None
        return run

    def _commit_body(self, shapes, copies, split: int, resting: Mapping[str, object] | None = None,
                     placed=None, *, objective: Objective[Loss, Effects],
                     handed: HandedCopies | None = None) -> Callable:
        """The commit of a window its step's microbatches pooled apart (`_step_body`'s `apart`,
        `Transaction.commit_window`)."""
        return self._transaction(shapes, copies, split, resting, placed=placed, apart=True,
                                 objective=objective, handed=handed).commit_window

    def _warmed(self, plan: FitPlan, run: FitRun, state: TrainState, shardings: Placement[TrainState], *,
                first: bool) -> None:
        """The evaluations' programs warmed (`Evaluator.warm`): the run's first once its first step's result
        has come (`FitRun.warming`), its suites admitted before any update (`Evaluator.admitted`), its
        seconds off-step (`FitRun.other`); and those of each later rung (`FitRun.warmed`)."""
        if first and run.first_step is None:
            self._evaluator().admitted(plan)
            run.warming = True
        elif first or self._compiler.rung() != run.warmed:
            began = time.perf_counter()
            with run.startup.phase("warm", "warming the evaluations", when=first), run.held():
                self._evaluator().warm(plan, state, shardings, self._compiler.links(self.device_mesh))
            run.warmed, run.warming = self._compiler.rung(), False
            run.other += (time.perf_counter() - began) if first else 0.0

    def _planned_afresh(self) -> None:
        """The step planned afresh, as where a phase of other passes begins at an update's end
        (`_afresh_shape`)."""
        self._shape = self._afresh_shape()

    def _afresh_shape(self) -> RunShape:
        """The run's shape as a step planned afresh plans it, the loop's at a phase of other passes
        (`_planned_afresh`) and a later phase's off the loop (`dew.training.ahead.LaterPlans`): at the
        split the run was given, or the planner's for its own passes; a ramp's batches read whole (`staged`),
        the split given kept for a later fit."""
        return dataclasses.replace(self._shape, split=1 if self._shape.ramp else self._given_split)

    def _update_known(self) -> None:
        """Refuse a state or a step of an update of tokens before a loader states the token batches it pools
        (`_reading`, which `fit` calls): its window would hold one batch, its step commit every batch."""
        if not self._update_read:
            raise ValueError(f"an update of {self.update.tokens} tokens pools the data's token batches, "
                             "which no loader has stated yet: fit it with a loader, which states one")

    @numbered
    @ruled
    def compile(self, state: TrainState, batch: Batch, trials: Trials | None = None) -> CompiledStep:
        """Compile a transaction over the state and one produced global batch (`StepCompiler.compile`).

        The step consumes its state: `new = step(old, batch)` donates the old buffers, keeping one
        copy of parameters and optimizer state. Keep no reference to the old state after stepping.
        Orbax copies a checkpoint to host before `save` returns, provided `Checkpoints` names neither
        prioritized keys nor a concurrent transfer limit. The loader's batch is not donated. The plan takes
        the fewest microbatches at least recomputation, a compile-only GPU holding the memory stated for it,
        at the pass count of the phase its batch was read in (`PhasePasses.scoped`)."""
        self._update_known()
        self._handed_ahead()
        with self.phase_passes.scoped(self, self._compiler):
            compiled = self._took(self._compiler.compile(self._stepping(), state, batch, trials))
        assert compiled.step is not None
        return self._compiler.drawing(compiled, self.key)

    @ruled
    def _planned_unplaced(self, run: FitRun, start: Start, batch: Batch) -> None:
        """A fresh run's first step planned and compiled over its state's shapes (`start`'s) before the
        state is placed, held for the run's first compile over `batch` (`StepCompiler.planned_unplaced`),
        which takes it where the devices hold it once the state is placed and otherwise plans from the held
        plan's rung and split (`StepCompiler._plans`): built at the pass count of the phase its batch was
        read in (`PhasePasses.scoped`), as `compile` builds it, its admission counting the bytes the start
        will place in a device's own memory beside it (`Start.unplaced`), its layers' gathers sized over the
        variables as placed (`Start.placed_variables`). The fit `run` keeps what it searched over."""
        with self.phase_passes.scoped(self, self._compiler):
            run.searched = self._compiler.planned_unplaced(self._stepping(), start.abstract, batch,
                                                           start.unplaced(self.device_mesh),
                                                           start.placed_variables)

    @ruled
    def _compiled_plan(self, state: TrainState, batch: Batch, trials: Trials | None,
                       frontier: bool = False, placed: Variables | None = None) -> Planned:
        """The plan the run's step compiles at (`StepCompiler.plan`), taken as `compile` takes its compile;
        the caller reads its lowering before releasing it or serializing its executable (`compile_ahead`),
        `placed` the variables as placed where `state` holds their shapes alone."""
        planned, compiled = self._compiler.plan(self._stepping(), state, batch, trials, frontier, placed)
        self._took(compiled)
        return planned

    def _took(self, compiled: Compiled) -> Compiled:
        """Take what a compile found: its result the trainer's last (`plan`, `memory`, `executable`,
        `step_flops`, `links`), the microbatches it decided the run's from here on, and the state its plan
        holds between steps its validation where it planned one."""
        self._compiled = compiled
        self._shape = dataclasses.replace(self._shape, split=compiled.split)
        if compiled.validation is not None:
            self.validation = compiled.validation
        return compiled

    @property
    def plan(self) -> JSON:
        """The plan of the last compiled step: a device step's split, the rows of its microbatch and every
        compile its search made (`Probe`); a host step's, which plans no rung, its startup alone
        (`{"startup": HostStartup.record()}`, AutoPGLE's outcome among it)."""
        return None if self._compiled is None else self._compiled.plan

    @property
    def memory(self) -> JSON:
        """The check that the last compiled step fits (`memory_record`)."""
        return None if self._compiled is None else self._compiled.memory

    @property
    def executable(self) -> jax.stages.Compiled | None:
        """The last step as compiled, whose memory analysis a benchmark reads; the program it was lowered
        from is released with its plan (`Planned.released`)."""
        return None if self._compiled is None else self._compiled.executable

    def _stepped(self, train_step: CompiledStep, state: TrainState, device: Batch, step: int, *,
                 sampled: bool):
        """`train_step` over `state` and `device`, a newly compiled step's first run's failure on its
        devices raised as the step's (`dew.training.memory.first_run_failed`), wherever the program it ran
        raised it: at its own wait or at its admission's (`dew.communicators.called`)."""
        try:
            return train_step(state, device, sampled=sampled)
        except jax.errors.JaxRuntimeError as error:
            if not self._unproven:
                raise
            raise first_run_failed(error, step, self.memory, self.device_mesh) from error

    @property
    def step_flops(self) -> StepFlops | None:
        """The FLOPs of the last compiled step; a ramped run has one value per stage, which `fit` keeps
        beside each step."""
        return None if self._compiled is None else self._compiled.step_flops

    @property
    def links(self) -> Mapping[str, Link]:
        """The links the last compiled step decided its projections by, which say whether one spread over
        each axis (`dew.nn.sharding.Link`)."""
        return {} if self._compiled is None else self._compiled.links

    def _staged(self, state: TrainState, step: int) -> TrainState:
        """`state` to run step `step`: its window of `window_size` microbatches dropped where the step, of
        the attempt count a resumed run restores, begins a ramp's stage after the first and a rejection
        left the window part filled, so an update pools one stage's batches. Only the window's fields
        are compiled (`window_dropped`), so a host-master state's resident weights stay where they are."""
        if step not in self._shape.stage_starts or state.window is None:
            return state
        return dropped(state)

    def fit(
        self,
        dataset: Dataset | Loader | Handed,
        *,
        state: TrainState | None = None,
        resume: Resume = "auto",
        **asked: Unpack[FitArguments],
    ) -> TrainState:
        """Train until the step or real-token cap is reached, resuming the latest checkpoint as `resume` says;
        return the state as the run holds it, which over a pipeline's stages its model reads off the mesh
        (`off_stages`), and on one stage with every layer on its stored layers (`stored`).

        `resume="auto"` continues the checkpointer's latest checkpoint where it holds one and otherwise
        starts afresh; "require" refuses to start afresh, for a job that must continue, and "never" refuses
        a directory that already holds a run (`Checkpoints.resumed`). An explicit `state` is the run's
        initial state, in place of initializing one and of restoring a checkpoint (a float64 truth's widened
        copy of another run's, say), not a continuation, which is a checkpoint's alone: its input reader
        starts at the position `dataset` supplies. The run takes it over: its moving arrays are the run's
        to step and free (its frozen trees, which the objective holds, aside), so a caller reads the state
        `fit` returns, not the one it handed, as JAX's donated arguments go.

        Every `log_every` steps, the tracker receives the loss, the objective's metrics and the throughput.
        The run's length is one of `steps`, `epochs`, `tokens` and `examples` (`Horizon`). `tokens` stops at
        the first microbatch that reaches this real-token budget, the tokens committed updates trained on
        (`train/committed_tokens`), persisted in checkpoints; padding never counts; with `steps=None`, a
        decaying schedule needs its own step horizon. `max_tokens` caps a run of another length at tokens
        so counted, the first reached ending it. `examples` trains on the chain's first source examples,
        each once with all its rows (`Loader.example_steps`).

        Every `eval_every` steps, and at the end, the validation split is scored. The objective's
        artifacts go to the tracker and to `metrics`, whose reductions are logged as `val/<name>`.
        `validation` is that split as a Dataset, or names several, each a Dataset, a reader scored as
        `dataset.val` would be or an `EvalSuite` with its own metrics and cadence, logged as
        `<name>/<metric>`. Each of `summaries` weighs those scores into one, `evaluation/summary/<name>`,
        formed at a step that scored every split it weighs, which `best` and `Plateau` rank by.

        `restore_best=True` returns the model the run ranked best: the final state with the counters,
        variables and EMA of the best step (`MODEL_STATE`), read from its best checkpoint, a weights-only
        one included, or without `Checkpoints` from the copy it held (`HeldBest`). Its optimizer state
        and the rest stay the final step's, so it is the best model, not a point to resume training
        from, which the run's checkpoints are. `cooldowns` branch the run into cooldowns, each scored by
        every suite as `cooldown/<split>/<metric>` and discarded (`dew.training.cooldown.Cooldowns`).

        Every `checkpoint_every` steps (or "5%", `FitPlan.cadences`), the state and data position are written;
        `checkpoint_final=True` also writes the final state, independently of that cadence. A duration is
        checked at each `log_every` step, so they are written at the first log step after that much time, and
        every `checkpoints.local_every` steps to the local directory. A preemption notice (a scheduler's
        SIGTERM; `PreemptionNotice`) stops the run at the next step every process agrees on, or where the
        update window that step is inside closes. That step's state and data position are written, the final
        validation is skipped, and fit raises `Preempted`, which ends the program with status 143 unless
        caught. Run it again and fit resumes from there.

        Previews are generated only when `preview=True` and a tracker receives them; scalar reporting never
        triggers preview work. `scored_to`, a directory, takes every validation batch's scoring artifacts at
        each evaluation, `<scored_to>/step-<step>/<split>-<batch>.npz` (`Evaluation.run`), a cooldown
        branch's under `cooldown/` there. `observe` takes values of the state at a cadence of its own while
        the run trains (`Observe`). `device_prefetch` training batches are placed on the devices ahead of
        the step, which the step's memory plan holds room for. The process is readied first
        (`dew.training.runtime.ready_process`), as `prepare_process` readies it: a program that never called
        that gets Dew's log handler, and one whose JAX opened on the CPU beside an NVIDIA GPU stops.
        """
        return self._fit(dataset, state=state, resume=resume, **asked)

    @numbered
    @ruled
    def _fit(self, dataset: Dataset | Loader | Handed, *, state: TrainState | None = None,
             resume: Resume = "auto", admitted: Resumed | None = None, **asked: Unpack[FitArguments]
             ) -> TrainState:
        """`fit`, continuing where a configured run admitted its resume (`admitted`: the step it chose, its
        numerics compared and its data's position read before it replaced its record, `RunConfig.train`,
        row 13708), which its start then neither chooses nor reads again; as `resume` says where None."""
        # The main thread's waits on the data's workers take a signal however it lands (`signal_wake`), from
        # the plan's first read of the data on. A fatal signal's stacks go to the run's directory, where it
        # keeps one, for the fit's whole length, its teardown's included (`faults.recording`).
        directory = None if self.checkpoints is None else self.checkpoints.directory
        with faults.recording(directory), signal_wake():
            self._handed_ahead()
            plan = self._fit_plan(dataset, **asked)
            run = FitRun(time.perf_counter(), plan.startup)
            run.resumed = admitted
            # Each fit plans its step as the trainer's first did, at the split it was given, so a refit's
            # first step is keyed as that fit's was and reads the step it traced (row 6022); a state that
            # pools a window binds its own split as it compiles (`StepCompiler.compile`).
            self._planned_afresh()
            # A display of this fit's own: one before it may have run other steps.
            self._display = TrainingDisplay()
            profile, checkpoints, profiler = self.profile, self.checkpoints, owned_capture(self.profile)
            ahead = self._compiler.ahead
            try:
                # A run handed a step compiled ahead runs every program compiled with it as compiled
                # (`_taking`).
                with self._taking(), streaming.noting(self):
                    trained = self._training_loop(plan, run, profiler, profile, checkpoints, state, resume)
                # The state a checkpoint would hold: the step rebuilds its narrow copies.
                trained = dataclasses.replace(trained, compute=None)
                # Whether this fit trained or found the run complete, inside the lifecycle, so a selection
                # that fails is the run's outcome.
                if plan.restore_best and run.preempted is None:
                    trained = self._best_model(trained, run)
            finally:
                primary = sys.exception()
                error = self._closed(run, primary, profiler)
                # After the run's log, tracker and outcome closed: a plan still running off the loop is
                # waited for, which a run that failed or stopped need not wait on to close.
                if self._later is not None:
                    self._later.stopped()
                    self._later = None
                # A plan no compile of this fit took, the fit's own until one does: the start's device plan
                # (`streaming.laid_start`) where the run failed before its first compile took it, as placing
                # its state, or a later phase's its run never reached; released with no winner, its programs
                # and admission charges held no more (`StepCompiler.abandoned`).
                self._compiler.abandoned()
                if primary is None and error is not None:
                    raise error
        if run.preempted is not None:
            raise Preempted(run.preempted)
        # One stage's scan holds its runs stacked for its step alone: the state a run returns holds them on
        # their stored layers, as every reader by layer name reads them, at no device's cost but the copy.
        with contextlib.nullcontext() if ahead is None else ahead.taking():
            return trained if self._staging.stages > 1 else self._staging.stored(trained, consumed=True)

    def _fit_plan(
        self,
        dataset: Dataset | Loader | Handed,
        *,
        steps: int | None = None,
        epochs: int | None = None,
        tokens: int | None = None,
        examples: int | None = None,
        max_tokens: int | None = None,
        log_every: int | str | Counted = 100,
        eval_every: int | str | Counted | None = None,
        checkpoint_every: int | str | Counted | datetime.timedelta | None = None,
        checkpoint_final: bool = True,
        metrics: Sequence[Metric] = (),
        preview: bool = False,
        scored_to: str | os.PathLike[str] | None = None,
        best: str | Metric | TrainingScalar | types.MethodType | Best | Sequence[Best] | None = None,
        stop: Plateau | Pause | None = None,
        validation: HandedSplits | None = None,
        summaries: Sequence[Summary] = (),
        restore_best: bool = False,
        observe: Observe | None = None,
        device_prefetch: int = PREFETCH_DEPTH,
        cooldowns: Cooldowns | None = None,
    ) -> FitPlan:
        """What `fit` over these arguments (`FitArguments`) runs, before it places anything: its data compiled
        and read (`run_data`, `_reading`), its optimizer built for its updates (`_horizon`), and its
        cadences, scores and policies (`FitPlan`). Its defaults are `fit`'s, stated here alone, which a run
        compiled ahead plans its evaluations by too (`dew.training.ahead.fit_plan`)."""
        startup = Startup()
        loader, held, tokens, steps, examples, self.accumulation = run_data(
            self.objective, dataset, handed_splits(validation),
            horizon=Horizon(steps=steps, epochs=epochs, tokens=tokens, examples=examples,
                            max_tokens=max_tokens),
            update=self.update,
            startup=startup, resume=self.data_resume)
        self._reading(loader, device_prefetch, examples=examples, steps=steps)
        self._horizon(None if steps is None else steps // self.accumulation)
        # Its cadences resolved against the run's length, its scores declared, its best and stop policies,
        # and its refusals made before anything is placed (`_preflight`).
        logged, evaluated, saved, local, suites = FitPlan.cadences(
            loader, held, metrics, steps, tokens, self.accumulation,
            (log_every, eval_every, checkpoint_every), self.checkpoints, self._shape.examples)
        declared = declarations(suites, metrics, summaries, loss=self.objective.defines_validation_loss)
        selection, plateau, pause = fit_policies(self.objective, best, stop, declared, saved, steps=steps,
                                                 tokens=tokens, accumulation=self.accumulation,
                                                 checkpointed=self.checkpoints is not None,
                                                 examples=self._shape.examples)
        # A preview is the tracker's, which rank 0 alone may hold: its ask is the pool's, so every rank
        # refuses it or none does, where one refusing alone would leave its peers at the next collective
        # (audit P02).
        previewed = bool(broadcast_from_process_zero(preview and self.tracker is not None))
        # Its refusals each rank's own checks make (an objective's preview refusal, its run tokenizer),
        # agreed: a rank refusing alone leaves its peers at the next collective (train 1421's F1).
        agreed("fit preflight", functools.partial(
            self._preflight, loader, plateau, suites, previewed=previewed, stated=dataset,
            loss=(self.checkpoints is not None or restore_best) and not selection))
        return FitPlan(
            dataset=loader, steps=steps, log_every=logged, eval_every=evaluated, tokens=tokens,
            checkpoint_every=saved, checkpoint_final=checkpoint_final, local_every=local,
            metrics=metrics, preview=previewed, best=selection, stop=plateau,
            suites=suites, pause=pause, scored_to=None if scored_to is None else os.fspath(scored_to),
            held_best=restore_best and self.checkpoints is None, restore_best=restore_best, observe=observe,
            summaries=tuple(summaries), startup=startup, declared=declared, branches=() if cooldowns is None
            else cooldowns.branches(steps, tokens, self.accumulation, self._shape.examples))

    def _horizon(self, updates: int | None) -> None:
        """Build the configured optimizer (an `OptimConfig`) for `updates` updates, as `fit` and
        `validate` do for their run's length; its state holds the rate it logs. A trainer given an Optax
        transformation keeps it."""
        if self._config is None:
            return
        built = self._config.build(updates, clocked=self._shape.examples is not None, stated=True)
        self._shape = dataclasses.replace(self._shape, updates=updates)
        self._optimizer = declaring(self.objective.optimizer(built), _objective_axes(self.objective))

    def _training_loop(self, plan: FitPlan, run: FitRun, profiler: Profiler | None,
                       profile: ProfileWindow | None,
                       checkpoints: Checkpoints | None,
                       initial: TrainState | None = None, resume: Resume = "auto") -> TrainState:
        """Place the state, dispatch the numerical steps and finish their loop before resource cleanup.
        Returns the final state, the placed one for a run already complete, its last checkpoint written.

        The loop is the state's one holder: each step donates the state it is handed, and a reference
        kept past that, as fit's own once was, holds an array whose buffers the step consumed."""
        with run.startup.phase("start", "tracing the state's start"):
            current, position, placed, abstract, fresh = self._starting(run, plan.dataset, initial, resume)
        run.last_checkpoint = time.perf_counter()
        interval = self._interval(run, current, checkpoints, abstract)
        state, shardings, complete = self._opened(plan, run, interval, current, position, placed, abstract,
                                                  resumed=initial is None and interval.last_saved is not None,
                                                  fresh=fresh)
        if complete:
            return state
        # The update's work beyond the model's, of an optimizer the objective steps its params with whole: one
        # that phases it apart (`Objective.optimizer`, a consistency distillation's two networks) states none.
        if self._config is not None and type(self.objective).optimizer is Objective.optimizer:
            # Read under the axes the modules boxed, a stage-local run's stacked by stage, as `_groups` reads.
            with self._declared():
                run.update_flops = self._config.update_flops(state.variables["params"])
        compiled: CodeBounded[Hashable, tuple[CompiledStep, StepFlops | None]] = run.compiled
        seen = 0
        run.notice = PreemptionNotice()
        run.clock = TokenClock(*interval.clocked(state.pending_tokens))
        if run.cooling is not None and not plan.ended(run.current, run.clock.read, interval.consumed):
            # A branch a preemption cut short runs again before the run reads on from where it stood.
            state, cut = self._cooled(plan, run, interval, state, shardings, position, run.cooling)
            if cut:
                run.preempted = run.current
                return self._wind_down(plan, run, interval, state, shardings, position, profiler)
        while not plan.ended(run.current, run.clock.read, interval.consumed):
            # A schedule's stage ends where the commits reach its tokens (a resume's start ended those).
            self._scheduled(plan, run)
            run.open_window(profile, profiler, seen, bool(compiled))
            # Marked for whichever session captures it, Dew's or one JAX opened around the run (row 15459).
            with jax.profiler.StepTraceAnnotation("train", step_num=run.current):
                # The first read restores the stream's position and opens its reader on the prefetch
                # worker, and a stream that may run out can on any read: a process whose read failed stops
                # its peers before they compile or step without it.
                read = read_batch(run, interval, state, self.rollout, self.device_mesh, run.marked,
                                  self._shape.examples, agree=run.agrees(first=not seen),
                                  objective=self._step_objective)
                if read is None:
                    self._display.note(f"The training data ran out at step {run.current}")
                    break
                (batch, device, ahead), read = read, None  # the batch's buffers held by `batch` alone
                # The step's pass count and device steps, its batch's phase's, which it trains in (`took`).
                self.phase_passes.took(batch)
                known, began, before = compiled.made, time.perf_counter(), interval.compiling
                with run.startup.phase("compile", "compiling the step", when=not known):
                    train_step, flops, state = self._compiled_for(compiled, state, device, run, interval)
                if compiled.made > known and self.executable is not None and not self.host_master:
                    # By the step's key, as placement finds it (`FitRun.placing`).
                    signature = batch_signature(device)
                    run.reads[self.phase_passes.key(signature)] = step_reads(self.executable, signature)
                interval.compiles = compiled.made
                if compiled.made > known:
                    self._warmed(plan, run, state, shardings, first=not known)
                if not known:
                    # Rebound once the step is compiled, so the first tick measures steps, not the compile.
                    interval.last_log_time = time.time()
                    interval.waited, interval.compiling = 0.0, before
                elif compiled.made > known:
                    # A shape met later compiles inside the interval, which reports that time apart from
                    # its steps', its first draw's admissions (`DrawingStep.drawn`) among it.
                    interval.compiling = before + time.perf_counter() - began
                with region("train.step"):
                    state, loss, aux, finite, accepted, committed = self._stepped(
                        train_step, state, device, run.current, sampled=self.inspection is not None
                        and self.inspection.samples(run.current + 1, self.accumulation))
                if not seen and self.phase_passes.phased:
                    # Once the first step is dispatched, its later phases' steps are planned off the loop.
                    from dew.training.ahead import LaterPlans

                    self._later = LaterPlans.started(self, len(plan.dataset.phases), batch,
                                                     self.phase_passes.key(batch_signature(device)), state)
                # Written off the loop, which never waits on it (row 2313), its clock the step it sees done.
                interval.seen()
                read_taken(self, run, wait=False)
                if self._unproven:
                    # A step's failure on the devices surfaces at the next program that reads its
                    # outputs, the loss counters, so a newly compiled step's first run is awaited here,
                    # where its failure can be named.
                    self._unproven = False
                    first_run(loss, run.current, self.memory, self.device_mesh)
                run.loss = loss
                assert run.train is not None
                position = run.train.place if ahead is None else ahead
                run.current, seen = run.current + 1, seen + 1
                self._display.step(run.current)
                counted_step(interval, run, self.objective.row_tokens, batch, device, flops, loss,
                             finite, committed, aux)
                # The step's batch is no cooldown branch's to hold beside its own (`_cooled`).
                batch = device = None
                if run.first_step is None:
                    loss.block_until_ready()
                    run.first_step = run.startup.first_step(run.started)
            if run.warming:
                self._warmed(plan, run, state, shardings, first=True)
            # The step row is complete once its scope exits; the window's last step closes it before the work
            # after it, whose evaluations, saves and cooldowns run outside it (`FitRun.outside_window`).
            if run.tracing and profile is not None:
                run.traced += 1
                if run.traced == profile.steps:
                    run.tracing = False
                    assert profiler is not None
                    run.close_window(profiler)
            stopped, state, position = self._between_steps(plan, run, interval, state, shardings, position,
                                                           loss, aux, accepted)
            if stopped:
                break
        return self._wind_down(plan, run, interval, state, shardings, position, profiler)

    def _interval(self, run: FitRun, current: int, checkpoints: Checkpoints | None,
                  abstract: TrainState) -> Interval:
        """The fit's first interval, its clocks read off the run's control (`Interval.resumed`): a run that
        drops a step not finite whole, a scaled one as its scale backs off or one whose optimizer holds
        updates back (`holds_back`, its groups' inner one under DiLoCo), stops at no single such step."""
        from dew.held_updates import holds_back
        saved = current if checkpoints is not None and self._continued(run, checkpoints) is not None else None
        skip = self.skip_nonfinite or self.dynamic_scale or holds_back((abstract.inner or abstract).opt_state)
        first = Interval.resumed(run.stop_control, last_saved=saved, kept_paths=leaf_paths(checked(abstract)),
                                 skips_nonfinite=skip, window=(self._shape.split or 1) * self.accumulation)
        live = self._compiler.counting(first, host=self.host_master)  # its host steps' misses counted in it
        live.watching = functools.partial(run.writer.watch, noted=live.noted)  # `LogWriter.watch`
        return live

    def _closed(self, run: FitRun, primary: BaseException | None,
                profiler: Profiler | None) -> BaseException | None:
        """`fit`'s cleanup however the run ended: the preemption notice, the
        stream, a trace window and the display closed, the checkpoints waited on, and the outcome reported.
        Returns the error to raise when the run itself raised none.

        Each teardown step runs even when an earlier one failed, and a later
        failure becomes a note on the first, so one broken sink cannot hide the error that ended the run."""
        paused = time.perf_counter()
        profile, checkpoints = self.profile, self.checkpoints
        if run.notice is not None:
            run.notice.close()
        close = (run.train.close if run.train is not None else
                 run.source.close if isinstance(run.source, Closeable) else None)
        stop_trace = None
        if run.tracing and profile is not None:
            run.tracing = False
            assert profiler is not None
            stop_trace = functools.partial(run.close_window, profiler)
        error = primary
        # A run's last log is written at its cleanup, a failed run's only where no write waits on a step
        # its peers may never finish (`LogWriter.raise_failure`).
        unread = functools.partial(read_taken, self, run, agree=False)
        exported = waited_export(profile, profiler, run)
        primed, run.primed = run.primed, None
        unopened = None if primed is None else _closer(primed[1])
        cleanups = (("Training log", unread), ("Log writer", run.writer.close), ("Training iterator", close),
                    ("Primed stream", unopened),
                    ("Profiler", stop_trace), ("Profile export", exported),
                    ("Checkpoint wait", None if checkpoints is None else checkpoints.wait),
                    ("Display", self._display.close))
        try:
            attempted([(f"{label} cleanup", cleanup) for label, cleanup in cleanups if cleanup is not None],
                      primary=error)
        except BaseException as failure:
            # The first cleanup to fail, where the run itself did not, is the run's outcome.
            error = failure
        # The traceback of a failed run holds fit's frame and this one, and what these names point at.
        run.source, run.train, run.taken, run.start_compiling = None, None, None, None
        close = stop_trace = cleanups = unread = None
        run.other += time.perf_counter() - paused
        return reported_outcome(self, error, run)

    def _starting(self, run: FitRun, dataset: Loader, initial: TrainState | None, resume: Resume
                  ) -> tuple[int, bytes | None,
                             Callable[[Compiling | None], tuple[TrainState, Placement[TrainState]]],
                             TrainState, Start | None]:
        """Where `fit` starts, before it places anything: the step, the data position a resume reads
        alone (`Checkpoints.position`), so the data opens where the run left it, the placement still
        to make (handed the start's compile where one began, `attempting`), the state's shapes it checks
        first and, for a fresh state, its start. A supplied `initial` state is placed as it
        is given, once its shapes are checked as a fresh one's are: no continuation, which
        `resume="require"` refuses, and under "never" into a directory that holds no run either. An
        objective that names its input field alone declares it first (`_declare_input`), a resume's from the
        first batch its saved position admits (`_resumed_position`)."""
        checkpoints = self.checkpoints
        # The phases its state was trained in, as its start places it (`PhasePasses.read`).
        self.phase_passes.began(handed=initial is not None)
        resumed = None if initial is not None else self._resumed(run, resume, dataset)
        self._declare_input(lambda: self._primed_first(run, dataset,
                                                       None if resumed is None else resumed.position))
        if resume == "require" and (checkpoints is None or initial is not None):
            raise ValueError("resume='require' continues the checkpointer's latest checkpoint, which a "
                             "trainer with no checkpointer, or a run given its state=, starts without")
        if initial is not None and checkpoints is not None and resume == "never":
            resumed_step(self, resume)
        if initial is not None:
            # A supplied state's trees are held as dicts too (`initial_state`), its optimizer's and
            # accumulation's mirrors of the parameters with them, each pipelined run stacked by stage. Its
            # run reads its data afresh: a clock of examples starts at none consumed, a run on another clock
            # keeps none, and its schedules take the run's own form (`reclocked`).
            handed = initial
            initial = owned_dicts(self._staging.received(self.objective, dataclasses.replace(
                initial, variables=dict(initial.variables))))
            with self._declared():
                initial = self._configured(afresh(initial, schedule_states(self.optimizer,
                                                                       initial.variables["params"]),
                                              self._shape.examples))
            # Placed once the first batch's whole state, its accumulation among it, is checked against the
            # devices (`_fitting`), as a fresh or resumed one is.
            return (int(initial.step), None,
                    lambda begun=None: self._staging.supplied(
                        initial, lambda staged: self._validated(staged)[0], consumed=True, sources=handed),
                    self._staging.stacked_shapes(initial), None)
        start = streaming.laid_start(self, run, dataset, resume)
        # The run's control read off the step it continues, the one its start restores, not one saved since.
        if checkpoints is not None and start.resume is not None:
            run.stop_control = checkpoints.control(start.resume)
        if checkpoints is None or start.resume is None:
            def placed(begun: Compiling | None = None) -> tuple[TrainState, Placement[TrainState]]:
                # Its compile begun beside its plan, taken however it is placed (`_start_compiling`).
                held, run.start_compiling = run.start_compiling, None
                if begun is None and held is not None and held[0] is start:
                    begun = held[1]
                with attempting(begun):
                    return self._placed(start, positioned=False)[:2]
            return 0, None, placed, start.abstract, start
        # Its saved position, read once (`_resumed`), which the stream the run opens restores, or starts
        # again where its plan changed (`_prefetched`).
        resumed = self._resumed(run, resume, dataset)
        if resumed.differs:
            run.restarting(resumed.differs)
        return (start.resume, resumed.position, lambda begun=None: self._placed(start, positioned=False)[:2],
                start.abstract, None)

    def _stream_partition(self, dataset: Loader) -> DataPartition:
        """The share of `dataset` this process's stream reads: the mesh's, its ramp's stages where updates
        begin (`window`), its step untimed until timed where its read can reopen (`reopenable`)."""
        return DataPartition.of(self.device_mesh, self.accumulation, UNTIMED if reopenable(dataset) else None)

    def _primed_first(self, run: FitRun, dataset: Loader, saved: bytes | None = None) -> Batch:
        """The first batch of this process's share of `dataset`'s training stream, its stream kept open with
        its position after it (`FitRun.primed`), which a fresh start's prefetcher hands on as its first
        batch (`_opened`), so the run reads it once (training.md, the batch contract; row 6663); a share
        that reads none of its own reads its pool's (`first_batch`). A resume's from its `saved` position,
        its plan checked before any batch is read (`restored_or_restarted`; row 9013: the stream was read
        from its start, the replacement plan unchecked)."""
        partition = self._stream_partition(dataset)
        stream = dataset.train(partition)
        try:
            if saved is not None and isinstance(stream, Checkpointable):
                run.restarting(restored_or_restarted(stream, saved, resume=self.data_resume,
                                                     step=run.current))
            # Its stages as its restore left them (`dew.data.staging.PhaseStaging.earlier`).
            run.stages = stages_of(stream)
            batch = next(iter(stream), None)
            position = stream.get_state() if isinstance(stream, Checkpointable) else None
        except BaseException:
            _closed(stream)
            raise
        if batch is None:
            _closed(stream)
            return first_batch(dataset, partition)
        run.primed = (partition, stream, batch, position, saved)
        return batch

    def _continued(self, run: FitRun, checkpoints: Checkpoints) -> int | None:
        """The checkpoint step this fit continues: the one it resumed (`_resumed`), else, a run handed its
        state, the newest its directory holds."""
        return run.resumed.step if run.resumed is not None else checkpoints.latest

    def _resumed(self, run: FitRun, resume: Resume, dataset: Loader) -> Resumed:
        """What this fit resumes (`Resumed`), read once for its start and kept on `run`: the step every
        process agrees (`resumed_step`) and, where it continues one, this share's saved data position
        (`Checkpoints.position`), none where its plan changed and the run resumes relaxed (what changed its
        `differs`), the phases of `dataset` its checkpoint's commits reached ended (`committed_resume`)."""
        resumed, checkpoints = run.resumed, self.checkpoints
        if resumed is not None and resumed.read and resumed.committed:
            return resumed
        if resumed is None or not resumed.read:
            # The step a configured run admitted (`_fit`), its position read here where it read none.
            step = resumed_step(self, resume) if resumed is None else resumed.step
            position, differs = None, ()
            if checkpoints is not None and step is not None:
                try:
                    position = checkpoints.position(step, DataPartition.of(self.device_mesh))
                except PlanChanged as changed:
                    if self.data_resume == "exact":
                        raise
                    differs = tuple(changed.differs)
            resumed = Resumed(step, position, differs,
                              numerics_admitted=resumed is not None and resumed.numerics_admitted,
                              training=None if resumed is None else resumed.training)
        if checkpoints is not None and resumed.step is not None and dataset.token_ends is not None:
            resumed = committed_resume(dataset, self._stream_partition(dataset), resumed,
                                       committed_tokens(checkpoints.control(resumed.step)),
                                       exact=self.data_resume == "exact")
        run.resumed = dataclasses.replace(resumed, committed=True)
        return run.resumed

    def _declare_input(self, first: Callable[[], Batch]) -> None:
        """Declare the objective's input where it names its field alone (`Objective.named_inputs`), at the
        per-example shape its model reads (`Field.of`) of the run's first batch, `first`'s, placed as the
        run places it and through the device steps of the phase it was read in (`PhasePasses.steps`,
        `model_shapes`), which may crop or resize it, agreed across the pool before anything initializes."""
        if (named := self.objective.named_inputs) is None or self.objective.inputs is not None:
            return
        batch = agreed("training input batch", first)
        with jax.set_mesh(self.device_mesh):
            device, _ = split_fields(placed_abstract(self.device_mesh, batch))
            shape = Field.of(named, model_shapes(self.phase_passes.steps(batch), device)).shape
        self.objective.inputs = InputSpec(Field(named, tuple(agreed_same("training input shape",
                                                                       lambda: list(shape)))))

    def _opened(self, plan: FitPlan, run: FitRun, interval: Interval, current: int, position,
                placed: Callable[[Compiling | None], tuple[TrainState, Placement[TrainState]]],
                abstract: TrainState, *, resumed: bool, fresh: Start | None = None,
                ) -> tuple[TrainState, Placement[TrainState], bool]:
        """Start `fit` at step `current`: refuse a run already past its steps, a checkpoint cadence with no
        checkpointer or a resume its stream cannot continue; open the training stream on its prefetch worker
        at `position` and read its first batch, against which the whole state a fresh or resumed run holds
        between steps (`abstract`'s, its accumulation included) is checked before anything is placed
        (`_whole_validated`); a `fresh` start's first step is planned and compiled there, over its state's
        shapes (`_planned_unplaced`), while its start's program compiles beside it; then place the state
        (`placed`) and report it. Returns the placed state, its shardings and whether the run is already
        complete, a checkpoint at its last step having been written, so there is nothing to do."""
        mesh, checkpoints, steps = self.device_mesh, self.checkpoints, plan.steps
        begun: Compiling | None = None
        if steps is not None and current > steps:
            raise ValueError(f"the run is at step {current}, past the {steps} asked for")
        bound = self._shape.examples
        if bound is not None and interval.consumed > bound:
            raise ValueError(f"the run consumed {interval.consumed} examples, past the {bound} asked for")
        if plan.checkpoint_every and checkpoints is None:
            raise ValueError(
                "checkpoint_every asks for checkpoints and this trainer has no "
                "checkpointer; pass Checkpoints(directory) to write any")
        # A cooldown a preemption cut short, which a resume from its step runs first, as every process
        # agrees it, its last step's too (`_cooled`).
        kept = None if checkpoints is None else agreed(
            "cooldown record", lambda: checkpoints.cooldown(current) if jax.process_index() == 0 else None)
        run.cooling = broadcast_from_process_zero(kept)
        pending = run.cooling is not None
        # Refused before the stream opens and the start's program begins to compile: what branches read is
        # the optimizer state's structure.
        check_branches(bool(plan.branches) or pending, plan.suites, settable=settable_rates(rated(abstract)))
        complete = (plan.ended(current, interval.real_tokens, interval.consumed) and checkpoints is not None
                    and self._continued(run, checkpoints) is not None and not pending)
        # The step the run reads from, as the pre-read's empty-stream check reads it, and the FLOP
        # count's refusal cleared before the prefetch worker counts its first batch.
        run.current = current
        self._refusal = None
        if not complete and (pending or not plan.ended(current, interval.real_tokens, interval.consumed)):
            partition = self._stream_partition(plan.dataset)
            opened, ahead = self._source_opened(plan, run, partition, position)
            run.source = opened
            run.unworked = isinstance(run.source, ReadsInProcess) and run.source.in_process
            check_stream(run.source, mesh, self.microbatches, plan.dataset.batch, rows=self.rollout is None,
                         resumed=current if resumed and position is None and run.restarted is None else None)
            self._shape = staged(self._shape, stages_of(run.source))
            run.partition = partition
            # A stream handed on (`ahead`) stands where it was restored already: restored once.
            run.train = self._prefetched(plan, run, opened, None if ahead is not None else position, ahead)
            run.source = None  # Lifetime transferred to the prefetch worker.
            if self.rollout is None:
                # Read on the host before the state is placed, and agreed: a process whose read failed
                # stops its peers before any of them places one. The prefetcher places it at the first step.
                with run.startup.phase("read", "reading the first batch"):
                    first = waited_read(run, interval, agree=True, peek=True)
                # Its stages as its restore, done as it read its first batch, left them, before its fit check
                # and first compile key on them (`dew.data.staging.PhaseStaging.earlier`).
                self._shape = staged(self._shape, stages_of(opened))
                if first is not None:
                    # The phase it was read in, which its fit check and fresh compile read (`PhasePasses.at`).
                    self.phase_passes.at(first)
                    placed_first = placed_abstract(mesh, first)
                    # A process whose reader changed a field or a shape is refused by every process, as
                    # a compile refuses it, before the state it would check is traced from that batch.
                    agreed_same("training batch layout", lambda: batch_layout(split_fields(placed_first)[0]))
                    with run.startup.phase("check", "checking the state fits"):
                        # A plan made over it validated the state, which it does not check again.
                        if (held := self._compiler.unplaced_validation(planned_over(
                                handed(placed_first, self._shape.examples), self._shape))) is not None:
                            self.validation = held
                        else:
                            self._fitting(abstract, placed_first)
                    if fresh is not None:
                        begun = self._compiled_fresh(run, fresh, placed_first)
            elif position is not None:
                # Its first batch read, so its worker has restored the stream or started it again
                # (`_prefetched`), which the run reports as it starts (`DataRestarted`).
                waited_read(run, interval, agree=True, peek=True)
                self._shape = staged(self._shape, stages_of(opened))
        with run.startup.phase("place", "placing the state"):
            state, shardings = placed(begun)
        if begun is not None:
            run.startup.overlapped = begun.taken.is_set()
        if int(state.step) != current:
            raise ValueError(f"the checkpoint of step {current} holds a state at step {int(state.step)}")
        started = FitStarted(current, steps,
            checkpoints.source(current) if checkpoints is not None and position is not None else None,
            sum(leaf.size for leaf in jax.tree.leaves(state.variables["params"])), mesh.devices.size,
            jax.devices()[0].device_kind, jax.process_count(), dict(mesh.shape),
            split_share(state.variables),
            seed=self.seed, tokens=plan.tokens, examples=self._shape.examples,
            cadences=plan.recorded(self._config, self.accumulation, clocked=self._shape.examples is not None),
            groups=self._groups(state))
        self._report(started, current)
        if run.restarted is not None:
            self._report(DataRestarted(current, run.restarted), current)
            self._display.note(f"Data starts again at step {current}: its saved plan differs in "
                               f"{', '.join(run.restarted)}")
        if plan.dataset.held_out:
            self._display.note(f"validation: {plan.dataset.held_out} records held out of train")
        if plan.observe:
            plan.observe.opened(current, state, complete=complete)
        if complete:
            return state, shardings, True

        trained = [entry.module for entry in self.objective.program_key() if entry.trained]
        stored = sorted({str(leaf.dtype) for leaf in jax.tree.leaves(state.variables["params"])})
        compute = getattr(trained[0], "dtype", None) if trained else None
        precision = "/".join(stored)
        if compute is not None and [str(jnp.dtype(compute))] != stored:
            precision += f" parameters, {jnp.dtype(compute)} compute"
        shown = {**TRAINER_SHOWN, **self.objective.shown, **_reported(self.rollout, plan.scored)}
        agreed("training announcement", functools.partial(
            self._display.start, started, model=type(trained[0] if trained else self.objective).__name__,
            batch=plan.dataset.batch, precision=precision, shown=shown,
            averaged=self.objective.ema is not None and not self.objective.ema_is_reference))
        return state, shardings, False

    def _compiled_fresh(self, run: FitRun, fresh: Start, placed: Batch) -> Compiling | None:
        """A fresh start's first step compiled over `placed`, its first batch's shapes, at its phase
        (`PhasePasses.at`, which the start's fit check took), where the layout
        choice planned none over them, its start's program compiling beside it (`_start_compiling`); None
        where it is not compiled here (`_compiles_beside`). A refusal of its planning, a failed compile or an
        interrupt stops the run as the start compiles; its exit then waits for it (`options.compiling`)."""
        if not self._compiles_beside():
            return None
        begun = self._start_compiling(run, fresh)
        with run.startup.phase("compile", "compiling the step"), run.held():
            # As the loop hands its step the batch, planned once: where the layout's choice did, not again.
            if run.searched != planned_over(batch := handed(placed, self._shape.examples), self._shape):
                self._planned_unplaced(run, fresh, batch)
            mesh = self.device_mesh
            self._compiler.refuse_unplaced(run.searched, lambda: fresh.freed(mesh), mesh, begun)
        return begun

    def _start_compiling(self, run: FitRun, start: Start) -> Compiling | None:
        """`start`'s program compiling in a thread of its own (`start_compiling`), begun once a fit, by the
        layout choice beside its plan (`streaming.laid_start`) or as its first step compiles, taken by its
        placement; None where it is not compiled beside (`_compiles_beside`) or its executable is held."""
        if not self._compiles_beside():
            return None
        if run.start_compiling is None or run.start_compiling[0] is not start:
            begun = start_compiling(start.placing, start.initializer, shapes_of(start.key), start.abstract,
                                    start.shardings, self.device_mesh)
            run.start_compiling = start, begun
        return run.start_compiling[1]

    def _compiles_beside(self) -> bool:
        """Whether a start compiles beside its plan: none ahead, host-mastered, guided or retargeted."""
        return not (self._compiler.ahead is not None or self.host_master or pgle_runs()
                    or self.lower_for is not None)

    def _whole_validated(self, state: TrainState, batch: Batch, split: int) -> Validation:
        """`Layout.validate` of the whole state the run's steps keep between them reading `batch`'s
        shapes (a marked batch, as the stream gives it) in `split` microbatches: `state` with the
        accumulation its window pools. The narrow copies are left out: the plan's first rung drops
        them where the step does not fit with them (`dew.training.planning.FitSearch`)."""
        micro = microbatch_shapes(split_fields(batch)[0], split)
        # Its loss's trace the plan's candidates read again, over the state as they read it, as placed
        # (`StepCompiler.loss_shaped`, `dew.training._candidates.candidate_for`).
        with self._traced_on(self.device_mesh) as schedule:
            stepping = self._compiler.loss_shaped(self._stepping(), schedule)
            _, _, whole, _ = prepared_for(stepping, as_placed(stepping, state), micro, schedule, split,
                                          narrow=False)
        return self._validated(whole)[1]

    def _fitting(self, state: TrainState, batch: Batch) -> Validation:
        """The report of the whole state the run's steps keep reading `batch` (`_whole_validated`) in
        the first of the splits its plan may take (`splits`) whose devices hold it, refused, before
        anything is placed, where none does: the plan picks among them once the state is placed."""
        refusals = []
        for split in splits(self._shape.rows, batch, self.device_mesh, self.microbatches, self._shape.split):
            try:
                return self._whole_validated(state, batch, split)
            except LayoutRefused as refused:
                refusals.append(refused)
        raise refusals[-1]

    @staticmethod
    def _source_opened(plan: FitPlan, run: FitRun, partition: DataPartition, position: bytes | None
                       ) -> tuple[Iterator[Batch], tuple[Batch, Position | None] | None]:
        """The training stream of `partition`'s share the run reads, and the first batch it read already
        with the stream's position after it (`FitRun.primed`, the start's read for its input's shape), where
        the run reads its stream from its beginning: that stream, handed on; else a stream opened now, the
        primed one closed."""
        primed, run.primed = run.primed, None
        # Handed on where read from the run's position, restored there once (row 9663), not where a relaxed
        # resume starts a stage again (`FitRun.restarted`); a resume's on every process or none, so each runs
        # the same collectives (`resumed_on`'s; row 9713: a share that read nothing there agreed alone).
        mine = (primed is not None and primed[0] == partition and primed[4] == position
                and run.restarted is None)
        if position is not None and jax.process_count() > 1:
            from dew._coordination import from_every_process
            mine = all(from_every_process(mine))
        if mine and primed is not None:
            return primed[1], (primed[2], primed[3])
        if primed is not None:
            _closed(primed[1])
        return plan.dataset.train(partition), None

    def _prefetched(self, plan: FitPlan, run: FitRun, source: Iterator[Batch], position: bytes | None,
                    primed: tuple[Batch, Position | None] | None = None) -> DevicePrefetchIterator:
        """`source`'s batches placed ahead of the step by the prefetch worker, which restores it to
        `position` first, once a pool's processes agree their streams read the same records; a batch the
        start read already (`primed`, with the position after it) is its first."""
        assert run.partition is not None
        if position is None and run.restarted is not None and isinstance(
                source, StepPhases | RampedStream | PhasedStream):
            # Started again where its saved position was none of this run's: at the stage its step is in.
            position = restarted(source, None, None, run.current, run.restarted)
        elif position is not None and isinstance(source, PhasedStream):
            # A schedule's stage opens where the position stands, or where it starts again: the pool
            # agrees on the one it reads.
            position, differs = resumed_on(source, lambda: position, resume=self.data_resume,
                                           step=run.current)
            run.restarting(differs)

        def restore(stream: Checkpointable, saved: bytes) -> None:
            # On the worker that reads the stream, which it opens once (row 5577).
            run.restarting(restored_or_restarted(stream, saved, resume=self.data_resume,
                                                 step=run.current))
        if jax.process_count() > 1:
            # Each process opened its own stream over its own copy of the
            # corpus, and none reads a record before all agree it is one.
            agreed_same("training data", lambda: (
                f"{plan.dataset.batch} records a step of {stream_identity(source)}"))
        run.opened(source, self._shape.examples, counting=self._counting)
        run.marked = marked(run.partition, self._counted_batch)
        counted = run.marked if self.rollout is None else functools.partial(
            consumption_counted, clocked=self._shape.examples is not None, counting=self._counting,
            marks_rows=False)
        objective, inputs = self.objective, self.objective.inputs
        # What the stream states it hands each step, a rollout's batches aside, which make their own rows.
        produced = None if self.rollout is not None else Produced.of(plan.dataset, run.partition)
        # A rollout's batches are its prompts, which the objective reads once the rollout makes their rows.
        whole, phases, reads = self.rollout is None, self.phase_passes, run.placing(self.phase_passes)

        def prepare(batch: Batch) -> Batch:
            # Every batch as its loader states it, before it is placed (`Produced`), and as its objective
            # admits it (`Objective.check`), where no device step of its phase (`PhasePasses.steps`)
            # reshapes it, else its token ids within its model's table (`InputSpec.bounded`): an id past
            # the table reads no row; its gather fills NaN.
            if produced is not None:
                produced.checked(batch)
            if whole and not phases.steps(batch):
                objective.check(batch)
            elif inputs is not None:
                inputs.bounded(batch)
            return counted(batch)
        if run.pooled:
            run.emptied = Emptied(functools.partial(pooled_first, plan.dataset, run.partition), run.marked,
                                  functools.partial(shard_batch, self.device_mesh, reads=reads))
        return DevicePrefetchIterator(source, self.device_mesh, self._shape.prefetch, source_state=position,
                                      reads=reads, prepare=prepare, restore=restore, primed=primed)

    def _scheduled(self, plan: FitPlan, run: FitRun, opens: bool = True) -> bytes | None:
        """Open the next stage of a schedule where the run's commits reached the one it stands in, from the
        step that ended the last (`stage_reached`), where the run `opens` it: the position, a save's then."""
        reached = stage_reached(plan, run, opens=opens)
        if reached is None or not opens:
            return None if reached is None else reached[1]
        source, state, stage = reached
        self._display.note(f"Stage {stage} of the schedule begins at step {run.current}, after "
                           f"{run.clock.read} committed tokens")
        # An update pools one stage's batches: a window a rejection left part filled at the commit the
        # stage begins after is dropped as a ramp's stage drops it (`_staged`), and laid out for the
        # stage's batches, which may be shaped as no earlier stage's were (`_runner`).
        self._shape = dataclasses.replace(self._shape, stage_starts=self._shape.stage_starts | {run.current})
        run.train = self._prefetched(plan, run, source, state)
        run.source = None  # Lifetime transferred to the prefetch worker.
        return state

    def _between_steps(self, plan: FitPlan, run: FitRun, interval: Interval, state: TrainState,
                       shardings: Placement[TrainState], position, loss: jax.Array,
                       aux: dict[str, jax.Array], accepted: jax.Array) -> tuple[bool, TrainState, Position]:
        """The cadenced work after one step of `fit`: a schedule's stages its commit reached ended, the next
        opened where the run goes on, before anything reads ahead (`_scheduled`), the log, the validation,
        the checkpoints, the preemption notice. Returns whether the notice stops the run, and its place."""
        current, checkpoints = run.current, self.checkpoints
        before = run.clock.read
        real = plan.committed(interval, run.clock, state)
        position = self._scheduled(plan, run, not plan.finished(current, real, interval.consumed)) or position
        retimed(self, plan, run, position)
        record, aux = taken_record(aux)
        if record is not None:
            self.records.append(record)
        aux = {name: value for name, value in aux.items() if name not in (TRAINING_FLOPS, TOKENS)}
        run.training = {'train/loss': loss, **{f'train/{name}': value for name, value in aux.items()}}
        run.stepped = (loss, aux, accepted)
        counts = {"tokens": (real, before), "examples": (interval.consumed, interval.consumed_before)}
        logged = plan.falls(plan.log_every, current, counts)
        if logged:
            self._take(plan, run, interval, state)

        if isinstance(plan.checkpoint_every, datetime.timedelta):
            # The clock is read at the log interval, where the step is already waited on, so a pool's
            # processes agree on it there rather than gathering behind every step.
            run.checkpoint_due = False
            if logged:
                elapsed = time.perf_counter() - run.last_checkpoint
                due = elapsed >= plan.checkpoint_every.total_seconds()
                run.checkpoint_due = agree_process_phase(None, phase="checkpoint clock", available=due) > 0
        else:
            run.checkpoint_due = plan.falls(plan.checkpoint_every, current, counts)
        run.local_due = plan.falls(plan.local_every, current, counts)
        due = plan.due(current, counts)
        evaluation_due = bool(due) or plan.falls(plan.eval_every, current, counts)
        # A run's last step, read ahead where it evaluates or pauses (`FitRun.ends_here`), saves once.
        pausing = plan.paused(current, real, interval.consumed)
        ending = plan.finished(current, real, interval.consumed) or (
            (evaluation_due or pausing) and run.ends_here(interval))
        paused = not ending and pausing
        saving = not ending and (paused or run.checkpoint_due)
        scored = (paused or run.checkpoint_due) and plan.scores_at_save(paused=paused)
        if saving and (evaluation_due or scored) and checkpoints is not None:
            # Its save landed before the evaluation scoring it, which then loses no training if it fails.
            self._saves(plan, run, interval, state, position, {}, evaluation_due=False, full=paused)
            checkpoints.wait()
        if not ending and (evaluation_due or scored):
            read_taken(self, run)
            with run.outside_window(), run.held(), region("evaluate"):
                ranked = plan.saved_suites(paused=paused) if scored else ()
                names = None if ranked is None else tuple(dict.fromkeys((*due, *ranked)))
                run.evaluation = self._evaluator().evaluation(
                    plan, state, shardings, self._compiler.links(self.device_mesh), run.training, names,
                    examples=self._consumed(interval))
                run.scored = frozenset(plan.suites if names is None else names)
                run.other += run.evaluation.elapsed_seconds
        evaluated = run.evaluation
        scores = {} if evaluated is None or evaluated.step != current else dict(evaluated.scores)
        # A preemption inside the branch resumes this step to run it again (`Checkpoints.cooling`); at the
        # run's last step, after its final save (`_wind_down`). Points due together are one branch.
        crossed = run.committed_examples(interval, plan.example_points, state,
                                         (self._shape.split or 1) * self.accumulation)
        due = next((b for b in plan.branches if b.due(current, {**counts, "examples": crossed})), None)
        branch = None if due is None else due.pending(current, self.accumulation)
        if ending and branch is not None and checkpoints is not None:
            # Kept before the step's final save makes the run look complete (`Checkpoints.cooldown`).
            checkpoints.cooling(branch)
        if ending:
            run.cooling, branch = branch, None
        with contextlib.nullcontext() if branch is None else run.outside_window():
            state, cut = (state, False) if branch is None else self._cooled(plan, run, interval, state,
                                                                             shardings, position, branch)
        # Asked at every step on every process, as JAX's agreement needs, before the step's save, so a stop's
        # save is its one save, whole; the last step ends the run. A pause falls on the same step on every
        # process, so where it is reached none asks. A notice reached inside an update window stops the run
        # where the window closes, its save holding none (a window's handed copies' partial sums,
        # `narrow.Handed`, a block's gradient on each device): the notice stays reached until then.
        assert run.notice is not None
        stopping = paused or cut or (not ending and run.notice.reached() and not occupied(state.window))
        if not ending:
            self._saves(plan, run, interval, state, position, scores, evaluation_due=evaluation_due,
                        full=stopping)
        if plan.observe:
            with run.held():
                plan.observe.at(current, state)
        if run.stopped:
            return True, state, position
        if stopping:
            self._take(plan, run, interval, state, unlogged=True)
            if checkpoints is not None and interval.resumable != current:
                read_taken(self, run)
                run.other += saved_checkpoint(
                    self, checkpoints, current, state, position, interval,
                    training_best=not plan.validation and not plan.best, run=run)
            if paused:
                run.paused = current
            else:
                run.preempted = current
            return True, state, position
        return False, state, position

    def _cooled(self, plan: FitPlan, run: FitRun, interval: Interval, state: TrainState,
                shardings: Placement[TrainState], position: _position.Place,
                pending: Pending) -> tuple[TrainState, bool]:
        """Train the cooldown branch `pending` from `state`, on the run's batches from its data `position`,
        by the run's own compiled steps at the rates its state holds times the branch's decay
        (`scaled_rates`); score every suite on it as `cooldown/<split>` at the run's step, and discard
        it. The run's moving state waits on the host and its stream is closed meanwhile, so the devices
        hold one state and one prefetcher, as the run's plan sized them (`Trials`). Returns the run's
        state, and whether a preemption cut the branch short: then it stays pending beside the
        checkpoints (`Checkpoints.cooldown`), and a resume from this step runs it first."""
        (steps, shape), checkpoints = resolved(pending, self.accumulation), self.checkpoints
        # Its bytes, which the branch's stream and the run's again reopen from (`_position.stored`).
        if (position := _position.stored(position)) is None:
            raise ValueError("a cooldown branch reads on from the run's data position, and this stream "
                             "keeps none")
        assert run.partition is not None and run.notice is not None
        began, at, held = time.perf_counter(), state.step, held_rates(rated(state))
        self._display.note(f"Cooldown branch from step {run.current}: {steps} steps")
        if checkpoints is not None:
            checkpoints.cooling(pending)
        moving, frozen = apart(state)
        restore, step_at = snapshot(moving), jax.device_put(np.asarray(int(at), at.dtype), at.sharding)
        reading, run.ahead = run.train is not None, None
        if run.train is not None:
            run.train.close()
        branched = FitRun(run.started, run.startup, current=run.current, partition=run.partition,
                          reads=run.reads, compiled=run.compiled, programs=run.programs, marked=run.marked)
        # The branch's own clock of committed tokens, from the run's (`_scheduled`, `FitPlan.committed`).
        counted = interval.branched()
        branched.clock = TokenClock(*counted.clocked(state.pending_tokens))
        starts = self._shape.stage_starts
        cooled, done, cut = state, 0, False
        # A rollout run's branch draws from its own states named by its step (`rollout._branched`).
        with _branched(self.rollout, f"cooldown-{run.current}"):
            branched.train = self._prefetched(plan, branched, plan.dataset.train(run.partition), position)
            try:
                ends = plan.dataset.token_ends
                while done < steps:
                    # Only a schedule's stages and its end read the branch's committed tokens (`_scheduled`).
                    if ends is not None:
                        plan.committed(counted, branched.clock, cooled)
                    if schedule_ended(ends, lambda: branched.clock.read) or (cut := run.notice.reached()):
                        break
                    self._scheduled(plan, branched)
                    read = read_batch(branched, counted, cooled, self.rollout, self.device_mesh, run.marked,
                                      self._shape.examples, agree=branched.agrees(first=not done),
                                      phase="cooldown read", branch=True, objective=self._step_objective)
                    if read is None:
                        break
                    (batch, device, _), read = read, None
                    self.phase_passes.at(batch)
                    step, _, cooled = self._compiled_for(run.compiled, cooled, device, branched, counted,
                                                         reported=run.current)
                    factor = decay(shape, done // self.accumulation, steps // self.accumulation)
                    cooled, loss, aux, finite, _, committed = step(
                        rates_set(cooled, functools.partial(scaled_rates, held=held, factor=factor)), device)
                    counted_step(counted, branched, self.objective.row_tokens, batch, device, None, loss,
                                 finite, committed, aux)
                    done, branched.current = done + 1, branched.current + 1
            finally:
                self._shape = dataclasses.replace(self._shape, stage_starts=starts)
                if branched.train is not None:
                    branched.train.close()
                if branched.source is not None:  # a stage's stream not yet handed on (`_scheduled`)
                    _closed(branched.source)
        run.cooling = pending if cut else None
        if cut:
            self._display.note(f"Preempted inside the cooldown from step {run.current}, which a resume runs")
        elif done < steps:
            self._display.note(f"The training data ran out {done} steps into the cooldown from step "
                               f"{run.current}, which records no score")
        else:
            self._evaluator().evaluation(
                dataclasses.replace(plan, summaries=()), dataclasses.replace(cooled, step=step_at), shardings,
                self._compiler.links(self.device_mesh), {}, examples=self._consumed(interval, counted),
                cooled=True)
        if checkpoints is not None and not cut:
            checkpoints.cooling(None)
        released(apart(cooled)[0])
        restored = together(restore(), frozen)
        if reading:
            run.train = self._prefetched(plan, run, plan.dataset.train(run.partition), position)
        run.other += time.perf_counter() - began
        return restored, cut

    def _best_model(self, final: TrainState, run: FitRun) -> TrainState:
        """`final` with the model state of the step the run ranked best (`MODEL_STATE`): read from
        its best checkpoint, a weights-only one included, or without `Checkpoints` from the copy the
        run held (`HeldBest`)."""
        checkpoints = self.checkpoints
        if checkpoints is None:
            return run.best.state(final)
        checkpoints.wait()  # the best may be the last step's save, still in flight
        template = {name: jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), value)
            for name in MODEL_STATE if (value := getattr(final, name)) is not None}
        model, _ = self._staging.restore(checkpoints, template, "best")
        return dataclasses.replace(final, **{name: model[name] for name in template})

    def _take(self, plan: FitPlan, run: FitRun, interval: Interval, state: TrainState, *,
              unlogged: bool = False) -> None:
        """Take the log of the interval ending at the current step (`Interval.take`); with `unlogged`, only
        where it holds steps no log took, as the step a run ends on between its logging steps does."""
        if run.stepped is None or (unlogged and not interval.since_log):
            return
        if unlogged:
            # The latest logging step's log, which the loop reads a step late, goes first.
            read_taken(self, run)
        loss, aux, accepted = run.stepped
        run.taken = interval.take(run.current, loss, aux, accepted, copied(state),
                                  {} if self.rollout is None else dict(_rollout_metrics(self.rollout)),
                                  {**plan.dataset.statistics(), **interval.consumption(self._shape.examples)})

    def _saves(self, plan: FitPlan, run: FitRun, interval: Interval, state: TrainState, position,
               scores: Mapping[str, float], *, evaluation_due: bool, final: bool = False,
               full: bool = False) -> None:
        """Resolve cadence, ranking, stopping and unconditional final saves in one place; with `full`,
        the step's save holds the whole state and the data position, as a pause's must."""
        checkpoints, current = self.checkpoints, run.current
        ranking = rankings(plan.best, scores, validation=next(iter(plan.suites)) if plan.validation else None,
                           declared=plan.declared, objective=self.objective)
        if plan.held_best and evaluation_due:
            run.best.offer(ranking, dataclasses.replace(state, compute=None))
        winners = checkpoints._candidates(ranking) if (
            evaluation_due and checkpoints is not None and (plan.checkpoint_every or plan.best)) else ()
        if not run.stopped and scores and plan.plateaued(run, scores):
            self._take(plan, run, interval, state, unlogged=True)
            run.stopped = True
            run.stop_control['stop_reason'] = 'validation plateau'
            self._display.note("Stopped: validation plateau")
            if not final:
                # The plateau's step is the run's last, which `_wind_down` scores whole and saves (`final`).
                return
        candidate = bool(winners) or (run.stopped and checkpoints is not None)
        if (checkpoints is not None and interval.last_saved != current
                and (run.checkpoint_due or candidate or (final and plan.checkpoint_final) or full)):
            read_taken(self, run)
            # A save of weights alone is no step to resume from, so not the run's last (`FitRun.ends_here`).
            run.other += saved_checkpoint(
                self, checkpoints, current, state, position, interval, scores=scores, ranking=ranking,
                training_best=not plan.validation and not plan.best, run=run,
                provisional=not final and plan.evaluates,
                weights_only=not run.checkpoint_due and not run.stopped and not full
                and not (final and plan.checkpoint_final) and bool(winners)
                and all(rank.weights_only for rank in winners) and not run.ends_here(interval))
            run.last_checkpoint, run.saved = time.perf_counter(), (current, frozenset(scores))
        elif scores and checkpoints is not None and run.saved is not None and run.saved[0] == current:
            checkpoints.scored(current, {k: v for k, v in scores.items() if k not in run.saved[1]}, ranking,
                               run.stop_control)
        if run.local_due and checkpoints is not None and run.last_local_saved != current:
            read_taken(self, run)
            run.other += saved_local_checkpoint(self, checkpoints, current, state, position, interval, run)
            run.last_local_saved = current

    def _wind_down(self, plan: FitPlan, run: FitRun, interval: Interval, state: TrainState,
                   shardings: Placement[TrainState], position, profiler: Profiler | None) -> TrainState:
        """`fit` after its last step: the stream closed, a preemption
        announced, the trace window stopped, the checkpoint of the state the run ends on, written whole and
        landed before the final validation of every suite the step has not scored (skipped on a preemption or
        a pause, which a resume continues), then ranked by its scores: a budget's last step, a stream's that
        ran out and a plateau's (`_between_steps`)."""
        profile, checkpoints, current, loss = self.profile, self.checkpoints, run.current, run.loss
        self._take(plan, run, interval, state, unlogged=True)
        read_taken(self, run)
        if run.notice is not None and run.cooling is None:
            # A last step's cooldown asks the notice between its steps; `_closed` closes it then.
            run.notice.close()
        paused = time.perf_counter()
        if run.train is not None:
            run.train.close()
            run.train = None
        run.other += time.perf_counter() - paused
        if run.preempted is not None:
            stopped_at = run.preempted

            def announce_preemption() -> None:
                self._display.note(f"Preempted at step {stopped_at}: " + (
                    f"its checkpoint and data position go to {checkpoints.directory}, "
                    "where the next run resumes" if checkpoints is not None
                    else "the trainer has no checkpointer, so nothing is written"))

            agreed("preemption announcement", announce_preemption)
        if run.paused is not None and checkpoints is not None:
            self._display.note(f"Paused at step {run.paused}: its checkpoint and data position are in "
                               f"{checkpoints.directory}, where the run resumed without the pause goes on")
        if run.tracing and profile is not None:
            run.tracing = False
            # The window outlived the run, and a trace left running takes the next one down with it.
            assert profiler is not None
            run.close_window(profiler)
        interval.check_finite(current, self._display)
        if loss is not None:
            # The last step has to land before the wall time is read.
            loss.block_until_ready()
        scores: Mapping[str, float] = {}
        # A plateau or a stream that ran out ends a run whose last step may have evaluated some suites
        # already: only the others are scored now, joined to the scores that step reported.
        joined = run.evaluation if run.evaluation is not None and run.evaluation.step == current else None
        scored = run.scored if joined is not None else frozenset()
        if plan.evaluates and run.preempted is None and run.paused is None:
            missing = [name for name in plan.suites if name not in scored]
            if checkpoints is not None and (not plan.suites or missing) and (plan.checkpoint_final
                                                                             or run.checkpoint_due):
                self._saves(plan, run, interval, state, position, {}, evaluation_due=False, full=True)
                checkpoints.wait()
            if not plan.suites or missing:
                run.evaluation = self._evaluator().evaluation(
                    plan, state, shardings, self._compiler.links(self.device_mesh), run.training, missing,
                    joined=None if joined is None else joined.scores, examples=self._consumed(interval))
                run.other += run.evaluation.elapsed_seconds
            assert run.evaluation is not None
            scores = run.evaluation.scores
        # A token update may cross the pause and the budget at once, which still saves the whole state.
        self._saves(plan, run, interval, state, position, scores, evaluation_due=bool(scores), final=True,
                    full=plan.paused(current, run.clock.read, interval.consumed))
        if run.cooling is not None and run.preempted is None and run.paused is None:
            # The last step's branch, its main model scored and saved first, which a resume from the
            # step runs again where a preemption cuts it short.
            state, cut = self._cooled(plan, run, interval, state, shardings, position, run.cooling)
            if cut and checkpoints is not None and interval.resumable != current:
                # Whatever the final-save policy, the step the branch resumes from is written whole.
                run.other += saved_checkpoint(self, checkpoints, current, state, position, interval,
                                              training_best=False, run=run)
            run.preempted = current if cut else None
        if plan.observe:
            plan.observe.last(current, state)
        if checkpoints is not None:
            checkpoints.wait()
        return state

    def _evaluator(self) -> Evaluator:
        """The run's evaluations (`Evaluator`), over what this trainer states of them."""
        return Evaluator(self.objective, self.layout, self.device_mesh, self.state_mesh, self.microbatches,
                         self.accumulation, self._display, self.tracker, self.checkpoints is not None)

    def _consumed(self, *intervals: Interval) -> int | None:
        """The examples a run on the examples clock had consumed, as its host counted them over `intervals`
        (`Interval.consumed`: the run's, and a cooldown branch's beyond it), the count its log records;
        None for a run counted in steps."""
        return None if self._shape.examples is None else sum(interval.consumed for interval in intervals)

    def _preflight(self, dataset: Loader, stop, suites: Mapping[str, EvalSuite], *,
                   previewed: bool, stated: Dataset | Loader | Handed, loss: bool) -> None:
        """The refusals `fit` makes before it places anything: validation nothing reads, a rollout that
        checkpoints its state in a pool (`_rollout_admitted`), and a pipeline's batch, whose placement could
        take minutes or run out of memory before the error. Every other mesh's batch is checked with its
        stream (`check_stream`), a ramp's at each of its stages. The checkpoints learn why no record rebuilds
        a run of this trainer on the data it was `stated` (`Checkpoints.python_run`), and its checkpoints'
        declaration is built (`_artifact`), resolving the tokenizer whose files it states and the checkpoints
        hold (`Checkpoints.save`), held to be the objective's run tokenizer (`declared_tokenizer`): a host
        that cannot resolve it, or an objective whose run tokenizer is not the one its record states, refuses
        before step 0, not at the first checkpoint (train 972's and 978's reviews). `previewed` is the pool's
        preview (`fit`'s ask where rank 0's tracker takes it), so each refusal is every rank's."""
        if self.checkpoints is not None:
            from dew.inference.tasks import declared_tokenizer

            declared_tokenizer(self._artifact(), self.objective.run_tokenizer())
            given = {"a rollout (rollout=)": _rollout_admitted(self.rollout),
                     "a custom step (step=)": self.step, "a tracker (tracker=)": self.tracker,
                     "recording each step's draws (record=True)": self.record or None}
            self.checkpoints.python_run(unrecorded_parts(
                type(self.objective).__name__, stated, optimized=self._config is not None,
                seeded=self.seed is not None, mesh=self.mesh, given=given))
        # A preview samples where a validation of batches runs (`Evaluation.run`), refused where it would.
        previewing = previewed and any(not episodic(suite.data) for suite in suites.values())
        if previewing and (refusal := self.objective.preview_refusal()) is not None:
            raise ValueError(f"preview=True samples the model, which refuses generation: {refusal}")
        for name, suite in suites.items():
            if loss and not episodic(suite.data) and all(metric.name != 'loss' for metric in suite.metrics):
                self.objective._check_validation_loss()
            if (stop is None or not isinstance(stop.metric, TrainingScalar)) and suite.every:
                read = self.objective.defines_validation_loss or self.checkpoints is not None or loss
                validation_read(name, suite, read=read, previewed=previewed)
        if self.device_mesh.shape.get(STAGE_AXIS, 1) > 1 and self.rollout is None:
            check_batch(dataset.batch, self.device_mesh, self.microbatches)

    def _step_objective(self, batch: Batch) -> Objective[Loss, Effects]:
        """The objective the step reading `batch` trains: the run's own, or its copy at the pass count of the
        phase `batch` was read in (`phase_passes`), which the step is compiled at, before a rollout draws
        for it (`Rollout`)."""
        return self.phase_passes.objective_for(self.phase_passes.count(batch))

    def _counted_batch(self, batch: Batch) -> Batch:
        """Prepare host counts before placement, never fetch a device batch to count it.

        The count is the capability: from the first batch whose work the model or objective cannot declare
        (`MissingFlopsCount`, as a media row's tower), this process counts no more, says why in the debug
        log, and trains on. Its batches keep their work columns, as unknown work (`uncounted`), so every
        process runs one step program and the step's global sum leaves train/mfu unreported pool-wide. One
        thread prepares batches, the prefetch worker or a rollout's caller, and only it writes the reason.
        A count asked of the objective directly stays strict. A phased run's batch is counted at its
        phase's model (`phase_passes`).
        """
        batch = consumption_counted(batch, clocked=self._shape.examples is not None, counting=self._counting)
        if self._refusal is None:
            # The model the batch's step runs: its phase's pass count (`phase_passes`), read off the batch,
            # since this thread prepares it ahead of the step that takes the count.
            objective = self._step_objective(batch)
            try:
                return prepare_counts(objective, batch, count_model=True, counts=self.phase_passes.counted())
            except MissingFlopsCount as missing:
                self._refusal = str(missing)
                _log.debug("train/mfu is not reported for %s: %s", type(self.objective).__name__, missing)
        counted = prepare_counts(self.objective, batch, count_model=False)
        return counted if self._refusal is None else uncounted(counted, self.phase_passes.drawn_cap())

    def _compiled_for(self, compiled: CodeBounded[Hashable, tuple[CompiledStep, StepFlops | None]],
                      state: TrainState, batch: Batch, run: FitRun, interval: Interval,
                      reported: int | None = None) -> tuple[CompiledStep, StepFlops | None, TrainState]:
        """Return the step compiled for this batch's abstract signature (`batch_signature`),
        compiling on first sight, and the state to step, a fresh copy where AutoPGLE profiled it
        on trials (`Trials`). A compile reads `run`'s pending log first: it holds the devices idle
        anyway, and its seconds are the next interval's.

        A ramped run reads a new shape at every stage, so `compiled` keeps one step per stage with the FLOPs
        measured for it. A batch whose dtype, fields or a node's static field change at the same shapes is
        another program, compiled as one: an executable refuses it. A step that begins a ramp's or a
        schedule's stage gets its state with the window a rejection left part filled dropped (`_staged`), the
        state an AutoPGLE trial steps on too. A compile reports at `reported`, a cooldown branch's at the
        run's step, else at the state's; a step drawing its pass counts draws them at `interval`'s."""
        state = self._staged(state, run.current)
        signature = self.phase_passes.key(batch_signature(batch))
        later = (None if signature in compiled or self._later is None  # its phase's plan off the loop
                 else self._later.waited(self.phase_passes.phase, signature))
        if signature not in compiled and (self.phase_passes.begins(run.programs) or later is not None) and (
                not occupied(state.window)):
            # A phase of other passes, or one whose step was planned off the loop, begins at an update's end:
            # planned afresh, as off the loop, at the split given or its own, over a fresh state's holding,
            # no window laid out; one beginning inside an update keeps the run's, its open window's.
            self._planned_afresh()
            if state.inner is None:
                state = freshly_held(state)
                # Its empty window binds no split: the new step's window is built over it.
                self._compiler.afresh = True
        if later is not None:  # its executables but the plan's dropped once the compile takes one
            self._compiler.settle_with(later)
        # Trials here serve only explicitly enabled AutoPGLE, never frontier timing.
        trials = Trials(state, batch)
        if signature not in compiled:
            if self.rollout is None:
                # Each step the run has not compiled checks its batch against what the objective declares, a
                # later ramp's, schedule's or cooldown's as the first; a rollout writes its own.
                check_inputs(self, batch)
            read_taken(self, run)
            # A process whose reader changed a field or a shape would compile
            # a program whose collectives its peers' never meet.
            agreed_same("training batch layout", lambda: batch_layout(batch))
            began = time.perf_counter()
            with region("compile"), run.held():
                step = self.compile(state, batch, trials)
            planned = None if self._compiled is None else self._compiled.planned
            run.hold_step(signature, (step, self.step_flops), self.executable, planned,
                          self.phase_passes.program)
            seconds = time.perf_counter() - began
            settled_heap(run, compiled=True)
            links = {axis: AxisLink(link.bytes_per_second, link.spread) for axis, link in self.links.items()}
            run.signatures[signature] = signature_digest(signature)
            self._report(StepCompiled(seconds, recompute_record(self.objective), links, self.memory,
                                      self.plan, run.signatures[signature]),
                         int(trials.state.step) if reported is None else reported)
            self._unproven = True
        settled_heap(run)  # A step the process held, its fit's start collected all the same.
        # The step compiled for this batch's signature, which a profile window that stops after it names.
        run.signature = run.signatures.get(signature)
        return (*self._compiler.drawn(compiled[signature], interval, run.current), trials.state)

    def _report(self, value: Record, step: int, after: Callable[[], None] | None = None) -> None:
        """Hand one record to the tracker on rank zero, then agree with the pool.

        The record's type names the phase, so a rank that failed to report is heard about at the report the
        pool was making, not at the next collective. `after` is the work the record reports, run first inside
        the same agreement: a rank whose work fails after its own coordination rounds (a checkpoint's position
        gather, then its write) meets its peers at this report, rather than skip it while they wait there."""
        def send() -> None:
            if after is not None:
                after()
            if jax.process_index() == 0 and self.tracker is not None:
                self.tracker.artifact(value, step)

        agreed(type(value).__name__, send)
