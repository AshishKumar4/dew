"""Admit the checkpoint and its data position before starting the array read.
Earlier checkpoints can lack delayed-scaling histories needed for exact continuation."""
from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
from collections.abc import Iterator
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec

from dew._records import JSON
from dew.checkpoints import Checkpoints
from dew.checkpoints._step_records import WINDOW_COLLECTIONS, WINDOW_FROM
from dew.data.dataset import DataPartition
from dew.data.plan import PlanChanged, environment_changes
from dew.distributed.placement import placed_shapes
from dew.held_updates import input_held
from dew.nn.dense import NVFP4_HISTORY, NVFP4_PENDING
from dew.objectives.base import Objective
from dew.state import TrainState, started_fields
from dew.training.startup import refuse_other_computation

if TYPE_CHECKING:
    from dew.training._fit import FitRun, Start
    from dew.training.trainer import Trainer


def reset_objective[L, E](trainer: Trainer[L, E]) -> None:
    """Reset trainer, compiler, and phase passes to `stated_objective` with no checkpoint provenance."""
    trainer._admitted_training = None
    trainer.phase_passes.bound(trainer.stated_objective, trainer, trainer._compiler)


def stamped[L, E](trainer: Trainer[L, E], state: TrainState) -> TrainState:
    """Return `state` stamped with `trainer`'s admitted checkpoint provenance when present."""
    if trainer._admitted_training is None:
        return state
    return dataclasses.replace(state, checkpoint_training=trainer._admitted_training)


def bind_checkpoint_training[L, E](trainer: Trainer[L, E], training: JSON) -> None:
    """Bind the resumed objective for `training` through the shared cache and record the objective's
    canonical replayable resume binding (`Objective.resumed_training`), or None when unchanged."""
    admitted = trainer.stated_objective.resumed(training)
    if admitted is trainer.stated_objective:
        reset_objective(trainer)
        return
    binding = trainer.stated_objective.resumed_training(training)
    key = json.dumps(binding, sort_keys=True, separators=(",", ":"))
    cached = trainer._resumed_objectives.get(key)
    if cached is None:
        cached = admitted if binding == training else trainer.stated_objective.resumed(json.loads(key))
        trainer._resumed_objectives[key] = cached
    trainer._admitted_training = key
    trainer.phase_passes.bound(cached, trainer, trainer._compiler)


def objective_for[L, E](trainer: Trainer[L, E], state: TrainState | None) -> Objective[L, E]:
    """The objective for `state`: `stated_objective.resumed(...)` when `state` carries checkpoint
    training provenance (across placements, trainers, or fresh processes), else `stated_objective`."""
    if state is None or state.checkpoint_training is None:
        return trainer.stated_objective
    cached = trainer._resumed_objectives.get(state.checkpoint_training)
    if cached is None:
        cached = trainer.stated_objective.resumed(json.loads(state.checkpoint_training))
        trainer._resumed_objectives[state.checkpoint_training] = cached
    return cached


@contextlib.contextmanager
def with_state_objective[L, E](trainer: Trainer[L, E], state: TrainState) -> Iterator[None]:
    """Scope `trainer`, `_compiler`, and `phase_passes` to `state`'s objective while preserving any active
    fixed phase pass count."""
    target = objective_for(trainer, state)
    previous_base = trainer.phase_passes.base
    if target is previous_base:
        yield
        return
    previous_obj = trainer.objective
    trainer.phase_passes.bound(target, trainer, trainer._compiler)
    try:
        with trainer.phase_passes.scoped(trainer, trainer._compiler):
            yield
    finally:
        trainer.phase_passes.bound(previous_base, trainer, trainer._compiler)
        if previous_obj is not previous_base:
            trainer.objective = trainer._compiler.objective = previous_obj


def admit_checkpoint[L, E](trainer: Trainer[L, E], resume: int, training: JSON = None) -> JSON:
    """Install the saved rung before comparing the computation and tracing the step, and, the computation the
    step's, the objective it continues by (`Objective.resumed`) bound to the fit, never the trainer's own."""
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    trainer._compiler.resume_rung(checkpoints._rung(resume))
    if training is None:
        training = checkpoints.training(resume)
    refuse_other_computation(trainer, checkpoints, resume, training)
    bind_checkpoint_training(trainer, training)
    if (wrote := checkpoints.environment(resume)) is not None:
        environment_changes(wrote)
    return training


def cursor[L, E](trainer: Trainer[L, E], step: int) -> tuple[bytes | None, tuple[str, ...]]:
    """Read the admitted step's position before opening the data source."""
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    try:
        return checkpoints.position(step, DataPartition.of(trainer.device_mesh)), ()
    except PlanChanged as changed:
        if trainer.data_resume == "exact":
            raise
        return None, tuple(changed.differs)


def array_read[L, E](trainer: Trainer[L, E], start: Start, abstract: TrainState, *, positioned: bool):
    """Bind a restore to its admitted template. A fit has already read the position on the caller."""
    checkpoints, step = trainer.checkpoints, start.resume
    assert checkpoints is not None and step is not None
    template = replay_start(trainer, step, waiting_restored(trainer._configured(placed_shapes(abstract,
                                                                                         start.shardings))))
    refuse_lost_reference(template, checkpoints, step)
    share = DataPartition.of(trainer.device_mesh) if positioned else None
    return functools.partial(trainer._staging.restore, checkpoints, template, step, share)


def restoring[L, E](trainer: Trainer[L, E], run: FitRun, start: Start,
                    scope: contextlib.ExitStack) -> Start:
    """Start the array read once admission and the data cursor are settled. A pool restores in order
    with its other agreements. A host-mastered restore needs the banked shapes made at placement."""
    if trainer.host_master or jax.process_count() > 1:
        checkpoints, step = trainer.checkpoints, start.resume
        if checkpoints is not None and step is not None and WINDOW_FROM in checkpoints.control(step):
            resume_shape(trainer, start)  # A replay steps at its save's split, which no window states.
        return start
    resume_shape(trainer, start)
    load = array_read(trainer, start, start.abstract, positioned=False)
    future = scope.enter_context(run.startup.beside("restore", load))
    return dataclasses.replace(start, restoring=future)


def resume_shape[L, E](trainer: Trainer[L, E], start: Start) -> None:
    """Plan a resume at the split its checkpoint's accumulation window binds, also for compile-ahead."""
    from dew.training.compiler import resumed_stepping

    checkpoints, step = trainer.checkpoints, start.resume
    assert checkpoints is not None and step is not None
    # The checkpoint drops empty windows. A saved one already holds part of an update, as one holding its
    # update's start does (`replay_start`), whose replay steps at its split.
    window = start.abstract.window is not None or WINDOW_FROM in checkpoints.control(step)
    trainer._shape = resumed_stepping(
        trainer._stepping(), checkpoints.window_size(step), held=window, pools=window,
        replicas=start.abstract.inner is not None and step > 0).shape


def waiting_restored(template: TrainState) -> TrainState:
    """`template` with what waits to roll into its amax histories (`NVFP4_PENDING`) held as nothing waiting,
    placed: a checkpoint an earlier Dew wrote holds no such collection, and a restore keeps a leaf the
    template holds concretely where the checkpoint lacks it (`Checkpoints.restore`); one that holds it
    restores it over this."""
    if NVFP4_PENDING not in template.variables:
        return template
    nothing = jax.tree.map(lambda leaf: jax.device_put(jnp.full(leaf.shape, -1.0, leaf.dtype), leaf.sharding),
                           template.variables[NVFP4_PENDING])
    return dataclasses.replace(template, variables={**template.variables, NVFP4_PENDING: nothing})


def replay_start[L, E](trainer: Trainer[L, E], step: int, template: TrainState) -> TrainState:
    """`template` with the start of the update a save inside one holds (`TrainState.began`, its control's
    `WINDOW_FROM`), laid out as `template`'s fields, its collections placed as the state's and the rest
    replicated, which the resume rolls back to (`dew.state.rolled_back`); as it is for any other save."""
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    control = checkpoints.control(step)
    if WINDOW_FROM not in control:
        return template
    replicated = NamedSharding(trainer.state_mesh, PartitionSpec())

    def placed(leaf, sharding=replicated):
        return jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=sharding)

    named = control.get(WINDOW_COLLECTIONS)
    began = started_fields(template, [str(name) for name in named] if isinstance(named, list) else ())
    held = dataclasses.replace(jax.tree.map(placed, dataclasses.replace(began, mutable=None)),
                               mutable=None if began.mutable is None else jax.tree.map(
                                   lambda leaf: placed(leaf, leaf.sharding), began.mutable))
    return dataclasses.replace(template, began=held)


def refuse_lost_reference(template: TrainState, checkpoints: Checkpoints, step: int | str) -> None:
    """Refuse a frozen reference's restore (`Objective.ema_is_reference`) from a checkpoint an earlier Dew
    wrote, which kept no amax histories of the reference (`NVFP4_HISTORY` under `ema`, row 13057): its start's
    histories are recorded nowhere, a trained start's among them, which set the reference's scales and so its
    loss, and no live history stands for them."""
    if template.ema is None or NVFP4_HISTORY not in template.ema:
        return
    if NVFP4_HISTORY not in (checkpoints.stored(step).get("ema") or {}):
        raise ValueError(
            f"the checkpoint at step {step} in {checkpoints.directory} holds no amax histories of its "
            f"frozen reference: the Dew that wrote it kept the reference's delayed-scaling NVFP4 histories "
            f"nowhere, so its reference cannot be restored as it scaled; resume it with the Dew that wrote "
            f"it, or start the run again from its weights")


def refuse_lost_waiting(state: TrainState, checkpoints: Checkpoints, step: int | str) -> None:
    """Refuse a restored state whose checkpoint holds no record of what waits to roll into its amax
    histories (`NVFP4_PENDING`, which an earlier Dew wrote none of) while its optimizer holds an input it
    took (an `optax.MultiSteps` window part filled): what that taken call recorded is lost, and no restore
    can recover it (row 12994). A checkpoint that holds the collection restores it as it was written,
    nothing waiting among what it may hold."""
    if NVFP4_PENDING not in state.variables or not bool(input_held(state.opt_state)):
        return
    if NVFP4_PENDING not in (checkpoints.stored(step).get("variables") or {}):
        raise ValueError(
            f"the checkpoint at step {step} in {checkpoints.directory} was written partway through an "
            f"update its optimizer holds back, by a Dew that kept no record of the amax its taken calls "
            f"recorded ({NVFP4_PENDING!r}), so the delayed-scaling NVFP4 histories that update rolls cannot "
            f"be restored; resume it from a checkpoint written where an update applied, or with the Dew "
            f"that wrote it")
