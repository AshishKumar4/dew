"""A run's restore from a checkpoint: its record admitted before anything compiles (`admitted`), its bulk
restored beside the start (`restoring`); and one an earlier Dew wrote, which may lack the delayed-scaling
NVFP4 state this one keeps: what waits to roll into its amax histories held as nothing waiting
(`waiting_restored`), and the restores no default can stand in for refused (`refuse_lost_reference`,
`refuse_lost_waiting`)."""
from __future__ import annotations

import contextlib
import dataclasses
import functools
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp

from dew.checkpoints import Checkpoints
from dew.checkpoints._step_records import Selected
from dew.data.dataset import DataPartition
from dew.data.plan import PlanChanged, environment_changes
from dew.distributed.placement import placed_shapes
from dew.held_updates import input_held
from dew.nn.dense import NVFP4_HISTORY, NVFP4_PENDING
from dew.state import TrainState
from dew.training.startup import refuse_other_computation

if TYPE_CHECKING:
    from collections.abc import Iterator

    from dew.training._fit import FitRun, Start
    from dew.training.trainer import Trainer


@contextlib.contextmanager
def selected(checkpoints: Checkpoints | None) -> Iterator[None]:
    """Keep the step and its tier fixed until placement finishes, including on a failed load."""
    if checkpoints is None:
        yield
        return
    if checkpoints._selected is None:
        checkpoints._selected = Selected.of(checkpoints)
    try:
        yield
    finally:
        checkpoints._selected = None


def admit_checkpoint(trainer: Trainer, resume: int, *, numerics_admitted: bool = False) -> None:
    """Install the saved rung before comparing the computation and tracing the step."""
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    trainer._compiler.resume_rung(checkpoints._rung(resume))
    refuse_other_computation(trainer, checkpoints, resume, numerics_admitted=numerics_admitted)
    if (wrote := checkpoints.environment(resume)) is not None:
        environment_changes(wrote)


def cursor(trainer: Trainer, step: int) -> tuple[bytes | None, tuple[str, ...]]:
    """Read the admitted step's position before opening the data source."""
    checkpoints = trainer.checkpoints
    assert checkpoints is not None
    try:
        return checkpoints.position(step, DataPartition.of(trainer.device_mesh)), ()
    except PlanChanged as changed:
        if trainer.data_resume == "exact":
            raise
        return None, tuple(changed.differs)


def restore(trainer: Trainer, start: Start, abstract: TrainState, *, positioned: bool):
    """Bind a restore to its admitted template. A fit has already read the position on the caller."""
    checkpoints, step = trainer.checkpoints, start.resume
    assert checkpoints is not None and step is not None
    template = waiting_restored(trainer._configured(placed_shapes(abstract, start.shardings)))
    refuse_lost_reference(template, checkpoints, step)
    share = DataPartition.of(trainer.device_mesh) if positioned else None
    return functools.partial(trainer._staging.restore, checkpoints, template, step, share)


def restoring(trainer: Trainer, run: FitRun, start: Start, scope: contextlib.ExitStack) -> Start:
    """Start the array read once admission and the data cursor are settled. A pool restores in order
    with its other agreements. A host-mastered restore needs the banked shapes made at placement."""
    if trainer.host_master or jax.process_count() > 1:
        return start
    load = restore(trainer, start, start.abstract, positioned=False)
    future = scope.enter_context(run.startup.beside("restore", load))
    return dataclasses.replace(start, restoring=future)


def resume_shape(trainer: Trainer, start: Start) -> None:
    """Plan a resume at the split its checkpoint's accumulation window binds, also for compile-ahead."""
    from dew.training.compiler import resumed_stepping

    checkpoints, step = trainer.checkpoints, start.resume
    assert checkpoints is not None and step is not None
    # The checkpoint drops empty windows. A saved one already holds part of an update.
    window = start.abstract.window is not None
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
