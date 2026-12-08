"""A run's restore from a checkpoint an earlier Dew wrote, which may lack the delayed-scaling NVFP4 state
this one keeps: what waits to roll into its amax histories held as nothing waiting (`waiting_restored`), and
the restores no default can stand in for refused (`refuse_lost_reference`, `refuse_lost_waiting`)."""
from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp

from dew.checkpoints import Checkpoints
from dew.held_updates import input_held
from dew.nn.dense import NVFP4_HISTORY, NVFP4_PENDING
from dew.state import TrainState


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
