"""Sharding, FSDP and data-pipeline tests on a simulated 8-device CPU mesh.

The parity tests are the safety net for the partitioned step: a run over eight
devices, and over a sharded parameter tree, has to produce the numbers a plain
single-device optax loop produces, otherwise the collectives GSPMD derived are
not the ones we meant.
"""


import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from diffusion_support import DeterministicObjective
from flax import linen as nn

from dew.objectives.base import Aux, Objective
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced

# Needs the eight simulated CPU devices conftest configures; the GPU lane skips it.
pytestmark = pytest.mark.mesh


RES = 8
BATCH = 8
# The test model's parameters are far below the production shard threshold, so
# the threshold is lowered; at the production value "FSDP on" would replicate
# everything.
TINY = 256


def images():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(BATCH, RES, RES, 3)).astype(np.uint8)


def batches():
    batch = {"image": images()}
    while True:
        yield batch


def make_trainer(tmp_path=None, fsdp=1, optimizer=None, objective=None, tracker=None,
                 advanced=None, **kwargs):
    checkpoints = None if tmp_path is None else Checkpoints(str(tmp_path), keep=4)
    return Trainer(
        DeterministicObjective() if objective is None else objective,
        optax.adam(1e-3) if optimizer is None else optimizer,
        key=jax.random.key(0),
        mesh=MeshSpec(fsdp=fsdp),
        advanced=dataclasses.replace(advanced or TrainerAdvanced(), layout=Layout(min_shard=TINY)),
        checkpoints=checkpoints,
        tracker=tracker,
        **kwargs,
    )


# --------------------------------------------------------------------------
# Sharding heuristic
# --------------------------------------------------------------------------

class Decoder(nn.Module):
    @nn.compact
    def __call__(self, x):
        return nn.Dense(8, use_bias=False, name="readout")(x)


class Readouts(nn.Module):
    """A top-level `readout` whose module boxes its kernel's axes, a plain
    `readout` of the same shape under `decoder`, and a kernel boxed with names
    no rule mentions."""

    @nn.compact
    def __call__(self, x):
        def boxed(name, names):
            return nn.Dense(8, use_bias=False, name=name, kernel_init=nn.with_logical_partitioning(
                nn.initializers.lecun_normal(), names))(x)

        return boxed("readout", (None, "vocab")) + Decoder(name="decoder")(x) + boxed(
            "foreign", ("foreign_a", "foreign_b"))


class BoxedReadout(Objective):
    ema = None

    def fresh_variables(self, key, held):
        return Readouts().init(key, jnp.ones((1, 16)))

    def loss(self, variables, batch, step):
        features = batch["image"].reshape(batch["image"].shape[0], -1)[:, :16].astype(jnp.float32) / 255
        return jnp.sum(Readouts().apply(variables, features) ** 2), Aux({})


# --------------------------------------------------------------------------
# Batch placement and prefetch
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Numerical parity
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# FSDP actually shards
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Checkpointing under sharding
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Gradient accumulation and the EMA clock
# --------------------------------------------------------------------------

def moved(before, after):
    return any(not np.array_equal(a, b) for a, b in zip(before, after, strict=True))


# --------------------------------------------------------------------------
# Resuming a grain loader mid-epoch
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# The whole run, on a real mesh
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# The optimizer parameter groups under sharding
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# Sharding invariants at every fsdp width
# --------------------------------------------------------------------------

