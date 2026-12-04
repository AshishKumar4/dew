"""`Supervised` trains any Flax model on a loss over its outputs, and a run
names it, its loss and its metrics in a record that builds it again;
`RunConfig.override` changes one field of a run by its dotted path, read as that field's type reads it."""


import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import dataset
from flax import linen as nn

from dew.inputs import Field, InputSpec
from dew.objectives.supervised import Supervised
from dew.training import Trainer

INPUTS = InputSpec(Field("x", (3,)))


def squared(outputs, batch):
    """Each target entry's squared error."""
    return (outputs - batch["y"]) ** 2


def batch(rows=8, seed=0):
    x = np.random.default_rng(seed).normal(size=(rows, 3)).astype(np.float32)
    return {"x": x, "y": 2 * x[:, :2], "label": (x[:, 0] > 0).astype(np.int32)}


class Normed(nn.Module):
    """A layer over a BatchNorm that normalizes by the batch it reads."""

    @nn.compact
    def __call__(self, x):
        return nn.Dense(2)(nn.BatchNorm(use_running_average=False, momentum=0.5)(x.astype(jnp.float32)))


def test_a_run_restores_its_parameters_in_the_dtype_asked_or_refuses_one_this_process_cannot_hold(tmp_path):
    """A run's variables restore in an explicit `param_dtype`: float64 under x64 holds float64, and where
    x64 is off, which would hold it in float32 unseen, the restore is refused rather than narrowed (the
    train review of trains 741-746: `Checkpoints.materialized` canonicalized an asked float64 to float32);
    a stored dtype with no `param_dtype` asked restores as this process holds it."""
    from dew.checkpoints import Checkpoints

    checkpoints = Checkpoints(str(tmp_path / "run"))
    Trainer(Supervised(Normed(), squared, inputs=INPUTS), optax.adam(0.05), key=jax.random.key(0),
            checkpoints=checkpoints).fit(dataset(), steps=1, log_every=1, checkpoint_every=1)
    checkpoints.wait()
    with pytest.raises(ValueError):
        Checkpoints(str(tmp_path / "run")).variables(param_dtype="float64")
    with jax.enable_x64(new_val=True):
        wide = Checkpoints(str(tmp_path / "run")).variables(param_dtype="float64")
    assert {leaf.dtype for leaf in jax.tree.leaves(wide["params"])} == {np.dtype(np.float64)}
    held = Checkpoints(str(tmp_path / "run")).variables()
    assert {leaf.dtype for leaf in jax.tree.leaves(held["params"])} == {np.dtype(np.float32)}

