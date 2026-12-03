"""The native release of a trained model (`dew.inference.models.SavedModel`, row 4313): a JEPA encoder, a
control policy and a DreamerV3 agent, objectives with no inference task of their own, export as a release
their run's record states and load back as the model and weights the run trained, where their checkpoints
recorded no declaration and `SavedRun.at` refused them."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from recording import bits
from test_env_runs import student

from dew.checkpoints import Checkpoints
from dew.inference.loading import pipeline
from dew.inference.tasks import SavedRun
from dew.interop.saved_sources import export_run


def stored(directory: Path, *, ema: bool) -> dict:
    """The variables the run in `directory` kept at its last step, as its checkpoints read them."""
    with Checkpoints(str(directory)) as checkpoints:
        return checkpoints.variables(step=None, ema=ema)


def assert_same(one, other) -> None:
    """Two variable trees of one structure, leaf for leaf bit for bit."""
    assert jax.tree.structure(one) == jax.tree.structure(other)
    for left, right in zip(bits(one), bits(other), strict=True):
        np.testing.assert_array_equal(left, right)


def test_a_dreamer_run_exports_its_world_model_and_agent_whole(tmp_path):
    """A DreamerV3 agent's release is its world model with the actor, critic and the returns' percentiles
    its tree holds, rebuilt from the record its run states (the observation widths and action width its
    environment derived are in the model's own record), its settings none: the loaded tree is the run's,
    bit for bit."""
    from dew.inference.models import SavedModel

    student(tmp_path, 2).prepare().train("dreamer")
    directory = tmp_path / "dreamer"
    run = SavedRun.pinned(str(directory))
    loaded = SavedModel.from_saved(run, ema=False)
    assert "returns" in loaded.variables and loaded.settings == type(loaded.settings)()
    assert_same(loaded.variables, stored(directory, ema=False))
    export_run(run, tmp_path / "agent", ema=False)
    again = pipeline(str(tmp_path / "agent"))
    assert isinstance(again, SavedModel) and again.model == loaded.model
    assert_same(again.variables, loaded.variables)
    # Stored in bfloat16, its parameters are, and the returns' percentiles keep the dtype written, as a
    # load of the run's own checkpoint keeps them.
    half = pipeline(str(tmp_path / "agent"), param_dtype="bfloat16")
    direct = SavedModel.from_saved(run, ema=False, param_dtype="bfloat16")
    assert {leaf.dtype for leaf in jax.tree.leaves(half.variables["params"])} == {jnp.dtype(jnp.bfloat16)}
    assert ({leaf.dtype for leaf in jax.tree.leaves(half.variables["returns"])}
            == {leaf.dtype for leaf in jax.tree.leaves(direct.variables["returns"])}
            == {leaf.dtype for leaf in jax.tree.leaves(loaded.variables["returns"])})


