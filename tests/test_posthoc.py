"""Post-hoc EMA: the Algorithm 3 solve, power-function averages kept by the
solver, their snapshots, and averages reconstructed from them."""

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import Regression, dataset

from dew.checkpoints import Checkpoints, Keep, Ranking
from dew.optim import power_profiles
from dew.training import Layout, Trainer, TrainerAdvanced

# Outputs of NVlabs/edm2 training/phema.py (std_to_exp, power_function_beta,
# solve_posthoc_coefficients) on the same inputs, float64.


def test_a_snapshot_kept_for_its_model_reads_its_model_and_its_profiles(tmp_path):
    """A step its retention keeps for its model, a profiled run's past the latest under
    `Keep(weights_only=True)`, reads as its model to the model's readers and as its profiles to the
    post-hoc EMA's, neither read refused for the payload the other keeps."""
    keep = Keep(latest=1, every=4, weights_only=True)
    trainer = Trainer(Regression(), power_profiles(optax.sgd(0.1), (0.05, 0.10)), key=jax.random.key(0),
                      advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)),
                      checkpoints=Checkpoints(str(tmp_path / "run"), keep=keep))
    trainer.fit(dataset(), steps=8, log_every=8, checkpoint_every=4)
    trainer.checkpoints.wait()
    checkpoints = Checkpoints(str(tmp_path / "run"), keep=keep)
    assert {entry.step: entry.kind for entry in checkpoints.kept()} == {4: "weights", 8: "state"}
    assert set(checkpoints.stored(4)) == {"step", "microstep", "updates", "variables", "ema"}
    assert jax.tree.leaves(checkpoints.variables(step=4))
    assert len(checkpoints.restore_profiles(4)) == 2


def test_an_interrupted_snapshot_restores_the_previous_step_and_is_never_reconstructed(tmp_path, monkeypatch):
    directory = str(tmp_path / 'run')
    trainer = Trainer(Regression(), power_profiles(optax.sgd(0.1), (0.05, 0.10)), key=jax.random.key(0))
    state = trainer.fit(dataset(), steps=2, log_every=2)
    checkpoints = Checkpoints(directory, keep=1)
    checkpoints.save(2, state, None, ranking=Ranking('train/loss', 0.2))
    checkpoints.wait()

    interrupted = Checkpoints(directory, keep=1)

    import orbax.checkpoint as ocp

    handler = ocp.PyTreeCheckpointHandler()

    def fail_before_commit(directory):
        raise OSError('interrupted before commit')

    monkeypatch.setattr(handler, 'finalize', fail_before_commit)
    interrupted._manager = ocp.CheckpointManager(
        directory, options=ocp.CheckpointManagerOptions(enable_async_checkpointing=True),
        item_handlers=dict.fromkeys(("model", "profiles", "resume", "default"), handler))
    interrupted.save(4, state.replace(step=jnp.int32(4)), None, ranking=Ranking('train/loss', 0.1))
    with pytest.raises(OSError):
        interrupted.wait()
    # The one write failed before its atomic commit. A fresh process must
    # not select that step for resume, best weights, or reconstruction.
    assert interrupted.latest == interrupted.best == 2
    fresh = Checkpoints(directory, keep=1)
    assert fresh.latest == fresh.best == 2
    assert fresh.profile_steps() == [2]
    template = jax.tree.map(
        lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=leaf.sharding), state
    )
    restored, _ = fresh.restore(template)
    def bits(leaf):
        if isinstance(leaf, jax.Array) and jax.dtypes.issubdtype(leaf.dtype, jax.dtypes.prng_key):
            leaf = jax.random.key_data(leaf)
        return np.asarray(leaf)

    for held, expected in zip(jax.tree.leaves(restored), jax.tree.leaves(state), strict=True):
        np.testing.assert_array_equal(bits(held), bits(expected))

    fresh.save(6, state.replace(step=jnp.int32(6)), None, ranking=Ranking('train/loss', 0.05))
    fresh.wait()
    assert fresh.latest == fresh.best == 6
    assert fresh.profile_steps() == [2, 6]
    assert fresh._open().all_steps() == [2, 6]
