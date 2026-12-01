"""What a checkpoint's save writes of the arrays a run's devices hold: an array its replicas each hold
whole, written by one of them below `REPLICA_SLICE_BYTES` a replica; and a key of any implementation,
whose stored data a restore types as the key it was (row 3512); and a state the save refuses only where
its numbers are not finite, never for an optimizer's control values."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import dataset
from jax.sharding import NamedSharding, PartitionSpec
from test_trainer import PoisonedThird, local_trainer, make_trainer

from dew.checkpoints import REPLICA_SLICE_BYTES, Checkpoints, Ranking
from dew.telemetry.compiles import Compiles
from dew.training import DiLoCo, MeshSpec, TrainerAdvanced


@pytest.mark.mesh
def test_a_small_replicated_array_is_saved_whole_by_one_replica(tmp_path):
    """An array every device holds whole, smaller than `REPLICA_SLICE_BYTES` a replica, is written by
    one replica, so its save compiles no program: Orbax's standard handler cuts every replicated array
    across its replicas however small, a slice program each (on eight CPU devices an rCM UNet's first
    save took 11.7 s against 3.6 s with slices of at least 1 MiB). The same save of the array cut over
    the devices, which holds no replica to slice, compiles what any save does first."""
    mesh = jax.make_mesh((jax.device_count(),), ("data",))
    values = np.arange(jax.device_count() * 37, dtype=np.float32).reshape(jax.device_count(), 37)
    assert values.nbytes < REPLICA_SLICE_BYTES
    cut = jax.device_put(values, NamedSharding(mesh, PartitionSpec("data")))
    replicated = jax.device_put(values, NamedSharding(mesh, PartitionSpec()))
    with Checkpoints(str(tmp_path)) as checkpoints:
        checkpoints.save(1, {"weights": cut})
        checkpoints.wait()
        with Compiles(None) as heard:
            checkpoints.save(2, {"weights": replicated})
            checkpoints.wait()
        restored, _ = checkpoints.restore({"weights": replicated}, step=2)
    assert [program.name for program in heard.programs if program.kind == "compiled"] == []
    np.testing.assert_array_equal(np.asarray(restored["weights"]), values)


@pytest.mark.parametrize("impl", ["threefry2x32", "rbg"])
def test_a_key_restores_as_the_key_of_its_own_implementation(tmp_path, impl):
    """A key's stored data restores as a key of the implementation it was saved in (rbg's four words,
    threefry's two), from a template that states it only by its dtype, as a resumed run's is: the
    step records each key's implementation, which the handler Dew saves with keeps no store of."""
    key = jax.random.key(3, impl=impl)
    with Checkpoints(str(tmp_path)) as checkpoints:
        checkpoints.save(1, {"key": key})
        checkpoints.wait()
        restored, _ = checkpoints.restore({"key": jax.ShapeDtypeStruct(key.shape, key.dtype)}, step=1)
    assert restored["key"].dtype == key.dtype
    np.testing.assert_array_equal(np.asarray(jax.random.key_data(restored["key"])),
                                  np.asarray(jax.random.key_data(key)))


@pytest.mark.parametrize("scaled", [False, True], ids=["unscaled", "scaled"])
def test_an_optimizer_given_an_infinite_bound_trains_and_saves(tmp_path, scaled):
    """An optimizer handed a hyperparameter of infinity, a clip's bound injected beside its state
    (`optax.inject_hyperparams`), trains finite values and saves them: the bound is a control value no step's
    gradient writes, which neither a step's acceptance under a loss scale nor a save's refusal reads as a
    non-finite state (the base review of 2026-11-15: such a run crashed at its first save, and under a loss
    scale every step was rejected)."""
    unbounded = optax.chain(optax.inject_hyperparams(optax.clip)(max_delta=math.inf), optax.sgd(0.1))
    state = make_trainer(tmp_path, optimizer=unbounded, advanced=TrainerAdvanced(dynamic_scale=scaled)).fit(
        dataset(), steps=3, log_every=100, checkpoint_every=1)
    assert int(state.updates) == 3
    assert Checkpoints(str(tmp_path / "run")).latest == 3


def test_an_optimizer_injecting_an_infinite_bound_inside_another_injection_trains_and_saves(tmp_path):
    """A clip's bound of infinity injected inside an injected rate's chain (`optax.inject_hyperparams` of a
    factory whose chain injects its own) is a control value at any depth: the run trains, its updates
    counted, and saves. It was read as a state that is not finite, and its first save refused it."""
    def chained(learning_rate):
        return optax.chain(optax.inject_hyperparams(optax.clip_by_global_norm)(max_norm=math.inf),
                           optax.sgd(learning_rate))

    nested = optax.inject_hyperparams(chained)(learning_rate=0.1)
    state = make_trainer(tmp_path, optimizer=nested).fit(dataset(), steps=3, log_every=100,
                                                         checkpoint_every=1)
    assert int(state.updates) == 3
    assert Checkpoints(str(tmp_path / "run")).latest == 3


@pytest.mark.parametrize("tier", ["persistent", "local",
                                  pytest.param("diloco", marks=pytest.mark.mesh(devices=2))])
def test_a_run_that_meets_a_non_finite_state_keeps_its_good_checkpoints(tmp_path, tier):
    """A save that meets a state holding a non-finite value writes nothing and rotates nothing out, on either
    tier: the run stops there, and the checkpoint a resume finds is the last finite one, its parameters
    finite (row 6699). A run with no loss scale whose third batch is not finite, checkpointed every step
    and keeping two (`persistent`), saved its non-finite parameters at steps 3 and 4 and rotated its good
    checkpoints out; one that writes a local copy every second step and a persistent one every tenth
    (`local`) wrote its step-4 local copy unchecked, and a resume restored it (train 901's review, F1); a
    DiLoCo run's replicas' inner copies, which its next meeting averages into the outer model, saved
    unchecked between meetings (`diloco`, train 904's review, F3)."""
    def trainer():
        if tier == "diloco":
            # Two replicas meeting every fourth step: the third batch poisons their inner copies mid-period.
            return make_trainer(tmp_path, keep=2, mesh=MeshSpec(diloco=2).build(jax.devices()[:2]),
                                advanced=TrainerAdvanced(diloco=DiLoCo(every=4, rate=0.7, momentum=0.9)))
        return make_trainer(tmp_path, keep=2) if tier == "persistent" else local_trainer(tmp_path)

    with pytest.raises(RuntimeError):
        trainer().fit(dataset(PoisonedThird), steps=5, log_every=100,
                      checkpoint_every=10 if tier == "local" else 1)
    resumed = trainer()
    assert resumed.checkpoints.latest == 2
    restored, *_ = resumed.checkpoints.restore(resumed.initial_state())
    assert all(np.all(np.isfinite(np.asarray(leaf))) for leaf in jax.tree.leaves(restored.variables))
    # A direct save of a non-finite state, on either tier, is refused at the writer before anything is
    # written or rotated: the latest step stays the finite one (row 9021: it wrote, and a local save
    # deleted the finite step it replaced).
    poisoned = jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan), restored.variables)
    with pytest.raises(RuntimeError):
        resumed.checkpoints.save(3, dataclasses.replace(restored, variables=poisoned), None)
    if tier == "local":
        with pytest.raises(RuntimeError):
            resumed.checkpoints.save_local(3, dataclasses.replace(restored, variables=poisoned), None)
    # A ranked weights-only save (a best's) whose optimizer state, which it does not write, holds a
    # non-finite value is refused alike: the writer checks the state whole before it selects the model it
    # writes (`_Laid.held`), as training.md's checkpoints and resume state.
    moments = jax.tree.map(lambda leaf: jnp.full_like(leaf, jnp.nan)
                           if jnp.issubdtype(leaf.dtype, jnp.inexact) else leaf,
                           optax.adam(0.1).init(restored.variables))
    with pytest.raises(RuntimeError):
        resumed.checkpoints.save(3, dataclasses.replace(restored, opt_state=moments), None, weights_only=True,
                                 ranking=Ranking("train/loss", 0.0, weights_only=True))
    resumed.checkpoints.wait()
    assert resumed.checkpoints.latest == 2
