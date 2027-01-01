"""A mapping saved in place of a train state checkpoints, resumes and is retained as a train state is."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P
from placement_parity import assert_same_leaf

from dew.checkpoints import Checkpoints, Keep, Ranking


def tree(seed: int = 0):
    """A simulation-shaped state: nested arrays of several dtypes and a typed key."""
    values = np.random.default_rng(seed)
    return {"state": {"v": jnp.asarray(values.normal(size=(4, 6)), jnp.float32),
                      "count": jnp.asarray(values.integers(0, 9, size=(6,)), jnp.int32),
                      "spikes": (jnp.asarray(values.random((6,)) > .5), jnp.zeros((2,), jnp.bfloat16))},
            "key": jax.random.key(seed)}


def template(of, sharding=None):
    """`of`'s shapes and dtypes, placed on `sharding` or on the first device."""
    where = sharding or jax.sharding.make_single_device_sharding(jax.devices()[0])
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), of)


def same(left, right):
    """Two trees alike leaf by leaf to the bit, a key's implementation its dtype (`assert_same_leaf`)."""
    assert jax.tree.structure(left) == jax.tree.structure(right)
    jax.tree.map(assert_same_leaf, left, right)


@jax.jit
def advance(state):
    key, noise = jax.random.split(state["key"])
    inner = state["state"]
    v = .9 * inner["v"] + jax.random.normal(noise, inner["v"].shape)
    spikes = v[-1] > 0
    return {"state": {"v": v, "count": inner["count"] + spikes, "spikes": (spikes, inner["spikes"][1] + 1)},
            "key": key}


def test_a_tree_restores_bit_for_bit_with_its_control(tmp_path):
    checkpoints = Checkpoints(str(tmp_path))
    written = tree()
    checkpoints.save(3, written, control={"dt": .1, "trials": None})
    checkpoints.wait()
    reread = Checkpoints(str(tmp_path))
    assert reread.latest == 3
    assert reread.control(3) == {"dt": .1, "trials": None}
    assert [checkpoint.kind for checkpoint in reread.kept()] == ["tree"]
    same(reread.restore(template(written))[0], written)


def test_an_interrupted_run_resumes_to_the_uninterrupted_state(tmp_path):
    whole = tree()
    for _ in range(10):
        whole = advance(whole)

    checkpoints = Checkpoints(str(tmp_path))
    state = tree()
    for step in range(1, 7):
        state = advance(state)
        if step % 3 == 0:
            checkpoints.save(step, state)
    state = advance(state)  # the run is interrupted after this unsaved step
    checkpoints.wait()

    resumed = Checkpoints(str(tmp_path))
    start = resumed.latest
    assert start == 6
    state, _ = resumed.restore(template(tree()))
    for _ in range(start, 10):
        state = advance(state)
    same(state, whole)


def test_keep_retains_latest_periodic_and_best_tree_steps(tmp_path):
    checkpoints = Checkpoints(str(tmp_path), keep=Keep(latest=2, every=4))
    for step in range(1, 10):
        loss = abs(step - 3) + 1.
        checkpoints.save(step, {"x": jnp.full((3,), step)}, metrics={"loss": loss},
                         ranking=Ranking("loss", loss))
        assert not checkpoints.would_keep(Ranking("loss", loss))
        checkpoints.wait()
    assert [checkpoint.step for checkpoint in checkpoints.kept()] == [3, 4, 8, 9]
    # Step seven was still a candidate when nine was submitted. Late
    # evaluation can rank the surviving saves only.
    checkpoints.scored(9, {"quality": 0.75})
    assert checkpoints.kept()[-1].metrics["quality"] == 0.75
    assert checkpoints.best == 3
    np.testing.assert_array_equal(checkpoints.restore(step="best")[0]["x"], np.full((3,), 3))


@pytest.mark.mesh
def test_a_sharded_tree_restores_onto_another_mesh(tmp_path):
    devices = np.asarray(jax.devices()[:8])
    written_on = jax.make_mesh((8,), ("x",), devices=devices.tolist())
    sharded = NamedSharding(written_on, P(None, "x"))
    written = {"v": jax.device_put(jnp.arange(32., dtype=jnp.float32).reshape(4, 8), sharded),
               "w": jax.device_put(jnp.arange(32, dtype=jnp.int32).reshape(4, 8), sharded)}
    checkpoints = Checkpoints(str(tmp_path))
    checkpoints.save(2, written)
    checkpoints.wait()

    read_on = jax.make_mesh((4, 2), ("a", "b"), devices=devices[::-1].tolist())
    target = NamedSharding(read_on, P("a", "b"))
    restored, _ = Checkpoints(str(tmp_path)).restore(template(written, target))
    for name in written:
        assert restored[name].sharding == target
        np.testing.assert_array_equal(np.asarray(restored[name]), np.asarray(written[name]))


def test_a_reader_beside_the_run_lists_each_step_as_it_commits(tmp_path):
    """A process that reads a run another saves into, as an evaluation worker does, lists the
    committed steps at each call: a step saved after the reader first looked is listed, a save in
    flight (Orbax's temporary directory) is not, and listing writes nothing to the store."""
    writer = Checkpoints(str(tmp_path))
    writer.save(1, {"x": jnp.full((3,), 1)})
    writer.wait()
    reader = Checkpoints(str(tmp_path))
    assert reader.committed() == [1]
    writer.save(2, {"x": jnp.full((3,), 2)})
    writer.wait()
    (tmp_path / "3.orbax-checkpoint-tmp-1730000000").mkdir()
    before = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*"))
    assert reader.committed() == [1, 2]
    assert sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*")) == before
    np.testing.assert_array_equal(reader.restore(step=2)[0]["x"], np.full((3,), 2))
