"""A mapping saved in place of a train state checkpoints, resumes and is retained as a train state is."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from placement_parity import assert_same_leaf

from dew.checkpoints import Checkpoints


def tree(seed: int = 0):
    """A simulation-shaped state: nested arrays of several dtypes and a typed key."""
    values = np.random.default_rng(seed)
    return {"state": {"v": jnp.asarray(values.normal(size=(4, 6)), jnp.float32),
                      "count": jnp.asarray(values.integers(0, 9, size=(6,)), jnp.int32),
                      "spikes": (jnp.asarray(values.random((6,)) > .5), jnp.zeros((2,), jnp.bfloat16))},
            "key": jax.random.key(seed)}


def same(left, right):
    """Two trees alike leaf by leaf to the bit, a key's implementation its dtype (`assert_same_leaf`)."""
    assert jax.tree.structure(left) == jax.tree.structure(right)
    for one, other in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        assert_same_leaf(one, other)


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


def test_two_keys_of_one_data_and_two_implementations_are_told_apart():
    """The exact-leaf check (`assert_same_leaf`) reads a typed PRNG key's implementation apart from its words:
    two keys of one key data, one `rbg` and one `unsafe_rbg`, which a check of their data alone took for
    one (row 12999), are refused; and the same key is taken."""
    data = jax.random.key_data(jax.random.key(0, impl="rbg"))
    rbg, unsafe = (jax.random.wrap_key_data(data, impl=impl) for impl in ("rbg", "unsafe_rbg"))
    assert_same_leaf(rbg, jax.random.wrap_key_data(data, impl="rbg"))
    with pytest.raises(AssertionError):
        assert_same_leaf(rbg, unsafe)
    # Equal values in other words are told apart: a zero's sign (row 13061: compared by value, they passed).
    with pytest.raises(AssertionError):
        assert_same_leaf(jnp.zeros((2,)), -jnp.zeros((2,)))
