"""A mapping saved in place of a train state checkpoints, resumes and is retained as a train state is."""

import jax.numpy as jnp
import numpy as np

from dew.checkpoints import Checkpoints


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
