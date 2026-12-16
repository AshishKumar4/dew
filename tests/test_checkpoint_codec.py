"""The codec a run's checkpoints store their arrays in (`dew.checkpoints.CODEC`): blosc's byte shuffle under
zstd, a standard zarr codec, and a run saved under Orbax's zstd alone reading as it was written."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from affine_run import BATCH, Counting, Regression
from orbax.checkpoint._src.serialization.types import ZstdCompression

from dew.checkpoints import Checkpoints
from dew.data.dataset import Loader
from dew.training import Trainer


class Weighted(Regression):
    """The affine regression beside a frozen base of two mebibytes of normal values, which the frozen store
    keeps, as a LoRA run's base."""

    def fresh_variables(self, key, held):
        base = jax.random.normal(jax.random.key(1), (512, 1024), jnp.float32)
        return {**super().fresh_variables(key, held), "base": {"w": base}}


class Zstd(Checkpoints):
    """Checkpoints storing their arrays as Dew stored them before byte shuffling: zstd over the values."""

    codec = ZstdCompression()


def held(directory: Path) -> int:
    """The bytes of every file under `directory`."""
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def same(read, expected) -> None:
    for mine, theirs in zip(jax.tree.leaves(read), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def test_a_run_stores_its_arrays_byte_shuffled_and_resumes_one_saved_under_zstd_as_it_was_written(tmp_path):
    """Two runs of a regression beside a frozen base: one stored as Dew stored its arrays before (zstd), one
    under the default codec, whose frozen store takes fewer bytes for the same values, each step read back
    bit for bit; and a default checkpointer resumes the run saved under zstd, reading its steps as written
    and saving the next under its own codec, which reads back bit for bit too."""
    def run(checkpoints, steps):
        trainer = Trainer(Weighted(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
        return trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=steps,
                           checkpoint_every=1)

    old, new = tmp_path / "zstd", tmp_path / "blosc"
    under_zstd = run(Zstd(str(old)), 2)
    under_blosc = run(Checkpoints(str(new)), 2)
    assert held(new / "frozen") < held(old / "frozen")
    same(Checkpoints(str(new)).restore(None, 2)[0]["variables"], under_blosc.variables)
    resumed = Checkpoints(str(old))
    same(resumed.restore(None, 2)[0]["variables"], under_zstd.variables)
    continued = run(resumed, 3)
    same(Checkpoints(str(old)).restore(None, 3)[0]["variables"], continued.variables)
