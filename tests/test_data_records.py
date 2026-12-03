"""A chain's record (`dew.data.records`): what a run's record holds for its data. A chain read back
from its record compiles to the same plan; one no record carries whole is `Unrecorded`, with the
reason."""

from dataclasses import dataclass

import grain.python as grain
import numpy as np
import pytest

from dew.data import Memory, presets
from dew.data.compile import held
from dew.data.dataset import DataPartition


def _documents(start: int = 0) -> Memory:
    return Memory([{"text": "word " * (2 + index)} for index in range(start, start + 8)])


@dataclass(frozen=True)
class Tagged(grain.MapTransform):
    """A step of the caller's, a Grain transform at module level, which a record names."""

    offset: int
    identity = "tagged@1"

    def map(self, row):
        return {**row, "text": row["text"] + " tag" * self.offset}


def test_held_reads_a_dataset_in_its_own_batch_or_the_one_given():
    """A validation dataset read once: in its own batches, in the batches given where it states
    none, and refused where it states none and none is given."""
    documents = _documents().pipe(presets.lm, "byte", seq_len=8, batch=2)
    assert {len(np.asarray(batch["text"])) for batch in held(documents)(DataPartition())} == {2}
    unbatched = _documents().map(Tagged(1))
    with pytest.raises(ValueError):
        held(unbatched)
    # Eight documents in batches of three: three batches of three rows each.
    sizes = [len(batch["text"]) for batch in held(unbatched, batch=3)(DataPartition())]
    assert sizes == [3, 3, 3]


@dataclass(frozen=True)
class Drawn(grain.RandomMapTransform):
    """A random step: each record's draw, from the seed the read gives it."""

    identity = "drawn@1"

    def random_map(self, row, rng):
        return {**row, "draw": np.int64(rng.integers(0, 2**31))}


def test_fitted_reads_training_and_validation_with_the_runs_data_seed():
    """A chain with a random step, fitted for a run under two data seeds: the training draws and
    the validation draws each follow the seed, and the same seed draws the same."""
    from dew.data.compile import fitted
    from dew.data.pipeline import ObjectiveData

    def draws(seed):
        chain = _documents().map(Tagged(1)).random_map(Drawn()).batch(2).workers(0)
        loader, held = fitted(chain, chain, objective=ObjectiveData(), seed=seed)
        reader = loader.train(DataPartition())
        try:
            trained = [np.asarray(next(reader)["draw"]).tolist() for _ in range(2)]
        finally:
            reader.close()
        assert held is not None
        return trained, [np.asarray(batch["draw"]).tolist() for batch in held["val"](DataPartition())]

    assert draws(1) == draws(1)
    first, second = draws(1), draws(2)
    assert first[0] != second[0] and first[1] != second[1]
