"""Training and validation splits agree on packed shapes; a native pass keeps its shape across a resume."""

import contextlib

import numpy as np
import pytest

from dew.batch import VALID_ROWS
from dew.data import Memory
from dew.data.compile import fitted
from dew.data.dataset import Closeable, DataPartition
from dew.data.pipeline import ObjectiveData, Pipeline, mix


def split(length: int, windows: int, documents: int) -> Pipeline:
    return Pipeline(Memory(tuple({"text": np.arange(length // documents, dtype=np.int32)}
                                 for _ in range(windows * documents)))).pack(length)


@pytest.mark.parametrize("mixed_lengths", [False, True])
def test_packed_validation_splits_read_in_one_shape_and_one_bound(mixed_lengths):
    """Known splits of one length share a bound, not the bound of a longer or already-packed split."""
    if mixed_lengths:
        shapes = [(9, 3, 2), (9, 3, 3), (36, 2, 12)]
        bounds = {9: 3, 36: 12}
    else:
        shapes = [(9, 1, 1), (9, 3, 2), (9, 7, 3), (9, 4, 4), (9, 5, 1)]
        bounds = {9: 4}
    splits = {str(i): split(*shape) for i, shape in enumerate(shapes)}
    expected = {str(i): (length, bounds[length]) for i, (length, _, _) in enumerate(shapes)}
    if not mixed_lengths:
        held = Memory(tuple({"text": np.arange(9, dtype=np.int32),
                             "text_segment_ids": np.asarray([1, 1, 2, 2, 3, 3, 4, 4, 0], np.int32),
                             "text_positions": np.asarray([0, 1, 0, 1, 0, 1, 0, 1, 0], np.int32)}
                            for _ in range(4))).named("ready")
        packed = Memory(tuple({"text": np.arange(8, dtype=np.int32)} for _ in range(4))).named("packed")
        splits["ready"], expected["ready"] = mix([packed.pack(9), held]), (9, 9)
    _, readers = fitted(split(9, 16, 1).batch(4), splits, objective=ObjectiveData(), steps=2)
    assert readers is not None
    for partition in (DataPartition(), DataPartition(row_multiple=2)):
        fields = set()
        for name, reader in readers.items():
            opened = reader(partition)
            with contextlib.closing(opened) if isinstance(opened, Closeable) else contextlib.nullcontext():
                length, bound = expected[name]
                seen = set()
                for batch in opened:
                    seen.add((batch["text"].shape, batch["text_coordinates"].max_segments))
                    if name != "ready":
                        fields.add(frozenset({*batch, VALID_ROWS}))
                assert seen == {((4, length), bound)}
        assert len(fields) == 1
