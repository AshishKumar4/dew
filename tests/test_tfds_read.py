"""Prepared TFDS ArrayRecords decoded and batched without dataset preparation.

The twenty constant RGB images come from tools/datasets/tfds_reference.py.
These tests run with the tfds extra, including in the Python 3.14 environment
where TensorFlow is not installed. They require no downloads or preparation.
"""

import itertools
from pathlib import Path

import numpy as np
import pytest
import tensorflow_datasets as tfds

from dew.data import TFDS, Loading, images, presets
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.image_codec import decode_image

FIXTURE = Path(__file__).parent / "fixtures" / "tfds" / "dew_images" / "1.0.0"


@pytest.mark.parametrize("workers", [0, 2])
def test_prepared_records_reach_grain_batches_without_split_overlap(workers):
    train, held = TFDS("dew_images", path=str(FIXTURE), split="all",
                       decoders={"image": tfds.decode.SkipDecoding()}).holdout(records=4)

    def pictures(dataset):
        return dataset.pipe(presets.images, 8, batch=4, rejects=False,
                            caption=images.caption(templates=("a photo of a {}",)))

    data = compile(pictures(train.shuffle(0).repeat()), validation=pictures(held), read="memory",
                   loading=Loading(workers=workers, threads=1, read_buffer=8, worker_buffer=2))
    source = data.train(DataPartition())
    train = list(itertools.islice(source, 4))
    validation = list(data.val(DataPartition()))
    assert data.records == 16
    train_pixels = np.concatenate([row["image"][:, 0, 0, 0] for row in train])
    val_pixels = np.concatenate([row["image"][:, 0, 0, 0] for row in validation])
    np.testing.assert_array_equal(np.sort(train_pixels), np.arange(14, 30))
    np.testing.assert_array_equal(val_pixels, np.arange(10, 14))
    for row in train + validation:
        assert row["image"].dtype == np.uint8
        np.testing.assert_array_equal(row["label"], (row["image"][:, 0, 0, 0] - 10) % 2)
        np.testing.assert_array_equal(
            row["image"], np.broadcast_to(row["image"][:, :1, :1, :1], (4, 8, 8, 3)))


def _offset(raw, feature, delta=0):
    """A decoder's function: the image's pixels moved by `delta`."""
    return (decode_image(raw).astype(np.int32) + delta).astype(np.uint8)


_offset.identity = "offset@1"
offset = tfds.decode.make_decoder()(_offset)


def _inverted(raw, feature):
    """A decoder's function that declares no identity."""
    return (255 - decode_image(raw)).astype(np.uint8)


inverted = tfds.decode.make_decoder()(_inverted)


