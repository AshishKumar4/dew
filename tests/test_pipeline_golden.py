"""Loader batches and RNG against a frozen reference, with real workers: a TFDS image corpus read as
the recipe it replaced compiled it (the public image steps pinned), two workers over two shares, saved
and resumed (the one case of the frozen references that went red in CI)."""

import gzip
import importlib.util
import itertools
import json
from pathlib import Path

import tensorflow_datasets as tfds

from dew.data import images, presets
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.images import EncodeCaptions
from dew.data.sources.tfds import TFDS

GOLD = Path(__file__).parent / "fixtures/golden/loaders-7ad0d4079.json.gz"
ORACLE = Path(__file__).parents[1] / "tools/measurements/data-pipeline/golden_records.py"


def _oracle():
    """The frozen capture's own digest (`golden_records.digest`), by which Dew's batches are read."""
    spec = importlib.util.spec_from_file_location("golden_records", ORACLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_loader_batches_positions_and_rng_match_the_frozen_reference():
    """A TFDS image corpus, its images held out first, the rest jittered and flipped on the host and
    every caption dropped before a batch reaches the run, read in batches of four shuffled by seed 7."""
    name, workers, shares = "images_tfds", 2, 2
    source = TFDS("dew_images", split="all", path="tests/fixtures/tfds/dew_images/1.0.0",
                  decoders={"image": tfds.decode.SkipDecoding()})
    rest, held = source.holdout(records=4)
    caption = images.caption(templates=("a photo of a {}",))

    def prepared(part, **options):
        return part.pipe(presets.images, 8, batch=4, rejects=False, caption=caption, host=(EncodeCaptions(),),
                         **options)

    train = prepared(rest.shuffle(7).repeat(), augment=(images.Flip(), images.ColorJitter()))
    validation = prepared(held)
    with gzip.open(GOLD, "rt") as frozen:
        expected = json.load(frozen)["cases"][name][f"workers={workers},shares={shares}"]
    loaded = compile(train, validation=validation, read="memory", seed=7,
                     loading=Loading(workers=workers, threads=1, read_buffer=4, worker_buffer=1))
    assert loaded.records == expected["records"]
    assert loaded.held_out == expected["held_out"]
    for share in range(shares):
        partition = DataPartition(share, shares)
        reader = loaded.train(partition)
        try:
            first = [_oracle().digest(row) for row in itertools.islice(reader, 4)]
            state = reader.get_state()
            rest = [_oracle().digest(row) for row in itertools.islice(reader, 4)]
        finally:
            reader.close()
        assert first == expected["shares"][share]["first"]
        assert rest == expected["shares"][share]["after_save"]
        resumed = loaded.train(partition)
        try:
            resumed.set_state(state)
            assert [_oracle().digest(row) for row in itertools.islice(resumed, 4)] == rest
        finally:
            resumed.close()
        if loaded.val is not None:
            held = loaded.val(partition)
            try:
                observed = [_oracle().digest(row) for row in itertools.islice(held, 100)]
                assert next(held, None) is None
            finally:
                held.close()
            assert observed == expected["shares"][share]["validation"]
