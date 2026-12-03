"""Each preset prepares its kind of record for a model, and a run trains and validates on it."""

import json

import numpy as np
import optax
import pytest
from recording import RecordingTracker

from dew import Trainer
from dew.data import Files, Loading, Memory, presets
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.nn.backbones import CausalTransformer
from dew.objectives.lm import LMObjective


def trained(objective, train, held, **scoring) -> RecordingTracker:
    """Three steps of `train`, validating on `held` after each, as a run logs them."""
    tracker = RecordingTracker()
    Trainer(objective, optax.adam(1e-3), key=0, tracker=tracker).fit(
        train, validation=held, steps=3, log_every=1, eval_every=1, **scoring)
    return tracker


def finite(tracker: RecordingTracker, name: str) -> list[float]:
    values = [scalars[name] for _, scalars in tracker.scalars if name in scalars]
    assert values and all(np.isfinite(values)), (name, tracker.scalars)
    return values


def first_batch(dataset):
    stream = compile(dataset, loading=Loading(workers=0, threads=1, read_buffer=2)).train(DataPartition())
    try:
        return next(stream)
    finally:
        stream.close()


def test_lm_lays_one_document_a_row_padded_where_its_segments_are_one():
    """`segments=1` lays each document, or each piece of one longer than a row, in a row of its own, the
    rest of the row padding (segment 0): a padded run's rows through the one preset, whether it packs
    first-fit or by concatenation (data.md's `lm` row; row 9059: a concatenating pack refused it);
    `pack=None`, which lays no document of its own, is refused it."""
    documents = [{"text": "dew trains jax models " * (1 + index % 4)} for index in range(16)]
    for pack in ("first-fit", "concat"):
        batch = next(iter(Memory(documents).pipe(presets.lm, "byte", seq_len=32, batch=8, pack=pack,
                                                 segments=1)))
        segments = np.asarray(batch["text_coordinates"].segments)
        assert segments.max() == 1 and (segments == 0).any(), pack
        assert all(set(row[row > 0]) == {1} for row in segments), pack
    with pytest.raises(ValueError):
        Memory(documents).pipe(presets.lm, "byte", seq_len=32, batch=8, pack=None, segments=1)


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_run_logs_its_corpus_counts_under_its_name_and_in_one_unit(tmp_path, read):
    """The landing page's run: passages of tiny Shakespeare, some held out, packed into rows. Its
    data metrics name the corpus by its file, never by its identity, and count in one unit each,
    as integers: the rows it delivered, and its drops by reason."""
    passages = [{"text": f"{index}: " + "to be, or not to be, that is the question. " * 6}
                for index in range(48)]
    corpus = tmp_path / "tiny-shakespeare.jsonl"
    corpus.write_text("".join(json.dumps(passage) + "\n" for passage in passages))
    train, held = Files(str(corpus)).read(read).holdout(0.1)
    model = CausalTransformer(vocab_size=256, emb_features=32, num_layers=1, num_heads=2, mlp_features=64,
                              max_seq_len=64)
    logged = trained(LMObjective(model, seq_len=32), train.pipe(presets.lm, "byte", seq_len=32, batch=8),
                     held.pipe(presets.lm, "byte", seq_len=32, batch=8))
    data = {name: value for _, scalars in logged.scalars for name, value in scalars.items()
            if name.startswith("data/")}
    assert {name.split("/")[2] for name in data} == {"tiny-shakespeare"}
    counts = [value for name, value in data.items() if name.startswith(("data/rows/", "data/rejected/"))]
    assert all(isinstance(count, int) for count in counts)
    assert data["data/rows/tiny-shakespeare"] >= 3 * 8


