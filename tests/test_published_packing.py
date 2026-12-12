"""A published packing plan reproduces memory packing and stays indexable."""


import contextlib
import json

import grain.python as grain
import numpy as np
import pytest
from grain.experimental import BestFitPackIterDataset

from dew.data.cache import Cache
from dew.batch import EXAMPLES_CONSUMED
from dew.data.compile import compile, publish, validation
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline
from dew.data.sources.memory import Memory
from dew.data.text import Chunks, Tokenize

READ = Loading(workers=0, threads=1, read_buffer=0, worker_buffer=1)


SIZES_BEST_FIT = (3, 7, 6, 2, 4, 5, 7, 1, 5, 6, 7, 2, 3, 8, 1, 4)
"""Documents a best-fit pack places, each its own letter."""


def windows(chain, read) -> list[tuple[list[int], list[int], list[int]]]:
    """One pass of `chain` read as `read` says, in order (a validation read's): each window's tokens,
    segments and positions."""
    reader = validation(chain, batch=1, read=read, loading=READ)(DataPartition())
    try:
        return [(np.asarray(batch["text"])[0].tolist(), batch["text_coordinates"].segments[0].tolist(),
                 batch["text_coordinates"].positions[0].tolist()) for batch in reader]
    finally:
        reader.close()


@pytest.mark.parametrize("bins, segments, sizes", [
    (3, None, SIZES_BEST_FIT), (2, 2, SIZES_BEST_FIT), (4, 3, SIZES_BEST_FIT),
    # Empty documents fill a window's documents to its cap, which grain still gives an empty one.
    (2, 2, (0, 0, 0, 3, 3, 3, 3))])
def test_a_published_best_fit_pack_reads_the_windows_grains_best_fit_packer_packs(tmp_path, bins, segments,
                                                                                  sizes):
    """A best-fit pack of whole documents is published (row 9053: refused before) with the plan grain's
    best-fit packer places them by (`placement.BestFit`): read back by index, it is window for window, in
    order, the tokens, segments and positions grain's `BestFitPackIterDataset` packs from them with its bins
    emitted in order, less the windows that hold no target, as a memory read of the pack is. A chunk step
    written after the generation, which drops an empty document the plan places, reads as written: the chain
    chunked after the cache packs as the chain chunked before the publication."""
    # Each document its own letter; tokenized, the documents' lengths are certified (`Tokenize`), as a
    # published plan needs.
    texts = tuple(chr(ord("a") + index) * size for index, size in enumerate(sizes))
    prefix = Pipeline(Memory(tuple({"text": text} for text in texts))).map(Tokenize())
    packed = prefix.pack(9, bins=bins, segments=segments, policy="best-fit")
    generation = publish(packed, Cache(str(tmp_path / "cache"), spool_bytes=4 * 1024**2,
                                       shard_bytes=256 * 1024), read="indexed", loading=READ)

    reference = BestFitPackIterDataset(
        grain.MapDataset.source([{"text": np.frombuffer(text.encode(), np.uint8).astype(np.int32)}
                                 for text in texts]).to_iter_dataset(), length_struct={"text": 9},
        num_packing_bins=bins, shuffle_bins=False, max_sequences_per_bin=segments)
    # The windows that hold a target, a token after another of its document (`_dew_valid_targets`).
    grains = [(window["text"].tolist(), window["text_segment_ids"].tolist(),
               window["text_positions"].tolist()) for window in reference
              if np.any((window["text_segment_ids"][1:] == window["text_segment_ids"][:-1])
                        & (window["text_segment_ids"][1:] != 0))]
    published = windows(prefix.cache(generation).pack(9, bins=bins, segments=segments, policy="best-fit"),
                        "indexed")
    assert published == grains
    # Planned unpublished too, by index and in memory, by the one placement (row 10737).
    assert windows(packed, "memory") == grains and windows(packed, "indexed") == grains
    chunked = prefix.flat_map(Chunks(9)).pack(9, bins=bins, segments=segments, policy="best-fit")
    assert windows(prefix.cache(generation).flat_map(Chunks(9)).pack(
        9, bins=bins, segments=segments, policy="best-fit"), "indexed") == windows(chunked, "memory")


def test_a_best_fit_stream_resumes_grains_multi_field_bin_assignment():
    from dew import _position
    from dew.data.dataset import Checkpointable
    from dew.data.packing import packed_documents
    from dew.data.pipeline import Pack
    from dew.data.plan import PlanChanged

    # The last document fits all three bins. Scoring one, two or four token fields prefers
    # the first, second or third bin respectively. Only text and role were declared.
    docs = [{k: np.full(n, ident, np.int32) for k, n in (("text", t), ("role", t), ("extra", e))}
            for ident, (t, e) in enumerate(((2, 8), (4, 5), (6, 0), (1, 0)), start=1)]
    parent = grain.MapDataset.source(docs).to_iter_dataset()
    pack = Pack(7, ("text", "role"), bins=3, policy="best-fit", along=(("extra", 8),))
    grain_windows = BestFitPackIterDataset(parent, length_struct={"text": 7, "role": 7, "extra": 8},
                                           num_packing_bins=3, shuffle_bins=False, meta_features=("role",))
    with contextlib.closing(iter(grain_windows)) as reference, contextlib.closing(
            iter(packed_documents(parent, pack))) as restored:
        next(reference)
        restored.set_state(reference.get_state())
        expected, actual = next(reference), next(restored)
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])

    chain = Memory(docs).pack(7, fields=pack.fields, bins=3, policy="best-fit", along=pack.along).repeat(1)
    loader = compile(chain.batch(1), read="streamed", count_passes=True, steps=3, loading=READ)
    with contextlib.closing(loader.train(DataPartition())) as counted:
        assert isinstance(counted, Checkpointable)
        batches = [(b["text"][0].tolist(), int(np.sum(b[EXAMPLES_CONSUMED]))) for b in counted]
        previous = json.loads(counted.get_state())
        del previous[_position.PLAN]["rules"]["best_fit"]
        with pytest.raises(PlanChanged) as changed:
            counted.set_state(json.dumps(previous).encode())
        assert "rules.best_fit" in changed.value.differs
    assert batches == [([1, 1, 0, 0, 0, 0, 0], 1), ([2, 2, 2, 2, 4, 0, 0], 2), ([3, 3, 3, 3, 3, 3, 0], 1)]


@pytest.mark.parametrize("segments", [2, None])
def test_a_chunk_step_after_a_first_fit_generation_holding_an_empty_document_reads_as_written(tmp_path,
                                                                                             segments):
    """A first-fit generation of documents of 3, 0 and 3 characters, published with its plan, read through a
    chunk step written after it: the chunk step drops the empty document the plan places, so the chain reads
    as written, the windows the same chain chunked without the cache packs (row 10736: the plan stood in, its
    first window the first document and the empty one, where the chain packs both documents in one)."""
    prefix = Pipeline(Memory(tuple({"text": text} for text in ("aaa", "", "ccc")))).map(Tokenize())
    generation = publish(prefix.pack(9, bins=1, segments=segments), Cache(str(tmp_path / "cache")),
                         read="indexed", loading=READ)
    chunked = prefix.flat_map(Chunks(9)).pack(9, bins=1, segments=segments)
    assert windows(prefix.cache(generation).flat_map(Chunks(9)).pack(9, bins=1, segments=segments),
                   "indexed") == windows(chunked, "memory")


