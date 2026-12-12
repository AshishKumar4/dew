"""A published packing plan reproduces memory packing and stays indexable."""


import contextlib

import numpy as np
import pytest

from dew.data.cache import Cache
from dew.data.compile import publish, validation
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
    import grain
    from grain.experimental import BestFitPackIterDataset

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
    import grain
    from grain.experimental import BestFitPackIterDataset

    from dew.data.packing import packed_documents
    from dew.data.pipeline import Pack

    # The third document fits either bin; with two aligned token fields the second is fuller,
    # whereas counting only one token field would choose the first bin's auxiliary entries.
    docs = [{k: np.full(n, ident, np.int32) for k, n in (("text", t), ("role", t), ("extra", e))}
            for ident, (t, e) in enumerate(((2, 6), (5, 1), (2, 0)), start=1)]
    parent = grain.MapDataset.source(docs).to_iter_dataset()
    pack = Pack(8, ("text", "role"), bins=2, policy="best-fit", along=(("extra", 6),))
    grain_windows = BestFitPackIterDataset(parent, length_struct={"text": 8, "role": 8, "extra": 6},
                                           num_packing_bins=2, shuffle_bins=False, meta_features=("role",))
    with contextlib.closing(iter(grain_windows)) as reference, contextlib.closing(
            iter(packed_documents(parent, pack))) as restored:
        next(reference)
        restored.set_state(reference.get_state())
        expected, actual = next(reference), next(restored)
        np.testing.assert_array_equal(actual["text"], [2, 2, 2, 2, 2, 3, 3, 0])
        for key in expected:
            np.testing.assert_array_equal(actual[key], expected[key])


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


