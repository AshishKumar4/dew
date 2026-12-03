"""Automatic caching: a chain's leading deterministic maps read back from what an earlier run made."""

import itertools
from dataclasses import dataclass, field
from pathlib import Path

import grain.python as grain
import numpy as np
import pytest

from dew.data import Loading, Memory, mix
from dew.data.cache import automatic_root
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline, Rejected
from dew.data.sources.grain import from_grain

RECORDS = 8
READS = ["memory", "indexed"]


@dataclass
class Counted:
    """A fixed map that counts its calls, rejecting the records `rejects` names and changing what it
    makes on each call where `volatile`, as a live fetch may; one that costs more to run than to read
    back where `costly` (`dew.data.pipeline.Costly`), as a decode does."""

    volatile: bool = False
    rejects: frozenset[int] = frozenset()
    costly: bool = True
    calls: list[int] = field(default_factory=list, compare=False, repr=False)

    def __call__(self, row):
        self.calls.append(int(row["id"]))
        if int(row["id"]) in self.rejects:
            return Rejected("odd")
        made = len(self.calls) if self.volatile else int(row["id"]) + 10
        return {**row, "value": np.int32(made)}


@dataclass
class Tokens:
    """A fixed map to a document of token ids under "text", as a learned tokenizer's, costly to run."""

    costly: bool = True

    def __call__(self, row):
        return {"text": np.arange(int(row["id"]), int(row["id"]) + 3 + int(row["id"]) % 4, dtype=np.int32)}


def records(offset: int = 0) -> Memory:
    return Memory([{"id": np.int32(offset + index)} for index in range(RECORDS)])


def sharded() -> Memory:
    """The records in shards of three, which a stream reads one after another."""
    return Memory([{"id": np.int32(index)} for index in range(RECORDS)], shard_rows=3)


def mapped(step: Counted, source: Memory | None = None) -> Pipeline:
    """`step` over `source` as a chain's leading map, its records shuffled after it: globally, or in a
    window where it rejects some, as a read by index shuffles no order a step can drop from."""
    pipeline = Pipeline(records() if source is None else source)
    if step.rejects:
        return pipeline.filter_map(step, identity="counted@1").shuffle(0, window=4)
    return pipeline.map(step, identity="counted@1").shuffle(0)


def read(chain: Pipeline, how: str, *, cache: bool = True, passes: int = 1) -> list[tuple[int, int]]:
    """`passes` whole passes of `chain`, batched by two, as `(id, value)` pairs in the order read."""
    loader = compile(chain.repeat(passes).batch(2, drop_remainder=False), read=how,
                     loading=Loading(workers=0, threads=1, read_buffer=1, cache=cache))
    stream = loader.train(DataPartition())
    try:
        return [(int(row), int(value)) for batch in stream
                for row, value in zip(batch["id"], batch["value"], strict=True)]
    finally:
        stream.close()


def generations(root: str | None = None) -> list[Path]:
    """The generations published under the automatic root."""
    named = Path(automatic_root(Loading()) if root is None else root)
    return sorted(named.rglob("CURRENT")) if named.exists() else []


@pytest.mark.parametrize("rejects", [frozenset({1, 4}), frozenset()], ids=["rejecting", "keeping"])
@pytest.mark.parametrize("how", ["indexed", "streamed"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("saved_with", [True, False], ids=["saved-cached", "saved-uncached"])
def test_a_chain_resumes_across_its_automatic_cache_turned_on_or_off(saved_with, workers, how, rejects):
    """A read by index or a stream of a leading map, one that rejects or keeps every record, saves a
    position with its automatic cache that a run without it resumes, and the reverse, in the reading
    process or its loading workers: each reads what the run nobody stopped reads (rows 803, 4217)."""
    def windowed(step: Counted) -> Pipeline:
        stored = Pipeline(sharded())
        verb = stored.filter_map if rejects else stored.map
        return verb(step, identity="counted@1").shuffle(0, window=4)

    def loader(cache: bool):
        chain = windowed(Counted(rejects=rejects)).repeat(2).batch(2, drop_remainder=False)
        loading = Loading(workers=workers, threads=1, read_buffer=1, cache=cache)
        return compile(chain, read=how, loading=loading)

    def ids(stream) -> list[list[int]]:
        return [[int(row) for row in batch["id"]] for batch in stream]

    read(windowed(Counted(rejects=rejects)), how)
    assert generations()
    whole = loader(saved_with).train(DataPartition())
    try:
        expected = ids(whole)
    finally:
        whole.close()
    stopped = loader(saved_with).train(DataPartition())
    try:
        assert ids(itertools.islice(stopped, 3)) == expected[:3]
        state = stopped.get_state()
    finally:
        stopped.close()
    resumed = loader(not saved_with).train(DataPartition())
    try:
        resumed.set_state(state)
        assert ids(resumed) == expected[3:]
    finally:
        resumed.close()


@dataclass(frozen=True)
class Kept:
    """The records whose id is no multiple of three."""

    def __call__(self, row) -> bool:
        return int(row["id"]) % 3 != 0


LAYOUTS = {
    "windows": lambda: Pipeline(records()).map(Tokens(), identity="tokens@1").windows(4),
    "mixture": lambda: mix([Pipeline(records(offset)).map(Counted(), identity=f"counted-{offset}@1")
                            .filter(Kept(), identity="kept@1") for offset in (0, 100)]),
}


def unnamed():
    """A Grain dataset given no name, whose content no cache can key."""
    return from_grain(grain.MapDataset.source([{"id": np.int32(index)} for index in range(RECORDS)]))


@pytest.mark.parametrize("how", READS)
def test_an_image_a_record_names_by_path_is_read_past_the_automatic_cache(tmp_path, how):
    """An image a record names by path is read from storage its content does not key
    (`dew.data.pipeline.External`): the automatic cache's prefix stops before its decode, so a PNG
    replaced at the same path reads anew, as with no cache, while the costly map before it is still
    read back."""
    import cv2

    from dew.data import images

    paths = [tmp_path / f"{index}.png" for index in range(RECORDS)]

    def drawn(shade: int) -> None:
        for path in paths:
            cv2.imwrite(str(path), np.full((4, 4, 3), shade, np.uint8))

    rows = Memory([{"id": np.int32(index), "image": {"bytes": None, "path": str(path)}}
                   for index, path in enumerate(paths)])
    step = Counted()
    chain = Pipeline(rows).map(step, identity="counted@1").map(images.DecodeImage("image", rejects=False))

    def pixels() -> list[int]:
        loader = compile(chain.repeat(1).batch(2, drop_remainder=False), read=how,
                         loading=Loading(workers=0, threads=1, read_buffer=1))
        stream = loader.train(DataPartition())
        try:
            return sorted(int(image[0, 0, 0]) for batch in stream for image in batch["image"])
        finally:
            stream.close()

    drawn(10)
    assert pixels() == [10] * RECORDS and generations()
    calls = len(step.calls)
    drawn(200)
    assert pixels() == [200] * RECORDS
    assert len(step.calls) == calls, "the costly map before the decode is read back"


@dataclass(frozen=True)
class Plain:
    """A dataclass of no module of Dew's, which the artifact codec has no schema for."""

    name: str = "plain"


