"""Automatic caching: a chain's leading deterministic maps read back from what an earlier run made."""

import contextlib
import itertools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

from dew.data import Loading, Memory
from dew.data.cache import automatic_root
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline, Rejected

RECORDS = 8
READS = ["memory", "indexed"]


@dataclass
class Counted:
    """A costly map which can reject records and observes whether replay ran it."""

    rejects: frozenset[int] = frozenset()
    costly: bool = True
    calls: list[int] = field(default_factory=list, compare=False, repr=False)

    def __call__(self, row):
        self.calls.append(int(row["id"]))
        if int(row["id"]) in self.rejects:
            return Rejected("odd")
        return {**row, "value": np.int32(int(row["id"]) + 10)}


def generations():
    return list(Path(automatic_root(Loading())).rglob("CURRENT"))


@pytest.mark.parametrize("rejects", [frozenset({1, 4}), frozenset()], ids=["rejecting", "keeping"])
@pytest.mark.parametrize("how", ["indexed", "streamed"])
@pytest.mark.parametrize("workers", [0, 2])
def test_a_chain_resumes_across_its_automatic_cache_turned_on_or_off(workers, how, rejects):
    def compiled(cache, workers, passes):
        source = Pipeline(Memory([{"id": np.int32(i)} for i in range(RECORDS)], shard_rows=3))
        step = Counted(rejects=rejects)
        chain = (source.filter_map if rejects else source.map)(step, identity="counted@1")
        return compile(chain.shuffle(0, window=4).repeat(passes).batch(2, drop_remainder=False), read=how,
                       loading=Loading(workers=workers, threads=1, read_buffer=1, cache=cache)).train

    def batches(stream):
        return [batch["id"].tolist() for batch in stream]

    with contextlib.closing(compiled(True, 0, 1)(DataPartition())) as fill:
        list(fill)
    assert generations()
    for cached in (True, False):
        # Both directions retain their own uninterrupted reference and a fresh, oppositely configured restore.
        opened = compiled(cached, workers, 2)
        with contextlib.closing(opened(DataPartition())) as whole:
            expected = batches(whole)
        with contextlib.closing(opened(DataPartition())) as stopped:
            assert batches(itertools.islice(stopped, 3)) == expected[:3]
            state = stopped.get_state()
        with contextlib.closing(compiled(not cached, workers, 2)(DataPartition())) as resumed:
            resumed.set_state(state)
            assert batches(resumed) == expected[3:]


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
        with contextlib.closing(loader.train(DataPartition())) as stream:
            return sorted(int(image[0, 0, 0]) for batch in stream for image in batch["image"])

    drawn(10)
    assert pixels() == [10] * RECORDS and generations()
    calls = len(step.calls)
    drawn(200)
    assert pixels() == [200] * RECORDS
    assert len(step.calls) == calls, "the costly map before the decode is read back"
