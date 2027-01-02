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


@pytest.mark.parametrize(("workers", "how", "rejects"), [
    (0, "indexed", frozenset({1, 4})), (0, "streamed", frozenset()),
    (2, "indexed", frozenset()), (2, "streamed", frozenset({1, 4}))])
def test_a_chain_resumes_across_its_automatic_cache_turned_on_or_off(workers, how, rejects):
    def compiled(cache, workers, passes):
        source = Pipeline(Memory([{"id": np.int32(i)} for i in range(RECORDS)], shard_rows=3))
        step = Counted(rejects=rejects)
        chain = (source.filter_map if rejects else source.map)(step, identity="counted@1")
        return compile(chain.shuffle(0, window=4).repeat(passes).batch(2, drop_remainder=False), read=how,
                       loading=Loading(workers=workers, threads=1, read_buffer=1, cache=cache)).train

    def batches(stream):
        return [batch["id"].tolist() for batch in stream]

    with contextlib.closing(compiled(cache=True, workers=0, passes=1)(DataPartition())) as fill:
        list(fill)
    assert generations()
    with contextlib.closing(compiled(cache=False, workers=workers, passes=2)(DataPartition())) as whole:
        expected = batches(whole)
    for cached in (True, False):
        with contextlib.closing(compiled(cached, workers, 2)(DataPartition())) as stopped:
            assert batches(itertools.islice(stopped, 3)) == expected[:3]
            state = stopped.get_state()
            assert batches(stopped) == expected[3:]
        with contextlib.closing(compiled(not cached, workers, 2)(DataPartition())) as resumed:
            resumed.set_state(state)
            assert batches(resumed) == expected[3:]
