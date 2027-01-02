"""Elastic reads (`Pipeline.elastic`): a per-share order read so a run resumes on any reader count.

A filtered, drawn stream is read per share, so its position holds only on the shares that saved it.
Read elastically, every reader reads the order one reader reads and keeps its share of each batch,
so its rows are one reader's and its position, the same on every reader, resumes on any count. The
pool's own resume is tests/test_multiprocess.py's
(`test_a_pool_position_resumes_on_another_process_count`)."""

import contextlib
import dataclasses
import functools
import itertools
import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from data_support import WideDraw

from dew import _position
from dew.batch import VALID_ROWS
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loader, Loading, Ramp
from dew.data.pipeline import Pipeline, Rejected
from dew.data.ramp import ramped
from dew.data.sources import Files, Memory

READ = Loading(workers=0, threads=4, read_buffer=4)
BATCH = 8
RAMP = Ramp(start=4, increment=4, samples=16)


def odd(row) -> bool:
    return bool(int(row["id"]) % 2)


def unthird(row) -> bool:
    """Keeps a record whose id three does not divide: some of every share's, at two or four shares,
    where a share of every other record read per share would keep none and read on forever."""
    return bool(int(row["id"]) % 3)


@dataclasses.dataclass(frozen=True)
class Squared:
    """The record's id squared beside it."""

    def __call__(self, row):
        return {**row, "squared": np.int64(row["id"]) ** 2}


@dataclasses.dataclass(frozen=True)
class Keeping:
    """Keeps a record whose `field`'s first value is `value`, or, not `alike`, is any other."""

    field: str
    value: int
    alike: bool = True

    def __call__(self, row):
        return (int(np.asarray(row[self.field]).flat[0]) == self.value) == self.alike


@dataclasses.dataclass(frozen=True)
class Pieces:
    """A record as `count` pieces, each its id and its place among them."""

    count: int

    def __call__(self, row):
        return [{"id": row["id"], "piece": np.int64(piece)} for piece in range(self.count)]


@dataclasses.dataclass(frozen=True)
class OddOnly:
    """A record whose id is odd, or its rejection (`Pipeline.filter_map`)."""

    def __call__(self, row):
        return row if odd(row) else Rejected("even")


def numbered(records: int, step: int = 1) -> Pipeline:
    return Pipeline(Memory(tuple({"id": np.int64(step * index)} for index in range(records))))


def endless(records: int, step: int = 1) -> Pipeline:
    return numbered(records, step).shuffle(5).repeat()


def drawn() -> Pipeline:
    """A shuffled stream whose filter and draw make it a per-share order, then a map of each row."""
    return endless(96).filter(unthird).random_map(WideDraw()).map(Squared()).batch(BATCH)


def expanded_then_drawn() -> Pipeline:
    return endless(24).flat_map(Pieces(3)).random_map(WideDraw()).batch(BATCH)


def files(root: Path, records: int, shards: int = 1) -> Pipeline:
    """Consecutive ids in JSON-lines shards of `records` each."""
    urls = [root / f"ids-{shard}.jsonl" for shard in range(shards)]
    for shard, url in enumerate(urls):
        url.write_text("".join(json.dumps({"id": shard * records + at}) + "\n" for at in range(records)))
    return Pipeline(Files(tuple(map(str, urls)), format="jsonl"))


def rows(batch) -> list[tuple[int, ...]]:
    """A batch's rows, each field a step here makes."""
    return list(zip(*(np.asarray(batch[name]).tolist() for name in ("id", "piece", "draw", "squared")
                      if name in batch), strict=True))


def loaded(chain: Pipeline, read: str | None = "indexed", workers: int = 0,
           ramp: Ramp | None = None) -> Loader:
    loader = compile(chain, read=read, loading=dataclasses.replace(READ, workers=workers), seed=3)
    return loader if ramp is None else ramped(loader, ramp)


def opener(chain: Pipeline, read: str | None = "indexed", ramp: Ramp | None = None):
    """Opens reader `index` of `count` over `chain`, compiled once for each count of loading workers."""
    compiled = functools.cache(lambda workers: loaded(chain, read, workers, ramp))
    return lambda index=0, count=1, workers=0: compiled(workers).train(DataPartition(index, count))


@dataclasses.dataclass(frozen=True)
class Order:
    """A chain, and each way a read of it is saved after `stop` steps and resumed: `(readers, loading
    workers)` of the reads that save it and of those that resume it."""

    chain: Callable[[Path], Pipeline]
    moves: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    read: str = "indexed"
    steps: int = 5
    stop: int = 3
    ramp: Ramp | None = None


ORDERS = {
    "filtered, drawn and mapped": Order(lambda _: drawn(), (
        ((2, 0), (1, 0)), ((2, 0), (4, 0)), ((4, 0), (2, 0)), ((2, 3), (4, 2)), ((1, 2), (2, 0)))),
    "a map that rejects": Order(lambda _: endless(96).filter_map(OddOnly()).map(Squared()).batch(BATCH), (
        ((4, 0), (2, 0)),), steps=6),
    "expanded": Order(lambda _: endless(24).flat_map(Pieces(3)).filter(Keeping("piece", 1, alike=False))
                      .batch(BATCH), (((2, 0), (2, 2)), ((2, 2), (2, 0)))),
    # A draw is keyed by its row's place among the rows the expansion made (Grain's `random_map`), never by
    # its input, however workers spread the inputs.
    "expanded, then drawn": Order(lambda _: expanded_then_drawn(), (((1, 2), (2, 0)),)),
    "ramped": Order(lambda _: drawn(), (((1, 0), (2, 0)), ((2, 0), (4, 0)), ((4, 0), (2, 0))), steps=7,
                    ramp=RAMP),
    # Loading workers each read the whole stream and keep their groups of a batch's count of records.
    "streamed shards": Order(lambda root: files(root, 32, 3).repeat().filter(odd).batch(BATCH), (
        ((2, 2), (1, 3)), ((1, 3), (2, 0))), "streamed"),
    # One file, which a stream subdivides into as many shards as its readers' workers ask for, past a pass.
    "one streamed file": Order(lambda root: files(root, 40).repeat().filter(odd).batch(BATCH), (
        ((1, 2), (1, 0)), ((1, 2), (1, 3)), ((2, 0), (1, 2))), "streamed", steps=6, stop=2),
    # Batches that end inside a group of rows its filter thinned.
    "a stream's thinned groups": Order(lambda root: files(root, 60).repeat().filter(unthird).batch(4), (
        ((1, 0), (1, 0)), ((1, 2), (1, 2))), "streamed", steps=4, stop=1),
    # Saved inside the group [4, 5, 6, 7], handed on as the markers of 5 and 7, rejected, then 4 and 6.
    "a stream's group led by its rejections": Order(
        lambda root: files(root, 32).filter(lambda row: int(row["id"]) not in (0, 5, 7), identity="no-0-5-7")
        .batch(4), (((1, 2), (1, 0)), ((1, 0), (1, 2)), ((1, 2), (1, 3))), "streamed", steps=4, stop=1)}
"""Every kind of order an elastic read reads: by index, as a stream and under a batch ramp."""


@pytest.mark.parametrize("name", ORDERS)
def test_an_elastic_reads_rows_are_one_readers_and_its_position_resumes_on_any_count(name, tmp_path):
    """Each reader's batch is every count-th row of the batch one reader of the chain without `.elastic()`
    reads there (with it, under a batch ramp), in any count of loading workers. Every reader saves one
    position, which restored, and saved again before a row is read, resumes readers of another count, in
    another count of workers, on the rows after it."""
    order = ORDERS[name]
    chain = order.chain(tmp_path)
    # A ramp cuts a global record order alone, which this chain's read is only where it is elastic.
    single = chain if order.ramp is None else chain.elastic()
    with contextlib.closing(opener(single, order.read, order.ramp)()) as alone:
        whole = [rows(batch) for batch in itertools.islice(alone, order.steps)]
    assert len(whole) == order.steps
    if order.ramp is not None:
        assert [len(step) for step in whole[:3]] == [4] * 3 and len(whole[-1]) == BATCH
    elastic = opener(chain.elastic(), order.read, order.ramp)

    def read_on(count: int, workers: int, steps: range, state: bytes | None = None) -> bytes:
        with contextlib.ExitStack() as opened:
            shares = [opened.enter_context(contextlib.closing(elastic(index, count, workers)))
                      for index in range(count)]
            if state is not None:
                with contextlib.closing(elastic(0, count, workers)) as again:
                    again.set_state(state)
                    state = again.get_state()
                for share in shares:
                    share.set_state(state)
            for step in steps:
                assert [rows(next(share)) for share in shares] == [
                    whole[step][index::count] for index in range(count)]
            saved, = {share.get_state() for share in shares}
        return saved

    for (saving, saved_in), (resuming, resumed_in) in order.moves:
        state = read_on(saving, saved_in, range(order.stop))
        if order.read == "indexed" and not saved_in:
            assert _position.translates(state) and _position.decode(state) is None
        read_on(resuming, resumed_in, range(order.stop, order.steps), state)


@pytest.mark.parametrize(("ramp", "records"), [(None, 22), (RAMP, 60)], ids=["fixed", "ramped"])
def test_a_finite_elastic_read_ends_on_every_reader_at_once_its_last_batch_filled(ramp, records):
    """A read of one pass whose last batch holds fewer rows than the batch, under a batch ramp or none: each
    step's shares, interleaved, are one reader's step, its real records and the marks of its fill
    (`VALID_ROWS`) place by place, and every reader, one whose share of the last batch holds no real row
    among them, ends after it (row 4811: such a ramp was refused)."""
    def finite(count: int):
        chain = numbered(count).repeat(1).filter(odd).batch(BATCH, drop_remainder=False)
        return opener(chain.elastic(), ramp=ramp)

    opened, single = finite(records), finite(2)

    def places(index: int, count: int) -> list[list[int | None]]:
        with contextlib.closing(opened(index, count)) as stream:
            return [[int(row) if real else None for row, real in zip(
                batch["id"], np.asarray(batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool))), strict=True)]
                    for batch in stream]

    whole = places(0, 1)
    assert [row for step in whole for row in step if row is not None] == list(range(1, records, 2))
    assert len(whole[-1]) == BATCH and None in whole[-1]
    for count in (2, 4):
        shares = [places(index, count) for index in range(count)]
        assert shares == [[step[index::count] for step in whole] for index in range(count)]
        if ramp is not None:
            with contextlib.closing(single(0, count)) as unread:
                assert _position.ramped(unread.get_state()) is not None


# --- one read's position handed to another ----------------------------------------------
