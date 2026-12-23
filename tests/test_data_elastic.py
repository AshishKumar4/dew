"""Elastic reads (`Pipeline.elastic`): a per-share order read so a run resumes on any reader count.

A filtered, drawn stream is read per share, so its position holds only on the shares that saved it.
Read elastically, every reader reads the order one reader reads and keeps its share of each batch,
so its rows are one reader's and its position, the same on every reader, resumes on any count. The
pool's own resume is tests/test_multiprocess.py's
(`test_an_elastic_filtered_stream_resumes_on_another_process_count`)."""

import base64
import contextlib
import dataclasses
import functools
import itertools
import json
import multiprocessing
from collections.abc import Callable, Iterator
from concurrent import futures
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from data_support import Fetched, WideDraw, listed
from resumed_support import positioned
from saved_positions_support import SAVED

from dew import _position
from dew.batch import VALID_ROWS
from dew.data import mix
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loader, Loading, Ramp
from dew.data.handoff import draws_after_expansion
from dew.data.pipeline import Pipeline, Rejected
from dew.data.plan import PlanChanged
from dew.data.ramp import ramped
from dew.data.sources import Files, Memory
from dew.data.text import Chunks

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
class Counting:
    """The record as it is, its id noted in `calls`."""

    calls: ClassVar[list[int]] = []

    def __call__(self, row):
        Counting.calls.append(int(row["id"]))
        return row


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


def test_loading_workers_that_expand_each_input_draw_as_the_process_that_expands_them_all():
    """A chain that expands and then draws, read by one reader without `.elastic()`, draws alike in no loading
    workers and in workers that run the expansion over each input (row 5715)."""
    opened, read = opener(expanded_then_drawn()), []
    for workers in (0, 2):
        with contextlib.closing(opened(workers=workers)) as stream:
            read.append([rows(batch) for batch in itertools.islice(stream, 3)])
    assert read[0] == read[1] and len({row[-1] for step in read[0] for row in step}) > 1


def test_an_elastic_readers_maps_after_its_last_filter_run_on_its_own_rows_alone():
    """The map written after the read's last filter runs on a reader's own rows alone, not on the
    other readers' rows: half the rows of a batch on each of two."""
    chain = endless(64).filter(odd).map(Counting()).batch(BATCH).elastic()
    with contextlib.closing(opener(chain)(0, 2)) as first:
        Counting.calls.clear()
        ids = np.asarray(next(first)["id"]).tolist()
        assert sorted(Counting.calls) == sorted(ids) and len(ids) == BATCH // 2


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


@dataclasses.dataclass(frozen=True)
class FetchedOther(Fetched):
    """A live fetch written as another kind of step: a check that keeps a record, the pieces it lists, or a
    record at a drawn offset."""

    kind: str = "filter"

    def __call__(self, row, rng=None):
        return {"filter": True, "flat_map": [row], "random_map": row}[self.kind]


@pytest.mark.parametrize("kind", ["map", "filter", "flat_map", "random_map"])
def test_an_elastic_read_of_a_volatile_source_over_several_shares_is_refused(kind):
    """Every elastic share reads its order's whole prefix on its own, so a source a fetch reads
    differently each time (`Volatile`) would order the shares apart: over two shares it is refused
    before any reads, and over one it reads (row 1914), whichever kind of step the fetch is written
    as (row 4120)."""
    fetched = getattr(endless(32), kind)(Fetched() if kind == "map" else FetchedOther(kind=kind))
    opened = opener(fetched.filter(odd).batch(BATCH).elastic())
    with pytest.raises(ValueError):
        opened(0, 2)
    with contextlib.closing(opened()) as alone:
        assert len(listed(alone, 2)) == 2


def test_an_elastic_stream_of_a_volatile_source_reads_in_no_loading_workers_alone(tmp_path):
    """Each loading worker reads an elastic stream whole and keeps its groups by their place in it, so a
    volatile source would move one worker's groups against another's: in loading workers, its loading's or
    the read's own `.workers(1)`, it is refused before any reads; without them, a read's own `.workers(0)`
    under a loading that has some included, it reads (row 1896)."""
    source = files(tmp_path, 32).repeat().map(Fetched())

    def opened(source: Pipeline, workers: int):
        chain = source.filter(odd).batch(BATCH).elastic().read("streamed")
        return opener(chain, read=None)(workers=workers)

    for refused, workers in ((source, 2), (source.workers(1), 0)):
        with pytest.raises(ValueError):
            opened(refused, workers)
    for read, workers in ((source, 0), (source.workers(0), 2)):
        with contextlib.closing(opened(read, workers)) as stream:
            assert len(listed(stream, 2)) == 2


def test_an_elastic_streams_chunk_counts_hold_each_row_it_handed_on(tmp_path):
    """The chunks a record counts are every chunk of the rows handed on, by the batch: an elastic stream's
    counts, chunked after the stream or within each shard, are an ordinary read's, a batch ending inside a
    document's chunks included (documents of one, three, five and three, the first's dropped), and shards
    chunked in loading workers or in none carry theirs, two of each document; before a resume, once restored
    and after its next batch (row 1896)."""
    def written(name: str, lengths) -> str:
        (tmp_path / name).write_text("".join(json.dumps({"text": list(range(100 * at, 100 * at + length))})
                                             + "\n" for at, length in enumerate(lengths)))
        return str(tmp_path / name)

    def counted(chain: Pipeline, workers: int = 0) -> list[float]:
        data, found, state = loaded(chain.batch(4), "streamed", workers), [], None
        for _ in range(2):
            with positioned(data.train, state=state) as stream:
                if state is not None:
                    found.append(data.statistics()["data/chunks_per_record/docs"])
                next(stream)
                found.append(data.statistics()["data/chunks_per_record/docs"])
                state = stream.get_state()
        return found

    uneven = Pipeline(Files(written("uneven", (2, 6, 10, 6)), format="jsonl"), name="docs")
    uneven = uneven.flat_map(Chunks(2))
    for chunked in (uneven, uneven.interleave(1)):
        kept = chunked.filter(lambda row: int(row["text"][0]) >= 100, identity="no-first")
        assert counted(kept.elastic()) == counted(kept)
    even = Pipeline(Files(tuple(written(name, [4] * 8) for name in ("a", "b")), format="jsonl"), name="docs")
    for workers in (0, 2):
        assert counted(even.flat_map(Chunks(2)).interleave(2).repeat().elastic(), workers) == [2.0] * 3


def test_a_draw_in_one_member_after_another_members_expansion_records_no_draw_rule():
    """A mixture whose one member expands its records and whose other draws holds no draw after an
    expansion (train 792's F11), which the plan records as a rule where one does (`expanded_draws`): no
    record is drawn after it was expanded; a member expanding then drawing, or the mixture drawing after a
    member expanded, holds one."""
    expanding, drawing = numbered(24).flat_map(Pieces(3)), numbered(24).random_map(WideDraw()).repeat()
    assert not draws_after_expansion(mix([expanding.repeat(), drawing]))[1]
    assert draws_after_expansion(mix([expanding.random_map(WideDraw()).repeat(), drawing]))[1]
    assert draws_after_expansion(mix([expanding.repeat(), drawing]).random_map(WideDraw()))[1]


class Inline(futures.Executor):
    """Grain's prefetch thread pool, which runs each read as the prefetch submits it, so the reads
    it asks for ahead are made before the read that asked returns. The pool is where reads leave the
    reading thread: with its threads, what a prefetch holds ahead is seen only by waiting for reads
    that should not come, and Grain names no other place to count them. A read asked for is counted
    as made, so the count is the prefetch's reads in flight and buffered together."""

    def __init__(self, max_workers: int, *, thread_name_prefix: str = ""):
        super().__init__()

    def submit(self, fn, /, *args, **kwargs):
        done = futures.Future()
        try:
            done.set_result(fn(*args, **kwargs))
        except BaseException as error:
            done.set_exception(error)
        return done


class CountedImages:
    """Sixty-four 64 KiB images by index, each read of one counted."""

    def __init__(self):
        self.reads = 0

    def __len__(self) -> int:
        return 64

    def __getitem__(self, index):
        self.reads += 1
        return {"image": np.full((128, 128, 4), index, np.uint8)}


def test_automatic_loading_reads_an_elastic_read_ahead_by_the_groups_it_reads(monkeypatch):
    """An elastic read by index reads its inputs in groups of a batch's count, so automatic loading
    sizes its read-ahead in groups: eight 64 KiB images make a 512 KiB group, and 2 MiB holds four
    of them ahead, where sized by the record it would hold sixteen, 8 MiB. Counted at the source
    from the reader's open through its first batch, Grain's prefetch filling its four places, handing
    one on and filling it again, the read reads four whole groups, 32 images, more than one that
    holds nothing ahead; the reads both make at open, a scan of every image, cancel out."""
    # Grain's prefetch reads the pool's class from `concurrent.futures` as it builds the pool.
    monkeypatch.setattr(futures, "ThreadPoolExecutor", Inline)

    def first_batch_reads(loading: Loading) -> int:
        images = CountedImages()
        chain = Pipeline(Memory(images)).shuffle(1).repeat().filter(Keeping("image", -1, alike=False))
        data = compile(chain.batch(BATCH).elastic(), read="indexed", loading=loading, seed=0)
        with contextlib.closing(data.train(DataPartition(0, 2))) as stream:
            opened = images.reads
            next(stream)
            return images.reads - opened

    automatic = first_batch_reads(Loading(workers="auto", ram_budget_mb=2, threads=2))
    assert automatic - first_batch_reads(Loading(workers=0, threads=0)) == 4 * BATCH


Read = tuple[Pipeline, int, int, int, str]
"""A read whose first batch `starved` asks for: its chain, its reader and their count, its loading workers and
how it reads."""


def _first_batches(reads: tuple[Read, ...], outcomes) -> None:
    for chain, index, count, workers, read in reads:
        with contextlib.closing(opener(chain, read)(index, count, workers)) as stream:
            try:
                next(stream)
                refused = False
            except ValueError:
                refused = True
        outcomes.send(refused)


def starved(*reads: Read) -> Iterator[bool]:
    """Whether each of `reads` is refused its first batch, its share's every record rejected, all read in one
    spawned process that is killed where one reads on past its deadline."""
    spawned = multiprocessing.get_context("spawn")
    received, outcomes = spawned.Pipe(duplex=False)
    process = spawned.Process(target=_first_batches, args=(reads, outcomes))
    process.start()
    outcomes.close()
    try:
        for read in reads:
            assert received.poll(60), f"the reader read on with every record of its share rejected: {read}"
            yield received.recv()
        process.join()
    finally:
        process.kill()
        process.join()


def test_a_read_whose_filter_rejects_its_every_record_is_refused_and_one_it_need_not_reads():
    """A reader whose share's every record is rejected over two whole passes is refused, where it read on
    forever: a share cut to even ids before a filter of odd ones, in the reading process or in loading
    workers, and an elastic read whose filter rejects the whole corpus, the bound carried to the process that
    drops the workers' markers. Rejections past two passes refuse a read only where each pass is the same
    records: an expansion whose sixth piece is its first kept; a filter of a draw made before the repeat,
    which Grain's repeat draws again each pass, keeping only the third pass's; and a window shuffle across
    passes that puts five rejections ahead of its kept record. Each reads its kept record, as the elastic read
    of the first chain does."""
    starving = endless(96).filter(odd).batch(BATCH)
    even = endless(24, step=2).filter(odd).batch(BATCH)
    refused = ((starving, 0, 2, 0, "indexed"), (even, 0, 2, 2, "indexed"),
               (even.elastic(), 0, 2, 0, "indexed"), (even.elastic(), 0, 2, 2, "indexed"))

    def first(chain: Pipeline, count: int, name: str) -> list[int]:
        with contextlib.closing(opener(chain.batch(1))()) as stream:
            return [int(np.asarray(batch[name])[0]) for batch in itertools.islice(stream, count)]

    redrawn = numbered(1).random_map(WideDraw()).repeat()
    third = first(redrawn, 3, "draw")[2]
    two = numbered(2).repeat()
    seed = next(seed for seed in range(200) if first(two.shuffle(seed, window=100), 40, "id").index(1) >= 5)
    kept = {("piece", 5): numbered(1).repeat().flat_map(Pieces(6)), ("draw", third): redrawn,
            ("id", 1): two.shuffle(seed, window=100)}
    reading = [chain.filter(Keeping(*wanted)).batch(1) for wanted, chain in kept.items()]
    found = list(starved(*refused, (starving.elastic(), 0, 2, 0, "indexed"),
                         *((chain, 0, 1, 0, "indexed") for chain in reading)))
    assert found == [True] * len(refused) + [False] * 4
    for (name, value), chain in zip(kept, reading, strict=True):
        with contextlib.closing(opener(chain)()) as stream:
            assert int(np.asarray(next(stream)[name])[0]) == value
    with contextlib.closing(opener(starving.elastic())(0, 2)) as stream:
        ids = np.asarray(next(stream)["id"])
    assert len(ids) == BATCH // 2 and all(ids % 2)


# --- one read's position handed to another ----------------------------------------------

GLOBAL = Pipeline(Memory({"id": np.arange(96)})).repeat().batch(BATCH)
POSITIONED = {"elastic": lambda: loaded(drawn().elastic()), "per share": lambda: loaded(drawn()),
              "global": lambda: loaded(GLOBAL),
              "ramp over elastic": lambda: loaded(drawn().elastic(), ramp=RAMP),
              "ramp over global": lambda: loaded(GLOBAL, ramp=RAMP),
              "stream": lambda: loaded(GLOBAL, "streamed"), "phases": SAVED["step_phases"][0]}
"""Each read that saves a position or is handed one."""


@functools.cache
def position_of(name: str) -> bytes:
    """The position `name`'s read (`POSITIONED`) saves past its first step."""
    with contextlib.closing(POSITIONED[name]().train(DataPartition())) as stream:
        next(stream)
        return stream.get_state()


def _elastic_within(held: dict) -> dict:
    """The elastic read's own position in one `held` by it or by a ramp over it."""
    return (held[_position.RAMPED]["source"] if _position.RAMPED in held else held)[_position.REPLICATED]


def _dropping(within: Callable[[dict], dict], key: str) -> Callable[[dict], object]:
    return lambda held: within(held).pop(key)


def _setting(within: Callable[[dict], dict], key: str, value: object) -> Callable[[dict], object]:
    return lambda held: within(held).update({key: value})


def _plan_within(held: dict) -> dict:
    return _elastic_within(held)[_position.PLAN]


def _phases_within(held: dict) -> dict:
    return held[_position.STEP_PHASES]


EDITS = {"a stream's cursor of no plan": _dropping(lambda held: held, _position.PLAN),
         "no plan": _dropping(_elastic_within, _position.PLAN),
         "no iterator": _dropping(_elastic_within, "iterator"),
         "an emptied iterator": _setting(_elastic_within, "iterator", {}),
         "a plan of no version": _dropping(_plan_within, "version"),
         "a plan whose version is no integer": _setting(_plan_within, "version", "fourteen"),
         "a plan of an older version": _setting(_plan_within, "version", 14),
         "no phase's position": _dropping(_phases_within, "position"),
         "no encoding of its phase's position": _dropping(_phases_within, "encoded"),
         "a phase's position of no base64": _setting(_phases_within, "position", "a position! of no base64"),
         "a phase's position cut short": _setting(
             _phases_within, "position", base64.b64encode(b"\x00 a reader's position cut short").decode())}
"""Each edit of a saved position's record, by what it leaves the position with."""

BYTES = {"cut in half": lambda saved: saved[: len(saved) // 2],
         "bytes no Dew read writes": lambda _: b"\x00shard offset 7",
         "a ramp's key over no record": lambda _: json.dumps({_position.RAMPED: "a ramp"}).encode(),
         "phases' key over no record": lambda _: json.dumps({_position.STEP_PHASES: {}}).encode(),
         "a global order's key over no record": lambda _: json.dumps({_position.ENVELOPE: {}}).encode(),
         # A custom reader's own cursor, its progress and its child's under the names a share's takes.
         "a cursor of no mark of Dew's": lambda _: b'{"counters": 3, "iterator": {"offset": 7}}',
         "whole": lambda saved: saved}
"""Each way a saved position's bytes are handed on."""


def handed(saved: str, how: str) -> bytes:
    if how in BYTES:
        return BYTES[how](position_of(saved))
    held = json.loads(position_of(saved))
    EDITS[how](held)
    return json.dumps(held).encode()


@pytest.mark.parametrize(("saved", "target", "how", "changed"), [
    *(("ramp over elastic", "ramp over elastic", how, False) for how in (
        "cut in half", "bytes no Dew read writes")),
    *(("elastic", "ramp over elastic", how, False) for how in (
        "no plan", "no iterator", "an emptied iterator")),
    *(("ramp over elastic", "ramp over global", how, False) for how in (
        "no plan", "an emptied iterator", "a plan of no version")),
    *(("elastic", "ramp over global", how, False) for how in (
        "no iterator", "a plan whose version is no integer")),
    ("ramp over elastic", "ramp over global", "a plan of an older version", True),
    ("stream", "ramp over global", "a stream's cursor of no plan", False),
    ("stream", "ramp over global", "a cursor of no mark of Dew's", True),
    *(("elastic", "per share", how, False) for how in ("an emptied iterator", "a plan of no version")),
    *(("elastic", "per share", how, True) for how in ("a plan of an older version", "whole")),
    *(("elastic", "elastic", f"{kind} key over no record", False) for kind in (
        "a ramp's", "phases'", "a global order's")),
    *(("phases", "elastic", how, False) for how in EDITS if "phase" in how),
    *((saved, "elastic", "whole", True) for saved in ("global", "per share", "phases"))])
def test_another_reads_position_is_its_plans_change_whole_and_damage_where_it_is_damaged(saved, target, how,
                                                                                         changed):
    """A read handed the position another kind of read saved (elastic, per share, a global order, phases, or
    a batch ramp over one) takes it whole, or stating an older plan, for its plan's change (`PlanChanged`),
    which a relaxed resume starts the data again past, and refuses it damaged as damage (`ValueError`), which
    no resume passes: cut short, not a Dew read's, a recognized key over no record, or missing what its read
    is restored by (rows 17437, 17475, 17501, 17824: a ramp, a per-share read and an elastic one each took
    damage for a change, the run's place lost)."""
    with positioned(POSITIONED[target]().train) as stream, pytest.raises(ValueError) as refused:
        stream.set_state(handed(saved, how))
    assert isinstance(refused.value, PlanChanged) == changed
