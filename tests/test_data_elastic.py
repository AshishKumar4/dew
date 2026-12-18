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
import sys
import threading
from concurrent import futures
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
from data_support import Fetched, WideDraw, listed

from dew import _position
from dew.batch import VALID_ROWS
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading, Ramp
from dew.data.pipeline import Pipeline, Rejected
from dew.data.ramp import ramped
from dew.data.sources import Files, Memory

READ = Loading(workers=0, threads=4, read_buffer=4)
BATCH = 8


def odd(row) -> bool:
    return bool(int(row["id"]) % 2)


def unthird(row) -> bool:
    """Keeps a record whose id three does not divide: some of every share's, at two or four shares,
    where a share of every other record read per share would keep none and read on forever."""
    return bool(int(row["id"]) % 3)


@dataclasses.dataclass(frozen=True)
class Squared:
    """The record's id squared, and the thread that squared it."""

    def __call__(self, row):
        return {**row, "squared": np.int64(row["id"]) ** 2, "thread": np.int64(threading.get_ident())}


def stream(records: int = 96, *, elastic: bool = True, epochs: int | None = None) -> Pipeline:
    """A shuffled stream whose filter and draw make it a per-share order, then a map of each row."""
    chain = (Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(records))))
             .shuffle(5).repeat(epochs).filter(unthird).random_map(WideDraw()).map(Squared()).batch(BATCH))
    return chain.elastic() if elastic else chain


def rows(batch) -> list[tuple[int, int, int]]:
    """A batch's rows as (id, draw, squared), without the thread that mapped them."""
    return list(zip(np.asarray(batch["id"]).tolist(), np.asarray(batch["draw"]).tolist(),
                    np.asarray(batch["squared"]).tolist(), strict=True))


def reader(chain: Pipeline, index: int, count: int):
    return compile(chain, loading=READ, seed=3).train(DataPartition(index, count))


def one_readers(shares, count: int, whole: list, steps, read=rows) -> None:
    """That `count` readers' next batch at each of `steps`, as `read` gives it, holds reader by reader every
    count-th row of the batch one reader reads there (`whole`'s)."""
    for step in steps:
        held = [read(next(share)) for share in shares]
        assert held == [whole[step][index::count] for index in range(count)]


def check_replay(opened, expected, saved, resumed, *, stop=3, read=rows):
    """Check each reader's records against the independent order, before and after one saved cursor."""
    def readers(stack, count, workers, state=None):
        shares = []
        for i in range(count):
            share = stack.enter_context(contextlib.closing(opened(i, count, workers)))
            if state is not None:
                share.set_state(state)
            shares.append(share)
        return shares

    with contextlib.ExitStack() as stack:
        shares = readers(stack, *saved)
        one_readers(shares, saved[0], expected, range(stop), read)
        state, = {share.get_state() for share in shares}
    with contextlib.ExitStack() as stack:
        shares = readers(stack, *resumed, state=state)
        one_readers(shares, resumed[0], expected, range(stop, len(expected)), read)
    return state


@dataclasses.dataclass(frozen=True)
class Counting:
    """The record as it is, its id noted in `calls`."""

    calls: ClassVar[list[int]] = []

    def __call__(self, row):
        Counting.calls.append(int(row["id"]))
        return row


def test_an_elastic_readers_maps_after_its_last_filter_run_on_its_own_rows_alone():
    """The map written after the read's last filter runs on a reader's own rows alone, not on the
    other readers' rows: half the rows of a batch on each of two."""
    chain = (Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(64)))).shuffle(5).repeat()
             .filter(odd).map(Counting()).batch(BATCH).elastic())
    with contextlib.closing(reader(chain, 0, 2)) as first:
        Counting.calls.clear()
        ids = np.asarray(next(first)["id"]).tolist()
        assert sorted(Counting.calls) == sorted(ids) and len(ids) == BATCH // 2


def test_an_elastic_position_is_every_readers_and_resumes_on_another_count():
    plain, elastic = opener(stream(elastic=False), None), opener(stream())
    with contextlib.closing(plain(0, 1, 0)) as oracle:
        whole = [rows(batch) for batch in itertools.islice(oracle, 5)]
    for count in (2, 4):
        apart = []
        for i in range(count):
            with contextlib.closing(plain(i, count, 0)) as shard:
                apart.extend(rows(next(shard)))
        assert sorted(apart) != sorted(whole[0])
    for saved, resumed in (((2, 0), (1, 0)), ((2, 0), (4, 0)), ((4, 0), (2, 0)),
                           ((2, 3), (4, 2)), ((1, 2), (2, 0))):
        state = check_replay(elastic, whole, saved, resumed)
        if not saved[1]:
            assert _position.translates(state) and _position.decode(state) is None


def test_a_finite_elastic_read_ends_on_every_reader_at_once_its_last_batch_filled():
    """A read of one pass (a training read without a repeat reads on without end) whose last batch
    holds fewer rows than the batch: every reader still reads it, its share's rows real and the rest
    filled and marked, and every reader ends after it together."""
    chain = (Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(22)))).repeat(1).filter(odd)
             .batch(BATCH, drop_remainder=False).elastic())
    batches = [list(reader(chain, index, 4)) for index in range(4)]
    assert {len(read) for read in batches} == {2}
    last = [np.asarray(read[-1][VALID_ROWS]).tolist() for read in batches]
    real = [int(np.asarray(read[-1]["id"])[0]) for read in batches]
    # The last batch holds 17, 19 and 21: the fourth reader holds none of them.
    assert last == [[True, False], [True, False], [True, False], [False, False]]
    assert real[:3] == [17, 19, 21]


def opener(chain, access="indexed"):
    """Compile once per worker budget; only the live reader belongs to an individual rank."""
    @functools.cache
    def train(workers):
        return compile(chain, read=access, loading=dataclasses.replace(READ, workers=workers), seed=3).train
    return lambda i, n, w: train(w)(DataPartition(i, n))


def jsonl_ids(tmp_path, rows=96, shards=1) -> Pipeline:
    """An ordinary streamed epoch of the odd ids in consecutive JSON-lines shards."""
    urls = []
    for shard in range(shards):
        path = tmp_path / f"ids-{shard}.jsonl"
        ids = range(shard * rows, (shard + 1) * rows)
        path.write_text("".join(json.dumps({"id": i}) + "\n" for i in ids))
        urls.append(str(path))
    return Pipeline(Files(tuple(urls), format="jsonl")).repeat().filter(odd).batch(BATCH).read("streamed")


def ids_of(batch):
    return np.asarray(batch["id"]).tolist()


def expected_ids(chain, steps):
    with contextlib.closing(reader(chain, 0, 1)) as stream:
        return [ids_of(batch) for batch in itertools.islice(stream, steps)]


def test_an_elastic_stream_without_workers_reads_its_share_of_one_readers_batches(tmp_path):
    chain = jsonl_ids(tmp_path)
    one = expected_ids(chain, 3)
    opened = opener(chain.elastic(), "streamed")
    with contextlib.ExitStack() as stack:
        shares = [stack.enter_context(contextlib.closing(opened(i, 2, 0))) for i in range(2)]
        one_readers(shares, 2, one, range(3), ids_of)


@pytest.mark.parametrize(("saved", "resumed"), [((2, 2), (1, 3)), ((1, 3), (2, 0))],
                         ids=["2-readers-2-workers-to-1-reader-3-workers",
                              "1-reader-3-workers-to-2-readers-none"])
def test_an_elastic_stream_in_loading_workers_reads_one_readers_order_and_resumes_on_any_count(
        tmp_path, saved, resumed):
    """Loading workers read an elastic stream in its order, each reading the whole stream and keeping its
    groups of a batch's count of records, so every reader's rows are those one reader reads without them,
    whatever the count of either; and the position readers save in workers of one count, the stream's own,
    resumes readers of another count in another count of workers in the batches one reader reads from
    there (row 1896)."""
    chain = jsonl_ids(tmp_path, rows=32, shards=3)
    check_replay(opener(chain.elastic(), "streamed"), expected_ids(chain, 5), saved, resumed, read=ids_of)


def test_an_elastic_stream_of_one_file_reads_one_order_whatever_its_workers(tmp_path):
    """One JSON-lines file, which a stream subdivides into as many shards as its readers' workers ask for and
    deals in its seed's order, reads an elastic stream in one order on any count of loading workers: every
    worker reads it whole, cut as one reader without workers cuts it, so a position saved in two workers
    resumes in none and in three, past a pass's end, in the rows one reader reads (row 1896)."""
    chain = jsonl_ids(tmp_path, rows=40)
    opened, one = opener(chain.elastic(), "streamed"), expected_ids(chain, 6)
    with contextlib.closing(opened(0, 1, 2)) as saved:
        assert [ids_of(next(saved)) for _ in range(2)] == one[:2]
        state = saved.get_state()
    for workers in (0, 3):
        with contextlib.closing(opened(0, 1, workers)) as resumed:
            resumed.set_state(state)
            assert [ids_of(next(resumed)) for _ in range(4)] == one[2:]


def test_an_elastic_stream_of_a_volatile_source_reads_in_no_loading_workers_alone(tmp_path):
    """Each loading worker reads an elastic stream whole and keeps its groups by their place in it, so a
    source a fetch reads differently in each (`Volatile`) would move one worker's groups against another's:
    in loading workers it is refused before any reads, and without them it reads (row 1896). A read's own
    `.workers(0)` is no loading workers whatever its loading's default: it reads under it, and one written
    `.workers(1)` is refused."""
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps({"id": index}) + "\n" for index in range(32)))

    def chain(count: int | None = None) -> Pipeline:
        read = Pipeline(Files(str(tmp_path / "ids.jsonl"), format="jsonl")).repeat().map(Fetched())
        return (read if count is None else read.workers(count)).filter(odd).batch(BATCH).elastic().read(
            "streamed")

    loading = Loading(workers=2, threads=2, read_buffer=2, worker_buffer=2)
    with pytest.raises(ValueError):
        compile(chain(), loading=Loading(workers=2), seed=3).train(DataPartition(0, 1))
    with pytest.raises(ValueError):
        compile(chain(1), loading=READ, seed=3).train(DataPartition())
    for read, loaded in ((chain(), READ), (chain(0), loading)):
        assert len(listed(compile(read, loading=loaded, seed=3).train(DataPartition(0, 1)), 2)) == 2


@pytest.mark.parametrize("workers", [0, 2])
def test_an_elastic_streams_chunk_counts_hold_every_row_it_handed_on(tmp_path, workers):
    """A stream's shards chunked within each shard count their chunks where the workers read them; an
    elastic stream's position carries them past each batch it handed on, so the chunks a record counts are
    every chunk read once a batch is taken, and a resume holds them (row 1896)."""
    from dew.data.text import Chunks

    for shard in range(2):
        (tmp_path / f"docs-{shard}.jsonl").write_text("".join(
            json.dumps({"text": list(range(4 * index, 4 * index + 4))}) + "\n" for index in range(8)))
    urls = tuple(str(tmp_path / f"docs-{shard}.jsonl") for shard in range(2))
    chain = (Pipeline(Files(urls, format="jsonl"), name="docs").flat_map(Chunks(2)).interleave(2).repeat()
             .batch(4).elastic().read("streamed"))
    loading = Loading(workers=workers, threads=2, read_buffer=2, worker_buffer=2)
    data = compile(chain, loading=loading, seed=3)
    with contextlib.closing(data.train(DataPartition(0, 1))) as opened:
        listed(opened, 1)
        assert data.statistics()["data/chunks_per_record/docs"] == 2.0
        state = opened.get_state()
    with contextlib.closing(data.train(DataPartition(0, 1))) as resumed:
        resumed.set_state(state)
        assert data.statistics()["data/chunks_per_record/docs"] == 2.0
        listed(resumed, 1)
        assert data.statistics()["data/chunks_per_record/docs"] == 2.0


@pytest.mark.parametrize("workers", [0, 2])
def test_an_elastic_stream_restored_and_saved_again_resumes_where_it_was(tmp_path, workers):
    """A position restored and saved again before any row is read is the one restored: a stream's rows
    taken past its position inside a group stay taken, so its next resume reads on from there and repeats
    none, inside a group of rows its filter thinned (row 1896)."""
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps({"id": index}) + "\n" for index in range(60)))

    chain = (Pipeline(Files(str(tmp_path / "ids.jsonl"), format="jsonl")).repeat()
             .filter(lambda row: int(row["id"]) % 3 != 0, identity="no-thirds").batch(4).elastic()
             .read("streamed"))
    loading = Loading(workers=workers, threads=2, read_buffer=2, worker_buffer=2)
    opened = compile(chain, loading=loading, seed=3).train
    with contextlib.closing(opened(DataPartition())) as first:
        next(first)
        saved = first.get_state()
        suffix = [ids_of(next(first)) for _ in range(3)]
    with contextlib.closing(opened(DataPartition())) as again:
        again.set_state(saved)
        saved_again = again.get_state()
    with contextlib.closing(compile(chain, loading=loading, seed=3).train(DataPartition())) as last:
        last.set_state(saved_again)
        assert [ids_of(next(last)) for _ in range(3)] == suffix


@pytest.mark.parametrize("within", [False, True], ids=["after-the-stream", "within-each-shard"])
def test_an_elastic_stream_without_workers_counts_chunks_as_an_ordinary_read_does(tmp_path, within):
    """Without loading workers an elastic stream's chunk counters hold each row as it is handed on, as a
    read that is not elastic counts them, chunked after the stream or within each shard (before an
    interleave), a batch ending inside a document's chunks included, before and after a resume: documents
    of one, three and five chunks, the first's dropped, so the first batch holds three chunks of the
    second and one of the third (row 1896)."""
    from dew.data.text import Chunks

    (tmp_path / "docs.jsonl").write_text("".join(
        json.dumps({"text": list(range(100 * index, 100 * index + length))}) + "\n"
        for index, length in enumerate((2, 6, 10, 6))))

    def statistics(elastic: bool) -> list[float]:
        chain = Pipeline(Files(str(tmp_path / "docs.jsonl"), format="jsonl"), name="docs").flat_map(Chunks(2))
        chain = chain.interleave(1) if within else chain
        chain = chain.filter(lambda row: int(row["text"][0]) >= 100, identity="no-first").batch(4)
        data = compile((chain.elastic() if elastic else chain).read("streamed"), loading=READ, seed=3)
        opened = data.train(DataPartition())
        found = []
        try:
            next(opened)
            found.append(data.statistics()["data/chunks_per_record/docs"])
            state = opened.get_state()
        finally:
            opened.close()
        with contextlib.closing(data.train(DataPartition())) as resumed:
            resumed.set_state(state)
            found.append(data.statistics()["data/chunks_per_record/docs"])
            next(resumed)
            found.append(data.statistics()["data/chunks_per_record/docs"])
        return found

    assert statistics(elastic=True) == statistics(elastic=False)


@pytest.mark.parametrize(("saved", "resumed"), [(2, 0), (0, 2), (2, 3)])
def test_an_elastic_stream_saved_inside_a_group_resumes_on_another_count_of_workers(tmp_path, saved, resumed):
    """A position saved inside a group whose rejected records came before its rows, as a worker's group
    hands them on, resumes on another count of workers, none of them included, in the batches an unbroken
    read reads: ids 0 to 31 with 0, 5 and 7 rejected, batches of four, saved after the first, its group
    [4, 5, 6, 7] handed on as 5's and 7's markers, then 4 and 6 (row 1896)."""
    (tmp_path / "ids.jsonl").write_text("".join(json.dumps({"id": index}) + "\n" for index in range(32)))
    chain = (Pipeline(Files(str(tmp_path / "ids.jsonl"), format="jsonl"))
             .filter(lambda row: int(row["id"]) not in (0, 5, 7), identity="no-0-5-7").batch(4).elastic()
             .read("streamed"))

    def opened(workers: int):
        loading = Loading(workers=workers, threads=2, read_buffer=2, worker_buffer=2)
        return compile(chain, loading=loading, seed=3).train(DataPartition())

    with contextlib.closing(opened(saved)) as first:
        assert ids_of(next(first)) == [1, 2, 3, 4]
        state = first.get_state()
        suffix = [ids_of(next(first)) for _ in range(3)]
    with contextlib.closing(opened(resumed)) as again:
        again.set_state(state)
        assert [ids_of(next(again)) for _ in range(3)] == suffix


def test_elastic_and_per_share_positions_refuse_each_others_read():
    """Elastic and per-share positions each refuse the other's read."""
    shared = reader(stream(elastic=False), 0, 2)
    listed(shared, 1)
    elastic = reader(stream(), 0, 2)
    with pytest.raises(ValueError):
        elastic.set_state(shared.get_state())
    listed(elastic, 1)
    with pytest.raises(ValueError):
        reader(stream(elastic=False), 0, 2).set_state(elastic.get_state())


def test_a_per_share_read_whose_filter_rejects_its_whole_share_is_refused_and_an_elastic_one_reads():
    """Read by two shares, a shuffled endless repeat of ids is cut to the even ids for the first share
    before its filter keeps the odd ones, so that share's filter rejects every record of every pass:
    its reader refuses the read once two whole passes are rejected, where it read on forever. The read
    runs in a process held to a deadline (`starved`). Read elastically, the same chain reads the odd
    ids on that share."""
    chain = Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(96)))).shuffle(5).repeat()
    starving = chain.filter(odd).batch(BATCH)
    assert starved(starving, 0, 2)
    ids = np.asarray(next(reader(starving.elastic(), 0, 2))["id"])
    assert len(ids) == BATCH // 2 and all(int(value) % 2 for value in ids)


@dataclasses.dataclass(frozen=True)
class Unkept:
    """Keeps a record whose `field`'s first value is not `value`."""

    field: str
    value: int

    def __call__(self, row):
        return int(np.asarray(row[self.field]).flat[0]) != self.value


@dataclasses.dataclass(frozen=True)
class Pieces:
    """A record as `count` pieces, each its id and its place among them."""

    count: int

    def __call__(self, row):
        return [{"id": row["id"], "piece": np.int64(piece)} for piece in range(self.count)]


@pytest.mark.parametrize("workers", [0, 2])
def test_an_elastic_expansion_reads_one_readers_pieces_in_or_out_of_workers(workers):
    """An elastic read by index whose records expand reads, in loading workers or none, the pieces
    one reader of the chain without `.elastic()` reads: its workers hand on its inputs before the
    expansion, which no index reads, and the reading process expands them in order."""
    chain = Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(24)))).shuffle(5).repeat()
    expanded = chain.flat_map(Pieces(3)).filter(Unkept("piece", 1)).batch(BATCH)

    def pieces(batch):
        return list(zip(np.asarray(batch["id"]).tolist(), np.asarray(batch["piece"]).tolist(), strict=True))

    whole = [pieces(batch) for batch in itertools.islice(reader(expanded, 0, 1), 3)]
    opened = opener(expanded.elastic())
    shares = [opened(index, 2, workers) for index in range(2)]
    try:
        for step in range(3):
            assert [pieces(next(share)) for share in shares] == [whole[step][0::2], whole[step][1::2]]
    finally:
        for share in shares:
            share.close()


@dataclasses.dataclass(frozen=True)
class Drawn:
    """A row with a draw of its generator beside it."""

    def __call__(self, row, rng):
        return {**row, "draw": np.int64(rng.integers(1 << 30))}


def test_a_draw_after_an_expansion_is_one_readers_however_its_workers_spread_the_inputs():
    """A random step after an expansion draws by the row's place among the rows the expansion made (Grain's
    `random_map`), so one reader of the chain draws alike in no loading workers, in workers that run the
    expansion over each input (spread), and read elastically, where workers spread the inputs and keyed
    each draw by its input and its row in it (spec alignment S3, row 5715)."""
    chain = Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(24)))).shuffle(5).repeat()
    drawn = chain.flat_map(Pieces(3)).random_map(Drawn()).batch(BATCH)

    def rows(batch):
        return list(zip(*(np.asarray(batch[name]).tolist() for name in ("id", "piece", "draw")), strict=True))

    def read(stream) -> list:
        try:
            return [rows(batch) for batch in itertools.islice(stream, 3)]
        finally:
            stream.close()

    opened = opener(drawn)
    whole = read(opened(0, 1, 0))
    assert len({draw for step in whole for _, _, draw in step}) > 1
    assert read(opened(0, 1, 2)) == whole
    assert read(opener(drawn.elastic())(0, 1, 2)) == whole


def test_a_draw_in_one_member_after_another_members_expansion_records_no_draw_rule():
    """A mixture whose one member expands its records and whose other draws holds no draw after an
    expansion (train 792's F11), which the plan records as a rule where one does (`expanded_draws`): no
    record is drawn after it was expanded; a member expanding then drawing, or the mixture drawing after a
    member expanded, holds one."""
    from dew.data import mix
    from dew.data.handoff import draws_after_expansion

    rows = tuple({"id": np.int64(index)} for index in range(24))
    expanding = Pipeline(Memory(rows)).flat_map(Pieces(3))
    drawing = Pipeline(Memory(rows)).random_map(Drawn())
    assert not draws_after_expansion(mix([expanding.repeat(), drawing.repeat()]))[1]
    assert draws_after_expansion(mix([expanding.random_map(Drawn()).repeat(), drawing.repeat()]))[1]
    assert draws_after_expansion(mix([expanding.repeat(), drawing.repeat()]).random_map(Drawn()))[1]


def test_a_position_its_workers_drew_by_input_is_refused_naming_the_draw_rule():
    """A position a main saved three batches into a read in two workers of a random step after an expansion,
    which its workers drew by each input and its row (tests/fixtures/draws_by_input_position.json, written
    at its commit), is refused exactly by this read, which draws by the row's place among the rows handed
    on, naming the rule (train 791's review F4): it would read on in other draws."""
    from dew.data.plan import PlanChanged

    fixture = Path(__file__).with_name("fixtures") / "draws_by_input_position.json"
    recorded = json.loads(fixture.read_text())
    chain = Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(24)))).shuffle(5).repeat()
    stream = opener(chain.flat_map(Pieces(3)).random_map(Drawn()).batch(BATCH))(0, 1, 2)
    try:
        with pytest.raises(PlanChanged) as refused:
            stream.set_state(recorded["state"].encode())
        assert "rules.expanded_draws" in refused.value.differs
    finally:
        stream.close()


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
        chain = Pipeline(Memory(images)).shuffle(1).repeat().filter(Unkept("image", -1)).batch(BATCH)
        stream = compile(chain.elastic(), read="indexed", loading=loading, seed=0).train(DataPartition(0, 2))
        try:
            opened = images.reads
            next(stream)
            return images.reads - opened
        finally:
            stream.close()

    automatic = first_batch_reads(Loading(workers="auto", ram_budget_mb=2, threads=2))
    assert automatic - first_batch_reads(Loading(workers=0, threads=0)) == 4 * BATCH


REFUSED, READ_A_BATCH = 3, 4
"""How a starved read's process ends (`first_batch`): refused, or with a batch."""


def first_batch(chains: tuple[Pipeline, ...], index: int, count: int, workers: int, access: str) -> None:
    exits = set()
    for chain in chains:
        with contextlib.closing(opener(chain, access)(index, count, workers)) as reader:
            try:
                next(reader)
            except ValueError:
                exits.add(REFUSED)
            else:
                exits.add(READ_A_BATCH)
    result, = exits  # Different orderings of this share must agree on whether it can supply a batch.
    sys.exit(result)


def starved(chain: Pipeline, index: int, count: int, *same_share: Pipeline, workers: int = 0,
            access: str = "indexed") -> bool:
    """Bound the first read of each ordering of this share in a spawned process, reaped on timeout."""
    spawned = multiprocessing.get_context("spawn")
    process = spawned.Process(target=first_batch, args=((chain, *same_share), index, count, workers, access))
    process.start()
    process.join(60)
    alive = process.is_alive()
    if alive:
        process.kill()
        process.join()
    assert not alive, "the reader read on with every record of its share rejected"
    assert process.exitcode in (REFUSED, READ_A_BATCH), f"the read ended {process.exitcode}"
    return process.exitcode == REFUSED


@pytest.mark.parametrize(("elastic", "workers"), [(False, 2), (True, 0), (True, 2)],
                         ids=["per-share-in-workers", "elastic", "elastic-in-workers"])
def test_a_filter_that_rejects_every_record_read_is_refused_in_workers_and_elastically(elastic, workers):
    """A per-share read in loading workers whose share a filter rejects whole, and an elastic read
    whose filter rejects the whole corpus, are refused once two passes are rejected, the bound
    carried to the reading process that drops the workers' markers."""
    chain = Pipeline(Memory(tuple({"id": np.int64(2 * index)} for index in range(24)))).shuffle(5).repeat()
    read = chain.filter(odd).batch(BATCH)
    assert starved(read.elastic() if elastic else read, 0, 2, workers=workers)


@dataclasses.dataclass(frozen=True)
class Kept:
    """Keeps a record whose `field` is `value`."""

    field: str
    value: int

    def __call__(self, row):
        return int(row[self.field]) == self.value


@pytest.mark.parametrize("chain", ["expanded", "drawn-before", "shuffled-after"])
def test_rejections_that_need_not_go_on_forever_are_read_through(chain):
    """Rejections past two passes refuse a read only where each pass is the same records: an
    expansion whose first five pieces are rejected before its sixth is kept, from one record; a
    filter of a draw made before the repeat, which Grain's repeat draws again each pass, keeping
    only the third pass's draw; and a window shuffle across passes, keeping one of two records,
    which puts five rejections in a row ahead of its kept record at the seed chosen. Each reads its
    kept record."""
    if chain == "expanded":
        read = Pipeline(Memory(({"id": np.int64(0)},))).repeat().flat_map(Pieces(6)).filter(Kept("piece", 5))
        expected = ("piece", 5)
    elif chain == "drawn-before":
        drawn = Pipeline(Memory(({"id": np.int64(0)},))).random_map(WideDraw()).repeat()
        draws = list(itertools.islice(opener(drawn.batch(1))(0, 1, 0), 3))
        third = int(np.asarray(draws[2]["draw"])[0])
        read = drawn.filter(Kept("draw", third))
        expected = ("draw", third)
    else:
        records = Pipeline(Memory(({"id": np.int64(0)}, {"id": np.int64(1)}))).repeat()

        def first_kept(seed: int) -> int:
            ids = opener(records.shuffle(seed, window=100).batch(1))(0, 1, 0)
            return [int(np.asarray(batch["id"])[0]) for batch in itertools.islice(ids, 40)].index(1)

        # A seed whose window puts five rejections or more ahead of the first kept record.
        seed = next(seed for seed in range(200) if first_kept(seed) >= 5)
        read = records.shuffle(seed, window=100).filter(Kept("id", 1))
        expected = ("id", 1)
    assert not starved(read.batch(1), 0, 1)
    field, value = expected
    assert int(np.asarray(next(opener(read.batch(1))(0, 1, 0))[field])[0]) == value


@dataclasses.dataclass(frozen=True)
class OddOnly:
    """A record whose id is odd, or its rejection (`Pipeline.filter_map`)."""

    def __call__(self, row):
        return row if int(row["id"]) % 2 else Rejected("even")


@pytest.mark.parametrize("count", [2, 4])
def test_an_elastic_read_whose_map_rejects_records_reads_one_readers_order(count):
    """A map that rejects records (`filter_map`) decides which rows there are, as a filter does, so
    every elastic reader runs it over the whole order and keeps its share of each batch of what it
    kept: the shares' rows together are one reader's, every id odd (row 1912, where the read took
    the map as one record for one and its rows' mapping refused the rejected record)."""
    def chain(elastic: bool = True) -> Pipeline:
        built = (Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(96))))
                 .shuffle(5).repeat(None).filter_map(OddOnly()).map(Squared()).batch(BATCH))
        return built.elastic() if elastic else built

    def squared(batch) -> list[tuple[int, int]]:
        return list(zip(batch["id"], batch["squared"], strict=True))

    one = [squared(batch) for batch in listed(reader(chain(), 0, 1), 6)]
    shares = [[squared(batch) for batch in listed(reader(chain(), index, count), 6)]
              for index in range(count)]
    for step, whole in enumerate(one):
        assert sorted(row for share in shares for row in share[step]) == sorted(whole)
        assert all(ident % 2 for ident, *_ in whole)


def test_a_ramped_elastic_read_reads_one_readers_steps_and_resumes_on_another_count():
    ramp = Ramp(start=4, increment=4, samples=16)

    train = ramped(compile(stream(), loading=READ, seed=3), ramp).train
    with contextlib.closing(train(DataPartition())) as oracle:
        whole = [rows(batch) for batch in itertools.islice(oracle, 7)]
    assert {len(step) for step in whole[:3]} == {4} and len(whole[-1]) == BATCH
    for saved, resumed in ((1, 2), (2, 4), (4, 2)):
        state = check_replay(lambda i, n, _: train(DataPartition(i, n)), whole, (saved, 0), (resumed, 0))
        assert _position.translates(state)


@pytest.mark.parametrize("count", [2, 4])
def test_a_ramped_elastic_read_that_keeps_its_short_last_batch_cuts_it_alike_on_every_reader(count):
    """A ramp over an elastic read that ends keeping its short last batch cuts it alike on every reader: each
    step's shares, interleaved, are one reader's step, its real records and the marks of its repeats
    (`VALID_ROWS`) place by place, to the last step, so every reader ends at the same step (row 4811: such a
    ramp was refused, each reader holding its own share of the batch's real records)."""
    ramp = Ramp(start=4, increment=4, samples=16)

    chain = (Pipeline(Memory(tuple({"id": np.int64(i)} for i in range(60)))).repeat(1)
             .filter(odd).batch(BATCH, drop_remainder=False).elastic())
    train = ramped(compile(chain, loading=READ, seed=3), ramp).train

    def steps(index, readers):
        with contextlib.closing(train(DataPartition(index, readers))) as stream:
            return list(stream)

    def places(batch):
        valid = np.asarray(batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool)), bool)
        return [int(row) if real else None for row, real in zip(batch["id"], valid, strict=True)]

    whole = [places(batch) for batch in steps(0, 1)]
    # The ramp's steps: 4 records at first, its stages growing to the read's batch.
    assert [len(step) for step in whole[:3]] == [4, 4, 4] and len(whole[-1]) == BATCH
    one = (Pipeline(Memory(({"id": np.int64(1)},))).repeat(1).filter(odd)
           .batch(BATCH, drop_remainder=False).elastic())
    opened = ramped(compile(one, loading=READ, seed=3), ramp).train(DataPartition(0, count))
    assert _position.ramped(opened.get_state()) is not None
    shares = [[places(batch) for batch in steps(index, count)] for index in range(count)]
    assert {len(share) for share in shares} == {len(whole)}
    assert sorted(row for step in whole for row in step if row is not None) == list(range(1, 60, 2))
    for at, step in enumerate(whole):
        assert [step[place] for place in range(len(step))] == [
            shares[place % count][at][place // count] for place in range(len(step))]


@dataclasses.dataclass(frozen=True)
class FetchedKept:
    """Whether a live check keeps a record, which may differ between reads (`Volatile`)."""

    volatile: bool = True

    def __call__(self, row) -> bool:
        return True


@dataclasses.dataclass(frozen=True)
class FetchedPieces:
    """A record's pieces as a live fetch lists them, which may differ between reads (`Volatile`)."""

    volatile: bool = True

    def __call__(self, row):
        return [row]


@dataclasses.dataclass(frozen=True)
class FetchedDrawn:
    """A record a live fetch returns at a drawn offset, which may differ between reads (`Volatile`)."""

    volatile: bool = True

    def __call__(self, row, rng):
        return row


VOLATILE_STEPS = {
    "map": lambda chain: chain.map(Fetched()),
    "filter": lambda chain: chain.filter(FetchedKept(), reason="unfetched"),
    "flat_map": lambda chain: chain.flat_map(FetchedPieces()),
    "random_map": lambda chain: chain.random_map(FetchedDrawn()),
}


@pytest.mark.parametrize("kind", VOLATILE_STEPS)
def test_an_elastic_read_of_a_volatile_source_over_several_shares_is_refused(kind):
    """Every elastic share reads its order's whole prefix on its own, so a source a fetch reads
    differently each time (`Volatile`) would order the shares apart: over two shares it is refused
    before any reads, and over one it reads (row 1914), whichever kind of step the fetch is written
    as (row 4120)."""
    source = Pipeline(Memory(tuple({"id": np.int64(index)} for index in range(32)))).shuffle(5).repeat(None)
    chain = VOLATILE_STEPS[kind](source).filter(odd).batch(BATCH).elastic()
    with pytest.raises(ValueError):
        reader(chain, 0, 2)
    assert len(listed(reader(chain, 0, 1), 2)) == 2


def damaged(state: bytes, damage: str) -> bytes:
    """`state`, an elastic read's or a ramp's over one, damaged as `damage` names: cut short, replaced by
    bytes no Dew read writes, its read's data plan or Grain iterator dropped, its iterator emptied, its
    plan's version dropped or no integer; or its plan's version an older one (`older`, 14), which is no
    damage."""
    if damage == "truncated":
        return state[: len(state) // 2]
    if damage == "foreign":
        return b"\x00shard offset 7"
    held = json.loads(state)
    read = (held[_position.RAMPED]["source"] if _position.RAMPED in held else held)[_position.REPLICATED]
    if damage in ("unplanned", "uniterated"):
        del read[_position.PLAN if damage == "unplanned" else "iterator"]
    elif damage == "emptied":
        read["iterator"] = {}
    elif damage == "unversioned":
        del read[_position.PLAN]["version"]
    else:
        read[_position.PLAN]["version"] = {"misversioned": "fourteen", "older": 14}[damage]
    return json.dumps(held).encode()


@pytest.mark.parametrize(("saved", "target", "damage"), [
    ("ramped", "elastic", "truncated"), ("ramped", "elastic", "foreign"), ("bare", "elastic", "unplanned"),
    ("bare", "elastic", "uniterated"), ("ramped", "global", "unplanned"), ("bare", "global", "uniterated"),
    ("ramped", "global", "emptied"), ("bare", "elastic", "emptied"), ("ramped", "global", "unversioned"),
    ("bare", "global", "misversioned")])
def test_a_ramp_refuses_a_damaged_elastic_position_as_no_plans_change(saved, target, damage):
    """A ramp handed an elastic read's position (`saved`: a ramp's over one, or one's that no ramp read)
    damaged, cut short, replaced by bytes no Dew read writes, or its read's plan or iterator dropped, over an
    elastic read or a global order (`target`), refuses it as a damaged position, not another plan's
    (`PlanChanged`), which a relaxed resume would start the data again past, the run's place lost (row 17437:
    a ramp took every position not its own kind, and any object under an elastic read's envelope, for
    another lowering's or ramp's; row 17475: an emptied iterator, or a plan of no version, too)."""
    from dew.data.plan import PlanChanged

    with pytest.raises(ValueError) as refused:
        restored_over(target, damaged(written_by(saved), damage))
    assert not isinstance(refused.value, PlanChanged)


def test_a_global_ramp_takes_an_elastic_ramps_position_of_an_older_plan_for_another_lowerings():
    """An elastic ramp's position whose plan is an older version (14), whole, handed to a ramp over a global
    order: another lowering's position (`PlanChanged`), which a relaxed resume starts the data again past, as
    one of this Dew's version is, never damage (row 17475's review: a version is checked as an integer, an
    older one the plan's change)."""
    from dew.data.plan import PlanChanged

    with pytest.raises(PlanChanged):
        restored_over("global", damaged(written_by("ramped"), "older"))


@pytest.mark.parametrize("damage", ["emptied", "unversioned", "older"])
def test_a_per_share_read_refuses_a_damaged_elastic_position_and_takes_a_whole_one_as_its_change(damage):
    """An elastic read's position past its first step restored by the same chain read per share, with no
    ramp: its iterator emptied or its plan's version dropped, it is damage (`ValueError`), never the
    topology's change (`PlanChanged`) a relaxed resume starts the data again past; whole, its plan an older
    version, it is that change (row 17475: the per-share read compared its kind before reading it whole)."""
    from dew.data.plan import PlanChanged

    state = damaged(written_by("bare"), damage)
    shared = compile(stream(elastic=False), loading=READ, seed=3)
    with (contextlib.closing(shared.train(DataPartition())) as read,
          pytest.raises(PlanChanged if damage == "older" else ValueError) as refused):
        read.set_state(state)
    assert isinstance(refused.value, PlanChanged) == (damage == "older")


@pytest.mark.parametrize("saved", ["ramp", "phases", "global", "whole global", "phases unpositioned",
                                   "phases unencoded", "phases unbased", "phases damaged within"])
def test_an_elastic_read_refuses_another_reads_damaged_position_and_takes_a_whole_one_as_its_change(saved):
    """An elastic read handed a position of another read Dew writes: a ramp's, phases' or a global order's
    holding no record of its own, or phases' written by their read but for the position of their phase's
    reader, how it is encoded, or that position itself (row 17501: no base64, or no reader's), it is
    damage (`ValueError`), never the lowering's change (`PlanChanged`) a
    relaxed resume starts the data again past; a global order's whole, written by its read, it is that
    change (row 17475: a recognized key was taken for the whole position)."""
    from saved_positions_support import SAVED

    from dew.data.plan import PlanChanged

    if saved.startswith("phases "):
        loader, steps = SAVED["step_phases"]
        with contextlib.closing(loader().train(DataPartition())) as written:
            for _ in range(steps):
                next(written)
            held = json.loads(written.get_state())
        phases = held[_position.STEP_PHASES]
        if saved == "phases unbased":
            phases["position"] = "a position! of no base64"
        elif saved == "phases damaged within":
            phases["position"] = base64.b64encode(b"\x00 a reader's position cut short").decode()
        else:
            del phases["position" if saved == "phases unpositioned" else "encoded"]
        state = json.dumps(held).encode()
    elif saved == "whole global":
        with contextlib.closing(compile(Pipeline(Memory({"id": np.arange(96)})).repeat().batch(BATCH),
                                        loading=READ, seed=3).train(DataPartition())) as written:
            next(written)
            state = written.get_state()
    else:
        key = {"ramp": _position.RAMPED, "phases": _position.STEP_PHASES, "global": _position.ENVELOPE}[saved]
        state = json.dumps({key: {} if saved != "ramp" else "a ramp"}).encode()
    elastic = compile(stream(), loading=READ, seed=3)
    with (contextlib.closing(elastic.train(DataPartition())) as read,
          pytest.raises(PlanChanged if saved == "whole global" else ValueError) as refused):
        read.set_state(state)
    assert isinstance(refused.value, PlanChanged) == (saved == "whole global")


RAMP = Ramp(start=4, increment=4, samples=16)
"""The ramp of the damaged-position witnesses' reads."""


def written_by(saved: str) -> bytes:
    """The position an elastic read writes past its first step, ramped (`saved` "ramped") or not ("bare")."""
    source = compile(stream(), loading=READ, seed=3)
    written = ramped(source, RAMP) if saved == "ramped" else source
    with contextlib.closing(written.train(DataPartition())) as read:
        next(read)
        return read.get_state()


def restored_over(target: str, state: bytes) -> None:
    """`state` restored by a ramp over an elastic read (`target` "elastic") or a global order ("global")."""
    globally = Pipeline(Memory({"id": np.arange(96)})).repeat().batch(BATCH)
    target_read = ramped(compile(stream() if target == "elastic" else globally, loading=READ, seed=3), RAMP)
    with contextlib.closing(target_read.train(DataPartition())) as read:
        read.set_state(state)
