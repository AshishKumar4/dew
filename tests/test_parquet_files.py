"""A streamed Parquet store read file by file from data plan version 10 (row 4131): no file's footer read
before the first record but the first file's, each file resumed within it, and a position saved under
version 9 read by 9."""

import contextlib
import io
import itertools
from collections import Counter
from typing import ClassVar
from uuid import uuid4

import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from fsspec.implementations.memory import MemoryFileSystem

from dew.data import Loading
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.pipeline import Pipeline
from dew.data.sources import Files
from dew.data.sources.concatenate import Concatenate
from dew.data.storage import Store

READ = Loading(workers=0, threads=1, read_buffer=1, worker_buffer=1)
FILES, GROUPS, ROWS = 6, 3, 4


def written(name: str) -> str:
    """`FILES` Parquet files in memory, each of `GROUPS` row groups of `ROWS` rows, ids counting through
    them in order; their directory's URL."""
    root = Store(f"memory://parquet-files-{name}")
    for number in range(FILES):
        start = number * GROUPS * ROWS
        table = pa.Table.from_pylist([{"id": start + row} for row in range(GROUPS * ROWS)])
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, row_group_size=ROWS)
        root.child(f"part-{number:02d}.parquet").write(sink.getvalue().to_pybytes())
    return root.url


def ids(batches) -> list[int]:
    return [int(value) for batch in batches for value in batch["id"]]


class Opening(MemoryFileSystem):
    """Memory's files, the name of each one opened noted (`opened`)."""

    protocol = "opening"
    opened: ClassVar[list[str]] = []

    @classmethod
    def _strip_protocol(cls, path):
        return super()._strip_protocol(str(path).replace("opening://", "memory://", 1))

    def _open(self, path, mode="rb", **kwargs):
        Opening.opened.append(str(path).rsplit("/", 1)[-1])
        return super()._open(path, mode, **kwargs)


def test_a_streamed_parquet_store_opens_its_first_file_alone_before_its_first_record():
    """A stream of a Parquet store compiled and read to its first record opens its first file alone: each
    file's footer is read as its reader reaches it, where its row groups as shards read every file's
    footer before any record (FineWeb-Edu's default configuration's 2410 files, 196 s: row 4131)."""
    import fsspec

    url = written("opened")
    fsspec.register_implementation("opening", Opening, clobber=True)
    Opening.opened.clear()
    stream = compile(Pipeline(Files(url.replace("memory://", "opening://", 1), format="parquet")).batch(2),
                     read="streamed", loading=READ, seed=0).train(DataPartition())
    try:
        first = next(stream)
        assert len(ids([first])) == 2
        assert len(set(Opening.opened)) == 1, sorted(set(Opening.opened))
    finally:
        stream.close()


def test_a_streamed_parquet_file_read_by_more_shares_than_files_places_each_record():
    """A stream of a Parquet store of one file, read by two shares, reads its row groups as its shards, each
    record numbered by its place in the store (`map_with_index`) whatever share reads it, as a read of row
    groups numbered them (review of row 4131)."""
    root = Store("memory://parquet-files-placed")
    sink = pa.BufferOutputStream()
    pq.write_table(pa.Table.from_pylist([{"id": row} for row in range(GROUPS * ROWS)]), sink,
                   row_group_size=ROWS)
    root.child("part-00.parquet").write(sink.getvalue().to_pybytes())
    # The batch size is global: four rows give each of the two shares two.
    chain = Pipeline(Files(root.url, format="parquet")).map_with_index(
        lambda index, row: {**row, "place": index}, identity="place@1").batch(4)
    read = compile(chain, read="streamed", loading=READ, epochs=1)
    placed = []
    for share in range(2):
        with contextlib.closing(read.train(DataPartition(share, 2))) as stream:
            mine = [(int(batch["id"][at]), int(batch["place"][at])) for batch in stream for at in range(2)]
            assert len(mine) == (2 - share) * ROWS
            placed += mine
    assert sorted(placed) == [(row, row) for row in range(GROUPS * ROWS)]


def test_a_concatenation_of_parquet_files_reads_through_more_shares_than_files():
    """A concatenation of two Parquet stores of one file each, read by four shares, reads their row groups as
    its shards, each record once, as each store alone would (review of row 4131)."""
    stores = []
    for number in range(2):
        root = Store(f"memory://parquet-files-joined-{number}")
        sink = pa.BufferOutputStream()
        rows = [{"id": number * 100 + row} for row in range(GROUPS * ROWS)]
        pq.write_table(pa.Table.from_pylist(rows), sink, row_group_size=ROWS)
        root.child("part-00.parquet").write(sink.getvalue().to_pybytes())
        stores.append(Files(root.url, format="parquet"))
    # A batch of four, one row of it each share's.
    read = compile(Pipeline(Concatenate(tuple(stores))).batch(4), read="streamed", loading=READ, epochs=1)
    seen = []
    for share in range(4):
        with contextlib.closing(read.train(DataPartition(share, 4))) as stream:
            seen += ids(stream)
    assert sorted(seen) == [number * 100 + row for number in range(2) for row in range(GROUPS * ROWS)]


def test_an_endless_stream_of_parquet_files_that_hold_no_row_is_refused():
    """An endless stream of a Parquet store whose files hold no row is refused as it reads, as a store whose
    shards state they hold none is, where it would read nothing forever (review of row 4131)."""
    root = Store("memory://parquet-files-empty")
    for number in range(3):
        sink = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist([], schema=pa.schema([("id", pa.int64())])), sink)
        root.child(f"part-{number:02d}.parquet").write(sink.getvalue().to_pybytes())
    with pytest.raises(ValueError):
        stream = compile(Pipeline(Files(root.url, format="parquet")).repeat().batch(2), read="streamed",
                         loading=READ).train(DataPartition())
        try:
            next(stream)
        finally:
            stream.close()


def test_a_published_parquet_stream_names_its_rows_by_its_files_counts():
    """A cache filled from a stream of a Parquet store publishes its rows named by its files and their counts
    read off their footers, reading no file's rows again to name them: each byte of a file's first row group
    is read once, by the stream, where a footer's read (Arrow's 64 KiB prefetch from the file's end) reaches
    none of it, the group lying more than that before the end (review of row 4131)."""
    import io
    from collections import Counter
    from uuid import uuid4

    import fsspec

    from dew.data.cache import Cache
    from dew.data.compile import iterate, publish

    first_group: dict[str, range] = {}
    read: Counter[str] = Counter()

    class Counted(io.BytesIO):
        """A file's bytes, counting those read of its first row group."""

        def __init__(self, path: str, payload: bytes):
            super().__init__(payload)
            self.path = path

        def _counted(self, start: int, count: int) -> None:
            group = first_group.get(self.path, range(0))
            read[self.path] += max(0, min(start + count, group.stop) - max(start, group.start))

        def read(self, size=-1):
            start = self.tell()
            chunk = super().read(size)
            self._counted(start, len(chunk))
            return chunk

        def readinto(self, buffer):
            start = self.tell()
            count = super().readinto(buffer)
            self._counted(start, count)
            return count

    class Counting(MemoryFileSystem):
        """Memory's files, each opened for reading as a `Counted`."""

        protocol = "counted"

        @classmethod
        def _strip_protocol(cls, path):
            return super()._strip_protocol(str(path).replace("counted://", "memory://", 1))

        def _open(self, path, mode="rb", **kwargs):
            opened = super()._open(path, mode, **kwargs)
            return Counted(self._strip_protocol(path), opened.getvalue()) if mode == "rb" else opened

    fsspec.register_implementation("counted", Counting, clobber=True)
    root = Store(f"counted://parquet-files-published-{uuid4().hex}")
    blobs = np.random.default_rng(0)
    for number in range(FILES):
        start = number * GROUPS * ROWS
        sink = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist([{"id": start + row, "blob": blobs.bytes(40_000)}
                                             for row in range(GROUPS * ROWS)]), sink, row_group_size=ROWS)
        payload = sink.getvalue().to_pybytes()
        group = pq.read_metadata(pa.BufferReader(payload)).row_group(0)
        chunks = [group.column(column) for column in range(group.num_columns)]
        begins = [min(offset for offset in (chunk.dictionary_page_offset, chunk.data_page_offset)
                      if offset is not None) for chunk in chunks]
        spans = range(min(begins), max(begin + chunk.total_compressed_size
                                       for begin, chunk in zip(begins, chunks, strict=True)))
        assert len(payload) - spans.stop > 64 * 1024
        child = root.child(f"part-{number:02d}.parquet")
        first_group[Counting._strip_protocol(child.url)] = spans
        child.write(payload)
    tagged = Pipeline(Files(root.url, format="parquet")).map(lambda row: {**row, "tag": row["id"] * 10},
                                                             identity="tag@1")
    cache = Cache(f"memory://parquet-files-published-cache-{uuid4().hex}")
    published = publish(tagged, cache, read="streamed")
    assert dict(read) == {path: len(spans) for path, spans in first_group.items()}
    rows = sorted((int(row["id"]), int(row["tag"])) for row in iterate(Pipeline(published.source()),
                                                                       read="indexed"))
    assert rows == [(row, row * 10) for row in range(FILES * GROUPS * ROWS)]


@pytest.mark.parametrize("stores", [1, 2], ids=["one store", "two concatenated"])
def test_a_parquet_stream_read_by_more_shares_than_files_publishes_its_fill(tmp_path, stores):
    """A cached stream of Parquet stores of one file each, alone or concatenated, read whole by more shares
    than files, fills them by their row groups and publishes them as the stores' own shards
    (`ShardManifest.parts`), so a later read of them through the cache reads the generation back, running
    no step, where it refilled every run (train 654's review, row 4581; a concatenation's, train 666's,
    row 4656)."""
    from test_data_cache import Offset

    from dew.data.cache import Cache
    from dew.data.compile import iterate

    def files() -> list[Files]:
        made = []
        for store in range(stores):
            root = tmp_path / f"store{store}"
            if not root.is_dir():
                root.mkdir()
                pq.write_table(pa.Table.from_pylist([{"id": store * GROUPS * ROWS + row}
                                                     for row in range(GROUPS * ROWS)]),
                               root / "part-00.parquet", row_group_size=ROWS)
            made.append(Files(str(root), format="parquet"))
        return made

    def store():
        held = files()
        return held[0] if stores == 1 else Concatenate(tuple(held))

    total = stores * GROUPS * ROWS
    cache = Cache(str(tmp_path / "cache"))
    filled, reading = Offset(10), Offset(10)
    read = compile(Pipeline(store()).map(filled).cache(cache).batch(4), read="streamed", loading=READ,
                   epochs=1)
    read_ids = []
    shares = 2 * stores
    for share in range(shares):
        with contextlib.closing(read.train(DataPartition(share, shares))) as stream:
            read_ids += ids(stream)
    assert sorted(read_ids) == list(range(total))
    rows = iterate(Pipeline(store()).map(reading).cache(cache), read="streamed")
    assert sorted(int(row["value"]) for row in rows) == [row + 10 for row in range(total)]
    assert sorted(filled.calls) == list(range(total)) and reading.calls == []


def test_a_parquet_store_reads_each_footer_once_however_many_reads_count_its_rows():
    """Every read that counts a streamed Parquet store's rows (a bound, a placed read, a pass's count, a
    publication: `ShardManifest.sized`) reads each file's footer once for the store, the first: the counts
    are the store's, kept for the reads after (train 654's review, row 4582)."""
    import fsspec

    url = written("counted-once").replace("memory://", "opening://", 1)
    fsspec.register_implementation("opening", Opening, clobber=True)
    Opening.opened.clear()
    store = Files(url, format="parquet")
    first = store.manifest().sized(2)
    opened = len(Opening.opened)
    again = store.manifest().sized(2)
    counts = [GROUPS * ROWS] * FILES
    assert [shard.rows for shard in first.shards] == [shard.rows for shard in again.shards] == counts
    assert len(Opening.opened) == opened and len(set(Opening.opened)) == FILES


@pytest.mark.parametrize("read", ["streamed", "indexed"])
def test_a_parquet_records_values_are_arrows_python_values_which_a_step_extends(read):
    """A Parquet record's values are Arrow's Python values of them (`pa.Table.to_pylist`'s), of the same
    types, a list of numbers (a document's token ids) among them read off its buffer (row 16800) and a list
    still, read by the stream and by index alike: a step adding an end to it (`row["tokens"] + [0]`)
    extends it, where an array of them added the end to every number (row 19534); a list that holds a
    null, an absent list, a list of strings and a single value as well."""
    from dew.data.compile import iterate

    root = Store(f"memory://parquet-files-values-{read}")
    table = pa.table({"tokens": pa.array([[3, 1, 4], [], [1, 5, 9, 2]], pa.list_(pa.int32())),
                      "scores": pa.array([[0.5], [1.5, 2.5], [3.5]], pa.list_(pa.float32())),
                      "gaps": pa.array([[1, None], [2], None], pa.list_(pa.int64())),
                      "tags": pa.array([["a"], ["b", "c"], []], pa.list_(pa.string())),
                      "id": pa.array([7, 8, 9], pa.int64())})
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, row_group_size=2)
    root.child("part-00.parquet").write(sink.getvalue().to_pybytes())

    def ended(row):
        return {**row, "ended": row["tokens"] + [0]}

    rows = sorted(iterate(Pipeline(Files(root.url, format="parquet")).map(ended, identity="ended@1"),
                          read=read), key=lambda row: row["id"])
    expected = [{**row, "ended": [*row["tokens"], 0]} for row in table.to_pylist()]

    def typed(value):
        return [typed(each) for each in value] if isinstance(value, list) else (type(value), value)

    assert [{name: typed(value) for name, value in row.items()} for row in rows] == [
        {name: typed(value) for name, value in row.items()} for row in expected]


def test_a_read_of_a_tables_row_copies_none_of_its_columns_whole():
    """A row of a table its read gave chunk by chunk (an Arrow file's record batches, `_TableRows`) is read
    off its chunk, its value Arrow's: no column of the table is copied whole to read it (row 19532: every
    column's chunks were combined as the table opened, a copy of the whole piece to read one row)."""
    from dew.data.sources.files import _TableRows

    chunks = [pa.table({"tokens": pa.array([list(range(chunk, chunk + 512))] * 64, pa.list_(pa.int64())),
                        "text": pa.array([f"document {chunk}-{row} " * 16 for row in range(64)])})
              for chunk in range(8)]
    table = pa.concat_tables(chunks)
    before = pa.total_allocated_bytes()
    rows = _TableRows(table)
    assert rows[5 * 64 + 3] == table.slice(5 * 64 + 3, 1).to_pylist()[0]
    assert pa.total_allocated_bytes() - before < table.nbytes // 8


class Reading(MemoryFileSystem):
    """Memory's files, the bytes each read of them takes counted by file (`read`)."""

    protocol = "reading"
    read: ClassVar[Counter[str]] = Counter()

    @classmethod
    def _strip_protocol(cls, path):
        return super()._strip_protocol(str(path).replace("reading://", "memory://", 1))

    def _open(self, path, mode="rb", **kwargs):
        opened = super()._open(path, mode, **kwargs)
        if mode != "rb":
            return opened
        name = self._strip_protocol(path)

        class Counted(io.BytesIO):
            def read(self, size=-1):
                chunk = super().read(size)
                Reading.read[name] += len(chunk)
                return chunk

            def readinto(self, buffer):
                count = super().readinto(buffer)
                Reading.read[name] += count
                return count

        return Counted(opened.getvalue())


@pytest.mark.parametrize("budget", [1, 64], ids=["a 1 MiB budget", "a 64 MiB budget"])
def test_a_whole_shuffle_of_a_parquet_store_read_by_index_reads_each_row_group_once(budget):
    """A Parquet store read by index in a whole shuffle (`shuffle(seed=)`), nearly every record from a row
    group other than its predecessor's, reads its files' bytes about once over a pass where its loading's
    memory budget (`Loading.ram_budget_mb`, its tables' share `Loading.tables_share`) holds their tables:
    its process keeps the tables it decoded, the least lately read giving way past that share
    (`files._HeldTables`), where it kept one and decoded nearly every record's row group again (row 16800:
    81 row groups for 90 shuffled conversations); a budget holding a third of them reads them again, the
    budget its loading states and no other (its train's review: a worker's share ignored it)."""
    fsspec.register_implementation("reading", Reading, clobber=True)
    root = Store(f"reading://parquet-files-shuffled-{uuid4().hex}")
    blobs, stored = np.random.default_rng(16800), 0
    for number in range(FILES):
        sink = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist([{"id": number * GROUPS * ROWS + row, "blob": blobs.bytes(40_000)}
                                             for row in range(GROUPS * ROWS)]), sink, row_group_size=ROWS)
        payload = sink.getvalue().to_pybytes()
        stored += len(payload)
        root.child(f"part-{number:02d}.parquet").write(payload)
    Reading.read.clear()
    loading = Loading(workers=0, threads=1, read_buffer=1, worker_buffer=1, ram_budget_mb=budget)
    data = compile(Pipeline(Files(root.url, format="parquet")).shuffle(seed=0).batch(ROWS), read="indexed",
                   loading=loading)
    seen = ids(itertools.islice(data.train(DataPartition()), FILES * GROUPS))
    assert sorted(seen) == list(range(FILES * GROUPS * ROWS))
    read = sum(Reading.read.values())
    assert (read < 2 * stored) == (budget * 2**20 > stored), (read, stored)


def test_a_parquet_read_ending_inside_its_processes_table_read_waits_on_nothing(tmp_path):
    """A read by index of a Parquet store that a collection ends while its process holds its decoded tables'
    lock, as one inside a table's read does (`files._HeldTables.table`), retires its tables taking no lock,
    and the thread goes on (its train's review: the finalizer took the lock its own thread held)."""
    import gc
    import threading

    from dew.data.sources import files

    pq.write_table(pa.table({"id": list(range(8))}), tmp_path / "part.parquet", row_group_size=4)

    read: list[int] = []

    def ended():
        records = Files(str(tmp_path), format="parquet").records("indexed")
        read.append(int(records[5]["id"]))
        with files._TABLES._lock:
            del records
            gc.collect()
        read.append(-1)

    reading = threading.Thread(target=ended, daemon=True)
    reading.start()
    reading.join(60)
    assert read == [5, -1]


def test_an_ended_parquet_read_by_index_drops_its_tables_at_once(tmp_path):
    """A read by index of a Parquet store that ends where no read holds its process's tables' lock drops its
    tables as it ends (`files._HeldTables.retired`), not at the process's next table read (its train's
    review: an in-process validation's tables stayed until training read again)."""
    import gc

    from dew.data.sources import files

    pq.write_table(pa.table({"id": list(range(8))}), tmp_path / "part.parquet", row_group_size=4)
    records = Files(str(tmp_path), format="parquet").records("indexed")
    assert isinstance(records, files._ArrowRecords)
    number = records.number

    def held() -> bool:
        return any(read == number for read, _ in files._TABLES._held)

    assert int(records[5]["id"]) == 5
    assert held()
    del records
    gc.collect()
    assert not held()
