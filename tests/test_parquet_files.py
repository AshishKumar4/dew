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
