"""ArrayRecord shard readers: how many each source and the process hold open, their mirrors, and
reads in flight through eviction and close."""

import hashlib
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import psutil
import pytest

from dew.data.dataset import Loading
from dew.data.storage import Store


@pytest.fixture
def arrayrecord_paths(tmp_path):
    from array_record.python.array_record_module import ArrayRecordWriter

    paths = tuple(str(tmp_path / f"{shard}.array_record") for shard in range(Loading().threads + 1))
    for shard, path in enumerate(paths):
        writer = ArrayRecordWriter(path, "group_size:1")
        for index in range(8):
            writer.write(f"{shard}:{index}".encode())
        writer.close()
    return paths


def test_arrayrecord_sources_hold_their_readers_open_within_one_bound_together(arrayrecord_paths):
    """A run of more ArrayRecord sources than Loading's read threads, one file each, as a mixture of
    hundreds reads them: each read in turn, the process holds at most as many files open as one
    source may, the least recent closed as another opens (row 2016). Before, each source kept its own
    readers, every file it had read held open."""
    from dew.data.sources.records import ArrayRecords

    real = {os.path.realpath(path) for path in arrayrecord_paths}
    sources = [ArrayRecords((path,), counts=(8,)) for path in arrayrecord_paths]

    def held() -> int:
        return sum(opened.path in real for opened in psutil.Process().open_files())
    try:
        for source in sources:
            assert source[0] is not None
        assert held() <= Loading().threads < len(sources)
    finally:
        for source in sources:
            source.close()


def test_a_reader_falling_idle_past_the_bound_is_closed_as_its_read_drains(arrayrecord_paths, monkeypatch):
    """A read in flight on the first of more sources than Loading's read threads while every other is
    read in turn: the others' readers fill the bound idle, and as the first's read drains its reader
    is the one past it, closed then, not held until another source opens (row 2016)."""
    import grain.python as grain

    from dew.data.sources.records import ArrayRecords

    real = {os.path.realpath(path) for path in arrayrecord_paths}
    sources = [ArrayRecords((path,), counts=(8,)) for path in arrayrecord_paths]
    entered, released = threading.Event(), threading.Event()
    underlying_read = grain.ArrayRecordDataSource.__getitem__
    first = os.path.realpath(arrayrecord_paths[0])

    def blocked_read(reader, index):
        if index == 1 and any(os.path.realpath(path) == first for path in reader._paths):
            entered.set()
            assert released.wait(timeout=30)
        return underlying_read(reader, index)

    monkeypatch.setattr(grain.ArrayRecordDataSource, "__getitem__", blocked_read)
    try:
        assert sources[0][0] is not None
        with ThreadPoolExecutor(1) as pool:
            pending = pool.submit(sources[0].__getitem__, 1)
            assert entered.wait(timeout=30)
            for source in sources[1:]:
                assert source[0] is not None
            released.set()
            assert pending.result(timeout=30) is not None
        assert sum(opened.path in real for opened in psutil.Process().open_files()) <= Loading().threads
    finally:
        released.set()
        for source in sources:
            source.close()


def test_a_read_past_the_bound_never_waits_on_another_source_opening_a_shard(arrayrecord_paths):
    """A source opening a shard holds its own lock while it opens (a remote shard downloads). A read
    of another source that leaves the process past its idle bound trims without waiting on it: it
    passes the opening source over and returns, and the bound holds once that source's read drains
    (row 2046). Before, the trim took every source's lock in turn and waited on the open."""
    from dew.data.sources.records import ArrayRecords, ShardReaders

    real = {os.path.realpath(path) for path in arrayrecord_paths}
    opening, released = threading.Event(), threading.Event()

    def opened(path: str) -> ArrayRecords:
        return ArrayRecords((path,), counts=(8,))

    def slow(path: str) -> ArrayRecords:
        # The open a remote shard waits on, held until the test lets it finish.
        opening.set()
        released.wait()
        return opened(path)

    held = [ShardReaders(opened) for _ in arrayrecord_paths[:-1]]
    late, again = ShardReaders(slow), ShardReaders(opened)
    try:
        for readers, path in zip(held, arrayrecord_paths, strict=False):
            assert readers.read(path, 0) is not None
        with ThreadPoolExecutor(2) as pool:
            pending = pool.submit(late.read, arrayrecord_paths[-1], 0)
            # The open is let go before the pool shuts down, which waits on it, whatever fails here.
            try:
                opening.wait()
                answered = pool.submit(again.read, arrayrecord_paths[0], 1)
                assert answered.result() is not None and not pending.done()
            finally:
                released.set()
            assert pending.result() is not None
        assert sum(opened.path in real for opened in psutil.Process().open_files()) <= Loading().threads
    finally:
        released.set()
        for readers in (*held, late, again):
            readers.close()


def watched(opened: list, slow: tuple[threading.Event, threading.Event] | None = None):
    """Opens a shard's reader that says whether it is closed; the one made `slow` closes only once
    let."""
    from dew.data.sources.records import ArrayRecords

    class Watched(ArrayRecords):
        closed = False

        def close(self) -> None:
            if slow is not None:
                closing, released = slow
                closing.set()
                released.wait()
            super().close()
            self.closed = True

    def opening(path: str) -> ArrayRecords:
        # Read by its own file reader: no shard registry of its own counts towards the bound.
        reader = Watched((path,))
        opened.append(reader)
        return reader

    return opening


def test_a_trim_asked_for_while_another_trims_is_made_before_the_trimmer_lets_go(arrayrecord_paths):
    """A read that leaves the process past its idle bound while another read's trim is closing a
    reader asks that trim to go again, which it does before it lets go: once both reads are done the
    process holds no more idle readers than the bound (row 2059)."""
    from dew.data.sources.records import ShardReaders

    bound, opened = Loading().threads, []
    closing, released = threading.Event(), threading.Event()
    first = ShardReaders(watched(opened, (closing, released)))
    sources = [first, *(ShardReaders(watched(opened)) for _ in range(bound + 1))]
    path = arrayrecord_paths[0]
    try:
        for readers in sources[:bound]:
            assert readers.read(path, 0) == b"0:0"
        with ThreadPoolExecutor(1) as pool:
            # Past the bound: this read's trim closes the first source's reader, the least recent.
            trimming = pool.submit(sources[bound].read, path, 0)
            # The close is let go before the pool shuts down, which waits on it, whatever fails here.
            try:
                closing.wait()
                assert sources[bound + 1].read(path, 0) == b"0:0"
            finally:
                released.set()
            assert trimming.result() == b"0:0"
        assert sum(not reader.closed for reader in opened) <= bound
    finally:
        released.set()
        for readers in sources:
            readers.close()


def test_an_indexed_read_of_shards_declared_off_gcs_reads_each_from_its_checked_copy(arrayrecord_paths):
    """ArrayRecord shards held in a store ArrayRecord's reader cannot open (here memory://, as an S3 or
    HTTP store), read by index: refused where nothing states them, and read from a checked copy on this
    host where their producer declared each one's bytes and checksum (row 9052: an indexed read was refused
    off GCS unless the shards belonged to a committed directory)."""
    from dew.data import Files

    root = f"memory://declared-{uuid4().hex}"
    urls, declared = [], {}
    for at, path in enumerate(arrayrecord_paths):
        data = Path(path).read_bytes()
        url = f"{root}/part-{at}.array_record"
        fs, held = Store(url).resolve()
        with fs.open(held, "wb") as written:
            written.write(data)
        urls.append(url)
        declared[url] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    assert not Files(tuple(urls), format="array_record").supports("indexed")
    files = Files(tuple(urls), format="array_record", file_info=declared)
    assert files.supports("indexed")
    from dew.data.sources.records import ArrayRecords

    expected = [ArrayRecords((path,))[index] for path in arrayrecord_paths
                for index in range(len(ArrayRecords((path,))))]
    rows = files.records("indexed")
    assert [rows[index] for index in range(len(rows))] == expected
