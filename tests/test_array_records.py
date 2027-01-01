"""ArrayRecord shard readers: how many each source and the process hold open, their mirrors, and
reads in flight through eviction and close."""

import hashlib
import os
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
