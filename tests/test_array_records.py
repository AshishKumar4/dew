"""ArrayRecord shard readers: how many each source and the process hold open, their mirrors, and
reads in flight through eviction and close."""

import os

import psutil
import pytest

from dew.data.dataset import Loading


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
