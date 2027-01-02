"""URL fetches use the ordinary pipeline worker and rejection paths."""

import collections
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from process_support import serving

from dew.data import Loading, Memory, images
from dew.data.compile import compile
from dew.data.dataset import DataPartition
from dew.data.images import DecodeImage, Resize
from dew.data.pipeline import Pipeline
from dew.data.sources.urls import Fetch

READ = Loading(workers=0, threads=1, read_buffer=2, worker_buffer=1)


def catalog(root: Path, count: int = 16) -> Pipeline:
    rows = []
    for index in range(count):
        path = root / f"image-{index}.png"
        Image.fromarray(np.full((8, 8, 3), index + 1, np.uint8)).save(path)
        rows.append({"url": path.as_uri(), "caption": f"sample {index}", "label": index})
    return Pipeline(Memory(rows)).filter_map(Fetch(output="image"), DecodeImage("image")).map(Resize(8))


@pytest.mark.parametrize("read", ["indexed", "streamed", "interleaved", "memory"])
def test_a_fetch_with_threads_of_its_own_fetches_that_many_at_once_in_order_and_resumes(read):
    """A fetch given four threads of its own fetches four urls at once whatever the read's threads,
    in every read, before an interleave too; delivers the records it keeps in the order they were
    read, a gone url dropped and counted; leaves the plan as a fetch without threads makes it; a
    position saved part way restores to the same remaining records; and a closed reader leaves no
    thread of its pool running."""
    handle = Slow(gone="9", hold={"": 4})
    with serving(handle) as address:
        catalog = Memory([{"url": f"http://{address}/{index}", "id": index} for index in range(17)],
                         shard_rows=17)

        def built(threads):
            fetched = Pipeline(catalog).filter_map(images.fetch(to="bytes", threads=threads))
            chain = (fetched.interleave(1) if read == "interleaved" else fetched).batch(2)
            return compile(chain, read="streamed" if read == "interleaved" else read,
                           loading=Loading(workers=0, threads=1, read_buffer=1))

        data = built(4)
        assert data.plan.identity() == built(None).plan.identity()
        reader = data.train(DataPartition())
        try:
            first = [next(reader) for _ in range(3)]
            saved = reader.get_state()
            rest = [next(reader) for _ in range(5)]
        finally:
            reader.close()
        # The loader's counts, which every read keeps (a memory read's as it reads its source).
        dropped = rejected(data)
        assert not [thread for thread in threading.enumerate() if thread.name.startswith("dew-step")]
        resumed = data.train(DataPartition())
        try:
            resumed.set_state(saved)
            again = [next(resumed) for _ in range(5)]
        finally:
            resumed.close()
    assert handle.most == {"": 4}
    kept = [index for index in range(17) if index != 9]
    assert [int(value) for batch in [*first, *rest] for value in batch["id"]] == kept
    assert dropped == {"http_404": 1}
    assert [bytes(value) for batch in rest for value in batch["bytes"]] == [
        f"/{index}".encode() for index in kept[6:]]
    assert [[int(value) for value in batch["id"]] for batch in again] == [
        [int(value) for value in batch["id"]] for batch in rest]


class Slow:
    """A server's answer to each GET: its path, after a pause, or 404 for the path `gone`; it counts
    the requests in flight, by their path's first part where it reads `sides`, and the most at once.
    A request is in flight from its arrival until its answer starts, so a client that has its answer
    and asks again is never counted twice, however late its handler's thread finishes.

    Each side's first `hold[side]` requests are answered only once that many are in flight together,
    so a client that fetches that many at once is seen to, however loaded the machine that runs it:
    one that fetched fewer would leave them waiting until its own fetch timeout dropped them. The
    most at once is then exactly what the client fetches together, never more."""

    def __init__(self, *, gone: str | None = None, sides: bool = False,
                 hold: Mapping[str, int] | None = None):
        self.gone, self.sides, self.hold = gone, sides, dict(hold or {})
        self.lock = threading.Condition()
        self.active, self.most = collections.Counter(), collections.Counter()
        self.arrived = collections.Counter()

    def __call__(self, request):
        path = request.path.strip("/")
        if path == self.gone:
            request.send_response(404)
            request.end_headers()
            return
        side = path.split("/")[0] if self.sides else ""
        with self.lock:
            self.active[side] += 1
            self.most[side] = max(self.most[side], self.active[side])
            self.arrived[side] += 1
            held = self.hold.get(side, 0)
            if self.arrived[side] <= held:
                self.lock.notify_all()
                self.lock.wait_for(lambda: self.arrived[side] >= held)
        time.sleep(0.2)
        with self.lock:
            self.active[side] -= 1
        body = request.path.encode()
        request.send_response(200)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)


def rejected(stream) -> dict[str, float]:
    """The dropped records of a reader or a loader by reason, as a run logs them."""
    return {key.rsplit("/", 1)[1]: count for key, count in stream.statistics().items()
            if key.startswith("data/rejected/") and count}


def ran_where(row: Mapping) -> dict:
    """The record, its id squared, beside the process and thread its step ran in."""
    where = {"pid": os.getpid(), "thread": threading.current_thread().name}
    return {**row, "square": int(row["id"]) ** 2, **where}


def _alive(pid: int) -> bool:
    """Whether process `pid` still runs."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def ran_expanded(row: Mapping) -> list[dict]:
    """The record twice, each beside where its step ran (`ran_where`)."""
    return [ran_where(row), {**ran_where(row), "id": int(row["id"]) + 1000}]


@pytest.mark.parametrize("stage", ["map", "flat_map"])
@pytest.mark.parametrize("pool", ["threads", "processes"])
@pytest.mark.parametrize("read", ["streamed", "indexed", "memory"])
def test_a_stage_declaring_its_pool_runs_there_and_reads_in_order_and_resumes(read, pool, stage):
    """A record stage declaring its pool (data.md §10's offline execution contract) runs its step there,
    on the stage's threads or in processes other than the reader's, and the read delivers what the
    in-process stage delivers, in its order, its plan the same but where an indexed read is cut per share on
    the pool's account; in a streamed or indexed read a position
    saved part way restores to the same remaining records; and a closed reader leaves no thread of its pool
    and no process (each ended as the reader closes, `Running.stop`). An indexed read on a pool read every
    record again past a restore and every share the whole order (the head review of theme 16, F1)."""
    catalog = Memory([{"id": index} for index in range(23)], shard_rows=23)

    def built(declared):
        chain = Pipeline(catalog)
        chain = (chain.map(ran_where, pool=declared) if stage == "map"
                 else chain.flat_map(ran_expanded, pool=declared))
        return compile(chain.batch(2), read=read, loading=READ)

    def ids(batches):
        return [int(value) for batch in batches for value in batch["id"]]

    data = built(pool)
    # An indexed read through a pool is cut per share, which its plan states (a one-to-one map's read is cut
    # so on the pool's account alone); any other read's plan is the same.
    assert data.plan.identity() == built(None).plan.identity() or (read, stage) == ("indexed", "map")
    plain = built(None).train(DataPartition())
    reader = data.train(DataPartition())
    try:
        expected = ids(next(plain) for _ in range(8))
        first = [next(reader) for _ in range(3)]
        saved = reader.get_state()
        rest = [next(reader) for _ in range(5)]
    finally:
        reader.close()
        plain.close()
    assert ids([*first, *rest]) == expected
    where = [(int(pid), str(thread)) for batch in [*first, *rest]
             for pid, thread in zip(batch["pid"], batch["thread"], strict=True)]
    if pool == "processes":
        assert all(pid != os.getpid() for pid, _ in where)
        assert not [pid for pid in {pid for pid, _ in where} if _alive(pid)]
    else:
        assert all(pid == os.getpid() and thread.startswith("dew-step") for pid, thread in where)
    assert not [thread for thread in threading.enumerate() if thread.name.startswith("dew-step")]
    if read != "memory":
        resumed = data.train(DataPartition())
        try:
            resumed.set_state(saved)
            assert ids(next(resumed) for _ in range(5)) == ids(rest)
        finally:
            resumed.close()


BUILT: collections.Counter[str] = collections.Counter()
"""How many times this process rebuilt a `BuiltOnce` from its pickle."""


class BuiltOnce:
    """A step that reports how many times its process rebuilt it from a pickle, beside the process."""

    def __reduce__(self):
        return rebuilt, ()

    def __call__(self, row: Mapping) -> dict:
        return {**row, "built": BUILT["step"], "pid": os.getpid()}


def rebuilt() -> BuiltOnce:
    """A `BuiltOnce` unpickled in this process, counted."""
    BUILT["step"] += 1
    return BuiltOnce()


DECLARED_IN_MAIN = """import multiprocessing
import os

from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline
from dew.data.sources import Memory

offset = 10


def step(row):
    return {"id": row["id"] + offset, "pid": os.getpid()}


chain = Pipeline(Memory([{"id": index} for index in range(4)])).map(step, pool="processes").batch(2)
reader = compile(chain, read="streamed", loading=Loading(workers=0)).train(DataPartition())
try:
    batches = [next(reader) for _ in range(2)]
finally:
    reader.close()
print(*(int(value) for batch in batches for value in batch["id"]))
print(all(int(pid) != os.getpid() for batch in batches for pid in batch["pid"]))
# Neither the declaration nor its read fixed the start method, which the process may still choose.
multiprocessing.set_start_method("spawn")
print("chosen")
"""

DIES = """import os


def dies(row):
    os._exit(3)
"""

READ_DYING = """import concurrent.futures.process
import sys

sys.path.insert(0, sys.argv[1])
from dying import dies

from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline
from dew.data.sources import Memory

chain = Pipeline(Memory([{"id": index} for index in range(4)])).map(dies, pool="processes").batch(2)
reader = compile(chain, read="streamed", loading=Loading(workers=0)).train(DataPartition())
try:
    next(reader)
except concurrent.futures.process.BrokenProcessPool:
    print("raised")
finally:
    reader.close()
"""


def test_a_process_stage_of_a_main_no_process_can_import_runs_and_a_lost_record_raises(tmp_path):
    """A step defined in a `__main__` no process started afresh can import (`python -c`, a notebook's cell)
    runs on processes, handed to them as a loading worker is, by value with what it reads; and a record
    whose process dies raises in the read, never waits. Such a step was refused as it was declared, though
    a loading worker ran it; and the process's start method stays unchosen, which asking spawn once chose."""
    declared = subprocess.run([sys.executable, "-c", DECLARED_IN_MAIN], capture_output=True, text=True,
                              check=False, timeout=300)
    assert declared.returncode == 0, declared.stderr[-3000:]
    assert declared.stdout.split() == ["10", "11", "12", "13", "True", "chosen"]
    (tmp_path / "dying.py").write_text(DIES)
    read = subprocess.run([sys.executable, "-c", READ_DYING, str(tmp_path)], capture_output=True, text=True,
                          check=False, timeout=300)
    assert read.returncode == 0, read.stderr[-3000:]
    assert read.stdout.split()[-1:] == ["raised"]


def test_an_elastic_read_runs_a_pooled_map_on_its_pool():
    """An elastic read's map on processes runs on its pool, in processes other than the reader's, and the
    read delivers what the in-process map delivers. The elastic read ran a trailing map inline in its
    reader, the declared pool unread (the head review of theme 16, F4)."""
    catalog = Memory([{"id": index} for index in range(8)], shard_rows=8)

    def reader(pool):
        chain = Pipeline(catalog).map(ran_where, pool=pool).batch(2).elastic()
        return compile(chain, read="streamed", loading=READ).train(DataPartition())

    pooled, plain = reader("processes"), reader(None)
    try:
        batches, expected = [next(pooled) for _ in range(3)], [next(plain) for _ in range(3)]
    finally:
        pooled.close()
        plain.close()
    assert [int(value) for batch in batches for value in batch["id"]] == [
        int(value) for batch in expected for value in batch["id"]]
    assert all(int(pid) != os.getpid() for batch in batches for pid in batch["pid"])
