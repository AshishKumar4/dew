"""URL fetches use the ordinary pipeline worker and rejection paths."""

import collections
import os
import subprocess
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from process_support import serving

from dew.data import Loading, Memory, Rejected, images
from dew.data.compile import compile, iterate
from dew.data.concurrent import Pool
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


def _on_white(rgba: np.ndarray) -> np.ndarray:
    """img2dataset's alpha matting: c * a / 255 + 255 - a, rounded, in float64."""
    alpha = rgba[..., 3:].astype(np.float64)
    return np.rint(rgba[..., :3] * alpha / 255 + 255 - alpha).astype(np.uint8)


@pytest.mark.parametrize("pixels", [
    pytest.param(np.random.RandomState(0).randint(0, 256, (48, 40), np.uint8), id="grayscale"),
    pytest.param(np.random.RandomState(0).randint(0, 256, (48, 40, 4), np.uint8), id="rgba"),
])
def test_a_fetched_grey_or_transparent_image_is_kept_as_rgb(tmp_path, pixels):
    """Grey is replicated and transparency composited onto white."""
    expected = np.repeat(pixels[..., None], 3, axis=-1) if pixels.ndim == 2 else _on_white(pixels)
    path = tmp_path / "pixels.png"
    Image.fromarray(pixels).save(path)
    fetched = Fetch(output="image")({"url": path.as_uri()})
    assert not isinstance(fetched, Rejected)
    decoded = DecodeImage("image").map(fetched)
    assert not isinstance(decoded, Rejected)
    np.testing.assert_array_equal(decoded["image"], expected)
    assert images.MinSide(32)(decoded) and not_elongated(decoded) and not_flat(decoded)
    assert Resize(64).map(decoded)["image"].shape == (64, 64, 3)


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


@pytest.mark.parametrize("threads", [1, 8], ids=["fewer read threads", "more read threads"])
@pytest.mark.parametrize("read", ["indexed", "memory"])
def test_a_cached_fetch_with_threads_of_its_own_fetches_that_many_at_once(tmp_path, read, threads):
    """A fetch given four threads of its own before a cache, and another given two after it, each
    fetches as many urls at once as it was given whatever the read's threads, and the run reads
    what the uncached chain reads. Each run reads from a server of its own, so what it counts is
    its own fetches alone."""

    def ids(cache):
        handle = Slow(sides=True, hold={"before": 4, "after": 2})
        with serving(handle) as address:
            urls = [{"url": f"http://{address}/before/{index}", "id": index} for index in range(12)]
            catalog = Memory(urls)
            fetched = Pipeline(catalog).filter_map(images.fetch(to="bytes", threads=4))
            cached = fetched if cache is None else fetched.cache(cache)
            again = cached.map(Again(address)).filter_map(images.fetch("again", to="later", threads=2))
            loading = Loading(workers=0, threads=threads, read_buffer=threads)
            reader = compile(again.repeat(1).batch(3), read=read, loading=loading).train(DataPartition())
            try:
                # Each body is its url's path, the same from either server.
                read_ids = [[(int(row), bytes(later))
                             for row, later in zip(batch["id"], batch["later"], strict=True)]
                            for batch in reader]
            finally:
                reader.close()
        assert handle.most == {"before": 4, "after": 2}
        return read_ids

    assert ids(str(tmp_path / "cache")) == ids(None)


@dataclass(frozen=True)
class Again:
    """Gives a fetched record a second url, served after the cache."""

    address: str
    identity = "again@1"

    def __call__(self, row):
        return {**row, "again": f"http://{self.address}/after/{int(row['id'])}"}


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


def test_a_fetch_on_a_second_io_loop_reads_with_that_loops_own_session():
    """A process can run two of fsspec's IO loops: two threads taking its lazily made lock at once each
    start one, and a forked process starts its own (fsspec's `reset_lock`), its first loop running on
    (row 1942). A fetch on the second reads its url through that loop's own session, where fsspec's
    instance cache, which tells running loops apart by nothing, hands it the first loop's."""
    from fsspec.asyn import get_loop, reset_lock

    body = b"x" * 64

    def handle(request):
        request.send_response(200)
        request.send_header("Content-Length", str(len(body)))
        request.end_headers()
        request.wfile.write(body)

    with serving(handle) as address:
        fetch = Fetch(max_bytes=len(body))
        first = fetch({"url": f"http://{address}/first"})
        before = get_loop()
        reset_lock()
        second = fetch({"url": f"http://{address}/second"})
        assert get_loop() is not before and before.is_running()
    assert not isinstance(first, Rejected) and not isinstance(second, Rejected)
    assert first["bytes"] == second["bytes"] == body


def rejected(stream) -> dict[str, float]:
    """The dropped records of a reader or a loader by reason, as a run logs them."""
    return {key.rsplit("/", 1)[1]: count for key, count in stream.statistics().items()
            if key.startswith("data/rejected/") and count}


def not_elongated(element) -> bool:
    """Whether an image is at most 2.4 times as long as wide."""
    shorter, longer = sorted(np.shape(element["image"])[-3:-1])
    return longer <= 2.4 * shorter


def not_flat(element) -> bool:
    """Whether an image holds more than one value."""
    pixels = np.asarray(element["image"])
    return bool(pixels.min() != pixels.max())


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


@pytest.mark.parametrize("read", ["streamed", "indexed", "memory"])
def test_a_stage_on_processes_before_a_cache_is_refused_and_one_on_threads_fills_it(tmp_path, read):
    """A stage declaring processes before a cache is refused as the read is compiled: a cache fills in its
    reading process, writing each input as its steps make it, so the processes would be unread; after the
    cache it reads. One declaring threads, which run in the reading process, fills the cache there, several
    inputs at once, a streamed read's fill among them (train 977's review, F4). The
    fill ran the step in the reading process, the declared pool unread (the head review of theme 16, F5),
    and then threads were refused too (train 967's review, F5)."""
    catalog = Memory([{"id": index} for index in range(9)], shard_rows=9)

    def first(chain):
        reader = compile(chain.batch(3), read=read, loading=READ).train(DataPartition())
        try:
            return next(reader)
        finally:
            reader.close()

    with pytest.raises(ValueError):
        compile(Pipeline(catalog).map(ran_where, pool="processes", identity="ran_where@1")
                .cache(str(tmp_path / "a")).batch(3), read=read, loading=READ)
    after = first(Pipeline(catalog).cache(str(tmp_path / "b")).map(ran_where, pool="processes"))
    assert [int(value) for value in after["id"]] == [0, 1, 2]
    ACTIVE.update(now=0, most=0)
    filled = first(Pipeline(catalog).map(overlapping, pool="threads", identity="overlapping@1")
                   .cache(str(tmp_path / "c")))
    assert [int(value) for value in filled["id"]] == [0, 1, 2]
    assert all(int(pid) == os.getpid() for pid in filled["pid"])
    # Several inputs filled at once, as the declared threads run them, where one thread read each in turn.
    assert ACTIVE["most"] > 1


ACTIVE = {"now": 0, "most": 0}
"""How many `overlapping` steps run at once in this process, and the most that ran at once."""
ACTIVE_LOCK = threading.Lock()


def overlapping(row: Mapping) -> dict:
    """The record beside its process, counted among the steps running at once (`ACTIVE`) while it waits a
    moment, as a step that waits on IO does."""
    with ACTIVE_LOCK:
        ACTIVE["now"] += 1
        ACTIVE["most"] = max(ACTIVE["most"], ACTIVE["now"])
    time.sleep(0.2)
    with ACTIVE_LOCK:
        ACTIVE["now"] -= 1
    return {**row, "pid": os.getpid()}


def first_where(row: Mapping) -> dict:
    """The record beside the process its first step ran in."""
    return {**row, "first": os.getpid()}


def second_where(row: Mapping) -> dict:
    """The record beside the process its second step ran in."""
    return {**row, "second": os.getpid()}


@pytest.mark.parametrize("read", ["streamed", "indexed"])
def test_adjacent_stages_declaring_one_pool_run_each_record_on_one_process_of_one_pool(read):
    """Two adjacent stages declaring processes run as one run on one pool: each record crosses to a process
    once and both steps run there, and the read delivers the records in their order. Each stage ran on a
    pool of its own, a record crossing processes once a step (train 967's review, F4)."""
    catalog = Memory([{"id": index} for index in range(12)], shard_rows=12)
    chain = Pipeline(catalog).map(first_where, pool="processes").map(second_where, pool="processes")
    reader = compile(chain.batch(3), read=read, loading=READ).train(DataPartition())
    try:
        batches = [next(reader) for _ in range(4)]
    finally:
        reader.close()
    assert [int(value) for batch in batches for value in batch["id"]] == list(range(12))
    assert all(int(first) == int(second) != os.getpid() for batch in batches
               for first, second in zip(batch["first"], batch["second"], strict=True))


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


def test_a_process_stage_hands_each_process_its_step_once():
    """A stage declaring processes hands each process its step once, as the process starts, and each record
    alone after: every record's process rebuilt the step once. The step was pickled with every record and
    rebuilt for each (train 967's review, F3)."""
    # Many records a process, whatever the host's count of processes, so each process is handed several.
    count = 8 * Pool.declared("processes").size
    rows = list(iterate(Pipeline(Memory([{"id": index} for index in range(count)])).map(BuiltOnce(),
                                                                                        pool="processes")))
    assert [int(row["id"]) for row in rows] == list(range(count))
    assert {int(row["built"]) for row in rows} == {1}
    assert all(int(row["pid"]) != os.getpid() for row in rows)


DECLARED_IN_MAIN = """import multiprocessing

from dew.data.pipeline import Pipeline
from dew.data.sources import Memory


def step(row):
    return row


try:
    Pipeline(Memory([{"id": 0}])).map(step, pool="processes")
except ValueError:
    print("refused")
Pipeline(Memory([{"id": 0}])).map(step, pool="threads")
print("threads")
# The declaration fixed no start method, which the process may still choose.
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


def test_a_process_stage_no_process_can_rebuild_is_refused_and_a_lost_record_raises(tmp_path):
    """A step defined in a `__main__` no process started afresh can import (`python -c`, a notebook's cell)
    is refused on processes as it is declared, and read on threads; and a record whose process dies raises
    in the read, never waits. Such a step passed the declaration, its process died unpickling it and the
    read waited forever (train 967's review, F1); and the declaration leaves the process's start method
    unchosen, which asking spawn chose (train 977's review, F3)."""
    declared = subprocess.run([sys.executable, "-c", DECLARED_IN_MAIN], capture_output=True, text=True,
                              check=False, timeout=300)
    assert declared.returncode == 0, declared.stderr[-3000:]
    assert declared.stdout.split() == ["refused", "threads", "chosen"]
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
