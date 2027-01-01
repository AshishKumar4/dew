"""Owned iterator shutdown without changing which batches train or resume."""

import contextlib
import gc
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, TimingRegression as Regression
from process_support import assert_exits_cleanly, running
from recording import RecordingTracker

from dew.artifacts import Representations
from dew.data import Loading, Rejected
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loader
from dew.distributed.batches import DevicePrefetchIterator, batch_signature, shard_batch
from dew.telemetry.records import FitEnded
from dew.training import Checkpoints, MeshSpec, Trainer
from dew.training.distributed import step_reads


class Source:
    """A position-bearing stream with observable finalization and read ownership."""

    def __init__(self, end=None, failure=None, close_failure=None):
        self.position = 0
        self.end = end
        self.failure = failure
        self.close_failure = close_failure
        self.closed = threading.Event()
        self.ahead = threading.Event()
        self.owners = []

    def __iter__(self):
        return self

    def __next__(self):
        self.owners.append(threading.get_ident())
        if self.position == self.end:
            if self.failure is not None:
                raise self.failure
            raise StopIteration
        self.position += 1
        if self.position >= 3:
            self.ahead.set()
        return {"x": np.full((jax.device_count(), 3), self.position, np.float32),
                "y": np.full((jax.device_count(), 2), self.position * 2, np.float32)}

    def get_state(self):
        self.owners.append(threading.get_ident())
        return {"position": self.position}

    def set_state(self, state):
        self.owners.append(threading.get_ident())
        self.position = state["position"]

    def close(self):
        self.owners.append(threading.get_ident())
        assert not self.closed.is_set(), "source was finalized twice"
        self.closed.set()
        if self.close_failure is not None:
            raise self.close_failure


def trainer(directory=None, objective=Regression, **settings) -> Trainer:
    checkpoints = None if directory is None else Checkpoints(str(directory))
    return Trainer(objective(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints, **settings)


def loader(source, validation=None) -> Loader:
    """`source()`'s stream as a run's training data."""
    return Loader(lambda partition: source(), None if validation is None else lambda partition: validation,
                  None,
                  BATCH)


def reject_thirds(row):
    return Rejected("third") if row["i"] % 3 == 0 else row


def test_chain_statistics_count_the_records_every_worker_read():
    """Two worker processes each read part of a pass; the published counts are the pass's, every
    worker's records summed, where the first worker's once stood for all of them. A worker's
    counts are those its last row carried, so a rejection after it is not yet among them."""
    from dew.data import Memory
    from dew.data.pipeline import Pipeline

    rows = [{"i": np.int32(index)} for index in range(24)]
    chain = Pipeline(Memory(rows, shard_rows=4), name="rows").repeat(1).filter_map(reject_thirds).batch(2)
    data = compile(chain, read="streamed", loading=Loading(workers=2, threads=1, read_buffer=1,
                                                           worker_buffer=1))
    with contextlib.closing(data.train(DataPartition())) as reader:
        read = [int(value) for batch in reader for value in np.asarray(batch["i"])]
    assert sorted(read) == [index for index in range(24) if index % 3]
    published = data.statistics()
    assert published["data/rows/rows"] == len(read)
    assert published["data/rows/rows"] + published["data/rejected/rows/third"] > 16


def test_a_field_no_compiled_step_reads_stays_on_the_host():
    """Once a step of a batch's signature compiles, the prefetcher places
    only the leaves its executable kept: a field the step never reads stays a
    host array of its own, and the step runs on the batch as placed. A batch
    of a signature no step has compiled for is placed whole. A field held as
    None, as an optional part of `Coordinates` is, is no leaf to place."""
    mesh = MeshSpec().build()
    rows = jax.device_count()
    batch = {"x": np.ones((rows, 3), np.float32), "unused": np.arange(rows), "absent": None}
    # A step's arguments as the trainer's: the moving state, the frozen tree, then the batch.
    step = jax.jit(lambda state, frozen, batch, part: state + frozen + jnp.sum(batch["x"]) + part)
    first = shard_batch(mesh, batch)
    compiled = step.lower(jnp.zeros(()), jnp.zeros(()), first, jnp.int32(0)).compile()
    # The trainer publishes the mask under the placed batch's signature.
    signature = batch_signature(first)
    masks = {signature: step_reads(compiled, signature)}

    def reads(host, placed):
        return masks.get(placed)

    wider = {**batch, "x": np.ones((rows, 4), np.float32)}
    with DevicePrefetchIterator(iter([batch, wider]), mesh, reads=reads) as stream:
        placed, whole = next(stream), next(stream)
    assert isinstance(placed["x"], jax.Array) and isinstance(placed["unused"], np.ndarray)
    assert float(compiled(jnp.zeros(()), jnp.zeros(()), placed, jnp.int32(0))) == 3 * rows
    assert isinstance(whole["unused"], jax.Array)


def test_a_prefetcher_restores_reads_and_closes_its_source_on_one_thread_at_the_position_consumed():
    """Closed with batches read ahead, a prefetcher holds the position after the last batch it handed on, from
    the start or a saved position, lets its source go, and drops a failure nobody read up to."""
    for state, made, first in ((None, Source, 1), (b'{"position": 3}', Source, 4),
                               (None, lambda: Source(end=1, failure=ValueError("read ahead")), 1)):
        source = made()
        released = weakref.ref(source)
        with DevicePrefetchIterator(source, MeshSpec().build(), depth=1, source_state=state) as stream:
            np.testing.assert_array_equal(np.asarray(next(stream)["x"]), first)
            assert (source.ahead if source.end is None else source.closed).wait(5)
            stream.close()
            assert source.closed.is_set() and json.loads(stream.source_state) == {"position": first}
            assert len(set(source.owners)) == 1 and source.owners[0] != threading.get_ident()
            with pytest.raises(StopIteration):
                next(stream)
        del source
        gc.collect()
        assert released() is None


@pytest.mark.parametrize("failing", ["body", "close", "end"])
def test_a_source_that_fails_to_close_is_reported_once_beside_the_failure_before_it(failing):
    """A source's failure to close is what a read raises, at its end too, never a clean exhaustion; where the
    block failed first, its failure stands with the source's noted on it."""
    cleanup, primary = OSError("source close failed"), RuntimeError("body failed")
    source = Source(end=0 if failing == "end" else None, close_failure=cleanup)
    with (pytest.raises((RuntimeError, OSError)) as raised,
          DevicePrefetchIterator(source, MeshSpec().build()) as stream):
        next(stream)
        if failing == "body":
            raise primary
    assert raised.value is (primary if failing == "body" else cleanup)
    if failing == "body":
        assert any("source close failed" in note for note in primary.__notes__)
    stream.close()
    with pytest.raises(StopIteration):
        next(stream)


def test_repeated_bounded_fit_releases_each_source_and_reuses_checkpointer(tmp_path):
    opened, run = [], trainer(tmp_path)

    def start():
        opened.append(Source())
        return opened[-1]

    for target in (1, 3):
        assert int(run.fit(loader(start), steps=target, checkpoint_every=1).step) == target
        assert all(source.closed.is_set() for source in opened)
    _, position = run.checkpoints.restore(share=DataPartition())
    assert json.loads(position) == {"position": 3}
    run.fit(loader(start), steps=3)
    assert len(opened) == 2


def test_a_training_stream_that_runs_out_closes_and_ends_the_run_at_its_last_batch(tmp_path):
    """A stream of one batch under a run of two steps ends the run at step 1, as a run of one step would end:
    the stream closed, its final checkpoint written there with the position it stopped at, and the run's
    outcome completed."""
    source, tracker = Source(end=1), RecordingTracker()
    run = trainer(tmp_path, tracker=tracker)
    state = run.fit(loader(lambda: source), steps=2)
    assert source.closed.is_set() and int(state.step) == run.checkpoints.latest == 1
    assert json.loads(run.checkpoints.restore(share=DataPartition())[1]) == {"position": 1}
    assert [value.status for _, value in tracker.artifacts if isinstance(value, FitEnded)] == ["completed"]


@pytest.mark.parametrize("steps", [0, 2])
def test_a_metric_failure_a_run_trains_past_leaves_it_closing_the_iterators_it_owns(steps):
    """A metric's failure, which a run trains past (row 21655), leaves the run closing the iterators it owns
    as it ends: its training stream where it opened one, and its validation's on the thread that opened it."""
    train, validation = Source(), Source(end=2)

    class Evaluated(Regression):
        def evaluate(self, params, batch, step):
            return Representations(features=batch["x"], labels=jnp.zeros((8,), jnp.int32))

    class InvalidMetric:
        name, reads = "invalid", Representations

        def __call__(self, artifact, batch):
            return np.linalg.inv(artifact.features)  # Not square: a real metric failure.

        def merge(self, accumulated, contribution):
            return accumulated + contribution

        def finalize(self, accumulated):
            return float(accumulated)

    def training():
        if steps == 0:
            raise AssertionError("zero-step fit opened training")
        return train

    run = trainer(objective=Evaluated)
    run.fit(loader(training, validation), steps=steps, eval_every=1, metrics=(InvalidMetric(),))
    assert train.closed.is_set() == (steps > 0)
    assert validation.closed.is_set()
    assert validation.owners[-1] == threading.get_ident()


def test_sigint_during_fit_restoration_closes_only_after_restoration_returns(tmp_path):
    run, stopped = trainer(tmp_path), threading.Event()
    run.fit(loader(Source), steps=1)

    class Restoring(Source):
        restoring = False

        def set_state(self, state):
            self.restoring = True
            # Interrupted as restoration begins, however long the run took to reach it (rows 5215, 5229: a
            # sender that gave up waiting for it sent nothing on a loaded host, and the restore waited on).
            os.kill(os.getpid(), signal.SIGINT)
            stopped.wait()
            super().set_state(state)
            self.restoring = False

        def request_stop(self):
            stopped.set()

        def close(self):
            assert not self.restoring, "final close raced state restoration"
            super().close()

    source = Restoring()
    try:
        with pytest.raises(KeyboardInterrupt):
            run.fit(loader(lambda: source), steps=2)
        assert source.closed.is_set()
        assert len(set(source.owners)) == 1
        assert source.owners[0] != threading.get_ident()
    finally:
        stopped.set()


def test_a_program_that_ends_without_closing_its_prefetcher_exits_cleanly():
    """The worker places each batch inside jaxlib. A program that ended
    without `close` left it there when Python finalized, and the process
    aborted after its last line (SIGABRT, "terminate called ..."). The
    worker now stops at exit."""
    program = (
        "import numpy as np\n"
        "from dew.training import MeshSpec\n"
        "from dew.distributed.batches import DevicePrefetchIterator\n"
        "batch = {'x': np.ones((2048, 4096), np.float32)}\n"
        "def endless():\n"
        "    while True:\n"
        "        yield batch\n"
        "prefetch = DevicePrefetchIterator(endless(), MeshSpec().build(), depth=1)\n"
        "for _ in range(20):\n"
        "    next(prefetch)\n")
    assert_exits_cleanly(program)


def _segments_marked(mark: bytes) -> set[str]:
    """The shared memory segments on this host that begin with `mark`: those a run whose every
    batch begins with it handed its batches over in, whatever else shares the host. Python names a
    segment at random (`psm_...`), so its content, not its name, says whose it is."""
    marked = set()
    for name in os.listdir("/dev/shm"):
        if name.startswith("psm_"):
            with contextlib.suppress(OSError), Path("/dev/shm", name).open("rb") as segment:
                if segment.read(len(mark)) == mark:
                    marked.add(name)
    return marked


@pytest.mark.skipif(not (Path("/proc/self/stat").exists() and Path("/dev/shm").is_dir()),
                    reason="reads process states from /proc and shared memory from /dev/shm")
def test_a_killed_program_leaves_no_loading_worker_running():
    """A program killed mid-read, as a timeout or the kernel kills one, takes its loading workers
    with it, and the shared memory its batches were handed over in. Each worker read until its
    parent asked it to stop, so a killed parent left them reading into a queue no one empties,
    holding their memory until the host was rebooted."""
    program = (
        "import os, sys, time\n"
        "import numpy as np\n"
        "from dew.data import Loading, Memory\n"
        "from dew.data.compile import compile\n"
        "from dew.data.dataset import DataPartition\n"
        "from dew.data.pipeline import Pipeline\n"
        "rows = Memory(tuple({'x': np.full(4096, int(sys.argv[1]), np.int64)} for _ in range(64)))\n"
        "def produced(row): return {**row, 'producer': np.int64(os.getpid())}\n"
        "loading = Loading(workers=2, threads=1, read_buffer=1, worker_buffer=1)\n"
        "chain = Pipeline(rows).repeat().map(produced, identity='producer@1').batch(2)\n"
        "stream = compile(chain, read='memory', loading=loading).train(DataPartition())\n"
        "batches = [next(stream) for _ in range(loading.worker_count)]\n"
        "print(*sorted({int(batch['producer'][0]) for batch in batches}), flush=True)\n"
        "time.sleep(600)\n")
    # Every batch is two records of 4096 copies of this run's own token, 64 KiB, large enough to cross
    # in shared memory (`dew.data.dataset.SHARED_BYTES`), so its segments begin with the token.
    token = secrets.randbits(63)
    mark = np.full(8, token, np.int64).tobytes()
    root = Path(__file__).resolve().parents[1]
    parent = subprocess.Popen(
        [sys.executable, "-c", program, str(token)], cwd=root, stdout=subprocess.PIPE, text=True,
        env={**os.environ, "JAX_PLATFORMS": "cpu", "PYTHONPATH": str(root / "src")})
    workers: list[int] = []
    try:
        assert parent.stdout is not None
        workers = [int(pid) for pid in parent.stdout.readline().split()]
        assert len(workers) == 2 and parent.pid not in workers, f"expected two batch producers, got {workers}"
        assert _segments_marked(mark), "the program's workers handed over no batch in shared memory"
        parent.send_signal(signal.SIGKILL)
        parent.wait(timeout=30)
        deadline = time.monotonic() + 60
        while (any(map(running, workers)) or _segments_marked(mark)) and time.monotonic() < deadline:
            time.sleep(0.5)
        assert [pid for pid in workers if running(pid)] == []
        assert _segments_marked(mark) == set()
    finally:
        parent.kill()
        for pid in workers:
            if running(pid):
                os.kill(pid, signal.SIGKILL)
        for name in _segments_marked(mark):
            Path("/dev/shm", name).unlink(missing_ok=True)


def test_a_pools_batch_is_planned_from_its_shapes_alone(monkeypatch):
    """What a pool plans its step from is the tree its share is placed as, validity included, whether the
    share is read or its shapes are known alone: a tree of shapes gains its validity as a shape, no array made
    for it."""
    from dew.distributed.batches import placed_abstract
    from dew.nn.inputs import ModelInputs, filled_validity

    read = {"inputs": ModelInputs(np.zeros((BATCH, 4), np.int32))}
    shapes = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype), read)
    filled = filled_validity(shapes)
    assert all(isinstance(leaf, jax.ShapeDtypeStruct) for leaf in jax.tree.leaves(filled)), filled
    assert jax.tree.structure(filled) == jax.tree.structure(filled_validity(read))
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    mesh = MeshSpec().build()
    planned, known = (placed_abstract(mesh, batch) for batch in (read, shapes))
    assert planned == known and jax.tree.structure(planned) == jax.tree.structure(filled)
