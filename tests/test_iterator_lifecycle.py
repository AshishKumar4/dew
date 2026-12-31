"""Owned iterator shutdown without changing which batches train or resume."""

import contextlib
import gc
import itertools
import json
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections import Counter
from pathlib import Path

import grain.experimental as gx
import grain.python as grain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import BATCH, TimingRegression as Regression, batches
from process_support import assert_exits_cleanly, running
from recording import RecordingTracker

from dew._records import record
from dew.artifacts import Representations
from dew.data import Loading, Rejected, from_grain, mix
from dew.data.compile import _diagnostic, compile, held
from dew.data.dataset import DataPartition, Loader, mapped
from dew.data.lowering import _Ended
from dew.data.mixing import Accepted, data_metrics, state_counts
from dew.data.readers import _Host
from dew.distributed.batches import DevicePrefetchIterator, batch_signature, shard_batch
from dew.telemetry.records import FitEnded
from dew.training import Checkpoints, MeshSpec, Trainer, TrainerAdvanced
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


class ObservedRows(grain.IterDataset):
    """Grain records with observable opening, checkpoint and read ownership."""

    def __init__(self, end=32, *, block_open=False, block_read_at=None):
        super().__init__()
        self.end, self.block_open, self.block_read_at = end, block_open, block_read_at
        self.entered, self.release = threading.Event(), threading.Event()
        self.opened, self.reads, self.states, self.closed = [], [], [], []

    def __iter__(self):
        return ObservedRead(self)

    def observe(self, parent):
        return ObservedPipeline(parent, self)


class ObservedRead(grain.DatasetIterator):
    def __init__(self, source):
        super().__init__()
        self.source, self.position = source, 0

    def __next__(self):
        if self.position == self.source.block_read_at:
            self.source.entered.set()
            self.source.release.wait()
        if self.position == self.source.end:
            raise StopIteration
        row = {"i": self.position}
        self.position += 1
        return row

    def get_state(self):
        return {"position": self.position}

    def set_state(self, state):
        self.position = state["position"]


class ObservedPipeline(grain.IterDataset):
    """Observe the Grain reader opened for a whole compiled chain."""

    def __init__(self, parent, source):
        super().__init__(parent)
        self.source = source

    def __iter__(self):
        self.source.opened.append(threading.get_ident())
        if self.source.block_open and len(self.source.opened) == 1:
            self.source.entered.set()
            self.source.release.wait()
        return ObservedPipelineRead(iter(self._parent), self.source)


class ObservedPipelineRead(grain.DatasetIterator):
    def __init__(self, parent, source):
        super().__init__(parent)
        self.source = source

    def __next__(self):
        self.source.reads.append(threading.get_ident())
        return next(self._parent)

    def get_state(self):
        self.source.states.append(threading.get_ident())
        return self._parent.get_state()

    def set_state(self, state):
        self._parent.set_state(state)

    def close(self):
        if not self._closed:
            self.source.closed.append(threading.get_ident())
        super().close()


@pytest.mark.parametrize("replay", [True, False])
def test_a_replay_refuses_a_shorter_provider_and_releases_its_read(replay):
    from dew.data import from_iter

    original, short, full = Source(end=2), Source(end=1), Source(end=3)
    providers = iter([original, short, full])

    def restore(source, position):
        if position > source.end:
            raise ValueError("saved batch missing")
        source.position = position

    how = {"replay": True} if replay else {"state": lambda source: source.position, "load_state": restore}
    manifest = from_iter(lambda: next(providers), **how).manifest()
    with contextlib.closing(iter(manifest.reader(manifest.shards[0], None))) as stream:
        next(stream)
        next(stream)
        saved = stream.get_state()
        with pytest.raises(ValueError):
            stream.set_state(saved)
        assert original.closed.is_set() and short.closed.is_set()
        stream.close()
        stream.set_state(saved)
        np.testing.assert_array_equal(next(stream)["x"], np.full((jax.device_count(), 3), 3))
    assert full.closed.is_set()


def test_a_native_iterable_with_a_missing_first_batch_closes_its_probe():
    from dew.data.handed import native_loader

    observed = ObservedRows()
    missing = grain.MapDataset.source([None]).to_iter_dataset(allow_nones=True)
    with pytest.raises(ValueError) as _refusal:
        native_loader(observed.observe(missing))
    # The traceback retains the probe: finalization cannot have been left to collection.
    assert observed.opened and observed.closed == observed.opened


@contextlib.contextmanager
def drained(stream):
    """`stream` read to its end on a thread of its own, closed and joined after the block."""
    consumer = threading.Thread(target=lambda: list(stream))
    consumer.start()
    try:
        yield
    finally:
        stream.close()
        consumer.join(5)
    assert not consumer.is_alive()


def trainer(directory=None, objective=Regression, **settings) -> Trainer:
    checkpoints = None if directory is None else Checkpoints(str(directory))
    return Trainer(objective(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints, **settings)


def loader(source, validation=None) -> Loader:
    """`source()`'s stream as a run's training data."""
    return Loader(lambda partition: source(), None if validation is None else lambda partition: validation,
                  None,
                  BATCH)


READ = Loading(workers=0, threads=1, read_buffer=1, worker_buffer=1)


@pytest.mark.parametrize("host", [False, True])
@pytest.mark.parametrize("operation", ["request_stop", "prefetch_close"])
def test_unused_chain_cancellation_does_not_open_its_grain_reader(host, operation):
    source = ObservedRows()
    chain = (from_grain(source, "unused").repeat(1).batch(jax.device_count())
             .grain(source.observe, identity="observed-reader"))
    data = compile(chain.map(dict) if host else chain, read="streamed", loading=READ)
    with contextlib.closing(data.train(DataPartition())) as reader:
        assert source.opened == []
        if operation == "request_stop":
            reader.request_stop()
        else:
            # Recording where its batches begin, as a run that rolls back does: read only where it reads.
            with DevicePrefetchIterator(reader, MeshSpec().build(), records_start=True):
                pass
        assert source.opened == source.reads == source.states == source.closed == []


def test_chain_cancellation_during_opening_keeps_one_reader_on_the_worker():
    source = ObservedRows(block_open=True)
    chain = (from_grain(source, "opening").repeat(1).batch(jax.device_count())
             .grain(source.observe, identity="observed-reader"))
    data = compile(chain, read="streamed", loading=READ)
    stream = DevicePrefetchIterator(data.train(DataPartition()), MeshSpec().build())
    with drained(stream):
        try:
            assert source.entered.wait(5)
            with pytest.raises(TimeoutError):
                stream.close(timeout=0.01)
            assert len(source.opened) == 1 and source.opened[0] != threading.get_ident()
        finally:
            source.release.set()
    assert source.closed == source.opened


def reject_thirds(row):
    return Rejected("third") if row["i"] % 3 == 0 else row


@pytest.mark.parametrize("host", [False, True])
def test_chain_statistics_publish_without_reading_the_workers_live_iterator(host):
    batch = jax.device_count()
    kept = [index for index in range(2 * batch) if index % 3]
    attempted = kept[batch - 1] + 1
    source = ObservedRows(end=3 * batch + 1, block_read_at=attempted)
    chain = (from_grain(source, "observed").repeat(1).filter_map(reject_thirds).batch(batch)
             .grain(source.observe, identity="observed-reader"))
    data = compile(chain.map(dict) if host else chain, read="streamed", loading=READ)
    reader = data.train(DataPartition())
    with DevicePrefetchIterator(reader, MeshSpec().build(), depth=1) as stream:
        try:
            np.testing.assert_array_equal(np.asarray(next(stream)["i"]), kept[:batch])
            assert source.entered.wait(5)
            states = tuple(source.states)
            # The corpus's counts and no mirror's: the run reads through none, whatever an earlier reader of
            # its process read through (`Mirrored`, rows 5220, 5258).
            logged = {
                "data/rows/observed": batch,
                "data/rejected/observed/third": attempted - batch,
                "data/truncated/observed": 0.0,
                "data/chunks_per_record/observed": 0.0,
            }
            for _ in range(3):
                assert data.statistics() == logged
            assert tuple(source.states) == states
            published = data.statistics()
        finally:
            source.release.set()
        remaining = [np.asarray(value["i"]).tolist() for value in stream]
    assert published == logged
    assert set(source.states) == set(source.reads) == set(source.opened)
    assert source.opened[0] != threading.get_ident()
    assert np.concatenate([kept[:batch], *remaining]).tolist() == [
        index for index in range(source.end) if index % 3
    ]
    reference = weakref.ref(reader)
    del reader
    gc.collect()
    assert reference() is None
    final = data.statistics()
    assert final["data/rows/observed"] == sum(index % 3 != 0 for index in range(source.end))
    assert final["data/rejected/observed/third"] == sum(index % 3 == 0 for index in range(source.end))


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


def test_corpus_counts_hold_through_grains_restore_into_a_smaller_cycle():
    """Grain's elastic restore puts the positions of shards past a smaller cycle aside as future
    states; the counts they carry are still the corpus's, so the published counts do not change."""
    def shard(number: int):
        rows = [{"i": np.int32(10 * number + index)} for index in range(6)]
        return Accepted(grain.MapDataset.source(rows).to_iter_dataset().map(reject_thirds), "rows", "rows")

    def interleave(cycle: int):
        return gx.InterleaveIterDataset([shard(number) for number in range(4)], cycle_length=cycle).__iter__()

    read = interleave(4)
    for _ in range(10):
        next(read)
    counts = {name: counted.metrics(name) for name, counted in state_counts(read.get_state()).items()}
    restored = interleave(2)
    restored.set_shard_states(read.get_shard_states())
    restored_counts = state_counts(restored.get_state())
    assert {name: counted.metrics(name) for name, counted in restored_counts.items()} == counts
    assert counts["rows"]["data/rows/rows"] == 10


def test_chain_statistics_follow_each_corpus_through_direct_reads_and_resume():
    sources = [ObservedRows(end=64) for _ in range(2)]
    chain = mix([from_grain(source, name).filter_map(reject_thirds)
                 for source, name in zip(sources, ("a", "b"), strict=True)]).batch(4)
    data = compile(chain, read="streamed", loading=READ)
    with contextlib.closing(data.train(DataPartition())) as first:
        next(first)
        before = data.statistics()
        saved = first.get_state()
        expected = next(first)["i"]
        after = data.statistics()
        def read(counts, name):
            return counts[f"data/rows/{name}"] + counts.get(f"data/rejected/{name}/third", 0)

        assert all(read(after, name) > read(before, name) for name in ("a", "b"))
    resumed = compile(chain, read="streamed", loading=READ)
    with contextlib.closing(resumed.train(DataPartition())) as reader:
        reader.set_state(saved)
        np.testing.assert_array_equal(next(reader)["i"], expected)
        assert resumed.statistics() == after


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


def test_a_stop_request_racing_the_workers_close_reaches_the_source_it_read():
    """close asks a stoppable source to stop while the worker, the source just drained, closes it
    and lets it go: the request reaches the source close read, and close returns without error.
    The source holds the race open: when close checks it for request_stop, the source lets its
    worker drain and finish, and waits a moment for it. The close comes once the worker reads the source: one
    it stops before then lets the source go unread, and asks nothing of it."""
    events, reading, drain = [], threading.Event(), threading.Event()
    stream = None

    class Draining:
        @property
        def __class__(self):
            # The main thread's checks after the stop was asked for: let the worker finish meanwhile.
            if threading.current_thread() is threading.main_thread() and stream._stop.is_set():
                drain.set()
                for _ in range(100):
                    if stream._iterator is None:
                        break
                    threading.Event().wait(0.01)
            return Draining

        def __iter__(self):
            return self

        def __next__(self):
            reading.set()
            drain.wait(10)
            raise StopIteration

        def request_stop(self):
            events.append("stop")

        def close(self):
            events.append("close")

    stream = DevicePrefetchIterator(Draining(), MeshSpec().build(), depth=1)
    consumer = threading.Thread(target=lambda: next(stream, None))
    consumer.start()
    assert reading.wait(30)
    stream.close()
    consumer.join(10)
    assert sorted(events) == ["close", "stop"]


@pytest.mark.parametrize("failure", [None, ValueError("source failed")])
def test_terminal_outcome_finalizes_with_a_full_data_queue(failure):
    source = Source(end=3, failure=failure)
    with DevicePrefetchIterator(source, MeshSpec().build(), depth=2) as stream:
        assert int(np.asarray(next(stream)["x"])[0, 0]) == 1
        # Finalization must not depend on a consumer making room for EOF/error.
        assert source.closed.wait(5)
        assert int(np.asarray(next(stream)["x"])[0, 0]) == 2 and stream.full_reads == 1
        assert int(np.asarray(next(stream)["x"])[0, 0]) == 3 and stream.full_reads == 0
        if failure is not None:
            with pytest.raises(ValueError) as raised:
                next(stream)
            assert raised.value is failure
        with pytest.raises(StopIteration):
            next(stream)


def test_timeout_does_not_close_a_running_generator_and_can_be_rejoined():
    entered, release, closed = threading.Event(), threading.Event(), threading.Event()

    def blocked():
        try:
            entered.set()
            release.wait()
            yield {"x": np.ones((jax.device_count(), 2), np.float32)}
        finally:
            closed.set()

    stream = DevicePrefetchIterator(blocked(), MeshSpec().build())
    with drained(stream):
        try:
            assert entered.wait(5)
            with pytest.raises(TimeoutError):
                stream.close(timeout=0.01)
            assert not closed.is_set()
            with pytest.raises(StopIteration):
                next(stream)
        finally:
            release.set()
    assert closed.is_set()


@pytest.mark.parametrize("host", [False, True], ids=["mapped", "host"])
@pytest.mark.parametrize("held", ["reading", "closing"])
def test_a_stop_reaches_the_source_under_its_wrapper_as_it_reads_or_closes(host, held):
    """A stop asked of a prefetcher whose source waits, in its read or its close, reaches the source through
    the steps that wrap it, which then closes on the one thread that read it."""
    entered, stopped, closed, owners = threading.Event(), threading.Event(), threading.Event(), []

    class Waiting:
        def __iter__(self):
            return self

        def waits(self, when: str) -> None:
            owners.append(threading.get_ident())
            if when == held:
                entered.set()
                stopped.wait()

        def __next__(self):
            self.waits("reading")
            raise StopIteration

        def request_stop(self):
            stopped.set()

        def close(self):
            self.waits("closing")
            closed.set()

    def opened(partition):
        return Waiting()

    wrapped = _Host(opened(DataPartition()), (dict,)) if host else mapped(opened, dict)(DataPartition())
    stream = DevicePrefetchIterator(wrapped, MeshSpec().build())
    with drained(stream):
        try:
            assert entered.wait(5)
            stream.close(timeout=5)
            assert closed.is_set()
        finally:
            stopped.set()
    assert len(set(owners)) == 1 and owners[0] != threading.get_ident()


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
def test_metric_failure_closes_owned_iterators_before_it_escapes(steps):
    """A metric's failure a run lets escape (`evaluation_faults="raise"`) closes the iterators it owns first:
    its training stream where it opened one, and its validation's on the thread that opened it."""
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

    run = trainer(objective=Evaluated, advanced=TrainerAdvanced(evaluation_faults="raise"))
    with pytest.raises(np.linalg.LinAlgError):
        run.fit(loader(training, validation), steps=steps, eval_every=1, metrics=(InvalidMetric(),))
    assert train.closed.is_set() == (steps > 0)
    assert validation.closed.is_set()
    assert validation.owners[-1] == threading.get_ident()


def test_a_refusal_before_the_transfer_finalizes_the_untransferred_source(tmp_path):
    """A stream fit refuses before its prefetch worker owns it is closed by fit. Here the stream
    keeps no position, and the run resumes from a checkpoint that holds none, which any mesh
    refuses: reading it again from the start would repeat its data."""
    closed = threading.Event()

    class Uncheckpointable:
        def __iter__(self):
            return self

        def __next__(self):
            return next(batches())

        def close(self):
            closed.set()

    trainer(tmp_path).fit(loader(Uncheckpointable), steps=1, checkpoint_every=1)
    closed.clear()
    with pytest.raises(ValueError):
        trainer(tmp_path).fit(loader(Uncheckpointable), steps=2, checkpoint_every=1)
    assert closed.is_set()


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


def test_an_interrupt_at_each_point_of_a_prefetchs_begin_leaves_its_close_to_end_it():
    """An interrupt landing at each point of a prefetch's first read beginning it
    (`DevicePrefetchIterator.begin`, which starts its worker under its start lock) leaves its close, which a
    fit's cleanup calls and which begins it again, to end it: no lock the begin took is left taken (Python
    3.14: one landing past the start lock's taking, before its block armed its release, left it taken, and a
    fit's cleanup, closing the prefetch on the same thread, waited on it for ever)."""
    from process_support import an_interrupt_at

    from dew.distributed.batches import DevicePrefetchIterator

    mesh = MeshSpec().build()
    landing = 0
    while True:
        stream = DevicePrefetchIterator(Source(), mesh)
        with an_interrupt_at(landing, DevicePrefetchIterator.begin) as calls:
            try:
                next(stream)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        # Closed off the main thread, so a lock left taken holds that thread alone.
        closing = threading.Thread(target=stream.close, daemon=True)
        closing.start()
        closing.join(60)
        assert not closing.is_alive(), f"an interrupt at {landing} left the prefetch's start lock taken"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


class Stopping(Source):
    """A source whose next read waits until it is asked to stop (`request_stop`), then ends."""

    def __init__(self):
        super().__init__()
        self.stopped = threading.Event()

    def __next__(self):
        if self.position:
            self.stopped.wait(60)
            raise StopIteration
        return super().__next__()

    def request_stop(self):
        self.stopped.set()


def test_an_interrupt_at_each_point_of_a_prefetchs_hold_its_held_read_and_its_cancel_leaves_it_whole():
    """An interrupt landing at each point of a prefetch's placement hold (`held`) and the read within it
    (`read_held`), and of its cancel (`_cancel`, as it closes), leaves the prefetch whole: its hold's count
    given back as the block ends, and its source asked to stop by the close that next ends it (the review of
    row 20864's head: one landing past a count's change, before its restoration was armed, left the
    prefetch held for ever or its count given back twice; one past the stop's publication, before the
    source was asked, left a close joining a source never asked, and later closes skipping it)."""
    from process_support import an_interrupt_at

    from dew.distributed.batches import DevicePrefetchIterator
    from dew.training import runtime

    mesh = MeshSpec().build()
    holding = (DevicePrefetchIterator.held.__wrapped__, DevicePrefetchIterator.read_held)
    landing = 0
    while True:
        stream = DevicePrefetchIterator(Source(), mesh)
        next(stream)
        with an_interrupt_at(landing, *holding) as calls:
            try:
                # Within a fit's hold, as a run's blocks hold its prefetch (`FitRun.held`).
                with runtime.signal_wake(), stream.held():
                    stream.read_held()
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        assert stream._holds == 0, f"an interrupt at {landing} left the prefetch held {stream._holds} times"
        stream.close()
        if not interrupted:
            break
        landing += 1
    assert landing > 1
    landing = 0
    while True:
        source = Stopping()
        stream = DevicePrefetchIterator(source, mesh)
        next(stream)
        with an_interrupt_at(landing, DevicePrefetchIterator._cancel) as calls:
            try:
                # One landing before the stop is published leaves this close to wait its deadline out, on a
                # source it never asked; the next asks it.
                stream.close(timeout=3)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        stream.close(timeout=30)
        assert source.stopped.is_set() and source.closed.is_set(), f"an interrupt at {landing}"
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_main_threads_wait_on_a_prefetch_leaves_its_condition_whole():
    """An interrupt landing at each point of the main thread's wait on a prefetch outside a fit
    (`DevicePrefetchIterator._waited` and the wake it makes and waits on, `SignalWake.wait`) leaves the
    prefetch's condition whole, its next read and its close taking it as ever (the review of row 20864's
    head: Python's own `Condition.wait` gives its lock back before it arms taking it again, and an interrupt
    there left the reader's block without it)."""
    from process_support import an_interrupt_at, once_waiting

    from dew import _waits
    from dew.distributed.batches import DevicePrefetchIterator

    mesh = MeshSpec().build()
    # Python's own condition's wait among them, where a wait on it gives its lock back.
    waiting = (DevicePrefetchIterator._waited, threading.Condition.wait, _waits.SignalWake.__init__,
               _waits.SignalWake.wait, _waits.SignalWake.close)
    class Late(Source):
        """A source whose reads wait for `release`."""

        def __init__(self, release: threading.Event):
            super().__init__()
            self.release = release

        def __next__(self):
            self.release.wait(60)
            return super().__next__()

    landing = 0
    while True:
        release, over = threading.Event(), threading.Event()
        stream = DevicePrefetchIterator(Late(release), mesh)
        threading.Thread(target=once_waiting, args=(release.set, over), daemon=True).start()
        with an_interrupt_at(landing, *waiting) as calls:
            try:
                next(stream)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        over.set()
        assert interrupted == (calls[0] > landing)
        assert _waits.installed() is None, f"an interrupt at {landing} left a wake installed"
        next(stream)
        stream.close(timeout=30)
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_an_interrupt_at_each_point_of_a_fits_start_ends_it_or_lets_it_run_and_leaves_the_process_as_it_was(
        tmp_path):
    """An interrupt landing at each point of a fresh fit's start (`Trainer._fit`'s own frame and its signal
    wake's, `runtime.signal_wake`: every block it opens, each lock taken past its call) is held until the fit
    lets one in, where it waits or between its updates, so the fit ends there, its cleanup whole, or runs
    whole: the process's SIGINT handler and wakeup fd as they were, no wake left installed, and the
    trainer's next fit runs on (row 20864: from Python 3.14 one landing past a block's opening, before its
    exit was armed, left what it opened to no one)."""
    from process_support import an_interrupt_at

    from dew import _waits
    from dew.training import Layout, runtime

    def signals() -> tuple:
        fd = signal.set_wakeup_fd(-1)
        signal.set_wakeup_fd(fd)
        return signal.getsignal(signal.SIGINT), fd, _waits.installed()

    before = signals()
    landing = 0
    while True:
        run = trainer(tmp_path / str(landing), advanced=TrainerAdvanced(layout=Layout()))
        with an_interrupt_at(landing, Trainer._fit, runtime.signal_wake.__wrapped__) as calls:
            try:
                run.fit(loader(Source), steps=1)
            except KeyboardInterrupt:
                interrupted = True
            else:
                interrupted = False
        assert interrupted == (calls[0] > landing)
        assert signals() == before, f"an interrupt at {landing} left {signals()}"
        assert int(run.fit(loader(Source), steps=2).step) == 2
        if not interrupted:
            break
        landing += 1
    assert landing > 1


def test_a_fit_inside_an_asyncio_loop_leaves_the_loop_its_signals():
    """A fit run inside an asyncio loop on the main thread takes the loop's wakeup fd for its waits on the
    data's workers (`dew.training.runtime.signal_wake`) and hands every signal it took to the loop's: the
    loop's own handler runs once the fit returns, and the loop's fd is set again, as it was."""
    import asyncio

    heard = []

    class Signalling(Source):
        def __next__(self):
            if self.position == 1:
                os.kill(os.getpid(), signal.SIGUSR1)
            return super().__next__()

    async def fitted():
        loop = asyncio.get_running_loop()
        loop.add_signal_handler(signal.SIGUSR1, lambda: heard.append(signal.SIGUSR1))
        try:
            own = signal.set_wakeup_fd(-1)
            signal.set_wakeup_fd(own)
            trainer().fit(loader(Signalling), steps=3)
            after = signal.set_wakeup_fd(-1)
            signal.set_wakeup_fd(after)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            return own, after
        finally:
            loop.remove_signal_handler(signal.SIGUSR1)

    own, after = asyncio.run(fitted())
    assert own != -1 and after == own
    assert heard == [signal.SIGUSR1]


def test_failed_thread_creation_finalizes_the_unstarted_source(monkeypatch):
    owners = []
    stopped = threading.Event()

    class Source:
        def __iter__(self):
            return self

        def __next__(self):
            raise AssertionError("an unstarted producer cannot read")

        def request_stop(self):
            stopped.set()

        def close(self):
            assert stopped.is_set()
            owners.append(threading.get_ident())

    failure = RuntimeError("cannot start new thread")

    def fail_start(thread):
        raise failure

    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with (
        pytest.raises(RuntimeError) as caught,
        DevicePrefetchIterator(Source(), MeshSpec().build()) as stream,
    ):
        next(stream)
    assert caught.value is failure
    assert owners == [threading.get_ident()]
    stream.close()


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


def test_a_process_that_ends_as_its_state_is_read_is_not_running(monkeypatch):
    """A loading worker that ends after its state file opens and before it is read: the kernel fails
    the read with ESRCH, which says the process has ended, as a missing file does."""
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    state = Path(f"/proc/{child.pid}/stat")
    read = Path.read_text

    def ended_while_read(path, *args, **kwargs):
        if path != state:
            return read(path, *args, **kwargs)
        with path.open() as opened:
            child.kill()
            child.wait()
            return opened.read()

    monkeypatch.setattr(Path, "read_text", ended_while_read)
    try:
        assert not running(child.pid)
    finally:
        child.kill()
        child.wait()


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


def test_a_source_with_no_deadline_of_its_own_closes_when_its_finalization_ends():
    """A source that sets no stop deadline (no `stop_seconds`) owns how long it takes to stop: a
    close waits for its finalization, six seconds here, and the worker is gone after it, where a
    five-second wait of the iterator's own once raised and left the worker holding the source."""
    finished = threading.Event()

    def slow():
        try:
            while True:
                yield {"x": np.ones((jax.device_count(), 2), np.float32)}
        finally:
            time.sleep(6)
            finished.set()

    stream = DevicePrefetchIterator(slow(), MeshSpec().build())
    next(stream)
    stream.close()
    assert finished.is_set()


def counted_source(name: str):
    """Six records of corpus `name`, each naming it, a third of them rejected (`reject_thirds`)."""
    records = [{"i": np.int32(index), "corpus": np.array(name)} for index in range(6)]
    return from_grain(grain.MapDataset.source(records), name).filter_map(reject_thirds)


def mixed(passes: int = 2):
    """Two corpora of six records mixed, a pass of eight rows, read as a validation split is (`held`)."""
    return contextlib.closing(held(mix([counted_source("a"), counted_source("b")]).repeat(passes), batch=1)(
        DataPartition()))


def counts(stream) -> dict[str, float]:
    """The counts `stream`'s position holds of its corpora, as `Pipeline.stats` reads them."""
    return data_metrics(state_counts(record(stream.get_state(), "a position")).values())


def corpora(stream, rows: int | None = None) -> list[str]:
    """The corpus of each row `stream` delivers next, its first `rows` alone where given."""
    return [str(name) for batch in itertools.islice(stream, rows)
            for name in np.asarray(batch["corpus"]).reshape(-1)]


def test_a_nested_mix_repeated_whole_counts_every_corpus_it_delivered_on_both_passes():
    """A mix whose first member is itself a mix, repeated whole: every corpus, at either level, counts every
    row the two passes delivered of it and twice the rejections of one pass, the counts going on across the
    rewind that reopens each (rows 2016, 2045, 2059), as `Pipeline.stats` reads them too."""
    def read(passes: int) -> tuple[Counter, dict[str, float]]:
        chain = mix([mix([counted_source("a"), counted_source("b")]), counted_source("c")]).repeat(passes)
        with contextlib.closing(held(chain, batch=1)(DataPartition())) as stream:
            delivered = Counter(corpora(stream))
            return delivered, counts(stream)

    (once, rejected), (delivered, counted) = read(1), read(2)
    assert set(delivered) == {"a", "b", "c"}
    for name, rows in delivered.items():
        assert counted[f"data/rows/{name}"] == rows == 2 * once[name]
        assert counted[f"data/rejected/{name}/third"] == 2 * rejected[f"data/rejected/{name}/third"]
    told = mix([counted_source("a"), counted_source("b")]).repeat(2).stats(records=16)
    assert [told[f"data/{kind}"]
            for kind in ("rows/a", "rows/b", "rejected/a/third", "rejected/b/third")] == [
        8, 8, 4, 4]


def test_a_repeated_mix_restored_anywhere_counts_what_its_position_holds():
    """A repeated mix restored one row past its rewind, where its second corpus has not opened again and
    carries the first pass's counts, delivers and counts as the read that went on; restored in place after its
    last pass, it counts what the restored position holds, not what the whole read reached; and rolled back to
    where it had opened no corpus, it counts none (row 2059)."""
    with mixed() as went_on, mixed() as resumed:
        corpora(went_on, 3)
        first_pass = record(went_on.get_state(), "a position")
        corpora(went_on, 6)
        resumed.set_state(went_on.get_state())
        assert corpora(resumed) == corpora(went_on) and counts(resumed) == counts(went_on)
        went_on.set_state(first_pass)
        assert state_counts(record(went_on.get_state(), "a position")) == state_counts(first_pass)
    with contextlib.closing(_diagnostic(mix([counted_source("a"), counted_source("b")]).repeat())) as reader:
        start = reader.get_state()
        corpora(reader, 6)
        assert counts(reader)
        reader.set_state(start)
        assert not any(value for name, value in counts(reader).items()
                       if name.startswith(("data/rows/", "data/rejected/")))


def test_a_worker_repeat_restored_ended_keeps_the_counts_its_position_holds():
    """A loading worker's repeat restored ended (`_Ended`: a pass of its inputs held none) reads no more, and
    its corpus's counts stand as they were saved (row 2059)."""
    def opened():
        rows = grain.MapDataset.source([{"i": np.int32(index)} for index in range(6)]).to_iter_dataset()
        return iter(_Ended(Accepted(rows, "a", "a")))

    reading, restored = opened(), opened()
    for _ in range(4):
        next(reading)
    saved = {**reading.get_state(), "ended": True}
    restored.set_state(saved)
    assert state_counts(restored.get_state()) == state_counts(saved) and next(restored, None) is None


class Several(Exception):
    """An error of a library's own naming `exceptions` that is no exception group."""

    exceptions = None


@pytest.mark.parametrize("failure", ["caused", "grouped", "named"])
def test_a_failed_runs_end_record_writes_its_traceback_as_python_does_without_quoting_source(failure):
    """A failed run's end record (`FitEnded.outcome`) holds its failure's traceback as Python writes one,
    each frame by its file, line and function, with its cause, or an exception group's every member and
    theirs (row 17471: a group's members were left out), an error of its own naming `exceptions` as any
    other (its review: its `exceptions` were read as a group's), and touches no frame's file, which reading
    every frame's file made a wait of its own where a source path is slow to reach (a cached file's check
    stats it)."""
    import traceback
    from unittest import mock

    def reading(kind: type[Exception], said: str):
        raise kind(said)

    def failing():
        if failure == "grouped":
            raised = []
            for kind, said in ((KeyError, "a key this run cannot read"), (ValueError, "a value it cannot")):
                try:
                    reading(kind, said)
                except Exception as each:
                    raised.append(each)
            raise ExceptionGroup("the run's tasks failed", raised)
        if failure == "named":
            reading(Several, "a library's failure")
        try:
            reading(KeyError, "a key this run cannot read")
        except KeyError as missing:
            raise RuntimeError("a run that cannot go on") from missing

    with pytest.raises(Exception) as raised:
        failing()
    touched = AssertionError("a frame's file was touched")
    with (mock.patch("linecache.getline", side_effect=touched),
          mock.patch("linecache.checkcache", side_effect=touched),
          mock.patch("linecache.lazycache", side_effect=touched),
          mock.patch("linecache.updatecache", side_effect=touched)):
        ended = FitEnded.outcome(1.0, raised.value)
    # Python's own text of the failure, each frame given no source line.
    with mock.patch("linecache.getline", return_value=""):
        written = "".join(traceback.format_exception(raised.value))
    assert ended.traceback == written

