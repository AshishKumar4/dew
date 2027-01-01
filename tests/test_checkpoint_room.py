"""A run whose checkpoint directory fills up (`dew.checkpoints._room`; checkpoints.md, a full disk): its saves
recover as `Checkpoints.faults` says, its last known-good step untouched, on one process and across a pool;
and a pool's save that commits on every process or on none, whatever each process's clock says
(`_commits`)."""

import contextlib
import dataclasses
import errno
import fcntl
import functools
import hashlib
import json
import logging
import os
import shutil
import signal
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from affine_run import BATCH, Counting, Regression
from etils import epath
from orbax.checkpoint._src.path import atomicity, atomicity_defaults
from process_support import run_pool, run_pools
from recording import RecordingTracker
from room_support import (
    Landing,
    LocalFull,
    Quota,
    Quoted,
    Roomed,
    Stated,
    TransportError,
    Unreachable,
    local_commits,
    nospace,
    quota,
    scheduled,
    uncommitted,
    wrapped,
)
from test_multiprocess import (
    LOCAL_EVERY,
    STEPS,
    assert_identical_parameters,
    committed_steps,
    dumped_params,
    local_flags,
)

from dew.checkpoints import RUN_FILE, Checkpoints, Keep, _step_records
from dew.checkpoints._local import ASIDE
from dew.checkpoints._published import SCORES
from dew.checkpoints._room import MARGIN, need
from dew.checkpoints._step_records import selecting, step_header
from dew.config import RunConfig, TrainerConfig
from dew.data.dataset import Loader
from dew.state import TrainState
from dew.telemetry.records import CheckpointRequested, CheckpointSkipped, FitStarted
from dew.training import Layout, LocalTracker, Trainer

ROOM_WORKER = Path(__file__).with_name("checkpoint_room_worker.py")


@contextlib.contextmanager
def lifted(refused: Callable[[], bool], fixed: Callable[[], None],
           late: threading.Event) -> Iterator[None]:
    """Within the block, a thread that waits until a save is `refused`, then has its storage `fixed`, sets
    `late` ten seconds on and sends this process SIGUSR1 until the block ends: a run's last save, held, tried
    again at once on the signal where its storage takes it, `late` saying whether it waited past the
    signal."""
    done, timer = threading.Event(), threading.Timer(10.0, late.set)

    def lift() -> None:
        while not refused() and not done.is_set():
            done.wait(0.05)
        fixed()
        timer.start()
        while not done.is_set():
            os.kill(os.getpid(), signal.SIGUSR1)
            done.wait(0.2)

    previous = signal.signal(signal.SIGUSR1, lambda number, frame: None)
    lifter = threading.Thread(target=lift, name="storage lifter")
    lifter.start()
    try:
        yield
    finally:
        done.set()
        lifter.join()
        timer.cancel()
        signal.signal(signal.SIGUSR1, previous)


def saved_locally(tmp_path: Path) -> tuple[TrainState, str, Checkpoints, str | None]:
    """A two-step run's state copied as local step 2 under `tmp_path` and waited for: the state, the local
    directory, the checkpoints that wrote it and the save's id."""
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    local = str(tmp_path / "local")
    writer = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    return state, local, writer, writer.local_save(2)


def digest(directory: Path) -> dict[str, str]:
    """Each file under `directory` by its path, as its bytes hash."""
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file()}


def test_a_full_disk_makes_room_skips_a_step_mid_run_and_holds_the_last_save_until_room(tmp_path):
    """One run resumed across a disk that fills. With room for half a step more, each save fails with no
    space, deletes the step before the last known-good one and lands. With room for none even then, a save
    mid-run that fails as a store's wrapped error (no errno, the directory's room short of it) deletes what it
    may, is skipped and reported, and the run trains on; the run's last save waits for room, a SIGUSR1 ending
    its wait once the disk takes it, and lands. The last known-good step stays bit-identical and restorable
    throughout."""
    directory = str(tmp_path / "run")
    quota, tracker, refusing, taken = Quota(1 << 60), RecordingTracker(), threading.Event(), []
    late = threading.Event()
    refusing.set()

    def refuses(step: int, size: int) -> bool:
        if not refusing.is_set():
            # Whether the disk took the save more than 10 s after it had room: a wait SIGUSR1 did not end.
            taken.append((step, late.is_set()))
        return refusing.is_set() and quota.refuses(directory, size)

    def checkpointer(failure=nospace, **options) -> Quoted:
        return Quoted(directory, refuses, failure, room=quota, keep=10, **options)

    def run(checkpoints: Quoted, steps: int):
        trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
                          tracker=tracker)
        return trainer, trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=steps,
                                    checkpoint_every=1)

    first = checkpointer()
    run(first, 2)
    assert first.committed() == [1, 2] and first.refused == []

    quota.limit = MARGIN + 2 * quota.unit + quota.unit // 2
    making = checkpointer()
    _, good = run(making, 4)
    assert making.refused == [3, 4] and making.skipped == []
    assert making.committed() == [3, 4]
    held = digest(Path(directory) / "4")

    quota.limit = MARGIN + 2 * quota.unit - 1
    full = checkpointer(wrapped, wait=60.0)
    with lifted(lambda: 6 in full.refused, refusing.clear, late):
        _, last = run(full, 6)
    # The last save's wait (15 s before its first retry) was ended by the signal once the disk took the save.
    assert taken == [(6, False)]
    assert full.refused == [5, 5, 6] and full.skipped == [5]
    assert [(step, record.step) for step, record in tracker.artifacts
            if isinstance(record, CheckpointSkipped)] == [(5, 5)]
    assert full.committed() == [4, 6]
    assert digest(Path(directory) / "4") == held
    assert not list(Path(directory).glob("*.orbax-checkpoint-tmp*"))
    for step, expected in ((4, good), (6, last)):
        read, _ = full.restore(None, step)
        for mine, theirs in zip(jax.tree.leaves(read["variables"]), jax.tree.leaves(expected.variables),
                                strict=True):
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def test_a_full_disk_deletes_only_the_older_steps_its_stored_save_needs(tmp_path):
    """A run whose saves store half their state's bytes (`Quota(encoded=0.5)`, a compressed write), three
    steps kept, then a disk with room for half a stored step more: its fourth save fails with no space,
    deletes its oldest step alone and lands as it is tried again after it, the second step kept (row 17179:
    steps were deleted until the room held the state's raw bytes, both older ones where one was enough)."""
    directory = str(tmp_path / "run")
    quota = Quota(1 << 60, encoded=0.5)

    def run(checkpoints: Quoted, steps: int) -> None:
        trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
        trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=steps, checkpoint_every=1)

    def checkpointer() -> Quoted:
        return Quoted(directory, lambda step, size: quota.refuses(directory, size), nospace, room=quota,
                      keep=10)

    first = checkpointer()
    run(first, 3)
    assert first.committed() == [1, 2, 3] and first.refused == []
    quota.limit = MARGIN + 3 * quota.stored + quota.stored // 2
    making = checkpointer()
    run(making, 4)
    assert making.refused == [4] and making.skipped == []
    assert making.committed() == [2, 3, 4]


@pytest.mark.parametrize("after", ["wait", "close", "save", "scored", "retried", "pinned", "reopened"])
def test_a_save_landing_short_of_room_is_skipped_wherever_the_checkpointer_waits_for_it(tmp_path, after):
    """A save whose asynchronous write lands short of room (`Landing`), its checkpointer's `faults`
    "continue": whichever wait meets it, the run's, a close's, the next save's or that of a score published
    for its step (`_room.landed`), skips it and goes on: the close closes, the next save lands, and the score
    names no step; the step saved again once there is room lands, and a score of it is published, as its
    last outcome says (row 17194: a close, a projection and a next save met it in Orbax's own wait and
    raised; row 17178: a score named the absent step). A save of pinned-host arrays, which lands before it
    returns, meets it in its own wait and skips it alike (row 17295: it raised, and the next wait read the
    write Orbax had failed as landed). One landing with an I/O error, met by the next save, lets the store's
    manager go, and that save lands through the one it opens anew (row 21682: the save had opened the store
    before it met the landing, and wrote to the manager the landing closed)."""
    failure = _io_error if after == "reopened" else nospace
    checkpoints = Landing(str(tmp_path / "run"), {2}, failure=failure, keep=10)
    tree = {"x": np.arange(4.0, dtype=np.float32)}
    checkpoints.save(1, tree)
    checkpoints.wait()
    if after == "pinned":
        host = jax.sharding.make_single_device_sharding(jax.devices()[0], memory_kind="pinned_host")
        checkpoints.save(2, {"x": jax.device_put(tree["x"], host)})
        assert checkpoints.skipped == [2]
        checkpoints.wait()
    else:
        checkpoints.save(2, tree)
    if after == "wait":
        checkpoints.wait()
    elif after == "close":
        checkpoints.close()
    elif after in ("save", "reopened"):
        checkpoints.save(3, tree)
        checkpoints.wait()
    elif after == "scored":
        checkpoints.scored(2, {"loss": 1.0})
    elif after == "retried":
        checkpoints.wait()
        checkpoints.save(2, tree)
        checkpoints.wait()
        checkpoints.scored(2, {"loss": 1.0})
        assert {kept.step: dict(kept.metrics) for kept in checkpoints.kept()}[2]["loss"] == 1.0
    assert checkpoints.skipped == [2]
    saved_again = [1, 3] if after in ("save", "reopened") else [1, 2] if after == "retried" else [1]
    assert checkpoints.committed() == saved_again


def test_a_preempted_run_writes_its_stop_step_again_where_its_save_landed_short_of_room(tmp_path):
    """A run saving no final step and no step at its cadence, preempted (SIGTERM) mid-run: its stop step's
    save, in flight as the run winds down, lands short of room (`Landing`); the stop step is owed whole until
    its save lands, so the run writes it again and stops on it, the step a resume reads (row 17293: the run
    reported its preemption with no checkpoint at the step)."""
    from dew.training.runtime import Preempted

    class Terminated(Counting):
        def __next__(self):
            batch = super().__next__()
            if self.index == 3:
                signal.raise_signal(signal.SIGTERM)
            return batch

    checkpoints = Landing(str(tmp_path / "run"), set(range(1, 9)), keep=10)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
    with pytest.raises(Preempted) as stopped:
        trainer.fit(Loader(lambda partition: Terminated(), None, None, BATCH), steps=8, checkpoint_every=100,
                    checkpoint_final=False)
    assert checkpoints.skipped == [stopped.value.step]
    assert checkpoints.committed() == [stopped.value.step]


class Based(Regression):
    """The affine regression beside a frozen base of a mebibyte (a collection no step moves, `base`), as a
    LoRA run holds one: stored once in the frozen store its steps share."""

    def fresh_variables(self, key, held):
        return {**super().fresh_variables(key, held), "base": {"w": jnp.ones((256, 1024), jnp.float32)}}


def test_a_save_short_of_room_is_sized_by_what_it_writes_not_by_a_stored_frozen_base(tmp_path):
    """A run beside a mebibyte frozen base, which its first save stores once (`FROZEN_STORE`), whose third
    save fails with no space while its directory states room for that save's own bytes and not for the
    base: its recovery reads the room as enough for what the save writes, deletes no older step, and skips
    the save; the base and every step it kept are as they were."""
    directory = str(tmp_path / "run")
    room = Stated(1 << 60)
    checkpoints = Quoted(directory, scheduled({3: 1}), nospace, room=room, keep=10)
    trainer = Trainer(Based(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
    base = need({"w": jnp.ones((256, 1024), jnp.float32)})
    room.free = MARGIN + base // 2
    trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=1)
    assert checkpoints.refused == [3] and checkpoints.skipped == [3]
    assert checkpoints.committed() == [1, 2, 4]
    assert len(list((Path(directory) / "frozen").iterdir())) == 1


@pytest.mark.parametrize("bucket", [False, True], ids=["renamed", "marked"])
def test_a_save_failing_at_its_frozen_base_is_sized_by_all_it_had_still_to_write(tmp_path, monkeypatch,
                                                                                 bucket):
    """A run whose first save fails with no space as it stores its mebibyte frozen base, before its own
    arrays: the skip it reports (`CheckpointSkipped.needed`) is every byte that save had still to write, the
    base and the step's arrays, which a retry writes, not the base's alone, and the part of the base it wrote
    takes no room past it; its next save stores the base and lands. A run whose process was killed as it
    stored its base, or a step, leaves neither part behind a later run's saves, nor is a base cut short taken
    for one stored: alike where a commit renames what it wrote and where, as on a bucket, it marks it."""
    if bucket:
        monkeypatch.setattr(atomicity_defaults, "get_default_temporary_path_class",
                            lambda *_, **__: atomicity.CommitFileTemporaryPath)
    tracker = RecordingTracker()
    checkpoints = Quoted(str(tmp_path / "run"), scheduled({1: 1}), nospace, at="frozen",
                         room=Stated(1 << 60), keep=10)
    trainer = Trainer(Based(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
                      tracker=tracker)
    trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=2, checkpoint_every=1)
    base = need({"w": jnp.ones((256, 1024), jnp.float32)})
    (skip,) = [record for _, record in tracker.artifacts if isinstance(record, CheckpointSkipped)]
    assert (skip.step, checkpoints.refused, checkpoints.committed()) == (1, [1], [2])
    assert skip.needed > base, (skip.needed, base)

    root = Path(checkpoints.directory)
    (stored,) = (root / "frozen").iterdir()

    def fitted(directory: Path, steps: int) -> list[str]:
        """A later run in `directory` of `steps` steps: the steps and frozen collections it leaves there."""
        later = Trainer(Based(), optax.sgd(0.01), key=jax.random.key(0),
                        checkpoints=Checkpoints(str(directory), keep=10))
        later.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=steps, checkpoint_every=1)
        return sorted(path.name for path in (*directory.iterdir(), *(directory / "frozen").iterdir())
                      if path.name[0].isdigit() or path.parent.name == "frozen")

    for killed in (stored.with_name("0f"), root / "9"):
        uncommitted(killed).mkdir()
    assert fitted(root, 3) == sorted(["2", "3", stored.name])
    cut = tmp_path / "cut"
    uncommitted(cut / "frozen" / stored.name).mkdir(parents=True)
    assert fitted(cut, 1) == sorted(["1", stored.name])
    np.testing.assert_array_equal(Checkpoints(str(cut)).variables(on_host=True)["base"]["w"], 1.0)


def test_a_run_whose_disk_fills_under_a_saves_write_makes_room_at_its_next_save(tmp_path):
    """A disk that fills as a save's arrays are written, past its call, as a real one does, and stays short:
    the save is skipped where the run next waits for it, and the save after it makes its own room, deleting
    the oldest step and landing before the run goes on, so no later save is lost with older steps there to
    give up. With none to give up (one step kept), each is skipped as it lands and the run trains on."""
    def fitted(name: str, failing: set[int], **options) -> Landing:
        checkpoints = Landing(str(tmp_path / name), failing, room=Stated(0), **options)
        trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
        trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=6, checkpoint_every=1)
        return checkpoints

    made = fitted("made", {4, 5}, keep=10)
    assert (made.skipped, made.committed()) == ([4], [2, 3, 5, 6])
    alone = fitted("alone", {2, 3}, keep=Keep(latest=1, ranked=False))
    assert (alone.skipped, alone.committed()) == ([2, 3], [6])


def test_a_local_step_its_hosts_disk_has_no_room_for_is_skipped_and_the_run_trains_on(tmp_path):
    """A run copying every step to its host's own disk, which fills under one step's copy: that copy is
    skipped and reported once the run waits for it, at the next step's, at the run's end where it was the
    last, or as it is written where its state lies in the host's own memory; the one before it is kept until
    the next lands. A copy whose wait passes its deadline is a fault of its storage too, and no want of room:
    withdrawn and skipped, its cause said, and the run trains on (row 21655; row 21412: a `TimeoutError`, an
    `OSError` stating no errno, was read as a full disk's)."""
    def fitted(name: str, full: int, host: tuple[str, ...] = (), failure=nospace, **options):
        tracker = RecordingTracker()
        checkpoints = LocalFull(str(tmp_path / name), full, failure, local_every=1,
                                local_directory=str(tmp_path / f"{name}-local"), **options)
        trainer = Trainer(Regression(), optax.sgd(0.01, momentum=0.9), key=jax.random.key(0), tracker=tracker,
                          checkpoints=checkpoints, layout=Layout(host=host))
        steps = Loader(lambda partition: Counting(), None, None, BATCH)
        return checkpoints, tracker, lambda: trainer.fit(steps, steps=4, checkpoint_final=False)

    for name, full, host, told, latest, beside in (
            ("midway", 2, (), 3, 4, {1: [], 2: [1], 3: [1], 4: [3]}),
            ("last", 4, (), 4, 3, {1: [], 2: [1], 3: [2], 4: [3]}),
            ("pinned", 2, ("opt_state",), 2, 4, {1: [], 2: [1], 3: [1], 4: [3]})):
        checkpoints, tracker, fit = fitted(name, full, host)
        assert int(fit().step) == 4 and checkpoints.latest == latest, name
        skips = [(at, record.directory, record.step) for at, record in tracker.artifacts
                 if isinstance(record, CheckpointSkipped)]
        assert skips == [(told, checkpoints.local_directory, full)] and checkpoints.skipped == [], name
        assert checkpoints.held_beside == beside, name
    late, tracker, fit = fitted("late", 2, room=Stated(0),
                                failure=lambda step: TimeoutError(f"local step {step} past its deadline"))
    assert int(fit().step) == 4 and late.skipped == []
    (skip,) = [record for _, record in tracker.artifacts if isinstance(record, CheckpointSkipped)]
    assert (skip.step, skip.ranks, skip.cause.startswith("TimeoutError")) == (2, (0,), True), skip


@pytest.mark.distributed
def test_a_local_copy_tensorstores_own_write_finds_no_room_for_is_skipped_and_the_run_trains_on(tmp_path):
    """A host's local copy whose write TensorStore makes natively finds no room, its failure naming no errno,
    on a disk that states none: the copy is skipped and reported as one with no space is, and the run trains
    on."""
    [report] = run_pool("local_backend_full", tmp_path, 1, script=ROOM_WORKER, devices=1)
    assert report["raised"] == ["ValueError"], report
    assert (report["step"], report["skips"]) == (4, [[report["local"], 2]]), report
    # Its writer failing as the copy reaches it, no write begun, on that disk: no want of room whatever the
    # disk states (row 21350: it was skipped as a full disk's), and still its storage's fault, so the copy is
    # skipped for it, the run training on (row 21655: it ended the run).
    [refused] = run_pool("local_open_refused", tmp_path / "refused", 1, script=ROOM_WORKER, devices=1)
    assert (refused["step"], refused["skips"], refused["causes"]) == (
        4, [[refused["local"], 2]], ["ValueError"]), refused


def test_a_local_step_written_again_is_read_where_each_of_its_saves_stands(tmp_path):
    """A step whose copy a host's disk holds, written there again: while the new write is in flight a second
    handle on the run's directories reads the earlier save, where it was set aside, touching nothing the
    write holds, and the new one lands; once it has, a read of the earlier save reads it there and leaves the
    newer in the step's place, which the next run's checkpoints read."""
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    local = str(tmp_path / "local")
    writer = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    first, read = writer.local_save(2), threading.Event()
    with local_commits(writer.local_path, {2: lambda: read.wait(60)}):
        writer.save_local(2, state, None)
        latest = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1).latest
        read.set()
        writer.wait()
    second = writer.local_save(2)
    assert (latest, second not in (None, first)) == (2, True)
    assert writer._local_latest(pinned=(2, first)) == 2
    assert (writer._header(2, local=True).custom_metadata or {})["save"] == first
    reader = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1)
    assert (reader.latest, reader.local_save(2)) == (2, second)


@pytest.mark.parametrize("moved", ["set_aside", "deleted", "published"])
def test_a_local_save_a_second_handle_chose_stands_whole_until_its_read_ends(tmp_path, monkeypatch, moved):
    """A second handle on a run's directories chooses the local save of step 2 (`selecting`), and the run
    then moves that save: writing step 2 again, which sets it aside, or making room for step 4, which
    deletes it; or publishes step 3 beside it. The move or the publication waits until the handle's read
    ends (`Checkpoints.standing`), so the handle restores the save it chose, whole, the saves standing as it
    listed them (Code-12's review of the set-aside: a handle listing the save before the rewrite opened it
    after, its metadata gone, or the new save; row 21407: a read listing the saves twice found a step Orbax
    published between). Its waiting move is told by the lock the run asks of the step's directory, then the
    move goes on."""
    state, local, writer, first = saved_locally(tmp_path)
    reader = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1)
    chosen, asked, outcome = threading.Event(), threading.Event(), []
    flock = fcntl.flock

    def flocking(fd, operation):
        # The writer's move asks it on the run's thread, its publication on Orbax's writer's.
        if operation & fcntl.LOCK_EX and threading.current_thread() is not thread:
            asked.set()
        return flock(fd, operation)

    def chose_and_restored(_) -> None:
        chosen.set()
        outcome.append(asked.wait(30))
        restored, _ = reader.restore(state, 2)
        outcome.append(int(restored.step))

    def reading() -> None:
        selecting(reader, chose_and_restored)

    monkeypatch.setattr(fcntl, "flock", flocking)
    thread = threading.Thread(target=reading)
    thread.start()
    assert chosen.wait(30)
    later = dataclasses.replace(state, step=state.step + 5)
    if moved == "set_aside":
        writer.save_local(2, later, None)
    elif moved == "deleted":
        writer.save_local(3, later, None)
        writer.wait()
        writer.save_local(4, later, None)
    else:
        writer.save_local(3, later, None)
    thread.join()
    writer.wait()
    assert outcome == [True, int(state.step)], outcome
    assert ((writer.local_save(2) not in (None, first)) if moved == "set_aside"
            else writer.latest == (4 if moved == "deleted" else 3))


@pytest.mark.parametrize("written", ["waited", "pinned"])
def test_a_kept_read_that_saves_and_waits_lets_its_writers_publication_take_the_directory(tmp_path, written):
    """A kept read of a run's local saves (`Checkpoints.standing`) reads step 2's save, then saves step 3 and
    waits for it (`waited`), or saves a state whose optimizer state lies in the host's own memory, which lands
    as it is written (`pinned`): the save is published and the read after it finds it, the kept read's lock
    let go before the thread waits on its writer (row 21535: the read kept its shared lock while it waited for
    the writer's publication, which asks the lock whole on Orbax's writer's thread, and neither went on)."""
    host = ("opt_state",) if written == "pinned" else ()
    state = Trainer(Regression(), optax.sgd(0.01, momentum=0.9), key=jax.random.key(0),
                    layout=Layout(host=host)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    writer = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "local"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    found = []

    def read_around_a_save() -> None:
        found.append(writer.local_save(2) is not None)
        writer.save_local(3, dataclasses.replace(state, step=state.step + 1), None)
        if written == "waited":
            writer.wait()
        found.append(writer.local_save(3) is not None)

    thread = threading.Thread(target=lambda: writer.standing(read_around_a_save), daemon=True)
    thread.start()
    thread.join(120)
    assert not thread.is_alive() and found == [True, True], found
    writer.wait()


def test_a_kept_read_of_one_run_keeps_its_lock_through_another_runs_save_and_wait(tmp_path):
    """A kept read of one run's local saves (`Checkpoints.standing`) lists its step 2, which another handle
    wrote, locking its directory shared, then saves another run's step to that run's own local directory and
    waits for it: the read's directory stays locked past the other's landing, so no move takes it whole
    while the read stands, and is let go as the read ends (row 21616: the other run's landing let go every
    directory's lock the thread's kept reads held, the read's among them)."""
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    writer = Checkpoints(str(tmp_path / "a"), local_directory=str(tmp_path / "a-local"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    read = Checkpoints(str(tmp_path / "a"), local_directory=str(tmp_path / "a-local"), local_every=1)
    other = Checkpoints(str(tmp_path / "b"), local_directory=str(tmp_path / "b-local"), local_every=1)
    seen = []

    def exclusive_refused() -> bool:
        # Another descriptor's whole lock of the read's directory, refused while a shared one stands.
        held = os.open(read.local_path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        finally:
            os.close(held)
        return False

    def around_another_runs_save() -> None:
        seen.extend([read.latest, exclusive_refused()])
        other.save_local(2, state, None)
        other.wait()
        seen.append(exclusive_refused())

    read.standing(around_another_runs_save)
    assert seen == [2, True, True] and not exclusive_refused(), seen
    for checkpoints in (other, read, writer):
        checkpoints.close()


def _aliased(tmp_path) -> tuple[TrainState, Checkpoints, Checkpoints]:
    """A trained state, and two handles of one run whose local directories for this process are one
    directory by two names, the second a symlink to the first, which holds the state's step 2 another handle
    wrote."""
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    own = f"process{jax.process_index()}"
    (tmp_path / "a" / own).mkdir(parents=True)
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / own).symlink_to(tmp_path / "a" / own, target_is_directory=True)
    writer = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "a"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    writer.close()
    return (state, Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "a"), local_every=1),
            Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "b"), local_every=1))


def test_a_kept_read_lets_its_lock_go_to_a_save_landed_through_another_name_of_its_directory(tmp_path):
    """A kept read of a run's local saves (`Checkpoints.standing`) through one name of this process's local
    directory lists step 2, which another handle wrote, then another handle of the run, whose local directory
    for this process is a symlink to the read's, saves step 3 and waits for it: the landing lets the read's
    lock and listing go, the directory one by its device and inode whatever it is named, so the save is
    published and the read lists the saves again and finds it (row 21616's review: a landing let go the
    holds and listings of its own name alone, and a save through another name of the read's directory waited
    on the read's lock)."""
    state, read, alias = _aliased(tmp_path)
    assert read.local_path != alias.local_path
    assert os.stat(read.local_path).st_ino == os.stat(alias.local_path).st_ino
    found = []

    def around_a_save_through_the_alias() -> None:
        found.append(read.latest)
        alias.save_local(3, dataclasses.replace(state, step=state.step + 1), None)
        alias.wait()
        found.append(read.latest)

    thread = threading.Thread(target=lambda: read.standing(around_a_save_through_the_alias), daemon=True)
    thread.start()
    thread.join(120)
    assert not thread.is_alive() and found == [2, 3], found


def test_a_kept_read_lets_its_lock_go_to_a_save_another_thread_submitted_through_another_name_of_it(tmp_path):
    """A kept read of a run's local saves (`Checkpoints.standing`) lists step 2 on its own thread through one
    name of this process's local directory; another thread saves step 3 through a handle whose directory for
    this process is a symlink to the read's, its writer waiting on the read's lock to publish it, and the
    read's thread waits for the save: its landing lets the read's lock and listing go by the directory the
    submission identified, a name the waiting thread never took it by, so the save is published and the read
    lists it (the review of row 21616's fix: a landing let go the holds the waiting thread had taken by the
    save's own name alone, here none, and waited on its writer for ever)."""
    state, read, alias = _aliased(tmp_path)
    listed, submitted, found = threading.Event(), threading.Event(), []

    def around_a_save_submitted_elsewhere() -> None:
        found.append(read.latest)
        listed.set()
        submitted.wait(120)
        alias.wait()
        found.append(read.latest)

    thread = threading.Thread(target=lambda: read.standing(around_a_save_submitted_elsewhere), daemon=True)
    thread.start()
    assert listed.wait(120)
    alias.save_local(3, dataclasses.replace(state, step=state.step + 1), None)
    submitted.set()
    thread.join(120)
    assert not thread.is_alive() and found == [2, 3], found


def test_a_local_save_whose_directory_its_submission_cannot_identify_is_refused_before_its_write(
        tmp_path, monkeypatch):
    """Inside a kept read of a run's local saves, another handle's save whose submission cannot read its
    directory's identity (`_identified` failing with an I/O error) is refused before its writer is handed
    the save: skipped as a fault of its storage, its wait settled at once, the read's lock no writer waits
    on, and the read finds the step before it (the review of row 21616's fix: the directory read after the
    writer was handed the save, whose landing then let go of nothing and waited on the read's lock; row
    21655: the refusal ended the run)."""
    from dew.checkpoints import _local

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    writer = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "local"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    read = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "local"), local_every=1)
    outcome = []

    def unidentified(directory: str):
        raise OSError(errno.EIO, f"Input/output error reading {directory}")

    def around_a_refused_save() -> None:
        outcome.append(read.latest)
        with monkeypatch.context() as patched:
            patched.setattr(_local, "_identified", unidentified)
            writer.save_local(3, dataclasses.replace(state, step=state.step + 1), None)
        writer.wait()
        outcome.append(read.latest)

    thread = threading.Thread(target=lambda: read.standing(around_a_refused_save), daemon=True)
    thread.start()
    thread.join(120)
    assert not thread.is_alive() and outcome == [2, 2], outcome
    assert [(skip.step, skip.cause.startswith("OSError")) for skip in writer.skips] == [(3, True)]


def test_a_local_save_its_disk_had_no_room_for_is_skipped_though_clearing_its_write_failed(
        tmp_path, monkeypatch):
    """A local save whose writer finds its disk short of room (ENOSPC as it publishes), the clearing of its
    partial write failing with an I/O error: the wait skips the step all the same, the clearing past its
    round best-effort and said (row 21658: a clearing's failure ended the landing's round; row 21655: a
    clearing that fails never ends the run)."""
    from dew.checkpoints import _local

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    writer = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "local"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    clearing, failed = _local.cleared, []

    async def full(path) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    def clearing_once(directory: str) -> None:
        if not failed:
            failed.append(directory)
            raise OSError(errno.EIO, f"Input/output error clearing {directory}")
        clearing(directory)

    with monkeypatch.context() as patched:
        patched.setattr(atomicity.AtomicRenameTemporaryPath, "finalize", full)
        patched.setattr(_local, "cleared", clearing_once)
        writer.save_local(3, dataclasses.replace(state, step=state.step + 1), None)
        writer.wait()
    assert failed and [skip.step for skip in writer.skips] == [3] and writer.latest == 2, writer.skips


def test_a_read_of_a_local_directory_standing_absent_lists_no_save_a_first_publication_made_after(
        tmp_path, monkeypatch):
    """A handle whose local directory does not stand as its read takes the directory's lock lists none of its
    saves, though a first publication makes the directory and a save in it before the read lists; once it
    stands, the next read lists that save (row 21556: the read listed it with no lock held, which a move could
    take from under it before the read)."""
    from dew.checkpoints import _local

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    writer = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "written"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()
    reader = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "read"), local_every=1)
    stood = _local._stood

    def published(directory: str, moving: bool):
        held = stood(directory, moving)
        if held is None and not Path(directory).exists():
            shutil.copytree(writer.local_path, directory)
        return held

    with monkeypatch.context() as patched:
        patched.setattr(_local, "_stood", published)
        assert reader.local_save(2) is None
    assert reader.local_save(2) == writer.local_save(2) is not None


def test_an_interrupt_anywhere_in_a_wait_for_a_projections_deletion_leaves_its_worker_free_to_end():
    """A wait for process 0's deletion of what a projection cut (`_room.Deletion`), interrupts let in as a
    settle lets them in, an interrupt landing at each point of the wait's own code and its condition's in
    turn: each leaves the deletion's worker free to say it ended (row 21555: Python's own event took its lock
    in a block an interrupt landed past the opening of, and the worker waited for it for ever)."""
    import itertools
    import time

    from process_support import interrupted_at

    from dew._interrupts import interrupts_held, interrupts_let
    from dew.checkpoints._room import Deletion

    def settled(deletion: Deletion) -> None:
        with interrupts_held():  # As the settle waits, the interrupts it lets in.
            interrupts_let(deletion.ended.wait)

    for landing in itertools.count():
        release = threading.Event()
        deletion = Deletion(lambda failures, release=release: release.wait(30))
        threading.Timer(0.2, release.set).start()
        waits = (type(deletion.ended).wait, threading.Condition.__enter__, threading.Condition.wait)
        interrupted = interrupted_at(landing, waits, settled, deletion)
        release.set()
        deadline = time.monotonic() + 30
        while not deletion.ended.is_set() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert deletion.ended.is_set(), landing
        if not interrupted:
            break


def test_a_local_save_inside_a_kept_read_lets_its_listing_go_so_the_read_after_it_lists_again(tmp_path):
    """A kept read of a run's local saves (`Checkpoints.standing`) names where step 2's save stands, then
    writes step 2 again, which sets that save aside: the read after it names the set-aside copy, the pool's
    saves listed again (the review of the swept reads' fix: a move inside a kept read left its listing naming
    the save's old place, as a writer's move in the wait for it did)."""
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=2)
    writer = Checkpoints(str(tmp_path / "run"), local_directory=str(tmp_path / "local"), local_every=1)
    writer.save_local(2, state, None)
    writer.wait()

    def read_around_a_save() -> tuple[str, str]:
        before = writer.source(2)
        writer.save_local(2, dataclasses.replace(state, step=state.step + 5), None)
        return before, writer.source(2)

    sources = writer.standing(read_around_a_save)
    writer.wait()
    assert sources == (writer.local_path, str(Path(writer.local_path) / ASIDE)), sources


def test_a_configured_resumes_after_hook_waits_on_a_second_handles_local_save_of_its_last_step(tmp_path):
    """A configured run resuming from its local save holds its saves still from its choice of that step until
    its state is placed (`selecting`, closed by the fit): its `after` hook, run once it has trained, waits
    for a second handle's local save of the step the run ended at, which sets the run's own copy of that
    step aside, and that save lands (Code-12's review: the configured run held its read through its whole
    fit and its hook, where that save waited on it for ever)."""
    def config(steps: int) -> RunConfig:
        return RunConfig(trainer=TrainerConfig(checkpoint_dir=str(tmp_path / "runs"), steps=steps,
                                               checkpoint_every=1, local_directory=str(tmp_path / "local"),
                                               local_every=1, log_every=1, eval_every=None))

    def data() -> Loader:
        return Loader(lambda partition: Counting(), None, None, BATCH)

    config(2).train(Regression(), data(), name="run")
    outcome = []

    def after(state, directory: str) -> None:
        def copied() -> None:
            # The run's own handle on its local tier, which first reads the run's copy of its last step.
            with config(3).trainer.checkpoints("run") as second:
                ended = second.local_save(int(state.step))
                second.save_local(int(state.step), state, None)
                second.wait()
                outcome.append(ended is not None and second.local_save(int(state.step)) not in (None, ended))

        thread = threading.Thread(target=copied)
        thread.start()
        thread.join(60)
        outcome.append(thread.is_alive())

    state = config(3).train(Regression(), data(), name="run", after=after)
    assert (int(state.step), outcome) == (3, [True, False]), outcome


def test_a_local_copy_an_earlier_dew_wrote_without_a_save_id_is_read_and_kept_past_the_next_save(tmp_path):
    """A local step as an earlier Dew wrote it, its record naming no save id nor asking for the pool's
    agreement (`_local.AGREED`): a fresh handle reads it as the latest, and the next save keeps it beside the
    new step, as it keeps the step before every save it writes (the review of row 21655's fix: such a copy
    read as one no evidence published, and the next save deleted it)."""
    from dew.checkpoints import _local

    state, local, writer, _ = saved_locally(tmp_path)
    step = Path(writer.local_path) / "2"
    writer.close()
    header = step / "_CHECKPOINT_METADATA"
    written = json.loads(header.read_text())
    for key in ("save", "agreed"):
        written["custom_metadata"].pop(key)
    header.write_text(json.dumps(written))
    (step / _local.AGREED).unlink()
    reader = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1)
    assert reader.latest == 2 and reader.local_save(2) is None
    reader.save_local(3, dataclasses.replace(state, step=state.step + 1), None)
    reader.wait()
    assert reader.latest == 3 and step.exists()


def test_a_local_step_written_again_keeps_its_earlier_copy_until_the_new_one_lands(tmp_path):
    """A step whose copy a host's disk holds, written there again, the new write failing with no space as it
    commits: the earlier copy stays the step's, the failed write skipped, read by the next run's
    checkpoints."""
    state, local, writer, first = saved_locally(tmp_path)

    def full() -> None:
        raise nospace(2)

    with local_commits(writer.local_path, {2: full}):
        writer.save_local(2, state, None)
        writer.wait()
    reader = Checkpoints(str(tmp_path / "run"), local_directory=local, local_every=1)
    assert first is not None and (reader.latest, reader.local_save(2)) == (2, first)


@pytest.mark.distributed
def test_a_pool_reads_the_one_save_of_a_rewritten_local_step_its_disks_hold_whole_wherever_a_kill_left_them(
        tmp_path):
    """Two processes holding each its own shards of a local step written twice, both copies landed: each disk
    holds the new save in the step's place and the earlier one set aside. Where one process's earlier copy is
    gone (a kill as the next save made room), the pool reads the new save; where one process's new copy is
    gone (a kill before it landed there, or as it was cleared), the pool reads the earlier save, where each
    process holds it, and leaves the other process's new copy as it stands. The two saves hold other
    weights, and each process restores its own shards of the one the pool reads, neither the other save's
    nor a mix of the two (row 21569: both saves held the same weights and none was restored, so a stale or
    mixed read passed)."""
    flags = {"script": ROOM_WORKER, "devices": 1}
    written = run_pool("replace_local", tmp_path / "written", 2, **flags)
    first, second = written[0]["first"], written[0]["second"]
    disks = [Path(report["local"]).relative_to(tmp_path / "written" / "local") for report in written]
    held = [tmp_path / "written" / "local" / disk for disk in disks]
    assert first != second and [(saved(disk / "2"), saved(disk / "replaced" / "2")) for disk in held] == [
        (second, first)] * 2, written

    def arranged(name: str, change) -> Path:
        root = tmp_path / name
        shutil.copytree(tmp_path / "written" / "local", root / "local")
        change([root / "local" / disk for disk in disks])
        return root

    cleaned = arranged("cleaned", lambda local: shutil.rmtree(local[0] / "replaced" / "2"))
    uncommitted = arranged("uncommitted", lambda local: shutil.rmtree(local[0] / "2"))
    newer, earlier = run_pools(("reread_local", cleaned, 2, flags), ("reread_local", uncommitted, 2, flags))
    assert [(report["latest"], report["save"], report["placed"]) for report in newer] == [
        (2, second, second)] * 2, newer
    assert [(report["latest"], report["save"], report["placed"]) for report in earlier] == [
        (2, first, None), (2, first, second)], earlier
    weights = [report["weights"] for report in written]
    assert all(earlier_weights != later for earlier_weights, later in weights), weights
    assert [report["weights"] for report in newer] == [later for _, later in weights], (newer, weights)
    assert [report["weights"] for report in earlier] == [own for own, _ in weights], (earlier, weights)
    # Each names the directory of the save it reads (row 21349: the step's own, where it read the earlier save
    # set aside).
    assert [report["source"] for report in (*newer, *earlier)] == [
        str(disk) for disk in (*disks, *(disk / "replaced" for disk in disks))], (newer, earlier)


@pytest.mark.distributed
def test_a_first_local_copy_one_host_has_no_room_to_make_its_directory_for_is_skipped_on_every_process(
        tmp_path):
    """Two processes whose first local copy finds rank 1's disk with no room to make its local directory as
    its writer opens: every process skips that copy alike, as one with no space is, and trains on, the
    copies after it landing on both disks. Where that copy is the run's one, every process settles it as the
    run ends, rank 0 keeping its own copy and rank 1 holding none. Where rank 1 is refused its directory for
    want of permission, every process skips the copy alike, rank 1's writer never opened and nothing in
    flight there (row 21655: every process raised it). After each, the pool's own save lands on every
    process, rank 0's count of Orbax's saves ahead by the copy it began (`operations_aligned`)."""
    flags = {"script": ROOM_WORKER, "devices": 1}
    first, only, refused = run_pools(("first_local_full", tmp_path / "first", 2, flags),
                                     ("only_local_full", tmp_path / "only", 2, flags),
                                     ("refused_local", tmp_path / "refused", 2, flags))
    assert [(report["step"], report["local"]) for report in first] == [(3, [2, 3])] * 2, first
    assert [report["reported"] for report in first] == [[1], []], first
    assert [(report["step"], report["local"]) for report in only] == [(1, [1]), (1, [])], only
    assert [(report["raised"], report["committed"], report["skipped"]) for report in refused] == [
        (None, [1], [1])] * 2, refused


def saved(step: Path) -> str | None:
    """The id of the save committed at `step`, a step's directory; None where none is."""
    header = step_header(epath.Path(step))
    return None if header is None else (header.custom_metadata or {}).get("save")


@pytest.mark.parametrize("failure", [
    lambda step: PermissionError(errno.EACCES, f"Permission denied writing step {step}"),
    lambda step: OSError(errno.EROFS, f"Read-only file system writing step {step}"),
    lambda step: OSError(errno.EIO, f"Input/output error writing step {step}"),
    lambda step: OSError(errno.ESTALE, f"Stale file handle writing step {step}"),
    lambda step: _step_records.UnsharedDirectory(f"process 1 does not see the directory at step {step}")])
def test_a_save_its_storage_fails_mid_run_is_skipped_said_and_the_run_saves_on_past_it(tmp_path, failure):
    """A save mid-run that fails for a permission, a read-only filesystem, an I/O error, a stale NFS handle
    or a directory a process does not see, on a disk stating no room at all, is a fault of its storage and
    no full disk (`_room.faulted`): skipped, its cause, its process and its remedy recorded, no step deleted,
    its local copy written as ever, the store opened again for the next save, which lands, and the run trains
    on (row 21655: every failure but a full disk ended a run two hours in)."""
    directory, tracker = str(tmp_path / "run"), RecordingTracker()
    checkpoints = Quoted(directory, scheduled({3: 1}), failure, room=Stated(0), keep=10,
                         local_directory=str(tmp_path / "local"), local_every=1)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
                      tracker=tracker)
    state = trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=1)
    assert int(state.step) == 4 and checkpoints.refused == [3] and checkpoints.committed() == [1, 2, 4]
    (skip,) = [record for _, record in tracker.artifacts if isinstance(record, CheckpointSkipped)]
    assert (skip.directory, skip.step, skip.ranks, skip.cause.split(":")[0]) == (
        checkpoints.directory, 3, (0,), type(failure(3)).__name__)
    assert skip.remedy and checkpoints.skipped == [3]
    copies = [at for at, record in tracker.artifacts
              if isinstance(record, CheckpointRequested) and record.local]
    assert copies == [1, 2, 3, 4], copies


@pytest.mark.parametrize("failure", [ValueError, FileNotFoundError])
def test_a_save_its_retention_predicate_fails_ends_the_run_on_a_disk_with_room_or_none(tmp_path, failure):
    """A retention predicate (`Keep.where`) that raises as Orbax plans a save's retention, within the save,
    is the program's own code: its failure ends the run, whatever it raises, an `OSError` as a sidecar file
    it reads goes missing among them, on a disk with room or one stating none, no save skipped nor any step
    deleted for room (the review of row 21655's fix: it was skipped as a storage fault)."""
    def where(kept) -> bool:
        if kept.step >= 3:
            raise failure("the retention predicate's own failure")
        return False

    for name, room in (("room", Stated(1 << 60)), ("full", Stated(0))):
        checkpoints = Roomed(str(tmp_path / name), room=room, keep=Keep(latest=10, where=where))
        trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
        with pytest.raises(failure):
            trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=1)
        assert (checkpoints.skipped, checkpoints.committed()[:2]) == ([], [1, 2]), name


def test_a_runs_persistent_saves_write_no_local_copy_its_local_cadence_does_not_ask(tmp_path):
    """A run saving every second step and copying every third to its host's disk: each persistent save
    writes no local copy its local cadence does not ask, each copy landing on its own cadence (the review of
    row 21655's fix: the last save's local rescue, bound in the flag saying a copy was due, staged one beside
    every persistent save)."""
    tracker = RecordingTracker()
    checkpoints = Checkpoints(str(tmp_path / "run"), keep=10, local_directory=str(tmp_path / "local"),
                              local_every=3)
    Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
            tracker=tracker).fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=6,
                                 checkpoint_every=2)
    requested = [(at, record.local) for at, record in tracker.artifacts
                 if isinstance(record, CheckpointRequested)]
    assert sorted(at for at, local in requested if local) == [3, 6], requested
    assert sorted(at for at, local in requested if not local) == [2, 4, 6], requested
    assert checkpoints.committed() == [2, 4, 6] and checkpoints.latest == 6


def test_a_save_its_code_fails_on_a_full_disk_ends_the_run_untouched(tmp_path):
    """A save that fails on a leaf it cannot serialize (a `TypeError` within its storage writes), on a disk
    stating no room at all, is no fault of its storage (`_room.BUGS`): the run ends with its own error, no
    step deleted or skipped."""
    directory = str(tmp_path / "run")
    def failure(step: int) -> BaseException:
        return TypeError(f"step {step}'s state holds a leaf no handler serializes")

    checkpoints = Quoted(directory, scheduled({3: 1}), failure, room=Stated(0), keep=10)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
    with pytest.raises(TypeError):
        trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=1)
    assert checkpoints.refused == [3] and checkpoints.skipped == [] and checkpoints.committed() == [1, 2]


def test_a_save_its_own_ranking_refuses_on_a_full_disk_raises_and_deletes_nothing(tmp_path):
    """A save refused before it writes (its ranking's direction turned on a run whose steps ranked the
    metric the other way, `Checkpoints._ranked`), on a disk stating no room, after it counted its bytes: its
    `ValueError` is the save's own and no storage write's (`Checkpoints._storage`), so it is raised, no step
    deleted or skipped, as on any disk."""
    from dew.checkpoints import Ranking

    checkpoints = Roomed(str(tmp_path / "run"), room=Stated(0), keep=10)
    tree = {"x": np.arange(4.0, dtype=np.float32)}

    def saving(step: int, mode: str):
        return lambda: checkpoints.save(step, tree, ranking=Ranking("loss", float(step), mode=mode))

    for step in (1, 2):
        assert checkpoints.written(step, saving(step, "min"), final=False, say=print)
    with pytest.raises(ValueError):
        checkpoints.written(3, saving(3, "max"), final=False, say=print)
    assert checkpoints.skipped == [] and checkpoints.committed() == [1, 2]


def test_a_quota_failure_its_filesystem_states_room_for_waits_out_its_backoff(tmp_path):
    """A run's last save refused for its quota (EDQUOT) while its filesystem states room to spare, as a
    quota leaves it: its wait for room is not ended by the stated room, which never grew, so within a
    3 s wait the save is tried once more, after it, and its failure raised; nothing is deleted."""
    directory = str(tmp_path / "run")
    checkpoints = Quoted(directory, scheduled({2: 1 << 30}), quota, room=Stated(1 << 60), keep=10, wait=3.0)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
    with pytest.raises(OSError) as raised:
        trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=2, checkpoint_every=1)
    assert raised.value.errno == errno.EDQUOT
    assert checkpoints.refused == [2, 2] and checkpoints.committed() == [1]


def _io_error(step: int) -> BaseException:
    return OSError(errno.EIO, f"Input/output error writing step {step}")


def test_a_runs_last_save_its_storage_fails_holds_its_state_and_lands_on_sigusr1_once_fixed(tmp_path):
    """A run's last save failing with an I/O error, which no full disk explains: the run holds its trained
    state and tries the save again, at once on SIGUSR1 once the storage takes it, and lands it, the run
    ending whole (row 21655: the run ended at the first failure, its trained state lost)."""
    directory, failing, taken, late = str(tmp_path / "run"), threading.Event(), [], threading.Event()
    failing.set()

    def refuses(step: int, size: int) -> bool:
        if not failing.is_set():
            # Whether the storage took the save more than 10 s after it was fixed: a wait SIGUSR1 did not end.
            taken.append((step, late.is_set()))
        return failing.is_set() and step == 4

    checkpoints = Quoted(directory, refuses, _io_error, room=Stated(1 << 60), keep=10, wait=120.0)
    with lifted(lambda: 4 in checkpoints.refused, failing.clear, late):
        state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
            Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=2)
    assert int(state.step) == 4 and checkpoints.refused == [4] and taken == [(4, False)], taken
    assert checkpoints.committed() == [2, 4] and checkpoints.skipped == []


def test_a_ranked_evaluation_whose_store_will_not_open_past_a_skipped_save_ranks_opening_none(tmp_path):
    """A run saving every second step and ranking its saves by a validation split it scores every third, step
    2's save failing with an I/O error, which lets the store's manager go (`_room.reopened`), and the store
    failing to open again past it: step 3's evaluation ranks its score opening no store, its save meets the
    store still down and is skipped, and the run saves steps 4 and 5 and ends (row 21681: the ranking opened
    the store past every recovery, and ended the run; row 21729: every process opened it to rank)."""
    from test_checkpoint_ranking import NEAR, trained

    made: list[Unreachable] = []

    def store(directory: str, keep: int) -> Unreachable:
        made.append(Unreachable(directory, scheduled({2: 1}), _io_error, keep=keep))
        return made[-1]

    ran = trained(tmp_path / "run", 10, store=store, checkpoint_every=2, eval_every=3, best=NEAR)
    (checkpoints,) = made
    assert (int(ran.state.step), checkpoints.refused, checkpoints.unopened) == (5, [2], [2])
    assert (checkpoints.skipped, checkpoints.committed()) == ([2, 3], [4, 5])


@pytest.mark.parametrize("rescue", ["empty", "foreign"])
def test_a_configured_runs_rescued_last_save_carries_its_record_and_never_enters_another_runs(
        tmp_path, monkeypatch, rescue):
    """A configured run whose directory's storage fails every save, its last save rescued into the directory
    `DEW_CHECKPOINT_RESCUE_DIR` names: an empty one, which the run claims by creating its own record there,
    takes the save under that record, which rebuilds the run; one another run's record stands in is refused
    and left as it was, and the run's last save, never taken, raises its storage's failure past the run's
    wait (row 21683: the rescue wrote a record of a run defined in Python, which no load rebuilds, or wrote
    the step into the other run)."""
    runs, moved = tmp_path / "runs", tmp_path / rescue
    config = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=2, checkpoint_every=2,
                                             log_every=1, eval_every=None, checkpoint_wait=1.0))
    other = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=7))
    if rescue == "foreign":
        other.save(str(moved))
    saving = ocp.CheckpointManager.save

    def failing(manager, step, *given, **asked):
        if Path(str(manager.directory)).parent == runs:
            raise OSError(errno.EIO, f"Input/output error writing step {step}")
        return saving(manager, step, *given, **asked)

    monkeypatch.setattr(ocp.CheckpointManager, "save", failing)
    monkeypatch.setenv("DEW_CHECKPOINT_RESCUE_DIR", str(moved))
    held = {path.name: path.read_text() for path in moved.iterdir()} if moved.exists() else {}
    if rescue != "empty":
        with pytest.raises(OSError):
            config.train(Regression(), Loader(lambda partition: Counting(), None, None, BATCH), name="run")
        assert {path.name: path.read_text() for path in moved.iterdir()} == held
        return
    state = config.train(Regression(), Loader(lambda partition: Counting(), None, None, BATCH), name="run")
    assert int(state.step) == 2 and committed_steps(moved) == [2]
    assert RunConfig.load(str(moved)).trainer.steps == 2


def test_a_configured_run_whose_record_its_storage_fails_at_its_start_trains_and_writes_it_at_its_save(
        tmp_path, monkeypatch):
    """A fresh configured run whose directory's storage fails the write of its record as the run starts, once:
    the run's start says it and trains on, and its first save writes the record and lands, the record one
    that rebuilds the run (row 21680: the record was written before the fit's check of its directory, and its
    failure ended the run before that check said anything)."""
    runs, failed = tmp_path / "runs", []

    def failing(publish):
        # The record's first publication, by a link or a rename, whichever its write makes.
        def published(source, target, *given, **asked):
            if Path(target).name == "run.json" and not failed:
                failed.append(target)
                raise OSError(errno.EIO, f"Input/output error writing {target}")
            return publish(source, target, *given, **asked)
        return published

    monkeypatch.setattr(os, "link", failing(os.link))
    monkeypatch.setattr(os, "replace", failing(os.replace))
    config = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=2, checkpoint_every=1,
                                             log_every=1, eval_every=None))
    state = config.train(Regression(), Loader(lambda partition: Counting(), None, None, BATCH), name="run")
    assert int(state.step) == 2 and len(failed) == 1 and committed_steps(runs / "run") == [1, 2]
    assert RunConfig.load(str(runs / "run")).trainer.steps == 2


def test_a_runs_last_save_waiting_through_a_storm_of_sigusr1_lands_once_its_storage_takes_it(tmp_path):
    """A run's last save its storage fails, waiting while SIGUSR1 reaches its process as fast as a thread can
    send it, each signal taken by the wait at any point of it: the wait never stops for good, and once the
    storage takes the save the next signal lands it and the run ends (row 21708: the signal's handler took a
    lock the wait it interrupted held, and process 0 waited for ever)."""
    reports = run_pool("signalled_wait", tmp_path, 1, script=ROOM_WORKER, devices=1, timeout=240)
    assert reports == [{"step": 4, "committed": [2, 4]}], reports


@pytest.mark.parametrize("failure", ["io", "transport"])
@pytest.mark.parametrize("resume", ["auto", "never", "never_beside"])
def test_a_run_whose_persistent_listing_fails_at_its_start_resumes_its_local_step_or_starts_afresh(
        tmp_path, monkeypatch, resume, failure):
    """A run whose updates pool two steps, its persistent checkpoints' every listing failing until it first
    saves, with an I/O error or as a bucket's transport fails, raising no `OSError`, and every read of the
    scores published beside them, trained to its third step, one into an update: resuming ("auto"), it
    resumes the step its local tier holds as that save recorded it, said, lists the tier no more as it
    starts, ends rolled back to that step, whose save the recovered tier holds already, and once it has,
    reads the scores published for that step since; started afresh ("never"), it lists nothing to choose a
    step and trains from its first, the directory's failure said, and is refused where its local tier holds a
    step (row 21711: the listing's failure ended the run, a valid local save beside it, or one that resumes
    none; its review: a fresh run trained beside the local step the failed listing hid; row 21743: the resume
    read the step's published scores from the failed tier, which ended it; row 21784: a transport's failure
    was read as the program's; row 21785: the step's scores published past the resume were never read; row
    21811: its start listed the tier again, which ended it; row 21840: its end saved the step there again,
    which Orbax refused)."""
    directory, local, made, failing = str(tmp_path / "run"), str(tmp_path / "local"), [], []

    class Recovering(Checkpoints):
        """Checkpoints whose directory lists again once the run saves there."""

        def save(self, step, *given, **asked):
            failing.clear()
            super().save(step, *given, **asked)

    def trainer(tracker=None):
        made.append(Recovering(directory, local_directory=local, local_every=1, keep=10))
        return Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=made[-1],
                       tracker=tracker, accumulation=2)

    data = Loader(lambda partition: Counting(), None, None, BATCH)
    if resume != "never":
        trainer().fit(data, steps=2, checkpoint_every=2)
    names, failed = type(ocp.step.standard_name_format()), []
    find_all = names.find_all

    def listed(name_format, root):
        if failing and Path(str(root)) == Path(directory):
            failed.append(str(root))
            if failure == "transport":
                raise TransportError(f"the transport ended listing {root}")
            raise OSError(errno.EIO, f"Input/output error listing {root}")
        return find_all(name_format, root)

    paths = type(epath.Path(directory))
    read = paths.read_text

    def reading(path, *given, **asked):
        if Path(str(path)).parent == Path(directory) / SCORES:
            raise OSError(errno.EIO, f"Input/output error reading {path}")
        return read(path, *given, **asked)

    tracker = RecordingTracker()
    failing.append(True)
    with monkeypatch.context() as patched:
        patched.setattr(names, "find_all", listed)
        patched.setattr(paths, "read_text", reading)
        if resume == "never_beside":
            with pytest.raises(ValueError):
                trainer().fit(data, steps=3, checkpoint_every=2, resume="never")
            assert len(failed) == 1
            return
        state = trainer(tracker).fit(data, steps=3, checkpoint_every=2, resume=resume)
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    outcome = (int(state.step), started.start_step, len(failed), committed_steps(tmp_path / "run"))
    assert outcome == (2, 2 if resume == "auto" else 0, 1, [2]), outcome
    if resume == "auto":
        made[-1].scored(2, {"val/loss": 1.0}, control={"late": 1})
        assert made[-1].control(2)["late"] == 1


def test_a_configured_run_whose_standing_record_its_storage_cannot_read_trains_and_replaces_it(
        tmp_path, monkeypatch):
    """A fresh configured run in a directory holding a record of an earlier attempt and no step, whose first
    read of that record fails with an I/O error: the run starts, trains and replaces the record with its own
    at its first save (row 21726: the record was read before the fit's recovery, and its failure ended the
    run)."""
    runs, failed = tmp_path / "runs", []
    config = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=2, checkpoint_every=1,
                                             log_every=1, eval_every=None))
    RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=7)).save(str(runs / "run"))
    paths = type(epath.Path(str(runs)))
    read = paths.read_text

    def reading(path, *given, **asked):
        if path.name == "run.json" and not failed:
            failed.append(str(path))
            raise OSError(errno.EIO, f"Input/output error reading {path}")
        return read(path, *given, **asked)

    monkeypatch.setattr(paths, "read_text", reading)
    state = config.train(Regression(), Loader(lambda partition: Counting(), None, None, BATCH), name="run")
    assert int(state.step) == 2 and len(failed) == 1 and committed_steps(runs / "run") == [1, 2]
    assert RunConfig.load(str(runs / "run")).trainer.steps == 2


def test_a_save_whose_records_bucket_transport_fails_is_skipped_and_the_run_saves_on(tmp_path, monkeypatch):
    """A run's first save, whose write of the run's record fails as a bucket's transport fails, raising no
    `OSError`: a fault of the save's storage, skipped, and the run saves on (row 21727: the record's write
    stood outside the save's storage seam, and the transport's failure ended the run)."""
    link, failed = os.link, []

    def linking(source, target, *given, **asked):
        if Path(target).name == "run.json" and not failed:
            failed.append(target)
            raise TransportError(f"the transport ended writing {target}")
        return link(source, target, *given, **asked)

    monkeypatch.setattr(os, "link", linking)
    checkpoints = Checkpoints(str(tmp_path / "run"), keep=10)
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=3, checkpoint_every=1)
    assert (int(state.step), checkpoints.skipped, checkpoints.committed()) == (3, [1], [2, 3])


def test_a_save_finding_another_runs_record_in_its_directory_clears_nothing_of_that_runs(tmp_path):
    """A configured run's directory taken by another run as its second save fails, that run's record and its
    write in flight left there: the run's next save refuses to write beside them, a fault of its storage, and
    clears nothing of the other run's, its last save raising past its wait (row 21728: the refusal cleared the
    other run's partial write as though the run had made it)."""
    directory = tmp_path / "run"
    other = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(tmp_path), steps=7))

    class Taken(Quoted):
        """Its directory taken by the other run as its third save begins, the other's write in flight."""

        def save(self, step, *options, **named):
            if step == 3:
                other.save(str(directory))
                (directory / "9.orbax-checkpoint-tmp-1").mkdir()
            super().save(step, *options, **named)

    checkpoints = Taken(str(directory), scheduled({2: 1}), _io_error, room=Stated(1 << 60), keep=10, wait=0.0)
    checkpoints.hold_run(RunConfig(trainer=TrainerConfig(checkpoint_dir=str(tmp_path), steps=3)).record())
    with pytest.raises(OSError):
        Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
            Loader(lambda partition: Counting(), None, None, BATCH), steps=3, checkpoint_every=1)
    assert (directory / "9.orbax-checkpoint-tmp-1").is_dir() and checkpoints.committed() == [1]
    assert RunConfig.load(str(directory)).trainer.steps == 7


def test_a_save_whose_store_reopens_past_its_buckets_transport_failing_is_skipped_and_the_run_saves_on(
        tmp_path):
    """A run saving every step, step 2's save failing with an I/O error, which lets the store's manager go,
    and the store's reopening at step 3 failing as a bucket's transport fails, raising no `OSError`: both
    saves are skipped, faults of the run's storage, and the run saves step 4 and ends (row 21747: the
    reopening stood outside the save's storage seam, and the transport's failure ended the run)."""
    def transported(step: int) -> BaseException:
        return TransportError(f"the transport ended reopening the store past step {step}")

    checkpoints = Unreachable(str(tmp_path / "run"), scheduled({2: 1}), _io_error, keep=10,
                              reopening=transported)
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
        Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=1)
    assert (int(state.step), checkpoints.unopened) == (4, [2])
    assert (checkpoints.skipped, checkpoints.committed()) == ([2, 3], [1, 4])


def test_a_late_score_whose_buckets_transport_fails_is_said_and_the_run_saves_on(tmp_path, monkeypatch):
    """A late score of a saved step (`Checkpoints.scored`), its publication failing as a bucket's transport
    fails, raising no `OSError`: said, the step's scores unpublished, and the run saves its next step (row
    21747: the publication was no storage seam, and the transport's failure ended the run)."""
    from dew.checkpoints import _published

    def refused(path, text):
        raise TransportError(f"the transport ended writing {path}")

    with Checkpoints(str(tmp_path / "run"), keep=10) as checkpoints:
        checkpoints.save(1, {"w": np.ones(2, np.float32)})
        checkpoints.wait()
        with monkeypatch.context() as patched:
            patched.setattr(_published, "write_atomically", refused)
            checkpoints.scored(1, {"val/loss": 1.0})
        checkpoints.save(2, {"w": np.zeros(2, np.float32)})
        checkpoints.wait()
        assert checkpoints.committed() == [1, 2]
        assert "val/loss" not in next(kept for kept in checkpoints.kept() if kept.step == 1).metrics


def test_a_steps_inventory_read_unopened_is_read_as_committed_opening_no_store(tmp_path):
    """A run's two saved steps, listed by a handle on the run that opened no store (`Checkpoints.kept`'s
    `opened`, as process 0 reads a ranking's inventory alone), its store failing to open: its newest step is
    read (`Checkpoints.latest`) from the steps it cached, opening no store, whose opening meets every process
    (row 21745: a cached step's check opened the store on process 0 alone)."""

    class Unopenable(Checkpoints):
        def _opened(self):
            raise OSError(errno.EIO, "Input/output error opening the store")

    with Checkpoints(str(tmp_path / "run"), keep=10) as saves:
        saves.save(1, {"w": np.ones(2, np.float32)})
        saves.save(2, {"w": np.zeros(2, np.float32)})
        saves.wait()
    reopened = Unopenable(str(tmp_path / "run"), keep=10)
    assert [kept.step for kept in reopened.kept(opened=False)] == [1, 2] and reopened.latest == 2


def test_a_configured_run_of_weights_alone_rerun_longer_beside_them_saves_under_its_own_record(
        tmp_path, monkeypatch):
    """A configured run whose every save holds its weights alone, trained for two steps saving each, then
    trained again under its name for four saving every third, which resumes neither and starts beside them,
    its computation theirs: its resume reads the record it was let beside, resuming none of that record's
    fields, groups or pins, and the run replaces it and saves its steps (row 21748: its resume read no
    record beside a model's steps alone, and its record refused the earlier one as another run's at every
    save; row 21782: the record it was let beside was the one its fresh state resumed the groups of)."""
    runs, save = tmp_path / "runs", Checkpoints.save

    def weights(checkpoints, step, *given, weights_only=False, **asked):
        return save(checkpoints, step, *given, weights_only=True, **asked)

    def config(steps: int, every: int) -> RunConfig:
        return RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=steps, checkpoint_every=every,
                                               checkpoint_wait=0, log_every=1, eval_every=None))

    data = Loader(lambda partition: Counting(), None, None, BATCH)
    with monkeypatch.context() as patched:
        patched.setattr(Checkpoints, "save", weights)
        config(2, 1).train(Regression(), data, name="run")
    let = config(4, 3).trainer.read_resume("run", lambda read: (read.selected.step, read.admitted is not None,
                                                                read.record))
    assert let == (None, True, None)
    state = config(4, 3).train(Regression(), data, name="run")
    assert int(state.step) == 4 and committed_steps(runs / "run")[-2:] == [3, 4]
    assert RunConfig.load(str(runs / "run")).trainer.steps == 4


def test_a_configured_run_extended_past_its_local_step_saving_nothing_is_continued_under_its_record(tmp_path):
    """A configured run copying each step to its host's disk and saving each, trained for three; then
    extended to four under its name saving nothing (`checkpoint_final=False`), whose record replaces the
    run's; then continued to six: it resumes its local step 3 as that step recorded its run, replaces the
    extended run's record and saves its steps (row 21812: the local step's record was read as the one the
    root held, and the extended run's was refused as another run's at every save)."""
    runs, local = tmp_path / "runs", tmp_path / "local"

    def config(steps: int, every: int, final: bool = True) -> RunConfig:
        return RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=steps, checkpoint_every=every,
                                               checkpoint_final=final, checkpoint_wait=0, log_every=1,
                                               eval_every=None, local_directory=str(local),
                                               local_every=every))

    data = Loader(lambda partition: Counting(), None, None, BATCH)
    config(3, 1).train(Regression(), data, name="run")
    config(4, 100, final=False).train(Regression(), data, name="run")
    assert RunConfig.load(str(runs / "run")).trainer.steps == 4
    state = config(6, 2).train(Regression(), data, name="run")
    assert int(state.step) == 6 and committed_steps(runs / "run")[-2:] == [4, 6]
    assert RunConfig.load(str(runs / "run")).trainer.steps == 6


def test_a_fresh_run_whose_directory_it_could_not_list_refuses_it_at_its_first_save_writing_nothing(
        tmp_path, monkeypatch):
    """A run started afresh (`resume="never"`) in a directory holding another run's step 5, its listing
    failing as it starts as a bucket's transport fails: it trains, and its first save lists the directory
    again and refuses it, the directory as it stood (row 21814: the save wrote into the directory, and its
    retention of one step cut the other run's)."""
    directory = tmp_path / "run"
    data = Loader(lambda partition: Counting(), None, None, BATCH)
    earlier = Checkpoints(str(directory))
    Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=earlier).fit(
        data, steps=5, checkpoint_every=5)
    before = sorted(entry.name for entry in directory.iterdir())
    names, failed = type(ocp.step.standard_name_format()), []
    find_all = names.find_all

    def listed(name_format, root):
        if not failed and Path(str(root)) == directory:
            failed.append(str(root))
            raise TransportError(f"the transport ended listing {root}")
        return find_all(name_format, root)

    monkeypatch.setattr(names, "find_all", listed)
    checkpoints = Checkpoints(str(directory), keep=Keep(latest=1))
    with pytest.raises(ValueError):
        Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
            data, steps=2, checkpoint_every=1, resume="never")
    assert (sorted(entry.name for entry in directory.iterdir()), len(failed)) == (before, 1)


def test_a_fresh_handle_whose_steps_inventory_failed_to_read_refuses_a_turned_ranking_after(tmp_path):
    """A step saved ranked by a lower loss, then scored late twice by a fresh handle on the run, its first
    read of the step's record failing with an I/O error as the store opens: that score is said and
    unpublished, and the second, ranking the loss the other way, is refused, publishing nothing (row 21815:
    the store was held as the failed read left it, the run's rankings' directions unread, and the turned
    ranking published)."""
    from dew.checkpoints import Ranking

    with Checkpoints(str(tmp_path / "run"), keep=10) as saves:
        saves.save(1, {"w": np.ones(2, np.float32)}, ranking=Ranking("loss", 0.5, "min", 1))
        saves.wait()

    class Unread(Checkpoints):
        """A handle whose first read of a step's record fails."""

        failed = False

        def _cache_step(self, *given):
            if not self.failed:
                self.failed = True
                raise OSError(errno.EIO, "Input/output error reading a step's record")
            return super()._cache_step(*given)

    fresh = Unread(str(tmp_path / "run"), keep=10)
    with fresh:
        fresh.scored(1, {"val/loss": 1.0}, [Ranking("loss", 0.9, "min", 1)])
        with pytest.raises(ValueError):
            fresh.scored(1, {"val/loss": 1.0}, [Ranking("loss", 0.4, "max", 1)])
    assert fresh.failed and not (tmp_path / "run" / SCORES / "1.json").exists()


def test_a_save_skipped_as_it_landed_then_written_again_under_its_generation_publishes_its_scores(
        tmp_path, monkeypatch):
    """A fit's state saved as step 1 under one generation, its write committed and its wait then failing with
    an I/O error, as a bucket's transport fails past a commit it made: the save is skipped and the step lost;
    saved again under that generation, as a run's last save of a step its local copy names is, it lands as the
    step the store holds, and a late score published for it is read back (row 21852: the step stayed lost, and
    its scores were never published)."""
    waited, armed = ocp.CheckpointManager.wait_until_finished, []

    def wait(manager):
        waited(manager)
        if armed:
            armed.clear()
            raise OSError(errno.EIO, "Input/output error as the save's commit was acknowledged")

    monkeypatch.setattr(ocp.CheckpointManager, "wait_until_finished", wait)
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).initial_state()
    with Checkpoints(str(tmp_path / "run"), keep=10) as checkpoints:
        checkpoints.save(1, state, _save="generation-1")
        armed.append(True)
        checkpoints.wait()
        lost = checkpoints.lost(1)
        checkpoints.save(1, state, _save="generation-1")
        checkpoints.scored(1, {"val/loss": 1.0}, control={"late": 1})
        outcome = (lost, checkpoints.lost(1), checkpoints.control(1).get("late"))
    assert outcome == (True, False, 1), outcome


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["stale_plan", "unread_metrics", "unlooked_root"])
def test_a_pools_processes_reading_a_runs_steps_apart_keep_one_view_of_them(tmp_path, mode):
    """Two processes saving a run's steps, process 1 reading what they hold apart from process 0:
    `stale_plan`, process 1's view of the published scores stale, missing a ranked step's, as its later saves'
    retention is planned; `unread_metrics`, process 1's first read of a step's scores failing with an I/O
    error as a fresh handle's store opens for a late score; `unlooked_root`, its first look for the run's
    directory failing there as a bucket's transport fails. Every process holds the same steps, and none is
    left at a meeting its peer never comes to (row 21816: each process planned by its own view, and process 1
    dropped the step process 0 kept; row 21817: process 1's failed read left process 0 at Orbax's meeting
    past it; row 21841: its failed look left process 0 at the meeting Orbax's making of the directory
    holds)."""
    reports = run_pool(mode, tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert [report["steps"] for report in reports] == [reports[0]["steps"]] * 2, reports
    assert reports[0]["steps"] == ([1, 3] if mode == "stale_plan" else [1]), reports


def test_a_configured_run_resuming_its_local_step_past_its_failed_persistent_tier_reads_its_record_there(
        tmp_path, monkeypatch):
    """A configured run keeping a local step at each step, trained for three, then again under its name for
    four, its persistent tier's listing failing as it starts and its persistent record and cooldown record
    failing too: it resumes its local step 3, its root record's failed read said, reading the run's record
    and the step's pending cooldown off that step's own local save, and trains to its end (row 21783: the
    resume read them off the failed tier, which ended it)."""
    runs, local, failed = tmp_path / "runs", tmp_path / "local", []
    directory = runs / "run"

    def config(steps: int) -> RunConfig:
        return RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=steps, checkpoint_every=2,
                                               log_every=1, eval_every=None, local_directory=str(local),
                                               local_every=1))

    data = Loader(lambda partition: Counting(), None, None, BATCH)
    config(3).train(Regression(), data, name="run")
    journal = LocalTracker(directory / "tracking")
    before = len(journal.scalars())
    names, paths = type(ocp.step.standard_name_format()), type(epath.Path(str(directory)))
    find_all, exists = names.find_all, paths.exists

    def listed(name_format, root):
        if "listing" not in failed and Path(str(root)) == directory:
            failed.append("listing")
            raise OSError(errno.EIO, f"Input/output error listing {root}")
        return find_all(name_format, root)

    def looked(path):
        held = path.name in (RUN_FILE, "cooldown.json") and Path(str(path.parent)) == directory
        if held and path.name not in failed:
            failed.append(path.name)
            raise OSError(errno.EIO, f"Input/output error reading {path}")
        return exists(path)

    with monkeypatch.context() as patched:
        patched.setattr(names, "find_all", listed)
        patched.setattr(paths, "exists", looked)
        state = config(4).train(Regression(), data, name="run")
    # The run's journal, which both runs kept, logs no step of the second's before step 4: it resumed step 3.
    logged = {step for step, _ in journal.scalars()[before:]}
    assert (int(state.step), logged, failed) == (4, {4}, ["listing", RUN_FILE])


@pytest.mark.parametrize("refused", ["write", "close"])
def test_a_configured_run_whose_journal_its_storage_refuses_trains_and_says_so(tmp_path, monkeypatch, caplog,
                                                                                  refused):
    """A configured run whose own journal beside its checkpoints (`tracking`) its storage refuses, as a
    read-only mount refuses its writes, or as a full disk or an NFS client's late failure refuses its close:
    said once, and the run trains, saves and ends whole (row 21750: the journal's first record ended the
    run before its fit's checks of its storage; row 21787: its close ended a run past its last save)."""
    runs, opened = tmp_path / "runs", Path.open

    class Unflushed:
        """A journal's file whose close fails with no space left, its writes the file's own."""

        def __init__(self, handle):
            self.handle = handle

        def __getattr__(self, name: str):
            return getattr(self.handle, name)

        def close(self) -> None:
            self.handle.close()
            raise OSError(errno.ENOSPC, "No space left on device")

    def opening(path, mode="r", *given, **asked):
        journal = path.parent.name == "tracking" and "a" in mode
        if journal and refused == "write":
            raise OSError(errno.EROFS, f"Read-only file system: {path}")
        handle = opened(path, mode, *given, **asked)
        return Unflushed(handle) if journal else handle

    monkeypatch.setattr(Path, "open", opening)
    config = RunConfig(trainer=TrainerConfig(checkpoint_dir=str(runs), steps=2, checkpoint_every=1,
                                             log_every=1, eval_every=None))
    data = Loader(lambda partition: Counting(), None, None, BATCH)
    with caplog.at_level(logging.WARNING, logger="dew.training.tracker"):
        state = config.train(Regression(), data, name="run")
    said = [record for record in caplog.records if record.name == "dew.training.tracker"]
    assert int(state.step) == 2 and committed_steps(runs / "run") == [1, 2] and len(said) == 1, said


def test_a_late_score_turning_a_rankings_direction_on_a_fresh_handle_is_refused_publishing_nothing(
        tmp_path):
    """A step saved ranked by a lower loss, then scored late by a fresh handle on the run, its store never
    opened, ranking that loss the other way: refused, and no score published for the step (row 21780: the
    direction was checked before the store's opening read the run's, the score published, then refused)."""
    from dew.checkpoints import Ranking

    with Checkpoints(str(tmp_path / "run"), keep=10) as saves:
        saves.save(1, {"w": np.ones(2, np.float32)}, ranking=Ranking("loss", 0.5, "min", 1))
        saves.wait()
    with Checkpoints(str(tmp_path / "run"), keep=10) as fresh, pytest.raises(ValueError):
        fresh.scored(1, {"val/loss": 1.0}, [Ranking("loss", 0.4, "max", 1)])
    assert not (tmp_path / "run" / SCORES / "1.json").exists()


@pytest.mark.parametrize("read", ["frozen", "retention"])
def test_a_save_whose_buckets_transport_fails_reading_what_it_keeps_is_skipped_and_the_run_saves_on(
        tmp_path, monkeypatch, caplog, read):
    """A run saving every step whose second save's read of what the run keeps fails as a bucket's
    transport fails, raising no `OSError`: its frozen store's listing, beside a frozen base, before the save
    writes, which skips the save, a fault of its storage; or the published scores its retention plans by, a
    late score published for its first step, once the save's write is under way, which is said, every step
    kept, the save landing; the run saves its third (row 21786: those reads stood outside the save's storage
    seam, and the transport's failure ended the run)."""
    from dew.checkpoints._step_files import FROZEN_STORE

    armed, paths = [], type(epath.Path(str(tmp_path)))
    listing = paths.iterdir if read == "frozen" else paths.glob
    held = FROZEN_STORE if read == "frozen" else SCORES

    def failing(path, *given):
        if armed and path.name == held:
            armed.clear()
            raise TransportError(f"the transport ended listing {path}")
        return listing(path, *given)

    class Armed(Checkpoints):
        """Checkpoints whose second save's read fails: its frozen store's sweep, as the save begins, or its
        retention's, as Orbax plans it within the save's submission."""

        def save(self, step, *given, **asked):
            armed[:] = [True] if step == 2 and read == "frozen" else []
            super().save(step, *given, **asked)

        def _submit(self, persistent, step, *given):
            armed[:] = [True] if step == 2 and read == "retention" else []
            super()._submit(persistent, step, *given)

    monkeypatch.setattr(paths, "iterdir" if read == "frozen" else "glob", failing)
    checkpoints = Armed(str(tmp_path / "run"), keep=10)
    trainer = Trainer(Based() if read == "frozen" else Regression(), optax.sgd(0.01), key=jax.random.key(0))
    state = trainer.initial_state()
    taken = []
    with caplog.at_level(logging.WARNING, logger="dew.checkpoints._room"):
        for step in (1, 2, 3):
            saved = dataclasses.replace(state, step=state.step + step)
            write = functools.partial(checkpoints.save, step, saved)
            taken.append(checkpoints.written(step, write, final=False, say=print))
            checkpoints.wait()
            if step == 1:
                checkpoints.scored(1, {"val/loss": 1.0})
    planned = [record for record in caplog.records if "retention planned as it saves" in record.getMessage()]
    outcome = (taken, checkpoints.skipped, checkpoints.committed(), len(planned))
    assert outcome == (([True, False, True], [2], [1, 3], 0) if read == "frozen"
                       else ([True, True, True], [], [1, 2, 3], 1)), outcome
    checkpoints.close()


@pytest.mark.distributed
@pytest.mark.parametrize(("mode", "outcome"), [("planned_save", ([True, True, True], [1, 2, 3])),
                                               ("unlisted_generation", ([False, True], [1, 2]))])
def test_a_pools_save_one_process_reads_apart_ends_alike_on_every_process(tmp_path, mode, outcome):
    """Two processes saving a run's steps, process 1 reading what the store holds apart from process 0:
    `planned_save`, three steps, a late score published for the first, process 1's read of the published
    scores the second save's retention plans by failing with an I/O error, the save's write under way: said
    on both, every step kept, and every save lands on both; `unlisted_generation`, step 1 saved under one
    generation, then again under it through a fresh handle whose listing on process 1 misses the step, as a
    bucket's listing may lag its writes, then step 2: the second save of step 1 skipped on both, a fault of
    the store, and step 2 landing on both (row 21781: process 1 left the save as its peer went on to Orbax's
    meeting past the plan, which it never came to; row 21851: process 1 went on to the save's write as
    process 0 asked whether the store held its generation)."""
    reports = run_pool(mode, tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert [(report["taken"], report["committed"]) for report in reports] == [outcome] * 2, reports


@pytest.mark.distributed
def test_a_pools_ranking_read_by_process_0_alone_leaves_every_process_reading_its_steps_alike(tmp_path):
    """Two processes' saved steps, scored by a ranking, ranked against by a fresh handle on the run that
    opened no store, whose steps process 0 reads alone, then that handle's newest step read: every process
    ranks the worse score no candidate and reads step 2, none left at a store's opening its peers never
    came to (row 21745)."""
    reports = run_pool("unopened_inventory", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert [(report["candidates"], report["latest"]) for report in reports] == [(0, 2)] * 2, reports


@pytest.mark.distributed
def test_a_named_pools_resume_reads_the_runs_record_once_on_process_0(tmp_path):
    """Two processes training a configured run for two steps, then again under its name for four, resuming
    it, process 1's every read of the run's record failing with an I/O error: process 0 reads the record
    the resume admits and tells it to process 1, and the run trains to its end on both (row 21749: each
    process read it apart, and process 1's failure ended the run)."""
    reports = run_pool("named_resume", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert [report["steps"] for report in reports] == [4, 4], reports


def test_a_reopened_run_ranks_a_score_against_its_saved_ones_without_opening_its_store(tmp_path):
    """A run's step saved with a better score, read by a handle that opened no store: an evaluation's worse
    score enters no best-K set of one and a better one does, as process 0 reads the saved score beside the
    step (row 21729's review: the step's header holds no score, and the worse one was read as a winner)."""
    from dew.checkpoints import Ranking
    from dew.checkpoints._room import ranked_candidates

    with Checkpoints(str(tmp_path / "run"), keep=10) as saves:
        saves.save(1, {"w": np.ones(2, np.float32)}, ranking=Ranking("loss", 0.5, "min", 1))
        saves.wait()
    reopened, better = Checkpoints(str(tmp_path / "run"), keep=10), Ranking("loss", 0.1, "min", 1)
    assert ranked_candidates(reopened, [Ranking("loss", 0.9, "min", 1)]) == ()
    assert ranked_candidates(reopened, [better]) == (better,)


def test_a_runs_last_save_its_storage_never_takes_writes_its_local_copy_then_raises(tmp_path):
    """A run's last save its storage fails past the run's wait (none, here): the run writes its local copy of
    the last step, so the weights it trained stand on its host's disk, and then raises its storage's own
    failure (row 21655). An interrupt in that save ends the run at once, no wait held for it, nor any local
    copy written."""
    directory, local = str(tmp_path / "run"), str(tmp_path / "local")
    checkpoints = Quoted(directory, lambda step, size: step == 4, _io_error, room=Stated(1 << 60), keep=10,
                         wait=0.0, local_directory=local, local_every=3)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
    with pytest.raises(OSError) as raised:
        trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=2)
    assert raised.value.errno == errno.EIO and checkpoints.committed() == [2]
    reader = Checkpoints(directory, local_directory=local, local_every=3)
    assert reader.latest == 4 and reader.local_save(4) is not None

    def interrupted(step: int) -> BaseException:
        return KeyboardInterrupt()

    again = Quoted(str(tmp_path / "again"), lambda step, size: step == 2, interrupted, room=Stated(1 << 60),
                   keep=10, wait=120.0)
    began = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=again).fit(
            Loader(lambda partition: Counting(), None, None, BATCH), steps=2, checkpoint_every=2)
    assert time.monotonic() - began < 60 and again.committed() == []


def test_an_nfs_mount_caching_lookups_is_named_and_one_without_the_cache_is_not(tmp_path):
    """Of the mounts a host lists, the one holding a directory by its longest mount point decides: an NFS
    mount without `lookupcache=none` is named, as it may read a file another host wrote as absent (row
    21655: a peer so mounted missed the mark of a shared directory, and the run's first save refused it two
    hours in); one with it, or any other filesystem's, is not."""
    from dew._coordination import cached_lookups

    mounts = tmp_path / "mounts"
    mounts.write_text("/dev/sda1 / ext4 rw,relatime 0 0\n"
                      "server:/export /mnt/shared nfs4 rw,relatime,vers=4.2,hard 0 0\n"
                      "server:/plain /mnt/shared/plain nfs4 rw,relatime,lookupcache=none 0 0\n"
                      "/dev/sdb1 /mnt/shared/disk ext4 rw 0 0\n")
    found = {path: cached_lookups(path, str(mounts)) for path in (
        "/mnt/shared/run", "/mnt/shared/plain/run", "/mnt/shared/disk/run", "/home/run")}
    assert found == {"/mnt/shared/run": "/mnt/shared", "/mnt/shared/plain/run": None,
                     "/mnt/shared/disk/run": None, "/home/run": None}, found


@pytest.mark.distributed
def test_a_pool_whose_rank_misses_its_shared_directory_says_so_at_its_start_and_saves_once_it_does(
        tmp_path):
    """Two processes sharing a checkpoint directory, rank 1 reading the mark process 0 writes there as absent,
    as an NFS client caching its lookup reads it, until the fit's third save: the directory's check as the fit
    starts, from a state handed it, says so on both, each save until then is skipped on both, its cause the
    unshared directory, and the saves from then on land, the run trained to its end (row 21655: the first
    save, two hours in, ended the run; the review of its fix: a fit handed its state skipped the check)."""
    reports = run_pool("blind_rank", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    for report in reports:
        assert report["warned"] and report["steps"] == 4, reports
        assert (report["committed"], report["causes"]) == ([3, 4], ["UnsharedDirectory"] * 2), reports
    assert [report["reported"] for report in reports] == [[1, 2], []], reports


@pytest.mark.distributed
def test_a_configured_pools_record_lands_with_its_first_save_once_its_directory_is_shared(tmp_path):
    """Two processes of a configured run (`Checkpoints.hold_run`) sharing a checkpoint directory, rank 1
    missing it until the fit's third save, the directory remounted empty at its path as rank 1 comes to see
    it: the record is never written at the check that found the directory unshared, but with the first save
    that lands there, so the directory holds it at the run's end (the review of row 21680's fix: the failed
    check wrote it where the remount replaced it, and no save wrote it again)."""
    reports = run_pool("blind_record", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert [(report["committed"], report["recorded"]) for report in reports] == [([3, 4], True)] * 2, reports


@pytest.mark.distributed
def test_a_local_save_three_processes_fail_unlike_is_withdrawn_from_every_one_and_skipped(tmp_path):
    """Three processes saving a local step, rank 0's writer failing with an I/O error as it publishes its
    copy, rank 1's finding no room as it publishes, its clearing of the partial write failing with an I/O
    error, while rank 2 publishes its whole copy: every process hears each one's outcome before anything is
    cleared, the save is withdrawn from every one, rank 2's copy by its id, and skipped, rank 1's clearing's
    failure said past the round, the run going on, so a second handle reads the step before it (row 21658:
    rank 1's clearing ended the landing's round before rank 2 heard rank 0's failure, and rank 2's whole copy
    stood)."""
    reports = run_pool("three_failures", tmp_path, 3, script=ROOM_WORKER, devices=1, timeout=300)
    assert [report["clearing_failed"] for report in reports] == [False, True, False], reports
    for report in reports:
        assert (report["raised"], report["before"], report["left"], report["first"], report["skipped"]) == (
            [], True, [], True, [2]), reports


@pytest.mark.distributed
def test_a_pool_agrees_on_a_full_disk_across_unlike_failures(tmp_path):
    """Two processes whose saves fail alike for room, rank 0's as a store's wrapped error with its directory
    short of room and rank 1's with no space: every process makes room through Orbax's barriered deletes as
    process 0 decides them, the save tried after each, lands the retried save, skips the save no room is made
    for (step 5's, tried once and once more after each of the two older steps it deletes), and reports
    alike."""
    reports = run_pool("full_disk", tmp_path, 2, script=ROOM_WORKER, devices=1)
    for report in reports:
        assert (report["refused"], report["skipped"], report["committed"], report["steps"]) == (
            [3, 5, 5, 5], [5], [4, 6], 6), reports
    assert [report["reported"] for report in reports] == [[5], []]


@pytest.mark.distributed
def test_a_save_one_process_alone_finds_no_room_for_ends_on_every_process_at_once(tmp_path):
    """Two processes on one directory that runs out for one of them alone, inside Orbax's save: as rank 1
    writes the frozen base the first save stores, as it writes step 3's arrays, as it submits step 4's, as
    process 0 commits step 5, as it makes step 6's directory and as it clears where step 7's goes. Each time
    both skip the save alike once every write of it has ended and train on, neither held at a barrier the
    other never reaches, and the next save lands, the base stored anew."""
    reports = run_pool("one_process_full", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=240)
    for report in reports:
        assert (report["skipped"], report["committed"]) == ([1, 3, 4, 5, 6, 7], [2, 8]), reports
        assert (report["steps"], report["left"]) == (8, 0), reports
    assert [report["reported"] for report in reports] == [[1, 3, 4, 5, 6, 7], []]


@pytest.mark.distributed
def test_a_pool_keeps_the_newest_local_step_it_can_read_where_one_disk_skipped_its_copy(tmp_path):
    """A pool whose data-parallel replicas each hold every shard, the last process's disk short of room for
    local step four and every process killed as it writes the next, step six, with no persistent step yet: the
    one copy of step four outlives the write of step six, step two giving way on both disks, and the pool
    resumes from it, the process that skipped its copy reading the replica's, onto the result of a run
    nothing stopped."""
    full, killed = 2 * LOCAL_EVERY, 3 * LOCAL_EVERY
    flags = local_flags(tmp_path / "run", save_every=STEPS)
    with pytest.raises(AssertionError):
        run_pool("fit", tmp_path / "killed", 2, full_local=full, killed_local=killed, **flags)
    disks = [tmp_path / "run" / "local" / f"process{index}" for index in range(2)]
    assert [committed_steps(disk) for disk in disks] == [[full], []]
    assert any((disk / f"{killed}.orbax-checkpoint-tmp").exists() for disk in disks)
    whole, resumed = run_pools(
        ("fit", tmp_path / "whole", 2, local_flags(tmp_path / "whole-run", save_every=STEPS)),
        ("fit", tmp_path / "resumed", 2, flags))
    for index, report in enumerate(resumed):
        assert report["restored_step"] == full
        assert report["restored_from"] == str(disks[0]) + (" (a replica)" if index else "")
        assert report["step"] == STEPS and report["dataset_state"] == whole[index]["dataset_state"]
        assert_identical_parameters(dumped_params(tmp_path / "resumed" / f"process{index}.json"),
                                    dumped_params(tmp_path / "whole" / f"process{index}.json"))


@pytest.mark.distributed
def test_a_pools_last_save_stops_waiting_on_every_process_as_process_0_times_it(tmp_path):
    """Two processes whose last save is refused past a 2 s wait (its first try, one after each of the four
    older steps it deletes, and one after the wait): process 0 keeps the pool's clock, so both try it as
    often and both raise their own failure there, neither left in a collective the other quit."""
    reports = run_pool("full_disk_timeout", tmp_path, 2, script=ROOM_WORKER, devices=1)
    assert [report["raised"] for report in reports] == ["ValueError", "OSError"], reports
    assert all(report["refused"] == [6] * 6 for report in reports), reports


@pytest.mark.distributed
def test_a_pool_commits_a_save_each_process_wrote_in_time_by_its_own_clock(tmp_path):
    """Two processes whose writes of step 3 each end within their two seconds, rank 1's commit begun three
    seconds after rank 0's, which waits for them past its own: process 0 commits the step, every step
    committed and the run trained to its end on both. Writes of rank 1's that run past theirs fail the save
    on both processes, neither left waiting for a commit: a deadline is a fault of storage, so the step is
    skipped on both and the run trains to its end, saving on (row 21655)."""
    flags = {"script": ROOM_WORKER, "devices": 1}
    skewed, late = run_pools(("skewed_commit", tmp_path / "skewed", 2, flags),
                             ("late_commit_write", tmp_path / "late", 2, flags), timeout=240)
    assert all((report["committed"], report["steps"]) == ([1, 2, 3, 4, 5, 6], 6) for report in skewed), skewed
    assert all((report["committed"], report["steps"]) == ([1, 2, 4, 5, 6], 6) for report in late), late


@pytest.mark.distributed
def test_a_pool_whose_storage_owner_cannot_write_the_runs_record_skips_that_save_and_saves_on(tmp_path):
    """Two processes on one shared directory where process 0's write of the run's record beside its first save
    fails with an I/O error: both skip that save alike, its cause said, write the record at the next save,
    which lands, and train to the run's end (row 21679: process 0 failed alone before the frozen store's
    sweep, met its peer's sweep with its fault, and the pool's rounds crossed)."""
    reports = run_pool("unrecorded_run", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    expected = {"skipped": [1], "committed": [2, 3, 4], "steps": 4, "causes": ["OSError"], "recorded": True}
    assert reports == [expected] * 2, reports


@pytest.mark.distributed
def test_a_pool_whose_storage_owner_cannot_clear_a_saves_leftovers_trains_on_on_every_process(tmp_path):
    """Two processes on one shared directory where process 0 cannot delete what a save left, as its first
    projection clears what a killed save left, as it clears a save that failed for room, as its projection's
    worker deletes the payloads a step kept for its weights alone no longer holds, through a bucket's
    transport too, as it starts that worker, or as it deletes an older step for a save's room (row 21409:
    Orbax's own deletion left process 1 at its barrier), or where process 0 deleted it and process 1 cannot
    list the steps standing past it: every process hears it at the upkeep's one meeting, says it and trains
    on to its end, none left waiting for a process 0 that never came there (row 21655: each ended the run).
    As `unlockable_local`, process 0's lock of its local directory, as its local save's room deletes a save
    there, is refused (`_local.standing`): the local save is skipped on both alike, the run training on; as
    `unlockable_resume`, its shared lock, as a resume lists the pool's local saves, a read the run cannot
    begin without: the agreement on that listing ends both alike (Code-12's review: the lock was taken before
    any agreement, and process 1 waited in the listing for a process 0 that had left)."""
    flags = {"script": ROOM_WORKER, "devices": 1}
    modes = ("unclearable_projection", "unclearable_save", "undeletable_projection", "unstartable_projection",
             "untransported_projection", "unlockable_local", "unlockable_resume", "unprunable_save",
             "unlistable_save")
    pools = run_pools(*((mode, tmp_path / mode, 2, flags) for mode in modes), timeout=300)
    for mode, reports in zip(modes, pools, strict=True):
        raised = ["PermissionError", "PeerFailure"] if mode == "unlockable_resume" else [None, None]
        assert [report["raised"] for report in reports] == raised, (mode, reports)


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["unswept_store", "undeleted_orphan"])
def test_a_pool_whose_storage_owner_cannot_sweep_its_frozen_store_skips_that_save_and_saves_on(tmp_path,
                                                                                              mode):
    """Two processes beside a frozen base, where process 0's listing of the frozen store fails with an I/O
    error as step 3's save sweeps it, or its deletion there of a collection no step references: both skip
    that save alike, its cause said, keep the steps before it, land the next and train to the run's end,
    neither left waiting for a listing the other never sends (the review of row 21655's fix: process 0's
    failing sweep left its peers waiting on its listing)."""
    reports = run_pool(mode, tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    for report in reports:
        assert (report["skipped"], report["committed"], report["steps"]) == ([3], [1, 2, 4], 4), reports
        assert report["causes"] == ["OSError"], reports


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["late_plan", "late_read"])
def test_a_late_score_one_process_cannot_read_for_leaves_the_pools_plan_alike_and_saves_on(tmp_path, mode):
    """Two processes saving a step, then publishing a late score for it, process 0's read of the published
    scores it plans the pool's retention by failing with an I/O error, its scores published, or, a fresh
    handle scoring it, process 1's read of the step's record, which publishes none: neither raises, both hold
    the plan they held before, alike, so neither goes on to a cut the other never comes to, and the next save
    lands on both (the review of row 21655's fix: the rank whose read succeeded went on to cut its steps while
    the failed one left the plan, a read before the scores' agreement left the peer waiting in it, and
    process 0 published scores its peer had failed to read for)."""
    reports = run_pool(mode, tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    expected = {"raised": None, "planned": False, "committed": [1, 2], "scored": mode == "late_plan"}
    assert reports == [expected] * 2, reports


@pytest.mark.distributed
def test_a_late_score_an_interrupt_ends_on_one_process_leaves_neither_a_plan_and_both_close(tmp_path):
    """Two processes saving a step, then publishing a late score for it, an interrupt landing on process 0
    as it plans the pool's retention: process 0 raises it and process 1 the cancellation, neither holds a
    plan, and each closes its checkpoints, neither left at a cut the other never comes to (the review of row
    21655's fix: the peer whose plan finished kept it, and its close cut alone)."""
    reports = run_pool("late_plan_interrupted", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert reports == [{"raised": "KeyboardInterrupt", "planned": False, "closed": True},
                       {"raised": "PeerCancelled", "planned": False, "closed": True}], reports


@pytest.mark.distributed
def test_an_interrupt_landing_as_a_run_waits_for_its_projections_deletion_ends_the_run_once_it_has_ended(
        tmp_path):
    """Two processes saving every step, keeping their older steps' weights alone, process 0's projection's
    first deletion held up until 10 s after an interrupt lands on it as it waits for that deletion, a second
    landing as it drains: the interrupts end process 0's run once that deletion has deleted all it cut, and
    process 1's on the cancellation (row 21411: the run left at once, the deletion running on, which its close
    no longer waited for; Code-12's review: so it did on the second interrupt; row 21473: CPython 3.12's
    interrupted join read the worker as ended while it deleted on). One arriving as the pool agrees a cut
    lands once the handle reads each step by the items the cut kept (row 21477's review)."""
    reports = run_pool("interrupted_deletion", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert reports == [{"raised": "KeyboardInterrupt", "ended": True},
                       {"raised": "PeerCancelled", "ended": True}], reports
    # Two processes, an interrupt landing on process 0 as it waits at the deletion's settling meeting past
    # its word: its close raises it, the deletion let go on both, and both close again together.
    late = run_pool("late_interrupt", tmp_path / "late", 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert late == [{"raised": "KeyboardInterrupt"}, {"raised": None}], late
    # An interrupt arriving on process 0 as the pool agrees a wait's cut: it lands once its handle, as its
    # peer's, reads each step the cut kept by the items kept, from what it holds.
    commit = run_pool("cut_commit", tmp_path / "commit", 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert [report["raised"] for report in commit] == ["KeyboardInterrupt", None], commit
    for report in commit:
        kept = {step: [items, True] for step, items in report["cut"].items()}
        assert report["cut"] and report["read"] == kept, commit


@pytest.mark.distributed
def test_an_interrupt_arriving_as_a_local_saves_listing_ends_lands_in_its_next_agreement_on_both(tmp_path):
    """Two processes copying a second step, an interrupt arriving on process 0 as the pool's listing of their
    local saves ends: process 0's save raises it and process 1's the cancellation, both in the room's
    agreement, and the pool reads the first step after it, together (the review of the swept reads' fix: it
    landed between the two agreements, process 1 waiting at the room's while process 0 went on)."""
    reports = run_pool("room_interrupt", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert reports == [{"raised": "KeyboardInterrupt", "first": True},
                       {"raised": "PeerCancelled", "first": True}], reports


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["write_settling", "write_submitting"])
def test_an_interrupt_in_a_local_save_leaves_each_write_in_flight_for_the_next_wait_on_every_process(
        tmp_path, mode):
    """Two processes saving a local step, an interrupt arriving on process 0 as the save settles the step
    before it, still in flight (`write_settling`), or past its room's agreement (`write_submitting`): the
    save ends in that agreement on both, the write before it stays registered on both, and a wait drains it
    on both; the save's own begins on neither, its admission cancelled; the pool reads the first step (the
    review of the swept reads' fix: the step before was let go as its settling began, and the save's own
    began on process 1 alone as process 0 cancelled)."""
    settling = mode == "write_settling"
    reports = run_pool(mode, tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert reports == [
        {"raised": "KeyboardInterrupt", "registered": settling, "drained": True, "first": True},
        {"raised": "PeerCancelled", "registered": settling, "drained": True, "first": True}], reports


@pytest.mark.distributed
@pytest.mark.parametrize("mode", ["refused_write", "refused_withdrawal"])
def test_a_local_save_one_process_refuses_past_its_admission_is_withdrawn_from_every_process(tmp_path, mode):
    """Two processes saving a local step, process 0's writer refusing it past the save's admission as process
    1 writes its whole copy: the save is withdrawn from both once the write is drained, process 1's copy by
    its id, and skipped on both, the run going on (row 21655), so a second handle on the run reads the step
    before it, before any wait, as the pool does after one, and the next step's save lands, no copy of the
    refused one left; where process 1's rename of its whole copy out of its step's place fails with an I/O
    error as the save ends (`refused_withdrawal`), that is said and the run trains on, the copy left read by
    no handle, the pool never having published it (`_local.AGREED`), and the next save's room deletes it; no
    withdrawn copy's directory stands past it on either process (the review of the swept reads' fix: that copy
    stood and a handle read it as the latest, and a withdrawal failing on one process left the write in flight
    there alone; row 21511: the failed deletion left the whole replica for a fresh handle to read; the review
    of row 21655's fix: so did a failed rename)."""
    reports = run_pool(mode, tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    skipped = {"raised": None, "before": True, "first": True, "left": [], "skipped": [2], "next": True,
               "stray": False}
    assert reports == [skipped, skipped], reports


@pytest.mark.distributed
def test_a_local_save_whose_write_fails_on_one_process_past_its_submission_is_withdrawn_from_every_one(
        tmp_path):
    """Two processes saving a local step, both submissions passing, process 0's writer failing with an I/O
    error as it publishes its copy while process 1 publishes its whole copy: the wait withdraws the save from
    both, process 1's copy by its id, and skips it on both, the run going on (row 21655), so a second handle
    on the run reads the step before it, no withdrawn copy's directory stands, and the pool reads that step
    past a second wait (row 21615: the wait raised before the withdrawal, and process 1's finished copy stood
    for a fresh handle to read)."""
    reports = run_pool("failed_write", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    skipped = {"raised": [], "before": True, "left": [], "first": True, "skipped": [2]}
    assert reports == [skipped, skipped], reports


@pytest.mark.distributed
def test_a_local_save_whose_write_fails_as_its_landing_is_cancelled_is_withdrawn_by_the_next_wait(tmp_path):
    """As the write fails on process 0, process 1's first landing is cancelled: that wait raises the
    cancellation on both, and the next withdraws the save from both and skips it, the run going on, so a
    second handle reads the step before it (the review of row 21615's fix: the writer raised its failure
    once, lost to the cancelled round, and the next wait found the write landed and kept process 1's copy)."""
    reports = run_pool("cancelled_failed_write", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    after = {"before": True, "left": [], "first": True, "skipped": [2]}
    assert reports == [{"raised": ["PeerCancelled"], **after}, {"raised": ["KeyboardInterrupt"], **after}], (
        reports)


@pytest.mark.distributed
def test_an_interrupt_arriving_as_a_waits_settling_round_passes_lands_past_its_write_let_go(tmp_path):
    """Two processes waiting for a local step, an interrupt arriving on process 0 at the round that settles
    it, which passes: it lands past the round, the write let go on both, so both wait again together and read
    the step (the review of the swept reads' fix: it landed before process 0 let its write go, which process
    1 had, and process 0's next wait met no peer)."""
    settled = run_pool("settled_interrupt", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    assert settled == [{"raised": "KeyboardInterrupt", "in_flight": False, "first": True},
                       {"raised": None, "in_flight": False, "first": True}], settled


@pytest.mark.distributed
def test_a_process_reading_a_lost_local_copys_replica_names_the_directory_its_holder_holds_it_in(tmp_path):
    """Two processes whose hosts' local copies lie under directories of their own, rank 1's copies lost: the
    pool reads the step from rank 0's copy, and rank 1 names the directory rank 0 holds it in as its replica's
    (row 21413: it named its own local directory's place for rank 0)."""
    reports = run_pool("replica_local", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    holder = str(tmp_path / "local0" / "process0")
    assert reports == [{"latest": 2, "source": holder}, {"latest": 2, "source": f"{holder} (a replica)"}]
