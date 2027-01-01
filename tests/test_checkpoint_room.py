"""A run whose checkpoint directory fills up (`dew.checkpoints._room`; checkpoints.md, a full disk): its saves
recover as `Checkpoints.faults` says, its last known-good step untouched, on one process and across a pool;
and a pool's save that commits on every process or on none, whatever each process's clock says
(`_commits`)."""

import contextlib
import errno
import hashlib
import os
import shutil
import signal
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
import pytest
from affine_run import BATCH, Counting, Regression
from etils import epath
from etils.epath import backend
from orbax.checkpoint._src.path import atomicity_defaults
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
    nospace,
    scheduled,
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

from dew.checkpoints import Checkpoints, Keep, _step_records
from dew.checkpoints._published import SCORES, RankedSteps
from dew.checkpoints._room import MARGIN, Room
from dew.checkpoints._step_records import step_header
from dew.data.dataset import Loader
from dew.telemetry.records import CheckpointRequested, CheckpointSkipped, FitStarted
from dew.training import Layout, Trainer
from dew.training.runtime import Preempted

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


class Terminated(Counting):
    """`Counting`, the process preempted (SIGTERM) as its third batch is read."""

    def __next__(self):
        batch = super().__next__()
        if self.index == 3:
            signal.raise_signal(signal.SIGTERM)
        return batch


def test_a_preempted_run_writes_its_stop_step_again_where_its_save_landed_short_of_room(tmp_path):
    """A run saving no final step and no step at its cadence, preempted (SIGTERM) mid-run: its stop step's
    save, in flight as the run winds down, lands short of room (`Landing`); the stop step is owed whole until
    its save lands, so the run writes it again and stops on it, the step a resume reads (row 17293: the run
    reported its preemption with no checkpoint at the step)."""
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


def kept_run(directory: Path, steps: int, source=Counting, *, keep: Keep | None = None,
             room: Room | None = None, tracker: RecordingTracker | None = None, **asked):
    """The affine run to `steps` with one persistent tier in `directory`, its newest step kept alone where
    `keep` says no more, saving its last step alone where `asked` names no cadence, on a filesystem of `room`
    where one is given."""
    checkpoints = Roomed(str(directory), room=room, keep=keep or Keep(latest=1, ranked=False), wait=60.0)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
                      tracker=tracker)
    return trainer.fit(Loader(lambda partition: source(), None, None, BATCH), steps=steps,
                       **{"checkpoint_every": 100, **asked})


def named_steps(directory: Path) -> list[int]:
    """The steps the entries of `directory` are named for, whatever they hold."""
    return sorted(int(entry.name) for entry in directory.iterdir() if entry.name.isdigit())


@contextlib.contextmanager
def undeletable(monkeypatch, step: Path, code: int, *, partway: bool = False) -> Iterator[dict[str, dict]]:
    """Within the block, each deletion of `step`'s directory fails with the errno `code`, before it takes
    anything of it or `partway`, past its files, wherever it was moved to, a wait for storage ending at once.
    Holds the newest step beside it and that step's digest as the first deletion failed."""
    stood, lies, paths = {}, [step], type(epath.Path(step))
    rmtree, rename, unlink = paths.rmtree, paths.rename, os.unlink

    def refused(path) -> None:
        if not stood:
            newest = str(named_steps(step.parent)[-1])
            stood[newest] = digest(step.parent / newest)
        raise OSError(code, f"{os.strerror(code)} deleting {path}")

    def unlinked(path, *given, **asked):
        if not partway and step in Path(os.fsdecode(path)).parents:
            refused(path)
        return unlink(path, *given, **asked)

    def removed(path, *given, **asked):
        if Path(str(path)) in lies:
            for file in [held for held in Path(str(path)).rglob("*") if partway and held.is_file()]:
                file.unlink()
            refused(path)
        return rmtree(path, *given, **asked)

    def renamed(path, *given, **asked):
        if Path(str(path)) == step:
            if not partway:
                refused(path)
            lies.append(Path(str(given[0])))
        return rename(path, *given, **asked)

    with monkeypatch.context() as patched, lifted(lambda: bool(stood), lambda: None, threading.Event()):
        patched.setattr(paths, "rmtree", removed)
        patched.setattr(paths, "rename", renamed)
        patched.setattr(os, "unlink", unlinked)
        yield stood


@pytest.mark.parametrize(("ending", "code", "partway"), [
    ("budget", errno.EIO, False), ("budget", errno.ENOSPC, False), ("budget", errno.EIO, True),
    ("preempted", errno.EIO, False), ("preempted", errno.EDQUOT, False)])
def test_a_run_ends_on_its_last_save_where_its_storage_deletes_no_older_step(
        tmp_path, monkeypatch, ending, code, partway):
    """A run keeping its newest step alone in one persistent tier, whose last save commits and whose every
    deletion of the step before it then fails, for an I/O error or as a full disk does (`undeletable`): a save
    held at the run's budget, or a preemption's in flight as the run winds down. The run takes the committed
    step as its last save, never written again, and ends as it would have, and a longer run resumes from it,
    its storage deleting again, onto the parameters of a run nothing failed, leaving nothing of an older step
    (tried again under an id of its own, Orbax refused the step it held; through a store listed before the
    commit, it deleted the step to write it again; a step stripped of its files failed every opening of the
    store)."""
    directory = tmp_path / "run"
    kept_run(directory, 1)
    with undeletable(monkeypatch, directory / "1", code, partway=partway) as stood:
        if ending == "budget":
            ended = int(kept_run(directory, 2).step)
        else:
            with pytest.raises(Preempted) as stopped:
                kept_run(directory, 8, Terminated, checkpoint_final=False)
            ended = stopped.value.step
    assert stood == {str(ended): digest(directory / str(ended))}, ended
    resumed, whole = kept_run(directory, 8), kept_run(tmp_path / "whole", 8)
    left, undisturbed = ({entry.name for entry in run.iterdir()} for run in (directory, tmp_path / "whole"))
    assert left == undisturbed
    jax.tree.map(np.testing.assert_array_equal, resumed.variables, whole.variables)


@pytest.mark.parametrize("unread", [False, True])
def test_a_full_disks_failed_deletion_past_a_commit_costs_no_step_the_run_keeps(
        tmp_path, monkeypatch, unread):
    """A run keeping every second step beside its newest, whose last save commits on a disk with room for no
    other and whose deletion of the step before it then fails for room, the committed step's directory read at
    once or, `unread`, a stale handle as what the save left is cleared and its commit looked for: the save has
    landed, and the step kept beside it stands (it went to make room to write the committed step again)."""
    directory, keep = tmp_path / "run", Keep(latest=1, every=2, ranked=False)
    kept_run(directory, 3, keep=keep, checkpoint_every=1)
    assert named_steps(directory) == [2, 3]
    listdir, stale = os.listdir, [directory / "5"] * (2 if unread else 0)
    with undeletable(monkeypatch, directory / "3", errno.ENOSPC) as stood, monkeypatch.context() as patched:
        def read(path="."):
            if stood and not isinstance(path, int) and Path(os.fsdecode(path)) in stale:
                stale.pop()
                raise OSError(errno.ESTALE, f"Stale file handle reading {path}")
            return listdir(path)

        patched.setattr(os, "listdir", read)
        kept_run(directory, 5, keep=keep, room=Stated(0))
    assert not stale
    assert named_steps(directory) == [2, 3, 5] and stood == {"5": digest(directory / "5")}


@contextlib.contextmanager
def unstattable(monkeypatch, path: Path) -> Iterator[threading.Event]:
    """Within the block, each stat of `path` fails with an I/O error while the event it yields is set, its
    directory's listing reading as ever."""
    failing, stat = threading.Event(), os.stat

    def read(asked_of, *given, **asked):
        if failing.is_set() and not isinstance(asked_of, int) and Path(os.fsdecode(asked_of)) == path:
            raise OSError(errno.EIO, f"Input/output error reading {path}")
        return stat(asked_of, *given, **asked)

    with monkeypatch.context() as patched:
        patched.setattr(os, "stat", read)
        yield failing


@pytest.mark.parametrize(("item", "until"), [("", "planned"), ("", "ended"), ("model", "planned")])
def test_a_step_its_storage_fails_to_stat_as_the_run_saves_is_kept_whole(tmp_path, monkeypatch, item, until):
    """A run keeping every step, resumed for one more while each stat of its first step's directory, or of
    that step's `item`, fails with an I/O error, from its store's opening `until` that save's retention is
    `planned` or the run has `ended`: every step stands, the first as it was (the failed stat read as a step
    Orbax never finished, or as an item the step did not hold, which retention, or the clearing of what a
    killed save left, deleted)."""
    directory, every = tmp_path / "run", Keep(latest=1, every=1, ranked=False)
    first, opened, planned = directory / "1", Checkpoints._opened, RankedSteps.should_preserve
    kept_run(directory, 2, keep=every, checkpoint_every=1)
    held = digest(first)
    with unstattable(monkeypatch, first / item) as failing, monkeypatch.context() as patched:
        def opening(checkpoints):
            store = opened(checkpoints)
            failing.set()
            return store

        def planning(policy, *given, **asked):
            kept = planned(policy, *given, **asked)
            if until == "planned":
                failing.clear()
            return kept

        patched.setattr(Checkpoints, "_opened", opening)
        patched.setattr(RankedSteps, "should_preserve", planning)
        kept_run(directory, 3, keep=every, checkpoint_every=1)
    assert named_steps(directory) == [1, 2, 3] and digest(first) == held


@pytest.mark.parametrize("resume", ["auto", "never"])
def test_a_step_its_storage_fails_to_stat_as_a_run_starts_is_resumed_or_refused(
        tmp_path, monkeypatch, resume):
    """A run started where each stat of its one step's directory fails with an I/O error until its store
    opens: it resumes that step, and one started afresh is refused (the step read as none, and the run trained
    from its first beside it)."""
    opened, tracker = Checkpoints._opened, RecordingTracker()
    kept_run(tmp_path, 1)
    with unstattable(monkeypatch, tmp_path / "1") as failing, monkeypatch.context() as patched:
        def opening(checkpoints):
            failing.clear()
            return opened(checkpoints)

        patched.setattr(Checkpoints, "_opened", opening)
        failing.set()
        if resume == "never":
            with pytest.raises(ValueError):
                kept_run(tmp_path, 2, resume=resume)
            return
        kept_run(tmp_path, 2, tracker=tracker)
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    assert (started.start_step, named_steps(tmp_path)) == (1, [2])


def another_run(directory: Path) -> dict[str, str]:
    """Another run's whole directory made at `directory`, no checkpoint of Orbax's: its files' digest."""
    (directory / "100").mkdir(parents=True)
    (directory / "run.json").write_text("{}")
    (directory / "100" / "weights").write_bytes(b"trained elsewhere")
    return digest(directory)


def test_a_run_started_afresh_where_a_directory_is_only_named_as_a_step_is_refused(tmp_path):
    """A run started afresh in a directory that holds another run's named for its seed: refused before it
    writes anything there, as where a step stands (it trained on, and its retention deleted the other run)."""
    held = another_run(tmp_path / "42")
    with pytest.raises(ValueError):
        kept_run(tmp_path, 2, resume="never")
    assert named_steps(tmp_path) == [42] and digest(tmp_path / "42") == held


@pytest.mark.parametrize(("named", "holds"), [(2, True), (4, True), (4, False), (9, True)])
def test_a_directory_only_named_as_a_step_stays_as_it_is_beside_a_run(tmp_path, named, holds):
    """A run keeping its newest step alone, resumed from step 3 with another run's directory, or one that
    `holds` nothing, `named` for a step before it, one it comes to save, or one past its end: it resumes its
    own step, skips the save whose place is taken, ends on its last, and the directory stays as it was, as
    does one named much as a step being deleted is (retention deleted it whole, as what a deletion had left of
    a step)."""
    kept_run(tmp_path, 3)
    kept = another_run(tmp_path / "dew-deleted-backups")
    (tmp_path / str(named)).mkdir()
    held = another_run(tmp_path / str(named)) if holds else {}
    tracker = RecordingTracker()
    checkpoints = Checkpoints(str(tmp_path), keep=Keep(latest=1, ranked=False))
    Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
            tracker=tracker).fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=5,
                                 checkpoint_every=1)
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    assert (started.start_step, checkpoints.skipped) == (3, [4] if named == 4 else [])
    assert named_steps(tmp_path) == sorted([named, 5]) and digest(tmp_path / str(named)) == held
    assert digest(tmp_path / "dew-deleted-backups") == kept


class NotFoundError(Exception):
    """TensorFlow's own error of a path it does not find, no `OSError`."""


@pytest.mark.parametrize("lists", ["gcsfs", "tensorflow"])
def test_a_run_saves_in_a_bucket_beside_what_is_not_its_own(tmp_path, monkeypatch, lists):
    """A run started afresh in a directory that commits as a bucket does, by a marker in each step and not a
    rename, and `lists` a directory that is not there as gcsfs or TensorFlow does for etils: over what a
    killed first save left, each of its saves lands, retention keeps the newest, a longer run resumes it, and
    the directories beside its steps named much as they are stay as they were (every save failed on
    TensorFlow's error, and the clearing deleted each name that began with a number and a dot). A step
    TensorFlow does not find for a fault of the storage is none the run starts over beside."""
    marked, faulted = ocp.path.atomicity.CommitFileTemporaryPath, set()
    for chosen in ("get_default_temporary_path_class", "get_item_default_temporary_path_class"):
        monkeypatch.setattr(atomicity_defaults, chosen, lambda *given, **asked: marked)
    if lists == "tensorflow":
        def listdir(path):
            if path in faulted or not os.path.isdir(path):
                raise NotFoundError(f"Could not find directory {path}")
            return os.listdir(path)

        monkeypatch.setattr(backend.os_backend, "listdir", listdir)
        monkeypatch.setitem(sys.modules, "tensorflow",
                            SimpleNamespace(errors=SimpleNamespace(NotFoundError=NotFoundError)))
    beside = {name: another_run(tmp_path / name) for name in ("0.001", "42.backup")}
    (tmp_path / "1").mkdir()
    (tmp_path / "1" / "_CHECKPOINT_METADATA").write_text("{}")
    kept_run(tmp_path, 3, checkpoint_every=1, resume="never")
    assert named_steps(tmp_path) == [3]
    if lists == "tensorflow":
        faulted.add(str(tmp_path / "3"))
        with pytest.raises(NotFoundError):
            kept_run(tmp_path, 4)
        faulted.clear()
    tracker = RecordingTracker()
    kept_run(tmp_path, 4, tracker=tracker)
    started = next(value for _, value in tracker.artifacts if isinstance(value, FitStarted))
    assert (started.start_step, named_steps(tmp_path)) == (3, [4])
    assert {name: digest(tmp_path / name) for name in beside} == beside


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
    listdir, failed = os.listdir, []

    def listed(path="."):
        if failing and not isinstance(path, int) and Path(os.fsdecode(path)) == Path(directory):
            failed.append(path)
            if failure == "transport":
                raise TransportError(f"the transport ended listing {path}")
            raise OSError(errno.EIO, f"Input/output error listing {path}")
        return listdir(path)

    paths = type(epath.Path(directory))
    read = paths.read_text

    def reading(path, *given, **asked):
        if Path(str(path)).parent == Path(directory) / SCORES:
            raise OSError(errno.EIO, f"Input/output error reading {path}")
        return read(path, *given, **asked)

    tracker = RecordingTracker()
    failing.append(True)
    with monkeypatch.context() as patched:
        patched.setattr(os, "listdir", listed)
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


def test_a_save_whose_wait_fails_past_its_commit_has_landed_and_publishes_its_scores(
        tmp_path, monkeypatch):
    """A fit's state saved as step 1 under one generation, its write committed and its wait then failing with
    an I/O error, as a bucket's transport fails past a commit it made: the step stands, skipped by no one and
    lost to no one; saved again under that generation, as a run's last save of a step its local copy names is,
    it is the step the store holds, and a late score published for it is read back (row 21852: the step stayed
    lost, and its scores were never published)."""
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
        outcome = (lost, checkpoints.lost(1), checkpoints.skipped, checkpoints.control(1).get("late"))
    assert outcome == (False, False, [], 1), outcome


@pytest.mark.distributed
def test_a_pools_save_one_process_reads_apart_ends_alike_on_every_process(tmp_path):
    """Two processes saving a run's steps, process 1 reading what the store holds apart from process 0:
    step 1 saved under one generation, then again under it through a fresh handle whose listing on process 1
    misses the step, as a bucket's listing may lag its writes, then under another, then step 2: the second
    save of step 1 is the one that stands on both, which each reads off the step itself, the third is skipped
    on both, its place taken, and step 2 lands on both (row 21851: process 1 went on to the save's write as
    process 0 asked whether the store held its generation, or was refused by its own list)."""
    reports = run_pool("unlisted_generation", tmp_path, 2, script=ROOM_WORKER, devices=1, timeout=300)
    outcomes = [(report["taken"], report["committed"]) for report in reports]
    assert outcomes == [([True, False, True], [1, 2])] * 2, reports
