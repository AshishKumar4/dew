"""One process of a pool whose checkpoint directory fills up (`dew.checkpoints._room`).

Driven by tests/test_checkpoint_room.py. The mode records what it saw into --out, and the test reads it back.
dew's training is imported inside the mode, as `multiprocess_worker`'s is, so the pool joins before any JAX
backend opens.
"""

from __future__ import annotations

import errno
import threading
from pathlib import Path

import numpy as np
from process_support import serve_mode, worker_parser


def fitted(checkpoints, objective, steps=6, handed=False) -> tuple[int, list[int]]:
    """Two processes' fit of `objective`, an affine regression, for `steps` steps, saving every step to
    `checkpoints`, from the trainer's initial state handed it where `handed`: the step it ended at and the
    skips this process's tracker received."""
    import jax
    import optax
    from recording import RecordingTracker

    from dew.data.dataset import Loader
    from dew.telemetry.records import CheckpointSkipped
    from dew.training import Trainer

    def rows():
        rng = np.random.default_rng(jax.process_index())
        while True:
            x = rng.normal(size=(4, 3)).astype(np.float32)
            yield {"x": x, "y": 2 * x[:, :2]}

    tracker = RecordingTracker()
    trainer = Trainer(objective, optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
                      tracker=tracker)
    state = trainer.fit(Loader(lambda partition: rows(), None, None, 8), steps=steps, checkpoint_every=1,
                        state=trainer.initial_state() if handed else None)
    return int(state.step), [record.step for _, record in tracker.artifacts
                             if isinstance(record, CheckpointSkipped)]


def full_disk(args) -> dict:
    """Two processes fit the affine regression for six steps, saving every step into one directory whose
    room is short throughout (`Quota` of none). Each process's saves are refused alike, step 3's once and
    step 5's at every try: rank 0's as a store's wrapped error, rank 1's with no space. Reports the steps each
    process's saves were refused at, the steps it skipped, the steps the directory holds, the step the run
    ended at and the skips its tracker received (rank 0's alone receives any). As `full_disk_timeout`, the
    last step's save is refused past its 2 s wait instead: each process reports the failure it raised and
    the steps refused, its attempts at the last step as process 0 timed them for the pool."""
    import jax
    from affine_run import Regression
    from room_support import Quota, Quoted, nospace, scheduled, wrapped

    timeout = args.mode == "full_disk_timeout"
    # The last step's save refused past any wait (`--mode full_disk_timeout`), else steps 3 and 5 refused.
    refuses = scheduled({6: 1 << 30} if timeout else {3: 1, 5: 1 << 30})
    failure = wrapped if jax.process_index() == 0 else nospace
    checkpoints = Quoted(str(args.out.parent / "run"), refuses, failure, room=Quota(0), keep=10, wait=2.0)
    try:
        steps, reported = fitted(checkpoints, Regression())
    except (OSError, ValueError) as failure:
        if not timeout:
            raise
        # Each process raises its own save's failure past the wait process 0 timed for the pool.
        return {"raised": type(failure).__name__, "refused": checkpoints.refused}
    return {"refused": checkpoints.refused, "skipped": checkpoints.skipped,
            "committed": checkpoints.committed(), "steps": steps, "reported": reported}


def one_process_full(args) -> dict:
    """Two processes' run beside a frozen base whose shared directory runs out for one of them alone, in
    Orbax's own save: rank 1's writes of the base at step 1 and of step 3's arrays, each refused ahead of a
    write that ends a second later, its submission of step 4, and rank 0's commit of step 5, every process's
    writes behind it, its making of step 6's directory, which every write waits for, and its clearing of what
    lies where step 7 goes. Reports the steps each process skipped, those the directory holds, the step the
    run ended at, the skips reported and whether any write was still running as its save was settled."""
    import jax
    import orbax.checkpoint as ocp
    from orbax.checkpoint import future
    from orbax.checkpoint._src.path import atomicity
    from room_support import nospace
    from test_checkpoint_room import Based

    from dew.checkpoints import Checkpoints

    rank, saving, handler = jax.process_index(), [0], ocp.PyTreeCheckpointHandler
    write, commit, writing, left = handler.async_save, handler.finalize, set(), []
    making, make = atomicity.AtomicRenameTemporaryPath, atomicity.AtomicRenameTemporaryPath.create
    cleared = ocp.AsyncCheckpointer._prepare_destination_async

    class Saving(Checkpoints):
        def save(self, step, *args, **options):
            left.extend(writing)
            saving[0] = step
            super().save(step, *args, **options)

    class Refused(future.NoopFuture):
        """A write under way that finds no space."""

        def result(self, timeout=None):
            raise nospace(saving[0])

    class Slow(future.NoopFuture):
        """A write under way that ends a second after it began."""

        def __init__(self):
            writing.add(self)
            self.thread = threading.Timer(1.0, writing.discard, (self,))
            self.thread.start()

        def result(self, timeout=None):
            self.thread.join(timeout)

    async def async_save(self, *args, **options):
        if rank == 1 and saving[0] == 4:
            raise nospace(4)
        writes = await write(self, *args, **options)
        refused = rank == 1 and saving[0] in (1, 3)
        return [future.ChainedFuture([Refused(), Slow()], lambda: None), *writes] if refused else writes

    def finalize(self, directory):
        if rank == 0 and saving[0] == 5:
            raise nospace(5)
        commit(self, directory)

    async def create(self):
        if rank == 0 and saving[0] == 6:
            raise nospace(6)
        return await make(self)

    async def clear(self, *args, **options):
        if rank == 0 and saving[0] == 7:
            raise nospace(7)
        await cleared(self, *args, **options)

    handler.async_save, handler.finalize, making.create = async_save, finalize, create
    ocp.AsyncCheckpointer._prepare_destination_async = clear
    try:
        checkpoints = Saving(str(args.out.parent / "run"), keep=10)
        steps, reported = fitted(checkpoints, Based(), steps=8)
    finally:
        handler.async_save, handler.finalize, making.create = write, commit, make
        ocp.AsyncCheckpointer._prepare_destination_async = cleared
    return {"skipped": checkpoints.skipped, "committed": checkpoints.committed(), "steps": steps,
            "reported": reported, "left": len(left)}


def local_backend_full(args) -> dict:
    """One process copying each of four steps to its host's own disk, step 2's copy written as TensorStore
    writes one, natively, onto a disk that refuses a file past 256 KiB (`RLIMIT_FSIZE`, as a full disk refuses
    a write) and states no room (`Stated`), its state a mebibyte of noise no codec shrinks below that. Reports
    what the copy's writer raised, the step the run ended at, the local skips its tracker received and what
    each failed on. As `local_open_refused`, step 2's copy finds its writer failing as it is reached, with a
    `ValueError`, no write of the copy begun."""
    import resource
    import signal

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression
    from recording import RecordingTracker
    from room_support import Roomed, Stated

    from dew.data.dataset import Loader
    from dew.telemetry.records import CheckpointSkipped
    from dew.training import Trainer

    class Noisy(Regression):
        def fresh_variables(self, key, held):
            return {**super().fresh_variables(key, held), "base": {"w": jax.random.normal(key, (256, 1024))}}

    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    raised: list[str] = []

    opening_refused = args.mode == "local_open_refused"

    class Filling(Roomed):
        _saving = 0

        def save_local(self, step, *options, **named):
            self._saving = step
            return super().save_local(step, *options, **named)

        def _open_local(self):
            if opening_refused and self._saving == 2:
                raise ValueError("the local writer could not be opened")
            manager = super()._open_local()
            if manager is not getattr(self, "_filling", None):
                save, waited = manager.save, manager.wait_until_finished

                def saving(step, *options, **named):
                    if step == 2:
                        resource.setrlimit(resource.RLIMIT_FSIZE, (256 << 10, hard))
                    try:
                        return save(step, *options, **named)
                    except Exception as failed:
                        raised.append(type(failed).__name__)
                        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
                        raise

                def waiting():
                    try:
                        waited()
                    except Exception as failed:
                        raised.append(type(failed).__name__)
                        raise
                    finally:
                        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

                manager.save, manager.wait_until_finished, self._filling = saving, waiting, manager
            return manager

    tracker, root = RecordingTracker(), args.out.parent / "local"
    checkpoints = Filling(str(args.out.parent / "run"), local_directory=str(root), local_every=1,
                          room=Stated(0))
    trainer = Trainer(Noisy(), optax.sgd(0.01), key=jax.random.key(0), tracker=tracker,
                      checkpoints=checkpoints)
    # Past the limit a write fails with EFBIG where the signal would end the process.
    ignored = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
    try:
        state = trainer.fit(Loader(lambda partition: Counting(), None, None, BATCH), steps=4,
                            checkpoint_final=False)
    finally:
        signal.signal(signal.SIGXFSZ, ignored)
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))
    skips = [record for _, record in tracker.artifacts if isinstance(record, CheckpointSkipped)]
    return {"raised": raised, "step": int(state.step),
            "skips": [[skip.directory, skip.step] for skip in skips],
            "causes": [skip.cause.split(":")[0] for skip in skips], "local": str(root)}


def skewed_commit(args) -> dict:
    """Two processes saving every step of a six-step fit, each process's writes of a save given two seconds
    from its commit's start (`_commits.OPTIONS`): rank 1 begins step 3's commit three seconds after rank 0
    began its own, its writes in time by its own clock while rank 0 waits for them past its own; or, as
    `late_commit_write`, rank 1's writes of step 3 run five seconds. Reports the steps the directory holds
    and the step the run ended at, or the failure the process raised."""
    import time

    import jax
    import orbax.checkpoint as ocp
    from affine_run import Regression

    from dew._coordination import PeerFailure
    from dew.checkpoints import Checkpoints, _commits

    late, rank, saving = args.mode == "late_commit_write", jax.process_index(), [0]
    handler = ocp.PyTreeCheckpointHandler
    write, deadline = handler.async_save, _commits.OPTIONS.timeout_secs

    class Saving(Checkpoints):
        def save(self, step, *options, **named):
            saving[0] = step
            super().save(step, *options, **named)

        def _opened(self):
            manager = super()._opened()
            commits = _commits.writer_of(manager)._async_manager
            begin = commits.start_async_commit

            def start_async_commit(*options, **named):
                # Past Orbax's synchronous save, as the commit the pool joins begins (`_commits.Commits`).
                if not late and rank == 1 and saving[0] == 3:
                    time.sleep(3.0)
                begin(*options, **named)

            commits.start_async_commit = start_async_commit
            return manager

    class Slow:
        """A write that ends five seconds after it began."""

        def __init__(self):
            self.ends, self.cancelled = time.monotonic() + 5.0, False

        def result(self, timeout=None):
            left = 0.0 if self.cancelled else self.ends - time.monotonic()
            if timeout is not None and timeout < left:
                time.sleep(timeout)
                raise TimeoutError("a write still running at its deadline")
            time.sleep(max(left, 0.0))

        def cancel(self):
            self.cancelled = True

    async def async_save(self, *options, **named):
        writes = await write(self, *options, **named)
        return [*writes, Slow()] if late and rank == 1 and saving[0] == 3 else writes

    handler.async_save, _commits.OPTIONS.timeout_secs = async_save, 2
    try:
        checkpoints = Saving(str(args.out.parent / "run"), keep=10)
        steps, _ = fitted(checkpoints, Regression())
    except (TimeoutError, PeerFailure) as failure:
        if not late:
            raise
        return {"raised": type(failure).__name__}
    finally:
        handler.async_save, _commits.OPTIONS.timeout_secs = write, deadline
    return {"committed": checkpoints.committed(), "steps": steps}


def late_plan(args) -> dict:
    """Two processes saving step 1 of a fit's state, then publishing a late score for it
    (`Checkpoints.scored`), process 0's read of the published scores it plans the pool's retention by
    failing with an I/O error (`late_plan`) or an interrupt landing there (`late_plan_interrupted`), or, the
    score published by a fresh handle on the run, process 1's read of the step's record failing with an I/O
    error (`late_read`): reports what the late score raised, whether the process then holds a plan to cut its
    steps to, and, the run going on, the steps committed once step 2's save landed, else whether it
    closed."""
    import dataclasses
    import errno
    from unittest import mock

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression
    from etils import epath

    from dew.checkpoints import Checkpoints
    from dew.checkpoints._published import SCORES
    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    run = str(args.out.parent / "run")
    paths = type(epath.Path(run))
    glob = paths.glob

    class Reading(Checkpoints):
        """Checkpoints whose read of a step's record fails on process 1 once `failing`."""

        failing = False

        def _cache_step(self, *given):
            if self.failing and jax.process_index() == 1:
                raise OSError(errno.EIO, "Input/output error reading a step's record")
            return super()._cache_step(*given)

    def globbing(path, *given):
        # Process 0's read of the published scores, as it plans the run's retention with them for the pool.
        if args.mode != "late_read" and jax.process_index() == 0 and path.name == SCORES:
            if args.mode == "late_plan_interrupted":
                raise KeyboardInterrupt
            raise OSError(errno.EIO, "Input/output error reading the published scores")
        return glob(path, *given)

    # A fresh handle on the run, opened before the step it scores landed, so its score reads the step's
    # record itself (`late_read`).
    reading = Reading(run, keep=10)
    reading.kept()
    checkpoints = Checkpoints(run, keep=10)
    checkpoints.save(1, state)
    checkpoints.wait()
    scoring = reading if args.mode == "late_read" else checkpoints
    reading.failing = True
    raised = None
    with mock.patch.object(paths, "glob", globbing):
        try:
            scoring.scored(1, {"val/loss": 1.0})
        except BaseException as ended:  # the late score's outcome is the report
            raised = type(ended).__name__
    planned = scoring._plan is not None
    reading.failing = False
    reading.close()
    if raised is not None:
        checkpoints.close()
        return {"raised": raised, "planned": planned, "closed": True}
    checkpoints.save(2, dataclasses.replace(state, step=state.step + 1))
    checkpoints.wait()
    scored = {kept.step: "val/loss" in kept.metrics for kept in checkpoints.kept()}
    report = {"raised": raised, "planned": planned, "committed": checkpoints.committed(), "scored": scored[1]}
    checkpoints.close()
    return report


def unopened_inventory(args) -> dict:
    """Two processes saving steps 1 and 2 of a fit's state, each scored by a ranking, then a fresh handle on
    the run, its store never opened, ranking a worse evaluation (`_room.ranked_candidates`), whose steps
    process 0 reads alone, and reading its newest step (`Checkpoints.latest`): reports how many candidates it
    ranked and the step it read."""
    import dataclasses

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    from dew.checkpoints import Checkpoints, Ranking
    from dew.checkpoints._room import ranked_candidates
    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    run = str(args.out.parent / "run")
    with Checkpoints(run, keep=10) as checkpoints:
        checkpoints.save(1, state, ranking=Ranking("loss", 0.5, "min", 1))
        checkpoints.save(2, dataclasses.replace(state, step=state.step + 1),
                         ranking=Ranking("loss", 0.4, "min", 1))
        checkpoints.wait()
    reopened = Checkpoints(run, keep=10)
    candidates = ranked_candidates(reopened, [Ranking("loss", 0.9, "min", 1)])
    latest = reopened.latest
    reopened.close()
    return {"candidates": len(candidates), "latest": latest}


def planned_save(args) -> dict:
    """Two processes saving steps 1, 2 and 3 of a fit's state, a late score published for step 1, process 1's
    read of the published scores step 2's retention is planned by, within that save's submission, failing
    with an I/O error: reports whether each save was taken and the steps committed."""
    import dataclasses
    import functools
    from unittest import mock

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression
    from etils import epath

    from dew.checkpoints import Checkpoints
    from dew.checkpoints._published import SCORES
    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    run, armed = str(args.out.parent / "run"), []
    paths = type(epath.Path(run))
    glob = paths.glob

    class Armed(Checkpoints):
        def _submit(self, persistent, step, *given):
            armed[:] = [True] if step == 2 and jax.process_index() == 1 else []
            super()._submit(persistent, step, *given)

    def globbing(path, *given):
        if armed and path.name == SCORES:
            armed.clear()
            raise OSError(errno.EIO, "Input/output error reading the published scores")
        return glob(path, *given)

    checkpoints, taken = Armed(run, keep=10), []
    with mock.patch.object(paths, "glob", globbing):
        for step in (1, 2, 3):
            saved = dataclasses.replace(state, step=state.step + step - 1)
            write = functools.partial(checkpoints.save, step, saved)
            taken.append(checkpoints.written(step, write, final=False, say=print))
            checkpoints.wait()
            if step == 1:
                checkpoints.scored(1, {"val/loss": 1.0})
    report = {"taken": taken, "committed": checkpoints.committed()}
    checkpoints.close()
    return report


def unlisted_generation(args) -> dict:
    """Two processes saving step 1 of a fit's state under one generation, then, through a fresh handle on the
    run whose listing on process 1 misses the step, that step again under its generation and then step 2,
    each as a run's save mid-run is taken (`Checkpoints.written`): reports whether each save was taken and the
    steps committed."""
    import dataclasses
    import functools
    from unittest import mock

    import jax
    import orbax.checkpoint as ocp

    from dew.checkpoints import Checkpoints

    state, run = _one_step(args)
    with Checkpoints(run, keep=10) as saves:
        saves.save(1, state, _save="generation-1")
        saves.wait()
    names = type(ocp.step.standard_name_format())
    find_all = names.find_all

    def listed(name_format, root):
        found = list(find_all(name_format, root))
        return [held for held in found if held.step != 1] if jax.process_index() == 1 else found

    checkpoints, taken = Checkpoints(run, keep=10), []
    with mock.patch.object(names, "find_all", listed):
        for step, save in ((1, "generation-1"), (2, None)):
            saved = dataclasses.replace(state, step=state.step + step - 1)
            write = functools.partial(checkpoints.save, step, saved, _save=save)
            taken.append(checkpoints.written(step, write, final=False, say=print))
            checkpoints.wait()
    report = {"taken": taken, "committed": checkpoints.committed()}
    checkpoints.close()
    return report


def _one_step(args):
    """A fit's state after one step, and the run's directory beside `args.out`."""
    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    return state, str(args.out.parent / "run")


def stale_plan(args) -> dict:
    """Two processes saving step 1 of a fit's state, scoring it late by a ranking that keeps its one best,
    then saving steps 2 and 3, keeping the newest alone beside it, process 1's view of the published scores
    stale throughout, missing step 1's: reports the steps its store holds."""
    import dataclasses
    from unittest import mock

    import jax
    from etils import epath

    from dew.checkpoints import Checkpoints, Keep, Ranking
    from dew.checkpoints._published import SCORES

    state, run = _one_step(args)
    paths = type(epath.Path(run))
    glob = paths.glob

    def globbing(path, *given):
        return iter(()) if jax.process_index() == 1 and path.name == SCORES else glob(path, *given)

    checkpoints = Checkpoints(run, keep=Keep(latest=1))
    with mock.patch.object(paths, "glob", globbing):
        checkpoints.save(1, state)
        checkpoints.wait()
        checkpoints.scored(1, {"val/loss": 0.1}, [Ranking("val/loss", 0.1)])
        for step in (2, 3):
            checkpoints.save(step, dataclasses.replace(state, step=state.step + step - 1))
            checkpoints.wait()
        steps = sorted(checkpoints._open().all_steps())
    checkpoints.close()
    return {"steps": steps}


def unread_metrics(args) -> dict:
    """Two processes saving step 1 of a fit's state, then scoring it late through a fresh handle on the run,
    process 1's first read as the handle's store opens failing: of a step's scores
    (`CheckpointManager.metrics`), with an I/O error; or, as `unlooked_root`, its look for the run's directory
    itself, as a bucket's transport fails (`TransportError`): reports the steps its store holds."""
    from unittest import mock

    import jax
    import orbax.checkpoint as ocp
    from etils import epath
    from room_support import TransportError

    from dew.checkpoints import Checkpoints

    state, run = _one_step(args)
    with Checkpoints(run, keep=10) as saves:
        saves.save(1, state)
        saves.wait()
    root, failing = args.mode == "unlooked_root", [jax.process_index() == 1]
    owner, name = (type(epath.Path(run)), "exists") if root else (ocp.CheckpointManager, "metrics")
    held = getattr(owner, name)

    def reading(read, *given):
        if failing[0] and (not root or Path(str(read)) == Path(run)):
            failing[0] = False
            if root:
                raise TransportError(f"the transport ended looking for {run}")
            raise OSError(errno.EIO, "Input/output error reading a step's scores")
        return held(read, *given)

    reopened = Checkpoints(run, keep=10)
    with mock.patch.object(owner, name, reading):
        reopened.scored(1, {"val/loss": 1.0})
        steps = sorted(reopened._open().all_steps())
    reopened.close()
    return {"steps": steps}


def named_resume(args) -> dict:
    """Two processes training a configured run named "run" for two steps, then again for four, resuming it,
    process 1's every read of the run's record (`RUN_FILE`) failing with an I/O error in the second: reports
    the step the second ended at."""
    from unittest import mock

    import jax
    from affine_run import BATCH, Counting, Regression
    from etils import epath

    from dew.checkpoints import RUN_FILE
    from dew.config import RunConfig, TrainerConfig
    from dew.data.dataset import Loader

    root = str(args.out.parent / "runs")
    paths = type(epath.Path(root))
    read = paths.read_text

    def config(steps: int) -> RunConfig:
        return RunConfig(trainer=TrainerConfig(checkpoint_dir=root, steps=steps, checkpoint_every=1,
                                               log_every=1, eval_every=None))

    def reading(path, *given, **asked):
        if jax.process_index() == 1 and path.name == RUN_FILE:
            raise OSError(errno.EIO, f"Input/output error reading {path}")
        return read(path, *given, **asked)

    data = Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH)
    config(2).train(Regression(), data, name="run")
    with mock.patch.object(paths, "read_text", reading):
        state = config(4).train(Regression(), data, name="run")
    return {"steps": int(state.step)}


def unswept(args) -> dict:
    """Two processes' run beside a frozen base (`Based`), saving every step into one shared directory, where
    process 0's listing of the frozen store fails with an I/O error as step 3's save sweeps it
    (`unswept_store`), or, a collection no step references left there, its deletion of it fails so
    (`undeleted_orphan`). Reports the steps each process skipped and what each failed on, those the
    directory holds and the step the run ended at."""
    import errno
    from unittest import mock

    import jax
    from etils import epath
    from test_checkpoint_room import Based

    from dew.checkpoints import FROZEN_STORE, Checkpoints

    saving, run = [0], str(args.out.parent / "run")
    paths = type(epath.Path(run))
    iterdir, rmtree = paths.iterdir, paths.rmtree

    class Saving(Checkpoints):
        def save(self, step, *options, **named):
            saving[0] = step
            if args.mode == "undeleted_orphan" and step == 3 and jax.process_index() == 0:
                (epath.Path(run) / FROZEN_STORE / "orphan").mkdir()
            super().save(step, *options, **named)

    def failing(path, held, name: str):
        if jax.process_index() == 0 and saving[0] == 3 and path.name == name:
            raise OSError(errno.EIO, f"Input/output error on {path}")
        return held(path)

    unlisted = args.mode == "unswept_store"
    with mock.patch.object(paths, "iterdir", lambda path: failing(path, iterdir, FROZEN_STORE if unlisted
                                                                  else "")), \
            mock.patch.object(paths, "rmtree", lambda path, *given, **asked: failing(
                path, lambda at: rmtree(at, *given, **asked), "" if unlisted else "orphan")):
        checkpoints = Saving(run, keep=10)
        steps, _ = fitted(checkpoints, Based(), steps=4)
    return {"skipped": checkpoints.skipped, "committed": checkpoints.committed(), "steps": steps,
            "causes": [skip.cause.split(":")[0] for skip in checkpoints.skips]}


def unrecorded(args) -> dict:
    """Two processes' fit saving every step into one shared directory, where process 0's write of the run's
    record beside its first save fails with an I/O error. Reports the steps each process skipped and what
    each failed on, those the directory holds, the step the run ended at and whether the record stands."""
    import os
    from unittest import mock

    import jax
    from affine_run import Regression

    from dew.checkpoints import RUN_FILE, Checkpoints

    run, link, failed = str(args.out.parent / "run"), os.link, []

    def linking(source, target, *given, **asked):
        if jax.process_index() == 0 and Path(target).name == RUN_FILE and not failed:
            failed.append(str(target))
            raise OSError(errno.EIO, f"Input/output error writing {target}")
        return link(source, target, *given, **asked)

    checkpoints = Checkpoints(run, keep=10)
    with mock.patch.object(os, "link", linking):
        steps, _ = fitted(checkpoints, Regression(), steps=4)
    return {"skipped": checkpoints.skipped, "committed": checkpoints.committed(), "steps": steps,
            "causes": [skip.cause.split(":")[0] for skip in checkpoints.skips],
            "recorded": (Path(run) / RUN_FILE).is_file()}


def unclearable(args) -> dict:
    """Two processes saving every step of a fit into one shared directory where process 0 cannot delete
    what a save left: as its first projection clears what a killed save left (`unclearable_projection`), as
    it clears a save that failed for room (`unclearable_save`, step 2's every save refused), or as its
    projection's worker deletes the payloads a step kept for its weights alone no longer holds
    (`undeletable_projection`), or a bucket's transport failing as it deletes them, which raises no `OSError`
    (`untransported_projection`), or as that worker cannot start (`unstartable_projection`), or as it deletes
    step 1 for the room step 3's save, refused once, needs (`unprunable_save`); or, that deletion done,
    process 1 cannot list the steps standing past it (`unlistable_save`). Reports the failure each process
    raised."""
    import threading
    import types

    import jax
    import orbax.checkpoint as ocp
    from affine_run import Regression
    from etils import epath
    from room_support import Quota, Quoted, TransportError, nospace, scheduled

    import dew.checkpoints as checkpointing
    from dew.checkpoints import Checkpoints, Keep, _room

    run = str(args.out.parent / "run")
    if args.mode in ("unlockable_local", "unlockable_resume"):
        return unlockable_local(args)
    name, module = {"unclearable_projection": ("cleared", checkpointing),
                    "unclearable_save": ("cleared", _room),
                    "undeletable_projection": ("_rmtrees", checkpointing),
                    "unstartable_projection": ("threading", _room),
                    "untransported_projection": ("rmtree", type(epath.Path(run))),
                    "unprunable_save": ("rmtree", type(epath.Path(run))),
                    "unlistable_save": ("reload", ocp.CheckpointManager)}[args.mode]
    held = getattr(module, name)

    class Unstarted(threading.Thread):
        """A deletion worker the process has no thread left to start."""

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    def refused(*options) -> None:
        if name == "reload":
            if jax.process_index() == 1:
                raise PermissionError(13, f"Permission denied listing {run}")
            held(*options)
            return
        if name == "rmtree":
            pruned = args.mode == "unprunable_save" and options[0].name.isdigit()
            if jax.process_index() == 0 and pruned:
                raise PermissionError(13, f"Permission denied deleting {options[0]}")
            if jax.process_index() == 0 and threading.current_thread().name == "checkpoint projection":
                raise TransportError(f"the transport ended deleting {options[0]}")
            held(*options)
            return
        if jax.process_index() == 0:
            if name == "_rmtrees":
                options[1].append(PermissionError(13, f"Permission denied deleting {options[0][0]}"))
                return
            raise PermissionError(13, f"Permission denied clearing {options[0]}")
        held(*options)

    if name == "threading":
        refused = types.SimpleNamespace(**{**vars(threading), "Thread": Unstarted if jax.process_index() == 0
                                           else threading.Thread})

    if args.mode in ("unclearable_save", "unprunable_save", "unlistable_save"):
        refusals = {2: 1 << 30} if args.mode == "unclearable_save" else {3: 1}
        checkpoints = Quoted(run, scheduled(refusals), nospace, room=Quota(0), keep=10)
    else:
        kept = Keep(latest=1, every=1, weights_only=True) if "projection" in args.mode else 10
        checkpoints = Checkpoints(run, keep=kept)
    setattr(module, name, refused)
    try:
        fitted(checkpoints, Regression(), steps=4)
        checkpoints.close()
    except Exception as failure:
        return {"raised": type(failure).__name__}
    finally:
        setattr(module, name, held)
    return {"raised": None}


def interrupted_deletion(args) -> dict:
    """Two processes saving every step of a fit, process 0's projection's first deletion of what a step kept
    for its weights alone no longer holds held up until 10 s after an interrupt lands on it as it waits for
    that deletion (`_room.deletion_settled`), a second landing 2 s after the first: reports the failure each
    process's run raised, and whether the deletion had deleted all it cut as the run raised (row 21411: the
    interrupt left the run at once, the deletion running on unjoined, which no close waited for; Code-12's
    review: so did the second, landing as the first's drain waited; row 21473: CPython 3.12's interrupted
    `Thread.join` read the deletion's worker as ended while it ran on, which its liveness read alike)."""
    import os
    import signal
    import sys
    import time

    import jax
    from affine_run import Regression

    import dew.checkpoints as checkpointing
    from dew.checkpoints import Checkpoints, Keep

    held, started, release, deleted = checkpointing._rmtrees, threading.Event(), threading.Event(), []

    def slow(paths, failures) -> None:
        first = not started.is_set()
        if first:
            started.set()
            release.wait(120)
        held(paths, failures)
        if first:
            deleted.append(True)

    def waiting() -> bool:
        """Whether the run's thread waits for the projection's deletion to end, settling it."""
        frame, names = sys._current_frames().get(threading.main_thread().ident), set()
        while frame is not None:
            names.add(frame.f_code.co_name)
            frame = frame.f_back
        return {"deletion_settled", "joined"} <= names and bool(names & {"wait", "join"})

    def interrupting() -> None:
        started.wait(120)
        while not waiting():
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(2)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(8)
        release.set()

    checkpointing._rmtrees = slow
    if jax.process_index() == 0:  # The deletion's owner, whose worker it joins.
        threading.Thread(target=interrupting, daemon=True).start()
    raised = None
    try:
        fitted(Checkpoints(str(args.out.parent / "run"), keep=Keep(latest=1, every=1, weights_only=True)),
               Regression(), steps=4)
    except BaseException as failure:  # the interrupt's outcome is the report
        raised = type(failure).__name__
    finally:
        ended = bool(deleted) or jax.process_index() != 0
        checkpointing._rmtrees = held
        release.set()
    return {"raised": raised, "ended": ended}


def late_interrupt(args) -> dict:
    """Two processes saving every step of a fit into one directory, keeping its older steps' weights alone,
    then closing their checkpoints, process 1 three seconds late: an interrupt lands on process 0 as it waits
    at the meeting that settles the projection's deletion (`_room.deletion_settled`), past its own word, and
    its close raises it; both close again. Reports the failure each first close raised (Code-12's review:
    process 0 kept the deletion it settled with its peers, and its second close met them at that settle
    alone)."""
    import os
    import signal
    import sys
    import time

    import jax
    from affine_run import Regression

    from dew.checkpoints import Checkpoints, Keep

    checkpoints = Checkpoints(str(args.out.parent / "run"), keep=Keep(latest=1, every=1, weights_only=True))
    fitted(checkpoints, Regression(), steps=4)

    def meeting() -> bool:
        """Whether the run's thread waits at the deletion's settling meeting."""
        frame, names = sys._current_frames().get(threading.main_thread().ident), set()
        while frame is not None:
            names.add(frame.f_code.co_name)
            frame = frame.f_back
        return {"deletion_settled", "_round"} <= names

    def interrupting() -> None:
        while not meeting():
            time.sleep(0.005)
        os.kill(os.getpid(), signal.SIGINT)

    if jax.process_index() == 0:
        threading.Thread(target=interrupting, daemon=True).start()
    else:
        time.sleep(3)
    raised = None
    try:
        checkpoints.close()
    except BaseException as failure:  # the interrupt's outcome is the report
        raised = type(failure).__name__
    checkpoints.close()
    return {"raised": raised}


def cut_commit(args) -> dict:
    """Two processes saving two steps, keeping their older steps' weights alone, each step's items held as the
    handle reads them (`kept`), then waiting for the saves, whose projection cuts the older step: an
    interrupt arrives on process 0 as the pool agrees that cut, held to the cut's hold's end. Reports what
    each process's wait raised, the cut, and the items its handle then reads each step the cut kept by, and
    whether it reads them from what it holds (the review of row 21477's fix: the interrupt landed as the hold
    ended, the handle still reading each step by the items its deletion takes)."""
    import dataclasses
    import signal

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    import dew.checkpoints as checkpointing
    from dew.checkpoints import Checkpoints, Keep
    from dew.data.dataset import Loader
    from dew.training import Trainer

    # Each process's share of a batch of `BATCH` rows.
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    checkpoints = Checkpoints(str(args.out.parent / "run"), keep=Keep(latest=1, every=1, weights_only=True))
    first = int(state.step)
    checkpoints.save(first, state)
    checkpoints.save(first + 1, dataclasses.replace(state, step=state.step + 1))
    checkpoints.kept()
    agreed, cut = checkpointing.agreed_values, {}

    def agreeing(phase, operation, said):
        values = agreed(phase, operation, said)
        if phase == "a projection's cut of the steps" and values[1][0] and not cut:
            cut.update(values[1][0])
            if jax.process_index() == 0:
                signal.raise_signal(signal.SIGINT)
        return values

    checkpointing.agreed_values = agreeing
    raised = None
    try:
        checkpoints.wait()
    except BaseException as failure:  # the interrupt's outcome is the report
        raised = type(failure).__name__
    finally:
        checkpointing.agreed_values = agreed
    read = {step: [list(checkpoints._payloads(int(step))), checkpoints._known(int(step)) is not None]
            for step in cut}
    checkpoints.close()
    return {"raised": raised, "cut": cut, "read": read}


def room_interrupt(args) -> dict:
    """Two processes, each with a local directory of its own, copying a step and then the next, an interrupt
    arriving on process 0 as the pool's listing of their local saves for the second ends (`_local.held`): it
    lands in the save's next agreement, its room's, on both. Reports what each process's save raised and
    whether the pool then reads the first step as its latest, every process reading it together (the review of
    the swept reads' fix: it landed between the listing and the room's agreement, process 1 waiting at the
    room's for process 0, which went on to its next read)."""
    import dataclasses
    import signal

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    from dew.checkpoints import Checkpoints, _local
    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    checkpoints = Checkpoints(str(args.out.parent / "run"), local_every=1,
                              local_directory=str(args.out.parent / f"local{jax.process_index()}"))
    first = int(state.step)
    checkpoints.save_local(first, state, None)
    checkpoints.wait()
    agreed, armed = _local.agreed_values, [True]

    def agreeing(phase, operation, said):
        values = agreed(phase, operation, said)
        if phase == "this process's local steps" and armed and jax.process_index() == 0:
            armed.clear()
            signal.raise_signal(signal.SIGINT)
        return values

    _local.agreed_values = agreeing
    raised = None
    try:
        checkpoints.save_local(first + 1, dataclasses.replace(state, step=state.step + 1), None)
    except BaseException as failure:  # the interrupt's outcome is the report
        raised = type(failure).__name__
    finally:
        _local.agreed_values = agreed
    latest = checkpoints.latest
    checkpoints.close()
    return {"raised": raised, "first": latest == first}


def write_interrupt(args) -> dict:
    """Two processes, each with a local directory of its own, copying a step and, with that write still in
    flight, the next, an interrupt arriving on process 0 as the second save settles the first (`landed`), or,
    the first waited for, as the second's room is agreed: it lands in that save's next agreement. Reports what
    each process's save raised, whether a write stands registered in flight then (the first's; none of the
    second, which no process began, its admission cancelled), and, once a wait drained it on every process,
    whether the pool reads the first step (the review of the swept reads' fix: the first was let go as its
    settling began, and the second began on one process as the other cancelled its round)."""
    import dataclasses
    import signal

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    from dew.checkpoints import Checkpoints, _local
    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    checkpoints = Checkpoints(str(args.out.parent / "run"), local_every=1,
                              local_directory=str(args.out.parent / f"local{jax.process_index()}"))
    first, settling = int(state.step), args.mode == "write_settling"
    checkpoints.save_local(first, state, None)
    if not settling:
        checkpoints.wait()
    agreed_values, agreed, armed = _local.agreed_values, _local.agreed, [True]

    def interrupting(phase: str) -> None:
        if phase == ("the local save in flight" if settling else "a local save's room made") and armed:
            armed.clear()
            if jax.process_index() == 0:
                signal.raise_signal(signal.SIGINT)

    def agreeing_values(phase, operation, said):
        interrupting(phase)  # Before the round: the save's hold keeps it for the round's operation.
        return agreed_values(phase, operation, said)

    def agreeing(phase, operation):
        held = agreed(phase, operation)
        interrupting(phase)  # Past the round: the save's hold keeps it for its next round.
        return held

    _local.agreed_values, _local.agreed = agreeing_values, agreeing
    raised = None
    try:
        checkpoints.save_local(first + 1, dataclasses.replace(state, step=state.step + 1), None)
    except BaseException as failure:  # the interrupt's outcome is the report
        raised = type(failure).__name__
    finally:
        _local.agreed_values, _local.agreed = agreed_values, agreed
    unlanded = checkpoints._local_unlanded
    registered = unlanded is not None and unlanded.step == first
    checkpoints.wait()
    report = {"raised": raised, "registered": registered, "drained": checkpoints._local_unlanded is None,
              "first": checkpoints.latest == first}
    checkpoints.close()
    return report


def settled_interrupt(args) -> dict:
    """Two processes, each with a local directory of its own, copying a step and waiting for it, process 1
    three seconds late: an interrupt arrives on process 0 as it waits at the round that settles the write,
    which goes on to pass, and lands past it. Reports what each first wait raised, whether a write stands in
    flight after it, and whether a second wait on both then reads the step (the review of the swept reads'
    fix: it landed before process 0 let its write go, which process 1 had, and process 0's next wait met no
    peer)."""
    import os
    import signal
    import sys
    import time

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader
    from dew.training import Trainer

    def settling() -> bool:
        frame = sys._current_frames().get(threading.main_thread().ident)
        while frame is not None:
            if frame.f_code.co_name == "_round" and frame.f_locals.get("phase") == "the local save in flight":
                return True
            frame = frame.f_back
        return False

    def interrupting() -> None:
        while not settling():
            time.sleep(0.01)
        os.kill(os.getpid(), signal.SIGINT)

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    checkpoints = Checkpoints(str(args.out.parent / "run"), local_every=1,
                              local_directory=str(args.out.parent / f"local{jax.process_index()}"))
    first = int(state.step)
    checkpoints.save_local(first, state, None)
    if jax.process_index() == 0:
        threading.Thread(target=interrupting, daemon=True).start()
    else:
        time.sleep(3)
    raised = None
    try:
        checkpoints.wait()
    except BaseException as failure:  # the interrupt's outcome is the report
        raised = type(failure).__name__
    in_flight = checkpoints._local_unlanded is not None
    checkpoints.wait()
    report = {"raised": raised, "in_flight": in_flight, "first": checkpoints.latest == first}
    checkpoints.close()
    return report


def _own_local(args):
    """A handle on the run's directory beside `args.out`, copying every step to a local directory of this
    process's own."""
    import jax

    from dew.checkpoints import Checkpoints

    return Checkpoints(str(args.out.parent / "run"), local_every=1,
                       local_directory=str(args.out.parent / f"local{jax.process_index()}"))


def refused_write(args) -> dict:
    """Two processes, each with a local directory of its own, copying a step and waiting for it, then the
    next, process 0's writer refusing it with an I/O error past the save's admission as process 1 writes its
    whole copy, a replica of every shard: reports what each save raised, whether a second handle on the
    run's directories then reads the first step as the latest, before any wait, and whether the pool does
    once a wait settled the write, then whether the next step's save lands and leaves no copy of the refused
    one. As `refused_withdrawal`, process 1's withdrawal of its whole copy fails with an I/O error as it
    renames the copy out of its step's place, the refused save ending; the report says too whether any
    withdrawn copy's directory is left on a process once the wait settled it (the review of the swept reads'
    fix: that copy stood, and a handle read the refused save from it; a withdrawal failing on one process
    left the write in flight there alone; row 21511: a deletion failing on one process left its whole replica
    for a fresh handle to read; the review of row 21655's fix: a rename failing left the copy readable in its
    place; a refusal its storage made is skipped, one of the program's code raised, `_room.faulted`)."""
    import contextlib
    import dataclasses
    import errno
    from unittest import mock

    import jax
    import optax
    import orbax.checkpoint as ocp
    from affine_run import BATCH, Counting, Regression
    from etils import epath

    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    checkpoints, first = _own_local(args), int(state.step)
    checkpoints.save_local(first, state, None)
    checkpoints.wait()
    root = epath.Path(checkpoints.local_path)
    paths = type(root)
    save, rename, refusals = ocp.CheckpointManager.save, paths.rename, []

    def saving(manager, *given, **asked):
        if jax.process_index() == 0:
            raise OSError(errno.EIO, "Input/output error: the writer refused the save")
        return save(manager, *given, **asked)

    def renaming(path, *given, **asked):
        # The withdrawal's rename alone, the save refused by then (`Unlanded.withdrawn`).
        refused = checkpoints._local_unlanded is not None and checkpoints._local_unlanded.withdrawn
        if args.mode == "refused_withdrawal" and jax.process_index() == 1 and refused and not refusals:
            refusals.append(True)
            raise OSError(errno.EIO, "Input/output error renaming a withdrawn copy")
        return rename(path, *given, **asked)

    raised = None
    try:
        with mock.patch.object(ocp.CheckpointManager, "save", saving), \
                mock.patch.object(paths, "rename", renaming):
            checkpoints.save_local(first + 1, dataclasses.replace(state, step=state.step + 1), None)
    except Exception as failure:  # the refusal's outcome is the report
        raised = type(failure).__name__
    with contextlib.closing(_own_local(args)) as other:
        before = other.latest == first
    checkpoints.wait()
    left = sorted(entry.name for entry in root.iterdir() if "withdrawn" in entry.name)
    report = {"raised": raised, "before": before, "first": checkpoints.latest == first, "left": left,
              "skipped": [skip.step for skip in checkpoints.skips]}
    checkpoints.save_local(first + 2, dataclasses.replace(state, step=state.step + 2), None)
    checkpoints.wait()
    report.update(next=checkpoints.latest == first + 2, stray=(root / str(first + 1)).exists())
    checkpoints.close()
    return report


def failed_write(args) -> dict:
    """Two processes, each with a local directory of its own, copying a step and waiting for it, then the
    next, both submissions passing, process 0's writer failing with an I/O error as it publishes its copy
    while process 1 publishes its whole copy, a replica of every shard: reports what the waits raised,
    whether a second handle on the run's directories then reads the first step as the latest, whether any
    withdrawn copy's directory is left, and whether the pool reads the first step once a further wait settled
    nothing more (row 21615: the wait raised before the save was withdrawn, and process 1's finished copy
    stood for a fresh handle to read). As `cancelled_failed_write`, process 1's first landing is cancelled
    as process 0's writer's failure is found, and the next wait settles the save (its review: the failure,
    raised by the writer once, was lost to the cancelled round, and the next wait found the write landed)."""
    import contextlib
    import dataclasses
    import errno
    from unittest import mock

    import jax
    import optax
    import orbax.checkpoint as ocp
    from affine_run import BATCH, Counting, Regression
    from etils import epath

    from dew.data.dataset import Loader
    from dew.training import Trainer

    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1)
    checkpoints, first = _own_local(args), int(state.step)
    checkpoints.save_local(first, state, None)
    checkpoints.wait()
    root = epath.Path(checkpoints.local_path)
    renamed = ocp.path.atomicity.AtomicRenameTemporaryPath
    finalize, waited, cancelled = renamed.finalize, ocp.CheckpointManager.wait_until_finished, []

    async def publishing(path) -> None:
        # The rename that publishes a copy, Orbax's, beneath the local tier's own (`Published`).
        if jax.process_index() == 0:
            raise OSError(errno.EIO, "Input/output error publishing a local copy")
        await finalize(path)

    def waiting(manager) -> None:
        if args.mode == "cancelled_failed_write" and jax.process_index() == 1 and not cancelled:
            cancelled.append(True)
            raise KeyboardInterrupt
        waited(manager)

    raised = []
    with mock.patch.object(renamed, "finalize", publishing), \
            mock.patch.object(ocp.CheckpointManager, "wait_until_finished", waiting):
        checkpoints.save_local(first + 1, dataclasses.replace(state, step=state.step + 1), None)
        for _ in range(2 if args.mode == "cancelled_failed_write" else 1):
            try:
                checkpoints.wait()
            except BaseException as failure:  # each wait's outcome is the report
                raised.append(type(failure).__name__)
    with contextlib.closing(_own_local(args)) as other:
        before = other.latest == first
    left = sorted(entry.name for entry in root.iterdir() if "withdrawn" in entry.name)
    checkpoints.wait()
    report = {"raised": raised, "before": before, "left": left, "first": checkpoints.latest == first,
              "skipped": [skip.step for skip in checkpoints.skips]}
    checkpoints.close()
    return report


def three_failures(args) -> dict:
    """Three processes, each with a local directory of its own, copying a step and waiting for it, then the
    next, rank 0's writer failing with an I/O error as it publishes its copy, rank 1's finding no room as it
    publishes and its clearing of the partial write failing with an I/O error, while rank 2 publishes its
    whole copy: reports what the waits raised, whether a second handle on the run's directories then reads
    the first step as the latest, whether any withdrawn copy's directory is left, whether the pool reads the
    first step, the steps skipped and whether this process's clearing failed (row 21658)."""
    import contextlib
    import dataclasses
    from unittest import mock

    import jax
    import optax
    import orbax.checkpoint as ocp
    from affine_run import Counting, Regression
    from etils import epath

    from dew.data.dataset import Loader
    from dew.training import Trainer

    # Two rows of each process's, a batch the three processes' devices split alike.
    state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0)).fit(
        Loader(lambda partition: Counting(2), None, None, 6), steps=1)
    checkpoints, first = _own_local(args), int(state.step)
    checkpoints.save_local(first, state, None)
    checkpoints.wait()
    root = epath.Path(checkpoints.local_path)
    renamed, paths = ocp.path.atomicity.AtomicRenameTemporaryPath, type(root)
    finalize, rmtree, rank, clearing = renamed.finalize, paths.rmtree, jax.process_index(), []

    async def publishing(path) -> None:
        # The rename that publishes a copy, Orbax's, beneath the local tier's own (`Published`).
        if rank == 0:
            raise OSError(errno.EIO, "Input/output error publishing a local copy")
        if rank == 1:
            raise OSError(errno.ENOSPC, "No space left on device publishing a local copy")
        await finalize(path)

    def deleting(path, *given, **asked) -> None:
        # Rank 1's clearing of what its write left, a temporary name of Orbax's.
        if rank == 1 and ocp.path.atomicity_types.TMP_DIR_SUFFIX in path.name:
            clearing.append(path.name)
            raise OSError(errno.EIO, f"Input/output error clearing {path}")
        rmtree(path, *given, **asked)

    raised = []
    with mock.patch.object(renamed, "finalize", publishing), mock.patch.object(paths, "rmtree", deleting):
        checkpoints.save_local(first + 1, dataclasses.replace(state, step=state.step + 1), None)
        try:
            checkpoints.wait()
        except BaseException as failure:  # the wait's outcome is the report
            raised.append(type(failure).__name__)
    with contextlib.closing(_own_local(args)) as other:
        before = other.latest == first
    left = sorted(entry.name for entry in root.iterdir() if "withdrawn" in entry.name)
    checkpoints.wait()
    report = {"raised": raised, "before": before, "left": left, "first": checkpoints.latest == first,
              "skipped": [skip.step for skip in checkpoints.skips], "clearing_failed": bool(clearing)}
    checkpoints.close()
    return report


def signalled_wait(args) -> dict:
    """One process's fit of four steps saving every second one, whose last save its storage fails with an I/O
    error while a thread signals the process SIGUSR1 as fast as it can for two seconds, the save's wait
    taking each; then the storage takes it, and SIGUSR1 every 50 ms wakes the wait to try again. Reports the
    step the run ended at and the steps committed."""
    import os
    import signal
    import time

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression
    from room_support import Quoted, Stated

    from dew.data.dataset import Loader
    from dew.training import Trainer

    failing, ended = threading.Event(), threading.Event()
    failing.set()

    def refuses(step: int, size: int) -> bool:
        return failing.is_set() and step == 4

    def io_error(step: int) -> BaseException:
        return OSError(errno.EIO, f"Input/output error writing step {step}")

    checkpoints = Quoted(str(args.out.parent / "run"), refuses, io_error, room=Stated(1 << 60), keep=10,
                         wait=120.0)

    def signalling() -> None:
        while 4 not in checkpoints.refused and not ended.is_set():
            time.sleep(0.01)
        storm = time.monotonic() + 2.0
        while time.monotonic() < storm and not ended.is_set():
            os.kill(os.getpid(), signal.SIGUSR1)
        failing.clear()
        while not ended.wait(0.05):
            os.kill(os.getpid(), signal.SIGUSR1)

    # A signal landing past the save's wait, which takes SIGUSR1 for its own while it waits, ends nothing.
    signal.signal(signal.SIGUSR1, lambda number, frame: None)
    thread = threading.Thread(target=signalling, daemon=True)
    thread.start()
    try:
        state = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
            Loader(lambda partition: Counting(), None, None, BATCH), steps=4, checkpoint_every=2)
    finally:
        ended.set()
        thread.join()
    return {"step": int(state.step), "committed": checkpoints.committed()}


def blind_rank(args) -> dict:
    """Two processes sharing a checkpoint directory, rank 1 reading the mark process 0 writes there as absent
    (`os.path.exists`, as an NFS client caching its lookup reads it) until the fit's third save: a four-step
    fit saving every step, from the trainer's initial state handed it, which checks the directory as it starts
    (`_room.preflight`). Reports whether that check warned this process, the steps committed, the steps this
    process's tracker heard skipped, what each skip failed on and the step the run ended at. As
    `blind_record`, the run holds a configured run's record (`Checkpoints.hold_run`), and the directory is
    remounted empty at its path as rank 1 comes to see it, which process 0's record there goes with; reports
    too whether the directory holds the record at the run's end."""
    import json
    import logging
    import os
    from unittest import mock

    import jax
    from affine_run import Regression
    from etils import epath

    from dew.checkpoints import RUN_FILE, Checkpoints

    exists, seeing, run = os.path.exists, [False], str(args.out.parent / "run")
    record = {"class": "configured", "fields": {"steps": 4}}

    def looked(path) -> bool:
        if not seeing[0] and jax.process_index() == 1 and ".dew-shared-" in os.fspath(path):
            return False
        return exists(path)

    class Seeing(Checkpoints):
        def save(self, step, *options, **named):
            if step >= 3 and not seeing[0] and args.mode == "blind_record" and jax.process_index() == 0:
                (epath.Path(run) / RUN_FILE).unlink(missing_ok=True)
            seeing[0] = seeing[0] or step >= 3
            super().save(step, *options, **named)

    class Heard(logging.Handler):
        """The functions whose warnings the checkpoints' room logged."""

        def __init__(self) -> None:
            super().__init__(logging.WARNING)
            self.heard: list[str] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.heard.append(record.funcName)

    checkpoints, heard = Seeing(run, keep=10), Heard()
    if args.mode == "blind_record":
        checkpoints.hold_run(record)
    logging.getLogger("dew.checkpoints._room").addHandler(heard)
    with mock.patch.object(os.path, "exists", looked):
        steps, reported = fitted(checkpoints, Regression(), steps=4, handed=True)
    path = epath.Path(run) / RUN_FILE
    return {"warned": "preflight" in heard.heard, "committed": checkpoints.committed(),
            "reported": reported, "causes": [skip.cause.split(":")[0] for skip in checkpoints.skips],
            "steps": steps, "recorded": path.exists() and json.loads(path.read_text()) == record}


def replica_local(args) -> dict:
    """Two processes, one device each, copying every step of a fit replicated on both to their hosts' own
    disks, each under a local directory of its own (`local<rank>`); rank 1's copies then lost, and the pool's
    checkpoints opened again: reports the step the pool reads and the directory each process names as the
    one it reads it from (`Checkpoints.source`), rank 1 the holder's replica."""
    import shutil

    import jax
    import optax
    from affine_run import BATCH, Counting, Regression
    from jax.experimental import multihost_utils

    from dew.data.dataset import Loader
    from dew.training import Trainer

    rows = Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH)
    with _own_local(args) as checkpoints:
        Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints).fit(
            rows, steps=2, checkpoint_final=False)
    if jax.process_index() == 1:
        shutil.rmtree(checkpoints.local_path)
    multihost_utils.sync_global_devices("rank 1's local copies lost")
    with _own_local(args) as reopened:
        latest = reopened.latest
        return {"latest": latest, "source": None if latest is None else reopened.source(latest)}


def unlockable_local(args) -> dict:
    """Two processes copying every step of a fit to their own disks, process 0's lock of its local directory
    refused as the room for its third copy deletes its first (`_local.standing`); or, as `unlockable_resume`,
    the fit's two steps copied, then resumed, process 0's shared lock refused as the resume lists the pool's
    local saves: reports the failure each process raised."""
    import fcntl
    from unittest import mock

    import jax
    from affine_run import Regression

    from dew.checkpoints import Checkpoints

    flock, resumed = fcntl.flock, args.mode == "unlockable_resume"

    def refused(fd, operation):
        # The run's own lock, its writer's publication on its thread untouched.
        moving = operation & fcntl.LOCK_EX and threading.current_thread() is threading.main_thread()
        if (operation & fcntl.LOCK_SH if resumed else moving) and jax.process_index() == 0:
            raise (PermissionError(errno.EACCES, "Permission denied") if resumed
                   else OSError(errno.ENOLCK, "No locks available"))
        return flock(fd, operation)

    def opened() -> Checkpoints:
        return Checkpoints(str(args.out.parent / "run"), local_directory=str(args.out.parent / "local"),
                           local_every=1)

    if resumed:
        with opened() as checkpoints:
            fitted(checkpoints, Regression(), steps=2)
    try:
        with mock.patch.object(fcntl, "flock", refused), opened() as checkpoints:
            fitted(checkpoints, Regression(), steps=4)
    except Exception as failure:
        return {"raised": type(failure).__name__}
    return {"raised": None}


def first_local_full(args) -> dict:
    """Two processes copying every step of a three-step fit to their hosts' own disks, rank 1's disk with no
    room to make its local directory as the first copy opens its writer, or, as `only_local_full`, of a
    one-step fit whose one copy that is, settled as the fit ends, the pool saving its last step after: reports
    the step the run ended at, the local skips its tracker received and the local steps this process's disk
    holds."""
    import jax
    import optax
    from affine_run import BATCH, Counting, Regression
    from recording import RecordingTracker
    from room_support import nospace

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader
    from dew.telemetry.records import CheckpointSkipped
    from dew.training import Trainer

    refused: list[int] = []

    class Unmade(Checkpoints):
        def _open_local(self):
            if jax.process_index() == 1 and self._local_manager is None and not refused:
                refused.append(1)
                raise nospace(1)
            return super()._open_local()

    tracker = RecordingTracker()
    checkpoints = Unmade(str(args.out.parent / "run"), local_directory=str(args.out.parent / "local"),
                         local_every=1)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), tracker=tracker,
                      checkpoints=checkpoints)
    steps = 1 if args.mode == "only_local_full" else 3
    # Each process's share of a batch of `BATCH` rows.
    state = trainer.fit(Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=steps,
                        checkpoint_final=False)
    # The pool's own save after the copy rank 1 never began meets at the same barriers on every process.
    checkpoints.save(int(state.step), state)
    checkpoints.close()
    root = args.out.parent / "local" / f"process{jax.process_index()}"
    return {"step": int(state.step),
            "reported": [record.step for _, record in tracker.artifacts
                         if isinstance(record, CheckpointSkipped)],
            "local": sorted(int(entry.name) for entry in root.iterdir() if entry.name.isdigit())
            if root.exists() else []}


def refused_local(args) -> dict:
    """Two processes whose copy of a one-step fit to their hosts' own disks rank 1 is refused the writer of
    (no permission to make its local directory), rank 0 having handed Orbax its own: every process skips it,
    and the pool's own save of that step through the same handle after lands on every process. Reports what
    each process raised, the steps the pool committed and the local steps it skipped."""
    import jax
    import optax
    from affine_run import BATCH, Counting, Regression

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader
    from dew.training import Trainer

    class Refused(Checkpoints):
        def _open_local(self):
            if jax.process_index() == 1:
                raise PermissionError(13, "Permission denied making the local directory")
            return super()._open_local()

    # Its fit copies no step, its one step short of `local_every`: the copy after it is the one refused.
    checkpoints = Refused(str(args.out.parent / "run"), local_directory=str(args.out.parent / "local"),
                          local_every=2)
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints)
    # Each process's share of a batch of `BATCH` rows.
    state = trainer.fit(Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=1,
                        checkpoint_final=False)
    raised = None
    try:
        checkpoints.save_local(1, state, None)
    except Exception as failure:
        raised = type(failure).__name__
    checkpoints.save(1, state)
    checkpoints.wait()
    committed, skipped = checkpoints.committed(), [skip.step for skip in checkpoints.skips]
    checkpoints.close()
    return {"raised": raised, "committed": committed, "skipped": skipped}


def _local_run(args):
    """Two processes' checkpoints copying every step of a regression to their hosts' own disks, the run's
    arrays laid out over both (FSDP), so each copy holds its own process's shards alone, and a trainer of
    them."""
    import jax
    import optax
    from affine_run import Regression

    from dew.checkpoints import Checkpoints
    from dew.training import Layout, MeshSpec, Trainer

    checkpoints = Checkpoints(str(args.out.parent / "run"), local_directory=str(args.out.parent / "local"),
                              local_every=1)
    return checkpoints, Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), mesh=MeshSpec(fsdp=2),
                                checkpoints=checkpoints, layout=Layout(min_shard=1))


def _held_digest(state) -> str:
    """A digest of the shards of `state`'s weights this process holds."""
    import hashlib

    import jax
    import numpy as np

    digest = hashlib.sha256()
    for leaf in jax.tree.leaves(state.variables):
        for shard in leaf.addressable_shards:
            digest.update(np.ascontiguousarray(np.asarray(shard.data)).tobytes())
    return digest.hexdigest()[:16]


def replace_local(args) -> dict:
    """Two processes copying step 2 of a fit to their own disks (`_local_run`), then copying a step 2 of other
    weights over the first copy, both landing: reports the two saves' ids, a digest of the shards of each
    one's weights this process holds, and this process's local directory."""
    import dataclasses

    import jax
    from affine_run import BATCH, Counting

    from dew.data.dataset import Loader

    checkpoints, trainer = _local_run(args)
    # Each process's share of a batch of `BATCH` rows.
    state = trainer.fit(Loader(lambda partition: Counting(BATCH // 2), None, None, BATCH), steps=2,
                        checkpoint_final=False)
    checkpoints.wait()
    first = checkpoints.local_save(2)
    other = dataclasses.replace(state, variables=jax.tree.map(lambda leaf: leaf + 1, state.variables))
    checkpoints.save_local(2, other, None)
    checkpoints.wait()
    return {"first": first, "second": checkpoints.local_save(2), "local": checkpoints.local_path,
            "weights": [_held_digest(state), _held_digest(other)]}


def reread_local(args) -> dict:
    """Two processes opening the local copies `replace_local` wrote, as a test left them: the step the pool
    reads, its save's id, the save in step 2's place on this process's disk once it was read, the directory
    the run names as the one it reads, below the local directory, and a digest of the shards of the weights
    this process restores of step 2 (`_held_digest`)."""
    from etils import epath

    from dew.checkpoints._step_records import step_header

    checkpoints, trainer = _local_run(args)
    latest, save = checkpoints.latest, checkpoints.local_save(2)
    header = step_header(epath.Path(checkpoints.local_path) / "2")
    source = Path(checkpoints.source(2)).relative_to(checkpoints.local_directory or "")
    restored, _ = checkpoints.restore(trainer.place()[0], 2)
    return {"latest": latest, "save": save, "source": source.as_posix(),
            "placed": None if header is None else (header.custom_metadata or {}).get("save"),
            "weights": _held_digest(restored)}


MODES = {"full_disk": full_disk, "full_disk_timeout": full_disk, "one_process_full": one_process_full,
         "unswept_store": unswept, "undeleted_orphan": unswept, "unrecorded_run": unrecorded,
         "late_plan": late_plan,
         "late_plan_interrupted": late_plan, "late_read": late_plan,
         "replace_local": replace_local, "reread_local": reread_local,
         "first_local_full": first_local_full, "only_local_full": first_local_full,
         "refused_local": refused_local,
         "unclearable_projection": unclearable, "unclearable_save": unclearable,
         "undeletable_projection": unclearable, "unstartable_projection": unclearable,
         "local_backend_full": local_backend_full, "local_open_refused": local_backend_full,
         "untransported_projection": unclearable, "unlockable_local": unclearable,
         "unlockable_resume": unclearable, "unprunable_save": unclearable, "unlistable_save": unclearable,
         "interrupted_deletion": interrupted_deletion, "replica_local": replica_local,
         "late_interrupt": late_interrupt, "cut_commit": cut_commit, "room_interrupt": room_interrupt,
         "write_settling": write_interrupt, "write_submitting": write_interrupt,
         "settled_interrupt": settled_interrupt, "refused_write": refused_write,
         "refused_withdrawal": refused_write, "failed_write": failed_write,
         "cancelled_failed_write": failed_write,
         "skewed_commit": skewed_commit,
         "late_commit_write": skewed_commit, "three_failures": three_failures, "blind_rank": blind_rank,
         "blind_record": blind_rank, "signalled_wait": signalled_wait,
         "unopened_inventory": unopened_inventory, "named_resume": named_resume, "planned_save": planned_save,
         "stale_plan": stale_plan, "unread_metrics": unread_metrics, "unlooked_root": unread_metrics,
         "unlisted_generation": unlisted_generation}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
