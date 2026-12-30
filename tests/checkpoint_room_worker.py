"""One process of a pool whose checkpoint directory fills up (`dew.checkpoints._room`).

Driven by tests/test_checkpoint_room.py. The mode records what it saw into --out, and the test reads it back.
dew's training is imported inside the mode, as `multiprocess_worker`'s is, so the pool joins before any JAX
backend opens.
"""

from __future__ import annotations

import threading

import numpy as np
from process_support import serve_mode, worker_parser


def fitted(checkpoints, objective, steps=6) -> tuple[int, list[int]]:
    """Two processes' fit of `objective`, an affine regression, for `steps` steps, saving every step to
    `checkpoints`: the step it ended at and the skips this process's tracker received."""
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
    state = trainer.fit(Loader(lambda partition: rows(), None, None, 8), steps=steps, checkpoint_every=1)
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


MODES = {"full_disk": full_disk, "full_disk_timeout": full_disk, "one_process_full": one_process_full}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
