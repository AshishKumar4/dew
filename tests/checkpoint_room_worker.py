"""One process of a pool whose checkpoint directory fills up (`dew.checkpoints._room`).

Driven by tests/test_checkpoint_room.py. The mode records what it saw into --out, and the test reads it back.
dew's training is imported inside the mode, as `multiprocess_worker`'s is, so the pool joins before any JAX
backend opens.
"""

from __future__ import annotations

import numpy as np
from process_support import serve_mode, worker_parser


def full_disk(args) -> dict:
    """Two processes fit the affine regression for six steps, saving every step into one directory whose
    room is short throughout (`Quota` of none). Each process's saves are refused alike, step 3's once and
    step 5's at every try: rank 0's as a store's wrapped error, rank 1's with no space. Reports the steps each
    process's saves were refused at, the steps it skipped, the steps the directory holds, the step the run
    ended at and the skips its tracker received (rank 0's alone receives any). As `full_disk_timeout`, the
    last step's save is refused past its 2 s wait instead: each process reports the failure it raised and
    the steps refused, its attempts at the last step as process 0 timed them for the pool."""
    import jax
    import optax
    from affine_run import Regression
    from recording import RecordingTracker
    from room_support import Quota, Quoted, nospace, scheduled, wrapped

    from dew.data.dataset import Loader
    from dew.telemetry.records import CheckpointSkipped
    from dew.training import Trainer

    rank = jax.process_index()

    def rows():
        rng = np.random.default_rng(rank)
        while True:
            x = rng.normal(size=(4, 3)).astype(np.float32)
            yield {"x": x, "y": 2 * x[:, :2]}

    timeout = args.mode == "full_disk_timeout"
    # The last step's save refused past any wait (`--mode full_disk_timeout`), else steps 3 and 5 refused.
    refuses = scheduled({6: 1 << 30} if timeout else {3: 1, 5: 1 << 30})
    checkpoints = Quoted(str(args.out.parent / "run"), refuses, wrapped if rank == 0 else nospace,
                         room=Quota(0), keep=10, wait=2.0)
    tracker = RecordingTracker()
    trainer = Trainer(Regression(), optax.sgd(0.01), key=jax.random.key(0), checkpoints=checkpoints,
                      tracker=tracker)
    try:
        state = trainer.fit(Loader(lambda partition: rows(), None, None, 8), steps=6, checkpoint_every=1)
    except (OSError, ValueError) as failure:
        if not timeout:
            raise
        # Each process raises its own save's failure past the wait process 0 timed for the pool.
        return {"raised": type(failure).__name__, "refused": checkpoints.refused}
    reported = [record.step for _, record in tracker.artifacts if isinstance(record, CheckpointSkipped)]
    return {"refused": checkpoints.refused, "skipped": checkpoints.skipped,
            "committed": checkpoints.committed(), "steps": int(state.step), "reported": reported}


MODES = {"full_disk": full_disk, "full_disk_timeout": full_disk}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
