"""Workers for a profile window a pool cannot stop on every rank (`dew.telemetry.profile.exported`): each
process a rank of a run whose window rank 0 cannot write its trace for.

dew is imported inside the modes, as `multiprocess_worker`'s are, so the pool starts before JAX does.
"""

from __future__ import annotations

from pathlib import Path

from multiprocess_worker import make_objective
from pool_records import BATCH, indexed_loader
from process_support import serve_mode, worker_parser

from dew.training import TrainerAdvanced


def mode_profile_stop_failure(args) -> dict:
    """A profile window whose capture rank 0 cannot stop: its capture's directory replaced by a file while the
    window traces (by an observer, which runs at each step on the loop), so its trace cannot be written as
    the window stops, a directory under a file being one no user can make, root included, while rank 1's stop
    starts its export. Every rank trains on (a profile never ends a run), and the run's cleanup waits for the
    export rank 1 started (`dew.telemetry.profile.exported`): its manifest is written as the fit returns."""
    import shutil

    import jax
    import optax

    from dew._coordination import agree_process_phase
    from dew.data.dataset import Loader
    from dew.training import Observe, ProfileWindow, Trainer

    profile_dir = Path(args.profile_dir)

    def locked(state) -> int:
        # On rank 0, the window's capture a file in its directory's place, at the window's first step,
        # before it stops.
        if jax.process_index() == 0:
            for capture in (profile_dir / "process-0").glob("capture-*"):
                if capture.is_dir():
                    shutil.rmtree(capture)
                    capture.write_bytes(b"")
        return 0

    loader = indexed_loader(args.records, BATCH // args.processes)
    trainer = Trainer(make_objective(), optax.adam(1e-3), key=jax.random.key(0),
                      advanced=TrainerAdvanced(profile=ProfileWindow(str(profile_dir), steps=2, warmup=0)))
    error, step = None, None
    try:
        step = int(trainer.fit(Loader(lambda partition: iter(loader), None, batch=BATCH, records=None),
                               steps=args.steps, log_every=1, observe=Observe(1, locked)).step)
    except BaseException as failure:
        error = failure
    manifests = len(list((profile_dir / f"process-{args.process_id}").glob("capture-*/manifest.json")))
    recovered = agree_process_phase(None, phase="after the profile stop failure")
    return {"failed": None if error is None else
            f"{type(error).__name__}: {error} | {'; '.join(getattr(error, '__notes__', ()))}",
            "step": step, "manifests": manifests, "recovered": recovered}


MODES = {"profile_stop_failure": mode_profile_stop_failure}


def main(argv=None) -> None:
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--profile-dir", required=True)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--records", type=int, default=BATCH * 16)
    serve_mode(MODES, parser.parse_args(argv))


if __name__ == "__main__":
    main()
