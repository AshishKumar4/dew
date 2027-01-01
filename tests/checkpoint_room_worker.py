"""One process of a pool whose checkpoint directory fills up (`dew.checkpoints._room`).

Driven by tests/test_checkpoint_room.py. The mode records what it saw into --out, and the test reads it back.
dew's training is imported inside the mode, as `multiprocess_worker`'s is, so the pool joins before any JAX
backend opens.
"""

from __future__ import annotations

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


def unlisted_generation(args) -> dict:
    """Two processes saving step 1 of a fit's state under one generation, then, through a fresh handle on the
    run whose listing on process 1 misses the step, that step again under its generation, then under another,
    and then step 2, each as a run's save mid-run is taken (`Checkpoints.written`): reports whether each save
    was taken and the steps committed."""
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
        for step, save in ((1, "generation-1"), (1, "generation-2"), (2, None)):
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


MODES = {"one_process_full": one_process_full,
         "replace_local": replace_local, "reread_local": reread_local,
         "unlisted_generation": unlisted_generation}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
