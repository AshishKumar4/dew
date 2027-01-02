"""One process of a pool whose checkpoint directory fills up (`dew.checkpoints._room`).

Driven by tests/test_checkpoint_room.py. The mode records what it saw into --out, and the test reads it back.
dew's training is imported inside the mode, as `multiprocess_worker`'s is, so the pool joins before any JAX
backend opens.
"""

from __future__ import annotations

from pathlib import Path

from process_support import serve_mode, worker_parser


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


MODES = {
         "replace_local": replace_local, "reread_local": reread_local,
         "unlisted_generation": unlisted_generation}


def main(argv=None) -> None:
    serve_mode(MODES, worker_parser(MODES, __doc__).parse_args(argv))


if __name__ == "__main__":
    main()
