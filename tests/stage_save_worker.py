"""A pool's ranks for a pipeline whose stages are each one process's devices (`test_multiprocess`'s
stage-save cell, row 10780), run as `multiprocess_worker`'s modes are."""

import sys

import numpy as np
from process_support import serve_mode, worker_parser


def mode_stage_save(args) -> dict:
    """A two-stage pipeline whose stages are each one process's devices alone (its devices interleaved
    so the stage axis, the mesh's last, pairs one of each process's): its finite check over leaves placed
    on each stage alone; a step checkpointed on the local tier (`--local-dir`) alone, resumed from it to a
    step the persistent tier (`--run-dir`) holds too, and resumed from that one step further (row 10780:
    each rank read each stage's finite flag, those outside a stage holding none of it, and Orbax refused
    each stage's rows as host-local arrays)."""
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from dew.checkpoints import Checkpoints
    from dew.nn.finite import finite_flags
    from dew.training import MeshSpec

    # One leaf on each process's devices alone, the second holding a NaN.
    flags = []
    for rank in range(jax.process_count()):
        devices = [device for device in jax.devices() if device.process_index == rank]
        sharding = NamedSharding(Mesh(devices, ("x",)), P())
        value = np.full((4,), np.nan if rank == 1 else 1.0, np.float32)
        flags.append(jax.make_array_from_single_device_arrays(
            value.shape, sharding, [jax.device_put(value, device) for device in devices
                                    if device.process_index == jax.process_index()], dtype=value.dtype))
    read = finite_flags(flags)

    from test_stage_local import ADAM, decoder, stream, trainer

    paired = paired_devices()
    mesh = MeshSpec(fsdp=2, stage=2)
    staged_values, refused = _handled(mesh.build(paired), args.run_dir)
    persistent = Checkpoints(str(args.run_dir))

    def run(steps: int, *, local: bool = True, resume: str = "require") -> tuple[int, int | None]:
        kept = (Checkpoints(str(args.run_dir), local_directory=str(args.local_dir), local_every=1) if local
                else Checkpoints(str(args.run_dir)))
        # A frozen scalar a layer, which the store holds, each stage's rows on its own devices.
        staged = trainer(decoder(layer_scalar="frozen"), ADAM, mesh, len(paired), checkpoints=kept)
        staged.device_mesh = mesh.build(paired)
        stepped = int(staged.fit(stream(), steps=steps, checkpoint_every=2, log_every=1, resume=resume,
                                 checkpoint_final=False).step)
        return stepped, persistent.latest

    # Step 1 on the local tier alone (the persistent tier holds none), resumed from it to step 2, which the
    # persistent tier holds; then that resumed from the persistent tier alone to step 3, which it does not.
    steps = [run(1, resume="never"), run(2), run(3, local=False)]
    return {"process_index": jax.process_index(), "finite": read, "steps": steps, "handled": staged_values,
            "refused": refused, "stray_refused": _stray(mesh.build(paired), args.run_dir),
            "lost": _lost(paired, args.run_dir, args.local_dir)}


def paired_devices() -> list:
    """The pool's devices interleaved one of each process's at a time (each process's sorted by id), so a
    mesh whose last axis is the stage axis pairs one of each process's: its stages each one process's
    devices alone."""
    import jax

    return [device for pair in zip(*(sorted((device for device in jax.devices()
                                             if device.process_index == rank), key=lambda d: d.id)
                                     for rank in range(jax.process_count())), strict=True)
            for device in pair]


def _lost(paired, run_dir, local_dir) -> list[int]:
    """A pipeline whose stages each copy their rows over a replicas axis of one device of each process, each
    reading its share of a step's rows, its step 1 saved on the local tier alone (`save_local`), process
    1's local copy then lost, as a replaced host's is, and the run resumed through its fit from that step to
    the next: the steps each fit stepped to, the lost copy recovered from process 0's replica of every
    stage's rows (rows 10813, 10814; row 10897: they were proven through their primitives alone)."""
    import functools
    import shutil
    from pathlib import Path

    import jax
    from affine_run import Replaying
    from jax.experimental import multihost_utils
    from test_stage_local import ADAM, BATCH, SEQ, VOCAB, decoder, trainer
    from token_support import token_rows

    from dew.checkpoints import Checkpoints
    from dew.data.dataset import Loader
    from dew.training import MeshSpec

    replicated = MeshSpec(replicas=2, stage=2)

    def shares() -> Loader:
        # Each process its share of a step's rows, as a pool over a replicas axis reads them.
        def batch_at(partition, step: int) -> dict:
            rows = token_rows(VOCAB, BATCH, SEQ + 1, seed=step)
            return {name: value[partition.index::partition.count] for name, value in rows.items()}
        return Loader(train=lambda partition: Replaying(functools.partial(batch_at, partition)), val=None,
                      records=None, batch=BATCH)

    def run(name: str, steps: int, resume: str):
        kept = Checkpoints(str(Path(run_dir) / name), local_directory=str(Path(local_dir) / name),
                           local_every=1)
        staged = trainer(decoder(layer_scalar="frozen"), ADAM, replicated, len(paired), checkpoints=kept)
        staged.device_mesh = replicated.build(paired)
        return staged.fit(shares(), steps=steps, checkpoint_every=2, log_every=1, resume=resume,
                          checkpoint_final=False)

    def own(state) -> list:
        # This process's shards of the weights and the optimizer's state, as the step left them.
        return [np.asarray(shard.data) for leaf in jax.tree.leaves((state.variables, state.opt_state))
                for shard in leaf.addressable_shards]

    first = int(run("lost", 1, "never").step)
    if jax.process_index() == 1:
        shutil.rmtree(Path(local_dir) / "lost" / "process1")
    multihost_utils.sync_global_devices("local copy lost")
    resumed = run("lost", 2, "require")
    # The run no copy of which was lost, two steps of the same rows from the same start: the recovered
    # run's state equal to it, its weights, its optimizer's state and the rows its data read on to.
    whole = run("whole", 2, "never")
    alike = all(np.array_equal(left, right) for left, right in zip(own(resumed), own(whole), strict=True))
    return [first, int(resumed.step), Checkpoints(str(Path(run_dir) / "lost")).latest, alike]


def _handled(mesh, directory) -> tuple[dict, bool]:
    """A scalar on one stage's devices and a vector on the other's, written by Dew's handler on the
    persistent tier and read back: each process's view of what it holds of them, which a process outside
    a stage holds nothing of; and whether a pmap's output, on each process's own devices under one name,
    is refused (row 10780)."""
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import _handler
    from dew.checkpoints.submesh import save_args
    from dew.training.stages import stage_mesh

    placed = {"scalar": NamedSharding(stage_mesh(mesh, 1), P()),
              "vector": NamedSharding(stage_mesh(mesh, 0), P())}
    values = {"scalar": np.float32(3.5), "vector": np.arange(4, dtype=np.float32)}
    arrays = {name: jax.make_array_from_callback(
        np.shape(values[name]), placed[name], lambda index, name=name: np.asarray(values[name])[index],
        dtype=np.float32) for name in values}
    with ocp.Checkpointer(_handler()) as checkpointer:
        # Saved as a pipeline's checkpoint saves its rows (`StageLocal.saved`, `HeldApart`).
        checkpointer.save(f"{directory}/handled", args=ocp.args.PyTreeSave(arrays, save_args=save_args(
            arrays, held_apart=True)))
        restored = checkpointer.restore(f"{directory}/handled", restore_args={
            "scalar": ocp.ArrayRestoreArgs(sharding=placed["scalar"], dtype=np.float32, global_shape=()),
            "vector": ocp.ArrayRestoreArgs(sharding=placed["vector"])})
    held = {name: [np.asarray(shard.data).tolist() for shard in restored[name].addressable_shards][:1]
            for name in restored}
    # The same checkpoint read by Orbax alone, as unmodified Orbax reads one (row 15462): the sharding record
    # it holds of each array, and its values restored whole on every device of the pool, which each process
    # addresses its own of.
    from etils import epath

    stock = ocp.PyTreeCheckpointHandler()
    recorded = stock.metadata(epath.Path(f"{directory}/handled"))
    everywhere = NamedSharding(jax.sharding.Mesh(np.asarray(jax.devices()), ("all",)), P())
    with ocp.Checkpointer(stock) as checkpointer:
        read = checkpointer.restore(f"{directory}/handled", args=ocp.args.PyTreeRestore(restore_args={
            name: ocp.ArrayRestoreArgs(sharding=everywhere, global_shape=np.shape(values[name]),
                                       dtype=np.float32) for name in values}))
    stocked = {name: {"sharding": type(recorded[name].sharding).__name__,
                      "value": np.asarray(read[name].addressable_shards[0].data).tolist()} for name in values}
    # Keep the program identical on every rank, including the cache vote for its compilation.
    local = jax.pmap(lambda x, factor: x * factor, in_axes=(0, None))(
        np.ones((jax.local_device_count(), 2)), jax.process_index() + 1)
    try:
        with ocp.Checkpointer(_handler()) as checkpointer:
            checkpointer.save(f"{directory}/pmapped", {"local": local})
        refused = False
    except ValueError:
        refused = True
    return {name: {"shape": list(restored[name].shape), "held": held[name], "stock": stocked[name]}
            for name in held}, refused


def _stray(mesh, directory) -> bool:
    """Whether a value each process puts on its own stage's devices under one name, after a pipeline's
    checkpoints wrote rows on those very devices, is refused: no checkpoint made it (row 10780)."""
    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.checkpoints import _handler
    from dew.training.stages import stage_mesh

    own = NamedSharding(stage_mesh(mesh, jax.process_index()), P())
    value = np.full((2,), jax.process_index(), np.float32)
    stray = jax.make_array_from_callback((2,), own, lambda index: value[index], dtype=np.float32)
    try:
        with ocp.Checkpointer(_handler()) as checkpointer:
            checkpointer.save(f"{directory}/stray", {"x": stray})
    except ValueError:
        return True
    return False


def mode_pending_local(args) -> dict:
    """An array split over a tensor axis and copied over a data axis, and a typed key placed alike, on a
    2 x 2 mesh each of whose processes holds one diagonal (process 0 one tensor index on the first data
    row, the other on the second), saved asynchronously by the local tier's own manager
    (`Checkpoints._open_local`: `SubmeshArrays` of no primary host and no replica id, each index a process
    holds once), its write held from landing: while it is held, how many arrays of the save's placement
    remain on this process's devices once the save has returned and the arrays it was handed are dropped;
    then, the write landed, whether each shard this process holds reads back as written, the key as its
    words (row 12132: the held write kept every array it was handed on the devices until it landed); and
    every directory signal the save contracted."""
    import asyncio
    import threading
    from unittest import mock

    import jax
    import numpy as np
    import orbax.checkpoint as ocp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from orbax.checkpoint._src.futures import future

    from dew.checkpoints import Checkpoints, submesh
    from dew.checkpoints.submesh import omitted_replicas

    own = [sorted((device for device in jax.devices() if device.process_index == rank), key=lambda d: d.id)
           for rank in range(2)]
    grid = np.asarray([[own[0][0], own[1][0]], [own[1][1], own[0][1]]], dtype=object)
    placed = NamedSharding(Mesh(grid, ("data", "tensor")), P(None, "tensor"))
    values = np.arange(8, dtype=np.float32).reshape(2, 4)
    # The write of the held slices, Dew's (`submesh._stored`), held until it is let land.
    reached, landing = threading.Event(), threading.Event()
    write = submesh._stored

    async def held(*arguments, **keywords):
        reached.set()
        await asyncio.to_thread(landing.wait)
        return await write(*arguments, **keywords)

    def ours() -> int:
        # The arrays of the save's placement on this process's devices, whoever holds them.
        return sum(1 for array in jax.live_arrays() if array.sharding == placed)

    # Every directory signal a save contracts: each process a pool of one, such a signal would share Orbax's
    # unprefixed key with the other's (`awaitable_signals_contract_1/step_directory_creation`), one's cleanup
    # deleting it under the other's wait (train 1666: a 5-minute DEADLINE_EXCEEDED). The local tier contracts
    # none, its directories made before a save returns.
    contracting = mock.patch.object(future.AwaitableSignalsContract, "add_to_awaitable_signals_contract",
                                    wraps=future.AwaitableSignalsContract.add_to_awaitable_signals_contract)
    # The local tier's own manager (`Checkpoints._open_local`), each process's directory its own.
    kept = Checkpoints(f"{args.local_dir}/run", local_directory=args.local_dir, local_every=1)
    manager = kept._open_local()
    submesh._stored = held
    try:
        contracted = contracting.start()
        # A key's words placed as the array, each process its own shards, typed by its implementation.
        source = jax.random.split(jax.random.key(7), 8)
        words = np.asarray(jax.random.key_data(source))
        words = words.reshape(2, 4, *words.shape[1:])
        tree = {"x": jax.make_array_from_callback(values.shape, placed, lambda index: values[index]),
                "key": jax.random.wrap_key_data(jax.make_array_from_callback(
                    words.shape, placed, lambda index: words[index]), impl=jax.random.key_impl(source))}
        indexed = [omitted_replicas(leaf) for leaf in tree.values()]
        before = ours()
        manager.save(1, args=ocp.args.PyTreeSave(tree))
        pending = reached.wait(timeout=120) and not landing.is_set()
        del tree
        remaining = ours()
        landing.set()
        manager.wait_until_finished()
    finally:
        submesh._stored = write
        contracting.stop()
    # The key read as the words it was written as (a step's key record types them, `dew.checkpoints._keyed`).
    restored = manager.restore(1, args=ocp.args.PyTreeRestore(restore_args={
        "x": ocp.ArrayRestoreArgs(sharding=placed, global_shape=values.shape, dtype=np.float32),
        "key": ocp.ArrayRestoreArgs(sharding=placed, global_shape=words.shape, dtype=words.dtype)}))
    return {"indexed": indexed, "pending": pending, "before": before, "remaining": remaining,
            "contracted": [str(call.args) for call in contracted.call_args_list],
            "held": all(np.array_equal(np.asarray(shard.data), values[shard.index])
                        for shard in restored["x"].addressable_shards),
            "key_held": all(np.array_equal(np.asarray(shard.data), words[shard.index])
                            for shard in restored["key"].addressable_shards)}


MODES = {"stage_save": mode_stage_save, "pending_local": mode_pending_local}


if __name__ == "__main__":
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--run-dir", help="the run's persistent checkpoints")
    parser.add_argument("--local-dir", help="every process's local checkpoint directory")
    serve_mode(MODES, parser.parse_args(sys.argv[1:]))
