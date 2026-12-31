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
            "went_on": _went_on(mesh.build(paired), args.one_device),
            "wide": _wide(mesh.build(paired), args.one_device),
            "lost": _lost(paired, args.run_dir, args.local_dir)}


def distilled(mesh, directory, steps: int):
    """A distillation of five layers, its frozen teacher its own, trained over `mesh` to `steps`, resuming the
    run `directory` holds: its state, and the teacher it was given. Two stages split four of the layers."""
    import jax
    import jax.numpy as jnp
    from flax import linen as nn
    from test_distillation import decoder, fixed, token_batch, trainer_of

    from dew.checkpoints import Checkpoints
    from dew.objectives import DistillationObjective
    from dew.objectives.lm import LMObjective

    model = decoder(num_layers=5, num_heads=2, num_kv_heads=2, head_dim=8)
    student, teacher = (nn.unbox(model.init(jax.random.key(seed), jnp.ones((1, 8), jnp.int32)))
                        for seed in (3, 4))
    given = jax.device_get(teacher["params"])
    objective = DistillationObjective(*(LMObjective(model, 8, ema_decay=None, variables=variables)
                                        for variables in (student, teacher)), alpha=0.25)
    trainer = trainer_of(objective, Checkpoints(str(directory)), mesh=mesh)
    return trainer.fit(fixed(token_batch(4, 32)), steps=steps, log_every=100), given


def wide_run(directory) -> np.ndarray:
    """A frozen bank of five layers of float64 scales, saved in a run at `directory` with x64 on; returned."""
    import jax
    import jax.numpy as jnp

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints

    bank = np.random.default_rng(0).normal(size=(5, 8))
    with jax.enable_x64(new_val=True), Checkpoints(str(directory)) as checkpoints:
        checkpoints.save(1, held_state({FROZEN: {"layers_0_4": {"scale": jnp.asarray(bank)}}}))
    return bank


def held_state(variables):
    """A run's state at its first step holding `variables`, no optimizer's beside them."""
    import jax
    import jax.numpy as jnp

    from dew.state import TrainState

    one = jnp.asarray(1, jnp.int32)
    return TrainState(step=one, microstep=one, updates=one, opt_state=(), ema=None, scale=None,
                      window_size=one, key=jax.random.key(0),
                      variables={"params": {"head": jnp.zeros(2)}, **variables})


def _wide(mesh, directory) -> list:
    """That bank (`wide_run`, beside `directory`) restored with x64 off onto two stages, four of its layers
    split between them: of each layer, its dtype, how many of its shards this process holds, none of the
    other's own, and whether each is the stored row cast."""
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P

    from dew.batch import FROZEN
    from dew.checkpoints import Checkpoints
    from dew.training.stages import stage_mesh

    bank = np.random.default_rng(0).normal(size=(5, 8)).astype(np.float32)
    asked = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=NamedSharding(
        mesh, P())), held_state({FROZEN: {}}))
    on = [mesh, *(stage_mesh(mesh, stage) for stage in (0, 0, 1, 1))]
    asked.variables[FROZEN].update({f"layers_{index}": {"scale": jax.ShapeDtypeStruct(
        (8,), jnp.float32, sharding=NamedSharding(where, P("fsdp")))} for index, where in enumerate(on)})
    restored, _ = Checkpoints(str(Path(directory).with_name("wide"))).restore(asked, 1)
    layers = [restored.variables[FROZEN][f"layers_{index}"]["scale"] for index in range(5)]
    return [[layer.dtype.name, len(layer.addressable_shards), all(
        np.array_equal(shard.data, row[shard.index]) for shard in layer.addressable_shards)]
        for layer, row in zip(layers, bank, strict=True)]


def _went_on(mesh, directory) -> list:
    """The step a pool ends on, resuming over its stages the run one device left at `directory`, its teacher
    stored banked; whether every layer of that teacher is as it was given wherever this process holds it."""
    import jax

    from dew.objectives.distillation import TEACHER

    state, given = distilled(mesh, directory, 2)
    whole = state.form.stored(state).variables[TEACHER]["params"]
    return [int(state.step), jax.tree.structure(dict(whole)) == jax.tree.structure(given) and all(
        np.array_equal(shard.data, want[shard.index])
        for leaf, want in zip(jax.tree.leaves(whole), jax.tree.leaves(given), strict=True)
        for shard in leaf.addressable_shards)]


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

    # The namespace of every directory signal a save contracts: each process a pool of one, one shared by
    # both would key each one's signal alike (`<namespace>_1/step_directory_creation`), one's cleanup
    # deleting it under the other's wait (a 5-minute DEADLINE_EXCEEDED). The local tier keys its
    # own by its rank's and its directory's prefix (`_local.prefix`).
    added, namespaces = future.AwaitableSignalsContract.add_to_awaitable_signals_contract, []

    def contract(signals) -> None:
        namespaces.append(future.current_signals_namespace())
        added(signals)

    contracting = mock.patch.object(future.AwaitableSignalsContract, "add_to_awaitable_signals_contract",
                                    side_effect=contract)
    # The local tier's own manager (`Checkpoints._open_local`), each process's directory its own.
    kept = Checkpoints(f"{args.local_dir}/run", local_directory=args.local_dir, local_every=1)
    manager = kept._open_local()
    submesh._stored = held
    try:
        contracting.start()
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
    # A second handle's local tier on this rank, over a directory of its own, saving the same step: the
    # namespace its signals go by.
    contracted, namespaces[:] = list(namespaces), []
    other = Checkpoints(f"{args.local_dir}-other/run", local_directory=f"{args.local_dir}-other",
                        local_every=1)
    beside = other._open_local()
    contracting.start()
    try:
        beside.save(1, args=ocp.args.PyTreeSave({"x": restored["x"]}))
        beside.wait_until_finished()
    finally:
        contracting.stop()
    return {"indexed": indexed, "pending": pending, "before": before, "remaining": remaining,
            "contracted": contracted, "beside": namespaces,
            "held": all(np.array_equal(np.asarray(shard.data), values[shard.index])
                        for shard in restored["x"].addressable_shards),
            "key_held": all(np.array_equal(np.asarray(shard.data), words[shard.index])
                            for shard in restored["key"].addressable_shards)}


MODES = {"stage_save": mode_stage_save, "pending_local": mode_pending_local}


if __name__ == "__main__":
    parser = worker_parser(MODES, __doc__)
    parser.add_argument("--run-dir", help="the run's persistent checkpoints")
    parser.add_argument("--local-dir", help="every process's local checkpoint directory")
    parser.add_argument("--one-device", help="a run one device left, which the pool goes on from")
    serve_mode(MODES, parser.parse_args(sys.argv[1:]))
