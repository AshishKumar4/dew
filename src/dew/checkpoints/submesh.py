"""Orbax's array handler for a pool whose arrays live on part of it: a pipeline stage's rows, each on its own
stage's devices (`dew.training.stages.StageLocal.saved`), which a stage of one process's devices holds
whole.

Orbax 0.12 refuses such an array as a `pmap`'s host-local one (`ArrayHandler.serialize`), takes its first
addressable shard where a process holds none, and makes it on restore without the dtype a process that holds
none of it must state. Here each array on a strict part of the pool (`apart`) is written by the processes
that hold its shards, its metadata by the first of them, the others writing nothing of it, and read back by
them, the others making it with no shard; every other array is Orbax's own. The files are Orbax's: each such
row its own array, read by any topology as the stages wrote it (docs/design/training.md, checkpoints). Only
an array a pipeline's checkpoint made, its `SaveArgs` a `HeldApart` (`save_args`, where the save holds
`dew.training.stages.StageLocal.saved`'s rows), is written so; any other array on part of the pool, a
`pmap`'s host-local output on each process's own devices under one name above all, is still refused as
Orbax refuses it, with no round between the processes (a local tier's saves are each process's own).

All through Orbax's and TensorStore's public APIs (row 15462). An array several processes hold is Orbax's
`ArrayHandler`'s, its first holder writing its metadata (`primary_host`). One a process of a pool holds
alone, which Orbax refuses, and a local tier's array Orbax would write part of (`omitted_replicas`) are
written here (`_stored`): their shards read to the host before the save returns (`hosted`), then each index
written once through TensorStore in the spec Orbax's own write gives an array (`get_json_tspec_write`), and
each placement into the step's sharding record as Orbax keeps it (`SHARDINGS`), so an unmodified Orbax reads
the step as its own."""

from __future__ import annotations

import asyncio
import base64
import dataclasses
from collections.abc import Sequence
from typing import TypeGuard

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import tensorstore as ts
from jax.experimental.layout import Format
from orbax.checkpoint import future

from dew._coordination import spans_part_of_pool

SHARDINGS = "_sharding"
"""The file of a step's directory Orbax 0.12 reads an array's placement from where a restore states none: one
JSON object, each array's sharding record (`ocp.metadata`'s, serialized) under its name in URL-safe base64.
Dew writes the records of the arrays it writes itself (`_recorded`) in that layout, which Orbax exports no
writer of."""


def apart(value) -> bool:
    """Whether `value` is an array whose devices are some processes' of a pool and not every one's, on any
    backend (a CPU-owned state's companion mesh spans every process, as its accelerator's does)."""
    return isinstance(value, jax.Array) and spans_part_of_pool(value.sharding.device_set)


@dataclasses.dataclass
class HeldApart(ocp.SaveArgs):
    """How a checkpoint holds an array a pipeline's checkpoint made on part of the pool (a stage's row,
    `dew.training.stages.StageLocal.saved`), which `SubmeshArrays` writes so; Orbax's `SaveArgs` else."""


def save_args(tree, held_apart: bool):
    """The `SaveArgs` of each leaf of `tree`: `HeldApart` for each array on part of the pool where the tree
    holds a pipeline's rows (`held_apart`, `StageLocal.apart`), Orbax's own for every other leaf (row 10832:
    the arrays named by their identity, process-wide, before)."""
    return jax.tree.map(lambda leaf: HeldApart() if held_apart and apart(leaf) else ocp.SaveArgs(), tree)


def _unique(index) -> tuple:
    """A shard's global index as a key: each of its slices' bounds."""
    return tuple((part.start, part.stop, part.step) for part in index)


def omitted_replicas(value) -> bool:
    """Whether Orbax's local tier would leave out a shard of `value` this process holds: it writes the
    shards of its first addressable shard's replica id alone (its replica id None), and this process holds
    a global index on another replica id only (a stage or mesh spanning several ranks; a data-by-tensor
    layout with one rank on its diagonal, row 10813)."""
    shards = value.addressable_shards if isinstance(value, jax.Array) else []
    if not shards:
        return False
    first = shards[0].replica_id
    return ({_unique(shard.index) for shard in shards}
            != {_unique(shard.index) for shard in shards if shard.replica_id == first})


@dataclasses.dataclass(frozen=True)
class Hosted:
    """An array as a process writes it itself (`_stored`): its global shape, its shards' shape and its
    dtype, and each global index it writes with that shard's data on the host; none where the process
    writes the array's metadata alone."""

    shape: tuple[int, ...]
    shard_shape: tuple[int, ...]
    dtype: np.dtype
    slices: tuple[tuple[tuple[slice, ...], np.ndarray], ...]


def hosted(value: jax.Array) -> Hosted:
    """Each global index of `value` this process holds, once, whatever replica holds it, read to the host
    (`jax.device_get`, an explicit transfer); none where it holds none."""
    first: dict[tuple, jax.Shard] = {}
    for shard in value.addressable_shards:
        first.setdefault(_unique(shard.index), shard)
    pieces = jax.device_get([shard.data for shard in first.values()])
    return Hosted(value.shape, value.sharding.shard_shape(value.shape), value.dtype,
                  tuple((shard.index, piece) for shard, piece in zip(first.values(), pieces, strict=True)))


def _owner(sharding: jax.sharding.Sharding) -> int:
    """The process that writes the metadata of an array placed by `sharding`: the first that holds it."""
    return min(device.process_index for device in sharding.device_set)


def _sharding_record(sharding: jax.sharding.Sharding) -> str | None:
    """`sharding` as Orbax's sharding record holds it (`SHARDINGS`); none for a kind Orbax records none of."""
    if isinstance(sharding, jax.sharding.NamedSharding):
        return ocp.metadata.NamedShardingMetadata.from_jax_sharding(sharding).to_serialized_string()
    if isinstance(sharding, jax.sharding.SingleDeviceSharding):
        return ocp.metadata.SingleDeviceShardingMetadata.from_jax_sharding(sharding).to_serialized_string()
    return None


async def _recorded(records: Sequence[tuple[ocp.type_handlers.ParamInfo, str]]) -> None:
    """Each array's sharding record written under its name into its step's `SHARDINGS`, together: the file's
    store the one Orbax gives a file of that name in the step's directory (`get_json_tspec_read`)."""
    transaction = ts.Transaction()
    for param, record in records:
        await param.await_path_creation()
        pointer = "/" + base64.urlsafe_b64encode(param.name.encode()).decode()
        spec = {"driver": "json", "json_pointer": pointer,
                "kvstore": ocp.type_handlers.get_json_tspec_read(param.replace(name=SHARDINGS),
                                                                 use_ocdbt=False)["kvstore"]}
        store = await ts.open(spec, open=True, context=param.ts_context)
        await store.with_transaction(transaction).write(record)
    await transaction.commit_async()


async def _stored(arrays: Sequence[Hosted], infos: Sequence[ocp.type_handlers.ParamInfo],
                  args: Sequence[ocp.SaveArgs]) -> None:
    """Each of `arrays` written as Orbax writes an array, in the spec Orbax 0.12.9 on builds its own write's
    from the array's `SaveArgs` (`get_json_tspec_write`: its storage dtype and cast, its chunking, a chunk
    equal to the fill value stored, not elided): its metadata created by this process and each index it
    holds written once; an OCDBT step's arrays together, into this process's own store of it, as Orbax's
    are."""
    ocdbt = bool(infos[0].is_ocdbt_checkpoint)
    transaction = ts.Transaction(atomic=True) if ocdbt else None

    async def written(array: Hosted, param: ocp.type_handlers.ParamInfo, arg: ocp.SaveArgs) -> None:
        await param.await_path_creation()
        spec = ocp.type_handlers.get_json_tspec_write(
            param, use_ocdbt=ocdbt, global_shape=array.shape, local_shape=array.shard_shape,
            dtype=array.dtype, process_index=jax.process_index() if ocdbt else None, arg=arg)
        store = await ts.open(spec, create=True, open=True, context=param.ts_context, transaction=transaction)
        await asyncio.gather(*(store[index].write(piece, can_reference_source_data_indefinitely=True)
                               for index, piece in array.slices))

    await asyncio.gather(*(written(*each) for each in zip(arrays, infos, args, strict=True)))
    if transaction is not None:
        await transaction.commit_async()


def _placed(arg) -> TypeGuard[ocp.ArrayRestoreArgs]:
    """Whether `arg` restores an array placed by a sharding alone, which this handler resolves: a
    layout-bearing one (`Format`) is Orbax's own read's, its layout and sharding together."""
    return isinstance(arg, ocp.ArrayRestoreArgs) and not isinstance(arg.sharding, Format)


def _placement(arg: ocp.ArrayRestoreArgs) -> jax.sharding.Sharding | None:
    """Where a restore states an array is placed (`_placed`), as Orbax resolves it: its mesh and axes, else
    its sharding; none where it states neither."""
    if arg.mesh is not None and arg.mesh_axes is not None:
        return jax.sharding.NamedSharding(arg.mesh, arg.mesh_axes)
    if isinstance(arg.sharding, ocp.metadata.ShardingMetadata):
        return arg.sharding.to_jax_sharding()
    return arg.sharding if isinstance(arg.sharding, jax.sharding.Sharding) else None


class SubmeshArrays(ocp.type_handlers.ArrayHandler):
    """Orbax's `ArrayHandler`, which also writes and reads an array on a strict part of the pool (module
    docstring): the processes that hold it write its shards and the first of them its metadata, and read it
    back, and a process that holds none of it makes it with no shard."""

    def __init__(self, *, primary_host: int | None = 0, replica_id: int | None = 0,
                 use_replica_parallel: bool | None = None,
                 min_slice_bytes_for_replica_parallel: int | None = None):
        # The options Dew's handlers set, at Orbax's defaults: an array several processes hold is written by
        # Orbax's handler of the same options, its first holder its writer (`serialize`).
        super().__init__(primary_host=primary_host, replica_id=replica_id,
                         use_replica_parallel=use_replica_parallel,
                         min_slice_bytes_for_replica_parallel=min_slice_bytes_for_replica_parallel)
        self._primary = primary_host
        self._replica = replica_id
        self._parallel = use_replica_parallel
        self._min_slice = min_slice_bytes_for_replica_parallel

    async def serialize(self, values, infos, args=None):
        args = list(args or [ocp.SaveArgs()] * len(values))
        primary = self._primary
        local = primary is None and self._replica is None
        whole: list[int] = []
        alone: list[int] = []
        shared: dict[int | None, list[int]] = {}
        for index, value in enumerate(values):
            held_apart = (apart(value) and isinstance(value.sharding, jax.sharding.NamedSharding)
                          and isinstance(args[index], HeldApart))
            if local and (held_apart or not apart(value)) and omitted_replicas(value):
                # A local tier's array whose held shards Orbax's own write would leave some of, each index
                # written once by this process (`hosted`), whatever replica holds it.
                alone.append(index)
            elif not held_apart:
                # Orbax's own: any other array on part of the pool, Orbax's own refusal (module docstring).
                whole.append(index)
            elif jnp.issubdtype(value.dtype, jax.dtypes.prng_key):
                raise ValueError("a PRNG key on part of the pool is not written: place it on every process")
            elif value.addressable_shards and not value.is_fully_addressable:
                # Several processes' (a local tier's every process its own, into its own directory).
                shared.setdefault(None if local else _owner(value.sharding), []).append(index)
            elif value.addressable_shards or local:
                # This process's alone, which Orbax refuses in a pool; or, on a local tier, none of its, whose
                # metadata it writes alone so its step reads whole from its own directory, as Orbax's does.
                alone.append(index)

        def picked(indices: list[int]) -> tuple[list, list, list]:
            return ([values[index] for index in indices], [infos[index] for index in indices],
                    [args[index] for index in indices])

        futures = list(await super().serialize(*picked(whole))) if whole else []
        for owner, members in shared.items():
            # Its sharding record written with the others' (`_recorded`), by the writer of the step's records.
            orbax = ocp.type_handlers.ArrayHandler(
                primary_host=owner, replica_id=self._replica, use_replica_parallel=self._parallel,
                min_slice_bytes_for_replica_parallel=self._min_slice, enable_write_sharding_file=False)
            futures.extend(await orbax.serialize(*picked(members)))
        # A key as Orbax writes one: its words (a restore types them, `dew.checkpoints._keyed`). The commit
        # owns what it writes alone, read here: none of the arrays themselves, so a save's own copies of them
        # (`dew.checkpoints.Checkpoints.save`'s staged rows) leave the devices as the save returns, not as its
        # write lands (row 12132).
        physical = {index: jax.random.key_data(values[index])
                    if jnp.issubdtype(values[index].dtype, jax.dtypes.prng_key) else values[index]
                    for index in alone}
        # Each array not Orbax's own recorded by the writer of the step's records (every process on a local
        # tier), a row it holds none of too.
        recording = primary in (None, jax.process_index())
        own = set(whole)
        records = [(infos[index], record) for index in range(len(values)) if recording and index not in own
                   and (record := _sharding_record(physical.get(index, values[index]).sharding)) is not None]
        if records:
            futures.append(future.CommitFutureAwaitingContractedSignals(
                _recorded(records), name="serialize_submesh_shardings"))
        if alone:
            futures.append(future.CommitFutureAwaitingContractedSignals(
                _stored([hosted(physical[index]) for index in alone], [infos[index] for index in alone],
                        [args[index] for index in alone]),
                name="serialize_submesh_arrays"))
        return futures

    async def deserialize(self, infos, args=None):
        # Orbax's own read where every array is placed where this process holds part of it.
        if args is None or not infos or all(
                not isinstance(arg, ocp.ArrayRestoreArgs) or (isinstance(arg.sharding, jax.sharding.Sharding)
                                                              and arg.sharding.addressable_devices)
                for arg in args):
            return await super().deserialize(infos, args)
        # Each array's placement as the restore states it, else as the step's sharding record does, so a row
        # another stage holds is known before Orbax reads it; and the shape and dtype of one this process
        # holds none of as the restore states them, else as the step's files do (a local tier's process wrote
        # none of an array it held none of): Orbax's metadata of the step, read where either is unstated.
        stated = [_placement(arg) if _placed(arg) else None for arg in args]
        unread = [index for index, (arg, placed) in enumerate(zip(args, stated, strict=True))
                  if _placed(arg) and (placed is None or (
                      not placed.addressable_devices and (arg.global_shape is None or arg.dtype is None)))]
        read = dict(zip(unread, await self.metadata([infos[index] for index in unread]) if unread else [],
                        strict=True))
        placed_args = list(args)
        # Each array placed where this process holds none of it, with its placement.
        unheld: dict[int, tuple[ocp.ArrayRestoreArgs, jax.sharding.Sharding]] = {}
        for index, arg in enumerate(args):
            placed = stated[index]
            recorded = read[index].sharding if index in read else None
            if placed is None and recorded is not None:
                placed = recorded.to_jax_sharding()
            if _placed(arg) and isinstance(placed, jax.sharding.Sharding):
                placed_args[index] = dataclasses.replace(arg, sharding=placed, mesh=None, mesh_axes=None)
                if not placed.addressable_devices:
                    unheld[index] = (arg, placed)
        held = [index for index in range(len(args)) if index not in unheld]
        restored: list = [None] * len(infos)
        if held:
            for index, value in zip(held, await super().deserialize([infos[index] for index in held],
                                                                     [placed_args[index] for index in held]),
                                    strict=True):
                restored[index] = value
        for index, (arg, placed) in unheld.items():
            shape = read[index].shape if arg.global_shape is None else arg.global_shape
            dtype = read[index].dtype if arg.dtype is None else arg.dtype
            restored[index] = jax.make_array_from_single_device_arrays(tuple(shape), placed, [], dtype=dtype)
        return restored
