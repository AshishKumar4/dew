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
import json
import logging
import math
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, TypeGuard

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
import tensorstore as ts
from jax.experimental.layout import Format
from jax.sharding import make_single_device_sharding
from orbax.checkpoint import future

from dew._coordination import from_every_process, pool_size, spans_part_of_pool
from dew.checkpoints._bank_rows import BankRows, ReadRows, RowGroup, RowsRestore, viewed
from dew.checkpoints._planes import (
    PLANES_MANIFEST,
    OpenedPlanes,
    PlaneCodec,
    PlaneWriteEntry,
    _reserved_bytes,
    decide_compress_device,
    dtype_from_name,
    eligible_plane_array,
    host_values,
    manifest_key,
    on_host_memory,
    open_validated_plane_stores,
    place_plane_slice,
    plane_names_for,
    plane_store_prefix,
    read_json_manifest,
    read_plane_slice,
    write_plane_arrays,
    write_planes_manifest,
)
from dew.distributed.regions import bounds

if TYPE_CHECKING:
    from jaxlib._jax import Device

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


def hosted(value: jax.Array, *, replica_id: int | None = None) -> Hosted:
    """Each global index of `value` this process holds (filtered to `replica_id` when given), once, read
    to the host (`jax.device_get`, an explicit transfer); none where it holds none."""
    first: dict[tuple, jax.Shard] = {}
    for shard in value.addressable_shards:
        if replica_id is not None and shard.replica_id != replica_id:
            continue
        first.setdefault(_unique(shard.index), shard)
    pieces = jax.device_get([shard.data for shard in first.values()]) if first else []
    return Hosted(value.shape, value.sharding.shard_shape(value.shape), value.dtype,
                  tuple((shard.index, piece) for shard, piece in zip(first.values(), pieces, strict=True)))


def _owner(sharding: jax.sharding.Sharding) -> int:
    """The process that writes the metadata of an array placed by `sharding`: the first that holds it."""
    return min(device.process_index for device in sharding.device_set)


def _sharding_record(sharding: jax.sharding.Sharding) -> str | None:
    """`sharding` as Orbax's sharding record holds it (`SHARDINGS`); none for a kind Orbax records none of."""
    if isinstance(sharding, jax.sharding.NamedSharding):
        return ocp.metadata.NamedShardingMetadata.from_jax_sharding(sharding).to_serialized_string()
    if jax.sharding.is_single_device_sharding(sharding):
        [device] = sharding.device_set
        return ocp.metadata.SingleDeviceShardingMetadata(device_str=str(device)).to_serialized_string()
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


_log = logging.getLogger(__name__)


def _parse_sharding_metadata(raw: str | Mapping[str, object]) -> ocp.metadata.ShardingMetadata | None:
    """Deserialize an entry of Orbax's `_sharding` JSON file back into its `ShardingMetadata`."""
    from orbax.checkpoint._src.metadata import sharding as ocp_sharding

    text = raw if isinstance(raw, str) else json.dumps(raw)
    try:
        return ocp_sharding.from_serialized_string(text)
    except (ValueError, KeyError, TypeError) as err:
        _log.warning("ignoring unreadable sharding metadata: %s", str(err))
        return None


def _split_manifest_indices(params: Sequence[ocp.type_handlers.ParamInfo],
                            manifest: Mapping[str, object]) -> tuple[list[int], list[int]]:
    """Partition `params` indices into standard Orbax arrays and `PlaneCodec` manifest entries."""
    std_slots = [i for i, param in enumerate(params) if manifest_key(param.name) not in manifest]
    plane_slots = [i for i, param in enumerate(params) if manifest_key(param.name) in manifest]
    return std_slots, plane_slots


async def _plane_metadata(infos, base_metadata, *, with_sharding: bool):
    """Shared metadata reader for `SubmeshArrays` and `PlaneNumpyArrays`, combining standard Zarr
    metadata with `PLANES_MANIFEST` dtype and optional `_sharding` entries: a plane-coded array's read off
    its planes opened and validated once (`open_validated_plane_stores`), its chunks its exponent plane's,
    as Orbax states a stored array's (row 19692: the exponent plane was opened again for them)."""
    from orbax.checkpoint._src.metadata import value as value_metadata

    if not infos:
        return []
    manifest = await read_json_manifest(infos[0], PLANES_MANIFEST, validate_planes=True)
    if not manifest:
        return await base_metadata(infos)
    std_slots, plane_slots = _split_manifest_indices(infos, manifest)
    out: list = [None] * len(infos)
    if std_slots:
        for i, meta in zip(std_slots, await base_metadata([infos[i] for i in std_slots]), strict=True):
            out[i] = meta
    if plane_slots:
        plane_descs: list[Mapping[str, object]] = []
        for i in plane_slots:
            desc = manifest[manifest_key(infos[i].name)]
            assert isinstance(desc, Mapping)
            plane_descs.append(desc)
        validated_coro = asyncio.gather(*(
            open_validated_plane_stores(infos[i], desc)
            for i, desc in zip(plane_slots, plane_descs, strict=True)))
        if with_sharding:
            validated, sharding_map = await asyncio.gather(validated_coro,
                                                           read_json_manifest(infos[0], SHARDINGS))
        else:
            validated, sharding_map = await validated_coro, {}
        for i, (domain_shape, dtype, _, stores) in zip(plane_slots, validated, strict=True):
            raw_sharding = sharding_map.get(manifest_key(infos[i].name))
            sharding = (_parse_sharding_metadata(raw_sharding)
                        if isinstance(raw_sharding, str | Mapping) else None)
            out[i] = value_metadata.ArrayMetadata(
                name=infos[i].name, directory=infos[i].parent_dir, shape=domain_shape, sharding=sharding,
                dtype=dtype, storage=value_metadata.StorageMetadata(
                    chunk_shape=stores["exp"].chunk_layout.read_chunk_template.shape))
    return out


def _plane_target_dtype(desc: Mapping[str, object], arg) -> tuple[np.dtype, np.dtype]:
    """Stored and target dtypes for a plane-encoded array restore."""
    stored_dtype = dtype_from_name(str(desc["dtype"]))
    want_dtype = arg.dtype if isinstance(arg, ocp.RestoreArgs) else None
    target_dtype = np.dtype(want_dtype) if want_dtype is not None else stored_dtype
    return stored_dtype, target_dtype


async def _by_shard(shape: tuple[int, ...], placed: jax.sharding.Sharding, dtype: np.dtype,
                    place: Callable[[tuple[slice, ...], Sequence[Device]],
                                    Awaitable[Mapping[Device, jax.Array]]]) -> jax.Array:
    """The array of `shape` that `placed` lays, each distinct shard of it this process holds read once and put
    on the devices that hold it by `place(index, devices)`; made with no shard where it holds none."""
    indices = {device: index for device, index in placed.addressable_devices_indices_map(shape).items()
               if index is not None}
    holders: dict[tuple, list[Device]] = {}
    for device, index in indices.items():
        holders.setdefault(_unique(index), []).append(device)
    laid = await asyncio.gather(*(place(indices[devices[0]], devices) for devices in holders.values()))
    shards = {device: shard for each in laid for device, shard in each.items()}
    return jax.make_array_from_single_device_arrays(
        shape, placed, [shards[device] for device in indices], dtype=dtype)


async def _deserialize_with_planes(
    infos, args, standard_deserialize: Callable, restore_plane: Callable,
) -> list:
    """Shared manifest dispatch, leaf partitioning, and result stitching for `SubmeshArrays` and
    `PlaneNumpyArrays` (varying only placement in `restore_plane`)."""
    if not infos:
        return []
    manifest = await read_json_manifest(infos[0], PLANES_MANIFEST, validate_planes=True)
    if not manifest:
        return await standard_deserialize(infos, args)
    std_slots, plane_slots = _split_manifest_indices(infos, manifest)
    restored: list = [None] * len(infos)
    if std_slots:
        std_args = None if args is None else [args[i] for i in std_slots]
        for i, value in zip(std_slots, await standard_deserialize(
                [infos[i] for i in std_slots], std_args), strict=True):
            restored[i] = value
    if plane_slots:
        values = await restore_plane(plane_slots, manifest)
        for i, value in zip(plane_slots, values, strict=True):
            restored[i] = value
    return restored


def _unique_shards(value: jax.Array, *, replica_id: int | None
                   ) -> tuple[tuple[tuple[slice, ...], jax.Array], ...]:
    """Unique local `(global_index, shard_data)` pairs this process owns under `replica_id`."""
    first: dict[tuple, tuple[tuple[slice, ...], jax.Array]] = {}
    for shard in value.addressable_shards:
        if replica_id is not None and shard.replica_id != replica_id:
            continue
        first.setdefault(_unique(shard.index), (shard.index, shard.data))
    return tuple(first.values())


class _HasProcessIndex(Protocol):
    @property
    def process_index(self) -> int: ...

    @property
    def id(self) -> int: ...


def _replica_plane_shards(
    value: jax.Array, *, replica_id: int | None, parallel: bool, min_slice: int,
    host_of: Callable[[_HasProcessIndex], int] = lambda dev: dev.process_index,
) -> tuple[tuple[tuple[tuple[slice, ...], jax.Array | np.ndarray], ...], tuple[int, ...]]:
    """Plan this process's `(global_index, shard_slice)` fragments and Zarr chunk shape.

    When `parallel` holds and multiple processes hold replicas of shards at or above `min_slice`, splits
    each replicated shard into disjoint Zarr-chunk-aligned fragments across replica hosts deterministically
    via `devices_indices_map`, matching Orbax's multi-host replica parallelism without chunk races."""
    shape = tuple(value.shape)
    shard_shape = tuple(value.sharding.shard_shape(shape))
    if not parallel or replica_id is None or pool_size() <= 1 or not shape:
        return _unique_shards(value, replica_id=replica_id), shard_shape
    itemsize = int(value.dtype.itemsize)
    slice_bytes = math.prod(shard_shape) * itemsize
    if slice_bytes < max(1, min_slice):
        return _unique_shards(value, replica_id=replica_id), shard_shape
    global_map = value.sharding.devices_indices_map(shape)
    hosts_by_slice: dict[tuple, list[int]] = {}
    slice_by_key: dict[tuple, tuple[slice, ...]] = {}
    for dev, g_idx in global_map.items():
        if g_idx is None:
            continue
        skey = _unique(g_idx)
        slice_by_key.setdefault(skey, g_idx)
        hosts = hosts_by_slice.setdefault(skey, [])
        pid = host_of(dev)
        if pid not in hosts:
            hosts.append(pid)
    if not hosts_by_slice:
        return _unique_shards(value, replica_id=replica_id), shard_shape
    for hosts in hosts_by_slice.values():
        hosts.sort()
    replicas = min(len(hosts) for hosts in hosts_by_slice.values())
    max_splits = min(replicas, max(1, slice_bytes // max(1, min_slice)))
    if max_splits < 2:
        return _unique_shards(value, replica_id=replica_id), shard_shape
    split_axis = -1
    splits = 1
    chunk_dim = 0
    for axis, dim in enumerate(shard_shape):
        if dim < 2:
            continue
        if dim == shape[axis]:
            # Unsharded axis (`g_start == 0`): ceil-div chunks are exact disjoint Zarr chunks.
            cand = min(max_splits, dim)
            if cand > splits:
                split_axis, splits, chunk_dim = axis, cand, math.ceil(dim / cand)
        else:
            for cand in range(min(max_splits, dim), splits, -1):
                if dim % cand == 0:
                    split_axis, splits, chunk_dim = axis, cand, dim // cand
                    break
    if splits < 2 or split_axis < 0:
        return _unique_shards(value, replica_id=replica_id), shard_shape
    chunk_shape = tuple(chunk_dim if ax == split_axis else dim for ax, dim in enumerate(shard_shape))
    me = jax.process_index()
    local_by_key: dict[tuple, jax.Array] = {}
    for shard in value.addressable_shards:
        local_by_key.setdefault(_unique(shard.index), shard.data)
    out: list[tuple[tuple[slice, ...], jax.Array | np.ndarray]] = []
    for skey, g_idx in slice_by_key.items():
        hosts = hosts_by_slice[skey][:splits]
        if me not in hosts or skey not in local_by_key:
            continue
        pos = hosts.index(me)
        lo = pos * chunk_dim
        hi = min(shard_shape[split_axis], (pos + 1) * chunk_dim)
        if lo >= hi:
            continue
        g_start = g_idx[split_axis].indices(shape[split_axis])[0]
        sub_g = tuple(slice(g_start + lo, g_start + hi) if ax == split_axis else s
                      for ax, s in enumerate(g_idx))
        sub_l = tuple(slice(lo, hi) if ax == split_axis else slice(None) for ax in range(len(shape)))
        # A shard in host memory gives its part on the host, where it lies (`host_values`).
        local = local_by_key[skey]
        out.append((sub_g, host_values(local, sub_l) if on_host_memory(local) else local[sub_l]))
    return tuple(out), chunk_shape


class SubmeshArrays(ocp.type_handlers.ArrayHandler):
    """Orbax's `ArrayHandler`, which also writes and reads an array on a strict part of the pool (module
    docstring) and large float tensors under `PlaneCodec`: the processes that hold it write its shards and
    the first of them its metadata, and read it back, and a process that holds none of it makes it with no
    shard."""

    def __init__(self, *, primary_host: int | None = 0, replica_id: int | None = 0,
                 use_replica_parallel: bool | None = None,
                 min_slice_bytes_for_replica_parallel: int | None = None,
                 plane_codec: PlaneCodec | None = None,
                 concurrent_bytes: int | None = None):
        # The options Dew's handlers set, at Orbax's defaults: an array several processes hold is written by
        # Orbax's handler of the same options, its first holder its writer (`serialize`).
        super().__init__(primary_host=primary_host, replica_id=replica_id,
                         use_replica_parallel=use_replica_parallel,
                         min_slice_bytes_for_replica_parallel=min_slice_bytes_for_replica_parallel)
        self._primary = primary_host
        self._replica = replica_id
        self._parallel = use_replica_parallel
        self._min_slice = min_slice_bytes_for_replica_parallel
        self._plane_codec = plane_codec
        self._concurrent_bytes = concurrent_bytes

    async def serialize(self, values, infos, args=None):
        args = list(args or [ocp.SaveArgs()] * len(values))
        primary = self._primary
        local = primary is None and self._replica is None
        whole: list[int] = []
        alone: list[int] = []
        planed: list[int] = []
        held_apart_indices: set[int] = set()
        shared: dict[int | None, list[int]] = {}
        for index, value in enumerate(values):
            held_apart = (apart(value) and isinstance(value.sharding, jax.sharding.NamedSharding)
                          and isinstance(args[index], HeldApart))
            if held_apart:
                held_apart_indices.add(index)
            if (self._plane_codec is not None and eligible_plane_array(value, self._plane_codec)
                    and args[index].dtype is None and (held_apart or not apart(value))):
                planed.append(index)
            elif local and (held_apart or not apart(value)) and omitted_replicas(value):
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

        recording = primary in (None, jax.process_index())
        futures: list = []
        if planed:
            stock_indices = [*whole, *(i for m in shared.values() for i in m), *alone]
            stock_bytes = sum(
                int(shard.data.size) * int(shard.data.dtype.itemsize)
                for index in stock_indices for shard in values[index].addressable_shards
            )
            futures.extend(await self._serialize_planes(
                values, infos, args, planed, held_apart_indices,
                primary=primary, local=local, recording=recording, stock_bytes=stock_bytes))
        if whole:
            futures.extend(await super().serialize(*picked(whole)))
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

    async def _serialize_planes(
        self, values, infos, args, planed: list[int], held_apart_indices: set[int], *,
        primary: int | None, local: bool, recording: bool, stock_bytes: int = 0,
    ) -> list:
        """Stage plane-encoded arrays on this `serialize` loop before `super().serialize` so all
        `ParamInfo.byte_limiter` reservations stay on one loop and all D2H copies finish before return."""
        codec = self._plane_codec
        assert codec is not None
        me = jax.process_index()
        rep_id = None if local else self._replica
        meta_writers = {index: (local or (_owner(values[index].sharding) == me
                                          if index in held_apart_indices else primary == me))
                        for index in planed}
        local_maps = {infos[index].name: decide_compress_device(values[index], codec, replica_id=rep_id)
                      for index in planed if meta_writers[index]}
        if not local and pool_size() > 1:
            agreed_maps = {name: cmap for rank_map in from_every_process(local_maps)
                           for name, cmap in rank_map.items()}
        else:
            agreed_maps = local_maps
        parallel = self._parallel is not False and not local
        min_slice = 0 if self._min_slice is None else int(self._min_slice)
        plane_entries = []
        for index in planed:
            shards, chunk_shape = _replica_plane_shards(
                values[index], replica_id=rep_id,
                parallel=parallel and index not in held_apart_indices, min_slice=min_slice)
            plane_entries.append(PlaneWriteEntry(
                shards=shards,
                shape=tuple(values[index].shape),
                shard_shape=chunk_shape,
                dtype=np.dtype(values[index].dtype),
                param=infos[index],
                arg=args[index],
                compress_map=agreed_maps[infos[index].name],
                write_meta=meta_writers[index],
            ))
        futures: list = []
        plane_commit = await write_plane_arrays(
            plane_entries, codec, concurrent_bytes=self._concurrent_bytes, stock_bytes=stock_bytes)
        if plane_commit is not None:
            futures.append(future.CommitFutureAwaitingContractedSignals(
                plane_commit, name="serialize_plane_arrays"))
        if recording:
            manifest_entries = [
                (entry.param, {
                    "format": "zipnn_v1",
                    "prefix": plane_store_prefix(entry.param.name),
                    "dtype": entry.dtype.name,
                    "shape": list(entry.shape),
                    "chunks": list(entry.shard_shape),
                    "planes": list(plane_names_for(entry.dtype)),
                    "compressed": {k: bool(v) for k, v in entry.compress_map.items()},
                }) for entry in plane_entries
            ]
            futures.append(future.CommitFutureAwaitingContractedSignals(
                write_planes_manifest(manifest_entries), name="serialize_planes_manifest"))
        return futures

    async def metadata(self, infos):
        return await _plane_metadata(infos, super().metadata, with_sharding=True)

    async def _rows_read(self, param, bank: BankRows, dtype: np.dtype) -> ReadRows:
        """A bank stored as Orbax's own, read in `dtype` by the rows asked of it (`BankRows`): each device its
        part of those it holds."""
        stored = await ts.open(ocp.type_handlers.get_json_tspec_read(
            param, use_ocdbt=bool(param.is_ocdbt_checkpoint)), open=True, context=param.ts_context)

        async def read(group: RowGroup) -> jax.Array:
            store = stored if bank.shared else stored[list(group.rows)]
            shape, placed = bank.read_as(group)

            async def place(index: tuple[slice, ...], devices: Sequence[Device]
                            ) -> Mapping[Device, jax.Array]:
                # Its stored bytes and their cast, held until they land.
                sizes = [stop - start for start, stop in bounds(index, shape)]
                async with _reserved_bytes(param.byte_limiter, 2 * math.prod(sizes) * dtype.itemsize,
                                           self._concurrent_bytes):
                    values = np.asarray(await store[index].read()).astype(dtype, copy=False)
                    laid = {device: jax.device_put(values, make_single_device_sharding(
                        device, memory_kind=placed.memory_kind)) for device in devices}
                    await asyncio.to_thread(jax.block_until_ready, list(laid.values()))
                    return laid

            return await _by_shard(shape, placed, dtype, place)

        return ReadRows(bank, tuple(await asyncio.gather(*map(read, bank.groups))))

    async def _deserialize_standard(self, infos, args=None):
        if not infos:
            return []
        by_rows = {index: arg for index, arg in enumerate(args or ()) if isinstance(arg, RowsRestore)}
        if args is not None and by_rows:
            others = [index for index in range(len(args)) if index not in by_rows]
            read, rest = await asyncio.gather(
                asyncio.gather(*(self._rows_read(infos[index], arg.bank, np.dtype(arg.dtype))
                                 for index, arg in by_rows.items())),
                self._deserialize_standard([infos[index] for index in others],
                                           [args[index] for index in others]))
            values = dict(zip((*by_rows, *others), (*read, *rest), strict=True))
            return [values[index] for index in range(len(args))]
        # Orbax's own read where every array is placed where this process holds part of it.
        if args is None or all(
                not isinstance(arg, ocp.ArrayRestoreArgs) or (isinstance(arg.sharding, jax.sharding.Sharding)
                                                              and arg.sharding.addressable_devices)
                for arg in args):
            return await super().deserialize(infos, args)
        stated = [_placement(arg) if _placed(arg) else None for arg in args]
        unread = [index for index, (arg, placed) in enumerate(zip(args, stated, strict=True))
                  if _placed(arg) and (placed is None or (
                      not placed.addressable_devices and (arg.global_shape is None or arg.dtype is None)))]
        read = dict(zip(unread, await self.metadata([infos[index] for index in unread]) if unread else [],
                        strict=True))
        placed_args = list(args)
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

    async def deserialize(self, infos, args=None):
        async def restore_planes(plane_slots: list[int], manifest: Mapping[str, object]) -> list:
            sharding_map = await read_json_manifest(infos[0], SHARDINGS)

            async def restore_one(index: int):
                param = infos[index]
                key = manifest_key(param.name)
                desc = manifest[key]
                assert isinstance(desc, Mapping)
                opened = await open_validated_plane_stores(param, desc)
                arg = None if args is None else args[index]
                _, target_dtype = _plane_target_dtype(desc, arg)

                async def laid(opened: OpenedPlanes, placed: jax.sharding.Sharding) -> jax.Array:
                    async def place(index: tuple[slice, ...], devices: Sequence[Device]
                                    ) -> Mapping[Device, jax.Array]:
                        return await place_plane_slice(
                            param, desc, index, devices, memory_kind=placed.memory_kind,
                            target_dtype=target_dtype, concurrent_bytes=self._concurrent_bytes,
                            opened=opened)

                    return await _by_shard(opened[0], placed, target_dtype, place)

                if isinstance(arg, RowsRestore):
                    bank = arg.bank
                    return ReadRows(bank, tuple(await asyncio.gather(*(
                        laid(opened if bank.shared else viewed(opened, group.rows), bank.read_as(group)[1])
                        for group in bank.groups))))
                if isinstance(arg, ocp.ArrayRestoreArgs) and arg.restore_type is np.ndarray:
                    [full] = await read_plane_slice(
                        param, desc, None, target_dtype=target_dtype,
                        concurrent_bytes=self._concurrent_bytes, opened=opened)
                    return full
                target_format = (arg.sharding if isinstance(arg, ocp.ArrayRestoreArgs)
                                 and isinstance(arg.sharding, Format) else None)
                placed = (target_format.sharding if target_format is not None
                          else _placement(arg) if _placed(arg) else None)
                if placed is None and isinstance(raw_sh := sharding_map.get(key), str | Mapping):
                    meta_sh = _parse_sharding_metadata(raw_sh)
                    placed = None if meta_sh is None else meta_sh.to_jax_sharding()
                if not isinstance(placed, jax.sharding.Sharding):
                    [full] = await read_plane_slice(
                        param, desc, None, target_dtype=target_dtype,
                        concurrent_bytes=self._concurrent_bytes, opened=opened)
                    return jnp.asarray(full)

                restored_array = await laid(opened, placed)
                return restored_array if target_format is None else jax.device_put(
                    restored_array, target_format)

            return list(await asyncio.gather(*(restore_one(i) for i in plane_slots)))

        return await _deserialize_with_planes(infos, args, self._deserialize_standard, restore_planes)


class PlaneNumpyArrays(ocp.type_handlers.NumpyHandler):
    """Orbax's `NumpyHandler` that also reads `PlaneCodec`-encoded arrays straight onto the host (`on_host`,
    `restore(None)`) without placing them on a JAX device."""

    def __init__(self, *, concurrent_bytes: int | None = None):
        super().__init__()
        self._concurrent_bytes = concurrent_bytes

    async def metadata(self, infos):
        return await _plane_metadata(infos, super().metadata, with_sharding=False)

    async def deserialize(self, infos, args=None):
        async def restore_planes(plane_slots: list[int], manifest: Mapping[str, object]) -> list:
            async def read_one(index: int) -> np.ndarray:
                param = infos[index]
                desc = manifest[manifest_key(param.name)]
                assert isinstance(desc, Mapping)
                arg = None if args is None else args[index]
                _, target_dtype = _plane_target_dtype(desc, arg)
                [full] = await read_plane_slice(
                    param, desc, None, target_dtype=target_dtype,
                    concurrent_bytes=self._concurrent_bytes)
                return full

            return list(await asyncio.gather(*(read_one(i) for i in plane_slots)))

        return await _deserialize_with_planes(infos, args, super().deserialize, restore_planes)
