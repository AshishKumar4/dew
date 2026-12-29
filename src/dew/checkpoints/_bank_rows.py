"""A stored bank read straight onto the layers a run holds apart (`dew.checkpoints._legacy.cut_banks`): over a
pipeline's stages each device reads from the store its part of the rows its own stage holds, and no other's,
and each layer is made of those devices' own pieces. So no row is read onto a stage that does not hold it, nor
moved between devices, however unevenly the bank's rows fall on the stages (row 20966)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING

import jax
import numpy as np
import orbax.checkpoint as ocp
from jax.sharding import Mesh, NamedSharding, make_single_device_sharding

from dew.checkpoints._planes import OpenedPlanes
from dew.mesh import STAGE_AXIS, spec_partitions, with_partitions

if TYPE_CHECKING:
    from jaxlib._jax import Device


@dataclasses.dataclass(frozen=True)
class BankRows:
    """A template of a stored bank whose rows several stages hold: the bank's own `shape` and `dtype`, and of
    the array its read makes (`RowsRestore`), the bank's row each of its rows is (`rows`: each stage's in
    turn, as many for each) and where it is `placed`, its first axis on the stages."""

    shape: tuple[int, ...]
    dtype: np.dtype
    rows: tuple[int, ...]
    placed: NamedSharding


@dataclasses.dataclass
class RowsRestore(ocp.ArrayRestoreArgs):
    """A stored array's restore whose row `i` is the array's row `rows[i]` (`BankRows`): each device reads the
    rows its index of the restored array names (`dew.checkpoints.submesh.SubmeshArrays`)."""

    rows: tuple[int, ...] = ()

    @classmethod
    def of(cls, bank: BankRows, dtype: np.dtype) -> RowsRestore:
        """How `bank`'s stored array is read, in `dtype`."""
        return cls(sharding=bank.placed, dtype=dtype, global_shape=(len(bank.rows), *bank.shape[1:]),
                   rows=bank.rows)


def viewed(opened: OpenedPlanes, rows: tuple[int, ...]) -> OpenedPlanes:
    """`opened`, a plane-coded array's stores, as an array of its `rows`."""
    shape, dtype, names, stores = opened
    return (len(rows), *shape[1:]), dtype, names, {name: store[list(rows)] for name, store in stores.items()}


@dataclasses.dataclass(frozen=True)
class _Stages:
    """The stages a bank's rows lie on: their devices as one `mesh`, and the rows each `held`."""

    mesh: Mesh
    held: tuple[tuple[int, ...], ...]

    @classmethod
    def of(cls, placements: Sequence[NamedSharding]) -> _Stages:
        """The stages of the rows at `placements`: one of every row where they lie on one mesh; else each
        stage's devices, which hold the layers the stages split among them, its own, and any the pipeline
        runs whole on every stage. As many rows each: a stage of fewer reads its last again."""
        meshes = [placement.mesh for placement in placements if isinstance(placement.mesh, Mesh)]
        first = meshes[0]
        if len(set(meshes)) == 1:
            return cls(first, (tuple(range(len(placements))),))
        axis = first.axis_names.index(STAGE_AXIS)
        stages = {frozenset(stage.flat): stage for mesh in dict.fromkeys(meshes)
                  for stage in np.split(mesh.devices, mesh.devices.shape[axis], axis=axis)}
        rows = [tuple(row for row, mesh in enumerate(meshes) if devices <= set(mesh.devices.flat))
                for devices in stages]
        most = max(map(len, rows))
        return cls(Mesh(np.concatenate(list(stages.values()), axis=axis), first.axis_names,
                        axis_types=first.axis_types),
                   tuple((*held, *held[-1:] * (most - len(held))) for held in rows))

    def on(self) -> dict[Device, tuple[int, ...]]:
        """The rows each device holds."""
        if len(self.held) == 1:
            return dict.fromkeys(self.mesh.devices.flat, self.held[0])
        axis = self.mesh.axis_names.index(STAGE_AXIS)
        return {device: held for stage, held in enumerate(self.held)
                for device in np.take(self.mesh.devices, stage, axis=axis).flat}


def bank_of(held: tuple[int, ...] | None, *rows: jax.ShapeDtypeStruct) -> jax.ShapeDtypeStruct | BankRows:
    """The stored bank of `rows`, a template's layers, as a read takes it: its layer axis in front of the
    rows' own placement, or, where several stages hold them (`StageLocal.checkpointed`), read by each
    stage's devices for its own (`BankRows`). A leaf the store holds once for them all, `held` its shape
    there a row's own (a packed bank's one encoder digest, `formats.stored`), is read as it is wherever a row
    lies."""
    from dew.nn.sharding import prefix_whole

    own = tuple(rows[0].shape)
    shape = own if held == own else (len(rows), *own)
    placements = [row.sharding for row in rows if isinstance(row.sharding, NamedSharding)]
    if len(placements) != len(rows):
        return jax.ShapeDtypeStruct(shape, rows[0].dtype)
    first, stages = placements[0], _Stages.of(placements)
    if held == own:
        return jax.ShapeDtypeStruct(shape, rows[0].dtype, sharding=NamedSharding(
            stages.mesh, first.spec, memory_kind=first.memory_kind))
    if len(stages.held) == 1:
        return jax.ShapeDtypeStruct(shape, rows[0].dtype, sharding=prefix_whole(first))
    spec = with_partitions(first.spec, (STAGE_AXIS, *spec_partitions(first.spec)))
    return BankRows(shape, rows[0].dtype, tuple(row for held in stages.held for row in held),
                    NamedSharding(stages.mesh, spec, memory_kind=first.memory_kind))


def _cast_onto(placed: NamedSharding, row: np.ndarray, dtype: np.dtype) -> jax.Array:
    """A layer on the host, `row`, in `dtype` where `placed` lays it, each device's part cast alone. A process
    on none of its devices makes none of it, whose dtype it states (row 10780)."""
    return jax.make_array_from_callback(row.shape, placed, lambda at: row[at].astype(dtype), dtype=dtype)


def rows_of(bank, *rows: jax.ShapeDtypeStruct) -> tuple:
    """`bank`, read (`bank_of`), as its layers, each in the dtype and where its template of `rows` places it,
    made of each device's own piece of the bank, or of a leaf they all share a copy of its own, and the bank
    let go. A bank read on the host, in a dtype JAX cannot hold now (`_read`), is whole there, its rows in
    their own order: each device takes its part of its own layers alone."""
    from dew.nn.sharding import leading_row

    shape, dtype = tuple(rows[0].shape), rows[0].dtype
    shared = np.ndim(bank) == len(shape)
    placements = [row.sharding for row in rows if isinstance(row.sharding, NamedSharding)]
    if len(placements) != len(rows):
        return tuple(bank if shared else leading_row(bank, (index,)) for index in range(len(rows)))
    if isinstance(bank, np.ndarray):
        return tuple(_cast_onto(placed, bank if shared else bank[index], dtype)
                     for index, placed in enumerate(placements))
    held = _Stages.of(placements).on()
    shards = {shard.device: shard.data for shard in bank.addressable_shards}

    def piece(index: int, device: Device, memory_kind: str | None) -> jax.Array:
        there = make_single_device_sharding(device, memory_kind=memory_kind)
        if shared:
            return jax.device_put(shards[device], there, may_alias=False)
        row = leading_row(shards[device], (held[device].index(index),))
        return jax.device_put(row.astype(dtype), there)

    def layer(index: int, placed: NamedSharding) -> jax.Array:
        pieces = [piece(index, device, placed.memory_kind) for device in placed.addressable_devices]
        return jax.make_array_from_single_device_arrays(shape, placed, pieces, dtype=dtype)

    # On each piece's own device, outside the caller's mesh, which refuses an array on devices it holds not.
    with jax.set_mesh(None):
        layers = tuple(layer(index, placed) for index, placed in enumerate(placements))
        jax.block_until_ready(layers)
    bank.delete()
    return layers
