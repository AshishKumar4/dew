"""A stored bank read straight onto the layers a run holds apart (`dew.checkpoints._legacy.cut_banks`): the
rows a template asks of it, each where its own layer is placed. Rows placed alike are read together, one array
a placement (`RowGroup`), so each device reads from the store its part of the rows it holds and no other's,
and each layer is made of those devices' own pieces. So no row is read onto a device that does not hold it,
nor moved between devices: however unevenly the bank's rows fall on a pipeline's stages (row 20966), a row
whole on every device beside others split over them (row 21053), and some of the rows alone (row 21057)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from jax.sharding import NamedSharding, Sharding, make_single_device_sharding

from dew.checkpoints._planes import OpenedPlanes

if TYPE_CHECKING:
    from jaxlib._jax import Device


@dataclasses.dataclass(frozen=True)
class RowGroup:
    """The rows of a stored bank one placement lays: which stored row each is, in the order read, and where
    each lies (`placed`, a row's own placement)."""

    rows: tuple[int, ...]
    placed: Sharding


@dataclasses.dataclass(frozen=True)
class BankRows:
    """A template of a stored bank by the rows asked of it: the bank's own `shape` and `dtype`, and its rows
    by where they are placed (`groups`). A leaf the store holds once for all its rows (`shared`: a packed
    bank's one encoder digest, `formats.stored`) is read whole wherever a row lies."""

    shape: tuple[int, ...]
    dtype: np.dtype
    groups: tuple[RowGroup, ...]
    shared: bool = False

    @property
    def whole(self) -> bool:
        """Whether every stored row is asked, so what is read has the bank's content."""
        return self.shared or sum(len(group.rows) for group in self.groups) == self.shape[0]

    def read_as(self, group: RowGroup) -> tuple[tuple[int, ...], Sharding]:
        """The shape and placement of the array `group` is read as: its rows over their own placement."""
        from dew.nn.sharding import prefix_whole

        if self.shared:
            return self.shape, group.placed
        placed = group.placed
        return ((len(group.rows), *self.shape[1:]),
                prefix_whole(placed) if isinstance(placed, NamedSharding) else placed)


class ReadRows:
    """A stored bank as its groups were read (`BankRows.groups`), an array each: one leaf of the tree that is
    read, of the bank's shape."""

    def __init__(self, bank: BankRows, arrays: tuple[jax.Array, ...]):
        self.bank, self.arrays = bank, arrays

    @property
    def shape(self) -> tuple[int, ...]:
        return self.bank.shape

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.arrays[0].dtype)

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.arrays)


@dataclasses.dataclass
class RowsRestore(ocp.ArrayRestoreArgs):
    """A stored bank's restore by the rows a template asks of it (`BankRows`), read as `ReadRows`
    (`dew.checkpoints.submesh.SubmeshArrays`)."""

    bank: BankRows = dataclasses.field(kw_only=True)


def viewed(opened: OpenedPlanes, rows: tuple[int, ...]) -> OpenedPlanes:
    """`opened`, a plane-coded array's stores, as an array of its `rows`."""
    shape, dtype, names, stores = opened
    return (len(rows), *shape[1:]), dtype, names, {name: store[list(rows)] for name, store in stores.items()}


def _as_saved(held, *, shared: bool) -> Sharding:
    """Where a row of the stored bank `held` (Orbax's metadata of it) lies that its template does not place,
    beside rows it does: where a leaf no template places is read, as the store records its bank lay, past
    the bank's leading axis (row 21094: it was read onto each process's first device); on this process's
    first device where the store records nothing."""
    from dew.nn.sharding import drop_leading

    recorded = getattr(held, "sharding", None)
    if not isinstance(recorded, ocp.metadata.ShardingMetadata):
        return make_single_device_sharding(jax.local_devices()[0])
    placed = recorded.to_jax_sharding()
    return drop_leading(placed) if isinstance(placed, NamedSharding) and not shared else placed


def bank_of(held, count: int, rows: Mapping[int, jax.ShapeDtypeStruct]) -> jax.ShapeDtypeStruct | BankRows:
    """The stored bank of `count` rows, `held` Orbax's metadata of it where the store holds it, as a read
    takes it for `rows`, the template of each row asked, by its place in the bank: in the dtype that holds
    every one's, its rows grouped by where they are placed, one the template does not place as it was saved
    (`_as_saved`); or, where the template places none, as it was saved. A row of another shape than the stored
    ones' names the bank's in that, which the read refuses."""
    stored = None if held is None else tuple(held.shape)

    def bank(own: tuple[int, ...]) -> tuple[int, ...]:
        return own if own == stored else (count, *own)

    shapes = [bank(tuple(row.shape)) for row in rows.values()]
    shape = next((each for each in shapes if each != stored), shapes[0])
    shared = len(shape) == len(next(iter(rows.values())).shape)
    dtype = functools.reduce(jnp.promote_types, (row.dtype for row in rows.values()))
    placed: dict[Sharding, list[int]] = {}
    for at, row in rows.items():
        if isinstance(where := getattr(row, "sharding", None), Sharding):
            placed.setdefault(where, []).append(at)
    if not placed:
        return jax.ShapeDtypeStruct(shape, dtype)
    if unplaced := [at for at, row in rows.items() if getattr(row, "sharding", None) is None]:
        placed.setdefault(_as_saved(held, shared=shared), []).extend(unplaced)
    return BankRows(shape, np.dtype(dtype), tuple(RowGroup(tuple(held_at), where)
                                                 for where, held_at in placed.items()), shared=shared)


def _cast_onto(placed: Sharding, row: np.ndarray, dtype: np.dtype) -> jax.Array:
    """A layer on the host, `row`, in `dtype` where `placed` lays it, each device's part cast alone. A process
    on none of its devices makes none of it, whose dtype it states (row 10780)."""
    return jax.make_array_from_callback(row.shape, placed, lambda at: row[at].astype(dtype), dtype=dtype)


def rows_of(bank, rows: Mapping[int, jax.ShapeDtypeStruct]) -> dict[int, jax.Array | np.ndarray]:
    """`bank`, read (`bank_of`), as the layers asked of it (`rows`, by their places in it), each in the dtype
    and where its template places it, made of each device's own piece of the bank, or of a leaf they all share
    a copy of its own, and the bank let go. A bank read on the host, in a dtype JAX cannot hold now (`_read`),
    is whole there: each device takes its part of its own layers alone."""
    from dew.nn.sharding import leading_row

    if not isinstance(bank, ReadRows):
        def cut(at: int, row: jax.ShapeDtypeStruct) -> jax.Array | np.ndarray:
            shared, placed = np.ndim(bank) == len(row.shape), getattr(row, "sharding", None)
            if isinstance(bank, np.ndarray) and placed is not None:
                return _cast_onto(placed, bank if shared else bank[at], row.dtype)
            held = bank if shared else leading_row(bank, (at,))
            return held if held.dtype == row.dtype else held.astype(row.dtype)
        return {at: cut(at, row) for at, row in rows.items()}

    def layer(group: RowGroup, shards: Mapping[Device, jax.Array], place: int) -> jax.Array:
        row = rows[group.rows[place]]

        def piece(device: Device) -> jax.Array:
            there = make_single_device_sharding(device, memory_kind=group.placed.memory_kind)
            if bank.bank.shared:
                return jax.device_put(shards[device].astype(row.dtype), there, may_alias=False)
            return jax.device_put(leading_row(shards[device], (place,)).astype(row.dtype), there)

        return jax.make_array_from_single_device_arrays(
            row.shape, group.placed, [piece(device) for device in shards], dtype=row.dtype)

    # On each piece's own device, outside the caller's mesh, which refuses an array on devices it holds not.
    with jax.set_mesh(None):
        layers = {}
        for group, array in zip(bank.bank.groups, bank.arrays, strict=True):
            shards = {shard.device: shard.data for shard in array.addressable_shards}
            layers |= {at: layer(group, shards, place) for place, at in enumerate(group.rows)}
        jax.block_until_ready(layers)
    for array in bank.arrays:
        array.delete()
    return {at: layers[at] for at in rows}
