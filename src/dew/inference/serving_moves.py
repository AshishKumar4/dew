"""What a server's arrays do between its processes, its meshes and the host: whose groups a process seats and
reads, a step's draws read back on the host, weights and rows moved onto another mesh, the padded pairs its
movers take, and the copies its prefix cache's pages and row states make off the device and back (`Places`;
`dew.inference.serving.Server`)."""

from __future__ import annotations

import contextlib
import functools
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.layout import Format, Layout
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, Sharding, make_single_device_sharding

from dew.batch import Variables
from dew.collective import collective_host
from dew.distributed.held_rows import NO_TABLES, HeldRows, padded_leaf
from dew.inference.pages import Transfers
from dew.inference.prefix_store import Entry, Kind, PrefixStore
from dew.inference.serving_kernel import Held
from dew.mesh import batch_axes, mesh_axes
from dew.nn.host_memory import on_host
from dew.nn.inputs import default_placement
from dew.nn.scatter import DROPPED
from dew.nn.sharding import parameter_path, spec_partitions

if TYPE_CHECKING:
    from jaxlib._jax import Device


def keyed_on(admitted: NamedSharding | None) -> Sharding:
    """The device of this process's a server makes its admissions' keys on (`Programs.row_keys`), its state
    lying there too (`dew.inference.serving_kernel.state_shardings`): the first of the mesh's its rows are
    `admitted` over, or the default one off a mesh."""
    lies = default_placement() if admitted is None else admitted
    return make_single_device_sharding(min(lies.addressable_devices, key=lambda device: device.id))


def local_groups(rows: NamedSharding | None, slots: int, groups: int) -> tuple[int, ...]:
    """The groups of a server's slots on this process's devices, in order: every group without a mesh or
    on one within one process; on a mesh over several, those its devices hold, each group's devices all
    one process's, which alone seats and reads its rows. A mesh splitting a group's devices over
    processes (a tensor axis across them) is refused: two processes would write the group's slots
    apart."""
    if rows is None or rows.is_fully_addressable:
        return tuple(range(groups))
    size = slots // groups
    owners: dict[int, set[int]] = {}
    for device, index in rows.devices_indices_map((slots,)).items():
        owners.setdefault((index[0].start or 0) // size, set()).add(device.process_index)
    if any(len(held) > 1 for held in owners.values()):
        raise ValueError("a server's group of rows is seated and read by one process, and this mesh "
                         "splits a group's devices over several: lay the processes along the batch axes")
    return tuple(sorted(group for group, held in owners.items() if held == {jax.process_index()}))


def held_here(leaf: jax.Array) -> np.ndarray:
    """`leaf` on the host, the parts this process's devices hold filled in where its mesh spans several
    processes: a step's draws, and the pages and row states it copies off the devices, are read by the
    process whose rows they are."""
    if leaf.is_fully_addressable:
        return np.asarray(jax.device_get(leaf))
    held = np.zeros(leaf.shape, leaf.dtype)
    for shard in leaf.addressable_shards:
        held[shard.index] = np.asarray(shard.data)
    return held


def row_groups(mesh: Mesh | None) -> int:
    """How many groups of rows a server over `mesh` keeps, one per share of the slots."""
    return 1 if mesh is None else math.prod(mesh.shape[axis] for axis in batch_axes(mesh))


def on_mesh(variables: Variables, mesh: Mesh, tables: HeldRows = NO_TABLES) -> Variables:
    """`variables` placed on `mesh` as they lie on their own, each leaf's partition spec kept, and one in host
    memory (a lookup table its layout keeps there) in that mesh's: a copy of a server's weights on its prefill
    mesh. A leaf on one device is replicated. A host table the server holds (`tables`, row 19475) is held at
    its own rows rounded up to the devices that mesh splits them over, as the server holds its own: split
    as it lies where they divide its rows as it holds them, else padded or cut to that mesh's rows from one
    read of it on the host (`padded_leaf`)."""
    def there(leaf: jax.Array) -> NamedSharding:
        spec = leaf.sharding.spec if isinstance(leaf.sharding, NamedSharding) else P()
        return NamedSharding(mesh, spec, memory_kind=leaf.sharding.memory_kind if on_host(leaf) else None)

    flat, structure = jax.tree_util.tree_flatten_with_path(variables)
    shapes = [_held_on(tables, tuple(parameter_path(path)), leaf.shape, there(leaf)) for path, leaf in flat]
    kept = [index for index, ((_, leaf), shape) in enumerate(zip(flat, shapes, strict=True))
            if shape == leaf.shape]
    placed = [leaf for _, leaf in flat]
    for index, leaf in zip(kept, moved([placed[index] for index in kept], there,
                                       phase="weights to the prefill mesh"), strict=True):
        placed[index] = leaf
    # In the tree's order, every process alike: a leaf other processes hold parts of is gathered
    # (`padded_leaf`).
    for index in sorted(set(range(len(flat))) - set(kept)):
        placed[index] = padded_leaf(placed[index], shapes[index], there(placed[index]))
    return structure.unflatten(placed)


def _held_on(tables: HeldRows, names: tuple[str, ...], shape: tuple[int, ...], target: NamedSharding
             ) -> tuple[int, ...]:
    """`shape`, of the leaf at `names`, each table axis `tables` names holding its own rows rounded up to the
    devices `target` splits it over."""
    held, parts = list(shape), spec_partitions(target.spec, len(shape))
    for axis, rows, _ in tables.axes(names, len(shape)):
        devices = math.prod(target.mesh.shape[name] for name in mesh_axes(parts[axis]))
        held[axis] = -(-rows // devices) * devices
    return tuple(held)


def moved[T](tree: T, sharding: jax.sharding.Sharding | Callable[[jax.Array], jax.sharding.Sharding], *,
             phase: str, borrowed: bool = True) -> T:
    """`tree` placed by `sharding`, one for every leaf or each leaf's, in the default layout, which a program
    compiled for no other reads (a server lays its own weights out for its steps,
    `dew.inference.serving_kernel.parameter_formats`); a leaf that lies so already as it is. Within one
    process's devices JAX moves it (`jax.device_put`). Between meshes over several processes each process
    makes its shards of those it holds, where every one holds all it needs (`_held_where_placed`), nothing
    sent between them; else the leaf is gathered to every process's host (`collective_host`, every process
    calling it) and its shards made of it. JAX moves some such arrays directly (matching shard layouts over a
    supported transport); the gather serves every placement until a two-slice witness qualifies that arm.
    Without `borrowed`, no leaf moved shares a buffer with the one it was, on a device both placements
    hold."""
    leaves, structure = jax.tree.flatten(tree)
    targets = [sharding if isinstance(sharding, jax.sharding.Sharding) else sharding(leaf) for leaf in leaves]
    # A leaf placed as its target is, in the default layout, stays as it is: none of it moves, nor is gathered
    # to every host. Every process finds the same, its leaves' global placements its peers'.
    moving = [index for index, (leaf, target) in enumerate(zip(leaves, targets, strict=True))
              if _reordered(leaf.format.layout) or not leaf.sharding.is_equivalent_to(target, leaf.ndim)]
    if not moving:
        return tree
    placed, direct, crossing = list(leaves), [], []
    for index in moving:
        leaf, target = leaves[index], targets[index]
        # Read off the whole placements, so every process that moves the leaf takes the same way.
        alone = _within_one_process(leaf.sharding, target)
        if not alone and not _held_where_placed(leaf.sharding, target, leaf.shape):
            crossing.append(index)
        elif _reordered(leaf.format.layout):
            # A copy between devices keeps the layout its source lies in: the default one is made first, a
            # leaf at a time, each gone once it has arrived.
            plain = jax.device_put(leaf, Format(None, leaf.sharding))
            placed[index] = jax.block_until_ready(
                jax.device_put(plain, target) if alone else _placed_here(plain, target, borrowed=True))
        elif alone:
            direct.append(index)
        else:
            placed[index] = _placed_here(leaf, target, borrowed=borrowed)
    arrived = jax.device_put([leaves[index] for index in direct], [targets[index] for index in direct],
                             may_alias=None if borrowed else False)
    for index, leaf in zip(direct, arrived, strict=True):
        placed[index] = leaf
    if crossing:
        home = on_every_host([leaves[index] for index in crossing], phase=phase, crossing=True)
        for index, value in zip(crossing, home, strict=True):
            placed[index] = jax.make_array_from_callback(value.shape, targets[index],
                                                         lambda part, value=value: value[part])
    return jax.tree.unflatten(structure, placed)


def on_every_host(held: Sequence[jax.Array | np.ndarray], *, phase: str, crossing: bool = False
                  ) -> Sequence[np.ndarray]:
    """`held` on this process's host: read off its own devices where they hold each array whole, else, or
    where every process takes part in a move (`crossing`), gathered to every process's (`collective_host`,
    each calling it), under the mesh the arrays lie on, whatever mesh the caller traces under."""
    arrays = [leaf for leaf in held if isinstance(leaf, jax.Array)]
    if not crossing and all(leaf.is_fully_addressable for leaf in arrays):
        return [np.asarray(leaf) for leaf in held]
    # A process's own arrays lie on no mesh.
    meshes = [leaf.sharding.mesh for leaf in arrays if isinstance(leaf.sharding, NamedSharding)
              and isinstance(leaf.sharding.mesh, Mesh)]
    with jax.set_mesh(meshes[0]) if meshes else contextlib.nullcontext():
        return collective_host(held, phase=phase)


@functools.cache
def _within_one_process(*placements: Sharding) -> bool:
    """Whether one process's devices hold every one of `placements`."""
    return len({device.process_index for placement in placements for device in placement.device_set}) == 1


def _reordered(layout: Layout | None) -> bool:
    """Whether an array of `layout` lies with its axes in another order than their own."""
    return layout is not None and layout.major_to_minor != tuple(range(len(layout.major_to_minor)))


type Region = tuple[tuple[int, int], ...]
"""A part of an array: where it begins and ends along each axis."""


def _regions(sharding: Sharding, shape: tuple[int, ...]) -> dict[Device, Region]:
    """The part of an array of `shape` each device of `sharding` holds."""
    return {device: tuple(along.indices(size)[:2] for along, size in zip(index, shape, strict=True))
            for device, index in sharding.devices_indices_map(shape).items()}


def _shared(one: Region, other: Region) -> Region:
    """What two parts of an array share, an axis along which they meet nowhere empty."""
    return tuple((max(begins), max(*begins, min(ends)))
                 for begins, ends in (zip(*bounds, strict=True) for bounds in zip(one, other, strict=True)))


def _size(region: Region) -> int:
    return math.prod(end - begin for begin, end in region)


@functools.cache
def _held_where_placed(lies: Sharding, target: Sharding, shape: tuple[int, ...]) -> bool:
    """Whether each process's devices hold, of an array of `shape` placed by `lies`, all that `target` places
    on that process's devices. The distinct parts a sharding makes of an array meet nowhere, so a part is
    held where what it shares with them adds up to it."""
    held: defaultdict[int, set[Region]] = defaultdict(set)
    for device, region in _regions(lies, shape).items():
        held[device.process_index].add(region)
    needed = {(device.process_index, region) for device, region in _regions(target, shape).items()}
    return all(sum(_size(_shared(part, region)) for part in held[process]) == _size(region)
               for process, region in needed)


def _placed_here(leaf: jax.Array, target: Sharding, *, borrowed: bool) -> jax.Array:
    """`leaf` placed by `target`, each of this process's shards copied from the device that holds that part
    of it, or joined on the host from the parts its devices hold (`_held_where_placed`); one on the device
    that holds its part already is that buffer, where `borrowed`."""
    lies, there = _regions(leaf.sharding, leaf.shape), _regions(target, leaf.shape)
    held = {lies[shard.device]: shard.data for shard in leaf.addressable_shards}
    parts: dict[Region, jax.Array | np.ndarray] = {**held}
    placed = []
    for device in target.addressable_devices_indices_map(leaf.shape):
        region = there[device]
        if region not in parts:
            parts[region] = _joined(held, region, leaf.dtype)
        placed.append(jax.device_put(parts[region], make_single_device_sharding(
            device, memory_kind=target.memory_kind), may_alias=None if borrowed else False))
    return jax.make_array_from_single_device_arrays(leaf.shape, target, placed, dtype=leaf.dtype)


def _joined(held: Mapping[Region, jax.Array], region: Region, dtype: np.dtype) -> np.ndarray:
    """The part `region` of an array on the host, out of the parts of it `held`."""
    def within(shared: Region, whole: Region) -> tuple[slice, ...]:
        return tuple(slice(begin - first, end - first)
                     for (begin, end), (first, _) in zip(shared, whole, strict=True))

    joined = np.empty([end - begin for begin, end in region], dtype)
    for part, shard in held.items():
        shared = _shared(part, region)
        if _size(shared):
            joined[within(shared, region)] = np.asarray(shard)[within(shared, part)]
    return joined


def without(pairs: list[tuple[int, int]], entry: int) -> list[tuple[int, int]]:
    """`pairs` (slot, entry) but any keeping `entry`, which a later booking keeps instead."""
    return [(slot, kept) for slot, kept in pairs if kept != entry]


def by_group(pairs: Sequence[tuple[int, int]], groups: int, slots: int, entries: int, count: int,
             dropped: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """`pairs`' two columns, (slot, entry) each, over a server of `groups` groups of `slots` slots and
    `entries` entries, each pair one group's: `[groups, count]` a call, counted within the group and padded,
    so one program serves every step. Column `dropped`'s padding lies past every row (`DROPPED`), where the
    write drops it, the other's is 0."""
    own = [[(slot % slots, entry % entries) for slot, entry in pairs if slot // slots == group]
           for group in range(groups)]
    for start in range(0, max(map(len, own)), count):
        columns = np.zeros((2, groups, count), np.int32)
        columns[dropped] = DROPPED
        for group, held in enumerate(own):
            for index, pair in enumerate(held[start:start + count]):
                columns[:, group, index] = pair
        yield columns[0], columns[1]


class Places:
    """The host's side of the copies one device store of a server's makes, a paged pool's pages or its row
    states' entries (`kind`), as each step's seating owes them (`dew.inference.pages.Transfers`): the leaves
    each host slot holds, and what the prefix store `store` writes and has read. A process keeps its own
    groups' alone, `local` of the server's `groups`; a call moves at most `share` places a group, the pages
    one row's table names."""

    def __init__(self, kind: Kind, groups: int, local: Sequence[int], share: int,
                 store: PrefixStore | None) -> None:
        self.kind: Kind = kind
        self.groups = groups
        self.local = local
        self.share = share
        self.store = store
        self._slots: dict[tuple[int, int], list[np.ndarray]] = {}
        """Each host slot's leaves, by its group and its index in the group's tier."""
        self._owed: dict[int, Transfers] = {}
        """This process's copies of the step being prepared, by group."""

    def owed(self, transfers: Mapping[int, Transfers]) -> list[list[list[int]]]:
        """Take each local group's `transfers`, and say them as every process's calls take them: the
        `[group, place]` of each place copied out, then of each written back."""
        self._owed = dict(transfers)
        out = [[group, place] for group, moves in transfers.items()
               for place in dict.fromkeys(place for place, _ in (*moves.spills, *moves.stores))]
        back = [[group, place] for group, moves in transfers.items()
                for place in dict.fromkeys(place for _, place in moves.uploads)]
        return [out, back]

    def move(self, out: Sequence[tuple[int, int]], back: Sequence[tuple[int, int]], *,
             read: Callable[[np.ndarray], Variables], home: Callable[[Variables], Sequence[np.ndarray]],
             write: Callable[[np.ndarray, Variables], None], shapes: Variables,
             placed: Callable[[list[np.ndarray]], list[jax.Array]]) -> None:
        """Make the copies every process said (`owed`): each place `out` of its group's part read off the
        device (`read`, this process's groups' brought `home`) into its host slots and the prefix store, then
        each one `back` written (`write`) from its host slot or what the store read, a row of
        `share` places a group each call, so one program of each serves every step. `shapes` are those
        `share` places' as they are read, `placed` lays this process's rows of them over the server's."""
        slots: dict[tuple[int, int], list[int]] = defaultdict(list)
        digests: dict[tuple[int, int], bytes] = {}
        for group, moves in self._owed.items():
            for place, slot in moves.spills:
                slots[group, place].append(slot)
            digests.update(((group, place), digest) for place, digest in moves.stores)
        def calls(moves: Sequence[tuple[int, int]]) -> Iterator[tuple[np.ndarray, list[list[int]]]]:
            """Each call's places, `[groups, share]`, and each group's own of them."""
            by_group = [[place for owner, place in moves if owner == group] for group in range(self.groups)]
            for start in range(0, max(map(len, by_group)), self.share):
                taken = [places[start:start + self.share] for places in by_group]
                indices = np.full((self.groups, self.share), DROPPED, np.int32)
                for group, places in enumerate(taken):
                    indices[group, :len(places)] = places
                yield indices, taken

        for indices, taken in calls(out):
            leaves = home(read(indices))
            for group in self.local:
                for index, place in enumerate(taken[group]):
                    held = [np.asarray(leaf)[group, index].copy() for leaf in leaves]
                    for slot in slots.get((group, place), ()):
                        self._slots[group, slot] = held
                    if self.store is not None and (group, place) in digests:
                        self.store.put(self.kind, digests[group, place], held)
        # Read after every place is out: a slot a copy back reads is none a copy out takes (`HostTier.read`).
        sources: dict[tuple[int, int], list[np.ndarray]] = {}
        for group, moves in self._owed.items():
            for source, place in moves.uploads:
                leaves = source.leaves if isinstance(source, Entry) else self._slots[group, source]
                assert leaves is not None, "a prompt is seated over what the store read whole"
                sources[group, place] = leaves
        for indices, taken in calls(back):
            rows = [np.zeros((len(self.local), *leaf.shape), leaf.dtype) for leaf in jax.tree.leaves(shapes)]
            for mine, group in enumerate(self.local):
                for index, place in enumerate(taken[group]):
                    for row, leaf in zip(rows, sources[group, place], strict=True):
                        row[mine, index] = leaf
            write(indices, jax.tree.unflatten(jax.tree.structure(shapes), placed(rows)))
        self._owed = {}


def abstract(tree):
    """`tree` with each array its shape, dtype and placement alone (`jax.ShapeDtypeStruct`), its buffers freed
    where nothing else holds them (`Server.release`)."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(jnp.shape(leaf), jnp.result_type(leaf),
                                                          sharding=getattr(leaf, "sharding", None)), tree)


def held_by_all(compiled: Iterable[Iterable[Sequence[int]]]) -> set[Held]:
    """The steps every process has compiled, of what each says it has (`Held`)."""
    return set.intersection(*({Held(*step) for step in held} for held in compiled))
