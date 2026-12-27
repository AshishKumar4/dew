"""What a server's arrays do between its processes, its meshes and the host: whose groups a process seats and
reads, a step's draws read back on the host, weights and rows moved onto another mesh, the padded pairs its
movers take, and the copies its prefix cache's pages and row states make off the device and back (`Places`;
`dew.inference.serving.Server`)."""

from __future__ import annotations

import math
from collections import defaultdict, deque
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, Sharding, make_single_device_sharding

from dew.batch import Settled, Variables
from dew.distributed.held_rows import NO_TABLES, HeldRows, padded_leaf, table_groups
from dew.distributed.regions import moved
from dew.inference.pages import Transfers
from dew.inference.prefix_store import Entry, Kind, PrefixStore
from dew.inference.serving_kernel import Held
from dew.mesh import batch_axes, mesh_axes
from dew.nn.host_memory import on_host
from dew.nn.inputs import default_placement
from dew.nn.kernels import generation
from dew.nn.scatter import DROPPED
from dew.nn.sharding import parameter_path, spec_partitions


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


class HostCopy(NamedTuple):
    """An array read on the host by the process whose rows it holds: a step's draws, and the pages and row
    states copied off the devices. Its shape and dtype, and the parts of it this process's devices hold, each
    once as an array of its own with where it lies, the whole of it at `()`. An array over several processes
    says when it is computed; its parts alone say when their copies have landed."""

    shape: tuple[int, ...]
    dtype: np.dtype
    parts: list[tuple[tuple[slice, ...], jax.Array]]

    @property
    def landed(self) -> bool:
        """Whether every part is there, so reading it waits for nothing."""
        return all(isinstance(part, Settled) and part.is_ready() for _, part in self.parts)

    def read(self) -> np.ndarray:
        """The array on the host, zeros where another process holds it."""
        (index, part), *_ = self.parts
        if not index:
            return np.asarray(jax.device_get(part))
        held = np.zeros(self.shape, self.dtype)
        for index, part in self.parts:
            held[index] = np.asarray(part)
        return held


def homeward(leaves: Sequence[jax.Array], home: Callable[[list[jax.Array]], list[jax.Array]]
             ) -> list[HostCopy]:
    """`leaves` on their way to the host, the parts this process's devices hold sent together (`home`)."""
    held = [[((), leaf)] if leaf.is_fully_addressable else list(
        {str(shard.index): (shard.index, shard.data) for shard in leaf.addressable_shards}.values())
        for leaf in leaves]
    sent = iter(home([part for parts in held for _, part in parts]))
    return [HostCopy(leaf.shape, leaf.dtype, [(index, next(sent)) for index, _ in parts])
            for leaf, parts in zip(leaves, held, strict=True)]


def held_here(leaf: jax.Array) -> np.ndarray:
    """`leaf` on the host, zeros where another process holds it (`HostCopy`)."""
    (copy,) = homeward([leaf], list)
    return copy.read()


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

    placed, shapes = [], []
    for group in table_groups(variables):
        placed.extend(leaf for _, leaf in group)
        shapes.extend(_held_on(tables, group, there))
    kept = [index for index, (leaf, shape) in enumerate(zip(placed, shapes, strict=True))
            if shape == leaf.shape]
    for index, leaf in zip(kept, moved([placed[index] for index in kept], there,
                                       phase="weights to the prefill mesh", present=True), strict=True):
        placed[index] = leaf
    # In the tree's order, every process alike: a leaf other processes hold parts of is gathered
    # (`padded_leaf`).
    for index in sorted(set(range(len(placed))) - set(kept)):
        placed[index] = padded_leaf(placed[index], shapes[index], there(placed[index]), present=True)
    return jax.tree.unflatten(jax.tree.structure(variables), placed)


def _held_on(tables: HeldRows, group, there):
    """All the planes of one lookup use a row count divisible by each plane's shard count."""
    path, leaf = group[0]
    shapes = [list(value.shape) for _, value in group]
    for axis, rows, _ in tables.axes(tuple(parameter_path(path)), leaf.ndim):
        targets = (there(value) for _, value in group)
        devices = math.lcm(*(math.prod(target.mesh.shape[name] for name in mesh_axes(
            spec_partitions(target.spec, leaf.ndim)[axis])) for target in targets))
        for shape in shapes:
            shape[axis] = -(-rows // devices) * devices
    return map(tuple, shapes)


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


CALL_SECONDS = 2e-4
"""About what a copy's program takes to call."""


def call_bytes() -> int:
    """What this process's GPUs and their host move between them while a copy's program is called
    (`CALL_SECONDS`, at `GpuTarget.host_link_rate`): the places a call pads itself to hold no more
    (`call_shapes`), so its padding costs no more than the call. None is worth padding for where no table
    states the link."""
    link = generation.gpu_target().host_link_rate if generation.backend() == "gpu" else None
    return int((link or 0) * CALL_SECONDS)


def call_shapes(place: Variables, most: int, moved: int) -> Variables:
    """The shapes one call of a copy's program moves, of `place`, one place's (`[1, ...]` each leaf): as many
    places as `moved` bytes hold, at least one, and no more than the `most` a step may owe. A page of a few
    layers' keys goes several a call, a recurrent row's state alone: a call of as many places as a row's
    table names moved a state for every page of the longest context a server takes."""
    size = sum(math.prod(leaf.shape) * leaf.dtype.itemsize for leaf in jax.tree.leaves(place))
    share = max(1, min(most, moved // size))
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct((share, *leaf.shape[1:]), leaf.dtype), place)


class _Leaving(NamedTuple):
    """One call's places on their way off the device: its leaves as they come home, and for each place this
    process keeps, its group and index in them, the host slots it goes to and what the prefix store names it,
    None where the store wants none of it."""

    leaves: list[HostCopy]
    kept: list[tuple[int, int, list[int], bytes | None]]

    @property
    def fills(self) -> set[tuple[int, int]]:
        """The host slots its places go to, `(group, slot)` each."""
        return {(group, slot) for group, _, slots, _ in self.kept for slot in slots}

    @property
    def home(self) -> bool:
        """Whether every leaf has come home, so taking it waits for nothing."""
        return all(leaf.landed for leaf in self.leaves)


class Places:
    """The host's side of the copies one device store of a server's makes, a paged pool's pages or its row
    states' entries (`kind`), as each step's seating owes them (`dew.inference.pages.Transfers`): the leaves
    each host slot holds, and what the prefix store `store` writes and has read. A process keeps its own
    groups' alone, `local` of the server's `groups`; a call moves `shapes` a group (`call_shapes`). A place
    copied out is read by the device before the step that gives it to another writes it, and comes home
    behind that step (`land`): a step that copies places back alone waits, for the slots it reads."""

    def __init__(self, kind: Kind, groups: int, local: Sequence[int], shapes: Variables,
                 store: PrefixStore | None) -> None:
        self.kind: Kind = kind
        self.groups = groups
        self.local = local
        self.shapes = shapes
        self.store = store
        self._slots: dict[tuple[int, int], list[np.ndarray]] = {}
        """Each host slot's leaves, by its group and its index in the group's tier."""
        self._owed: dict[int, Transfers] = {}
        """This process's copies of the step being prepared, by group."""
        self._leaving: deque[_Leaving] = deque()
        """The copies out no host slot holds yet, the oldest first."""

    def owed(self, transfers: Mapping[int, Transfers]) -> list[list[list[int]]]:
        """Take each local group's `transfers`, and say them as every process's calls take them: the
        `[group, place]` of each place copied out, then of each written back."""
        self._owed = dict(transfers)
        out = [[group, place] for group, moves in transfers.items()
               for place in dict.fromkeys((*moves.spills.values(), *(place for place, _ in moves.stores)))]
        back = [[group, place] for group, moves in transfers.items()
                for place in dict.fromkeys(place for _, place in moves.uploads)]
        return [out, back]

    def move(self, out: Sequence[tuple[int, int]], back: Sequence[tuple[int, int]], *,
             read: Callable[[np.ndarray], Variables], home: Callable[[list[jax.Array]], list[jax.Array]],
             write: Callable[[np.ndarray, Variables], None],
             placed: Callable[[list[np.ndarray]], list[jax.Array]]) -> None:
        """Make the copies every process said (`owed`): each place `out` of its group's part read off the
        device (`read`) and sent `home`, for its host slots and the prefix store (`land`), then each one
        `back` written (`write`) from its host slot or what the store read, a call's places at a time
        (`shapes`), so one program of each serves every step. `placed` lays this process's rows of them over
        the server's."""
        slots: dict[tuple[int, int], list[int]] = defaultdict(list)
        digests: dict[tuple[int, int], bytes] = {}
        for group, moves in self._owed.items():
            for slot, place in moves.spills.items():
                slots[group, place].append(slot)
            digests.update(((group, place), digest) for place, digest in moves.stores)
        share = jax.tree.leaves(self.shapes)[0].shape[0]

        def calls(moves: Sequence[tuple[int, int]]) -> Iterator[tuple[np.ndarray, list[list[int]]]]:
            """Each call's places, `[groups, share]`, and each group's own of them."""
            by_group = [[place for owner, place in moves if owner == group] for group in range(self.groups)]
            for start in range(0, max(map(len, by_group)), share):
                taken = [places[start:start + share] for places in by_group]
                indices = np.full((self.groups, share), DROPPED, np.int32)
                for group, places in enumerate(taken):
                    indices[group, :len(places)] = places
                yield indices, taken

        for indices, taken in calls(out):
            self._leaving.append(_Leaving(homeward(jax.tree.leaves(read(indices)), home), [
                (group, index, slots.get((group, place), []), digests.get((group, place)))
                for group in self.local for index, place in enumerate(taken[group])]))
        # The tier names a place's slot as its copy out is booked, so a copy back may read one an earlier
        # step's copy fills, or this step's: those land first. No copy out of this step's takes a slot a copy
        # back already reads (`HostTier.read`).
        if reading := {(group, source) for group, moves in self._owed.items() for source, _ in moves.uploads
                       if not isinstance(source, Entry)}:
            self.land(reading)
        sources: dict[tuple[int, int], list[np.ndarray]] = {}
        for group, moves in self._owed.items():
            for source, place in moves.uploads:
                leaves = source.leaves if isinstance(source, Entry) else self._slots[group, source]
                assert leaves is not None, "a prompt is seated over what the store read whole"
                sources[group, place] = leaves
        for indices, taken in calls(back):
            rows = [np.zeros((len(self.local), *leaf.shape), leaf.dtype)
                    for leaf in jax.tree.leaves(self.shapes)]
            for mine, group in enumerate(self.local):
                for index, place in enumerate(taken[group]):
                    for row, leaf in zip(rows, sources[group, place], strict=True):
                        row[mine, index] = leaf
            write(indices, jax.tree.unflatten(jax.tree.structure(self.shapes), placed(rows)))
        self._owed = {}

    def land(self, reading: Collection[tuple[int, int]] | None = None) -> None:
        """Put the places copied out that have come home in their host slots, and hand the prefix store its
        own, waiting for those still on their way: every one, or those alone that fill one of the slots
        `reading`, `(group, slot)` each. A slot keeps the last place sent to it, whichever lands first."""
        still: deque[_Leaving] = deque()
        for call in self._leaving:
            fills = call.fills
            if not (reading is None or call.home or not fills.isdisjoint(reading)):
                still.append(call)
                continue
            for earlier in still:
                for group, _, slots, _ in earlier.kept:
                    slots[:] = [slot for slot in slots if (group, slot) not in fills]
            arrays = [leaf.read() for leaf in call.leaves]
            for group, index, slots, digest in call.kept:
                held = [leaf[group, index].copy() for leaf in arrays]
                for slot in slots:
                    self._slots[group, slot] = held
                if self.store is not None and digest is not None:
                    self.store.put(self.kind, digest, held)
        self._leaving = still


def abstract(tree):
    """`tree` with each array its shape, dtype and placement alone (`jax.ShapeDtypeStruct`), its buffers freed
    where nothing else holds them (`Server.release`)."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(jnp.shape(leaf), jnp.result_type(leaf),
                                                          sharding=getattr(leaf, "sharding", None)), tree)


def held_by_all(compiled: Iterable[Iterable[Sequence[int]]]) -> set[Held]:
    """The steps every process has compiled, of what each says it has (`Held`)."""
    return set.intersection(*({Held(*step) for step in held} for held in compiled))
