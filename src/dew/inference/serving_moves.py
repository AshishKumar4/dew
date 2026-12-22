"""What a server's arrays do between its processes, its meshes and the host: whose groups a process seats and
reads, a step's draws read back on the host, weights and rows moved onto another mesh, the padded pairs its
movers take, and the copies its prefix cache's pages and row states make off the device and back (`Places`;
`dew.inference.serving.Server`)."""

import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P, Sharding, make_single_device_sharding

from dew.batch import Variables
from dew.collective import collective_host
from dew.distributed.held_rows import NO_TABLES, HeldRows, padded_leaf
from dew.inference.pages import Transfers
from dew.inference.prefix_store import Entry, Kind, PrefixStore
from dew.mesh import batch_axes, mesh_axes
from dew.nn.host_memory import on_host
from dew.nn.inputs import default_placement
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


def held_here(leaf: jax.Array) -> np.ndarray:
    """`leaf` on the host, the parts this process's devices hold filled in where its mesh spans several
    processes: a step's draws are read by the process whose rows drew them."""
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
    flat, structure = jax.tree_util.tree_flatten_with_path(variables)
    targets = [NamedSharding(mesh, leaf.sharding.spec if isinstance(leaf.sharding, NamedSharding) else P(),
                             memory_kind=leaf.sharding.memory_kind if on_host(leaf) else None)
               for _, leaf in flat]
    shapes = [_held_on(tables, tuple(parameter_path(path)), leaf.shape, target)
              for (path, leaf), target in zip(flat, targets, strict=True)]
    kept = [index for index, ((_, leaf), shape) in enumerate(zip(flat, shapes, strict=True))
            if shape == leaf.shape]
    placed = [leaf for _, leaf in flat]
    for index, leaf in zip(kept, moved([placed[index] for index in kept], [targets[index] for index in kept],
                                       phase="weights to the prefill mesh"), strict=True):
        placed[index] = leaf
    # In the tree's order, every process alike: a leaf other processes hold parts of is gathered
    # (`padded_leaf`).
    for index in sorted(set(range(len(flat))) - set(kept)):
        placed[index] = padded_leaf(placed[index], shapes[index], targets[index])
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


def moved[T](tree: T, sharding: jax.sharding.Sharding | T, *, phase: str) -> T:
    """`tree` placed by `sharding`, one for every leaf or a tree of each leaf's, a leaf placed so already as
    it is: where JAX moves it between the device sets (`jax.device_put`, every array within this process's
    devices); between meshes over several processes, each leaf gathered to every process's host
    (`collective_host`, every process calling it) and each process's shards made of it. JAX moves some
    such arrays directly (matching shard layouts over a supported transport); this gather serves every
    placement until a two-slice witness qualifies that arm."""
    leaves, structure = jax.tree.flatten(tree)
    targets = ([sharding] * len(leaves) if isinstance(sharding, jax.sharding.Sharding)
               else structure.flatten_up_to(sharding))
    # A leaf placed as its target is stays as it is: none of it moves, nor is gathered to every host. Every
    # process finds the same, its leaves' global placements its peers'.
    moving = [index for index, (leaf, target) in enumerate(zip(leaves, targets, strict=True))
              if not leaf.sharding.is_equivalent_to(target, leaf.ndim)]
    if not moving:
        return tree
    held, goals = [leaves[index] for index in moving], [targets[index] for index in moving]
    if all(leaf.is_fully_addressable and target.is_fully_addressable
           for leaf, target in zip(held, goals, strict=True)):
        arrived = jax.device_put(held, goals)
    else:
        # Gathered under the mesh the leaves lie on, whatever mesh the caller traces under.
        source = next(leaf.sharding.mesh for leaf in held if isinstance(leaf.sharding, NamedSharding))
        assert isinstance(source, Mesh), "an array's placed sharding names a concrete mesh"
        with jax.set_mesh(source):
            home = collective_host(held, phase=phase)
        arrived = [jax.make_array_from_callback(value.shape, target, lambda index, value=value: value[index])
                   for value, target in zip(home, goals, strict=True)]
    placed = list(leaves)
    for index, leaf in zip(moving, arrived, strict=True):
        placed[index] = leaf
    return jax.tree.unflatten(structure, placed)


def without(pairs: list[tuple[int, int]], entry: int) -> list[tuple[int, int]]:
    """`pairs` (slot, entry) but any keeping `entry`, which a later booking keeps instead."""
    return [(slot, kept) for slot, kept in pairs if kept != entry]


def padded(pairs: Sequence[tuple[int, int]], count: int, dropped: int) -> tuple[np.ndarray, np.ndarray]:
    """`pairs`' two columns, (slot, entry) each, padded to `count` rows, so one program serves every step:
    column `dropped`'s padding lies past every row (`DROPPED`), where the write drops it, the other's is 0."""
    columns = np.zeros((2, count), np.int32)
    columns[dropped] = DROPPED
    columns[:, :len(pairs)] = np.asarray(pairs, np.int32).T
    return columns[0], columns[1]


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

    def move(self, out: Sequence[tuple[int, int]], back: Sequence[tuple[int, int]], per: int, *,
             read: Callable[[np.ndarray], Variables], home: Callable[[Variables], Sequence[np.ndarray]],
             write: Callable[[np.ndarray, Variables], None], shapes: Variables,
             placed: Callable[[list[np.ndarray]], list[jax.Array]]) -> None:
        """Make the copies every process said (`owed`), of a store of `per` places a group: each place `out`
        read off the device (`read`, brought `home`) into its host slots and the prefix store, then each one
        `back` written (`write`) from its host slot or what the store read, a fixed number a call, so one
        program of each serves every step. `shapes` are a call's `share` places' as they are read, `placed`
        lays this process's rows of them over the server's."""
        slots: dict[tuple[int, int], list[int]] = defaultdict(list)
        digests: dict[tuple[int, int], bytes] = {}
        for group, moves in self._owed.items():
            for place, slot in moves.spills:
                slots[group, place].append(slot)
            digests.update(((group, place), digest) for place, digest in moves.stores)
        width = self.groups * self.share
        for start in range(0, len(out), width):
            batch = out[start:start + width]
            indices = np.zeros(width, np.int32)
            indices[:len(batch)] = [group * per + place for group, place in batch]
            leaves = home(read(indices))
            for index, (group, place) in enumerate(batch):
                if group in self.local:
                    held = [np.asarray(leaf)[index].copy() for leaf in leaves]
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
        by_group = [[place for owner, place in back if owner == group] for group in range(self.groups)]
        for start in range(0, max(map(len, by_group)), self.share):
            indices = np.full((self.groups, self.share), DROPPED, np.int32)
            rows = [np.zeros((len(self.local), *leaf.shape), leaf.dtype) for leaf in jax.tree.leaves(shapes)]
            for group, places in enumerate(by_group):
                for index, place in enumerate(places[start:start + self.share]):
                    indices[group, index] = group * per + place
                    if group in self.local:
                        for row, leaf in zip(rows, sources[group, place], strict=True):
                            row[self.local.index(group), index] = leaf
            write(indices, jax.tree.unflatten(jax.tree.structure(shapes), placed(rows)))
        self._owed = {}


def abstract(tree):
    """`tree` with each array its shape, dtype and placement alone (`jax.ShapeDtypeStruct`), its buffers freed
    where nothing else holds them (`Server.release`)."""
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(jnp.shape(leaf), jnp.result_type(leaf),
                                                          sharding=getattr(leaf, "sharding", None)), tree)


def held_by_all(compiled: Iterable[Iterable[Sequence[int]]]) -> set[tuple[int, int]]:
    """The steps every process has compiled, of what each says it has: the slots and tokens one reads and
    feeds a row."""
    return set.intersection(*({(slots, tokens) for slots, tokens in held} for held in compiled))
