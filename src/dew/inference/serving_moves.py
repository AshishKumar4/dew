"""What a server's arrays do between its processes and meshes: whose groups a process seats and reads, a
step's draws read back on the host, weights and rows moved onto another mesh, and the padded pairs its
movers take (`dew.inference.serving.Server`)."""

from collections.abc import Callable, Sequence

import jax
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from dew.batch import Variables
from dew.collective import collective_host
from dew.nn.scatter import DROPPED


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


def on_mesh(variables: Variables, mesh: Mesh) -> Variables:
    """`variables` placed on `mesh` as they lie on their own, each leaf's partition spec kept: a copy of a
    server's weights on its prefill mesh. A leaf on one device is replicated."""
    return moved(variables, lambda leaf: NamedSharding(
        mesh, leaf.sharding.spec if isinstance(leaf.sharding, NamedSharding) else P()),
        phase="weights to the prefill mesh")


def moved[T](tree: T, sharding: jax.sharding.Sharding | Callable[[jax.Array], jax.sharding.Sharding], *,
             phase: str) -> T:
    """`tree` placed by `sharding`, one for every leaf or each leaf's, a leaf placed so already as it is:
    where JAX moves it between the device sets (`jax.device_put`, every array within this process's
    devices); between meshes over several processes, each leaf gathered to every process's host
    (`collective_host`, every process calling it) and each process's shards made of it. JAX moves some
    such arrays directly (matching shard layouts over a supported transport); this gather serves every
    placement until a two-slice witness qualifies that arm."""
    leaves, structure = jax.tree.flatten(tree)
    targets = [sharding if isinstance(sharding, jax.sharding.Sharding) else sharding(leaf) for leaf in leaves]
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
