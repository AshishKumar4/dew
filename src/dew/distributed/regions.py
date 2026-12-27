"""The parts of an array its placements hold (`Region`), and the moves made of them: which part each device
holds (`regions`), whether each process's devices already hold all another placement puts on them
(`held_where_placed`), and a part made on the host from the parts at hand (`joined`), zeros where none holds
it, as a table padded past its own rows holds them. A move of arrays between meshes (`moved`: a server's
weights and rows, a reload's) and a host table's padding or cut to a placement's rows
(`dew.distributed.held_rows.padded_leaf`) read them alike: each makes its shards of the parts its own devices
hold, the rest sent device to device from the processes that hold it (rows 19597, 19766)."""

from __future__ import annotations

import contextlib
import functools
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import (
    AbstractMesh,
    AxisType,
    Mesh,
    NamedSharding,
    PartitionSpec,
    Sharding,
    make_single_device_sharding,
)

from dew._coordination import agreed, from_every_process, participants
from dew.collective import collective_host

if TYPE_CHECKING:
    from jaxlib._jax import Device

type Region = tuple[tuple[int, int], ...]
"""A part of an array: where it begins and ends along each axis."""


def bounds(index: tuple[slice, ...] | None, shape: tuple[int, ...]) -> Region:
    """The region of a shard, or the whole array when no index is given."""
    if index is None:
        return tuple((0, extent) for extent in shape)
    return tuple(along.indices(extent)[:2] for along, extent in zip(index, shape, strict=True))


def regions(sharding: Sharding, shape: tuple[int, ...]) -> dict[Device, Region]:
    """The part of an array of `shape` each device of `sharding` holds."""
    return {device: bounds(index, shape) for device, index in sharding.devices_indices_map(shape).items()}


@functools.cache
def sources(sharding: Sharding, shape: tuple[int, ...], ranks: tuple[int, ...],
            leading: Region = ()) -> dict[Device, Region]:
    """Senders on the participating ranks. Only shards intersecting the requested rows
    need a replica here. Their bounds remain in the original bank's coordinates."""
    parts = regions(sharding, shape)
    here = {device: part for device, part in parts.items() if device.process_index in ranks}
    absent = set(parts.values()) - set(here.values())
    if any(size(shared(leading, part[:len(leading)])) for part in absent):
        raise ValueError(f"the participating processes need remote shards of an array of {list(shape)}; "
                         "supply a complete copy or include its holders")
    return here


def row_region(index: tuple[int, ...]) -> Region:
    """The leading coordinates of one row selected from a bank."""
    return tuple((i, i + 1) for i in index)


def shared(one: Region, other: Region) -> Region:
    """What two parts of an array share, an axis along which they meet nowhere empty."""
    return tuple((max(begins), max(*begins, min(ends)))
                 for begins, ends in (zip(*bounds, strict=True) for bounds in zip(one, other, strict=True)))


def size(region: Region) -> int:
    """The elements `region` holds."""
    return math.prod(end - begin for begin, end in region)


@functools.cache
def held_where_placed(lies: Sharding, held: tuple[int, ...], target: Sharding,
                      shape: tuple[int, ...]) -> bool:
    """Whether each process's devices hold, of an array of `held` placed by `lies`, all that `target` places
    on that process's devices of one of `shape`: its own elements alone, an array padded past them (a table's
    rows past its own, zeros) or cut there. The distinct parts a sharding makes of an array meet nowhere, so a
    part is held where what it shares with them adds up to it. Read off the whole placements, every process
    finds the same."""
    whole = bounds(None, held)
    parts: defaultdict[int, set[Region]] = defaultdict(set)
    for device, region in regions(lies, held).items():
        parts[device.process_index].add(region)
    needed = {(device.process_index, shared(region, whole))
              for device, region in regions(target, shape).items()}
    return all(sum(size(shared(part, region)) for part in parts[process]) == size(region)
               for process, region in needed)


def joined(parts: Mapping[Region, jax.Array | np.ndarray], region: Region, dtype) -> np.ndarray:
    """The part `region` of an array on the host in `dtype`, made of the `parts` of it at hand, zeros where
    none holds it (a padded table's rows past its own), each part read off its own buffer (`host_read`)."""
    made = np.zeros([end - begin for begin, end in region], dtype)
    deposit(made, region, parts)
    return made


def deposit(made: np.ndarray, region: Region, parts: Mapping[Region, jax.Array | np.ndarray], *,
            scale: float = 1.0) -> None:
    """Write the intersection of `parts` and this host shard directly into its final storage."""
    for held, values in parts.items():
        meet = shared(held, region)
        if size(meet):
            source = host_read(values)[_within(meet, held)]
            target = _within(meet, region)
            if scale == 1.0:
                made[target] = source
            else:
                np.multiply(source, scale, out=made[target], dtype=made.dtype)


def joined_on(parts: Mapping[Region, jax.Array | np.ndarray], region: Region, dtype,
              device: Device) -> jax.Array:
    """The part `region` of an array made on `device` in `dtype`, of the `parts` of it at hand, zeros where
    none holds it: each part's meeting slice moved to `device` and set in place there, none read home
    (`joined`'s host copy, row 19920: a serving shard wider than the training FSDP shards round-tripped the
    weights through host memory)."""
    made = jnp.zeros([end - begin for begin, end in region], dtype, device=device)
    for held, values in parts.items():
        meet = shared(held, region)
        if size(meet):
            made = made.at[_within(meet, region)].set(
                jax.device_put(values[_within(meet, held)], device).astype(dtype))
    return made


def host_read(values: jax.Array | np.ndarray) -> np.ndarray:
    """`values` (a host array, or one device's shard) on the host, a shard read through an array of its own
    over its buffer, so the copy goes with it: JAX keeps a read's host copy on the array it read
    (`ArrayImpl._npy_value`), beside a live table that array would be."""
    if not isinstance(values, jax.Array):
        return np.asarray(values)
    return np.asarray(jax.make_array_from_single_device_arrays(values.shape, values.sharding, [values]))


def in_order(sharding: Sharding) -> list[Device]:
    """`sharding`'s devices in the order a program over them runs in."""
    mesh = sharding.mesh if isinstance(sharding, NamedSharding) else None
    return list(mesh.devices.flat if isinstance(mesh, Mesh) else sharding.device_set)


def read_by(sharding: Sharding) -> tuple[tuple[Device, ...], Mesh | AbstractMesh | None]:
    """What one program reads arrays together by: their devices, in the order it runs over them, and the mesh
    of one with an Explicit axis, beside which JAX takes no array of another mesh."""
    mesh = sharding.mesh if isinstance(sharding, NamedSharding) else None
    explicit = mesh is not None and AxisType.Explicit in mesh.axis_types
    return tuple(in_order(sharding)), mesh if explicit else None


def local_source(leaf: jax.Array, *, present: bool) -> bool:
    """Whether every process has an independent whole value. A committed one-process
    mesh can instead be one global submesh with no shards on other ranks. Agree before
    comparing it with the target, which may happen to coincide on one rank alone.
    A server has already established that a shard is present on every participant.
    Its participants can be a strict subset of the pool, even a single process."""
    if present:
        return leaf.is_fully_addressable
    if jax.process_count() == 1 or not leaf.committed:
        return True
    return _within_one_process(leaf.sharding) and all(from_every_process(leaf.is_fully_addressable))


def moved[T](tree: T, sharding: Sharding | Callable[[jax.Array], Sharding], *, phase: str,
             borrowed: bool = True, present: bool = False) -> T:
    """`tree` placed by `sharding`, one for every leaf or each leaf's; a leaf that lies so already, where one
    program reads it beside the others (`read_by`), as it is. Within one process's devices, or between two
    orders of the same ones, JAX moves it (`jax.device_put`). Between other meshes over several processes
    each process makes its shards of those it holds, where every one holds all it needs
    (`held_where_placed`), nothing sent between them; else each process's shards made of those it holds and
    of the rest, which devices of other processes send its devices (`_exchanged`, row 19766), no array
    gathered whole. Without `borrowed`, no leaf moved shares a buffer with the one it was, on a device both
    placements hold."""
    leaves, structure = jax.tree.flatten(tree)
    targets = [sharding if isinstance(sharding, Sharding) else sharding(leaf) for leaf in leaves]
    local = [local_source(leaf, present=present) for leaf in leaves]
    moving = [index for index, (leaf, target) in enumerate(zip(leaves, targets, strict=True))
              if not borrowed or not leaf.sharding.is_equivalent_to(target, leaf.ndim)
              or read_by(leaf.sharding) != read_by(target)]
    if not moving:
        return tree
    placed, direct, parts = list(leaves), [], []
    for index in moving:
        leaf, target = leaves[index], targets[index]
        # Read off the whole placements, so every process that moves the leaf takes the same way.
        by_jax = (_within_one_process(leaf.sharding, target)
                  or leaf.sharding.device_set == target.device_set)
        (direct if by_jax else parts).append(index)
    arrived = jax.device_put([leaves[index] for index in direct], [targets[index] for index in direct],
                             may_alias=None if borrowed else False)
    for index, leaf in zip(direct, arrived, strict=True):
        placed[index] = leaf
    # Under none of the caller's meshes: the parts lie on one device each, and an exchange on a mesh of its
    # own, where JAX refuses an array on other devices than the mesh its context holds.
    with jax.set_mesh(None):
        for index in parts:
            placed[index] = _placed_here(leaves[index], targets[index], borrowed=borrowed,
                                         local=local[index], phase=phase)
    return jax.tree.unflatten(structure, placed)


def on_every_host(held: Sequence[jax.Array | np.ndarray], *, phase: str) -> Sequence[np.ndarray]:
    """`held` on this process's host: where some array lies over several processes, each gathered to every
    one's (`collective_host`, every process calling it), under the mesh the arrays lie on, whatever mesh the
    caller traces under; else each read off the one process's devices it lies on."""
    arrays = [leaf for leaf in held if isinstance(leaf, jax.Array)]
    if all(_within_one_process(leaf.sharding) for leaf in arrays):
        return [np.asarray(leaf) for leaf in held]
    # A process's own arrays lie on no mesh.
    meshes = [leaf.sharding.mesh for leaf in arrays if isinstance(leaf.sharding, NamedSharding)
              and isinstance(leaf.sharding.mesh, Mesh)]
    with jax.set_mesh(meshes[0]) if meshes else contextlib.nullcontext():
        return [np.asarray(leaf) for leaf in collective_host(held, phase=phase)]


def local_parts(leaf: jax.Array, target: Sharding, shape: tuple[int, ...], *,
                local: bool, phase: str, leading: Region = (),
                origin: tuple[int, ...] = ()) -> dict[Region, jax.Array]:
    """The source shards held here and only the pieces missing for this rank's destination.
    For a component of a concatenation, `origin` translates the source shard
    bounds along the destination axes. The bank selectors (`leading`) and
    offsets within a source shard remain in the source coordinates."""
    lies = sources(leaf.sharding, leaf.shape, participants(), leading)
    if origin:
        offset = (0,) * len(leading) + origin
        lies = {device: tuple((lo + start, hi + start)
                              for (lo, hi), start in zip(block, offset, strict=True))
                for device, block in lies.items()}
    parts = {lies[shard.device]: shard.data for shard in leaf.addressable_shards}
    if local or (not (leading or origin) and held_where_placed(leaf.sharding, leaf.shape, target, shape)):
        return parts
    there = {device: leading + part for device, part in regions(target, shape).items()}
    if moves := _moves(lies, there):
        with jax.set_mesh(None):
            parts.update(_exchanged(leaf, moves, target, phase=phase))
    return parts


def _exchanged(leaf: jax.Array, moves, target: Sharding, *, phase: str) -> dict[Region, jax.Array]:
    """The parts of `leaf` this process's devices of `target` need that no device of this process holds, each
    sent by a device of another process that holds it: in rounds over the devices of `target`'s platform, in
    each a device sending one part and taking one, each padded to the round's largest, by one `ppermute` of
    every device's one block (`_permute`), so no process holds more than its own devices' parts of the array.
    A part held on another platform (a CPU-owned run's, moved onto a GPU mesh) is sent by a device of
    `target`'s platform in its holder's process, copied there first, as one collective runs on one platform's
    devices alone (`_moves`; row 19828: one mesh held both platforms' devices). Read off the whole
    placements, every process plans the same rounds; each round's blocks agreed made (`phase`) before any
    process enters its collective, so a process that failed making its own ends every one."""
    from dew.nn.kernels.options import program

    devices = sorted({*(move[0] for move in moves), *target.device_set}, key=lambda device: device.id)
    order = {device: at for at, device in enumerate(devices)}
    mesh = Mesh(np.asarray(devices), ("moved",))
    lying = {shard.device: shard.data for shard in leaf.addressable_shards}
    sent: dict[Region, jax.Array] = {}
    while moves:
        sending, taking, round_, rest = set(), set(), [], []
        for move in moves:
            busy = move[0] in sending or move[1] in taking
            (rest if busy else round_).append(move)
            if not busy:
                sending.add(move[0])
                taking.add(move[1])
        moves = rest
        extent = tuple(max(end - begin for begin, end in bounds)
                       for bounds in zip(*(meet for _, _, _, meet, _ in round_), strict=True))
        by_sender = {sending: (part, meet, holder) for sending, _, part, meet, holder in round_}
        def made(by_sender=by_sender, extent=extent) -> jax.Array:
            blocks = []
            for device in mesh.local_devices:
                if device in by_sender:
                    part, meet, holder = by_sender[device]
                    source = lying[holder]
                    if leaf.sharding.memory_kind == "pinned_host":
                        source = host_read(source)
                    piece = jax.device_put(source[_within(meet, part)], device)
                    block = jnp.pad(piece, [(0, wide - length)
                                            for length, wide in zip(piece.shape, extent, strict=True)])
                else:
                    block = jnp.zeros(extent, leaf.dtype, device=device)
                blocks.append(block[None])
            laid = NamedSharding(mesh, PartitionSpec("moved"))
            return jax.block_until_ready(jax.make_array_from_single_device_arrays(
                (len(devices), *extent), laid, blocks, dtype=leaf.dtype))

        stacked = agreed(f"{phase}: the parts sent", made)
        pairs = tuple((order[sending], order[device]) for sending, device, *_ in round_)
        taken = {shard.device: shard.data
                 for shard in program(_permute, static_argnames=("pairs", "mesh"))(
                     stacked, pairs=pairs, mesh=mesh).addressable_shards}
        for _, device, _, meet, _ in round_:
            if device in taken:
                sent[meet] = taken[device][0][tuple(slice(0, end - begin) for begin, end in meet)]
    return sent


def _moves(lies: Mapping[Device, Region], there: Mapping[Device, Region]
           ) -> list[tuple[Device, Device, Region, Region, Device]]:
    """Each part of an array a device `there` needs that no device of its process holds where it `lies`
    (`regions`'): its sender, that device, the part, what of it the device needs, and its holder. The
    sender is a device of the platform `there` lies on, the holder where it is one, else its process's
    first device of that platform `there` holds, else `jax.devices`', to which the part is copied (a CPU-owned
    run's part moved onto a GPU mesh), as one collective runs on one platform's devices alone (row 19828)."""
    platform = next(iter(there)).platform
    holders: defaultdict[Region, list[Device]] = defaultdict(list)
    for device, region in lies.items():
        holders[region].append(device)
    placed = sorted(there, key=lambda device: device.id)

    def sender(holder: Device) -> Device:
        if holder.platform == platform:
            return holder
        # The platform's devices of the pool asked for only where `there` holds none in the holder's process.
        return next(device for devices in (lambda: placed, lambda: jax.devices(platform))
                    for device in devices() if device.process_index == holder.process_index)

    return [(sender(holding[0]), device, part, meet, holding[0])
            for device, region in there.items() for part, holding in holders.items()
            if size(meet := shared(part, region))
            and not any(holder.process_index == device.process_index for holder in holding)]


def _permute(blocks: jax.Array, *, pairs: tuple[tuple[int, int], ...], mesh: Mesh) -> jax.Array:
    """`blocks`, one a device of `mesh`, each sent along `pairs` of their positions."""
    return jax.shard_map(lambda block: jax.lax.ppermute(block, "moved", pairs), mesh=mesh,
                         in_specs=PartitionSpec("moved"), out_specs=PartitionSpec("moved"))(blocks)


def _within(part: Region, whole: Region) -> tuple[slice, ...]:
    """`part`'s place in `whole`, a part of an array that holds it, as slices of `whole`'s own array."""
    return tuple(slice(begin - first, end - first)
                 for (begin, end), (first, _) in zip(part, whole, strict=True))


@functools.cache
def _within_one_process(*placements: Sharding) -> bool:
    """Whether one process's devices hold every one of `placements`."""
    return len({device.process_index for placement in placements for device in placement.device_set}) == 1


def _placed_here(leaf: jax.Array, target: Sharding, *, borrowed: bool, local: bool, phase: str,
                 index: tuple[int, ...] = ()) -> jax.Array:
    """`leaf` placed by `target`, each of this process's shards copied from the device that holds that part
    of it, or joined from the parts its devices hold (`held_where_placed`) and those other processes'
    devices `sent` them (`_exchanged`), on the device it lands on (`joined_on`) or, landing in host memory,
    on the host (`joined`); one on the device that holds its part already is that buffer, where
    `borrowed`."""
    shape = leaf.shape[len(index):]
    there = regions(target, shape)
    leading = row_region(index)
    held = local_parts(leaf, target, shape, local=local, phase=phase, leading=leading)
    parts: dict[Region, jax.Array | np.ndarray] = {**held}
    placed = []
    for device in target.addressable_devices_indices_map(shape):
        region = leading + there[device]
        if region not in parts:
            # Made on its accelerator where it lands in the device's own memory, on the host where it lands
            # there (a host array's, a CPU device's).
            kind = target.memory_kind
            on_device = device.platform != "cpu" and kind in (None, device.default_memory().kind)
            parts[region] = (joined_on(held, region, leaf.dtype, device) if on_device
                             else joined(held, region, leaf.dtype))
        part = parts[region]
        if index:
            part = part.reshape(part.shape[len(index):])
        placed.append(jax.device_put(part, make_single_device_sharding(
            device, memory_kind=target.memory_kind), may_alias=None if borrowed else False))
    return jax.make_array_from_single_device_arrays(shape, target, placed, dtype=leaf.dtype)
