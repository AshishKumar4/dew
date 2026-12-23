"""The parts of an array its placements hold (`Region`), and the moves made of them: which part each device
holds (`regions`), whether each process's devices already hold all another placement puts on them
(`held_where_placed`), and a part made on the host from the parts at hand (`joined`), zeros where none holds
it, as a table padded past its own rows holds them. A move of arrays between meshes (`moved`: a server's
weights and rows, a reload's) and a host table's padding or cut to a placement's rows
(`dew.distributed.held_rows.padded_leaf`) read them alike: each makes its shards of the parts its own devices
hold, and gathers a leaf to every host only where some process holds less than its new shards read (row
19597)."""

from __future__ import annotations

import contextlib
import functools
import math
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import numpy as np
from jax.experimental.layout import Format, Layout
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, Sharding, make_single_device_sharding

from dew.collective import collective_host

if TYPE_CHECKING:
    from jaxlib._jax import Device

type Region = tuple[tuple[int, int], ...]
"""A part of an array: where it begins and ends along each axis."""


def regions(sharding: Sharding, shape: tuple[int, ...]) -> dict[Device, Region]:
    """The part of an array of `shape` each device of `sharding` holds."""
    return {device: tuple(along.indices(extent)[:2] for along, extent in zip(index, shape, strict=True))
            for device, index in sharding.devices_indices_map(shape).items()}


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
    whole = tuple((0, extent) for extent in held)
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
    def within(part: Region, whole: Region) -> tuple[slice, ...]:
        return tuple(slice(begin - first, end - first)
                     for (begin, end), (first, _) in zip(part, whole, strict=True))

    made = np.zeros([end - begin for begin, end in region], dtype)
    for held, values in parts.items():
        meet = shared(held, region)
        if size(meet):
            made[within(meet, region)] = host_read(values)[within(meet, held)]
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


def moved[T](tree: T, sharding: Sharding | Callable[[jax.Array], Sharding], *, phase: str,
             borrowed: bool = True) -> T:
    """`tree` placed by `sharding`, one for every leaf or each leaf's, in the default layout, which a program
    compiled for no other reads (a server lays its own weights out for its steps,
    `dew.inference.serving_kernel.parameter_formats`); a leaf that lies so already, where one program reads it
    beside the others (`read_by`), as it is. Within one process's devices, or between two orders of the same
    ones, JAX moves it (`jax.device_put`). Between other meshes over several processes each process makes its
    shards of those it holds, where every one holds all it needs (`held_where_placed`), nothing sent between
    them; else the leaf is gathered to every process's host (`on_every_host`, every process calling it) and
    its shards made of it. JAX moves some such arrays directly (matching shard layouts over a supported
    transport); the gather serves every placement until a two-slice witness qualifies that arm. Without
    `borrowed`, no leaf moved shares a buffer with the one it was, on a device both placements hold."""
    leaves, structure = jax.tree.flatten(tree)
    targets = [sharding if isinstance(sharding, Sharding) else sharding(leaf) for leaf in leaves]
    # A leaf placed as its target is, in the default layout, stays as it is: none of it moves, nor is gathered
    # to every host. Every process finds the same, its leaves' global placements its peers'.
    moving = [index for index, (leaf, target) in enumerate(zip(leaves, targets, strict=True))
              if _reordered(leaf.format.layout) or not leaf.sharding.is_equivalent_to(target, leaf.ndim)
              or read_by(leaf.sharding) != read_by(target)]
    if not moving:
        return tree
    placed, direct, crossing = list(leaves), [], []
    for index in moving:
        leaf, target = leaves[index], targets[index]
        # Read off the whole placements, so every process that moves the leaf takes the same way.
        by_jax = (_within_one_process(leaf.sharding, target)
                  or leaf.sharding.device_set == target.device_set)
        if not by_jax and not held_where_placed(leaf.sharding, leaf.shape, target, leaf.shape):
            crossing.append(index)
        elif _reordered(leaf.format.layout):
            # A copy between devices keeps the layout its source lies in: the default one is made first, a
            # leaf at a time, each gone once it has arrived.
            plain = jax.device_put(leaf, Format(None, leaf.sharding))
            placed[index] = jax.block_until_ready(
                jax.device_put(plain, target) if by_jax else _placed_here(plain, target, borrowed=True))
        elif by_jax:
            direct.append(index)
        else:
            placed[index] = _placed_here(leaf, target, borrowed=borrowed)
    arrived = jax.device_put([leaves[index] for index in direct], [targets[index] for index in direct],
                             may_alias=None if borrowed else False)
    for index, leaf in zip(direct, arrived, strict=True):
        placed[index] = leaf
    if crossing:
        home = on_every_host([leaves[index] for index in crossing], phase=phase)
        for index, value in zip(crossing, home, strict=True):
            placed[index] = jax.make_array_from_callback(
                value.shape, targets[index],
                lambda part, value=value: value[part] if borrowed else np.array(value[part]))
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


@functools.cache
def _within_one_process(*placements: Sharding) -> bool:
    """Whether one process's devices hold every one of `placements`."""
    return len({device.process_index for placement in placements for device in placement.device_set}) == 1


def _reordered(layout: Layout | None) -> bool:
    """Whether an array of `layout` lies with its axes in another order than their own."""
    return layout is not None and layout.major_to_minor != tuple(range(len(layout.major_to_minor)))


def _placed_here(leaf: jax.Array, target: Sharding, *, borrowed: bool) -> jax.Array:
    """`leaf` placed by `target`, each of this process's shards copied from the device that holds that part
    of it, or joined on the host from the parts its devices hold (`held_where_placed`); one on the device that
    holds its part already is that buffer, where `borrowed`."""
    lies, there = regions(leaf.sharding, leaf.shape), regions(target, leaf.shape)
    held = {lies[shard.device]: shard.data for shard in leaf.addressable_shards}
    parts: dict[Region, jax.Array | np.ndarray] = {**held}
    placed = []
    for device in target.addressable_devices_indices_map(leaf.shape):
        region = there[device]
        if region not in parts:
            parts[region] = joined(held, region, leaf.dtype)
        placed.append(jax.device_put(parts[region], make_single_device_sharding(
            device, memory_kind=target.memory_kind), may_alias=None if borrowed else False))
    return jax.make_array_from_single_device_arrays(leaf.shape, target, placed, dtype=leaf.dtype)
