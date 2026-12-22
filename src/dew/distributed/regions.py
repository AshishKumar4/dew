"""The parts of an array its placements hold (`Region`), and the moves made of them: which part each device
holds (`regions`), whether each process's devices already hold all another placement puts on them
(`held_where_placed`), and a part made on the host from the parts at hand (`joined`), zeros where none holds
it, as a table padded past its own rows holds them. A server's move of its weights between meshes
(`dew.inference.serving_moves.moved`) and a host table's padding or cut to a placement's rows
(`dew.distributed.held_rows.padded_leaf`) read them alike: each makes its shards of the parts its own devices
hold, and gathers a leaf to every host only where some process holds less than its new shards read (row
19597)."""

from __future__ import annotations

import functools
import math
from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING

import jax
import numpy as np
from jax.sharding import Sharding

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
