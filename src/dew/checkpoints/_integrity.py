"""A checkpoint's arrays' digest, read on device without moving them to the host (`_digest`), which a
restore checks what it read against."""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dew._coordination import read_by_holders
from dew._hashing import fmix32
from dew.checkpoints._bank_rows import ReadRows
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.distributed.regions import read_by
from dew.nn.kernels.options import program

_SEEDS = (0x9E3779B9, 0x7F4A7C15)
"""The two multipliers `_marks` mixes a word's flat index by."""


def _word_type(width: int) -> type:
    """The unsigned type `_marks` reads `width`-byte elements as: their own width up to 2 bytes,
    32-bit words past it (an 8-byte element is two)."""
    return {1: np.uint8, 2: np.uint16}.get(width, np.uint32)


def _mixed(module, words, index):
    """The two marks of 32-bit `words` at their flat positions `index`, in `module` (NumPy on the
    host, jax.numpy on the devices): each word mixed with its index times a seed (`fmix32`) and the
    words summed, wrapping, so a leaf's marks are its parts' summed."""
    return module.stack([module.sum(fmix32(words ^ (index * module.uint32(seed))), dtype=module.uint32)
                         for seed in _SEEDS])


@functools.partial(program, static_argnums=(1, 2))
def _marks(leaves: list[jax.Array], own: tuple[tuple[int, ...], ...],
           rows: tuple[tuple[int, ...] | None, ...]) -> jax.Array:
    """Two 32-bit marks of each leaf's stored bits at their positions, `[leaves, 2]`, of its `own` shape's
    leading elements alone: a host table's own rows, which a placement holds padded (`HeldRows.own_shape`);
    or, where `rows` names the stored row each of a leaf's is (`BankRows`), of those rows at their places.

    Each 32-bit word of a leaf's storage, in memory order (an 8-byte element
    is two, a narrower one is widened), is mixed with its flat index
    (murmur3's finalizer) and the words summed, so the marks are a function
    of the stored bytes alone, the same on every sharding and computed where
    the shards are. One call marks a whole collection, so a collection
    compiles once however many shapes it holds. `_host_marks` computes the
    same marks of a host array.
    """
    if not leaves:
        return jnp.zeros((0, 2), jnp.uint32)
    return jnp.stack([
        _leaf_marks(leaf if held is not None else leaf[tuple(slice(0, size) for size in shape)], held)
        for leaf, shape, held in zip(leaves, own, rows, strict=True)])


def _leaf_marks(leaf: jax.Array, rows: tuple[int, ...] | None = None) -> jax.Array:
    bits = leaf.astype(jnp.uint8) if leaf.dtype == jnp.bool_ else leaf
    # An 8-byte element becomes a trailing pair of 32-bit words.
    bits = jax.lax.bitcast_convert_type(bits, _word_type(np.dtype(bits.dtype).itemsize)).astype(jnp.uint32)
    index = jnp.zeros(bits.shape, jnp.uint32)
    stride = 1
    for axis in reversed(range(bits.ndim)):
        if axis == 0 and rows is not None:
            places = np.asarray(rows, np.uint32).reshape(-1, *[1] * (bits.ndim - 1))
            return _mixed(jnp, bits, index + places * jnp.uint32(stride))
        index = index + jax.lax.broadcasted_iota(jnp.uint32, bits.shape, axis) * jnp.uint32(stride)
        stride = stride * bits.shape[axis] % 2 ** 32
    return _mixed(jnp, bits, index)


def _host_marks(leaf: np.ndarray, chunk: int = 1 << 24) -> np.ndarray:
    """`_marks` of a host array, from its stored bytes, `chunk` words at a time: the same mixing
    (`_mixed`) on the host, so a leaf JAX does not hold as stored (float64 with x64 off) is marked
    from its bytes, and no more than a chunk's words are widened at once."""
    array = np.ascontiguousarray(leaf)
    if array.dtype == np.bool_:
        array = array.astype(np.uint8)
    words = array.reshape(-1).view(_word_type(array.dtype.itemsize))
    marks = np.zeros(2, np.uint32)
    with np.errstate(over="ignore"):
        for start in range(0, words.size, chunk):
            bits = words[start:start + chunk].astype(np.uint32)
            index = (np.arange(start, start + bits.size, dtype=np.uint64) & 0xFFFFFFFF).astype(np.uint32)
            marks += _mixed(np, bits, index)
    return marks


def _held_marks(leaves: list[jax.Array], own: tuple[tuple[int, ...], ...],
                rows: tuple[tuple[int, ...] | None, ...], pinned: bool) -> np.ndarray:
    """`_marks` of `leaves` at their `own` shapes, or of the stored `rows` they hold, read from a device this
    process holds; a leaf in host memory brought to its devices' memory first, one at a time, so no more than
    one is copied off the host at once."""
    if pinned:
        (leaf,) = leaves
        leaves = [jax.device_put(leaf, leaf.sharding.with_memory_kind("device"))]
    return np.asarray(jax.device_get(_marks(leaves, own, rows).addressable_data(0)))


type DigestPaths = Sequence[tuple[Sequence[str], str]]
"""Orbax path components and the JAX spelling used at save, in the original pytree order."""


def digest_paths(tree) -> DigestPaths:
    """Record the order and key types a template-free read cannot recover from Orbax's mappings."""
    return [(HeldRows.names(path), jax.tree_util.keystr(path))
            for path, _ in jax.tree_util.tree_leaves_with_path(tree)]


def _digest(tree, rows: HeldRows = NO_TABLES, *, alone: bool = False, paths: DigestPaths | None = None
            ) -> str:
    """The SHA-256 of `tree`'s paths, shapes, dtypes and each leaf's marks (`_marks`), taken of the bytes as
    stored, whatever dtypes JAX allows now, each host table `rows` names at its own rows (`HeldRows`): one
    digest of a table however many devices held it padded. The device leaves are marked in one call for each
    reader their placements need (`read_by`: a stage-local run's rows sit on their own stage's devices,
    `dew.training.stages`, and no one program reads rows lying on the same devices in two orders, or on two
    Explicit meshes of them). A host array is marked on the host, so a float64 leaf restored with x64 off has
    the digest it was saved with. A device leaf in host memory is marked on the devices one leaf at a time,
    so no more than one is copied off the host at once. Every process of the job digests a tree together, but
    one a process holds `alone`, on its own devices, which it asks no other of. A bank read by where its rows
    are placed (`ReadRows`) is digested as the bank it was read of, each of its arrays' rows at their own
    places in it."""
    flat = jax.tree_util.tree_leaves_with_path(tree)
    if paths is None:
        spelling = [jax.tree_util.keystr(path) for path, _ in flat]
    else:
        by_name = {rows.names(path): (path, leaf) for path, leaf in flat}
        keys = [tuple(names) for names, _ in paths]
        if len(keys) != len(flat) or len(set(keys)) != len(flat) or set(keys) != by_name.keys():
            raise ValueError("the frozen collection differs from its recorded digest paths")
        flat = [by_name[key] for key in keys]
        spelling = [name for _, name in paths]
    own = [rows.own_shape(rows.names(path), np.shape(leaf))
           if rows.entries and not isinstance(leaf, ReadRows) else np.shape(leaf) for path, leaf in flat]
    # Each array to mark: its leaf's index, and the stored row each of its rows is, where it holds some alone.
    pieces: list[tuple[int, jax.Array, tuple[int, ...] | None]] = []
    for index, (_, leaf) in enumerate(flat):
        if isinstance(leaf, ReadRows) and leaf.bank.shared:
            pieces.append((index, leaf.arrays[0], None))
        elif isinstance(leaf, ReadRows):
            pieces += [(index, array, group.rows)
                       for group, array in zip(leaf.bank.groups, leaf.arrays, strict=True)]
        elif isinstance(leaf, jax.Array):
            pieces.append((index, leaf, None))
    # The plan: the device-memory arrays one program reads (`read_by`) marked in one call, each host-memory
    # array alone, beside the devices they lie on.
    plan: list[tuple[tuple, list[int], bool]] = []
    on_device: dict[tuple, list[int]] = {}
    for place, (_, array, _) in enumerate(pieces):
        reader = read_by(array.sharding)
        if array.sharding.memory_kind in (None, "device"):
            on_device.setdefault(reader, []).append(place)
        else:
            plan.append((reader[0], [place], True))
    plan = [(devices, places, False) for (devices, _), places in on_device.items()] + plan
    # Each part's marks where its leaves are held, every process taking those it holds none of from one that
    # holds them, in one round where some part spans fewer than every process (a stage of one process's
    # devices, `dew.training.stages`): every process digests the tree alike.
    held = [_held_marks([pieces[place][1] for place in places],
                        tuple(own[pieces[place][0]] for place in places),
                        tuple(pieces[place][2] for place in places), pinned).tolist()
            if pieces[places[0]][1].sharding.addressable_devices else None for _, places, pinned in plan]
    # A tree one process holds alone lies on its own devices, each part read here.
    reads = ([read for read in held if read is not None] if alone
             else read_by_holders(held, [devices for devices, _, _ in plan]))
    marks: dict[int, np.ndarray] = {}
    for (_, places, _), read in zip(plan, reads, strict=True):
        for place, mark in zip(places, read, strict=True):
            index = pieces[place][0]
            marks[index] = marks.get(index, np.zeros(2, np.uint32)) + np.asarray(mark, np.uint32)
    digest = hashlib.sha256()
    for index, (_, leaf) in enumerate(flat):
        if index not in marks:
            marks[index] = _host_marks(np.asarray(leaf)[tuple(slice(0, size) for size in own[index])])
        digest.update(f"{spelling[index]}|{own[index]}|{np.dtype(leaf.dtype)}|".encode())
        digest.update(marks[index].astype("<u4").tobytes())
    return digest.hexdigest()
