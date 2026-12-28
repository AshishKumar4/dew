"""A checkpoint's arrays' digest, read on device without moving them to the host (`_digest`), which a
restore checks what it read against."""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Mapping, Sequence
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from dew._coordination import read_by_holders
from dew._hashing import fmix32
from dew.checkpoints._bank_rows import BankRows
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.nn.kernels.options import program

_SEEDS = (0x9E3779B9, 0x7F4A7C15)
"""The two multipliers `_marks` mixes a word's flat index by."""


def _word_type(width: int) -> type:
    """The unsigned type `_marks` reads `width`-byte elements as: their own width up to 2 bytes,
    32-bit words past it (an 8-byte element is two)."""
    return {1: np.uint8, 2: np.uint16}.get(width, np.uint32)


def _mixed(module, words, index, counted=None):
    """The two marks of 32-bit `words` at their flat positions `index`, in `module` (NumPy on the
    host, jax.numpy on the devices): each word mixed with its index times a seed (`fmix32`) and the
    words summed, wrapping, but those `counted`, where given, as 0."""
    def mark(seed: int):
        mixed = fmix32(words ^ (index * module.uint32(seed)))
        return module.sum(mixed if counted is None else mixed * counted, dtype=module.uint32)
    return module.stack([mark(seed) for seed in _SEEDS])


@functools.partial(program, static_argnums=(1, 2))
def _marks(leaves: list[jax.Array], own: tuple[tuple[int, ...], ...],
           rows: tuple[tuple[int, ...] | None, ...]) -> jax.Array:
    """Two 32-bit marks of each leaf's stored bits at their positions, `[leaves, 2]`, of its `own` shape's
    leading elements alone: a host table's own rows, which a placement holds padded (`HeldRows.own_shape`);
    or, where `rows` names the stored row each of a leaf's is (`BankRows`), of each stored row once.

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
            # Each row at the stored row's own place, one held again counted where it is held first.
            first = [row not in rows[:at] for at, row in enumerate(rows)]
            places, counted = (np.asarray(each, np.uint32).reshape(-1, *[1] * (bits.ndim - 1))
                               for each in (rows, first))
            return _mixed(jnp, bits, index + places * jnp.uint32(stride), counted)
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


def _digest(tree, rows: HeldRows = NO_TABLES, *, alone: bool = False, paths: DigestPaths | None = None,
            banks: Mapping[tuple[str, ...], BankRows] = MappingProxyType({})) -> str:
    """The SHA-256 of `tree`'s paths, shapes, dtypes and each leaf's marks (`_marks`), taken of the bytes as
    stored, whatever dtypes JAX allows now, each host table `rows` names at its own rows (`HeldRows`): one
    digest of a table however many devices held it padded. The device leaves are marked in one call a set of
    devices they sit on (a stage-local run's rows sit on their own stage's, `dew.training.stages`). A host
    array is marked on the host, so a float64 leaf restored with x64 off has the digest it was saved with. A
    device leaf in host memory is marked on the devices one leaf at a time, so no more than one is copied off
    the host at once. Every process of the job digests a tree together, but one a process holds `alone`, on
    its own devices, which it asks no other of. A leaf of `banks`, by its path's names, read by the rows each
    stage holds (`BankRows`), some by several stages, is digested as the bank it was read of, each row once at
    its own place."""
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
    held_of = [banks.get(rows.names(path)) for path, _ in flat]
    own = [bank.shape if bank is not None
           else rows.own_shape(rows.names(path), np.shape(leaf)) if rows.entries else np.shape(leaf)
           for (path, leaf), bank in zip(flat, held_of, strict=True)]
    # The plan: each set of devices' device-memory leaves marked in one call, each host-memory leaf alone.
    plan: list[tuple[frozenset, list[int], bool]] = []
    on_device: dict[frozenset, list[int]] = {}
    for index, (_, leaf) in enumerate(flat):
        if isinstance(leaf, jax.Array) and leaf.sharding.memory_kind in (None, "device"):
            on_device.setdefault(frozenset(leaf.sharding.device_set), []).append(index)
        elif isinstance(leaf, jax.Array):
            plan.append((frozenset(leaf.sharding.device_set), [index], True))
    plan = [(devices, indices, False) for devices, indices in on_device.items()] + plan
    # Each part's marks where its leaves are held, every process taking those it holds none of from one that
    # holds them, in one round where some part spans fewer than every process (a stage of one process's
    # devices, `dew.training.stages`): every process digests the tree alike.
    held = [_held_marks([flat[index][1] for index in indices], tuple(own[index] for index in indices),
                        tuple(None if (bank := held_of[index]) is None else bank.rows for index in indices),
                        pinned).tolist()
            if flat[indices[0]][1].sharding.addressable_devices else None for _, indices, pinned in plan]
    # A tree one process holds alone lies on its own devices, each part read here.
    reads = ([read for read in held if read is not None] if alone
             else read_by_holders(held, [devices for devices, _, _ in plan]))
    marks = {index: np.asarray(mark, np.uint32) for (_, indices, _), read in zip(plan, reads, strict=True)
             for index, mark in zip(indices, read, strict=True)}
    digest = hashlib.sha256()
    for index, (_, leaf) in enumerate(flat):
        if index not in marks:
            marks[index] = _host_marks(np.asarray(leaf)[tuple(slice(0, size) for size in own[index])])
        digest.update(f"{spelling[index]}|{own[index]}|{np.dtype(leaf.dtype)}|".encode())
        digest.update(marks[index].astype("<u4").tobytes())
    return digest.hexdigest()
