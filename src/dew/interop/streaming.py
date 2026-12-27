"""Translated checkpoint leaves that stay in the mapped file until a device reads them.

A loader that builds its whole tree on the host before placing it holds the
model once in anonymous memory, in FP32 by default, and a checkpoint larger
than the host does not load at all. A `SourceLeaf` is instead the recipe for
one leaf: the stored tensors it comes from (memory-mapped views), whether
their trailing pair of axes swaps (torch Linear `[out, in]` to Dense
`[in, out]`), whether they stack onto a leading expert axis, and the dtype
the leaf is kept in. `read(index)` builds only the part a device asks for,
and `dew.distributed.host.place_leaf` puts each part on its device before it
reads the next, so a process holds one device shard of one leaf at a time.

`WeightLayout` is the way back: which leaves one source tensor is built
from and how its storage is rebuilt, one tensor at a time.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.typing import DTypeLike

from dew._model_types import LAYER_SCALAR_COLLECTIONS
from dew.batch import Variables
from dew.collective import read_home
from dew.distributed.pages import evict
from dew.interop.unread import Stored, valued
from dew.interop.weights import across, swapped
from dew.nn import host_memory
from dew.nn.backbones.layer_names import StoredRow


@dataclass(frozen=True, eq=False)
class SourceLeaf:
    """One translated leaf, read from its stored tensors on demand.

    `members` holds one tensor, or with `stacked` one per expert in expert
    order. `transposed` swaps each member's last two axes. `dtype` is the
    storage the leaf is read into, which casts only the read part. A load
    without its weights holds `Unread` members, whose shapes it reads alone.
    """

    members: tuple[Stored, ...]
    dtype: np.dtype
    transposed: bool = False
    stacked: bool = False

    @staticmethod
    def stack(leaves: Sequence[SourceLeaf], name: str) -> SourceLeaf:
        """Stack single-tensor leaves onto a new leading axis, refusing leaves
        that disagree on shape, dtype or layout, as `np.stack` would."""
        first = leaves[0]
        disagree = sorted({(leaf.shape, str(leaf.dtype), leaf.transposed) for leaf in leaves})
        if len(disagree) != 1 or any(leaf.stacked for leaf in leaves):
            raise ValueError(f"{name} members disagree: {disagree}")
        return SourceLeaf(tuple(leaf.members[0] for leaf in leaves), first.dtype,
                          first.transposed, stacked=True)

    @property
    def _member_shape(self) -> tuple[int, ...]:
        shape = self.members[0].shape
        return (*shape[:-2], shape[-1], shape[-2]) if self.transposed else shape

    @property
    def shape(self) -> tuple[int, ...]:
        return (len(self.members), *self._member_shape) if self.stacked else self._member_shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    def reshape(self, shape: tuple[int, ...]) -> SourceLeaf:
        """Split or join native axes as views, without reading or casting their stored bytes.

        Stacked members retain their leading expert axis. NumPy's `copy=False` refuses a reshape
        that needs a rearrangement rather than a view; each later read still builds only its shard.
        """
        if shape == self.shape:
            return self
        member_shape = shape
        if self.stacked:
            if not shape or shape[0] != len(self.members):
                raise ValueError("a stacked source view keeps its leading expert axis")
            member_shape = shape[1:]
        members = tuple(np.reshape(member.swapaxes(-1, -2) if self.transposed else member,
                                   member_shape, copy=False) for member in self.members)
        return SourceLeaf(members, self.dtype, stacked=self.stacked)

    def _member(self, member: Stored, index: tuple[slice, ...], out: np.ndarray | None = None) -> np.ndarray:
        """One member's values at `index` of its view, C-ordered in `dtype`, written into `out` where given:
        read and cast in the stored layout, which is contiguous, then
        swapped in tiles (`swapped`) where the leaf is transposed."""
        if self.transposed:
            index = (*index, *(slice(None) for _ in range(member.ndim - len(index))))
            stored = (*index[:-2], index[-1], index[-2])
            return swapped(np.asarray(member[stored]), self.dtype, out)
        if out is None:
            return np.asarray(member[index], dtype=self.dtype, order="C")
        out[...] = np.asarray(member[index])
        return out

    def _stacked(self, members: Sequence[Stored], index: tuple[slice, ...]) -> np.ndarray:
        """`members`' values at `index` of each one's view, on a leading axis: read at once (`across`), each
        straight into its place."""
        shape = np.broadcast_to(np.empty(()), self._member_shape)[index].shape
        out = np.empty((len(members), *shape), self.dtype)
        across(lambda at: self._member(members[at], index, out[at, ...]), len(members))
        return out

    def read(self, index: tuple[slice, ...] | None = None) -> np.ndarray:
        """The leaf's values at `index` (None: all of it), C-ordered in `dtype`.

        A read of the whole of a leaf that needs no cast and no transpose
        returns the stored view itself, so a checkpoint kept in its own
        dtype borrows the mapped bytes rather than copying them.
        """
        index = () if index is None else index
        if not self.stacked:
            return self._member(self.members[0], index)
        experts, rest = (index[0], index[1:]) if index else (slice(None), ())
        return self._stacked(self.members[experts], rest)

    @property
    def stored(self) -> np.dtype:
        """The dtype its stored tensors keep, which a read in it casts nothing; where its members keep
        several (a bank of experts kept in bfloat16 and float32), the one it is read in."""
        kept = {np.dtype(member.dtype) for member in self.members}
        return kept.pop() if len(kept) == 1 else self.dtype

    def astype(self, dtype: np.dtype) -> SourceLeaf:
        """The leaf read into `dtype`, which casts only the read part."""
        return replace(self, dtype=np.dtype(dtype))

    def release(self) -> None:
        """Give back the mapped pages the reads faulted in."""
        for member in self.members:
            # An `Unread` member maps no pages.
            if valued(member):
                evict(member)


type LazyTree = dict[str, Stored | SourceLeaf | LazyTree]
"""A variables collection whose leaves are stored arrays or `SourceLeaf` recipes."""


def materialize(tree: LazyTree) -> LazyTree:
    """Read every `SourceLeaf` of `tree` whole, leaving arrays as they are."""
    return {name: (materialize(value) if isinstance(value, dict)
                   else value.read() if isinstance(value, SourceLeaf) else value)
            for name, value in tree.items()}


def cast_as_read(values: Variables, dtype: DTypeLike | None) -> Variables:
    """An export's tree at the requested storage precision (`Storage`), cast where it lies only as
    it is read, so no device holds a second copy of the model (`StoredRow`, of a leaf its whole; `Deferred`),
    and not at all where an encoder reads it (`as_held`). A packed leaf decodes as it does, exactly, which its
    source's format encodes back (`dew.quantization.deferred_packed`)."""
    from dew.quantization import PackedDecode

    from .weights import Storage

    storage = Storage.asked(dtype)
    if storage is None:
        return values

    def cast(path, leaf):
        packed = isinstance(leaf.bank if isinstance(leaf, StoredRow) else leaf, PackedDecode)
        if packed or not jnp.issubdtype(leaf.dtype, jnp.floating):
            return leaf
        target = storage.leaf(path, np.dtype(leaf.dtype))
        if leaf.dtype == target:
            return leaf
        return (StoredRow(leaf, ()) if isinstance(leaf, jax.Array | np.ndarray) else leaf).sent_as(target)
    return jax.tree_util.tree_map_with_path(cast, values)


@runtime_checkable
class HostArray(Protocol):
    """A leaf built on the host as it is read (`np.asarray`), its shape and dtype known before: a layer's
    row of a bank (`dew.nn.backbones.layer_names.StoredRow`), read home as it is written, or what an export
    makes of a leaf as it writes it (`Deferred`: a DEX layer's folded output projection, a packed row's
    member, an adapter's merge)."""

    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def dtype(self) -> np.dtype: ...

    def __array__(self, dtype=None, copy=None) -> np.ndarray: ...


@runtime_checkable
class _Slices(HostArray, Protocol):
    """A bank that can give one expert before its host read."""

    def __getitem__(self, index: int, /) -> HostArray: ...


@dataclass(frozen=True)
class WeightLayout:
    """Holds an existing source tensor's location and reversible storage layout.

    `expert_index` is the expert a per-expert source tensor holds. The
    loader stacks those tensors onto an expert dimension
    (`hf_decoders._stack_experts`), so one stacked leaf answers for every
    expert of a layer and the index says which slice this tensor is.

    `dtype` is the width the source stores this tensor in where that is
    not its leaf's: DeepSeek V4's token-to-expert table is int64 on disk
    and int32 in the collection, and the export writes back what the
    checkpoint held.

    `padded` is the length a 1-D source tensor stores past its leaf's, as
    zeros, for the names its family declares (`DecoderFamily.zero_padded`):
    Kimi K3 ships each KDA layer's `A_log` for 96 heads padded to 128
    entries. The family's prepare step checks and trims the tail, and export
    writes the zeros back.


    `chunks` interleaves the leaves concatenated on `concatenate` in that
    many equal runs, each holding its share of every leaf in turn
    (`decoder_parts.Packed.chunks`).
    """

    name: str
    paths: tuple[tuple[str, ...], ...]
    shape: tuple[int, ...]
    transpose: tuple[int, ...] | None = None
    concatenate: int | None = None
    expert_index: int | None = None
    dtype: np.dtype | None = None
    padded: int | None = None
    chunks: int | None = None

    def _leaf(self, variables: Mapping[str, object], path: tuple[str, ...],
              scalar_mode: str | None) -> np.ndarray | jax.Array | HostArray:
        if path[-1] == "layer_scalar":
            if scalar_mode not in LAYER_SCALAR_COLLECTIONS:
                raise ValueError("layer_scalar export requires an explicit model mode")
            path = (LAYER_SCALAR_COLLECTIONS[scalar_mode], *path[1:])
        node: object = variables
        for part in path:
            if not isinstance(node, Mapping):
                raise ValueError(f"parameter path {path} does not traverse a mapping")
            node = node[part]
        if not isinstance(node, (np.ndarray, jax.Array, HostArray)):
            raise ValueError(
                f"{self.name} reads {path}, which holds {type(node).__name__} rather than an array"
            )
        return node

    def stored_dtype(self, variables: Mapping[str, object], scalar_mode: str | None = None) -> np.dtype:
        """The dtype `export` writes, read from the leaf without copying it."""
        if self.dtype is not None:
            return np.dtype(self.dtype)
        return np.dtype(self._leaf(variables, self.paths[0], scalar_mode).dtype)

    def _leaves(self, variables: Mapping[str, object], scalar_mode: str | None):
        leaves = []
        for path in self.paths:
            node = self._leaf(variables, path, scalar_mode)
            if self.expert_index is not None:
                # Slice the expert where the leaf lives. One stacked leaf
                # answers for E source tensors, so copying it to the host
                # per tensor would move the whole stack E times.
                if not isinstance(node, (jax.Array, np.ndarray)) and not isinstance(node, _Slices):
                    node = np.asarray(node)  # A deferred transform may need its whole input.
                if not node.shape or not 0 <= self.expert_index < node.shape[0]:
                    raise ValueError(
                        f"{self.name} is expert {self.expert_index} of {path}, which "
                        f"holds {node.shape}")
                node = node[self.expert_index]
            leaves.append(node)
        return leaves

    def _source(self, leaves, *, on_host: bool):
        xp = np if on_host else jnp
        # A leaf spanning a pool's processes is read home by the pool together where it reads them so.
        arrays = [read_home(leaf) if on_host else jnp.asarray(leaf) for leaf in leaves]
        if self.concatenate is None:
            value = arrays[0]
        elif self.chunks is None:
            value = xp.concatenate(arrays, axis=self.concatenate)
        else:
            axis = self.concatenate % arrays[0].ndim
            runs = [array.reshape(*array.shape[:axis], self.chunks, -1, *array.shape[axis + 1:])
                    for array in arrays]
            value = xp.concatenate(runs, axis=axis + 1)
            value = value.reshape(*value.shape[:axis], -1, *value.shape[axis + 2:])
        if self.transpose is not None:
            value = value.transpose(self.transpose)
        if self.padded is not None:
            value = xp.pad(value, (0, self.padded - value.shape[0]))
        if value.size != math.prod(self.shape):
            raise ValueError(
                f"{self.name} assembles {value.shape} from {self.paths}, which does not "
                f"fill the source's {self.shape}")
        return value.reshape(self.shape)

    def source_array(self, variables: Mapping[str, object]) -> jax.Array:
        """The source-shaped JAX array, preserving compute precision and differentiation.

        Checkpoint storage casts and the host transfer belong to `export`, so a gradient in float64
        keeps its precision even where its parameter's checkpoint uses a narrower dtype.
        """
        return jnp.asarray(self._source(self._leaves(variables, None), on_host=False))

    def export(self, variables: Mapping[str, object], scalar_mode: str | None = None) -> np.ndarray:
        """The source tensor, built from its leaves and brought to contiguous host storage."""
        leaves = self._leaves(variables, scalar_mode)
        # A single transposed bfloat16 kernel copies at 0.15 GiB/s on the RTX 3090 box's CPU;
        # transposing on its device before the contiguous host copy reaches several GiB/s. Only a leaf
        # already on a device: a host leaf (an export gathered home) transposes where it is, never copied
        # to the accelerator and back, which would need it to fit there. So does a row of a host's bank.
        held = leaves[0].bank if isinstance(leaves[0], StoredRow) else leaves[0]
        device_transpose = (len(leaves) == 1 and self.transpose is not None
                            and isinstance(held, jax.Array)
                            and (held is leaves[0] or not host_memory.on_host(held))
                            and jax.dtypes.canonicalize_dtype(leaves[0].dtype) == leaves[0].dtype)
        value = np.ascontiguousarray(read_home(self._source(leaves, on_host=not device_transpose)))
        value = value.reshape(self.shape)
        return value if self.dtype is None else value.astype(self.dtype)

    def check_shape(self, tensor: np.ndarray) -> None:
        """Check a stored tensor's geometry without reading its data."""
        if tensor.shape != self.shape:
            raise ValueError(f"{self.name} stores {self.shape}, not {tensor.shape}")

    def restored(self, tensor: np.ndarray, shapes: Sequence[tuple[int, ...]]) -> list[np.ndarray]:
        """The leaves of `shapes`, each of `paths` in order (an expert's slice of each, past its expert
        axis, where `expert_index` is set), whose export is `tensor`: `export`'s inverse, its padding
        dropped, its transpose undone and its concatenation split, each leaf's share of every chunk its
        own where it interleaves them (`chunks`)."""
        self.check_shape(tensor)
        if len(shapes) != len(self.paths):
            raise ValueError(f"{self.name} is built of {len(self.paths)} leaves, not {len(shapes)}")
        axis = 0 if self.concatenate is None else self.concatenate % len(shapes[0])
        sizes = [shape[axis] for shape in shapes]
        joined = (*shapes[0][:axis], sum(sizes), *shapes[0][axis + 1:])
        order = self.transpose or tuple(range(len(joined)))
        moved = tuple(joined[index] for index in order)
        value = np.asarray(tensor).reshape(-1)[:math.prod(moved)].reshape(moved) if self.padded else (
            np.asarray(tensor).reshape(moved))
        value = value.transpose(np.argsort(order))
        if self.concatenate is None:
            return [value.reshape(shapes[0])]
        runs = self.chunks or 1
        value = value.reshape(*joined[:axis], runs, -1, *joined[axis + 1:])
        parts = np.split(value, np.cumsum([size // runs for size in sizes])[:-1], axis=axis + 1)
        return [part.reshape(shape) for part, shape in zip(parts, shapes, strict=True)]

    def restore(self, tensor: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        """Return the leaf of `shape` whose export is `tensor`.

        The inverse of `export` for a layout that binds one whole leaf; a
        tensor assembled from several leaves has no single leaf to restore.
        """
        if len(self.paths) != 1 or self.concatenate is not None or self.expert_index is not None:
            raise ValueError(f"{self.name} is assembled from several leaves, so no one leaf restores it")
        if tensor.shape != self.shape:
            raise ValueError(f"{self.name} stores {self.shape}, not {tensor.shape}")
        transpose = self.transpose or tuple(range(len(shape)))
        stored = tensor.reshape(tuple(shape[axis] for axis in transpose))
        return np.ascontiguousarray(stored.transpose(sorted(range(len(shape)), key=transpose.__getitem__)))
