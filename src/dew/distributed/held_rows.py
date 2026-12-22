"""The rows a placement holds a host table's vocabulary in past its own (row 19475).

A table its layout keeps in host memory (`Layout.host_parameters`) whose vocabulary rows its rule splits over
devices that do not divide them is held padded to their next multiple (`Layout.held_shape`,
`dew.mesh.vocabulary_held`), so each host keeps its own shard of it rather than the whole table: JAX splits
only a dimension its devices divide. The rows past its own are zeros no id addresses: they take no gradient,
an optimizer's moments of them stay zero and a decay of them is none, and a model reads the table as it is
held (`dew.nn.dense.lookup_table`). A checkpoint writes the table as it is held, each host its own shards, and
records its own rows (`record`): every read compares a table by its own rows (`own_shape`), and a read onto
another count of devices pads or cuts the zero rows past them (Orbax's `global_shape`), so no host holds the
table whole on the way. What reads the table outside its placement, an export, holds its own rows
(`trimmed`).
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.sharding import NamedSharding, PartitionSpec as P

from dew.batch import unboxed
from dew.collective import collective_host
from dew.nn.kernels.options import program
from dew.nn.sharding import boxed_axes, parameter_path, spec_partitions

Names = tuple[str, ...]


@dataclasses.dataclass(frozen=True)
class HeldRows:
    """Each table a placement holds padded: the names its parameter's path ends in, below its collection
    (`sharding.parameter_path`'s, which its mirrors share: an optimizer's moments, an average, a frozen
    copy), its vocabulary axis, its own rows and those its placement holds."""

    entries: tuple[tuple[Names, int, int, int], ...] = ()

    @classmethod
    def of(cls, layout, mesh, shapes) -> HeldRows:
        """The tables of `shapes` (a variables tree's, under the axes its modules box in context) that
        `layout` holds padded on `mesh` (`Layout.held_shape`)."""
        if not layout.host_parameters:
            return cls()
        entries = []
        with layout._declared(shapes):
            for path, leaf in jax.tree_util.tree_flatten_with_path(shapes)[0]:
                held = layout.held_shape(mesh, path, np.shape(leaf))
                entries += [(tuple(parameter_path(path))[1:], axis, size, kept)
                            for axis, (size, kept) in enumerate(zip(np.shape(leaf), held, strict=True))
                            if kept != size]
        return cls(tuple(entries))

    @classmethod
    def placed(cls, drawn, held) -> HeldRows:
        """Each table `held` (a placed variables tree, or its placed shapes) keeps in host memory, by the
        vocabulary axes the tree its model draws (`drawn`, as shapes, its boxes kept) names it: its own rows
        and those it holds, padded or not, as a model reads it (`dew.nn.dense.lookup_table`)."""
        axes = {names[1:]: names_of for names, names_of in boxed_axes(drawn).items()}
        own = {tuple(parameter_path(path))[1:]: np.shape(leaf)
               for path, leaf in jax.tree_util.tree_flatten_with_path(unboxed(drawn))[0]}
        entries = []
        for path, leaf in jax.tree_util.tree_flatten_with_path(held)[0]:
            names = tuple(parameter_path(path))[1:]
            if not (isinstance(leaf, jax.Array | jax.ShapeDtypeStruct) and leaf.sharding is not None
                    and leaf.sharding.memory_kind == "pinned_host"):
                continue
            if len(own.get(names, ())) == len(leaf.shape):
                entries += [(names, axis, own[names][axis], leaf.shape[axis])
                            for axis, name in enumerate(axes.get(names, ())) if name == "vocab"]
        return cls(tuple(dict.fromkeys(entries)))

    @classmethod
    def recorded(cls, record: Sequence[Mapping] | None) -> HeldRows:
        """The tables a checkpoint's step records (`record`), by their own rows alone."""
        return cls(tuple((tuple(entry["path"]), int(entry["axis"]), int(entry["rows"]), int(entry["rows"]))
                         for entry in record or ()))

    def record(self) -> list[dict]:
        """Each table's path, axis and own rows, as a checkpoint's step records them: what a read onto any
        count of devices compares the table by and holds of it."""
        return [{"path": list(names), "axis": axis, "rows": rows} for names, axis, rows, _ in self.entries]

    def merged(self, other: HeldRows) -> HeldRows:
        """These tables and `other`'s."""
        return HeldRows(tuple(dict.fromkeys((*self.entries, *other.entries))))

    @contextlib.contextmanager
    def reading(self) -> Iterator[None]:
        """The context in which a checkpoint's read compares these tables by their own rows (`read`): a
        restore into a placement that holds them padded, of a step that records them or of one an earlier
        Dew wrote at their own rows."""
        token = _READ.set(self)
        try:
            yield
        finally:
            _READ.reset(token)

    @staticmethod
    def read() -> HeldRows:
        """The tables the read in context holds (`reading`), none outside one."""
        return _READ.get()

    def axes(self, names: Names, rank: int) -> Iterator[tuple[int, int, int]]:
        """The axis, own rows and held rows of each entry the leaf at `names` (of `rank` dimensions) holds."""
        for key, axis, rows, held in self.entries:
            if names[-len(key):] == key and rank > axis:
                yield axis, rows, held

    def own_shape(self, names: Names, shape: Sequence[int]) -> tuple[int, ...]:
        """`shape`, of the leaf at `names`, with each table axis holding its own rows where it holds as
        many or more: what a read compares a stored leaf and its template by."""
        own = list(shape)
        for axis, rows, _ in self.axes(names, len(shape)):
            own[axis] = rows if own[axis] >= rows else own[axis]
        return tuple(own)

    def held_shape(self, names: Names, shape: Sequence[int]) -> tuple[int, ...]:
        """`shape`, of the leaf at `names`, with each table axis holding its own rows or more (another
        placement's padding) at its held rows."""
        held = list(shape)
        for axis, rows, kept in self.axes(names, len(shape)):
            held[axis] = kept if held[axis] >= rows else held[axis]
        return tuple(held)

    def own_size(self, tree) -> int:
        """The elements `tree`'s leaves hold of their own, a table's rows past its own not counted: what a
        run's record counts of its parameters."""
        return sum(math.prod(self.own_shape(tuple(parameter_path(path)), np.shape(leaf)))
                   for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0])

    def padded(self, tree, placement=None):
        """`tree` (a state's field that holds or mirrors the variables: arrays, host arrays or their shapes)
        with each table at its own rows, or another placement's padding of them, padded with zero rows or cut
        to its held ones (`padded_leaf`), placed as `placement` (that field's shardings, or shapes carrying
        them) places it where given, else as it lies, whole along its table axes."""
        def pad(path, leaf, placed=None):
            shape = self.held_shape(tuple(parameter_path(path)), np.shape(leaf))
            if shape == tuple(np.shape(leaf)):
                return leaf
            sharding = (placed.sharding if isinstance(placed, jax.Array | jax.ShapeDtypeStruct) else placed
                        if placed is not None else _whole_along(leaf, shape))
            if isinstance(leaf, jax.ShapeDtypeStruct):
                return jax.ShapeDtypeStruct(shape, leaf.dtype, sharding=sharding)
            return padded_leaf(leaf, shape, sharding)

        if placement is None:
            return jax.tree_util.tree_map_with_path(pad, tree)
        return jax.tree_util.tree_map_with_path(pad, tree, placement)

    def trimmed(self, tree):
        """`padded`'s inverse: each table's own rows alone, as an export holds them, whole along its table
        axes (which no split need divide), in the memory it lies in."""
        def trim(path, leaf):
            shape = self.own_shape(tuple(parameter_path(path)), np.shape(leaf))
            if shape == tuple(np.shape(leaf)):
                return leaf
            if isinstance(leaf, jax.ShapeDtypeStruct):
                return jax.ShapeDtypeStruct(shape, leaf.dtype, sharding=_whole_along(leaf, shape))
            if not isinstance(leaf, jax.Array):
                return np.asarray(leaf)[tuple(slice(0, size) for size in shape)]
            return padded_leaf(leaf, shape, _whole_along(leaf, shape))

        return jax.tree_util.tree_map_with_path(trim, tree)


NO_TABLES = HeldRows()
"""A placement holding no table padded."""

_READ: contextvars.ContextVar[HeldRows] = contextvars.ContextVar("held_rows", default=NO_TABLES)


def _whole_along(leaf, shape: tuple[int, ...]):
    """`leaf`'s placement (None where it has none: a traced value's is its program's) holding it whole along
    each axis `shape` changes, which no split need divide, in the memory it lies in."""
    if isinstance(leaf, Tracer) or not isinstance(leaf, jax.Array | jax.ShapeDtypeStruct):
        return None
    sharding = leaf.sharding
    if not isinstance(sharding, NamedSharding):
        return sharding
    parts = spec_partitions(sharding.spec, len(shape))
    return NamedSharding(sharding.mesh, P(*(None if size != held else part for part, size, held
                                            in zip(parts, np.shape(leaf), shape, strict=True))),
                         memory_kind=sharding.memory_kind)


def held_past(leaf, own: tuple[int, ...]) -> bool:
    """Whether `leaf` holds a value other than zero past its `own` shape, which a placement's padding holds
    zero: read where it lies, those of this process's shards of a placed array that reach past it alone,
    each brought to the host whole, a host-memory shard being sliced on the device otherwise."""
    blocks = ([(shard.index, shard.data) for shard in leaf.addressable_shards] if isinstance(leaf, jax.Array)
              else [(tuple(slice(None) for _ in own), leaf)])
    for index, block in blocks:
        bounds = [part.indices(size)[:2] for part, size in zip(index, np.shape(leaf), strict=True)]
        reaching = [(axis, size - start) for axis, ((start, stop), size) in enumerate(zip(bounds, own,
                                                                                           strict=True))
                    if stop > size]
        if not reaching:
            continue
        held = _read(block) if isinstance(block, jax.Array) else np.asarray(block)
        for axis, first in reaching:
            if np.any(held[tuple(slice(max(0, first), None) if at == axis else slice(None)
                                 for at in range(len(own)))]):
                return True
    return False


def padded_leaf(leaf, shape: tuple[int, ...], sharding, dtype=None):
    """`leaf` padded with zeros at the end of each axis, or cut there (another placement's zero rows), to
    `shape`, in `dtype` (its own where None), placed by `sharding` where given: a traced array, or one in
    device memory on `sharding`'s devices, in one program; any other a shard at a time on the host, each
    made of the parts of `leaf` it holds, cast, and zeros past them (`jax.make_array_from_callback`): a
    host array's as it is, and an array's (one in host memory, whose slice in a program a GPU computes in
    device memory, or on other devices) read off its own shards that reach it alone (`_read`), so no host
    holds the table whole on the way; an array other processes hold parts of gathered first (`_sources`),
    as a server's move of its weights between meshes over several processes gathers them."""
    dtype = np.dtype(leaf.dtype if dtype is None else dtype)
    if isinstance(leaf, Tracer):
        return _padded(leaf, shape, dtype)
    if sharding is None:
        return program(_padded, static_argnums=(1, 2))(leaf, shape, dtype)
    if isinstance(leaf, jax.Array) and leaf.sharding.memory_kind in (None, "device") and not (
            leaf.committed and leaf.sharding.device_set != sharding.device_set):
        return program(_padded, static_argnums=(1, 2), out_shardings=sharding)(leaf, shape, dtype)
    sources = _sources(leaf)
    return jax.make_array_from_callback(shape, sharding, lambda index: _region(sources, index, shape, dtype))


def _padded(leaf: jax.Array, shape: tuple[int, ...], dtype: np.dtype) -> jax.Array:
    """`leaf` padded with zeros at the end of each axis, or cut there, to `shape`, in `dtype`
    (`padded_leaf`'s program)."""
    cut = tuple(slice(0, min(own, held)) for own, held in zip(leaf.shape, shape, strict=True))
    widths = [(0, held - part.stop) for part, held in zip(cut, shape, strict=True)]
    return jnp.pad(leaf[cut], widths).astype(dtype)


def _sources(leaf) -> list[tuple[tuple[range, ...], jax.Array | np.ndarray]]:
    """The parts `leaf` is read from, each its own region's bounds and its values, which together hold it
    whole: an array's distinct shards where this process holds them all; one other processes hold parts of
    gathered to every process's host first (`collective_host`, every process calling it, as each reads the
    leaf in the same order); a host array whole."""
    whole = tuple(range(size) for size in np.shape(leaf))
    if not isinstance(leaf, jax.Array):
        return [(whole, np.asarray(leaf))]
    if not leaf.is_fully_addressable:
        mesh = leaf.sharding.mesh if isinstance(leaf.sharding, NamedSharding) else None
        assert isinstance(mesh, jax.sharding.Mesh), "an array over several processes is placed on a mesh"
        with jax.set_mesh(mesh):
            (gathered,) = collective_host([leaf], phase="a table read whole")
        return [(whole, np.asarray(gathered))]
    parts: dict[tuple[tuple[int, int], ...], tuple[tuple[range, ...], jax.Array]] = {}
    for shard in leaf.addressable_shards:
        bounds = tuple(range(*part.indices(size)) for part, size in zip(shard.index, leaf.shape, strict=True))
        parts.setdefault(tuple((bound.start, bound.stop) for bound in bounds), (bounds, shard.data))
    return list(parts.values())


def _read(block: jax.Array) -> np.ndarray:
    """`block`'s values on the host, read through an array of its own over its buffers, so the copy goes with
    it: JAX keeps a read's host copy on the array it read (`ArrayImpl._npy_value`), beside a live table that
    array would be."""
    return np.asarray(jax.make_array_from_single_device_arrays(block.shape, block.sharding, [block]))


def _region(sources: list[tuple[tuple[range, ...], jax.Array | np.ndarray]], index: tuple[slice, ...] | None,
            shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """The shard at `index` of a leaf of `shape`, made of the parts of `sources` (`_sources`) it holds, cast
    to `dtype`, zeros past them (`padded_leaf`'s, on the host)."""
    assert index is not None, "JAX hands each addressable shard its index"
    bounds = [range(*part.indices(size)) for part, size in zip(index, shape, strict=True)]
    region = np.zeros([len(bound) for bound in bounds], dtype)
    for held, values in sources:
        overlap = [range(max(want.start, have.start), min(want.stop, have.stop))
                   for want, have in zip(bounds, held, strict=True)]
        if any(len(part) == 0 for part in overlap):
            continue
        read = _read(values) if isinstance(values, jax.Array) else values
        region[tuple(slice(part.start - want.start, part.stop - want.start)
                     for part, want in zip(overlap, bounds, strict=True))] = read[
            tuple(slice(part.start - have.start, part.stop - have.start)
                  for part, have in zip(overlap, held, strict=True))]
    return region
