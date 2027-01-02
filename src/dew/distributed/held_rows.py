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
import functools
import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer
from jax.sharding import NamedSharding, PartitionSpec as P

from dew import _cache
from dew._coordination import agreed
from dew._records import JSON, scoped
from dew.batch import FROZEN, Variables, unboxed
from dew.distributed.regions import bounds, host_read, joined, local_parts, local_source
from dew.mesh import mesh_axes
from dew.nn.kernels.options import program
from dew.nn.protocols import GATHERED_COPY
from dew.nn.sharding import (
    also_boxed,
    boxed,
    boxed_axes,
    declared_axes,
    looked_up,
    parameter_path,
    spec_partitions,
)

Names = tuple[str, ...]


def table_groups(tree):
    """Yield leaves in tree order, keeping a coded table's planes together."""
    from dew.nn.kernels.formats import CodedRows

    for path, node in jax.tree_util.tree_leaves_with_path(tree, is_leaf=lambda x: isinstance(x, CodedRows)):
        if isinstance(node, CodedRows):
            group = tuple((path + key, value) for key, value in jax.tree_util.tree_leaves_with_path(node))
            check_planes(group)
            yield group
        else:
            yield ((path, node),)


def check_planes(group) -> None:
    """Codes and their scales can differ only on the feature axis."""
    if len(group) > 1 and len({leaf.shape[:-1] for _, leaf in group}) != 1:
        raise ValueError(f"the planes of {jax.tree_util.keystr(group[0][0][:-1])} have different row counts")


def declared_shapes(drawn, held) -> dict[Names, tuple[int, ...]]:
    """Logical shapes from a dense draw, projected onto a donor's lookup planes.
    A lookup may carry extra vocabulary rows, never fewer or wider rows."""
    from dew.nn.dense import dense_entry

    own = {tuple(parameter_path(path)): tuple(np.shape(leaf))
           for path, leaf in jax.tree_util.tree_leaves_with_path(unboxed(drawn))}
    tables = {}
    for group in table_groups(unboxed(held)):
        path, leaf = group[0]
        name = tuple(parameter_path(path))
        shape = tuple(np.shape(leaf))
        expected = own.get(name)
        if looked_up(path, len(shape)):
            dense = dense_entry(own.get, name[:-1] if len(group) > 1 else name)
            if dense is not None:
                expected = dense
                axes = declared_axes(path, len(shape)) or ()
                if len(shape) == len(dense) and all(
                        size >= want if axis == "vocab" else size == want
                        for size, want, axis in zip(shape, dense, axes, strict=True)):
                    for key, plane in group:
                        tables[tuple(parameter_path(key))] = (*dense[:-1], plane.shape[-1])
                    continue
        if expected is not None and shape != expected:
            raise ValueError(f"the held {jax.tree_util.keystr(path)} is {shape}, where the objective's "
                             f"modules make it {expected}")
    return tables


class TableRows(NamedTuple):
    """One plane of a lookup table along one vocabulary axis: its full path, collection first, the `axis`, its
    own `rows` and the rows its placement holds (`held`, None where an earlier step recorded its own alone).
    `rank` is the table's dimensions, 0 where unstated: a reduced optimizer statistic has axes of its own."""

    names: Names
    axis: int
    rows: int
    held: int | None
    rank: int = 0

    def record(self) -> dict[str, JSON]:
        """The entry as a checkpoint's step records it (`recorded`)."""
        collection, *path = self.names
        return {"collection": collection, "path": [*path], "axis": self.axis, "rows": self.rows,
                "rank": self.rank, **({} if self.held is None else {"held": self.held})}

    @classmethod
    def recorded(cls, entry: Mapping) -> Iterator[TableRows]:
        """The entry `record` wrote. An earlier step named no collection: its path starts just below the
        parameters' or the frozen collection's root, never at a suffix of another model's."""
        held = entry.get("held")
        for root in (entry["collection"],) if "collection" in entry else ("params", FROZEN):
            yield cls((root, *entry["path"]), int(entry["axis"]), int(entry["rows"]),
                      None if held is None else int(held), int(entry.get("rank", 0)))

    @classmethod
    def planes(cls, group, own: Sequence[int], held: Callable[..., Sequence[int]]) -> Iterator[TableRows]:
        """Each plane of one lookup `group` (`table_groups`) along each vocabulary axis the boxes in context
        declare it, at the rows of its dense shape `own`; held at the most of any plane's shape
        (`held(path, leaf)`). None of a group that is no lookup."""
        path, leaf = group[0]
        axes = declared_axes(path, leaf.ndim) if looked_up(path, leaf.ndim) else None
        for axis, name in enumerate(axes or ()):
            if name == "vocab":
                most = max(held(*plane)[axis] for plane in group)
                yield from (cls(tuple(parameter_path(key)), axis, own[axis], most, len(own))
                            for key, _ in group)


@dataclasses.dataclass(frozen=True)
class HeldRows:
    """The rows of every vocabulary a placement holds (`TableRows`), by full path. A placement can need no
    padding itself and still receive an array or reuse a frozen store that does."""

    entries: tuple[TableRows, ...] = ()
    prefix: Names = ()
    """The path to a collection being read or written separately from its state."""
    source: HeldRows | None = None
    """The sender's declarations during a checkpoint read. They do not describe the destination."""

    @classmethod
    def of(cls, layout, mesh, shapes, *, declared: Mapping[Names, tuple[int, ...]]) -> HeldRows:
        """The draw's vocabulary extents, including a device-resident receiver's unpadded ones."""
        entries: list[TableRows] = []
        # The model declares its logical rows even where no layout rule splits them.
        with also_boxed(boxed_axes(shapes)):
            for group in table_groups(shapes):
                # A donor's physical planes may already contain padding. Their
                # dense declaration fixes the row count, not the donor's mesh.
                own = declared.get(tuple(parameter_path(group[0][0])), group[0][1].shape)
                entries.extend(TableRows.planes(
                    group, own, lambda path, _, own=own: layout.held_shape(mesh, path, own)))
        return cls(tuple(entries))

    @classmethod
    def placed(cls, held: Variables, draw: Callable[[], Variables], *, hosted_only: bool = True) -> HeldRows:
        """Tables by their complete paths. A serving placement needs just its host tables. A
        publication also reads tables a rollout has copied from host memory to its devices."""
        from dew.nn.dense import QUANTIZATION, dense_entry
        from dew.nn.host_memory import on_host
        from dew.quantization import bank_axes

        hosted = [group for group in table_groups(held)
                  if not hosted_only or any(isinstance(leaf, jax.Array | jax.ShapeDtypeStruct)
                                            and on_host(leaf) for _, leaf in group)]
        if not hosted:
            return cls()
        drawn = draw()
        own = {tuple(parameter_path(path)): np.shape(leaf)
               for path, leaf in jax.tree_util.tree_flatten_with_path(unboxed(drawn))[0]}
        entries: list[TableRows] = []
        with boxed(bank_axes(boxed_axes(drawn), held)):
            for group in hosted:
                names = tuple(parameter_path(group[0][0]))
                # The original table supplies the row extent even when a
                # nested module freezes it or stores its fields separately.
                table = names[:-1] if QUANTIZATION in names else names
                original = own[table] if table in own else dense_entry(own.get, table)
                if original is not None and len(original) == group[0][1].ndim:
                    entries.extend(TableRows.planes(group, original, lambda _, leaf: leaf.shape))
        return cls(tuple(entries))

    @classmethod
    def recorded(cls, record: Sequence[Mapping] | None) -> HeldRows:
        """Logical and physical extents at this step, independent of a shared frozen store."""
        return cls(tuple(rows for entry in record or () for rows in TableRows.recorded(entry)))

    def record(self) -> list[dict[str, JSON]]:
        """Each table's path, axis and own rows, as a checkpoint's step records them: what a read onto any
        count of devices compares the table by and holds of it."""
        return [entry.record() for entry in self.entries]

    def reading(self, source: HeldRows | None = None) -> contextlib.AbstractContextManager[None]:
        """The context in which a checkpoint's read compares these tables by their own rows (`read`): a
        restore into a placement that holds them padded, of a step that records them or of one an earlier
        Dew wrote at their own rows."""
        return scoped(_READ, self if source is None else dataclasses.replace(self, source=source))

    @staticmethod
    def read() -> HeldRows:
        """The tables the read in context holds (`reading`), none outside one."""
        return _READ.get()

    @staticmethod
    def names(path: jax.tree_util.KeyPath) -> Names:
        """Keep the owning state field through dataclass and optimizer containers."""
        return tuple(jax.tree_util.keystr((key,), simple=True) for key in path)

    def under(self, path: Names) -> HeldRows:
        """Rows for a subtree taken out of a state, including a frozen collection stored
        separately. A DiLoCo group's table has a replica dimension before its own axes."""
        return dataclasses.replace(self, prefix=self.prefix + path,
                                   source=None if self.source is None else self.source.under(path))

    def axes(self, names: Names, rank: int) -> Iterator[tuple[int, int, int | None]]:
        """The axis, own rows and held rows of each entry the leaf at `names` (of `rank` dimensions) holds."""
        names = self.prefix + names
        grouped = names[:1] == ("inner",)
        if grouped:
            names = names[1:]
        moments = names[:1] == ("opt_state",)
        if names[:1] in (("variables",), ("ema",), ("compute",)):
            names = names[1:]
        if names[:2] == ("accumulation", "gradient"):
            names = ("params", *names[2:])
        if names[:1] == (GATHERED_COPY,):
            names = ("params", *names[1:])
        for key, axis, rows, held, declared in self.entries:
            # Optimizers wrap the trained params tree in their own records. No other
            # collection, including a teacher with the same layer names, is a moment.
            mirror = moments and key[:1] == ("params",) and names[1 - len(key):] == key[1:]
            if not (names == key or mirror):
                continue
            dim = axis + grouped
            if mirror and declared and rank != declared + grouped:
                continue
            if grouped <= dim < rank:
                yield dim, rows, held

    def own_shape(self, names: Names, shape: Sequence[int]) -> tuple[int, ...]:
        """`shape`, of the leaf at `names`, with each table axis holding its own rows where it holds as
        many or more: what a read compares a stored leaf and its template by."""
        own = list(shape)
        for axis, rows, _ in self.axes(names, len(shape)):
            own[axis] = rows if own[axis] >= rows else own[axis]
        return tuple(own)

    @property
    def pads_parameters(self) -> bool:
        """Whether the optimizer needs a logical view of any trained leaf."""
        return any(entry.names[0] == "params" and entry.rows != entry.held for entry in self.entries)

    def spread(self, group, there: Callable[[jax.Array], NamedSharding]) -> list[tuple[int, ...]]:
        """The shape each plane of one lookup `group` takes where `there` places it: every plane's own rows
        rounded up to one multiple of the devices that split any of them, so they stay one table's."""
        path, leaf = group[0]
        shapes = [list(plane.shape) for _, plane in group]
        placed = [there(plane) for _, plane in group]
        for axis, rows, _ in self.axes(tuple(parameter_path(path)), leaf.ndim):
            devices = math.lcm(*(math.prod(at.mesh.shape[name] for name in mesh_axes(
                spec_partitions(at.spec, leaf.ndim)[axis])) for at in placed))
            for shape in shapes:
                shape[axis] = -(-rows // devices) * devices
        return [tuple(shape) for shape in shapes]

    def held_shape(self, names: Names, shape: Sequence[int], *,
                   legacy: Mapping[int, int] | None = None) -> tuple[int, ...]:
        """`shape`, of the leaf at `names`, with each table axis holding its own rows or more (another
        placement's padding) at its held rows. An earlier step recorded only its logical extent
        (`legacy_extents`)."""
        held = list(shape)
        for axis, rows, kept in self.axes(names, len(shape)):
            if held[axis] >= rows:
                if kept is None and legacy is not None:
                    kept = legacy.get(axis)
                held[axis] = rows if kept is None else kept
        return tuple(held)

    def legacy_extents(self, group, *, partial: bool) -> dict[int, int]:
        """An old step can reuse a frozen store from before this placement. All planes of one
        table share the extent chosen by its hosted planes. A partial read of a coded
        table may request only the device plane and omit its hosted sibling."""
        path, leaf = group[0]
        return {axis: _legacy_extent(group, axis, rows, partial=partial)
                for axis, rows, held in self.axes(self.names(path), len(leaf.shape)) if held is None}

    def own_size(self, tree) -> int:
        """The elements `tree`'s leaves hold of their own, a table's rows past its own not counted: what a
        run's record counts of its parameters."""
        if not self.entries:
            return sum(np.size(leaf) for leaf in jax.tree.leaves(tree))
        return sum(math.prod(self.own_shape(("params", *self.names(path)), np.shape(leaf)))
                   for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0])

    def check_padding(self, tree) -> None:
        """A larger real vocabulary is not padding, even when its physical shape happens to match."""
        for path, leaf in jax.tree_util.tree_flatten_with_path(tree)[0]:
            shape = tuple(np.shape(leaf))
            own = self.own_shape(self.names(path), shape)
            if own != shape and held_past(leaf, own):
                raise ValueError(f"supplied {jax.tree_util.keystr(path)} of shape {shape} holds "
                                 f"values beyond the model's own rows {own}")

    def operands(self, variables, placement, owned: set[int]):
        """The held inputs of a fresh draw, which may supply only some of the final variables.
        Give the trace the padded shape and the execution exactly those shards. The caller
        owns any new buffers, so the start can donate them instead of making a second copy."""
        from dew.distributed.host import target

        if placement is not None:
            agreed("initializer vocabulary rows", functools.partial(self.check_padding, variables))

        def prepare(path, leaf):
            shape = self.held_shape(self.names(path), np.shape(leaf))
            if shape == tuple(np.shape(leaf)):
                return leaf
            if placement is None:
                return jax.ShapeDtypeStruct(shape, leaf.dtype)
            prepared = padded_leaf(leaf, shape, target(placement, path))
            owned.add(id(prepared))
            return prepared

        return jax.tree_util.tree_map_with_path(prepare, variables)

    def padded(self, tree, placement=None):
        """`tree` (a state's field that holds or mirrors the variables: arrays, host arrays or their shapes)
        with each table at its own rows, or another placement's padding of them, padded with zero rows or cut
        to its held ones (`padded_leaf`), placed as `placement` (that field's shardings, or shapes carrying
        them) places it where given, else as it lies, whole along its table axes."""
        if not self.entries:
            return tree

        def pad(path, leaf, placed=None):
            shape = self.held_shape(self.names(path), np.shape(leaf))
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
        if not self.entries:
            return tree

        def trim(path, leaf):
            shape = self.own_shape(self.names(path), np.shape(leaf))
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

_READ: contextvars.ContextVar[HeldRows] = _cache.untraced(
    contextvars.ContextVar("held_rows", default=NO_TABLES))
"""The tables the read in context holds (`HeldRows.reading`). The checkpoint's reader asks it on the host
and no trace does (`_cache.untraced`), so a program traced within a read keeps its kernels' prices and
lowerings."""


def _legacy_extent(group, axis: int, rows: int, *, partial: bool) -> int:
    """An old step saved neither the padding nor the vocabulary rule. That rule rounds up to a
    product of parameter axes before `frozen_whole` or `min_shard` can replicate the table. Accept
    only an actual next multiple on this mesh, never another whole shard of extra rows."""
    from dew.distributed.placement import parameter_axes
    from dew.nn.host_memory import on_host

    for _, plane in group:
        sharding = getattr(plane, "sharding", None)
        if isinstance(sharding, NamedSharding) and (partial or on_host(plane)):
            mesh, size = sharding.mesh, plane.shape[axis]
            widths = {1}
            for name in parameter_axes(mesh.axis_names):
                widths |= {count * mesh.shape[name] for count in widths}
            if any(0 <= size - rows < count and size % count == 0 for count in widths):
                return size
    return rows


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


def held_past(leaf, own: tuple[int, ...], *, rows: Collection[tuple[int, ...]] = ((),)) -> bool:
    """Whether `leaf` holds a value other than zero past its `own` shape, which a placement's padding holds
    zero: read where it lies, those of this process's shards of a placed array that reach past it alone,
    each brought to the host whole, a host-memory shard being sliced on the device otherwise.
    A selection of a bank's `rows` checks just those rows, including on a split leading axis."""
    blocks = ([(shard.index, shard.data) for shard in leaf.addressable_shards] if isinstance(leaf, jax.Array)
              else [(None, leaf)])
    for index, block in blocks:
        region = bounds(index, np.shape(leaf))
        reaching = [(axis, size - start) for axis, ((start, stop), size) in enumerate(zip(region, own,
                                                                                           strict=True))
                    if stop > size]
        if not reaching:
            continue
        held = None
        for row in rows:
            if not all(start <= at < end for at, (start, end) in zip(row, region, strict=False)):
                continue
            if held is None:
                held = host_read(block)
            part = held[tuple(at - start for at, (start, _) in zip(row, region, strict=False))]
            for axis, first in reaching:
                if np.any(part[(slice(None),) * (axis - len(row)) + (slice(max(0, first), None),)]):
                    return True
    return False


def padded_leaf(leaf, shape: tuple[int, ...], sharding, dtype=None, *, present: bool = False):
    """`leaf` padded with zeros at the end of each axis, or cut there (another placement's zero rows), to
    `shape`, in `dtype` (its own where None), placed by `sharding` where given: a traced array, or one in
    device memory on `sharding`'s devices, in one program; any other a shard at a time on the host, each
    made of the parts of `leaf` it holds, cast, and zeros past them (`jax.make_array_from_callback`): a
    host array's as it is, and an array's (one in host memory, whose slice in a program a GPU computes in
    device memory, or on other devices) read off its own shards that reach it alone (`regions.joined`), so
    no host holds the table whole on the way. The processes exchange only the regions missing from their
    destination shards (`regions.local_parts`)."""
    dtype = np.dtype(leaf.dtype if dtype is None else dtype)
    if isinstance(leaf, Tracer):
        return _padded(leaf, shape, dtype)
    if sharding is None:
        return program(_padded, static_argnums=(1, 2))(leaf, shape, dtype)
    local = isinstance(leaf, jax.Array) and local_source(leaf, present=present)
    if (isinstance(leaf, jax.Array) and sharding.memory_kind != "pinned_host"
            and leaf.sharding.memory_kind in (None, "device")
            and (leaf.sharding.device_set == sharding.device_set or (
                not leaf.committed and sharding.is_fully_addressable))):
        return program(_padded, static_argnums=(1, 2), out_shardings=sharding)(leaf, shape, dtype)
    parts = (local_parts(leaf, sharding, shape, local=local, phase="resizing a host table")
             if isinstance(leaf, jax.Array) else {bounds(None, np.shape(leaf)): np.asarray(leaf)})
    return jax.make_array_from_callback(
        shape, sharding, lambda index: joined(parts, bounds(index, shape), dtype), dtype=dtype)


def _padded(leaf: jax.Array, shape: tuple[int, ...], dtype: np.dtype) -> jax.Array:
    """`leaf` padded with zeros at the end of each axis, or cut there, to `shape`, in `dtype`
    (`padded_leaf`'s program)."""
    cut = tuple(slice(0, min(own, held)) for own, held in zip(leaf.shape, shape, strict=True))
    widths = [(0, held - part.stop) for part, held in zip(cut, shape, strict=True)]
    return jnp.pad(leaf[cut], widths).astype(dtype)
