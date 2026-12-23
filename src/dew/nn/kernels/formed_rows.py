"""The sides a row launch reads by their kinds across a row's parts (`rows.reduce_rows`' `parted`): each
side's kind by the named axes it follows (`KINDS`), its laid operands (`laid`) and their roles (`roles`), its
reads regrouped as a hook takes them (`grouped`) and their shapes as its picks key them (`reads`); and a
launch's operand formed from such sides, never read whole (`reduce_rows`' `formed`, `Formed`,
`formed_sides`). A collapsed norm's launches, its reverse's hooked consumers and a hyper-connection's
written streams' statistics read them alike (`norm_swiglu`); and a norm reverse's consumers of its
cotangent fused in its launch (`Cotangent`), their outputs stored a part each or reduced over the parts or
along the rows (`Stored`: a hyper-connection write's transpose)."""

import dataclasses
import functools
import itertools
import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, ClassVar

import jax
import jax.numpy as jnp

from . import tuning
from .templates.hooks import Hook, Side

if TYPE_CHECKING:
    from .templates import rows as row_engine

KINDS = {("rows", "parts", "columns"): "rows", ("rows", "parts"): "values",
         ("rows", "parts", "parts"): "pairs", ("rows", "columns"): "tile", ("rows",): "value"}
"""A side's kind by the named axes it follows (`Side.axes`; 'rows' every leading dimension of the streams
`[..., parts, columns]`): a stream's parts side by side, a value a row a part, a value a row a pair of parts
(a mix's weights, `[..., parts, parts]`), a row's own columns, a value a row."""

ROLES = {"rows": "rows", "values": "values", "pairs": "values", "tile": None, "value": None}
"""Each kind's laid operands' role among a row's parts (`rows.PARTED`): a pair's `parts` operands, its `j`th
part's values a part `k` each."""


def operands(kind: str, parts: int) -> int:
    """The laid operands a side of `kind` takes: a pair's `parts`, its `j`th part's values one each."""
    return parts if kind == "pairs" else 1


def roles(kinds: Sequence[str], parts: int) -> tuple[str | None, ...]:
    """Each laid operand's role among a row's parts (`ROLES`) of sides of `kinds`, in their order."""
    return tuple(ROLES[kind] for kind in kinds for _ in range(operands(kind, parts)))


def kinds_of(hook: Hook, refused: Callable[[str], Exception]) -> tuple[str, ...]:
    """Each of `hook`'s sides' kind (`KINDS`), `refused(why)` raised where a side follows no kind's axes."""
    kinds = []
    for side in hook.sides:
        kind = KINDS.get(tuple(side.axes))
        if kind is None:
            raise refused(f"a side follows {side.axes}, none of {tuple(KINDS)}")
        kinds.append(kind)
    return tuple(kinds)


def _extents(kind: str, parts: int, width: int) -> tuple[int, ...]:
    """A side of `kind`'s extents past the rows over `parts` streams `width` wide."""
    return {"rows": (parts, width), "values": (parts,), "pairs": (parts, parts), "tile": (width,),
            "value": ()}[kind]


def _placed(hook: Hook, kinds: Sequence[str], lead: tuple[int, ...], parts: int, width: int,
            refused: Callable[[str], Exception]) -> None:
    """`refused(why)` raised where a side of `hook` of its kind (`kinds`) lies on none of the rows `lead` of
    `parts` streams `width` wide at its kind's extents."""
    for side, kind in zip(hook.sides, kinds, strict=True):
        if tuple(side.value.shape) != (*lead, *_extents(kind, parts, width)):
            raise refused(f"a {kind} side of shape {side.value.shape} lies on none of the rows {lead} of "
                          f"{parts} streams {width} wide")


def laid(hook: Hook, kinds: Sequence[str], lead: tuple[int, ...], parts: int, width: int,
         refused: Callable[[str], Exception]) -> tuple[tuple[jax.Array, ...], ...]:
    """Each of `hook`'s sides of `kinds` laid on the rows `lead` of `parts` streams `width` wide, a tuple of
    laid operands a side: a stream's parts side by side `[rows, parts * width]`, a value a row a part `[rows,
    parts]` (a pair's `parts` such, its `j`th part's values one), a row's columns `[rows, width]`, a value a
    row `[rows]`; `refused(why)` raised where a side lies on none of the rows at its kind's extents
    (`_placed`). A launch's operands, a shard's whole rows: a stream's parts merged with its features, which
    a mesh splitting the features leaves no shard of (`whole` reads the sides as they lie)."""
    _placed(hook, kinds, lead, parts, width, refused)
    rows, groups = math.prod(lead), []
    for side, kind in zip(hook.sides, kinds, strict=True):
        value, extents = side.value, _extents(kind, parts, width)
        groups.append(tuple(value[..., j, :].reshape(rows, parts) for j in range(parts)) if kind == "pairs"
                      else (value.reshape(rows, math.prod(extents)) if extents else value.reshape(rows),))
    return tuple(groups)


def whole(hook: Hook, refused: Callable[[str], Exception]) -> jax.Array:
    """The streams `[..., parts, width]` `hook` forms (`fn(*reads)` the streams' `parts` tiles) of its sides
    read whole on their own axes, as a launch's tiles read them (`Formed`'s): a stream's parts each
    `[rows, width]`, a value a row a part `[rows, 1]` each (a pair's `tiles[j][k]`), a row's columns as they
    lie, a value a row `[rows, 1]`, `fn` called on a launch's rank-2 tiles, each leading axis past the rows'
    last mapped outside it (`jax.vmap`), and sides of no row axis (one token's `[parts, width]` streams) one
    row, as a launch lays them. XLA's program of the sides as they lie, merging none of their axes
    (a mesh may split a stream's features apart from its parts, row 17621), each axis it reads a part at a
    time whole where an Explicit mesh splits it (`_parts_whole`, row 17677), its features as they lie: the
    streams' parts whole on each device, which a caller reduces over there and splits again after
    (`parts_placed`, row 17727); `refused(why)` raised where a side follows no kind's axes, lies on none of
    the rows at its kind's extents, or none holds a stream's parts."""
    if (mix := hook.fn) is None:
        raise refused("streams formed by no function")
    kinds, first = kinds_of(hook, refused), anchor(hook, refused)
    *lead, parts, width = hook.sides[first].value.shape
    _placed(hook, kinds, tuple(lead), parts, width, refused)

    def read(value, kind: str):
        if kind == "rows":
            return tuple(value[..., j, :] for j in range(parts))
        if kind == "values":
            return tuple(value[..., j, None] for j in range(parts))
        if kind == "pairs":
            return tuple(tuple(value[..., j, k, None] for k in range(parts)) for j in range(parts))
        return value if kind == "tile" else value[..., None]

    def formed(*values):
        return jnp.stack(mix(*map(read, values, kinds)), axis=-2)

    for _ in lead[:-1]:
        formed = jax.vmap(formed)
    values = tuple(map(_parts_whole, hook.sides))
    # One row: a leading axis of one beside the sides' own placement, dropped from the streams formed.
    return formed(*values) if lead else formed(*(value[None] for value in values))[0]


def parts_placed(streams: jax.Array, held: Side) -> jax.Array:
    """`streams`, formed of sides read a part whole (`whole`), their parts axis split again as `held`
    (the side holding their parts) split it, as a launch's streams are each device's own parts
    (`_per_shard`'s kept parts): over each of its mesh axes, in their order, that no other axis of the
    streams took as their forming placed them (a branch's features split, say)."""
    from dew.mesh import mesh_axes
    from dew.nn.sharding import explicit_spec, reduced_by

    if (placed := explicit_spec(held.value)) is None:
        return streams
    split = placed.spec.partitions[held.value.ndim - len(held.axes) + held.axes.index("parts")]
    formed = explicit_spec(streams)
    entries: list[str | tuple[str, ...] | None] = (
        [None] * streams.ndim if formed is None else list(formed.spec.partitions))
    used = {axis for entry in entries for axis in mesh_axes(entry)}
    # Each of the parts' mesh axes no other axis of the streams took, in its order.
    free = tuple(axis for axis in mesh_axes(split) if axis not in used)
    if not free:
        return streams
    entries[-2] = free[0] if len(free) == 1 else free
    return jax.sharding.reshard(streams, jax.sharding.NamedSharding(
        placed.mesh, jax.sharding.PartitionSpec(*entries, reduced=reduced_by(streams))))


def _parts_whole(side: Side) -> jax.Array:
    """`side`'s value whole along each axis its streams' parts lie along (its `axes`' 'parts') where an
    Explicit mesh splits it (`sharding.whole_along`: no device holds a part another's split took), its other
    axes placed as they were."""
    from dew.nn.sharding import whole_along

    value, unnamed = side.value, side.value.ndim - len(side.axes)
    for at, axis in enumerate(side.axes):
        if axis == "parts":
            value = whole_along(value, unnamed + at)
    return value


def grouped(kinds: Sequence[str], parts: int, reads: Sequence) -> tuple:
    """A launch's `reads` of sides of `kinds` (its laid operands', in their order) a side each, as a hook
    takes them: a pair's `parts` operands one side (`tiles[j][k]`), the rest each its own."""
    given = iter(reads)
    return tuple(tuple(itertools.islice(given, parts)) if kind == "pairs" else next(given) for kind in kinds)


def reads(kinds: Sequence[str], parts: int, tile: tuple[int, int], dtypes: Sequence) -> tuple:
    """A launch's reads of laid operands of sides of `kinds` in `dtypes` (one an operand) at a `tile` of rows
    and columns, as `jax.ShapeDtypeStruct`s, what its picks key a hook at: a parted role's a tuple a part
    (`rows.PARTED`), a value a row `[rows, 1]`."""
    laid_kinds = tuple(kind for kind in kinds for _ in range(operands(kind, parts)))

    def read(kind: str, dtype):
        each = jax.ShapeDtypeStruct((tile[0], 1) if kind in ("values", "pairs", "value") else tile, dtype)
        return (each,) * parts if ROLES[kind] is not None else each

    return tuple(read(kind, dtype) for kind, dtype in zip(laid_kinds, dtypes, strict=True))


@dataclasses.dataclass(frozen=True)
class Tile:
    """How a hooked row launch stores one of its consumers' outputs (`stored_as`' layout, `layout`): its
    hook's tiles a part as they are, in `dtype`, the streams' shape. The one description its write
    (`written`), its tiles' reduction (`laid`), its slot among the launch's outputs (`along`: a sum along
    the row, else a written output) and its logical shape (`logical`) are read from."""

    dtype: str
    along: ClassVar[bool] = False
    """Whether the launch sums it along each part's row (`rows.reduce_rows`' `along`), else writes it."""
    reduced: ClassVar[bool] = False
    """Whether the launch reduces its hook's tiles a part (over the parts or along the row), which a hook
    taking a stream's tile alone gives none of (`hook_dtypes`)."""

    def written(self, parted: bool, parts: int) -> "jnp.dtype | row_engine.Parted | row_engine.Along":
        """How the launch writes it (`rows.reduce_rows`' `dtypes`, or its `along`'s `rows.Along`): a dtype's
        tile a part (`rows.Parted`) where its rows are `parted` of `parts` streams."""
        from .templates import rows

        del parts
        return rows.Parted(jnp.dtype(self.dtype)) if parted else jnp.dtype(self.dtype)

    def laid(self, tiles: tuple) -> tuple | jax.Array:
        """Its hook's `tiles` a part as the launch writes or sums them."""
        return tiles

    def logical(self, lead: tuple[int, ...], parts: int, width: int) -> tuple[int, ...]:
        """Its logical shape over streams `[*lead, parts, width]`."""
        return (*lead, parts, width)


@dataclasses.dataclass(frozen=True)
class Row(Tile):
    """A hooked row launch's output summed over a row's parts (a write's input cotangent, its streams'
    cotangents times their weights): the hook's tiles a part summed in fp32, rounded once to `dtype` as the
    launch stores it, one tile a row."""

    reduced: ClassVar[bool] = True

    def written(self, parted: bool, parts: int) -> "jnp.dtype | row_engine.Parted | row_engine.Along":
        del parted, parts
        return jnp.dtype(self.dtype)

    def laid(self, tiles: tuple) -> tuple | jax.Array:
        return functools.reduce(jnp.add, (tile.astype(jnp.float32) for tile in tiles))

    def logical(self, lead: tuple[int, ...], parts: int, width: int) -> tuple[int, ...]:
        return (*lead, width)


@dataclasses.dataclass(frozen=True)
class RowSums(Tile):
    """A hooked row launch's output summed along each part's row (a write's weights' cotangents, each
    stream's cotangent against its branch): the hook's tiles a part, each summed in fp32 as the launch walks
    the row (`rows.reduce_rows`' `along`), rounded once to `dtype`, a value a row a part."""

    along: ClassVar[bool] = True
    reduced: ClassVar[bool] = True

    def written(self, parted: bool, parts: int) -> "jnp.dtype | row_engine.Parted | row_engine.Along":
        from .templates import rows

        del parted
        return rows.Along(jnp.dtype(self.dtype), parts)

    def logical(self, lead: tuple[int, ...], parts: int, width: int) -> tuple[int, ...]:
        return (*lead, parts)


type Stored = str | Tile
"""How a hooked row launch stores one of its consumers' outputs: a dtype's tile a part (its `Tile`), or a
`Row`'s or a `RowSums`' reduction of the hook's tiles a part."""


def layout(stored: Stored) -> Tile:
    """`stored` as its layout: a dtype's its `Tile`."""
    return stored if isinstance(stored, Tile) else Tile(jnp.dtype(stored).name)


def layouts(stored_as: Sequence[Stored]) -> tuple[Tile, ...]:
    """Each of `stored_as` as its layout (`layout`): the one form a row launch's call states its outputs in,
    so a dtype and its `Tile` key one launch (row 17678)."""
    return tuple(map(layout, stored_as))


def stored_dtypes(stored_as: Sequence[Tile], *, parted: bool, parts: int) -> tuple[tuple, tuple]:
    """A hooked row launch's stored outputs as it writes them (each `Tile.written`): those it writes
    (`rows.reduce_rows`' `dtypes`), and each sum along the row (its `along`, `rows.Along`), its `parts` a row
    side by side in its own dtype."""
    return (tuple(each.written(parted, parts) for each in stored_as if not each.along),
            tuple(each.written(parted, parts) for each in stored_as if each.along))


def laid_outputs(made: tuple, stored_as: Sequence[Tile]) -> tuple[list, list]:
    """A hook's outputs at a tile (`made`, each a tuple of its tiles a part) as the launch writes them
    (`Tile.laid`): those it stores, and the summands it sums along the row, in their order."""
    stored = [each.laid(tiles) for tiles, each in zip(made, stored_as, strict=True) if not each.along]
    summed = [tile for tiles, each in zip(made, stored_as, strict=True) if each.along
              for tile in each.laid(tiles)]
    return stored, summed


def stored_outputs(written: Sequence, summed: Sequence, stored_as: Sequence[Tile]) -> tuple:
    """A hooked launch's outputs in `stored_as`' order: each written one (`written`) and each sum along the
    row (its parts' sums, `[rows, parts]` in its dtype, `summed`), each as the launch wrote it."""
    outputs, sums = iter(written), iter(summed)
    return tuple(next(sums) if each.along else next(outputs) for each in stored_as)


@dataclasses.dataclass(frozen=True)
class AtOnce:
    """A hook's function (`Hook.fn`) on a collapsed cotangent (`[..., parts, columns]`) taking every part of
    a tile of its rows at once: `fn(dx, *sides)`, `dx` the tile's cotangent a part (a tuple), each side read
    as its kind across the parts (`KINDS`, `laid`), giving each output's tiles a part, which the launch
    stores a part each or sums over the parts or along the row (`Row`, `RowSums`). Its form is its type:
    only a collapsed norm's reverse takes it (`derivatives.Realization.hooked_parts`); any other hook takes a
    part's tile alone."""

    fn: Callable

    def __call__(self, dx, *sides):
        return self.fn(dx, *sides)


@dataclasses.dataclass(frozen=True)
class Cotangent:
    """A norm reverse's fused consumers of its input's cotangent (`RmsBackward`'s `cotangent`): `fn(dx,
    *sides) -> outputs`, `dx` a tile of the cotangent as its consumers read it, rounded to its stored
    `dtype`, each side tile in its own (`sides`, one a laid operand) at the tile's shape; the algebra pass's
    fill of a norm's hooked reverse (`Realization.hooked`). With `fn` an `AtOnce` (`parted`), its streams'
    consumers at once: `dx` every stream's tile (a tuple a part) and each side read as its kind (`kinds`, a
    collapsed read's sides following named axes, `KINDS`) across the `parts` (`laid`), giving each output's
    tiles a part: a mix's sides formed in the launch (row 15739)."""

    fn: Callable
    dtype: str
    sides: tuple[str, ...]
    kinds: tuple[str, ...] = ()
    parts: int = 1

    @property
    def parted(self) -> bool:
        """Whether it takes every stream's tile at once (`AtOnce`)."""
        return isinstance(self.fn, AtOnce)

    def __call__(self, dx, *sides):
        if not self.parted:
            return self.fn(dx, *sides)
        # Each side's reads as `fn` takes them: a pair's `parts` laid operands one side, `tiles[j][k]`.
        return self.fn(dx, *grouped(self.kinds, self.parts, sides))

    def reads(self, tile: tuple[int, int]) -> tuple:
        """The cotangent's and its sides' reads at a `tile` of rows and columns as the launch reads them
        (`jax.ShapeDtypeStruct`s; `parted`, a parted role's a tuple a part, `rows.PARTED`, and a value a row
        `[rows, 1]`): what its picks key it at (`traced_cotangent`)."""
        if not self.parted:
            return tuple(jax.ShapeDtypeStruct(tile, dtype) for dtype in (self.dtype, *self.sides))
        return ((jax.ShapeDtypeStruct(tile, self.dtype),) * self.parts,
                *reads(self.kinds, self.parts, tile, self.sides))


def traced_cotangent(value) -> str | None:
    """A norm reverse's fused consumers as its picks key them: what they compute (`tuning.program`) at a
    `[2, 3]` tile of the cotangent's dtype and of each side's (`Cotangent.reads`); a key already as it is."""
    if value is None or isinstance(value, str):
        return value
    hook = value.source if isinstance(value, tuning.Prepared) else value
    if not isinstance(hook, Cotangent):
        raise TypeError(f"a norm reverse's cotangent hook is a Cotangent, not {hook!r}")
    return "cotangent:" + tuning.program(hook, *hook.reads((2, 3)))


def streams_consumed(cotangent, parted: bool, dstreams: tuple, held: tuple, dtype) -> tuple:
    """A collapsed reverse's hook's outputs at a tile (`_reverse_rows`' `finish`), each a tuple of tiles a
    stream, `dstreams` read in `dtype`: every stream's tile at once where it reads its sides across the parts
    (`parted`, `Cotangent.parted`: a mix's weights and the cotangents it mixes), else each stream's on its
    own tile, a side its stream's part where it holds the streams' parts."""
    if parted:
        return tuple(map(tuple, cotangent(tuple(dstream.astype(dtype) for dstream in dstreams), *held)))
    each_stream = [cotangent(dstream.astype(dtype), *(
        jnp.broadcast_to(side[part] if isinstance(side, tuple) else side, dstream.shape) for side in held))
        for part, dstream in enumerate(dstreams)]
    return tuple(tuple(made) for made in zip(*each_stream, strict=True))


def hook_dtypes(cotangent, sides: tuple, stored_as: tuple[Tile, ...], side_parts: tuple[str | None, ...], *,
                collapsed: bool) -> tuple[tuple[str, ...], str | None, bool]:
    """A norm reverse's cotangent hook's side dtypes, the dtype its consumers read the cotangent in
    (`Cotangent`'s, its op holding it prepared: `tuning.KernelOp.prepared`) and whether it takes every
    stream's tile at once (`Cotangent.parted`), `((), None, False)` for none. Refused (ValueError) where its
    `sides`, their roles on collapsed rows (`side_parts`) or its outputs (`stored_as`) are not its own, or it
    takes every stream's tile on rows not collapsed, or reduces an output over the parts or along the rows
    (`Row`, `RowSums`) taking a stream's tile alone."""
    stated = cotangent.source if isinstance(cotangent, tuning.Prepared) else cotangent
    if stated is not None and not isinstance(stated, Cotangent):
        raise TypeError(f"a norm reverse's cotangent hook is a Cotangent, not {stated!r}")
    side_dtypes, dx_dtype = ((), None) if stated is None else (stated.sides, stated.dtype)
    parted = stated is not None and stated.parted
    if (cotangent is None) != (not stored_as) or (cotangent is None and sides) or (
            len(sides) != len(side_dtypes)) or len(side_parts) != (len(sides) if collapsed else 0) or (
            parted and not collapsed) or not (parted or not any(each.reduced for each in stored_as)):
        raise ValueError(f"a norm's reverse fuses its cotangent's consumers, its {len(sides)} sides (their "
                         f"parts {side_parts} on collapsed rows) and its outputs {stored_as} those of its "
                         f"hook {cotangent}")
    return side_dtypes, dx_dtype, parted


@dataclasses.dataclass(frozen=True)
class Formed:
    """Streams formed in a row launch from their sides (`rows.reduce_rows`' `formed`: a collapsed norm's,
    `norm_swiglu._collapsed_backward_call`'s, and a hyper-connection's written streams',
    `norm_swiglu.formed_statistics`): `fn(*sides)` gives the streams' `parts` tiles in `dtype`, each side
    read as its kind (`grouped`) in its own of `dtypes`, as the region it stands for reads it (the row
    engine reads every source in fp32). The launch reads the side at `first` (a stream's parts side by
    side, whose rows and width it lays its rows by) first and the rest after in their order (`roles`)."""

    fn: Callable
    kinds: tuple[str, ...]
    dtypes: tuple[str, ...]
    dtype: str
    parts: int
    first: int

    @property
    def order(self) -> tuple[int, ...]:
        """The sides in the launch's order: the one it lays its rows by, then the rest (`ordered`)."""
        return ordered(self.first, len(self.kinds))

    @property
    def roles(self) -> tuple[str | None, ...]:
        """Each of the launch's operands' role among a row's parts (`rows.PARTED`), in its order."""
        return roles([self.kinds[at] for at in self.order], self.parts)

    def __call__(self, *tiles):
        # Each side's reads regrouped as `fn` takes them, in its dtype, then in the hook's order.
        given = dict(zip(self.order, grouped([self.kinds[at] for at in self.order], self.parts, tiles),
                         strict=True))
        return tuple(self.fn(*(jax.tree.map(lambda leaf, dtype=self.dtypes[at]: leaf.astype(dtype), given[at])
                               for at in range(len(self.kinds)))))


def taken(formed) -> Formed:
    """The `Formed` a launch takes as `formed`, itself or the source of its prepared form
    (`tuning.Prepared`)."""
    made = formed.source if isinstance(formed, tuning.Prepared) else formed
    if not isinstance(made, Formed):
        raise TypeError(f"a launch forms its operand by a formed_rows.Formed, not {made!r}")
    return made


def traced(value) -> str | None:
    """A launch's formed operand as its picks key it: what it computes (`tuning.program`) at a `[2, 3]` tile
    of fp32 reads, as the row engine reads its sources; a key already as it is."""
    if value is None or isinstance(value, str):
        return value
    made = taken(value)
    return "formed:" + tuning.program(made, *tile_reads(made))


def tile_reads(made: Formed) -> tuple:
    """`made`'s launch's reads at a `[2, 3]` tile, abstract (`reads`), fp32 as the row engine reads its
    sources: what its picks key it at (`traced`) and its streams' dtype is read from (`formed_sides`)."""
    kinds = [made.kinds[at] for at in made.order]
    count = sum(operands(kind, made.parts) for kind in kinds)
    return reads(kinds, made.parts, (2, 3), (jnp.float32,) * count)


def anchor(hook: Hook, refused: Callable[[str], Exception]) -> int:
    """The side of `hook` (streams formed from its sides) a launch lays its rows by: the one holding a
    stream's parts side by side (`KINDS`' 'rows', `[..., parts, width]`), whose leading dimensions are the
    rows and whose last two the streams' shape; `refused(why)` raised where a side follows no kind's axes
    (`kinds_of`) or none holds a stream's parts."""
    kinds = kinds_of(hook, refused)
    first = next((at for at, kind in enumerate(kinds) if kind == "rows"), None)
    if first is None:
        raise refused(f"none of a formed operand's sides ({kinds}) holds a stream's parts side by side")
    return first


def ordered(first: int, count: int) -> tuple[int, ...]:
    """`count` sides in a launch's order: the one it lays its rows by (`anchor`), then the rest in theirs."""
    return (first, *(at for at in range(count) if at != first))


def formed_sides(hook: Hook, lead: tuple[int, ...], parts: int,
                 refused: Callable[[str], Exception]) -> tuple[Formed, tuple]:
    """`hook` (a `Hook` forming streams `[*lead, parts, width]` from its sides) as a launch takes it: its
    `Formed` and its sides' laid operands (`laid`) in the launch's order (`Formed.order`), `refused(why)`
    raised where a side follows no kind's axes (`kinds_of`), lies on no row of `lead` at its kind's extents,
    or none holds a stream's parts side by side, which the launch lays its rows by."""
    if hook.fn is None:
        raise refused("streams formed by no function")
    kinds, first = kinds_of(hook, refused), anchor(hook, refused)
    groups = laid(hook, kinds, lead, parts, hook.sides[first].value.shape[-1], refused)
    formed = Formed(hook.fn, kinds, tuple(jnp.dtype(side.value.dtype).name for side in hook.sides), "float32",
                    parts, first)
    operands_laid = tuple(each for at in formed.order for each in groups[at])
    # The streams' dtype as the mix forms them on a launch's tiles: its abstract reads (`tile_reads`).
    tiles = jax.eval_shape(formed, *tile_reads(formed))
    dtype = jnp.result_type(*(tile.dtype for tile in tiles))
    return dataclasses.replace(formed, dtype=jnp.dtype(dtype).name), operands_laid
