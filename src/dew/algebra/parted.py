"""A row-local program over a value's parts unrolled, for a launch's prologue on a tile of its rows.

A region whose every value is led by the same rows and holds past them a row's `parts` (one or two such
dimensions), its `columns` or units (a hyper-connection's mix: `[B, S, 4, D]` streams, a `[B, S, 4, 4]` comb,
a `[B, S, 4]` post, a `[B, S, D]` output) runs on a tile of those rows as its parts' tiles side by side: each
value a tile a part (`[block, 1]` or `[block, columns]`, each side in its own dtype), every contraction over
the parts its sum of products in order, every equation of the region bound on the tiles it reads. The
launch's kernels lower no product over a four-wide axis; the same program over whole arrays split by part is
its portable form (`prologue`).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Collection, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from jax.extend import core as jcore

from dew.algebra import forms
from dew.nn.kernels.templates.placements import PLACEMENTS
from dew.nn.programs import entrywise, shape_of

if TYPE_CHECKING:
    from dew.algebra.fusion import Index

PARTS, COLUMNS = "parts", "columns"
"""A dimension past the rows: a row's parts, or its columns; None for a unit one."""

ROLES = {(PARTS, COLUMNS): ("rows", "parts", "columns"), (PARTS,): ("rows", "parts"),
         (PARTS, PARTS): ("rows", "parts", "parts"), (COLUMNS,): ("rows", "columns"), (): ("rows",)}
"""Each side's dimensions past the rows (its units dropped) and the axes its launch reads it by
(`templates.hooks.Side`, 'rows' every one of the rows): a row's parts side by side, a value a part, a value a
pair of parts (the first part's index the outer), a row's own columns, a value a row."""

_LAYOUTS = frozenset({jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p, jax.lax.transpose_p,
                      jax.lax.dot_general_p, jax.lax.reduce_sum_p, *PLACEMENTS})
_CONTRACTIONS = (jax.lax.dot_general_p, jax.lax.reduce_sum_p)


class _Unrolled(NamedTuple):
    """A value of the region on a tile: its dimensions past the rows (`roles`) and its tiles, one for each
    index over its parts dimensions in order (`tiles`, `()` for none)."""

    roles: tuple[str | None, ...]
    tiles: dict[tuple[int, ...], jax.Array]

    def at(self, index: tuple[int, ...]) -> jax.Array:
        return self.tiles[index]

    @property
    def counted(self) -> int:
        return sum(role == PARTS for role in self.roles)


def roles(shape: Sequence[int], rows: int, parts: int, columns: int) -> tuple[str | None, ...] | None:
    """The roles of a value of `shape` past its `rows` leading dimensions (`PARTS`, `COLUMNS`, None), None
    where one is neither (or the parts and the columns are alike, which nothing tells apart)."""
    if parts == columns or parts < 2 or len(shape) < rows:
        return None
    kinds = [PARTS if extent == parts else COLUMNS if extent == columns else None if extent == 1 else ""
             for extent in shape[rows:]]
    return None if "" in kinds or kinds.count(COLUMNS) > 1 else tuple(kinds)


def unrolls(equations: Sequence[jcore.JaxprEqn], rows: int, parts: int, columns: int) -> bool:
    """Whether `prologue` binds each of `equations` over its values' parts: an entrywise one, or a layout, a
    contraction over a row's parts (never its columns) of whole products (`precision.exact_products`) or a
    sum of its rows' own parts, every value it reads and makes an array led by the `rows` and holding past
    them parts, columns or units alone, all on one mesh (`forms.one_mesh`: a reshard between an Auto mesh
    and an Explicit one is a boundary no region holds) and a placement among them moving none (its value's
    sharding and manual axes as its operand's: a tile is placed already, so the launch forming it would
    make the operand's placement, not the one the program states)."""
    for equation in equations:
        if (equation.effects or not (entrywise(equation.primitive) or equation.primitive in _LAYOUTS)
                or not forms.of_arrays(equation) or not forms.one_mesh(equation)):
            return False
        if equation.primitive in PLACEMENTS:
            given, placed = forms.aval(equation.invars[0]), forms.aval(equation.outvars[0])
            if given.sharding != placed.sharding or given.mat != placed.mat:
                return False
        for var in (*equation.invars, *equation.outvars):
            if isinstance(var, jcore.Literal) or not shape_of(var):
                continue
            if roles(shape_of(var), rows, parts, columns) is None:
                return False
        if equation.primitive is jax.lax.dot_general_p:
            # A contraction of a row's parts alone (`_contracted`): one dimension of each operand, a parts'.
            (contracted, batched) = equation.params["dimension_numbers"]
            if (tuple(batched[0]) != tuple(range(rows)) or tuple(batched[1]) != tuple(range(rows))
                    or len(contracted[0]) != 1 or len(contracted[1]) != 1):
                return False
            held = [roles(shape_of(var), rows, parts, columns) or () for var in equation.invars[:2]]
            if any(axes[0] - rows >= len(own) or own[axes[0] - rows] != PARTS
                   for own, axes in zip(held, contracted, strict=True)):
                return False
            # Whole products summed in fp32 compute the product its precision states (not a TF32 one's).
            from dew.nn.precision import exact_products

            dtypes = {forms.aval(var).dtype for var in equation.invars[:2]}
            if len(dtypes) != 1 or not exact_products(equation.params.get("precision"), dtypes.pop()):
                return False
        elif equation.primitive is jax.lax.broadcast_in_dim_p:
            operand = equation.invars[0]
            dims = tuple(equation.params["broadcast_dimensions"])
            if shape_of(operand) and dims[:rows] != tuple(range(rows)):
                return False
        elif equation.primitive is jax.lax.transpose_p:
            if tuple(equation.params["permutation"])[:rows] != tuple(range(rows)):
                return False
        elif equation.primitive is jax.lax.reduce_sum_p:
            held = roles(shape_of(equation.invars[0]), rows, parts, columns) or ()
            if any(axis < rows or held[axis - rows] == COLUMNS for axis in equation.params["axes"]):
                return False
        elif equation.primitive is jax.lax.reshape_p:
            before, after = shape_of(equation.invars[0]), tuple(equation.params["new_sizes"])
            if (equation.params.get("dimensions") is not None or before[:rows] != after[:rows]
                    or [e for e in before[rows:] if e != 1] != [e for e in after[rows:] if e != 1]):
                return False
    return True


def prologue(equations: Sequence[jcore.JaxprEqn], sides: Sequence[jcore.Var], formed: jcore.Var, rows: int,
             parts: int, columns: int) -> Callable:
    """The region's `equations` (`unrolls`) as a launch's prologue: called with each of `sides` as its
    launch reads it (its units dropped; a tuple of a tile a part, a value a part, j-major values a pair of
    parts, or one tile, `ROLES`), it returns `formed`'s tiles, one a part, in its dtype, every rounding the
    region's own. Over whole arrays split by part, the same program."""
    stated = [roles(shape_of(var), rows, parts, columns) or () for var in sides]  # Each `unrolls`'.

    def run(*given):
        values: dict[jcore.Var, _Unrolled] = {}
        for var, own, value in zip(sides, stated, given, strict=True):
            values[var] = _given(own, value, parts)
        for equation in equations:
            operands = [_operand(atom, values) for atom in equation.invars]
            values[equation.outvars[0]] = _bound(equation, operands, rows, parts, columns)
        made, dtype = values[formed], forms.aval(formed).dtype
        return tuple(_converted(made.at((part,)), dtype) for part in range(parts))

    return run


class Forming(NamedTuple):
    """A value a launch forms on its tiles (`forming`): the value (`read`), its region's equations' places in
    order, the values the region reads from elsewhere (`sides`, in their first reads' order) and the axes
    each follows by name (`axes`, `ROLES`'), the count of the value's (`[*rows, parts, columns]`) leading
    dimensions its rows are, and the program making its tiles a part each from its sides' reads
    (`prologue`)."""

    read: jcore.Var
    places: tuple[int, ...]
    sides: tuple[jcore.Var, ...]
    axes: tuple[tuple[str, ...], ...]
    rows: int
    program: Callable

    def laid(self, values: Sequence) -> tuple:
        """Its sides' `values` as its launch reads them (`templates.hooks.Side`): each by the axes it follows
        (`axes`), its unit dimensions past its rows dropped, its rows as handed (a map's device's own)."""
        from dew.nn.kernels.templates.hooks import Side

        return tuple(Side(jnp.reshape(value, (*jnp.shape(value)[:self.rows], *(
            extent for extent in jnp.shape(value)[self.rows:] if extent != 1))), axes)
            for value, axes in zip(values, self.axes, strict=True))

    def contracts(self, jaxpr: jcore.Jaxpr) -> bool:
        """Whether its region sums over a row's parts (a mix's product): what forming it in a launch saves,
        a value XLA writes for its reader alone (XLA fuses none into a product's consumer)."""
        return any(jaxpr.eqns[at].primitive in _CONTRACTIONS for at in self.places)


def forming(index: Index, read: jcore.Var, readers: set[int], rows: int, parts: int, columns: int,
            held: set[int], pulled: Collection[jcore.Var] = (), *, written: bool = False) -> Forming | None:
    """The region making `read` that a launch may form on its tiles (`Forming`): `read` made by an equation
    `prologue` binds (`unrolls`), none of them `held`, read by `readers` alone (any reader where the launch
    writes it, `written`), and every equation before it of such making a value the region alone reads (one
    `readers` read too is theirs to read as the program makes it, a side of theirs: a residual a hook's chain
    reads both as it is and rounded, whose making a region taking it would leave its other read without);
    the values it reads from elsewhere its sides, each led by `read`'s rows and holding past them a row's
    parts, a pair of them, its columns or nothing (`ROLES`), none of `pulled`; None where no such region
    is."""
    jaxpr, shape = index.jaxpr, shape_of(read)
    if read not in index.producer or (not written and (
            read in index.escaping or not index.readers.get(read, set()) <= readers)):
        return None

    def bound(at: int) -> bool:
        equation = jaxpr.eqns[at]
        return at not in held and len(equation.outvars) == 1 and unrolls([equation], rows, parts, columns)

    # Every equation `prologue` binds before the value's, then those making a value read outside them.
    region, pending = set(), [index.producer[read]]
    while pending:
        at = pending.pop()
        if at in region or not bound(at):
            continue
        region.add(at)
        pending += [index.producer[var] for var in jaxpr.eqns[at].invars
                    if isinstance(var, jcore.Var) and var in index.producer]
    def read_outside(var) -> bool:
        # The value the region forms by `readers` too; every other by the region alone.
        within = region | readers if var is read else region
        return var in index.escaping or not index.readers.get(var, set()) <= within

    while read_out := {at for at in region for var in jaxpr.eqns[at].outvars
                       if not (written and var is read) and read_outside(var)}:
        region -= read_out
    if index.producer[read] not in region:
        return None
    places = tuple(sorted(region))
    made = {var for at in places for var in jaxpr.eqns[at].outvars}
    sides = tuple(dict.fromkeys(var for at in places for var in jaxpr.eqns[at].invars
                                if isinstance(var, jcore.Var) and var not in made))
    axes = []
    for var in sides:
        own = roles(shape_of(var), rows, parts, columns)
        named = None if own is None else ROLES.get(tuple(role for role in own if role is not None))
        if var in pulled or shape_of(var)[:rows] != shape[:rows] or named is None:
            return None
        axes.append(named)
    return Forming(read, places, sides, tuple(axes), rows,
                   prologue([jaxpr.eqns[at] for at in places], sides, read, rows, parts, columns))


def _given(own: tuple[str | None, ...], value, parts: int) -> _Unrolled:
    """A side's tiles as its launch hands them (`ROLES`), placed by index over its parts dimensions."""
    counted = sum(role == PARTS for role in own)
    if counted == 0:
        return _Unrolled(own, {(): value})
    if counted == 1:
        return _Unrolled(own, {(part,): value[part] for part in range(parts)})
    return _Unrolled(own, {(first, second): value[first][second]
                           for first in range(parts) for second in range(parts)})


def _operand(atom, values: dict) -> _Unrolled:
    if isinstance(atom, jcore.Literal):
        return _Unrolled((), {(): atom.val})
    if atom in values:
        return values[atom]
    raise ValueError(f"a prologue's equation reads {atom}, which neither its sides nor its equations make")


def _aligned(tiles: Sequence[jax.Array]) -> list[jax.Array]:
    """Tiles of one index laid alike: a value a row (`[block]` or `[block, 1]`) spread over the columns where
    another holds them, a scalar over the rows."""
    lifted = [tile[:, None] if jnp.ndim(tile) == 1 else tile for tile in tiles]
    shape = jnp.broadcast_shapes(*(jnp.shape(tile) for tile in lifted))
    return [jnp.broadcast_to(tile, shape) for tile in lifted]


def _indices(count: int, parts: int):
    return itertools.product(range(parts), repeat=count)


def _bound(equation: jcore.JaxprEqn, operands: Sequence[_Unrolled], rows: int, parts: int,
           columns: int) -> _Unrolled:
    """`equation` bound over its operands' tiles (`unrolls`)."""
    primitive, params = equation.primitive, dict(equation.params)
    (out,) = equation.outvars
    made = roles(shape_of(out), rows, parts, columns) if shape_of(out) else ()
    assert made is not None, "a prologue's value of the region's roles alone (`unrolls`)"
    if primitive is jax.lax.dot_general_p:
        return _contracted(equation, operands, made, rows, parts)
    if primitive is jax.lax.reduce_sum_p:
        (operand,) = operands
        summed = [axis - rows for axis in params["axes"]]
        kept = [place for place, role in enumerate(operand.roles) if place not in summed]
        positions = [sum(role == PARTS for role in operand.roles[:place])
                     for place in range(len(operand.roles))]
        tiles = {}
        for index in _indices(operand.counted, parts):
            key = tuple(index[positions[place]] for place in kept if operand.roles[place] == PARTS)
            tile = operand.at(index)
            tiles[key] = tile if key not in tiles else tiles[key] + tile
        return _Unrolled(made, tiles)
    if primitive is jax.lax.transpose_p:
        (operand,) = operands
        order = [axis - rows for axis in params["permutation"][rows:]]
        parted = [place for place in order if operand.roles[place] == PARTS]
        own = [place for place, role in enumerate(operand.roles) if role == PARTS]
        tiles = {tuple(index[own.index(place)] for place in parted): operand.at(index)
                 for index in _indices(operand.counted, parts)}
        return _Unrolled(made, tiles)
    if primitive is jax.lax.broadcast_in_dim_p:
        (operand,) = operands
        # The result's place of each of the operand's dimensions past the rows (a scalar's: none).
        dims = ([dim - rows for dim in params["broadcast_dimensions"][rows:]] if shape_of(equation.invars[0])
                else [])
        from_operand = [dims[place] for place, role in enumerate(operand.roles) if role == PARTS]
        spread = COLUMNS in made and COLUMNS not in operand.roles
        tiles = {}
        for index in _indices(sum(role == PARTS for role in made), parts):
            parted = [place for place, role in enumerate(made) if role == PARTS]
            tile = operand.at(tuple(index[parted.index(place)] for place in from_operand))
            if spread and jnp.ndim(tile) == 1:
                tile = jnp.broadcast_to(tile[:, None], (tile.shape[0], columns))
            tiles[index] = tile
        return _Unrolled(made, tiles)
    if primitive in (jax.lax.reshape_p, jax.lax.squeeze_p, *PLACEMENTS):
        # A tile is placed already (`PLACEMENTS`), and laid by its parts alone.
        (operand,) = operands
        return _Unrolled(made, dict(operand.tiles))
    # Entrywise: each index's tiles, every operand of the result's roles or a scalar.
    params = {name: None if name == "sharding" else value for name, value in params.items()}
    tiles = {}
    for index in _indices(sum(role == PARTS for role in made), parts):
        read = _aligned([operand.at(index if operand.counted else ()) for operand in operands])
        converts = primitive is jax.lax.convert_element_type_p
        tiles[index] = (_converted(read[0], params["new_dtype"]) if converts
                        else primitive.bind(*read, **params))
    return _Unrolled(made, tiles)


def _converted(tile: jax.Array, dtype) -> jax.Array:
    """`tile` in `dtype`, a narrowing float conversion rounded explicitly (`precision.rounded_to`): XLA's
    excess precision elides a narrowing cast a widening one follows, as the launch's fp32 read of a tile is,
    where the region stores the value narrowed."""
    from dew.nn.precision import rounded_to

    if (jnp.issubdtype(dtype, jnp.floating) and jnp.issubdtype(tile.dtype, jnp.floating)
            and jnp.finfo(dtype).bits < jnp.finfo(tile.dtype).bits):
        tile = rounded_to(tile, dtype)
    return tile.astype(dtype)


def _contracted(equation: jcore.JaxprEqn, operands: Sequence[_Unrolled], made, rows: int,
                parts: int) -> _Unrolled:
    """A contraction of one parts dimension of each operand, batched over the rows: each result index's
    sum over the contracted part of the operands' products at it, in order, accumulated as a GPU's product
    does (at least fp32, its products and partial sums unrounded) and rounded once to the result's dtype."""
    left, right = operands
    ((into_left,), (into_right,)), _ = equation.params["dimension_numbers"]
    into_left, into_right = into_left - rows, into_right - rows
    dtype = forms.aval(equation.outvars[0]).dtype
    wide = jnp.promote_types(dtype, jnp.float32) if jnp.issubdtype(dtype, jnp.floating) else dtype
    free_left = [place for place in range(len(left.roles)) if place != into_left]
    free_right = [place for place in range(len(right.roles)) if place != into_right]
    left_parts = [place for place in free_left if left.roles[place] == PARTS]
    right_parts = [place for place in free_right if right.roles[place] == PARTS]
    left_own = [place for place, role in enumerate(left.roles) if role == PARTS]
    right_own = [place for place, role in enumerate(right.roles) if role == PARTS]
    tiles = {}
    for index in _indices(len(left_parts) + len(right_parts), parts):
        chosen_left = dict(zip(left_parts, index[:len(left_parts)], strict=True))
        chosen_right = dict(zip(right_parts, index[len(left_parts):], strict=True))

        def product(part: int, chosen_left=chosen_left, chosen_right=chosen_right) -> jax.Array:
            at_left = tuple(part if place == into_left else chosen_left[place] for place in left_own)
            at_right = tuple(part if place == into_right else chosen_right[place] for place in right_own)
            a, b = _aligned([left.at(at_left).astype(wide), right.at(at_right).astype(wide)])
            return a * b

        total = product(0)
        for part in range(1, parts):  # In order.
            total = total + product(part)
        tiles[index] = _converted(total, dtype)
    return _Unrolled(made, tiles)
