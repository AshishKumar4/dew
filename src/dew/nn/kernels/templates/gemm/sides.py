"""Dew: a GEMM's hooks' side operands (`templates.hooks.Side`) as its launches take them: each checked against
the launch axes its hook's operands follow (`split`), read at each row by XLA's program (`rows`), squeezed of
its dimensions of one for a launch (`launchable`), or taken as an output's tiles (`finished`); a kernel
gradient's epilogue's over its gradient (`gradient_sides`, `gradient_epilogue`)."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels.templates import axes as side_axes_of
from dew.nn.kernels.templates.axes import GROUPS, RUNS, WHOLE_AXIS
from dew.nn.kernels.templates.hooks import Hook, Side

LAUNCH_AXES = {'prologue': ('rows', 'depth'), 'epilogue': ('rows', 'columns')}
"""The launch axes each hook's side operands may follow; `groups` too beside them (`split`), which a launch
reads at its tile's group (`axes.GROUPS`) and XLA's program at each row (`axes.at_rows`)."""


def in_launch_order(axes: tuple, hook: str) -> bool:
    """Whether a `hook`'s side on `axes` names the launch axes it follows in the order the launch lays its
    tile (`LAUNCH_AXES[hook]`: a prologue's rows before its depth, an epilogue's rows before its columns), so
    a GPU launch reads its tile as it reads its own (`hooks.sides_in_order`)."""
    named = [axis for axis in axes if axis in LAUNCH_AXES[hook]]
    return named == sorted(named, key=LAUNCH_AXES[hook].index)


def split(sides: tuple[Side, ...], hook: str,
          group_sizes: jax.Array | np.ndarray | jax.ShapeDtypeStruct | None) -> tuple[tuple, tuple]:
    """A hook's side operands' arrays and their axes (`hooks.Side`), each checked: one axis per dimension,
    each a launch axis the hook's operands follow, `groups` beside no rows (one value a group of the call's,
    a dense product's one group: `axes.GROUPS`) or None for a dimension of one, at least one a launch
    axis; an epilogue's `runs` its runs' axis between its rows and its columns (`axes.RUNS`); an epilogue's
    `whole` its leading axis held whole before its launch axes, its hook taking it entry by entry
    (`axes.WHOLE_AXIS`, a hook declaring each row and column its own, `ColumnLocal(rows_local=True)`),
    beside no groups, runs or dimension of one: each entry a launch's side tile laid whole after the last,
    as its copy stages it."""
    groups = 1 if group_sizes is None else group_sizes.shape[0]
    arrays, axes_of = [], []
    for side in sides:
        array, axes = side.value, tuple(side.axes)
        if RUNS in axes and (hook != 'epilogue' or axes != ('rows', RUNS, 'columns')):
            raise ValueError(f"a side operand's runs lie between an epilogue's rows and columns "
                             f"('rows', {RUNS!r}, 'columns'), not {hook} axes {axes}")
        if WHOLE_AXIS in axes and (hook != 'epilogue' or axes[0] != WHOLE_AXIS
                                   or axes.count(WHOLE_AXIS) != 1
                                   or any(axis in (None, GROUPS, RUNS) for axis in axes)):
            raise ValueError(f"a side operand's axis held whole ({WHOLE_AXIS!r}) is an epilogue's leading "
                             f"one, beside no groups, runs or dimension of one, not {hook} axes {axes}")
        named = [axis for axis in axes if axis not in (None, GROUPS, RUNS, WHOLE_AXIS)]
        if (len(axes) != array.ndim or not named or any(axis not in LAUNCH_AXES[hook] for axis in named)
                or any(extent != 1 for axis, extent in zip(axes, array.shape, strict=True) if axis is None)):
            raise ValueError(f"a {hook} side operand of shape {array.shape} does not take axes {axes}: one "
                             f"per dimension, each one of {LAUNCH_AXES[hook]}, {GROUPS!r} beside one, or "
                             f"None for a dimension of one")
        if GROUPS in axes and ('rows' in axes or axes.count(GROUPS) != 1
                               or array.shape[axes.index(GROUPS)] != groups):
            raise ValueError(f"a {hook} side operand of shape {array.shape} on axes {axes} names groups "
                             f"once, beside no rows, at the call's {groups} groups")
        arrays.append(array)
        axes_of.append(axes)
    return tuple(arrays), tuple(axes_of)


def rows(arrays: tuple, axes_of: tuple, group_sizes: jax.Array, rows: int) -> tuple:
    """The side operands as XLA's program reads them: a `groups` axis as `rows` rows, each its group's
    value (`axes.at_rows`), a `runs` axis as each run's slice in their order (`axes.RUNS`), a `whole` axis
    as the tuple of its entries its hook takes (`axes.entries`), every other operand as it is: what the
    hook's derivatives differentiate too, each entry's cotangent its slice's."""
    read = []
    for array, axes in zip(arrays, axes_of, strict=True):
        if RUNS in axes:
            at = axes.index(RUNS)
            read.extend(jax.lax.index_in_dim(array, run, at, keepdims=False)
                        for run in range(array.shape[at]))
        elif GROUPS in axes:
            read.append(side_axes_of.at_rows(array, axes, group_sizes, rows))
        else:
            read.append(side_axes_of.entries(array, axes))
    return tuple(read)


def launchable(arrays: tuple, axes_of: tuple) -> tuple[tuple, tuple, tuple]:
    """The side operands and axes a launch takes, each dimension of one squeezed out, and each one's
    positions of them, which the launch gives the hook back (`Hooks`); a `runs` side its runs flattened
    (`[rows, runs * columns]`, a view), one of the launch's sides a run along the run's own column axis
    (`axes.run_axis`), each reading the one array, as XLA's program reads each run (`rows`); an abstract
    operand's (`jax.ShapeDtypeStruct`, a pricing's stand-in) its shape so laid; a `whole` axis named with
    its extent (`axes.whole_axis`), which the launch's readers of its tile's shape take there."""
    expanded = []
    for array, axes in zip(arrays, axes_of, strict=True):
        if WHOLE_AXIS in axes:
            at = axes.index(WHOLE_AXIS)
            expanded.append((array, (*axes[:at], side_axes_of.whole_axis(array.shape[at]), *axes[at + 1:])))
            continue
        if RUNS not in axes:
            expanded.append((array, axes))
            continue
        rows, runs, columns = array.shape
        flat = (jax.ShapeDtypeStruct((rows, runs * columns), array.dtype)
                if isinstance(array, jax.ShapeDtypeStruct) else array.reshape(rows, runs * columns))
        expanded.extend((flat, ('rows', side_axes_of.run_axis(run, runs))) for run in range(runs))
    positions = tuple(tuple(i for i, axis in enumerate(axes) if axis is None) for _, axes in expanded)
    squeezed = tuple(_squeezed(array, where) for (array, _), where in zip(expanded, positions, strict=True))
    named = tuple(tuple(axis for axis in axes if axis is not None) for _, axes in expanded)
    return squeezed, named, positions if any(positions) else ()


def _squeezed(array, where: tuple[int, ...]):
    """`array` without its dimensions of one at `where`; an abstract one's shape alone."""
    if not where:
        return array
    if isinstance(array, jax.ShapeDtypeStruct):
        kept = tuple(extent for at, extent in enumerate(array.shape) if at not in where)
        return jax.ShapeDtypeStruct(kept, array.dtype)
    return jnp.squeeze(array, where)


def whole_refusal(axes_of: tuple, family) -> str | None:
    """Why a launch on `family` reads none of its epilogue's sides on `axes_of` held whole along their
    leading axis (`axes.whole_axis`): one asynchronous copy stages each with its tile (`ring_family`'s TMA,
    `mosaic.Family.copy_extent`; none elsewhere: mma.sync's copies go through registers, a TPU's its own),
    its whole extent at most one copy's. None where it reads none."""
    for axes in axes_of:
        extent = side_axes_of.whole_of(axes[0]) if axes else None
        if extent is None:
            continue
        if family.copy_extent is None:
            return f"{family.name} stages no side held whole by one copy"
        if extent > family.copy_extent:
            return f"a side held whole along {extent} entries passes one copy's {family.copy_extent}"
    return None


def runs_refusal(axes_of: tuple, pieces: tuple[int, ...], family) -> str | None:
    """Why a launch on `family` whose epilogue reads `runs` sides (`axes.run_axis`, sides on `axes_of`)
    reads none at tiles whose columns are read out in `pieces` (its tile's, each piece its issuer reads out
    at once, its staged chunk): each piece whole `wide.UNIT`s, each holding every run's same columns, which
    the hook splits (`wide.split`) and each run's tile meets at its own (a run's copy at an origin stated
    a multiple of its width, `axes.run_columns`, which a warpgroup MMA's register load of it takes); on an
    mma.sync issuer, whose warps may split a share's columns 16 or 32 at a time
    (`mosaic_sm80.MmaIssuer.specialized`), no more than two runs, each `wide.GROUP`. None where it reads
    none."""
    from dew.nn.kernels.templates import mosaic_sm80
    from dew.nn.kernels.templates.gemm import wide

    ways = max(map(side_axes_of.runs_in, axes_of), default=1)
    if ways == 1:
        return None
    if ways > 2 and isinstance(family, mosaic_sm80.MmaIssuer):
        return f"an mma.sync tile's warps may split the {wide.run_columns(ways)}-column runs of {ways} sides"
    if any(piece % wide.UNIT for piece in pieces):
        return (f"a tile read out in {pieces} columns holds no whole {wide.UNIT}-column units of its sides' "
                "runs")
    return None


def finished(epilogue: Hook) -> tuple[Callable, tuple[jax.Array, ...]]:
    """A finished product's epilogue as its launch takes it: its function, which it needs, and its side
    operands, each a tile of the output's (`[rows, columns]`, `LAUNCH_AXES['epilogue']`)."""
    if epilogue.fn is None:
        raise ValueError("a finished product takes an epilogue")
    if any(tuple(side.axes) != LAUNCH_AXES['epilogue'] for side in epilogue.sides):
        raise ValueError(f"a finished product's epilogue takes side tiles on {LAUNCH_AXES['epilogue']}, not "
                         f"{[side.axes for side in epilogue.sides]}")
    return epilogue.fn, tuple(side.value for side in epilogue.sides)


GRADIENT_AXES = (GROUPS, 'rows', 'columns')
"""A kernel gradient's axes (`gemm.gemm_t`'s `[groups, depth, width]`), its depth its launch's tile's rows."""


def gradient_sides(sides: tuple[Side, ...]) -> tuple[tuple, tuple]:
    """A kernel gradient's epilogue's side operands (`gemm.gemm_t`'s `Hook` sides, each on some of
    `GRADIENT_AXES` in their order, a dimension each, as `mosaic_tgmm.tgmm` reads its tile's): their arrays
    and axes; refused (`ValueError`) on any other axes."""
    for side in sides:
        axes = tuple(side.axes)
        if (not axes or len(axes) != side.value.ndim or any(axis not in GRADIENT_AXES for axis in axes)
                or list(axes) != sorted(axes, key=GRADIENT_AXES.index)):
            raise ValueError(f"a kernel gradient's epilogue side lies on {GRADIENT_AXES} in order, a "
                             f"dimension each, not {axes} of shape {side.value.shape}")
    return tuple(side.value for side in sides), tuple(tuple(side.axes) for side in sides)


def _whole(arrays: tuple, axes_of: tuple, shape: tuple[int, ...]) -> tuple:
    """A kernel gradient's epilogue's side operands (`gradient_sides`') each broadcast across the whole
    gradient of `shape` (`[groups, depth, width]`): as XLA's program and a split's runs read them, where a
    launch reads each tile's."""
    return tuple(jnp.broadcast_to(jnp.reshape(array, tuple(
        array.shape[axes.index(name)] if name in axes else 1 for name in GRADIENT_AXES)), shape)
        for array, axes in zip(arrays, axes_of, strict=True))


def gradient_epilogue(epilogue, sums: jax.Array, arrays: tuple, axes_of: tuple) -> jax.Array:
    """A kernel gradient's `epilogue` over its whole gradient `sums` (`[groups, depth, width]`) as a launch
    runs it a tile at a time: each group's matrix one tile, its group axis mapped apart (`jax.vmap`), never
    merged with its depth, which a mesh may split (`P(None, 'tensor', None)`), and each of its side operands
    (`gradient_sides`' arrays and axes) as its hook holds it at that tile (`gradient_tile`: a tile, a row's
    value a row, a column's a column): XLA's program's and a split's runs' sum's one evaluator (row 17735).
    Each side placed on the dimensions it spans as the sums are on an Explicit mesh, so the hook reads them
    alike: a column's scale split on another axis than the sums' columns (row 18017)."""
    from dew.nn.sharding import explicit_placement, spec_partitions

    placed = explicit_placement(jax.typeof(sums))
    laid = []
    for whole, axes in zip(_whole(arrays, axes_of, sums.shape), axes_of, strict=True):
        # The tile's dimensions it spans (`tile_dims`), each of the sums' past their group axis.
        spanned = tile_dims(axes)
        side = whole[(slice(None), *(slice(None) if dim in spanned else 0 for dim in (0, 1)))]
        if placed is not None:
            entries = spec_partitions(placed.spec, sums.ndim)
            side = jax.sharding.reshard(side, jax.sharding.NamedSharding(
                placed.mesh, jax.sharding.PartitionSpec(entries[0], *(entries[1 + dim] for dim in spanned))))
        laid.append(side)
    return jax.vmap(epilogue)(sums, *laid)


def gradient_tile(axes: tuple, tile: tuple[int, int]) -> tuple[int, ...]:
    """The shape a kernel gradient's epilogue side on `axes` takes at a `tile` `[rows, columns]` of its
    gradient, as every launch and XLA's program hand it (`gradient_epilogue`): a tile, a row's value a row,
    or a column's a column (row 17735)."""
    return tuple(tile[dim] for dim in tile_dims(axes))


def gradient_probe(epilogue: Callable, sides: tuple, axes_of: tuple) -> tuple[jax.ShapeDtypeStruct, ...]:
    """The operands a kernel gradient's `epilogue` is traced at for what it stores (`gemm._summed_dtype`): an
    fp32 tile of 8 rows by 8 columns as the hook takes one (`locality.dense_hook_shape`: whole units of a
    unit it is declared local at, a block-wise update's 32), and each of `sides` at that tile on its axes
    (`gradient_tile`)."""
    from dew.nn.kernels.templates.gemm.locality import dense_hook_shape

    tile = dense_hook_shape(epilogue, (8, 8))
    return (jax.ShapeDtypeStruct(tile, jnp.float32), *(
        jax.ShapeDtypeStruct(gradient_tile(axes, tile), side.dtype)
        for side, axes in zip(sides, axes_of, strict=True)))


def tile_dims(axes: tuple) -> tuple[int, ...]:
    """The dimensions of its tile a kernel gradient's epilogue side on `axes` spans as every launch and XLA's
    program hand it (`gradient_tile`): both, a row's value its rows', or a column's its columns'."""
    rowed, columned = _held(axes)
    return (0, 1) if rowed and columned else (0,) if rowed else (1,)


def _held(axes: tuple) -> tuple[bool, bool]:
    """Whether a kernel gradient's epilogue side on `axes` holds a value a row and a value a column of its
    hook's tile (`axes.hook_axes`, its tile one group's: a matrix's own column a column at its group; a
    side of its groups alone its group's value over the tile's rows)."""
    held = side_axes_of.hook_axes(axes, selected=True)
    return 'rows' in held or held == (GROUPS,), 'columns' in held


def matrix_sides(sides: tuple[Side, ...], shape: tuple[int, ...]) -> tuple[tuple, tuple] | None:
    """A matrix's cotangent's sides (`Side(array, dims)`, `dims` the dimensions of the matrix of `shape`,
    `[depth, width]` or `[groups, depth, width]`, it spans in order; none, a scalar's) as its kernel
    gradient's epilogue reads them (`gradient_sides`' arrays and axes, `GRADIENT_AXES` by the matrix's
    dimensions, a scalar a value each column, a predicate's or an integer's as int32 and a narrow float's as
    fp32, which a launch stages: `hooks.MatrixCotangent` casts each back); None where one spans other
    dimensions or other extents."""
    names = GRADIENT_AXES[len(GRADIENT_AXES) - len(shape):]
    arrays, axes_of = [], []
    for side in sides:
        dims = tuple(side.axes)
        if not dims and side.value.ndim == 0:
            staged = jnp.float32 if jnp.issubdtype(side.value.dtype, jnp.floating) else jnp.int32
            arrays.append(jnp.broadcast_to(side.value.astype(staged), (shape[-1],)))
            axes_of.append(('columns',))
            continue
        if (list(dims) != sorted(set(dims)) or any(dim not in range(len(shape)) for dim in dims)
                or tuple(side.value.shape) != tuple(shape[dim] for dim in dims)):
            return None
        arrays.append(side.value)
        axes_of.append(tuple(names[dim] for dim in dims))
    return tuple(arrays), tuple(axes_of)
