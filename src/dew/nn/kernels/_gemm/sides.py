"""Dew: a GEMM's hooks' side operands (`hooks.Side`) as its launches take them: each checked against
the launch axes its hook's operands follow (`split`), read at each row by XLA's program (`rows`), squeezed of
its dimensions of one for a launch (`launchable`), or taken as an output's tiles (`finished`); a kernel
gradient's epilogue's over its gradient (`gradient_sides`, `gradient_epilogue`)."""

import dataclasses
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import axes as side_axes_of
from dew.nn.kernels.axes import GROUPS, RUNS, WHOLE_AXIS
from dew.nn.kernels.hooks import Hook, Side

LAUNCH_AXES = {'prologue': ('rows', 'depth'), 'epilogue': ('rows', 'columns')}
"""The launch axes each hook's side operands may follow; `groups` too beside them (`split`), which a launch
reads at its tile's group (`axes.GROUPS`) and XLA's program at each row (`axes.at_rows`)."""


def launch_axis(axis, hook: str):
    """The launch axis a `hook`'s side's `axis` follows: a prologue's block of depths (`axes.depth_blocks`)
    the depth's, any other axis its own."""
    return 'depth' if hook == 'prologue' and side_axes_of.blocks_of(axis) is not None else axis


def in_launch_order(axes: tuple, hook: str) -> bool:
    """Whether a `hook`'s side on `axes` names the launch axes it follows in the order the launch lays its
    tile (`LAUNCH_AXES[hook]`: a prologue's rows before its depth, an epilogue's rows before its columns), so
    a GPU launch reads its tile as it reads its own (`hooks.sides_in_order`)."""
    named = [launch_axis(axis, hook) for axis in axes if launch_axis(axis, hook) in LAUNCH_AXES[hook]]
    return named == sorted(named, key=LAUNCH_AXES[hook].index)


def split(sides: tuple[Side, ...], hook: str,
          group_sizes: jax.Array | np.ndarray | jax.ShapeDtypeStruct | None) -> tuple[tuple, tuple]:
    """A hook's side operands' arrays and their axes (`hooks.Side`), each checked: one axis per dimension,
    each a launch axis the hook's operands follow (a prologue's depth in blocks too, `axes.depth_blocks`, one
    value a block of its depths), `groups` beside no rows (one value a group of the call's, a dense product's
    one group: `axes.GROUPS`) or None for a dimension of one, at least one a launch axis; an epilogue's `runs`
    its runs' axis between its rows and its columns (`axes.RUNS`); an epilogue's `whole` its leading axis held
    whole before its launch axes, its hook taking it entry by entry (`axes.WHOLE_AXIS`, a hook declaring each
    row and column its own, `ColumnLocal(rows_local=True)`), beside no groups, runs or dimension of one: each
    entry a launch's side tile laid whole after the last, as its copy stages it."""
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
        named = [launch_axis(axis, hook) for axis in axes if axis not in (None, GROUPS, RUNS, WHOLE_AXIS)]
        scalar_broadcast = axes == (None,) and array.shape == (1,)
        if (len(axes) != array.ndim or (not named and not scalar_broadcast)
                or any(axis not in LAUNCH_AXES[hook] for axis in named)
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


def rows(arrays: tuple, axes_of: tuple, group_sizes: jax.Array | None, rows: int) -> tuple:
    """The side operands as XLA's program reads them: a `groups` axis as `rows` rows, each its group's
    value (`axes.at_rows`), a `runs` axis as each run's slice in their order (`axes.RUNS`), a `whole` axis
    as the tuple of its entries its hook takes (`axes.entries`), a block of the depth
    (`axes.depth_blocks`) repeated over its depths, every other operand as it is: what the hook's
    derivatives differentiate too, each entry's cotangent its slice's."""
    read = []
    for array, axes in zip(arrays, axes_of, strict=True):
        spans = enumerate(map(side_axes_of.blocks_of, axes))
        blocked = [(at, span) for at, span in spans if span is not None]
        if blocked:
            for at, span in blocked:
                array = jnp.repeat(array, span, axis=at)
            if GROUPS in axes:
                array = side_axes_of.at_rows(array, axes, group_sizes, rows)
            read.append(array)
        elif RUNS in axes:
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
    named = tuple(tuple(axis for axis in axes if axis is not None) for _, axes in expanded)
    squeezed = tuple(
        _squeezed(array, where if kept else ())
        for (array, _), where, kept in zip(expanded, positions, named, strict=True)
    )
    return squeezed, named, positions if any(positions) else ()


def _side_avals(arrays: tuple, axes_of: tuple, rows_n: int) -> list:
    """Abstract shapes matching what `rows()` hands a hook for its explicit side operands."""
    out: list = []
    for array, axes in zip(arrays, axes_of, strict=True):
        shape = list(array.shape)
        for at, axis in enumerate(axes):
            if (span := side_axes_of.blocks_of(axis)) is not None:
                shape[at] *= span
        if GROUPS in axes:
            shape[axes.index(GROUPS)] = rows_n
        if RUNS in axes:
            at = axes.index(RUNS)
            sub = tuple(d for i, d in enumerate(shape) if i != at)
            out.extend(jax.ShapeDtypeStruct(sub, array.dtype) for _ in range(shape[at]))
        elif WHOLE_AXIS in axes:
            at = axes.index(WHOLE_AXIS)
            sub = tuple(d for i, d in enumerate(shape) if i != at)
            out.append(tuple(jax.ShapeDtypeStruct(sub, array.dtype) for _ in range(shape[at])))
        else:
            out.append(jax.ShapeDtypeStruct(tuple(shape), array.dtype))
    return out


def lift_captured(fn: Callable | None, arrays: tuple, axes_of: tuple, hook: str,
                  tile_shape: tuple[int, int], lanes: int, tile_dtype) -> tuple:
    """Lift dynamic/device array captures from a GEMM hook callable into explicit typed `Side` operands
    through `dew._rime.hooks.lift_captures` before `derivatives.bind` so neither `_stated` nor Rime ever
    copies captured device arrays to host."""
    import dataclasses

    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels import tuning
    from dew.nn.kernels._gemm.hooks import (
        ColumnLocal,
        Formed,
        Parted,
        Residualized,
        StatedEpilogue,
        StatedPrologue,
    )

    if fn is None or isinstance(fn, Parted | Formed | Residualized | tuning.Prepared):
        return fn, arrays, axes_of
    if isinstance(fn, ColumnLocal):
        inner = fn.hook
    elif isinstance(fn, StatedEpilogue | StatedPrologue):
        inner = fn.fn
    else:
        inner = fn
    in_avals = [jax.ShapeDtypeStruct(tile_shape, jnp.dtype(tile_dtype))] * lanes
    in_avals.extend(_side_avals(arrays, axes_of, tile_shape[0]))
    lifted = rime_hooks.lift_captures(inner, in_avals, tile_axes=LAUNCH_AXES[hook])
    if not lifted.operands or any(layout is None for layout in lifted.layouts):
        return fn, arrays, axes_of
    extra_arrays: list = []
    extra_axes: list[tuple[str | None, ...]] = []
    for operand, layout in zip(lifted.operands, lifted.layouts, strict=True):
        assert layout is not None
        target_shape, side_axes = layout
        extra_arrays.append(operand if operand.shape == target_shape else operand.reshape(target_shape))
        extra_axes.append(side_axes)
    if isinstance(fn, ColumnLocal):
        wrapped: Callable = dataclasses.replace(fn, hook=lifted.fn)
    elif isinstance(fn, StatedEpilogue | StatedPrologue):
        wrapped = dataclasses.replace(fn, fn=lifted.fn)
    else:
        wrapped = lifted.fn
    return wrapped, (*arrays, *extra_arrays), (*axes_of, *extra_axes)


def lifted(prologue: tuple[Callable | None, tuple, tuple], epilogue: tuple[Callable | None, tuple, tuple],
           shape: tuple[int, int, int], read, accumulators: int) -> tuple:
    """A GEMM's two hooks, each its function, its sides' arrays and their axes, with the arrays the functions
    close over made sides too (`lift_captured`): the prologue's over its tile of `read`, the epilogue's over
    its `accumulators`, for a product of `shape` rows, depth and width."""
    rows, depth, width = shape
    return (*lift_captured(*prologue, 'prologue', (rows, depth), 1, read),
            *lift_captured(*epilogue, 'epilogue', (rows, width), accumulators, jnp.float32))


def _squeezed(array, where: tuple[int, ...]):
    """`array` without its dimensions of one at `where`; an abstract one's shape alone."""
    if not where:
        return array
    if isinstance(array, jax.ShapeDtypeStruct):
        kept = tuple(extent for at, extent in enumerate(array.shape) if at not in where)
        return jax.ShapeDtypeStruct(kept, array.dtype)
    return jnp.squeeze(array, where)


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


@dataclasses.dataclass(frozen=True)
class GradientSideDescriptor:
    """One `gemm_t` epilogue side's callback tile layout and backing-buffer axes (`GRADIENT_AXES`),
    shared across type inference, portable evaluation, shard locality, and native store."""

    backing_axes: tuple[str, ...]
    tile_dims: tuple[int, ...]

    def tile_shape(self, tile: tuple[int, int]) -> tuple[int, ...]:
        return tuple(tile[dim] for dim in self.tile_dims)

    def tile_struct(self, tile: tuple[int, int], dtype) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(self.tile_shape(tile), dtype)


def gradient_side(axes: Sequence[str | None]) -> GradientSideDescriptor:
    """Derive callback tile dimensions and backing-buffer axes for one `gemm_t` epilogue side."""
    backing = tuple(axis for axis in axes if axis is not None)
    return GradientSideDescriptor(backing, tile_dims(backing))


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


def gradient_epilogue(epilogue, sums: jax.Array, arrays: tuple, axes_of: tuple) -> jax.Array:
    """A kernel gradient's `epilogue` over its whole gradient `sums` (`[groups, depth, width]`) as a launch
    runs it a tile at a time: each group's matrix one tile, its group axis mapped apart (`jax.vmap`), never
    merged with its depth, which a mesh may split (`P(None, 'tensor', None)`), and each of its side operands
    (`gradient_sides`' arrays and axes) as its hook holds it at that tile (`gradient_tile`: a tile, a row's
    value a row, a column's a column): XLA's program's and a split's runs' sum's one evaluator (row 17735).
    Each side placed on the dimensions it spans as the sums are on an Explicit mesh, so the hook reads them
    alike: a column's scale split on another axis than the sums' columns (row 18017)."""
    from dew.nn.sharding import explicit_placement, spec_partitions, with_partitions

    placed = explicit_placement(jax.typeof(sums))
    laid = []
    for array, axes in zip(arrays, axes_of, strict=True):
        desc = gradient_side(axes)
        dims = (0, *(1 + dim for dim in desc.tile_dims))
        shape = tuple(sums.shape[dim] for dim in dims)
        source = tuple(dims.index(GRADIENT_AXES.index(axis)) for axis in desc.backing_axes)
        side = jax.lax.broadcast_in_dim(array, shape, source)
        if placed is not None:
            entries = spec_partitions(placed.spec, sums.ndim)
            parts = tuple(entries[dim] for dim in dims)
            spec = with_partitions(jax.typeof(array).sharding.spec, parts)
            side = jax.sharding.reshard(side, jax.sharding.NamedSharding(placed.mesh, spec))
        laid.append(side)
    return jax.vmap(epilogue)(sums, *laid)


def gradient_tile(axes: tuple, tile: tuple[int, int]) -> tuple[int, ...]:
    """The shape a kernel gradient's epilogue side on `axes` takes at a `tile` `[rows, columns]` of its
    gradient, as every launch and XLA's program hand it (`gradient_epilogue`): a tile, a row's value a row,
    or a column's a column (row 17735)."""
    return gradient_side(axes).tile_shape(tile)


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
