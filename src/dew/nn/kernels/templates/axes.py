"""Named axes (design §6, the view vocabulary's first part): a template operand's axes by launch name ('rows',
'depth', 'columns'), and what a launch takes of it, axis by axis, from facts it states by name: a block's
extents, a view's slices, a step's block indices. Every backend's launch reads them so (Mosaic GPU's and TPU's
mainloops, Pallas-Triton's), instead of each spelling the per-axis comprehension its own way."""

import json
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.xla_metadata import set_xla_metadata

from dew.mesh import explicit_placement
from dew.nn.sharding import explicit_spec, spec_partitions, whole_along

WHOLE = slice(None)
"""An axis taken whole (a view's slice along an axis it does not cut)."""

GROUPS = 'groups'
"""A side operand's axis of one value a group (`dew.nn.kernels.gemm`'s, row 3963): a launch reads the operand
at its tile's group (`at_group`), the axis indexed away (`held`), and hands its hook the value at each of the
tile's rows (`by_rows`), as the portable program reads it repeated at each row."""


RUNS = 'runs'
"""An epilogue side operand's axis of the runs a narrowed output is computed from (`quantized.Form.narrowed`,
row 16710): `[rows, runs, columns]`, its columns the narrowed output's, each run's laid as its own matrix's.
A launch interleaving the runs' matrices a column run at a time (`templates.gemm.wide.interleaved`) reads it a
run at a time: its runs flattened `[rows, runs * columns]`, each run a side of the launch along its own
column axis (`run_axis`), its tile `[rows, columns / runs]` of the accumulator's columns at the run's own
(`run_origins`), its hook taking each run's tile in their order where the operand's was; XLA's program reads
each run's slice (`templates.gemm.sides.rows`): a hyper-connection's streams read beside the product whose
columns gate them, none copied out of the streams' layout."""


WHOLE_AXIS = 'whole'
"""An epilogue side operand's axis its launch holds whole beside its launch axes: a leading or trailing index
of a few entries (a knot's, a source's: an interpolation's packed tables `[knots * sources, columns]`, each
row's weights `[rows, knots]`), staged entire with the side's tile, which its hook takes entry by entry
(`entries`: a tuple of the side's tiles along its other axes), XLA's program and its derivatives alike, so a
side of many small tables is one copy and one operand. A launch names it with its extent (`whole_axis`)."""


def whole_axis(extent: int) -> str:
    """A `WHOLE_AXIS` of `extent` entries as its launch names it (`gemm.sides.launchable`): every reader of
    its tile's shape reads its extent there (`whole_of`)."""
    return f'{WHOLE_AXIS} {extent}'


def _counted(axis, prefix: str) -> int | None:
    """The count an axis named `prefix` then a number states, None for any other axis."""
    if not isinstance(axis, str) or not axis.startswith(prefix):
        return None
    return int(axis[len(prefix):])


def whole_of(axis) -> int | None:
    """The extent of a launch's `whole_axis`, None for any other axis (a call's own `WHOLE_AXIS` too)."""
    return _counted(axis, f'{WHOLE_AXIS} ')


def whole_extents(axes: Sequence[str]) -> dict:
    """Each `whole_axis` of a launch's side on `axes` and its extent, to join the extents a launch states by
    its own axes (`named`): an allocation's, a traced tile's."""
    return {axis: extent for axis in axes if (extent := whole_of(axis)) is not None}


def whole_origins(axes: Sequence[str]) -> dict:
    """Where a launch's copy of a side on `axes` reads along each `whole_axis`: all of it."""
    return dict.fromkeys(whole_extents(axes), WHOLE)


def is_whole(axis) -> bool:
    """Whether `axis` is a side's `WHOLE_AXIS`, as a call or a launch names it."""
    return axis == WHOLE_AXIS or whole_of(axis) is not None


def entries(value, axes: Sequence[str]):
    """A side value (an array, a staged tile, or a stand-in's `jax.ShapeDtypeStruct`) on `axes` as its hook
    takes it: along a `WHOLE_AXIS`, the tuple of its entries in order, each the side along its other axes;
    any other side as it is."""
    at = next((at for at, axis in enumerate(axes) if is_whole(axis)), None)
    if at is None:
        return value
    if isinstance(value, jax.ShapeDtypeStruct):
        entry = jax.ShapeDtypeStruct(value.shape[:at] + value.shape[at + 1:], value.dtype)
        return (entry,) * value.shape[at]
    from dew.nn.sharding import whole_along

    # The axis whole on every device first (an Explicit split of it gathered once, its other dimensions
    # placed as they were), each entry then its own slice.
    whole = whole_along(value, at)
    return tuple(jax.lax.index_in_dim(whole, index, at, keepdims=False) for index in range(value.shape[at]))


def entry_axes(axes: Sequence[str]) -> tuple[str, ...]:
    """The axes of each of a side's `entries`: its own but its `WHOLE_AXIS`."""
    return tuple(axis for axis in axes if not is_whole(axis))


def run_axis(run: int, runs: int) -> str:
    """The column axis one run of a `RUNS` side operand follows as its launch reads it (`run_of`): `run` of
    `runs`, its columns the run's span of the operand's flattened runs, its other runs' the same array."""
    return f'{RUNS} {run}/{runs}'


def run_of(axis) -> tuple[int, int] | None:
    """The run and the runs of a `run_axis`, None for any other axis."""
    if not isinstance(axis, str) or not axis.startswith(f'{RUNS} '):
        return None
    run, runs = axis[len(RUNS) + 1:].split('/')
    return int(run), int(runs)


DEPTH_BLOCKS = 'depth'
"""The prefix of a prologue side operand's axis along the depth in blocks of `span` depths, one value a
block (`depth_blocks`): a hyper-connection seam's inverse RMS of each stream, `[rows, depth / span]`,
read by the projection after it (row 19640). Its value is the plain `'depth'` launch axis's, so
`blocks_of` is the one test of a block axis. Rime reads each element's own block (`Axis::Block`, its
depth over `span`), the hook traced on the `[rows, 1]` value; XLA's program hands it the side repeated
`span` times along the depth (`sides.rows`), so the hook broadcasting it along the depth means the same
on both and under its derivative; `span` divides the depth."""


def depth_blocks(span: int) -> str:
    """The `DEPTH_BLOCKS` axis of blocks of `span` depths as a side names it, which every reader parses by
    `blocks_of`."""
    return f'{DEPTH_BLOCKS}/{span}'


def blocks_of(axis) -> int | None:
    """The span of a `depth_blocks` axis, None for any other axis."""
    return _counted(axis, f'{DEPTH_BLOCKS}/')


def runs_in(axes: Sequence[str]) -> int:
    """The runs a side tile on `axes` is one of (`run_axis`), whose columns are the tile's a `runs`-th: 1 for
    a side of no runs."""
    return next((found[1] for found in map(run_of, axes) if found is not None), 1)


def run_index(axes: Sequence[str]) -> int:
    """The run a side on `axes` reads (`run_axis`), 0 for a side of no runs."""
    return next((found[0] for found in map(run_of, axes) if found is not None), 0)


def run_columns(by_axis: Mapping, axes: Sequence[str]) -> dict:
    """`by_axis` as a side on `axes` reads it: its 'columns' entry (an extent, a slice or a `pl.ds`) a
    `runs_in`-th of the accumulator's, the narrowed output's columns a run's tile holds (`RUNS`)."""
    runs = runs_in(axes)
    if runs == 1 or 'columns' not in by_axis:
        return dict(by_axis)
    columns = by_axis['columns']
    if isinstance(columns, slice):
        narrowed = slice(columns.start // runs, columns.stop // runs)
    elif isinstance(columns, pl.Slice):
        # A traced start is a tile's origin (`mosaic_gpu._side_origins`), a whole multiple of the tile's
        # width: its run's a multiple of the run's, stated, as Mosaic GPU proves no quotient's divisibility,
        # so a run's copy lands in staging tiled as the epilogue's register load reads it (a warpgroup
        # MMA's run tiles found no layout at an origin of unknown alignment: row 16710).
        start, size = columns.start // runs, columns.size // runs
        if isinstance(start, jax.Array) and isinstance(size, int):
            start = pl.multiple_of(start, size)
        narrowed = pl.ds(start, size)
    else:
        narrowed = columns // runs
    return {**by_axis, 'columns': narrowed}


def run_origins(origins: Mapping, axes: Sequence[str], shape: Sequence[int]) -> dict:
    """A launch's `origins` of a side on `axes` of `shape` as its copy reads its run (`run_axis`): along the
    run's axis, the narrowed output's columns (`run_columns`) past the run's first, its operand's flattened
    columns a `runs`-th each; any other side's as given."""
    found = next(((at, run) for at, axis in enumerate(axes) if (run := run_of(axis)) is not None), None)
    if found is None:
        return dict(origins)
    at, (run, runs) = found
    columns = run_columns(origins, axes)['columns']
    return {**origins, axes[at]: pl.ds(run * (shape[at] // runs) + columns.start, columns.size)}


def named[T](axes: Sequence[str], by_axis: Mapping[str, T]) -> tuple[T, ...]:
    """`by_axis[axis]` for each of `axes`, in their order: an operand's block extents or origins, every axis
    stated."""
    return tuple(by_axis[axis] for axis in axes)


def whole(count: int, block: int) -> int:
    """`count` rounded up to whole `block`s: the extent a launch's tiles of `block` cover, or an extent
    aligned to a unit of `block` (an allocation's, a step's depth)."""
    return -(-count // block) * block


def laid(array: jax.Array, subscript: Sequence[str], letters: Sequence[str]) -> jax.Array:
    """`array`, whose axes `subscript` names letter by letter (an einsum operand's), laid over `letters`: its
    axes in their order, an axis of extent one at a letter it lacks, so it broadcasts against any other
    operand laid over them (`scaled_contraction`'s factors, the algebra's subnormal contraction's)."""
    ordered = [letter for letter in letters if letter in subscript]
    moved = jnp.transpose(array, [subscript.index(letter) for letter in ordered])
    return moved.reshape([array.shape[subscript.index(letter)] if letter in subscript else 1
                          for letter in letters])


def blocked(ref, block: Sequence[int], indices: Sequence):
    """`ref`'s block of extents `block` at block indices `indices`, axis by axis (`pl.ds(index * extent,
    extent)`): a step's tile of a stream's view, as a `BlockSpec`'s index map reads it (a GPU ring's
    `rings.viewed`, a TPU core's copy, a pipeline's cp.async fill, `mosaic_tpu.Streams.copy`). An index given
    as a slice (`pl.ds`) is the block's own rows along its axis, an element offset rather than a block's, of
    the block's extent (a kernel gradient's step from its group's first row, `gemm.boundaries.stepped_rows`,
    row 3614); one of another extent is refused, never read past."""
    return ref.at[tuple(_block_slice(index, extent) for index, extent in zip(indices, block, strict=True))]


def _block_slice(index, extent: int):
    """`blocked`'s slice of one axis: a block index's `extent` elements from `index * extent`, or a slice of
    the block's own extent as it is."""
    if not isinstance(index, pl.Slice):
        return pl.ds(index * extent, extent)
    if index.size != extent or index.stride != 1:
        raise ValueError(f"a block's slice takes its {extent} elements, not {index}")
    return index


def placed[T](axes: Sequence[str], by_axis: Mapping[str, T],
              rest: T | slice = WHOLE) -> tuple[T | slice, ...]:
    """`by_axis[axis]` for each of `axes` it states, `rest` for the others: a view whole along every axis but
    those it cuts (`rest` a whole slice), or a step's block indices along its walked axes (`rest` the block
    index of each other axis)."""
    return tuple(by_axis.get(axis, rest) for axis in axes)


def held(axes: Sequence[str]) -> tuple[str, ...]:
    """The axes of a side operand's tile as a launch holds it: all but `GROUPS`, along which it reads one
    group's; a run's axis (`run_axis`) its tile's columns, a `runs`-th of the accumulator's
    (`run_columns`)."""
    return tuple('columns' if run_of(axis) is not None else axis for axis in axes if axis != GROUPS)


def at_group(axes: Sequence[str], shape: Sequence[int], group) -> dict:
    """The origin along `GROUPS` a launch reads a side operand of `shape` at, none where `axes` name no
    groups: its tile's `group` modulo the operand's groups, as a stacked layer's call numbers its groups
    past the layers before it (`dew.nn.kernels.gemm._grouped`)."""
    return {GROUPS: group % shape[axes.index(GROUPS)]} if GROUPS in axes else {}


def at_rows(array: jax.Array, axes: Sequence[str], group_sizes: jax.Array, rows: int) -> jax.Array:
    """A side operand of one value a group (its `GROUPS` axis, `[G, ...]`) at each of `rows` rows: each
    group's value at each of its rows, a row past the groups' the last's (its output unrouted). When there
    is a single group (`array.shape[axis] == 1`), expands via `lax.broadcast_in_dim` rather than gathering by
    all-zero group indices so reverse-mode lowers to a parallel `reduce_sum` instead of a serialized
    `scatter-add` (row 18758). Otherwise gathers via `_rows_groups` (`promise_in_bounds`) so each group's
    rows sum back to that group, preserving Explicit sharding and `OUTPUT_DIMS` metadata."""
    from dew.nn.kernels.templates.outputs import OUTPUT_DIMS

    axis = list(axes).index(GROUPS)
    # Its type's own spec, its sums to take kept (`explicit_placement`), where an Explicit axis splits it.
    placed = explicit_placement(jax.typeof(array)) if explicit_spec(array) is not None else None
    parts = None if placed is None else spec_partitions(placed.spec, array.ndim)
    whole = None if placed is None or parts is None else jax.sharding.NamedSharding(
        placed.mesh, placed.spec.update(partitions=tuple(
            None if at == axis else entry for at, entry in enumerate(parts))))
    stated = [["rows" if at == axis else [[0, at]] for at in range(array.ndim)]]
    with set_xla_metadata(**{OUTPUT_DIMS: json.dumps(stated)}):
        if array.shape[axis] == 1:
            source = whole_along(array, axis) if parts is not None and parts[axis] is not None else array
            out_shape = (*source.shape[:axis], rows, *source.shape[axis + 1:])
            return jax.lax.broadcast_in_dim(source, out_shape, tuple(range(source.ndim)), out_sharding=whole)
        groups = _rows_groups(whole_along(group_sizes.astype(jnp.int32), 0), rows)
        return array.at[(WHOLE,) * axis + (groups,)].get(
            mode="promise_in_bounds", out_sharding=whole, wrap_negative_indices=False)


def _rows_groups(sizes: jax.Array, rows: int) -> jax.Array:
    """Each of `rows` rows' group among `sizes` (`jnp.repeat`'s table): a one at each group's first row (one
    past the rows dropped), their running count less one, a row past the groups' the last's: every one
    within `[0, G)`, an empty group's first row its successor's, of at least one group (a bank's experts, a
    matrix's groups)."""
    marks = jnp.zeros((rows,), jnp.int32).at[jnp.cumsum(sizes) - sizes].add(1, mode="drop")
    return jnp.cumsum(marks) - 1


def hook_axes(axes: Sequence[str], *, selected: bool = False) -> tuple[str, ...]:
    """A side's axes as its hook takes its tile: along `GROUPS` each of the tile's rows (a product's side by
    group, its value at each of its rows, `by_rows`), or, a side spanning rows of its own beside its groups (a
    kernel gradient's, `gemm.sides.GRADIENT_AXES`: the gradient's groups and depth rows, a tile at its
    group), the groups indexed away as the launch holds it. `selected`, each tile one group's (a kernel
    gradient's, `gemm.hooks.Hooks.group_tiles`): the group indexed away wherever the side spans more than
    its groups (a matrix's own column read at its group a column, row 17738)."""
    if 'rows' in axes or (selected and any(axis != GROUPS for axis in axes)):
        return tuple(axis for axis in axes if axis != GROUPS)
    return tuple(axes)


def by_rows(tile: jax.Array, axes: Sequence[str], rows: int, *, selected: bool = False) -> jax.Array:
    """A side tile read at one group (`held`) as the hook takes it (`hook_axes`, its tile one group's where
    `selected`): along `GROUPS`, each of `rows` rows the group's value, a broadcast of the held tile (a
    vector's, as every launch's lowering takes one); a side its hook takes at its group, as held."""
    if GROUPS not in hook_axes(axes, selected=selected):
        return tile
    kept = tuple(i for i, axis in enumerate(axes) if axis != GROUPS)
    shape = tuple(rows if axis == GROUPS else tile.shape[kept.index(i)] for i, axis in enumerate(axes))
    return jax.lax.broadcast_in_dim(tile, shape, kept)
