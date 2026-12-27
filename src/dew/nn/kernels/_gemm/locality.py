"""Hook locality and pullback independence for GEMM launches and sharded cell mapping.

Cell-level locality and block extent come directly from the live translated logical program
(`dew._rime.hooks.program` / `hooks.info`) rather than a separate fragment binder, preserving
whole-domain constants when a sharded `gemm_t` maps a hook across device cells.
"""
from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.experimental import pallas as pl
from jax.extend import core

from dew.nn import programs
from dew.nn.derivative_kinds import FieldHook
from dew.nn.kernels import tuning
from dew.nn.kernels.axes import blocks_of

_log = logging.getLogger(__name__)


def follows(spec, axes, shape) -> bool:
    """Whether a pulled block spec (`fuser.pull_block_spec`'s) is a `shape` block whose each index is the
    launch index its `axes` names, or zero where it names none (a dimension the tile broadcasts): an operand
    a hook reads at its tile's own place. A map's value at one point proves nothing of it, so its program
    is read: (row, column) -> (row * row, column) is (1, 2) at (1, 2)."""
    if (not isinstance(spec, pl.BlockSpec) or spec.block_shape is None or spec.index_map is None
            or tuple(spec.block_shape) != shape):
        return False
    index = jax.ShapeDtypeStruct((), jnp.int32)
    jp = jax.make_jaxpr(spec.index_map)(index, index).jaxpr
    for out, axis in zip(jp.outvars, axes, strict=True):
        if axis is None:
            if not isinstance(out, core.Literal) or int(out.val) != 0:
                return False
        elif out is not jp.invars[axis]:
            return False
    return True


def tiled_body(tiled, *tiles) -> core.Jaxpr:
    """A pulled hook's body (`fuser.pull_block_spec`'s `tiled`) traced at its two launch indices over
    `tiles`."""
    index = jax.ShapeDtypeStruct((), jnp.int32)
    return jax.make_jaxpr(lambda row, column, *operands: tiled((row, column), (), *operands))(
        index, index, *tiles).jaxpr


def reads_position(body: core.Jaxpr) -> bool:
    """Whether a tiled body's outputs (`tiled_body`) read its launch indices (an iota, a position mask): a
    template's kernels place ragged tiles where no grid index says."""
    return bool(programs.read_by(body, body.outvars).intersection(body.invars[:2]))


def restored(tile, axes: tuple, rows: int, columns: int):
    """A side tile as its hook's whole program takes it: the singleton dimensions the launch squeezed
    (`axes`' None) given back, each real one its fragment's `rows` or `columns`; a tile the launch kept them
    in (a value a row) as it is."""
    if None not in axes or jnp.ndim(tile) == len(axes):
        return tile
    shape = tuple(1 if a is None else (rows, columns)[a] for a in axes)
    return jax.lax.broadcast_in_dim(tile, shape, tuple(i for i, a in enumerate(axes) if a is not None))


@dataclasses.dataclass(frozen=True)
class LogicalProgram(FieldHook):
    """A hook translated once on its call's whole logical domain (`dew._rime.hooks.program`), owning its
    proven cell extent (`row_unit`, `col_unit`) and shard-safe evaluation so device-sharded cells preserve
    whole-domain constants without retracing shape-dependent Python at a shard's width."""

    text: str
    read: tuple[bool, ...]
    out_dtype: jnp.dtype
    row_unit: int
    col_unit: int

    def __call__(self, lane: jax.Array, *sides: jax.Array) -> jax.Array:
        from dew._rime import hooks as rime_hooks

        placements = rime_hooks.info(self.text)["sides"]
        live_sides: list[jax.Array] = []
        live_iter = iter(placements)
        for side, live in zip(sides, self.read, strict=True):
            if not live:
                continue
            _, _, row_ax, col_ax = next(live_iter)
            want_rank = int(row_ax[0] != "broadcast") + int(col_ax[0] != "broadcast")
            if side.ndim != want_rank:
                side = side.reshape(()) if want_rank == 0 else side.reshape(-1)
            live_sides.append(side)
        rows = jnp.arange(lane.shape[0], dtype=jnp.int32)[:, None]
        cols = jnp.arange(lane.shape[1], dtype=jnp.int32)[None, :]
        (made,) = rime_hooks.apply(self.text, [lane], live_sides, rows=rows, cols=cols)
        return made.astype(self.out_dtype)


def _axis_cell_unit(axis: tuple[str, int, int, int]) -> int | None:
    """Minimum contiguous extent along one axis that a program side index aligns to, or None when the side
    depends on whole-axis part/slot counts."""
    kind, span, _, _ = axis
    if kind == "broadcast":
        return 1
    if kind in ("block", "periodic"):
        return span
    return None


def _program_units(text: str, *, split_rows: bool, split_cols: bool) -> tuple[int, int] | None:
    """`(row_unit, col_unit)` for which `text` computes each device shard independently without changing
    coordinates or crossing block/part boundaries, or None when any sharded axis is not cell-local."""
    from dew._rime import hooks as rime_hooks

    meta = rime_hooks.info(text)
    if len(meta["outputs"]) != 1:
        return None
    for op, _, tag_name in meta["nodes"]:
        if op in ("coord", "at") and (
            (split_rows and tag_name == "row") or (split_cols and tag_name == "col")
        ):
            return None
    row_unit, col_unit = 1, 1
    for _, _, row_ax, col_ax in meta["sides"]:
        if split_rows:
            r = _axis_cell_unit(row_ax)
            if r is None:
                return None
            row_unit = math.lcm(row_unit, r)
        if split_cols:
            c = _axis_cell_unit(col_ax)
            if c is None:
                return None
            col_unit = math.lcm(col_unit, c)
    (_, _, out_span) = meta["outputs"][0]
    if split_cols and out_span is not None:
        col_unit = math.lcm(col_unit, out_span)
    return row_unit, col_unit


def _declared_local(hook) -> bool:
    """Whether `hook`'s maker declares each row and column of its result its own (`rows_local`:
    `ColumnLocal`'s, Dew's gated products, `activations.gated_hook`, and `BlockCodec`)."""
    from .hooks import ColumnLocal
    from .quantized import BlockCodec

    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    return isinstance(source, (ColumnLocal, BlockCodec)) and source.rows_local


def local_hook(
    hook: Callable,
    sides: Sequence,
    side_axes: Sequence[Sequence[str | None]],
    tile_axes: tuple[str, str],
    in_dtype,
    out_dtype,
    shape: tuple[int, int],
    *,
    split_rows: bool = False,
    split_cols: bool = False,
) -> tuple[Callable, int, int] | None:
    """Prove shard locality on the hook's whole logical `shape`, returning `(shard_hook, row_unit, col_unit)`
    or None if the hook cannot run independently per shard. Declared local hooks (`ColumnLocal`/`BlockCodec`)
    and `QuantizedRows` with local activations keep their declared unit; any other hook translates once on
    the logical domain through `dew._rime.hooks.program` so whole-domain constants are baked in."""
    from dew._rime import hooks as rime_hooks

    from .hooks import local_unit
    from .quantized import QuantizedRows

    if isinstance(hook, LogicalProgram):
        return hook, hook.row_unit, hook.col_unit
    if _declared_local(hook):
        return hook, 1, local_unit(hook) or 1
    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    if isinstance(source, QuantizedRows):
        if source.activation is None or _declared_local(source.activation):
            return hook, 1, source.unit
        return None
    row_name, col_name = tile_axes
    tile_sides: list[tuple[jax.ShapeDtypeStruct, tuple[str | None, ...]]] = []
    for side, axes in zip(sides, side_axes, strict=True):
        # Strip `'groups'` when translating a per-group tile hook (e.g. `gemm_t` epilogue).
        stripped = tuple(ax for ax in axes if ax != "groups")
        dims = tuple(
            shape[0] if ax == row_name else shape[1] if ax == col_name
            else (shape[1] // span if (span := blocks_of(ax)) is not None else 1)
            for ax in stripped
        )
        tile_sides.append((jax.ShapeDtypeStruct(dims, side.dtype), stripped))
    try:
        prog = rime_hooks.program(
            hook, 1, tile_sides, tile_axes, jnp.dtype(in_dtype), (jnp.dtype(out_dtype),), tile=shape,
        )
    except rime_hooks.Untranslatable as error:
        _log.debug("Hook is not shard-local on %s: %s", shape, error)
        return None
    units = _program_units(prog.text, split_rows=split_rows, split_cols=split_cols)
    if units is None:
        return None
    row_unit, col_unit = units
    return LogicalProgram(prog.text, prog.read, jnp.dtype(out_dtype), row_unit, col_unit), row_unit, col_unit


_SUMMED_ROWS = -1
"""Sum of row-local cotangent contributions for a shared argument, no remaining row coordinate."""


def _same_rows(jaxpr, axes):
    """Prove the *executed pullback* is row-local. Each varying value has one row axis. A shared
    input's gradient may sum zero-cotangent-preserving contributions over rows, but a row-dependent
    primal may not reduce across them, and a sum may never be broadcast back into a per-row gradient."""
    flat = programs.flattened(jaxpr)[0]
    if flat.effects:
        return False
    cotangent = flat.invars[-1]
    tracks = dict(zip(flat.invars, (*axes, 0), strict=True))
    zeros = {cotangent}
    producers = {out: eq for eq in flat.eqns for out in eq.outvars}
    invariant: dict = {}
    for eq in programs.live(flat.eqns, flat.outvars):
        inputs = [(v, tracks.get(v)) for v in eq.invars if isinstance(v, core.Var)]
        marked = [(v, axis) for v, axis in inputs if axis is not None]
        if not marked:
            if eq.primitive in (jax.lax.broadcast_in_dim_p, jax.lax.convert_element_type_p,
                                jax.lax.reshape_p) and all(
                    _zero_literal(v) or (isinstance(v, core.Var) and v in zeros) for v in eq.invars):
                zeros.update(eq.outvars)  # a row-invariant zero (a padding column's)
            continue
        if any(axis == _SUMMED_ROWS for _, axis in marked):
            # Only an already formed shared gradient can be combined or converted after its sum.
            view = eq.primitive in (jax.lax.reshape_p, jax.lax.squeeze_p, jax.lax.broadcast_in_dim_p,
                                    jax.lax.transpose_p, jax.lax.rev_p)
            # JAX unbroadcasts a vector cotangent by summing, restoring a singleton, then
            # summing it out again. No reduction can recover the lost independent row coordinate.
            if any(axis != _SUMMED_ROWS for _, axis in marked) or not (
                    view or programs.entrywise(eq.primitive) or programs.reduction(eq.primitive)):
                return False
            row = _SUMMED_ROWS
        elif programs.entrywise(eq.primitive):
            values = (*eq.outvars, *(v for v, _ in marked))
            ranks = {v: len(v.aval.shape) for v in values if isinstance(v.aval, ShapedArray)}
            if any(v not in ranks for v in values):
                return False
            rows = {axis + ranks[out] - ranks[var] for var, axis in marked for out in eq.outvars}
            if len(rows) != 1:
                return False
            row, = rows
        elif eq.primitive is jax.lax.rev_p:
            row = marked[0][1]
            if row in eq.params['dimensions']:
                return False
        elif eq.primitive is jax.lax.transpose_p:
            row = eq.params['permutation'].index(marked[0][1])
        elif eq.primitive is jax.lax.reshape_p:
            value, axis = marked[0]
            if not isinstance(value.aval, ShapedArray) or eq.params['dimensions'] is not None:
                return False
            old, new = value.aval.shape, eq.params['new_sizes']
            # A reshape preserves the row coordinate exactly when its extent and contiguous stride
            # are unchanged. In particular the VJP of keepdims inserts and removes singleton axes.
            rows = [i for i, n in enumerate(new) if n == old[axis]
                    and math.prod(new[i+1:]) == math.prod(old[axis+1:])]
            if len(rows) != 1:
                return False
            row, = rows
        elif eq.primitive is jax.lax.broadcast_in_dim_p:
            row = eq.params['broadcast_dimensions'][marked[0][1]]
        elif eq.primitive in _FEATURE_VIEWS:
            row = _feature_view(eq, marked)
            if row is None:
                return False
        elif programs.reduction(eq.primitive) or eq.primitive is jax.lax.squeeze_p:
            reduced = eq.params['dimensions'] if eq.primitive is jax.lax.squeeze_p else eq.params['axes']
            axis = marked[0][1]
            if axis in reduced:
                if eq.primitive is not jax.lax.reduce_sum_p or marked[0][0] not in zeros:
                    return False
                row = _SUMMED_ROWS
            else:
                row = axis - sum(i < axis for i in reduced)
        else:
            return False
        # A value of no row's (a shared side's, a literal's, an iota's, a captured array's) meets a row's
        # only where it is constant along the row axis: a substituted row keeps no position of its own.
        out = eq.outvars[0].aval
        if row != _SUMMED_ROWS and isinstance(out, ShapedArray) and not all(
                _row_invariant(v, row, producers, invariant) for v in eq.invars
                if not (isinstance(v, core.Var) and tracks.get(v) is not None) and not _index_operand(eq, v)
                and isinstance(v.aval, ShapedArray) and len(v.aval.shape) == len(out.shape)):
            return False
        tracks.update((out, row) for out in eq.outvars)
        # These operations preserve a zero cotangent on a row after replacing that row's undefined
        # primal with a routed one. Do not treat arbitrary functions of a cotangent as homogeneous.
        z = [isinstance(v, core.Var) and v in zeros for v in eq.invars]
        if ((eq.primitive is jax.lax.mul_p and any(z)) or (eq.primitive is jax.lax.div_p and z[0])
                or (eq.primitive in (jax.lax.add_p, jax.lax.sub_p, jax.lax.neg_p,
                                     jax.lax.convert_element_type_p, jax.lax.reduce_sum_p,
                                     jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p,
                                     jax.lax.stop_gradient_p, jax.lax.rev_p, jax.lax.transpose_p,
                                     *_FEATURE_VIEWS)
                    and all(zero or _zero_literal(v) for zero, v in zip(z, eq.invars, strict=True)
                            if not _index_operand(eq, v)))):
            zeros.update(eq.outvars)
    return all(not isinstance(v, core.Var) or tracks.get(v) in (None, _SUMMED_ROWS if a is None else a)
               for v, a in zip(flat.outvars, axes, strict=True))


_FEATURE_VIEWS = (jax.lax.slice_p, jax.lax.pad_p, jax.lax.concatenate_p, jax.lax.split_p,
                  jax.lax.dynamic_slice_p, jax.lax.dynamic_update_slice_p)
"""Moves of a value's entries along its other axes, each row's entries kept on their row: a feature
slice, its padding back, a concatenation or split of features (rows 15064, 15066: a feature
permutation before a row normalization keeps each row's pullback its own)."""


def _index_operand(eq, value) -> bool:
    """Whether `value` is one of a dynamic slice's or update's start indices, not an array it moves."""
    first = {jax.lax.dynamic_slice_p: 1, jax.lax.dynamic_update_slice_p: 2}.get(eq.primitive)
    return first is not None and any(value is index for index in eq.invars[first:])


def _row_invariant(value, axis: int, producers: dict, known: dict) -> bool:
    """Whether `value` (of no row's tracking) is constant along `axis`: of extent 1 there, a literal whose
    entries are, an iota along another axis, a broadcast of a value constant along the axis it maps there
    (or not mapping it), or entrywise of such values alone (a shared side converted, scaled, broadcast);
    any other producer (a reshape, a captured array) is not proven. `known` memoizes it."""
    if value.aval.shape[axis] == 1:
        return True
    if isinstance(value, core.Literal):
        from dew._keys import repeats

        # Compared by their bits: -0.0 and 0.0 are distinct values an entrywise program tells apart.
        return repeats(np.asarray(value.val), axis)
    if (value, axis) not in known:
        known[value, axis] = _produced_invariant(producers.get(value), axis, producers, known)
    return known[value, axis]


def _produced_invariant(eq, axis: int, producers: dict, known: dict) -> bool:
    if eq is None:
        return False
    if eq.primitive is jax.lax.iota_p:
        return eq.params['dimension'] != axis
    if eq.primitive is jax.lax.broadcast_in_dim_p:
        dimensions = eq.params['broadcast_dimensions']
        return axis not in dimensions or _row_invariant(eq.invars[0], dimensions.index(axis), producers,
                                                         known)
    rank = len(eq.outvars[0].aval.shape)
    return programs.entrywise(eq.primitive) and all(
        _row_invariant(v, axis, producers, known) for v in eq.invars if len(v.aval.shape) == rank)


def _zero_literal(value) -> bool:
    return isinstance(value, core.Literal) and not np.any(np.asarray(value.val))


def _feature_view(eq, marked) -> int | None:
    """The row axis of `eq`'s outputs where it moves only its row-varying operands' other axes (each
    `marked` with its row axis, one axis for all), else None: the row axis whole in every slice, pad,
    concatenated operand and dynamic start (an operand no row tracks each row's alike where it is constant
    along the rows, `_row_invariant`, which `_same_rows` checks)."""
    axes = {axis for _, axis in marked}
    if len(axes) != 1:
        return None
    row, = axes
    p, operand = eq.params, eq.invars[0]
    if eq.primitive is jax.lax.slice_p:
        whole = p['start_indices'][row] == 0 and p['limit_indices'][row] == operand.aval.shape[row]
        return row if whole and (p['strides'] is None or p['strides'][row] == 1) else None
    if eq.primitive is jax.lax.pad_p:
        return row if tuple(p['padding_config'][row]) == (0, 0, 0) else None
    if eq.primitive is jax.lax.concatenate_p:
        # An operand varying with no row (a broadcast zero column) is each row's alike.
        return row if p['dimension'] != row else None
    if eq.primitive is jax.lax.split_p:
        return row if p['axis'] != row else None
    moved = eq.invars[1] if eq.primitive is jax.lax.dynamic_update_slice_p else operand
    first = 1 if eq.primitive is jax.lax.dynamic_slice_p else 2
    start = eq.invars[first + row]
    extent = p['slice_sizes'][row] if eq.primitive is jax.lax.dynamic_slice_p else moved.aval.shape[row]
    return (row if _zero_literal(start) and extent == operand.aval.shape[row]
            and not any(_index_operand(eq, m) for m, _ in marked) else None)


def independent_pullback(prologue, lhs, arrays, axes_of, dtype) -> bool:
    """May the actual prologue pullback ignore the primals of rows past the routed end? Trace reverse
    mode once, with shared (including singleton) side operands distinguished from row-varying inputs."""
    rows, width = lhs.shape
    if not rows or not width:
        return True
    axes: list[int | None] = [0]
    args = [jax.ShapeDtypeStruct((rows, width), dtype)]
    for array, names in zip(arrays, axes_of, strict=True):
        row = next((i for i, name in enumerate(names) if name in ('rows', 'groups')), None)
        axes.append(None if row is not None and names[row] == 'rows' and array.shape[row] == 1 else row)
        # A side by group read at each row, a block of the depth over its depths, as the pullback reads it
        # (`sides.rows`).
        shape = tuple(rows if name == 'groups' else width if blocks_of(name) is not None else extent
                      for extent, name in zip(array.shape, names, strict=True))
        args.append(jax.ShapeDtypeStruct(shape, array.dtype))
    inputs, row_axes = tuple(args), tuple(axes)
    def build():
        def formed(*values):
            return prologue(*values).astype(dtype)

        def reverse(*values):
            *primals, cotangent = values
            return jax.vjp(formed, *primals)[1](cotangent)
        # The cotangent its output's: a parted prologue's (`hooks.Parted`) one range's, narrower than rows.
        graph = jax.make_jaxpr(reverse)(*inputs, jax.eval_shape(formed, *inputs)).jaxpr
        return _same_rows(graph, row_axes)
    return tuning.once_a_call(prologue, ('row-local pullback', inputs, row_axes), build)

