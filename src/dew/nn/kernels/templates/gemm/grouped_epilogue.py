"""A public grouped GEMM epilogue read at its actual logical shape, after ordinary route selection.
The pull of one row and one output-form unit must follow every live side's own coordinates and be
independent of its block position. The issuer executes a restriction of that same whole program,
never the source callable retraced on a different shape. This module does not bind prologues or AD."""
from __future__ import annotations

import dataclasses
import functools
import logging
import math
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import fuser
from jax.extend import core

from dew.nn import programs
from dew.nn.kernels import tuning
from dew.nn.kernels.templates.hooks import FieldHook

_log = logging.getLogger(__name__)


@runtime_checkable
class _PulledBlock(Protocol):
    """The scalar index inputs of the block body returned by the fork's pull_block_spec."""
    scalar_prefetch: tuple


def _coordinate(row, column):
    return row, column


def _same_block(spec, axes, shape) -> bool:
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


@dataclasses.dataclass(frozen=True)
class EpilogueRows(FieldHook):
    """The logical domain belongs to the callable, including across rebinding and serialization.
    Two products padding to the same launch shape may take different branches in the original hook."""
    function: Callable
    inputs: tuple
    axes: tuple
    unit: int

    def __reduce__(self):
        return type(self), (self.function, self.inputs, self.axes, self.unit)

    @functools.cached_property
    def whole(self):
        from dew.nn.kernels.fused_gemm import _evaluated

        closed, outputs = jax.make_jaxpr(self.function, return_shape=True)(*self.inputs)
        flat = programs.flattened(closed.jaxpr)[0]
        tree = jax.tree.structure(outputs)
        def inlined(*args):
            return jax.tree.unflatten(tree, _evaluated(flat, closed.consts, args))
        return inlined, flat, outputs

    @functools.cached_property
    def _fragments(self):
        # A small per-bound-program cache, released with its binding. No global reference to a tracer.
        return {}

    def _pull(self, rows, columns):
        from jax._src import config
        key = (rows, columns, config.trace_context())
        if key not in self._fragments:
            self._fragments[key] = self._restriction(rows, columns)
        return self._fragments[key]

    def _restriction(self, rows, columns):
        whole, flat, outputs = self.whole
        full_rows, full_cols = self.inputs[0].shape
        if not full_rows or not full_cols or flat.effects or any(jnp.ndim(c) for c in flat.consts):
            return None
        for out in jax.tree.leaves(outputs):
            if (out.ndim != 2 or out.shape[0] != full_rows or not out.shape[1] or full_cols % out.shape[1]
                    or columns % (full_cols // out.shape[1])):
                return None
        specs = jax.tree.map(lambda out: pl.BlockSpec((rows, columns*out.shape[1]//full_cols), _coordinate),
                             outputs)
        # Only block propagation is fallible here. The user's original program already traced above.
        # This fork may also raise TypeError after a third use of an incompatible input-block map.
        try:
            tiled, ins, _ = fuser.pull_block_spec(whole, specs, grid_len=2)(*self.inputs)
            if not isinstance(tiled, _PulledBlock) or tiled.scalar_prefetch:
                return None
            return self._checked(tiled, ins, flat, rows, columns)
        except (NotImplementedError, ValueError, TypeError) as error:
            _log.debug("Cannot pull grouped hook to %s x %s: %s", rows, columns, error)
            return None

    def _checked(self, tiled, ins, flat, rows, columns):
        needed = programs.read_by(flat, flat.outvars)
        def sizes(dims):
            return tuple(1 if a is None else (rows, columns)[a] for a in dims)
        for var, spec, dims in zip(flat.invars, ins, self.axes, strict=True):
            if var in needed and not _same_block(spec, dims, sizes(dims)):
                return None
        args = tuple(jax.ShapeDtypeStruct(sizes(dims), full.dtype)
                     for dims, full in zip(self.axes, self.inputs, strict=True))
        index = jax.ShapeDtypeStruct((), jnp.int32)
        body = jax.make_jaxpr(lambda i, j, *xs: tiled((i, j), (), *xs))(index, index, *args).jaxpr
        if body.effects or programs.read_by(body, body.outvars).intersection(body.invars[:2]):
            return None
        return tiled

    @functools.cached_property
    def cell(self):
        return self._pull(1, self.unit)

    def __call__(self, *tiles):
        rows, columns = tiles[0].shape
        cell = self.cell
        if cell is None or columns % self.unit:
            raise ValueError('the hook does not restrict to this grouped fragment')
        # The launch squeezed the singleton dimensions recorded in axes, keeping each real vector in
        # its layout. Broadcast its block to the shape the whole function accepted, not to a full tile.
        def restored(tile, axes):
            if None not in axes:
                return tile
            shape = tuple(1 if a is None else (rows, columns)[a] for a in axes)
            return jax.lax.broadcast_in_dim(tile, shape, tuple(i for i,a in enumerate(axes) if a is not None))
        tiled = self._pull(rows, columns)
        if tiled is not None:
            return tiled((0, 0), (), *(restored(x, dims) for x, dims in zip(tiles, self.axes, strict=True)))
        # A proven unit program also covers partial/padded tiles the fuser cannot pull as one block.
        # Evaluate independent units; do not retry the original Python callback on a different shape.
        unit = self.unit
        axes = [tuple(a for a in dims if a is not None) for dims in self.axes]
        def blocks(value, dims):
            if 1 not in dims:
                return value
            at = dims.index(1)
            return value.reshape(*value.shape[:at], columns//unit, unit, *value.shape[at+1:])
        def point(*parts):
            args = tuple(p.reshape(tuple(unit if a==1 else 1 for a in dims))
                         for p, dims in zip(parts, self.axes, strict=True))
            return jax.tree.map(lambda v:v.reshape(-1), cell((0, 0), (), *args))
        row_axes = tuple(a.index(0) + int(1 in a and a.index(1)<a.index(0)) if 0 in a else None for a in axes)
        col_axes = tuple(tuple(i for i in a if i!=0).index(1) if 1 in a else None for a in axes)
        mapped = jax.vmap(jax.vmap(point, in_axes=col_axes), in_axes=row_axes)
        return jax.tree.map(lambda v:v.reshape(rows,-1), mapped(*map(blocks, tiles, axes)))


def restriction(ba):
    from .hooks import ColumnLocal, column_local
    from .quantized import forms_of

    args = ba.arguments
    hooks = args['hooks']
    table = args.get('gather')
    rows = (args['tokens'] if table is None else table).shape[0]
    width = args['kernel'].shape[-2 if args.get('trans_rhs') else -1]
    axes: list[tuple] = [(0, 1)] * hooks.accumulators
    inputs = [jax.ShapeDtypeStruct((rows, width), jnp.float32)] * hooks.accumulators
    for i, (side, names) in enumerate(zip(args['epilogue_operands'], hooks.epilogue_axes, strict=True)):
        dims: list[int | None] = [0 if n in ('rows', 'groups') else 1 for n in names]
        extents = [rows if n == 'groups' else nside for n, nside in zip(names, side.shape, strict=True)]
        for position in hooks.epilogue_broadcast[i] if hooks.epilogue_broadcast else ():
            dims.insert(position, None)
            extents.insert(position, 1)
        axes.append(tuple(dims))
        inputs.append(jax.ShapeDtypeStruct(tuple(extents), side.dtype))
    forms = forms_of(hooks.out_forms, hooks.out_dtypes or ())
    unit = math.lcm(*(form.unit for form in forms if form is not None))
    rule = EpilogueRows(hooks.epilogue, tuple(inputs), tuple(axes), unit)
    if rule.cell is None:
        return None
    run = ColumnLocal(rule, rows_local=True) if column_local(hooks.epilogue) else rule
    return rule, tuning.prepared_as(run)


def finished(launch, ba, rule, source):
    """A launch writes its groups. Where they cover fewer rows than the output, the remaining
    accumulators are zero, *not* absent epilogue outputs. Evaluate the epilogue there and retain the
    original scatter permutation. No extra product or pass on the common fully routed execution."""
    from . import scattered
    from .sides import rows as expanded

    args = ba.arguments
    sizes = args['sizes']
    count, width = rule.inputs[0].shape
    def tail(output):
        sides = expanded(args['epilogue_operands'], args['hooks'].epilogue_axes, sizes, count)
        broadcast = args['hooks'].epilogue_broadcast
        if broadcast:
            sides = tuple(jnp.expand_dims(x, at) if at else x for x, at in zip(sides, broadcast, strict=True))
        zero = jnp.zeros((count, width), jnp.float32)
        empty = source(*((zero,) * args['hooks'].accumulators), *sides)
        scatter = args.get('scatter')
        empty = scattered(empty, scatter)
        active = scattered(jnp.arange(count) < jnp.sum(sizes), scatter)
        return jax.tree.map(lambda value, off: jnp.where(active[:, None], value, off.astype(value.dtype)),
                            output, empty)
    out = launch()
    return jax.lax.cond(jnp.sum(sizes) < count, tail, lambda unchanged: unchanged, out)
