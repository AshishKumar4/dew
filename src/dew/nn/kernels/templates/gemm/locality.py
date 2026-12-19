"""Construct a grouped GEMM hook from its whole-array program, not a second call on a tile.

Ragged tiles can start at arbitrary rows. Prove that one logical row and one output-form unit
can be pulled through the complete program. Every live operand must come from the corresponding
coordinate and the resulting computation must not need the tile origin. Emit that same program
at the actual fragment, whether a rewritten prologue, an accumulator chunk or a Triton block.
"""
from __future__ import annotations

import dataclasses
import functools
import logging
import math
from collections.abc import Callable
from typing import Protocol, runtime_checkable

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray, Tracer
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
    in (a rows launch's value a row, `rows.Scalars`) as it is."""
    if None not in axes or jnp.ndim(tile) == len(axes):
        return tile
    shape = tuple(1 if a is None else (rows, columns)[a] for a in axes)
    return jax.lax.broadcast_in_dim(tile, shape, tuple(i for i, a in enumerate(axes) if a is not None))


def _unplaced(jaxpr: core.Jaxpr) -> core.Jaxpr:
    """`jaxpr` without its value-preserving placements (`_preserves`), each read of one's results reading its
    operands: the program a fragment restricts (`RowProgram`), its arithmetic as its caller's mesh traced it,
    where an Explicit mesh's trace interleaves reshards no block spec pulls through
    (`fuser.pull_block_spec`). A placement that sums (a reshard of an unreduced operand) stays, which no
    block spec pulls through, so no fragment holds."""
    renamed: dict = {}

    def value(atom):
        return renamed.get(atom, atom) if isinstance(atom, core.Var) else atom

    kept = []
    for eqn in jaxpr.eqns:
        if _preserves(eqn):
            renamed.update(zip(eqn.outvars, map(value, eqn.invars), strict=True))
            continue
        kept.append(eqn.replace(invars=[value(atom) for atom in eqn.invars]))
    return jaxpr.replace(eqns=kept, outvars=[value(atom) for atom in jaxpr.outvars])


def _preserves(eqn: core.JaxprEqn) -> bool:
    """Whether `eqn` hands its operands on as they are (`programs.MOVES`: a name, a reshard, a sharding
    constraint, a mesh cast, a device put, a varying mark): one for one, each result unreduced over its
    operand's axes alone. A placement that removes unreduced axes sums its partials, and one that adds them
    zero-fills the replicas past their owner (the pinned JAX's reshard lowering), so neither keeps a value's
    payload."""
    def unreduced(atom) -> frozenset:
        return frozenset(atom.aval.sharding.spec.unreduced)

    return (eqn.primitive.name in programs.MOVES and len(eqn.invars) == len(eqn.outvars)
            and all(unreduced(out) == unreduced(given)
                    for given, out in zip(eqn.invars, eqn.outvars, strict=True)))


@dataclasses.dataclass(frozen=True)
class RowProgram(FieldHook):
    """The logical domain belongs to the callable, including across rebinding and serialization.
    Two products padding to the same launch shape may take different branches in the original hook."""
    function: Callable
    inputs: tuple
    axes: tuple
    unit: int
    placed: tuple = ()
    """The operands' own abstract values (`forms.typed`: their placements, an Explicit split's, the axes a
    map's body varies them over, their weak types), which the whole program is traced on so its branches read
    them as its caller's do (`whole`); `inputs` where none."""

    def __reduce__(self):
        return type(self), (self.function, self.inputs, self.axes, self.unit, self.placed)

    @functools.cached_property
    def whole(self):
        from dew.nn.kernels.fused_gemm import _evaluated

        closed, outputs = jax.make_jaxpr(self.function, return_shape=True)(*(self.placed or self.inputs))
        flat = _unplaced(programs.flattened(closed.jaxpr)[0])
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
            if var in needed and not follows(spec, dims, sizes(dims)):
                return None
        body = tiled_body(tiled, *(jax.ShapeDtypeStruct(sizes(dims), full.dtype)
                                   for dims, full in zip(self.axes, self.inputs, strict=True)))
        return None if body.effects or reads_position(body) else tiled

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
        tiled = self._pull(rows, columns)
        if tiled is not None:
            return tiled((0, 0), (), *(restored(x, dims, rows, columns)
                                       for x, dims in zip(tiles, self.axes, strict=True)))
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



@dataclasses.dataclass(frozen=True)
class DenseProgram(FieldHook):
    """Use the row/block proof when it succeeds. Any other dense hook requires its complete
    logical input tile: then and only then its *original* implementation has the same domain."""
    row: RowProgram

    def __reduce__(self):
        # Its row program alone: what it checked is this process's, under its contexts.
        return type(self), (self.row,)

    @functools.cached_property
    def _checked_shapes(self):
        # Per invocation: never retain a tracer, or reuse an answer across precision/mesh contexts.
        return {}

    def fits(self, shape):
        if self.row.cell is not None:
            return shape[1] % self.row.unit == 0
        if shape == self.row.inputs[0].shape:
            return True
        if self.row_whole is None or shape[1] != self.row.inputs[0].shape[1]:
            return False
        # Check the materialized extents of the specialized graph before letting this geometry reach
        # the issuer. Unsupported combinations hand off here rather than raising from a device trace.
        def well_shaped():
            inputs = [jax.ShapeDtypeStruct(tuple(shape[i] for i in axes if i is not None), arg.dtype)
                      for axes, arg in zip(self.row.axes, self.row.inputs, strict=True)]
            try:
                outputs = jax.eval_shape(self._row_block, *inputs)
            except (TypeError, ValueError) as error:
                _log.debug("Dense hook cannot run at %s: %s", shape, error)
                return False
            return all(out.shape == shape for out in jax.tree.leaves(outputs))
        from jax._src import config
        key = (shape, config.trace_context())
        if key not in self._checked_shapes:
            self._checked_shapes[key] = well_shaped()
        return self._checked_shapes[key]

    @functools.cached_property
    def row_whole(self):
        """Coordinates in a row-local program which needs the whole feature axis. Track which
        broadcast extents shrink with its row axis when a complete row runs in a smaller block."""
        flat = self.row.whole[1]
        if flat.effects or any(jnp.ndim(c) for c in flat.consts):
            return None
        rows, width = self.row.inputs[0].shape
        axes = dict(zip(flat.invars, self.row.axes, strict=True))
        extents = {v: {i for i, a in enumerate(ds) if a == 0} for v, ds in axes.items()}
        for eq in flat.eqns:
            # Runtime extents and values are separate: broadcasting an invariant bias onto every
            # logical row materializes its row extent without making its values row-dependent.
            dims = [() if isinstance(v, core.Literal) else axes.get(v, ()) for v in eq.invars]
            if programs.entrywise(eq.primitive):
                aval = eq.outvars[0].aval
                if not isinstance(aval, ShapedArray):
                    return None
                aligned = [(None,)*(len(aval.shape)-len(d)) + d for d in dims]
                merged = []
                for group in zip(*aligned, strict=True):
                    actual = set(group) - {None}
                    if len(actual) > 1:
                        return None
                    merged.append(next(iter(actual), None))
                output_axes = tuple(merged)
            elif eq.primitive is jax.lax.broadcast_in_dim_p:
                mapping = eq.params['broadcast_dimensions']
                mapped = dict(zip(mapping, dims[0], strict=True))
                output_axes = tuple(mapped.get(i) for i in range(len(eq.params['shape'])))
            elif eq.primitive in (jax.lax.reduce_sum_p, jax.lax.reduce_max_p, jax.lax.reduce_min_p):
                gone = eq.params['axes']
                if any(dims[0][i] == 0 for i in gone):
                    return None
                output_axes = tuple(a for i, a in enumerate(dims[0]) if i not in gone)
            else:
                return None
            first = eq.invars[0]
            prior = extents.get(first, ()) if isinstance(first, core.Var) else ()
            dynamic = {i for i, a in enumerate(output_axes) if a == 0}
            if eq.primitive is jax.lax.broadcast_in_dim_p:
                mapping = eq.params['broadcast_dimensions']
                dynamic.update(mapping[i] for i in prior)
                # These hooks map rows on axis zero. An unreferenced leading output dimension of
                # that extent is an expansion into the product's logical rows.
                if len(output_axes) == 2 and 0 not in mapping and eq.params['shape'][0] == rows:
                    dynamic.add(0)
            elif programs.entrywise(eq.primitive):
                for v, d in zip(eq.invars, dims, strict=True):
                    if isinstance(v, core.Var):
                        dynamic.update(i + len(output_axes)-len(d) for i in extents.get(v, ()))
            else:
                if any(i in eq.params['axes'] for i in prior):
                    return None
                dynamic.update(i-sum(k<i for k in eq.params['axes']) for i in prior)
            axes.update((v, output_axes) for v in eq.outvars)
            extents.update((v, dynamic) for v in eq.outvars)
        if all(isinstance(v, core.Var) and isinstance(v.aval, ShapedArray) and v.aval.shape == (rows, width)
               and axes.get(v) == (0, 1) for v in flat.outvars):
            return extents
        return None

    def __call__(self, *tiles):
        if self.row.cell is not None:
            return self.row(*tiles)
        rows, columns = tiles[0].shape
        if not self.fits((rows, columns)):
            raise ValueError('the dense hook requires axes absent from this fragment')
        return self._row_block(*tiles)

    def _row_block(self, *tiles):
        rows, columns = tiles[0].shape
        actual = tuple(restored(t, ds, rows, columns) for t, ds in zip(tiles, self.row.axes, strict=True))
        if rows == self.row.inputs[0].shape[0]:
            return self.row.function(*actual)
        # Evaluate the whole-shape branch; only an independent row extent in a broadcast changes.
        _, flat, outputs = self.row.whole
        shapes = self.row_whole
        if shapes is None:
            raise ValueError('the dense hook needs its full rows')
        env = dict(zip(flat.invars, actual, strict=True))
        env.update(zip(flat.constvars, flat.consts, strict=True))
        def get(v):
            return v.val if isinstance(v, core.Literal) else env[v]
        for eq in flat.eqns:
            params = eq.params
            if eq.primitive is jax.lax.broadcast_in_dim_p:
                dynamic = shapes[eq.outvars[0]]
                params = {**params, 'shape': tuple(rows if i in dynamic else size
                                                   for i,size in enumerate(params['shape']))}
            # Rebound in its equation's context, as the jaxpr's evaluator rebinds it (a no-contract mark
            # among it); `row_whole` admits no equation of a nested program.
            with eq.ctx.manager:
                out = eq.primitive.bind(*map(get, eq.invars), **params)
            env.update(zip(eq.outvars, out if eq.primitive.multiple_results else (out,), strict=True))
        return jax.tree.unflatten(jax.tree.structure(outputs), list(map(get, flat.outvars)))


def needs_whole_axes(hooks):
    from .quantized import QuantizedRows
    for rule in map(_program, (hooks.prologue, hooks.epilogue)):
        if isinstance(rule, QuantizedRows):
            rule = rule.activation
        if isinstance(rule, DenseProgram) and rule.row.cell is None:
            return True
    return False


def dense_needs(hooks):
    from .quantized import QuantizedRows
    return any(isinstance(p, QuantizedRows) or (isinstance(p, DenseProgram) and p.row.cell is None)
               for p in map(_program, (hooks.prologue, hooks.epilogue))) or _codec(hooks.epilogue) is not None


def dense_hook_shape(hook, shape):
    """The tile `hook` is traced at in place of a `shape` one: its program's whole inputs where it needs them
    (`DenseProgram`), else `shape` widened to whole units of its columns: a codec's block, its output form's
    (`RowProgram.unit`) and a unit it is declared local at (`hooks.local_unit`: a block-wise update's, row
    17897), so no probe calls it at a part of one."""
    from .hooks import local_unit
    from .quantized import QuantizedRows

    codec = _codec(hook)
    if codec is not None:
        return shape[0], math.lcm(shape[1], codec.block)
    rule = _program(hook)
    if isinstance(rule, QuantizedRows):
        if isinstance(rule.activation, DenseProgram) and rule.activation.row.cell is None:
            return rule.activation.row.inputs[0].shape
        return shape[0], math.lcm(shape[1], rule.unit)
    if isinstance(rule, DenseProgram) and rule.row.cell is None:
        return rule.row.inputs[0].shape
    # A restriction runs on whole output-form units of columns (`RowProgram.unit`).
    rule = rule.row if isinstance(rule, DenseProgram) else rule
    unit = rule.unit if isinstance(rule, RowProgram) else 1
    return shape[0], math.lcm(shape[1], unit, local_unit(hook) or 1)


def dense_fits(hooks, before, after):
    from .quantized import QuantizedRows
    for h, shape in ((hooks.prologue, before), (hooks.epilogue, after)):
        rule = _program(h)
        if isinstance(rule, (DenseProgram, QuantizedRows)) and not rule.fits(shape):
            return False
        codec = _codec(h)
        if codec is not None and shape[1] % codec.block:
            return False  # a fragment splitting a codec's block would scale its part alone
    return True


def _codec(hook):
    """`hook`'s recipe codec (`quantized.BlockCodec`), its blocks wider than an entry, else None."""
    from .hooks import _unsqueezed
    from .quantized import BlockCodec

    source = hook
    while isinstance(source, tuning.Prepared) or (isinstance(source, functools.partial)
                                                  and source.func is _unsqueezed):
        # Its preparation and its squeezed sides given back, in either order: its encode the codec's.
        source = source.source if isinstance(source, tuning.Prepared) else source.args[0]
    return source if isinstance(source, BlockCodec) and source.block > 1 else None


def _program(hook):
    from .hooks import ColumnLocal
    from .quantized import QuantizedRows

    if isinstance(hook, tuning.Prepared):
        hook = hook.source
    if isinstance(hook, functools.partial):
        from .mosaic_gpu import depth_masked
        if hook.func is depth_masked:
            return _program(hook.args[0])
    if isinstance(hook, ColumnLocal):
        hook = hook.hook
    if isinstance(hook, QuantizedRows):
        return hook if hook.activation is None or isinstance(hook.activation, DenseProgram) else None
    return hook if isinstance(hook, (RowProgram, DenseProgram)) else None


def proven(rule) -> int | None:
    """The columns `rule`, a hook's whole program restricted to a fragment (`RowProgram`, a dense one's
    `DenseProgram`), computes on its own in whole multiples of where it computes each cell of a row and its
    unit of columns alone (`RowProgram.cell`): its unit, None where no cell restricts. At one column any slice
    of a tile's columns computes its own, column-local by proof as a declared hook is (`hooks.ColumnLocal`);
    at an output form's blocks (`quantized.Form`'s sums of three, 24 or 32 columns) a slice of whole blocks
    does, a launch's read-out chunked only at multiples of them (`hooks.local_unit`, `pricing.hook_stagings`):
    a plain epilogue's (`bound`) and a recipe codec's activation (`quantized.QuantizedRows`)."""
    row = rule.row if isinstance(rule, DenseProgram) else rule
    return row.unit if isinstance(row, RowProgram) and row.cell is not None else None


def tile_callable(hook) -> bool:
    """Whether `hook`, as a launch holds it (`tuning.Prepared`'s), may be called at a tile's shape: Dew's own
    restriction of a whole program (`_program`), or a hook its maker declares local (`_declared_local`) and
    the launch hands its sides at their own shapes (no `hooks._unsqueezed` giving a side's dimensions of
    one back across the tile); a user's hook otherwise, called only at its own call's signature."""
    from .hooks import _unsqueezed

    if isinstance(hook, tuning.Prepared):
        hook = hook.source
    if isinstance(hook, functools.partial) and hook.func is _unsqueezed:
        hook = hook.args[0]
        return _restricts(hook)
    return _restricts(hook) or _declared_local(hook)


def _restricts(hook) -> bool:
    """Whether `hook` is Dew's restriction of a whole program to a fragment (`_program`): a cell of rows that
    computes it, never a whole program handed off (`RowProgram.cell` None), which is called only whole."""
    rule = _program(hook)
    if isinstance(rule, RowProgram):
        return rule.cell is not None
    return rule is not None


def _declared_local(hook) -> bool:
    """Whether `hook`'s maker declares each row and column of its result its own (`rows_local`:
    `ColumnLocal`'s, Dew's gated products, `activations.gated_hook`; `wide.Gated`'s and `wide.Narrowed`'s),
    whose any fragment computes that fragment of its whole program, bound as it is."""
    from .hooks import ColumnLocal
    from .quantized import BlockCodec
    from .wide import Gated, Narrowed

    source = hook.source if isinstance(hook, tuning.Prepared) else hook
    return isinstance(source, (ColumnLocal, Gated, Narrowed, BlockCodec)) and source.rows_local


def admitted(hooks, *, epilogue: bool = True) -> bool:
    """Whether every bound hook of `hooks` restricts to a fragment (its prologue's alone where not
    `epilogue`: a grouped call's epilogue is handed its whole output after its route is chosen,
    `grouped_matmul._output_launch`, which keeps that route's pins and row tables)."""
    return all(not isinstance(rule, RowProgram) or rule.cell is not None
               for rule in map(_program, (hooks.prologue, hooks.epilogue if epilogue else None)))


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
        # Compared by their bits: -0.0 and 0.0 are distinct values an entrywise program tells apart.
        entries = np.asarray(value.val)
        bits = np.ascontiguousarray(entries).view(np.uint8).reshape(*entries.shape, entries.dtype.itemsize)
        return bool(np.all(bits == bits.take([0], axis=axis)))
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
        shape = tuple(rows if name == 'groups' else extent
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


def bound(hooks, ba, *, epilogue: bool | None = None):
    """`hooks` as a tiled launch of the call `ba` (its arguments) runs them: its prologue, and its
    epilogue where `epilogue` (default a dense call's: a grouped call's epilogue is bound once its route is
    chosen, `epilogue_restriction`, keeping that route's exact pins), each its whole program's restriction
    to a fragment (`RowProgram`, a dense one's `DenseProgram`) unless its maker declares it local."""
    from dew.nn.kernels.templates.axes import is_whole, run_of

    from .hooks import ColumnLocal, column_local, local_unit
    from .quantized import forms_of

    gather = ba.get('gather')
    tables = gather if isinstance(gather, tuple) else (gather,)
    routed = next((a.shape[0] for a in tables if a is not None), ba['tokens'].shape[0])
    def bind(name, rows, columns, dtype, accumulators, unit):
        hook = getattr(hooks, name)
        restored, named = getattr(hooks, name + '_broadcast'), getattr(hooks, name + '_axes')
        # A declared hook is bound as it is only where its sides reach it at their own shapes: a side the
        # launch gives back its dimensions of one across the tile's extent (`hooks._unsqueezed`) reaches it
        # at another, so its whole program is restricted (row 15229: `a + b.sum(0)` of a `[1, width]` side
        # summed each tile row's copy).
        if (hook is None or _program(hook) is not None
                or (_declared_local(hook) and not any(restored or ()))):
            return hook
        if any(run_of(axis) is not None for side_axes in named for axis in side_axes):
            raise ValueError("an epilogue reading each run of a side (`axes.RUNS`) declares each row and "
                             "run of columns of its output its own (`wide.Narrowed`)")
        if any(is_whole(axis) for side_axes in named for axis in side_axes):
            if _declared_local(hook):
                # Beside a side held whole, which no restriction takes, a declared hook's other sides'
                # dimensions of one restored as dimensions of one, never across the tile's rows (row
                # 15229), its whole sides' entries as they are.
                return ColumnLocal(functools.partial(_ones_restored, hook, restored, accumulators),
                                   rows_local=True, unit=local_unit(hook) or 1)
            raise ValueError("an epilogue reading a side held whole (`axes.WHOLE_AXIS`) declares each row "
                             "and column of its output its own (`hooks.ColumnLocal(rows_local=True)`)")
        axes: list[tuple] = [(0, 1)] * accumulators
        inputs = [jax.ShapeDtypeStruct((rows, columns), dtype)] * accumulators
        # Rows in column ranges (`Hooks.ranges`): the prologue's first sides its rows' further ranges, each
        # a range's `[rows, columns]`.
        ranged = hooks.ranges - 1 if name == 'prologue' else 0
        for i, (side, names, taken) in enumerate(zip(ba.get(name+'_operands', ()), named,
                                                     hooks.side_axes(name), strict=True)):
            # Each side as its hook takes its tile (`Hooks.side_axes`: a kernel gradient's epilogue's at its
            # tile's one group).
            held = [(n, s) for n, s in zip(names, side.shape, strict=True) if n in taken]
            dims: list[int | None] = [0 if n in ('rows', 'groups') else 1 for n, _ in held]
            extents = ([rows, columns] if i < ranged else [rows if n == 'groups' else s for n, s in held])
            for position in restored[i] if restored else ():
                dims.insert(position, None)
                extents.insert(position, 1)
            axes.append(tuple(dims))
            inputs.append(jax.ShapeDtypeStruct(tuple(extents), side.dtype))
        def make():
            from .hooks import StatedEpilogue
            from .quantized import QuantizedRows
            source = hook.source if isinstance(hook, tuning.Prepared) else hook
            # A stated epilogue's own function (`StatedEpilogue.fn`: a fused region's quantizing stage).
            source = source.fn if isinstance(source, StatedEpilogue) else source
            if ba.get('dense') and isinstance(source, QuantizedRows):
                recipe = source.fragment(rows, columns, inputs)
                if recipe is not None:
                    return tuning.prepared_as(recipe)
            rule = RowProgram(hook, tuple(inputs), tuple(axes), unit)
            # Column-local as declared, or an epilogue's at the unit its restriction proves (`proven`); a
            # prologue's pullback reads its declaration alone (`gemm_route._pulled_launch`).
            local = 1 if column_local(hook) else proven(rule) if name == 'epilogue' else None
            if ba.get('dense'):
                rule = DenseProgram(rule)
            held = rule if local is None else ColumnLocal(rule, rows_local=True, unit=local)
            return tuning.prepared_as(held)
        return tuning.once_a_call(hook, ('grouped fragment',tuple(inputs),tuple(axes),unit), make)

    before = bind('prologue', routed, ba['tokens'].shape[-1] // hooks.ranges, ba['tokens'].dtype, 1, 1)
    after, handed = hooks.epilogue, hooks.handed
    if after is not None and (bool(ba.get('dense')) if epilogue is None else epilogue):
        # A product's output its routed rows by its matrix's columns; a kernel gradient's (`gemm.gemm_t`'s)
        # its tokens' depth (one range's, of rows in column ranges) by its cotangent's columns, as XLA's
        # program stores it.
        kernel = 'kernel' in ba
        extent = routed if kernel else ba['tokens'].shape[-1] // hooks.ranges
        first, *beside = (each.shape[-2 if ba.get('trans_rhs') else -1] if kernel else each.shape[-1]
                          for each in (ba['kernel' if kernel else 'cotangent'], *(ba.get('beside') or ())))
        forms = forms_of(hooks.out_forms, hooks.out_dtypes or ())
        unit = math.lcm(*(form.unit for form in forms if form is not None))
        after = bind('epilogue', extent, first, jnp.float32, hooks.accumulators, unit)
        # Matrices side by side (`beside`), each its own output of its own width, the logical domain its
        # epilogue is bound on: one epilogue every output's tiles run only where each width's binding runs
        # the first's program (`_alike`: a hook declared local, bound as it is at every width, or one cell's
        # program at every width, the same values captured), sideless; another width's own domain binds
        # another program (a hook reading its width), which no launch shares, so none runs it.
        widths = set(beside) - {first}
        if widths and (ba.get('epilogue_operands') or not all(
                _alike(after, bind('epilogue', extent, width, jnp.float32, hooks.accumulators, unit))
                for width in widths)):
            after, handed = None, hooks.epilogue
        elif not ba.get('dense') and not _restricts_whole(after):
            # No fragment computes it: bound as handed off whole, never a tiled launch's (row 15319).
            after, handed = None, hooks.epilogue
    return dataclasses.replace(
        hooks, prologue=before, epilogue=after, handed=handed, prologue_broadcast=()
        if before is not hooks.prologue else hooks.prologue_broadcast, epilogue_broadcast=()
        if after is not hooks.epilogue else hooks.epilogue_broadcast)


def _ones_restored(hook, positions: tuple, tiles: int, *arguments):
    """`hook` on its first `tiles` arguments and its side tiles after them, each ordinary side's dimensions
    of one back at its `positions` as dimensions of one (`bound`'s declared hook beside a side held whole),
    a side held whole the tuple of its entries as it is."""
    sides = tuple(side if not where or isinstance(side, tuple) else jnp.expand_dims(side, where)
                  for side, where in zip(arguments[tiles:], positions, strict=True))
    return hook(*arguments[:tiles], *sides)


def _alike(first, other) -> bool:
    """Whether two bindings of one epilogue (`bound`'s, each its own output's domain) run one program on
    every tile: the same binding (a hook declared local), or restrictions each computed by a cell
    (`RowProgram.cell`) of one context (its axes, unit and operands' dtypes) whose closed programs are one:
    their structure the same in this process (`terms.jaxpr_digest`'s in-process key: every equation, its
    primitive, parameters and context, every nested program, by their identities) and each constant they
    and their nested programs capture, in turn, one value (`_same`), so any tile of either is that cell's
    map (row 17883: a grouped-query projection's round trip through bf16 at 128 query and 64 key
    columns)."""
    if other is first:
        return True
    mine, theirs = _cell(first), _cell(other)
    if mine is None or theirs is None:
        return False
    (context, captured), (other_context, other_captured) = mine, theirs
    return context == other_context and len(captured) == len(other_captured) and all(
        _same(constant, held) for constant, held in zip(captured, other_captured, strict=True))


def _cell(binding) -> tuple[tuple, list] | None:
    """A binding's cell (`RowProgram.cell`, at traced block indices and its unit's operands) as `_alike`
    compares it: its context beside its closed program's in-process structure, and the constants it and
    its nested programs capture (`_captured`), held live, never read back; None where no cell computes it."""
    from dew.algebra.terms import jaxpr_digest

    rule = _program(binding)
    rule = rule.row if isinstance(rule, DenseProgram) else rule
    if not isinstance(rule, RowProgram) or rule.cell is None:
        return None
    cell = rule.cell
    shapes = tuple(jax.ShapeDtypeStruct(tuple(1 if axis is None else (1, rule.unit)[axis] for axis in dims),
                                        full.dtype)
                   for dims, full in zip(rule.axes, rule.inputs, strict=True))
    index = jax.ShapeDtypeStruct((), jnp.int32)

    def cell_of(row, column, *tiles):
        return cell((row, column), (), *tiles)

    closed = jax.make_jaxpr(cell_of)(index, index, *shapes)
    structure = jaxpr_digest(closed, in_process=True)
    return (rule.axes, rule.unit, tuple(shape.dtype for shape in shapes), structure), _captured(closed)


def _captured(program: core.Jaxpr) -> list:
    """The constants a program captures, then each nested program's, in its equations' order."""
    found = list(program.consts)
    for equation in program.eqns:
        for inner in core.jaxprs_in_params(equation.params):
            found.extend(_captured(inner))
    return found


def _same(constant, other) -> bool:
    """Whether two cells' captured constants are one value: the same object, or host values of one shape,
    dtype and bits. A live value (an enclosing trace's, a device array) is its identity: two apart differ
    whatever they hold, as a hook choosing between two of its trace's scalars by its width binds two
    programs, and none is read back to compare."""
    if constant is other:
        return True
    if any(isinstance(each, (Tracer, jax.Array)) for each in (constant, other)):
        return False
    constant, other = np.asarray(constant), np.asarray(other)
    return (constant.shape == other.shape and constant.dtype == other.dtype
            and np.ascontiguousarray(constant).tobytes() == np.ascontiguousarray(other).tobytes())


def cell_columns(epilogue) -> int | None:
    """The columns of each cell an epilogue as bound (`bound`) computes from that cell's values alone, so it
    runs alike on any whole cells of the domain it was bound on (a map over each device's columns,
    `gemm_route.columns_mapped`): a hook its maker declares local, at its declared unit (`hooks.local_unit`:
    a block-wise hook's 32), or a restriction with a cell (`RowProgram.cell`, a dense program's row
    program's), at its unit, a quantizer's by its activation's; None for a dense program that needs its rows
    whole, or a user's hook unbound."""
    from .hooks import local_unit
    from .quantized import QuantizedRows

    rule = _program(epilogue)
    if rule is None:
        return (local_unit(epilogue) or 1) if _declared_local(epilogue) else None
    if isinstance(rule, QuantizedRows):
        rule = rule.activation
    rule = rule.row if isinstance(rule, DenseProgram) else rule
    if not isinstance(rule, RowProgram):
        return 1
    return None if rule.cell is None else rule.unit


def _restricts_whole(epilogue) -> bool:
    """Whether a grouped epilogue as bound (`bound`) computes each fragment of its output: a declared hook
    or a restriction with a cell (`RowProgram.cell`), a quantizer's by its activation's."""
    from .quantized import QuantizedRows

    rule = _program(epilogue)
    if isinstance(rule, QuantizedRows):
        rule = rule.activation
    return not isinstance(rule, RowProgram) or rule.cell is not None


def epilogue_restriction(ba):
    """A grouped launch's epilogue as its launch runs it (`bound`'s restriction of the whole program to a
    fragment; a hook its maker declares local as it is; a quantizer's block reader where its activation
    restricts), None where no fragment computes it (`grouped_matmul._output_launch` then hands the call
    to XLA's whole-output program)."""
    held = bound(ba.arguments['hooks'], ba.arguments, epilogue=True)
    return None if held.handed is not None else held.epilogue


def effective_hooks(ba):
    """`ba`'s hooks as its launch checks, prices and emits them: a grouped call's epilogue its restriction
    (`epilogue_restriction`) where one exists, the call's own otherwise (handed off whole)."""
    hooks = ba.arguments['hooks']
    if ba.arguments.get('dense') or hooks.epilogue is None:
        return hooks
    restricted = epilogue_restriction(ba)
    if restricted is None or restricted is hooks.epilogue:
        return hooks
    return dataclasses.replace(hooks, epilogue=restricted, epilogue_broadcast=())
