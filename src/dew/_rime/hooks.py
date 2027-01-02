"""Dew's hooks (`hooks.Hook`) as Rime's element programs: a hook's traced function, entrywise over
its site's tile and its side operands' tiles, built through Rime's one hook Builder (`rime.HookBuilder`) into
the program a GEMM composite's `hook`, `prologue_a` or `prologue_b` attribute carries (its canonical text).

A site's tile is its lanes (an epilogue's accumulators, a prologue's operand element); each side is a value
read at the element's place, by the axes it lies on (its rows', its columns' or depth's, its group's); every
primitive of the function is one of the program's entrywise operations, its values FP32, predicates or
unsigned 32-bit words (a packed operand's codes, `program`'s `unsigned` lanes, and the bits a program takes of
them). A function that reads anything else (a reduction, a product, a slice across its tile, a signed integer)
has no program: `Untranslatable` names what it read, and its call keeps XLA's route for it, reported where its
route is chosen."""

import collections
import dataclasses
import functools
import math
import types
import weakref
from collections.abc import Callable, Hashable, Sequence
from typing import NamedTuple

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax.core import Tracer as _Tracer, eval_jaxpr as _eval_jaxpr

TILE = (2, 3)
"""The extent a hook's tile is traced at: any extent of two or more along each axis traces the same program.
"""

_UNARY = {
    "neg": "neg", "abs": "abs", "exp": "exp", "exp2": "exp2", "log": "log", "sqrt": "sqrt", "rsqrt": "rsqrt",
    "tanh": "tanh", "logistic": "sigmoid", "erf": "erf", "floor": "floor", "ceil": "ceil",
}
_BINARY = {"add": "add", "add_any": "add", "sub": "sub", "mul": "mul", "div": "div", "max": "max",
           "min": "min"}
"""Each binary primitive's program operation: a tangent's sum (`add_any`, a linearization's) an add."""
_COMPARE = {"lt": "lt", "le": "le", "gt": "gt", "ge": "ge", "eq": "eq", "ne": "ne"}
_LOGIC = {"and": "and", "or": "or"}
_BITS = {"and": "band", "or": "bor", "xor": "bxor", "shift_left": "shl", "shift_right_logical": "shr",
         "add": "iadd", "sub": "isub", "mul": "imul"}
"""An unsigned word's operations, by the primitive that makes them (`Bits`): wrapping as uint32's do."""
_SHAPING = frozenset({"broadcast_in_dim", "reshape", "squeeze", "expand_dims", "stop_gradient", "copy",
                      "copy_p", "reduce_precision_none", "pvary"})
"""The primitives an element's value passes through unchanged: a shape's, a copy's, a map body's cast of an
invariant value to one varying over its axes (`pvary`)."""
_TAGS = {jnp.dtype(jnp.float32): "f32", jnp.dtype(jnp.bfloat16): "bf16", jnp.dtype(jnp.float16): "f16",
         jnp.dtype(jnp.float8_e4m3fn): "f8e4m3", jnp.dtype(jnp.float8_e5m2): "f8e5m2",
         jnp.dtype(jnp.float8_e8m0fnu): "f8e8m0", jnp.dtype(jnp.bool_): "pred",
         jnp.dtype(jnp.uint8): "u8", jnp.dtype(jnp.uint32): "u32"}


class Untranslatable(ValueError):
    """A hook no element program computes, by what it read."""


def tag(dtype) -> str:
    """Rime's tag for an element type a program reads or makes (`hooks::Dtype`)."""
    found = _TAGS.get(jnp.dtype(dtype))
    if found is None:
        raise Untranslatable(f"an element of {jnp.dtype(dtype)}, which no program holds")
    return found


def _side_index(axes: Sequence[str | None], tile_axes: tuple[str, str]) -> tuple[bool, str, str]:
    """How a side lying on `axes` spans the element's place: by its group, each of its rows, each of its
    columns (`*`), a block of `span` of its depths (`/span`, a `axes.depth_blocks` axis), or one
    value for all of them (`-`)."""
    from dew.nn.kernels.axes import blocks_of

    row, col = tile_axes
    spans = [span for axis in axes if (span := blocks_of(axis)) is not None]
    unknown = {axis for axis in axes if blocks_of(axis) is None} - {None, "groups", row, col}
    if unknown or (spans and col != "depth") or len(spans) > 1:
        raise Untranslatable(
            f"a side lying on {sorted(map(str, axes))}, which an element's place does not name")

    def along(name: str) -> str:
        if name in axes:
            return "*"
        return f"/{spans[0]}" if spans and name == col else "-"

    return "groups" in axes, along(row), along(col)


def _whole(axes: Sequence[str | None]) -> int | None:
    """Where a side held whole (`axes.WHOLE_AXIS`, as a call or a launch names it) lies among its
    `axes`, None for any other side."""
    from dew.nn.kernels.axes import is_whole

    return next((at for at, axis in enumerate(axes) if is_whole(axis)), None)


@dataclasses.dataclass(frozen=True)
class Parts:
    """One side operand holding `count` contiguous column parts side by side (`[rows, count * columns]`, a
    packed projection's operands), declared once (`+*/count`) and read entry by entry (`entry`) so all parts
    share one buffer operand and may alias a parted output in place."""
    count: int


type SideTile = jax.ShapeDtypeStruct | tuple[jax.ShapeDtypeStruct, ...]
"""A side's traced tile: one shape, or a tuple of per-entry shapes for a whole or parted side."""

type Placing = Sequence[str | None] | Parts
"""Where a side lies: the launch axes it spans (`_side_index`), or contiguous column parts (`Parts`)."""


@dataclasses.dataclass(frozen=True)
class _Declared:
    """One multi-entry side declared via `HookBuilder.declare` and read via `entry`, consuming `len(tiles)`
    traced invars."""
    tiles: tuple[jax.ShapeDtypeStruct, ...]
    place: tuple[bool, str, str]


type _Entry = tuple[jax.ShapeDtypeStruct, tuple[bool, str, str]] | _Declared


def _entries(tile: SideTile, axes: Placing, tile_axes: tuple[str, str]) -> list[_Entry]:
    """The sides a program reads of one side operand on `axes` (its tile as the hook takes it, `tile`), each
    beside where it reads it (`_side_index`'s): the side itself; a packed side's column parts (`Parts`, one
    `_Declared` side on `+*/count`, or plain `*` where `count == 1`); or a side held whole (its tile the tuple
    of its entries, `axes.entries`), each entry `at` of `count` as Rime reads the operand laid flat
    (`side_operands`): part `at` of the one launch axis the entries span (`+at/count`), or slot `at` of
    `count` where they span none (`#at/count`)."""
    if isinstance(axes, Parts):
        assert isinstance(tile, tuple) and len(tile) == axes.count, (tile, axes)
        if axes.count == 1:
            return [(tile[0], (False, "*", "*"))]
        return [_Declared(tile, (False, "*", f"+*/{axes.count}"))]
    at = _whole(axes)
    if at is None:
        assert isinstance(tile, jax.ShapeDtypeStruct), tile
        return [(tile, _side_index(axes, tile_axes))]
    assert isinstance(tile, tuple), tile
    grouped, row, col = _side_index([axis for axis in axes if axis != axes[at]], tile_axes)
    if at != 0 or grouped or (row, col) not in (("*", "-"), ("-", "*"), ("-", "-")):
        raise Untranslatable(f"a side held whole on {sorted(map(str, axes))}: its entries span more than one "
                             "launch axis, or follow its other axes")
    count = len(tile)
    if count == 1:
        return [(tile[0], (False, row, col))]

    def place(entry: int) -> tuple[bool, str, str]:
        if (row, col) == ("-", "-"):
            return False, f"#{entry}/{count}", "-"
        part = f"+{entry}/{count}"
        return (False, part, "-") if row == "*" else (False, "-", part)

    return [(each, place(entry)) for entry, each in enumerate(tile)]


def side_operands(sides: Sequence, axes_of: Sequence[Sequence[str | None]]) -> tuple:
    """A hook's side operands as its program reads them (`program`'s sides, `_entries`): each as it lies, but
    a side held whole, laid flat (`[entries * extent]`, a free reshape of its leading axis) once for each of
    its entries, each entry its part of it."""
    operands: list = []
    for side, axes in zip(sides, axes_of, strict=True):
        at = _whole(axes)
        if at is None:
            operands.append(side)
        else:
            flat = (jax.ShapeDtypeStruct((math.prod(side.shape),), side.dtype)
                    if isinstance(side, jax.ShapeDtypeStruct) else side.reshape(-1))
            operands.extend([flat] * side.shape[at])
    return tuple(operands)


@dataclasses.dataclass(frozen=True, slots=True)
class Program:
    """One translation of a hook. Each live side entry corresponds to one operand of the emitted program."""

    text: str
    read: tuple[bool, ...]

    def operands(self, sides: Sequence, axes_of: Sequence[Sequence[str | None]]) -> tuple:
        """The entries the launch passes in the same order as the builder declared them."""
        entries = side_operands(sides, axes_of)
        return tuple(side for side, live in zip(entries, self.read, strict=True) if live)


def is_dynamic_capture(const) -> bool:
    """Whether a jaxpr constant must be carried as a dynamic operand rather than inspected on host or
    folded into a static element program: tracers, JAX arrays, or non-scalar NumPy arrays."""
    return (isinstance(const, _Tracer | jax.Array)
            or (isinstance(const, np.ndarray) and const.ndim > 0))


def static_const_key(consts: Sequence) -> tuple[tuple[tuple[str, object], ...] | None, str | None]:
    """Hashable cache key for host-scalar jaxpr constants, refusing dynamic/non-numeric constants."""
    key: list[tuple[str, object]] = []
    for const in consts:
        if is_dynamic_capture(const):
            return None, "hook captures a dynamic, device, or non-scalar array operand"
        if isinstance(const, np.ndarray | np.generic):
            if not (jnp.issubdtype(const.dtype, jnp.number) or const.dtype == np.bool_):
                return None, f"hook captures a non-numeric constant of {const.dtype}"
            key.append((jnp.dtype(const.dtype).name, const.item()))
        elif isinstance(const, bool | int | float):
            key.append((type(const).__name__, const))
        else:
            return None, f"hook captures unsupported constant of {type(const).__name__}"
    return tuple(key), None


_Structure = tuple[jax.tree_util.PyTreeDef]


@dataclasses.dataclass(frozen=True)
class _LiftedCall:
    """Closure-free callable replaying a traced hook whose dynamic captures were lifted into trailing
    explicit operands (`lift_captures`), so `_stated.py` never copies captured device arrays to host."""

    jaxpr: jax_core.Jaxpr
    static_consts: tuple
    captured_slots: tuple[tuple[int, tuple[int, ...]], ...]
    out_tree: _Structure

    def __call__(self, *args):
        n_cap = len(self.captured_slots)
        base = args[:-n_cap]
        lifted = args[-n_cap:]
        consts = list(self.static_consts)
        for (slot, orig_shape), operand in zip(self.captured_slots, lifted, strict=True):
            consts[slot] = operand if operand.shape == orig_shape else operand.reshape(orig_shape)
        flat_out = _eval_jaxpr(self.jaxpr, consts, *jax.tree.leaves(base))
        return jax.tree.unflatten(self.out_tree[0], flat_out)


class DerivedOnce[T]:
    """What a caller derives of a hook at each domain (its programs, its verdict), made once and held while
    the hook lives where its identity names it (a plain function or partial, its code and closure its own),
    by the domain beside this trace's context, its facts apart (`options.trace_context`), and validated and
    replayed by the facts its making read (`dew._cache.holding`: a model's quantization rule, which a hook
    may read, among them). A value is detached data (texts, reasons), never the hook, a trace's operand or an
    exception whose traceback reaches either, so holding it keeps nothing alive; any other callable (a
    subclass's, whose equality and hash may be its own; a jitted or a custom-derivative function) is derived
    at each call."""

    def __init__(self, held: int) -> None:
        self._held: weakref.WeakKeyDictionary[Callable, collections.OrderedDict] = weakref.WeakKeyDictionary()
        self._bound = held

    def __call__(self, fn: Callable, domain: Hashable, make: Callable[[], T]) -> T:
        from dew import _cache
        from dew.nn.kernels import options

        if type(fn) is not types.FunctionType and type(fn) is not functools.partial:
            return make()
        if (held := self._held.get(fn)) is None:
            held = self._held[fn] = collections.OrderedDict()
        return _cache.holding(held, (domain, options.trace_context(facts_apart=True)), make, self._bound)


class Lifted(NamedTuple):
    """Unified real-domain capture lifting result (`lift_captures`): closure-free callable, lifted dynamic
    operands and optional GEMM side `(shape, axes)` layouts."""

    fn: Callable
    operands: tuple
    layouts: tuple[tuple[tuple[int, ...], tuple[str | None, ...]] | None, ...]


def _captured_side_layout(
    value, axes: tuple[int, ...], tile: tuple[int, ...], tile_axes: tuple[str, str],
) -> tuple[tuple[int, ...], tuple[str | None, ...]] | None:
    """Map a captured JAX array/tracer's active tile axes to its canonical side `(shape, axes)`."""
    if not isinstance(value, _Tracer | jax.Array):
        return None
    active = tuple(i for i, size in enumerate(value.shape) if size != 1)
    if len(axes) != len(active):
        return None
    if axes == ():
        return (1,), (None,)
    if len(tile) == 2 and axes == (0,) and value.shape[active[0]] == tile[0]:
        return (tile[0],), (tile_axes[0],)
    if len(tile) == 2 and axes == (1,) and value.shape[active[0]] == tile[1]:
        return (tile[1],), (tile_axes[1],)
    if (len(tile) == 2 and axes == (0, 1)
            and (value.shape[active[0]], value.shape[active[1]]) == tile):
        return tile, tile_axes
    return None


def lift_captures(
    fn: Callable,
    in_avals: Sequence,
    *,
    with_jvp: bool = False,
    tile_axes: tuple[str, str] | None = None,
) -> Lifted:
    """Trace `fn` on its real domain `in_avals` and lift every dynamic capture (tracer, concrete device
    array, or non-scalar NumPy array) into explicit trailing operands without inspecting device values.
    When `with_jvp` is true, also inspects `jax.jvp` so JVP-rule-only captures preserve their derivative
    boundary. When `tile_axes` is given, derives each lifted capture's GEMM `Side` `(shape, axes)`."""
    closed, out_shape = jax.make_jaxpr(fn, return_shape=True)(*in_avals)
    out_tree = jax.tree.structure(out_shape)
    primal_slots = [(i, c) for i, c in enumerate(closed.consts) if is_dynamic_capture(c)]
    jvp_closed = None
    jvp_dyn: tuple = ()
    if with_jvp:
        n_in = len(in_avals)
        jvp_closed = jax.make_jaxpr(
            lambda *args: jax.jvp(fn, args[:n_in], args[n_in:])
        )(*in_avals, *in_avals)
        jvp_dyn = tuple(c for c in jvp_closed.consts if is_dynamic_capture(c))
    if not primal_slots and not jvp_dyn:
        return Lifted(fn, (), ())

    layouts: tuple[tuple[tuple[int, ...], tuple[str | None, ...]] | None, ...] = (None,) * len(primal_slots)
    if tile_axes is not None and in_avals:
        tile = tuple(in_avals[0].shape)
        try:
            positions = _trace_positions(closed.jaxpr)
        except Untranslatable:
            positions = {}
        layouts = tuple(
            _captured_side_layout(c, positions[var], tile, tile_axes)
            if (var := closed.jaxpr.constvars[i]) in positions else None
            for i, c in primal_slots
        )

    primal_ids = {id(c) for _, c in primal_slots}
    extra_jvp_dyn = bool(jvp_dyn) and any(id(c) not in primal_ids for c in jvp_dyn)
    if not extra_jvp_dyn:
        static_list: list[object] = [
            c[()] if isinstance(c, np.ndarray) and c.ndim == 0 else c for c in closed.consts
        ]
        captured_slots = tuple((i, tuple(c.shape)) for i, c in primal_slots)
        for i, _ in primal_slots:
            static_list[i] = None
        lifted_fn = _LiftedCall(closed.jaxpr, tuple(static_list), captured_slots, (out_tree,))
        return Lifted(lifted_fn, tuple(c for _, c in primal_slots), layouts)

    assert jvp_closed is not None
    from jax._src.interpreters import partial_eval as pe

    from dew.nn.derivative_kinds import KernelGlue
    from dew.nn.derivatives import contracted, declared_tangent

    p_jaxpr = pe.convert_constvars_jaxpr(closed.jaxpr)
    j_jaxpr = pe.convert_constvars_jaxpr(jvp_closed.jaxpr)
    n_p = len(closed.consts)

    def _lifted_primal(z, *consts):
        return _eval_jaxpr(p_jaxpr, (), *consts[:n_p], z)[0]

    def _lifted_tangent(primals, tangents):
        z, *consts = primals
        y_out, dy_out = _eval_jaxpr(j_jaxpr, (), *consts[n_p:], z, tangents[0])
        if n_p:
            _, dc_out = jax.jvp(lambda *cs: _lifted_primal(z, *cs),
                                tuple(consts[:n_p]), tuple(tangents[1:1 + n_p]))
            dy_out = dy_out + dc_out
        return y_out, dy_out

    lifted = contracted("test_a_declared_derivative_holds_every_order")(
        declared_tangent(KernelGlue(), _lifted_primal, _lifted_tangent))
    return Lifted(lifted, (*closed.consts, *jvp_closed.consts), ())


def program(fn: Callable, lanes: int, sides: Sequence[tuple[SideTile, Placing]],
            tile_axes: tuple[str, str], tile_dtype, out_dtypes: Sequence, *,
            unsigned: Sequence[int] = (), tile: tuple[int, ...] = TILE,
            out_spans: Sequence[int | None] | None = None) -> Program:
    """The program and live sides of `fn` over `lanes` tiles of `tile_dtype` (each `tile`, defaulting to
    `TILE` only for shape-independent internal read codecs; those `unsigned` names uint32, a packed
    operand's codes of each stream, `Packing`'s) and of each side's tile (`sides`), its outputs stored as
    `out_dtypes` (or summed over `out_spans` runs of columns in FP32 where given), the tile lying on
    `tile_axes` (an epilogue's `('rows', 'columns')`, a prologue's `('rows', 'depth')`). Dynamic or device
    captures are lifted upstream by `lift_captures` into explicit `sides` and are never copied to host."""
    from dew.nn.kernels._gemm.hooks import logical_tracer

    logical = logical_tracer(fn)
    if logical is not None:
        fn, tile, side_tiles = logical.logical_trace(tile, [s for s, _ in sides])
    else:
        side_tiles = [s for s, _ in sides]
    tiles = [jax.ShapeDtypeStruct(tile, jnp.uint32 if lane in unsigned else tile_dtype)
             for lane in range(lanes)]
    return program_of(jax.make_jaxpr(fn)(*tiles, *side_tiles), lanes, sides, tile_axes,
                      out_dtypes, unsigned=unsigned, out_spans=out_spans)


def output_of(body: jax_core.Jaxpr, output: int) -> Callable:
    """Hook `body` (already traced) as a function of its operands making its `output`th result alone: its
    recorded equations bound again, never its source's, so a caller deriving several programs of one hook
    (a norm activation and its slope) translates each from the one trace."""
    return lambda *args: _eval_jaxpr(body.jaxpr, body.consts, *args)[output]


def program_of(body: jax_core.Jaxpr, lanes: int, sides: Sequence[tuple[SideTile, Placing]],
               tile_axes: tuple[str, str], out_dtypes: Sequence, *, unsigned: Sequence[int] = (),
               out_spans: Sequence[int | None] | None = None) -> Program:
    """`program` of a hook already traced at its lanes' tiles then each side's (`body`), so a caller that
    reads its captures from that trace translates the same graph. Its outputs' work alone
    (`programs.pruned`): a value no output reads (the primal a pullback's forward forms) is no node of its
    program, nor a side only it reads one the program reads."""
    from dew.nn import programs

    entries = [entry for side, axes in sides for entry in _entries(side, axes, tile_axes)]
    flat, _, _ = programs.flattened(body)
    traced = programs.pruned(flat)
    outs = traced.jaxpr.outvars
    if len(outs) != len(out_dtypes):
        raise Untranslatable(f"a hook making {len(outs)} outputs where its call stores {len(out_dtypes)}")
    spans = (None,) * len(out_dtypes) if out_spans is None else tuple(out_spans)
    if len(spans) != len(out_dtypes):
        raise Untranslatable(f"a hook stating {len(spans)} output spans for {len(out_dtypes)} outputs")
    try:
        return _built(traced, lanes, unsigned, entries, out_dtypes, spans)
    except _rime.HookRefused as refused:
        # Rime's builder refuses what no element program states (`hooks::HookError`: an operation of a kind
        # it does not take, a program past its nodes or sides, a side held whole of too many entries); any
        # other error is a fault of the build, raised as it is.
        raise Untranslatable(f"a hook Rime's element programs do not state: {refused}") from refused


def _built(traced, lanes: int, unsigned: Sequence[int],
           entries: Sequence[tuple[jax.ShapeDtypeStruct, tuple[bool, str, str]] | _Declared],
           out_dtypes: Sequence, out_spans: tuple[int | None, ...]) -> Program:
    """`program`'s canonical text and live-operand mask of `traced` (its lanes, then each entry of its
    sides, `_entries`), built by Rime's builder."""
    builder = _rime.HookBuilder(lanes, list(unsigned))
    env: dict = {}
    for lane, var in enumerate(traced.jaxpr.invars[:lanes]):
        env[var] = builder.lane(lane)
    invar_live_tuple, positions = _side_reads(traced.jaxpr, lanes, entries)
    invar_live = iter(invar_live_tuple)
    invars = iter(traced.jaxpr.invars[lanes:])
    read: list[bool] = []
    for entry in entries:
        if isinstance(entry, _Declared):
            group = [(next(invars), next(invar_live)) for _ in entry.tiles]
            live = any(used for _, used in group)
            read.append(live)
            if live:
                side = builder.declare(tag(entry.tiles[0].dtype), *entry.place)
                for at, (var, used) in enumerate(group):
                    if used:
                        env[var] = builder.entry(side, at)
        else:
            side_tile, place = entry
            var, used = next(invars), next(invar_live)
            read.append(used)
            if used:
                env[var] = builder.side(tag(side_tile.dtype), *place)
    for var, value in zip(traced.jaxpr.constvars, traced.consts, strict=True):
        if var not in positions:
            continue
        env[var] = _constant(builder, value)
    _walk(builder, traced.jaxpr, env)
    for var, dtype, span in zip(traced.jaxpr.outvars, out_dtypes, out_spans, strict=True):
        output_value = _read(builder, env, var)
        if span is not None:
            if jnp.dtype(dtype) != jnp.float32:
                raise Untranslatable(f"a summed output stores float32, not {jnp.dtype(dtype)}")
            builder.output_summed(output_value, int(span))
        else:
            builder.output(output_value, tag(dtype))
    return Program(builder.finish(), tuple(read))


def _trace_positions(body) -> dict:
    """Propagate each result's active tile axes backwards to every live variable in `body`."""
    from dew.nn import programs

    positions: dict = {}

    def require(var, axes):
        if isinstance(var, jax_core.Var) and positions.setdefault(var, axes) != axes:
            raise Untranslatable("a hook reads a value at different coordinates")

    for var in body.outvars:
        require(var, tuple(i for i, size in enumerate(var.aval.shape) if size != 1))
    for eqn in reversed(body.eqns):
        if len(eqn.outvars) != 1:
            raise Untranslatable(f"an element operation with {len(eqn.outvars)} results")
        output, = eqn.outvars
        axes = positions.get(output, ())
        out = programs.shape_of(output)
        if eqn.primitive is jax.lax.reshape_p:
            if not programs.ordered_reshape(eqn):
                order = eqn.params["dimensions"]
                moving = [i for i in order if eqn.invars[0].aval.shape[i] != 1]
                if moving != sorted(moving):
                    raise Untranslatable("a reshape permutes a hook's elements")
            require(eqn.invars[0], axes)
            continue
        for var in eqn.invars:
            if not isinstance(var, jax_core.Var):
                continue
            shape = programs.shape_of(var)
            if shape == out or eqn.primitive is jax.lax.squeeze_p:
                require(var, axes)
                continue
            if math.prod(shape) == 1:
                require(var, ())
                continue
            dims = eqn.params["broadcast_dimensions"] if eqn.primitive is jax.lax.broadcast_in_dim_p else (
                range(len(out) - len(shape), len(out)))
            if len(shape) > len(out) or any(n not in (1, out[i]) for i, n in zip(dims, shape, strict=True)):
                raise Untranslatable(f"a hook operation mixing {shape} into {out}")
            active = [i for i, size in enumerate(out) if size != 1]
            if len(active) != len(axes):
                raise Untranslatable("a broadcast across a reshaped hook axis")
            source = tuple(axes[active.index(i)] for i, n in zip(dims, shape, strict=True) if n != 1)
            require(var, source)
    return positions


def _side_reads(
    body,
    lanes: int,
    entries: Sequence[tuple[jax.ShapeDtypeStruct, tuple[bool, str, str]] | _Declared],
) -> tuple[tuple[bool, ...], dict]:
    """Follow each result's row and column back to its live inputs. An element program ignores
    views, so each operand must be read at the same coordinate its launch supplies. Singleton
    axes have no coordinate and may be freely inserted or removed."""
    positions = _trace_positions(body)
    for var in body.invars[:lanes]:
        whole = tuple(i for i, n in enumerate(var.aval.shape) if n != 1)
        if var in positions and positions[var] != whole:
            raise Untranslatable("a hook moves a lane across its tile")
    places = [
        place
        for entry in entries
        for place in ([entry.place] * len(entry.tiles) if isinstance(entry, _Declared) else [entry[1]])
    ]
    for var, (group, row, col) in zip(body.invars[lanes:], places, strict=True):
        if var not in positions:
            continue
        varying = (group or (row != "-" and not row.startswith("#")), col != "-")
        expected = tuple(i for i, used in enumerate(varying) if used)
        if len(positions[var]) == len(expected) and positions[var] != expected:
            raise Untranslatable("a hook moves a side across its tile")
    return tuple(var in positions for var in body.invars[lanes:]), positions


def _constant(builder, value) -> int:
    """A host literal constant the program holds: one value, broadcast however its function laid it, a
    number of any width or a predicate; never reads a device array back to host."""
    if is_dynamic_capture(value):
        raise Untranslatable(
            f"a hook captures a {type(value).__name__} of shape {value.shape}, "
            "which no static constant or mapped side holds")
    values = np.unique(np.asarray(value))
    if values.size != 1:
        raise Untranslatable("a constant array of several values, which an element's program does not hold")
    if not (jnp.issubdtype(values.dtype, jnp.number) or values.dtype == np.bool_):
        raise Untranslatable(f"a constant of {values.dtype}, which an element's program does not hold")
    if np.issubdtype(values.dtype, np.unsignedinteger):
        return builder.integer(int(values[0]))
    return builder.constant(float(values[0]))


def _read(builder, env: dict, var) -> int:
    if isinstance(var, jax_core.Literal):
        return _constant(builder, var.val)
    return env[var]


def _walk(builder, jaxpr, env: dict) -> None:
    """Each equation of `jaxpr` as the program's values, inlining the calls it makes."""
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        args = [_read(builder, env, var) for var in eqn.invars]
        made = _made(builder, eqn, name, args)
        if name not in _SHAPING and name != "convert_element_type":
            # Each result in its own type, as XLA's program rounds an operation of narrow floats: a bf16
            # square subtracted from an fp32 side rounds the square first.
            made = [_narrowed(builder, value, var.aval.dtype) for value, var in zip(made, eqn.outvars,
                                                                                    strict=True)]
        env.update(zip(eqn.outvars, made, strict=True))


def _unsigned(dtype) -> bool:
    """Whether `dtype` is an unsigned word's (an element program holds uint32, a packed code's widened)."""
    return jnp.issubdtype(jnp.dtype(dtype), jnp.unsignedinteger)


def _narrowed(builder, value: int, dtype) -> int:
    """`value` narrowed to `dtype` where narrower than 32 bits: narrow floats rounded via `round`,
    narrow unsigned integers masked to their bit width so uint8/uint16 arithmetic wraps cleanly."""
    dtype = jnp.dtype(dtype)
    if _unsigned(dtype) and dtype.itemsize < 4:
        return builder.binary("band", value, builder.integer((1 << 8 * dtype.itemsize) - 1))
    if not jnp.issubdtype(dtype, jnp.floating) or dtype.itemsize >= 4:
        return value
    return builder.round(tag(dtype), value)


def _made(builder, eqn, name: str, args: list[int]) -> list[int]:
    """The values one equation makes, each an entrywise operation of the program."""
    if name in _SHAPING:
        return [args[0]]
    if name in _BITS and _unsigned(eqn.outvars[0].aval.dtype):
        return [builder.binary(_BITS[name], args[0], args[1])]
    if name == "bitcast_convert_type":
        return [_bitcast(builder, args[0], eqn.invars[0].aval.dtype, eqn.params["new_dtype"])]
    if name in _UNARY:
        return [builder.unary(_UNARY[name], args[0])]
    if name in ("max", "min") and _unsigned(eqn.outvars[0].aval.dtype):
        # An unsigned word's larger or smaller of two, its comparison's choice: a program's min and max are an
        # FP32 value's (an E8M0 scale's decode clamps its exponent so, `bits.e8m0_decoded`).
        first = builder.binary("gt" if name == "max" else "lt", args[0], args[1])
        return [builder.select(first, args[0], args[1])]
    if name in _BINARY:
        return [builder.binary(_BINARY[name], args[0], args[1])]
    if name in _COMPARE:
        return [builder.binary(_COMPARE[name], args[0], args[1])]
    if name in _LOGIC and eqn.outvars[0].aval.dtype == jnp.bool_:
        return [builder.binary(_LOGIC[name], args[0], args[1])]
    if name == "not" and eqn.outvars[0].aval.dtype == jnp.bool_:
        return [builder.not_(args[0])]
    if name == "not" and _unsigned(eqn.outvars[0].aval.dtype):
        # An unsigned word's complement: its bits against all ones (a LOP3 table's minterms).
        return [builder.binary("bxor", args[0], builder.integer(0xFFFFFFFF))]
    if name == "select_n" and len(args) == 3:
        return [builder.select(args[0], args[2], args[1])]
    if name == "integer_pow":
        return [_power(builder, args[0], eqn.params["y"], eqn.outvars[0].aval.dtype)]
    if name == "square":
        return [builder.binary("mul", args[0], args[0])]
    if name == "one_minus_square":
        # A tanh's slope (`jax.jvp`'s): one less the square as JAX lowers it, `(1 + x)(1 - x)`, which keeps
        # its bits near |x| = 1, where `1 - x*x` cancels them.
        one = builder.constant(1.0)
        return [builder.binary("mul", builder.binary("add", one, args[0]),
                               builder.binary("sub", one, args[0]))]
    if name == "convert_element_type":
        return [_converted(builder, args[0], eqn.invars[0].aval.dtype, eqn.params["new_dtype"])]
    if name == "round" and eqn.params.get("rounding_method") in (1, "TO_NEAREST_EVEN"):
        return [builder.unary("round_even", args[0])]
    raise Untranslatable(f"a hook reading {name}, which is no entrywise operation of an element program")


def _power(builder, value: int, exponent: int, dtype) -> int:
    """`value ** exponent` as products (a reciprocal of them where negative), each narrowed to `dtype` as
    XLA's program multiplies it (`_narrowed`)."""
    unsigned = _unsigned(dtype)
    if exponent == 0:
        return builder.integer(1) if unsigned else builder.constant(1.0)
    if unsigned and exponent < 0:
        raise Untranslatable("a negative integer power of an unsigned value")
    op = "imul" if unsigned else "mul"
    made = value
    for _ in range(abs(exponent) - 1):
        made = _narrowed(builder, builder.binary(op, made, value), dtype)
    return builder.unary("recip", made) if exponent < 0 else made


def _converted(builder, value: int, source, target) -> int:
    """A conversion between element types: rounding to a narrower float, a predicate's 1 or 0, a float's
    truth, an unsigned word's value as FP32 (`to_f32`) or a float's as one (`to_u32`, toward zero) and a
    narrower word's low bits; widening is the value itself, as every value a program holds is FP32 (a signed
    integer's too), a predicate or a 32-bit word."""
    source, target = jnp.dtype(source), jnp.dtype(target)
    if jnp.issubdtype(source, jnp.signedinteger):
        # A signed integer is held as FP32: every one a program reads is a constant's (`_constant`) or made
        # of them (a Python scalar a jitted call takes in, `jnp.where`'s zero).
        source = jnp.dtype(jnp.float32)
    if target == jnp.bool_:
        zero = builder.integer(0) if _unsigned(source) else builder.constant(0.0)
        return value if source == jnp.bool_ else builder.binary("ne", value, zero)
    if source == jnp.bool_:
        if _unsigned(target):
            return builder.select(value, builder.integer(1), builder.integer(0))
        return builder.select(value, builder.constant(1.0), builder.constant(0.0))
    if _unsigned(source) and _unsigned(target):
        if target.itemsize >= source.itemsize:
            return value
        return builder.binary("band", value, builder.integer((1 << 8 * target.itemsize) - 1))
    if _unsigned(source) and jnp.issubdtype(target, jnp.floating):
        return _narrowed(builder, builder.convert("to_f32", value), target)
    if jnp.issubdtype(source, jnp.floating) and _unsigned(target):
        converted = builder.convert("to_u32", value)
        if target.itemsize >= 4:
            return converted
        limit = builder.integer((1 << 8 * target.itemsize) - 1)
        return builder.select(builder.binary("lt", converted, limit), converted, limit)
    if not (jnp.issubdtype(source, jnp.floating) and jnp.issubdtype(target, jnp.floating)):
        raise Untranslatable(f"a conversion from {source} to {target}, which no element program holds")
    if target.itemsize >= 4:
        return value
    return builder.round(tag(target), value)


def _bitcast(builder, value: int, source, target) -> int:
    """A word's bits read as an FP32 value (`from_bits`), or an FP32 value's bits as a word (`to_bits`)."""
    source, target = jnp.dtype(source), jnp.dtype(target)
    if source == jnp.uint32 and target == jnp.float32:
        return builder.convert("from_bits", value)
    if source == jnp.float32 and target == jnp.uint32:
        return builder.convert("to_bits", value)
    raise Untranslatable(f"bits of {source} read as {target}, which no element program holds")


def _activations():
    """Dew's activations, its one logistic among them, imported where a program reads them."""
    from dew.nn import activations

    return activations


_JNP_UNARY = {
    "neg": jnp.negative, "abs": jnp.abs, "exp": jnp.exp, "exp2": jnp.exp2, "log": jnp.log, "log2": jnp.log2,
    "sqrt": jnp.sqrt, "rsqrt": jax.lax.rsqrt, "recip": jnp.reciprocal, "tanh": jnp.tanh,
    "sigmoid": lambda x: _activations().logistic(x), "silu": lambda x: _activations().silu(x),
    "gelu_tanh": lambda x: jax.nn.gelu(x, approximate=True),
    "erf": jax.scipy.special.erf, "floor": jnp.floor, "ceil": jnp.ceil, "round_even": jnp.round,
    "trunc": jnp.trunc,
}
_JNP_BINARY = {
    "add": jnp.add, "sub": jnp.subtract, "mul": jnp.multiply, "div": jnp.divide, "max": jnp.maximum,
    "min": jnp.minimum, "lt": jnp.less, "le": jnp.less_equal, "gt": jnp.greater, "ge": jnp.greater_equal,
    "eq": jnp.equal, "ne": jnp.not_equal, "and": jnp.logical_and, "or": jnp.logical_or,
}
_JNP_TYPES = {name: dtype for dtype, name in _TAGS.items()}
_SIDE_TYPES = {"pred": jnp.bool_, "u8": jnp.uint32, "u32": jnp.uint32}
"""The type a side of each tag is read as: a predicate's, a word's; every other's FP32."""
_JNP_BITS = {
    "band": jnp.bitwise_and, "bor": jnp.bitwise_or, "bxor": jnp.bitwise_xor, "shl": jnp.left_shift,
    "shr": jnp.right_shift, "iadd": jnp.add, "isub": jnp.subtract, "imul": jnp.multiply,
}


def _to_u32(value: jax.Array) -> jax.Array:
    """An FP32 value as an unsigned word toward zero, clamped to the word's range, NaN zero (`to_u32`)."""
    clamped = jnp.clip(jnp.trunc(value), 0.0, np.float32(np.iinfo(np.uint32).max))
    return jnp.where(jnp.isnan(value), jnp.uint32(0), clamped.astype(jnp.uint32))


_JNP_CONVERT = {
    "to_f32": lambda value: value.astype(jnp.float32), "to_u32": _to_u32,
    "from_bits": lambda value: jax.lax.bitcast_convert_type(value, jnp.float32),
    "to_bits": lambda value: jax.lax.bitcast_convert_type(value, jnp.uint32),
}


type Axis = tuple[str, int, int, int]
"""Rime's axis kind, span, entry index and entry count."""


@functools.cache
def info(text: str):
    """Rime decodes each canonical program once for all its launch and decomposition readers."""
    return _rime.hook_program_info(text)


def _side(value: jax.Array, placement, entry: int, rows, cols, groups,
          natural: tuple[int, int] | None = None) -> jax.Array:
    """Read one side at the program's coordinates, including the two dimensions of a packed member. Over a
    `natural` tile (`apply`'s integer extents, its coordinates each axis in order), a side lying whole on it,
    each axis a row's or a column's own or none (broadcast), is the tile as it is stored, shaped: no index
    array the size of the tile reads it back in the order it already lies in."""
    dtype, grouped, row, col = placement
    if grouped and groups is None:
        # Per-group callback tile (e.g. `LogicalProgram` under `gradient_epilogue`'s `vmap`): a group-only
        # side (`('groups',)`) is broadcast along the tile's rows (`tile_dims == (0,)`); any other grouped
        # side already has its leading group axis removed by `vmap`.
        if row[0] == "broadcast" and col[0] == "broadcast":
            row = ("block", 1, 0, 1)
        grouped = False
    side = value.astype(_SIDE_TYPES.get(dtype, jnp.float32))
    own = [(extent, axis[0] != "broadcast")
           for extent, axis in zip(natural or (), (row, col), strict=False)]
    if (natural is not None and not grouped
            and all(axis[0] == "broadcast" or axis[:2] == ("block", 1) for axis in (row, col))
            and side.shape == tuple(extent for extent, read in own if read)):
        return side.reshape(tuple(extent if read else 1 for extent, read in own))
    indices = [groups] if grouped else []
    for index, (kind, span, at, count) in ((rows, row), (cols, col)):
        if kind == "broadcast":
            continue
        if kind in ("block", "member"):
            indices.append(index if span == 1 else index // span)
            if kind == "member":
                indices.append(at)
        elif kind == "periodic":
            indices.append(index % span)
        elif kind in ("slot", "slots"):
            indices.append(entry if kind == "slots" else at)
        elif kind in ("part", "parts"):
            offset = entry if kind == "parts" else at
            indices.append(index + offset * (value.shape[len(indices)] // count))
        else:
            raise ValueError(f"unknown Rime hook axis {kind!r}")
    return side[tuple(indices)] if indices else side


def output_dtypes(text: str) -> tuple[jnp.dtype, ...]:
    """Storage types in program output order."""
    return tuple(_JNP_TYPES[dtype] for _, dtype, _ in info(text)["outputs"])


def reads_rows(text: str) -> bool:
    """Whether `text`'s canonical element program addresses any side or coordinate by row."""
    program = info(text)
    return (any(row[0] != "broadcast" for _, _, row, _ in program["sides"])
            or any(op != "round" and tag_name == "row" for op, _, tag_name in program["nodes"]))


def extent(text: str, sides: Sequence[jax.Array]) -> tuple[int, int]:
    """Rows and columns of a lane-free row map, from its sides that cover those axes."""
    def covers(axis: Axis, length: int) -> int | None:
        kind, span, _, count = axis
        if kind == "block" and span == 1:
            return length
        return length // count if kind in ("part", "parts") else None

    rows = cols = None
    for (_, grouped, row, col), side in zip(info(text)["sides"], sides, strict=True):
        if rows is None and row[0] != "broadcast":
            rows = covers(row, side.shape[int(grouped)])
        if cols is None and col[0] != "broadcast":
            cols = covers(col, side.shape[-1])
        if rows is not None and cols is not None:
            return rows, cols
    raise ValueError("a row map needs sides spanning its rows and columns")


def apply(text: str, lanes: Sequence[jax.Array], sides: Sequence[jax.Array], *, rows: int | jax.Array,
          cols: int | jax.Array, groups: jax.Array | None = None) -> list[jax.Array]:
    """Evaluate Rime's typed nodes in JAX. An integer extent of `rows` or `cols` walks its axis in order (a
    tile's natural coordinates, whose sides lying whole on it read as they are stored, `_side`); an array
    gives each place's own index. A summed output stores each run's sum with rows last."""
    program = info(text)
    places = program["sides"]
    natural = (rows, cols) if isinstance(rows, int) and isinstance(cols, int) else None
    if isinstance(rows, int):
        rows = jnp.arange(rows, dtype=jnp.int32)[:, None]
    if isinstance(cols, int):
        cols = jnp.arange(cols, dtype=jnp.int32)[None, :]
    coordinates = {"row": rows, "col": cols, "group": groups}
    values: list[jax.Array] = []
    for op, args, tag_name in program["nodes"]:
        if op == "lane":
            lane = args[0]
            made = lanes[lane].astype(jnp.uint32 if lane in program["unsigned"] else jnp.float32)
        elif op in ("side", "entry"):
            side = args[0]
            made = _side(sides[side], places[side], args[1] if op == "entry" else 0, rows, cols, groups,
                         natural)
        elif tag_name is not None:
            # The native node carries a tag only for a round's dtype or a coordinate's axis.
            if op == "round":
                made = values[args[0]].astype(_JNP_TYPES[tag_name]).astype(jnp.float32)
            else:
                position = coordinates[tag_name]
                if position is None:
                    raise ValueError("a group coordinate needs a grouped launch")
                made = position.astype(jnp.float32 if op == "coord" else jnp.uint32)
        elif op == "const":
            made = jnp.float32(np.uint32(args[0]).view(np.float32))
        elif op == "int":
            made = jnp.uint32(args[0])
        elif op == "not":
            made = jnp.logical_not(values[args[0]])
        elif op == "select":
            made = jnp.where(values[args[0]], values[args[1]], values[args[2]])
        elif op in _JNP_CONVERT:
            made = _JNP_CONVERT[op](values[args[0]])
        elif op in _JNP_UNARY:
            made = _JNP_UNARY[op](values[args[0]])
        elif op in _JNP_BITS:
            made = _JNP_BITS[op](values[args[0]], values[args[1]]).astype(jnp.uint32)
        else:
            made = _JNP_BINARY[op](values[args[0]], values[args[1]])
        values.append(made)

    # Batch axes may live only on the lanes. Every output, including a scalar or a side alone,
    # occupies the whole tile before any column runs are summed.
    shape = jnp.broadcast_shapes(*(x.shape for x in (*lanes, rows, cols, groups) if x is not None))
    outputs = []
    for var, _, span in program["outputs"]:
        value = jnp.broadcast_to(values[var], shape)
        if span is not None:
            # Rime counts a final partial run in ceil(columns / span).
            window = (1,) * (value.ndim - 1) + (span,)
            padding = ((0, 0),) * (value.ndim - 1) + ((0, -shape[-1] % span),)
            runs = jax.lax.reduce_window(value, np.float32(0), jax.lax.add, window, window, padding)
            value = jnp.swapaxes(runs, -2, -1)
        outputs.append(value)
    return outputs
