"""Dew's hooks (`templates.hooks.Hook`) as Rime's element programs: a hook's traced function, entrywise over
its site's tile and its side operands' tiles, built through Rime's one hook Builder (`rime.HookBuilder`) into
the program a GEMM composite's `hook`, `prologue_a` or `prologue_b` attribute carries (its canonical text).

A site's tile is its lanes (an epilogue's accumulators, a prologue's operand element); each side is a value
read at the element's place, by the axes it lies on (its rows', its columns' or depth's, its group's); every
primitive of the function is one of the program's entrywise operations. A function that reads anything else (a
reduction, a product, a slice across its tile, an integer) has no program: `Untranslatable` names what it
read, and its call keeps XLA's route for it, reported where its route is chosen."""

from collections.abc import Callable, Sequence

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
import rime as _rime

TILE = (2, 3)
"""The extent a hook's tile is traced at: any extent of two or more along each axis traces the same program.
"""

_UNARY = {
    "neg": "neg", "abs": "abs", "exp": "exp", "exp2": "exp2", "log": "log", "sqrt": "sqrt", "rsqrt": "rsqrt",
    "tanh": "tanh", "logistic": "sigmoid", "erf": "erf", "floor": "floor", "ceil": "ceil",
}
_BINARY = {"add": "add", "sub": "sub", "mul": "mul", "div": "div", "max": "max", "min": "min"}
_COMPARE = {"lt": "lt", "le": "le", "gt": "gt", "ge": "ge", "eq": "eq", "ne": "ne"}
_LOGIC = {"and": "and", "or": "or"}
_SHAPING = frozenset({"broadcast_in_dim", "reshape", "squeeze", "expand_dims", "stop_gradient", "copy",
                      "copy_p", "reduce_precision_none"})
_INLINED = frozenset({"pjit", "closed_call", "custom_jvp_call", "custom_vjp_call", "custom_vjp_call_jaxpr",
                      "remat", "checkpoint", "marked_call"})
_TAGS = {jnp.dtype(jnp.float32): "f32", jnp.dtype(jnp.bfloat16): "bf16", jnp.dtype(jnp.float16): "f16",
         jnp.dtype(jnp.float8_e4m3fn): "f8e4m3", jnp.dtype(jnp.float8_e5m2): "f8e5m2",
         jnp.dtype(jnp.bool_): "pred"}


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
    columns (`*`), a block of `span` of its depths (`/span`, a `templates.axes.depth_blocks` axis), or one
    value for all of them (`-`)."""
    from dew.nn.kernels.templates.axes import blocks_of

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


def program(fn: Callable, lanes: int, sides: Sequence[tuple[jax.ShapeDtypeStruct, Sequence[str | None]]],
            tile_axes: tuple[str, str], tile_dtype, out_dtypes: Sequence) -> str:
    """`fn`'s element program's canonical text: `fn` of `lanes` tiles of `tile_dtype` (each `TILE`) and of
    each side's tile (`sides`, each its tile as the hook takes it at a `TILE` of the launch, its dimensions of
    one and blocks of the depth one value wide, and the launch axes the side lies on, which say where each
    element reads it), its outputs stored as `out_dtypes`, the tile lying on `tile_axes` (an epilogue's
    `('rows', 'columns')`, a prologue's `('rows', 'depth')`)."""
    places = [_side_index(axes, tile_axes) for _, axes in sides]
    tiles = [jax.ShapeDtypeStruct(TILE, tile_dtype)] * lanes
    traced = jax.make_jaxpr(fn)(*tiles, *(tile for tile, _ in sides))
    builder = _rime.HookBuilder(lanes)
    env: dict = {}
    for lane, var in enumerate(traced.jaxpr.invars[:lanes]):
        env[var] = builder.lane(lane)
    for (tile, _), place, var in zip(sides, places, traced.jaxpr.invars[lanes:], strict=True):
        env[var] = builder.side(tag(tile.dtype), *place)
    for var, value in zip(traced.jaxpr.constvars, traced.consts, strict=True):
        env[var] = _constant(builder, value)
    _walk(builder, traced.jaxpr, env)
    outs = traced.jaxpr.outvars
    if len(outs) != len(out_dtypes):
        raise Untranslatable(f"a hook making {len(outs)} outputs where its call stores {len(out_dtypes)}")
    for var, dtype in zip(outs, out_dtypes, strict=True):
        builder.output(_read(builder, env, var), tag(dtype))
    return builder.finish()


def _constant(builder, value) -> int:
    """A constant the program holds: one value, broadcast however its function laid it."""
    values = np.unique(np.asarray(value))
    if values.size != 1 or not (np.issubdtype(values.dtype, np.number) or values.dtype == np.bool_):
        raise Untranslatable("a constant array of several values, which an element's program does not hold")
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
        if name in _INLINED:
            keys = ("jaxpr", "call_jaxpr", "fun_jaxpr")
            inner = next((eqn.params[key] for key in keys if key in eqn.params), None)
            if inner is None:
                raise Untranslatable(f"a call {name} whose body the program cannot read")
            # A Jaxpr carries its own constants on JAX 0.12 (ClosedJaxpr is its alias).
            scope = dict(zip(inner.invars, args, strict=True))
            scope.update({var: _constant(builder, value)
                          for var, value in zip(inner.constvars, inner.consts, strict=True)})
            _walk(builder, inner, scope)
            for out, var in zip(eqn.outvars, inner.outvars, strict=True):
                env[out] = _read(builder, scope, var)
            continue
        made = _made(builder, eqn, name, args)
        if name not in _SHAPING and name != "convert_element_type":
            # Each result in its own type, as XLA's program rounds an operation of narrow floats: a bf16
            # square subtracted from an fp32 side rounds the square first.
            made = [_narrowed(builder, value, var.aval.dtype) for value, var in zip(made, eqn.outvars,
                                                                                    strict=True)]
        env.update(zip(eqn.outvars, made, strict=True))


def _narrowed(builder, value: int, dtype) -> int:
    """`value`, held as FP32, rounded to `dtype` where that is a narrower float (its program's `round`)."""
    dtype = jnp.dtype(dtype)
    if not jnp.issubdtype(dtype, jnp.floating) or dtype.itemsize >= 4:
        return value
    return builder.round(tag(dtype), value)


def _made(builder, eqn, name: str, args: list[int]) -> list[int]:
    """The values one equation makes, each an entrywise operation of the program."""
    if name in _SHAPING:
        return [args[0]]
    if name in _UNARY:
        return [builder.unary(_UNARY[name], args[0])]
    if name in _BINARY:
        return [builder.binary(_BINARY[name], args[0], args[1])]
    if name in _COMPARE:
        return [builder.binary(_COMPARE[name], args[0], args[1])]
    if name in _LOGIC and eqn.outvars[0].aval.dtype == jnp.bool_:
        return [builder.binary(_LOGIC[name], args[0], args[1])]
    if name == "not" and eqn.outvars[0].aval.dtype == jnp.bool_:
        return [builder.not_(args[0])]
    if name == "select_n" and len(args) == 3:
        return [builder.select(args[0], args[2], args[1])]
    if name == "integer_pow":
        return [_power(builder, args[0], eqn.params["y"], eqn.outvars[0].aval.dtype)]
    if name == "square":
        return [builder.binary("mul", args[0], args[0])]
    if name == "convert_element_type":
        return [_converted(builder, args[0], eqn.invars[0].aval.dtype, eqn.params["new_dtype"])]
    if name == "round" and eqn.params.get("rounding_method") in (1, "TO_NEAREST_EVEN"):
        return [builder.unary("round_even", args[0])]
    raise Untranslatable(f"a hook reading {name}, which is no entrywise operation of an element program")


def _power(builder, value: int, exponent: int, dtype) -> int:
    """`value ** exponent` as products (a reciprocal of them where negative), each rounded to `dtype` as XLA's
    program multiplies it (`_narrowed`)."""
    if exponent == 0:
        return builder.constant(1.0)
    made = value
    for _ in range(abs(exponent) - 1):
        made = _narrowed(builder, builder.binary("mul", made, value), dtype)
    return builder.unary("recip", made) if exponent < 0 else made


def _converted(builder, value: int, source, target) -> int:
    """A conversion between element types: rounding to a narrower float, a predicate's 1 or 0, a float's
    truth; widening is the value itself, as every value a program holds is FP32 or a predicate."""
    source, target = jnp.dtype(source), jnp.dtype(target)
    if target == jnp.bool_:
        return value if source == jnp.bool_ else builder.binary("ne", value, builder.constant(0.0))
    if source == jnp.bool_:
        return builder.select(value, builder.constant(1.0), builder.constant(0.0))
    if not (jnp.issubdtype(source, jnp.floating) and jnp.issubdtype(target, jnp.floating)):
        raise Untranslatable(f"a conversion from {source} to {target}, which no element program holds")
    if target.itemsize >= 4:
        return value
    return builder.round(tag(target), value)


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
_JNP_TYPES = {"f32": jnp.float32, "bf16": jnp.bfloat16, "f16": jnp.float16, "f8e4m3": jnp.float8_e4m3fn,
              "f8e5m2": jnp.float8_e5m2, "pred": jnp.bool_}


def _spanned(index: jax.Array, axis: str) -> jax.Array | None:
    """Where a side spanning a coordinate as `axis` (its canonical tag) reads at `index`: none for one value
    for all, `index` for each, `index // span` for a block's, `index % period` for a period's."""
    if axis == "-":
        return None
    if axis == "*":
        return index
    if axis.startswith("/"):
        return index // int(axis[1:])
    return index % int(axis[1:])


def apply(text: str, lanes: Sequence[jax.Array], sides: Sequence[jax.Array], *, rows: jax.Array,
          cols: jax.Array, groups: jax.Array | None = None) -> list[jax.Array]:
    """The program whose canonical text is `text` at every element, as XLA computes it: `lanes` the site's
    `[rows, cols]` tiles, each side read at the element's place (`rows`, `cols`, `groups`: each element's
    coordinates, broadcast to the tile), each output in FP32 (a predicate's as a bool), rounded where the
    program rounds. A composite's decomposition: Rime's kernel runs the same program."""
    statements = text.split(";")
    values: list[jax.Array] = []
    side_index = 0
    side_values: list[jax.Array] = []
    outputs: list[jax.Array] = []
    for statement in statements[1:]:
        fields = statement.split(" ")
        head = fields[0]
        if head == "s":
            dtype, row, col = fields[1], fields[2], fields[3]
            grouped = row.startswith("g")
            row = row[1:] if grouped else row
            indices = (groups if grouped else None, _spanned(rows, row), _spanned(cols, col))
            at = tuple(index for index in indices if index is not None)
            side = sides[side_index].astype(jnp.float32) if dtype != "pred" else sides[side_index]
            side_values.append(side[at] if at else jnp.broadcast_to(side, jnp.broadcast_shapes(rows.shape,
                                                                                               cols.shape)))
            side_index += 1
            continue
        if head == "o":
            outputs.append(values[int(fields[1])])
            continue
        if head == "lane":
            made = lanes[int(fields[1])].astype(jnp.float32)
        elif head == "side":
            made = side_values[int(fields[1])]
        elif head == "coord":
            made = {"row": rows, "col": cols, "group": groups}[fields[1]].astype(jnp.float32)
        elif head == "const":
            made = jnp.float32(np.uint32(int(fields[1], 16)).view(np.float32))
        elif head == "not":
            made = jnp.logical_not(values[int(fields[1])])
        elif head == "select":
            made = jnp.where(values[int(fields[1])], values[int(fields[2])], values[int(fields[3])])
        elif head == "round":
            made = values[int(fields[2])].astype(_JNP_TYPES[fields[1]]).astype(jnp.float32)
        elif len(fields) == 2:
            made = _JNP_UNARY[head](values[int(fields[1])])
        else:
            made = _JNP_BINARY[head](values[int(fields[1])], values[int(fields[2])])
        values.append(made)
    return outputs
