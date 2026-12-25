"""A program written back as Python (docs/design/algebra.md §6.11): a jaxpr printed as a plain JAX function,
each equation its primitive bound at its own parameters (`lax.<name>_p.bind`; one of several operands through
`_generated.bound`, its operands cast to vary alike first as JAX's own operations cast them), so the function
computes exactly what the jaxpr does, bit for bit, but for a choice by the platform it lowers for, printed as
its default branch (a GPU's and a TPU's: Dew's products under a CPU's wide arithmetic choose the CPU's own,
`dew.nn.precision`); and a compensated candidate (`compensated`, §6.9) whose elementwise sums carry their own
and their direct products' rounding residuals, and whose reductions compensate their sums. The transforms are
protected from the algebra's rewrites. Generation and dev-time admission measure the same text.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import logging
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import core
from jax._src.interpreters import partial_eval
from jax.core import ShapedArray
from jax.extend import core as jcore

_log = logging.getLogger(__name__)

WIDTH = 110
"""The tree's line length (pyproject.toml's ruff), which every printed line keeps."""

INLINED = frozenset({"pjit", "jit", "closed_call", "core_call"})
"""The call primitives whose body is printed in their place: a call that computes its body, no rule of its
own (a custom derivative's call is refused, its rule not a value's)."""

IMPORTS = ({"functools": "import functools", "Callable": "from collections.abc import Callable"},
           {"jnp": "import jax.numpy as jnp", "np": "import numpy as np", "lax": "from jax import lax"},
           {"activations": "from dew.nn import activations", "precision": "from dew.nn import precision",
            "_generated": "from dew.nn.derived import _generated"})
"""The imports a printed function or a generated module may read, by the name it reads, in the tree's
sections (the standard library's, the third parties', Dew's) and order (`imports`)."""


def imports(text: str) -> list[str]:
    """The imports `text` reads (`IMPORTS`), each where it reads its name, a blank line between sections."""
    # A name read as a module's (`np.`) or a generic's (`Callable[`), never a keyword argument's.
    found = [_joined([line for name, line in section.items() if re.search(rf"(?<![\w.]){name}[.\[]", text)])
             for section in IMPORTS]
    return [line for number, lines in enumerate(section for section in found if section)
            for line in ([""] if number else []) + lines]


def _joined(lines: list[str]) -> list[str]:
    """`lines` with the names one module gives (`from m import a`, `from m import b`) in one import, as the
    tree's import order writes them."""
    joined: dict[str, list[str]] = {}
    for line in lines:
        module, _, name = line.partition(" import ")
        joined.setdefault(module, []).append(name)
    return [f"{module} import {', '.join(names)}" if module.startswith("from ") else module
            for module, names in joined.items()]


class Unprintable(ValueError):
    """A program with an equation no plain JAX call writes as the jaxpr holds it (a custom derivative's call,
    a primitive JAX does not export, a parameter of no literal form)."""


@dataclasses.dataclass(frozen=True)
class Ref:
    name: str


@dataclasses.dataclass(frozen=True)
class PrimitiveRef(Ref):
    """A helper's argument standing for the primitive each of its copies binds (a shift's direction,
    `_component_sharing`): bound as a primitive is (`_called`)."""


@dataclasses.dataclass(frozen=True)
class Extent:
    operand: Ref
    axis: int


@dataclasses.dataclass(frozen=True)
class DtypeOf:
    """An operand's dtype, as a float literal of an input's dtype is written (`_Printer.literal`)."""

    operand: Ref


@dataclasses.dataclass(frozen=True)
class Layout:
    dimensions: tuple[int | Extent, ...]


@dataclasses.dataclass(frozen=True)
class Literal:
    dtype: str | Ref | DtypeOf
    shape: tuple[int, ...]
    data: bytes
    """Its value's bytes in its dtype; a float written over an input's dtype (`DtypeOf`), its value's as
    float64 holds it exactly."""
    integer: int | Ref | None = None


@dataclasses.dataclass(frozen=True)
class Primitive:
    value: jcore.Primitive


@dataclasses.dataclass(frozen=True)
class Call:
    callee: str | Ref | Primitive
    operands: tuple[Operand, ...]
    keywords: tuple[tuple[str, Operand], ...] = ()


@dataclasses.dataclass(frozen=True)
class ScalarParameter:
    """Boolean or float static parameter; equality preserves its original spelling, including -0."""

    value: bool | str

@dataclasses.dataclass(frozen=True)
class StaticTuple:
    values: tuple[Operand, ...]


@dataclasses.dataclass(frozen=True)
class Switch:
    """A choice of a body by a value the program computes (`lax.cond`'s equation, a range rescue run only
    where a tile needs it): `lax.switch` of its index over its branches, each a function of its operands
    printed before the function choosing it and named after it (`Body.render`), or, its body None, the
    function its label names (a module's generated branches each printed once, `generate._emitted`)."""

    index: Operand
    branches: tuple[tuple[str, Body | None], ...]
    operands: tuple[Operand, ...]


type Operand = (Ref | Extent | Layout | Literal | Primitive | Call | ScalarParameter | StaticTuple | Switch
                | int | str | np.dtype | enum.Enum | None)


@dataclasses.dataclass(frozen=True)
class Binding:
    targets: tuple[str, ...]
    value: Operand
    unpack: bool = False
    constant: bool = False

    def lines(self, scope: str = "") -> list[str]:
        """Its lines in the function `scope`, after which a switch names its branches (`Body.render`)."""
        names = ", ".join(self.targets)
        if self.unpack and len(self.targets) == 1:
            names += ","
        head = f"    {names} = " if names else "    "
        if isinstance(self.value, Call):
            callee, arguments = _called(self.value)
            callee += "("
            if len(self.targets) > 1 and len(head + callee) > WIDTH:
                lhs = wrapped("    (", list(self.targets), ",")
                return [*lhs, *wrapped("    ) = " + callee, arguments, ")")]
            return wrapped(head + callee, arguments, ")")
        if isinstance(self.value, Switch):
            choices = _tuple(label if body is None else f"{scope}_{label}"
                             for label, body in self.value.branches)
            return wrapped(head + "lax.switch(", [expression(self.value.index), choices,
                                                  *map(expression, self.value.operands)], ")")
        if self.constant and isinstance(self.value, Literal):
            assert isinstance(self.value.dtype, str)
            held = np.frombuffer(self.value.data, np.dtype(self.value.dtype)).reshape(self.value.shape)
            return _constant(names, held)
        return [head + expression(self.value)]


@dataclasses.dataclass(frozen=True)
class Body:
    inputs: tuple[str, ...]
    statements: tuple[Binding | str, ...]
    outputs: tuple[Operand, ...]

    def render(self, name: str) -> str:
        """Its text as the function `name`, each branch a switch of it chooses (`Switch`) a function printed
        before it, named `name` and the branch's label."""
        branches = "".join(body.render(f"{name}_{label}") + "\n\n" for statement in self.statements
                           if isinstance(statement, Binding) and isinstance(statement.value, Switch)
                           for label, body in statement.value.branches if body is not None)
        lines = wrapped(f"def {name}(", list(self.inputs), "):")
        for statement in self.statements:
            lines.extend([statement] if isinstance(statement, str) else statement.lines(name))
        lines.extend(wrapped("    return (", list(map(expression, self.outputs)),
                             ",)" if len(self.outputs) == 1 else ")"))
        return branches + "\n".join(lines) + "\n"


def _called(call: Call) -> tuple[str, list[str]]:
    """`call`'s callee and its arguments as written: a primitive of several operands bound through
    `_generated.bound`, its operands cast to vary alike first as JAX's own operations cast them; any other
    called as it is."""
    if isinstance(call.callee, Primitive | PrimitiveRef) and len(call.operands) > 1:
        return "_generated.bound", [expression(call.callee), *_arguments(call)]
    callee = call.callee
    return callee if isinstance(callee, str) else expression(callee) + ".bind", _arguments(call)


def _arguments(call: Call) -> list[str]:
    return [*map(expression, call.operands),
            *(f"{name}={expression(value)}" for name, value in call.keywords)]


def expression(value: Operand) -> str:
    if isinstance(value, Ref):
        return value.name
    if isinstance(value, Extent):
        return f"{value.operand.name}.shape[{value.axis}]"
    if isinstance(value, ScalarParameter):
        return repr(value.value) if isinstance(value.value, bool) else _float(float.fromhex(value.value))
    if isinstance(value, Primitive):
        return f"lax.{value.value.name}_p"
    if isinstance(value, Call):
        callee, arguments = _called(value)
        return f"{callee}({', '.join(arguments)})"
    if isinstance(value, Layout):
        return _tuple(map(expression, value.dimensions))
    if isinstance(value, StaticTuple):
        return _tuple(map(expression, value.values))
    if isinstance(value, Literal):
        if isinstance(value.integer, Ref):
            assert not isinstance(value.dtype, DtypeOf)
            dtype = value.dtype.name if isinstance(value.dtype, Ref) else f"jnp.dtype({value.dtype!r})"
            return f"np.array({value.integer.name}, dtype={dtype})"
        if isinstance(value.dtype, DtypeOf):
            (real,) = np.frombuffer(value.data, np.float64)
            return f"np.array({_float(float(real))}, dtype={value.dtype.operand.name}.dtype)"
        assert isinstance(value.dtype, str)
        held = np.frombuffer(value.data, np.dtype(value.dtype)).reshape(value.shape)
        return _value(held, np.dtype(value.dtype))
    return _param(value)


def _tuple(parts) -> str:
    parts = tuple(parts)
    return f"({', '.join(parts)}{',' if len(parts) == 1 else ''})"


def _literal(value, dtype=None) -> Literal:
    held = np.asarray(value, dtype=dtype)
    scalar = int(held) if not held.ndim and jnp.issubdtype(held.dtype, jnp.integer) else None
    return Literal(held.dtype.name, tuple(held.shape), held.tobytes(), scalar)


@dataclasses.dataclass
class _Printer:
    """One function's text as it is printed: its lines, each value's name, each platform choice's index
    (`platforms`: the platforms its `platform_index` equation names), and, compensated, each sum's double word
    by the value it computes and the values already read from one."""

    lines: list[Binding | str] = dataclasses.field(default_factory=list)
    names: dict[jcore.Var, str] = dataclasses.field(default_factory=dict)
    platforms: dict[jcore.Var, tuple] = dataclasses.field(default_factory=dict)
    pairs: dict[jcore.Var, str] = dataclasses.field(default_factory=dict)
    read: set[jcore.Var] = dataclasses.field(default_factory=set)
    dimensions: dict[int, Extent] = dataclasses.field(default_factory=dict)
    placed: tuple[Ref, tuple] | None = None
    """The input whose placement a broadcast to its shape takes, and that shape (`formed`'s
    `borrow_placement`)."""
    rows: tuple[Ref, tuple] | None = None
    """A rows form's widest input and its shape, whose reduced axes and kept shape are printed over its rank
    (`formed`'s `rows`, `_rank_free`)."""
    floats: dict[str, Ref] = dataclasses.field(default_factory=dict)
    """The first input of each float dtype, by its name: a float literal of that dtype is written over its
    dtype (`literal`)."""
    count: int = 0
    used: bool = False

    def inputs(self, invars: Sequence[jcore.Var]) -> list[str]:
        """`invars` named as this function's inputs, the first of each float dtype read by `literal`."""
        named = [self.fresh("x") for _ in invars]
        self.names.update(zip(invars, named, strict=True))
        for var, name in zip(invars, named, strict=True):
            if jnp.issubdtype(held := _shaped(var).dtype, jnp.floating):
                self.floats.setdefault(np.dtype(held).name, Ref(name))
        return named

    def literal(self, value, dtype) -> Literal:
        """`value` as a literal of `dtype`: a float scalar (not a NaN, whose payload its bytes keep) of an
        input's dtype written over that input's dtype, its value exactly as float64 holds it (`DtypeOf`), so a
        form's cases at two float widths whose literals hold one real value, which both represent, print one
        body; any other in its own dtype."""
        held = np.asarray(value, dtype=dtype)
        if (not held.ndim and jnp.issubdtype(held.dtype, jnp.floating) and not np.isnan(held)
                and (typed_by := self.floats.get(held.dtype.name)) is not None):
            return Literal(DtypeOf(typed_by), (), np.float64(held).tobytes())
        return _literal(value, dtype)

    def fresh(self, prefix: str = "v") -> str:
        self.count += 1
        return f"{prefix}{self.count}"

    def emit(self, target: str, call: str, arguments: list[str]) -> None:
        self.lines.extend(wrapped(f"    {target} = {call}(", arguments, ")"))

    def operand(self, atom) -> Operand:
        if isinstance(atom, jcore.Literal):
            return self.literal(atom.val, _dtype(atom))
        if atom in self.pairs and atom not in self.read:
            self.read.add(atom)
            self.lines.append(f"    {self.names[atom]} = {self.pairs[atom]}[0]")
        return Ref(self.names[atom])

    def atom(self, atom) -> str:
        return expression(self.operand(atom))

    def pair(self, atom, negated: bool = False) -> str:
        """An operand as a double word (its own, or the value beside a zero), negated where `negated`."""
        if isinstance(atom, jcore.Var) and atom in self.pairs:
            held = self.pairs[atom]
            return f"(-{held}[0], -{held}[1])" if negated else held
        value = self.atom(atom)
        return f"({'-' if negated else ''}{value}, jnp.zeros_like({value}))"


def source(closed: core.Jaxpr, name: str, *, compensated: bool = False,
           borrow_shapes: bool = False) -> tuple[str, bool]:
    """`closed` printed as a function `name` over its inputs returning its outputs as a tuple, and whether a
    sum was compensated (`compensated`: always False where it is not asked). Raises `Unprintable` for an
    equation no plain call writes."""
    body, used = formed(closed, compensated=compensated, borrow_shapes=borrow_shapes)
    text = body.render(name)
    held(loaded(text, name), closed)
    return text, used


def formed(closed: core.Jaxpr, *, compensated: bool = False, borrow_shapes: bool = False,
           borrow_placement: bool = False, rows: bool = False) -> tuple[Body, bool]:
    """Collect bindings and their typed operands before rendering any component source. With
    `borrow_placement`, a broadcast to the shape of the first input of the largest rank takes that input's
    placement as it runs (`_generated.placed_like`): a selection between it and the input is legal on an
    explicit mesh, where an unplaced broadcast is replicated. With `rows` (a rows form's, rows first), a
    reduction over every axis of that input after its first and a shape of its first extent and ones are
    printed over its rank (`_generated.reduced`, `_generated.kept`), so the text runs at every rank; the
    generator refuses a form whose text differs between the ranks it was chosen at (`generate._rank_free`)."""
    printer = _Printer()
    inputs = printer.inputs(closed.jaxpr.invars)
    if (borrow_placement or rows) and closed.jaxpr.invars:
        widest = max(closed.jaxpr.invars, key=lambda var: len(_shaped(var).shape))
        held = (Ref(printer.names[widest]), tuple(_shaped(widest).shape))
        printer.placed = held if borrow_placement else None
        printer.rows = held if rows else None
    if borrow_shapes:
        for var, arg in zip(closed.jaxpr.invars, inputs, strict=True):
            for axis, extent in enumerate(_shaped(var).shape):
                if isinstance(extent, int) and extent > 1:
                    printer.dimensions.setdefault(extent, Extent(Ref(arg), axis))
    for var, value in zip(closed.jaxpr.constvars, closed.consts, strict=True):
        printer.names[var] = printer.fresh("c")
        printer.lines.append(Binding((printer.names[var],), _literal(value), constant=True))
    # The program's work its outputs read, through every call it inlines (`partial_eval.dce_jaxpr`, whose
    # rules prune a nested program's unread outputs and the work only they read): a helper traced as a call
    # of its own prints what an inline trace of it kept, never a statement nothing reads.
    live = closed.jaxpr.replace(
        eqns=partial_eval.dce_jaxpr(closed.jaxpr, used_outputs=True, instantiate=True)[0].eqns)
    uses = _sum_uses(live) if compensated else None
    _body(printer, live, uses)
    outputs = tuple(printer.operand(atom) for atom in live.outvars)
    return Body(tuple(inputs), tuple(printer.lines), outputs), printer.used


def _typed(aval: ShapedArray | jax.ShapeDtypeStruct) -> tuple:
    return tuple(aval.shape), np.dtype(aval.dtype), bool(aval.weak_type)


def _shaped(atom) -> ShapedArray:
    """A program's value's abstract value, an array's, else refused."""
    if not isinstance(atom.aval, ShapedArray):
        raise Unprintable(f"no plain call writes a {type(atom.aval).__name__} value")
    return atom.aval


def held(function: Callable, closed: core.Jaxpr) -> None:
    """Refuses a printed text whose outputs are not the program's in shape, dtype and weak type (a literal
    the program holds weak, printed strong, that reaches an output): what a plain call cannot write as the
    jaxpr holds it."""
    shaped = jax.eval_shape(function, *(
        jax.ShapeDtypeStruct(aval.shape, aval.dtype, weak_type=aval.weak_type)
        for aval in map(_shaped, closed.jaxpr.invars)))
    found = [_typed(leaf) for leaf in shaped]
    expected = [_typed(_shaped(atom)) for atom in closed.jaxpr.outvars]
    if found != expected:
        raise Unprintable(f"its printed outputs are {found}, the program's {expected}")


def _body(printer: _Printer, jaxpr: jcore.Jaxpr, uses: _SumUses | None) -> None:
    """Each equation of `jaxpr` printed in order, a call's body in its place (`INLINED`)."""
    for place, equation in enumerate(jaxpr.eqns):
        primitive = equation.primitive
        if primitive is jcore.primitives.platform_index_p:
            printer.platforms[equation.outvars[0]] = tuple(equation.params["platforms"])
            continue
        inner, operands = _inlined(printer.platforms, equation)
        if inner is not None:
            # A program's own constants with it (JAX's closed program is its jaxpr's alias).
            body: core.Jaxpr = inner.jaxpr
            consts = inner.consts
            _forget(printer, body)
            for var, value in zip(body.constvars, consts, strict=True):
                printer.names[var] = printer.fresh("c")
                printer.lines.append(Binding((printer.names[var],), _literal(value), constant=True))
            for var, atom in zip(body.invars, operands, strict=True):
                _alias(printer, var, atom)
            _body(printer, body, uses.nested[place] if uses is not None else None)
            for var, atom in zip(equation.outvars, body.outvars, strict=True):
                _alias(printer, var, atom)
            continue
        if uses is not None and (transform := _eft(equation, uses.summed)) is not None:
            _compensated(printer, equation, transform)
            continue
        if _dews_logistic(equation):
            # Dew's one logistic, its derivative declared (`activations.logistic`), called as itself.
            (out,), (operand,) = equation.outvars, equation.invars
            printer.names[out] = printer.fresh()
            printer.emit(printer.names[out], "activations.logistic", [printer.atom(operand)])
            continue
        if primitive is lax.cond_p:
            _switch(printer, equation)
            continue
        if getattr(lax, f"{primitive.name}_p", None) is not primitive:
            raise Unprintable(f"no plain call writes a {primitive.name} equation")
        outputs = [printer.fresh() for _ in equation.outvars]
        for var, named in zip(equation.outvars, outputs, strict=True):
            printer.names[var] = named
        operands = tuple(printer.operand(atom) for atom in equation.invars)
        keywords = tuple((key, _rank_free(printer, key, value) or _ended(printer, equation, key, value)
                          or (_layout(printer, value) if key in _EXTENTS else _parameter(value)))
                         for key, value in equation.params.items())
        if (printer.placed is not None and primitive is lax.broadcast_in_dim_p
                and equation.params.get("sharding") is None
                and tuple(_shaped(equation.outvars[0]).shape) == printer.placed[1]):
            keywords = tuple((key, Call("_generated.placed_like", (printer.placed[0],)) if key == "sharding"
                              else value) for key, value in keywords)
        printer.lines.append(Binding(tuple(outputs), Call(Primitive(primitive), operands, keywords),
                                     unpack=primitive.multiple_results))


def _switch(printer: _Printer, equation: jcore.JaxprEqn) -> None:
    """A `cond` equation printed as `lax.switch` of its index (`Switch`), each branch a function of the
    operands printed by a printer of its own and labelled by this one's count; where this one reads extents
    off its inputs (`formed`'s `borrow_shapes`), a branch reads them off its own."""
    index, *operands = equation.invars
    branches = []
    for branch in equation.params["branches"]:
        # A branch's program with its own constants (JAX's closed program is its jaxpr's alias), as `_body`
        # reads an inlined one.
        jaxpr: core.Jaxpr = branch.jaxpr
        inner = _Printer()
        inputs = inner.inputs(jaxpr.invars)
        if printer.dimensions:
            for var, arg in zip(jaxpr.invars, inputs, strict=True):
                for axis, extent in enumerate(_shaped(var).shape):
                    if isinstance(extent, int) and extent > 1:
                        inner.dimensions.setdefault(extent, Extent(Ref(arg), axis))
        for var, value in zip(jaxpr.constvars, branch.consts, strict=True):
            inner.names[var] = inner.fresh("c")
            inner.lines.append(Binding((inner.names[var],), _literal(value), constant=True))
        _body(inner, jaxpr, None)
        outputs = tuple(inner.operand(atom) for atom in jaxpr.outvars)
        branches.append((printer.fresh("branch"), Body(tuple(inputs), tuple(inner.lines), outputs)))
    chosen = Switch(printer.operand(index), tuple(branches), tuple(map(printer.operand, operands)))
    targets = [printer.fresh() for _ in equation.outvars]
    printer.names.update(zip(equation.outvars, targets, strict=True))
    printer.lines.append(Binding(tuple(targets), chosen, unpack=True))


def _dews_logistic(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` is Dew's one logistic as its declaration binds it: a declared derivative whose
    primal is one marked span of the kind the binder binds Dew's logistic in (`activations.LOGISTIC_KIND`)
    stating that logistic (`derivative_kinds.stated_operation`, `precision.logistic_value`). A form the
    evaluator writes through it (`walks.value_of`) prints a call of it, its declared derivative kept."""
    from dew.nn.activations import LOGISTIC_KIND
    from dew.nn.derivative_kinds import marked_call_p, stated_operation
    from dew.nn.precision import logistic_value

    if equation.primitive is not jcore.primitives.custom_jvp_call_p:
        return False
    primal = equation.params["call_jaxpr"].jaxpr
    if len(primal.eqns) != 1 or list(primal.outvars) != list(primal.eqns[0].outvars):
        return False
    (span,) = primal.eqns
    return (span.primitive is marked_call_p and span.params["kind"] == LOGISTIC_KIND
            and stated_operation(span) is logistic_value)


_EXTENTS = frozenset({"shape", "new_sizes"})
"""The parameters a printed equation states extents in (a broadcast's shape, a reshape's sizes), each read
from its declared inputs' shapes where they borrow them (`_layout`)."""


def _rank_free(printer: _Printer, key: str, value) -> Call | None:
    """A rows form's parameter printed over its widest input's rank (`formed`'s `rows`): a reduction's axes
    that are every axis after the first (`_generated.reduced`), and an extent tuple of its first extent and
    ones (`_generated.kept`); None for any other."""
    if printer.rows is None or not isinstance(value, tuple) or not all(isinstance(v, int) for v in value):
        return None
    ref, shape = printer.rows
    if key == "axes" and value == tuple(range(1, len(shape))):
        return Call("_generated.reduced", (ref,))
    if key in _EXTENTS and value == (shape[0], *(1,) * (len(shape) - 1)):
        return Call("_generated.kept", (ref,))
    return None


def _ended(printer: _Printer, equation: jcore.JaxprEqn, key: str, value) -> Layout | None:
    """A slice's limits where it borrows extents (`formed`'s `borrow_shapes`): each that is its operand's
    extent on its axis read off the operand (`operand.shape[axis]`), a slice to the end at whatever extent,
    so forms alike but for it print alike (a range rescue's branch at each width a case takes, printed once,
    `generate._hoisted`); None for any other parameter."""
    if not printer.dimensions or equation.primitive is not lax.slice_p or key != "limit_indices":
        return None
    (operand,) = equation.invars
    ended = [limit == extent for limit, extent in zip(value, _shaped(operand).shape, strict=True)]
    if not isinstance(operand, jcore.Var) or not any(ended):
        return None
    ref = Ref(printer.atom(operand))
    return Layout(tuple(Extent(ref, axis) if end else limit
                        for axis, (limit, end) in enumerate(zip(value, ended, strict=True))))


def _layout(printer: _Printer, value) -> Operand:
    """Identical emitted bodies may share extents read from their declared input shapes."""
    if not printer.dimensions or not isinstance(value, tuple):
        return _parameter(value)
    extents: list[int | Extent] = []
    for size in value:
        if not isinstance(size, int):
            return _parameter(value)
        extents.append(printer.dimensions.get(size, size))
    return Layout(tuple(extents))


def _parameter(value) -> Operand:
    if isinstance(value, tuple | list):
        return StaticTuple(tuple(map(_parameter, value)))
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value)
    if isinstance(value, bool):
        return ScalarParameter(value)
    if isinstance(value, float):
        return ScalarParameter(value.hex())
    if value is None or isinstance(value, int | str | np.dtype | enum.Enum):
        return value
    raise Unprintable(f"no literal form of a {type(value).__name__} parameter")


def _inlined(indices: Mapping[jcore.Var, tuple], equation: jcore.JaxprEqn) -> tuple:
    """The body an equation is printed as in its place and the operands its inputs are, or `(None, ())`: a
    call's body (`INLINED`), or a platform choice's default branch (a `cond` on a `platform_index` that names
    one, `printer.platforms`), its index dropped."""
    if equation.primitive.name in INLINED:
        return equation.params.get("jaxpr", equation.params.get("call_jaxpr")), equation.invars
    index = equation.invars[0] if equation.primitive is lax.cond_p and equation.invars else None
    platforms = indices.get(index) if isinstance(index, jcore.Var) else None
    if platforms is not None and None in platforms:
        return equation.params["branches"][platforms.index(None)], equation.invars[1:]
    return None, ()


def _forget(printer: _Printer, body: core.Jaxpr) -> None:
    """Every value of `body` unnamed before it is printed in place, so a body inlined again (one nested
    program called twice) binds its own names, pairs and reads afresh, none of an earlier call's."""
    for var in (*body.constvars, *body.invars, *(var for equation in body.eqns for var in equation.outvars)):
        printer.names.pop(var, None)
        printer.pairs.pop(var, None)
        printer.platforms.pop(var, None)
        printer.read.discard(var)


def _alias(printer: _Printer, var: jcore.Var, atom) -> None:
    """`var` named as `atom` is: a call's input as its operand, its output as its body's."""
    if isinstance(atom, jcore.Literal):
        printer.names[var] = printer.fresh()
        printer.lines.append(Binding((printer.names[var],), printer.literal(atom.val, _dtype(atom))))
        return
    printer.names[var] = printer.names[atom]
    if atom in printer.pairs:
        printer.pairs[var] = printer.pairs[atom]


def _dtype(atom) -> np.dtype:
    """A literal's or a value's dtype, as its abstract value states it."""
    aval = atom.aval
    if not isinstance(aval, ShapedArray):
        raise Unprintable(f"no literal form of a {type(aval).__name__} value")
    return np.dtype(aval.dtype)


def _floating(var) -> bool:
    return isinstance(var.aval, ShapedArray) and jnp.issubdtype(var.aval.dtype, jnp.floating)


@dataclasses.dataclass
class _SumUses:
    summed: set[jcore.Var]
    nested: dict[int, _SumUses]


def _sum_uses(jaxpr: jcore.Jaxpr, returns: Iterable[jcore.Var] = ()) -> _SumUses:
    """The printed program's summands, including either side of an inlined argument or return alias."""
    indices = {eq.outvars[0]: tuple(eq.params["platforms"]) for eq in jaxpr.eqns
               if eq.primitive is jcore.primitives.platform_index_p}
    summed = set(returns)
    nested = {}
    for place in range(len(jaxpr.eqns) - 1, -1, -1):
        equation = jaxpr.eqns[place]
        if _sum_pair(equation) or _sum_reduction(equation):
            summed.update(atom for atom in equation.invars if isinstance(atom, jcore.Var))
        inner, operands = _inlined(indices, equation)
        if inner is not None:
            outputs = zip(equation.outvars, inner.jaxpr.outvars, strict=True)
            returned = (var for out, var in outputs if out in summed and isinstance(var, jcore.Var))
            uses = _sum_uses(inner.jaxpr, returned)
            nested[place] = uses
            summed.update(atom for var, atom in zip(inner.jaxpr.invars, operands, strict=True)
                          if var in uses.summed and isinstance(atom, jcore.Var))
    return _SumUses(summed, nested)


def _sum_pair(equation: jcore.JaxprEqn) -> bool:
    return (equation.primitive in (lax.add_p, lax.sub_p)
            and all(_floating(var) for var in (*equation.invars, *equation.outvars)))


def _sum_reduction(equation: jcore.JaxprEqn) -> bool:
    return equation.primitive is lax.reduce_sum_p and _floating(equation.invars[0])


def _eft(equation: jcore.JaxprEqn, summands: set[jcore.Var]) -> str | None:
    """The dev-time transform rules, keeping a residual as a separate word, not in a real e-class."""
    primitive = equation.primitive
    if _sum_pair(equation):
        return "sum"
    if _sum_reduction(equation):
        return "reduction"
    if (primitive is lax.mul_p and equation.outvars[0] in summands
            and equation.params.get("out_dtype") is None):
        left, right = equation.invars
        out = equation.outvars[0].aval
        if (isinstance(out, ShapedArray) and not out.weak_type and out.dtype in (jnp.float32, jnp.float64)
                and all(isinstance(atom.aval, ShapedArray) and not atom.aval.weak_type
                        and atom.aval.dtype == out.dtype for atom in (left, right))):
            return "product"
    return None


def _compensated(printer: _Printer, equation: jcore.JaxprEqn, transform: str) -> None:
    """Emit protected TwoSum, TwoProduct, pair addition or compensated reduction."""
    printer.used = True
    (out,) = equation.outvars
    printer.names[out] = printer.fresh()
    if transform == "reduction":
        (operand,) = equation.invars
        args = [printer.atom(operand), _param(tuple(equation.params["axes"]))]
        if isinstance(operand, jcore.Var) and (pair := printer.pairs.get(operand)) is not None:
            args.append(f"residual={pair}[1]")
        printer.emit(printer.names[out], "precision.compensated_sum", args)
        return
    left, right = equation.invars
    pair = printer.fresh("p")
    printer.pairs[out] = pair
    if transform == "product":
        printer.emit(pair, "_generated.multiplied_words", [printer.atom(left), printer.atom(right)])
    elif any(isinstance(atom, jcore.Var) and atom in printer.pairs for atom in (left, right)):
        printer.emit(pair, "_generated.added_words",
                     [printer.pair(left), printer.pair(right, negated=equation.primitive is lax.sub_p)])
    else:
        left, right = printer.atom(left), printer.atom(right)
        signed_right = f"-({right})" if equation.primitive is lax.sub_p else right
        printer.emit(pair, "_generated.added_words", [left, signed_right])


def reprinted(function: Callable, operands, tree) -> tuple[Callable, str] | None:
    """`function` over operands of `operands`' shapes as its printed text computes it (`source`, `loaded`),
    returning its outputs in their structure `tree`: what a generated module of it would compute, where a
    platform's choice takes its default branch; and that text, the program it computes. None where it is not
    printable (`Unprintable`)."""
    closed = jax.make_jaxpr(function)(*operands)
    try:
        text = source(closed, "reprinted")[0]
    except Unprintable as unprintable:
        _log.debug("not reprinted: %s", str(unprintable))
        return None
    flat = loaded(text, "reprinted")
    return (lambda *values: jax.tree.unflatten(tree, list(flat(*values)))), text


def loaded_module(text: str, name: str) -> Mapping[str, object]:
    """Compile the rendered module once, so every case runs its actual dispatch entrypoint."""
    from dew.nn import activations, precision
    from dew.nn.derived import _generated

    namespace: dict[str, object] = {"Callable": Callable, "jax": jax, "jnp": jnp, "np": np, "lax": lax,
                                    "precision": precision, "activations": activations,
                                    "functools": functools, "_generated": _generated}
    exec(compile(text, f"<printed {name}>", "exec"), namespace)
    return namespace


def loaded(text: str, name: str) -> Callable:
    """The function a rendered program defines, over the imports a printed module reads."""
    function = loaded_module(text, name)[name]
    if not callable(function):
        raise TypeError(f"the printed text defines no function {name!r}")
    return function


def _value(value, dtype) -> str:
    """A literal's text: a scalar exactly (a float by its hex digits), an array by its bytes."""
    held = np.asarray(value, dtype=dtype)
    if held.ndim:
        return _bytes(held)
    named = f"jnp.dtype({np.dtype(dtype).name!r})"
    if np.dtype(dtype) == np.bool_:
        return f"np.array(np.{bool(held)}_, dtype={named})"
    if jnp.issubdtype(dtype, jnp.integer):
        return f"np.array({int(held)}, dtype={named})"
    if jnp.issubdtype(dtype, jnp.floating) and not np.isnan(held):
        return f"np.array({_float(float(held))}, dtype={named})"
    if jnp.issubdtype(dtype, jnp.floating):
        # A NaN by its bits, its payload kept.
        return _bytes(held)
    raise Unprintable(f"no literal form of a {np.dtype(dtype).name} value")


def _float(value: float) -> str:
    if math.isnan(value):
        return "float('nan')"
    if math.isinf(value):
        return f"float('{'-' if value < 0 else ''}inf')"
    return f"float.fromhex({value.hex()!r})"


def _bytes(held: np.ndarray) -> str:
    return (f"np.frombuffer(bytes.fromhex({held.tobytes().hex()!r}), dtype=jnp.dtype({held.dtype.name!r}))"
            f".reshape({tuple(held.shape)!r})")


def _constant(name: str, held: np.ndarray) -> list[str]:
    """A constant's lines: its bytes in chunks each line holds."""
    digits = held.tobytes().hex()
    chunk = WIDTH - 12
    parts = [f"        {digits[start:start + chunk]!r}" for start in range(0, len(digits), chunk)]
    return [f"    {name} = np.frombuffer(bytes.fromhex(", *(parts or ["        ''"]),
            f"    ), dtype=jnp.dtype({held.dtype.name!r})).reshape({tuple(held.shape)!r})"]


def _param(value) -> str:
    """A parameter's literal text, refused where it has none JAX reads back as it is."""
    if value is None or isinstance(value, bool | int | str):
        return repr(value)
    if isinstance(value, float):
        return _float(value)
    if isinstance(value, tuple | list):
        inner = ", ".join(_param(entry) for entry in value)
        return f"({inner}{',' if len(value) == 1 else ''})"
    if isinstance(value, np.dtype) or (isinstance(value, type) and issubclass(value, np.generic)):
        return f"jnp.dtype({np.dtype(value).name!r})"
    if isinstance(value, enum.Enum) and getattr(lax, type(value).__name__, None) is type(value):
        return f"lax.{type(value).__name__}.{value.name}"
    raise Unprintable(f"no literal form of a {type(value).__name__} parameter")


def wrapped(head: str, arguments: list[str], tail: str) -> list[str]:
    """A call's (or a literal's) lines within `WIDTH`: on one where it fits, else its arguments packed onto
    lines after its head, each at eight spaces' indent, the generated code's deepest."""
    whole = head + ", ".join(arguments) + tail
    if len(whole) <= WIDTH:
        return [whole]
    lines, current = [head], "        "
    for number, argument in enumerate(arguments):
        piece = argument + (", " if number < len(arguments) - 1 else tail)
        if current.strip() and len(current) + len(piece.rstrip()) > WIDTH:
            lines.append(current.rstrip())
            current = "        "
        current += piece
    lines.append(current.rstrip())
    return lines
