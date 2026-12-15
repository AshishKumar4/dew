"""Zero-egglog Python seam for Rime's native Rust algebra engine (`rime-algebra`).

Provides:
- Hash-consed immutable DAG nodes (`Term`, `Token`, `Affine`, `Chunk`) with O(1) identity
  equality and hashing and zero diamond blowup.
- Iterative O(V+E) postorder egglog s-expression emission (`ProgramBuilder`) sharing every
  subterm once via `(let ...)`.
- Iterative O(V+E) postorder decoder (`decode_arena`) turning Rust `ExtractedTermArena`
  payloads back into hash-consed nodes.
- Region pricing payload packing (`build_region_price_payload`) for `rime-algebra`'s native
  cost model, branch-and-bound extractor, and sparse CSR ILP export.
"""

from __future__ import annotations

import json
import math
import struct
import threading
import weakref
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import ClassVar, Protocol, Self

import jax
import numpy as np

from dew._rime import op_work as _rime_op_work

type ScalarArg = int | float | str | tuple[int, ...] | tuple[AlgebraNode, ...]
type NodeArg = AlgebraNode | ScalarArg

_INTERN_LOCK = threading.Lock()
_INTERN: weakref.WeakValueDictionary[tuple[object, ...], AlgebraNode] = weakref.WeakValueDictionary()


def _arg_key(arg: object) -> object:
    if isinstance(arg, AlgebraNode):
        return arg
    if isinstance(arg, float):
        return (float, struct.pack(">d", arg))
    if isinstance(arg, tuple):
        return tuple(_arg_key(x) for x in arg)
    return (type(arg), arg)


def _format_float(value: float) -> str:
    if not math.isfinite(value):
        raise ValueError(f"non-finite float literal cannot enter egglog: {value!r}")
    text = repr(float(value))
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def _quote_str(value: str) -> str:
    return json.dumps(value)


def _format_i64_vec(items: Sequence[int]) -> str:
    if not items:
        return "(vec-empty)"
    return "(vec-of " + " ".join(str(int(x)) for x in items) + ")"


class AlgebraNode:
    """Hash-consed immutable DAG node for `Term`, `Token`, `Affine`, and `Chunk`.

    Structurally equal nodes share one Python object via `_INTERN`, so equality is `is` and
    hashing is an O(1) cached integer read without recursive traversal.
    """

    __slots__ = ("_hash", "__weakref__", "args", "op")

    op: str
    args: tuple[object, ...]
    _hash: int

    _CONSTRUCTOR_OPS: ClassVar[dict[str, str]] = {}

    def __new__(cls, op: str, args: tuple[object, ...]) -> Self:
        cache_key = (cls, op, tuple(_arg_key(a) for a in args))
        with _INTERN_LOCK:
            existing = _INTERN.get(cache_key)
            if isinstance(existing, cls):
                return existing
            obj = object.__new__(cls)
            object.__setattr__(obj, "op", op)
            object.__setattr__(obj, "args", args)
            object.__setattr__(obj, "_hash", hash(cache_key))
            _INTERN[cache_key] = obj
            return obj

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return self is other

    def __repr__(self) -> str:
        if not self.args:
            return f"({self.op})"
        parts = []
        for a in self.args:
            if isinstance(a, AlgebraNode):
                parts.append(f"<{a.op}>")
            else:
                parts.append(repr(a))
        return f"({self.op} {' '.join(parts)})"


def _term_arg(value: object) -> Term:
    if not isinstance(value, Term):
        raise TypeError(f"expected Term argument, got {type(value).__name__}")
    return value


def _int_arg(value: int | PatternVar) -> int | PatternVar:
    if isinstance(value, PatternVar):
        return value
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"expected int argument, got {type(value).__name__}")
    return int(value)


def _str_arg(value: str | PatternVar) -> str | PatternVar:
    if isinstance(value, PatternVar):
        return value
    if not isinstance(value, str):
        raise TypeError(f"expected str argument, got {type(value).__name__}")
    return value


def _axes_arg(axes: Sequence[int] | PatternVar) -> tuple[int, ...] | PatternVar:
    if isinstance(axes, PatternVar):
        return axes
    if isinstance(axes, (str, bytes)) or not isinstance(axes, Sequence):
        raise TypeError(f"expected int sequence for axes, got {type(axes).__name__}")
    out: list[int] = []
    for axis in axes:
        if isinstance(axis, bool) or not isinstance(axis, int):
            raise TypeError(f"expected int axis, got {type(axis).__name__}")
        out.append(int(axis))
    return tuple(out)


class Term(AlgebraNode):
    """Native DAG representation of Dew's `Term` sort (replaces `egglog.Expr` `Term`)."""

    __slots__ = ()

    @classmethod
    def leaf(cls, index: int | PatternVar) -> Term:
        return cls("TermLeaf", (_int_arg(index),))

    @classmethod
    def literal(cls, index: int | PatternVar) -> Term:
        return cls("TermLiteral", (_int_arg(index),))

    @classmethod
    def bundle(cls, roots: Iterable[Term] | PatternVar) -> Term:
        if isinstance(roots, PatternVar):
            return cls("TermBundle", (roots,))
        return cls("TermBundle", (tuple(_term_arg(r) for r in roots),))

    def binary(self, name: str | PatternVar, other: Term, params: int | PatternVar) -> Term:
        return Term("TermBinary", (_term_arg(self), _str_arg(name), _term_arg(other), _int_arg(params)))

    def compare(self, name: str | PatternVar, other: Term, params: int | PatternVar) -> Term:
        return Term("TermCompare", (_term_arg(self), _str_arg(name), _term_arg(other), _int_arg(params)))

    def unary(self, name: str | PatternVar, params: int | PatternVar) -> Term:
        return Term("TermUnary", (_term_arg(self), _str_arg(name), _int_arg(params)))

    def select(self, false_val: Term, true_val: Term) -> Term:
        return Term("TermSelect", (_term_arg(self), _term_arg(false_val), _term_arg(true_val)))

    def clamp(self, operand: Term, upper: Term) -> Term:
        return Term("TermClamp", (_term_arg(self), _term_arg(operand), _term_arg(upper)))

    def convert(self, params: int | PatternVar) -> Term:
        return Term("TermConvert", (_term_arg(self), _int_arg(params)))

    def shaped(self, name: str | PatternVar, params: int | PatternVar) -> Term:
        return Term("TermShaped", (_term_arg(self), _str_arg(name), _int_arg(params)))

    def reduce(
        self, monoid: str | PatternVar, axes: Sequence[int] | PatternVar, params: int | PatternVar
    ) -> Term:
        return Term("TermReduce", (_term_arg(self), _str_arg(monoid), _axes_arg(axes), _int_arg(params)))

    def dot(self, other: Term, params: int | PatternVar) -> Term:
        return Term("TermDot", (_term_arg(self), _term_arg(other), _int_arg(params)))

    @classmethod
    def state(cls, index: int | PatternVar, side: int | PatternVar) -> Term:
        return cls("TermState", (_int_arg(index), _int_arg(side)))

    def held(self, side: int | PatternVar) -> Term:
        return Term("TermHeld", (_term_arg(self), _int_arg(side)))

    def stepped(self) -> Term:
        return Term("TermStepped", (_term_arg(self),))

    def merged(self) -> Term:
        return Term("TermMerged", (_term_arg(self),))

    def finished(self) -> Term:
        return Term("TermFinished", (_term_arg(self),))


class PatternVar(Term):
    """Typed pattern variable for runtime-declared algebraic rules (`var("x", Term)`)."""

    __slots__ = ()

    def __new__(cls, name: str, sort: object = Term) -> Self:
        return super().__new__(cls, "$var", (str(name), sort))

    @property
    def name(self) -> str:
        return str(self.args[0])


def var(name: str, sort: object = Term) -> PatternVar:
    """Declares a pattern variable for a runtime-registered algebraic rule."""
    return PatternVar(name, sort)


def vars_(names: str, sort: object = Term) -> tuple[PatternVar, ...]:
    """Declares space-separated pattern variables for a runtime-registered algebraic rule."""
    return tuple(PatternVar(part, sort) for part in names.split())


Term._CONSTRUCTOR_OPS = {
    "leaf": "TermLeaf",
    "literal": "TermLiteral",
    "bundle": "TermBundle",
    "binary": "TermBinary",
    "compare": "TermCompare",
    "unary": "TermUnary",
    "select": "TermSelect",
    "clamp": "TermClamp",
    "convert": "TermConvert",
    "shaped": "TermShaped",
    "reduce": "TermReduce",
    "dot": "TermDot",
    "state": "TermState",
    "held": "TermHeld",
    "stepped": "TermStepped",
    "merged": "TermMerged",
    "finished": "TermFinished",
}


class Token(AlgebraNode):
    """Native DAG representation of `linear_scan.Token`."""

    __slots__ = ()

    @classmethod
    def state(cls) -> Token:
        return cls("TokenState", ())

    @classmethod
    def second(cls) -> Token:
        return cls("TokenSecond", ())

    @classmethod
    def pair(cls, first: Token, second: Token) -> Token:
        return cls("TokenPair", (first, second))

    @classmethod
    def value(cls, index: int) -> Token:
        return cls("TokenValue", (int(index),))

    @classmethod
    def literal(cls, value: float) -> Token:
        return cls("TokenLiteral", (float(value),))

    @classmethod
    def zero(cls) -> Token:
        return cls("TokenZero", ())

    @classmethod
    def scalar(cls, value: Token) -> Token:
        return cls("TokenScalar", (value,))

    @classmethod
    def column(cls, vector: Token) -> Token:
        return cls("TokenColumn", (vector,))

    @classmethod
    def row(cls, vector: Token) -> Token:
        return cls("TokenRow", (vector,))

    def times(self, other: Token) -> Token:
        return Token("TokenTimes", (self, other))

    def plus(self, other: Token) -> Token:
        return Token("TokenPlus", (self, other))

    @classmethod
    def read(cls, vector: Token, matrix: Token) -> Token:
        return cls("TokenRead", (vector, matrix))

    @classmethod
    def applied(cls, matrix: Token, vector: Token) -> Token:
        return cls("TokenApplied", (matrix, vector))

    @classmethod
    def exp(cls, value: Token) -> Token:
        return cls("TokenExp", (value,))

    @classmethod
    def exp2(cls, value: Token) -> Token:
        return cls("TokenExp2", (value,))


Token._CONSTRUCTOR_OPS = {
    "state": "TokenState",
    "second": "TokenSecond",
    "pair": "TokenPair",
    "value": "TokenValue",
    "literal": "TokenLiteral",
    "zero": "TokenZero",
    "scalar": "TokenScalar",
    "column": "TokenColumn",
    "row": "TokenRow",
    "times": "TokenTimes",
    "plus": "TokenPlus",
    "read": "TokenRead",
    "applied": "TokenApplied",
    "exp": "TokenExp",
    "exp2": "TokenExp2",
}


class Affine(AlgebraNode):
    """Native DAG representation of `linear_scan.Affine`."""

    __slots__ = ()

    @classmethod
    def decayed(cls, base2: int, per_key: int, exponent: Token, left: Token, right: Token) -> Affine:
        return cls("AffineDecayed", (int(base2), int(per_key), exponent, left, right))

    @classmethod
    def decayed_across(
        cls, base2: int, per_key: int, exponent: Token, across: Token, left: Token, right: Token
    ) -> Affine:
        return cls("AffineDecayedAcross", (int(base2), int(per_key), exponent, across, left, right))

    @classmethod
    def corrected(
        cls, base2: int, per_key: int, exponent: Token, left: Token, right: Token, correction: Token
    ) -> Affine:
        return cls("AffineCorrected", (int(base2), int(per_key), exponent, left, right, correction))

    @classmethod
    def erased_before(
        cls,
        base2: int,
        per_key: int,
        exponent: Token,
        erase: Token,
        correction: Token,
        left: Token,
        right: Token,
    ) -> Affine:
        return cls(
            "AffineErasedBefore",
            (int(base2), int(per_key), exponent, erase, correction, left, right),
        )

    @classmethod
    def corrected_before(
        cls, base2: int, per_key: int, exponent: Token, left: Token, right: Token, correction: Token
    ) -> Affine:
        return cls("AffineCorrectedBefore", (int(base2), int(per_key), exponent, left, right, correction))

    @classmethod
    def coupled(
        cls,
        base2: int,
        first: Token,
        lam: Token,
        second: Token,
        left: Token,
        right: Token,
        correction: Token,
    ) -> Affine:
        return cls("AffineCoupled", (int(base2), first, lam, second, left, right, correction))

    @classmethod
    def readout(cls, reader: Token, free: Token) -> Affine:
        return cls("AffineReadout", (reader, free))

    @classmethod
    def applied(cls, reader: Token, free: Token) -> Affine:
        return cls("AffineApplied", (reader, free))


Affine._CONSTRUCTOR_OPS = {
    "decayed": "AffineDecayed",
    "decayed_across": "AffineDecayedAcross",
    "corrected": "AffineCorrected",
    "erased_before": "AffineErasedBefore",
    "corrected_before": "AffineCorrectedBefore",
    "coupled": "AffineCoupled",
    "readout": "AffineReadout",
    "applied": "AffineApplied",
}


class Chunk(AlgebraNode):
    """Native DAG representation of `linear_scan.Chunk`."""

    __slots__ = ()

    @classmethod
    def token(cls, name: str) -> Chunk:
        return cls("ChunkToken", (str(name),))

    @classmethod
    def entering(cls) -> Chunk:
        return cls("ChunkEntering", ())

    @classmethod
    def prefix(cls) -> Chunk:
        return cls("ChunkPrefix", ())

    @classmethod
    def decay(cls, part: str, prefix: Chunk) -> Chunk:
        return cls("ChunkDecay", (str(part), prefix))

    @classmethod
    def across_prefix(cls) -> Chunk:
        return cls("ChunkAcrossPrefix", ())

    @classmethod
    def across(cls, part: str, prefix: Chunk) -> Chunk:
        return cls("ChunkAcross", (str(part), prefix))

    @classmethod
    def loop(cls, values: Chunk) -> Chunk:
        return cls("ChunkLoop", (values,))

    @classmethod
    def plain(cls, values: Chunk) -> Chunk:
        return cls("ChunkPlain", (values,))

    @classmethod
    def pair(cls, outputs: Chunk, state: Chunk) -> Chunk:
        return cls("ChunkPair", (outputs, state))

    def outputs(self) -> Chunk:
        return Chunk("ChunkOutputs", (self,))

    def state(self) -> Chunk:
        return Chunk("ChunkState", (self,))

    @classmethod
    def gram(cls, left: Chunk, right: Chunk, apart: int, between: Chunk) -> Chunk:
        return cls("ChunkGram", (left, right, int(apart), between))

    def rows(self, scale: Chunk) -> Chunk:
        return Chunk("ChunkRows", (self, scale))

    def times(self, other: Chunk) -> Chunk:
        return Chunk("ChunkTimes", (self, other))

    def matmul(self, other: Chunk) -> Chunk:
        return Chunk("ChunkMatmul", (self, other))

    def plus(self, other: Chunk) -> Chunk:
        return Chunk("ChunkPlus", (self, other))

    def minus(self, other: Chunk) -> Chunk:
        return Chunk("ChunkMinus", (self, other))

    @classmethod
    def spread(cls, readers: Chunk, values: Chunk, keys: Chunk, between: Chunk) -> Chunk:
        return cls("ChunkSpread", (readers, values, keys, between))

    @classmethod
    def weighed(cls, scores: Chunk, values: Chunk, between: Chunk) -> Chunk:
        return cls("ChunkWeighed", (scores, values, between))

    @classmethod
    def columns(cls, state: Chunk, whole: Chunk) -> Chunk:
        return cls("ChunkColumns", (state, whole))

    @classmethod
    def applied(cls, state: Chunk, readers: Chunk) -> Chunk:
        return cls("ChunkApplied", (state, readers))

    @classmethod
    def decayed(cls, state: Chunk, whole: Chunk) -> Chunk:
        return cls("ChunkDecayed", (state, whole))

    @classmethod
    def written(cls, keys: Chunk, values: Chunk, to_last: Chunk) -> Chunk:
        return cls("ChunkWritten", (keys, values, to_last))

    @classmethod
    def solve(cls, lower: Chunk, given: Chunk) -> Chunk:
        return cls("ChunkSolve", (lower, given))

    @classmethod
    def doubled(cls, lower: Chunk) -> Chunk:
        return cls("ChunkDoubled", (lower,))

    @classmethod
    def substituted(cls, lower: Chunk, given: Chunk) -> Chunk:
        return cls("ChunkSubstituted", (lower, given))


Chunk._CONSTRUCTOR_OPS = {
    "token": "ChunkToken",
    "entering": "ChunkEntering",
    "prefix": "ChunkPrefix",
    "decay": "ChunkDecay",
    "across_prefix": "ChunkAcrossPrefix",
    "across": "ChunkAcross",
    "loop": "ChunkLoop",
    "plain": "ChunkPlain",
    "pair": "ChunkPair",
    "outputs": "ChunkOutputs",
    "state": "ChunkState",
    "gram": "ChunkGram",
    "rows": "ChunkRows",
    "times": "ChunkTimes",
    "matmul": "ChunkMatmul",
    "plus": "ChunkPlus",
    "minus": "ChunkMinus",
    "spread": "ChunkSpread",
    "weighed": "ChunkWeighed",
    "columns": "ChunkColumns",
    "applied": "ChunkApplied",
    "decayed": "ChunkDecayed",
    "written": "ChunkWritten",
    "solve": "ChunkSolve",
    "doubled": "ChunkDoubled",
    "substituted": "ChunkSubstituted",
}

_OP_TO_CLS: dict[str, type[AlgebraNode]] = {}
for _cls in (Term, Token, Affine, Chunk):
    for _op in _cls._CONSTRUCTOR_OPS.values():
        _OP_TO_CLS[_op] = _cls


def ref_of(constructor: Callable[..., object] | str) -> str:
    """Canonical constructor op tag matching `terms.ref` without egglog."""
    if isinstance(constructor, str):
        return constructor
    owner = getattr(constructor, "__self__", None)
    name = getattr(constructor, "__name__", "")
    if isinstance(owner, type) and issubclass(owner, AlgebraNode):
        op = owner._CONSTRUCTOR_OPS.get(name)
        if op is not None:
            return op
    qualname = getattr(constructor, "__qualname__", "")
    for cls in (Term, Token, Affine, Chunk):
        if qualname.startswith(f"{cls.__name__}."):
            op = cls._CONSTRUCTOR_OPS.get(name)
            if op is not None:
                return op
    raise KeyError(f"unknown algebra constructor {constructor!r}")


def args_of(
    node: AlgebraNode, constructor: Callable[..., object] | str | frozenset[str]
) -> tuple[object, ...] | None:
    """Returns `node.args` if `node.op` matches `constructor` (or set of op tags), else None."""
    if isinstance(constructor, frozenset):
        return node.args if node.op in constructor else None
    target = constructor if isinstance(constructor, str) else ref_of(constructor)
    return node.args if node.op == target else None


def iter_subterms(roots: Sequence[AlgebraNode]) -> list[AlgebraNode]:
    """Iterative O(V+E) postorder walk over all unique `AlgebraNode`s reachable from `roots`."""
    visited: set[AlgebraNode] = set()
    order: list[AlgebraNode] = []
    stack: list[tuple[AlgebraNode, bool]] = [(r, False) for r in reversed(roots)]
    while stack:
        node, ready = stack.pop()
        if node in visited:
            continue
        if ready:
            visited.add(node)
            order.append(node)
            continue
        stack.append((node, True))
        for arg in reversed(node.args):
            if isinstance(arg, AlgebraNode):
                if arg not in visited:
                    stack.append((arg, False))
            elif isinstance(arg, tuple):
                for item in reversed(arg):
                    if isinstance(item, AlgebraNode) and item not in visited:
                        stack.append((item, False))
    return order


class ProgramBuilder:
    """Iterative O(V+E) postorder egglog s-expression emitter with shared `(let ...)` handles."""

    def __init__(self, prefix: str = "t") -> None:
        self._prefix = prefix
        self._handles: dict[AlgebraNode, str] = {}
        self._lines: list[str] = []

    def bind(self, node: AlgebraNode) -> str:
        """Emits postorder `(let ...)` definitions for `node` and returns its handle."""
        if node in self._handles:
            return self._handles[node]
        stack: list[tuple[AlgebraNode, bool]] = [(node, False)]
        while stack:
            cur, ready = stack.pop()
            if cur in self._handles:
                continue
            if not ready:
                stack.append((cur, True))
                for arg in reversed(cur.args):
                    if isinstance(arg, AlgebraNode):
                        if arg not in self._handles:
                            stack.append((arg, False))
                    elif isinstance(arg, tuple):
                        for item in reversed(arg):
                            if isinstance(item, AlgebraNode) and item not in self._handles:
                                stack.append((item, False))
                continue
            rendered_args = [self._render_arg(arg) for arg in cur.args]
            expr = f"({cur.op})" if not rendered_args else f"({cur.op} {' '.join(rendered_args)})"
            handle = f"{self._prefix}{len(self._handles)}"
            self._handles[cur] = handle
            self._lines.append(f"(let {handle} {expr})")
        return self._handles[node]

    def _render_arg(self, arg: object) -> str:
        if isinstance(arg, AlgebraNode):
            return self._handles[arg]
        if isinstance(arg, bool):
            return "1" if arg else "0"
        if isinstance(arg, int):
            return str(arg)
        if isinstance(arg, float):
            return _format_float(arg)
        if isinstance(arg, str):
            return _quote_str(arg)
        if isinstance(arg, tuple):
            if not arg:
                return "(vec-empty)"
            return "(vec-of " + " ".join(self._render_arg(item) for item in arg) + ")"
        raise TypeError(f"unsupported egglog argument {arg!r} of type {type(arg).__name__}")

    def emit_raw(self, line: str) -> None:
        self._lines.append(line)

    def emit_relation(self, name: str, *args: object) -> None:
        rendered = [self._render_fact_arg(a) for a in args]
        self._lines.append(f"({name} {' '.join(rendered)})" if rendered else f"({name})")

    def emit_set(self, func: str, args: Sequence[object], rhs: object) -> None:
        rendered = [self._render_fact_arg(a) for a in args]
        lhs = f"({func} {' '.join(rendered)})" if rendered else f"({func})"
        self._lines.append(f"(set {lhs} {self._render_fact_arg(rhs)})")

    def emit_union(self, lhs: object, rhs: object) -> None:
        self._lines.append(f"(union {self._render_fact_arg(lhs)} {self._render_fact_arg(rhs)})")

    def emit_root(self, root_func: str, name: str, target: AlgebraNode | str) -> None:
        rhs = self.bind(target) if isinstance(target, AlgebraNode) else target
        self._lines.append(f"(set ({root_func} {_quote_str(name)}) {rhs})")

    def _render_fact_arg(self, arg: object) -> str:
        if isinstance(arg, AlgebraNode):
            return self.bind(arg)
        if isinstance(arg, RawSExpr):
            return arg.text
        if isinstance(arg, tuple):
            if not arg:
                return "(vec-empty)"
            return "(vec-of " + " ".join(self._render_fact_arg(item) for item in arg) + ")"
        return self._render_arg(arg)

    def handle_of(self, node: AlgebraNode) -> str | None:
        return self._handles.get(node)

    def take_program(self) -> str:
        text = "\n".join(self._lines)
        self._lines.clear()
        return text

    def build(self) -> str:
        return "\n".join(self._lines)


class RawSExpr:
    """Explicit wrapper for pre-formatted egglog s-expressions passed to `ProgramBuilder`."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text


def shape_sexpr(extent: Sequence[int]) -> RawSExpr:
    return RawSExpr(_format_i64_vec(extent))


def _decode_node(op: str, children: tuple[object, ...]) -> object:
    """Decodes one arena/MILP node `(op, children)` into a hash-consed `AlgebraNode`, tuple, or atom."""
    if op == "vec-empty":
        return ()
    if op == "vec-of":
        return children
    if op in _OP_TO_CLS:
        return _OP_TO_CLS[op](op, children)
    if not children:
        return _parse_atom(op)
    raise ValueError(f"unknown extracted algebra constructor {op!r} with {len(children)} children")


def decode_arena(arena: Mapping[str, object]) -> object:
    """Iterative O(V+E) postorder decoder turning a Rust `ExtractedTermArena` dict into a node."""
    raw_nodes = arena["nodes"]
    root_idx = arena["root"]
    if not isinstance(raw_nodes, list) or not isinstance(root_idx, int):
        raise TypeError("malformed ExtractedTermArena payload")
    decoded: list[object] = [None] * len(raw_nodes)
    for idx, entry in enumerate(raw_nodes):
        op, child_ids = entry
        if not isinstance(op, str):
            raise TypeError(f"malformed arena op {op!r}")
        decoded[idx] = _decode_node(op, tuple(decoded[child] for child in child_ids))
    return decoded[root_idx]


def _parse_atom(op: str) -> int | float | str:
    if len(op) >= 2 and op[0] == '"' and op[-1] == '"':
        parsed = json.loads(op)
        if not isinstance(parsed, str):
            raise ValueError(f"expected string literal, got {op!r}")
        return parsed
    try:
        return int(op)
    except ValueError:
        pass
    try:
        return float(op)
    except ValueError as err:
        raise ValueError(f"cannot decode arena atom {op!r}") from err


class _PriceableRegion(Protocol):
    extents: Mapping[Term, Sequence[int]]
    dtypes: Mapping[Term, object]
    made_by: Mapping[int, object]
    leaves: int
    products: Mapping[int, object]
    params: Sequence[tuple[object, Mapping[str, object]]]


def build_region_price_payload(
    region: _PriceableRegion,
    target: object,
    *,
    entrywise_fn: Callable[[object], bool],
    operation_work_fn: Callable[..., object],
) -> tuple[dict[int, dict[str, object]], list[dict[str, object]]]:
    """Serializes `region`'s leaf and parameter pricing tables once for `rime-algebra`."""
    leaves: dict[int, dict[str, object]] = {}
    extents = region.extents
    dtypes = region.dtypes
    made_by = region.made_by
    leaf_count = int(region.leaves)
    for idx in range(leaf_count):
        leaf_term = Term.leaf(idx)
        extent = extents.get(leaf_term)
        if extent is None:
            continue
        dtype = dtypes[leaf_term]
        outside_work = None
        outside = made_by.get(idx)
        if outside is not None and entrywise_fn(outside.equation.primitive):
            eq = outside.equation
            outside_work = operation_work_fn(
                eq.primitive,
                [atom.aval for atom in eq.invars],
                [var.aval for var in eq.outvars],
                eq.params,
                target,
            )
        leaves[idx] = {
            "shape": [int(d) for d in extent],
            "dtype": np.dtype(dtype).name,
            "outside_work": outside_work,
        }

    params_out: list[dict[str, object]] = []
    products = region.products
    for idx, (primitive, params) in enumerate(region.params):
        entry: dict[str, object] = {
            "prim_name": primitive.name,
            "reduce_axes": [int(a) for a in params["axes"]] if "axes" in params else [],
            "convert_new_dtype": (
                np.dtype(params["new_dtype"]).name if "new_dtype" in params else None
            ),
            "reduce_precision_bits": (
                (int(params["exponent_bits"]), int(params["mantissa_bits"]))
                if "exponent_bits" in params and "mantissa_bits" in params
                else None
            ),
            "int_pow_exponent": (
                int(params["y"]) if primitive is jax.lax.integer_pow_p and "y" in params else None
            ),
            "product": None,
        }
        if primitive is jax.lax.dot_general_p and idx in products:
            prod = products[idx]
            (lhs_c, rhs_c), (lhs_b, rhs_b) = params["dimension_numbers"]
            precision = params.get("precision")
            dot_arith, dot_tpu_preset, prec_names, asks_default = _rime_op_work._dot_mode_inputs(
                precision, prod.operands[0], prod.operands[1]
            )
            entry["product"] = {
                "lhs_contracted": [int(a) for a in lhs_c],
                "rhs_contracted": [int(a) for a in rhs_c],
                "lhs_batch": [int(a) for a in lhs_b],
                "rhs_batch": [int(a) for a in rhs_b],
                "lhs_dtype": np.dtype(prod.operands[0]).name,
                "rhs_dtype": np.dtype(prod.operands[1]).name,
                "made_dtype": np.dtype(prod.made).name,
                "dot_arith": dot_arith,
                "dot_tpu_preset": dot_tpu_preset,
                "precision_names": prec_names,
                "asks_default": asks_default,
            }
        params_out.append(entry)
    return leaves, params_out


def _format_pattern(expr: object) -> str:
    if isinstance(expr, PatternVar):
        return f"__v_{expr.name}"
    if isinstance(expr, AlgebraNode):
        if not expr.args:
            return f"({expr.op})"
        return f"({expr.op} {' '.join(_format_pattern(arg) for arg in expr.args)})"
    if isinstance(expr, FactCall):
        if not expr.args:
            return f"({expr.name})"
        return f"({expr.name} {' '.join(_format_pattern(arg) for arg in expr.args)})"
    if isinstance(expr, bool):
        return "1" if expr else "0"
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, float):
        return _format_float(expr)
    if isinstance(expr, str):
        return _quote_str(expr)
    if isinstance(expr, tuple):
        if not expr:
            return "(vec-empty)"
        return "(vec-of " + " ".join(_format_pattern(item) for item in expr) + ")"
    raise TypeError(f"unsupported pattern expression {expr!r}")


class FactCall:
    """Symbolic call to an e-graph fact/relation function in a runtime rule."""

    __slots__ = ("args", "name")

    def __init__(self, name: str, args: tuple[object, ...]) -> None:
        self.name = name
        self.args = args


class EqFact:
    """Equality predicate `(= lhs rhs)` in a runtime rule."""

    __slots__ = ("left", "right")

    def __init__(self, left: object, right: object) -> None:
        self.left = left
        self.right = right

    def to_egglog(self) -> str:
        return f"(= {_format_pattern(self.left)} {_format_pattern(self.right)})"


class _EqBuilder:
    __slots__ = ("_left",)

    def __init__(self, left: object) -> None:
        self._left = left

    def to(self, right: object) -> EqFact:
        return EqFact(self._left, right)


def eq(left: object) -> _EqBuilder:
    return _EqBuilder(left)


class UnionAction:
    """Union action `(union lhs rhs)` in a runtime rule."""

    __slots__ = ("left", "right")

    def __init__(self, left: object, right: object) -> None:
        self.left = left
        self.right = right

    def to_egglog(self) -> str:
        return f"(union {_format_pattern(self.left)} {_format_pattern(self.right)})"


class _UnionBuilder:
    __slots__ = ("_left",)

    def __init__(self, left: object) -> None:
        self._left = left

    def with_(self, right: object) -> UnionAction:
        return UnionAction(self._left, right)


def union(left: object) -> _UnionBuilder:
    return _UnionBuilder(left)


class SetAction:
    """Set action `(set lhs rhs)` in a runtime rule."""

    __slots__ = ("left", "right")

    def __init__(self, left: object, right: object) -> None:
        self.left = left
        self.right = right

    def to_egglog(self) -> str:
        return f"(set {_format_pattern(self.left)} {_format_pattern(self.right)})"


class _SetBuilder:
    __slots__ = ("_left",)

    def __init__(self, left: object) -> None:
        self._left = left

    def to(self, right: object) -> SetAction:
        return SetAction(self._left, right)


def set_(left: object) -> _SetBuilder:
    return _SetBuilder(left)


class RuleSpec:
    """Zero-egglog runtime rule AST (`rewrite`, `birewrite`, or `rule`) for `rules.register`."""

    __slots__ = ("actions", "facts", "kind", "lhs", "rhs")

    def __init__(
        self,
        kind: str,
        *,
        lhs: object = None,
        rhs: object = None,
        facts: tuple[object, ...] = (),
        actions: tuple[object, ...] = (),
    ) -> None:
        self.kind = kind
        self.lhs = lhs
        self.rhs = rhs
        self.facts = facts
        self.actions = actions

    def left_side(self) -> object:
        if self.kind in ("rewrite", "birewrite"):
            return self.lhs
        rewritten = next((act.left for act in self.actions if isinstance(act, UnionAction)), None)
        if rewritten is None or (isinstance(rewritten, AlgebraNode) and not isinstance(rewritten, PatternVar)):
            return rewritten
        for fact in self.facts:
            if isinstance(fact, EqFact) and rewritten in (fact.left, fact.right):
                return fact.right if fact.left == rewritten else fact.left
        return None

    def to_egglog(self, ruleset_id: str) -> str:
        if self.kind in ("rewrite", "birewrite"):
            when = ""
            if self.facts:
                body = " ".join(
                    f.to_egglog() if isinstance(f, EqFact) else _format_pattern(f) for f in self.facts
                )
                when = f" :when ({body})"
            return (
                f"({self.kind} {_format_pattern(self.lhs)} {_format_pattern(self.rhs)}"
                f"{when} :ruleset {ruleset_id})"
            )
        body = " ".join(f.to_egglog() if isinstance(f, EqFact) else _format_pattern(f) for f in self.facts)
        head = " ".join(
            a.to_egglog() if isinstance(a, (UnionAction, SetAction)) else _format_pattern(a)
            for a in self.actions
        )
        return f"(rule ({body}) ({head}) :ruleset {ruleset_id})"


class _RewriteBuilder:
    __slots__ = ("_kind", "_lhs")

    def __init__(self, kind: str, lhs: object) -> None:
        self._kind = kind
        self._lhs = lhs

    def to(self, rhs: object, *facts: object) -> RuleSpec:
        return RuleSpec(self._kind, lhs=self._lhs, rhs=rhs, facts=facts)


def rewrite(lhs: object) -> _RewriteBuilder:
    return _RewriteBuilder("rewrite", lhs)


def birewrite(lhs: object) -> _RewriteBuilder:
    return _RewriteBuilder("birewrite", lhs)


class _RuleBuilder:
    __slots__ = ("_facts",)

    def __init__(self, facts: tuple[object, ...]) -> None:
        self._facts = facts

    def then(self, *actions: object) -> RuleSpec:
        return RuleSpec("rule", facts=self._facts, actions=actions)


def rule(*facts: object) -> _RuleBuilder:
    return _RuleBuilder(facts)
