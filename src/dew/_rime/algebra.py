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

import functools
import json
import math
import re
import struct
import threading
import types
import weakref
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import ClassVar, Protocol, Self, TypedDict

import jax
import numpy as np
from jax.extend import core as jcore

import _rime
from dew._rime import algebra_proofs as _rime_proofs, op_work as _rime_op_work
from dew._rime.facts import Work
from dew.nn.kernels.targets import GpuTarget

type ScalarArg = int | float | str | bool | tuple[int, ...] | tuple[AlgebraNode, ...]
type NodeArg = AlgebraNode | ScalarArg | type
type FactArg = NodeArg | RawSExpr | FactCall
type ArenaValue = AlgebraNode | int | float | str | tuple[ArenaValue, ...]
type SortClass = type[AlgebraNode] | type
type ConstructorRef = Callable[..., AlgebraNode] | str
type PatternExpr = AlgebraNode | FactCall | int | float | str | bool | tuple[PatternExpr, ...]
type RuleFactClause = EqFact | FactCall | AlgebraNode
type RuleActionClause = UnionAction | SetAction | FactCall | AlgebraNode

_INT_LITERAL_RE = re.compile(r"-?[0-9]+")


class ProductPricePayload(TypedDict):
    lhs_contracted: list[int]
    rhs_contracted: list[int]
    lhs_batch: list[int]
    rhs_batch: list[int]
    lhs_dtype: str
    rhs_dtype: str
    made_dtype: str
    dot_arith: tuple[bool, int, int, int] | None
    dot_tpu_preset: str | None
    precision_names: list[str]
    asks_default: bool


class LeafPricePayload(TypedDict):
    shape: list[int]
    dtype: str
    itemsize: int | None
    outside_work: Work | None


class ParamPricePayload(TypedDict):
    prim_name: str
    prim_kind: str | None
    prim_symbol: str | None
    reduce_axes: list[int]
    convert_new_dtype: str | None
    reduce_precision_bits: tuple[int, int] | None
    int_pow_exponent: int | None
    product: ProductPricePayload | None
    shaped_kind: str | None
    shaped_dims: list[int]
    shaped_axes: list[int]


class ArenaPayload(TypedDict):
    root: int
    nodes: list[tuple[str, list[int]]]


class CheckedDagPayload(TypedDict):
    root: int
    nodes: list[tuple[object, ...]]


@functools.cache
def _schema_ids() -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    raw = _rime.algebra_schema_ids()
    return dict(raw["ctors"]), dict(raw["funcs"]), dict(raw["rels"])


def func_id(name: str) -> int:
    """Returns the closed `FuncId` byte tag for `name` directly from `rime_algebra::schema`."""
    return _schema_ids()[1][name]


def rel_id(name: str) -> int:
    """Returns the closed `RelId` byte tag for `name` directly from `rime_algebra::schema`."""
    return _schema_ids()[2][name]


_INTERN_LOCK = threading.Lock()
_INTERN: weakref.WeakValueDictionary[tuple, AlgebraNode] = weakref.WeakValueDictionary()


def _arg_key(arg: NodeArg) -> tuple | AlgebraNode:
    if isinstance(arg, AlgebraNode):
        return arg
    if isinstance(arg, float):
        return (float, struct.pack(">d", arg))
    if isinstance(arg, tuple):
        return tuple(_arg_key(member) for member in arg)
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


def _format_i64_vec(values: Sequence[int]) -> str:
    if not values:
        return "(vec-empty)"
    return "(vec-of " + " ".join(str(int(entry)) for entry in values) + ")"


class AlgebraNode:
    """Hash-consed immutable DAG node for `Term`, `Token`, `Affine`, and `Chunk`.

    Structurally equal nodes share one Python object via `_INTERN`, so equality is `is` and
    hashing is an O(1) cached integer read without recursive traversal.
    """

    __slots__ = ("__weakref__", "_hash", "args", "op")

    op: str
    args: tuple[NodeArg, ...]
    _hash: int

    _CONSTRUCTOR_OPS: ClassVar[dict[str, str]] = {}

    def __new__(cls, op: str, args: tuple[NodeArg, ...]) -> Self:
        cache_key = (cls, op, tuple(_arg_key(arg) for arg in args))
        with _INTERN_LOCK:
            existing = _INTERN.get(cache_key)
            if isinstance(existing, cls):
                return existing
            made = object.__new__(cls)
            object.__setattr__(made, "op", op)
            object.__setattr__(made, "args", args)
            object.__setattr__(made, "_hash", hash(cache_key))
            _INTERN[cache_key] = made
            return made

    def __setattr__(self, name: str, value) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is immutable")

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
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


def _term_arg(value: Term) -> Term:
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

    def __new__(cls, name: str, sort: SortClass = Term) -> Self:
        return super().__new__(cls, "$var", (str(name), sort))

    @property
    def name(self) -> str:
        return str(self.args[0])

    @property
    def sort_name(self) -> str:
        sort = self.args[1]
        if sort is Term:
            return "Term"
        if sort is Token:
            return "Token"
        if sort is Affine:
            return "Affine"
        if sort is Chunk:
            return "Chunk"
        if sort is int:
            return "i64"
        if sort is float:
            return "f64"
        if sort is str:
            return "String"
        if sort is tuple:
            return "I64Vec"
        raise TypeError(f"unsupported pattern variable sort {sort!r}")


def var(name: str, sort: SortClass = Term) -> PatternVar:
    """Declares a pattern variable for a runtime-registered algebraic rule."""
    return PatternVar(name, sort)


def vars_(names: str, sort: SortClass = Term) -> tuple[PatternVar, ...]:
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


def ref_of(constructor: ConstructorRef) -> str:
    """Canonical constructor op tag matching `terms.ref` without egglog."""
    if isinstance(constructor, str):
        return constructor
    if isinstance(constructor, types.MethodType):
        owner = constructor.__self__
        if isinstance(owner, type) and issubclass(owner, AlgebraNode):
            op = owner._CONSTRUCTOR_OPS.get(constructor.__name__)
            if op is not None:
                return op
    if isinstance(constructor, types.FunctionType):
        qualname = constructor.__qualname__
        method_name = constructor.__name__
        for cls in (Term, Token, Affine, Chunk):
            if qualname.startswith(f"{cls.__name__}."):
                op = cls._CONSTRUCTOR_OPS.get(method_name)
                if op is not None:
                    return op
    raise KeyError(f"unknown algebra constructor {constructor!r}")


def args_of(
    node: AlgebraNode, constructor: ConstructorRef | frozenset[str]
) -> tuple[NodeArg, ...] | None:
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
                stack.extend(
                    (member, False)
                    for member in reversed(arg)
                    if isinstance(member, AlgebraNode) and member not in visited
                )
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
                        stack.extend(
                            (member, False)
                            for member in reversed(arg)
                            if isinstance(member, AlgebraNode) and member not in self._handles
                        )
                continue
            rendered_args = [self._render_arg(arg) for arg in cur.args]
            expr = f"({cur.op})" if not rendered_args else f"({cur.op} {' '.join(rendered_args)})"
            handle = f"{self._prefix}{len(self._handles)}"
            self._handles[cur] = handle
            self._lines.append(f"(let {handle} {expr})")
        return self._handles[node]

    def _render_arg(self, arg: FactArg) -> str:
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
            return "(vec-of " + " ".join(self._render_arg(member) for member in arg) + ")"
        raise TypeError(f"unsupported egglog argument {arg!r} of type {type(arg).__name__}")

    def emit_raw(self, line: str) -> None:
        self._lines.append(line)

    def emit_relation(self, name: str, *args: FactArg) -> None:
        rendered = [self._render_fact_arg(arg) for arg in args]
        self._lines.append(f"({name} {' '.join(rendered)})" if rendered else f"({name})")

    def emit_set(self, func: str, args: Sequence[FactArg], rhs: FactArg) -> None:
        rendered = [self._render_fact_arg(arg) for arg in args]
        lhs = f"({func} {' '.join(rendered)})" if rendered else f"({func})"
        self._lines.append(f"(set {lhs} {self._render_fact_arg(rhs)})")

    def emit_union(self, lhs: FactArg, rhs: FactArg) -> None:
        self._lines.append(f"(union {self._render_fact_arg(lhs)} {self._render_fact_arg(rhs)})")

    def emit_root(self, root_func: str, name: str, target: AlgebraNode | str) -> None:
        rhs = self.bind(target) if isinstance(target, AlgebraNode) else target
        self._lines.append(f"(set ({root_func} {_quote_str(name)}) {rhs})")

    def _render_fact_arg(self, arg: FactArg) -> str:
        if isinstance(arg, AlgebraNode):
            return self.bind(arg)
        if isinstance(arg, RawSExpr):
            return arg.text
        if isinstance(arg, tuple):
            if not arg:
                return "(vec-empty)"
            return "(vec-of " + " ".join(self._render_fact_arg(member) for member in arg) + ")"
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


class TypedJobBuilder:
    """Iterative O(V+E) postorder typed DAG & fact builder for Rime's native e-graph.

    Replaces `ProgramBuilder` s-expression formatting with dense integer node indices and closed
    schema `(CtorId, FuncId, RelId)` tags sourced directly from `_rime.algebra_schema_ids()`.
    Supports both one-shot batch calls (`build()`) and incremental multi-phase sessions
    (`take_delta()`).
    """

    def __init__(self) -> None:
        self._ctor_ids, self._func_ids, self._rel_ids = _schema_ids()
        self._nodes: list[tuple[object, ...]] = []
        self._seeds: list[tuple[object, ...]] = []
        self._roots: list[tuple[str, int]] = []
        self._next_id = 0
        self._node_ids: dict[AlgebraNode, int] = {}
        self._int_ids: dict[int, int] = {}
        self._float_ids: dict[bytes, int] = {}
        self._str_ids: dict[str, int] = {}
        self._ivec_ids: dict[tuple[int, ...], int] = {}
        self._tvec_ids: dict[tuple[int, ...], int] = {}

    def _emit_node(self, entry: tuple[object, ...]) -> int:
        idx = self._next_id
        self._next_id += 1
        self._nodes.append(entry)
        return idx

    def _bind_int(self, value: int) -> int:
        v = int(value)
        existing = self._int_ids.get(v)
        if existing is not None:
            return existing
        idx = self._emit_node((0, v))
        self._int_ids[v] = idx
        return idx

    def _bind_float(self, value: float) -> int:
        f = float(value)
        key = b"nan" if math.isnan(f) else struct.pack(">d", f)
        existing = self._float_ids.get(key)
        if existing is not None:
            return existing
        idx = self._emit_node((1, f))
        self._float_ids[key] = idx
        return idx

    def _bind_str(self, value: str) -> int:
        existing = self._str_ids.get(value)
        if existing is not None:
            return existing
        idx = self._emit_node((2, value))
        self._str_ids[value] = idx
        return idx

    def _bind_int_vec(self, values: Sequence[int]) -> int:
        key = tuple(int(v) for v in values)
        existing = self._ivec_ids.get(key)
        if existing is not None:
            return existing
        idx = self._emit_node((3, list(key)))
        self._ivec_ids[key] = idx
        return idx

    def _bind_term_vec(self, child_ids: Sequence[int]) -> int:
        key = tuple(child_ids)
        existing = self._tvec_ids.get(key)
        if existing is not None:
            return existing
        idx = self._emit_node((4, list(key)))
        self._tvec_ids[key] = idx
        return idx

    def bind(self, node: AlgebraNode) -> int:
        """Emits postorder typed node definitions for `node` and returns its dense node index."""
        existing = self._node_ids.get(node)
        if existing is not None:
            return existing
        stack: list[tuple[AlgebraNode, bool]] = [(node, False)]
        while stack:
            cur, ready = stack.pop()
            if cur in self._node_ids:
                continue
            if not ready:
                stack.append((cur, True))
                for arg in reversed(cur.args):
                    if isinstance(arg, AlgebraNode):
                        if arg not in self._node_ids:
                            stack.append((arg, False))
                    elif isinstance(arg, tuple):
                        stack.extend(
                            (member, False)
                            for member in reversed(arg)
                            if isinstance(member, AlgebraNode) and member not in self._node_ids
                        )
                continue
            if cur.op == "TermBundle":
                elems = cur.args[0]
                if not isinstance(elems, tuple):
                    raise TypeError(f"TermBundle expects tuple of Terms, got {elems!r}")
                tvec_id = self._bind_term_vec(
                    [self._node_ids[m] for m in elems if isinstance(m, AlgebraNode)]
                )
                child_ids = [tvec_id]
            else:
                child_ids = [self._bind_arg_already_traversed(arg) for arg in cur.args]
            ctor_id = self._ctor_ids[cur.op]
            self._node_ids[cur] = self._emit_node((5, ctor_id, child_ids))
        return self._node_ids[node]

    def _bind_arg_already_traversed(self, arg: NodeArg) -> int:
        if isinstance(arg, AlgebraNode):
            return self._node_ids[arg]
        if isinstance(arg, bool):
            return self._bind_int(1 if arg else 0)
        if isinstance(arg, int):
            return self._bind_int(arg)
        if isinstance(arg, float):
            return self._bind_float(arg)
        if isinstance(arg, str):
            return self._bind_str(arg)
        if isinstance(arg, tuple):
            if arg and isinstance(arg[0], AlgebraNode):
                return self._bind_term_vec(
                    [self._node_ids[m] for m in arg if isinstance(m, AlgebraNode)]
                )
            return self._bind_int_vec([int(m) for m in arg if isinstance(m, int)])
        raise TypeError(f"unsupported typed algebra argument {arg!r} of type {type(arg).__name__}")

    def bind_value(self, arg: NodeArg) -> int:
        """Binds any `AlgebraNode`, scalar, or `I64Vec`/`TermVec` tuple to its dense node index."""
        if isinstance(arg, AlgebraNode):
            return self.bind(arg)
        if isinstance(arg, bool):
            return self._bind_int(1 if arg else 0)
        if isinstance(arg, int):
            return self._bind_int(arg)
        if isinstance(arg, float):
            return self._bind_float(arg)
        if isinstance(arg, str):
            return self._bind_str(arg)
        if isinstance(arg, tuple):
            if arg and isinstance(arg[0], AlgebraNode):
                return self._bind_term_vec([self.bind(m) for m in arg if isinstance(m, AlgebraNode)])
            return self._bind_int_vec([int(m) for m in arg if isinstance(m, int)])
        raise TypeError(f"unsupported typed fact argument {arg!r} of type {type(arg).__name__}")

    def bind_form_of(self, token: Token) -> int:
        """Emits the search-only `(form_of token)` Affine root node for scan token recognition."""
        tok_id = self.bind(token)
        return self._emit_node((5, self._ctor_ids["form_of"], [tok_id]))

    def emit_relation(self, name: str, *args: NodeArg) -> None:
        self._seeds.append((1, self._rel_ids[name], [self.bind_value(a) for a in args]))

    def emit_set(self, func: str, args: Sequence[NodeArg], rhs: NodeArg) -> None:
        self._seeds.append(
            (0, self._func_ids[func], [self.bind_value(a) for a in args], self.bind_value(rhs))
        )

    def emit_union(self, lhs: AlgebraNode, rhs: AlgebraNode) -> None:
        self._seeds.append((2, self.bind(lhs), self.bind(rhs)))

    def emit_root(self, name: str, target: AlgebraNode | int) -> None:
        target_id = self.bind(target) if isinstance(target, AlgebraNode) else int(target)
        self._roots.append((name, target_id))

    def handle_of(self, node: AlgebraNode) -> int | None:
        return self._node_ids.get(node)

    def has_pending(self) -> bool:
        return bool(self._nodes or self._seeds or self._roots)

    def take_delta(self) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]], list[tuple[str, int]]]:
        """Takes pending `(nodes, seeds, roots)` for incremental `RimeNativeSession.ingest_delta`."""
        nodes = list(self._nodes)
        seeds = list(self._seeds)
        roots = list(self._roots)
        self._nodes.clear()
        self._seeds.clear()
        self._roots.clear()
        return nodes, seeds, roots

    def build(self) -> tuple[list[tuple[object, ...]], list[tuple[object, ...]], list[tuple[str, int]]]:
        """Returns `(nodes, seeds, roots)` for one-shot native e-graph submission."""
        return self._nodes, self._seeds, self._roots


def decode_checked_dag(payload: CheckedDagPayload | Mapping[str, object]) -> ArenaValue:
    """Iterative O(V+E) postorder decoder turning a validated Rust `CheckedDag` payload directly
    into a hash-consed `AlgebraNode`, tuple, or scalar with zero regex or JSON atom parsing."""
    raw_nodes = payload["nodes"]
    root_index = payload["root"]
    if not isinstance(raw_nodes, list) or not isinstance(root_index, int):
        raise TypeError("malformed CheckedDag payload")
    decoded: list[ArenaValue] = [0] * len(raw_nodes)
    for idx, entry in enumerate(raw_nodes):
        if not isinstance(entry, tuple) or not entry:
            raise TypeError(f"malformed CheckedDag entry at index {idx}: {entry!r}")
        tag = entry[0]
        if tag in (0, 1, 2):
            val = entry[1]
            if not isinstance(val, (int, float, str)):
                raise TypeError(f"malformed CheckedDag atom at index {idx}: {val!r}")
            decoded[idx] = val
        elif tag == 3:
            decoded[idx] = ()
        elif tag == 4:
            child_ids = entry[1]
            if not isinstance(child_ids, list):
                raise TypeError(f"malformed CheckedDag VecOf children at index {idx}: {child_ids!r}")
            decoded[idx] = tuple(decoded[int(c)] for c in child_ids)
        elif tag == 5:
            op = entry[1]
            child_ids = entry[2]
            if not isinstance(op, str) or not isinstance(child_ids, list):
                raise TypeError(f"malformed CheckedDag ctor at index {idx}: {entry!r}")
            decoded[idx] = _OP_TO_CLS[op](op, tuple(_as_node_arg(decoded[int(c)]) for c in child_ids))
        else:
            raise ValueError(f"unknown CheckedDag node tag {tag!r} at index {idx}")
    return decoded[root_index]


def _as_node_arg(value: ArenaValue) -> NodeArg:
    if isinstance(value, (AlgebraNode, int, float, str, bool)):
        return value
    if all(isinstance(child, AlgebraNode) for child in value):
        return tuple(child for child in value if isinstance(child, AlgebraNode))
    if all(isinstance(child, int) for child in value):
        return tuple(child for child in value if isinstance(child, int))
    raise TypeError(f"unsupported extracted arena tuple child {value!r}")


def _decode_node(op: str, children: tuple[ArenaValue, ...]) -> ArenaValue:
    """Decodes one arena node `(op, children)` into a hash-consed `AlgebraNode`, tuple, or atom."""
    if op == "vec-empty":
        return ()
    if op == "vec-of":
        return children
    if op in _OP_TO_CLS:
        return _OP_TO_CLS[op](op, tuple(_as_node_arg(child) for child in children))
    if not children:
        return _parse_atom(op)
    raise ValueError(f"unknown extracted algebra constructor {op!r} with {len(children)} children")


def decode_arena(arena: ArenaPayload | Mapping[str, object]) -> ArenaValue:
    """Iterative O(V+E) postorder decoder turning a Rust `ExtractedTermArena` dict into a node."""
    raw_nodes = arena["nodes"]
    root_index = arena["root"]
    if not isinstance(raw_nodes, list) or not isinstance(root_index, int):
        raise TypeError("malformed ExtractedTermArena payload")
    decoded: list[ArenaValue] = [0] * len(raw_nodes)
    for node_index, entry in enumerate(raw_nodes):
        op, child_ids = entry
        if not isinstance(op, str):
            raise TypeError(f"malformed arena op {op!r}")
        decoded[node_index] = _decode_node(op, tuple(decoded[child] for child in child_ids))
    return decoded[root_index]


def _parse_atom(op: str) -> int | float | str:
    if len(op) >= 2 and op[0] == '"' and op[-1] == '"':
        parsed = json.loads(op)
        if not isinstance(parsed, str):
            raise ValueError(f"expected string literal, got {op!r}")
        return parsed
    if _INT_LITERAL_RE.fullmatch(op):
        return int(op)
    try:
        return float(op)
    except ValueError as err:
        raise ValueError(f"cannot decode arena atom {op!r}") from err


class _OutsideEq(Protocol):
    @property
    def equation(self) -> jcore.JaxprEqn: ...


class _ProductMeta(Protocol):
    @property
    def operands(self) -> tuple[np.dtype | None, ...]: ...
    @property
    def made(self) -> np.dtype: ...


class _LanguageOp(Protocol):
    @property
    def kind(self) -> str: ...
    @property
    def symbol(self) -> str: ...
    @property
    def monoid(self) -> str | None: ...


class _PriceableRegion(Protocol):
    @property
    def extents(self) -> Mapping[Hashable, Sequence[int]]: ...
    @property
    def dtypes(self) -> Mapping[Hashable, _rime_proofs.ProofDType]: ...
    @property
    def leaves(self) -> int: ...
    @property
    def literals(self) -> Sequence[object]: ...
    @property
    def products(self) -> Mapping[int, _ProductMeta]: ...
    @property
    def params(self) -> Sequence[tuple[jcore.Primitive, Mapping[str, object]]]: ...


def _req_int(raw: object) -> int:
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    raise TypeError(f"expected integer parameter, got {type(raw).__name__}: {raw!r}")


def _req_int_list(raw: object) -> list[int]:
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return [_req_int(entry) for entry in raw]
    raise TypeError(f"expected integer sequence parameter, got {type(raw).__name__}: {raw!r}")


def _req_dim_numbers(raw: object) -> tuple[tuple[list[int], list[int]], tuple[list[int], list[int]]]:
    if isinstance(raw, tuple) and len(raw) == 2:
        contract, batch = raw
        if (
            isinstance(contract, tuple)
            and len(contract) == 2
            and isinstance(batch, tuple)
            and len(batch) == 2
        ):
            return (
                (_req_int_list(contract[0]), _req_int_list(contract[1])),
                (_req_int_list(batch[0]), _req_int_list(batch[1])),
            )
    raise TypeError(f"expected dot_general dimension_numbers, got {raw!r}")


def _as_proof_dtype(raw: object) -> _rime_proofs.ProofDType:
    if isinstance(raw, (str, np.dtype, type, jax.dtypes.extended)):
        return raw
    raise TypeError(f"expected dtype parameter, got {type(raw).__name__}: {raw!r}")


def _as_precision_like(raw: object) -> jax.lax.PrecisionLike:
    if raw is None or isinstance(
        raw, (str, jax.lax.Precision, jax.lax.DotAlgorithm, jax.lax.DotAlgorithmPreset)
    ):
        return raw
    if isinstance(raw, tuple) and len(raw) == 2:
        left, right = raw
        if isinstance(left, str) and isinstance(right, str):
            return (left, right)
        if isinstance(left, jax.lax.Precision) and isinstance(right, jax.lax.Precision):
            return (left, right)
    raise TypeError(f"expected PrecisionLike parameter, got {raw!r}")


def build_region_price_payload(
    region: _PriceableRegion,
    target: GpuTarget,
    *,
    made_by: Mapping[int, _OutsideEq],
    entrywise_fn: Callable[[jcore.Primitive], bool],
    operation_work_fn: Callable[..., Work],
    operations: Mapping[jcore.Primitive, _LanguageOp],
) -> tuple[dict[int, LeafPricePayload], list[ParamPricePayload]]:
    """Serializes `region`'s leaf and parameter pricing tables once for `rime-algebra`."""
    leaves: dict[int, LeafPricePayload] = {}
    extents = region.extents
    dtypes = region.dtypes
    leaf_count = int(region.leaves)
    for leaf_index in range(leaf_count):
        leaf_term = Term.leaf(leaf_index)
        extent = extents.get(leaf_term)
        if extent is None:
            continue
        dtype_name, itemsize = _rime_proofs.dtype_name_and_bytes(dtypes[leaf_term])
        outside_work: Work | None = None
        outside = made_by.get(leaf_index)
        if outside is not None and entrywise_fn(outside.equation.primitive):
            eq = outside.equation
            outside_work = operation_work_fn(
                eq.primitive,
                [atom.aval for atom in eq.invars],
                [var.aval for var in eq.outvars],
                eq.params,
                target,
            )
        leaves[leaf_index] = {
            "shape": [int(dim) for dim in extent],
            "dtype": dtype_name,
            "itemsize": itemsize,
            "outside_work": outside_work,
        }

    params_out: list[ParamPricePayload] = []
    products = region.products
    for param_index, (primitive, params) in enumerate(region.params):
        conv_dtype: str | None = None
        if "new_dtype" in params:
            conv_dtype = _rime_proofs._dtype_name(_as_proof_dtype(params["new_dtype"]))
        elif params.get("out_dtype") is not None:
            conv_dtype = _rime_proofs._dtype_name(_as_proof_dtype(params["out_dtype"]))
        shaped_kind: str | None = None
        shaped_dims: list[int] = []
        shaped_axes: list[int] = []
        if primitive is jax.lax.broadcast_in_dim_p and "shape" in params and "broadcast_dimensions" in params:
            shaped_kind = "broadcast_in_dim"
            shaped_dims = _req_int_list(params["shape"])
            shaped_axes = _req_int_list(params["broadcast_dimensions"])
        elif primitive is jax.lax.transpose_p and "permutation" in params:
            shaped_kind = "transpose"
            shaped_axes = _req_int_list(params["permutation"])
        elif primitive is jax.lax.reshape_p and "new_sizes" in params:
            shaped_kind = "reshape"
            shaped_dims = _req_int_list(params["new_sizes"])
            if params.get("dimensions") is not None:
                shaped_axes = _req_int_list(params["dimensions"])
        elif primitive is jax.lax.squeeze_p and "dimensions" in params:
            shaped_kind = "squeeze"
            shaped_axes = _req_int_list(params["dimensions"])
        registered = operations.get(primitive)
        prim_kind = registered.kind if registered is not None else None
        prim_symbol = (
            (registered.monoid if registered.monoid is not None else registered.symbol)
            if registered is not None
            else None
        )
        entry: ParamPricePayload = {
            "prim_name": primitive.name,
            "prim_kind": prim_kind,
            "prim_symbol": prim_symbol,
            "reduce_axes": _req_int_list(params["axes"]) if "axes" in params else [],
            "convert_new_dtype": conv_dtype,
            "reduce_precision_bits": (
                (_req_int(params["exponent_bits"]), _req_int(params["mantissa_bits"]))
                if "exponent_bits" in params and "mantissa_bits" in params
                else None
            ),
            "int_pow_exponent": (
                _req_int(params["y"]) if primitive is jax.lax.integer_pow_p and "y" in params else None
            ),
            "product": None,
            "shaped_kind": shaped_kind,
            "shaped_dims": shaped_dims,
            "shaped_axes": shaped_axes,
        }
        if primitive is jax.lax.dot_general_p and param_index in products:
            prod = products[param_index]
            lhs_dt = prod.operands[0] if len(prod.operands) > 0 else None
            rhs_dt = prod.operands[1] if len(prod.operands) > 1 else None
            if lhs_dt is not None and rhs_dt is not None:
                (lhs_c, rhs_c), (lhs_b, rhs_b) = _req_dim_numbers(params["dimension_numbers"])
                precision = _as_precision_like(params.get("precision"))
                dot_arith, dot_tpu_preset, prec_names, asks_default = _rime_op_work._dot_mode_inputs(
                    precision, lhs_dt, rhs_dt
                )
                entry["product"] = {
                    "lhs_contracted": lhs_c,
                    "rhs_contracted": rhs_c,
                    "lhs_batch": lhs_b,
                    "rhs_batch": rhs_b,
                    "lhs_dtype": _rime_proofs._dtype_name(lhs_dt),
                    "rhs_dtype": _rime_proofs._dtype_name(rhs_dt),
                    "made_dtype": _rime_proofs._dtype_name(prod.made),
                    "dot_arith": dot_arith,
                    "dot_tpu_preset": dot_tpu_preset,
                    "precision_names": prec_names,
                    "asks_default": asks_default,
                }
        params_out.append(entry)
    return leaves, params_out


def build_region_contract(
    region: _PriceableRegion,
    roots: Sequence[Term] | None = None,
) -> tuple[list[tuple[list[int], str]], list[tuple[list[int] | None, str | None]] | None]:
    """Freezes independent `(literals, expected_roots)` typing contracts directly from `region`
    BEFORE `egglog` runs so the Rust `CheckedDag` boundary validates outputs against the input
    region without trusting `egglog`'s own fact tables."""
    extents = region.extents
    dtypes = region.dtypes
    literals_out: list[tuple[list[int], str]] = []
    for lit_idx, lit_val in enumerate(region.literals):
        lit_term = Term.literal(lit_idx)
        ext = extents.get(lit_term)
        dt = dtypes.get(lit_term)
        if ext is not None:
            shape = [int(d) for d in ext]
        elif isinstance(lit_val, (np.ndarray, np.generic, jax.Array)):
            shape = [int(d) for d in lit_val.shape]
        elif isinstance(lit_val, (int, float, bool, complex)):
            shape = []
        else:
            shape = _req_int_list(getattr(lit_val, "shape", ()))
        if dt is not None:
            raw_dt: _rime_proofs.ProofDType = dt
        elif isinstance(lit_val, (np.ndarray, np.generic, jax.Array)):
            raw_dt = _as_proof_dtype(lit_val.dtype)
        elif isinstance(lit_val, (int, float, bool, complex)):
            raw_dt = np.asarray(lit_val).dtype
        else:
            raw_dt = _as_proof_dtype(getattr(lit_val, "dtype", None))
        dt_name, _ = _rime_proofs.dtype_name_and_bytes(raw_dt)
        literals_out.append((shape, dt_name))

    expected_out: list[tuple[list[int] | None, str | None]] | None = None
    if roots is not None:
        expected_out = []
        for root in roots:
            ext = extents.get(root)
            dt = dtypes.get(root)
            shape_opt = [int(d) for d in ext] if ext is not None else None
            dt_opt = _rime_proofs.dtype_name_and_bytes(dt)[0] if dt is not None else None
            expected_out.append((shape_opt, dt_opt))
    return literals_out, expected_out


def build_region_states(
    region: _PriceableRegion,
    reductions: Sequence[Term],
) -> list[tuple[list[int], str]]:
    """Freezes ordered `(shape, dtype)` contracts for `TermState(slot, side)` entries before
    derivation saturation runs."""
    extents = region.extents
    dtypes = region.dtypes
    states_out: list[tuple[list[int], str]] = []
    for term in reductions:
        ext = extents[term]
        dt_name, _ = _rime_proofs.dtype_name_and_bytes(dtypes[term])
        states_out.append(([int(d) for d in ext], dt_name))
    return states_out


type AstDict = Mapping[str, object]


def _node_arg_to_ast(arg: NodeArg) -> AstDict:
    if isinstance(arg, type):
        raise TypeError(f"unexpected sort type {arg!r} inside pattern expression")
    return _expr_to_ast(arg)


def _expr_to_ast(expr: PatternExpr) -> AstDict:
    """Serializes one typed Python runtime-rule expression into Rust `rime_algebra::ast::Expr` dict."""
    if isinstance(expr, PatternVar):
        return {"kind": "var", "name": f"__v_{expr.name}", "sort": expr.sort_name}
    if isinstance(expr, AlgebraNode):
        return {"kind": "call", "op": expr.op, "args": [_node_arg_to_ast(arg) for arg in expr.args]}
    if isinstance(expr, FactCall):
        return {"kind": "call", "op": expr.name, "args": [_expr_to_ast(arg) for arg in expr.args]}
    if isinstance(expr, bool):
        return {"kind": "int", "value": 1 if expr else 0}
    if isinstance(expr, int):
        return {"kind": "int", "value": int(expr)}
    if isinstance(expr, float):
        return {"kind": "float", "value": float(expr)}
    if isinstance(expr, str):
        return {"kind": "str", "value": expr}
    if isinstance(expr, tuple):
        if not expr:
            return {"kind": "call", "op": "vec-empty", "args": []}
        return {"kind": "call", "op": "vec-of", "args": [_expr_to_ast(member) for member in expr]}
    raise TypeError(f"unsupported pattern expression {expr!r}")


class FactCall:
    """Symbolic call to an e-graph fact/relation function in a runtime rule."""

    __slots__ = ("args", "name")

    def __init__(self, name: str, args: tuple[PatternExpr, ...]) -> None:
        self.name = name
        self.args = args


class EqFact:
    """Equality predicate `(= lhs rhs)` in a runtime rule."""

    __slots__ = ("left", "right")

    def __init__(self, left: PatternExpr, right: PatternExpr) -> None:
        self.left = left
        self.right = right

    def to_ast_dict(self) -> AstDict:
        return {"kind": "eq", "lhs": _expr_to_ast(self.left), "rhs": _expr_to_ast(self.right)}


class _EqBuilder:
    __slots__ = ("_left",)

    def __init__(self, left: PatternExpr) -> None:
        self._left = left

    def to(self, right: PatternExpr) -> EqFact:
        return EqFact(self._left, right)


def eq(left: PatternExpr) -> _EqBuilder:
    return _EqBuilder(left)


class UnionAction:
    """Union action `(union lhs rhs)` in a runtime rule."""

    __slots__ = ("left", "right")

    def __init__(self, left: PatternExpr, right: PatternExpr) -> None:
        self.left = left
        self.right = right

    def to_ast_dict(self) -> AstDict:
        return {"kind": "union", "lhs": _expr_to_ast(self.left), "rhs": _expr_to_ast(self.right)}


class _UnionBuilder:
    __slots__ = ("_left",)

    def __init__(self, left: PatternExpr) -> None:
        self._left = left

    def with_(self, right: PatternExpr) -> UnionAction:
        return UnionAction(self._left, right)


def union(left: PatternExpr) -> _UnionBuilder:
    return _UnionBuilder(left)


class SetAction:
    """Set action `(set lhs rhs)` in a runtime rule."""

    __slots__ = ("left", "right")

    def __init__(self, left: FactCall, right: PatternExpr) -> None:
        self.left = left
        self.right = right

    def to_ast_dict(self) -> AstDict:
        return {
            "kind": "set",
            "func": self.left.name,
            "args": [_expr_to_ast(arg) for arg in self.left.args],
            "rhs": _expr_to_ast(self.right),
        }


class _SetBuilder:
    __slots__ = ("_left",)

    def __init__(self, left: FactCall) -> None:
        self._left = left

    def to(self, right: PatternExpr) -> SetAction:
        return SetAction(self._left, right)


def set_(left: FactCall) -> _SetBuilder:
    return _SetBuilder(left)


def _fact_to_ast(clause: RuleFactClause) -> AstDict:
    if isinstance(clause, EqFact):
        return clause.to_ast_dict()
    return {"kind": "expr", "expr": _expr_to_ast(clause)}


def _action_to_ast(clause: RuleActionClause) -> AstDict:
    if isinstance(clause, (UnionAction, SetAction)):
        return clause.to_ast_dict()
    return {"kind": "expr", "expr": _expr_to_ast(clause)}


class RuleSpec:
    """Thin runtime rule AST node (`rewrite`, `birewrite`, or `rule`) compiled natively in Rust."""

    __slots__ = ("actions", "facts", "kind", "lhs", "rhs")

    def __init__(
        self,
        kind: str,
        *,
        lhs: PatternExpr | None = None,
        rhs: PatternExpr | None = None,
        facts: tuple[RuleFactClause, ...] = (),
        actions: tuple[RuleActionClause, ...] = (),
    ) -> None:
        self.kind = kind
        self.lhs = lhs
        self.rhs = rhs
        self.facts = facts
        self.actions = actions

    def to_ast_dict(self) -> AstDict:
        """Serializes this rule to the canonical Rust `rime_algebra::ast::RuleSpec` dict."""
        if self.kind in ("rewrite", "birewrite"):
            if self.lhs is None or self.rhs is None:
                raise ValueError(f"{self.kind} rule requires both lhs and rhs")
            return {
                "kind": self.kind,
                "lhs": _expr_to_ast(self.lhs),
                "rhs": _expr_to_ast(self.rhs),
                "when": [_fact_to_ast(clause) for clause in self.facts],
            }
        return {
            "kind": "rule",
            "facts": [_fact_to_ast(clause) for clause in self.facts],
            "actions": [_action_to_ast(clause) for clause in self.actions],
        }


class _RewriteBuilder:
    __slots__ = ("_kind", "_lhs")

    def __init__(self, kind: str, lhs: PatternExpr) -> None:
        self._kind = kind
        self._lhs = lhs

    def to(self, rhs: PatternExpr, *facts: RuleFactClause) -> RuleSpec:
        return RuleSpec(self._kind, lhs=self._lhs, rhs=rhs, facts=facts)


def rewrite(lhs: PatternExpr) -> _RewriteBuilder:
    return _RewriteBuilder("rewrite", lhs)


def birewrite(lhs: PatternExpr) -> _RewriteBuilder:
    return _RewriteBuilder("birewrite", lhs)


class _RuleBuilder:
    __slots__ = ("_facts",)

    def __init__(self, facts: tuple[RuleFactClause, ...]) -> None:
        self._facts = facts

    def then(self, *actions: RuleActionClause) -> RuleSpec:
        return RuleSpec("rule", facts=self._facts, actions=actions)


def rule(*facts: RuleFactClause) -> _RuleBuilder:
    return _RuleBuilder(facts)
