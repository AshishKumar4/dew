"""Python seam for Rime's native Rust algebra engine (`rime-algebra`).

Provides:
- Hash-consed immutable DAG nodes (`Term`, `Token`, `Affine`, `Chunk`) with O(1) identity
  equality and hashing and zero diamond blowup.
- Iterative O(V+E) postorder typed DAG and fact builder (`TypedJobBuilder`) emitting closed
  `(CtorId, FuncId, RelId)` tags with zero s-expression formatting.
- Iterative O(V+E) postorder decoder (`decode_checked_dag`) turning validated Rust `CheckedDag`
  payloads directly back into hash-consed nodes.
- Region pricing payload packing (`build_region_price_payload`) for `rime-algebra`'s native
  cost model, branch-and-bound extractor, and in-process HiGHS MILP solver.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import operator
import struct
import threading
import types
import weakref
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from typing import ClassVar, NamedTuple, Protocol, Self, SupportsIndex, TypedDict

import jax
import numpy as np
import rime as _rime
from jax.extend import core as jcore

from dew._rime import algebra_proofs as _rime_proofs, op_work as _rime_op_work
from dew._rime.facts import Work
from dew.nn.kernels.targets import GpuTarget

type ScalarArg = (
    int | float | str | bool | SupportsIndex | tuple[SupportsIndex, ...] | tuple[AlgebraNode, ...]
)
type NodeArg = AlgebraNode | ScalarArg | type
type ArenaValue = AlgebraNode | int | float | str | tuple[ArenaValue, ...]
type SortClass = type[AlgebraNode] | type
type ConstructorRef = Callable[..., AlgebraNode] | str
type PatternExpr = (
    AlgebraNode | FactCall | int | float | str | bool | SupportsIndex | tuple[PatternExpr, ...]
)
type RuleFactClause = EqFact | FactCall | AlgebraNode
type RuleActionClause = UnionAction | SetAction | FactCall | AlgebraNode
type TypedNodeEntry = (
    tuple[int, int | float | str | list[int]]
    | tuple[int, int, list[int]]
)
type TypedSeedEntry = (
    tuple[int, int, list[int], int]
    | tuple[int, int, list[int]]
    | tuple[int, int, int]
)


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


class CheckedDagPayload(TypedDict):
    root: int
    nodes: list[tuple[object, ...]]


class _Schema(NamedTuple):
    ctors: dict[str, int]
    ctor_sorts: dict[str, str]
    funcs: dict[str, int]
    rels: dict[str, int]
    node_tags: dict[str, int]
    seed_tags: dict[str, int]
    dag_tags: dict[str, int]


@functools.cache
def _schema() -> _Schema:
    raw = _rime.algebra_schema_ids()
    return _Schema(
        ctors=dict(raw["ctors"]),
        ctor_sorts=dict(raw["ctor_sorts"]),
        funcs=dict(raw["funcs"]),
        rels=dict(raw["rels"]),
        node_tags=dict(raw["node_tags"]),
        seed_tags=dict(raw["seed_tags"]),
        dag_tags=dict(raw["dag_tags"]),
    )


def func_id(name: str) -> int:
    """Returns the closed `FuncId` byte tag for `name` directly from `rime_algebra::schema`."""
    return _schema().funcs[name]


def rel_id(name: str) -> int:
    """Returns the closed `RelId` byte tag for `name` directly from `rime_algebra::schema`."""
    return _schema().rels[name]


_SORT_NAMES: frozenset[str] = frozenset(("Term", "Token", "Affine", "Chunk"))
_BOUND_CTORS: dict[object, str] = {}
"""Native Rust schema op name directly bound to each Python constructor function."""


def _ctor[NodeT: AlgebraNode, **P](
    op: str,
) -> Callable[[Callable[P, tuple[type[NodeT], tuple[NodeArg, ...]]]], Callable[P, NodeT]]:
    """Binds an arg-normalizing constructor factory once to its native Rust `CtorId` in `ALL_CTORS`."""
    _ = _schema().ctors[op]

    def wrap(normalize: Callable[P, tuple[type[NodeT], tuple[NodeArg, ...]]]) -> Callable[P, NodeT]:
        @functools.wraps(normalize)
        def factory(*args: P.args, **kwargs: P.kwargs) -> NodeT:
            cls, normalized = normalize(*args, **kwargs)
            return cls(op, normalized)

        _BOUND_CTORS[factory] = op
        return factory

    return wrap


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


class AlgebraNode:
    """Hash-consed immutable DAG node for `Term`, `Token`, `Affine`, and `Chunk`.

    Structurally equal nodes share one Python object via `_INTERN`, so equality is `is` and
    hashing is an O(1) cached integer read without recursive traversal. Every non-pattern node
    holds its native Rust `CtorId` directly (`ctor_id`).
    """

    __slots__ = ("__weakref__", "_hash", "args", "ctor_id", "op")

    op: str
    ctor_id: int
    args: tuple[NodeArg, ...]
    _hash: int

    _CONSTRUCTOR_OPS: ClassVar[dict[str, str]] = {}

    def __init_subclass__(cls, **kwargs) -> None:
        super().__init_subclass__(**kwargs)
        if cls.__name__ not in _SORT_NAMES:
            return
        schema = _schema()
        ops: dict[str, str] = {}
        for name, member in cls.__dict__.items():
            raw = member.__func__ if isinstance(member, classmethod) else member
            op = _BOUND_CTORS.get(raw)
            if op is not None:
                if schema.ctor_sorts[op] != cls.__name__:
                    raise ValueError(
                        f"{cls.__name__}.{name} bound to {op!r} of sort {schema.ctor_sorts[op]!r}"
                    )
                ops[name] = op
        cls._CONSTRUCTOR_OPS = ops

    def __new__(cls, op: str, args: tuple[NodeArg, ...]) -> Self:
        if op == "$var":
            ctor_id = -1
        else:
            schema = _schema()
            ctor_id = schema.ctors[op]
            expected_sort = schema.ctor_sorts[op]
            if cls.__name__ != "AlgebraNode" and cls.__name__ != expected_sort:
                raise TypeError(
                    f"constructor {op!r} belongs to sort {expected_sort!r}, not {cls.__name__!r}"
                )
        cache_key = (cls, op, tuple(_arg_key(arg) for arg in args))
        with _INTERN_LOCK:
            existing = _INTERN.get(cache_key)
            if isinstance(existing, cls):
                return existing
            made = object.__new__(cls)
            object.__setattr__(made, "op", op)
            object.__setattr__(made, "ctor_id", ctor_id)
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
    """Native DAG representation of Dew's `Term` sort."""

    __slots__ = ()

    @classmethod
    @_ctor("TermLeaf")
    def leaf(cls, index: int | PatternVar) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return cls, (_int_arg(index),)

    @classmethod
    @_ctor("TermLiteral")
    def literal(cls, index: int | PatternVar) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return cls, (_int_arg(index),)

    @classmethod
    @_ctor("TermBundle")
    def bundle(cls, roots: Iterable[Term] | PatternVar) -> tuple[type[Term], tuple[NodeArg, ...]]:
        if isinstance(roots, PatternVar):
            return cls, (roots,)
        return cls, (tuple(_term_arg(r) for r in roots),)

    @_ctor("TermBinary")
    def binary(
        self, name: str | PatternVar, other: Term, params: int | PatternVar
    ) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _str_arg(name), _term_arg(other), _int_arg(params))

    @_ctor("TermCompare")
    def compare(
        self, name: str | PatternVar, other: Term, params: int | PatternVar
    ) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _str_arg(name), _term_arg(other), _int_arg(params))

    @_ctor("TermUnary")
    def unary(
        self, name: str | PatternVar, params: int | PatternVar
    ) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _str_arg(name), _int_arg(params))

    @_ctor("TermSelect")
    def select(self, false_val: Term, true_val: Term) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _term_arg(false_val), _term_arg(true_val))

    @_ctor("TermClamp")
    def clamp(self, operand: Term, upper: Term) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _term_arg(operand), _term_arg(upper))

    @_ctor("TermConvert")
    def convert(self, params: int | PatternVar) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _int_arg(params))

    @_ctor("TermShaped")
    def shaped(
        self, name: str | PatternVar, params: int | PatternVar
    ) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _str_arg(name), _int_arg(params))

    @_ctor("TermReduce")
    def reduce(
        self, monoid: str | PatternVar, axes: Sequence[int] | PatternVar, params: int | PatternVar
    ) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _str_arg(monoid), _axes_arg(axes), _int_arg(params))

    @_ctor("TermDot")
    def dot(self, other: Term, params: int | PatternVar) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _term_arg(other), _int_arg(params))

    @classmethod
    @_ctor("TermState")
    def state(
        cls, index: int | PatternVar, side: int | PatternVar
    ) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return cls, (_int_arg(index), _int_arg(side))

    @_ctor("TermHeld")
    def held(self, side: int | PatternVar) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self), _int_arg(side))

    @_ctor("TermStepped")
    def stepped(self) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self),)

    @_ctor("TermMerged")
    def merged(self) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self),)

    @_ctor("TermFinished")
    def finished(self) -> tuple[type[Term], tuple[NodeArg, ...]]:
        return Term, (_term_arg(self),)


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


class Token(AlgebraNode):
    """Native DAG representation of `linear_scan.Token`."""

    __slots__ = ()

    @classmethod
    @_ctor("TokenState")
    def state(cls) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, ()

    @classmethod
    @_ctor("TokenSecond")
    def second(cls) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, ()

    @classmethod
    @_ctor("TokenPair")
    def pair(cls, first: Token, second: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (first, second)

    @classmethod
    @_ctor("TokenValue")
    def value(cls, index: int) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (int(index),)

    @classmethod
    @_ctor("TokenLiteral")
    def literal(cls, value: float) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (float(value),)

    @classmethod
    @_ctor("TokenZero")
    def zero(cls) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, ()

    @classmethod
    @_ctor("TokenScalar")
    def scalar(cls, value: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (value,)

    @classmethod
    @_ctor("TokenColumn")
    def column(cls, vector: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (vector,)

    @classmethod
    @_ctor("TokenRow")
    def row(cls, vector: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (vector,)

    @_ctor("TokenTimes")
    def times(self, other: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return Token, (self, other)

    @_ctor("TokenPlus")
    def plus(self, other: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return Token, (self, other)

    @classmethod
    @_ctor("TokenRead")
    def read(cls, vector: Token, matrix: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (vector, matrix)

    @classmethod
    @_ctor("TokenApplied")
    def applied(cls, matrix: Token, vector: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (matrix, vector)

    @classmethod
    @_ctor("TokenExp")
    def exp(cls, value: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (value,)

    @classmethod
    @_ctor("TokenExp2")
    def exp2(cls, value: Token) -> tuple[type[Token], tuple[NodeArg, ...]]:
        return cls, (value,)


class Affine(AlgebraNode):
    """Native DAG representation of `linear_scan.Affine`."""

    __slots__ = ()

    @classmethod
    @_ctor("AffineDecayed")
    def decayed(
        cls, base2: int, per_key: int, exponent: Token, left: Token, right: Token
    ) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (int(base2), int(per_key), exponent, left, right)

    @classmethod
    @_ctor("AffineDecayedAcross")
    def decayed_across(
        cls, base2: int, per_key: int, exponent: Token, across: Token, left: Token, right: Token
    ) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (int(base2), int(per_key), exponent, across, left, right)

    @classmethod
    @_ctor("AffineCorrected")
    def corrected(
        cls, base2: int, per_key: int, exponent: Token, left: Token, right: Token, correction: Token
    ) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (int(base2), int(per_key), exponent, left, right, correction)

    @classmethod
    @_ctor("AffineErasedBefore")
    def erased_before(
        cls,
        base2: int,
        per_key: int,
        exponent: Token,
        erase: Token,
        correction: Token,
        left: Token,
        right: Token,
    ) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (int(base2), int(per_key), exponent, erase, correction, left, right)

    @classmethod
    @_ctor("AffineCorrectedBefore")
    def corrected_before(
        cls, base2: int, per_key: int, exponent: Token, left: Token, right: Token, correction: Token
    ) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (int(base2), int(per_key), exponent, left, right, correction)

    @classmethod
    @_ctor("AffineCoupled")
    def coupled(
        cls,
        base2: int,
        first: Token,
        lam: Token,
        second: Token,
        left: Token,
        right: Token,
        correction: Token,
    ) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (int(base2), first, lam, second, left, right, correction)

    @classmethod
    @_ctor("AffineReadout")
    def readout(cls, reader: Token, free: Token) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (reader, free)

    @classmethod
    @_ctor("AffineApplied")
    def applied(cls, reader: Token, free: Token) -> tuple[type[Affine], tuple[NodeArg, ...]]:
        return cls, (reader, free)


class Chunk(AlgebraNode):
    """Native DAG representation of `linear_scan.Chunk`."""

    __slots__ = ()

    @classmethod
    @_ctor("ChunkToken")
    def token(cls, name: str) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (str(name),)

    @classmethod
    @_ctor("ChunkEntering")
    def entering(cls) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, ()

    @classmethod
    @_ctor("ChunkPrefix")
    def prefix(cls) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, ()

    @classmethod
    @_ctor("ChunkDecay")
    def decay(cls, part: str, prefix: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (str(part), prefix)

    @classmethod
    @_ctor("ChunkAcrossPrefix")
    def across_prefix(cls) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, ()

    @classmethod
    @_ctor("ChunkAcross")
    def across(cls, part: str, prefix: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (str(part), prefix)

    @classmethod
    @_ctor("ChunkLoop")
    def loop(cls, values: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (values,)

    @classmethod
    @_ctor("ChunkPlain")
    def plain(cls, values: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (values,)

    @classmethod
    @_ctor("ChunkPair")
    def pair(cls, outputs: Chunk, state: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (outputs, state)

    @_ctor("ChunkOutputs")
    def outputs(self) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self,)

    @_ctor("ChunkState")
    def state(self) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self,)

    @classmethod
    @_ctor("ChunkGram")
    def gram(
        cls, left: Chunk, right: Chunk, apart: int, between: Chunk
    ) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (left, right, int(apart), between)

    @_ctor("ChunkRows")
    def rows(self, scale: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self, scale)

    @_ctor("ChunkTimes")
    def times(self, other: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self, other)

    @_ctor("ChunkMatmul")
    def matmul(self, other: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self, other)

    @_ctor("ChunkPlus")
    def plus(self, other: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self, other)

    @_ctor("ChunkMinus")
    def minus(self, other: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return Chunk, (self, other)

    @classmethod
    @_ctor("ChunkSpread")
    def spread(
        cls, readers: Chunk, values: Chunk, keys: Chunk, between: Chunk
    ) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (readers, values, keys, between)

    @classmethod
    @_ctor("ChunkWeighed")
    def weighed(
        cls, scores: Chunk, values: Chunk, between: Chunk
    ) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (scores, values, between)

    @classmethod
    @_ctor("ChunkColumns")
    def columns(cls, state: Chunk, whole: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (state, whole)

    @classmethod
    @_ctor("ChunkApplied")
    def applied(cls, state: Chunk, readers: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (state, readers)

    @classmethod
    @_ctor("ChunkDecayed")
    def decayed(cls, state: Chunk, whole: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (state, whole)

    @classmethod
    @_ctor("ChunkWritten")
    def written(
        cls, keys: Chunk, values: Chunk, to_last: Chunk
    ) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (keys, values, to_last)

    @classmethod
    @_ctor("ChunkSolve")
    def solve(cls, lower: Chunk, given: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (lower, given)

    @classmethod
    @_ctor("ChunkDoubled")
    def doubled(cls, lower: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (lower,)

    @classmethod
    @_ctor("ChunkSubstituted")
    def substituted(cls, lower: Chunk, given: Chunk) -> tuple[type[Chunk], tuple[NodeArg, ...]]:
        return cls, (lower, given)


_SORT_BY_NAME: dict[str, type[AlgebraNode]] = {
    cls.__name__: cls for cls in (Term, Token, Affine, Chunk)
}
_OP_TO_CLS: dict[str, type[AlgebraNode]] = {
    op: _SORT_BY_NAME[sort]
    for op, sort in _schema().ctor_sorts.items()
    if sort in _SORT_BY_NAME
}


def ref_of(constructor: ConstructorRef) -> str:
    """Canonical constructor op tag directly bound on `constructor`."""
    if isinstance(constructor, str):
        return constructor
    raw = constructor.__func__ if isinstance(constructor, types.MethodType) else constructor
    op = _BOUND_CTORS.get(raw)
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


class TypedJobBuilder:
    """Iterative O(V+E) postorder typed DAG & fact builder for Rime's native e-graph.

    Replaces `ProgramBuilder` s-expression formatting with dense integer node indices and closed
    schema `(CtorId, FuncId, RelId)` tags sourced directly from `_rime.algebra_schema_ids()`.
    Supports both one-shot batch calls (`build()`) and incremental multi-phase sessions
    (`take_delta()`).
    """

    def __init__(self) -> None:
        schema = _schema()
        self._ctor_ids = schema.ctors
        self._func_ids = schema.funcs
        self._rel_ids = schema.rels
        nt = schema.node_tags
        self._tag_int = nt["Int"]
        self._tag_float = nt["Float"]
        self._tag_str = nt["Str"]
        self._tag_int_vec = nt["IntVec"]
        self._tag_term_vec = nt["TermVec"]
        self._tag_ctor = nt["Ctor"]
        st = schema.seed_tags
        self._seed_set = st["Set"]
        self._seed_fact = st["Fact"]
        self._seed_union = st["Union"]
        self._nodes: list[TypedNodeEntry] = []
        self._seeds: list[TypedSeedEntry] = []
        self._roots: list[tuple[str, int]] = []
        self._next_id = 0
        self._node_ids: dict[AlgebraNode, int] = {}
        self._int_ids: dict[int, int] = {}
        self._float_ids: dict[bytes, int] = {}
        self._str_ids: dict[str, int] = {}
        self._ivec_ids: dict[tuple[int, ...], int] = {}
        self._tvec_ids: dict[tuple[int, ...], int] = {}

    def _emit_node(self, entry: TypedNodeEntry) -> int:
        node_id = self._next_id
        self._next_id += 1
        self._nodes.append(entry)
        return node_id

    def _intern_scalar[K](self, cache: dict[K, int], key: K, tag: int, value: int | float | str) -> int:
        existing = cache.get(key)
        if existing is not None:
            return existing
        node_id = self._emit_node((tag, value))
        cache[key] = node_id
        return node_id

    def _intern_vec(self, cache: dict[tuple[int, ...], int], key: tuple[int, ...], tag: int) -> int:
        existing = cache.get(key)
        if existing is not None:
            return existing
        node_id = self._emit_node((tag, list(key)))
        cache[key] = node_id
        return node_id

    def _bind_int(self, value: int) -> int:
        v = int(value)
        return self._intern_scalar(self._int_ids, v, self._tag_int, v)

    def _bind_float(self, value: float) -> int:
        f = float(value)
        key = b"nan" if math.isnan(f) else struct.pack(">d", f)
        return self._intern_scalar(self._float_ids, key, self._tag_float, f)

    def _bind_str(self, value: str) -> int:
        return self._intern_scalar(self._str_ids, value, self._tag_str, value)

    def _bind_int_vec(self, values: Sequence[int]) -> int:
        return self._intern_vec(self._ivec_ids, tuple(int(v) for v in values), self._tag_int_vec)

    def _bind_term_vec(self, child_ids: Sequence[int]) -> int:
        return self._intern_vec(self._tvec_ids, tuple(child_ids), self._tag_term_vec)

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
                child_ids = [self._bind_term_tuple(elems, already_traversed=True)]
            else:
                child_ids = [self._bind_arg(arg, already_traversed=True) for arg in cur.args]
            if cur.ctor_id < 0:
                raise KeyError(cur.op)
            self._node_ids[cur] = self._emit_node((self._tag_ctor, cur.ctor_id, child_ids))
        return self._node_ids[node]

    def _bind_term_tuple(
        self, members: Sequence[AlgebraNode | SupportsIndex], *, already_traversed: bool
    ) -> int:
        ids: list[int] = []
        for member in members:
            if not isinstance(member, Term):
                raise TypeError(f"expected Term element in TermVec, got {member!r} ({type(member).__name__})")
            ids.append(self._node_ids[member] if already_traversed else self.bind(member))
        return self._bind_term_vec(ids)

    def _bind_int_tuple(self, members: Sequence[AlgebraNode | SupportsIndex]) -> int:
        ints: list[int] = []
        for member in members:
            if isinstance(member, bool) or not isinstance(member, SupportsIndex):
                raise TypeError(
                    f"expected integer element in IntVec, got {member!r} ({type(member).__name__})"
                )
            ints.append(operator.index(member))
        return self._bind_int_vec(ints)

    def _bind_arg(self, arg: NodeArg, *, already_traversed: bool) -> int:
        if isinstance(arg, AlgebraNode):
            return self._node_ids[arg] if already_traversed else self.bind(arg)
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
                return self._bind_term_tuple(arg, already_traversed=already_traversed)
            return self._bind_int_tuple(arg)
        if isinstance(arg, SupportsIndex):
            return self._bind_int(operator.index(arg))
        raise TypeError(f"unsupported typed algebra argument {arg!r} of type {type(arg).__name__}")

    def bind_value(self, arg: NodeArg) -> int:
        """Binds any `AlgebraNode`, scalar, or `I64Vec`/`TermVec` tuple to its dense node index."""
        return self._bind_arg(arg, already_traversed=False)

    def bind_form_of(self, token: Token) -> int:
        """Emits the search-only `(form_of token)` Affine root node for scan token recognition."""
        tok_id = self.bind(token)
        return self._emit_node((self._tag_ctor, self._ctor_ids["form_of"], [tok_id]))

    def emit_relation(self, name: str, *args: NodeArg) -> None:
        self._seeds.append((self._seed_fact, self._rel_ids[name], [self.bind_value(a) for a in args]))

    def emit_set(self, func: str, args: Sequence[NodeArg], rhs: NodeArg) -> None:
        self._seeds.append(
            (self._seed_set, self._func_ids[func], [self.bind_value(a) for a in args], self.bind_value(rhs))
        )

    def emit_union(self, lhs: AlgebraNode, rhs: AlgebraNode) -> None:
        self._seeds.append((self._seed_union, self.bind(lhs), self.bind(rhs)))

    def emit_root(self, name: str, target: AlgebraNode | int) -> None:
        target_id = self.bind(target) if isinstance(target, AlgebraNode) else int(target)
        self._roots.append((name, target_id))

    def handle_of(self, node: AlgebraNode) -> int | None:
        return self._node_ids.get(node)

    def has_pending(self) -> bool:
        return bool(self._nodes or self._seeds or self._roots)

    def take_delta(
        self,
    ) -> tuple[list[TypedNodeEntry], list[TypedSeedEntry], list[tuple[str, int]]]:
        """Takes pending `(nodes, seeds, roots)` for incremental `RimeNativeSession.ingest_delta`."""
        nodes = list(self._nodes)
        seeds = list(self._seeds)
        roots = list(self._roots)
        self._nodes.clear()
        self._seeds.clear()
        self._roots.clear()
        return nodes, seeds, roots

    def build(
        self,
    ) -> tuple[list[TypedNodeEntry], list[TypedSeedEntry], list[tuple[str, int]]]:
        """Returns `(nodes, seeds, roots)` for one-shot native e-graph submission."""
        return self._nodes, self._seeds, self._roots


def decode_checked_dag(payload: CheckedDagPayload | Mapping[str, object]) -> ArenaValue:
    """Iterative O(V+E) postorder decoder turning a validated Rust `CheckedDag` payload directly
    into a hash-consed `AlgebraNode`, tuple, or scalar with zero regex or JSON atom parsing."""
    raw_nodes = payload["nodes"]
    root_index = payload["root"]
    if not isinstance(raw_nodes, list) or not isinstance(root_index, int):
        raise TypeError("malformed CheckedDag payload")
    dt = _schema().dag_tags
    scalar_tags = (dt["Int"], dt["Float"], dt["Str"])
    tag_empty, tag_vec, tag_ctor, tag_prim = dt["VecEmpty"], dt["VecOf"], dt["Ctor"], dt["PrimCtor"]
    decoded: list[ArenaValue] = [0] * len(raw_nodes)
    for node_pos, entry in enumerate(raw_nodes):
        if not isinstance(entry, tuple) or not entry:
            raise TypeError(f"malformed CheckedDag entry at index {node_pos}: {entry!r}")
        tag = entry[0]
        if tag in scalar_tags:
            atom = entry[1]
            if not isinstance(atom, (int, float, str)):
                raise TypeError(f"malformed CheckedDag atom at index {node_pos}: {atom!r}")
            decoded[node_pos] = atom
        elif tag == tag_empty:
            decoded[node_pos] = ()
        elif tag == tag_vec:
            child_ids = entry[1]
            if not isinstance(child_ids, list):
                raise TypeError(f"malformed CheckedDag VecOf children at index {node_pos}: {child_ids!r}")
            decoded[node_pos] = tuple(decoded[int(c)] for c in child_ids)
        elif tag == tag_ctor:
            op = entry[1]
            child_ids = entry[2]
            if not isinstance(op, str) or not isinstance(child_ids, list):
                raise TypeError(f"malformed CheckedDag ctor at index {node_pos}: {entry!r}")
            decoded[node_pos] = _OP_TO_CLS[op](op, tuple(_as_node_arg(decoded[int(c)]) for c in child_ids))
        elif tag == tag_prim:
            op = entry[1]
            prim = entry[2]
            child_ids = entry[3]
            if not isinstance(op, str) or not isinstance(prim, str) or not isinstance(child_ids, list):
                raise TypeError(f"malformed CheckedDag prim ctor at index {node_pos}: {entry!r}")
            args: list[NodeArg] = [_as_node_arg(decoded[int(c)]) for c in child_ids]
            args.insert(1, prim)
            decoded[node_pos] = _OP_TO_CLS[op](op, tuple(args))
        else:
            raise ValueError(f"unknown CheckedDag node tag {tag!r} at index {node_pos}")
    return decoded[root_index]


def _as_node_arg(value: ArenaValue) -> NodeArg:
    if isinstance(value, (AlgebraNode, int, float, str, bool)):
        return value
    if all(isinstance(child, AlgebraNode) for child in value):
        return tuple(child for child in value if isinstance(child, AlgebraNode))
    if all(isinstance(child, int) for child in value):
        return tuple(child for child in value if isinstance(child, int))
    raise TypeError(f"unsupported extracted arena tuple child {value!r}")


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


def _pack_param_payload(
    param_index: int,
    primitive: jcore.Primitive,
    params: Mapping[str, object],
    products: Mapping[int, _ProductMeta],
    operations: Mapping[jcore.Primitive, _LanguageOp],
) -> ParamPricePayload:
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
    return entry


def build_region_price_payload(
    region: _PriceableRegion,
    target: GpuTarget | None = None,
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
        raw_dtype = dtypes.get(leaf_term)
        if extent is None or raw_dtype is None:
            leaves[leaf_index] = {
                "shape": [int(dim) for dim in extent] if extent is not None else [],
                "dtype": "token",
                "itemsize": 0,
                "outside_work": None,
            }
            continue
        dtype_name, itemsize = _rime_proofs.dtype_name_and_bytes(raw_dtype)
        outside_work: Work | None = None
        outside = made_by.get(leaf_index)
        if target is not None and outside is not None and entrywise_fn(outside.equation.primitive):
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

    products = region.products
    params_out = [
        _pack_param_payload(param_index, primitive, params, products, operations)
        for param_index, (primitive, params) in enumerate(region.params)
    ]
    return leaves, params_out


def build_region_contract(
    region: _PriceableRegion,
    roots: Sequence[Term] | None = None,
) -> tuple[list[tuple[list[int], str]], list[tuple[list[int] | None, str | None]] | None]:
    """Freezes independent `(literals, expected_roots)` typing contracts directly from `region`
    BEFORE saturation runs so the Rust `CheckedDag` boundary validates outputs against the input
    region without trusting the e-graph's own fact tables."""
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
    if isinstance(expr, SupportsIndex):
        return {"kind": "int", "value": operator.index(expr)}
    if isinstance(expr, float):
        return {"kind": "float", "value": float(expr)}
    if isinstance(expr, str):
        return {"kind": "str", "value": expr}
    if isinstance(expr, tuple):
        if not expr:
            return {"kind": "call", "op": "vec-empty", "args": []}
        return {"kind": "call", "op": "vec-of", "args": [_expr_to_ast(member) for member in expr]}
    raise TypeError(f"unsupported pattern expression {expr!r}")


@dataclasses.dataclass(frozen=True, slots=True)
class FactCall:
    """Symbolic call to an e-graph fact/relation function in a runtime rule."""

    name: str
    args: tuple[PatternExpr, ...]


@dataclasses.dataclass(frozen=True, slots=True)
class EqFact:
    """Equality predicate `(= lhs rhs)` in a runtime rule."""

    left: PatternExpr
    right: PatternExpr

    def to_ast_dict(self) -> AstDict:
        return {"kind": "eq", "lhs": _expr_to_ast(self.left), "rhs": _expr_to_ast(self.right)}


@dataclasses.dataclass(frozen=True, slots=True)
class _EqBuilder:
    _left: PatternExpr

    def to(self, right: PatternExpr) -> EqFact:
        return EqFact(self._left, right)


def eq(left: PatternExpr) -> _EqBuilder:
    return _EqBuilder(left)


@dataclasses.dataclass(frozen=True, slots=True)
class UnionAction:
    """Union action `(union lhs rhs)` in a runtime rule."""

    left: PatternExpr
    right: PatternExpr

    def to_ast_dict(self) -> AstDict:
        return {"kind": "union", "lhs": _expr_to_ast(self.left), "rhs": _expr_to_ast(self.right)}


@dataclasses.dataclass(frozen=True, slots=True)
class _UnionBuilder:
    _left: PatternExpr

    def with_(self, right: PatternExpr) -> UnionAction:
        return UnionAction(self._left, right)


def union(left: PatternExpr) -> _UnionBuilder:
    return _UnionBuilder(left)


@dataclasses.dataclass(frozen=True, slots=True)
class SetAction:
    """Set action `(set lhs rhs)` in a runtime rule."""

    left: FactCall
    right: PatternExpr

    def to_ast_dict(self) -> AstDict:
        return {
            "kind": "set",
            "func": self.left.name,
            "args": [_expr_to_ast(arg) for arg in self.left.args],
            "rhs": _expr_to_ast(self.right),
        }


@dataclasses.dataclass(frozen=True, slots=True)
class _SetBuilder:
    _left: FactCall

    def to(self, right: PatternExpr) -> SetAction:
        return SetAction(self._left, right)


def set_(left: FactCall) -> _SetBuilder:
    return _SetBuilder(left)


def _fact_to_ast(clause: RuleFactClause) -> AstDict:
    return (
        clause.to_ast_dict()
        if isinstance(clause, EqFact)
        else {"kind": "expr", "expr": _expr_to_ast(clause)}
    )


def _action_to_ast(clause: RuleActionClause) -> AstDict:
    return (
        clause.to_ast_dict()
        if isinstance(clause, (UnionAction, SetAction))
        else {"kind": "expr", "expr": _expr_to_ast(clause)}
    )


@dataclasses.dataclass(frozen=True, slots=True)
class RuleSpec:
    """Thin runtime rule AST node (`rewrite`, `birewrite`, or `rule`) compiled natively in Rust."""

    kind: str
    lhs: PatternExpr | None = None
    rhs: PatternExpr | None = None
    facts: tuple[RuleFactClause, ...] = ()
    actions: tuple[RuleActionClause, ...] = ()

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


@dataclasses.dataclass(frozen=True, slots=True)
class _RewriteBuilder:
    _kind: str
    _lhs: PatternExpr

    def to(self, rhs: PatternExpr, *facts: RuleFactClause) -> RuleSpec:
        return RuleSpec(self._kind, lhs=self._lhs, rhs=rhs, facts=facts)


def rewrite(lhs: PatternExpr) -> _RewriteBuilder:
    return _RewriteBuilder("rewrite", lhs)


def birewrite(lhs: PatternExpr) -> _RewriteBuilder:
    return _RewriteBuilder("birewrite", lhs)


@dataclasses.dataclass(frozen=True, slots=True)
class _RuleBuilder:
    _facts: tuple[RuleFactClause, ...]

    def then(self, *actions: RuleActionClause) -> RuleSpec:
        return RuleSpec("rule", facts=self._facts, actions=actions)


def rule(*facts: RuleFactClause) -> _RuleBuilder:
    return _RuleBuilder(facts)
