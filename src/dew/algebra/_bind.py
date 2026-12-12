"""Bind a region's egglog terms and facts together, with one local name per shared term."""

from __future__ import annotations

import dataclasses
import functools
import uuid
from collections.abc import Callable, Hashable

from egglog import BaseExpr, EGraph, String, Vec, expr_parts, i64, let
from egglog.declarations import CallDecl, LetRefDecl, TypedExprDecl
from egglog.egraph import to_runtime_expr

from dew.algebra import terms
from dew.algebra.terms import Term

_CONSTRUCTORS = frozenset(map(terms.ref, (*terms.LANGUAGE, Term.leaf, Term.literal, Term.bundle,
                                          Term.state, Term.held, Term.stepped, Term.merged, Term.finished)))


@functools.lru_cache(maxsize=4096)
def int_lit(value: int) -> i64:
    """Cached egglog `i64` literal."""
    return i64(value)


@functools.lru_cache(maxsize=512)
def str_lit(value: str) -> String:
    """Cached egglog `String` literal."""
    return String(value)


@functools.lru_cache(maxsize=512)
def shape_vec(extent: tuple[int, ...]) -> Vec[i64]:
    """Cached egglog `Vec[i64]` shape vector."""
    return Vec[i64](*(int_lit(size) for size in extent)) if extent else Vec[i64]()


@functools.lru_cache(maxsize=8192)
def fact(made: Callable[..., BaseExpr], *indices: int) -> BaseExpr:
    """Cached `made` of `indices`, each an `i64` literal (`int_lit`): a fact of parameters' and axes' indices
    alone (`derive._register`'s, `engine.stated`'s), one expression in every graph as a literal is, where
    egglog's typed call takes a tenth of a millisecond each."""
    return made(*(int_lit(int(index)) for index in indices))


class Binder:
    """Share typed subexpressions without resolving their constructors again.

    The declaration tree already carries the type arguments of every call. Replace
    each term with the same typed reference as EGraph.let and register its definition
    before any use, including uses inside vectors. The nonce is local to this batch.
    """

    def __init__(self, graph: EGraph) -> None:
        self._graph = graph
        self._prefix = f"_dew_{uuid.uuid4().hex}_"
        self._pending: list = []
        self._known: dict[TypedExprDecl, TypedExprDecl] = {}
        self.handles: dict[Hashable, Term] = {}

    def register(self, *actions) -> None:
        if self._pending or actions:
            self._graph.register(*self._pending, *actions)
            self._pending.clear()

    def bind(self, term: Term) -> Term:
        root = expr_parts(term)
        source = to_runtime_expr(term)

        def expression(declaration: TypedExprDecl) -> Term:
            value = source.__with_expr__(declaration)
            if not isinstance(value, Term):
                raise TypeError(f"{declaration.tp} is no Term")
            return value

        stack = [(root, False)]
        while stack:
            node, ready = stack.pop()
            if node in self._known:
                continue
            call = node.expr
            if not isinstance(call, CallDecl):
                self._known[node] = node
                continue
            if not ready:
                stack.append((node, True))
                stack.extend((arg, False) for arg in reversed(call.args) if arg not in self._known)
                continue
            args = tuple(self._known[arg] for arg in call.args)
            made = TypedExprDecl(node.tp, dataclasses.replace(call, args=args))
            if call.callable in _CONSTRUCTORS:
                name = f"{self._prefix}{len(self.handles)}"
                self._pending.append(let(name, expression(made)))
                made = TypedExprDecl(node.tp, LetRefDecl(name))
                self.handles[node] = expression(made)
            self._known[node] = made
        return self.handles.get(root, term)
