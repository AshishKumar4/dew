"""Bottom-up egglog `Term` DAG binding and cached atom helpers for `dew.algebra`.

Uses only pinned public `egglog` APIs (`EGraph.let`, `expr_parts`, `get_callable_fn`, `get_callable_args`,
`BaseExpr`, `String`, `Vec`, `i64`; identical on `egglog==14.0.0.post2` on Linux and `egglog==14.0.0`
elsewhere). Each `Binder` allocates ephemeral per-graph let names with a private nonce prefix; handles stay
inside that single `EGraph` and never enter compile keys, stored records, public signatures, or cross-rank
state.
"""

from __future__ import annotations

import functools
import uuid
from collections.abc import Callable, Hashable

from egglog import BaseExpr, EGraph, String, Vec, expr_parts, get_callable_args, get_callable_fn, i64

from dew.algebra import terms
from dew.algebra.terms import Term

_TERM_CONSTRUCTORS = frozenset(terms.LANGUAGE) | {
    Term.leaf,
    Term.literal,
    Term.bundle,
    Term.state,
    Term.held,
    Term.stepped,
    Term.merged,
    Term.finished,
}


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
    alone (`derive._register`'s, `program.stated`'s), one expression in every graph as a literal is, where
    egglog's typed call takes a tenth of a millisecond each."""
    return made(*(int_lit(int(index)) for index in indices))


class Binder:
    """Bind ground `Term` constructor DAGs once bottom-up via public `EGraph.let` for one `EGraph`.

    Each binder draws a fresh private nonce prefix so its ephemeral global let names avoid committed
    symbols, explicit `egg_fn` names, pending batch `let(...)` actions, and later caller bindings on the
    same graph. Only `Term` constructors are bound; handles never escape the graph's saturation.
    """

    def __init__(self, graph: EGraph) -> None:
        self._graph = graph
        self._prefix = f"_dew_{uuid.uuid4().hex}_"
        self._next = 0
        self.handles: dict[Hashable, Term] = {}

    def _fresh_name(self) -> str:
        name = f"{self._prefix}{self._next}"
        self._next += 1
        return name

    def bind(self, term: Term) -> Term:
        """Bind `term` and its `Term` constructor descendants, returning its depth-0 handle."""
        root_key = expr_parts(term)
        if (held := self.handles.get(root_key)) is not None:
            return held
        rebuilt: dict[Hashable, BaseExpr] = {}
        stack: list[tuple[BaseExpr, Hashable, tuple[BaseExpr, ...] | None]] = [(term, root_key, None)]
        while stack:
            node, key, args = stack.pop()
            if key in self.handles or key in rebuilt:
                continue
            if args is None:
                found_args = get_callable_args(node)
                if found_args is None:
                    rebuilt[key] = node
                    continue
                pending: list[tuple[BaseExpr, Hashable, tuple[BaseExpr, ...] | None]] = [
                    (arg, arg_key, None)
                    for arg in reversed(found_args)
                    if (arg_key := expr_parts(arg)) not in self.handles and arg_key not in rebuilt
                ]
                if pending:
                    stack.append((node, key, found_args))
                    stack.extend(pending)
                    continue
                args = found_args
            fn = get_callable_fn(node)
            new_args = tuple(
                self.handles[ak] if (ak := expr_parts(arg)) in self.handles else rebuilt.get(ak, arg)
                for arg in args
            )
            if all(new is old for new, old in zip(new_args, args, strict=True)) or not callable(fn):
                shallow: BaseExpr = node
            else:
                shallow = fn(*new_args)
            if isinstance(node, Term) and isinstance(shallow, Term) and fn in _TERM_CONSTRUCTORS:
                self.handles[key] = self._graph.let(self._fresh_name(), shallow)
            else:
                rebuilt[key] = shallow
        if (held := self.handles.get(root_key)) is not None:
            return held
        lowered = rebuilt.get(root_key, term)
        if not isinstance(lowered, Term):
            raise TypeError(f"{lowered!r} is no Term")
        return lowered
