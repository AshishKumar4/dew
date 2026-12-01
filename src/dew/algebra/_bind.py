"""Bottom-up egglog `Term` DAG binding and cached atom helpers for `dew.algebra`."""

from __future__ import annotations

import functools
from collections.abc import Hashable, Iterable

from egglog import ActionLike, BaseExpr, EGraph, String, Vec, bindings, i64
from egglog.declarations import (
    CallDecl,
    Declarations,
    HasDeclarations,
    InitRef,
    LetDecl,
    LetRefDecl,
    TypedExprDecl,
    is_callable_decl_constructor,
)
from egglog.egraph import Action, to_runtime_expr
from egglog.egraph_state import _collect_explicit_backend_names
from egglog.runtime import RuntimeClass, RuntimeExpr, RuntimeFunction

from dew.algebra.terms import Term, declarations

_TERM_DECLS = declarations(Term)
_TERM_TYPE = to_runtime_expr(Term.leaf(i64(0))).__egg_typed_expr__.tp
_SPAN = bindings.RustSpan("dew.algebra._bind", 0, 0)


def callable_ref(callable_obj) -> Hashable | None:
    """Callable reference of a function, class constructor, or constant from `all_function_sizes`."""
    if isinstance(callable_obj, RuntimeFunction):
        return callable_obj.__egg_ref__
    if isinstance(callable_obj, RuntimeClass):
        return InitRef(callable_obj.__egg_tp__.ident)
    if isinstance(callable_obj, RuntimeExpr):
        declared = callable_obj.__egg_typed_expr__.expr
        return declared.callable if isinstance(declared, CallDecl) else None
    return None


def child_keys(term: BaseExpr) -> tuple[Hashable, ...]:
    """The keys (`key`) of `term`'s direct arguments, without constructing wrapper expressions."""
    declared = to_runtime_expr(term).__egg_typed_expr__.expr
    return declared.args if isinstance(declared, CallDecl) else ()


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


def _reserve_name(occupied: set[str], name: str) -> None:
    occupied.add(name)
    occupied.add(name.removeprefix("$") if name.startswith("$") else f"${name}")


def _occupied_names(graph: EGraph, pending: Iterable[ActionLike]) -> set[str]:
    """Symbol names registered on `graph` or declared/bound by `pending` actions in the current batch."""
    occupied: set[str] = set()
    for output in graph._egraph.run_program(bindings.PrintSize(_SPAN, None)):
        if isinstance(output, bindings.PrintAllFunctionsSize):
            for fn_name, _ in output.sizes:
                _reserve_name(occupied, fn_name)
    for backend_name in _collect_explicit_backend_names(graph.__egg_decls__):
        _reserve_name(occupied, backend_name)
    for entry in pending:
        if isinstance(entry, Action) and isinstance(entry.action, LetDecl):
            _reserve_name(occupied, entry.action.name)
        if isinstance(entry, HasDeclarations):
            for backend_name in _collect_explicit_backend_names(entry.__egg_decls__):
                _reserve_name(occupied, backend_name)
    return occupied


def _is_bound(egraph: bindings.EGraph, normalized: str) -> bool:
    """Whether `normalized` (`$name`) is already bound as a global symbol in `egraph`."""
    try:
        egraph.eval_expr(bindings.Var(_SPAN, normalized))
    except bindings.EggSmolError:
        return False
    return True


def _as_term(decls: Declarations, te: TypedExprDecl) -> Term:
    expr = RuntimeExpr.__from_values__(decls, te)
    if not isinstance(expr, Term):
        raise TypeError(f"{expr!r} is no Term")
    return expr


class Binder:
    """Bind ground `Term` constructor DAGs once bottom-up as depth-1 `let` actions for one `EGraph`.

    Names are allocated per graph, avoiding every committed backend symbol and every symbol or explicit
    `egg_fn` introduced by pending batch actions. Only constructor calls are bound."""

    def __init__(self, graph: EGraph, pending: Iterable[ActionLike] = ()) -> None:
        self._egraph = graph._egraph
        self._occupied = _occupied_names(graph, pending)
        self._next = 0
        self.actions: list[Action] = []
        self.handles: dict[Hashable, Term] = {}

    def _fresh_name(self) -> str:
        while True:
            name = f"_t{self._next}"
            self._next += 1
            normalized = f"${name}"
            if (name not in self._occupied and normalized not in self._occupied
                    and not _is_bound(self._egraph, normalized)):
                _reserve_name(self._occupied, name)
                return name

    def _ref_of(self, node: TypedExprDecl) -> TypedExprDecl | None:
        held = self.handles.get(node)
        return None if held is None else to_runtime_expr(held).__egg_typed_expr__

    def bind(self, term: Term) -> Term:
        """Bind `term` and its `Term` constructor descendants, returning its depth-0 handle."""
        runtime = to_runtime_expr(term)
        root = runtime.__egg_typed_expr__
        if (held := self.handles.get(root)) is not None:
            return held
        if not isinstance(root.expr, CallDecl):
            return term
        decls = runtime.__egg_decls__
        rebuilt: dict[TypedExprDecl, TypedExprDecl] = {}
        stack: list[tuple[TypedExprDecl, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if node in self.handles or node in rebuilt:
                continue
            if not isinstance(node.expr, CallDecl):
                rebuilt[node] = node
                continue
            if not expanded:
                stack.append((node, True))
                stack.extend((arg, False) for arg in reversed(node.expr.args)
                             if isinstance(arg.expr, CallDecl) and arg not in self.handles
                             and arg not in rebuilt)
                continue
            call = node.expr
            new_args = tuple(ref if (ref := self._ref_of(arg)) is not None else rebuilt.get(arg, arg)
                             for arg in call.args)
            shallow_call = (call if new_args == call.args
                            else CallDecl(call.callable, new_args, call.bound_tp_params))
            shallow_te = node if shallow_call is call else TypedExprDecl(node.tp, shallow_call)
            if node.tp == _TERM_TYPE and is_callable_decl_constructor(
                decls, decls.get_callable_decl(call.callable)
            ):
                name = self._fresh_name()
                ref_te = TypedExprDecl(node.tp, LetRefDecl(name))
                self.actions.append(Action(decls, LetDecl(name, shallow_te)))
                self.handles[node] = _as_term(_TERM_DECLS, ref_te)
            else:
                rebuilt[node] = shallow_te
        if (held := self.handles.get(root)) is not None:
            return held
        lowered = rebuilt.get(root, root)
        return term if lowered is root else _as_term(decls, lowered)
