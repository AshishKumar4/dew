"""Bottom-up egglog DAG binding and cached atom helpers for `dew.algebra.terms`.

Split from `dew.algebra.terms` along the egglog lowering seam so `Term` declarations,
provenance proofs, and DAG let-binding stay modular."""

from __future__ import annotations

import functools
from collections.abc import Hashable, Iterable

from egglog import ActionLike, BaseExpr, EGraph, String, Vec, bindings, i64
from egglog.declarations import (
    CallDecl,
    Declarations,
    InitRef,
    JustTypeRef,
    LetDecl,
    LetRefDecl,
    TypedExprDecl,
    is_callable_decl_constructor,
)
from egglog.egraph import Action, to_runtime_expr
from egglog.runtime import RuntimeClass, RuntimeExpr, RuntimeFunction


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


def _occupied_names(graph: EGraph, pending: Iterable[ActionLike]) -> set[str]:
    """Symbol names already registered on `graph` or reserved by `pending` top-level `let` actions."""
    state = graph._state
    occupied: set[str] = set(state.pending_let_names)
    occupied.update(state.egg_fn_to_callable_refs)
    occupied.update(state.egg_sort_to_type_ref)
    occupied.update(state.cost_table_names.values())
    occupied.update(state._explicit_backend_names)
    for decl, egg_expr in state.expr_to_egg_cache.items():
        if isinstance(decl, LetRefDecl) and isinstance(egg_expr, bindings.Var):
            occupied.add(egg_expr.name)
            occupied.add(egg_expr.name.removeprefix("$"))
    for entry in pending:
        if isinstance(entry, Action) and isinstance(entry.action, LetDecl):
            name = entry.action.name
            occupied.add(name)
            occupied.add(name if name.startswith("$") else f"${name}")
    return occupied


class Binder[Node: BaseExpr]:
    """Bind constructor DAGs of sort `Node` once in bottom-up topological order as depth-1 `let` actions.

    Names are allocated per `graph`, avoiding every existing backend symbol and every pending top-level `let`
    in the current registration batch. Only constructor calls (never bodyless table functions) are bound."""

    def __init__(self, graph: EGraph, sort: type[Node], decls: Declarations, tp: JustTypeRef,
                 pending: Iterable[ActionLike] = ()) -> None:
        self._sort = sort
        self._decls = decls
        self._tp = tp
        self._occupied = _occupied_names(graph, pending)
        self._next = 0
        self.actions: list[Action] = []
        self.handles: dict[Hashable, Node] = {}
        self._refs: dict[TypedExprDecl, TypedExprDecl] = {}

    def _fresh_name(self) -> str:
        while True:
            name = f"_t{self._next}"
            self._next += 1
            normalized = f"${name}"
            if name not in self._occupied and normalized not in self._occupied:
                self._occupied.add(name)
                self._occupied.add(normalized)
                return name

    def _as_node(self, decls: Declarations, te: TypedExprDecl) -> Node:
        expr = RuntimeExpr.__from_values__(decls, te)
        if not isinstance(expr, self._sort):
            raise TypeError(f"{expr!r} is not {self._sort.__name__}")
        return expr

    def _lower(self, root: TypedExprDecl, decls: Declarations, *, bind_root: bool) -> TypedExprDecl:
        if bind_root and (held := self._refs.get(root)) is not None:
            return held
        if not isinstance(root.expr, CallDecl):
            return root
        rebuilt: dict[TypedExprDecl, TypedExprDecl] = {}
        stack: list[tuple[TypedExprDecl, bool]] = [(root, False)]
        while stack:
            node, expanded = stack.pop()
            if (node is not root and node in self._refs) or node in rebuilt:
                continue
            if not isinstance(node.expr, CallDecl):
                rebuilt[node] = node
                continue
            if not expanded:
                stack.append((node, True))
                stack.extend((arg, False) for arg in reversed(node.expr.args)
                             if isinstance(arg.expr, CallDecl) and arg not in self._refs
                             and arg not in rebuilt)
                continue
            call = node.expr
            new_args = tuple(self._refs.get(arg, rebuilt.get(arg, arg)) for arg in call.args)
            shallow_call = (call if new_args == call.args
                            else CallDecl(call.callable, new_args, call.bound_tp_params))
            shallow_te = node if shallow_call is call else TypedExprDecl(node.tp, shallow_call)
            bindable = (node.tp == self._tp and (bind_root or node is not root)
                        and is_callable_decl_constructor(decls, decls.get_callable_decl(call.callable)))
            if bindable:
                name = self._fresh_name()
                ref_te = TypedExprDecl(node.tp, LetRefDecl(name))
                self.actions.append(Action(decls, LetDecl(name, shallow_te)))
                self._refs[node] = ref_te
                self.handles[node] = self._as_node(self._decls, ref_te)
            else:
                rebuilt[node] = shallow_te
        return self._refs.get(root, rebuilt.get(root, root))

    def bind(self, term: Node) -> Node:
        """Bind `term` and its constructor descendants, returning its depth-0 handle."""
        runtime = to_runtime_expr(term)
        te = runtime.__egg_typed_expr__
        if (held := self.handles.get(te)) is not None:
            return held
        if not isinstance(te.expr, CallDecl):
            return term
        lowered = self._lower(te, runtime.__egg_decls__, bind_root=True)
        if (held := self.handles.get(te)) is not None:
            return held
        return term if lowered is te else self._as_node(runtime.__egg_decls__, lowered)

    def shallow(self, term: Node) -> Node:
        """Bind `term`'s constructor descendants while keeping `term`'s own top-level `CallDecl`."""
        runtime = to_runtime_expr(term)
        te = runtime.__egg_typed_expr__
        if not isinstance(te.expr, CallDecl):
            return term
        lowered = self._lower(te, runtime.__egg_decls__, bind_root=False)
        return term if lowered is te else self._as_node(runtime.__egg_decls__, lowered)
