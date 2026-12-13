"""Bind a region's egglog terms and facts together, with one local name per shared term."""

from __future__ import annotations

import dataclasses
import functools
import uuid
from collections.abc import Callable, Hashable

import numpy as np
from egglog import Action, BaseExpr, EGraph, String, Vec, bindings, expr_parts, i64, let
from egglog.declarations import (
    CallableRef,
    CallDecl,
    Declarations,
    ExprActionDecl,
    ExprDecl,
    JustTypeRef,
    LetDecl,
    LetRefDecl,
    LitDecl,
    SetDecl,
    TypedExprDecl,
)
from egglog.egraph import to_runtime_expr
from egglog.egraph_state import EGraphState
from egglog.runtime import RuntimeExpr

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
def fact(made: Callable[..., BaseExpr], *indices: int) -> Action:
    """Cached `holds(made, *indices)`: a fact of parameters' and axes' indices alone (`derive._register`'s,
    `engine.stated`'s), one action in every graph as a literal is."""
    return holds(made, *(int(index) for index in indices))


type Argument = int | np.integer | str | BaseExpr
"""What a fact's or a lookup's call takes: an integer (an `i64`), a str (a `String`) or an expression."""


def call[Made: BaseExpr](made: Callable[..., BaseExpr], *arguments: Argument, of: type[Made]) -> Made:
    """`made(*arguments)` as an expression of class `of`, its declaration built directly (`_called`): a fact
    a lookup reads (`cost.shape_of`), as the extractor asks one of each e-class it prices."""
    made_type, called, declarations = _called(made, arguments)
    value = RuntimeExpr.__from_values__(declarations, TypedExprDecl(made_type, called))
    if not isinstance(value, of):
        raise TypeError(f"{made} makes a {made_type}, no {of}")
    return value


def holds(made: Callable[..., BaseExpr], *arguments: Argument) -> Action:
    """The action stating `made(*arguments)` (a relation's row, a fact a rule reads), as `graph.register`
    takes `made(*arguments)` itself, its declaration built directly (`_called`)."""
    made_type, called, declarations = _called(made, arguments)
    return Action(declarations, ExprActionDecl(TypedExprDecl(made_type, called)))


def sets(made: Callable[..., BaseExpr], *arguments: Argument, to: Argument) -> Action:
    """The action `set_(made(*arguments)).to(to)`, its declaration built directly (`_called`): `to` an
    expression of `made`'s result type, or a Python int or str for an `i64` or a `String`."""
    made_type, called, declarations = _called(made, arguments)
    value = _typed(to)
    if value.tp != made_type:
        raise TypeError(f"{made} makes a {made_type}, set to a {value.tp}")
    if isinstance(value.expr, CallDecl):
        # A value computed by calls (a power's sum or maximum) declares what it calls.
        declarations = Declarations.create(declarations, to_runtime_expr(_expression(to)))
    return Action(declarations, SetDecl(made_type, called, value.expr))


def _expression(value: Argument) -> BaseExpr:
    """`value` as an egglog expression: an integer an `i64` literal (`int_lit`), a str a `String`
    (`str_lit`), an egglog expression itself."""
    if isinstance(value, (int, np.integer)):
        return int_lit(int(value))
    if isinstance(value, str):
        return str_lit(value)
    return value


def _typed(value: Argument) -> TypedExprDecl:
    """`value`'s typed declaration (`_expression`'s)."""
    return to_runtime_expr(_expression(value)).__egg_typed_expr__


_CALLED: dict[tuple, tuple[CallableRef, JustTypeRef, Declarations]] = {}
"""Each callable a fact names (`holds`, `sets`, `call`) by it and its arguments' types: its reference, its
result's type and its declarations, read from one typed call of it (egglog's own, which infers and checks
them)."""


def _called(made: Callable[..., BaseExpr], arguments: tuple[Argument, ...]
            ) -> tuple[JustTypeRef, CallDecl, Declarations]:
    """`made(*arguments)`'s result type, its call's declaration and the declarations it needs: the callable's
    reference and result type resolved by egglog's typed call once for these argument types (`_CALLED`),
    each later call's declaration built from them over its arguments' own, where egglog's typed call infers
    and checks its signature again at every call (the most of a derivation's fact registration)."""
    typed = tuple(map(_typed, arguments))
    key = (made, *(argument.tp for argument in typed))
    found = _CALLED.get(key)
    if found is None:
        sample = to_runtime_expr(made(*map(_expression, arguments)))
        declared = sample.__egg_typed_expr__
        if not isinstance(declared.expr, CallDecl) or declared.expr.args != typed:
            raise TypeError(f"{made} converts its arguments {typed}: no fact built directly")
        found = _CALLED.setdefault(key, (declared.expr.callable, declared.tp, Declarations.create(sample)))
    callable_ref, made_type, declarations = found
    return made_type, CallDecl(callable_ref, typed), declarations


_SPAN = bindings.RustSpan("", 0, 0)
"""The span every command egglog's own front end writes (`egglog.egraph_state.span`)."""


class _Unbuilt(Exception):
    """An action `register` does not write as egglog's commands itself: egglog's front end converts it."""


def register(graph: EGraph, *actions) -> None:
    """`graph.register(*actions)`, in order: each action stating a fact, a value or a let (`holds`, `sets`,
    egglog's `set_`, a `Binder`'s lets) whose arguments are literals, let-bound names and calls, written as
    egglog's commands here and run as one program. egglog's front end merged every action's declarations into
    the graph (rebuilding its index of names at each registration) and converted each through its typed
    conversion, which a pushed graph's state drops at its pop, so each derivation converted every fact
    afresh: most of a cold derivation's registration (a backward laws declaration's 31 derivations sent
    18,618 commands, 6.7 of their 16.3 s). Declarations are merged only where an action calls a table this
    graph has not named yet. Any other action, and every action of a graph saving its egglog text, takes
    egglog's own path."""
    state = graph._state
    if state.egglog_file_state is not None:
        if actions:
            graph.register(*actions)
        return
    commands: list = []
    for action in actions:
        try:
            commands.append(_command(state, action))
        except _Unbuilt:
            state.run_program(*commands)
            commands.clear()
            graph.register(action)
    state.run_program(*commands)


def _command(state: EGraphState, action: object) -> bindings.ActionCommand:
    """`action` as egglog's command in `state` (`register`'s), as egglog's front end writes it: a call's
    table by its name in the graph, its arguments in the order that table takes them."""
    if not isinstance(action, Action):
        raise _Unbuilt
    match action.action:
        case ExprActionDecl(TypedExprDecl(tp, CallDecl() as called)):
            _declared(state, action, called)
            state.type_ref_to_egg(tp)
            return bindings.ActionCommand(bindings.Expr_(_SPAN, _call(state, called)))
        case SetDecl(tp, CallDecl() as called, rhs):
            _declared(state, action, called, rhs)
            state.type_ref_to_egg(tp)
            name, args = _translated(state, called)
            return bindings.ActionCommand(bindings.Set(_SPAN, name, args, _argument(state, rhs)))
        case LetDecl(name, TypedExprDecl(tp, CallDecl() as called)):
            _declared(state, action, called)
            state.type_ref_to_egg(tp)
            bound = bindings.Var(_SPAN, name if name.startswith("$") else f"${name}")
            state.expr_to_egg_cache[LetRefDecl(name)] = bound
            return bindings.ActionCommand(bindings.Let(_SPAN, bound.name, _call(state, called)))
    raise _Unbuilt


def _declared(state: EGraphState, action: Action, *exprs: ExprDecl) -> None:
    """`action`'s declarations merged into `state` where any call of `exprs` names a table it has not named."""
    if any(_unnamed(state, expr) for expr in exprs):
        state.add_declarations(action.__egg_decls__)


def _unnamed(state: EGraphState, expr: ExprDecl) -> bool:
    """Whether `expr` calls, at any depth, a table `state` has not named."""
    return isinstance(expr, CallDecl) and (
        expr.callable not in state.callable_ref_to_egg_fn or any(_unnamed(state, arg.expr) for arg in expr.args))


def _translated(state: EGraphState, called: CallDecl) -> tuple[str, list]:
    """`called`'s table's name in `state` and its arguments in the table's order (`translate_call`'s)."""
    name, reversed_args = state.callable_ref_to_egg(called.callable)
    args = []
    for arg in called.args:
        state.type_ref_to_egg(arg.tp)
        args.append(_argument(state, arg.expr))
    if reversed_args:
        args.reverse()
    return name, args


def _call(state: EGraphState, called: CallDecl) -> bindings.Call:
    return bindings.Call(_SPAN, *_translated(state, called))


def _argument(state: EGraphState, expr: ExprDecl) -> bindings.Lit | bindings.Var | bindings.Call:
    """An argument as egglog writes it: a literal, a let-bound name, or a call, through `state`'s own
    conversion and its cache."""
    match expr:
        case LitDecl(value):
            return _literal(type(value), value)
        case LetRefDecl(name):
            return bindings.Var(_SPAN, name if name.startswith("$") else f"${name}")
        case CallDecl():
            return state._expr_to_egg(expr)
    raise _Unbuilt


def _literal(kind: type, value) -> bindings.Lit:
    """A literal as egglog writes it, by its type and value (`True`, `1` and `1.0` are three)."""
    if value is None:
        made = bindings.Unit()
    elif kind is bool:
        made = bindings.Bool(value)
    elif kind is int:
        made = bindings.Int(value)
    elif kind is float:
        made = bindings.Float(value)
    elif kind is str:
        made = bindings.String(value)
    else:
        raise _Unbuilt
    return bindings.Lit(_SPAN, made)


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
        register(self._graph, *self._pending, *actions)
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
