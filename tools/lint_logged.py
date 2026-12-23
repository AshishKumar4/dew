"""SLOP038's reading of a file, for tools/lint_slop.py: an exception or a traceback a log's record keeps."""

from __future__ import annotations

import ast
import builtins
from collections.abc import Iterator

from tools import lint_scopes as scopes

LEVELS = frozenset({"debug", "info", "warning", "error", "critical", "exception", "log"})
"""A logger's methods that log a message and its arguments."""

EXCEPTIONS = frozenset(name for name, held in vars(builtins).items()
                       if isinstance(held, type) and issubclass(held, BaseException))
"""Python's own exception classes, by the names an annotation gives them."""


def logged(node: ast.AST, held: frozenset[str] = frozenset()) -> Iterator[tuple[int, int, str]]:
    """Each thing a logging call under `node` gives its record to keep an exception's frames by, as its line,
    column and finding: as an argument, a name `held` as an exception where the call is (bound by an `except`,
    by some object's `exception()`, or told so by an annotation or an `isinstance` of Python's own classes) or
    what `exception()` returns; and its traceback, asked for by `exc_info` or by a logger's own `exception`. A
    call logs where it is one of `LEVELS` of a name that says it is a log (`_log`, `logging`) or of
    `getLogger`'s."""
    if isinstance(node, ast.ExceptHandler) and node.name is not None:
        held |= {node.name}
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.Module):
        held = _bound(node, held)
    if isinstance(node, ast.Call) and _logs(node.func):
        for each in (each for given in node.args for each in _taken(given)):
            if _raised(each) or (isinstance(each, ast.Name) and each.id in held):
                named = ast.unparse(each)
                yield each.lineno, each.col_offset, (
                    f"logs `{named}` itself, which the record keeps with every caller's frame; log its text, "
                    f"`str({named})`")
        traced = [each.value for each in node.keywords if each.arg == "exc_info"]
        for each in [*traced, *([node.func] if scopes.last(node.func) == "exception" else ())]:
            yield each.lineno, each.col_offset, (
                "logs a traceback, which the record keeps with every caller's frame; log its text, "
                "`dew.telemetry.records.traceback_text`")
    if isinstance(node, ast.If):
        within, without = _told(node.test)
        yield from logged(node.test, held)
        for branch, told in ((node.body, within), (node.orelse, without)):
            for child in branch:
                yield from logged(child, held | told)
        return
    for child in ast.iter_child_nodes(node):
        yield from logged(child, held)


def _bound(scope: ast.FunctionDef | ast.AsyncFunctionDef | ast.Module, held: frozenset[str]
           ) -> frozenset[str]:
    """The names that hold an exception in `scope`: `held` around it but for its own arguments, and those it
    annotates as one or binds to what an `exception()` returns."""
    if not isinstance(scope, ast.Module):
        given = scopes.arguments(scope)
        held = held - {each.arg for each in given} | {each.arg for each in given if _excepts(each.annotation)}
    for node in scopes.own(scope):
        if isinstance(node, ast.AnnAssign) and _excepts(node.annotation):
            held |= _names(node.target)
        elif isinstance(node, ast.Assign | ast.NamedExpr) and _raised(node.value):
            held = held.union(*map(_names, node.targets if isinstance(node, ast.Assign) else [node.target]))
    return held


def _told(test: ast.expr) -> tuple[frozenset[str], frozenset[str]]:
    """The names `test` tells, by an `isinstance`, are one of Python's exceptions: where it holds, and where
    it does not."""
    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        within, without = _told(test.operand)
        return without, within
    if isinstance(test, ast.BoolOp):
        within, without = zip(*map(_told, test.values), strict=True)
        if isinstance(test.op, ast.And):
            return frozenset().union(*within), frozenset.intersection(*without)
        return frozenset.intersection(*within), frozenset().union(*without)
    if isinstance(test, ast.Call) and scopes.called(test) == "isinstance" and _excepts(test.args[-1]):
        return _names(test.args[0]), frozenset()
    return frozenset(), frozenset()


def _names(target: ast.expr) -> frozenset[str]:
    """The name `target` is or binds, none for anything else."""
    named = target.target if isinstance(target, ast.NamedExpr) else target
    return frozenset({named.id} if isinstance(named, ast.Name) else ())


def _excepts(kind: ast.expr | None) -> bool:
    """Whether `kind` is one of Python's exception classes, or a union or tuple with one."""
    if isinstance(kind, ast.BinOp):
        return _excepts(kind.left) or _excepts(kind.right)
    if isinstance(kind, ast.Tuple):
        return any(map(_excepts, kind.elts))
    return isinstance(kind, ast.Name) and kind.id in EXCEPTIONS


def _raised(node: ast.expr) -> bool:
    """Whether `node` asks an object for its exception (a future's `exception()`)."""
    return (isinstance(node, ast.Call) and scopes.called(node) == "exception" and not node.args
            and not _logs(node.func))


def _logs(called: ast.expr) -> bool:
    return isinstance(called, ast.Attribute) and called.attr in LEVELS and (
        "log" in scopes.last(called.value).lower() or scopes.called(called.value) == "getLogger")


def _taken(given: ast.expr) -> Iterator[ast.expr]:
    """What the argument `given` may be: itself, or either side of a choice."""
    if isinstance(given, ast.IfExp):
        yield from (*_taken(given.body), *_taken(given.orelse))
    elif isinstance(given, ast.BoolOp):
        for each in given.values:
            yield from _taken(each)
    else:
        yield given
