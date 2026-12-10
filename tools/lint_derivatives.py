"""SLOP028's reading of a file, for tools/lint_slop.py: every custom derivative of the package's source
declares, at its seam, the contract that holds it (rows 4411, 4450). A seam is a function a maker
decorates (JAX's custom_jvp and custom_vjp, Dew's declaring functions of `dew.nn.derivatives`,
`derivatives.linear_tangent`, as a decorator or within functools.partial), or any call of a maker
outside a decorator list, assigned, returned, called at once or passed on; its contract is
`contracted(test)` of `dew.nn.derivatives`, a decorator of the function or the call wrapping the
making call, or, for the binder (`bind`), its `Statement`'s contract (the statement written as the call's
first argument; a primitive's `bind` is no maker), `test` the name of exactly one test function of
tests/test_contracts_*.py (`contract_support.assert_contract`: every order finite against its float64
truth and an independent plain formula). Blind spots: a derivative made through a name bound to a maker,
or by a function of the file's own that returns one.
"""

from __future__ import annotations

import ast
import collections
import functools
from collections.abc import Iterator, Mapping
from pathlib import Path

from tools import lint_scopes as scopes

DERIVATIVE_MAKERS = frozenset({"custom_jvp", "custom_vjp", "surrogate", "declared_derivative",
                               "declared_tangent", "linear_tangent", "bind"})
"""What makes a custom derivative (SLOP028): JAX's own, and Dew's (`dew.nn.derivatives`; a declaring builder's
kind its first argument; `derivatives.linear_tangent`, whose call makes one), as a decorator, a call, or
within functools.partial."""

def _maker_of(node: ast.expr, statements: Mapping[str, ast.Call], given: tuple = ()) -> str | None:
    """The custom derivative `node`, a decorator or a call, makes (`DERIVATIVE_MAKERS`), or None: a
    declaring builder's with the kind its first argument constructs (`declared_derivative:Surrogate`), as
    the algebra pass reads it (docs/design/algebra.md §1.3); `given`, a partial's arguments past the
    function; `statements`, the module's named binder statements (`_statements`)."""
    if isinstance(node, ast.Call):
        name = scopes.last(node.func)
        if name == "partial" and node.args:
            return _maker_of(node.args[0], statements, tuple(node.args[1:]))
        if name == "bind":
            # The binder's call states its statement, in place or by a name the module binds to one; a
            # primitive's `bind` is no maker.
            return "bind" if _statement(node, statements) is not None else None
        if name in ("declared_derivative", "declared_tangent"):
            return _maker_of(node.func, statements, tuple(node.args))
        return _maker_of(node.func, statements)
    name = scopes.last(node)
    if name == "bind":
        return None
    if name in ("declared_derivative", "declared_tangent"):
        kind = given[0] if given else None
        return f"{name}:{scopes.called(kind) or None}"
    return name if name in DERIVATIVE_MAKERS - {"linear_tangent"} else None


def _statement(call: ast.Call, statements: Mapping[str, ast.Call]) -> ast.Call | None:
    """The binder's statement, the first argument of the call `call`: a `Statement(...)` written there or a
    name the module binds to one (`statements`); None for any other."""
    first = call.args[0] if call.args else None
    if isinstance(first, ast.Name):
        first = statements.get(first.id)
    return first if isinstance(first, ast.Call) and scopes.last(first.func) == "Statement" else None


def _statements(tree: ast.Module) -> dict[str, ast.Call]:
    """The names `tree` binds to a binder's statement at its top level (`NAME = Statement(...)`)."""
    return {node.targets[0].id: node.value for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Call)
            and scopes.last(node.value.func) == "Statement"}


def derivative_seams(relative: str, tree: ast.Module
                     ) -> Iterator[tuple[str, str, ast.stmt | ast.expr, ast.Call | None]]:
    """`relative`'s custom derivatives: each seam's `relative::qualified name`, what makes it, the node to
    report, and its declaration (`contracted(...)`), if any. A seam is a function a maker decorates, its
    declaration a decorator beside it, or any call of a maker elsewhere (`DERIVATIVE_MAKERS`: assigned,
    returned, called at once or passed on), its declaration the call wrapping it; an assigned one is named
    by its name, any other by its maker within its scope."""
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}
    statements = _statements(tree)
    decorators = {id(decorator) for node in ast.walk(tree)
                  if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                  for decorator in node.decorator_list}

    def declared(node: ast.expr) -> ast.Call | None:
        """The `contracted(...)` call wrapping the call `node` (`contracted(...)(node)`), if any; a
        binder's call its statement's (`Statement(test, ...)` its first argument)."""
        if isinstance(node, ast.Call) and (statement := _statement(node, statements)) is not None:
            test = statement.args[:1] or [word.value for word in statement.keywords if word.arg == "contract"]
            return ast.Call(func=statement.func, args=test, keywords=[])
        outer = parents.get(node)
        if (isinstance(outer, ast.Call) and outer.args == [node] and isinstance(outer.func, ast.Call)
                and scopes.last(outer.func.func) == "contracted"):
            return outer.func
        return None

    def made(call: ast.Call) -> str | None:
        """What the call `call` itself makes, a maker named by its function (a call of a call's result is
        the inner call's)."""
        holder = parents.get(call)
        if (isinstance(call.func, ast.Call) or id(call) in decorators
                or (isinstance(holder, ast.Call) and holder.args[:1] == [call]
                    and scopes.last(holder.func) == "partial" and _maker_of(holder, statements) is not None)):
            # A maker the partial around it stands for is the partial's: the outer call is the one seam.
            return None
        return "linear_tangent" if scopes.last(call.func) == "linear_tangent" else _maker_of(call, statements)

    def named(call: ast.Call, scope: list[str], maker: str) -> str:
        """`call`'s seam name: the name its result is assigned to, through a contract wrapping it or a call
        of its result (a partial's), else its maker within `scope`."""
        holder = parents.get(call)
        if declared(call) is not None and _statement(call, statements) is None:
            holder = parents.get(holder) if holder is not None else None
        while isinstance(holder, ast.Call) and holder.func is call:
            call, holder = holder, parents.get(holder)
        target = (holder.targets[0] if isinstance(holder, ast.Assign) and len(holder.targets) == 1
                  else holder.target if isinstance(holder, ast.AnnAssign) else None)
        return ".".join([*scope, target.id if isinstance(target, ast.Name) else maker.split(":")[0]])

    def walk(node: ast.AST, scope: list[str]
             ) -> Iterator[tuple[str, str, ast.stmt | ast.expr, ast.Call | None]]:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if not isinstance(child, ast.ClassDef):
                    makers = [maker for decorator in child.decorator_list
                              if (maker := _maker_of(decorator, statements))]
                    if makers:
                        contract = next((decorator for decorator in child.decorator_list
                                         if isinstance(decorator, ast.Call)
                                         and scopes.last(decorator.func) == "contracted"), None)
                        yield ".".join([*scope, child.name]), makers[0], child, contract
                yield from walk(child, [*scope, child.name])
                continue
            if isinstance(child, ast.Call) and (maker := made(child)):
                holder = parents.get(child)
                node_ = holder if isinstance(holder, (ast.Assign, ast.AnnAssign)) else child
                yield named(child, scope, maker), maker, node_, declared(child)
            yield from walk(child, scope)

    for name, maker, node, contract in walk(tree, []):
        yield f"{relative}::{name}", maker, node, contract


def contract_tests(checkout: Path) -> collections.Counter[str]:
    """The test functions of `checkout`'s tests/test_contracts_*.py, each the holder of a contract, with
    how many files define each name (a seam's contract names one alone), read once a version of the files
    (each file's modification time), whichever tree it lints."""
    files = sorted((checkout / "tests").glob("test_contracts_*.py"))
    return _contract_tests(tuple((path, path.stat().st_mtime_ns) for path in files))


@functools.cache
def _contract_tests(files: tuple[tuple[Path, int], ...]) -> collections.Counter[str]:
    return collections.Counter(node.name for path, _ in files for node in ast.parse(path.read_text()).body
                               if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"))


def missing(relative: str, tree: ast.Module, checkout: Path) -> Iterator[tuple[int, int, str]]:
    """SLOP028's findings in `relative` (`tree`), each `(line, column, message)`: a custom derivative with
    no contract at its seam, or one naming other than one test function of `checkout`'s
    tests/test_contracts_*.py."""
    for seam, maker, node, contract in derivative_seams(relative, tree):
        where = (node.lineno, node.col_offset + 1)
        name = seam.split("::")[1]
        if contract is None:
            yield (*where, f"{name} ({maker}) makes a custom derivative with no contract: declare "
                           "`contracted(test)` of dew.nn.derivatives at it")
            continue
        named = [argument.value for argument in contract.args
                 if isinstance(argument, ast.Constant) and isinstance(argument.value, str)]
        if len(named) != 1 or len(contract.args) != 1 or contract_tests(checkout)[named[0]] != 1:
            yield (*where, f"{name}'s contract names {named}, not one test function of "
                           "tests/test_contracts_*.py")
