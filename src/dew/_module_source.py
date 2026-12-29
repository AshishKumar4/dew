"""What the file of a user's module says of it, read without running it (`Source`): what the statements at its
top bind each name to, the names its code reads of modules, and what of Python's it uses, by which a
statement of code that imports it (`dew._imported`) holds what it runs."""

from __future__ import annotations

import ast
import builtins
import collections
import dis
import types
from collections.abc import Callable, Collection, Mapping
from typing import NamedTuple

OF_PYTHON = frozenset({"__annotate__", "__annotations__", "__builtins__", "__cached__",
                       "__conditional_annotations__", "__doc__", "__file__", "__loader__", "__name__",
                       "__package__", "__path__", "__spec__"})
"""What Python itself sets on a module."""

_PLAIN = (str, bytes, int, float, complex, bool, type(None), type(...))
"""The kinds of a literal's values, each told by Python's own `repr`."""

_READS = frozenset({"LOAD_NAME", "LOAD_GLOBAL", "LOAD_ATTR", "LOAD_METHOD", "LOAD_FROM_DICT_OR_GLOBALS",
                    "IMPORT_FROM"})
"""The instructions that load a name of a module."""

_LOOKS = {"builtins.getattr": slice(1, 2), "builtins.hasattr": slice(1, 2),
          "inspect.getattr_static": slice(1, 2), "operator.attrgetter": slice(None),
          "operator.methodcaller": slice(1), "?.__getattribute__": slice(None)}
"""What looks an attribute up by a name it is handed, by its full name (`_Uses`), each with where among its
arguments the names stand."""

_UNSAID = frozenset({*_LOOKS, "builtins.dir", "builtins.eval", "builtins.exec", "builtins.globals",
                     "builtins.vars", "inspect.getmembers", "inspect.getmembers_static", "?.__dict__"})
"""What reads a module's names without saying which."""

_LASTS = {name.rpartition(".")[2]: name for name in _UNSAID}
"""Each of `_UNSAID` by its last name alone."""


class Asked(NamedTuple):
    """What a module's source hands on, or calls, by its full name (`_Uses`): called, with what each of its
    arguments is, the string a literal states or None; None where it is handed on, or its arguments are not
    told one by one."""

    name: str
    given: tuple[str | None, ...] | None

type _Scope = ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda


class Taken(NamedTuple):
    """What an import statement binds a name to: the module `module`, or the `name` it takes from that."""

    module: str
    name: str | None


class Defined(NamedTuple):
    """The function a statement defines: its first line, whether it is `plain`, undecorated, and what its
    defaults state, by position and by name."""

    line: int
    plain: bool
    defaults: tuple[ast.expr, ...]
    by_name: Mapping[str, ast.expr]


class Computed(NamedTuple):
    """A value a statement computes, which its file does not state."""


type Bound = Defined | Computed | ast.expr | Taken


class Source(NamedTuple):
    """A module's file: its bytes, its code (None where Python compiles none), what the statements at its top
    bind each name to that is bound there once (a function, an expression, or what an import takes), the names
    its code reads of a module (`names`), what it `uses` of other modules, by their full names (`_Uses`), and
    what of those it `asks`, handing it on or calling it."""

    held: bytes
    code: types.CodeType | None
    bound: Mapping[str, Bound]
    reads: frozenset[str]
    uses: frozenset[str]
    asks: frozenset[Asked]

    def may_use(self, known: Collection[str]) -> bool:
        """Whether it uses one of `known`, each by its full name, or what may be one."""
        told = [each.rpartition(".") for each in known]
        return not self.uses.isdisjoint({*known, *(f"?.{name}" for _, _, name in told),
                                         *(f"{module}.*" for module, _, _ in told)})


def looked_up(asked: Asked) -> frozenset[str]:
    """The names that what is `asked`, by the full name of its origin, reads of a module: those its literals
    state, where it looks one up by them (`_LOOKS`); any (`*`), where they do not, or it is another of
    `_UNSAID`; and none of anything else. One whose last name alone is told may be any of that name, and every
    name of a module (`.*`) each of them."""
    module, _, last = asked.name.rpartition(".")
    name = _LASTS.get(last, asked.name) if module == "?" else asked.name
    if last == "*":
        return frozenset({"*"} if any(each.startswith(f"{module}.") for each in _UNSAID) else ())
    if name not in _UNSAID:
        return frozenset()
    by = asked.given[_LOOKS[name]] if name in _LOOKS and asked.given is not None else ()
    said = [part for each in by if each is not None for part in each.split(".")]
    return frozenset(said) if by and None not in by else frozenset({"*"})


def read(held: bytes, path: str, named: Callable[[str, int], str | None]) -> Source:
    """The module of the bytes `held`, from the file `path`, whose imports name the modules `named` gives of a
    name and how many packages up it starts."""
    try:
        tree = ast.parse(held, path)
        code = compile(tree, path, "exec", dont_inherit=True)
    except (SyntaxError, ValueError):
        return Source(held, None, {}, frozenset(), frozenset(), frozenset())
    times = collections.Counter(step.argval for step in dis.get_instructions(code)
                                if step.opname in ("STORE_NAME", "STORE_GLOBAL", "DELETE_NAME"))
    bound = {name: said for name, said in _bound(tree, named).items() if times[name] == 1}
    using = _Uses(bound, times.keys(), {id(node) for node in tree.body}, named)
    using.visit(tree)
    return Source(held, code, bound, names(code), frozenset(using.found), frozenset(using.asked))


def _bound(tree: ast.Module, named: Callable[[str, int], str | None]) -> dict[str, Bound]:
    """What the statements at the top of `tree` bind each name to, by the last that does."""
    found: dict[str, Bound] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            takes = node.args
            found[node.name] = Defined(node.lineno, not node.decorator_list, tuple(takes.defaults), {
                each.arg: default for each, default in zip(takes.kwonlyargs, takes.kw_defaults, strict=True)
                if default is not None})
        elif isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            # Kept as long as its file reads so (`dew._imported`): a literal alone, not what it computes.
            said = node.value if _states(node.value) else Computed()
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                if isinstance(target, ast.Name):
                    found[target.id] = said
        elif isinstance(node, ast.Import):
            for each in node.names:
                top = each.name.partition(".")[0]
                found[each.asname or top] = Taken(each.name if each.asname else top, None)
        elif isinstance(node, ast.ImportFrom) and (
                module := named(node.module or "", node.level)) is not None:
            found |= {each.asname or each.name: Taken(module, each.name) for each in node.names}
    return found


def _states(node: ast.expr) -> bool:
    """Whether the expression `node` is a literal."""
    try:
        ast.literal_eval(node)
    except ValueError:
        return False
    return True


def names(code: types.CodeType) -> frozenset[str]:
    """The names `code`, and the code nested in it, may read of a module: each it loads but its own locals',
    and each a string it holds is (`getattr(config, "factor")`, `attrgetter("config.factor")`); not those by
    which Python itself keeps the annotations a module's or a class's body writes."""
    found = {step.argval for step in dis.get_instructions(code)
             if step.opname in _READS and not (step.opname == "LOAD_NAME" and step.argval in OF_PYTHON)}
    within = [constant for constant in code.co_consts if isinstance(constant, types.CodeType)]
    # A class's body, and the code that makes the class of it, hold its name, which reads nothing.
    own = {code.co_qualname, *(each.co_name for each in within)}
    for constant in code.co_consts:
        found |= ({*constant} if isinstance(constant, tuple) else {constant}) - own
    return frozenset(part for name in found if isinstance(name, str) for part in name.split(".")).union(
        *map(names, within))


class _Uses(ast.NodeVisitor):
    """What a module's source uses of other modules (`found`), each by its full name (`typing.get_type_hints`,
    `builtins.vars`), or by its last alone, `?.` before it, where what holds it is not told, or it is one
    Python keeps for itself (`__dict__`); and what of it the source hands on or calls (`asked`), which its
    origin says may read a name of a module (`looked_up`). A name is what binds it: a function's own local,
    told where it is bound; what the module's top binds it to (`bound`); and Python's, where nothing there
    does (`stored`). What an import binds anywhere but in a statement at the `top` is handed on there, whose
    name no other statement is told by."""

    def __init__(self, bound: Mapping[str, Bound], stored: Collection[str], top: Collection[int],
                 named: Callable[[str, int], str | None]):
        self.bound, self.stored, self.top, self.named = bound, stored, top, named
        self.found: set[str] = set()
        self.asked: set[Asked] = set()
        self.local: frozenset[str] = frozenset()

    def used(self, node: ast.expr) -> str | None:
        """The full name of what `node` reads, None of a value of the module's own."""
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return f"?.{node.attr}"
            held = self.used(node.value)
            return f"?.{node.attr}" if held is None or held.startswith("?") else f"{held}.{node.attr}"
        if not isinstance(node, ast.Name) or node.id in self.local:
            return None
        said = self.bound.get(node.id)
        if isinstance(said, Taken):
            return said.module if said.name is None else f"{said.module}.{said.name}"
        if said is not None:
            return None
        python = node.id not in self.stored and node.id in vars(builtins) and node.id not in OF_PYTHON
        return f"builtins.{node.id}" if python else f"?.{node.id}"

    def reads(self, node: ast.expr, given: tuple[str | None, ...] | None = None) -> None:
        """What `node`, a name or an attribute, uses, handed on or called with `given` (`Asked`)."""
        if (name := self.used(node)) is not None:
            self.found.add(name)
            self.asked.add(Asked(name, given))

    def visit_Call(self, node: ast.Call) -> None:
        name = self.used(node.func)
        if name is None:
            self.visit(node.func)
        else:
            self.reads(node.func, None if any(isinstance(each, ast.Starred) for each in node.args) else tuple(
                str(each.value) if isinstance(each, ast.Constant) else None for each in node.args))
            if isinstance(node.func, ast.Attribute):
                self.visit(node.func.value)
        for each in (*node.args, *(by.value for by in node.keywords)):
            # An import's own `globals()` says where a relative one starts, and reads no name.
            if not (name == "builtins.__import__" and isinstance(each, ast.Call)
                    and self.used(each.func) in ("builtins.globals", "builtins.locals")):
                self.visit(each)

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load):
            self.reads(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.reads(node)
        self.visit(node.value)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if (module := self.named(node.module or "", node.level)) is None:
            return
        taken = {f"{module}.{each.name}" for each in node.names}
        self.found |= taken
        self.asked |= {Asked(name, None) for name in taken if id(node) not in self.top or name.endswith(".*")}

    def function(self, node: _Scope) -> None:
        args = node.args
        for each in (*args.defaults, *filter(None, args.kw_defaults),
                     *([] if isinstance(node, ast.Lambda) else node.decorator_list)):
            self.visit(each)
        outer, (own, declared) = self.local, _locals(node)
        self.local = self.local - declared | own
        for each in [node.body] if isinstance(node, ast.Lambda) else node.body:
            self.visit(each)
        self.local = outer

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = function


def _locals(node: _Scope) -> tuple[frozenset[str], frozenset[str]]:
    """The names a function takes and those its body binds, each its own local; and those it declares the
    module's (`global`)."""
    args = node.args
    bound = {each.arg for each in (*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg)
             if each is not None}
    outside: set[str] = set()
    declared: set[str] = set()
    left: list[ast.AST] = [] if isinstance(node, ast.Lambda) else [*node.body]
    while left:
        each = left.pop()
        if isinstance(each, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            bound.add(each.name)
        elif isinstance(each, ast.comprehension):
            left += [each.iter, *each.ifs]
        elif not isinstance(each, ast.Lambda):
            if isinstance(each, ast.Name) and not isinstance(each.ctx, ast.Load):
                bound.add(each.id)
            elif isinstance(each, ast.Import | ast.ImportFrom):
                bound |= {by.asname or by.name.partition(".")[0] for by in each.names}
            elif isinstance(each, ast.ExceptHandler | ast.MatchAs | ast.MatchStar) and each.name:
                bound.add(each.name)
            elif isinstance(each, ast.MatchMapping) and each.rest:
                bound.add(each.rest)
            elif isinstance(each, ast.Global | ast.Nonlocal):
                outside |= {*each.names}
                declared |= {*each.names} if isinstance(each, ast.Global) else set()
            left += ast.iter_child_nodes(each)
    return frozenset(bound - outside), frozenset(declared)


def defines(source: Source, name: str, held, module: types.ModuleType) -> bool:
    """Whether `held`, the attribute `name` of the loaded `module` of the file `source`, is what a statement
    at its top makes: the function it defines, undecorated, with literals for its defaults, or the literal it
    assigns."""
    said = source.bound.get(name)
    if not isinstance(said, Defined):
        return isinstance(said, ast.expr) and _literal(said, held)
    if (source.code is None or type(held) is not types.FunctionType or not said.plain or vars(held)
            or held.__globals__ is not vars(module) or held.__closure__ or held.__code__ not in [
                each for each in source.code.co_consts if isinstance(each, types.CodeType)
                and (each.co_name, each.co_firstlineno) == (name, said.line)]):
        return False
    defaults, by_name = held.__defaults__ or (), held.__kwdefaults__ or {}
    return (len(defaults) == len(said.defaults) and by_name.keys() == said.by_name.keys()
            and all(map(_literal, said.defaults, defaults))
            and all(_literal(default, by_name[each]) for each, default in said.by_name.items()))


def _literal(said: ast.expr, held) -> bool:
    """Whether `held` is what the expression `said` states, a literal."""
    try:
        return _alike(ast.literal_eval(said), held)
    except ValueError:
        return False


def _alike(said, held) -> bool:
    """Whether `held` is the literal `said`, told by no code of the user's."""
    if type(said) is not type(held):
        return False
    if isinstance(said, dict):
        return _alike([*said], [*held]) and _alike([*said.values()], [*held.values()])
    if isinstance(said, tuple | list):
        return len(said) == len(held) and all(map(_alike, said, held))
    if isinstance(said, set):
        return all(type(each) in _PLAIN for each in held) and {*map(repr, said)} == {*map(repr, held)}
    return type(said) in _PLAIN and repr(said) == repr(held)
