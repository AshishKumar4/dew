"""The modules of a source tree a module's code can import (`Walk`), read from its source, none imported:
every import statement, a function's own and a class body's among them, but not those of a top-level `if
TYPE_CHECKING:`, which never runs; each parent package's `__init__`; each `import_module` of a name its code
states; each name read from a lazily exporting package (`_EXPORTS`, `_NAMED`, `_SUBMODULES`:
`dew._exports`), resolved to the module that defines it through each package that exports it in turn, or
the package's whole table where its code holds the package as a value; and each dynamic import site, an
import by a name its code computes, named `module:function:expression`. The one reader of a lazy package's
`_EXPORTS` (`exported`) and of the imports a module's run executes: `dew._code` keys records on it,
tools/lint_layers.py holds Dew's layers by it, tools/gen_exports.py writes a lazy package's blocks from it.
It reads the standard library alone, so a tool loads it by its path without importing Dew."""

import ast
import contextlib
import itertools
import re
import threading
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence

_IMPORTERS = frozenset({"import_module", "__import__"})
_LOADERS = frozenset({"spec_from_file_location", "exec_module", "run_path", "run_module"})
_SPECIAL = frozenset({"sys", "importlib", "builtins"})
_SCAN_NAMES = _IMPORTERS | _LOADERS | {"getattr"}
_NON_ASCII_RUN = re.compile(rb"[\x80-\xff]+")
_LINE_BREAK = re.compile(rb"\r\n|\r|\n")
_LEAF_FIELDS = frozenset({
    "ctx", "op", "ops", "id", "attr", "arg", "name", "names", "module", "level",
    "is_async", "conversion", "type_ignores", "kind", "rest", "kwd_attrs",
})
_CHILD_FIELDS: dict[type[ast.AST], tuple[str, ...]] = {}

type SeededModule = tuple[frozenset[str], tuple[str, ...], frozenset[str], tuple[str, ...]]


def _child_fields(kind: type[ast.AST]) -> tuple[str, ...]:
    """The fields of AST node class `kind` that can hold child nodes, in reverse order for LIFO DFS."""
    fields = _CHILD_FIELDS.get(kind)
    if fields is None:
        fields = () if kind is ast.Constant else tuple(
            field for field in reversed(kind._fields) if field not in _LEAF_FIELDS
        )
        _CHILD_FIELDS[kind] = fields
    return fields


def _push_children(stack: list[ast.AST], node: ast.AST) -> None:
    """Push `node`'s child AST nodes onto `stack` in reverse field order for LIFO pre-order traversal."""
    for field in _child_fields(type(node)):
        value = getattr(node, field, None)
        if isinstance(value, list):
            stack.extend(child for child in reversed(value) if isinstance(child, ast.AST))
        elif isinstance(value, ast.AST):
            stack.append(value)


def _has_coding_declaration(raw: bytes) -> bool:
    """Whether lines 1-2 (split on LF, CRLF, or bare CR) hold a candidate coding declaration."""
    return b"coding" in raw and any(b"coding" in line for line in _LINE_BREAK.split(raw, 2)[:2])


def _ascii_identifiers(raw: bytes) -> bool:
    """Whether Python decodes `raw` as UTF-8 and `raw` holds no non-ASCII identifier character (UTF-8
    punctuation in comments or docstrings still counts as ASCII-only identifiers), so neither a source
    coding declaration nor Unicode NFKC can spell an ASCII keyword or importer name differently."""
    if _has_coding_declaration(raw) or raw.startswith(b"\xef\xbb\xbf"):
        return False
    if raw.isascii():
        return True
    try:
        for run in _NON_ASCII_RUN.findall(raw):
            for ch in run.decode("utf-8"):
                if ("a" + ch).isidentifier():
                    return False
        return True
    except UnicodeDecodeError:
        return False


class Walk:
    """A source tree's import closures: `files`, each of its modules' file by name (a package's its
    `__init__.py`), `read`, a module's source, `selected`, each dynamic site a literal table of its module
    resolves (`module:function:expression` to the table's name, whose dotted names it imports), and optional
    `packages`, the top-level package names `files` can hold (lookup of any other top-level name is skipped).
    Each name looked up in `files` is kept as the footprint of the module whose imports it was reading
    (`footprint`)."""

    def __init__(self, files: Mapping[str, str], read: Callable[[str], bytes],
                 selected: Mapping[str, str] | None = None,
                 packages: Collection[str] | None = None):
        self.files, self.read, self.selected = files, read, dict(selected or {})
        self._packages = None if packages is None else frozenset(packages)
        self._parsed: dict[str, ast.Module] = {}
        self._trees: dict[str, ast.Module] = {}
        self._sources: dict[str, bytes] = {}
        self._tables: dict[str, dict[str, str] | None] = {}
        # The packages a closure's walk read the imports of and holds the trees of until their lazy tables are
        # read (`_traverse`, `table`).
        self._tables_unread: set[str] = set()
        self._table_is_package: dict[str, bool] = {}
        # Each module's summary (its imports, sites, lookups and tables read) by the code its walk passes
        # through none of (`apart`) and its name: one read past no excluded package's table is every scope's.
        self._summaries: dict[tuple[tuple[str, ...], str], SeededModule] = {}
        self._walked_own: set[tuple[tuple[str, ...], str]] = set()
        self._apart: tuple[str, ...] = ()
        self._table_looked: dict[str, frozenset[str]] = {}
        self._looking: list[set[str]] = []
        self._using_tables: list[list[str]] = []
        self._seed: Callable[[str], SeededModule | None] | None = None
        # One closure walked at a time: its lookups land in the footprints of the modules it reads alone.
        self._walking = threading.RLock()

    def _may_belong(self, module: str) -> bool:
        return self._packages is None or module.partition(".")[0] in self._packages

    def _found(self, name: str) -> str | None:
        """`name`'s file in `files`, the lookup kept in each footprint being read (`imports`, `table`)."""
        if not self._may_belong(name):
            return None
        for footprint in self._looking:
            footprint.add(name)
        return self.files.get(name)

    def holds(self, module: str) -> bool:
        return self._found(module) is not None

    def is_package(self, module: str) -> bool:
        return (self._found(module) or "").endswith("__init__.py")

    def ours(self, module: str) -> set[str]:
        """`module` and each package above it, those the tree holds alone: what importing it runs."""
        if not self._may_belong(module):
            return set()
        parts = module.split(".")
        prefixes = (".".join(parts[:end]) for end in range(1, len(parts) + 1))
        return {name for name in prefixes if self.holds(name)}

    def footprint(self, modules: Iterable[str], apart: tuple[str, ...] = ()) -> frozenset[str]:
        """The names the walk looked up in `files` reading the imports of `modules` (`imports`), each walked
        apart from the code `apart` names (`closure`): what a closure of them depends on of the tree beyond
        their own files, so a closure kept for later is held to those lookups alone, not to every lookup the
        process made (`dew._code`'s `_sound`)."""
        with self._walking:
            return frozenset().union(*(self._summary_required(apart, module)[2] for module in modules))

    def module_entry(self, module: str, apart: tuple[str, ...] = ()
                     ) -> tuple[list[str], list[str], list[str], list[str]]:
        """A walked `module`'s cached summary, walked apart from the code `apart` names (`closure`): imported
        modules, dynamic sites, looked-up names, and lazy packages whose tables it queried (in first-read
        order)."""
        with self._walking:
            imported, sites, looked, tables_used = self._summary_required(apart, module)
            return sorted(imported), list(sites), sorted(looked), list(tables_used)

    def _summary_required(self, apart: tuple[str, ...], module: str) -> SeededModule:
        found = self._summary_for(apart, module)
        if found is None:
            raise KeyError((apart, module))
        return found

    @contextlib.contextmanager
    def seeding(self, seed: Callable[[str], SeededModule | None]) -> Iterator[None]:
        """Consult `seed(module)` before parsing a module while inside this block, under `self._walking`."""
        with self._walking:
            previous = self._seed
            self._seed = seed
            try:
                yield
            finally:
                self._seed = previous

    def _summary_for(self, apart: tuple[str, ...], module: str, *, own_only: bool = False
                     ) -> SeededModule | None:
        key = (apart, module)
        if (held := self._summaries.get(key)) is not None and (not own_only or key in self._walked_own):
            return held
        whole_key = ((), module)
        if (apart and (whole := self._summaries.get(whole_key)) is not None
                and (not own_only or whole_key in self._walked_own)
                and not any(beneath(package, apart) for package in whole[3])):
            return whole
        return None

    def _traverse(
        self,
        roots: Sequence[str],
        apart: tuple[str, ...],
        resolve: Callable[[str], tuple[frozenset[str], tuple[str, ...]] | None],
        *,
        release_ast: bool,
    ) -> tuple[frozenset[str], tuple[str, ...]] | None:
        seen: set[str] = set()
        sites: set[str] = set()
        pending = [root for root in roots if not beneath(root, apart)]
        while pending:
            module = pending.pop()
            if module in seen:
                continue
            resolved_mod = resolve(module)
            if resolved_mod is None:
                return None
            seen.add(module)
            imported, found = resolved_mod
            sites.update(found)
            pending.extend(name for name in imported - seen if not beneath(name, apart))
            # A package's tree is held until its lazy table is read (`table`, which lets it go then), which
            # a module the walk reaches after it may ask: let go before, it was parsed again, so the walk's
            # parses hung on the order it reached its modules, a set's iteration (the hash seed, row 21654).
            if not release_ast:
                continue
            if module in self._tables or not self.files.get(module, "").endswith("__init__.py"):
                self._release(module)
            else:
                self._tables_unread.add(module)
        return frozenset(seen), tuple(sorted(sites))

    def _release(self, module: str) -> None:
        """Let `module`'s syntax tree go, its parse and its source with it: a walk holds none past what it
        still reads of it (`_traverse`, `table`)."""
        self._parsed.pop(module, None)
        self._trees.pop(module, None)
        self._sources.pop(module, None)

    def cached_closure(self, roots: Sequence[str], apart: tuple[str, ...] = ()
                       ) -> tuple[frozenset[str], tuple[str, ...]] | None:
        """Return `(modules, sites)` purely from summaries parsed by this process's own AST walk via the
        canonical traversal (never cross-hydrating unverified disk summaries across roots), else `None`."""
        with self._walking:
            if any(not self.holds(root) for root in roots):
                return None
            return self._traverse(
                roots, apart,
                lambda module: (None if (summary := self._summary_for(apart, module, own_only=True)) is None
                                else summary[:2]),
                release_ast=False,
            )

    def parsed(self, module: str) -> ast.Module:
        """`module`'s whole tree, its TYPE_CHECKING blocks among it, parsed once a walk: what a type checker
        reads of it (tools/lint_layers.py's named imports), and what `tree` prunes."""
        parsed = self._parsed.get(module)
        if parsed is None:
            raw = self.read(module)
            self._sources[module] = raw
            parsed = self._parsed[module] = ast.parse(raw, self._found(module) or module)
        return parsed

    def tree(self, module: str) -> ast.Module:
        """`module`'s tree as its run executes it: `parsed`, its top-level TYPE_CHECKING blocks pruned
        (`running`)."""
        tree = self._trees.get(module)
        if tree is None:
            whole = self.parsed(module)
            pruned = list(_running(whole, whole.body, self._sources.get(module)))
            tree = self._trees[module] = ast.Module(body=pruned, type_ignores=whole.type_ignores)
        return tree

    def assigned(self, module: str, name: str) -> ast.expr | None:
        """The value `module` assigns `name` at its top level, None where it assigns none."""
        return assigned(self.tree(module), name)

    def table(self, package: str) -> dict[str, str] | None:
        """The names lazily exporting `package` resolves (`dew._exports`, its own `__getattr__`), each to the
        module that defines it: its `_EXPORTS` (a name to a module), `_NAMED` (a name to a submodule) and
        `_SUBMODULES` (its submodules by name). Empty for a module that exports lazily none; None where a
        table is no literal, which no reading resolves."""
        if package not in self._tables:
            self._looking.append(set())
            try:
                is_pkg = self.is_package(package)
                self._table_is_package[package] = is_pkg
                self._tables[package] = table(self.tree(package), package) if is_pkg else {}
            finally:
                self._table_looked[package] = frozenset(self._looking.pop())
            if package in self._tables_unread:
                # Its imports read already and now its table: the walk reads nothing more of its tree.
                self._tables_unread.discard(package)
                self._release(package)
        # Its lookups each footprint holds, though read once a walk.
        for footprint in self._looking:
            footprint.update(self._table_looked[package])
        if self._table_is_package.get(package):
            for used in self._using_tables:
                if package not in used:
                    used.append(package)
        return self._tables[package]

    def imports(self, module: str) -> tuple[frozenset[str], tuple[str, ...]]:
        """The modules of the tree `module`'s code imports, and its dynamic import sites, read once a walk:
        within a closure walked apart from code (`closure`'s `apart`), none read through an excluded package's
        lazy table nor that table read (`_Imports.attribute`). A summary read past no excluded package's
        table is the same in every scope, so one read whole serves a scope apart where its tables allow."""
        with self._walking:
            apart = self._apart
            key = (apart, module)
            if (held := self._summary_for(apart, module)) is not None:
                self._summaries.setdefault(key, held)
                return held[:2]
            if self._seed is not None and (seeded := self._seed(module)) is not None:
                self._summaries[key] = seeded
                return seeded[:2]
            self._looking.append(set())
            self._using_tables.append([])
            try:
                found = _Imports(self, module)
                # Every binding first, so a name its code reads before the statement that binds it (a
                # function's, read at its call) resolves as after it.
                tree = self.tree(module)
                raw = self._sources.get(module)
                for node in _collect_imports(tree.body):
                    if isinstance(node, ast.Import):
                        found.visit_Import(node)
                    else:
                        found.visit_ImportFrom(node)
                found.scan(tree.body, raw)
            finally:
                looked = frozenset(self._looking.pop())
                tables_used = tuple(self._using_tables.pop())
            summary = (frozenset(found.modules - {module}), tuple(sorted(found.sites)), looked, tables_used)
            self._summaries[key] = summary
            self._walked_own.add(key)
            return summary[:2]

    def closure(self, *roots: str, apart: tuple[str, ...] = ()) -> tuple[frozenset[str], tuple[str, ...]]:
        """The modules `roots` name and their code can import, and the dynamic import sites among them, the
        walk passing through no module `apart` names nor one of a package it names: a module reached only
        through one is no part of it, nor are its sites. A root the tree holds no module of is refused. Each
        module's syntax tree is let go as soon as its imports are read, a package's once its lazy table is
        too, so each is parsed once whatever order the walk reaches them in (and any remaining trees on
        exit), keeping the imports and tables alone: holding every module's tree past the walk left 1.1M AST
        nodes live (3.9 s GC, 18 s exit, row 8420) and thrashed cyclic GC during the walk itself."""
        with self._walking:
            absent = [root for root in roots if not self.holds(root)]
            if absent:
                raise LookupError(f"no module of the tree is named {', '.join(absent)}")
            scope, self._apart = self._apart, apart
            try:
                walked_closure = self._traverse(roots, apart, self.imports, release_ast=True)
                assert walked_closure is not None
                return walked_closure
            finally:
                # Let go however the walk ends, a module changed under it among them (`_Changed`), and a
                # package's whose table no module read.
                self._parsed.clear()
                self._trees.clear()
                self._sources.clear()
                self._tables_unread.clear()
                self._apart = scope


def beneath(module: str, names: Collection[str]) -> bool:
    """Whether `module` is one `names` names or a module of a package it names."""
    return any(module == name or module.startswith(f"{name}.") for name in names)


def resolved(name: str, package: str) -> str:
    """The module a relative `name` (`..sibling`, `.`) names from `package`, the package its module's
    relative imports start from; an absolute `name` itself. The one resolver of a relative import: a `from`
    statement's (`imported_from`), an `import_module`'s, tools/lint_scopes.py's."""
    level = len(name) - len(name.lstrip("."))
    if not level:
        return name
    parts = package.split(".") if package else []
    return ".".join([*parts[:len(parts) - level + 1], *([name[level:]] if name[level:] else [])])


def returned(name: str, found: str, names: Collection[str]) -> str:
    """The module `__import__` of `name`, in full `found`, returns: that module where it takes `names` from it
    (`fromlist`), else the package its `name` starts at, below the one a relative import starts from."""
    return found if names else found[:len(found) - len(name) + len(name.partition(".")[0])]


def imported_from(node: ast.ImportFrom, package: str) -> str:
    """The module a `from` statement reads, a relative one resolved from `package` (`resolved`)."""
    return resolved("." * node.level + (node.module or ""), package)


def assigned(tree: ast.Module, name: str) -> ast.expr | None:
    """The value `tree` assigns `name` at its top level, None where it assigns none."""
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign):
            targets, value = [node.target], node.value
        else:
            continue
        named = any(isinstance(target, ast.Name) and target.id == name for target in targets)
        if named and value is not None:
            return value
    return None


def exported(tree: ast.Module) -> dict[str, str]:
    """A lazy package's `_EXPORTS` read from its `__init__.py`'s tree, the literal dict of each name to the
    absolute module that defines it (`dew._exports.lookup`), or to the package's own module of that name;
    empty where it assigns none; refused (ValueError) where no literal states it. The one reader of the
    declaration: tools/gen_exports.py writes a package's blocks from it, and `Walk` follows the imports a
    lookup of each name runs."""
    value = assigned(tree, "_EXPORTS")
    found = {} if value is None else literal(value)
    if not isinstance(found, dict):
        raise ValueError("_EXPORTS is no literal mapping of names to modules")
    return found


def table(tree: ast.Module, package: str) -> dict[str, str] | None:
    """`Walk.table` of `package`'s `__init__` `tree`."""
    # A table the package's dispatcher reads by any other name, or a dispatcher of its own with no table
    # named here, resolves nothing this walk reads: unreadable.
    lookups = [node.args[1] for node in ast.walk(tree) if isinstance(node, ast.Call) and len(node.args) == 2
               and ast.unparse(node.func).rpartition(".")[2].lstrip("_") == "lookup"]
    top = {name for node in tree.body for name in _binds(node)}
    if any(ast.unparse(each) != "_EXPORTS" for each in lookups) or (
            "__getattr__" in top and not lookups and not {"_NAMED", "_SUBMODULES"} & top):
        return None
    value = assigned(tree, "_EXPORTS")
    names = {} if value is None else literal(value)
    value = assigned(tree, "_NAMED")
    named = {} if value is None else literal(value)
    if not isinstance(names, dict) or not isinstance(named, dict):
        return None
    value = assigned(tree, "_SUBMODULES")
    members = None if value is None else literal(value)
    if value is not None and not isinstance(members, list):
        return None
    return {**names, **{key: f"{package}.{target}" for key, target in named.items()},
            **{member: f"{package}.{member}" for member in members or ()}}


def running(tree: ast.Module, body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """A module's top-level statements that run: an `if TYPE_CHECKING:` (`_guarded`) replaced by its `else`,
    itself so read."""
    yield from _running(tree, body, None)


def _running(tree: ast.Module, body: list[ast.stmt], source: bytes | None) -> Iterator[ast.stmt]:
    """`running`, with optional raw `source` bytes so `_bound_once` can prove a single binding without
    walking every AST node when the guarded identifier appears only at its import and top-level `if`s."""
    tc_uses = typing_uses = 0
    if source is not None:
        pending = list(body)
        while pending:
            stmt = pending.pop()
            if isinstance(stmt, ast.If):
                test = stmt.test
                if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
                    tc_uses += 1
                    pending.extend(stmt.orelse)
                elif (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
                      and isinstance(test.value, ast.Name) and test.value.id == "typing"):
                    typing_uses += 1
                    pending.extend(stmt.orelse)

    def _prune(stmts: list[ast.stmt]) -> Iterator[ast.stmt]:
        for node in stmts:
            if isinstance(node, ast.If) and _guarded(tree, node, source, tc_uses, typing_uses):
                yield from _prune(node.orelse)
            else:
                yield node

    yield from _prune(body)


def _guarded(tree: ast.Module, node: ast.If, source: bytes | None = None,
             tc_uses: int = 0, typing_uses: int = 0) -> bool:
    """Whether `node`, a statement of a module's top level, is an `if TYPE_CHECKING:`, whose body never
    runs: its test `TYPE_CHECKING` as the module imports it from `typing`, or `typing.TYPE_CHECKING` with
    `typing` imported, each bound by that import alone. One nested deeper, or under any other binding, is
    kept whole, both branches read."""
    test = node.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        imported = any(isinstance(each, ast.ImportFrom) and each.module == "typing"
                       and any(alias.name == "TYPE_CHECKING" and alias.asname is None for alias in each.names)
                       for each in tree.body)
        return imported and _bound_once(tree, "TYPE_CHECKING", source, tc_uses)
    if (isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
            and isinstance(test.value, ast.Name) and test.value.id == "typing"):
        imported = any(isinstance(each, ast.Import)
                       and any(alias.name == "typing" and alias.asname is None for alias in each.names)
                       for each in tree.body)
        return imported and _bound_once(tree, "typing", source, typing_uses)
    return False


def _bound_once(tree: ast.Module, target: str, source: bytes | None = None, top_uses: int = 0) -> bool:
    """Whether `target` is bound exactly once anywhere in `tree` (same binding rules as `_bound`)."""
    if source is not None and _ascii_identifiers(source) and source.count(target.encode()) == 1 + top_uses:
        return True
    count = 0
    stack: list[ast.AST] = list(reversed(tree.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Constant, ast.Pass, ast.Break, ast.Continue)):
            continue
        for name in _bound(node):
            if name == target:
                count += 1
                if count > 1:
                    return False
        if isinstance(node, (ast.Name, ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            continue
        _push_children(stack, node)
    return count == 1


def _collect_imports(stmts: list[ast.stmt]) -> list[ast.Import | ast.ImportFrom]:
    """Every `Import` and `ImportFrom` statement reachable under `stmts` in source order (imports are
    statements and cannot appear inside expressions)."""
    found: list[ast.Import | ast.ImportFrom] = []
    stack: list[ast.stmt] = list(reversed(stmts))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.With, ast.AsyncWith)):
            stack.extend(reversed(node.body))
        elif isinstance(node, (ast.If, ast.For, ast.AsyncFor, ast.While)):
            stack.extend(reversed(node.orelse))
            stack.extend(reversed(node.body))
        elif isinstance(node, (ast.Try, ast.TryStar)):
            stack.extend(reversed(node.finalbody))
            stack.extend(reversed(node.orelse))
            for clause in reversed(node.handlers):
                stack.extend(reversed(clause.body))
            stack.extend(reversed(node.body))
        elif isinstance(node, ast.Match):
            for case in reversed(node.cases):
                stack.extend(reversed(case.body))
    return found


def _binds(statement: ast.stmt) -> list[str]:
    """The names a module's top-level `statement` binds."""
    if isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
        targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
        return [name.id for target in targets for name in ast.walk(target) if isinstance(name, ast.Name)]
    return _bound(statement)


def _bound(node: ast.AST) -> list[str]:
    """The names `node` binds: an import's, an assignment's or a loop's targets, a function's arguments."""
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return [alias.asname or alias.name.partition(".")[0] for alias in node.names]
    if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
        return [node.id]
    if isinstance(node, ast.arg):
        return [node.arg]
    if isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name is not None:
        return [node.name]
    if isinstance(node, ast.MatchMapping) and node.rest is not None:
        return [node.rest]
    if isinstance(node, ast.ExceptHandler) and node.name is not None:
        return [node.name]
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return list(node.names)
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    return []


def literal(node: ast.expr) -> dict[str, str] | list[str] | str | None:
    """The strings, the collection of them or the mapping of names to them a literal states (a dict's
    `**dict.fromkeys(names, value)` among them, a `frozenset({...})`); None for any other expression."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call) and ast.unparse(node.func) in ("frozenset", "set", "tuple", "list") and len(
            node.args) == 1 and not node.keywords:
        return literal(node.args[0])
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        members = [literal(each) for each in node.elts]
        strings = [member for member in members if isinstance(member, str)]
        return strings if len(strings) == len(members) else None
    if not isinstance(node, ast.Dict):
        return None
    held: dict[str, str] = {}
    for key, value in zip(node.keys, node.values, strict=True):
        if key is not None:
            name, target = literal(key), literal(value)
            if not isinstance(name, str) or not isinstance(target, str):
                return None
            held[name] = target
        elif (isinstance(value, ast.Call) and ast.unparse(value.func) == "dict.fromkeys"
              and len(value.args) == 2):
            names, target = literal(value.args[0]), literal(value.args[1])
            if not isinstance(names, list) or not isinstance(target, str):
                return None
            held.update(dict.fromkeys(names, target))
        elif isinstance(inner := literal(value), dict):
            held.update(inner)
        else:
            return None
    return held


class _Imports:
    """What a module's code imports: the modules of Dew's (`modules`) and its dynamic sites (`sites`)."""

    def __init__(self, walk: "Walk", module: str):
        self.walk, self.module = walk, module
        self.package = module if walk.is_package(module) else module.rpartition(".")[0]
        self.modules: set[str] = set()
        self.sites: set[str] = set()
        self.aliases: dict[str, set[str]] = {}
        self.importers: dict[str, set[str]] = {"__import__": {"__import__"}}
        self.within: list[str] = []
        self.read_whole: set[int] = set()
        self.calling: set[int] = set()

    def read(self, module: str) -> None:
        self.modules |= self.walk.ours(module)

    def site(self, expression: ast.expr | None) -> None:
        stated = "<loader>" if expression is None else ast.unparse(expression)
        self.sites.add(f"{self.module}:{'.'.join(self.within) or '<module>'}:{stated}")

    def bind(self, name: str, module: str) -> None:
        """Bind `name` to `module` when reading attributes or values of `module` can resolve further
        modules or dynamic sites (any module under `Walk._packages` — including `.py` files that may set
        `__path__` — or `sys`/`importlib`/`builtins`)."""
        if module in _SPECIAL or self.walk._may_belong(module):
            self.aliases.setdefault(name, set()).add(module)

    def attribute(self, module: str, name: str) -> str | None:
        """The module reading `name` of `module` imports, its submodule or what its lazy table names, each
        module a lazy package's export of it is read through read (`dew._exports.lookup`'s `getattr` reads a
        package's export of the name in turn); None where it imports none. A table no literal states is a
        site."""
        apart = self.walk._apart
        # Code the walk passes through none of: neither its submodules looked up nor its table read.
        if not self.walk._may_belong(module) or beneath(module, apart):
            return None
        if self.walk.holds(f"{module}.{name}"):
            return f"{module}.{name}"
        if not self.walk.is_package(module):
            return None
        seen: set[str] = set()
        found = None
        while module not in seen:
            seen.add(module)
            table = self.walk.table(module)
            if table is None:
                self.sites.add(f"{module}:<table>:{name}")
                return found
            target = table.get(name)
            if target is None:
                return found
            if found is not None:
                self.read(found)
            found = target
            if target == f"{module}.{name}" or beneath(target, apart) or not self.walk.is_package(target):
                return found
            module = target
        return found

    def whole(self, module: str) -> None:
        """`module` held as a value: every name its lazy table resolves is one its code may read; none of a
        module the walk passes through none of (`Walk.closure`'s `apart`), whose table is not read."""
        if beneath(module, self.walk._apart):
            return
        table = self.walk.table(module)
        if table is None:
            self.sites.add(f"{module}:<table>:*")
        for each in (table or {}).values():
            self.read(each)

    def _may_resolve(self, node: ast.expr) -> bool:
        """Whether `node` (an attribute chain's receiver) can possibly resolve to a module via `resolved`."""
        cur: ast.expr = node
        while isinstance(cur, ast.Attribute):
            cur = cur.value
        if isinstance(cur, ast.Name):
            return cur.id in self.aliases
        if isinstance(cur, ast.Call):
            func = cur.func
            return self.importing(cur) or (
                isinstance(func, ast.Name) and func.id == "getattr" and len(cur.args) >= 2
            )
        return False

    def _visit_call(self, node: ast.Call) -> None:
        function = node.func
        called = (function.attr if isinstance(function, ast.Attribute)
                  else function.id if isinstance(function, ast.Name) else "")
        if self.importing(node):
            self.calling.add(id(function))
            if id(node) not in self.calling:
                self.calling.add(id(node))
                for module in self.imported(node):
                    self.whole(module)
        elif called in _LOADERS:
            self.site(None)
        elif called == "getattr" and len(node.args) >= 2:
            name = node.args[1]
            stated = name.value if isinstance(name, ast.Constant) and isinstance(name.value, str) else None
            escaped = id(node) not in self.read_whole
            receivers = self.resolved(node.args[0])
            if receivers & _SPECIAL and (stated is None or stated in {"modules", *_IMPORTERS}):
                self.site(node)
            for module in receivers:
                found = None if stated is None else self.attribute(module, stated)
                if stated is None:
                    self.whole(module)
                elif found is not None:
                    self.read(found)
                    if escaped and found == f"{module}.{stated}":
                        self.whole(found)

    def scan(self, stmts: list[ast.stmt], source: bytes | None) -> None:
        """Scan expressions in AST order. A statement without a name we can resolve contains
        no import use. Only skip it when its source spells every identifier literally."""
        offsets: list[int] = []
        if source is not None and _ascii_identifiers(source):
            if (not self.aliases and len(self.importers) == 1
                    and not any(name.encode() in source for name in _SCAN_NAMES)):
                return
            offsets = list(itertools.accumulate(map(len, source.splitlines(keepends=True)), initial=0))
        pattern = None
        alias_count = -1
        pop_within = ast.Pass()
        stack: list[ast.AST] = list(reversed(stmts))
        aliases = self.aliases
        importers = self.importers
        read_whole = self.read_whole
        calling = self.calling
        while stack:
            node = stack.pop()
            if node is pop_within:
                self.within.pop()
                continue
            if isinstance(node, ast.Name):
                nid = node.id
                if nid in importers and id(node) not in calling:
                    self.site(node)
                if nid in aliases and isinstance(node.ctx, ast.Load) and id(node) not in read_whole:
                    for module in aliases[nid]:
                        self.whole(module)
                continue
            if isinstance(node, (ast.Constant, ast.Import, ast.ImportFrom, ast.Pass,
                                 ast.Break, ast.Continue, ast.Global, ast.Nonlocal)):
                continue
            if isinstance(node, ast.Attribute):
                if node.attr in _IMPORTERS and id(node) not in calling:
                    self.site(node)
                if id(node) not in read_whole and self._may_resolve(node.value):
                    for module in self.resolved(node):
                        self.whole(module)
                stack.append(node.value)
                continue
            if isinstance(node, ast.Call):
                self._visit_call(node)
                stack.extend(kw.value for kw in reversed(node.keywords))
                stack.extend(reversed(node.args))
                stack.append(node.func)
                continue
            if offsets and isinstance(node, ast.stmt) and node.end_lineno is not None:
                # Assignments below can introduce another alias. A decorator precedes the
                # definition's lineno, so keep the whole definition in that case.
                if alias_count != len(aliases):
                    alias_count = len(aliases)
                    names = _SCAN_NAMES.union(aliases, importers)
                    pattern = re.compile(b"|".join(re.escape(name.encode()) for name in names))
                decorated = (isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                             and node.decorator_list)
                if (not decorated and pattern is not None and source is not None
                        and not pattern.search(source, offsets[node.lineno - 1], offsets[node.end_lineno])):
                    continue
            if isinstance(node, ast.Assign):
                if (len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                        and isinstance(node.value, (ast.Name, ast.Attribute, ast.Call))
                        and self._may_resolve(node.value)):
                    for module in self.resolved(node.value):
                        self.bind(node.targets[0].id, module)
                        self.whole(module)
                stack.append(node.value)
                stack.extend(reversed(node.targets))
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.within.append(node.name)
                stack.append(pop_within)
            _push_children(stack, node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.read(alias.name)
            self.bind(alias.asname or alias.name.partition(".")[0],
                      alias.name if alias.asname else alias.name.partition(".")[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        base = imported_from(node, self.package)
        self.read(base)
        for alias in node.names:
            if alias.name == "*":
                self.whole(base)
                continue
            if base in ("importlib", "builtins") and alias.name in _IMPORTERS:
                self.importers.setdefault(alias.asname or alias.name, set()).add(alias.name)
            if base == "sys" and alias.name == "modules":
                self.site(ast.Name("sys.modules"))
            found = self.attribute(base, alias.name)
            if found is not None:
                self.read(found)
                if found == f"{base}.{alias.name}":
                    self.bind(alias.asname or alias.name, found)

    def resolved(self, node: ast.expr) -> set[str]:
        """The modules an expression of names and attributes holds (`dew.nn.kernels.decays`), each module its
        reading imports read; marks its names as read here."""
        self.read_whole.add(id(node))
        if isinstance(node, ast.Name):
            return set(self.aliases.get(node.id, ()))
        if isinstance(node, ast.Call) and self.importing(node):
            self.calling.add(id(node))
            return self.imported(node)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)):
            node = ast.Attribute(node.args[0], node.args[1].value, ast.Load())
        if not isinstance(node, ast.Attribute):
            return set()
        held = set()
        for module in self.resolved(node.value):
            if module == "sys" and node.attr == "modules":
                self.site(node)
            found = self.attribute(module, node.attr)
            if found is not None:
                self.read(found)
                if found == f"{module}.{node.attr}":
                    held.add(found)
        return held

    def importing(self, node: ast.Call) -> bool:
        """Whether `node` calls `import_module` or `__import__`, by any name the module binds them to."""
        function = node.func
        return ((isinstance(function, ast.Attribute) and function.attr in _IMPORTERS)
                or (isinstance(function, ast.Name) and function.id in self.importers))

    def imported(self, node: ast.Call) -> set[str]:
        """An `import_module` or `__import__` call: the modules it may return, the one it names read; none,
        a site, where its name is computed."""
        self.calling.add(id(node.func))
        keywords = {keyword.arg: keyword.value for keyword in node.keywords}
        name = node.args[0] if node.args else keywords.get("name")
        package = node.args[1] if len(node.args) > 1 else keywords.get("package")
        found = None if name is None else self.stated(name)
        if found is not None and found.startswith("."):
            base = None if package is None else self.stated(package)
            found = None if base is None else resolved(found, base)
        within = ".".join(self.within) or "<module>"
        site = f"{self.module}:{within}:{'' if name is None else ast.unparse(name)}"
        called = ast.unparse(node.func).rpartition(".")[2]
        kinds = self.importers.get(called, {called}) if isinstance(node.func, ast.Name) else {called}
        returned: set[str] = set()
        if found is not None and "import_module" in kinds:
            returned.add(found)
        if "__import__" in kinds:
            found, builtin = self.builtin(node, found, keywords) or (None, None)
            returned |= set() if builtin is None else {builtin}
        if found is not None:
            self.read(found)
            return returned
        selected = self.selected(self.walk.selected[site]) if site in self.walk.selected else None
        if selected is None:
            self.site(name)
        for dotted in selected or ():
            self.read(dotted.rpartition(".")[0])
        return set()

    def builtin(self, node: ast.Call, name: str | None, keywords: dict[str | None, ast.expr]
                ) -> tuple[str, str] | None:
        """The module `__import__(name, globals, locals, fromlist, level)` imports, and the one it returns
        (`returned`), each name of its fromlist read from it as `from` reads one (`*` its whole table); None,
        a site, for a level or a fromlist no literal states, or a relative one from globals that are not the
        module's own (`globals()`)."""
        level = node.args[4] if len(node.args) > 4 else keywords.get("level")
        fromlist = node.args[3] if len(node.args) > 3 else keywords.get("fromlist")
        held = node.args[1] if len(node.args) > 1 else keywords.get("globals")
        up = 0 if level is None else level.value if isinstance(level, ast.Constant) else None
        own = isinstance(held, ast.Call) and isinstance(held.func, ast.Name) and held.func.id == "globals"
        if name is None or not isinstance(up, int) or (up and not own):
            return None
        found = resolved("." * up + name, self.package)
        names = [] if fromlist is None else literal(fromlist)
        if not isinstance(names, list):
            return None
        for name in names:
            if name == "*":
                self.whole(found)
            elif (attribute := self.attribute(found, name)) is not None:
                self.read(attribute)
        return found, returned(name, found, names)

    def selected(self, table: str) -> list[str] | None:
        """The dotted names (`module.function`) the literal table `table` of this module holds, None where
        it holds none as a literal."""
        value = self.walk.assigned(self.module, table)
        found = None if value is None else literal(value)
        names = list(found) if isinstance(found, (dict, list)) else None
        if names is None or not all("." in name for name in names):
            return None
        return names

    def stated(self, node: ast.expr) -> str | None:
        """The string `node` states without running: a constant, `__name__`, `__package__`, or an f-string
        of those and constants."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value
        if isinstance(node, ast.Name) and node.id in ("__name__", "__package__"):
            return self.module if node.id == "__name__" else self.package
        if isinstance(node, ast.JoinedStr):
            parts = [self.stated(each.value) if isinstance(each, ast.FormattedValue) else self.stated(each)
                     for each in node.values]
            return None if None in parts else "".join(part for part in parts if part is not None)
        return None
