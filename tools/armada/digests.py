"""How CI's test cache reads each input a row is keyed by (tools/armada/ci.py's keys, `contents`): a Python
module by its code (`code_of`), a code module by its units (`unit`, `units`, `digested`), each the digest of
what running it does, never of what it says of itself or where it sits; a probe by its answer (`probed`), an
import's lookup by what it finds (`looked_up`), and a data file by its bytes. Loaded by ci.py by its path,
beside followed.py, whose unit names (`followed.TOP`) and code flags it reads."""

import ast
import builtins
import collections
import collections.abc
import functools
import hashlib
import importlib.util
import json
import math
import os
import re
import sys
import tomllib
import types
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

MISSING = b"missing"
"""An input's part of a key where the checkout has none: a file, a module or a unit of it (`contents`,
`unit`)."""


def _loaded(path: Path, name: str) -> types.ModuleType:
    """The module at `path`, loaded by its path as ci.py loads its neighbours."""
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


followed = _loaded(Path(__file__).resolve().with_name("followed.py"), "armada_followed")
fetched = _loaded(Path(__file__).resolve().parents[1] / "fetched_fixtures.py", "armada_fetched_fixtures")
"""tools/fetched_fixtures.py, whose `manifest` says where a fetched fixture's pin is."""


def code_of(name: str) -> bytes:
    """The hash of Python file `name`'s code (`code_digest`), or `MISSING`."""
    return of_file(name)[1].code if Path(name).is_file() else MISSING


def _without_wording(tree: ast.Module) -> ast.Module:
    """`tree` with its docstrings and standalone string expressions removed."""
    # Standalone strings also document constants and branches, not only definitions. A string
    # assigned, passed, or returned remains a real input. Keep a placeholder in required suites.
    for node in ast.walk(tree):
        for field in ("body", "orelse", "finalbody"):
            block = getattr(node, field, None)
            if not isinstance(block, list) or not block:
                continue
            for index in range(len(block) - 1, -1, -1):
                statement = block[index]
                if (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant)
                        and isinstance(statement.value.value, str)):
                    del block[index]
            if not block and field == "body" and not isinstance(node, ast.Module):
                block.append(ast.Pass())
    return tree


def code_digest(data: bytes, name: str) -> bytes:
    """The hash of Python text `data` (file `name`'s, at any commit) as code: its syntax tree, with no
    comment, no docstring and no line number, so a change of what the harness says of itself re-keys no row
    (row 2730: a docstring edit to a SHARED module ran the suite cold); its bytes' where it does not
    compile. Of a text digested already (`DIGESTS`), what that came to."""
    return (DIGESTS.get(hashlib.sha256(data).digest()) or digested(data, name)).code


SHARED_DISTRIBUTIONS = re.compile(r"pytest|pytest-.+|pluggy|jax|jaxlib|jax-.+|libtpu.*|nvidia-.+")
"""The distributions every test process runs under, by their normalized names (`normalized`), whose pins
every key holds (`shared_part`): pytest and its plugins, which load into every process; jax and jaxlib,
which every run's compilation and arrays go through; and the native libraries jaxlib opens without an
import of theirs (its plugins, libtpu, NVIDIA's CUDA libraries), which no record sees. Any other
distribution is the input of each run that imported a module of it alone (followed.py's `DIST`), its pins
read from the locks (`distribution`)."""
PROJECT = ("name", "requires-python", "scripts", "gui-scripts", "entry-points")
"""pyproject.toml's [project] fields a test process runs under: its dependencies are the locks' to key
(`distribution`), its description and classifiers no run's."""


def pins(text: str) -> dict[str, str]:
    """Each distribution a lock file's `text` pins, by its normalized name, with its requirement and its
    hashes, its `# via` comments left out (an importer of it added moves none of its bytes); and the lock's
    options (its indexes, an editable install) under the empty name."""
    found: dict[str, list[str]] = {"": []}
    name = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if line[0].isspace():
            found[name].append(stripped)
        elif stripped.startswith("-"):
            name = ""
            found[name].append(stripped)
        else:
            # A distribution pinned once a platform (its markers) keeps every pin.
            name = followed.normalized(re.split(r"[\s=<>!~;@\[]", stripped, maxsplit=1)[0])
            found.setdefault(name, []).append(stripped)
    return {name: "\n".join(lines) for name, lines in found.items()}


def shared_part(name: str, data: bytes) -> bytes:
    """What every key holds of file `name` whose bytes are `data` (ci.py's `shared_parts`, at any commit:
    packing.py's `policy`): a Python module by its code (`code_digest`); a lock by its options, its shared
    distributions' pins (`SHARED_DISTRIBUTIONS`) and the names and markers of all it installs; pyproject.toml
    by pytest's options, the project's run fields (`PROJECT`) and its build system; any other file by its
    bytes. A lock's other pins are each the input of the runs that imported their distribution
    (`distribution`), and pyproject.toml's other tables (ruff's, pyright's, its dependencies) no run's, so a
    bump of one package or a lint setting runs only what reached it (2026-12-13: every lock or pyproject.toml
    change ran the whole suite cold)."""
    if name.endswith(".py"):
        return code_digest(data, name)
    if name.startswith("locks/") and name.endswith(".txt"):
        held = pins(data.decode())
        kept = [held[each] for each in sorted(held) if each == "" or SHARED_DISTRIBUTIONS.fullmatch(each)]
        # Every distribution it installs, by name and markers alone: one's arrival or leaving changes what an
        # import may find, an optional one that failed among them (tfds's find_spec("tensorflow")), which no
        # record names; its version is its importers' alone (`distribution`).
        installs = [(each, line) for each in held if each for line in held[each].splitlines()
                    if not line.startswith("--")]
        kept += sorted(each + "; " + line.partition(";")[2].rstrip("\\").strip() for each, line in installs)
        return hashlib.sha256("\n\n".join(kept).encode()).digest()
    if name == "pyproject.toml":
        try:
            table = tomllib.loads(data.decode())
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            return hashlib.sha256(data).digest()
        project = table.get("project", {})
        fields = {"pytest": table.get("tool", {}).get("pytest"),
                  "project": {field: project.get(field) for field in PROJECT},
                  "build-system": table.get("build-system")}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).digest()
    return hashlib.sha256(data).digest()


def environment_files() -> tuple[str, ...]:
    """The files .armada.json builds the tasks' environments from: each environment's setup and install
    scripts and its snapshot key's files; none for a project armada does not run, as the CI tool's tests
    make."""
    armada = Path(".armada.json")
    return _environment_files(str(armada.resolve()), armada.stat().st_mtime_ns) if armada.is_file() else ()


@functools.lru_cache(maxsize=16)
def _environment_files(path: str, stamp: int) -> tuple[str, ...]:
    """`environment_files` of the .armada.json at `path`, read once while its modification time is `stamp`."""
    config = json.loads(Path(path).read_text())
    environments = [config["environment"], *config.get("environments", {}).values()]
    return tuple(sorted({name for environment in environments
                         for name in (environment.get("setup"), environment.get("install"),
                                      *environment.get("key", ())) if name}))


def environment_locks() -> list[str]:
    """The locks the tasks' environments are built from (`environment_files`): a GPU lane's other locks key
    its rows whole (ci.py's `lane_inputs`), never a CPU row's distributions."""
    return [name for name in environment_files() if name.startswith("locks/") and name.endswith(".txt")]


def distribution(name: str) -> bytes:
    """The pins of distribution `name` (normalized) in the environment's locks (`environment_locks`), each
    with its lock's name, or `MISSING` where none pins it (a run's import of the project itself, of a package
    no lock installs): a CUDA lock's pin of it moves no CPU row (2026-12-13)."""
    held = [f"{lock}\n{found[name]}" for lock in environment_locks() if Path(lock).is_file()
            and name in (found := _locked(lock, Path(lock).stat().st_mtime_ns))]
    return hashlib.sha256("\n\n".join(held).encode()).digest() if held else MISSING


def rime_part(name: str) -> bytes:
    """What a run that took public name `name` of the installed `rime`, or read the library `name` of it,
    takes of it (followed.py's `RIME`), in every environment here that holds rime: the one digest where they
    agree, as those of one lock do, and else each environment's own, since the name does not say whose
    interpreter ran. The type checkers' (`.venv-tools`) holds none, nor is it on every host."""
    held = {venv.name: part for venv in sorted(Path(".").glob(".venv-*"))
            if (part := _rime_of(venv, name)) is not None}
    if len(set(held.values())) > 1:
        return hashlib.sha256(repr(held).encode()).digest()
    return next(iter(held.values()), distribution("rime"))


def _rime_of(venv: Path, name: str) -> bytes | None:
    """`rime_part` of environment `venv`: the digest of the sources `name` rests on, which its wheel carries
    (`rime/parts.json`), or `MISSING` where it has none of that name. All of the package, its pins
    (`distribution`), for no name and for a wheel that carries no table. None where it holds no rime."""
    package = next(venv.glob("lib/python3*/site-packages/rime"), None)
    if package is None:
        return None
    if not name or not (table := package / "parts.json").is_file():
        return distribution("rime")
    held = _parts(str(table), table.stat().st_mtime_ns).get(name)
    return MISSING if held is None else held.encode()


@functools.lru_cache(maxsize=16)
def _parts(path: str, stamp: int) -> dict[str, str]:
    """The digests in the table at `path`, read once while its modification time is `stamp`."""
    table = json.loads(Path(path).read_text())
    return table["names"] | table["files"]


@functools.lru_cache(maxsize=16)
def _locked(path: str, stamp: int) -> dict[str, str]:
    """The pins of the lock at `path` (`pins`), read once while its modification time is `stamp`."""
    return pins(Path(path).read_text())


def unit(path: str, name: str) -> bytes:
    """The digest of unit `name` of code module `path`, which a run executed (followed.py's `code_unit`):
    a function outside any function, by its qualified name (a method's by its class's), its text whole, the
    functions and classes nested in it among it; one name the top level binds (`followed.BIND`), the
    statements binding it and every name they read in turn (`bindings`); every binding at once
    (`followed.BOUND`); or the module's top level (`followed.TOP`), what importing it does beyond binding a
    name (`bindings`). Two functions of one name (a property's getter and setter, a definition under each
    branch) are one unit. Positions and docstrings are none of it, as they are none
    of the harness's own (`code_digest`), so moving code or rewording it reruns nothing (2026-12-25: a
    function's docstring, reworded, reran 901 test files whose runs only imported its module); a run that
    reads a module's text (a traceback, inspect) reads its file whole, which keys it whole, and one that
    takes a function's code (`__code__`) records its unit; a test asserting a docstring, or a source
    position it never read, is out of contract (the test rules ban pinning wording, source text or
    positions). A module that does not compile is its text in every unit, and a unit it no longer holds is
    `MISSING`."""
    found = units(path)
    return found.get(name, MISSING) if isinstance(found, dict) else found


class Digested(NamedTuple):
    """What one parse of a Python text tells (`digested`): the digest of its code whole (`code_digest`), each
    of its units' (`unit`), none where it does not compile, each name its `from` imports take of a module,
    which may be a submodule it loads (`submodule`): the import's level, its module and the name; and the names
    its top level binds by a statement that always runs, which another module's `from` import of it surely
    finds (`found`), none where it takes any name (`__getattr__`, `import *`)."""

    code: bytes
    units: dict[str, bytes] | None
    imports: tuple[tuple[int, str, str], ...] = ()
    binds: frozenset[str] | None = None


DIGESTS: dict[bytes, Digested] = {}
"""What each Python text read so far is digested to, by the text's own digest (`of_file`)."""

VERSION = hashlib.sha256(Path(__file__).read_bytes()
                         + Path(__file__).resolve().with_name("followed.py").read_bytes()
                         + f"{sys.version_info[0]}.{sys.version_info[1]}".encode()).hexdigest()[:16]
"""The version of what `digested` makes of a text: this file's code, the followed.py it reads TOP from,
and the interpreter's minor version, whose ast.dump it hashes. A table of digests (`table`) is kept under it,
so a change to any of them reads no table made before (run_keys.py's `digest_table`)."""


def table() -> dict[str, list]:
    """DIGESTS as a table a task keeps for its commit's other tasks and the plans of the commits made on it
    (run_keys.py's `digest_table`, `read_tables`): by each text's digest, hex, its code's and its units',
    hex, None where it does not compile."""
    return {text.hex(): [held.code.hex(), None if held.units is None else
                         {name: digest.hex() for name, digest in held.units.items()}, list(held.imports),
                         None if held.binds is None else sorted(held.binds)]
            for text, held in DIGESTS.items()}


def seeded(held: Mapping[str, Sequence]) -> int:
    """DIGESTS given what table `held` (`table`) holds of the texts they lack, each kept by its text's own
    digest, so an entry is read only for the very text it was made of: how many it added."""
    lacked = {text: made for text, made in held.items() if bytes.fromhex(text) not in DIGESTS}
    for text, (code, units, imports, binds) in lacked.items():
        DIGESTS[bytes.fromhex(text)] = Digested(bytes.fromhex(code), None if units is None else {
            name: bytes.fromhex(digest) for name, digest in units.items()}, tuple(map(tuple, imports)),
            None if binds is None else frozenset(binds))
    return len(lacked)


TEXTS: dict[str, bytes] = {}
"""Each Python file's text's digest by its absolute path, as last read (`of_file`, a plan's reading): what a
module importing from it is told of it (`found`) without reading it again."""


def of_file(path: str) -> tuple[bytes, Digested]:
    """Python file `path`'s text's digest, and what that is digested to (`digested`), once a text."""
    data = Path(path).read_bytes()
    text = TEXTS[os.path.abspath(path)] = hashlib.sha256(data).digest()
    if text not in DIGESTS:
        DIGESTS[text] = digested(data, path)
    return text, DIGESTS[text]


def units(path: str) -> dict[str, bytes] | bytes:
    """Module `path`'s units' digests (`digested`): its text's digest where it does not compile. Its top level
    holds too the modules its `from` imports load beside the one named (`submodules`), which its text alone
    does not say."""
    text, held = of_file(path)
    return text if held.units is None else finished(os.path.abspath(path), text)


@functools.lru_cache(maxsize=8192)
def finished(path: str, text: bytes) -> dict[str, bytes]:
    """Module `path`'s units (`digested`), its top level (`followed.TOP`) and every binding at once
    (`followed.BOUND`) with the submodules its `from` imports load (`submodule`) and the names they take that
    may not be found (`found`), whose import then raises: read once a text and a place (a plan's reading clears
    them, `planning.prepared`)."""
    held = DIGESTS[text]
    assert held.units is not None
    loads = [list(each) for each in held.imports if submodule(path, *each)]
    unfound = [list(each) for each in held.imports if not found(path, *each)]
    top = hashlib.sha256(held.units[followed.TOP] + json.dumps(loads).encode()
                         + (json.dumps(unfound).encode() if unfound else b"")).digest()
    return {**held.units, followed.TOP: top,
            followed.BOUND: hashlib.sha256(top + held.units[followed.BOUND]).digest()}


ROOTS = ("src", "tests", "tools/armada", "")
"""The checkout's directories an absolute import finds a module of the checkout in, as its tasks' sys.path puts
them (Dew's source, the tests' helpers, the harness's own), before the environment's (`submodule`)."""


def submodule(path: str, level: int, module: str, name: str) -> bool:
    """Whether `from {level dots}{module} import {name}` in module `path` loads module `module.name`: where the
    module named is a package holding a module or a package `name`, or one that cannot be found, which may. A
    module file holds none: its names are its bindings."""
    parts = [part for part in module.split(".") if part]
    if level:
        base = Path(path).parent
        for _ in range(level - 1):
            base = base.parent
        places = [base.joinpath(*parts)]
    else:
        places = [Path(root, *parts) for root in ROOTS] + [Path(entry or ".", *parts) for entry in sys.path]
    for place in places:
        if place.with_suffix(".py").is_file():
            return False
        if place.is_dir():
            return (place / f"{name}.py").is_file() or (place / name).is_dir() or any(place.glob(f"{name}.*.so"))
    return True


def found(path: str, level: int, module: str, name: str) -> bool:
    """Whether `from {level dots}{module} import {name}` in module `path` surely finds `name`: a module of the
    checkout binding it at its top level by a statement that always runs (`Digested.binds`), or a package of it
    holding a module or a package `name`. Where the module is not the checkout's (the environment's names are
    none of its text), binds the name only under a condition, takes any name (`__getattr__`, `import *`) or
    does not compile, it may not: the importer's top level then holds the name (`finished`), so a name added
    that is not found reruns what imported it, where one found that no run reads reruns nothing."""
    if name == "*":
        return True
    parts = [part for part in module.split(".") if part]
    if level:
        base = Path(path).parent
        for _ in range(level - 1):
            base = base.parent
        places = [base.joinpath(*parts)]
    else:
        places = [Path(root, *parts) for root in ROOTS]
    for place in places:
        if (file := place.with_suffix(".py")).is_file():
            return _binds(file, name)
        if place.is_dir():
            return ((place / "__init__.py").is_file() and _binds(place / "__init__.py", name)) or (
                place / f"{name}.py").is_file() or (place / name).is_dir() or any(place.glob(f"{name}.*.so"))
    return False


def _binds(file: Path, name: str) -> bool:
    """Whether checkout module `file` binds `name` at its top level by a statement that always runs: as the
    plan or the task read it (`TEXTS`), or as it is now."""
    text = TEXTS.get(os.path.abspath(file))
    held = DIGESTS.get(text) if text is not None else None
    if held is None:
        held = of_file(str(file))[1]
    return held.units is not None and held.binds is not None and name in held.binds


def digested(source: bytes, path: str) -> Digested:
    """The digests of Python text `source` from one parse of it: its code's whole (`code_digest`), and each
    unit's (`unit`), none where it does not compile (`compiled`): a body left out would hide what fails it.
    The top level holds, beside its text with each outermost function's body left out, what compiling a body
    makes of the code around it (`shapes`): whether a function is a generator or a coroutine, and the cells a
    class body makes for its methods (super())."""
    built = compiled(source, path)
    if isinstance(built, str):
        return Digested(hashlib.sha256(b"uncompiled\0" + source).digest(), None)
    tree, code = _without_wording(built[0]), built[1]
    whole = hashlib.sha256(ast.dump(tree).encode()).digest()
    found: dict[str, list[str]] = collections.defaultdict(list)

    class Hollow(ast.NodeTransformer):
        """The module's top level: each outermost function's text kept under its name, its body left out."""

        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node):
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
            found[".".join([*self.scope, node.name])].append(ast.dump(node))
            node.body = [ast.Pass()]
            return node

        visit_AsyncFunctionDef = visit_FunctionDef

    # What any function of it may bind again or read by name, before their bodies are left out.
    declared = frozenset(name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names)
    dynamic = _dynamic(tree)
    hollow = Hollow().visit(tree)
    units = {name: hashlib.sha256("\n".join(dumps).encode()).digest() for name, dumps in found.items()}
    top, bound, imports, binds = bindings(hollow, shapes(code), declared, dynamic)
    return Digested(whole, {**units, **bound, followed.TOP: top}, imports, binds)


def compiled(source: bytes, path: str) -> tuple[ast.Module, types.CodeType] | str:
    """Parse module text `source` once and compile its unmodified AST, or why it does not compile."""
    try:
        tree = ast.parse(source, path)
        code = compile(tree, path, "exec", dont_inherit=True)
    except (SyntaxError, ValueError) as error:
        return str(error)
    return tree, code


def shapes(module: types.CodeType) -> list[list]:
    """What compiling each function body outside any function makes of the code around it, shown without
    running it: each such function's flags (a generator's, a coroutine's), and each class body's cells for
    its methods (super(), __class__), by qualified name."""
    found, pending = [], [module]
    while pending:
        code = pending.pop()
        for const in code.co_consts:
            if isinstance(const, types.CodeType) and ".<locals>" not in const.co_qualname:
                outer = bool(const.co_flags & followed.OPTIMIZED)
                found.append([const.co_qualname, const.co_flags if outer else list(const.co_cellvars)])
                pending.append(const)
    return sorted(found, key=json.dumps)


HOLDING = frozenset({
    "functools.partial", "functools.cache", "functools.lru_cache", "functools.wraps", "functools.cached_property",
    "functools.partialmethod", "operator.itemgetter", "operator.attrgetter", "operator.methodcaller",
    "builtins.staticmethod", "builtins.classmethod", "builtins.property", "typing.TypeVar", "typing.ParamSpec",
    "typing.TypeVarTuple", "typing.NewType", "typing.cast", "typing.overload", "typing.final", "dataclasses.field",
    "enum.auto", "contextlib.contextmanager", "contextlib.asynccontextmanager", "abc.abstractmethod",
    "types.SimpleNamespace", "jax.jit", "jax.custom_vjp", "jax.custom_jvp", "jax.named_call",
})
"""The callables whose call as a module is imported holds what it is given and runs none of it, nor changes it
(a class decorator that gives its class methods, `total_ordering`, is not one): makers, wrappers and function
decorators, whose operands may be any value (`_Purity.pure`)."""
MADE = frozenset({"builtins.dict.fromkeys"})
"""The builtins whose call on hashable constants, and a value given them (`_Purity.made`), makes a builtin
container of them and runs nothing else, nor may raise: a table its module builds of keys sharing a value."""
IMPORT_SET = frozenset({"__name__", "__doc__", "__package__", "__loader__", "__spec__", "__file__",
                        "__builtins__"})
"""The names the import system binds in a module before its first statement runs (`_Purity.standing`)."""
TYPE_MODULES = {"builtins": builtins, "collections.abc": collections.abc}
"""The modules whose classes an annotation may subscript and join by `|` and run none of its operands
(`_Purity.typed`)."""
VARS_READS = frozenset({"get", "items", "keys", "values"})
"""The methods of a `vars(x)` a function calls to read it alone (`_dynamic`)."""


def _dynamic(tree: ast.Module) -> bool:
    """Whether a module reads or binds its namespace by a name no instruction gives (`followed.DYNAMIC`): a
    `globals()`, an `eval` or an `exec` anywhere, or a `vars` of no argument, or of one whose dictionary it
    may write or hand on. A `vars(x)` of one argument read where it is made (an item, a method of
    `VARS_READS`, a membership, a loop over it) reads `x`'s names, as an attribute does, and binds none of
    the module's: 51 of Dew's 53 such modules used `vars` with an argument alone (2027-01-02: `dew._code`'s
    `vars(klass).get(...)` made every call of it the top level's, so one entry of its table reran 855 of
    988 rows)."""
    parents = {id(child): node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def read(call: ast.Call) -> bool:
        above = parents.get(id(call))
        # One argument given as itself: `vars(*())` is `vars()`, the module's own.
        return len(call.args) == 1 and not isinstance(call.args[0], ast.Starred) and not call.keywords and (
            isinstance(above, ast.Subscript) and above.value is call and isinstance(above.ctx, ast.Load)
            or isinstance(above, ast.Attribute) and above.attr in VARS_READS
            and isinstance(method := parents.get(id(above)), ast.Call) and method.func is above
            # `k in vars(x)` alone: an `==` hands the dictionary to the other side's `__eq__`.
            or isinstance(above, ast.Compare) and len(above.ops) == 1
            and isinstance(above.ops[0], (ast.In, ast.NotIn)) and above.comparators[0] is call
            or isinstance(above, (ast.For, ast.comprehension)) and above.iter is call)

    def reads_vars(node: ast.Name) -> bool:
        call = parents.get(id(node))
        return node.id == "vars" and isinstance(call, ast.Call) and call.func is node and read(call)

    return any(isinstance(node, ast.Name) and node.id in followed.DYNAMIC and not reads_vars(node)
               for node in ast.walk(tree))


ANNOTATION_NAMES = re.compile(r"^(?:\s*(\w+)\s*\.)?\s*(\w+)")
"""The names a dataclass reads of its module for an annotation given as text (dataclasses' `_is_type`: a
`ClassVar` or an `InitVar`, and the module it is taken of)."""


def _hashable(node: ast.expr) -> bool:
    """Whether `node` is a constant, or a tuple of them, whose hash runs no method of the module's."""
    return isinstance(node, ast.Constant) or isinstance(node, ast.Tuple) and all(map(_hashable, node.elts))


def _operands(node: ast.Subscript) -> list[ast.expr]:
    """What subscript `node` gives its value: each item of a tuple it spells, or its one operand."""
    return node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]


def _keys_made(node: ast.Call) -> bool:
    """Whether a `MADE` call's first operand gives it hashable constant keys (`_Purity.made`): a string's
    characters, or a literal's constants (`_hashable`), none spelled by `*`."""
    keys = node.args[0] if node.args else None
    return (isinstance(keys, ast.Constant) and isinstance(keys.value, str)
            or isinstance(keys, (ast.Tuple, ast.List, ast.Set)) and all(map(_hashable, keys.elts)))


def _loads(node: ast.AST, annotations: bool) -> set[str]:
    """The names `node` reads where it runs: its loads, its annotations' where they are evaluated or read, those
    of an annotation given as text among them, as its evaluation reads them (`typing.get_type_hints`,
    `inspect.get_annotations(eval_str=True)`), or, text no expression, as a dataclass reads it
    (`ANNOTATION_NAMES`)."""
    found, pending = set(), [node]
    while pending:
        each = pending.pop()
        if isinstance(each, ast.Name) and isinstance(each.ctx, ast.Load):
            found.add(each.id)
        for field, value in ast.iter_fields(each):
            if field in ("annotation", "returns"):
                if not annotations:
                    continue
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    try:
                        pending.append(ast.parse(value.value, mode="eval"))
                    except SyntaxError:
                        if (named := ANNOTATION_NAMES.match(value.value)) is not None:
                            found.update(name for name in named.groups() if name)
            pending.extend(item for item in (value if isinstance(value, list) else [value])
                           if isinstance(item, ast.AST))
    return found


def _bound(statement: ast.stmt) -> set[str]:
    """The names `statement` binds at the top level, a compound statement's throughout."""
    names = set()
    for node in [statement, *(ast.walk(statement) if not isinstance(
            statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else ())]:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(alias.asname or alias.name.partition(".")[0] for alias in node.names)
        elif isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            names.add(node.name.id)
    return names


def _digest(value: object) -> bytes:
    return hashlib.sha256(json.dumps(value).encode()).digest()


OPERATING = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Subscript, ast.Slice, ast.IfExp, ast.JoinedStr,
             ast.FormattedValue, ast.Starred)
"""The expressions that run their operands' methods (an operator's, `__getitem__`, `__bool__`, `__format__`, an
unpacking's `__iter__`)."""


class _Purity:
    """Which expressions of a module's top level make a value and do nothing else, by the names its imports give and
    those it binds itself (`hollow`): a call of `HOLDING`'s on any such operands (one that takes its operands'
    values, `re.compile`'s, `int`'s, may raise on them, which ends the module's import: the top level's), what
    `OPERATING` runs on inert ones (`inert`), a set's elements and a mapping's keys inert (each is hashed),
    a tuple or a list of such values, a lambda of such defaults, and a value settled as its statement runs
    (`settled`: an annotation's generic subscript or union of types, a table `MADE` of constants). A read of
    an attribute may run any code (a
    property, a module's `__getattr__`), and is the top level's. A name the module binds more than once, or any
    function of it declares `global` (`rebound`), or any name at all where the module reads its namespace by name
    (`followed.DYNAMIC`), names no import and no builtin: a call of it is the top level's."""

    def __init__(self, hollow: ast.Module, declared: frozenset[str], dynamic: bool) -> None:
        self.origins: dict[str, str] = {}
        counts: collections.Counter[str] = collections.Counter()
        for node in hollow.body:
            if isinstance(node, ast.Import):
                self.origins.update({alias.asname or alias.name.partition(".")[0]:
                                     alias.name if alias.asname else alias.name.partition(".")[0]
                                     for alias in node.names})
            elif isinstance(node, ast.ImportFrom):
                self.origins.update({alias.asname or alias.name: f"{'.' * node.level}{node.module or ''}.{alias.name}"
                                     for alias in node.names})
            counts.update(_bound(node))
        self.defined = set(counts)
        self.rebound = frozenset({name for name, count in counts.items() if count > 1} | declared)
        self.dynamic = dynamic
        self.declared = declared
        self.standing = set(IMPORT_SET)
        """The names surely bound as the statement read now runs (`ran`): the import system's, and those each
        statement before it binds wherever it runs, none deleted since, nor one a function declares `global`,
        which a call may delete."""

    def ran(self, node: ast.stmt) -> None:
        """Statement `node` run: the names it surely binds stand (`standing`, `_definite`), and those it may
        unbind not (`_deleted`)."""
        self.standing |= _definite(node) - self.declared
        self.standing -= _deleted(node)

    def dotted(self, node: ast.expr) -> str | None:
        """The module and the name `node` names as the statement read now runs (`standing`), a builtin's under
        `builtins`: an import's bound by a statement before it, or a builtin the module binds nowhere; None
        where the module binds it itself, may bind it again (`rebound`, `dynamic`), has not bound it yet (an
        import after, `from builtins import list as L` among them), or no builtin is so named."""
        if isinstance(node, ast.Name):
            if self.dynamic or node.id in self.rebound:
                return None
            if node.id in self.defined:
                return self.origins.get(node.id) if node.id in self.standing else None
            return f"builtins.{node.id}" if hasattr(builtins, node.id) else None
        if isinstance(node, ast.Attribute) and (base := self.dotted(node.value)) is not None:
            return f"{base}.{node.attr}"
        return None

    def inert(self, node: ast.AST | None) -> bool:
        """Whether `node`'s value is a literal's, whose methods are the interpreter's: a constant, a display of
        such values, what `OPERATING` makes of them, and the name of the module or its file the import system
        gives it."""
        if node is None or isinstance(node, (ast.Constant, ast.expr_context, ast.operator, ast.unaryop, ast.boolop,
                                             ast.cmpop)):
            return True
        if isinstance(node, ast.Name):
            return node.id in ("__name__", "__file__") and node.id not in self.defined
        if isinstance(node, (ast.Tuple, ast.List, ast.Set, ast.Dict, *OPERATING)):
            return all(self.inert(child) for child in ast.iter_child_nodes(node))
        return False

    def pure(self, node: ast.AST | None) -> bool:
        """Whether evaluating `node` as the module is imported makes a value and does nothing else. A name is
        one bound as its statement runs (`settled`): a default or an annotation reading one bound only below,
        or nowhere, raises `NameError` as the module is imported (row 21963)."""
        if node is None or isinstance(node, (ast.Constant, ast.expr_context)):
            return True
        if self.settled(node):
            return True
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return False  # a union of types is `settled`'s alone: `None | None` joins nothing, and raises
        if isinstance(node, ast.Call):
            called = self.dotted(node.func)
            operands = [*node.args, *(each.value for each in node.keywords if each.arg is not None)]
            # A `**` mapping's keys and items are read.
            return (called in HOLDING and all(self.inert(each.value) for each in node.keywords if each.arg is None)
                    and all(map(self.pure, operands)))
        if isinstance(node, ast.Lambda):
            return all(map(self.pure, [*node.args.defaults, *node.args.kw_defaults]))
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(map(self.pure, node.elts))
        if isinstance(node, ast.Set):
            return all(map(self.inert, node.elts))
        if isinstance(node, ast.Dict):
            # A key is hashed; a `**` mapping's keys and items are read.
            return all(self.inert(key) and self.pure(value) if key is not None else self.mapping(value)
                       for key, value in zip(node.keys, node.values))
        return isinstance(node, OPERATING) and self.inert(node)

    def settled(self, node: ast.AST) -> bool:
        """Whether evaluating `node` makes its value as the statement read now runs (`standing`), runs no code
        of the module's or a library's, and cannot raise: the one proof each rule below reads. A constant; a
        name bound by then, or a builtin the module binds nowhere; a tuple or a list of such values, a set of
        hashable constants, a dictionary of such values by hashable constants; a table `MADE` of constants
        (`made`); a builtin's or a `collections.abc` generic's subscript (`generic`), whose alias takes its
        operands as they are, of such values (an annotation's `Mapping[str, object]`, `tuple[int, ...]`),
        which Python 3.12 evaluates as the function is made; and a union of types (`kind`). A `typing` generic
        checks its operands, and raises on some (`Optional[3]`, a wrong count): it is none of these."""
        if isinstance(node, ast.Constant):
            return True
        if isinstance(node, ast.Name):
            return not self.dynamic and (node.id in self.standing or node.id not in self.defined
                                         and hasattr(builtins, node.id))
        if isinstance(node, (ast.Tuple, ast.List)):
            return all(map(self.settled, node.elts))
        if isinstance(node, ast.Set):
            return all(map(_hashable, node.elts))
        if isinstance(node, ast.Dict):
            return all(self.mapping(value) if key is None else _hashable(key) and self.settled(value)
                       for key, value in zip(node.keys, node.values))
        if isinstance(node, ast.Subscript):
            return self.generic(node.value) and all(map(self.settled, _operands(node)))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self.kind(node)
        return self.made(node)

    def kind(self, node: ast.expr) -> bool:
        """Whether `node` is settled (`settled`) and surely a type whose equality, hash and `|` are `type`'s:
        `None`, a builtin's or a `collections.abc` class (`type_named`), a generic's subscript of such types
        (and `...`), or a union of two of them but `None | None`, which no type joins. A union compares its
        members as it drops repeats: any other operand's `__eq__` would run."""
        if isinstance(node, ast.Constant):
            return node.value is None
        if isinstance(node, ast.Subscript):
            return self.generic(node.value) and all(
                self.kind(each) or isinstance(each, ast.Constant) and each.value is Ellipsis
                for each in _operands(node))
        if isinstance(node, ast.BinOp):
            sides = (node.left, node.right)
            return (isinstance(node.op, ast.BitOr) and all(map(self.kind, sides))
                    and not all(isinstance(side, ast.Constant) for side in sides))
        return self.type_named(node) is not None

    def generic(self, node: ast.expr) -> bool:
        """Whether `node` names a builtin or a `collections.abc` class (`type_named`) whose subscript is a
        `types.GenericAlias` of its operands, checking none: not `Callable`, whose alias checks its form."""
        kind = self.type_named(node)
        return kind not in (None, collections.abc.Callable) and hasattr(kind, "__class_getitem__")

    def type_named(self, node: ast.expr) -> type | None:
        """The builtin's or `collections.abc`'s class `node` names (`dotted`, as the statement read now runs):
        by its name, or as an attribute of that module's own name; not of a package's, which may not hold the
        submodule yet (`import collections` holds no `collections.abc` until something imports it)."""
        name = None
        if isinstance(node, ast.Attribute):
            held = self.dotted(node.value) if isinstance(node.value, ast.Name) else None
            name = f"{held}.{node.attr}" if held in TYPE_MODULES else None
        elif isinstance(node, ast.Name):
            name = self.dotted(node)
        module, _, attribute = (name or "").rpartition(".")
        kind = getattr(TYPE_MODULES[module], attribute, None) if module in TYPE_MODULES else None
        return kind if isinstance(kind, type) else None

    def made(self, node: ast.AST) -> bool:
        """Whether `node` is a call of a `MADE` builtin on a literal of hashable constants (`_keys_made`),
        and a settled value given each key (`settled`), as `dict.fromkeys(("a", "b"), 2)`: hashing a
        constant runs none of its methods."""
        return (isinstance(node, ast.Call) and self.dotted(node.func) in MADE and not node.keywords
                and 1 <= len(node.args) <= 2 and _keys_made(node)
                and all(map(self.settled, node.args[1:])))

    def mapping(self, node: ast.expr) -> bool:
        """Whether `node`, a dictionary display's `**` mapping, is surely a dictionary whose keys and items
        reading runs nothing: a settled display (`settled`), or a table `MADE` of constants (`made`). A call's
        `**` is no such: its keys must be strings its callee takes."""
        return isinstance(node, ast.Dict) and self.settled(node) or self.made(node)

    def decorator(self, node: ast.expr) -> bool:
        """Whether decorator `node` holds the function it is given and runs none of it (`HOLDING`)."""
        return (self.pure(node) and self.dotted(node.func) in HOLDING if isinstance(node, ast.Call)
                else self.dotted(node) in HOLDING)


class _TopLevel:
    """A module's top level as `bindings` reads it, a statement at a time (`add`)."""

    def __init__(self, hollow: ast.Module, held: list[list], declared: frozenset[str], dynamic: bool) -> None:
        self.held, self.purity = held, _Purity(hollow, declared, dynamic)
        self.future = any(isinstance(node, ast.ImportFrom) and node.module == "__future__"
                          and any(alias.name == "annotations" for alias in node.names) for node in hollow.body)
        self.binders: dict[str, list[tuple[tuple[int, int], list]]] = collections.defaultdict(list)
        """Each name's binding statements, each by its place in the module (its statement's, and an import's
        name's among that statement's), with its effect epoch (`effects` before it)."""
        self.effects = 0
        """The statements so far that may do more than bind names (an import, which runs the module it loads, a
        class, a call, a binding by an impure call or of a name bound again): a binding moved past one is another
        binding. A name added to an import already there adds none."""
        self.reads: dict[str, set[str]] = collections.defaultdict(set)
        self.top: list[tuple[tuple[int, int], list]] = []
        self.top_reads: set[str] = set()
        self.loaded: set[str] = set()
        self.imports: list[tuple[int, str, str]] = []
        self.whole = False
        self.certain: set[str] = set()
        """The names a statement that always runs binds (`Digested.binds`): not one under a condition, in a
        loop or a `try`, nor an annotation alone."""

    def shape(self, name: str) -> list:
        return [each for each in self.held if each[0].partition(".")[0] == name]

    def evaluated(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        """Whether what a function's `def` evaluates as it runs is pure (`_Purity.pure`): its defaults, where
        the `def` is; and its annotations, where they are evaluated, in its type parameters' scope, whose
        names (`def f[T](x: T)`) are bound there (their bounds are evaluated only when asked)."""
        arguments, purity = node.args, self.purity
        named = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, arguments.vararg, arguments.kwarg]
        annotations = [] if self.future else [node.returns, *(each.annotation for each in named if each)]
        if not all(map(purity.pure, [*arguments.defaults, *arguments.kw_defaults])):
            return False
        standing = purity.standing
        purity.standing = standing | {parameter.name for parameter in node.type_params
                                      if isinstance(parameter, ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple)}
        try:
            return all(map(purity.pure, annotations))
        finally:
            purity.standing = standing

    def imported(self, node: ast.Import | ast.ImportFrom, index: int) -> bool:
        """An import's modules loaded, in order, each first time (`top`), and its names taken (`imports`)."""
        if isinstance(node, ast.Import):
            targets = [[0, alias.name] for alias in node.names]
        else:
            targets = [[node.level, node.module or ""]]
            self.imports.extend((node.level, node.module or "", alias.name) for alias in node.names)
        for place, target in enumerate(targets):
            if f"{target}" not in self.loaded:
                self.loaded.add(f"{target}")
                self.top.append(((index, place), ["import", *target]))
        return all(alias.name != "*" for alias in node.names)

    def alone(self, node: ast.stmt, index: int) -> bool | None:
        """Whether `node` binds its names and does nothing else; None where it never runs (`TYPE_CHECKING`)."""
        purity = self.purity
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return self.imported(node, index) and not _bound(node) & purity.rebound
        if _bound(node) & purity.rebound:
            return False
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return all(map(purity.decorator, node.decorator_list)) and self.evaluated(node)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.TypeAlias)):
            targets = node.targets if isinstance(node, ast.Assign) else [
                node.name if isinstance(node, ast.TypeAlias) else node.target]
            # Names unpacked only from a display of as many values: unpacking another value may raise (`LOW, HIGH =
            # limits`, its length another), which ends the module's import.
            value = getattr(node, "value", None)
            plain = all(isinstance(each, ast.Name) or (
                isinstance(each, (ast.Tuple, ast.List)) and all(isinstance(item, ast.Name) for item in each.elts)
                and isinstance(value, (ast.Tuple, ast.List)) and len(value.elts) == len(each.elts)
                and not any(isinstance(item, ast.Starred) for item in value.elts)) for each in targets)
            return plain and (isinstance(node, ast.TypeAlias) or (purity.pure(node.value) and (
                self.future or not isinstance(node, ast.AnnAssign) or purity.pure(node.annotation))))
        tested = node.test if isinstance(node, ast.If) and not node.orelse else None
        if (tested.id if isinstance(tested, ast.Name) else getattr(tested, "attr", None)) == "TYPE_CHECKING":
            return None
        return False

    def add(self, node: ast.stmt, index: int) -> None:
        """Statement `node`, the module's `index`th, read: its names' bindings, or the top level's."""
        alone = self.alone(node, index)
        if alone is None:
            return
        self.purity.ran(node)
        names, importing = _bound(node), isinstance(node, (ast.Import, ast.ImportFrom))
        self.certain |= _definite(node)
        self.whole |= (isinstance(node, ast.ImportFrom) and any(alias.name == "*" for alias in node.names)
                       or bool(names & {"__getattr__", "__dir__"}))
        epoch = self.effects
        self.effects += importing or not alone
        text = ast.dump(node) + (json.dumps(self.shape(node.name)) if isinstance(
            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) else "")
        # A class's annotations are read as it is made (a dataclass's fields), whether evaluated then or not.
        read = _loads(node, not self.future or isinstance(node, ast.ClassDef))
        if isinstance(node, (ast.Import, ast.ImportFrom)) and alone:
            # Each name its own import: another taken beside it from the same module changes none of it.
            for place, alias in enumerate(node.names):
                single = (ast.Import(names=[alias]) if isinstance(node, ast.Import) else
                          ast.ImportFrom(module=node.module, names=[alias], level=node.level))
                plain = alias.name.partition(".")[0] if isinstance(node, ast.Import) else alias.name
                self.binders[alias.asname or plain].append(((index, place), [epoch, ast.dump(single)]))
        else:
            for name in names:
                self.binders[name].append(((index, 0), [epoch, text]))
                self.reads[name] |= read
        if not alone:
            # An import's own statement beside the modules it loads (`imported`), each at its place.
            self.top.append(((index, -1 if importing else 0),
                             ["statement", text, [self.shape(name) for name in sorted(names)]]))
            self.top_reads |= read

    def reached(self, start: set[str]) -> tuple[list[str], dict[tuple[int, int], list]]:
        """The names `start` reads at every depth, itself among them: those the module binds by none of its
        statements, sorted, and the statements binding the others by their places, so a statement moved past
        another of them (a name bound again after a default read it) is another reach."""
        seen, pending = set(), list(start)
        while pending:
            name = pending.pop()
            if name not in seen:
                seen.add(name)
                pending.extend(self.reads.get(name, ()))
        statements = {place: text for name in seen for place, text in self.binders.get(name, ())}
        return sorted(name for name in seen if name not in self.binders), statements

    def unit(self, name: str) -> bytes:
        """Name `name`'s binding: what it reaches, its statements in their order."""
        unbound, statements = self.reached({name})
        return _digest([unbound, [statements[place] for place in sorted(statements)]])

    def head(self) -> bytes:
        """The top level: its imports' modules and other statements in their order, with the statements binding
        what those read, each in its place among them."""
        unbound, statements = self.reached(self.top_reads)
        placed = {**{place: ["binding", text] for place, text in statements.items()}, **dict(self.top)}
        return _digest([unbound, [placed[place] for place in sorted(placed)]])


def _definite(statement: ast.stmt) -> set[str]:
    """The names top-level `statement` binds wherever it runs (`_Purity.standing`, `_TopLevel.certain`): an
    assignment's targets, an annotated one's with a value, an augmented one's, a `def`'s, a class's, an
    import's and a type alias's name. None an expression in it binds: a `:=` a skipped operand never runs
    (`F = False and (T := int)`), a comprehension's own; nor any a compound statement's body may bind."""
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return {statement.name}
    if isinstance(statement, ast.Import):
        return {alias.asname or alias.name.partition(".")[0] for alias in statement.names}
    if isinstance(statement, ast.ImportFrom):
        return {alias.asname or alias.name for alias in statement.names if alias.name != "*"}
    if isinstance(statement, ast.TypeAlias):
        return {statement.name.id} if isinstance(statement.name, ast.Name) else set()
    targets = (statement.targets if isinstance(statement, ast.Assign) else [statement.target]
               if isinstance(statement, ast.AugAssign) or isinstance(statement, ast.AnnAssign)
               and statement.value is not None else [])
    return set(_stored(targets))


def _stored(targets: Sequence[ast.expr]) -> Iterator[str]:
    """The names targets store to: each name, of a tuple or a list unpacked at any depth, or starred."""
    for target in targets:
        if isinstance(target, ast.Name):
            yield target.id
        elif isinstance(target, (ast.Tuple, ast.List)):
            yield from _stored(target.elts)
        elif isinstance(target, ast.Starred):
            yield from _stored([target.value])


def _deleted(statement: ast.stmt) -> set[str]:
    """The names `statement` may unbind wherever in it: a `del`'s, of a tuple or a list at any depth, and an
    `except ... as` name, which Python deletes as its handler ends."""
    found = set()
    for each in ast.walk(statement):
        if isinstance(each, ast.Delete):
            found.update(_stored(each.targets))
        elif isinstance(each, ast.ExceptHandler) and each.name:
            found.add(each.name)
    return found


def bindings(hollow: ast.Module, held: list[list], declared: frozenset[str],
             dynamic: bool) -> tuple[bytes, dict[str, bytes], tuple, frozenset[str] | None]:
    """A module's top level (`hollow`, every outermost function's body left out; `held`, its code's `shapes`;
    `declared`, the names its functions declare `global`; `dynamic`, whether it reads its namespace by name) as
    format 4 keys it: what importing it does beyond binding names (`followed.TOP`), each name it binds
    (`followed.BIND`) and all of them at once (`followed.BOUND`), each name its `from` imports take
    (`Digested.imports`), and the names it surely binds (`Digested.binds`): none deleted anywhere, nor one a
    function declares `global`, which it may delete. A name bound once is bound alone by an import of it, by a
    function whose decorators, defaults and evaluated annotations are pure (`_Purity`), or by an assignment or an
    alias of a pure value: its unit is the statements binding it and, at every depth, those binding each name they
    read, in their order in the module, each with its effect epoch (the statements before it doing more than
    binding and importing), so a name read by no run is no run's input, and one moved past a statement that may
    change it is another unit.
    The top level holds, in their order, the modules each import loads (the first import of each), every other
    statement (a class, a call, a compound statement, a binding by an impure call, a binding of a name bound
    again) and the statements binding what those read; a name bound again, or by a function (`declared`), is
    the top level's whole. A module that defines its own `__getattr__` or `__dir__`, or imports `*`, has the
    whole of it in its top level (format 3's)."""
    module = _TopLevel(hollow, held, declared, dynamic)
    for index, node in enumerate(hollow.body):
        module.add(node, index)
    head = _digest([ast.dump(hollow), held]) if module.whole else module.head()
    bound = {f"{followed.BIND}{name}": head if name in module.purity.rebound else module.unit(name)
             for name in {*module.binders, *declared}}
    # In the order the module binds them, as a read of the whole namespace (its dict, `globals()`) sees it.
    first = {name: min(place for place, _ in module.binders[name]) for name in module.binders}
    bound[followed.BOUND] = _digest([(name, bound[name].hex()) for name in sorted(
        bound, key=lambda name: (first.get(name.removeprefix(followed.BIND), (math.inf, 0)), name))])
    deleted = {name for node in hollow.body for name in _deleted(node)}
    binds = None if module.whole else frozenset(module.certain - deleted - declared)
    return head, bound, tuple(module.imports), binds


FIXTURES = Path("tests/fixtures")
"""The tests' fixtures: each its openers', listers' and probers' input alone (`shared`), and a native reader's
directories up to it (`native_inputs`)."""


def built(path: Path) -> bool:
    """Whether `path` is a build's output, never an input: compiled bytecode, an editable install's
    metadata (setuptools' <name>.egg-info), or a directory holding nothing else."""
    if "__pycache__" in path.parts or any(part.endswith(".egg-info") for part in path.parts):
        return True
    return path.is_dir() and not path.is_symlink() and all(
        entry.name.startswith(".") or built(entry) for entry in path.iterdir())


def contents(name: str) -> bytes:
    """The hash of file `name`'s bytes, of directory `name`'s entries' names but its hidden ones and a
    build's (`built`), or `MISSING`. A fetched fixture's payload is the digest its manifest pins, whether
    it is downloaded here or not, so a planner that never fetches it keys it as a task does. An execution
    limit a run read (followed.py's `LIMITS`: "limit:cpu", "limit:memory") is the one binding this process
    (host.py's `limit`): a row green on 4 vCPUs is not reused on 8, nor on a planner, which reads its own.
    A listing of the linker cache (followed.py's `LINKER_CACHE`) is the file its lister
    resolves to, that file's bytes and the cache's (`linker_cache`). A path a run probed (followed.py's
    `PROBED`: "probe:" and the path) is what a probe answers of it (`probed`), never its bytes, which no probe
    reads. An import's search of a checkout directory for a name (followed.py's `LOOKUP`) is what that search
    finds there (`looked_up`). An installed distribution a run imported a module of (followed.py's `DIST`)
    is its pins in the locks (`distribution`), and a name it took of rime (`RIME`), that name's part of the
    wheel (`rime_part`), but for the library XLA calls (`RIME_LIBRARY`) where the environment names another
    file for JAX's loader to take in its place (`jax._src.lib.rime_xla`): that file's bytes."""
    if name.startswith("limit:"):
        return hashlib.sha256(host().limit(name).encode()).digest()
    if name.startswith(followed.LINKER_CACHE):
        return linker_cache(Path(name.removeprefix(followed.LINKER_CACHE)))
    if name.startswith(followed.PROBED):
        return probed(Path(name.removeprefix(followed.PROBED)))
    if name.startswith(followed.LOOKUP):
        return looked_up(Path(name.removeprefix(followed.LOOKUP)))
    if name.startswith(followed.DIST):
        return distribution(name.removeprefix(followed.DIST))
    if name == followed.RIME_LIBRARY and (library := os.environ.get("RIME_XLA_LIB_PATH")):
        return contents(os.path.abspath(library))
    if name.startswith(followed.RIME):
        return rime_part(name.removeprefix(followed.RIME))
    if followed.CODE in name:
        path, _, executed = name.partition(followed.CODE)
        if not Path(path).is_file():
            return MISSING
        return code_of(path) if executed == followed.WHOLE else unit(path, executed)
    path = Path(name)
    # A fetched fixture's store holds each file under its sha256 (tools/fetched_fixtures.py's LOCAL): such a
    # file is its name, there or not, as a planner holds no store; and the store's directory no input.
    if (stored := Path(os.path.normpath(name))).is_relative_to(fetched.LOCAL):
        return hashlib.sha256(stored.as_posix().encode()).digest()
    manifest = fetched.manifest(path) if path.name else None
    if manifest is not None and manifest.is_file():
        return bytes.fromhex(json.loads(manifest.read_text())["sha256"])
    if path.is_file():
        return hashlib.sha256(path.read_bytes()).digest()
    if path.is_dir():
        entries = sorted(entry.name for entry in path.iterdir()
                         if not entry.name.startswith(".") and not built(entry)
                         and Path(os.path.normpath(entry)) != Path(fetched.LOCAL))
        return hashlib.sha256("\n".join(entries).encode()).digest()
    return MISSING


LINKER_CACHE = Path("/etc/ld.so.cache")
"""The linker cache `ldconfig -p` lists: the one its build left in the environment."""


def linker_cache(program: Path) -> bytes:
    """What a listing of the linker cache by the program `program` names answers from (followed.py's
    `LINKER_CACHE`): the file it resolves to now, that file's bytes and the cache's (`LINKER_CACHE`), or
    `MISSING` where any is unread. A planner, whose environment is not its tasks', reads its own, so it plans
    such a row to run, and the task reuses it, as a `limit:` input."""
    try:
        resolved = program.resolve(strict=True)
        return hashlib.sha256(str(resolved).encode() + hashlib.sha256(resolved.read_bytes()).digest()
                              + hashlib.sha256(LINKER_CACHE.read_bytes()).digest()).digest()
    except OSError:
        return MISSING


def probed(path: Path) -> bytes:
    """What an existence or size probe (followed.py's `PROBES`) answers of `path`: missing, a directory, or a
    file, whether it executes and, but for a Python module (its code its runners' input, `code_unit`), its
    size; never its bytes or times (train 668: a probed helper's comment edit re-keyed its 458 probers)."""
    if path.is_dir():
        return b"directory"
    if not path.is_file():
        return MISSING
    stat = path.stat()
    size = "" if path.suffix == ".py" else f" {stat.st_size}"
    return f"file{size} {int(bool(stat.st_mode & 0o111))}".encode()


def looked_up(looked: Path) -> bytes:
    """What an import of name `looked.name` finds in directory `looked.parent`: the entries there of that
    name, a module of any suffix (source, bytecode, an extension) or a package, and a package's __init__ of
    any suffix, which decides whether it is a regular package or a namespace's portion; none of any other
    name (train 668: a module added under nn/backbones re-keyed the 589 rows that imported its siblings)."""
    directory = looked.parent
    if not directory.is_dir():
        return MISSING
    # The name first: whether an entry is a build's output walks into a directory, and a search's directory
    # holds hundreds of other names (2026-11-12: 47 million entries examined for a task's 156,000 lookups).
    # Its names are read as text: a path made of each was most of what the name-first search still took (284
    # of a test's 336 s under a profile, 165 s of them making the paths).
    name, dotted = looked.name, f"{looked.name}."
    found = sorted(entry for entry in os.listdir(directory)
                   if (entry == name or entry.startswith(dotted)) and not built(directory / entry))
    if looked.is_dir() and not looked.is_symlink():
        found += sorted(f"{looked.name}/{entry.name}" for entry in looked.iterdir()
                        if entry.name.partition(".")[0] == "__init__" and not built(entry))
    return hashlib.sha256("\n".join(found).encode()).digest()


@functools.cache
def lookups(path: str) -> tuple[str, ...]:
    """The import lookups that find module `path` under src/ or tools/ (followed.py's `LOOKUP`), its own name
    in its directory and each package's name on the way down to it, none for any other path. A function of
    the path's text alone, kept: a plan asks it of each of a row's ~3,000 inputs for every row."""
    if not path.startswith(("src/", "tools/")) or not path.endswith(".py") or path.startswith(followed.HARNESS):
        return ()
    module = Path(path)
    found = module.parent if module.name == "__init__.py" else module.with_suffix("")
    # src/'s own entries every key covers (`shared`); tools' own lookup, a namespace package's at the root, a
    # row keys (train 672's review: a tools/__init__.py added re-keyed none of its 69 importers' rows).
    return tuple(f"{followed.LOOKUP}{step}" for step in (found, *found.parents)
                 if step.parts and step.parts[0] in ("src", "tools") and step != Path("src"))


@functools.cache
def built_input(path: str) -> bool:
    """Whether input `path` (a file, a unit of one, or a probe of one) is a build's output (`built`). A
    build's output (an editable install's metadata, bytecode) is the environment's, which the locks key
    (`shared`): a planner's checkout has none (train 300's plan reused none of 501 files). Kept, as
    `packages` is."""
    named = path.removeprefix(followed.PROBED).removeprefix(followed.LOOKUP)
    target = Path(named.partition(followed.CODE)[0])
    return built(target)


@functools.cache
def host() -> types.ModuleType:
    """host.py beside this file, loaded by its path, as this file puts nothing on sys.path."""
    spec = importlib.util.spec_from_file_location("dew_host", Path(__file__).with_name("host.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
