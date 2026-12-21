"""How CI's test cache reads each input a row is keyed by (tools/armada/ci.py's keys, `contents`): a Python
module by its code (`code_of`), a code module by its units (`unit`, `units`, `digested`), each the digest of
what running it does, never of what it says of itself or where it sits; a probe by its answer (`probed`), an
import's lookup by what it finds (`looked_up`), and a data file by its bytes. Loaded by ci.py by its path,
beside followed.py, whose unit names (`followed.TOP`) and code flags it reads."""

import ast
import collections
import functools
import hashlib
import importlib.util
import json
import os
import re
import sys
import tomllib
import types
from pathlib import Path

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
rust_inputs = _loaded(Path(__file__).resolve().parents[1] / "rust_inputs.py", "armada_rust_inputs")
"""tools/rust_inputs.py: single source of truth for Cargo extension vs Lean proof build inputs."""


def code_of(name: str) -> bytes:
    """The hash of Python file `name`'s code (`code_digest`, kept in CODES by its text's digest), or
    `MISSING`."""
    path = Path(name)
    if not path.is_file():
        return MISSING
    data = path.read_bytes()
    text = hashlib.sha256(data).digest()
    if text not in CODES:
        CODES[text] = code_digest(data, name)
    return CODES[text]


_SHARED_EXCLUDED: dict[str, frozenset[str]] = {
    "tools/armada/invocation.py": frozenset({"MIRRORED"}),
    "tools/armada/progress.py": frozenset({
        "_peaks", "PROGRESS", "SEALED", "ENDED", "_set_up", "_called", "_session",
        "pytest_configure", "pytest_runtest_logreport", "task_scoped", "task_peak",
        "ended", "finished", "resumed",
    }),
}
"""Top-level telemetry and mirror-list definitions excluded from shared pass/fail keys (`shared_part`,
row 19082): edits to these do not alter which tests run or their pass/fail outcome."""


def _stripped_tree(data: bytes, name: str) -> ast.Module | None:
    """Parsed AST of `data` with docstrings and standalone string expressions removed, or None."""
    built = compiled(data, name)
    if isinstance(built, str):
        return None
    tree = built[0]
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
    compile."""
    tree = _stripped_tree(data, name)
    if tree is None:
        return hashlib.sha256(b"uncompiled\0" + data).digest()
    return hashlib.sha256(ast.dump(tree).encode()).digest()


def _filtered_code_digest(data: bytes, name: str, excluded: frozenset[str]) -> bytes:
    """Hash `name`'s execution-affecting top-level AST after dropping `excluded` definitions and top-level
    imports referenced only by dropped definitions (row 19082)."""
    tree = _stripped_tree(data, name)
    if tree is None:
        return hashlib.sha256(b"uncompiled\0" + data).digest()
    kept: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.name in excluded:
            continue
        if isinstance(stmt, ast.Assign) and stmt.targets and all(
            isinstance(t, ast.Name) and t.id in excluded for t in stmt.targets
        ):
            continue
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in excluded
        ):
            continue
        kept.append(stmt)
    used = {
        node.id
        for stmt in kept
        if not isinstance(stmt, (ast.Import, ast.ImportFrom))
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    pruned: list[ast.stmt] = []
    for stmt in kept:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            aliases = [
                alias for alias in stmt.names
                if alias.name == "*" or (alias.asname or alias.name.split(".", 1)[0]) in used
            ]
            if not aliases:
                continue
            stmt.names = aliases
        pruned.append(stmt)
    tree.body = pruned
    return hashlib.sha256(ast.dump(tree).encode()).digest()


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
        if excluded := _SHARED_EXCLUDED.get(name):
            return _filtered_code_digest(data, name, excluded)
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


@functools.lru_cache(maxsize=16)
def _locked(path: str, stamp: int) -> dict[str, str]:
    """The pins of the lock at `path` (`pins`), read once while its modification time is `stamp`."""
    return pins(Path(path).read_text())


def unit(path: str, name: str) -> bytes:
    """The digest of unit `name` of code module `path`, which a run executed (followed.py's `code_unit`):
    a function outside any function, by its qualified name (a method's by its class's), its text whole, the
    functions and classes nested in it among it; or the module's top level (`followed.TOP`), its text with
    every such function's body left out but what a function value shows without running it (its docstring,
    whether it is a generator): its imports, its constants, its classes' bodies, and its functions'
    signatures, defaults and decorators, which run as it is imported. Two functions of one name (a
    property's getter and setter, a definition under each branch) are one unit. Positions are none of it, so
    moving code reruns nothing; a run that reads a module's text (a traceback, inspect) reads its file
    whole, which keys it whole, and one that takes a function's code (`__code__`) records its unit; a test
    asserting a source position it never read is out of contract (the test rules ban pinning source
    text or positions). A module that does not compile is its text in every unit, and a unit it no longer
    holds is `MISSING`."""
    found = units(path)
    return found.get(name, MISSING) if isinstance(found, dict) else found


UNITS: dict[bytes, dict[str, bytes] | None] = {}
"""Each module text's units' digests (`digested`), by the text's digest: a plan keys a module's units for
many files, and reads and hashes its text once a key (`cache_key`'s `read`)."""

CODES: dict[bytes, bytes] = {}
"""Each Python text's code digest (`code_digest`, its file's whole: `code_of`), by the text's digest, as UNITS
keeps its units."""

VERSION = hashlib.sha256(Path(__file__).read_bytes()
                         + Path(__file__).resolve().with_name("followed.py").read_bytes()
                         + f"{sys.version_info[0]}.{sys.version_info[1]}".encode()).hexdigest()[:16]
"""The version of what `digested` makes of a text: this file's code, the followed.py it reads TOP from,
and the interpreter's minor version, whose ast.dump it hashes. A table of units and code digests (`table`) is
kept under it, so a change to any of them reads no table made before (run_keys.py's `digest_table`)."""


def table() -> dict[str, dict]:
    """UNITS and CODES as a table a task keeps for its commit's other tasks and the plans of the commits made
    on it (run_keys.py's `digest_table`, `read_tables`): under "units" each text's digest, hex, by its units'
    digests, hex, or None where the text does not compile; under "codes" each text's digest by its code's."""
    units = {text.hex(): None if found is None else {name: digest.hex() for name, digest in found.items()}
             for text, found in UNITS.items()}
    return {"units": units,
            "codes": {text.hex(): digest.hex() for text, digest in CODES.items()}}


def texts(held: object) -> tuple[set[str], set[str]]:
    """The texts' digests, hex, table `held` holds units and codes of (`table`'s form): none of a part not of
    that form."""
    units, codes = (held.get(part) if isinstance(held, dict) else None for part in ("units", "codes"))
    return (set(units) if isinstance(units, dict) else set(),
            set(codes) if isinstance(codes, dict) else set())


def seeded(held: object) -> int:
    """UNITS and CODES given what table `held` holds (`table`'s form), for the texts they lack: each kept by
    its text's own digest, so an entry is read only for the very text it was made of. Returns how many it
    added; a table, or a part of one, not of that form adds none."""
    units, codes = (held.get(part) if isinstance(held, dict) else None for part in ("units", "codes"))
    added = 0
    for text, found in units.items() if isinstance(units, dict) else ():
        try:
            key = bytes.fromhex(text)
            value = None if found is None else {name: bytes.fromhex(digest) for name, digest in found.items()}
        except (TypeError, ValueError, AttributeError):
            continue
        if len(key) == 32 and key not in UNITS:
            UNITS[key] = value
            added += 1
    for text, code in codes.items() if isinstance(codes, dict) else ():
        try:
            key, value = bytes.fromhex(text), bytes.fromhex(code)
        except (TypeError, ValueError):
            continue
        if len(key) == 32 and len(value) == 32 and key not in CODES:
            CODES[key] = value
            added += 1
    return added


def units(path: str) -> dict[str, bytes] | bytes:
    """Module `path`'s units' digests (`digested`): its text's digest where it does not compile."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).digest()
    if digest not in UNITS:
        UNITS[digest] = digested(data, path)
    found = UNITS[digest]
    return digest if found is None else found


def digested(source: bytes, path: str) -> dict[str, bytes] | None:
    """The digest of each unit of module text `source` (`unit`), or None where it does not compile
    (`compiled`): a body left out would hide what fails it. The top level holds, beside its text with each
    outermost function's body left out but its docstring, what compiling a body makes of the code around it
    (`shapes`): whether a function is a generator or a coroutine, and the cells a class body makes for its
    methods (super())."""
    built = compiled(source, path)
    if isinstance(built, str):
        return None
    tree, code = built
    found: dict[str, list[str]] = collections.defaultdict(list)

    class Hollow(ast.NodeTransformer):
        """The module's top level: each outermost function's text kept under its name, its body left out but
        its docstring, which the function value shows without running."""

        def __init__(self) -> None:
            self.scope: list[str] = []

        def visit_ClassDef(self, node):
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()
            return node

        def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.AST:
            found[".".join([*self.scope, node.name])].append(ast.dump(node))
            documented = ast.get_docstring(node, clean=False) is not None
            node.body = [*node.body[:1 if documented else 0], ast.Pass()]
            return node

        visit_AsyncFunctionDef = visit_FunctionDef

    top = ast.dump(Hollow().visit(tree)) + json.dumps(shapes(code))
    digests = {name: hashlib.sha256("\n".join(dumps).encode()).digest() for name, dumps in found.items()}
    return {**digests, followed.TOP: hashlib.sha256(top.encode()).digest()}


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


FIXTURES = Path("tests/fixtures")
"""The tests' fixtures: each its openers', listers' and probers' input alone (`shared`), and a native reader's
directories up to it (`native_inputs`)."""


NATIVE_BUILD = rust_inputs.EXTENSION_BUILD
"""What rust/'s Python extension is built from (tools/rust_inputs.py): Cargo sources (excluding rust/lean
and rust/target), toolchain, licenses/highs-LICENSE, and build scripts."""


def native(path: Path) -> bool:
    """Whether `path` is a native extension tools/build_rust.sh builds into src/ (`_rime.abi3.so`), which a
    task builds before its tests run (session.py's `rust_built`) and a planner never does."""
    return path.parent == Path("src") and path.name.endswith((".so", ".pyd"))


def native_build() -> bytes:
    """The identity of rust/'s Python extension (`native`), built here or not: the bytes of what it is built
    from (`NATIVE_BUILD`), each file by its path, rust/'s build (`target`) and Lean proof (`lean`) trees
    aside, so a planner, which never builds it, keys its importers as the task that built and imported it
    does without invalidating normal CI rows on Lean-only edits (rows 17586, 17704)."""
    return rust_inputs.extension_digest(Path("."))


def built(path: Path) -> bool:
    """Whether `path` is a build's output, never an input: compiled bytecode, an editable install's
    metadata (setuptools' <name>.egg-info) or rust/'s extension (`native`), in a task's checkout, which a
    planner's lacks; or a directory holding nothing else, as a package a commit deleted leaves its bytecode
    in a checkout the environment's snapshot carries across commits, which a planner's clean tree lacks (train
    636: src/dew/cli/, its __pycache__ alone, listed in src/dew's entries, keyed every task's rows apart from
    their plan's, and two tasks ran 120 kept rows each past their deadline)."""
    if "__pycache__" in path.parts or any(part.endswith(".egg-info") for part in path.parts) or native(path):
        return True
    return path.is_dir() and not path.is_symlink() and all(
        entry.name.startswith(".") or built(entry) for entry in path.iterdir())


def contents(name: str) -> bytes:
    """The hash of file `name`'s bytes, of directory `name`'s entries' names but its hidden ones and a
    build's (`built`), or `MISSING`. A fetched fixture's payload is the digest its manifest pins, whether
    it is downloaded here or not, so a planner that never fetches it keys it as a task does. An execution
    limit a run read (followed.py's `LIMITS`: "limit:cpu", "limit:memory") is the one binding this process
    (host.py's `limit`): a row green on 4 vCPUs is not reused on 8, nor on a planner, which reads its own (row
    1998, 2026-10-28). A listing of the linker cache (followed.py's `LINKER_CACHE`) is the file its lister
    resolves to, that file's bytes and the cache's (`linker_cache`). A path a run probed (followed.py's
    `PROBED`: "probe:" and the path) is what a probe answers of it (`probed`), never its bytes, which no probe
    reads. An import's search of a checkout directory for a name (followed.py's `LOOKUP`) is what that search
    finds there (`looked_up`). An installed distribution a run imported a module of (followed.py's `DIST`)
    is its pins in the locks (`distribution`). rust/'s extension under src/, which a task builds and a planner
    never does, is what it is built from (`native_build`), built here or not."""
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
    if native(Path(name)):
        return native_build()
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
    # rust/'s extension read is kept, its importers' input keyed by what it is built from (`contents`); what a
    # probe of it answers is its build's alone.
    return built(target) and not (native(target) and named == path)


@functools.cache
def host() -> types.ModuleType:
    """host.py beside this file, loaded by its path, as this file puts nothing on sys.path."""
    spec = importlib.util.spec_from_file_location("dew_host", Path(__file__).with_name("host.py"))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
