"""The user's modules that a function's code imports as it runs, read from their source with none of them run
(`dew._imports.Walk`): a function is stated (`dew._stated`) before it runs, on branches it may never take, so
its statement begins nothing a module does as it is imported (a registration, a file read, a backend
opened)."""

from __future__ import annotations

import dis
import functools
import hashlib
import importlib.machinery
import pkgutil
import sys
import types
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Set
from pathlib import Path
from typing import NamedTuple, Protocol, runtime_checkable

from dew import _imports, _module_source, _sources


class Import(NamedTuple):
    """An import code makes: the `module` it names, in full, and the names it takes from that (`from module
    import ...`), which may be modules within it."""

    module: str
    taken: tuple[str, ...] = ()


class ImportedCode(NamedTuple):
    """What imports run of the user's (`imported_code`): each module's code by its full name; what a loaded
    one holds that this code does not prove, by its full name (`_Files.proves`); and the places that leave
    which modules they are unsaid: an import by a name its code computes (`dew._imports.Walk.closure`), a
    package that sets where its modules lie as it runs, which nothing has run yet, and a module of no source
    (an extension), which may import any."""

    modules: Mapping[str, str]
    standing: Mapping[str, object]
    unsaid: tuple[str, ...]


def package(held: Mapping[str, object]) -> str:
    """The package that a module's relative imports start from, told by its globals `held` as Python does."""
    stated, spec = held.get("__package__"), held.get("__spec__")
    if stated is None and isinstance(spec, importlib.machinery.ModuleSpec):
        stated = spec.parent
    if stated is None:
        name = str(held.get("__name__", ""))
        return name if "__path__" in held else name.rpartition(".")[0]
    return str(stated)


def named(name: str, level: int, within: str) -> str | None:
    """The full name of the module an import names, `level` packages up from the package `within`
    (`dew._imports.resolved`); None where there is none so far up, which Python refuses each time."""
    if level > (len(within.split(".")) if within else 0):
        return None
    return _imports.resolved("." * level + name, within)


def _found(name: str) -> importlib.machinery.ModuleSpec | None:
    """Where the module `name` is, None where Python finds none: told as an import finds it, by the module
    itself where something has loaded it, else by each finder Python asks, over the folders its package lies
    in, so no package runs."""
    loaded = sys.modules.get(name)
    if isinstance(loaded, types.ModuleType) and (spec := vars(loaded).get("__spec__")) is not None:
        return spec
    around = name.rpartition(".")[0]
    lying = folders(around) if around else None
    if around and lying is None:
        return None
    for finder in sys.meta_path:
        # `PathFinder` makes a package of no file one that asks the loaded package around it, which nothing
        # may have loaded.
        spec = (_found_in(name, lying) if lying is not None and finder is importlib.machinery.PathFinder
                else finder.find_spec(name, lying, None))
        if spec is not None:
            return spec
    return None


def folders(name: str) -> list[str] | None:
    """The folders the modules of the package `name` lie in, as it says once it has run; None of a module that
    is no package, or of none."""
    loaded = sys.modules.get(name)
    if isinstance(loaded, types.ModuleType) and (held := vars(loaded).get("__path__")) is not None:
        return list(held)
    spec = _found(name)
    return None if spec is None or spec.submodule_search_locations is None else [
        *spec.submodule_search_locations]


def folder(name: str) -> bool:
    """Whether the module `name` is a package of no file."""
    spec = _found(name)
    return spec is not None and spec.loader is None


def _found_in(name: str, lying: Iterable[str]) -> importlib.machinery.ModuleSpec | None:
    """Where the module `name` is among the folders its package's modules are `lying` in, each asked by the
    finder Python keeps for it."""
    within: list[str] = []
    for place in lying:
        finder = pkgutil.get_importer(place)
        spec = None if finder is None else finder.find_spec(name)
        if spec is not None and spec.loader is not None:
            return spec
        if spec is not None:
            within += spec.submodule_search_locations or ()
    if not within:
        return None
    spec = importlib.machinery.ModuleSpec(name, None, is_package=True)
    spec.submodule_search_locations = within
    return spec


def _own(name: str, places: Iterable[str]) -> bool:
    """Whether any of `places`, where the module `name` lies, is the user's: no distribution's, the standard
    library's or Dew's."""
    top = name.partition(".")[0]
    return top != "dew" and any(_sources.own_place(Path(place).resolve(), top) for place in places)


def users(name: str) -> bool:
    """Whether the top-level package of the module `name` is the user's."""
    top = name.partition(".")[0]
    spec = _found(top)
    return spec is not None and _own(top, (*((spec.origin,) if spec.has_location and spec.origin else ()),
                                           *(spec.submodule_search_locations or ())))


def stated(name: str) -> bool:
    """Whether an import of the module `name` is one a statement holds: of the user's (`users`), or of a
    package that is not there, which may yet be."""
    return users(name) or _found(name.partition(".")[0]) is None


@functools.cache
def _read(held: bytes, path: str, around: str) -> _module_source.Source:
    """The module of the bytes `held`, whose relative imports start from the package `around`: read once for
    as long as its file holds them, a statement asking for each module it reaches many times."""
    return _module_source.read(held, path, lambda module, level: named(module, level, around))


class _Files(Mapping[str, str]):
    """The user's modules' files by their names, each found as it is asked for (`_found`) and read as Python
    reads it."""

    def __init__(self) -> None:
        self.asked: dict[str, importlib.machinery.ModuleSpec | None] = {}
        self.sources: dict[str, _module_source.Source] = {}

    def __getitem__(self, name: str) -> str:
        if name not in self.asked:
            spec = _found(name)
            held = spec is not None and spec.has_location and spec.origin and _own(name, (spec.origin,))
            self.asked[name] = spec if held else None
        if (spec := self.asked[name]) is None or spec.origin is None:
            raise KeyError(name)
        return spec.origin

    def __iter__(self) -> Iterator[str]:
        return (name for name, spec in self.asked.items() if spec is not None)

    def __len__(self) -> int:
        return sum(1 for _ in self)

    def source(self, name: str) -> _module_source.Source:
        """The file of the module `name`, read once."""
        if (found := self.sources.get(name)) is None:
            path, spec = self[name], self.asked[name]
            loader = None if spec is None else spec.loader
            held = loader.get_data(path) if isinstance(loader, _Reading) else Path(path).read_bytes()
            around = name if folders(name) is not None else name.rpartition(".")[0]
            found = self.sources[name] = _read(held, path, around)
        return found

    def origin(self, name: str) -> str | None:
        """The full name of what the full name `name` reads, followed through the imports of the user's
        modules it is taken from: a library's or Python's; None of one of theirs, a function or a value they
        define; and its last name alone, `?.` before it, where their files do not tell."""
        met: set[str] = set()
        while name not in met and not name.startswith("?"):
            met.add(name)
            held = next((held for end in range(name.count("."), 0, -1)
                         if (held := ".".join(name.split(".")[:end])) in self), None)
            if held is None:
                return name
            attribute, *rest = name[len(held) + 1:].split(".")
            said = self.source(held).bound.get(attribute)
            if not isinstance(said, _module_source.Taken):
                return None if said is not None and not rest else f"?.{name.rpartition('.')[2]}"
            name = ".".join([said.module, *([said.name] if said.name is not None else []), *rest])
        return f"?.{name.rpartition('.')[2]}"

    def looked_up(self, name: str) -> frozenset[str]:
        """The names the module `name` looks up of others, any of them (`*`) where it does not say which, by
        what it asks (`dew._module_source.Source.asks`), each told by its origin; of one it takes every name
        of (`.*`), by any that module binds."""
        left, met = [*self.source(name).asks], set()
        found: set[str] = set()
        while left:
            if (each := left.pop()) in met:
                continue
            met.add(each)
            module, _, last = each.name.rpartition(".")
            if last == "*" and module in self:
                source = self.source(module)
                left += [*(_module_source.Asked(f"{module}.{bound}", None) for bound in source.bound),
                         *(asked for asked in source.asks if asked.name.endswith(".*"))]
            elif (origin := self.origin(each.name)) is not None:
                found |= _module_source.looked_up(each._replace(name=origin))
        return frozenset(found)

    def proves(self, name: str, attribute: str) -> bool:
        """Whether the file of the loaded module `name` says what its `attribute` is, so nothing set it: what
        it defines or assigns there (`dew._module_source.defines`), or what its import takes, as the module it
        takes it from holds it."""
        source, module = self.source(name), sys.modules[name]
        said, held = source.bound.get(attribute), vars(module)[attribute]
        if not isinstance(said, _module_source.Taken):
            return _module_source.defines(source, attribute, held, module)
        taken = said.module if said.name is None else f"{said.module}.{said.name}"
        return held is sys.modules.get(taken, module) or (
            said.name is not None and said.module in sys.modules
            and vars(sys.modules[said.module]).get(said.name, module) is held)

    def absent(self) -> Iterator[str]:
        """The names asked for of modules that are not there, neither at the top nor where a package of the
        user's might hold them: an import of one fails each time, until a file is put there. One the package's
        own code binds is that value, and one set on a loaded package, which stands there, is that."""
        for name in [name for name, spec in self.asked.items() if spec is None]:
            around, _, bound = name.rpartition(".")
            if not around:
                if name and _found(name) is None:
                    yield name
            elif users(name) and folders(around) is not None and _found(name) is None:
                code = self.source(around).code if around in self else None
                if code is None or not any(step.opname in ("STORE_NAME", "STORE_GLOBAL") and
                                           step.argval == bound for step in dis.get_instructions(code)):
                    yield name

    def standing(self, modules: Iterable[str], read: Set[str]) -> Mapping[str, object]:
        """What the loaded among `modules`, and among the packages of no file asked of, hold by the names
        `read` that no file of theirs proves (`proves`), by its full name: a program set it, or their own run
        computed it."""
        asked = {name.rpartition(".")[0] for name in self.asked}
        found: dict[str, object] = {}
        for name in sorted({*modules, *asked}):
            module = sys.modules.get(name)
            if not isinstance(module, types.ModuleType) or not (
                    name in self or _sources.own_namespace(module)):
                continue
            for attribute, held in sorted(vars(module).items()):
                if (attribute not in _module_source.OF_PYTHON and not read.isdisjoint({"*", attribute})
                        and held is not sys.modules.get(f"{name}.{attribute}", module)
                        and not (name in self and self.proves(name, attribute))):
                    found[f"{name}.{attribute}"] = held
        return found


@runtime_checkable
class _Reading(Protocol):
    """A loader that reads a module's file, one within an archive too."""

    def get_data(self, path: str) -> bytes: ...


class _Run(NamedTuple):
    """What imports run of the user's: the modules by name, their `files`, and the places in them that import
    by a name their code computes."""

    files: _Files
    modules: frozenset[str]
    computed: tuple[str, ...]


class _Walked(NamedTuple):
    """What a module's code of some bytes imports (`dew._imports.Walk`), and what that was told by (`_reads`):
    kept for a later statement, which reads the file again but parses it no more."""

    summary: _imports.SeededModule
    reads: Mapping[str, str | bytes | None]


_WALKED: dict[tuple[str, bytes], _Walked] = {}


def _reads(files: _Files, summary: _imports.SeededModule) -> dict[str, str | bytes | None]:
    """What a module's `summary` depends on beyond its own bytes: where each module it looked for is, and the
    bytes of each package whose table of lazy exports it read, None of one with no file now."""
    _, _, looked, tables = summary
    return {**{name: files.get(name) for name in looked},
            **{f"{package}:table": files.source(package).held if package in files else None
               for package in tables}}


def _run(asked: Iterable[Import]) -> _Run:
    """What the imports `asked` run of the user's (`_Run`): the modules they name or take, the packages around
    them, and those that these import in turn anywhere in their code (`dew._imports.Walk`)."""
    files = _Files()
    walk = _imports.Walk(files, lambda name: files.source(name).held if files.source(name).code else b"")

    def walked(module: str) -> _imports.SeededModule | None:
        found = _WALKED.get((module, files.source(module).held))
        return None if found is None or found.reads != _reads(files, found.summary) else found.summary
    roots: set[str] = set()
    for each in asked:
        if stated(each.module):
            roots |= walk.ours(each.module)
            roots |= {name for taken in each.taken
                      if taken != "*" and walk.holds(name := f"{each.module}.{taken}")}
    with walk.seeding(walked):
        modules, computed = walk.closure(*roots)
    for module in modules:
        imported, sites, looked, tables = walk.module_entry(module)
        summary = frozenset(imported), tuple(sites), frozenset(looked), tuple(tables)
        _WALKED[module, files.source(module).held] = _Walked(summary, _reads(files, summary))
    return _Run(files, modules, computed)


def _sourced(path: str) -> bool:
    """Whether the file `path` is a module's source, not an extension or compiled code alone."""
    return path.endswith(tuple(importlib.machinery.SOURCE_SUFFIXES))


def there(name: str) -> bool:
    """Whether there is a module `name`."""
    return _found(name) is not None


def reaches(asked: Iterable[Import], paths: Collection[str], known: Collection[str]) -> bool:
    """Whether what the imports `asked` run may reach a module of the files `paths`, or use one of `known`, by
    its full name (`dew._module_source.Source.may_use`), as it is imported or called, by what their files say;
    one that leaves its imports, or a name it reads of a module, unsaid, or has no source, may."""
    files, modules, computed = _run(asked)
    return bool(computed) or any(
        not _sourced(path := files[name]) or path in paths
        or files.source(name).may_use(known) or not files.looked_up(name).isdisjoint(
            {"*", *(each.rpartition(".")[2] for each in known)}) for name in modules)


def imported_code(asked: Iterable[Import], read: Collection[str],
                  digest: Callable[[types.CodeType], str]) -> ImportedCode:
    """The code of the user's modules that the imports `asked` run (`_run`). Each is told by its code's
    `digest`, one Python cannot compile by its bytes, and one that is not there as `absent`
    (`_Files.absent`): an import of either fails each time, until its file is another. A package with no file
    of its own (`__init__.py`) has no code. What a loaded one holds that its file does not prove stands beside
    it, by each name that this code, or the code that asks (`read`), reads of a module (`_Files.standing`)."""
    asked = [*asked]
    files, modules, computed = _run(asked)
    read = {*read, *(taken for each in asked for taken in each.taken if taken == "*")}
    told: dict[str, str] = {}
    apart = []
    for name in sorted(modules):
        source = files.source(name)
        code = source.code
        told[name] = hashlib.sha256(source.held).hexdigest() if code is None else digest(code)
        read |= source.reads | files.looked_up(name)
        if not _sourced(files[name]):
            apart.append(f"{name}:<module>:<no source>")
        elif name not in sys.modules and code is not None and "__path__" in code.co_names:
            apart.append(f"{name}:<module>:__path__")
    standing = files.standing(modules, read)
    lacking = {name: "absent" for name in files.absent() if name not in standing}
    return ImportedCode({**lacking, **told}, standing, (*computed, *apart))
