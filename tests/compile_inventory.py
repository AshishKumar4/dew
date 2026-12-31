"""The tests that compile for a GPU target, one a line (`tests/file.py::test_name`, its parameters apart),
sorted, nothing else on stdout: those a Rime release runs at its pin (dew-ops `rime-release.sh check`), whose
plans for a GPU generation a pin changes, beside the train, which runs every test.

    python tests/compile_inventory.py [PATH ...]   every test of `tests`, or of each PATH, CI's selection

A test compiles for a GPU target where its code, that of the collected tests' own functions, classes, tables
and the fixtures it requests, however deep, or one of its parameters puts a GPU target in force
(`generation.assumed`, `compile_only_gpus`, `gpu_mesh`, a kernel's `interpret_on_cpu`, which interprets it as
a GPU) or names one of the roster's (`targets.TARGETS`, a target, or a generation, SKU, device kind, alias or
CUDA architecture of one, in any case, alone or as a word of a string): a test whose generations a table
derives from the roster (`test_declared_cells_memory`'s `FAMILIES`) is one, as one naming its H100 in a
helper or a fixture, or its `sm_90a` to a planner. Fails, listing nothing, where a file fails to collect,
so a broken import never reads as a shorter list."""

import contextlib
import dataclasses
import functools
import inspect
import re
import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent


@functools.cache
def _entries() -> tuple[frozenset[int], frozenset[str]]:
    """The objects that put a GPU target in force or hold the roster, by identity, and the names that name
    one, casefolded as Rime resolves them (`targets.named_target`): the roster's generations, SKUs, device
    kinds and aliases, each generation's CUDA architecture as Rime's planner names it (`sm_90a`,
    `rows_dispatch.target_sm`) and without its suffix (`sm_80`), and the argument by which a kernel is
    interpreted on the host as a GPU (`xla_products.interpreted_context`'s, which assumes one)."""
    from dew.nn.kernels import generation, targets, xla_products

    every = [*targets.TARGETS.values(), *targets.SKU_TARGETS.values()]
    architectures = {f"sm_{major}{minor}{suffix}" for major, minor in filter(None, map(targets.capability,
                                                                                         targets.TARGETS))
                     for suffix in ("", "a")}
    names = {*targets.TARGETS, *(sku for sku, _ in targets.SKU_TARGETS), *architectures,
             *(name for each in every for name in (each.generation, each.device_kind, *each.aliases)),
             *inspect.signature(xla_products.interpreted_context).parameters}
    held = (generation.assumed, generation.compile_only_gpus, generation.gpu_mesh,
            generation.interpreted_target, xla_products.interpreted_context, targets.TARGETS,
            targets.SKU_TARGETS)
    return frozenset(map(id, held)), frozenset(name.casefold() for name in names)


def _named_in(value: str, names: frozenset[str]) -> bool:
    """Whether `value` is one of `names` or holds one as a word, whole or between its underscores (a
    program's source a test runs in a fresh process, a target a planner is asked of, `sm90_fp8`)."""
    folded = value.casefold()
    words = {*re.findall(r"\w+", folded), *re.findall(r"[^\W_]+", folded)}
    return folded in names or not names.isdisjoint(words)


def _held(cells: tuple[types.CellType, ...]) -> Iterator:
    """What a closure's `cells` hold, a cell its function has not yet assigned holding nothing."""
    for cell in cells:
        try:
            contents = cell.cell_contents
        except ValueError:
            continue
        yield contents


@dataclasses.dataclass(frozen=True)
class _Walk:
    """What a test reaches among the collected tests' own code, under `roots` (the tests' directory and each
    path collected)."""

    roots: tuple[str, ...]

    def own(self, value) -> bool:
        """Whether `value` (a module, a function, a class or an instance of one) is the collected tests'."""
        if isinstance(value, types.FunctionType):
            return value.__code__.co_filename.startswith(self.roots)
        if not inspect.ismodule(value):
            value = sys.modules.get((value if isinstance(value, type) else type(value)).__module__)
        return str(getattr(value, "__file__", None) or "").startswith(self.roots)

    def named(self, code: types.CodeType, scope: dict) -> Iterator:
        """What `code` names, its nested functions' with it: its globals, attributes of the tests' and Dew's
        modules among them or it imports (`generation.assumed`, `kernel_compile.lowered_for`), its
        constants (a call's keywords among them)."""
        names, constants, codes = set(), [], [code]
        while codes:
            each = codes.pop()
            names.update(each.co_names)
            for constant in each.co_consts:
                (codes if isinstance(constant, types.CodeType) else constants).append(constant)
        found = [scope[name] for name in names if name in scope]
        modules, pending = set(), [*found, *(sys.modules.get(name) for name in names)]
        while pending:
            module = pending.pop()
            if inspect.ismodule(module) and module not in modules and (
                    module.__name__.split(".")[0] == "dew" or self.own(module)):
                modules.add(module)
                pending.extend(getattr(module, name) for name in names if hasattr(module, name))
        yield from found
        yield from (getattr(module, name) for module in modules for name in names if hasattr(module, name))
        yield from constants

    def parts(self, value) -> Iterator:
        """What a GPU target held in `value` would be found in: a tests' function's names, closure and
        defaults, a class's members, a table's entries, the function a decorator wrapped (`jax.jit`'s,
        `functools.cache`'s)."""
        if isinstance(value, types.MethodType | staticmethod | classmethod):
            yield value.__func__
        elif isinstance(value, functools.partial):
            yield from (value.func, *value.args, *value.keywords.values())
        elif isinstance(value, property):
            yield from (value.fget, value.fset)
        elif isinstance(value, types.FunctionType) and self.own(value):
            yield from self.named(value.__code__, value.__globals__)
            yield from _held(value.__closure__ or ())
            yield from (*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values())
        elif isinstance(value, type) and self.own(value):
            yield from vars(value).values()
        elif isinstance(value, dict):
            yield from (*value.keys(), *value.values())
        elif isinstance(value, list | tuple | set | frozenset):
            yield from value
        elif dataclasses.is_dataclass(value) and not isinstance(value, type) and self.own(value):
            yield from (getattr(value, field.name) for field in dataclasses.fields(value))
        elif callable(value) and isinstance(inner := getattr(value, "__wrapped__", None), types.FunctionType):
            yield inner

    def compiles(self, item: pytest.Function) -> bool:
        """Whether `item`, its function with its parameters and the fixtures it requests, puts a GPU target
        in force or names one."""
        from dew.nn.kernels.targets import GpuTarget

        held, names = _entries()
        callspec = getattr(item, "callspec", None)
        # A decorated test past its decorators' wrappers (functools.wraps', Hypothesis' `given`, whose
        # closure holds it).
        pending = [inspect.unwrap(item.obj), *_held(getattr(item.obj, "__closure__", None) or ()),
                   *_requested(item), *(callspec.params.values() if callspec else ())]
        read = set()
        while pending:
            value = pending.pop()
            if id(value) in read:
                continue
            read.add(id(value))
            named = isinstance(value, str) and _named_in(value, names)
            if named or id(value) in held or isinstance(value, GpuTarget):
                return True
            pending.extend(self.parts(value))
        return False


def _requested(item: pytest.Function) -> Iterator:
    """The fixtures `item` requests, its arguments' and those its marks use (`pytest.mark.usefixtures`), as
    pytest resolves them for it (each definition of a name, an override's with the one it overrides, one
    registered under another `name=` too), and theirs in turn: never an autouse fixture's, which every test
    takes."""
    info = item._fixtureinfo
    pending = [*info.argnames, *(name for mark in item.iter_markers("usefixtures") for name in mark.args)]
    read = set()
    while pending:
        name = pending.pop()
        if name in read:
            continue
        read.add(name)
        for definition in info.name2fixturedefs.get(name, ()):
            yield definition.func
            pending.extend(definition.argnames)


class _Inventory:
    def __init__(self, walk: _Walk):
        self.walk = walk
        self.listed: set[str] = set()
        self.failed: list[str] = []

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.append(report.nodeid)

    def pytest_collection_finish(self, session):
        self.listed.update(item.nodeid.split("[")[0] for item in session.items
                           if isinstance(item, pytest.Function) and self.walk.compiles(item))


def main(paths: list[str]) -> int:
    paths = paths or [str(TESTS)]
    roots = {str(TESTS), *(str(Path(path).resolve()) for path in paths)}
    inventory = _Inventory(_Walk(tuple(sorted(roots))))
    with contextlib.redirect_stdout(sys.stderr):
        code = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "--rootdir", str(TESTS.parent),
                            "-c", str(TESTS.parent / "pyproject.toml"), *paths], plugins=[inventory])
    if code != pytest.ExitCode.OK or inventory.failed:
        print(f"collection failed ({code}): {inventory.failed}", file=sys.stderr)
        return 1
    print("\n".join(sorted(inventory.listed)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
