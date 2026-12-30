"""The tests that compile for a GPU target, one a line (`tests/file.py::test_name`, its parameters apart),
sorted, nothing else on stdout: those a Rime release runs at its pin (dew-ops `rime-release.sh check`), whose
plans for a GPU generation a pin changes, beside the train, which runs every test.

    python tests/compile_inventory.py [PATH ...]   every test of `tests`, or of each PATH, CI's selection

A test compiles for a GPU target where its code, that of the tests' own functions, classes, tables and the
fixtures it names, however deep, or one of its parameters puts a GPU target in force (`generation.assumed`,
`compile_only_gpus`, `gpu_mesh`) or names one of the roster's (`targets.TARGETS`, a target, or a generation,
SKU, alias or CUDA architecture of one, alone or as a word of a string): a test whose generations a table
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
    """The objects that put a GPU target in force or hold the roster, by identity, and the roster's names."""
    from dew.nn.kernels import generation, targets

    every = [*targets.TARGETS.values(), *targets.SKU_TARGETS.values()]
    # Each generation's CUDA architecture as Rime's planner names it (`rows_dispatch.target_sm`: `sm_90a`),
    # and without its suffix (`sm_80`).
    architectures = {f"sm_{major}{minor}{suffix}" for major, minor in filter(None, map(targets.capability,
                                                                                         targets.TARGETS))
                     for suffix in ("", "a")}
    names = {*targets.TARGETS, *(sku for sku, _ in targets.SKU_TARGETS), *architectures,
             *(name for each in every for name in (each.generation, each.device_kind, *each.aliases))}
    held = (generation.assumed, generation.compile_only_gpus, generation.gpu_mesh, targets.TARGETS,
            targets.SKU_TARGETS)
    return frozenset(map(id, held)), frozenset(names)


def _tests_own(value) -> bool:
    """Whether `value` (a module, a function, a class or an instance of one) is the tests' own."""
    if isinstance(value, types.FunctionType):
        return value.__code__.co_filename.startswith(str(TESTS))
    if not inspect.ismodule(value):
        value = sys.modules.get((value if isinstance(value, type) else type(value)).__module__)
    return str(getattr(value, "__file__", None) or "").startswith(str(TESTS))


def _named(code: types.CodeType, scope: dict) -> Iterator:
    """What `code` names, its nested functions' with it: its globals, attributes of the tests' and Dew's
    modules among them or it imports (`generation.assumed`, `kernel_compile.lowered_for`), its constants."""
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
                module.__name__.split(".")[0] == "dew" or _tests_own(module)):
            modules.add(module)
            pending.extend(getattr(module, name) for name in names if hasattr(module, name))
    yield from found
    yield from (getattr(module, name) for module in modules for name in names if hasattr(module, name))
    yield from constants


def _held(cells: tuple[types.CellType, ...]) -> Iterator:
    """What a closure's `cells` hold, a cell its function has not yet assigned holding nothing."""
    for cell in cells:
        try:
            contents = cell.cell_contents
        except ValueError:
            continue
        yield contents


def _parts(value) -> Iterator:
    """What a GPU target held in `value` would be found in: a tests' function's names, closure and defaults, a
    class's members, a table's entries, the function a decorator wrapped (`jax.jit`'s, `functools.cache`'s).
    """
    if isinstance(value, types.MethodType | staticmethod | classmethod):
        yield value.__func__
    elif isinstance(value, functools.partial):
        yield from (value.func, *value.args, *value.keywords.values())
    elif isinstance(value, property):
        yield from (value.fget, value.fset)
    elif isinstance(value, types.FunctionType) and _tests_own(value):
        yield from _named(value.__code__, value.__globals__)
        yield from _held(value.__closure__ or ())
        yield from (*(value.__defaults__ or ()), *(value.__kwdefaults__ or {}).values())
    elif isinstance(value, type) and _tests_own(value):
        yield from vars(value).values()
    elif isinstance(value, dict):
        yield from (*value.keys(), *value.values())
    elif isinstance(value, list | tuple | set | frozenset):
        yield from value
    elif dataclasses.is_dataclass(value) and not isinstance(value, type) and _tests_own(value):
        yield from (getattr(value, field.name) for field in dataclasses.fields(value))
    elif callable(value) and isinstance(wrapped := getattr(value, "__wrapped__", None), types.FunctionType):
        yield wrapped


def _requested(test, used: tuple[str, ...]) -> Iterator:
    """The fixtures `test` names, as its module or the tests' conftest defines them, and theirs in turn: its
    own arguments' and those its marks use (`used`, `pytest.mark.usefixtures`), never an autouse fixture's,
    which every test takes."""
    function = inspect.unwrap(getattr(test, "__func__", test))
    # The test's module's and the tests' conftest's, where one is collected.
    scopes = (function.__globals__, *(vars(each) for each in (sys.modules.get("conftest"),) if each))
    pending, read = [*inspect.signature(function).parameters, *used], set()
    while pending:
        name = pending.pop()
        if name in read:
            continue
        read.add(name)
        found = next((scope[name] for scope in scopes if name in scope), None)
        if found is not None:
            yield found
            fixture = inspect.unwrap(found)
            if isinstance(fixture, types.FunctionType):
                pending.extend(inspect.signature(fixture).parameters)


def _named_in(value: str, names: frozenset[str]) -> bool:
    """Whether `value` is one of the roster's `names` or holds one as a word (a program's source a test runs
    in a fresh process, a target a planner is asked of)."""
    return value in names or not names.isdisjoint(re.findall(r"\w+", value))


def compiles(test, params: dict, used: tuple[str, ...] = ()) -> bool:
    """Whether `test` (a test's function) with `params` and the fixtures its marks use puts a GPU target in
    force or names one."""
    from dew.nn.kernels.targets import GpuTarget

    held, names = _entries()
    # A decorated test past its decorators' wrappers (functools.wraps', Hypothesis' `given`, whose closure
    # holds it).
    wrapper = _held(getattr(test, "__closure__", None) or ())
    pending, read = [inspect.unwrap(test), *wrapper, *_requested(test, used), *params.values()], set()
    while pending:
        value = pending.pop()
        if id(value) in read:
            continue
        read.add(id(value))
        named = isinstance(value, str) and _named_in(value, names)
        if named or id(value) in held or isinstance(value, GpuTarget):
            return True
        pending.extend(_parts(value))
    return False


class _Inventory:
    def __init__(self):
        self.listed: set[str] = set()
        self.failed: list[str] = []

    def pytest_collectreport(self, report):
        if report.failed:
            self.failed.append(report.nodeid)

    def pytest_collection_finish(self, session):
        for item in session.items:
            callspec = getattr(item, "callspec", None)
            params = callspec.params if callspec else {}
            used = tuple(name for mark in item.iter_markers("usefixtures") for name in mark.args)
            if isinstance(item, pytest.Function) and compiles(item.obj, params, used):
                self.listed.add(item.nodeid.split("[")[0])


def main(paths: list[str]) -> int:
    inventory = _Inventory()
    with contextlib.redirect_stdout(sys.stderr):
        code = pytest.main(["--collect-only", "-q", "-p", "no:cacheprovider", "--rootdir", str(TESTS.parent),
                            "-c", str(TESTS.parent / "pyproject.toml"), *(paths or [str(TESTS)])],
                           plugins=[inventory])
    if code != pytest.ExitCode.OK or inventory.failed:
        print(f"collection failed ({code}): {inventory.failed}", file=sys.stderr)
        return 1
    print("\n".join(sorted(inventory.listed)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
