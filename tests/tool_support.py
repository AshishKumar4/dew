"""Source-file loading for tools exercised by several test suites, git in a test's scratch repository, and a
node session's side of a measurement window."""

import contextlib
import functools
import os
import runpy
import subprocess
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[1]
loaded: Callable[[str, Path | str], ModuleType] = runpy.run_path(
    str(REPO_ROOT / "tools" / "reference_source.py"))["loaded"]
"""tools/reference_source.py's file-as-module loader, which `load` uses, taken by its path: test workers
import this module (process_support.py) in processes that see tests/ and src alone, never the checkout's
root that holds `tools`."""


def load(name: str, directory: str = "tools") -> ModuleType:
    """The repository's `directory/name.py` as the module `name_under_test`,
    registered before it runs so its dataclasses resolve their module (`reference_source.loaded`)."""
    return loaded(f"{name}_under_test", REPO_ROOT / directory / f"{name}.py")


def descriptors() -> set[tuple[str, str]]:
    """This process's open descriptors, each beside what it is open on. What a call left open is what these
    hold past those before it: a count, or the numbers alone, also fall as the garbage of an earlier test
    closes (row 21865), and hide a leak at a number that closing freed."""
    found = set()
    for number in os.listdir("/proc/self/fd"):
        with contextlib.suppress(FileNotFoundError):  # The listing's own, closed since.
            found.add((number, os.readlink(f"/proc/self/fd/{number}")))
    return found


@functools.cache
def scheduler_oracles() -> ModuleType:
    """tools/float64_schedulers.py, the schedulers' independent float64 oracles, loaded once with its family
    modules beside it (tools/float64_oracle.py and the rest, `run_from`), so every test reads one class of
    each oracle."""
    with run_from("float64_schedulers", "tools") as module:
        return module


@contextmanager
def run_from(name: str, directory: str) -> Iterator[ModuleType]:
    """`directory/name.py` loaded as `load` loads it, with its directory first on sys.path while held: a
    script run from its directory, which imports its siblings. A sibling named as another of the
    repository's modules on the path is the script's while held alone: a cached namesake is set aside and
    put back after, and the sibling leaves the cache, so neither import reads the other's module (rows 7329
    to 7333)."""
    path = REPO_ROOT / directory
    shared = {script.stem for script in path.glob("*.py") if _named_elsewhere(script.stem, path)}
    aside = {module: sys.modules.pop(module) for module in shared if module in sys.modules}
    sys.path.insert(0, str(path))
    try:
        yield load(name, directory)
    finally:
        sys.path.remove(str(path))
        for module in shared:
            sys.modules.pop(module, None)
        sys.modules.update(aside)


def _named_elsewhere(name: str, directory: Path) -> bool:
    """Whether an import of `name` reads one of the repository's modules outside `directory`: one cached
    under that name, or one in another of sys.path's directories of the repository."""
    def outside(location: Path) -> bool:
        return location.is_relative_to(REPO_ROOT) and not location.is_relative_to(directory)
    cached = getattr(sys.modules.get(name), "__file__", None)
    if cached is not None and outside(Path(cached).resolve().parent):
        return True
    return any(outside(root) and (root / f"{name}.py").is_file()
               for root in {Path(entry).resolve() for entry in sys.path if entry})


def git(root: Path, *arguments: str) -> str:
    """Git in the scratch repository `root`, its author and committer named, its output returned; a
    failure raises."""
    return subprocess.run(["git", "-C", str(root), *arguments], check=True, capture_output=True, text=True,
                          env={**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t",
                               "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}).stdout


def linted(root: Path, files: dict[str, str]) -> list[tuple[str, int, str]]:
    """`files` written into a sparx checkout at `root`, each finding tools/lint_slop.py reports in it as
    (path, line, code)."""
    lint = load("lint_slop")
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text)
    modules = list(lint.collect(["src/sparx", "tests", "tools"], root, "sparx"))
    return sorted((finding.path, finding.line, finding.code)
                  for module in modules for finding in lint.check(module))


def lint_module(lint: ModuleType, root: Path, parts: tuple[str, ...], body: str):
    """`body` written at `parts` under `root`, a checkout of that one file, as `lint` (tools/lint_slop.py)
    collects it."""
    import textwrap

    path = root.joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(body))
    [module] = lint.collect(["/".join(parts)], root, "dew")
    return module


def lint_codes(lint: ModuleType, root: Path, parts: tuple[str, ...], body: str) -> list[str]:
    """The codes `lint` reports for `body` written at `parts` under `root` (`lint_module`)."""
    return [finding.code for finding in lint.check(lint_module(lint, root, parts, body))]
