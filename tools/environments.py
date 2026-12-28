#!/usr/bin/env python3
"""A checkout's own locked environment, or a reference's, built once and shared.

    python tools/environments.py TREE [--lock cpu|cuda12|cuda13] [--cache DIR]
    python tools/environments.py --reference NAME [--python 3.12] [--cache DIR] -- INSTALL...
    python tools/environments.py --evict BYTES [--cache DIR | --of LOCK FOLDER...]

The first prints the Python of TREE's environment: TREE's `locks/<lock>.txt`
installed by TREE's own tools/install_environment.sh at TREE's .python-version,
into CACHE/<lock>-<digest of those three files>. The lock defaults to the one
this machine installs (`machine_lock`). Checkouts whose three files agree share
one environment; a caller runs each checkout's own code with its `src` first on
PYTHONPATH, ahead of the Dew the environment holds. The second prints the
Python of a reference environment (torch's, an engine's): INSTALL, uv pip
install's arguments, installed into CACHE/NAME-<digest of INSTALL, the lines
of each file it reads (requirements, constraints, overrides, and the files they
read) in place of its path> (`reference`). The third deletes CACHE's environments
that nothing uses, or, of those kept elsewhere, the ones named by their lock files
and folders, and one more while less than BYTES are free on their disk (`evict`):
run with the rights of whoever may write there, as it follows what it finds.

The standard library alone, so it runs on a machine that holds no environment
yet: tools/perf_gate.py builds each tree's with it, and so do GPU sessions.
"""

import argparse
import contextlib
import fcntl
import functools
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import Path

from reference_source import loaded


@functools.cache
def _builds():
    """dew._builds, this checkout's own, loaded by its path: Dew's
    package imports JAX, which no environment holds yet."""
    return loaded("dew_builds", Path(__file__).resolve().parents[1] / "src" / "dew" / "_builds.py")


CACHE = Path(_builds().dew_cache_dir()) / "environments"
"""Where the environments are kept by default, beside Dew's other caches (`dew._builds.dew_cache_dir`)."""


class Unlocked(Exception):
    """A checkout without the files its environment is built from: one older than the locks."""


def machine_lock() -> str:
    """The lock this machine installs: the newest of JAX's CUDA builds its
    NVIDIA driver and GPUs run (`dew._builds`), else cpu, where
    Dew's own runtime check speaks for a GPU no build runs on
    (`dew._devices.cpu_only_refusal`)."""
    builds = _builds()
    if shutil.which("nvidia-smi") is None:
        return "cpu"
    answer = subprocess.run(builds.QUERY, capture_output=True, text=True)
    return builds.newest_build(builds.listed_gpus(answer.stdout if answer.returncode == 0 else None)) or "cpu"


def built(venv: Path, python: str, install: Callable[[Path], list[str]], cwd: Path | None = None) -> Path:
    """The Python of `venv`, created at Python `python` and filled by `install`'s command for the
    environment's Python (run in `cwd`) first if no finished build exists. Builders of one environment take
    turns on a lock file beside it, and a build that never finished is started over. The cache grows by a
    build alone, which first makes room: the environments nothing asked for in `UNUSED_SECONDS` go, but one a
    process runs in, each of which holds the environment's `.used` file from its start (`HOLDS`)."""
    executable = venv / "bin" / "python"
    venv.parent.mkdir(parents=True, exist_ok=True)
    with open(venv.parent / f"{venv.name}.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        if not (venv / "complete").is_file():
            evict(kept(venv.parent))
            if venv.exists():
                shutil.rmtree(venv)
            # Each uv call names its interpreter, so no UV_PYTHON or environment of the caller's is used.
            subprocess.run(["uv", "venv", "-q", "--python", python, str(venv)], check=True)
            subprocess.run(install(executable), cwd=cwd, check=True)
            (venv / "complete").touch()
        [packages] = venv.glob("lib/python*/site-packages")
        # A new one, or one built before any held, but none its owner sealed.
        holds = packages / "environment_used.pth"
        if not holds.is_file() and not sealed(packages):
            used = venv.parent / f"{venv.name}.used"
            used.touch()
            holds.write_text(HOLDS.format(used=str(used)))
    return executable


UNUSED_SECONDS = 2 * 24 * 3600
"""How long an environment nothing asked for is kept."""
ASKED_SECONDS = 3600
"""How long one is kept after it was asked for however full the disk: its asker is about to run in it."""
HOLDS = ("import fcntl, sys; sys.environment_used = open({used!r}); "
         "fcntl.flock(sys.environment_used, fcntl.LOCK_SH)\n")
"""What an environment's interpreter runs as it starts (a `.pth` line of its site-packages): its `.used` file
locked shared for the process's life, which holds in another process namespace too (a CI task's)."""


def sealed(folder: Path) -> bool:
    """Whether `folder` of an environment is read-only by its mode, as a session of the CI's or a wave's makes its
    own and checks each file of it after: its owner's to change. By the mode, which root's access passes over."""
    return not folder.stat().st_mode & 0o222


def kept(cache: Path) -> list[tuple[Path, Path]]:
    """Each environment of `cache` by its lock file and its folder."""
    return [(lock, lock.with_suffix("")) for lock in cache.glob("*.lock")]


def last_asked(lock: Path, folder: Path) -> float:
    """When the environment `folder` was last asked for: each ask opens its `lock` for writing, which dates it
    (`built`). One no lock was made for yet is as old as its folder."""
    made = folder.stat().st_mtime
    try:
        return lock.stat().st_mtime
    except FileNotFoundError:
        return made


def evict(environments: Iterable[tuple[Path, Path]], free: int = 0) -> None:
    """Of `environments`, each its lock file and its folder, those nothing asked for in `UNUSED_SECONDS`
    deleted, and, on each disk with less than `free` bytes then free, the one least recently asked for, but
    none asked for in `ASKED_SECONDS`. One a disk a call, so that whoever keeps several caches on a disk takes
    from each in turn."""
    asked: list[tuple[float, Path, Path]] = []
    for lock, folder in environments:
        with contextlib.suppress(FileNotFoundError):  # Another evictor's, since this one listed it.
            asked.append((last_asked(lock, folder), lock, folder))
    disks: dict[int, list[tuple[Path, Path]]] = {}
    for _, lock, folder in sorted(asked):
        if not dropped(lock, folder, UNUSED_SECONDS):
            disks.setdefault(folder.parent.stat().st_dev, []).append((lock, folder))
    for left in disks.values():
        if shutil.disk_usage(left[0][1].parent).free < free:
            any(dropped(*each, ASKED_SECONDS) for each in left)


def dropped(lock: Path, folder: Path, seconds: float) -> bool:
    """Whether the environment `folder` was deleted, as it is if nothing asked for it in `seconds`. One being
    built or run in is left, its `lock` or its `.used` file held, as is one made read-only, which its owner
    removes."""
    with contextlib.ExitStack() as held:
        for path in lock, folder.with_name(f"{folder.name}.used"):
            if path.exists():
                try:
                    # Opened without waiting, as a pipe in its place would for its writer.
                    opened = open(os.open(path, os.O_RDONLY | os.O_NONBLOCK))
                    fcntl.flock(held.enter_context(opened), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return False
        if not folder.exists():  # Another evictor's, since this one listed it.
            return False
        unused = time.time() - last_asked(lock, folder)
        if unused <= seconds or sealed(folder):
            return False
        # Its mark first: one half deleted as this is stopped is built again when asked for.
        (folder / "complete").unlink(missing_ok=True)
        shutil.rmtree(folder)
        print(f"evicted {folder.name}, unused for {unused / 3600:.0f} h", file=sys.stderr)
        return True


def environment(tree: Path, lock: str, cache: Path = CACHE) -> Path:
    """The Python of `tree`'s environment for `lock` (`built`)."""
    tree, cache = tree.resolve(), cache.resolve()
    files = [tree / "locks" / f"{lock}.txt", tree / "tools" / "install_environment.sh",
             tree / ".python-version"]
    if missing := [str(path.relative_to(tree)) for path in files if not path.is_file()]:
        raise Unlocked(f"{tree} has no {', '.join(missing)}")
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in files)).hexdigest()[:12]
    return built(cache / f"{lock}-{digest}", files[2].read_text().strip(),
                 lambda python: ["sh", "tools/install_environment.sh", lock, "-q", "--python", str(python)],
                 cwd=tree)


FILED = ("-r", "--requirements", "-c", "--constraint", "--constraints", "--override", "--overrides")
"""uv pip install's options whose argument is a file it reads: a reference is named by those files' lines."""
NESTED = re.compile(r"^(?:-r|-c|--requirements?|--constraints?)(?:=|\s+)?(.+)$")
"""A line of a requirements, constraints or overrides file that reads another file, relative to its own: its
operand quoted as a shell word, `${NAME}` taken from the environment, as pip and uv read it."""


def filed(path: Path, seen: frozenset[Path] = frozenset()) -> str | list:
    """The lines of file `path`, and, where it reads others (`NESTED`), however deep, each once along a path
    of reads, its lines and theirs each apart, a list `reference` encodes whole: what installing from it
    reads, so a changed pin in an included file names a new environment, and a pin moved between a file and
    one it reads is a change too (the models rows lane: a reference's override read another, whose change
    reused a stale environment). A file reading none is its lines alone, as it was named before."""
    text = path.read_text()
    reads = []
    for line in text.splitlines():
        if not (found := NESTED.match(line.strip())):
            continue
        # As uv reads an operand: a shell word, or as written where it is none (a name holding one quote).
        try:
            words = shlex.split(found[1], comments=True)
        except ValueError:
            words = [found[1].strip()]
        if not words:
            continue
        operand = re.sub(r"\$\{(\w+)\}", lambda name: os.environ.get(name[1], name[0]), words[0])
        if "://" not in operand:
            reads.append(path.parent / operand)
    seen |= {path.resolve()}
    nested = [filed(read, seen) for read in reads if read.resolve() not in seen]
    return [text, *nested] if nested else text


def reference(name: str, install: list[str], python: str = "3.12", cache: Path = CACHE) -> Path:
    """The Python of the reference environment CACHE/`name`-<installation> (`built`): `install`, uv pip
    install's arguments, at Python `python`. The installation's digest (its arguments, the lines of each file
    it reads in place of its path (`FILED`: a requirements, constraints or overrides file, and every file that
    reads in turn, `filed`, so a changed override builds anew as a changed requirement does, included or
    named), and its Python where that is not 3.12, whose names
    predate the choice) names it, so a changed installation is built anew beside the old one, which a
    running job may hold."""
    named = [filed(Path(argument)) if previous in FILED else argument
             for previous, argument in zip(["", *install], install, strict=False)]
    named += [] if python == "3.12" else [f"python {python}"]
    digest = hashlib.sha256(json.dumps(named).encode()).hexdigest()[:12]
    return built(cache.resolve() / f"{name}-{digest}", python,
                 lambda executable: ["uv", "pip", "install", "-q", "--python", str(executable), *install])


def main() -> int:
    # A reference's installation follows `--`, read whole: its own options are uv's, not this parser's. A
    # checkout's `--` is argparse's own, before a TREE that may start with a dash.
    argv = sys.argv[1:]
    cut = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(prog="tools/environments.py", description=__doc__)
    parser.add_argument("tree", type=Path, nargs="?")
    parser.add_argument("--lock", default=None, help="cpu, cuda12 or cuda13; by default this machine's")
    parser.add_argument("--reference", default=None,
                        help="a reference environment's name, its installation after --")
    parser.add_argument("--python", default="3.12", help="a reference environment's Python")
    parser.add_argument("--evict", type=int, default=None, metavar="BYTES",
                        help="delete what nothing uses, and one more on each disk with less than BYTES free")
    parser.add_argument("--of", type=Path, nargs="+", default=[], metavar="LOCK FOLDER",
                        help="the environments --evict reads, in place of the cache's")
    parser.add_argument("--cache", type=Path, default=CACHE)
    args = parser.parse_args(argv[:cut])
    install = argv[cut + 1:] if args.reference is not None else []
    if args.reference is None:
        args = parser.parse_args(argv)
    if [args.tree, args.reference, args.evict].count(None) != 2:
        parser.error("name a TREE, a --reference and its installation after --, or the bytes to --evict to")
    if len(args.of) % 2:
        parser.error("--of takes a lock and a folder for each environment")
    if args.evict is not None:
        evict(zip(args.of[::2], args.of[1::2], strict=True) if args.of else kept(args.cache), args.evict)
    elif args.reference is not None:
        if not install:
            parser.error("a --reference needs its installation after --")
        print(reference(args.reference, install, args.python, args.cache))
    else:
        print(environment(args.tree, args.lock or machine_lock(), args.cache))
    return 0


if __name__ == "__main__":
    sys.exit(main())
