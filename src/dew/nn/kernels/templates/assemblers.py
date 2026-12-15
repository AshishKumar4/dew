"""What assembles a launch's kernels (`report`'s verdict keys): a Mosaic GPU kernel's assembler as Mosaic GPU
names it (`mosaic`), a Pallas-Triton kernel's, XLA's, by its ptxas build and the nvJitLink it may load instead
(`triton`), each kind's (`named`). Another assembler's spills and serialized products are another verdict
(row 10782), so a key names each (row 7309)."""

import contextlib
import functools
import hashlib
import importlib
import importlib.metadata
import logging
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import NamedTuple

_log = logging.getLogger(__name__)


def named(kinds: Iterable[str]) -> list[tuple[str, ...]] | None:
    """What assembles a launch's kernels of `kinds`, each kind's as its assembler is named: a Mosaic GPU
    kernel's (`mosaic`) and a Pallas-Triton kernel's, XLA's (`triton`), which differ where JAX gives XLA a
    CUDA directory Mosaic GPU does not search. A relock or a system CUDA that moves
    either certifies again, where the seal, which holds the CUDA plugins alone, kept a verdict another
    assembler judged (row 7309). None where one is unknown: its verdict is not stored."""
    found = []
    for kind in sorted(set(kinds)):
        if (assembler := (mosaic if kind == "mosaic_gpu" else triton)()) is None:
            return None
        found.append(assembler)
    return found


@functools.cache
def mosaic() -> tuple[str, ...] | None:
    """Mosaic's assembly provider and, for subprocess ptxas, its build (not its host-specific path).
    Mosaic finds its own executable; do not substitute the one on PATH."""
    # JAX's own module of the extension, which loads it from whichever build provides it: its native
    # attributes are read off the module, which no stub states.
    extension = importlib.import_module("jax._src.lib.mosaic_gpu")._mosaic_gpu_ext
    provider = extension._get_assembler()
    kind = provider.split("(", 1)[0]
    if "ptxas" not in provider:
        return (kind,)
    # The ptxas's path runs to the nvlink the provider names after it, or to the name's end.
    if (ptxas := re.fullmatch(r"[^(]*\(ptxas: (.*?)(?:, nvlink: .*)?\)", provider)) is None:
        _log.warning("certification stores no verdict: no ptxas path read in %s", provider)
        return None
    identity = ptxas_identity(Path(ptxas.group(1)).resolve())
    return None if identity is None else (kind, identity.build)


@functools.cache
def triton() -> tuple[str, ...] | None:
    """XLA's ptxas build from JAX's CUDA directory and the installed and loadable nvJitLink
    libraries, or None when the executable or loader cannot be identified."""
    from jax._src.lib import cuda_path

    if cuda_path is None:
        _log.info("certification stores no Pallas-Triton kernel's verdict: JAX names XLA no CUDA directory")
        return None
    if (identity := ptxas_identity((Path(cuda_path) / "bin" / "ptxas").resolve())) is None:
        return None
    if (libraries := nvjitlink_libraries()) is None:
        return None
    named = (((distribution.metadata.get("Name") or "").lower(), distribution)
             for distribution in importlib.metadata.distributions())
    return (identity.build, *sorted(f"{name}=={distribution.version}" for name, distribution in named
                           if re.fullmatch(r"nvidia-nvjitlink(-cu\d+)?", name)), *libraries)


DEFAULT_LIBRARY_DIRECTORIES = ("/lib64", "/usr/lib64", "/lib", "/usr/lib", "/lib/x86_64-linux-gnu",
                               "/usr/lib/x86_64-linux-gnu", "/lib/aarch64-linux-gnu",
                               "/usr/lib/aarch64-linux-gnu")
"""The directories the dynamic loader searches last, its cache aside (ld.so(8)'s defaults, Debian's multiarch
ones among them)."""


def nvjitlink_libraries() -> list[str] | None:
    """Each libnvJitLink the process's dynamic loader could open by soname, as XLA's nvJitLink stub opens
    one: those in `LD_LIBRARY_PATH`'s directories (split as the loader splits it), the linker cache's
    (`ldconfig -p`) and the loader's default directories, each by the file name it is found by and the
    contents of the file that name resolves to (`_contents_digest`), so a system library updated in place
    where no wheel provides one, or a soname pointed at another file, keys its launches afresh (row 12166),
    while the same bytes found elsewhere or written later (a container restarted over a shared cache, its
    environment reinstalled or moved) key them alike: its directory, its size and its modification keyed
    every verdict afresh across an H100 run's restart. None where the linker cache cannot be listed (no
    `ldconfig`) or a directory is one the loader expands: the inventory unknown, no verdict of a Triton
    launch is stored."""
    ldconfig = shutil.which("ldconfig") or "/sbin/ldconfig"
    try:
        listed = subprocess.run([ldconfig, "-p"], capture_output=True, text=True, timeout=60,
                                check=True).stdout
    except (OSError, subprocess.SubprocessError) as error:
        _log.info("the linker cache cannot be listed (%s %s): no Triton launch's verdict is stored", ldconfig,
                  error)
        return None
    # The loader splits LD_LIBRARY_PATH at ':' and ';', an empty entry the working directory; one it
    # expands (`$ORIGIN`, `$LIB`, `$PLATFORM`) is no directory this reads: the inventory unknown.
    given = os.environ.get("LD_LIBRARY_PATH")
    searched = [] if given is None else [directory or os.getcwd() for directory in re.split(r"[:;]", given)]
    if any("$" in directory for directory in searched):
        return None
    paths = [str(path) for directory in (*searched, *DEFAULT_LIBRARY_DIRECTORIES)
             for path in sorted(Path(directory).glob("libnvJitLink.so*"))]
    paths += re.findall(r"^\s*libnvJitLink\.so\S*\s.*=>\s*(\S+)$", listed, flags=re.M)
    named = []
    for path in dict.fromkeys(paths):
        resolved = os.path.realpath(path)
        with contextlib.suppress(OSError):
            held = os.stat(resolved)
            named.append(f"{Path(path).name}:{_contents_digest(resolved, held.st_size, held.st_mtime_ns)}")
    return named


@functools.cache
def _contents_digest(resolved: str, size: int, modified: int) -> str:
    """The SHA-256 of the file at `resolved`, read once a process for each size and modification it has (a
    file rewritten in place is read again)."""
    del size, modified
    with open(resolved, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class PtxasIdentity(NamedTuple):
    version: str
    build: str


@functools.cache
def ptxas_identity(ptxas: Path) -> PtxasIdentity | None:
    """The exact release (Vx.y.z) and build reported by one successful invocation of ptxas."""
    try:
        ran = subprocess.run([ptxas, "--version"], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as error:
        _log.warning("certification stores no verdict: %s --version did not run: %s", ptxas, error)
        return None
    if ran.returncode or not (lines := ran.stdout.strip().splitlines()):
        _log.warning("certification stores no verdict: %s --version exited %d stating no build: %s", ptxas,
                     ran.returncode, ran.stderr.strip())
        return None
    version = re.search(r"\bV(\d+(?:\.\d+)+)\b", ran.stdout)
    if version is None or not lines[-1].startswith("Build "):
        _log.warning("certification stores no verdict: %s --version gave no release and build: %s", ptxas,
                     ran.stdout.strip())
        return None
    return PtxasIdentity(version[1], lines[-1])
