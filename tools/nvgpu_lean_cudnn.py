"""The cuDNN tools/nvgpu_lean_run.sh gives an emulated GPU's program: the environment's CUDA plugin's own
(nvidia-cudnn-cu<major>), from one directory both where the plugin preloads its core (jax_plugins' `_load`:
nvidia.cudnn's first path's lib/libcudnn.so.9, by absolute path) and where the core and XLA find the rest of
it on the library path. Standard library alone: it runs in the environment's interpreter before anything of
it.

    python3 tools/nvgpu_lean_cudnn.py carried                 # "<major> <directory>", or "<major> -"
    python3 tools/nvgpu_lean_cudnn.py library DIRECTORY NAME  # distribution NAME's lib/ installed there
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
from base64 import urlsafe_b64encode
from pathlib import Path

CORE = "libcudnn.so.9"

STAMPS = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "dew" / "cudnn-owned"
"""A stamp a set of library files found whole (`owns`), named by their identities as they stand (`identity`):
a launch over the same files reads none of them again (row 17167: each launch hashed every library of an
unchanged install)."""


def distribution(name: str) -> importlib.metadata.Distribution | None:
    try:
        return importlib.metadata.distribution(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def preloaded() -> Path | None:
    """Where the plugin's `_load("cudnn", ...)` loads libcudnn.so.9 from: nvidia.cudnn's first path's lib/."""
    try:
        spec = importlib.util.find_spec("nvidia.cudnn")
    except ModuleNotFoundError:
        return None
    return None if spec is None else Path(list(spec.submodule_search_locations)[0]) / "lib"


def sha256(path: Path) -> str:
    """`path`'s bytes' sha256 as a wheel's RECORD writes it."""
    with path.open("rb") as read:
        return urlsafe_b64encode(hashlib.file_digest(read, "sha256").digest()).rstrip(b"=").decode()


def identity(held: list[tuple[importlib.metadata.PackagePath, Path]]) -> str:
    """The files `held` (RECORD entry, installed path) as they stand: each one's path, recorded hash, and the
    size, modification and change times, device and inode of what it reads (through a link). A write to a file
    changes its change time, which nothing sets back."""
    stood = []
    for file, path in held:
        status = path.stat()
        stood.append((str(path), file.hash.value, status.st_size, status.st_mtime_ns, status.st_ctime_ns,
                      status.st_dev, status.st_ino))
    return hashlib.sha256(json.dumps(sorted(stood)).encode()).hexdigest()


def owns(dist: importlib.metadata.Distribution, lib: Path) -> bool:
    """Whether `lib` holds `dist`'s libraries whole, the core among them, each as its RECORD hashes it (two
    wheels installed into one place share their paths, and the one installed last wins each file): hashed once
    for the files as they stand, which a stamp then holds (`STAMPS`), and stamped only where they stood the
    same from before the hashing to after it."""
    files = [(file, Path(dist.locate_file(file))) for file in dist.files or ()]
    held = [(file, path) for file, path in files if path.parent.resolve() == lib.resolve()]
    if not any(file.name == CORE for file, _ in held) or not all(
            file.hash and file.hash.mode == "sha256" and path.is_file() for file, path in held):
        return False
    before = identity(held)
    if (STAMPS / before).is_file():
        return True
    if not all(sha256(path) == file.hash.value for file, path in held) or identity(held) != before:
        return False
    STAMPS.mkdir(parents=True, exist_ok=True)
    (STAMPS / before).touch()
    return True


def carried() -> str:
    """The environment's CUDA plugin's major and the directory its cuDNN is whole in where the preload takes
    it from, else "-": a GPU lock's environment installs it with its plugin; the CPU lock's, which a train's
    emulated rows run in, installs none."""
    major = 13 if distribution("jax-cuda13-plugin") else 12
    own, lib = distribution(f"nvidia-cudnn-cu{major}"), preloaded()
    whole = own is not None and lib is not None and lib.is_dir() and owns(own, lib)
    return f"{major} {lib.resolve() if whole else '-'}"


def library(target: str, name: str) -> Path:
    """The directory of distribution `name`'s core installed into `target` (`uv pip install --target`)."""
    dist, = (each for each in importlib.metadata.distributions(path=[target])
             if each.metadata["Name"].lower().replace("_", "-") == name)
    return next(Path(dist.locate_file(file)).parent for file in dist.files if file.name == CORE)


if __name__ == "__main__":
    print(carried() if sys.argv[1] == "carried" else library(*sys.argv[2:4]))
