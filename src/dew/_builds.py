"""JAX's CUDA builds, and the newest one a machine's NVIDIA driver and GPUs run.

The standard library alone and no Dew import: tools/environments.py loads this
file by its path to choose a checkout's lock before any environment exists to
import Dew from, and `dew._devices` asks it at `import dew`.
"""

import contextlib
import functools
import os
import re

CUDA_BUILDS = (("cuda13", 580, (7, 5), 13000), ("cuda12", 525, (5, 2), 12000))
"""JAX's CUDA builds, newest first, each with the least NVIDIA driver major,
GPU SM and CUDA version (as `cuDriverGetVersion` reports it, 13.0 as 13000)
it runs on: JAX's installation guide, and NVIDIA's CUDA release notes (Table
3, minor-version compatibility). The CUDA version is the user-mode driver's,
which NVIDIA's forward-compatibility package (cuda-compat) raises past what
the kernel driver's major gives. docs/installation.md, "Which CUDA build",
states the rule; site/scripts/gen_install.py generates the standalone install
script's minima from this table."""

TENSOR_MEMORY_SMS = (10, 11)
"""The SM majors whose GPUs hold tensor memory (PTX ISA, tcgen05: sm_100a and sm_103a, a B200 and B300, and
sm_110a): Dew's Blackwell kernels allocate it."""

LEAST_CUBLAS_BESIDE_TENSOR_MEMORY = (13, 2)
"""The least cuBLAS a GPU holding tensor memory runs Dew under: below it many cuBLAS kernels free their tensor
memory twice, so a kernel beside one, as a Mosaic launch overlaps the kernel before it (programmatic dependent
launch, its tensor memory allocated before its wait), can have its tensor memory taken or its allocation
stranded: a silent wrong result or a hang (JAX's CUDA plugin warns of it at start). cuBLAS's major is its
CUDA build's, so no cuda12 build runs on one."""

PACKAGE_INDEX = "https://pypi.dewml.dev/simple"
"""Dew's package index, the one place Dew's JAX build (pyproject.toml's jax
requirement) is served; every install names it as an extra index beside
PyPI. `dew tpu setup` and tools/smoke_wheel.py read it here, and
site/scripts/gen_install.py writes it into constraints.txt, the standalone
install script and the Colab notebooks' install."""

QUERY = ("nvidia-smi", "--query-gpu=driver_version,compute_cap", "--format=csv,noheader")
"""The question `listed_gpus` reads the answer of."""


def listed_gpus(answer: str | None) -> tuple[str, tuple[int, int]] | None:
    """The driver version and the least SM of the GPUs in nvidia-smi's
    `answer` to `QUERY`, or None where it gave none: no answer, no GPU, or a
    driver too old to report an SM, which prints `[N/A]`."""
    lines = [line for line in (answer or "").splitlines() if line.strip()]
    rows = [[field.strip() for field in line.split(",")] for line in lines]
    if not rows or not all(len(row) == 2 and re.fullmatch(r"\d+\.\d+", row[1]) for row in rows):
        return None
    sms = [(int(major), int(minor)) for major, minor in (row[1].split(".") for row in rows)]
    return rows[0][0], min(sms)


def runs_on(build: str, driver: str, sm: tuple[int, int], cuda: int | None = None) -> bool:
    """Whether JAX's `build` runs on a driver of version `driver` (`580.82.07`)
    and GPUs whose least SM is `sm` (`CUDA_BUILDS`): by the CUDA version the
    user-mode driver reports (`cuda`), where the caller can ask it, else by the
    kernel driver's major; on a GPU holding tensor memory, only a build whose
    cuBLAS can be 13.2 or newer (`LEAST_CUBLAS_BESIDE_TENSOR_MEMORY`). The least
    SM is the GPUs' oldest, but a machine's GPUs are one model."""
    least, least_sm, least_cuda = next((major, s, version) for name, major, s, version in CUDA_BUILDS
                                       if name == build)
    supported = int(driver.split(".")[0]) >= least if cuda is None else cuda >= least_cuda
    return supported and _builds_for(least_sm, least_cuda, sm)


def _builds_for(least_sm: tuple[int, int], least_cuda: int, sm: tuple[int, int]) -> bool:
    """Whether a CUDA build of least SM `least_sm` and CUDA version `least_cuda` builds for a GPU of `sm`:
    one its SM meets, and for a GPU holding tensor memory (`TENSOR_MEMORY_SMS`) one whose cuBLAS is 13.2
    or newer (`LEAST_CUBLAS_BESIDE_TENSOR_MEMORY`), its CUDA major's."""
    cublas = least_cuda // 1000 >= LEAST_CUBLAS_BESIDE_TENSOR_MEMORY[0] or sm[0] not in TENSOR_MEMORY_SMS
    return sm >= least_sm and cublas


def newest_build(gpus: tuple[str, tuple[int, int]] | None, cuda: int | None = None) -> str | None:
    """The newest of JAX's CUDA builds that runs on `gpus` (`listed_gpus`'s
    answer) and a user-mode driver of CUDA version `cuda` (`runs_on`), or
    None where there are none or none runs."""
    if gpus is None:
        return None
    return next((name for name, _, _, _ in CUDA_BUILDS if runs_on(name, *gpus, cuda)), None)


def generation_builds(generation: str) -> tuple[str, ...]:
    """JAX's CUDA builds a GPU of the CUDA `generation` (`sm90`, `sm100`) runs, newest first: each that builds
    for its SM (`_builds_for`), a GPU holding tensor memory the cuda13 build alone. A step compiled for such a
    GPU is compiled by one of them, as its kernels and spills are that toolchain's."""
    found = re.fullmatch(r"sm_?(\d+)(\d)a?", generation)
    if found is None:
        raise ValueError(f"{generation!r} names no CUDA generation; name one as sm80 or sm100")
    sm = (int(found.group(1)), int(found.group(2)))
    return tuple(name for name, _, least_sm, least_cuda in CUDA_BUILDS
                 if _builds_for(least_sm, least_cuda, sm))


def dew_cache_dir() -> str:
    """Dew's cache directory: `$XDG_CACHE_HOME/dew`, else ~/.cache/dew. Dew's caches (`dew._cache`) and
    tools/environments.py's environments, which cannot import Dew, keep under it."""
    return os.path.expanduser(
        os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache"), "dew")
    )


INSTALLED = re.compile(r"^(jax|jaxlib|jax-cuda\d+-.+)$")
"""The distributions, by normalized name, whose code lowers and compiles Dew's kernels: JAX, jaxlib and
JAX's CUDA plugins."""

SETTLED_SECONDS = 2.0
"""How long a file had not changed when its bytes were checked for its state to stand for them after
(`_verified`): one changed later may change again within its file system's timestamp tick, its state then
stating neither version."""


@functools.cache
def installation() -> str | None:
    """The identity of the installed JAX, jaxlib and CUDA plugins (`INSTALLED`), whose code lowers and
    compiles every kernel a stored decision or lowering stands for, the same on every machine holding them:
    the digest of each distribution's name, version and `RECORD` manifest, where each file a manifest lists a
    hash for holds those bytes (`_verified`). None where JAX's is no installed wheel's (an editable or source
    install, a manifest missing or hashing by other than sha256), a file differs from its manifest or cannot
    be read, or the `jax` or `jaxlib` package this process imported is no listed file (a copy ahead on the
    path; their modules are found through their packages' paths, listed directories): no key states that
    code. Read once a process."""
    import hashlib
    import time
    from importlib import metadata

    import jax
    import jaxlib

    found: dict[str, metadata.Distribution] = {}
    for distribution in metadata.distributions():
        name = re.sub(r"[-_.]+", "-", distribution.metadata["Name"] or "").lower()
        if INSTALLED.match(name):
            found.setdefault(name, distribution)
    if not {"jax", "jaxlib"} <= found.keys():
        return None
    digest, listed = hashlib.sha256(), {}
    for name, distribution in sorted(found.items()):
        if (record := distribution.read_text("RECORD")) is None:
            return None
        digest.update(f"{name}\0{distribution.version}\0{len(record)}\0{record}".encode())
        for file in distribution.files or ():
            if file.hash is None:
                continue
            if file.hash.mode != "sha256":
                return None
            listed[os.path.realpath(str(distribution.locate_file(file)))] = file.hash.value
    if any(os.path.realpath(package.__file__ or "") not in listed for package in (jax, jaxlib)):
        return None
    identity = digest.hexdigest()
    # One file of states per environment holding the installation: two environments hold other paths.
    place = hashlib.sha256(os.path.realpath(str(found["jax"].locate_file(""))).encode()).hexdigest()[:16]
    remembered = os.path.join(dew_cache_dir(), "installations", f"{identity}-{place}")
    return identity if _verified(listed, remembered, time.time_ns() - int(SETTLED_SECONDS * 1e9)) else None


def _verified(listed: dict[str, str], remembered: str, settled: int) -> bool:
    """Whether each file `listed` (by its resolved path, its manifest's unpadded URL-safe base64 sha256)
    holds those bytes: each read and hashed, but one whose state (device, inode, size, modification and
    change times) `remembered`, this machine's file of states checked before, holds as it is now. A state is
    kept there where its file had not changed since `settled` (ns since the epoch, `SETTLED_SECONDS` before
    now) as it was read, so an edit, a modification time put back (its change time moves) or a reinstall is
    read again."""
    import base64
    import concurrent.futures
    import hashlib
    import json

    def matches(path: str) -> bool:
        try:
            with open(path, "rb") as file:
                held = hashlib.file_digest(file, "sha256").digest()
        except OSError:
            return False
        return base64.urlsafe_b64encode(held).rstrip(b"=").decode() == listed[path]

    try:
        with open(remembered) as file:
            known = json.load(file)
    except (OSError, ValueError, RecursionError):
        # A file of no states read (torn, nested past the decoder's depth) states none.
        known = {}
    states, unchecked = {}, []
    for path in listed:
        try:
            state = os.stat(path)
        except OSError:
            return False
        fields = [state.st_dev, state.st_ino, state.st_size, state.st_mtime_ns, state.st_ctime_ns]
        if not isinstance(known, dict) or known.get(path) != fields:
            unchecked.append(path)
        if max(state.st_mtime_ns, state.st_ctime_ns) <= settled:
            states[path] = fields
    with concurrent.futures.ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        if not all(pool.map(matches, unchecked)):
            return False
    if states != known:
        temporary = f"{remembered}.{os.getpid()}.tmp"
        try:
            with contextlib.suppress(OSError):
                os.makedirs(os.path.dirname(remembered), exist_ok=True)
                with open(temporary, "w") as file:
                    json.dump(states, file)
                os.replace(temporary, remembered)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    return True
