"""JAX's CUDA builds, and the newest one a machine's NVIDIA driver and GPUs run.

The standard library alone and no Dew import: tools/environments.py loads this
file by its path to choose a checkout's lock before any environment exists to
import Dew from, and `dew._devices` asks it at `import dew`.
"""

import contextlib
import functools
import logging
import os
import re

_log = logging.getLogger(__name__)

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


INSTALLED = (
    "jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt",
    "libtpu", "libtpu-nightly", "rime",
)
"""The distributions whose code lowers and compiles Dew's kernels: JAX, jaxlib, the CUDA plugins,
libtpu, and Rime (pyproject.toml's dependencies and `cuda12`, `cuda13`, and `tpu` extras)."""


@functools.cache
def installation() -> str | None:
    """The identity of the installed JAX, jaxlib and CUDA plugins (`INSTALLED`), whose code lowers and
    compiles every kernel a stored decision or lowering stands for, the same on every machine holding them:
    the digest of each one's name, version and `RECORD` manifest, which lists each of its files by the
    sha256 its wheel was built with, so the manifests are the build's identity, read without hashing the
    tree (row 13752: a fresh process hashed 872 files, 1.2 GiB, in 4.2 s, then statted them each start).
    None where JAX's is no installed wheel's (an editable or source install, a manifest missing or hashing by
    other than sha256), a listed file's size is not its manifest's (an edit in place, a partial install) or
    it is missing, or the `jax` or `jaxlib` package this process imported is not its distribution's (a copy
    ahead on the path): no key states that code. Read once a process."""
    import hashlib
    from importlib import metadata

    import jax
    import jaxlib

    found: dict[str, metadata.Distribution] = {}
    for name in INSTALLED:
        with contextlib.suppress(metadata.PackageNotFoundError):
            found[name] = metadata.distribution(name)
    if not {"jax", "jaxlib"} <= found.keys():
        return None
    digest = hashlib.sha256()
    for name, distribution in sorted(found.items()):
        if (record := distribution.read_text("RECORD")) is None:
            return None
        digest.update(f"{name}\0{distribution.version}\0{len(record)}\0{record}".encode())
        for file in distribution.files or ():
            if file.hash is None:
                continue
            if file.hash.mode != "sha256" or file.size is None or not _sized(distribution, file):
                return None
    for package in (jax, jaxlib):
        listed = found[package.__name__].locate_file(f"{package.__name__}/__init__.py")
        if os.path.realpath(package.__file__ or "") != os.path.realpath(str(listed)):
            return None
    _, rime_digest = rime_compiler_identity()
    if rime_digest is not None:
        digest.update(f"rime_xla\0{rime_digest}".encode())
    return digest.hexdigest()


def _sized(distribution, file) -> bool:
    """Whether `distribution`'s listed `file` is on disk at the size its manifest states."""
    try:
        return os.stat(distribution.locate_file(file)).st_size == file.size
    except OSError:
        return False


_FILE_DIGESTS: dict[tuple[int, int, int, int], str] = {}


def _digest_handle(handle) -> str:
    """SHA-256 hex digest of an open binary file `handle`, bound to its `(dev, ino, size, mtime_ns)`."""
    import hashlib

    st = os.fstat(handle.fileno())
    key = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)
    if (cached := _FILE_DIGESTS.get(key)) is not None:
        return cached
    digest = hashlib.file_digest(handle, "sha256").hexdigest()
    _FILE_DIGESTS[key] = digest
    return digest


def file_digest(path: str | os.PathLike[str]) -> str:
    """SHA-256 hex digest of `path`, bound atomically to the opened file's `(dev, ino, size, mtime_ns)`."""
    with open(path, "rb") as handle:
        return _digest_handle(handle)


def _tpu_plugin_loaded() -> bool:
    """Whether JAX has already loaded a TPU PJRT plugin in this process."""
    import importlib
    import importlib.util

    if importlib.util.find_spec("jaxlib.xla_client") is None:
        return False
    xla_client = importlib.import_module("jaxlib.xla_client")
    checker = vars(xla_client).get("pjrt_plugin_loaded")
    return bool(callable(checker) and checker("tpu"))


def _tpu_registered_build() -> str | None:
    """Registered plugin build (`_backend_factories['tpu'].build`) of JAX's `'tpu'` backend,
    independent of whether a client is attached."""
    import importlib
    import importlib.util

    if importlib.util.find_spec("jax._src.xla_bridge") is None:
        return None
    xla_bridge = importlib.import_module("jax._src.xla_bridge")
    factories = vars(xla_bridge).get("_backend_factories")
    registration = factories.get("tpu") if isinstance(factories, dict) else None
    if registration is not None and registration.build:
        return str(registration.build)
    return None


def gnu_build_id_from_notes(note_payload: bytes, *, align: int = 4) -> str | None:
    """Extract the GNU build-id hex digest (`NT_GNU_BUILD_ID`) from a raw ELF `PT_NOTE` payload,
    aligning absolute name/descriptor ends to the segment's 4- or 8-byte `p_align` (ELF gABI §7.6)."""
    import struct

    step = 8 if align == 8 else 4
    offset = 0
    size = len(note_payload)
    while offset + 12 <= size:
        namesz, descsz, note_type = struct.unpack_from("<III", note_payload, offset)
        name_start = offset + 12
        name_end = name_start + namesz
        desc_start = -(-name_end // step) * step
        desc_end = desc_start + descsz
        if desc_end > size:
            break
        if note_type == 3 and note_payload[name_start:name_end] == b"GNU\x00" and descsz > 0:
            return note_payload[desc_start:desc_end].hex()
        offset = -(-desc_end // step) * step
    return None


def _elf_build_id_for_address(address: int) -> str | None:
    """In-memory ELF GNU build-id of the shared object owning `address`, via `dladdr` + `dl_iterate_phdr`."""
    import ctypes
    import sys

    if sys.platform != "linux" or ctypes.sizeof(ctypes.c_void_p) != 8 or not address:
        return None

    class _DlInfo(ctypes.Structure):
        _fields_ = (
            ("dli_fname", ctypes.c_char_p),
            ("dli_fbase", ctypes.c_void_p),
            ("dli_sname", ctypes.c_char_p),
            ("dli_saddr", ctypes.c_void_p),
        )

    class _Elf64Phdr(ctypes.Structure):
        _fields_ = (
            ("p_type", ctypes.c_uint32),
            ("p_flags", ctypes.c_uint32),
            ("p_offset", ctypes.c_uint64),
            ("p_vaddr", ctypes.c_uint64),
            ("p_paddr", ctypes.c_uint64),
            ("p_filesz", ctypes.c_uint64),
            ("p_memsz", ctypes.c_uint64),
            ("p_align", ctypes.c_uint64),
        )

    class _DlPhdrInfo(ctypes.Structure):
        _fields_ = (
            ("dlpi_addr", ctypes.c_uint64),
            ("dlpi_name", ctypes.c_char_p),
            ("dlpi_phdr", ctypes.POINTER(_Elf64Phdr)),
            ("dlpi_phnum", ctypes.c_uint16),
        )

    libc = ctypes.CDLL(None)
    dladdr = libc.dladdr
    dladdr.argtypes = (ctypes.c_void_p, ctypes.POINTER(_DlInfo))
    dladdr.restype = ctypes.c_int
    symbol_info = _DlInfo()
    if not dladdr(ctypes.c_void_p(address), ctypes.byref(symbol_info)) or not symbol_info.dli_fbase:
        return None
    base = int(symbol_info.dli_fbase)
    found: list[str] = []
    callback_type = ctypes.CFUNCTYPE(
        ctypes.c_int, ctypes.POINTER(_DlPhdrInfo), ctypes.c_size_t, ctypes.c_void_p,
    )

    def _visit(phdr_info_ptr, _size: int, _context: int) -> int:
        phdr_info = phdr_info_ptr.contents
        if phdr_info.dlpi_addr != base:
            return 0
        for header_index in range(phdr_info.dlpi_phnum):
            phdr = phdr_info.dlpi_phdr[header_index]
            if phdr.p_type == 4 and phdr.p_filesz > 0:
                build_id = gnu_build_id_from_notes(
                    ctypes.string_at(base + phdr.p_vaddr, phdr.p_filesz), align=int(phdr.p_align),
                )
                if build_id is not None:
                    found.append(build_id)
                    return 1
        return 1

    dl_iterate_phdr = libc.dl_iterate_phdr
    dl_iterate_phdr.argtypes = (callback_type, ctypes.c_void_p)
    dl_iterate_phdr.restype = ctypes.c_int
    dl_iterate_phdr(callback_type(_visit), None)
    return found[0] if found else None


def _loaded_tpu_elf_build_id() -> str | None:
    """ELF build-id of the shared library backing JAX's registered `'tpu'` PJRT C API capsule."""
    import ctypes
    import importlib
    import importlib.util

    c_api: object | None = None
    if importlib.util.find_spec("jaxlib._jax") is not None:
        jax_ext = importlib.import_module("jaxlib._jax")
        getter = vars(jax_ext).get("get_pjrt_plugin")
        if callable(getter):
            try:
                c_api = getter("tpu")
            except RuntimeError as exc:
                _log.debug("cannot fetch loaded TPU PJRT capsule: %s", str(exc))
    if c_api is None and importlib.util.find_spec("jax._src.xla_bridge") is not None:
        xla_bridge = importlib.import_module("jax._src.xla_bridge")
        factories = vars(xla_bridge).get("_backend_factories")
        registration = factories.get("tpu") if isinstance(factories, dict) else None
        if registration is not None:
            c_api = registration.c_api
    if c_api is None:
        return None
    get_ptr = ctypes.pythonapi.PyCapsule_GetPointer
    get_ptr.argtypes = (ctypes.py_object, ctypes.c_char_p)
    get_ptr.restype = ctypes.c_void_p
    try:
        ptr = get_ptr(c_api, b"pjrt_c_api")
    except (ValueError, TypeError) as exc:
        _log.debug("cannot unwrap TPU PJRT capsule: %s", str(exc))
        return None
    return _elf_build_id_for_address(int(ptr)) if ptr else None


def tpu_compiler_identity() -> str | None:
    """Identity of the TPU compiler library: when JAX has loaded its registered `'tpu'` PJRT plugin,
    combine the fork's registered `plugin_build` and the in-memory ELF build-id of the `'tpu'` PJRT C API
    binary (omitting client-attachment-only `platform_version` so compile-only CPU hosts and attached TPU
    hosts produce identical stamps for the same library, never reopening `TPU_LIBRARY_PATH`, and never
    scanning other PJRT providers); before TPU load, hash the configured `TPU_LIBRARY_PATH` or `libtpu`
    package library. Returns `None` when unsealable."""
    import importlib
    import importlib.util

    if _tpu_plugin_loaded():
        build = _tpu_registered_build()
        elf_id = _loaded_tpu_elf_build_id()
        if not build and not elf_id:
            return None
        parts = [part for part in (
            f"build={build}" if build else None,
            f"elf={elf_id}" if elf_id else None,
        ) if part is not None]
        return f"tpu-loaded:{'|'.join(parts)}"
    lib_path = os.environ.get("TPU_LIBRARY_PATH")
    if not lib_path and importlib.util.find_spec("libtpu") is not None:
        mod = importlib.import_module("libtpu")
        getter = vars(mod).get("get_library_path")
        if callable(getter):
            lib_path = str(getter())
        elif mod.__file__:
            lib_path = os.path.join(os.path.dirname(mod.__file__), "libtpu.so")
    if not lib_path:
        return None
    try:
        return f"libtpu:{file_digest(lib_path)}"
    except OSError as exc:
        _log.debug("cannot seal configured TPU plugin %s: %s", lib_path, str(exc))
        return None


def rime_compiler_identity() -> tuple[str | None, str | None]:
    """The installed `rime` wheel version and runtime-loaded `librime_xla.so` SHA-256 digest (`None` when
    absent).

    Delegates DSO discovery, pinning, and digesting to `jax._src.lib.rime_xla.rime_xla_digest` via a
    function-local import (keeping this module stdlib-only at import time) so `dew._cache.plugin_builds`,
    `installation`, and `tests/compile_records.py` always observe the exact binary pinned for this process.
    Non-x86_64 `post31` installs lack `jax._src.lib.rime_xla` and return `(version, None)`.
    """
    import importlib
    import importlib.util
    from importlib import metadata

    version: str | None = None
    with contextlib.suppress(metadata.PackageNotFoundError):
        version = metadata.version("rime")
    if importlib.util.find_spec("jax._src.lib.rime_xla") is None:
        return version, None
    rime_xla = importlib.import_module("jax._src.lib.rime_xla")
    getter = vars(rime_xla).get("rime_xla_digest")
    raw = getter() if callable(getter) else None
    return version, raw if isinstance(raw, str) and raw and raw != "none" else None
