"""Where Dew keeps what it caches on disk, and JAX's persistent compilation cache; and what a process holds
of what it decides and derives (`holding`).

Kept apart from the telemetry and the loaders that read it, so the
interop, config and inference modules take their cache paths without
importing the FLOP accounting.
"""

import collections
import contextlib
import contextvars
import dataclasses
import functools
import hashlib
import importlib
import importlib.metadata
import json
import logging
import os
import sys
import tempfile
import threading
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping
from pathlib import Path
from types import MappingProxyType, ModuleType
from typing import NamedTuple, Protocol

import jax

from dew import _environment
from dew._builds import dew_cache_dir, rime_xla_digest
from dew._devices import RIME_PLATFORMS, apply_xla_flags, cuda_builds, deterministic_ops_requested, xla_flag
from dew._facts import (
    Held,
    answering,
    answering_restored,
    copied,
    is_recording,
    recording,
    replay,
    stated,
    still,
    still_or_answered,
    traced_fact,
)
from dew._files import is_uri, publisher, write_atomically, written_once
from dew._interrupts import interrupts_held, interrupts_let
from dew._records import JSON, scoped

_log = logging.getLogger(__name__)

_HOLDING = threading.Lock()
"""Held while a held value's cache is read or written (`holding`, `cleared`), taken with interrupts held
(`dew._interrupts.interrupts_held`), as each of this module's locks is: a trace lets them in
(`dew.nn.kernels.options`), and from Python 3.14 one landing past a lock's taking, before its block armed
its release, left it taken, the next trace waiting on it for ever."""


def cleared(cache: collections.OrderedDict) -> None:
    """Forget every value `cache` holds (`holding`'s), under the lock its reads and writes take."""
    with interrupts_held(), _HOLDING:
        cache.clear()

VERSION_FILE = "_version.py"
"""The release's version (`dew._version`), which no code of Dew's computes from: no part of its
implementation."""


def dew_config_dir() -> Path:
    """Dew's configuration directory, which every configuration file of Dew's is read from:
    `$DEW_CONFIG_DIR`, else `$XDG_CONFIG_HOME/dew`, else ~/.config/dew."""
    override = _environment.read("DEW_CONFIG_DIR")
    if override:
        return Path(override)
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "dew"


@dataclasses.dataclass(frozen=True)
class HubAnswer[Answer]:
    """An answer of the Hub's (`hub_answer`): `value`, and whether it was `recorded`, read back
    from an earlier answer with the Hub offline."""

    value: Answer
    recorded: bool


def hub_answer[Answer](question: tuple[str, ...], ask: Callable[[], Answer]) -> HubAnswer[Answer]:
    """The Hub's answer to `question`: `ask`'s, recorded where answers are kept (DEW_HUB_ANSWERS
    when set, else `hub/` in Dew's cache), or with the Hub offline, where `ask` raises
    OfflineModeIsEnabled as every Hub call does under HF_HUB_OFFLINE, the answer last recorded
    (`recorded_hub_answer`). What an online run pinned (a revision's commit, a commit's files) so
    resolves the same offline; a question never answered online raises the offline error."""
    from huggingface_hub.errors import OfflineModeIsEnabled

    try:
        value = ask()
    except OfflineModeIsEnabled:
        recorded = recorded_hub_answer(question)
        if recorded is None:
            raise
        return recorded
    record = _hub_record(question)
    os.makedirs(os.path.dirname(record), exist_ok=True)
    write_atomically(record, json.dumps({"question": list(question), "answer": value}))
    return HubAnswer(value, recorded=False)


def recorded_hub_answer(question: tuple[str, ...]) -> HubAnswer | None:
    """The answer `hub_answer` last recorded to `question`, or None where it recorded none."""
    record = _hub_record(question)
    if not os.path.isfile(record):
        return None
    with open(record) as recorded:
        held = json.load(recorded)
    return HubAnswer(held["answer"], recorded=True) if held["question"] == list(question) else None


def _hub_record(question: tuple[str, ...]) -> str:
    """Where `question`'s answer is recorded: a file named by the hash of its parts, which no
    revision's text can steer outside the answers' directory; the record holds the question
    beside the answer."""
    answers = _environment.read("DEW_HUB_ANSWERS") or os.path.join(dew_cache_dir(), "hub")
    return os.path.join(answers, hashlib.sha256(json.dumps(list(question)).encode()).hexdigest() + ".json")


def default_compilation_cache_dir() -> str:
    """Where compiled executables go unless a run names somewhere else.

    The directory JAX is configured with (`jax_compilation_cache_dir`, which
    JAX_COMPILATION_CACHE_DIR sets) when there is one, so a machine keeps one
    cache for every entry point. Otherwise Python minors have separate
    defaults: jax 0.11.2 compresses with Python 3.14's stdlib zstd but names
    the codec "zlib" in the key, which says "zstandard" only for the
    zstandard package (`jax._src.compilation_cache.get_cache_key`), so an
    older interpreter sharing the directory would read those bytes with the
    wrong codec. Hosts of every CPU class share it: Dew's JAX build keys a
    CPU program by the host's CPU (0.12.0.1.post13), which XLA:CPU compiles
    for, so no host reads a program that does not link there, and keys every
    program by the PJRT plugin build that compiled it (0.12.0.1.post73), so a
    rebuilt plugin reads none of an earlier build's. Explicit paths passed to
    enable_compilation_cache remain unchanged.
    """
    if jax.config.jax_compilation_cache_dir:
        return jax.config.jax_compilation_cache_dir
    return _local_cache_dir()


def _local_cache_dir() -> str:
    """Dew's own directory for compiled executables on this host, whatever JAX is configured with
    (`default_compilation_cache_dir`'s, unconfigured)."""
    minor = f"python{sys.version_info.major}.{sys.version_info.minor}"
    if root := _environment.read("DEW_XLA_CACHE_ROOT"):
        return os.path.join(root, f"jax-{jax.__version__}", f"jaxlib-{_jaxlib()}", minor)
    return os.path.join(dew_cache_dir(), 'xla', minor)


def kept_beside(name: str, *, variable: str | None = None, configured: bool = False) -> Path | None:
    """The directory where records that every process sharing the compilation cache shares are kept, for
    example a step's rungs, a program's communicators or a code's closure. It is the environment
    `variable`'s directory where that names one, else `name` inside the cache's directory: the directory
    JAX is configured with (`jax_compilation_cache_dir`), or, where `configured` is False, the one a run
    keeps by default (`default_compilation_cache_dir`). It is None where `configured` asks for a
    configured cache and the process keeps none, or where the cache is a bucket's (gs://, `is_uri`),
    whose client fails in ways of its own: such records are made again in each process. Each record is
    read with `read_kept` and kept with `keep`."""
    if variable is not None and (named := _environment.read(variable)):
        return Path(named)
    cache = jax.config.jax_compilation_cache_dir if configured else default_compilation_cache_dir()
    return None if not cache or is_uri(cache) else Path(cache) / name


ENTRY = "-cache"
"""The suffix of each executable JAX's file cache holds (`jax._src.lru_cache`), beside its access time's."""


def kept_compilations() -> dict[str, JSON] | None:
    """The persistent compilation cache this process reads, as a run's start records it
    (`dew.telemetry.FitStarted.compilation_cache`): its directory and whether it holds an executable (JAX's
    entries, `ENTRY`), False for a directory not made yet; None where JAX's cache is off or no directory is
    set. A bucket's answer (`is_uri`) is None, a listing its client's call, as an unreadable directory's.
    Read to the first executable and never counted: a cache many runs share holds hundreds of thousands,
    and a file system may let one process list a directory at a time, and none write to it meanwhile."""
    directory = jax.config.jax_compilation_cache_dir
    if not jax.config.jax_enable_compilation_cache or not directory:
        return None
    held: bool | None = None
    if not is_uri(directory):
        try:
            with os.scandir(directory) as listed:
                held = any(entry.name.endswith(ENTRY) for entry in listed)
        except FileNotFoundError:
            held = False
        except OSError:
            held = None
    return {"directory": directory, "held": held}


def cold_resume(kept: Mapping[str, JSON] | None, *, resumed: bool) -> None:
    """Say where a resumed run's compilation cache held no executable as its fit began (`kept`, read
    before it traced or compiled anything): it was handed a cache its earlier process's did not survive
    into, and compiles every program again, as an 8 x H100 run resumed in a fresh container compiled its
    step in 285 s."""
    if resumed and kept is not None and kept["held"] is False:
        _log.warning("the run resumes with no executable in its compilation cache %s: it compiles its "
                     "programs again, its earlier process's cache not kept here (a directory on storage "
                     "the run keeps, trainer.compilation_cache_dir, keeps it)", kept["directory"])


def read_kept(path: Path) -> JSON | None:
    """The record kept at `path` (`keep`), or None where none is or it cannot be read (a home it cannot
    open, whose write the keeping then logs as its miss), or where it does not parse (another writer's
    partial or truncated file, or bytes no UTF-8 text holds), in which case its maker makes it again, that
    miss logged."""
    try:
        held = path.read_bytes()
    except OSError as unopened:
        _log.debug("no record kept at %s to read (%s)", path, str(unopened))
        return None
    try:
        # Decoding and parsing alike: a `UnicodeDecodeError` is a `ValueError`.
        return json.loads(held.decode())
    except ValueError as unread:
        _log.warning("the record kept at %s is unreadable (%s): it is made again", path, str(unread))
        return None


def keep(path: Path, record: JSON, what: str, *, once: bool = False) -> None:
    """`record` kept at `path`, whole or not at all (`write_atomically`), or, `once`, where no record is
    there alone, never replacing one another process may be reading (`written_once`: a name that states
    its record's contents, in a directory processes on many machines share). A directory that cannot be
    written, such as a read-only home or a file where the directory would be, keeps nothing: the miss is
    logged naming `what`, and a later process makes the record again."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        (written_once if once else write_atomically)(path, json.dumps(record, sort_keys=True))
    except OSError as refused:
        _log.warning("%s is not kept at %s (%s): a later process makes it again", what, path, str(refused))


_LOCAL_CACHE_LIMIT: int | None = None


_CACHE_SETUP = threading.RLock()
"""Held while the process's cache is set up (`enable_compilation_cache`) or its settings are read to decide
it, so neither meets a setting the other is making; one thread may do both, nested."""


def enable_compilation_cache(path: str):
    """Persist compiled executables so restarts skip XLA compilation, and the
    GPU autotuner's picks beside them.

    The dominant cost of a restart-heavy TPU workflow, where every run otherwise
    recompiles the same step function from scratch.

    XLA's GPU compile measures each fusion's candidate kernels on the device.
    The picks go to `autotune_dir(path)`, one file a fusion keyed by the
    fusion and the GPU model, for this XLA alone, so a later compile of
    the same fusions takes them without measuring. A process beside other work
    on its GPU would measure unfairly, so it reads them and adds none
    (`gpu-run -n 0.5` sets XLA's AUTOTUNE_CACHE_MODE_READ). Neither the
    directory nor the mode is in JAX's cache key, so a run and a process
    that compiled its programs ahead of it share executables. XLA reads its
    flags at the first compile; a directory the run names is kept, and a
    process whose first compile named one keeps its picks there.

    A directory named after the process first compiled holds the programs
    compiled after: JAX's cache is settled again at the next compile.

    Each Pallas Mosaic GPU kernel a process lowers is kept beside them
    (`keep_lowerings`).

    A run under `--xla_gpu_deterministic_ops` keeps no picks (`keeps_picks`):
    jax 0.11.2's XLA measures nothing there and gives each instruction the
    first configuration that compiles, but would still take a stored pick
    over that one, so such a run names an empty directory.

    A bucket's cache (gs://, `is_uri`) is JAX's to read and write; XLA's picks and
    the lowerings, files of this host's, are kept where `_sidecars` says (row 15452),
    Dew's kernels' picks and verdicts in the bucket (`records_root`).
    JAX's settings the caller made are theirs (`_asked`, row 15453): a kernel
    cache they asked JAX for takes the picks' place, and a threshold they set
    is kept; one they left unset keeps every program (`_keep_every_program`).
    """
    from jax.experimental.compilation_cache import compilation_cache

    if not is_uri(path):
        os.makedirs(path, exist_ok=True)
    global _LOCAL_CACHE_LIMIT
    with interrupts_held(), _CACHE_SETUP:
        moved = jax.config.jax_compilation_cache_dir not in (None, path)
        if (root := _environment.read('DEW_XLA_CACHE_ROOT')) and Path(path).is_relative_to(root):
            # Retention is a maintenance operation, never a concurrent reader/writer's eviction.
            if _LOCAL_CACHE_LIMIT is None:
                _LOCAL_CACHE_LIMIT = jax.config.jax_compilation_cache_max_size
            jax.config.update('jax_compilation_cache_max_size', -1)
        elif _LOCAL_CACHE_LIMIT is not None:
            if jax.config.jax_compilation_cache_max_size == -1:
                jax.config.update('jax_compilation_cache_max_size', _LOCAL_CACHE_LIMIT)
            _LOCAL_CACHE_LIMIT = None
        jax.config.update('jax_compilation_cache_dir', path)
        if moved:
            # JAX settles its cache at the process's first compile and keeps it; `reset_cache` forgets
            # it, so the next compile settles it again, under the directory named first, so no compile
            # between the two settles it on the old one; a compile on another thread already settling
            # it is waited for, under JAX's own initialization lock (Dew's JAX build, row 2836).
            compilation_cache.reset_cache()
    local = _sidecars(path)
    # The autotuner's picks follow the policy above, through XLA_FLAGS, unless the caller asked JAX for
    # its kernel caches: JAX's own placement of them in the cache directory would name one directory for
    # every jaxlib and write picks from a process this policy keeps to reading
    # (`jax._src.compiler.get_compile_options`).
    if _asked('jax_persistent_cache_enable_xla_caches') is None:
        _set('jax_persistent_cache_enable_xla_caches', 'none')
    if local is not None and (picks := picks_place(local)) is not None:
        if picks:
            os.makedirs(picks, exist_ok=True)
        apply_xla_flags(f"--xla_gpu_per_fusion_autotune_cache_dir={picks}")
    if local is not None:
        keep_lowerings(local)
    agree_cache_reads()
    _keep_every_program()


def _keep_every_program() -> None:
    """Keep every program in the persistent cache, past each threshold the caller set none of, which is
    theirs (`_asked`): JAX's defaults skip small and fast compilations, so a run's many small programs (its
    kernels' certifying compiles, its schedule, its metrics, its data's transforms) each compiled again on
    every restart, a cache a caller named among them (31 certifying compiles of a resumed run, each under a
    second, missed it)."""
    for name, value in _EVERY_PROGRAM.items():
        if _asked(name) is None:
            _set(name, value)


def _sidecars(path: str) -> str | None:
    """Where the picks and lowerings of the executable cache at `path` are kept, files of this host's
    (`_sidecar_place`): beside it where it is a directory of this host's, in Dew's local cache directory for
    a bucket's where this process can keep files there (`_unwritable`), else nowhere (row 15452)."""
    place = _sidecar_place(path)
    return place if place == path or _unwritable(place) is None else None


def _sidecar_place(path: str) -> str:
    """The directory of this host's files of the executable cache at `path`: the cache's own where it is a
    directory of this host's, Dew's local cache directory for a bucket's (gs://, `is_uri`)."""
    return _local_cache_dir() if is_uri(path) else path


type Setting = int | float | str
"""A value of one of JAX's cache settings Dew may set (`_JAX_DEFAULTS`)."""

_JAX_DEFAULTS: dict[str, Setting] = {'jax_persistent_cache_min_entry_size_bytes': 0,
                 'jax_persistent_cache_min_compile_time_secs': 1.0,
                 'jax_persistent_cache_enable_xla_caches': 'xla_gpu_per_fusion_autotune_cache_dir',
                 'jax_agree_cache_reads_between_hosts': False}
"""JAX's own values of the cache settings Dew may set (`jax._src.config`): a live value neither these nor
Dew's own (`_SET`) is the caller's."""

_EVERY_PROGRAM: dict[str, Setting] = {'jax_persistent_cache_min_entry_size_bytes': -1,
                  'jax_persistent_cache_min_compile_time_secs': 0.0}
"""The thresholds under which JAX's persistent cache keeps every program, whatever its size and compile
time."""

_SET: dict[str, Setting] = {}
"""The value Dew last set of each of JAX's cache settings (`_set`)."""


def _asked(name: str) -> Setting | None:
    """The value of JAX's setting `name` the caller asked for, None where they asked none: named in the
    environment (as JAX reads it, `NAME`), or set on JAX's live configuration to other than JAX's default
    (`_JAX_DEFAULTS`) and Dew's own (`_SET`)."""
    value = getattr(jax.config, name)
    own = _SET.get(name, _JAX_DEFAULTS[name])
    return value if name.upper() in os.environ or value not in (_JAX_DEFAULTS[name], own) else None


def _set(name: str, value: Setting) -> None:
    """Set JAX's setting `name` to `value` as Dew's own (`_asked`)."""
    jax.config.update(name, value)
    _SET[name] = value


_LOWERING_STORE: Callable[[str | None], None] | None = None
_LOWERING_DIRECTORY: str | None = None
_LOWERING_LOCK = threading.Lock()


def lowering_store(install: Callable[[str | None], None]) -> None:
    """Register the kernels' lowering store when their report loads: its process's memory alone until a cache
    directory is named (`keep_lowerings`), which a process may have configured first. The cache itself imports
    no kernels, so its users' code digests stay independent of them."""
    global _LOWERING_STORE
    with interrupts_held(), _LOWERING_LOCK:
        _LOWERING_STORE = install
        install(_LOWERING_DIRECTORY)


def keep_lowerings(path: str | None = None) -> None:
    """Install the lowering provider for an enabled cache. A standalone compile can see a named
    JAX directory before any runtime has configured Dew's cache or opened a backend."""
    global _LOWERING_DIRECTORY
    if path is None:
        named = jax.config.jax_compilation_cache_dir
        if (not named or not jax.config.jax_enable_compilation_cache
                or os.path.join(_sidecar_place(named), 'pallas') == _LOWERING_DIRECTORY):
            return
        path = _sidecars(named)
        if path is None:
            return
    directory = os.path.join(path, 'pallas')
    with interrupts_held(), _LOWERING_LOCK:
        if directory != _LOWERING_DIRECTORY:
            _LOWERING_DIRECTORY = directory
            if _LOWERING_STORE is not None:
                _LOWERING_STORE(directory)


def rime_build(device) -> str | None:
    """The standalone PJRT compiler's version, including the build embedded in each executable.
    XLA's CUDA plugin and its Rime extension can be installed beside a different standalone build."""
    return device.client.platform_version if device.platform in RIME_PLATFORMS else None


@functools.cache
def plugin_builds() -> str:
    """The build of each CUDA PJRT plugin installed, in order of the builds' names (an order any other reader
    of the installed wheels can take): `-<build>-<version>` each, then `-rime-<digest>`, the library of Rime's
    they call (`dew._builds.rime_xla_digest`). The GPU compile, XLA's, Triton's, Mosaic GPU's and Rime's, runs
    in the plugin and Rime, and Dew builds its plugins again under one jax and jaxlib, a version each
    (row 3560). Read once: a process installs none while it runs, and each read scans the installed
    distributions' metadata (row 11803: a kernel pick's every store and read named its file through it)."""
    builds = sorted(cuda_builds())
    suffix = "".join(f"-{build}-{importlib.metadata.version(f'jax-{build}-pjrt')}" for build in builds)
    library = rime_xla_digest()
    return f"{suffix}-rime-{library[:16]}" if library else suffix


def cuda_libraries() -> tuple[tuple[str, int | None], ...]:
    """The versions of cuBLAS and cuDNN this process's CUDA plugin loads, as JAX's plugin reads them for its
    own check (`jax._src.lib.cuda_versions`), at the precision NVIDIA promises compatibility at and JAX
    checks them at: the major and minor version, a patch ignored. They are the libraries whose state a GPU
    compile writes into its executable for a loader to read again: the GEMM algorithms XLA's autotuner picked
    for that cuBLAS, the cuDNN graphs it serialized. A library the plugin cannot load is None: a compile here
    writes none of its state. Empty where no CUDA plugin is installed."""
    from jax._src.lib import cuda_versions

    if cuda_versions is None:
        return ()

    def loaded(read: Callable[[], int]) -> int | None:
        # JAX's own reader raises where the library does not load, whatever it raises (from 0.12.1 its
        # binding's untranslated SystemError), as JAX's plugin check takes it (jax_plugins/cuda:
        # `_version_check`, which catches the same).
        try:
            return read() // 100
        except Exception as refused:
            _log.debug("a CUDA library does not load, so a compile writes none of its state: %s",
                       str(refused))
            return None

    return (("cublas", loaded(cuda_versions.cublas_get_version)),
            ("cudnn", loaded(cuda_versions.cudnn_get_version)))


CUDNN_DEVICELESS_LEAST = (9, 8)
"""The least cuDNN, by major and minor version, XLA plans a cuDNN call with where no device is
(`dew.nn.kernels.compiling.CUDNN_DEVICELESS`): an older one refuses each such plan ("Deviceless cuDNN
compilation requires cuDNN >= 9.8")."""

CUDA_DRIVER = "libcuda.so.1"
"""The CUDA driver's library, by the soname every driver installs: cuDNN's runtime-compiled engines link it,
so a cuDNN plan compiled with no device loads it too."""


@functools.cache
def deviceless_cudnn() -> str | None:
    """Why this host's cuDNN plans no call with no device (a compile-only GPU's, or a GPU assumed), None where
    it does: a plan's compile loads cuDNN, of at least `CUDNN_DEVICELESS_LEAST`, the engines it compiles
    plans from, which link the CUDA driver's library (`CUDA_DRIVER`; without it cuDNN fails to load them,
    CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED), and cuBLAS's distribution, whose cuBLASLt XLA's compile loads
    beside it (without it the compile aborts). Read once: a process installs none while it runs."""
    import ctypes

    libraries = dict(cuda_libraries())
    cudnn = libraries.get("cudnn")
    if cudnn is None:
        return "this host loads no cuDNN library"
    if divmod(cudnn, 100) < CUDNN_DEVICELESS_LEAST:
        return (f"this host's cuDNN {cudnn // 100}.{cudnn % 100} plans nothing with no device, which "
                f"{'.'.join(map(str, CUDNN_DEVICELESS_LEAST))} first does")
    if libraries.get("cublas") is None:
        return "this host loads no cuBLAS, whose cuBLASLt a cuDNN plan's compile loads"
    try:
        ctypes.CDLL(CUDA_DRIVER)
    except OSError as missing:
        return f"this host loads no CUDA driver library, which cuDNN's compiled engines link: {missing}"
    return None


def topology_digest(serialized: bytes) -> str:
    """The digest of a GPU topology as its client serializes it
    (`jax.experimental.topologies.get_attached_topology("cuda").serialize()`): a host's GPUs, its SKU's
    memory, clocks and multiprocessors, which XLA's compile and its persistent cache key read. A process
    reading its attached GPUs and a host's prepare reading the file its node wrote (`host_gpus`) digest the
    same bytes."""
    return hashlib.sha256(serialized).hexdigest()


def autotune_dir(path: str) -> str:
    """Where the GPU picks of the executables cached under `path` go, for this
    jaxlib and the build of each CUDA PJRT plugin installed beside it (`plugin_builds`): XLA's
    per fusion, and Dew's kernels' beside them (`kernel_picks_path`), each pick's speed the plugin's
    compile's."""
    return os.path.join(path, 'autotune', f"jaxlib-{_jaxlib()}{plugin_builds()}")


@functools.cache
def _jaxlib() -> str:
    """The installed jaxlib's version, read once (`plugin_builds`)."""
    return importlib.metadata.version('jaxlib')


def records_root() -> str:
    """Where Dew's own records of the executable cache this process compiles to are kept, beside its
    executables (`autotune_dir`, whether or not this process can write there): its kernels' measured picks
    (`kernel_picks_path`), certification's verdicts and derived choices (`dew.nn.kernels.tuning`), each read
    and written where its reader states. A bucket's cache (gs://, `is_uri`) keeps them in the bucket, read
    and written as objects (`tuning._contents`, `tuning._published`), so every node reading the cache reads
    them too: kept on each host apart, a node of a pool new to the cache certified and measured every kernel
    again (row 15528's were made under a `gs:` tree in the working directory instead). A bucket that takes
    no conditional write (`_publishing`: a zonal GCS bucket's), or none known, keeps them on this host."""
    cache = default_compilation_cache_dir()
    return autotune_dir(cache if is_uri(cache) and _publishing(cache) else _sidecar_place(cache))


_PUBLISHING: dict[str, bool] = {}
"""Each bucket root's `_publishing`, once its store answered it."""


def _publishing(root: str) -> bool:
    """Whether the bucket at `root` is known to take the conditional writes Dew's records are made by (the
    data layer's store, `dew._files.publisher`), asked once a process: one whose layout its store could not
    read (gcsfs's lookup refused or failed) keeps the process's records on its host, never asking each
    record's lookup again. None is known where no data layer is imported, which registers the store, and
    asked again once it is."""
    if (known := _PUBLISHING.get(root)) is None:
        store = publisher()
        if store is None:
            return False
        known = _PUBLISHING[root] = bool(store.publishes(root))
    return known


def kernel_picks_path(device_kind: str) -> str:
    """The file of Dew's kernel configs measured on GPUs of `device_kind`
    (`dew.nn.kernels.tuning`), beside XLA's picks (`records_root`), one file a jax: Pallas lowers a kernel
    in jax, which a release moves without jaxlib, so a store shared by every jax kept each fork's copy of a
    GPU's picks that every other jax's read parsed (row 3837)."""
    name = device_kind.lower().replace(' ', '_').replace('/', '_')
    return os.path.join(records_root(), 'kernels', f"jax-{jax.__version__}", f"{name}.json")


def silicon_profile_path(device_kind: str, *, host: str | None = None,
                         bus_id: str | None = None) -> Path:
    """Host-local cache file for a live GPU's probed `NodeSiliconProfile` (`dew.nn.kernels.silicon_cal`),
    always kept under this host's local sidecar cache (`_sidecar_place`) because silicon clocks, bandwidth,
    and launch latency belong to a physical device rather than a shared bucket."""
    import socket

    def safe(text: str) -> str:
        return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text.lower())

    node = safe(socket.gethostname() if host is None else host)
    sku = safe(device_kind)
    place = f"_{safe(bus_id)}" if bus_id else ""
    return Path(_sidecar_place(default_compilation_cache_dir())) / "silicon" / f"{node}_{sku}{place}.json"


_CONTEXTS: list = []


UNPORTABLE: list = []
"""The contexts Dew carries whose values no other process states alike (Qwix's interceptor around a call and
its suspension, `QWIX_AROUND`, `QWIX_SUSPENDED`): carried to another thread (`carried`), held in no program's
key (`Carried.traced`)."""


UNPRICED_STATES: set[int] = set()
"""The places in JAX's trace context of Dew's contexts no price or kernel's name states (`_context`'s
`priced`): a model's placement, remat and projection roles, which its code reads as it chooses its launches
and no launch's body reads, so a kernel launched alike under two of them is one kernel."""

STATE_LABELS: dict[int, str] = {}
STATE_INDEX: dict[object, int] = {}
"""Each of Dew's contexts (`_CONTEXTS`) by its place in JAX's trace context, as a price states it
(`dew.nn.kernels.options.price_states`): by its order among them, the same in every process. JAX names every
user context alike ("user_context"), and places each state at its registration, so a process that imported
Pallas before Dew placed its states before Dew's contexts and a lowering worker after them: named by place,
every kernel a worker lowered was named apart from its parent's and lowered again."""


CONTEXT_LABEL = "dew context "
"""The label of a context of Dew's, before its place among them (`_registered`): a name every process
states alike, Dew's contexts registered in its modules' order."""


FACT_STATES: set[int] = set()
"""The places in JAX's trace context of Dew's contexts a trace reads only through a fact of their value
(`FactContext`), which the key of a trace held with the facts it read leaves out
(`dew.nn.kernels.options.trace_context`'s `facts_apart`)."""

SCOPE_STATES: set[int] = set()
"""The places in JAX's trace context of Dew's contexts a trace reads only as the scope facts answer within
(`dew._facts.scoped_fact`'s: Qwix's, `dew.nn.qwix_rules._scope`), which the key of a trace held with the
facts it read leaves out as it does `FACT_STATES`: each fact it read is asked again in the scope it is taken
in, and one reading none holds under any of their values (a span traced within a declared call's held rules,
taken outside them)."""

ADMITTED_STATES: set[int] = set()
"""The places of those (`FACT_STATES`) a run's execution admits rather than its model means: a server's
steps' room (`WORKSPACE`), carried to another thread as any context is (`carried`), never to a rule JAX
traces later (`captured`), which reads the room its own execution admits."""


@traced_fact
def context_value(label: str):
    """The value here of Dew's context labeled `label` (`STATE_LABELS`): a fact a trace reads where its code
    reads the context (`FactContext.value`), its answer the context's own value (a flag, a role, the
    residuals a remat rung names), which a held program's record states for a restart to ask again."""
    return _CONTEXTS[int(label.removeprefix(CONTEXT_LABEL))].value


class FactContext:
    """A context of Dew's (`_context`) its readers read through a fact of its value (`context_value`), set as
    JAX's own is (`context(new_value)`). The key of a trace held with its facts leaves it out (`FACT_STATES`):
    a trace reading none of it holds under any of its values, and one reading it where it answers alike,
    a value made under each answer held beside the others (`holding`). Its setting keeps the block's own
    answers from the recordings around it (`dew._facts.answering`): set within a model's own trace (a
    decoder stack's tie at a layer, a remat rung), a program held around the block holds where its caller
    takes it. JAX keys its own trace caches on it whole, as on any of its contexts."""

    def __init__(self, context) -> None:
        self.context, self.label = context, STATE_LABELS[STATE_INDEX[context]]
        FACT_STATES.add(STATE_INDEX[context])

    @property
    def value(self):
        """The context's value here, read as a fact (`context_value`)."""
        return context_value(self.label)

    @contextlib.contextmanager
    def __call__(self, new_value) -> Iterator[None]:
        with answering(context_value), self.context(new_value):
            yield


def _context(default_value=None, *, priced: bool = True, portable: bool = True, scoping: bool = False):
    """A context of Dew's that JAX keys its trace and compile caches on (`jax.make_user_context`), each one
    registered (`_registered`); `scoping`, one read only as the scope facts answer within (`SCOPE_STATES`)."""
    context = jax.make_user_context(default_value)
    _registered(context, priced=priced, portable=portable)
    if scoping:
        SCOPE_STATES.add(STATE_INDEX[context])
    return context


def fact_contexts() -> tuple:
    """Dew's contexts read only through a fact of their value (`FactContext`, `FACT_STATES`): what the key of
    a trace held with the facts it read leaves out, a restart's among them (`dew.nn.kernels.restarts`)."""
    return tuple(context for context in _CONTEXTS if STATE_INDEX[context] in FACT_STATES)


def _fact_context(default_value=None, *, priced: bool = True, admitted: bool = False) -> FactContext:
    """A context of Dew's (`_context`) read only through a fact of its value (`FactContext`); `admitted`, one
    a run's execution admits (`ADMITTED_STATES`)."""
    held = FactContext(_context(default_value, priced=priced))
    if admitted:
        ADMITTED_STATES.add(STATE_INDEX[held.context])
    return held


def _registered(context, *, priced: bool, portable: bool = True) -> None:
    """`context`, a JAX user context of Dew's or of a library Dew carries, carried whole to a trace in
    another thread (`_CONTEXTS`, `carried`: each holds per thread, which a copied context does not carry) and
    labeled at its place in JAX's trace context (`STATE_LABELS`), found there by a value of its own. One not
    `priced` is left out of a price's and a kernel's name's context (`UNPRICED_STATES`); one not `portable`,
    whose value no other process states alike, out of what a program's key holds (`UNPORTABLE`)."""
    from jax._src import config as jax_config

    marker = object()
    with context(marker):
        states = jax_config.trace_context()
    at = next(at for at, value in enumerate(states) if value is marker)
    STATE_LABELS[at] = f"{CONTEXT_LABEL}{len(_CONTEXTS)}"
    STATE_INDEX[context] = at
    _CONTEXTS.append(context)
    if not priced:
        UNPRICED_STATES.add(at)
    if not portable:
        UNPORTABLE.append(context)


KERNEL_TUNES = _context(0, priced=False)
"""How many times this process's kernel picks changed (`dew.nn.kernels.tuning_run.tune`):
a context JAX keys its trace and compile caches on, so a program lowered
after picks change traces again. Made at `import dew`, as JAX makes a user
context only beside no other JAX call. A count no other process shares, it states
nothing a store keeps (`priced=False`): a launch's picks are its configs, which its
program and its kernels' names hold; counted in a price's context, a tuned cold
start kept every body under names its warm restart never read (a B300 step walking
its 450 bodies again before each compile-cache hit)."""

class IdentityCache[K, V]:
    """Weak identity-keyed cache mapping live objects `K` to values `V` outside `__dict__` without invoking
    `K.__hash__`, evicting entries automatically when `K` is garbage-collected."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[weakref.ref[K], V]] = {}

    def _evict(self, key: int, ref: weakref.ref[K]) -> None:
        if (held := self._entries.get(key)) is not None and held[0] is ref:
            self._entries.pop(key, None)

    def get_or_set(self, owner: K, compute: Callable[[], V]) -> V:
        return self.get_or_call(owner, lambda _: compute())

    def get_or_call(self, owner: K, compute: Callable[[K], V]) -> V:
        key = id(owner)
        held = self._entries.get(key)
        if held is not None and held[0]() is owner:
            return held[1]
        value = compute(owner)
        self._entries[key] = (weakref.ref(owner, lambda dead, k=key: self._evict(k, dead)), value)
        return value


def cached_hash[T](cls: type[T]) -> type[T]:
    """Cache `__hash__` on an immutable frozen dataclass outside `__dict__` so `vars()`, `__getstate__()`,
    `dataclasses.fields()`, and canonical rung/program digests see only declared fields."""
    orig_hash = cls.__hash__
    if orig_hash is None:
        raise TypeError(f"{cls.__qualname__} is unhashable")
    cache: IdentityCache[T, int] = IdentityCache()

    def hashed(self: T) -> int:
        return cache.get_or_call(self, orig_hash)

    dunder = "__hash__"
    setattr(cls, dunder, hashed)
    return cls


BARRIERED = _context(default_value=False)
"""Whether precision's error-free transforms hold their operands behind an optimization barrier where the
running jaxlib marks their arithmetic uncontracted instead (`dew.nn.precision.rounding_alone`), keyed on as
`KERNEL_TUNES` is: the suite runs the barrier path on a lane whose jaxlib marks (row 8378), and a program
traced on one path is never run on the other."""

WHOLE = _context(default_value=False)
"""Whether a model runs its layer stack and sequences whole (`dew.nn.sharding.whole`), keyed on as
`BARRIERED` is: a trace reads it, so JAX's trace context holds it, and a program traced whole is never run
staged."""

RULES_BOUND = _context(default_value=False)
"""Whether the layout rules in context are a layout's (`dew.mesh.bound_rules`), an empty table among them,
which Flax's context alone cannot tell from none, keyed on as `WHOLE` is: a trace reads it
(`dew.mesh.held_rules`), so a program traced under a layout's empty table, placing nothing, is never run
where the default table places its rows, nor the other way (row 15511)."""

PLACING = _context(None)
"""What places the traced program's parameters (`dew.nn.sharding.placing`: a trainer's layout, or
`dew.nn.sharding.FORWARD` for a served or scored model's forward-only trace, each weight whole), None
outside any, keyed on as `WHOLE` is: a projection mapped per shard reads it as it traces, so a call's
identity states it with JAX's trace context, and a program traced under one placement is never run under
another."""

GATHERED = _context(default_value=False, priced=False)
"""Whether the step traced keeps each layer's gathered weights for its backward
(`dew.nn.residuals.keeping_gathered`), keyed on as `PLACING` is: its remat policies and its products'
routes read it as they trace, so a program traced keeping them is never run where the plan gathers them
again, nor the other way, a jitted callee's trace among them."""

TIED_AT_LAYER = _fact_context(default_value=False, priced=False)
"""Whether the layer tracing had its weights tied by its decoder stack at the layer before's input
(`dew.nn.sharding.tied_at_layer`), keyed on as `GATHERED` is: a projection mapped per shard reads it as it
traces, leaving out its own tie, so a program traced under a stack's tie is never run where nothing ties.
Read as a fact (`FactContext`), so a marked span reading none of it is held across a stack's tied layers and
its untied first."""

LOOP_GATHERED = _context(default_value=False, priced=False)
"""Whether the step traced reads a looped decoder's block gathered once by its plan's choice
(`dew.nn.backbones.loop_gathering.planned_gathering`, `Rung.loop_gathered`), keyed on as `GATHERED` is: its
loop reads it as it traces, so a program traced reading the block where it lies is never run where the plan
gathers it, nor the other way."""

READS_TRACED = _fact_context(default_value=False, priced=False)
"""Whether a gathered loop's reads analysis traces its pass (`dew.nn.backbones.loop_gathering.read_dtypes`),
keyed on as `GATHERED` is: a row operation marks its weights there (`dew.nn.weighed_rows.rows_weighed_first`,
`dew.nn.derivative_kinds.RowWeights`), so a program traced for that analysis is never run as a step's. Read
as a fact (`FactContext`), so a marked span reading none of it is held across the analysis and the step."""

EXPERT_WIRE = _context(default_value=False, priced=False)
"""Whether the program traced draws (`dew.nn.moe.inference_exchanges`: a server's step and prefill, a
sampler's generation), which no training step does: an expert layer's exchange there moves its rows as its
recipe's codes and scales (`moe.ExpertMLP`, `moe.rows_wire`), keyed on as `GATHERED` is, so a program
traced moving them so is never run where a step trains, nor the other way."""

EXCHANGED = _context(default_value=(), priced=False)
"""The mesh axes the expert exchange tracing runs over (`dew.nn.moe`'s map of it, `expert_routes.exchanged`),
none outside one: the axes its banks' experts split over, a device's linear index over them naming its own
experts, which an adapter's groups read where they lie (`expert_routes.Groups.first`), keyed on as `GATHERED`
is, so a program traced for one exchange's devices is never run for another's."""

ROWS_SPLIT = _context(default_value=(), priced=False)
"""The mesh axes an expert dispatch's map splits the routed rows over (`dew.nn.moe`'s,
`expert_routes.rows_split`), none outside one, a pipeline's stage none of them: each expert's rows lie on
every device of those axes but the exchange's (`EXCHANGED`), whose devices hold other experts, so a statistic
a rule takes over an expert's rows spans them (`dew.nn.expert_rules.ruled_product`); keyed on as `GATHERED`
is, the program's collectives its own."""

ROWS_PLACED = _context(default_value=None, priced=False)
"""The placement an enclosing map of the caller's states of an expert layer's routed positions over its manual
axes (`dew.nn.moe.rows_placed`, a `PartitionSpec` of the layer's input), None where it states none: the order
a rule tiling each expert's rows reads of rows that map splits (`expert_routes.global_positions`), keyed on as
`GATHERED` is, so a program traced under one placement, or none, is never run under another."""

REPLICAS_APART = _context(default_value=(), priced=False)
"""The replica axes of the mesh a step traces on whose replicas sit on hosts apart
(`dew.newton_schulz.spread_on`), keyed on as `GATHERED` is: Muon's spread reads it as it traces, iterating a
set every replica holds alike within each such replica, so a program traced for one mesh's links is never
run for another's."""

UPDATE_SPLITS = _context(default_value=frozenset(), priced=False)
"""The mesh axes each update's placement splits, by the update's path (`jax.tree_util.keystr`), as the step
a trace is for places them (`dew.newton_schulz.spread_on`), keyed on as `REPLICAS_APART` is: Muon's spread
reads it as it traces, gathering a joined set's result once where every device it spreads over holds each
of the set's updates whole, so a program traced for one placement is never run for another's."""

RECOMPUTED = _fact_context(None, priced=False)
"""The residuals a decoder block's remat rung has the layers that compute them recompute
(`dew.nn.residuals.recomputing`), None outside a rung, keyed on as `GATHERED` is: a delta rule, log-linear
attention, a memory and a gated MLP read it as they trace, so a checkpointed callable traced under one rung
is never replayed from JAX's trace cache under another. Read as a fact (`FactContext`), so a marked span
reading none of it is held across rungs."""

RETAINED = _fact_context((), priced=False)
"""The names a block's remat rung saves or offloads (`dew.nn.residuals.recomputing`), keyed on and read as
`RECOMPUTED` is."""

KERNEL_SEEN = _context(None)
"""The collection a lowering records its kernel launches into as it traces them
(`dew.nn.kernels.generation.seen`): JAX keys its trace caches on its identity, so a
trace cached before traces, and records, again. The program is the same, and so
is its key in the persistent cache, which reads no user context."""

KERNEL_ROUTES = _context(())
"""The collections each open `dew.nn.kernels.generation.routes` block records its dispatches' routes
into: JAX keys its trace caches on their identities, as on `KERNEL_SEEN`'s, so a trace cached before
traces, and reports its routes, again."""

class Collecting(NamedTuple):
    """How a context collects (`collecting`): the attribute of its collection holding the list a held trace
    keeps and collects again wherever it is taken (None: the collection itself, `_listed`), its entries data
    alone, no value of the trace that made them; and the fresh collection a trace collecting apart holds in
    place of one (`apart`: an empty one of its type, or one keeping what the collection states beside its
    list, a planner's target)."""

    attribute: str | None
    apart: Callable[..., object]


COLLECTING: dict[Hashable, Collecting] = {}
"""The contexts a trace collects into for the block around it (a weighing's selected calls, a pricing's
regions, a discovery's fusible products), each beside how it collects (`Collecting`). A trace held apart
from its block (a marked span's, `dew.nn.derivatives._span_key`) keys on whether each collects, never on
its collection (`collecting_as_stated`), and collects apart (`collected_apart`), each entry's receipt
collected again wherever its held trace is taken (`collect_again`, `dew.nn.derivatives.Recorded.replay`),
its first time too: no held trace keeps another trace's values."""

COLLECTS = "collecting"
"""What a context collecting holds in a held trace's key (`collecting_as_stated`)."""


def _fresh[Collection](held: Collection) -> Collection:
    """An empty collection of `held`'s type: what a trace collecting apart holds in its place
    (`collecting`)."""
    return type(held)()


def collecting[Context: Hashable, Collection](
        context: Context, attribute: str | None = None, *,
        apart: Callable[[Collection], Collection] = _fresh) -> Context:
    """`context`, a JAX user context of Dew's or a context variable a trace collects plain data into while it
    holds a collection (its list the collection's `attribute`, or the collection itself; `apart` of it
    collecting apart, a fresh one of its type unless told; None, nothing), registered (`COLLECTING`)."""
    COLLECTING[context] = Collecting(attribute, apart)
    return context


def _collectors() -> tuple[Hashable, ...]:
    """The contexts registered as collecting (`COLLECTING`), read in one step: a module registering its own
    (`collecting`, on its first import) in another thread while a trace reads them grows the registry, which
    a loop over it would be walking."""
    return tuple(COLLECTING)


def _listed(context: Hashable, collection) -> list:
    """The list `collection`, `context`'s, collects into (`collecting`'s attribute of it, or itself)."""
    attribute = COLLECTING[context].attribute
    return collection if attribute is None else getattr(collection, attribute)


def _held_by(context):
    return context.get() if isinstance(context, contextvars.ContextVar) else context.value


@contextlib.contextmanager
def _holding(context, value) -> Iterator[None]:
    if not isinstance(context, contextvars.ContextVar):
        with context(value):
            yield
        return
    with scoped(context, value):
        yield


@contextlib.contextmanager
def collected_apart() -> Iterator[list[tuple[Hashable, tuple]]]:
    """A block whose traces collect apart from the block around it: each collecting context holding a
    collection holds a fresh one of its type in it, what each collected the yielded list's after it, collected
    into the block around it only where its trace is taken (`collect_again`), its first time too."""
    found: list[tuple[Hashable, tuple]] = []
    fresh = [(context, COLLECTING[context].apart(held)) for context in _collectors()
             if (held := _held_by(context)) is not None]
    with contextlib.ExitStack() as stack:
        for context, made in fresh:
            stack.enter_context(_holding(context, made))
        yield found
    found.extend((context, tuple(_listed(context, made))) for context, made in fresh)


def collectors_key() -> tuple:
    """The collections around a held trace as its key states them, read where it is asked for (a region's
    marked span's, `dew.nn.derivatives.recorded`): each
    context collecting replayable facts that holds a collection (`COLLECTING`: what the trace collected is
    collected again wherever it is taken, `collect_again`), so a trace made where none collected is no
    weighing's."""
    return tuple(context for context in _collectors() if _held_by(context) is not None)


def collect_again(collected: tuple[tuple[Hashable, tuple], ...]) -> None:
    """What a held trace collected apart (`collected_apart`) collected into each context collecting here."""
    for context, made in collected:
        if (held := _held_by(context)) is not None:
            _listed(context, held).extend(made)


READ_AS_FACTS: set[contextvars.ContextVar] = set()
"""The context variables of Dew's a trace reads only through a traced fact (`read_as_fact`), which the key of
a trace held with the facts it read leaves out (`dew.nn.kernels.options.trace_context`'s `facts_apart`)."""


def read_as_fact[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """`variable`, a context variable a trace reads only through a traced fact (the certifying device,
    `dew.nn.kernels.report.certifying_kind`): registered so the key of a trace held with the facts
    it read leaves it out (`READ_AS_FACTS`)."""
    READ_AS_FACTS.add(variable)
    return variable


DEFAULTED: dict[contextvars.ContextVar, object] = {}
"""The context variables of Dew's whose default is the meaning of their being unset, each beside that default
(`elided_at_default`): one holding its default keys a trace exactly as one unset
(`dew.nn.kernels.options.trace_context`), compared by equality."""
DEFAULTED_STATED: dict[contextvars.ContextVar, Hashable] = {}
"""Pre-stated defaults of `DEFAULTED` (`stated(default)`), avoiding repeated `stated` calls in
`options.trace_context`."""


def elided_at_default[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """`variable`, a context variable of Dew's whose declared default is the meaning of its being unset (every
    reader reads it with no fallback, `get()`): registered with that default (`DEFAULTED`), so a trace under a
    block setting it to its default (`compiling.read_offline`'s no compile for devices) keys exactly as one
    under no block. Only such a variable may register: a reader's own fallback (`get(fallback)`) tells its
    being set from unset. Refused for a variable declaring no default, which holds no meaning of unset."""
    try:
        default = contextvars.Context().run(variable.get)
        DEFAULTED[variable] = default
        DEFAULTED_STATED[variable] = stated(default)
    except LookupError as missing:
        raise ValueError(f"context variable {variable.name!r} declares no default: no value of it means "
                         f"unset, so none keys as unset") from missing
    return variable


@contextlib.contextmanager
def unrecorded() -> Iterator[None]:
    """A block whose traces record no launches or routes (`KERNEL_SEEN`, `KERNEL_ROUTES`): a nested trace
    whose launches and routes are its caller's to record (a portable walk under its dispatch's receipt) keys
    alike under every receipt around it, so one cached trace serves them all, where each receipt's identity
    traced it again (row 6740). A trace that records launches or routes of its own is not one to run here: its
    records would be dropped."""
    with KERNEL_SEEN(None), KERNEL_ROUTES(()):
        yield

KERNEL_PINS = _context(())
"""The `(kernel, config)` pairs `dew.nn.kernels.tuning.pinned` holds in this
thread, keyed on as `KERNEL_TUNES` is."""

KERNEL_ASSUMED = _context(None, priced=False)
"""The device `dew.nn.kernels.generation.assumed` stands in for in this thread (`generation.Assumption`:
its generation and its facts where given them), keyed on as `KERNEL_TUNES` is, so a program traced for one
device's launches traces again for another's. No price or kernel's name states it: its lowering mode is the
price context's own (`dew.nn.kernels.options._lowering_mode`), the same for a GPU's own unassumed lowering
and an assumption of that GPU, which a lowering worker lowering its parent's launch makes."""

KERNEL_TRIAL = _context(None, priced=False)
"""`trial` within a trace no program emits as traced (`trial`), else None."""


@contextlib.contextmanager
def trial() -> Iterator[None]:
    """A block whose traces are trials no program emits as traced (`dew.nn.kernels.report`'s
    `certified`): a route asking whether a launch keeps its tile; their launches certify nothing, a program
    tracing them for itself certifying each. Keyed on as `KERNEL_TUNES` is (`KERNEL_TRIAL`), so a program
    never takes a trial's trace and its launches uncertified; no price's or kernel's name's."""
    with KERNEL_TRIAL("trial"):
        yield


KERNEL_CHOICES = _context(())
"""The `(choice, kernel)` pairs `dew.nn.kernels.generation.chosen` holds in
this thread, keyed on as `KERNEL_TUNES` is, so a program traced before a
choice traces again within it."""

FORWARD_MODE_ATTENTION = _context(0)
"""1 where this thread traces attention for `jax.jvp` (`dew.nn.attention.forward_mode_attention`), else 0,
keyed on as `KERNEL_CHOICES` is: a reverse-only kernel's call is written forward-differentiable there and
plainly elsewhere, so a
program traced on either side traces again on the other."""

DONATED_STATE = _context(0)
"""1 where this thread traces a program that owns and donates the recurrent states it steps
(`donated_state`), else 0, keyed on as `DRAWING` is: its steps update their states in place, so its trace is
never a keeping caller's, nor theirs its."""


@contextlib.contextmanager
def donated_state():
    """Within it the program being traced owns the recurrent states it steps and donates them (a serving
    step's cache, `dew.inference.serving_kernel`): each step updates its state in place, one operand its
    launch reads and writes, so the donated buffer is the next state's. Returned as an output of its own, the
    launch wrote the next state apart, which the donated cache then copied back, 4 MiB a layer a step (row
    14174: an LM_HYBRID B8 decode's 12). Outside it, a caller that keeps its state (a state not donated, which
    an in-place update would have XLA copy first) takes the state's own output. JAX keys its trace and
    compile caches on it (`DONATED_STATE`): a jitted function traced on one side of it traces again on the
    other."""
    with DONATED_STATE(1):
        yield

DRAWING = _context(0)
"""1 where this thread traces a draw of a model's variables (`dew.nn.kernels.generation.drawing`), else 0,
keyed on as `KERNEL_CHOICES` is: a draw selects no kernel, so its trace is never another's, and one draw's
trace within another's is that draw's (row 12092)."""

NUMERICS = _context(None)
"""The run's numerics `dew.nn.kernels.generation.run_precision` holds in this thread
(`dew.nn.numerics.Numerics`, None outside any), keyed on as `KERNEL_TUNES` is, so a program traced under one
run's numerics, its outputs' dtype and its ops' forms, traces again under another's."""

PROJECTION_ROLE = _fact_context(None, priced=False)
"""The role of the projections a trace is in (`dew.nn.numerics.projection_role`), None outside any, keyed on
as `NUMERICS` is: the run's low-precision recipe reads it as a projection traces (`recipe_role`), so a
projection jitted under one role (an MLP's, which the recipe takes) traces again under another's (a
router's, which it keeps). Read as a fact (`FactContext`), so a marked span reading none of it is held across
roles."""

QUANTIZED_TRACE = _context(None)
"""What a quantized model's methods trace under, its provider's kind and spec
(`dew.quantization`), keyed on as `KERNEL_TUNES` is. Qwix intercepts
`jax.lax.dot_general` by swapping its code while a wrapped method runs, and
`jnp.matmul`, `jnp.dot` and the other contractions that reach it are jitted,
so a trace of one taken under the swap holds its quantized product, which JAX's
cache would hand a later plain call of the same shapes, and a plain trace a
quantized call. In this context their traces are kept apart."""


_FLAX_NN = None
_JAX_CONFIG = None
_NAMED_CACHE: tuple[tuple[int, int], tuple[tuple[str, "_TraceState"], ...]] | None = None


def _flax_nn():
    global _FLAX_NN
    if _FLAX_NN is None:
        from flax import linen as nn

        _FLAX_NN = nn
    return _FLAX_NN


def _jax_config():
    global _JAX_CONFIG
    if _JAX_CONFIG is None:
        from jax._src import config

        _JAX_CONFIG = config
    return _JAX_CONFIG


_APART_CACHE: (
    tuple[tuple[int, int, int, int], tuple[frozenset, frozenset, frozenset, frozenset]] | None
) = None


def apart_contexts(extra: set[contextvars.ContextVar] | frozenset[contextvars.ContextVar], *,
                   facts_apart: bool, launch: bool) -> frozenset[contextvars.ContextVar]:
    """Cached union of context variables excluded from `options.trace_context` (`UNTRACED | extra`, plus
    `READ_AS_FACTS` when `facts_apart` and `OUTSIDE_LAUNCH` when `launch`), invalidated on registration."""
    global _APART_CACHE
    counts = (len(UNTRACED), len(extra), len(READ_AS_FACTS), len(OUTSIDE_LAUNCH))
    if _APART_CACHE is None or _APART_CACHE[0] != counts:
        base = frozenset(UNTRACED | extra)
        with_facts = base | READ_AS_FACTS
        _APART_CACHE = (counts, (base, with_facts, base | OUTSIDE_LAUNCH, with_facts | OUTSIDE_LAUNCH))
    return _APART_CACHE[1][(1 if facts_apart else 0) + (2 if launch else 0)]


def unrecorded_trace_context(*, facts_apart: bool = False, collecting_stated: bool = False) -> tuple:
    """`jax._src.config.trace_context()` with `KERNEL_SEEN` masked to `None`, `KERNEL_ROUTES` masked to `()`,
    (when `facts_apart`) `FACT_STATES | SCOPE_STATES` masked to `None`, and (when `collecting_stated`) any
    active collecting JAX user context masked to `COLLECTS`, without entering/exiting JAX user contexts."""
    traced = _jax_config().trace_context()
    seen_at, routes_at = STATE_INDEX[KERNEL_SEEN], STATE_INDEX[KERNEL_ROUTES]
    collect_indices = (
        tuple(STATE_INDEX[ctx] for ctx in _collectors()
              if not isinstance(ctx, contextvars.ContextVar) and ctx in STATE_INDEX
              and traced[STATE_INDEX[ctx]] is not None)
        if collecting_stated else ()
    )
    apart_states = FACT_STATES | SCOPE_STATES if facts_apart else ()
    has_masked = traced[seen_at] is not None or traced[routes_at] != () or bool(collect_indices) or any(
        traced[at] is not None for at in apart_states)
    if not has_masked:
        return traced
    masked = list(traced)
    masked[seen_at] = None
    masked[routes_at] = ()
    for at in apart_states:
        masked[at] = None
    for at in collect_indices:
        masked[at] = COLLECTS
    return tuple(masked)


def trace_states() -> tuple[tuple[Callable[..., contextlib.AbstractContextManager[None]], object], ...]:
    """This thread's trace-affecting states as they stand, each beside its value: every context of Dew's but
    those a trace records into (`RECORDING`), and every setting of JAX's that holds per thread, its matmul
    precision, x64, PRNG implementation and default device among them. Two threads under equal states trace
    one program alike; `carried` enters them again in another thread."""
    entries = [(state, state.value) for _, state in _named_states()]
    return tuple(entries)


class _TraceState(Protocol):
    """A state a trace reads (`trace_states`): a JAX user context of Dew's or a setting of JAX's, its value in
    this thread, set within a block by calling it."""

    @property
    def value(self) -> Hashable: ...

    def __call__(self, value: Hashable, /) -> contextlib.AbstractContextManager[None]: ...


def _named_states() -> tuple[tuple[str, _TraceState], ...]:
    """`trace_states`' states, each by a name every process states alike: a context of Dew's by its place
    among them (`_registered`'s label), a setting of JAX's by its own, but whether a compile reads and writes
    the persistent cache, which no program reads."""
    global _NAMED_CACHE
    config = _jax_config()
    holders = config.config._value_holders
    sig = (len(_CONTEXTS), len(holders))
    if _NAMED_CACHE is not None and _NAMED_CACHE[0] == sig:
        return _NAMED_CACHE[1]
    built = (
        *((f"{CONTEXT_LABEL}{at}", context) for at, context in enumerate(_CONTEXTS)
          if context not in RECORDING),
        *((name, state) for name, state in list(holders.items())
          if isinstance(state, config.State) and name != "jax_enable_compilation_cache"),
    )
    _NAMED_CACHE = (sig, built)
    return built


@functools.cache
def _named_state(name: str) -> _TraceState:
    """The state `_named_states` names `name`."""
    if name.startswith(CONTEXT_LABEL):
        return _CONTEXTS[int(name.removeprefix(CONTEXT_LABEL))]
    config = _jax_config()
    state = config.config._value_holders[name]
    if not isinstance(state, config.State):
        raise KeyError(f"{name} names no setting of JAX's a trace reads")
    return state


@dataclasses.dataclass(frozen=True)
class Carried:
    """Trace-affecting states as they stood (`trace_states`), each by its name (`_named_states`) beside its
    value, its global one too, and Flax's logical axis rules, which Flax holds apart from JAX's contexts,
    also per thread: a value equal to another holding equal ones, entered again by calling it (a context
    manager) in another thread or in a later trace of the same program (a derivative's reverse, which JAX
    traces at transposition, outside the blocks its call stood in and under the settings then:
    `dew.nn.derivatives.declared_derivative`, `dew.nn.kernels.generation.linear_map`). Where a rule taken past
    its call captured them (`captured`), whether Qwix's dispatch stood suspended there (`suspending`), which
    the rule's entry restates for the providers it begins within (`entered_rule`)."""

    states: tuple[tuple[str, Hashable], ...]
    axes: tuple
    suspended: bool = False

    def restored(self) -> contextlib.AbstractContextManager[None]:
        """These states entered again in a later trace on this thread (a rule JAX traces past the block its
        call stood in: `dew.nn.derivatives._InContext`, `dew.nn.kernels.generation.linear_map`) as a block's
        own: the answers they give the facts read within, whichever state each reads, are this context's,
        kept from the recordings of the trace around it (`_facts.answering_restored`), which keys on the
        answers it reads itself, never on the rule's. Entered in another thread (`__call__`), they are the
        states its caller's recordings were made under, whose answers those recordings hold."""
        return answering_restored(self)

    @contextlib.contextmanager
    def __call__(self) -> Iterator[None]:
        nn = _flax_nn()
        with nn.logical_axis_rules(self.axes), contextlib.ExitStack() as stack:
            for name, value in self.states:
                # A state that stands so here is entered already: a server enters some 165 twice a step.
                if (held := (state := _named_state(name)).value) is not value and held != value:
                    stack.enter_context(state(value))
            yield

    def traced(self, *apart) -> "Carried":
        """These states a program's trace reads (`_traced_names`): those JAX keys its traces on and Dew's
        contexts except for a library's sentinel (`UNPORTABLE`),
        its process's own: what a program's
        key holds of them (a linear map's, `dew.nn.kernels.generation.linear_map`), plain data every
        process states alike, no cache's location or logging setting; nor the contexts `apart`."""
        names = _traced_names(*apart)
        return Carried(tuple((name, value) for name, value in self.states if name in names), self.axes,
                       self.suspended)


def _traced_names(*apart) -> frozenset[str]:
    """The names (`_named_states`) of the states a program's trace reads (`Carried.traced`), but `apart`'s."""
    return frozenset({*_jax_config().trace_context_names(),
                      *(f"{CONTEXT_LABEL}{at}" for at, context in enumerate(_CONTEXTS)
                        if context not in RECORDING
                        and context not in UNPORTABLE and context not in apart)})


def carried() -> Carried:
    """This thread's trace-affecting states as they stand (`Carried`): a run's numerics and kernel choices
    (`dew.config.RunConfig.traced`) among them, so a program traced where it is entered again is the one
    traced here, under the same keys."""
    entries = [(name, state.value) for name, state in _named_states()]
    return Carried(tuple(entries), tuple(_flax_nn().get_logical_axis_rules()))


_CAPTURED_CACHE: (
    tuple[tuple[int, int, int, int], tuple[tuple[tuple[str, _TraceState], ...], tuple[str, ...]]] | None
) = None


def _captured_parts() -> tuple[tuple[tuple[str, _TraceState], ...], tuple[str, ...]]:
    """Cached `(states_without_admitted, fact_labels_without_admitted)` for `captured()`."""
    global _CAPTURED_CACHE
    named = _named_states()
    sig = (len(_CONTEXTS), len(named), len(FACT_STATES), len(ADMITTED_STATES))
    if _CAPTURED_CACHE is not None and _CAPTURED_CACHE[0] == sig:
        return _CAPTURED_CACHE[1]
    admitted = {STATE_LABELS[at] for at in ADMITTED_STATES}
    kept = tuple((name, state) for name, state in named if name not in admitted)
    labels = tuple(STATE_LABELS[at] for at in FACT_STATES if at not in ADMITTED_STATES)
    parts = (kept, labels)
    _CAPTURED_CACHE = (sig, parts)
    return parts


def captured() -> Carried:
    """This thread's trace-affecting states (`carried`) as a rule traced later restores them (a declared
    derivative's, `dew.nn.derivatives._Calling`; a linear map's expansion and transposition,
    `dew.nn.kernels.generation.linear_map`), Dew's contexts read only as facts among them read through their
    facts (`context_value`, `FACT_STATES`: a projection's role, a remat rung's residuals, the tables a run's
    entry binds): a trace held around the capture holds where each answers as it did, and is traced again,
    capturing its own, where one answers otherwise. A context the run's execution admits (`ADMITTED_STATES`:
    a server's steps' room) is neither read nor carried here: the rule reads what its own execution admits,
    a decision of which its reader records (`dew.nn.qsa._passes_held`)."""
    kept, labels = _captured_parts()
    if is_recording():
        for label in labels:
            context_value(label)
    entries = [(name, state.value) for name, state in kept]
    return Carried(tuple(entries), tuple(_flax_nn().get_logical_axis_rules()), suspending())


OUTSIDE_PRICING: set[contextvars.ContextVar] = set()
OUTSIDE_LAUNCH: set[contextvars.ContextVar] = set()
"""Outer trace state outside a kernel's price and, for OUTSIDE_LAUNCH, its Rime plan."""


def outside_pricing[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """An outer trace needs this state but a kernel's price does not. Keep the variable
    in the trace key and exclude just this object from the portable selector context."""
    OUTSIDE_PRICING.add(variable)
    return variable


def outside_launch[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """State outside both the portable price and a Rime launch verdict (`composites.verdict_key`)."""
    OUTSIDE_LAUNCH.add(variable)
    return outside_pricing(variable)


TRACED_AMBIENT: list[contextvars.ContextVar] = []
"""The context variables holding a traced value a model's layers read, set within the model's own call (a
loop's later pass's router weights, `dew.nn.moe.passed_with`), in their order of registration
(`traced_ambient`)."""


def traced_ambient[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """`variable`, one holding a traced value a model's layers read, set within the model's own call
    (`ambient_at`) and read through a fact of its types (`read_ambient`), which a trace's key leaves out
    (`read_as_fact`): a trace reading it holds where it holds values of those types, and one reading none of
    it holds under any. A rule that applies a layer again in its reverse, after the context setting it
    closed, carries its value as an operand (`ambient`, never closed over from the forward's trace) and binds
    it there again (`ambient_as`). No kernel's price reads it (`outside_pricing`)."""
    TRACED_AMBIENT.append(variable)
    return read_as_fact(outside_pricing(variable))


@traced_fact
def ambient_types(name: str) -> "tuple[str | Same, ...]":
    """The types of what the traced ambient variable `name` holds here (`traced_ambient`), a fact a trace
    reads where a layer reads the value (`read_ambient`): its tree, and each traced leaf by its type as JAX
    writes it (its dtype, shape and the manual axes it varies over), weak type and sharding, a string a held
    program's record states for a restart to ask again (`dew.nn.kernels.restarts.facts_told`); any other leaf
    (an eager call's, which a trace closes over) by itself (`Same`), read in no bits, a record holding it kept
    for no restart."""
    from jax.core import Tracer

    variable = next(each for each in TRACED_AMBIENT if each.name == name)
    leaves, tree = jax.tree.flatten(variable.get())
    return str(tree), *(_traced_type(leaf) if isinstance(leaf, Tracer) else Same(leaf) for leaf in leaves)


def _traced_type(leaf) -> str:
    """A traced leaf's type, every part a trace reading it reads (`ambient_types`)."""
    held = jax.typeof(leaf)
    return f"{held} weak={held.weak_type} {held.sharding}"


def read_ambient[Value](variable: contextvars.ContextVar[Value]) -> Value:
    """What `variable`, a traced ambient one (`traced_ambient`), holds here, its types read as a fact
    (`ambient_types`): a layer's one read of it, so a trace reading none of it (a span outside a later pass,
    or within one asking nothing of it) holds wherever it is taken."""
    ambient_types(variable.name)
    return variable.get()


@contextlib.contextmanager
def ambient_at[Value](variable: contextvars.ContextVar[Value], value: Value) -> Iterator[None]:
    """Within the block, the traced ambient `variable` holding `value`, the block's own answers of
    `ambient_types` kept from the recordings around it (`answering`): set within a model's own trace (a
    loop's later pass), a program held around the block holds where its caller takes it, never at the types
    the block sets alone."""
    with answering(ambient_types), scoped(variable, value):
        yield


def ambient() -> tuple:
    """What each traced ambient variable holds here (`traced_ambient`), in their order, each read as a fact
    (`read_ambient`): an operand of a rule whose reverse applies its layers again, which binds it there
    (`ambient_as`)."""
    return tuple(read_ambient(variable) for variable in TRACED_AMBIENT)


@contextlib.contextmanager
def ambient_as(values: tuple) -> Iterator[None]:
    """Within the block, each traced ambient variable holding its value of `values` (`ambient`'s), the block's
    own answers of `ambient_types` kept from the recordings around it (`ambient_at`)."""
    with answering(ambient_types):
        tokens = [variable.set(value) for variable, value in zip(TRACED_AMBIENT, values, strict=True)]
        try:
            yield
        finally:
            for variable, token in zip(reversed(TRACED_AMBIENT), reversed(tokens), strict=True):
                variable.reset(token)


UNTRACED: set[contextvars.ContextVar] = set()
"""The context variables of Dew's that no trace's program reads (`untraced`), which the key of a trace kept
outside the compile point leaves out (`dew.nn.kernels.options.trace_context`)."""


def untraced[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """`variable`, a context variable a trace records into or that a compile reads around the programs traces
    make (a lowering's records, its executables handed, kept or compiled together), and no trace reads to
    make its program: registered so the key of a trace kept outside the compile point leaves it out
    (`dew.nn.kernels.options.trace_context`), as JAX's trace context leaves out `RECORDING`."""
    UNTRACED.add(variable)
    return variable


UNHELD: list[contextvars.ContextVar] = []
"""The contexts within which no marked span is held or taken from the held ones (`unheld_while`,
`dew.nn.derivatives._span_key`)."""


def unheld_while[Variable: contextvars.ContextVar](variable: Variable) -> Variable:
    """`variable`, a context a trace reads that no trace's key states (`untraced`), registered so that no
    marked span traced while it holds a value is held or taken from the held spans (`UNHELD`): a span held
    there would carry what the context made it trace into every later trace of the same key, the context set
    or not, a span enclosing one that reads it among them, whose key states only its own kind
    (`dew.nn.in_backward`'s plan and gates, row 12980's review). A context a trace collects into is held
    apart instead (`collecting`: a Rime planner's verdicts, `dew._rime.composites.common.planned`)."""
    UNHELD.append(untraced(variable))
    return variable


_EXECUTABLE_ONLY: contextvars.ContextVar[int] = untraced(
    contextvars.ContextVar("executable_only", default=0))


def in_executable_only() -> bool:
    """Whether the current context is inside an `executable_only` block forbidding new JAX traces."""
    return _EXECUTABLE_ONLY.get() > 0


def enter_executable_only() -> contextlib.AbstractContextManager[None]:
    """Increment `executable_only` nesting depth with scoped ContextVar token restoration."""
    return scoped(_EXECUTABLE_ONLY, _EXECUTABLE_ONLY.get() + 1)


class Same:
    """A value that hashes by no value of its own, held by itself: equal to its own holder alone, and kept
    alive while a key holds it, so no other value takes its identity. The one such holder of a trace's keys
    (`dew._facts.stated`, which `dew.nn.kernels.options.trace_context` reads each value by)
    and of a cache keyed by an object's identity."""

    __slots__ = ("value",)

    def __init__(self, value) -> None:
        self.value = value

    def __hash__(self) -> int:
        return id(self.value)

    def __eq__(self, other) -> bool:
        return isinstance(other, Same) and other.value is self.value


def holding[Value](cache: collections.OrderedDict[Hashable, Held[Value]], key: Hashable,
                   made: Callable[[], Value], held: int) -> Value:
    """`cache`'s value at `key`, made (`made()`) within a recording of the facts it reads (`recording`) where
    it holds none, or where a fact its making read answers otherwise now (`still`), and held with them; those
    facts read again wherever it is taken (`replay`), so a recording around its reader holds them as one
    around its making did. Made outside the lock every held value shares (`_HOLDING`: compiles trace on
    several threads, and a value made may hold another), the least recently read dropped past `held`, each
    cache's own bound. Two threads missing one key at once each make it, the later kept: a held value is a
    function of its key and its facts, so either is the same. The one owner of what a process decides and
    derives once and the facts it read (rows 7167, 12296: a held value its facts did not hold kept a choice
    an enclosing trace's key alone answered): a marked
    span (`dew.nn.derivatives`), a launch's derived config and its decision (`templates.base`,
    `projections`), a module's counted work (`dew.nn.flops`) and a keyed objective's traced work
    (`objectives.base.traced_update_flops`). A value whose facts answer otherwise here is kept beside the one
    made under these answers, at `key` beside them (`answered`): a value read under each of a few answers in
    turn (a span within a tied layer and outside one, a loop's walk and its prelude) is made once for each,
    never again at every turn."""
    with interrupts_held(), _HOLDING:
        found = cache.get(key)
        if found is not None:
            cache.move_to_end(key)
    if found is not None:
        # Each fact asked once: avoid building frozensets on the common hit path.
        if (now := still_or_answered(found[1])) is None:
            replay(found[1])
            return found[0]
        key = key, now
        with interrupts_held(), _HOLDING:
            found = cache.get(key)
            if found is not None:
                cache.move_to_end(key)
        if found is not None and still(found[1]):
            replay(found[1])
            return found[0]
    with recording() as reads:
        value = made()
    frozen = copied(reads)
    with interrupts_held(), _HOLDING:
        cache[key] = (value, frozen)
        cache.move_to_end(key)
        if len(cache) > held:
            cache.popitem(last=False)
    return value


def qwix_module(name: str = "qwix._src.interception") -> ModuleType | None:
    """Qwix's module `name` (its interception by default: the providers this thread is within and the
    suspension of their dispatch) where some code imported Qwix, None where none did or its import is held
    off (None in `sys.modules`), which no provider is entered without. Taken through the import system once
    Qwix's package is whole (`importlib.import_module` of the package first, which waits on its own lock for
    an import another thread has begun, holding no other, so no submodule is asked for while the package is
    half made and no import waits on this one), so no reader meets a module half made (row 21482: a plain
    trace read Qwix's token while another thread's first `import qwix` was binding it). The one reader of
    Qwix's presence: its token (`dew.nn.qwix_rules.interception_token`), the suspension of its dispatch
    (`unintercepted`), whether a provider is on (`dew.nn.dense.providing`) and its stored arrays' type
    (`dew.quantization`)."""
    if sys.modules.get("qwix") is None:
        return None
    package = importlib.import_module("qwix")
    return package if name == "qwix" else importlib.import_module(name)


def unintercepted[**Arguments, Result](function: Callable[Arguments, Result]) -> Callable[Arguments, Result]:
    """`function` run with a quantization provider's interception off, where Qwix is loaded (its
    `disable_interceptions`, qwix/_src/interception.py): a trace of Dew's own, a quantized attention's
    forward and backward, whose products are no model's for a rule to quantize. The rules Qwix answers at
    its call are held within it (`QWIX_RULES`, `dew.nn.qwix_rules.held_rules`) while its providers stand
    (`QWIX_AROUND`), Qwix's dispatch suspended for those providers (`QWIX_SUSPENDED`): the quantized
    operation it realizes reads its call's rules, and so does a declared call within it, whenever JAX traces
    that call's rule, while a provider entered within (a separately quantized model's, called there)
    intercepts its own products (`suspending`). `function` itself where no provider can intercept."""
    interception = qwix_module()
    if interception is None:
        return function
    disabled = interception.disable_interceptions(function)

    @functools.wraps(function)
    def held(*args: Arguments.args, **kwargs: Arguments.kwargs) -> Result:
        from dew.nn.qwix_rules import held_rules, interception_token

        token = interception_token()
        with QWIX_RULES(held_rules()), QWIX_AROUND(token), QWIX_SUSPENDED(token or ()):
            return disabled(*args, **kwargs)

    return held


def suspending() -> bool:
    """Whether Qwix's dispatch is suspended where a trace stands (`unintercepted`): the providers this thread
    is within those whose dispatch was suspended (`QWIX_SUSPENDED`), none entered or left since; a provider
    entered within (a separately quantized model's, called in a declared backward) intercepts its own
    products, its token another (row 21483)."""
    from dew.nn.qwix_rules import interception_token

    held = QWIX_SUSPENDED.value
    return held is not None and held == (interception_token() or ())


def as_carried[**Arguments, Result](function: Callable[Arguments, Result], *,
                                     suspended: bool = False) -> Callable[Arguments, Result]:
    """`function` as the states it runs in stood (`Carried.restored`): with Qwix's dispatch suspended
    (`unintercepted`) where it stands suspended (`suspending`), a rule JAX traces past a call made so (a
    rule entered as its call stood, `entered_rule`), whose products are no model's for a rule to quantize,
    as the call's own were not; or wherever it runs, `suspended` (a declared derivative's backward,
    `dew.nn.derivatives._InContext`)."""
    return unintercepted(function) if suspended or suspending() else function


@contextlib.contextmanager
def entered_rule(carried: Carried) -> Iterator[None]:
    """A rule JAX traces past its call, in the context the call stood in (`carried`, `Carried.restored`): a
    declared derivative's (`dew.nn.derivatives._InContext`) and a linear map's expansion, transposition and
    tangent (`dew.nn.kernels.generation.linear_map`), alike. The rules its call held (`QWIX_RULES`) answer, at
    the call's module, while the providers this thread is within as it begins stand (`QWIX_AROUND`, rows
    20894, 21484), and their dispatch is suspended where the call's was (`Carried.suspended`;
    `QWIX_SUSPENDED`), a provider entered within the rule intercepting its own (row 21483). Neither token is
    carried itself: the providers it names are this process's, which a linear map's key holds none of
    (`Carried.traced`)."""
    from dew.nn.qwix_rules import interception_token

    token = interception_token()
    with carried.restored(), QWIX_AROUND(token), QWIX_SUSPENDED((token or ()) if carried.suspended else None):
        yield


INTERCEPTED = _context(default_value=False)
"""Whether Dew installed a layer interceptor in this trace: adapters, input QDQ and Qwix retain
their individual projection calls. This is independent of Qwix's arithmetic trace key above."""

INPUT_ROWS = _context(default_value=None)
"""The format of FP8 rows the Linear being called rounds its input to in its product
(`dew.nn.coded_rows.rows_dot_general`), None for none (`dew.quantization.InputQuantization`)."""


def _lowering_states() -> None:
    """JAX's own states a kernel's lowering defines, made here beside Dew's contexts: Pallas's fuser's
    (`jax.experimental.pallas.fuser`, its `pallas_fuser_disable_nested_fuse`, a trace context's), which
    Pallas imports at a launch's first lowering (its einshape, its Mosaic lowering). Made then, mid-run, it
    grows every trace context after it: a kernel's name and price read before it differ from those read
    after it (a certified launch's, a worker's lowering of its parent's), and a span held before it is traced
    again (row 6133's miss, which tokamax's import at `import dew` covered until tokamax left)."""
    importlib.import_module("jax.experimental.pallas.fuser")


_lowering_states()

TUNING_READS = _context(default_value=None, priced=False)
"""Whether traces read stored tuning picks (`tuning.reading`), keyed in JAX's trace context so a tuned
trace never aliases an earlier untuned trace of the same `jax.jit` callable without renumbering earlier
`STATE_LABELS` entries (row 18968)."""

OFFLOADED = _context((), priced=False)
"""The names a block's remat rung offloads to pinned host memory (`dew.nn.residuals.recomputing`), keyed on
as `RECOMPUTED` and `RETAINED` are; registered after `TUNING_READS` so existing context labels never
shift."""


@dataclasses.dataclass(frozen=True, eq=False, init=False)
class Bound:
    """A table a block binds (`dew.nn.sharding.boxed`), its `table`, compared, hashed, stated and keyed by
    the digest of its items' statement alone, taken once a binding: JAX's caches, a trace's key and a rule's
    carried context holding it state the digest, never the table. One binding a digest while any holds it
    (`_BINDINGS`, but where two threads bind one table at once), so the contexts JAX compares at every
    equation of a trace (each layer's block binding its table again) hold the same binding, told equal by its
    identity. Pickled as its digest beside its table, restored with that digest (`restored`); a lowering
    worker's launches ship it once a binding the worker holds (`dew.nn.kernels.lowering_workers._Binding`)."""

    digest: str

    def __new__(cls, table: Mapping) -> "Bound":
        held = MappingProxyType(dict(table))
        statement = repr(stated(tuple(sorted(held.items(), key=repr)))).encode()
        return cls._held(hashlib.sha256(statement).hexdigest(), held)

    @property
    def table(self) -> Mapping:
        """The table bound, no field of the binding's: read, never stated or keyed."""
        return self.__dict__["held"]

    def __eq__(self, other) -> bool:
        return isinstance(other, Bound) and other.digest == self.digest

    def __hash__(self) -> int:
        return hash(self.digest)

    def __reduce__(self):
        return Bound.restored, (self.digest, dict(self.table))

    @classmethod
    def restored(cls, digest: str, table: dict) -> "Bound":
        """The binding of `table` whose digest its binder took (`digest`), not taken again."""
        return cls._held(digest, MappingProxyType(table))

    @classmethod
    def _held(cls, digest: str, table: Mapping) -> "Bound":
        """The binding of `digest`, made of `table` where none is held (`_BINDINGS`). Two threads binding one
        table at once may each make one: equal by their digest as any two bindings are, a comparison of the
        two JAX's contexts then make by `__eq__`, never a wrong one."""
        if (bound := _BINDINGS.get(digest)) is None:
            bound = object.__new__(cls)
            object.__setattr__(bound, "digest", digest)
            object.__setattr__(bound, "held", table)
            _BINDINGS[digest] = bound
        return bound


_BINDINGS: weakref.WeakValueDictionary[str, Bound] = weakref.WeakValueDictionary()
"""Each binding held (`Bound`) by its digest, let go with the last holder."""


BOXED = _fact_context(Bound({}))
"""The axes a run's modules box their parameters in (`dew.nn.sharding.boxed`), read as a fact
(`FactContext`): a parameter's entry through its own (`dew.nn.sharding.boxed_at`), the table whole by
its digest where a rule's call carries it (`captured`); registered after `OFFLOADED` so existing labels
never shift."""

DISPATCHED = _fact_context(Bound({}), priced=False)
"""The dispatch each expert bank's mixture states (`dew.nn.sharding.boxed`), read as `BOXED` is, a
bank's entry through its own fact (`dew.nn.sharding.dispatched_at`); no part of a price's or a kernel's
name (`priced`)."""

STAGE_SITES = _context(())
"""The stage-local sites a run holds its stacked layers by (`dew.nn.sharding.held_by_stage`), which its rules
read a stacked leaf as the stored layers of (`dew.nn.sharding.stacked_layers`): carried with the tables to a
rule JAX traces past the block (`captured`: a declared derivative's reverse), so the reverse reads a stage's
stacked leaf as its call did; registered after `DISPATCHED` so existing labels never shift."""

WORKSPACE = _fact_context(None, priced=False, admitted=True)
"""The bytes one device holds for a program's temporaries as its caller admits it: a server's steps' room,
what its devices hold as stated beside its weights and state (`dew.inference.serving_room.steps_room`,
agreed among its processes), the same at every start, since a JAX trace cache keys on it (a user context:
a value that changes with each start's live spare traced a restarted server's steps again); None
where a call runs on its own, which sizes its scratch by its device's memory beside its own operands
(`dew.nn.qsa`'s ranking passes). Read through the decisions its readers make of it
(`dew.nn.qsa._passes_held`), so a program reading none of it holds under every value; an execution's
admission (`ADMITTED_STATES`), which no rule JAX traces later carries; registered after `STAGE_SITES` so
existing labels never shift."""

QWIX_RULES = _context(None, priced=False, scoping=True)
"""Qwix's rules as a declared derivative's call held them (`dew.nn.qwix_rules.held_rules`: its providers'
handlers captured, answering at any module): carried with the call to a rule JAX traces past it
(`captured`: its reverse, once Qwix's interception ended with the call), so the reverse reads the rules its
call was under, at the modules it runs, through their facts (`qwix_rule`), never a launch's price or name,
which a refusal or a tuning names it by; read only as the scope those facts answer within
(`dew.nn.qwix_rules._scope`, `SCOPE_STATES`), so a span reading no rule is held alike within and outside a
call's held rules; registered after `WORKSPACE` so existing labels never shift."""

QWIX_AROUND = _context(None, priced=False, portable=False, scoping=True)
"""The providers of Qwix's a declared derivative's rule began within (`dew.nn.qwix_rules.interception_token`):
its held rules (`QWIX_RULES`) answer while this thread's still are these, a provider entered or left within
the rule its own; its providers' activations this process's alone (neither priced nor portable), read only
as the scope Qwix's facts answer within (`SCOPE_STATES`); registered after `QWIX_RULES` so existing labels
never shift."""

QWIX_SUSPENDED = _context(None, priced=False, portable=False)
"""The providers of Qwix's whose dispatch a trace suspended (`unintercepted`: their
`dew.nn.qwix_rules.interception_token`, `()` for none), None where it suspended none: its dispatch stays
suspended while this thread's providers are those (`suspending`), a provider entered within intercepting its
own; a rule JAX traces past a call takes whether the call stood suspended (`entered_rule`), its providers
this process's alone (neither priced nor portable); registered after `QWIX_AROUND` so existing labels never
shift."""

RECORDING = (KERNEL_SEEN, KERNEL_ROUTES)
"""The contexts a trace records into (`KERNEL_SEEN`, `KERNEL_ROUTES`): JAX
keys its trace caches on their values' identities so a cached trace records again, and the program is the
same under any of them, as the persistent cache's key reads none."""


def keeps_picks() -> bool:
    """Whether this process reads and stores GPU picks, XLA's and the
    kernels' alike: not under `--xla_gpu_deterministic_ops`, whose kernels
    must stay the same between a run and its resumption while other runs
    measure into the cache. There XLA takes the first configuration that
    compiles (`enable_compilation_cache`) and Dew's kernels their heuristic
    ones (`dew.nn.kernels.tuning`), the same in every process."""
    return not deterministic_ops_requested()


def measures_picks() -> bool:
    """Whether this process may measure GPU picks and store them, XLA's and
    the kernels' alike: where it keeps picks at all (`keeps_picks`), and
    not beside other work on its GPU, where `gpu-run -n 0.5` asks XLA to
    read its picks and write none (AUTOTUNE_CACHE_MODE_READ), since a
    measurement there is unfair."""
    mode = xla_flag('xla_gpu_experimental_autotune_cache_mode')
    return keeps_picks() and mode != 'AUTOTUNE_CACHE_MODE_READ'


def agree_cache_reads() -> None:
    """Have a pool's processes agree, program by program, whether every one reads it from the persistent
    cache (`jax_agree_cache_reads_between_hosts`), whoever named the cache, unless the user set it: one that
    read a program while a peer compiled it, its autotuning spread over the hosts and waiting on every
    process, left the peer's compile and its own step waiting on each other with every GPU idle (row 16011),
    a cache named in the environment as one Dew names (row 16171). A process alone compiles with no vote."""
    if _asked('jax_agree_cache_reads_between_hosts') is None:
        _set('jax_agree_cache_reads_between_hosts', value=True)


def persist_compilations() -> None:
    """Point XLA at the on-disk executable cache, unless a directory is set or JAX's cache is
    turned off; a directory set keeps the kernels' lowerings beside its programs too
    (`keep_lowerings`).

    A run compiles its step for seconds to minutes, a loaded task the first time its shapes are
    seen (a minute for a text-to-image sample on an A100), and every restart compiles them again
    without it. A process Dew readies for training turns it on (`dew.training.runtime.
    ready_process`, from `prepare_process` or the first `fit`), and a task where it is loaded,
    `dew.pipeline` or a saved run's record (`dew.inference.tasks.SavedRun.pinned`). JAX's own switch,
    JAX_ENABLE_COMPILATION_CACHE=false (`jax_enable_compilation_cache`), turns it off. JAX writes
    entries from process 0 alone, so a pool takes the directory only where every process reads it
    as one, and only where every process can write it (`_implicit_refused`, said once where it cannot,
    the run going on uncached): caches apart would find a step on one process and compile it on
    another, which waits for ever for its peers. Each process keys a step by its own topology, so a
    CPU pool's other processes, whose topologies are their own devices, compile what process 0
    loads (docs/guides/multi-node.md). Reading the settings is what makes it idempotent and what
    leaves a trainer's own directory, or a caller's, alone.

    JAX settles whether a process uses the cache at its first compile: one that compiled with the
    cache turned off keeps it off, and one that compiled before any directory was set takes this
    one. XLA reads the autotuner's flags (`enable_compilation_cache`) as the backend opens, so a
    process whose backend is open keeps its executables here and measures its picks again.
    """
    from dew._coordination import pool_size

    # One decision per pool. The decision itself can change the local settings on only some ranks.
    # Keying the round by those settings made just those ranks repeat it on entry to fit.
    with interrupts_held(), _CACHE_SETUP:
        local = _cache_settings()
        directory, enabled, named = local
        # The rank's own probe alone lets interrupts in, its outcome the pool's round (`_implicit_refused`).
        refused = _implicit_refused(local if pool_size() == 1 else None)
        if refused is _MIXED:
            # A cache set up before joining may already have enabled JAX's vote, even for a missing key.
            _set('jax_enable_compilation_cache', value=False)
            _set('jax_agree_cache_reads_between_hosts', value=False)
            return
    if not enabled:
        return
    if named:
        # A directory the user or a launcher named (JAX_COMPILATION_CACHE_DIR) is theirs, and the
        # kernels' lowerings follow it (`_sidecars`): left off, every program and process lowered every
        # Mosaic kernel again, 35 to 50 s a program on a 4B decoder's step (FS-TRACE-REAL).
        keep_lowerings()
        agree_cache_reads()
        _keep_every_program()
        return
    if not refused:
        enable_compilation_cache(directory)


_MIXED = "mixed"
"""`_implicit_refused`'s word for a pool whose processes' own cache settings differ, every one of which then
reads no cache (`persist_compilations`)."""


def _cache_settings() -> tuple[str, bool, str | None]:
    return (default_compilation_cache_dir(), jax.config.jax_enable_compilation_cache,
            jax.config.jax_compilation_cache_dir or None)


def _settings_said(word: JSON) -> tuple[bool, str | None, str | None]:
    """A process's cache settings as its word in the pool's round holds them (`_implicit_refused`)."""
    match word:
        case [bool(enabled), str() | None as named, str() | None as unwritable]:
            return enabled, named, unwritable
    raise ValueError(f"a process's compilation cache settings came as {word!r}")


@functools.cache
def _implicit_refused(local: tuple[str, bool, str | None] | None) -> bool | str:
    """A lone process checks its local settings once. A pool (`local=None`) decides once at
    startup, independently of any check before joining. All ranks participate, including those with an
    explicit directory or caching off. A mixed policy (`_MIXED`) would let only some ranks vote on a read.
    The default directory must be writable by all ranks and shared between them."""
    from dew._coordination import agreed_values, seen_by_every_process

    # A process alone probes for itself, its backend unopened: XLA reads the flags `enable_compilation_cache`
    # sets as the backend opens, which a pool's round (`jax.process_count`) would open first.
    alone = local is not None
    directory, enabled, named = local or _cache_settings()

    def probe() -> tuple[bool, str | None, str | None]:
        # The rank's own work, interrupts let in: one landing here is the pool's failure of the round
        # (`agreed_values`), never a rank leaving its peers at the round's barriers.
        return interrupts_let(lambda: (enabled, named,
                                       None if named or not enabled else _unwritable(directory)))

    def said(own: tuple[bool, str | None, str | None]) -> JSON:
        return [own[0], own[1], own[2]]

    statements = [probe()] if alone else [
        _settings_said(word) for word in agreed_values("compilation cache settings", probe, said)[1]]
    if len({(each[0], each[1] is not None) for each in statements}) > 1:
        if enabled:
            _log.warning("compiling with no persistent cache, so a restart compiles again: the processes' "
                         "caches differ (%s), which would hold a step on some and compile it on others; "
                         "name a directory on every process or on none (JAX_COMPILATION_CACHE_DIR, "
                         "--trainer.compilation-cache-dir)", [each[:2] for each in statements])
        return _MIXED
    if any(each[:2] != (True, None) for each in statements):
        return True
    failed = next(((rank, each[2]) for rank, each in enumerate(statements) if each[2] is not None), None)
    if failed is not None:
        rank, reason = failed
        refused = f"is not writable{'' if alone else f' on process {rank}'} ({reason})"
    elif not alone and not all(seen_by_every_process(directory)):
        refused = "is each process's own, which would compile a step on some and wait on others"
    else:
        return False
    _log.warning("compiling with no persistent cache, so a restart compiles again: the cache at %s %s; "
                 "name a directory every process writes (JAX_COMPILATION_CACHE_DIR, "
                 "--trainer.compilation-cache-dir)", directory, refused)
    return True


def picks_place(local: str) -> str | None:
    """Where this process keeps its GPU picks beside the sidecars at `local`, the one decision
    `enable_compilation_cache` applies and `_unwritable` probes: None where the caller named their place,
    JAX's own kernel caches (`jax_persistent_cache_enable_xla_caches` asked other than none; Dew's own 'none'
    is no caller's, `_asked`) or XLA's directory (`xla_gpu_per_fusion_autotune_cache_dir`), which Dew leaves
    as named; '' where it keeps none (`keeps_picks`), which XLA's flag states; else `autotune_dir`."""
    if (_asked('jax_persistent_cache_enable_xla_caches') not in (None, 'none')
            or xla_flag('xla_gpu_per_fusion_autotune_cache_dir') is not None):
        return None
    return autotune_dir(local) if keeps_picks() else ''


def _unwritable(directory: str) -> str | None:
    """Why this process cannot keep a file in the cache at `directory` and the GPU picks beside it where it
    opens them (`picks_place`), each made where absent, None where it can: a file written in each and
    removed. A picks directory it would not open refuses nothing (row 15502: an unwritable one beside a
    cache whose picks XLA's flags placed elsewhere turned the executable cache off)."""
    kept = (directory, *((picks,) if (picks := picks_place(directory)) else ()))
    try:
        for each in kept:
            os.makedirs(each, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=each, prefix=".dew-writable-"):
                pass
    except OSError as refused:
        return f"{type(refused).__name__}: {refused}"
    return None


def hub_storage(repo: str, *, repo_type: str = "model") -> Path:
    """The Hub cache's folder of `repo`, as huggingface_hub lays it out: its refs and snapshots."""
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name

    return Path(constants.HF_HUB_CACHE) / repo_folder_name(repo_id=repo, repo_type=repo_type)


def hub_ref(repo: str, revision: str | None, *, repo_type: str = "model") -> Path:
    """The Hub cache's ref file of `revision` of `repo` (its default branch's where None), the commit
    huggingface_hub, or `hub_commit`, last wrote for it."""
    from huggingface_hub import constants

    return hub_storage(repo, repo_type=repo_type) / "refs" / (revision or constants.DEFAULT_REVISION)


def hub_commit(repo: str, revision: str | None, *, repo_type: str = "model") -> HubAnswer[str]:
    """The commit `revision` of the Hub's `repo` names now, its default branch's where None, as a run
    records it. Online the Hub's answer (`hub_answer`), written to the Hub cache's ref of the revision as
    huggingface_hub writes it on a download, so another process sharing the cache resolves it alike.
    Offline, both `recorded`: a dataset's the answer recorded online, which every other record of its
    commit is keyed by (its listing and shard facts), else the cache's ref (`hub_ref`); a model's the
    cache's ref over a recorded answer, since its files offline are the cache's snapshot of the ref,
    whichever tool moved it."""
    from huggingface_hub import HfApi, constants
    from huggingface_hub.errors import OfflineModeIsEnabled

    branch = revision or constants.DEFAULT_REVISION
    # The keys earlier runs recorded: a model's default branch as main, a dataset's as HEAD.
    question = (("commit", repo, branch) if repo_type == "model"
                else (f"{repo_type} commit", repo, revision or "HEAD"))

    def ask() -> str:
        listed = HfApi().model_info if repo_type == "model" else HfApi().dataset_info
        listing = listed(repo, revision=revision)
        if listing.sha is None:
            raise ValueError(f"HF {repo!r} did not resolve {branch} to a commit")
        return listing.sha

    ref = hub_ref(repo, revision, repo_type=repo_type)
    try:
        answer = hub_answer(question, ask)
    except OfflineModeIsEnabled:
        if not ref.is_file():
            raise
        return HubAnswer(ref.read_text().strip(), recorded=True)
    if answer.recorded and repo_type == "model" and ref.is_file():
        return HubAnswer(ref.read_text().strip(), recorded=True)
    if not answer.recorded and branch != answer.value and (
            not ref.is_file() or ref.read_text().strip() != answer.value):
        ref.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(ref, answer.value)
    return answer
