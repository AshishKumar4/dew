"""Certification verdicts shared by processes using the same JAX installation and target."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import jax

from dew import _builds, _cache, _records
from dew._code import provenance_code
from dew._files import Publisher, is_uri, publisher, written_once
from dew._records import JSON

from . import value_json

if TYPE_CHECKING:
    from dew.nn.kernels import assembled

_log = logging.getLogger(__name__)


_RECORDS: dict[tuple[str, str, str], _records.JSON] = {}
"""Immutable records by directory, kind and key. A miss is never cached."""
_LOADING = threading.Lock()

ACCEPTED, REFUSED = "accepted", "refused"
_VERDICT = ("certified", "verdict")


_KEPT_IN: contextvars.ContextVar[str | None] = _cache.untraced(
    contextvars.ContextVar("verdicts_kept_in", default=None))


def verdicts_kept_in(directory: str) -> contextlib.AbstractContextManager[None]:
    """Redirect this block's certification records without moving JAX's own cache."""
    return _records.scoped(_KEPT_IN, directory)


def _contents(path: str) -> bytes | None:
    """The bytes at `path`, read whole, None where none are: a file's, written once, or a bucket's object
    (`dew._files.is_uri`, the cache's records there, `dew._cache.records_root`) as one version of it."""
    if is_uri(path):
        with _bucket_failures(path):
            held = _publisher(path).versioned(path)
        return None if held is None else held[0]
    with contextlib.suppress(FileNotFoundError), open(path, "rb") as file:
        return file.read()
    return None


def _published(path: str, payload: bytes) -> bool:
    """`payload` written as the bucket's object at `path` where its store holds none
    (`dew._files.Publisher.published`: GCS's if-generation-match, S3's If-None-Match); whether it was."""
    with _bucket_failures(path):
        return _publisher(path).published(path, payload, None)


def _publisher(path: str) -> Publisher:
    """The data layer's store (`dew._files.publisher`); a bucket's records with none are a store this process
    cannot read or write (`dew._cache.records_root` keeps them on the host where it registers none)."""
    if (store := publisher()) is None:
        raise OSError(f"no store reads the bucket at {path}: the data layer is not imported")
    return store


@contextlib.contextmanager
def _bucket_failures(path: str) -> Iterator[None]:
    """A bucket's store's failure, past its transport's own retries, raised as an OSError, the failure each
    reader and writer of the records takes as a store it cannot read or write, as JAX takes any of its cache's
    (`jax._src.compiler`): gcsfs's refused request (a 503 on its last retry), google-auth's, aiohttp's and
    botocore's are none, and would end the compile that asked."""
    try:
        yield
    except OSError:
        raise
    except Exception as failed:
        raise OSError(f"the store at {path} failed: {failed!r}") from failed


def _records_dir(target: str) -> str:
    """Keep certifications per JAX stack and target. Each record is written once, avoiding lock contention and
    stale file handles on shared filesystems."""
    if (kept := _KEPT_IN.get()) is not None:
        return os.path.join(kept, f"certified {target}")
    name = target.lower().replace(" ", "_").replace("/", "_")
    return os.path.join(_cache.records_root(), "certified", f"jax-{jax.__version__}", name)


def _record_path(directory: str, kind: str, key: str) -> str:
    """The record of `kind` for `key` in `directory` (`_records_dir`), by the key's digest."""
    return os.path.join(directory, kind, f"{hashlib.sha256(key.encode()).hexdigest()}.json")


def _read_record(directory: str, kind: str, key: str, key_field: str, value_field: str) -> _records.JSON:
    """The payload the record of `kind` for `key` holds, None where none is written (a record is never
    removed, so one there is read); value_json.Unreadable where the record is not one of `key`'s."""
    held = _contents(_record_path(directory, kind, key))
    if held is None:
        return None
    try:
        entry = json.loads(held)
    except ValueError as error:
        raise value_json.Unreadable(f"the {kind} record of {key!r} is not JSON: {error}") from error
    if not isinstance(entry, dict) or entry.get(key_field) != key or value_field not in entry:
        raise value_json.Unreadable(f"the {kind} record of {key!r} is another key's")
    return entry[value_field]


def _write_record(directory: str, kind: str, key: str, key_field: str, value_field: str,
                  payload: _records.JSON) -> None:
    """`payload` written as the record of `kind` for `key`, where none is: a record is written once, the first
    writer's kept (`dew._files.written_once`; a bucket's store makes its object only where none is,
    `_published`), none replaced."""
    path, record = _record_path(directory, kind, key), json.dumps({key_field: key, value_field: payload})
    if is_uri(path):
        _published(path, record.encode())
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    written_once(path, record)


def _stored_record(directory: str, kind: str, key: str) -> JSON:
    """Only immutable hits are shared. Check for a new refusal even after an acceptance."""
    address = directory, kind, key
    with _LOADING:
        if address in _RECORDS:
            return _RECORDS[address]
    found = _read_record(*address, *_VERDICT)
    if found is None:
        return None
    with _LOADING:
        return _RECORDS.setdefault(address, found)


type Verdict = tuple[assembled.Binary, ...]
"""Every executable entry, including multiple entries compiled from the same kernel."""


def _rebuilt[T](read: Callable[[], T], what: str, target: str) -> T | None:
    """Read a stored decision. An unreadable record leaves this checkout to decide it afresh."""
    try:
        return read()
    except (OSError, value_json.Unreadable, RecursionError) as unread:
        _log.warning("a %s stored for %s is not this checkout's, so it is decided again: %s", what, target,
                     str(unread))
        return None


def _verdict(target: str, key: str, measured: Verdict | None = None) -> Verdict | None:
    """Publish once per outcome. A program refusal overrides even a cached standalone acceptance."""
    def decide() -> Verdict | None:
        directory = _records_dir(target)
        outcome, payload = None, None
        if measured is not None:
            outcome = REFUSED if any(binary.refused for binary in measured) else ACCEPTED
            payload = value_json.encoded(measured)
            _write_record(directory, outcome, key, *_VERDICT, payload)
        for kind in (REFUSED, ACCEPTED):
            if (raw := _stored_record(directory, kind, key)) is None:
                continue
            if kind == outcome and raw == payload:
                return measured
            from dew.nn.kernels import assembled

            kernels = value_json.decoded(raw)
            if not isinstance(kernels, tuple) or not all(isinstance(b, assembled.Binary) for b in kernels):
                raise value_json.Unreadable("a certification must identify the binaries it judged")
            if any(binary.refused for binary in kernels) != (kind == REFUSED):
                raise value_json.Unreadable(f"the kernels do not support the {kind} verdict")
            return kernels
        return None

    return _rebuilt(decide, "certification verdict", target)


def stored_verdict(target: str, key: str) -> Verdict | None:
    """Read the prevailing verdict, checking refusals first."""
    return _verdict(target, key)


def store_verdict(target: str, key: str, verdict: Verdict) -> Verdict:
    """Keep this compiler's evidence if the store cannot supply the winning verdict."""
    held = _verdict(target, key, verdict)
    return verdict if held is None else held


CERTIFICATION = ("dew.nn.kernels.report", "dew.nn.kernels.assembled")
"""The code a certification runs: a launch's kernels compiled alone and judged (`report`), their binaries
read (`assembled`)."""


def record_code(root: str, provenance: frozenset[str] | None) -> list[str]:
    """Key a held lowering by the code that makes it, independent of certification."""
    return provenance_code(root, provenance, apart=CERTIFICATION)


def sealed_key(stated: Callable[[], tuple | None]) -> str | None:
    """Key a stored decision by its provenance, the compiler installation and lowering
    environment. An unsealed installation shares no decisions across processes."""
    installed = _builds.installation()
    if installed is None or (state := stated()) is None:
        return None
    head, *fields = state
    keyed = [head, installed, *fields, _keyed_environment()]
    return _records.digest(keyed)


_KEYED_VARIABLES = re.compile(r"^(JAX|XLA|MOSAIC|NVSHMEM|CUDA|TRITON)")
"""The environment variables naming a backend or a compiler, which a kernel's lowering and compile may
read."""


_UNREAD_VARIABLES = re.compile(
    # Where a process keeps its compiled programs and how its client allocates device memory and pinned host
    # memory, each a process's own (a test runner's share of one GPU, its job's cache directory; what Dew
    # writes as it prepares a training process, `dew._devices.preallocate_gpu_pool`).
    r"^(XLA_PYTHON_CLIENT_|XLA_CLIENT_MEM_FRACTION$|XLA_PJRT_GPU_HOST_MEMORY_"
    r"|JAX_COMPILATION_CACHE_|JAX_PERSISTENT_CACHE_"
    # A profiler's injection libraries (Nsight Systems', CUPTI's), which observe a run.
    r"|CUDA_INJECTION64_PATH$|NVTX_INJECTION64_PATH$"
    # Which devices a process sees: a compile-only target is lowered for alike on a host with none.
    r"|JAX_PLATFORMS$|JAX_PLATFORM_NAME$|CUDA_VISIBLE_DEVICES$|CUDA_DEVICE_ORDER$"
    # Process-local stall notification socket inherited from `dew launch`, never part of compilation.
    r"|XLA_RENDEZVOUS_STALL_FD$"
    # Where and what JAX and Mosaic GPU dump of a compile, which change none of it.
    r"|JAX_DUMP_IR_|MOSAIC_GPU_DUMP)")
"""Of `_KEYED_VARIABLES`, those that change no kernel's lowering or compile."""


_UNREAD_XLA_FLAGS = re.compile(
    r"--xla_gpu_per_fusion_autotune_cache_dir=\S*|--xla_gpu_kernel_cache_file=\S*|--xla_dump_\S*")
"""Of XLA's flags, its cache files, each its job's own, and its dumps: every other one a compile may read."""


def _keyed_environment() -> dict[str, str]:
    """The environment a stored decision is keyed by (`_sealed_key`): each variable naming a backend or a
    compiler (`_KEYED_VARIABLES`) but those no lowering or compile reads (`_UNREAD_VARIABLES`), XLA's flags
    but its cache files and dumps (`_UNREAD_XLA_FLAGS`), so processes alike in all a compile reads share a
    stored decision whatever their jobs' directories, GPU shares and dumps."""
    keyed = {}
    for name, value in os.environ.items():
        if not _KEYED_VARIABLES.match(name) or _UNREAD_VARIABLES.match(name):
            continue
        if name == "XLA_FLAGS" and not (value := " ".join(_UNREAD_XLA_FLAGS.sub("", value).split())):
            continue
        keyed[name] = value
    return keyed
