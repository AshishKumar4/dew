"""Certification verdicts shared by processes using the same JAX installation and target."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import os
import re
from collections.abc import Callable
from typing import TYPE_CHECKING

import jax

from dew import _builds, _cache, _records
from dew._code import provenance_code
from dew._files import is_uri, written_once
from dew._records import JSON

from . import tuning

if TYPE_CHECKING:
    from .templates import assembled

_log = logging.getLogger(__name__)


_RECORDS: dict[tuple[str, str, str], _records.JSON] = {}
"""Immutable records by directory, kind and key. A miss is never cached."""

ACCEPTED, REFUSED = "accepted", "refused"
_VERDICT = ("certified", "verdict")


_KEPT_IN: contextvars.ContextVar[str | None] = _cache.untraced(
    contextvars.ContextVar("verdicts_kept_in", default=None))


def verdicts_kept_in(directory: str) -> contextlib.AbstractContextManager[None]:
    """Redirect this block's certification records without moving JAX's own cache."""
    return _records.scoped(_KEPT_IN, directory)


def _records_dir(target: str) -> str:
    """Keep certifications per JAX stack and target. Unlike GPU timings, they
    apply under deterministic ops too. Each record is written once, avoiding lock contention and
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
    removed, so one there is read); tuning.Unreadable where the record is not one of `key`'s."""
    held = tuning._contents(_record_path(directory, kind, key))
    if held is None:
        return None
    try:
        entry = json.loads(held)
    except ValueError as error:
        raise tuning.Unreadable(f"the {kind} record of {key!r} is not JSON: {error}") from error
    if not isinstance(entry, dict) or entry.get(key_field) != key or value_field not in entry:
        raise tuning.Unreadable(f"the {kind} record of {key!r} is another key's")
    return entry[value_field]


def _write_record(directory: str, kind: str, key: str, key_field: str, value_field: str,
                  payload: _records.JSON) -> None:
    """`payload` written as the record of `kind` for `key`, where none is: a record is written once, the first
    writer's kept (`dew._files.written_once`; a bucket's store makes its object only where none is,
    `_published`), none replaced."""
    path, record = _record_path(directory, kind, key), json.dumps({key_field: key, value_field: payload})
    if is_uri(path):
        tuning._published(path, record.encode(), None)
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    written_once(path, record)


def _stored_record(directory: str, kind: str, key: str) -> JSON:
    """Only immutable hits are shared. Check for a new refusal even after an acceptance."""
    address = directory, kind, key
    with tuning._LOADING:
        if address in _RECORDS:
            return _RECORDS[address]
    found = _read_record(*address, *_VERDICT)
    if found is None:
        return None
    with tuning._LOADING:
        return _RECORDS.setdefault(address, found)


type _Verdict = dict[str, tuple[str, assembled.Binary]]


def _rebuilt[T](read: Callable[[], T], what: str, target: str) -> T | None:
    """Read a stored decision. An unreadable record leaves this checkout to decide it afresh."""
    try:
        return read()
    except (OSError, tuning.Unreadable, RecursionError) as unread:
        _log.warning("a %s stored for %s is not this checkout's, so it is decided again: %s", what, target,
                     str(unread))
        return None


def _verdict(target: str, key: str, measured: _Verdict | None = None) -> _Verdict | None:
    """Publish once per outcome. A program refusal overrides even a cached standalone acceptance."""
    def decide() -> _Verdict | None:
        directory = _records_dir(target)
        outcome, payload = None, None
        if measured is not None:
            outcome = REFUSED if any(binary.refused for _, binary in measured.values()) else ACCEPTED
            payload = tuning.encoded(measured)
            _write_record(directory, outcome, key, *_VERDICT, payload)
        for kind in (REFUSED, ACCEPTED):
            if (raw := _stored_record(directory, kind, key)) is None:
                continue
            if kind == outcome and raw == payload:
                return measured
            from .templates import assembled

            kernels = tuning.decoded(raw)
            if not isinstance(kernels, dict) or not all(
                    isinstance(name, str) and isinstance(pair, tuple) and len(pair) == 2
                    and isinstance(pair[1], assembled.Binary) for name, pair in kernels.items()):
                raise tuning.Unreadable("a certification must identify the binaries it judged")
            if any(binary.refused for _, binary in kernels.values()) != (kind == REFUSED):
                raise tuning.Unreadable(f"the kernels do not support the {kind} verdict")
            return {name: (module, assembled.stored(binary)) for name, (module, binary) in kernels.items()}
        return None

    return _rebuilt(decide, "certification verdict", target)


def stored_verdict(target: str, key: str) -> _Verdict | None:
    """Read the prevailing verdict, checking refusals first."""
    return _verdict(target, key)


def store_verdict(target: str, key: str, verdict: _Verdict) -> _Verdict:
    """Keep this compiler's evidence if the store cannot supply the winning verdict."""
    held = _verdict(target, key, verdict)
    return verdict if held is None else held


CERTIFICATION = ("dew.nn.kernels.templates.report", "dew.nn.kernels.templates.assembled")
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
    return hashlib.sha256(json.dumps(keyed, sort_keys=True).encode()).hexdigest()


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
