"""Certification's verdicts and derived choices, kept per JAX stack and target beside the executables a
run compiles (`dew._cache.records_root`), in a block's own directory where it names one (`verdicts_kept_in`):
each record written once and read by every process the store reaches, a bucket's as its objects, in the forms
the tuner's records take (`tuning.encoded`, `tuning.decoded`) and through its store's reads and writes."""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import dataclasses
import hashlib
import json
import logging
import os
import re
import threading
from collections.abc import Callable, Hashable, Iterator
from typing import TYPE_CHECKING, Literal

import jax

from dew import _builds, _cache, _records
from dew._code import provenance_code
from dew._files import is_uri, written_once
from dew._records import JSON

from . import tuning

if TYPE_CHECKING:
    from .templates import assembled
    from .tuning import Rebuilt

_log = logging.getLogger(__name__)


_RECORDS: dict[tuple[str, str, str], _records.JSON] = {}
"""Immutable records by directory, kind and key. A miss is never cached."""

ACCEPTED, REFUSED, PRICED = "accepted", "refused", "priced"
_VERDICT = ("certified", "verdict")
_CHOICE = ("priced", "choice")


_KEPT_IN: contextvars.ContextVar[str | None] = _cache.untraced(
    contextvars.ContextVar("verdicts_kept_in", default=None))


def verdicts_kept_in(directory: str) -> contextlib.AbstractContextManager[None]:
    """Redirect this block's certification and choice records without moving JAX's own cache."""
    return _records.scoped(_KEPT_IN, directory)


def _records_dir(target: str) -> str:
    """Keep certifications and derived choices per JAX stack and target. Unlike GPU timings, they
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
    fields = _CHOICE if kind == PRICED else _VERDICT
    found = _read_record(*address, *fields)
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


type _ChoiceBatch = dict[tuple[str, str], dict[str, _records.JSON]]


@dataclasses.dataclass
class _DeferredBatch:
    """Synchronized `storing_choices` batch guarded by `_QUEUEING`: `state` distinguishes `"open"`,
    `"committed"` (atomically transferred to `_QUEUED` on success), and `"aborted"` (exceptional exit,
    so late workers drop rather than publishing)."""

    pending: _ChoiceBatch = dataclasses.field(default_factory=dict)
    state: Literal["open", "committed", "aborted"] = "open"


_CHOICE_BATCH: contextvars.ContextVar[_DeferredBatch | None] = _cache.untraced(
    contextvars.ContextVar("stored_choice_batch", default=None))


@contextlib.contextmanager
def storing_choices() -> Iterator[None]:
    """Use deferred choices immediately, and write them once per store on successful outer exit."""
    if _CHOICE_BATCH.get() is not None:
        yield
        return
    batch = _DeferredBatch()
    succeeded = False
    try:
        with _records.scoped(_CHOICE_BATCH, batch):
            yield
        succeeded = True
    finally:
        writes: list[concurrent.futures.Future] = []
        with _QUEUEING:
            if succeeded:
                batch.state = "committed"
                for (target, directory), written in batch.pending.items():
                    writes.append(_enqueue_locked(target, directory, dict(written)))
            else:
                batch.state = "aborted"
            batch.pending.clear()
        for write in writes:
            write.add_done_callback(_unstored)


_QUEUED: _ChoiceBatch = {}
"""The choices handed to the process's writer and not yet in their store (`_queued_choices`), by target and
directory, each by its key: read as a stored one is (`stored_choice`)."""

_WRITER: list[concurrent.futures.ThreadPoolExecutor] = []
"""The process's one writer of stored choices (`_queued_choices`), made at its first."""

_QUEUEING = threading.Lock()
"""`_QUEUED`'s and `_WRITER`'s guard: a choice is published and its write queued under it at once, so a
reader that sees one and waits on the writer (`choices_written`) waits for its write too."""


def _forked() -> None:
    """A forked child's writer its own, none made yet: its parent's thread is not in it, and the choices its
    parent queued are the parent's to write (its child derives them again where it reads none)."""
    global _QUEUEING
    _QUEUEING = threading.Lock()
    _WRITER.clear()
    _QUEUED.clear()


if hasattr(os, "register_at_fork"):  # processes fork on POSIX alone, not on Windows
    os.register_at_fork(after_in_child=_forked)


def _enqueue_locked(target: str, directory: str,
                    written: dict[str, _records.JSON]) -> concurrent.futures.Future:
    """Publish `written` into `_QUEUED` and submit its disk write; caller holds `_QUEUEING`."""
    _QUEUED.setdefault((target, directory), {}).update(written)
    if not _WRITER:
        _WRITER.append(concurrent.futures.ThreadPoolExecutor(1, thread_name_prefix="dew-choices"))
    return _WRITER[0].submit(_stored_queued, target, directory, written)


def _queued_choices(target: str, directory: str, written: dict[str, _records.JSON]) -> None:
    """`written`'s choices stored for `target` in `directory` (`_store_choices`) by the process's writer, off
    the deriving thread, which each record's durable write would hold (`dew._files.written_once`; a cold
    start's tracing thread kept some 370 counts, derivations and verdicts, seconds on a local disk), and read
    as stored meanwhile. The interpreter's exit waits for its writes; a process killed before one lands
    derives that choice again at its next start."""
    with _QUEUEING:
        write = _enqueue_locked(target, directory, written)
    write.add_done_callback(_unstored)


def choices_written() -> None:
    """Every choice queued for the store so far (`_queued_choices`) written: what a reader of the store's
    files themselves, not through `stored_choice`, waits on in the process that stored them."""
    with _QUEUEING:
        # Its one thread writes in turn: the writes queued before this are done once it runs.
        written = _WRITER[0].submit(lambda: None) if _WRITER else None
    if written is not None:
        written.result()


def _unstored(write: concurrent.futures.Future) -> None:
    """A queued write that raised (`_stored_queued`; a store it cannot reach logs its own `OSError`), logged:
    its choices are derived again by the next start."""
    if (error := write.exception()) is not None:
        _log.warning("choices queued for the tuning store were not stored: %s", repr(error))


def _stored_queued(target: str, directory: str, written: dict[str, _records.JSON]) -> None:
    """`written`'s choices stored (`_store_choices`) and no longer queued (`_QUEUED`)."""
    try:
        _store_choices(target, directory, written)
    finally:
        with _QUEUEING:
            queued = _QUEUED.get((target, directory), {})
            for key, envelope in written.items():
                if queued.get(key) is envelope:
                    del queued[key]


def _choice_checksum(target: str, key: str, payload: _records.JSON) -> str:
    """Bind the complete record to its target and lookup key before decoding any of it."""
    canonical = json.dumps((target, key, payload), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def _store_choices(target: str, directory: str, written: dict[str, _records.JSON]) -> None:
    """Each of `written`'s choices (its checksum and payload) recorded for its key in `directory`, where none
    is: the first writer's kept."""
    try:
        for key, envelope in written.items():
            _write_record(directory, PRICED, key, *_CHOICE, envelope)
            with tuning._LOADING:
                _RECORDS.pop((directory, PRICED, key), None)
    except OSError as error:
        _log.warning("the choices for %s could not be stored in %s: %s", target, directory, str(error))


def stored_choice(target: str, key: str) -> Rebuilt | None:
    """A derived choice stored for `key` on `target` (`store_choice`), beside its certification verdicts
    (`_records_dir`), read once a process; none where none is stored or this checkout cannot rebuild it."""
    def unsealed() -> Rebuilt | None:
        directory = _records_dir(target)
        batch = _CHOICE_BATCH.get()
        with _QUEUEING:
            queued = (None if batch is None or batch.state != "open"
                      else batch.pending.get((target, directory)))
            found = None if queued is None else queued.get(key)
            if found is None:
                found = _QUEUED.get((target, directory), {}).get(key)
        if found is None and (found := _stored_record(directory, PRICED, key)) is None:
            return None
        match found:
            case [str(checksum), payload] if _choice_checksum(target, key, payload) == checksum:
                return tuning.decoded(payload)
            case _:
                raise tuning.Unreadable("the sealed choice does not match its key and payload")

    return _rebuilt(unsealed, "derived choice", target)


def store_choice(target: str, key: str, choice: Hashable) -> None:
    """Keep a checked choice beside the verdicts; disk writes are optional for deciding the route."""
    payload = tuning.encoded(choice)
    envelope: _records.JSON = [_choice_checksum(target, key, payload), payload]
    directory = _records_dir(target)
    if (batch := _CHOICE_BATCH.get()) is not None:
        with _QUEUEING:
            if batch.state == "open":
                batch.pending.setdefault((target, directory), {})[key] = envelope
                return
            if batch.state == "aborted":
                return
    _queued_choices(target, directory, {key: envelope})


CERTIFICATION = ("dew.nn.kernels.templates.report", "dew.nn.kernels.templates.assembled")
"""The code a certification runs: a launch's kernels compiled alone and judged (`report`), their binaries
read (`assembled`). A stored kernel record reads what it decides only as the values its key holds (a
derivation's configs refused, `base._derivation_key`), so its code keys none of them (`record_code`)."""


def record_code(root: str, provenance: frozenset[str] | None) -> list[str]:
    """The code a stored kernel record of `root`'s keys on, of values whose `provenance` it names
    (`dew._code.provenance_code`): theirs but certification's and what only it imports (`CERTIFICATION`,
    `code_digest`'s `apart`), so an edit of certification keeps every lowering
    (`launch_names.kernel_identity`), derivation and count (`stored_key`) its records hold, and one of the
    code that makes them moves them."""
    return provenance_code(root, provenance, apart=CERTIFICATION)


def stored_key(provenance: frozenset[str] | None, *fields) -> str | None:
    """What decides a stored launch decision (`base._derivation_key`, a launch's derived config;
    `emission._kept_key`, a kernel's count) for a compile target before it traces: its code (`record_code`:
    an edit of it invalidates the stored entry, one of certification's none), the installed JAX, jaxlib and
    CUDA plugins, whose Mosaic GPU and XLA lower and compile it (`dew._builds.installation`),
    caller-specific `fields`, and the environment a kernel's lowering and compile read (`_keyed_environment`).
    None where the installation has no identity (an edited or source JAX install, whose code no key states):
    decisions are not stored."""
    return sealed_key(lambda: (record_code(__name__, provenance), *fields))


def sealed_key(stated: Callable[[], tuple | None]) -> str | None:
    """A stored decision's key in the installation's sealed frame, its one owner (`stored_key`'s, a
    verdict's, `report._verdict_key`): what `stated()` gives (head, code provenance or kind name, fields)
    beside the installed JAX, jaxlib and CUDA plugins (`dew._builds.installation`) and the environment a
    kernel's lowering and compile read (`_keyed_environment`); None without an installation's identity
    (`stated` then uncalled, row 12009) or where `stated` gives None."""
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
