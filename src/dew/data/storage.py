"""URL storage, named credentials, bounded transport caching and conditional puts."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import tomllib
import urllib.parse
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import (
    TYPE_CHECKING,
    BinaryIO,
    Literal,
    NamedTuple,
    Protocol,
    Self,
    TypedDict,
    overload,
    runtime_checkable,
)

import fsspec
from filelock import FileLock, Timeout
from fsspec.implementations.cached import CachingFileSystem, WholeFileCacheFileSystem
from fsspec.implementations.local import LocalFileSystem
from fsspec.spec import AbstractFileSystem
from typing_extensions import TypeIs

from dew import _environment, _records
from dew._builds import dew_cache_dir
from dew._files import inside, published_by, write_atomically
from dew._records import JSON, json_value, record, text
from dew.data.retention import LocalRetention, evictable, read_pin
from dew.data.shared import SharedMapping

if TYPE_CHECKING:
    from fsspec.implementations.http import HTTPFileSystem
    from gcsfs import GCSFileSystem
    from huggingface_hub import HfApi, HfFileSystem
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath
    from s3fs import S3FileSystem


class PreconditionFailed(FileExistsError):
    """The object changed since the caller read its version."""


class SourceChanged(OSError):
    """An object Dew's mirror downloaded holding other bytes than those it was to hold: the size and
    digest a caller named (`source_snapshot`), or its store's version of it as the download began."""


PROVIDERS = {
    "s3": ("s3fs", "S3FileSystem"),
    "gs": ("gcsfs", "GCSFileSystem"),
    "http": ("fsspec.implementations.http", "HTTPFileSystem"),
    "hf": ("huggingface_hub.hf_file_system", "HfFileSystem"),
}
"""Each store Dew reads natively (`is_filesystem`) and the module exporting its provider's class, as Dew
imported it (gcsfs's the package's, its extended filesystem where gcsfs enables that, row 5556): the class
itself, whatever protocols a filesystem states (a storage profile's are its own name and its base's,
`_profile`) or fsspec's registry holds for them."""


@overload
def is_filesystem(fs: AbstractFileSystem, store: Literal["s3"]) -> TypeIs[S3FileSystem]: ...
@overload
def is_filesystem(fs: AbstractFileSystem, store: Literal["gs"]) -> TypeIs[GCSFileSystem]: ...
@overload
def is_filesystem(fs: AbstractFileSystem, store: Literal["http"]) -> TypeIs[HTTPFileSystem]: ...
@overload
def is_filesystem(fs: AbstractFileSystem, store: Literal["hf"]) -> TypeIs[HfFileSystem]: ...
def is_filesystem(fs: AbstractFileSystem, store: str) -> bool:
    """Whether `fs` is an instance of `store`'s provider class (`PROVIDERS`), read from its module where this
    process imported it, which it did if `fs` is one: so asking imports no store's package, and a process
    reading none of them imports none (gcsfs, s3fs and their transports, the Hub's client: a second or more
    of a process's start before its first step, row 5556)."""
    module, name = PROVIDERS[store]
    # None where the module is not imported, or is importing and has not bound the class yet (CPython lists
    # a module as it starts executing), which no filesystem is an instance of yet.
    provider = getattr(sys.modules.get(module), name, None)
    return isinstance(provider, type) and isinstance(fs, provider)


READ_AFTER_WRITE = frozenset({"s3", "gs", "gcs", "file", "memory"})
"""The stores a successful write is read back from at once, as their makers state it, so an object that
reads back otherwise was written otherwise, and is refused at once (`Store.put_immutable`): S3, "strong
read-after-write consistency for PUT and DELETE requests of objects in your Amazon S3 bucket in all AWS
Regions" (docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html, its data consistency model);
GCS, "the object is immediately available for reading and metadata operations as soon as you receive a
success response to your write request" (cloud.google.com/storage/docs/consistency; read through its API,
not a public cache, as gcsfs reads); this host's disk and memory. The Hugging Face Hub's documentation
states none, nor does a store of a `ConditionalWrites` of its own: their objects are read again
(`retries`)."""

IDLE_SECONDS = 60
"""How long a remote store's connection or read may go without a byte before its transfer fails: what a
store that is gone produces, so a close that waits out its transfers ends (`dew.data.cache`). It is the
bound botocore already holds every S3 transfer to (its connect and read timeouts, 60 s each, botocore's
`Config`), so every store fails a silent peer alike: gcsfs, which bounds no request of its own
(`requests_timeout=None`), is opened with it (`Store.resolve`). It bounds a silent read alone: S3's and GCS's
transports (aiobotocore's and gcsfs's aiohttp sessions) start their read bound only once a request's body
is written (aiohttp's `ClientRequest.write_bytes`), and an upload to a peer that takes the connection and
reads none of the body waits without bound, a 64 MiB one to such a local endpoint on S3 and on GCS still
waiting after 480 s (row 5402). The Hub is a boundary of its library
(row 5402): huggingface_hub's JSON calls go through one process-wide client with no timeout, which no call
or client of it bounds, and hf_xet, which carries the bytes, bounds its transfers (60 s connect, 300 s idle
read) but not its shard upload's read."""

STORED = {"s3": "etag", "gs": "generation", "gcs": "generation"}
"""The version each remote store names an object it holds by and changes as it is replaced
(`Store.get_versioned`), which a read of a range of it can be held to (`dew.data.declared.ranged`): an S3
object's ETag, a GCS object's generation. A Hub file is held by its URL instead, at a commit
(`Store.pinned`)."""


@runtime_checkable
class ConditionalWrites(Protocol):
    """An fsspec filesystem that supplies its own conditional writes (`Store`)."""

    def put_conditional(self, path: str, payload: bytes, version: str | None) -> str: ...


class ObjectInfo(TypedDict):
    bytes: int
    sha256: str


def object_info(payload: bytes | BinaryIO) -> ObjectInfo:
    """The size and SHA-256 of `payload`, bytes, or a file read from its start in bounded chunks."""
    if isinstance(payload, bytes):
        return {"bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}
    payload.seek(0)
    digest = hashlib.sha256()
    while chunk := payload.read(2**20):
        digest.update(chunk)
    size = payload.tell()
    payload.seek(0)
    return {"bytes": size, "sha256": digest.hexdigest()}


def matching(found: ObjectInfo, expected: Mapping[str, object], url: str) -> None:
    """Refuse an object at `url` whose size and digest, `found`, are not what was committed for it."""
    if found["bytes"] != expected["bytes"] or found["sha256"] != expected["sha256"]:
        raise OSError(f"committed object is corrupt: {url}; bytes={found['bytes']}, "
                      f"sha256={found['sha256']}, expected bytes={expected['bytes']}, "
                      f"sha256={expected['sha256']}")


EXPORT_MANIFEST = "_dew_manifest.json"
"""The file an export's manifest is committed in at its root (`commit_export`), which every reader of an
export opens (`dew.data.sources.files`, `dew.data.sinks`)."""


ENCODED = 1
"""The record codec of an export whose records Dew encodes (`dew.data.sources.codec.encode`), as its manifest
names it; an export of payloads kept as they are names none."""


def export_place(path: str) -> str:
    """Where a committed export holds a file, its path without the directory its writer named by a
    nonce of its own (`dew.data.sinks.export`: `shards/<writer>/...`, `_dew_indexes/<writer>/...`):
    its partitions and its name stay, so two exports of the same rows place their files alike."""
    head, _, rest = path.partition("/")
    if head in ("shards", "_dew_indexes") and "/" in rest:
        return f"{head}/{rest.partition('/')[2]}"
    return path


@dataclass(frozen=True, eq=False)
class ExportManifest(Mapping[str, JSON]):
    """An export's committed manifest (`EXPORT_MANIFEST`), the mapping `commit_export` wrote, its `fields`
    read by name by every reader of an export: its files', their records' and their metadata's."""

    fields: Mapping[str, JSON]

    def __getitem__(self, key: str) -> JSON:
        return self.fields[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    @classmethod
    def of(cls, root: Store) -> Self | None:
        """The manifest committed at `root`, None where there is none."""
        store = root.child(EXPORT_MANIFEST)
        fs, path = store.resolve()
        if not fs.exists(path):
            return None
        try:
            fields = json.loads(fs.cat_file(path))
        except ValueError as error:
            raise ValueError(f"committed export manifest is corrupt: {store.url}") from error
        if not isinstance(fields, dict) or fields.get("schema") != 1:
            raise ValueError(f"committed export manifest has an unknown schema: {store.url}")
        return cls(fields)

    @property
    def format(self) -> str:
        """The record format its files are in."""
        return _records.text(self.fields["format"], "export format")

    @property
    def encoded(self) -> bool:
        """Whether its records are Dew's encoding of rows (`ENCODED`), or their payloads as they are:
        existing shards, whose manifest names no codec. A codec this Dew has no reader for is refused, its
        bytes no payload of the records they encode."""
        codec = self.fields.get("codec")
        if codec not in (None, ENCODED):
            raise ValueError(f"the export's records are in codec {codec!r}, which this Dew does not read (it "
                             f"reads {ENCODED}, or payloads as they are); read it with the Dew that wrote it")
        return codec == ENCODED

    @functools.cached_property
    def files(self) -> tuple[Mapping[str, object], ...]:
        """Each file's entry, in the order its records are read: its `path` under the export, its bytes and
        digest, and, where its writer counted them, its `rows` and its `lengths` index's own entry."""
        return _records.listed(self.fields["files"], "export files", read=_records.record,
                               what="a list of file entries")

    @property
    def file_rows(self) -> tuple[int, ...] | None:
        """Each file's rows; None where a native writer counted none (`dew.data.sinks.Writer`)."""
        if any("rows" not in entry for entry in self.files):
            return None
        return tuple(_records.integer(entry["rows"], "export shard rows") for entry in self.files)

    @property
    def metadata(self) -> Mapping[str, object]:
        """What its producer said of its rows."""
        return _records.record(self.fields.get("metadata", {}), "export metadata")

    @property
    def facts(self) -> Mapping[str, object]:
        """What it states of its records, none of them read: its producer's metadata, the rules its rows were
        counted by where it kept them, its rows and its format."""
        rules = {"count_rules": self.fields["count_rules"]} if "count_rules" in self.fields else {}
        return {**self.metadata, **rules, "rows": self.fields["rows"], "format": self.format}

    def content(self) -> Mapping[str, object]:
        """Its fields with each file where it is placed (`export_place`), not where its writer put it, so two
        exports of the same rows hold the same content, which the manifest's order, places, sizes and hashes
        say alike."""
        def placed(entry: Mapping[str, object]) -> Mapping[str, object]:
            """`entry` with its path, and its length index's, where the export places them."""
            return {key: (export_place(fact) if key == "path" and isinstance(fact, str)
                          else placed(fact) if key == "lengths" and isinstance(fact, Mapping) else fact)
                    for key, fact in entry.items()}

        return {**self.fields, "files": [placed(entry) for entry in self.files]}


def commit_export(
    root: Store, *, format: str, codec: int | None, rows: int, files: list[Mapping[str, object]],
    metadata: Mapping[str, object] | None = None, certified: Mapping[str, JSON] | None = None,
) -> Mapping[str, object]:
    """Commit the manifest of an export at `root`, its `files` already written there: its schema,
    format, record codec, rows, files and metadata, and what its producer `certified` of its rows (an
    export its count rules and partitioning; a directory of existing ArrayRecord shards nothing);
    then the success marker its digest names. An export (`dew.data.sinks.export`) and existing
    shards provisioned in place (`Files.provision`) both commit through it, and every reader reads it back
    as an `ExportManifest`."""
    manifest = {"schema": 1, "format": format, "codec": codec, "rows": rows, **(certified or {}),
                "files": files, "metadata": dict(metadata or {})}
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
    root.child(EXPORT_MANIFEST).put_if_absent(encoded)
    root.child("_SUCCESS").put_if_absent(hashlib.sha256(encoded).hexdigest().encode())
    return manifest


def _byte_size(value: int | str) -> int:
    if isinstance(value, int):
        return value
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*([KMGT]?i?B)?\s*", value, re.IGNORECASE)
    if match is None:
        raise ValueError(f"byte budget {value!r} needs an integer or a unit such as MiB or GB")
    unit = (match[2] or "B").upper()
    base = 1024 if "I" in unit else 1000
    exponent = 0 if unit == "B" else "KMGT".index(unit[0]) + 1
    return int(float(match[1]) * base**exponent)


def _secret(value: object, profile: str) -> JSON:
    if isinstance(value, str) and value.startswith("env:"):
        name = value[4:]
        if name not in os.environ:
            raise ValueError(f"storage profile {profile!r} needs environment variable {name}")
        return os.environ[name]
    if isinstance(value, str) and value.startswith("file:"):
        path = Path(value[5:]).expanduser()
        if not path.is_file():
            raise ValueError(f"storage profile {profile!r} needs credential file {path}")
        return path.read_text().strip()
    if isinstance(value, dict):
        return {key: _secret(entry, profile) for key, entry in value.items()}
    return json_value(value, f"storage profile {profile}")


def _profile(name: str, base: str, options: Mapping[str, object]) -> None:
    implementation = fsspec.get_filesystem_class(base)

    def initialize(self, **kwargs):
        resolved = {key: _secret(value, name) for key, value in {**options, **kwargs}.items()}
        implementation.__init__(self, **resolved)

    profile_name = f"{name.title()}FileSystem"
    profile_type = type(
        profile_name,
        (implementation,),
        {"protocol": (name, base), "__init__": initialize, "__module__": __name__},
    )
    globals()[profile_name] = profile_type
    fsspec.register_implementation(name, profile_type, clobber=True)


class _PinnedReader(io.BufferedReader):
    def __init__(self, raw: io.FileIO, pin: BinaryIO):
        super().__init__(raw)
        self.pin = pin

    def close(self) -> None:
        try:
            super().close()
        finally:
            self.pin.close()


_MIRRORS: weakref.WeakSet = weakref.WeakSet()
"""Every mirror this process opened and still holds (`Mirrored`)."""

_RELEASING: list[Callable[[str], bool]] = []
"""What holds this process's readers of mirrored files, each asked to close its idle one holding a file
(`releasing`)."""


def releasing(release: Callable[[str], bool]) -> None:
    """Have a mirror with no room for a new copy ask `release` to close an idle reader holding a file it
    would evict (its local path), which it does where it holds one (`dew.data.sources.records.ShardReaders`):
    a busy reader, or another process's, keeps its file."""
    _RELEASING.append(release)


class BoundedFileCache(WholeFileCacheFileSystem):
    """A filecache with an LRU byte limit and cross-process reader pins.

    Downloads share the cache directory's lock. Oversized files, and misses
    while every eviction candidate is pinned, stream directly from the store.
    """

    protocol = "dewcache"

    def __init__(self, *, max_bytes: int | str = 8 * 2**30, **kwargs):
        max_bytes = _byte_size(max_bytes)
        if max_bytes <= 0:
            raise ValueError("dewcache max_bytes must be positive")
        if "cache_storage" not in kwargs:
            remote = kwargs.get("fs")
            namespace = kwargs.get("target_protocol")
            if isinstance(remote, AbstractFileSystem):
                namespace = remote.protocol
                if is_filesystem(remote, "s3"):
                    namespace = (namespace, remote.endpoint_url or remote.client_kwargs.get("endpoint_url"))
            digest = _records.digest(namespace)[:16]
            kwargs["cache_storage"] = os.path.join(dew_cache_dir(), "transport", digest)
        super().__init__(**{"check_files": True, **kwargs})
        if len(self.storage) != 1:
            raise ValueError("dewcache needs one writable cache_storage directory")
        self._dew_max_bytes = max_bytes
        self._dew_hits = 0
        self._dew_misses = 0
        self._dew_downloaded = 0
        self._dew_wait = 0.0
        _MIRRORS.add(self)

    def __getattribute__(self, name: str):
        if name.startswith("_dew_") or name == "metrics":
            return object.__getattribute__(self, name)
        return super().__getattribute__(name)

    def _open(self, path: str, mode: str = "rb", **kwargs):
        if mode != "rb":
            return self.fs.open(path, mode=mode, **kwargs)
        snapshot = kwargs.pop("source_snapshot", None)
        started = time.monotonic()
        directory = Path(self.storage[-1])
        path = self._strip_protocol(path)
        name = self._mapper(path)
        reservation = directory / (".reserve-" + name)
        with FileLock(str(directory / (".fetch-" + name + ".lock"))):
            with FileLock(str(directory / ".dew-lock")):
                reservation.unlink(missing_ok=True)
                for interrupted in directory.glob(".download-" + name + "-*"):
                    interrupted.unlink()
            size = None
            if snapshot is not None and snapshot.get("sha256") is not None:
                version, size = "sha256:" + snapshot["sha256"], int(snapshot["size"])
            else:
                version = self.fs.ukey(path)
            with FileLock(str(directory / ".dew-lock")):
                self.load_cache()
                cached = self._metadata.check_file(path, cfs=None)
                if cached and (
                    cached[0]["uid"] == version
                    and (not self.expiry or time.time() - cached[0]["time"] <= self.expiry)
                ):
                    self._dew_hits += 1
                    return self._dew_pin(Path(cached[1]), started)
            size = self.fs.size(path) if size is None else size
            if not isinstance(size, int):
                raise ValueError(f"dewcache source {path!r} does not declare its byte size")
            with FileLock(str(directory / ".dew-lock")):
                self.load_cache()
                self._dew_misses += 1
                if not self._dew_discard(path) or not self._dew_room(size):
                    return self.fs.open(path, mode=mode, **kwargs)
                reservation.write_text(str(size))
            local = directory / name
            try:
                self._dew_download(path, local, size, version)
                with FileLock(str(directory / ".dew-lock")):
                    reservation.unlink()
                    return self._dew_pin(local, started)
            finally:
                with FileLock(str(directory / ".dew-lock")):
                    reservation.unlink(missing_ok=True)

    def _dew_pin(self, local: Path, started: float) -> _PinnedReader:
        pin = read_pin(local.with_name(local.name + ".pin"))
        os.utime(local, None)
        self._dew_wait += time.monotonic() - started
        return _PinnedReader(io.FileIO(str(local), "r"), pin)

    def _dew_discard(self, path: str) -> bool:
        previous = self._metadata.cached_files[-1].get(path)
        if previous is None:
            return True
        with evictable(Path(self.storage[-1]) / (previous["fn"] + ".pin")) as free:
            if free:
                self.pop_from_cache(path)
            return free

    def _dew_download(self, path: str, local: Path, size: int, version: str) -> None:
        descriptor, temporary = tempfile.mkstemp(dir=local.parent, prefix=".download-" + local.name + "-")
        os.close(descriptor)
        pending = Path(temporary)
        try:
            if version.startswith("sha256:"):
                with self.fs.open(path, "rb", size=size) as source, pending.open("wb") as target:
                    shutil.copyfileobj(source, target, length=2**20)
                with pending.open("rb") as downloaded:
                    unchanged = object_info(downloaded)["sha256"] == version[7:]
            else:
                self.fs.get_file(path, str(pending))
                unchanged = self.fs.ukey(path) == version
            if pending.stat().st_size != size or not unchanged:
                raise SourceChanged(f"dewcache source changed while downloading {path}")
            with FileLock(str(local.parent / ".dew-lock")):
                self.load_cache()
                os.replace(pending, local)
                self._metadata.update_file(
                    path,
                    {"original": path, "fn": local.name, "blocks": True, "time": time.time(), "uid": version},
                )
                self.save_cache()
            self._dew_downloaded += size
        finally:
            pending.unlink(missing_ok=True)

    def _dew_room(self, needed: int) -> bool:
        if needed > self._dew_max_bytes:
            return False
        directory = Path(self.storage[-1])
        reserved = 0
        active = set()
        for reservation in directory.glob(".reserve-*"):
            name = reservation.name.removeprefix(".reserve-")
            try:
                with FileLock(str(directory / (".fetch-" + name + ".lock")), timeout=0):
                    reservation.unlink()
                    for interrupted in directory.glob(".download-" + name + "-*"):
                        interrupted.unlink()
            except Timeout:
                reserved += int(reservation.read_text())
                active.add(name)
        candidates = []
        for path, detail in self._metadata.cached_files[-1].items():
            local = directory / detail["fn"]
            if local.is_file() and local.name not in active:
                stat = local.stat()
                candidates.append((stat.st_mtime_ns, path, local, stat.st_size))
        used = sum(entry[3] for entry in candidates) + reserved
        for _, path, local, size in sorted(candidates):
            if used + needed <= self._dew_max_bytes:
                break
            # A file this process's idle reader holds open is let go of first (`releasing`).
            for release in _RELEASING:
                if release(str(local)):
                    break
            with evictable(directory / (local.name + ".pin")) as free:
                if not free:
                    continue
                self.pop_from_cache(path)
                used -= size
        self.save_cache()
        return used + needed <= self._dew_max_bytes

    def cat_file(self, path: str, start: int | None = None, end: int | None = None, **kwargs) -> bytes:
        with self._open(path, "rb") as file:
            if start is not None:
                file.seek(start, 2 if start < 0 else 0)
            size = -1 if end is None else max(0, end - file.tell())
            payload = file.read(size)
            if not isinstance(payload, bytes):
                raise TypeError("dewcache binary read returned non-bytes")
            return payload

    def metrics(self) -> dict[str, float]:
        """Its counters by name: the reads it served from its files and those it downloaded, the bytes it
        downloaded and the seconds its readers waited on downloads."""
        return {
            "hits": self._dew_hits,
            "misses": self._dew_misses,
            "downloaded_bytes": self._dew_downloaded,
            "wait_seconds": self._dew_wait,
        }


class Mirrored:
    """What this process's mirrors (`dewcache::`) did from a moment on (`now`), or since the process began:
    each mirror's counters less what it held at that moment, one opened since counted whole. A run's
    statistics count from where its reader began and a loading worker's from where its iterator began, so a
    run logs the mirror reads it made beside its data metrics (`data/mirror/...`, row 4299), never those an
    earlier reader of its process made (rows 5220, 5221: a run that opened no mirror logged one a test
    before it in its process had)."""

    def __init__(self, held: Mapping[BoundedFileCache, Mapping[str, float]] | None = None):
        self._held: weakref.WeakKeyDictionary[BoundedFileCache, Mapping[str, float]] = (
            weakref.WeakKeyDictionary(held or {}))

    @classmethod
    def now(cls) -> Mirrored:
        """The counters from this moment on."""
        return cls({mirror: mirror.metrics() for mirror in _MIRRORS})

    def metrics(self) -> dict[str, float]:
        """Each counter's change since the moment, summed over this process's mirrors; none where none
        moved."""
        moved: dict[str, float] = {}
        for mirror in _MIRRORS:
            held = self._held.get(mirror, {})
            for name, value in mirror.metrics().items():
                key = f"data/mirror/{name}"
                moved[key] = moved.get(key, 0.0) + value - held.get(name, 0.0)
        return moved if any(moved.values()) else {}


MIRRORED = "dew_mirror"
"""The key under which a loading worker's position carries its process's mirror counters
(`dew.data.readers.WorkerMirrors`): `{"process": <its process>, "counts": <its Mirrored's metrics>}`."""

MIRRORS = "dew_mirrors"
"""The key under which a position that reads its loading workers' positions without keeping them (an
elastic read's order, `dew.data.elastic_order`) carries their mirror counters, by process."""


def without_mirrors[V](held: Mapping[str, V]) -> Mapping[str, V | dict[str, JSON]]:
    """`held`, one level of a position, its loading workers' mirror counters emptied (`MIRRORED`,
    `MIRRORS`): what a position states of where its corpus stands, whichever processes mirrored it."""
    if MIRRORED not in held and MIRRORS not in held:
        return held
    emptied: dict[str, V | dict[str, JSON]] = dict(held)
    if isinstance(emptied.get(MIRRORED), Mapping):
        emptied[MIRRORED] = {"process": "saved", "counts": {}}
    if isinstance(emptied.get(MIRRORS), Mapping):
        emptied[MIRRORS] = {}
    return emptied


def carried_mirrors(state: Mapping[str, object] | Sequence[object] | None) -> dict[str, dict[str, float]]:
    """Each loading worker's mirror counters a reader's position carries (`MIRRORED`, `MIRRORS`), by the
    worker's process, each its latest: cumulative, so a worker's counters count once."""
    found: dict[str, dict[str, float]] = {}
    def visit(part: Mapping[str, object] | Sequence[object]) -> None:
        if isinstance(part, Mapping):
            node = part.get(MIRRORED)
            if isinstance(node, Mapping) and isinstance(node.get("process"), str):
                found[node["process"]] = _counted(node["counts"])
            held = part.get(MIRRORS)
            if isinstance(held, Mapping):
                found.update((str(process), _counted(counts)) for process, counts in held.items())
            children = part.values()
        elif isinstance(part, (list, tuple)):
            children = part
        else:
            return
        for child in children:
            if isinstance(child, (Mapping, list, tuple)):
                visit(child)

    if state is not None:
        visit(state)
    return found


def _counted(counts: object) -> dict[str, float]:
    """Mirror counters as a position carries them (`Mirrored`), by name."""
    if not isinstance(counts, Mapping):
        raise ValueError(f"a position's mirror counters are a mapping, not {counts!r}")
    return {str(name): float(value) for name, value in counts.items()}


type Held = Mapping[str, Held] | Sequence[Held] | str | int | float | bool | None
"""A reader's position as it holds it: JSON's values, its records any mapping (a mix's `SharedMapping`)."""


class PositionText:
    """A reader's positions written as JSON (`json.dumps`'s text), each a value a JSON config carries
    (`dew._records.json_value`), its mirror counters emptied (`MIRRORED`, `MIRRORS`: a read's metrics, not its
    place): each value a shared mapping holds (a mix's
    members' positions and counts, `dew.data.shared.SharedMapping`, each a snapshot never written once held)
    written once and its text written again while the next position holds that same value, so a mix of a
    thousand members writes the members a read moved, not every member's position and counts each batch
    (row 4740: 163 ms and 2.3 MB a batch at 1,126 members, the prefetch thread holding the GIL). One reader
    owns one, writing its positions on one thread."""

    def __init__(self) -> None:
        self._held: dict[int, tuple[Held, str]] = {}

    def __call__(self, state: Held) -> bytes:
        kept: dict[int, tuple[Held, str]] = {}
        text = self._text(state, kept)
        # The values the last position held alone: whatever the next holds that this one did not is new.
        self._held = kept
        return text.encode()

    def _text(self, value: Held, kept: dict[int, tuple[Held, str]]) -> str:
        if value is None or isinstance(value, (bool, int, float, str)):
            return json.dumps(value)
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(self._text(entry, kept) for entry in value) + "]"
        if isinstance(value, SharedMapping):
            return "{" + ", ".join(f"{json.dumps(text(name, 'data position record key'))}: "
                                   f"{self._shared(entry, kept)}" for name, entry in value.items()) + "}"
        if isinstance(value, Mapping):
            emptied = without_mirrors(value)
            return "{" + ", ".join(f"{json.dumps(text(name, 'data position record key'))}: "
                                   f"{self._text(entry, kept)}" for name, entry in emptied.items()) + "}"
        raise ValueError(f"data position={value!r}: this field is not a value a JSON config carries")

    def _shared(self, value: Held, kept: dict[int, tuple[Held, str]]) -> str:
        """`value`'s text, a shared mapping's: the text it was written as while a position held it last."""
        held = kept.get(id(value)) or self._held.get(id(value))
        if held is None or held[0] is not value:
            held = (value, self._text(value, kept))
        kept[id(value)] = held
        return held[1]


_MEMORY_LOCK = threading.RLock()


def _local_file_key(path: str, size: int) -> tuple[str, int, int, int]:
    """The local metadata that invalidates a persisted content checksum."""
    realpath = os.path.realpath(path)
    metadata = os.stat(realpath)
    if metadata.st_size != size:
        raise OSError(f"local file changed before its content was versioned: {path}")
    return realpath, size, metadata.st_mtime_ns, metadata.st_ino


def content_version(fs: AbstractFileSystem, path: str, size: int) -> str:
    """A local file's full SHA256, persisted in Dew's cache until its metadata changes: one record a
    file, its metadata beside the checksum, replaced whole (`write_atomically`) when the file changes,
    so versioning one file never waits on another's, in this process or any other that shares the
    cache, and a file rewritten keeps one record."""
    # A record a file, not one database of them: under load one process's write held a shared
    # database past the others' wait, which failed them ("database is locked").
    directory = Path(dew_cache_dir()) / "content-versions"
    directory.mkdir(parents=True, exist_ok=True)
    named = hashlib.sha256(os.path.realpath(path).encode()).hexdigest()
    kept = directory / (named + ".json")
    with FileLock(str(directory / (named + ".lock"))):
        key = list(_local_file_key(path, size))
        if kept.exists():
            held = record(json.loads(kept.read_text()), "content version")
            if held["key"] == key:
                return text(held["sha256"], "content version's checksum")
        with fs.open(path, "rb") as file:
            checksum = object_info(file)["sha256"]
        if list(_local_file_key(path, size)) != key:
            raise OSError(f"local file changed while its content was versioned: {path}")
        write_atomically(kept, json.dumps({"key": key, "sha256": checksum}))
        return checksum


def pinned_by_url(fs: AbstractFileSystem, path: str) -> bool:
    """Whether the object at `path` is one version by its URL alone: a Hub repository's file at a full
    commit, which no write moves, read directly or through a transport cache over the Hub (`backing`)."""
    if not is_filesystem(backing(fs), "hf"):
        return False
    from huggingface_hub import parse_hf_uri
    from huggingface_hub.file_download import REGEX_COMMIT_HASH

    revision = parse_hf_uri(f"hf://{path}").revision
    return revision is not None and REGEX_COMMIT_HASH.fullmatch(revision) is not None


def backing(fs: AbstractFileSystem) -> AbstractFileSystem:
    """The store `fs` reads from, through any transport cache over it."""
    while isinstance(fs, CachingFileSystem):
        fs = fs.fs
    return fs


def local(fs: AbstractFileSystem) -> bool:
    """Whether `fs` is this host's own disk, whose paths are where it mounted a file."""
    return isinstance(fs, LocalFileSystem)


def on_gcs(fs: AbstractFileSystem) -> bool:
    """Whether `fs` is Google Cloud Storage, which ArrayRecord's and Arrow's own readers open by URL."""
    return bool({"gs", "gcs"}.intersection(_protocols(fs)))


def in_memory(fs: AbstractFileSystem) -> bool:
    """Whether `fs` is fsspec's in-process memory store: neither this host's disk nor the network."""
    return "memory" in _protocols(fs)


def _protocols(fs: AbstractFileSystem) -> tuple[str, ...]:
    return (fs.protocol,) if isinstance(fs.protocol, str) else tuple(fs.protocol)


@dataclass(frozen=True)
class Versioned:
    data: bytes
    version: str


class Readable(NamedTuple):
    """Where an object's bytes are read (`Store.readable`): the filesystem,
    the object's path on it, and, where a copy is read (a Hub revision's
    downloaded snapshot), the directory the copy's own paths start at; the
    names above it are the copy's location's, not the object's. None where
    the object is read in place."""

    fs: AbstractFileSystem
    path: str
    root: str | None


@dataclass(frozen=True)
class Store:
    """An object URL with compare-and-swap publication and verified uploads.

    `put_if_absent` and `put_if_match` run natively on local files, memory,
    S3 and the S3-compatible endpoints that honour its conditional PUTs, GCS
    and Hugging Face Hub repositories. Any other fsspec filesystem can
    supply them (`ConditionalWrites`) with a method `put_conditional(path,
    payload, version)`, which writes `payload` only while the object is
    absent (`version` None) or still at `version`, and returns the new
    version. It reports a failed precondition with any FileExistsError, so
    it needs nothing from Dew, and `Store` raises that again as
    PreconditionFailed. The filesystem's `ukey(path)` names the same
    versions, and `get_versioned` reads it on both sides of the bytes.
    """

    url: str
    storage_options: Mapping[str, object] | None = field(default=None, compare=False, repr=False)
    retention: LocalRetention | None = field(default=None, compare=False, repr=False)
    idle_seconds: float = field(default=IDLE_SECONDS, compare=False, repr=False)
    """How long a GCS transfer may go without a byte before it fails (`IDLE_SECONDS`), where its options
    bound it otherwise."""

    def resolve(self) -> tuple[AbstractFileSystem, str]:
        _registered()
        options = dict(self.storage_options or {})
        layers = self.url.split("::")
        for cache in ("dewcache", "filecache", "simplecache", "blockcache"):
            if cache not in layers[:-1]:
                options.pop(cache, None)
        scheme = layers[-1].split("://", 1)[0] if "://" in layers[-1] else "file"
        if scheme in ("gs", "gcs"):
            # A GCS request idle past `idle_seconds` fails, as every S3 request does, unless its options
            # bound it otherwise.
            from aiohttp import ClientTimeout

            idle = ClientTimeout(sock_connect=self.idle_seconds, sock_read=self.idle_seconds)
            if len(layers) == 1:
                options.setdefault("requests_timeout", idle)
            else:
                options[scheme] = {"requests_timeout": idle, **record(options.get(scheme, {}), scheme)}
        return fsspec.core.url_to_fs(self.url, **options)

    def readable(self) -> Readable:
        """Where this object's bytes are read: a Hub repository's file at a
        commit is read from huggingface_hub's own cache where that holds it, as
        huggingface_hub reads its files, so a downloaded revision reads offline
        (HF_HUB_OFFLINE) and without a request online; any other object, and a
        Hub file the cache lacks, where `resolve` places it."""
        fs, path = self.resolve()
        if pinned_by_url(fs, path):
            from huggingface_hub import parse_hf_uri, try_to_load_from_cache

            uri = parse_hf_uri(f"hf://{path}")
            if uri.revision is not None:
                held = try_to_load_from_cache(uri.id, uri.path_in_repo, revision=uri.revision,
                                              repo_type=uri.type)
                if isinstance(held, str):
                    depth = len(PurePosixPath(uri.path_in_repo).parts)
                    return Readable(LocalFileSystem(), held, str(Path(held).parents[depth - 1]))
        return Readable(fs, path, None)

    def pinned(self) -> Store:
        """This object at the commit its revision names now, where it is a Hub repository's file at a
        branch or a tag, which a later commit moves (a file at a commit is one version by its URL,
        `pinned_by_url`), read directly or through a transport cache over the Hub, which it keeps in front;
        this object itself on any other store, and at a commit already."""
        fs, path = self.resolve()
        hub = backing(fs)
        if not is_filesystem(hub, "hf") or pinned_by_url(fs, path):
            return self
        # At the Hub, its transport chain kept in front (`blockcache::hf://...@main/...` is read at the commit
        # through the same cache): a chain's last link is the store's own URL (row 13554), its scheme the
        # Hub filesystem it names, a storage profile's with its credential among them (`privatehub://`,
        # `_profile`; row 13709).
        chain, _, last = self.url.rpartition("::")
        # Its scheme as it is written, the Hub's own where its storage options name the filesystem.
        scheme = last.split("://", 1)[0] if "://" in last else "hf"
        return replace(self, url=f"{chain}::" * bool(chain) + f"{scheme}://" + _hub_commit(hub, path)[1])

    def cached(self) -> Store:
        if self.url.startswith("dewcache::"):
            return self
        options = dict(self.storage_options or {})
        transport = options.pop("dewcache", {})
        # Each link of the chain keeps the options fsspec gives it (`fsspec.core._un_chain`: a protocol's
        # own under its name, the unscoped ones its first link's), each under its protocol's name once
        # Dew's mirror leads the chain, as fsspec reads them there.
        from fsspec.core import _un_chain

        links = {protocol: kwargs for _, protocol, kwargs in _un_chain(self.url, options)}
        return Store("dewcache::" + self.url, {**links, "dewcache": transport},
                     idle_seconds=self.idle_seconds)

    def child(self, path: str) -> Store:
        # One rule for every path read from outside (`dew._files.inside`): a URL's `scheme:` is a drive's.
        path = path.rstrip("/")
        if not inside(path):
            raise ValueError(f"storage child must stay inside its root: {path!r}")
        return replace(self, url=self.url.rstrip("/") + "/" + path)

    def describe(self) -> Mapping[str, object]:
        fs = backing(self.resolve()[0])
        # A local path is where this host mounted the data, not how it is reached.
        settings: dict[str, object] = (
            {"protocol": fs.protocol} if local(fs) else {"url": self.url, "protocol": fs.protocol})
        if is_filesystem(fs, "s3"):
            settings.update(
                endpoint=fs.client_kwargs.get("endpoint_url") or fs.endpoint_url,
                region=fs.client_kwargs.get("region_name"),
            )
        return settings

    def read(self) -> bytes:
        fs, path = self.resolve()
        return fs.cat_file(path)

    def size(self) -> int:
        fs, path = self.resolve()
        size = fs.size(path)
        if not isinstance(size, int):
            raise ValueError(f"source {self.url} does not declare its byte size")
        return size

    def write(self, payload: bytes) -> None:
        """Write `payload` here whole, replacing what was. A local file is replaced, not
        rewritten in place: a rewrite truncates it first, and a reader that mapped it, a
        store's document index say, faults (SIGBUS) on any page past the cut until the
        write ends. An object store replaces an object whole already."""
        fs, path = self.resolve()
        fs.makedirs(fs._parent(path), exist_ok=True)
        if not local(fs):
            fs.pipe_file(path, payload)
            return
        write_atomically(path, payload)

    def verified(self, payload: bytes) -> dict[str, JSON]:
        """Write `payload` here where nothing is, and read it back as written: its size and digest, and
        on a remote store the version it holds it at (`held_at`), to which a read of it is held
        (`dew.data.declared.Declared`)."""
        self.put_if_absent(payload)
        return self.held_at(object_info(payload))

    def held_at(self, written: ObjectInfo | None = None) -> dict[str, JSON]:
        """This object's size and digest, read in one request with the version its store holds it at
        (`get_versioned`, named by `STORED`, on a remote store), refused unless they are `written`'s
        where given."""
        held = self.get_versioned()
        found = object_info(held.data)
        if written is not None:
            matching(found, written, self.url)
        _, _, scheme = self._backend()
        facts: dict[str, JSON] = {"bytes": found["bytes"], "sha256": found["sha256"]}
        if scheme in STORED:
            facts["stored"] = {STORED[scheme]: held.version}
        return facts

    def checked(self, committed: Mapping[str, object]) -> bytes:
        """This object's bytes, refused unless they are the size and digest `committed` states."""
        payload = self.read()
        matching(object_info(payload), committed, self.url)
        return payload

    @property
    def remote(self) -> bool:
        """Whether this object lives behind a network service, where a failed write may pass and a
        retry is worth making; this host's disk and memory fail for reasons a retry keeps."""
        return self._backend()[2] not in ("file", "memory")

    def put_immutable(self, payload: bytes, retries: int = 0) -> str:
        """Create this object from `payload`, or accept the byte-identical
        object an earlier attempt created, and return the stored version.

        Other bytes already at the URL are refused with a ValueError. An object
        this call created that reads back otherwise is an OSError: at once on a
        store that states its writes are read back at once (`READ_AFTER_WRITE`),
        and on any other after it is read again up to `retries` times, a longer
        wait before each, as such a store states nothing of when a write is
        read. A failed transfer raises at once, after the transport's own
        retries (s3fs's, gcsfs's, huggingface_hub's).
        """
        try:
            self.put_if_absent(payload)
        except PreconditionFailed:
            created = False
        else:
            created = True
        _, _, scheme = self._backend()
        for attempt in range(1 if scheme in READ_AFTER_WRITE else retries + 1):
            if attempt:
                time.sleep(min(0.25 * 2 ** (attempt - 1), 10))
            found = self.get_versioned()
            if found.data == payload:
                return found.version
            if not created:
                raise ValueError(f"an immutable object already holds other bytes: {self.url}")
        raise OSError(f"uploaded object did not verify: {self.url}")

    def _backend(self) -> tuple[AbstractFileSystem, str, str]:
        fs, path = self.resolve()
        fs = backing(fs)
        if issubclass(type(fs), ConditionalWrites):
            return fs, path, "conditional"
        if local(fs):
            return fs, path, "file"
        if in_memory(fs):
            return fs, path, "memory"
        for scheme in ("s3", "gs", "gcs", "hf"):
            if scheme in _protocols(fs):
                return fs, path, scheme
        raise ValueError(f"conditional publication is unavailable for {self.url}")

    @contextlib.contextmanager
    def _locked(self, path: str, scheme: str) -> Iterator[None]:
        if scheme == "memory":
            with _MEMORY_LOCK:
                yield
        else:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with FileLock(path + ".cas.lock"):
                yield

    def get_versioned(self) -> Versioned:
        fs, path, scheme = self._backend()
        if scheme in ("file", "memory"):
            with self._locked(path, scheme):
                payload = fs.cat_file(path)
                return Versioned(payload, hashlib.sha256(payload).hexdigest())
        if scheme == "conditional":
            version = str(fs.ukey(path))
            payload = fs.cat_file(path)
            if str(fs.ukey(path)) != version:
                raise OSError(f"{self.url} changed while it was read")
            return Versioned(payload, version)
        if is_filesystem(fs, "s3"):
            from fsspec.asyn import sync

            loop = fs.loop
            if loop is None:
                raise ValueError("Dew storage needs synchronous S3 filesystem options")
            bucket, key, _ = fs.split_path(path)
            # The filesystem's own request: its configured request settings (an SSE-C key) and its
            # error translation (a missing object raises FileNotFoundError) apply.
            response = fs.call_s3("get_object", Bucket=bucket, Key=key)

            async def read_body() -> bytes:
                async with response["Body"] as body:
                    return await body.read()

            return Versioned(sync(loop, read_body), response["ETag"])
        if is_filesystem(fs, "gs"):
            bucket, key, _ = fs.split_path(path)
            while True:
                # The object's generation from its own metadata (`objects.get`, never the filesystem's
                # cached listing, which may predate another writer's object), then its bytes at that
                # generation (`alt=media&generation=`): one version, by the JSON API's documented reads.
                # One replaced between them, gone from a bucket keeping no versions, is read again.
                generation = str(fs.call("GET", "b/{}/o/{}", bucket, key, json_out=True)["generation"])
                with contextlib.suppress(FileNotFoundError):
                    _, payload = fs.call("GET", fs.url(path), generation=generation)
                    return Versioned(payload, generation)
        if not is_filesystem(fs, "hf"):
            raise ValueError(f"conditional publication is unavailable for {self.url}")
        version, pinned = _hub_commit(fs, path)
        return Versioned(fs.cat_file(pinned), version)

    def publishes(self) -> bool | None:
        """Whether `put_if_absent` and `put_if_match` run here: on every store `_backend` names but a zonal
        GCS bucket, which reads through the JSON API their uploads go by but writes over gRPC alone (Rapid
        storage's supported tools), as gcsfs reads its bucket's layout (`_bucket_layout`, where its
        filesystem reads zonal buckets); None where that lookup failed (gcsfs's UNKNOWN, which it asks
        again later)."""
        try:
            fs, path, _ = self._backend()
        except ValueError:
            return False
        if not is_filesystem(fs, "gs"):
            return True
        layout = _bucket_layout(fs, fs.split_path(path)[0])
        return None if layout == "UNKNOWN" else layout != "ZONAL_HIERARCHICAL"

    def put_if_absent(self, payload: bytes) -> str:
        return self._put(payload, None)

    def put_if_match(self, payload: bytes, version: str) -> str:
        return self._put(payload, version)

    def _put(self, payload: bytes, version: str | None) -> str:
        fs, path, scheme = self._backend()
        if scheme in ("file", "memory"):
            reservation = (
                self.retention.reserve(Path(path), len(payload))
                if self.retention is not None
                else contextlib.nullcontext()
            )
            with reservation, self._locked(path, scheme):
                previous = hashlib.sha256(fs.cat_file(path)).hexdigest() if fs.exists(path) else None
                if previous != version:
                    raise PreconditionFailed(self.url)
                if scheme == "file":
                    write_atomically(path, payload)
                else:
                    fs.pipe_file(path, payload)
                return hashlib.sha256(payload).hexdigest()
        if isinstance(fs, ConditionalWrites):
            try:
                return fs.put_conditional(path, payload, version)
            except FileExistsError as error:
                raise PreconditionFailed(self.url) from error
        if is_filesystem(fs, "s3"):
            from botocore.exceptions import ClientError

            if fs.loop is None:
                raise ValueError("Dew storage needs synchronous S3 filesystem options")
            bucket, key, _ = fs.split_path(path)
            # Through s3fs's own call, which adds the profile's arguments (its server-side encryption,
            # a KMS key, SSE-C) and its bucket's regional client, as every other write of it does.
            try:
                outcome = fs.call_s3("put_object", Bucket=bucket, Key=key, Body=payload,
                                     **({"IfNoneMatch": "*"} if version is None else {"IfMatch": version}))
            except OSError as error:
                # s3fs translates the refused condition; botocore's answer stays the error's cause.
                cause = error.__cause__
                if isinstance(cause, ClientError) and cause.response.get(
                        "ResponseMetadata", {}).get("HTTPStatusCode") in (409, 412):
                    raise PreconditionFailed(self.url) from error
                raise
            fs.invalidate_cache()
            return outcome["ETag"]
        if is_filesystem(fs, "gs"):
            bucket, key, _ = fs.split_path(path)
            # The JSON API's upload root beside the API root the filesystem reads (`base`).
            location = fs.base.removesuffix("storage/v1/")
            endpoint = f"{location}upload/storage/v1/b/{urllib.parse.quote(bucket, safe='')}/o"
            try:
                outcome = fs.call(
                    "POST",
                    endpoint,
                    uploadType="media",
                    name=key,
                    ifGenerationMatch="0" if version is None else version,
                    data=payload,
                    headers={"Content-Type": "application/octet-stream"},
                    json_out=True,
                )
            except FileExistsError as error:
                raise PreconditionFailed(self.url) from error
            fs.invalidate_cache()
            return str(outcome["generation"])
        from huggingface_hub import CommitOperationAdd
        from huggingface_hub.errors import HfHubHTTPError

        if not is_filesystem(fs, "hf"):
            raise ValueError(f"conditional publication is unavailable for {self.url}")
        resolved, api = hub_repository(
            fs, path, f"conditional HF publication needs a repository object URL: {self.url}")
        # The caller's parent where it names one (its compare-and-swap's), else the revision's head now.
        parent = version or hub_head(api, resolved)
        if parent is None:
            raise ValueError(f"HF publication has no parent commit at {self.url}")
        pinned = f"{resolved.repo_type}s/{resolved.repo_id}@{parent}/{resolved.path_in_repo}"
        if version is None and fs.exists(pinned):
            raise PreconditionFailed(self.url)
        try:
            outcome = api.create_commit(
                repo_id=resolved.repo_id,
                repo_type=resolved.repo_type,
                revision=resolved.revision,
                parent_commit=parent,
                commit_message="Publish data artifact",
                operations=[CommitOperationAdd(resolved.path_in_repo, payload)],
            )
        except HfHubHTTPError as error:
            if error.response.status_code in (409, 412):
                raise PreconditionFailed(self.url) from error
            raise
        return outcome.oid


def _bucket_layout(fs: AbstractFileSystem, bucket: str) -> str | None:
    """The layout gcsfs reads of `bucket` (`ExtendedGcsFileSystem._lookup_bucket_type`'s name:
    ZONAL_HIERARCHICAL, HIERARCHICAL, NON_HIERARCHICAL, or UNKNOWN where its lookup failed), the boundary to
    that private lookup; None where `fs` reads no zonal bucket (gcsfs's extension off)."""
    lookup = getattr(fs, "_sync_lookup_bucket_type", None)
    return None if lookup is None else lookup(bucket).name


def hub_repository(fs: HfFileSystem, path: str, refused: str
                   ) -> tuple[HfFileSystemResolvedRepositoryPath, HfApi]:
    """`path`'s Hub repository as `fs` resolves it, and a client of `fs`'s own endpoint and token (`HfApi`),
    the one place a store, a sink and a publication reach a repository by (row 14125's endpoint among
    them); refused with `refused` where `path` names none (a bucket's)."""
    from huggingface_hub import HfApi
    from huggingface_hub.hf_file_system import HfFileSystemResolvedRepositoryPath

    resolved = fs.resolve_path(path)
    if not isinstance(resolved, HfFileSystemResolvedRepositoryPath):
        raise ValueError(refused)
    return resolved, HfApi(endpoint=fs.endpoint, token=fs.token)


def hub_head(api: HfApi, resolved: HfFileSystemResolvedRepositoryPath) -> str | None:
    """The commit `resolved`'s revision names now, read afresh from the Hub (`HfApi.repo_info`)."""
    return api.repo_info(resolved.repo_id, repo_type=resolved.repo_type, revision=resolved.revision).sha


def _hub_commit(fs: HfFileSystem, path: str) -> tuple[str, str]:
    """The commit the revision of `path`, a Hub repository's file, names now, and the file's path at it."""
    resolved, api = hub_repository(fs, path, f"a Hub object at a commit needs a repository file's URL: hf://{path}")
    version = hub_head(api, resolved)
    if version is None:
        raise ValueError(f"Hub source hf://{path} did not resolve to a commit")
    return version, f"{resolved.repo_type}s/{resolved.repo_id}@{version}/{resolved.path_in_repo}"


@functools.cache
def _registered() -> None:
    """Register the profiles the storage config names (DEW_STORAGE_CONFIG, else storage.toml in Dew's
    configuration directory, `dew._cache.dew_config_dir`) with fsspec, once, as the first store
    resolves: the configuration is read where it is first used, so a broken one fails that store,
    not the import."""
    from dew._cache import dew_config_dir

    named = _environment.read("DEW_STORAGE_CONFIG")
    config = Path(named).expanduser() if named else dew_config_dir() / "storage.toml"
    if config.is_file():
        for name, values in tomllib.loads(config.read_text()).items():
            options = dict(values)
            base = options.pop("base")
            _profile(name, base, options)


class _Published:
    """The stores' conditional writes by object URL (`Store`'s `get_versioned`, `put_if_absent`,
    `put_if_match`, `publishes`) as the modules below the data layer read them (`dew._files.Publisher`)."""

    def versioned(self, url: str) -> tuple[bytes, str] | None:
        with contextlib.suppress(FileNotFoundError):
            held = Store(url).get_versioned()
            return held.data, held.version
        return None

    def published(self, url: str, payload: bytes, version: str | None) -> bool:
        store = Store(url)
        try:
            if version is None:
                store.put_if_absent(payload)
            else:
                store.put_if_match(payload, version)
        except PreconditionFailed:
            return False
        return True

    def publishes(self, url: str) -> bool | None:
        return Store(url).publishes()


published_by(_Published())
