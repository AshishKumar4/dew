"""Indexed files and checkpointable physical-shard readers over filesystem URLs."""

from __future__ import annotations

import collections
import contextlib
import csv
import hashlib
import io
import itertools
import json
import math
import mmap
import os
import posixpath
import re
import threading
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, BinaryIO, Literal, get_args
from urllib.parse import urlsplit

import grain.python as grain
import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.fs as pafs
import pyarrow.parquet as pq
from fsspec.spec import AbstractFileSystem
from fsspec.utils import infer_compression

from dew._records import integer, record, text
from dew.batch import Batch
from dew.data.dataset import Ranges, Records, closed
from dew.data.declared import Declared, HeldFile, mirrored
from dew.data.once import locked_cached_property
from dew.data.pipeline import Dataset
from dew.data.storage import (
    EXPORT_MANIFEST,
    Readable,
    Store,
    commit_export,
    content_version,
    in_memory,
    is_filesystem,
    local,
    object_info,
    on_gcs,
)

from .base import (
    MappedRows,
    Read,
    Shard,
    ShardManifest,
    ShardRows,
    _indexed_manifest,
    preparing,
    source_record,
    url_label,
)
from .index import ArrayIndex
from .iterator import _Stream

if TYPE_CHECKING:
    from gcsfs import GCSFileSystem
    from s3fs import S3FileSystem

type Format = Literal[
    "jsonl", "json", "text", "csv", "parquet", "arrow", "array_record", "files", "webdataset"
]


type SchemaFact = dict[str, tuple[str, ...]] | int | list[str] | None
"""A fact a raw store states (`Files._raw_facts`), None where it states none."""


def _format(url: str) -> Format:
    inferred = inferred_format(url)
    if inferred is None:
        raise ValueError(f"source {url!r} needs format=; a URL does not declare its record format")
    return inferred


_SUFFIXES: dict[Format, tuple[str, ...]] = {
    "jsonl": (".jsonl", ".jsonl.gz", ".jsonl.zst", ".jsonl.bz2", ".jsonl.xz"),
    "json": (".json", ".json.gz", ".json.zst", ".json.bz2", ".json.xz"),
    "text": (".txt",),
    "csv": (".csv",),
    "parquet": (".parquet",),
    "arrow": (".arrow", ".feather"),
    "array_record": (".array_record",),
    "webdataset": (".tar",),
}
"""The suffixes each record format's files carry, which a URL's format is inferred from and a
directory's files of a format are found by."""


FORMATS: tuple[Format, ...] = get_args(Format.__value__)


def declared_format(value: str, store: str) -> Format:
    """The record format `value` names, as a committed manifest and a native writer state it
    (`dew.data.sinks.Writer`): one of `FORMATS`, never read by a suffix, which "text",
    "webdataset" and "files" do not spell."""
    for kind in FORMATS:
        if value == kind:
            return kind
    raise ValueError(f"{store} declares record format {value!r}, none of {', '.join(FORMATS)}")


def inferred_format(url: str) -> Format | None:
    """The record format a URL's suffix declares, or None where it declares none: a directory's too,
    spelled with a trailing separator or without."""
    name = PurePosixPath(url).name.lower()
    return next((kind for kind, suffixes in _SUFFIXES.items() if name.endswith(suffixes)), None)


def _arrow_filesystem(fs: AbstractFileSystem) -> pafs.FileSystem:
    """Arrow's filesystem over `fs`: Arrow's own S3 or GCS client where it
    carries every setting `fs` reads with (`_native_s3`, `_native_gcs`), as
    it reads Parquet row groups 1.4x (S3) to 2.1x (GCS) faster than Arrow
    over fsspec does; Arrow over `fs` itself otherwise, which keeps them all."""
    if local(fs):
        return pafs.LocalFileSystem()
    if is_filesystem(fs, "s3") and _native_s3(fs):
        endpoint = urlsplit(fs.endpoint_url or fs.client_kwargs.get("endpoint_url") or "")
        # An anonymous s3fs keeps keys it does not sign with, which Arrow's client refuses beside anonymity.
        return pafs.S3FileSystem(
            access_key=None if fs.anon else fs.key,
            secret_key=None if fs.anon else fs.secret,
            session_token=None if fs.anon else fs.token,
            anonymous=fs.anon,
            region=fs.client_kwargs.get("region_name"),
            endpoint_override=endpoint.netloc or None,
            scheme=endpoint.scheme or ("https" if fs.use_ssl else "http"),
        )
    if is_filesystem(fs, "gs") and _native_gcs(fs):
        endpoint = urlsplit(fs.base)
        return pafs.GcsFileSystem(
            anonymous=fs.credentials.method == "anon",
            scheme=endpoint.scheme,
            endpoint_override=endpoint.netloc,
            project_id=fs.project,
            default_bucket_location=fs.default_location or "US",
        )
    return pafs.PyFileSystem(pafs.FSSpecHandler(fs))


def _native_s3(fs: S3FileSystem) -> bool:
    """Whether Arrow's S3 client carries every setting `fs` reads with: keys,
    anonymity, region, endpoint and TLS, and nothing it cannot express, such
    as a profile, a session (an injected one shows in the arguments fsspec
    records, as s3fs's own does not), botocore configuration, requester pays,
    extra request arguments or object versions."""
    return (not (fs.kwargs or fs.config_kwargs or fs.req_kw or fs.s3_additional_kwargs or fs.version_aware)
            and "session" not in fs.storage_options
            and set(fs.client_kwargs) <= {"region_name", "endpoint_url"})


def _native_gcs(fs: GCSFileSystem) -> bool:
    """Whether Arrow's GCS client carries every setting `fs` reads with:
    anonymity, or the default credentials at full access, the project and
    the endpoint, and nothing it cannot express, such as other credentials
    (the instance's own, forced), narrower scopes, requester pays,
    checksums, timeouts, session arguments or object versions."""
    return ((fs.credentials.method == "anon"
             or (fs.credentials.method == "google_default" and fs.credentials.access == "full_control"))
            and not (fs.requester_pays or fs.session_kwargs or fs.version_aware)
            and fs.consistency in (None, "none")
            and fs.requests_timeout is None and fs.timeout is None)


def export_place(path: str) -> str:
    """Where a committed export holds a file, its path without the directory its writer named by a
    nonce of its own (`dew.data.sinks.export`: `shards/<writer>/...`, `_dew_indexes/<writer>/...`):
    its partitions and its name stay, so two exports of the same rows place their files alike."""
    head, _, rest = path.partition("/")
    if head in ("shards", "_dew_indexes") and "/" in rest:
        return f"{head}/{rest.partition('/')[2]}"
    return path


def export_content(committed: Mapping[str, object]) -> Mapping[str, object]:
    """A committed export's manifest with each file where it is placed (`export_place`), not where
    its writer put it, so two exports of the same rows hold the same content, which the manifest's
    order, places, sizes and hashes say alike."""
    files = committed.get("files")
    if not isinstance(files, list) or not all(isinstance(entry, Mapping) for entry in files):
        raise ValueError("export manifest files must be a list of file entries")

    def placed(entry: Mapping[str, object]) -> Mapping[str, object]:
        """`entry` with its path, and its length index's, where the export places them."""
        return {key: (export_place(fact) if key == "path" and isinstance(fact, str)
                      else placed(fact) if key == "lengths" and isinstance(fact, Mapping) else fact)
                for key, fact in entry.items()}

    return {**committed, "files": [placed(entry) for entry in files]}


def _mount_root(paths: Sequence[str]) -> str:
    """The directory local `paths` share, a single file's own directory."""
    if not paths:
        return ""
    return posixpath.dirname(paths[0]) if len(set(paths)) == 1 else posixpath.commonpath(paths)


_FOOTER_THREADS = 32
"""The files whose footers a source reads at once to count its pieces (`Files._pieces`): footers are small
reads that wait on the store, so they overlap; 200 of FineWeb-Edu's Hub files' took 62 s one at a time
and 9 s 32 at a time (row 2402)."""

_FOOTERS_HELD = 4
"""The files whose parsed footers a process keeps for reading their row groups (`_Footers`): a reader reads
a file's row groups one after another, so the file it reads and the few its interleave holds open."""


class _Footers:
    """The files a process read its pieces of last, each a fragment holding its parsed footer, so the
    row groups read one after another of one file read its footer once (`_FOOTERS_HELD`). Each process
    makes its own: a pickled source carries none."""

    def __init__(self) -> None:
        self._held: dict[int, ds.ParquetFileFragment] = {}
        self._lock = threading.Lock()

    def __reduce__(self):
        return _Footers, ()

    def fragment(self, source: Files, number: int) -> ds.ParquetFileFragment:
        """File `number` of `source`, its footer read."""
        with self._lock:
            held = self._held.pop(number, None)
            if held is not None:
                self._held[number] = held
                return held
        listed = source._listed_files[number]
        opened = listed.format.make_fragment(listed.path, listed.filesystem,
                                             partition_expression=listed.partition_expression)
        opened.ensure_complete_metadata()
        with self._lock:
            self._held[number] = opened
            while len(self._held) > _FOOTERS_HELD:
                del self._held[next(iter(self._held))]
        return opened


def _open_lines(opened: BinaryIO, path: str):
    """The bytes of `opened`, the binary file at `path`, decompressed as its name says, by fsspec's
    reader of its compression (zstd's, a stream reader)."""
    compression = infer_compression(path.lower())
    if compression is None:
        return opened
    if compression == "zstd":
        from zstandard import ZstdDecompressor

        return io.BufferedReader(ZstdDecompressor().stream_reader(opened))
    from fsspec.compression import compr

    # fsspec's registry of readers, which its own opens apply, the ones an application registers among them.
    reader = next((each for name, each in compr.items() if name == compression), None)
    if reader is None:
        raise ValueError(f"{path} is compressed as {compression}, which fsspec has no reader of")
    return reader(opened, mode="rb")


class _DeclaredHandler(pafs.FSSpecHandler):
    """Arrow over `fs`, reading each file its producer declared (`declared`, by Arrow's path) as
    declared (`Declared`): held to the version its store published it at, or checked."""

    def __init__(self, fs: AbstractFileSystem, declared: Mapping[str, Declared]):
        super().__init__(fs)
        self.declared = dict(declared)

    def __eq__(self, other) -> bool:
        return isinstance(other, _DeclaredHandler) and self.fs == other.fs and self.declared == other.declared

    def __hash__(self) -> int:
        return hash(self.fs)

    def open_input_file(self, path: str) -> pa.NativeFile:
        if path not in self.declared:
            return super().open_input_file(path)
        # Each read one request: Arrow plans and coalesces its own.
        opened = self.declared[path].unbuffered()
        if local(self.fs) and os.path.exists(descriptor := f"/proc/self/fd/{opened.fileno()}"):
            # A local file checked as it opened, read by Arrow's own reader of the descriptor checked.
            with opened:
                return pa.OSFile(descriptor)
        return pa.PythonFile(opened, mode="r")

    def open_input_stream(self, path: str) -> pa.NativeFile:
        return self.open_input_file(path)


def _record_starts(file: BinaryIO, size: int, parts: int, kind: Format) -> list[int]:
    """Where at most `parts` parts of a `kind` line file of `size` bytes start, each at a record
    (a line; a JSON line that is not blank, as `_lines` reads them), in order and distinct: part
    `k` at the first record at or after the even cut `size * k / parts`, or after the record the
    part before it starts at where that is further on. A record longer than the cuts apart (a
    10,000-character first line, say) moves the cuts it holds on to the records after it rather
    than onto one another. Where that leaves the last cuts no record after them (a long last
    record), the parts before them split at the records they hold after their first, one from
    each part in turn. So a file has as many parts as it holds records, up to `parts`, and a file
    of none (empty, or JSON lines all blank) has none."""
    starts: list[int] = []
    for part in range(parts):
        cut = size * part // parts
        at = _record_start(file, cut if not starts else max(cut, starts[-1] + 1), kind)
        if at >= size:
            break
        starts.append(at)
    walks = list(itertools.pairwise([*starts, size]))
    while len(starts) < parts and walks:
        walked = []
        for start, stop in walks:
            if len(starts) == parts:
                break
            at = _record_start(file, start + 1, kind)
            if at < stop:
                starts.append(at)
                walked.append((at, stop))
        walks = walked
    return sorted(starts)


def _record_start(file: BinaryIO, offset: int, kind: Format) -> int:
    """Where the first record of a `kind` line file that starts at `offset` or after it starts: the
    next line start, past blank lines in JSON lines, which hold no record."""
    at = _line_start(file, offset)
    file.seek(at)
    while kind == "jsonl" and (line := file.readline()) and not line.strip():
        at = file.tell()
    return at


_SCAN_BYTES = 1 << 20
"""The bytes a search for a line start reads at a time (`_line_start`), so a record of any length is
passed over in bounded memory."""


def _line_start(file: BinaryIO, offset: int, stop: int | None = None) -> int:
    """Where the first line that starts at `offset` or after it starts in `file`, its end where none
    does: a range of a file's bytes reads the lines that start in it. With `stop`, the search reads
    no byte at or past it and gives `stop` where no line starts before it, so a range's reader
    passes over a long record's bytes within its own range alone, a chunk at a time."""
    if not offset:
        return 0
    file.seek(offset - 1)
    at = offset - 1
    while stop is None or at < stop - 1:
        chunk = file.read(_SCAN_BYTES if stop is None else min(_SCAN_BYTES, stop - 1 - at))
        if not chunk:
            return at
        found = chunk.find(b"\n")
        if found >= 0:
            return at + found + 1
        at += len(chunk)
    return stop


def _seek_lines(file: BinaryIO, offset: int) -> None:
    if file.seekable():
        file.seek(offset)
        return
    while file.tell() < offset:
        if not file.read(min(offset - file.tell(), 2**20)):
            raise ValueError("file reader position exceeds its decompressed stream")


_EXPORTING = re.compile(r"(^|/)shards/[0-9a-f]{32}/")
"""Where an export's writer puts its files before its manifest commits them (`dew.data.sinks.export`'s
`shards/<writer>`), which a directory's raw discovery refuses (row 9015)."""


_PREPARED: set[str] = set()
"""What this process's preparation of files wrote, by its storage's own name for it (`_prepared`): each
offset index (`Files.provision`) and each ArrayRecord export's root (its manifest), which another store of
those files read before states none of (`Files._stale`)."""


def _prepared(url: str, options: Mapping[str, object] | None) -> str:
    """`url` as its storage names it (`Store.resolve`, the filesystem's own URL of its path), which every
    spelling of it shares: a local file's path and its file:// URL alike."""
    fs, path = Store(url, options).resolve()
    return fs.unstrip_protocol(path)


@dataclass(frozen=True)
class Files(Dataset):
    """Files at URLs, with producer indexes or explicit provisioning for text.

    Parquet partitions are discovered with Arrow's Hive partitioning. A
    predicate runs within each streamed fragment; indexed predicates need
    a provisioned accepted-row index and are refused here. `columns`
    selects the fields of every format's rows.

    CSV is parsed by Python's `csv` module under the process's field size
    limit, 128 KiB a field by default; a source with longer fields reads
    once its caller raises `csv.field_size_limit`.

    `suffixes` keeps the files whose names end in one of them, any case, with
    or without the dot, as the store lists them when it is read: a directory's
    media, not the lists and notes beside it (`dew.data.video.media`).
    """

    url: str | tuple[str, ...]
    format: Format | None = None
    index: str | None = None
    columns: tuple[str, ...] | None = None
    where: ds.Expression | None = None
    partitioning: str | None = "hive"
    shard_bytes: int = 64 * 2**20
    storage_options: Mapping[str, object] | None = field(default=None, compare=False, repr=False)
    spark: bool = False
    file_info: Mapping[str, Mapping[str, object]] | None = None
    suffixes: tuple[str, ...] | None = None

    @cached_property
    def declared(self) -> Mapping[str, Mapping[str, object]]:
        if self.file_info is not None:
            return self.file_info
        committed = self.committed
        if committed is None:
            return {}
        entries = committed["files"]
        if not isinstance(entries, list):
            raise ValueError("export manifest files must be a list")
        return {self._root.child(entry["path"]).url: entry for entry in entries}

    @cached_property
    def _declared_objects(self) -> Mapping[str, Declared]:
        """Each file its producer declared, read as declared (`Declared`): held to the version its
        store published it at, or checked against its digest, so a file replaced under its declaration
        is refused where it is read rather than read under it (row 1871)."""
        # Its data files: an offset index it declares is read by `ArrayIndex`, checked by its digest there.
        return {url: Declared(Store(url, self.storage_options), self.declared[url])
                for url in self.paths if url in self.declared}

    def _declared_index(self, url: str) -> Declared | None:
        """The offset index at `url` as its producer declared it, where the declaration holds a read of it
        to something (`Declared`: a digest or its store's version); an index stated by its size alone is
        read as its store holds it, its records' bounds checked as each is read (`_IndexedLines`)."""
        stated = self.declared.get(url)
        if stated is None or not ({"sha256", "stored", "ETag"} & set(stated)):
            return None
        return Declared(Store(url, self.storage_options), stated)

    def _opened(self, url: str) -> BinaryIO:
        """A binary file of `url`'s bytes: as its producer declared them where one did
        (`_declared_objects`), else as its store holds them (`Store.readable`)."""
        if url in self._declared_objects:
            return self._declared_objects[url].open()
        fs, path, _ = Store(url, self.storage_options).readable()
        return fs.open(path, "rb")

    def _header(self, url: str) -> Mapping[str, object]:
        if url in self.declared:
            stated = self.declared[url]
            return {"name": url, "size": stated["bytes"], **stated}
        fs, path = Store(url, self.storage_options).resolve()
        return fs.info(path)

    @cached_property
    def kind(self) -> Format:
        if self.committed is not None:
            declared = declared_format(text(self.committed["format"], "export format"),
                                       f"committed export {self.url!r}")
            if self.format is not None and self.format != declared:
                raise ValueError(f"source {self.url!r} declares format={declared}, not {self.format}")
            return declared
        return self.format or _format(self.url if isinstance(self.url, str) else self.url[0])

    @cached_property
    def _root(self) -> Store:
        """Where an export's manifest and the files it lists are read: its URL, and for an export on a Hub
        repository's branch the commit the branch names as its manifest is first read (`Store.pinned`), so
        every file is read at the commit its manifest was, though the branch moves on."""
        named = Store(str(self.url), self.storage_options)
        if self.file_info is not None or not isinstance(self.url, str):
            return named
        fs, path = named.child(EXPORT_MANIFEST).resolve()
        return named.pinned() if fs.exists(path) else named

    @cached_property
    def committed(self) -> Mapping[str, object] | None:
        if self.file_info is not None or not isinstance(self.url, str):
            return None
        store = self._root.child(EXPORT_MANIFEST)
        fs, path = store.resolve()
        if not fs.exists(path):
            return None
        try:
            manifest = json.loads(fs.cat_file(path))
        except ValueError as error:
            raise ValueError(f"committed export manifest is corrupt: {store.url}") from error
        if not isinstance(manifest, dict) or manifest.get("schema") != 1:
            raise ValueError(f"committed export manifest has an unknown schema: {store.url}")
        # The manifest is written before its success marker (`commit_export`): a Spark reader takes it
        # only once the marker is there (row 9015).
        marker, at = self._root.child("_SUCCESS").resolve()
        if self.spark and not marker.exists(at):
            raise ValueError(f"Spark source {self.url!r} is uncommitted: its manifest is there, _SUCCESS is "
                             "missing")
        return manifest

    @cached_property
    def paths(self) -> tuple[str, ...]:
        kept = self._kept(self._listed)
        if not kept and self.committed is None:
            raise FileNotFoundError(f"source {self.url!r} matched no {self.kind} files")
        return kept

    def _kept(self, paths: Sequence[str]) -> tuple[str, ...]:
        """`paths` whose names end in one of `suffixes`, all of them where it names none."""
        if self.suffixes is None:
            return tuple(paths)
        # A name's whole end, as every suffix here is read (`kind_of`): a compressed format's two parts
        # (`jsonl.gz`) included.
        wanted = tuple("." + suffix.lower().removeprefix(".") for suffix in self.suffixes)
        return tuple(path for path in paths if path.lower().endswith(wanted))

    @cached_property
    def _listed(self) -> tuple[str, ...]:
        """The files the store names, the published facts' or a committed manifest's, else those its
        URL lists, none where it lists none."""
        if self.file_info is not None:
            urls = (self.url,) if isinstance(self.url, str) else self.url
            missing = [url for url in urls if url not in self.file_info]
            if missing:
                raise ValueError(f"published source facts do not name {missing[0]}")
            return urls
        if self.committed is not None:
            root = self._root
            entries = self.committed["files"]
            if not isinstance(entries, list):
                raise ValueError(f"export manifest has invalid files at {self.url}")
            return tuple(root.child(str(entry["path"])).url for entry in entries)
        urls = (self.url,) if isinstance(self.url, str) else self.url
        found = []
        for url in urls:
            fs, path = Store(url, self.storage_options).resolve()
            if self.spark and not fs.exists(path.rstrip("/") + "/_SUCCESS"):
                raise ValueError(f"Spark source {url!r} is uncommitted: _SUCCESS is missing")
            if any(character in path for character in "*?["):
                names = sorted(fs.glob(path))
            elif fs.isdir(path):
                names = sorted(
                    name
                    for name in fs.find(path)
                    if self.kind not in ("parquet", "arrow")
                    or not any(part.startswith(("_", ".")) for part in PurePosixPath(name[len(path) :]).parts)
                )
                # An export's root holding its shards (`_EXPORTING`), refused where it commits no manifest.
                roots = sorted({path.rstrip("/") + name[len(path):][:cut.start()] for name in names
                                if (cut := _EXPORTING.search(name[len(path):])) is not None})
                unread = [root for root in roots if not fs.exists(f"{root.rstrip('/')}/{EXPORT_MANIFEST}")]
                if unread:
                    raise ValueError(f"source {url!r} holds the shards of an export at {unread[0]!r} that "
                                     "commits none: it is still writing or its writer stopped; read it once "
                                     "it commits")
                if self.kind != "files":
                    names = [name for name in names if name.lower().endswith(_SUFFIXES[self.kind])]
            else:
                names = [path]
            found.extend(fs.unstrip_protocol(name) for name in names if fs.isfile(name))
        return tuple(found)

    def label(self) -> str:
        return url_label(self.url if isinstance(self.url, str) else self.url[0])

    def describe(self) -> str:
        return f"files:{self.kind}:{self.url}"

    def fingerprint(self) -> Mapping[str, object]:
        if _PREPARED and self._stale():
            self._reacquired()
        return self._snapshot

    @property
    def _indexes(self) -> tuple[str, ...]:
        if self.kind not in ("jsonl", "text", "csv"):
            return ()
        return (self.index,) if self.index else tuple(self._index_url(url) for url in self.paths)

    @cached_property
    def _resolved(self) -> tuple[tuple[str, AbstractFileSystem, str], ...]:
        """Each file and length index, by URL, with the filesystem and path it resolves to."""
        return tuple((url, *Store(url, self.storage_options).resolve())
                     for url in (*self.paths, *self._indexes))

    @cached_property
    def _places(self) -> Mapping[str, str]:
        """Each file's place, by URL, which the files' fingerprint and their shards' ids name it by: where
        a committed export places it (`export_place`), a local copy's path under the files' common
        directory, so hosts that mounted one dataset at different paths name it alike, else its URL. A
        catalog of files (`format="files"`), whose records are their URLs, is named by its URLs."""
        root = _mount_root([path for _, fs, path in self._resolved if local(fs)])
        places = self._export_places
        return {url: places.get(url) or (posixpath.relpath(path, root) if local(fs) and self.kind != "files"
                                         else url)
                for url, fs, path in self._resolved}

    def _shard_id(self, number: int, url: str, start: int) -> str:
        """The id of the shard of the file at `url`, number `number` among the files, that starts at
        `start`: the file's place (`_places`), which two files of an export may share once their
        writers' directories are left out, and its number, which tells them apart."""
        return f"{self._places[url]}#{number}:{start}"

    @cached_property
    def _file_facts(self) -> tuple[tuple[str, Mapping[str, object]], ...]:
        files = []
        indexed = set(self._indexes)
        # Local copies are named by their place (`_places`) and their content.
        for url, fs, path in self._resolved:
            if url in indexed and not self._present(url):
                continue
            metadata = self._header(url)
            version = (
                metadata.get("sha256")
                or metadata.get("ETag")
                or metadata.get("etag")
                or metadata.get("generation")
            )
            if local(fs):
                # A copy on this host's disk is named by what it holds, which its producer's
                # declaration, where it states one, must describe.
                size = integer(fs.info(path)["size"], "size")
                version = content_version(fs, path, size)
                stated = self.declared.get(url, {})
                if stated.get("bytes", size) != size or stated.get("sha256", version) != version:
                    raise ValueError(
                        f"{url} declares {stated.get('bytes')} bytes (sha256 {stated.get('sha256')}), but "
                        f"the file holds {size} (sha256 {version}): the store's metadata is stale")
                metadata = {**metadata, "size": size}
            elif version is None:
                version = fs.ukey(path)
            files.append(
                (url, {
                    "uri": self._places[url],
                    "bytes": metadata["size"],
                    "version": version,
                })
            )
        return tuple(files)

    @property
    def _read_options(self) -> Mapping[str, object]:
        """The options that decide which rows and shards a read of the files makes."""
        return {"columns": self.columns, "where": str(self.where), "shard_bytes": self.shard_bytes}

    @cached_property
    def _snapshot(self) -> Mapping[str, object]:
        return {
            "store": self.kind,
            "files": [metadata for _, metadata in self._file_facts],
            **self._read_options,
            "partitioning": self.partitioning,
            "manifest": None
            if self.committed is None
            else hashlib.sha256(
                json.dumps(export_content(self.committed), sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest(),
            # How an export is reached is its root's; its files are under its writer's own names.
            "transport": Store(str(self.url) if self.committed is not None else self.paths[0],
                               self.storage_options).describe() if self.paths else {},
        }

    @cached_property
    def _export_places(self) -> Mapping[str, str]:
        """Each file of a committed export, and each length index beside one, by URL: where the export
        places it (`export_place`); none for other files."""
        if self.committed is None:
            return {}
        root = self._root
        entries = self.committed["files"]
        if not isinstance(entries, list):
            raise ValueError(f"export manifest has invalid files at {self.url}")
        named = [entry for entry in entries if isinstance(entry, Mapping)]
        lengths = [entry["lengths"] for entry in named if isinstance(entry.get("lengths"), Mapping)]
        return {root.child(str(entry["path"])).url: export_place(str(entry["path"]))
                for entry in (*named, *lengths)}

    def supports(self, read: Read) -> bool:
        # Facts taken before this process prepared its files are none of what it reads now (`_stale`): an
        # export's manifest read as none would be committed again.
        if _PREPARED and self._stale():
            self._reacquired()
        if read != "indexed" or self.kind == "files":
            return True
        if self.kind == "array_record":
            if self.committed is not None:
                return True
            for url in self.paths:
                fs, _ = Store(url, self.storage_options).resolve()
                # ArrayRecord's own reader opens a local path or a GCS URL, and a shard its producer
                # declared from a checked copy on this host (`ArrayRecords.reader`, `Declared.leased`;
                # row 9052).
                if not (local(fs) or on_gcs(fs) or url in self.declared):
                    return False
            return True
        if self.where is not None:
            return False
        if self.kind in ("arrow", "parquet"):
            return True
        if self.kind in ("webdataset", "json"):
            return False
        # Found once, kept: an index provisioned since a miss is looked for again (`provision` clears it).
        if self.__dict__.get("indexes_present"):
            return True
        if not all(self._present(url) for url in self._indexes):
            return False
        # Facts taken before they were found state none (another store of these files provisioned them):
        # taken again, as a run started over the indexed files takes them.
        if self._stale(set(self._indexes)):
            self._reacquired()
        self.__dict__["indexes_present"] = True
        return True

    def _stale(self, indexes: set[str] | None = None) -> bool:
        """Whether facts it holds were taken before its files were prepared, stating none of what the
        preparation wrote: offset `indexes` it found (`supports`), or by default those of its files and its
        export's manifest this process's preparation wrote since (`_PREPARED`: another store of these files
        provisioned them, a later phase's copy of a file an earlier phase indexes, its corpus keyed before).
        Its files' facts (`_file_facts`, which hold each index found) and what it states of itself
        (`_metadata`, its rows as an index counts them) name an index; a manifest read as none (`committed`)
        names no export."""
        if indexes is None:
            if (self.__dict__.get("committed", False) is None and isinstance(self.url, str)
                    and _prepared(self.url, self.storage_options) in _PREPARED):
                return True
            if "_file_facts" not in self.__dict__ and "_metadata" not in self.__dict__:
                return False
            indexes = {url for url in self._indexes if _prepared(url, self.storage_options) in _PREPARED}
        facts, stated = self.__dict__.get("_file_facts"), self.__dict__.get("_metadata")
        return bool(indexes) and ((facts is not None and not indexes <= {url for url, _ in facts})
                                  or (stated is not None and "rows" not in stated))

    def _reacquired(self) -> None:
        """Every fact it took of its files (each cached property: their listing, manifest, declarations,
        places, facts and identity), and its offset indexes' presence, taken again when next read: its
        files' preparation moved them (`provision`, `_stale`)."""
        for name in {name for kind in type(self).__mro__ for name, member in vars(kind).items()
                     if isinstance(member, cached_property)} | {"indexes_present", "_file_counts"}:
            self.__dict__.pop(name, None)

    def _present(self, url: str) -> bool:
        """Whether the index at `url` exists: stated by the files' producer,
        or found in its store, which reads an unreachable store as holding
        none (`exists`), as the Hub offline is."""
        if url in self.declared:
            return True
        fs, path = Store(url, self.storage_options).resolve()
        return fs.exists(path)

    @staticmethod
    def _index_url(url: str) -> str:
        if infer_compression(url.lower()) is not None:
            return url + ".index.npy"
        return url.rsplit(".", 1)[0] + ".index.npy"

    def can_provision(self, read: Read) -> bool:
        return (read == "indexed" and self.where is None
                and self.kind in ("array_record", "jsonl", "text", "csv"))

    def preparation_bytes(self) -> int:
        """The files' bytes, which an offset index or an ArrayRecord's count reads whole."""
        return sum(integer(self._header(url)["size"], "file bytes") for url in self.paths)

    def provision(self) -> Files:
        if self.kind == "array_record":
            return self._provision_arrayrecord()
        if self.kind not in ("jsonl", "text", "csv"):
            raise ValueError(f"{self.describe()} has no provisionable offset index")
        preparing(self, self.preparation_bytes(), "an offset index beside each file")
        for url in self.paths:
            with _open_lines(self._opened(url), url) as file:
                names = _header(file) if self.kind == "csv" else None
                offsets = [(0, start, size) for _, start, size in _lines(self.kind, file, names)]
            encoded = io.BytesIO()
            np.save(
                encoded,
                np.array(offsets, dtype=[("shard", "<u4"), ("offset", "<u8"), ("bytes", "<u8")]),
                allow_pickle=False,
            )
            Store(self._index_url(url), self.storage_options).write(encoded.getvalue())
            _PREPARED.add(_prepared(self._index_url(url), self.storage_options))
        self._reacquired()
        return self

    def _provision_arrayrecord(self) -> Files:
        from .records import ArrayRecords

        if not isinstance(self.url, str) or any(mark in self.url for mark in "*?["):
            raise ValueError("ArrayRecord provisioning needs one directory URL")
        root = Store(self.url, self.storage_options)
        fs, directory = root.resolve()
        if not fs.isdir(directory):
            raise ValueError("ArrayRecord provisioning needs its containing directory URL")
        files = []
        for url in self.paths:
            filesystem, path = Store(url, self.storage_options).resolve()
            opened = ArrayRecords((url,), self.storage_options)
            try:
                count = len(opened)
                with mirrored(Store(url, self.storage_options)) as reader:
                    digest = object_info(reader)["sha256"]
            finally:
                opened.close()
            files.append(
                {
                    "path": path[len(directory) :].lstrip("/"),
                    "rows": count,
                    "bytes": filesystem.size(path),
                    "sha256": digest,
                }
            )
        commit_export(root, format="array_record", codec=None, rows=sum(entry["rows"] for entry in files),
                      files=files)
        _PREPARED.add(_prepared(str(self.url), self.storage_options))
        self._reacquired()
        return self

    def records(self, read: Read) -> Records:
        if not self.supports(read):
            raise FileNotFoundError(
                f"{self.describe()} cannot read {read}; provision its offset or accepted "
                "index with dew data provision, or choose read='streamed'"
            )
        if not self.paths:
            return ()
        if self.kind == "files":
            return self._projected(_Paths(self.paths))
        if read == "memory" and self.kind != "array_record":
            # Each shard as its reader reads it: an Arrow file or a Parquet one's row groups as `where`
            # filters them, a file's lines; each file's footer read as its rows are.
            shards = self.manifest().shards
            return tuple(row for shard in shards for row in self._read_shard(shard))
        if self.kind in ("parquet", "arrow"):
            rows = _ArrowRecords(self)
        elif self.kind == "array_record":
            from .records import ArrayRecords

            committed = self.committed
            counts = self._declared_rows()
            rows = ArrayRecords(
                self.paths,
                self.storage_options,
                record_codec=committed is not None and committed.get("codec") == 1,
                counts=counts,
                declared=tuple(self._declared_objects.get(url) for url in self.paths),
            )
        else:
            rows = _IndexedLines(self)
        projected = self._projected(rows)
        if read != "memory":
            return projected
        try:
            return tuple(projected[index] for index in range(len(projected)))
        finally:
            closed(projected)

    def _projected(self, rows: Records) -> Records:
        """`rows` cut to `columns`, which an Arrow source's own reader selects: each row checked to
        hold them (`_Columns`), then projected to exactly those fields (`Fields`)."""
        if self.columns is None or self.kind in ("parquet", "arrow"):
            return rows
        return _Projected(rows, _Columns(self.columns, self.describe()))
    @cached_property
    def _arrow_files(self) -> tuple[pafs.FileSystem, tuple[str, ...], Mapping[str, str], str | None]:
        """Where Arrow reads the files (`Store.readable`), one filesystem for all of them; each
        path Arrow reads's name where the file is; and, where Arrow reads copies, the directory
        partitions are discovered under, so a copy's location adds none: a Hub dataset's files
        read from huggingface_hub's cache where it holds every one, and from the Hub otherwise."""
        stores = [Store(url, self.storage_options) for url in self.paths]
        located = [store.readable() for store in stores]
        # Some of a Hub dataset's files in huggingface_hub's cache, on this host's disk, and some not.
        if len({local(place.fs) for place in located}) > 1:
            located = [Readable(*store.resolve(), None) for store in stores]
        declared = {url: self._declared_objects[url] for url in self.paths if url in self._declared_objects}
        if declared and not self._versioned:
            # Arrow opens each declared file through Dew's reads of it, checked as it opens or held to its
            # version where Arrow's own client is not the store's.
            filesystem = pafs.PyFileSystem(_DeclaredHandler(located[0].fs, {
                place.path: declared[url] for place, url in zip(located, self.paths, strict=True)
                if url in declared}))
        else:
            filesystem = _arrow_filesystem(located[0].fs)
        paths = tuple(filesystem.normalize_path(place.path) for place in located)
        names = dict(zip(paths, self.paths, strict=True))
        roots = [place.root for place in located if place.root is not None]
        base = posixpath.commonpath(roots) if len(roots) == len(located) else None
        return filesystem, paths, names, base

    @cached_property
    def _versioned(self) -> Mapping[str, Declared]:
        """The declared files Arrow reads through its own S3 or GCS client, by URL, each held to the
        version its store published it at by reads of that version around Arrow's (`_versions_held`):
        where every file is declared at a version, and Arrow's client of their store carries every setting
        it reads with (`_arrow_filesystem`), as it reads row groups 1.4x (S3) to 2.1x (GCS) faster than
        Dew's reads; none otherwise, Arrow reading through Dew's (`_DeclaredHandler`)."""
        declared = self._declared_objects
        if not self.paths or any(url not in declared or declared[url].stored is None for url in self.paths):
            return {}
        fs, _ = Store(self.paths[0], self.storage_options).resolve()
        native = not isinstance(_arrow_filesystem(fs), pafs.PyFileSystem) and not local(fs)
        return {url: declared[url] for url in self.paths} if native else {}

    @contextlib.contextmanager
    def _versions_held(self, urls: Iterable[str]) -> Iterator[None]:
        """Arrow's reads within of the files at `urls` held to the versions their store published them at,
        where Arrow reads them through its own client (`_versioned`): each still at it before and after
        (`Declared.still_held`), refused (`Replaced`) where it moved."""
        held = [self._versioned[url] for url in urls if url in self._versioned]
        for declared in held:
            declared.still_held()
        yield
        for declared in held:
            declared.still_held()

    def _shard_name(self, path: str) -> str:
        """The place of the file Arrow reads at `path` (`_places`), whichever copy Arrow reads it from
        (`_arrow_files`), which its shards' ids are made of."""
        return self._places[self._arrow_files[2][path]]

    def _read_files(self) -> tuple[str, ...]:
        """The names of the files its dataset reads, in its order, each its shard's (`_shard_name`), read off
        the paths Arrow reads with no dataset built."""
        return tuple(self._shard_name(path) for path in (self._arrow_files[1] if self.paths else ()))

    @cached_property
    def arrow(self) -> ds.Dataset:
        filesystem, paths, _, base = self._arrow_files
        # Its schema read off its files' footers.
        with self._versions_held(self.paths):
            return ds.dataset(
                list(paths),
                filesystem=filesystem,
                format="ipc" if self.kind == "arrow" else "parquet",
                partitioning=self.partitioning,
                partition_base_dir=base,
            )

    @cached_property
    def _listed_files(self) -> tuple[ds.FileFragment, ...]:
        """The files Arrow reads, each a fragment with the partition its path places it in, none of their
        footers read."""
        if not self.paths:
            return ()
        with self._versions_held(self.paths):
            return tuple(self.arrow.get_fragments())

    @cached_property
    def _footers(self) -> _Footers:
        return _Footers()

    @cached_property
    def _pieces(self) -> _Pieces:
        """The pieces a read takes of the files: each Parquet row group, or each Arrow file whole, with its
        rows. Each Parquet file's footer is read for its row groups' counts alone, the files' at once, and
        none kept: FineWeb-Edu's default configuration holds 1.8 million row groups in 2410 files, whose
        row groups' fragments held 9 MB a file (row 2402)."""
        listed = self._listed_files
        if self.kind != "parquet":
            rows = [fragment.count_rows() for fragment in listed]
            return _Pieces(np.arange(len(listed), dtype=np.int32), np.zeros(len(listed), np.int32),
                           np.asarray(rows, np.int64))
        with self._versions_held(self.paths), ThreadPoolExecutor(
                min(_FOOTER_THREADS, max(1, len(listed)))) as reads:
            counts = [np.zeros(0, np.int64), *reads.map(_group_rows, listed)]
        return _Pieces(np.repeat(np.arange(-1, len(listed), dtype=np.int32), [len(each) for each in counts]),
                       np.concatenate([np.arange(len(each), dtype=np.int32) for each in counts]),
                       np.concatenate(counts))

    def _fragment_table(self, fragment: ds.Fragment) -> pa.Table:
        """`fragment`'s rows as this store reads them, its schema, columns and filter, its file held at
        its version through the read (`_versions_held`): a row group's (`_ParquetRows`) and a piece's
        (`_ArrowFragment`) alike."""
        held = (self._arrow_files[2][fragment.path],) if self._versioned else ()
        # Kept once its file is found at its version after the read too, as the hold ends.
        with self._versions_held(held):
            return fragment.to_table(schema=self.arrow.schema,
                                     columns=list(self.columns) if self.columns is not None else None,
                                     filter=self.where)

    def _piece(self, index: int) -> ds.Fragment:
        """Piece `index` of the files (`_pieces`) as a fragment Arrow reads: a Parquet row group of its file,
        whose footer this process holds while it reads the file (`_Footers`), or an Arrow file."""
        number, group = int(self._pieces.files[index]), int(self._pieces.groups[index])
        if self.kind != "parquet":
            return self._listed_files[number]
        return self._footers.fragment(self, number).subset(row_group_ids=[group])

    def positioned_manifest(self) -> ShardManifest:
        """Its shards for a stream that numbers its rows (`dew.data.sources.base.stream_manifest`): a text
        store's records as its offset index lists them (`records`' indexed read), each row at its index
        there, in fixed ranges of whole records each stating its rows; its own shards (`manifest`) where it
        holds no such index, or reads its records otherwise (row 9051: its byte ranges state no rows, which
        a positioned stream needs).
        Its index, its producer's or one `provision` wrote, is what its indexed read reads, so both reads
        number the same records alike."""
        if (self.kind not in ("jsonl", "text", "csv") or self.where is not None or not self.paths
                or any(infer_compression(url.lower()) for url in self.paths) or not self.supports("indexed")):
            return self.manifest()
        # Named by its files' places (`_places`), which every host that mounted them anywhere names alike, as
        # a digest of them, of one length however many files it holds.
        places = "\n".join(self._places[url] for url in self.paths)
        # Counted by one read of its index, closed (`_indexed_rows`), which the manifest is cut by.
        count = self._indexed_rows() or 0
        # Fixed ranges of whole records, of about `shard_bytes` each and at least `PARTS` of them where it
        # holds as many records, which no count of readers or workers cuts otherwise, so every read keys its
        # fill and replays a published one by the same shards (row 11637: one shard cut by the count of
        # readers asking named parts no other topology's fill found). A position saved over a store cut
        # otherwise is refused by its shards, as any store cut anew is (`ShardManifest`'s `shards` fact).
        # Rounded down by `PARTS`, so a store of as many records holds as many shards at the least (row
        # 11637's review: 65 records of two rows a shard were 33).
        rows = max(1, min(-(-count * self.shard_bytes // max(self.preparation_bytes(), 1)),
                          count // self.PARTS))
        return _indexed_manifest(self, f"places:{hashlib.sha256(places.encode()).hexdigest()[:16]}", rows,
                                 count=count, subdivides=True)

    PARTS = 64
    """The fewest shards a positioned stream's store is cut into where it holds as many records
    (`positioned_manifest`), so as many readers and workers read it at once."""

    def manifest(self) -> ShardManifest:
        """The files' shards, each named by its file's place (`_places`) and where in it it starts, so a fill
        keyed by a shard's rows finds them wherever the files are mounted: a Parquet store's its files
        (`_by_file`), an Arrow store's its record batches."""
        if self.kind == "parquet":
            return self._by_file()
        shards = []
        if self.kind == "arrow":
            pieces = self._pieces
            names = [self._shard_name(fragment.path) for fragment in self._listed_files]
            for number in range(len(pieces.rows)):
                rows = None if self.where is not None else int(pieces.rows[number])
                name = names[pieces.files[number]]
                shards.append(Shard(f"{name}:{number}", name, number, number + 1, rows))
        elif self.kind == "array_record":
            shards.extend(Shard(self._shard_id(number, url, 0), url) for number, url in enumerate(self.paths))
        else:
            for number, url in enumerate(self.paths):
                size = integer(self._header(url)["size"], "file bytes")
                if infer_compression(url.lower()) is not None:
                    # Compressed bytes cannot be cut at logical record offsets.
                    shards.append(Shard(self._shard_id(number, url, 0), url))
                    continue
                step = self.shard_bytes if self.kind in ("jsonl", "text") else max(size, 1)
                if step < 1:
                    raise ValueError("file shard_bytes must be positive")
                # Equal ranges of at least `step` bytes, so no range is a short tail a record ending
                # in it covers whole: a range holds a record's start unless a record is longer than
                # it, which its reader refuses (`_LineIterator`).
                # An empty file holds no range.
                parts = max(1, size // step) if size else 0
                cuts = [size * part // parts for part in range(parts + 1)] if parts else []
                shards.extend(Shard(self._shard_id(number, url, start), url, start, stop)
                              for start, stop in itertools.pairwise(cuts))
        divisible = self.kind in ("jsonl", "text") and not any(
            infer_compression(url.lower()) for url in self.paths)
        return ShardManifest(tuple(shards), _FileShards(self), self._subdivided if divisible else None)

    def _by_file(self) -> ShardManifest:
        """A Parquet store's files as its shards, each read row group by row
        group as its reader reaches them, its footer read as it opens (`_ParquetRows`): no footer read before
        the first record, where its row groups as shards read every file's first (FineWeb-Edu's default
        configuration's 2410, 196 s: row 4131), as Grain's and `datasets`' Parquet streams read file by file.
        Each file's rows are counted from its footer where a read needs them (`ShardManifest.sized`), unless
        `where` filters them, and its row groups are its shards where readers and workers outnumber its
        files (`_row_groups`)."""
        # Named by the files Arrow reads, its dataset unbuilt and its schema unread (row 9009: a compile
        # building the dataset read every file's).
        shards = tuple(Shard(name, name, number) for number, name in enumerate(self._read_files()))
        return ShardManifest(shards, self._read_shard, self._row_groups,
                             counted=None if self.where is not None else self._file_rows, fixed_parts=True)

    def _row_groups(self, count: int) -> tuple[Shard, ...]:
        """A Parquet store's row groups as its shards, read by more readers and workers (`count`) than its
        files (`_by_file`): every file's footer read, each row group a shard of its rows (`_pieces`), as many
        as the store holds, which `count` past them refuses (`dew.data.shards`)."""
        pieces = self._pieces
        names = [self._shard_name(fragment.path) for fragment in self._listed_files]
        return tuple(Shard(f"{names[pieces.files[number]]}:{number}", names[pieces.files[number]], number,
                           number + 1, None if self.where is not None else int(pieces.rows[number]))
                     for number in range(len(pieces.rows)))

    def _file_rows(self, reads: int) -> tuple[int, ...]:
        """The rows of each of a Parquet store's files, read once for the store: from its row groups' counts
        where a read counted them (`_pieces`), else from its footers, `reads` read at once (a read's
        `Loading.threads`), kept for every read after (`sized`'s callers: a bound, a placed read, a pass's
        count, a publication)."""
        held = self.__dict__.get("_file_counts")
        if held is not None:
            return held
        listed = self._listed_files
        if "_pieces" in self.__dict__:
            counts = np.bincount(self._pieces.files, weights=self._pieces.rows, minlength=len(listed))
            held = tuple(int(count) for count in counts)
        else:
            with self._versions_held(self.paths), ThreadPoolExecutor(
                    min(max(reads, 1), max(1, len(listed)))) as pool:
                held = tuple(int(groups.sum()) for groups in pool.map(_group_rows, listed))
        self.__dict__["_file_counts"] = held
        return held

    def _subdivided(self, count: int) -> tuple[Shard, ...]:
        """The JSON-lines or text files cut into `count` parts, for a streamed read with more
        readers and workers than its shards (`ShardManifest.subdivide`), as Hadoop splits a text
        file: each file a share of the parts by its bytes, each part the records that start from
        its cut on (`_record_starts`), so each part holds a record and a reader or worker given
        one reads. A file of fewer records than its share keeps a part for each and hands the rest
        to the files that hold more, by their bytes, and a file of none (blank JSON lines) takes no
        part; a store of fewer records than parts is refused."""
        sizes = [integer(self._header(url)["size"], "file bytes") for url in self.paths]
        parts = {number: 1 for number, size in enumerate(sizes) if size}
        starts: dict[int, list[int]] = {}
        out: set[int] = set()
        while True:
            short, open_files = count - sum(parts.values()), [number for number in parts if number not in out]
            if short > 0 and open_files:
                total = sum(sizes[number] for number in open_files)
                shares = {number: short * sizes[number] / total for number in open_files}
                for number, share in shares.items():
                    parts[number] += math.floor(share)
                for number in sorted(open_files, key=lambda held: math.floor(shares[held]) - shares[held]):
                    if sum(parts.values()) >= count:
                        break
                    parts[number] += 1
            planned = [number for number in parts if len(starts.get(number, ())) != parts[number]]
            if not planned:
                break
            for number in planned:
                with _open_lines(self._opened(self.paths[number]), self.paths[number]) as file:
                    starts[number] = _record_starts(file, sizes[number], parts[number], self.kind)
                if len(starts[number]) < parts[number]:
                    out.add(number)
                    parts[number] = len(starts[number])
        shards = []
        for number, held in sorted(starts.items()):
            url = self.paths[number]
            shards.extend(Shard(self._shard_id(number, url, start), url, start, stop)
                          for start, stop in itertools.pairwise([*held, sizes[number]]))
        if len(shards) < count:
            raise ValueError(f"{self.describe()} holds {len(shards)} records for {count} readers × workers; "
                             "read it with fewer")
        return tuple(shards)

    def _read_shard(self, shard: Shard, options: grain.ReadOptions | None = None) -> grain.IterDataset:
        if self.kind == "parquet" and shard.stop is None:
            # A file (`_by_file`), where a row group is a piece of the files (`_pieces`).
            return _Stream(_ParquetRows, self, shard.start)
        if self.kind in ("parquet", "arrow"):
            return grain.MapDataset.source(_ArrowFragment(self, shard.start)).to_iter_dataset(options)
        rows = self._shard_rows(shard, options)
        return rows if self.columns is None else rows.map(_Columns(self.columns, self.describe()))

    def _by_index(self, shard: Shard) -> ShardRows | None:
        """`shard`'s records by index as its stream gives them (`ShardRows`), where that stream reads the
        lines of a file this host's own disk holds, uncompressed and stated by no producer: its records'
        offsets found as far as they are asked (`_ShardLines`), its columns projected as the stream projects
        them. None for any other shard, which is read as a stream alone."""
        if (self.kind not in ("jsonl", "text") or self.where is not None
                or shard.uri in self._declared_objects):
            return None
        path = next((path for url, fs, path in self._resolved[:len(self.paths)]
                     if url == shard.uri and local(fs)), None)
        if path is None or infer_compression(shard.uri.lower()) is not None:
            return None
        rows = _ShardLines(self.kind, path, shard)
        if self.columns is None:
            return rows
        return MappedRows(rows, _Columns(self.columns, self.describe()))

    def _shard_rows(self, shard: Shard, options: grain.ReadOptions | None) -> grain.IterDataset:
        if self.kind == "array_record":
            from .records import ArrayRecords

            return grain.MapDataset.source(
                ArrayRecords(
                    (shard.uri,),
                    self.storage_options,
                    record_codec=self.committed is not None and self.committed.get("codec") == 1,
                    declared=(self._declared_objects.get(shard.uri),),
                )
            ).to_iter_dataset(options)
        if self.kind == "webdataset":
            from .webdataset import TarRows

            return TarRows(shard.uri, self.storage_options, self._declared_objects.get(shard.uri))
        if self.kind == "files":
            return grain.MapDataset.source(_Paths((shard.uri,))).to_iter_dataset(options)
        return _Stream(_json_records if self.kind == "json" else _LineIterator, self, shard)

    def locality(self) -> tuple[tuple[int, ...], bool]:
        remote = False
        for url in self.paths:
            fs, _ = Store(url, self.storage_options).resolve()
            remote |= not (local(fs) or in_memory(fs))
        if self.kind in ("parquet", "arrow") and self.where is None:
            return tuple(int(rows) for rows in self._pieces.rows), remote
        if self.kind in ("jsonl", "text", "csv") and self.supports("indexed"):
            with contextlib.closing(_IndexedLines(self)) as indexed:
                if self.index is None:
                    return tuple(len(table) for table in indexed.tables), remote
                # The index's records each name their file's shard, in whichever unsigned type it wrote.
                counts = np.bincount(indexed.tables[0]["shard"], minlength=len(self.paths))[: len(self.paths)]
                return tuple(int(count) for count in counts), remote
        if self.kind == "array_record" and self.committed is not None:
            return self._declared_rows() or (), remote
        if self.kind == "files":
            return tuple(1 for _ in self.paths), remote
        return (), remote

    def _declared_rows(self) -> tuple[int, ...] | None:
        if self.committed is None:
            return None
        entries = self.committed["files"]
        if not isinstance(entries, list):
            raise ValueError("export manifest files must be a list")
        return tuple(integer(record(entry, "export file")["rows"], "export shard rows") for entry in entries)

    def order_fingerprints(self) -> Mapping[str, str]:
        if self.kind not in ("jsonl", "text", "csv"):
            return {}
        if not self.supports("indexed"):
            return {}
        indexes = set(self._indexes)
        headers = [metadata for url, metadata in self._file_facts if url in indexes]
        return {"row_index": hashlib.sha256(json.dumps(headers, sort_keys=True).encode()).hexdigest()}

    def metadata(self) -> Mapping[str, object]:
        return self._metadata

    def asked(self, keys: frozenset[str]) -> Mapping[str, object]:
        """Those of its facts named by `keys` (`dew.data.sources.base.asked`): a raw Parquet or Arrow store
        reads only those asked (`_raw_facts`), opening no file for a fact it states none of
        (row 9009: a seeded streamed mix read every member's schema to check the tokenizer contract)."""
        if self.committed is None:
            facts = {key: read() for key, read in self._raw_facts().items() if key in keys}
            return {key: value for key, value in facts.items() if value is not None}
        return {key: value for key, value in self._metadata.items() if key in keys}

    def _raw_facts(self) -> dict[str, Callable[[], SchemaFact]]:
        """A raw store's facts, each by the read that states it, None where its store states none: the one
        place they are built (`_metadata`, `asked`), its names known with no file opened, a Parquet or Arrow
        store's from its schema, a text store's rows from its offset index (row 11638: a list of them
        beside the builder dropped a key it gained; its review: a text store's index opened for any)."""
        if self.kind in ("jsonl", "text", "csv"):
            return {"rows": self._indexed_rows}
        if self.kind == "files":
            return {"rows": lambda: len(self.paths)}
        if self.kind not in ("parquet", "arrow"):
            return {}

        def class_names() -> dict[str, tuple[str, ...]]:
            schema = self.arrow.schema.metadata or {}
            details = json.loads(schema[b"huggingface"]) if b"huggingface" in schema else {}
            features = details.get("info", {}).get("features", {})
            return {name: tuple(feature["names"]) for name, feature in features.items()
                    if isinstance(feature, Mapping) and feature.get("_type") == "ClassLabel"}

        def rows() -> int | None:
            # A Parquet store's rows a read counts from its files' footers where it needs them
            # (`ShardManifest.sized`), which no fact a store states is found by (row 4131).
            return int(self._pieces.rows.sum()) if self.where is None and self.kind == "arrow" else None

        def count_rules() -> list[str] | None:
            # Rows with no counted targets column hold no count of Dew's (`CountRule`).
            return None if "_dew_valid_targets" in self.arrow.schema.names else []

        return {"class_names": class_names, "rows": rows, "count_rules": count_rules}

    def stated(self) -> Mapping[str, object]:
        """What its committed manifest says, or a parquet or Arrow store's schema names (class
        names), no record read; files not here state nothing."""
        if self.committed is not None:
            return self._metadata
        if self.kind in ("parquet", "arrow") and self._kept(self._listed):
            return {"class_names": self._metadata.get("class_names", {})}
        return {}

    def committed_facts(self) -> Mapping[str, object]:
        """What its committed manifest says (`stated`), no record's file opened; none of files not committed
        (`dew.data.sources.base.committed_facts`)."""
        return self._metadata if self.committed is not None else {}

    @cached_property
    def _metadata(self) -> Mapping[str, object]:
        if self.committed is not None:
            metadata = self.committed.get("metadata", {})
            if not isinstance(metadata, Mapping):
                raise ValueError("export metadata must be a mapping")
            rules = {"count_rules": self.committed["count_rules"]} if "count_rules" in self.committed else {}
            return {**metadata, **rules, "rows": self.committed["rows"], "format": self.committed["format"]}
        facts = {key: read() for key, read in self._raw_facts().items()}
        return {key: value for key, value in facts.items() if value is not None}

    def _indexed_rows(self) -> int | None:
        """A text store's records as its offset index counts them, None where it holds no index."""
        if not self.supports("indexed"):
            return None
        with contextlib.closing(_IndexedLines(self)) as indexed:
            return len(indexed)

    def lengths(self) -> np.ndarray | None:
        if not self.paths:
            return None
        if self.kind in ("parquet", "arrow") and "length" in self.arrow.schema.names:
            with self._versions_held(self.paths):
                return self.arrow.to_table(columns=["length"])["length"].to_numpy()
        if self.index:
            # The index as the offset reader reads it (`ArrayIndex`), held to its producer's declaration;
            # its length column copied out before the index lets its file go (row 4144).
            index = ArrayIndex(self.index, self.storage_options, self._declared_index(self.index))
            try:
                names = index.values.dtype.names
                return np.array(index.values["length"]) if names and "length" in names else None
            finally:
                index.close()
        return None


@dataclass(frozen=True)
class _Columns:
    """A row that holds `columns`, as an Arrow reader's projection reads them: a row that is not a
    mapping, or lacks a column, is refused, naming the store. A missing row (`None`, which a store's
    records may hold) never reaches it: Grain's maps pass one on as it is."""

    columns: tuple[str, ...]
    described: str

    def __call__(self, row: Batch | bytes) -> Batch:
        if not isinstance(row, Mapping):
            raise ValueError(f"{self.described} reads {type(row).__name__} rows, which have no columns")
        try:
            return {key: row[key] for key in self.columns}
        except KeyError as error:
            missing = [key for key in self.columns if key not in row]
            raise ValueError(f"{self.described} has a row without the columns {missing}") from error


@dataclass(frozen=True)
class _Projected:
    rows: Records
    select: _Columns

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> Batch | None:
        row = self.rows[index]
        return None if row is None else self.select(row)

    def close(self) -> None:
        closed(self.rows)


@dataclass(frozen=True)
class _Paths:
    paths: Sequence[str]

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> Batch:
        return {"path": self.paths[index]}


@dataclass(frozen=True)
class _Pieces:
    """The pieces a read takes of a Parquet or Arrow source's files (`Files._pieces`), one entry each: its
    file's number, its row group's in the file, and its rows."""

    files: np.ndarray
    groups: np.ndarray
    rows: np.ndarray


def _group_rows(fragment: ds.FileFragment) -> np.ndarray:
    """The rows of each row group of the Parquet file `fragment` names, read off its footer alone."""
    with fragment.filesystem.open_input_file(fragment.path) as opened:
        footer = pq.read_metadata(opened)
    return np.asarray([footer.row_group(group).num_rows for group in range(footer.num_row_groups)], np.int64)


class _TableRows:
    """A table's rows as a read hands them on, one at a time, each value as Arrow spells it in Python
    (`pa.Table.to_pylist`'s): its columns held chunk by chunk as the read gave them, so a read of a few of
    its rows copies no column whole (row 19532); a list of numbers (a document's token ids) read off its
    chunk's buffer into NumPy's Python list of them, the numbers and their Python types Arrow's, where Arrow
    made a scalar of each (row 16800), and a list still, which a step extends as one (`row["ids"] + [eos]`,
    row 19534)."""

    def __init__(self, table: pa.Table):
        self.rows = table.num_rows
        # Its buffers and what reading a list column of numbers copies of them (`_listed`).
        self.bytes = table.nbytes + sum(map(_listed_bytes, table.columns))
        self._columns = {name: _column_values(column)
                         for name, column in zip(table.column_names, table.columns, strict=True)}

    def __getitem__(self, index: int) -> Batch:
        return {name: value(index) for name, value in self._columns.items()}


type _Value = Batch | list | str | bytes | int | float | bool | None
"""A row's value as `_TableRows` hands it on: Arrow's Python value of it."""


def _numbers_listed(kind: pa.DataType) -> bool:
    """Whether a column of `kind` is a list of integers or of 32- or 64-bit floats, read off its chunks'
    buffers (`_listed`)."""
    return (pa.types.is_list(kind) or pa.types.is_large_list(kind)) and (
        pa.types.is_integer(kind.value_type) or kind.value_type in (pa.float32(), pa.float64()))


def _listed_bytes(column: pa.ChunkedArray) -> int:
    """The bytes reading `column`'s rows copies of its chunks (`_listed`): a chunk holding a null number its
    numbers filled and its nulls' flags, one holding an absent list its lists' flags."""
    if not _numbers_listed(column.type):
        return 0
    return sum((chunk.values.nbytes + len(chunk.values) if chunk.values.null_count else 0)
               + (len(chunk) if chunk.null_count else 0) for chunk in column.chunks)


def _column_values(column: pa.ChunkedArray) -> Callable[[int], _Value]:
    """`column`'s value at a row (`_TableRows`) as Arrow spells it in Python: a list of integers or of 32- or
    64-bit floats off its chunk's buffer (`_listed`), the chunk's read prepared as a row of it is first
    read; any other value Arrow's own."""
    if not _numbers_listed(column.type):
        return lambda index: column[index].as_py()
    starts = np.cumsum([0, *(len(chunk) for chunk in column.chunks)])
    prepared: dict[int, Callable[[int], _Value]] = {}

    def value(index: int) -> _Value:
        chunk = int(np.searchsorted(starts, index, side="right")) - 1
        if chunk not in prepared:
            prepared[chunk] = _listed(column.chunk(chunk))
        return prepared[chunk](index - int(starts[chunk]))

    return value


def _listed(chunk: pa.ListArray | pa.LargeListArray) -> Callable[[int], _Value]:
    """A list column's `chunk`'s value at a row: its numbers' Python list off the chunk's buffer, a list that
    holds a null and an absent one (None) as Arrow spells them."""
    values, offsets = chunk.values, chunk.offsets.to_numpy()
    numbers = values.fill_null(0).to_numpy() if values.null_count else values.to_numpy()
    nulls = values.is_null().to_numpy(zero_copy_only=False) if values.null_count else None
    absent = chunk.is_null().to_numpy(zero_copy_only=False) if chunk.null_count else None

    def value(index: int) -> _Value:
        start, stop = offsets[index], offsets[index + 1]
        if (absent is not None and absent[index]) or (nulls is not None and nulls[start:stop].any()):
            return chunk[index].as_py()
        return numbers[start:stop].tolist()

    return value


class _ParquetRows(grain.DatasetIterator):
    """A Parquet file's rows in order, one row group's table held at a time, its footer read as it opens
    (`_Footers`), each row group read as `where` filters it; its position the row group it reads and the
    rows of it read, which a restore reads that row group again to go on from."""

    def __init__(self, source: Files, number: int):
        super().__init__()
        self.source, self.number = source, number
        self.fragment = source._footers.fragment(source, number)
        self.groups = self.fragment.num_row_groups
        self.group, self.row, self.table = 0, 0, None

    def __next__(self) -> Batch:
        while self.group < self.groups:
            if self.table is None:
                self.table = _TableRows(self._read(self.group))
            if self.row < self.table.rows:
                self.row += 1
                return self.table[self.row - 1]
            self.group, self.row, self.table = self.group + 1, 0, None
        raise StopIteration

    def _read(self, group: int) -> pa.Table:
        return self.source._fragment_table(self.fragment.subset(row_group_ids=[group]))

    def get_state(self) -> dict[str, int]:
        return {"group": self.group, "row": self.row}

    def set_state(self, state: Mapping[str, object]) -> None:
        try:
            group = integer(state.get("group"), "Parquet group")
            row = integer(state.get("row"), "Parquet row")
        except ValueError as error:
            raise ValueError(
                f"invalid Parquet file position {dict(state)!r} for file {self.number} of "
                f"{self.source.describe()}"
            ) from error
        if not 0 <= group <= self.groups or row < 0:
            raise ValueError(f"invalid Parquet file position {dict(state)!r} for file {self.number} of "
                             f"{self.source.describe()}")
        self.group, self.row, self.table = group, row, None


@dataclass(frozen=True)
class _ArrowFragment:
    source: Files
    index: int

    @locked_cached_property
    def table(self) -> _TableRows:
        return _TableRows(self.source._fragment_table(self.source._piece(self.index)))

    def __len__(self) -> int:
        return self.table.rows

    def __getitem__(self, index: int) -> Batch:
        return self.table[index]

    def __getstate__(self) -> Mapping[str, object]:
        return {"source": self.source, "index": self.index}


class _HeldTables:
    """The decoded tables of the pieces a process reads by index (`_ArrowRecords`), of every source it reads,
    the least lately read giving way once they outweigh its share (`concurrent.TABLES`, else half the
    memory the process may still take, `Host.current`): a whole-record shuffle reads each record from a
    piece of its own, which a process keeping one table decoded again for nearly every record (row 16800:
    81 row groups' tables for 90 shuffled conversations, a third of the read). Each entry is a source's
    piece by the source's read's own number (`_ArrowRecords.number`, unique across the processes that read
    it), so no source is held by it."""

    def __init__(self) -> None:
        self._held: collections.OrderedDict[tuple[int, int], _TableRows] = collections.OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        # The reads that ended (`retired`), their tables dropped at the next read under the lock: a collection
        # may end one inside `table`, its lock held by the very thread the collection runs in.
        self._retired: collections.deque[int] = collections.deque()

    def table(self, key: tuple[int, int], read: Callable[[], _TableRows]) -> _TableRows:
        """The table of `key`'s piece, held, or `read` now and held in its place."""
        with self._lock:
            self._dropped()
            held = self._held.get(key)
            if held is not None:
                self._held.move_to_end(key)
                return held
        # Decoded outside the lock: another thread's read of another piece goes on meanwhile.
        opened = read()
        with self._lock:
            if key not in self._held:
                self._held[key] = opened
                self._bytes += opened.bytes
            while self._bytes > _tables_share() and len(self._held) > 1:
                _, dropped = self._held.popitem(last=False)
                self._bytes -= dropped.bytes
            return self._held.get(key, opened)

    def retired(self, number: int) -> None:
        """The read numbered `number` has ended (`_ArrowRecords`): its tables leave now where the lock is
        free, else at the next read. It never waits on the lock, as a collection's finalizer may run it where
        the lock is held, by its own thread among others."""
        self._retired.append(number)
        if self._lock.acquire(blocking=False):
            try:
                self._dropped()
            finally:
                self._lock.release()

    def _dropped(self) -> None:
        """The tables of the reads that ended (`retired`) dropped, its lock held."""
        ended = set()
        while self._retired:
            ended.add(self._retired.popleft())
        if ended:
            for key in [key for key in self._held if key[0] in ended]:
                self._bytes -= self._held.pop(key).bytes


_TABLES = _HeldTables()
"""This process's decoded tables (`_HeldTables`), one budget over every source it reads by index."""



def _tables_share() -> int:
    """The bytes of decoded tables this process keeps (`_HeldTables`): its read's share
    (`concurrent.TABLES`), else half the memory it may still take (`dew.data.dataset.Host.current`)."""
    from dew.data import concurrent
    from dew.data.dataset import Host

    tables = concurrent.TABLES
    if tables is None:
        tables = Host.current().memory // 2
        concurrent.hold_tables(tables)
    return tables


class _ArrowRecords:
    def __init__(self, source: Files):
        self.source = source
        self.ranges = Ranges(tuple(int(rows) for rows in source._pieces.rows))
        # Its pieces' tables held by this number in each process reading it (`_HeldTables`): one no other
        # read takes, in the process that made it or in a worker it is handed to; dropped as it ends.
        self.number = int(uuid.uuid4())
        weakref.finalize(self, _TABLES.retired, self.number)

    def __len__(self) -> int:
        return len(self.ranges)

    def __getitem__(self, index: int) -> Batch:
        group, row = self.ranges.locate(index)
        return _TABLES.table((self.number, group), lambda: _TableRows(
            self.source._fragment_table(self.source._piece(group))))[row]


class _IndexedLines:
    def __init__(self, source: Files):
        from .records import ShardReaders

        self.source = source
        self.indexes = source._indexes
        self.index_files = tuple(
            ArrayIndex(url, source.storage_options, source._declared_index(url))
            for url in self.indexes
        )
        try:
            self.tables: tuple[np.ndarray, ...] = tuple(index.values for index in self.index_files)
        except BaseException:
            for index in self.index_files:
                index.close()
            raise
        self.ranges = Ranges(tuple(len(index) for index in self.tables))

        def held(url: str) -> HeldFile:
            return source._declared_objects[url].held()

        # Each declared file checked once, as a read first asks for it, and read from what was checked
        # while it is held, as many held as the reads' threads (`ShardReaders`).
        self.held = ShardReaders(held)

    def close(self) -> None:
        self.held.close()
        self.tables = ()
        for index in self.index_files:
            index.close()

    def __getstate__(self) -> Mapping[str, object]:
        return {"source": self.source}

    def __setstate__(self, state: Mapping[str, object]) -> None:
        source = state["source"]
        if not isinstance(source, Files):
            raise ValueError("invalid indexed file source state")
        self.__init__(source)

    @cached_property
    def fieldnames(self) -> tuple[tuple[str, ...], ...]:
        headers = []
        for url in self.source.paths:
            with _open_lines(self.source._opened(url), url) as file:
                headers.append(_header(file))
        return tuple(headers)

    def __len__(self) -> int:
        return len(self.ranges)

    def __getitem__(self, index: int) -> Batch:
        group, row = self.ranges.locate(index)
        entry = self.tables[group][row]
        shard = int(entry["shard"]) if self.source.index else group
        url = self.source.paths[shard]
        names = self.fieldnames[shard] if self.source.kind == "csv" else None
        offset = int(entry["offset"])
        declared = self.source._declared_objects.get(url)
        if infer_compression(url.lower()) is not None:
            with _open_lines(self.source._opened(url), url) as file:
                _seek_lines(file, offset)
                payload = file.read(int(entry["bytes"]))
        elif declared is not None:
            payload = self.held.read(url, slice(offset, offset + int(entry["bytes"])))
        else:
            fs, path, _ = Store(url, self.source.storage_options).readable()
            payload = fs.cat_file(path, start=offset, end=offset + int(entry["bytes"]))
        path = url
        held = [line for line, _, _ in _lines(self.source.kind, io.BytesIO(payload), names)]
        if len(held) != 1:
            raise ValueError(f"{self.source.describe()}'s index names {len(held)} records, not one, at byte "
                             f"{offset} of {path}: provision it again")
        return _decoded(self.source.kind, held[0])


def _header(file: BinaryIO) -> tuple[str, ...]:
    """A CSV file's field names, its first row, read from `file`, which is left past it."""
    return tuple(next(csv.reader(_CsvLines(file)), ()))


def _lines(kind: str, file: BinaryIO, names: Sequence[str] | None = None,
           stop: int | None = None) -> Iterator[tuple[bytes | dict[str, str], int, int]]:
    """Each record of a `kind` line file from `file`'s position, undecoded (`_decoded`), with where
    its bytes start and how many they are, until a record would start at `stop`: a CSV row of the
    fields `names` (its quoted newlines its own, so it is parsed to be found), a JSON line's bytes
    (blank lines skipped) or a text line's. The offsets an index provisions, an indexed read of one
    record's bytes and a stream all find records by it; only a read decodes them."""
    if kind == "csv":
        reader = csv.DictReader(_CsvLines(file), fieldnames=names)
        while stop is None or file.tell() < stop:
            start = file.tell()
            row = next(reader, None)
            if row is None:
                return
            yield row, start, file.tell() - start
        return
    while stop is None or file.tell() < stop:
        start = file.tell()
        line = file.readline()
        if not line:
            return
        if kind == "text" or line.strip():
            yield line, start, len(line)


def _decoded(kind: str, line: bytes | dict[str, str]) -> Batch:
    """The record a line `_lines` found holds: a CSV row as parsed, a JSON line's object or a text
    line's text."""
    if isinstance(line, dict):
        return line
    if kind == "text":
        return {"text": line.decode()}
    parsed = source_record(json.loads(line))
    if not isinstance(parsed, Mapping):
        raise TypeError(f"JSON record must have named fields, got {type(parsed).__name__}")
    return parsed

class _CsvLines(Iterator[str]):
    def __init__(self, file: BinaryIO):
        self.file = file

    def __next__(self) -> str:
        line = self.file.readline()
        if not line:
            raise StopIteration
        return line.decode()


@dataclass(frozen=True)
class _FileShards:
    """`Files`'s shard opener (`ShardManifest.reader`): a shard's records as a stream (`Files._read_shard`),
    and by index where its stream reads lines that can be read so (`Files._by_index`)."""

    source: Files

    def __call__(self, shard: Shard, options: grain.ReadOptions | None = None) -> grain.IterDataset:
        return self.source._read_shard(shard, options)

    def indexed(self, shard: Shard) -> ShardRows | None:
        return self.source._by_index(shard)


_SCANNED_BYTES = 1 << 24
"""The bytes of a file a shard's offsets are found in at a time (`_ShardLines`): a bound on what a search for
them holds beside its tables, a byte a byte of the file and eight bytes a line."""

_BLANK = np.frombuffer(b" \t\r\n\x0b\x0c", np.uint8)
"""The bytes Python's `bytes.strip` strips, which a JSON line of them alone is (`_lines`: it is no record)."""


class _ShardLines:
    """A line file's shard's records by index (`ShardRows`), as `_LineIterator` gives them: the lines that
    start in its byte range from the first whole one (`_line_start`), a JSON line of whitespace alone none,
    each decoded as the stream decodes it (`_decoded`). Its records' starts and ends are found a chunk at a
    time (`_SCANNED_BYTES`) only as far as a read asks (`rows`), sixteen bytes a record, the file mapped
    into memory while it is scanned alone; each record is read from the file as it is asked, so no shard
    holds its file open between reads, however many a window spans. Its iterator's position is the offset
    past the record it gave last, as the stream's (`_LineIterator.get_state`)."""

    def __init__(self, kind: str, path: str, shard: Shard):
        self.kind, self.shard, self.path = kind, shard, path
        self.size = os.stat(path).st_size
        self.stop = self.size if shard.stop is None else min(shard.stop, self.size)
        self.first = 0
        if shard.start and self.size:
            # The first line starting at the range's start or past it, as a stream finds it (`_line_start`).
            with self._mapped() as memory:
                found = memory.find(b"\n", shard.start - 1, self.stop - 1)
            self.first = self.stop if found < 0 else found + 1
        # Where the scan stands (no line starts in the bytes before it that it has not found), and the
        # records it found: their starts and ends, each end the offset past the line's newline, in buffers
        # grown as records are found, their first `count` entries found.
        self.scanned, self.count = self.first, 0
        self.starts = np.empty(0, np.uint64)
        self.ends = np.empty(0, np.uint64)

    @contextlib.contextmanager
    def _mapped(self) -> Iterator[mmap.mmap]:
        """The file mapped into memory for one scan, its descriptor and map let go after it."""
        with open(self.path, "rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as memory:
            yield memory

    def _held(self, starts: np.ndarray, ends: np.ndarray) -> None:
        """Keep `starts` and `ends` after the records found, their buffers doubled where they are full."""
        needed = self.count + len(starts)
        if needed > len(self.starts):
            size = max(needed, 2 * len(self.starts))
            self.starts = np.resize(self.starts, size)
            self.ends = np.resize(self.ends, size)
        self.starts[self.count:needed], self.ends[self.count:needed] = starts, ends
        self.count = needed

    def _scan(self, limit: int) -> None:
        """Find records until `limit` are found or the range holds no more, the file mapped while it does,
        and only where some are left to find."""
        if self.count >= limit or self.scanned >= self.stop:
            return
        with self._mapped() as memory:
            while self.count < limit and self.scanned < self.stop:
                starts, ends = self._chunk(memory)
                self._held(starts, ends)

    def _chunk(self, memory: mmap.mmap) -> tuple[np.ndarray, np.ndarray]:
        """The records starting in the next chunk of the range (`_SCANNED_BYTES`), as copies of `memory`'s
        bytes, so none holds the map past the scan."""
        chunk = np.frombuffer(memory, np.uint8, min(_SCANNED_BYTES, self.stop - self.scanned), self.scanned)
        try:
            # Each line starting in the chunk: where the scan stands, and past each newline but the last
            # byte of the range (which starts no line in it).
            newlines = np.flatnonzero(chunk == ord("\n")).astype(np.uint64) + np.uint64(self.scanned)
        finally:
            # No view of the map outlives the scan, whatever it raised, so the map closes.
            del chunk
        starts = np.concatenate([np.asarray([self.scanned], np.uint64), newlines + np.uint64(1)])
        starts = starts[starts < np.uint64(self.stop)]
        ends = np.empty_like(starts)
        ends[:len(newlines)] = newlines[:len(starts)] + np.uint64(1)
        if len(newlines) < len(starts):
            # The last line runs past the chunk: it ends at the next newline past it, or the file's end.
            found = memory.find(b"\n", int(starts[-1]))
            ends[-1] = len(memory) if found < 0 else found + 1
        self.scanned = int(ends[-1]) if len(ends) else self.stop
        if self.kind == "jsonl":
            # A line that opens with whitespace is no record where it holds nothing else.
            whole = np.frombuffer(memory, np.uint8)
            try:
                opening = np.isin(whole[starts.astype(np.int64)], _BLANK)
            finally:
                del whole
            kept = np.ones(len(starts), bool)
            for at in np.flatnonzero(opening):
                kept[at] = bool(memory[int(starts[at]):int(ends[at])].strip())
            starts, ends = starts[kept], ends[kept]
        return starts, ends

    def rows(self, limit: int) -> int:
        if self.size:
            self._scan(limit)
        return min(limit, self.count)

    def __getitem__(self, index: int) -> Batch:
        assert 0 <= index < self.count, index
        start, end = int(self.starts[index]), int(self.ends[index])
        with open(self.path, "rb") as file:
            file.seek(start)
            return _decoded(self.kind, file.read(end - start))

    def state_at(self, index: int) -> Mapping[str, object]:
        return {"offset": self.first if index == 0 else int(self.ends[index - 1])}

    def index_of(self, state: Mapping[str, object]) -> int:
        offset = integer(state.get("offset"), f"file offset for {self.shard.id}")
        if self.size and self.scanned < min(offset, self.stop):
            with self._mapped() as memory:
                while self.scanned < min(offset, self.stop):
                    self._held(*self._chunk(memory))
        return int(np.searchsorted(self.ends[:self.count], np.uint64(offset), side="right"))

    def close(self) -> None:
        self.starts = self.ends = np.empty(0, np.uint64)


class _LineIterator(grain.DatasetIterator):
    # Whether `file` is open: an iterator whose opening failed has nothing to close.
    _opened = False

    def __init__(self, source: Files, shard: Shard, kind: Format | None = None):
        super().__init__()
        self.source, self.shard, self.kind = source, shard, kind or source.kind
        self.compression = infer_compression(shard.uri.lower())
        self.file = _open_lines(source._opened(shard.uri), shard.uri)
        self._opened = True
        self.names = _header(self.file) if self.kind == "csv" else None
        if self.names is None and shard.start:
            # A range reads the records that start in it, each whole: one that a longer record runs
            # through starts none, which the range that record starts in reads (`_lines`), so it reads
            # none (row 1828).
            self.file.seek(_line_start(self.file, shard.start, shard.stop))
        self.records = _lines(self.kind, self.file, self.names, shard.stop)

    def __next__(self) -> Batch:
        line, _, _ = next(self.records)
        return _decoded(self.kind, line)

    def get_state(self) -> dict[str, int]:
        return {"offset": self.file.tell()}

    def set_state(self, state: Mapping[str, object]) -> None:
        offset = integer(state.get("offset"), f"file offset for {self.shard.id}")
        if offset < self.shard.start:
            raise ValueError(f"invalid file reader position for {self.shard.id}")
        if self.compression is not None:
            # Zstandard streams seek forward only; restoration starts from a fresh decoder.
            self.file.close()
            self.file = _open_lines(self.source._opened(self.shard.uri), self.shard.uri)
        _seek_lines(self.file, offset)
        # The records read on from the restored offset, after a pass that read them all too.
        self.records = _lines(self.kind, self.file, self.names, self.shard.stop)

    def close(self) -> None:
        if self._opened:
            self.file.close()


def _json_records(source: Files, shard: Shard) -> grain.DatasetIterator:
    """A JSON file's records, as `datasets` reads a JSON file: the items of the array it holds, read whole
    (`_JsonArray`), or else each line's object, as JSON lines (`_LineIterator`) (row 2402)."""
    with _open_lines(source._opened(shard.uri), shard.uri) as file:
        # The first byte of the value the file holds, past the whitespace before it.
        while (head := file.read(1)) and head.isspace():
            pass
        if head == b"[":
            return _JsonArray(json.loads(head + file.read()))
    return _LineIterator(source, shard, "jsonl")


class _JsonArray(grain.DatasetIterator):
    """The items of a JSON file's array, its position the items read."""

    def __init__(self, array: list[Batch]):
        super().__init__()
        self.array, self.read = array, 0

    def __next__(self) -> Batch:
        if self.read >= len(self.array):
            raise StopIteration
        row = source_record(self.array[self.read])
        if not isinstance(row, Mapping):
            raise TypeError(f"JSON record must have named fields, got {type(row).__name__}")
        self.read += 1
        return row

    def get_state(self) -> dict[str, int]:
        return {"read": self.read}

    def set_state(self, state: Mapping[str, object]) -> None:
        read = integer(state.get("read"), "JSON array items read")
        if not 0 <= read <= len(self.array):
            raise ValueError(f"invalid JSON array position {read} for {len(self.array)} records")
        self.read = read
