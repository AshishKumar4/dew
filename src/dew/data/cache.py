"""Write-through artifacts with per-input completions and conditional publication."""

from __future__ import annotations

import json
import logging
import operator
import os
import sqlite3
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Literal, TypedDict

import grain.python as grain
import numpy as np

from dew import _environment
from dew._builds import dew_cache_dir
from dew._records import integer
from dew.data.concurrent import Concurrently, Pool
from dew.data.dataset import IndexedRows, Loading, Ranges
from dew.data.declared import Declared
from dew.data.generation import (
    GENERATION_SCHEMA,
    DependencyManifest,
    Generation,
    Outputs,
    RowId,
    _checked,
    _decode_outputs,
    _hash,
    _json,
    _publish,
    _row_key,
    completion_facts,
    seal_facts,
)
from dew.data.once import LOCK, locked_cached_property
from dew.data.pipeline import Record, Rejected, Volatile
from dew.data.retention import LocalRetention
from dew.data.sources.base import Shard, ShardOpener, Source
from dew.data.sources.codec import Unencodable, encode
from dew.data.sources.records import ArrayRecords, ShardReaders, write_array_record
from dew.data.storage import PreconditionFailed, Store, _byte_size

_log = logging.getLogger(__name__)


AUTOMATIC = "DEW_DATA_CACHE"
"""The environment variable that names the directory a process's runs cache their chains' leading
deterministic steps in (`automatic_root`), or turns that off (`off`)."""


def automatic_root(loading: Loading) -> str | None:
    """Where a run caches what its chains' leading deterministic steps make of their records, with no
    `cache=` (`dew.data.compile._automatic`): `$DEW_DATA_CACHE`, else `data` in Dew's cache directory
    (`dew._builds.dew_cache_dir`), a local root holding at most `Cache.keep_local_bytes`, its oldest
    generations evicted first (`LocalRetention`). None where the run's `loading` opts out
    (`Loading(cache=False)`) or the process does (`DEW_DATA_CACHE=off`)."""
    named = _environment.read(AUTOMATIC)
    if not loading.cache or (named is not None and named.strip().lower() in ("off", "0", "false", "")):
        return None
    return named or os.path.join(dew_cache_dir(), "data")


def _opened_writer(cache: Cache, key: DependencyManifest, *, expected: int | None = None,
                   source: Source | None = None, shards: int | None = None,
                   halted: set[str] | None = None) -> _Writer | _Computed:
    """A writer of `key`'s fill, of `expected` rows from `source` where an indexed fill knows them, or of
    one of a stream's `shards`, or, where an optional cache's storage cannot hold one or its fill stopped
    on this reader already (`halted`), none: its records are computed (`Cache.read_on`)."""
    if cache.optional and halted is not None and key.key in halted:
        return _Computed()
    try:
        return _Writer(cache, key, expected=expected, source=source, shards=shards, halted=halted)
    except (OSError, sqlite3.Error) as error:
        if not cache.read_on(error, "writes nothing"):
            raise
        return _Computed()


type Transform = Callable[[int, Record], Outputs]
type CachedValue = Record | Outputs


class CacheStats(TypedDict):
    admitting: bool
    spool_bytes: int
    uploaded_bytes: int
    upload_seconds: float
    abandoned: int


def _transformed(ordinal: int, value: Record, transform: Transform | None) -> Outputs:
    outputs = (value,) if transform is None else transform(ordinal, value)
    if not isinstance(outputs, tuple):
        raise TypeError("cache input transform must return a tuple of outputs")
    return outputs


def _projected(outputs: Outputs, transform: Transform | None) -> CachedValue:
    """A row's outputs as a cached read hands them on: the tuple its `transform` made, or, where it
    caches records as they are, its one record. Its fills and replays keep the tuple (`Outputs`) and
    each read projects it once, here."""
    return outputs if transform is not None else outputs[0]


def _volatile(transform: Transform) -> bool:
    return isinstance(transform, Volatile) and transform.volatile


@dataclass(frozen=True)
class _Passthrough:
    transform: Transform

    def __call__(self, index: int, value: Record) -> Outputs:
        return _transformed(index, value, self.transform)


@dataclass(frozen=True)
class Cache:
    """Cache a deterministic prefix without changing a filling run's execution plan.

    A fill whose key a generation is published under (CURRENT) reads that
    generation's completions in place of running its steps, so a later run
    reuses an earlier one's complete fill. Otherwise each process keeps its
    own writes; it never discovers another filling writer's rows, and a
    writer that completes every input of the source it is given publishes
    that source's generation. Volatile prefixes run on every read and produce
    no completions. A shard a remote store took but reads back otherwise is
    refused, at once where the store states it reads its writes back at once
    (`dew.data.storage.READ_AFTER_WRITE`: S3, GCS), and on any other (the Hub)
    after it is read again up to `retry` more times (`Store.put_immutable`); a failed
    transfer raises after its transport's own retries, and a write to this
    host's disk or memory fails at once.
    """

    url: str
    spool_bytes: int | str = 256 * 2**20
    mirror_bytes: int | str = 8 * 2**30
    keep_local_bytes: int | str = 8 * 2**30
    on_full: Literal["stop", "block"] = "stop"
    upload_workers: int = 2
    retry: int = 3
    shard_bytes: int | str = 16 * 2**20
    storage_options: Mapping[str, object] | None = field(default=None, compare=False, repr=False)
    optional: bool = False
    """Whether a run reads on without it where its storage fails (no room, no permission, its
    index's database full or read-only): a cache the compiler placed (`dew.data.compile._automatic`),
    which a run never needs, then looks nothing up, stops admitting and its records are computed,
    as they are with no cache (`read_on`). A cache a chain names stops the run."""
    evicts: bool = True
    """Whether a fill in a local root evicts its oldest generations to stay within `keep_local_bytes`
    (`LocalRetention`), or holds to the room the root has free and stops there: a stream's automatic
    cache, whose corpus may be larger than the root, so a fill that cannot complete takes no generation
    another read keeps (row 4217)."""

    def read_on(self, error: OSError | sqlite3.Error | ValueError | TypeError, doing: str) -> bool:
        """Whether this cache reads on uncached after its storage raised `error` while `doing`: it is
        `optional`, and logs that it does."""
        if not self.optional:
            return False
        _log.warning("cache %s %s: %s; the run reads on uncached", self.url, doing, str(error))
        return True

    def __post_init__(self) -> None:
        if min(self.spool_limit, _byte_size(self.mirror_bytes), self.local_limit, self.shard_limit) < 1:
            raise ValueError("cache byte budgets must be positive")
        if self.shard_limit > self.spool_limit or self.upload_workers < 1 or self.retry < 0:
            raise ValueError(
                "cache shard_bytes must fit the spool; upload_workers positive and retry nonnegative"
            )
        if self.on_full not in ("stop", "block"):
            raise ValueError("cache on_full is 'stop' or 'block'")

    @property
    def spool_limit(self) -> int:
        return _byte_size(self.spool_bytes)

    @property
    def shard_limit(self) -> int:
        return _byte_size(self.shard_bytes)

    @property
    def local_limit(self) -> int:
        return _byte_size(self.keep_local_bytes)

    def _mirror_options(self) -> Mapping[str, object]:
        options = dict(self.storage_options or {})
        configured = options.get("dewcache", {})
        if not isinstance(configured, Mapping):
            raise ValueError("dewcache storage_options must be a mapping")
        options["dewcache"] = {**configured, "max_bytes": _byte_size(self.mirror_bytes)}
        return options

    def reference(self, manifest: DependencyManifest) -> str:
        """The cache a plan reads, by the key of the rows it serves: where the cache lives is no part
        of the data, so a run resumes against the same rows cached anywhere."""
        return f"filling {manifest.key}"

    def _root(self, manifest: DependencyManifest) -> Store:
        if not manifest.clean:
            raise ValueError("cache writes need a clean Dew revision")
        if not manifest.exact:
            raise ValueError("cache prefix contains a step without a stable identity")
        base = Store(self.url, self.storage_options)
        fs, path, scheme = base._backend()
        if scheme == "file":
            base = Store(
                fs.unstrip_protocol(path), self.storage_options,
                LocalRetention(Path(path), self.local_limit, evicts=self.evicts),
            )
        return base.child(manifest.key)

    def mapped(
        self,
        parent: grain.MapDataset,
        key: DependencyManifest,
        *,
        transform: Transform | None = None,
        source: Source | None = None,
        missing: Sequence[int] = (),
    ) -> _Mapped:
        """The cached rows of `parent`, a source's records by index: a published
        generation's, or filled as they are read. A fill that completes every
        input publishes the generation of `source`, the source they are. The
        inputs `missing` that a read skips (a store's absent records) are written
        as a fill starts, so it can complete without reading them."""
        replay = (_Computed() if transform is not None and _volatile(transform)
                  else self._lookup(key, transform, parent))
        if isinstance(replay, _Computed):
            return _Mapped(parent if transform is None else parent.map_with_index(_Passthrough(transform)))
        if replay is not None:
            return _Mapped(grain.MapDataset.range(len(parent)).map(replay))
        return _CachedMap(parent, self, key, transform, source, tuple(missing))

    def streamed(
        self,
        reader: ShardOpener,
        key: DependencyManifest,
        *,
        transform: Transform | None = None,
        pool: Pool | None = None,
        source: Source | None = None,
        transparent: bool = False,
        shard_count: int | None = None,
        writes: bool = True,
    ) -> ShardOpener:
        """`reader`'s shards read through the cache: a published generation's records read back, or each
        shard's fill written as it is read, `source`'s generation published by the last of its shards'
        fills to seal (row 4211). A `transparent` read saves each shard's position as its reader does,
        so a position saved with the cache resumes without it and the reverse (row 4217). A read that
        `writes` nothing (shards no fill of the store names) reads a published generation where there is
        one and computes its records where there is none, filling nothing."""
        volatile = transform is not None and _volatile(transform)
        replay = _Computed() if volatile else self._lookup(key, transform)
        if replay is None and not writes:
            replay = _Computed()
        if isinstance(replay, _Computed) and (volatile or not transparent):
            return reader if transform is None else _PassthroughReader(reader, _Passthrough(transform), pool)
        # Only a writer needs the number of shards before it can seal the generation.
        if replay is None and source is not None and shard_count is None:
            shard_count = len(source.manifest().shards)
        return _CachedReader(reader, self, key, transform, replay, source, transparent, shard_count,
                             pool=pool)

    def _lookup(self, key: DependencyManifest, transform: Transform | None,
                inputs: grain.MapDataset | None = None) -> _Published | _Computed | None:
        """Replay a generation, fill a missing one, or compute if optional storage is unavailable."""
        try:
            published = self.generation(key)
        except (OSError, sqlite3.Error) as error:
            if not self.read_on(error, "looks up nothing"):
                raise
            return _Computed()
        if published is None:
            return None
        return (_Published(published, transform, self, inputs) if self.optional
                else _Published(published, transform))

    def generation(self, key: DependencyManifest) -> Generation | None:
        root = self._root(key)
        try:
            current = root.child("CURRENT").get_versioned()
        except FileNotFoundError:
            _log.debug("cache generation has not been published at %s", root.url)
            return None
        record = json.loads(current.data)
        if record["manifest"] != key.key:
            raise ValueError(f"cache CURRENT manifest differs at {root.url}")
        # Pinned, then its manifest read once, checked against what CURRENT committed.
        return Generation.named(root, record, self._mirror_options())

    def publish(
        self,
        key: DependencyManifest,
        source: Source,
        *,
        plan: Callable[[Generation], Mapping[str, np.ndarray]] | None = None,
    ) -> Generation:
        """The generation of `source` under `key`, once its sealed fills cover
        every input: the one published already, unless `plan` adds a packing
        plan, which a new generation carries."""
        with ExitStack() as pins:
            published = _publish(self, key, source, plan, pins)
        assert published is not None
        return published


class _Reading:
    """A cache read with no outstanding writes to finish or abandon."""

    def close(self) -> None:
        pass

    def finish(self) -> None:
        pass

    def metrics(self) -> CacheStats:
        return _READING


@dataclass(frozen=True)
class _Published(_Reading):
    """The completions a generation published under a fill's key holds, read
    in place of running the fill's steps: a fill another run completed."""

    generation: Generation
    transform: Transform | None
    optional: Cache | None = None
    """The optional cache it replays (`Cache.read_on`), whose records are computed from their inputs
    where its generation cannot be read; None replays or refuses."""
    inputs: grain.MapDataset | None = None
    """The inputs by index a replay by index computes a record from where it reads on."""

    def __call__(self, index: int) -> CachedValue:
        """The record at `index` of its inputs, as a replay by index reads it: computed from that
        input where an optional cache's generation cannot give it (`Cache.read_on`)."""
        try:
            outputs = self.generation.outputs(index)
        except (OSError, sqlite3.Error, ValueError) as error:
            if (self.inputs is None or self.optional is None
                    or not self.optional.read_on(error, "replays nothing")):
                raise
            outputs = _transformed(index, self.inputs[index], self.transform)
        return _projected(outputs, self.transform)

    def process(self, row_id: RowId, ordinal: int, value: Record, transform: Transform | None) -> Outputs:
        try:
            return self.generation.outputs(row_id)
        except (OSError, sqlite3.Error, ValueError) as error:
            if self.optional is None or not self.optional.read_on(error, "replays nothing"):
                raise
            return _transformed(ordinal, value, transform)


@dataclass(frozen=True)
class _Parted(_Reading):
    """A shard's records read from a generation a read of its parts filled (`_CachedIter._parted`): each
    record its part's (`ids`, which hold `parts`' ranges of the shard's records), at its place there."""

    published: _Published
    parts: Ranges
    """The parts' records, one part's after another's."""
    ids: tuple[str, ...]

    def process(self, row_id: RowId, ordinal: int, value: Record, transform: Transform | None) -> Outputs:
        part, place = self.parts.locate(ordinal)
        return self.published.process((self.ids[part], place), place, value, transform)


class _Computed(_Reading):
    """Rows computed and kept nowhere: the inputs of a key published under other IDs."""

    def process(self, row_id: RowId, ordinal: int, value: Record, transform: Transform | None) -> Outputs:
        return _transformed(ordinal, value, transform)


_READING: CacheStats = {"admitting": False, "spool_bytes": 0, "uploaded_bytes": 0, "upload_seconds": 0.0,
                        "abandoned": 0}
"""What a read with no fill reports: a published generation's or a volatile prefix's."""


class _Writer:
    def __init__(self, cache: Cache, key: DependencyManifest, *, expected: int | None = None,
                 source: Source | None = None, shards: int | None = None, halted: set[str] | None = None):
        self.cache, self.root = cache, cache._root(key)
        self.key, self.source, self.shards, self.halted = key, source, shards, halted
        self.writer = uuid.uuid4().hex
        _, root_path, scheme = self.root._backend()
        self.pin = LocalRetention.pin(Path(root_path) / "shards" / self.writer) if scheme == "file" else None
        self.directory = tempfile.TemporaryDirectory(prefix="dew-spool-")
        self.pool = ThreadPoolExecutor(cache.upload_workers, thread_name_prefix="dew-cache-upload")
        self.lock = threading.Condition(threading.RLock())
        self.futures: list[Future] = []
        self.shard_bytes_spooled: list[int] = []
        self.segments: list[dict] = []
        self.index = sqlite3.connect(Path(self.directory.name) / "inputs.sqlite", check_same_thread=False)
        self.index.execute(
            "CREATE TABLE inputs (id TEXT PRIMARY KEY, shard INTEGER, offset INTEGER, digest TEXT)"
        )
        self.pending: dict[str, bytes] = {}
        self.pending_bytes = 0
        self.spool_bytes = 0
        self.admitting = True
        self.dropped = False
        """Whether the fill was dropped where its storage or its codec failed an optional cache
        (`_stopped`), so it ends unsealed, unlike a full one's stop, which seals what it admitted."""
        self.closing = False
        self.uploaded_bytes = 0
        self.upload_seconds = 0.0
        self.abandoned = 0
        self.expected = expected
        self.seal_future: Future | None = None
        # The uploaded shards a record is read again from, two open at once, each closed as another needs
        # its room in Dew's mirror and all as the writer lets go (`_release`).
        self.uploaded = ShardReaders(self._uploaded, limit=2)

    def _uploaded(self, shard: int) -> ArrayRecords:
        """Uploaded shard `shard`'s records, read by the declaration its segment published once its upload
        completed, so Dew's mirror holds the copy the publication checks (`dew.data.generation._sealed`),
        not another beside it."""
        declaration = json.loads(_checked(self.root, self.futures[shard].result()))["shard"]
        # The mirror's own options, its budget among them, on the declared store as on the reader.
        store = Store(self.root.child(declaration["path"]).url, self.cache._mirror_options())
        return ArrayRecords((store.url,), store.storage_options, declared=(Declared(store, declaration),))

    def process(self, row_id: RowId, ordinal: int, value: Record, transform: Transform | None) -> Outputs:
        """The outputs of row `row_id`: those it pends or completed, or `value` transformed, admitted to
        the fill where the fill still admits and they are no transient rejection."""
        self._completed()
        row_key = _row_key(row_id)
        with self.lock:
            existing = None if self.closing else self.pending.get(row_key)
            completed = (
                None
                if self.closing
                else self.index.execute(
                    "SELECT shard, offset, digest FROM inputs WHERE id=?", (row_key,)
                ).fetchone()
            )
        if existing is not None:
            return _decode_outputs(existing)
        if completed is not None and self.futures[completed[0]].done():
            uploaded = self.futures[completed[0]]
            if uploaded.exception() is None:
                payload = self.uploaded.read(completed[0], completed[1])
                if not isinstance(payload, bytes) or _hash(payload) != completed[2]:
                    raise ValueError(f"cache writer record is corrupt for row {row_key}")
                return _decode_outputs(payload)
        outputs = _transformed(ordinal, value, transform)
        if self.closing:
            return outputs
        try:
            payload = encode(outputs)
        except Unencodable as error:
            # A record the codec cannot write: a required cache refuses it wherever its fill stands; an
            # optional one keeps none of the fill, as where its storage fails, and reads on computed.
            with self.lock:
                if not self.cache.optional or not self.dropped:
                    if not self.cache.read_on(error, "stopped admission"):
                        raise
                    self._stopped()
            return outputs
        transient = any(isinstance(output, Rejected) and not output.permanent for output in outputs)
        with self.lock:
            if self.closing:
                return outputs
            existing = self.pending.get(row_key)
            if existing is not None:
                if existing != payload:
                    raise ValueError(f"conflicting cache duplicate for row {row_key}")
                return _decode_outputs(existing)
            completed = self.index.execute(
                "SELECT shard, offset, digest FROM inputs WHERE id=?", (row_key,)
            ).fetchone()
            if completed is not None:
                if _hash(payload) != completed[2]:
                    raise ValueError(f"conflicting cache duplicate for row {row_key}")
                return outputs
            if not transient and self.admitting:
                try:
                    self._admit(row_key, payload)
                except (OSError, sqlite3.Error) as error:
                    # Storage that fails mid-fill: an optional cache stops admitting, as a full one
                    # does with on_full='stop', and reads on.
                    if not self.cache.read_on(error, "stopped admission"):
                        raise
                    self._stopped()
        return outputs

    def _stopped(self) -> None:
        """Stop admitting for good, under the lock: what the writer held unwritten is dropped, and the
        fill is neither sealed nor published (`dropped`), what it wrote left for collection; an optional
        cache's later writers of the key on its reader write nothing (`_halt`)."""
        self._halt()
        self.dropped = True
        self.pending.clear()
        self.pending_bytes = 0

    def _halt(self) -> None:
        """Stop admitting; an optional cache's later shard writers on this reader write nothing, so a fill
        that cannot complete stops once, not at each shard (row 4296)."""
        self.admitting = False
        if self.cache.optional and self.halted is not None:
            self.halted.add(self.key.key)

    def _admit(self, row_key: str, payload: bytes) -> None:
        pages = self.index.execute("PRAGMA page_count").fetchone()[0]
        page_size = self.index.execute("PRAGMA page_size").fetchone()[0]
        if (pages + 2) * page_size > self.cache.local_limit:
            self._halt()
            _log.warning("cache %s stopped admission at its local index budget", self.root.url)
        if len(payload) > self.cache.spool_limit:
            if self.cache.on_full == "block":
                raise ValueError(f"cache row {row_key} exceeds spool_bytes={self.cache.spool_bytes}")
            self._halt()
        while self.admitting and self.spool_bytes + len(payload) > self.cache.spool_limit:
            self._flush()
            if self.cache.on_full == "stop":
                self._halt()
                break
            self.lock.wait_for(lambda: self._room(len(payload)))
        if self.admitting:
            self.pending[row_key] = payload
            self.pending_bytes += len(payload)
            self.spool_bytes += len(payload)
            if self.pending_bytes >= self.cache.shard_limit:
                self._flush()
            if self.expected is not None and self.index.total_changes + len(self.pending) == self.expected:
                self._flush()
                # A full spool can drop the last shard (on_full='stop'), which leaves the fill partial.
                whole = self.index.total_changes == self.expected
                self.seal_future = self.pool.submit(self.complete if whole else self.seal)

    def _flush(self) -> None:
        if not self.pending:
            return
        number = len(self.futures)
        path = Path(self.directory.name) / f"{number}.array_record"
        write_array_record(path, self.pending.values())
        entries = []
        positions = []
        used = self.pending_bytes
        for offset, (row_id, payload) in enumerate(self.pending.items()):
            entries.append({**completion_facts(row_id, payload), "record": offset})
            positions.append((row_id, number, offset, _hash(payload)))
        actual = path.stat().st_size
        if not self._reserve_shard(actual, used, path):
            self.pending.clear()
            self.pending_bytes = 0
            return
        self.index.executemany("INSERT INTO inputs VALUES (?, ?, ?, ?)", positions)
        self.index.commit()
        self.pending.clear()
        self.pending_bytes = 0
        upload = self.pool.submit(self._upload, number, path, entries, actual)
        upload.add_done_callback(self._ended)
        self.futures.append(upload)
        self.shard_bytes_spooled.append(actual)

    def _reserve_shard(self, actual: int, provisional: int, path: Path) -> bool:
        if actual > self.cache.spool_limit:
            path.unlink()
            self.spool_bytes -= provisional
            if self.cache.on_full == "block":
                raise ValueError(
                    f"closed cache shard requires {actual} bytes, exceeding "
                    f"spool_bytes={self.cache.spool_limit}"
                )
            self._halt()
            _log.warning("cache %s stopped admission: one shard exceeds its spool budget", self.root.url)
            return False
        while self.spool_bytes - provisional + actual > self.cache.spool_limit:
            if self.cache.on_full == "stop":
                path.unlink()
                self.spool_bytes -= provisional
                self._halt()
                _log.warning("cache %s stopped admission at its spool budget", self.root.url)
                return False
            self.lock.wait_for(lambda: self._room(actual - provisional))
        self.spool_bytes += actual - provisional
        return True

    def _room(self, needed: int) -> bool:
        """Whether the spool has room for `needed` more bytes. An upload that ended frees its bytes or
        failed, which raises here; each wakes the waiting writer (`_ended`)."""
        for future in self.futures:
            if future.done():
                future.result()
        return self.spool_bytes + needed <= self.cache.spool_limit

    def _ended(self, _: Future) -> None:
        with self.lock:
            self.lock.notify_all()

    def _upload(self, number: int, path: Path, entries: list[dict], used: int) -> dict:
        started = time.monotonic()
        payload = path.read_bytes()
        shard = f"shards/{self.writer}/{number:06d}.array_record"
        segment = f"segments/{self.writer}/{number:06d}.json"
        # A remote store's write that reads back otherwise is read again, by the store
        # (`Store.put_immutable`); a local disk's failure, or its retention refusing room
        # (`LocalRetention`), is the cache's error at once.
        retries = self.cache.retry if self.root.remote else 0
        self.root.child(shard).put_immutable(payload, retries=retries)
        encoded = _json(
            {
                "schema": GENERATION_SCHEMA,
                "shard": {"path": shard, "bytes": len(payload), "sha256": _hash(payload)},
                "completions": entries,
            }
        )
        self.root.child(segment).put_immutable(encoded, retries=retries)
        with self.lock:
            self.spool_bytes -= used
            self.uploaded_bytes += used
            self.upload_seconds += time.monotonic() - started
        path.unlink(missing_ok=True)
        return {"path": segment, "bytes": len(encoded), "sha256": _hash(encoded)}

    def metrics(self) -> CacheStats:
        with self.lock:
            return {
                "admitting": self.admitting,
                "spool_bytes": self.spool_bytes,
                "uploaded_bytes": self.uploaded_bytes,
                "upload_seconds": self.upload_seconds,
                "abandoned": self.abandoned,
            }

    def seal(self) -> None:
        if self.dropped:
            # A dropped fill seals nothing; its uploads drain as the writer finishes.
            return
        with self.lock:
            self._flush()
        self.segments = [future.result() for future in self.futures]
        sealed = seal_facts(self.segments, (_checked(self.root, entry) for entry in self.segments))
        payload = _json(sealed)
        try:
            self.root.child(f"segments/{self.writer}/seal.json").put_if_absent(payload)
        except PreconditionFailed:
            if self.root.child(f"segments/{self.writer}/seal.json").read() != payload:
                raise

    def complete(self) -> None:
        """Seal a fill holding every input, and publish the generation of its
        source where it was given one, which keeps a generation published
        under its key (`Cache.publish`). Another writer that completed the
        same fill may publish it first, which leaves it published."""
        self.seal()
        if self.source is None or self.dropped:
            return
        try:
            self.cache.publish(self.key, self.source)
        except PreconditionFailed:
            if self.cache.generation(self.key) is None:
                raise

    def _settled(self, work: Callable[[], None]) -> None:
        """Run `work` (a seal, or reading its outcome): an upload that fails
        leaves the fill filling, unless the cache blocks on a full spool."""
        try:
            work()
        except CancelledError:
            with self.lock:
                self._stopped()
        except OSError as error:
            if self.cache.on_full == "block":
                raise
            # A root that refused room refuses the next shard too: the fill stops once (row 4296).
            with self.lock:
                self._halt()
            _log.warning("cache %s stops filling after upload failure: %s", self.root.url, str(error))
        except sqlite3.Error as error:
            if not self.cache.read_on(error, "remains filling"):
                raise

    def _published(self) -> None:
        """Publish the stream's generation once as many writers have sealed as its store has shards: each
        shard's writer seals as it reads the shard whole, so the publication's check of every sealed
        record runs once a stream ends, not at each of its shards' ends (row 4211)."""
        assert self.source is not None and self.shards is not None
        fs, path = self.root.child("segments").resolve()
        if len(fs.glob(f"{path}/*/seal.json")) < self.shards:
            return
        try:
            with ExitStack() as pins:
                _publish(self.cache, self.key, self.source, None, pins, of_several=True)
        except PreconditionFailed:
            if self.cache.generation(self.key) is None:
                raise

    def _completed(self) -> None:
        """The outcome of a fill's completion (`complete`) once it ends,
        observed once, so a reader that never runs out sees it too."""
        with self.lock:
            completion = self.seal_future
            if completion is None or not completion.done() or completion.cancelled():
                return
            self.seal_future = None
        self._settled(completion.result)

    def finish(self) -> None:
        with self.lock:
            if self.closing:
                return
            self.closing = True
        try:
            self._settled(self.seal)
            if self.seal_future is not None:
                self._settled(self.seal_future.result)
            if self.shards is not None and not self.dropped:
                # A stream's shard read whole: its source's generation published once every shard's
                # fill has sealed, by whichever seals last (row 4211).
                self._settled(self._published)
        finally:
            self.pool.shutdown(wait=True, cancel_futures=True)
            self.index.close()
            self._release()
            self._reported()

    def _reported(self) -> None:
        """Log the fill's report as it ends, in the process that filled it, a loading worker's too (row
        4121): whether it still admitted records, its spool, the bytes it uploaded and at what rate, and
        the uploads it abandoned."""
        held = self.metrics()
        seconds = held["upload_seconds"]
        rate = held["uploaded_bytes"] / seconds / 2**20 if seconds else 0.0
        # A fill that abandoned uploads warns, which a run's default logging shows.
        _log.log(logging.WARNING if held["abandoned"] else logging.INFO,
                 "data/cache %s: admitting=%s spool_bytes=%d uploaded_bytes=%d (%.1f MiB/s) abandoned=%d",
                 self.root.url, held["admitting"], held["spool_bytes"], held["uploaded_bytes"], rate,
                 held["abandoned"])

    def _release(self) -> None:
        """The writer's local spool and its pin let go, once no upload reads them: the one release
        every way a writer ends takes, whichever drains or abandons its uploads first."""
        self.uploaded.close()
        self.directory.cleanup()
        if self.pin is not None:
            self.pin.close()

    def close(self) -> None:
        with self.lock:
            if self.closing:
                return
            self.closing = True
            # The records no upload took yet are dropped, and counted (`abandoned`).
            pending = len(self.pending)
            self.pending.clear()
            self.spool_bytes -= self.pending_bytes
            self.pending_bytes = 0
            cancelled = 0
            if self.seal_future is not None and self.seal_future.cancel():
                self.seal_future = None
            for upload, spooled in zip(self.futures, self.shard_bytes_spooled, strict=True):
                if upload.cancel():
                    cancelled += 1
                    self.spool_bytes -= spooled
            active = [
                *(task for task in self.futures if not task.cancelled()),
                *([self.seal_future] if self.seal_future is not None else []),
            ]
        wait(active)
        failed = sum(1 for task in active if not task.cancelled() and task.exception() is not None)
        with self.lock:
            self.abandoned += pending + cancelled + failed
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.index.close()
        self._reported()
        self._release()
        self._completed()

class _Mapped(_Reading, IndexedRows[CachedValue]):
    """An indexed cache read, with no fill for a volatile prefix."""

    def __init__(self, parent: grain.MapDataset):
        super().__init__(parent)
        self.input_parent = parent

    def __len__(self) -> int:
        return len(self.input_parent)

    def record(self, index: int) -> CachedValue:
        return self.input_parent[index]

    def start(self) -> None:
        pass


class _CachedMap(_Mapped):
    def __init__(
        self,
        parent: grain.MapDataset,
        cache: Cache,
        key: DependencyManifest,
        transform: Transform | None,
        source: Source | None,
        missing: tuple[int, ...] = (),
    ):
        super().__init__(parent)
        # Not `source`, which names MapDataset's own constructor.
        self.cache, self.key, self.transform, self.filled = cache, key, transform, source
        self.missing = missing

    @locked_cached_property
    def writer(self) -> _Writer | _Computed:
        writer = _opened_writer(self.cache, self.key, expected=len(self), source=self.filled)
        if isinstance(writer, _Writer):
            finalizer = weakref.finalize(self, writer.close)
            finalizer.atexit = False
        return writer

    def record(self, index: int) -> CachedValue:
        return _projected(self.writer.process(
            index % len(self), index % len(self), self.input_parent[index], self.transform
        ), self.transform)

    def start(self) -> None:
        for position in self.missing:
            self.record(position)

    def close(self) -> None:
        if "writer" in self.__dict__:
            self.writer.close()

    def finish(self) -> None:
        if "writer" in self.__dict__:
            self.writer.finish()

    def metrics(self) -> CacheStats:
        return self.writer.metrics()

    def __getstate__(self) -> dict:
        return {key: value for key, value in self.__dict__.items() if key not in ("writer", LOCK)}


@dataclass(frozen=True)
class _Indexed:
    """A record beside its place in its shard, as a passthrough transform reads it."""

    def __call__(self, index: int, value: Record) -> tuple[int, Record]:
        return index, value


@dataclass(frozen=True)
class _PassthroughReader:
    reader: ShardOpener
    transform: _Passthrough
    pool: Pool | None = None

    def __call__(self, shard: Shard, options: grain.ReadOptions | None = None) -> grain.IterDataset:
        if self.pool is None:
            return self.reader(shard, options).map_with_index(self.transform)
        # A fetch with a pool of its own runs its records at once, in their order, handing on their outputs.
        indexed = self.reader(shard, options).map_with_index(_Indexed())
        return Concurrently(indexed, _Kept(self.transform), self.pool).map(operator.itemgetter(1))


@dataclass(frozen=True)
class _CachedReader:
    reader: ShardOpener
    cache: Cache
    key: DependencyManifest
    transform: Transform | None
    published: _Published | _Computed | None
    source: Source | None = None
    transparent: bool = False
    shards: int | None = None
    halted: set[str] = field(default_factory=set, compare=False)
    """The keys whose fill stopped on this reader in this process (`_Writer._halt`)."""
    pool: Pool | None = None
    """The thread pool a step among the cached ones declares (`dew.data.handoff.pool_of`), on which a fill
    runs them over that many records at once (`_CachedIterator`)."""

    def __call__(self, shard: Shard, options: grain.ReadOptions | None = None) -> grain.IterDataset:
        return _CachedIter(self.reader(shard, options), self.cache, self.key, shard, self.transform,
                           self.published, self.source, self.transparent, self.shards, self.halted,
                           self.held_parts, self.pool)

    def held_parts(self) -> Mapping[str, tuple[Shard, ...]]:
        """Each of its store's shards' finer shards a read by them fills (`ShardManifest.parted`), by the
        shard's id, derived once for every shard this reader opens."""
        return self._parts

    @cached_property
    def _parts(self) -> Mapping[str, tuple[Shard, ...]]:
        if self.source is None:
            return {}
        return self.source.manifest().parted(1)


class _CachedIter(grain.IterDataset):
    def __init__(
        self,
        parent: grain.IterDataset,
        cache: Cache,
        key: DependencyManifest,
        shard: Shard,
        transform: Transform | None,
        published: _Published | _Computed | None,
        source: Source | None,
        transparent: bool,
        shards: int | None,
        halted: set[str],
        parts: Callable[[], Mapping[str, tuple[Shard, ...]]],
        pool: Pool | None = None,
    ):
        super().__init__(parent)
        self.cache, self.key, self.shard, self.transform = cache, key, shard, transform
        self.published, self.input_parent, self.source = published, parent, source
        self.transparent, self.shards, self.halted, self.parts = transparent, shards, halted, parts
        self.pool = pool

    def __iter__(self) -> grain.DatasetIterator:
        return _CachedIterator(self.input_parent.__iter__(), self.writer, self.shard, self.transform,
                               self.transparent, self.pool)

    def writer(self) -> _Writer | _Published | _Parted | _Computed:
        """Where its shard's records are written or read. A shard keeps its iterator's state either
        way, so a fill resumes onto its published generation. A shard the generation holds as its store's
        finer shards (a Parquet file a read by its row groups filled, `ShardManifest.parts`) reads each
        record at its place in its part. A shard the generation holds under another ID (another mount, a
        stream cut into more shards than it has) runs its steps and writes nothing, so the key holds no
        rows under its IDs."""
        published = self.published
        if published is None:
            return _opened_writer(self.cache, self.key, source=self.source, shards=self.shards,
                                  halted=self.halted)
        if isinstance(published, _Computed) or published.generation.holds((self.shard.id, 0)):
            return published
        parted = self._parted(published)
        return _Computed() if parted is None else parted

    def _parted(self, published: _Published) -> _Parted | None:
        """Its shard's records as the generation holds them in its store's finer shards, every one of
        its parts held (`ShardManifest.parts`, each stating its rows); None where they are not."""
        parts = self.parts().get(self.shard.id, ())
        if not parts or any(part.rows is None or (part.rows and not published.generation.holds((part.id, 0)))
                            for part in parts):
            return None
        return _Parted(published, Ranges(tuple(part.rows or 0 for part in parts)),
                       tuple(part.id for part in parts))


class _CachedIterator(grain.DatasetIterator):
    """A shard's records through its cache: a fill's writes, or a generation's replay. A fill whose cached
    steps declare a thread pool (`pool`) runs them on it through the one in-order window
    (`dew.data.concurrent.Concurrently`), each record beside its place (`_Placed`), each written as its turn
    comes; a replay runs no step."""

    def __init__(
        self,
        parent: grain.DatasetIterator,
        opens: Callable[[], _Writer | _Published | _Parted | _Computed],
        shard: Shard,
        transform: Transform | None,
        transparent: bool = False,
        pool: Pool | None = None,
    ):
        super().__init__(parent)
        self.parent, self.opens, self.shard, self.transform = parent, opens, shard, transform
        self.transparent, self.pool = transparent, pool
        self.writer: _Writer | _Published | _Parted | _Computed | None = None
        self.ordinal: int | None = 0
        """Its records' place in the shard, the key of each; None once a transparent read resumed, whose
        saved position holds no place, so the rest of its shard is computed and kept nowhere."""
        self.placed: _Placed | None = None
        self.made: grain.DatasetIterator | None = None
        """A pooled fill's window over its records beside their places, made as the fill first reads."""

    def __next__(self):
        # The writer opens with the first record, so building the iterator reads no storage: Grain
        # builds a worker pool's iterators in this process for their first state, inside the
        # construction of a thread prefetch over the pool, which a refusal raised there leaves half
        # built for the collector to close (grain 0.2.18, ThreadPrefetchDatasetIterator.__init__).
        if self.writer is None:
            self.writer = self.opens() if self.ordinal is not None else _Computed()
        ordinal = 0 if self.ordinal is None else self.ordinal
        made: Transform | None = self.transform
        try:
            if self.pool is not None and self.transform is not None and isinstance(self.writer, _Writer):
                if self.made is None:
                    self.placed = _Placed(self.parent, ordinal)
                    self.made = Concurrently.over(self.placed, _Kept(_Passthrough(self.transform)), self.pool)
                value, outputs = next(self.made)
                made = _Made(outputs)
            else:
                value = next(self.parent)
        except StopIteration:
            self.writer.finish()
            raise
        outputs = self.writer.process((self.shard.id, ordinal), ordinal, value, made)
        value = _projected(outputs, self.transform)
        if self.ordinal is not None:
            self.ordinal += 1
        return value

    def get_state(self) -> Mapping[str, object]:
        # A pooled fill's position is before the oldest record its window read and has not handed on.
        parent = (self.parent if self.made is None else self.made).get_state()
        if self.transparent:
            return parent
        return {"parent": parent, "ordinal": self.ordinal}

    def set_state(self, state: Mapping[str, object]) -> None:
        if self.transparent:
            self._restored(state, None)
            return
        ordinal = integer(state.get("ordinal"), "cached shard ordinal")
        parent = state.get("parent")
        if ordinal < 0 or not isinstance(parent, Mapping):
            raise ValueError("invalid cached shard iterator state")
        self._restored(parent, ordinal)

    def _restored(self, parent: Mapping[str, object], ordinal: int | None) -> None:
        # A pooled fill's window drops what it read ahead and reads on from the restored record's place.
        if self.made is None or self.placed is None:
            self.parent.set_state(parent)
        else:
            self.made.set_state(parent)
            self.placed.place = 0 if ordinal is None else ordinal
        self.ordinal = ordinal

    def close(self) -> None:
        (self.parent if self.made is None else self.made).close()
        if self.writer is None:
            return
        if self.shard.rows is not None and self.ordinal == self.shard.rows:
            # Read to its stated last record, by a stream that stopped before asking past it (a bound
            # that ends with it): whole, its fill seals as one read to its end does.
            self.writer.finish()
        else:
            self.writer.close()


class _Placed(grain.DatasetIterator):
    """A shard's records each beside its place, from `place` on, as a pooled fill's window reads them
    (`_CachedIterator`); its position is its parent's, its place set by its owner on a restore."""

    def __init__(self, parent: grain.DatasetIterator, place: int):
        super().__init__(parent)
        self.rows, self.place = parent, place

    def __next__(self) -> tuple[int, Record]:
        value = next(self.rows)
        self.place += 1
        return self.place - 1, value

    def get_state(self) -> Mapping[str, object]:
        return self.rows.get_state()

    def set_state(self, state: Mapping[str, object]) -> None:
        self.rows.set_state(state)

    def close(self) -> None:
        self.rows.close()


@dataclass(frozen=True)
class _Kept:
    """A record's steps run beside its place (`_Indexed`, `_Placed`), the record kept beside their outputs:
    a cache's fill writes both in its turn (`_CachedIterator`), a pooled fetch hands on the outputs
    (`_PassthroughReader`)."""

    transform: _Passthrough

    def __call__(self, placed: tuple[int, Record]) -> tuple[Record, Outputs]:
        return placed[1], self.transform(*placed)


@dataclass(frozen=True)
class _Made:
    """A record's outputs its steps made already, on a fill's pool (`_CachedIterator`), as the transform a
    writer runs on it."""

    outputs: Outputs

    def __call__(self, ordinal: int, value: Record) -> Outputs:
        return self.outputs


def _fills(rows: grain.MapDataset | grain.IterDataset) -> tuple[_Mapped, ...]:
    """The cache reads among `rows` and the datasets they read, each once: the fills an iterator
    of them starts, finishes when it runs out and closes with it. A cache's own parents are the
    records it reads, which hold none."""
    found: dict[int, _Mapped] = {}
    pending: list[grain.MapDataset | grain.IterDataset] = [rows]
    seen: set[int] = set()
    while pending:
        dataset = pending.pop()
        if id(dataset) in seen:
            continue
        seen.add(id(dataset))
        if isinstance(dataset, _Mapped):
            found[id(dataset)] = dataset
            continue
        pending.extend(dataset.parents)
    return tuple(found.values())


@contextmanager
def _closing[Read: (grain.MapDataset, grain.IterDataset, grain.MapDataset | grain.IterDataset)](
        rows: Read) -> Iterator[Read]:
    """`rows` read by a probe of the order, its cache fills finished and closed when it is done."""
    fills = _fills(rows)
    try:
        yield rows
        for fill in fills:
            fill.finish()
    finally:
        for fill in fills:
            fill.close()


class _Filled(grain.IterDataset):
    """An iterator of indexed rows that owns the cache fills they read: it starts them, finishes
    them when it runs out, so a fill that read every input publishes, and closes them with it."""

    def __init__(self, parent: grain.IterDataset, fills: tuple[_Mapped, ...]):
        super().__init__(parent)
        self._rows, self._fills = parent, fills

    def __iter__(self) -> grain.DatasetIterator:
        for fill in self._fills:
            fill.start()
        return _FilledIterator(self._rows.__iter__(), self._fills)


class _FilledIterator(grain.DatasetIterator):
    def __init__(self, parent: grain.DatasetIterator, fills: tuple[_Mapped, ...]):
        super().__init__(parent)
        self._rows, self._fills = parent, fills

    def __next__(self):
        try:
            return next(self._rows)
        except StopIteration:
            for fill in self._fills:
                fill.finish()
            raise

    def get_state(self) -> Mapping[str, object]:
        return self._rows.get_state()

    def set_state(self, state: Mapping[str, object]) -> None:
        self._rows.set_state(state)

    def close(self) -> None:
        self._rows.close()
        for fill in self._fills:
            fill.close()
