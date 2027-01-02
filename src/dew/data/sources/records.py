"""ArrayRecord access, with pinned bounded mirrors for non-native URLs."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import BinaryIO, Protocol

import grain.python as grain

from dew.batch import Batch
from dew.data.dataset import Loading, Ranges, closed
from dew.data.declared import Declared, mirrored
from dew.data.once import locked_cached_property
from dew.data.storage import Store, local, on_gcs, releasing

from .base import source_record
from .codec import decode

_MAX_OPEN_SHARDS = Loading().threads


class ShardReader[P, V](Protocol):
    """A reader of one shard's records, by their place in it (`P`), that `ShardReaders` holds open and
    closes, and that may hold a mirrored file open while it is (`holds`)."""

    def __getitem__(self, place: P, /) -> V: ...

    def holds(self, local: str, /) -> bool: ...

    def close(self) -> None: ...


@dataclass(eq=False)
class _OpenedShard[P, V]:
    reader: ShardReader[P, V]
    reads: int = 0
    evicted: bool = False
    """Whether any source's read closed it while it was idle (`ShardReaders._evicted`)."""


class ShardReaders[K, P, V]:
    """At most `limit` shards' readers open at once, each opened by `open` for its key as a read
    first asks for it and closed as the least recent idle one makes room: the bound every physical
    shard's mirror is sized by (`_MAX_OPEN_SHARDS`, Loading's default read threads). Busy readers stay
    open until their reads drain; with as many readers as read threads, a thread asking for a new
    shard holds none, so at least one retained reader is idle and can release its mirror before the
    new open. More read threads than retained readers queue on missing shard opens until a reader
    drains. Readers retired by close still occupy that bound until their reads drain.

    The idle readers of every source a process reads are one list (`_idle`), bounded by the same count: a
    mixture of hundreds of sources keeps the files one source keeps, the least recently read closed as
    others are read, and a mirror with no room for a new copy closes the one holding a file it would evict
    (`released`). A reader falls idle, is read again or is closed under the list's lock alone, so a read
    of one source closes another's idle reader without waiting on that source, one that is opening a shard
    among them."""

    _registry = threading.Lock()
    _idle: weakref.WeakKeyDictionary[_OpenedShard, None] = weakref.WeakKeyDictionary()
    """The process's idle readers, the least recently read first, under `_registry`."""

    def __init__(self, open: Callable[[K], ShardReader[P, V]], limit: int = _MAX_OPEN_SHARDS):
        self.open, self.limit = open, limit
        self._opened: dict[K, _OpenedShard[P, V]] = {}
        self._retired: list[_OpenedShard[P, V]] = []
        self._lock = threading.Condition(threading.Lock())

    @classmethod
    def _evicted(cls, *, past: int = 0, among: Collection[_OpenedShard] | None = None) -> bool:
        """Close the process's least recently read idle reader, of those `among` where given, while more
        than `past` are idle; whether one was."""
        with cls._registry:
            idle = next((opened for opened in cls._idle if among is None or opened in among), None)
            if idle is None or len(cls._idle) <= past:
                return False
            del cls._idle[idle]
            idle.evicted = True
        idle.reader.close()
        return True

    def _held(self, key: K) -> _OpenedShard[P, V] | None:
        """Shard `key`'s open reader, one more read on it; None where none is open, those evicted
        forgotten. Under the lock."""
        with ShardReaders._registry:
            opened = self._opened.get(key)
            if opened is not None and not opened.evicted:
                ShardReaders._idle.pop(opened, None)
                opened.reads += 1
                return opened
            self._opened = {held: each for held, each in self._opened.items() if not each.evicted}
            return None

    def read(self, key: K, row: P) -> V:
        """Row `row` of shard `key`'s reader, opened for it where none is."""
        with self._lock:
            while (opened := self._held(key)) is None:
                if len(self._opened) + len(self._retired) < self.limit:
                    opened = self._opened[key] = _OpenedShard(self.open(key), reads=1)
                    break
                # Only busy readers' drains wake it: one another source's read closed leaves room at once.
                if (not self._evicted(among=self._opened.values())
                        and all(each.reads for each in self._opened.values())):
                    self._lock.wait()
        try:
            return opened.reader[row]
        finally:
            with self._lock:
                # A reopened shard owns a different reader from a retired one still read.
                kept = self._opened.get(key) is opened
                with ShardReaders._registry:
                    opened.reads -= 1
                    drained = not opened.reads
                    if drained and kept:
                        ShardReaders._idle[opened] = None
                if drained and not kept:
                    self._retired.remove(opened)
                    opened.reader.close()
                if drained:
                    self._lock.notify_all()
            while self._evicted(past=_MAX_OPEN_SHARDS):
                pass

    @classmethod
    def released(cls, local: str) -> None:
        """Close every idle reader of the process that holds the mirrored file `local` open, whichever
        source's: what Dew's mirror, which every source of the process shares, asks of a file it would evict
        for a new copy (`dew.data.storage.releasing`); a busy reader keeps its file."""
        with cls._registry:
            idle = [opened for opened in cls._idle if opened.reader.holds(local)]
            for opened in idle:
                del cls._idle[opened]
                opened.evicted = True
        for opened in idle:
            opened.reader.close()

    def close(self) -> None:
        """Close every idle reader, retiring busy ones until their reads drain."""
        with self._lock:
            idle = self._opened.values()
            with ShardReaders._registry:
                self._retired.extend(opened for opened in idle if opened.reads)
            while self._evicted(among=idle):
                pass
            self._opened = {}
            self._lock.notify_all()


releasing(ShardReaders.released)


def write_array_record(path: Path, payloads: Iterable[bytes]) -> None:
    """`payloads` written to a local ArrayRecord file at `path`, one record each in their order, the
    file closed whether or not they all were: the shard an export and a cache fill each upload."""
    from array_record.python.array_record_module import ArrayRecordWriter

    writer = ArrayRecordWriter(str(path), "group_size:1")
    try:
        for payload in payloads:
            writer.write(payload)
    finally:
        writer.close()


class ArrayRecords:
    """Read shards concurrently, retaining as many readers as default read threads (`ShardReaders`),
    and as many idle readers as that with every other source the process reads.

    Shuffled indexed reads reuse the LRU across Loading's in-flight read width.
    Non-native shards need a mirror with room for that many physical shards.
    """

    def __init__(
        self,
        urls: Sequence[str],
        storage_options: Mapping[str, object] | None = None,
        *,
        record_codec: bool = False,
        counts: Sequence[int] | None = None,
        declared: Sequence[Declared | None] | None = None,
    ):
        self.urls = tuple(urls)
        self.storage_options = storage_options
        self.record_codec = record_codec
        # Each shard as its producer declared it (`Declared`), read from a checked file on this host.
        self.declared = (None,) * len(self.urls) if declared is None else tuple(declared)
        self.counts = None if counts is None else tuple(counts)
        if self.counts is not None and (
            len(self.counts) != len(self.urls) or any(count < 0 for count in self.counts)
        ):
            raise ValueError("ArrayRecord counts must name every physical shard with a nonnegative row count")
        self._pins = []
        self._shards = ShardReaders(self._shard)

    @classmethod
    def indexed(cls, urls: Sequence[str], storage_options: Mapping[str, object] | None, *, record_codec: bool,
                counts: Sequence[int] | None, declared: Sequence[Declared | None]) -> ArrayRecords:
        """Shards read by index through the process's shared idle readers (`ShardReaders`), each one's rows
        counted off a reader of its own where `counts` states none (an unprovisioned shard's), closed once
        counted: no reader stays open beside the shared ones, whose idle ones a mirror closes to evict."""
        if counts is None:
            counted = []
            for url, held in zip(urls, declared, strict=True):
                with closing(cls((url,), storage_options, record_codec=record_codec,
                                 declared=(held,))) as rows:
                    counted.append(len(rows))
            counts = counted
        return cls(urls, storage_options, record_codec=record_codec, counts=counts, declared=declared)

    def _shard(self, shard: int) -> ArrayRecords:
        """Physical shard `shard`'s own reader, checked against its producer's row count."""
        assert self.counts is not None
        opened = ArrayRecords((self.urls[shard],), self.storage_options, record_codec=self.record_codec,
                              declared=(self.declared[shard],))
        if len(opened) != self.counts[shard]:
            opened.close()
            raise ValueError(f"ArrayRecord {self.urls[shard]} differs from its producer's row count")
        return opened

    @cached_property
    def ranges(self) -> Ranges:
        return Ranges(self.counts or ())

    @locked_cached_property
    def reader(self):
        """Grain's reader of the shards, made once however many read threads first ask for it at once: each
        made apart would check, pin and open every shard again (row 803: 83 readers made for a cache's 6
        shards on 16 threads, its replay 3.8 times slower than on one)."""
        paths: list[str] = []
        pins: list[BinaryIO] = []
        try:
            for url, declared in zip(self.urls, self.declared, strict=True):
                if declared is not None:
                    # ArrayRecord's reader opens paths alone, so a declared shard is read from a checked
                    # file on this host: its own, or its copy in Dew's mirror, held while it reads.
                    path, held = declared.leased()
                    pins.append(held)
                    paths.append(path)
                    continue
                fs, path = Store(url, self.storage_options).resolve()
                if local(fs):
                    paths.append(path)
                elif on_gcs(fs):
                    paths.append("gs://" + path)
                else:
                    pin = mirrored(Store(url, self.storage_options))
                    pins.append(pin)
                    paths.append(pin.name)
            opened = grain.ArrayRecordDataSource(paths)
        except BaseException:
            for pin in pins:
                pin.close()
            raise
        self._pins.extend(pins)
        return opened
    def __len__(self) -> int:
        if not self.urls:
            return 0
        return len(self.ranges) if self.counts is not None else len(self.reader)

    def __getitem__(self, index: int) -> Batch | bytes | None:
        if not 0 <= index < len(self):
            raise IndexError(index)
        if self.counts is not None:
            shard, row = self.ranges.locate(index)
            return self._shards.read(shard, row)
        payload = self.reader[index]
        if not self.record_codec:
            return payload
        return source_record(decode(payload))

    def __getstate__(self) -> Mapping[str, object]:
        return {
            "urls": self.urls,
            "storage_options": self.storage_options,
            "record_codec": self.record_codec,
            "counts": self.counts,
            "declared": self.declared,
        }

    def __setstate__(self, state: Mapping[str, object]) -> None:
        self.__dict__.update(state)
        self._pins = []
        self._shards = ShardReaders(self._shard)

    def holds(self, local: str) -> bool:
        """Whether it holds the mirrored file `local` open, as its reader reads it."""
        return any(pin.name == local for pin in self._pins)

    def close(self) -> None:
        self._shards.close()
        reader = ArrayRecords.reader.taken(self)
        closed(reader)
        for pin in self._pins:
            pin.close()
        self._pins.clear()
