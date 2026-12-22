"""A prefix cache's pages kept in files (`PagedKV.prefix_store`): past what the host's memory holds, and past
the server that computed them.

A file holds one prefix page, or one row state a prefix is read with (`dew.inference.pages.States`), named by
the chained hash of every token its keys depend on (`dew.inference.pages.prefix_hashes`) in a directory named
by everything else they depend on (`store_identity`): the model's settings, its weights' values, the code that
computes them, the layout. A server whose weights change reads and writes another directory, so no page
outlives what computed it, and servers of one model share one.

Nothing a step runs waits for a file. A page is written behind the steps, dropped where more wait to be
written than the store has `room` for, and read ahead of its request's seat, which waits for its own reads as
it waits for a page another request is writing. A file another server evicted, a crash tore or a disk damaged
is a miss: its pages are computed again.
"""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import hashlib
import json
import logging
import os
import shutil
import sys
import types
import zlib
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Literal
from weakref import WeakValueDictionary

import jax
import numpy as np
from flax import linen as nn

from dew._files import replacing
from dew._hashing import array_fingerprint
from dew._records import JSON
from dew.batch import Variables

_log = logging.getLogger(__name__)

type Kind = Literal["page", "state"]
"""What an entry of the store is: a prefix page's keys and values, or the row state after one."""

FORMAT = 1
"""The layout of the store's files: an entry's leaves' bytes in order, then their checksum (`CHECKED`)."""
CHECKED = 4
"""The bytes of an entry's checksum, a CRC-32 after its leaves."""


class Entry:
    """A page or row state on its way from the store: its read in flight, then its leaves. It lives as long as
    a waiting request (`Fetch`) or an owed copy (`dew.inference.pages.Transfers`) holds it, so the store keeps
    in memory what those read alone."""

    def __init__(self, reading: Future[list[np.ndarray] | None]) -> None:
        self.reading = reading

    @property
    def leaves(self) -> list[np.ndarray] | None:
        """Its leaves, None while it is read or where the store held no whole one."""
        return self.reading.result() if self.reading.done() else None


@dataclasses.dataclass(frozen=True)
class Fetch:
    """What a waiting request reads from the store (`PrefixStore.fetch`)."""

    entries: tuple[Entry, ...] = ()

    @property
    def ready(self) -> bool:
        """Whether every read is done, whatever it found."""
        return all(entry.reading.done() for entry in self.entries)


def next_read(fetches: Iterable[Fetch | None]) -> None:
    """Return once one more of `fetches`' reads is done, at once where none is in flight: what a server with
    nothing else to do waits for."""
    if reading := [entry.reading for fetch in fetches if fetch is not None for entry in fetch.entries
                   if not entry.reading.done()]:
        wait(reading, return_when=FIRST_COMPLETED)


class PrefixStore:
    """Prefix pages and row states in files under `path`, of at most `most` bytes over every server that
    shares it (None for what its disk holds beyond `dew.data.retention.DISK_HEADROOM`), the least recently
    read evicted first; at most `room` entries wait to be written. `open` names the directory a server's
    weights read and write. Its methods are the serving thread's; its files are its own threads'."""

    def __init__(self, path: str | os.PathLike[str], most: int | None, room: int) -> None:
        self.path = Path(path)
        self.most = most
        self.room = room
        self.dropped = 0
        """The entries not written, the store having no room for them as they came."""
        self._identity = ""
        self._leaves: Mapping[Kind, list[tuple[tuple[int, ...], np.dtype]]] = {}
        """Each kind's leaves' shapes and dtypes, in the order its files hold them."""
        self._held: set[str] = set()
        """The files known to be there, by their paths under the store's: those found as a directory opened
        and those written since. One another server wrote since is found by the next to open it."""
        self._writing: set[str] = set()
        """The files waiting to be written, and the one being written."""
        self._entries: WeakValueDictionary[str, Entry] = WeakValueDictionary()
        self._bytes: int | None = None
        """The bytes the store holds as its last eviction counted them and its writes added; None before the
        first write counts them. The writing thread's."""
        self._readers = ThreadPoolExecutor(thread_name_prefix="dew-prefix-read")
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="dew-prefix-write")

    def open(self, identity: str, shapes: Mapping[Kind, Variables]) -> None:
        """Read and write under `identity` (`store_identity`) from now on, each kind's entry of its `shapes`
        (one place's)."""
        self._leaves = {kind: _described(tree) for kind, tree in shapes.items()}
        largest = max(map(self._size, self._leaves))
        if self.most is not None and largest > self.most:
            raise ValueError(f"store_bytes ({self.most}) holds none of this server's prefix entries, of up "
                             f"to {largest} bytes each")
        self._identity = identity
        directory = self.path / identity
        directory.mkdir(parents=True, exist_ok=True)
        with os.scandir(directory) as files:
            # A name with a dot is a write in progress (`replacing`), or one a crash left.
            self._held.update(f"{identity}/{file.name}" for file in files if "." not in file.name)

    def _size(self, kind: Kind) -> int:
        """The bytes of a `kind`'s file."""
        return CHECKED + sum(_nbytes(shape, dtype) for shape, dtype in self._leaves[kind])

    def _name(self, kind: Kind, digest: bytes) -> str:
        return f"{self._identity}/{kind}-{digest.hex()}"

    def fetch(self, digests: Sequence[bytes], shared: int, holds: Callable[[bytes], bool], *,
              stateful: bool) -> Fetch:
        """Start reading what lets a prompt share its full pages, `digests`, past the first `shared` it can
        already: each page the server lacks (`holds`), as far as it or the store has every one, and where a
        prefix is read with a row state (`stateful`), as deep as the store has one, that state, whose pages
        may all be the server's still. A prompt the store takes no further reads nothing."""
        deep = shared
        while deep < len(digests) and (holds(digests[deep])
                                       or self._name("page", digests[deep]) in self._held):
            deep += 1
        while stateful and deep > shared and self._name("state", digests[deep - 1]) not in self._held:
            deep -= 1
        wanted: list[tuple[Kind, bytes]] = [("page", digest) for digest in digests[shared:deep]
                                            if not holds(digest)]
        if stateful and deep > shared:
            wanted.append(("state", digests[deep - 1]))
        return Fetch(tuple(self._entry(kind, digest) for kind, digest in wanted))

    def _entry(self, kind: Kind, digest: bytes) -> Entry:
        """The entry of `digest`, its read shared by every request that wants it."""
        name = self._name(kind, digest)
        entry = self._entries.get(name)
        if entry is None:
            entry = self._entries[name] = Entry(self._readers.submit(self._read, name, self._leaves[kind]))
        return entry

    def arrived(self, kind: Kind, digest: bytes) -> Entry | None:
        """The entry of `digest` where a request's read brought it whole, None else."""
        entry = self._entries.get(self._name(kind, digest))
        return None if entry is None or entry.leaves is None else entry

    def wants(self, kind: Kind, digest: bytes) -> bool:
        """Whether the entry of `digest` is one to write: neither stored, nor waiting to be."""
        name = self._name(kind, digest)
        return name not in self._held and name not in self._writing

    def put(self, kind: Kind, digest: bytes, leaves: list[np.ndarray]) -> None:
        """Write the entry of `digest` behind the steps, its `leaves` left as they are until then; dropped
        where `room` entries wait already, to be offered again by the next request that reads it."""
        if not self.wants(kind, digest):
            return
        if len(self._writing) >= self.room:
            self.dropped += 1
            return
        name = self._name(kind, digest)
        self._writing.add(name)
        self._writer.submit(self._write, name, leaves)

    def flush(self) -> None:
        """Return once every entry offered so far is written or dropped."""
        self._writer.submit(lambda: None).result()

    def _read(self, name: str, leaves: list[tuple[tuple[int, ...], np.dtype]]) -> list[np.ndarray] | None:
        """The file `name`'s leaves, now the most recently read; None where it is gone, cut short or
        damaged."""
        path = self.path / name
        try:
            stored = np.fromfile(path, np.uint8)
        except OSError:
            self._held.discard(name)
            return None
        size = CHECKED + sum(_nbytes(shape, dtype) for shape, dtype in leaves)
        if len(stored) != size or zlib.crc32(stored[:-CHECKED]) != int.from_bytes(
                stored[-CHECKED:].tobytes(), "little"):
            self._held.discard(name)
            _log.warning("a prefix entry was damaged on disk, and is computed again: %s", path)
            with contextlib.suppress(OSError):
                path.unlink()
            return None
        # By its modification time: a mount may keep no access times (`noatime`).
        with contextlib.suppress(OSError):
            os.utime(path)
        found, start = [], 0
        for shape, dtype in leaves:
            stop = start + _nbytes(shape, dtype)
            found.append(stored[start:stop].view(dtype).reshape(shape))
            start = stop
        return found

    def _write(self, name: str, leaves: list[np.ndarray]) -> None:
        """Write `leaves` as the file `name`, whole or not at all, once the store has room for it. A disk
        that takes no more keeps no entry and stops no request."""
        path = self.path / name
        parts = [np.ascontiguousarray(leaf).reshape(-1).view(np.uint8) for leaf in leaves]
        checksum = 0
        for part in parts:
            checksum = zlib.crc32(part, checksum)
        size = CHECKED + sum(part.size for part in parts)
        try:
            if self._cleared(size):
                path.parent.mkdir(parents=True, exist_ok=True)
                with replacing(path, durable=False) as temporary, open(temporary, "wb") as file:
                    for part in parts:
                        file.write(part)
                    file.write(checksum.to_bytes(CHECKED, "little"))
                assert self._bytes is not None, "a write counts the store first"
                self._bytes += size
                self._held.add(name)
        except OSError as failure:
            _log.warning("a prefix entry was not stored: %s", failure)
        finally:
            self._writing.discard(name)

    def _cleared(self, size: int) -> bool:
        """Whether the store holds `size` more bytes, once the entries least recently read, of every server's
        directory, gave way to them. An eviction leaves an eighth of the store free, so a full one walks its
        files once in that many bytes written."""
        from dew.data.retention import DISK_HEADROOM

        self.path.mkdir(parents=True, exist_ok=True)
        spare = shutil.disk_usage(self.path).free - DISK_HEADROOM
        if self._bytes is not None and size <= spare and (self.most is None
                                                          or self._bytes + size <= self.most):
            return True
        files = sorted(_files(self.path))
        held = sum(found for _, found, _ in files)
        most = held + spare if self.most is None else min(self.most, held + spare)
        if held + size > most:
            for _, found, path in files:
                if held + size <= most - most // 8:
                    break
                # Another server that shares the store may have evicted it first.
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)
                    held -= found
                self._held.discard(str(path.relative_to(self.path)))
        self._bytes = held
        return held + size <= most


def _files(root: Path) -> Iterator[tuple[int, int, Path]]:
    """Every file of the store at `root`, its last read and its bytes first; one gone meanwhile is none."""
    for path in root.glob("*/*"):
        with contextlib.suppress(OSError):
            found = path.stat()
            yield found.st_mtime_ns, found.st_size, path


def _nbytes(shape: tuple[int, ...], dtype: np.dtype) -> int:
    return int(np.prod(shape)) * dtype.itemsize


def _described(shapes: Variables) -> list[tuple[tuple[int, ...], np.dtype]]:
    """Each leaf's shape and dtype of a tree of one place's (`[1, ...]`), the place's axis dropped."""
    return [(tuple(leaf.shape[1:]), np.dtype(leaf.dtype)) for leaf in jax.tree.leaves(shapes)]


def store_identity(model: nn.Module, variables: Variables, lookahead: int,
                   shapes: Mapping[Kind, Variables]) -> str:
    """The name of everything a prefix's keys depend on but its tokens: `model`'s settings and the code that
    computes with them, the values of its `variables` as they are served (an adapter's among them), the
    tokens past a page its keys read (`dew.inference.pages.Pages.lookahead`) and the `shapes` an entry's
    leaves take. Every process of a server's mesh calls it together."""
    from dew._builds import file_digest
    from dew._code import whole_digest
    from dew.checkpoints._integrity import _digest as tree_digest

    modules: set[str] = set()
    settings = _stated(model, modules)
    # Dew's own code is digested whole; a model or a setting another module defines, by that module's file.
    files = {name: vars(module).get("__file__") for name in modules
             if name.partition(".")[0] != "dew" and (module := sys.modules.get(name)) is not None}
    code = [whole_digest(), sorted([name, file_digest(path)] for name, path in files.items() if path)]
    leaves = sorted([kind, [[list(shape), str(dtype)] for shape, dtype in _described(tree)]]
                    for kind, tree in shapes.items())
    stated = [FORMAT, settings, code, tree_digest(variables), lookahead, leaves]
    return hashlib.blake2b(json.dumps(stated).encode(), digest_size=16).hexdigest()


type Setting = (None | bool | int | float | str | type | types.FunctionType | enum.Enum | np.dtype
                | np.generic | np.ndarray | jax.Array | functools.partial | nn.Module
                | Mapping[str, Setting] | Collection[Setting])
"""What a model's field holds, a dataclass of them (a mixer, a cache layout) besides."""


def _stated(value: Setting, modules: set[str]) -> JSON:
    """A model's setting `value` in plain data alike in every process, the modules that define it added to
    `modules`; refused where only this process can tell it from another: a function made within a function,
    by what it closes over, or one typed into a session, which no file holds."""
    def named(made: type | types.FunctionType) -> str:
        typed = made.__module__ == "__main__" and "__file__" not in vars(sys.modules["__main__"])
        if typed or "<locals>" in made.__qualname__:
            raise ValueError("a prefix store names its pages by the model that computes them, and "
                             f"{made.__module__}.{made.__qualname__}, a setting of this one, is made within "
                             f"{'a session' if typed else 'a function'}, so no other process can tell what "
                             "it does; define it in a module, or serve without prefix_store")
        modules.add(made.__module__)
        return f"{made.__module__}.{made.__qualname__}"

    def each(parts: Iterable[Setting]) -> list[JSON]:
        return [_stated(part, modules) for part in parts]

    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    if isinstance(value, np.dtype):
        return ["dtype", value.name]
    if isinstance(value, (type, types.FunctionType)):
        return named(value)
    if isinstance(value, enum.Enum):
        return [named(type(value)), value.name]
    if isinstance(value, functools.partial):
        return ["partial", *each((value.func, value.args, value.keywords))]
    if isinstance(value, Mapping):
        return ["mapping", *sorted(([repr(key), _stated(part, modules)] for key, part in value.items()),
                                   key=repr)]
    if isinstance(value, (tuple, list)):
        return [type(value).__name__, *each(value)]
    if isinstance(value, (set, frozenset)):
        return ["set", *sorted(each(value), key=repr)]
    if isinstance(value, (np.ndarray, np.generic, jax.Array)):
        hasher = hashlib.blake2b(digest_size=16)
        array_fingerprint(hasher, np.asarray(value))
        return ["array", hasher.hexdigest()]
    if dataclasses.is_dataclass(value):
        return [named(type(value)), *([field.name, _stated(getattr(value, field.name, None), modules)]
                                      for field in dataclasses.fields(value) if field.name != "parent")]
    raise ValueError("a prefix store names its pages by the model that computes them, and a "
                     f"{type(value).__qualname__}, a setting of this one, has no name another process "
                     "shares; serve without prefix_store")
