"""A prefix cache's pages kept in files (`PagedKV.prefix_store`): past what the host's memory holds, and past
the server that computed them.

A file holds one prefix page, or one row state a prefix is read with (`dew.inference.pages.States`), named by
the chained hash of every token its keys depend on (`dew.inference.pages.prefix_hashes`) in a directory named
by everything else they depend on (`store_identity`): the settings they are served by, the weights' values,
the code that computes them, the layout. A server whose weights change reads and writes another directory, so
no page outlives what computed it, and servers of one model share one. Every server counts what the store
holds in one record, under one lock (`PrefixStore._cleared`), and no file but the store's own is counted or
evicted (`_files`).

Nothing a step runs waits for a file. A page is written behind the steps, dropped where more wait to be
written than the store has `room` for, and read ahead of its request's seat, which waits for its own reads as
it waits for a page another request is writing. What is there is the directory's to say, looked for as each
request comes, so a server reads what any other wrote meanwhile (`PrefixStore.find`). A file another server
evicted, a crash tore or a disk damaged is a miss: its pages are computed again. So are those of a file the
disk or its permissions refuse, which stays where it is, each refusal counted and its cause logged
(`PrefixStore.refused`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import functools
import hashlib
import importlib.metadata
import io
import itertools
import json
import logging
import math
import os
import re
import secrets
import shutil
import threading
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple, Self
from weakref import WeakValueDictionary, finalize

import jax
import numpy as np
from filelock import FileLock
from flax import linen as nn

from dew._files import Unlocking, locked, reserved, write_atomically
from dew.batch import Variables
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.nn.progress import Progress
from dew.nn.protocols import Layered
from dew.telemetry.records import traceback_text

if TYPE_CHECKING:
    from jaxlib._jax import Device

_log = logging.getLogger(__name__)

type Kind = Literal["page", "state"]
"""What an entry of the store is: a prefix page's keys and values, or the row state after one."""

FORMAT = 1
"""The layout of the store's files: an entry's leaves' bytes in order, then their checksum (`CHECKED`)."""
CHECKED = 4
"""The bytes of an entry's checksum, a CRC-32 after its leaves."""


@dataclasses.dataclass(frozen=True)
class EntryLayout:
    """How an entry lies in its file (`FORMAT`): its `leaves`' shapes and dtypes in the order their bytes
    follow one another, then their checksum (`CHECKED`)."""

    leaves: tuple[tuple[tuple[int, ...], np.dtype], ...]

    @classmethod
    def of(cls, places: Variables) -> Self:
        """An entry's of a tree of `places` (`[places, ...]` each leaf), in the tree's order."""
        return cls(tuple((tuple(leaf.shape[1:]), np.dtype(leaf.dtype)) for leaf in jax.tree.leaves(places)))

    @property
    def sizes(self) -> list[int]:
        """Each leaf's bytes."""
        return [math.prod(shape) * dtype.itemsize for shape, dtype in self.leaves]

    @property
    def filed(self) -> int:
        """The bytes of its file."""
        return sum(self.sizes) + CHECKED

    def framed(self, leaves: Sequence[np.ndarray]) -> list[np.ndarray]:
        """What its file holds of `leaves`, in order."""
        parts = [np.ascontiguousarray(leaf).reshape(-1).view(np.uint8) for leaf in leaves]
        return [*parts, np.frombuffer(_checksum(parts), np.uint8)]

    def read(self, stored: np.ndarray) -> list[np.ndarray] | None:
        """The leaves a file's `stored` bytes hold; None where it is cut short or damaged."""
        if len(stored) != self.filed:
            return None
        *parts, checksum = np.split(stored, np.cumsum(self.sizes))
        if checksum.tobytes() != _checksum(parts):
            return None
        return [part.view(dtype).reshape(shape)
                for part, (shape, dtype) in zip(parts, self.leaves, strict=True)]


def _checksum(parts: Iterable[np.ndarray]) -> bytes:
    """The checksum of `parts`' bytes one after another, as an entry's file ends in it."""
    return functools.reduce(lambda found, part: zlib.crc32(part, found), parts, 0).to_bytes(CHECKED, "little")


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
    pages: int = 0
    """The full pages the prompt shares once every read is done and found."""

    @property
    def ready(self) -> bool:
        """Whether every read is done, whatever it found."""
        return all(entry.reading.done() for entry in self.entries)


class Found(NamedTuple):
    """The entries of a prompt's pages the store holds (`PrefixStore.find`), by their pages' digests."""

    pages: frozenset[bytes] = frozenset()
    states: frozenset[bytes] = frozenset()


class NoRoom(OSError):
    """A store with no room for an entry, whatever gives way."""


class Opening(NamedTuple):
    """A directory of `store` found and ready to be read and written (`PrefixStore.opening`)."""

    store: PrefixStore
    identity: str
    layouts: Mapping[Kind, EntryLayout]
    """How each kind's entries lie in their files."""


class PrefixStore:
    """Prefix pages and row states in files under `path`, of at most `most` bytes (None for what its disk
    holds beyond `dew.data.retention.DISK_HEADROOM`) over every server that shares it, each holding it to the
    least that any of them names while it serves (`_quota`), the least recently read evicted first; at most
    `room` entries wait to be written. `use` names the directory a server's weights read and write. Its
    methods are the serving thread's; its files are its own threads'."""

    def __init__(self, path: str | os.PathLike[str], most: int | None, room: int) -> None:
        self.path = Path(path)
        self.most = most
        self.room = room
        self.dropped = 0
        """The entries not written, the store having no room for them as they came."""
        self.refused = 0
        """The files the disk or their permissions refused to a read, each entry's pages computed again."""
        self._causes: set[int | None] = set()
        """The errors those reads raised, by number, each logged once."""
        self._counting = threading.Lock()
        """Held by a reader as it counts one (`_refusal`): several read at once."""
        self._full = False
        """Whether an entry found no room on the disk, which is said once."""
        self._identity = ""
        self._layouts: Mapping[Kind, EntryLayout] = {}
        """`Opening.layouts` of the directory in use."""
        self._held: set[str] = set()
        """The files this server found or wrote there and has not found gone since, by their paths under the
        store's: a hint that spares copying an entry off the devices for a file that is there (`wants`), which
        its write settles under the store's lock (`_claimed`)."""
        self._writing: set[str] = set()
        """The files waiting to be written, and the one being written."""
        self._entries: WeakValueDictionary[str, Entry] = WeakValueDictionary()
        self.read_ended: Callable[[], None] = _nothing
        """Called, on a reader's thread, as each read ends."""
        self._names_most = False
        """Whether the servers that share the store read this one's `most` (`_named`)."""
        self._readers = ThreadPoolExecutor(thread_name_prefix="dew-prefix-read")
        self._writer = ThreadPoolExecutor(1, thread_name_prefix="dew-prefix-write")

    def opening(self, identity: str, shapes: Mapping[Kind, Variables]) -> Opening:
        """The directory of `identity` (`store_identity`), made where there is none, each kind's entry of its
        `shapes` (one place's); what the store reads and writes is as it was until `use` takes it."""
        layouts: dict[Kind, EntryLayout] = {kind: EntryLayout.of(tree) for kind, tree in shapes.items()}
        largest = max(layout.filed for layout in layouts.values())
        if self.most is not None and largest > self.most:
            raise ValueError(f"store_bytes ({self.most}) holds none of this server's prefix entries, of up "
                             f"to {largest} bytes each")
        (self.path / identity).mkdir(parents=True, exist_ok=True)
        return Opening(self, identity, layouts)

    def use(self, opening: Opening) -> None:
        """Read and write under `opening` from now on. A directory left with no entry goes: a run's reloads
        would leave one a version."""
        if self._identity not in ("", opening.identity):
            with contextlib.suppress(OSError):
                (self.path / self._identity).rmdir()
        self._identity, self._layouts = opening.identity, opening.layouts
        if self.most is not None and not self._names_most:
            self._named(self.most)
            self._names_most = True

    def _named(self, most: int) -> None:
        """Name `most` to every server that shares the store (`_quota`) as long as this one lives: a file that
        holds the number in its name, locked all that while, so one a crash left is told from it. The store
        is held to it at once."""
        path = self.path / f".prefix.most-{most}-{secrets.token_hex(8)}"
        with self._locked():
            file = Unlocking(path, "x+")
            locked(file)
            finalize(self, _withdrawn, file, path)
            self._trimmed()

    def _quota(self) -> int | None:
        """The most bytes the store may hold, read under its lock: the least any server that shares it names
        (`_named`), None where none names any. A name whose server is gone goes too."""
        least = self.most
        for path in self.path.glob(".prefix.most-*"):
            if (named := MOST.fullmatch(path.name)) is None:
                continue
            if _live(path):
                least = int(named[1]) if least is None else min(least, int(named[1]))
            else:
                with contextlib.suppress(OSError):
                    path.unlink()
        return least

    def _name(self, kind: Kind, digest: bytes) -> str:
        return _filed_as(self._identity, kind, digest)

    def find(self, digests: Sequence[bytes], holds: Callable[[bytes], bool], *,
             stateful: bool) -> Future[Found]:
        """Look, on a reader's thread, for the entries of a prompt's full pages, `digests`: those the server
        lacks (`holds`, asked here), as far as it or the store has every one, and where a prefix is read with
        a row state (`stateful`) the deepest state among them."""
        own, there = [holds(digest) for digest in digests], functools.partial(self._there, self._identity)

        def found() -> Found:
            pages: list[bytes] = []
            deep = 0
            for digest, held in zip(digests, own, strict=True):
                if not held:
                    if not there("page", digest):
                        break
                    pages.append(digest)
                deep += 1
            states = (digest for digest in reversed(digests[:deep] if stateful else ())
                      if there("state", digest))
            return Found(frozenset(pages), frozenset(itertools.islice(states, 1)))

        looking = self._readers.submit(found)
        looking.add_done_callback(lambda _: self.read_ended())
        return looking

    def _there(self, identity: str, kind: Kind, digest: bytes) -> bool:
        """Whether the store holds the entry of `digest` under `identity`, the one a prompt was looked for
        under; a disk or permission that refuses to say is counted and told (`_refusal`)."""
        name = _filed_as(identity, kind, digest)
        try:
            os.stat(self.path / name)
        except (FileNotFoundError, NotADirectoryError):
            self._held.discard(name)
            return False
        except OSError as failure:
            self._refusal(failure)
            return False
        self._held.add(name)
        return True

    def _refusal(self, failure: OSError) -> None:
        """Count a file the disk or its permissions refused, and log the first of each cause."""
        with self._counting:
            self.refused += 1
            said = failure.errno in self._causes
            self._causes.add(failure.errno)
        if not said:
            _log.error("a prefix entry could not be read, and its pages are computed again, as those of any "
                       "other refused so: %s", str(failure))

    def fetch(self, digests: Sequence[bytes], shared: int, holds: Callable[[bytes], bool], found: Found, *,
              stateful: bool) -> Fetch:
        """Start reading what lets a prompt share its full pages, `digests`, past the first `shared` it can
        already: each page the server lacks (`holds`), as far as it has every one or the store was `found` to,
        and where a prefix is read with a row state (`stateful`), as deep as the store has one, that state,
        whose pages may all be the server's still. A prompt the store takes no further reads nothing."""
        deep = shared
        while deep < len(digests) and (holds(digests[deep]) or digests[deep] in found.pages):
            deep += 1
        while stateful and deep > shared and digests[deep - 1] not in found.states:
            deep -= 1
        wanted: list[tuple[Kind, bytes]] = [("page", digest) for digest in digests[shared:deep]
                                            if not holds(digest)]
        if stateful and deep > shared:
            wanted.append(("state", digests[deep - 1]))
        return Fetch(tuple(self._entry(kind, digest) for kind, digest in wanted), deep)

    def _entry(self, kind: Kind, digest: bytes) -> Entry:
        """The entry of `digest`, its read shared by every request that wants it."""
        name = self._name(kind, digest)
        entry = self._entries.get(name)
        if entry is None:
            entry = self._entries[name] = Entry(self._readers.submit(self._read, name, self._layouts[kind]))
            entry.reading.add_done_callback(lambda _: self.read_ended())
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
        self._writer.submit(self._write, name, self._layouts[kind], leaves).add_done_callback(_reported)

    def flush(self) -> None:
        """Return once every entry offered so far is written or dropped."""
        self._writer.submit(lambda: None).result()

    def _read(self, name: str, layout: EntryLayout) -> list[np.ndarray] | None:
        """The leaves the file `name` holds as `layout` lays them, now the most recently read; None where it
        is gone, cut short or damaged, or refused by the disk or its permissions (`_refusal`), which says
        nothing of the file."""
        path = self.path / name
        try:
            stored = np.frombuffer(path.read_bytes(), np.uint8)
        except FileNotFoundError:
            self._held.discard(name)
            return None
        except OSError as failure:
            self._refusal(failure)
            return None
        if (found := layout.read(stored)) is None:
            self._held.discard(name)
            _log.warning("a prefix entry was damaged on disk, and is computed again: %s", path)
            with contextlib.suppress(OSError):
                path.unlink()
            return None
        # By its modification time: a mount may keep no access times (`noatime`).
        with contextlib.suppress(OSError):
            os.utime(path)
        return found

    def _write(self, name: str, layout: EntryLayout, leaves: list[np.ndarray]) -> None:
        """Write `leaves` as the file `name`, as `layout` lays them, whole or not at all, where no server has
        or writes it now, once the store has room for it. A disk that takes no more keeps no entry and stops
        no request."""
        path = self.path / name
        try:
            with self._claimed(path, layout.filed) as file:
                if file is not None:
                    for part in layout.framed(leaves):
                        file.write(part)
        except NoRoom as failure:
            if not self._full:
                self._full = True
                _log.warning("%s: entries are kept again once it has some", str(failure))
        except OSError as failure:
            _log.warning("a prefix entry was not stored: %s", str(failure))
        finally:
            self._writing.discard(name)

    @contextlib.contextmanager
    def _claimed(self, path: Path, size: int) -> Iterator[io.BufferedWriter | None]:
        """A file to write the entry `path` of `size` bytes to, the store's room for them taken (`_cleared`),
        published as `path` once the block ends, or gone where it raises; None where the store holds the entry
        or another server is writing it. The file's name is the entry's own, made and held locked under the
        store's lock until it is published under it, so one server at a time writes an entry and takes its
        bytes once, and no server's eviction finds the file free, as it finds one a crash left (`_live`)."""
        name = str(path.relative_to(self.path))
        path.parent.mkdir(parents=True, exist_ok=True)
        writing = path.with_name(f".dew-{hashlib.blake2b(name.encode(), digest_size=16).hexdigest()}.tmp")
        with self._locked():
            file = None
            if path.exists():
                self._held.add(name)
            elif not writing.exists() or not _live(writing):
                writing.unlink(missing_ok=True)
                file = Unlocking(writing, "x+")
                locked(file)
        if file is None:
            yield None
            return
        written = False
        try:
            self._cleared(size, file)
            writer = io.BufferedWriter(file)
            yield writer
            writer.detach()
            written = True
        finally:
            # Published or gone under the lock it was claimed under: past it, its name may be another
            # server's write.
            with self._locked():
                file.close()
                if written:
                    os.replace(writing, path)
                    # It counts now as any against a bound named since it took its room: held before that,
                    # so where it gives way itself it is one to write again (row 19621).
                    self._held.add(name)
                    self._trimmed()
                else:
                    writing.unlink(missing_ok=True)

    def _locked(self) -> FileLock:
        """The lock every server that shares the store counts and evicts under."""
        return FileLock(str(self.path / ".prefix.lock"))

    def _recorded(self) -> int | None:
        """The bytes the store holds by its record, read under its lock; None where it has none, or one a
        crash left empty."""
        record = self.path / RECORD
        said = record.read_text() if record.is_file() else ""
        return int(said) if said.isdecimal() else None

    def _trimmed(self) -> None:
        """Hold the store, under its lock, to what every server that shares it allows now (`_quota`; row
        19593: a lower bound held from the next write on, and a server that only read stayed past its own)."""
        quota, held = self._quota(), self._recorded()
        if quota is not None and (held is None or held > quota):
            held, _ = self._evicted(0, 0, quota)
            write_atomically(self.path / RECORD, str(held), durable=False)

    def _cleared(self, size: int, file: Unlocking) -> None:
        """Take `size` more bytes of the store for the new `file`, once the entries least recently read, of
        every server's directory, gave way to them: `NoRoom` where they leave none. Every server that shares
        the store counts in one record under one lock, each write its bytes before it writes them and its
        file's blocks taken of the disk then (`reserved`), so another's reading of the disk's free bytes and
        its walk both count them (row 19528: a file only as long as it would be took none, and two writes at
        once each found the one's room free). A write that failed or a file removed since leaves the record
        more than the store holds, never less, and the next walk counts it again. The store holds at most what
        every server serving from it allows (`_quota`; row 19574: each held it to its own, so one that named
        more, or none, filled it past another's). An eviction leaves an eighth of the store free, so a full
        one walks its files once in that many bytes written."""
        from dew.data.retention import DISK_HEADROOM

        record = self.path / RECORD
        with self._locked():
            spare = shutil.disk_usage(self.path).free - DISK_HEADROOM
            held, quota = self._recorded(), self._quota()
            if held is None or size > spare or (quota is not None and held + size > quota):
                held, most = self._evicted(size, spare, quota)
                if held + size > most:
                    write_atomically(record, str(held), durable=False)
                    raise NoRoom(errno.ENOSPC, "the prefix store has no room for an entry", str(self.path))
            reserved(file, size)
            write_atomically(record, str(held + size), durable=False)

    def _evicted(self, size: int, spare: int, quota: int | None) -> tuple[int, int]:
        """The bytes the store's files hold and the most they may, `quota` where one is named, the disk having
        `spare` more to give, once those least recently read gave way where `size` more do not fit: entries,
        and writes a crash left, none a server still makes (`_live`)."""
        files = sorted(_files(self.path))
        held = sum(found for _, found, _ in files)
        most = held + spare if quota is None else min(quota, held + spare)
        if held + size > most:
            for _, found, path in files:
                if held + size <= most - most // 8:
                    break
                if WRITING.fullmatch(path.name) and _live(path):
                    continue
                # A server that reads a damaged file removes it, under no lock.
                with contextlib.suppress(OSError):
                    path.unlink(missing_ok=True)
                    held -= found
                self._held.discard(str(path.relative_to(self.path)))
                # A directory whose last entry went goes too: the weights it was of are served no more, or
                # their next write makes it again.
                if path.parent.name != self._identity:
                    with contextlib.suppress(OSError):
                        path.parent.rmdir()
        return held, most


RECORD = ".prefix.bytes"
"""The file that says how many bytes the store holds (`PrefixStore._cleared`)."""
IDENTITY = re.compile(r"[0-9a-f]{32}")
"""A directory's name (`store_identity`)."""
ENTRY = re.compile(r"(page|state)-[0-9a-f]+")
"""An entry's name (`PrefixStore._name`)."""
WRITING = re.compile(r"\.dew-[0-9a-f]+\.tmp")
"""A write in progress, or one a crash left (`dew._files.replacing`)."""
MOST = re.compile(r"\.prefix\.most-(\d+)-[0-9a-f]+")
"""A file by which a server names the most bytes it lets the store hold (`PrefixStore._named`)."""


def _filed_as(identity: str, kind: Kind, digest: bytes) -> str:
    """The file of `digest`'s entry in the directory of `identity`, by its path under the store's."""
    return f"{identity}/{kind}-{digest.hex()}"


def _nothing() -> None:
    """What a store calls as its reads end while no server waits on them."""


def _withdrawn(file: Unlocking, path: Path) -> None:
    """Take back what a store that is gone named (`PrefixStore._named`)."""
    file.close()
    with contextlib.suppress(OSError):
        path.unlink()


def _live(path: Path) -> bool:
    """Whether some server still holds the file at `path`: a write in progress (`PrefixStore._room`) or what
    it lets the store hold (`_named`), locked as long as it does, where nobody holds one a crash left."""
    try:
        with Unlocking(path, "r+") as file:
            locked(file, wait=False)
    except BlockingIOError:
        return True
    except OSError:
        # Published, or gone, since the store was walked.
        return True
    return False


def _files(root: Path) -> Iterator[tuple[int, int, Path]]:
    """Every file of the store at `root`, its last read and its bytes first, and none of any other's under it:
    a path given may hold more than the store. One gone meanwhile is none, a directory's among them (a reload
    leaves it, `PrefixStore.use`), and so is a write that has taken no room yet, which holds none and is not
    locked until it does."""
    for directory in root.iterdir():
        if not IDENTITY.fullmatch(directory.name):
            continue
        try:
            paths = list(directory.iterdir())
        except (FileNotFoundError, NotADirectoryError):
            continue
        for path in paths:
            if ENTRY.fullmatch(path.name) or WRITING.fullmatch(path.name):
                with contextlib.suppress(OSError):
                    if (found := path.stat()).st_size:
                        yield found.st_mtime_ns, found.st_size, path


def _reported(written: Future[None]) -> None:
    """Say what ended a write that no disk's refusal did (`PrefixStore._write`): nothing waits for one."""
    if (failure := written.exception()) is not None:
        _log.error("a prefix entry was not stored\n%s", traceback_text(failure))


def store_identity(model: nn.Module, variables: Variables, shapes: Mapping[Kind, Variables], *,
                   progress: Progress, prng: str | None, lookahead: int, devices: Iterable[Device],
                   alone: bool, tables: HeldRows = NO_TABLES) -> str:
    """The name of everything a prefix's keys depend on but its tokens: the settings of `model`, over a pool
    of whatever size, split over whatever rows, and the code that computes with them; the numerics in effect,
    which a server calls this under as its steps trace (`generation.numerics`, and JAX's own matmul precision,
    which numerics that name no product's leave), and the kernels a block or a run names for its ops
    (`dew.kernels.use`), whose keys are on par with the picks' and not their bits (row 19529); the kinds of
    the `devices` that compute them, for which Dew picks its kernels, and the jaxlib that compiles them; the
    point of its run it serves (`progress`); the values of
    the `variables` as they are served, an adapter's among them, a host table `tables` names at its own rows
    (row 19475), however many devices the pool pads it to; the PRNG implementation of the rows' keys
    where the cache rounds by them (`prng`, else None); the tokens past a page its keys read
    (`dew.inference.pages.Pages.lookahead`); and the `shapes` an entry's leaves take. Refused where a setting
    has no statement another process could make of it (`dew._stated.stated`). Every process of the job calls
    it together, but for a server on one process's devices, `alone`, which asks no other."""
    from dew import _cache
    from dew._code import whole_digest
    from dew._stated import Unestablished, stated
    from dew.checkpoints._integrity import _digest as tree_digest
    from dew.collective import collective_host
    from dew.nn.kernels.generation import numerics

    assert isinstance(model, Layered), "a paged model declares its cache's layout"
    alike = model.with_kv_cache(dataclasses.replace(model.kv_cache, pages=None, groups=1))
    point = jax.device_get(progress) if alone else collective_host(progress, phase="the served progress")
    kinds = sorted({(device.platform, device.device_kind) for device in devices})
    settings = [alike, numerics(), jax.config.jax_default_matmul_precision, _cache.KERNEL_CHOICES.value,
                kinds, importlib.metadata.version("jaxlib"), point, prng, lookahead]
    try:
        served = stated(settings, "a prefix store's settings", installed=True)
    except Unestablished as refused:
        raise ValueError(f"a prefix store names its pages by what computes them, and {refused}; serve "
                         "without prefix_store, or by settings another process can state") from refused
    leaves = sorted([kind, [[list(shape), str(dtype)] for shape, dtype in EntryLayout.of(tree).leaves]]
                    for kind, tree in shapes.items())
    # Dew's own code is digested whole; a user's, and an installed plugin's, by what the settings read of it.
    name = [FORMAT, served, whole_digest(), tree_digest(variables, tables, alone=alone), leaves]
    return hashlib.blake2b(json.dumps(name).encode(), digest_size=16).hexdigest()
