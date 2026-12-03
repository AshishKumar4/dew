"""The CI store on a shared filesystem (the train CI's fleet's, Lambda's `dew-ci` mounted on every node at
/lambda/nfs/dew-ci): `r2.Store`'s contract, the R2 Worker's, kept over files, so every caller of a store moves
to it by its URL alone (`r2.opened`, file:///lambda/nfs/dew-ci/<root>).

An object is a directory of versions: `<root>/<key>.v/<version>`, each version a file written whole and linked
into its place by `os.link`, which creates the name only where it is free, atomically on the server whatever
node asks (NFS's LINK; a filesystem's link(2) under a mount without a server alike). Its newest version is the
object, its version its ETag. A write conditional on an ETag (If-Match) links the version after it, so it
fails, `Conflict`, wherever another write took that version first, however late or replayed it arrives; one on
no object (If-None-Match: *) links the first; an unconditional one links the version after the newest it read,
again where another beat it. So the compare-and-swap the epochs of records.py need (a late or replayed green
never puts back an epoch a red revoked, records.py `begun`) holds with no lock, which a shared filesystem may
not honour across nodes. Versions before the newest two are emptied by their writer, their names kept, so none
is ever free to be won again; a reader that finds one emptied or gone reads again."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import time
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

from tools.armada import r2

VERSIONS = ".v"
"""The suffix of an object's directory of versions."""
WIDTH = 12
"""The digits a version's name holds, so a directory's names sort as their versions do."""
KEPT = 2
"""The newest versions an object keeps; older ones its writer removes."""
TRIES = 32
"""The reads an unconditional write or a read retries past versions another writer took or emptied."""
STAMP_SECONDS = 3600
"""How stale a read finds its version's last use before it stamps it now (`read`): one metadata write a key an
hour at most, which the age trim reads as the key's last use (`trimmed`)."""
TRIM_ABOVE = int(1.8 * 2**40)
"""The store's used bytes past which it is trimmed (`trimmed`): its filesystem's ceiling is 2 TiB (Main,
2026-12-03)."""
TRIM_TO = int(1.6 * 2**40)
"""The used bytes a trim brings the store down to."""
HELD_SECONDS = 3 * 3600
"""How recently used a key is never trimmed: past any task that may hold it (a read's stamp is up to
`STAMP_SECONDS` old, a task runs 30 minutes at most), with room. The store has no lock, as a shared filesystem
honours none across nodes: this fence is the trim's (Main, 2026-12-03)."""


class FileBody:
    """A version's bytes as `r2.Body` gives an answer's: at most `limit` read in all, past them a
    ValueError."""

    def __init__(self, data: bytes, limit: int, what: str):
        if len(data) > limit:
            raise ValueError(f"{what}: {len(data)} bytes, past the {limit} read")
        self.data, self.at = data, 0

    def read(self, size: int = -1) -> bytes:
        end = len(self.data) if size < 0 else min(len(self.data), self.at + size)
        chunk, self.at = self.data[self.at:end], end
        return chunk

    def whole(self) -> bytes:
        return self.read()


@dataclass(frozen=True)
class FileStore:
    """The store rooted at `root`, a directory every node shares. Immutable, so threads share one."""

    root: Path

    def versions(self, key: str) -> Path:
        return self.root / f"{key}{VERSIONS}"

    def newest(self, key: str) -> int:
        """The newest version of `key`, 0 where it has none. A key with no directory yet is given one, empty
        (no key, `listed`): a mount that cached its absence would read it absent long after another node wrote
        it (dew-ci, 2026-12-03: 15 s and more), where it reads a directory it holds again as soon as it
        changes (in 20 to 60 ms)."""
        try:
            names = os.listdir(self.versions(key))
        except FileNotFoundError:
            self.versions(key).mkdir(parents=True, exist_ok=True)
            names = os.listdir(self.versions(key))
        return max((int(name) for name in names if name.isdigit()), default=0)

    def read(self, key: str) -> tuple[int, bytes | None]:
        """`key`'s newest version and its bytes; (0, None) where it has none. A version a later writer emptied
        between the listing and the open is read past."""
        for _ in range(TRIES):
            version = self.newest(key)
            if not version:
                return 0, None
            path = self.versions(key) / f"{version:0{WIDTH}d}"
            try:
                data = path.read_bytes()
            except FileNotFoundError:
                continue
            # Emptied by a writer past it (`linked`): no write is empty, so it is read again.
            if data:
                self.stamped(path)
                return version, data
        raise r2.Unavailable(f"{key}: its versions changed under every read")

    @staticmethod
    def stamped(path: Path) -> None:
        """Version `path`'s last use made now where it is older than `STAMP_SECONDS` (its mtime, which a trim
        reads); one a writer emptied or removed meanwhile is past stamping."""
        with contextlib.suppress(FileNotFoundError):
            if time.time() - path.stat().st_mtime > STAMP_SECONDS:
                os.utime(path)

    def linked(self, key: str, version: int, body: bytes) -> bool:
        """`body` made version `version` of `key` where that version is free (`os.link`, which fails where
        another took it); its older versions past `KEPT` emptied. Whether it was."""
        directory = self.versions(key)
        directory.mkdir(parents=True, exist_ok=True)
        temporary = directory / f".{uuid.uuid4().hex}"
        with open(temporary, "wb") as written:
            written.write(body)
            written.flush()
            os.fsync(written.fileno())
        try:
            os.link(temporary, directory / f"{version:0{WIDTH}d}")
        except FileExistsError:
            return False
        finally:
            temporary.unlink()
        for name in os.listdir(directory):
            if name.isdigit() and int(name) <= version - KEPT:
                with contextlib.suppress(FileNotFoundError):
                    os.truncate(directory / name, 0)
        return True

    def written(self, key: str, body: bytes, headers: Mapping[str, str]) -> None:
        """`body` written at `key`, on `headers`' condition (If-Match: an ETag; If-None-Match: *): `Conflict`
        where it does not hold or another write took the version it would make."""
        given = {name.lower(): value for name, value in headers.items()}
        if "if-match" in given:
            after = int(given["if-match"].strip('"'))
            if self.newest(key) != after or not self.linked(key, after + 1, body):
                raise r2.Conflict(f"{key}: not at version {after}")
            return
        if given.get("if-none-match") == "*":
            if self.newest(key) or not self.linked(key, 1, body):
                raise r2.Conflict(f"{key}: written already")
            return
        for _ in range(TRIES):
            if self.linked(key, self.newest(key) + 1, body):
                return
        raise r2.Unavailable(f"{key}: every version it reached was taken")

    def listed(self, prefix: str) -> list[str]:
        """Every key under `prefix` (a string's prefix, as the Worker's listing takes it), without it,
        sorted."""
        base = self.root / prefix.rpartition("/")[0] if "/" in prefix else self.root
        found = []
        for directory, names, _ in os.walk(base):
            for name in list(names):
                if name.endswith(VERSIONS):
                    key = os.path.relpath(Path(directory) / name, self.root)[:-len(VERSIONS)]
                    # A directory a reader made (`newest`) holds no version: no key.
                    held = os.listdir(Path(directory) / name)
                    if key.startswith(prefix) and any(each.isdigit() for each in held):
                        found.append(key[len(prefix):])
                    names.remove(name)
        return sorted(found)

    @contextlib.contextmanager
    def request(self, method: str, key: str = "", *, query: Mapping[str, str] | None = None,
                headers: Mapping[str, str] | None = None, body: bytes | None = None,
                limit: int = r2.MAX_BYTES, until: float | None = None) -> Iterator[r2.Reply]:
        """`r2.Store.request`'s answer to `method` on `key`, from the files: a key or a body the Worker would
        refuse is a ValueError; a write whose condition fails `Conflict`; any other failure of the filesystem
        `Unavailable`. A listing (`query`'s `list`) answers every key in one page."""
        if key and not r2.valid(key):
            raise ValueError(f"the store takes no key {key!r}")
        if body is not None and not r2.CONTRACT["min_bytes"] <= len(body) <= r2.MAX_BYTES:
            raise ValueError(f"a body of {len(body)} bytes, outside the store's "
                             f"{r2.CONTRACT['min_bytes']} to "
                             f"{r2.MAX_BYTES}")
        if until is not None and time.monotonic() >= until:
            raise r2.Unavailable(f"{method} {key}: no time left to ask")
        try:
            if method == "GET" and not key and query and "list" in query:
                page = json.dumps({"keys": self.listed(query["list"]), "cursor": None}).encode()
                yield r2.Reply(200, {}, FileBody(page, len(page), "a listing"))
            elif method in ("GET", "HEAD"):
                version, data = self.read(key)
                if data is None:
                    yield r2.Reply(404, {}, None)
                else:
                    tag = {"ETag": f'"{version}"', "Content-Length": str(len(data))}
                    read = None if method == "HEAD" else FileBody(data, limit, f"GET {key}")
                    yield r2.Reply(200, tag, read)
            elif method == "PUT":
                self.written(key, body or b"", headers or {})
                yield r2.Reply(200, {}, None)
            elif method == "DELETE":
                shutil.rmtree(self.versions(key), ignore_errors=True)
                yield r2.Reply(204, {}, None)
            else:
                raise r2.Refused(f"the store answers no {method}")
        except OSError as error:
            raise r2.Unavailable(f"{method} {key}: {error}") from error

    def get(self, key: str, limit: int = r2.MAX_BYTES, until: float | None = None) -> bytes | None:
        with self.request("GET", key, limit=limit, until=until) as reply:
            return None if reply.body is None else reply.body.whole()

    def put(self, key: str, body: bytes, until: float | None = None) -> None:
        with self.request("PUT", key, body=body, until=until):
            pass

    def delete(self, key: str) -> None:
        with self.request("DELETE", key):
            pass

    def keys(self, prefix: str, until: float | None = None) -> Iterator[str]:
        yield from self.listed(prefix)


def used_bytes(root: Path) -> int:
    """The bytes the filesystem holding `root` has in use, as its own accounting says (statvfs)."""
    found = os.statvfs(root)
    return (found.f_blocks - found.f_bfree) * found.f_frsize


def trimmed(root: Path, families: tuple[str, ...], above: int = TRIM_ABOVE, to: int = TRIM_TO,
            held: float = HELD_SECONDS, used: int | None = None) -> dict:
    """The store at `root` trimmed where its filesystem uses more than `above` bytes (`used`, measured where
    not given): keys of `families` alone (each a prefix of the names it may remove: payloads no write ever
    names conditionally, as a key removed begins its versions anew and a stale If-Match could hold again)
    removed whole, the least recently used first (each key's newest version's mtime, which writes set and
    reads stamp, `FileStore.stamped`), until the bytes they held bring it to `to`. A key used within `held`
    seconds is never removed. A trim, `{"used", "removed", "freed", "left"}`: the bytes in use measured, the
    keys removed and the bytes they held, and the bytes in use after."""
    measured = used_bytes(root) if used is None else used
    if measured <= above:
        return {"used": measured, "removed": 0, "freed": 0, "left": measured}
    fence = time.time() - held
    candidates = []
    for directory, names, _ in os.walk(root):
        for name in list(names):
            if not name.endswith(VERSIONS):
                continue
            names.remove(name)
            versions = Path(directory) / name
            key = os.path.relpath(versions, root)[:-len(VERSIONS)]
            if not key.startswith(families):
                continue
            last, size = 0.0, 0
            with contextlib.suppress(FileNotFoundError):
                for entry in os.scandir(versions):
                    found = entry.stat(follow_symlinks=False)
                    size += found.st_blocks * 512
                    if entry.name.isdigit():
                        last = max(last, found.st_mtime)
            if last and last < fence:
                candidates.append((last, size, versions))
    removed = freed = 0
    for _, size, versions in sorted(candidates):
        if measured - freed <= to:
            break
        shutil.rmtree(versions, ignore_errors=True)
        removed, freed = removed + 1, freed + size
    left = used_bytes(root) if used is None else measured - freed
    return {"used": measured, "removed": removed, "freed": freed, "left": left}


if __name__ == "__main__":
    import sys

    from tools.armada import records

    # python3 -m tools.armada.file_store trim ROOT: the store at ROOT trimmed of its test records' payloads
    # (records.PAYLOADS), what it did said as JSON.
    if sys.argv[1:2] != ["trim"] or len(sys.argv) != 3:
        sys.exit("usage: python3 -m tools.armada.file_store trim ROOT")
    print(json.dumps(trimmed(Path(sys.argv[2]), records.PAYLOADS)))
