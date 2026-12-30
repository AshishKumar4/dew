"""The one client of the R2 Worker (dew-xla-cache), and its contract, r2.json beside
this file: the bodies the Worker takes (none empty, and none past Cloudflare's request bound on the
account's plan) and its key rule. The Worker reads the same file, so the client refuses what the Worker
would before sending it.

One request path (`Store.request`) holds the Worker's protocol: the bearer token, the caller's User-Agent
(Cloudflare refuses urllib's own with error 1010 before the Worker sees it), no redirect followed (urllib's
would resend the token wherever the answer points), a body read as it arrives, to a bound and to the length
the Worker announced, and each status as an outcome or a typed error. A 404 and a 304 are answers; a refusal
(401, 403 or any other status) is `Refused`, an unmet precondition (409, 412) `Conflict`, and a Worker that is
busy or down (429, 5xx), or a request that did not complete, `Unavailable`. Each caller keeps its own policy:
what a failure costs it, and whether to retry. What sends a request is a `Sender`: the standard library's
(`urllib_send`, a connection a request) by default, `KeptSend` (a connection a thread keeps), or the caller's
own, such as a pooled one, which carries the same protocol.

The standard library alone: the result-cache client also runs before a test environment is installed."""

import contextlib
import hashlib
import http.client
import json
import os
import re
import socket
import threading
import time
import urllib.parse
import uuid
import zlib
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

CONTRACT = json.loads(Path(__file__).with_name("r2.json").read_text())
MAX_BYTES: int = CONTRACT["max_bytes"]
"""The largest body the Worker takes or gives."""
KEY = re.compile(CONTRACT["key"])
MIN_RATE = 2 ** 20
"""The slowest an answer's body may arrive, in bytes a second, past the request's `timeout`: one slower is
given up as `Unavailable`, as a stalled one is by the socket's own timeout (2026-11-03: a test cache's bundle
read 28 minutes before its group's first test, every wait within the socket's timeout)."""


class R2Error(Exception):
    """A request the Worker did not answer as asked."""


class Refused(R2Error):
    """A request the Worker refused: a token it does not take (401, 403) or another status that is no
    answer, a redirect among them."""


class Conflict(R2Error):
    """A precondition the object did not meet (409, 412)."""


class Unavailable(R2Error):
    """A Worker that is busy or down (429, 5xx), or a request that did not complete."""


class Malformed(R2Error):
    """An answer that is not what the Worker's contract says it gives (a listing that is no page of keys)."""


def valid(key: str) -> bool:
    """Whether the Worker takes `key` (r2.json): at most max_key_length characters of letters, digits and
    `._=-` in /-separated parts, none of them `..`."""
    return (len(key) <= CONTRACT["max_key_length"] and KEY.fullmatch(key) is not None
            and ".." not in key.split("/"))


class Stream(Protocol):
    """An answer's body as a sender gives it: read in pieces, each what one receive gives, then closed."""

    def read1(self, size: int, seconds: float) -> bytes:
        """At most `size` bytes, what one receive gives, waiting at most `seconds` for it (past them a
        TimeoutError); b"" at the body's end."""
        ...

    def close(self) -> None: ...


Sender = Callable[[str, str, Mapping[str, str], "bytes | None", float, "float | None"],
                  tuple[int, Mapping[str, str], Stream]]
"""What sends a request, `(method, url, headers, body, timeout, until)`, and gives its answer whatever its
status, as `(status, headers, body)`, following no redirect: each wait at most `timeout` seconds and, where a
caller gives `until` (a `time.monotonic` instant), the whole of it, connecting, sending and every receive of
its answer's headers, ended by then. A request that does not complete, and a body cut short while it is read,
raise an OSError (or http.client's HTTPException); everything else is the `Store`'s."""


class _Guard:
    """A request's sockets shut at `until`, which ends whatever receive or send waits on one then: its every
    wait, however many, within its caller's end. It watches each socket the request comes to use (`watch`):
    the one connected, TLS's wrapping of it, and the one its answer reads, even once a `Connection: close`
    answer detaches it from its connection. Disarmed (`disarm`) under the same lock it fires under, so once
    disarmed no shutdown follows, and whether it fired first says whether its connection may be kept. None
    (`until` None) guards nothing."""

    def __init__(self, until: float | None):
        self.lock = threading.Lock()
        self.fired = self.disarmed = False
        self.sockets: list[socket.socket] = []
        self.timer = None
        if until is not None:
            self.timer = threading.Timer(max(until - time.monotonic(), 0.0), self.fire)
            self.timer.daemon = True
            self.timer.start()

    @staticmethod
    def shut(sock: socket.socket) -> None:
        with contextlib.suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)

    def watch(self, sock: socket.socket | None) -> None:
        """`sock` shut at `until` too, at once where it has passed."""
        if sock is None:
            return
        with self.lock:
            if self.fired and not self.disarmed:
                self.shut(sock)
            elif sock not in self.sockets:
                self.sockets.append(sock)

    def fire(self) -> None:
        with self.lock:
            if self.disarmed:
                return
            self.fired = True
            for sock in self.sockets:
                self.shut(sock)

    def disarm(self) -> bool:
        """The guard stopped: True where it had not fired, its sockets untouched."""
        with self.lock:
            self.disarmed = True
            if self.timer is not None:
                self.timer.cancel()
            return not self.fired


def _connect(connection: http.client.HTTPConnection, guard: _Guard, until: float | None) -> None:
    """`connection` connected (its name resolved, its TCP and TLS handshakes) within `until` where one is
    given, its socket then watched by `guard`. A connect still going at `until` is left to finish on its own
    thread, which closes what it made; the caller is given a TimeoutError then."""
    if until is None:
        connection.connect()
        guard.watch(connection.sock)
        return
    outcome: dict[str, BaseException | bool] = {}
    abandoned = threading.Event()

    def connect() -> None:
        try:
            connection.connect()
            outcome["done"] = True
        except BaseException as error:  # handed to the caller below
            outcome["error"] = error
        if abandoned.is_set():
            connection.close()

    thread = threading.Thread(target=connect, daemon=True)
    thread.start()
    thread.join(max(until - time.monotonic(), 0.0))
    if thread.is_alive():
        abandoned.set()
        raise TimeoutError("the connection was not made in time")
    if isinstance(error := outcome.get("error"), BaseException):
        raise error
    guard.watch(connection.sock)


def _wait(timeout: float, until: float | None, what: str) -> float:
    """A wait of at most `timeout` seconds and what is left until `until` (none, None); a TimeoutError where
    nothing is left."""
    if until is None:
        return timeout
    left = until - time.monotonic()
    if left <= 0:
        raise TimeoutError(f"{what}: no time left")
    return min(timeout, left)


class _Answer:
    """An http.client answer as a `Stream`: each read one receive of its socket, bounded as asked."""

    def __init__(self, connection: http.client.HTTPConnection, sock: socket.socket,
                 response: http.client.HTTPResponse, guard: _Guard, until: float | None):
        self.connection, self.sock, self.response = connection, sock, response
        self.guard, self.until = guard, until
        # The socket its answer reads, its connection's or one a `Connection: close` answer detached.
        guard.watch(sock)

    def read1(self, size: int, seconds: float) -> bytes:
        self.sock.settimeout(_wait(seconds, self.until, "a body's read"))
        data = self.response.read1(size)
        # Read on a socket its guard shut: an end of the stream that is no end of the body (a chunk's size
        # line cut short reads as the last chunk), never data.
        if self.guard.fired:
            raise TimeoutError("the answer's body was read past its caller's end")
        return data

    def close(self) -> None:
        self.guard.disarm()
        self.response.close()
        self.connection.close()


def urllib_send(method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float,
                until: float | None = None) -> tuple[int, Mapping[str, str], Stream]:
    """The standard library's sender: a connection a request, following no redirect, which a caller that
    runs before any environment exists can use. Its socket is held from the request
    on, so each read of the answer's body waits as long as the `Body` reading it allows; the request whole
    ends by `until` (`_Guard`)."""
    parts = urllib.parse.urlsplit(url)
    if parts.hostname is None:
        raise ValueError(f"{url} names no host")
    opened = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    connection = opened(parts.hostname, parts.port, timeout=_wait(timeout, until, url))
    guard = _Guard(until)
    try:
        _connect(connection, guard, until)
        connection.request(method, f"{parts.path or '/'}{f'?{parts.query}' if parts.query else ''}",
                           body=body, headers=dict(headers))
        sock = connection.sock
        response = connection.getresponse()
        if guard.fired:
            raise TimeoutError("the answer's headers came past its caller's end")
    except BaseException:
        guard.disarm()
        connection.close()
        raise
    return response.status, dict(response.headers), _Answer(connection, sock, response, guard, until)


DRAINED = 2 ** 16
"""The most of an unread answer's body a kept connection reads off to be used again (`KeptSend`): a miss's or
a refusal's few bytes, never an object's."""
DRAIN_SECONDS = 1.0
"""The longest a kept connection waits for an unread answer's body to read it off (`DRAINED`), past which it
is closed: a trickling refusal holds up no caller."""


class KeptSend:
    """A sender that keeps a connection a thread and host open across its requests, where `urllib_send` opens
    one a request and every request pays its TCP and TLS handshakes: a plan's thousands of record lookups
    from a CI runner took 103 s, the same plan's on armada, beside the Worker, 28 s. An answer read to its
    end, or a miss's or a refusal's unread body of at most `DRAINED` bytes that it reads off within
    `DRAIN_SECONDS`, gives its connection back to its thread; any other, or one the Worker said it would
    close, closes it. A request a kept connection could not send, as
    the Worker had closed it meanwhile, goes once on a new one. A connection is never shared between
    threads, so a `Store` with this sender is shared as one with `urllib_send` is."""

    def __init__(self):
        self.local = threading.local()

    def __call__(self, method: str, url: str, headers: Mapping[str, str], body: bytes | None, timeout: float,
                 until: float | None = None) -> tuple[int, Mapping[str, str], Stream]:
        parts = urllib.parse.urlsplit(url)
        host = parts.hostname
        if host is None:
            raise ValueError(f"{url} names no host")
        place = (parts.scheme, host, parts.port)
        kept = getattr(self.local, "connections", None)
        if kept is None:
            kept = self.local.connections = {}
        target = f"{parts.path or '/'}{f'?{parts.query}' if parts.query else ''}"
        opened = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        held = kept.pop(place, None)
        while True:
            # What is left of `until`, read afresh for each attempt: a retry on a new connection waits no
            # longer than the first left it.
            wait = _wait(timeout, until, url)
            connection = held or opened(host, parts.port, timeout=wait)
            connection.timeout = wait
            guard = _Guard(until)
            try:
                if connection.sock is None:
                    _connect(connection, guard, until)
                else:
                    connection.sock.settimeout(wait)
                    guard.watch(connection.sock)
                connection.request(method, target, body=body, headers=dict(headers))
                # Held before the answer, which detaches it from a connection the Worker closes after it, as
                # `urllib_send` holds it.
                sock = connection.sock
                response = connection.getresponse()
                if guard.fired:
                    raise TimeoutError("the answer's headers came past its caller's end")
            except (http.client.RemoteDisconnected, ConnectionResetError, BrokenPipeError):
                in_time = guard.disarm()
                connection.close()
                if held is None or not in_time:
                    raise
                held = None
                continue
            except BaseException:
                guard.disarm()
                connection.close()
                raise
            return (response.status, dict(response.headers),
                    _Kept(kept, place, connection, sock, response, guard, until))


class _Kept(_Answer):
    """A `KeptSend` answer: closed, its connection goes back to its thread's where it can carry another."""

    def __init__(self, kept: dict, place: tuple, connection: http.client.HTTPConnection, sock: socket.socket,
                 response: http.client.HTTPResponse, guard: _Guard, until: float | None):
        super().__init__(connection, sock, response, guard, until)
        self.kept, self.place = kept, place

    def close(self) -> None:
        response = self.response
        # An answer with nothing left to read (a PUT's 204, a HEAD's) ends at once. A success's body is the
        # `Body`'s to read, and one it left unread (past its limit or its deadline) closes the connection; a
        # miss's or a refusal's, which no `Body` reads, is read off in its bounds.
        if not response.isclosed() and response.length == 0:
            response.read()
        elif (not response.isclosed() and not 200 <= response.status < 300 and response.length is not None
                and response.length <= DRAINED):
            self.drained()
        # Disarmed before it is kept: a guard that fired first, or fires no more once disarmed, leaves no
        # shutdown pending on a connection the next request takes.
        in_time = self.guard.disarm()
        if (in_time and response.isclosed() and not response.will_close
                and self.place not in self.kept):
            self.kept[self.place] = self.connection
        else:
            super().close()

    def drained(self) -> None:
        """The answer's unread body read off until it ends or `DRAIN_SECONDS` pass, each receive waiting at
        most what is left of them; a body that does not come whole in time leaves the answer open, and its
        connection is closed."""
        ends = time.monotonic() + DRAIN_SECONDS
        ends = ends if self.until is None else min(ends, self.until)
        # A body cut short or refused leaves the answer open, which `close` reads as a connection to close.
        with contextlib.suppress(OSError, http.client.HTTPException):
            while not self.response.isclosed() and (left := ends - time.monotonic()) > 0:
                if not self.read1(DRAINED, left):
                    break


class Body:
    """An answer's body as it arrives, read at most `limit` bytes in all: past them a ValueError, and an end
    before the length the Worker announced, a connection cut while reading, or a body arriving slower than
    `MIN_RATE` past `timeout` seconds, `Unavailable`."""

    def __init__(self, stream: Stream, headers: Mapping[str, str], limit: int, what: str, timeout: float,
                 until: float | None = None):
        self.stream, self.left, self.what, self.timeout = stream, limit, what, timeout
        announced = {name.lower(): value for name, value in headers.items()}.get("content-length")
        self.owed = None if announced is None else int(announced)
        self.ends = time.monotonic() + timeout + (limit if self.owed is None else self.owed) / MIN_RATE
        # A caller's own end (`until`, a `time.monotonic` instant) bounds it whole, no allowance past it.
        if until is not None:
            self.ends = min(self.ends, until)

    def read(self, size: int = -1) -> bytes:
        """At most `size` bytes more, what one receive gives (all the rest, under -1); b"" at the body's end.
        Each receive waits at most the request's timeout and what is left of the body's deadline."""
        if size < 0:
            return self.whole()
        if size == 0 or self.owed == 0:
            return b""
        slow = f"{self.what} arrived slower than {MIN_RATE} bytes a second"
        left = self.ends - time.monotonic()
        if left <= 0:
            raise Unavailable(slow)
        try:
            data = self.stream.read1(min(size, self.left + 1), min(self.timeout, left))
        except (OSError, http.client.HTTPException) as error:
            raise Unavailable(slow if time.monotonic() >= self.ends
                              else f"{self.what} was cut short: {error}") from error
        if len(data) > self.left:
            raise ValueError(f"{self.what} is past its {self.left + len(data) - 1}-byte bound")
        self.left -= len(data)
        if self.owed is not None:
            self.owed -= len(data)
            # The connection's end before the length it announced: the body stopped short.
            if not data and self.owed > 0:
                raise Unavailable(f"{self.what} ended {self.owed} bytes before its announced length")
        return data

    def whole(self) -> bytes:
        """The rest of the body."""
        parts = []
        while part := self.read(2 ** 16):
            parts.append(part)
        return b"".join(parts)


class FileBody:
    """A version's bytes as `Body` gives an answer's: at most `limit` read in all, past them a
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
class Reply:
    """An answer: its status (2xx, 304 or 404), its headers, and its body as it arrives: None for a 304, a
    404 and a HEAD, whose Content-Length is the object's."""

    status: int
    headers: Mapping[str, str]
    body: Body | FileBody | None


@dataclass(frozen=True)
class Store:
    """The Worker at `url`, asked with `token` under the caller's `user_agent`, each wait for it bounded by
    `timeout` seconds and each answer's body to arrive at `MIN_RATE` past them, sent by `send` (`urllib_send`,
    else a caller's own, such as a pooled one). Immutable, so threads share one."""

    url: str
    token: str
    user_agent: str
    timeout: float
    send: Sender = urllib_send

    @contextlib.contextmanager
    def request(self, method: str, key: str = "", *, query: Mapping[str, str] | None = None,
                headers: Mapping[str, str] | None = None, body: bytes | None = None,
                limit: int = MAX_BYTES, until: float | None = None) -> Iterator[Reply]:
        """The Worker's answer to `method` on `key` (the bucket's root, for a listing, when empty), held
        open while the caller reads its body (at most `limit` bytes; none for a 304 or 404), the whole of it
        within `until` (a `time.monotonic` instant) where one is given: its every wait no longer than what is
        left, no allowance past it. A key or a body the Worker would refuse is a ValueError, raised before
        anything is sent; any other failure, its time out among them, an `R2Error`."""
        if key and not valid(key):
            raise ValueError(f"the R2 Worker takes no key {key!r}")
        if body is not None and not CONTRACT["min_bytes"] <= len(body) <= MAX_BYTES:
            raise ValueError(f"a body of {len(body)} bytes, outside the Worker's {CONTRACT['min_bytes']} to "
                             f"{MAX_BYTES}")
        url = f"{self.url.rstrip('/')}/{urllib.parse.quote(key, safe='/=')}"
        if query:
            url += "?" + urllib.parse.urlencode(query)
        what = f"{method} {key or url}"
        timeout = self.timeout if until is None else min(self.timeout, until - time.monotonic())
        if timeout <= 0:
            raise Unavailable(f"{what}: no time left to ask")
        try:
            status, given, stream = self.send(method, url, {
                "Authorization": f"Bearer {self.token}", "User-Agent": self.user_agent, **(headers or {})},
                body, timeout, until)
        except (OSError, http.client.HTTPException) as error:  # a request that did not complete
            raise Unavailable(f"{what} did not complete: {error}") from error
        with contextlib.closing(stream):
            if not 200 <= status < 300 and status not in (304, 404):
                raised = (Conflict if status in (409, 412) else
                          Unavailable if status == 429 or status >= 500 else Refused)
                raise raised(f"the R2 Worker answered {status} to {what}")
            answer = (None if method == "HEAD" or status in (304, 404) else
                      Body(stream, given, limit, f"the answer to {what}", timeout, until))
            yield Reply(status, dict(given), answer)

    def get(self, key: str, limit: int = MAX_BYTES, until: float | None = None) -> bytes | None:
        """The object at `key`, or None where there is none, within `until` where one is given (`request`)."""
        with self.request("GET", key, limit=limit, until=until) as reply:
            return None if reply.body is None else reply.body.whole()

    def put(self, key: str, body: bytes, until: float | None = None) -> None:
        """`body` written at `key`, within `until` where one is given (`request`)."""
        with self.request("PUT", key, body=body, until=until):
            pass

    def delete(self, key: str) -> None:
        """The object at `key` deleted, where there is one."""
        with self.request("DELETE", key):
            pass

    def keys(self, prefix: str, until: float | None = None, *, strict: bool = False) -> Iterator[str]:
        yield from self._listing(prefix, until, strict, directories=False)

    def prefixes(self, prefix: str, until: float | None = None) -> Iterator[str]:
        """Immediate child namespaces, relative to a directory prefix. A child need not hold a live object."""
        if prefix and not prefix.endswith("/"):
            raise ValueError("directory prefix must end in /")
        yield from self._listing(prefix, until, strict=True, directories=True)

    def _listing(self, prefix: str, until: float | None, strict: bool, *, directories: bool) -> Iterator[str]:
        """The keys under `prefix`, without it, a page at a time, each page within `until` where one is given
        (`request`). A page that is no object of a list of keys and a cursor (a string, or none at the
        listing's end) is `Malformed`."""
        cursor = None
        while True:
            query = {"list": prefix} | ({"cursor": cursor} if cursor else {})
            if directories:
                query["delimiter"] = "/"
            field = "prefixes" if directories else "keys"
            with self.request("GET", query=query, until=until,
                              headers={"X-Dew-Strict-Read": "1"} if strict else None) as reply:
                if reply.body is None:
                    raise Malformed(f"a listing of {prefix} has no body")
                try:
                    page = json.loads(reply.body.whole())
                except ValueError as error:
                    raise Malformed(f"a listing of {prefix} is no JSON: {error}") from error
            if not (isinstance(page, dict) and isinstance(page.get(field), list)
                    and all(isinstance(key, str) for key in page[field]) and "cursor" in page
                    and (page["cursor"] is None or isinstance(page["cursor"], str))):
                raise Malformed(f"a listing of {prefix} is no page of keys and a cursor")
            if directories and any(
                not v.endswith("/") or "/" in v[:-1] or not valid(v[:-1]) for v in page[field]
            ):
                raise Malformed("invalid immediate child prefix")
            yield from page[field]
            cursor = page["cursor"]
            if not cursor:
                return


VERSIONS = ".v"
"""The suffix of an object's directory of versions."""
WIDTH = 12
"""The digits a version's name holds, so a directory's names sort as their versions do."""
DIGEST = ".sha256-"
"""What stands between a version's name and its file's digest in the name of the empty file that some earlier
clients left beside it (`_unpacked`)."""
"""The newest versions an object keeps; older ones its writer removes."""
TRIES = 32
"""The reads an unconditional write or a read retries past versions another writer took or emptied."""
PACKED = b"\x89dew-zlib\n"
"""What a version's file begins with (`_packed`), which no body an earlier client kept as it was does."""
PACKS_FROM = 1 << 12
"""The least JSON body compressed: a filesystem's block, under which none takes less of the disk."""


def _packed(body: bytes) -> bytes:
    """`body` as a version's file holds it, all in the one file that a writer links: `PACKED`, the body as zlib
    has it, and its SHA-256. A JSON one of `PACKS_FROM` bytes or more is compressed, a row's record 4.0 to 4.5
    times smaller for 10 to 12 ms (100 real ones, 2026-12-25), as a reader waits on their bytes: a plan's
    were 3.0 GB of a disk that gives 210 MB a second. Any other, a compiled program among them, is stored. A client
    from before the digest reads it alike: what follows zlib's end is none of the body."""
    level = 1 if len(body) >= PACKS_FROM and body[:1] in b"{[" else 0
    return b"".join((PACKED, zlib.compress(body, level), hashlib.sha256(body).digest()))


def _unpacked(path: Path, data: bytes) -> bytes:
    """The body that a version's file `path`, read as `data`, holds; `Unavailable` where its bytes have not all
    come: a mount can name a version before that, its size right and zeros for the rest, as a Modal Volume does
    while hundreds of containers write (12 of 7,991 reads, 2026-12-30). A file that ends in its body's digest
    (`_packed`) is proved by that alone. Any other is an earlier client's, its body compressed or as it was,
    and has one of the digests named beside it (`DIGEST`). Where none is, its writer kept none: zlib's
    checksum proves a compressed body, and one kept as it was is whole if it begins as no file with bytes to
    come does."""
    unread, body, packed = f"{path}: the bytes read are not those written", data, data.startswith(PACKED)
    if packed:
        stream = zlib.decompressobj()
        try:
            body = stream.decompress(data[len(PACKED):])
        except zlib.error as error:
            raise Unavailable(unread) from error
        if stream.unused_data == hashlib.sha256(body).digest():
            return body
        if not stream.eof or stream.unused_data:
            raise Unavailable(unread)
    beside = f"{path.name}{DIGEST}"
    named = {name.removeprefix(beside) for name in os.listdir(path.parent) if name.startswith(beside)}
    whole = (hashlib.sha256(data).hexdigest() in named if named
             else packed or not PACKED.startswith(data[:len(PACKED)].rstrip(b"\0")))
    if not whole:
        raise Unavailable(unread)
    return body


def _path_of_key(key: str) -> Path:
    """Map the Worker's allowed keys injectively to bounded POSIX components.
    '%' and '+' are not in r2.json's alphabet. '/' is a key separator; a literal
    '.' component and a directory named '*.v' must not alias internal storage."""
    parts=[]
    for part in key.split('/'):
        if not part or part == "..":
            raise ValueError(f"invalid object key: {key!r}")
        part='%dot' if part=='.' else part[:-2]+'%v' if part.endswith(VERSIONS) else part
        while len(part)>200:
            parts.append("+" + part[:200])
            part = part[200:]
        parts.append(part)
    return Path(*parts)


def _key_of_path(path: Path) -> str:
    parts = []
    leading = ""
    for part in path.parts:
        if part.startswith('+'):
            leading += part[1:]
            continue
        part = leading + part
        leading = ""
        parts.append('.' if part=='%dot' else part[:-2]+VERSIONS if part.endswith('%v') else part)
    return '/'.join(parts)


@contextlib.contextmanager
def _within(directory: Path) -> Iterator[int | None]:
    """`directory`, opened, so that its entries are asked for by their names alone; None where there is none.
    A mount walks every directory of a path each time it is asked one, a dozen to a key's version, and a
    plan's lookups asked three a key (2026-12-30: its store's calls were most of a plan's 374 s)."""
    try:
        opened = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        yield None
        return
    try:
        yield opened
    finally:
        os.close(opened)


def _newest(names: Iterable[str]) -> int:
    """The newest version among a key's directory's `names`, 0 where it holds none."""
    return max((int(name) for name in names if name.isdigit()), default=0)


@dataclass(frozen=True)
class FileStore:
    """The store rooted at `root`, a directory every node shares. Immutable, so threads share one."""

    root: Path

    def versions(self, key: str) -> Path:
        path=self.root/_path_of_key(key)
        return path.with_name(path.name+VERSIONS)

    def newest(self, key: str) -> int:
        """The newest version of `key`, 0 where it has none. A mount may answer so for a while after another
        node wrote it (dew-ci, 2026-12-03: 15 s and more), which costs a read a miss; no write rests on it, as
        each links the version it makes (`linked`). A miss makes nothing: where it made the key a directory,
        to be read fresh, the store gave 732 misses a second for 10,350 (2026-12-25), and 5,300 of a cold
        plan's 12,800 reads are misses."""
        try:
            return _newest(os.listdir(self.versions(key)))
        except FileNotFoundError:
            return 0

    def current(self,key: str) -> tuple[int, Path, int]:
        for _ in range(TRIES):
            version=self.newest(key)
            path=self.versions(key)/f'{version:0{WIDTH}d}'
            if not version:
                return version, path, 0
            try:
                size = path.stat().st_size
            except FileNotFoundError:
                continue
            if size or self.newest(key) == version:
                return version, path, size
        raise Unavailable(f'{key}: its version changed during every read')

    def read(self,key:str,limit:int=MAX_BYTES) -> tuple[int,bytes|None]:
        directory = self.versions(key)
        for _ in range(TRIES):
            with _within(directory) as versions:
                if versions is None or not (version := _newest(os.listdir(versions))):
                    return 0, None
                path = directory/f'{version:0{WIDTH}d}'
                try:
                    with open(os.open(path.name, os.O_RDONLY, dir_fd=versions), "rb") as held:
                        size = os.fstat(held.fileno()).st_size
                        if size > limit + (limit >> 10) + 64:  # What `_packed` adds to a body at most.
                            raise ValueError(f"GET {key}: {size} bytes, past the {limit} read")
                        data = held.read()
                except FileNotFoundError:
                    continue
                if not size and _newest(os.listdir(versions)) != version:
                    continue
            if not size:
                return version, None
            if len(data) != size:
                raise Unavailable(f"{key}: immutable generation changed while reading")
            if len(body := _unpacked(path, data)) > limit:
                raise ValueError(f"GET {key}: {len(body)} bytes unpacked, past the {limit} read")
            return version, body
        raise Unavailable(f'{key}: its generations retired during every read')

    def linked(self, key: str, version: int, body: bytes) -> bool:
        """`body` made version `version` of `key` where that version is free (`os.link`, which fails where
        another took it). Published generations remain immutable until the idle trim. One that another took is
        that writer's whole, its body and digest in the file it linked: this one leaves nothing beside it."""
        directory = self.versions(key)
        directory.mkdir(parents=True, exist_ok=True)

        # Standalone stdlib-only file (`r2.py` runs via `git show` in dew-ops without `dew._files`).
        def _link(target: Path, data: bytes) -> bool:
            temporary = directory / f".{uuid.uuid4().hex}"
            with open(temporary, "xb") as written:
                written.write(data)
                written.flush()
                os.fsync(written.fileno())
            try:
                os.link(temporary, target)
            except FileExistsError:
                return False
            finally:
                temporary.unlink()
            return True

        if not _link(directory / f"{version:0{WIDTH}d}", _packed(body) if body else b""):
            return False
        if version > 1:
            # Written AFTER publication: this timestamp never predates supersession.
            marker = directory / f"{version - 1:0{WIDTH}d}.superseded"
            if not _link(marker, str(time.time_ns()).encode()) and not marker.is_file():
                raise FileExistsError(marker)
        return True

    def written(self, key: str, body: bytes, headers: Mapping[str, str]) -> int:
        """`body` written at `key`, on `headers`' condition (If-Match: an ETag; If-None-Match: *): the version
        it made (`linked`), which a caller reading its write back checks, or, for an empty body where the key
        holds none, the version it found; `Conflict` where the condition does not hold or another write took
        the version it would make."""
        given = {name.lower(): value for name, value in headers.items()}
        if "if-match" in given:
            after = int(given["if-match"].strip('"'))
            version,_,size=self.current(key)
            if not size or version != after or not self.linked(key,after+1,body):
                raise Conflict(f"{key}: not at version {after}")
            return after + 1
        if given.get("if-none-match") == "*":
            version,_,size=self.current(key)
            if size or not self.linked(key,version+1,body):
                raise Conflict(f"{key}: written already")
            return version + 1
        for _ in range(TRIES):
            version,_,size=self.current(key)
            if not body and not size:
                return version
            if self.linked(key,version+1,body):
                return version + 1
        raise Unavailable(f"{key}: every version it reached was taken")

    def listed(self, prefix: str) -> list[str]:
        """Every key under `prefix` (a string's prefix, as the Worker's listing takes it), without it,
        sorted."""
        parent, _, _ = prefix.rpartition('/')
        base = self.root / _path_of_key(parent) if parent else self.root
        pending, found = [base], []
        try:
            while pending:
                directory = pending.pop()
                try:
                    entries = os.scandir(directory)
                except FileNotFoundError:
                    if directory == base and self.root.is_dir():
                        return []  # The store exists but the requested prefix does not.
                    raise
                with entries:
                    for entry in entries:
                        if not entry.is_dir(follow_symlinks=False):
                            continue
                        path = Path(entry.path)
                        if not entry.name.endswith(VERSIONS):
                            pending.append(path)
                            continue
                        key = _key_of_path(path.relative_to(self.root).with_name(entry.name[:-len(VERSIONS)]))
                        if key.startswith(prefix):
                            with _within(path) as versions:
                                latest = 0 if versions is None else _newest(os.listdir(versions))
                                if latest and os.stat(f"{latest:0{WIDTH}d}", dir_fd=versions).st_size:
                                    found.append(key[len(prefix):])
        except OSError as error:
            raise Unavailable(f"LIST {prefix}: {error}") from error
        return sorted(found)

    @contextlib.contextmanager
    def request(self, method: str, key: str = "", *, query: Mapping[str, str] | None = None,
                headers: Mapping[str, str] | None = None, body: bytes | None = None,
                limit: int = MAX_BYTES, until: float | None = None) -> Iterator[Reply]:
        """`Store.request`'s answer to `method` on `key`, from the files: a key or a body the Worker would
        refuse is a ValueError; a write whose condition fails `Conflict`; any other failure of the filesystem
        `Unavailable`. A listing (`query`'s `list`) answers every key in one page."""
        if key and not valid(key):
            raise ValueError(f"the store takes no key {key!r}")
        if body is not None and not CONTRACT["min_bytes"] <= len(body) <= MAX_BYTES:
            raise ValueError(f"a body of {len(body)} bytes, outside the store's "
                             f"{CONTRACT['min_bytes']} to "
                             f"{MAX_BYTES}")
        if until is not None and time.monotonic() >= until:
            raise Unavailable(f"{method} {key}: no time left to ask")
        try:
            if method == "GET" and not key and query and "list" in query:
                if query.get("delimiter") == "/":
                    page = json.dumps(
                        {"prefixes": list(self.prefixes(query["list"])), "cursor": None}
                    ).encode()
                else:
                    page = json.dumps({"keys": self.listed(query["list"]), "cursor": None}).encode()
                answer = Reply(200, {}, FileBody(page, limit, "a listing"))
            elif method=='HEAD':
                # Of a body kept compressed, its file's length, less than a GET states: what asks this asks
                # whether one is held.
                version,_,size=self.current(key)
                answer = (
                    Reply(200, {"ETag": f'"{version}"', "Content-Length": str(size)}, None)
                    if size
                    else Reply(404, {}, None)
                )
            elif method=='GET':
                version, data = self.read(key,limit)
                if data is None:
                    answer = Reply(404, {}, None)
                else:
                    tag = {"ETag": f'"{version}"', "Content-Length": str(len(data))}
                    answer = Reply(200,tag,FileBody(data,limit,f'GET {key}'))
            elif method == "PUT":
                self.written(key, body or b"", headers or {})
                answer = Reply(200, {}, None)
            elif method == "DELETE":
                self.written(key, b"", {})  # a tombstone keeps epochs monotonic across recreation
                answer = Reply(204, {}, None)
            else:
                raise Refused(f"the store answers no {method}")
        except OSError as error:
            raise Unavailable(f"{method} {key}: {error}") from error
        yield answer

    def get(self, key: str, limit: int = MAX_BYTES, until: float | None = None) -> bytes | None:
        with self.request("GET", key, limit=limit, until=until) as reply:
            return None if reply.body is None else reply.body.whole()

    def put(self, key: str, body: bytes, until: float | None = None) -> None:
        with self.request("PUT", key, body=body, until=until):
            pass

    def delete(self, key: str) -> None:
        with self.request("DELETE", key):
            pass

    def keys(self, prefix: str, until: float | None = None, *, strict: bool = False) -> Iterator[str]:
        yield from self.listed(prefix)

    def prefixes(self, prefix: str, until: float | None = None) -> Iterator[str]:
        if prefix and (not prefix.endswith("/") or not valid(prefix[:-1])):
            raise ValueError("invalid directory prefix")
        base = self.root / _path_of_key(prefix[:-1]) if prefix else self.root
        pending, children = [base], []
        try:
            while pending:
                directory = pending.pop()
                try:
                    entries = os.scandir(directory)
                except FileNotFoundError:
                    if directory == base and self.root.is_dir():
                        return
                    raise
                with entries:
                    for entry in entries:
                        if not entry.is_dir(follow_symlinks=False) or entry.name.endswith(VERSIONS):
                            continue
                        path = Path(entry.path)
                        if entry.name.startswith("+"):
                            pending.append(path)  # physical chunks of one long key component
                        else:
                            children.append(_key_of_path(path.relative_to(base)) + "/")
        except OSError as error:
            raise Unavailable(f"LIST {prefix}: {error}") from error
        yield from sorted(children)


def opened(url: str, token: str, user_agent: str, timeout: float, send: Sender = urllib_send):
    """The store at `url`: the R2 Worker's (`Store`), or, for a file:// URL, the shared filesystem's under its
    path (FileStore), which keeps the Worker's contract, so its callers
    move to it by the URL alone."""
    if url.startswith("file://"):
        return FileStore(Path(urllib.parse.urlparse(url).path))
    return Store(url, token, user_agent, timeout, send)

