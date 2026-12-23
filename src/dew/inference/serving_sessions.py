"""The sessions a server's requests go on (`dew.inference.serving.Server.submit`'s `session_id`): what their
callers say of them from any thread, which the next seating acts on, and when each last had a request, by
which one left idle ends (`dew.inference.serving_caches.PagedKV.session_ttl`)."""

from __future__ import annotations

import itertools
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from dew.inference.pages import Pages

if TYPE_CHECKING:
    from dew.inference.serving_rows import Row


class Sessions:
    """The sessions that own the prefix pages of `pages` (`dew.inference.pages.Owners`), each until its caller
    closes it, or, where `ttl` bounds one, until it goes that many seconds with no request."""

    def __init__(self, pages: Sequence[Pages], ttl: float | None = None) -> None:
        self.pages = pages
        self.ttl = ttl
        self._saying = threading.Lock()
        self._said: list[tuple[str, bool, float]] = []
        """The sessions closed (True) or put to sleep since the last seating, and when."""
        self._last: OrderedDict[str, float] = OrderedDict()
        """When each session last had a request running or waiting, the longest ago first; none kept where
        no `ttl` reads it."""

    def say(self, session: str, *, closes: bool) -> None:
        """`session` ends (`closes`), or sleeps, from the next seating on (`settled`); from any thread."""
        with self._saying:
            self._said.append((session, closes, time.perf_counter()))

    def seen(self, session: str | None, at: float) -> None:
        """A request of `session`, None for one of none, runs or waits at `at`, the latest any was seen."""
        if session is not None and self.ttl is not None:
            self._last[session] = at
            self._last.move_to_end(session)

    def settled(self, rows: Sequence[Row]) -> None:
        """Rank the pages of the sessions closed and put to sleep since the last seating, in the order their
        callers said so, and end those that went past `ttl` with no request, `rows` the ones there now,
        before a request that came back since counts for its session."""
        with self._saying:
            said, self._said = self._said, []
        for session, closes, at in said:
            if closes:
                self._closed(session, at, rows)
            else:
                for part in self.pages:
                    part.asleep(session)
        if self.ttl is None:
            return
        now = time.perf_counter()
        submitted: dict[str, float] = {}
        for row in rows:
            if row.session is not None:
                submitted[row.session] = min(row.ticket.submitted, submitted.get(row.session, now))
        for session, last in self.lapsed(submitted, now):
            self._closed(session, last, rows)
        for session in submitted:
            self.seen(session, now)

    def lapsed(self, submitted: Mapping[str, float], now: float) -> list[tuple[str, float]]:
        """The sessions that went past `ttl` with no request by `now`, each with when it last had one.
        `submitted` is when the first of each session's requests there now came: a session is idle until
        then, so one that comes back past its bound lapsed before the request that opens it anew, and one
        whose request was there all along did not, however long the step before took."""
        assert self.ttl is not None
        ttl = self.ttl
        past = itertools.takewhile(lambda held: now - held[1] > ttl, self._last.items())
        return [(session, last) for session, last in past if submitted.get(session, now) - last > ttl]

    def _closed(self, session: str, at: float, rows: Sequence[Row]) -> None:
        """End `session` as of `at`: the requests of it among `rows` submitted by then are of none from here
        on, one that came after opening it anew, and its pages give way (`Pages.closed`)."""
        self._last.pop(session, None)
        for row in rows:
            if row.session == session and row.ticket.submitted <= at:
                row.session = None
        for part in self.pages:
            part.closed(session)
