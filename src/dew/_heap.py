"""How rarely Python's collector runs while a process starts and plans, whose imports and traces allocate
millions of short-lived objects. It imports nothing of Dew's, so a command holds its start before it imports
what it runs."""

from __future__ import annotations

import contextlib
import gc
import threading
from collections.abc import Iterator

TRACING_COLLECTIONS = 50_000
"""The allocations between collections of Python's youngest generation while a plan search runs
(`held_objects`), past CPython's 700: its traces allocate millions of short-lived objects."""

_HELD = 0
"""The blocks of `held_objects` open, across nesting and threads."""

_HELD_GUARD = threading.Lock()

_RAISED: list[int] = []
"""The youngest generation's threshold the first open block of `held_objects` raised; none where it raised
none."""


@contextlib.contextmanager
def held_objects() -> Iterator[None]:
    """Within the block, the youngest generation of Python's collector collects no oftener than every
    `TRACING_COLLECTIONS` allocations: a plan search's traces, compiles and bookkeeping make millions of
    short-lived objects, and each full collection their collections led to walked the long-lived ones beside
    them (row 2440). That generation's threshold alone is raised, and only raised: one already higher, or 0,
    which turns the collector off, stands. The process's permanent generation is no part of it: a freeze is
    the process's own to make and undo (one made before Dew was imported reads as CPython 3.12's own immortal
    objects do, which each collection returns to it), so the block never freezes nor unfreezes. Nested and
    concurrent blocks share one threshold; the last to leave restores the one it raised, unless the program
    set another within the block, which stands."""
    global _HELD
    with _HELD_GUARD:
        if not _HELD:
            youngest = gc.get_threshold()[0]
            if 0 < youngest < TRACING_COLLECTIONS:
                _RAISED[:] = [youngest]
                gc.set_threshold(TRACING_COLLECTIONS)
        _HELD += 1
    try:
        yield
    finally:
        with _HELD_GUARD:
            _HELD -= 1
            if not _HELD and _RAISED:
                raised = _RAISED.pop()
                if gc.get_threshold()[0] == TRACING_COLLECTIONS:
                    gc.set_threshold(raised)


_STARTS: list[contextlib.ExitStack] = []
"""The holds of the starts open in this process (`starting`), each its own block's."""


@contextlib.contextmanager
def starting() -> Iterator[None]:
    """A process's start held (`held_objects`), its imports among it, until the first fit within the block
    has compiled its step (`started`), so its steps run under the thresholds the process came with, or else
    until the block ends. A process's own to open, as a `dew` command that trains opens it: a caller of Dew's
    API keeps the collector as it set it. The collector took 15 to 19 percent of a one-step `dew train`'s
    CPU."""
    with contextlib.ExitStack() as hold:
        hold.enter_context(held_objects())
        _STARTS.append(hold)
        try:
            yield
        finally:
            _STARTS.remove(hold)


def started() -> None:
    """End every open start's hold (`starting`), each once: a fit's steps begin."""
    for hold in _STARTS:
        hold.close()
