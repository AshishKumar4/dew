"""How rarely Python's collector runs while a process starts and plans, whose imports and traces allocate
millions of short-lived objects, and what of them is collected before its steps. It imports nothing of Dew's
but its interrupt holds (`dew._interrupts`, a leaf itself), so a command holds its start before it imports
what it runs."""

from __future__ import annotations

import gc
import sys
import threading
from collections.abc import Callable, Mapping

from dew._interrupts import interrupts_held, interrupts_held_but

TRACING_COLLECTIONS = 50_000
"""The allocations between collections of Python's youngest generation while a plan search runs
(`held_objects`), past CPython's 700: its traces allocate millions of short-lived objects."""

_HELD = 0
"""The holds of `held_objects`' threshold open, across nesting and threads, a start's among them."""

_HELD_GUARD = threading.Lock()

_RAISED: list[int] = []
"""The youngest generation's threshold the first open hold of `held_objects` raised; none where it raised
none."""


def held_objects[T](work: Callable[[], T]) -> T:
    """`work()` with the youngest generation of Python's collector collecting no oftener than every
    `TRACING_COLLECTIONS` allocations: a plan search's traces, compiles and bookkeeping make millions of
    short-lived objects, and each full collection their collections led to walked the long-lived ones beside
    them (row 2440). That generation's threshold alone is raised, and only raised: one already higher, or 0,
    which turns the collector off, stands. The process's permanent generation is no part of it: a freeze is
    the process's own to make and undo (one made before Dew was imported reads as CPython 3.12's own immortal
    objects do, which each collection returns to it), so it never freezes nor unfreezes. Nested and
    concurrent holds share one threshold; the last to end restores the one it raised, unless the program set
    another within it, which stands. Entered and left within a hold, `work` alone let in
    (`interrupts_held_but`): from Python 3.14 an interrupt landing as the guard's `with` took it, or as a
    block's exit began, left the guard taken, or the count raised and the threshold never restored (row
    21557)."""
    with interrupts_held_but() as let:
        _held_more()
        try:
            return let(work)
        finally:
            _held_less()


def _held_more() -> None:
    """One more hold of the threshold (`held_objects`), the first raising it; its callers hold interrupts."""
    global _HELD
    with _HELD_GUARD:
        if not _HELD:
            youngest = gc.get_threshold()[0]
            if 0 < youngest < TRACING_COLLECTIONS:
                _RAISED[:] = [youngest]
                gc.set_threshold(TRACING_COLLECTIONS)
        _HELD += 1


def _held_less() -> None:
    """One hold fewer of the threshold (`held_objects`), the last restoring the one it raised; its callers
    hold interrupts."""
    global _HELD
    with _HELD_GUARD:
        _HELD -= 1
        if not _HELD and _RAISED:
            raised = _RAISED.pop()
            if gc.get_threshold()[0] == TRACING_COLLECTIONS:
                gc.set_threshold(raised)


class _Start:
    """A start's hold of the threshold (`starting`), given back once: as its first fit's steps begin
    (`started`), or as its work ends."""

    def __init__(self) -> None:
        _held_more()
        self.holding = True

    def close(self) -> None:
        if self.holding:
            self.holding = False
            _held_less()


_STARTS: list[_Start] = []
"""The holds of the starts open in this process (`starting`)."""


def starting[T](work: Callable[[], T]) -> T:
    """`work()`, a process's start, held (`held_objects`'s threshold), its imports among it, until the first
    fit within it has compiled its step (`started`), so its steps run under the thresholds the process came
    with, or else until `work` ends. A process's own to open, as a `dew` command that trains opens it: a
    caller of Dew's API keeps the collector as it set it. The collector took 15 to 19 percent of a one-step
    `dew train`'s CPU. Its hold made, listed, given back and let go of within one hold, `work` alone let in
    (row 21557)."""
    with interrupts_held_but() as let:
        start = _Start()
        _STARTS.append(start)
        try:
            return let(work)
        finally:
            _STARTS.remove(start)
            start.close()


def started() -> None:
    """End every open start's hold (`starting`), each once, held: a fit's steps begin."""
    with interrupts_held():
        for start in _STARTS:
            start.close()


_FULL: list[int] = []
"""The process's allocated blocks after its last full collection (`_full`), none before its first."""


def _full(phase: str, collection: Mapping[str, int]) -> None:
    """Note the heap a full collection leaves (`_FULL`), the collector's own or one asked for."""
    if phase == "stop" and collection["generation"] == 2:
        _FULL[:] = [sys.getallocatedblocks()]


def settled() -> None:
    """Collect the whole heap, as steps are about to run, where it has grown by a quarter since the last full
    collection. CPython runs one itself once the objects made since outnumber a quarter of those kept
    (Modules/gcmodule.c: long_lived_pending < long_lived_total / 4), and a compile makes millions, so the
    first after it walked them among the steps, 0.75-0.9 s at a 4B step (row 6739). Read against the last full
    collection, noted by a collector hook this first call installs (`_full`, none at import: row 8761), not
    the compile: what a plan's compile or an earlier fit made is pending too (rows 8511, 8545). A process that
    has run none collects. A heap read below that collection's has freed what it held since, and its later
    growth is counted from the lowest heap read: CPython's own count of what it promoted since grows by what
    is made after a free too, so counting from the collection's heap would leave it to the collector among the
    steps. A command's process ends the hold of its start here (`started`)."""
    started()
    if _full not in gc.callbacks:
        gc.callbacks.append(_full)
    blocks = sys.getallocatedblocks()
    if _FULL and blocks < _FULL[0]:
        _FULL[:] = [blocks]
    if not _FULL or blocks - _FULL[0] > _FULL[0] // 4:
        gc.collect()
