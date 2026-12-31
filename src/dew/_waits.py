"""The main thread's waits on another thread (`condition_waited`, `Notice`, `futures_waited`), which an
interrupt ends and which leave every lock they take whole wherever one lands. A leaf of Dew's, importing the
holds alone (`dew._interrupts`), so whatever a program's threads share waits by it: the prefetch, a server,
its engine and a pool's agreements."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import select
import signal
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Future

from dew._interrupts import Letting, interrupts_held, interrupts_let


class SignalWake:
    """The main thread's waits on another thread, woken by a signal as by that thread's notice: CPython's
    own mechanism (`signal.set_wakeup_fd`), installed by `fit` from the main thread for its life
    (`installed`).

    CPython runs a signal's Python handler only on the main thread, between bytecodes, and a signal that
    trips as that thread enters a native lock wait leaves the wait blocked, the handler pending: a Ctrl-C
    during a source's restore, which the prefetch worker holds until fit unwinds and asks it to stop,
    never reached fit (rows 5215, 5229; 6 of 200 and 9 of 200 runs before, none after). Here the main
    thread waits in one `select` on a pipe that the C-level handler writes each signal's number to and
    the waited-on thread writes a zero to (`notify`), so a signal however it lands ends the wait and its
    handler runs. A wakeup fd already set, an asyncio loop's, gets every signal's byte as before, each
    forwarded to it as the pipe is read and when the wake is closed (`close`), which puts that fd back."""

    def __init__(self):
        self._read, self._write = os.pipe()
        os.set_blocking(self._read, False)
        os.set_blocking(self._write, False)
        self._previous = signal.set_wakeup_fd(self._write, warn_on_full_buffer=False)
        # What the main thread waits on (`wait`), None where it does not wait.
        self._on: threading.Condition | None = None
        # poll, which takes any descriptor, where select takes none past FD_SETSIZE and a run raises the
        # descriptor limit far past it (`_raise_limits`).
        self._poll = select.poll()
        self._poll.register(self._read, select.POLLIN)

    def notify(self, condition: threading.Condition) -> None:
        """Wake the main thread's wait on `condition` (`wait`), called holding it: a byte only while it waits
        on that one, so notices never fill the pipe a signal's byte needs room in, and none is written past
        the wait's end, which takes the condition first, to a pipe since closed. A full pipe already holds a
        byte that wakes it."""
        if self._on is condition:
            with contextlib.suppress(BlockingIOError):
                os.write(self._write, b"\0")

    def wait(self, condition: threading.Condition, ready: Callable[[], bool],
             timeout: float | None = None, *, let: Letting = interrupts_let) -> bool:
        """Wait, holding `condition` once, until `ready()` holds, or `timeout` seconds at most where given;
        whether it holds. Woken by a notice (`notify`) or a signal, whose handler then runs here and may
        raise. The condition is given back and taken again with interrupts held, and they are let in for the
        poll alone (`let`, default `interrupts_let`): one landing as it was given back, or as it was taken
        again, left the caller's block to give back a lock it no longer held, or none."""
        ends = None if timeout is None else time.monotonic() + timeout
        with interrupts_held():
            while not ready():
                left = None if ends is None else math.ceil((ends - time.monotonic()) * 1000)
                if left is not None and left <= 0:
                    return False
                self._on = condition
                condition.release()
                try:
                    let(functools.partial(self._poll.poll, left))
                    self._drained()
                finally:
                    condition.acquire()
                    self._on = None
        return True

    def _drained(self) -> None:
        """Empty the pipe, each signal's byte forwarded to the wakeup fd set before this one, as CPython's
        own handler writes it: a byte a full fd cannot take is dropped, as CPython drops it."""
        # Read while the pipe holds bytes (`poll` at no wait), so its end is no failure to read.
        while self._poll.poll(0):
            read = os.read(self._read, 512)
            signals = read.replace(b"\0", b"")
            if signals and self._previous != -1:
                with contextlib.suppress(BlockingIOError):
                    os.write(self._previous, signals)

    def close(self) -> None:
        """Put back the wakeup fd this one replaced, the signals it holds forwarded to it."""
        signal.set_wakeup_fd(self._previous)
        self._drained()
        os.close(self._read)
        os.close(self._write)


_WAKES: list[SignalWake] = []


@contextlib.contextmanager
def wake_installed() -> Iterator[SignalWake]:
    """A `SignalWake` for the block, the one the main thread's waits within it wait on (`installed`), closed
    as it ends. Opened on the main thread, with interrupts held for the whole block (`interrupts_held`)."""
    wake = SignalWake()
    _WAKES.append(wake)
    try:
        yield wake
    finally:
        _WAKES.remove(wake)
        wake.close()


def condition_waited(condition: threading.Condition, ready: Callable[[], bool],
                     timeout: float | None = None, *, let: Letting = interrupts_let) -> bool:
    """Wait, holding `condition` once, taken with interrupts held (`interrupts_held`), until `ready()` holds,
    or `timeout` seconds at most where given; whether it holds. Who changes what `ready` reads tells the
    condition's waits by `condition_told`.

    The main thread waits on a `SignalWake`, the one a fit installed or one of its own for the wait alone,
    installed while it waits so a notice reaches it, made and closed with interrupts held and the poll alone
    let in (`let`, default `interrupts_let`): a signal ends the wait and its handler runs. Python's own
    `Condition.wait` gives its lock back before it arms taking it again, and an interrupt there left its
    caller's block without it. Any other thread, which runs no signal's handler, waits on the condition."""
    if threading.current_thread() is not threading.main_thread():
        return condition.wait_for(ready, timeout)
    if (wake := installed()) is not None:
        return wake.wait(condition, ready, timeout, let=let)
    with interrupts_held(), wake_installed() as own:
        return own.wait(condition, ready, timeout, let=let)


def condition_told(condition: threading.Condition) -> None:
    """Wake every wait on `condition` (`condition_waited`), holding it: the condition's own and a main
    thread's `SignalWake`."""
    condition.notify_all()
    if (wake := installed()) is not None:
        wake.notify(condition)


class Notice:
    """An event its waits are woken by, as `threading.Event` is, whose wait lets an interrupt in on the main
    thread and leaves its lock whole wherever one lands (`condition_waited`): Python's own takes its lock in a
    block an interrupt can land past the opening of, and the thread that would set it waits for ever."""

    def __init__(self):
        self._changed, self._set = threading.Condition(threading.Lock()), False

    def set(self) -> None:
        with interrupts_held(), self._changed:
            self._set = True
            condition_told(self._changed)

    def clear(self) -> None:
        with interrupts_held(), self._changed:
            self._set = False

    def is_set(self) -> bool:
        return self._set

    def wait(self) -> None:
        with interrupts_held(), self._changed:
            condition_waited(self._changed, lambda: self._set)


def futures_waited(pending: Callable[[], Sequence[Future]]) -> None:
    """Return once `pending`, read afresh as futures finish, gives none. Held but as it waits
    (`Notice.wait`): `concurrent.futures.wait` takes every future's lock and Python's own condition, and an
    interrupt landing past one leaves the thread that settles that future waiting for ever, or raises for a
    lock the wait no longer holds."""
    woken, watched = Notice(), set()
    with interrupts_held():
        while live := pending():
            for future in live:
                if future not in watched:
                    watched.add(future)
                    future.add_done_callback(lambda _: woken.set())
            if not any(future.done() for future in live):
                woken.wait()
            # Whatever finishes from here on is seen as `pending` is read again.
            woken.clear()


def installed() -> SignalWake | None:
    """The innermost `signal_wake` installed, None where none is."""
    return _WAKES[-1] if _WAKES else None
