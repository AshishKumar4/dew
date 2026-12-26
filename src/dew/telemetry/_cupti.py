"""Process-wide ownership of GPU timing and profile captures, shared with tools/timing.py's instrument."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dew.telemetry.profile import Profiler


class CuptiHeld(RuntimeError):
    """Another subscriber holds CUPTI, so the call cannot be timed."""


lifecycle = threading.Lock()
capture: Profiler | None = None
reading = False
_detach: Callable[[], None] | None = None
_owners = 0


def set_capture(owner: Profiler | None) -> None:
    """Transfer CUPTI ownership under the lifecycle lock, together with the profiler's phase change."""
    global capture, _detach
    capture = owner
    _detach = None


@contextmanager
def session() -> Iterator[None]:
    """Detach once the last timer and its last read have both ended."""
    global _owners, _detach
    with lifecycle:
        _owners += 1
    try:
        yield
    finally:
        with lifecycle:
            _owners -= 1
            if not _owners and _detach is not None:
                release, _detach = _detach, None
                release()


@contextmanager
def measurement(held: type[Exception], finalize: Callable[[], None] | None) -> Iterator[None]:
    """Reserve CUPTI for a single call without holding the lifecycle lock while the device runs.

    A rejected subscription means an external profiler took over, even if an earlier call succeeded.
    """
    global reading, _detach
    with session():
        with lifecycle:
            if capture is not None:
                raise CuptiHeld(f"the profile capture at {capture.directory} holds CUPTI")
            if reading:
                raise CuptiHeld("another device timing is reading CUPTI")
            reading = True
            if finalize is not None:
                _detach = finalize
        try:
            yield
        except held as error:
            with lifecycle:
                _detach = None
            raise CuptiHeld(str(error)) from error
        finally:
            with lifecycle:
                reading = False
