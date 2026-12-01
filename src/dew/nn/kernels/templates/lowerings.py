"""A launch's certification lowered and compiled once a process, whichever path asks for it first (row 14442:
a B200 step's RMS norms lowered twice, a replayed derivative certifying them in turn while their own block's
captures waited on its pool): a block's capture, replayed on the block's pool (`report.capture`), or a
certification in turn (`report.certified`: a replayed derivative's launch, a refusal's ladder), the other
reading its result rather than lowering the launch again. Taken under `report._GUARD` where a caller reads the
certified launches beside it, this module's lock always after that one."""

import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import NamedTuple

_LOCK = threading.Lock()


class Lowering(NamedTuple):
    """A launch's certification under way: its kernels, their verdict's key and whether that verdict was read
    (`replay.replayed`'s) to come (`future`), and `work`, a capture's replay, which carries its capture's
    context, so whichever thread asks first runs it (`ran`); None for a certification in turn, its own
    caller's to run (`reserved`, `finished`)."""

    future: Future
    work: Callable[[], tuple[dict, str | None, bool]] | None


_UNDER_WAY: dict[tuple, Lowering] = {}
"""Each launch's certification under way, by `report.certified`'s key, until it is kept, found uncertified,
failed, or its block left it unsettled (`withdrawn`)."""


def reserved(key: tuple) -> tuple[Lowering, bool]:
    """The lowering under way of `key`'s launch, and whether it is the caller's: one made here, running, for
    the caller alone to run (`finished`) where none was."""
    with _LOCK:
        if (found := _UNDER_WAY.get(key)) is not None:
            return found, False
        made = _UNDER_WAY[key] = Lowering(Future(), None)
        made.future.set_running_or_notify_cancel()
        return made, True


def queued(key: tuple, work: Callable[[], tuple[dict, str | None, bool]]) -> tuple[Lowering, bool]:
    """The lowering under way of `key`'s launch, and whether it is a capture's replay `work` made here, for
    the caller to queue (`ran`)."""
    with _LOCK:
        if (found := _UNDER_WAY.get(key)) is not None:
            return found, False
        made = _UNDER_WAY[key] = Lowering(Future(), work)
        return made, True


def ran(key: tuple, lowering: Lowering) -> None:
    """A capture's replay run here where no thread has begun it."""
    with _LOCK:
        mine = lowering.work is not None and not lowering.future.running() and not lowering.future.done()
        if mine:
            lowering.future.set_running_or_notify_cancel()
    if mine:
        assert lowering.work is not None
        finished(key, lowering, lowering.work)


def finished(key: tuple, lowering: Lowering, work: Callable[[], tuple[dict, str | None, bool]]) -> None:
    """`work`'s result, or its error, `lowering`'s: a failed one withdrawn, so the next asking lowers afresh,
    its error raised to each reader (`report.certified`, `report._settled_aside`)."""
    try:
        lowering.future.set_result(work())
    except BaseException as error:
        withdrawn(key, lowering.future)
        lowering.future.set_exception(error)


def withdrawn(key: tuple, future: Future | None = None) -> None:
    """`key`'s lowering under way (that of `future`, where given) no longer read: kept, found uncertified,
    failed, or left unsettled by its block."""
    with _LOCK:
        if (found := _UNDER_WAY.get(key)) is not None and (future is None or found.future is future):
            del _UNDER_WAY[key]
