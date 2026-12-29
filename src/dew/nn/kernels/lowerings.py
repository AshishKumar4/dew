"""A launch's certification lowered and compiled once a process, whichever path asks for it first (row 14442:
a B200 step's RMS norms lowered twice, a replayed derivative certifying them in turn while their own block's
captures waited on its pool): a block's capture, replayed on the block's pool (`report.capture`), or a
certification in turn (`report.certified`: a replayed derivative's launch, a refusal's ladder), the other
reading its result rather than lowering the launch again. Taken under `refusals._GUARD` where a caller reads
the certified launches beside it, this module's lock always after that one."""

import threading
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING, NamedTuple

from dew._coordination import Produced
from dew._interrupts import interrupts_held, interrupts_let_compiling

if TYPE_CHECKING:
    from dew.nn.kernels.verdict_store import Verdict

type Result = tuple[Verdict, str | None, bool]

_LOCK = threading.Lock()


class Lowering(NamedTuple):
    """A launch's certification under way: its kernels, their verdict's key and whether that verdict was read
    (`replay.replayed`'s) to come (`future`), and `work`, a capture's replay, which carries its capture's
    context, so whichever thread asks first runs it (`ran`); None for a certification in turn, its own
    caller's to run (`reserved`, `finished`)."""

    future: Produced[Result]
    work: Callable[[], Result] | None


_UNDER_WAY: dict[tuple, Lowering] = {}
"""Each launch's certification under way, by `report.certified`'s key, until it is kept, found uncertified,
failed, or its block left it unsettled (`withdrawn`)."""


def reserved(key: tuple, work: Callable[[], Result] | None = None) -> tuple[Lowering, bool]:
    """Return the unique lowering of this launch and whether the caller owns it. Reserve an inline
    lowering already running, since its caller owns its context. A queued replay carries its own
    context and can be taken by another thread before its worker starts."""
    with interrupts_held(), _LOCK:
        if (found := _UNDER_WAY.get(key)) is not None:
            return found, False
        made = _UNDER_WAY[key] = Lowering(Produced(), work)
        if work is None:
            made.future.set_running_or_notify_cancel()
        return made, True


def ran(key: tuple, lowering: Lowering) -> None:
    """A capture's replay run here where no thread has begun it."""
    work = lowering.work
    if work is None:
        return
    # Taken and run with interrupts held, the work alone let in (`finished`): one landing as it was taken
    # left it running for no thread, which its worker then passed and its readers waited on for ever (the
    # review of row 20854's head).
    with interrupts_held():
        with _LOCK:
            if lowering.future.running() or lowering.future.done():
                return
            lowering.future.set_running_or_notify_cancel()
        finished(key, lowering, work)


def finished(key: tuple, lowering: Lowering, work: Callable[[], Result]) -> None:
    """`work`'s result, or its error, `lowering`'s: a failed one withdrawn, so the next asking lowers afresh,
    its error raised to each reader (`report.certified`, `refusals._settled_aside`). Ended with interrupts
    held, the work alone let in (`interrupts_let_compiling`): an interrupt fails the lowering, never leaves it
    running."""
    with interrupts_held():
        try:
            lowered = interrupts_let_compiling(work)
        except BaseException as error:
            withdrawn(key, lowering.future)
            lowering.future.set_exception(error)
        else:
            lowering.future.set_result(lowered)


def withdrawn(key: tuple, future: Future | None = None) -> None:
    """`key`'s lowering under way (that of `future`, where given) no longer read: kept, found uncertified,
    failed, or left unsettled by its block."""
    with interrupts_held(), _LOCK:
        if (found := _UNDER_WAY.get(key)) is not None and (future is None or found.future is future):
            del _UNDER_WAY[key]
