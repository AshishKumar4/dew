"""A checkpoint save that finds its directory full, and what the run does about it (`Checkpoints.faults`).

A save fails for room where its error or a cause of it is an `OSError` of no space or no quota left, or where
the directory then holds less room than the save's own bytes beside a margin for its metadata and index
(`os.statvfs`'s room an unprivileged writer may take), or no inode: the second reads a failure Orbax or
TensorStore wrapped, whatever it says. Every process agrees whether any process's save failed so, so every
process recovers together and none waits at Orbax's barrier for a peer that left it. Recovering, the save's
partial write is cleared (`cleared`: its step's and its frozen collections'), then the committed steps
strictly older than the last known-good one are deleted, oldest first, one at a time, the save tried after
each until it lands, as only the write states the encoded bytes it takes; the last known-good step, a newer
one, and the frozen collections the steps share are never touched. A save still short of room is skipped
mid-run, the run training on; a run's last save waits for room instead, bounded, tried again as room appears,
on SIGUSR1, or on Enter where its input is a terminal. A save in flight that lands short of room is skipped
wherever the run next waits for it (`landed`), and the next save is landed before the run goes on, so it makes
its own room (`written`)."""

from __future__ import annotations

import contextlib
import errno
import logging
import os
import select
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING

import jax
import numpy as np
import orbax.checkpoint as ocp
from etils import epath

from dew._coordination import (
    PeerCancelled,
    PeerFailure,
    agreed,
    broadcast_from_process_zero,
    by_rank,
    from_every_process,
    participants,
)
from dew._interrupts import HEARD, interrupts_firm, interrupts_held, interrupts_let
from dew._waits import Notice
from dew.checkpoints._payloads import RESUME
from dew.checkpoints._step_files import FROZEN_STORE
from dew.checkpoints.submesh import unique_shards
from dew.telemetry.records import CheckpointSkipped

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints

_log = logging.getLogger(__name__)

MARGIN = 64 << 20
"""The bytes beyond a save's own its directory must hold for the save's metadata and its index."""

FULL = (errno.ENOSPC, errno.EDQUOT)


class Room:
    """The room a directory holds, as `os.statvfs` states it: the bytes an unprivileged writer may take
    (`f_bavail * f_frsize`), the inodes it may take (`f_favail`) and the inodes the filesystem has
    (`f_files`); None for a directory no local filesystem holds (a bucket's). A test passes a double."""

    def held(self, directory: str) -> tuple[int, int, int] | None:
        if "://" in directory:
            return None
        stat = os.statvfs(directory)
        return stat.f_bavail * stat.f_frsize, stat.f_favail, stat.f_files


def need(tree) -> int:
    """The bytes of the arrays a save of `tree` writes."""
    return sum(leaf.nbytes for leaf in jax.tree.leaves(tree) if isinstance(leaf, (jax.Array, np.ndarray)))


def need_here(tree) -> int:
    """The bytes a local save of `tree` writes on this process's disk: of each array, every index this
    process's devices hold, once."""
    return sum(sum(shard.nbytes for _, shard in unique_shards(leaf, replica_id=None))
               for leaf in jax.tree.leaves(tree) if isinstance(leaf, jax.Array))


STORAGE = (ValueError, RuntimeError, OSError)
"""What a storage write's failure is raised as where it names no errno: TensorStore's and Orbax's wrapping
of a write's status (`ValueError`, `RuntimeError`), or an `OSError` stating none, a deadline's
(`TimeoutError`) never among them (`short`)."""


def _causes(error: BaseException) -> Iterator[BaseException]:
    """`error` and each failure it was raised from or during, each once."""
    seen, cause = set(), error
    while cause is not None and id(cause) not in seen:
        seen.add(id(cause))
        yield cause
        cause = cause.__cause__ or cause.__context__


def says_full(error: BaseException) -> bool | None:
    """Whether an errno among `error`'s causes says no space or quota (any other, a permission or a read-only
    filesystem, is no want of room); None where none of them names one."""
    named = [cause.errno for cause in _causes(error)
             if isinstance(cause, OSError) and cause.errno is not None]
    return any(code in FULL for code in named) if named else None


def short(error: BaseException | None, room: Callable[[], tuple[int, int, int] | None], size: int) -> bool:
    """Whether a save of `size` bytes still to write failed (`error`) for room: as an errno among its causes
    says (`says_full`); where none names one, a storage write's failure (`STORAGE`) of a save that had begun
    writing (`size`) with its directory's `room` short of the save beside `MARGIN`, or of inodes. Any other
    failure (a `TypeError` serializing, a save refused before its first write) is none, nor one a deadline
    ended (`TimeoutError`, an `OSError` stating no errno, among its causes), a write's deadline staying the
    run's whatever room the disk holds (the review of the local tier: a slow local write's timeout on a
    full disk read as want of room, and the step was skipped)."""
    if error is None:
        return False
    if (said := says_full(error)) is not None:
        return said
    timed_out = any(isinstance(cause, TimeoutError) for cause in _causes(error))
    if not isinstance(error, STORAGE) or timed_out or size <= 0 or (held := room()) is None:
        return False
    free, inodes, files = held
    return free < size + MARGIN or (files > 0 and inodes == 0)


def agreed_short(checkpoints: Checkpoints, error: BaseException | None, size: int) -> BaseException | None:
    """The failure of a save of `size` bytes where any process's failed for room (`short`), every process
    told alike: this process's own, or where it saved, a peer's said; None where every process saved. An
    error of any other kind, this process's or a peer's, is raised. A peer's failure this process's commit
    ended on (`_commits`) is the peer's to say."""
    if error is None or isinstance(error, PeerFailure):
        verdict = None
    elif short(error, lambda: checkpoints.room.held(checkpoints.directory), size):
        verdict = "room"
    else:
        verdict = "other"
    verdicts = by_rank(from_every_process(verdict))
    other = next((rank for rank, said in verdicts.items() if said == "other"), None)
    if other is not None:
        if error is None or verdict == "room":
            raise PeerFailure(f"process {other}'s checkpoint save failed for no want of room; this process "
                              "stops with it", phase="checkpoint save", rank=other) from error
        # Heard by every process, as an agreement's own failure is, so each unwinds alike.
        vars(error)[HEARD] = participants()
        raise error
    if "room" not in verdicts.values():
        if error is not None:
            raise error
        return None
    return error or RuntimeError(f"a peer's checkpoint save found {checkpoints.directory} full")


def cleared(directory: str) -> None:
    """The partial writes in `directory` of saves that failed, or whose process was killed, removed while no
    save is in flight, by the process that writes the directory: each step's, and each frozen collection's a
    save stores beside them (`FROZEN_STORE`), whatever Orbax's commit protocol there left it as, a temporary
    name, or on a store that renames nothing (a bucket) its own name with no commit marker."""
    root = epath.Path(directory)
    if not root.exists():
        # A first local save that found no room to make its directory wrote nothing.
        return
    store = root / FROZEN_STORE
    # A step is named by its number, a temporary one by its number and Orbax's suffix; no other entry is.
    steps = [entry for entry in root.iterdir() if entry.name.partition(".")[0].isdigit()]
    for entry in [*steps, *(store.iterdir() if store.exists() else ())]:
        if not ocp.utils.is_checkpoint_finalized(entry):
            entry.rmtree()


def by_owner(phase: str, delete: Callable[[], None]) -> None:
    """`delete`, a deletion in the checkpoints' shared directory, run by process 0, the one process that
    writes its steps' names, agreed (`phase`), so one that fails there ends every process alike, none left
    at a later meeting process 0 never comes to: process 0 raises its own failure, the others a
    `PeerFailure`. Every deletion there goes so: a failed save's leftovers (`cleared_by_owner`), a step
    deleted for room (`pruned`), a projection's cut (`deletion_settled`); none by Orbax's own `delete`,
    whose peers wait at its barrier for a process 0 that failed before it."""
    agreed(phase, lambda: delete() if jax.process_index() == 0 else None)


class Deletion:
    """Process 0's deletion of what a projection cut (`Checkpoints._project`), run behind the pool on a worker
    of its own: what it failed on (`failures`), and its end (`ended`), a notice the worker sets as it returns,
    whatever it raised, which every wait for it reads; never the worker's `join`, which CPython 3.12 marks
    ended while the worker runs on where an interrupt lands in it (row 21473: a settle's drain returned at
    once, the deletion still deleting). A `Notice`, whose wait keeps its lock whole wherever an interrupt
    lands, and drained held firm (`drained`): Python's own event took its lock as a block whose opening an
    interrupt lands past on CPython 3.14, and the worker could set it no more (row 21555)."""

    def __init__(self, delete: Callable[[list[Exception]], None]) -> None:
        self.failures: list[Exception] = []
        self.ended = Notice()
        threading.Thread(target=self._deleted, args=(delete,), name="checkpoint projection").start()

    def _deleted(self, delete: Callable[[list[Exception]], None]) -> None:
        try:
            delete(self.failures)
        finally:
            self.ended.set()

    def drained(self) -> None:
        """Wait for the worker to end, no interrupt let in: a drain a failure or an interrupt began, which
        ends whole."""
        with interrupts_firm():
            self.ended.wait()


def deletion_settled(checkpoints: Checkpoints) -> None:
    """The last projection's deletion (`Checkpoints._project`) joined by its owner, every process at one
    meeting (`by_owner`), raising what it failed on on every one: process 0's own failure, a `PeerFailure`
    on the others. The whole settle runs held (`interrupts_held`), an interrupt let into the first wait for
    the worker alone (`interrupts_let`): one landing there lands once the worker has ended, drained whole,
    and the meeting is cancelled on every process, each holding the cut for a later settle together, a
    close's or the next projection's; one landing anywhere else lands once the cut is let go or held as the
    meeting's outcome, alike on every process (row 21411: an interrupt left the deletion running unjoined;
    Code-12's review: a later one left process 0 holding a cut its peers let go, its next close meeting them
    at that settle alone). A step whose deletion failed reads as cut, and its leftovers go at a later
    process's first projection."""
    if (deleting := checkpoints._deleting) is None:
        return
    deletion, _ = deleting

    def joined() -> None:
        if deletion is None:
            return
        try:
            interrupts_let(deletion.ended.wait)
        finally:
            deletion.drained()
        if deletion.failures:
            raise deletion.failures[0]

    with interrupts_held():
        try:
            by_owner("a projection's deletion settled", joined)
        except BaseException as ended:
            if isinstance(ended, Exception) and not isinstance(ended, PeerCancelled):
                checkpoints._deleting = None
            raise
        checkpoints._deleting = None


def cleared_by_owner(checkpoints: Checkpoints, failed: BaseException) -> None:
    """What a save that `failed` for room left in the checkpoints' directory cleared by its owner (`cleared`,
    `by_owner`), `failed` noted on the failure; the steps committed before the save stand untouched."""
    try:
        by_owner("a failed save's partial writes cleared", lambda: cleared(checkpoints.directory))
    except BaseException as clearing:
        clearing.add_note(f"clearing what a save left that failed with {failed!r}")
        raise


def landed(checkpoints: Checkpoints, say: Callable[[str], None] = _log.warning) -> None:
    """The persistent save in flight waited for and settled (`settled`): one short of room skipped where
    `faults` allows, any other failure raised. Every wait on the persistent writer settles so, the run's
    (`Checkpoints.wait`), a close's, a projection's, a next save's and a published score's, each consuming the
    one outcome its save has: Orbax raises a failed asynchronous write once, from the wait that meets it."""
    landing = None
    if checkpoints._manager is not None:
        try:
            checkpoints._manager.wait_until_finished()
        except Exception as failure:
            landing = failure
    settled(checkpoints, landing, say)


def settled(checkpoints: Checkpoints, failed: BaseException | None,
            say: Callable[[str], None] = _log.warning) -> None:
    """The waits for the checkpoints' saves in flight, which `failed` (None where they landed): the
    persistent save in flight (`Checkpoints._unlanded`), where any process's found its directory full, skipped
    every process alike (`skip`), said (logged, where no run says it); any other failure raised."""
    unlanded, checkpoints._unlanded = checkpoints._unlanded, None
    if unlanded is None:
        if failed is not None:
            raise failed
        return
    step, size = unlanded
    lacking = agreed_short(checkpoints, failed, size)
    if lacking is None:
        return
    checkpoints._staged.pop(step, None)
    cleared_by_owner(checkpoints, lacking)
    skip(checkpoints, step, size, lacking, say)


def skip(checkpoints: Checkpoints, step: int, size: int, failed: BaseException,
         say: Callable[[str], None]) -> None:
    """Step `step`'s save, `size` bytes still to write, skipped for room (`Checkpoints.skips`), said; raised
    where the checkpoints' `faults` is "raise"."""
    if checkpoints.faults == "raise":
        raise failed
    checkpoints.skips.append(CheckpointSkipped(checkpoints.directory, step, size))
    checkpoints._lacking.add(step)
    say(f"The checkpoint of step {step} finds {checkpoints.directory} full ({_free(checkpoints)} bytes free "
        f"of the {size} it needs): skipped, the last known-good step as it was, and the run trains on")


def written(checkpoints: Checkpoints, step: int, write: Callable[[], None], *, final: bool,
            say: Callable[[str], None]) -> bool:
    """`write`, step `step`'s save, whether it saved, the save in flight before it settled first
    (`settled`): where a process's directory had no room for what the save writes (`Checkpoints._writing`),
    every process alike, the steps strictly older than the last known-good one deleted for room one at a
    time, oldest first, the save tried and landed after each (`pruned`), so no step goes that the save, as it
    writes, did not need gone; still short, a step mid-run is skipped (`skip`, False) and a run's last
    (`final`, landed before it returns) waits for room (`waited`), unless the checkpoints' `faults` is
    "raise" or they allow no wait. A disk that fills under the write itself is known once the save lands, past
    this call: the next save, the newest one short of room and older steps there to delete, lands here too."""
    checkpoints._open()
    landed(checkpoints, say)
    failed = attempted(checkpoints, step, write, landed=final or (
        fell_short(checkpoints) and bool(older_steps(checkpoints))))
    if failed is None:
        return True
    if checkpoints.faults == "raise":
        raise failed
    for _ in pruned(checkpoints, checkpoints._writing, say):
        failed = attempted(checkpoints, step, write, landed=True)
        if failed is None:
            return True
    if not final:
        skip(checkpoints, step, checkpoints._writing, failed, say)
        return False
    if checkpoints.wait_seconds <= 0:
        raise failed
    return waited(checkpoints, step, write, say)


def attempted(checkpoints: Checkpoints, step: int, write: Callable[[], None], *,
              landed: bool) -> BaseException | None:
    """`write`, step `step`'s save, landed where `landed`: None where every process saved, the failure where
    any process's found its directory full for the bytes the save writes (`agreed_short`,
    `Checkpoints._writing`, which the save counts as it writes them), the attempt then forgotten and its
    partial write cleared; any other failure raised."""
    failed, stored = None, True
    # This attempt meets the save's failures, a pinned-host save's landing in place among them (`save`).
    checkpoints._attempting = step
    try:
        write()
    except Exception as failure:
        # A storage write's failure (`Checkpoints._storage`) where the save had reached one, else the save's
        # own refusal, which no room explains.
        failed, stored = failure, checkpoints._storing
    else:
        if landed:
            try:
                checkpoints._open().wait_until_finished()
            except Exception as failure:
                failed = failure
    finally:
        checkpoints._attempting = None
    lacking = agreed_short(checkpoints, failed, checkpoints._writing if stored else 0)
    if lacking is not None:
        checkpoints._unlanded = None
        checkpoints._staged.pop(step, None)
        cleared_by_owner(checkpoints, lacking)
    elif landed:
        # Waited for and agreed by the pool: its one outcome, which no later wait settles again (`landed`).
        checkpoints._unlanded = None
    return lacking


def pruned(checkpoints: Checkpoints, size: int, say: Callable[[str], None]) -> Iterator[int]:
    """The committed steps strictly older than the last known-good one, the newest a resume reads
    (`Checkpoints._newest`), each deleted for room in turn, oldest first, as the caller asks for the next,
    while the directory's stated room lacks a save of `size` bytes beside `MARGIN` (deleting nothing where it
    holds them already, the save short for another cause): what the save stores, encoded, only its write
    states, so the caller tries it after each deletion (`written`). Never that step or a newer one, nor the
    frozen store the steps share. Process 0 decides, and deletes each by its owner (`by_owner`); every
    process's writer then lists what stands, agreed, so a listing one process fails ends every process
    alike, none going on to a save its peer never meets."""
    deletion_settled(checkpoints)
    good = checkpoints._newest(RESUME, None)
    for step in older_steps(checkpoints):
        known = checkpoints.room.held(checkpoints.directory) is not None
        if broadcast_from_process_zero(known and holds(checkpoints, size)):
            return
        by_owner("a step deleted for room", epath.Path(checkpoints.path(step)).rmtree)
        agreed("the steps standing past a deletion for room", checkpoints._open().reload)
        checkpoints._committed.pop(step, None)
        checkpoints._metadata = None
        say(f"The checkpoint of step {step}, older than the last known-good step {good}, is deleted for room "
            f"in {checkpoints.directory}")
        yield step


def fell_short(checkpoints: Checkpoints) -> bool:
    """Whether the newest save the checkpoints settled was skipped for room (`Checkpoints._lacking`), no step
    past it committed since."""
    if not checkpoints._lacking:
        return False
    newest = checkpoints._newest(None, None)
    return newest is None or max(checkpoints._lacking) > newest


def older_steps(checkpoints: Checkpoints) -> list[int]:
    """The committed steps strictly older than the last known-good one (`pruned`), as process 0 lists them."""
    good = checkpoints._newest(RESUME, None)
    return broadcast_from_process_zero([] if good is None else [
        held for held in checkpoints.committed() if held < good])


def waited(checkpoints: Checkpoints, step: int, write: Callable[[], None],
           say: Callable[[str], None]) -> bool:
    """A run's last save, tried again as its directory's room may have grown, its waits doubling from 15 s
    to 10 minutes, up to the checkpoints' `wait_seconds`, past which its failure is raised. Process 0 keeps
    the pool's clock and its wakeups, each wait ended early as the room it reads grows past what it held at
    the last failed attempt (a quota's failure leaves a filesystem's room as it was), on SIGUSR1 to process 0
    or on Enter at its terminal, and every process tries again or stops as it says (`waking`)."""
    ends, delay, failed = time.monotonic() + checkpoints.wait_seconds, 15.0, None
    with waking(checkpoints) as waiting:
        while broadcast_from_process_zero((left := ends - time.monotonic()) > 0):
            if jax.process_index() == 0:
                say(f"The run's last checkpoint, step {step}, finds {checkpoints.directory} full "
                    f"({_free(checkpoints)} bytes free of the {checkpoints._writing} it writes): tried again "
                    f"in {min(delay, left):.0f} s"
                    f", at once on SIGUSR1 (kill -USR1 {os.getpid()}) or Enter")
                waiting(min(delay, left))
            # Every process meets process 0 here, past its wait, before Orbax's save meets them at barriers
            # of a shorter patience than a wait's.
            broadcast_from_process_zero(None)
            failed = attempted(checkpoints, step, write, landed=True)
            if failed is None:
                return True
            delay = min(delay * 2, 600.0)
    raise failed or RuntimeError(f"the run's last checkpoint found {checkpoints.directory} full past "
                                 f"{checkpoints.wait_seconds} s")


@contextlib.contextmanager
def waking(checkpoints: Checkpoints) -> Iterator[Callable[[float], None]]:
    """A wait of a run's last save for room (`waited`): what process 0 calls with the seconds to wait, which
    ends early once the room its directory states grows past what it held when the wait began, on SIGUSR1, or
    on Enter where the process's input is a terminal. Every process takes SIGUSR1's handler while it waits, so
    a signal sent to any process ends no process; the main thread alone may take one, which it gives back."""
    asked = threading.Event()
    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGUSR1, lambda number, frame: asked.set()) if main else None
    terminal = sys.stdin is not None and sys.stdin.isatty()

    def wait(seconds: float) -> None:
        held = _bytes(checkpoints)
        ends = time.monotonic() + seconds
        while not asked.is_set() and _bytes(checkpoints) <= held and (left := ends - time.monotonic()) > 0:
            if not terminal:
                asked.wait(min(left, 1.0))
            elif select.select([sys.stdin], [], [], min(left, 1.0))[0]:
                sys.stdin.readline()
                break
        asked.clear()

    try:
        yield wait
    finally:
        if main:
            # A handler no Python code installed reads as None, which the default stands in for.
            signal.signal(signal.SIGUSR1, signal.SIG_DFL if previous is None else previous)


def holds(checkpoints: Checkpoints, size: int) -> bool:
    """Whether the checkpoints' directory holds a save of `size` bytes beside `MARGIN`, as its filesystem
    states its room; False where none states it."""
    room = checkpoints.room.held(checkpoints.directory)
    return room is not None and room[0] >= size + MARGIN and not (room[2] > 0 and room[1] == 0)


def _bytes(checkpoints: Checkpoints) -> int:
    """The bytes the checkpoints' directory holds free, as its filesystem states them; -1 where none does,
    which never grows."""
    held = checkpoints.room.held(checkpoints.directory)
    return -1 if held is None else held[0]


def _free(checkpoints: Checkpoints) -> int | str:
    """The bytes the checkpoints' directory holds free, as said; "unknown" where no filesystem states it."""
    held = checkpoints.room.held(checkpoints.directory)
    return "unknown" if held is None else held[0]
