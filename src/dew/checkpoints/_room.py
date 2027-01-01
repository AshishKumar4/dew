"""A checkpoint save its storage fails, and what the run does about it, always the same (row 21655).

A save's storage fault (`faulted`) is any failure of its storage, not of its code: a want of room, or any
other `OSError` among its causes (a directory some processes do not see, `UnsharedDirectory`; a stale NFS
handle, a permission, a read-only filesystem, a deadline), or a failure raised within its writes to storage
that no bug raises (`BUGS`). Every process agrees what each process's save failed on (`agreed_fault`), so
every process recovers together, a failure of the code, or an interrupt, ends every one alike. A save mid-run
its storage fails is skipped, said with its cause, the processes it failed on and what fixes it, and the run
trains on, its local copy written as ever; every fault lets the store's manager go, so the
next save opens it again, its directory checked anew. A run's last save is tried again until it lands, its
trained state held, up to the checkpoints' wait, or written to a directory its operator names instead
(`waited`); a run's checkpoints are checked as it starts (`preflight`). Every recovery's clearing of what a
failed save left is best-effort: a clearing that fails is said, never the run's end (row 21655: every failure
but a full disk ended a run its checkpoints were to go on past, two hours in).

A save of room in particular:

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
import json
import logging
import os
import secrets
import select
import signal
import sys
import threading
import time
from collections.abc import Callable, Collection, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple, NoReturn

import jax
import numpy as np
from etils import epath
from orbax.checkpoint._src.path.deleter import StandardCheckpointDeleter

from dew._coordination import (
    PeerFailure,
    agreed,
    agreed_from_process_zero,
    agreed_same,
    broadcast_from_process_zero,
    by_rank,
    from_every_process,
    participants,
)
from dew._files import is_uri, written_once
from dew._interrupts import HEARD, interrupts_firm, interrupts_held, interrupts_let
from dew._records import JSON, integer, listed
from dew._waits import Notice, condition_waited
from dew.checkpoints._payloads import RESUME
from dew.checkpoints._run_record import RUN_FILE, ForeignRun, identified, record_text, run_record
from dew.checkpoints._step_files import FROZEN_STORE
from dew.checkpoints._step_records import (
    DELETED,
    UnsharedDirectory,
    _check_shared,
    absent,
    recorded,
    stands,
    unfinished,
)
from dew.checkpoints.submesh import unique_shards
from dew.telemetry.records import CheckpointSkipped

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints, Ranking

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


BUGS = (TypeError, AttributeError, NameError, AssertionError, NotImplementedError, LookupError)
"""What a failure raised within a save's writes to storage is raised as where the code failed, not the
storage: no fault the run goes on past (`faulted`)."""


def probed(room: Callable[[], tuple[int, int, int] | None], where: str
           ) -> Callable[[], tuple[int, int, int] | None]:
    """`room`, a read of `where`'s room, as a diagnostic a judgment of a failure reads (`short`): one that
    fails on a storage as broken as the save found it is said and reads as no room stated, so it never
    replaces the save's own failure, nor leaves this process apart from its peers' agreement on it (the
    review of row 21655's fix: a stale handle's `statvfs` replaced a write's failure and stranded the
    peers)."""
    def held() -> tuple[int, int, int] | None:
        try:
            return room()
        except OSError as unread:
            _log.warning("the room of %s could not be read (%s), and a failure there is judged without it",
                         where, repr(unread))
            return None
    return held


def faulted(error: BaseException, seam: bool, room: Callable[[], tuple[int, int, int] | None],
            size: int) -> str | None:
    """What kind of storage fault a save's `error` is: "room", for want of room (`short`, `size` the bytes the
    save had still to write); "foreign", another run's record standing in the run's directory (`ForeignRun`);
    "storage", any other failure of storage, an `OSError` among its causes (a
    directory some processes do not see, `UnsharedDirectory`; a stale NFS handle, a permission, a read-only
    filesystem, a deadline's `TimeoutError`), or a failure a storage seam raised (`seam`: a writer's wait for
    its write, TensorStore's and Orbax's wrappings of its status; an upkeep's deletion or listing, a bucket's
    transport), where no code of the program's runs, that no bug raises (`BUGS`); None for any other, the
    save's own refusal or its code's failure. The program's own code a save runs (a retention predicate,
    `Keep.where`) is judged where it runs, whatever it raises (`agreed_fault`'s `program`)."""
    if any(isinstance(cause, ForeignRun) for cause in _causes(error)):
        return "foreign"
    if short(error, room, size):
        return "room"
    if any(isinstance(cause, OSError) for cause in _causes(error)):
        return "storage"
    return "storage" if seam and not isinstance(error, BUGS) else None


def storage_failed(error: BaseException) -> bool:
    """Whether `error`, raised by a read or a listing of storage where no code of the program's runs (a
    storage seam, `faulted`), is its storage's failure: an `OSError` among its causes, or any failure no
    bug raises (`BUGS`), a bucket's transport's among them, which raises no `OSError` (row 21784: a
    listing's transport failure read as the program's)."""
    return faulted(error, seam=True, room=lambda: None, size=0) is not None


def remedy(error: BaseException) -> str:
    """What fixes a save's storage fault `error`, by what it is: what its operator can do while the run trains
    on, or before its last save's wait ends (`waited`)."""
    causes = list(_causes(error))
    codes = {cause.errno for cause in causes if isinstance(cause, OSError) and cause.errno is not None}
    if any(isinstance(cause, UnsharedDirectory) for cause in causes):
        return ("mount the directory on every host as one shared filesystem, on NFS with "
                "`-o lookupcache=none`, or name a bucket")
    if codes & set(FULL):
        return "free space or quota on the directory's filesystem"
    if codes & {errno.EACCES, errno.EPERM}:
        return "let the run's user write the directory"
    if errno.EROFS in codes:
        return "mount the directory's filesystem writable"
    if errno.EEXIST in codes:
        return "move what stands there out of the run's directory, or give the run a directory of its own"
    if codes & {errno.ENOENT, errno.ESTALE}:
        return "remount the directory: a stale NFS handle, or a directory moved or removed under the run"
    if any(isinstance(cause, TimeoutError) for cause in causes):
        return "make the directory's storage reachable: its write timed out"
    return "check the directory's storage: its mount, its credentials and its health"


class Fault(NamedTuple):
    """A save's storage fault the pool goes on past (`agreed_fault`): this process's failure, or where it
    saved, a peer's said; whether any process's was for want of room; and each failing process's cause and
    remedy (`remedy`), by its rank."""

    failure: BaseException
    room: bool
    told: dict[int, tuple[str, str]]
    foreign: bool = False
    """Whether another run's record stood in the directory, which the save never wrote into (`ForeignRun`)."""

    def said(self) -> str:
        """The processes it failed on, the first one's cause and its remedy, as a run says them."""
        rank = min(self.told)
        cause, fix = self.told[rank]
        return f"on process(es) {sorted(self.told)}, {cause}: {fix}"


def agreed_fault(checkpoints: Checkpoints, error: BaseException | None, size: int, seam: bool = True,
                 directory: str | None = None, program: bool = False) -> Fault | None:
    """The storage fault (`faulted`) of a save of `size` bytes in `directory` (the checkpoints' own where
    none is named) where any process's save failed on one, every process told alike, with what each failed
    on (`Fault`); None where every process saved. An error of any other kind, this process's or a peer's, is
    raised on every process, a peer's as `PeerFailure`. A peer's failure this process's commit ended on
    (`_commits`) is the peer's to say. `seam` is whether this process's failure came from a storage seam
    (`faulted`); `program`, whether the program's own code raised it within the save, which no storage fault
    is, whatever it raised (the review of row 21655's fix: a retention predicate's `FileNotFoundError` was
    skipped as one)."""
    where = directory or checkpoints.directory
    if error is None or isinstance(error, PeerFailure):
        verdict = None
    else:
        room = probed(lambda: checkpoints._room.held(where), where)
        verdict = "other" if program else faulted(error, seam, room, size) or "other"
    said = None if error is None or verdict is None else [f"{type(error).__name__}: {error}"[:2000],
                                                          remedy(error)]
    told = by_rank(from_every_process([verdict, said]))
    other = next((rank for rank, (kind, _) in told.items() if kind == "other"), None)
    if other is not None:
        if error is None or verdict != "other":
            raise PeerFailure(f"process {other}'s checkpoint save failed, no fault of its storage "
                              f"({told[other][1][0]}); this process stops with it", phase="checkpoint save",
                              rank=other) from error
        # Heard by every process, as an agreement's own failure is, so each unwinds alike.
        vars(error)[HEARD] = participants()
        raise error
    failing = {rank: (said[0], said[1]) for rank, (kind, said) in told.items() if kind is not None}
    if not failing:
        if error is not None:
            raise error
        return None
    rank = min(failing)
    failure = error or RuntimeError(f"process {rank}'s checkpoint save in {where} failed: {failing[rank][0]}")
    return Fault(failure, any(kind == "room" for kind, _ in told.values()), failing,
                 any(kind == "foreign" for kind, _ in told.values()))


def cleared(directory: str) -> None:
    """The partial writes in `directory` of saves that failed, or whose process was killed, and the steps a
    deletion set aside and did not finish (`set_aside`), removed while no save is in flight, by the process
    that writes the directory (`unfinished`): each step's, and each frozen collection's a save stores beside
    them (`FROZEN_STORE`). A directory whose whole name is a step's, a bucket's partial write among them, is
    Orbax's only where it holds Orbax's record (`recorded`)."""
    root = epath.Path(directory)
    if not root.exists():
        # A first local save that found no room to make its directory wrote nothing.
        return
    store = root / FROZEN_STORE
    # A step is named by its number, a temporary one by its number and Orbax's suffix, one being deleted as
    # `DELETED` says; no other entry is.
    steps = [entry for entry in root.iterdir() if DELETED.fullmatch(entry.name)
             or (entry.name.partition(".")[0].isdigit() and (not entry.name.isdigit() or recorded(entry)))]
    for entry in [*steps, *(store.iterdir() if store.exists() else ())]:
        if unfinished(entry):
            entry.rmtree()


def set_aside(step: epath.Path) -> epath.Path:
    """The directory of a committed `step` its owner deletes, renamed in one call (`DELETED`), and where it
    then lies, so what a deletion cut short leaves is never a directory named as a step, and `cleared`
    removes it. A bucket, which renames nothing, has its step deleted where it lies."""
    if is_uri(str(step)):
        return step
    gone = step.with_name(f"dew-deleted-{step.name}-{secrets.token_hex(4)}")
    step.rename(gone)
    return gone


class StepDeleter(StandardCheckpointDeleter):
    """Orbax's deletion of a step retention keeps for no reader, once the save past it has committed: the
    step set aside first (`set_aside`), what its storage then fails to remove of it said and left to
    `cleared`, as no step's and no failure of the save."""

    def _delete_step_permanently(self, step: int, delete_target: epath.Path) -> None:
        gone = set_aside(delete_target)
        try:
            super()._delete_step_permanently(step, gone)
        except OSError as failed:
            if gone == delete_target:
                raise
            _log.warning("step %d, kept no longer, was not removed whole (%s): what is left of it is in %s, "
                         "which the next clearing of the run's directory removes", step, repr(failed), gone)


def by_owner(phase: str, delete: Callable[[], None]) -> None:
    """`delete`, a deletion in the checkpoints' shared directory, run by process 0, the one process that
    writes its steps' names, agreed (`phase`), so one that fails there ends every process alike, none left
    at a later meeting process 0 never comes to: process 0 raises its own failure, the others a
    `PeerFailure`. Every deletion there goes so: a failed save's leftovers (`recovered`), a step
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
        except Exception as ended:
            # Its cut read as made, its leftovers the next projection's (row 21655: a deletion that failed
            # ended the run).
            checkpoints._deleting = None
            maintained(checkpoints, "a projection's deletion", ended)
        checkpoints._deleting = None


def maintained(checkpoints: Checkpoints, phase: str, failed: Exception, *, seam: bool = True,
               program: bool = False) -> None:
    """A failure of the checkpoints' upkeep of their directory (`phase`: a failed save's clearing, a step
    deleted for room, a projection's cut or its deletion, the run's retention planned anew), which every
    process met alike past the upkeep's agreement: one of its storage (`agreed_fault`) said, the run going on,
    the upkeep tried again at a later save; any other raised on every process, the program's own code's
    (`program`) whatever it raised, and, where the upkeep is no storage seam (`seam`, `faulted`), any that
    names no `OSError` (row 21655: a clearing or a deletion that failed on a filesystem as broken as the save
    found it ended the run)."""
    fault = agreed_fault(checkpoints, failed, 0, seam, program=program)
    assert fault is not None, "an upkeep's failure is a fault every process heard"
    _log.warning("%s in %s failed %s, and the run goes on", phase, checkpoints.directory, fault.said())


def ranked_candidates(checkpoints: Checkpoints, rankings: Sequence[Ranking]) -> tuple[Ranking, ...]:
    """The `rankings` an evaluation of a run scored whose scores enter their best-K sets
    (`Checkpoints._candidates`), as process 0 reads the steps kept, every process told its one verdict, no
    store opened for it (`Checkpoints.kept`'s `opened`); a read its storage fails said (`maintained`), each
    that ranks then a candidate, which the save's own retention ranks (row 21681: the run read the steps
    outside every recovery, a store a skip had let go opened there; its review: each process ranked by its
    own read; row 21729: every process opened the store, whose opening meets every process, for it)."""
    def verdict() -> JSON:
        kept = checkpoints._candidates(rankings, opened=False)
        return [index for index, rank in enumerate(rankings) if rank in kept]

    try:
        told = [agreed_from_process_zero("the scores a ranking keeps", verdict)]
    except Exception as unread:
        maintained(checkpoints, "a ranking's read of the steps kept", unread)
        return tuple(checkpoints._eligible(rankings))
    return tuple(rankings[index] for index in listed(told[0], "the scores a ranking keeps", read=integer,
                                                     what="a list of rankings"))


def recovered(checkpoints: Checkpoints, step: int, save: str | None, fault: Fault) -> Fault | None:
    """What a save its storage failed (`fault`) left in the checkpoints' directory cleared by its owner
    (`cleared`, `by_owner`), best-effort (`maintained`), the steps committed before the save untouched; none
    where another run's record stood there, which the save never wrote into, every process alike (row 21728:
    the clearing deleted the other run's partial writes), or where a run started afresh has not yet read the
    directory it saves to (`fresh_confirmed`). The store's manager is let go (`reopened`): it lists the steps
    from before the save. Then the fault the save of `step`, submitted under `save` (None where it was not),
    is left with, every process alike: none where it had committed all the same, as one that failed past its
    commit, in its retention's deletion or a transport's acknowledgement, has landed, what failed said, and is
    neither made room for, tried again nor skipped; where its storage fails to say, no want of room, which
    would delete steps to write again what may stand."""
    if not fault.foreign and not checkpoints._unconfirmed:
        try:
            by_owner("a failed save's partial writes cleared", lambda: cleared(checkpoints.directory))
        except Exception as clearing:
            maintained(checkpoints, "a failed save's clearing", clearing)
    checkpoints._staged.pop(step, None)
    reopened(checkpoints)
    try:
        committed = agreed_same("a failed save's commit read", lambda: (
            save is not None and stands(epath.Path(checkpoints.path(step)))
            and checkpoints._custom(step).get("save") == save))
    except Exception as unread:
        maintained(checkpoints, "a failed save's commit read", unread)
        return fault._replace(room=False)
    if not committed:
        return fault
    _log.warning("the checkpoint of step %d is committed in %s; what follows its commit failed %s, and is "
                 "tried again at a later save", step, checkpoints.directory, fault.said())
    return None


def fresh_confirmed(checkpoints: Checkpoints) -> None:
    """A run started afresh whose persistent tier its storage failed to list as it started
    (`Checkpoints._unconfirmed`, `_step_records.any_step`), refused as a save begins, before anything is
    written or deleted there, where that tier holds a step, as its start would have refused it: listed by
    process 0 within the save's storage seam, one its storage fails a fault of the save, which is skipped,
    the check kept for the next (row 21814: the first save wrote into the directory, and its retention cut
    the steps there)."""
    if not checkpoints._unconfirmed:
        return
    with checkpoints._storage(seam=True):
        held = agreed_from_process_zero("a fresh run's directory listed",
                                        lambda: max(checkpoints._named(), default=None))
    if held is not None:
        raise ValueError(f"resume='never' starts a run afresh here, and {checkpoints.directory} holds a step "
                         f"at {held}; give the new run a directory of its own")
    checkpoints._unconfirmed = False


def landed_held(checkpoints: Checkpoints, step: int, save: str | None, payloads: Collection[str],
                provisional: bool) -> bool:
    """Whether a save of `step` under generation `save` (`Checkpoints.save`'s, one the pool agrees) has landed
    already, taken as landed where it has: the step stands (`stands`) under that generation, every one of the
    `payloads` it writes among its items. Anything else at the step's name but a write Orbax left unfinished,
    another save's step or a directory the run does not own, is refused, a fault of the save's storage
    (`Checkpoints._storage`) its operator clears: Orbax writes through whatever its list of the steps misses,
    deleting it first. One verdict every process reaches together off the step's directory before any calls
    Orbax, which each asks its own list (row 21851: a process whose store missed the step went on to the
    write its peer never came to), a pool that reads it apart refused on every process alike (`PoolDiffers`).
    So a resume's local copy, chosen as the persistent tier's listing failed, is one save with the persistent
    write the store lists once it recovers, which the run's end, rolled back to the step, saves again (row
    21840), the step held whole for its scores where `provisional`, as a save's write holds it, and lacking no
    longer, so they publish (row 21852)."""
    path = epath.Path(checkpoints.path(step))

    def read() -> str:
        if stands(path):
            return "held" if (save is not None and checkpoints._custom(step).get("save") == save
                              and set(payloads) <= set(checkpoints._payloads(step))) else "taken"
        return "free" if absent(path) or (recorded(path) and unfinished(path)) else "taken"

    with checkpoints._storage(seam=True):
        found = agreed_same("a save's destination read", read)
        if found == "taken":
            raise FileExistsError(errno.EEXIST, f"{path} is not this save's to write over: another save's "
                                                "step, or a directory that holds no checkpoint, stands there")
    if found == "held":
        checkpoints._provisional = step if provisional else None
        checkpoints._lacking.pop(step, None)
    return found == "held"


def reopened(checkpoints: Checkpoints) -> None:
    """The persistent store's manager closed, best-effort, and let go, with what it listed and the record it
    wrote (`_run_record.identified`), so the next save opens it again, its directory checked anew
    (`Checkpoints._opened`, `_check_shared`), and writes the record again: a mount, permission or credential
    its operator fixes while the run trains on is read as fixed (the review of row 21680's fix: a directory
    remounted empty at its path was read as holding the record)."""
    store, checkpoints._manager = checkpoints._manager, None
    checkpoints._committed.clear()
    checkpoints._metadata = None
    checkpoints._recorded = None
    if store is None:
        return
    try:
        store.close()
    except Exception as closing:
        _log.warning("the checkpoint store's manager in %s did not close cleanly, and is let go: %s",
                     checkpoints.directory, repr(closing))


def landed(checkpoints: Checkpoints, say: Callable[[str], None] = _log.warning) -> None:
    """The persistent save in flight waited for and settled (`settled`): one its storage failed skipped, any
    other failure raised. Every wait on the persistent writer settles so, the run's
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
    persistent save in flight (`Checkpoints._unlanded`), where any process's storage failed it before its
    commit (`recovered`), skipped every process alike (`skip`), said (logged, where no run says it); any other
    failure raised."""
    unlanded, checkpoints._unlanded = checkpoints._unlanded, None
    if unlanded is None:
        if failed is not None:
            raise failed
        return
    step, size, save = unlanded
    fault = agreed_fault(checkpoints, failed, size)
    if fault is not None and (left := recovered(checkpoints, step, save, fault)) is not None:
        skip(checkpoints, step, size, left, say)


def skip(checkpoints: Checkpoints, step: int, size: int, fault: Fault, say: Callable[[str], None]) -> None:
    """Step `step`'s save, `size` bytes still to write, skipped for its storage's `fault`
    (`Checkpoints.skips`, with its cause, the processes it failed on and its remedy), said."""
    rank = min(fault.told)
    cause, fix = fault.told[rank]
    checkpoints.skips.append(CheckpointSkipped(checkpoints.directory, step, size, cause,
                                               tuple(sorted(fault.told)), fix))
    checkpoints._lacking[step] = fault.room
    held = (f"finds {checkpoints.directory} full ({_free(checkpoints)} bytes free of the {size} it needs)"
            if fault.room else f"could not be written to {checkpoints.directory} {fault.said()}")
    say(f"The checkpoint of step {step} {held}: skipped, the last known-good step as it was, and the run "
        "trains on")


def written(checkpoints: Checkpoints, step: int, write: Callable[[], None], *, final: bool,
            say: Callable[[str], None], local: Callable[[], None] | None = None) -> bool:
    """`write`, step `step`'s save, whether it saved, the save in flight before it settled first
    (`settled`): where a process's storage failed what the save writes (`attempted`), every process alike,
    for want of room the steps strictly older than the last known-good one deleted for room one at a time,
    oldest first, the save tried and landed after each (`pruned`), so no step goes that the save, as it
    writes, did not need gone; still failing, a step mid-run is skipped (`skip`, False) and a run's last
    (`final`, landed before it returns) is tried again until it lands (`waited`), unless the checkpoints allow
    no wait. A disk that fills under the write itself is known once the
    save lands, past this call: the next save, the newest one short of room and older steps there to delete,
    lands here too. The store opens within the save (`Checkpoints.save`), its directory's check a fault of it
    (row 21655: opened before the save, an unshared directory ended the run). A run's last save its storage
    never takes writes the run's `local` copy, where it keeps one, before its storage's own failure is raised
    (`unsaved`)."""
    landed(checkpoints, say)
    fault = attempted(checkpoints, step, write, landed=final or fell_short(checkpoints))
    if fault is None:
        return True
    deleting = pruned(checkpoints, checkpoints._writing, say)
    while fault is not None and fault.room and _deleted(checkpoints, deleting):
        fault = attempted(checkpoints, step, write, landed=True)
    if fault is None:
        return True
    if not final:
        skip(checkpoints, step, checkpoints._writing, fault, say)
        return False
    if checkpoints.wait_seconds <= 0:
        unsaved(fault, local)
    return waited(checkpoints, step, write, fault, say, local)


def unsaved(fault: Fault, local: Callable[[], None] | None) -> NoReturn:
    """A run's last save its storage's `fault` failed past the run's wait, every process alike: the run's
    `local` copy written first, where it keeps one (`dew.training._written`; one that fails noted on the
    failure), then the storage's own failure raised, as callers catch it (an `OSError` with its errno where it
    names one; the review of row 21655's fix: a type of Dew's own replaced it)."""
    if local is not None:
        try:
            local()
        except Exception as also:
            fault.failure.add_note(f"its local copy failed too: {also!r}")
    raise fault.failure


def _deleted(checkpoints: Checkpoints, deleting: Iterator[int]) -> bool:
    """Whether the next step for room was deleted (`pruned`), a deletion its storage fails best-effort
    (`maintained`), none deleted then."""
    try:
        return next(deleting, None) is not None
    except Exception as pruning:
        maintained(checkpoints, "a step's deletion for room", pruning)
        return False


def attempted(checkpoints: Checkpoints, step: int, write: Callable[[], None], *,
              landed: bool) -> Fault | None:
    """`write`, step `step`'s save, landed where `landed`: None where every process saved, the storage fault
    where any process's storage failed it before its commit (`agreed_fault`; `Checkpoints._writing`, which the
    save counts as it writes, the bytes a want of room is judged by), the attempt then forgotten and what it
    left cleared (`recovered`); any other failure raised."""
    failed, stored, seam, program = None, True, False, False
    # This attempt meets the save's failures, a pinned-host save's landing in place among them (`save`).
    checkpoints._attempting = step
    try:
        write()
    except Exception as failure:
        # A storage write's failure (`Checkpoints._storage`) where the save had reached one, else the save's
        # own refusal, a fault of storage only where an `OSError` says so (`faulted`).
        failed, stored, seam, program = failure, checkpoints._storing, checkpoints._seam, checkpoints._program
    else:
        if landed:
            try:
                checkpoints._open().wait_until_finished()
            except Exception as failure:
                failed, seam = failure, True
    finally:
        checkpoints._attempting = None
    fault = agreed_fault(checkpoints, failed, checkpoints._writing if stored else 0, seam, program=program)
    if fault is None and not landed:
        return None
    # Waited for and agreed by the pool: its one outcome, which no later wait settles again (`landed`).
    unlanded, checkpoints._unlanded = checkpoints._unlanded, None
    save = None if unlanded is None else unlanded[2]
    return None if fault is None else recovered(checkpoints, step, save, fault)


def pruned(checkpoints: Checkpoints, size: int, say: Callable[[str], None]) -> Iterator[int]:
    """The committed steps strictly older than the last known-good one, the newest a resume reads
    (`Checkpoints._newest`), each deleted for room in turn, oldest first, as the caller asks for the next,
    while the directory's stated room lacks a save of `size` bytes beside `MARGIN` (deleting nothing where it
    holds them already, the save short for another cause): what the save stores, encoded, only its write
    states, so the caller tries it after each deletion (`written`). Never that step or a newer one, nor the
    frozen store the steps share. Process 0 lists and decides (`steps_standing`), and deletes each by its
    owner (`by_owner`); every process's writer then lists what stands, agreed, so a listing one process fails
    ends every process alike, none going on to a save its peer never meets."""
    deletion_settled(checkpoints)
    standing = steps_standing(checkpoints)
    for step in standing.older:
        if broadcast_from_process_zero(jax.process_index() == 0 and holds(checkpoints, size)):
            return
        by_owner("a step deleted for room",
                 lambda step=step: set_aside(epath.Path(checkpoints.path(step))).rmtree())
        agreed("the steps standing past a deletion for room", checkpoints._open().reload)
        checkpoints._committed.pop(step, None)
        checkpoints._metadata = None
        say(f"The checkpoint of step {step}, older than the last known-good step {standing.good}, is deleted "
            f"for room in {checkpoints.directory}")
        yield step


def fell_short(checkpoints: Checkpoints) -> bool:
    """Whether the newest save the checkpoints settled was skipped for want of room (`Checkpoints._lacking`;
    no other fault), no step past it committed since, and older steps stand to make room from
    (`steps_standing`): the next save then lands within its attempt, where a want of room is known. A listing
    its storage fails is said (`maintained`) and read as none, the save meeting its storage itself
    (`attempted`; the review of row 21655's fix: every skip counted, and each rank listed the directory
    alone)."""
    short = [step for step, room in checkpoints._lacking.items() if room]
    if not short:
        return False
    try:
        standing = steps_standing(checkpoints)
    except Exception as unread:
        maintained(checkpoints, "a listing of the steps standing", unread)
        return False
    return (standing.newest is None or max(short) > standing.newest) and bool(standing.older)


class Steps(NamedTuple):
    """The persistent directory's steps, as process 0 lists them (`steps_standing`): the newest committed, the
    last known-good one (the newest a resume reads), and the committed steps strictly older than it, those a
    save short of room may delete (`pruned`)."""

    newest: int | None
    good: int | None
    older: tuple[int, ...]


def steps_standing(checkpoints: Checkpoints) -> Steps:
    """`Steps`, listed by process 0 alone and told to every process in one agreement
    (`agreed_from_process_zero`), as each deletion there is made (`by_owner`): no process lists the directory
    alone (the review of row 21655's fix: a stale directory's listing failing on one rank stranded its
    peers)."""
    def listing() -> JSON:
        good = checkpoints._newest(RESUME, None)
        return [checkpoints._newest(None, None), good,
                [held for held in checkpoints.committed() if good is not None and held < good]]

    match agreed_from_process_zero("the steps standing", listing):
        case [None | int() as newest, None | int() as good, list() as older]:
            return Steps(newest, good, listed(older, "the steps older than the last known-good one",
                                              read=integer, what="a list of steps"))
    raise ValueError("process 0's listing of the steps standing holds no newest step, known-good step and "
                     "older steps")


RESCUE = "DEW_CHECKPOINT_RESCUE_DIR"
"""The environment variable naming a directory a run's last save goes to where its own directory's storage
fails it (`waited`): read by process 0 before its first wait."""


def waited(checkpoints: Checkpoints, step: int, write: Callable[[], None], fault: Fault,
           say: Callable[[str], None], local: Callable[[], None] | None = None) -> bool:
    """A run's last save, which its storage's `fault` failed, tried again until it lands, its trained state
    held meanwhile, up to the checkpoints' `wait_seconds`, past which its failure is raised (row 21655: a run
    ended on a fault its operator could have fixed, its trained state lost). Its waits double from 15 s to 10
    minutes; process 0 keeps the pool's clock and its wakeups, each wait ended early as the room it reads
    grows past what it held at the last failed attempt where the fault was for room (a quota's failure leaves
    a filesystem's room as it was), on SIGUSR1 to process 0 or on Enter at its terminal, where a directory
    typed before Enter takes the save in place of the run's (`rescued`), as one `RESCUE` names does before the
    first wait; every process tries again or stops as it says (`waking`), its `local` copy written before its
    failure is raised (`unsaved`)."""
    ends, delay = time.monotonic() + checkpoints.wait_seconds, 15.0
    rescue = (os.environ.get(RESCUE) or None) if jax.process_index() == 0 else None
    with waking(checkpoints) as waiting:
        while broadcast_from_process_zero((left := ends - time.monotonic()) > 0):
            if jax.process_index() == 0 and rescue is None:
                say(_waiting(checkpoints, step, fault, min(delay, left)))
                rescue = waiting(min(delay, left), fault.room)
            # Every process meets process 0 here, past its wait, before Orbax's save meets them at barriers
            # of a shorter patience than a wait's.
            if (rescue := broadcast_from_process_zero(rescue)) is not None:
                rescued(checkpoints, rescue, say)
                rescue = None
            again = attempted(checkpoints, step, write, landed=True)
            if again is None:
                return True
            fault, delay = again, min(delay * 2, 600.0)
    unsaved(fault, local)


def _waiting(checkpoints: Checkpoints, step: int, fault: Fault, seconds: float) -> str:
    """What process 0 says of a run's last save as it waits (`waited`)."""
    failed = (f"finds {checkpoints.directory} full ({_free(checkpoints)} bytes free of the "
              f"{checkpoints._writing} it writes)" if fault.room
              else f"could not be written to {checkpoints.directory} {fault.said()}")
    return (f"The run's last checkpoint, step {step}, {failed}. Its trained state is held: tried again in "
            f"{seconds:.0f} s, at once on SIGUSR1 (kill -USR1 {os.getpid()}) or Enter at this terminal, "
            f"where a directory typed before Enter takes the checkpoint in place of "
            f"{checkpoints.directory}, as {RESCUE} does set before the run")


def rescued(checkpoints: Checkpoints, directory: str, say: Callable[[str], None]) -> None:
    """The run's checkpoints moved to `directory` for its last save (`waited`), the store's manager let go
    (`reopened`), so the save opens the store there, the directory checked as every store's is, and writes
    the run's own record there (`_run_record.identified`, a configured run's carried), once process 0 has
    claimed it for the run (`_claimed`) and told every process; none where it is not the run's to claim, or
    its claim fails (`maintained`): said, and the save tried where it was (row 21683: a configured run's last
    step went under a record of a run defined in Python, or beside another run's steps)."""
    from dew.checkpoints import location

    moved = str(location(directory))
    try:
        foreign = agreed_from_process_zero("a rescue's directory claimed",
                                           lambda: _claimed(checkpoints, moved))
    except Exception as unread:
        maintained(checkpoints, f"a claim of the rescue directory {moved}", unread)
        return
    if foreign is not None:
        say(f"The run's last checkpoint does not go to {moved}, which {foreign}: it stays for "
            f"{checkpoints.directory}; name an empty directory, or one of this run's own")
        return
    say(f"The run's last checkpoint goes to {moved} in place of {checkpoints.directory}")
    reopened(checkpoints)
    checkpoints.directory = moved


def _claimed(checkpoints: Checkpoints, directory: str) -> str | None:
    """Why `directory` is not this run's to rescue its last save to (`rescued`); None where the run holds it:
    its record (`RUN_FILE`, `run_record`) created there where none stands, by a write the directory's storage
    refuses where one stands (`dew._files.written_once`), or standing there as this run's record, as read
    now, one this run created (`Checkpoints._claimed`) or a configured run's own; never where another run's
    record stands, nor committed steps no run's record owns (the review of row 21683's fix: two runs read one
    empty directory as theirs, and wrote their steps into it)."""
    root = epath.Path(directory)
    path = root / RUN_FILE
    steps = sorted(int(entry.name) for entry in (root.iterdir() if root.exists() else ())
                   if entry.name.isdigit() and not unfinished(entry))
    if steps and not path.exists():
        return f"holds the checkpoints of steps {steps}, which no run's record owns"
    root.mkdir(parents=True, exist_ok=True)
    if written_once(str(path), record_text(checkpoints)):
        checkpoints._claimed = directory
        return None
    # The record standing there read as it stands now, whoever made it, a directory remounted under the run
    # among them (its review: a path this run once created was read as its own whatever stood there since).
    ours = json.loads(path.read_text()) == run_record(checkpoints)
    if ours and (checkpoints._claimed == directory or checkpoints._run_record is not None):
        return None
    return f"holds another run's record ({RUN_FILE})"


@contextlib.contextmanager
def waking(checkpoints: Checkpoints) -> Iterator[Callable[[float, bool], str | None]]:
    """A wait of a run's last save (`waited`): what process 0 calls with the seconds to wait and whether the
    save wants room, which ends early once the room its directory states grows past what it held when the
    wait began, where it wants room, on SIGUSR1, or on Enter where the process's input is a terminal, and
    returns the directory typed before Enter, None where none was. Every process takes SIGUSR1's handler
    while it waits, so a signal sent to any process ends no process; the main thread alone may take one, which
    it gives back. The handler only notes the signal, taking no lock (`asked`), and the main thread's wait
    ends on it as every main-thread wait does on a signal (`dew._waits.condition_waited`, the signal's wakeup
    byte), checking the note within the second where it waits on its terminal (row 21708: the handler set an
    event whose lock the thread it interrupted held, in that event's wait or clear, and process 0 waited on
    it for ever)."""
    asked: list[int] = []
    main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGUSR1, lambda number, frame: asked.append(number)) if main else None
    terminal = sys.stdin is not None and sys.stdin.isatty()
    resting = threading.Condition(threading.Lock())

    def wait(seconds: float, room: bool) -> str | None:
        held = _bytes(checkpoints) if room else -1
        ends, typed = time.monotonic() + seconds, None
        while (not asked and (not room or _bytes(checkpoints) <= held)
               and (left := ends - time.monotonic()) > 0):
            if not terminal:
                with interrupts_held(), resting:
                    condition_waited(resting, lambda: bool(asked), min(left, 1.0))
            elif select.select([sys.stdin], [], [], min(left, 1.0))[0]:
                typed = sys.stdin.readline().strip() or None
                break
        asked.clear()
        return typed

    try:
        yield wait
    finally:
        if main:
            # A handler no Python code installed reads as None, which the default stands in for.
            signal.signal(signal.SIGUSR1, signal.SIG_DFL if previous is None else previous)


def preflight(checkpoints: Checkpoints) -> None:
    """The checkpoints' directory checked as a fit starts, before its first step (`Checkpoints.preflight`):
    where some process does not see it as process 0 writes it (`_check_shared`), or its storage fails the
    check otherwise, warned on every process with what fixes it, as every fault of the checkpoints' upkeep
    is (`maintained`), and the run trains on, each save skipped until the directory is fixed; each process
    reading it through an NFS mount that caches lookups warned of (row 21655: found at the first save, two
    hours in). A configured run's record is written then (`Checkpoints.hold_run`)."""
    failed, warnings = None, []
    try:
        warnings = _check_shared(checkpoints.directory)
    except Exception as failure:
        failed = failure
    fault = agreed_fault(checkpoints, failed, 0, seam=False)
    if fault is not None:
        _log.warning("the checkpoint directory %s fails its check %s; the run trains on, and each checkpoint "
                     "it cannot write is skipped until that is fixed", checkpoints.directory, fault.said())
    for warning in warnings:
        _log.warning("%s", warning)
    if fault is None and checkpoints._run_record is not None:
        # A configured run's record, where the check passed, as every upkeep's write: one its storage fails is
        # said, and the run's first save there writes it (`Checkpoints.hold_run`; row 21680; its review: a
        # check that failed wrote it to a directory a remount then replaced).
        try:
            by_owner("the run's record written", lambda: identified(checkpoints))
        except Exception as unwritten:
            maintained(checkpoints, "the run's record", unwritten)


def holds(checkpoints: Checkpoints, size: int) -> bool:
    """Whether the checkpoints' directory holds a save of `size` bytes beside `MARGIN`, as its filesystem
    states its room; False where none states it."""
    room = _stated(checkpoints)
    return room is not None and room[0] >= size + MARGIN and not (room[2] > 0 and room[1] == 0)


def _bytes(checkpoints: Checkpoints) -> int:
    """The bytes the checkpoints' directory holds free, as its filesystem states them; -1 where none does,
    which never grows."""
    held = _stated(checkpoints)
    return -1 if held is None else held[0]


def _free(checkpoints: Checkpoints) -> int | str:
    """The bytes the checkpoints' directory holds free, as said; "unknown" where no filesystem states it."""
    held = _stated(checkpoints)
    return "unknown" if held is None else held[0]


def _stated(checkpoints: Checkpoints) -> tuple[int, int, int] | None:
    """The room the checkpoints' directory states (`Room.held`), read as a diagnostic (`probed`)."""
    return probed(lambda: checkpoints._room.held(checkpoints.directory), checkpoints.directory)()
