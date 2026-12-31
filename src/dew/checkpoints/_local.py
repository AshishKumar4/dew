"""The local tier's steps across a pool (`Checkpoints.save_local`): each process writes its own shards on its
own disk and commits alone, so a disk that fills, a process killed as it writes or a host lost leaves the
pool's disks holding unlike steps. One rule says which step the pool can read (`readable`): the newest save
every process holds, or one whose holders hold a copy of every shard, which the others recover from them. A
resume reads that step, and the next local save leaves it, on whichever processes hold it, until it has landed
itself (`made_room`), so the pool holds one at every moment; a save of a step a process holds a copy of sets
that copy aside (`ASIDE`), where the pool reads it in place until it can read the new one, and the next save
deletes what the pool reads no more. A save is known by its step, its place in the order of the pool's local
saves and its id, never its step alone: a run that went back and wrote a step anew leaves the save before on
the disk of a process killed before it deleted it."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import logging
import os
import threading
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Concatenate, NamedTuple

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint.checkpoint_manager import MultiprocessingOptions

from dew._coordination import HEARD, PeerFailure, agreed, agreed_values, by_rank, participants
from dew._files import locked, unlocked
from dew._interrupts import (
    interrupts_held,
    interrupts_held_but,
    interrupts_landed,
    interrupts_let,
    interrupts_let_within,
)
from dew._records import JSON, integer, json_value, listed, record, text
from dew.checkpoints._handlers import _handler, _local_types
from dew.checkpoints._replicas import Grid, _covered
from dew.checkpoints._room import agreed_fault, cleared, faulted, maintained, need_here, probed, remedy, short
from dew.checkpoints._step_records import step_header
from dew.registry import from_record
from dew.telemetry.records import CheckpointSkipped

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints

_log = logging.getLogger(__name__)


class Recovery(NamedTuple):
    """The holders that can supply the local checkpoint a rank lost, and the directory the first of them holds
    it in (`place`: its local directory, or the copies set aside there, `ASIDE`)."""

    step: int
    holders: frozenset[int]
    grids: tuple[Grid, ...]
    place: str

    @property
    def lost(self) -> bool:
        return jax.process_index() not in self.holders


class Copy(NamedTuple):
    """A process's committed copy of a local save, as it tells the pool (`held`): the save's step, its place
    past every local save the pool held as it was made (`made_room`; 0 for one an earlier Dew wrote, which
    states none) and its id (`generation`; None for one written before saves had them)."""

    step: int
    order: int
    save: str | None

    @classmethod
    def told(cls, entry: JSON, key: str) -> Copy:
        match entry:
            case [step, order, None | str() as save]:
                return cls(integer(step, key), integer(order, key), save)
        raise ValueError(f"{key}={entry!r}: this field is a save's step, order and id")


class Readable(NamedTuple):
    """The local save a pool reads (`readable`), and where some processes hold no copy of it, those they
    recover it from."""

    copy: Copy
    recovery: Recovery | None


class Listed(NamedTuple):
    """One listing of the pool's local saves (`latest`): the newest step it reads, None where it reads none,
    those it recovers from, and the directory this process holds its copy in."""

    step: int | None
    recovery: Recovery | None = None
    place: tuple[int, str] | None = None


class Outcome(NamedTuple):
    """What a process's local save came to, as its peers hear it (`landed`): landed (its copy whole, or its
    writer never opened, none in flight there), short of `size` bytes of room, or broken (`broke`), with
    its `cause`, what fixes it (`remedy`) and whether the run goes on past it (`goes_on`)."""

    kind: str
    size: int = 0
    cause: str = ""
    remedy: str = ""
    goes_on: bool = False

    def said(self) -> JSON:
        return [self.kind, self.size, self.cause, self.remedy, self.goes_on]

    @classmethod
    def told(cls, said: JSON) -> Outcome:
        match said:
            case [str() as kind, int() as size, str() as cause, str() as fix, bool() as goes_on]:
                return cls(kind, size, cause, fix, goes_on)
        raise ValueError(f"{said!r}: this is no local save's outcome")


class Unlanded(NamedTuple):
    """The local save in flight until a wait settles it (`landed`): its step, the bytes this process writes of
    it, what its submission failed on where this process's disk was already short of room, its id
    (`generation`), and whether the pool refused it (`withdrawn`: its submission failed on some process)."""

    step: int
    size: int
    lacking: Exception | None
    save: str
    withdrawn: bool = False
    directory: tuple[int, int] | None = None
    """This process's local directory's device and inode as its submission found it, by which its landing
    lets go a kept read's hold of it under any name (`_unkept`); None where no writer was handed the save,
    its disk short of room to open one there (`_set_aside`)."""
    drained: bool = False
    """Whether its writer was waited for (`_drained`), what that found kept here (`lacking`, `broke`), so
    a landing a round cancelled replays it rather than waiting again: a writer raises its failure once."""
    broke: Exception | None = None
    """Its failure, other than a disk short of room, its writer's as its drain found it or this process's
    submission's (`submitted`)."""
    seam: bool = False
    """Whether `broke` is its writer's, raised by its wait, a storage seam no code of the program's runs in
    (`_room.faulted`), and not its submission's."""


def grids_recorded(written: Mapping[str, JSON]) -> JSON:
    """The grids a local step records (`Grid.each`), one a mesh: a step an earlier Dew wrote records its one
    mesh's alone (`grid`), read as the list of it."""
    if "grids" in written:
        return written["grids"]
    return None if written.get("grid") is None else [written["grid"]]


ASIDE = "replaced"
"""The directory beside a process's local steps where its copy of a step waits while a save of that step is
written in its place (`submitted`): a save the pool lists and reads where it stands (`held`), out of the
steps' manager's sight and `cleared`'s, which read a step's name alone."""

WITHDRAWN = f"{ocp.path.atomicity_types.TMP_DIR_SUFFIX}-withdrawn-"
"""What a withdrawn copy's directory is renamed with, past its step and before its save's id (`_withdrawn`):
Orbax's temporary suffix, which no listing of committed steps reads (`is_checkpoint_finalized`), and which a
writer opening there and the clearing of what failed (`cleared`) delete, its step's own temporary name
(the suffix alone) left to the step's next write."""

AGREED = "dew-agreed"
"""The file a process writes into its copy of a local save once every process agreed the copy stands
(`landed`, `_published`). A copy is a save to any listing, any handle's (`held`), only on positive evidence
the pool published it: this mark, or every process of the pool that wrote it holding its own committed copy
of the very save, each its writer's own success (a save a hard stop ended before its wait); so no copy of a
save the pool refused reads as one, the process that refused it holding none, whatever its withdrawal did or
failed to do (the review of row 21655's fix: a copy whose withdrawal failed stood whole for a fresh handle to
read, and a mark of its refusal needed a write on the storage that had failed). A copy an earlier Dew wrote
asks for no mark (its record's `agreed`) and reads as it did."""


class _Hold:
    """A thread's hold of one local process directory (`standing`): the directory open, and how many of the
    thread's reads and moves stand in it."""

    def __init__(self, fd: int) -> None:
        self.fd, self.reads, self.moves = fd, 0, 0
        self.paths: set[str] = set()
        """The names it was taken by (`_stood`, `os.path.abspath`), which a listing taken in it is known by
        (`_held_key`)."""


class _Holds(threading.local):
    """Each thread's holds (`_Hold`), by the directory's device and inode, how many of its kept reads
    (`kept`) stand open, and the one listing of the pool's local saves each handle's kept read took
    (`Listed`, by the handle): a thread's every scope there shares one descriptor, so a move inside its own
    read takes the lock whole and hands it back; another thread's, another process's, holds its own, which
    the lock keeps apart."""

    def __init__(self) -> None:
        self.held: dict[tuple[int, int], _Hold] = {}
        self.keeping = 0
        self.listed: dict[Checkpoints, tuple[tuple[int, int] | str, Listed]] = {}


_HOLDS = _Holds()


@contextlib.contextmanager
def kept() -> Iterator[None]:
    """Within the block, every lock this thread takes of a local directory to read it (`standing`) is kept
    until the block ends, its last if nested (`Checkpoints.standing`): a call, or a resume from its choice of
    step through the chosen step's last read, reads the saves it listed as it listed them, listed once
    (`latest`). It takes no lock itself: the first is taken where the pool lists its local saves together
    (`held`), inside that agreement, so a process refused it fails there with its peers told.

    Entered and left within its owner's hold, the owner's work alone let in (`Checkpoints.standing`, which
    the read methods take; a resume's choice, `dew.checkpoints._step_records.chose`, whose owners hold it): an
    interrupt landing as a block's exit began left its count taken and its listing standing, and the
    process's next read of a handle at the same address took that listing for its own, entering no agreement
    of the pool's listing where its peers did (the review of the swept reads)."""
    depth = _HOLDS.keeping
    if not depth:
        _HOLDS.listed.clear()
    _HOLDS.keeping = depth + 1
    try:
        yield
    finally:
        _HOLDS.keeping = depth
        if not depth:
            _HOLDS.listed.clear()
            for key, hold in list(_HOLDS.held.items()):
                _unkept_hold(key, hold)


def _unkept(key: tuple[int, int] | None, directory: str) -> None:
    """This thread's hold of `directory` where only its kept reads keep it (`kept`), none of its reads or
    moves standing in it, let go, with every listing its kept reads took of the saves there (`latest`): a
    read after it lists them again and takes the lock again, as one after the thread's own move does
    (`made_room`). Another directory's hold and listings stand: a kept read there reads what it listed (row
    21616: a save of one run, landed inside another's kept read, let that read's lock go)."""
    # By `key`, the directory's device and inode as the save's submission found it, a name and its aliases
    # one directory, nothing read off the disk here, so nothing fails before the writer it lets in has
    # drained (the review of row 21616's fix).
    _unlisted(key, directory)
    if key is not None and (hold := _HOLDS.held.get(key)) is not None:
        _unkept_hold(key, hold)


def _unkept_hold(key: tuple[int, int], hold: _Hold) -> None:
    """`hold` let go where only kept reads keep it, none of the thread's reads or moves standing in it."""
    if not (hold.reads or hold.moves):
        _let_go(key, hold)


def _unlisted(key: tuple[int, int] | None, directory: str) -> None:
    """Every listing this thread's kept reads took of the saves in `directory` (`latest`), the directory
    `key` names under any name of it, or `directory` by its own, let go."""
    same = {key, os.path.abspath(directory)}
    for handle in [handle for handle, (at, _) in _HOLDS.listed.items() if at in same]:
        del _HOLDS.listed[handle]


def _held_key(directory: str) -> tuple[int, int] | None:
    """The device and inode of this thread's hold of `directory`, by a name it was taken by (`_Hold.paths`);
    None where it holds none so named."""
    named = os.path.abspath(directory)
    return next((key for key, hold in _HOLDS.held.items() if named in hold.paths), None)


def _listing(directory: str) -> tuple[int, int] | str:
    """The identity a listing of `directory`'s saves is let go by (`_unlisted`): the device and inode of the
    hold it was taken in (`_held_key`), a name and its aliases one; else its name."""
    key = _held_key(directory)
    return os.path.abspath(directory) if key is None else key


class Published(ocp.path.atomicity.AtomicRenameTemporaryPath):
    """A local save's directory, renamed into its place within a move's hold of the directory it stands in
    (`standing`'s `moving`), as every move of a save there is, so no read lists the saves, then finds one
    published beside them it did not list (the review of the local tier's reads: Orbax published a step
    between a read's two listings)."""

    async def finalize(self) -> None:
        # Held whole, a rename: its directory's hold taken and given back within the hold.
        with interrupts_held(), _standing(str(self.get_final().parent), moving=True):
            await super().finalize()


def _let_go(key: tuple[int, int], hold: _Hold) -> None:
    unlocked(hold.fd)
    os.close(hold.fd)
    del _HOLDS.held[key]


def standing(checkpoints: Checkpoints, *, moving: bool = False) -> contextlib.AbstractContextManager[bool]:
    """`_standing` of this process's local directory."""
    return _standing(checkpoints.local_path, moving=moving)


@contextlib.contextmanager
def _standing(directory: str, *, moving: bool = False) -> Iterator[bool]:
    """Within the block, this process's local saves stand as they are for `checkpoints`' reads: an `flock` of
    its local directory, shared by every read there, kept for a kept read's whole span (`kept`), whole for a
    move, a rename or a deletion of a save (`moving`: `_set_aside`, `made_room`), so no read lists a save,
    then opens it moved or gone (Code-12's review of the set-aside: a second handle listing a step's save
    opened the step's place after the writer set that save aside). Each is taken inside the agreement of
    the pool's work it is part of, on this process alone. A read where no directory stands takes no lock
    and makes none, and is told so (the block is given whether the directory stood and is held), so it
    reads nothing there. Entered and left within its owner's hold (`interrupts_let_within`; a rename's, held
    whole), the wait for another's move and the owner's work alone let in: an interrupt lands with no hold
    half counted (the review of the swept reads)."""
    stood = _stood(directory, moving)
    try:
        yield stood is not None
    finally:
        if stood is not None:
            _unstood(*stood, moving)


def _stood(directory: str, moving: bool) -> tuple[tuple[int, int], _Hold] | None:
    """This thread's hold of `directory` (`_standing`) taken and counted; None where no directory stands."""
    held = _HOLDS.held
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except FileNotFoundError:
        if moving:
            raise
        return None
    stat = os.fstat(fd)
    key = (stat.st_dev, stat.st_ino)
    if (hold := held.get(key)) is None:
        hold = held[key] = _Hold(fd)
        unheld = True
    else:
        os.close(fd)
        unheld = False
    hold.paths.add(os.path.abspath(directory))
    if moving or unheld:
        try:
            interrupts_let(lambda: locked(hold.fd, shared=not moving))
        except BaseException:
            if unheld:  # This scope's descriptor, held by none.
                os.close(hold.fd)
                del held[key]
            elif not hold.moves:
                # The reads standing in it shared again: `flock` lets a shared lock go before it waits for
                # the exclusive one (the review of the swept reads' fix: an interrupt in that wait left a
                # counted read unlocked). What another moved meanwhile no listing of the thread's holds
                # (`made_room`).
                locked(hold.fd, shared=True)
            raise
    hold.moves += moving
    hold.reads += not moving
    return key, hold


def _unstood(key: tuple[int, int], hold: _Hold, moving: bool) -> None:
    """`_stood`'s hold given back: its read or move uncounted, shared again where reads stand in it, else let
    go."""
    hold.moves -= moving
    hold.reads -= not moving
    if not hold.moves and (hold.reads or _HOLDS.keeping):
        if moving:
            locked(hold.fd, shared=True)  # The reads it was taken inside hold it shared again.
    elif not hold.moves:
        _let_go(key, hold)


def _copy_at(path: epath.Path) -> Copy | None:
    """The committed local save at `path`, a step's place or a copy set aside, named by its step; None where
    none is committed there (a step still being written has no header yet)."""
    committed = _committed_at(path)
    return None if committed is None else committed[0]


def _committed_at(path: epath.Path) -> tuple[Copy, Mapping[str, object]] | None:
    """`_copy_at`'s copy, with the record its header holds."""
    header = step_header(path)
    if header is None:
        return None
    custom = header.custom_metadata or {}
    return Copy(int(path.name), custom.get("order", 0), custom.get("save")), custom


class Held(NamedTuple):
    """The local saves each process holds committed, by its rank (`held`), those of them each holds set aside
    (`ASIDE`), the directory this process holds each of its own in, its step's directory named by its step
    there: its local directory, or the copies set aside in it; and each process's local directory, as it
    resolves its own."""

    copies: dict[int, frozenset[Copy]]
    aside: dict[int, frozenset[Copy]]
    places: dict[Copy, str]
    roots: dict[int, str]
    strays: tuple[str, ...]
    """This process's committed copies no evidence publishes (`AGREED`), which its next save's room deletes
    (`_room_made`): of a save the pool refused, or one it never agreed."""


def held(checkpoints: Checkpoints) -> Held:
    """The local saves each process holds committed, in their steps' places or set aside, each listed as
    Orbax names a committed step, read without opening a manager there, which clears what a live write
    holds as it opens (`cleanup_tmp_directories`, the writer's own alone). A copy is a save only on positive
    evidence the pool published it (`AGREED`): none of a save the pool refused, whatever its withdrawal did
    (the review of the swept reads' fix: one process's whole copy of a refused save was read as the latest
    before any wait; the review of row 21655's fix: so it was where its withdrawal failed)."""
    root = epath.Path(checkpoints.local_path)
    places: dict[Copy, str] = {}
    marked: set[Copy] = set()
    strays: list[str] = []
    unlanded = checkpoints._local_unlanded
    refusing = unlanded is not None and unlanded.withdrawn

    def found() -> None:
        # Each copy the pool agreed stands, or one its pool, as large as this one, may each hold whole of
        # (`AGREED`); none of this handle's save it refused, its withdrawal still to settle.
        for directory in (root, root / ASIDE):
            for step in ocp.step.standard_name_format().find_all(directory):
                if (committed := _committed_at(step.path)) is None:
                    continue
                copy, custom = committed
                agreed = not custom.get("agreed") or (step.path / AGREED).exists()
                refused = refusing and unlanded is not None and copy.save == unlanded.save
                if not refused and (agreed or custom.get("processes") == jax.process_count()):
                    places[copy] = str(directory)
                    if agreed:
                        marked.add(copy)
                else:
                    strays.append(str(step.path))

    def own() -> JSON:
        # Listed only where the directory stood as its read took the lock: one made after, by a first
        # publication, the read lists as empty, never unlocked (row 21556: a save published there was listed
        # with no lock held, and moved before its read). One its storage fails to list (a file where the
        # directory goes, an I/O error) holds no save the pool reads, said, each local save there failing
        # in turn and skipped (row 21655: the listing's failure ended the pool at its resume).
        try:
            with interrupts_held_but() as let, standing(checkpoints) as stands:
                if stands:
                    let(found)
        except OSError as unread:
            _log.warning("the local checkpoints in %s could not be listed (%s), and none there is read", root,
                         repr(unread))
            places.clear()
            marked.clear()
            strays.clear()
        saves = {name: [json_value([*copy], "a local save") for copy, place in places.items()
                        if name == "held" or (name == "aside" and place != str(root))
                        or (name == "agreed" and copy in marked)] for name in ("held", "aside", "agreed")}
        return {"root": str(root), **saves}

    _, told = agreed_values("this process's local steps", own, lambda copies: copies)

    def saves(name: str) -> dict[int, frozenset[Copy]]:
        return by_rank([frozenset(listed(record(copies, "a process's local saves").get(name),
                                         f"a process's local saves {name}", read=Copy.told,
                                         what="a list of saves")) for copies in told])

    roots = by_rank([text(record(copies, "a process's local saves").get("root"),
                          "a process's local directory") for copies in told])
    # A save any holder's mark publishes is every holder's, its agreement the pool's (the review of row
    # 21655's fix: a holder whose mark failed lost its copy, which the pool needed where another's replica was
    # gone).
    holding = saves("held")
    published = frozenset().union(*saves("agreed").values())
    whole = frozenset.intersection(*holding.values())
    copies = {rank: frozenset(copy for copy in own if copy in published or copy in whole)
              for rank, own in holding.items()}
    unpublished = [copy for copy in places if copy not in copies[jax.process_index()]]
    strays.extend(str(epath.Path(places.pop(copy)) / str(copy.step)) for copy in unpublished)
    aside = {rank: own & copies[rank] for rank, own in saves("aside").items()}
    return Held(copies, aside, places, roots, tuple(strays))


def latest(checkpoints: Checkpoints, pinned: tuple[int, object] | None = None) -> Listed:
    """The newest save the pool can read (`readable`), or the one of `pinned`, a step and its save's id, where
    it still can read that save. Within a kept read (`kept`) the pool's saves are listed once, every read of
    them after reading that listing: a read that chose a step from one listing and asked another whether it
    was a local one found a step published between the two, and read the step it chose from the persistent
    tier, or another save of its number (the review of the local tier's reads)."""
    def listed() -> Listed:
        inventory = held(checkpoints)
        found = readable(checkpoints, inventory,
                         lambda copy: pinned is None or (copy.step, copy.save) == pinned)
        if found is None:
            return Listed(None)
        place = found.copy.step, inventory.places.get(found.copy, checkpoints.local_path)
        return Listed(found.copy.step, found.recovery, place)

    if pinned is not None:
        return listed()
    if _HOLDS.keeping and (kept := _HOLDS.listed.get(checkpoints)) is not None:
        return kept[1]
    found = listed()
    if _HOLDS.keeping:
        # By the handle itself, held while the kept read stands, so no handle made after it at its address
        # takes its listing (the review of row 21616's fix).
        _HOLDS.listed[checkpoints] = (_listing(checkpoints.local_path), found)
    return found


def readable(checkpoints: Checkpoints, inventory: Held,
             wanted: Callable[[Copy], bool] = lambda _: True) -> Readable | None:
    """The newest `wanted` save the pool holds (`held`) it can read: one every process holds, or one whose
    holders hold a copy of every shard (`_covered`), which the others recover from them. Of a step's two
    saves the later by the pool's order; two of one place, both an earlier Dew's, say nothing of which came
    later, so neither is read."""
    copies = inventory.copies
    saves = sorted({copy for own in copies.values() for copy in own if wanted(copy)},
                   key=lambda copy: copy[:2], reverse=True)
    for copy in saves:
        if sum(copy[:2] == other[:2] for other in saves) > 1:
            continue
        holders = frozenset(rank for rank, own in copies.items() if copy in own)
        if len(holders) == len(copies):
            return Readable(copy, None)
        recorded = checkpoints._from_holder(holders, lambda copy=copy: grids_recorded(checkpoints._header(
            copy.step, local=True, root=inventory.places[copy]).custom_metadata or {}))
        grids = [from_record(Grid, grid) for grid in recorded] if isinstance(recorded, list) else None
        if grids is not None and _covered(grids, holders):
            first = min(holders)
            place = epath.Path(inventory.roots[first])
            if copy in inventory.aside[first]:
                place = place / ASIDE
            return Readable(copy, Recovery(copy.step, holders, tuple(grids), str(place)))
    return None


def steps(checkpoints: Checkpoints, directory: str, *, writes: bool) -> ocp.CheckpointManager:
    """A manager of this process's local steps in `directory`: the writer's (`writes`), which clears what its
    own writes left as it opens, or a reader's, which leaves every directory there as it stands, a write
    another handle has in flight among them."""
    # Independent local managers write every local shard and wait only for their own rank.
    # This keeps a failed background write from stranding peers at Orbax's finalize barrier.
    # Host arrays are written by rank zero alone, so the position table is replicated on device.
    me = jax.process_index()
    multiprocessing = MultiprocessingOptions(primary_host=me, active_processes={me},
                                             barrier_sync_key_prefix=prefix(checkpoints))
    options = ocp.CheckpointManagerOptions(
        create=False, cleanup_tmp_directories=writes, enable_async_checkpointing=writes,
        multiprocessing_options=multiprocessing, temporary_path_class=Published)
    return ocp.CheckpointManager(directory, options=options, item_handlers=_handler(
        checkpoints.codec, use_ocdbt=True, use_zarr3=True, multiprocessing_options=multiprocessing,
        type_handler_registry=_local_types(checkpoints.codec)))


def prefix(checkpoints: Checkpoints) -> str:
    """The key this process's local managers' barriers and directory signals go by (Orbax's signals namespace
    is a manager's barrier prefix, `CheckpointManager._signals_namespace`): its rank's and its local
    directory's, so no save of another rank, nor of another pool the coordination service serves, releases
    its writers (two pools of one process each once shared a key, one's cleanup deleting it under the other's
    wait)."""
    return f"local{jax.process_index()}-{hashlib.sha256(checkpoints.local_path.encode()).hexdigest()[:16]}"


def root(checkpoints: Checkpoints, step: int) -> str:
    """The directory this process holds the local save of `step` the pool reads in
    (`Checkpoints._local_latest`): its local directory, or the copies set aside there (`ASIDE`)."""
    place = checkpoints._local_place
    return place[1] if place is not None and place[0] == step else checkpoints.local_path


@contextlib.contextmanager
def reading(checkpoints: Checkpoints, step: int) -> Iterator[ocp.CheckpointManager]:
    """A reader of this process's local save of `step` where it stands (`root`), opened for the read alone
    (`steps`)."""
    with steps(checkpoints, root(checkpoints, step), writes=False) as reader:
        yield reader


def lacks_room(checkpoints: Checkpoints, failed: Exception, size: int) -> bool:
    """Whether a local save of `size` bytes failed for want of room on this process's disk, by the rule the
    persistent tier's saves are judged by (`short`): an errno among its causes, or, of its storage writes
    alone (`size` the bytes they wrote), a failure with the disk short of the save, as TensorStore's native
    writes raise one, naming no errno. Its writer's
    opening, reload or setting aside writes no save: a failure there with no errno of room (row 21350: a
    `ValueError` opening it) is no want of room whatever the disk holds, so is read with `size` 0."""
    room = checkpoints._room
    return short(failed, probed(lambda: room.held(checkpoints.local_path), checkpoints.local_path), size)


def _lacking[T](checkpoints: Checkpoints, part: Callable[[], T], size: int) -> Exception | None:
    """`part` run: None where it ends, its failure where that is for want of room (`lacks_room`, `size` the
    bytes of a save it writes, 0 for its writer's opening or setting aside), any other raised."""
    try:
        part()
    except Exception as failed:
        if not lacks_room(checkpoints, failed, size):
            raise
        return failed
    return None


def _set_aside(checkpoints: Checkpoints, step: int) -> None:
    """This process's copy of `step`, where it holds one, set aside (`ASIDE`) for a save of the step, which
    Orbax writes only where no step stands: read where it stands until the pool can read the new save, then
    deleted as the next save makes room (`made_room`). The writer opens here, on a first save, making its
    directory, inside the submission's agreement (`submitted`), as is every failure of it."""
    local = checkpoints._open_local()
    if step not in local.all_steps():
        return
    root = epath.Path(checkpoints.local_path)

    def aside() -> None:
        (root / ASIDE).mkdir(exist_ok=True)
        (root / str(step)).rename(root / ASIDE / str(step))

    interrupts_let_within(standing(checkpoints, moving=True), aside)
    local.reload()


def submitted(checkpoints: Checkpoints, step: int, tree: Mapping[str, object], save: Callable[[], bool],
              identity: str) -> None:
    """`save`, this process's local save of `step`, of `tree`, handed to its writer past its copy of the
    step set aside (`_set_aside`), on every process or on none: a disk already short of room is settled where
    the save is waited for (`landed`), any other failure raised on each, before one waits for a save another
    never began. Admitted on every process or on none before any begins its write: what the save kept lands
    in that agreement (`Checkpoints.save_local`), so no process writes a save another cancelled (the review
    of the swept reads' fix: one process cancelling as another began its write left a save the pool could
    recover from that one). Past it, in flight on every process from before the submission's round
    (`_local_unlanded`), whatever that round says, so a wait drains each process's write, begun or not, and
    withdrawn, on every process, where that round failed on any (the review of the swept reads' fix: one
    process's write past another's failed submission stood whole, a save the pool could recover from it)."""
    size = need_here(tree)

    def submitting() -> Exception | None:
        lacking = _lacking(checkpoints, lambda: _set_aside(checkpoints, step), 0)
        # The directory the writer opened in identified before it is handed the save, which a kept read of
        # it would hold from publishing were its landing to let go of nothing (the review of row 21616's fix).
        directory = None if lacking is not None else _identified(checkpoints.local_path)
        checkpoints._local_unlanded = Unlanded(step, size, lacking, identity, directory=directory)
        lacking = lacking or _lacking(checkpoints, save, size)
        checkpoints._local_unlanded = checkpoints._local_unlanded._replace(lacking=lacking)
        return lacking

    agreed("a local save's admission", interrupts_landed)
    checkpoints._local_unlanded = unlanded = Unlanded(step, size, None, identity)
    try:
        agreed("a local save's submission", submitting)
    except BaseException as refused:
        # Refused, drained and withdrawn on every process before the refusal is raised, so no handle reads
        # a copy of it after (`landed`); kept refused for the next wait where that fails. This process's own
        # failure is its landing's to tell (`Unlanded.broke`): one of its storage, which a run goes on past,
        # is skipped there, every process alike (row 21655), and any other raised; an interrupt or a
        # cancellation is raised past the landing.
        record = (checkpoints._local_unlanded or unlanded)._replace(withdrawn=True)
        own = isinstance(refused, Exception) and not isinstance(refused, PeerFailure) and record.broke is None
        checkpoints._local_unlanded = record._replace(broke=refused) if own else record
        landed(checkpoints)
        if not isinstance(refused, Exception):
            raise


def landed(checkpoints: Checkpoints) -> None:
    """The local save in flight waited for on every process and its outcome settled alike, as every wait on
    the persistent writer settles its own (`_room.landed`): a step any process's disk had no room for is
    skipped (`Checkpoints.skips`), its partial write there cleared, the steps before it left as they were;
    one any process's storage failed otherwise is withdrawn from every one (`_withdrawn`), then skipped, the
    run training on (row 21655), any other failure, of the code, raised on every one. In flight until that
    round has passed on every process: a round one process cancels, as an interrupt it kept lands there
    (`interrupts_landed`), leaves it for the next wait on every one (the review of the swept reads' fix: it
    was let go as the wait began, and the retry drained nothing), and one passed lets it go on every one,
    held with what it settled (one arriving in the round lands past both). Each process's drain is agreed
    before anything is cleared or withdrawn, so a clearing that fails, best-effort past the round, can never
    end the round before every process hears another's failure (row 21658: a clearing's failure ended the
    round, and a peer's whole copy of a save another's writer failed stood)."""
    unlanded = checkpoints._local_unlanded
    if unlanded is None:
        return

    def landing() -> Outcome:
        """What this process's save came to (`Outcome`): the failure its writer or its submission met where
        one did (`Unlanded.broke`)."""
        # The listings the thread's kept reads took of the saves' directory, by any name of it, and the lock
        # it keeps there for them alone, let go on every process that lands the save, held, before any
        # wait, inside the landing's agreement: the writer's publication, on Orbax's writer's thread, asks
        # the directory whole, which a kept lock left waiting on the thread waiting on it (row 21535: a save
        # and its wait, or a pinned-host save landing as it is written, inside `Checkpoints.standing`); and a
        # process whose landing its round cancelled, or whose writer never opened, lists again after it as
        # its peers do (the review of its fix). Another directory's stand (row 21616).
        _unkept(unlanded.directory, checkpoints.local_path)
        interrupts_landed()  # What a held save or wait kept lands in its agreement.
        drained = _drained(checkpoints)
        if (broke := drained.broke) is not None:
            room = probed(lambda: checkpoints._room.held(checkpoints.local_path), checkpoints.local_path)
            goes_on = faulted(broke, drained.seam, room, drained.size) is not None
            return Outcome("broke", 0, f"{type(broke).__name__}: {broke}"[:2000], remedy(broke), goes_on)
        return Outcome("landed") if drained.lacking is None else Outcome("room", drained.size)

    with interrupts_held():
        _, told = agreed_values("the local save in flight", landing, Outcome.said)
        # A write some process's writer or submission failed on, its writer drained, withdrawn on every
        # process before it is skipped or its failure raised, as one whose submission failed is (row 21615: a
        # copy one process finished stood beside another's failed write for a fresh handle to read), and
        # withdrawn again by the next wait where the withdrawal fails. A round that breaks, or a failure no
        # writer's, raises from the round, the write in flight for the next wait, its drain's outcome kept for
        # it, as a cancellation leaves it.
        said = {rank: Outcome.told(outcome) for rank, outcome in zip(participants(), told, strict=True)}
        failed = {rank: outcome for rank, outcome in said.items() if outcome.kind == "broke"}
        record = checkpoints._local_unlanded
        assert record is not None, "a save in flight stands till its landing's round passes"
        if failed:
            record = checkpoints._local_unlanded = record._replace(withdrawn=True)
        needed = max([outcome.size for outcome in said.values() if outcome.kind == "room"] or [0])
        if record.withdrawn:
            _withdrawn_together(checkpoints, record, failed)
        else:
            # The pool agreed each whole copy stands, one short of room's process holding none (its
            # peers' copies the pool reads where they hold every shard, `readable`): each marks its own
            # so (`AGREED`); a mark its storage fails is said, that copy read only where every process
            # holds its own.
            try:
                agreed("a local save published", lambda: _published(checkpoints, record))
            except Exception as marking:
                maintained(checkpoints, "a local save's agreement marked", marking)
        checkpoints._local_unlanded = None
        if needed or record.withdrawn:
            checkpoints._local_written = None
        if record.lacking is not None:
            # Its partial write cleared past the round, best-effort: a clearing a broken disk fails is said,
            # the leftovers Orbax's next opening of the writer there clears (row 21658).
            try:
                cleared(checkpoints.local_path)
            except Exception as clearing:
                _log.warning("the local checkpoint of step %d left a partial write in %s, not cleared: %s",
                             record.step, checkpoints.local_path, repr(clearing))
        ended = [rank for rank, outcome in failed.items() if not outcome.goes_on]
        if ended:  # Every process told in the round: its own failure, else its first peer's.
            if record.broke is not None and jax.process_index() in ended:
                vars(record.broke)[HEARD] = participants()
                raise record.broke
            raise PeerFailure(f"the local save of step {record.step} failed on rank {ended[0]}: "
                              f"{failed[ended[0]].cause}", phase="the local save in flight", rank=ended[0])
        assert checkpoints.local_directory is not None
        if needed and not failed:  # Read from its peers' copies where they hold every shard (`readable`).
            short = tuple(sorted(rank for rank, outcome in said.items() if outcome.kind == "room"))
            checkpoints.skips.append(CheckpointSkipped(checkpoints.local_directory, record.step, needed,
                                                       ranks=short))
        if failed:  # One record of the save, its storage's failure, a want of room beside it or not.
            cause, fix = failed[min(failed)].cause, failed[min(failed)].remedy
            checkpoints.skips.append(CheckpointSkipped(checkpoints.local_directory, record.step, record.size,
                                                       cause, tuple(sorted(failed)), fix))
            _log.warning("the local checkpoint of step %d could not be written on process(es) %s, %s: %s; "
                         "withdrawn from every process, and the run trains on", record.step, sorted(failed),
                         cause, fix)


def _withdrawn_together(checkpoints: Checkpoints, record: Unlanded, failed: Mapping[int, Outcome]) -> None:
    """`record`'s save withdrawn from every process (`_withdrawn`), agreed. A withdrawal its storage fails,
    where every failing process's save failed on its storage, is said (`maintained`), the run training on,
    the copies it left read by no handle all the same, no evidence publishing them (`AGREED`), and deleted as
    the next save makes its room (`Held.strays`); any other failure of it raised on every process, as is the
    run's own."""
    try:
        agreed("a local save withdrawn", lambda: _withdrawn(checkpoints, record))
    except Exception as withdrawing:
        if not all(outcome.goes_on for outcome in failed.values()):
            raise
        maintained(checkpoints, "a local save's withdrawal", withdrawing)


def _drained(checkpoints: Checkpoints) -> Unlanded:
    """The save in flight's record (`_local_unlanded`) with what its writer's wait found, waited for once
    (`Unlanded.drained`): its disk short of room (`lacking`, which its landing clears), another failure
    (`broke`, kept where its submission already met one), or neither, kept in the record as soon as it is
    known, so a landing a round cancelled replays it, where a writer raises its failure once and a second wait
    would find it landed (the review of row 21615's fix: a failure lost to a round another process cancelled,
    and the copies that finished read). A save whose submission found no room is not waited for: its writer
    holds none of it."""
    unlanded = checkpoints._local_unlanded
    assert unlanded is not None, "a landing drains the save in flight"
    if unlanded.drained:
        return unlanded
    local, failure = checkpoints._local_manager, None
    if unlanded.lacking is None and local is not None:
        try:
            interrupts_let(local.wait_until_finished)
        except Exception as waited:  # Its writer's own, kept for every landing of the save to state.
            failure = waited
    # The writer's outcome kept before its disk's room is read for it, so nothing that read does loses it (the
    # review of row 21655's fix: a probe that failed lost the failure, and the retry read the write landed).
    drained = unlanded._replace(drained=True, broke=unlanded.broke or failure,
                                seam=unlanded.seam or (unlanded.broke is None and failure is not None))
    checkpoints._local_unlanded = drained
    if failure is not None and drained.broke is failure and lacks_room(checkpoints, failure, unlanded.size):
        checkpoints._local_unlanded = drained._replace(lacking=failure, broke=None)
    lacking = checkpoints._local_unlanded.lacking
    if lacking is not None:
        _log.warning("the local checkpoint of step %d finds %s full: skipped, the steps before it as they "
                     "were (%s: %s)", unlanded.step, checkpoints.local_path, type(lacking).__name__, lacking)
    return checkpoints._local_unlanded


def _published(checkpoints: Checkpoints, record: Unlanded) -> None:
    """This process's copy of `record`'s save, where it holds one in its step's place, marked as one the pool
    agreed stands (`AGREED`)."""
    place = epath.Path(checkpoints.local_path) / str(record.step)
    if (copy := _copy_at(place)) is not None and copy.save == record.save:
        (place / AGREED).touch()


def _identified(directory: str) -> tuple[int, int]:
    """`directory`'s device and inode: a save's submission reads them once, inside its agreement, of the
    directory its writer opened in, which stands from then on (`Unlanded.directory`)."""
    stat = os.stat(directory)
    return stat.st_dev, stat.st_ino


def _withdrawn(checkpoints: Checkpoints, unlanded: Unlanded) -> None:
    """This process's copy of a save whose submission some process refused (`Unlanded.withdrawn`), taken out
    of its step's place by its exact id, the earlier copy of its step set aside for it left to stand
    (`ASIDE`): no process keeps a save that raised for the pool to read (the review of the swept reads' fix:
    one whole replica of a refused save was read as the latest). Renamed first, in one call, to a temporary
    name of Orbax's (`WITHDRAWN`), which no listing reads as a save, Orbax's nor a fresh handle's, then
    deleted: a deletion that fails leaves no save there to read, only what the next withdrawal, the writer's
    clearing of what failed (`cleared`) or Orbax's opening of a writer there deletes (row 21511: a deletion
    failing on one process left its whole replica for a fresh handle to read before the retry)."""
    root = epath.Path(checkpoints.local_path)
    if not root.exists():  # A process whose directory its writer never made holds no copy.
        return
    place = root / str(unlanded.step)
    gone = root / f"{unlanded.step}{WITHDRAWN}{unlanded.save}"

    def withdrawing() -> None:
        # Read, renamed and deleted under the move's one hold: no writer puts another save there between.
        if (copy := _copy_at(place)) is not None and copy.save == unlanded.save:
            place.rename(gone)
        if gone.exists():
            gone.rmtree()

    interrupts_let_within(standing(checkpoints, moving=True), withdrawing)
    if checkpoints._local_manager is not None:
        checkpoints._local_manager.reload()


def made_room(checkpoints: Checkpoints, step: int) -> int | None:
    """Room made for a local save of `step`, and its place in the order of the pool's local saves (`Copy`),
    past every one a process holds: the save before it landed and settled, every local save deleted but the
    newest up to `step` that the pool can read (`readable`), on whichever processes hold it, in its step's
    place or set aside, agreed, so no process submits the save where another failed to make its room; that
    save, where it stands in `step`'s place, set aside in turn as the new one is submitted (`submitted`). So
    as a step is written each disk holds one whole step at most beside it, and the pool one it resumes from
    where the run ends before the write commits.

    Past the pool's listing, before it moves a save, it lets go every listing this thread's kept reads took
    (`latest`): its moves, and another's in the wait for them, change what they listed (the review of the
    swept reads' fix: a move inside a kept read gave up the read's shared lock as it waited for the exclusive
    one, and a writer that moved a save meanwhile left the listing naming it), so a read after them lists
    the pool's saves again, with the pool. Let go once the listing's round passed on every process, within the
    save's hold (`Checkpoints.save_local`), so every process lets go or none: an interrupt arriving before or
    in that round lands in the room's agreement, after it, every process's failure there. Where its storage
    fails any of it, every process alike past that agreement (`agreed_fault`), the save is skipped on every
    one, said, the run training on, and None returned (row 21655: a lock or a deletion refused ended the
    run); any other failure raised on every one."""
    try:
        return _room_made(checkpoints, step)
    except Exception as failed:
        fault = agreed_fault(checkpoints, failed, 0, directory=checkpoints.local_path)
        assert fault is not None and checkpoints.local_directory is not None, "a failure every process heard"
        rank = min(fault.told)
        cause, fix = fault.told[rank]
        checkpoints.skips.append(CheckpointSkipped(checkpoints.local_directory, step, 0, cause,
                                                   tuple(sorted(fault.told)), fix))
        _log.warning("the local checkpoint of step %d could not make its room %s; skipped, and the run "
                     "trains on", step, fault.said())
        return None


def _room_made(checkpoints: Checkpoints, step: int) -> int:
    """`made_room`'s room made, and the save's place in the order of the pool's local saves, every copy here
    no evidence publishes deleted with the rest (`Held.strays`)."""
    landed(checkpoints)
    inventory = held(checkpoints)
    _unlisted(_held_key(checkpoints.local_path), checkpoints.local_path)
    found = readable(checkpoints, inventory, lambda copy: copy.step <= step)
    kept = None if found is None else found.copy

    def room() -> None:
        interrupts_landed()  # What the save kept lands in its agreement (`Checkpoints.save_local`).
        doomed = [*(epath.Path(directory) / str(copy.step) for copy, directory in inventory.places.items()
                    if copy != kept), *map(epath.Path, inventory.strays)]

        def deleted() -> None:
            for path in doomed:
                path.rmtree()

        if doomed:
            interrupts_let_within(standing(checkpoints, moving=True), deleted)
        # The writer, where it is open, lists what stands; a first save opens it as it is submitted.
        if checkpoints._local_manager is not None:
            checkpoints._local_manager.reload()

    agreed("a local save's room made", room)
    return 1 + max((copy.order for every in inventory.copies.values() for copy in every), default=0)


READS = ("_read_step", "_custom_of", "_step_metadata", "_local_latest", "artifact", "training",
         "memory_timing", "local_save", "stored", "boxed_axes", "source")
"""The methods of `Checkpoints` that list this process's local saves and read one, each whole within one read
of the directory (`standing`), from its listing through its last read."""


def stand_reads(cls: type) -> None:
    """Each of `cls`'s `READS` run within a read of its local directory (`standing`)."""
    for name in READS:
        setattr(cls, name, _standing_read(getattr(cls, name)))


def _standing_read[**P, T](read: Callable[Concatenate[Checkpoints, P], T]
                           ) -> Callable[Concatenate[Checkpoints, P], T]:
    @functools.wraps(read)
    def standing_read(checkpoints: Checkpoints, /, *args: P.args, **kwargs: P.kwargs) -> T:
        return checkpoints.standing(functools.partial(read, checkpoints, *args, **kwargs))

    return standing_read
