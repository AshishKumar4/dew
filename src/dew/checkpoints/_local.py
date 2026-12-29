"""The local tier's steps across a pool (`Checkpoints.save_local`): each process writes its own shards on its
own disk and commits alone, so a disk that fills, a process killed as it writes or a host lost leaves the
pool's disks holding unlike steps. One rule says which step the pool can read (`readable`): the newest save
every process holds, or one whose holders hold a copy of every shard, which the others recover from them. A
resume reads that step, and the next local save leaves it, on whichever processes hold it, until it has landed
itself (`made_room`), so the pool holds one at every moment. A save is known by its step, its place in the
order of the pool's local saves and its id, never its step alone: a run that went back and wrote a step anew
leaves the save before on the disk of a process killed before it deleted it."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
from etils import epath

from dew._coordination import agreed, agreed_values, by_rank
from dew._interrupts import interrupts_let
from dew._records import JSON, integer, integers, json_value, listed
from dew.checkpoints._replicas import Grid, _covered
from dew.checkpoints._room import cleared, says_full
from dew.checkpoints._step_records import step_header
from dew.registry import from_record
from dew.telemetry.records import CheckpointSkipped

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints

_log = logging.getLogger(__name__)


class Recovery(NamedTuple):
    """The holders that can supply the local checkpoint a rank lost."""

    step: int
    holders: frozenset[int]
    grids: tuple[Grid, ...]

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


class Unlanded(NamedTuple):
    """The local save in flight until a wait settles it (`landed`): its step, the bytes this process writes of
    it, and what its submission failed on where this process's disk was already short of room."""

    step: int
    size: int
    lacking: Exception | None


def grids_recorded(written: Mapping[str, JSON]) -> JSON:
    """The grids a local step records (`Grid.each`), one a mesh: a step an earlier Dew wrote records its one
    mesh's alone (`grid`), read as the list of it."""
    if "grids" in written:
        return written["grids"]
    return None if written.get("grid") is None else [written["grid"]]


def held(checkpoints: Checkpoints) -> dict[int, frozenset[Copy]]:
    """The local saves each process holds committed, by its rank."""
    root = epath.Path(checkpoints.local_path)

    def own() -> list[JSON]:
        if checkpoints._local_manager is None and not root.is_dir():
            return []
        # A step still being written has no header yet.
        headers = {step: step_header(root / str(step)) for step in checkpoints._open_local().all_steps()}
        records = {step: header.custom_metadata or {}
                   for step, header in headers.items() if header is not None}
        return [json_value([step, custom.get("order", 0), custom.get("save")], "a local save")
                for step, custom in records.items()]

    _, told = agreed_values("this process's local saves", own, lambda copies: copies)
    return by_rank([frozenset(listed(copies, "a process's local saves", read=Copy.told,
                                     what="a list of saves")) for copies in told])


def readable(checkpoints: Checkpoints, copies: Mapping[int, frozenset[Copy]],
             wanted: Callable[[Copy], bool] = lambda _: True) -> Readable | None:
    """The newest `wanted` save of `copies` (`held`) the pool can read: one every process holds, or one whose
    holders hold a copy of every shard (`_covered`), which the others recover from them. Of a step's two
    saves the later by the pool's order; two of one place, both an earlier Dew's, say nothing of which came
    later, so neither is read."""
    saves = sorted({copy for own in copies.values() for copy in own if wanted(copy)},
                   key=lambda copy: copy[:2], reverse=True)
    for copy in saves:
        if sum(copy[:2] == other[:2] for other in saves) > 1:
            continue
        holders = frozenset(rank for rank, own in copies.items() if copy in own)
        if len(holders) == len(copies):
            return Readable(copy, None)
        recorded = checkpoints._from_holder(holders, lambda step=copy.step: grids_recorded(
            checkpoints._header(step, local=True).custom_metadata or {}))
        grids = [from_record(Grid, grid) for grid in recorded] if isinstance(recorded, list) else None
        if grids is not None and _covered(grids, holders):
            return Readable(copy, Recovery(copy.step, holders, tuple(grids)))
    return None


def lacks_room(checkpoints: Checkpoints, failed: Exception) -> bool:
    """Whether a local save failed for want of room on this process's disk, by an errno among its causes
    (`says_full`), and the checkpoints' `faults` lets the run go on past it."""
    return checkpoints.faults != "raise" and bool(says_full(failed))


def submitted(checkpoints: Checkpoints, step: int, size: int, save: Callable[[], object]) -> None:
    """`save`, this process's local save of `step`, `size` bytes, handed to its writer, on every process or on
    none: a disk already short of room is settled where the save is waited for (`landed`), any other failure
    raised on each, before one waits for a save another never began."""
    def submitting() -> Exception | None:
        try:
            save()
        except Exception as failed:
            if not lacks_room(checkpoints, failed):
                raise
            return failed
        return None

    lacking = agreed("a local save's submission", submitting)
    checkpoints._local_unlanded = Unlanded(step, size, lacking)


def landed(checkpoints: Checkpoints) -> None:
    """The local save in flight waited for on every process and its outcome settled alike, as every wait on
    the persistent writer settles its own (`_room.landed`): a step any process's disk had no room for is
    skipped (`Checkpoints.skips`), its partial write there cleared, the steps before it left as they were; any
    other failure ends every process."""
    unlanded, checkpoints._local_unlanded = checkpoints._local_unlanded, None
    if unlanded is None:
        return

    def landing() -> int:
        """The bytes this process's disk had no room for, none where its copy landed."""
        failed = unlanded.lacking
        if failed is None:
            try:
                interrupts_let(checkpoints._open_local().wait_until_finished)
                return 0
            except Exception as met:
                if not lacks_room(checkpoints, met):
                    raise
                failed = met
        cleared(checkpoints.local_path)
        _log.warning("the local checkpoint of step %d finds %s full: skipped, the steps before it as they "
                     "were (%s: %s)", unlanded.step, checkpoints.local_path, type(failed).__name__, failed)
        return unlanded.size

    _, told = agreed_values("the local save in flight", landing, lambda needed: needed)
    if needed := max(integers(told, "the bytes each local save lacked")):
        assert checkpoints.local_directory is not None
        checkpoints._local_written = None
        checkpoints.skips.append(CheckpointSkipped(checkpoints.local_directory, unlanded.step, needed))


def made_room(checkpoints: Checkpoints, step: int) -> int:
    """Room made for a local save of `step`, and its place in the order of the pool's local saves (`Copy`),
    past every one a process holds: the save before it landed and settled, every local step deleted but the
    newest before `step` that the pool can read (`readable`), on whichever processes hold it. So as a step is
    written each disk holds one whole step at most beside it, and the pool one it resumes from where the run
    ends before the write commits."""
    landed(checkpoints)
    copies = held(checkpoints)
    kept = readable(checkpoints, copies, lambda copy: copy.step < step)
    own, local = {copy.step: copy for copy in copies[jax.process_index()]}, checkpoints._open_local()
    for at in local.all_steps():
        if kept is None or own.get(at) != kept.copy:
            local.delete(at)
    return 1 + max((copy.order for every in copies.values() for copy in every), default=0)
