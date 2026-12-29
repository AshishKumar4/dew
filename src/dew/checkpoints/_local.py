"""The local tier's steps across a pool (`Checkpoints.save_local`): each process writes its own shards on its
own disk and commits alone, so a disk that fills, a process killed as it writes or a host lost leaves the
pool's disks holding unlike steps. One rule says which step the pool can read (`readable`): the newest save
every process holds, or one whose holders hold a copy of every shard, which the others recover from them. A
resume reads that step, and the next local save leaves it, on whichever processes hold it, until it has landed
itself (`made_room`), so the pool holds one at every moment. A save is known by its step and its id, never its
step alone."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, NamedTuple

import jax
from etils import epath

from dew._coordination import agreed_values, by_rank
from dew._interrupts import interrupts_let
from dew._records import JSON, integer, integers, json_value, listed
from dew.checkpoints._replicas import Grid, _covered
from dew.checkpoints._room import cleared, short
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


class LocalSave(NamedTuple):
    """A local save the pool can read (`readable`): its step, its save's id, and where some processes hold no
    copy of it, those they recover it from."""

    step: int
    save: str | None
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


def _held_step(entry: JSON, key: str) -> tuple[int, str | None]:
    """A local step and its save's id, as a process tells its pool the steps it holds (`held`)."""
    match entry:
        case [step, None | str() as save]:
            return integer(step, key), save
    raise ValueError(f"{key}={entry!r}: this field is a step and its save's id")


def held(checkpoints: Checkpoints, wanted: Callable[[int], bool] = lambda _: True
         ) -> dict[int, dict[int, str | None]]:
    """The `wanted` local steps each process holds committed, by its rank, each with its save's id
    (`generation`, None for a step an earlier Dew wrote without one). Two processes that list a step hold one
    save of it only where the ids are one: a process killed before it deleted a step its peers were writing
    anew still holds the save before."""
    root = epath.Path(checkpoints.local_path)

    def own() -> list[JSON]:
        if checkpoints._local_manager is None and not root.is_dir():
            return []
        # A step still being written has no header yet.
        headers = {step: step_header(root / str(step))
                   for step in checkpoints._open_local().all_steps() if wanted(step)}
        return [[step, json_value((header.custom_metadata or {}).get("save"), "a local step's save")]
                for step, header in headers.items() if header is not None]

    _, told = agreed_values("this process's local steps", own, lambda steps: steps)
    return by_rank([dict(listed(steps, "a process's local steps", read=_held_step,
                                what="a list of steps and their saves")) for steps in told])


def readable(checkpoints: Checkpoints, steps: Mapping[int, Mapping[int, str | None]]) -> LocalSave | None:
    """The newest save of `steps` (`held`) the pool can read: one every process holds, or one whose holders
    hold a copy of every shard (`_covered`), which the others recover from them."""
    saves = {(step, save) for own in steps.values() for step, save in own.items()}
    for step, save in sorted(saves, key=lambda found: (found[0], str(found[1])), reverse=True):
        holders = frozenset(rank for rank, own in steps.items() if (step, save) in own.items())
        if len(holders) == len(steps):
            return LocalSave(step, save, None)
        recorded = checkpoints._from_holder(holders, lambda step=step: grids_recorded(
            checkpoints._header(step, local=True).custom_metadata or {}))
        grids = [from_record(Grid, grid) for grid in recorded] if isinstance(recorded, list) else None
        if grids is not None and _covered(grids, holders):
            return LocalSave(step, save, Recovery(step, holders, tuple(grids)))
    return None


def lacks_room(checkpoints: Checkpoints, failed: BaseException, size: int) -> bool:
    """Whether a local save of `size` bytes failed for want of room on this process's disk, by the persistent
    tier's one rule (`short`), and the checkpoints' `faults` lets the run go on past it."""
    return checkpoints.faults != "raise" and short(
        failed, lambda: checkpoints.room.held(checkpoints.local_path), size)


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
                if not lacks_room(checkpoints, met, unlanded.size):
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


def made_room(checkpoints: Checkpoints, step: int) -> None:
    """Room made for a local save of `step`: the one before it landed and settled, every local step deleted
    but the newest before `step` that the pool can read (`readable`), on whichever processes hold it. So as a
    step is written each disk holds one whole step at most beside it, and the pool one it resumes from where
    the run ends before the write commits."""
    landed(checkpoints)
    steps = held(checkpoints)
    kept = readable(checkpoints, {rank: {at: save for at, save in own.items() if at < step}
                                  for rank, own in steps.items()})
    own, local = steps[jax.process_index()], checkpoints._open_local()
    for at in local.all_steps():
        if kept is None or at != kept.step or own.get(at) != kept.save:
            local.delete(at)
