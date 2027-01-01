"""Doubles of a filesystem that fills up under a run's checkpoints (`dew.checkpoints._room`): a quota whose
room counts the run's real step directories, and a checkpointer whose saves a full filesystem refuses before
they write, the save's failure an `OSError` of no space or a store's error that names no errno."""

from __future__ import annotations

import contextlib
import errno
import json
from collections.abc import Callable, Iterator
from pathlib import Path

import orbax.checkpoint as ocp
from etils import epath

from dew.checkpoints import Checkpoints
from dew.checkpoints._room import MARGIN, Room


class TransportError(Exception):
    """A bucket's transport failing past its retries, which no backend raises as an `OSError`."""


def uncommitted(path: Path) -> Path:
    """Where Orbax writes `path`, a step or a frozen collection, until it commits: a temporary name beside it,
    or on a store that renames nothing its own."""
    with ocp.Checkpointer(ocp.PyTreeCheckpointHandler()) as checkpointer:
        return Path(checkpointer.get_temporary_path(epath.Path(path)).get())


def steps_in(directory: str) -> int:
    """The committed step directories in `directory`, read from the directory itself."""
    root = Path(directory)
    return sum(entry.name.isdigit() for entry in root.iterdir()) if root.exists() else 0


class Quota(Room):
    """A filesystem of `limit` bytes on which each of the run's committed steps takes the bytes of the state
    its saves write (`unit`, `Quoted` sets it), as stored: `encoded` of them, a compressed write's share, and
    nothing else takes any. A save of `size` bytes is refused below what it stores beside `MARGIN` free."""

    def __init__(self, limit: int, encoded: float = 1.0):
        self.limit, self.unit, self.encoded = limit, 0, encoded

    @property
    def stored(self) -> int:
        """The bytes a committed step takes, as stored."""
        return int(self.unit * self.encoded)

    def held(self, directory: str) -> tuple[int, int, int]:
        return max(self.limit - self.stored * steps_in(directory), 0), 1 << 20, 1 << 20

    def refuses(self, directory: str, size: int) -> bool:
        self.unit = size
        return self.held(directory)[0] < self.stored + MARGIN


class Stated(Room):
    """A filesystem stating `free` bytes free, whatever is written to it: one a quota fills unseen."""

    def __init__(self, free: int):
        self.free = free

    def held(self, directory: str) -> tuple[int, int, int]:
        return self.free, 1 << 20, 1 << 20


def scheduled(refusals: dict[int, int]) -> Callable[[int, int], bool]:
    """Refuses each step's saves `refusals[step]` times, then takes them: alike on every process."""
    def refuses(step: int, size: int) -> bool:
        left = refusals.get(step, 0)
        refusals[step] = max(left - 1, 0)
        return left > 0
    return refuses


def nospace(step: int) -> BaseException:
    return OSError(errno.ENOSPC, f"No space left on device writing step {step}")


def quota(step: int) -> BaseException:
    return OSError(errno.EDQUOT, f"Disk quota exceeded writing step {step}")


def wrapped(step: int) -> BaseException:
    """A store's write failure as TensorStore raises one through Orbax: no errno, no cause."""
    return ValueError(f"tensorstore: Error writing local file for step {step}: write failed")


class Roomed(Checkpoints):
    """Checkpoints reading their directories' room from `room`, a double of a filesystem's, where one is given
    (`Checkpoints._room`)."""

    def __init__(self, directory: str, *, room: Room | None = None, **options):
        super().__init__(directory, **options)
        if room is not None:
            self._room = room


class Landing(Roomed):
    """Checkpoints whose persistent saves of the steps in `failing` write nothing and fail as they land, once
    each, for room or with `failure(step)`: the failure Orbax raises from the wait that meets an asynchronous
    write its storage failed."""

    def __init__(self, directory: str, failing: set[int], *,
                 failure: Callable[[int], BaseException] = nospace, **options):
        super().__init__(directory, **options)
        self.failing, self.failure, self._landing, self._waiting = set(failing), failure, None, None

    def _submit(self, persistent, step, payloads, scores, custom, held_apart):
        if step in self.failing:
            self.failing.discard(step)
            self._landing = self.failure(step)
            return
        super()._submit(persistent, step, payloads, scores, custom, held_apart)

    def _open(self):
        manager = super()._open()
        if manager is not self._waiting:
            waited = manager.wait_until_finished

            def wait_until_finished() -> None:
                waited()
                failed, self._landing = self._landing, None
                if failed is not None:
                    raise failed

            manager.wait_until_finished, self._waiting = wait_until_finished, manager
        return manager


class LocalFull(Roomed):
    """Checkpoints whose local copy of step `full` fails as it lands, once: the write its manager began ends
    with no step committed and its wait raises `failure(step)`, no space by default. `held_beside` holds, for
    each local step, the committed steps on the disk as it was written."""

    def __init__(self, directory: str, full: int, failure: Callable[[int], BaseException] = nospace,
                 **options):
        super().__init__(directory, **options)
        self.full, self.failure, self._patched, self.held_beside = full, failure, None, {}

    def _open_local(self):
        manager = super()._open_local()
        if manager is not self._patched:
            save, waited, filled = manager.save, manager.wait_until_finished, []

            def written(step, *args, **kwargs):
                self.held_beside[step] = sorted(manager.all_steps())
                if step == self.full:
                    self.full = -1
                    filled.append(step)
                    return True
                return save(step, *args, **kwargs)

            def wait_until_finished() -> None:
                waited()
                if filled:
                    raise self.failure(filled.pop())

            manager.save, manager.wait_until_finished, self._patched = written, wait_until_finished, manager
        return manager


class Quoted(Roomed):
    """Checkpoints whose saves a full filesystem refuses (`refuses(step, size)`, `size` the bytes the save
    still writes, `Checkpoints._writing`) where it would refuse a write, at the save's storage boundary
    (`Checkpoints._storage`): the step's arrays as they are handed to Orbax (`at="payload"`, `_submit`), past
    the frozen collections it stores anew, or the first frozen collection it stores anew (`at="frozen"`,
    `_store`), part of it written where Orbax writes it until it commits (`uncommitted`). Each refusal raises
    `failure(step)` and keeps its step in `refused`, in order."""

    def __init__(self, directory: str, refuses: Callable[[int, int], bool],
                 failure: Callable[[int], BaseException], *, at: str = "payload", **options):
        super().__init__(directory, **options)
        self.refuses, self.failure, self.at = refuses, failure, at
        self.refused: list[int] = []
        self._saving = 0

    def save(self, step, state, *args, **kwargs):
        self._saving = step
        super().save(step, state, *args, **kwargs)

    def _store(self, path, value, held_apart):
        if self.at == "frozen" and self.refuses(self._saving, self._writing):
            partial = uncommitted(path)
            partial.mkdir(parents=True, exist_ok=True)
            (partial / "d").write_bytes(b"cut short")
            self.refused.append(self._saving)
            raise self.failure(self._saving)
        super()._store(path, value, held_apart)

    def _submit(self, persistent, step, payloads, scores, custom, held_apart):
        if self.at == "payload" and self.refuses(self._saving, self._writing):
            self.refused.append(self._saving)
            raise self.failure(self._saving)
        super()._submit(persistent, step, payloads, scores, custom, held_apart)


class Unreachable(Quoted):
    """`Quoted` checkpoints whose store, let go by a save its storage refused, does not open the first time
    it is opened again: a storage still down past the skip, failing as `reopening` says, else as the save
    did. Each step whose refusal it failed past is kept in `unopened`."""

    def __init__(self, directory: str, refuses: Callable[[int, int], bool],
                 failure: Callable[[int], BaseException], *,
                 reopening: Callable[[int], BaseException] | None = None, **options):
        super().__init__(directory, refuses, failure, **options)
        self.unopened: list[int] = []
        self.reopening = failure if reopening is None else reopening

    def _opened(self):
        if self.refused and self.unopened[-1:] != self.refused[-1:]:
            self.unopened.append(self.refused[-1])
            raise self.reopening(self.refused[-1])
        return super()._opened()


@contextlib.contextmanager
def local_commits(root: str, meets: dict[int, Callable[[], None]]) -> Iterator[None]:
    """A process's local save under `root` of each step in `meets` calls what it names there with its arrays
    written and its commit not: a disk that has no room left for the step raises, a kill ends the process."""
    finalize = ocp.PyTreeCheckpointHandler.finalize

    def met(self: ocp.PyTreeCheckpointHandler, directory: epath.Path) -> None:
        for step, meet in meets.items():
            if str(directory).startswith(f"{root}/{step}."):
                meet()
        finalize(self, directory)

    ocp.PyTreeCheckpointHandler.finalize = met
    try:
        yield
    finally:
        ocp.PyTreeCheckpointHandler.finalize = finalize


def relabelled(step: Path, *, save: str, later: int = 0) -> None:
    """The local step at `step` as another save's, `save` its id, `later` places past its own among the
    pool's local saves."""
    header = step / "_CHECKPOINT_METADATA"
    written = json.loads(header.read_text())
    custom = written["custom_metadata"]
    custom.update(save=save, order=custom.get("order", 0) + later)
    header.write_text(json.dumps(written))
