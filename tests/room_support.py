"""Doubles of a filesystem that fills up under a run's checkpoints (`dew.checkpoints._room`): a quota whose
room counts the run's real step directories, and a checkpointer whose saves a full filesystem refuses before
they write, the save's failure an `OSError` of no space or a store's error that names no errno."""

from __future__ import annotations

import errno
from collections.abc import Callable
from pathlib import Path

from dew.checkpoints import Checkpoints
from dew.checkpoints._room import MARGIN, Room, need


def steps_in(directory: str) -> int:
    """The committed step directories in `directory`, read from the directory itself."""
    root = Path(directory)
    return sum(entry.name.isdigit() for entry in root.iterdir()) if root.exists() else 0


class Quota(Room):
    """A filesystem of `limit` bytes on which each of the run's committed steps takes `unit` bytes (the bytes
    of the state its saves write, `Quoted` sets it) and nothing else takes any: a save of `size` bytes is
    refused below `size` beside `MARGIN` free, as Dew's estimate of a save's room reads it."""

    def __init__(self, limit: int):
        self.limit, self.unit = limit, 0

    def held(self, directory: str) -> tuple[int, int, int]:
        return max(self.limit - self.unit * steps_in(directory), 0), 1 << 20, 1 << 20

    def refuses(self, directory: str, size: int) -> bool:
        self.unit = size
        return self.held(directory)[0] < size + MARGIN


def nospace(step: int) -> BaseException:
    return OSError(errno.ENOSPC, f"No space left on device writing step {step}")


def wrapped(step: int) -> BaseException:
    """A store's write failure as TensorStore raises one through Orbax: no errno, no cause."""
    return ValueError(f"tensorstore: Error writing local file for step {step}: write failed")


class Quoted(Checkpoints):
    """Checkpoints whose saves a full filesystem refuses before they write (`refuses(step, size)`), each
    refusal `failure(step)` raised and its step kept in `refused`, in order."""

    def __init__(self, directory: str, refuses: Callable[[int, int], bool],
                 failure: Callable[[int], BaseException], **options):
        super().__init__(directory, **options)
        self.refuses, self.failure = refuses, failure
        self.refused: list[int] = []

    def save(self, step, state, *args, **kwargs):
        if self.refuses(step, need(state)):
            self.refused.append(step)
            raise self.failure(step)
        super().save(step, state, *args, **kwargs)
