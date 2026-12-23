"""Positions a main saves, which every later Dew of its plan version resumes (tests/fixtures/positions): run
at the sha that saves them, from the repository's root, with this Dew's `tests/saved_positions_support.py`
and `tests/saved_steps.py` beside it, whose code the positions hold:

    python tools/positions_saved_by_main.py <directory> [name ...]

writes the position of each read named (all, where none is) after its steps into the directory."""

import contextlib
import itertools
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, "tests")

from dew.data.dataset import DataPartition, Loader


def reads() -> dict[str, tuple[Callable[[], Loader], int]]:
    """Each read whose position a test resumes, and the steps it reads before it is saved."""
    from saved_positions_support import SAVED
    from test_decision_packing import packed_read
    from test_step_phases import READ, compile, reused_unnamed_phases

    return {**SAVED, "decision_packed": (packed_read, 1), "reused_unnamed_phases": (
        lambda: compile(reused_unnamed_phases(appended=False), read="streamed", loading=READ), 3)}


def position(loader: Callable[[], Loader], steps: int) -> bytes:
    with contextlib.closing(loader().train(DataPartition())) as stream:
        list(itertools.islice(stream, steps))
        return stream.get_state()


if __name__ == "__main__":
    out, *names = sys.argv[1:]
    Path(out).mkdir(parents=True, exist_ok=True)
    held = reads()
    for name in names or held:
        (Path(out) / f"{name}.position").write_bytes(position(*held[name]))
