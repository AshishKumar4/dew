"""Positions a main saves, which every later Dew of its plan version resumes (tests/fixtures/positions): run
at the sha that saves them, from the repository's root, with this Dew's `tests/saved_positions_support.py`
and `tests/saved_steps.py` beside it, whose code the positions hold:

    python tools/positions_saved_by_main.py <directory> [name ...]

writes the position of each read named (all, where none is) after its steps into the directory, and, where it
holds a digest an earlier main of the version spelled otherwise (`dew.data.plan.PUBLISHED_FORMS`), the
position so spelled beside it, `_earlier` after its name."""

import contextlib
import itertools
import sys
from collections.abc import Callable
from pathlib import Path

sys.path.insert(0, "tests")

from dew.data.dataset import Checkpointable, Closeable, DataPartition, Loader
from dew.data.plan import PUBLISHED_FORMS


def reads() -> dict[str, tuple[Callable[[], Loader], int]]:
    """Each read whose position a test resumes, and the steps it reads before it is saved."""
    from saved_positions_support import SAVED
    from test_decision_packing import packed_read, phased_read
    from test_step_phases import READ, compile, reused_unnamed_phases

    return {**SAVED, "decision_packed": (packed_read, 1), "decision_phases": (phased_read, 3),
            "reused_unnamed_phases": (
                lambda: compile(reused_unnamed_phases(appended=False), read="streamed", loading=READ), 3)}


def positions(name: str, loader: Callable[[], Loader], steps: int) -> dict[str, bytes]:
    """The position a read of `loader` saves after `steps`, by its file's name, in each published form."""
    held: dict[str, bytes] = {}
    for form, ending in zip(PUBLISHED_FORMS, ("", "_earlier"), strict=True):
        with form():
            stream = loader().train(DataPartition())
            assert isinstance(stream, Checkpointable) and isinstance(stream, Closeable)
            with contextlib.closing(stream):
                list(itertools.islice(stream, steps))
                state = stream.get_state()
                assert isinstance(state, bytes)
        if state not in held.values():
            held[f"{name}{ending}"] = state
    return held


if __name__ == "__main__":
    out, *names = sys.argv[1:]
    Path(out).mkdir(parents=True, exist_ok=True)
    held = reads()
    for name in names or held:
        for file, state in positions(name, *held[name]).items():
            (Path(out) / f"{file}.position").write_bytes(state)
