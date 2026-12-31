"""Python's garbage collected rarely in a test's process and in the workers it starts, each importing this
before JAX (tests/conftest.py, tests/fork_server.py, `process_support.Primed`): the youngest generation once
100,000 allocations, not the interpreter's 700. Imports and traces allocate millions of short-lived objects,
and the full collections they led to walked every module's long-lived ones again each time, 6 to 19 percent
of a test's CPU. What each imports is frozen past them (`freeze_imports`), and what it holds as it ends,
once every other exit handler has run, past the interpreter's own last collections, which would walk it whole
to free it a moment before the process does. Nothing is frozen between a session's first fixture and then:
pytest collects as it ends to find the errors of finalizers its fixtures and plugins left, which it would not
find in what was frozen while they still held it (row 21594)."""

import atexit
import gc

INTERPRETERS = gc.get_threshold()
"""The thresholds the interpreter starts with (`conftest.interpreters_collector`)."""
gc.set_threshold(100_000, 20, 100)
# Registered before any other module's, so it runs after them all.
atexit.register(gc.freeze)


def freeze_imports() -> None:
    """Freeze what the process holds, which lives as long as it does: no later collection walks it, nor, in a
    process forked from this one, copies the pages it lies in. Not collected first, which freed 230 of its
    370,000 objects at most, in 0.13 s."""
    gc.freeze()
