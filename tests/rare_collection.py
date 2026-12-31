"""Python's garbage collected rarely in a test's process and in the workers it starts, each importing this
before JAX (tests/conftest.py, tests/fork_server.py, `process_support.Primed`): the youngest generation once
100,000 allocations, not the interpreter's 700. Imports and traces allocate millions of short-lived objects,
and the full collections they led to walked every module's long-lived ones again each time, 6 to 19 percent
of a test's CPU. What each imports is frozen past them (`freeze_imports`)."""

import gc

INTERPRETERS = gc.get_threshold()
"""The thresholds the interpreter starts with (`conftest.interpreters_collector`)."""
gc.set_threshold(100_000, 20, 100)


def freeze_imports() -> None:
    """Collect once and freeze what the process holds, which lives as long as it does: no later collection
    walks it, nor, in a process forked from this one, copies the pages it lies in."""
    gc.collect()
    gc.freeze()
