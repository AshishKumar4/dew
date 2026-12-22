"""Python's garbage collected rarely in a test's process, which tests/conftest.py imports before JAX: the
youngest generation once 100,000 allocations, not the interpreter's 700. Imports and traces allocate
millions of short-lived objects, and the full collections they led to walked every module's long-lived ones
again each time, 6 to 19 percent of a test's CPU. What the run imports is frozen past them once collected
(`conftest.pytest_runtestloop`)."""

import gc

INTERPRETERS = gc.get_threshold()
"""The thresholds the interpreter starts with (`conftest.interpreters_collector`)."""
gc.set_threshold(100_000, 20, 100)
