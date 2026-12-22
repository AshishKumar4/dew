"""A task's pytest that ends between two tests once it holds more than its task lets it (`RECYCLE_AT`, bytes
resident), or before or after a test marked `fresh_process`, so its task runs the tests left in a fresh
process (ci.py's `tested`): a process keeps much of what each test compiled (JAX's traces, XLA's and MLIR's
native memory, which neither its caches' release nor a collection frees: a recurrence family held 1-3.6 GB
past its release, scratch pk-rsstrace; eight higher-order algebra compiles 5.3 to 10 GB, row 13063), and
only its end returns it. It writes the test it ended after to `RECYCLED`, which its task reads as its word to
run again. This module imports no pytest: ci.py reads its names."""

import ctypes
import ctypes.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

RECYCLE_AT = "DEW_RECYCLE_AT"
"""What names the resident bytes past which a task's pytest ends after the test running."""
FRESH = "fresh_process"
"""The mark of a test that runs in a process of its own: one that needs more than any process but a fresh
one leaves its container (row 13063: a gradient of a gradient's compile peaks at 9.06 GiB of 10 GiB)."""
RECYCLED = "DEW_RECYCLED"
"""What names the file a pytest that ended so writes the node id of its last test to."""
SELECTED = "DEW_RECYCLE_SELECTED"
"""What names the file a row's first process writes the node ids its session selected to
(`pytest_collection_finish`): every test the row must report, whatever a later process's collection finds
(ci.py's `tested`)."""

_session: dict[str, Any] = {}


def resident() -> int:
    """The bytes this process holds resident (`/proc/self/status`'s VmRSS)."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    return 0


def _malloc_trim():
    """glibc's `malloc_trim`, or None where this process's C library has none."""
    found = ctypes.util.find_library("c")
    return None if found is None else getattr(ctypes.CDLL(found), "malloc_trim", None)


def trimmed() -> int:
    """`resident` after glibc returns its arenas' free pages to the system (`malloc_trim(0)`, where the C
    library has it): what a process keeps past a test is largely freed native memory its allocator still
    holds (row 13063: 5.02 GB resident after the first orders' compiles, 0.93 GB trimmed, JAX's caches'
    release returning none of it)."""
    if "trim" not in _session:
        _session["trim"] = _malloc_trim()
    if _session["trim"] is not None:
        _session["trim"](0)
    return resident()


def pytest_sessionstart(session) -> None:
    _session["it"] = session


def pytest_collection_finish(session) -> None:
    """The first process of a row writes what its session selected (`SELECTED`); a later one, nothing."""
    if (selected := os.environ.get(SELECTED)) and not Path(selected).exists():
        Path(selected).write_text(json.dumps({"selected": [item.nodeid for item in session.items]}))


def pytest_runtest_teardown(item, nextitem) -> None:
    """Whether the session ends after `item` for a test marked `FRESH`: it, or the test pytest runs next
    (`nextitem`, as the tests it runs stand, those an earlier process reported set aside already)."""
    _session["fresh"] = any(each is not None and each.get_closest_marker(FRESH) is not None
                            for each in (item, nextitem))


def pytest_runtest_logfinish(nodeid: str, location) -> None:
    """After a test, end the session where a test is left and this process holds more than `RECYCLE_AT`, the
    test was marked `FRESH`, or the next one is."""
    at, recycled, session = os.environ.get(RECYCLE_AT), os.environ.get(RECYCLED), _session.get("it")
    if not at or not recycled or session is None or not session.items or session.items[-1].nodeid == nodeid:
        return
    fresh = _session.pop("fresh", False)
    # A dry prepare past its time cap starts no test of those left (tests/tier_wire.py's `past_cap`): they skip
    # here at once, where a recycled process's start ran into its task's deadline (main 1b616035ab's
    # test_gpu_models prepare: its one test passed in 782 s of 798, its next process killed with no report).
    wire = sys.modules.get("tier_wire")  # Dew's tests/tier_wire.py, as its conftest imported it.
    if wire is not None and (by := os.environ.get(wire.PREPARE_BY)) and time.monotonic() > float(by):
        return
    # Past the bound only what the allocator cannot return: a process recycled is a row run again by each train.
    if fresh or (resident() > int(at) and trimmed() > int(at)):
        Path(recycled).write_text(nodeid)
        why = ("a test beside it runs in a fresh process" if fresh
               else f"this process holds more than {at} bytes")
        session.shouldstop = f"recycled after {nodeid}: {why}"
