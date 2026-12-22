"""A pytest plugin that sets aside the tests a task's earlier pytest process reported, loaded by a run that is
started again in a fresh process past a memory bound (running.py's `ran_in_processes`, recycle.py)."""

import json
import os
from pathlib import Path

SET_ASIDE = "DEW_SET_ASIDE"
"""What names the JSON list of the node ids a later process sets aside: exactly those, never a test whose id
one of them begins, as pytest's --deselect, which matches by prefix, would (test_host_placement's
`..._trains_the_same_model` would set aside its `..._over_a_scaled_window`)."""


def pytest_collection_finish(session) -> None:
    """The items whose node ids SET_ASIDE names taken out of the session, said deselected as pytest says its
    own, which executed.py counts: once collection is finished, so after every selection, split.py's cut of a
    group among them, which cuts its file's every test as each group's container does: set aside before the
    cut, a later process would cut the rest anew, running another group's tests and none of some.
    This module imports no pytest: ci.py, which a planner with none runs, reads SET_ASIDE from it."""
    named = os.environ.get(SET_ASIDE)
    aside = set(json.loads(Path(named).read_text())) if named else set()
    if dropped := [item for item in session.items if item.nodeid in aside]:
        session.items[:] = [item for item in session.items if item.nodeid not in aside]
        session.config.hook.pytest_deselected(items=dropped)
