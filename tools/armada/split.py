"""The pytest plugin that keeps one group of a split test file (tools/armada/ci.py).

    python -m pytest -p split --ci-group=G/N tests/test_heavy.py

with tools/armada on the path, as `ci.py task --split=G/N` runs it. Every
container collects the same tests and cuts them as the plan cut the file's
recorded ones (`session.planned`: `session.cut`, in node-id order, each
weighing its time in tests/test_durations.json, those marked with one shared
setup one weight, `session.SHARED_SETUP`, into N runs of consecutive
tests whose heaviest is as light as N runs can be; a recorded test the file no
longer defines is no part of it, `session.standing`), each recorded test kept in its planned group and a test
the record lacks spread across them (`session.kept`). This keeps the Gth group
and deselects the rest, after CI's own selection (`invocation.SELECTION`), and writes each file
the record does not wholly name to DEW_UNRECORDED, whose group's row is kept
with no key (ci.py's `record`). A GPU tier's groups weigh the seconds its GPUs
took instead (`session.cut_record`), and a dry prepare's are its tests cut by
count (`invocation.SPLIT_EVENLY`, prepares.py's `prepared_cut`), each keyed by the
tests that cut gives them as any group is by its record's.
"""

import json
import os
from pathlib import Path

import grading
import invocation
import prepares
import pytest
import session


def pytest_addoption(parser):
    parser.addoption("--ci-group", help="G/N: run the Gth of N runs of the collected tests")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    group = config.getoption("ci_group")
    if group is None:
        return
    if group.startswith("p") and os.environ.get(invocation.SPLIT_EVENLY) == "1":
        # The saved collection is this process variant, not all tests in the source file.
        users = os.environ.get("DEW_TEST_USERS_ARITHMETIC") == "1"
        applicable = [item.nodeid for item in items if item.get_closest_marker("gpu")
                      and bool(item.get_closest_marker("users_process")) == users]
        selected = set(prepares.members_of(group, applicable))
        config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in selected])
        items[:] = [item for item in items if item.nodeid in selected]
        return
    index, count = (int(part) for part in group.split("/"))
    recorded = session.costs(session.cut_record())
    nodes = sorted(item.nodeid for item in items)
    known = [recorded[node] for node in nodes if node in recorded]
    mean = sum(known) / len(known) if known else 1.0
    # The plan's groups of each file's recorded tests (`cut`, ci.py's `members`), which this task keeps.
    kept_nodes: set[str] = set()
    discrepant: set[str] = set()
    unrecorded_groups: set[str] = set()
    for name in sorted({grading.owning(node) for node in nodes}):
        path = Path(name)
        sites = session.declared_marks(name, path.read_text()) if path.is_file() else {}
        of_file = {node: seconds for node, seconds in sorted(recorded.items())
                   if grading.owning(node) == name}
        record = session.own(session.standing(name, of_file), sites)
        collected = [node for node in nodes if grading.owning(node) == name]
        if os.environ.get(invocation.SPLIT_EVENLY) == "1":
            # A dry prepare's: its collected tests cut by their count, no stored cut nor record's; a file
            # whose collection is not its record's tests is cut otherwise than its key holds it: no key.
            groups = prepares.prepared_cut(collected, count)
            discrepant |= {name} if set(collected) != set(record) else set()
        else:
            planned = session.planned(name, list(record), list(record.values()), count)
            groups = session.kept(collected, planned, mean)
        # Every collected test in exactly one group: each task cuts the file whole and alike, so the groups
        # together run each test once, and a cut that would not is no task's to run.
        if sorted(node for members in groups for node in members) != collected:
            raise pytest.UsageError(f"{name}: its {count} groups do not hold each of its {len(collected)} "
                                    "collected tests once (session.kept)")
        kept_nodes |= set(groups[index - 1])
        # Its group keeps no key where it holds a test the record lacks: the plan, which cuts by the record
        # alone, places that one otherwise. A group of only recorded tests is the plan's group whole
        # (`session.kept`), keyed, whatever another group of its file holds (2026-11-25: one new test kept
        # every group of its file from reuse, 15-20% of a suite's rows).
        unrecorded_groups |= {name} if any(node not in recorded for node in groups[index - 1]) else set()
    if unrecorded := os.environ.get("DEW_UNRECORDED"):
        with open(unrecorded, "w") as out:
            json.dump(sorted(unrecorded_groups | discrepant), out)
    kept = {id(item) for item in items if item.nodeid in kept_nodes}
    config.hook.pytest_deselected(items=[item for item in items if id(item) not in kept])
    items[:] = [item for item in items if id(item) in kept]
