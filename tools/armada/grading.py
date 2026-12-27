"""How a test file's row is graded in its task (tools/armada/ci.py's `tested`): from pytest's JUnit report and
collection, its exit, and the task's deadline, what makes the row red and what turned it red (`graded`,
`red_as`), each case by its node id (`node_of`) and its file (`file_of`). Loaded by ci.py by its path."""

import json
import traceback
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence

STALE = "stale"
"""The kind of a row with no verdict of its tests: one its plan kept on a green record its task did not find
and did not run (ci.py's `stale_row`), one its task's deadline ran out before pytest reported any test of, and
one whose pytest never began (`graded`). Not passed (armada reads its exit 1 so), the queue runs it again as a
row of its own before it grades any red (land.sh), never a red of its tests and never a flaky row of its
owner's."""
INTERRUPTED = "the task ran past its deadline"
"""How a row says its task was interrupted: tests after the point it reached did not run."""


def node_of(case: ET.Element) -> str:
    """A JUnit case's pytest node id, as tests/test_durations.json keys it."""
    parts = (case.get("classname") or "").split(".")
    module = next((index for index, part in enumerate(parts) if part.startswith("test_")), len(parts) - 1)
    return "/".join(parts[:module + 1]) + ".py::" + "::".join([*parts[module + 1:], case.get("name") or ""])


def file_of(case: ET.Element) -> str:
    """The test file a JUnit case is from: its class path, or a collection error's own name."""
    parts = (case.get("classname") or case.get("name") or "").split(".")
    module = next((index for index, part in enumerate(parts) if part.startswith("test_")), len(parts) - 1)
    return "/".join(parts[:module + 1]) + ".py"


def owning(name: str) -> str:
    """The test file a row's name is of: the file itself, or a test node's (`file::test`) file."""
    return name.partition("::")[0]


def holds(name: str, node: str) -> bool:
    """Whether test node id `node` is of what a run named `name`: its file, or a test node in it
    (`file::test`, a class's `file::Class`), each of its parametrized cases among them."""
    if "::" not in name:
        return owning(node) == name
    return node == name or node.startswith((f"{name}[", f"{name}::"))


def of(case: ET.Element, name: str) -> bool:
    """Whether JUnit `case` is of what a run named `name` (`holds`): a case with no class path, a file that
    did not collect, is of every name its file holds (2026-11-17: a tier given node ids read every one of
    them as never run, its cases matched against their file's name)."""
    if "::" not in name or not case.get("classname"):
        return file_of(case) == owning(name)
    return holds(name, node_of(case))


def import_skip(call) -> str | None:
    """A skip raised by pytest's import helper, including one with a caller-supplied reason."""
    if call.excinfo is None:
        return None
    import pytest
    error = call.excinfo.value
    if (isinstance(error, pytest.skip.Exception)
            and any(frame.f_code is pytest.importorskip.__code__
                    for frame, _ in traceback.walk_tb(error.__traceback__))):
        return f"{call.when}: {error}"
    return None


def red_as(kind: str, nodes: list[str]) -> dict:
    """What turned a red row red, for grading it again (`land.sh`, `suspect.sh`): `kind` "nodes", its
    `failed` tests alone, by node id; "collect", its file's collection; "deadline", its task's; or
    "whole", its file otherwise (a test that did not collect, a missing import, pytest's own exit); or
    `STALE`, a kept row its task did not run (ci.py's `stale_row`)."""
    return {"kind": kind, "failed": nodes}


def import_causes(skips: Iterable[tuple[str, str]]) -> list[dict]:
    """The precise collector or test responsible for each dependency skip."""
    return [{"node": node, "kind": "import", "message": reason} for node, reason in skips]


def clean_exit(code: int | None, *, selected: bool) -> bool:
    """Pytest's no-tests status is valid only for an empty selection. A late exit
    hook can return the same status after a successful collection or test run."""
    return code == 0 or (code == 5 and not selected)


def exit_red(code: int | None, cases: list[ET.Element], own: list[ET.Element], deselected: bool,
             name: str, reached: str | None = None) -> list[str]:
    """Why pytest's exit `code` reddens file `name`'s row, whose own cases are `own` among the process's
    `cases`, and every one of whose tests the selection set aside where `deselected`. pytest exits 1 for
    failed tests and 5 for none collected; any other exit (a crash, a signal, an internal error) leaves even
    a written report untrustworthy, so every row it holds is red, as does an exit 1 no failed case explains
    (a late hook's os._exit): its tests ran in a process that failed. A file whose every test the selection
    set aside has no report however pytest exits, another file's failure among the task's included."""
    if code is None:
        return ["pytest has not exited after the bounded stop"]
    # A module skipped during collection has a JUnit entry but no test class path.
    if clean_exit(code, selected=any(case.get("classname") for case in cases)):
        return []
    if code == 1 and cases:
        if not any(case.find(kind) is not None for case in cases for kind in ("failure", "error")):
            return ["the process ended 1 after its tests passed"]
        if own or deselected:
            return []
    ended = f"pytest was killed by signal {-code}" if code < 0 else f"pytest exited {code}"
    return [ended + ("" if own else f" with no report of {name}")
            + (f", the last file a test of began in {reached}" if reached and not own else "")]


def graded(name: str, own: list[ET.Element], cases: list[ET.Element], counted: Mapping[str, int],
           reported: bool, returncode: int | None, expired: float | None, running: str | None,
           started: bool = True, reached: str | None = None, first_selected: Sequence[str] | None = None,
           import_skips: Sequence[tuple[str, str]] = ()
           ) -> tuple[list[str], list[tuple[ET.Element, str, ET.Element]], dict]:
    """Test file `name`'s grade in its task (ci.py's `tested`): what makes its row red, its failed cases, and
    what turned it red (`red_as`). `own` contains the file's cases across all processes. Only the last
    process's `cases` can explain its exit. After a recycle, `first_selected` names the required tests.
    `counted` is the last collection,
    `reported` whether pytest wrote its report, `returncode` pytest's exit; `expired` the task's deadline
    where it ran out of time, `running` the file its time was spent in (its executed log's last visit).
    `started` whether pytest began (executed.py wrote its pid as pytest loaded it): a task whose pytest never
    began failed in its runner (its environment, its launch, an install before pytest), with no verdict of any
    test, so its row is said stale and run again (`STALE`), never a red of its tests, as is one whose task's
    time ran out in another file's test before every test its collection selected reported; one that began
    and ended with no report is a red of its file whole, the file it `reached` last and its exit, a signal's
    named, kept for whoever it routes to (a write the runner could not make filed 43 GPU
    tier parts' files as reds)."""
    failed = [(case, node.tag, node) for case in own for node in case if node.tag in ("failure", "error")]
    red = [f"{kind.upper()} {case.get('classname')}::{case.get('name')}: {node.get('message')}"
           for case, kind, node in failed]
    skipped = import_causes(import_skips)
    deselected = bool(counted) and counted["collected"] == counted["deselected"]
    # The executed log's visits name files: a test node's row is spent where its file's test was running.
    spent = expired is not None and (owning(name) == running or running is None)
    unreached = expired is not None and not spent and not own and not deselected
    # A file whose tests interleave with another's (A[0], B[0], A[1]) has cases however the deadline fell;
    # where it fell in another file's test, its own count of reported tests must reach the tests its
    # collection selected (the selection's set-aside ones among the deselected), or it ran in part
    # (row 12179).
    observed = {node_of(case) for case in own if case.get("classname")}
    reported_tests = len(observed)
    selected = counted["collected"] - counted["deselected"] if counted else None
    missing = []
    if first_selected is not None:
        chosen = {node for node in first_selected if holds(name, node)}
        selected = len(chosen)
        missing = sorted(chosen - observed) if first_selected else ["unreadable initial selection"]
    # A file whose cases say it is red whole already (a failed case, a skip on a missing import) keeps it.
    partial = (expired is not None and not spent and bool(own) and not failed and not skipped
               and (selected is None or reported_tests < selected))
    unstarted = (expired is None and not started and not reported and returncode != 0
                 and not (failed or skipped))
    exited = [] if (expired is not None and not spent) or unstarted else \
        exit_red(returncode, cases, own, deselected, name, reached)
    unaccounted = ([] if exited or unreached or unstarted or (reported and (own or deselected))
                   else [f"no evidence {name} ran: " + ("pytest wrote no report" if not reported
                                                        else "pytest reported none of its tests, and its "
                                                             "collection shows them not all deselected")])
    red += [f"{item['node']}: {item['message']}" for item in skipped] + exited + unaccounted
    if missing:
        red.append("unreported tests after recycling: " + ", ".join(missing))
    if spent:
        red.append(f"{INTERRUPTED} of {expired:.0f} s and was interrupted")
    if unreached:
        red.append(f"not graded: its task's {expired:.0f} s were spent in {running}, before pytest reported "
                   "any test of it; it runs again")
    if partial:
        red.append(f"not graded: its task's {expired:.0f} s were spent in {running}, after pytest reported "
                   f"{reported_tests} of its {selected if selected is not None else 'uncounted'} selected "
                   "tests; it runs again")
    if unstarted:
        red.append(f"not graded: pytest never began (its runner exited {returncode} before pytest loaded its "
                   "plugins: the environment, the launch or an install before it); it runs again")
    # A failed case with no class path is a file that did not collect, no test of it.
    causes = [{"node": node_of(case), "kind": kind, "message": node.get("message") or ""}
              for case, kind, node in failed if case.get("classname")] + skipped
    nodes = sorted({item["node"] for item in causes})
    whole = missing or exited or unaccounted or not nodes or any(not case.get("classname")
                                                                 for case, _, _ in failed)
    cause = ({} if not red else red_as(STALE, []) if unreached or unstarted or partial
             else red_as("deadline", []) if spent
             else red_as("whole", []) if whole else red_as("group" if skipped else "nodes", nodes))
    if nodes:
        # A failing call and a fixture error can be two JUnit cases with the same node id.
        cause["failure_causes"] = causes
        if not cause["failed"]:
            cause["failed_cases"] = nodes
    return red, failed, cause


def flow_cells(cases) -> dict[str, dict]:
    """A GPU flow's counts by its cases (each case's JUnit property `cells`, tests/conftest.py from
    tests/gpu_flow.py: passed, failed, skipped and the device), as every row a task runs carries them, an
    empty object where its file runs no flow: the train's native gate reads a flow none of whose cells ran as
    unqualified, and a reused row keeps its counts (ledger 2643)."""
    return {node_of(case): json.loads(item.get("value") or "null") for case in cases
            for item in case.iter("property") if item.get("name") == "cells"}


def ynn_switched(cases) -> list[dict]:
    """The accuracy gate's sites a file's cases moved onto YNNPACK's fusions (each case's JUnit property
    `ynn_switched`, tests/conftest.py), green cases included: each its test node, label and XLA:CPU's
    refusal, as every row a task runs carries them for the train report to count, an empty list where
    nothing moved, so a row without the field is one recorded before it, uncounted."""
    return [{"node": node_of(case), **site} for case in cases
            for item in case.iter("property") if item.get("name") == "ynn_switched"
            for site in json.loads(item.get("value") or "[]")]


def cold(properties) -> bool:
    """Whether a case's own run missed a shared store, by its (name, value) properties (tests/conftest.py):
    native compiles the cache lacked (`compiled`), stored derivations derived afresh (`derived`)."""
    return any(name in ("compiled", "derived") and int(value or 0) > 0 for name, value in properties)


def compiled_cold(cases: list) -> list[str]:
    """Cases whose own run missed a shared store (`cold`), by their JUnit properties."""
    return sorted(node_of(case) for case in cases
                  if cold((item.get("name"), item.get("value")) for item in case.iter("property")))
