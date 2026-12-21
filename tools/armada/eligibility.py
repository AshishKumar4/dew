"""Post-deselection skip eligibility collector shared by `ci.py task` and `ci.py pytest` (`running.py`).

Records each selected item's CPU vs device-only (`gpu`/`tpu`) classification at collection finish and any
skipped node IDs reported during execution, writing one JSON payload at session finish when
`DEW_SKIP_ELIGIBILITY` is set. Kept outside `invocation.WHOLE_HARNESS` so adding or updating skip
evidence never invalidates existing passing cache keys.
"""

from __future__ import annotations

import json
import os

import pytest

ENV_VAR = "DEW_SKIP_ELIGIBILITY"

_by_file: dict[str, dict[str, list[str]]] = {}
_skipped: set[str] = set()


def _write(*, include_skipped: bool) -> None:
    """Atomically write collected eligibility (and skipped nodes at session end) to `ENV_VAR`."""
    target = os.environ.get(ENV_VAR)
    if not target:
        return
    by_file = {
        name: {kind: sorted(set(nodes)) for kind, nodes in bucket.items()}
        for name, bucket in sorted(_by_file.items())
    }
    cpu_all = sorted({node for bucket in by_file.values() for node in bucket["cpu_eligible"]})
    dev_all = sorted({node for bucket in by_file.values() for node in bucket["device_only"]})
    payload = {
        "by_file": by_file,
        "cpu_eligible": cpu_all,
        "device_only": dev_all,
        "skipped_nodes": sorted(_skipped) if include_skipped else [],
    }
    tmp = f"{target}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    os.replace(tmp, target)


@pytest.hookimpl(trylast=True)
def pytest_collection_finish(session) -> None:
    """Record post-deselection CPU-eligible vs device-only (`gpu`/`tpu`) node IDs grouped by file and
    persist them atomically so even deadline-killed shards retain complete member sets (row 19081)."""
    _by_file.clear()
    _skipped.clear()
    for item in session.items:
        name = item.nodeid.split("::", 1)[0]
        bucket = _by_file.setdefault(name, {"cpu_eligible": [], "device_only": []})
        key = (
            "device_only"
            if (item.get_closest_marker("gpu") or item.get_closest_marker("tpu"))
            else "cpu_eligible"
        )
        bucket[key].append(item.nodeid)
    _write(include_skipped=False)


def pytest_runtest_logreport(report) -> None:
    """Record raw pytest node IDs for skipped tests (unaffected by JUnit class/prefix transforms)."""
    if report.skipped:
        _skipped.add(report.nodeid)


def pytest_sessionfinish(session) -> None:
    """Write the collected eligibility and skipped-node evidence once at session finish."""
    _write(include_skipped=True)
