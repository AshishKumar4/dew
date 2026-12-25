"""The GPU tier's contract between a lane's prepare and its run, its one owner: the environment a lane runs
its prepare under, and where the prepare files each unit's programs' memory, by which the lane sizes the
unit's worker. Read by tests/model_flows.py, which writes it, and by tools/armada (measures.py, for ci.py's
lane), which loads this file by its path as it loads check1_wire: it imports nothing of Dew's."""

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

PREPARE = "DEW_TIER_PREPARE"
"""Set to 1, a flow prepares rather than runs: on the node's CPU, before its GPU run."""
GPU_TIER = "DEW_GPU_TIER"
"""Set to 1 by what runs a GPU tier (dew-ops' tier jobs, composite.py's `marked_tier`; the kernel lab's
verifier), never by a job that names its own tests: a lane's processes
inherit it and run their files' gpu-marked tests alone (tests/conftest.py). A submitted pytest job runs what
it names."""
TRUTHS = "DEW_TIER_TRUTHS"
"""The directory a part's prepare writes its flows' programs and their truths to, which its run reads."""
UNPREPARED = "unprepared.json"
"""A test's record, in its store's directory of the test (`<TRUTHS>/sites/<digest>/`), that it ran
unprepared (truths_ahead.py's `unprepared`): `{"test", "where", "error", "reasons"}`, its first reason's
where and why and every reason it gave, each once (a site, an arm, a cell: their count shows a tier
drifting from its prepares), the GPU tier's list of unprepared tests read from these alone (a ledger row
each, the tier's)."""
DEFERRED = "deferred.json"
"""A test's record, in its store's directory of the test, of a GPU flow's cell its prepare deferred to its
run (tests/gpu_flow.py's `_deferred`), as `UNPREPARED`'s, which its run serves from the store and names
unprepared; a cell that declares it compiles at its run (`Cell.at_run`) is recorded neither."""
TOPOLOGY = "DEW_NODE_TOPOLOGY"
"""The node's GPUs' serialized topology, which a GPU node's session hands a prepare: the GPU a flow's programs
are compiled for."""
UNIT = "DEW_TIER_UNIT"
"""The name the lane runs a prepare's unit under (a file, `<file>#G/N` for a group, or a variant's process
of either), set in the prepare's environment: the unit's flows' needs are filed under it (`needs_file`)."""


def preparing(environ: Mapping[str, str] = os.environ) -> bool:
    """Whether a process of `environ` (this one's by default) is a GPU tier part's prepare (`PREPARE`): on
    the node's CPU, before its run."""
    return environ.get(PREPARE) == "1"


def needs_file(store: Path, unit: str) -> Path:
    """Where under the tier's `store` (`TRUTHS`) `unit`'s programs' memory is filed, in bytes: `{"unit":
    unit, "programs": [{"resident", "beside", "temporaries"}, ...]}`, each flow its prepare runs adding its
    own."""
    return store / "needs" / f"{hashlib.sha256(unit.encode()).hexdigest()[:16]}.json"


def unit_needs(programs: list[dict[str, int | str]]) -> None:
    """`programs` (each a program's admission, `truths_ahead.admitted_needs`) added to the needs of the
    tier's unit this prepare runs (`UNIT`), its file under the tier's store (`needs_file`), from which its
    lane sizes the unit's worker: the one publisher of a prepare's needs, a flow's and a test's check-1
    sites' alike; none outside the tier's prepare, which names no unit."""
    unit = os.environ.get(UNIT)
    if unit is None or not programs:
        return
    path = needs_file(Path(os.environ[TRUTHS]), unit)
    path.parent.mkdir(parents=True, exist_ok=True)
    held = json.loads(path.read_text())["programs"] if path.exists() else []
    path.write_text(json.dumps({"unit": unit, "programs": [*held, *programs]}))
