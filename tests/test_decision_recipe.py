"""A decision run end to end on Laya's toy checkpoint: a CSV in, a calibrated run out."""

import dataclasses
import json
from pathlib import Path

import pytest

from dew.config import RunConfig
from dew.data import Loading, Memory
from dew.decision import decisions, mixture
from dew.decision.config import DecisionRunConfig

pytestmark = pytest.mark.mesh


QWEN = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"
TICKETS = Memory([{"text": text, "label": label} for text, label in
                  [("charged twice", "billing"), ("site down", "technical"), ("pro price", "sales")] * 4]
                 ).pipe(decisions, question="team").read("memory").batch(8).loading(Loading(workers=0))


TEAM = {"type": "choice", "instructions": "Which team?", "criteria": ["billing", "technical"]}


def ticket(state: str, **gold) -> dict:
    """A row asking which team takes `state`, with its `answers` or `targets` for that question."""
    stated = {kind: {"team": value} for kind, value in gold.items()}
    return {"state": state, "questions": {"team": TEAM}, **stated}


def mixture_directory(root: Path, rows: int = 40) -> Path:
    """A mixture directory under `root` of two corpora of `rows` decision rows each, at equal weights."""
    directory = root / "mixture"
    directory.mkdir()
    files = {}
    for name in ("billing", "legacy"):
        (directory / f"{name}.jsonl").write_text("".join(
            json.dumps(ticket(f"{name} {index}", answers="billing")) + "\n" for index in range(rows)))
        files[name] = {"train": {"sha256": "unread"}}
    (directory / "mixture.json").write_text(json.dumps({"weights": {"billing": 1.0, "legacy": 1.0},
                                                        "slots": {"questions": 1, "options": 2},
                                                        "files": files}))
    return directory


def mixed_run(tmp_path: Path, root: Path, order: str) -> RunConfig:
    """A decision run over the mixture directory `root`, its corpora read in `order`, its validation
    none."""
    from run_kinds import decision

    train, _ = mixture(str(root), order=order)
    return dataclasses.replace(decision(tmp_path, drawn=False), validation=None,
                               data=train.read("memory").batch(8).loading(Loading(workers=0)))


@pytest.mark.mesh(devices=8)
def test_a_decision_run_over_a_mixture_resumes_from_its_record_and_its_changed_command_names_it(tmp_path):
    """Exact resume preserves the record after a changed command. Only a rebuildable chain offers it."""
    from run_kinds import trained

    from dew.data.plan import REBUILD, RECORD, PlanOrderChanged

    root = mixture_directory(tmp_path)
    original, changed = (mixed_run(tmp_path, root, order) for order in ("schedule", "seeded"))
    directory = tmp_path / "runs" / "mixed"
    saved = directory / "run.json"
    def train(run, steps, **options):
        return trained(run, tmp_path, "mixed", trainer={"name": "mixed", "steps": steps,
                                                       "checkpoint_final": True, **options})

    train(original, 1)
    train(RunConfig.load(str(directory)), 2, resume="require", data_resume="exact")
    record = saved.read_bytes()
    for reproducible in (True, False):
        if not reproducible:
            unrebuilt = json.loads(record)
            unrebuilt["fields"]["validation"] = {"unrecorded": "built in Python"}
            saved.write_text(json.dumps(unrebuilt))
        before, written = saved.read_bytes(), saved.stat()
        with pytest.raises(PlanOrderChanged) as refused:
            train(changed, 3, resume="require", data_resume="exact")
        assert (RECORD in refused.value.routes) == reproducible
        if reproducible:
            assert tuple(refused.value.routes) == (RECORD, DecisionRunConfig.UNSEEDED, REBUILD)
        assert saved.read_bytes() == before and saved.stat().st_ino == written.st_ino
        assert saved.stat().st_mtime_ns == written.st_mtime_ns
    saved.write_bytes(record)
    train(RunConfig.load(str(directory)), 3, resume="require", data_resume="exact")
    assert (directory / "3").is_dir()
