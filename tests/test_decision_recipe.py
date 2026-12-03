"""A decision run end to end on Laya's toy checkpoint: a CSV in, a calibrated run out."""

import dataclasses
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from dew.config import RunConfig
from dew.data import Loading, Memory
from dew.decision import Choice, Decide, decisions, mixture
from dew.decision.config import CrossContext, DecisionRunConfig

pytestmark = pytest.mark.mesh

TINY = Path(__file__).parent / "fixtures" / "laya" / "tiny"


QWEN = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"
TICKETS = Memory([{"text": text, "label": label} for text, label in
                  [("charged twice", "billing"), ("site down", "technical"), ("pro price", "sales")] * 4]
                 ).pipe(decisions, question="team").read("memory").batch(8).loading(Loading(workers=0))


@dataclasses.dataclass(frozen=True)
class _NamedSplits(Memory):
    """Memory rows with native named splits, as a Hub or TFDS source has them."""

    splits: Mapping[str, tuple] = dataclasses.field(default_factory=dict)

    def with_split(self, name: str) -> "_NamedSplits":
        return dataclasses.replace(self, values=self.splits[name])


TEAM = {"type": "choice", "instructions": "Which team?", "criteria": ["billing", "technical"]}


def ticket(state: str, **gold) -> dict:
    """A row asking which team takes `state`, with its `answers` or `targets` for that question."""
    stated = {kind: {"team": value} for kind, value in gold.items()}
    return {"state": state, "questions": {"team": TEAM}, **stated}


ROWS = {
    "tickets/0": [ticket("charged twice", answers="billing"), ticket("site down", answers="technical")],
    "tickets/1": [ticket("refund please", targets={"technical": 0.25, "billing": 0.75}),
                  ticket("error 500", answers=1)],
    "tickets.held": [ticket("billed again", answers="billing"), ticket("login broken", answers="technical")],
    "billing": [ticket("invoice wrong", answers="billing"), ticket("double charge", answers=0)],
    "legacy": [ticket("fax broken", answers="technical")],
}
"""A decision mixture's files by their names in its directory, each a JSONL file of these rows: the
`tickets` corpus's two training shards and its held rows, and the `billing` and `legacy` corpora."""


def replacing(root: Path, manifest: dict, name: str, **changes) -> str:
    """A descriptor at `name` beside `root` that replaces its manifest by `manifest` with `changes`,
    naming the canonical manifest `root`'s was made from; its URL."""
    provenance = {"original_manifest_sha": (root / "manifest.sha256").read_text().strip()}
    path = root.parent / name
    path.write_text(json.dumps({"provenance": provenance, **manifest, **changes}))
    return str(path)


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
    """A decision run over a mixture records its chain (row 3874): read back from its run.json
    (`RunConfig.load`), it resumes its checkpoint and trains on (row 3882). Its command run again with the
    mixture's order changed is refused that position by its plan, naming the record route first, as the
    run it resumes recorded its chain (`PlanOrderChanged.routes`, row 3881), where it resumes its data
    exactly (`data_resume="exact"`; relaxed, its default, restarts the data), and the saved schedule's route
    as a decision run reads its mixture, not the data layer's mix (row 3976), before it writes its own
    record: the one it resumes is left byte for byte as it was, and resumes."""
    from run_kinds import trained

    from dew.data.plan import REBUILD, RECORD, SCHEDULE, PlanOrderChanged

    root = mixture_directory(tmp_path)
    trained(mixed_run(tmp_path, root, "schedule"), tmp_path, "mixed",
            trainer={"name": "mixed", "checkpoint_final": True})
    directory = tmp_path / "runs" / "mixed"
    loaded = RunConfig.load(str(directory))
    trained(loaded, tmp_path, "mixed", trainer={"name": "mixed", "steps": 2,
                                                "checkpoint_final": True})
    assert "2" in {path.name for path in directory.iterdir()}
    saved = directory / "run.json"
    record, written = saved.read_bytes(), saved.stat()
    with pytest.raises(PlanOrderChanged) as refused:
        trained(mixed_run(tmp_path, root, "seeded"), tmp_path, "mixed",
                trainer={"name": "mixed", "steps": 3, "data_resume": "exact"})
    routes = refused.value.routes
    assert len(routes) == 3 and (routes[0], routes[-1]) == (RECORD, REBUILD) and SCHEDULE not in routes
    assert routes[1] == DecisionRunConfig.UNSEEDED
    # Refused before it writes its record, it never replaces the one it resumes (a write replaces the
    # file, `write_atomically`), which is as it was, byte for byte, and resumes.
    assert saved.read_bytes() == record
    assert (saved.stat().st_ino, saved.stat().st_mtime_ns) == (written.st_ino, written.st_mtime_ns)
    trained(RunConfig.load(str(directory)), tmp_path, "mixed",
            trainer={"name": "mixed", "steps": 3, "checkpoint_final": True})
    assert "3" in {path.name for path in directory.iterdir()}


@pytest.mark.mesh(devices=8)
def test_a_changed_command_names_no_record_route_where_the_record_would_not_rebuild_its_chains(tmp_path):
    """A decision run whose record would not rebuild its chains, its validation built in Python, is
    refused its changed mixture order, resuming its data exactly, without the record route, which would
    refuse it again (`_read_chain`), where it records its data alone (row 3913)."""
    from run_kinds import trained

    from dew.data.plan import RECORD, PlanOrderChanged

    root = mixture_directory(tmp_path)
    trained(mixed_run(tmp_path, root, "schedule"), tmp_path, "mixed",
            trainer={"name": "mixed", "checkpoint_final": True})
    saved = tmp_path / "runs" / "mixed" / "run.json"
    unrebuilt = json.loads(saved.read_text())
    unrebuilt["fields"]["validation"] = {"unrecorded": "built in Python"}
    saved.write_text(json.dumps(unrebuilt))
    with pytest.raises(PlanOrderChanged) as refused:
        trained(mixed_run(tmp_path, root, "seeded"), tmp_path, "mixed",
                trainer={"name": "mixed", "steps": 2, "data_resume": "exact"})
    assert RECORD not in refused.value.routes


class Started(DecisionRunConfig):
    """A decision run that hands back the objective it would train, rather than training it."""

    def train(self, objective, dataset, **settings):
        return objective


class Fitted(DecisionRunConfig):
    """A decision run that hands back the objective it would train and the data it would train on."""

    def train(self, objective, dataset, **settings):
        return objective, dataset


def answered(run: Path) -> Decide:
    """The task `run` saved, loaded as its users load it, having answered one request over options it
    states (`run_kinds.requested`) with one of them."""
    from run_kinds import requested

    task = Decide.from_run(str(run))
    [answer] = requested(task)
    assert answer["team"].choice in ("billing", "technical", "sales")
    return task


def context_run() -> DecisionRunConfig:
    """A run of a fresh head over Qwen3.5's tiny text decoder with a context layer, its tickets each beside
    its account's context, which the layer reads (`Fitted`)."""
    from dew.config import SourceOptions

    team = Choice("Which team?", ["billing", "technical", "sales"])
    tickets = [("charged twice", "billing", "basic"), ("site down", "technical", "pro"),
               ("pro price", "sales", "team")] * 4
    contexted = Memory([{"state": text, "questions": {"team": team.wire()}, "answers": {"team": label},
                         "context": {"plan": plan}} for text, label, plan in tickets]
                       ).pipe(decisions).read("memory").batch(8).loading(Loading(workers=0))
    return Fitted(data=contexted, pretrained=str(QWEN), source=SourceOptions(text_only=True),
                  context=CrossContext(layers=(0,), length=64))
