"""examples/serve_decisions.py: Jev's endpoint over Starlette, on Laya's toy checkpoint."""

import json
import threading
from pathlib import Path

import optax
import pytest
from decision_support import decision_rows
from model_support import attending
from tool_support import load

from dew.checkpoints import Checkpoints
from dew.decision import Choice, Decide, Example
from dew.decision.objective import DecisionObjective
from dew.inference import ScoringServer
from dew.training import Trainer

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures" / "laya"
REQUEST = json.loads((FIXTURES / "cases.json").read_text())["quickstart"]


@pytest.fixture(scope="module")
def example():
    return load("serve_decisions", "examples")


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    return Decide.from_pretrained(FIXTURES / "tiny")


class Counted:
    """`task` whose passes are counted, each by the rows it scores; its first pass waits until
    `expected` requests were admitted, so the rest wait in the queue meanwhile."""

    def __init__(self, task, expected: int):
        self.task, self.expected, self.calls = task, expected, []
        self.admitted, self.all_in = 0, threading.Event()

    def admit(self, request):
        scored = self.task.admit(request)
        self.admitted += 1
        if self.admitted == self.expected:
            self.all_in.set()
        return scored

    def planned(self):
        return self.task.planned()

    def forward(self, variables, rows):
        if not self.calls:
            self.all_in.wait()
        self.calls.append(len(rows))
        return self.task.forward(variables, rows)

    def compile(self, variables):
        return self.task.compile(variables)

    def answer(self, payload, outputs):
        return self.task.answer(payload, outputs)


@attending("xla")
def test_a_saved_run_records_its_widths_and_a_server_of_it_compiles_its_passes_up_front(decide, tmp_path):
    """A fit records the most options a question its data holds, as its layout steps bound them
    (`Loader.widths`, `DecisionObjective.bind_widths`), with its checkpoint, over data that states none
    ahead; the task loaded from the run pads each pass's questions to them (`Budget`), so a scoring server
    over it compiles its passes' programs up front (ledger 2074). A record written before runs recorded
    them, or by one that recorded a count of questions beside them, loads with none, and its server
    compiles none ahead."""
    asked = Example("the card was charged twice", {"q": Choice("Which team?", ["cards", "loans", "fraud"])},
                    {"q": "cards"})
    laid = decide.layout.rows(decide.tokenizer, decide.specials, asked.state, asked.questions)
    options = max(len(question.options) for row in laid for question in row.questions)
    objective = DecisionObjective(decide)
    assert objective.options is None
    checkpoints = Checkpoints(str(tmp_path / "today"), keep=1)
    state = Trainer(objective, optax.sgd(0.0), key=0, checkpoints=checkpoints).fit(
        decision_rows([asked] * 8, 8, objective=objective.data()), steps=1, checkpoint_every=1, log_every=100)
    checkpoints.wait()
    record = objective.inference_record()
    assert isinstance(record, dict) and record["options"] == options and "questions" not in record
    earlier = {**{name: value for name, value in record.items() if name != "options"}, "questions": 1}
    with Checkpoints(str(tmp_path / "earlier")) as written:
        written.save(1, state, artifact=earlier)
        written.wait()
    today, before = (Decide.from_run(str(tmp_path / name)) for name in ("today", "earlier"))
    # A pass's question slots are its windows' (`Decide.pass_shapes`): its options pad to the run's.
    assert today.budget.options == options and before.budget.options is None
    server = ScoringServer.from_task(*today.scoring())
    assert server.programs and server.programs == today.pass_shapes
    assert not ScoringServer.from_task(*before.scoring()).programs
