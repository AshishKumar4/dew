"""`Decide`: batching, tournaments, calibration and Jev's wire form, against Laya's own agent."""

import io
import json
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from decision_support import decision_rows
from model_support import attending

from dew.artifacts import Decisions
from dew.decision import Calibration, Choice, Decide, Example, Question, Scored
from dew.decision.calibration import softmax
from dew.decision.layout import SegmentLayout
from dew.decision.metrics import Answered

FIXTURES = Path(__file__).parent / "fixtures" / "laya"
TINY = FIXTURES / "tiny"
CASES = json.loads((FIXTURES / "cases.json").read_text())


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    # Float32 masters, as a decision run trains (`DecisionObjective` keeps a task's weights as loaded).
    return Decide.from_pretrained(TINY, param_dtype="float32")


def png(color: tuple[int, int, int]) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), color).save(buffer, format="PNG")
    return buffer.getvalue()


PACKED_SEEDS = 16
"""Check 1's declared seeds for a packed pass against its rows alone."""


def synthetic(temperature: float, count: int, options: int, seed: int) -> list[Scored]:
    """Answers whose labels are drawn from softmax(z / temperature)."""
    rng = np.random.default_rng(seed)
    question = Choice("pick", [f"o{index}" for index in range(options)])
    scored = []
    for _ in range(count):
        logits = rng.normal(0.0, 3.0, options)
        label = int(rng.choice(options, p=softmax(logits, temperature)))
        scored.append(Scored(question.kind, logits, np.eye(options)[label]))
    return scored


def log_loss(scored: list[Scored], temperature: float) -> float:
    return float(np.mean([-np.log(softmax(held.logits, temperature)[held.label]) for held in scored]))


def served(calibration, question, scored):
    """The answers `calibration` serves rather than abstains on."""
    return [held for held in scored
            if not calibration.abstains(question, calibration.probabilities(question, held.logits))]


def answered():
    """Every case's questions, each answered with its first option."""
    return [Example.of({"state": request["state"], "questions": request["questions"],
                        "answers": dict.fromkeys(request["questions"], 0)})
            for request in CASES.values()]


def passed(objective, variables, examples):
    """Each held-out row's laid-out batch fields, raw logits and evaluated
    probabilities, over its real option slots, in the pass's order."""
    import jax

    from dew.batch import VALID_ROWS
    from dew.data.dataset import DataPartition
    from dew.decision.task import laid_out
    from dew.objectives.base import Step

    step = Step(jnp.asarray(0), jax.random.key(0), None)
    found = []
    from dew.data import Memory
    from dew.data.compile import held
    from dew.decision import decisions

    rows = Memory([{"example": example} for example in examples]).pipe(decisions).read("memory")
    reader = held(rows, objective=objective.data(), batch=8)
    for batch in reader(DataPartition()):
        probabilities = np.asarray(objective.evaluate(variables, batch, step).probabilities)
        logits = np.asarray(objective._logits(variables, laid_out(batch, objective.bounds.segments)))
        # A batch the pass filled with repeats marks its real windows.
        for window in np.flatnonzero(batch.get(VALID_ROWS, np.ones(len(batch["kinds"]), bool))):
            for slot in np.flatnonzero(batch["questions"][window]):
                count = int(batch["options"][window, slot].sum())
                found.append((int(batch["kinds"][window, slot]), logits[window, slot, :count],
                              probabilities[window, slot, :count]))
    return found


MESH_SEEDS = 8
"""Check 1's declared seeds for a task's logits on a mesh against one device's."""


@dataclass(frozen=True)
class Recorded:
    """A metric that records each answered question's probabilities over its real options as a pass
    evaluates them (`Answered`), in the pass's order, and scores nothing."""

    found: list
    name = "recorded"
    reads = Decisions

    def __call__(self, artifact, batch, /) -> float:
        answered = Answered.of(artifact)
        self.found.extend(row[real] for row, real in zip(answered.probabilities, answered.options,
                                                         strict=True))
        return 0.0

    def merge(self, accumulated: float, contribution: float, /) -> float:
        return accumulated

    def finalize(self, accumulated: float, /) -> float:
        return accumulated


def trained_runs(decide, tmp_path, count: int, *, name: str = "run", examples=None) -> list[str]:
    """`count` runs of the task trained apart, one more step each, from one head (the task's own, held):
    each a checkpoint of its own, as averaging reads them, over `examples`, every case's where None."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.decision import DecisionObjective
    from dew.training.trainer import Trainer

    runs = []
    for index in range(count):
        objective = DecisionObjective(decide)
        rows = answered() if examples is None else examples
        data = decision_rows(rows * 2, 8, rows, objective=objective.data())
        directory = str(tmp_path / f"{name}{index}")
        checkpoints = Checkpoints(directory, keep=1)
        Trainer(objective, optax.adam(1e-3), key=index, checkpoints=checkpoints).fit(
            data, steps=index + 1, log_every=100, checkpoint_every=index + 1, eval_every=100)
        checkpoints.wait()
        runs.append(directory)
    return runs


@attending("xla")
@pytest.mark.parametrize("kind", ["marker", "state-first"])
def test_an_averaged_task_of_any_layout_saves_reloads_and_serves_as_it_was(decide, tmp_path, kind):
    """An average of runs, its temperatures refit on held-out answers, saves to a directory of its own
    as a run (`save`), which `from_run` and `dew.pipeline` read back with its weights, calibration and
    provenance, answering every case as the task it was: under Laya's markers and a layout of the state
    first (the joint release's in test_decision_joint_checkpoint). Saving it there again keeps it; a
    run's own directory, which holds other weights, refuses it."""
    import dataclasses

    from dew.inference.loading import pipeline

    if kind == "state-first":
        decide = replace(decide, layout=SegmentLayout.state_first_row(max_len=decide.layout.max_len,
                                                         head_max_len=decide.layout.head_max_len))
    runs = trained_runs(decide, tmp_path, 2)
    held_out = answered() * 10
    task = Decide.averaged(runs, calibrate_on=held_out)
    assert task.calibration != Calibration()
    directory = str(tmp_path / "averaged")
    task.save(directory)
    for reloaded in (Decide.from_run(directory), pipeline(directory)):
        assert isinstance(reloaded, Decide)
        assert reloaded.layout == task.layout and reloaded.weights == task.weights
        assert reloaded.calibration == task.calibration
        for leaf, own in zip(jax.tree.leaves(reloaded.variables), jax.tree.leaves(task.variables),
                             strict=True):
            assert np.array_equal(np.asarray(leaf), np.asarray(own))
        for request in CASES.values():
            questions = {name: Question.from_wire(wire) for name, wire in request["questions"].items()}
            found, expected = reloaded(request["state"], questions), task(request["state"], questions)
            assert found.keys() == expected.keys()
            for name in expected:
                np.testing.assert_equal(dataclasses.asdict(found[name]), dataclasses.asdict(expected[name]))
    Decide.from_run(directory).save(directory)
    with pytest.raises(ValueError):
        task.save(runs[0])


@attending("xla")
def test_runs_of_one_task_average_whatever_numerics_each_trained_under(decide, tmp_path):
    """Runs of one task trained apart under other numerics (the second's ops in the accurate forms) average
    into one task (`Decide.averaged`), their weights one fp32 mean whatever numerics serve it: under the
    first run's numerics, or those its `precision` names (row 15395: refused before, against the averaging
    contract, `averaged_pinned`)."""
    from dew.inference.tasks import SavedRun
    from dew.nn.kernels import generation

    fast = trained_runs(decide, tmp_path, 1, name="fast")
    with generation.run_precision(replace(generation.numerics(), forms="accurate")):
        accurate = trained_runs(decide, tmp_path, 1, name="accurate")
    runs = fast + accurate
    first, second = (SavedRun.pinned(directory).precision for directory in runs)
    assert first != second
    task, named = Decide.averaged(runs), Decide.averaged(runs, precision=second)
    assert (task.precision, named.precision) == (first, second)
    for leaf, again in zip(jax.tree.leaves(task.variables), jax.tree.leaves(named.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(again))


@attending("xla")
def test_runs_of_other_tasks_are_refused_by_the_soups_one_refusal(decide, tmp_path):
    """Runs whose tasks lay their rows out otherwise (Laya's markers against a state-first row) are refused
    by the soup's one typed refusal (`dew.checkpoints.NotOneModel`), naming the layout, which a caller
    dropping a candidate catches alone (row 15394)."""
    from dew.checkpoints import NotOneModel

    first = replace(decide, layout=SegmentLayout.state_first_row(max_len=decide.layout.max_len,
                                                                 head_max_len=decide.layout.head_max_len))
    runs = trained_runs(decide, tmp_path, 1, name="markers") + trained_runs(first, tmp_path, 1, name="first")
    with pytest.raises(NotOneModel, match="layout"):
        Decide.averaged(runs)


COMMIT = "0" * 39 + "1"
"""The commit a test hub cache holds its tokenizer snapshot at."""
