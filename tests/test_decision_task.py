"""`Decide`: batching, tournaments, calibration and Jev's wire form, against Laya's own agent."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest
from decision_support import decision_rows
from model_support import attending

from dew.decision import Calibration, Decide, Example, Question
from dew.decision.layout import SegmentLayout

FIXTURES = Path(__file__).parent / "fixtures" / "laya"
TINY = FIXTURES / "tiny"
CASES = json.loads((FIXTURES / "cases.json").read_text())


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    # Float32 masters, as a decision run trains (`DecisionObjective` keeps a task's weights as loaded).
    return Decide.from_pretrained(TINY, param_dtype="float32")


def answered():
    """Every case's questions, each answered with its first option."""
    return [Example.of({"state": request["state"], "questions": request["questions"],
                        "answers": dict.fromkeys(request["questions"], 0)})
            for request in CASES.values()]


def trained_runs(decide, tmp_path, count: int, name: str) -> list[str]:
    """Independent checkpoints at successive step counts for averaging."""
    import optax

    from dew.checkpoints import Checkpoints
    from dew.decision import DecisionObjective
    from dew.training.trainer import Trainer

    runs, rows = [], answered()
    for index in range(count):
        objective = DecisionObjective(decide)
        data = decision_rows(rows * 2, 8, rows, objective=objective.data())
        directory = str(tmp_path / f"{name}{index}")
        with Checkpoints(directory, keep=1) as checkpoints:
            Trainer(objective, optax.adam(1e-3), key=index, checkpoints=checkpoints).fit(
                data, steps=index + 1, log_every=100, checkpoint_every=index + 1, eval_every=100)
            checkpoints.wait()
        runs.append(directory)
    return runs


def assert_averaged_release(runs, directory):
    import dataclasses

    from dew.inference.loading import pipeline

    task = Decide.averaged(runs, calibrate_on=answered() * 10)
    assert task.calibration != Calibration()
    task.save(directory)
    requests = [(body["state"], {name: Question.from_wire(wire) for name, wire in body["questions"].items()})
                for body in CASES.values()]
    expected = [task(*request) for request in requests]
    for reloaded in (Decide.from_run(directory), pipeline(directory)):
        assert isinstance(reloaded, Decide)
        assert reloaded.layout == task.layout and reloaded.weights == task.weights
        assert reloaded.calibration == task.calibration
        for leaf, own in zip(jax.tree.leaves(reloaded.variables),
                             jax.tree.leaves(task.variables), strict=True):
            np.testing.assert_array_equal(np.asarray(leaf), np.asarray(own))
        for request, answers in zip(requests, expected, strict=True):
            found = reloaded(*request)
            assert found.keys() == answers.keys()
            for name in answers:
                np.testing.assert_equal(dataclasses.asdict(found[name]), dataclasses.asdict(answers[name]))
    Decide.from_run(directory).save(directory)
    with pytest.raises(ValueError):
        task.save(runs[0])


@attending("xla")
def test_an_averaged_task_of_any_layout_saves_reloads_and_serves_as_it_was(decide, tmp_path):
    from dew.checkpoints import NotOneModel
    from dew.inference.tasks import SavedRun
    from dew.nn.kernels import generation

    layout = SegmentLayout.state_first_row(max_len=decide.layout.max_len,
                                          head_max_len=decide.layout.head_max_len)
    markers = trained_runs(decide, tmp_path, 2, "markers")
    first = trained_runs(replace(decide, layout=layout), tmp_path, 2, "first")
    for name, runs in (("markers", markers), ("first", first)):
        assert_averaged_release(runs, str(tmp_path / name))
    with pytest.raises(NotOneModel):
        Decide.averaged([markers[0], first[0]])

    with generation.run_precision(replace(generation.numerics(), forms="accurate")):
        [accurate] = trained_runs(decide, tmp_path, 1, "accurate")
    pair = [markers[0], accurate]
    precisions = tuple(SavedRun.pinned(directory).precision for directory in pair)
    assert precisions[0] != precisions[1]
    task, turned = Decide.averaged(pair), Decide.averaged(pair[::-1])
    assert (task.precision, turned.precision) == precisions
    for leaf, again in zip(jax.tree.leaves(task.variables), jax.tree.leaves(turned.variables), strict=True):
        np.testing.assert_array_equal(np.asarray(leaf), np.asarray(again))


def test_a_task_whose_head_no_format_releases_bundles_as_itself_and_refuses_its_release_alone(decide):
    """A task reading a release's own codes (`CodeReadout`), whose head no release format holds, bundles as
    itself (`PretrainedDecision.of`), as a run of it is read back (`PretrainedDecision.from_saved`): its head
    and its rows the task's. Writing its release alone is refused (row 20922: the bundle refused the head, so
    no run of it was read back)."""
    from dew.decision.head import CodeReadout
    from dew.decision.sources import PretrainedDecision

    head = CodeReadout(decide.model.head.features, label_ids=(5, 6, 7))
    rows = np.arange(3 * head.features, dtype=np.float32).reshape(3, head.features)
    variables = {**decide.variables, "params": {**decide.variables["params"], "head": {"rows": rows}}}
    task = replace(decide, model=replace(decide.model, head=head), variables=variables)
    bundle = PretrainedDecision.of(task)
    assert bundle.head == head
    np.testing.assert_array_equal(np.asarray(bundle.head_variables["params"]["rows"]), rows)
    with pytest.raises(ValueError):
        bundle.release_plan()
