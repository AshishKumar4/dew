"""`Decide`: batching, tournaments, calibration and Jev's wire form, against Laya's own agent."""

import base64
import io
import json
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import test_decision_laya as laya
from decision_support import decision_rows
from model_support import attending
from reference_error import as_given, assert_as_exact, dew_programs, indexed_recording, recording
from steady_state import steady_state

from dew.artifacts import Decisions
from dew.decision import (
    Abstention,
    Binning,
    Budget,
    Calibration,
    Choice,
    Decide,
    EntropyConfidence,
    Example,
    Question,
    Scored,
    Temperatures,
)
from dew.decision.calibration import softmax
from dew.decision.laya import LAYA_OPTION_LAYOUTS, LAYA_REQUIRED
from dew.decision.layout import SegmentLayout
from dew.decision.metrics import Answered
from dew.decision.task import Finalists, Knockout, decoded_images, trained_tree

FIXTURES = Path(__file__).parent / "fixtures" / "laya"
TINY = FIXTURES / "tiny"
CASES = json.loads((FIXTURES / "cases.json").read_text())


@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    # Float32 masters, as a decision run trains (`DecisionObjective` keeps a task's weights as loaded).
    return Decide.from_pretrained(TINY, param_dtype="float32")


@attending("xla")
def test_a_decision_source_loads_through_pretrained_and_its_declared_pipeline(decide, tmp_path):
    """A Laya component release loads through the public source loader, including a subfolder,
    and its declared task retains the same answers through export."""
    from shutil import copytree

    from dew import pipeline
    from dew.interop import Pretrained

    copytree(TINY, tmp_path / "release")
    bundle = Pretrained.load(tmp_path, subfolder="release", dtype="float32")
    task = replace(Decide.of(bundle), name=decide.name)
    request = CASES["quickstart"]
    assert task.systemone(request) == decide.systemone(request)
    original = jax.tree.map(lambda value: np.asarray(value).copy(), bundle.variables)
    for _ in range(2):
        assert_same_rounded_answers(replace(bundle.pipeline(), name=decide.name).systemone(request),
                                    decide.systemone(request), "borrowed bundle task")
    for held, expected in zip(jax.tree.leaves(bundle.variables), jax.tree.leaves(original), strict=True):
        np.testing.assert_array_equal(held, expected)
    bundle.save(tmp_path / "export", variables=bundle.variables, max_shard_size="10KB")
    served = pipeline(str(tmp_path / "export"), dtype="float32")
    assert_same_rounded_answers(replace(served, name=decide.name).systemone(request),
                                decide.systemone(request), "public source pipeline")


_ANSWERED = """
import json
import sys
from dew.decision import Decide
from dew.nn.kernels import generation
task = Decide.from_pretrained("dew/tiny-laya", subfolder="release")
with generation.chosen(attention="xla"):
    print(json.dumps(task.systemone(json.loads(sys.argv[1]))))
"""


def test_a_hub_folder_release_answers_under_the_name_it_was_asked_by(tmp_path):
    """A release in a folder of a Hub repo answers under the repo and folder it was loaded by, not
    the cache directory it resolved to, as Laya's server names the model it serves."""
    import os
    import subprocess
    import sys
    from shutil import copytree

    from interop_support import hub_cache

    copytree(TINY, tmp_path / "repo" / "release")
    hub_cache(tmp_path / "hub", "dew/tiny-laya", tmp_path / "repo")
    env = {**os.environ, "HF_HUB_CACHE": str(tmp_path / "hub"), "HF_HUB_OFFLINE": "1", "JAX_PLATFORMS": "cpu"}
    run = subprocess.run([sys.executable, "-c", _ANSWERED, json.dumps(CASES["quickstart"])],
                         capture_output=True, text=True, env=env)
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads(run.stdout.splitlines()[-1])["model"] == "dew/tiny-laya/release"


def assert_same_rounded_answers(found: dict, expected: dict, case: str) -> None:
    """Two `systemone(details=True)` answers to `case` from logits that differ
    by fp32 rounding: the same choices, and every reported number within one
    unit of its fourth decimal, the rounding both apply."""
    assert found["usage"]["input_tokens"] == expected["usage"]["input_tokens"]
    assert set(found["answers"]) == set(expected["answers"]), case
    for name, answer in found["answers"].items():
        reference = expected["answers"][name]
        assert answer["type"] == reference["type"]
        if answer["type"] == "choice":
            assert answer["choice"] == reference["choice"]
        for field in ("noul", "score", "confidence"):
            assert (field in answer) == (field in reference), (case, name, field)
            if field in reference:
                assert abs(answer[field] - reference[field]) <= 1e-4, (case, name, field)
        assert set(answer.get("probabilities", {})) == set(reference.get("probabilities", {})), (case, name)
        for option, value in answer.get("probabilities", {}).items():
            assert abs(value - reference["probabilities"][option]) <= 1e-4, (case, name, option)


@attending("xla")
def test_systemone_answers_what_layas_agent_answers(decide):
    """Laya's `Agent.system_one` on every case (answers.json), with Laya's
    entropy confidence selected (`assert_same_rounded_answers`)."""
    laya = replace(decide, confidence=EntropyConfidence())
    expected = json.loads((TINY / "answers.json").read_text())
    for case, request in CASES.items():
        assert_same_rounded_answers(laya.systemone(request, details=True), expected[case], case)


@attending("xla")
@pytest.mark.parametrize("request_body", [
    {"questions": CASES["quickstart"]["questions"]},
    {"state": "x", "questions": {}},
    {"state": "x", "questions": {"q": {"type": "rank", "instructions": "x"}}},
    {"state": "x", "questions": {"q": {"type": [], "instructions": "x"}}},
    {"state": "x", "questions": CASES["quickstart"]["questions"], "stream": True},
], ids=["no state", "no question", "an unknown type", "a type not a name", "an unknown field"])
def test_systemone_refuses_a_request_jev_would_refuse(decide, request_body):
    with pytest.raises(ValueError):
        decide.systemone(request_body)


def png(color: tuple[int, int, int]) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 3), color).save(buffer, format="PNG")
    return buffer.getvalue()


def test_images_decode_from_every_form_a_request_carries():
    """The `images` extension: PIL images, encoded bytes, and base64,
    bare or as a data URL, all read as the same pixels."""
    from PIL import Image

    raw = png((200, 10, 30))
    encoded = base64.b64encode(raw).decode()
    images = decoded_images([Image.open(io.BytesIO(raw)), raw, encoded, f"data:image/png;base64,{encoded}"])
    assert [image.size for image in images] == [(4, 3)] * 4
    assert all(image.convert("RGB").getpixel((0, 0)) == (200, 10, 30) for image in images)
    assert decoded_images(None) == []
    for bad, _message in ((["%%%"], "not base64"), ([base64.b64encode(b"text").decode()], "Pillow"),
                         ([3], "PIL image"), ("x", "a list")):
        with pytest.raises(ValueError):
            decoded_images(bad)


@attending("xla")
@pytest.mark.parametrize("criteria", [[f"level {index}" for index in range(11)], {"0": "low", "1": "high"}],
                         ids=["eleven levels", "an object keyed by level"])
def test_a_strict_answer_refuses_a_score_jev_does_not_take(decide, criteria):
    """Jev's own endpoint (`strict`) takes a score's criteria as a list of 1 to 10 levels (its OpenAPI schema)
    and refuses others, eleven levels or an object keyed by level, which Dew reads outside it."""
    body = {"state": "x", "questions": {"q": {"type": "score", "instructions": "rate", "criteria": criteria}}}
    with pytest.raises(ValueError):
        decide.systemone(body, strict=True)


@attending("xla")
def test_strict_answers_drop_the_extensions_and_hold_jevs_fields(decide):
    """A text backbone refuses images it cannot read; a strict answer drops
    them, as Jev's endpoint knows no images, and holds Jev's fields alone."""
    with_images = {**CASES["quickstart"], "images": [base64.b64encode(png((0, 0, 0))).decode()]}
    with pytest.raises(ValueError):
        decide.systemone(with_images)
    assert decide.systemone(with_images, strict=True) == decide.systemone(CASES["quickstart"])
    with pytest.raises(ValueError):
        decide.systemone(CASES["quickstart"], strict=True, details=True)


@attending("xla")
def test_a_small_budget_splits_passes_without_moving_a_logit(decide):
    """Every question of every case at a budget of two rows a pass, scored by the task's server over drawn
    weights, as exact as Laya's float32 one-row run against its float64 run (check 1,
    tests/test_decision_laya.py's recording)."""
    small = replace(decide, budget=Budget(tokens=256, rows=2))
    laid = sorted(((f"sequential/{case}/{encoded.questions[0].name}", encoded)
                   for case, request in CASES.items()
                   for encoded in small._encoded(request["state"], {
                       name: Question.from_wire(wire) for name, wire in request["questions"].items()})),
                  key=lambda row: row[0])
    rows = [encoded for _, encoded in laid]

    def budgeted(index, inputs):
        served = replace(small, variables=laya.variables_of(jnp.float32, inputs))
        scored = zip(rows, served.logits(rows), strict=True)
        return {"sequential": np.concatenate([logits[0, :len(encoded.questions[0].options)]
                                              for encoded, logits in scored])}

    def truth(inputs):
        return {"sequential": laya.dew(jnp.float64, inputs)["sequential"]}
    drawn, reference, truth = indexed_recording(recording(laya.FIXTURE), "laya", laya.LAYA_SEEDS,
                                                inputs_of=laya.draw, leaves=("sequential",), truth_fn=truth)
    assert_as_exact(as_given(budgeted), reference, drawn, "budgeted logits", seeds=laya.LAYA_SEEDS,
                    truth_fn=truth)


def drawn_about(variables):
    """A draw of weights about `variables`, each leaf moved by a few percent, as a seed keys it."""
    def draw(seed):
        key = jax.random.key(seed)
        return (jax.tree.map(lambda leaf: leaf * (1 + 0.05 * jax.random.normal(key, np.shape(leaf))),
                             variables),)
    return draw


PACKED_SEEDS = 16
"""Check 1's declared seeds for a packed pass against its rows alone."""


def every_case_row(task: Decide) -> list:
    """Every case's questions about one short state, as `task` lays them out, a row a question: rows a
    window holds several of."""
    return [row for request in CASES.values()
            for row in task._encoded("A short note.", {name: Question.from_wire(wire)
                                                       for name, wire in request["questions"].items()})]


@attending("xla")
def test_a_pass_packs_rows_into_windows_and_answers_each_as_it_is_alone(decide):
    """A pass packs its rows first-fit into windows, as a run's windows hold them (`Decide.packing`),
    several a window and each attending its own tokens alone: each row's logits on par with the row
    scored alone, a pass of its own, from the float64 task alone (check 1), over weights drawn about the
    task's, the pass's rows in fewer windows than rows."""
    # Windows of the encoder's 256 positions, which hold several of these rows each.
    task = replace(decide, layout=replace(decide.layout, max_len=256))
    rows = every_case_row(task)
    plan = task.planned()
    assert all(plan.add(row) for row in rows) and len(set(plan.windows())) < len(rows)
    with jax.enable_x64(new_val=True):
        wide = replace(Decide.from_pretrained(TINY, dtype="float64", param_dtype="float64"),
                       layout=task.layout)

    draw = drawn_about(decide.variables)

    def real(scored: list[np.ndarray]) -> np.ndarray:
        """Each row's questions' logits over their own options, the padding slots left out."""
        return np.concatenate([logits[slot, :len(laid.options)]
                               for row, logits in zip(rows, scored, strict=True)
                               for slot, laid in enumerate(row.questions)])

    @dew_programs
    def packed(variables) -> np.ndarray:
        return real(task.scored(rows, variables))

    def alone(task: Decide):
        return as_given(lambda variables: real([task.scored([row], variables)[0] for row in rows]))

    assert_as_exact(packed, dew_programs(alone(task)), draw, "packed pass", seeds=PACKED_SEEDS,
                    truth_fn=alone(wide))


@attending("xla")
def test_a_tournament_takes_each_group_winner_to_the_final(decide):
    """Fourteen options in groups of at most four: four groups, their
    winners the final's options, and each winner its group's own answer."""
    request = CASES["many_options"]
    question = Question.from_wire(request["questions"]["intent"])
    assert isinstance(question, Choice)
    final = decide.tournament(request["state"], {"intent": question}, rounds=Knockout(4))["intent"]
    options = list(question.options)
    groups = [options[part * 14 // 4:(part + 1) * 14 // 4] for part in range(4)]
    described = dict(zip(question.options, question.descriptions, strict=True))
    winners = [decide(request["state"], {"g": Choice(question.instructions,
                                                     {option: described[option] for option in group})})["g"]
               for group in groups]
    assert final.options == tuple(answer.choice for answer in winners)
    assert final.probabilities.shape == (4,)


@attending("xla")
def test_a_questions_tournament_is_its_own_beside_a_longer_one(decide):
    """Each question plays its own rounds: beside a question of fourteen options, which takes two rounds
    of groups of three, one of five options plays one round and waits for the final with its two
    winners, the finalists it reaches alone, not split again to one; its answer's probabilities cover
    those finalists."""
    request = CASES["many_options"]
    question = Question.from_wire(request["questions"]["intent"])
    assert isinstance(question, Choice)
    described = dict(zip(question.options, question.descriptions, strict=True))
    short = Choice(question.instructions, {option: described[option] for option in question.options[:5]})
    alone = decide.tournament(request["state"], {"short": short}, rounds=Knockout(3))["short"]
    beside = decide.tournament(request["state"], {"short": short, "intent": question}, rounds=Knockout(3))
    assert len(alone.options) == 2
    assert beside["short"].options == alone.options
    assert len(beside["short"].probabilities) == len(alone.options)
    assert len(beside["intent"].options) <= 3


@attending("xla")
def test_finalists_play_one_round_keep_each_groups_best_and_answer_over_every_option(decide):
    """A released engine's knock-out (`Finalists`, StartLux-Decision a99977d93): fourteen options in groups
    of at most four, the first ones longer (4, 4, 3, 3), asked together; each group's two best, in group
    order; the five best of those eight by their group round; the final over them; and the answer over
    every option, the finalists first as the final gave them 0.99 and the knocked-out after them sharing 0.01
    by their group rounds, all over their total (the engine's `knockout_combine`), abstaining as the whole
    question does."""
    request = CASES["many_options"]
    question = Question.from_wire(request["questions"]["intent"])
    assert isinstance(question, Choice)
    options, described = list(question.options), dict(zip(question.options, question.descriptions,
                                                           strict=True))

    def over(chosen):
        return Choice(question.instructions, {option: described[option] for option in chosen})

    groups = [options[0:4], options[4:8], options[8:11], options[11:14]]
    rounds = decide(request["state"], {f"intent/{part}": over(group) for part, group in enumerate(groups)})
    first, kept = {}, []
    for part in range(len(groups)):
        answer = rounds[f"intent/{part}"]
        seen = dict(zip(answer.options, map(float, answer.probabilities), strict=True))
        first |= seen
        kept += sorted(answer.options, key=lambda option: -seen[option])[:2]
    finalists = sorted(kept, key=lambda option: -first[option])[:5]
    final = decide(request["state"], {"intent": over(finalists)})["intent"]
    rest = [option for option in options if option not in finalists]
    residual = 0.01
    shared = {option: float(value) * (1 - residual)
              for option, value in zip(final.options, final.probabilities, strict=True)}
    shared |= {option: residual * first[option] / sum(first[each] for each in rest) for option in rest}
    total = sum(shared.values())
    rounds = Finalists(group=4, keep=2, final=5, residual=residual)
    answer = decide.tournament(request["state"], {"intent": question}, rounds=rounds)["intent"]
    assert answer.options == (*final.options, *rest)
    assert answer.probabilities.tolist() == [shared[option] / total for option in answer.options]
    assert answer.choice == final.choice
    # It abstains as the whole question does: under a threshold the final round's top meets and the
    # answer's, that top's share of 1 - residual, does not.
    top = float(np.max(final.probabilities))
    gated = replace(decide, calibration=replace(decide.calibration,
                                                abstention=Abstention(default=top * (1 - residual / 2))))
    assert not gated(request["state"], {"intent": over(finalists)})["intent"].abstained
    assert gated.tournament(request["state"], {"intent": question}, rounds=rounds)["intent"].abstained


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


def test_a_fitted_temperature_is_the_log_loss_minimum():
    """The loss is convex in the inverse temperature, so the fit is its
    minimum: a step either way raises the held-out loss."""
    scored = synthetic(2.0, 3000, 4, seed=0)
    fitted = Temperatures.fit(scored, bucket_minimum=100).of("choice", 4)
    assert log_loss(scored, fitted) < log_loss(scored, fitted * 1.01)
    assert log_loss(scored, fitted) < log_loss(scored, fitted / 1.01)


@attending("xla")
def test_calibrating_on_the_distributions_the_model_gives_keeps_its_temperatures(decide):
    """Held-out answers whose gold is a distribution rather than one option:
    where every gold is the distribution the uncalibrated model gives, log
    loss is least at temperature 1, so each question type's fitted
    temperature is 1. Fitting to each gold's most likely option alone would
    sharpen it instead."""
    from dew.decision import Calibration

    raw = replace(decide, calibration=Calibration())
    held = []
    for request in CASES.values():
        example = Example.of({"state": request["state"], "questions": request["questions"],
                              "answers": dict.fromkeys(request["questions"], 0)})
        answers = raw(example.state, example.questions)
        held.append({"state": request["state"], "questions": request["questions"],
                     "targets": {name: answer.probabilities.tolist() for name, answer in answers.items()}})
    fitted = raw.calibrated(held, type_minimum=1).calibration.temperatures
    assert set(fitted.types) == {"choice", "score", "noul"}
    for temperature in fitted.types.values():
        assert temperature == pytest.approx(1.0, rel=1e-3)


def test_a_temperature_fit_does_not_depend_on_a_common_logit_shift():
    """Gold distributions packed in float32, as a batch packs them, hold a
    little less than unit mass; read as they are, the fit's slope would grow
    with every logit's common offset. Read as distributions, three answers
    whose gold is their own softmax fit temperature 1 at any offset."""
    from dew.decision.calibration import _temperature

    logits = np.asarray([[0.0, 1.0, 2.0], [0.5, -1.0, 0.0], [2.0, 2.5, -0.5]])
    for shift in (0.0, 1e7):
        for widened in (False, True):
            golds = [softmax(row, 1.0).astype(np.float32) for row in logits]
            held = [Scored("choice", row + shift, gold.astype(np.float64) if widened else gold)
                    for row, gold in zip(logits, golds, strict=True)]
            assert _temperature(held) == pytest.approx(1.0, rel=1e-6)


def served(calibration, question, scored):
    """The answers `calibration` serves rather than abstains on."""
    return [held for held in scored
            if not calibration.abstains(question, calibration.probabilities(question, held.logits))]


def test_abstention_keeps_the_answers_it_serves_within_the_target_error():
    scored = synthetic(1.0, 2000, 4, seed=2)
    temperatures = Temperatures.fit(scored, bucket_minimum=100)
    calibration = Calibration(temperatures, abstention=Abstention.fit(scored, temperatures, target_error=0.1))
    accepted = served(calibration, Choice("pick", [f"o{index}" for index in range(4)]), scored)
    assert accepted
    errors = sum(int(np.argmax(held.logits)) != held.label for held in accepted)
    assert (errors + 1) / (len(accepted) + 1) <= 0.1


def test_abstention_serves_every_answer_its_fit_accepted():
    """Ninety-nine right answers at a confidence of 0.89997 and one wrong at 0.90002: the fit accepts
    all hundred within a 10% target, and serving accepts the same hundred, not the wrong one alone."""
    question = Choice("pick", ["a", "b"])

    def answered(top, right):
        return Scored(question.kind, np.asarray([np.log(top / (1 - top)), 0.0]), np.eye(2)[0 if right else 1])

    scored = [answered(0.89997, right=True)] * 99 + [answered(0.90002, right=False)]
    calibration = Calibration(abstention=Abstention.fit(scored, Temperatures(), target_error=0.1))
    assert len(served(calibration, question, scored)) == 100


def test_a_bucket_no_threshold_fits_abstains_on_every_answer_however_confident():
    """A hundred wrong answers whose calibrated top probability is exactly 1 (logits 1,000 apart, softmax
    1 in float64) meet no 10% target, so the fit gives their bucket no threshold that serves any: serving
    abstains on all hundred, as on any answer below 1, where a threshold of 1 abstained only strictly
    below it and served every one (row 3939)."""
    question = Choice("pick", ["a", "b"])
    wrong = Scored(question.kind, np.asarray([1000.0, 0.0]), np.eye(2)[1])
    assert float(softmax(wrong.logits, 1.0).max()) == 1.0
    calibration = Calibration(abstention=Abstention.fit([wrong] * 100, Temperatures(), target_error=0.1))
    assert served(calibration, question, [wrong] * 100) == []


def test_binning_maps_each_bin_to_its_accuracy():
    scored = synthetic(1.0, 1000, 2, seed=3)
    temperatures = Temperatures()
    binning = Binning.fit(scored, temperatures, bins=5, bucket_minimum=100)
    tops = np.array([softmax(held.logits, 1.0).max() for held in scored])
    correct = np.array([int(np.argmax(held.logits)) == held.label for held in scored])
    index = np.clip((tops * 5).astype(int), 0, 4)
    for bin_index in range(5):
        if np.any(index == bin_index):
            assert binning.maps[scored[0].bucket][bin_index] == pytest.approx(
                correct[index == bin_index].mean())


def answered():
    """Every case's questions, each answered with its first option."""
    return [Example.of({"state": request["state"], "questions": request["questions"],
                        "answers": dict.fromkeys(request["questions"], 0)})
            for request in CASES.values()]


def passed(objective, variables, examples):
    """Each held-out row's laid-out batch fields, raw logits and evaluated
    probabilities, over its real option slots, in the pass's order."""
    import jax
    import jax.numpy as jnp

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


def float32_softmax(logits, temperature):
    """The tempered softmax computed in float32 throughout."""
    scaled = logits.astype(np.float32) / np.float32(temperature)
    shifted = np.exp(scaled - scaled.max())
    return shifted / shifted.sum()


TEMPERED_SEEDS = 16
"""Check 1's declared seeds for the tempered probabilities, sized by `seeds_for` (2026-10-21, on armada)."""


@attending("xla")
def test_score_is_a_validation_pass_through_the_task_s_temperatures(decide):
    """The pass divides each question's logits by the temperature its answer
    uses, which the released checkpoint sets away from 1: every row chooses
    what the task answers, its probabilities are on par with float32's own
    tempered softmax of the same logits over drawn weights (check 1), and
    score reports that pass."""
    import jax

    from dew.decision import KINDS, DecisionObjective

    temperatures = decide.calibration.temperatures
    assert temperatures.of("choice", 3) != 1
    examples = answered()
    answers = [answer for example in examples for answer in decide(example.state, example.questions).values()]
    rows = passed(DecisionObjective(decide, temperatures=temperatures), decide.variables, examples)
    assert [int(np.argmax(found)) for _, _, found in rows] == [
        int(np.argmax(answer.probabilities)) for answer in answers]
    objective = DecisionObjective(decide, temperatures=temperatures)

    def draw(seed):
        # The checkpoint's weights, each moved by a relative 1e-2 of its own: logits near its own.
        keys = iter(jax.random.split(jax.random.key(seed), len(jax.tree.leaves(decide.variables))))

        def moved(leaf):
            if not np.issubdtype(leaf.dtype, np.floating):
                return np.asarray(leaf)
            return np.asarray(leaf * (1 + 1e-2 * jax.random.normal(next(keys), leaf.shape)), leaf.dtype)

        return (jax.tree.map(moved, decide.variables),)

    def tempered(variables, softmax_of):
        # The pass runs the checkpoint's model on weights of its dtypes, which a float64 truth's widened.
        variables = jax.tree.map(lambda leaf, like: np.asarray(leaf).astype(like.dtype), variables,
                                 decide.variables)
        return np.concatenate([softmax_of(logits, temperatures.of(KINDS[kind].kind, len(logits)))
                               for kind, logits, _ in passed(objective, variables, examples)])

    assert_as_exact(as_given(lambda variables: np.concatenate(
                        [found for _, _, found in passed(objective, variables, examples)])),
                    as_given(lambda variables: tempered(variables, float32_softmax)), draw,
                    "tempered probabilities", seeds=TEMPERED_SEEDS,
                    truth_fn=as_given(lambda variables: tempered(variables, lambda logits, scale: softmax(
                        logits.astype(np.float64), scale))))
    scores = decide.score(examples)
    assert set(scores) == {"accuracy", "macro_f1", "ece", "aurc", "log_loss", "brier", "scored_questions"}
    assert scores["accuracy"] == pytest.approx(np.mean([int(np.argmax(answer.probabilities)) == 0
                                                        for answer in answers]))
    # A second score runs the forward the first compiled.
    with steady_state(allow=("host_to_device", "device_to_host")):
        assert decide.score(examples) == scores


@attending("xla")
def test_an_evaluation_runs_the_modules_the_objective_holds_now(decide):
    """A substitution at the same shapes that changes the arithmetic, as a
    narrowed or quantized head does, is what the next evaluation runs, as an
    objective built holding it runs it."""
    import jax.numpy as jnp

    from dew.decision import DecisionObjective

    def logits(objective):
        return np.concatenate([found for _, found, _ in passed(objective, decide.variables, examples)])

    examples = answered()
    objective = DecisionObjective(decide)
    before = logits(objective)
    backbone, head = (entry.module for entry in objective.program_key())
    narrowed = [backbone, head.clone(dtype=jnp.bfloat16)]
    objective.substitute(narrowed)
    built = DecisionObjective(decide)
    built.substitute(narrowed)
    expected = logits(built)
    assert not np.array_equal(before, expected)
    np.testing.assert_array_equal(logits(objective), expected)


@attending("xla")
def test_an_objective_from_a_calibrated_task_validates_without_its_temperatures(decide):
    """The temperatures fit the released logits, which training moves, so a
    run's validation divides by none: exactly what identity temperatures
    give, and not what the task's own give."""
    from dew.decision import DecisionObjective

    examples = answered()
    untempered = DecisionObjective(decide)
    assert untempered.temperatures is None
    plain = [found for _, _, found in passed(untempered, decide.variables, examples)]
    identity = passed(DecisionObjective(decide, temperatures=Temperatures()), decide.variables, examples)
    tempered = passed(DecisionObjective(decide, temperatures=decide.calibration.temperatures),
                      decide.variables, examples)
    np.testing.assert_array_equal(np.concatenate(plain), np.concatenate([found for _, _, found in identity]))
    assert not np.array_equal(np.concatenate(plain), np.concatenate([found for _, _, found in tempered]))


@pytest.mark.parametrize("kind, question, gold", [
    ("answers", "urgency", "legal"),
    ("answers", "urgency", 4),
    ("answers", "urgency", 2.0),
    ("answers", "urgency", True),
    ("targets", "unasked", [0.5, 0.5]),
    ("answers", "department", "billing"),
    ("targets", "department", [0.5, 0.5]),
    ("targets", "department", [0.9, 0.3, -0.2]),
    ("targets", "department", [0.6, 0.3, 0.3]),
    ("targets", "department", {"billing": 0.6, "legal": 0.4}),
    ("targets", "department", 0.6),
], ids=["an-option-it-does-not-offer", "an-index-past-its-options", "a-float", "a-bool",
        "a-target-for-a-question-it-does-not-ask", "an-answer-beside-a-target", "a-target-of-another-length",
        "a-negative-chance", "chances-that-do-not-sum-to-one", "a-target-keyed-by-options-it-does-not-offer",
        "a-target-of-one-number"])
def test_an_example_refuses_gold_that_scores_no_option_of_its_question(kind, question, gold):
    """A row's gold names an option of a question the row asks: an answer by its key or its index, a
    target a distribution over every option, in the question's order or keyed by option, and one or the
    other for a question. The row trains on that gold, and the same row with one answer or target
    changed so it scores no option of its question, or a question it does not ask, is refused rather
    than trained with its gold dropped or scored against an option it does not offer."""
    questions = CASES["quickstart"]["questions"]
    row = {"state": "x", "questions": questions, "answers": {"urgency": 2},
           "targets": {"department": {"technical": 0.25, "billing": 0.5, "sales": 0.25}}}
    valid = Example.of(row)
    assert valid.labels() == {"department": 0, "urgency": 2}
    np.testing.assert_array_equal(valid.distribution("department"), [0.5, 0.25, 0.25])
    with pytest.raises(ValueError):
        Example.of({**row, kind: {**row[kind], question: gold}})


@attending("xla")
def test_a_task_saves_in_layas_layout_and_reads_back_the_same(decide, tmp_path):
    """`save_pretrained` writes what `from_pretrained` reads: Laya's tensors
    under Laya's names (all but the action head and the unused temperature
    buffer, which no answer reads), the encoder's config, the tokenizer and
    the temperatures, so the reloaded task answers every case identically."""
    from safetensors.numpy import load_file

    from dew.interop.hf_decoders import translate_config

    decide.save_pretrained(tmp_path)
    written, original = load_file(tmp_path / "model.safetensors"), load_file(TINY / "model.safetensors")
    kept = {name for name in original if not name.startswith("act_head.") and name != "temperature"}
    assert set(written) == kept
    for name in kept:
        np.testing.assert_array_equal(written[name], original[name], err_msg=name)
    # The published encoder config names no architecture, which reads as the
    # masked LM; the written one names the bare encoder its tensors are.
    configs = [replace(translate_config(json.loads((root / "encoder" / "config.json").read_text())).value,
                       head_transform=None, head_bias=False) for root in (tmp_path, TINY)]
    assert configs[0] == configs[1]
    # The temperatures go out as Laya's agent applies them, held within [0.5, 5],
    # since llama.cpp's server applies what it reads: the published 0.3 for
    # eleven options and more is written as the 0.5 both answer with.
    agent = json.loads((tmp_path / "rl_agent_config.json").read_text())
    published = json.loads((TINY / "rl_agent_config.json").read_text())
    # What Laya's agent reads it by: every key it requires, an option layout of its own (row 4599), and
    # the encoder its release named, not the directory this task's tokenizer was read from (row 4788).
    assert set(LAYA_REQUIRED) <= set(agent) and agent["option_layout"] == "sequential"
    assert agent["encoder"] == published["encoder"]
    assert agent["temperature"] == published["temperature"]
    assert agent["head_layers"] == published["head_layers"]
    assert agent["temperature_by_options"] == {**published["temperature_by_options"], "choice:11+": 0.5}
    again = replace(Decide.from_pretrained(tmp_path), name=decide.name)
    for request in CASES.values():
        assert again.systemone(request) == decide.systemone(request)


@attending("xla")
def test_a_laya_release_names_no_encoder_where_its_task_holds_only_a_local_tokenizer(decide, tmp_path):
    """A task whose release named no encoder, its tokenizer read from a directory on this machine, writes
    Laya's config without an encoder rather than that directory's path, which a pushed release would
    publish (row 4788): Laya's agent refuses such a config (`LAYA_REQUIRED`) where it would read a path."""
    replace(decide, named_encoder=None).save_pretrained(tmp_path)
    assert "encoder" not in json.loads((tmp_path / "rl_agent_config.json").read_text())


@attending("xla")
def test_a_laya_tasks_release_bundle_saves_and_exports_the_tasks_release(decide, tmp_path):
    """Each decision format has one writer (export review #5): a Laya task's release bundle
    (`PretrainedDecision.of`), as a joint or slot task's, saves the files the task saves, byte for byte,
    and exports every tensor they hold, where the bundle of a Laya task was refused."""
    from interop_support import written_tensors

    from dew.decision.sources import PretrainedDecision

    def files(root: Path) -> dict[Path, bytes]:
        return {path.relative_to(root): path.read_bytes() for path in sorted(root.rglob("*"))
                if path.is_file()}

    decide.save_pretrained(tmp_path / "task")
    bundle = PretrainedDecision.of(decide)
    bundle.save(tmp_path / "bundle")
    assert files(tmp_path / "bundle") == files(tmp_path / "task")
    written, exported = written_tensors(tmp_path / "task"), bundle.export()
    assert exported.keys() == written.keys()
    for name, tensor in written.items():
        np.testing.assert_array_equal(np.asarray(exported[name]), tensor, err_msg=name, strict=True)


@attending("xla")
def test_a_laya_release_loaded_and_saved_again_states_the_dtype_its_task_computed_in(decide, tmp_path):
    """A Laya task's release states the dtype the task computes in; loaded and saved again, its bundle
    restates it, so the second release loads computing as the task did, where its record dropped it and a
    load took BF16 (EX02's review)."""
    from dew.config.release import Release
    from dew.interop.pretrained import Pretrained

    decide.save_pretrained(tmp_path / "task")
    Pretrained.load(tmp_path / "task").save(tmp_path / "again")
    first, again = Release.load(tmp_path / "task"), Release.load(tmp_path / "again")
    assert first is not None and again is not None and first.task is not None
    assert again.task == first.task


@attending("xla")
def test_a_task_under_lora_saves_its_factors_merged_and_reads_back_the_same(decide, tmp_path):
    """A ModernBERT task whose backbone runs under LoRA, its factors moved off
    zero, saves in Laya's layout with the factors merged into their kernels
    (`Pretrained.bound`): the reloaded plain checkpoint answers every case as
    the adapted task does, the merged sum rounded once into each kernel
    (`assert_same_rounded_answers`), and differently from the task without the
    adapter."""
    from dew.batch import part
    from dew.decision.model import DecisionModel
    from dew.lora import LoRA
    from dew.nn.projections import unpacked
    from dew.objectives.base import joined

    # An adapter binds the model's own tree, the projections a served task packs split back.
    backbone = unpacked(decide.model.backbone, part(decide.variables, "backbone"))
    adapter = LoRA(rank=4, modules=("q_proj", "v_proj")).apply(decide.model.backbone, backbone, key=1)
    moved = jax.tree_util.tree_map_with_path(
        lambda path, leaf: leaf + 0.05 if "lora_B" in jax.tree_util.keystr(path) else leaf, adapter.variables)
    adapted = replace(decide, model=DecisionModel(adapter.model, decide.model.head),
                      variables=joined({"backbone": moved, "head": part(decide.variables, "head")}))

    adapted.save_pretrained(tmp_path)
    again = replace(Decide.from_pretrained(tmp_path), name=decide.name)
    changed = False
    for case, request in CASES.items():
        expected = adapted.systemone(request, details=True)
        assert_same_rounded_answers(again.systemone(request, details=True), expected, case)
        changed |= decide.systemone(request, details=True)["answers"] != expected["answers"]
    assert changed


@attending("xla")
def test_dew_export_writes_a_decision_run_in_the_tasks_own_release(decide, tmp_path):
    """`dew export` writes a decision run through its task's release writer
    (`Decide.save_pretrained`): the run of a step's training over Laya's tiny
    checkpoint exports the files that writer writes for it, byte for byte."""
    import optax

    from dew._cli.main import Export
    from dew.checkpoints import Checkpoints
    from dew.decision import DecisionObjective
    from dew.training.trainer import Trainer

    objective = DecisionObjective(decide)
    data = decision_rows(answered() * 2, 8, answered(), objective=objective.data())
    checkpoints = Checkpoints(str(tmp_path / "run"), keep=1)
    Trainer(objective, optax.adam(1e-3), key=0, checkpoints=checkpoints).fit(
        data, steps=1, log_every=100, checkpoint_every=1, eval_every=100)
    checkpoints.wait()
    assert Export(str(tmp_path / "run"), str(tmp_path / "export")).run_command() == 0
    Decide.from_run(str(tmp_path / "run")).save_pretrained(tmp_path / "release")
    written = sorted(path.relative_to(tmp_path / "export") for path in (tmp_path / "export").rglob("*")
                     if path.is_file())
    assert written == sorted(path.relative_to(tmp_path / "release")
                             for path in (tmp_path / "release").rglob("*") if path.is_file())
    for name in written:
        assert (tmp_path / "export" / name).read_bytes() == (tmp_path / "release" / name).read_bytes(), name


@attending("xla")
def test_a_released_checkpoint_keeps_its_option_budget(decide, tmp_path):
    """A task whose options keep 4 tokens each, not the layout's 48, saves
    that budget and reads it back: the reloaded task answers a question of
    long options as the task does, and the 48-token task answers otherwise."""
    from dew.decision import Choice

    tight = replace(decide, layout=replace(decide.layout, option_tokens=4))
    tight.save_pretrained(tmp_path)
    again = Decide.from_pretrained(tmp_path)
    assert again.layout.option_tokens == 4
    question = {"q": Choice("Which team handles it?", {
        "billing": "invoices, refunds, chargebacks, double charges and any dispute about money taken",
        "technical": "outages, errors, failed logins, slow pages and anything that does not work"})}
    state = "I was charged twice and the second charge bounced my rent."
    expected = tight(state, question)["q"].probabilities
    np.testing.assert_array_equal(again(state, question)["q"].probabilities, expected)
    assert not np.array_equal(decide(state, question)["q"].probabilities, expected)


@attending("xla")
def test_a_released_checkpoint_states_the_layout_its_task_was_trained_with(decide, tmp_path):
    """A task whose layout Laya's config cannot state (a row order, blocks, a framing of the rows as a
    chat) exports and reads back with the layout it was trained with, which the release states beside
    Laya's own files (`dew.config.Release`): Laya's config keeps the window and budgets it states, and a
    release with no such record reads as Laya's file alone does (row 4310)."""
    from dew.decision.layout import Framing, SegmentLayout

    framed = Framing(system="Answer from the state.", prefill="", thinking=False)
    for number, chosen in enumerate(({"order": "state_first"}, {"order": "re_read"}, {"blocks": True},
                                     {"framing": framed, "order": "question_first"})):
        # The layout as the task reads it, a row a question for Laya's head (`SegmentLayout.shared_for`).
        layout = replace(decide, layout=replace(decide.layout, **chosen)).layout
        replace(decide, layout=layout).save_pretrained(tmp_path / str(number))
        again = Decide.from_pretrained(tmp_path / str(number))
        assert again.layout == layout, chosen
        stated = json.loads((tmp_path / str(number) / "rl_agent_config.json").read_text())
        assert stated["max_len"] == layout.max_len and stated["option_tokens"] == layout.option_tokens
        # Laya's readers refuse a layout they would lay out otherwise (row 4599).
        assert stated["option_layout"] not in LAYA_OPTION_LAYOUTS
    (tmp_path / "0" / "dew_release.json").unlink()
    assert Decide.from_pretrained(tmp_path / "0").layout == SegmentLayout.marker_row(
        max_len=decide.layout.max_len, head_max_len=decide.layout.head_max_len,
        option_tokens=decide.layout.option_tokens, parallel=decide.layout.parallel)


@attending("xla")
def test_a_released_checkpoint_states_the_calibration_laya_cannot(decide, tmp_path):
    """A task that abstains below a confidence, or maps its probabilities through a binning, exports with
    that calibration beside Laya's temperatures and answers as it did once read back, where the
    checkpoint refused both (row 4310)."""
    from dew.decision.calibration import Binning

    gated = decide.gated(0.99)
    gated = replace(gated, calibration=replace(gated.calibration, binning=Binning(
        {"choice:3-5": (0.1, 0.5, 0.9), "choice:2": (0.2, 0.8)})))
    gated.save_pretrained(tmp_path)
    # Laya's readers refuse a calibration they would answer otherwise by (row 4599).
    stated = json.loads((tmp_path / "rl_agent_config.json").read_text())
    assert stated["option_layout"] not in LAYA_OPTION_LAYOUTS
    again = replace(Decide.from_pretrained(tmp_path), name=gated.name)
    assert again.calibration.abstention == gated.calibration.abstention
    assert again.calibration.binning == gated.calibration.binning
    # With details, which report whether each answer abstained.
    answers = [again.systemone(request, details=True) for request in CASES.values()]
    assert answers == [gated.systemone(request, details=True) for request in CASES.values()]
    assert answers != [decide.systemone(request, details=True) for request in CASES.values()]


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


@attending("xla")
@pytest.mark.mesh
def test_a_task_whose_weights_span_a_mesh_scores_on_that_mesh(decide):
    """A task whose weights are placed on a mesh of every device scores its examples there, its rows
    split over the mesh's row axes, as a run's validation splits them, rather than handing one device's
    inputs to weights on several: a pass of three rows, the task's budget, is rounded up to a multiple
    of the devices the mesh splits rows over. Each answered question's probabilities as its score
    evaluates them (`Evaluation.run`), and its logits as its calibration reads them (`_scored`), are on
    par from float64 with the task's on one device (check 1), and its metrics are the ones it scores
    there."""
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.training import MeshSpec

    examples = answered()
    mesh = MeshSpec().build(jax.devices())
    task = replace(decide, budget=Budget(rows=3))
    with jax.enable_x64(new_val=True):
        wide = replace(Decide.from_pretrained(TINY, dtype="float64", param_dtype="float64"),
                       budget=task.budget)

    def evaluated(on: Decide) -> np.ndarray:
        found: list = []
        on.score(examples, [Recorded(found)])
        return np.concatenate(found)

    def held_logits(on: Decide) -> np.ndarray:
        return np.concatenate([scored.logits for scored in on._scored(on._held(examples, on._mesh))])

    def spread(variables) -> Decide:
        return replace(task, variables=jax.device_put(variables, NamedSharding(mesh, PartitionSpec())))

    draw = drawn_about(decide.variables)

    @as_given
    def alone(variables) -> np.ndarray:
        return held_logits(replace(task, variables=variables))

    @as_given
    def truth(variables) -> np.ndarray:
        return held_logits(replace(wide, variables=variables))

    assert_as_exact(as_given(lambda variables: held_logits(spread(variables))), alone, draw,
                    "scored on a mesh",
                    seeds=MESH_SEEDS, truth_fn=truth)
    assert_as_exact(as_given(lambda variables: evaluated(spread(variables))),
                    as_given(lambda variables: evaluated(replace(task, variables=variables))), draw,
                    "evaluated on a mesh", seeds=MESH_SEEDS,
                    truth_fn=as_given(lambda variables: evaluated(replace(wide, variables=variables))))
    alone, scores = task.score(examples), spread(decide.variables).score(examples)
    assert set(scores) == set(alone) and all(np.isfinite(value) for value in scores.values())
    assert scores["accuracy"] == alone["accuracy"]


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
def test_runs_that_share_a_head_average_as_the_checkpoints_average_them_and_refit_their_temperatures(
        decide, tmp_path):
    """Runs trained apart from one held head average: the task's weights are the runs' fp32 mean as
    any run's average takes it (`dew.checkpoints.averaged`), each floating leaf float64's mean of the
    two rounded to fp32; the task's weights record every run's step and read, so no one run's
    directory may hold its calibration (`save` refuses), and `calibrate_on` refits it as the average's
    own calibration."""
    from etils import epath

    from dew.checkpoints import averaged

    runs = trained_runs(decide, tmp_path, 2)
    tasks = [Decide.from_run(run) for run in runs]
    two = Decide.averaged(runs)
    # Each task's weights in the model's own tree, its served packing split back (`trained_tree`), as
    # the runs' checkpoints hold them.
    trees = (trained_tree(two.model, two.variables), averaged(runs).variables,
             *(trained_tree(task.model, task.variables) for task in tasks))
    for leaf, general, one, other in zip(*(jax.tree.leaves(tree) for tree in trees), strict=True):
        assert np.array_equal(np.asarray(leaf), np.asarray(general))
        if np.issubdtype(np.asarray(leaf).dtype, np.floating):
            halves = (np.asarray(one, np.float64) + np.asarray(other, np.float64)) / 2
            assert np.array_equal(np.asarray(leaf), halves.astype(np.float32))
    assert two.weights is not None
    assert [entry[0] for entry in two.weights.averaged] == [str(epath.Path(run)) for run in runs]
    assert two.calibration == Calibration()
    with pytest.raises(ValueError):
        two.save(runs[0])
    # Enough held-out answers that every question kind clears its calibration minimum (TYPE_MINIMUM).
    held_out = answered() * 10
    calibrated = Decide.averaged(runs, calibrate_on=held_out)
    assert calibrated.calibration != Calibration()
    assert calibrated.calibration == two.calibrated(held_out).calibration


@attending("xla")
def test_runs_whose_data_hold_other_widths_average_padded_to_the_widest(decide, tmp_path):
    """The options a pass pads to are no part of a run's weights (`DecideSettings.options`): runs whose
    data hold other widths average, the average padding each pass to the widest either recorded."""
    narrow = [Example("a short state", {"q": Choice("Which?", ["one", "two"])}, {"q": "one"})] * 4
    runs = (trained_runs(decide, tmp_path, 1)
            + trained_runs(decide, tmp_path, 1, name="narrow", examples=narrow))
    budgets = [Decide.from_run(run).budget for run in runs]
    assert budgets[0].options is not None and budgets[1].options == 2 < budgets[0].options
    average = Decide.averaged(runs).budget
    assert average.options == budgets[0].options


@attending("xla")
def test_a_run_continued_from_its_runs_release_averages_with_its_start(decide, tmp_path):
    """A run exported as a release (`Decide.save_pretrained`), a run continued from that release and the
    run it started from average as one task's (`Decide.averaged`). transformers writes the release's
    tokenizer files as it holds them, tokenizer.json among them, so their hashes differ from its run's:
    the two are one tokenizer by both written again by this host's transformers (`canonical_files`). The
    hashes alone compared them, and averaging refused a continued run its own start (row 7387)."""
    import hashlib

    start = trained_runs(decide, tmp_path, 1, name="start")[0]
    release = tmp_path / "release"
    Decide.from_run(start).save_pretrained(release)
    folder = next(release.rglob("tokenizer.json")).parent
    held = Decide.from_run(start).tokenizer.pinned
    assert {path: hashlib.sha256((folder / path).read_bytes()).hexdigest() for path in held.files} != dict(
        held.files)
    continued = trained_runs(Decide.from_pretrained(str(release)), tmp_path, 1,
                             name="continued")[0]
    assert Decide.averaged([start, continued]).weights.averaged


@attending("xla")
def test_runs_of_other_task_settings_or_a_single_run_do_not_average(decide, tmp_path):
    """Runs average where their recorded task settings are one task's: a run whose head trained under
    dropout averages with one that trained none, as dropout says how a head trains and not what it
    computes (`head.RUNS`); a run laid out otherwise, or whose head computes in other numbers, does not
    average with the others, the head's field named, nor does a single run. Main refused the dropout."""
    def with_head(**fields):
        return replace(decide, model=replace(decide.model, head=decide.model.head.clone(**fields)))

    runs = trained_runs(decide, tmp_path, 1)
    with pytest.raises(ValueError):
        Decide.averaged(runs)
    dropped = trained_runs(with_head(dropout_rate=0.1), tmp_path, 1, name="dropped")
    assert len(Decide.averaged(runs + dropped).weights.averaged) == 2
    with pytest.raises(ValueError):
        Decide.averaged(runs + trained_runs(with_head(dtype="bfloat16"), tmp_path, 1, name="narrow"))
    other = replace(decide, layout=replace(decide.layout, head_max_len=decide.layout.head_max_len // 2))
    runs += trained_runs(other, tmp_path, 1, name="other")
    with pytest.raises(ValueError):
        Decide.averaged(runs)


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
def test_a_tournaments_rounds_are_asked_from_the_whole_request(decide):
    """Each round of a tournament asks its questions from the request it plays (`Decide.__call__`'s
    `request`), so a row that summarizes its request (`RequestSummary`) summarizes the request the caller
    asked, not the round's own pieces: its answer is the rounds asked so (review of row 4482)."""
    from dew.decision.layout import RequestSummary, Text

    request = CASES["many_options"]
    question = Question.from_wire(request["questions"]["intent"])
    assert isinstance(question, Choice)
    asked = {"intent": question}
    summary = RequestSummary(line="{index}. {name} ({kind}): {instructions}",
                             current="{index}. {name} ({kind}), asked: {instructions}")
    summarized = replace(decide, layout=replace(decide.layout, segments=(summary, Text("\n"),
                                                                          *decide.layout.written)))
    described = dict(zip(question.options, question.descriptions, strict=True))
    # Laya's rule (`Knockout`): groups of at most four, near-equal, the later ones the longer.
    options, parts = list(question.options), -(-len(question.options) // 4)
    groups = [options[part * len(options) // parts:(part + 1) * len(options) // parts]
              for part in range(parts)]
    played = {f"intent/{part}": Choice(question.instructions,
                                       {option: described[option] for option in group})
              for part, group in enumerate(groups)}
    # Each group asked as the request's own question, current in its summary.
    winners = [summarized(request["state"], {"intent": group}, request=asked)["intent"].choice
               for group in played.values()]
    finalists = Choice(question.instructions, {option: described[option] for option in winners})
    final = summarized(request["state"], {"intent": finalists}, request=asked)["intent"]
    answer = summarized.tournament(request["state"], asked, rounds=Knockout(group=4))["intent"]
    assert answer.options == final.options
    assert answer.probabilities.tolist() == final.probabilities.tolist()


def test_options_knocked_out_with_no_probability_share_the_residual_evenly():
    """A knock-out whose knocked-out options all took nothing in their group round shares the residual
    evenly among them, as its rule states (`knockout_combine`; review of row 4483)."""
    from dew.decision.task import _knocked_out

    combined = _knocked_out({"a": 0.75, "b": 0.25}, {"a": 0.5, "b": 0.5, "c": 0.0, "d": 0.0}, 0.01)
    shares = {"a": 0.75 * (1 - 0.01), "b": 0.25 * (1 - 0.01), "c": 0.01 / 2, "d": 0.01 / 2}
    total = sum(shares.values())
    assert combined == {option: share / total for option, share in shares.items()}


@attending("xla")
def test_a_batch_of_requests_takes_no_one_requests_request_images_or_context(decide):
    """A batch of requests, each its own whole request, refuses a `request` of its parts (train 658's
    review, row 4605) and the context of one request, which it would read for none of them; each request's
    context goes in `contexts`, which one request refuses (train 660's review, row 4622; train 666's, row
    4658), and its images in `images`, each request's, which a backbone that reads none refuses as it does
    one request's (row 9061)."""
    from PIL import Image

    request = CASES["many_options"]
    asked = {"intent": Question.from_wire(request["questions"]["intent"])}
    batch = [(request["state"], asked)]
    for given in ({"request": asked}, {"images": [[Image.new("RGB", (8, 8))]]}, {"context": "a context"}):
        with pytest.raises(ValueError):
            decide(batch, **given)
    # One request's context goes in `context`; a batch's `contexts` it would read none of (row 4658).
    with pytest.raises(ValueError):
        decide(request["state"], asked, contexts=["a context"])


COMMIT = "0" * 39 + "1"
"""The commit a test hub cache holds its tokenizer snapshot at."""


def hub_snapshot_of(tokenizer_directory: str, cache: Path, repo: str = "org--tiny") -> Path:
    """A copy of a tokenizer's files as a Hugging Face hub cache holds a snapshot of `repo` (`org--name`):
    `cache/models--<repo>/snapshots/<COMMIT>`."""
    from shutil import copytree

    snapshot = cache / f"models--{repo}" / "snapshots" / COMMIT
    copytree(tokenizer_directory, snapshot)
    return snapshot


def saved_before_runs_held_tokenizers(run: str) -> None:
    """The run's checkpoints as a run saved before runs held their tokenizers wrote them: each step's
    declaration names its tokenizer and states no hashes of its files, and the run holds no copy."""

    def unstated(value):
        match value:
            case dict():
                return {key: unstated(entry) for key, entry in value.items() if key != "tokenizer_files"}
            case list():
                return [unstated(entry) for entry in value]
            case _:
                return value

    for written in Path(run).glob("*/_CHECKPOINT_METADATA"):
        written.write_text(json.dumps(unstated(json.loads(written.read_text()))))
    shutil.rmtree(Path(run) / "tokenizer")


@attending("xla")
def test_a_runs_tokenizer_is_held_in_the_run_and_compared_by_its_files(decide, tmp_path, monkeypatch):
    """A decision run holds its tokenizer's files in the run itself, found by their hashes: served with the
    place it read them from gone and this host's cache fresh, it loads them from the run and answers as it
    did, whether it read them from a hub cache snapshot or from a path relative to where it trained
    (`tokenizer/bpe32k`, a name the run's own folder of tokenizers shares); a run started from it holds its
    own, and answers as it did with the first run gone. Two runs whose one tokenizer stood at different
    places blend, and so do a run saved before runs held their tokenizers and one saved since; a run whose
    vocabulary changed in a file does not. A run recorded its training host's directory, which a start or a
    serve elsewhere handed the hub as a repo id and failed on, and blends of one tokenizer at two paths, or
    of a run that states its tokenizer's files with one that does not, were refused."""
    from dew.data.text import HFTokenizer, tokenizer_for

    def fresh_cache(name: str) -> None:
        monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "caches" / name))

    assert isinstance(decide.tokenizer, HFTokenizer)
    files = decide.tokenizer.pinned.directory
    first = tmp_path / "first-host"
    snapshot = hub_snapshot_of(files, first)
    runs = trained_runs(replace(decide, tokenizer=tokenizer_for(str(snapshot))), tmp_path, 2)
    request = CASES["quickstart"]
    expected = Decide.from_run(runs[0]).systemone(request)
    # Another host: the training host's cache is gone, and so is this host's copy of the run's.
    (first / "models--org--tiny").rename(tmp_path / "moved")
    fresh_cache("served")
    served = Decide.from_run(runs[0])
    assert served.systemone(request) == expected
    started = trained_runs(served, tmp_path, 1, name="started")
    answered = Decide.from_run(started[0]).systemone(request)
    # The run it started from gone: the started run reads its own copy.
    held = Path(runs[0]).rename(tmp_path / "first-run")
    fresh_cache("started")
    assert Decide.from_run(started[0]).systemone(request) == answered
    held.rename(runs[0])
    # A tokenizer read from a path relative to where the run trained, whose folder a run's held copies share.
    monkeypatch.chdir(tmp_path)
    shutil.copytree(files, tmp_path / "tokenizer" / "bpe32k")
    relative = trained_runs(replace(decide, tokenizer=tokenizer_for("tokenizer/bpe32k")), tmp_path, 1,
                            name="relative")
    trained = Decide.from_run(relative[0]).systemone(request)
    monkeypatch.chdir(tmp_path / "caches")
    fresh_cache("relative")
    assert Decide.from_run(relative[0]).systemone(request) == trained
    # A run saved before runs held their tokenizers, which states no hashes, blends with one that does: each
    # is compared by the files it reads.
    earlier = trained_runs(replace(decide, tokenizer=tokenizer_for(files)), tmp_path, 1, name="earlier")
    saved_before_runs_held_tokenizers(earlier[0])
    assert len(Decide.averaged([runs[0], *earlier]).weights.averaged) == 2
    # One tokenizer at other places blends; one whose vocabulary changed does not.
    assert len(Decide.averaged([*runs, *started, *relative]).weights.averaged) == 4
    changed = hub_snapshot_of(files, tmp_path / "second-host", repo="org--changed")
    # Two of its pieces swap their ids: the same pieces, another vocabulary.
    stated = json.loads((changed / "tokenizer.json").read_text())
    vocabulary = stated["model"]["vocab"]
    vocabulary["!"], vocabulary["[MASK]"] = vocabulary["[MASK]"], vocabulary["!"]
    (changed / "tokenizer.json").write_text(json.dumps(stated))
    other = trained_runs(replace(decide, tokenizer=tokenizer_for(str(changed))), tmp_path, 1, name="changed")
    with pytest.raises(ValueError):
        Decide.averaged([runs[0], *other])
