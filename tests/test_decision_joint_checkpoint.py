"""A joint-head release's layout and head against the release's own code, under the float64 rule.

The release and its commit are tests/fixtures/joint_checkpoint/tiny/source.json's,
and tools/joint_checkpoint_reference.py wrote the fixtures from its code."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import lane_environment
import jax
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from interop_support import written_tensors
from model_support import attending
from one_draw import assert_as_exact_as_the_reference
from reference_error import upstream_fixture

from dew.checkpoints import Checkpoints
from dew.data.text import HFTokenizer
from dew.decision import (
    Choice,
    Decide,
    DecisionObjective,
    Encoded,
    Example,
    Noul,
    Question,
    Specials,
    TopProbability,
)
from dew.decision.calibration import softmax
from dew.decision.layout import SegmentLayout
from dew.interop import Pretrained
from dew.nn.kernels import generation
from dew.training.trainer import Trainer

FIXTURES = Path(__file__).parent / "fixtures"
TINY = FIXTURES / "joint_checkpoint" / "tiny"
BACKBONE = FIXTURES / "hf" / "qwen38-dense-tiny"
LAYA_TINY = FIXTURES / "laya" / "tiny"
CASES = json.loads((FIXTURES / "laya" / "cases.json").read_text())


@pytest.fixture(scope="module")
def tokenizer() -> HFTokenizer:
    return HFTokenizer(str(BACKBONE), local_files_only=True)


def laid_out(tokenizer: HFTokenizer) -> dict[str, tuple[dict[str, Question], Encoded]]:
    """Each case's questions and its one joint row."""
    rows = {}
    for case, request in CASES.items():
        questions = {name: Question.from_wire(wire) for name, wire in request["questions"].items()}
        [row] = SegmentLayout.joint_row().rows(tokenizer, Specials.of(tokenizer), request["state"], questions)
        rows[case] = questions, row
    return rows


def joint_logits(decide) -> np.ndarray:
    """Dew's logits of every question the cases lay out, in the fixture's order, each case's pass the
    task's own, as a served request scores it (`Decide.scored`)."""
    found = []
    for request in CASES.values():
        questions = {name: Question.from_wire(wire) for name, wire in request["questions"].items()}
        [row] = decide.layout.rows(decide.tokenizer, decide.specials, request["state"], questions)
        [scores] = decide.scored([row])
        found += [scores[slot, :len(laid.options)] for slot, laid in enumerate(row.questions)]
    return np.concatenate(found)


@attending("xla")
def test_a_joint_release_answers_as_its_own_model(tmp_path):
    """`Decide.from_pretrained` reads a joint-head release, the Qwen 3.5
    backbone with the head beside it. Dew's backbone and head together are
    held to twice the release's own fp32 model's distance from its float64
    run, and `systemone`, with the release's confidence (the top
    probability), gives each option the probability the release's fp32
    logits give it, within the fourth decimal both round to.

    Where the delta rule's selector gives Dew's Gated DeltaNet its port, it
    runs fla's algorithm, one plain fp32 decay prefix per chunk, not the
    release's torch math: there the reference is the same release with HF's
    Qwen 3.5 on fla's own kernels at their default precision (logits_fla.npz,
    tools/joint_checkpoint_reference.py --fla)."""
    for source in [*BACKBONE.iterdir(), TINY / "joint_head_config.json", TINY / "joint_head.safetensors"]:
        (tmp_path / source.name).symlink_to(source.resolve())
    decide = replace(Decide.from_pretrained(tmp_path), confidence=TopProbability())
    layouts = json.loads((TINY / "layouts.json").read_text())
    keys, reference, truth = [], [], []
    with np.load(TINY / "logits.npz") as logits:
        for case, request in CASES.items():
            questions = {name: Question.from_wire(wire) for name, wire in request["questions"].items()}
            [row] = decide.layout.rows(decide.tokenizer, decide.specials, request["state"], questions)
            answers = decide.systemone(request)["answers"]
            for laid, kept in zip(row.questions, layouts[case]["questions"], strict=True):
                key = f"{case}/{laid.name}"
                keys.append(key)
                reference.append(logits[key])
                truth.append(logits[f"{key}/f64"])
                probabilities = softmax(logits[key].astype(np.float64), 1.0)
                expected = dict(zip(kept["option_ids"], probabilities, strict=True))
                answer = answers[laid.name]
                given = ({"true": answer["noul"]} if answer["type"] == "noul" else answer["probabilities"])
                for option, value in given.items():
                    assert abs(value - expected[option]) <= 1e-4, (case, laid.name, option)
                if answer["type"] != "noul":
                    assert answer["confidence"] == max(given.values())
    with generation.routes() as taken:
        found = joint_logits(decide)
    kernels = {route.kernel for route in taken if route.choice == generation.Choice.GATED_DELTA_RULE}
    assert len(kernels) == 1, kernels
    # Where the delta rule's selector gave its layers the port (`GATED_DELTA`), the reference is fla's own
    # kernels at their default precision, as the port multiplies.
    if kernels == {"fla"}:
        on_fla = upstream_fixture(TINY / "logits_fla.npz")
        reference = [on_fla[key] for key in keys]
    assert_as_exact_as_the_reference(found, np.concatenate(reference), np.concatenate(truth),
                                     "the joint head over Dew's Qwen 3.5")


def released(kind: str, directory: Path) -> Path:
    """A release of each decision format laid out at `directory`: the joint head beside its Qwen 3.5
    backbone, a slot-and-pointer head (`readout_head.pt`) or the tied label readout (`slot_lm`) beside the
    same backbone, or Laya's tiny checkpoint."""
    if kind == "laya":
        return LAYA_TINY
    from test_slot_sources import slot_release

    if kind in ("slot", "slot_lm"):
        source, _ = slot_release(directory, "head" if kind == "slot" else "slot_lm")
        return source
    directory.mkdir()
    for source in [*BACKBONE.iterdir(), TINY / "joint_head_config.json", TINY / "joint_head.safetensors"]:
        (directory / source.name).symlink_to(source.resolve())
    return directory


@attending("xla")
@pytest.mark.parametrize("kind", ["joint", "slot", "slot_lm", "laya"])
def test_a_decision_release_exports_every_tensor_it_saves(tmp_path, kind):
    """A release's `export` is every tensor its `save` writes, the readout's beside the backbone's, by
    its name in the release's files, so a weight push (`NCCLPush`) sends the whole task, where an
    inherited export once gave the backbone's tensors alone; `backbone` exports the backbone alone,
    the saved backbone's tensors."""
    bundle = Pretrained.load(released(kind, tmp_path / "release"), dtype="float32")
    exported = bundle.export()
    bundle.save(tmp_path / "saved")
    written = written_tensors(tmp_path / "saved")
    assert exported.keys() == written.keys()
    for name, tensor in written.items():
        np.testing.assert_array_equal(np.asarray(exported[name]), tensor, err_msg=name, strict=True)
    if kind != "laya":
        backbone = bundle.backbone()
        assert not hasattr(backbone, "head_variables")
        backbone.save(tmp_path / "backbone")
        alone = written_tensors(tmp_path / "backbone")
        # The tied label readout reads the backbone's own head and adds no tensor of its own.
        assert alone.keys() <= exported.keys() and (alone.keys() == exported.keys()) == (kind == "slot_lm")
        for name, tensor in backbone.export().items():
            np.testing.assert_array_equal(alone[name], np.asarray(tensor), err_msg=name, strict=True)


@pytest.fixture(scope="module")
@attending("xla")
def joint_runs(tmp_path_factory):
    """A joint-head release's runs (1505): its Qwen 3.5 backbone, joint head and layout trained together
    on rows of several questions, two steps, and a run of the first step alone, the two-step run's
    directory holding its first step as the run left it there, its step compiled once for both. Built once
    for the module's two tests of them."""
    with pytest.MonkeyPatch.context() as patch:
        # The module's own rung records, data and Hub caches, as each test's (`own_settings`).
        lane_environment.per_test_settings(patch, tmp_path_factory.mktemp)
        return _joint_runs(tmp_path_factory.mktemp("joint"))


def _joint_runs(tmp_path):
    """`joint_runs` built under `tmp_path`."""
    release = tmp_path / "release"
    release.mkdir()
    for source in [*BACKBONE.iterdir(), TINY / "joint_head_config.json", TINY / "joint_head.safetensors"]:
        (release / source.name).symlink_to(source.resolve())
    team = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})
    urgent = Noul("Is it urgent?")
    answered = (("charged twice", "billing", "true"), ("site is down", "technical", "true"),
                ("how much is pro", "sales", "false"), ("refund please", "billing", "false"))
    examples = [Example(state, {"team": team, "urgent": urgent}, {"team": label, "urgent": hurry})
                for state, label, hurry in answered * 2]
    # Training pads every row to the layout's max_len, which holds every row whole; the release serves up
    # to 16384. The runs score no split, which nothing here reads.
    objective = DecisionObjective(Decide.from_pretrained(release, param_dtype="float32"),
                                  layout=SegmentLayout.joint_row(max_len=768))
    data = decision_rows(examples, 8, objective=objective.data())
    start = jax.jit(objective.init)(jax.random.key(0))
    runs = [tmp_path / "run0", tmp_path / "run1"]
    checkpoints = Checkpoints(str(runs[0]), keep=2)
    state = Trainer(objective, optax.adam(1e-3), key=0, checkpoints=checkpoints).fit(
        data, steps=2, log_every=100, checkpoint_every=1)
    checkpoints.wait()
    shutil.copytree(runs[0], runs[1])
    shutil.rmtree(Checkpoints(str(runs[1])).path(2))
    return {"objective": objective, "data": data, "start": start, "state": state,
            "runs": [str(run) for run in runs], "examples": examples,
            "asked": {"team": team, "urgent": urgent}, "directory": tmp_path}
