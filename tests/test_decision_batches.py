"""`Decide.systemone` over a list of request bodies: each answered as it is alone, its rows scored with
the others', a refusal its own body's."""

import dataclasses
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from model_support import attending
from PIL import Image
from reference_error import as_given, assert_as_exact, widened, without_ynn

from dew.decision import Decide
from dew.decision.images import Images
from dew.decision.inputs import DecisionInputs
from dew.decision.model import DecisionModel
from dew.decision.questions import ChoiceAnswer, Question

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "tests" / "fixtures"
LAYA = FIXTURES / "laya" / "tiny"
CASES = json.loads((FIXTURES / "laya" / "cases.json").read_text())

DISCRETE = ("type", "choice", "legend", "abstained")
"""A wire answer's fields a padded batch cannot move: its kind, its argmax option, its legend and its
abstention. Its probabilities, confidence, noul and score are continuous, held at the logits they are
rounded from, scored after another body's as a server's pass scores them, alike to the bit whatever that
body says (tests/test_slot_sources.py's `assert_batch_mates_move_no_bit`)."""

MARGIN = 1e-3
"""The least gap a case admits between an answer's two likeliest options where its choice is held
exactly: far past float32's rounding of a probability, so a batch and a lone body agree on it."""

@pytest.fixture(scope="module")
@attending("xla")
def decide() -> Decide:
    return Decide.from_pretrained(LAYA)


def discrete(response: dict) -> dict:
    """A response's answers by their `DISCRETE` fields, and its usage."""
    return {"answers": {name: {field: answer[field] for field in DISCRETE if field in answer}
                        for name, answer in response["answers"].items()},
            "usage": response["usage"], "model": response["model"]}


def clear(decide: Decide, request: dict) -> bool:
    """Whether every choice of `request`, alone, holds its two likeliest options `MARGIN` apart."""
    questions = {name: Question.from_wire(wire) for name, wire in request["questions"].items()}
    [answers] = decide([(request["state"], questions)])
    gaps = [np.diff(np.sort(answer.probabilities)[-2:])[0] for answer in answers.values()
            if isinstance(answer, ChoiceAnswer) and len(answer.probabilities) > 1]
    return all(float(gap) > MARGIN for gap in gaps)


IMAGE_SEEDS = 8
"""Check 1's declared seeds for two requests of images joined in one pass, sized by `seeds_for` over draws
of one row length (8, 2026-10-29)."""


def joint_release(directory: Path) -> tuple[Decide, list[Image.Image]]:
    """The joint checkpoint's head over a tiny Qwen vision backbone, linked into `directory` and loaded, and
    two images of one size."""
    release = FIXTURES / "joint_checkpoint" / "tiny"
    backbone = FIXTURES / "hf" / "qwen38-dense-tiny"
    for source in [*backbone.iterdir(), release / "joint_head_config.json",
                   release / "joint_head.safetensors"]:
        (directory / source.name).symlink_to(source.resolve())
    return Decide.from_pretrained(directory), [
        Image.fromarray(array) for array in np.load(backbone / "images.npy")][:2]


@attending("xla")
def test_an_image_pass_compiles_ahead_with_no_array_sent_to_a_device(tmp_path):
    """A server's warm-up over a request with an image (`WireScoring.compile_passes`) lowers over the shapes
    of its rows and its pixels, laid out on the host: neither is sent to a device, which a pass compiled for
    devices this process does not hold could not do."""
    decide, pictures = joint_release(tmp_path)
    task, variables = decide.scoring()
    plan = task.planned()
    rows = task.admit({**CASES["quickstart"], "images": pictures[:1]}).rows
    assert all(plan.add(row) for row in rows)
    with jax.transfer_guard_host_to_device("disallow_explicit"):
        assert task.compile_passes(variables, [plan.final(rows)])


@attending("xla")
def test_two_requests_of_alike_images_join_one_pass_each_scored_as_alone(tmp_path):
    """Two requests of one state, each with its own image of one size, are rows as long as each other
    of alike images, so they join one pass (`WireScoring.fits`, `Images.joined`); each row's every
    logit is on par from float64 with its pass alone (check 1), so each row reads its own image."""

    from dew.nn.multimodal import MultimodalTransformer

    decide, pictures = joint_release(tmp_path)
    words = ["one", "two", "three", "four", "five", "six", "seven", "eight"]
    task, variables = decide.scoring()

    def rows_of(reading, seed):
        # A drawn order of the same words, each after a space: every draw's rows are as long, so each arm
        # compiles its pass once.
        rng = np.random.default_rng([0x1A6E, int(seed)])
        state = "words: " + " ".join(rng.permutation(words))
        return [row for picture in pictures
                for row in reading.admit({**CASES["quickstart"], "state": state, "images": [picture]}).rows]

    plan = task.planned()
    assert all(plan.add(row) for row in rows_of(task, 0))
    assert len({len(row.encoded.tokens) for seed in range(IMAGE_SEEDS) for row in rows_of(task, seed)}) == 1

    forwards = {}

    def joined(reading, held, rows):
        """One pass over `rows` of images (`Images.joined`), its model compiled without YNNPACK's fusions:
        both arms are Dew's."""
        decide = reading.decide
        key = id(decide.model)
        if key not in forwards:
            forwards[key] = without_ynn(decide.model.logits)
        forward = forwards[key]
        encoded = [row.encoded for row in rows]
        inputs = DecisionInputs.collate(encoded, decide.specials.pad)
        scores = np.asarray(forward(held, inputs, media=Images.joined(
            decide.processor, [(row.encoded, row.media) for row in rows])))
        return [scores[index, :len(row.questions)] for index, row in enumerate(encoded)]

    def scored(reading, held, seed, *, together: bool) -> np.ndarray:
        rows = rows_of(reading, seed)
        outputs = joined(reading, held, rows) if together else [
            output for row in rows for output in joined(reading, held, [row])]
        # Each question's real options' logits, its row's slots past them being no option's.
        return np.concatenate([np.asarray(output)[slot, :len(laid.order)]
                               for row, output in zip(rows, outputs, strict=True)
                               for slot, laid in enumerate(row.encoded.questions)])

    wide = {}

    @as_given
    def truth(seed):
        with jax.enable_x64(new_val=True):
            if "task" not in wide:
                language = decide.model.backbone
                assert isinstance(language, MultimodalTransformer)
                exact = language.clone(dtype=jnp.float64,
                                       language_model=language.language_model.clone(dtype=jnp.float64))
                wide["task"] = dataclasses.replace(
                    decide, model=DecisionModel(exact, decide.model.head.clone(dtype=jnp.float64)),
                    variables=widened(decide.variables)).scoring()
            reading, held = wide["task"]
            return scored(reading, held, seed, together=False)

    assert_as_exact(as_given(lambda seed: scored(task, variables, seed, together=True)),
                    as_given(lambda seed: scored(task, variables, seed, together=False)),
                    lambda seed: (np.int64(seed),), "two requests of images in one pass", seeds=IMAGE_SEEDS,
                    truth_fn=truth)
