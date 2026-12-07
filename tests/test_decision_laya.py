"""dew.decision against Laya's own code (NandhaKishorM/laya a4a8921), under the float64 rule."""

import functools
import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from model_support import attending
from reference_error import GateFailure, Inconclusive, as_given, assert_as_exact, indexed_recording, recording

from dew.decision import Decide, DecisionInputs, Encoded, Question
from dew.decision.model import DecisionModel

FIXTURES = Path(__file__).parent / "fixtures" / "laya"
TINY = FIXTURES / "tiny"


def cases() -> dict:
    return json.loads((FIXTURES / "cases.json").read_text())


def rows(checkpoint: Decide, *, parallel: bool):
    """Every question of every case, laid out by Dew, keyed as the fixture keys them."""
    # The release's layout, its budgets as it states them, in each option order.
    layout = replace(checkpoint.layout, parallel=parallel)
    name = "parallel" if parallel else "sequential"
    for case, request in cases().items():
        state = layout.state(checkpoint.tokenizer, checkpoint.specials, request["state"])
        for qid, wire in request["questions"].items():
            question = Question.from_wire(wire)
            encoded = layout.encode(checkpoint.tokenizer, checkpoint.specials, question, state,
                                    conversation=isinstance(request["state"], list))
            yield f"{name}/{case}/{qid}", question, encoded


@pytest.mark.compiles_at_run(reason="lays out tokens on the host, no check-1 site")
@pytest.mark.parametrize("parallel", [False, True])
def test_the_marker_layout_lays_out_what_laya_does(parallel):
    """Token for token, marker for marker: instructions cut to the option
    budget, options cut evenly past it, a conversation keeping its end, the
    marker text cut out of what the caller wrote, and the parallel positions."""
    checkpoint = tiny()
    expected = json.loads((TINY / "layouts.json").read_text())
    for key, _, encoded in rows(checkpoint, parallel=parallel):
        assert list(encoded.tokens) == expected[key]["ids"], key
        assert markers(encoded) == expected[key]["markers"], key
        if parallel:
            assert list(encoded.positions or ()) == expected[key]["positions"], key
            assert list(encoded.slots or ()) == expected[key]["slots"], key


def markers(encoded: Encoded) -> list[int]:
    """The marker of each option of the row's one question."""
    return [start for start, _ in encoded.questions[0].options]


FIXTURE = TINY / "seeds.npz"
SLIP_SEEDS = 16
"""The seeds the rule's negative proof draws: a slip needs only the seeds that decide it, and fewer than that
raise Inconclusive, which the proof refuses; 8 decide it on armada (row 6429), 16 hold it with room."""
OUTPUTS = ("sequential", "parallel")
"""The leaves `dew` gives: every question's option logits of every case in key order, by layout."""


@functools.cache
def tiny() -> Decide:
    """The tiny checkpoint, loaded once on the host however its first caller runs: before any check-1 site, or
    within a draw's traced program, where a load would read its arrays as tracers (row 8058)."""
    with jax.ensure_compile_time_eval(), ahead_on_the_host(wherever=True):
        return Decide.from_pretrained(TINY)


@functools.cache
def laid(parallel: bool) -> tuple[DecisionInputs, ...]:
    """Each question of every case collated alone, as Laya runs them, in key order, on the host: a
    traced `dew` reads them as constants."""
    checkpoint = tiny()
    with jax.ensure_compile_time_eval():
        return tuple(jax.tree.map(np.asarray, DecisionInputs.collate([encoded], checkpoint.specials.pad))
                     for _, _, encoded in sorted(rows(checkpoint, parallel=parallel), key=lambda row: row[0]))


def draw(seed: int) -> dict[str, np.ndarray]:
    """A seed's weights for the tiny checkpoint's model: kernels and embeddings at their initializer's
    scale, norms' scales about one and biases off zero, under Dew's paths (`dew.`) and Laya's names
    (`param.`, its release's: `PretrainedDecision.export`), the requests the fixture's cases."""
    from flax.traverse_util import flatten_dict, unflatten_dict

    from dew.decision.sources import PretrainedDecision

    rng = np.random.default_rng([1557, 7, seed])
    checkpoint = tiny()
    drawn = {}
    for path, value in flatten_dict(checkpoint.variables).items():
        shape = np.shape(value)
        if path[-1] == "scale":
            leaf = rng.normal(1.0, 0.3, shape)
        elif path[-1] == "bias":
            leaf = rng.normal(0.0, 0.3, shape)
        else:
            leaf = rng.normal(0.0, 1.0, shape) / np.sqrt(np.prod(shape[:-1]))
        drawn[path] = leaf.astype(np.float32)
    tensors = PretrainedDecision.of(replace(checkpoint, variables=unflatten_dict(drawn))).export()
    return {**{f"dew.{'/'.join(path)}": value for path, value in drawn.items()},
            **{f"param.{name}": np.asarray(tensors[name], np.float32) for name in tensors}}


def model_at(dtype) -> DecisionModel:
    """The tiny checkpoint's model computing in `dtype`, its backbone's and head's."""
    model = tiny().model
    if dtype == jnp.float32:
        return model
    return DecisionModel(model.backbone.clone(dtype=dtype), model.head.clone(dtype=dtype))


def variables_of(dtype, inputs) -> dict:
    from flax.traverse_util import unflatten_dict

    return unflatten_dict({tuple(key.removeprefix("dew.").split("/")): jnp.asarray(value, dtype)
                           for key, value in inputs.items() if key.startswith("dew.")})


def dew(dtype, inputs, *, typed: bool = True) -> dict:
    """Dew's option logits at `dtype` under a draw's weights, each question alone (`laid`); `typed`
    False drops the question type, the one place a choice and a noul differ in the head."""
    model, variables = model_at(dtype), variables_of(dtype, inputs)

    def scored(row):
        row = row if typed else replace(row, kinds=jnp.zeros_like(row.kinds))
        return model.logits(variables, row)[0, 0]
    return {layout: jnp.concatenate([scored(row) for row in laid(layout == "parallel")])
            for layout in OUTPUTS}


@attending("xla")
def test_the_rule_catches_a_head_that_ignores_the_question_type():
    """The type embedding is the only place a choice and a noul differ in
    the head; dropping it moves the logits past the rule: check 1 decides
    against it, the truth the typed head's own float64 run."""
    drawn, reference, truth = indexed_recording(recording(FIXTURE), "laya", SLIP_SEEDS, inputs_of=draw,
                                                truth_fn=jax.jit(lambda inputs: dew(jnp.float64, inputs)))
    untyped = jax.jit(lambda inputs: dew(jnp.float32, inputs, typed=False))
    with pytest.raises(GateFailure) as failed:
        assert_as_exact(as_given(lambda index, inputs: untyped(inputs)), reference, drawn,
                        "logits without the question type", seeds=SLIP_SEEDS, truth_fn=truth)
    assert not isinstance(failed.value, Inconclusive)


def test_a_task_whose_backbone_is_partly_frozen_releases_its_frozen_weights_too(tmp_path):
    """A task whose backbone holds some of its weights frozen and no adapter (`dew.batch.freeze`, its token
    table and first layer `FROZEN`), as a decision run's partly frozen backbone leaves it, releases every
    tensor the task holding them all unsplit releases, each alike (`PretrainedDecision.export`), and its
    saved release, loaded as stored, releases them again alike (row 15718's review: a bundle keeps the
    task's split, and the writer, which reads each weight by its route under `params`, left the frozen ones
    out)."""
    from flax.traverse_util import flatten_dict

    from dew.batch import FROZEN, freeze
    from dew.decision.sources import PretrainedDecision
    from dew.interop import Pretrained

    checkpoint = tiny()
    frozen = {name for name in checkpoint.variables["params"]["backbone"] if "embed" in name} | {"layers_0"}
    split = freeze(checkpoint.variables, lambda path: not frozen & set(map(str, path)))
    assert flatten_dict(dict(split[FROZEN]["backbone"]))
    whole = PretrainedDecision.of(checkpoint).export()
    released = PretrainedDecision.of(replace(checkpoint, variables=split))
    released.save(tmp_path / "released")
    reloaded = Pretrained.load(tmp_path / "released", param_dtype="auto")
    for tensors in (released.export(), reloaded.export()):
        assert set(tensors) == set(whole)
        for name, tensor in whole.items():
            np.testing.assert_array_equal(np.asarray(tensors[name]), np.asarray(tensor), err_msg=name)


def logits(checkpoint: Decide, *, parallel: bool) -> dict[str, np.ndarray]:
    """Each question's option logits, one row per question as Laya runs them."""
    found = {}
    for key, _, encoded in rows(checkpoint, parallel=parallel):
        inputs = DecisionInputs.collate([encoded], checkpoint.specials.pad)
        found[key] = np.asarray(checkpoint.model.logits(checkpoint.variables, inputs))[0, 0]
    return found
