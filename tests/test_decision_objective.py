"""`DecisionObjective`: proper scoring rules, metrics, row encoding, and training through LoRA."""

import itertools
from dataclasses import replace
from pathlib import Path

import numpy as np
import optax
import pytest
from decision_support import decision_rows
from model_support import attending

from dew.checkpoints import Checkpoints
from dew.data.dataset import DataPartition
from dew.data.text import ByteTokenizer
from dew.decision import (
    Brier,
    Choice,
    Decide,
    DecisionObjective,
    Example,
    LogLoss,
    Noul,
    RankedProbability,
    Specials,
    Spherical,
)
from dew.decision.layout import SegmentLayout
from dew.decision.task import usage_of
from dew.nn.backbones.causal_transformer import CausalTransformer
from dew.training.trainer import Trainer

FIXTURES = Path(__file__).parent / "fixtures" / "laya"
RULES = [LogLoss(), Brier(), Spherical(), RankedProbability()]


TOKENIZER = ByteTokenizer()
SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
LAYOUT = SegmentLayout.state_first_row(max_len=96, head_max_len=48, option_tokens=8)
INTENT = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})
EXAMPLES = [Example(state, {"team": INTENT}, {"team": label})
            for state, label in (("charged twice", "billing"), ("site is down", "technical"),
                                 ("how much is pro", "sales"), ("refund please", "billing"),
                                 ("error 500", "technical"), ("upgrade cost", "sales"),
                                 ("double charge", "billing"), ("cannot log in", "technical"))]


@attending("xla")
def test_a_training_read_of_rows_past_half_a_window_declares_one_document_a_window():
    """A decision run's training read in memory, its rows drawn by its layout's encoding after it holds them,
    declares from the fewest tokens that encoding lays each row out to (`LayoutRows.shortest`) the most
    documents a window holds: one, for rows longer than half a window, where it declared the objective's cap
    and the step read its windows packed (row 5916); its windows hold no more."""
    layout = replace(LAYOUT, max_len=192)
    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=layout.max_len), tokenizer=TOKENIZER,
                                  specials=SPECIALS, layout=layout)
    long = [replace(example, state=f"{example.state} " + "x" * 120) for example in EXAMPLES]
    opened = decision_rows(long, 4, objective=objective.data()).train(DataPartition())
    try:
        read = list(itertools.islice(opened, 2))
    finally:
        opened.close()
    assert objective.bounds.segments > 1 and {batch["tokens_bound"].max_segments for batch in read} == {1}
    assert all(int(np.asarray(batch["segments"]).max()) == 1 for batch in read)


HELD = [Example(f"{index}" if index % 3 == 0 else f"{index} " + "x" * (12 + index),
                {"team": INTENT, "urgent": Noul("Is it urgent?")},
                {"team": ("billing", "technical", "sales")[index // 3 % 3]}
                | ({"urgent": "true" if index // 4 % 2 else "false"} if index % 4 == 0 else {}))
        for index in range(18)]
"""Distinct states and question rows, some requests answering both questions and others just one."""


def tiny_backbone() -> CausalTransformer:
    return CausalTransformer(vocab_size=256, emb_features=32, num_layers=2, num_heads=2, mlp_features=48,
                             max_seq_len=128)


def test_a_looped_backbone_is_found_where_its_run_stores_it_trained_or_frozen_whole():
    """A decision objective's looped backbone (`DecisionObjective.looped`, the tree a plan prices its gathered
    copy over) is found where its run stores it, under `backbone` (`narrow.stored_root`), whether it trains or
    a head-only run holds it frozen whole: where its lookup tables' declarations are read, so a split table is
    priced as read in place, not as a whole copy."""
    import flax.linen as nn
    import jax

    from dew.batch import FROZEN, freeze
    from dew.nn.backbones.decoder_stack import Loop
    from dew.training.narrow import stored_root

    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=LAYOUT.max_len, loop=Loop(2)),
                                  tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT)
    variables = nn.unbox(objective.init(jax.random.key(0)))
    head_only = freeze(variables, lambda path: path[1] == "head")
    assert "backbone" not in head_only["params"]
    for held, collection in ((variables, "params"), (head_only, FROZEN)):
        looped = objective.looped(held)
        assert looped is not None and collection in looped[1]
        assert stored_root(held[collection], looped[1][collection]) == ("backbone",)


@attending("xla")
def test_a_saved_one_question_head_refuses_multi_question_requests(tmp_path):
    """A joint layout may train and batch many one-question rows, but neither the live
    nor the saved task may read several question types as one question's embedding."""
    from dew.decision import DecisionHead, Score

    layout = SegmentLayout.joint_row(max_len=1024)
    pick = Choice("x", ["0", "1"])
    examples = [Example(state, {"q0": pick}, {"q0": label})
                for state, label in (("first", "0"), ("second", "1"))]
    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=layout.max_len), tokenizer=TOKENIZER,
                                  specials=SPECIALS, layout=layout, head=DecisionHead(32, layers=1),
                                  shuffle_options=False)
    data = decision_rows(examples, 8, examples, objective=objective.data())
    (batch,) = list(data.val(DataPartition()))
    assert int(np.asarray(batch["segments"]).max()) == 2
    checkpoints = Checkpoints(str(tmp_path), keep=1)
    state = Trainer(objective, optax.adam(1e-3), key=0, checkpoints=checkpoints).fit(
        data, steps=1, log_every=100, checkpoint_every=1)
    checkpoints.wait()
    live, reloaded = objective.pipeline(state), Decide.from_run(str(tmp_path))
    requests = [(example.state, example.questions) for example in examples]
    first, second = live(requests), reloaded(requests)
    usages = [[usage_of(rows) for rows in task.rows(requests)] for task in (live, reloaded)]
    # Each task is asked at one pass's shapes at a time: a pass of one row and a pass of two run
    # different shapes, whose matmuls a GPU computes with kernels it picks by shape, so a request
    # alone and the same request batched part by rounding (1.5e-7 on an A100), while a row's
    # logits in a pass do not depend on the other rows in it.
    for request, answer, again, usage, restored_usage in zip(requests, first, second, *usages, strict=True):
        np.testing.assert_array_equal(answer["q0"].probabilities, again["q0"].probabilities)
        np.testing.assert_array_equal(live(*request)["q0"].probabilities,
                                      reloaded(*request)["q0"].probabilities)
        assert usage == restored_usage
    score = Score("rate", ["low", "high"])
    for task in (live, reloaded):
        for questions in ({"pick": pick, "score": score}, {"score": score, "flag": Noul("x")}):
            with pytest.raises(ValueError):
                task("first", questions)
