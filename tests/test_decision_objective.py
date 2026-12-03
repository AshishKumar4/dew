"""`DecisionObjective`: proper scoring rules, metrics, row encoding, and training through LoRA."""

import itertools
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from decision_support import decision_rows
from flax import linen as nn
from model_support import attending

from dew.artifacts import Decisions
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


def decisions(tops, correct):
    """Two-option questions, one per row and a second unanswered one beside it,
    whose top probability is `tops` and whose label is right where `correct`."""
    tops = np.asarray(tops)
    probabilities = np.stack([np.stack([tops, 1 - tops], axis=1), np.full((len(tops), 2), 0.5)], axis=1)
    labels = np.stack([np.where(correct, 0, 1), np.ones(len(tops), int)], axis=1)
    scored = np.stack([np.ones(len(tops), bool), np.zeros(len(tops), bool)], axis=1)
    return Decisions(probabilities=probabilities, options=np.ones((len(tops), 2, 2), bool),
                     labels=labels, targets=np.eye(2)[labels], ordinal=np.zeros((len(tops), 2), bool),
                     scored=scored)


TOKENIZER = ByteTokenizer()
SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
LAYOUT = SegmentLayout.state_first_row(max_len=96, head_max_len=48, option_tokens=8)
INTENT = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})
EXAMPLES = [Example(state, {"team": INTENT}, {"team": label})
            for state, label in (("charged twice", "billing"), ("site is down", "technical"),
                                 ("how much is pro", "sales"), ("refund please", "billing"),
                                 ("error 500", "technical"), ("upgrade cost", "sales"),
                                 ("double charge", "billing"), ("cannot log in", "technical"))]


def drawn_variables(objective: DecisionObjective):
    """A draw of the objective's variables a seed, by one compiled init: the gate's draw."""
    init = jax.jit(objective.init)
    return lambda seed: (nn.unbox(init(jax.random.key(seed))),)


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


class NativeEncoder(nn.Module):
    """A Linen encoder as one writes it with no Dew contract in mind: its `__call__` gives its final states
    `[B, S, features]`, each token's own, and it names no `hidden_states`."""

    @nn.compact
    def __call__(self, tokens, *, train=False, **fields):
        return nn.Dense(16)(jnp.tanh(nn.Embed(256, 16)(tokens)))


def leaves(tree, *path):
    for name in path:
        tree = tree[name]
    return jax.tree.leaves(tree)


def saved_and_reloaded(task, run):
    """`task`'s decision objective, the task one checkpointed step over EXAMPLES trains, and that task
    as `Decide.from_run` reads it back from the run directory `run`."""
    objective = DecisionObjective(task)
    checkpoints = Checkpoints(str(run), keep=1)
    state = Trainer(objective, optax.adam(1e-3), key=0, checkpoints=checkpoints).fit(
        decision_rows(EXAMPLES, 8, objective=objective.data()), steps=1, log_every=100, checkpoint_every=1)
    checkpoints.wait()
    return objective, objective.pipeline(state), Decide.from_run(str(run))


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
