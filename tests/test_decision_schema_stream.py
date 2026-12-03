"""A joint row whose schema is read as its context (`Schema(stream="context")`): the schema leaves the
row for its context, the backbone reads it in a pass of its own with its own weights, its
cross-attention layers read that pass beside the row, and the head pools the questions and options
from it (`dew.nn.cross_attention.encode_context`), the row's memory and readout its own. The pass is counted
in the run's work, and the task serves the same way."""

import dataclasses
import itertools
from pathlib import Path

import pytest
from model_support import attending

from dew.data.text import ByteTokenizer
from dew.decision import Choice, Example, Noul, Schema, State, Text
from dew.decision.head import JointSchemaHead
from dew.decision.layout import SegmentLayout, Specials
from dew.decision.model import DecisionModel
from dew.decision.objective import DecisionObjective
from dew.interop import Pretrained
from dew.nn.cross_attention import CrossAttention

pytestmark = pytest.mark.mesh

LLAMA = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
TOKENIZER = ByteTokenizer()
LAYOUT = SegmentLayout.joint_row(max_len=256, segments=(Text("STATE:\n"), State(), Schema(stream="context"),
                                                        Text("\n")))
QUESTION = {"pick": Choice("Which one?", ["a", "b", "c"])}
QUESTIONS = {"pick": Choice("Which one?", ["a", "b", "c"]), "holds": Noul("Does it hold?"),
             "close": Choice("Which letter is closest to it?", ["x", "y"])}
"""Three questions, whose schema runs far past the short row of its state."""
ROWS = [("one two three", "a"), ("four five", "b"), ("six seven eight nine", "c"), ("ten eleven", "a")] * 4


def read_in_context(length: int = 768, head=None, segments: int | None = 16, max_len: int = 256,
                    context_window: int | None = None) -> DecisionObjective:
    """A decision over the tiny Llama with fresh cross-attention before its layers, its rows' schemas
    read as their contexts, up to `length` tokens, at most `segments` rows of `max_len` a window and
    `context_window` tokens of their contexts."""
    source = Pretrained.load(LLAMA, dtype="float32", max_seq_len=1024)
    crossed = source.with_cross_attention(CrossAttention((0, 1), length), key=0)
    width, _ = DecisionModel.head_size(crossed.model)
    head = head or JointSchemaHead(width, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
    layout = dataclasses.replace(LAYOUT, max_len=max_len)
    return DecisionObjective(crossed, tokenizer=TOKENIZER, specials=SPECIALS, layout=layout, head=head,
                             segments=segments, context_window=context_window)


LABELS = {"a": {"holds": "true", "close": "x"}, "b": {"holds": "false", "close": "y"},
          "c": {"holds": "true", "close": "y"}}
SCHEMAS = (QUESTIONS, {"pick": QUESTIONS["pick"]},
           {"close": Choice("Which letter is closest to it?", ["x", "y", "z", "w"]),
            "holds": QUESTIONS["holds"]})
"""Schemas of other questions, options and lengths, which rows in turn ask."""


def labelled() -> list[Example]:
    """`ROWS`, each asked the questions of a schema of `SCHEMAS` in turn, each answered."""
    return [Example(state, schema, {name: answer for name, answer in {"pick": label, **LABELS[label]}.items()
                                    if name in schema})
            for (state, label), schema in zip(ROWS, itertools.cycle(SCHEMAS))]


def text(tokens) -> str:
    return TOKENIZER.decode(list(tokens))


PACKED_SCHEMA_SEEDS = 128
"""Check 1's declared seeds for packed rows reading their own schemas against each row alone, sized
paired (`seeds_for` with the packed windows as `dew_fn`, 2026-10-28 on armada). The check reads 128
draws of windows of 1,024 tokens beside 2,048 of contexts, 1,004 s on a CI core, so CI's map tasks draw
them eight a task (`check1_shards`, row 3907)."""


# PACKED_SCHEMA_SEEDS, as literal counts, which the plan reads from the source (tools/armada/ci.py `sites`).
@attending("reference")
@pytest.mark.check1_shards(seeds=128, per_task=8)
def test_packed_rows_decide_each_schema_in_context_as_each_row_alone():
    """Rows whose schemas are their contexts, packed several a window, decide each row's options as the
    row does in a window of its own, through the unmodified objective, its cross-attention open (every
    gate 1): each row's head pools its own schema's questions and options from the window's contexts
    and reads its own state, the real options' logits on par from float64 (check 1, over drawn
    parameters)."""
    from test_decision_context import assert_packed_as_alone

    packed, alone = (read_in_context(segments=most, max_len=1024, context_window=2048) for most in (3, 1))
    assert_packed_as_alone(packed, alone, labelled()[:8], "packed schemas in context", PACKED_SCHEMA_SEEDS)
