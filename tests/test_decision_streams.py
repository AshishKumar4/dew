"""A row whose question is read apart from its own tokens: in a stream of its own (`Reads`, row 2319), each
stream reading exactly what its record says and no other row's, wherever the row lays it; or as the row's
context (`stream="context"`, rows 2008 and 2451), which the backbone reads in a pass of its own, its
cross-attention layers reading that pass beside the row and the head pooling a schema's questions and options
from it (`dew.nn.cross_attention.encode_context`). Packed several a window, each row decides as it does alone,
and a run names either on its command line."""

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from decision_support import brief_joint_row, fitted, room
from map_judge import marked_seeds
from model_support import attending
from run_kinds import stated
from test_decision_context import assert_packed_as_alone

from dew.data import Memory
from dew.data.pipeline import Rejected
from dew.data.text import ByteTokenizer
from dew.decision import Choice, Decide, Example, Noul, Schema, State, Text, decisions
from dew.decision.config import CrossContext, DecisionRunConfig
from dew.decision.head import JointSchemaHead, LabelReadout
from dew.decision.layout import (
    AnswerCue,
    Instructions,
    Labels,
    OptionLines,
    Reads,
    Segment,
    SegmentLayout,
    Specials,
)
from dew.decision.model import DecisionModel
from dew.decision.objective import DecisionObjective
from dew.decision.rows import Encoding, Fit
from dew.interop import Pretrained
from dew.nn.cross_attention import CrossAttention
from dew.registry import to_record

pytestmark = pytest.mark.mesh

LLAMA = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
TOKENIZER = ByteTokenizer()
LABELS = Labels(names=("A", "B", "C", "D"), variants=("{}",), cue="\nAnswer:")


def lettered(stream: str) -> tuple[Text | State | Instructions | OptionLines | AnswerCue, ...]:
    """A lettered row's parts, its question and its option lines read in `stream`, the state and the cue in
    the row."""
    return (Text("STATE:\n"), State(), Instructions({"choice": "{}"}, stream=stream),
            OptionLines(line="\n{label}. {option}", bare="\n{label}. {option}", join="", noul_first="false"),
            AnswerCue(template="\nAnswer:", many="\nAnswer:"))


def reading(stream: str) -> Reads:
    """The row reads its own tokens before each and `stream` whole, though `stream` follows the state;
    `stream` its own tokens before each alone."""
    return Reads((("row", "self", "causal"), ("row", stream, "whole"), (stream, "self", "causal")))


def joint(stream: str, reads: Reads | None = None) -> SegmentLayout:
    """A joint row whose schema is read in `stream`."""
    return brief_joint_row(max_len=1024, reads=reads,
                           segments=(Text("STATE:\n"), State(), Schema(stream=stream), Text("\n")))


JOINT = joint("schema", reading("schema"))
LETTERED = SegmentLayout.state_first_row(labels=LABELS, max_len=256, segments=lettered("question"),
                                         reads=reading("question"))
SEGMENTS = lettered("context")
IN_CONTEXT = SegmentLayout.state_first_row(labels=LABELS, segments=SEGMENTS, max_len=96)
LETTERED_QUESTIONS = (Choice("Which team handles it?", ["cards", "loans", "fraud"]),
                      Choice("Which way is it?", ["up", "down", "left", "right"]))
PICK, HOLDS = Choice("Which one?", ["a", "b", "c"]), Noul("Does it hold?", {"true": "Yes.", "false": "No."})
SCHEMAS = ({"pick": PICK, "holds": HOLDS}, {"pick": PICK},
           {"close": Choice("Closest?", ["x", "y", "z", "w"]), "holds": HOLDS})
"""Schemas of other questions, options and lengths, which rows in turn ask, each far longer than a state."""
JOINT_QUESTIONS = {"pick": PICK, "close": Choice("Closest?", ["x", "y"])}
STATES = ["my card is lost", "a loan request", "a strange charge", "it went up", "turn left", "down below",
          "the card again", "fraud again"]


def asked(schemas: Sequence[dict]) -> list[Example]:
    """Each of `STATES` asked `schemas` in turn, each question answered with an option of its own in turn."""
    return [Example(state, questions, {name: question.options[at % len(question.options)]
                                       for name, question in questions.items()})
            for at, (state, questions) in enumerate(zip(STATES, [*schemas] * len(STATES), strict=False))]


def examples() -> list[Example]:
    """Each state asked one of `LETTERED_QUESTIONS` in turn."""
    return asked([{"q": question} for question in LETTERED_QUESTIONS])


def packed_and_alone(layout: SegmentLayout, rows: Sequence[Example]) -> list[DecisionObjective]:
    """The decision over the tiny Llama that packs three of `rows` a window, and the one that packs one, each
    window and its contexts' room as long as its rows (`fitted`, `room`); a layout that reads a context
    through fresh cross-attention before the backbone's layers, their gates the check's to open."""
    laid = [layout.rows(TOKENIZER, SPECIALS, row.state, row.questions)[0] for row in rows]
    contexts = [len(row.context or ()) for row in laid]
    source = Pretrained.load(LLAMA, dtype="float32", max_seq_len=2048)
    if any(contexts):
        source = source.with_cross_attention(CrossAttention((0, 1), room(contexts, 1)), key=0)
    width, dtype = DecisionModel.head_size(source.model)
    head = (JointSchemaHead(width, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
            if layout.joint else LabelReadout(features=width, label_ids=(), dtype=dtype, count=4))
    return [DecisionObjective(source, tokenizer=TOKENIZER, specials=SPECIALS, head=head, segments=count,
                              layout=fitted(layout, TOKENIZER, SPECIALS, rows, count),
                              context_window=room(contexts, count) if any(contexts) else None)
            for count in (3, 1)]


# Each layout's seeds, as literal counts, which the plan reads from the source, sized paired (`seeds_for`
# with the packed windows as `dew_fn`): a schema's context at main 90109fc1ee5, two joint streams on
# 2026-10-30, two lettered ones at base 7853cfdf6.
@attending("reference")
@pytest.mark.parametrize(("layout", "rows"), [
    pytest.param(joint("context"), asked(SCHEMAS), id="schema-in-context",
                 marks=pytest.mark.check1_shards(seeds=256, per_task=128)),
    pytest.param(JOINT, asked([JOINT_QUESTIONS])[:6], id="joint-streams",
                 marks=pytest.mark.check1_shards(seeds=16, per_task=16)),
    pytest.param(LETTERED, examples(), id="lettered-streams",
                 marks=pytest.mark.check1_shards(seeds=128, per_task=128)),
])
def test_packed_rows_read_their_questions_apart_and_decide_each_row_as_the_row_alone(layout, rows, request):
    """Rows whose questions are read apart, packed three a window, decide each row's options as the row does
    in a window of its own, through the unmodified objective, every cross-attention gate open: each row's
    tokens read its own streams or context and no other row's, and its head pools its own schema's questions
    and options, the real options' logits on par from float64 (check 1, over drawn parameters)."""
    packed, alone = packed_and_alone(layout, rows)
    assert_packed_as_alone(packed, alone, rows, "packed rows of questions read apart", marked_seeds(request))


@attending("reference")
def test_a_question_past_the_context_is_unfit_and_a_none_of_the_above_past_it_declined():
    """A question that fills the context its backbone reads exactly trains, and a "none of the above" a
    read draws for it, which lengthens the context and not the row, is declined and laid out as Fit
    admitted it, counted under `unfit`; a question past the context is counted unfit, not left to stop
    the read. A lettered question whose options are read at markers, which stand in the row's tokens the
    context leaves, is refused."""
    example = examples()[0]
    _, alone = packed_and_alone(IN_CONTEXT, [example] * 3)
    layout, head = alone.layout, alone.model.head
    [row] = layout.rows(TOKENIZER, SPECIALS, example.state, example.questions)
    assert row.context is not None
    length = len(row.context)
    fitted = Fit(layout, TOKENIZER, SPECIALS, head, context_length=length,
                 none_of_the_above=1.0).map({"example": example})
    assert fitted["_dew_declined"] == {"unfit": 1}
    [admitted] = fitted["decision_rows"]
    encoding = Encoding(layout, TOKENIZER, SPECIALS, width=4, none_of_the_above=1.0, context_length=length,
                        shuffle=False)
    rng = np.random.default_rng(0)
    drawn = [encoding(example, ["q"], rng, admitted.tokens, admitted=admitted.cuts) for _ in range(8)]
    assert all(list(laid["context"]) == list(row.context) for laid in drawn)
    short = Fit(layout, TOKENIZER, SPECIALS, head, context_length=length - 1)
    assert isinstance(short.map({"example": example}), Rejected)
    marked = OptionLines(line="\n{label}. {option}", bare="\n{label}. {option}", join="", noul_first="false",
                         marker="after")
    with pytest.raises(ValueError):
        SegmentLayout.state_first_row(segments=(*SEGMENTS[:3], marked, SEGMENTS[4]))


JOINT_HEAD = ("head:joint-shape", "--head.width", "16", "--head.routing-layers", "1", "--head.layers", "1",
              "--head.heads", "2", "--head.feedforward", "32")
LETTER_HEAD = ("head:letters", "--head.count", "4", "--head.labels.names", *(LABELS.names or ()),
               "--head.labels.variants", *LABELS.variants, "--head.labels.cue", LABELS.cue)


@pytest.mark.parametrize(("source", "layout", "rows", "head", "reader", "context"), [
    # The backbone's text decoder, which reads a row's key runs.
    pytest.param(["gemma3-native-tiny", "--source.text-only"], JOINT, asked([JOINT_QUESTIONS]), JOINT_HEAD,
                 ["--rows.reads", json.dumps(to_record(JOINT.reads, Reads))], None, id="streams"),
    # The run's own labels, each a single token of the backbone's byte-level vocabulary.
    pytest.param(["qwen38-dense-tiny"], IN_CONTEXT, examples(), LETTER_HEAD,
                 ["context:cross-context", "--context.layers", "0"], CrossContext(layers=(0,)), id="context"),
])
def test_a_run_names_where_its_rows_questions_are_read_trains_and_serves_them(
        tmp_path, source, layout, rows, head, reader, context):
    """A decision run whose segments, one flag, read its question apart from the row, and what reads it, its
    streams' reads or its context layers, another: the parsed run trains a step, and the task loaded from it,
    over a backbone with a tokenizer of its own, lays and reads its rows so, answering each question with one
    of its options. Segments that nothing reads are refused (rows 2451 and 2626)."""
    # A batch of as many rows as the test mesh has shards, one an example.
    data = Memory([{"example": example} for example in rows]).read("memory").pipe(decisions).batch(8)
    flags = ["--pretrained", str(LLAMA.parent / source[0]), *source[1:],
             "--rows.max-len", str(layout.max_len), "--rows.segments",
             json.dumps(to_record(layout.segments, tuple[Segment, ...])), *head,
             "--trainer.name", "apart", "--trainer.checkpoint-dir", str(tmp_path), "--trainer.steps", "1",
             "--trainer.checkpoint-every", "1", "--trainer.eval-every", "None", "--trainer.multi-host",
             "False", "--trainer.compilation-cache-dir", "None"]
    default = stated(DecisionRunConfig(data=data), model_fields={"dtype": "float32"})
    unread = DecisionRunConfig.cli(flags, default=default)
    with pytest.raises(ValueError):
        unread.prepare()
    config = DecisionRunConfig.cli([*flags, *reader], default=default)
    assert (config.rows.segments, config.rows.reads) == (layout.segments, layout.reads)
    assert config.context == context
    config.run()
    decide = Decide.from_run(str(tmp_path / "apart"))
    assert isinstance(decide.layout, SegmentLayout) and decide.layout.segments == layout.segments
    assert decide.layout.attention == layout.attention
    answers = decide(rows[0].state, rows[0].questions)
    assert all(answers[name].choice in question.options for name, question in rows[0].questions.items())
