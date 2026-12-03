"""A lettered question row whose question is its context (row 2008): its instructions and option lines are
written to the row's context (`Instructions.stream`), which its cross-attention reads, and the letter
readout answers at the row's own cue, several such rows packed a window as one row alone reads them."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
from model_support import attending
from run_kinds import stated

from dew.data import Memory
from dew.data.pipeline import Rejected
from dew.data.text import ByteTokenizer
from dew.decision import Choice, Decide, Example, decisions
from dew.decision.config import CrossContext, DecisionRunConfig, Letters, RowBudgets
from dew.decision.head import LabelReadout, SlotReadout
from dew.decision.layout import (
    AnswerCue,
    Instructions,
    Labels,
    OptionLines,
    Segment,
    SegmentLayout,
    Specials,
    State,
    Text,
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
SEGMENTS = (Text("STATE:\n"), State(), Instructions({"choice": "{}"}, stream="context"),
            OptionLines(line="\n{label}. {option}", bare="\n{label}. {option}", join="", noul_first="false"),
            AnswerCue(template="\nAnswer:", many="\nAnswer:"))
"""A lettered row with its question read through cross-attention: the state and the cue in the
row, the question and its lettered options in the context."""
LAYOUT = SegmentLayout.state_first_row(labels=LABELS, segments=SEGMENTS, max_len=96)
QUESTIONS = (Choice("Which team handles it?", ["cards", "loans", "fraud"]),
             Choice("Which way is it?", ["up", "down", "left", "right"]))
STATES = ["my card is lost", "a loan request", "a strange charge", "it went up", "turn left", "down below",
          "the card again", "fraud again"]


def examples() -> list[Example]:
    """Each state asked one of `QUESTIONS` in turn, answered with its first option."""
    asked = [QUESTIONS[index % 2] for index in range(len(STATES))]
    return [Example(state, {"q": question}, {"q": question.options[0]})
            for state, question in zip(STATES, asked, strict=True)]


def lettered(segments: int, context: int = 256, *, slots: bool = False) -> DecisionObjective:
    """A lettered decision over the tiny Llama with fresh cross-attention before its layers, reading each
    row's question as its context of up to `context` tokens, at most `segments` rows a window: its letters
    read by the backbone's own rows (`LabelReadout`), or by a slot release's head (`SlotReadout`)."""
    source = Pretrained.load(LLAMA, dtype="float32", max_seq_len=512)
    crossed = source.with_cross_attention(CrossAttention((0, 1), context), key=0)
    width, dtype = DecisionModel.head_size(crossed.model)
    head = (SlotReadout(features=width, label_ids=tuple(ids[0] for ids in LABELS.ids(TOKENIZER, 4)))
            if slots else LabelReadout(features=width, label_ids=(), dtype=dtype, count=4))
    return DecisionObjective(crossed, tokenizer=TOKENIZER, specials=SPECIALS, layout=LAYOUT, head=head,
                             segments=segments)


@attending("reference")
def test_a_question_past_the_context_is_unfit_and_a_none_of_the_above_past_it_declined():
    """A question that fills the context its backbone reads exactly trains, and a "none of the above" a
    read draws for it, which lengthens the context and not the row, is declined and laid out as Fit
    admitted it, counted under `unfit`; a question past the context is counted unfit, not left to stop
    the read."""
    objective = lettered(segments=1)
    example = Example("my card is lost", {"q": QUESTIONS[0]}, {"q": "cards"})
    [row] = objective.layout.rows(TOKENIZER, SPECIALS, example.state, example.questions)
    assert row.context is not None
    length = len(row.context)
    fit = Fit(objective.layout, TOKENIZER, SPECIALS, objective.model.head, context_length=length,
              none_of_the_above=1.0)
    fitted = fit.map({"example": example})
    assert fitted["_dew_declined"] == {"unfit": 1}
    [admitted] = fitted["decision_rows"]
    encoding = Encoding(objective.layout, TOKENIZER, SPECIALS, width=4, none_of_the_above=1.0,
                        context_length=length, shuffle=False)
    rng = np.random.default_rng(0)
    drawn = [encoding(example, ["q"], rng, admitted.tokens, admitted=admitted.cuts) for _ in range(8)]
    assert all(list(laid["context"]) == list(row.context) for laid in drawn)
    short = Fit(objective.layout, TOKENIZER, SPECIALS, objective.model.head, context_length=length - 1)
    assert isinstance(short.map({"example": example}), Rejected)


def test_a_run_names_its_lettered_question_read_in_context_on_the_command_line(tmp_path):
    """A lettered run on the command line: its segments are one flag, its question read as the row's
    context among them, with the context layers that read it; the parsed run trains a step, saves its
    task, and the task loaded from the run answers at its cue with one of the question's options (row
    2451). One without context layers is refused, and so is a question whose options are read at markers,
    which stand in the row's tokens the context leaves."""
    # A batch of as many rows as the test mesh has shards, one an example.
    rows = Memory([{"example": example} for example in examples()]).read("memory").pipe(decisions).batch(8)
    # A backbone with a tokenizer of its own, which the run lays its rows out with and names its letters by.
    config = DecisionRunConfig.cli(["--pretrained", str(LLAMA.parent / "qwen38-dense-tiny"),
                                    "--rows.segments", json.dumps(to_record(SEGMENTS, tuple[Segment, ...])),
                                    "head:letters", "--head.count", "4", "--head.labels.names",
                                    *(LABELS.names or ()), "--head.labels.variants", *LABELS.variants,
                                    "--head.labels.cue", LABELS.cue, "--trainer.name", "letters",
                                    "--trainer.checkpoint-dir", str(tmp_path / "runs"),
                                    "--trainer.steps",
                                    "1", "--trainer.checkpoint-every", "1", "--trainer.eval-every", "None",
                                    "--trainer.multi-host", "False", "--trainer.compilation-cache-dir",
                                    "None", "context:cross-context", "--context.layers", "0"],
                                   default=stated(DecisionRunConfig(data=rows),
                                                  model_fields={"dtype": "float32"}))
    # The run's own labels, each a single token of the backbone's byte-level vocabulary.
    assert config.rows.segments == SEGMENTS and isinstance(config.head, Letters)
    assert config.head.labels == LABELS and config.context == CrossContext(layers=(0,))
    with pytest.raises(ValueError):
        dataclasses.replace(config, context=None).prepare()
    # The same question read in the row, its option lines with it, needs no context layers.
    in_row = tuple(dataclasses.replace(segment, stream="row") if isinstance(segment, Instructions)
                   else segment for segment in SEGMENTS)
    assert dataclasses.replace(config, rows=RowBudgets(segments=in_row), context=None).prepare() is not None
    config.run()
    decide = Decide.from_run(str(tmp_path / "runs" / "letters"))
    asked = QUESTIONS[0]
    assert decide("my card is lost", {"q": asked})["q"].choice in asked.options
    marked = (*SEGMENTS[:3], dataclasses.replace(SEGMENTS[3], marker="after"), SEGMENTS[4])
    with pytest.raises(ValueError):
        SegmentLayout.state_first_row(segments=marked)
