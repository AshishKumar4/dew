"""A row whose tokens stand in streams of its own (`Reads`, row 2319): two streams in one pass, the state
reading the other stream (a joint row's schema, a lettered row's question) and that stream itself alone,
wherever the row lays them. The layout marks each token's stream, a window keeps each row's, and the
model lowers the record to key runs over each row's own runs of one stream (`stream_runs`), so no token
reads another row's, and each reads exactly what its stream's record says."""
import json
from dataclasses import replace
from pathlib import Path

import pytest
from map_judge import marked_seeds
from model_support import attending
from run_kinds import stated
from test_decision_context import assert_packed_as_alone
from test_decision_letters_context import LABELS, QUESTIONS as LETTERED_QUESTIONS, STATES

from dew.data import Memory
from dew.data.text import ByteTokenizer
from dew.decision import Choice, Decide, Example, Schema, State, Text, decisions
from dew.decision.config import DecisionRunConfig
from dew.decision.head import JointSchemaHead, LabelReadout
from dew.decision.layout import (
    AnswerCue,
    Instructions,
    Layout,
    OptionLines,
    Reads,
    Segment,
    SegmentLayout,
    Specials,
)
from dew.decision.model import DecisionModel
from dew.decision.objective import DecisionObjective
from dew.interop import Pretrained
from dew.registry import to_record

pytestmark = pytest.mark.mesh

LLAMA = Path(__file__).parent / "fixtures" / "hf" / "llama-tiny"
GEMMA = LLAMA.parent / "gemma3-native-tiny"
"""A backbone with a tokenizer of its own, which a run lays its rows out with, every layer attention that
reads a row's key runs."""
SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
TOKENIZER = ByteTokenizer()
JOINT = SegmentLayout.joint_row(max_len=1024, segments=(Text("STATE:\n"), State(), Schema(stream="schema"),
                                                        Text("\n")),
                    reads=Reads((("row", "self", "causal"), ("row", "schema", "whole"),
                                 ("schema", "self", "causal"))))
"""A joint row's two streams: its own tokens read the row's before them and the whole schema, though the
schema follows the state, the schema's tokens the schema's before them alone."""
LETTERED = SegmentLayout.state_first_row(
    labels=LABELS, max_len=256,
    segments=(Text("STATE:\n"), State(), Instructions({"choice": "{}"}, stream="question"),
              OptionLines(line="\n{label}. {option}", bare="\n{label}. {option}", join="",
                          noul_first="false"),
              AnswerCue(template="\nAnswer:", many="\nAnswer:")),
    reads=Reads((("row", "self", "causal"), ("row", "question", "whole"), ("question", "self", "causal"))))
"""A lettered row's two streams, its question in one pass with it: the state and the cue read the whole
question, the question and its lettered options themselves alone."""
JOINT_QUESTIONS = {"pick": Choice("Which one?", ["a", "b", "c"]), "close": Choice("Closest?", ["x", "y"])}
ROWS = ["one two three", "four five", "six seven eight nine", "ten eleven", "twelve", "thirteen fourteen"]


def stream_objectives(layout: Layout, rows: list[Example]):
    """Both real packing geometries over one loaded source and head."""
    source = Pretrained.load(LLAMA, dtype="float32", max_seq_len=1024)
    width, dtype = DecisionModel.head_size(source.model)
    head = (JointSchemaHead(width, width=16, routing_layers=1, layers=1, heads=2, feedforward=32)
            if layout is JOINT else LabelReadout(features=width, label_ids=(), dtype=dtype, count=4))
    longest = max(len(encoded.tokens) for row in rows
                  for encoded in layout.rows(TOKENIZER, SPECIALS, row.state, row.questions))
    # Keep each row whole and the same three rows packable. Unused release-length padding need not
    # take part in the attention reference on every weights draw.
    return tuple(DecisionObjective(source, tokenizer=TOKENIZER, specials=SPECIALS, head=head, segments=n,
                                   layout=replace(layout, max_len=min(layout.max_len, longest * n)))
                 for n in (3, 1))


def examples(layout: Layout) -> list[Example]:
    """Rows of `layout`: joint rows asked both questions, lettered rows one of two in turn."""
    if layout is JOINT:
        return [Example(state, JOINT_QUESTIONS, {"pick": "abc"[index % 3], "close": "xy"[index % 2]})
                for index, state in enumerate(ROWS)] * 2
    return [Example(state, {"q": LETTERED_QUESTIONS[index % 2]},
                    {"q": LETTERED_QUESTIONS[index % 2].options[0]}) for index, state in enumerate(STATES)]


LETTERED_STREAM_SEEDS = 128
"""Check 1's declared seeds for packed lettered rows in two streams against each row alone, sized by
`seeds_for` with the packed windows as `dew_fn`: 8 on 2026-10-30, again at base 7853cfdf6 (job
20261109062353-1a4d7ce5), whose 8 left the verdict's 40 Inconclusive (a pooled ratio's interval [0.901,
1.580]). The joint rows' 16 (`seeds_for`, 2026-10-30) are their mark's (`marked_seeds`, row 8577)."""


@attending("reference")
@pytest.mark.parametrize("layout", [
    # The joint rows' second stage drawn by CI's map tasks, 16 seeds a task: a host whose XLA:CPU rounds
    # otherwise draws it (an EPYC 9965's first 16 seeds, 47 s, left its verdict open, and its next 64 took
    # 137 s, where a 9684X's decided at 16; armada 11-19), the task CI's CPU set lands on (row 6625).
    pytest.param(JOINT, id="joint", marks=pytest.mark.check1_shards(seeds=16, per_task=16)),
    pytest.param(LETTERED, id="lettered"),
])
def test_packed_rows_in_two_streams_decide_each_row_as_the_row_alone(layout, request):
    """Rows in two streams, packed a window, decide each row's options as the row does in a window of its
    own, through the unmodified objective: each row's tokens read its own streams and no other row's, the
    real options' logits on par from float64 (check 1, over drawn parameters)."""
    name = "joint" if layout is JOINT else "lettered"
    seeds = marked_seeds(request) if layout is JOINT else LETTERED_STREAM_SEEDS
    rows = examples(layout)
    assert_packed_as_alone(*stream_objectives(layout, rows), rows,
                           f"packed {name} rows in two streams", seeds)


def test_a_run_names_its_rows_streams_on_the_command_line_trains_and_serves_them(tmp_path):
    """A decision run's row streams are two flags, its segments and its reads: the parsed run lays its
    schema in a stream of its own, trains a step, and the task loaded from its run lays and reads its rows
    in those streams, answering each question with one of its options; segments that name a stream with
    no reads are refused (row 2626)."""
    rows = Memory([{"example": example} for example in examples(JOINT)[:8]]).read("memory").pipe(
        decisions).batch(8)
    # The backbone's text decoder, which reads a row's key runs.
    flags = ["--pretrained", str(GEMMA), "--source.text-only", "--rows.max-len", str(JOINT.max_len),
             "--rows.segments", json.dumps(to_record(JOINT.segments, tuple[Segment, ...])),
             "head:joint-shape",
             "--head.width", "16", "--head.routing-layers", "1", "--head.layers", "1", "--head.heads", "2",
             "--head.feedforward", "32", "--trainer.name", "streams",
             "--trainer.checkpoint-dir", str(tmp_path / "runs"), "--trainer.steps", "1",
             "--trainer.checkpoint-every", "1", "--trainer.eval-every", "None", "--trainer.multi-host",
             "False", "--trainer.compilation-cache-dir", "None"]
    default = stated(DecisionRunConfig(data=rows), model_fields={"dtype": "float32"})
    unread = DecisionRunConfig.cli(flags, default=default)
    with pytest.raises(ValueError):
        unread.prepare()
    config = DecisionRunConfig.cli([*flags, "--rows.reads", json.dumps(to_record(JOINT.reads, Reads))],
                                   default=default)
    assert config.rows.reads == JOINT.reads
    config.run()
    decide = Decide.from_run(str(tmp_path / "runs" / "streams"))
    assert decide.layout.attention == JOINT.attention
    answers = decide("one two three", JOINT_QUESTIONS)
    assert all(answers[name].choice in question.options for name, question in JOINT_QUESTIONS.items())


