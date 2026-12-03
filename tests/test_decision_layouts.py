"""What every segment layout's row holds (decision-inputs.md §1), over the three forms
(`SegmentLayout.marker_row`, `state_first_row`, `joint_row`) and a grid of their configurations, states
and questions: each question's span its instructions, each option's span its marker or its line, the state
cut to what the row leaves and counted, the question's declared budgets kept, and a position main saved
under a layout class resuming exactly under the segment layout it is now."""

import itertools
import json
from pathlib import Path

import pytest

from dew.data.text import ByteTokenizer
from dew.decision import Media, Schema, State, Text
from dew.decision.layout import SegmentLayout, Specials

TOKENIZER = ByteTokenizer()

# One byte each: a label is one token (`ByteTokenizer`).


def joint() -> dict[str, SegmentLayout]:
    """Each joint layout configuration, by name."""
    schema_first = (Schema(), Text("\n\nSTATE:\n"), Media(), State(render="compact"), Text("\n"))
    return {f"joint {max_len} {name}{' state ' + str(cap) if cap else ''}": SegmentLayout.joint_row(
        max_len=max_len, max_state_tokens=cap, **({} if segments is None else {"segments": segments}))
        for max_len, (name, segments), cap in itertools.product(
            (16384, 220), (("release", None), ("schema first", schema_first)), (None, 24))}


PLANS = Path(__file__).with_name("decision_layout_plans.json")
"""The data plans main wrote, as a position holds them, for a decision chain under each of the three
layout classes (written at 54416de4b0e by `Plan.record`)."""


@pytest.mark.parametrize(("form", "built"), [
    ("marker", lambda: SegmentLayout.marker_row(max_len=96, parallel=True)),
    ("state_first", lambda: SegmentLayout.state_first_row(max_len=96)),
    ("joint", lambda: SegmentLayout.joint_row(max_state_tokens=7))])
def test_a_position_main_saved_under_a_layout_class_resumes_exactly_under_its_segment_layout(form, built):
    """A data position main saved for a decision chain under one of the three layout classes resumes
    exactly under the segment layout of that row: the plan reads its steps' layout descriptions as the
    segment layout they are now (`earlier_described`), and finds nothing changed. The steps' descriptions
    named the classes, and an exact resume of every saved position was refused (the head review of theme 17,
    F1)."""
    from dew.data.compile import compile
    from dew.data.dataset import Loading
    from dew.data.pipeline import Pipeline
    from dew.data.sources import Memory
    from dew.decision.head import DecisionHead
    from dew.decision.rows import Fit

    specials = Specials(begin=254, separator=253, marker=0, marker_text="\x00", pad=255)
    chain = Pipeline(Memory([{"id": index} for index in range(4)])).filter_map(
        Fit(built(), TOKENIZER, specials, DecisionHead(64))).batch(2)
    plan = compile(chain, read="streamed", loading=Loading(workers=0)).plan
    assert plan is not None
    assert plan.check(json.loads(PLANS.read_text())[form], resume="exact") == ()
