"""A joint row's user turn is composed of segments (`dew.decision.layout.SegmentLayout.segments`): the
default composition writes what the Laya joint release lays out
(tests/test_decision_joint_checkpoint.py::test_the_joint_layout_lays_out_what_the_release_does), and
another writes the schema before the state, or text of its own between the parts, its spans and its
cut where its parts are. A layout and a head are recorded by import path (`dew.registry`), so one of a
package of a run's own reloads, and a record of an earlier run, which names its class alone, reloads
too."""

import dataclasses

import pytest
from model_support import attending

from dew.data.text import ByteTokenizer
from dew.decision import Layout, Media, Schema, State
from dew.decision.layout import AnswerCue, Instructions, Labels, OptionLines, SegmentLayout, Specials
from dew.registry import from_record

SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
TOKENIZER = ByteTokenizer()


def text(tokens) -> str:
    return TOKENIZER.decode(list(tokens))


HEADERS = dict.fromkeys(("choice", "noul", "score"), "Q: {}\n")
"""A question row's header of each kind, its instructions in its place."""


@pytest.mark.parametrize("part", [Instructions(HEADERS), OptionLines(), AnswerCue()],
                         ids=lambda part: type(part).__name__)
def test_a_joint_row_refuses_a_part_it_cannot_render(part):
    """A joint row writes its questions, their instructions and options, in its schema and reads no cue:
    a question row's part among its segments is refused when the layout is built, never rendered as
    nothing (row 1943)."""
    with pytest.raises(ValueError):
        SegmentLayout.joint_row(segments=(Schema(), State(), part))


@pytest.mark.parametrize("part", [Schema(), Media()], ids=lambda part: type(part).__name__)
def test_a_question_row_refuses_a_part_it_cannot_render(part):
    """A question row holds no schema and no images: a joint row's part among its segments is refused
    when the layout is built, its own parts alone built (row 1943)."""
    own = (Instructions(HEADERS), OptionLines(), State(render="state"), AnswerCue())
    labels = Labels(variants=("{}",))
    SegmentLayout.state_first_row(max_len=256, labels=labels, segments=own)
    with pytest.raises(ValueError):
        SegmentLayout.state_first_row(max_len=256, labels=labels, segments=(*own, part))


@attending("xla")
def test_an_earlier_record_of_a_segmented_question_layout_loads_without_the_budgets_it_ignored(tmp_path):
    """A run of a lettered question layout of segments, saved as an earlier Dew saved it, its record
    holding the question budgets it wrote at their defaults (192 and 48) and its rows ignored, and not
    yet the row's order, loads through the pinned run boundary (`earlier_shapes`) and answers as the run
    of today's record does (row 2006); a record of today, which states the order, keeps the budgets it
    states, which a row of segments now takes (row 2007)."""
    import numpy as np
    import optax
    from decision_support import decision_rows
    from test_decision_objective import EXAMPLES, INTENT, tiny_backbone

    from dew.checkpoints import Checkpoints
    from dew.decision import Decide, DecisionObjective
    from dew.decision.head import LabelReadout
    from dew.training import Trainer

    labels = Labels(names=("A", "B", "C"), variants=("{}",))
    segments = (Instructions(HEADERS), OptionLines(), State(render="state"), AnswerCue())
    layout = SegmentLayout.state_first_row(max_len=256, labels=labels, segments=segments)
    head = LabelReadout(32, labels.ids(TOKENIZER, 3))
    objective = DecisionObjective(tiny_backbone().clone(max_seq_len=layout.max_len), tokenizer=TOKENIZER,
                                  specials=SPECIALS, layout=layout, head=head)
    state = Trainer(objective, optax.adam(1e-3), key=0).fit(
        decision_rows(EXAMPLES, 8, objective=objective.data()), steps=1, log_every=100)
    record = objective.inference_record()
    assert isinstance(record, dict)
    fields = record["layout"]["fields"]
    budgets = {"head_max_len": 192, "option_tokens": 48}
    written = {**{name: value for name, value in fields.items() if name not in ("order", "split")}, **budgets}
    earlier = {**record, "layout": {**record["layout"], "fields": written}}
    budgeted = {**record, "layout": {**record["layout"], "fields": {**fields, **budgets}}}
    for name, artifact in (("today", record), ("earlier", earlier), ("budgeted", budgeted)):
        with Checkpoints(str(tmp_path / name)) as checkpoints:
            checkpoints.save(1, state, artifact=artifact)
            checkpoints.wait()
    today, loaded, kept = (Decide.from_run(str(tmp_path / name)) for name in ("today", "earlier", "budgeted"))
    assert loaded.layout == today.layout
    assert kept.layout == dataclasses.replace(today.layout, **budgets)
    asked = {"team": INTENT}
    np.testing.assert_array_equal(loaded(EXAMPLES[0].state, asked)["team"].probabilities,
                                  today(EXAMPLES[0].state, asked)["team"].probabilities)


def test_copies_of_the_state_share_the_room_as_any_rows_segments_do():
    """A row's copies of the state share its room as any row's segments do (`share_tokens`): each its
    cap, a whole copy all it holds whatever its cap (row 1616)."""
    from dew.data.tokens import share_tokens
    from dew.decision.layout import allocated

    copies = [State(max_tokens=4), State(keep="all", max_tokens=2), State()]
    assert allocated([10, 6, 10], copies, 12, [4, 2, 5]) == share_tokens(
        [10, 6, 10], 12, caps=[4, 2, 5], whole=[False, True, False]) == [3, 6, 3]


def test_a_run_record_holding_an_earlier_layout_class_anywhere_reads_as_the_segment_layout():
    """A run's record (`run.json`) that names an earlier layout class inside a component, an objective's
    layout or a recorded stage's, reads through the run's boundary (`earlier_run`) as the segment layout of
    that row, and builds; the record's other fields, an example's data among them, as they were. Only the
    top-level declaration was read, and the nested record named a class no longer importable (the head review
    of theme 17, F2)."""
    from dew.config.earlier import earlier_run

    earlier = {"class": "dew.decision.layout:JointLayout", "fields": {"max_state_tokens": 7}}
    record = {"objective": {"class": "dew.decision.objective:DecisionObjective",
                            "fields": {"layout": earlier, "stages": [{"layout": earlier}]}},
              "examples": [{"class": "dew.decision.layout:JointLayout", "text": "an example's data"}]}
    read = earlier_run(record)
    fields = read["objective"]["fields"]
    for laid in (fields["layout"], fields["stages"][0]["layout"]):
        assert from_record(Layout, laid, dtypes=False) == SegmentLayout.joint_row(max_state_tokens=7)
    assert read["examples"] == record["examples"]


def test_the_joint_row_asks_every_question_and_refuses_a_question_rows_option_text():
    """The joint row asks every question of a request in its one row (`row_questions`), and refuses the
    described option text a row a question writes, which its schema writes otherwise: it took it and wrote
    option ids beside descriptions (the head review of theme 17, F3, F4)."""
    assert SegmentLayout.joint_row().row_questions(3) == 3
    assert SegmentLayout.state_first_row().row_questions(3) == 1
    with pytest.raises(ValueError):
        SegmentLayout.joint_row(option_text="described")
