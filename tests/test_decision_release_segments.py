"""A released decision model's prompt as a declaration (row 4482, theme DR01): the segments and value
policies a release's rows need beyond the slot release's, each one more part or policy of the one renderer
(docs/design/decision-inputs.md §1 rejects a layout class a release): a summary of the request in each
question's row, a question written again where the state is long, a conversation written as turns, and a
long list indexed, an empty value substituted and option names normalized."""


import pytest
from test_decision_render import QWEN, SPECIALS, STATE, TEAM, URGENCY

from dew.data.text import HFTokenizer
from dew.decision.layout import SegmentLayout, State, Text
from dew.decision.slot_source import SlotSource

release = SlotSource.layout


@pytest.fixture(scope="module")
def qwen() -> HFTokenizer:
    return HFTokenizer(str(QWEN), local_files_only=True)


def layout_of(segments, *, unit="whole", max_len=None) -> SegmentLayout:
    """The slot release's layout with `segments` for its own: its framing, labels and length."""
    base = release()
    return SegmentLayout.state_first_row(max_len=base.max_len if max_len is None else max_len,
                                         labels=base.labels, unit=unit,
                          framing=base.framing, segments=tuple(segments))


def text_of(qwen, row) -> str:
    return qwen.decode(list(row.tokens))


def test_a_training_read_writes_the_summary_a_server_writes_for_its_request(qwen):
    """A request's labelled question, encoded as a run trains on it, holds the summary of every question its
    request asks, its unlabelled one among them: the row a server writes for that request (review of row
    4482: a training read summarized the questions it laid out alone)."""
    from dew.decision import Example
    from dew.decision.layout import RequestSummary
    from dew.decision.rows import Encoding

    first, state, closing, *question = release().segments
    summary = RequestSummary(line="{index}. {name} ({kind}): {instructions}")
    layout = layout_of((first, state, closing, summary, Text("\n\n"), *question))
    example = Example(STATE, {"team": TEAM, "urgency": URGENCY}, {"team": "billing"})
    trained = Encoding(layout, qwen, SPECIALS, width=4, shuffle=False)(example, ["team"], None)
    served = layout.rows(qwen, SPECIALS, STATE, {"team": TEAM, "urgency": URGENCY})[0]
    assert list(trained["tokens"]) == list(served.tokens)


CONVERSATION = [{"role": "user", "content": "I was charged twice."},
                {"role": "assistant", "content": "Which card?"},
                {"role": "user", "content": "The visa."}]


def turned(**given) -> SegmentLayout:
    from dew.decision.layout import Turns

    turns = Turns(open="<|{role}|>\n", close="\n", roles={"assistant": "bot"})
    segments = [State(turns=turns, **given) if isinstance(segment, State) else segment
                for segment in release().segments]
    return layout_of(segments)


def test_a_conversation_state_is_written_turn_by_turn_in_the_releases_markup(qwen):
    """A state written as turns is each turn's markup around its content, a role renamed where the release
    names it so; an empty conversation is nothing, or its substitute (`Values.empty`), and a state that is
    no list of turns is refused."""
    from dew.decision.layout import Values

    [row] = turned().rows(qwen, SPECIALS, CONVERSATION, {"team": TEAM})
    assert ("<state>\n<|user|>\nI was charged twice.\n<|bot|>\nWhich card?\n<|user|>\nThe visa.\n\n</state>"
            in text_of(qwen, row))
    [bare] = turned().rows(qwen, SPECIALS, [], {"team": TEAM})
    assert "<state>\n\n</state>" in text_of(qwen, bare)
    [filled] = turned(values=Values(empty="(no turns yet)")).rows(qwen, SPECIALS, [], {"team": TEAM})
    assert "<state>\n(no turns yet)\n</state>" in text_of(qwen, filled)
    with pytest.raises(ValueError):
        turned().rows(qwen, SPECIALS, "a plain state", {"team": TEAM})
