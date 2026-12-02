"""One renderer of decision rows (`dew.decision.renderer`, docs/design/decision-render.md): a row's
chunks encoded piece by piece or whole, each mark's tokens the ones that overlap its characters, a
token across two marks both's; and a published slot release's prompt as a layout value
(`SegmentLayout.state_first_row(segments=...)`), its rows the release's own text and ids (qev/prompt.py at
OneJev 81ce62f, rendered as its engine renders them), its options' spans the lines its runtime pools, its
answer at its last token, and its state cut only where its segments say."""

import dataclasses
import itertools
import json
import shutil
from pathlib import Path
from typing import Literal

import pytest
from merging_tokenizer import MERGED_ID, Merging, RankedPairs
from real_tokenizers import tokenizer_files
from tool_support import load

from dew._records import JSON
from dew.data.text import ByteTokenizer, HFTokenizer, least_tokens
from dew.decision import Choice, Noul, Question, Score
from dew.decision.layout import LETTERS, AnswerCue, Framing, Labels, SegmentLayout, Specials, State, Text
from dew.decision.renderer import Chunk, render
from dew.decision.slot_source import SLOT_LABELS, SLOT_SYSTEM, SlotSource

QWEN = Path(__file__).parent / "fixtures" / "hf" / "qwen38-dense-tiny"
"""Qwen3.5's ChatML template, with its thinking switch, over a tiny vocabulary of bytes and Qwen's
special tokens: no merges, so its ids are the text's bytes and the template's own tokens."""
LAYA = Path(__file__).parent / "fixtures" / "laya" / "tiny" / "tokenizer"
"""Laya's tiny BPE tokenizer, which merges."""
ELEPHANT, ELEPHANT_REVISION = "baselabs/elephant-1", "b3f8a93462fb1051a9de031e94a7ff380e254072"
"""The slot release whose tokenizer spells every one of its labels as one token."""

RELEASE_LABELS = Labels(variants=("{}",), names=SLOT_LABELS)
"""The release's labels, each read as its bare self (OneJev engine.py `_verify_slots`)."""


release = SlotSource.layout


SPECIALS = Specials(begin=None, separator=0, marker=1, marker_text="\x01", pad=0)
STATE = "I was charged twice this month, please refund one of them."
TEAM = Choice("Which team should handle this?", {"billing": "Charges, refunds, invoices",
                                                  "technical": "App or site faults",
                                                  "fraud": "Suspected unauthorised use"})
URGENCY = Score("How urgent is this?", ["Can wait", "Today", "Blocking the customer now"])
CHOICE_PROMPT = (
    "<|im_start|>system\nApply the question to the state. Choose exactly one of the listed options. Respond "
    "with only its uppercase letter, with no explanation or reasoning.<|im_end|>\n<|im_start|>user\n<state>\n"
    "I was charged twice this month, please refund one of them.\n</state>\n\nQuestion: Which team should "
    "handle this?\n\nOptions:\nA. billing: Charges, refunds, invoices\nB. technical: App or site faults\nC. "
    "fraud: Suspected unauthorised use\n\nAnswer with one letter: A, B, C.<|im_end|>\n<|im_start|>assistant\n"
    "<think>\n\n</think>\n\n")
"""The release's own render of a three-option choice (its `_render_prompt`, Qwen3.5's template)."""
SCORE_PROMPT = CHOICE_PROMPT.replace(
    "Question: Which team should handle this?\n\nOptions:\nA. billing: Charges, refunds, invoices\nB. "
    "technical: App or site faults\nC. fraud: Suspected unauthorised use",
    "Rate the state: How urgent is this?\n\nOptions:\nA. level 0: Can wait\nB. level 1: Today\nC. level 2: "
    "Blocking the customer now")
"""The release's own render of a three-level score."""


@pytest.fixture(scope="module")
def qwen() -> HFTokenizer:
    return HFTokenizer(str(QWEN), local_files_only=True)


def lines_of(prompt: str, count: int) -> list[tuple[int, int]]:
    """Each option line's characters in `prompt`, as the release's runtime spans them (serve.patch
    `render_question`): its whole line, the line break after it left out."""
    start = prompt.index("Options:\n") + len("Options:\n")
    spans = []
    for _ in range(count):
        end = prompt.index("\n", start)
        spans.append((start, end))
        start = end + 1
    return spans


def overlapping(tokenizer: HFTokenizer, prompt: str, span: tuple[int, int]) -> tuple[int, int]:
    """The tokens of `prompt` that overlap `span`'s characters, as serve.patch's `token_layout` finds
    them, from the tokenizer's own offsets."""
    _, starts, ends = tokenizer.offsets(prompt)
    first = next(index for index, end in enumerate(ends) if end > span[0])
    last = max(index for index, start in enumerate(starts) if start < span[1]) + 1
    return first, last


@pytest.mark.parametrize(("question", "prompt"), [(TEAM, CHOICE_PROMPT), (URGENCY, SCORE_PROMPT)])
def test_a_slot_release_row_is_the_releases_own_prompt(qwen, question, prompt):
    """A choice and a score lay out as the release renders them: their ids the tokenizer's of the
    release's whole prompt, each option's span the tokens overlapping its line, the answer the last
    token, and each label the bare letter's one id (over a vocabulary that merges nothing; the
    release's own tokenizer, which merges, under `network`)."""
    [row] = release().rows(qwen, SPECIALS, STATE, {"asked": question})
    assert list(row.tokens) == qwen.encode(prompt, add_special_tokens=False)
    [laid] = row.questions
    assert list(laid.options) == [overlapping(qwen, prompt, line) for line in lines_of(prompt, 3)]
    assert laid.readout == len(row.tokens) - 1
    assert laid.label_ids == tuple((qwen.encode(label, add_special_tokens=False)[0],) for label in "ABC")


def test_a_noul_asks_yes_first_with_the_releases_descriptions(qwen):
    """A noul's options are yes, then no, its true option first (`Laid.order`), each with the
    release's own description where its question gives none; a noul whose instructions are whitespace
    alone, which its protocol admits from the wire and the release's entry renders empty, asks the
    release's default instructions, its span theirs."""
    [row] = release().rows(qwen, SPECIALS, STATE, {"holds": Noul("Was the customer charged twice?")})
    [laid] = row.questions
    text = qwen.decode(list(row.tokens))
    assert laid.order == (1, 0)
    assert ("A. yes: the statement is true / the answer is yes\nB. no: the statement is false / the answer "
            "is no\n\nAnswer with one letter: A, B.") in text
    blank = Question.from_wire({"type": "noul", "instructions": "   "})
    [row] = release().rows(qwen, SPECIALS, STATE, {"holds": blank})
    start, end = row.questions[0].span
    assert qwen.decode(list(row.tokens[start:end])) == ("Is the statement true, or is the answer to the "
                                                        "question yes?")


def test_labels_named_by_none_take_the_names_their_tokenizer_spells_as_one_token():
    """Labels that name none (`Labels.spelled`) take, in `LABEL_NAMES`' order, the names whose every
    variant a real BPE vocabulary (GPT-2's, committed) spells as one token, past those it spells as
    two: each chosen name's ids are one token a variant, the names it passes over are two or more, and
    they letter as many options as the vocabulary can, where `LABEL_NAMES` in order stops at its first
    name of two tokens; more than it spells as one are refused."""
    from dew.data.text import HFTokenizer
    from dew.decision.layout import LABEL_NAMES

    gpt2 = HFTokenizer(str(Path(__file__).parent / "fixtures" / "tokenizers" / "gpt2"), local_files_only=True)
    labels = Labels()

    def one_token(name):
        return all(len(gpt2.encode(variant.format(name), add_special_tokens=False)) == 1
                   for variant in labels.variants)

    first_gap = next(index for index, name in enumerate(LABEL_NAMES) if not one_token(name))
    count = first_gap + 8
    spelled = labels.spelled(gpt2, count)
    assert spelled.names is not None and len(spelled.names) == count
    assert all(one_token(name) for name in spelled.names)
    chosen = [LABEL_NAMES.index(name) for name in spelled.names]
    assert chosen == sorted(chosen)
    assert all(not one_token(LABEL_NAMES[index]) for index in range(chosen[-1]) if index not in chosen)
    assert all(len(ids) == len(labels.variants) for ids in spelled.ids(gpt2, count))
    with pytest.raises(ValueError):
        labels.ids(gpt2, count)
    with pytest.raises(ValueError):
        labels.spelled(gpt2, sum(one_token(name) for name in LABEL_NAMES) + 1)
    named = Labels(names=("A", "B"))
    assert named.spelled(gpt2, 2) == named


def test_labels_a_vocabulary_spells_as_one_token_are_refused_and_skipped():
    """Two labels a vocabulary spells as one token (the tiny Gemma's spells A to Z as its unknown token)
    are refused where a layout names them, which no readout could tell apart, every answer uniform, and
    skipped where it names none, so a run letters the options it tells apart or is refused (row 4676)."""
    gemma = HFTokenizer(str(Path(__file__).parent / "fixtures" / "hf" / "gemma3-native-tiny"),
                        local_files_only=True)
    with pytest.raises(ValueError):
        Labels(names=("A", "B")).ids(gemma, 2)
    with pytest.raises(ValueError):
        Labels().spelled(gemma, 2)
    own = Labels(variants=("{}",), names=("token4", "token5"))
    assert len(set(own.ids(gemma, 2))) == 2


def test_more_options_than_letters_ask_for_one_label_their_structures_indented(qwen):
    """A choice of more options than letters asks for one label, by the cue past them, each line under
    the layout's own label; a structured description and a structured state are indented JSON."""
    labels = Labels(variants=("{}",), names=(*LETTERS, "a", "b", "c", "d"))
    layout = release()
    many = SegmentLayout.state_first_row(max_len=layout.max_len, labels=labels, unit="whole",
                                         framing=layout.framing,
                          segments=layout.segments)
    queues = Choice("Which queue?", {f"queue{index:02d}": ({"team": index} if index == 0 else None)
                                     for index in range(30)})
    [row] = many.rows(qwen, SPECIALS, {"ticket": "charged twice"}, {"queue": queues})
    text = qwen.decode(list(row.tokens))
    assert "A. queue00: " + json.dumps({"team": 0}, indent=2) + "\nB. queue01\n" in text
    assert "a. queue26\n" in text and "Answer with one label: " + ", ".join(labels.names or ()) + "." in text
    assert "<state>\n" + json.dumps({"ticket": "charged twice"}, indent=2) + "\n</state>" in text
    [laid] = row.questions
    assert len(laid.options) == 30 and laid.label_ids == labels.ids(qwen, 30)


@pytest.mark.network
def test_more_options_than_letters_answer_with_one_of_the_releases_labels():
    """Under the release's own tokenizer (elephant-1 at its pinned commit), which merges, its prompts'
    ids and spans are its own; every one of its 256 labels spells as one token, as its runtime
    verifies them; and a choice of more options than letters names
    them by those labels and asks for one label, a structured description indented JSON and a
    structured state the same."""
    pinned = HFTokenizer(f"{ELEPHANT}@{ELEPHANT_REVISION}")
    for question, prompt in ((TEAM, CHOICE_PROMPT), (URGENCY, SCORE_PROMPT)):
        [row] = release().rows(pinned, SPECIALS, STATE, {"asked": question})
        assert list(row.tokens) == pinned.encode(prompt, add_special_tokens=False)
        [laid] = row.questions
        assert list(laid.options) == [overlapping(pinned, prompt, line) for line in lines_of(prompt, 3)]
    ids = RELEASE_LABELS.ids(pinned, len(SLOT_LABELS))
    assert all(pinned.decode(list(label)) == name for label, name in zip(ids, SLOT_LABELS, strict=True))
    queues = Choice("Which queue?", {f"queue{index:02d}": ({"team": index} if index == 0 else None)
                                     for index in range(30)})
    [row] = release().rows(pinned, SPECIALS, {"ticket": "charged twice"}, {"queue": queues})
    text = pinned.decode(list(row.tokens))
    assert "A. queue00: " + json.dumps({"team": 0}, indent=2) + "\nB. queue01\n" in text
    assert "AA. queue26\n" in text and text.endswith(
        "Answer with one label: " + ", ".join(SLOT_LABELS[:30]) + ".<|im_end|>\n<|im_start|>assistant\n"
        "<think>\n\n</think>\n\n")
    assert "<state>\n" + json.dumps({"ticket": "charged twice"}, indent=2) + "\n</state>" in text


def test_the_two_units_agree_where_the_vocabulary_never_merges():
    """Over bytes, which never merge, a row encoded whole is the row encoded piece by piece: tokens,
    spans and answer."""
    whole = release(max_len=1024)
    pieces = SegmentLayout.state_first_row(max_len=1024, labels=whole.labels, segments=whole.segments,
                                           unit="pieces",
                            framing=whole.framing)
    one, other = (layout.rows(ByteTokenizer(), SPECIALS, STATE, {"team": TEAM})[0]
                  for layout in (whole, pieces))
    assert one.tokens == other.tokens and one.questions == other.questions


def test_a_token_across_two_marks_belongs_to_both():
    """Encoded whole, a token that overlaps two marks' characters is in both marks' spans, as the
    release's runtime counts a token straddling two lines in both; encoded piece by piece, each mark
    holds its own piece's tokens. Laya's tiny tokenizer merges `n` and `t` into one token."""
    laya = HFTokenizer(str(LAYA), local_files_only=True)
    first, second = "n", "t"
    assert len(laya.encode(first + second, add_special_tokens=False)) == 1
    chunks = [Chunk(first, marks=(("one", 0, 1),)), Chunk(second, marks=(("two", 0, 1),))]
    merged = render(chunks, laya, "whole")
    assert len(merged.tokens) == 1 and merged.marks == {"one": (0, 1), "two": (0, 1)}
    apart = render(chunks, laya, "pieces")
    assert apart.marks == {"one": (0, 1), "two": (1, 2)}


def cutting(keep: Literal["start", "end"], unit: Literal["pieces", "whole"], room: int) -> SegmentLayout:
    layout = release()
    segments = tuple(State(render="state", keep=keep) if isinstance(segment, State) else segment
                     for segment in layout.segments or ())
    return SegmentLayout.state_first_row(max_len=room, labels=layout.labels, unit=unit,
                                         framing=layout.framing,
                          segments=segments)


@pytest.mark.parametrize("unit", ["whole", "pieces"])
@pytest.mark.parametrize("keep", ["start", "end"])
def test_a_row_past_its_length_cuts_its_state_where_its_segments_say(qwen, keep, unit):
    """The release never cuts its state: a row past its length does not fit (`fits`). A layout whose
    state keeps its start (or its end) keeps the longest prefix (or suffix) that fits, its options and
    cue whole. Over a vocabulary of bytes with room for 40 more tokens and a two-byte character
    across the 40th: encoded whole, the cut falls at the state's own token boundaries, so it keeps the
    39 characters before the character, never half of it; piece by piece the state is its own piece,
    cut at its ids, its first (or last) 40 kept."""
    refunds = " ".join(["refund"] * 200)
    long = "a" * 39 + "é" + refunds if keep == "start" else refunds + "é" + "b" * 39
    [empty] = release().rows(qwen, SPECIALS, "", {"team": TEAM})
    room = len(empty.tokens) + 40
    [whole] = release(max_len=room).rows(qwen, SPECIALS, long, {"team": TEAM})
    assert not release(max_len=room).fits(whole)
    layout = cutting(keep, unit, room)
    [cut] = layout.rows(qwen, SPECIALS, long, {"team": TEAM})
    assert layout.fits(cut) and cut.state_tokens == len(qwen.encode(long, add_special_tokens=False))
    text = qwen.decode(list(cut.tokens))
    assert "Answer with one letter: A, B, C." in text
    if unit == "whole":
        kept = text[text.index("<state>\n") + len("<state>\n"):text.index("\n</state>")]
        assert kept == ("a" * 39 if keep == "start" else "b" * 39) and cut.state_kept == 39
    else:
        ids = qwen.encode(long, add_special_tokens=False)
        own = ids[:40] if keep == "start" else ids[-40:]
        tokens = list(cut.tokens)
        assert cut.state_kept == 40 and any(tokens[at:at + 40] == own for at in range(len(tokens)))


def test_a_framing_carries_its_marks_through_a_trimming_template_and_refuses_one_that_rewrites(qwen):
    """A template that trims the user's turn holds its content trimmed: the marks move with it, each
    option's span still its line's tokens, a state of whitespace alone trimmed away with no span of
    its own; one that keeps the content as written keeps every span its full length, the last
    option's too. One that rewrites the content has no character map to it and is refused."""
    trimming = ("{% for message in messages %}<|im_start|>{{ message.role }}\n{{ message.content | trim }}"
                "<|im_end|>\n{% endfor %}<|im_start|>assistant\n")
    layout = release()
    spaced = SegmentLayout.state_first_row(max_len=layout.max_len, labels=layout.labels, unit="whole",
                            framing=Framing(system=SLOT_SYSTEM, prefill="", thinking=None,
                                            chat_template=trimming),
                            segments=(Text("  "), *(layout.segments or ())))
    [row] = spaced.rows(qwen, SPECIALS, STATE, {"team": TEAM})
    prompt = qwen.decode(list(row.tokens))
    assert "<|im_start|>user\n<state>" in prompt
    [laid] = row.questions
    assert list(laid.options) == [overlapping(qwen, prompt, line) for line in lines_of(prompt, 3)]
    question_first = tuple(segment for segment in layout.segments or ()
                           if not isinstance(segment, (State, Text)))
    trailing = SegmentLayout.state_first_row(max_len=layout.max_len, labels=layout.labels, unit="whole",
                              framing=spaced.framing,
                              segments=(question_first[0], Text("\n\nOptions:\n"), question_first[1],
                                        Text("\n\n"), question_first[2], Text("\n"), State(render="state")))
    [blank] = trailing.rows(qwen, SPECIALS, "   ", {"team": TEAM})
    shown = qwen.decode(list(blank.tokens))
    assert "Answer with one letter: A, B, C.<|im_end|>" in shown
    assert list(blank.questions[0].options) == [overlapping(qwen, shown, line) for line in lines_of(shown, 3)]
    verbatim = trimming.replace("message.content | trim", "message.content")
    options_last = tuple(segment for segment in layout.segments or () if not isinstance(segment, AnswerCue))
    padded = SegmentLayout.state_first_row(max_len=layout.max_len, labels=layout.labels, unit="whole",
                            framing=Framing(system=SLOT_SYSTEM, prefill="", thinking=None,
                                            chat_template=verbatim),
                            segments=(Text("   "), *options_last[:-1]))
    [row] = padded.rows(qwen, SPECIALS, STATE, {"team": TEAM})
    prompt = qwen.decode(list(row.tokens))
    last = prompt.index("C. fraud: Suspected unauthorised use")
    expected = overlapping(qwen, prompt, (last, last + len("C. fraud: Suspected unauthorised use")))
    assert row.questions[0].options[-1] == expected
    rewriting = trimming.replace("message.content | trim", "message.content | upper")
    with pytest.raises(ValueError):
        SegmentLayout.state_first_row(max_len=layout.max_len, labels=layout.labels, unit="whole",
                                      segments=layout.segments,
                       framing=Framing(system=SLOT_SYSTEM, prefill="", thinking=None,
                                       chat_template=rewriting)).rows(qwen, SPECIALS, STATE, {"team": TEAM})


class Marked:
    """An encoder whose every text, the empty one too, opens with a marker id: a vocabulary whose
    encoding of nothing is not nothing."""

    def encode(self, text, *, add_special_tokens=False):
        del add_special_tokens
        return [7, *text.encode()]


def test_every_piece_is_encoded_an_empty_one_too():
    """Under `pieces` each text chunk is encoded alone, an empty one as the encoder encodes nothing,
    and an absent segment is a chunk of no ids: a context of no text is the encoder's own empty
    encoding, as a release that encodes each piece it writes reads it."""
    from dew.decision.layout import context_tokens

    assert render([Chunk(""), Chunk(ids=()), Chunk("a")], Marked(), "pieces").tokens == (7, 7, 97)
    assert context_tokens(Marked(), "")[0].tolist() == [7]


def test_a_value_renders_as_the_model_reads_it():
    """`dew.decision.render` gives a text as it is and anything structured as its JSON."""
    import dew.decision

    assert dew.decision.render("plain") == "plain"
    assert dew.decision.render({"a": [1, "é"]}) == '{"a": [1, "é"]}'


def test_a_whole_row_over_a_vocabulary_without_offsets_is_refused():
    """A vocabulary that keeps no character offsets cannot place a whole row's spans."""

    class Plain:
        bos_id = None

        def encode(self, text, *, add_special_tokens=True):
            return list(text.encode())

        def decode(self, ids):
            return bytes(ids).decode()

    with pytest.raises(TypeError):
        release(max_len=1024).rows(Plain(), SPECIALS, STATE, {"team": TEAM})


def test_a_whole_copy_over_its_cap_lays_out_whole():
    """A copy kept whole is never cut, its cap aside: a row it fits lays it out whole (row 1616)."""
    layout = SegmentLayout.state_first_row(max_len=1 << 12, labels=Labels(variants=("{}",)), unit="whole",
                            segments=(Text("S:"), State(render="state", keep="all", max_tokens=1),
                                      Text("\n"), *(release().segments or ())[-5:]))
    [row] = layout.rows(ByteTokenizer(), SPECIALS, "whole", {"team": TEAM})
    assert "S:whole\n" in ByteTokenizer().decode(list(row.tokens))
    assert (row.state_tokens, row.state_kept) == (5, 5)


@pytest.mark.parametrize("unit", ["pieces", "whole"])
def test_a_question_row_holds_the_state_twice_each_copy_its_own_render_and_budget(qwen, unit):
    """A question row may hold the state more than once, each copy rendered and cut on its own: one its
    text's first 12 tokens, one its compact JSON's last 9, the row's kept count its least-kept copy's
    share, under either unit."""
    layout = release()
    state: JSON = {"note": "charged twice this month"}
    segments = (Text("<state>\n"), State(render="state", max_tokens=12), Text("\n</state>\n<tail>"),
                State(render="compact", keep="end", max_tokens=9), Text("</tail>\n\n"),
                *(segment for segment in layout.segments or () if not isinstance(segment, (State, Text))))
    segments = (*segments[:5], segments[5], Text("\n\nOptions:\n"), segments[6], Text("\n\n"), segments[7])
    twice = SegmentLayout.state_first_row(max_len=1 << 16, labels=layout.labels, unit=unit,
                                          framing=layout.framing,
                           segments=segments)
    [row] = twice.rows(qwen, SPECIALS, state, {"team": TEAM})
    text = qwen.decode(list(row.tokens))
    indented = json.dumps(state, ensure_ascii=False, indent=2)
    compact = json.dumps(state, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    assert "<state>\n" + indented[:12] + "\n</state>" in text
    assert "<tail>" + compact[-9:] + "</tail>" in text
    shares = [(len(indented), 12), (len(compact), 9)]
    assert (row.state_tokens, row.state_kept) == min(shares, key=lambda pair: pair[1] / pair[0])


@pytest.mark.parametrize("keep", ["start", "end"])
def test_a_capped_copy_keeps_whole_characters_within_its_cap(keep):
    """Encoded whole, a copy cut inside a character of several tokens keeps the character whole or not
    at all, its own encoding within its cap: a cap of one byte keeps no two-byte character."""
    layout = SegmentLayout.state_first_row(max_len=1 << 12, labels=Labels(variants=("{}",)), unit="whole",
                            segments=(Text("S:"), State(render="state", keep=keep, max_tokens=1),
                                      Text("\n"), *(release().segments or ())[-5:]))
    [row] = layout.rows(ByteTokenizer(), SPECIALS, "éé", {"team": TEAM})
    text = ByteTokenizer().decode(list(row.tokens))
    assert "S:\n" in text and (row.state_tokens, row.state_kept) == (4, 0)


def test_a_cut_takes_the_longest_state_a_merge_lets_fit():
    """Encoded whole, a cut keeps the longest state that fits, past the share counted: where a state
    token merges with the text before it, keeping it costs the row no token, and the cut keeps it."""
    laya = HFTokenizer(str(LAYA), local_files_only=True)
    segments = (Text("n"), State(render="state"), Text("\n"), *(release().segments or ())[-5:])
    empty = SegmentLayout.state_first_row(max_len=1 << 12, labels=Labels(variants=("{}",)), unit="whole",
                                          segments=segments)
    [bare] = empty.rows(laya, SPECIALS, "", {"team": TEAM})
    tight = dataclasses.replace(empty, max_len=len(bare.tokens))
    [row] = tight.rows(laya, SPECIALS, "ta", {"team": TEAM})
    assert tight.fits(row) and row.state_kept >= 1


@pytest.mark.parametrize(("merged", "cut", "state"),
                         [(b"xyz", "aaxy", "aaxyq"), (b"abcdefghz", "abcdefgh", "abcdefghq")],
                         ids=["a cut past one overflow", "a cut past overflows of many tokens"])
def test_a_state_cut_in_a_row_encoded_whole_takes_the_longest_cut_whose_row_fits(merged, cut, state):
    """A question row encoded whole whose room is the state's `cut`, whose last characters merge with the "z"
    written after it into one token: shorter cuts' rows overflow the room, "aax" by one token, and those
    of "abcdefgh"'s by up to seven, and the cut grows past them to the longest that fits (row 9060: the
    growth stopped at the first longer cut that overflowed; row 11739: it stopped once a cut overflowed by
    more than four tokens, short of the longest-fitting cut training.md promises)."""
    _, _, _, *question = release().segments

    def row(state: str, max_len: int):
        layout = SegmentLayout.state_first_row(max_len=max_len, labels=release().labels, unit="whole",
                                               segments=(Text("S:"), State(), Text("z\n"), *question))
        [laid] = layout.rows(Merging(merged), SPECIALS, state, {"team": TEAM})
        return laid

    # The row of the cut kept whole, its merged string one token: the room the cut state is given.
    fitting = row(cut, 1 << 16)
    assert MERGED_ID in list(fitting.tokens)
    assert list(row(state, len(fitting.tokens)).tokens) == list(fitting.tokens)


def test_a_state_cut_under_cascading_merges_takes_the_longest_cut_whose_row_fits():
    """A question row encoded whole under a ranked BPE whose merges cascade (`RankedPairs`: the twenty
    letters A to T paired left to right, then each four of them from A's on), its state four unmergeable
    characters, an "A" and a "q", the letters B to T written after it: with the "A" kept the letters after
    it pair from A's and join in fours, five tokens, without it ten, so a cut of four characters overflows
    the room by four tokens, more than its longest token's characters but one, and the cut keeping the "A"
    fits. The cut is that one: no bound of its tokens' lengths stops the walk short of it (review of row
    11839: a ranked BPE's walk stopped once a cut overflowed by its longest token's characters but one)."""
    _, _, _, *question = release().segments
    letters = [chr(ord("A") + at) for at in range(20)]
    pairs = list(itertools.pairwise(letters))
    fours = [(letters[at] + letters[at + 1], letters[at + 2] + letters[at + 3]) for at in range(0, 20, 4)]
    tokenizer = RankedPairs([*pairs, *fours])
    after = "".join(letters[1:])
    assert len(tokenizer.encode(after)) == 10 and len(tokenizer.encode("A" + after)) == 5

    def row(state: str, max_len: int):
        layout = SegmentLayout.state_first_row(max_len=max_len, labels=release().labels, unit="whole",
                                               segments=(Text("S:"), State(), Text(after), *question))
        [laid] = layout.rows(tokenizer, SPECIALS, state, {"team": TEAM})
        return laid

    # The room the row holds with no state: the state's "xxxxA" fits it, its "xxxx" overflows it by four.
    room = len(row("", 1 << 16).tokens)
    assert len(row("xxxx", 1 << 16).tokens) == room + 4 and len(row("xxxxA", 1 << 16).tokens) <= room
    assert list(row("xxxxAq", room).tokens) == list(row("xxxxA", 1 << 16).tokens)


# Texts a vocabulary splits at seams of every kind: whitespace runs before a word that their last space
# joins (`a   b` cut to `a   `), a letter run and a symbol run no split breaks, characters of several bytes,
# combining marks NFC composes with the letter before them, Hangul jamo it composes into syllables, and an
# added token.
_WORDS = ["billing", "refunds", "a   b", "invoices", "accounts", "careful", "readers", "note", "each",
          "unusual", "pattern", "in", "passwords", "shipping", "returns"]
_PROSE = " ".join(f"{word}{'   ' if at % 7 == 3 else ''}{chr(10) * 2 if at % 11 == 5 else ''}"
                  for at, word in enumerate(_WORDS * 6))
_TEXTS = {
    "prose": _PROSE,
    "unbroken": "x" + "=" * 300 + " y " + "q" * 200 + " z",
    "unicode": "café naïve résumé 日本語のテキストを読む 🙂🙂 straße ÆØÅ " * 8,
    "composing": ("cafe\u0301 nai\u0308ve A\u030angstro\u0308m \u1100\u1161\u11a8 ga\u0300 plain text "
                  "e\u0301e ") * 8,
    "added": ("a note <|endoftext|>the next  one<|im_start|>end<|im_end|> " * 12),
    "fallback": ("plain \ue000 words\U000f0001\U000f0002 and \ue001\ue002 more " * 8),
}
_BESIDE = ["", " ", "   ", "x", "a   ", "\n\n", "<|endoftext|>", "<|im_start|>", "é", "\u0301", "\u0308",
           "\u1161", "\u11a8", "🙂", "===", "\ue000", "\U000f0001"]
"""What stands before or after a slice: spaces, a letter, an added token, a combining mark or a jamo that
composes with the slice's last character, a character of several bytes, a symbol run, a private-use character
a vocabulary of characters spells by its bytes."""
_FIXTURES = Path(__file__).parent / "fixtures"
_QWEN = {"qwen2-tiny": _FIXTURES / "hf" / "qwen38-dense-tiny",
         "qwen3_5-tiny": _FIXTURES / "slot_readout" / "tiny"}
"""Qwen's two classes' tiny fixtures: its pipeline (NFC, its splits, the bytes) over a vocabulary of bytes."""
_QWEN35 = _FIXTURES / "tokenizers" / "qwen3.5-0.8b"
"""The pinned Qwen3.5-0.8B's tokenizer files, at revision 2fc06364715b of its release (fetched, each pinned by
its sha256)."""
_GEMMA4 = _FIXTURES / "tokenizers" / "gemma-4-e2b"
"""The pinned Gemma 4 E2B's tokenizer.json, at revision 433813a66963 of its release (fetched, pinned by its
sha256): characters under one-for-one replacement, falling back to bytes."""
_VOCABULARIES = ["gpt2", *_QWEN, "qwen3.5", "gemma4"]
"""The vocabularies `least_tokens` proves apart: GPT-2's, Qwen's two classes' tiny pipelines, the released
Qwen3.5's and the released Gemma 4's."""


def _vocabulary(name: str, directory: Path) -> str:
    """`name`'s tokenizer files (`_VOCABULARIES`): GPT-2's; the released Qwen3.5's, fetched into `directory`;
    the released Gemma 4's tokenizer.json, fetched into `directory` beside the class its release names
    (`GemmaTokenizer`); a Qwen fixture's written to `directory` with that release's post-processor
    (ByteLevel, as its tokenizer.json states it), where the fixture's adds its template's tokens."""
    if name == "gpt2":
        return str(tokenizer_files("gpt2"))
    if name == "qwen3.5":
        for file in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
            shutil.copy(load("fetched_fixtures").local(_QWEN35 / file), directory / file)
        return str(directory)
    if name == "gemma4":
        shutil.copy(load("fetched_fixtures").local(_GEMMA4 / "tokenizer.json"), directory / "tokenizer.json")
        (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "GemmaTokenizer",
                                                                     "add_bos_token": True}))
        return str(directory)
    for file in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (directory / file).write_bytes((_QWEN[name] / file).read_bytes())
    stated = json.loads((directory / "tokenizer.json").read_text())
    stated["post_processor"] = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False,
                                "use_regex": False}
    (directory / "tokenizer.json").write_text(json.dumps(stated))
    return str(directory)


@pytest.mark.parametrize("vocabulary", _VOCABULARIES)
def test_a_vocabularys_fewest_tokens_inside_a_slice_hold_wherever_it_stands(vocabulary, tmp_path):
    """Each vocabulary holds some pairs of bytes in no token side by side, so every encoding splits where
    they meet, and under NFC where both are ASCII and an ASCII character follows inside the slice, which NFC
    leaves as they stand (`dew.data.text.least_tokens`): the tokens it counts inside a slice of a text, the
    slice's two ends not counted, are at most the tokens any text holding the slice encodes to, whatever
    stands before and after it (`_BESIDE`), at every seam `_TEXTS` spells; and a sentence's are some."""
    encoder = HFTokenizer(_vocabulary(vocabulary, tmp_path), local_files_only=True)
    of = least_tokens(encoder)
    assert of is not None
    for text in _TEXTS.values():
        fewest, ends = of(text), range(0, len(text) + 1, max(1, len(text) // 9))
        for start, end in itertools.combinations([*ends, len(text)], 2):
            for before, after in itertools.product(_BESIDE, repeat=2):
                held = len(encoder.encode(before + text[start:end] + after, add_special_tokens=False))
                assert fewest(start, end) <= held, (text[start:end], before, after)
    assert of(_PROSE)(0, len(_PROSE)) > 0


class _Walked(HFTokenizer):
    """A vocabulary, its offsets its own, so nothing proves its tokens apart and a cut asks every longer one
    (`dew.data.text.least_tokens`): the walk a proved cut must lay out the row of."""

    def offsets(self, text: str):
        return super().offsets(text)


@pytest.mark.parametrize("text", list(_TEXTS), ids=list(_TEXTS))
@pytest.mark.parametrize("vocabulary", _VOCABULARIES)
def test_a_state_cut_whose_tokens_are_proved_apart_lays_out_the_row_the_walk_of_every_longer_cut_does(
        vocabulary, text, tmp_path):
    """A state cut under a vocabulary whose cut stops its walk where the tokens it spends inside the row
    alone overflow (`dew.data.text.least_tokens`) lays out the row (its ids, its slots' and spans' places,
    its state's tokens kept and the characters cut) of the walk that asks every longer cut, over rooms from
    a few tokens to most of the state: kept at its start, at its end, capped, two copies, and joined to the
    letters around it. Equal ids are each copy's cut too, a cut's tokens spelling its characters as the
    normalizer leaves them (row 11839)."""
    files = _vocabulary(vocabulary, tmp_path)
    proved, walked = HFTokenizer(files, local_files_only=True), _Walked(files, local_files_only=True)
    copies = [(Text("S:"), State(render="state")), (Text("S:"), State(render="state", keep="end")),
              (Text("S:"), State(render="state", max_tokens=40)),
              (Text("S:"), State(render="state"), Text(" | "),
               State(render="state", keep="end", max_tokens=30)),
              (Text("S:ab"), State(render="state"), Text("\u0301cd"))]

    for segments in copies:
        # The row's own tokens, its state empty: the room each `extra` gives the state's copies.
        bare = len(_rows(proved, segments, "", 1 << 16)[0].tokens)
        for extra in (3, 29, 83, 257):
            assert (_rows(proved, segments, _TEXTS[text], bare + extra)
                    == _rows(walked, segments, _TEXTS[text], bare + extra)), (segments, extra)



def _normalized_added(directory: Path) -> str:
    """A vocabulary of bytes under NFC with an added token of 600 Kelvin signs and a "Z", matched as NFC
    normalizes it: 600 "K"s and a "Z" are then one token, though no spelling holds "KK" (longer than a row,
    so a bound read off its spelling would stop the walk short of it)."""
    from tokenizers import AddedToken, Tokenizer, models, normalizers, pre_tokenizers, processors

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    backend = Tokenizer(models.BPE({character: at for at, character in enumerate(alphabet)}, []))
    backend.normalizer = normalizers.NFC()
    backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    backend.post_processor = processors.ByteLevel(trim_offsets=False)
    backend.add_tokens([AddedToken("\u212a" * 600 + "Z", normalized=True)])
    backend.save(str(directory / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast"}
    (directory / "tokenizer_config.json").write_text(json.dumps(config))
    return str(directory)


def test_a_state_cut_under_an_added_token_nfc_matches_as_it_normalizes_walks_every_longer_cut(tmp_path):
    """Under NFC an added token stated normalized is matched as it normalizes, not as it is spelled
    (`_normalized_added`: 600 Kelvin signs and a "Z" match 600 "K"s and a "Z"), so no pair its spelling
    misses splits an encoding: its row keeps the 600 "K"s merged with the "Z" after them, as the walk of
    every longer cut does (review of row 11839)."""
    files = _normalized_added(tmp_path)
    proved, walked = HFTokenizer(files, local_files_only=True), _Walked(files, local_files_only=True)
    segments = (Text("S:"), State(render="state"), Text("Z"))
    room = len(_rows(proved, segments, "K" * 600, 1 << 16)[0].tokens)
    [laid] = _rows(proved, segments, "K" * 600 + "q" * 40, room)
    assert [laid] == _rows(walked, segments, "K" * 600 + "q" * 40, room)
    assert laid.state_characters_cut == 40, laid


_BLOCK = "\u2580"
"""A character the merging vocabulary below spells by its bytes alone, E2 96 80."""


def _byte_merges(directory: Path) -> str:
    """Gemma's pipeline (`GemmaTokenizer`: characters, spaces replaced, falling back to bytes) over a
    vocabulary whose merges join byte tokens, up to two `_BLOCK`s' six bytes in one token across the
    characters' seam: "▀▀" then is one token, though no spelling holds "▀▀" (a bound read off the spellings
    would count a token at each seam)."""
    from tokenizers import Tokenizer, models

    bytes_ = [f"<0x{byte:02X}>" for byte in range(256)]
    block = ["<0xE2>", "<0x96>", "<0x80>"]
    joined = ["".join(block[:2]), "".join(block), "".join(block) * 2]
    spellings = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", *bytes_, "\u2581",
                 *(chr(code) for code in range(33, 127)), *joined]
    merges = [(block[0], block[1]), (joined[0], block[2]), (joined[1], joined[1])]
    backend = Tokenizer(models.BPE({spelling: at for at, spelling in enumerate(spellings)}, merges,
                                   byte_fallback=True, fuse_unk=True, unk_token="<unk>"))
    backend.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "GemmaTokenizer"}))
    return str(directory)


def test_a_state_cut_under_merged_byte_tokens_walks_every_longer_cut(tmp_path):
    """A vocabulary falling back to bytes whose merges join byte tokens across characters (`_byte_merges`: two
    `_BLOCK`s one token) holds no proof of its tokens apart: its row keeps the 600 `_BLOCK`s, 300 tokens, and
    cuts the 40 "q"s after them, as the walk of every longer cut does (row 11839: a bound read off its
    spellings counts a token at each of their 599 seams, overflowing the room at half of them)."""
    files = _byte_merges(tmp_path)
    proved, walked = HFTokenizer(files, local_files_only=True), _Walked(files, local_files_only=True)
    assert len(proved.encode(_BLOCK * 600, add_special_tokens=False)) == 300
    segments = (Text("S:"), State(render="state"), Text("Z"))
    room = len(_rows(proved, segments, _BLOCK * 600, 1 << 16)[0].tokens)
    [laid] = _rows(proved, segments, _BLOCK * 600 + "q" * 40, room)
    assert [laid] == _rows(walked, segments, _BLOCK * 600 + "q" * 40, room)
    assert laid.state_characters_cut == 40, laid


def _rows(encoder, segments, state: str, max_len: int):
    """A question row over `segments` and `release`'s question, its state `state`, in `max_len` tokens."""
    _, _, _, *question = release().segments
    layout = SegmentLayout.state_first_row(max_len=max_len, labels=release().labels, unit="whole",
                                           segments=(*segments, *question))
    return layout.rows(encoder, SPECIALS, state, {"team": TEAM})


@pytest.mark.parametrize("vocabulary", _VOCABULARIES)
def test_a_long_state_cut_stops_its_walk_where_its_proved_tokens_overflow(monkeypatch, vocabulary, tmp_path):
    """A state of about 2,000 tokens, cut to a room of a few dozen, and a copy of it capped at 40 tokens in a
    row that holds it whole: its walk past the share stops where the tokens its cut spends in any row
    overflow the row, or the cap (`dew.data.text.least_tokens`), so its row encodes fewer texts than half
    its state's tokens, where the walk of every longer cut encodes more; the rows are one (row 11839: each
    row of a long state encoded, about 47 s for 8,000 tokens under GPT-2)."""
    files = _vocabulary(vocabulary, tmp_path)
    proved, walked = HFTokenizer(files, local_files_only=True), _Walked(files, local_files_only=True)
    encoded = [0]

    def counting(own):
        def counted(*args, **kwargs):
            encoded[0] += 1
            return own(*args, **kwargs)

        return counted

    # Each text encoded, a row's whole (`offsets`) or a cut alone (`encode`), counted where it is read.
    for encoder in (proved, walked):
        monkeypatch.setattr(encoder, "encode", counting(encoder.encode))
        monkeypatch.setattr(encoder, "offsets", counting(encoder.offsets))
    state = _PROSE * 16
    while len(proved.encode(state, add_special_tokens=False)) < 2000:
        state += " " + _PROSE
    tokens = len(proved.encode(state, add_special_tokens=False))
    for segments, extra in (((Text("S:"), State(render="state")), 40),
                            ((Text("S:"), State(render="state", max_tokens=40)), 1 << 16)):
        bare, laid = len(_rows(proved, segments, "", 1 << 16)[0].tokens), []
        for encoder in (proved, walked):
            encoded[0] = 0
            laid.append((_rows(encoder, segments, state, bare + extra), encoded[0]))
        (cut, few), (exhaustive, many) = laid
        assert cut == exhaustive and few < tokens // 2 <= many, (few, many, tokens)


class _MergingCounted(Merging):
    """The merging vocabulary of "xyz", counting the texts it reads the offsets of: its one merge, which
    nothing cascades from, takes back its three characters but one, which it declares
    (`dew.data.text.taken_back`)."""

    read = 0
    taken_back = 2

    def __init__(self):
        super().__init__(b"xyz")

    def offsets(self, text: str):
        self.read += 1
        return super().offsets(text)


class _BytesCounted(ByteTokenizer):
    """The byte vocabulary, counting the texts it reads the offsets of: its encoding the byte vocabulary's,
    which it declares (`dew.data.text.taken_back`), as its offsets are no longer the byte vocabulary's own
    by name."""

    read = 0
    taken_back = 0

    def offsets(self, text: str):
        self.read += 1
        return super().offsets(text)


@pytest.mark.parametrize(("counted", "reads"), [(_MergingCounted, 24), (_BytesCounted, 16)],
                         ids=["merging", "bytes"])
def test_a_long_state_cut_in_a_row_encoded_whole_encodes_few_cuts_past_its_room(counted, reads):
    """A question row encoded whole, its state 4000 characters and its room a few dozen: the state is cut
    to the longest that fits, its walk past its share stopping once a cut overflows by more than a merge
    takes back (a vocabulary merging three characters into one, two; the byte vocabulary, none: every
    longer byte cut's row is longer still), so the row's offsets are read a few times, not once a character
    (row 11839: a subword cut walked every longer cut; row 11739's review: each of the state's prefixes was
    encoded whole)."""
    _, _, _, *question = release().segments
    layout = SegmentLayout.state_first_row(max_len=256, labels=release().labels, unit="whole",
                                           segments=(Text("S:"), State(), Text("\n"), *question))
    tokenizer = counted()
    [laid] = layout.rows(tokenizer, SPECIALS, "a" * 4000, {"team": TEAM})
    assert len(laid.tokens) == 256 and tokenizer.read < reads, (len(laid.tokens), tokenizer.read)
