"""Decision prompt layouts other runtimes write, each built from the layout's public parts (row 14354): a
packed causal row, every question of a request in one row, each read at its own answer cue; that row in
blocks, its state read twice around a summary of the request; and a framed row a question, read whole, its
options lettered from A. Each row's tokens, readouts, labels and blocks are those the runtime's own writer
gives, written out here as it writes them: its text, the pieces it encodes apart, and where its blocks
split. A packed row's questions are read by a label readout each at its own cue, as a row a question's is
(check 1)."""

import dataclasses
import json
import re
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from merging_tokenizer import Merging
from model_support import attending
from reference_error import assert_as_exact
from test_decision_readout import READOUT_SEEDS, backbone, moved
from test_decision_render import QWEN as TEMPLATED

from dew.data.text import ByteTokenizer, HFTokenizer
from dew.decision import Choice, Noul, Question, Score
from dew.decision.head import LabelReadout
from dew.decision.inputs import DecisionInputs
from dew.decision.layout import (
    LETTERS,
    AnswerCue,
    Framing,
    Instructions,
    Labels,
    OptionLines,
    RequestSummary,
    SegmentLayout,
    Specials,
    State,
    Text,
    Values,
)
from dew.decision.model import DecisionModel
from dew.decision.values import rendered

SPECIALS = Specials(begin=None, separator=10, marker=0, marker_text="\x00", pad=255)
KINDS = ("choice", "noul", "score")
LETTERED = Labels(variants=("{}",))
"""Each option's letter read as the token right after the cue, its letter alone."""

ASKED = (
    Instructions(dict.fromkeys(KINDS, "\n\nQuestion{number}: {}"), render="question"),
    Text("\nOptions:"),
    OptionLines(line="\n({label}) {name}: {text}", bare="\n({label}) {name}", join="", render="question",
                level="{}", noul=("yes", "no"), noul_first="false", values=Values(empty="")),
    AnswerCue(template="\nAnswer{number}: (", many="\nAnswer{number}: ("),
)
"""A packed row's question: its header, numbered where the row asks several, its lettered options, a noul's
no first, and its cue, the letter read after it."""

PACKED = SegmentLayout.joint_row(max_len=4096, labels=LETTERED, unit="whole", framing=None, segments=(
    Text("Context:\n"), State(render="question", values=Values(positions=8)), *ASKED))
"""The packed causal row: the state as JSON, a list of eight entries or more each with its place, then every
question, each a piece of its own, the first read with the state."""

READ_TWICE = SegmentLayout.joint_row(
    max_len=4096, labels=LETTERED, unit="whole", framing=None, blocks=True, split="each", segments=(
        Text("Context:\n"), State(render="question"), Text("\n\nQuestions:\n"),
        RequestSummary(line="- {instructions}", kinds={"choice": "- {instructions} Options: {described}",
                                                       "score": "- {instructions} Levels: {descriptions}",
                                                       "noul": "- {instructions} (yes or no)"},
                       options_join="; ", render="question", values=Values(empty="")),
        Text("\n\nRead the same input again before answering:\n\n"), State(render="question"), *ASKED))
"""The packed row in blocks: the state, a line for each question, the state again, then the questions; the
shared part one block, each question one."""

SYSTEM = "Apply the criterion to the evidence. Choose exactly one listed option. Answer with its letter only."
FRAMED = SegmentLayout.state_first_row(
    max_len=4096, labels=LETTERED, unit="whole", blocks=True, split="whole",
    framing=Framing(system=SYSTEM, prefill="", thinking=False), segments=(
        Text("Evidence:\n"), State(render="question", values=Values(positions=8, empty="(none)")),
        Text("\n\nQuestion: "), Instructions(dict.fromkeys(KINDS, "{}"), render="entry"),
        Text("\nOptions:\n"),
        OptionLines(line="{label}) {name}: {text}", bare="{label}) {name}", join="\n", render="entry",
                    level="{}", noul=("yes", "no"), alike=True, unnamed="{label}) {text}")))
"""The framed row a question: a chat turn under its system line, the state (or `(none)`), the question and
its options lettered A to Z, a noul's yes first; a description that is its option's name leaves the name
alone, and a choice named by labels of its own is written by its descriptions; read whole, the letter after
the turn's opening of the answer."""

STATE = {"ticket": "Charged twice for order 4411.", "events": [f"event {at}" for at in range(9)]}
QUESTIONS: dict[str, Question] = {
    "team": Choice("Which team should handle this?", {"billing": "Payments and refunds", "shipping": None,
                                                      "technical": "App and login"}),
    "urgent": Noul("Should this be answered today?", {"true": "It blocks the customer"}),
    "severity": Score("How severe is the impact?", ["cosmetic", "annoying", "blocks the customer"]),
}


def _option_texts(question: Question) -> list[str]:
    """Each option as the packed row's writer writes it, in its order: a choice's name and description, a
    score's level and description, a noul's no then yes."""
    if isinstance(question, Choice):
        return [name if description in (None, "") else f"{name}: {description}"
                for name, description in zip(question.options, question.descriptions, strict=True)]
    if isinstance(question, Score):
        return [f"{level}: {description}" for level, description in enumerate(question.criteria)]
    assert isinstance(question, Noul)
    false, true = question.descriptions
    return ["no" if false in (None, "") else f"no: {false}", "yes" if true in (None, "") else f"yes: {true}"]


def _positioned(value, least: int = 8):
    if isinstance(value, list):
        entries = [_positioned(entry, least) for entry in value]
        if len(entries) < least:
            return entries
        return [{"_index": at, **entry} if isinstance(entry, dict) else {"_index": at, "value": entry}
                for at, entry in enumerate(entries)]
    if isinstance(value, dict):
        return {key: _positioned(entry, least) for key, entry in value.items()}
    return value


def _summary(questions: dict[str, Question]) -> str:
    lines = []
    for question in questions.values():
        if isinstance(question, Choice):
            described = "; ".join(name if description in (None, "") or description == name
                                  else f"{name}: {description}"
                                  for name, description in zip(question.options, question.descriptions,
                                                               strict=True))
            lines.append(f"- {question.instructions} Options: {described}")
        elif isinstance(question, Score):
            lines.append(f"- {question.instructions} Levels: " + "; ".join(map(str, question.criteria)))
        else:
            lines.append(f"- {question.instructions} (yes or no)")
    return "\n".join(lines)


def packed_context(state, questions: dict[str, Question], *, twice: bool = False) -> tuple[str, list[str]]:
    """The packed row's text as its writer writes it: its context, and each question's text after it."""
    if twice:
        text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
        context = (f"Context:\n{text}\n\nQuestions:\n{_summary(questions)}\n\n"
                   f"Read the same input again before answering:\n\n{text}")
    else:
        context = "Context:\n" + (state if isinstance(state, str)
                                   else json.dumps(_positioned(state), ensure_ascii=False))
    several = len(questions) > 1
    asked = []
    for index, question in enumerate(questions.values()):
        number = f" {index + 1}" if several else ""
        lines = "".join(f"\n({LETTERS[at]}) {text}" for at, text in enumerate(_option_texts(question)))
        asked.append(f"\n\nQuestion{number}: {question.instructions}\nOptions:{lines}\nAnswer{number}: (")
    return context, asked


def packed_reference(encoder, state, questions: dict[str, Question], *, twice: bool = False):
    """The packed row as its writer writes it: its tokens, each question's readout (its cue's last token)
    and each token's block (the context's tokens, those that start in it, block 0; each question its own,
    from 1). The context and the first question are encoded as one text, each later question apart."""
    context, asked = packed_context(state, questions, twice=twice)
    tokens, readouts, blocks = [], [], []
    for index, piece in enumerate(asked):
        if index:
            ids = encoder.encode(piece, add_special_tokens=False)
            blocks += [index + 1] * len(ids)
        else:
            ids, starts, _ = encoder.offsets(context + piece)
            blocks += [0 if start < len(context) else 1 for start in starts]
        tokens += ids
        readouts.append(len(tokens) - 1)
    return tokens, readouts, blocks


@pytest.mark.parametrize("encoder", [ByteTokenizer(), Merging(b"(\n\n"), Merging(b"]}\n\n")],
                         ids=["bytes", "merged-across-questions", "merged-across-the-state"])
@pytest.mark.parametrize("twice", [False, True], ids=["packed", "read-twice-in-blocks"])
def test_a_packed_row_is_its_writers_row_read_at_each_questions_cue(encoder, twice):
    """A request of a choice, a noul and a score in one packed row, under the byte vocabulary and under
    vocabularies merging the text across a question's cue and the next question, or across the state's end
    and the first question: the row's tokens are its writer's, each question encoded apart but the first,
    read with the state; each question is read at its own cue's last token under its letters; and the row
    in blocks splits as its writer splits it, a token across the state's end in the state's block."""
    layout = READ_TWICE if twice else PACKED
    [row] = layout.rows(encoder, SPECIALS, STATE, QUESTIONS)
    tokens, readouts, blocks = packed_reference(encoder, STATE, QUESTIONS, twice=twice)
    assert list(row.tokens) == tokens
    assert [laid.readout for laid in row.questions] == readouts
    assert [laid.label_ids for laid in row.questions] == [
        LETTERED.ids(encoder, len(question.options)) for question in QUESTIONS.values()]
    assert row.blocks == (tuple(blocks) if twice else None)


def test_a_packed_row_of_one_question_writes_it_unnumbered():
    """A packed row that asks one question writes its header and its cue with no number, as its writer
    writes a request of one."""
    [row] = PACKED.rows(ByteTokenizer(), SPECIALS, "short state", {"urgent": QUESTIONS["urgent"]})
    tokens, readouts, _ = packed_reference(ByteTokenizer(), "short state", {"urgent": QUESTIONS["urgent"]})
    assert list(row.tokens) == tokens and [row.questions[0].readout] == readouts


@pytest.fixture(scope="module")
def templated() -> HFTokenizer:
    """A tokenizer of bytes whose chat template has a thinking switch."""
    return HFTokenizer(str(TEMPLATED), local_files_only=True)


LABEL_LIKE = re.compile(r"^(?:\(?[A-Za-z][\).]?|\(?\d{1,3}[\).]?|option[_ ]?\d{1,3}|opt[_ ]?\d{1,3})$", re.I)


def _spelled(text: str) -> str:
    return re.sub(r"[\s_\-]+", " ", text).strip().lower()


def framed_reference(templated: HFTokenizer, state, question: Question) -> list[int]:
    """The framed row as its writer writes it: the chat turn of its system line and the evidence, question
    and options, rendered by the tokenizer's template with its thinking off, then encoded."""
    if isinstance(question, Noul):
        false, true = question.descriptions
        named = [("yes", true), ("no", false)]
    elif isinstance(question, Score):
        named = [(str(level), description) for level, description in enumerate(question.criteria)]
    else:
        named = list(zip(question.options, question.descriptions, strict=True))
    unnamed = isinstance(question, Choice) and all(LABEL_LIKE.match(name) and description
                                                   for name, description in named)
    lines = [description if unnamed else name if not description or _spelled(description) == _spelled(name)
             else f"{name}: {description}" for name, description in named]
    evidence = state if isinstance(state, str) else json.dumps(_positioned(state), ensure_ascii=False)
    evidence = evidence if evidence.strip() else "(none)"
    content = (f"Evidence:\n{evidence}\n\nQuestion: {question.instructions}\nOptions:\n"
               + "\n".join(f"{LETTERS[at]}) {line}" for at, line in enumerate(lines)))
    text = templated.tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False)
    return templated.tokenizer.encode(text, add_special_tokens=False)


@pytest.mark.parametrize(("state", "question"), [
    (STATE, QUESTIONS["team"]), ("", QUESTIONS["urgent"]), (STATE, QUESTIONS["severity"]),
    ("Which city is the capital?", Choice("Pick the capital.", {"A": "Paris", "B": "Rome"})),
    ("A billing ticket.", Choice("Which team?", {"billing": "Billing", "technical": "App faults"})),
], ids=["choice", "noul-on-no-state", "score", "labelled-names", "description-as-name"])
def test_a_framed_row_is_its_writers_turn_read_whole_after_it(templated, state, question):
    """A framed row a question, under the template's chat turn with its thinking off: its tokens are its
    writer's, an empty state written `(none)`, a choice named by labels of its own written by its
    descriptions and a description that is its option's name leaving the name alone; its letters are read
    after the turn's opening of the answer, its last token, and the whole row is one block."""
    [row] = FRAMED.rows(templated, SPECIALS, state, {"asked": question})
    assert list(row.tokens) == framed_reference(templated, state, question)
    [laid] = row.questions
    assert laid.readout == len(row.tokens) - 1
    assert laid.label_ids == LETTERED.ids(templated, len(question.options))
    assert row.blocks == (0,) * len(row.tokens)


TURN = ("{% for message in messages %}[{{ message['role'] }}] {{ message['content'] }}\n{% endfor %}"
        "{% if add_generation_prompt %}[answer] {% endif %}")
"""A chat template of a turn per message, writing each message's content as given."""


def merging_across_questions(directory: Path) -> HFTokenizer:
    """A byte vocabulary under a tokenizer that renders chat templates, but for one merge across the end of
    a question's cue and the start of the next question's text (`(` and a newline), and no split of a text
    before its merges."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    newline = "Ċ"
    vocab = {symbol: at for at, symbol in enumerate(alphabet)} | {"(" + newline: len(alphabet)}
    tokenizer = Tokenizer(models.BPE(vocab, [("(", newline)]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.save(str(directory / "tokenizer.json"))
    config = {"tokenizer_class": "PreTrainedTokenizerFast"}
    (directory / "tokenizer_config.json").write_text(json.dumps(config))
    return HFTokenizer(str(directory), local_files_only=True)


@pytest.mark.parametrize("templated", [False, True], ids=["halves", "chat-template"])
def test_a_framed_packed_row_keeps_each_later_question_a_piece_of_its_own(tmp_path, templated):
    """A packed row framed, by a chat template the tokenizer renders or by the framing's own halves, under a
    vocabulary that merges a question's cue with the next question's text: the text before the turn is read
    with the state and the first question, each later question apart, the last with the text after the
    turn, as the row unframed reads its questions."""
    asked = {"team": QUESTIONS["team"], "severity": QUESTIONS["severity"]}
    context, pieces = packed_context("the state", asked)
    if templated:
        encoder = merging_across_questions(tmp_path)
        framing = Framing(system="Decide.", prefill="", thinking=None, chat_template=TURN)
    else:
        encoder = Merging(b"(\n\n")
        framing = Framing(system="Decide.", prefill="", thinking=None, template=False)
    before, after = framing.around(encoder)
    [row] = dataclasses.replace(PACKED, framing=framing).rows(encoder, SPECIALS, "the state", asked)
    texts = [before + context + pieces[0], *pieces[1:-1], pieces[-1] + after]
    assert list(row.tokens) == [token for piece in texts
                                for token in encoder.encode(piece, add_special_tokens=False)]
    assert list(row.tokens) != encoder.encode("".join(texts), add_special_tokens=False)


def test_a_packed_row_whose_place_is_written_in_braces_writes_it_as_text():
    """A packed row whose questions' places are written in braces (`SegmentLayout.number`, `" {{{}}}"`)
    writes each as text in its header and its cue, whose template is formatted once, its place and its
    labels data, as its writer writes them."""
    numbered = dataclasses.replace(PACKED, number=" {{{}}}")
    asked = {"team": QUESTIONS["team"], "severity": QUESTIONS["severity"]}
    [row] = numbered.rows(ByteTokenizer(), SPECIALS, "the state", asked)
    context, pieces = packed_context("the state", asked)
    braced = [piece.replace(f"Question {place}:", f"Question {{{place}}}:").replace(
        f"Answer {place}:", f"Answer {{{place}}}:") for place, piece in enumerate(pieces, start=1)]
    assert ByteTokenizer().decode(list(row.tokens)) == context + "".join(braced)
    assert [laid.readout for laid in row.questions] == [
        len((context + "".join(braced[:count])).encode()) - 1 for count in (1, 2)]


def test_a_long_lists_entry_of_its_own_place_keeps_it_beside_the_one_written():
    """A list long enough to write its entries' places (`Values.positions`) writes an object's place as its
    first key, and an object holding an `_index` of its own beside its place, its own kept."""
    state = [{"_index": 7, "a": 1}, {"b": 2}, 3]
    written = json.loads(rendered(state, "question", SPECIALS, Values(positions=2)))
    assert written == [{"_index": 0, "value": {"_index": 7, "a": 1}}, {"_index": 1, "b": 2},
                       {"_index": 2, "value": 3}]


def _requests(seed: int) -> list:
    rng = np.random.default_rng([0x14354, seed])
    words = ["one", "two", "three", "four", "five", "six"]
    asked = {"team": Choice("Which team?", ["billing", "technical", "sales"]),
             "tone": Choice("Which tone?", {"calm": None, "angry": "raised voice", "unclear": None})}
    return [PACKED.rows(ByteTokenizer(), SPECIALS, " ".join(rng.choice(words, int(rng.integers(2, 9)))),
                        asked)[0] for _ in range(3)]


@attending("xla")
def test_a_packed_rows_label_readout_reads_each_question_at_its_own_cue():
    """A tied label readout over packed rows of two questions each reads each question's letters at its
    own cue: on par from float64 with the backbone's full logits at each question's readout, the letters'
    columns taken (check 1)."""
    labels = LETTERED.ids(ByteTokenizer(), 3)
    decision = DecisionModel(backbone(), LabelReadout(32, labels))
    inputs = DecisionInputs.collate(_requests(0), SPECIALS.pad)
    assert inputs.readout is not None and inputs.readout.shape == (3, 2)
    variables = {"params": {"backbone": decision.backbone.init(jax.random.key(0), inputs.tokens)["params"],
                            "head": {}}}

    def draw(seed):
        return moved(variables, seed), DecisionInputs.collate(_requests(seed), SPECIALS.pad)

    def full(values, batch):
        logits = jnp.asarray(decision.backbone.apply({"params": values["params"]["backbone"]}, batch.tokens))
        assert batch.readout is not None
        answers = jnp.take_along_axis(logits, batch.readout[..., None], axis=1)
        return jnp.take(answers, jnp.asarray([label for (label,) in labels]), axis=-1)

    assert_as_exact(decision.logits, full, draw, "a packed row's label readout", seeds=READOUT_SEEDS)
