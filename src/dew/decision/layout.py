"""How a state and its questions become the token rows a decision model reads.

A layout places each question's instructions and each of its options at a
span of tokens, which the head reads. `SegmentLayout.marker_row` is Laya's (laya/common.py
`build_sequence`, `build_head` and `parallel_layout` at NandhaKishorM/laya
a4a8921), one row per question: the question, then one marker token before
each option's text, then the state,

    [CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] state [SEP]

and the model scores each option at its marker. The option texts share a
token budget, `head_max_len`, and the state takes what is left of `max_len`.
`SegmentLayout.state_first_row` puts the state first and each marker after its option,
for a causal backbone. `SegmentLayout.joint_row` lays every question of a request in
one row, each option a span of its own.
"""

import bisect
import dataclasses
import functools
import itertools
import json
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, TypeGuard, get_args

import numpy as np
from typing_extensions import get_protocol_members

from dew import _records
from dew._cache import Same
from dew._records import EARLIER_LAYOUTS, JSON
from dew.data.text import HFTokenizer, Offsets, Tokenizer, least_tokens, taken_back
from dew.data.tokens import share_tokens
from dew.decision.questions import Choice, Noul, Question, Score, kind_of
from dew.decision.renderer import (
    Chunk,
    Point,
    Rendered,
    Starting,
    Unit,
    render as rendered_chunks,
    stream_point,
)
from dew.decision.values import (
    LABEL_LIKE,
    alike,
    compact,
    empty_value,
    normalized,
    render,
    rendered,
    written_state,
)

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

    from dew.inputs.condition import ConditionEncoder


class TokenizerSpecials(Protocol):
    """What `Specials.of` reads off a tokenizer, as a transformers tokenizer
    holds it: its special tokens' ids, each None where it has none, and an id's
    token text."""

    @property
    def cls_token_id(self) -> int | None: ...
    @property
    def sep_token_id(self) -> int | None: ...
    @property
    def eos_token_id(self) -> int | None: ...
    @property
    def bos_token_id(self) -> int | None: ...
    @property
    def mask_token_id(self) -> int | None: ...
    @property
    def pad_token_id(self) -> int | None: ...

    def convert_ids_to_tokens(self, ids: int, /) -> str | list[str]: ...


def _holds_specials(tokenizer: "Tokenizer | TokenizerSpecials | PreTrainedTokenizerBase"
                    ) -> TypeGuard[TokenizerSpecials]:
    """Whether `tokenizer` answers what `TokenizerSpecials` declares. Each member is read, not
    looked up statically, since a transformers tokenizer answers its ids through `__getattr__`."""
    return all(hasattr(tokenizer, name) for name in get_protocol_members(TokenizerSpecials))


@functools.lru_cache(maxsize=1 << 14)
def _piece(encoder: Same, text: str) -> tuple[int, ...]:
    """`text`'s tokens under `encoder`, without specials. A layout writes the
    same templates, instructions and options into every row of a corpus, so
    the last 16,384 texts it wrote are kept, and a text the corpus repeats is
    read back while it is among them."""
    return tuple(encoder.value.encode(text, add_special_tokens=False))


@dataclass(frozen=True)
class Specials:
    """The special tokens a layout places.

    They are the row's start token (None for a vocabulary without one), the
    separator, the option marker (and its text, which is removed from anything a
    caller writes), and the padding id.
    """

    begin: int | None
    separator: int
    marker: int
    marker_text: str
    pad: int

    @classmethod
    def of(cls, tokenizer: Tokenizer | TokenizerSpecials) -> "Specials":
        """Return a tokenizer's own special tokens, read off any tokenizer that
        holds them as `TokenizerSpecials` declares, a transformers tokenizer or
        the one an `HFTokenizer` loads among them.

        That is [CLS] or its start token, [SEP] or its end token, [MASK] (or else its
        end token) as the marker, and its padding token or else its end token.
        """
        hf = tokenizer.tokenizer if isinstance(tokenizer, HFTokenizer) else tokenizer
        if not _holds_specials(hf):
            raise ValueError(f"Specials.of reads a tokenizer's special tokens, which this "
                             f"{type(hf).__name__} does not hold; give its Specials explicitly")

        def first(*names: str) -> int | None:
            ids = [getattr(hf, name) for name in names]
            return next((_records.integer(value, name) for value, name in zip(ids, names, strict=True)
                         if value is not None), None)

        end = first("sep_token_id", "eos_token_id")
        if end is None:
            raise ValueError("the tokenizer has neither a separator nor an end token to lay rows out with")

        def or_end(name: str) -> int:
            found = first(name)
            return end if found is None else found

        marker = or_end("mask_token_id")
        return cls(begin=first("cls_token_id", "bos_token_id"), separator=end, marker=marker,
                   marker_text=_records.text(hf.convert_ids_to_tokens(marker), "marker"),
                   pad=or_end("pad_token_id"))


@dataclass(frozen=True)
class Laid:
    """One question as a row lays it out.

    `span` holds the question's own tokens, its instructions, and `options` each
    option slot's tokens, as (start, end) positions in the row. Slot s shows the
    question's option `order[s]`.
    """

    name: str
    kind: int
    """The question's type, numbered as `KINDS` numbers it."""
    span: tuple[int, int]
    options: tuple[tuple[int, int], ...]
    order: tuple[int, ...]
    readout: int | None = None
    """Where a readout of labels reads the question's answer (`Labels`): the position of the row's
    answer cue's last token, or None where the options are read at their own tokens."""
    label_ids: tuple[tuple[int, ...], ...] | None = None
    """Each option slot's label as the token ids a readout reads at `readout`, one a variant
    (`Labels.variants`), or None where no label stands for the options."""


@dataclass(frozen=True)
class Encoded:
    """One row: its tokens and the questions laid out in it.

    In the parallel layout it also holds each token's position and option slot
    (0 for the tokens every option shares).
    """

    tokens: tuple[int, ...]
    questions: tuple[Laid, ...]
    positions: tuple[int, ...] | None
    slots: tuple[int, ...] | None
    state_tokens: int
    """The state's length in tokens, before the layout cut it to fit."""
    state_kept: int
    media: tuple[int, int] | None = None
    """Where the row holds a request's images, as a [start, end) span of its tokens."""
    instructions_cut: int = 0
    """The question's instructions' tokens its layout's declared budget cut (`SegmentLayout.head_max_len`);
    none where they are kept whole."""
    options_cut: int = 0
    """The options' tokens its layout's declared budgets cut (`SegmentLayout.head_max_len`,
    `option_tokens`), over every option; none where each is kept whole."""
    state_cut: int = 0
    """The state's tokens the row's cut removed, over every copy of it the row holds, the whole state
    where the row holds none of it."""
    state_characters_cut: int = 0
    """The state's characters a cut removed where the row's text is encoded whole, over every copy: a
    cut text encodes anew, so its removed tokens are not a count to subtract."""
    options_alike: bool = False
    """Whether a cut left two of a question's options as the same tokens where their whole texts
    differ, which no reading tells apart: such a row is refused (`Layout.refusal`)."""
    context: tuple[int, ...] | None = None
    """The tokens of the context the row reads beside its state, through a backbone's
    cross-attention, or None for none."""
    context_cut: int = 0
    """The tokens of its example's or request's context its room left out (`with_context`): its first tokens
    are read, after a schema in the row's context where it has one."""
    context_given: int = 0
    """The tokens of its example's or request's context, whole (`with_context`), of which it read all but
    `context_cut`."""
    spans_in_context: bool = False
    """Whether the questions' spans are positions in the context, which holds the schema
    (`Schema.stream`), rather than in the row."""
    blocks: tuple[int, ...] | None = None
    """Each token's block (`SegmentLayout.blocks`): 0 on the row before its question, 1 from the
    question to the row's end, or a packed joint row's each question its own from 1 on
    (`SegmentLayout.split`'s `each`), which a backbone that reads blocks attends to whole within each
    (`AttentionMetadata.block_groups`); None for a row read in order."""
    streams: tuple[int, ...] | None = None
    """Each token's stream, its index in the layout's (`stream_names`), which its reads say what each
    token attends to (`Reads`, `Layout.attention`); None for a row read in order."""
    forked: tuple[int, ...] | None = None
    """Each token's document in a row of questions over one state (`dew.decision.shared_state`): 1 the
    shared part, each question's own part one continuing it (`Forks`); None for a row of one document."""
    forked_parents: tuple[int, ...] | None = None
    """With siblings, each token's document's parent in its row (`dew.decision.shared_state.merged`)."""

    @property
    def trimmed(self) -> bool:
        """Whether its layout's budgets cut the question's instructions or options."""
        return self.instructions_cut > 0 or self.options_cut > 0

    @property
    def cuts(self) -> dict[str, int]:
        """The tokens each cut removed from the row, by what it cut (`instructions`, `options`,
        `state`, `context` beside a schema in the row's context), or the characters of a state its row
        encodes whole (`state_characters`), and `options_alike` where its options' cut left two alike;
        empty where the row holds its state and its questions whole. Training counts them in
        its data counters and a server in its own (`dew.data.mixing.CorpusCounts`), alike."""
        kinds = (("instructions", self.instructions_cut), ("options", self.options_cut),
                 ("state", self.state_cut), ("state_characters", self.state_characters_cut),
                 ("context", self.context_cut))
        found = {kind: tokens for kind, tokens in kinds if tokens}
        # A row whose cut left two options alike counts once, an event that removes nothing beside the
        # tokens its options lost (`cut_unit`).
        return {**found, "options_alike": 0} if self.options_alike else found


def _blocked(row: Encoded, *boundaries: int) -> Encoded:
    """`row` with its tokens before the first of `boundaries` block 0, and from each the next block on
    (`Encoded.blocks`)."""
    return dataclasses.replace(row, blocks=tuple(bisect.bisect_right(boundaries, at)
                                                 for at in range(len(row.tokens))))


OPTIONS: Literal["options"] = "options"
"""A question field's axis of one entry per option slot (`QuestionField.shape`)."""


@dataclasses.dataclass(frozen=True)
class QuestionField:
    """One array a row holds along its questions: its name, the shape each question slot holds
    (`OPTIONS` for an axis of one entry per option slot), its dtype, its value in a slot that holds
    no question, and when a row carries it: always, where its options stand under labels
    (`labelled`), in training (`trained`), or where its questions stand in consistency groups
    (`grouped`)."""

    name: str
    shape: tuple[int | Literal["options"], ...]
    dtype: type
    fill: int = 0
    when: Literal["always", "labelled", "trained", "grouped"] = "always"

    def empty(self, questions: int, width: int) -> np.ndarray:
        """The field over `questions` slots of `width` options each, every slot at its fill."""
        shape = tuple(width if isinstance(axis, str) else axis for axis in self.shape)
        return np.full((questions, *shape), self.fill, self.dtype)


QUESTION_FIELDS = (QuestionField("kinds", (), np.int32), QuestionField("questions", (), np.bool_),
                   QuestionField("spans", (2,), np.int32),
                   QuestionField("option_spans", (OPTIONS, 2), np.int32),
                   QuestionField("options", (OPTIONS,), np.bool_),
                   QuestionField("readout", (), np.int32, when="labelled"))
"""The fields along a row's questions a model reads (`DecisionInputs`): `kinds`, `questions` (the
real ones), `spans`, `option_spans`, `options` (the real ones), and where its options stand under
labels (`Labels`) `readout`, each question's answer cue. Every producer, packer and consumer of a
row's questions reads their names, shapes and fills here; a training row extends them
(`dew.decision.rows.TRAINING_FIELDS`)."""


def question_fields(row: Encoded, count: int, width: int, labelled: bool = False) -> dict[str, np.ndarray]:
    """`row`'s questions as fixed-shape arrays (`QUESTION_FIELDS`), `count` question slots of `width`
    option slots each, `readout` where its options stand under labels (`labelled`). A training row
    (`Encoding`) and a served batch (`DecisionInputs.collate`) both read a row through this."""
    fields = {field.name: field.empty(count, width) for field in QUESTION_FIELDS
              if field.when == "always" or (field.when == "labelled" and labelled)}
    for slot, laid in enumerate(row.questions):
        fields["kinds"][slot], fields["questions"][slot], fields["spans"][slot] = laid.kind, True, laid.span
        fields["option_spans"][slot, : len(laid.options)] = laid.options
        fields["options"][slot, : len(laid.options)] = True
        if labelled:
            assert laid.readout is not None, "a labelled row says where its answer is read"
            fields["readout"][slot] = laid.readout
    return fields


class _Pieces:
    """An encoder whose texts the renderer reads through the layout's cache of pieces (`_piece`):
    a corpus's rows repeat their templates, instructions and options."""

    def __init__(self, encoder: Tokenizer):
        self.same = Same(encoder)

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return list(_piece(self.same, text))


MEDIA_MARK = ("media",)
"""The mark of a row's images (`Encoded.media`), which no question's mark, a `(name, part)` pair, is."""

INSTRUCTIONS_MARK = "instructions"
"""The part of a question's mark that its instructions take, beside its options' slots."""
CUE_MARK = "cue"
"""The mark of a question's answer cue in a packed joint row, at whose last token its labels are read."""
QUESTION_POINT = "question"
"""The point, under `Starting`, where a packed joint row's question opens its block
(`SegmentLayout.split`)."""


class ContextReader:
    """A run's configured context encoder (`DecisionModel.context`) as a data step or a task reads a row's
    context with it (`context_tokens`): its tokenization, and its count of a text's tokens before that cuts
    them (`ConditionEncoder.token_counts`). Its identity, which a data plan states, is the encoder's
    tokenization's (`ConditionEncoder.dependencies`), not its weights, so a plan neither hashes a tower nor
    changes as it trains."""

    def __init__(self, encoder: "ConditionEncoder"):
        self.encoder = encoder

    def dependencies(self) -> Mapping[str, object]:
        return self.encoder.dependencies()


def context_tokens(reader: "Tokenizer | ContextReader", context: JSON | None) -> tuple[np.ndarray, int]:
    """A context's tokens as a row reads them, and how many it is whole: its text's (`render`) by the
    decision's tokenizer, without specials, all of them; or by a run's configured context encoder
    (`ContextReader`), the tokens its tokenization keeps and its count before that cut them; none for no
    context. A row keeps those its cross-attention has room for (`with_context`), the rest a cut."""
    if context is None:
        return np.zeros(0, np.int32), 0
    match reader:
        case ContextReader(encoder=encoder):
            codes = encoder.tokenize([render(context)])
            kept = np.asarray(codes["input_ids"][0][np.asarray(codes["attention_mask"][0]) != 0], np.int32)
            return kept, int(encoder.token_counts([render(context)])[0])
        case _:
            tokens = np.asarray(rendered_chunks([Chunk(render(context))], reader, "pieces").tokens, np.int32)
            return tokens, len(tokens)


def with_context(rows: Sequence[Encoded], tokenizer: "Tokenizer | ContextReader", context: JSON | None,
                 length: int | None) -> list[Encoded]:
    """`rows` with the context a backbone's cross-attention of `length` context tokens reads beside
    each (None: a backbone with none): a schema laid out as the rows' context (`Schema.stream`), read
    whole, then `context`, a request's or an example's own, in the room the schema leaves, or `length`
    where no schema is; of a context longer than its room its first tokens, the rest cut and counted
    (`Encoded.context_cut`, a `context` cut a run's data report counts and a served answer states). The
    one resolution of a row's context, which a run's encoding and a task's admission both read, its
    context tokenized by `tokenizer`, the decision's or the run's context encoder (`context_tokens`).
    Refused (ValueError): a context with no cross-attention to read it, and a schema longer than `length`."""
    if any(row.spans_in_context for row in rows):
        if length is None:
            raise ValueError("a schema read as the row's context needs a backbone with cross-attention "
                             "layers to read it (Pretrained.with_cross_attention)")
        given, whole = context_tokens(tokenizer, context)
        beside = []
        for row in rows:
            if row.context is None:
                raise ValueError("a row whose questions are laid out in its context carries no context")
            if len(row.context) > length:
                raise ValueError(f"the schema needs {len(row.context)} context tokens, more than the "
                                 f"{length} the backbone's cross-attention reads")
            # The schema first, so its spans stand where it laid them; the context in the room it leaves.
            kept = given[:length - len(row.context)]
            beside.append(dataclasses.replace(row, context=(*row.context, *kept.tolist()),
                                              context_cut=whole - len(kept), context_given=whole))
        return beside
    if context is None:
        return list(rows)
    if length is None:
        raise ValueError("a request's context is read by a backbone's cross-attention, which this "
                         "backbone does not have")
    given, whole = context_tokens(tokenizer, context)
    kept = tuple(given[:length].tolist())
    return [dataclasses.replace(row, context=kept, context_cut=whole - len(kept), context_given=whole)
            for row in rows]


def _conversation(state: JSON) -> bool:
    """Whether `state` is a conversation, a list of turns, which keeps its newest turns (Laya's agent)."""
    match state:
        case list():
            return True
        case _:
            return False


def _least(name: str, value: int, least: int) -> None:
    """Refuse a layout budget `name` that is not an integer of at least `least` tokens."""
    if type(value) is not int or value < least:
        raise ValueError(f"a layout's {name} is a whole number of at least {least} tokens, got {value!r}")


def _slots(count: int, order: Sequence[int] | None) -> list[int]:
    slots = list(range(count)) if order is None else [int(slot) for slot in order]
    if sorted(slots) != list(range(count)):
        raise ValueError(f"an option order is a permutation of the {count} options, got {slots}")
    return slots


@dataclass(frozen=True)
class Bounds:
    """The most rows (`segments`), questions and options one packed window holds;
    `options` is None where the layout trims a question's options to share a
    budget rather than giving each tokens of its own (`SegmentLayout`), or lays
    them on each question's grid uncompacted (a packed joint row's)."""

    segments: int
    questions: int
    options: int | None


@dataclass(frozen=True)
class Layout:
    """How a state and its questions become rows of tokens that fit `max_len` (`fits`)."""

    max_len: int = 512

    def __post_init__(self) -> None:
        _least("max_len", self.max_len, 1)

    @property
    def joint(self) -> bool:
        """Whether every question of a request shares one row, rather than one row each."""
        return False

    @property
    def packed(self) -> bool:
        """Whether its joint row writes each question by its own segments, read at its own cue
        (`SegmentLayout.packed`)."""
        return False

    @property
    def images(self) -> bool:
        """Whether a row holds a request's images, each as the backbone's processor
        writes and expands one (`Processor.image_text`)."""
        return False

    def state(self, encoder: Tokenizer, specials: Specials, state: JSON) -> tuple[int, ...]:
        """Return the state's tokens, which every question of a request shares."""
        raise NotImplementedError

    def rows(self, encoder: Tokenizer, specials: Specials, state: JSON, questions: Mapping[str, Question],
             *, orders: Mapping[str, Sequence[int]] | None = None, media: Sequence[int] = (),
             tokens: Sequence[int] | None = None, request: Mapping[str, Question] | None = None
             ) -> list[Encoded]:
        """Lay out `questions` about `state`, each question's options in its `orders` entry.

        Slot s of a question shows its option order[s]; a question `orders` does not
        name keeps its own order (or the layout's). `media` are the tokens the
        backbone's processor gave a request's images, which a layout with an
        `image` text places in the row. `tokens` are the state's (`state`),
        where the caller has them already. `request` is the whole request the
        questions are asked from, as a summary of it writes it
        (`RequestSummary`): `questions` where None, every question a server
        is asked, and a training read's every question where it lays out its
        labelled ones.
        """
        raise NotImplementedError

    def fits(self, row: Encoded) -> bool:
        """Whether `row` is within `max_len`. A layout cuts the state to fit
        and keeps a schema whole, so a row whose schema alone passes
        `max_len` does not fit: training leaves its example out (`Fit`),
        counted as unfit, and a task refuses it."""
        return len(row.tokens) <= self.max_len

    def refusal(self, row: Encoded, context_length: int | None = None) -> str | None:
        """Why training leaves `row` out, or None where it trains: `unfit`, past `max_len` (`fits`), or,
        where its questions are its context's (`Encoded.spans_in_context`), past the `context_length`
        tokens its backbone's cross-attention reads (`with_context`); or `options_alike`, where a
        declared cut left two options the same tokens, which no reading tells apart. Training counts it
        under the reason (`dew.data.mixing.CorpusCounts`); a server refuses an unfit request under the
        same reason, and answers one whose options its release's budgets cut alike as the release does,
        the cut in its usage."""
        if not self.fits(row) or (row.spans_in_context and context_length is not None
                                  and len(row.context or ()) > context_length):
            return "unfit"
        return "options_alike" if row.options_alike else None

    def shortest_row(self, encoder: Tokenizer, specials: Specials) -> tuple[int, int]:
        """The tokens of the row `bounds` counts by, one one-option question about an empty state laid
        out with room to spare, and its context's (its schema where the row reads it there): no window
        shorter, nor a context, holds its bounds."""
        return self._laid_size(encoder, specials, 1, empty=self.state(encoder, specials, ""))

    def _laid_size(self, encoder: Tokenizer, specials: Specials, *options: int,
                   empty: Sequence[int]) -> tuple[int, int]:
        """A row's tokens and its context's, of a question of each of `options` one-option questions about
        an empty state, its tokens `empty`, laid out with room to spare (`bounds`)."""
        roomy = dataclasses.replace(self, max_len=1 << 30)
        asked = {f"q{index}": Choice("x", [str(option) for option in range(count)])
                 for index, count in enumerate(options)}
        laid = roomy.rows(encoder, specials, "", asked, tokens=empty)
        return sum(len(row.tokens) for row in laid), sum(len(row.context or ()) for row in laid)

    def row_questions(self, questions: int) -> int:
        """The most questions a row of this layout holds where an example asks `questions`: all of them,
        a row an example."""
        return questions

    @property
    def spans_in_context(self) -> bool:
        """Whether its rows write their questions to their contexts, which their cross-attention reads,
        their spans the contexts' (`Encoded.spans_in_context`)."""
        return False

    @property
    def attention(self) -> "tuple[tuple[tuple[int, ...], ...], int] | None":
        """What each of its rows' tokens reads as the model lowers it (`DecisionInputs.reads`,
        `fragments`), where its rows stand in streams (`Reads`); None for rows read in order."""
        return None

    def bounds(self, encoder: Tokenizer, specials: Specials, context_length: int | None = None,
               segments: int | None = None, context_window: int | None = None) -> Bounds:
        """The most rows, at most `segments`, questions and options a window of `max_len` tokens
        packs, from the fewest tokens each takes in this layout: a row of one
        one-option question about an empty state, and what one more option or
        one more one-option question adds to it, laid out with room to spare
        so that nothing is cut. A window of m rows then holds at most m
        questions and m options in m rows' tokens, and each further question
        or option takes its own. The packer holds every window to these
        bounds, so a row shorter still starts a new window rather than
        outgrowing one. Where the questions are laid out in the row's context
        (`Encoded.spans_in_context`), each row reads a context of its own of at most `context_length`
        tokens (`DecisionInputs.context_segments`), the window's contexts at most `context_window` (one
        row's where none is given): a window holds as many rows as its tokens hold, and as many questions
        and options as its contexts do, a context's schema of one question taking the place a row's
        tokens take along them.

        A packed joint row (`SegmentLayout.packed`) writes each question's place and its options' labels in
        its text, which a vocabulary can merge at any question, so no question's tokens say what a later
        one's take: its questions are bounded by what holds of every row, each read at a token of its own
        (`Laid.readout`, its cue's last), so a window holds no more questions than tokens; its options lie
        on each question's grid, as a question row's do, which no window compacts (`options` None)."""
        roomy = dataclasses.replace(self, max_len=1 << 30)
        empty = self.state(encoder, specials, "")
        probe = roomy.rows(encoder, specials, "", {"q": Choice("x", ["0"])}, tokens=empty)
        in_context = probe[0].spans_in_context
        if in_context and context_length is None:
            raise ValueError("a layout that reads its questions in the row's context is bounded by the "
                             "context's length; give its context_length")

        def size(*options: int) -> tuple[int, int]:
            return self._laid_size(encoder, specials, *options, empty=empty)

        row, held = size(1)
        if row > self.max_len:
            raise ValueError(f"max_len={self.max_len} holds no row of a {type(self).__name__}, whose "
                             f"shortest is {row} tokens")
        most = self.max_len // row if segments is None else min(segments, self.max_len // row)
        if self.packed:
            return Bounds(most, self.max_len, None)
        if in_context:
            assert context_length is not None
            if held > context_length:
                raise ValueError(f"context_length={context_length} holds no row's schema of a "
                                 f"{type(self).__name__}, whose shortest is {held} tokens")
            # Its questions and options stand along the window's contexts, each row's schema its own.
            budget, row = context_window or context_length, held
            question, option = size(1, 1)[1] - held, size(2)[1] - held
        else:
            budget = self.max_len
            question, option = size(1, 1)[0] - row, size(2)[0] - row
        rows = range(1, min(most, budget // row) + 1)
        each = min(option, question)
        options = None if each <= 0 else max(count + int((budget - count * row) // each) for count in rows)
        # Its rows are as many as its tokens hold; their questions and options, those their stream holds.
        return Bounds(most, max(count + (budget - count * row) // question for count in rows), options)


LETTERS = tuple(chr(ord("A") + index) for index in range(26))


LABEL_NAMES = (*LETTERS, *(first + second for first in LETTERS for second in LETTERS))
"""Every label, in order: `A` to `Z`, then `AA`, `AB`, ..., `ZZ`, as a release's slots name them."""


def label_names(count: int) -> tuple[str, ...]:
    """The first `count` labels of `LABEL_NAMES`."""
    if count > len(LABEL_NAMES):
        raise ValueError(f"{count} options outnumber the {len(LABEL_NAMES)} labels")
    return LABEL_NAMES[:count]


@dataclass(frozen=True)
class Labels:
    """Options rendered as lettered lines, read at the row's answer cue by a readout of the labels'
    logits (`dew.decision.head.LabelReadout`, `SlotReadout`): slot s as `{name}. {text}` on a line of
    its own, its span the whole line, and after the options the `cue`, whose last token the readout
    reads. Each label is read as the token id of each of `variants`, a template of its name (`{}`): a
    release's slot is one variant, its name after a space; a readout groups several as one. A variant
    that spells as other than one token is refused, and so are two labels spelled as one token (a
    vocabulary that spells both as its unknown token), which no readout tells apart.

    `names` are the labels in slot order, a release's own list where it names its slots otherwise
    (one that leaves out the pairs its tokenizer spells as two tokens), or `label_names`' where unset;
    the lines and the ids both read them (`names_for`), and a question with more options than they
    name is refused."""

    cue: str = "\nAnswer:"
    variants: tuple[str, ...] = (" {}",)
    names: tuple[str, ...] | None = None

    def names_for(self, count: int) -> tuple[str, ...]:
        """The first `count` labels."""
        if self.names is None:
            return label_names(count)
        if count > len(self.names):
            raise ValueError(f"{count} options outnumber the layout's {len(self.names)} labels")
        return self.names[:count]

    def capacity(self, encoder: Tokenizer) -> int:
        """How many options these labels letter under `encoder`: their own names, or every name of
        `LABEL_NAMES` it spells apart (`spelled`)."""
        if self.names is not None:
            return len(self.names)
        return len(self._spelled_apart(encoder))

    def _spelled_apart(self, encoder: Tokenizer) -> list[str]:
        """The names of `LABEL_NAMES` whose every variant `encoder` spells as one token that no earlier such
        name's holds."""
        same, taken, named = Same(encoder), set[int](), list[str]()
        for name in LABEL_NAMES:
            pieces = [_piece(same, variant.format(name)) for variant in self.variants]
            if all(len(piece) == 1 for piece in pieces) and not taken & {piece[0] for piece in pieces}:
                taken.update(piece[0] for piece in pieces)
                named.append(name)
        return named

    def spelled(self, encoder: Tokenizer, count: int) -> "Labels":
        """These labels named for `encoder`: themselves where they name their own, else the first `count` of
        `LABEL_NAMES` whose every variant `encoder` spells as one token of its own, skipping those it
        spells as two (Qwen3.5 spells " BQ" as two, and 570 of the 702 as one) or as an earlier name's
        (a vocabulary's unknown token), so a run letters as many options as its tokenizer tells apart.
        Fewer than `count` such names is refused."""
        if self.names is not None:
            return self
        named = self._spelled_apart(encoder)
        if count > len(named):
            raise ValueError(f"{count} options outnumber the {len(named)} labels this tokenizer spells as "
                             f"one token each, apart (of {len(LABEL_NAMES)})")
        return dataclasses.replace(self, names=tuple(named[:count]))

    def ids(self, encoder: Tokenizer, count: int) -> tuple[tuple[int, ...], ...]:
        """Each of the first `count` labels' ids, one a variant; two labels of one id are refused."""
        same = Same(encoder)
        found, owners = [], dict[int, str]()
        for name in self.names_for(count):
            ids = []
            for variant in self.variants:
                spelled = variant.format(name)
                pieces = _piece(same, spelled)
                if len(pieces) != 1:
                    raise ValueError(f"the label {spelled!r} spells as {len(pieces)} tokens, not one")
                if owners.setdefault(pieces[0], name) != name:
                    raise ValueError(f"the labels {owners[pieces[0]]!r} and {name!r} spell as one token "
                                     f"({pieces[0]}), which no readout tells apart")
                ids.append(pieces[0])
            found.append(tuple(ids))
        return tuple(found)


class _Unread:
    """The state of a row written from its tokens alone (`SegmentLayout.encode`), which gives no text
    to render, apart from a state of JSON null, which renders as any state does."""


_UNREAD = _Unread()


JOINT_ROW = "joint row"
"""The metadata mark of a `SegmentLayout` field only the joint row reads (`SegmentLayout.joint_row`), which a
row a question holds at its default."""

QUESTION_ROW = "question row"
"""The metadata mark of a `SegmentLayout` field only a row a question reads, which a joint row holds at its
default (`SegmentLayout.joint_row`)."""

NUMBER = " {}"
"""A packed joint row's question's place as its segments write it by default (`SegmentLayout.number`)."""

type SplitAt = Literal["part", "question", "whole", "each"]
"""Where a row splits into the blocks its backbone reads (`SegmentLayout.split`): a question row at its
second part, at its question, or nowhere, the whole row one block; a packed joint row nowhere, or at each
question (`each`)."""

type OptionText = Literal["named", "described"]
"""How a question row writes a choice's option (`SegmentLayout.option_text`): its key beside its
description, or its description alone."""

type Form = Literal["marker", "state_first", "joint"]
"""The row a `SegmentLayout` writes: Laya's marker row (the question, a marker before each option, then the
state, for a bidirectional backbone), a state-first row (for a causal backbone), each a row a question;
or the joint row, every question of a request in one row."""


@dataclass(frozen=True)
class SegmentLayout(Layout):
    """A decision layout, one of three rows (`form`, decision-inputs.md §1): a row per question, scored at
    one marker token per option or under labels (`marker_row`, `state_first_row`), or the joint row of
    every question of a request (`joint_row`). A row per question:

    Each option is rendered as text (`option_text`: `key: description` for a choice, or its
    description alone, `level i: description` for a score, `false: ...` and `true: ...` for a noul).
    The question, its instructions and options, is kept whole, and the state
    fills the rest of `max_len`; a list state (a conversation) keeps its end, and
    any other state keeps its start. A question that alone passes `max_len` is a
    row that does not fit, which training leaves out and a task refuses, each
    counting it (`Layout.refusal`); its text is never cut silently.

    A layout may declare budgets for the question, as Laya's release does: each
    option cut to `option_tokens`, and where the options exceed `head_max_len`
    minus 16 tokens every option cut evenly to fit and the instructions given
    what the options leave, at least 8 tokens. Each cut is counted
    (`Encoded.instructions_cut`, `options_cut`), and a row whose cut leaves two options alike is
    refused (`Encoded.options_alike`).

    `parallel` starts every option at the same position and lets no option attend
    to another, so the options' order does not affect their scores; whatever
    follows the options continues after the longest one.
    """

    form: Form = dataclasses.field(default="marker", metadata={"derived": "head and backbone"})
    """Which of the three rows it writes (`Form`): Laya's marker row, a state-first row, each a row a
    question, or the joint row of every question; built by its constructor (`marker`, `state_first`,
    `joint`), which gives each its own defaults."""
    max_state_tokens: int | None = dataclasses.field(default=None, metadata={JOINT_ROW: True})
    """The most tokens the joint row's state keeps (`joint`), or None for what the row's other parts leave
    of `max_len`; a row a question holds no cap of its own."""
    head_max_len: int | None = dataclasses.field(default=None, metadata={QUESTION_ROW: True})
    """The tokens the question, its instructions and its options, may take, as a release declares it
    (Laya's 192), or None to keep the question whole."""
    option_tokens: int | None = dataclasses.field(default=None, metadata={QUESTION_ROW: True})
    """The most tokens one option keeps, as a release declares it (Laya's 48), or None to keep each
    whole."""
    parallel: bool = dataclasses.field(default=False, metadata={QUESTION_ROW: True})
    labels: Labels | None = dataclasses.field(default=None, metadata={QUESTION_ROW: True, "derived": "head"})
    """Options rendered as lettered lines and read at an answer cue (`Labels`), or None for a marker
    after each option, read at the marker."""
    segments: "tuple[RowSegment, ...] | None" = None
    """A row's text as segments of its own (`dew.decision.renderer`): a question row's, read at its labels'
    readout at the row's last token, or None for the layout's own text; the joint row's user turn
    (`JOINT_SEGMENTS` by default)."""
    unit: Unit = dataclasses.field(default="pieces", metadata={QUESTION_ROW: True})
    """How `segments`' text is encoded: piece by piece, or whole (`dew.decision.renderer`)."""
    framing: "Framing | None" = None
    """The conversation `segments`' text is the user's turn of, or None for none (a joint row's turn is
    always one: `Framing()` by default)."""
    blocks: bool = dataclasses.field(default=False,
                                     metadata={QUESTION_ROW: True, "derived": "source attention"})
    """Whether each row splits into two blocks (`Encoded.blocks`), its parts as `segments` order them:
    a state-first row's state, and its question from its header to the row's end, a published slot
    release's prefix and suffix (serve.patch `block_ids`); a question-first row's question, and its
    state from the state's first token to the row's end (the `Text` between them keeps to the part it
    follows). A backbone that reads blocks attends to each whole, and the second to the first in
    order. Off, every row is read in order."""

    split: SplitAt | None = dataclasses.field(default=None,
                                                                          metadata={QUESTION_ROW: True})
    """Where a row in `blocks` splits: at its second part (`part`, a row of segments' own law: a
    state-first row's question from its header on, a question-first row's state from its first token
    on), at its question's first token (`question`, the built-in rows'), or nowhere, the whole row one
    block its backbone reads both ways (`whole`); a packed joint row (`packed`) at each question
    (`each`, its own law: the parts every question shares one block, then each question one, a token in
    the block its first character is in, each block reading the earlier ones in order) or nowhere. None
    takes the layout's own law. A row read in order (`blocks` off) splits nowhere, so it states none."""

    order: "RowOrder | None" = dataclasses.field(default=None, metadata={QUESTION_ROW: True})
    """The order the layout's own row writes its parts in (`built_in`), each part as the built-in row
    writes it, its begin token, separators, header, budgets and a conversation's kept end alike: the
    state first, the question first, or the state, the question and the state again (`re_read`, each
    copy its share of the room); None takes the layout's own (`SegmentLayout.state_first_row`'s state first,
    `SegmentLayout.marker_row`'s question first). A row of its own `segments` states its own order."""

    reads: "Reads | None" = dataclasses.field(default=None, repr=False, metadata={_records.ADDED: True})
    """Which of the row's streams each reads (`Reads`), where its question's segments stand in a stream
    of the row's own (`Instructions.stream`); None for a row read in order."""

    option_text: OptionText = dataclasses.field(
        default="named", repr=False, metadata={QUESTION_ROW: True, _records.ADDED: True})
    """How a choice's option is written (`options`): `named`, its key and its description
    (`key: description`), as Laya's release reads its rows; or `described`, its description alone, the
    option's text, which a fresh head reads (`default_layout`), so a key that only identifies the
    option (`option_0`) writes nothing the row reads. An option with no description is its key."""

    number: str = dataclasses.field(default=NUMBER, repr=False,
                                    metadata={JOINT_ROW: True, _records.ADDED: True})
    """What `{number}` writes in a packed joint row's question segments (`packed`: its text, its
    instructions' headers and its cue): this, filled with the question's place in the row from 1, where
    the row asks several questions, and nothing where it asks one."""
    shared_state: int | None = dataclasses.field(default=None, repr=False,
                                                 metadata={QUESTION_ROW: True, _records.ADDED: True})
    """The most questions a row asks over one copy of their request's state (`dew.decision.shared_state`):
    one at 1, and where None, unstated, one too, as before rows shared a state, until what reads its rows
    states it (`shared_for`)."""
    siblings: bool = dataclasses.field(default=False, repr=False,
                                       metadata={QUESTION_ROW: True, _records.ADDED: True})
    """Whether a question of a row of several (`shared_state`) also reads the ones before it in its row,
    whole (`dew.decision.shared_state.fork_depth`); off, each reads the shared part and itself."""
    streamed: bool = dataclasses.field(default=False, repr=False,
                                       metadata={QUESTION_ROW: True, "record": False})
    """Whether its rows over one state stand in streams, as a data plan before 12 laid them, where they
    now stand as documents continuing the shared part; the plan's version states which, no record of the
    layout does (`dew.decision.shared_state`)."""

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.number != NUMBER and not self.packed:
            raise ValueError("number writes a packed joint row's questions' places; this row writes none")
        if self.joint:
            self._joint_post_init()
            return
        if self.max_state_tokens is not None:
            raise ValueError("max_state_tokens caps the joint row's state; a row a question holds its state "
                             "to what its question leaves")
        if self.shared_state is not None or self.siblings or self.streamed:
            from dew.decision.shared_state import check_sharing

            check_sharing(self)
        if self.head_max_len is not None:
            _least("head_max_len", self.head_max_len, 1)
        if self.option_tokens is not None:
            _least("option_tokens", self.option_tokens, 1)
        if self.segments is not None:
            kinds = [type(segment) for segment in self.segments]
            others = sorted({type(segment).__name__ for segment in self.segments
                             if not isinstance(segment, QUESTION_KINDS)})
            if others:
                raise ValueError(f"a question row holds no schema and no images, so it has no place for "
                                 f"{others}; its parts are {[kind.__name__ for kind in QUESTION_KINDS]}")
            if kinds.count(Instructions) != 1 or kinds.count(OptionLines) != 1 or kinds.count(AnswerCue) > 1:
                raise ValueError("a question row's segments hold its instructions and its options once, and "
                                 f"its cue at most once, not {[kind.__name__ for kind in kinds]}; a "
                                 "question written once more is an `Again`")
        lines = self._lines
        if lines.marker == "none" and self.labels is None:
            raise ValueError("a question row whose options carry no marker reads them under labels (labels=)")
        if lines.marker != "none" and self.labels is not None:
            raise ValueError("a question row reads its options at their markers or under labels, not both")
        if self.parallel and lines.join:
            raise ValueError("parallel options start at one position, so no text stands between them; "
                             "their lines join with nothing")
        if (self.head_max_len is not None or self.option_tokens is not None) and self._unit != "pieces":
            raise ValueError("a question's budgets cut its pieces' tokens, which a row encoded whole has "
                             "none of")
        if self.blocks and self.parallel:
            raise ValueError("blocks and parallel options each say what a row's tokens read; a row takes one")
        if self.spans_in_context and (self.parallel or any(
                isinstance(segment, OptionLines) and segment.marker != "none" for segment in self.written)):
            raise ValueError("options read at their positions or markers stand in the row's tokens, which a "
                             "question written to the context leaves; read them under labels")
        if self.spans_in_context and self.blocks and self.split != "whole":
            raise ValueError("a row whose question is its context splits at no question; read it whole "
                             "(split='whole')")
        if self.split is not None and not self.blocks:
            raise ValueError(f"split={self.split!r} says where a row in blocks splits; this layout's rows "
                             "are read in order, as a backbone whose attention reads no blocks reads them "
                             "(a block_bidirectional --source.attention lays a run's rows in blocks)")
        if self.split == "each":
            raise ValueError("split='each' splits a packed joint row at each of its questions; a row a "
                             "question splits at its second part, at its question or nowhere")
        if self.order is not None and self.segments is not None:
            raise ValueError("order= writes the layout's own row in an order; segments= write a row of their "
                             "own, in the order they are given")
        if self.reads is not None and (self.parallel or self.blocks):
            raise ValueError("a row's reads say what each of its tokens reads, as parallel options and "
                             "blocks do; a row takes one")
        _streamed(self.written, self.reads)

    @property
    def packed(self) -> bool:
        """Whether its joint row writes each question by question segments of its own (`Instructions`,
        `OptionLines`, `AnswerCue`), read under labels at its own cue, rather than in a schema (`Schema`):
        the packed joint row (`joint_row`)."""
        return self.joint and any(isinstance(segment, OptionLines) for segment in self.segments or ())

    @property
    def written(self) -> "tuple[RowSegment, ...]":
        """The row's parts in order: its own `segments`, which its checks hold to its row's parts
        (`QUESTION_KINDS`, `JOINT_KINDS`, `__post_init__`), or the layout's built-in row (`built_in`)."""
        if self.segments is not None:
            return tuple(self.segments)
        return built_in(self.labels, self.order or ("state_first" if self._state_first else "question_first"))

    @property
    def _unit(self) -> Unit:
        """How the row's text is encoded: `unit` for a row of segments, the built-in row piece by piece."""
        return self.unit if self.segments is not None else "pieces"

    @property
    def _lines(self) -> "OptionLines":
        return next(segment for segment in self.written if isinstance(segment, OptionLines))

    def state(self, encoder: Tokenizer, specials: Specials, state: JSON) -> tuple[int, ...]:
        """Return the state's tokens, which every question of a request shares: as the row renders its
        state (`_state_render`)."""
        return tuple(encoder.encode(rendered(state, self._state_render, specials), add_special_tokens=False))

    @property
    def _state_render(self) -> "Render":
        """How the layout renders its state where a row reads the request's tokens of it (`state`): a joint
        row's sorted compact JSON, a question row's text."""
        return "compact" if self.joint else "question"

    def row_questions(self, questions: int) -> int:
        """As many of them as one row asks over one state: all of them in the joint row, else as many as
        share it (`shares`, `streamed`: `shared_state`), else one."""
        if self.joint:
            return questions
        if self.shared_state is not None and (self.shares or self.streamed):
            return min(questions, self.shared_state)
        return 1

    @property
    def shares(self) -> bool:
        """Whether a request's questions share one copy of its state in their rows as documents
        continuing it (`shared_state`, stated past one); rows in streams share it otherwise
        (`streamed`)."""
        from dew.decision.shared_state import forkable

        return (self.shared_state is not None and self.shared_state > 1 and not self.streamed
                and forkable(self))

    @property
    def spans_in_context(self) -> bool:
        """Whether its row writes its question to its context (`Instructions.stream`), a joint row its
        schema (`Schema.stream`)."""
        return any(isinstance(segment, Instructions | Schema) and segment.stream == "context"
                   for segment in self.written)

    @property
    def attention(self) -> "tuple[tuple[tuple[int, ...], ...], int] | None":
        """Its rows' reads over their streams (`streamed_attention`), or of rows in streams over one state
        (`streamed`, `dew.decision.shared_state.stream_reads`)."""
        from dew.decision.shared_state import stream_reads

        return stream_reads(self) if self.streamed else streamed_attention(self.reads, self.written)

    def rows(self, encoder: Tokenizer, specials: Specials, state: JSON, questions: Mapping[str, Question],
             *, orders: Mapping[str, Sequence[int]] | None = None, media: Sequence[int] = (),
             tokens: Sequence[int] | None = None, request: Mapping[str, Question] | None = None
             ) -> list[Encoded]:
        if media and not any(isinstance(segment, Media) for segment in self.written):
            raise ValueError(f"a {self.form} row of these segments has no place for images")
        if tokens is None and self._unit == "pieces":
            # The request's questions share its state, encoded once for them all.
            tokens = self.state(encoder, specials, state)
        # Its rows' groups of questions: every question in the one joint row, which its schema writes, else
        # each in a row of its own, which its question segments write.
        groups = ([dict(questions)] if self.joint
                  else [{name: question} for name, question in questions.items()])
        asking = questions if request is None else request
        own = [self._written(encoder, specials, group, orders or {}, state=state, tokens=tokens,
                             conversation=_conversation(state), request=asking, media=media)
               for group in groups]
        from dew.decision.shared_state import over_one_state

        return over_one_state(own, self)

    def encode(self, encoder: Tokenizer, specials: Specials, question: Question,
               state: Sequence[int], *, conversation: bool = False,
               order: Sequence[int] | None = None, name: str = "") -> Encoded:
        """Lay out `question` over the state's tokens `state` (`state`, a row of one copy of the state
        rendered as the layout renders it), with its options in `order` (`rows`).

        Slot s shows option order[s]; None keeps the question's order. A `conversation` keeps the end of
        the state instead of its start. A layout with a summary of the request (`RequestSummary`) lays
        its rows by `rows`, which holds every question: one question has none to summarize."""
        if any(isinstance(segment, RequestSummary) for segment in self.written):
            raise ValueError("a layout with a summary of the request lays its rows by `rows`, which holds "
                             "every question of the request; `encode` has one")
        return self._written(encoder, specials, {name: question}, {} if order is None else {name: order},
                             state=_UNREAD, tokens=state, conversation=conversation)

    def _written(self, encoder: Tokenizer, specials: Specials, questions: Mapping[str, Question],
                 orders: Mapping[str, Sequence[int]], *, state: JSON | _Unread, tokens: Sequence[int] | None,
                 conversation: bool, request: Mapping[str, Question] | None = None,
                 media: Sequence[int] = ()) -> Encoded:
        """A row of `questions` (`rows`: every question of a joint row, a question row's one) written by its
        parts (`written`), framed by `framing` and encoded by `unit` (`dew.decision.renderer`): the one
        render of every layout's row. A question row's question is written by its question segments and
        read at its markers or at its last token under labels; a joint row's questions by its schema
        (`Schema`), each read at its own marks.

        The question's declared budgets cut its pieces as Laya's release does (`_budgeted`); the state
        takes what the rest of the row leaves of `max_len`, each copy cut as its `State` keeps it, and a
        row that no cut fits is left to `fits`. A single copy rendered as the layout's own state reads
        the request's precomputed `tokens` where it gives them. The built-in row is written piece by
        piece, unframed, as a release writes it; `unit` and `framing` are a row of segments' own."""
        segments, labels, unit = self.written, self.labels, self._unit
        request = dict(questions) if request is None else request
        slots = {name: self._slots_of(question, orders.get(name)) for name, question in questions.items()}
        # A question row's one question, which its question segments write.
        asked = None if self.joint else _Asked.of(self, *next(iter(questions.items())), slots, specials)
        split = self.split or ("each" if self.packed else "question" if self.segments is None else "part")
        parts = [segment for segment in segments if isinstance(segment, (State, Instructions))]
        question_first = bool(parts) and isinstance(parts[0], Instructions) and any(
            isinstance(segment, State) for segment in parts)
        opening = (("suffix", 0),) if self.blocks and split == "part" else ()
        chunks: list[Chunk | State] = []
        # A question written to the row's context (`Instructions.stream`, `Schema.stream`) is its own
        # chunks, which the row's cross-attention reads, its spans the context's.
        context: list[Chunk | State] = []
        copies, reads, state_texts, longest = self._copies(encoder, specials, state, tokens, conversation)
        head_at, cue_at, line_at, labelled = self._chunked(chunks, context, asked, specials,
                                                           opening if not question_first else (),
                                                           request=request, size=longest, encoder=encoder,
                                                           questions=questions, slots=slots, media=media)
        in_context = self.spans_in_context
        # A question in the context shares no budget with the row's cue.
        instructions_cut, options_cut, alike = self._question_cut(
            encoder, context if in_context else chunks, head_at, line_at, None if in_context else cue_at,
            labelled)

        def built(kept: Sequence[str | tuple[int, ...]]) -> Rendered:
            # Under pieces each copy is its own piece, its ids; whole, its text read with the rest.
            given_copies = iter(kept)
            # The state's first copy opens a question-first row's second part.
            first = next((at for at, part in enumerate(chunks) if isinstance(part, State)), None)

            def piece(at: int, own: str | tuple[int, ...]) -> Chunk:
                points = opening if at == first and question_first else ()
                return Chunk(ids=own, points=points) if isinstance(own, tuple) else Chunk(own, points=points)

            pieces = [piece(at, next(given_copies)) if isinstance(part, State) else part
                      for at, part in enumerate(chunks)]
            # Pieces read each text through the layout's cache, as a corpus repeats its templates,
            # instructions and options; a row encoded whole reads its run's offsets.
            return rendered_chunks(self._framed(encoder, pieces),
                                   _Pieces(encoder) if unit == "pieces" else encoder, unit)

        if unit == "pieces":
            ids = [tuple(tokens) if read and tokens is not None
                   else tuple(encoder.encode(text, add_special_tokens=False)) if text else ()
                   for text, read in zip(state_texts, reads, strict=True)]
            laid, held = self._cut_ids(built, ids, copies)
            characters = 0
        else:
            laid, held, characters = self._cut(built, state_texts, copies, encoder)
        whole, state_kept = _least_kept(held)
        if not held:
            # A row of no State segment holds none of the state: all of it is cut.
            if tokens is None:
                assert not isinstance(state, _Unread), "a row of the state's tokens alone is given them"
                tokens = self.state(encoder, specials, state)
            whole = len(tokens)
            held = [(whole, 0)]
        row_tokens = laid.tokens
        # The questions' spans are those of the stream they are written to; a question row's readout is
        # its last token, its cue.
        # A question's context holds its own segments' chunks, never a state's placeholder.
        written = [chunk for chunk in context if isinstance(chunk, Chunk)]
        assert len(written) == len(context), "a question's context holds no state"
        marked = (rendered_chunks(written, _Pieces(encoder) if unit == "pieces" else encoder, unit)
                  if in_context else laid)
        # A packed joint row reads each question at its own cue's last token.
        cues = {name: marked.marks[(name, CUE_MARK)] for name in questions} if self.packed else {}
        if any(end <= start for start, end in cues.values()):
            raise ValueError("a packed joint row reads each question at its cue's last token; this cue "
                             "writes none")
        rows = tuple(Laid(name, kind_of(question), marked.marks[(name, INSTRUCTIONS_MARK)],
                          tuple(marked.marks[(name, number)] for number in range(len(slots[name]))),
                          tuple(slots[name]),
                          readout=(None if labels is None else cues[name][1] - 1 if self.packed
                                   else len(row_tokens) - 1),
                          label_ids=labels.ids(encoder, len(slots[name])) if labels is not None else None)
                     for name, question in questions.items())
        positions, option_slots = (_parallel(_option_groups(laid, len(rows[0].options)), len(row_tokens))
                                   if self.parallel else (None, None))
        # A cut of a row encoded whole is its characters (`_cut`); of a row of pieces, its own tokens.
        retokenized = unit == "whole" and bool(copies)
        streams = (token_streams(laid.points, len(row_tokens), self.written)
                   if self.reads is not None else None)
        if streams is not None and media:
            raise ValueError("a row whose streams say what each token reads holds no images, whose tokens "
                             "read each other whole; send the request without them")
        encoded = Encoded(row_tokens, rows, positions, option_slots, whole, state_kept,
                          laid.marks.get(MEDIA_MARK),
                          state_cut=0 if retokenized else sum(own - kept for own, kept in held),
                          state_characters_cut=characters, instructions_cut=instructions_cut,
                          options_cut=options_cut, options_alike=alike,
                          context=marked.tokens if in_context else None, spans_in_context=in_context,
                          streams=streams)
        if not self.blocks:
            return encoded
        if split == "each":
            return _blocked(encoded, *(laid.points[Starting((QUESTION_POINT, name))] for name in questions))
        # The prefix is the tokens that end at or before the suffix's first character (serve.patch
        # `token_layout`).
        boundary = (laid.points["suffix"] if split == "part" else rows[0].span[0] if split == "question"
                    else len(row_tokens))
        return _blocked(encoded, boundary)

    def _copies(self, encoder: Tokenizer, specials: Specials, state: JSON | _Unread,
                tokens: Sequence[int] | None, conversation: bool
                ) -> "tuple[list[State], list[bool], list[str], Callable[[], int]]":
        """The row's copies of its state (`State` segments, as a conversation keeps them), whether each
        reads the request's precomputed `tokens`, each other's text, and the tokens of the longest before
        any cut, which an `Again` asks (`Again.over`). A copy rendered as the layout renders its state
        reads `tokens` where given, under pieces; any other renders the state's text (`written_state`)."""
        copies = [_kept_by(segment, conversation) for segment in self.written if isinstance(segment, State)]
        reads = [tokens is not None and self._unit == "pieces" and copy.render == self._state_render
                 and copy.values == Values() and copy.turns is None for copy in copies]
        if isinstance(state, _Unread) and not all(reads):
            raise ValueError("a row of its state's tokens alone holds copies of it rendered as the layout "
                             "renders its state, encoded piece by piece")
        texts = ["" if read or isinstance(state, _Unread) else written_state(state, copy, specials)
                 for copy, read in zip(copies, reads, strict=True)]

        def longest() -> int:
            return max((len(tokens) if read and tokens is not None
                        else len(encoder.encode(text, add_special_tokens=False)) if text else 0
                        for text, read in zip(texts, reads, strict=True)), default=0)

        return copies, reads, texts, longest

    def _slots_of(self, question: Question, order: Sequence[int] | None) -> list[int]:
        """The option each of `question`'s slots shows: the order a request gives, else the row's own: a
        joint row's (a choice's by key, a noul's true first, `_joint_order`), a question row's (a noul's
        true first where its lines say so, else the question's)."""
        schema = self.joint and not self.packed
        count = len(_joint_options(question) if schema else question.options)
        if order is not None:
            return _slots(count, order)
        if schema:
            return _joint_order(question)
        if isinstance(question, Noul) and self._lines.noul_first == "true":
            return [1, 0]
        return list(range(count))

    def _chunked(self, chunks: "list[Chunk | State]", context: "list[Chunk | State]", asked: "_Asked | None",
                 specials: Specials, opening: Sequence[Point], *, request: Mapping[str, Question],
                 size: Callable[[], int], encoder: Tokenizer, questions: Mapping[str, Question],
                 slots: Mapping[str, Sequence[int]], media: Sequence[int]
                 ) -> tuple[int | None, int | None, list[int], list[tuple[str, str]]]:
        """Append the row's segments' chunks to `chunks`, its questions' to `context` where they stream
        there (`Instructions.stream`, `Schema.stream`), each state a placeholder: where a question row's
        instructions, answer cue and option lines stand in the list they went to, and each line's label
        text (`_option_chunks`), the question's header opening at `opening`. `asked` is a question row's
        one question, which its question segments write; a joint row's `questions` are its schema's, each
        option in its `slots`, and `media` its images' place (`Media`). `request` holds every question the
        request asks (`RequestSummary`), and `size` the tokens of the state's longest copy before a cut,
        which a repetition conditioned on it reads (`Again.over`)."""
        if self.packed:
            self._packed_chunks(chunks, specials, request=request, questions=questions, slots=slots,
                                media=media)
            return None, None, [], []
        head_at, cue_at, line_at, labelled = None, None, [], []
        current = "row"
        for segment in self.written:
            # Where the row turns to another of its streams, its tokens are marked there (`Reads`).
            current = (stream_point(chunks, segment_stream(segment, self.written), current) if self.reads
                       else current)
            if self._shared_chunk(chunks, segment, specials, media):
                continue
            if isinstance(segment, Schema):
                # Every question of the row, its pieces encoded apart as one piece of ids, its marks theirs.
                schema = rendered_chunks(_schema_chunks(questions, slots), _Pieces(encoder), "pieces")
                written = Chunk(ids=schema.tokens,
                                marks=tuple((key, *span) for key, span in schema.marks.items()))
                if segment.stream == "context":
                    context.append(written)
                    chunks.append(Chunk(ids=()))
                else:
                    chunks.append(written)
            elif asked is None:
                continue
            elif isinstance(segment, Instructions):
                # The question's header opens the second part, where it follows the state.
                head_at = _instruction_chunks(context if segment.stream == "context" else chunks, segment,
                                              asked.question, specials, opening, name=asked.name)
            elif isinstance(segment, OptionLines):
                lines_in = segment_stream(segment, self.written)
                line_at, labelled = self._option_chunks(context if lines_in == "context" else chunks,
                                                        segment, asked, specials)
            elif isinstance(segment, AnswerCue):
                template = segment.template if len(asked.names) <= segment.at else segment.many
                cue_at = len(chunks)
                chunks.append(Chunk(template.format(labels=segment.join.join(asked.names))))
            elif isinstance(segment, RequestSummary):
                chunks.append(Chunk(self._summary(segment, request, asked.name, specials)))
            elif isinstance(segment, Again) and size() >= segment.over:
                self._again(chunks, segment, asked, specials)
        if self.reads:
            # What follows the segments, a conversation's close, is the row's own.
            stream_point(chunks, "row", current)
        return head_at, cue_at, line_at, labelled

    def _packed_chunks(self, chunks: "list[Chunk | State]", specials: Specials, *,
                       request: Mapping[str, Question], questions: Mapping[str, Question],
                       slots: Mapping[str, Sequence[int]], media: Sequence[int]) -> None:
        """Append a packed joint row's chunks to `chunks` (`packed`): the parts its questions share before
        their run, then each question as the run writes it (its instructions, its option lines and its
        cue, marked as a question row's are, its cue at `CUE_MARK`), `{number}` its place (`number`),
        then the parts after it. Each question is a piece of its own, the first read with the text before
        it: a chunk of no ids opens each later one (`dew.decision.renderer.render`), and a point opens
        each question's block (`Starting`, `split`'s `each`)."""
        from dew.decision.packed import question_run

        written = self.written
        first, last = question_run(written)

        def shared(segment: "RowSegment") -> None:
            written_alike = self._shared_chunk(chunks, segment, specials, media)
            if not written_alike and isinstance(segment, RequestSummary):
                chunks.append(Chunk(self._summary(segment, request, None, specials)))

        for segment in written[:first]:
            shared(segment)
        several = len(questions) > 1
        for index, (name, question) in enumerate(questions.items()):
            asked = _Asked.of(self, name, question, slots, specials)
            number = self.number.format(index + 1) if several else ""
            opened = ((Starting((QUESTION_POINT, name)), 0),)
            if index:
                chunks.append(Chunk(ids=(), points=opened))
            start = len(chunks)
            for segment in written[first:last + 1]:
                if isinstance(segment, Text):
                    chunks.append(Chunk(segment.text.replace("{number}", number)))
                elif isinstance(segment, Instructions):
                    _instruction_chunks(chunks, segment, question, specials, (), name=name, number=number)
                elif isinstance(segment, OptionLines):
                    self._option_chunks(chunks, segment, asked, specials)
                elif isinstance(segment, AnswerCue):
                    # The cue's template formatted once, its place and its labels written as they are.
                    template = segment.template if len(asked.names) <= segment.at else segment.many
                    cue = template.format(number=number, labels=segment.join.join(asked.names))
                    chunks.append(Chunk(cue, marks=(((name, CUE_MARK), 0, len(cue)),)))
            if not index:
                held = chunks[start]
                assert isinstance(held, Chunk), "a question's run opens with its own text"
                chunks[start] = dataclasses.replace(held, points=(*held.points, *opened))
        for segment in written[last + 1:]:
            shared(segment)

    @staticmethod
    def _shared_chunk(chunks: "list[Chunk | State]", segment: "RowSegment", specials: Specials,
                      media: Sequence[int]) -> bool:
        """Append the chunk of a part every row writes alike, whatever it asks (`_chunked`, `_packed_chunks`):
        its text, a special token, the state's placeholder or the request's images; whether `segment` is
        one."""
        if isinstance(segment, Text):
            chunks.append(Chunk(segment.text))
        elif isinstance(segment, Special):
            ids = tuple(_begin(specials) if segment.token == "begin" else (specials.separator,))
            # A begin token the tokenizer has none of writes nothing, so text around it reads as one.
            if ids:
                chunks.append(Chunk(ids=ids))
        elif isinstance(segment, State):
            chunks.append(segment)
        elif isinstance(segment, Media):
            # The images' place, empty in a request that has none.
            chunks.append(Chunk(ids=tuple(media), marks=((MEDIA_MARK, 0, len(media)),) if media else ()))
        else:
            return False
        return True

    @staticmethod
    def _summary(segment: "RequestSummary", request: Mapping[str, Question], name: str | None,
                 specials: Specials) -> str:
        """`segment`'s lines, one for each question of the `request` in its order: its kind's line (`kinds`,
        else `line`) filled with the question's place, name, kind, instructions and options, its names
        (`Values.names`), each described or each description; `current` for the row's own question
        (`name`, none in a packed joint row) where that is given."""
        lines = []
        for index, (key, asked) in enumerate(request.items(), start=1):
            template = (segment.current if key == name and segment.current is not None
                        else (segment.kinds or {}).get(asked.kind, segment.line))
            texts = [rendered(description, segment.render, specials, segment.values)
                     for description in asked.descriptions]
            names = [normalized(option, segment.values.names) for option in asked.options]
            options = segment.options_join.join(names)
            pairs = list(zip(names, texts, strict=True))
            described = segment.options_join.join(own if not text or text == own else f"{own}: {text}"
                                                   for own, text in pairs)
            descriptions = segment.options_join.join(text or own for own, text in pairs)
            lines.append(template.format(
                index=index, name=key, kind=asked.kind, count=len(asked.options), options=options,
                described=described, descriptions=descriptions,
                instructions=rendered(asked.instructions, segment.render, specials, segment.values)))
        return segment.join.join(lines)

    def _again(self, chunks: "list[Chunk | State]", segment: "Again", asked: "_Asked", specials: Specials
               ) -> None:
        """Append the question's `segment.parts` to `chunks` once more, written as the row's own
        instructions and option lines write them and marked as none of them: text alone, so the row's
        spans, markers, option groups and budgets are those of the parts it writes once."""
        for part in segment.parts:
            if part == "instructions":
                instructions = next(each for each in self.written if isinstance(each, Instructions))
                _instruction_chunks(chunks, instructions, asked.question, specials, (), marked=False)
            else:
                self._option_chunks(chunks, self._lines, asked, specials, marked=False)

    @staticmethod
    def _option_chunks(chunks: "list[Chunk | State]", segment: "OptionLines", asked: "_Asked",
                       specials: Specials, marked: bool = True) -> tuple[list[int], list[tuple[str, str]]]:
        """Append each option slot's chunks to `chunks`: its line, under its marker where the options
        carry one, joined by `segment.join`; each slot's group opening at its first chunk (`group`),
        the last closing the options (`options_end`), its span its marker's or its line's. Return where
        each line stands in `chunks`, and the text it writes before its label and through it
        (`_label_text`), as the template it was written by (`line`, or `bare`) writes them. Unmarked
        (`Again`), the lines alone: no marker, span or group, and none returned."""
        line_at, labelled = [], []
        question, described, slots, names, texts = (asked.question, asked.described, asked.slots, asked.names,
                                                     asked.texts)
        unnamed = (segment.unnamed if segment.unnamed is not None and isinstance(question, Choice)
                   and all(LABEL_LIKE.match(key) and not empty_value(description)
                           for key, description in described)
                   else None)
        for index, (label, slot) in enumerate(zip(names, slots, strict=True)):
            key, description = described[slot]
            option = (segment.level.format(key) if isinstance(question, Score)
                      else segment.noul[0 if key == "true" else 1] if isinstance(question, Noul)
                      else normalized(key, segment.values.names))
            stands_in = description is None or (segment.falsy_criteria and not description)
            given = segment.criteria.get(key) if isinstance(question, Noul) and stands_in else description
            text = rendered(given, segment.kind_render.get(question.kind, segment.render), specials,
                            segment.values)
            if segment.alike and unnamed is None and alike(text, option):
                text = ""
            # Under `exact` the bare line is the description's being the name, a choice's none its name.
            bare = ((text == option or (text == "" and isinstance(question, Choice))) if segment.exact
                    else not text)
            template = unnamed or (segment.bare if bare else segment.line)
            fields = {"label": label, "name": option, "text": text,
                      "option": texts[slot].replace(specials.marker_text, " ")}
            labelled.append(_label_text(template, fields))
            line = template.format(**fields)
            if segment.rstrip and index == len(slots) - 1:
                line = line.rstrip()
            if index and segment.join:
                chunks.append(Chunk(segment.join))
            if not marked:
                chunks.append(Chunk(line))
                continue
            final = index == len(slots) - 1
            opened = ((("group", index), 0),)
            marker = Chunk(ids=(specials.marker,), marks=(((asked.name, index), 0, 1),),
                           points=(opened if segment.marker == "before" else ())
                           + ((("options_end", 1),) if final and segment.marker == "after" else ()))
            if segment.marker == "before":
                chunks.append(marker)
            line_at.append(len(chunks))
            chunks.append(Chunk(line, marks=(((asked.name, index), 0, len(line)),) if segment.marker == "none"
                                else (),
                                points=(opened if segment.marker != "before" else ())
                                + ((("options_end", len(line)),) if final and segment.marker != "after"
                                    else ())))
            if segment.marker == "after":
                chunks.append(marker)
        return line_at, labelled

    def _question_cut(self, encoder: Tokenizer, chunks: "list[Chunk | State]", head_at: int | None,
                      line_at: Sequence[int], cue_at: int | None,
                      labelled: Sequence[tuple[str, str]]) -> tuple[int, int, bool]:
        """Cut the question's pieces in `chunks` as its declared budgets keep them (`_budgeted`), in
        place, and return what the cut removed: the instructions' tokens and the options', and whether
        it left two options alike past their labels. Nothing is cut where no budget is declared."""
        if self.head_max_len is None and self.option_tokens is None:
            return 0, 0, False
        assert head_at is not None
        same = Same(encoder)
        head = list(_piece(same, _text(chunks[head_at])))
        whole = [list(_piece(same, _text(chunks[at]))) for at in line_at]
        fixed = 0 if cue_at is None else len(_piece(same, _text(chunks[cue_at])))
        kept_head, kept = self._budgeted(head, whole, each=int(self._lines.marker != "none"), fixed=fixed)
        chunks[head_at] = _as_ids(chunks[head_at], kept_head)
        for at, ids in zip(line_at, kept, strict=True):
            chunks[at] = _as_ids(chunks[at], ids)
        # A line's label tells it from the others whatever its cut leaves: the options it holds are its
        # tokens without the label's own, wherever its template writes it, where the label encodes
        # apart from them.
        labels = [tuple(list(_piece(same, text)) if text else [] for text in own) for own in labelled]
        return (len(head) - len(kept_head), sum(map(len, whole)) - sum(map(len, kept)),
                _alike([_unlabelled(line, *own) for line, own in zip(whole, labels, strict=True)],
                       [_unlabelled(line, *own) for line, own in zip(kept, labels, strict=True)]))

    def _cut_ids(self, built: Callable[[Sequence[tuple[int, ...]]], Rendered], ids: Sequence[tuple[int, ...]],
                 copies: "Sequence[State]") -> tuple[Rendered, list[tuple[int, int]]]:
        """The row `built` over each copy of the state, its own piece of ids (`ids`), each cut to its
        share of what the rest of the row leaves of `max_len` and to its own budget (`allocated`),
        keeping its `keep`; and each copy's tokens and how many it keeps: a piece's ids add to the row
        as they are, so the shares are exact. A copy kept whole is never cut, and a row it leaves too
        long is `fits`' to refuse."""
        if not copies:
            return built([]), []
        rest = len(built([()] * len(copies)).tokens)
        # A joint row caps every copy that states no budget of its own (`max_state_tokens`).
        counts = allocated([len(own) for own in ids], copies, self.max_len - rest, self._state_caps(copies))
        kept = [_kept(own, count, copy.keep) for own, count, copy in zip(ids, counts, copies, strict=True)]
        return built(kept), [(len(own), len(held)) for own, held in zip(ids, kept, strict=True)]

    def _state_caps(self, copies: "Sequence[State]") -> list[int | None]:
        """Each copy's cap in its own tokens: its own (`max_tokens`), or a joint row's (`max_state_tokens`)
        where it gives none; the one cap a row's cut reads, whole or in pieces (`allocated`)."""
        return [self.max_state_tokens if copy.max_tokens is None else copy.max_tokens for copy in copies]

    def _cut(self, built: Callable[[Sequence[str]], Rendered], texts: Sequence[str],
             copies: "Sequence[State]", encoder: Tokenizer) -> tuple[Rendered, list[tuple[int, int]], int]:
        """The row `built` over each copy of the state, its own text (`texts`), encoded whole with the
        rest, each copy cut to its share of what the rest of the row leaves of `max_len` and its own
        budget (`allocated`, counted in its own tokens) at one of its token boundaries
        (`Offsets`), keeping its `keep`; each copy's tokens and how many it keeps, encoded alone; and
        the characters the cut removed of every copy.
        A merge across a cut can lengthen the row, so while it does not
        fit the copy that keeps the most steps back one boundary, the row encoded whole again each
        time, until it fits or no copy keeps any, which `fits` then refuses. A copy kept whole is
        never cut."""
        if not copies:
            return built([]), [], 0
        counts = [len(encoder.encode(text, add_special_tokens=False)) if text else 0 for text in texts]
        full = built(list(texts))
        # A copy kept whole is never cut, so its cap sends no row down the cutting path.
        caps = self._state_caps(copies)
        capped = any(copy.keep != "all" and cap is not None and cap < count
                     for copy, cap, count in zip(copies, caps, counts, strict=True))
        if len(full.tokens) <= self.max_len and not capped:
            return full, [(count, count) for count in counts], 0
        if not isinstance(encoder, Offsets):
            raise TypeError(f"a row encoded whole cuts its state at the tokenizer's character offsets, "
                            f"which a {type(encoder).__name__} does not keep")
        offsets = [encoder.offsets(text) if text else ([], [], []) for text in texts]
        rest = len(built([""] * len(copies)).tokens)
        lengths = [len(own) for own, _, _ in offsets]
        kept = allocated(lengths, copies, self.max_len - rest, caps)

        def span(at: int, count: int | None = None) -> tuple[int, int]:
            # A copy's first (or last) `count` tokens' characters, at the boundary their offsets give.
            text, (own, starts, ends), copy = texts[at], offsets[at], copies[at]
            count = kept[at] if count is None else count
            if count >= len(own):
                return 0, len(text)
            if count <= 0:
                return 0, 0
            return (0, ends[count - 1]) if copy.keep != "end" else (starts[len(own) - count], len(text))

        def piece(at: int, count: int | None = None) -> str:
            start, end = span(at, count)
            return texts[at][start:end]

        def own_over(at: int, count: int) -> int:
            # How many tokens a capped copy's slice, re-encoded alone, holds past its cap (`_state_caps`),
            # none or fewer where it fits: a slice at a character boundary may encode to more tokens than
            # it was counted by.
            cap = caps[at]
            sliced = piece(at, count)
            if cap is None or not sliced:
                return 0
            return len(encoder.encode(sliced, add_special_tokens=False)) - cap

        def own_fits(at: int, count: int) -> bool:
            return own_over(at, count) <= 0

        for at, copy in enumerate(copies):
            while copy.keep != "all" and kept[at] > 0 and not own_fits(at, kept[at]):
                kept[at] -= 1
        laid = built([piece(at) for at in range(len(copies))])
        while len(laid.tokens) > self.max_len:
            movable = [at for at, copy in enumerate(copies) if copy.keep != "all" and kept[at] > 0]
            if not movable:
                break
            kept[max(movable, key=lambda at: kept[at])] -= 1
            laid = built([piece(at) for at in range(len(copies))])
        # A merge across a cut may let a longer cut fit than the share counted: each copy takes the
        # longest that still fits, its own cap and the row's length both held. A subword row's encoding,
        # and its slice's, need not grow with its cut: a ranked BPE's merges cascade, one more character
        # turning the parity of every later pair, so a longer cut can take back any number of tokens
        # (rows 9060, 11739: the walk stopped 4 tokens past the room). Its walk asks every longer cut;
        # one whose vocabulary proves a bound stops once a cut overflows the room, or its cap, by more
        # (`dew.data.text.taken_back`: none for bytes), or once the tokens a cut spends in any row
        # (`dew.data.text.least_tokens`, read where a walk first needs them) overflow it with the other
        # copies' alone (row 11839: each row of a long state encoded); a chat template may trim the cut.
        bound = taken_back(encoder)
        proof = functools.cache(lambda: None if self._templated(encoder) else least_tokens(encoder))

        @functools.cache
        def fewest(at: int) -> Callable[[int, int], int] | None:
            return None if (least := proof()) is None else least(texts[at])

        def inside(at: int, count: int) -> int:
            return 0 if (fewer := fewest(at)) is None else fewer(*span(at, count))

        for at, copy in enumerate(copies):
            if len(laid.tokens) > self.max_len or copy.keep == "all" or kept[at] >= lengths[at]:
                continue
            # The proof re-reads the vocabulary, the cost of a few rows: a walk of more counts reads it.
            proved, cap = lengths[at] - kept[at] > 32 and proof() is not None, caps[at]
            others = (sum(inside(other, kept[other]) for other in range(len(copies)) if other != at)
                      if proved else 0)
            for count in range(kept[at] + 1, lengths[at] + 1):
                if proved and ((spent := inside(at, count)) + others > self.max_len
                               or (cap is not None and spent > cap)):
                    break
                over = own_over(at, count)
                if over > 0:
                    if bound is not None and over > bound:
                        break
                    continue
                longer = built([piece(other, count if other == at else kept[other])
                                for other in range(len(copies))])
                if len(longer.tokens) <= self.max_len:
                    kept[at], laid = count, longer
                elif bound is not None and len(longer.tokens) - self.max_len > bound:
                    break
        alone = [len(encoder.encode(own, add_special_tokens=False)) if (own := piece(at)) else 0
                 for at in range(len(copies))]
        # What the cut removed is characters: a cut text encodes anew, so no count of its own tokens
        # subtracts from the whole copy's.
        removed = sum(len(text) - len(piece(at)) for at, text in enumerate(texts))
        return laid, list(zip(counts, alone, strict=True)), removed

    def _framed(self, encoder: Tokenizer, chunks: list[Chunk]) -> list[Chunk]:
        """`chunks` as the user's turn of `self.framing`, none without one or for the built-in row: under
        a whole unit and a chat template the turn rendered with its own content
        (`dew.data.chat.framed_turn`), its marks carried to where the template holds the content, as
        written or trimmed; otherwise the content between the turn's two halves (`Framing.around`). Its
        special tokens and markers stand as their ids between the halves the template writes around
        the content it holds as written; a template that trims the content around them has no place
        for them, and is refused."""
        if self.framing is None or self.segments is None:
            return chunks
        if not self._templated(encoder):
            before, after = self.framing.around(encoder)
            framed = [Chunk(before), *chunks, Chunk(after)]
            # A joint row reads the turn's markup and the text beside it as one piece each, as the joint
            # release writes its turn; a packed joint row's pieces are its own (`_packed_chunks`).
            return _joined_text(framed) if self.joint and not self.packed else framed
        content, marks, points, at = "", [], [], 0
        for chunk in chunks:
            marks.extend((key, at + start, at + end) for key, start, end in chunk.marks)
            points.extend((key, at + point) for key, point in chunk.points)
            content += chunk.text
            at += len(chunk.text)
        assert isinstance(encoder, HFTokenizer)
        from dew.data.chat import framed_turn

        text, start, dropped, kept = framed_turn(encoder.tokenizer, self.framing.system, content,
                                                 where=encoder.name, thinking=self.framing.thinking,
                                                 chat_template=self.framing.chat_template,
                                                 options=self.framing.options)
        if any(chunk.ids is not None for chunk in chunks):
            # The template trims the text at the content's ends, which special tokens, markers and the
            # boundaries of pieces encoded apart (a chunk of no ids) keep their places between.
            held = _trimmed(chunks, dropped, len(content) - dropped - kept)
            return [Chunk(text[:start]), *held, Chunk(text[start + kept:] + self.framing.prefill)]
        moved = tuple((key, start + min(max(first - dropped, 0), kept),
                       start + min(max(last - dropped, 0), kept)) for key, first, last in marks)
        # A point the template trims away stands where the content it preceded now starts.
        placed = tuple((key, start + min(max(point - dropped, 0), kept)) for key, point in points)
        return [Chunk(text + self.framing.prefill, marks=moved, points=placed)]

    def _templated(self, encoder: Tokenizer) -> bool:
        """Whether a chat template renders the row's turn (`_framed`), trimming its content's ends."""
        return (self.framing is not None and self.segments is not None and self.unit == "whole"
                and self.framing.template and isinstance(encoder, HFTokenizer)
                and (self.framing.chat_template is not None or bool(encoder.tokenizer.chat_template)))

    @property
    def _state_first(self) -> bool:
        """Whether a row starts with the state, before the question; a marker row puts it after."""
        return self.form == "state_first"

    @property
    def joint(self) -> bool:
        """Whether every question of a request shares one row (the joint form), rather than one row each."""
        return self.form == "joint"

    @property
    def images(self) -> bool:
        """Whether a row holds a request's images: the joint row's (`Media`)."""
        return self.joint

    @classmethod
    def marker_row(cls, **fields) -> "SegmentLayout":
        """Laya's row, for a bidirectional backbone: the question, a marker before each option, then the
        state (`parallel` is Laya's `option_layout="parallel"`; the published checkpoints are
        sequential)."""
        return cls(form="marker", **fields)

    @classmethod
    def state_first_row(cls, **fields) -> "SegmentLayout":
        """The row for a causal backbone: the state, the question, then each option followed by its marker,

            [start] state [SEP] <type> question: <instructions> [SEP] opt0 [MARK] opt1 [MARK] ... [SEP]

        so the hidden state at each marker has read the state, the question and that option; in the
        parallel layout an option reads no other option."""
        return cls(form="state_first", **fields)

    @classmethod
    def joint_row(cls, **fields) -> "SegmentLayout":
        """Every question of a request in one row, each option a span of its own.

        The row is a chat prompt: the system prompt (`JOINT_SYSTEM`), then the user's turn, its
        `segments` in order (`JOINT_SEGMENTS`: the state's heading, a request's images, the state,
        then a schema of numbered fields, each with its id, type, instructions and allowed options),
        and the opening of the assistant's turn. A layout of `segments` of its own writes the turn
        otherwise: the schema first, or text of its own between the parts; it holds the schema once,
        the state and the images at most once each. A choice's options come in the order of their
        keys, and a noul's as true, then false, with `JOINT_NOUL`'s descriptions where the question
        gives none. The state is cut to `max_state_tokens`, and to what the rest of the row leaves of
        `max_len` (16384 unless given); the schema itself is never cut, so a schema longer than
        `max_len` leaves no state and a row that does not fit (`fits`). The row's conversation markup is
        the backbone's own chat template's (`framing`, `Framing()` unless given)."""
        return cls(**{"max_len": 16384, "segments": JOINT_SEGMENTS, "framing": Framing(), **fields,
                      "form": "joint"})

    def _joint_post_init(self) -> None:
        """The joint row's own checks (`joint_row`): its question-row fields refused, its turn's segments and
        framing given where it states none."""
        from dew.decision.packed import PACKED_FIELDS, checked

        packed = self.packed
        asked = {field.name for field in dataclasses.fields(self)
                 if field.metadata.get(QUESTION_ROW) and vars(self)[field.name] != field.default
                 and not (packed and field.name in PACKED_FIELDS)}
        if asked:
            raise ValueError(f"{sorted(asked)} lay out a row a question; the joint row of every question "
                             "takes none of them"
                             + (f" but {sorted(PACKED_FIELDS)}, packed" if packed else ""))
        if self.max_state_tokens is not None:
            _least("max_state_tokens", self.max_state_tokens, 0)
        if packed:
            checked(self)
            return
        if self.segments is None:
            object.__setattr__(self, "segments", JOINT_SEGMENTS)
        if self.framing is None:
            object.__setattr__(self, "framing", Framing())
        kinds = [type(segment) for segment in (self.segments or ())]
        others = sorted({type(segment).__name__ for segment in (self.segments or ())
                     if not isinstance(segment, JOINT_KINDS)})
        if others:
            raise ValueError(f"a joint row writes its questions in its schema and reads no cue, so it has no "
                             f"place for {others}; its parts are {[kind.__name__ for kind in JOINT_KINDS]}")
        if kinds.count(Schema) != 1 or kinds.count(Media) > 1:
            raise ValueError("a joint row's segments hold the schema once, and the images "
                             f"at most once each, not {[kind.__name__ for kind in kinds]}")
        if any(isinstance(segment, State) and (segment.render != "compact" or segment.turns is not None
                                               or segment.values != Values())
               for segment in (self.segments or ())):
            raise ValueError("a joint row writes its state as sorted compact JSON (State(render='compact')); "
                             "its turns and values are a question row's")
        _streamed((self.segments or ()), self.reads)

    def _budgeted(self, head: list[int], options: list[list[int]], *, each: int, fixed: int
                  ) -> tuple[list[int], list[list[int]]]:
        """The question's `head` and `options` as the layout's declared budgets keep them: each option
        cut to `option_tokens`, and where they and the `fixed` tokens (a cue) leave the head fewer than
        16 tokens of `head_max_len`, every option cut evenly to fit and the head given what they leave,
        at least 8, each option counting `each` tokens more (its marker); whole where none is declared.
        This is Laya's reference's cut, its release's budgets declared."""
        cap = self.option_tokens
        options = [option[:cap] for option in options] if cap is not None else options
        if self.head_max_len is None:
            return head, options
        budget = self.head_max_len - fixed - sum(len(option) + each for option in options)
        if budget < 16:
            share = max(4, (self.head_max_len - 16 - fixed) // max(1, len(options)))
            options = [option[:share - each] for option in options]
            budget = self.head_max_len - fixed - sum(len(option) + each for option in options)
        return head[:max(8, budget)], options

    def options(self, question: Question) -> tuple[str, ...]:
        """Return each option's text, in the question's order (`option_text`)."""
        if isinstance(question, Choice):
            return tuple(key if description is None or description == ""
                         else render(description) if self.option_text == "described"
                         else f"{key}: {render(description)}"
                         for key, description in zip(question.options, question.descriptions, strict=True))
        if isinstance(question, Score):
            return tuple(f"level {level}: {render(description)}"
                         for level, description in enumerate(question.descriptions))
        assert isinstance(question, Noul)
        false, true = question.descriptions
        return (f"false: {'no, the statement does not hold' if false in (None, '') else render(false)}",
                f"true: {'yes, the statement holds' if true in (None, '') else render(true)}")


JOINT_SYSTEM = ("Read the complete state and schema. Decide every field jointly. Each answer "
                "must be exactly one of that field's allowed options.")
"""The joint layout's system prompt."""
JOINT_PREFILL = "JOINT SCHEMA DECISIONS:"
"""The joint layout's opening of the assistant's turn, after the turn's own markup."""


@dataclass(frozen=True)
class Framing:
    """How a joint row frames its text as a conversation: a `system` message, the user's turn that
    holds the state and the schema, and the assistant's turn opened with `prefill`.

    The turns' markup is the backbone's own: where the tokenizer has a chat template and `template`
    holds, its template renders the system message, the user's turn around its content and the
    generation prompt (`dew.data.chat.framed`), `thinking` its reasoning switch (False: a reasoning
    model's empty thought, None: the template's own default), so every token of the markup is the
    tokenizer's own special token, never ChatML spelled out for a vocabulary without it.
    `chat_template`, a Jinja chat template, renders the turns in place of the tokenizer's own (a base
    model's, which has none, or a framing of an experiment's), and `options` are the other variables
    a template reads beside the messages; both are recorded with the layout, so a run reloads its
    framing. A tokenizer with no chat template and none given, or `template` False, frames the turns
    as plain text: the system message, then the user's content, each after a blank line."""

    system: str = JOINT_SYSTEM
    prefill: str = JOINT_PREFILL
    thinking: bool | None = False
    template: bool = True
    chat_template: str | None = None
    options: Mapping[str, JSON] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        from dew.data.chat import template_options

        template_options(self.options, where="Framing.options")
        if self.chat_template is not None and not self.template:
            raise ValueError("a framing with its own chat_template frames through it; template=False frames "
                             "as plain text, so the two are not one framing")

    def around(self, encoder: Tokenizer) -> tuple[str, str]:
        """The text before the user's turn's content and after it, to the assistant's prefill."""
        from dew.registry import to_record

        # The record keeps the options in their own order, which a template that walks them reads.
        return _framed(Same(encoder), json.dumps(to_record(self, Framing)))


@functools.lru_cache(maxsize=64)
def _framed(encoder: Same, recorded: str) -> tuple[str, str]:
    """`Framing.around`, rendered once a tokenizer (held by itself, `dew._cache.Same`) and framing, the
    framing by its record. A chat template of the framing's own renders through a tokenizer that renders
    templates (`HFTokenizer`), and is refused (ValueError) over one that does not, rather than left unread."""
    from dew.registry import from_record

    framing = from_record(Framing, json.loads(recorded), dtypes=False)
    tokenizer = encoder.value
    if framing.chat_template is not None and not isinstance(tokenizer, HFTokenizer):
        raise ValueError(f"a framing's own chat template renders through a tokenizer with a chat "
                         f"template renderer, which {type(tokenizer).__name__} is not")
    templated = isinstance(tokenizer, HFTokenizer) and (
        framing.chat_template is not None or tokenizer.tokenizer.chat_template)
    if framing.template and templated and isinstance(tokenizer, HFTokenizer):
        from dew.data.chat import framed

        before, after = framed(tokenizer.tokenizer, framing.system, where=tokenizer.name,
                               thinking=framing.thinking, chat_template=framing.chat_template,
                               options=framing.options)
        return before, after + framing.prefill
    return f"{framing.system}\n\n", f"\n\n{framing.prefill}"
JOINT_NOUL = {"true": "The proposition is true or the answer is yes.",
              "false": "The proposition is false or the answer is no."}
"""A noul option's description where its question gives none."""


@dataclass(frozen=True)
class Text:
    """Text a joint row writes as given, at its place in the user's turn. Text beside the turn's
    markup, or beside other text, is read with it as one piece, as the turn writes it."""

    text: str


@dataclass(frozen=True)
class Media:
    """Where a joint row places a request's images, each as the backbone's processor writes one
    (`Processor.image_text`) and expands it; a request without images places nothing here."""


type Render = Literal["question", "compact", "entry", "state", "json", "plain", "fields", "text"]
"""How a segment writes a value as text (`rendered`)."""


@dataclass(frozen=True)
class Values:
    """How a segment writes a value beside its `Render` policy (`rendered`), each part its own: a list
    of more than `indexed` entries one line each, `item` filled with the entry's index (from `start`)
    and its rendering; a value that is empty (None, whitespace, or a list or mapping holding nothing)
    as `empty` where that is given; and a choice's option names as `names` writes them: as they are,
    as words (split at their separators, `_` and `-`, and their lower-to-upper camel-case humps), or
    those in lower case. `indexed` and `empty` serve a state, instructions and descriptions alike;
    `names` an option line's `{name}` and a summary's options. `positions`, where given, writes every list
    of at least that many entries in a JSON value with each entry's place in it, from 0: an object's as its
    first key `_index`, any other entry (an object of an `_index` of its own too) as `{"_index": place,
    "value": entry}`, so a reader finds an entry by its place rather than counting to it."""

    indexed: int | None = None
    item: str = "[{index}] {value}"
    start: int = 0
    empty: str | None = None
    names: Literal["as_is", "words", "lower"] = "as_is"
    positions: int | None = dataclasses.field(default=None, repr=False, metadata={_records.ADDED: True})

    def __post_init__(self) -> None:
        if self.indexed is not None:
            _least("indexed", self.indexed, 1)
        if self.positions is not None:
            _least("positions", self.positions, 1)
        try:
            self.item.format(index=0, value="")
        except (KeyError, IndexError, ValueError) as error:
            raise ValueError(f"Values.item fills {{index}} and {{value}} alone: {error}") from error


@dataclass(frozen=True)
class Turns:
    """A conversation state written as chat turns (`State.turns`): a list of `{"role": ..., "content": ...}`
    turns, each `open` filled with its role (as `roles` renames it, a role it does not name as it is), its
    content written by `content` (`rendered`), then `close`. The markup is the release's own, declared,
    where a row's one framing is the tokenizer's chat template around a single user turn (`Framing`).
    The turns are one text, cut as any state is cut (`State.keep`, `max_tokens`)."""

    open: str = "<|{role}|>\n"
    close: str = "\n"
    roles: Mapping[str, str] = dataclasses.field(default_factory=dict)
    content: Render = "state"

    def __post_init__(self) -> None:
        for name, template in (("open", self.open), ("close", self.close)):
            try:
                template.format(role="")
            except (KeyError, IndexError, ValueError) as error:
                raise ValueError(f"Turns.{name} fills {{role}} alone: {error}") from error


@dataclass(frozen=True)
class State:
    """The state, as compact JSON with sorted keys, its start kept: cut to its own budget
    (`max_tokens`, or a joint layout's `max_state_tokens` where it gives none) and to its share of
    what the rest of the row leaves of its `max_len` (`dew.data.tokens.share_tokens`). A row may hold
    the state more than once, each copy its own segment, render, budget and `keep`. A
    question row's segments say how it renders (`render`, `rendered`) and what a cut keeps of it
    (`keep`: its start, its end, or all of it, a row that it leaves too long then unfit); a joint row
    renders it compact. `values` and `turns` write it besides `render` (`Values`, `Turns`): a question
    row's alone, a joint row's state being one sorted compact JSON."""

    render: Render = "compact"
    keep: Literal["start", "end", "all", "end_if_conversation"] = "start"
    """What a cut keeps of the state: its start, its end, all of it, or its end where it is a
    conversation (a list state, its last turns) and its start otherwise, as the built-in rows keep it."""
    max_tokens: int | None = None
    values: Values = dataclasses.field(default=Values(), repr=False, metadata={_records.ADDED: True})
    """How the state's value is written beside `render` (`Values`): a long list indexed, an empty state
    substituted."""
    turns: Turns | None = dataclasses.field(default=None, repr=False, metadata={_records.ADDED: True})
    """The state as chat turns (`Turns`), a conversation written turn by turn, or None for the state as
    `render` writes it; with `render` left at its default, which the turns' content takes the place of."""

    def __post_init__(self) -> None:
        if self.max_tokens is not None:
            _least("max_tokens", self.max_tokens, 0)
        if self.turns is not None and self.render != "compact":
            raise ValueError("a state written as turns is rendered by its turns' content (Turns.content), "
                             "not by render; leave render at its default")


def allocated(lengths: Sequence[int], copies: "Sequence[State]", room: int,
              caps: Sequence[int | None]) -> list[int]:
    """How many of its own tokens each copy of the state keeps of `room` (`dew.data.tokens.share_tokens`):
    a copy kept whole (`keep="all"`) all of its `lengths`, whatever its cap, and the others what is
    left, each at most its cap (`caps`, `SegmentLayout._state_caps`)."""
    return share_tokens(lengths, room, caps=list(caps), whole=[copy.keep == "all" for copy in copies])


def _least_kept(pairs: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Of each copy's tokens and how many it keeps, the copy that keeps the least share of its own
    (the first of equals), so `Encoded.state_kept < state_tokens` says whether any copy was cut;
    `(0, 0)` for a row of none."""
    return min(pairs, key=lambda pair: pair[1] / pair[0] if pair[0] else 1.0, default=(0, 0))


def _alike(whole: Sequence[Sequence[int]], kept: Sequence[Sequence[int]]) -> bool:
    """Whether a cut left two options the same tokens (`kept`) that were not the same whole."""
    return len({tuple(option) for option in kept}) < len({tuple(option) for option in whole})


def _unlabelled(line: Sequence[int], before: Sequence[int], through: Sequence[int]) -> tuple[int, ...]:
    """An option's tokens on its lettered `line` without its label's, where the label encodes apart
    from its neighbours (`through`, the text through the label, starts with `before`'s tokens, the text
    before it): the tokens before the label and those past `through`; a line cut inside the label's
    text, the tokens before the label alone; the whole line where the label merged with the text
    before it or after it."""
    if tuple(through[:len(before)]) != tuple(before):
        return tuple(line)
    if tuple(line[:len(through)]) == tuple(through):
        return (*before, *line[len(through):])
    if tuple(through[:len(line)]) == tuple(line):
        # A cut inside the label's text holds nothing of the option past the label.
        return tuple(line[:len(before)])
    return tuple(line)


def _kept_by(copy: State, conversation: bool) -> State:
    """`copy` with what its cut keeps resolved for a state that is or is not a conversation
    (`State.keep`'s `end_if_conversation`)."""
    if copy.keep != "end_if_conversation":
        return copy
    return dataclasses.replace(copy, keep="end" if conversation else "start")


def _text(chunk: "Chunk | State") -> str:
    assert isinstance(chunk, Chunk) and chunk.ids is None, "a question's budget cuts its text pieces"
    return chunk.text


def _as_ids(chunk: "Chunk | State", ids: Sequence[int]) -> Chunk:
    """A text piece `chunk` as the ids a cut kept of it: its marks over the whole piece and its points
    at either end carried to the ids'."""
    assert isinstance(chunk, Chunk)
    marks = tuple((key, 0, len(ids)) for key, _, _ in chunk.marks)
    points = tuple((key, 0 if at == 0 else len(ids)) for key, at in chunk.points)
    return Chunk(ids=tuple(ids), marks=marks, points=points)


def _instruction_chunks(chunks: "list[Chunk | State]", segment: "Instructions", question: Question,
                        specials: Specials, points: Sequence[Point], marked: bool = True,
                        name: str = "", number: str | None = None) -> int:
    """Append `question`'s instructions under its kind's header to `chunks`, the header opening at
    `points`: one piece of both where the question's span is the header's (`Instructions.span`), else
    the header's halves around the instructions, the span the instructions'; a packed joint row's
    question's place (`number`) written into its halves where they say `{number}`, as it is. Return where
    the piece the question's budget cuts stands in `chunks`. Unmarked (`Again`), the text alone in one
    piece."""
    instructions = (rendered(question.instructions, segment.render, specials, segment.values)
                    or segment.defaults.get(question.kind, ""))
    head, tail = segment.headers[question.kind].split("{}")
    if number is not None:
        head, tail = head.replace("{number}", number), tail.replace("{number}", number)
    if not marked:
        chunks.append(Chunk(head + instructions + tail))
        return len(chunks) - 1
    if segment.span == "header":
        text = head + instructions + tail
        marks = (((name, INSTRUCTIONS_MARK), 0, len(text)),)
        chunks.append(Chunk(text, marks=marks, points=tuple(points)))
        return len(chunks) - 1
    chunks.extend([Chunk(head, points=tuple(points)),
                   Chunk(instructions, marks=(((name, INSTRUCTIONS_MARK), 0, len(instructions)),)),
                   Chunk(tail)])
    return len(chunks) - 2


def _trimmed(chunks: Sequence[Chunk], leading: int, trailing: int) -> list[Chunk]:
    """`chunks` without the `leading` characters of the text before their first ids and the `trailing`
    after their last, as a chat template trims its turn's content around them, each mark and point in
    what is left where it stood; a trim that reaches past an id has no place to keep it, and is
    refused."""
    opening = next(at for at, chunk in enumerate(chunks) if chunk.ids is not None)
    closing = max(at for at, chunk in enumerate(chunks) if chunk.ids is not None)
    if (leading > sum(len(chunk.text) for chunk in chunks[:opening])
            or trailing > sum(len(chunk.text) for chunk in chunks[closing + 1:])):
        raise ValueError("the chat template trims its turn's content past a special token or marker, which "
                         "it has no place for as text; encode the row piece by piece (unit='pieces')")

    def cut(chunk: Chunk, start: int, end: int) -> Chunk:
        # The chunk's characters from `start` to `end`, its marks and points moved and held within them.
        def held(at: int) -> int:
            return min(max(at - start, 0), end - start)
        return Chunk(chunk.text[start:end], ids=chunk.ids,
                     marks=tuple((key, held(first), held(last)) for key, first, last in chunk.marks),
                     points=tuple((key, held(at)) for key, at in chunk.points))

    trimmed = list(chunks)
    for at in range(opening):
        taken = min(leading, len(trimmed[at].text))
        trimmed[at] = cut(trimmed[at], taken, len(trimmed[at].text))
        leading -= taken
    for at in reversed(range(closing + 1, len(chunks))):
        taken = min(trailing, len(trimmed[at].text))
        trimmed[at] = cut(trimmed[at], 0, len(trimmed[at].text) - taken)
        trailing -= taken
    return trimmed


def _option_groups(laid: Rendered, count: int) -> list[tuple[int, int]]:
    """Each of a row's `count` option groups in its tokens, from its opening to the next's, the last's
    to where the options end (`SegmentLayout._option_chunks`)."""
    groups = [laid.points[("group", index)] for index in range(count)]
    return list(zip(groups, [*groups[1:], laid.points["options_end"]], strict=True))


def _label_text(line: str, fields: Mapping[str, str]) -> tuple[str, str]:
    """The text an option's `line` writes before its label, and through it: its template up to
    `{label}`, and on to the field after it without that field's leading space (the built-in row's
    `\n{label}.`), each filled with the option's `fields`; none where the line writes no label."""
    if "{label}" not in line:
        return "", ""
    at = line.index("{label}")
    following = line.find("{", at + len("{label}"))
    through = line[:following if following >= 0 else len(line)].rstrip(" ")
    return line[:at].format(**fields), through.format(**fields)


type RowOrder = Literal["state_first", "question_first", "re_read"]
"""The order a question layout's own row writes its parts in (`SegmentLayout.order`)."""


def built_in(labels: "Labels | None", order: RowOrder) -> "tuple[QuestionSegment, ...]":
    """The built-in question row as segments (`SegmentLayout.written`): the begin token, the question's
    header and instructions as one piece (`"{kind} question: {instructions}"`), the option lines and the
    state, each part after a separator, in `order`: the state first, the question first, or the state,
    the question and the state again; Laya's markers before each option where the question comes first,
    a causal row's after, or lettered lines read at the labels' cue, which ends the row in place of its
    last separator. A conversation keeps its end in every copy."""
    head = Instructions({kind: f"{kind} question: {{}}" for kind in ("choice", "noul", "score")},
                        render="question", span="header")
    state = State(render="question", keep="end_if_conversation")
    begin, separator = Special("begin"), Special("separator")
    if labels is None:
        option = " {option}"
        lines = OptionLines(line=option, bare=option, join="", noul_first="false",
                            marker="before" if order == "question_first" else "after")
        end: QuestionSegment = separator
    else:
        line = "\n{label}. {option}"
        lines = OptionLines(line=line, bare=line, join="", noul_first="false")
        cue = labels.cue.replace("{", "{{").replace("}", "}}")
        end = AnswerCue(template=cue, many=cue)
    question = (head, separator, lines)
    if order == "question_first":
        return begin, *question, separator, state, end
    if order == "re_read":
        return begin, state, separator, *question, separator, state, end
    return begin, state, separator, *question, end


def _kept(ids: Sequence[int], count: int, keep: Literal["start", "end", "all", "end_if_conversation"]
          ) -> tuple[int, ...]:
    """`count` of the state's `ids`, its first (or, with `keep` the end, its last), `keep` resolved for
    the state it cuts (`_kept_by`)."""
    assert keep != "end_if_conversation", "a copy's keep is resolved for its state before it cuts"
    return tuple(ids[:count] if keep != "end" else ids[len(ids) - count:])


type How = Literal["whole", "causal"]
"""How a stream reads another (`Reads`): all of its tokens, or those up to the reader's own."""

HOWS: dict[str, int] = {"whole": 1, "causal": 2}
"""Each `How` as the model reads it (`DecisionInputs.reads`); 0 is reading none."""


@dataclass(frozen=True)
class Reads:
    """Which of a row's streams each stream's tokens attend to: its attention record (row 2319).

    A row's tokens stand in streams: `"row"`, and each other stream a segment names (`Schema.stream`,
    `Instructions.stream`, its option lines with it), every other segment in the row's own. `table`
    holds `(reader, read, how)`: a token of `reader` reads the tokens of `read` (`"self"`, its own
    stream), all of them (`"whole"`) or those up to itself (`"causal"`); a pair the table omits reads
    none. Two streams in one pass where the state reads the schema and the schema itself alone:
    `Reads((("row", "self", "causal"), ("row", "schema", "whole"), ("schema", "self", "causal")))`,
    the schema in `Schema(stream="schema")`, wherever the row lays it. Each stream reads itself, so
    no token reads nothing; positions run along the row as it lays its tokens."""

    table: tuple[tuple[str, str, How], ...]

    def __post_init__(self) -> None:
        pairs = [(reader, read) for reader, read, _ in self.table]
        if len(set(pairs)) != len(pairs):
            raise ValueError("a stream reads another one way: each (reader, read) pair once")
        if any(how not in HOWS for _, _, how in self.table):
            raise ValueError(f"a stream reads another {' or '.join(map(repr, HOWS))}")
        readers = {reader for reader, _ in pairs}
        missing = sorted(readers - {reader for reader, read in pairs if read == "self"})
        if missing:
            raise ValueError(f"every stream reads itself, which {', '.join(missing)} does not")

    def lowered(self, streams: Sequence[str]) -> tuple[tuple[int, ...], ...]:
        """The record as the model reads it, over a row's `streams` in their order: each stream's
        reading of itself, then of each stream (`HOWS`, 0 for none)."""
        unknown = sorted({name for reader, read, _ in self.table for name in (reader, read)}
                         - {*streams, "self"})
        if unknown:
            raise ValueError(f"the layout's reads name {', '.join(unknown)}, which no segment of its rows "
                             f"streams; its streams are {', '.join(streams)}")
        absent = sorted(set(streams) - {reader for reader, _, _ in self.table})
        if absent:
            raise ValueError(f"the stream {', '.join(absent)} reads nothing the layout's reads state")
        how = {(reader, read): HOWS[way] for reader, read, way in self.table}
        return tuple((how[stream, "self"], *(how.get((stream, other), 0) for other in streams))
                     for stream in streams)


def streamed_attention(reads: "Reads | None", segments: "Sequence[Segment | QuestionSegment]"
                       ) -> "tuple[tuple[tuple[int, ...], ...], int] | None":
    """What a row of `segments` reads (`Layout.attention`): its `reads` over its streams (`Reads.lowered`)
    and the most runs of one stream it lays (`fragment_count`); None for a row read in order."""
    if reads is None:
        return None
    return reads.lowered(stream_names(segments)), fragment_count(segments)


def _streamed(segments: "Sequence[Segment | QuestionSegment]", reads: "Reads | None") -> None:
    """Refuse a layout whose `segments` name a stream of the row's own that no `reads` says what reads it,
    or whose reads name a stream its segments do not lay (`Reads.lowered`)."""
    named = sorted(set(stream_names(segments)) - {"row"})
    if reads is None and named:
        raise ValueError(f"the stream {', '.join(named)} is a stream of the row's own, which the layout's "
                         "reads say what it reads and what reads it; give reads=")
    if reads is not None:
        reads.lowered(stream_names(segments))


def segment_stream(segment: "Segment | QuestionSegment",
                   segments: "Sequence[Segment | QuestionSegment]") -> str:
    """The stream a segment of a row's `segments` stands in (`Reads`): its own where it names one, a
    question's option lines its instructions' (`Instructions.stream`), else the row's."""
    if isinstance(segment, OptionLines):
        return next((part.stream for part in segments if isinstance(part, Instructions)), "row")
    return segment.stream if isinstance(segment, (Schema, Instructions)) else "row"


def stream_names(segments: "Sequence[Segment | QuestionSegment]") -> tuple[str, ...]:
    """A row's streams (`Reads`): the row's, then each other one its `segments` name in their order, the
    context its cross-attention reads not among them."""
    named = [segment_stream(segment, segments) for segment in segments]
    return ("row", *dict.fromkeys(name for name in named if name not in ("row", "context")))


def fragment_count(segments: "Sequence[Segment | QuestionSegment]") -> int:
    """The most runs of one stream a row of `segments` lays (the layout's framing in the row's stream):
    the spans the model lowers its reads over (`DecisionInputs.fragments`)."""
    named = ["row", *(name for name in (segment_stream(segment, segments) for segment in segments)
                      if name != "context"), "row"]
    return sum(1 for index, name in enumerate(named) if index == 0 or name != named[index - 1])


def token_streams(points: Mapping[Hashable, int], length: int,
                  segments: "Sequence[Segment | QuestionSegment]") -> tuple[int, ...]:
    """Each of a row's `length` tokens' stream, as its index in its `segments`' (`stream_names`), from the
    boundaries its rendering kept (`stream_point`): the row's own before the first. It lays at most the
    runs of one stream its segments do (`fragment_count`), which the model numbers them by."""
    streams = stream_names(segments)
    turns = sorted((at, key[1], key[2]) for key, at in points.items()
                   if isinstance(key, tuple) and len(key) == 3 and key[0] == "stream")
    marked = [0] * length
    # Each turn's stream runs to the next turn, the last to the row's end; a row of no turns is the row's.
    for (at, _, name), following in zip(turns, [*turns[1:], (length, 0, "")][:len(turns)], strict=True):
        marked[at:following[0]] = [streams.index(name)] * (following[0] - at)
    runs = 1 + sum(1 for before, after in itertools.pairwise(marked) if before != after)
    assert runs <= fragment_count(segments), "a row lays the runs of one stream its segments do"
    return tuple(marked)


@dataclass(frozen=True)
class Schema:
    """Every question of the request as a field of the schema, never cut: its id, type and
    instructions, then each allowed option, each rendered as compact JSON with sorted keys,
    `{"description": ..., "option_id": ...}`. The head pools each option's tokens and each
    question's instructions'.

    `stream` is where the schema is read: in the row (`"row"`), or as the row's context
    (`"context"`), which the backbone reads in a pass of its own, with its own weights, and its
    cross-attention layers read beside the row (`DecisionModel.states`), the head pooling the
    questions and options from that pass; or as a stream of the row of its own name, which the
    layout's `Reads` says what it reads and what reads it."""

    stream: str = "row"


type Segment = Text | Media | State | Schema
"""A part of a joint row's user turn (`SegmentLayout.segments`)."""


@dataclass(frozen=True)
class Special:
    """A special token the row writes as its id: the tokenizer's `begin` token (none where it has
    none) or the layout's `separator` (`Specials`)."""

    token: Literal["begin", "separator"]


@dataclass(frozen=True)
class Instructions:
    """A question's instructions under a header of its kind (`headers`, `{}` the rendered
    instructions), rendered by `render` (`rendered`); `defaults` are a kind's instructions where its
    question's render empty, as instructions of whitespace alone do under a release's `entry`. The
    question's span is its instructions' (`span="instructions"`), or the header and its instructions
    written as one piece (`span="header"`, the built-in rows' `"{kind} question: {instructions}"`).
    `stream` is where they are read: in the row (`"row"`), or as the row's context (`"context"`), which
    its cross-attention reads, the question's spans the context's (`Encoded.spans_in_context`), its
    options' lines streaming with it; or as a stream of the row of its own name (`Reads`)."""

    headers: Mapping[str, str]
    render: Render = "question"
    defaults: Mapping[str, str] = dataclasses.field(default_factory=dict)
    span: Literal["instructions", "header"] = "instructions"
    stream: str = "row"
    values: Values = dataclasses.field(default=Values(), repr=False, metadata={_records.ADDED: True})
    """How the instructions' value is written beside `render` (`Values`): a long list indexed, empty
    instructions substituted."""


@dataclass(frozen=True)
class OptionLines:
    """A question's options, one line each, joined by `join`: `line` filled with the option's label
    (`SegmentLayout.labels`), its name and its description rendered by `render`, `bare` where that
    renders empty, and `{option}` its whole text as the built-in rows write it (`SegmentLayout.options`:
    `key: description`, `level i: description`, `false: ...`); each option's span is its whole line. A
    choice's names are its keys, a score's levels `level`, and a noul's `noul`, its true option first
    (`noul_first`), `criteria` its options' descriptions where its question gives none.

    `marker` writes the layout's marker token before or after each line, where the option is read at
    its marker (Laya's markers before, a causal row's after) and its span is the marker's; `none` reads
    the options under labels at the answer cue. They are read where their question's instructions are
    (`Instructions.stream`).

    `alike` writes the `bare` line where an option's description reads as its name: alike once each is
    lowered and its runs of spaces, `_` and `-` are one space. `unnamed`, where given, writes each line of
    a choice whose every option is named by a label of its own (a letter or a number of up to three
    digits, in brackets or before `)` or `.`, or `option` or `opt` and a number) and described: filled with
    `{label}` and `{text}` alone, the names left out, which would read as a second label."""

    line: str = "{label}. {name}: {text}"
    bare: str = "{label}. {name}"
    join: str = "\n"
    render: Render = "entry"
    level: str = "level {}"
    noul: tuple[str, str] = ("yes", "no")
    criteria: Mapping[str, str] = dataclasses.field(default_factory=dict)
    marker: Literal["none", "before", "after"] = "none"
    noul_first: Literal["true", "false"] = "true"
    values: Values = dataclasses.field(default=Values(), repr=False, metadata={_records.ADDED: True})
    """How a line's name and description are written beside `render` (`Values`): a choice's names
    normalized (`{name}`), an empty description substituted, a long list indexed."""
    alike: bool = dataclasses.field(default=False, repr=False, metadata={_records.ADDED: True})
    unnamed: str | None = dataclasses.field(default=None, repr=False, metadata={_records.ADDED: True})
    exact: bool = dataclasses.field(default=False, repr=False, metadata={_records.ADDED: True})
    """Whether the `bare` line is written where, and only where, an option's rendered description is its
    name exactly, a choice's empty description its name (fastino GLiDE's prompt: `({label}) {name}` where
    the two are one string, a score's empty level a line of its own)."""
    kind_render: Mapping[str, Render] = dataclasses.field(default_factory=dict, repr=False,
                                                         metadata={_records.ADDED: True})
    """How a kind's descriptions are written, where not by `render` (fastino GLiDE's noul and score
    descriptions, Python's `str` of them: `text`)."""
    falsy_criteria: bool = dataclasses.field(default=False, repr=False, metadata={_records.ADDED: True})
    """Whether a noul's `criteria` stand in for a description that is falsy (none, empty, zero), not only
    for none (fastino GLiDE's `criteria.get(...) or "Yes"`)."""
    rstrip: bool = dataclasses.field(default=False, repr=False, metadata={_records.ADDED: True})
    """Whether the last line ends without its trailing whitespace (fastino GLiDE's body, stripped before
    the instruction after it)."""


@dataclass(frozen=True)
class AnswerCue:
    """The cue a readout answers after: `template` filled with the options' labels joined by `join`,
    `many` past `at` options."""

    template: str = "Answer with one letter: {labels}."
    many: str = "Answer with one label: {labels}."
    at: int = 26
    join: str = ", "


@dataclass(frozen=True)
class RequestSummary:
    """Every question of the request, one line each, written in the row of each question (or once, before
    a packed joint row's questions): its kind's line (`kinds`, else `line`) filled with the question's
    place in the request (`{index}`, from 1), its `{name}` (the key the request gives it), `{kind}`,
    `{instructions}` (written by `render`), `{options}` (its option names, as `values.names` writes them,
    joined by `options_join`), `{described}` (each option as `name: description`, its name alone where it
    has no description or its description is its name), `{descriptions}` (each option's description, its
    name where it has none) and `{count}`, the lines joined by `join`; the row's own question by `current`
    where that is given. The summary is text, none of the row's spans, markers or option groups, and never
    cut, as the question is not."""

    line: str = "{index}. {name} ({kind}): {instructions}"
    current: str | None = None
    join: str = "\n"
    options_join: str = ", "
    render: Render = "entry"
    values: Values = Values()
    kinds: Mapping[str, str] | None = dataclasses.field(default=None, repr=False,
                                                         metadata={_records.ADDED: True})
    """A kind's own line (`choice`, `noul`, `score`), in place of `line` for its questions."""

    def __post_init__(self) -> None:
        kinds = self.kinds or {}
        unknown = sorted(set(kinds) - {"choice", "noul", "score"})
        if unknown:
            raise ValueError(f"RequestSummary.kinds names the kinds choice, noul and score, not {unknown}")
        for template in (self.line, *kinds.values(), *(() if self.current is None else (self.current,))):
            try:
                template.format(index=1, name="", kind="", instructions="", options="", described="",
                                descriptions="", count=0)
            except (KeyError, IndexError, ValueError) as error:
                raise ValueError("RequestSummary's lines fill {index}, {name}, {kind}, {instructions}, "
                                 "{options}, {described}, {descriptions} and "
                                 f"{{count}} alone: {error}") from error


@dataclass(frozen=True)
class Again:
    """The question's `parts` written once more where this segment stands: its instructions and its
    option lines as the row's own write them, each an echo, text alone, none of the row's spans,
    markers or option groups, its budget cut or label read. A row so asks its question before and after
    its state, where `over` says the state is long enough to forget it: written only where the state's
    longest copy, before any cut, holds at least `over` tokens (0, always). A repetition takes its tokens
    from the state's room, as any part of the row does."""

    parts: tuple[Literal["instructions", "options"], ...] = ("instructions", "options")
    over: int = 0

    def __post_init__(self) -> None:
        _least("over", self.over, 0)
        if not self.parts:
            raise ValueError("an Again writes at least one of the question's parts")


type QuestionSegment = (Text | Special | State | Instructions | OptionLines | AnswerCue | RequestSummary
                        | Again)
"""A part of a question row's text (`SegmentLayout.segments`)."""

QUESTION_KINDS: tuple[type, ...] = get_args(QuestionSegment.__value__)
"""The parts a question row renders (`QuestionSegment`), which its layout refuses any other of."""
JOINT_KINDS: tuple[type, ...] = get_args(Segment.__value__)
"""The parts a joint row renders (`Segment`), which its layout refuses any other of: its questions,
their instructions and options, are its schema's, and it reads no cue."""

type RowSegment = (Text | Special | Media | State | Schema | Instructions | OptionLines | AnswerCue
                   | RequestSummary | Again)
"""A part of either layout's row (`Segment`, `QuestionSegment`), as a run names its row's parts
(`DecisionRunConfig.segments`); each layout refuses the parts it has none of."""



JOINT_SEGMENTS: tuple[Segment, ...] = (Text("STATE:\n"), Media(), State(), Schema(), Text("\n"))
"""The joint row's user turn as the Laya joint release lays it out: the state's heading, the
images, the state, the schema, and a line break before the turn's end."""


@dataclass(frozen=True)
class _Asked:
    """A question row's one question as its question segments write it (`SegmentLayout._chunked`): its
    `name`, its options' keys and descriptions (`described`), the option each slot shows (`slots`), each
    slot's label (`names`) and option text (`texts`)."""

    name: str
    question: Question
    described: tuple[tuple[str, JSON], ...]
    slots: tuple[int, ...]
    names: tuple[str, ...]
    texts: tuple[str, ...]

    @staticmethod
    def of(layout: SegmentLayout, name: str, question: Question, slots: Mapping[str, Sequence[int]],
           specials: Specials) -> "_Asked":
        shown = tuple(slots[name])
        labels = layout.labels
        return _Asked(name, question, tuple(zip(question.options, question.descriptions, strict=True)), shown,
                      tuple(labels.names_for(len(shown))) if labels is not None else ("",) * len(shown),
                      tuple(layout.options(question)))


def _schema_chunks(questions: Mapping[str, Question], slots: Mapping[str, Sequence[int]]) -> list[Chunk]:
    """A joint row's schema (`Schema`) as its pieces, each a piece the joint release encodes alone: every
    question a field of its id, type, instructions and allowed options in its `slots` order, its
    instructions marked `(name, INSTRUCTIONS_MARK)` and the option it shows n-th `(name, n)`."""
    chunks = [Chunk("\n\nSCHEMA FIELDS:\n")]
    for index, (name, question) in enumerate(questions.items()):
        instructions = compact(question.instructions)
        chunks += [Chunk(f"\nFIELD {index + 1}\nID: {name}\nTYPE: {question.kind}\nINSTRUCTION: "),
                   Chunk(instructions, marks=(((name, INSTRUCTIONS_MARK), 0, len(instructions)),)),
                   Chunk("\nALLOWED OPTIONS:\n")]
        described = _joint_options(question)
        for number, slot in enumerate(slots[name]):
            key, description = described[slot]
            semantics: dict[str, JSON] = {"option_id": key}
            if description is not None:
                semantics["description"] = description
            text = compact(semantics)
            chunks += [Chunk(f"OPTION {number + 1}: "), Chunk(text, marks=(((name, number), 0, len(text)),)),
                       Chunk("\n")]
        chunks.append(Chunk("END FIELD\n"))
    return chunks


def _joined_text(chunks: Sequence[Chunk]) -> list[Chunk]:
    """`chunks` with each run of plain text (no ids, marks or points) one chunk, which pieces encode as one
    piece: a joint row's turn, its markup and the text beside it (`SegmentLayout._framed`)."""
    joined: list[Chunk] = []
    for chunk in chunks:
        plain = chunk.ids is None and not chunk.marks and not chunk.points
        if plain and joined and joined[-1].ids is None and not joined[-1].marks and not joined[-1].points:
            joined[-1] = Chunk(joined[-1].text + chunk.text)
        else:
            joined.append(chunk)
    return joined


def _joint_options(question: Question) -> tuple[tuple[str, JSON], ...]:
    """Return each option's key and description, in the question's order."""
    if isinstance(question, Noul):
        criteria = {**JOINT_NOUL, **question.criteria}
        return tuple((key, criteria[key]) for key in question.options)
    return tuple(zip(question.options, question.descriptions, strict=True))


def _joint_order(question: Question) -> list[int]:
    """Return the question's options in the joint order: a choice's by key, a noul's true first."""
    keys = question.options
    if isinstance(question, Choice):
        return sorted(range(len(keys)), key=lambda index: keys[index])
    if isinstance(question, Noul):
        return [keys.index("true"), keys.index("false")]
    return list(range(len(keys)))


def earlier_described(value: JSON) -> JSON:
    """A data plan an earlier Dew saved (a position's), with each decision layout its steps' configurations
    describe by a class it was before (`dew._records.EARLIER_LAYOUTS`, in a description's dotted spelling)
    described as the `SegmentLayout` it is now: the description of its form's layout by default, its own
    fields over it. A configuration is JSON in a string (`dew.data.plan.StepIdentity`), read and written
    back as the plan writes one, so a position saved before the classes became one resumes exactly. A data
    plan holding a step that lays out decision rows applies it (`ReadsEarlierLayouts`)."""
    from dew.data.plan import structured

    forms = {named.replace(":", "."): fields for named, fields in EARLIER_LAYOUTS.items()}
    built = {"marker": SegmentLayout.marker_row, "state_first": SegmentLayout.state_first_row,
             "joint": SegmentLayout.joint_row}

    def described(held: JSON) -> JSON:
        match held:
            case list():
                return [described(entry) for entry in held]
            case str() if any(named in held for named in forms) and held.startswith("{"):
                return json.dumps(described(json.loads(held)), sort_keys=True)
            case {"class": str(named), **entries} if named in forms:
                laid = dict(forms[named])
                form = str(laid.pop("form"))
                base = structured(built[form](**laid))
                if not isinstance(base, Mapping):
                    raise TypeError(f"a layout is described as a mapping, not {base!r}")
                return {**base, **{name: described(entry) for name, entry in entries.items()}}
            case dict():
                return {name: described(entry) for name, entry in held.items()}
            case _:
                return held
    return described(value)


class ReadsEarlierLayouts:
    """A data step that lays out decision rows, whose descriptions an earlier Dew saved may name a layout by
    a class it was before: a data plan holding it reads them as they are now (`earlier_described`,
    `dew.data.plan.ReadsEarlier`)."""

    def earlier_described(self, saved: JSON) -> JSON:
        return earlier_described(saved)


def per_question(layout: Layout | None) -> TypeGuard[SegmentLayout]:
    """Whether `layout` writes a row a question (`SegmentLayout`'s marker or state-first row), whose
    question-row fields it reads (labels, sharing, parallel options, blocks)."""
    return isinstance(layout, SegmentLayout) and not layout.joint


def layout_writing(layout: Layout) -> OptionText:
    """How `layout`'s rows write a choice's option (`SegmentLayout.option_text`): a question row's own
    writing, and a joint row's `named`, its schema naming each option by its key beside its description."""
    return layout.option_text if per_question(layout) else "named"


def default_layout(causal: bool, one_question: bool) -> Layout:
    """The layout a head reads where none is given: every question of a
    request in one row (`SegmentLayout.joint_row`) for a head that reads several a row
    (`Head.one_question` false), else the one the backbone's order asks for,
    the state first for a causal backbone (`SegmentLayout.state_first_row`) and Laya's
    markers for a bidirectional one (`SegmentLayout.marker_row`), each choice option written as its
    description, the option's text (`SegmentLayout.option_text`)."""
    if not one_question:
        return SegmentLayout.joint_row()
    if causal:
        return SegmentLayout.state_first_row(option_text="described")
    return SegmentLayout.marker_row(option_text="described")


def _begin(specials: Specials) -> list[int]:
    return [] if specials.begin is None else [specials.begin]



def _parallel(spans: list[tuple[int, int]], length: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Laya's `parallel_layout`, over each option's span of the row: every
    span starts at the first one's position, and what follows the options
    continues after the longest."""
    if not spans:
        return tuple(range(length)), (0,) * length
    start = spans[0][0]
    positions, slots = list(range(start)), [0] * start
    for slot, (first, end) in enumerate(spans):
        positions.extend(range(start, start + end - first))
        slots.extend([slot + 1] * (end - first))
    after = start + max(end - first for first, end in spans)
    positions.extend(range(after, after + length - len(positions)))
    slots.extend([0] * (length - len(slots)))
    return tuple(positions), tuple(slots)
