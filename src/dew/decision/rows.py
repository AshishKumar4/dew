"""The decision objective's training rows: examples fitted to the layout's rows and grouped examples' units
(`Fit`), encoded with their augmentations (`Encoding`), packed into windows (`PackedRows`), and the
fields a row carries (`TRAINING_FIELDS`); `DecisionObjective.data` assembles them."""

import collections
import dataclasses
import hashlib
import math
import random
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, TypeGuard

import grain.python as pygrain
import numpy as np

from dew._records import ADDED, integer, record
from dew.batch import DOCUMENTS_FIELD, Batch
from dew.data.forked_rows import window_forks
from dew.data.pipeline import DOCUMENT_ID, LAID_DOCUMENTS, Pack, Rejected, composed, cut_counts
from dew.data.text import Tokenizer
from dew.decision.data import Example, GroupedExamples, grouped_by
from dew.decision.head import Head
from dew.decision.inputs import compacted, labelled_rows, question_owners
from dew.decision.layout import (
    OPTIONS,
    QUESTION_FIELDS,
    Bounds,
    ContextReader,
    Encoded,
    Layout,
    QuestionField,
    SegmentLayout,
    Specials,
    context_tokens,
    per_question,
    question_fields,
    with_context,
)
from dew.decision.questions import Choice, Question
from dew.layout import coordinates, document_spans

NONE_OF_THE_ABOVE = "none of the above"


@dataclass(frozen=True)
class Encoding:
    """How a labelled example becomes the row a step packs and trains on.

    A row is its own tokens, at most `max_len`, one slot per question it lays
    out and `width` option slots each. A layout of one row per question lays
    out one answered question; a joint layout lays out every question of the
    example, scoring the answered ones. With `shuffle`, a choice's options are
    laid out in a fresh random order every time the row is read (Laya's
    `--shuffle-options`), while a score's levels and a noul's two answers keep
    their order, and a joint row asks its questions in a fresh order too.
    With `none_of_the_above` p, a choice with a single right answer gains a
    "none of the above" option with probability p, and half of those also
    lose their right option, which makes "none of the above" the right
    answer. That teaches the model to say
    that no option fits instead of picking the nearest wrong one. A choice
    of fewer than `none_of_the_above_options` options draws none: where a
    choice is a yes or a no, "none of the above" changes what it asks. Each scored
    slot's target is its gold distribution (`Example.distribution`) in the
    order the row shows the options. A reader passes the state's `tokens` it
    fitted the example with (`Fit`), which the row lays out again.

    With a `context_length`, a row also carries its example's context as
    `context`, the tokens of its text (`render`, or a configured context
    encoder's, `context_encoder`), a context longer than its room cut to its
    first tokens and counted (`with_context`), and none for an example without
    one.
    """

    layout: Layout
    tokenizer: Tokenizer
    specials: Specials
    width: int
    shuffle: bool = True
    none_of_the_above: float = 0.0
    context_length: int | None = None
    grouped: bool = False
    """Whether each row carries its questions' consistency groups (`_grouped`), an objective with a
    consistency term's rows; every row then carries them, an example of none with none in each."""
    none_of_the_above_options: int = field(default=0, repr=False, metadata={ADDED: True})
    """The fewest options a choice holds to draw a "none of the above" (`draws_none`); 0, every choice."""
    context_encoder: ContextReader | None = field(default=None, repr=False, metadata={ADDED: True})
    """The encoder a run configures for its context (`DecisionModel.context`), whose tokenization a row's
    context is read by (`context_reader`); None, the decision's tokenizer."""

    @property
    def context_reader(self) -> Tokenizer | ContextReader:
        """What a row's context is tokenized by (`dew.decision.layout.context_tokens`)."""
        return self.tokenizer if self.context_encoder is None else self.context_encoder

    def fewest_tokens(self, row: "FittedRow") -> int:
        """The fewest tokens a draw of this encoding lays `row` out to: a drawn order keeps a row's length,
        as `Fit` sizes it (`Fit._longest`), and a draw the layout refuses lays it out as Fit admitted it.
        A row of one question, whose layout may trim its options together, is one of its three layouts. A
        row of several questions lays them out untrimmed and its state in the room they leave, so its
        length grows with theirs: its shortest draw puts a "none of the above" in place of the right
        option of every question that option shortens (beside its options, it lengthens a question), each
        drawn on its own, a question's own length read with no state to refill the room it frees."""
        if not self.none_of_the_above:
            return row.length
        fewest = self.none_of_the_above_options

        def laid(drop: bool, names: Collection[str] | None = None, held: "FittedRow" = row) -> int:
            # Its tokens alone: a context's room is no part of a row's length.
            return _with_none(self.layout, self.tokenizer, self.specials, held, fewest, drop, names)[0]

        if len(row.names) == 1:
            return min(row.length, laid(drop=False), laid(drop=True))
        bare = dataclasses.replace(row, tokens=row.tokens[:0])
        alone = laid(drop=True, names=(), held=bare)
        shorter = {name for name in row.names if name in row.example.answers
                   and draws_none(row.example.questions[name], fewest)
                   and laid(drop=True, names={name}, held=bare) < alone}
        return min(row.length, laid(drop=True, names=shorter))

    def _rows(self, example: Example, asked: Mapping[str, Question], rng: np.random.Generator | None,
              tokens: np.ndarray | None, twins: "tuple[_TwinOrders, GroupOf] | None" = None,
              dropped: Mapping[str, str | None] | None = None) -> list[Encoded]:
        """The rows of `asked` as this read lays them out, a choice's options in a fresh order where it
        shuffles them: a consistency group's member's drawn with its group's (`twins`, `_TwinOrders`), a "none
        of the above" the augmentation added (`dropped`) read as the option it stands for."""
        orders = None
        if rng is not None and self.shuffle:
            orders, drawing = {}, None if twins is None else (twins[0].drawing(), twins[1])
            for name, question in asked.items():
                if isinstance(question, Choice):
                    drawn = None if drawing is None else drawing[0].order(drawing[1], name, question, rng,
                                                                          dropped or {})
                    orders[name] = (drawn if drawn is not None
                                    else [int(slot) for slot in rng.permutation(len(question.options))])
        return self.layout.rows(self.tokenizer, self.specials, example.state, asked, orders=orders,
                                tokens=None if tokens is None else tokens.tolist(), request=example.questions)

    def _contexted(self, example: Example, rows: Sequence[Encoded]) -> list[Encoded]:
        """`rows` with the context their backbone reads (`with_context`): the example's own, after a schema
        read as the row's context where the row reads one there; none where the backbone reads none, which
        leaves the example's context unread."""
        context = None if self.context_length is None else example.context
        return with_context(rows, self.context_reader, context, self.context_length)

    def __call__(self, example: Example, names: Sequence[str], rng: np.random.Generator | None,
                 tokens: np.ndarray | None = None, group_of: "GroupOf | None" = None,
                 admitted: Mapping[str, int] | None = None, twins: "_TwinOrders | None" = None) -> Batch:
        """The row of `example`'s questions `names` as this read lays it out: a "none of the above" this
        read draws stands where its row is one a run trains on (`Layout.refusal`) and cuts no more of its
        state than Fit admitted it with (`admitted`, `FittedRow.cuts`), the cuts its data report counted;
        a draw that would leave its row unfit, its options alike or its state cut further lays the
        questions out as Fit admitted them (`drawn_refusal`). Where its rows carry their groups
        (`grouped`), a group's members' orders are drawn together, over the unit's rows (`twins`), else
        over this one's (`_TwinOrders`)."""
        labels = example.labels()
        groups = (group_of or _own_groups(example)) if self.grouped else None
        if groups is not None and rng is not None and twins is None:
            twins = _TwinOrders()
        joint = None if groups is None or twins is None else (twins, groups)
        # A packed joint row asks its questions in the request's order, as its writer does.
        if rng is not None and self.shuffle and self.layout.joint and not self.layout.packed:
            names = [names[int(index)] for index in rng.permutation(len(names))]
        asked: dict[str, Question] = {}
        golds: dict[str, np.ndarray] = {}
        dropped: dict[str, str | None] = {}
        for name in names:
            question = example.questions[name]
            gold = example.distribution(name) if name in labels else None
            if (
                name in example.answers
                and draws_none(question, self.none_of_the_above_options)
                and rng is not None
                and rng.random() < self.none_of_the_above
            ):
                augmented, label = _none_of_the_above(question, labels[name], drop=rng.random() < 0.5)
                # A question the augmentation leaves as it is (its own "none of the above" right, or
                # beside the right option) keeps its own option and the canonical one its group maps.
                if augmented.options != question.options:
                    gone = [key for key in question.options if key not in augmented.options]
                    # The augmentation's own option: it stands for the option it replaced, or for none.
                    dropped[name] = gone[0] if gone else None
                    question, gold = augmented, np.eye(len(augmented.options))[label]
            asked[name] = question
            if gold is not None:
                golds[name] = gold
        rows = self._rows(example, asked, rng, tokens, joint, dropped)
        # A drawn row the layout refuses (a schema past the context, `Layout.refusal`) has no context to
        # resolve; one it admits is read with its context, whose cut it may deepen (`drawn_refusal`).
        rows = rows if dropped and any(self.layout.refusal(row, self.context_length) is not None
                                       for row in rows) else self._contexted(example, rows)
        if dropped and (len(rows) != 1 or any(drawn_refusal(self.layout, row, self.context_length, admitted)
                                              is not None for row in rows)):
            # The added option made a row no run trains on (`Layout.refusal`: unfit, or options a
            # declared budget left alike), one whose state it cut further than its count says, or two of
            # a row over one state: this read lays the questions out as Fit admitted them.
            asked = {name: example.questions[name] for name in names}
            golds = {name: example.distribution(name) for name in names if name in labels}
            dropped = {}
            rows = self._contexted(example, self._rows(example, asked, rng, tokens, joint))
        if len(rows) != 1:
            # A row over one state that its options' drawn order splits, their lines read as other tokens
            # (`SegmentLayout.shared_state`), is laid out in their own order, as Fit admitted it.
            rows = self._contexted(example, self._rows(example, asked, None, tokens))
        if len(rows) != 1:
            raise ValueError(f"an encoding lays out one row, and the layout gave {len(rows)}")
        encoded = rows[0]
        length = self.layout.max_len
        if not self.layout.fits(encoded):
            raise ValueError(f"the row needs {len(encoded.tokens)} tokens, more than max_len={length}")
        for laid in encoded.questions:
            count = len(asked[laid.name].options)
            if len(laid.options) != count:
                raise ValueError(
                    f"{count - len(laid.options)} of question {laid.name!r}'s {count} options "
                    f"fall past max_len={length}; raise it or shorten the question"
                )
            if count > self.width:
                raise ValueError(f"a question of {count} options outgrows the encoding's {self.width} slots")
        questions = len(encoded.questions)
        row: Batch = {
            **model_row(encoded, self.width, self.context_length),
            **{field.name: field.empty(questions, self.width) for field in TRAINING_FIELDS
               if field.when == "trained"},
        }
        if joint is not None:
            joint[0].shown(joint[1], encoded, asked, dropped)
        if groups is not None:
            row["groups"], row["canonical"] = _grouped(groups, encoded, asked, dropped, self.width)
            # A row of its own is a unit of one row (`_unit`).
            row["row"] = np.zeros(len(row["tokens"]), np.int32)
            row["question_row"] = np.zeros(questions, np.int32)
            row["unit_rows"] = np.zeros(1, np.int32)
        for slot, laid in enumerate(encoded.questions):
            count = len(laid.options)
            keys = asked[laid.name].options
            row["classes"][slot, :count] = [class_id(laid.name, keys[option]) for option in laid.order]
            if laid.name in golds:
                shown = golds[laid.name][list(laid.order)]
                row["targets"][slot, :count] = shown
                row["labels"][slot] = int(np.argmax(shown))
                row["scored"][slot] = True
        if self.context_length is not None and self.grouped:
            # A row of its own is a unit of one row, its context that row's (`_unit_row`).
            row["context_row"] = np.zeros(len(row["context"]), np.int32)
        return row


def model_row(encoded: Encoded, width: int, context_length: int | None = None) -> Batch:
    """The fields of a laid-out row a model reads, as a window packs them (`packing`): its tokens, its
    questions in `width` option slots each (`question_fields`), its tokens' positions and option slots
    in the parallel layout, their blocks where it reads them in blocks, and with a `context_length` its
    context's tokens. A training row (`Encoding`) is this and its gold; a scored row is this alone
    (`dew.decision.task.Decide`)."""
    row: Batch = {"tokens": np.asarray(encoded.tokens, np.int32),
                  **question_fields(encoded, len(encoded.questions), width, labelled_rows([encoded]))}
    if encoded.positions is not None:
        row["positions"] = np.asarray(encoded.positions, np.int32)
    if encoded.slots is not None:
        row["slots"] = np.asarray(encoded.slots, np.int32)
    if encoded.blocks is not None:
        row["blocks"] = np.asarray(encoded.blocks, np.int32)
    if encoded.streams is not None:
        row["streams"] = np.asarray(encoded.streams, np.int32)
    if encoded.forked is not None:
        row["forked"] = np.asarray(encoded.forked, np.int32)
        if encoded.forked_parents is not None:
            row["forked_parents"] = np.asarray(encoded.forked_parents, np.int32)
    if context_length is not None:
        row["context"] = np.asarray(encoded.context or (), np.int32)
    return row



def class_id(question: str, option: str) -> tuple[int, int]:
    """The class an option of a question is, as two int32 lanes of a 64-bit hash of the question's name
    and the option's key: the same class in every row and split that asks it, whatever slot it fills."""
    digest = hashlib.blake2b(f"{question}\x1f{option}".encode(), digest_size=8).digest()
    high, low = np.frombuffer(digest, np.int32)
    return int(high), int(low)


type GroupOf = Callable[[str], tuple[int, Mapping[str, str]] | None]
"""The group a row's question stands in, by its name: the group's index in its unit and the question's
options mapped onto the group's canonical keys, or None."""


def _own_groups(example: Example) -> GroupOf:
    """An example's own groups (`Example.groups`), numbered in the example."""
    def found(name: str) -> tuple[int, Mapping[str, str]] | None:
        held = example.group_of(name)
        return None if held is None else (held[0], held[1].members[name])
    return found


def _canonical_keys(group_of: GroupOf, name: str, options: Sequence[str], dropped: Mapping[str, str | None]
                    ) -> tuple[int, list[str], list[str | None]] | None:
    """The group question `name` stands in (`group_of`), its group's canonical keys in order, and each of its
    `options`' canonical key, None for an option the group does not map; None for a question in no group. A
    "none of the above" the augmentation added (`dropped` names the question) that stands for the option it
    dropped is that option's, and one added beside every option none; a question's own option of that name
    maps as its group says. The one reading of a member's options its loss slots (`_grouped`) and its drawn
    and shown orders (`_TwinOrders`) share."""
    found = group_of(name)
    if found is None:
        return None
    index, mapped = found
    stood = [dropped[name] if option == NONE_OF_THE_ABOVE and name in dropped else option
             for option in options]
    return index, sorted(set(mapped.values())), [None if key is None else mapped.get(key) for key in stood]


def _grouped(group_of: GroupOf, encoded: Encoded, asked: Mapping[str, Question],
             dropped: Mapping[str, str | None], width: int) -> tuple[np.ndarray, np.ndarray]:
    """The row's consistency fields along its questions: each question's group in its unit
    (`group_of`), -1 for none, and each of its option slots' canonical option in that group
    (`_canonical_keys`), the slot as the row shows it (`Laid.order`), -1 for padding and for an option
    the group does not map."""
    declared = {field.name: field for field in TRAINING_FIELDS}
    groups, canonical = (declared[name].empty(len(encoded.questions), width)
                         for name in ("groups", "canonical"))
    for slot, laid in enumerate(encoded.questions):
        found = _canonical_keys(group_of, laid.name, asked[laid.name].options, dropped)
        if found is None:
            continue
        groups[slot], keys, held = found
        for shown, option in enumerate(laid.order):
            if (key := held[option]) is not None:
                canonical[slot, shown] = keys.index(key)
    return groups, canonical


type TwinKey = tuple[int, str]
"""An option's place in its group's arrangements (`_TwinOrders`): its canonical key's, `(0, key)`, or for an
option its group maps none of (`_canonical_keys`), its own text's, `(1, option)`, which no canonical key
matches."""


def _twin_keys(found: tuple[int, list[str], list[str | None]], options: Sequence[str]) -> list[TwinKey]:
    """Each of `options`' place in its group's arrangements (`TwinKey`), by its canonical keys (`found`)."""
    return [(1, option) if key is None else (0, key) for key, option in zip(found[2], options, strict=True)]


TWIN_ORDERS = "unshown-canonical-arrangements"
"""How a training read draws the option orders of a consistency group's members (`_TwinOrders`), which a run
whose rows carry their groups states (`ConfigureLayout.twins`). A behaviour change of it is a new value
(docs/design/data.md, the rules)."""


class _TwinOrders:
    """A unit's draws of its consistency groups' members' option orders: each member's order of its options'
    canonical keys drawn uniformly among those no member of its group shows yet, as the unit lays them out
    (`shown`), or among them all once every one is shown, and its options of one key in a fresh order among
    themselves; a member's shown order the one its row lays out, a draw its row discarded none."""

    def __init__(self, seen: Mapping[int, set[tuple[TwinKey, ...]]] | None = None):
        self.seen: dict[int, set[tuple[TwinKey, ...]]] = collections.defaultdict(
            set, {group: set(held) for group, held in (seen or {}).items()})

    def drawing(self) -> "_TwinOrders":
        """One layout's draws over what the unit's rows show so far, each member it draws shown to the next it
        draws (`order`); the unit's own hold only what a row lays out (`shown`)."""
        return _TwinOrders(self.seen)

    def order(self, group_of: GroupOf, name: str, question: Choice, rng: np.random.Generator,
              dropped: Mapping[str, str | None]) -> list[int] | None:
        """Member `name`'s option slots in a drawn order, which its group's later members are shown; None for
        a question in no group."""
        found = _canonical_keys(group_of, name, question.options, dropped)
        if found is None:
            return None
        group, keys = found[0], _twin_keys(found, question.options)
        slots = {key: [int(slot) for slot in rng.permutation([at for at, held in enumerate(keys)
                                                              if held == key])]
                 for key in sorted(set(keys))}
        arranged = _unshown(keys, self.seen[group], rng)
        self.seen[group].add(arranged)
        return [slots[key].pop() for key in arranged]

    def shown(self, group_of: GroupOf, encoded: Encoded, asked: Mapping[str, Question],
              dropped: Mapping[str, str | None]) -> None:
        """Record each grouped question's order as `encoded` lays it out."""
        for laid in encoded.questions:
            options = asked[laid.name].options
            found = _canonical_keys(group_of, laid.name, options, dropped)
            if found is not None:
                keys = _twin_keys(found, options)
                self.seen[found[0]].add(tuple(keys[at] for at in laid.order))


def _unshown(keys: Sequence[TwinKey], seen: Collection[tuple[TwinKey, ...]], rng: np.random.Generator
             ) -> tuple[TwinKey, ...]:
    """An arrangement of the multiset `keys` drawn uniformly among those `seen` holds none of, or among them
    all where it holds every one: a rank among the arrangements not seen, in their lexicographic order,
    passed over each seen one's rank at or below it (`_ranked`, `_arranged`)."""
    counts = collections.Counter(keys)
    taken = sorted({_ranked(held, counts) for held in seen if collections.Counter(held) == counts})
    total = _arrangements(counts)
    taken = [] if len(taken) == total else taken
    rank = random.Random(int(rng.integers(2**63))).randrange(total - len(taken))
    for held in taken:
        if held <= rank:
            rank += 1
    return _arranged(rank, counts)


def _arrangements(counts: collections.Counter) -> int:
    """The distinct arrangements of a multiset of `counts`."""
    return math.factorial(counts.total()) // math.prod(math.factorial(count) for count in counts.values())


def _ranked(arrangement: Sequence[TwinKey], counts: collections.Counter) -> int:
    """`arrangement`'s rank among its multiset's (`counts`) in lexicographic order."""
    left, rank = collections.Counter(counts), 0
    for key in arrangement:
        for smaller in sorted(held for held in left if held < key and left[held]):
            left[smaller] -= 1
            rank += _arrangements(left)
            left[smaller] += 1
        left[key] -= 1
    return rank


def _arranged(rank: int, counts: collections.Counter) -> tuple[TwinKey, ...]:
    """The arrangement of the multiset `counts` of lexicographic `rank` (`_ranked`'s inverse)."""
    left, arranged = collections.Counter(counts), []
    for _ in range(counts.total()):
        for key in sorted(held for held in left if left[held]):
            left[key] -= 1
            below = _arrangements(left)
            if rank < below:
                arranged.append(key)
                break
            rank -= below
            left[key] += 1
    return tuple(arranged)


def draws_none(question: Question, fewest: int) -> TypeGuard[Choice]:
    """Whether a training read may draw a "none of the above" on `question` (`Encoding`): a choice of at
    least `fewest` options."""
    return isinstance(question, Choice) and len(question.options) >= fewest


def _none_of_the_above(question: Choice, label: int, *, drop: bool) -> tuple[Choice, int]:
    """`question` with a "none of the above" option last, and without its
    right option when `drop`; the new label. A question that offers the option
    already keeps it where it stands, as its own description writes it, and
    one whose right option it is stays as it is, so the option added never
    shortens a question, nor does dropping lengthen it past the one added."""
    described = dict(zip(question.options, question.descriptions, strict=True))
    right = question.options[label]
    if drop and right != NONE_OF_THE_ABOVE:
        described.pop(right)
    described.setdefault(NONE_OF_THE_ABOVE, "none of the other options fits")
    options = list(described)
    return Choice(question.instructions, described), options.index(NONE_OF_THE_ABOVE if drop else right)


@dataclass(frozen=True)
class FittedRow:
    example: Example
    names: tuple[str, ...]
    length: int
    truncated: bool
    tokens: np.ndarray
    """The state's tokens, which the encoding lays out again, as int32: a read
    held in memory keeps them for every example."""
    cuts: Mapping[str, int] = field(default_factory=dict)
    """The tokens each cut removed from the row, by what it cut (`Encoded.cuts`)."""
    declined: str | None = None
    """Why a training read declines the row's "none of the above" beside each of its answered choices
    (`drawn_refusal`: the layout refuses it, or it would cut the state further), so a read that draws
    the option for it lays it out as it was admitted (`Encoding`); None where the row takes it or no
    read draws one (`Fit._declined`)."""
    context: int = 0
    """The context tokens the row reads beside its own: its example's, or its schema where the schema is
    its context (`Encoded.spans_in_context`)."""
    ordinal: int = 0
    """Its example's place among the grouped examples of its record that train apart (`Fit._apart`), which
    names the row with its questions (`DecisionIds`); 0 for an example alone."""


def drawn_refusal(layout: Layout, row: Encoded, context_length: int | None,
                  admitted: Mapping[str, int] | None) -> str | None:
    """Why a training read declines the "none of the above" it drew for `row`, its context resolved
    (`with_context`): the layout refuses the row (`Layout.refusal`), or the option's line cuts more of the
    state (`state_cut`) or, lengthening a schema read as the row's context, more of the context after it
    (`context_cut`) than the row was `admitted` with, which its data report counted (`FittedRow.cuts`);
    None where the row stands as drawn. The option's own line under a declared question budget is the
    budget's (`options_alike` where it leaves two alike)."""
    refused = layout.refusal(row, context_length)
    if refused is not None or admitted is None:
        return refused
    for kinds, reason in ((("state", "state_characters"), "state_cut"), (("context",), "context_cut")):
        if any(row.cuts.get(kind, 0) > admitted.get(kind, 0) for kind in kinds):
            return reason
    return None


def _cuts(rows: Iterable[FittedRow]) -> dict[str, tuple[int, int]]:
    """The cuts of `rows`, by what each cut: the rows it shortened and the tokens it removed
    (`cut_counts`)."""
    return cut_counts(row.cuts for row in rows)


def _declined(rows: Iterable[FittedRow]) -> dict[str, int]:
    """The rows of `rows` whose "none of the above" a training read declines, by the reason the layout
    refuses it (`FittedRow.declined`), as a corpus counts them (`_dew_declined`)."""
    return dict(collections.Counter(row.declined for row in rows if row.declined is not None))


def _row_facts(rows: Sequence[FittedRow]) -> Batch:
    return {"_dew_truncated": any(row.truncated for row in rows), "_dew_cut": _cuts(rows),
            "_dew_declined": _declined(rows)}


def _single(row: FittedRow) -> Batch:
    options = max(len(row.example.questions[name].options) for name in row.names)
    return {"decision": row, "_dew_length": row.length, **_row_facts((row,)),
            "_dew_bounds": {"slots": {"questions": len(row.names), "options": options}}}


@dataclass(frozen=True)
class Fit(pygrain.MapTransform):
    layout: Layout
    tokenizer: Tokenizer
    specials: Specials
    head: Head
    context_length: int | None = None
    """The most context tokens the backbone's cross-attention reads, or None where it reads none: an
    example whose context is longer keeps its first tokens, the cut counted with its cuts
    (`with_context`, `data/cut/<corpus>/context`), so none is cut silently."""
    grouped: bool = False
    """Whether the objective reads consistency groups, whose members may stand in rows of their own: an
    example's questions under a layout of a question a row, or grouped examples' (`GroupedExamples`),
    whose rows then train as one unit (`_unit`)."""
    bounds: Bounds | None = None
    """The most rows and questions a packed window holds, which a unit of rows fits in or is rejected."""
    none_of_the_above: float = 0.0
    """The rate the training encoding adds a "none of the above" at (`Encoding`), for which a unit's
    rows are budgeted at their longest."""
    context_window: int | None = None
    """The most context tokens a packed window holds (`DecisionObjective.context_window`), which a unit's
    rows' contexts fit in or the unit trains apart."""
    scored: bool = False
    """Whether the rows are scored, as a validation pass or a server reads them, not trained on: a row
    whose declared budgets cut its options alike is laid out as its release answers it, counted
    (`options_alike` in its cut record), where training leaves it out (`Layout.refusal`)."""
    none_of_the_above_options: int = field(default=0, repr=False, metadata={ADDED: True})
    """The fewest options a choice holds to draw a "none of the above" (`Encoding`, `draws_none`)."""
    context_encoder: ContextReader | None = field(default=None, repr=False, metadata={ADDED: True})
    """The encoder a run configures for its context, whose tokenization a row's context is read by
    (`Encoding.context_encoder`); None, the decision's tokenizer."""
    rejects = True

    @property
    def context_reader(self) -> Tokenizer | ContextReader:
        """What a row's context is tokenized by (`dew.decision.layout.context_tokens`)."""
        return self.tokenizer if self.context_encoder is None else self.context_encoder

    def map(self, element: Batch) -> Batch | Rejected:
        fitted = self._fitted(element)
        # A cut an earlier step made of the record stands beside the rows' own (`composed`).
        earlier = element.get("_dew_cut")
        if not earlier:
            return fitted
        if isinstance(fitted, Rejected):
            removed = collections.Counter({kind: tokens for kind, (_, tokens) in earlier.items()})
            return dataclasses.replace(fitted, cut=removed + collections.Counter(fitted.cut))
        return {**fitted, "_dew_cut": composed(earlier, fitted.get("_dew_cut", {})), "_dew_truncated": True}

    def _fitted(self, element: Batch) -> Batch | Rejected:
        held = element.get("example", element)
        if self.grouped and isinstance(held, (Example, GroupedExamples)):
            # A parsed row's groups as its row stated them, read only where consistency weighs them.
            held = grouped_by(element, held)
        if isinstance(held, GroupedExamples) or (isinstance(held, Mapping) and "examples" in held):
            grouped = GroupedExamples.of(held, groups=self.grouped)
            # Without a consistency term the examples are rows of their own, which no window ties.
            return self._unit(grouped) if self.grouped else self._apart(grouped)
        example = Example.of(held, groups=self.grouped)
        if self.grouped and example.groups and not self.layout.joint:
            # Its grouped questions stand in rows of their own, which train as one unit.
            return self._unit(GroupedExamples((example,)))
        labels = example.labels()
        if not labels:
            return Rejected("unlabelled")
        asked = example.questions if self.layout.joint else {name: example.questions[name] for name in labels}
        fitted = self._rows(example, asked)
        if isinstance(fitted, Rejected):
            return fitted
        return _single(fitted[0]) if self.layout.joint else {"decision_rows": fitted, **_row_facts(fitted)}

    def _rows(self, example: Example, asked: Mapping[str, Question]) -> tuple[FittedRow, ...] | Rejected:
        """`example`'s rows of the questions `asked`, as the layout lays them out, or why none fit."""
        state = self.layout.state(self.tokenizer, self.specials, example.state)
        laid = self.layout.rows(self.tokenizer, self.specials, example.state, asked, tokens=state,
                                request=example.questions)
        # Counted under its reason, as a server counts the request it refuses (`Layout.refusal`); a
        # scored row whose options a declared cut left alike is answered as a server answers it.
        refusals = [self.layout.refusal(row, self.context_length) for row in laid]
        refused = next((reason for reason in refusals
                        if reason is not None and not (self.scored and reason == "options_alike")), None)
        if refused is not None:
            removed = sum((collections.Counter(row.cuts) for row in laid), collections.Counter())
            return Rejected(refused, cut=removed)
        unread: dict[str, int] = {}
        if self.context_length is not None:
            # Its context as its encoding lays it out, a context cut to its room counted with its cuts.
            laid = with_context(laid, self.context_reader, example.context, self.context_length)
        contexts = [len(row.context or ()) for row in laid]
        lost = context_tokens(self.context_reader, example.context)[1] if self.context_length is None else 0
        if lost:
            # A backbone that reads no context leaves the example's unread, counted as a cut of it.
            unread["context"] = lost
        self.head.validate_rows(laid)
        tokens = np.asarray(state, np.int32)
        return tuple(FittedRow(example, tuple(question.name for question in row.questions), len(row.tokens),
                               row.state_kept < row.state_tokens, tokens, {**row.cuts, **unread},
                               self._declined(example, row, state), context)
                     for row, context in zip(laid, contexts, strict=True))

    def _declined(self, example: Example, row: Encoded, state: Sequence[int]) -> str | None:
        """Why a training read declines `row`'s "none of the above" beside each of its answered choices,
        the longest its draw makes it (`Encoding`; in place of a right option, the option shortens
        it): the layout refuses it, or it cuts more of the state than `row` (`drawn_refusal`), which the
        read then declines (`FittedRow.declined`); None where the row takes it, where no read draws
        one, or where its questions take none."""
        if not self.none_of_the_above or self.scored:
            return None
        labels = example.labels()
        asked: dict[str, Question] = {}
        for laid in row.questions:
            question = example.questions[laid.name]
            if laid.name in example.answers and draws_none(question, self.none_of_the_above_options):
                question = _none_of_the_above(question, labels[laid.name], drop=False)[0]
            asked[laid.name] = question
        if all(asked[laid.name].options == example.questions[laid.name].options for laid in row.questions):
            return None
        laid = self.layout.rows(self.tokenizer, self.specials, example.state, asked, tokens=state,
                                request=example.questions)
        if len(laid) != 1:
            # A row over one state its added options leave no room in (`SegmentLayout.shared_state`).
            return "unfit"
        refused = self.layout.refusal(laid[0], self.context_length)
        if refused is not None:
            return refused
        if self.context_length is not None:
            # Its context as the encoding lays it out, a schema the option lengthens cutting more of it.
            laid = with_context(laid, self.context_reader, example.context, self.context_length)
        return drawn_refusal(self.layout, laid[0], self.context_length, row.cuts)

    def _apart(self, grouped: GroupedExamples) -> Batch | Rejected:
        """Grouped examples' labelled rows, each as an example of its own lays it out (`QuestionRows`
        spreads them), where no consistency term reads their groups: an example that does not fit is
        left out as it would be alone, its siblings kept, and counted under its reason (`_dew_rejected`)
        with the tokens its cuts removed (`_dew_left_out_cut`), or refused with every member's where
        none is kept."""
        rows, reasons, removed = [], collections.Counter(), collections.Counter()
        for ordinal, example in enumerate(grouped.examples):
            labels = example.labels()
            if not labels:
                reasons["unlabelled"] += 1
                continue
            asked = (example.questions if self.layout.joint
                     else {name: example.questions[name] for name in labels})
            fitted = self._rows(example, asked)
            if isinstance(fitted, Rejected):
                reasons[fitted.reason] += 1
                removed.update(fitted.cut)
                continue
            rows.extend(dataclasses.replace(row, ordinal=ordinal) for row in fitted)
        if rows:
            return {"decision_rows": tuple(rows), **_row_facts(rows), "_dew_rejected": dict(reasons),
                    "_dew_left_out_cut": dict(removed)}
        return Rejected(next((reason for reason in ("unfit", "options_alike") if reason in reasons),
                             "unlabelled"), cut=removed)

    def _longest(self, row: FittedRow) -> tuple[int, int]:
        """The most tokens `row` encodes to where the training encoding may give each answered choice a
        "none of the above" (`Encoding`), and the most context tokens it reads: the longest of the row as
        it is, with the option added beside every answered choice's options, and with it in place of
        each one's right option. A row of a question each is these three exactly, since its layout may
        trim its options together (`SegmentLayout`), so that adding one can shorten the row; a row of
        several questions lays them out untrimmed, where adding the option beside every one is the
        longest: it lengthens each question by the option or leaves it as it is (`_none_of_the_above`),
        and the state takes the room the rest leaves. A schema read as the row's context lengthens as
        its row does; an example's context does not change."""
        if not self.none_of_the_above:
            return row.length, row.context
        sizes = [(row.length, row.context),
                 *(_with_none(self.layout, self.tokenizer, self.specials, row, self.none_of_the_above_options,
                              drop, context_length=self.context_length, reader=self.context_reader)
                   for drop in (False, True))]
        return max(tokens for tokens, _ in sizes), max(context for _, context in sizes)

    def _unit(self, grouped: GroupedExamples) -> Batch | Rejected:
        """Grouped examples' rows as one unit, which the packer places in one window: each example's
        rows as the layout lays them out, with the example's index (`FittedUnit`), a row of each of its
        labelled and grouped questions under a layout of a question a row, its one row under a joint
        layout. A unit with no labelled question is rejected. One that no window holds (its tokens,
        rows or questions past the window's), or one of whose examples fits no row, trains its examples
        apart (`_apart`), as rows of their own that no consistency term ties: its labelled examples that
        fit are kept, where a unit dropped whole dropped them with it."""
        if not any(example.labels() for example in grouped.examples):
            return Rejected("unlabelled")
        rows: list[tuple[int, FittedRow]] = []
        for index, example in enumerate(grouped.examples):
            named = set(example.labels()) | {name for name in example.questions
                                             if grouped.group_of(index, name) is not None}
            if not named:
                continue
            asked = (example.questions if self.layout.joint else
                     {name: question for name, question in example.questions.items() if name in named})
            fitted = self._rows(example, asked)
            if isinstance(fitted, Rejected):
                return self._apart(grouped)
            rows.extend((index, row) for row in fitted)
        sizes = [self._longest(row) for _, row in rows]
        length, contexts = sum(tokens for tokens, _ in sizes), sum(context for _, context in sizes)
        questions = sum(len(row.names) for _, row in rows)
        bounds = self.bounds
        held = self.context_window is None or contexts <= self.context_window
        if length > self.layout.max_len or not held or (
                bounds is not None and (len(rows) > bounds.segments or questions > bounds.questions)):
            return self._apart(grouped)
        options = max(len(grouped.examples[index].questions[name].options)
                      for index, row in rows for name in row.names)
        return {"decision_unit": FittedUnit(grouped, tuple(rows)), "_dew_length": length,
                "_dew_truncated": any(row.truncated for _, row in rows),
                "_dew_cut": _cuts(row for _, row in rows), "_dew_declined": _declined(row for _, row in rows),
                "_dew_bounds": {"slots": {"questions": questions, "options": options}}}


def _with_none(layout: Layout, tokenizer: Tokenizer, specials: Specials, row: FittedRow, fewest: int,
               drop: bool, names: Collection[str] | None = None,
               context_length: int | None = None, reader: Tokenizer | ContextReader | None = None,
               ) -> tuple[int, int]:
    """The tokens and context tokens `row` lays out to with a "none of the above" (`Encoding`) beside each
    of its answered choices' options that draws one (`draws_none`, `fewest`), or in place of its right
    option where `drop`: each such question of `names` where given, of the row's every one otherwise. A
    schema read as the row's context lengthens as its row does, the example's context after it in the room
    the schema leaves under `context_length` (`with_context`, read by `reader`, the decision's tokenizer
    where None), the example's context resolved for such a row alone; an example's context alone does not
    change, and is the row's own count (`FittedRow.context`)."""
    example = row.example
    labels = example.labels()
    asked = {name: (_none_of_the_above(question, labels[name], drop=drop)[0]
                    if name in example.answers and draws_none(question, fewest)
                    and (names is None or name in names) else question)
             for name in row.names for question in (example.questions[name],)}
    laid = layout.rows(tokenizer, specials, example.state, asked, tokens=row.tokens.tolist(),
                       request=example.questions)
    in_context = any(each.spans_in_context for each in laid)
    if (in_context and context_length is not None
            and all(len(each.context or ()) <= context_length for each in laid)):
        laid = with_context(laid, tokenizer if reader is None else reader, example.context, context_length)
    schemas = sum(len(each.context or ()) for each in laid if each.spans_in_context)
    return sum(len(each.tokens) for each in laid), schemas or row.context


@dataclass(frozen=True)
class FittedUnit:
    """Rows that train together in one window (`Fit._unit`): each the index of its example in `grouped`
    and its fitted row."""

    grouped: GroupedExamples
    rows: tuple[tuple[int, FittedRow], ...]


def _unit_row(encoded: Sequence[Batch]) -> Batch:
    """A unit's encoded rows as one document the packer places whole: the fields along the tokens and
    along the questions laid end to end, with each token's and each question's row in the unit (`row`,
    `question_row`), and one entry a row along an axis of its own (`unit_rows`), which bounds a window's
    rows. Each row's spans stay its own; the window counts them from where the row starts in it
    (`PackedRows`)."""
    joined = {name: np.concatenate([np.asarray(row[name]) for row in encoded])
              for name in encoded[0] if name not in ("row", "question_row", "unit_rows", "context_row")}
    ids = np.arange(len(encoded), dtype=np.int32)
    for axis, member in (("tokens", "row"), ("kinds", "question_row"), ("context", "context_row")):
        if axis in encoded[0]:
            joined[member] = np.repeat(ids, [len(row[axis]) for row in encoded])
    joined["unit_rows"] = np.zeros(len(encoded), np.int32)
    return joined


def _encoded_unit(encoding: "Encoding", unit: FittedUnit, rng: np.random.Generator | None) -> Batch:
    """A unit's rows encoded each as `encoding` encodes a row, its groups numbered in the unit, their members'
    orders drawn together over its rows (`_TwinOrders`)."""
    def group_of(index: int) -> GroupOf:
        return lambda name: unit.grouped.group_of(index, name)
    twins = _TwinOrders()
    return _unit_row([encoding(row.example, row.names, rng, row.tokens, group_of(index), admitted=row.cuts,
                               twins=twins) for index, row in unit.rows])


@dataclass(frozen=True)
class QuestionRows:
    def flat_map(self, element: Batch) -> Sequence[Batch]:
        if "decision_rows" not in element:
            # A joint layout's row, or a unit of rows the packer places whole.
            return (element,)
        return tuple(_single(row) for row in element["decision_rows"])


def _fitted(element: Batch) -> FittedRow:
    fitted = element["decision"]
    if not isinstance(fitted, FittedRow):
        raise ValueError("decision encoding needs the fitted decision row")
    return fitted


@dataclass(frozen=True)
class LayoutRows(pygrain.RandomMapTransform):
    encoding: Encoding

    def random_map(self, element: Batch, rng: np.random.Generator) -> Batch:
        return _encoded(self.encoding, element, rng)

    def shortest(self, record: Batch, field: str) -> int:
        """The fewest `field` tokens any draw of this read lays `record` out to (`dew.data.pipeline.
        Shortest`, which a memory read bounds its windows' documents by): a row's (`Encoding.fewest_tokens`),
        a unit's its rows' together, which the packer places whole."""
        if field != "tokens":
            raise ValueError(f"a decision row's draws lay out its tokens, not {field!r}")
        if "decision_unit" in record:
            return sum(self.encoding.fewest_tokens(row) for _, row in record["decision_unit"].rows)
        return self.encoding.fewest_tokens(_fitted(record))


@dataclass(frozen=True)
class EvaluateRows(pygrain.MapTransform):
    encoding: Encoding

    def map(self, element: Batch) -> Batch:
        return _encoded(self.encoding, element, None)


def _encoded(encoding: Encoding, element: Batch, rng: np.random.Generator | None) -> Batch:
    if "decision_unit" in element:
        laid = _encoded_unit(encoding, element["decision_unit"], rng)
    else:
        row = _fitted(element)
        laid = encoding(row.example, row.names, rng, row.tokens,
                        admitted=row.cuts if rng is not None else None)
    return laid if DOCUMENT_ID not in element else {**laid, DOCUMENT_ID: element[DOCUMENT_ID]}


@dataclass(frozen=True)
class ConfigureLayout:
    layout: Layout
    tokenizer: Tokenizer
    specials: Specials
    shuffle: bool
    none_of_the_above: float
    train: bool
    context_length: int | None = None
    grouped: bool = False
    none_of_the_above_options: int = field(default=0, repr=False, metadata={ADDED: True})
    """The fewest options a choice holds to draw a "none of the above" (`Encoding`)."""
    context_encoder: ContextReader | None = field(default=None, repr=False, metadata={ADDED: True})
    """The encoder a run configures for its context (`Encoding.context_encoder`)."""
    twins: str | None = field(default=None, repr=False, metadata={ADDED: True})
    """How its training rows draw their consistency groups' members' option orders (`TWIN_ORDERS`) where
    they carry their groups (`grouped`), which a position's plan records: None where they carry none."""

    def __call__(self, metadata: Mapping[str, object]) -> LayoutRows | EvaluateRows:
        width = option_width(record(metadata["slots"], "decision slots"), self.none_of_the_above,
                             self.none_of_the_above_options)
        if width < 1:
            raise ValueError("decision source slot maxima must be positive")
        encoding = Encoding(self.layout, self.tokenizer, self.specials, width, self.shuffle,
                            self.none_of_the_above, self.context_length, self.grouped,
                            none_of_the_above_options=self.none_of_the_above_options,
                            context_encoder=self.context_encoder)
        return LayoutRows(encoding) if self.train else EvaluateRows(encoding)


def option_width(slots: Mapping[str, object], none_of_the_above: float, fewest: int = 0) -> int:
    """The option slots a question of a run's rows takes: the most options a question of its data asks
    (`slots`), and one more where a training read draws "none of the above" beside them, which it does
    only on a choice of at least `fewest` options (`draws_none`)."""
    widest = integer(slots.get("options"), "slots.options")
    return widest + int(none_of_the_above > 0 and widest >= fewest)


TRAINING_FIELDS = (QuestionField("labels", (), np.int32, when="trained"),
                   QuestionField("scored", (), np.bool_, when="trained"),
                   QuestionField("targets", (OPTIONS,), np.float32, when="trained"),
                   QuestionField("classes", (OPTIONS, 2), np.int32, when="trained"),
                   QuestionField("groups", (), np.int32, fill=-1, when="grouped"),
                   QuestionField("canonical", (OPTIONS,), np.int32, fill=-1, when="grouped"),
                   QuestionField("question_row", (), np.int32, when="grouped"))
"""The fields along a training row's questions beside the model's (`QUESTION_FIELDS`): each question's
gold `labels`, whether it is `scored`, its soft `targets` over its option slots, each option slot's class
(`class_id`, its question's name and its option's key, which a per-class metric reads), and, where its
questions stand in consistency groups (`Example.groups`, `GroupedExamples`), each one's group and each
option slot's `canonical` option, -1 for none, and its row in its unit of rows (`question_row`, `_unit`)."""


def _along(layout: Layout, grouped: bool = False, trained: bool = True) -> tuple[str, ...]:
    """The fields along the questions of `layout`'s rows (`QUESTION_FIELDS`), with a training row's gold
    (`TRAINING_FIELDS`) where they are `trained`: its readout's where its options stand under labels,
    and their consistency groups' where they carry them (`grouped`)."""
    labelled = isinstance(layout, SegmentLayout) and layout.labels is not None
    carried = ("always", *(("trained",) if trained else ()), *(("labelled",) if labelled else ()),
               *(("grouped",) if grouped else ()))
    declared = (*QUESTION_FIELDS, *TRAINING_FIELDS)
    # The model's and training's fields, then the labelled readout, then the groups, as rows carry them.
    return tuple(field.name for when in carried for field in declared if field.when == when)


def _along_fields(element: Batch) -> tuple[str, ...]:
    """The declared fields along the questions (`QUESTION_FIELDS`, `TRAINING_FIELDS`) that `element`
    carries and a training row always does, in their declared order."""
    return tuple(field.name for field in (*QUESTION_FIELDS, *TRAINING_FIELDS)
                 if field.name in element and field.when in ("always", "trained"))


def packing(layout: Layout, bounds: Bounds, context_window: int | None = None, grouped: bool = False,
            trained: bool = True) -> Pack:
    """Rows of `layout` packed first-fit into windows of its `max_len`, each
    window's rows, questions and options within `bounds` (`Layout.bounds`),
    and with a `context_window` each row's context along an axis of its own of
    that many tokens, end to end in the order their rows stand (`PackedRows`'
    `context_segments`): a window holds rows while both its streams do. A
    `trained` row carries its gold along its questions; a scored one
    (`model_row`) carries the model's fields alone."""
    parallel = per_question(layout) and layout.parallel
    # A row of questions over one state lays each at its own row's positions, each question's own part a
    # document continuing the shared part (`SegmentLayout.shares`, `Encoded.forked`).
    forked = per_question(layout) and layout.shares
    # With siblings, each question's document continuing the one before it (`Encoded.forked_parents`).
    chained = forked and per_question(layout) and layout.siblings
    blocked = isinstance(layout, SegmentLayout) and layout.blocks
    streamed = layout.attention is not None
    along = tuple((name, bounds.questions) for name in _along(layout, grouped, trained))
    if context_window is not None:
        along = (*along, ("context", context_window))
        if grouped:
            # Each context token's row in its unit, as `row` numbers the tokens'.
            along = (*along, ("context_row", context_window))
    if grouped:
        # A unit of rows packs as one document, one entry a row on an axis of the window's rows.
        along = (*along, ("unit_rows", bounds.segments))
    fields = ("tokens", *(("positions",) if parallel or forked else ()), *(("slots",) if parallel else ()),
              *(("blocks",) if blocked else ()),
              *(("streams",) if streamed else ()), *(("forked",) if forked else ()),
              *(("forked_parents",) if chained else ()),
              *(("row",) if grouped else ()))
    return Pack(layout.max_len, fields, segments=bounds.segments, along=along)


def _rows(batch: Batch, spans_in_context: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each packed row's tokens, questions and options, window by window: a question the row its span
    starts in, or, where the spans are the context's, the window's one row (`question_owners`)."""
    segments = np.asarray(batch["segments"])
    owners = question_owners(segments, batch["spans"], np.asarray(batch["questions"]), spans_in_context,
                             rows=batch.get("question_rows"))
    options = np.sum(np.asarray(batch["options"], bool), axis=-1)
    counted = []
    for window, owner, option in zip(segments, owners, options, strict=True):
        rows = int(window.max()) + 1
        counted.append(np.stack([np.bincount(window, minlength=rows), np.bincount(owner, minlength=rows),
                                 np.bincount(owner, weights=option, minlength=rows).astype(np.int64)])[:, 1:])
    lengths, questions, real = np.concatenate(counted, axis=1)
    return lengths, questions, real


def _unit_rows(element: Batch, units: np.ndarray, owned: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A window's rows, numbered from 1 in the order they stand and 0 for padding, from the packer's
    documents (`units`, `owned` each question's) and each token's and question's row in its unit
    (`row`, `question_row`; a unit of one row where the window holds none); each question's row; and
    each token's position in its row, as `dew.layout.coordinates` counts a document's tokens."""
    if "row" not in element:
        return units, owned, np.asarray(element["tokens_positions"])
    numbered = _numbered(element, units)
    segments = numbered(units, element["row"])
    owners = numbered(owned, element["question_row"])
    positions = coordinates(segments=segments[None], xp=np).positions
    assert positions is not None, "a window's coordinates count its documents' tokens"
    return segments, owners, np.asarray(positions[0])


def _numbered(element: Batch, units: np.ndarray) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:
    """How a window numbers its rows from its packer's documents (`units`) and each token's row in its
    unit (`row`): from 1 in the order they stand, 0 for padding, for anything along the window that
    names its unit and its row in it (a question, a context token)."""
    inner = np.asarray(element["row"])
    width = int(max(inner.max(initial=0), np.asarray(element["question_row"]).max(initial=0),
                    np.asarray(element.get("context_row", inner)).max(initial=0))) + 1
    standing = np.unique((units.astype(np.int64) * width + inner)[units > 0])

    def numbered(documents: np.ndarray, rows: np.ndarray) -> np.ndarray:
        keys = documents.astype(np.int64) * width + np.asarray(rows)
        return np.where(documents > 0, np.searchsorted(standing, keys) + 1, 0).astype(np.int32)

    return numbered


def _window_groups(element: Batch, owners: np.ndarray, options: np.ndarray
                   ) -> tuple[np.ndarray, np.ndarray]:
    """A window's consistency groups numbered apart across its units, each unit's group `g` (`owners`:
    each question's unit) the window's own index of `(unit, g)`, and the padding the packer added back
    at -1: a question slot of no unit is in no group, and an option slot of no option maps to no
    canonical option."""
    groups = np.asarray(element["groups"]).astype(np.int64)
    real = (owners > 0) & (groups >= 0)
    keys = np.where(real, owners.astype(np.int64) * (groups.shape[-1] + 1) + groups, -1)
    numbered = np.full(groups.shape, -1, np.int32)
    if real.any():
        _, index = np.unique(keys[real], return_inverse=True)
        numbered[real] = index.astype(np.int32)
    canonical = np.where(options & (owners > 0)[..., None], np.asarray(element["canonical"]), -1)
    return numbered, canonical.astype(np.int32)


def _row_starts(along: np.ndarray, owners: np.ndarray) -> np.ndarray:
    """Where the row each question of `owners` belongs to starts along a stream whose rows `along`
    numbers in the order they stand (0 for padding): past the slots of the rows before it, as
    `document_spans` extends each (a row with none of the stream's slots, an empty context, starts where
    the next does), each padding question's 0."""
    rows = int(max(along.max(initial=0), owners.max(initial=0)))
    first, end = document_spans(along[None], rows, xp=np)
    before = np.concatenate([[0], np.cumsum(end[0] - first[0])])
    return np.concatenate([[0], before]).astype(np.int32)[owners]


@dataclasses.dataclass(frozen=True)
class DecisionIds:
    """A fitted unit's id (`DOCUMENT_ID`), which a numbered pack names it by (`Pack.numbered`), stamped
    before its layout is drawn (`LayoutRows`, which carries it): its source record's position, and the place
    of its example among the record's grouped examples (0 for an example alone) with the questions it asks
    (a unit of several rows, each row's), hashed below 2**62, so each row a record's examples and questions
    make (`QuestionRows`, sharing the record's position) has its own, the same however its options are
    shuffled, packed or resumed (row 16030)."""

    def __call__(self, index: int, element: Batch) -> Batch:
        unit = element.get("decision_unit")
        if isinstance(unit, FittedUnit):
            asked = tuple((at, row.names) for at, row in unit.rows)
        else:
            fitted = _fitted(element)
            asked = ((fitted.ordinal, fitted.names),)
        keyed = hashlib.blake2b(repr((index, asked)).encode(), digest_size=8).digest()
        return {**element, DOCUMENT_ID: int.from_bytes(keyed, "big") >> 2}


def row_documents(element: Batch, units: np.ndarray, segments: np.ndarray, slots: int) -> np.ndarray:
    """A numbered window's rows (`DOCUMENTS_FIELD`, `[slots, 2]`, slot r - 1 the row `segments` numbers r)
    from its packer's documents (`units`, each token's; the window's `DOCUMENTS_FIELD` a slot each): a unit
    of one row its unit's id, a unit of several (`row`, each token's row in its unit) its unit's id and its
    row there hashed below 2**62, so a row's id is the same however the units are packed."""
    held = np.full((slots, 2), -1, np.int32)
    present = segments > 0
    numbers, first = np.unique(segments[present], return_index=True)
    if numbers.size and int(numbers[-1]) > slots:
        raise ValueError(f"a window holds row {int(numbers[-1])}, past the {slots} rows it numbers")
    halves = np.asarray(element[DOCUMENTS_FIELD])[units[present][first] - 1]
    if "row" in element:
        ids = (halves[:, 0].astype(np.int64) << 32) | halves[:, 1].view(np.uint32).astype(np.int64)
        inner = np.asarray(element["row"])[present][first]
        mixed = np.asarray([int.from_bytes(hashlib.blake2b(repr((int(unit), int(row))).encode(),
                                                           digest_size=8).digest(), "big") >> 2
                            for unit, row in zip(ids, inner, strict=True)], np.int64)
        halves = np.stack([(mixed >> 32).astype(np.int32),
                           (mixed & 0xFFFFFFFF).astype(np.uint32).view(np.int32)], axis=-1)
    held[numbers - 1] = halves
    return held


def forked_documents(layout: Layout, bounds: Bounds) -> int | None:
    """The most documents a window of `layout`'s rows holds where they ask questions over one state
    (`SegmentLayout.shares`): a shared part a row and an own part a question, within `bounds`; None for
    rows of one document."""
    if not (per_question(layout) and layout.shares):
        return None
    return bounds.segments + bounds.questions


@dataclass(frozen=True)
class PackedRows(pygrain.MapTransform):
    """A window of packed rows (`packing`) as `DecisionInputs` reads it: each
    question's row as the packer placed it (`question_rows`), each row's spans
    moved to where it starts in the window, along its tokens, or along the
    window's contexts where its spans are its context's (`spans_in_context`),
    and with `option_slots` the window's real options compacted to that many
    slots (`compacted`). Every window is `max_length` tokens, which a token
    budget divides into rows."""

    lays_out_windows: ClassVar[bool] = True
    max_length: int
    option_slots: int | None = None
    spans_in_context: bool = False
    documents: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """The most documents a window of rows over one state holds (`Encoded.forked`): its rows' shared parts
    and their questions' own parts, a shape a window keeps fixed (`DecisionInputs.parents`). Added since runs
    were saved, so a window of none writes the step a run always recorded (`dew._records.ADDED`)."""
    numbered: int | None = dataclasses.field(default=None, repr=False, metadata={ADDED: True})
    """The most rows a numbered window names (`dew.batch.DOCUMENTS_FIELD`, a slot a row: `row_documents`),
    where its pack numbers its documents (`Pack.numbered`); None names none. Added as `documents` was."""

    def map(self, element: Batch) -> Batch:
        units = np.asarray(element["tokens_segment_ids"])
        owned = np.asarray(element["kinds_segment_ids"])
        segments, owners, positions = _unit_rows(element, units, owned)
        contexts = self._context_rows(element, units) if "context" in element else None
        # A row's spans count from where it starts along the stream they index: its tokens, or its context.
        along = contexts if self.spans_in_context and contexts is not None else segments
        moved = _row_starts(along, owners)
        options = np.asarray(element["options"])
        laid = {name: element[name] for name in ("tokens", *_along_fields(element))} | {
            LAID_DOCUMENTS: segments,
            "positions": element.get("positions", positions),
            "question_rows": owners.astype(np.int32),
            "spans": element["spans"] + moved[:, None],
            "option_spans": element["option_spans"] + (moved[:, None] * options)[..., None],
        }
        if "readout" in element:
            # A question's answer cue moves with its row's tokens in the window, whichever stream its
            # spans index.
            row_moved = moved if along is segments else _row_starts(segments, owners)
            laid["readout"] = element["readout"] + row_moved
        if "groups" in element:
            # A group is its unit's: the packer's documents, before they are cut into their rows.
            laid["groups"], laid["canonical"] = _window_groups(element, owned, options)
        if "slots" in element:
            laid["slots"] = element["slots"]
        if "blocks" in element:
            # Each row keeps its own blocks where the window packed it; the padding is in none.
            laid["blocks"] = np.where(segments > 0, np.asarray(element["blocks"]), -1).astype(np.int32)
        if "streams" in element:
            # Each row keeps its tokens' streams where the window packed it; the padding is in none.
            laid["streams"] = np.where(segments > 0, np.asarray(element["streams"]), -1).astype(np.int32)
        if "forked" in element:
            if self.documents is None:
                raise ValueError("a window of rows over one state states the most documents it holds")
            # Each row's shared part its document 1, each question's own part continuing it, or with
            # siblings the question's before it (`Encoded.forked_parents`).
            forked = np.asarray(element["forked"])
            parent = (np.asarray(element["forked_parents"]) if "forked_parents" in element
                      else (forked > 1).astype(np.int32))
            laid["documents"], laid["parents"] = window_forks(segments, forked, parent, self.documents)
        if contexts is not None:
            laid["context"] = element["context"]
            laid["context_segments"] = contexts
            laid["context_lengths"] = np.int32(np.count_nonzero(contexts))
        if "row" not in element:
            # Its rows are the packer's documents as it wrote them: the read's coordinates step states the
            # most a window holds, which the read measured, and refuses a window past it
            # (`dew.data.steps.generic.Coordinated`, `tokens_bound`); the task lays its rows out itself
            # (`DecisionInputs.coordinates`). A unit of rows packs as one document, so a grouped window's
            # rows keep the objective's own bound.
            laid["tokens_segment_ids"] = units
        if self.option_slots is not None:
            laid["option_slots"], laid["slotted"] = compacted(options, self.option_slots)
        if self.numbered is not None:
            laid[DOCUMENTS_FIELD] = row_documents(element, units, segments, self.numbered)
        return laid

    @staticmethod
    def _context_rows(element: Batch, units: np.ndarray) -> np.ndarray:
        """Each context token's row in the window, its rows' contexts in the order the rows stand,
        numbered as `segments` numbers their tokens (0 for padding)."""
        contexts = np.asarray(element["context_segment_ids"])
        if "row" in element:
            return _numbered(element, units)(contexts, element["context_row"])
        return contexts.astype(np.int32)
