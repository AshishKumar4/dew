"""Rows of a request's questions over one copy of its state (`SegmentLayout.shared_state`).

Each question's own row (`SegmentLayout._written`) writes the state and what precedes the question, then the
question's own part: its instructions, options and cue. A row over one state writes that shared part once,
its document 1, and each question's own part after it as a document continuing it (`Encoded.forked`,
`dew.layout.Forks`), each token at the position its own row lays it at, so each question reads the shared
part and itself as its own row does, a recurrent layer from the state the shared part leaves. The shared part
reads none of a question (`shared_tokens`), so rows of several requests over one state are one row too
(`joined`), and a part one request computed serves the next that writes it (`continuing`).
"""

from __future__ import annotations

import bisect
import dataclasses
import itertools
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew.data.forked_rows import over_prefix
from dew.decision.layout import (
    AnswerCue,
    Encoded,
    Instructions,
    Laid,
    Layout,
    OptionLines,
    SegmentLayout,
    State,
    per_question,
)
from dew.layout import Forks
from dew.nn.protocols import ForkedCalls

if TYPE_CHECKING:
    from flax import linen as nn

    from dew.decision.head import Head
    from dew.nn.protocols import TokenModel


def check_sharing(layout: SegmentLayout) -> None:
    """Refuse `layout`'s sharing where its rows cannot ask questions over one state: siblings with no
    `shared_state`, a `shared_state` under one, or several questions a row it cannot lay (`forkable`)."""
    if layout.shared_state is None:
        raise ValueError("siblings are of the questions a row over one state asks; give shared_state=")
    if layout.shared_state < 1:
        raise ValueError(f"shared_state is at least 1, got {layout.shared_state}")
    if layout.shared_state > 1 and not forkable(layout):
        raise ValueError("a row of questions over one state writes its state before its question, the "
                         "question's instructions before its options and cue, and sets nothing else its "
                         "tokens read, as parallel options, one block of the whole row, reads and a question "
                         "in context do")


def over_one_state(own: Sequence[Encoded], layout: SegmentLayout) -> list[Encoded]:
    """Each question's `own` row, in order, in the first row over one shared part that takes it (`takes`)
    within `layout`'s `max_len` and `shared_state` questions, or a row of its own, where it shares
    (`SegmentLayout.shares`); with siblings, each question in a row continuing the one before it
    (`merged`). `own` as it stands where it shares none."""
    count = layout.shared_state
    if count is None or not layout.shares:
        return list(own)
    rows: list[list[Encoded]] = []
    for row in own:
        taken = next((held for held in rows if takes(held, row, layout.max_len, count)), None)
        if taken is None:
            rows.append([row])
        else:
            taken.append(row)
    return [merged(held, chained=layout.siblings) for held in rows]


def shared_tokens(row: Encoded) -> int:
    """The leading tokens of `row`, one question's own, that read nothing of its question: those before the
    question, and in a row of blocks (`Encoded.blocks`), whose tokens each read their whole block, those
    before the block the question stands in, its header's own tokens among that block."""
    asked = row.questions[0].span[0]
    return asked if row.blocks is None else bisect.bisect_left(row.blocks, row.blocks[asked])


def takes(held: Sequence[Encoded], row: Encoded, max_len: int, count: int) -> bool:
    """Whether the row of `held`'s questions takes `row`'s: both hold the whole state and write alike before
    their questions (`shared_tokens`), fewer than `count` asked, and room for its part within `max_len`. A
    row writing nothing before its question shares nothing."""
    shared = shared_tokens(held[0])
    if not shared:
        return False
    return (len(held) < count and held[0].state_kept == held[0].state_tokens
            and row.state_kept == row.state_tokens and shared_tokens(row) == shared
            and held[0].tokens[:shared] == row.tokens[:shared]
            and len(row.tokens) + sum(len(each.tokens) - shared for each in held) <= max_len)


def merged(rows: Sequence[Encoded], *, chained: bool = False) -> Encoded:
    """`rows`, each one question's own, as one row: their shared part once (document 1), then each one's own
    part (documents 2...), each token at its own row's position; its cuts its questions', its state's
    once. Each question's document continues the shared part, or where `chained` the question's before it
    (`Encoded.forked_parents`), which it then reads whole (`SegmentLayout.siblings`). Rows in blocks keep
    the shared part's, and each question's own part is a block of its own."""
    shared = shared_tokens(rows[0])
    if not shared:
        # Nothing before the question to share (`takes`): the row alone, one document.
        [row] = rows
        alone = (0,) * len(row.tokens)
        return dataclasses.replace(row, positions=tuple(range(len(row.tokens))),
                                   forked=(1,) * len(row.tokens), forked_parents=alone if chained else None)
    laid = []
    for number, row in enumerate(rows):
        own = len(row.tokens) - shared
        laid.append(dataclasses.replace(
            row, positions=tuple(range(len(row.tokens))), blocks=_moved(row.blocks, shared, number),
            forked=(1,) * shared + (number + 2,) * own,
            forked_parents=(0,) * shared + (number + 1,) * own if chained else None))
    return _over_one_copy(laid, shared)


def shared_part(row: Encoded) -> SharedPart | None:
    """What `row`, over one state, holds that another request's row must hold alike to read one copy of it
    with this one (`joined`); None for a row that shares nothing."""
    if row.forked is None or (row.forked_parents is not None and 1 not in row.forked_parents):
        return None
    shared = row.forked.count(1)
    if shared == len(row.tokens):
        return None
    return SharedPart(row.tokens[:shared], None if row.blocks is None else row.blocks[:shared], row.context)


class SharedPart(NamedTuple):
    """The document a row's questions continue (`shared_part`): its tokens, their blocks where the row lies
    in blocks, and the context its row's tokens read through cross-attention, None where it has none."""

    tokens: tuple[int, ...]
    blocks: tuple[int, ...] | None
    context: tuple[int, ...] | None


def joined(rows: Sequence[Encoded]) -> Encoded:
    """`rows` over one state, of any requests, alike in their shared part (`shared_part`), as one row: that
    part once, then every row's questions' own parts after it, each continuing what it continued in its own
    row, so each question computes there what its own row computes."""
    shared = shared_part(rows[0])
    assert shared is not None, "rows joined over the part they share"
    laid, asked = [], 0
    for row in rows:
        laid.append(dataclasses.replace(row, blocks=_moved(row.blocks, len(shared.tokens), asked),
                                        forked=_moved(row.forked, len(shared.tokens), asked),
                                        # A question continuing the shared part continues it still.
                                        forked_parents=None if row.forked_parents is None else tuple(
                                            parent + asked if parent > 1 else parent
                                            for parent in row.forked_parents)))
        asked += len(row.questions)
    return _over_one_copy(laid, len(shared.tokens))


def continuing(row: Encoded) -> Encoded:
    """`row`'s questions' own parts alone, as a call that already holds its shared part (`shared_part`) reads
    them: each question's document numbered from 1, one that continued the shared part continuing the call's
    cache (`Forks.parents` 0), its tokens at the positions its row lays them at."""
    held = shared_part(row)
    assert held is not None and row.positions is not None and row.forked is not None
    shared = len(held.tokens)
    parents = row.forked_parents or (1,) * len(row.tokens)
    return dataclasses.replace(
        row, tokens=row.tokens[shared:], positions=row.positions[shared:],
        blocks=None if row.blocks is None else row.blocks[shared:],
        forked=tuple(document - 1 for document in row.forked[shared:]),
        forked_parents=tuple(parent - 1 for parent in parents[shared:]),
        questions=tuple(_shifted(laid, -shared) for laid in row.questions))


def _moved(numbers: tuple[int, ...] | None, shared: int, by: int) -> tuple[int, ...] | None:
    """A row's tokens' `numbers` (its documents, its blocks), those past its `shared` tokens moved on `by`."""
    return None if numbers is None else (*numbers[:shared], *(number + by for number in numbers[shared:]))


def _shifted(laid: Laid, by: int) -> Laid:
    """The question `laid`, its places moved `by` tokens along its row."""
    return dataclasses.replace(laid, span=(laid.span[0] + by, laid.span[1] + by),
                               options=tuple((start + by, end + by) for start, end in laid.options),
                               readout=None if laid.readout is None else laid.readout + by)


def _over_one_copy(rows: Sequence[Encoded], shared: int) -> Encoded:
    """`rows`, alike in their first `shared` tokens and in every field of those, as one row, laid as documents
    over a prefix are (`over_prefix`): that part once, from the first, then each row's own tokens, their
    fields as each row holds them, its questions moved past the rows' own tokens before it."""
    pieces = over_prefix(shared, [len(row.tokens) for row in rows])

    def along(name: str) -> tuple[int, ...] | None:
        held = [getattr(row, name) for row in rows]
        return None if held[0] is None else tuple(itertools.chain.from_iterable(
            held[member][begin:end] for member, begin, end, _ in pieces))

    # A row laying no token past the shared part keeps its question, whose places are the part's.
    questions, moved = [], 0
    for row in rows:
        questions += [_shifted(laid, moved) for laid in row.questions]
        moved += len(row.tokens) - shared
    fields = ("tokens", "positions", "blocks", "forked", "forked_parents")
    return dataclasses.replace(rows[0], **{name: along(name) for name in fields}, questions=tuple(questions),
                               instructions_cut=sum(row.instructions_cut for row in rows),
                               options_cut=sum(row.options_cut for row in rows),
                               options_alike=any(row.options_alike for row in rows))


def fork_depth(layout: Layout) -> int:
    """The longest chain of documents `layout`'s rows over one state lay (`Forks.depth`): one, each
    question continuing the shared part; with `SegmentLayout.siblings` a row's questions, each continuing
    the one before it, so reading them whole."""
    if per_question(layout) and layout.siblings and layout.shared_state is not None:
        return layout.shared_state
    return 1


def joint(layout: Layout) -> bool:
    """Whether `layout`'s rows over one state read their documents together, as its siblings do
    (`SegmentLayout.siblings`, `Forks.joint`): one row, its dropout drawn once."""
    return per_question(layout) and layout.siblings and layout.shares


def collated_forks(rows: Sequence[Encoded], documents: np.ndarray, count: int
                   ) -> tuple[jax.Array, jax.Array, int, bool]:
    """A collated batch of `rows` over one state, a window a row (`DecisionInputs.collate`): their tokens'
    `documents`, each document's parent among a row's `count` questions' and its shared part's, its
    shared part document 1 and each question's own part continuing it, or with siblings the question's
    before it (`Encoded.forked_parents`), the depth of their chains, and whether each row's documents are
    read together, as siblings are (`Forks.joint`)."""
    chained = rows[0].forked_parents is not None
    continued = np.arange(count + 1) if chained else np.arange(count + 1) > 0
    parents = np.broadcast_to(continued, (len(rows), count + 1))
    return (jnp.asarray(documents, jnp.int32), jnp.asarray(parents, jnp.int32), count if chained else 1,
            chained)


def asked_over(documents: jax.Array, parents: jax.Array, depth: int) -> jax.Array:
    """How many questions' own rows hold each document of a window `[B, D]`, as float32: a question's own
    row writes the shared part and its own part (with siblings, the questions' before it too), so a
    question's document counts itself and every question continuing it, a shared part the questions
    continuing it, and a document nothing continues, a row of one, once; 0 for a document the window
    holds none of. `documents` `[B, L]` number each token's document from 1 (`DecisionInputs.documents`),
    `parents` `[B, D]` the document each continues, 0 for a shared part, and `depth` bounds a chain of them
    (`fork_depth`). What a term over a row's own tokens weighs a document's tokens by, so rows over one
    state sum what each question's own row gives (`DecisionObjective.input_terms`)."""
    numbers = jnp.arange(1, parents.shape[1] + 1, dtype=documents.dtype)
    held = jnp.any(documents[:, :, None] == numbers, axis=1)
    asks = held & (parents > 0)
    # Each question's document counts for itself and once for each document of its chain
    # (`Forks.ancestors`).
    chains = jnp.where(asks[:, :, None], Forks(parents, depth=depth).ancestors(), 0)
    over = jnp.sum(chains[:, :, :, None] == numbers, axis=(1, 2), dtype=jnp.float32)
    return jnp.maximum(asks + over, held.astype(jnp.float32))


def over_one_state_row(row: Encoded) -> bool:
    """Whether `row` asks several questions over one state (`merged`), each a document of its own
    continuing the shared part, which a head reading across its row's questions would join."""
    return row.forked is not None and len(row.questions) > 1


def forkable(layout: SegmentLayout) -> bool:
    """Whether `layout`'s rows can ask several questions over one state: each writes its state before its
    question and the question's instructions first, and sets nothing else its tokens read, as parallel
    options, reads and a question in its context do. Rows in blocks do where a block ends before the
    question (`SegmentLayout.split`, at its second part or its question): the blocks before it read none of
    it, and each question's own part is a block of its own (`shared_tokens`); a row of one block, whose
    state reads its question, does not."""
    if (layout.parallel or layout.reads is not None or layout.spans_in_context
            or (layout.blocks and layout.split == "whole")):
        return False
    kinds = [type(segment) for segment in layout.written]
    asked = [at for at, kind in enumerate(kinds) if kind in (Instructions, OptionLines, AnswerCue)]
    return (max((at for at, kind in enumerate(kinds) if kind is State), default=-1) < min(asked)
            and kinds.index(Instructions) == min(asked))


def shared_for(layout: SegmentLayout, backbone: nn.Module | TokenModel, head: Head, *,
               train: bool = False, independent_walks: bool = False) -> SegmentLayout:
    """`layout` as `head` reads rows over `backbone`: its questions over one state where the backbone
    computes each question's documents as its own row does at no more work than the rows apart
    (`ForkedCalls.prefix_sharing_refusal`, in a training step where `train`, no dropout drawing) and the
    head reads each question apart from the others
    (`Head.reads_apart`, one question a row not asked), as many as a row holds where the layout states
    none (`SegmentLayout.shared_state`); a row a question otherwise. Siblings are no sharing to derive
    but what a row's questions read (`SegmentLayout.siblings`): kept where the backbone runs forks, as it
    reads one row over one state in training too (its dropout drawn once, as the row's streams drew it),
    and the head reads a row's questions apart; refused otherwise, by the backbone's reason. A count the
    layout states past one that the model cannot read so is refused with the reason (`_sharing_refusal`),
    as a refinement's (each row its own walk) is: only an unstated count is derived (row 19674: a stated
    count became one a row under a head reading one question a row). Rows in blocks that state no sharing
    train a question a row, the rows their runs' data plans hold, until a run states one
    (`--rows.shared-state`)."""
    if independent_walks:
        if layout.shares or (layout.siblings and layout.shared_state is not None and layout.shared_state > 1):
            raise ValueError(f"refinement walks each row's question over its own state, where the layout "
                             f"states {layout.shared_state} questions over one; state one, or none")
        return layout
    refusal = _sharing_refusal(backbone, head, train, siblings=layout.siblings and layout.shares)
    if layout.siblings and layout.shares:
        if refusal is not None:
            raise ValueError(f"siblings read the questions before them in their row through its documents' "
                             f"forks, which this model cannot: {refusal}")
        return layout
    if refusal is not None:
        if layout.shares:
            raise ValueError(f"the layout states {layout.shared_state} questions over one state, which this "
                             f"model cannot read so: {refusal}; state one, or none for the model's own")
        return layout
    if layout.shared_state is None and forkable(layout) and not (train and layout.blocks):
        return dataclasses.replace(layout, shared_state=layout.max_len)
    return layout


def _sharing_refusal(backbone: nn.Module | TokenModel, head: Head, train: bool, *, siblings: bool
                     ) -> str | None:
    """Why `head` over `backbone` cannot read a row's questions over one state as each question's own row
    (`shared_for`), None where it can: the head reading across a row's questions or one a row, the backbone
    running no forks, or its own reason (`ForkedCalls.fork_refusal` for `siblings`, which read the
    questions before them through their forks; `prefix_sharing_refusal` otherwise, a training step's
    where `train`)."""
    if not head.reads_apart or head.one_question:
        return "its head reads across a row's questions, or one question a row"
    if not isinstance(backbone, ForkedCalls):
        return f"a {type(backbone).__name__} runs no forks (ForkedCalls)"
    return backbone.fork_refusal() if siblings else backbone.prefix_sharing_refusal(train)
