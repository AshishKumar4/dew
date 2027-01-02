"""The batch a decision model reads (`DecisionInputs`): a window's laid-out rows (`dew.decision.layout`'s
`Encoded`) as the arrays its backbone, head and loss take, packed windows of whole rows or of one each,
with each question's place in them, its option slots compacted where a caller fixes their count
(`compacted`), and the coordinates its tokens stand at (`dew.layout.Coordinates`).
A layout says how a row is written; this module says what a batch of them is."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np
from flax import struct

from dew.decision.layout import Encoded
from dew.layout import Coordinates, Forks, coordinates


def question_owners(segments, spans, questions, spans_in_context: bool, xp=np, rows=None):
    """The `[B, Q]` row each question of packed windows belongs to, 0 for a padding slot: the row the
    packer placed it in (`rows`, `PackedRows`' `question_rows`), or where none is given the row its
    span starts in, and where the spans are the context's (`DecisionInputs.spans_in_context`) the
    window's one row (`dew.decision.task.one_a_window`). `xp` is the array namespace, NumPy for host geometry
    and `jax.numpy` in a trace, so the model's question grouping and the counted FLOPs read one owner."""
    if rows is not None:
        return xp.where(questions, xp.asarray(rows), 0).astype(segments.dtype)
    if spans_in_context:
        return xp.asarray(questions).astype(segments.dtype)
    starts = xp.asarray(spans)[..., 0]
    return xp.where(questions, xp.take_along_axis(segments, starts, axis=1), 0)


@struct.dataclass
class DecisionInputs:
    """A batch of laid-out rows: packed windows of whole rows, or of one row each.

    - `tokens` `[B, L]` ids, `segments` `[B, L]` each token's row in its
      window, numbered from 1 in window order and 0 on the padding after the
      last (`Pack`);
    - `positions` `[B, L]` each token's place in its row (None: counted from
      0 along it), and in the parallel layout `slots` `[B, L]` each token's
      option slot, 0 for the tokens every option shares;
    - `kinds` `[B, Q]` each question's type (`KINDS`), `questions` `[B, Q]` the
      real questions, in their rows' window order, `spans` `[B, Q, 2]` their
      instructions' (start, end) in the window;
    - `option_spans` `[B, Q, K, 2]` each option slot's (start, end), `options`
      `[B, Q, K]` the real slots;
    - `option_slots` `[B, P]` each window's real options as flat indices
      `q * K + k` into its `[Q, K]` grid, in that order (`compacted`), and
      `slotted` `[B, P]` which of them are real, or None for the grid itself;
    - `context` `[B, C]` each window's rows' context tokens end to end, which a
      backbone's cross-attention reads, `context_lengths` `[B]` how many are
      real, the padding after them, and `context_segments` `[B, C]` each one's
      row in the window as `segments` numbers it (0 for padding), which its
      row's tokens alone read; or None for rows that carry none;
    - `question_rows` `[B, Q]` each question's row in its window as the packer
      placed it, numbered as `segments` numbers its tokens (0 for a padding
      slot), or None where a question's row is the one its span starts in.

    A row of one question with one marker per option, Laya's, has spans one
    token long. A head that reads `option_slots` computes the real options
    alone, P rather than Q x K of them: a window holds a few of its grid's.
    `max_segments` bounds the rows a window holds (`Layout.bounds`).
    """

    tokens: jnp.ndarray
    segments: jnp.ndarray
    kinds: jnp.ndarray
    questions: jnp.ndarray
    spans: jnp.ndarray
    option_spans: jnp.ndarray
    options: jnp.ndarray
    positions: jnp.ndarray | None = None
    slots: jnp.ndarray | None = None
    option_slots: jnp.ndarray | None = None
    slotted: jnp.ndarray | None = None
    context: jnp.ndarray | None = None
    context_lengths: jnp.ndarray | None = None
    context_segments: jnp.ndarray | None = None
    question_rows: jnp.ndarray | None = None
    readout: jnp.ndarray | None = None
    """`[B, Q]` where a readout of labels reads each question's answer (`Laid.readout`), or None; the
    labels' ids are the readout head's own (`LabelReadout.label_ids`)."""
    blocks: jnp.ndarray | None = None
    """`[B, L]` each token's block in its row (`Encoded.blocks`), -1 on the padding, or None for rows
    read in order."""
    streams: jnp.ndarray | None = None
    """`[B, L]` each token's stream in its row (`Encoded.streams`), -1 on the padding, or None for rows
    read in order."""
    documents: jnp.ndarray | None = None
    """`[B, L]` each token's document in its window where its rows ask questions over one state
    (`Encoded.forked`): each row's shared part a document and each question's own part one continuing it,
    numbered from 1 in the window's order, 0 on the padding; None for rows of one document each."""
    parents: jnp.ndarray | None = None
    """`[B, D]` the document each of `documents`' continues, 0 for a shared part (`dew.layout.Forks`)."""
    reads: tuple[tuple[int, ...], ...] | None = struct.field(pytree_node=False, default=None)
    """What each stream's tokens read, as the layout lowers its `Reads` (`Reads.lowered`), where the rows
    stand in `streams`."""
    fragments: int = struct.field(pytree_node=False, default=1)
    """The most runs of one stream a row lays (`fragment_count`), which its tokens' key runs number."""
    max_segments: int = struct.field(pytree_node=False, default=1)
    spans_in_context: bool = struct.field(pytree_node=False, default=False)
    """Whether the questions' spans are positions in `context`, which holds the schema
    (`Schema.stream`), rather than in `tokens`."""
    whole_blocks: bool = struct.field(pytree_node=False, default=False)
    """Whether each row's one block is the whole row (`SegmentLayout.split` 'whole'), which a backbone
    reads as non-causal attention by rows (`AttentionMetadata.whole_blocks`)."""
    fork_depth: int = struct.field(pytree_node=False, default=1)
    """The longest chain of `documents` (`Forks.depth`)."""
    joint_forks: bool = struct.field(pytree_node=False, default=False)
    """Whether each row's `documents` are read together, as its siblings are (`Forks.joint`)."""

    @property
    def valid(self) -> jnp.ndarray:
        """Return the `[B, L]` real tokens."""
        return self.segments != 0

    def coordinates(self) -> Coordinates:
        """The tokens' `Coordinates`: each row a document, real tokens first, at
        most `max_segments` a window. The padding after them runs as one more
        sequence, which a sequence kernel adds to the documents itself
        (`dew.nn.attention.flash_attention`). Rows asking questions over one
        state lay out their `documents` instead, each question's continuing its
        row's shared part (`Coordinates.forks`)."""
        if self.documents is None:
            return coordinates(segments=self.segments, positions=self.positions,
                               max_segments=self.max_segments, right_padded=True)
        assert self.parents is not None, "a window's documents come with the documents they continue"
        laid = coordinates(segments=self.documents, positions=self.positions,
                           max_segments=self.parents.shape[1], right_padded=True)
        held = self.max_segments * self.fork_depth  # a shared part, or with siblings a chain, a row
        return dataclasses.replace(laid, forks=Forks(self.parents, self.fork_depth, self.joint_forks, held))

    @property
    def question_segments(self) -> jnp.ndarray:
        """Return the `[B, Q]` row each question belongs to, 0 for a padding slot (`question_owners`)."""
        return question_owners(self.segments, self.spans, self.questions, self.spans_in_context, jnp,
                               self.question_rows)

    @property
    def markers(self) -> jnp.ndarray:
        """Return the `[B, Q, K]` first token of each option slot, where a marker layout scores it."""
        return self.option_spans[..., 0]


def labelled_rows(rows: Sequence[Encoded]) -> bool:
    """Whether `rows`' options stand under labels (`Labels`), read at an answer cue; one batch reads
    its rows' options one way."""
    labelled = {laid.readout is not None for row in rows for laid in row.questions}
    if len(labelled) > 1:
        raise ValueError("one batch reads its rows' options one way, under labels or at their markers")
    return bool(labelled) and labelled.pop()


OPTION_TILE = 128
"""What a batch's option slots round up to when its caller fixes none (`dew.decision.task.one_a_window`)."""


def compacted(options: np.ndarray, slots: int) -> tuple[np.ndarray, np.ndarray]:
    """A row's real options, `options` `[Q, K]`, as `slots` flat indices into
    its grid in row order, padded with 0, and which of them are real.

    Raises ValueError for a row of more real options than `slots`: its shape
    is the caller's to keep, and widening it would compile the step again.
    """
    real = np.flatnonzero(np.asarray(options, bool).reshape(-1)).astype(np.int32)
    if len(real) > slots:
        raise ValueError(f"a row of {len(real)} options outgrows its {slots} option slots; "
                         "raise option_slots to the most options a row holds")
    indices = np.zeros(slots, np.int32)
    indices[:len(real)] = real
    return indices, np.arange(slots) < len(real)
