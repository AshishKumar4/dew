"""The packed joint row (`dew.decision.layout.SegmentLayout.packed`): every question of a request in one row,
each written by the row's own question segments after the parts its questions share and read under labels at
its own cue; the parts it holds, and its checks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import get_args

from dew.decision.layout import (
    AnswerCue,
    Instructions,
    Media,
    OptionLines,
    RequestSummary,
    RowSegment,
    SegmentLayout,
    Special,
    State,
    Text,
)

type PackedSegment = Text | Special | Media | State | Instructions | OptionLines | AnswerCue | RequestSummary
"""A part of a packed joint row's text (`SegmentLayout.packed`): the parts its questions share, and each
question's run of its question segments."""

PACKED_KINDS: tuple[type, ...] = get_args(PackedSegment.__value__)
"""The parts a packed joint row renders (`PackedSegment`), which its layout refuses any other of."""

PACKED_FIELDS = frozenset({"labels", "blocks", "split", "unit", "option_text"})
"""The question-row fields a packed joint row reads (`SegmentLayout.packed`): its labels, its blocks and
where they split, how its text is encoded and how a choice's option is written."""


def question_run(segments: Sequence[RowSegment]) -> tuple[int, int]:
    """Where a packed joint row's run of question segments (`Instructions`, `OptionLines`, `AnswerCue`)
    starts and ends among its `segments`, the last inclusive."""
    run = [at for at, segment in enumerate(segments)
           if isinstance(segment, Instructions | OptionLines | AnswerCue)]
    return run[0], run[-1]


def checked(layout: SegmentLayout) -> None:
    """The packed joint row's own checks (`SegmentLayout.packed`): its parts, each question's run of its
    question segments, and its options read under labels at each question's cue. Its turn is framed where
    it states a framing, and written as its text where it states none."""
    segments = tuple(layout.segments or ())
    others = sorted({type(segment).__name__ for segment in segments
                     if not isinstance(segment, PACKED_KINDS)})
    if others:
        raise ValueError(f"a packed joint row writes each question by its own segments after the parts "
                         f"its questions share, so it has no place for {others}; its parts are "
                         f"{[kind.__name__ for kind in PACKED_KINDS]}")
    kinds = [type(segment) for segment in segments]
    if kinds.count(Instructions) != 1 or kinds.count(OptionLines) != 1 or kinds.count(AnswerCue) != 1:
        raise ValueError("a packed joint row's segments write each question's instructions, its options "
                         f"and its cue once, not {[kind.__name__ for kind in kinds]}")
    first, last = question_run(segments)
    if any(not isinstance(segment, Text | Instructions | OptionLines | AnswerCue)
           for segment in segments[first:last + 1]):
        raise ValueError("a packed joint row writes each question as one run of its question segments "
                         "and text between them; its state, images and summary stand before or after it")
    if kinds.count(Media) > 1:
        raise ValueError("a packed joint row holds the request's images once at most")
    if any(isinstance(segment, Instructions) and segment.stream != "row" for segment in segments):
        raise ValueError("a packed joint row reads its questions in the row, each at its own cue")
    lines = next(segment for segment in segments if isinstance(segment, OptionLines))
    if layout.labels is None or lines.marker != "none":
        raise ValueError("a packed joint row reads each question's options under labels (labels=), at "
                         "its own cue, never at markers")
    if not isinstance(segments[last], AnswerCue):
        raise ValueError("a packed joint row reads each question at its cue, after its instructions and "
                         "its options, so the cue ends each question's run")
    if layout.split is not None and not layout.blocks:
        raise ValueError(f"split={layout.split!r} says where a row in blocks splits; this layout's rows "
                         "are read in order")
    if layout.split not in (None, "each", "whole"):
        raise ValueError("a packed joint row splits at each question (split='each') or nowhere "
                         f"('whole'), not {layout.split!r}")
    if layout.reads is not None:
        raise ValueError("a packed joint row's tokens read in order, or in its blocks")
