"""Decision training and held-only windows, through their respective public data entry points, and layouts no
longer than their rows."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
import math
from collections.abc import Sequence

from dew.decision import Choice, Example
from dew.decision.layout import Framing, SegmentLayout

INTENT = Choice("Which team?", {"billing": "payments", "technical": "outages", "sales": "pricing"})
TICKETS = [Example(state, {"team": INTENT}, {"team": label})
           for state, label in (("charged twice", "billing"), ("site is down", "technical"),
                                ("how much is pro", "sales"), ("refund please", "billing"),
                                ("error 500", "technical"), ("upgrade cost", "sales"),
                                ("double charge", "billing"), ("cannot log in", "technical"))]
"""Eight support tickets, each a state and the team its intent question (`INTENT`) routes it to."""


def brief_joint_row(**fields) -> SegmentLayout:
    """A joint row framed in two words: its window computes its state and schema, not the prompt of 150
    characters its release frames every row in."""
    return SegmentLayout.joint_row(**{"framing": Framing("Decide.", "DECISIONS:"), **fields})


def room(lengths: Sequence[int], rows: int = 1) -> int:
    """The fewest tokens, of 32, that hold any `rows` of `lengths` in turn."""
    return 32 * math.ceil(max(sum(lengths[at:at + rows]) for at in range(len(lengths) - rows + 1)) / 32)


def fitted(layout: SegmentLayout, tokenizer, specials, examples: Sequence[Example], rows: int = 1
           ) -> SegmentLayout:
    """`layout` with a window no longer than any `rows` of `examples` in turn need: every token a window pads
    is computed too."""
    return dataclasses.replace(layout, max_len=room([
        sum(len(row.tokens) for row in layout.rows(tokenizer, specials, each.state, each.questions))
        for each in examples], rows))


def _chain(examples, batch, tokens):
    from dew.data import Memory
    from dew.decision import decisions

    parsed = Memory([{"example": example} for example in examples]).pipe(decisions)
    return parsed.batch(tokens=tokens) if tokens is not None else parsed.batch(batch)


def decision_rows(examples, batch: int | None, validation=None, *, objective=None, tokens: int | None = None,
                  seed: int = 0):
    from dew.data.compile import compile

    held = None if validation is None else _chain(validation, batch, tokens)
    return compile(_chain(examples, batch, tokens), validation=held, read="memory", objective=objective,
                   seed=seed)


def decision_windows(objective, examples, *, batch=None, tokens=None, count=None):
    """A finite held pass, without building an unused training reader or its shuffled examples."""
    from dew.data.compile import validation
    from dew.data.dataset import DataPartition, Loading

    read = validation(_chain(examples, batch, tokens), batch=1, objective=objective.data(),
                      read="memory", loading=Loading(workers=0))
    with contextlib.closing(read(DataPartition())) as stream:
        return list(itertools.islice(stream, count))
