"""Decision training and held-only windows, through their respective public data entry points."""

from __future__ import annotations

import contextlib
import itertools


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
