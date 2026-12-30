"""Each marked span that falls short of being shared (`dew.nn.derivatives`, `spans`), recorded as it is
traced. The kernel report reads them beside the kernels' misses and holds them apart in its scopes (`scope`,
`recording`)."""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import threading
from collections.abc import Iterator, Mapping
from typing import Literal, get_args

from dew import _cache
from dew._records import scoped

SpanOutcome = Literal["unkeyed", "unheld", "identified", "undeclared"]
"""A marked span that falls short of being shared (`dew.nn.derivatives`): traced at each call, no statement
holding its function (`_span_key`) or its program one no later call may take (`_holdable`); a
protected statement keyed by its identity alone, so no equal one shares its span (`Statement.key`); or a
protected span's statics no statement holds, its declaration left out (`_called`). Each keeps its result
right and loses work, so each is counted where the records are read."""


@dataclasses.dataclass
class Recorded:
    """Spans' counts by outcome: a registry's (the process's, a `scope`'s) or a `recording` scope's, every one
    within it: one search's own, which its plan reports."""

    spans: collections.Counter[SpanOutcome] = dataclasses.field(default_factory=collections.Counter)


_PROCESS = Recorded()
"""The process's records, every thread's."""
_TOTAL = Recorded()
"""Every span the process counted, a `scope`'s among them (`spans(process=True)`): what a process's cold or
warm work is graded by, whichever scope recorded it."""
_SCOPE: contextvars.ContextVar[Recorded | None] = _cache.untraced(
    contextvars.ContextVar("algebra_records", default=None))
"""A `scope`'s own records (a `refusals` scope's), in its context alone."""
_RECORDING: contextvars.ContextVar[tuple[Recorded, ...]] = _cache.untraced(
    contextvars.ContextVar("algebra_recording", default=()))
"""The `recording` scopes open in this context, innermost last."""
_GUARD = threading.RLock()
"""Serializes the records' reads and updates between threads."""


def _current() -> Recorded:
    return _SCOPE.get() or _PROCESS


def record_span(outcome: SpanOutcome) -> None:
    """Record one marked span that falls short of being shared by its `outcome` (`SpanOutcome`), in this
    context's records, the process's total and every `recording` open in it."""
    if outcome not in get_args(SpanOutcome):
        raise ValueError(f"no outcome {outcome!r} among {get_args(SpanOutcome)}")
    with _GUARD:
        for held in (_current(), _TOTAL, *_RECORDING.get()):
            held.spans[outcome] += 1


def spans(*, process: bool = False) -> Mapping[SpanOutcome, int]:
    """Each marked span that fell short of being shared, by its outcome (`record_span`): a `scope`'s own
    within it; with `process`, every one the process made, each scope's too."""
    with _GUARD:
        return dict((_TOTAL if process else _current()).spans)


@contextlib.contextmanager
def recording[Into: Recorded](recorded: Into) -> Iterator[Into]:
    """Within the block, every span this context records, in `recorded` (a `Recorded`, the kernel report's
    with its misses beside them) as well as its records': a search's own, whatever the records hold
    besides."""
    with scoped(_RECORDING, (*_RECORDING.get(), recorded)):
        yield recorded


def scope() -> contextlib.AbstractContextManager[None]:
    """Within the block, this context records apart from the process (a test's scope, the kernel report's
    `refusals`): its records start empty and go with it."""
    return scoped(_SCOPE, Recorded())
