"""What the algebra did, recorded as it is done: each region's rewrite (`engine.AlgebraReport`: a window's, a
derivation's, a scan's token or chunk programs'), each program's whole pass in seconds (`program._passed`),
each stored derivation's lookup by its outcome (`dew.algebra.stored`), each exact extraction's solve by
its verdict's (`dew.algebra.extract`, `verdicts`, which a session's receipt reads) and each marked
span that falls short of being shared (`dew.nn.derivatives`, `spans`). The kernel report
reads them beside the kernels' misses (`dew.algebra.records.rewrites`, `passes`, `stored`) and
holds them apart in its scopes (`scope`, `recording`, `proposing`): recorded here, where the derivations' code
reads none of the report's, so a change to the kernels' report keys no derivation afresh
(`dew.algebra.stored.key`)."""

from __future__ import annotations

import collections
import contextlib
import contextvars
import dataclasses
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from typing import TYPE_CHECKING, Literal, NamedTuple, get_args

from jax._src import source_info_util

from dew import _cache

if TYPE_CHECKING:
    from dew.algebra.engine import AlgebraReport

RECORDS_HELD = 4096
"""The rewrites and pass timings a registry keeps (`Records`), the latest, as the kernel report keeps its
misses; a reader of one search's own takes them in a `recording` scope."""

StoredOutcome = Literal["hit", "miss", "unstorable"]
"""A stored derivation's lookup (`dew.algebra.stored`): read from the store, derived afresh and written,
derived afresh past an entry that failed to read, or derived afresh and not written (a program or a value
its key or codec does not state)."""

SpanOutcome = Literal["unkeyed", "unheld", "identified", "undeclared"]
"""A marked span that falls short of being shared (`dew.nn.derivatives`): traced at each call, no statement
holding its function (`_span_key`) or its program one no later call may take (`_holdable`); a
protected statement keyed by its identity alone, so no equal one shares its span (`Statement.key`); or a
protected span's statics no statement holds, its declaration left out (`_called`). Each keeps its result
right and loses work, so each is counted where the records are read."""

VerdictOutcome = Literal["held", "solved", "refused", "unkeyable", "write_failed"]
"""An exact extraction's integer program at its solve (`dew.algebra.extract`): its verdict read from the
store, no solve made; solved, none held; solved again past a verdict the store held but refused (torn
frame, wrong layout or width, or failed primal/DAG replay); solved with no verdict keyed; or solved
validly while persisting the verdict into the writable store failed."""


@dataclasses.dataclass
class Records:
    """A registry's records (the process's, a `scope`'s): its rewrites and pass timings, the latest
    `RECORDS_HELD` of each, and its stored derivations' lookups by outcome."""

    rewritten: collections.deque[AlgebraReport] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=RECORDS_HELD))
    passes: collections.deque[float] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=RECORDS_HELD))
    stored: collections.Counter[StoredOutcome] = dataclasses.field(default_factory=collections.Counter)
    verdicts: collections.Counter[VerdictOutcome] = dataclasses.field(default_factory=collections.Counter)
    spans: collections.Counter[SpanOutcome] = dataclasses.field(default_factory=collections.Counter)


@dataclasses.dataclass
class Recorded:
    """The rewrites, pass timings and stored lookups made within a `recording` scope, every one: one search's
    own, which its plan reports."""

    rewritten: list[AlgebraReport] = dataclasses.field(default_factory=list)
    passes: list[float] = dataclasses.field(default_factory=list)
    stored: collections.Counter[StoredOutcome] = dataclasses.field(default_factory=collections.Counter)
    verdicts: collections.Counter[VerdictOutcome] = dataclasses.field(default_factory=collections.Counter)
    spans: collections.Counter[SpanOutcome] = dataclasses.field(default_factory=collections.Counter)


_PROCESS = Records()
"""The process's records, every thread's."""
_TOTAL = Records()
"""Every stored lookup and verdict the process made, a `scope`'s among them (`stored(process=True)`): what a
process's cold or warm work is graded by, whichever scope recorded it."""
_SCOPE: contextvars.ContextVar[Records | None] = _cache.untraced(
    contextvars.ContextVar("algebra_records", default=None))
"""A `scope`'s own records (a `refusals` scope's, a proposal's), in its context alone."""
_RECORDING: contextvars.ContextVar[tuple[Recorded, ...]] = _cache.untraced(
    contextvars.ContextVar("algebra_recording", default=()))
"""The `recording` scopes open in this context, innermost last."""
_STORED_RECORDING: contextvars.ContextVar[tuple[Recorded, ...]] = _cache.untraced(
    contextvars.ContextVar("algebra_stored_recording", default=()))
"""The `recording` scopes a stored derivation's outcome reaches (`record_stored`): `_RECORDING`'s, but for a
proposal's (`proposing`), whose stored outcomes, the store's work done whether or not the replacement is
kept, are the scopes' it was proposed in."""
_GUARD = threading.RLock()
"""Serializes the records' reads and updates between threads."""


def _current() -> Records:
    return _SCOPE.get() or _PROCESS


def _add(*, rewritten: Iterable[AlgebraReport] = (), passes: Iterable[float] = ()) -> None:
    """Rewrites and pass timings added to this context's records and to every `recording` open in it."""
    rewritten, passes = tuple(rewritten), tuple(passes)
    with _GUARD:
        for held in (_current(), *_RECORDING.get()):
            held.rewritten.extend(rewritten)
            held.passes.extend(passes)


def record_rewrite(made: AlgebraReport) -> None:
    """Record one region's rewrite as each program traces (a window's, a derivation's)."""
    _add(rewritten=(made,))


def record_pass(seconds: float) -> None:
    """Record one program's whole algebra pass, its seconds (`dew.algebra.program._passed`)."""
    _add(passes=(seconds,))


def record_stored(outcome: StoredOutcome) -> None:
    """Record one stored derivation's lookup by its `outcome`: the store's reading or writing, done whether or
    not a replacement it was made for is kept, recorded as the kept program's at once (`proposing`)."""
    _count(outcome, StoredOutcome, lambda held: held.stored)


def record_verdict(outcome: VerdictOutcome) -> None:
    """Record one exact extraction's solve by its `outcome` (`VerdictOutcome`), the store's work done whether
    or not a replacement it was made for is kept, as `record_stored` records a derivation's."""
    _count(outcome, VerdictOutcome, lambda held: held.verdicts)


def record_span(outcome: SpanOutcome) -> None:
    """Record one marked span that falls short of being shared by its `outcome` (`SpanOutcome`), as
    `record_stored` records a derivation's lookup."""
    _count(outcome, SpanOutcome, lambda held: held.spans)


def _count(outcome: str, outcomes, counter: Callable[[Records | Recorded], collections.Counter]) -> None:
    """One `outcome` (one of the `outcomes` literal's) counted in this context's records and every `recording`
    a stored outcome reaches (`_STORED_RECORDING`), in the `counter` each holds."""
    if outcome not in get_args(outcomes):
        raise ValueError(f"no outcome {outcome!r} among {get_args(outcomes)}")
    with _GUARD:
        for held in (_current(), _TOTAL, *_STORED_RECORDING.get()):
            counter(held)[outcome] += 1


def rewrites() -> tuple[AlgebraReport, ...]:
    """The regions rewritten as this process's programs traced (`record_rewrite`), the latest `RECORDS_HELD`:
    a `scope`'s own within it."""
    with _GUARD:
        return tuple(_current().rewritten)


def passes() -> tuple[float, ...]:
    """Each program's whole algebra pass, in seconds (`record_pass`), the latest `RECORDS_HELD`: a `scope`'s
    own within it."""
    with _GUARD:
        return tuple(_current().passes)


def stored(*, process: bool = False) -> Mapping[StoredOutcome, int]:
    """Each stored derivation's lookup by its outcome (`record_stored`): a `scope`'s own within it; with
    `process`, every lookup the process made, each scope's too."""
    with _GUARD:
        return dict((_TOTAL if process else _current()).stored)


def verdicts(*, process: bool = False) -> Mapping[VerdictOutcome, int]:
    """Each exact extraction's solve by its outcome (`record_verdict`): a `scope`'s own within it; with
    `process`, every solve the process made, each scope's too."""
    with _GUARD:
        return dict((_TOTAL if process else _current()).verdicts)


def spans(*, process: bool = False) -> Mapping[SpanOutcome, int]:
    """Each marked span that fell short of being shared, by its outcome (`record_span`): a `scope`'s own
    within it; with `process`, every one the process made, each scope's too."""
    with _GUARD:
        return dict((_TOTAL if process else _current()).spans)


@contextlib.contextmanager
def recording[Into: Recorded](recorded: Into) -> Iterator[Into]:
    """Within the block, every rewrite, pass timing and stored lookup this context records, in `recorded` (a
    `Recorded`, the kernel report's with its misses beside them) as well as its records': a search's own,
    whatever the records hold besides. A proposal's rewrites and passes are recorded once it is kept
    (`commit`)."""
    token = _RECORDING.set((*_RECORDING.get(), recorded))
    stored_token = _STORED_RECORDING.set((*_STORED_RECORDING.get(), recorded))
    try:
        yield recorded
    finally:
        _STORED_RECORDING.reset(stored_token)
        _RECORDING.reset(token)


@contextlib.contextmanager
def scope() -> Iterator[None]:
    """Within the block, this context records apart from the process (a test's scope, the kernel report's
    `refusals`): its records start empty and go with it."""
    token = _SCOPE.set(Records())
    try:
        yield
    finally:
        _SCOPE.reset(token)


@contextlib.contextmanager
def proposing[Into: Recorded](proposal: Into) -> Iterator[Into]:
    """Within the block, a replacement's proposal (the kernel report's `_proposing`): its rewrites and passes
    `proposal`'s alone until it is kept (`commit`), none reaching the records or a `recording` before; its
    stored lookups and verdicts, the store's work done either way, counted in the records' count and every
    `recording` open at once."""
    held_by = _current()
    token = _SCOPE.set(Records(stored=held_by.stored, verdicts=held_by.verdicts, spans=held_by.spans))
    held = _RECORDING.set((proposal,))
    try:
        yield proposal
    finally:
        _RECORDING.reset(held)
        _SCOPE.reset(token)


def commit(proposal: Recorded) -> None:
    """A kept proposal's rewrites and passes (`proposing`'s) recorded as the kept program's."""
    _add(rewritten=proposal.rewritten, passes=proposal.passes)


class SourceLineage(NamedTuple):
    """A source information the pass made of an equation's (`derived_source`): `made` itself, held so its
    identity keys it, the `parent` it was made of, and the call it was made at (`via`: a span's call its
    body's equation was inlined at, one occurrence of a body every occurrence of which holds the same
    equation), None where `parent` is that occurrence's own."""

    made: source_info_util.SourceInfo
    parent: source_info_util.SourceInfo
    via: source_info_util.SourceInfo | None


type DerivedSources = dict[int, SourceLineage]
"""Source information the pass derived (`derived_source`), by the made object's identity."""

_DERIVED_SOURCES: contextvars.ContextVar[DerivedSources | None] = _cache.untraced(
    contextvars.ContextVar("derived_sources", default=None))
"""Within `sources_derived`, each source information the pass made of an equation's (`derived_source`): a
record no trace reads to make its program (`_cache.untraced`), so a lowering within it keys and ships as one
outside it."""


def derived_source(made: source_info_util.SourceInfo, parent: source_info_util.SourceInfo, *,
                   via: source_info_util.SourceInfo | None = None) -> source_info_util.SourceInfo:
    """`made`, the source information the pass gives an equation it makes of the one `parent` states (a
    launch's meaning opened in its scope, `fusion._opened`; a declined region renamed,
    `region_names.declined`; a span's body inlined at its call `via`, `program._opened`): `parent`'s name
    stack its prefix, its traceback `parent`'s or the made equation's own. Noted where a body's rewrite
    collects them (`sources_derived`), so its twin's (`program._Stamps`) states it of the twin's own
    equation at the twin's own occurrence, whichever scope another equation or occurrence of the body
    shares."""
    if (held := _DERIVED_SOURCES.get()) is not None:
        held[id(made)] = SourceLineage(made, parent, via)
    return made


@contextlib.contextmanager
def sources_derived() -> Iterator[DerivedSources]:
    """Within the block, each source information the pass derives (`derived_source`), and each a body taken
    within it derived (`noted_sources`)."""
    held: DerivedSources = {}
    token = _DERIVED_SOURCES.set(held)
    try:
        yield held
    finally:
        _DERIVED_SOURCES.reset(token)


def noted_sources(derived: DerivedSources) -> None:
    """`derived`, a rewritten body's derived source information (`sources_derived`), noted where an enclosing
    body's rewrite collects them: a body taken within it, held or made, is among its equations."""
    if derived and (held := _DERIVED_SOURCES.get()) is not None:
        held.update(derived)
