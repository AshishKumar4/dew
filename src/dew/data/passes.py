"""A stream a repeat reads pass after pass (`dew.data.lowering._repeated`), each pass going on counting its
corpus and reading the indexed rows under it as its own pass of them (`IndexedStream`), a pass that yields
no row refused where that is certain to repeat."""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Sequence, Set
from typing import NamedTuple

import grain.experimental as gx
import grain.python as pygrain

from dew._records import integer
from dew.data.analysis import _drops, _identity, _volatile
from dew.data.handoff import _Barren
from dew.data.mixing import CUT, PASS, Streak, passed, rewound, sliced
from dew.data.ordering import PassRows
from dew.data.pipeline import (
    Artifact,
    Batched,
    Configured,
    Filter,
    Limit,
    Map,
    MapWithIndex,
    Native,
    Pack,
    Pipeline,
    Prefetch,
    RandomMap,
    Shuffle,
    Slice,
    Stage,
    Windows,
    Workers,
    children,
)

_log = logging.getLogger("dew.data.lowering")


def varies(stage: Stage) -> bool:
    return (isinstance(stage, (RandomMap, Native)) or (isinstance(stage, Configured) and stage.random)
            or _volatile(stage))


class Moves(NamedTuple):
    """What the rows a chain reads in place of a store (the chains it mixes, reads in phases or joins) do on
    a later pass of a stream's repeat over them (`joined_moves`): the steps that make
    other rows each pass (`varying`), the shuffles that order indexed rows by their pass (`ordering`), which a
    cut or a grouping past them turns into other rows, and whether a pass of them may be empty where
    another is not (`empties`, `emptied`)."""

    varying: tuple[str, ...] = ()
    ordering: tuple[str, ...] = ()
    empties: bool = False


STORED = Moves()
"""The moves of the rows a chain reads from a store, none: nothing it reads moves past its own steps."""


def moving(stages: Sequence[Stage], *, advancing: bool, reordered: Set[int] = frozenset(),
           joined: Moves = STORED) -> tuple[str, ...]:
    """The steps of `stages`, those a stream's repeat reads each pass through, that may make another row on a
    later pass: a step that varies, and where each pass reads its own pass of the indexed rows (`advancing`),
    a shuffle a cut or a grouping follows that orders those rows (`grouped`), which keeps or groups other
    rows each pass: one lowered over the indexed rows (`reordered`, by its place in `stages`), whose order
    reads their pass. A shuffle of the
    stream (a window of it, `dew.data.ordering.WindowShuffle`) draws each pass as it drew the first, so a cut
    past it keeps the same rows. The chains `stages` read in place of a store count as steps before them
    (`joined`): those that vary, and the shuffles that order their indexed rows, which a cut in `stages`
    turns into other rows (row 21532)."""
    named: list[str] = list(joined.varying)
    shuffles: list[str] = list(joined.ordering) if advancing else []
    for at, stage in enumerate(stages):
        if varies(stage):
            named.append(_identity(stage).name)
        elif advancing and isinstance(stage, Shuffle) and at in reordered:
            shuffles.append(_identity(stage).name)
        elif isinstance(stage, (Slice, Limit)) or grouped(stage):
            named.extend(shuffles)
    return tuple(dict.fromkeys(named))


def grouped(stage: Stage) -> bool:
    """Whether `stage` makes each of its rows of several it reads in their order: a pack's or windows' first
    fit, a batched step's consecutive records, a native step, whose rows the order it reads its own in
    decides (row 21596's review: a pack past a shuffle made other windows each pass, which a filter past it
    could keep or drop)."""
    return isinstance(stage, (Pack, Windows, Batched, Native))


def grouped_emptying(stage: Stage) -> bool:
    """Whether `stage` groups the rows it reads in their order (`grouped`) and may make none of a group that
    holds some: a batched step that makes its own rows of each group (`Batched.same_rows` false), a native
    step. A pack or windows make rows of whatever they read, the documents a pack drops each one's own (row
    21596's review: a batched expansion past a shuffle could make no row of a pass's groups and some of a
    later one's)."""
    return isinstance(stage, Native) or (isinstance(stage, Batched) and not stage.same_rows)


def emptied(stages: Sequence[Stage], *, advancing: bool, reordered: Set[int] = frozenset(),
            joined: Moves = STORED) -> bool:
    """Whether a pass of `stages`, those a stream's repeat reads each pass through, may be empty where
    another is not, so a pass that holds none need not repeat: where a step that drops or makes rows
    (`dew.data.analysis._drops`), or a slice, which keeps rows by their number, reads rows that may differ
    from pass to pass: those a step that varies makes, or those a cut keeps, or a grouping makes
    (`grouped`), past a shuffle that orders the indexed rows by their pass (as `moving` reads them), the
    chains `stages` read in place of a store among them (`joined`); and where a grouping that may make none
    of a group (`grouped_emptying`) reads them so ordered. The steps that drop rows of the same rows drop the
    same each pass, and a cut to its first rows, or a pack, of rows a pass holds keeps some, whatever their
    order (row 21596: a join's members filtered before its cut, a shuffle among them, read as a pass that a
    later one might fill, and the repeat read on for ever past its empty passes)."""
    empties = joined.empties
    differ = bool(joined.varying)
    ordered = advancing and bool(joined.ordering)
    for at, stage in enumerate(stages):
        differ = differ or varies(stage)
        if _drops(stage) or isinstance(stage, Slice):
            empties = empties or differ or (ordered and grouped_emptying(stage))
        if isinstance(stage, (Slice, Limit)) or grouped(stage):
            differ = differ or ordered
        elif advancing and isinstance(stage, Shuffle) and at in reordered:
            ordered = True
    return empties


def joined_moves(pipeline: Pipeline, reordered: Callable[[Pipeline], Set[int]], *, advancing: bool) -> Moves:
    """What the chains `pipeline` mixes, reads in phases or joins make on a later pass of a stream's repeat
    over it (`Moves`): each member's steps that make other rows each pass (`moving`, over its own steps and
    the chains it reads in turn), the shuffles that order a member's indexed rows by their pass, which a cut
    past the join turns into other rows, each at its place in its member's steps the build lowered over
    indexed rows (`reordered`, `dew.data.lowering._Build.reordering`), and whether a member's pass may be
    empty where another is not (`emptied`), so a pass of the join may be. Row 21532: a shuffle inside a
    joined member, read past a cut the join's chain wrote, was no step of the chain's, and the repeat refused
    the read at its empty first pass, which a later one fills; its review: a member's filter, no step of the
    chain, left the repeat certain every pass would be as empty as the first."""
    varying: list[str] = []
    ordering: list[str] = []
    empties = False
    for child in children(pipeline):
        inner, places = joined_moves(child, reordered, advancing=advancing), reordered(child)
        varying += moving(child.stages, advancing=advancing, reordered=places, joined=inner)
        ordering += [*inner.ordering, *(_identity(child.stages[at]).name for at in sorted(places))]
        empties = empties or emptied(child.stages, advancing=advancing, reordered=places, joined=inner)
    return Moves(tuple(dict.fromkeys(varying)), tuple(dict.fromkeys(ordering)), empties)


def barren_bound(stages: Sequence[Stage], passes: tuple[int, int] | None, ran: int,
                 shares: int) -> Streak | None:
    """Prove a bound only for an endless indexed pass with record-preserving geometry. A shuffle
    changes order, but not membership unless a subsequent cut depends on physical places. A volatile
    step can make a later pass differ: warn on its streak, never reject it as permanently empty."""
    if passes is None:
        return None
    at, rows = passes
    before = stages[:max(at, 0)]  # -1 is an implicit repeat at the root.
    eligible = (Shuffle, Slice, Limit, Map, MapWithIndex, Filter, Prefetch, Workers, Artifact)
    if not rows or not all(isinstance(stage, eligible) for stage in before):
        return None
    # Each window permutes only its own rows. The two ends of a rejection streak may each move
    # by at most window - 1 places; the displacements add across successive shuffles.
    slack = 0
    for stage in stages[at + 1:ran]:
        if isinstance(stage, Shuffle) and stage.window is not None:
            slack += 2 * (stage.window - 1)
        elif not isinstance(stage, (Map, Filter, Prefetch)) or _volatile(stage):
            return None
    shuffled, certain = False, True
    for stage in before:
        if isinstance(stage, Shuffle):
            shuffled = True
        elif varies(stage) or (shuffled and isinstance(stage, (Slice, Limit))):
            certain = False
    varying = () if certain and (not shuffled or shares == 1) else tuple(
        _identity(stage).name for stage in before if varies(stage) or isinstance(stage, Shuffle))
    return Streak(rows, varying, slack)


class IndexedStream(pygrain.IterDataset):
    """Indexed `rows` read in order a pass at a time, the stream every stage that streams them reads
    (`dew.data.lowering._as_iter`): pass p reads the rows' places from p·len(rows) on, as Grain's repeat of
    indexed rows reads its later passes, each place past the rows' end a later epoch's (a shuffle's draw, a
    random step's), on `options`' threads. Its position is Grain's and the pass (`PASS`), which a repeat
    reading each pass as its own moves on (`dew.data.mixing.rewound`), or, rows that never end, none
    (`dew.data.mixing.ENDLESS`), whatever slice of them a loading worker reads."""

    def __init__(self, rows: pygrain.MapDataset, options: pygrain.ReadOptions):
        super().__init__(rows)
        self._rows, self._options = rows, options
        self._endless = len(rows) == sys.maxsize

    def set_slice(self, selection: slice, sequential_slice: bool = False) -> None:
        """A loading worker's copy cut to its `selection`, as Grain cuts its own read of indexed rows
        (`PrefetchIterDataset.set_slice`): its rows sliced, each pass its slice of theirs, or each source cut
        in place where `sequential_slice`."""
        if sequential_slice:
            sliced(self._rows, selection, sequential_slice)
        else:
            self._rows = self._rows.slice(selection)

    def __iter__(self) -> pygrain.DatasetIterator:
        view = PassRows(self._rows)
        return IndexedStreamIterator(view.to_iter_dataset(self._options).__iter__(), view, self._endless)


class IndexedStreamIterator(pygrain.DatasetIterator):
    """Grain's read of a pass of indexed rows (`IndexedStream`) and its pass, which a restore sets before
    Grain's position, Grain dropping every row it read ahead as it restores."""

    def __init__(self, parent: pygrain.DatasetIterator, view: PassRows, endless: bool):
        super().__init__(parent)
        self._rows, self._view, self._endless = parent, view, endless

    def __next__(self):
        return next(self._rows)

    def get_state(self):
        return {**self._rows.get_state(), **passed(self._view.number, endless=self._endless)}

    def set_state(self, state) -> None:
        self._view.number = integer(state.get(PASS, 0), "a pass of indexed rows")
        self._rows.set_state(state)


class Cut(gx.LimitIterDataset):
    """A stream cut to its first `count` rows (`Limit`), as Grain's limit cuts it, its position saying so
    beside Grain's (`CUT`): where what it cuts never ends, a repeat reading each pass as its own restarts its
    count and reads what it cuts on (`dew.data.mixing.rewound`, `dew.data.mixing.opened`)."""

    def __iter__(self) -> pygrain.DatasetIterator:
        return CutIterator(super().__iter__())


class CutIterator(pygrain.DatasetIterator):
    """Grain's limit's read (`Cut`) and its position, which names it a cut."""

    def __init__(self, limited: pygrain.DatasetIterator):
        super().__init__(limited)
        self._limited = limited

    def __next__(self):
        return next(self._limited)

    def get_state(self):
        return {**self._limited.get_state(), CUT: True}

    def set_state(self, state) -> None:
        self._limited.set_state(state)


class Passes(pygrain.IterDataset):
    """A stream a repeat reads pass after pass, each going on counting its corpus and, where the repeat
    reads each pass as its own (`advancing`), reading the next pass of the indexed rows under it
    (`IndexedStream`), as a repeat of those rows reads them; every other step restarts each pass as it
    started the first.
    Endlessly read (`endless`), a pass that yields no row is refused where that is certain to repeat
    (`certain`), and said at each empty pass after the first otherwise, naming the steps that may yield
    another row on a later pass (`varying`)."""

    def __init__(self, parent: pygrain.IterDataset, name: str, *, endless: bool, certain: bool,
                 barren: bool = False, varying: tuple[str, ...] = (), advancing: bool = False):
        super().__init__(parent)
        self._rows, self._name, self._endless, self._certain = parent, name, endless, certain
        self._barren, self._varying, self._advancing = barren, varying, advancing

    def __iter__(self) -> pygrain.DatasetIterator:
        return PassesIterator(self._rows.__iter__(), self._name, self._endless, self._certain, self._barren,
                               self._varying, self._advancing)


class PassesIterator(pygrain.DatasetIterator):
    """Its parent's rows and position. The repeat restarts a pass by restoring, right after one
    ends, the very position it took as the first pass's start (Grain's `_parent_starting_state`,
    the first this iterator gives), the indexed rows under it on their next pass where it `advancing`;
    any other restore, a checkpoint's even once the last pass ended, lands where its position says, with
    the counts and the pass it holds."""

    def __init__(self, parent: pygrain.DatasetIterator, name: str, endless: bool, certain: bool,
                 barren: bool = False, varying: tuple[str, ...] = (), advancing: bool = False):
        super().__init__(parent)
        self._rows, self._name, self._endless, self._certain = parent, name, endless, certain
        self._barren, self._varying, self._advancing = barren, varying, advancing
        self._yielded = self._ended = False
        self._empty = 0
        self._opening: object | None = None

    def __next__(self):
        try:
            value = next(self._rows)
        except StopIteration:
            if not self._yielded and self._barren:
                raise _Barren(self._name) from None
            if not self._yielded and self._endless:
                if self._certain:
                    raise ValueError(f"a pass of {self._name} yields no rows, so repeating it reads "
                                     "nothing forever") from None
                self._empty += 1
                # Every empty pass after the first, loudly: a read that is not moving says why it reads on.
                if self._empty > 1:
                    _log.warning("%s yielded no row in its last %d passes; it reads on, as %s may make "
                                 "a row on a later pass", self._name, self._empty,
                                 ", ".join(self._varying) or "a step before its repeat")
            self._ended = True
            raise
        self._yielded, self._empty = True, 0
        return value

    def get_state(self):
        state = self._rows.get_state()
        if self._opening is None:
            self._opening = state
        return state

    def set_state(self, state) -> None:
        # The repeat rewinding the pass that just ended keeps the corpus's counts.
        rewinding = self._ended and state is self._opening
        self._rows.set_state(rewound(state, self._rows.get_state(), advancing=self._advancing) if rewinding
                             else state)
        self._yielded, self._ended = not rewinding, False
