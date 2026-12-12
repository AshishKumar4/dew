"""A stream a repeat reads pass after pass (`dew.data.lowering._repeated`), each pass going on counting its
corpus, a pass that yields no row refused where that is certain to repeat."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import grain.python as pygrain

from dew.data.analysis import _identity, _volatile
from dew.data.handoff import _Barren
from dew.data.mixing import Streak, rewound
from dew.data.pipeline import (
    Artifact,
    Configured,
    Filter,
    Limit,
    Map,
    MapWithIndex,
    Native,
    Prefetch,
    RandomMap,
    Shuffle,
    Slice,
    Stage,
    Workers,
)

_log = logging.getLogger("dew.data.lowering")


def varies(stage: Stage) -> bool:
    return (isinstance(stage, (RandomMap, Native)) or (isinstance(stage, Configured) and stage.random)
            or _volatile(stage))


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


class Passes(pygrain.IterDataset):
    """A stream a repeat reads pass after pass, each going on counting its corpus. Endlessly read
    (`endless`), a pass that yields no row is refused where that is certain to repeat (`certain`),
    and said at each empty pass after the first otherwise, naming the steps that may yield another row
    on a later pass (`varying`)."""

    def __init__(self, parent: pygrain.IterDataset, name: str, *, endless: bool, certain: bool,
                 barren: bool = False, varying: tuple[str, ...] = ()):
        super().__init__(parent)
        self._rows, self._name, self._endless, self._certain = parent, name, endless, certain
        self._barren, self._varying = barren, varying

    def __iter__(self) -> pygrain.DatasetIterator:
        return PassesIterator(self._rows.__iter__(), self._name, self._endless, self._certain, self._barren,
                               self._varying)


class PassesIterator(pygrain.DatasetIterator):
    """Its parent's rows and position. The repeat restarts a pass by restoring, right after one
    ends, the very position it took as the first pass's start (Grain's `_parent_starting_state`,
    the first this iterator gives); any other restore, a checkpoint's even once the last pass
    ended, lands where its position says, with the counts it holds."""

    def __init__(self, parent: pygrain.DatasetIterator, name: str, endless: bool, certain: bool,
                 barren: bool = False, varying: tuple[str, ...] = ()):
        super().__init__(parent)
        self._rows, self._name, self._endless, self._certain = parent, name, endless, certain
        self._barren, self._varying = barren, varying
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
        self._rows.set_state(rewound(state, self._rows.get_state()) if rewinding else state)
        self._yielded, self._ended = not rewinding, False
