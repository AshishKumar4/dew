"""A run bounded in examples counts each source example where the last row it trains in is delivered
(`dew.data.pipeline.CONSUMED`). A concatenating pack or windows over a stream lay one example across
several windows, its count at the last window holding a piece of it; a shuffle after them draws the windows
in another order, which could deliver that window before the rest of the example. Here each count waits
until every window holding a piece of its example is drawn.

The windows a share lays, in the layout's order, are its units, and each example's windows are one share's:
a share lays its own examples (a memory read holds the bound before the layout, `analysis._held_bound`). An
example's pieces lie in the units from the last one before its count that carried a count of its own (where
the example before it ended), less the units windows that overlap reach back (`reach`), through the one
carrying its count, so a unit's count is released once every unit of that span is drawn. A later shuffle,
or a step after the layout that may make several rows of a window, leaves no such order, so a count waits
for every unit before its own (`reach` None). A stream's units are numbered before the shuffle and released
after it (`Numbered`, `Completed`), holding no more than the shuffle's window of them; a memory read's,
which it can read twice, by a table of the place its shuffle draws each unit (`released`)."""

from __future__ import annotations

import collections
import dataclasses
import heapq
from collections.abc import Mapping, Sequence

import grain.experimental as gx
import grain.python as pygrain
import numpy as np

from dew._records import integer, integers, json_value, listed, record
from dew.batch import Batch
from dew.data.pipeline import (
    CONSUMED,
    DRAWN,
    MEMBERS,
    REFUSED,
    Batched,
    BatchStage,
    Drawn,
    FlatMap,
    MapBatch,
    Members,
    Native,
    Pack,
    Shuffle,
    Stage,
    Windows,
    accounts,
    drawn_of,
    joined,
    members_of,
)
from dew.registry import from_record, to_record

UNIT = "_dew_unit"
"""A window's place among the units its share's layout made, in their order (`Numbered`)."""

SINCE = "_dew_since"
"""The first unit that can hold a piece of the examples a unit counts (`Numbered`)."""


def cuts(stages: Sequence[Stage]) -> bool:
    """Whether `stages` lay a source example across windows: a concatenating pack, which cuts documents
    where its windows end, or windows over a stream of them. A first-fit or best-fit pack places each whole
    in one window."""
    return any(isinstance(stage, Windows) or (isinstance(stage, Pack) and stage.policy == "concat")
               for stage in stages)


SPLIT_ROWS = "split-rows"
"""How a reorder after a step making several rows of one (`splits`) gives the examples a read counts: each
count held until its example's every row is drawn (`dew.data.lowering._completes`). Recorded in the plan of
a read whose counts a reorder holds past such a step and no layout (docs/design/data.md, the rules), so a
position saved where such a read held none is refused, not restored into iterators it holds no state of."""


def splits(stages: Sequence[Stage]) -> bool:
    """Whether `stages` may make several rows of one, its count carried to the last of them (`CONSUMED`): an
    expansion (`FlatMap`), a batched step whose rows replace its records' (`Batched.same_rows` False), a host
    batch step (`MapBatch`) or a Grain step Dew does not name (`Native`)."""
    return any(isinstance(stage, (FlatMap, MapBatch, Native))
               or (isinstance(stage, Batched) and not stage.same_rows) for stage in stages)


def reorders(stages: Sequence[Stage]) -> bool:
    """Whether `stages` give their rows out of the order they read them in: a shuffle, or a batch its balance
    deals by the rows' work (`BatchStage.balance`, `dew.data.balance`)."""
    return any(isinstance(stage, Shuffle) or (isinstance(stage, BatchStage) and stage.balance is not None)
               for stage in stages)


def reach(layout: Pack | Windows) -> int:
    """How many units before the last one holding a count of its own the next example's pieces can start
    in: none for a pack, whose windows share no token; for windows `stride` apart, each holding
    `seq_len + 1` tokens, the others that can hold a token with the window after that count."""
    if isinstance(layout, Pack):
        return 0
    stride = layout.stride or layout.seq_len
    return max(0, -(-(layout.seq_len + 1) // stride) - 1)


class Numbered(pygrain.IterDataset):
    """A share's windows, each with its place among them (`UNIT`) and the first unit its examples' pieces
    can lie in (`SINCE`): `reach` units before the last one that held a count, or the stream's first unit
    where the windows reach the shuffle out of their layout's order (`reach` None)."""

    def __init__(self, parent: pygrain.IterDataset, *, reach: int | None):
        super().__init__(parent)
        self._rows, self._reach = parent, reach

    def __iter__(self) -> pygrain.DatasetIterator:
        return _NumberedIterator(self._rows.__iter__(), reach=self._reach)


class _NumberedIterator(pygrain.DatasetIterator):
    def __init__(self, parent: pygrain.DatasetIterator, *, reach: int | None):
        super().__init__(parent)
        self._rows, self._next, self._since, self._reach = parent, 0, 0, reach

    def __next__(self) -> Batch:
        row = record(next(self._rows), "a laid-out window")
        unit, since = self._next, self._next
        self._next += 1
        if any(accounts(row)):
            since = 0 if self._reach is None else max(0, self._since - self._reach)
            self._since = unit
        return {**row, UNIT: unit, SINCE: since}

    def get_state(self) -> Mapping[str, object]:
        return {"parent": self._rows.get_state(), "next": self._next, "since": self._since}

    def set_state(self, state: Mapping[str, object]) -> None:
        self._rows.set_state(record(state["parent"], "numbered windows"))
        self._next = integer(state["next"], "the next window's unit")
        self._since = integer(state["since"], "the last counting window's unit")

    def close(self) -> None:
        self._rows.close()


class Completed(pygrain.IterDataset):
    """Numbered windows (`Numbered`) as a shuffle draws them, each with the counts of the examples whose
    every unit is drawn by it: its own where its span is, else held until the span's last unit is drawn,
    whose window takes them."""

    def __init__(self, parent: pygrain.IterDataset):
        super().__init__(parent)
        self._rows = parent

    def __iter__(self) -> pygrain.DatasetIterator:
        return _CompletedIterator(self._rows.__iter__())


@dataclasses.dataclass
class _Held:
    """A unit's counts, held until every unit from `since` through it is drawn, `missing` of them not yet,
    a mixture's by member (`MEMBERS`). A saved position holds each but `missing`, which the iterator
    derives again as it restores (`_CompletedIterator._wait`): its record is the registry's
    (`dew.registry.to_record`), which holds a dataclass's constructor fields."""

    since: int
    consumed: int
    refused: int
    members: dict[str, int] = dataclasses.field(default_factory=dict)
    drawn: Drawn = ()
    """The draws of a phase's shared corpora the unit is the last of (`DRAWN`); none in a position saved
    before units held draws."""
    missing: int = dataclasses.field(default=0, init=False)

    def __post_init__(self) -> None:
        # Restored from a saved position, a count of the wrong kind is refused there.
        for name in ("since", "consumed", "refused"):
            integer(getattr(self, name), f"a held count's {name}")
        for count in record(self.members, "a held count's members").values():
            integer(count, "a held count's member examples")
        self.drawn = drawn_of({DRAWN: self.drawn})


class _CompletedIterator(pygrain.DatasetIterator):
    """Below `floor` every unit is drawn, and of the units past it, those in `drawn`: as a window shuffle
    draws them, no more of either than its window holds, nor of the counts held (`held`)."""

    def __init__(self, parent: pygrain.DatasetIterator):
        super().__init__(parent)
        self._rows, self._floor, self._drawn = parent, 0, set[int]()
        self._held: dict[int, _Held] = {}
        # The units each held count waits for, by the unit it waits for; a count whose span starts at or
        # below the floor waits for the floor to pass it (`_floored`), the units below it all drawn.
        self._waiting: dict[int, list[int]] = {}
        self._floored: list[int] = []

    def __next__(self) -> Batch:
        window = dict(record(next(self._rows), "a numbered window"))
        unit = integer(window.pop(UNIT), "a window's unit")
        since = integer(window.pop(SINCE), "a window's first unit")
        self._drawn.add(unit)
        while self._floor in self._drawn:
            self._drawn.remove(self._floor)
            self._floor += 1
        released = _Released()
        while self._floored and self._floored[0] < self._floor:
            self._release(heapq.heappop(self._floored), released)
        for waiting in self._waiting.pop(unit, ()):
            held = self._held[waiting]
            held.missing -= 1
            if not held.missing:
                self._release(waiting, released)
        consumed, refused = accounts(window)
        if consumed or refused:
            self._held[unit] = _Held(since, consumed, refused, dict(members_of(window)), drawn_of(window))
            if self._wait(unit):
                self._release(unit, released)
        return released.on(window)

    def _wait(self, unit: int) -> bool:
        """Hold `unit`'s counts until the units of its span not yet drawn are; whether none is left."""
        held = self._held[unit]
        if unit < self._floor:
            return True
        if held.since <= self._floor:
            heapq.heappush(self._floored, unit)
            return False
        for missing in range(held.since, unit):
            if missing not in self._drawn:
                self._waiting.setdefault(missing, []).append(unit)
                held.missing += 1
        return not held.missing

    def _release(self, unit: int, released: _Released) -> None:
        held = self._held.pop(unit)
        released.add(held.consumed, held.refused, held.members, held.drawn)

    def get_state(self) -> Mapping[str, object]:
        held = [[unit, to_record(counts, _Held)] for unit, counts in self._held.items()]
        return {"parent": self._rows.get_state(), "floor": self._floor, "drawn": sorted(self._drawn),
                "held": held}

    def set_state(self, state: Mapping[str, object]) -> None:
        self._rows.set_state(record(state["parent"], "completed windows"))
        self._floor = integer(state["floor"], "the units all drawn")
        self._drawn = set(integers(state["drawn"], "the units drawn"))
        self._held, self._waiting, self._floored = {}, {}, []
        for entry in listed(state["held"], "held counts", read=json_value, what="a list of held counts"):
            match entry:
                case [unit, dict(saved)]:
                    held = from_record(_Held, saved)
                case [unit, since, consumed, refused, dict(members)]:
                    # A position saved before its counts were saved as their record: its fields in order.
                    held = _Held(integer(since, "a held count's unit"), integer(consumed, "a held count"),
                                 integer(refused, "a held refusal count"),
                                 {name: integer(count, f"held member {name}")
                                  for name, count in members.items()})
                case _:
                    raise ValueError(f"a held count is its unit and its counts: {entry!r}")
            at = integer(unit, "a held count's unit")
            self._held[at] = held
            self._wait(at)

    def close(self) -> None:
        self._rows.close()


def released(units: Numbered, window: int | None, seed: int) -> pygrain.IterDataset:
    """`units`, a memory read's numbered windows (`Numbered`), shuffled `window` at a time with `seed` (all
    of them, `window` None), each with the counts released where it is drawn. The read can draw its units
    twice, so a first pass reads each unit's counts and span (`SINCE`), and the shuffle's draws of as many
    numbers, which depend on its seed and how many it draws and not on what they are, place each unit: a
    unit's counts are released with the unit drawn where its span's last unit is. No position holds more
    than the shuffle's own."""
    rows = (record(row, "a numbered window") for row in units)
    held = [(integer(row[UNIT], "a window's unit"), integer(row[SINCE], "a window's first unit"),
             *accounts(row), members_of(row), drawn_of(row), MEMBERS in row, DRAWN in row) for row in rows]
    units_count = len(held)
    size = window or max(units_count, 1)
    drawn = np.fromiter(gx.WindowShuffleIterDataset(pygrain.MapDataset.range(units_count).to_iter_dataset(),
                                                    window_size=size, seed=seed), np.int64, units_count)
    place_of = np.empty(units_count, np.int64)
    place_of[drawn] = np.arange(units_count)
    table = np.zeros((units_count, 2), np.int64)
    # A mixture's examples by member, sparse: of the units whose draws release any; and the draws of a
    # phase's shared corpora they release.
    split: dict[int, dict[str, int]] = {}
    draws: dict[int, Drawn] = {}
    # The latest place among each span's units, the spans' first units never falling back (`Numbered`):
    # the units still in the latest span, by falling place.
    latest: collections.deque[int] = collections.deque()
    for unit, since, consumed, refused, members, unit_draws, *_ in held:
        while latest and place_of[latest[-1]] <= place_of[unit]:
            latest.pop()
        latest.append(unit)
        if consumed or refused:
            while latest[0] < since:
                latest.popleft()
            at = int(drawn[place_of[latest[0]]])
            table[at] += (consumed, refused)
            if members:
                split[at] = joined(split.get(at, {}), members)
            if unit_draws:
                draws[at] = (*draws.get(at, ()), *unit_draws)
    shuffled = gx.WindowShuffleIterDataset(units, window_size=size, seed=seed)
    return shuffled.map(_Release(table, split, any(counted for *_, counted, _ in held), draws,
                                 any(drawing for *_, drawing in held)))


@dataclasses.dataclass
class _Released:
    """The counts a drawn unit's window releases: consumed, refused, and a mixture's examples by member."""

    consumed: int = 0
    refused: int = 0
    members: dict[str, int] = dataclasses.field(default_factory=dict)
    drawn: Drawn = ()

    def add(self, consumed: int, refused: int, members: Members, drawn: Drawn
            ) -> None:
        self.consumed, self.refused = self.consumed + consumed, self.refused + refused
        self.members = joined(self.members, members)
        self.drawn = (*self.drawn, *drawn)

    def on(self, window: Batch) -> Batch:
        """`window` with these counts in place of its own, a mixture's by member where it counts them or
        any are released on it, and the draws released on it where the read draws any."""
        counted = {**window, CONSUMED: self.consumed, REFUSED: self.refused}
        if MEMBERS in window or self.members:
            counted[MEMBERS] = dict(self.members)
        if DRAWN in window or self.drawn:
            counted[DRAWN] = self.drawn
        return counted


@dataclasses.dataclass(frozen=True)
class _Release:
    """A drawn unit with the counts its draw releases (`released`), in place of its own: its aggregate
    counts, and a mixture's examples by member (`members`, of the units that release any) where its
    windows count them (`counted`)."""

    table: np.ndarray
    members: Mapping[int, Mapping[str, int]]
    counted: bool
    draws: Mapping[int, Drawn] = dataclasses.field(default_factory=dict)
    drawing: bool = False

    def __call__(self, row: Batch) -> Batch:
        window = dict(row)
        unit = integer(window.pop(UNIT), "a window's unit")
        window.pop(SINCE)
        consumed, refused = self.table[unit]
        released = {**window, CONSUMED: int(consumed), REFUSED: int(refused)}
        if self.counted or MEMBERS in window:
            released[MEMBERS] = dict(self.members.get(unit, {}))
        if self.drawing or DRAWN in window:
            released[DRAWN] = self.draws.get(unit, ())
        return released
