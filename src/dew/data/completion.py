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
which it can read twice, by a table of the place its shuffle draws each unit (`released`), and an indexed
order's by the same table over its places, which keeps it indexed (`released_in_place`).

One decision says where counts are held (`held`): a read counting its examples (a bound's marks, or a mix
stamping its draws) whose reorder (`reorders`: a shuffle, a balanced batch) follows a layout cutting its
examples (`cuts`) or a step making several rows of one (`splits`). The plan's rule (`HOLDING`), a run's count
of its passes (`dew.data.bounds`) and the lowering's reorders all read it. A reorder after the batch draws
batches, whose counts are their column of examples consumed (`BATCHES`); one before it, rows (`ROWS`)."""

from __future__ import annotations

import collections
import dataclasses
import heapq
import sys
from collections.abc import Callable, Mapping, Sequence

import grain.experimental as gx
import grain.python as pygrain
import numpy as np

from dew._records import integer, integers, json_value, listed, record
from dew.batch import DRAWS, EXAMPLES_CONSUMED, VALID_ROWS, Batch, Draws
from dew.data.dataset import IndexedRows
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
    examples_bound,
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


HOLDING = "boundary-held"
"""How a read's reorder holds the counts of its examples (`held`, docs/design/data.md, the rules): past a
layout cutting them or a step making several rows of one, each count waits for its example's every unit, a
unit being a row before the batch and a batch after it, an indexed order's held in place. Recorded in the plan
of a read whose reorder holds any, so a position another rule saved is refused, not restored into units it
numbered otherwise."""


@dataclasses.dataclass(frozen=True)
class Held:
    """How a reorder holds the counts its units carry (`held`): back to `reach` units before the last unit
    that carried a count of its own, where its example's first piece can lie (`reach`), or to the first unit
    (None) where its units reach it out of any layout's order."""

    reach: int | None


def held(stages: Sequence[Stage], *, counting: bool) -> Held | None:
    """Whether a reorder after `stages` (as written, a memory read's held ones first) holds the counts its
    units carry, and how far back: where they count examples (`counting`: a bound's marks, or a mix stamping
    its draws) and a layout cuts an example across windows (`cuts`) or a step past where the counts start
    (the bound's marks, or the root) makes several rows of one (`splits`), the count on the last. A layout's
    reach (`reach`) holds where its windows reach the reorder in their own order, nothing after it reordering
    or splitting them; else every unit before a count's own (None). None where no unit holds a piece of
    another's example."""
    if not counting:
        return None
    bound = examples_bound(stages)
    laid = max((at for at, stage in enumerate(stages) if cuts((stage,))), default=None)
    if laid is None:
        return Held(None) if splits(stages[bound or 0:]) else None
    layout, after = stages[laid], stages[laid + 1:]
    if not isinstance(layout, (Pack, Windows)) or reorders(after) or splits(after):
        return Held(None)
    return Held(reach(layout))


def earlier(stages: Sequence[Stage], written: Sequence[Stage], *, counting: bool) -> Held | None:
    """The hold a Dew before `HOLDING` took at a reorder after `stages` (`written`, a memory read's held
    ones first), whose run counts (`counting`, the whole chain's): where a layout before it cut its examples,
    back to that layout's reach, unless a shuffle came after it, or a step after it made several rows of a
    window of some reach; none past a split alone. A reorder holding so holds as it did (`HOLDING` is named
    where one holds otherwise)."""
    if not (counting and cuts(written)):
        return None
    laid = max((at for at, stage in enumerate(stages) if cuts((stage,))), default=None)
    if laid is None:
        return Held(None)
    layout, after = stages[laid], stages[laid + 1:]
    if any(isinstance(stage, Shuffle) for stage in after) or not isinstance(layout, (Pack, Windows)):
        return Held(None)
    reaching = reach(layout)
    splitting = any(isinstance(stage, (FlatMap, MapBatch, Native)) for stage in after)
    return Held(None if reaching and splitting else reaching)


@dataclasses.dataclass(frozen=True)
class _Units:
    """What a reorder's units carry of the examples they count, and how a unit takes the counts its draw
    releases in place of its own (`Completed`, `released`): a row's private counts before the batch (`ROWS`),
    a batch's column of examples consumed and its draws after it (`BATCHES`)."""

    batches: bool

    def counts(self, unit: Batch) -> tuple[int, int, Members, Drawn]:
        """`unit`'s examples consumed, those of them refused, a mixture's by member, and its draws."""
        if not self.batches:
            consumed, refused = accounts(unit)
            return consumed, refused, members_of(unit), drawn_of(unit)
        consumed = int(np.sum(unit[EXAMPLES_CONSUMED])) if EXAMPLES_CONSUMED in unit else 0
        drawn = unit[DRAWS].draws if isinstance(unit.get(DRAWS), Draws) else ()
        return consumed, 0, {}, drawn

    def on(self, unit: Batch, consumed: int, refused: int, members: Members, drawn: Drawn, *,
           counted: bool, drawing: bool) -> Batch:
        """`unit` with these counts in place of its own: a row's private fields, a mixture's by member where
        its read counts them (`counted`) and its draws where it draws any (`drawing`); a batch's column, the
        count on its first row, and its draws."""
        if not self.batches:
            released = {**unit, CONSUMED: consumed, REFUSED: refused}
            if counted or MEMBERS in unit or members:
                released[MEMBERS] = dict(members)
            if drawing or DRAWN in unit or drawn:
                released[DRAWN] = drawn
            return released
        released = dict(unit)
        if EXAMPLES_CONSUMED in unit:
            # On the batch's last real row, which a step that cuts the batch (a ramp's) delivers last.
            column = np.zeros_like(np.asarray(unit[EXAMPLES_CONSUMED]))
            real = np.flatnonzero(np.asarray(unit.get(VALID_ROWS, np.ones(len(column), bool)), bool))
            column[real[-1] if len(real) else len(column) - 1] = consumed
            released[EXAMPLES_CONSUMED] = column
        if DRAWS in unit or drawn:
            released[DRAWS] = Draws(tuple(drawn))
        return released

    def facts(self, unit: Batch) -> _Facts:
        """What a table of releases keeps of `unit` (`_tabled`): its counts and whether it counts members or
        draws, none of its payload."""
        consumed, refused, members, drawn = self.counts(unit)
        return _Facts(consumed, refused, dict(members), tuple(drawn), MEMBERS in unit,
                      DRAWN in unit or DRAWS in unit)


@dataclasses.dataclass(frozen=True)
class _Facts:
    """A unit's counts as a table of releases keeps them (`_Units.facts`): consumed, refused, a mixture's by
    member, its draws, and whether it counts members (`counted`) or draws (`drawing`)."""

    consumed: int
    refused: int
    members: Members
    drawn: Drawn
    counted: bool
    drawing: bool


ROWS, BATCHES = _Units(batches=False), _Units(batches=True)
"""The units of a reorder before the batch, and after it."""


class Numbered(pygrain.IterDataset):
    """A share's units (`units`: rows, or batches after the batch), each with its place among them (`UNIT`)
    and the first unit its examples' pieces can lie in (`SINCE`): `reach` units before the last one that
    held a count, or the stream's first unit where the units reach the reorder out of their layout's order
    (`reach` None)."""

    def __init__(self, parent: pygrain.IterDataset, *, reach: int | None, units: _Units = ROWS):
        super().__init__(parent)
        self._rows, self._reach, self._units = parent, reach, units

    def __iter__(self) -> pygrain.DatasetIterator:
        return _NumberedIterator(self._rows.__iter__(), reach=self._reach, units=self._units)


class _NumberedIterator(pygrain.DatasetIterator):
    def __init__(self, parent: pygrain.DatasetIterator, *, reach: int | None, units: _Units):
        super().__init__(parent)
        self._rows, self._next, self._since, self._reach, self._units = parent, 0, 0, reach, units

    def __next__(self) -> Batch:
        row = record(next(self._rows), "a laid-out unit")
        unit, since = self._next, self._next
        self._next += 1
        consumed, refused, *_ = self._units.counts(row)
        if consumed or refused:
            since = _since(self._since, self._reach)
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


def _since(counted: int, reach: int | None) -> int:
    """The first unit a counting unit's example can lie in: `reach` units before `counted`, the last unit
    that held a count, or the first (`reach` None)."""
    return 0 if reach is None else max(0, counted - reach)


class Completed(pygrain.IterDataset):
    """Numbered units (`Numbered`) as a reorder draws them, each with the counts of the examples whose
    every unit is drawn by it: its own where its span is, else held until the span's last unit is drawn,
    whose unit takes them (`units`, rows or batches)."""

    def __init__(self, parent: pygrain.IterDataset, units: _Units = ROWS):
        super().__init__(parent)
        self._rows, self._units = parent, units

    def __iter__(self) -> pygrain.DatasetIterator:
        return _CompletedIterator(self._rows.__iter__(), self._units)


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

    def __init__(self, parent: pygrain.DatasetIterator, units: _Units):
        super().__init__(parent)
        self._rows, self._units, self._floor, self._drawn = parent, units, 0, set[int]()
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
        consumed, refused, members, drawn = self._units.counts(window)
        if consumed or refused:
            self._held[unit] = _Held(since, consumed, refused, dict(members), drawn)
            if self._wait(unit):
                self._release(unit, released)
        return self._units.on(window, released.consumed, released.refused, released.members, released.drawn,
                              counted=False, drawing=False)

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


def released(numbered: Numbered, window: int | None, seed: int, units: _Units = ROWS) -> pygrain.IterDataset:
    """`numbered`, a memory read's numbered units (`Numbered`), shuffled `window` at a time with `seed` (all
    of them, `window` None), each with the counts released where it is drawn (`Released`)."""
    return Released(numbered, window, seed, units)


class Released(pygrain.IterDataset):
    """`numbered` shuffled `window` at a time with `seed` (all of them, `window` None), each unit with the
    counts released where it is drawn. The read can draw its units twice, so as it is read a first pass reads
    each unit's counts and span (`SINCE`), and the shuffle's draws of as many numbers, which depend on its
    seed and how many it draws and not on what they are, place each unit: a unit's counts are released with
    the unit drawn where its span's last unit is (`_tabled`). Made, it reads nothing; no position holds more
    than the shuffle's own."""

    def __init__(self, numbered: Numbered, window: int | None, seed: int, units: _Units):
        super().__init__(numbered)
        self._numbered, self._window, self._seed, self._units = numbered, window, seed, units

    def __iter__(self) -> pygrain.DatasetIterator:
        rows = (record(held, "a numbered unit") for held in self._numbered)
        spans = [(integer(row[UNIT], "a unit's place"), integer(row[SINCE], "a unit's first unit"),
                  self._units.facts(row)) for row in rows]
        count = len(spans)
        size = self._window or max(count, 1)
        drawn = np.fromiter(gx.WindowShuffleIterDataset(pygrain.MapDataset.range(count).to_iter_dataset(),
                                                        window_size=size, seed=self._seed), np.int64, count)
        shuffled = gx.WindowShuffleIterDataset(self._numbered, window_size=size, seed=self._seed)
        return shuffled.map(_Release(_tabled(spans, drawn), self._units)).__iter__()


type Blocks = Callable[[int], tuple[int, int]]
"""Where the block of an indexed order's places holding a place starts, and the places it holds: a block's
places draw the units of its own (`HeldInPlace`)."""


def evenly(block: int | None) -> Blocks | None:
    """Blocks of `block` places each from an order's first (a window shuffle's, `PassWindows`); None, the
    whole order one, where it is None."""
    if block is None:
        return None
    return lambda place: (place // block * block, block)


def released_in_place(rows: pygrain.MapDataset, order: Callable[[pygrain.MapDataset], pygrain.MapDataset],
                      hold: Held, units: _Units = ROWS, *, blocks: Blocks | None = None
                      ) -> pygrain.MapDataset:
    """`rows`, an indexed order of units (rows or batches, `units`), reordered by `order` (a shuffle by index,
    a balance's windows: a permutation that reads its rows' contents alone, each of its `blocks` of places
    drawing the units of its own, the whole order one where None), each place with the counts released where
    it is drawn, by index: the order stays indexed, so a share cuts it and a resume's offset seeks into it as
    into any (`HeldInPlace`)."""
    size = len(rows)
    return HeldInPlace(rows, order(pygrain.MapDataset.range(size)), hold, units,
                       blocks or (lambda _: (0, size)))


class HeldInPlace(IndexedRows[Batch]):
    """`rows` at the places `drawn` (the unit each place draws, each of its `blocks` drawing its own), each
    with the counts its draw releases (`_tabled`): a unit's span (`Numbered`, by `hold`) runs back within its
    block alone, the units of every block before it drawn first. A block's table is made as a place of it is
    first asked and kept while its places are, so an endless order holds one block's."""

    def __init__(self, rows: pygrain.MapDataset, drawn: pygrain.MapDataset, hold: Held, units: _Units,
                 blocks: Blocks):
        super().__init__([rows, drawn])
        self._rows, self._drawn, self._hold, self._units, self._blocks = rows, drawn, hold, units, blocks
        self._table: tuple[int, np.ndarray, _Table] | None = None

    def __len__(self) -> int:
        return len(self._rows)

    def record(self, index: int) -> Batch | None:
        # A raw index may hold an epoch past a finite order's length (`IndexedRows`), which its parents read
        # as theirs: the epoch's blocks are its own, from its first place.
        size = len(self._rows)
        epoch, local = divmod(index, size) if size != sys.maxsize else (0, index)
        first, places = self._blocks(local)
        start = epoch * size + first
        # One snapshot of a block's table: loading threads ask places of other blocks at once.
        held = self._table
        if held is None or held[0] != start:
            count = places if size == sys.maxsize else min(places, size - first)
            held = start, *self._tabled(start, first, count)
            self._table = held
        _, drawn, table = held
        unit = int(drawn[local - first])
        return table.on(unit, record(self._rows[start + unit], "a unit of an indexed order"), self._units)

    def _tabled(self, start: int, first: int, count: int) -> tuple[np.ndarray, _Table]:
        """The draws of the block of `count` places from raw index `start`, `first` within its epoch (each
        place's unit, from the block's first; a drawn index read within its epoch, as a parent that wraps
        epochs states it) and its table: each counting unit's span from `hold`'s reach back to the last
        counting unit, or the block's first unit."""
        size = len(self._rows)
        drawn = np.fromiter((self._drawn[start + at] for at in range(count)), np.int64, count)
        drawn = (drawn if size == sys.maxsize else drawn % size) - first
        spans, counted = [], None
        for unit in range(count):
            facts = self._units.facts(record(self._rows[start + unit], "a unit of an indexed order"))
            since = unit
            if facts.consumed or facts.refused:
                since = 0 if counted is None else _since(counted, self._hold.reach)
                counted = unit
            spans.append((unit, since, facts))
        return drawn, _tabled(spans, drawn)


@dataclasses.dataclass(frozen=True)
class _Table:
    """The counts each unit's draw releases (`_tabled`): consumed and refused by unit, a mixture's examples
    by member and the draws of a phase's shared corpora (sparse, of the units that release any), and
    whether any unit counted members (`counted`) or held draws (`drawing`)."""

    counts: np.ndarray
    members: Mapping[int, Mapping[str, int]]
    draws: Mapping[int, Drawn]
    counted: bool
    drawing: bool

    def on(self, unit: int, row: Batch, units: _Units) -> Batch:
        """`row`, unit `unit`, with the counts its draw releases in place of its own."""
        consumed, refused = self.counts[unit]
        return units.on(row, int(consumed), int(refused), self.members.get(unit, {}),
                        self.draws.get(unit, ()), counted=self.counted, drawing=self.drawing)


def _tabled(spans: Sequence[tuple[int, int, _Facts]], drawn: np.ndarray) -> _Table:
    """The counts each unit's draw releases, `spans` each unit's place, the first unit of its span and its
    counts (`_Units.facts`, none of its payload), in their order, and `drawn` the unit each place draws: a
    unit's counts released with the unit drawn latest of its span. The spans' first units never fall back
    (`Numbered`), so the units still in the latest span are kept by falling place."""
    count = len(spans)
    place_of = np.empty(count, np.int64)
    place_of[drawn] = np.arange(count)
    table = np.zeros((count, 2), np.int64)
    split: dict[int, dict[str, int]] = {}
    draws: dict[int, Drawn] = {}
    counted = drawing = False
    latest: collections.deque[int] = collections.deque()
    for unit, since, facts in spans:
        consumed, refused, members, unit_draws = facts.consumed, facts.refused, facts.members, facts.drawn
        counted, drawing = counted or facts.counted, drawing or facts.drawing
        while latest and place_of[latest[-1]] <= place_of[unit]:
            latest.pop()
        latest.append(unit)
        if consumed or refused:
            while latest[0] < since:
                latest.popleft()
            at = latest[0]
            table[at] += (consumed, refused)
            if members:
                split[at] = joined(split.get(at, {}), members)
            if unit_draws:
                draws[at] = (*draws.get(at, ()), *unit_draws)
    return _Table(table, split, draws, counted, drawing)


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



@dataclasses.dataclass(frozen=True)
class _Release:
    """A drawn unit (`UNIT`, `SINCE`) with the counts its draw releases (`released`), in place of its own."""

    table: _Table
    units: _Units

    def __call__(self, row: Batch) -> Batch:
        unit = dict(row)
        place = integer(unit.pop(UNIT), "a unit's place")
        unit.pop(SINCE)
        return self.table.on(place, unit, self.units)
