"""A locality order over physical shards, without materializing record permutations; a streamed read's
windowed shuffle, its windows read as the one before is given (`WindowShuffle`); and an indexed order past
the places a phase's run trained already (`Skipping`)."""

from __future__ import annotations

import bisect
import dataclasses
import functools
import itertools
import threading
from collections.abc import Iterable, Mapping
from typing import overload

import grain.python as grain
import numpy as np
from grain._src.python.dataset.transformations.shuffle import _reshuffle_window, _WindowShuffleDatasetIterator

from dew.batch import Batch
from dew.data.dataset import Ranges
from dew.data.pipeline import Pipeline, Repeat
from dew.data.shards import Window, passed, served, shuffled


class BlockShuffle(grain.MapDataset[Batch]):
    def __init__(self, parent: grain.MapDataset[Batch], sizes: tuple[int, ...], block: int, seed: int):
        super().__init__(parent)
        if not sizes or any(size < 0 for size in sizes) or sum(sizes) == 0:
            raise ValueError("block shuffle needs authoritative positive physical shard counts")
        self._rows, self._sizes, self._block, self._seed = parent, sizes, block, seed
        self._shards = Ranges(sizes)
        self._total = sum(sizes)
        self._epochs: dict[int, tuple[tuple[int, ...], Ranges]] = {}
        self._lock = threading.Lock()

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        del state["_lock"]
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._rows)

    def _epoch(self, epoch: int) -> tuple[tuple[int, ...], Ranges]:
        cached = self._epochs.get(epoch)
        if cached is None:
            with self._lock:
                cached = self._epochs.get(epoch)
                if cached is None:
                    order = tuple(int(index) for index in np.random.default_rng(
                        [self._seed, epoch]).permutation(len(self._sizes)))
                    blocks = Ranges(tuple(
                        sum(self._sizes[index] for index in order[start : start + self._block])
                        for start in range(0, len(order), self._block)
                    ))
                    cached = order, blocks
                    # Published dictionaries never change under concurrent readers.
                    self._epochs = {**dict(list(self._epochs.items())[-1:]), epoch: cached}
        return cached

    def index(self, index: int) -> int:
        epoch, position = divmod(index, self._total)
        order, blocks = self._epoch(epoch)
        block, place = blocks.locate(position)
        members = order[block * self._block : (block + 1) * self._block]
        seed = int(np.random.SeedSequence([self._seed, epoch, block]).generate_state(1)[0])
        # Grain's shuffle of an integer range, `MapDataset.range(size).shuffle(seed)`, at one index
        # of its first epoch (`ShuffleMapDataset._shuffled_index`).
        offset = shuffled(place, blocks.counts[block] - 1, seed)
        for member in members:
            if offset < self._sizes[member]:
                return epoch * self._total + self._shards.start(member) + offset
            offset -= self._sizes[member]
        raise RuntimeError("physical shard block does not cover its record index")

    @overload
    def __getitem__(self, index: slice) -> grain.MapDataset[Batch]: ...
    @overload
    def __getitem__(self, index: int) -> Batch | None: ...
    def __getitem__(self, index: int | slice) -> Batch | grain.MapDataset[Batch] | None:
        return self.slice(index) if isinstance(index, slice) else self._rows[self.index(index)]


class WindowShuffle(grain.IterDataset[Batch]):
    """A streamed read's records shuffled within each `window` of them, in the order Grain's window shuffle
    gives (`grain.experimental.WindowShuffleIterDataset`: window k of the parent's records drawn by
    `index_shuffle(position, window - 1, seed + k, rounds=4)` and given from the last), its position the
    one Grain saves, so a saved run reads and resumes as it did. Where its parent serves its next records by
    index (`dew.data.shards.Window`: line files read in order, through maps alone), a window reads only the
    records it gives, as it gives them, its parent then placed past the window, none read (row 12475: a
    stream read a whole window before its first record, a source smaller than its window several times
    over); else each window after the first is read as the one before is given, a record of it for each
    record given, where Grain read each whole as its first record was asked (row 4740: a 16k-record
    window's read stalled the step that asked it 10 s)."""

    def __init__(self, parent: grain.IterDataset[Batch], *, window: int, seed: int):
        super().__init__(parent)
        self._rows, self._window, self._seed = parent, window, seed

    def __iter__(self) -> _WindowShuffled:
        return _WindowShuffled(self._rows.__iter__(), window=self._window, seed=self._seed)


class _WindowShuffled(_WindowShuffleDatasetIterator[Batch]):
    """Grain's window shuffle (`_WindowShuffleDatasetIterator`: its permutation, `_reshuffle_window`, and
    the position it saves), each window after the first read as the one before is given, a record of it
    for each record given (`_read_ahead`); Grain's own reads a window whole as its first record is asked."""

    def __init__(self, parent: grain.DatasetIterator[Batch], *, window: int, seed: int):
        super().__init__(parent, window_size=window, seed=seed)
        # The next window's start, captured once the current one is read, and its records read so far, one
        # a record given; None where the parent ended or no window was read yet.
        self._next: Mapping[str, object] | None = None
        self._ahead: list[Batch] = []
        self._ended = False
        # The current window's records by index where its parent served them so (`Window`); None for a
        # window read as a stream.
        self._served: Window | None = None

    def _indexed(self) -> Window | None:
        """The next window's records by index (`served`), where the parent stands at its start, no record of
        it read ahead; None where it serves none so."""
        if self._next is not None or self._ahead:
            return None
        return served(self._parent, self._window_size)

    def _read_ahead(self, count: int) -> None:
        while count > 0 and not self._ended:
            try:
                self._ahead.append(next(self._parent))
            except StopIteration:
                self._ended = True
            count -= 1

    def _fill_and_shuffle_window(self) -> None:
        self._served = self._indexed()
        if self._served is not None:
            # Its records read as they are given, in Grain's order (`_place`), none held.
            self._parent_exhausted = self._served.held < self._window_size
            self._window = []
            return
        # A window read ahead starts where the one before it ended, not where the parent stands now.
        if self._next is not None:
            self._parent_window_start_iter_state = self._next
        self._read_ahead(self._window_size - len(self._ahead))
        records, self._ahead = self._ahead, []
        # As Grain's: the parent exhausted where this window holds its last records.
        self._parent_exhausted = self._ended
        self._window = _reshuffle_window(window=records, seed=self._global_seed + self._window_index)
        self._next = None if self._ended else self._parent.get_state()

    def _place(self, given: int) -> int:
        """The place in the served window of the record it gives `given`th: Grain's (`_reshuffle_window`'s
        list of the window's places by `index_shuffle`, given from its last), drawn alone."""
        held = self._served.held if self._served is not None else 0
        return shuffled(held - 1 - given, held - 1, self._global_seed + self._window_index)

    def __next__(self) -> Batch:
        while True:
            if self._served is not None:
                if self._pos_in_window < self._served.held:
                    # Grain's own step through a window (`_WindowShuffleDatasetIterator.__next__`), its
                    # record read by index first: its position moves on once it is read.
                    record = self._served[self._place(self._pos_in_window)]
                    self._pos_in_window += 1
                    if self._pos_in_window == self._served.held:
                        self._window_index += 1
                    return record
                # A window served by index given whole: its parent stands past its records, none read.
                passed(self._parent, self._served)
                self._served = None
            elif self._window:
                given = super().__next__()
                if self._next is not None:
                    self._read_ahead(1)
                return given
            if self._parent_exhausted:
                raise StopIteration
            # The next window, started where the parent stands, as Grain starts one.
            self._parent_window_start_iter_state = self._parent.get_state()
            self._fill_and_shuffle_window()
            self._pos_in_window = 0
            if not (self._served.held if self._served is not None else self._window):
                raise StopIteration

    def set_state(self, state: Mapping[str, object]) -> None:
        self._ended, self._ahead, self._next = False, [], None
        # Grain's own restore: its window filled again from its start (`_fill_and_shuffle_window`), the
        # records it gave dropped; a served one gives on from its position (`_place`).
        super().set_state(state)


type Spans = tuple[tuple[int, int], ...]
"""Records of a pass as half-open `(start, end)` spans, sorted and apart (`_spans`)."""

type Row = tuple[int, int, Spans]
"""A run of passes, from its first to before its stop, holding the records of its spans in each (`Places`)."""


def _spans(pairs: Iterable[tuple[int, int]]) -> Spans:
    """`pairs`, half-open, as spans sorted and apart: those that touch or overlap one, empty ones none."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted(pair for pair in pairs if pair[0] < pair[1]):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


@dataclasses.dataclass(frozen=True)
class Places:
    """A set of a corpus's places held by runs of passes (`rows`): each `(first, stop, spans)` holds, in every
    pass from `first` to before `stop`, the place `pass * length + record` of each record its spans hold,
    `length` its whole's records a pass; where `length` is None, one row `(0, 1, spans)` of places. A phase
    that reads a bound prefix pass after pass trains one row for every pass it read whole (row 15589: a set
    entry per record, ten million of them where a phase read ten million records from a prefix of a hundred);
    a draw out of order holds a span of its own. Its rows are sorted and apart, none empty, and neighbours of
    the same spans one (`_made`), so a set by passes of one length is one value however it was made."""

    length: int | None = None
    rows: tuple[Row, ...] = ()

    @classmethod
    def of(cls, pairs: Iterable[tuple[int, int]], length: int | None = None) -> Places:
        """The places of `pairs` (half-open), by passes of `length` records where given."""
        if length is None:
            return cls._made(None, [(0, 1, _spans(pairs))])
        rows: list[Row] = []
        for start, end in _spans(pairs):
            (first, head), (last, tail) = divmod(start, length), divmod(end, length)
            if first == last:
                rows.append((first, first + 1, ((head, tail),)))
                continue
            if head:
                rows.append((first, first + 1, ((head, length),)))
                first += 1
            rows.append((first, last, ((0, length),)))
            rows.append((last, last + 1, ((0, tail),)))
        return cls._made(length, rows)

    @classmethod
    def _made(cls, length: int | None, rows: Iterable[Row]) -> Places:
        """Places of `rows`, which may overlap: each pass's spans those of every row that holds it, and
        neighbours of the same spans one; no places at all are `Places()` whatever their passes."""
        held = [row for row in rows if row[0] < row[1] and row[2]]
        edges = sorted({edge for first, stop, _ in held for edge in (first, stop)})
        held.sort()
        made: list[Row] = []
        active: list[Row] = []
        taken = 0
        for first, stop in itertools.pairwise(edges):
            while taken < len(held) and held[taken][0] <= first:
                active.append(held[taken])
                taken += 1
            active = [row for row in active if row[1] > first]
            spans = _spans(pair for _, _, kept in active for pair in kept)
            if not spans:
                continue
            if made and made[-1][1] == first and made[-1][2] == spans:
                made[-1] = (made[-1][0], stop, spans)
            else:
                made.append((first, stop, spans))
        return cls(length, tuple(made)) if made else cls()

    def __bool__(self) -> bool:
        return bool(self.rows)

    def passes(self, length: int) -> Places:
        """These places by passes of `length` records, refused where they are by passes of another."""
        if self.length == length or not self.rows:
            return self
        if self.length is not None:
            raise ValueError(f"places by passes of {self.length} records read by passes of {length}")
        return Places.of(self.rows[0][2], length)

    def union(self, other: Places) -> Places:
        """These places and `other`'s."""
        if not self or not other:
            return self or other
        length = other.length if self.length is None else self.length
        if length is None:
            return Places._made(None, (*self.rows, *other.rows))
        return Places._made(length, (*self.passes(length).rows, *other.passes(length).rows))

    def kept(self, length: int, of: int) -> Places:
        """These places, by passes of `of` records, as those of a read of the first `length` records of each
        pass: the place `pass * length + record` of each record before `length`, by passes of `length`."""
        return Places._made(length, ((first, stop, _spans((start, min(end, length)) for start, end in spans))
                                     for first, stop, spans in self.passes(of).rows))

    def above(self, place: int) -> Places:
        """These places from `place` on."""
        if self.length is None:
            return Places.of(((max(start, place), end) for start, end in self.rows[0][2]) if self else ())
        passes, record = divmod(place, self.length)
        rows: list[Row] = []
        for first, stop, spans in self.rows:
            if stop > passes + 1:
                rows.append((max(first, passes + 1), stop, spans))
            if first <= passes < stop:
                rows.append((passes, passes + 1, _spans((max(start, record), end) for start, end in spans)))
        return Places._made(self.length, rows)

    @functools.cached_property
    def _counted(self) -> tuple[list[int], list[int], list[tuple[list[int], list[int]]]]:
        """Each row's first pass, the places of the rows before each (and of them all, last), and each row's
        spans' starts beside the records a pass of the spans before each holds (and of them all, last): what
        `below` reads a place's rank off, halving, as a read draws past them once a row."""
        firsts, before, spans = [], [0], []
        for first, stop, held in self.rows:
            counted = list(itertools.accumulate((end - start for start, end in held), initial=0))
            firsts.append(first)
            before.append(before[-1] + (stop - first) * counted[-1])
            spans.append(([start for start, _ in held], counted))
        return firsts, before, spans

    def below(self, place: int) -> int:
        """How many of these places lie before `place`."""
        passes, record = (0, place) if self.length is None else divmod(place, self.length)
        firsts, before, spans = self._counted
        row = bisect.bisect_right(firsts, passes) - 1
        if row < 0:
            return 0
        first, stop, held = self.rows[row]
        if passes >= stop:
            return before[row + 1]
        starts, counted = spans[row]
        span = bisect.bisect_right(starts, record) - 1
        within = 0 if span < 0 else counted[span] + min(held[span][1], record) - held[span][0]
        return before[row] + (passes - first) * counted[-1] + within

    def __len__(self) -> int:
        return self._counted[1][-1]

    @functools.cached_property
    def _end(self) -> int:
        """The place past the last of these, 0 where there are none."""
        if not self.rows:
            return 0
        _, stop, spans = self.rows[-1]
        return spans[-1][1] if self.length is None else (stop - 1) * self.length + spans[-1][1]

    def free(self, start: int, count: int) -> int:
        """Where a read drawing past these places in order from `start` has drawn `count` places: the least
        place before which `count` places from `start` on are not among them. `y - below(y)` grows by one at
        each place not among them and by none at one, so the least `y` it grows to `count` past `start` at is
        found by halving, between `count` places on and those with every one of these past `start` beside."""
        wanted = start - self.below(start) + count
        if wanted + len(self) > self._end:
            # Past the last of them it draws every place: as many on as it wants beside all of them.
            return wanted + len(self)
        low, high = start + count, start + count + len(self) - self.below(start)
        while low < high:
            middle = (low + high) // 2
            if middle - self.below(middle) < wanted:
                low = middle + 1
            else:
                high = middle
        return low


class Skipping(grain.MapDataset):
    """`rows`, the places of a corpus from `start` on, with the places `skipped` left out, its `index`th row
    the `index`th of `rows` that is not among them: a corpus a phase of a global order continues past the
    places the run trained already (`dew.data.lowering._Build.skipped`), each counted by its rank among them,
    no place held for each."""

    def __init__(self, rows: grain.MapDataset, start: int, skipped: Places):
        super().__init__(rows)
        self._rows, self._skipped, self._start = rows, skipped, start

    def __len__(self) -> int:
        end = self._start + len(self._rows)
        return len(self._rows) - (self._skipped.below(end) - self._skipped.below(self._start))

    @overload
    def __getitem__(self, index: slice) -> grain.MapDataset: ...

    @overload
    def __getitem__(self, index: int) -> Batch: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.slice(index)
        # The place before which `index + 1` places from `start` are not skipped is the one past it.
        return self._rows[self._skipped.free(self._start, index + 1) - 1 - self._start]


def place_of(pipeline: Pipeline) -> int | None:
    """Where a corpus's chain places its records for the phases that continue it
    (`dew.data.lowering._Build.skipped`): at its first repeat, whose `index`th row is its place `index`; None
    where it repeats nothing, its places its own rows."""
    return next((index for index, stage in enumerate(pipeline.stages) if isinstance(stage, Repeat)), None)
