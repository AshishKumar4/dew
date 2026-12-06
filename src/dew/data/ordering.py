"""A locality order over physical shards, without materializing record permutations; a streamed read's
windowed shuffle, its windows read as the one before is given (`WindowShuffle`); and an indexed order past
the places a phase's run trained already (`Skipping`)."""

from __future__ import annotations

import bisect
import copy
import threading
from collections.abc import Mapping, Sequence
from typing import overload

import grain.python as grain
import numpy as np

from dew._records import integer, record
from dew.batch import Batch
from dew.data.dataset import Ranges
from dew.data.pipeline import Pipeline, Repeat
from dew.data.shards import Window, passed, permuted, served, shuffled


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


def _reshuffled(records: list[Batch], seed: int) -> list[Batch]:
    """`records` in Grain's window shuffle's order under `seed` (`WindowShuffleIterDataset`'s: each place's
    record at its place in `index_shuffle`'s permutation, four rounds, `shuffled`)."""
    return [records[permuted(place, len(records) - 1, seed)] for place in range(len(records))]


class _WindowShuffled(grain.DatasetIterator[Batch]):
    """Grain's window shuffle (`grain.experimental.WindowShuffleIterDataset`: its permutation, `_reshuffled`,
    and the state it saves, the parent's state at its window's start, the window's index and the position
    in it, so a checkpoint of either restores in the other), over Grain's public iterator, each window after
    the first read as the one before is given, a record of it for each record given (`_read_ahead`);
    Grain's own reads a window whole as its first record is asked (row 15461: this subclassed its private
    iterator). Over the public base it states no element spec and carries none of Grain's private per-stage
    timing decorators, so Grain's pipeline statistics read it as a stage of its own, untimed."""

    def __init__(self, parent: grain.DatasetIterator[Batch], *, window: int, seed: int):
        super().__init__(parent)
        self._rows: grain.DatasetIterator[Batch] = parent
        self._window_size, self._global_seed = window, seed
        # Grain's own position: the window's index, the records it gave of it, the records it holds still
        # (given from its last), the parent's state at its start, and whether the parent ended within it.
        self._window_index = 0
        self._pos_in_window = 0
        self._window: list[Batch] = []
        self._parent_window_start_iter_state = self._rows.get_state()
        self._parent_exhausted = False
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
        return served(self._rows, self._window_size)

    def _read_ahead(self, count: int) -> None:
        while count > 0 and not self._ended:
            try:
                self._ahead.append(next(self._rows))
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
        self._window = _reshuffled(records, self._global_seed + self._window_index)
        self._next = None if self._ended else self._rows.get_state()

    def _place(self, given: int) -> int:
        """The place in the served window of the record it gives `given`th: Grain's (`_reshuffled`'s list of
        the window's places by `index_shuffle`, given from its last), drawn alone."""
        held = self._served.held if self._served is not None else 0
        return shuffled(held - 1 - given, held - 1, self._global_seed + self._window_index)

    def __next__(self) -> Batch:
        while True:
            if self._served is not None:
                if self._pos_in_window < self._served.held:
                    # Its record read by index first: its position moves on once it is read.
                    given = self._served[self._place(self._pos_in_window)]
                    return self._stepped(given, last=self._pos_in_window + 1 == self._served.held)
                # A window served by index given whole: its parent stands past its records, none read.
                passed(self._rows, self._served)
                self._served = None
            elif self._window:
                given = self._window.pop()
                self._stepped(given, last=not self._window)
                if self._next is not None:
                    self._read_ahead(1)
                return given
            if self._parent_exhausted:
                raise StopIteration
            # The next window, started where the parent stands, as Grain starts one.
            self._parent_window_start_iter_state = self._rows.get_state()
            self._fill_and_shuffle_window()
            self._pos_in_window = 0
            if not (self._served.held if self._served is not None else self._window):
                raise StopIteration

    def _stepped(self, given: Batch, *, last: bool) -> Batch:
        """`given`, the window's next record, its position moved on, Grain's way: the window's index past it
        as its `last` record is given."""
        self._pos_in_window += 1
        if last:
            self._window_index += 1
        return given

    def get_state(self) -> Mapping[str, object]:
        return {"parent_window_start_state": copy.deepcopy(self._parent_window_start_iter_state),
                "window_index": self._window_index, "pos_in_window": self._pos_in_window}

    def __str__(self) -> str:
        return "WindowShuffleDatasetIterator"

    def set_state(self, state: Mapping[str, object]) -> None:
        self._ended, self._ahead, self._next = False, [], None
        # Grain's own restore: its window filled again from its start (`_fill_and_shuffle_window`), the
        # records it gave dropped; a served one gives on from its position (`_place`).
        self._parent_window_start_iter_state = copy.deepcopy(
            record(state["parent_window_start_state"], "parent_window_start_state"))
        self._rows.set_state(self._parent_window_start_iter_state)
        self._window_index = integer(state["window_index"], "window_index")
        self._pos_in_window = integer(state["pos_in_window"], "pos_in_window")
        self._parent_exhausted = False
        self._fill_and_shuffle_window()
        for _ in range(min(self._pos_in_window, len(self._window))):
            self._window.pop()


class Skipping(grain.MapDataset):
    """`rows` with the places `skipped` (sorted) left out, its `index`th row the `index`th of `rows` that
    is not among them: a corpus a phase of a global order continues past the places the run trained already
    (`dew.data.lowering._Build.skipped`)."""

    def __init__(self, rows: grain.MapDataset, skipped: Sequence[int]):
        super().__init__(rows)
        self._rows, self._skipped = rows, skipped

    def __len__(self) -> int:
        return len(self._rows) - bisect.bisect_left(self._skipped, len(self._rows))

    @overload
    def __getitem__(self, index: slice) -> grain.MapDataset: ...

    @overload
    def __getitem__(self, index: int) -> Batch: ...

    def __getitem__(self, index):
        if isinstance(index, slice):
            return self.slice(index)
        # The least place with `index` places before it not skipped: the fixed point of counting the skipped
        # places up to it, which no skipped place is.
        place = index
        while (moved := index + bisect.bisect_right(self._skipped, place)) != place:
            place = moved
        return self._rows[place]


def place_of(pipeline: Pipeline) -> int | None:
    """Where a corpus's chain places its records for the phases that continue it
    (`dew.data.lowering._Build.skipped`): at its first repeat, whose `index`th row is its place `index`; None
    where it repeats nothing, its places its own rows."""
    return next((index for index, stage in enumerate(pipeline.stages) if isinstance(stage, Repeat)), None)
