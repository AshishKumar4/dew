"""The orders an elastic read's loading workers read its inputs in (`dew.data.lowering._Build.handed`),
the same whatever their count: by index (`_InputOrder`) or as a stream (`_StreamOrder`), each worker taking
the groups of a batch's count of inputs its slice names, which Grain's interleave of the workers hands on in
turn."""

from __future__ import annotations

import collections
import itertools
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import grain.python as pygrain

from dew._records import integer, record
from dew.batch import Batch
from dew.data.dataset import IndexedRows
from dew.data.mixing import DRAWN_START, PASS, STREAM_AT, drawn_start, passed
from dew.data.ordering import PassRows
from dew.data.storage import MIRRORS, carried_mirrors

if TYPE_CHECKING:
    from dew.data.handoff import Packet

class Positioned(NamedTuple):
    """A worker's group of an elastic stream's inputs (`handoff.Packet`), with the stream's position past
    it, which the reading process resumes from once it has taken the group whole."""

    packet: Packet
    position: Mapping[str, object]


type Grouping = Callable[[], Callable[[Sequence], Packet]]
"""What makes a worker's group of inputs one element (`handoff._Grouped`): called once a read opens."""


class _Gathered(IndexedRows["Packet"]):
    """`rows`' inputs from `start` on in groups of `size` consecutive ones, each gathered by index and
    grouped (`grouping`), the last group the inputs that remain: Grain's batch of a map, which a Grain
    step that drops inputs (a filter's, read as None) refuses to follow, read input by input. An endless
    order, which Grain's repeat states as `sys.maxsize` inputs, holds as many groups as that counts."""

    def __init__(self, rows: pygrain.MapDataset, start: int, size: int,
                 grouping: Callable[[Sequence], Packet]):
        super().__init__(rows)
        self._rows, self._start, self._size, self._grouping = rows, start, size, grouping
        self._groups = -(-max(len(rows) - start, 0) // size)

    def __len__(self) -> int:
        return self._groups

    def record(self, index: int) -> Packet:
        first = self._start + index * self._size
        last = min(first + self._size, len(self._rows))
        return self._grouping([self._rows[at] for at in range(first, last)])

    def __str__(self) -> str:
        return f"_Gathered(start={self._start}, size={self._size})"


DEALING = "input-order-groups"
"""The `dealing` rule a plan records where its loading workers read its inputs in their order (`_InputOrder`,
`dew.data.lowering._Build.in_order`): consecutive groups dealt to the workers in turn and handed on in
turn. A behaviour change of it is a new value (docs/design/data.md, the rules)."""


class _InputOrder(pygrain.IterDataset):
    """An elastic read's indexed rows read in its loading workers (`_Build.handed`), in the inputs'
    order whatever their count: groups of `size` consecutive inputs (`handoff._Grouped`), group k read by
    worker k mod W, which Grain's interleave of the workers hands on in turn, so group after group
    in order. Its position is the input its next group begins at, so a resume opens its workers
    there (`rows[next:]`) on any count, and the pass of the inputs it reads (`PASS`, `PassRows`), which a
    repeat reading each pass as its own moves on (`dew.data.mixing.rewound`), or, inputs that never end, none
    (`dew.data.mixing.ENDLESS`); `size` is the chain's batch, the same on every topology, so a flat map over
    it (`_Ungrouped`) finds the group it was inside where it left it."""

    def __init__(self, rows: pygrain.MapDataset, size: int,
                 read: Callable[[pygrain.MapDataset], pygrain.IterDataset], grouping: Grouping):
        super().__init__([])
        self.rows, self.size, self.read, self.grouping = rows, size, read, grouping

    def __iter__(self) -> pygrain.DatasetIterator:
        return _InputOrderIterator(self)


class _InputOrderIterator(pygrain.DatasetIterator):
    def __init__(self, ordered: _InputOrder):
        super().__init__()
        self._ordered, self._next, self._pass, self._reads = ordered, 0, 0, None

    def _opened(self) -> pygrain.DatasetIterator:
        if self._reads is None:
            ordered = self._ordered
            # Each group a dataset element of its own, so the workers' slices of them, every W-th,
            # interleave back into the inputs' order.
            passed = PassRows(ordered.rows, self._pass)
            groups = _Gathered(passed, self._next, ordered.size, ordered.grouping())
            self._reads = iter(ordered.read(groups))
            self._reads.start_prefetch()
        return self._reads

    def __next__(self) -> Batch:
        group = next(self._opened())
        self._next += self._ordered.size
        return group

    def get_state(self) -> Mapping[str, object]:
        # Beside the next input, what its workers' mirrors did, which their positions carry (row 4339).
        endless = len(self._ordered.rows) == sys.maxsize
        return {"next_input": self._next, **passed(self._pass, endless=endless),
                MIRRORS: _workers_mirrors(self._reads)}

    def set_state(self, state: Mapping[str, object]) -> None:
        self.close()
        self._next = integer(state["next_input"], "elastic read's next input")
        self._pass = integer(state.get(PASS, 0), "a pass of indexed rows")

    def close(self) -> None:
        if self._reads is not None:
            self._reads.close()
            self._reads = None


def _workers_mirrors(reads: pygrain.DatasetIterator | None) -> dict[str, dict[str, float]]:
    """The mirror counters an elastic read's open loading workers' positions carry (`carried_mirrors`),
    which its own position, its input's alone, keeps beside it for the run's metrics."""
    return {} if reads is None else carried_mirrors(reads.get_state())


class _StreamOrder(pygrain.IterDataset):
    """An elastic read's streamed rows read in its loading workers (`_Build.handed`), in the stream's order
    whatever their count, as `_InputOrder` reads indexed ones: every worker reads the whole stream and keeps
    the groups of `size` consecutive rows its slice names (`_Kept`), group k in worker k mod W, which
    Grain's interleave of the workers hands on in turn, and the reading process takes each group's records
    and markers apart (`ungrouped`). Its position is the stream's own before the group it is reading, which
    each group carries after it (`_Kept`), and the rows it has taken past it: a resume opens every worker's
    stream there, on any count, and passes them, so none rereads what it read. A group taken whole moves
    the position past it, so the stream's counters in it (a shard's chunks), which a read in workers
    states through its workers' positions, count every row handed on at each group's end; within a group
    they hold the rows before it, as a worker's groups' counters do in any read in workers
    (`_Build.handed`). Without workers (`alone`) each row is a group, so they count each row as it is
    handed on, but for the group a resume stopped inside, read whole as workers group it, so the rows it
    had taken mean the same on every count (row 1896). A repeat's rewind to the stream's start carries on the
    counts its draws marks hold (`dew.data.mixing.DRAWN_START`), where its read `carries` them
    (`dew.data.plan.NATIVE_DRAWS`), and the stream opens afresh otherwise, as a Dew before it read."""

    def __init__(self, rows: pygrain.IterDataset, size: int,
                 read: Callable[[pygrain.IterDataset], pygrain.IterDataset], grouping: Grouping,
                 ungrouped: Callable[[Packet], Sequence], *, alone: bool = False, carries: bool = False):
        super().__init__([])
        self.rows, self.size, self.read, self.grouping, self.ungrouped = rows, size, read, grouping, ungrouped
        self.alone, self.carries = alone, carries

    def __iter__(self) -> pygrain.DatasetIterator:
        return _StreamOrderIterator(self)


class _StreamOrderIterator(pygrain.DatasetIterator):
    def __init__(self, ordered: _StreamOrder):
        super().__init__()
        self._ordered, self._reads = ordered, None
        self._position: Mapping[str, object] | None = None
        self._after: Mapping[str, object] | None = None
        # The rows handed on past `_position` (`_taken`), those of them a resume has still to pass (`_skip`),
        # and the length of the group being read.
        self._taken, self._skip, self._length = 0, 0, 0
        self._pending: collections.deque = collections.deque()

    def _opened(self) -> pygrain.DatasetIterator:
        if self._reads is None:
            ordered = self._ordered
            # Read alone, each row is a group, but for the group a resume stopped inside, read whole as a
            # batch's count of rows, as every count of workers groups it: its rows taken are counted in
            # its order of markers and records (`ungrouped`).
            opening = ordered.size if self._skip else 1
            self._reads = iter(ordered.read(_Kept(ordered.rows, 1 if ordered.alone else ordered.size,
                                                  self._position, ordered.grouping,
                                                  opening if ordered.alone else None)))
            self._reads.start_prefetch()
        return self._reads

    def _read(self) -> None:
        """The next group's rows pending, and those of them a resume has passed already taken off."""
        positioned = next(self._opened())
        self._after = record(positioned.position, "an elastic stream's position")
        self._pending.extend(self._ordered.ungrouped(positioned.packet))
        self._length = len(self._pending)
        while self._skip and self._pending:
            self._pending.popleft()
            self._skip -= 1

    def _passed(self) -> None:
        """A group taken whole: the position past it, its counters with it (`_Kept`)."""
        self._position, self._taken = self._after, self._taken - self._length

    def __next__(self):
        while not self._pending:
            self._read()
            if not self._pending:
                self._passed()
        element = self._pending.popleft()
        self._taken += 1
        if not self._pending:
            self._passed()
        return element

    def get_state(self) -> Mapping[str, object]:
        return {STREAM_AT: self._position, "taken": self._taken, MIRRORS: _workers_mirrors(self._reads)}

    def set_state(self, state: Mapping[str, object]) -> None:
        self.close()
        position = state[STREAM_AT]
        held = None if position is None else record(position, "elastic stream's position")
        # Its draws' counts carried to its start where its read carries them, and it opens afresh otherwise.
        dropped = held is not None and DRAWN_START in held and not self._ordered.carries
        self._position = None if dropped else held
        self._taken = self._skip = integer(state["taken"], "elastic stream's taken rows")
        self._pending.clear()

    def close(self) -> None:
        if self._reads is not None:
            self._reads.close()
            self._reads = None


class _Kept(pygrain.IterDataset):
    """The groups of `size` consecutive rows of the stream `rows` that one loading worker keeps
    (`_StreamOrder`): every group whose number is its slice's (`set_slice`, which stops here, so Grain never
    deals the stream's shards between the workers), from the stream's `position` where given, the first
    `opening` rows long, each grouped (`handoff._Grouped`) with the stream's position after it."""

    def __init__(self, rows: pygrain.IterDataset, size: int, position: Mapping[str, object] | None,
                 grouping: Grouping, opening: int | None = None):
        super().__init__([])
        self.rows, self.size, self.position, self.grouping = rows, size, position, grouping
        self.opening = size if opening is None else opening
        self.first, self.step = 0, 1

    def set_slice(self, selection: slice, sequential_slice: bool = False) -> None:
        del sequential_slice
        self.first, self.step = selection.start or 0, selection.step or 1

    def __iter__(self) -> pygrain.DatasetIterator:
        return _KeptIterator(self)


class _KeptIterator(pygrain.DatasetIterator):
    def __init__(self, kept: _Kept):
        super().__init__()
        self._kept, self._number, self._grouped = kept, 0, kept.grouping()
        self._rows = kept.rows.__iter__()
        if kept.position is not None:
            self._rows.set_state(drawn_start(kept.position, self._rows.get_state))

    def __next__(self) -> Positioned:
        kept = self._kept
        while True:
            rows = itertools.islice(self._rows, kept.opening if self._number == 0 else kept.size)
            if self._number % kept.step == kept.first:
                group = list(rows)
                if not group:
                    raise StopIteration
                self._number += 1
                return Positioned(self._grouped(group), self._rows.get_state())
            next(rows)  # An empty skipped group ends this worker too.
            collections.deque(rows, maxlen=0)
            self._number += 1

    def get_state(self) -> Mapping[str, object]:
        return {"group": self._number, "rows": self._rows.get_state()}

    def set_state(self, state: Mapping[str, object]) -> None:
        self._number = integer(state["group"], "a kept stream's group")
        self._rows.set_state(record(state["rows"], "a kept stream's rows"))

    def close(self) -> None:
        self._rows.close()
