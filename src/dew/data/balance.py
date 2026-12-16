"""A packed read's rows dealt among a step's row shards by their attention work (`WorkBalance`).

Rows packed to one length hold one row's matmul work each, and attention work that grows with the square of
each document's length: a row of one long document holds many times a row of many short ones. Every data
parallel rank runs a step's microbatches together, so a rank whose rows hold the long documents holds the
others at each microbatch's collectives. A device's microbatch `m` of a step run in `split` is every row of
the device's own whose place among them is `m` modulo `split` (`dew.training.distributed.microbatch`), so
where the rows at each place hold like work on every device, every microbatch does, whatever the split.
Over a window of `steps` steps' rows, ranked by their work (`row_work`), each step takes one row of each
`steps` of like rank, so the window's steps hold like work; each step's rows, ranked again, are cut into
strata of one row a row shard (`DataPartition.row_multiple` of each share), the lightest at each device's
first place, each stratum's rows dealt among the shards by the window's draw. A window is read whole
before its first row is given, the next read a row for each row given, and its position saved, as a window
shuffle's (`dew.data.ordering.Windowed`): where its parent stood at its start, the window's count and the
rows given of it, so a resume reads the window again and gives on from where it stood."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar

import grain.python as pygrain
import numpy as np

from dew.batch import Batch
from dew.data.analysis import _written
from dew.data.completion import Completed, Numbered, released_in_place
from dew.data.dataset import DataPartition, IndexedRows
from dew.data.ordering import Windowed, WindowOrder
from dew.data.pipeline import TOKEN_FIELDS, Pack, PackedLayout, Pipeline, WorkBalance
from dew.layout import token_fields, token_layout

if TYPE_CHECKING:
    from dew.data.lowering import _Build


def work_field(balance: WorkBalance, pipeline: Pipeline) -> str:
    """The field a balanced batch reads its rows' work along (`WorkBalance.field`): the one it names, else
    the first token field of the last pack before the batch (a memory read's held one among them), or of the
    packed source's, else the default."""
    if balance.field is not None:
        return balance.field
    # A memory read's packs among the stages it ran as it held its rows (`_written`).
    packs = [stage for stage in _written(pipeline.source, pipeline.stages[:pipeline.batch_at])
             if isinstance(stage, Pack)]
    if packs:
        return packs[-1].fields[0]
    if isinstance(pipeline.source, PackedLayout):
        return pipeline.source.packed_layout()[0].fields[0]
    return TOKEN_FIELDS[0]


def row_work(row: Batch, field: str) -> int:
    """`row`'s attention work: the sum of its documents' squared lengths in real tokens along `field`, read
    through its token layout as the decoder reads it (`dew.layout.token_layout`: the row's `Coordinates`, a
    laid row's, else its flat validity and segment ids), segment 0 and invalid slots no document's; its real
    tokens squared where it names no documents, every slot real where nothing marks one invalid."""
    valid, segments = token_layout(token_fields(row, field), xp=np)
    if segments is None:
        real = np.size(row[field]) if valid is None else int(np.count_nonzero(valid))
        return int(real) ** 2
    held = segments if valid is None else np.where(valid, segments, 0)
    ids = np.asarray(held).reshape(-1)
    lengths = np.bincount(ids[ids > 0]).astype(np.int64)
    return int(lengths @ lengths)


def balanced_order(works: Sequence[int], batch: int, balance: WorkBalance, window: int, *, shares: int = 1,
                   shards: int = 1) -> list[int]:
    """The places of a window's rows (each of `works`) in the order they are given: each step's `batch`
    rows over `shares` shares (each taking every `shares`-th) and `shards` row shards a share (each taking
    its consecutive rows), at each place on a row shard a stratum of like work, alike on every shard. The
    window's steps take one row of each `balance.steps` of like rank, so every step's work is alike and
    each step holds one set of rows at any count of shares or shards; the window's `window`th draw (by
    `balance.seed`) orders its steps and deals each stratum's rows among the shards. Its rows past its last
    whole step keep their order."""
    steps = len(works) // batch
    whole, spread = steps * batch, shares * shards
    ranked = sorted(range(whole), key=lambda place: (works[place], place))
    draws = np.random.default_rng([balance.seed & 0xFFFFFFFF, window])
    order = []
    for step in map(int, draws.permutation(steps)):
        # Each `steps` rows of like rank give the step one, odd ones counted from the far end, so a step
        # pairs light rows with heavy ones and every step's work is alike: its rows, by rank.
        held = [ranked[at + (step if at // steps % 2 == 0 else steps - 1 - step)]
                for at in range(0, whole, steps)]
        # A stratum of `spread` like rows at each place on a shard, dealt among the shards by the draw; the
        # step's row of share `share`'s row shard `shard` at place `at` is its share's row
        # `shard * places + at`, the step's row `(shard * places + at) * shares + share`.
        places = batch // spread
        dealt = [0] * batch
        for at in range(places):
            stratum = held[at * spread:(at + 1) * spread]
            for slot, place in zip(map(int, draws.permutation(spread)), stratum, strict=True):
                shard, share = divmod(slot, shares)
                dealt[(shard * places + at) * shares + share] = place
        order.extend(dealt)
    return order + list(range(whole, len(works)))


@dataclasses.dataclass(frozen=True)
class Balanced(WindowOrder):
    """A balance's window order (`dew.data.ordering.WindowOrder`): each window of `balance.steps` steps of
    `batch` rows given in its balanced order (`balanced_order`), each row's work read along `field`, over
    `shares` shares of `shards` row shards each; it reads its windows whole, as it orders them by what their
    rows hold."""

    balance: WorkBalance
    batch: int
    field: str
    shares: int = 1
    shards: int = 1
    size: int = dataclasses.field(init=False)
    name: ClassVar[str] = "WorkBalancedDatasetIterator"

    def __post_init__(self) -> None:
        object.__setattr__(self, "size", self.balance.steps * self.batch)

    def given(self, records: list[Batch], window: int) -> list[Batch]:
        works = [row_work(row, self.field) for row in records]
        return [records[place] for place in balanced_order(works, self.batch, self.balance, window,
                                                            shares=self.shares, shards=self.shards)]


class WorkBalanced(pygrain.IterDataset[Batch]):
    """A stream of a share's rows, each window of `balance.steps` steps of `batch` rows given in its balanced
    order (`Balanced`) over the share's `shards` row shards, each row's work read along `field`; over
    `shares` shares where the stream is the whole read's (an elastic read's, each share keeping every
    `shares`-th row). Its windows are read and its position saved as a window shuffle's
    (`dew.data.ordering.Windowed`)."""

    def __init__(self, parent: pygrain.IterDataset[Batch], balance: WorkBalance, batch: int, field: str, *,
                 shares: int = 1, shards: int = 1):
        super().__init__(parent)
        self._rows, self._order = parent, Balanced(balance, batch, field, shares, shards)

    def __iter__(self) -> Windowed:
        return Windowed(self._rows.__iter__(), self._order)


class WorkBalancedRows[Item](IndexedRows[Item]):
    """A global order's `given` items, each block of `balance.steps` steps of `batch` rows (over `shares`
    shares, each cutting every `shares`-th, of `shards` row shards each) given in the balanced order of the
    `rows` at their places (`balanced_order`), each row's work read along `field`: the order's rows
    themselves, or a twin of their draws a phase continuing a corpus reads (`dew.data.compile._drawn_order`).
    A block's order is made as an item of it is first asked and kept while its items are asked, so no read
    holds more than one block's. Each step's rows are one set at any count of shares or shards, so a run
    resumed at another count trains them."""

    def __init__(self, given: pygrain.MapDataset, rows: pygrain.MapDataset, balance: WorkBalance, batch: int,
                 field: str, *, shares: int = 1, shards: int = 1):
        super().__init__(given)
        self._given, self._rows, self._balance, self._batch = given, rows, balance, batch
        self._field, self._shares, self._shards = field, shares, shards
        self._size = balance.steps * batch
        self._block: tuple[int, list[int]] | None = None

    def __len__(self) -> int:
        return len(self._given)

    def record(self, index: int) -> Item | None:
        block, place = divmod(index, self._size)
        # One snapshot of a block's order: loading threads ask items of other blocks at once.
        dealt = self._block
        if dealt is None or dealt[0] != block:
            start = block * self._size
            held = range(start, min(start + self._size, len(self._rows)))
            # A row the read drops (None) holds no work.
            works = [0 if (row := self._rows[at]) is None else row_work(row, self._field) for at in held]
            dealt = block, balanced_order(works, self._batch, self._balance, block, shares=self._shares,
                                          shards=self._shards)
            self._block = dealt
        return self._given[block * self._size + dealt[1][place]]


def streamed(build: _Build, rows: pygrain.IterDataset, pipeline: Pipeline, partition: DataPartition,
             over: DataPartition | None) -> pygrain.IterDataset:
    """A training stream's `rows`, dealt among each step's row shards by their work where its batch says how
    (`BatchStage.balance`), before they are counted as delivered: its share's batch of them a step
    (`partition`'s) over its row shards, or an elastic read's whole order's over the shares and row shards
    of its readers' partition (`over`). Each count of the examples its rows carry is released once its every
    row is given where the held decision says (`_Build.held`, `dew.data.completion`), as a shuffle's is."""
    batching = pipeline.fixed_batch
    balance = batching.balance
    assert balance is not None, "a balanced read's batch states its balance"
    batch, field = partition.rows(batching.size), work_field(balance, pipeline)
    shares, shards = (1, partition.row_multiple) if over is None else (over.count, over.row_multiple)
    if (hold := build.held(pipeline, pipeline.batch_at)) is None:
        return WorkBalanced(rows, balance, batch, field, shares=shares, shards=shards)
    units = Numbered(rows, reach=build.holding(pipeline, pipeline.batch_at, hold, apart=False).reach)
    return Completed(WorkBalanced(units, balance, batch, field, shares=shares, shards=shards))


def ordered(build: _Build, rows: pygrain.MapDataset, pipeline: Pipeline, partition: DataPartition
            ) -> pygrain.MapDataset:
    """A global order's `rows`, balanced whole by block before it is cut into shares, each share's rows dealt
    among its row shards as it cuts them (`WorkBalancedRows`): each step one set of rows at any count of
    readers, and a resume seeks into its batches as the run read them. The examples whose rows the balance
    deals out of their order are credited where their last is drawn, in place (`released_in_place`)."""
    stage = pipeline.fixed_batch
    balance = stage.balance
    assert balance is not None, "a balanced order's batch states its balance"
    field = work_field(balance, pipeline)

    def order(given: pygrain.MapDataset) -> pygrain.MapDataset:
        return WorkBalancedRows(given, rows, balance, stage.size, field, shares=partition.count,
                                shards=partition.row_multiple)

    hold = build.held(pipeline, pipeline.batch_at)
    if hold is None:
        return order(rows)
    return released_in_place(rows, order, build.holding(pipeline, pipeline.batch_at, hold, apart=True),
                             block=balance.steps * stage.size)
