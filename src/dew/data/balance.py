"""A packed read's rows dealt among a step's microbatches by their attention work (`WorkBalance`).

Rows packed to one length hold one row's matmul work each, and attention work that grows with the square of
each document's length: a row of one long document holds many times a row of many short ones. Every data
parallel rank runs a step's microbatches together, so a rank whose rows hold the long documents holds the
others at each microbatch's collectives. Over a window of `steps` steps' rows, the rows are ranked by their
work (`row_work`) and cut into strata a microbatch's rows each; each step takes one stratum a microbatch,
opposite strata paired across its microbatches, so every rank's rows in a microbatch are of one stratum, and
each row goes to the place its microbatch reads it from (`dew.training.compiler.loop_passes`: a share's
row `r * split + m` is microbatch `m`'s). A window is read whole before its first row is given, the next
read a row for each row given; its state is where its parent stood at its start, the window's count and the
rows given of it, so a resume reads the window again and gives on from where it stood."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence

import grain.python as pygrain
import numpy as np

from dew._records import integer, record
from dew.batch import Batch
from dew.data.dataset import IndexedRows
from dew.data.ordering import read_ahead
from dew.data.pipeline import TOKEN_FIELDS, Pack, PackedLayout, Pipeline, WorkBalance


def work_field(balance: WorkBalance, pipeline: Pipeline) -> str:
    """The field a balanced batch reads its rows' work along (`WorkBalance.field`): the one it names, else
    the first token field of the last pack before the batch, or of the packed source's, else the default."""
    if balance.field is not None:
        return balance.field
    packs = [stage for stage in pipeline.stages[:pipeline.batch_at] if isinstance(stage, Pack)]
    if packs:
        return packs[-1].fields[0]
    if isinstance(pipeline.source, PackedLayout):
        return pipeline.source.packed_layout()[0].fields[0]
    return TOKEN_FIELDS[0]


def dealt(rows: int, balance: WorkBalance | None) -> int:
    """`rows`, a share's rows a step, which a balance deals evenly among its microbatches."""
    if balance is not None and rows % balance.split:
        raise ValueError(f"a balance deals a share's {rows} rows a step among {balance.split} microbatches "
                         "evenly; give a batch whose share splits so")
    return rows


def row_work(row: Batch, field: str) -> int:
    """`row`'s attention work: the sum of its documents' squared lengths along `field`, read off its segment
    ids (`{field}_segment_ids`, 0 a padding slot); its whole length squared where it names no documents."""
    ids = row.get(f"{field}_segment_ids")
    if ids is None:
        return int(np.size(row[field])) ** 2
    ids = np.asarray(ids).reshape(-1)
    lengths = np.bincount(ids[ids > 0]).astype(np.int64)
    return int(lengths @ lengths)


def balanced_order(works: Sequence[int], batch: int, balance: WorkBalance, window: int, *,
                   shares: int = 1) -> list[int]:
    """The places of a window's rows (each of `works`) in the order they are given: each step's `batch`
    rows (over `shares` shares, each taking every `shares`-th) dealt among the step's `balance.split`
    microbatches, a stratum of like work a microbatch, alike on every share. The window's `window`th draw
    (by `balance.seed`) orders its steps and each step's microbatches; its rows past its last whole step
    keep their order."""
    split = balance.split
    micro = batch // split
    steps = len(works) // batch
    whole = steps * batch
    ranked = sorted(range(whole), key=lambda place: (works[place], place))
    strata = [ranked[at:at + micro] for at in range(0, whole, micro)]
    draws = np.random.default_rng([balance.seed & 0xFFFFFFFF, window])
    order = []
    for step in map(int, draws.permutation(steps)):
        # A step's microbatch m takes the m-th split of strata at the step's place, odd ones counted from the
        # far end, so a step pairs light strata with heavy ones and every step's work is alike.
        taken = [strata[part * steps + (step if part % 2 == 0 else steps - 1 - step)]
                 for part in range(split)]
        taken = [taken[slot] for slot in map(int, draws.permutation(split))]
        # The step's rows by place: a share's row r is microbatch r % split's; across shares, the global row
        # g is share g % shares's row g // shares.
        dealt = [0] * batch
        for part, stratum in enumerate(taken):
            for rank, place in enumerate(stratum):
                local, share = divmod(rank, shares)
                dealt[(local * split + part) * shares + share] = place
        order.extend(dealt)
    return order + list(range(whole, len(works)))


class WorkBalanced(pygrain.IterDataset[Batch]):
    """A stream of a share's rows, each window of `balance.steps` steps of `batch` rows given in its balanced
    order (`balanced_order`), each row's work read along `field`; over `shares` shares where the stream is
    the whole read's (an elastic read's, each share keeping every `shares`-th row)."""

    def __init__(self, parent: pygrain.IterDataset[Batch], balance: WorkBalance, batch: int, field: str, *,
                 shares: int = 1):
        super().__init__(parent)
        self._rows, self._balance, self._batch = parent, balance, batch
        self._field, self._shares = field, shares

    def __iter__(self) -> pygrain.DatasetIterator[Batch]:
        return _WorkBalancedIterator(self._rows.__iter__(), self._balance, self._batch, self._field,
                                     self._shares)


class _WorkBalancedIterator(pygrain.DatasetIterator[Batch]):
    def __init__(self, parent: pygrain.DatasetIterator[Batch], balance: WorkBalance, batch: int, field: str,
                 shares: int):
        super().__init__(parent)
        self._rows: pygrain.DatasetIterator[Batch] = parent
        self._balance, self._batch, self._field, self._shares = balance, batch, field, shares
        self._size = balance.steps * batch
        # Where the parent stood at the window's start, the window's count, and the rows given of it.
        self._start: Mapping[str, object] = parent.get_state()
        self._window_index = 0
        self._given = 0
        self._window: list[Batch] = []
        # The next window's start, once this one is read whole (None where the parent ended in it), and the
        # rows read of it, one a row given.
        self._following: Mapping[str, object] | None = None
        self._ahead: list[Batch] = []
        self._ended = self._exhausted = False

    def _fill(self) -> None:
        """The window from its start, its rows read whole (those read ahead first) and put in order."""
        if not self._ended:
            self._ended = read_ahead(self._rows, self._ahead, self._size - len(self._ahead))
        rows, self._ahead = self._ahead, []
        self._following = None if self._ended else self._rows.get_state()
        works = [row_work(row, self._field) for row in rows]
        order = balanced_order(works, self._batch, self._balance, self._window_index, shares=self._shares)
        self._window = [rows[place] for place in order]

    def __next__(self) -> Batch:
        if not self._window:
            if self._exhausted:
                raise StopIteration
            self._fill()
            if not self._window:
                self._exhausted = True
                raise StopIteration
        given = self._window[self._given]
        self._given += 1
        if self._following is not None and not self._ended:
            self._ended = read_ahead(self._rows, self._ahead, 1)
        if self._given == len(self._window):
            # The window given whole: the next starts where it ended, none where the parent ended in it.
            self._exhausted = self._following is None
            self._start = self._rows.get_state() if self._following is None else self._following
            self._window, self._given = [], 0
            self._window_index += 1
        return given

    def get_state(self) -> Mapping[str, object]:
        return {"parent": copy.deepcopy(self._start), "window": self._window_index, "given": self._given}

    def set_state(self, state: Mapping[str, object]) -> None:
        self._start = copy.deepcopy(record(state["parent"], "a balanced window's start"))
        self._rows.set_state(self._start)
        self._window_index = integer(state["window"], "a balanced window's count")
        self._given = integer(state["given"], "the rows given of a balanced window")
        self._window, self._ahead, self._following = [], [], None
        self._ended = self._exhausted = False
        if self._given:
            # The window read again from its start, given on from where it stood.
            self._fill()

    def close(self) -> None:
        self._rows.close()


class WorkBalancedRows[Item](IndexedRows[Item]):
    """A global order's `given` items, each block of `balance.steps` steps of `batch` rows (over `shares`
    shares, each cutting every `shares`-th) given in the balanced order of the `rows` at their places
    (`balanced_order`), each row's work read along `field`: the order's rows themselves, or a twin of their
    draws a phase continuing a corpus reads (`dew.data.compile._drawn_order`). A block's order is made as an
    item of it is first asked and kept while its items are asked, so no read holds more than one block's.
    Each step's rows are one set at any count of shares, so a run resumed at another count trains them."""

    def __init__(self, given: pygrain.MapDataset, rows: pygrain.MapDataset, balance: WorkBalance, batch: int,
                 field: str, *, shares: int = 1):
        super().__init__(given)
        self._given, self._rows, self._balance, self._batch = given, rows, balance, batch
        self._field, self._shares = field, shares
        self._size = balance.steps * batch
        self._block: tuple[int, list[int]] | None = None

    def __len__(self) -> int:
        return len(self._given)

    def record(self, index: int) -> Item | None:
        block, place = divmod(index, self._size)
        if self._block is None or self._block[0] != block:
            start = block * self._size
            held = range(start, min(start + self._size, len(self._rows)))
            # A row the read drops (None) holds no work.
            works = [0 if (row := self._rows[at]) is None else row_work(row, self._field) for at in held]
            self._block = block, balanced_order(works, self._batch, self._balance, block, shares=self._shares)
        return self._given[block * self._size + self._block[1][place]]
