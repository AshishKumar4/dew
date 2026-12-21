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

import bisect
import dataclasses
import functools
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal

import grain.experimental as gx
import grain.python as pygrain
import numpy as np

from dew._records import JSON, integer, record
from dew.batch import EXAMPLES_CONSUMED, VALID_ROWS, Batch
from dew.data.analysis import _written
from dew.data.completion import ROWS, Completed, Numbered, evenly, released_in_place
from dew.data.dataset import DataPartition, IndexedRows
from dew.data.ordering import Placed, Windowed, WindowOrder
from dew.data.pipeline import (
    CONSUMED,
    TOKEN_FIELDS,
    Native,
    Pack,
    PackedLayout,
    Pipeline,
    Shuffle,
    WorkBalance,
)
from dew.data.staging import Stage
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


def shares_held(position: bytes, count: int) -> bytes:
    """`position` with each plan it holds of a read balancing among microbatches (`WorkBalance.split`) that a
    Dew saved before plans stated the count of shares it was read over (`plan.BALANCE_SHARES`) stating
    `count`, the shares the processes of the checkpoint holding it read over, through every envelope a read
    writes (`_position.replanned`: a global order's, its phases', an elastic read's, a ramp's read's, a read
    of phases' own reader's), and a read of phases' finished phases' identities read by it
    (`_position.shares_proven`): the evidence a resume over another count is refused by (rows 17560, 17627);
    any other plan as it is."""
    from dew import _position
    from dew._records import record
    from dew.data.plan import BALANCE_SHARES, described_order

    def stated(plan: Mapping[str, object]) -> Mapping[str, object]:
        derived = record(plan.get("derived", {}), "saved derived order")
        if BALANCE_SHARES in derived or not _splits(described_order(record(plan, "saved data plan"))):
            return plan
        return {**plan, "derived": {**derived, BALANCE_SHARES: str(count)}}

    return _position.shares_proven(_position.replanned(position, stated), count)


def _splits(order: JSON) -> bool:
    """Whether a saved order's description (`dew.data.plan.Plan.order`, `dew.data.plan.described_order`)
    balances its batch among microbatches (`WorkBalance.split`)."""
    match order:
        case {"balance": {"split": int()}}:
            return True
        case dict():
            return any(_splits(value) for value in order.values())
        case list():
            return any(_splits(value) for value in order)
    return False


def dealt_legacy(batch: int, shares: int, balance: WorkBalance) -> None:
    """Refuse a step's `batch` rows over `shares` shares a balance dealing among `balance.split` microbatches
    (`WorkBalance.split`) deals no whole stratum to: each share's rows a whole count of its microbatches."""
    if balance.split is not None and batch % (shares * balance.split):
        raise ValueError(f"a balance deals a step's {batch} rows over {shares} share(s) among "
                         f"{balance.split} microbatches a share evenly; give a batch whose shares split so")


def dealing(balance: WorkBalance, batch: int, ramp: tuple[Stage, ...] = ()) -> Dealing:
    """Where `balance`'s windows of `batch` rows a step fall (`Dealing`): where a ramp's steps place them, or,
    a balance dealing among microbatches (`WorkBalance.split`), over the read's whole batch whatever a ramp
    steps, as it dealt them before it dealt by row shard."""
    return Dealing(balance.steps, batch, () if balance.split is not None else ramp)


def _microbatch_order(works: Sequence[int], batch: int, balance: WorkBalance, window: int, split: int, *,
                      shares: int) -> list[int]:
    """`balanced_order` of a balance dealing among `split` microbatches (`WorkBalance.split`), as it dealt
    before it dealt by row shard: each step's `batch` rows (over `shares` shares, each taking every
    `shares`-th) dealt among its microbatches, a stratum of like work a microbatch, alike on every share."""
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


def resolved_dealing(rules: Mapping[str, object]) -> str:
    """Resolved balance dealing rule from a plan's `rules` mapping (`WorkBalance.LEGACY_DEALING` for
    saved legacy checkpoints, else `WorkBalance.DEALING`; row 19267)."""
    if rules.get("balance") == WorkBalance.LEGACY_DEALING:
        return WorkBalance.LEGACY_DEALING
    return WorkBalance.DEALING


def prior_dealings(phase: int, dealings: Mapping[int, str]) -> tuple[str, ...]:
    """Per-phase resolved balance dealing tuple for phases `[0, phase)` (row 19267)."""
    return tuple(dealings.get(index, WorkBalance.DEALING) for index in range(phase))


def carried_dealings(saved: Mapping[str, object], phase: int, alike: Callable[[int, Mapping], bool]
                     ) -> tuple[dict[str, list], dict[int, str]]:
    """The plans and balance dealings of the phases before `phase` a restart carries (row 19276): each phase's
    plan of a saved position's (`saved`, its plan record) that `alike` admits, dealt by the rule it was drawn
    by (`resolved_dealing`), so a later phase continuing a corpus they share reads it as the run did; any
    other phase none, dealt by the run's own rule. The plans ride the restart's position, its own phase
    planless."""
    plans = saved.get("phases") if "phases" in saved else [saved]
    plans = plans if isinstance(plans, list) else []
    carried: list[Mapping | None] = []
    dealings: dict[int, str] = {}
    for index in range(phase):
        plan = plans[index] if index < len(plans) else None
        if (isinstance(plan, Mapping) and isinstance(rules := plan.get("rules"), Mapping)
                and alike(index, plan)):
            dealings[index] = resolved_dealing(rules)
            carried.append(plan)
        else:
            carried.append(None)
    return {"phases": [*carried, None]}, dealings


def plan_dealing(plan: Mapping[str, object]) -> str:
    """The balance dealing a saved plan's rules state (`resolved_dealing`)."""
    return resolved_dealing(record(plan.get("rules", {}), "saved data plan rules"))


def matched_dealings(saved: bytes, phase: int,
                     read_alike: Callable[[list[str], int, int | None, int | None], Mapping[int, str] | None]
                     ) -> dict[int, str]:
    """The dealings of the phases before `phase` a step-phases position `saved` completed, matched by their
    identities there (`read_alike`, `StepPhases._read_alike`); none where they read otherwise (row 19276)."""
    import json

    from dew import _position
    from dew._records import record
    from dew.data.plan import saved_identity, saved_version

    place = _position.phased(record(record(json.loads(saved), "saved phases' position").get(
        _position.STEP_PHASES), "saved phases' position"))
    own = None if place.position is None else _position.saved_plan(place.position)
    matched = read_alike([saved_identity(held) for held in place.identities], min(phase, place.phase),
                         None if own is None else saved_version(own), place.shares)
    return {} if matched is None else dict(matched)


def saved_phase_dealings(
    plan: Mapping[str, object] | None, completed: int, *, unread: bool
) -> dict[int, str]:
    """Per-phase resolved balance dealing rules carried by a saved `PhasedStream` plan (row 19267)."""
    if plan is None:
        return {}
    plans = plan.get("phases") if "phases" in plan else [plan]
    if not isinstance(plans, list):
        return {}
    covered = plans[:completed] if unread else plans
    return {
        index: resolved_dealing(rules)
        for index, phase_plan in enumerate(covered)
        if isinstance(phase_plan, Mapping) and isinstance(rules := phase_plan.get("rules"), Mapping)
    }


def match_completed_dealings(
    saved: Sequence[str], phase: int, identity: Callable[[int, str], str],
    version: int | None, shares: int | None,
) -> dict[int, str] | None:
    """Match saved completed-phase identities (`saved[:phase]`) under one `(version, unstated, published)`
    form, admitting historical `WorkBalance.LEGACY_DEALING` per phase and returning each completed phase's
    matched dealing rule, or None on mismatch (row 19267)."""
    from dew.data.plan import PLAN_VERSIONS, PUBLISHED_FORMS, described_under, shares_unstated

    if len(saved) < phase:
        return None

    def match_form(unstated: int | None) -> dict[int, str] | None:
        with shares_unstated(unstated):
            for form in PUBLISHED_FORMS:
                with form():
                    resolved: dict[int, str] = {}
                    for index in range(phase):
                        target = saved[index]
                        if target == identity(index, WorkBalance.DEALING):
                            resolved[index] = WorkBalance.DEALING
                        elif target == identity(index, WorkBalance.LEGACY_DEALING):
                            resolved[index] = WorkBalance.LEGACY_DEALING
                        else:
                            break
                    else:
                        return resolved
        return None

    with described_under(PLAN_VERSIONS[-1] if version is None else version):
        matched = match_form(None)
        return matched if matched is not None or shares is None else match_form(shares)


def balanced_order(works: Sequence[int], batch: int, balance: WorkBalance, window: int, *, shares: int = 1,
                   shards: int = 1, dealing: str = WorkBalance.DEALING) -> list[int]:
    """The places of a window's rows (each of `works`) in the order they are given: each step's `batch`
    rows over `shares` shares (each taking every `shares`-th) and `shards` row shards a share (each taking
    its consecutive rows), at each place on a row shard a stratum of like work, alike on every shard. New
    runs (`WorkBalance.DEALING`) deal one contiguous block of `batch` like-ranked rows per step cut into
    contiguous strata across the shards (row 18905); resumed checkpoints saved under
    `WorkBalance.LEGACY_DEALING` (`'row-shard-strata'`) replay their original `steps`-strided order across
    any count of shares or shards (row 19267). Its rows past its last whole step keep their order. A balance
    dealing among microbatches deals as it did then (`_microbatch_order`)."""
    if balance.split is not None:
        return _microbatch_order(works, batch, balance, window, balance.split, shares=shares)
    steps = len(works) // batch
    whole, spread = steps * batch, shares * shards
    ranked = sorted(range(whole), key=lambda place: (works[place], place))
    draws = np.random.default_rng([balance.seed & 0xFFFFFFFF, window])
    order = []
    places = batch // spread
    for step in map(int, draws.permutation(steps)):
        if dealing == WorkBalance.LEGACY_DEALING:
            held = [ranked[at + (step if at // steps % 2 == 0 else steps - 1 - step)]
                    for at in range(0, whole, steps)]
        else:
            held = ranked[step * batch:(step + 1) * batch]
        dealt = [0] * batch
        for at in range(places):
            stratum = held[at * spread:(at + 1) * spread]
            for slot, place in zip(map(int, draws.permutation(spread)), stratum, strict=True):
                shard, share = divmod(slot, shares)
                dealt[(shard * places + at) * shares + share] = place
        order.extend(dealt)
    return order + list(range(whole, len(works)))


@dataclasses.dataclass(frozen=True)
class Dealing:
    """Where a balance's windows fall in the order it deals (`balanced_order`): from each stage's first record
    (`ramp`, a batch ramp's stages in the order's records, `dew.data.dataset.DataPartition.ramp`; the read's
    own `batch` from its first where none), windows of `steps` steps of the stage's batch, a stage's last
    holding the steps left of it. Each step a ramped run takes is then a step the balance dealt, its rows one
    set over any shares or row shards, so a position the run saves at any step resumes over any (rows 17112,
    17113: the balance dealt the run's batch, which a ramp's smaller steps cut part way)."""

    steps: int
    batch: int
    ramp: tuple[Stage, ...] = ()

    @functools.cached_property
    def _stages(self) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        """Each stage's first record, its batch and its first window's number."""
        stages = self.ramp or (Stage(self.batch, 0),)
        starts, batches, numbers, number = [], [], [], 0
        for stage, after in zip(stages, (*stages[1:], None), strict=True):
            starts.append(stage.records)
            batches.append(stage.batch)
            numbers.append(number)
            if after is not None:
                number += -(-(after.records - stage.records) // (self.steps * stage.batch))
        return tuple(starts), tuple(batches), tuple(numbers)

    def window(self, number: int) -> tuple[int, int, int]:
        """The `number`th window's first record, the records it holds and the batch each of its steps
        takes."""
        starts, batches, numbers = self._stages
        at = bisect.bisect_right(numbers, number) - 1
        start = starts[at] + (number - numbers[at]) * self.steps * batches[at]
        size = self.steps * batches[at]
        return start, size if at + 1 == len(starts) else min(size, starts[at + 1] - start), batches[at]

    def holding(self, index: int) -> int:
        """The number of the window holding the order's record `index`."""
        starts, batches, numbers = self._stages
        at = bisect.bisect_right(starts, index) - 1
        return numbers[at] + (index - starts[at]) // (self.steps * batches[at])

    def block(self, index: int) -> tuple[int, int]:
        """The first record and the records of the window holding record `index`
        (`dew.data.completion.Blocks`)."""
        start, size, _ = self.window(self.holding(index))
        return start, size


@dataclasses.dataclass(frozen=True)
class Balanced(WindowOrder):
    """A balance's window order (`dew.data.ordering.WindowOrder`): each window of `balance.steps` steps where
    `dealing` places it given in its balanced order (`balanced_order`), each row's work read along `field`,
    over `shares` shares of `shards` row shards each; it reads its windows whole, as it orders them by what
    their rows hold."""

    balance: WorkBalance
    dealing: Dealing
    field: str
    shares: int = 1
    shards: int = 1
    dealing_rule: str = WorkBalance.DEALING
    name: ClassVar[str] = "WorkBalancedDatasetIterator"

    def sized(self, window: int) -> int:
        return self.dealing.window(window)[1]

    def given(self, records: list[Batch], window: int) -> list[Batch]:
        works = [row_work(row, self.field) for row in records]
        batch = self.dealing.window(window)[2]
        return [records[place] for place in balanced_order(works, batch, self.balance, window,
                                                            shares=self.shares, shards=self.shards,
                                                            dealing=self.dealing_rule)]


class WorkBalanced(pygrain.IterDataset[Batch]):
    """A stream of a share's rows, each window of `balance.steps` steps where `dealing` places it given in its
    balanced order (`Balanced`) over the share's `shards` row shards, each row's work read along `field`;
    over `shares` shares where the stream is the whole read's (an elastic read's, each share keeping every
    `shares`-th row). Its windows are read and its position saved as a window shuffle's
    (`dew.data.ordering.Windowed`)."""

    def __init__(self, parent: pygrain.IterDataset[Batch], balance: WorkBalance, dealing: Dealing, field: str,
                 *, shares: int = 1, shards: int = 1, dealing_rule: str = WorkBalance.DEALING):
        super().__init__(parent)
        self._rows, self._order = parent, Balanced(balance, dealing, field, shares, shards, dealing_rule)

    def __iter__(self) -> Windowed:
        return Windowed(self._rows.__iter__(), self._order)


class WorkBalancedRows[Item](Placed[Item]):
    """A global order's `given` items, each window of `balance.steps` steps where `dealing` places it (over
    `shares` shares, each cutting every `shares`-th, of `shards` row shards each) given in the balanced order
    of the `rows` at their places (`balanced_order`), each row's work read along `field`: the order's rows
    themselves, or a twin of their draws a phase continuing a corpus reads (`dew.data.compile._drawn_order`).
    A window's order is made as an item of it is first asked and kept while its items are asked, so no read
    holds more than one window's. Each step's rows are one set at any count of shares or shards, so a run
    resumed at another count trains them."""

    def __init__(self, given: pygrain.MapDataset, rows: pygrain.MapDataset, balance: WorkBalance,
                 dealing: Dealing, field: str, *, shares: int = 1, shards: int = 1,
                 dealing_rule: str = WorkBalance.DEALING):
        super().__init__(given)
        self._given, self._rows, self._balance, self._dealing = given, rows, balance, dealing
        self._field, self._shares, self._shards = field, shares, shards
        self._dealing_rule = dealing_rule
        self._window: tuple[int, int, list[int]] | None = None

    def __len__(self) -> int:
        return len(self._given)

    def placed(self, index: int) -> int:
        number = self._dealing.holding(index)
        # One snapshot of a window's order: loading threads ask items of other windows at once.
        dealt = self._window
        if dealt is None or dealt[0] != number:
            start, size, batch = self._dealing.window(number)
            held = range(start, min(start + size, len(self._rows)))
            # A row the read drops (None) holds no work.
            works = [0 if (row := self._rows[at]) is None else row_work(row, self._field) for at in held]
            dealt = number, start, balanced_order(works, batch, self._balance, number,
                                                  shares=self._shares, shards=self._shards,
                                                  dealing=self._dealing_rule)
            self._window = dealt
        _, start, order = dealt
        return start + order[index - start]


type Repeats = Literal["marked", "kept", "untrained"]
"""How a filled batch's repeats stand among its items (`Filled`): the read's own rows each saying whether it
is real (`VALID_ROWS`, "marked"), a repeat consuming nothing; a twin's rows, which deal as the read's do, as
they are ("kept"); a twin's places, a repeat none ("untrained"), for a repeat trains no place of its
corpus."""


class Filled(IndexedRows[Batch]):
    """`rows` in batches of `size`, the short last one filled out with repeats of its own rows as the read
    fills a short batch (`dew.data.dataset.FilledBatch`, `dew.batch.padded_rows`), so each batch the stages
    after the batch deliver holds `size` rows wherever they deliver it (`Delivered`), its repeats standing as
    `repeats` says."""

    def __init__(self, rows: pygrain.MapDataset, size: int, *, repeats: Repeats):
        super().__init__(rows)
        self._rows, self._size, self._repeats = rows, size, repeats
        self._whole, self._tail = divmod(len(rows), size)

    def __len__(self) -> int:
        return (self._whole + bool(self._tail)) * self._size

    def record(self, index: int) -> Batch | None:
        # A raw index past the rows' length reads the epoch it stands in, as its parent wraps them.
        epoch, local = divmod(index, len(self))
        batch, place = divmod(local, self._size)
        held = self._size if batch < self._whole else self._tail
        row = self._rows[epoch * len(self._rows) + batch * self._size + place % held]
        if row is None or self._repeats == "kept":
            return row
        if self._repeats == "untrained":
            return row if place < held else None
        return marked(row, real=place < held)


def marked(row: Batch, *, real: bool) -> Batch:
    """`row` saying whether it is real (`VALID_ROWS`), as a filled batch's rows say (`FilledBatch`): a repeat
    filling a short batch out consumes, refuses and draws nothing, its private counts none
    (`dew.data.completion.ROWS`) and its batch column's none, and a row already marked a repeat stays one."""
    real = real and bool(np.all(row.get(VALID_ROWS, True)))
    repeat = not real and CONSUMED in row
    counted = ROWS.on(row, 0, 0, {}, (), counted=False, drawing=False) if repeat else row
    held = {**counted, VALID_ROWS: np.asarray(real)}
    if not real and EXAMPLES_CONSUMED in row:
        held[EXAMPLES_CONSUMED] = np.zeros_like(np.asarray(row[EXAMPLES_CONSUMED]))
    return held


@dataclasses.dataclass(frozen=True)
class _Filled(pygrain.MapTransform):
    """A stream's batch of rows (a list, `_delivered_stream`) of `size` rows, a short one filled out with
    repeats of its own as `Filled` fills one, every row marked (`marked`)."""

    size: int

    def map(self, element: list[Batch]) -> list[Batch]:
        held = len(element)
        return [marked(element[place % held], real=place < held) for place in range(self.size)]


class Delivered[Item](Placed[Item]):
    """`rows`, whole batches of `size` (`Filled`), in the order the stages after their batch deliver them,
    row by row: `order`, each delivered batch's place among the batches `rows` make (a shuffle's, a slice's,
    a take's, a repeat's draws of them), as many rows as its batches hold, without end where it has none. A
    balance a ramp's steps deal reads its rows so (`delivered`)."""

    def __init__(self, rows: pygrain.MapDataset, order: pygrain.MapDataset, size: int):
        super().__init__([rows, order])
        self._rows, self._order, self._size = rows, order, size

    def __len__(self) -> int:
        batches = len(self._order)
        return sys.maxsize if batches == sys.maxsize else batches * self._size

    def placed(self, index: int) -> int:
        slot, place = divmod(index, self._size)
        return int(np.asarray(self._order[slot])) * self._size + place


DELIVERED = "batches-delivered"
"""How a ramped balance whose batches a stage after them moves deals its rows (`derived.balance_order`): in
the order its batches are delivered, whole batches each, a short one filled (`delivered`), its positions
those of that order and of the reads that make it."""


def dealt_after(pipeline: Pipeline, *, ramped: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The stages written after `pipeline`'s balanced batch, split where its balance deals its rows, each
    side in its written order (docs/design/data.md, the `balance` rule): those that move the read's
    batches before it deals them, where a batch ramp's steps, which it deals out of those batches, cut
    them (`ramped`, `delivered`); and those that run on the batches it deals, at their places in its
    order, every other one: unramped, every stage after the batch, a stage moving batches moving the
    dealt ones. One plan, which the indexed read (`delivered`) and the elastic read
    (`_delivered_stream`, `dew.data.lowering._Build.elastic_batches`) both run."""
    from dew.data.lowering import _MOVES

    after = pipeline.after_batch
    balance = pipeline.fixed_batch.balance
    # A balance dealing among microbatches deals the read's own batches, as it did before ramps dealt it.
    moving = tuple(at for at in after if ramped and balance is not None and balance.split is None
                   and isinstance(pipeline.stages[at], _MOVES))
    return moving, tuple(at for at in after if at not in moving)


def delivers(pipeline: Pipeline) -> bool:
    """Whether a ramped read of `pipeline` deals its balance in its batches' delivery order, whole batches
    each, a short one filled (`delivered`): a balanced batch some stage after moves (`dealt_after`)."""
    return bool(dealt_after(pipeline, ramped=True)[0])


def _delivered_as(rows: pygrain.MapDataset, *, order: pygrain.MapDataset, size: int) -> pygrain.MapDataset:
    return Delivered(rows, order, size)


def delivered(build: _Build, rows: pygrain.MapDataset, pipeline: Pipeline, partition: DataPartition,
              size: int, *, counted: bool = True, repeats: Repeats | None = None
              ) -> tuple[pygrain.MapDataset, tuple[int, ...]]:
    """A global order's `rows` in the order the stages after its batch of `size` deliver them (`Delivered`),
    where a batch ramp's steps, which a balance deals, cut them (`DataPartition.ramp`): the places the stages
    that move its batches (`_MOVES`) draw over their numbers, a short last batch filled as the read fills one
    (`Filled`, its repeats as `repeats` says: marked where `counted`, the read's own rows, else kept), each
    rows' counts held where the stage holds
    a batch's (`dew.data.completion`, a row at a time, over the batches a window draws; none where not
    `counted`); and the stages after the batch left to run on the batches the balance deals, in their
    written order (`dealt_after`). With no ramp, or no stage that moves the batches, `rows` as they are,
    every stage after the batch left to run on the dealt batches."""
    placing, dealt = dealt_after(pipeline, ramped=bool(partition.ramp))
    if not placing:
        return rows, dealt
    if len(rows) != sys.maxsize and len(rows) % size:
        # A short last batch dropped where the batch drops it, else filled as the read fills one.
        drop = pipeline.fixed_batch.drop_remainder
        kind: Repeats = repeats or ("marked" if counted else "kept")
        rows = rows[: len(rows) // size * size] if drop else Filled(rows, size, repeats=kind)
    for at in placing:
        # The batches' numbers: as many as the rows make, or, where they never end, an order of them that
        # never does either.
        batches = pygrain.MapDataset.range(sys.maxsize if len(rows) == sys.maxsize else len(rows) // size)
        order = build.placed(batches, pipeline, partition, (at,), counted=False)
        stage = pipeline.stages[at]
        window = stage.window if isinstance(stage, Shuffle) else None
        hold = build.held(pipeline, at) if counted and isinstance(stage, Shuffle) else None
        if hold is None:
            rows = Delivered(rows, order, size)
        else:
            blocks = evenly(None if window is None else window * size)
            placing_order = functools.partial(_delivered_as, order=order, size=size)
            rows = released_in_place(rows, placing_order, hold, ROWS, blocks=blocks)
    return rows, dealt


class _WholeBatches(pygrain.IterDataset[list[Batch]]):
    """A stream's whole batches of `size` rows (`_delivered_stream`), handed on as they come. One cursor at
    the boundary the stages moving the batches read: its own, tagged (`BATCHES_TAG`), its batches' position
    beside the tag as Grain nests a parent's, restored by them unchanged, whatever fields their stages add
    as they read (row 17477: a Grain stage's field added after its first read refused the position); or one
    an earlier Dew published there untagged, its batches' own as it stands, or that of a read that gave their
    rows on and batched them again at that size (Grain's flat map of the batches under a batch of its rows,
    `LEGACY`: where the batches stood before the one it handed last and that batch's rows it handed, all or
    none), told apart by the live batches' iterators' own fields down their flat maps' parents (`_legacy`),
    never a key's name alone, which the batches' may hold too (row 17393: that position was refused). That
    reads only where Dew's and Grain's own iterators write every field it compares (`owned`): a chain's own
    Grain stage before the batch (`Pipeline.grain`) may write a flat map's fields, or add one as it reads,
    so an untagged position of a flat map's fields there is ambiguous, refused as no position this Dew can
    read rather than moved on a guess (row 17497)."""

    def __init__(self, parent: pygrain.IterDataset[list[Batch]], size: int, *, owned: bool):
        super().__init__(parent)
        self._batches, self._size, self._owned = parent, size, owned

    def __iter__(self) -> pygrain.DatasetIterator[list[Batch]]:
        return _WholeBatchesIterator(self._batches.__iter__(), self._size, owned=self._owned)


BATCHES_TAG = "dew.delivered_batches"
"""The tag of the delivered batches' own position (`_WholeBatches`), beside their batches' under `parent`."""

LEGACY = frozenset({"parent", "next_index_in_buffer"})
"""The fields of the position a read that batched the delivered batches' rows again published (Grain's flat
map's), untagged."""


def _fields(state: Mapping[str, object], depth: int) -> list[frozenset[str]]:
    """The fields of a Grain iterator's position and, down its `parent` (Grain's field for the iterator it
    reads), of each under it, `depth` of them at most (one at least)."""
    parent = state.get("parent")
    deeper = _fields(parent, depth - 1) if depth > 1 and isinstance(parent, Mapping) else []
    return [frozenset(state), *deeper]


def _spine(state: Mapping[str, object]) -> list[frozenset[str]]:
    """The fields of a Grain iterator's position and, down its `parent`, of each under a flat map's
    (`LEGACY`), through the first that is no flat map's, never past it."""
    parent = state.get("parent")
    if frozenset(state) == LEGACY and isinstance(parent, Mapping):
        return [LEGACY, *_spine(parent)]
    return [frozenset(state)]


def _legacy(state: Mapping[str, object], spine: list[frozenset[str]]) -> bool:
    """Whether `state`, an untagged position at the delivered batches, is the flat map's (`LEGACY`) around the
    batches' own, `spine` the fields of their position as the live read opened them (`_spine`): its fields
    `LEGACY`'s, then, down its parent, the batches' own iterators' as the spine's through the first that is
    no flat map's (a batches' position that is a flat map's, its fields `LEGACY`'s too, told apart there),
    never deeper, where a stage's fields may grow as it reads."""
    return _fields(state, len(spine) + 1) == [LEGACY, *spine]


class _WholeBatchesIterator(pygrain.DatasetIterator[list[Batch]]):
    def __init__(self, parent: pygrain.DatasetIterator[list[Batch]], size: int, *, owned: bool):
        super().__init__(parent)
        self._batches, self._size = parent, size
        # The fields of the batches' position as the read opened them, which an untagged position is told by
        # (`_legacy`), where the boundary owns them; none where a stage of the chain's own may write them.
        self._opened = _spine(parent.get_state()) if owned else None

    def __next__(self) -> list[Batch]:
        return next(self._batches)

    def get_state(self) -> Mapping[str, object]:
        return {"parent": self._batches.get_state(), BATCHES_TAG: 1}

    def set_state(self, state: Mapping[str, object]) -> None:
        parent = state.get("parent")
        if BATCHES_TAG in state:
            if not (set(state) == {"parent", BATCHES_TAG} and state[BATCHES_TAG] == 1
                    and isinstance(parent, Mapping)):
                raise ValueError("the saved position at this read's delivered batches is no position of "
                                 "them; resume it with the chain that saved it")
            self._batches.set_state(parent)
            return
        if set(state) == LEGACY and self._opened is None:
            raise ValueError("the saved position at this read's delivered batches holds a flat map's fields, "
                             "which a read that batched their rows again published around them and a Grain "
                             "stage of the chain's own may write as its own: this Dew cannot tell which; "
                             "resume it with the Dew that wrote it")
        if self._opened is None or not _legacy(state, self._opened):
            # An earlier Dew's position of the batches' own, untagged: theirs to restore.
            self._batches.set_state(state)
            return
        assert isinstance(parent, Mapping)
        handed = integer(state["next_index_in_buffer"], "the rows of a delivered batch handed on")
        if handed not in (0, self._size):
            raise ValueError(f"a delivered batch of {self._size} rows is handed on whole or not at all, and "
                             f"the saved position handed {handed} of its rows")
        self._batches.set_state(parent)
        if handed:
            # The batch handed last, read again past (none where the batches ended there).
            next(self._batches, None)

    def close(self) -> None:
        self._batches.close()


@dataclasses.dataclass(frozen=True)
class _Rows(gx.FlatMapTransform):
    """A chunk of a stream's rows (a list, `_delivered_stream`) given row by row again."""

    max_fan_out: int

    def flat_map(self, element: list[Batch]) -> list[Batch]:
        return element


def _delivered_stream(build: _Build, rows: pygrain.IterDataset, pipeline: Pipeline, over: DataPartition,
                      size: int) -> pygrain.IterDataset:
    """An elastic read's whole order of `rows` as `delivered`'s, a stream: batches of `size` rows, a short
    last one dropped where the batch drops it, else filled as the read fills one, every row marked
    (`_Filled`), each batch kept whole through every stage after the batch that moves its batches
    (`dealt_after`), in their order, then given row by row; each rows' counts held a row at a time where the
    last stage that holds a batch's does (`Completed`)."""
    from dew.data.lowering import _as_iter

    drop = pipeline.fixed_batch.drop_remainder
    placing, _ = dealt_after(pipeline, ramped=True)
    batched = _as_iter(rows, build.loading).batch(size, drop_remainder=drop, batch_fn=list)
    # Whole batches, so the batches the stages move hold their rows, and their marks, wherever they go.
    placed = batched if drop else batched.map(_Filled(size))
    holds = [build.held(pipeline, at) for at in placing if isinstance(pipeline.stages[at], Shuffle)]
    hold = next((held for held in reversed(holds) if held is not None), None)
    if hold is not None:
        # Each row numbered before its batch moves, so the counts it carries release where it is given.
        numbered = Numbered(gx.FlatMapIterDataset(placed, _Rows(size)), reach=hold.reach)
        placed = numbered.batch(size, batch_fn=list)
    else:
        # Every field the boundary reads of an earlier Dew's position Dew's or Grain's own where no Grain
        # stage of the chain's own runs before its batch (`Native`, `Pipeline.grain`).
        owned = not any(isinstance(stage, Native) for stage in pipeline.stages[:pipeline.batch_at])
        placed = _WholeBatches(placed, size, owned=owned)
    for at in placing:
        placed = build.stage(placed, pipeline.stages[at], pipeline, over, at, counted=False)
    rows = gx.FlatMapIterDataset(_as_iter(placed, build.loading), _Rows(size))
    return rows if hold is None else Completed(rows, ROWS)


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
    if balance.split is not None:
        # Dealt among a share's microbatches, as before row shards were.
        dealt_legacy(batch, shares, balance)
        shards = 1
    # An elastic read deals its whole order, which a batch ramp steps (`DataPartition.ramp`), in the order its
    # batches are delivered (`delivered`); no ramp reads a share's own stream.
    dealt = dealing(balance, batch, () if over is None else over.ramp)
    if over is not None and over.ramp and delivers(pipeline):
        rows = _delivered_stream(build, rows, pipeline, over, batching.size)
    if (hold := build.held(pipeline, pipeline.batch_at)) is None:
        return WorkBalanced(rows, balance, dealt, field, shares=shares, shards=shards,
                            dealing_rule=build.balance_dealing)
    units = Numbered(rows, reach=build.holding(pipeline, pipeline.batch_at, hold, apart=False).reach)
    return Completed(WorkBalanced(units, balance, dealt, field, shares=shares, shards=shards,
                                  dealing_rule=build.balance_dealing))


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
    dealt_legacy(stage.size, partition.count, balance)

    def order(given: pygrain.MapDataset) -> pygrain.MapDataset:
        return dealt_rows(given, rows, balance, field, partition, stage.size,
                          dealing_rule=build.balance_dealing)

    hold = build.held(pipeline, pipeline.batch_at)
    if hold is None:
        return order(rows)
    return released_in_place(rows, order, build.holding(pipeline, pipeline.batch_at, hold, apart=True),
                             blocks=dealing(balance, stage.size, partition.ramp).block)


def dealt_rows(given: pygrain.MapDataset, rows: pygrain.MapDataset, balance: WorkBalance, field: str,
               partition: DataPartition, size: int, *, dealing_rule: str = WorkBalance.DEALING
               ) -> WorkBalancedRows:
    """A global order's `given` rows balanced whole by block of `rows`' work in batches of `size`, as
    `partition`'s readers cut them (`WorkBalancedRows`): each window where the steps its ramp takes of the
    order place it (`dealing`), each share's rows dealt among its row shards, or among its microbatches
    (`WorkBalance.split`). The one dealing a read of the order (`ordered`) and its twin of draws
    (`dew.data.compile._drawn_order`) take (row 17633: the twin dealt the rows as one share would)."""
    shards = 1 if balance.split is not None else partition.row_multiple
    return WorkBalancedRows(given, rows, balance, dealing(balance, size, partition.ramp), field,
                            shares=partition.count, shards=shards, dealing_rule=dealing_rule)
