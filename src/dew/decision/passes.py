"""A scoring pass over rows: the shape it runs at, its rows placed in that shape's windows, and the tokens
its passes computed. A server grows a pass a row at a time (`PassPlan`), rows of any requests over one state
placed over one copy of it (`dew.decision.shared_state.joined`), and runs it as placed (`PlannedPass`), a
warm-up's and a live pass's placement alike.
"""

from __future__ import annotations

import collections
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple, overload

import jax
import numpy as np

from dew.data.packing import window_fields
from dew.data.placement import FirstFit
from dew.decision.layout import Encoded, per_question
from dew.decision.shared_state import SharedPart, joined, shared_part

if TYPE_CHECKING:
    from dew.decision.task import Decide


@dataclass(frozen=True)
class PassShape:
    """The shape of one scoring pass (`Decide.pass_shapes`): `rows` windows of `length` tokens, each
    holding whole rows packed first-fit as a run's windows hold them (`Decide.packing`), its questions in
    `questions` slots (a run's window's, `DecisionObjective.bounds`) of `options` options
    each (the budget's, None where it declares none: each pass's own, rounded up to a power of two)."""

    length: int
    rows: int
    questions: int | None
    options: int | None


@dataclass(frozen=True)
class PlannedPass[RowT](Sequence[RowT]):
    """A single placement shared by warm-up and live scoring. `windows` maps each request row to
    its window, `options` and `questions` hold the actual slot widths. An empty rank in a split
    pass runs a padded window and contributes no answer or real token."""

    rows: tuple[RowT, ...]
    shape: PassShape
    options: int
    questions: int | None
    windows: tuple[int, ...]
    leads: tuple[int, ...]
    """The row each row reads its shared part from (`dew.decision.shared_state.joined`), by its place among
    `rows`: one before it in its window, or itself where it writes its own."""
    padding: bool = False

    @overload
    def __getitem__(self, index: int) -> RowT: ...

    @overload
    def __getitem__(self, index: slice) -> tuple[RowT, ...]: ...

    def __getitem__(self, index: int | slice) -> RowT | tuple[RowT, ...]:
        return self.rows[index]

    def __len__(self) -> int:
        return len(self.rows)

    def program(self, *, width: int | None = None) -> PassShape:
        """The executable shape, including the option and question slots actually used."""
        count = self.shape.rows if width is None else width
        if self.options == self.shape.options and self.questions is None and count == self.shape.rows:
            return self.shape
        return replace(self.shape, rows=count, options=self.options,
                       questions=self.shape.questions if self.questions is None else self.questions)

    def parts(self, width: int):
        """Split only between the windows already placed. First-fit can still place a late row
        in an earlier window, so each part carries its original answer slots."""
        if width == self.shape.rows:
            yield range(len(self)), self
            return
        shape = replace(self.shape, rows=width)
        parts = [[] for _ in range(-(-self.shape.rows // width))]
        for index, window in enumerate(self.windows):
            parts[window // width].append(index)
        for indices in parts:
            # Ranks must enter every collective. A process without rows in a part computes one
            # padding row, exactly as for a short batch, and returns none of its answers.
            if indices:
                places = {index: place for place, index in enumerate(indices)}
                yield indices, PlannedPass(tuple(self.rows[i] for i in indices), shape,
                                           self.options, self.questions,
                                           tuple(self.windows[i] % width for i in indices),
                                           tuple(places[self.leads[i]] for i in indices), self.padding)
            elif jax.process_count() > 1:
                yield indices, PlannedPass(self.rows[:1], shape, self.options, self.questions, (0,), (0,),
                                           padding=True)

    def over[OtherT](self, rows: Sequence[OtherT]) -> PlannedPass[OtherT]:
        """The same pass over `rows`, its rows as another holds them (a wire row's layout)."""
        return PlannedPass(tuple(rows), self.shape, self.options, self.questions, self.windows, self.leads,
                           self.padding)


class LaidPass(NamedTuple):
    """A pass's rows as its windows hold them (`laid_pass`): each its window's, and the places among the
    pass's rows of those it asks the questions of, in order."""

    rows: list[Encoded]
    windows: list[int]
    members: list[list[int]]


def laid_pass(planned: PlannedPass[Encoded]) -> LaidPass:
    """`planned`'s rows, those over one shared part in a window as one row (`PlannedPass.leads`)."""
    members: dict[int, list[int]] = {}
    for index, lead in enumerate(planned.leads):
        members.setdefault(lead, []).append(index)
    rows = [planned.rows[lead] if len(held) == 1 else joined([planned.rows[index] for index in held])
            for lead, held in members.items()]
    return LaidPass(rows, [planned.windows[lead] for lead in members], list(members.values()))


@dataclass
class _Placing:
    """A length's first-fit placement of a pass's rows (`PassPlan`): the placement over its most windows,
    each field's room, the fields a row is counted along, and each row's window so far. A row over the
    shared part of one placed before it goes beside it where its window has room for the questions' own
    parts, the two over one copy (`dew.decision.shared_state.joined`) of at most `most` questions."""

    placement: FirstFit
    rooms: dict[str, int]
    paired: tuple[str, ...]
    most: int
    windows: list[int] = field(default_factory=list)
    leads: list[int] = field(default_factory=list)
    """The row each row reads its shared part from, itself where it writes its own (`PlannedPass.leads`)."""
    copies: dict[SharedPart, list[int]] = field(default_factory=dict)
    """The rows that write each shared part, one a copy."""
    asked: dict[int, int] = field(default_factory=dict)
    """The questions over each copy, by the row that writes it."""

    def place(self, row: Encoded, shared: SharedPart | None) -> int | None:
        """The window `row`, over the part `shared` (None for a row joined to no other), goes to, which takes
        it, or None where none has room."""
        # A row's tokens, its questions along each field of theirs, and its context's tokens.
        sizes = {name: len(row.tokens) if name == "tokens" else len(row.context or ()) if name == "context"
                 else len(row.questions) for name in self.paired}
        if shared is not None:
            own = [size - len(shared.tokens) if name == "tokens" else 0 if name == "context" else size
                   for name, size in sizes.items()]
            for lead in self.copies.get(shared, ()):
                if (self.asked[lead] + len(row.questions) <= self.most
                        and self.placement.grow(self.windows[lead], own)):
                    self.asked[lead] += len(row.questions)
                    return self._placed(self.windows[lead], lead)
        if any(size > self.rooms[name] for name, size in sizes.items()):
            return None
        window = self.placement.place(list(sizes.values()))
        if window is None:
            return None
        if shared is not None:
            self.copies.setdefault(shared, []).append(len(self.windows))
            self.asked[len(self.windows)] = len(row.questions)
        return self._placed(window, len(self.windows))

    def _placed(self, window: int, lead: int) -> int:
        self.windows.append(window)
        self.leads.append(lead)
        return window


class PassPlan:
    """Place text rows incrementally. The first viable length with enough windows wins.
    If a new row closes the pass, keep the placed prefix for `final`. Rows of any requests over one
    shared part lie over one copy of it where a window holds them (`_Placing`); not where `joins` is
    off, as a pass that stops each row on its own answers takes them (`ConfidenceExit`), a row its unit."""

    def __init__(self, decide: Decide, *, joins: bool = True):
        self.decide = decide
        self.joins = joins
        self.rows: list[Encoded] = []
        self.shared: list[SharedPart | None] = []
        self.questions = 0
        self.alive = sorted({shape.length for shape in decide.pass_shapes})
        self.placing: dict[int, _Placing] = {}
        # Where the pass cuts its rows short (`cutting`), read at the row count it was read at.
        self.cut: tuple[int, tuple[int, PassPlan] | None] | None = None

    def _placed(self, length: int) -> _Placing | None:
        """A fresh placement of the pass's rows at `length`, over its most windows and the pass's
        questions, or None where they do not all fit."""
        most = next(shape for shape in reversed(self.decide.pass_shapes) if shape.length == length)
        pack = self.decide.packing(most, self.questions)
        rooms, paired = window_fields(pack)
        placement = FirstFit([rooms[name] for name in paired], pack.bins, pack.segments)
        layout = self.decide.layout
        most = (layout.shared_state or 1) if per_question(layout) else 1
        placing = _Placing(placement, rooms, paired, most)
        held = zip(self.rows, self.shared, strict=True)
        return placing if all(placing.place(row, shared) is not None for row, shared in held) else None

    def add(self, row: Encoded) -> bool:
        """Place the row if it fits without increasing the budget."""
        questions, placing = self.questions, self.placing
        shared = shared_part(row) if self.joins else None
        if len(row.questions) > questions:
            self.questions, self.placing = len(row.questions), {}
        held = []
        for length in self.alive:
            if length < len(row.tokens):
                continue
            if length not in self.placing:
                placed = self._placed(length)
                if placed is None:
                    continue
                self.placing[length] = placed
            if self.placing[length].place(row, shared) is not None:
                held.append(length)
        if not held:
            self.questions, self.placing = questions, placing
            return False
        self.alive = held
        self.rows.append(row)
        self.shared.append(shared)
        return True

    def taken(self) -> int:
        """How many of its rows, the first by the order they were added, the pass runs now
        (`ScoringServer`): all of them, or, where they overrun the declared count below their shape's, those
        added before the first row placed past that count's windows, the rest left to a pass of its own
        shape, of fewer windows than theirs, where the two passes compute fewer tokens (each costed by its
        shape, `PassPlan.holding`). The counts are powers of 8, so a pass that overruns one by a little took
        the next count whole: a server's last pass of 512 requests held 29% of its 32 windows' tokens, a
        fifth of every pass's tokens padding (row 3330). The rows run are the first added, so each request
        keeps its rows in order, and the passes are costed as they run. One count below and one pass after,
        its windows fewer, so a pass splits once and a server's passes stay few: a rest that takes the whole
        pass's count again would only shorten its length, a pass more for each row it left, so it runs
        whole."""
        cut = self.cutting()
        return len(self.rows) if cut is None else cut[0]

    def cutting(self) -> tuple[int, PassPlan] | None:
        """Where the pass cuts its rows short (`taken`): how many of the first it runs and their own plan,
        None where it runs them all; read once for the rows it holds, which only an add that takes a row
        changes."""
        if self.cut is not None and self.cut[0] == len(self.rows):
            return self.cut[1]
        found = self._cutting()
        self.cut = len(self.rows), found
        return found

    def _cutting(self) -> tuple[int, PassPlan] | None:
        """`cutting` read afresh."""
        rows, decide = self.rows, self.decide
        if not rows or not self.alive:
            return None
        whole = self.shape()
        windows = self.placing[self.alive[0]].windows
        below = max((shape.rows for shape in decide.pass_shapes
                     if shape.length == whole.length and shape.rows < whole.rows), default=None)
        cut = next((index for index, window in enumerate(windows) if below is not None and window >= below),
                   len(rows))
        if cut in (0, len(rows)):
            return None
        prefix = PassPlan.holding(decide, rows[:cut], joins=self.joins)
        held, rest = prefix.shape(), PassPlan.holding(decide, rows[cut:], joins=self.joins).shape()
        split = held.rows * held.length + rest.rows * rest.length
        return (cut, prefix) if rest.rows < whole.rows and split < whole.rows * whole.length else None

    def final[RowT](self, rows: Sequence[RowT]) -> PlannedPass[RowT]:
        """The pass a server runs of the rows it took (`taken`, `rows` the first that many it added, as the
        server holds them), placed once (`PlannedPass`): at the plan's shape where it runs them all, else at
        the shape and in the windows the plan of those rows alone took (`cutting`), their prefix's narrower
        shape among them; asked with or without `taken` before it."""
        cut = self.cutting()
        short = None if cut is None else cut[0]
        if not self.alive or len(rows) not in (len(self.rows), short):
            raise ValueError(f"{len(rows)} rows are no pass this plan took ({len(self.rows)} it holds, "
                             f"{short} it cuts them to); a plan says which rows a pass holds "
                             "(`planned`, `taken`)")
        plan = cut[1] if cut is not None and len(rows) == cut[0] else self
        return plan.at(rows, plan.shape())

    def at[RowT](self, rows: Sequence[RowT], shape: PassShape) -> PlannedPass[RowT]:
        """The pass of `rows` (its own rows, as a caller holds them) at `shape`, of a length its rows still
        fit (`placing`): each row in the window its placement at that length took, its widths its rows'
        (`Decide._widths`)."""
        options, questions = self.decide._widths(shape, self.rows)
        placing = self.placing[shape.length]
        return PlannedPass(tuple(rows), shape, options, questions, tuple(placing.windows),
                           tuple(placing.leads))

    def shape(self) -> PassShape:
        """The pass's shape: of the shortest length that holds its rows, the fewest windows declared that
        hold them."""
        length = self.alive[0]
        used = max(self.placing[length].windows) + 1
        return next(shape for shape in self.decide.pass_shapes
                    if shape.length == length and shape.rows >= used)

    def windows(self) -> list[int]:
        """Each row's window at the pass's shape (`shape`)."""
        return list(self.placing[self.alive[0]].windows)

    @staticmethod
    def holding(decide: Decide, rows: Sequence[Encoded], *, joins: bool = True) -> PassPlan:
        """A plan of `decide`'s holding `rows`, which a plan of more rows held, so every one of them fits."""
        plan = decide.planned(joins=joins)
        for row in rows:
            plan.add(row)
        return plan


class _Passes(NamedTuple):
    """One pass shape's passes so far (`PassTokens`): how many, the windows they computed, the declared
    ones and those a mesh's devices padded them to (`RowPlan.count`), their rows' real tokens, and its
    later passes of a stopping loop by the windows each ran (`widths`, `(windows, passes)` in order: 0
    where every row had stopped, the shape's padded windows where it compacted none)."""

    passes: int = 0
    windows: int = 0
    real: int = 0
    widths: tuple[tuple[int, int], ...] = ()


@dataclass
class PassTokens:
    """Record logical tokens and the windows actually computed at each depth."""

    shapes: dict[tuple[int, int], _Passes] = field(default_factory=dict)
    """Each shape's passes by what names it, its windows and their length (`rows`, `length`): an image pass's
    question and option slots are its own collation's (`Decide._seen_pass`), which no metric names. Each a
    record of its own, replaced whole by a pass once its later passes' widths are on the host (`add`), so a
    reader on another thread reads every count of a shape at one moment (row 15917)."""

    def add(self, shape: PassShape, windows: int, rows: Sequence[Encoded | SharedPart],
            widths: np.ndarray | None = None) -> None:
        """Count a pass at `shape` over `rows`, computed in `windows` windows, its loop's later passes by
        the windows each ran (`widths`, read on the host; None where its loop stopped no rows,
        `dew.decision.walking.walked`)."""
        named = shape.rows, shape.length
        held = self.shapes.get(named, _Passes())
        looped = collections.Counter(dict(held.widths))
        looped.update(int(width) for width in (() if widths is None else widths))
        self.shapes[named] = _Passes(held.passes + 1, held.windows + windows,
                                     held.real + sum(len(row.tokens) for row in rows),
                                     tuple(sorted(looped.items())))

    @property
    def widths(self) -> dict[tuple[int, int], collections.Counter[int]]:
        """Each shape's later passes of a stopping loop by the windows each ran, where it ran any."""
        return {named: collections.Counter(dict(held.widths)) for named, held in dict(self.shapes).items()
                if held.widths}

    def metrics(self) -> dict[str, float]:
        """`served/real_token_share`, of every pass's tokens the share its rows held, and each shape's
        under `served/passes/<rows>x<length>/` beside its passes, and where its loop stopped its rows, its
        later passes by the windows each ran (`loop_width/<windows>`); none before a pass. Read from another
        thread than the engine's that adds passes, it reads one moment's shapes (a copy taken at once, each
        shape's counts one record)."""
        shapes = dict(self.shapes)
        computed = {(rows, length): held.windows * length for (rows, length), held in shapes.items()}
        if not sum(computed.values()):
            return {}
        shares = {}
        for (rows, length), held in shapes.items():
            named = f"served/passes/{rows}x{length}"
            shares.update({f"{named}/real_token_share": held.real / computed[rows, length],
                           f"{named}/passes": float(held.passes)})
            shares.update({f"{named}/loop_width/{width}": float(count) for width, count in held.widths})
        return {"served/real_token_share": sum(held.real for held in shapes.values())
                / sum(computed.values()), **shares}
