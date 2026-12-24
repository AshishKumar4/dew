"""What sizes a server's steps come in: the rows a step runs, the slots it reads of each, the tokens of a
block it feeds one, and the prompt pieces an admitting step takes, each rounded to a bucket so a server
compiles a handful of programs. Arithmetic over the numbers its processes agree on before each step
(`dew.inference.serving.Server.step`), so every process comes to the same sizes; which of them are compiled
is `dew.inference.serving_programs.Programs`'s, and which rows a step takes the server's."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from collections.abc import Collection, Iterable, Mapping, Sequence

import numpy as np
from flax import linen as nn

from dew.inference.serving_caches import SHARED_PAGES_FROM
from dew.inference.serving_kernel import AdmittedSize, Held, Piece, Placement
from dew.inference.serving_moves import held_by_all
from dew.inference.serving_room import Waiting
from dew.inference.serving_rows import (NextPiece, PagedRows, Row, Rows, admission_counts, admitted_writes,
                                        call_writes)
from dew.inference.tasks import shape_bucket
from dew.nn.protocols import WorksBySlot
from dew.sampling.strategies import opening_acceptance

LEAST_PIECE = 64
"""The narrowest width an admission's pieces are padded to, the least of `shape_bucket`'s a server takes."""


def reads_to_reach(model: nn.Module, rows: Rows) -> bool:
    """Whether a step of `model`'s computes less at a shorter reach (`Dense.reach`): a pool's rows read
    through their tables' first pages, and a dense row's where some layer's work runs over every slot it is
    handed (`MixerBase.works_by_slot`: an indexer's scores, a latent's expansion); a dense cache of keys alone
    reads each row to its cursor whatever its reach. A row drawing speculative blocks reaches the block its
    call writes (`StepSizes.written`)."""
    return isinstance(rows, PagedRows) or (
        isinstance(model, WorksBySlot) and model.works_by_slot(drafting=rows.placement.plan is not None))


@dataclasses.dataclass
class StepSizes:
    """The sizes of one server's steps."""

    rows: Rows
    capacity: int
    """The cache slots of a row."""
    share: int
    """The rows a step admits to each group of slots at most."""
    decode_steps: int
    """The iterations a decoding call runs (`iterations`)."""
    reaches: bool
    """Whether a step computes less at a shorter reach (`reads_to_reach`)."""
    apart: bool
    """Whether the prompts prefill on a mesh of their own."""
    group: int
    """The slots of each group."""
    repeatable: bool = False
    """Whether a step reads and runs what its rows take by the requests of its batch alone
    (`Server.from_task`), an admitting one every row, each size compiled as a step first needs it, none behind
    the steps: else a step waits on no compile where a compiled one holds its rows, and its prompts run padded
    or cut to that one (`stand_in`), so the same requests run other widths once more has compiled."""

    @property
    def whole(self) -> Held:
        """What the step that holds any row reads and runs: every slot of every row, fed the plan's whole
        block."""
        return Held(self.capacity, self.block, self.group)

    def run(self, highest: int) -> int:
        """The rows of each group a step runs whose busy ones lie in the first `highest`: the least power of
        two that holds them, so a server compiles a handful of steps. A dense server runs every row, whose
        keys a step over fewer would copy out and back (`Paged.rows`)."""
        if not isinstance(self.rows, PagedRows):
            return self.group
        return min(self.group, 1 << (max(highest, 1) - 1).bit_length())

    @property
    def block(self) -> int:
        """The tokens a decoding step feeds a row at most: one, or a speculative block's."""
        plan = self.rows.placement.plan
        return 1 if plan is None else plan.block

    @functools.cached_property
    def opening(self) -> np.ndarray | None:
        """What a fresh row's first block drafts by (`DecoderState.acceptance`); None where the server's plan
        prices no draft."""
        return opening_acceptance(self.rows.placement.plan)

    @property
    def written(self) -> int:
        """The slots a drawing row's call writes at most (`call_writes`), which its pages (`Row.due`) and its
        step's reach hold."""
        return call_writes(self.decode_steps, self.rows.placement.plan)

    @property
    def iterates(self) -> bool:
        """Whether an admitting step runs more than its prompts' forward: a block's draft and verify."""
        return self.block > 1

    def iterations(self, admitted: AdmittedSize | None) -> int:
        """The iterations a call runs: a decoding one's `decode_steps`; one of a call that admits prompts, so
        the slots fill at an iteration a call and a prompt's first token is read as it is drawn, whatever a
        decoding call runs; none where it runs its prompts' pieces alone (`Dense.alone`)."""
        return self.decode_steps if admitted is None else int(not admitted.alone)

    @property
    def continuing(self) -> bool:
        """Whether every admitting step's pieces may go on from others: a prompt in the pieces of `chunk`, or
        after a prefix's pages."""
        return self.rows.placement.continuing or self.rows.chunk is not None

    def reached(self, extent: int) -> int | None:
        """The reach of a decoding step whose rows hold at most `extent` slots after it (`Dense.reach`): the
        least power of two from `SHARED_PAGES_FROM` that holds them, so a server compiles a handful of
        decoding steps over its life, each once (`Dispatched`); None, every slot, at the capacity or
        where the cache reads none less (`reaches`)."""
        if not self.reaches:
            return None
        reach = SHARED_PAGES_FROM
        while reach < extent:
            reach *= 2
        return None if reach >= self.capacity else reach

    def width(self, deepest: int) -> int:
        """The tokens a speculative step feeds a row whose deepest drafts by `deepest`: the least power of two
        that holds them, the plan's block at most, so a server compiles a handful."""
        return min(self.block, 1 << (deepest - 1).bit_length())

    def counts(self) -> list[int]:
        """The rows of a group `Server.prepare` compiles the decoding step for: every count of them a
        repeatable server's come to (`run`), any other's all of them alone, which hold them while a step over
        fewer compiles behind (`Programs.call_ahead`)."""
        return (sorted({self.run(highest) for highest in range(1, self.group + 1)}) if self.repeatable
                else [self.group])

    def buckets(self) -> list[int]:
        """The slots a step may read of each row, least first: each power of two its rows' extents take
        (`reached`), then every slot."""
        found, reach = [], self.reached(1)
        while reach is not None:
            found.append(reach)
            reach = self.reached(reach + 1)
        return [*found, self.capacity]

    def scheduled(self, rows: int) -> int:
        """The most tokens a step's blocks feed each of `rows` seated rows (`Speculative.schedule`)."""
        plan = self.rows.placement.plan
        return 1 if plan is None else plan.scheduled(rows)

    def widths(self) -> list[int]:
        """The tokens a step's blocks feed a row: as wide as some deepest row drafts (`width`), or as some
        count of rows is `scheduled`."""
        plan = self.rows.placement.plan
        deep = [self.block] if self.opening is None else range(1, self.block + 1)
        most = [self.block, *(() if plan is None else (block for _, block in plan.schedule))]
        return sorted({min(self.width(deepest), block) for deepest in deep for block in most})

    def _least(self, needed: Held, compiled: Iterable[Iterable[Sequence[int]]]) -> Held:
        """What a step reads and runs: what its rows take, `needed`, where every process has `compiled` that
        step or its steps are `repeatable`, else the least one compiled that holds it, the `whole` one last,
        whose compile chose the layout or stated the step's workspace (`Programs.terms`) before any ran: a row
        that reaches further, drafts deeper or sits higher waits on no compile."""
        if self.repeatable:
            return needed
        ready = held_by_all(compiled) | {self.whole}
        return min((held for held in ready if all(has >= takes for has, takes in zip(
            held, needed, strict=True))), key=lambda held: (math.prod(held), held))

    def needed(self, said: Sequence[Mapping], admitted: AdmittedSize | None = None) -> Held:
        """What the rows of every process, as each `said`, take of the next call: the slots they hold once it
        runs, the tokens its deepest feeds and the rows up to the highest, each as its own bucket (`reached`,
        `width`, `run`), the tokens as many as the plan gives that many rows at most (`scheduled`); of a step
        that runs the `admitted` pieces alone, which feeds no row, the plan's whole block and every row."""
        reach = self.reached(max(held["reach"] for held in said)) or self.capacity
        if admitted is not None and admitted.alone:
            return self.whole._replace(slots=reach)
        tokens = min(self.width(max(held["deepest"] for held in said)),
                     self.scheduled(sum(held["running"] for held in said)))
        return Held(reach, tokens, self.run(max(held["rows"] for held in said)))

    def read_to(self, said: Sequence[Mapping], *, counted: bool) -> Held:
        """What the next decoding step reads and runs (`_least`). A step that runs rows at their own counts of
        a loop's passes compiles each as it meets it, every row in it, so rows that come and go compile
        none."""
        needed = self.needed(said)
        return (needed._replace(rows=self.group) if counted
                else self._least(needed, (held["decodes"] for held in said)))

    def admits_to(self, said: Sequence[Mapping], size: AdmittedSize) -> Held:
        """What an admitting step of `size` reads and runs (`_least`): a repeatable server's every row, so
        its steps are few enough to compile ahead (`admitted`)."""
        if self.repeatable:
            return self.needed(said, size)._replace(rows=self.group)
        return self._least(self.needed(said, size), (held["admits"].get(repr(size), ()) for held in said))

    def decoding(self, held: Held, *, counted: bool = False) -> Placement:
        """The placement of the decoding step that reads and runs `held` (`read_to`)."""
        # What a step takes whole it names as None, so the step that chose the layout is one placement.
        reach, width, rows = (None if has == every else has
                              for has, every in zip(held, self.whole, strict=True))
        return dataclasses.replace(self.rows.placement, counted=counted, reach=reach, width=width, rows=rows)

    def admitting(self, size: AdmittedSize, held: Held | None = None) -> Placement:
        """The placement of the step that admits prompts of `size`, reading and running `held` (`admits_to`;
        None for the `whole`), its pieces going on from others where they all may (`continuing`) or some of
        them do (`Piece.continues`); one that runs them alone (`Dense.alone`) feeds no row a block, so it is
        one program at any."""
        held = held or self.whole
        if size.alone:
            held = self.whole._replace(slots=held.slots)
        return dataclasses.replace(
            self.decoding(held, counted=size.counted), alone=size.alone,
            continuing=self.continuing or (not self.apart and size.piece.continues))

    def piece(self, spans: Sequence[tuple[int, int, int]], through: int = 0) -> Piece:
        """What sizes the step that prefills each of `spans`, a prompt's tokens `(start, end)` a row and the
        most a piece of it holds (0 for no bound), which it is padded to where that is short of its bucket;
        and pieces that go on from those, up to the token `through`, where one is given."""
        width = max((min(shape_bucket(end - start, LEAST_PIECE), self.capacity,
                         most if end - start <= most else self.capacity) for start, end, most in spans),
                    default=0)
        goes_on = through > 0 or any(start for start, _, _ in spans)
        if not self.apart:
            return Piece(width, continues=goes_on and not self.continuing)
        if not goes_on:
            return Piece(width, width)
        return Piece(width, self.apart_slots(max(through, *(end for _, end, _ in spans))), continues=True)

    def waiting(self, pieces: Sequence[NextPiece]) -> Waiting:
        """What a program takes to prefill `pieces`, the next of their prompts (`stand_in`)."""
        spans = [(piece.start, piece.end, piece.most) for piece in pieces]
        return Waiting(max(piece.end - piece.start for piece in pieces),
                       max(piece.least - piece.start for piece in pieces),
                       self.piece(spans, max(piece.length for piece in pieces)),
                       all(piece.final for piece in pieces))

    def apart_slots(self, end: int) -> int:
        """The slots of each row a prefill on a mesh of its own runs over whose pieces end by `end`; 0 where
        the prompts prefill beside the rows."""
        return 0 if not self.apart else min(shape_bucket(end, LEAST_PIECE), self.capacity)

    def admitted(self, rows: Collection[tuple[Row, Mapping[Piece, bool]]], most: int
                 ) -> dict[AdmittedSize, set[Held]]:
        """Every admitting step the prompts of `rows`, each with its pieces, come to where at most `most` of
        them are seated together, by what it reads and feeds a row at the slots its prompts' own reach
        (`reached`): the one plan `Server.prepare` and a pool compiled behind the steps
        (`Programs.compile_ahead`) read, each running every row, as a step over fewer compiles behind the
        steps that come to it (`Programs.call_ahead`), and a repeatable server's at every reach past the
        prompts' own too, which rows drawing beside them take. Each number of them a step seats
        (`admission_counts`), with the group fields each carries and those all do together, at rows' own
        counts of a loop's passes where one gives one, and those that end no prompt alone where they may run
        so (`Dense.alone`)."""
        share = self.share
        every = tuple(sorted({name for row, _ in rows for name in row.groups}))
        any_counted = any(row.passes is not None for row, _ in rows)
        counts = admission_counts(most, share)
        placement = self.rows.placement
        writes = admitted_writes(placement.plan, mixed=placement.mixed)
        pieces = {piece for _, held in rows for piece in held}
        sizes: dict[AdmittedSize, set[Held]] = {}
        for row, held in rows:
            reach = self.reached(len(row.prompt) + writes) or self.capacity
            reaches = [slots for slots in self.buckets() if slots >= reach] if self.repeatable else [reach]
            fields, counted = {tuple(sorted(row.groups)), every}, {row.passes is not None, any_counted}
            # A piece beside a row's that goes on goes on with it, on a mesh of their own over as many slots.
            beside = {
                piece._replace(slots=self.apart_slots(max(piece.slots, other.slots)), continues=True): unended
                for piece, unended in held.items() for other in pieces if other.continues}
            for (piece, unended), count, carried, own in itertools.product(
                    (*beside.items(), *held.items()), counts, fields, counted):
                for lone in {False, self.iterates and unended}:
                    sizes.setdefault(AdmittedSize(count, piece, carried, own, lone), set()).update(
                        Held(slots, fed, self.group) for slots in reaches
                        for fed in ([self.block] if lone else self.widths()))
        return sizes
