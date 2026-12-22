"""What sizes a server's steps come in: the slots a step reads of each row, the tokens of a block it feeds
one, and the prompt pieces an admitting step takes, each rounded to a bucket so a server compiles a handful
of programs over its life. Arithmetic over the numbers its processes agree on before each step
(`dew.inference.serving.Server.step`), so every process comes to the same sizes; which of them are compiled
is `dew.inference.serving_programs.Programs`'s, and which rows a step takes the server's."""

from __future__ import annotations

import dataclasses
import functools
import itertools
from collections.abc import Collection, Iterable, Mapping, Sequence

import numpy as np
from flax import linen as nn

from dew.inference.serving_caches import SHARED_PAGES_FROM
from dew.inference.serving_kernel import AdmittedSize, Piece, Placement
from dew.inference.serving_moves import held_by_all
from dew.inference.serving_rows import PagedRows, Row, Rows, admission_counts, call_writes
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
    reaches: bool
    """Whether a step computes less at a shorter reach (`reads_to_reach`)."""
    apart: bool
    """Whether the prompts prefill on a mesh of their own."""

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
        """Whether an admitting step runs more than its prompts' forward: a block's draft and verify, or
        iterations after its first."""
        return self.block > 1 or self.decode_steps > 1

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

    def buckets(self) -> list[int]:
        """The slots a step may read of each row, least first: each power of two its rows' extents take
        (`reached`), then every slot."""
        found, reach = [], self.reached(1)
        while reach is not None:
            found.append(reach)
            reach = self.reached(reach + 1)
        return [*found, self.capacity]

    def widths(self) -> list[int]:
        """The tokens a step's blocks feed a row, each as wide as some deepest row drafts (`width`)."""
        return [self.block] if self.opening is None else sorted(
            {self.width(deepest) for deepest in range(1, self.block + 1)})

    def _least(self, needed: tuple[int, int], compiled: Iterable[Iterable[Sequence[int]]]) -> tuple[int, int]:
        """What a step reads and feeds each row: as many slots and tokens as its rows take, `needed`, where
        every process has `compiled` that step, else the least one compiled that holds them, the step of every
        slot and the plan's whole block last, whose compile chose the layout or stated the step's workspace
        (`Programs.terms`) before any ran: a row that reaches further or drafts deeper waits on no compile."""
        slots, tokens = needed
        ready = held_by_all(compiled) | {(self.capacity, self.block)}
        return min((held for held in ready if held[0] >= slots and held[1] >= tokens),
                   key=lambda held: (held[0] * held[1], held))

    def needed(self, said: Sequence[Mapping], admitted: AdmittedSize | None = None) -> tuple[int, int]:
        """The slots the rows of every process, as each `said`, hold once the next call runs, and the tokens
        its deepest feeds, each as its own bucket (`reached`, `width`); of a step that runs the `admitted`
        pieces alone, which feeds none, the plan's whole block."""
        reach = self.reached(max(held["reach"] for held in said))
        return (self.capacity if reach is None else reach,
                self.block if admitted is not None and admitted.alone else
                self.width(max(held["deepest"] for held in said)))

    def read_to(self, said: Sequence[Mapping], *, counted: bool) -> tuple[int, int]:
        """The slots and the tokens of a block the next decoding step reads and feeds each row (`_least`). A
        step that runs rows at their own counts of a loop's passes compiles each as it meets it."""
        needed = self.needed(said)
        return needed if counted else self._least(needed, (held["decodes"] for held in said))

    def admits_to(self, said: Sequence[Mapping], size: AdmittedSize) -> tuple[int, int]:
        """The slots and the tokens of a block an admitting step of `size` reads and feeds each row
        (`_least`)."""
        return self._least(self.needed(said, size), (held["admits"].get(repr(size), ()) for held in said))

    def decoding(self, held: tuple[int, int], *, counted: bool = False) -> Placement:
        """The placement of the decoding step that reads and feeds each row `held` (`read_to`)."""
        slots, tokens = held
        return dataclasses.replace(self.rows.placement, counted=counted,
                                   reach=None if slots == self.capacity else slots,
                                   width=None if tokens == self.block else tokens)

    def admitting(self, size: AdmittedSize, held: tuple[int, int] | None = None) -> Placement:
        """The placement of the step that admits prompts of `size`, reading and feeding each row `held` slots
        and tokens (`admits_to`; None for every slot and the plan's whole block), its pieces going on from
        others where they all may (`continuing`) or some of them do (`Piece.continues`); one that runs them
        alone (`Dense.alone`) feeds no block, so it is one program at any."""
        slots, tokens = held or (self.capacity, self.block)
        return dataclasses.replace(
            self.decoding((slots, self.block if size.alone else tokens), counted=size.counted),
            alone=size.alone, continuing=self.continuing or (not self.apart and size.piece.continues))

    def piece(self, spans: Sequence[tuple[int, int, int]]) -> Piece:
        """What sizes the step that prefills each of `spans`, a prompt's tokens `(start, end)` a row and the
        most a piece of it holds (0 for no bound), which it is padded to where that is short of its bucket."""
        width = max((min(shape_bucket(end - start, LEAST_PIECE), self.capacity,
                         most if end - start <= most else self.capacity) for start, end, most in spans),
                    default=0)
        goes_on = any(start for start, _, _ in spans)
        if not self.apart:
            return Piece(width, continues=goes_on and not self.continuing)
        return Piece(width, self.apart_slots(max(end for _, end, _ in spans)) if goes_on else width, goes_on)

    def apart_slots(self, end: int) -> int:
        """The slots of each row a prefill on a mesh of its own runs over whose pieces end by `end`; 0 where
        the prompts prefill beside the rows."""
        return 0 if not self.apart else min(shape_bucket(end, LEAST_PIECE), self.capacity)

    def admitted(self, rows: Collection[tuple[Row, Mapping[Piece, bool]]], most: int
                 ) -> dict[AdmittedSize, set[tuple[int, int]]]:
        """Every admitting step the prompts of `rows`, each with its pieces, come to where at most `most` of
        them are seated together, by what it reads and feeds a row at the slots its prompts' own reach
        (`reached`): the one plan `Server.prepare` and a pool compiled behind the steps
        (`Programs.compile_ahead`) read. Each number of them a step seats (`admission_counts`), with the group
        fields each carries and those all do together, at rows' own counts of a loop's passes where one gives
        one, and those that end no prompt alone where they may run so (`Dense.alone`)."""
        share = self.share
        every = tuple(sorted({name for row, _ in rows for name in row.groups}))
        any_counted = any(row.passes is not None for row, _ in rows)
        counts = admission_counts(most, share)
        placement = self.rows.placement
        writes = call_writes(self.decode_steps, placement.plan, admitting=True, mixed=placement.mixed)
        pieces = {piece for _, held in rows for piece in held}
        sizes: dict[AdmittedSize, set[tuple[int, int]]] = {}
        for row, held in rows:
            reach = self.reached(len(row.prompt) + writes) or self.capacity
            fields, counted = {tuple(sorted(row.groups)), every}, {row.passes is not None, any_counted}
            # A piece beside a row's that goes on goes on with it, on a mesh of their own over as many slots.
            beside = {
                piece._replace(slots=self.apart_slots(max(piece.slots, other.slots)), continues=True): unended
                for piece, unended in held.items() for other in pieces if other.continues}
            for (piece, unended), count, carried, own in itertools.product(
                    (*beside.items(), *held.items()), counts, fields, counted):
                for lone in {False, self.iterates and unended}:
                    sizes.setdefault(AdmittedSize(count, piece, carried, own, lone), set()).update(
                        (reach, fed) for fed in ([self.block] if lone else self.widths()))
        return sizes
