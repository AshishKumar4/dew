"""What sizes a server's steps come in: the rows a step runs, the slots it reads of each, the tokens of a
block it feeds one, and the prompt pieces an admitting step takes, each rounded to a bucket so a server
compiles a handful of programs. Arithmetic over the numbers its processes agree on before each step
(`dew.inference.serving.Server.step`), so every process comes to the same sizes; which of them are compiled
is `dew.inference.serving_programs.Programs`'s, and which rows a step takes the server's."""

from __future__ import annotations

import bisect
import collections
import dataclasses
import functools
import heapq
import itertools
import math
import operator
import statistics
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from typing import NamedTuple

import numpy as np
from flax import linen as nn

from dew.inference.serving_caches import SHARED_PAGES_FROM
from dew.inference.serving_kernel import AdmittedSize, Held, Piece, Placement
from dew.inference.serving_moves import held_by_all
from dew.inference.serving_room import Waiting
from dew.inference.serving_rows import (
    NextPiece,
    PagedRows,
    Row,
    Rows,
    admission_counts,
    admitted_writes,
    call_writes,
)
from dew.inference.tasks import shape_bucket
from dew.nn.protocols import WorksBySlot
from dew.sampling.strategies import opening_acceptance

LEAST_PIECE = 64
"""The narrowest width an admission's pieces are padded to, the least of `shape_bucket`'s a server takes."""

type Step = tuple[AdmittedSize | None, Held]
"""A step a server compiles: the admission it takes, None for a decoding one, and what it reads and runs."""


class Reading(NamedTuple):
    """What the prompts a step reads cost it past what its rows draw, by their tokens (`Padding.reading`). A
    drawing step's time is mostly its weights', read once whatever its rows, so the first tokens of a prompt
    beside it take little more, and the thousandth as long as any."""

    drawing: float
    """The seconds of a step that only draws."""
    fed: int
    """The tokens its rows feed it."""
    timed: tuple[tuple[int, float], ...]
    """The tokens each timed step read of prompts, the fewest first, and its seconds past a draw's."""

    @property
    def token(self) -> float:
        """The seconds a token takes at the most a timed step computed of them a second, its rows' among
        them: no step is known to do more."""
        return min((self.drawing + past) / (self.fed + tokens) for tokens, past in self.timed)

    def past(self, tokens: int) -> float:
        """The seconds past a draw's of a step that reads `tokens`: as such a step was timed, or else the
        least they could be, a step of fewer never slower nor any faster than the fastest (`token`), and at
        most their share between the two timed on either side; past the largest timed, each more as long as
        its own took, or as the fastest's where those take less. So a server tries a step that might cost
        less, and goes by what it then takes."""
        fewer, less = max((each for each in self.timed if each[0] <= tokens), default=(0, 0.0))
        more, longer = min((each for each in self.timed if each[0] >= tokens), default=(0, 0.0))
        if fewer == tokens:
            return less
        if not more:
            return less + min(self.token, less / fewer) * (tokens - fewer)
        least = max(less, self.token * (self.fed + tokens) - self.drawing)
        return min(least, less + (longer - less) * (tokens - fewer) / (more - fewer))


@dataclasses.dataclass
class Padding:
    """What a server's steps spend past what their rows take, by the smaller step that would not, which
    compiles once that comes to what a compile costs (`paid`). So whatever requests come, a server's compiles
    behind its steps take no longer than the padding they end had already taken, a size its rows pass through
    compiles none, and one an earlier process kept, whose compile is a read, comes at once. Every process
    holds the same but its own clock (`last`, `ended`): each other number is one they agreed on."""

    compile_s: float = 0.0
    """The seconds making the last step compiled took, on the slowest process: here, or in the process that
    kept it, where this one only read it (`telemetry.compiles.making`)."""
    took: dict[Step, float] = dataclasses.field(default_factory=dict)
    """The seconds each step takes (`timed`)."""
    recent: dict[Step, collections.deque[float]] = dataclasses.field(
        default_factory=lambda: collections.defaultdict(lambda: collections.deque(maxlen=9)))
    """What each step last ran for, a few times of it."""
    spent: dict[Step, float] = dataclasses.field(default_factory=lambda: collections.defaultdict(float))
    """The seconds each smaller step would have saved at most of those that ran in its place."""
    served: collections.deque[tuple[int, int]] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=64))
    """Of the last requests that ended, the tokens of its prompt that steps read (`Row.read`) and the
    iterations it drew at."""
    last: tuple[Step, float] | None = None
    """The step whose draws this process read last, and the most seconds it ran for as this process saw it."""
    ended: float = 0.0
    """When the last step whose draws this process `waited` for ended (`ran`)."""

    def ran(self, step: Step, launched: float, now: float, *, waited: bool) -> None:
        """This process read at `now` the draws of `step`, which ran since its launch began (`launched`), or
        since the step before it ended: when its draws were read, where the read `waited` for them. Draws
        read late had been there for a while, in which this step ran already: counted from then, one of 290 ms
        read as 10 and, the least there was, stayed its time."""
        self.last = step, now - max(launched, self.ended)
        if waited:
            self.ended = now

    def timed(self, step: Step, seconds: float) -> None:
        """`step` ran for `seconds` on the slowest process, by every process's `last`. The median of the last
        few is its time, the lower of two: a compile on the thread that steps, or a caller's pause between two
        steps, reads as the step's, and one whose host woke late to the step before it reads short."""
        self.recent[step].append(seconds)
        self.took[step] = statistics.median_low(self.recent[step])

    def paid(self, ran: Step, smaller: Mapping[Step, float]) -> Step | None:
        """The step to compile now that `ran` ran in place of each of `smaller`, given by the share of its
        time that one would save at most (`StepSizes.spared`): of those whose padding comes to a compile, the
        one with the most; None for none."""
        for step, share in smaller.items():
            self.spent[step] += share * self.took.get(ran, 0.0)
        chosen = max(smaller, key=lambda step: self.spent[step], default=None)
        if chosen is None or self.spent[chosen] < self.compile_s:
            return None
        del self.spent[chosen]
        return chosen

    def _beside(self, iterations: int) -> list[tuple[int, float, float, int]]:
        """Each step timed that reads prompts beside rows that draw: its prompts' tokens, its seconds past the
        longest step that only draws over no more rows and slots than it, as a larger one's seconds say
        nothing of it, an iteration one of the `iterations` a call of those runs; that one's; and the tokens
        its own rows feed."""
        draws = [(held, seconds / iterations) for (size, held), seconds in self.took.items() if size is None]
        timed = []
        for (size, held), seconds in self.took.items():
            within = [drew for drawn, drew in draws if all(map(operator.le, drawn, held))]
            if size is not None and size.rows and not size.alone and within and seconds > max(within):
                timed.append((size.rows * size.piece.width, seconds - max(within), max(within),
                              held.rows * held.tokens))
        return timed

    def reading(self, width: int, iterations: int) -> Reading:
        """What the tokens of prompts a step reads cost it, by every step timed that reads any (`_beside`), a
        draw as long as one beside the most of them. Until one has been timed, an iteration is taken to last
        as long as `width` tokens do."""
        timed = self._beside(iterations)
        if not timed:
            return Reading(1.0, width, ((width, 1.0),))
        _, _, drawing, fed = max(timed)
        least: dict[int, float] = {}
        for tokens, past, _, _ in timed:
            least[tokens] = min(past, least.get(tokens, past))
        return Reading(drawing, fed, tuple(sorted(least.items())))

    def _coming(self, seated: int, groups: int) -> tuple[float, float]:
        """The prompts that come to each of `groups` an iteration, and the tokens of one, where each of the
        `seated` rows is followed as it ends by a request like the last that did (`served`)."""
        if not self.served:
            return 0.0, 0.0
        tokens, drew = map(sum, zip(*self.served, strict=True))
        return seated / groups * len(self.served) / drew, tokens / len(self.served)

    def lost_in_lanes(self, ends: Sequence[Sequence[int]], beside: int, width: int, iterations: int, *,
                      groups: int) -> Callable[[int, int], float]:
        """What prompts laid in lanes (`StepSizes.lane`) and the `beside` rows that draw lose (`_lost`) where
        a step reads a count of lanes a group, each of a width: called with both. `ends` counts the lanes of
        each group with any, of the server's `groups`, up to each of its prompts' last, the oldest first.
        Steps of that count read them, and one of the least power of two that holds what they leave."""
        reading, last = self.reading(width, iterations), [end for group in ends for end in group]
        past, drawing, waiting = functools.cache(reading.past), reading.drawing, max(last)
        coming, each = self._coming(len(last) + beside, groups)

        def lost(lanes: int, padded: int) -> float:
            whole = max(1, waiting // lanes)
            left, step = max(0, waiting - whole * lanes), drawing + past(lanes * padded)
            rest = past((1 << (left - 1).bit_length()) * padded) if left else 0.0
            steps = [(end - 1) // lanes for end in last]
            behind = sum(at * step if at < whole else (at - 1) * step + drawing + rest for at in steps)
            share = 0.0 if 2 * lanes >= waiting else coming * each / (lanes * padded)
            return _lost(len(last), beside, step, behind + sum(steps) * drawing,
                         whole * (step - drawing) + rest, share)

        return lost

    def lost_in_rows(self, left: Sequence[Sequence[int]], beside: int, width: int, iterations: int, *,
                     groups: int) -> Callable[[int, int], float]:
        """What prompts padded a row each and the `beside` rows that draw lose (`_lost`) where a step reads a
        count of rows a group, each padded to a width or cut to it, what is left of its prompt the next
        steps': called with both. `left` holds the tokens left of the prompts of each group with any, of the
        server's `groups`, the oldest first.

        A row goes to the oldest prompt that waits as soon as the one before in it ends. The first step reads
        every row it is given at the width; each after it the fewest that hold what is left, at the least
        width: a prompt of 300 tokens goes in 256 and 64, not in 512. Between two steps in which some prompt
        ends every one is alike, so it plays out those alone, however long the prompts are."""
        reading, prompts = self.reading(width, iterations), sum(map(len, left))
        past, drawing, most = functools.cache(reading.past), reading.drawing, max(map(sum, left))
        coming, each = self._coming(prompts + beside, groups)

        @functools.cache
        def pieces(padded: int) -> list[list[tuple[int, int]]]:
            """The steps each prompt goes on for past its first at the width, and that of its last piece."""
            return [[(whole := (tokens - 1) // padded,
                      min(padded, shape_bucket(tokens - whole * padded, LEAST_PIECE)))
                     for tokens in waiting] for waiting in left]

        def lost(rows: int, padded: int) -> float:
            # The step each of a group's prompts begins in, the first of its rows free, and ends in; of each
            # such step, how many end and the widest of their last pieces.
            spans: list[tuple[list[int], list[int]]] = []
            ends: dict[int, tuple[int, int]] = {}
            for waiting in pieces(padded):
                free, begun, ended = [0] * rows, [], []
                for whole, last in waiting:
                    begun.append(free[0])
                    ended.append(free[0] + whole)
                    heapq.heapreplace(free, ended[-1] + 1)
                    count, widest = ends.get(ended[-1], (0, 0))
                    ends[ended[-1]] = count + 1, max(widest, last)
                spans.append((begun, sorted(ended)))
            clock = behind = spent = 0.0
            before, opening = 0, None
            for at, (ending, widest) in sorted(ends.items()):
                # The prompts of each group the step reads a piece of.
                reads = [bisect.bisect_right(begun, at) - bisect.bisect_left(ended, at)
                         for begun, ended in spans]
                count = min(rows, 1 << (max(reads) - 1).bit_length())
                for steps, tokens in ((at - before, count * padded),
                                      (1, count * (widest if sum(reads) == ending else padded))):
                    if steps:
                        opening = past(tokens) if opening is None else opening
                        clock += steps * (drawing + past(tokens))
                        spent += steps * past(tokens)
                behind, before = behind + ending * (clock + at * drawing), at + 1
            assert opening is not None, "prompts that wait"
            first = past(rows * padded)
            share = 0.0 if 2 * rows * padded >= most else coming * max(1.0, each / padded) / rows
            return _lost(prompts, beside, drawing + first, behind - prompts * (drawing + opening),
                         spent + first - opening, share)

        return lost


def _lost(prompts: int, beside: int, first: float, behind: float, spent: float, share: float) -> float:
    """What `prompts` and the `beside` rows that draw as they are read lose between them, in seconds: the
    `first` step's, which every prompt waits for; what they wait `behind` it, each for its own step to end and
    for the draws it missed by then, one a step before it; and what the steps `spent` past a draw, which every
    row waits, a prompt for its last token.

    Read all in one step, every prompt waits for the last one's tokens; one a step, most miss the draws of
    many; and beside many rows a prompt goes a little at a time, where that costs those rows less than all at
    once. But a row that ends is followed by another (`Padding._coming`), and the prompts that come so fill a
    `share` of what each step reads. Where they fill more than one step reads, the queue grows while it reads
    so few, and all of this is lost that many times over: a server that left them out read a few lanes a step
    for the sake of the rows that drew, until half its rows waited to be read. A step that reads half of what
    waits or more leaves no queue that grows, whatever comes: its share is none."""
    return max(1.0, share) * (prompts * first + behind + (prompts + beside) * spent)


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
    spreads: bool = False
    """Whether a step takes no more of the prompts that wait than lose them and the rows beside them least
    (`Padding`), as where the caller names no admission; else as many as wait, `share` at most."""
    lane: int | None = None
    """The tokens of each piece a step lays its prompts in end to end, the oldest prompt first, as many
    pieces of one as it takes and the rest the next step's (`Server._laned`), so its rows are pieces, none
    padded but a prompt's last; None where a row is a prompt, each padded to the longest one's width."""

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

    def decoded(self) -> list[Held]:
        """What the decoding steps `Server.prepare` compiles read and run: a repeatable server's at every
        reach, width and count of rows its batches come to, any other's the `whole` one alone, which holds any
        rows until a smaller one pays for its compile (`Padding`)."""
        if not self.repeatable:
            return [self.whole]
        counts = sorted({self.run(highest) for highest in range(1, self.group + 1)})
        return [Held(slots, fed, rows)
                for rows in counts for slots in self.buckets() for fed in self.widths()]

    def spared(self, ran: Step, smaller: Step) -> float:
        """The most of the time of `ran` that `smaller` might save in its place, as a share: all but what its
        fewer tokens over fewer slots come to, or where its longer or more pieces take several of `ran`, all
        but one of those."""
        def computes(size: AdmittedSize | None, held: Held) -> int:
            fed = 0 if size is not None and size.alone else held.rows * held.tokens * self.iterations(size)
            return held.slots * (fed + (0 if size is None else size.rows * size.piece.width))

        (size, _), (other, _), steps = ran, smaller, 1
        if size is not None and other is not None:
            steps = -(-other.rows // size.rows) * -(-other.piece.width // size.piece.width)
        return 1 - min(computes(*smaller) / (steps * computes(*ran)), 1 / steps)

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
        if self.lane is not None:
            return Piece(self.lane if spans else 0)
        width = max((min(shape_bucket(end - start, LEAST_PIECE), self.capacity,
                         most if end - start <= most else self.capacity) for start, end, most in spans),
                    default=0)
        goes_on = through > 0 or any(start for start, _, _ in spans)
        if not self.apart:
            return Piece(width, continues=goes_on and not self.continuing)
        if not goes_on:
            return Piece(width, width)
        return Piece(width, self.apart_slots(max(through, *(end for _, end, _ in spans))), continues=True)

    def lanes(self, tokens: int) -> int:
        """The lanes `tokens` of a prompt fill (`lane`)."""
        assert self.lane is not None, "prompts laid in lanes"
        return -(-tokens // self.lane)

    def laned(self, lanes: int, *, counted: bool) -> AdmittedSize:
        """The admission of `lanes` lanes a group."""
        width = self.lane if lanes and self.lane is not None else 0
        return AdmittedSize(lanes, Piece(width), (), counted=counted, alone=False)

    def lane_counts(self, lanes: int) -> list[int]:
        """The counts of lanes a group's share of a step may take where `lanes` wait, the most first: each
        power of two up to the least that holds them, so a server compiles a handful of steps."""
        return [1 << power for power in range((lanes - 1).bit_length(), -1, -1)]

    def waiting(self, pieces: Sequence[NextPiece], lost: Callable[[int, int], float] | None) -> Waiting:
        """What a program takes to prefill `pieces`, the next of their prompts, and what they lose at each
        count and width, where that is told (`stand_in`): any that takes a lane, where they lie in lanes."""
        if self.lane is not None:
            return Waiting(self.lane, self.lane, Piece(self.lane), ending=True, lost=lost)
        spans = [(piece.start, piece.end, piece.most) for piece in pieces]
        return Waiting(max(piece.end - piece.start for piece in pieces),
                       max(piece.least - piece.start for piece in pieces),
                       self.piece(spans, max(piece.length for piece in pieces)),
                       all(piece.final for piece in pieces), lost)

    def apart_slots(self, end: int) -> int:
        """The slots of each row a prefill on a mesh of its own runs over whose pieces end by `end`; 0 where
        the prompts prefill beside the rows."""
        return 0 if not self.apart else min(shape_bucket(end, LEAST_PIECE), self.capacity)

    def admitted(self, rows: Collection[tuple[Row, Mapping[Piece, bool]]], most: int
                 ) -> dict[AdmittedSize, set[Held]]:
        """The admitting steps the prompts of `rows`, each with its pieces, run in where at most `most` of
        them are seated together, by what each reads and feeds a row, as `Server.prepare` compiles them. A
        repeatable server's is every one they come to: each number of them a step seats
        (`admission_counts`), at each reach from the prompts' own on (`reached`), which rows drawing beside
        them take, and each width of a block. Any other's is each number over the `whole` rows, of which it
        compiles one prompt's and the most its devices have room for: those take every number between padded
        until its own step pays for its compile (`Padding`). With the group fields each carries and those all
        do together, at rows' own counts of a loop's passes where one gives one, and those that end no prompt
        alone where they may run so (`Dense.alone`)."""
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
            reaches = [slots for slots in self.buckets() if slots >= reach]
            fields, owns = {tuple(sorted(row.groups)), every}, {row.passes is not None, any_counted}
            # A piece beside a row's that goes on goes on with it, on a mesh of their own over as many slots.
            beside = {
                piece._replace(slots=self.apart_slots(max(piece.slots, other.slots)), continues=True): unended
                for piece, unended in held.items() for other in pieces if other.continues}
            for (piece, unended), count, carried, own in itertools.product(
                    (*beside.items(), *held.items()), counts, fields, owns):
                for lone in {False, self.iterates and unended}:
                    sizes.setdefault(AdmittedSize(count, piece, carried, own, lone), set()).update([
                        Held(slots, fed, self.group) for slots in reaches
                        for fed in ([self.block] if lone else self.widths())]
                        if self.repeatable else [self.whole])
        return sizes
