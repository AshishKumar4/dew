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
import operator
import statistics
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import NamedTuple

import numpy as np
from flax import linen as nn

from dew.inference.serving_caches import SHARED_PAGES_FROM
from dew.inference.serving_kernel import AdmittedSize, Held, Piece, Placement
from dew.inference.serving_moves import held_by_all
from dew.inference.serving_room import Waiting, stand_in
from dew.inference.serving_rows import (
    NextPiece,
    PagedRows,
    Row,
    Rows,
    block_width,
    oldest,
    padded_count,
    padded_counts,
)
from dew.inference.tasks import shape_bucket
from dew.nn.protocols import WorksBySlot
from dew.sampling.strategies import least_draft, opening_acceptance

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
    forward: float = 0.0
    """The seconds past a draw's that a step reading any prompt takes whatever it reads: none where the
    prompts run in the drawing rows' forward, a forward's own where they run in one of their own
    (`StepSizes.two_forwards`)."""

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
        fewer, less = max((each for each in self.timed if each[0] <= tokens), default=(0, self.forward))
        more, longer = min((each for each in self.timed if each[0] >= tokens), default=(0, 0.0))
        if fewer == tokens:
            return less
        if not more:
            return less + min(self.token, (less - self.forward) / fewer) * (tokens - fewer)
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
    served: dict[int, collections.deque[tuple[int, int, int]]] = dataclasses.field(default_factory=dict)
    """The last roomful of requests to end: prompt tokens read, iterations drawn and the last iteration."""
    iteration: int = 0
    occupied: dict[int, int] = dataclasses.field(default_factory=dict)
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

    def _beside(self, iterations: int, apart: bool = False) -> list[tuple[int, float, float, int]]:
        """Each step timed that reads prompts beside rows that draw: its prompts' tokens, its seconds past the
        longest step that only draws over no more rows and slots than it, as a larger one's seconds say
        nothing of it, an iteration one of the `iterations` a call of those runs; that one's; and the tokens
        its own rows feed. Where the prompts run in a forward of their own (`apart`), a step of theirs alone
        (`Dense.alone`) times that forward too, its seconds all past a draw's."""
        draws = [(held, seconds / iterations) for (size, held), seconds in self.took.items() if size is None]
        timed = []
        for (size, held), seconds in self.took.items():
            within = [drew for drawn, drew in draws if all(map(operator.le, drawn, held))]
            if size is None or not size.rows or not within or (size.alone and not apart):
                continue
            past = seconds if size.alone else seconds - max(within)
            if past > 0:
                timed.append((size.rows * size.piece.width, past, max(within), held.rows * held.tokens))
        return timed

    def reading(self, width: int, iterations: int, apart: bool = False) -> Reading:
        """What the tokens of prompts a step reads cost it, by every step timed that reads any (`_beside`), a
        draw as long as one beside the most of them. Until one has been timed, an iteration is taken to last
        as long as `width` tokens do, and a prompts' forward of its own (`apart`) as an iteration and its
        tokens. That forward's fixed seconds are at most a draw's, which reads the same weights, and at most
        the least any timed one took."""
        timed = self._beside(iterations, apart)
        if not timed:
            return (Reading(1.0, width, ((width, 2.0),), 1.0) if apart
                    else Reading(1.0, width, ((width, 1.0),)))
        _, _, drawing, fed = max(timed)
        least: dict[int, float] = {}
        for tokens, past, _, _ in timed:
            least[tokens] = min(past, least.get(tokens, past))
        return Reading(drawing, fed, tuple(sorted(least.items())),
                       min(drawing, *least.values()) if apart else 0.0)

    def unfed(self, tokens: int, iterations: int, *, apart: bool) -> float:
        """The share of a step's seconds that its `tokens` of prompts take past what its rows draw
        (`reading`): all that a step of the prompts alone spends (`StepSizes.alone`), which runs in its
        place where no row draws."""
        reading = self.reading(tokens, iterations, apart)
        past = reading.past(tokens)
        return past / (reading.drawing + past)

    def completed(self, iteration: int, slots: int, requests: Iterable[tuple[int, int, int, int]],
                  occupied: dict[int, int]) -> None:
        """Count iterations where all rows keep drawing as well as those where a request ends."""
        self.iteration, self.occupied = iteration, occupied
        for group, tokens, draws, end in requests:
            if group not in self.served:
                self.served[group] = collections.deque(maxlen=slots)
            self.served[group].append((tokens, draws, end))

    def _coming(self) -> Callable[[int], float]:
        """The most pieces arriving per iteration at any group with work waiting, by piece width.
        A group cannot use another's lanes. Rows that finish first can be much shorter than the rest,
        so bound their replacement rate by what actually finished, counting quiet iterations too."""
        rates = []
        for group, seated in self.occupied.items():
            if not (done := self.served.get(group)):
                continue
            drew = sum(draws for _, draws, _ in done)
            elapsed = self.iteration - done[0][2] + 1
            rate = min(seated / drew, 1 / elapsed)
            rates.append((rate, [read for read, _, _ in done]))

        @functools.cache
        def pieces(width: int) -> float:
            return max((rate * sum(-(-read // width) for read in reads)
                        for rate, reads in rates), default=0.0)

        return pieces

    def lost_in_lanes(self, ends: Sequence[Sequence[int]], beside: int, width: int, iterations: int
                      ) -> Callable[[int, int], float]:
        """What prompts laid in lanes (`StepSizes.lane`) and the `beside` rows that draw lose (`_lost`) where
        a step reads a count of lanes a group, each of a width: called with both. `ends` counts the lanes of
        each group with any, of the server's `groups`, up to each of its prompts' last, the oldest first.
        Steps of that count read them, and one of the least power of two that holds what they leave."""
        reading, last = self.reading(width, iterations), [end for group in ends for end in group]
        past, drawing, waiting = functools.cache(reading.past), reading.drawing, max(last)
        coming = self._coming()

        def lost(lanes: int, padded: int) -> float:
            whole = max(1, waiting // lanes)
            left, step = max(0, waiting - whole * lanes), drawing + past(lanes * padded)
            rest = past((1 << (left - 1).bit_length()) * padded) if left else 0.0
            steps = [(end - 1) // lanes for end in last]
            behind = sum(at * step if at < whole else (at - 1) * step + drawing + rest for at in steps)
            share = 0.0 if 2 * lanes >= waiting else coming(padded) / lanes
            return _lost(len(last), beside, step, behind + sum(steps) * drawing,
                         whole * (step - drawing) + rest, share)

        return lost

    def lost_in_rows(self, left: Sequence[Sequence[int]], beside: int, width: int, iterations: int, *,
                     apart: bool = False, queued: int = 0) -> Callable[[int, int], float]:
        """What prompts padded a row each and the `beside` rows that draw lose (`_lost`) where a step reads a
        count of rows a group, each padded to a width or cut to it, what is left of its prompt the next
        steps': called with both. `left` holds the tokens left of the prompts of each group with any, of the
        server's `groups`, the oldest first.

        A row goes to the oldest prompt that waits as soon as the one before in it ends. The first step reads
        every row it is given at the width; each after it the fewest that hold what is left, at the least
        width: a prompt of 300 tokens goes in 256 and 64, not in 512. Between two steps in which some prompt
        ends every one is alike, so it plays out those alone, however long the prompts are.

        Prompts that prefill in a forward of their own (`apart`) hold the devices from everything else while
        their steps run: every row waits out the whole of them, these prompts', the rows' beside them and the
        `queued` prompts' that wait for a later step, so what they lose counts the steps' seconds once for
        each. A forward's fixed seconds are then paid once by many prompts read together where that costs the
        first of them less than it saves the rest."""
        reading, prompts = self.reading(width, iterations, apart), sum(map(len, left))
        past, drawing, most = functools.cache(reading.past), reading.drawing, max(map(sum, left))
        coming = self._coming()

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
            share = 0.0 if 2 * rows * padded >= most else coming(padded) / rows
            waits = _lost(prompts, beside, drawing + first, behind - prompts * (drawing + opening),
                          spent + first - opening, share)
            if not apart:
                return waits
            return waits + max(1.0, share) * (prompts + beside + queued) * (clock + first - opening)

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
    recurrent: bool = False
    """A prompt spanning lanes passes recurrent state between them. Prefer whole rows on equal work."""

    @property
    def whole(self) -> Held:
        """Every row at full capacity, fed the most tokens the policy can reach."""
        return Held(self.capacity, block_width(self.rows.placement), self.group)

    def run(self, highest: int) -> int:
        """The rows of each group a step runs whose busy ones lie in the first `highest`: the least power of
        two that holds them, so a server compiles a handful of steps. A dense server runs every row, whose
        keys a step over fewer would copy out and back (`Paged.rows`)."""
        if not isinstance(self.rows, PagedRows):
            return self.group
        return padded_count(highest, self.group)

    @property
    def runs(self) -> list[int]:
        """The rows of each group a step may run (`run`), the most first."""
        return padded_counts(self.group, self.group) if isinstance(self.rows, PagedRows) else [self.group]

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
        """The slots a drawing row's call writes at most, which its pages (`Row.due`) and its
        step's reach hold."""
        return self.decode_steps * block_width(self.rows.placement)

    @property
    def iterates(self) -> bool:
        """Whether an admitting step runs more than its prompts' forward: a block's draft and verify."""
        return self.block > 1

    @property
    def two_forwards(self) -> bool:
        """Whether an admitting step's prompts run in a forward of their own beside the rows', on the rows'
        devices: not mixed into theirs (`Dense.mixed`), nor on a mesh of their own (`apart`)."""
        return not (self.rows.placement.mixed or self.apart)

    @property
    def by_width(self) -> bool:
        """Whether a step takes the waiting prompts of one padded width together (`bucketed`): where they
        prefill in a forward of their own (`two_forwards`) and the step takes as few as lose them least
        (`spreads`). A server told its admission fills each step with as many as wait, whatever their
        widths."""
        return self.two_forwards and self.spreads

    def alone(self, *, drawing: bool, final: bool) -> bool:
        """Whether a step whose pieces end a prompt (`final`) or end none runs their forward and feeds no row
        (`Dense.alone`), beside rows that are `drawing` or none: beside none a step that drafts and verifies
        blocks has none to draw until a prompt ends, and one that samples a token a step feeds nothing to the
        rows' own forward, each prompt that ends drawing its first from its prefill."""
        return not drawing and (not final if self.iterates else self.two_forwards)

    def iterations(self, admitted: AdmittedSize | None) -> int:
        """The iterations a call draws in: a decoding one's `decode_steps`; one of a call that admits prompts,
        so the slots fill at an iteration a call and a prompt's first token is read as it is drawn, whatever a
        decoding call runs; none where it runs its prompts' pieces `alone` and rows draw blocks."""
        return self.decode_steps if admitted is None else int(not (self.iterates and admitted.alone))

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

    def decoded(self) -> list[Held]:
        """What the decoding steps `Server.prepare` compiles read and run: a repeatable server's at every
        reach, width and count of rows its batches come to, any other's the `whole` one alone, which holds any
        rows until a smaller one pays for its compile (`Padding`)."""
        if not self.repeatable:
            return [self.whole]
        reaches = self.buckets()
        return [Held(slots, fed, rows) for rows in self.runs
                for fed in self._widths(rows, 1, self.decode_steps) for slots in reaches]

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
        return 1 if plan is None else min(plan.scheduled(rows), self.whole.tokens)

    def _widths(self, rows: int, least: int, iterations: int) -> list[int]:
        """Block widths a step of `rows` slots per group and at least `least` seated requests can run.
        Empty slots may be anywhere. A price can narrow a scheduled block to a power of two, starting at
        the least profitable draft plus one more for each later iteration (`needed`)."""
        plan = self.rows.placement.plan
        if plan is None or self.whole.tokens == 1 or not iterations:
            return [self.whole.tokens]
        most = rows * self.rows.placement.groups
        widths = {plan.scheduled(least), *(block for count, block in plan.schedule if least < count <= most)}
        if self.opening is not None:
            limit = max(widths)
            minimum = least_draft(plan) + iterations - 1
            widths.update(width for width in padded_counts(limit, limit) if width >= minimum)
        return sorted(widths)

    def _least(self, needed: Held, compiled: Iterable[Iterable[tuple[int, int, int, bool]]]) -> Held:
        """What a step reads and runs: what its rows take, `needed`, where every process has `compiled` that
        step or its steps are `repeatable`, else the least one compiled that holds it, the `whole` one last,
        whose compile chose the layout or stated the step's workspace (`Programs.terms`) before any ran: a row
        that reaches further, drafts deeper or sits higher waits on no compile."""
        whole = self.whole._replace(counted=needed.counted)
        if self.repeatable or needed == whole:
            return needed
        ready = held_by_all(compiled) | {whole}
        return min((held for held in ready if held.counted == needed.counted and all(
            has >= takes for has, takes in zip(held, needed, strict=True))),
                   key=lambda held: (held.slots * held.tokens * held.rows, held))

    def needed(self, said: Sequence[Mapping], admitted: AdmittedSize | None = None) -> Held:
        """What the rows of every process, as each `said`, take of the next call: the slots they hold once it
        runs, the tokens its deepest feeds (`padded_count`) up to the schedule for the seated rows, and
        the rows up to the highest. A step of `admitted` pieces alone feeds no row and uses one shape."""
        reach = self.reached(max(held["reach"] for held in said)) or self.capacity
        if admitted is not None and admitted.alone:
            return self.whole._replace(slots=reach)
        deepest = max(held["deepest"] for held in said) + self.iterations(admitted) - 1
        tokens = padded_count(deepest, self.scheduled(sum(held["running"] for held in said)))
        return Held(reach, tokens, self.run(max(held["rows"] for held in said)))

    def read_to(self, said: Sequence[Mapping], *, counted: bool) -> Held:
        """What the next decoding step reads and runs (`_least`), its rows at their own counts of a loop's
        passes where `counted`: a repeatable server's then every row, as it compiles those as it meets
        them."""
        needed = self.needed(said)._replace(counted=counted)
        if counted and self.repeatable:
            return needed._replace(rows=self.group)
        return self._least(needed, (held["decodes"] for held in said))

    def admits_to(self, said: Sequence[Mapping], size: AdmittedSize) -> Held:
        """What an admitting step of `size` reads and runs (`_least`): a repeatable server's every row, so
        its steps are few enough to compile ahead (`admitted`)."""
        if self.repeatable:
            return self.needed(said, size)._replace(rows=self.group)
        return self._least(self.needed(said, size), (held["admits"].get(repr(size), ()) for held in said))

    def decoding(self, held: Held) -> Placement:
        """The placement of the decoding step that reads and runs `held` (`read_to`)."""
        return dataclasses.replace(self.rows.placement, counted=held.counted,
                                   reach=None if held.slots == self.capacity else held.slots,
                                   width=None if held.tokens == self.block else held.tokens,
                                   rows=None if held.rows == self.group else held.rows)

    def admitting(self, size: AdmittedSize, held: Held | None = None) -> Placement:
        """The placement of the step that admits prompts of `size`, reading and running `held` (`admits_to`;
        None for the `whole`), its pieces going on from others where they all may (`continuing`) or some of
        them do (`Piece.continues`); one that runs them alone (`Dense.alone`) feeds no row a block, so it is
        one program at any."""
        held = held or self.whole
        if size.alone:
            held = self.whole._replace(slots=held.slots)
        return dataclasses.replace(
            self.decoding(held._replace(counted=size.counted)), alone=size.alone,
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

    def lanes(self, tokens: int) -> int:
        """The lanes `tokens` of a prompt fill (`lane`)."""
        assert self.lane is not None, "prompts laid in lanes"
        return -(-tokens // self.lane)

    def laned(self, lanes: int, *, counted: bool) -> AdmittedSize:
        """The admission of `lanes` lanes a group."""
        width = self.lane if lanes and self.lane is not None else 0
        return AdmittedSize(lanes, Piece(width), counted=counted, laned=True)

    def bucketed(self, waiting: Mapping[int, Sequence[NextPiece]]
                 ) -> tuple[dict[int, list[NextPiece]], dict[int, int]]:
        """The pieces of `waiting` a step of the prompts' own forward may take, by group, and how many of each
        group's are padded to the step's width: that of the piece seated first of all, which no step passes
        over, and of its fields. Those of that width come first, the oldest before the rest, and after them
        the narrower, which a step takes in the rows its bucket leaves over. A wider one waits for a step of
        its own width, as beside it each of these would be padded to it, and with it each that reads a page
        it is to write (`NextPiece.after`): however few of these a step takes, a page's writer is before its
        reader."""
        widths = {group: [self.piece([(piece.start, piece.end, piece.most)]).width for piece in rows]
                  for group, rows in waiting.items()}
        first = oldest(waiting)
        fields, step = waiting[first][0].fields, widths[first][0]
        taken: dict[int, list[NextPiece]] = {}
        alike: dict[int, int] = {}
        for group, rows in waiting.items():
            fits = [(width, piece) for width, piece in zip(widths[group], rows, strict=True)
                    if piece.fields == fields and width <= step]
            held: list[tuple[int, NextPiece]] = []
            seats: set[int] = set()
            # Oldest first within each, as `sorted` keeps what it finds equal in order.
            for width, piece in sorted(fits, key=lambda fit: fit[0] < step):
                if seats.issuperset(piece.after):
                    held.append((width, piece))
                    seats.add(piece.seat)
            if held:
                taken[group] = [piece for _, piece in held]
                alike[group] = sum(width == step for width, _ in held)
        return taken, alike

    def waiting(self, pieces: Sequence[NextPiece], lost: Callable[[int, int], float] | None, *,
                laned: bool) -> Waiting:
        """What a program takes to prefill `pieces`, the next of their prompts, and what they lose at each
        count and width, where that is told (`stand_in`): any that takes a lane, where they lie in lanes."""
        if laned:
            assert self.lane is not None, "an admission laid in lanes"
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

    def replay_extent(self, prompt: int) -> int:
        """How far a prompt can grow when replayed with its draws. Only a pool that cannot hold
        all rows at capacity can preempt one, and a row must fit its group's pages on its own."""
        rows = self.rows
        if isinstance(rows, PagedRows) and self.group > 1 and rows.count < self.group * rows.width:
            return min(self.capacity, rows.count * rows.pages[0].size)
        return prompt

    def uncovered(self, held: Iterable[AdmittedSize], reached: Iterable[AdmittedSize], *, splits: bool
                  ) -> set[tuple]:
        """What the admissions `reached` must compile for (`AdmittedSize` past its rows) so none of their
        prompts waits beside the programs `held`: the fewest sizes, the widest first, that neither those nor
        each other take, padded to a program's width or, where the server `splits` a prompt, cut to it
        (`stand_in`)."""
        ready, lacking = list(held), set[tuple]()
        for size in sorted({size[1:]: size for size in reached}.values(), reverse=True, key=lambda size: (
                size.piece.width, size.piece.slots, size.piece.continues, not size.alone)):
            width = size.piece.width
            waiting = Waiting(
                width, min(width, self.rows.least(after_pages=True)) if splits else width,
                size.piece._replace(continues=self.apart or not self.continuing), ending=True)
            if stand_in(size, waiting, ready) is None:
                ready.append(size)
                lacking.add(size[1:])
        return lacking

    def admitted(self, rows: Collection[tuple[Row, Mapping[Piece, int]]], *, replays: bool
                 ) -> dict[AdmittedSize, Iterable[Held]]:
        """The admissions `Server.prepare` covers, of prompts that may be `replays` with their draws. A
        repeatable step can start at its earliest piece's end, even for a long prompt, and read further for
        rows drawing beside it. Its largest group seats more requests than the next smaller admission holds.
        Other servers prepare whole steps."""
        every = tuple(sorted({name for row, _ in rows for name in row.groups}))
        any_counted = any(row.passes is not None for row, _ in rows)
        counts = padded_counts(self.share, self.share)
        continuing = {piece.slots for _, held in rows for piece in held if piece.continues}
        earliest: dict[AdmittedSize, int] = {}
        for row, held in rows:
            fields, owns = {tuple(sorted(row.groups)), every}, {row.passes is not None, any_counted}
            splits = self.rows.chunk is not None or (isinstance(self.rows, PagedRows) and self.rows.stateful)
            last = self.replay_extent(len(row.prompt)) if splits and replays else len(row.prompt)
            # A piece beside a row's that goes on goes on with it, on a mesh of their own over as many slots.
            beside = ((piece._replace(slots=self.apart_slots(max(piece.slots, slots)), continues=True), end)
                      for piece, end in held.items() for slots in continuing)
            for (piece, end), count, carried, own in itertools.product(
                    itertools.chain(held.items(), beside), counts, fields, owns):
                for lone in {False, self.alone(drawing=False, final=end >= last)}:
                    size = AdmittedSize(count, piece, carried, own, lone)
                    earliest[size] = min(earliest.get(size, end), end)
        # Only the steps that fit need their widths and reaches. Programs.admitting_calls adds the
        # whole step that states each admission's memory.
        smaller = dict(itertools.pairwise([*counts, 0]))
        reaches = self.buckets()

        def reads(size: AdmittedSize, end: int) -> Iterator[Held]:
            if self.repeatable:
                widths = self._widths(self.group, smaller[size.rows] + 1, self.iterations(size))
                yield from (Held(reach, fed, self.group)
                            for fed in widths for reach in reaches if reach >= end)

        return {size: reads(size, end) for size, end in earliest.items()}
