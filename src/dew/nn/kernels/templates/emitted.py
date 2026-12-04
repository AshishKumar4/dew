"""A kernel body's count (`emission.emitted`) as its launch reads it: each warpgroup's role (`Role`), its
work outside its walks, a step of each loop it walks and their end trips (`Ending`), the registers it holds
at once; and the roles together (`Emitted`), a step of the busiest walking warpgroup, the work every program
does outside its walks, a tile's, the buffers its copies read, and its dependent paths."""

import dataclasses
import functools
from collections.abc import Callable, Sequence
from typing import NamedTuple

from dew.nn.kernels.templates.cost import (
    Chain,
    SegmentSteps,
    Stated,
    Work,
    by_buffer,
    followed,
    most,
    repeated,
)


@dataclasses.dataclass(frozen=True)
class Emitted:
    """A program's work as its kernel body emits it (`emitted`), each of its warpgroups' apart (`roles`, by
    index): outside its walks (`fixed`), and one step of a walk (`step`)."""

    roles: tuple["Role", ...]
    touched: frozenset[int] = frozenset()
    """The body's buffers (its operands' and outputs' places among its inputs, `_Buffer`) an access of it
    takes on any path its data may take: a copy's either way, a load, a store, a read or a swap of a ref, an
    atomic update, a TPU core's copy (`_Counting.equation`): the buffers a launch moves, each once, its
    compulsory bytes where it states none (`launch_work`; audit C3, row 14238)."""
    ctas: int = 1
    """The CTAs of the cluster a program of the count is (`emitted`'s `cluster`), its roles each CTA's
    warpgroups at its place in the cluster: what one CTA alone issues (a pair's leader's products) counted
    once, what each issues (its rows' finish) each's (row 14275)."""
    segments: tuple[float, ...] | None = None
    """The share of a walk's steps each segment of a walking warpgroup's walk takes, in the order it walks
    them, each an equal run of its loops (`cost.Stated.segments`), None where its loops step alike
    (`stepped`)."""

    @functools.cached_property
    def fixed(self) -> Work:
        """A program's work outside its walks, every warpgroup's."""
        return sum((role.fixed for role in self.roles), Work())

    @functools.cached_property
    def stepped(self) -> tuple[Work | None, ...]:
        """Each warpgroup's step of its walk, None for one walking nothing: its loops' steps (`Role.walks`)
        each at its share of the walk's steps (`segments`: a causal walk's tiles it sees whole, then its
        masked ones), else their mean, the walk's step wherever its loops step alike in it (a rotation's,
        `rings.stepping`) and where its loops split one walk into parts that together take as many of its
        steps' work as they mark (a pipelined walk's opening, steady and closing loops: the opening issuing a
        step ahead, the closing none); with `fixed` and `tiled` summed once a count, which every reading of
        the launch's work takes (`issued`, `paths`: `launch_work` reads it a unit at a time; Train 1520's
        review, F5). A loop's guards on its steps' place are read at their trips (`ranges.Place`)."""
        return tuple(mean(role.walks, self.segments) if role.walks else None for role in self.roles)

    @functools.cached_property
    def tiled(self) -> Work:
        """A tile's work, every warpgroup's (`Role.tiled`)."""
        return sum((role.tiled for role in self.roles), Work())

    @property
    def live(self) -> tuple[int, ...]:
        """Each warpgroup's most registers a thread holds its values in at once (`Role.live`)."""
        return tuple(role.live for role in self.roles)

    @functools.cached_property
    def ends(self) -> Work:
        """Its walks' first and last trips' work past two steady ones', every warpgroup's (`Role.ends`)."""
        return sum((role.ends for role in self.roles), Work())

    @functools.cached_property
    def only(self) -> Work:
        """Its walks' one trip's work past a steady one's, every warpgroup's (`Role.only`)."""
        return sum((role.only for role in self.roles), Work())

    @functools.cached_property
    def streamed(self) -> Work:
        """A step of its producers' streams, every warpgroup's (`Role.streamed`)."""
        return sum((role.streamed for role in self.roles), Work())

    def streams(self, steps: float, programs: int) -> float:
        """The steps its producers stream, every program's: a walking consumer's share of `steps`, as its
        consumers share the stream's ring, each reading every step it loads (a causal walk's programs stream
        the union of their consumers' ranges, within `(consumers - 1) block_q / 2 block_k` tiles of it); one
        a program where no warpgroup walks a step."""
        return steps / self.walking if self.walking else programs

    def issued(self, unit: Callable[[Work], float], steps: float, programs: int,
               tiles: float | None = None) -> float:
        """A launch's whole work in `unit`: a step of its walk (the most a walking warpgroup's takes) its
        `steps` times, the steps every warpgroup walks (`cost.Stated.steps`), a step of its producers'
        streams as many times as they stream (`streams`), each of its `programs`' work outside its walks and
        its walks' ends (`ended`), and a tile's work its `tiles` times, the tiles its programs visit together
        (`cost.Stated.tiles`; one a program where None)."""
        stepping = [unit(step) for step in self.stepped if step is not None]
        return (max(stepping, default=0) * steps + unit(self.fixed) * programs
                + unit(self.streamed) * self.streams(steps, programs)
                + unit(self.tiled) * (programs if tiles is None else tiles)
                + self.ended(unit, steps, programs))

    @functools.cached_property
    def walking(self) -> int:
        """Its warpgroups that walk a step (`stepped`'s)."""
        return sum(step is not None for step in self.stepped)

    def ended(self, unit: Callable[[Work], float], steps: float, programs: int) -> float:
        """Its `programs`' walks' end trips in `unit` (`Role.endings`), each program walking a walking
        warpgroup's equal share of `steps` (`read`'s), each loop its segment's share of them, its trips as
        the loop marks them (`Ending.trips`): a program of two trips or more its first and last trips'
        (`ends`), of one its one trip's (`only`), of none none; at a share between, the programs of the
        counts about it in proportion (row 14298: both ends' corrections taken from a program's one step, a
        walk of one trip a program priced below its one trip's work, below none)."""
        if not (self.walking and programs):
            return 0.0
        each = steps / (programs * self.walking)

        def corrected(role: Role, ending: "Ending | Choice") -> float:
            if isinstance(ending, Choice):
                held = [unit(work) for work in ending.held]
                return (ending.combined([own + sum(corrected(role, each) for each in arm)
                                         for own, arm in zip(held, ending.arms, strict=True)])
                        - ending.combined(held))
            # A loop's steps a program: its segment's share of its walk's (a causal walk's masked tiles, one
            # trip a program where its whole ones walk many: Train 1536's review, F3), else the walk's.
            walked, segments = each, self.segments
            loops = len(role.walks) // len(segments) if segments else 0
            if segments and loops and ending.walk is not None:
                walked = each * segments[ending.walk // loops]
            offset, per = ending.trips
            trips = (walked - offset) / per
            both = min(max(trips - 1.0, 0.0), 1.0)
            one = min(max(trips, 0.0), 1.0) - both
            return unit(ending.ends) * both + unit(ending.only) * one

        return programs * sum(corrected(role, ending) for role in self.roles for ending in role.endings)

    def read(self, at: int, stated: Stated, programs: int) -> float:
        """The bytes a launch's copies read of the buffer at `at` (`Work.device_reads`): its walk's reads
        (`_walked`), so a role copying a buffer another does not adds none of its reads or steps to it (the
        review of k01-86; Train 1527's review, K-F2: the busiest role's reads at every step, shared by the
        roles' read ratio, read a 512-byte row one role copied once a step as 683 bytes); its producers'
        stream's reads as often as they stream (`streams`), its reads outside its walks each of its
        `programs`', and a tile's its `tiles` times."""
        def of(work: Work) -> float:
            return work.device_reads[at] if at < len(work.device_reads) else 0.0

        walked = self._walked(of, stated, programs)
        return (walked + of(self.fixed) * programs + of(self.streamed) * self.streams(stated.steps, programs)
                + of(self.tiled) * (stated.tiles or 0))

    def _walked(self, of: Callable[[Work], float], stated: Stated, programs: int) -> float:
        """Read bytes forced by loop counts and the available aggregate steps. Count each proved loop
        at its own rate first. Every other step could belong to the cheapest unresolved loop, even
        if it reads nothing. A counted segment constrains that choice across all roles together;
        estimated segment shares and a collapse that lost loop order cannot do so.
        """
        totals = (stated.steps,)
        if isinstance(stated.segments, SegmentSteps):
            counts = stated.segments.counts
            if counts and all(role.ordered and len(role.walks) % len(counts) == 0 for role in self.roles):
                totals = counts
        read = 0.0
        for segment, total in enumerate(totals):
            known = copied = 0.0
            least = None
            for role in self.roles:
                size = len(role.walks) // len(totals)
                for at in range(segment * size, (segment + 1) * size):
                    count = role.proven[at] if role.proven else None
                    rate = of(role.walks[at])
                    if count is None:
                        least = rate if least is None else min(least, rate)
                    else:
                        known += count
                        copied += count * rate
            if least is None and known and not stated.bounded:
                # All counts are known: retain the existing proportional normalization to stated steps.
                read += total * copied / known
            else:
                read += programs * copied
                if least is not None and not stated.bounded:
                    read += max(0.0, total - programs * known) * least
        return read

    def paths(self, steps: float, tiles: float = 1) -> tuple[Chain, ...]:
        """A program's dependent paths: each warpgroup's work outside its walks followed by a tile's work
        `tiles` times and a step of its walk `steps` times (`cost.followed`), the warpgroups side by side
        (`Work.__add__`): a role finishing a tile beside one walking the next, as a persistent launch's turns
        let them (`persistent.tiled`; the one tile of fill or drain its roles do not overlap left out)."""
        def walked(role: Role, stepped: Work | None) -> Work:
            step = () if stepped is None else tuple(chain.times(steps) for chain in stepped.chains)
            tile = tuple(chain.times(tiles) for chain in role.tiled.chains)
            return Work(chains=followed(followed(role.fixed.chains, tile), step))

        return sum(map(walked, self.roles, self.stepped), Work()).chains


class Ending(NamedTuple):
    """A walk's loop's end trips past its steady ones' (`_Counting.loop`, where a guard reads which trip it
    is): its first and last trips' work past two steady trips' (`ends`), a program's that walks it two trips
    or more; its one trip's past a steady one's (`only`), a program's that walks it one; how its trips follow
    from the steps it walks (`trips`, `(offset, per)`: `(steps - offset) / per` trips, its steady trip
    marking `per` steps and its first and last together `2 per + offset`; a walk of a step a trip `(0, 1)`,
    one whose last trip marks none, a drain, `(-1, 1)`); and the loop among its role's walks it ends (`walk`,
    `Role.walks`' index), whose segment's share of the steps it walks (`Emitted.segments`), None for every
    step of the walk (a conditional's arms' together)."""

    ends: Work
    only: Work
    trips: tuple[float, float]
    walk: int | None = None


class Choice(NamedTuple):
    """A conditional's arms' walk ends (`_Counting.cond`): each arm's endings (`Ending`, or a nested
    conditional's) priced apart at its own loops' shares and trips (`Emitted.ended`), beside the arm's own
    work outside its walks (`held`), then combined as the conditional's arms are (`combined`), less their
    work so combined (the launch's work outside its walks holds it): the most any arm takes where its data
    decides which runs, so an arm's ends ride with its own work (the review of K01-90) and two arms' ends
    never add (the review of K01-95); weighed by `weights` where a share's issue picks the arm
    (`Stated.issued`)."""

    arms: tuple[tuple["Ending | Choice", ...], ...]
    held: tuple[Work, ...]
    weights: tuple[float, ...] | None = None

    def combined(self, prices: Sequence[float]) -> float:
        """`prices`, one an arm, as the conditional combines its arms: their most, or their sum at
        `weights`."""
        if self.weights is None:
            return max(prices)
        return sum(price * weight for price, weight in zip(prices, self.weights, strict=True))

    def _work(self, works: Sequence[Work]) -> Work:
        """`works`, one an arm, combined as `combined` combines their prices, unit by unit."""
        if self.weights is None:
            return most(works)
        return sum((repeated(work, weight) for work, weight in zip(works, self.weights, strict=True)), Work())

    @property
    def ends(self) -> Work:
        """Its arms' first and last trips' work past two steady trips', combined (`combined`)."""
        return self._work([sum((ending.ends for ending in arm), Work()) for arm in self.arms])

    @property
    def only(self) -> Work:
        """Its arms' one trip's work past a steady trip's, combined (`combined`)."""
        return self._work([sum((ending.only for ending in arm), Work()) for arm in self.arms])


@dataclasses.dataclass(frozen=True)
class Role:
    """One warpgroup's work as a kernel body emits it: outside its walks (`fixed`: a loop of no walk step's
    trip counted once), and one step of each walk's loop (`walks`, in the order it emits them: a walk's
    segments each a loop of its own)."""

    fixed: Work
    walks: tuple[Work, ...]
    tiled: Work = dataclasses.field(default_factory=Work)
    """One tile's work of a loop its persistent launch visits its tiles by (`derivative_kinds.TileVisit`
    marks) and no walk step marks: a role finishing each tile (an epilogue's read-out and stores), its walk's
    tiles their steps' (`walks`)."""
    endings: tuple["Ending | Choice", ...] = ()
    """Its walks' loops' end trips' work past steady trips' (`Ending`, `_Counting.loop`, where a guard reads
    which trip it is), each loop's at the trips its own steps take (`Emitted.ended`); a conditional's arms'
    apart (`Choice`)."""
    live: int = 0
    """The most 32-bit registers a thread of it holds its body's values in at once (`_Counting.run`): its
    arrays' at their layouts' registers, its warpgroup accumulators' (`_words`); none of what ptxas adds
    (addresses, indices, temporaries)."""
    streamed: Work = dataclasses.field(default_factory=Work)
    """One step of the stream it loads its consumers' rings by (`derivative_kinds.Streamed` marks, a
    producer's `rings.streamed`), its loads' reads and control a step (`Emitted.streams`)."""
    proven: tuple[float | None, ...] = ()
    """The steps a program of it walks each of its walks (`walks`, alike in order) where its count proves
    them (`emission._proven`: a range of concrete bounds from zero stepped by one, every trip marking the
    same steps exactly), None where it does not (`Emitted._walked`)."""
    ordered: bool = True
    """The original loop order survives; a warp or data-dependent arm may collapse several walks into one."""

    @property
    def ends(self) -> Work:
        """Its walks' first and last trips' work past two steady trips' (`Ending.ends`), every loop's."""
        return sum((ending.ends for ending in self.endings), Work())

    @property
    def only(self) -> Work:
        """Its walks' one trip's work past a steady trip's (`Ending.only`), every loop's."""
        return sum((ending.only for ending in self.endings), Work())

    def step(self, unit: Callable[[Work], float]) -> float | None:
        """One step of the role's walk in `unit` (a `Work` field's reading), its loops' mean (`_mean`), none
        where it walks nothing: a launch stating its walk's segments weighs its loops by them
        (`Emitted.stepped`)."""
        return unit(mean(self.walks)) if self.walks else None


def merged_walk(walks: Sequence[Work]) -> Work:
    """Issue cost remains the loops' mean; a merged step guarantees only the least per-buffer read."""
    if len(walks) == 1:
        return walks[0]
    if not walks:
        return Work()
    least = by_buffer(min, *(walk.device_reads for walk in walks))
    return dataclasses.replace(mean(walks), device_reads=least)


def mean(walks: Sequence[Work], shares: Sequence[float] | None = None) -> Work:
    """A step of `walks`, a role's loops: their steps' mean (`Emitted.stepped`), their paths followed one by
    the next through the ring they share (`cost.followed`), each loop's weight kept, before the mean; or, at
    `shares` (its walk's segments' shares of its steps, `Emitted.segments`), each segment's step, the mean of
    its loops (an equal run of them a segment, in order: a pipelined walk's parts), at its share."""
    if shares is None:
        paths = functools.reduce(followed, (walk.chains for walk in walks))
        return repeated(dataclasses.replace(sum(walks, Work()), chains=paths), 1 / len(walks))
    each = len(walks) // len(shares)
    taken = [repeated(mean(walks[at * each:(at + 1) * each]), share) for at, share in enumerate(shares)]
    paths = functools.reduce(followed, (step.chains for step in taken))
    return dataclasses.replace(sum(taken, Work()), chains=paths)
