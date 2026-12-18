"""A ring family whose consumers feed their own rings, no producer beside them (`ConsumerFed`): the first
consumer issues every ring's loads between its own steps (`Feed`), every consumer walking them."""

import dataclasses
from collections.abc import Callable, Mapping

import jax
from jax.experimental import pallas as pl

from dew.nn.kernels.templates import handoffs, resources
from dew.nn.kernels.templates.ring_family import RingFamily
from dew.nn.kernels.templates.rings import Ring, drain, loaded_once, one_depth, stepped_in, unread


@dataclasses.dataclass(frozen=True)
class Feed:
    """A consumer-managed ring over [lo, hi). The counter starts at lo - first.
    Views use index - origin. The loader primes the slots and optionally refills
    each on release. Plain walks drain here, persistent walks after the last tile."""
    rings: dict[str, Ring]
    views: dict
    lo: jax.Array
    hi: jax.Array
    loads: jax.Array
    first: jax.Array | int = 0
    origin: jax.Array | int = 0
    refills: bool = True
    drains: bool = False

    @property
    def stages(self) -> int:
        # A walk without a step stream rotates one slot.
        # Its consumers prime and refill every ring a ring ahead at once, so every ring is one depth.
        return one_depth(min((ring.stages for ring in self.rings.values()), default=1),
                         {name: ring.stages for name, ring in self.rings.items()})

    def load(self, index) -> None:
        # A joined pair's slot freed once and its members copied into it (`rings.stepped_in`).
        stepped_in(self.rings, lambda name, ring: ring.turn(index - self.first),
                   lambda name, ring: ring.viewed(self.views[name], index - self.origin))

    def primed(self) -> None:
        """The walk's first steps, a slot each, loaded where they lie before its end: a step its bounds place
        past the end as Python ints is none, its view past its operand (a walk of one step's second: a
        selective scan of a decode step's tokens, one chunk, whose priming raised an out-of-bound slice as
        it traced on every consumer-fed device)."""
        for ahead in range(self.stages):
            step = self.lo + ahead
            if isinstance(step, int) and isinstance(self.hi, int) and step >= self.hi:
                return
            pl.when(self.loads & (step < self.hi))(lambda step=step: self.load(step))

    def refilled(self, counter) -> None:
        """The step at ring counter `counter`, its slots given back, has them take the walk's step a ring
        ahead where it has one: its load waits until every consumer has given them back (`Ring.load`), past
        every read of them, so its copies take no warpgroup barrier (`unread`)."""
        ahead = counter + self.first + self.stages
        with unread():
            pl.when(self.loads & (ahead < self.hi))(lambda: self.load(ahead))

    def drained(self) -> None:
        """The loading consumer's wait for the release of each slot the walk filled last (`drain`), so no
        slot is reused or freed while another consumer reads it."""
        pl.when(self.loads)(lambda: drain(self.rings.values(), self.hi - self.first))


class ConsumerFed[Accumulator](RingFamily[Accumulator]):
    """The first consumer loads all rings. Every warpgroup walks every step, keeping
    its entry registers. Use where a separate producer would leave too few registers
    for the consumer. A shared multicast cluster requires a dedicated producer."""

    takes_pingpong = False  # its first consumer issues every ring's loads, its partner's tiles' too
    reads_settled = False  # its loads its consumer's, which waits at its start
    cluster = 1
    stages_over_rings = True  # its rings the program's, its consumers their only readers
    # A walk reading no step ahead (`walk`), whatever its issuer issues ahead (`Issuer.issues_ahead`).
    issues_ahead = False
    feeds_itself = True
    loads_on_role = False  # every warpgroup a consumer, its value the program's (`roles`)
    gathers_rows = True  # the loading consumer, a whole warpgroup, gathers a step's rows (`gathered.Ring`)
    walks_streamed = True  # every consumer walks each streamed step over its own feed (`walk_own`)
    loader = 0
    """The consumer that issues the loads."""

    def taken_once(self, held: dict, views: Mapping, wg, epoch=0) -> dict:
        # Its loads its loading consumer's: a walk's once streams too, at its turn (a persistent tile's, a
        # slot free once every consumer has walked the tile before), before the walk's first step.
        pl.when(wg == self.loader)(lambda: loaded_once(held, views, epoch))
        return super().taken_once(held, views, wg, epoch)

    def registers(self, consumers: int, programs: int = 1, producer: int | None = None,
                  joined: tuple = ()) -> int:
        handoffs.runs_alone(self.name, joined)
        return resources.entry_registers(consumers, programs)


    def stream(self, streams, views: dict, lo, hi, *, again=None, counted=0) -> None:
        raise NotImplementedError(f"{self.name}'s consumers feed their own rings (`fed`)")

    def passed(self, streams, lo, hi, *, first: jax.Array | int = 0, between=None) -> None:
        raise NotImplementedError(f"{self.name}'s consumers each walk every step of their rings (`fed`)")

    def walk_own[R](self, streams, views: dict, own: tuple, streamed: tuple, wg,
                    walk: Callable[..., R], *, between=None, counted=0, common: bool = False) -> R:
        # Every consumer walks each streamed step over its own feed: no partner reads a step it skips.
        del own, between, common
        lo, hi = streamed
        return walk(self.fed(streams, views, lo, hi, wg, counted=counted), lo, hi, lo - counted)

    def fed(self, streams: dict[str, Ring], views: dict, lo, hi, wg, *,
            refills: bool = True, counted=0) -> "dict[str, Ring] | Feed":
        """`RingFamily.fed`: a `Feed` of steps `lo` to `hi` from `views`, its ring counters from `lo`
        `counted` turns on (the walk's `first`: a decided walk's second pass, `after_walk.Decided`), its first
        steps primed by the loading consumer, drained at its walk's end."""
        feed = Feed(streams, views, lo, hi, wg == self.loader, first=lo - counted, refills=refills,
                    drains=True)
        feed.primed()
        return feed


    def _tile_streams(self, rings: dict[str, Ring], counter, steps, views: dict,
                      wg) -> "dict[str, Ring] | Feed":
        # The tile's steps as its loading consumer feeds them, the first ones primed.
        feed = Feed(rings, views, counter, counter + steps, wg == self.loader, origin=counter)
        feed.primed()
        return feed

    def _ended(self, rings: dict[str, Ring], end, wg, *, held: dict[str, Ring], turned) -> None:
        # The loading consumer has seen every release but the last ring's worth: it waits for those too, so
        # no slot is reused or freed while another consumer reads it, and every release is seen; its once
        # rings' last turn alike.
        pl.when(wg == self.loader)(lambda: drain(rings.values(), end))
        pl.when(wg == self.loader)(lambda: drain(held.values(), turned))
