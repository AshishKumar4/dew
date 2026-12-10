"""A ring family whose consumers feed their own rings, no producer beside them (`ConsumerFed`): the first
consumer issues every ring's loads between its own steps (`Feed`), every consumer walking them."""

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import jax
from jax.experimental import pallas as pl

from dew.nn.kernels.templates import handoffs, mosaic, resources
from dew.nn.kernels.templates.handoffs import Role, Schedule
from dew.nn.kernels.templates.ring_family import RingFamily
from dew.nn.kernels.templates.rings import Ring, drain, loaded_once, one_depth, stepped_in, unread


@dataclasses.dataclass(frozen=True)
class Feed:
    """A walk's steps `lo` to `hi` (its indices, `walk`'s segment bounds) as a consumer-fed walk reads them
    (`ConsumerFed`), step `index` in the rings' slot of counter `index - first` (`walk`'s `first`, as
    `Slots` takes it): the loading consumer (`loads`, one warpgroup's traced flag) loads each step into
    each of `rings` from its view of `views` at `index - origin` (a plain walk's views take its own
    indices, as a producer's `stream` gives them: `origin` 0; `persist`'s a tile's steps counted from its
    first), the first steps before the walk (`primed`) and each later one once the slot it reuses is given
    back
    (`refilled`, at the given step's counter): by the walk after each step's release, or where `refills`
    is False by the template, at a point of its own (a walk whose turns order its consumers refills past
    the turn that lets the other finish); the loading consumer waits at the walk's end for every slot's
    last release where it `drains` (a plain walk's; `persist` drains after a program's last tile)."""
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
        # A walk whose every operand is a once stream rotates no ring: one step deep, as `_walked` takes it.
        # Its consumers prime and refill every ring a ring ahead at once, so every ring is one depth.
        return one_depth(min((ring.stages for ring in self.rings.values()), default=1),
                         {name: ring.stages for name, ring in self.rings.items()})

    def load(self, index) -> None:
        # A joined pair's slot freed once and its members copied into it (`rings.stepped_in`).
        stepped_in(self.rings, lambda name, ring: ring.turn(index - self.first),
                   lambda name, ring: ring.viewed(self.views[name], index - self.origin))

    def primed(self) -> None:
        """The walk's first steps, a slot each, loaded."""
        for ahead in range(self.stages):
            pl.when(self.loads & (self.lo + ahead < self.hi))(lambda ahead=ahead: self.load(self.lo + ahead))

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
    """A ring family's layout without a producer (`RingFamily`'s otherwise), an instruction family's bundle
    taking it first among its bases (`mosaic_sm90.WgmmaFed`): its
    consumers alone run, the first issuing every ring's loads between its own steps (`Feed`; Mosaic GPU
    elects one of its threads to issue each copy), so each holds its program's entry registers, which no
    raise moves (`resources.entry_registers`: two consumers' 255, where a producer's third warpgroup leaves
    them 168 while the GPU's compile ignores setmaxnreg, `resources.RAISES_HONORED`). SETMAXNREG-FFI3-h100:
    attention's dK/dV at two consumers so, 0.732 ms, against 1.588 ms with a producer at 168 registers,
    spilling. Its streams run through `persist`, or a plain walk over a `Feed` (`fed`) every consumer walks
    whole (no `passed`: a consumer's steps are every consumer's); it takes no cluster (a multicast ring's
    loads are each program's producer's)."""

    takes_pingpong = False  # its first consumer issues every ring's loads, its partner's tiles' too
    reads_settled = False  # its loads its consumer's, which waits at its start
    cluster = 1
    stages_over_rings = True  # its rings the program's, its consumers their only readers
    # A walk reading no step ahead (`walk`), whatever its issuer issues ahead (`Issuer.issues_ahead`).
    issues_ahead = False
    feeds_itself = True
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


    def roles(self, consumers: int, producer: int | None = None) -> Schedule:
        # Every warpgroup a consumer, its value the program's, for a scope after the walk's.
        return Schedule((Role("consumer", consumers),))

    def stream(self, streams, views: dict, lo, hi, *, again=None) -> None:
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

    def walk[C](self, streams, segments, start: C, shapes: tuple, interpret: bool, *,
                first: jax.Array | int = 0, in_flight: int = 0, initial: tuple | None = None,
                unrolled: bool = False, products: Sequence[mosaic.Product] = (),
                reads_ahead: tuple[str, ...] = (), deferred: Sequence[str] = (),
                drain: Callable | None = None) -> tuple[C, tuple[jax.Array, ...]]:
        if mosaic.ahead_streams(products) or reads_ahead or deferred or drain is not None:
            raise NotImplementedError(f"{self.name} feeds its own rings: none read ahead or late")
        if not isinstance(streams, Feed):
            raise NotImplementedError(f"{self.name}'s consumers feed their own rings (`fed`)")
        # The walk reads each step at the ring counter its feed loads it at, both from the feed's `lo`; each
        # segment's last steps in flight given back at its end (`_walked`'s drain), each refilling the step a
        # ring ahead (`Feed.refilled`), so a later segment's first steps are loaded before it waits on them.
        first = streams.first
        walked = self._walked(streams.rings, segments, start, shapes, interpret, first=first,
                              in_flight=in_flight, initial=initial, unrolled=unrolled,
                              freed=streams.refilled if streams.refills else None)
        if streams.drains:
            streams.drained()
        return walked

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
