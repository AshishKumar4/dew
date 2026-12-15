"""A scan's count replayed (`emission._Counting.scanned`): a scan counted again where its count would run as
it ran before (the same equation, the same values and value numbers in, the same count around it, the same
copies, products and fences in flight) takes what that count made (its loop, what it left in flight and
recorded) and runs none of its trips. A launch's body walks its tokens a stage at a time, each stage's walk
the same short scans at the same values: a short conv's backward counted 171 scans of 11 equations, its
count 7.9 s of a cold start, each scan of a stage's walk counted again for each of its 33 stages.

A count reads nothing but its key: the scan's operands as the count holds them (`frozen`: a value by its
type and value, an array by its bytes) and their value numbers, the count's places, scope, sites, the
values handed it and the registers around it, the static work its scope has hoisted (`hoisted`, `numbered`
by identity: a replay hoists none again, as a count run again finds them hoisted), what it holds in flight
(`in_flight`), and whether the arrivals its waits read are settled. A scan whose count moved what no replay
restores (work outside its loops, a walk, a walk's end, its order) is never replayed; nor while a count
records its program points (`emission.live_points`), each run's its own. `afresh` counts every trip again:
what a replay must equal."""

import contextlib
import contextvars
import dataclasses
from collections.abc import Hashable, Iterator

import numpy as np

from dew import _records

_AFRESH: contextvars.ContextVar[bool] = contextvars.ContextVar("scans_afresh", default=False)
"""Whether a scan's count runs its trips however it was counted before (`afresh`)."""

_REPLAYED: contextvars.ContextVar[list | None] = contextvars.ContextVar("scans_replayed", default=None)
"""The scans replayed within a `replays` block, each by its equation."""


@contextlib.contextmanager
def afresh() -> Iterator[None]:
    """Within the block, every scan's count runs its trips (`emission._Counting.scanned`), none replayed."""
    with _records.scoped(_AFRESH, value=True):
        yield


@contextlib.contextmanager
def replays() -> Iterator[list]:
    """Within the block, each scan a count replays, by its equation, in the list it yields."""
    replayed: list = []
    with _records.scoped(_REPLAYED, replayed):
        yield replayed


def frozen(value) -> Hashable | None:
    """`value` as a key states it: an array by its dtype, shape and bytes, a sequence by its members, any
    other by its type and itself (1 and 1.0 and True apart); None where any part of it is no key (a value
    no hash names)."""
    if isinstance(value, np.ndarray | np.generic):
        return "array", value.dtype.str, np.shape(value), np.asarray(value).tobytes()
    if isinstance(value, list | tuple):
        members = tuple(frozen(each) for each in value)
        return None if None in members else (type(value).__name__, members)
    return (type(value), value) if isinstance(value, Hashable) else None


def _held(count) -> dict:
    """What `count` holds in flight that its next equations' waits read: its products issued, what lands on
    each barrier and the slots it landed in, its one-slot copies' tails, a TPU core's copies, their seconds
    and the semaphores it waited before, and its synchronous products, stores and fence."""
    return {"issued": count.issued, "landing": count.landing, "tails": count.tails, "slots": count.slots,
            "dmas": count.dmas, "ran": count.ran, "waits": count.waits, "waited_before": count.waited_before,
            "synchronous": count.synchronous}


def _copied(held: dict) -> dict:
    """`held` (`_held`'s), each container its own copy, so no two counts share one."""
    synchronous = held["synchronous"]
    return {**held, "issued": list(held["issued"]), "landing": dict(held["landing"]),
            "tails": dict(held["tails"]), "slots": {at: set(slots) for at, slots in held["slots"].items()},
            "dmas": dict(held["dmas"]), "waited_before": set(held["waited_before"]),
            "synchronous": dataclasses.replace(synchronous, pending=list(synchronous.pending),
                                               refs=set(synchronous.refs))}


def _in_flight(count) -> Hashable:
    """What `count` holds in flight (`_held`) as a key states it, and its order."""
    held, synchronous = _held(count), count.synchronous
    return (tuple(held["issued"]), tuple(held["landing"].items()), tuple(held["tails"].items()),
            tuple((at, frozenset(slots)) for at, slots in held["slots"].items()), tuple(held["dmas"].items()),
            held["ran"], held["waits"], frozenset(held["waited_before"]),
            (tuple(synchronous.pending), synchronous.stored, frozenset(synchronous.refs), synchronous.fenced),
            count.ordered)


def key(count, equation, values: list, given: list) -> Hashable | None:
    """The key a count of scan `equation` over `values` (`given`, their value numbers) by `count` runs as
    (the module's docstring); None where no replay may stand for it (`afresh`, an operand no key states)."""
    held = frozen(values)
    if _AFRESH.get() or held is None:
        return None
    return (equation, held, tuple(given), tuple(sorted(count.places.items(), key=repr)), id(count.scope),
            tuple(count.sites), count.handing, count.handed_constants, count.allocated, count.around,
            count.lanes, count.issuing, count.guaranteed, id(count.leaving), id(count.hoisted),
            id(count.numbered), count.shared.arrivals.ready, _in_flight(count))


def _moved(count) -> tuple:
    """What a scan's count may move that no replay restores: work outside its loops, its walks, their ends
    and its order."""
    return (count.fixed, count.tiled, count.streamed, len(count.walks), len(count.proven), len(count.endings),
            count.ordered)


@dataclasses.dataclass(frozen=True)
class Counted:
    """A scan's count as `Recording` took it: its loop (`emitted.Loop`, which its enclosing count ends), what
    it left in flight (`held`), the buffers it touched, the waits and landings it recorded for its arrivals,
    the most registers it held, its body's returned value numbers and its outputs."""

    equation: object
    loop: object
    held: dict
    touched: frozenset
    waits: frozenset
    landed: tuple
    peak: int
    returned: tuple
    outputs: tuple

    def replayed(self, count) -> list:
        """The scan's outputs, `count` left as its count left it: what it holds in flight, its arrivals'
        records, its peak, its returned value numbers, and its loop ended within it."""
        held = _copied(self.held)
        count.issued, count.landing, count.tails = held["issued"], held["landing"], held["tails"]
        count.slots, count.dmas = held["slots"], held["dmas"]
        count.ran, count.waits = held["ran"], held["waits"]
        count.waited_before, count.synchronous = held["waited_before"], held["synchronous"]
        count.shared.touched.update(self.touched)
        arrivals = count.shared.arrivals
        arrivals.waits.update(self.waits)
        for barrier, loop, work in self.landed:
            arrivals.landed.setdefault(barrier, {})[loop] = work
        count.peak = max(count.peak, self.peak)
        count.returned = list(self.returned)
        count.ended(self.loop, walks=False)
        if (replayed := _REPLAYED.get()) is not None:
            replayed.append(self.equation)
        return list(self.outputs)


class Recording:
    """A scan's count being taken (`emission._Counting.scanned`): what `count` held before it, and its
    `Counted` once taken (`counted`)."""

    def __init__(self, count):
        arrivals = count.shared.arrivals
        self.moved = _moved(count)
        self.touched = frozenset(count.shared.touched)
        self.waits = frozenset(arrivals.waits)
        self.landed = {barrier: dict(loops) for barrier, loops in arrivals.landed.items()}
        self.peak = count.peak
        # The most registers the scan's own count holds, apart from what its enclosing count held before.
        count.peak = 0

    def counted(self, count, equation, loop, outputs: list) -> Counted | None:
        """The scan's count as it left `count` (`loop`, its trips' loop, which `count` has yet to end), and
        `count`'s peak restored past it; None where it moved what no replay restores (`_moved`)."""
        peak, count.peak = count.peak, max(self.peak, count.peak)
        if _moved(count) != self.moved:
            return None
        arrivals = count.shared.arrivals
        landed = tuple((barrier, at, work) for barrier, loops in arrivals.landed.items()
                       for at, work in loops.items() if self.landed.get(barrier, {}).get(at) is not work)
        return Counted(equation, loop, _copied(_held(count)), frozenset(count.shared.touched) - self.touched,
                       frozenset(arrivals.waits) - self.waits, landed, peak, tuple(count.returned or ()),
                       tuple(outputs))
