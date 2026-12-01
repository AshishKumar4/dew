"""A data-decided loop's trips as a kernel body's count holds them (`emission._Counting.loop`): its range's
bounds, concrete where the count knows them (`known`), else the atom that gives them (`Same`), and a trip's
place within it (`Place`), at which a step's guards on its place and its parity are read concretely: its
steady trip and its ends (`PLACES`, `ENDS`), each at the parities it may take (`parities`) where its range
may take it (`takes`)."""

import dataclasses

import numpy as np
from jax import lax

from dew.nn import programs


@dataclasses.dataclass(frozen=True)
class Same:
    """A value the count holds by the atom that gives it where its value is unknown (a loop's range's bound
    read inside its body), so a guard comparing a step's place with it is read (`Place`)."""

    atom: object


type Bound = int | np.integer | Same
"""A range's bound as the count holds it: its concrete value, else the atom that gives it (`Same`)."""


def known(bound) -> int | None:
    """A range's bound as the count holds it, where it holds it concretely (`programs.integral_scalar`): its
    integer; None for any other (a `Same`, a trip's place, an unknown)."""
    return int(bound) if programs.integral_scalar(bound) else None


def runs(start, stop) -> bool:
    """Whether a range from `start` to `stop`, as the count holds them, takes a trip: both known, apart."""
    lo, hi = known(start), known(stop)
    return lo is not None and hi is not None and hi > lo


@dataclasses.dataclass(frozen=True)
class Place:
    """A data-decided loop's trip counter (a `fori_loop`'s) as one of its trips holds it, `plus` past it: its
    first trip (`at` "first"), its last ("last"), one between ("steady") or the one trip of a range of one
    ("only": its first and its last), at its `parity`; `start` and `stop` its range's bounds as the count
    holds them. A step's guard on its place (`index == lo`,
    `index + 1 < hi`: a walk's first step opening its own slots, every step but the last reading the next's,
    `rings.Slots`) and on its parity (`index % 2`: the accumulator of two a step issues ahead into) read
    concretely at each."""

    at: str
    start: Bound
    stop: Bound
    parity: int
    plus: int = 0
    consulted: set[str] = dataclasses.field(default_factory=set, compare=False, repr=False)
    """What a trip's count read of it: "at" where a guard read which trip it is, "parity" where its
    remainder by two; every place of one trip (`plus` past it) records into one."""

    def compared(self, primitive, other) -> bool | int | None:
        """`self <primitive> other` where the place decides it: equal to its range's start at its first
        trip alone, one past it short of its range's stop at every trip but its last, its remainder by two
        its parity; None otherwise."""
        if primitive is lax.eq_p and self.plus == 0 and other == self.start:
            self.consulted.add("at")
            return self.at in ("first", "only")
        if primitive is lax.lt_p and self.plus == 1 and other == self.stop:
            self.consulted.add("at")
            return self.at not in ("last", "only")
        if primitive is lax.rem_p and other == 2:
            self.consulted.add("parity")
            return (self.parity + self.plus) % 2
        return None


PLACES = ("steady", "first", "last")
"""The trips a data-decided loop's guards on its place tell apart (`Place`) whose work a walk counts, its
steady trip first, each counted at the parities it may take and their mean taken (`parities`)."""

ENDS = ("first", "last", "only")
"""The trips of a data-decided loop past its steady one (`Place`): its first, its last, and the one trip of a
range of one, each of whose accesses touch (`Emitted.touched`) and whose reads bound every trip's
(`by_buffer`'s least)."""


def parities(at: str, start: Bound, stop: Bound) -> tuple[int, ...]:
    """The parities a trip `at` of a range from `start` to `stop` may take (`Place.parity`, its index's): a
    first trip's its start's, a last trip's its stop's less one, a range of one's either, where the count
    holds that bound; either where it holds none (the review of K01-88: an odd first trip of a range from 0
    read a buffer no run reads)."""
    lo, hi = {"first": (known(start), None), "last": (None, known(stop)),
              "only": (known(start), known(stop))}[at]
    index = lo if lo is not None else None if hi is None else hi - 1
    return (index % 2,) if index is not None else (0, 1)


def takes(at: str, start: Bound, stop: Bound) -> bool:
    """Whether a range from `start` to `stop` may take a trip `at` (`ENDS`): a first and a last one where it
    may run two trips or more, its one where it may run one; any where the count holds no bound."""
    lo, hi = known(start), known(stop)
    if lo is None or hi is None:
        return True
    return hi - lo == 1 if at == "only" else hi - lo >= 2
