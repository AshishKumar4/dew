"""A data-decided loop's trips as a kernel body's count holds them (`emission._Counting.loop`): its range's
bounds, concrete where the count knows them (`known`), else the atom that gives them (`Same`), and a trip's
place within it (`Place`), at which a step's guards on its place and its parity are read concretely: its
steady trip and its ends (`PLACES`, `ENDS`), each at the parities it may take (`parities`) where its range
may take it (`takes`); and each role's share of a launch's walk steps where its loops' ranges establish it
(`shares`)."""

import dataclasses
from collections.abc import Callable, Iterator, Sequence

import numpy as np
from jax import lax
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import primitives as gpu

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


type Walked = tuple | None
"""A walk as a role's count found it (`emission._Counting.walked`): its loop's range's start and stop as the
count holds them (`Bound`; None for a loop over no range), the steps its steady trip marks and the steps
its first and last trips mark past two steady ones' (what decides the steps it walks, whichever loop walks
them); a warpgroup's warps' walk `("warps", ...)` its walking warps' walks; None where the count found it
otherwise (a data-decided conditional's arms' walks, a walk within a loop of no walk)."""


def shares(walked: Sequence[tuple[Walked, ...]], decided: Callable[[], frozenset]
           ) -> tuple[float, ...] | None:
    """Each role's share of a launch's walk steps (`cost.Stated.steps`, its walking roles' together), its
    walks `walked`, where the count establishes it: each its own where every walking role's ranges'
    bounds are concrete (a role walking one step of four beside another walking three: the review of
    #4876, F1); alike where every walking role walks loops of the same ranges, marking alike, that no
    value a role's place may decide bounds (`decided`); None where it establishes neither
    (`Emitted.read` then charges a buffer's reads no more than any split of the steps makes)."""
    walking = [walks for walks in walked if walks]
    if not walking or any(walk is None for walks in walking for walk in walks):
        return None
    counts = [count for walks in walking if (count := _steps(walks)) is not None]
    if len(counts) == len(walking) and (total := sum(counts)) > 0:
        each = iter(count / total for count in counts)
        return tuple(next(each) if walks else 0.0 for walks in walked)
    if all(walks == walking[0] for walks in walking) and not set(_atoms(walking[0])) & decided():
        return tuple(1 / len(walking) if walks else 0.0 for walks in walked)
    return None


def _steps(walks: Sequence[Walked]) -> int | None:
    """The steps a program of a role walks its `walks` (`Walked`) where their ranges' bounds are concrete,
    each loop's trips at the steps they mark; None where any is not (a warps' walk among them)."""
    total = 0
    for walk in walks:
        if walk is None or isinstance(walk[0], str):
            return None
        start, stop, per, ends = walk
        lo, hi = known(start), known(stop)
        if lo is None or hi is None or (ends and hi - lo < 2):
            return None
        total += max(0, hi - lo) * per + (ends if hi > lo else 0)
    return total


def _atoms(walks: Sequence[Walked]) -> Iterator:
    """The atoms giving `walks`' ranges' bounds where the count holds them unknown (`Same`)."""
    for walk in walks:
        if walk is None:
            continue
        if isinstance(walk[0], str):
            yield from (atom for inner in walk[1] for atom in _atoms(inner))
            continue
        yield from (bound.atom for bound in walk[:2] if isinstance(bound, Same))


def decided(jaxpr: jax_core.Jaxpr, axes: frozenset) -> frozenset:
    """The values of a kernel body `jaxpr` and of the jaxprs it nests that a role's place along `axes` may
    decide: an index along one (`lax.axis_index`) and every value made from one, over-approximated (every
    input of the jaxprs an equation nests where it takes or makes one), so a range none of them bounds steps
    alike in every role (`shares`)."""
    found: set = set()

    def reads(atoms) -> bool:
        return any(isinstance(atom, jax_core.Var) and atom in found for atom in atoms)

    def walked(jaxpr: jax_core.Jaxpr) -> None:
        for equation in jaxpr.eqns:
            name = equation.params.get("axis_name")
            taken = reads(equation.invars) or (
                equation.primitive in (lax.axis_index_p, gpu.fresh_axis_index_p)
                and (name[0] if isinstance(name, tuple) and len(name) == 1 else name) in axes)
            inners = list(_nested(equation))
            for inner in inners:
                if taken:
                    found.update(inner.invars, inner.constvars)
                walked(inner)
            if not taken and any(reads(inner.outvars) for inner in inners):
                # A value made inside from a place (a loop's carry among them): every input decided.
                taken = True
                for inner in inners:
                    found.update(inner.invars, inner.constvars)
                    walked(inner)
            if taken:
                found.update(equation.outvars)

    walked(jaxpr)
    return frozenset(found)


def _nested(equation) -> Iterator[jax_core.Jaxpr]:
    """The jaxprs `equation` nests in its parameters (a loop's, a branch's, a scope's, a warps' body: on JAX
    0.12 a jaxpr carries its own constants)."""
    for value in equation.params.values():
        for each in value if isinstance(value, tuple) else (value,):
            if isinstance(each, jax_core.Jaxpr):
                yield each
