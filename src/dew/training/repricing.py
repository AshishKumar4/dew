"""What an update of a fitted step costs (`Updated`, `staged`), which a fit search prices other places
against (`Priced`, `dew.training.planning.FitSearch.repriced`): its compiled programs' work as their
partitioned modules state it beside what its compile exchanges between devices, its weights' gathers and
every other collective, each on the links its device groups cross; and the least any place of the step
takes an update (`Floor`), which a place not compiled yet is screened by (row 21183)."""

from __future__ import annotations

import dataclasses
import enum
import logging
import math
from collections.abc import Callable, Generator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np

from dew._devices import is_gpu
from dew.nn.kernels.generation import device_target
from dew.telemetry.instrumentation import (
    Exchange,
    Exchanged,
    WeightGather,
    counting,
    exchanged,
    launching,
    traffic,
)
from dew.training.memory import pipelines

if TYPE_CHECKING:
    from jax.sharding import Mesh, Sharding

    from dew._records import JSON
    from dew.nn.kernels.targets import GpuTarget
    from dew.training.ladder import Rung
    from dew.training.planning import FitSearch, Planned

_log = logging.getLogger(__name__)


def compiled_seconds(executable: jax.stages.Compiled, target: GpuTarget) -> float | None:
    """The seconds one device's call of `executable` takes at most of the work its compiled, partitioned
    module states: its hardware FLOPs (`counting`, a loop's body at its trips) over `target`'s dense bf16
    peak beside the bytes its kernels move (`traffic`) over its memory's rate; an estimate, no bound of its
    elapsed time. None where `target` states neither rate or its module states neither (row 21183: the
    uncompiled, unpartitioned program's roofline counted intermediates XLA fuses away, and work it
    removes)."""
    peak, rate = target.bf16_peak, target.memory_rate
    if not (peak and rate):
        return None
    # Its traffic asked first, so a count not yet begun reads both from one read of its module.
    moving = traffic(executable)
    counted, moved = counting(executable).result(), moving.result()
    if counted is None or moved is None:
        return None
    return max(counted.hardware / peak, moved / rate)


def update_seconds(programs: Sequence[tuple[jax.stages.Compiled, float]], target: GpuTarget) -> float | None:
    """The seconds a step's loader batch takes a device (`compiled_seconds`): each of its `programs` at the
    calls the batch makes of it (`scheduled`: its microbatch's, its prepare's, its
    commit's; row 19026); None where any is unread."""
    each = [(compiled_seconds(program, target), calls) for program, calls in programs]
    if any(seconds is None for seconds, _ in each):
        return None
    return sum(calls * seconds for seconds, calls in each if seconds is not None)


def gated(executable: jax.stages.Compiled, prepare: jax.stages.Compiled | None) -> bool:
    """Whether a step compiled to `executable`, its batch prepared by `prepare`, gates its commit on the
    devices: its prepare states the step's admission (its second output), or its step's last output names one
    (`Committed.admitted`), so its commit is called after each microbatch and reads there whether the window
    filled (`dew.training.planning.Planned.dispatch`); else the host counts the window and calls its commit
    as it fills."""
    from dew.training.transaction import Committed

    last = executable.output_shardings[5]
    return ((prepare is not None and prepare.output_shardings[1] is not None)
            or (isinstance(last, Committed) and last.admitted is not None))


def scheduled(executable: jax.stages.Compiled, split: int, accumulation: int,
              prepare: jax.stages.Compiled | None = None, commit: jax.stages.Compiled | None = None
              ) -> list[tuple[jax.stages.Compiled, float]]:
    """Each program a step's loader batch calls, and how many times, as its plan's dispatch calls them
    (`dew.training.planning.Planned.dispatch`): its microbatch's `split` times, its prepare once, and its
    commit after each microbatch where gated on the devices (`gated`), else once an update, at the last of
    its `accumulation` loader batches (row 21392: an accumulated step's commit priced once a batch cost its
    update `accumulation` times over)."""
    commits = float(split) if gated(executable, prepare) else 1 / accumulation
    return [(executable, float(split)), *([(prepare, 1.0)] if prepare is not None else []),
            *([(commit, commits)] if commit is not None else [])]


class Floor(NamedTuple):
    """The fewest seconds an update of a step takes a device at any place and split, read off one compile
    of it (`floor`, row 21183): a bound, which a place is screened by before it compiles (`FitSearch.cheaper`)
    and a finer split priced by before it does (`outpaced`). Each term is work no place of the step
    can do less of: its model's FLOPs an update (`flops`: `StepFlops.model`, none of a remat's recomputation
    nor of a loop counted at its bound) at the fastest of the arithmetics its products issue, which its
    split and its remat change none of (`_fastest`); and of each
    microbatch's call, the weights it gathers, which no place at a split it does not fold gathers less of a
    call, the bytes of its widest phase's gathers, each run once (a backward's re-gather of a forward's
    never counted twice), read from memory past what its L2 may hold from the call before (`read`), and
    their seconds on the fastest link each crosses (`linked`, none on a link of no rate)."""

    flops: float
    read: float
    linked: float

    def seconds(self, split: int, *, folded: bool) -> float:
        """The fewest seconds an update at `split` microbatches takes: its model's FLOPs beside its calls'
        gathers, one call's where its split gathers once an update (`folded`)."""
        calls = 1 if folded else split
        return max(self.flops, calls * self.read, calls * self.linked)


class Contests(NamedTuple):
    """Which contests of a step's plans its fit admits (`dew.training.contest.admitted`): a challenger's
    beside the plan (`challenged`), its stated steps holding a whole one (`ORDER`); and one deferred, its
    plan's updates alone first (`deferred`, `ALONE`), its steps holding those too. Neither outside a fit, in
    a resumed one, or in one drawing its pass count a microbatch."""

    challenged: bool = False
    deferred: bool = False


class Deferral(NamedTuple):
    """A place a search on attached GPUs held uncompiled beside its plan (`outpaced`'s finer split, or the
    first place a reprice asks, `attempted`): its split, the place as a plan's record states it (`rung`) and
    the fewest seconds an update at it takes (`Floor.seconds`), which a run compiles it at only where its
    plan's timed updates read slower than (`dew.training.contest`): no estimate rules out a faster place,
    only a bound beside a timing does (rows 21183, 21331)."""

    split: int
    rung: Mapping[str, JSON]
    floor: float


def floor(executable: jax.stages.Compiled, split: int, target: GpuTarget, mesh: Mesh,
          rates: Mapping[str, float | None]) -> Floor | None:
    """The `Floor` of the step `executable` runs a microbatch of at `split` microbatches over `mesh`, its
    weight gathers each on the links of `rates` its groups cross (`_link_range`'s fewest), only those its
    compile states (`exchanged`: a plan that states no collective's kind, runs or groups bounds nothing
    here); None where its count, its exchanges or `target`'s rates are unread."""
    peak, rate = _fastest(executable, target), target.memory_rate
    counted = counting(executable).result()
    read = program_exchanges(executable, mesh)
    if not peak or not rate or counted is None or read is None:
        return None
    phases: dict[str, list[tuple[WeightGather, tuple[str, ...]]]] = {}
    for each, axes in crossings(read.gathers, mesh):
        if each.runs[0] >= 1:
            phases.setdefault(each.phase, []).append((each, axes))
    widest = max((sum(each.bytes for each, _ in crossed) for crossed in phases.values()), default=0)
    linked = max((sum(_link_range(each, axes, mesh, rates)[0] for each, axes in crossed)
                  for crossed in phases.values()), default=0.0)
    model = max(counted.model - counted.bounded, 0.0) * split
    return Floor(model / peak, max(widest - (target.l2_bytes or 0), 0) / rate, linked)


def _fastest(executable: jax.stages.Compiled, target: GpuTarget) -> float | None:
    """The fastest peak of `target` among the arithmetics `executable`'s products issue
    (`Launched.arithmetic`, as its operands' types or its kernel's plan state it), which another place or
    split of its step issues alike; the fastest it states at all where a product's is unread or names no
    peak of it; None where it states none."""
    peaks = target.peaks
    if not peaks:
        return None
    launched = launching(executable).result()
    if not launched or any(each.arithmetic not in peaks for each in launched):
        return max(peaks.values())
    return max(peaks[each.arithmetic] for each in launched if each.arithmetic is not None)


def program_exchanges(executable: jax.stages.Compiled, mesh: Mesh) -> Exchanged | None:
    """What a call of `executable` over `mesh` exchanges (`exchanged`): nothing over one device, whose
    program runs no collective, its module unread (row 21328: a Rime compile, which holds no module, was
    priced as none and its search repriced nothing)."""
    from dew.training._candidates import step_weights

    if mesh.size == 1:
        return Exchanged([], [], [], [])
    return exchanged(executable, step_weights(executable))


_PEERS: Mapping[str, Callable[[float, int], float]] = {
    "all-gather": lambda size, group: size * (group - 1) / group,
    "reduce-scatter": lambda size, group: size * (group - 1),
    "all-reduce": lambda size, group: 2 * size * (group - 1) / group,
    "all-to-all": lambda size, group: size * (group - 1) / group,
    "ragged-all-to-all": lambda size, group: size * (group - 1) / group,
    "collective-reduce": lambda size, group: size * (group - 1) / group,
    "collective-permute": lambda size, group: size,
    "collective-broadcast": lambda size, group: size,
    "send": lambda size, group: size,
    "recv": lambda size, group: size,
}
"""The bytes a device sends its group's others in one run of each collective, by the bytes of its result a
device holds (`Exchange.bytes`) and its group's devices, as a ring runs it: a gather the shards its others
hold, a reduce-scatter its whole operand's others' shares, an all-reduce both halves, an all-to-all its
others' rows, a ragged one's as its buffer is sized (an estimate: its rows may fill less of it), a permute,
a broadcast, a send and a receive its buffer to one peer."""


def _link_range(each: WeightGather | Exchange, axes: tuple[str, ...], mesh: Mesh,
                rates: Mapping[str, float | None]) -> tuple[float, float]:
    """The fewest and most seconds one run of the collective `each` takes the links of `axes`, what a device
    sends its group's others (`_PEERS`) over the fastest of them and over the slowest: the one range the
    floor (its fewest) and the estimate both read (row 21333). None for a group of one device; none at
    fewest and unbounded at most across a link of no stated or measured rate, or where its kind or its
    groups are unstated (a plan's exchange, `Exchange.groups` None)."""
    if each.groups is None or each.kind not in _PEERS:
        return 0.0, math.inf
    widest = max(map(len, each.groups), default=mesh.size)
    if widest == 1:  # A group of one device takes nothing.
        return 0.0, 0.0
    figures = [rate for axis in axes if (rate := rates.get(axis))]
    if len(figures) < len(axes):
        return 0.0, math.inf
    sent = _PEERS[each.kind](each.bytes, widest)
    return sent / max(figures), sent / min(figures)


class Priced(NamedTuple):
    """A fit's update as the search prices others against it (`FitSearch.repriced`): its device's `target`,
    `split` and `fewest` seconds (`Updated.least`), which a place is screened by before it compiles, its
    floor at the place's split (`Floor`, `FitSearch.cheaper`, none where unread), and once it fits taken only
    where its own update at most is below (`faster`)."""

    target: GpuTarget
    split: int
    fewest: float
    floor: Floor | None


class Updated(NamedTuple):
    """A fitted step's update (`updated`): the seconds its compiled programs update in (`update_seconds`,
    which prices no link) and a microbatch's exchanges' seconds, its weights' gathers and every other
    collective (`priced_exchanges`), `(fewest, most)` each, those no launch can hide (`exposed`: run as one
    op, or completed as they start) and those its schedule starts apart from their completion with launches
    between (`hideable`): each at its fewest and most runs over its links and through its device's memory,
    one on a link the run states no rate of none at fewest and unbounded at most."""

    seconds: float
    exposed: tuple[float, float]
    hideable: tuple[float, float]

    def least(self, split: int) -> float:
        """An estimate of the fewest seconds it updates in at `split` microbatches: its fewest exposed
        gathers beside the longer of its programs' seconds and its fewest hideable gathers, those at best
        all hidden."""
        return split * self.exposed[0] + max(self.seconds, split * self.hideable[0])

    def most(self, split: int) -> float:
        """An estimate of the seconds it updates in at `split` microbatches, its most gathers none hidden:
        a compile-only search's (`faster`), no bound of its elapsed time."""
        return self.seconds + split * (self.exposed[1] + self.hideable[1])


type Crossing = tuple[WeightGather | Exchange, tuple[str, ...]]
"""A collective and the mesh axes its device groups span (`crossings`)."""


class Staged(NamedTuple):
    """A fitted step's update as one process reads it before any link is asked (`staged`): its compiled
    programs' seconds (`update_seconds`) and what it exchanges, each with the axes it crosses
    (`crossings`), whose links every process asks together (`FitSearch.update_priced`), beside its
    device's memory rate (`memory`)."""

    seconds: float
    crossings: list[Crossing]
    memory: float

    def updated(self, mesh: Mesh, rates: Mapping[str, float | None]) -> Updated:
        """Its update (`Updated`), each exchange on its axes' links at their rates of `rates`
        (`priced_exchanges`)."""
        return Updated(self.seconds, *priced_exchanges(self.crossings, mesh, rates, self.memory))


def staged(programs: Sequence[tuple[jax.stages.Compiled, float]], target: GpuTarget, mesh: Mesh
           ) -> Staged | None:
    """The update of a step over `mesh` whose loader batch calls `programs` so (`update_seconds`), the
    first its microbatch's, as their compiles state it (`Staged`), what each program exchanges
    (`program_exchanges`) at the calls a batch makes of it, read as a microbatch's share (the microbatch's own
    calls a batch, its split, the unit its update is priced in, `Updated`): a prepare's once a batch, a
    commit's once an update (row 21446: a commit's folds of its handed copies' partial sums, a reduce-scatter
    and an all-reduce, were priced as none); None where a program's count or what it exchanges is unread,
    or its device states no memory rate."""
    seconds = update_seconds(programs, target)
    reads = [(program_exchanges(program, mesh), calls) for program, calls in programs]
    if seconds is None or not target.memory_rate:
        return None
    split = programs[0][1]
    crossed: list[Crossing] = []
    for read, calls in reads:
        if read is None:
            return None
        share = calls / split
        crossed.extend((each._replace(runs=(each.runs[0] * share, each.runs[1] * share)), axes)
                       for each, axes in crossings([*read.gathers, *read.unweighed, *read.others], mesh))
    return Staged(seconds, crossed, target.memory_rate)


def reprices(mesh: Mesh, candidates: Sequence[int], pipelined: bool) -> bool:
    """Whether a search over `mesh` may price a fit against another place (`FitSearch.repriced`,
    `outpaced`), known before any step compiles: on a GPU, with another split among `candidates`
    to try, or another effort, its rungs at XLA's effort where its devices pipeline (`pipelined`,
    `memory.pipelines`)."""
    tries = len(candidates) > 1 or (pipelined and pipelines(mesh.size))
    return tries and is_gpu(mesh.devices.flat[0].platform)


def crossings[T: WeightGather | Exchange](gathered: Sequence[T], mesh: Mesh
                                          ) -> list[tuple[T, tuple[str, ...]]]:
    """Each of `gathered` with the axes of `mesh` its device groups span, in the mesh's order: those whose
    place varies among a group's devices (by device index in the mesh's order, an SPMD program's partition
    ids), over every group, every device's for one that states none or whose groups are unstated. A group's
    devices share every other axis's place, so the links of its own axes are the ones it crosses: one
    axis's, or several's (row 21132: a looped block's weights gathered over its FSDP and sequence devices
    at once)."""
    shape, everyone = mesh.devices.shape, (tuple(range(mesh.size)),)
    crossed: list[tuple[T, tuple[str, ...]]] = []
    for each in gathered:
        places = [np.unravel_index(np.asarray(group), shape) for group in each.groups or everyone]
        spans = {axis for place in places for axis, held in zip(mesh.axis_names, place, strict=True)
                 if np.ptp(held) > 0}
        crossed.append((each, tuple(axis for axis in mesh.axis_names if axis in spans)))
    return crossed


def priced_exchanges(crossed: Sequence[Crossing], mesh: Mesh, rates: Mapping[str, float | None],
                     memory: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """A microbatch's exchanges' seconds `(exposed, hideable)`, each `(fewest, most)` (`Updated`): each
    collective (`crossings`), a weight's gather or any other (rows 21332: an expert's ragged all-to-all was
    priced as none), at its fewest and most runs, a run its links' range (`_link_range`) or the result its
    device writes at its `memory` rate, the longer; one across a link of no rate, or of unstated groups,
    none at fewest and unbounded at most."""
    exposed, hideable = [0.0, 0.0], [0.0, 0.0]
    for each, axes in crossed:
        held = hideable if each.hidden else exposed
        fewest, most = _link_range(each, axes, mesh, rates)
        written = each.bytes / memory if fewest or most else 0.0  # A group of one device moves nothing.
        held[0] += _runs(max(fewest, written), each.runs[0])
        held[1] += _runs(max(most, written), each.runs[1])
    return (exposed[0], exposed[1]), (hideable[0], hideable[1])


def _runs(seconds: float, runs: float) -> float:
    """`seconds` a run over `runs` runs: none where either is none (unbounded runs of nothing none)."""
    return 0.0 if runs == 0.0 or seconds == 0.0 else seconds * runs


def faster(search: FitSearch, split: int, priced: Priced) -> bool:
    """Whether the step that fit at the place `search` stands on, at `split` microbatches, is estimated to
    update faster, its own compile's gathers each on its links (`FitSearch.update_priced`, `Updated.most`),
    than the fit it is priced against (`Priced.fewest`), every process alike: the decision of a compile-only
    search alone, which times nothing. Its figures are estimates at the device's rates, no bound of either's
    elapsed time; attached GPUs time the two instead (`attempted`, `dew.training.contest`, row 21134)."""
    read = search.update_priced(split, priced.target)
    cost = None if read is None else read.most(split)
    if all(search.gather(cost is not None and cost < priced.fewest)):
        return True
    _log.info("the step fits at %s at %d microbatches but updates in up to %s s, the fit in no less "
              "than %.3g s", search.rung(), split, "unread" if cost is None else f"{cost:.3g}", priced.fewest)
    return False


class Tried(enum.Enum):
    """How a place a reprice asked fared (`attempted`): its floor no faster than the fit's update
    (`DEARER`), fit but estimated no faster (`SLOWER`), fit on attached GPUs but handing the state on
    otherwise than the fit (`UNLIKE`: no contest of the two could hand it from one to the other, `alike`),
    or missed (`MISSED`)."""

    DEARER = enum.auto()
    SLOWER = enum.auto()
    UNLIKE = enum.auto()
    MISSED = enum.auto()


type Order = Generator[tuple[Rung, int], Tried, None]
"""The places and splits a reprice asks in turn (`attempted`), each told how the last fared: the one
statement of what it asks next, past a miss or not."""


def attempted(search: FitSearch, order: Order, named: list[str], priced: Priced) -> int | None:
    """The split of the first place of `order` that fits and updates surely faster than the fit `priced`
    reads (`faster`), the search left standing there: each asked while its floor is faster
    (`FitSearch.cheaper`), named the first time, compiled (`FitSearch.fits_here`), and how it fared
    (`Tried`) handed back to `order`, which names the next or ends; None, the search put back at the fit,
    where it ends (row 21136: the one walk every reprice takes, its order and its misses its own). On
    attached GPUs, where only the two's runs tell (`FitSearch.timed`), no estimate rules a place out: where
    the fit admits a deferred contest (`Contests.deferred`), the order's first place is held uncompiled
    with its floor (`Deferral`), which the run compiles only where the plan's timed updates read slower
    (row 21331: a lighter place whose floor met the fit's estimate was never compiled, and none past it);
    else the first that fits and hands the state on as the fit does (`alike`) is held as the fit's
    challenger (`FitSearch.challenger`, `dew.training.contest`). Either way the fit's split is returned and
    the search put back at the fit: no place past it is compiled, none of which a contest could time beside
    it (row 21278: the walk went on through every order, each a compile, past the one challenger a fit
    holds)."""
    fit = search.rung_now()
    deferring = search.timed and search.contests.deferred
    plan = search.found(priced.split) if search.timed and not deferring else None
    asking = next(order, None)
    if deferring:
        if asking is None:
            return None
        place, split = asking
        order.close()
        search.at(place)
        bound = None if priced.floor is None else priced.floor.seconds(split, folded=split in search.folded)
        # A place of a step no floor is read of: no timing rules it out, and it compiles.
        search.deferral = Deferral(split, search.current(), 0.0 if bound is None else bound)
        search.at(fit)
        return priced.split
    while asking is not None:
        place, split = asking
        search.at(place)
        tried = Tried.DEARER
        if search.cheaper(split, priced):
            if place not in search.asked:
                search.asked.append(place)
                named.append(search.rung())
            if not search.fits_here(split):
                tried = Tried.MISSED
            elif plan is not None:
                # Attached GPUs time the two (`dew.training.contest`): no count bounds either's elapsed time.
                challenger = search.found(split)
                if alike(plan, challenger, relaid=search.relaid):
                    search.challenger = challenger
                    search.at(fit)
                    return priced.split
                tried = Tried.UNLIKE
            elif faster(search, split, priced):
                return split
            else:
                tried = Tried.SLOWER
        try:
            asking = order.send(tried)
        except StopIteration:  # The order ends: none of its places is taken.
            asking = None
    search.at(fit)
    return None


def defaulted(search: FitSearch, lighter: Sequence[Rung], split: int) -> Order:
    """`split` at each of `lighter`, the places lighter than the fit at XLA's effort, each at XLA's default
    effort, lightest first: past a miss, the lightest its live set reads as fitting
    (`FitSearch.by_shortfall`), the rest in the ladder's order where its miss prices them not, none where
    it prices them and reads none fitting; none past a place that fits or is dearer (row 20922)."""
    rungs = list(lighter)
    while rungs:
        if (yield rungs.pop(0), split) is not Tried.MISSED:
            return
        _, read, measured = search.by_shortfall(rungs, search.short(search.rung()))
        if read is not None:
            rungs = rungs[rungs.index(read):]
        elif measured:
            return


def coarsened(search: FitSearch, coarse: int, heavier: Sequence[Rung], *, first: bool = False) -> Order:
    """`coarse`, the next coarser split than the fit's, at each of the `heavier` remats at the fit's head and
    options: from the one its miss there reads as fitting (`FitSearch.by_shortfall`: the lightest whose
    named drops cover the shortfall), each heavier in turn past a miss, that one alone where `first`; none
    where its miss reads none."""
    fit = search.rung_now()
    miss, live = search.misses.get((search.rung(), coarse)), search.live.get((search.rung(), coarse))
    missed = None if miss is None or live is None else (miss.shortfall, live)
    rungs = [dataclasses.replace(fit, modules=place.modules) for place in heavier]
    _, read, _ = search.by_shortfall(rungs, missed)
    if read is None:
        return
    for place in rungs[rungs.index(read):][:1 if first else None]:
        if (yield place, coarse) is not Tried.MISSED:
            return


def lightened(search: FitSearch, finer: Sequence[int], lighter: Sequence[Rung]) -> Order:
    """Each of the `finer` splits at each of the `lighter` remats, each keeping more of a recurrence's values
    the fit recomputes (`keeping.RECURRENT`), whose replay reads memory more than it computes: lightest
    first, at the fit's head and options, over the finer splits from the coarsest, each miss's forecast
    naming the next (`FitSearch.after`); the next place past one that fits or is dearer. Because
    `FitSearch.cheaper` screens solely by the fit's shared `Floor` at `split`, any `DEARER` split is
    remembered once and skipped for every remaining place."""
    fit = search.rung_now()
    dearer: set[int] = set()
    for place in (dataclasses.replace(fit, modules=each.modules) for each in lighter):
        index: int | None = 0
        while index is not None:
            if (split := finer[index]) in dearer:
                break
            outcome = yield place, split
            if outcome is Tried.MISSED:
                index = search.after(finer, index)
            else:
                if outcome is Tried.DEARER:
                    dearer.add(split)
                break


def alike(plan: Planned, challenger: Planned, *, relaid: bool = True) -> bool:
    """Whether two plans of a step hand the run's state on alike, so an update of one follows an update of
    the other with the state as it is, its window laid out for the next one's split
    (`dew.training._windows.laid_out`): each update, a sampled one too, takes the state, the frozen trees
    and the batch placed alike and hands the state back placed alike (`_bounds`), whatever programs each runs
    between (row 21450: a finer split's own commit and a coarse one's commit inside its step were never
    timed against each other); its window too at one split, the window's microbatches the one thing a split
    shapes; at one split alone where the state's window is never laid out again (`relaid` False: DiLoCo's
    groups, whose split their first step binds, `_windows.resumed_stepping`)."""
    if plan.split != challenger.split and not relaid:
        return False
    windowed = plan.split == challenger.split
    return all(_bounds(plan, sampled, windowed) == _bounds(challenger, sampled, windowed)
               for sampled in (False, True))


def _bounds(plan: Planned, sampled: bool, windowed: bool) -> list:
    """How an update of `plan` (a `sampled` one, `Planned.dispatch`) takes and hands back the run's state:
    the state, frozen trees and batch its programs take, each leaf placed as every program of the update
    that reads it takes it (`_taken`): its step's, a prepare's beside it (the batch and the state's count of
    updates, `Planned.dispatch`) and a commit's (the frozen trees); and the last program's state, the
    commit's or the step's, each without its window but where `windowed`."""
    step = plan.judged if sampled else plan.executable
    commit = plan.commit.executable if plan.commit is not None and step is plan.executable else None
    (state, frozen, batch, *_), _ = step.input_shardings
    states, frozens, batches = [state], [frozen], [batch]
    if commit is not None:
        (_, held, *_), _ = commit.input_shardings
        frozens.append(held)
    if plan.prepare is not None:
        (prepared, updates), _ = plan.prepare.executable.input_shardings
        batches.append(prepared)
        states.append(dataclasses.replace(jax.tree.map(lambda _: None, state), updates=updates))
    handed = (step if commit is None else commit).output_shardings[0]
    if not windowed:
        states, handed = [each.with_window(None) for each in states], handed.with_window(None)
    return [*_taken(states), *_taken(frozens), *_taken(batches), *jax.tree.leaves(handed)]


def _taken(trees: Sequence[object]) -> list[tuple[Sharding, ...]]:
    """Each leaf of an input the programs of an update take (`trees`, one per program, laid out alike), as
    they take it: the distinct placements of the programs that read it, none of one JAX pruned it from
    (`Compiled.input_shardings` None there; row 21507: a batch field a prepare alone read was no part of its
    plan's, which was told apart from a plan of one part taking the same batch)."""
    leaves = [jax.tree.leaves(tree, is_leaf=lambda leaf: leaf is None) for tree in trees]
    return [tuple(dict.fromkeys(each for each in column if each is not None))
            for column in zip(*leaves, strict=True)]


def outpaced(search: FitSearch, coarse: int, split: int, named: list[str]) -> int | None:
    """`coarse`, the split the start missed at, where the step fits there at the heavier remat its miss
    reads as fitting (`coarsened`'s first alone) and its update is below the floor of the start's own over
    `split` microbatches, the walk's next (`Floor`, read off that compile: no place of the step updates in
    less): priced before the finer compiles, as `FitSearch.repriced` would once it fit, one compile fewer
    (row 20727: 98 s of a two-GPU start's 540). A compile-only search takes it where its estimate at most
    is below that floor (row 21183: against the finer's uncompiled roofline, an estimate); a search on
    attached GPUs, where only the run's updates time the two (`FitSearch.timed`), takes it where it fits
    and the fit admits a deferred contest (`FitSearch.contests`), the finer split held beside it uncompiled
    with its floor (`Deferral`, `FitSearch.deferral`), which the run compiles only where the remat's updates
    read slower than that (`dew.training.contest`); one it admits none of prices by its estimate. None off a
    GPU, where the remat misses, where no floor is read, or where the walk goes on to the finer split."""
    device, start, finer = search.mesh.devices.flat[0], search.rung_now(), search.current()
    if not is_gpu(device.platform):
        return None
    asking = next(coarsened(search, coarse, search.recomputing(start, start.narrow, start.ns_group),
                            first=True), None)
    if asking is None:
        return None
    place, at = asking
    search.at(place)
    if place not in search.asked:
        search.asked.append(place)
        named.append(search.rung())
    if search.fits_here(at):
        target = device_target(device)
        bound = search.floored(target)
        fewest = None if bound is None else bound.seconds(split, folded=False)
        if fewest is not None and search.timed and search.contests.deferred:
            search.deferral = Deferral(split, finer, fewest)
            return at
        if fewest is not None and faster(search, at, Priced(target, split, fewest, bound)):
            return at
    search.at(start)
    return None
