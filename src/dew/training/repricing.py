"""What an update of a fitted step costs (`Updated`, `staged`), which a fit search prices other places
against (`Priced`, `dew.training.planning.FitSearch.repriced`): its compiled programs' work as their
partitioned modules state it beside the weight gathers its compile runs, each on the link its device groups
cross; and the least any place of the step takes an update (`Floor`), which a place not compiled yet is
screened by (row 21183)."""

from __future__ import annotations

import dataclasses
import enum
import logging
import math
from collections.abc import Generator, Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np

from dew._devices import is_gpu
from dew.nn.kernels.generation import device_target
from dew.telemetry.instrumentation import WeightGather, counting, gathered_weights, launching, traffic
from dew.training.memory import pipelines

if TYPE_CHECKING:
    from jax.sharding import Mesh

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


def update_seconds(executable: jax.stages.Compiled, companions: Sequence[jax.stages.Compiled], split: int,
                   target: GpuTarget) -> float | None:
    """The seconds an update at `split` microbatches of a step compiled to `executable` takes a device
    (`compiled_seconds`): its microbatch's program each, plus each of its `companions` (its prepare's, its
    commit's) once per logical step (row 19026); None where any is unread."""
    each = [compiled_seconds(program, target) for program in (executable, *companions)]
    if any(seconds is None for seconds in each):
        return None
    program, *once = (seconds for seconds in each if seconds is not None)
    return split * program + sum(once)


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

    challenged: bool
    deferred: bool


class Finer(NamedTuple):
    """The finer split a start on attached GPUs compiled none of (`outpaced`): its split, the place it is
    asked at (the start's, `rung`, as a plan's record states it) and the fewest seconds an update at it takes
    (`Floor.seconds`), which a run compiles it at only where its plan's updates read slower than
    (`dew.training.contest`, row 21183)."""

    split: int
    rung: Mapping[str, JSON]
    floor: float


def floor(executable: jax.stages.Compiled, split: int, target: GpuTarget, mesh: Mesh,
          rates: Mapping[str, float | None]) -> Floor | None:
    """The `Floor` of the step `executable` runs a microbatch of at `split` microbatches, its weight gathers
    each on the links of `rates` its groups cross; None where its count, its gathers or `target`'s rates
    are unread."""
    from dew.training._candidates import step_weights

    peak, rate = _fastest(executable, target), target.memory_rate
    counted = counting(executable).result()
    gathered = gathered_weights(executable, step_weights(executable))
    if not peak or not rate or counted is None or gathered is None:
        return None
    phases: dict[str, list[Crossing]] = {}
    for each, axes in crossings(gathered, mesh):
        if each.runs[0] >= 1:
            phases.setdefault(each.phase, []).append((each, axes))
    widest = max((sum(each.bytes for each, _ in crossed) for crossed in phases.values()), default=0)
    linked = max((sum(_fewest_link(each, axes, mesh, rates) for each, axes in crossed)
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


def _fewest_link(each: WeightGather, axes: tuple[str, ...], mesh: Mesh, rates: Mapping[str, float | None]
                 ) -> float:
    """The fewest seconds one run of the gather `each` takes the links of `axes` (`priced_gathers`' fewest):
    the shards its group's others hold over the fastest of them; none where a link of them states no rate."""
    widest = max(map(len, each.groups), default=mesh.size)
    figures = [rate for axis in axes if (rate := rates.get(axis))]
    if widest == 1 or len(figures) < len(axes):
        return 0.0
    return each.bytes * (widest - 1) / widest / max(figures)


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
    which prices no link) and a microbatch's weight gathers' seconds, `(fewest, most)` each, those no
    launch can hide (`exposed`: run as one op, or completed as they start) and those its schedule starts
    apart from their completion with launches between (`hideable`, `WeightGather.hidden`): a gather at its
    fewest and most runs (`WeightGather.runs`) over its link, one on a link the run states no rate of none at
    fewest and unbounded at most."""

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


type Crossing = tuple[WeightGather, tuple[str, ...]]
"""A weight gather and the mesh axes its device groups span (`crossings`)."""


class Staged(NamedTuple):
    """A fitted step's update as one process reads it before any link is asked (`staged`): its compiled
    programs' seconds (`update_seconds`) and its weight gathers, each with the axis it crosses
    (`crossings`), whose links every process asks together (`FitSearch.update_priced`)."""

    seconds: float
    crossings: list[Crossing]

    def updated(self, mesh: Mesh, rates: Mapping[str, float | None]) -> Updated:
        """Its update (`Updated`), each gather on its axis's link at that link's rate of `rates`
        (`priced_gathers`)."""
        return Updated(self.seconds, *priced_gathers(self.crossings, mesh, rates))


def staged(executable: jax.stages.Compiled, companions: Sequence[jax.stages.Compiled], split: int,
           target: GpuTarget, mesh: Mesh) -> Staged | None:
    """The update at `split` microbatches of the step compiled to `executable` and its `companions` as its
    compiles state it (`Staged`), its weight gathers its compile's (`gathered_weights`); None where a
    program's count or its module is unread."""
    from dew.training._candidates import step_weights

    seconds = update_seconds(executable, companions, split, target)
    gathered = gathered_weights(executable, step_weights(executable))
    if seconds is None or gathered is None:
        return None
    return Staged(seconds, crossings(gathered, mesh))


def reprices(mesh: Mesh, candidates: Sequence[int], pipelined: bool) -> bool:
    """Whether a search over `mesh` may price a fit against another place (`FitSearch.repriced`,
    `outpaced`), known before any step compiles: on a GPU, with another split among `candidates`
    to try, or another effort, its rungs at XLA's effort where its devices pipeline (`pipelined`,
    `memory.pipelines`)."""
    tries = len(candidates) > 1 or (pipelined and pipelines(mesh.size))
    return tries and is_gpu(mesh.devices.flat[0].platform)


def crossings(gathered: Sequence[WeightGather], mesh: Mesh) -> list[Crossing]:
    """Each of `gathered` with the axes of `mesh` its device groups span, in the mesh's order: those whose
    place varies among a group's devices (by device index in the mesh's order, an SPMD program's partition
    ids), over every group, every device's for one that states none. A group's devices share every other
    axis's place, so the links of its own axes are the ones it crosses: one axis's, or several's (row 21132:
    a looped block's weights gathered over its FSDP and sequence devices at once)."""
    shape, everyone = mesh.devices.shape, (tuple(range(mesh.size)),)
    crossed = []
    for each in gathered:
        places = [np.unravel_index(np.asarray(group), shape) for group in each.groups or everyone]
        spans = {axis for place in places for axis, held in zip(mesh.axis_names, place, strict=True)
                 if np.ptp(held) > 0}
        crossed.append((each, tuple(axis for axis in mesh.axis_names if axis in spans)))
    return crossed


def priced_gathers(crossed: Sequence[Crossing], mesh: Mesh, rates: Mapping[str, float | None]
                   ) -> tuple[tuple[float, float], tuple[float, float]]:
    """A microbatch's weight gathers' seconds `(exposed, hideable)`, each `(fewest, most)` (`Updated`):
    each gather (`crossings`) at its fewest and most runs, each device taking the shards its group's others
    hold, at fewest over the fastest link of `rates` it crosses and at most over the slowest, one axis's
    alike; one across a link of no rate none at fewest and unbounded at most."""
    exposed, hideable = [0.0, 0.0], [0.0, 0.0]
    for each, axes in crossed:
        held = hideable if each.hidden else exposed
        widest = max(map(len, each.groups), default=mesh.size)
        if widest == 1:  # A group of one device takes nothing.
            continue
        figures = [rate for axis in axes if (rate := rates.get(axis))]
        if len(figures) < len(axes):
            held[1] = math.inf  # A link of no stated or measured rate: none at fewest, unbounded at most.
            continue
        moved = each.bytes * (widest - 1) / widest  # Each device takes the shards its group's others hold.
        held[0] += moved / max(figures) * each.runs[0]
        held[1] += moved / min(figures) * each.runs[1]
    return (exposed[0], exposed[1]), (hideable[0], hideable[1])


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
    attached GPUs, where only the two's runs tell (`FitSearch.timed`), the first that fits and hands the
    state on as the fit does (`alike`) is held as the fit's challenger (`FitSearch.challenger`,
    `dew.training.contest`), the fit's split returned and the search put back at the fit: no place past it
    is compiled, none of which a contest could time beside it (row 21278: the walk went on through every
    order, each a compile, past the one challenger a fit holds)."""
    fit = search.rung_now()
    plan = search.found(priced.split) if search.timed else None
    asking = next(order, None)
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
    naming the next (`FitSearch.after`); the next place past one that fits or is dearer."""
    fit = search.rung_now()
    for place in (dataclasses.replace(fit, modules=each.modules) for each in lighter):
        index: int | None = 0
        while index is not None and (yield place, finer[index]) is Tried.MISSED:
            index = search.after(finer, index)


def alike(plan: Planned, challenger: Planned, *, relaid: bool = True) -> bool:
    """Whether two plans of a step hand the run's state on alike, so an update of one follows an update of
    the other with the state as it is, its window laid out for the next one's split
    (`dew.training._windows.laid_out`): the same companions, the state each prepare takes and each commit
    makes placed alike, and the step's arguments placed alike too at one split, the window's microbatches
    the one thing a split shapes; at one split alone where the state's window is never laid out again
    (`relaid` False: DiLoCo's groups, whose split their first step binds, `_windows.resumed_stepping`)."""
    pairs = ((plan.prepare, challenger.prepare), (plan.commit, challenger.commit),
             (plan.sampled, challenger.sampled))
    if any((ours is None) != (theirs is None) for ours, theirs in pairs):
        return False

    def placed(executable: jax.stages.Compiled) -> tuple[list, list]:
        return jax.tree.leaves(executable.input_shardings), jax.tree.leaves(executable.output_shardings)

    held = all(placed(ours.executable) == placed(theirs.executable)
               for ours, theirs in pairs if ours is not None and theirs is not None)
    if plan.split != challenger.split:
        return held and relaid
    return held and placed(plan.executable) == placed(challenger.executable)


def outpaced(search: FitSearch, coarse: int, split: int, named: list[str]) -> int | None:
    """`coarse`, the split the start missed at, where the step fits there at the heavier remat its miss
    reads as fitting (`coarsened`'s first alone) and its update is below the floor of the start's own over
    `split` microbatches, the walk's next (`Floor`, read off that compile: no place of the step updates in
    less): priced before the finer compiles, as `FitSearch.repriced` would once it fit, one compile fewer
    (row 20727: 98 s of a two-GPU start's 540). A compile-only search takes it where its estimate at most
    is below that floor (row 21183: against the finer's uncompiled roofline, an estimate); a search on
    attached GPUs, where only the run's updates time the two (`FitSearch.timed`), takes it where it fits
    and the fit admits a deferred contest (`FitSearch.contests`), the finer split held beside it uncompiled
    with its floor (`Finer`, `FitSearch.finer`), which the run compiles only where the remat's updates read
    slower than that (`dew.training.contest`); one it admits none of prices by its estimate. None off a GPU,
    where the remat misses, where no floor is read, or where the walk goes on to the finer split."""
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
            search.finer = Finer(split, finer, fewest)
            return at
        if fewest is not None and faster(search, at, Priced(target, split, fewest, bound)):
            return at
    search.at(start)
    return None
