"""What an update of a fitted step costs (`Updated`, `staged`), which a fit search prices other places
against (`Priced`, `dew.training.planning.FitSearch.repriced`): its roofline beside the weight gathers its
compile runs, each on the link its device groups cross."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from dew.telemetry.instrumentation import WeightGather, gathered_weights, roofline

if TYPE_CHECKING:
    import jax
    from jax.sharding import Mesh

    from dew.nn.kernels.targets import GpuTarget
    from dew.training.candidate import Candidate
    from dew.training.ladder import Rung
    from dew.training.planning import FitSearch

_log = logging.getLogger(__name__)


def update_seconds(candidate: Candidate, split: int, target: GpuTarget) -> float | None:
    """The seconds an update of `candidate`'s step at `split` microbatches takes a device at most (`roofline`
    at its rows' `Candidate.share`): its microbatch's program each, plus `Candidate.prepare` and
    `Candidate.commit` once per logical step; None where `target` prices none, or its program is let go
    (row 19026)."""
    program = None if candidate.program is None else roofline(candidate.program, target, candidate.share)
    prepare = None if candidate.prepare is None else roofline(candidate.prepare(), target, candidate.share)
    commit = None if candidate.commit is None else roofline(candidate.commit(), target, candidate.share)
    if (program is None
            or (candidate.prepare is not None and prepare is None)
            or (candidate.commit is not None and commit is None)):
        return None
    return split * program + (prepare or 0.0) + (commit or 0.0)


class Priced(NamedTuple):
    """A fit's update as the search prices others against it (`FitSearch.repriced`): its device's `target`,
    `split` and `fewest` seconds (`Updated.least`), which a place is screened by before it compiles, its own
    roofline alone, a bound its gathers only add to (`FitSearch.cheaper`), and once it fits taken only where
    its own update at most is below (`faster`)."""

    target: GpuTarget
    split: int
    fewest: float


class Updated(NamedTuple):
    """A fitted step's update (`updated`): the seconds its roofline updates in (`update_seconds`, which
    prices no link) and a microbatch's weight gathers' seconds, `(fewest, most)` each, those no launch can
    hide (`exposed`: run as one op, or completed as they start) and those its schedule starts apart from
    their completion with launches between (`hideable`, `WeightGather.hidden`): a gather at its fewest and
    most runs (`WeightGather.runs`) over its link, one on a link the run states no rate of none at fewest and
    unbounded at most."""

    seconds: float
    exposed: tuple[float, float]
    hideable: tuple[float, float]

    def least(self, split: int) -> float:
        """The fewest seconds it updates in at `split` microbatches: its fewest exposed gathers beside the
        longer of its roofline and its fewest hideable gathers, those at best all hidden."""
        return split * self.exposed[0] + max(self.seconds, split * self.hideable[0])

    def most(self, split: int) -> float:
        """The most seconds it updates in at `split` microbatches: its most gathers, none hidden."""
        return self.seconds + split * (self.exposed[1] + self.hideable[1])


class Staged(NamedTuple):
    """A fitted step's update as one process reads it before any link is asked (`staged`): its roofline's
    seconds (`update_seconds`), its weight gathers (`gathered_weights`) and the mesh axes they cross
    (`crossed`), whose rates every process asks together (`FitSearch.update_priced`)."""

    seconds: float
    gathered: list[WeightGather]
    axes: tuple[str, ...]

    def updated(self, mesh: Mesh, rates: Mapping[str, float | None]) -> Updated:
        """Its update (`Updated`), each gather on its axis's link at that link's rate of `rates`
        (`priced_gathers`)."""
        return Updated(self.seconds, *priced_gathers(self.gathered, mesh, rates))


def staged(candidate: Candidate, executable: jax.stages.Compiled, split: int, target: GpuTarget,
           mesh: Mesh) -> Staged | None:
    """The update of `candidate`'s step at `split` microbatches as its compile states it (`Staged`), its
    weight gathers its compile's (`gathered_weights`); None where its roofline or its module is unread."""
    from dew.training._candidates import step_weights

    seconds = update_seconds(candidate, split, target)
    gathered = gathered_weights(executable, step_weights(executable))
    if seconds is None or gathered is None:
        return None
    return Staged(seconds, gathered, crossed(gathered, mesh))


def unpriced(axis: str) -> float | None:
    """No link's rate (`FitSearch.link_rate`'s default): every weight gather unpriced."""
    del axis


def crossed(gathered: Sequence[WeightGather], mesh: Mesh) -> tuple[str, ...]:
    """The axes of `mesh` whose devices each of `gathered` lies within (`axis_groups`), each once, in the
    mesh's order: the links a microbatch's gathers cross."""
    axes = _axes(mesh)
    return tuple(axis for axis in axes if any(_on(each, axes, mesh) == axis for each in gathered))


def priced_gathers(gathered: Sequence[WeightGather], mesh: Mesh, rates: Mapping[str, float | None]
                   ) -> tuple[tuple[float, float], tuple[float, float]]:
    """A microbatch's weight gathers' seconds `(exposed, hideable)`, each `(fewest, most)` (`Updated`):
    each gather at its fewest and most runs over the link of the axis its device groups lie within, at that
    link's rate of `rates`, each device taking the shards its group's others hold; one over devices of no
    one axis, or of an axis of no rate, none at fewest and unbounded at most."""
    axes = _axes(mesh)
    exposed, hideable = [0.0, 0.0], [0.0, 0.0]
    for each in gathered:
        held = hideable if each.hidden else exposed
        axis = _on(each, axes, mesh)
        rate = None if axis is None else rates.get(axis)
        if not rate:
            held[1] = math.inf  # A link of no stated or measured rate: none at fewest, unbounded at most.
            continue
        widest = max(map(len, each.groups), default=mesh.size)
        if widest > 1:  # Each device takes the shards its group's others hold.
            moved = each.bytes * (widest - 1) / widest / rate
            held[0], held[1] = held[0] + moved * each.runs[0], held[1] + moved * each.runs[1]
    return (exposed[0], exposed[1]), (hideable[0], hideable[1])


def _axes(mesh: Mesh) -> dict[str, list[frozenset[int]]]:
    """Each axis `mesh` splits, by its device groups (`axis_groups`), in the mesh's order."""
    return {axis: axis_groups(mesh, axis) for axis, width in mesh.shape.items() if width > 1}


def _on(gather: WeightGather, axes: Mapping[str, Sequence[frozenset[int]]], mesh: Mesh) -> str | None:
    """The axis whose device groups hold each of `gather`'s (`within`), None for one of no one axis."""
    return next((axis for axis, groups in axes.items() if within(gather, groups, mesh.size)), None)


def axis_groups(mesh: Mesh, axis: str) -> list[frozenset[int]]:
    """The device groups `mesh`'s `axis` gathers over, by device index in the mesh's order (an SPMD
    program's partition ids): every other axis's place fixed."""
    places = np.moveaxis(np.arange(mesh.size).reshape(mesh.devices.shape), mesh.axis_names.index(axis), -1)
    return [frozenset(row.tolist()) for row in places.reshape(-1, mesh.shape[axis])]


def within(gather: WeightGather, links: Sequence[frozenset[int]], devices: int) -> bool:
    """Whether each of `gather`'s device groups (every device where it states none) lies within one of
    `links`."""
    groups = gather.groups or (tuple(range(devices)),)
    return all(any(set(group) <= link for link in links) for group in groups)


def faster(search: FitSearch, split: int, priced: Priced) -> bool:
    """Whether the step that fit at the place `search` stands on, at `split` microbatches, updates in fewer
    seconds at most, its own compile's gathers each on its link (`FitSearch.update_priced`, `Updated.most`),
    than the fit it is priced against at fewest (`Priced.fewest`), every process alike: bounds that overlap
    tell no faster place, a compile-only search timing none, and the fit stands."""
    read = search.update_priced(split, priced.target)
    cost = None if read is None else read.most(split)
    if all(search.gather(cost is not None and cost < priced.fewest)):
        return True
    _log.info("the step fits at %s at %d microbatches but updates in up to %s s, the fit in no less "
              "than %.3g s", search.rung(), split, "unread" if cost is None else f"{cost:.3g}", priced.fewest)
    return False


def unpipelined(search: FitSearch, lighter: Sequence[Rung], split: int, named: list[str], priced: Priced
                ) -> int | None:
    """`split` at the lightest of `lighter`, the places lighter than `search`'s fit at XLA's effort, each at
    XLA's default effort, that fits and updates surely faster than the fit at its fewest seconds (`priced`,
    `Updated.least`): asked while its roofline alone is faster (`FitSearch.cheaper`), taken where its most
    seconds are fewer (`Updated.most`). Bounds that overlap tell no faster place, a compile-only search
    timing none: the fit stands, as where a gather's link or runs are unread. The lightest
    first, then the lightest its miss's live set reads as fitting (`FitSearch.by_shortfall`), in the ladder's
    order where some process's miss prices them not; None, the search put back at the fit, otherwise
    (`FitSearch.repriced`)."""
    fit, rungs = search.rung_now(), list(lighter)
    while rungs:
        place = rungs.pop(0)
        search.at(place)
        if not search.cheaper(split, priced):
            break
        if place not in search.asked:
            search.asked.append(place)
            named.append(search.rung())
        if search.fits_here(split):
            if faster(search, split, priced):
                return split
            break
        _, read, measured = search.by_shortfall(rungs, search.short(search.rung()))
        if read is not None:
            rungs = rungs[rungs.index(read):]
        elif measured:
            break
    search.at(fit)
    return None
