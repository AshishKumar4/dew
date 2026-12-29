"""The fit ladder's places (`Rung`), the search and compiler that stand the objective at one (`Ladder`), and
what a place frees of a start's measured schedule (`kept_at`, `priced`, `predicted_short`): the places
`dew.training.planning.FitSearch` asks, read off their names and measured buffers, the splits it asks of one
(`walked`), and what it says where none fits (`unplanned`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future
from typing import TYPE_CHECKING, NamedTuple, Protocol

from flax import linen as nn

from dew._records import JSON
from dew.nn.backbones.layer_names import group_layers
from dew.nn.protocols import COPIES_SCOPE, HEAD_SCOPE, WHOLE_LOGITS
from dew.objectives.base import head_fused_of, head_tile_of
from dew.training import keeping
from dew.training.live_buffers import Fused
from dew.training.memory import Held, LiveProfile, LiveSet, rung_record

if TYPE_CHECKING:
    from dew.objectives.base import Objective
    from dew.telemetry.derivations import Recorded
    from dew.training.candidate import Candidate, ProbeCosts
    from dew.training.planning import Probe


@dataclasses.dataclass(frozen=True)
class Rung:
    """A place on the fit ladder (`FitSearch.ladder`): the modules the objective runs (their remat), its
    head's tile and fusion, whether the step compiles under XLA's defaults (`required` alone) and whether it
    reads narrow copies, all `FitSearch.at` puts the objective and the search at; and whether its step keeps
    each layer's gathered compute weights for its backward (`gathered`, `StepSettings.gathered`), a place the
    offline frontier alone asks (`FitSearch.above`); and whether its looped decoder reads its block gathered
    once (`loop_gathered`, `StepSettings.loop_gathered`), a place the search asks beside the one its ladder
    names (`FitSearch.gathered_beside`, `FitSearch.jumped`); and whether its own options compile at XLA's
    effort (`pipelined`, `memory.EFFORT`), which a step over several GPUs reads first and without it next, at
    each place before XLA's defaults (`FitSearch.own_defaults`); and which of its modules no backward reads
    (`frozen`, a teacher's)."""
    modules: tuple[nn.Module, ...]
    tile: tuple[int, int] | None
    fused: bool
    xla_defaults: bool
    narrow: bool
    ns_group: int | None = None
    gathered: bool = False
    loop_gathered: bool = False
    pipelined: bool = True
    frozen: frozenset[int] = frozenset()
    """The places among `modules` of those whose parameters the step moves not (`ProgramModule.trained`: a
    frozen teacher's or reference's), whose forward keeps no residual for a backward, so their remat says
    nothing of what the step holds (`trained`)."""

    @property
    def trained(self) -> tuple[nn.Module, ...]:
        """Its modules a backward reads (`frozen`'s others): those whose remat statement prices its places
        (`keeping.stated`; row 19703: a distillation's frozen teacher, stating none, left every place
        unpriced beside the student's rung)."""
        return tuple(module for at, module in enumerate(self.modules) if at not in self.frozen)

    @staticmethod
    def of(objective, xla_defaults: bool, narrow: bool, ns_group: int | None = None,
           gathered: bool = False, loop_gathered: bool = False, pipelined: bool = True) -> Rung:
        """Where `objective` stands, under XLA's defaults or not, reading narrow copies or not, joining its
        Newton-Schulz stacks `ns_group` at a time (all where None), keeping its gathered weights or not,
        reading its looped block gathered or not, and its options at XLA's effort or not."""
        entries = objective.program_key()
        return Rung(tuple(entry.module for entry in entries), head_tile_of(objective),
                    head_fused_of(objective), xla_defaults, narrow, ns_group, gathered, loop_gathered,
                    pipelined, frozenset(at for at, entry in enumerate(entries) if not entry.trained))

    @property
    def options(self) -> tuple[bool, bool]:
        """The XLA options it compiles under: XLA's defaults or the step's own, and those at XLA's effort or
        not (`xla_defaults`, `pipelined`)."""
        return self.xla_defaults, self.pipelined

    def put(self, objective) -> None:
        """`objective` at this rung: its modules and its head's tile and fusion. The options and copies are
        its compiler's or its search's to set (`FitSearch.at`, `StepCompiler._planned`)."""
        objective.substitute(list(self.modules))
        objective.restore_head(self.tile, fused=self.fused)


class Ladder[LossT, EffectsT]:
    """The objective owns the modules and head. The planner and compiler restore the same options."""

    objective: Objective[LossT, EffectsT]
    xla_defaults: bool
    narrow: bool
    ns_group: int | None
    gathered: bool
    loop_gathered: bool
    pipelined: bool

    def current(self) -> dict[str, JSON]:
        return rung_record(self.objective, self.xla_defaults, narrow=self.narrow, ns_group=self.ns_group,
                           gathered=self.gathered, loop_gathered=self.loop_gathered, pipelined=self.pipelined)

    def rung_now(self) -> Rung:
        return Rung.of(self.objective, self.xla_defaults, self.narrow, self.ns_group, self.gathered,
                       self.loop_gathered, self.pipelined)

    def at(self, rung: Rung) -> None:
        rung.put(self.objective)
        self.xla_defaults, self.narrow, self.ns_group = rung.xla_defaults, rung.narrow, rung.ns_group
        self.gathered, self.loop_gathered, self.pipelined = rung.gathered, rung.loop_gathered, rung.pipelined


def kept_at(rung: Rung, start: Rung) -> tuple[Callable[[Held], bool], Callable[[Held], bool]] | None:
    """Which of the buffers the step held at `start` it holds at `rung` (`LiveProfile.peak`'s `kept`), and
    which of those it does not it recomputes, made by its forward all the same (`recomputed`), each dropped at
    most once: none of the residuals `rung`'s recomputation drops (`RecomputeStatement`, `Held.residual`),
    none of its whole head's logits where `rung` tiles a head `start` held whole, fused or not (`HEAD_SCOPE`;
    what the tile holds in their place is `priced`'s), none of its narrow copies' casts where `rung` reads
    none (`COPIES_SCOPE`; the copies themselves are arguments, `priced`'s bank). None where `rung` changes
    what no buffer's name tells: a remat no statement names, another tile or fusion of a tiled head, XLA's
    other options or another stacks' group."""
    said = None if rung.modules == start.modules else keeping.stated(rung.trained)
    tiles = start.tile is None and rung.tile is not None
    if ((said is None and rung.modules != start.modules) or rung.options != start.options
            or rung.ns_group != start.ns_group or (rung.narrow and not start.narrow)
            or (not tiles and (rung.tile, rung.fused) != (start.tile, start.fused))):
        return None
    copies = start.narrow and not rung.narrow

    def gone(buffer: Held) -> bool:
        return (tiles and HEAD_SCOPE in buffer.op_name) or (copies and COPIES_SCOPE in buffer.op_name)

    def recomputed(buffer: Held) -> bool:
        return (said is not None and buffer.residual and said.drops(buffer.op_name, buffer.names)
                and not gone(buffer))

    return (lambda buffer: not (gone(buffer) or recomputed(buffer))), recomputed


Tiled = Callable[[tuple[int, int], tuple[int, int], bool, int], int | None]
"""The bytes of logits a head tiled at a tile, fused or not, holds at once, given the shape of the whole
logits a device held and their bytes each (`dew.objectives.lm.head.HeadedObjective.tiled_logits`); None where
it does not price that move."""


def priced(rung: Rung, start: Rung, profile: LiveProfile, tiled: Tiled | None, ratio: int = 1) -> int | None:
    """What the step at `rung` frees of the peak it held at `start`, priced over `start`'s whole schedule
    (`profile`), at `ratio` times the microbatches the profile's compile read (a microbatch's rows' buffers at
    their share, `LiveProfile.peak`): its peak less the peak of the buffers `rung` keeps (`kept_at`) with the
    logits each head call `rung` tiles holds at once in their place (`tiled`, from the shape of that call's
    whole logits, `WHOLE_LOGITS`, over the positions they held: a step's main head and its next-token heads
    apart); dropping the narrow copies releases no more than its schedule's buffers say, their bank's bytes
    held again by the casts the step reads its masters through in their place (`FitSearch.copies_short`). A
    buffer `rung` recomputes whose
    readers made a value its remat saves by name inside their fusions (`Held.fused`: a short convolution fused
    into its projection's readers at the start, which a rung saving 'conv' makes a buffer of its own) holds
    that value in its place, made at the buffer's forward's last read and held to the buffer's end, at its
    share of a finer split where the rows scale it by its own provenance, whole otherwise (row 15547). Its
    backward replays a layer at a time what it recomputes, held while that layer's backward reads it: the most
    one layer's recomputed buffers hold is charged against what it frees (`_replayed`, rows 15547 and 19633).
    None where `kept_at` reads none, or `rung` tiles a head whose buffers its schedule holds (`HEAD_SCOPE`)
    but names no whole logits of, or `tiled` does not price; a tile of a head it holds none of moves none
    of its buffers."""
    kept = kept_at(rung, start)
    if kept is None:
        return None
    keeps, recomputed = kept
    said = keeping.stated(rung.trained)
    # Each value once, however many recomputed buffers its maker reads: made where its forward last reads the
    # first of them, held as long as that buffer was.
    made: dict[tuple[int, str], tuple[Held, Fused, bool]] = {}
    for buffer in profile.held:
        for value, scaled in buffer.fused if recomputed(buffer) else ():
            if said is not None and not said.drops(buffer.op_name, (value.name,)):
                made.setdefault((buffer.trace, value.maker), (buffer, value, scaled))
    added: list[Held] = [
        Held(value.bytes, buffer.op_name, (value.name,), scaled=scaled, residual=False, trace=buffer.trace,
             start=(buffer.until or buffer.start + 1) - 1, end=buffer.end, buffer=-1, storage=-1 - index)
        for index, (buffer, value, scaled) in enumerate(made.values())]
    if start.tile is None and rung.tile is not None:
        calls = [buffer for buffer in profile.held if WHOLE_LOGITS in buffer.names]
        # A schedule holding none of the head (no buffer in its scope: a scanned step's heap simulation
        # leaves the head's conditional branch unsimulated) prices its tile as moving nothing it holds.
        head = any(HEAD_SCOPE in buffer.op_name for buffer in profile.held)
        for call in calls if head else ():
            if tiled is None or HEAD_SCOPE not in call.op_name or len(call.shape) != 2:
                return None
            tokens, columns = call.shape
            itemsize = call.bytes // (tokens * columns)
            held = tiled((-(-tokens // ratio), columns), rung.tile, rung.fused, itemsize)
            if held is None:
                return None
            added.append(Held(held, call.op_name, (), scaled=False, residual=False, trace=call.trace,
                              start=call.start, end=call.end, buffer=-1, storage=-1 - len(added)))
        if head and not calls:
            return None
    replayed = _replayed(profile, recomputed, ratio)
    return profile.most - profile.peak(keeps, ratio, added, recomputed) - replayed


def _replayed(profile: LiveProfile, recomputed: Callable[[Held], bool], ratio: int) -> int:
    """The most bytes one layer's buffers a rung recomputes (`recomputed`) hold in the backward that replays
    them, at `ratio` times the profile's microbatches where a microbatch's rows scale a buffer: each buffer
    its layer's (its op's scope naming a layer or a scanned run of them, `group_layers`, a run's stacked
    buffer a layer's share of it each), summed by layer, the largest layer's."""
    held: dict[int, int] = {}
    for buffer in profile.held:
        scopes = (group_layers(scope) for scope in buffer.op_name.split("/"))
        layers = next((run for run in scopes if run is not None), None)
        if layers is None or not recomputed(buffer):
            continue
        size = -(-buffer.bytes // ratio) if buffer.scaled else buffer.bytes
        for layer in layers:
            held[layer] = held.get(layer, 0) + -(-size // len(layers))
    return max(held.values(), default=0)


class Ask(Protocol):
    """A search's ask of a place (`FitSearch.climbed`'s): `rung` compiled from `candidates[first]`, walked
    past a fit down to `candidates[coarsest]` and on to finer splits past a miss (`walked`), `said` logged
    with its name; `once`, at `candidates[first]` alone (a closest place's, `Jump.closest`). The split it
    fits at, else None."""

    def __call__(self, rung: Rung, said: str, first: int = 0, coarsest: int = 0, *,
                 once: bool = False) -> int | None: ...


type Quotes = dict[tuple[int, int], tuple[int, int, int]]
"""Places and splits (each by its index among the places and the candidate splits) by a quote of them: what
the place frees, the split whose profile priced it and what the start was short by there
(`FitSearch.quoted`)."""


class Jump(NamedTuple):
    """The place a start's schedule reads as fitting (`FitSearch.jumped`): its rung, the index among the
    candidate splits of the split it reads it at (where its walk begins, `walked`'s `first`), what the
    schedule prices it to free and what the start fell short by there, which a miss at it is read against
    (`FitSearch.moved`)."""

    rung: Rung
    first: int
    freed: int
    short: int
    coarsest: int = 0
    """Its walk's lowest split past a fit: above the finest below `first` a process priced short."""
    closest: bool = False
    """Whether no place cleared its shortfall where the schedule priced every one: this the place priced to
    free the most, asked once, a miss of it the search's refusal (row 19633)."""
    defaults: tuple[Rung, ...] = ()
    """A closest place's own at each other options setting the ladder holds, which no schedule prices
    (`kept_at`: a pair of compiles measures what options change): XLA's default effort first, then XLA's
    defaults, each asked where those before it miss, before the search refuses
    (`FitSearch.asked_closest`)."""


class Lower(Protocol):
    """A search's step at a split, whether it keeps its narrow copies, the Newton-Schulz stacks it joins at a
    time (`ns_group`) and whether it keeps its gathered weights (`gathered`), at the objective's rung, lowered
    (`FitSearch.lower`)."""

    def __call__(self, split: int, narrow: bool, ns_group: int | None, gathered: bool = False,
                 loop_gathered: bool = False) -> Candidate: ...


class Beside:
    """Steps lowered beside a compile (`FitSearch.beside_start`) by their split and rung, each a deferred
    result owed to the first ask of its step (`owed`): what its lowering took and recorded, or what it raised,
    which that ask raises and no compile beside it does."""

    def __init__(self) -> None:
        self.held: dict[tuple[int, str], Future[tuple[ProbeCosts, Recorded] | None]] = {}

    def hold(self, key: tuple[int, str], lower: Callable[[], tuple[ProbeCosts, Recorded] | None]) -> bool:
        """`lower`'s outcome held for the ask of `key`'s step once settled, `lower` reading none held for it;
        whether it lowered without raising."""
        held: Future[tuple[ProbeCosts, Recorded] | None] = Future()
        try:
            held.set_result(lower())
        except Exception as error:  # A step lowered ahead of its ask: raised by that ask alone (`owed`).
            held.set_exception(error)
        self.held[key] = held
        return held.exception() is None

    def owed(self, key: tuple[int, str]) -> tuple[ProbeCosts, Recorded] | None:
        """What `key`'s step lowered beside a compile owes its first ask, raising what its lowering raised;
        None where none was."""
        held = self.held.pop(key, None)
        return None if held is None else held.result()


class Parted(Protocol):
    """A search's ask of a rung's parted Newton-Schulz variant where its last miss leaves it so
    (`FitSearch.climbed`'s `parted`), from `candidates[first]` (`once`: there alone)."""

    def __call__(self, rung: Rung, first: int = 0, *, once: bool = False) -> int | None: ...


def released(probes: Sequence, live: Mapping[tuple[str, int], LiveSet], rung: str,
             banked: Mapping[tuple[str, int], int]) -> list[tuple[int, int]] | None:
    """What releasing `rung`'s narrow copies frees of each of its measured misses (`probes`), beside what that
    miss was short by: a miss of its batch's preparation, its step fitting, the bank its state holds resident
    beside the preparation (`banked`); a step's, its peak's casts its update makes them by (`COPIES_SCOPE`,
    its live set `live`) alone, the step reading each master through a cast of its own in their place
    (`NARROW_READ`), which XLA hoists out of the layers' loop and holds whole, the bank's bytes again among
    the temporaries. None where a split of it fit or read no memory."""
    found = []
    for probe in probes:
        if probe.rung_key == rung:
            held = live.get((rung, probe.split))
            if probe.headroom is None or probe.fits or (held is None and (rung, probe.split) not in banked):
                return None
            freed = (banked[(rung, probe.split)] if held is None
                     else sum(size for size, op, _, _ in held.made if COPIES_SCOPE in op))
            found.append((freed, -probe.headroom))
    return found


def placed(start: Rung, rungs: Sequence[Rung], copies: bool = True, *, released: bool = True
           ) -> list[Rung]:
    """The places past `start` in the order a search reads them, the jump's (`FitSearch.jumped`) and the
    frontier's (`FitSearch.below`) alike: the start's copy-only release where it reads narrow copies, then
    each of `rungs` and, where it reads them, its form without them, so a frontier reads a copy-free plan as
    its own. Where the step reads no copies (`copies`, `FitSearch.copies`), a rung and its copy-free form
    lower one program: each is read once, as it stands, and no release of copies none holds (row 14129). None
    the start's copy-free form at any options where its release is not read (`released`, asked last instead:
    `FitSearch.unproven`)."""
    if not copies:
        return list(rungs)
    found = [*([dataclasses.replace(start, narrow=False)] if start.narrow else []),
             *(place for rung in rungs for place in
               ((rung, dataclasses.replace(rung, narrow=False)) if rung.narrow else (rung,)))]
    return found if released else [place for place in found if place.narrow or dataclasses.replace(
        place, narrow=True, xla_defaults=start.xla_defaults, pipelined=start.pipelined) != start]


def predicted_short(rung: Rung, measured: Sequence[tuple[Rung, int]], start: Rung) -> int | None:
    """Subtract the savings measured at other remat levels from this one's shortfall.
    Unmeasured head or copy changes retain ladder order. Credit a change of XLA options only
    after measuring a pair. An estimate can defer a compile but never exclude a plan."""
    def short(at: Rung) -> int | None:
        return next((bytes_ for asked, bytes_ in measured if asked == at), None)

    plain = dataclasses.replace(start, modules=rung.modules, ns_group=rung.ns_group)
    predicted = short(plain)
    if predicted is None:
        return None
    resets: tuple[Callable[[Rung], Rung], ...] = (
        lambda at: dataclasses.replace(at, narrow=start.narrow),
        lambda at: dataclasses.replace(at, tile=start.tile, fused=start.fused),
        lambda at: dataclasses.replace(at, xla_defaults=start.xla_defaults, pipelined=start.pipelined))
    for undone in resets:
        made = _changed(rung, undone)
        if not made:
            continue
        # What the change frees: a rung asked with it, against the same rung asked without it.
        found = next((other - bytes_ for asked, bytes_ in measured
                      if _changed(asked, undone) == made and (other := short(undone(asked))) is not None),
                     None)
        if found is None:
            # Different scheduling may help, but until a pair measures that saving prefer
            # alternatives that actually shrink the graph over a change of XLA defaults.
            if rung.xla_defaults != undone(rung).xla_defaults:
                continue
            return None
        predicted -= max(found, 0)
    return predicted


def _changed(rung: Rung, undone: Callable[[Rung], Rung]) -> tuple[tuple[str, JSON], ...]:
    """The fields `undone` resets on `rung`, as `rung` holds them: the change `rung` makes of that kind."""
    back = undone(rung)
    names = ("tile", "fused", "narrow", "xla_defaults", "pipelined")
    return tuple((name, getattr(rung, name)) for name in names if getattr(rung, name) != getattr(back, name))


def walked(candidates: Sequence[int], first: int, fits: Callable[[int], bool],
           after: Callable[[int], int | None], *, coarsest: int | None = None) -> int | None:
    """Start at the saved or forecast split and follow each measured miss up the ladder.

    A fit can expose a coarser fit because XLA reschedules each shape. Of the splits past the first
    measured miss or the start's lower bound, the coarsest is asked first: its fit ends the walk in one
    compile (a 4B step that fit at 4 was compiled at 2 before the 1 it ran at). Past its miss the walk
    descends to the first that misses. A jump from another rung has no measured lower bound on this rung
    and sets `coarsest` to zero.
    """
    index, missed = first, (first if coarsest is None else coarsest) - 1
    while index is not None:
        if fits(candidates[index]):
            if (coarser := missed + 1) < index and fits(candidates[coarser]):
                return candidates[coarser]
            while index - 1 > coarser and fits(candidates[index - 1]):
                index -= 1
            return candidates[index]
        missed, index = index, after(index)
    return None


def unplanned(probes: Sequence[Probe]) -> str:
    """Why no candidate fits: every candidate the plan compiled, and the closest, the most headroom, with its
    numbers; where none read any, the last, as its compiler refused it (`Probe.refusal`, its own words: XLA's
    or a PJRT plugin's, a compile's limit or an allocation's)."""
    gib = 1024 ** 3
    known = [probe for probe in probes if probe.headroom is not None]
    closest = max(known, key=lambda probe: probe.headroom or 0) if known else probes[-1]
    if closest.headroom is None or closest.temp is None or closest.argument is None:
        said = f"the last, {closest.named()}, its compile refused ({closest.refusal})"
    else:
        placed = "" if closest.beside is None else (
            f" and {closest.beside / gib:.2f} GiB more beside them (outputs no donated argument holds, and "
            "what the loop keeps outside the step)")
        said = (f"the closest, {closest.named()}, needs {closest.temp / gib:.2f} GiB of temporaries"
                f"{placed}, with {closest.argument / gib:.2f} GiB of arguments in use, "
                f"{-closest.headroom / gib:.2f} GiB more than its tightest device has")
    return (f"the training step fits no plan of its batch: {said}. Tried "
            f"{'; '.join(probe.named() for probe in probes)}. Shard the state over more devices "
            "(fsdp), train fewer parameters or shorter rows, or use a device with more memory")
