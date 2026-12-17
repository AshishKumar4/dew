"""The Mosaic GPU toolkit's rings (docs/design/kernel-templates.md): a stream's shared-memory slots a
producer loads by TMA and its consumers read (`Ring`, allocated by `ring`), a step's turn round them
(`Turn`), the views a step's block is copied from (`viewed`: `Pieces`, `Rows`, `Paired`, `Split`), an
operand's parts as streams (`Parted`), a producer's loads and drain (`loads`, `streamed`, `drain`), a
consumer's passing of steps it reads none of (`passed`), and a step's slots of them (`Slots`,
`WholeSlots`; `Beside` its once streams' beside them). The families and walks that compose them are
`mosaic`'s."""

import contextlib
import contextvars
import dataclasses
import functools
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax._src import core as jax_core
from jax._src.pallas.mosaic_gpu import core as plgpu_core
from jax._src.state import types as state_types
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jax.typing import DTypeLike

from dew import _cache, _records
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels.templates import axes, swizzling

Ref = state_types.AbstractRef | state_types.TransformedRef


CLUSTER = "cluster"
"""The axis a launch's cluster of programs runs along (`Family.kernel`'s `cluster`)."""


_UNREAD: contextvars.ContextVar[bool] = _cache.outside_pricing(
    contextvars.ContextVar("unread", default=False))
"""Whether the ring loads being built fill slots no thread still reads (`unread`): their copies take no
warpgroup barrier before each (`Ring.copy`)."""


@contextlib.contextmanager
def unread() -> Iterator[None]:
    """The ring loads built within it fill slots no thread still reads, so their copies skip the warpgroup
    barrier Pallas's warpgroup semantics put before each (its auto barrier, one BAR.SYNC over the issuing
    warpgroup's four warps a copy, so every thread's reads of the destination are done). A refill waits for
    its slot's release (`Ring.free`), at which every thread of every consumer arrives once its own reads are
    done (a warpgroup's mbarrier arrivals a thread each, under Mosaic GPU's lane lowering, each a release):
    a loading consumer's refills (`fed.Feed.refilled`) and a producer warpgroup's loads (`produced`), which
    reads no slot, and whose first fills follow its scope's entry, which every warpgroup meets (a collective
    `run_scoped`). A loading consumer's first fills keep it (`fed.Feed.primed`): its rings' scope may reuse
    memory its own threads were reading."""
    with _records.scoped(_UNREAD, value=True):
        yield


def produced(body: Callable[[], None]) -> Callable[[], None]:
    """`body`, a producer warpgroup's role, its ring loads built `unread`."""
    def run() -> None:
        with unread():
            body()
    return run


class Pieces(tuple):
    """A step's tile loaded as several copies (`viewed`, `Ring.load`): its block's rows in as many equal
    parts, each a view of its own, in order (a `Rows` step's runs)."""


@dataclasses.dataclass(frozen=True)
class Parted:
    """An operand's `parts` streamed under `name` (an fp32 operand's bf16 parts): `stacked`, where its family
    copies a step's block in pieces (`Transport.copies_in_pieces`, a TMA ring's), one stream `name0` whose
    slot holds the parts above one another, a copy a part on its one full barrier (`Pieces`); else a stream a
    part, `name0`, `name1`, ... (an A100's pipeline, which loads a block whole; a tcgen05 pair, whose CTAs
    each load their half of a block). Its allocation (`blocks`, `copies`), views (`views`), a step's slots
    (`tiles`) and swizzles (`swizzled`) all by one set of names (`names`): an fp32 call's output held about
    40 barriers a part apart, whose addresses spilled its producer's drain on an H100 (row 15347)."""

    name: str
    parts: int
    stacked: bool

    @property
    def names(self) -> tuple[str, ...]:
        """Its streams' names: `name0` alone where it is stacked, else one a part."""
        return tuple(f"{self.name}{part}" for part in range(1 if self.joined else self.parts))

    @property
    def joined(self) -> bool:
        """Whether its parts stream as one, a copy a part (`stacked`, past one part)."""
        return self.stacked and self.parts > 1

    def blocks(self, shape: Sequence[int], dtype: DTypeLike) -> dict[str, tuple[tuple[int, ...], DTypeLike]]:
        """Its streams' blocks (`Family.streams`' `blocks`) of a part's tile `shape` in `dtype`: stacked, one
        of its parts above one another."""
        if self.joined:
            return {self.names[0]: ((self.parts * shape[0], *shape[1:]), dtype)}
        return {name: (tuple(shape), dtype) for name in self.names}

    def copies(self) -> dict[str, int]:
        """The copies its streams' steps arrive in (`Family.streams`' `copies`): a part each, stacked."""
        return {self.names[0]: self.parts} if self.joined else {}

    def views(self, views: Sequence, index: Callable) -> dict:
        """Its streams' views (`Family.opened`'s `(ref, index_map)`) of its parts' `views`, in order, each
        step's block at `index`: stacked, one stream of them all (`Pieces`)."""
        if self.joined:
            return {self.names[0]: (Pieces(views), index)}
        return {name: (view, index) for name, view in zip(self.names, views, strict=True)}

    def tiles(self, slots: Mapping) -> tuple:
        """Its parts' tiles in a step's `slots`, in order: stacked, each its share of the one slot's rows."""
        if not self.joined:
            return tuple(slots[name] for name in self.names)
        slot = slots[self.names[0]]
        share = slot.shape[0] // self.parts
        return tuple(slot.at[pl.ds(part * share, share), :] for part in range(self.parts))

    def swizzled(self, swizzle: int) -> dict[str, int]:
        """Its streams' swizzles (`Family.streams`' `swizzles`), each at `swizzle`."""
        return dict.fromkeys(self.names, swizzle)


@dataclasses.dataclass(frozen=True)
class Rows:
    """A block's rows in runs at a table's entries, the toolkit's one table-indexed row form: its run `i`,
    `rows` rows, at run `table[start + i]` of the array's rows (`table` an int32 ref, its entries in runs),
    its other block indices `rest`: a gathered stream's (`Transport.gathers_rows`), each run copied by the
    loading warpgroup (`gathered.Ring`), or interpreted where no lane-level copy runs, a piece of its own
    (`viewed`'s `Pieces`). A paged pool's key tile across the pages it spans takes a run a key
    (`attention_mosaic_forward.paged_reads`). `tiled`, whether its runs are the same at every step of a tile
    (a gathered product's rows: `start` the tile's, the step in `rest`), so a load reading them ahead reads
    them once a tile (`Ahead`). `slots`, each entry's run its quotient by them (a gathered product's sorted
    slots read as their tokens, `gemm.Gather`'s), taken as each entry is read."""

    table: Any
    start: Any
    rest: tuple
    rows: int
    tiled: bool = False
    slots: int = 1
    live: Any = None
    """The step's runs from its first that are any product's (an int32 scalar: a grouped tile's rows before
    its group's end, `mosaic_gpu._gmm_views`), which a gathered ring's load alone copies (`gathered.Gathers`,
    `gathered.GatheredCopies`); None, every run."""

    def window(self, height: int) -> tuple:
        """The table's entries a step of `height` runs reads, from `start` and at most its last, and how
        many lie from there to its end (at least one, an int32 scalar): a gathered ring's copies read a run
        past them at the last (`gathered.row_copies`, `Gathers`, `filled`), so no table is extended to every
        step's runs. The table holds `height` entries at least (its launch's, `mosaic_gpu._row_table`)."""
        length = self.table.shape[0]
        start = jnp.minimum(self.start, length - 1)
        return self.table.at[pl.ds(start, height)], jnp.asarray(length - start, jnp.int32)

    def entry(self, at):
        """Run `at`'s entry as its run's row: the table's, its quotient by `slots`."""
        entry = self.table[self.start + at]
        return entry if self.slots == 1 else lax.div(entry, jnp.asarray(self.slots, entry.dtype))


@dataclasses.dataclass(frozen=True)
class Among:
    """A stream's view whose source is chosen at run time among several arrays' views, standing for the
    whole view (`viewed`): `which(step)` the index of the one step `step` reads (traced: a launch's column
    tile among matrices side by side, `beside.Beside`, the same at every step; the product a step of a
    concatenated contraction falls in, `mosaic_gpu.Chained`), each of `sources` a view `(ref, index_map)` of
    its own. At a step another source is chosen for, a source's map may give indices past its array: its
    tile stays address arithmetic, never copied or prefetched (`Chosen`)."""

    which: Callable
    sources: tuple


@dataclasses.dataclass(frozen=True)
class Live:
    """A stream's view whose rows from a traced count on are no product's (a grouped tile's past its group's
    end, `mosaic_gpu._gmm_views`): `view` the stream's own `(ref, index_map)`, `rows` that count (an int32
    scalar, the same at every step of the tile). A step's tile (`viewed`) is `Bounded`, of which a ring's
    load copies the least rung holding those rows (`live_rungs`) and a prefetch reads that rung alone."""

    view: tuple
    rows: Any


@dataclasses.dataclass(frozen=True)
class Bounded:
    """A step's tile of a `Live` view (`viewed`): `tile` the block, `rows` its live rows. A slot's rows past
    the rung its load copies hold what the slot last held: a product's rows each its own row's, never stored
    (its stores and flags the group's rows alone), every hook of a grouped call reading a row's own (a tile
    across two groups holds another group's rows there as it is)."""

    tile: Any
    rows: Any


def live_rungs(height: int) -> tuple[tuple[int, int], ...]:
    """The rungs a `Bounded` tile of `height` rows copies at, each `(least, rows)`: whole 8-row tiles
    (`swizzling.TILE_ROWS`, a TMA box's swizzled rows) doubling to the block's, a tile's live rows above
    `least` and at most `rows` copied at that rung's rows, so a copy reads under twice its live rows and one
    copy a step arrives at the slot's barrier, as any view's."""
    found, rows = [], min(swizzling.TILE_ROWS, height)
    while rows < height:
        found.append(rows)
        rows *= 2
    found.append(height)
    return tuple(zip((0, *found[:-1]), found, strict=True))


def live_rung(rows: int, height: int) -> int:
    """The rows a `Bounded` tile of `height` rows copies holding `rows` live ones (`live_rungs`): its
    planner's price of the read (`grouped_mosaic._Mosaic._priced`)."""
    return next(rung for _, rung in live_rungs(height) if min(rows, height) <= rung)


def at_live_rung(tile: Bounded, height: int, issue: Callable[[int], None]) -> None:
    """`issue(rows)` at the one rung of `live_rungs(height)` holding `tile`'s live rows: one conditional of a
    branch a rung (`lax.switch`), so a count of its work takes the most of any rung's, never their sum."""
    rungs = live_rungs(height)
    index = jnp.int32(0)
    for least, _ in rungs[1:]:
        index = index + (tile.rows > least).astype(jnp.int32)
    lax.switch(index, [functools.partial(issue, rows) for _, rows in rungs])


@dataclasses.dataclass(frozen=True)
class Chosen:
    """A step's tile of an `Among` view (`viewed`): `which`, the traced index of the source the step reads,
    and each source's tile at the step; a ring's load copies the chosen one's alone (`Ring.copy`), one copy a
    step as any other view's, and a prefetch reads it alone (`prefetch`)."""

    which: Any
    tiles: tuple


@dataclasses.dataclass(frozen=True)
class Paired:
    """A step's block indices in a pair's view, which the two CTAs of a pair (`Family.pairs_product`) load
    between them: `indices` in the pair's blocks, its block the slot's twice along `along` (`viewed`), each
    CTA loading its half of it into its own slot (`Split`)."""

    indices: tuple
    along: int


@dataclasses.dataclass(frozen=True)
class Split:
    """A pair's step block (`Paired`, `viewed`): `ref`, the pair's block, which each CTA of the pair loads
    its half of along `along`."""

    ref: Any
    along: int


def prefetch(view) -> None:
    """An L2 prefetch of a step's view (`viewed`, `plgpu.async_prefetch`): a `Chosen` tile's chosen source's
    alone, as a ring's load copies it (`Ring.copy`)."""
    if isinstance(view, Chosen):
        for index, tile in enumerate(view.tiles):
            pl.when(view.which == index)(functools.partial(prefetch, tile))
        return
    if isinstance(view, Bounded):
        at_live_rung(view, view.tile.shape[0],
                     lambda rows: plgpu.async_prefetch(view.tile.at[pl.ds(0, rows)]))
        return
    plgpu.async_prefetch(view)


def viewed(view: "Among | tuple", block: tuple, step):
    """Resolve a source at this step. All pieces of a stacked operand share one index lookup."""
    if isinstance(view, Among):
        return Chosen(view.which(step), tuple(viewed(source, block, step) for source in view.sources))
    if isinstance(view, Live):
        return Bounded(viewed(view.view, block, step), view.rows)
    ref, index_map = view
    return _at(ref, block, index_map(step))


def _at(ref, block: tuple, indices):
    if isinstance(ref, Pieces):
        share = (block[0] // len(ref), *block[1:])
        return Pieces(_at(each, share, indices) for each in ref)

    if isinstance(indices, Paired):
        pair = tuple(extent * 2 if axis == indices.along else extent for axis, extent in enumerate(block))
        return Split(axes.blocked(ref, pair, indices.indices), indices.along)
    if isinstance(indices, Rows):
        run = (indices.rows, *block[1:])
        return Pieces(axes.blocked(ref, run, (indices.entry(each), *indices.rest))
                      for each in range(block[0] // indices.rows))
    return axes.blocked(ref, block, indices)


def held_together(rings: dict) -> list[dict]:
    """Group by the load barrier itself, retaining group and stream order."""
    groups: dict[int, dict] = {}
    for key, ring in rings.items():
        groups.setdefault(id(ring.full), {})[key] = ring
    return list(groups.values())


@dataclasses.dataclass(frozen=True)
class Ahead:
    """The next step's view of a ring whose views read memory to address a step (a `Rows` table's entries:
    `reads_ahead`), handed to its load (`Ring.load`'s `ahead`) so it reads those of the next step under this
    one's copies (`gathered.Committed`): `view` the next step's, resolved by the load that reads it ahead
    (a call: an ordinary ring, which reads no step ahead, never resolves it, so no step past the walk's last
    is addressed, base review 103007773 F1), `live` whether the walk has that step and reads it (none where
    its rows are the tile's, `Rows.tiled`: the step's own read for every step), `held` whether this step's
    own were read before (not a walk's first step), and `parity` the half of the ring's two steps' entries
    this step's are in (its counter's parity; a tiled view's the first, every step of its tile)."""

    view: Callable[[], Any]
    live: Any
    held: Any
    parity: Any


def reads_ahead(indices) -> bool:
    """Whether a stream's step `indices` (its view's index map's at the step) read memory to address it: a
    table's (`Rows`), whose entries its load reads at the step before (`Ahead`)."""
    return isinstance(indices, Rows)


def stepped_in(rings: dict, turn_of: Callable, view_of: Callable, ahead_of: Callable | None = None) -> None:
    """Load each barrier group once. Start every gather before a single drain so one wait
    cannot wait on another stream's next-step reads. Joined streams share one free slot."""
    groups = held_together(rings)
    lone = {at: _LoneStep(ring, turn_of(key, ring), view_of(key, ring),
                          None if ahead_of is None else ahead_of(key, ring))
            for at, group in enumerate(groups) if len(group) == 1 for key, ring in group.items()}
    for step in lone.values():
        step.ring.started(step.turn, step.view, step.ahead)
    ahead = [step for step in lone.values() if step.ahead is not None]
    if ahead:
        ahead[0].ring.drained([(step.view, step.ahead) for step in ahead])
    # The loads in the groups' own order.
    for at, group in enumerate(groups):
        if at in lone:
            step = lone[at]
            step.ring.load(step.turn, step.view, step.ahead)
        else:
            _joined_loaded(group, turn_of, view_of)


@dataclasses.dataclass(frozen=True)
class _LoneStep:
    """A ring holding its own barrier pair at a step (`stepped_in`): its turn, its view and the next step's
    (`Ahead`, None where it reads none ahead)."""

    ring: "Ring"
    turn: "Turn"
    view: Any
    ahead: "Ahead | None"


def _joined_loaded(group: dict, turn_of: Callable, view_of: Callable) -> None:
    """A joined pair's step loaded (`held_together`): its slot freed once and each member copied into it."""
    key, lead = next(iter(group.items()))
    # One slot for the pair (its rings hold one depth, `joined`), its index formed once (`Ring.load`).
    turn = turn_of(key, lead)
    slot = opaque(turn.slot)
    lead.free(turn, slot)
    for key, ring in group.items():
        ring.copy(slot, view_of(key, ring))


def _keyed(rings) -> dict:
    """`rings` (a sequence) keyed by their places, as `held_together` groups them."""
    return dict(enumerate(rings))


def _lead(group: dict) -> "Ring":
    """A group's first ring (`held_together`), which waits and arrives for every ring of it."""
    return next(iter(group.values()))


def loads(rings: dict, counter, scheduled, done, *, once: dict | None = None,
          settled: frozenset = frozenset(), waited: Callable[[], None] | None = None) -> None:
    """A producer's loads of one persistent tile (`persistent.tiled`'s visit of its `Scheduled`): its once
    streams' blocks first (`Scheduled.once`), each into its one-deep ring at the tile's turn (`done`, the
    active tiles before it), then each of its steps' blocks into its stream's ring at the step the rings are
    at (`counter`, `step_loaded`), none where it streams nothing. A tile's once blocks load before its
    steps': its consumers wait for them before their first step, and a once slot is free once every
    consumer has walked the tile before.

    With `settled` streams (`bodies.settled`'s operands), the program's first tile with steps (no step
    loaded before it: `counter` 0) issues their first steps, as many as their rings hold, before the
    producer's wait (`waited`, `bodies.dependent`'s `roles`), then the others' and its later steps after it:
    each copy at its own step's turn into its slot's first fill, which waits for no release (`Ring.free`),
    one arrival at its slot's load barrier (a joined pair's every member's, `Ring.copy`), so the copies
    are the ones a plain walk issues, earlier. Each ring loads at the tile (`Ring.on_tile`)."""
    active, steps = scheduled.active, scheduled.steps
    rings = {name: ring.on_tile(counter, scheduled.spanned, steps) for name, ring in rings.items()}
    walked = jnp.where(active, steps, 0)
    if settled:
        if waited is None:
            raise ValueError("a producer reading settled streams ahead waits after them: `waited` its wait")
        early = {name: ring for name, ring in rings.items() if name in settled}
        later = {name: ring for name, ring in rings.items() if name not in settled}
        first = counter == 0
        filled = jnp.where(first, jnp.minimum(walked, min(ring.stages for ring in early.values())), 0)

        def ahead() -> None:
            pl.loop(0, filled)(lambda step: step_loaded(early, scheduled.views, counter, step, walked))
            waited()

        pl.when(active & first)(ahead)

        @pl.loop(0, walked)
        def _(step):
            if later:
                pl.when(step < filled)(lambda: step_loaded(later, scheduled.views, counter, step, walked))
            pl.when(step >= filled)(lambda: step_loaded(rings, scheduled.views, counter, step, walked))
        return
    if once:
        pl.when(active)(lambda: loaded_once(once, scheduled.once, done))
    pl.loop(0, walked)(lambda step: step_loaded(rings, scheduled.views, counter, step, walked))


def step_loaded(rings: dict, views: Mapping, counter, step, walked) -> None:
    """A tile's step `step` of `walked` loaded into `rings` at the step the rings are at (`counter`, the
    tile's first), each from its view; a ring whose views read memory to address a step (`reads_ahead`) given
    the next step's view (`Ahead`), so it reads that step's addresses under this one's copies (an emulated
    B200's gathered kernel gradient waited 805 cycles of its load warps' 1,700-1,900 a step for its table
    entries, its slot's release 72: em7x-3)."""
    # Each view its rings load, its index map evaluated once at the step (base review ae8a242ed F5), its
    # view fixed there; a view whose ring another warp loads is not evaluated here (row 8700).
    fixed = {name: view if not isinstance(view := views[name], tuple) else
             (view[0], functools.partial(lambda indices, _: indices, view[1](step)))
             for name in rings}

    def ahead(name, ring):
        view = fixed[name]
        if not (isinstance(view, tuple) and reads_ahead(indices := view[1](step))):
            return None
        # A tile's rows read at its first step and held for its others (base review ae8a242ed F6).
        live, parity = ((False, 0) if indices.tiled
                        else (step + 1 < walked, jnp.asarray(counter + step, jnp.int32) % 2))
        return Ahead(functools.partial(ring.viewed, views[name], step + 1), live, step > 0, parity)

    stepped_in(rings, lambda name, ring: ring.turn(counter + step),
               lambda name, ring: ring.viewed(fixed[name], step), ahead)


def loads_rewritten(rings: dict, masked: dict, prepared: Callable, counter, scheduled, done) -> None:
    """A producer's loads of one persistent tile (`loads`, no once streams) with each step's slots rewritten
    behind them by the same warpgroup (a register family's `persist`'s `prepared`, `step_rewritten`): step
    `j`'s once step `j + lag` is issued, `lag` the rings' least slots less two, so its wait finds its loads
    landed under the loads after it and a slot is published a step before its consumers reach it (a
    slot's refill waits for its release, which its publish precedes: `lag` under the slots); the tile's last
    `lag` steps' after its loads. A warpgroup more beside the consumers would hold its registers at the
    program's launch share, which ptxas assembles every thread within: 128 at four warpgroups, where a
    consumer's warpgroup MMA took 154 (C7602)."""
    del done
    active, steps, views = scheduled.active, scheduled.steps, scheduled.views
    # One depth for every ring: a rewrite of each step's slots takes them at one turn (`step_rewritten`).
    depths = {name: ring.stages for name, ring in rings.items()}
    lag = max(0, one_depth(min(depths.values()), depths) - 2)
    walked = jnp.where(active, steps, 0)

    def rewrite(index):
        step_rewritten(rings, masked, prepared, scheduled.tile, counter, index)

    @pl.loop(0, walked)
    def _(step):
        step_loaded(rings, views, counter, step, walked)
        pl.when(step >= lag)(lambda: rewrite(step - lag))

    pl.loop(jnp.maximum(walked - lag, 0), walked)(rewrite)


def loaded_once(rings: dict, views: Mapping, counter=0) -> None:
    """A producer's loads of a walk's once streams (`Walk.once`): each its block, which every step reads,
    into its one-deep ring's slot at `counter` (a persistent tile's turn, `loads`; a walk's one, 0), a barrier
    pair at a time (`stepped_in`: a joined pair's slot freed once)."""
    stepped_in(rings, lambda name, ring: ring.turn(counter), lambda name, ring: ring.viewed(views[name], 0))


def released_once(rings: dict, counter) -> None:
    """A walk's once streams' slots at `counter` given back after its last step (`loaded_once`'s), once a
    barrier pair (`released`: a joined pair's one release barrier arrived at once)."""
    if rings:
        lead = next(iter(rings.values()))
        released(rings, lead.turn(counter), lead.stages)


stream_index = derivatives.marked(derivative_kinds.Streamed(), lambda index: index)
"""A producer's streamed step's index through its mark (`derivative_kinds.Streamed`), the identity inlined as
it lowers: what a count of its work reads as one step of the stream its consumers share (`streamed`)."""


def streamed(rings: tuple, views, lo, hi, *, counted=0) -> None:
    """A producer's loads of steps `lo` to `hi` into `rings`, each ring's step counted from `lo`, `counted`
    turns past the ring's first (a walk of the same steps again, its rotation continuing), and loaded from
    its view of `views(step)`, then each ring drained; each step marked (`stream_index`)."""
    keyed = _keyed(rings)

    @pl.loop(lo, hi)
    def _(index):
        index = stream_index(index)
        given = dict(zip(keyed, views(index), strict=True))
        stepped_in(keyed, lambda key, ring: ring.turn(index - lo + counted), lambda key, ring: given[key])

    drain(rings, counted + hi - lo)


def passed(rings: tuple, lo, hi, *, first: jax.Array | int = 0, between=None) -> None:
    """A consumer's steps `lo` to `hi` of `rings` it reads none of (another consumer's), each ring's load
    awaited and its slot released as a reading consumer's are (counted from `first`): a wait takes its
    barrier's next phase, so every consumer waits on every load; `between()` after each step."""
    @pl.loop(lo, hi)
    def _(index):
        for ring in map(_lead, held_together(_keyed(rings))):
            turn = ring.turn(index - first)
            ring.acquire(turn)
            ring.release(turn)
        if between is not None:
            between()


@dataclasses.dataclass(frozen=True)
class Turn:
    """Step `counter`'s turn of a ring of `stages` slots (`Ring`), the counter running from the ring's first
    load: its slot, `counter % stages`, and its rotation, `counter // stages`, the phase of the slot's
    barriers its waits take. Every slot's barriers complete one phase a rotation, so the one rotation serves
    them all (`plgpu.barrier_wait`'s `phase`), with no phase tracked a barrier. A slot a Python int
    where a walk knows it (a rotation unrolled: `stepping`), traced otherwise; the parities integer arithmetic
    (a warp's Mosaic lowering takes no boolean not)."""
    counter: jax.Array | int
    slot: jax.Array | int
    rotation: jax.Array | int

    @classmethod
    def of(cls, counter, stages: int) -> "Turn":
        """Step `counter`'s turn of a ring of `stages` slots."""
        return cls(counter, counter % stages, counter // stages)

    @property
    def parity(self):
        """The parity of the phase its fill completes, which a wait for it takes."""
        return self.rotation % 2 == 1

    def ahead(self, steps: int, stages: int) -> "Turn":
        """The turn `steps` after it (fewer than `stages`), its slot constant where this one's is."""
        if isinstance(self.slot, int):
            slot = self.slot + steps
            return Turn(self.counter + steps, slot % stages, self.rotation + slot // stages)
        return Turn.of(self.counter + steps, stages)

    def within(self, rotation: int, stages: int) -> "Turn":
        """This turn of a walk rotating every `rotation` steps (its deepest ring's slots) as a ring of
        `stages` slots takes it, `stages` dividing `rotation`: its slot and rotation that ring's own, its slot
        a constant where this one's is."""
        if stages == rotation:
            return self
        return Turn(self.counter, self.slot % stages,
                    self.rotation * (rotation // stages) + self.slot // stages)

    def back(self, steps: int, stages: int) -> "Turn":
        """The turn `steps` before it (fewer than `stages`), its slot constant where this one's is."""
        if isinstance(self.slot, int):
            return Turn(self.counter - steps, (self.slot - steps) % stages,
                        self.rotation if self.slot >= steps else self.rotation - 1)
        return Turn.of(self.counter - steps, stages)


def opaque(slot) -> jax.Array:
    """Form the barrier and tile addresses for this slot where the walk uses them.
    An unrolled rotation supplies constant slots. Without the barrier, hoisting their
    addresses out of the loop keeps registers live through the epilogue and can spill."""
    return lax.optimization_barrier(jnp.asarray(slot, jnp.int32))


@dataclasses.dataclass(frozen=True)
class Ring:
    """Persistent shared-memory slots. Turn t uses slot t % stages, alternating the
    barrier phase each wrap, including across tiles. A producer may reuse a slot only
    after all consumers release it. The last fill of each slot must drain before exit.

    The load barrier counts one arrival per copy. Consumers of a shared cluster release
    to every CTA in the cluster. A tensor-core commit can release for its consumers.
    The bounded interleaving checks in test_ring_protocol exercise these preconditions
    of Ring.ring_safe, including parity, late reads and missing arrivals."""
    smem: jax.Ref | state_types.TransformedRef
    full: jax.Ref
    consumed: jax.Ref

    span = 1
    """The steps a slot holds: one (a spanned ring's several, `mosaic_sm100.ScaleRing`)."""

    def on_tile(self, counter, turned, steps) -> "Ring":
        """The ring at a persistent tile of `steps` steps from step `counter`, its ragged slots' walks
        before it `turned` turns (`persistent.Scheduled.spanned`): itself; a ring whose slots each walk holds
        from its own first step bound to the tile (`mosaic_sm100.ScaleRing`'s ragged spans)."""
        del counter, turned, steps
        return self

    def drained_turns(self, end, turned=None):
        """The slot turns its loads took over `end` steps, the slots' turns carried (`turned`) where its
        walks' slots are their own: a step's each; a spanned ring's its own (`mosaic_sm100.ScaleRing`)."""
        del turned
        return end

    @property
    def stages(self) -> int:
        """The walk's turns of the ring a rotation: its slots, a step's each."""
        return self.slots

    @property
    def slots(self) -> int:
        """The ring's slots: its allocation's leading dimension."""
        return int(self.smem.shape[0])

    def issued_by(self, index: int, count: int) -> "Ring | None":
        """The ring as load warp `index` of a producer's `count` issues into it: a ring's loads the first's
        alone (one issuing thread arrives at a slot's load barrier and copies its step, None for the
        others); a ring whose step spreads over them, each one's share (`gathered.Committed`)."""
        del count
        return self if index == 0 else None

    @property
    def block(self) -> tuple:
        """The block a slot holds."""
        return self.smem.shape[1:]

    @property
    def multicast(self) -> tuple | None:
        """The cluster axes the ring's loads are multicast along: its release barrier's, a cluster's (`ring`);
        None where the ring is its program's own."""
        return collective_axes(self.consumed)

    def turn(self, counter) -> Turn:
        """Step `counter`'s turn (traced, or a Python int)."""
        return Turn.of(counter, self.stages)

    def initialized(self) -> None:
        """The ring's barriers ready, by every warpgroup before the roles split: Pallas's own, allocated
        initialized."""

    def viewed(self, view: tuple, step):
        """Step `step`'s source of the stream's view (`viewed`), as `load` takes it."""
        return viewed(view, self.block, step)

    def started(self, turn: Turn, view, ahead: Ahead | None = None) -> None:
        """The step's addresses' reads a tile's first step issues before any ring of the step loads
        (`stepped_in`), where its load reads them ahead (`ahead`): nothing for a ring that reads none ahead
        (`gathered.Committed`'s own)."""
        del turn, view, ahead

    def drained(self, steps: list) -> None:
        """The step's address reads of every ring that reads them ahead (`steps`: each one's view and
        `Ahead`) awaited once, after every ring's `started` and before any loads (`stepped_in`): a ring that
        reads none ahead is never asked (`gathered.Committed`'s own)."""
        del steps

    def load(self, turn: Turn, view, ahead: Ahead | None = None) -> None:
        """The producer's load of `turn`'s step from `view`, once its slot is free (`free`, `copy`): the
        slot's index formed once (`opaque`) for its wait and its copies, as an index each formed apart repeats
        its arithmetic past the barrier (extra moves, integer ops and a register at an H100's fused dK/dV).
        A view that reads its addresses (`Rows`, `ahead` the next step's) reads them as it copies: an
        interpreted walk's pieces, each run's entry read where it is copied; a ring reading a step's addresses
        under the step before's copies is its own (`gathered.Committed`)."""
        del ahead
        slot = opaque(turn.slot)
        self.free(turn, slot)
        self.copy(slot, view)

    def free(self, turn: Turn, slot) -> None:
        """The producer's wait for `turn`'s slot (`slot`, its index `opaque`) to be free: released by the last
        rotation's step, whose parity is the other; none for a slot's first fill (`turn` a turn of its
        `slots`, a spanned ring's slot's own: `mosaic_sm100.ScaleRing`)."""
        pl.when(turn.counter >= self.slots)(lambda: plgpu.barrier_wait(
            self.consumed.at[slot], phase=turn.rotation - 1))

    def copy(self, slot, view) -> None:
        """A step copied from `view` into `slot` (its index `opaque`), freed (`free`): `Pieces` each into its
        part of the slot's rows, one arrival each at the slot's load barrier, which takes as many (`ring`'s
        `copies`, a joined pair's every member's, `joined`)."""
        if isinstance(view, Chosen):
            # The chosen source's copy alone, one arrival as any view's.
            for index, tile in enumerate(view.tiles):
                pl.when(view.which == index)(functools.partial(self.copy, slot, tile))
            return
        unsynced = _UNREAD.get()
        if isinstance(view, Bounded):
            # Its live rows' rung alone, a whole tile's rows from the slot's first, one arrival.
            def rung(rows: int) -> None:
                plgpu.copy_gmem_to_smem(view.tile.at[pl.ds(0, rows)], self.smem.at[slot, pl.ds(0, rows)],
                                        self.full.at[slot], collective_axes=self.multicast,
                                        unsafe_no_auto_barrier=unsynced)
            at_live_rung(view, self.block[0], rung)
            return
        if not isinstance(view, Pieces):
            plgpu.copy_gmem_to_smem(view, self.smem.at[slot], self.full.at[slot],
                                    collective_axes=self.multicast, unsafe_no_auto_barrier=unsynced)
            return
        rows = self.block[0] // len(view)
        for index, piece in enumerate(view):
            for source, destination in self.parts(slot, index * rows, piece):
                plgpu.copy_gmem_to_smem(source, destination, self.full.at[slot],
                                        collective_axes=self.multicast, unsafe_no_auto_barrier=unsynced)

    def parts(self, slot, start: int, piece) -> list[tuple]:
        """A piece's copies into `slot`'s rows from `start` (`load`), each a source and its destination, as
        `piece_cells` lays them out: the slot's rows as its transforms index them, where they are whole tiles
        of rows (`TILE_ROWS`) or the slot is plain; else (`split`), a row's alone (a gathered stream's, `Rows`
        of one row), each of its tiles' columns into the slot's physical row at its swizzle. TMA swizzles a
        row by its address (a 128-byte-aligned row swizzled as the pattern's row it lies at), so it lands as
        its tile's row."""
        rows, smem = piece.shape[0], self.smem
        swizzle = swizzling.swizzle_of(smem)
        cells = piece_cells(self.block, smem.dtype, swizzle, rows)
        if cells is None:
            return [(piece, smem.at[slot, pl.ds(start, rows)])]
        # Copied whole, the piece would make one arrival of the copies its barrier counts (`piece_copies`),
        # and slice its slot's tiles.
        if (physical := _physical(smem)) is None:
            raise NotImplementedError(f"a piece of {rows} rows copied into a slot staged at {swizzle} bytes "
                                      f"is copied a tile's row at a time, which a ref that states no staging "
                                      f"(JAX 0.12.1's) gives no physical view to address")
        width = cells[0]
        return [(piece.at[pl.ds(row, 1), pl.ds(column * width, width)],
                 physical.at[slot, (start + row) // swizzling.TILE_ROWS, column,
                             pl.ds((start + row) % swizzling.TILE_ROWS, 1)])
                for row, column in cells[1]]

    def slot(self, turn: Turn):
        """`turn`'s slot, its load awaited by the step already (a ring of a joined pair whose first ring's
        wait covers it, `Slots`)."""
        return self.smem.at[opaque(turn.slot)]

    def acquire(self, turn: Turn):
        """A consumer's wait for `turn`'s load: its slot. Each load is waited for by each consumer, as every
        phase of a barrier is by each thread that waits on it; a wait again for the same turn returns at
        once, its slot not refilled until released."""
        self.loaded(turn)
        return self.smem.at[opaque(turn.slot)]

    def loaded(self, turn: Turn) -> None:
        """A consumer's wait for `turn`'s load alone (`acquire`'s)."""
        plgpu.barrier_wait(self.full.at[opaque(turn.slot)], phase=turn.rotation)

    def release(self, turn: Turn) -> None:
        """A consumer's release of `turn`'s slot, whose reads (and MMAs) are done."""
        plgpu.barrier_arrive(self.consumed.at[opaque(turn.slot)])


def publish_barriers(rewrites: tuple[int, ...]) -> tuple:
    """Each rewritten ring's slots' publish barriers (a family's `persist`'s `prepared`), by its slot count:
    the one statement `persist` scopes and its planner prices (`persist_scratch`)."""
    return tuple(plgpu.Barrier(num_barriers=stages) for stages in rewrites)


def rewritten(opened: dict, masked: dict, prepared: Callable, counter, scheduled, done) -> None:
    """A rewriting role's visit of a persistent tile (tcgen05's `persist`'s `prepared`): each of its steps'
    slots rewritten once loaded (`step_rewritten`); none where the tile streams nothing."""
    del done
    active, steps, tile = scheduled.active, scheduled.steps, scheduled.tile
    pl.when(active)(lambda: pl.loop(0, steps)(
        lambda index: step_rewritten(opened, masked, prepared, tile, counter, index)))


def step_rewritten(opened: dict, masked: dict, prepared: Callable, tile, counter, index) -> None:
    """A tile's step `index` (its rings at `counter` at its first) rewritten by a rewriting role: its slots,
    once loaded, rewritten (`prepared(tile, index, slots)`), the writes published to the async proxy
    (`plgpu.commit_smem`) and each ring's `masked` barrier of the step arrived at, which the products wait
    for in the loads' place (a ring of three parties: the loads, the rewrite, the products). The role
    releases no slot: the products do, once they have read it."""
    turn = Turn.of(counter + index, min(ring.stages for ring in opened.values()))
    slots = {name: ring.acquire(turn) for name, ring in opened.items()}
    prepared(tile, index, slots)
    plgpu.commit_smem()
    for barriers in masked.values():
        plgpu.barrier_arrive(barriers.at[opaque(turn.slot)])


def _physical(smem) -> state_types.TransformedRef | None:
    """`smem`'s rows as they lie (`Ring.parts`): unswizzled through the staging the ref states itself (JAX
    0.12.0's), over its base, the physical buffer, its tiles not undone; None for a ref that states none (JAX
    0.12.1's, its staging noted apart, `swizzling.staging_of`), which gives no physical view to address."""
    if not isinstance(smem, state_types.TransformedRef):
        return None
    unswizzled = next((transform for transform in smem.transforms
                       if isinstance(transform, plgpu_core.UnswizzleRef)), None)
    return None if unswizzled is None else state_types.TransformedRef(smem.ref, (unswizzled,))


def piece_cells(block: tuple, dtype, swizzle: int | None, rows: int
                ) -> tuple[int, tuple[tuple[int, int], ...]] | None:
    """The one geometry of a piece of `rows` rows copied into a slot of `block` staged at `swizzle`, which
    `Ring.parts` copies and `piece_copies` counts: None where it is copied once; where `split`, the columns of
    one of the slot's swizzled tiles and each copy's `(row, column tile)`, a row's tiles apart. Counted apart
    from its copies, a 256-deep gathered step's barrier waited forever (row 4516)."""
    if swizzle is None or not split(swizzle, rows):
        return None
    width = swizzling.swizzle_columns(dtype, swizzle)
    return width, tuple((row, column) for row in range(rows) for column in range(block[1] // width))


def piece_copies(block: tuple, dtype, swizzle: int | None, rows: int) -> int:
    """The copies of a piece of `rows` rows into a slot of `block` at `swizzle` (`piece_cells`), the
    arrivals its load barrier takes of it (`ring`'s `copies`)."""
    cells = piece_cells(block, dtype, swizzle, rows)
    return 1 if cells is None else len(cells[1])


def split(swizzle: int | None, rows: int) -> bool:
    """Whether `Ring.parts` copies a piece of `rows` rows apart, a row's tile at a time: rows no whole tiles
    (`TILE_ROWS`) of a swizzled slot (a stated swizzle of 32 bytes or more; 16 only tiles)."""
    return (swizzle not in (None, swizzling.UNSWIZZLED) and swizzle >= swizzling.NARROWEST_SWIZZLE_BYTES
            and rows % swizzling.TILE_ROWS != 0)


def drain(rings: Iterable[Ring], end, turned=None) -> None:
    """The producer's wait, after its last load (step `end - 1`), for the consumers' release of each slot of
    `rings` it filled last, so no slot is freed (or reallocated) while a consumer still reads it, and every
    release is seen: the rings of a depth drained together (`drained`)."""
    rings = tuple(_lead(group) for group in held_together(_keyed(rings)))
    # Each ring's last fills by its slots' own turns (`Ring.drained_turns`: a step's each, a spanned ring's
    # whole spans of them or each walk's share where its walks' slots are their own, `turned`), the rings of
    # one span and depth drained together.
    together: dict[tuple[int, int], list[Ring]] = {}
    for ring in rings:
        together.setdefault((ring.span, ring.slots), []).append(ring)
    for (_, slots), group in sorted(together.items()):
        drained(tuple(ring.consumed for ring in group), group[0].drained_turns(end, turned), slots)


def drained(barriers: Sequence, end, stages: int) -> None:
    """The completions of the last `stages` of `end` turns round each of `barriers` (`stages` a ring each), a
    slot's each (`Turn`), which no later turn of the slot waited for: each barrier ends at the phase its
    waiters saw. A slot's turn is shared across rings and waited for under one guard per slot, keeping one
    predicate live at a time regardless of ring depth: draining one ring after another held each slot's guard
    across rings, exhausting the per-thread predicate budget on deep multi-ring pipelines and spilling
    predicates. With no depth-bound count left, no resource states predicates: the compile gate's deepest
    rings hold it (their spilled bytes)."""
    for back in range(1, stages + 1):
        turn = Turn.of(end - back, stages)

        @pl.when(turn.counter >= 0)
        def _(turn=turn):
            for barrier in barriers:
                plgpu.barrier_wait(barrier.at[opaque(turn.slot)], phase=turn.rotation)


def ring(block: tuple, dtype, stages: int, *, consumers: int = 1, multicast: bool = False,
         swizzle: int | None = None, copies: int = 1, released_by_products: bool = False) -> dict:
    """A `Ring`'s allocations for `pl.run_scoped`: `stages` slots of `block` in `dtype` (their rows staged
    at `swizzle`, `staged`), a load barrier each that a step's `copies` arrive at (`Pieces`), and a release
    barrier each that `consumers` arrive at, with `multicast` the `consumers` of each program of the cluster
    (`CLUSTER`), whose programs share the ring's blocks; or, `released_by_products`, that the products
    reading a slot arrive at once by their commit (tensor-core ordered: tcgen05's). `Ring(**allocated)` once
    scoped."""
    if released_by_products:
        consumed = plgpu.Barrier(num_barriers=stages, orders_tensor_core=True)
    elif multicast:
        consumed = plgpu.ClusterBarrier(collective_axes=(CLUSTER,), num_arrivals=consumers,
                                        num_barriers=stages)
    else:
        consumed = plgpu.Barrier(num_arrivals=consumers, num_barriers=stages)
    return {'smem': swizzling.staged((stages, *block), dtype, swizzle),
            'full': plgpu.Barrier(num_arrivals=copies, num_barriers=stages), 'consumed': consumed}


JOINED = "+"
"""What joins a joined pair's stream names into its allocation's key (`joined`, `opened`), a name marked
multicast (`MULTICAST`) where its loads are a cluster's."""

MULTICAST = "*"


def joined(members: dict[str, dict], multicast: tuple[str, ...] = ()) -> tuple[str, dict]:
    """One barrier pair for the rings of `members` (each `ring`'s allocations, at one depth), CUTLASS's
    PipelineTmaAsync for a GEMM's operands: their slots as they are, a load barrier each slot that every
    member's copies of a step arrive at, its bytes theirs together, and a release barrier each slot that the
    consumers arrive at once a step for all of them, a cluster's where any member is multicast (its slot is
    free once every program's consumers released it, as a multicast ring's is, a stricter wait for a member
    of its own). Its key (`JOINED`-joined names, each `multicast` one marked `MULTICAST`) and allocations,
    which `opened` reads back as one `JoinedRing` a member, the pair shared. A step of the pair waits one
    load barrier and arrives at one release barrier where its members each did (`held_together`)."""
    stages = {int(allocated['smem'].shape[0]) for allocated in members.values()}
    if len(stages) != 1:
        raise ValueError(f"a joined pair's rings hold one depth, not {sorted(stages)}")
    clustered = [allocated['consumed'] for name, allocated in members.items() if name in multicast]
    consumed = clustered[0] if clustered else next(iter(members.values()))['consumed']
    copies = sum(allocated['full'].num_arrivals for allocated in members.values())
    key = JOINED.join(f"{name}{MULTICAST if name in multicast else ''}" for name in members)
    return key, {'smem': {name: allocated['smem'] for name, allocated in members.items()},
                 'full': plgpu.Barrier(num_arrivals=copies, num_barriers=stages.pop()), 'consumed': consumed}


def opened_joined(key: str, scoped: dict) -> dict[str, "JoinedRing"]:
    """A joined pair's rings (`joined`) by stream name, from its key and its allocations scoped."""
    names = key.split(JOINED)
    return {name.rstrip(MULTICAST): JoinedRing(scoped['smem'][name.rstrip(MULTICAST)], scoped['full'],
                                               scoped['consumed'], axes=collective_axes(scoped['consumed'])
                                               if name.endswith(MULTICAST) else None)
            for name in names}


def collective_axes(consumed) -> tuple | None:
    """The cluster axes a release barrier's arrivals reach (a `ring`'s multicast one's), None for a
    program's own: a ring's multicast (`Ring.multicast`, a joined member's, `opened_joined`)."""
    dtype = consumed.dtype
    return dtype.collective_axes if isinstance(dtype, plgpu_core.ClusterBarrierType) else None


@dataclasses.dataclass(frozen=True)
class JoinedRing(Ring):
    """A ring of a joined pair (`joined`): its own slots, the pair's barriers, multicast along `axes` alone
    (its loads a cluster's where it is a multicast member, its program's own otherwise), whatever the
    pair's release barrier."""

    axes: tuple | None = None

    @property
    def multicast(self) -> tuple | None:
        return self.axes


class WholeSlots:
    """A step's operand slots by stream name (`Slots`' interface) where the walk hands the step its blocks
    whole and refills a slot only after the step that read it (`emit_pipeline`'s on cp.async, a TPU core's
    walk awaiting its blocks): releasing one early is nothing."""

    def __init__(self, refs: dict):
        self._refs = refs

    def __getitem__(self, name: str):
        return self._refs[name]

    def release(self, name: str) -> None:
        del name

    def acquire_all(self) -> None:
        """Every slot acquired: the step's blocks are its whole."""


class ReleasedSlots(WholeSlots):
    """A one-slot walk's step's slots (`WholeSlots`') whose walk refills them for its next trip once the step
    has released every stream (`refill`, called at the last release), so the next trip's copies run under
    the rest of the step's body; a step releasing fewer has them refilled past its body. A released stream's
    slot is read no more in the step. Each release is the step's own, in the trace the slots were made in:
    one under a branch or a loop of the step's would count on every path, and a path that skipped it could
    read its stream's slot past the refill."""

    def __init__(self, refs: dict, refill: Callable[[], None]):
        super().__init__(refs)
        self._refill = refill
        self._trace = jax_core.trace_ctx.trace
        self._released: set[str] = set()

    def release(self, name: str) -> None:
        if jax_core.trace_ctx.trace is not self._trace:
            raise ValueError(f"a one-slot walk's step releases {name!r} under a branch or a loop of its own: "
                             "its slot's refill would follow paths that read it")
        if name in self._released:
            return
        self._released.add(name)
        if self._released == set(self._refs):
            self._refill()


class Beside:
    """A step's slots (`Slots`) beside its walk's once streams' (`Walk.once`), by stream name: a once
    stream's the slot every step reads, which the walk gives back, every other the step's own."""

    def __init__(self, slots: "Slots", once: dict):
        self._slots, self._once = slots, once
        self.more, self.first, self.preceded = slots.more, slots.first, slots.preceded

    def __getitem__(self, name: str):
        return self._once[name] if name in self._once else self._slots[name]

    def release(self, name: str) -> None:
        if name not in self._once:
            self._slots.release(name)

    def opened(self, name: str):
        return self._slots.opened(name)

    def previous(self, name: str):
        return self._slots.previous(name)

    def following(self, name: str):
        return self._slots.following(name)

    def done(self) -> None:
        self._slots.done()

    def held(self) -> None:
        self._slots.held()

    def acquire_all(self) -> None:
        self._slots.acquire_all()


def besides(slots: "Slots", once: dict | None):
    """A step's `slots` beside its walk's once streams' (`Beside`), as they are where none."""
    return Beside(slots, once) if once else slots


class Slots:
    """A walk step's operand slots (`Family.walk`), by stream name: each acquired when the step first reads
    it (`slots[name]`) and released at the step's end, once its MMAs are done, unless the step `release`s it
    sooner (a slot its last product has read). A stream the walk reads a step `ahead` the step reads through
    the next step's slot (`following`, where `more` steps follow in its range): its own slot was acquired by
    the step before it, or by itself where it is its range's `first` (`opened`), and it gives that slot
    back as any other.

    A slot is held from a read in the step's own trace, which every read after it is within. One read first
    in a trace inside it (a branch's, a loop body's) is acquired there and not held: its wait passes none of
    the step's reads outside it, and its slot's index is a value of that trace alone, which a read past it
    would carry out of its trace (an sm120 attention backward's branch did, and its kernel failed to lower,
    row 13106). A read after it acquires again, and a wait again for the same turn returns at once."""

    def __init__(self, rings: dict[str, Ring], turn: Turn, rotation_: int, ahead: tuple[str, ...] = (), *,
                 more=False, first=True, deferred: tuple[str, ...] = (), preceded=False):
        # The walk's turn, of a rotation of its deepest ring's slots (`rotation_`, `rotation`'s), each ring's
        # its own (`turned`): rings of depths the deepest divides, as a walk keeps one stream's deeper.
        self._rings, self._turn, self._rotation = rings, turn, rotation_
        # The streams whose product a step issues at the next one's start (`previous`): their slot of the
        # step before, read here and given back here where a step of the walk precedes this one
        # (`preceded`), the step's own given back by the next.
        self._deferred, self.preceded = deferred, preceded
        self._held: dict[str, Ref] = {}
        self._released: set[str] = set()
        # Each stream's barrier pair's streams (`held_together`): one wait and one release a step for them.
        self._together = {name: tuple(group) for group in held_together(rings) for name in group}
        self._ahead, self.more, self.first = ahead, more, first
        self._trace = jax_core.find_top_trace(())

    def turned(self, name: str, steps: int = 0) -> Turn:
        """Stream `name`'s ring's turn at the step `steps` after this one (before it where negative)."""
        turn, rotation_ = self._turn, self._rotation
        if steps:
            turn = turn.ahead(steps, rotation_) if steps > 0 else turn.back(-steps, rotation_)
        return turn.within(rotation_, self._rings[name].stages)

    def __getitem__(self, name: str):
        if name in self._ahead:
            raise ValueError(f"{name}'s slot is read a step ahead: the step before read it (`following`), or "
                             "the range's first step reads its own (`opened`)")
        if name in self._held:
            return self._held[name]
        ring = self._rings[name]
        awaited = any(other in self._held for other in self._together[name])
        turn = self.turned(name)
        slot = ring.slot(turn) if awaited else ring.acquire(turn)
        if jax_core.find_top_trace(()) is self._trace:
            self._held[name] = slot
        return slot

    def previous(self, name: str):
        """Stream `name`'s slot of the step before this one, where the walk defers that step's product of it
        to this one's start (`Family.walk`'s `deferred`, FlashAttention 3's PV under the next step's
        softmax): still held, its load awaited by that step; given back by this step's `done`, which awaits
        the step's own load, so a step's product of the step before waits for no load. At the walk's first
        step (not `preceded`), the step's own slot, its load awaited here: a product of it from the caller's
        initial weights (zeros) adds nothing, and issues under no guard, which ptxas would serialize every
        wgmma of the kernel for (C7514)."""
        if name not in self._deferred:
            raise ValueError(f"{name} is not a stream the walk defers its products of")
        if self.preceded is True:
            # A drain's: its own turn past the walk's last step, which no load fills.
            return self._rings[name].slot(self.turned(name, -1))
        if self.preceded is False:
            return self[name]

        # The walk's first step alone awaits its own load here, which it reads; a later step awaits its own
        # in `done`, past its products, so no step waits for a load between them.
        def first() -> None:
            self[name]

        pl.when(jnp.logical_not(self.preceded))(first)
        before = self.turned(name, -1).slot
        return self._rings[name].smem.at[opaque(jnp.where(self.preceded, before, self.turned(name).slot))]

    def opened(self, name: str):
        """Stream `name`'s own slot where the walk reads it ahead and no step before this one did: the range's
        first step's (`first`), within its branch."""
        return self._rings[name].acquire(self.turned(name))

    def own(self, name: str):
        """Stream `name`'s own slot where the walk reads it ahead, past its range's first step: the step
        before waited for it (`following`), so it is read with no wait of its own."""
        if name not in self._ahead:
            raise ValueError(f"{name}'s own slot is read as `slots[{name!r}]`: the walk reads it at its step")
        return self._rings[name].slot(self.turned(name))

    def following(self, name: str):
        """Stream `name`'s slot at the next step, which this one reads ahead of it where `more` steps follow:
        acquired here, given back by the next step."""
        return self._rings[name].acquire(self.turned(name, 1))

    def release(self, name: str) -> None:
        """Stream `name`'s slot given back now, its reads done (acquired first if the step read none, or by
        the step before where the walk reads it ahead)."""
        if name not in self._ahead:
            self[name]
        self._released.add(name)
        # A joined pair's slots given back once, by its last stream's release.
        if all(other in self._released for other in self._together[name]):
            self._rings[name].release(self.turned(name))

    def done(self) -> None:
        """Every slot the step has not given back given back, each acquired: each consumer waits on every load
        (a wait takes its barrier's next phase), so a slot it never read is still acquired before it is
        released. A deferred stream's slot of the step before is given back instead of its own, which the
        step's product issued at the next step reads (`previous`): the walk's first step gives none back,
        and its last's is given back after the walk (`RingFamily._walked`)."""
        for name in self._rings:
            if name in self._deferred:
                self[name]
                before = self.turned(name, -1)
                pl.when(self.preceded)(lambda name=name, before=before: self._rings[name].release(before))
                self._released.add(name)
            elif name not in self._released:
                self.release(name)

    def held(self) -> None:
        """Every slot the step has not read acquired, none given back but those of the streams it reads ahead:
        a step whose products stay running past it (`Family.walk`'s `in_flight`) gives its slots back a step
        later (`released`), but an ahead stream's own slot, whose product the step has read (`Issuer.taken`),
        now, its next one the next step's."""
        if self._released - set(self._ahead):
            raise ValueError("a step whose products run past it gives back early no slot but one it reads "
                             "ahead")
        for name in self._ahead:
            if any(other not in self._ahead for other in self._together[name]):
                raise ValueError(f"{name}, read ahead, shares its barriers with a stream whose products run "
                                 "past the step")
            if name not in self._released:
                self.release(name)
        self.acquire_all()

    def acquire_all(self) -> None:
        """Every slot the step has not read acquired in the step's own trace, so its reads inside a loop's
        body (a rolled `lax.fori_loop`) or a branch take the step's slot: a read first made there acquires
        within it, a wait each trip of the loop. A stream read ahead is not its own to acquire."""
        for name in self._rings:
            if name not in self._ahead:
                self[name]


def released(rings: dict[str, Ring], turn: Turn, rotation_: int, given: tuple[str, ...] = ()) -> None:
    """Every ring's slot of `turn` (a walk's, of `rotation_` steps: `rotation`) given back, once a barrier
    pair (`held_together`): a step's slots its walk held past it (`Slots.held`), but the streams' `given`
    back by the step itself (those it read ahead)."""
    for group in held_together(rings):
        if not any(name in given for name in group):
            _lead(group).release(turn.within(rotation_, _lead(group).stages))


def rotation(rings: dict[str, Ring]) -> int:
    """The steps a walk of `rings` turns over (`Turn`): its deepest ring's slots, which every ring's depth
    divides, so a ring's slot at a step of a rotation is the same each rotation (`Turn.within`); one where
    it holds none (a walk of once streams alone)."""
    depths = {ring.stages for ring in rings.values()}
    deepest = max(depths, default=1)
    if any(deepest % depth for depth in depths):
        raise ValueError(f"a walk's rings hold depths its deepest divides, not {sorted(depths)}")
    return deepest


def one_depth(stages: int, depths: Mapping[str, int] | None) -> int:
    """`stages`, a family's one depth for every stream (`Family.streams`' `depths`, which a walk of one
    rotation for all its streams refuses: cp.async's, tcgen05's, a TPU's)."""
    if depths and set(depths.values()) - {stages}:
        raise NotImplementedError(f"its walk holds every stream {stages} deep, not {dict(depths)}")
    return stages


class Loop(NamedTuple):
    """A loop a walk runs in turn (`Family.accumulated`): `step(index, carry, accumulators)` from `lo` to
    `hi`, then, where given, `finish(carry, accumulators) -> (carry, accumulators)` (a deferred walk's
    drain) and `then()` inside the walk's scope (a segment's products done and slots given back,
    `ring_family.RingFamily.walk`)."""

    step: Callable
    lo: Any
    hi: Any
    then: Callable[[], None] | None = None
    finish: Callable | None = None


def looped[C](segments, start: C, accumulators: tuple) -> C:
    """A walk's `segments` (`Loop`s) in turn over `accumulators` its issuer holds out of the loops' carries
    (wgmma's scoped refs, tcgen05's tensor memory), each loop carrying `start` alone, then its `then()`
    (`Issuer.accumulated`). Returns the carry."""
    carry = start
    for loop in segments:
        def stepped(index, carry, step=loop.step):
            return step(index, carry, accumulators)[0]

        carry = lax.fori_loop(loop.lo, loop.hi, stepped, carry)
        if loop.finish is not None:
            carry = loop.finish(carry, accumulators)[0]  # its accumulators refs, issued into in place
        if loop.then is not None:
            loop.then()
    return carry


def stepping(turned: Callable, lo, hi, first, stages: int, *, unrolled: bool) -> tuple[Loop, ...]:
    """Steps `lo` to `hi` of a ring of `stages` slots (its counters from `first`) as the loops a walk runs in
    turn (`Loop`); `turned(index, turn, *state, before=0) -> state` takes each step at
    its `Turn`, `before` the steps of its trip's, in its range, known to precede it. A loop of a step a trip,
    its slot traced (`Turn.of`); or, `unrolled`, of a rotation of the ring a trip, its `stages` steps each at
    its slot, a constant, and the trip's one parity, so no step of it forms a slot's address by arithmetic
    or tests a barrier's phase (an H100's 128 x 256 GEMM mainloop took 15.5 instructions an HGMMA with a slot
    formed each step, against CUTLASS's 13.5 and this form's 10.4, K40's SASS), the fewer than `stages`
    steps before the range's whole rotations and after them one a trip. No step of a rotation is skipped by a
    guard (`taken`): a cond between a warpgroup's products is one ptxas serializes them for (note C7514: a
    wait after each HGMMA, 16 for 16, where the unguarded walk waits once a step, a dense 128 x 256 GEMM's
    mainloop, whose 10.7 instructions an HGMMA were so a serialized loop's).

    Unrolled only where a step is small beside its waits (a GEMM's: its products), as the copies multiply a
    step's code: an attention or recurrence step's `stages` of them spilled 20 to 210 bytes with every slot
    opaque (`opaque`), and 60 to 540 without, where a step a trip spilled none (K40-RING2)."""
    def single(index, *state):
        return turned(index, Turn.of(index - first, stages), *state)

    if not unrolled:
        return (Loop(single, lo, hi),)

    def whole(rotation, *state):
        for slot in range(stages):
            counter = rotation * stages + slot
            state = turned(counter + first, Turn(counter, slot, rotation), *state, before=slot)
        return state

    # The first rotation's start at or after `lo` and the last's end at or before `hi`, the first not past
    # `hi` and the last not before the first (a range inside one rotation takes its steps one at a time).
    begin = jnp.minimum(lo + (first - lo) % stages, hi)
    end = jnp.maximum(hi - (hi - first) % stages, begin)
    return (Loop(single, lo, begin), Loop(whole, (begin - first) // stages, (end - first) // stages),
            Loop(single, end, hi))


def taken(active, step: Callable, *state):
    """`step(*state)` where `active`, `state` as it is otherwise (`lax.cond`): its arrays carried through the
    branch, its refs (a warpgroup accumulator's) read where they are; `step` returns `state`'s structure,
    its refs the same."""
    leaves, tree = jax.tree.flatten(state)
    refs = [isinstance(leaf, state_types.TransformedRef)
            or isinstance(jax.typeof(leaf), state_types.AbstractRef) for leaf in leaves]

    def rebuilt(values):
        values = iter(values)
        return jax.tree.unflatten(tree, [leaf if ref else next(values)
                                         for leaf, ref in zip(leaves, refs, strict=True)])

    def stepped(*values):
        stepped = jax.tree.leaves(step(*rebuilt(values)))
        return [leaf for leaf, ref in zip(stepped, refs, strict=True) if not ref]

    carried = [leaf for leaf, ref in zip(leaves, refs, strict=True) if not ref]
    return rebuilt(lax.cond(active, stepped, lambda *values: list(values), *carried))
