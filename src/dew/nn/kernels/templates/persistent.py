"""A persistent kernel's tile loop (`mosaic.Family.persist`'s): its tiles spread over the launch's programs,
each tile's schedule (`Scheduled`), the step its streams are at and the accumulator turn each tile takes
counted across them (`tiled`), a consumer role's tiles issued and finished in turn (`consumed`), a tile's
walk (`PersistentWalk`: its steps or segments, its once streams' slots), a tile's walk of no steps
(`unwalked`), and tiles claimed as the launch runs rather than spread ahead (`claimed`)."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels.templates import rings

if TYPE_CHECKING:
    from dew.nn.kernels.templates.mosaic import Family, Turns


class Scheduled(NamedTuple):
    """A persistent tile as its launch schedules it (`Family.persist`'s `schedule(index)`): whether it streams
    anything (`active`; a traced boolean as `tiled` hands it on), its step count, each stream's view
    (`viewed`: a ref and the block indices of the tile's step `j`, counted from 0), what its consumers are
    given (`tile`), and the views of the blocks every step of it reads alike (`once`, `mosaic.Walk.once`'s:
    loaded once a tile, one deep, the tile's own)."""

    active: Any
    steps: Any
    views: dict
    tile: Any
    once: Mapping = MappingProxyType({})


tile_index = derivatives.marked(derivative_kinds.TileVisit(), lambda counter: counter)
"""A persistent kernel's tile visit through its mark (`derivative_kinds.TileVisit`), the identity inlined as
it lowers: the one marker its roles' tile loops take (`tiled`), which a count of its work reads as one
tile."""


class PersistentWalk:
    """A consumer's walk of one persistent tile (`Family.persist`'s `issue` takes it): `walk(step, start,
    shapes, *, initial=None)`, `step` the tile's one step function over its steps or its segments, each
    `(step, lo, hi)` counted from the tile's first step (`mosaic.Walk.stepped`'s), its carry and accumulators
    as the family's walk returns them. A tile with once streams (`Scheduled.once`) holds their slots one
    deep across its walk: `once()` acquires them (`mosaic.Walk.stepped`'s, after its prologue's loads start),
    the walk acquiring any not yet acquired before its first step and giving them back after its last. A
    tile some roles walk apart (`whole` false: tcgen05's products and their read, two roles') walks no plan's
    prologue or read (`mosaic.Walk.persisted`)."""

    def __init__(self, walked: Callable, *, acquire: Callable[[], dict] | None = None,
                 release: Callable[[], None] | None = None, whole: bool = True):
        self._walked, self._acquire, self._release, self.whole = walked, acquire, release, whole
        self._held: dict | None = None

    def once(self) -> dict:
        """The tile's once streams' slots, acquired once (none where it has none)."""
        if self._held is None:
            self._held = {} if self._acquire is None else self._acquire()
        return self._held

    def __call__(self, step, start, shapes, *, initial=None, **given):
        self.once()
        walked = self._walked(step, start, shapes, initial=initial, **given)
        if self._release is not None:
            self._release()
        return walked


def segmented(step, steps, walked=None) -> tuple:
    """A tile walk's `step` as segments counted from its first step (`PersistentWalk`'s): its own where they
    are segments, else its one step function over `walked` (the steps its walk runs, `steps` where None).
    Its segments take the tile's `steps` in order, each once, as its streams load them (`rings.loads`: a step
    no segment takes leaves its load unreleased, and the next one's waits for it forever): checked where
    their bounds are known, each segment's where its own are (none ending before it starts:
    `[0, 2), [2, 1), [1, 2)` repeats step 1 even though adjacent bounds match)."""
    if not isinstance(step, tuple):
        return ((step, 0, steps if walked is None else walked),)
    bounds = [bound for _, lo, hi in step for bound in (lo, hi)]
    known = all(isinstance(bound, int) for bound in [*bounds, steps])
    backwards = any(isinstance(lo, int) and isinstance(hi, int) and hi < lo for _, lo, hi in step)
    # Its bounds compared only where all are known: a traced bound (a two-consumer cut at `wg`) has no truth.
    ordered = not known or (bounds[0] == 0 and bounds[-1] == steps
                            and all(hi == lo for hi, lo in zip(bounds[1::2], bounds[2::2], strict=False)))
    if backwards or not ordered:
        raise ValueError(f"a tile's segments take its {steps} steps in order, each once, not {bounds}")
    return step


def at_counter(segments: tuple, counter) -> tuple:
    """A tile's `segments` (`segmented`) at the step its streams are at (`counter`), each step given its
    index counted from the tile's first."""
    def local(step):
        return lambda at, *args, **kwargs: step(at - counter, *args, **kwargs)

    return tuple((local(step), counter + lo, counter + hi) for step, lo, hi in segments)


def unwalked(family: Family) -> PersistentWalk:
    """A walk of no steps (`Family.persist`'s, where a tile streams nothing): its carry and accumulators as
    they start, no step's fragments to prefetch (`Transport.prefetches_fragments`' `prefetch`), products to
    issue or defer or streams to read ahead (`Family.walk`'s), no slots of once streams taken."""
    def walk(step, start, shapes, *, initial=None, **given):
        del step, given
        return start, family.started(shapes, initial)

    return PersistentWalk(walk)


def heaviest_first(schedule: Callable, tiles: tuple[int, ...], axis: int) -> Callable:
    """`schedule` (a persistent kernel's, `Family.persist`'s) visiting the grid `tiles` as though `axis` were
    its outermost axis, last index first: where a tile's work grows along that axis (a causal attention's
    query blocks, each reading the keys before it), the tiles `tiled` hands each program in turn come
    heaviest first, the longest-processing-time order that leaves the shortest tiles to the last wave's
    tail. Every program of a cluster maps an index alike, so their tiles stay one."""
    others = tiles[:axis] + tiles[axis + 1:]
    rest = math.prod(others)

    def ordered(index):
        placed = zip(tiles, index, strict=True)
        flat = functools.reduce(lambda total, place: total * place[0] + place[1], placed, 0)
        inner, unfolded = flat % rest, []
        for size in reversed(others):
            unfolded.append(inner % size)
            inner = inner // size
        unfolded.reverse()
        unfolded.insert(axis, tiles[axis] - 1 - flat // rest)
        return schedule(tuple(unfolded))

    return ordered


def claims(warpgroups: int) -> dict:
    """`claimed`'s allocations for `pl.run_scoped`, `warpgroups` the program's (each asks and reads every
    claim): two answers of the cluster launch control (16 bytes each), the barrier each completes (the asking
    warpgroups' arrivals, the first's with the answer's bytes) and the one its readers give it back at."""
    return {'answers': plgpu.SMEM((2, 4), jnp.int32),
            'answered': plgpu.Barrier(num_arrivals=warpgroups, num_barriers=2),
            'read': plgpu.Barrier(num_arrivals=warpgroups, num_barriers=2)}


def claimed(visit: Callable, grid_names: tuple, scratch: dict, *, collective_axes: tuple) -> None:
    """A program's tiles claimed as it runs (a B200's cluster launch control): its own grid index, then each
    index of a pending program it cancels (`plgpu.try_cluster_cancel`), asked while it visits the tile before
    (`visit(index)`), until none is pending: a grid launched whole, each multiprocessor taking the next
    pending tile as it frees, so tiles of unequal work balance with no order fixed ahead (`heaviest_first`'s).
    Every warpgroup of a program asks together (`collective_axes`: the warpgroup axis and the cluster's, so
    one request is issued) and reads the same answer, which it gives back once read (`claims`' `read`), so
    the request two claims on finds its buffer free."""
    answers, answered, read = scratch['answers'], scratch['answered'], scratch['read']

    def claim(carry):
        index, counter, _ = carry
        turn = rings.Turn.of(counter, 2)
        pl.when(counter >= 2)(lambda: plgpu.barrier_wait(read.at[turn.slot], phase=turn.rotation - 1))
        plgpu.try_cluster_cancel(answers.at[turn.slot], answered.at[turn.slot],
                                 collective_axes=collective_axes)
        visit(index)
        plgpu.barrier_wait(answered.at[turn.slot], phase=turn.rotation)
        index, pending = plgpu.query_cluster_cancel(answers.at[turn.slot], grid_names=grid_names)
        plgpu.barrier_arrive(read.at[turn.slot])
        return tuple(index), counter + 1, pending

    first = tuple(jax.lax.axis_index(name) for name in grid_names)
    jax.lax.while_loop(lambda carry: carry[2], claim, (first, jnp.int32(0), jnp.ones((), jnp.bool_)))


def tiled(tiles: tuple[int, ...], schedule: Callable, visit: Callable, *, axis: str,
          turns: Callable | None = None) -> tuple[jax.Array, ...]:
    """A persistent kernel's tiles (`Family.persist`'s): the grid `tiles` spread over the launch's programs
    along `axis`, each tile's `schedule(index)` (`Scheduled`) visited as `visit(counter, scheduled, done)` at
    the step its streams are at across the tiles (`counter`: the steps of the active tiles before it) and its
    turn round accumulators (`done`: the turns the active tiles before it took, one a tile, which its once
    streams' slots are at too, or `turns(steps)` where given: an exactly summed tile's windows). Returns both
    past the last tile. A schedule's `active` reaches `visit` a traced boolean however the schedule states it
    (a Python `True` of a tile always active): `~active` its negation, where Python's `~True`, -2, is a true
    predicate, and a visit's inactive branch ran beside its active one (base review of 571a5ee10, F1)."""
    @plgpu.nd_loop(tiles, collective_axes=axis, init_carry=(jnp.int32(0), jnp.int32(0)))
    def ended(loop: plgpu.NDLoopInfo, carry):  # nd_loop passes its carry by this name
        counter, done = carry
        counter = tile_index(counter)
        scheduled = Scheduled(*schedule(loop.index))
        scheduled = scheduled._replace(active=jnp.asarray(scheduled.active, jnp.bool_))
        visit(counter, scheduled, done)
        taken = 1 if turns is None else turns(scheduled.steps)
        active = scheduled.active
        return counter + jnp.where(active, scheduled.steps, 0), done + jnp.where(active, taken, 0)

    return ended


def consumed(family: Family, tiles: tuple[int, ...], schedule: Callable, issue: Callable, finish: Callable,
             store: Callable, index, walking: Callable, *, axis: str,
             turns: Turns | None = None) -> tuple[jax.Array, ...]:
    """Consumer role `index`'s tiles of a persistent kernel (`tiled`'s), issued and finished in turn
    (`Family.persist`'s `issue` and `finish`): each tile's accumulators `issue(index, tile, walk,
    active=...)`, `walk` its steps' (`walking(counter, scheduled, done)`, a `PersistentWalk` built where the
    tile is visited) where it streams any, a walk of none (`unwalked`) where not, then `finish(index, tile,
    accs, store, active=...)`. Returns the counter and the turn past the last tile (`tiled`'s).

    With `turns` (`mosaic.Turns`, consumer `index`'s: ping-pong, `persist`'s `pingpong`), each tile is its
    owner's alone, the active tiles' turn counted (`done`) alternating between the two consumers, so each
    walks its own tiles at the shared counter and passes over its partner's. Its products take the tensor
    cores in turn: an owner takes its turn, issues the tile, gives its partner the next, and finishes the
    tile while its partner issues the next (FlashAttention-3's alternation; consumer 1 gives once before its
    first tile, so consumer 0 goes first). No arrival overruns a phase: a consumer's next arrival at a
    barrier comes after its own take at its other barrier, which needs its partner's arrival there, which
    comes only after the partner's take at this barrier completed the phase before. An inactive tile takes no
    turn. Past the last tile, the consumer the next tile would be its takes once more, completing the phase
    its partner's last give opened (consumer 1's first, where no tile ran), so no barrier ends with an
    arrival pending or a phase its waiter has not seen."""
    if turns is not None:
        turns.start()

    def visit(counter, scheduled: Scheduled, done):
        active, tile = scheduled.active, scheduled.tile
        walk = walking(counter, scheduled, done)

        def run(walk, *, active: bool):
            finish(index, tile, issue(index, tile, walk, active=active), store, active=active)

        if turns is None:
            pl.when(active)(lambda: run(walk, active=True))
            pl.when(~active)(lambda: run(unwalked(family), active=False))
            return
        mine, paired = done % 2 == index, turns

        def owned():
            paired.take()
            accumulators = issue(index, tile, walk, active=True)
            paired.give()
            finish(index, tile, accumulators, store, active=True)

        pl.when(active & mine)(owned)
        pl.when(~active & mine)(lambda: run(unwalked(family), active=False))

    counter, done = tiled(tiles, schedule, visit, axis=axis)
    if turns is not None:
        turns.end(done % 2)
    return counter, done
