"""A persistent launch's walk over its output tiles: the planar snake that orders them (`planar_snake`);
its tail, the output tiles past its whole waves, their steps balanced over the programs (`balanced`,
`Tail`), each tile fixed up from the partials its programs leave by the last of them to arrive
(`mosaic.Family.fixes_up`, `mosaic.Family.fixed_up`); and the order an interpreter, with no semaphores,
walks them in (`ordered`)."""

import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax.experimental import pallas as pl

from dew.nn.kernels.templates import cost


@dataclasses.dataclass(frozen=True)
class Tail:
    """A dense kernel gradient's output tiles beyond its whole waves, balanced over the programs
    (`balanced`): the whole waves each program walks first, a tile a wave, as the snake orders them; then
    the remaining tiles' steps, `iterations` of them, shared out as `partitions` contiguous ranges, each
    program whose range crosses into a tile leaving its partial, the last of them to arrive adding them
    (CUTLASS's data-parallel and stream-K hybrid). Geometry alone, which a launch's lowering is keyed by; its
    price is its `Quote`'s."""
    waves: int
    iterations: int
    partitions: int
    steps: int

    def bounds(self) -> np.ndarray:
        """Each program's first step of the tail's iterations and the end, `partitions + 1` of them: its
        contiguous ranges, as `segment` walks them, on the host."""
        return np.arange(self.partitions + 1) * self.iterations // self.partitions

    def partials(self) -> int:
        """The partials past each tile's first that the tail's programs leave (`mosaic.Family.fixed_up`): a
        range's end inside a tile, not at its edge, leaves one more for the tile's last program to add, so
        they are its interior bounds off a tile's edge (row 12075; the bounds `_rounds` reads)."""
        return int(np.count_nonzero(self.bounds()[1:-1] % self.steps))

    @property
    def tiles(self) -> int:
        """The tail's tiles (its iterations, a tile's steps each), each a slot of its first program's partial
        (`slots`, `mosaic.Family.fixed_up`'s `firsts`)."""
        return -(-self.iterations // self.steps)

    @property
    def segments(self) -> int:
        """The tiles (whole or in part) a program walks at most: its waves' and its range's."""
        return self.waves + -(-self.iterations // self.partitions // self.steps) + 1

    def segment(self, index, programs: int, tiles: int) -> tuple:
        """A program's `index`-th segment (`(segment, program)`): its tile's place in the snake, the first
        of the tile's steps it walks and how many, and the programs that walk a part of the tile, the first
        (which walks its first step) and the exclusive end, its tail tile's slot (`mosaic.Family.fixed_up`'s
        `firsts`) and the slots it clears (`cleared`); a segment past the program's range walks none, at a
        tile its descriptors can take."""
        segment, program = index
        whole = segment < self.waves
        lo, hi = self.range(program)
        tail_tile = lo // self.steps + jnp.maximum(segment - self.waves, 0)
        start = jnp.where(whole, 0, jnp.maximum(lo, tail_tile * self.steps) - tail_tile * self.steps)
        end = jnp.where(whole, self.steps,
                        jnp.minimum(hi, (tail_tile + 1) * self.steps) - tail_tile * self.steps)
        first, gathered = self.walkers(tail_tile)
        first = jnp.where(whole, program, first)
        gathered = jnp.where(whole, program + 1, jnp.minimum(gathered, self.partitions))
        tile = jnp.where(whole, segment * programs + program, self.waves * programs + tail_tile)
        # The tail tile's slot of its first program's partial (`mosaic.Family.fixed_up`'s `firsts`): a slot a
        # tile, which a segment past the tail's tiles (walking none) reads as its last.
        slot = jnp.minimum(jnp.where(whole, 0, tail_tile), self.tiles - 1)
        # The workspace's slots no partial fills, which this segment zeroes (so the launch declares the
        # workspace an output it writes whole): the program's own at its first tail segment, where
        # its range leaves none there (`leaves`), and the slot of a tail tile one program walks whole.
        # Each `not` stated as its complement: a warp's lowering (tcgen05's load and product warps walk the
        # segments too) takes no `not`, nor a negation.
        cleared = ((segment == self.waves) & self.leaves_none(program),
                   (segment >= self.waves) & (end > start) & (gathered - first == 1))
        # A whole wave's tile is its program's alone, whatever the tail's partitions: a program past them
        # (idle in the tail, `_partitions`' split) still stores its whole waves' tiles.
        return (jnp.minimum(tile, tiles - 1), start, jnp.maximum(end - start, 0),
                (first, gathered, slot, cleared))

    def range(self, program) -> tuple:
        """`program`'s contiguous range of the tail's iterations, its first step and the end (`bounds`'):
        empty past the partitions."""
        return (jnp.minimum(program, self.partitions) * self.iterations // self.partitions,
                jnp.minimum(program + 1, self.partitions) * self.iterations // self.partitions)

    def walkers(self, tail_tile) -> tuple:
        """The programs whose ranges reach into tail tile `tail_tile`: those whose first step
        `p * iterations // partitions` lies before its end, the first the last of them whose first step is at
        or before its start, and the exclusive end."""
        # Ceilings of nonnegative quotients without a negation (`segment`'s warps').
        return (((tail_tile * self.steps + 1) * self.partitions + self.iterations - 1) // self.iterations - 1,
                ((tail_tile + 1) * self.steps * self.partitions + self.iterations - 1) // self.iterations)

    def leaves(self, program):
        """Whether `program` leaves its partial in its own slot (`slots`' first, `mosaic.Family.fixed_up`'s
        `partials`): where its range starts inside a tile, past the step the tile's first program walks
        first; a range starting at a tile's edge leaves its partial in the tile's slot (`firsts`) or none."""
        lo, hi = self.range(program)
        return (lo < hi) & (lo % self.steps != 0)

    def leaves_none(self, program):
        """Whether `program` leaves no partial in its own slot (`leaves`' complement, no `not`)."""
        lo, hi = self.range(program)
        return (lo >= hi) | (lo % self.steps == 0)


@dataclasses.dataclass(frozen=True)
class Traffic:
    """What a product's output tiles read a step and how fast the device serves it, which a tail's pricing
    reads (`balanced`): the tiles' grid as the walk orders them (`planar_snake`'s `shape`, its columns the
    minor dimension, `band` tiles wide), a step's operand block of a tile row (`row_bytes`, the left
    operand's) and of a tile column (`column_bytes`, the right's), one MMA step on a multiprocessor alone
    (`step_seconds`), the multiprocessors the programs share (`multiprocessors`: programs beyond them take
    their steps in turn), the device memory's rate (`bandwidth`) and the L2's bytes (`l2_bytes`), within
    whose rounds a block read again is a hit; none where unknown."""
    grid: tuple[int, int]
    band: int
    row_bytes: int
    column_bytes: int
    step_seconds: float
    multiprocessors: int
    bandwidth: float
    l2_bytes: int | None

    def issued(self, programs: int) -> float:
        """The seconds `programs` programs' one MMA step each takes, sharing the multiprocessors."""
        return self.step_seconds * cost.spread(programs, self.multiprocessors)


class Quote(NamedTuple):
    """A balanced tail (`Tail`, its geometry, the launch's) beside the seconds its pricing found balancing its
    tiles saves against walking them (`balanced`; none where a receipt, not its price, chose it), which the
    launch's priced walk deducts (`pricing.SplitWalk.saved`) and no lowering reads."""

    tail: Tail
    saved: float = 0.0


@functools.lru_cache(maxsize=4096)
def balanced(tiles: int, steps: int, programs: int, traffic: Traffic, *, handoff_steps: float,
             scoped: bool, partial_bytes: int) -> Quote | None:
    """A dense product's tail (`Quote`) where balancing its last wave is faster than walking it, each priced
    from the tiles' traffic (`Traffic`); None elsewhere, and where the whole product is one wave. Walked,
    the last wave's `tiles` mod `programs` tiles take their `steps` together, each step reading its rows'
    and columns' blocks once (`_walked`). Balanced, the programs share those steps in contiguous ranges, a
    round of them reading each program's blocks, a block read again within the rounds the L2 holds read
    from it (`_rounds`): programs on tiles of a row or column at nearby steps share their reads, as the
    ranges' alignment with the tiles leaves them (row 3798); each tile's partials reach the program adding
    them through a hand-off (`handoff_steps`, the part's in its steps, row 3613), and those past a tile's
    first are written and read back through device memory (`partial_bytes` each, `Tail.partials`); and a
    family whose walk is scoped to its block (`scoped`: mma.sync's, `mosaic.Family.walks_scoped`),
    launched persistent where its tail balances, its whole waves' blocks drifting out of the L2 (`_drift`,
    rows 5363, 11945). Each round takes its MMA step, or its missed bytes at the memory's rate where
    longer.

    Its programs share the steps as every program a range (stream-K's), or as a whole number of ranges a
    tile (`_partitions`: each tile's depth split alike, CUTLASS's split-K tail), whichever prices least:
    split alike, the programs on a tile row's or column's tiles walk the same steps together, so each reads
    the blocks the others read."""
    waves, tail = divmod(tiles, programs)
    if waves == 0 or tail == 0 or steps == 0:
        return None
    iterations = tail * steps
    distinct = tuple(count for _, _, count in _lines(waves * programs, tiles, traffic.grid, traffic.band))
    drift = _drift(waves, steps, programs, traffic) if scoped else 0.0

    def shared(candidate: Tail) -> float:
        return (_rounds(candidate, tiles, programs, traffic) + handoff_steps * traffic.step_seconds
                + 2 * candidate.partials() * partial_bytes / traffic.bandwidth + drift)

    # The cheapest, the first of equal prices (stream-K's), each priced once.
    price, _, partitions = min((shared(Tail(waves, iterations, partitions, steps)), at, partitions)
                               for at, partitions in enumerate(_partitions(tail, steps, programs)))
    walked = _walked(steps, tail, distinct, traffic)
    return Quote(Tail(waves, iterations, partitions, steps), walked - price) if price < walked else None


def _partitions(tail: int, steps: int, programs: int) -> tuple[int, ...]:
    """The ranges a balanced tail of `tail` tiles of `steps` steps may share among `programs`: one a
    program (stream-K's), and each tile's depth split into `split` alike, from two to as many as the
    programs hold (`tail * split`), each part a step at least; a split of one is the tail walked."""
    return tuple(dict.fromkeys((min(programs, tail * steps),
                                *(tail * split for split in range(2, min(programs // tail, steps) + 1)))))


@functools.lru_cache(maxsize=4096)
def _drift(waves: int, steps: int, programs: int, traffic: Traffic) -> float:
    """The seconds a scoped family's whole waves take more launched persistent than as blocks: each wave
    past the first its `programs` walking `steps` with every block its own (the L2 holding fewer rounds
    than its steps: their shared blocks drifted out) where walked as blocks they share them (`_walked`),
    every wave read at once and their excesses added in wave order."""
    asked = programs * (traffic.row_bytes + traffic.column_bytes)
    window = 0 if traffic.l2_bytes is None else traffic.l2_bytes // asked
    if waves <= 1 or steps <= window:
        return 0.0
    drifted = steps * max(traffic.issued(programs), asked / traffic.bandwidth)
    rows, columns = (lines.reshape(waves - 1, programs) for lines in snaked(
        np.arange(programs, waves * programs), traffic.grid, 1, traffic.band))
    read = _distinct(rows) * traffic.row_bytes + _distinct(columns) * traffic.column_bytes
    walked = steps * np.maximum(traffic.issued(programs), read / traffic.bandwidth)
    return sum(np.maximum(0.0, drifted - walked).tolist())


def _distinct(lines: np.ndarray) -> np.ndarray:
    """Each row of `lines`' count of distinct values."""
    ordered = np.sort(lines, axis=1)
    return 1 + np.count_nonzero(ordered[:, 1:] != ordered[:, :-1], axis=1)


def snaked(index: np.ndarray, shape: tuple[int, int], minor_dim: int,
           width: int) -> tuple[np.ndarray, np.ndarray]:
    """`planar_snake`'s walk on the host, in NumPy: the same tiles in the same order, which a plan prices
    (`balanced`) with no program compiled for each walk's length (an sm90 row's derivation ran 102 XLA
    compiles, 2.9 of its 8 seconds, walking its tails through JAX)."""
    major_size, minor_size = shape[1 - minor_dim], shape[minor_dim]
    full_bands, last_width = divmod(minor_size, width)
    band, within = np.divmod(index, width * major_size)
    major, minor_within = np.divmod(within, np.where(band < full_bands, width, max(last_width, 1)))
    major = np.where(band % 2 == 0, major, major_size - 1 - major)
    minor = band * width + minor_within
    return (minor, major) if minor_dim == 0 else (major, minor)


def _walked(steps: int, tiles: int, distinct: tuple[int, int], traffic: Traffic) -> float:
    """The seconds the tail's `tiles` take walked together: each of their `steps` reading every distinct
    row's and column's block once (`distinct`, their counts, `_lines`), its MMA step or those bytes,
    whichever longer."""
    read = distinct[0] * traffic.row_bytes + distinct[1] * traffic.column_bytes
    return steps * max(traffic.issued(tiles), read / traffic.bandwidth)


@functools.lru_cache(maxsize=4096)
def _lines(first: int, last: int, grid: tuple[int, int], band: int) -> tuple:
    """A tail's geometry, which its every partition and its walk share (`_partitions`, `_walked`), built once
    (row 15495) from what it depends on alone, the snake's tiles `first` to `last` on `grid` at `band`
    (`snaked`): for each of its lines' axes (a tile row's, a tile column's) its tiles in line order, each
    one's line's rank in that order (a column, to sort each step's turns by, `_rounds`) and its distinct
    lines' count. Read only: its arrays are each caller's alike."""
    ordered = []
    for lines in snaked(np.arange(first, last), grid, 1, band):
        distinct, line = np.unique(lines, return_inverse=True)
        order = np.argsort(line, kind="stable")
        ordered.append((order, line[order][:, None], len(distinct)))
    return tuple(ordered)


@functools.lru_cache(maxsize=4096)
def _rounds(tail: Tail, tiles: int, programs: int, traffic: Traffic) -> float:
    """The seconds a balanced tail's rounds take: in each, every program walks the next step of its range
    (tile `iteration // steps`, step `iteration % steps`), reading its tile's row and column blocks at that
    step; a block missed where no program read it within the rounds the L2 holds (a round asks at most
    every program's two blocks), each round its MMA step or its missed bytes, whichever longer. A block is a
    line's (a tile row's or column's) at a step, so its reads are those of the line's tiles at that step:
    each line's tiles' turns, a column a step, sorted down the tiles, are every block's reads in order (a
    lexsort of every iteration by block and turn took an A100's 8192 x 25600 -> 5120 input gradient's
    derivation 8.2 of its 9.7 seconds, row 15136); every line's blocks are sorted at once, by line and then
    by turn down each step's column. The tail is the last `tiles` mod `programs` of `tiles` in the snake. A
    derivation prices a tail again for many of its candidates, so each is priced once (`lru_cache`, as
    `balanced` and `_drift` are): an A100 scoreboard's routes priced 38118 tails, 16874 distinct, in 48 of
    their 72 seconds."""
    bounds = tail.bounds()
    program = np.repeat(np.arange(tail.partitions), np.diff(bounds))
    turn = np.arange(tail.iterations) - bounds[program]
    turns = turn.reshape(-1, tail.steps)  # tile by step: the iterations are the tail's tiles' steps in turn
    asked = tail.partitions * (traffic.row_bytes + traffic.column_bytes)
    window = 0 if traffic.l2_bytes is None else traffic.l2_bytes // asked
    rounds = int(turn.max()) + 1
    missed = np.zeros(rounds)
    lines = _lines(tail.waves * programs, tiles, traffic.grid, traffic.band)
    for (order, grouped, _), size in zip(lines, (traffic.row_bytes, traffic.column_bytes), strict=True):
        # Each step's column of turns sorted by line, then turn.
        read = np.sort(grouped * rounds + turns[order], axis=0) - grouped * rounds
        # A block's first read misses (a line's first in each column), and one after a gap longer than the
        # L2 holds.
        first = np.ones(read.shape, dtype=bool)
        first[1:] = (grouped[1:] != grouped[:-1]) | (read[1:] - read[:-1] > window)
        missed += np.bincount(read[first], minlength=rounds) * size
    active = np.bincount(turn, minlength=rounds)
    issued = traffic.step_seconds * cost.spread(active, traffic.multiprocessors)
    return float(np.maximum(issued, missed / traffic.bandwidth).sum())


def slots(workspace, cta, consumer, pairs: int) -> tuple:
    """A consumer's slots of a balanced tail's workspace (`gemm.pricing.tail_workspace`): each of its
    `pairs` programs', then each tail tile's first program's (`mosaic.Family.fixed_up`'s `partials` and
    `firsts`), of cluster member `cta`."""
    return (workspace.at[cta, pl.ds(0, pairs), consumer],
            workspace.at[cta, pl.ds(pairs, workspace.shape[1] - pairs), consumer])


def clear(slots: tuple, program, slot, cleared: tuple, zeroed: Callable) -> None:
    """The slots of a balanced tail's workspace (`slots`') a segment clears (`Tail.segment`'s `cleared`),
    each `zeroed(ref)`: its program's own and its tail tile's, which no program's partial fills."""
    held, firsts = slots
    own, alone = cleared
    pl.when(own)(lambda: zeroed(held.at[program]))
    pl.when(alone)(lambda: zeroed(firsts.at[slot]))


def ordered(tail: Tail | None, index: tuple, programs: int, interpreted: bool) -> tuple:
    """A persistent walk's index as its program walks it: interpreted, a balanced tail's programs counted
    from the last. The interpreter has no semaphores, and its one program walks the segments in turn, each
    segment's programs from the first (`gemm.mosaic_gpu`'s kernel gradient); a program leaving a tile its
    partial (`mosaic.Family.fixed_up`) walks it in its first tail segment, no later than the tile's first
    program, so with the programs reversed each tile's partials are there before that program, which
    interpreted adds them, reads them."""
    if tail is None or not interpreted:
        return index
    return (*index[:-1], programs - 1 - index[-1])


# `planar_snake` is JAX's `jax._src.pallas.mosaic_gpu.helpers.planar_snake` (jax-ml/jax 38dc6dd2f), with Dew's
# full bands kept as a shift and a mask and its coordinates selected without branching where the band is a
# power of two (the fork's 44eda26b6 and cd1f7681a), under JAX's license:
#
# Copyright 2025 The JAX Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
def planar_snake(index: jax.Array, shape: tuple[int | jax.Array, int | jax.Array], minor_dim: int,
                 width: int) -> tuple[jax.Array, jax.Array]:
    """The tile of `shape` a persistent walk's linear `index` takes: the minor dimension (`minor_dim`) split
    into bands `width` tiles wide, each band walked along the major dimension a line of its tiles at a time,
    every other band's major dimension reversed, so the walk snakes from one band into the next and a wave
    of programs shares its operands' blocks in the L2 (`resources.band` sizes the band). Over `(8, 8)`,
    `minor_dim=0` and `width=2`, each pair of rows a band:

         0   2   4   6   8  10  12  14
         1   3   5   7   9  11  13  15
        30  28  26  24  22  20  18  16
        31  29  27  25  23  21  19  17
        32  34  36  38  40  42  44  46
        33  35  37  39  41  43  45  47
        62  60  58  56  54  52  50  48
        63  61  59  57  55  53  51  49

    A last band narrower than `width` holds the minor dimension's remainder."""
    def divmod_(a, b):
        return lax.div(a, b), lax.rem(a, b)

    width_is_power_of_2 = width & (width - 1) == 0
    major_extent = shape[1 - minor_dim]
    major_is_power_of_2 = isinstance(major_extent, int) and major_extent & (major_extent - 1) == 0
    shift = width.bit_length() - 1
    band_width = jnp.int32(width)
    major_size = jnp.int32(major_extent)
    minor_size = jnp.int32(shape[minor_dim])
    band_size = band_width * major_size
    full_bands, last_width = divmod_(minor_size, band_width)
    in_full_band = index < full_bands * band_size

    if width_is_power_of_2:
        band, within = divmod_(index, band_size)
        # The full band's shift and mask apart from the last band's division: with two divisions LLVM
        # selects their divisors before dividing, turning the constant power-of-two division into a
        # variable one for every tile.
        major, minor_within = jax.tree.map(
            functools.partial(lax.select, in_full_band),
            (lax.shift_right_logical(within, jnp.int32(shift)), lax.bitwise_and(within, band_width - 1)),
            divmod_(within, lax.max(last_width, jnp.int32(1))))
    else:
        def full():
            # Divided by the width first, so a power-of-two major size makes one of the divisions cheap.
            line, minor = divmod_(index, band_width)
            band, major = divmod_(line, major_size)
            return band, major, minor

        def last():
            return full_bands, *divmod_(index - full_bands * band_size, last_width)

        if major_is_power_of_2:
            band, major, minor_within = lax.cond(in_full_band, full, last)
        else:
            band, major, minor_within = jax.tree.map(functools.partial(lax.select, in_full_band), full(),
                                                     last())

    major = lax.select(lax.rem(band, jnp.int32(2)) == 0, major, major_size - 1 - major)
    minor = band * band_width + minor_within
    return (minor, major) if minor_dim == 0 else (major, minor)
