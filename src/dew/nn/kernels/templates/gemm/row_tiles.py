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

"""Dew: a grouped GEMM's row tiles (`mosaic_gpu.gmm`, `tgmm`): the rows a tile starts at a multiple of
(`row_unit`) and its outputs' rows (`output_rows`), its call's tile table (`grouped_table`), each tile's
group read from it (`GroupInfo`), the rows its schedule reads (`row_extent`), and a kernel gradient's runs of
each group's rows (`sliced`)."""

import dataclasses
from typing import TYPE_CHECKING, NamedTuple

import jax
import numpy as np
from jax import lax, numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import tables
from dew.nn.kernels.templates import axes, mosaic
from dew.nn.kernels.templates.gemm import shares_matrix

if TYPE_CHECKING:
    from dew.nn.kernels.templates.gemm.tiling import Tiles

TMA_ROWS = 8
"""The rows a TMA descriptor tiles by, to which `gmm` pads its rows and a group's first tile starts."""


def row_unit(family: mosaic.Family, dtype) -> int:
    """Dew: the rows a tile's first row is a multiple of (`mosaic_gpu.tile_groups`): a TMA descriptor's 8
    (`TMA_ROWS`), or where a family's copies start at whole tiles of its layout
    (`mosaic.Transport.copies_tiled_rows`: a TPU core's 8 sublanes of 32-bit words, 16 rows of bf16), the rows
    of `dtype` they hold."""
    return family.tiled_rows(dtype) if family.copies_tiled_rows else TMA_ROWS


def output_rows(rows: int, tiles: "Tiles", family: mosaic.Family, dtype) -> int:
    """Dew: the rows `gmm` walks of a call's `rows` and allocates its outputs over (`mosaic_gpu._walked_rows`,
    `_declared`): whole units of its tiles' first rows (`row_unit`), a whole row tile at least where its
    family stores whole tiles of its layout (`mosaic.Transport.copies_tiled_rows`)."""
    least = tiles.block_m * tiles.cluster if family.copies_tiled_rows else 0
    return max(axes.whole(rows, row_unit(family, dtype)), least)


class TileGroup(NamedTuple):
    """Dew: a row tile's entry in a grouped call's tile table (`grouped_table`): its group (the sizes'
    index), the tile's first row before its reader rounds it down to the rows its copies start at
    (`GroupInfo.create`), its group's first and past-last row, and the matrix it multiplies (its group's, or
    a stack's from `first`); a tile no group reaches, zeros. Its one declaration, which the table's writer
    and its reader take their columns from."""

    group: tables.Column
    block_start: tables.Column
    group_start: tables.Column
    group_end: tables.Column
    matrix: tables.Column


@dataclasses.dataclass(frozen=True)
class GroupInfo:
    """Information regarding the group being processed in a block."""

    group_id: jax.Array
    block_start: jax.Array
    actual_start: jax.Array
    actual_end: jax.Array
    start_within_block: jax.Array
    actual_size: jax.Array
    matrix: jax.Array
    """Dew: the matrix the tile multiplies (`TileGroup.matrix`)."""

    @classmethod
    def create(cls, table, tile, tid, unit: int = 8, rows: int | None = None):
        """Dew: the group info of row tile `tid`, read from its call's tile table (`TileGroup`) rather than
        walked over every group's length in each tile. With `rows` (an operand its loads may not read past,
        `rows` long: cp.async's, a TPU core's; a tile's at least and whole `unit`s, `mosaic_gpu._walked_rows`
        extending a shorter one), the tile's window of rows (`block_start`) ends within them, its group's rows
        where they were (`actual_start`, `actual_end`), so the operand is read where it lies rather than
        copied a tile longer (row 14309: an A100's 8-group 4096 x 2048 x 768 forward copied its
        rows)."""
        if rows is not None and (rows < tile or rows % unit):
            raise ValueError(f"a {tile}-row tile's window within {rows} rows takes a tile's at least, in "
                             f"whole {unit}-row units")
        entry = tables.unpacked(TileGroup, lambda column: table[tid, column])
        block_start, actual_start, actual_end = windows(entry.block_start, entry.group_start, entry.group_end,
                                                        tile, unit, None if rows is None else rows - tile)
        block_start = pl.multiple_of(block_start, unit)
        start_within_block = actual_start - block_start
        actual_size = actual_end - actual_start
        return cls(group_id=entry.group, block_start=block_start, actual_start=actual_start,
                   actual_end=actual_end, start_within_block=start_within_block, actual_size=actual_size,
                   matrix=entry.matrix)

    @classmethod
    def dense(cls, tile: int, tid, rows: int):
        """A dense row tile's bounds, with a final tile clipped to the padded operand's rows."""
        start = pl.multiple_of(tid * tile, TMA_ROWS)
        size = jnp.minimum(tile, rows - start)
        return cls(group_id=jnp.int32(0), block_start=start, actual_start=start,
                   actual_end=start + size, start_within_block=jnp.int32(0), actual_size=size,
                   matrix=jnp.int32(0))


def windows(block_start, group_start, group_end, tile: int, unit: int, last, xp=jnp) -> tuple:
    """Dew: each row tile's window as its reader schedules it (`GroupInfo.create`'s, a launch's census's,
    `census`), from its table's entries (`TileGroup`): its first row, rounded down to the rows its copies
    start at (`row_unit`, a power of two, to which Mosaic's copies and stores read a slice's start), and its
    group's rows there (its first and past-last, in that window); none where its group ends before the
    tile's first (the unrouted rows' where the sizes reach them, `_one_tile`), and such a tile at row 0, as
    a slot no group reaches: an empty tile's finish reads its side rows from its origin unmasked on an A100.
    With `last` (the last first row its loads may read a tile from: an operand's `rows - tile`), its window
    shifted back to it where it would read past it: the rows before its group's, another group's,
    multiplied as a partial tile's are and stored by none. In `xp`, NumPy's for a census."""
    block_start = block_start & -unit
    actual_start = xp.maximum(group_start, block_start)
    actual_end = xp.maximum(xp.minimum(group_end, block_start + tile), actual_start)
    empty = actual_end == actual_start
    if last is not None:
        block_start = xp.minimum(block_start, last)
    return tuple(xp.where(empty, 0, bound) for bound in (block_start, actual_start, actual_end))


def row_slots(rows: int, tile: int, groups: int) -> int:
    """A row can start at most one group's interval, even in a sparse decode.
    The ordinary tile count also covers the unrouted tail."""
    return -(-rows // tile) + min(rows, groups)


def grouped_table(group_sizes: tables.Column, m: int, row_tile: int, first: tables.Column | None,
                  unit: int = TMA_ROWS, matrices: int | None = None) -> tables.Column:
    """A grouped call's tile table (`TileGroup`'s columns, int32 `[row_slots(...), 5]`) over its
    `m` padded rows at `row_tile`-row tiles. A group's tiles start at its first row (rounded down to the
    `unit` rows its family's copies start at, `row_unit`), whole tiles after it, so that a group fitting
    one tile reads its matrix once. When every routed row fits one tile, the tighter
    of the row and group counts sizes the schedule (`_one_tile`). Otherwise the tiles are
    packed in group order, the slots starting at a prefix sum of the tiles before them (`_packed`).
    The last group's interval covers any remaining rows to `m`: these tiles multiply nothing. Each group
    reads its own matrix from `first`, every group the one where they share the call's `matrices`
    (`shares_matrix`: its groups an epilogue's coordinates alone). On the host where the sizes are
    known as the call traces (`static`) and its first matrix is (none, or a constant), a constant of the
    launch."""
    sizes = group_sizes.astype(np.int32)
    xp = np if static(sizes) and (first is None or static(first)) else jnp
    matrix = xp.asarray(0 if first is None else first, np.int32)
    shared = matrices is not None and shares_matrix(matrices, sizes.shape[0], stacked=first is not None)
    last = 0 if shared else sizes.shape[0] - 1
    if 0 < m <= row_tile and sizes.shape[0]:
        return _one_tile(sizes, m, matrix, last, xp)
    return _packed(sizes, m, row_tile, row_slots(m, row_tile, sizes.shape[0]), unit, matrix, last, xp)


def _one_tile(sizes: tables.Column, m: int, first: tables.Column, last: int, xp=jnp) -> tables.Column:
    """One slot per group plus the tail. For fewer rows than groups, only
    each nonempty group's first row owns a slot. Its matrix index remains
    the group's index in the original bank."""
    through = np.cumsum(sizes, dtype=np.int32) if xp is np else lax.cumsum(jnp.asarray(sizes))
    starts = xp.concatenate((xp.zeros((1,), sizes.dtype), through))
    ends = xp.concatenate((through, xp.asarray([m], sizes.dtype)))
    groups = sizes.shape[0]
    if m < groups:
        rows = xp.arange(m, dtype=np.int32)
        owner = _owners(through, rows, xp)
        slots = xp.concatenate((owner, xp.asarray([groups], np.int32)))
        live = (owner < groups) & (starts[owner] == rows)
        starts, ends = starts[slots], ends[slots]
    else:
        slots = xp.arange(groups + 1, dtype=np.int32)
        live = sizes > 0
    active = xp.concatenate((live, xp.ones((1,), np.bool_)))
    entries = TileGroup(slots, starts, starts, ends, first + xp.minimum(slots, last))
    return xp.where(active[:, None], tables.packed(entries, xp), 0)


def _packed(sizes: tables.Column, m: int, tile: int, tiles: int, unit: int, first: tables.Column, last: int,
            xp=jnp) -> tables.Column:
    """`grouped_table`'s in general, `[tiles, 5]`: the groups' ends one prefix sum (`prefix_sums`); each
    group's tiles' count and the slots it starts and ends at two more over its tiles; each slot's entry its
    owning group's (`_owned`; none owning it: zeros). The groups past `sizes` one more, the rows to `m`
    past the routed ones; in `xp`, NumPy's on the host (`grouped_table`)."""
    routed = prefix_sums(sizes)
    total = routed[-1:] if sizes.shape[0] else xp.zeros((1,), np.int32)
    lengths = xp.concatenate([sizes, xp.maximum(m - total, 0)]).astype(np.int32)
    ends = xp.concatenate([routed, xp.maximum(m, total)]).astype(np.int32)
    starts = ends - lengths
    first_rows, counts = _group_tiles(starts, ends, tile, unit, xp)
    group = xp.arange(lengths.shape[0], dtype=np.int32)
    # Each group's last slot's next and its first: the tiles through it, and before it.
    through = prefix_sums(counts)
    before = through - counts
    matrix = xp.minimum(group, last) + first
    return _owned(through, before, TileGroup(group, first_rows, starts, ends, matrix), tile, tiles, xp)


def _group_tiles(starts: tables.Column, ends: tables.Column, tile: int, unit: int,
                 xp=jnp) -> tuple[tables.Column, tables.Column]:
    """Each group's first row as its tiles start it (its own rounded down to the `unit` rows its family's
    copies start at, `row_unit`) and its `tile`-row tiles from there through its last row, none for an empty
    one: the one statement of a group's tiles, which its table lays (`_packed`) and a launch's census counts
    (`census`)."""
    first_rows = (starts & -unit) if xp is np else lax.bitwise_and(starts, jnp.int32(-unit))
    return first_rows, _ceil_divided(ends - first_rows, tile) * (ends > starts)


class Census(NamedTuple):
    """Dew: a grouped call's work as its table lays its stated groups (`census`, rows 17884, 17902 and
    17903): the rows its groups route (`rows`) and the row tiles its table lays for them, its products'
    (`tiles`), each tile's consumer shares holding a routed row as its schedule places them (`shares`: the
    rest idle, `mosaic_gpu._idle`), and the rows their windows reach as they load them (`reached`: a routed
    tile's whole window, a pair's both CTAs', its last's past the routed rows, a joined product's rows';
    `rows_reached`, its rows' own, a tile's live rows' least rung where it reads them alone); the tiles past
    them its unrouted rows take (`unrouted`:
    `_packed`'s last group, stored and finished, multiplying nothing, `mosaic_gpu._gmm_scheduled`); its
    groups holding rows (`groups`) and the matrices those read (`matrices`: one where they share it,
    `shares_matrix`); the rows its routed tiles' loads read, summed (`rows_read`: each tile's least rung
    holding its own live rows where it reads them alone, a decode step's groups of 1, 1, 1 and 61 rows
    8, 8, 8 and 64 of them, else its tile). Its planner's price and its launch's statement
    (`mosaic_gpu._walk`) read it alike, its grid's slots, the data's most, apart."""

    rows: int
    tiles: int
    shares: int
    reached: int
    rows_reached: int
    unrouted: int
    groups: int
    matrices: int
    rows_read: int

    @property
    def stores(self) -> int:
        """The row tiles its launch stores and finishes: its products' and its unrouted rows'."""
        return self.tiles + self.unrouted

    def unread_matrices(self, held: int) -> float:
        """The share of a bank of `held` matrices (its matrix, a paired one's, each a matrix a group) its walk
        reads none of: those of no routed group."""
        return unread_fraction(held, self.matrices)


def unread_fraction(held: int, reached: int) -> float:
    """Fraction of an operand outside every window its launch reads."""
    return max(held - reached, 0) / held if held else 0.0


def gradient_reads(steps, starts, block_k: int, limit: int) -> tuple[tuple[int, ...], int]:
    """Rows a stated gradient reads, including overlapping boundary windows, and
    rows reached at least once. Bounded loads beyond the padded limit read zeros."""
    ends = np.minimum(np.asarray(starts, np.int64) + np.asarray(steps) * block_k, limit)
    return tuple(map(int, ends - starts)), int(ends.max(initial=0))


def census(sizes, rows: int, tile: int, unit: int, matrices: int, share: int, first=None, *, table=None,
           within: int | None = None, rungs: tuple[int, ...] | None = None) -> Census | None:
    """The census (`Census`) of a call's groups of `sizes` over its `rows` rows (its launch's, padded to
    whole units: `output_rows`) as its `table` lays them at `tile`-row tiles (its launch's where its host
    laid it; else laid here, `grouped_table`, its bank of `matrices`, a stack's layer's from its `first`:
    a layer's counts are alike wherever its first matrix lies, a traced one's too, an offset of every
    matrix its groups read), its consumers' shares `share` rows each, where its sizes are the host's (known
    as it traces, `static`), else None: the data's. Each tile's window as its launch schedules it
    (`windows`): within an operand of `within` rows where its loads may not read past it (`mosaic_gpu.
    windowed`); its rows read at the least of `rungs` holding its live rows where it reads them alone
    (`mosaic_gpu.reads_live_rows`, `rings.live_rungs`), else whole."""
    if not static(sizes):
        return None
    if table is None or not static(table):
        table = grouped_table(sizes, rows, tile, None if first is None else np.zeros((), np.int32), unit,
                              matrices)
    group, block_start, start, end, matrix = table.T
    laid = end > start
    routed = laid & (group < sizes.shape[0])
    window, first_row, last_row = windows(block_start[routed], start[routed], end[routed], tile, unit,
                                          None if within is None else within - tile, np)
    # Each share's first row in its tile's window (`mosaic_gpu._idle`'s), its group's rows there.
    shared = window[:, None] + np.arange(0, tile, share)
    held = (shared < last_row[:, None]) & (shared + share > first_row[:, None])
    read = (np.full_like(window, tile) if rungs is None
            else np.asarray(rungs)[np.searchsorted(rungs, np.clip(last_row - window, 0, tile))])
    return Census(int(end[routed].max(initial=0)), int(np.count_nonzero(routed)), int(np.count_nonzero(held)),
                  int((window + tile).max(initial=0)), int((window + read).max(initial=0)),
                  int(np.count_nonzero(laid & ~routed)), np.unique(group[routed]).size,
                  np.unique(matrix[routed]).size, int(read.sum()))


def _owners(through, slot, xp):
    """The first interval ending strictly after each slot. Skip empty groups."""
    return (np.searchsorted(through, slot, side='right').astype(np.int32) if xp is np
            else jnp.searchsorted(through, slot, side='right', method='scan_unrolled'))


def _owned(through: tables.Column, before: tables.Column, groups: TileGroup, tile: int, tiles: int,
           xp=jnp) -> tables.Column:
    """`_packed`'s table: each slot's owning group by a search of the groups' last slots (`through`, its
    first past the slot's), its entry gathered from `groups`' (each group's first row's tile) and its
    block's first row that tile's on by the slot's place past the group's first (`before`); zeros where no
    group owns it. A slot's search a binary one, its steps unrolled (`jnp.searchsorted`'s
    `scan_unrolled`, which XLA fuses with the gathers into the table's kernel), where a sum over every
    group of each slot's entry held a `[tiles, 5, groups]` array: a 256-expert layer's tables took a
    fifth of a millisecond each; on the host NumPy's, where it made a 40 GiB array of a batched product's
    32768 equal groups' tiles."""
    slot = xp.arange(tiles, dtype=np.int32)
    owner = _owners(through, slot, xp)
    held = xp.minimum(owner, through.shape[0] - 1)
    entries = TileGroup(group=groups.group[held],
                        block_start=groups.block_start[held] + (slot - before[held]) * tile,
                        group_start=groups.group_start[held], group_end=groups.group_end[held],
                        matrix=groups.matrix[held])
    return xp.where((owner < through.shape[0])[:, None], tables.packed(entries, xp), 0).astype(np.int32)


def _ceil_divided(values: jax.Array | np.ndarray, divisor: int) -> jax.Array | np.ndarray:
    """Non-negative int32 `values` over `divisor`, rounded up: by a shift where `divisor` is a power of two,
    which XLA fuses into the sums reading it, where it keeps an integer division apart (row 14177); on the
    host where `values` are (`static`)."""
    raised = values + (divisor - 1)
    if static(values):
        return raised // divisor
    if divisor & (divisor - 1) == 0:
        return lax.shift_right_logical(raised, jnp.int32(divisor.bit_length() - 1))
    return lax.div(raised, jnp.int32(divisor))


def prefix_sums(values: jax.Array | np.ndarray) -> jax.Array | np.ndarray:
    """`values`' inclusive prefix sums, as one sum over a lower-triangular mask: a group count's square is
    a few hundred thousand integers at most, which XLA fuses into the table's own kernels, where
    `jnp.cumsum` lowers to reduce-window kernels of its own, slower for the same table at 129 and 257
    groups, decode to training rows (row 3622). On the host (`static`), NumPy's running sum."""
    if static(values):
        return np.cumsum(values, dtype=values.dtype)
    count = values.shape[0]
    held = jnp.arange(count)[None, :] <= jnp.arange(count)[:, None]
    return jnp.sum(jnp.where(held, values[None, :], 0), axis=1, dtype=values.dtype)


def whole_tiles(group_sizes, row_tile: int) -> bool:
    """Whether every tile of a grouped call lies in one group from its first row: its sizes known as it
    traces (`static`), each whole tiles of `row_tile` rows (a vmapped batch's groups of its sequence's
    length), so each tile's shares store their whole rows (`mosaic_gpu.gmm`, `quantized.forms_refusal`)."""
    return group_sizes is not None and static(group_sizes) and not (np.asarray(group_sizes) % row_tile).any()


def static(values) -> bool:
    """Whether a call's group sizes are known as it traces (a dense call's one group of every row,
    `mosaic_tgmm.tgmm`), so their tables are computed on the host, constants of the launch: traced, a dense
    split's three runs' tables took a sort and a fused reduction of their own beside its kernel on a GH200
    (the 4B key projection's kernel gradient)."""
    return isinstance(values, np.ndarray)


def sliced(group_sizes: jax.Array | np.ndarray, block_k: int, splits: int,
           origin: int) -> jax.Array | np.ndarray:
    """Dew: each group's rows as `splits` consecutive runs (group-major, a run's size each): the group's
    `block_k`-row steps, from its first step's (`group_blocks`' at `origin`), shared out in whole steps as
    evenly as they divide, the first run starting at the group's first row and the last ending at its last;
    a run of a group with fewer steps than runs is empty."""
    xp = np if static(group_sizes) else jnp
    starts, ends, blocks, block_starts = group_blocks(group_sizes, block_k, origin)
    shares = xp.arange(1, splits)[None, :] * blocks[:, None] // splits
    inner = xp.clip(block_starts[:, None] + shares * block_k, starts[:, None], ends[:, None])
    bounds = xp.concatenate([starts[:, None], inner, ends[:, None]], axis=1)
    return xp.diff(bounds, axis=1).reshape(-1).astype(np.int32)


def group_blocks(group_sizes: jax.Array | np.ndarray, block_k: int, origin: int) -> tuple:
    """Each group's first row, end, count of `block_k`-row steps, and its first step's first row, from the
    groups' one prefix sum (`prefix_sums`, as `grouped_table` reads them): a group's steps from its first row
    rounded down to `origin` (a multiple of it dividing `block_k`), whole steps on to its end, so a step
    holds fewer than `origin` of a neighbouring group's rows before its own and its last step alone runs
    past it (`boundaries.step_origin`: a TMA copy's 8 rows, or a whole step, the block grid)."""
    group_sizes = group_sizes.astype(np.int32)
    group_ends = prefix_sums(group_sizes)
    group_starts = group_ends - group_sizes
    group_block_starts = group_starts // origin * origin if static(group_sizes) or origin & (origin - 1) \
        else lax.bitwise_and(group_starts, jnp.int32(-origin))
    steps = _ceil_divided(group_ends - group_block_starts, block_k) * (group_sizes > 0)
    return group_starts, group_ends, steps, group_block_starts


def walk_tables(group_sizes: jax.Array | np.ndarray, block_k: int, origin: int) -> tuple:
    """A kernel gradient's group tables (`mosaic_tgmm.tgmm`'s walk): the sizes, `group_blocks`' starts, ends,
    steps and first steps' rows, and the groups' walking order, longest first (`mosaic_tgmm._segmented`), a
    group's tiles their steps, ties in their order; on the host where the sizes are (`static`)."""
    starts, ends, steps, block_starts = group_blocks(group_sizes, block_k, origin)
    order = (np.argsort(-steps, kind='stable') if static(steps) else jnp.argsort(-steps)).astype(np.int32)
    return group_sizes, starts, ends, steps, block_starts, order


def row_extent(rows: int, row_tile: int, unit: int = TMA_ROWS) -> int:
    """Dew: the rows `gmm`'s tile schedule reads of `rows` rows (a multiple of `unit`, `row_unit`) at tiles
    of `row_tile` rows: a tile starts at most `unit` before the rows end (`tile_groups`) and reads
    `row_tile` rows on."""
    return rows + row_tile - unit
