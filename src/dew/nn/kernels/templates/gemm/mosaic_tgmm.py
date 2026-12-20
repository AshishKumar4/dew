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

"""JAX's Pallas Mosaic GPU transposed grouped matmul for Hopper, vendored: `tgmm`, each group's rows
transposed times their cotangent rows, `[groups, depth, width]`: a kernel gradient's launch, beside its
forward's (`mosaic_gpu.gmm`), whose walk, stores and hooks it shares.

It is `transposed_ragged_dot` of `pallas/ops/gpu/transposed_ragged_dot_mgpu.py` in the jax-v0.11.2 source
tree (tag jax-v0.11.2, 32544801; license header above), shipped as an example. Changed for Dew as
`mosaic_gpu`'s module notes, each marked `# Dew:`.
"""

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from jax import lax, numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation, grouped_launch, tuning
from dew.nn.kernels.templates import axes, mosaic, outputs, rings, tail as tail_of
from dew.nn.kernels.templates.gemm import row_tiles, rows_padded, sides_padded, step_scales as scales_of
from dew.nn.kernels.templates.gemm.allocations import (
    TAIL,
    gathered_rings,
    multicast,
    operand_streams,
    parts_staged,
    stepped_sides,
    stores_whole,
    tgmm_allocations,
)
from dew.nn.kernels.templates.gemm.beside import Beside
from dew.nn.kernels.templates.gemm.boundaries import (
    stage_rewrite,
    step_origin,
    stepped_rows,
    zero_neighbours_of,
    zeroed_atoms,
    zeroed_pieces,
    zeroing_columns,
)
from dew.nn.kernels.templates.gemm.mosaic_gpu import (
    APPROX_MATH,
    MOVES,
    GatheredRange,
    _cleared,
    _dense_tail,
    _dtypes_of,
    _mx_refused,
    _pair_refused,
    _rewritten,
    _row_table,
    _sector_read,
    _side_copies,
    _SideAwaits,
    _summed,
    _tgmm_tables_refused,
    _workspace,
    formed_count,
    formed_on,
    launch_roles,
    launched,
    ranged_refs,
    ranged_refused,
    rewrites,
    spanned_mx_scales,
    spanned_refused,
    tgmm_prefetches,
)
from dew.nn.kernels.templates.gemm.pricing import Walk, alike, family_of, tgmm_walk, tile_columns, tile_rows
from dew.nn.kernels.templates.gemm.row_tiles import TMA_ROWS, row_unit
from dew.nn.kernels.templates.gemm.sides import gradient_epilogue
from dew.nn.kernels.templates.gemm.tiling import TGMM, Tiles
from dew.nn.kernels.templates.mosaic_sm100 import SCALE_ROWS, block_scale_views
from dew.nn.kernels.templates.product import SCALE_DEPTH


def tgmm(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | np.ndarray, *, tiles: Tiles, out_dtype,
         multiprocessors: int, interpret: bool | plgpu.InterpretGPUParams = False, prologue=None,
         prologue_operands: tuple = (), prologue_axes: tuple = (), exact_sums: bool = False, ranges: int = 1,
         dense: bool = False, k_major: bool = False, step_scales: tuple | None = None, scale_loads=None,
         mx_scales: tuple | None = None, gather: tuple | None = None, whole_steps: bool = False,
         registers: int | None = None, shared: int | None = None, balanced: bool | tail_of.Tail = True,
         runs: int = 1, beside: tuple = (), epilogue=None, epilogue_operands: tuple = (),
         epilogue_axes: tuple = ()) -> jax.Array | tuple[jax.Array, ...]:
    """Each group's rows of `lhs` `[rows, depth]` transposed times its rows of `rhs` `[rows, width]`:
    `[groups, depth, width]` in `out_dtype`, an empty group's zero; `beside`, further cotangents side by side
    (`Beside.gradients`), each one's an output of its own. The depth must divide by `tiles.block_m` and each
    width by `tiles.block_n`, and the tile takes one multiprocessor; `tiles.block_k` is the rows a step takes.

    Dew: `prologue(rows, *side_tiles)` transforms each `[block_k, block_m]` stage of `lhs`'s rows (a
    cooperative tile's consumer, half its depth) in place before the group masking and the MMA; side operands
    follow 'rows' and 'depth' as `gmm`'s. `exact_sums` adds each step's product into the fp32 sum by an IEEE
    add, which holds two accumulators in registers. A `dense` call (one group, every row) on a family that
    fixes up a tile across programs (`balanced`) runs its output tiles' last wave balanced over the programs;
    with no prologue, its stages are read as loaded (`rows_unstaged`), and so are the runs of its split (each
    a group of whole steps from the call's first row, `sliced`: `whole_steps`, which no other call states); a
    ragged split's groups are `runs` runs each of one of its own (whole steps from that group's first), so
    only its own groups' boundaries fall within a step, as the launch states its steps (`pricing.tgmm_walk`).
    With `k_major`, `lhs` is `[depth, rows]` and `rhs` `[width, rows]`, the rows contiguous (an FP8 product's
    operands, as Hopper's FP8 tensor cores read both), each group's rows whole steps of `tiles.block_k` (the
    caller's layout: no step straddles groups, so no stage is rewritten), with no prologue or split; with
    `step_scales` besides (`row_scales` `[rows / 128, depth]`, `column_scales` `[rows / 128, width]`, fp32;
    exact sums, 128-row steps), each step's partial times its depth rows' and columns' scales before its add
    (`gmm`'s `step_scales`: a blockwise FP8 recipe's kernel gradient, row 4518); with `mx_scales` instead
    (each operand's block scales along its rows, `mosaic_sm100.scales_tiled`'s), its products scale each
    block in the instruction (`gmm`'s `mx_scales`: an MX or NVFP4 recipe's kernel gradient, `_layout_refused`;
    its scale rings' slots each walk's own, `spanned_refused`'s ragged). `gather`, a table for either operand
    (`(lhs_table, rhs_table)`, int32 `[rows]` or None), makes the rows that operand's rows at the table's
    entries, read where they lie (`gmm`'s `gather`: a mixture of experts' tokens, and a scattered product's
    cotangent at its slots, row 1376), on a ring family's producer, with no rows-contiguous layout, step
    scales or dense call. `registers`, `shared` and `balanced` as `gmm`'s, its split's runs at the tile
    unsplit, as the launch prices them; a ping-pong tile reads its stages as loaded (`_pingpong_refused`);
    `epilogue` `gemm.gemm_t`'s, its sides `epilogue_operands`; `scale_loads`, its epilogue's scale loads."""
    block_m, block_k = tiles.block_m, tiles.block_k
    family, formed = _tgmm_family(tiles, lhs, rhs, exact_sums, (prologue, step_scales, mx_scales,
                                                                k_major or None, beside or None))
    _layout_refused(tiles, family, k_major=k_major, prologue=prologue, scales=(step_scales, mx_scales),
                    exact_sums=exact_sums, apart=(gather, beside), ranged=(lhs, ranges))
    tables = (None, None) if (gather := grouped_launch.tgmm_gather(gather)) is None else gather
    _tgmm_tables_refused(tables, tiles, family, dense=dense, k_major=k_major,
                         step_scaled=step_scales is not None)
    (m, k), (n, k2) = (lhs.shape, rhs.shape) if k_major else (lhs.shape[::-1], rhs.shape[::-1])
    m, g = m // ranges, group_sizes.shape[0]  # `m` one column range's width (`ranged_refused`)
    k, k2 = (rows if table is None else table.shape[0] for rows, table in zip((k, k2), tables, strict=True))
    side_by_side = Beside.gradients((rhs, *beside), tiles, family, parts=(
        prologue, tables[1], step_scales, mx_scales, k_major or None, epilogue_operands or None))
    n = n if side_by_side is None else side_by_side.width
    # Dew: a depth the tile's rows do not divide takes a partial last row tile (`ragged_rows`); a cluster's
    # tiles (`tile_rows`, `tile_columns`: a pair's products spanning two CTAs, or a multicast's row tiles
    # side by side) are whole, as `gmm`'s (`partial_runs`).
    ragged = bool(m % tile_rows(tiles, family))
    if (k != k2 or n % tile_columns(tiles, family) or tiles.cluster > family.cluster
            or (ragged and (tiles.cluster > 1 or not ragged_rows(m, prologue=prologue, k_major=k_major)))):
        raise ValueError(f"a [{k}, {m}] by [{k2}, {n}] kernel gradient does not take {tiles}")
    # A stage read as loaded (`rows_unstaged`), or rewritten by the family's own role (`rewrites`).
    unstaged = not k_major and rows_unstaged(dense=dense or whole_steps, prologue=prologue,
                                             tabled=gather is not None, formed=formed is not None)
    _pingpong_refused(tiles, unstaged)
    _pair_refused(tiles, family, transpose_lhs=False, exact_sums=exact_sums,
                  scaled=step_scales is not None,
                  parts=(prologue, gather), rewritten=rewrites(family, k_major, unstaged))
    sizes = np.asarray([k], np.int32) if dense else group_sizes.astype(np.int32)  # `row_tiles.static`
    out_dtype = jnp.dtype(out_dtype)
    # A group's steps from its own first row (`boundaries.step_origin`), a split's runs' too.
    origin = step_origin(family, row_unit(family, lhs.dtype), block_k,
                         whole=k_major or step_scales is not None, sides=prologue_operands,
                         sides_axes=prologue_axes)
    if tiles.splits > 1:
        return _tgmm_split(lhs, rhs, sizes, (g, m, n), tiles=tiles, out_dtype=out_dtype, origin=origin,
                           multiprocessors=multiprocessors, interpret=interpret, prologue=prologue,
                           prologue_operands=prologue_operands, prologue_axes=prologue_axes,
                           exact_sums=exact_sums, gather=gather, dense=dense, registers=registers,
                           shared=shared, epilogue=(epilogue, epilogue_operands, epilogue_axes))
    # Dew: the rows padded to a multiple of 8, as `gmm`'s, past every group; to whole row blocks where the
    # family's loads read past an operand unpredicated (its last group's last block). A table is padded to
    # whole row blocks always, a pad reading row 0 of its operand, which stays as it is: its producer reads
    # a step's entries by plain loads, which no TMA bounds (`_walked_rows`).
    # A rows-contiguous call's stages are read whole as ever (`_whole_stages`).
    # A stage read as loaded (`rows_unstaged`) zeroes no rows past the call's, so its rows are padded to whole
    # steps wherever its loads past them do not read zeros (an interpreted slice clamps).
    multiple = tgmm_row_multiple(tiles, family, unstaged=unstaged, interpret=bool(interpret))
    lhs, rhs, beside, tables, slots = _tgmm_rows_padded((lhs, rhs), beside, tables, row_axis=int(k_major),
        multiple=multiple, block_k=block_k, origin=origin, interpret=bool(interpret), family=family)
    # The steps the groups' walks take together over the padded rows: whole ones where no group starts within
    # a step, else at most one more for each group starting after the first and no more groups nonempty than
    # the call's rows (`pricing.walked_tiles`), a split's runs of a group none. A group's steps from its own
    # first row (`group_blocks` at `origin`) are no more than the block grid's steps over its rows.
    schedule = row_tiles.walk_tables(sizes, block_k, origin)
    steps = tuple(map(int, schedule[3])) if row_tiles.static(sizes) else ()
    walk = tgmm_walked(tiles, family, rows=k, m=m, n=n, groups=g, group_steps=steps,
                       per=None if k_major or whole_steps else g // runs, dense=dense,
                       whole_steps=whole_steps, unstaged=unstaged, interpret=bool(interpret))
    prologue_operands = sides_padded(prologue_operands, prologue_axes, multiple)
    prologue, prologue_operands = _sector_read(family, prologue, prologue_operands, prologue_axes, 'rows')
    bounded = family.bounded_loads and not interpret and tables[0] is None
    if ragged and not bounded:
        # A partial row tile's depth past the rows read as zeros: TMA's loads past an operand read them; an
        # interpreted slice clamps, and cp.async reads past it (a gathered operand's producer's too,
        # `gathered.Ring`), so their depth is padded (`ragged_rows`).
        lhs = rows_padded(lhs, 1, block_m)
    walk_tables = _stacked_groups(schedule)
    # A tile summed across programs adds their exact partials by IEEE adds (`Family.fixed_up`), as a split's.
    # Cotangents side by side a tile one program stores: no partials fixed up (side tiles: `_tgmm_finishing`).
    tail = _dense_tail(tiles, lhs.dtype, (m, n, k), (lhs.dtype.itemsize, rhs.dtype.itemsize), multiprocessors,
                       balanced=dense and side_by_side is None and balanced,
                       stored=out_dtype.itemsize, gradient=True, plain=unstaged and not exact_sums)
    # Its tiles' CTAs: a pair's tile (`tile_rows`, `tile_columns`) each of its cluster's multiprocessors'.
    programs = launched(family, multiprocessors, walk.slots * tiles.cluster, tail)
    return _tgmm_streamed(
        (lhs, rhs, *tables), walk_tables, (k, m, n, g), tiles=tiles, out_dtype=out_dtype,
        stated=tgmm_stated(walk, tiles, k, runs, dense=dense, whole_steps=whole_steps,
                           tailed=tail is not None, gather=gather), multiprocessors=programs,
        interpret=interpret, prologue=prologue, prologue_operands=prologue_operands,
        prologue_axes=prologue_axes, exact_sums=exact_sums, tail=tail, k_major=k_major,
        step_scales=scales_of.windowed_rows(step_scales, scale_loads), mx_scales=mx_scales, unstaged=unstaged,
        registers=registers, shared=shared, walk=walk, origin=origin, beside=side_by_side,
        beside_operands=beside, epilogue=(epilogue, tuple(epilogue_axes)), formed=formed, ranges=ranges,
        slots=slots, epilogue_operands=tuple(epilogue_operands), scale_loads=scale_loads)


def _tgmm_family(tiles: Tiles, lhs, rhs, exact_sums: bool, parts: tuple) -> tuple:
    """Dew: `tgmm`'s family and the bf16 parts it forms each operand as (`mosaic_gpu.formed_count`): an
    exactly summed fp32 gradient's, each step's formed by its consumers (`_formed_stages`), refused but on a
    family that forms them, of no prologue, scales, rows-contiguous layout or cotangents beside (`parts`,
    `mosaic_gpu.formed_on`); else none, its family its rows' dtype's."""
    formed = formed_count(lhs.dtype, rhs.dtype, exact_sums)
    family = walked_family(tiles, lhs.dtype if formed is None else jnp.bfloat16)
    if formed is not None and not formed_on(family, parts):
        raise ValueError(f"an fp32 gradient's bf16 parts form on {family.name}'s consumers alone, of no "
                         "prologue, scales, rows-contiguous layout or cotangents beside")
    return family, formed


def walked_family(tiles: Tiles, dtype, target=None) -> mosaic.Family:
    """Dew: the family a kernel gradient at `tiles` runs on (`pricing.family_of`), its scale rings' slots each
    walk's own (`mosaic.Family.ragged_spans`, `ScaleSpans.ragged`: a group's rows set its walks as they run):
    the one statement of its spans' mode, which its planner's legality and price (`grouped_mosaic_tgmm`'s
    `_span_family`), its layout's refusal (`_layout_refused`), its streams and its schedule read."""
    return family_of(tiles, dtype, target).ragged_spans()


def _layout_refused(tiles: Tiles, family: mosaic.Family, *, k_major: bool, prologue, scales: tuple,
                    exact_sums: bool, apart: tuple, ranged: tuple) -> None:
    """Dew: `tgmm`'s refusal of a call its layout does not take: a rows-contiguous call's prologue or split,
    or its step scales (`scales`' first) at other than an exact 128-row step; a prologue on a family whose
    products its consumers do not issue and no role of its own rewrites its stage; and block scales
    (`scales`' second) but on a family whose products take them, rows-contiguous, plainly summed, with no
    prologue, step scales, table or cotangents beside (`apart`: the gather tables and those cotangents;
    `_mx_refused`); rows in column ranges (`ranged`: the rows and their ranges) but a prologue's, each range
    whole row tiles (`mosaic_gpu.ranged_refused`, gathered rows' ranges gathered as they are)."""
    step_scales, mx_scales = scales
    if k_major and (prologue is not None or tiles.splits > 1 or (step_scales is not None and (
            not exact_sums or tiles.block_k != SCALE_DEPTH))):
        raise ValueError(f"a rows-contiguous kernel gradient takes no prologue or split, and its step "
                         f"scales an exact {SCALE_DEPTH}-row step, not {tiles}")
    if prologue is not None and not (family.issues_in_consumers or family.rewrites_in_persist):
        raise ValueError(f"a kernel gradient's prologue requires consumer-issued products or a rewriting "
                         f"role, not {tiles}'s")
    gather, beside = apart
    ranged_refused(ranged[0], tile_rows(tiles, family), ranged[1], prologue is None or None, k_major or None,
                   *scales, beside or None, tiles.splits > 1 or None)
    _mx_refused(mx_scales, tiles, family, transpose_rhs=k_major, plain=not exact_sums and not beside
                and all(part is None for part in (prologue, step_scales, gather)))
    # Its walks' slots each its own (`walked_family`): a group's whole steps from its first.
    spanned_refused(tiles, None, mx_scales, ragged=family.scale_spans.ragged)


def _tgmm_rows_padded(operands: tuple, beside: tuple, tables: tuple, *, row_axis: int, multiple: int,
                      block_k: int, origin: int, interpret: bool, family: mosaic.Family) -> tuple:
    """Dew: `tgmm`'s rows (`lhs`, its cotangent and those `beside` it) padded to whole `multiple`s, an
    operand a table gathers as it came, and each table as its launch on `family` reads it
    (`mosaic_gpu._row_table`: but where its loads read a step's entries within it, extended to every entry a
    step reads past the last group's end within the table's extent) and each one's entries' divisor
    (`rings.Rows.slots`): `(lhs, rhs, beside, tables, slots)`."""
    lhs, rhs = (rows_padded(operand, row_axis, multiple) if table is None else operand
                for operand, table in zip(operands, tables, strict=True))
    tables = tuple(
        None if table is None else _row_table(table, operand.shape[row_axis],
                                              axes.whole(table.shape[0], math.lcm(8, block_k))
                                              + (block_k if origin < block_k else 0),
                                              interpret=interpret, family=family, least=block_k)
        for operand, table in zip((lhs, rhs), tables, strict=True))
    slots = tuple(1 if table is None else table.slots for table in tables)
    tables = tuple(None if table is None else table.table for table in tables)
    return lhs, rhs, tuple(rows_padded(operand, row_axis, multiple) for operand in beside), tables, slots


def _tgmm_split(lhs, rhs, group_sizes, shape: tuple, *, tiles: Tiles, out_dtype, multiprocessors: int,
                interpret, prologue, prologue_operands: tuple, prologue_axes: tuple, exact_sums: bool, gather,
                dense: bool, registers: int | None, shared: int | None, origin: int,
                epilogue: tuple = (None, (), ())) -> jax.Array:
    """Dew: `tgmm` at a split tile (`Tiles.splits`, `shape` its groups, depth and width): each group's rows in
    `splits` runs of whole steps from the group's first step (at `origin`, the launch's
    `boundaries.step_origin`), the first and last clipped to its rows, each run a group of its own, its fp32
    partial summed after, then through `epilogue` where given (its function, side operands and their axes:
    `sides.gradient_epilogue`). The operands go as they came, the run's call
    padding them (a padded table and its ungathered operand would meet at two row counts). An exact sum's
    runs sum exactly too, and their partials by IEEE adds in the runs' order: a reassociation of IEEE sums,
    which the exact-sum contract (`templates.product.promoted`) allows, where the tensor cores' truncating
    adds are what it rules out."""
    g, m, n = shape
    finish, epilogue_operands, epilogue_axes = epilogue
    sliced = row_tiles.sliced(group_sizes, tiles.block_k, tiles.splits, origin)
    # A side operand by group follows its group into each of its runs: its value repeated a run each, in
    # the runs' group-major order, so a run's group reads its own group's (`axes.at_group`, modulo the
    # side's groups, as a stacked layer's call numbers them).
    prologue_operands = tuple(
        side if axes.GROUPS not in side_axes
        else jnp.repeat(side, tiles.splits, axis=list(side_axes).index(axes.GROUPS))
        for side, side_axes in zip(prologue_operands, prologue_axes, strict=True))
    # A dense call's runs are whole steps from its first row, so no step holds two runs' rows: read as
    # loaded, as the call's own planning prices them (`grouped_matmul._Mosaic.unstaged`), not rewritten by
    # a role zeroing neighbours no step has (the 4B's up kernel gradient issued far more instructions than
    # cuBLAS's with an extra rewriting warpgroup, its predicated LDSM, PRMT and SEL each step).
    partials = tgmm(
        lhs, rhs, sliced, tiles=dataclasses.replace(tiles, splits=1), out_dtype=jnp.float32,
        multiprocessors=multiprocessors, interpret=interpret, prologue=prologue,
        prologue_operands=prologue_operands, prologue_axes=prologue_axes, exact_sums=exact_sums,
        gather=gather, whole_steps=dense, registers=registers, shared=shared, runs=tiles.splits)
    assert not isinstance(partials, tuple)  # one gradient, no cotangents side by side
    summed = partials.reshape(g, tiles.splits, m, n).sum(axis=1)
    # The epilogue on each group's matrix as a launch's tiles run it (`sides.gradient_epilogue`).
    stored = summed if finish is None else gradient_epilogue(finish, summed, epilogue_operands, epilogue_axes)
    return stored.astype(out_dtype)


def tgmm_row_multiple(tiles: Tiles, family: mosaic.Family, *, unstaged: bool, interpret: bool) -> int:
    """The multiple `tgmm` pads its rows to: 8 where its family's loads past an operand read zeros
    (`bounded_loads`), else whole steps, as where a stage read as loaded (`unstaged`) is an interpreted
    slice's, which clamps."""
    bounds = family.bounded_loads and not (unstaged and interpret)
    return 8 if bounds else math.lcm(8, tiles.block_k)


def tgmm_walked(tiles: Tiles, family: mosaic.Family, *, rows: int, m: int, n: int, groups: int,
                per: int | None, dense: bool, whole_steps: bool, unstaged: bool, interpret: bool,
                group_steps: tuple[int, ...] = ()) -> Walk:
    """`tgmm`'s walk (`pricing.tgmm_walk`) of `groups` outputs `m` by `n` over its `rows` padded as it pads
    them (`tgmm_row_multiple`), each group past the first of `per` starting a step more at most: the walk its
    kernel states, and its planner sizes its ring by (`grouped_matmul.MosaicTgmm._steps`, row 15607)."""
    depth = axes.whole(rows, tgmm_row_multiple(tiles, family, unstaged=unstaged, interpret=interpret))
    return tgmm_walk(tiles, family, rows=m, width=n, depth=depth, called=rows, groups=groups, per=per,
                     bounded=not (dense or whole_steps), group_steps=group_steps)


def tgmm_states_steps(*, dense: bool, tailed: bool, gather: tuple | None) -> bool:
    """Whether `tgmm` states its walk's steps to its schedule, its ring holding no more slots than them
    (`_tgmm_streamed`'s `dense_steps`, `mosaic_sm80._depth`): a dense call's, its last wave unbalanced
    (`tailed`) and no table gathering its rows (`gather`, as `tgmm_gather` states it); else its trips are
    traced and its ring whole. Its planner sizes its ring by the same rule
    (`grouped_matmul.MosaicTgmm._steps`, row 15607)."""
    return dense and not tailed and gather is None


def tgmm_stated(walk, tiles: Tiles, rows: int, runs: int, *, dense: bool, whole_steps: bool, tailed: bool,
                gather: tuple | None) -> int | None:
    """Dew: the steps every `tgmm` tile walks, stated to its schedule (`_tgmm_scheduled`'s `dense_steps`), so
    its walk's trips are known (`mosaic_sm80._Walk.rotates`: its ring's slots constants): a dense call's
    walk's (`tgmm_states_steps`), and a dense call's split's runs' (`whole_steps`, `runs` of them) where its
    `rows` divide into them alike, each run at least its tile's stages, so its ring is whole, as its planner
    sizes a split's runs' (`grouped_matmul.MosaicTgmm._steps`, their trips traced); else None, its trips
    traced (a split's runs' walked as groups of a table ran an A100's 4B key kernel gradient slower at two
    runs than unsplit, row 14427)."""
    if tgmm_states_steps(dense=dense, tailed=tailed, gather=gather):
        return walk.steps
    steps, left = divmod(rows, tiles.block_k)
    if not whole_steps or runs < 2 or tailed or gather is not None or left or steps % runs:
        return None
    return steps // runs if steps // runs >= tiles.stages else None


def rows_unstaged(*, dense: bool, prologue, tabled: bool, formed: bool = False) -> bool:
    """Dew: whether a `tgmm` stage is read as loaded, no consumer or role rewriting it: a dense call's (one
    group, every row: no step holds a neighbouring group's rows, and its rows past the call's are zeros,
    `tgmm`'s padding; its split's runs alike, whole steps from its first row), with no prologue transforming
    it, no table gathering its rows (`tabled`) and no bf16 parts its consumers form of it (`formed`). Its
    step is then its products alone (`_gradient_unrolled`)."""
    return dense and prologue is None and not tabled and not formed


def _pingpong_refused(tiles: Tiles, unstaged: bool) -> None:
    """Dew: `tgmm`'s refusal of a ping-pong tile (`Tiles.pingpong`: its two consumers taking alternate tiles
    whole, one's epilogue under the other's products, cuBLAS's schedule for a GH200's dense kernel gradient)
    but where its stages are read as loaded (`rows_unstaged`): a stage its consumers prepare is each one's
    half of a tile's depth, met at its group's boundaries (`_staged_halves`); the planner's
    `_pingpong_refuses` admits the one it takes."""
    if tiles.pingpong and not unstaged:
        raise ValueError(f"a kernel gradient's ping-pong tile reads its stages as loaded, not {tiles}'s here")


def _gradient_unrolled(family: mosaic.Family, *, unstaged: bool, exact_sums: bool, scaled: bool) -> bool:
    """Dew: whether a `tgmm` walk takes a rotation of its ring a trip (`rings.stepping`, `_unrolled`'s
    reason): where its step is its products, a stage read as loaded (`rows_unstaged`) summed by the tensor
    cores or by its family's persist (`mosaic.Family.sums_in_persist`). Not a stage its consumers zero
    (`_staged_halves`), nor a step's partial summed apart or a window's (`_walked_gradient`), nor a
    step-scaled one (`_unrolled`): wgmma's exact gradient, its windows' ends known at an unrolled rotation's
    slots, spilled at 128 x 128 x 64 (six stages), 128 x 192 x 64 and 64 x 192 x 64 (four),
    dense or grouped, where walked a step a trip it spills none (the GEMM compile gate)."""
    return unstaged and not scaled and (not exact_sums or family.sums_in_persist)


def _whole_stages(slots: dict, mine_depth) -> tuple:
    """Dew: a `tgmm` step's two stages read whole as its products take them: rewritten by its family's own
    role (`mine_depth` None, `boundaries.stage_rewrite`), or a k-major launch's depth rows of the rows' block
    and the cotangent's block read transposed (whole steps of one group, nothing to rewrite)."""
    if mine_depth is None:
        return slots['ring_0'].transpose((1, 0)), slots['ring_1']
    return slots['ring_0'].at[mine_depth], slots['ring_1'].transpose((1, 0))


def _stored_chunks(family: mosaic.Family, summed, store: Callable, place: tuple, epilogue=None,
                   sides_at: Callable | None = None, columns: int | None = None) -> None:
    """Dew: a `tgmm` tile's columns stored as its family reads them out (`chunks`: a register home's whole,
    tensor memory's a chunk at a time, `columns` of them where its epilogue's read-out narrows it,
    `gradient_read_columns`), each at its column (`store(value, place)`), through `epilogue` where given
    (`tgmm`'s), beside its side tiles' same columns where it reads any (`sides_at(start, columns)`,
    `_side_tiles`)."""
    row_start, first_row, stored, column, *ladder = place
    for start_column, (chunk,) in family.chunks((summed,), columns):
        at = column + start_column if start_column else column
        tiles = () if sides_at is None else sides_at(start_column, chunk.shape[1])
        store(chunk if epilogue is None else epilogue(chunk, *tiles),
              (row_start, first_row, stored, at, *ladder))


def _side_tiles(family: mosaic.Family, sides: tuple, wg, origins: dict, group, rows: int,
                awaited: Callable[[Callable[[], None]], None] | None = None) -> Callable:
    """Dew: a consumer's share of a `tgmm` tile's epilogue side tiles (`sides`, each its global ref, axes,
    staging and barrier, `_tgmm_streamed`'s), loaded once at `origins` (its share's depth rows and the tile's
    columns), a side operand by group at the tile's `group` (`mosaic_gpu._side_copies`, as `gmm`'s): each
    chunk's columns of them (`at(start, columns)`), each handed the epilogue as its hook takes it at the
    tile's one group (`axes.by_rows`' `selected`, `Hooks.group_tiles`: a side of the gradient's groups and
    depth rows or columns at its group, a side of its groups alone its value over the tile's rows); copied
    as its walk met the tile where `awaited` takes them so (`mosaic_gpu._SideAwaits.awaited`)."""
    def late() -> None:
        copies, held = _side_copies(sides, origins, group, wg)
        family.loaded(copies, **held)

    if awaited is None:
        late()
    else:
        awaited(late)

    def at(start, width: int) -> tuple:
        columns = {'columns': slice(start, start + width)}
        return tuple(axes.by_rows(family.side_tile(
            smem.at[wg].at[axes.placed(axes.held(side_axes), axes.run_columns(columns, side_axes))],
            axes.held(side_axes)), side_axes, rows, selected=True) for _, side_axes, smem, _ in sides)

    return at


def gradient_read_columns(family: mosaic.Family, tiles: Tiles, dtype, epilogue) -> int | None:
    """Dew: the columns a `tgmm` tile's epilogue reads its accumulator out at (`hooks.read_out`: a
    column-local hook's narrower staging's on tensor memory), the one read-out its pricing, its traced
    epilogue and its register model read (row 17765: a B300's hook run on 64 columns its plan sized at
    32); None, its issuer's own chunk."""
    from .hooks import read_out

    if epilogue is None:
        return None
    part = (tiles.share, tile_columns(tiles, family))
    return read_out(family, part, (jnp.dtype(dtype),), (), tiles.staging, epilogue).columns


def _stored_parts(family: mosaic.Family, parts: tuple, store: Callable, place: tuple, epilogue=None,
                  columns: int | None = None) -> None:
    """Dew: a `tgmm` tile's columns in parts (`column_parts`), each stored from its first column on as its
    part of the tile's sequence of chunks (`stores.staged_chunks`' `within`): its chunks in their turns'
    buffers, waiting as the whole tile's would."""
    row_start, first_row, stored, column, *ladder = place
    total, first = sum(part.shape[1] for part in parts), 0
    for part in parts:
        within = (first, total)
        _stored_chunks(family, part, lambda value, at, within=within: store(value, at, within=within),
                       (row_start, first_row, stored, column + first, *ladder), epilogue, columns=columns)
        first += part.shape[1]


def _tgmm_declared(lhs, rhs, groups, shape: tuple[int, int, int], dtype, k_major: bool):
    """Dew: a `tgmm` launch's output, each group's depth by width, stated as its operands' axes
    (`outputs.output`): its groups its group tables' (`_stacked_groups`, a group a column), its depth `lhs`'s
    and its width `rhs`'s, each where `k_major` lays it, at the sizes the launch computes of them (its
    operands padded past them)."""
    g, m, n = shape
    out_type = outputs.output(dtype, outputs.axis(groups, 1), outputs.axis(lhs, 0 if k_major else 1).sized(m),
                              outputs.axis(rhs, 0 if k_major else 1).sized(n))
    if out_type.shape[0] != g:
        raise ValueError(f"a tgmm's outputs are its {g} groups, not its sizes' {out_type.shape[0]}")
    return out_type


@tuning.lowered_once(('shape', 'tiles', 'out_dtype', 'multiprocessors', 'interpret', 'prologue',
                      'prologue_axes', 'exact_sums', 'walk', 'origin', 'tail', 'k_major', 'unstaged',
                      'registers', 'shared', 'stated', 'beside', 'epilogue', 'formed', 'ranges', 'slots',
                      'scale_loads'))
def _tgmm_streamed(operands: tuple, groups, shape: tuple, *, tiles: Tiles, out_dtype, formed=None,
                   multiprocessors: int, interpret, prologue, prologue_operands: tuple, prologue_axes: tuple,
                   exact_sums: bool, walk, origin: int, tail=None, k_major: bool = False, ranges: int = 1,
                   step_scales=None, mx_scales=None, unstaged: bool = False, registers: int | None = None,
                   shared: int | None = None, stated: int | None = None, beside: Beside | None = None,
                   beside_operands: tuple = (), epilogue: tuple = (None, ()), slots=(1, 1),
                   epilogue_operands: tuple = (), scale_loads=None) -> jax.Array | tuple[jax.Array, ...]:
    """Dew: `tgmm`'s product at a tile `tiles.warpgroups` consumer roles compute, each its depth share by all
    the columns, one MMA a step (two cooperative; ping-pong: a tile whole), on its family's bundle
    (`family_of`), its streams running across the persistent loop's tiles where the family streams so. Each
    consumer reads its depth share of the rows' stage, which it prepares (the prologue, the neighbouring
    groups' rows zeroed), and the whole cotangent's, a column share of which each zeroes, waiting for the
    other's where a group boundary falls in the step; an `unstaged` stage (`rows_unstaged`) is read as loaded,
    prepared by none and met at no boundary. A dense call's balanced last wave (`tail`) walks a tile by
    several programs, the last to arrive adding their fp32 partials and storing it; interpreted, one program
    walks every program's tiles, a balanced tail's ordered (`tail.ordered`). `operands` are padded, then each
    one's gather table (or None); `groups` the groups' tables at `origin`, stacked (`_stacked_groups`);
    `shape` its unpadded rows' and output's extents; `stated`, the steps every tile walks, stated to its
    schedule (`tgmm_stated`: a dense call's, or a split's alike runs'); `beside`, cotangents side by side,
    `beside_operands` past `rhs`; `mx_scales`, block scales its products read; `epilogue`, each tile stored
    through it, `formed` its operands' parts, `slots` its tables' entries' divisors (`tgmm`'s)."""
    lhs, rhs, tables = operands[0], operands[1], tuple(operands[2:])
    family = walked_family(tiles, lhs.dtype if formed is None else jnp.bfloat16)
    roles = launch_roles(tiles, family, rewritten := rewrites(family, k_major, unstaged), TGMM)
    (rows, m, n, g), consumers, block_n, block_k = shape, tiles.warpgroups, tiles.block_n, tiles.block_k
    atom, atoms_each = zeroed_atoms(family, rhs.dtype, block_n, consumers)
    grid, pair, pairs = walk.grid, tiles.cluster, multiprocessors // tiles.cluster  # its planner's walk's
    stepped, read, fixed = stepped_sides(family, prologue_axes, 'rows')
    blocked, scaled = mx_scales is not None, step_scales is not None or mx_scales is not None
    mx_scales = spanned_mx_scales(family, tiles, mx_scales, lhs.dtype, interpret=interpret)  # as read
    typed, besides = jax.tree.map(jax.typeof, tables), len(beside_operands)  # the body's: no traced value
    allocations, parts = _tgmm_allocated(
        family, tiles, operands, (prologue_operands, prologue_axes), out_dtype=out_dtype, m=m, formed=formed,
        interpret=bool(interpret), unstaged=unstaged, k_major=k_major, scaled=step_scales is not None,
        blocked=blocked, plain=not (exact_sums or scaled or tail or beside or epilogue_operands),
        ranges=ranges, epilogue=(epilogue[1], _dtypes_of(epilogue_operands)), scale_loads=scale_loads)
    prefetching = tgmm_prefetches(family, tiles, rows, lhs.dtype, generation.gpu_target(),
                                  dense=bool(stated) and g == 1, prologue=prologue,  # a split's runs none
                                  scaled=scaled, exact_sums=exact_sums, interpret=bool(interpret))

    def body(held, lhs_gmem, rhs_gmem, *refs):
        sizes_gmem, starts_gmem, ends_gmem, blocks_gmem, block_starts_gmem, order_gmem = _group_refs(held)
        table_gmems, beside_gmems, side_gmems, (scale_gmems, mx_gmems), workspace, o_gmems = _tgmm_refs(
            typed, refs, tail=tail, scaled=scaled, blocked=blocked, beside=besides, ranged=(ranges, m))
        streamed = None if scale_loads is not None else scale_gmems  # a ring's, else its epilogue's
        ready = None if tail is None else family.partials_ready((pair, pairs, consumers), bool(interpret))
        schedule = functools.partial(
            _tgmm_scheduled, beside=None if beside is None else (beside, (rhs_gmem, *beside_gmems)),
            groups=(sizes_gmem, blocks_gmem, block_starts_gmem, order_gmem), prologue_axes=prologue_axes,
            operands=(lhs_gmem, rhs_gmem, side_gmems), interpreted=bool(interpret), scale_gmems=streamed,
            table_gmems=table_gmems, dense_steps=stated, mx_gmems=mx_gmems, table_slots=slots, origin=origin,
            k_major=k_major, stepped=stepped, programs=pairs, tiles=tiles, parts=parts, tail=tail, grid=grid)

        def scope(side_smems, side_barriers, fixed_smems, fixed_barriers, parted, windows, *meeting, streams):
            halves, names = (meeting[0] if meeting else None), tuple(allocations.blocks)

            def issue(wg, tile, walk, *, active):
                g_i, depth, _, steps, start, _, _, head = tile
                if tail is not None and not active:
                    return None  # past its program's range: another program walks the tile
                mine_depth = pl.ds(tiles.share_row(wg), tiles.share)
                mine_columns = (wg * atoms_each, atoms_each, atoms_each * consumers > block_n // atom)
                fixed_refs = [smem.at[wg] for smem in fixed_smems]
                # A dense call's one group: rows 0 to its rows, its steps, stated; a split's runs theirs.
                group = ((0, 0, rows, stated, block_k) if stated and g == 1
                         else (head, starts_gmem[g_i], ends_gmem[g_i], steps, block_k))
                if active and not rewritten:  # a rewriting role loads its own (`_role_prologue`)
                    _sides_loaded(family, side_gmems, prologue_axes, fixed, (fixed_smems, fixed_barriers), wg,
                                  depth, g_i)

                hook_of = functools.partial(_hook_of, (prologue, prologue_axes, stepped, fixed, fixed_refs),
                                            side_gmems, read, (head, block_k, origin))
                staged_at = functools.partial(
                    _tgmm_staged, family=family, stages=names, start=start, group=group, halves=halves,
                    mine=(mine_depth, mine_columns), staging=(rewritten, k_major, unstaged), hook_of=hook_of,
                    formed=tuple(buffer.at[wg] for buffer in parted), interpret=bool(interpret))
                scaling = scales_of.scaling(streamed is not None, 1, block_n, 0, mine_depth)
                awaits.issue(walk, wg, tile, active=active)
                return _walked_gradient(family, walk, staged_at, allocations.held, exact_sums,
                                        bool(interpret), scaling, family.summed_window(tiles.block_k),
                                        prefetching=prefetching, blocked=blocked, formed=bool(parted))
            awaits, finish = _tgmm_finishing(
                family, tiles, (side_gmems[len(prologue_operands):], side_smems, side_barriers), m=m,
                o_gmems=o_gmems, partials=None if tail is None else (workspace, ready, pairs), beside=beside,
                epilogue=epilogue, read=gradient_read_columns(family, tiles, out_dtype, epilogue[0]))
            walks = (walk.slots,) if tail is None else (tail.segments, pairs)
            family.persist(streams, walks, schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=allocations.outputs, interpret=bool(interpret),
                           in_flight=family.in_flight, pingpong=tiles.pingpong,
                           unrolled=_gradient_unrolled(family, unstaged=unstaged, exact_sums=exact_sums,
                                                       scaled=scaled),
                           producer=roles.producer, exchanged=allocations.exchanged,
                           chunks=tiles.stated(allocations.outputs, family), whole=allocations.whole,
                           **_summed(family, tiles, exact_sums, allocations.held),
                           **scales_of.persisted(family, windows, scale_gmems, scale_loads, tiles=tiles,
                                                 interpret=bool(interpret), placed=_placed(tiles)),
                           **stage_rewrite(rewritten, family, starts_gmem, ends_gmem, block_k, prologue and (
                               _role_prologue(family, (prologue, prologue_axes, side_gmems),
                                              (fixed_smems, fixed_barriers), (origin, block_k)))))

        family.scoped(scope, *allocations.staged,
                      streams=family.streams(allocations.blocks, tiles.stages, tiles.sharing,
                                             multicast=multicast(tiles, family, allocations.shared),
                                             swizzles=None if blocked or not scaled else scales_of.SWIZZLES,
                                             joined=operand_streams(rewritten),
                                             **_tgmm_gathered(typed, allocations.blocks, interpret, ranges)))

    partials_out, out_type = _tgmm_outputs(lhs, (rhs, *beside_operands), groups, (g, m, n), out_dtype,
                                           k_major, beside, tail, (tiles, family, pair * pairs))
    called = (groups, lhs, rhs, *(table for table in tables if table is not None), *beside_operands,
              *(step_scales or ()), *(mx_scales or ()), *prologue_operands, *epilogue_operands)
    kernel = family.kernel(body, out_type=(*partials_out, *out_type), grid=(1 if interpret else pairs,),
                           grid_names=("programs",), consumers=consumers + roles.rewriting,
                           interpret=interpret, approx_math=APPROX_MATH, name=TGMM, cluster=pair,
                           registers=registers, producer=roles.producer, shared=shared, moves=MOVES,
                           resident=tiles.programs, scalars=1, model_flops=2 * rows * m * n,
                           cost=walk.stated(*called, *partials_out, *out_type, alike=alike(
                               tiles, family, rewriting=rewritten, tail=tail is not None,
                               gradient=rhs.dtype)))
    return kernel(*called)[len(partials_out):] if beside_operands else kernel(*called)[-1]


def _placed(tiles: Tiles) -> Callable:
    """A step-scaled kernel gradient's tiles' scales as its epilogue loads them (`step_scales.persisted`'s
    `placed`, of `gmems` at `_tgmm_scheduled`'s `tile`): its consumer `index`'s share of its depth rows' and
    its columns', a step a row, and its group's first step (whole steps of its rows, `k_major`)."""
    def placed(gmems: tuple, index, tile: tuple) -> tuple:
        _, depth, columns, _, start, _, _, head = tile
        rows = gmems[0].at[:, pl.ds(depth.start + tiles.share_row(index), tiles.share)]
        return rows, gmems[1].at[:, columns], (head + start * tiles.block_k) // tiles.block_k

    return placed


def _hook_of(prologue: tuple, side_gmems, read, at: tuple, step):
    """A kernel gradient's prologue's hook at a `step` (`_tgmm_staged`'s `hook_of`): `prologue`, its
    function, axes, stepped and fixed sides and their staged tiles, a vector of `read` its global memory at
    the step's rows (`at`: its group's first row, a step's rows and their origin); none without one."""
    function, axes_of, stepped, fixed, fixed_refs = prologue
    head, block_k, origin = at
    read_refs = {i: side_gmems[i].at[stepped_rows(head, step, block_k, origin)] for i in read}
    return None if function is None else (function, axes_of, stepped, fixed, fixed_refs, read_refs)


def _stacked_groups(groups: tuple) -> jax.Array | np.ndarray:
    """Dew: `tgmm`'s group tables (`row_tiles.walk_tables`'s) as its launch's one scalar operand `[tables,
    groups]`: a constant of them all XLA keeps as it is, where it makes each constant table that is a
    broadcast or an iota (a batched product's equal groups' sizes, starts and order) a launch of its own
    beside the kernel; on the host where they are (`row_tiles.static`)."""
    xp = np if all(map(row_tiles.static, groups)) else jnp
    return xp.stack([xp.asarray(each, np.int32) for each in groups])


def _group_refs(stacked) -> tuple:
    """Dew: each of `tgmm`'s group tables a row of its stacked operand's ref (`_stacked_groups`)."""
    return tuple(stacked.at[index] for index in range(stacked.shape[0]))


def _tgmm_outputs(lhs, cotangents: tuple, groups, shape: tuple, out_dtype, k_major: bool, beside, tail,
                  workspace: tuple) -> tuple:
    """Dew: a `tgmm` launch's outputs, its kernel's in order: a balanced `tail`'s partials (`_workspace`
    of `workspace`), then each of `cotangents`' gradient, `shape`'s `(groups, depth, width)` at its own
    width (`beside`'s, cotangents side by side), its groups its stacked tables' (`groups`)."""
    count, depth, width = shape
    widths = beside.widths if beside else (width,)
    return _workspace(tail, workspace), tuple(
        _tgmm_declared(lhs, each, groups, (count, depth, each_width), out_dtype, k_major)
        for each, each_width in zip(cotangents, widths, strict=True))


def _tgmm_finishing(family: mosaic.Family, tiles: Tiles, sides: tuple, *, partials, beside: Beside | None,
                    epilogue: tuple, **finished) -> tuple[_SideAwaits, Callable]:
    """Dew: a `tgmm` walk's finish (`mosaic.Family.persist`'s, `_tgmm_finished`) beside its epilogue's side
    tiles' copies (`sides`: their refs, staging and barriers, `mosaic_gpu._SideAwaits`), no cotangents
    `beside`, each a consumer's share of the tile's depth rows by its columns (`_tgmm_side_origins`), staged
    whole: issued as its walk's `issue` meets a tile its program owns and taken as its finish reads them; a
    balanced tail's tile several programs walk (`partials`, its walkers the tile's table entry's first two:
    `tail.Tail.segment`) loaded by the program combining it as it stores the merged tile, as `gmm`'s are
    (row 17896)."""
    gmems, smems, barriers = sides
    read = beside is None
    awaits = _SideAwaits(family, tuple(zip(gmems, epilogue[1], smems, barriers, strict=True)) if read else (),
                         tile_columns(tiles, family), None,
                         at=lambda tile, wg: _tgmm_side_origins(tile, wg, tiles, family),
                         walkers=None if partials is None else (lambda tile: tile[5][:2]))

    def finish(wg, tile: tuple, summed, store, *, active) -> None:
        _tgmm_finished(wg, tile, summed, store, active=active, family=family, tiles=tiles, partials=partials,
                       beside=beside, epilogue=epilogue, sides=sides, awaited=awaits.awaited(active),
                       **finished)

    return awaits, finish


def _tgmm_side_origins(tile: tuple, wg: jax.Array | int, tiles: Tiles, family: mosaic.Family
                       ) -> tuple[dict, jax.Array | int]:
    """Dew: where consumer `wg`'s share of a `tgmm` tile reads its epilogue side tiles (`_side_tiles`'
    `origins`), its share of the tile's depth rows by the tile's columns, and the tile's group."""
    g_i, depth, columns, *_ = tile
    return ({'rows': pl.ds(depth.start + tiles.share_row(wg), tiles.share),
             'columns': pl.ds(columns.start, tile_columns(tiles, family))}, g_i)


def _tgmm_finished(wg, tile: tuple, summed, store, *, active, family: mosaic.Family, tiles: Tiles, m: int,
                   o_gmems: tuple, partials, beside: Beside | None = None, epilogue: tuple = (None, ()),
                   sides: tuple = ((), (), ()), read: int | None = None,
                   awaited: Callable[[Callable[[], None]], None] | None = None) -> None:
    """Dew: consumer `wg`'s share of a `tgmm` tile stored (`mosaic.Family.persist`'s `finish`): at once, or,
    a balanced tail's tile (`partials`: its workspace and readiness flags), its program's partial and the
    other programs' added first (`mosaic.Family.fixed_up`); nothing where its program walks none of it.
    Cotangents side by side (`beside`): a column tile's into its own cotangent's output (`Beside.placed`);
    its columns in parts (`summed` a tuple, `column_parts`: stored once each, no partials nor cotangents
    beside), each at its own columns (`_stored_parts`); every value stored through `epilogue` where given, a
    balanced tail's after its partials are added (`epilogue`, its function and its side operands' axes),
    beside its side tiles (`sides`: their refs, staging and barriers, `_side_tiles`; none beside, taken as
    `awaited` hands them where its walk copied them, or loaded by a tail tile's combiner,
    `_tgmm_finishing`), an empty group's too; each a chunk of `read` columns at a time where its epilogue's
    read-out narrows its issuer's (`gradient_read_columns`)."""
    finish, side_axes = epilogue
    gmems, smems, barriers = sides
    sides = tuple(zip(gmems, side_axes, smems, barriers, strict=True))
    g_i, depth, columns, _, _, gathered, program, _ = tile
    if partials is not None:
        _cleared(family, partials, wg, tiles.cluster, gathered, program)
        if not active:
            return
    place = _tgmm_place(m, depth.start + tiles.share_row(wg), columns.start, tiles)
    if beside is not None:
        beside.placed(lambda out, at: _stored_chunks(
            family, summed, lambda value, there: store(0, value, out.at[g_i], there), at, finish,
            columns=read), place, columns.start // beside.block_n, o_gmems)
        return
    (o_gmem,) = o_gmems
    out_gmem = o_gmem.at[g_i]
    if isinstance(summed, tuple):
        _stored_parts(family, summed, lambda value, at, **within: store(0, value, out_gmem, at, **within),
                      place, finish, columns=read)
        return
    # The tile stored as its family reads it out (`_stored_chunks`: tensor memory's a chunk at a time), its
    # side tiles taken there: copied under its walk where its program owns it, else loaded by the program
    # combining a balanced tail's tile (`awaited`).
    def stored(value) -> None:
        sides_at = None if not sides else _side_tiles(family, sides, wg, *_tgmm_side_origins(
            tile, wg, tiles, family), tiles.share, awaited)
        _stored_chunks(family, value, lambda chunk, at: store(0, chunk, out_gmem, at), place, finish,
                       sides_at, columns=read)

    if partials is None:
        stored(summed)
        return
    (workspace, ready, pairs), (first, gathered, slot, _) = partials, gathered
    cta = mosaic.cluster_index(tiles.cluster)
    held, firsts = tail_of.slots(workspace, cta, wg, pairs)
    family.fixed_up(summed, held, None if ready is None else ready.at[cta, :, wg], program, first, gathered,
                    stored, firsts=firsts, slot=slot, exchange=store.partials)


def _tgmm_allocated(family: mosaic.Family, tiles: Tiles, operands: tuple, prologue: tuple, *, out_dtype,
                    m: int, interpret: bool, unstaged: bool, k_major: bool, plain: bool,
                    scaled: bool, blocked: bool = False, formed: int | None = None,
                    ranges: int = 1, epilogue: tuple = ((), ()), scale_loads=None) -> tuple:
    """Dew: a streamed `tgmm`'s allocations (`tgmm_allocations`) and its cotangent's column parts
    (`parts_staged`, None where staged whole): parts where its stages are read as loaded (`unstaged`) in its
    columns' order and its walk is otherwise `plain` (summed by the tensor cores, unscaled, stored once
    each, no cotangents beside), its operands ungathered. `operands` its rows', cotangent's and gather
    tables, `prologue` its operands and axes; `scaled`, step scales streamed beside, `blocked`, block
    scales; `formed`, its operands' bf16 parts; `ranges`, its rows' column ranges; `epilogue`, its epilogue
    side operands' axes and dtypes; `scale_loads`, its epilogue's step-scale loads (`tgmm`'s)."""
    lhs, rhs, tables = operands[0], operands[1], tuple(operands[2:])
    prologue_operands, prologue_axes = prologue
    parts = parts_staged(family, tiles, rhs.dtype, plain=plain and unstaged and not k_major
                         and all(table is None for table in tables))
    return tgmm_allocations(tiles, family, lhs_dtype=lhs.dtype, rhs_dtype=rhs.dtype,
                            gathered=gathered_of(tables), interpret=interpret, ranges=ranges,
                            prologue_axes=prologue_axes, unstaged=unstaged,
                            prologue_dtypes=_dtypes_of(prologue_operands), out_dtype=out_dtype,
                            k_major=k_major, step_scaled=scaled, block_scaled=blocked,
                            whole=stores_whole(m, tiles.block_m), parts=parts, formed=formed,
                            epilogue_axes=epilogue[0], epilogue_dtypes=epilogue[1],
                            scale_loads=scale_loads), parts


def ragged_rows(m: int, *, prologue, k_major: bool) -> bool:
    """Dew: whether `tgmm` takes a depth `m` (its output's rows) that its tile's rows do not divide, its
    last row tile partial (row 2295: GPT-OSS's 2880 divides by no cooperative wgmma tile's 128 rows, so its
    kernel gradient ran one consumer's 64 x 192 tile, behind Triton's): its depth's loads past the
    rows reading zeros (or padded), each consumer storing only its rows within the depth (`_tgmm_place`),
    in whole multiples of 8 rows a store takes; no prologue (whose side operands follow the depth) and no
    rows-contiguous layout (whose depth is its operands' outer axis, the step-scaled gradient's)."""
    return prologue is None and not k_major and m % TMA_ROWS == 0


def _tgmm_place(m: int, start, column, tiles: Tiles) -> tuple:
    """Dew: where a consumer's share of a kernel gradient's tile from row `start` and `column` is stored
    (`Family.persist`'s `store`): its rows within the depth `m` (`ragged_rows`: a partial last tile's), in
    `stores.store_rows`' ladder of the share's rows down to their least multiple the depth leaves; the share
    whole where the tile divides the depth."""
    share = tiles.share
    if m % tiles.block_m == 0:
        return start, 0, share, column, share
    # The ladder's rungs are powers of two: the least the largest dividing every count it stores.
    least = math.gcd(m, share)
    return start, 0, jnp.clip(m - start, 0, share), column, share, least & -least


def _tables_placed(tables: tuple, refs: tuple) -> tuple:
    """Dew: a `tgmm` kernel's gather tables' references, each operand's (None where it has none), leading
    the rest, and the references after them."""
    placed = []
    for table in tables:
        placed.append(None if table is None else refs[0])
        refs = refs if table is None else refs[1:]
    return tuple(placed), refs


def _tgmm_refs(tables: tuple, refs: tuple, *, tail, scaled: bool, blocked: bool = False,
               beside: int = 0, ranged: tuple = (1, 0)) -> tuple:
    """Dew: a `tgmm` kernel's refs past its rows and cotangent, named: its gather tables' (`_tables_placed`),
    the further cotangents side by side (`beside` of them), its side operands' (the rows' further column
    ranges each at its own columns, `ranged`'s ranges of its width, `ranged_refs`; its epilogue's past its
    prologue's), its scales' (where `scaled`: its step scales' and its block scales', the one its kind,
    `blocked`, the other None), a balanced `tail`'s partials (None without one), and its outputs'."""
    table_gmems, refs = _tables_placed(tables, refs)
    beside_gmems, refs = refs[:beside], refs[beside:]
    side_gmems, o_gmems = list(refs[:-1 - beside]), refs[-1 - beside:]
    side_gmems, workspace = (side_gmems, None) if tail is None else (side_gmems[:-1], side_gmems[-1])
    scale_gmems, side_gmems = scales_of.apart(side_gmems, scaled)
    scales = (None, scale_gmems) if blocked else (scale_gmems, None)
    ranged_gmems = ranged_refs(side_gmems, *ranged, gathered=table_gmems[0] is not None)
    return table_gmems, beside_gmems, ranged_gmems, scales, workspace, o_gmems


def _role_prologue(family: mosaic.Family, hook: tuple, fixed_held: tuple, steps: tuple) -> Callable:
    """Dew: a kernel gradient's prologue as its family's own rewriting role runs it on each step's rows stage
    (`boundaries.stage_rewrite`'s `prologue`: tcgen05's rewriting warpgroup, whose products its consumers do
    not issue), `hook` the prologue, its operands' axes and their refs: its side tiles that follow the steps
    the step's slots of their rings (`sides`' first, `tgmm_allocations`' `ring_{2 + i}`), its vectors along
    the rows read from global memory at the step's rows (its second), and those without rows (its third,
    `stepped_sides`) loaded once a tile, at its first step, into the first of `fixed_held`'s refs and
    barriers; `steps` the steps' origin and rows."""
    prologue, prologue_axes, side_gmems = hook
    stepped, read, fixed = stepped_sides(family, prologue_axes, 'rows')
    refs = [smem.at[0] for smem in fixed_held[0]]
    origin, block_k = steps

    def prepared(tile, index, slots) -> None:
        g_i, depth, _, _, start, _, _, head = tile

        @pl.when(index == 0)
        def _():
            _sides_loaded(family, side_gmems, prologue_axes, fixed, fixed_held, 0, depth, g_i)

        rows = stepped_rows(head, index + start, block_k, origin)
        tiles_of = ({i: slots[f'ring_{2 + at}'] for at, i in enumerate(stepped)}
                    | dict(zip(fixed, refs, strict=True)) | {i: side_gmems[i].at[rows] for i in read})
        stage = slots['ring_0']
        role_rows = min(family.rewriting.role_rows, stage.shape[0])
        for first in range(0, stage.shape[0], role_rows):
            part = pl.ds(first, role_rows)
            _rewritten(family.rewriting, prologue, prologue_axes, stage.at[part], tiles_of, 'rows', part)

    return prepared


def _sides_loaded(family: mosaic.Family, side_gmems: list, prologue_axes: tuple, fixed: tuple, held: tuple,
                  wg, depth, group) -> None:
    """Dew: a kernel gradient tile's fixed side operands (`stepped_sides`' `fixed`) loaded into the `wg`th of
    `held`'s refs, each at the tile's depth and, by group, at its `group`'s (`axes.at_group`), each behind the
    `wg`th of its barrier."""
    smems, barriers = held
    family.loaded([(side_gmems[i].at[axes.named(prologue_axes[i], {'depth': depth} | (
                        axes.at_group(prologue_axes[i], side_gmems[i].shape, group)))], smem.at[wg],
                    barrier.at[wg])
                   for i, smem, barrier in zip(fixed, smems, barriers, strict=True)])


def _tgmm_staged(index, slots, *, family: mosaic.Family, stages: tuple, start, group: tuple, mine: tuple,
                 staging: tuple[bool, bool, bool], hook_of: Callable, halves, formed: tuple = (),
                 interpret: bool = False) -> tuple:
    """Dew: a streamed kernel gradient step's operands (`_walked_gradient`'s `staged`), its step its group's
    the program walks from its first (`start`): its stages whole where rewritten or K-major (`staging`'s
    first two), its rows' stage transposed beside the cotangent's where unstaged, else this consumer's
    halves of its `stages` prepared (`_staged_halves`), the prologue's hook at the step as `hook_of` states
    it, `mine` the consumer's depth and columns; where `formed` holds this consumer's part buffers, the
    prepared stages' bf16 parts (`_formed_stages`)."""
    rewritten, k_major, unstaged = staging
    step = index + start
    if rewritten or k_major:
        return _whole_stages(slots, None if rewritten else mine[0])
    if unstaged:
        # Its cotangent's columns in parts (`column_parts`), a product each, where its stages hold them.
        cotangent = (slots['ring_1'], slots[TAIL]) if TAIL in stages else slots['ring_1']
        return slots['ring_0'].at[:, mine[0]].transpose((1, 0)), cotangent
    staged = _staged_halves(family, [slots[name] for name in stages], (step, *group), mine, hook_of(step),
                            halves)
    if not formed:
        return staged
    return _formed_stages(family, (slots[stages[0]].at[:, mine[0]], slots[stages[1]]), formed, interpret)


def _formed_stages(family: mosaic.Family, stages: tuple, buffers: tuple, interpret: bool) -> tuple:
    """Dew: a step's prepared fp32 stages (this consumer's depth share of the rows', `[rows, share]`, and the
    cotangent's whole) as their bf16 parts (`mosaic_gpu.formed_count`), formed in registers a swizzled row
    of columns at a time (`zeroing_columns`: a few registers whatever the tile's width) and staged into this
    consumer's `buffers` (`[parts, rows, columns]` each, `tgmm_allocations`'), published together; the rows'
    parts read transposed, as the products read them. Each consumer forms the whole cotangent into buffers
    of its own, so neither waits on the other: its step's products are done before its next step forms over
    them (each step summed apart, `_walked_gradient`)."""
    with family.staged_together():
        for stage, buffer in zip(stages, buffers, strict=True):
            width = min(zeroing_columns(family, buffer.dtype), stage.shape[1])
            for column in range(0, stage.shape[1], width):
                columns = pl.ds(column, width)
                held = stage.at[:, columns]
                values = held[...] if interpret or not family.budgets_registers else family.tile_of(held)
                for index, part in enumerate(family.formed(values, buffer.shape[0], interpret)):
                    family.staged(part, buffer.at[index, :, columns])
    rows, cotangent = buffers
    return (tuple(rows.at[index].transpose((1, 0)) for index in range(rows.shape[0])),
            tuple(cotangent.at[index] for index in range(cotangent.shape[0])))


def gathered_of(tables: tuple) -> tuple[bool, ...]:
    """Dew: whether each of a kernel gradient's operands is a table's (`tables`, each its table or None)."""
    return tuple(table is not None for table in tables)


def _tgmm_gathered(tables: tuple, blocks: dict, interpret, ranges: int = 1) -> dict:
    """Dew: a gathered kernel gradient's streams (`family.streams`' arguments, `_gathered`'s for `gmm`): each
    gathered ring (`gathered_rings`: `ring_0` the rows' and their further `ranges`', `ring_1` the
    cotangent's) its producer's gather, or interpreted each of a step's rows its copies
    (`rings.piece_copies`, at no stated swizzle)."""
    names = gathered_rings(gathered_of(tables), ranges)
    if not names:
        return {}
    if interpret:
        return {'copies': {name: blocks[name][0][0] * rings.piece_copies(blocks[name][0], blocks[name][1],
                                                                          None, 1) for name in names}}
    return {'gathered': names}


def _tgmm_scheduled(index, *, groups: tuple, operands: tuple, tail: tail_of.Tail | None, programs: int,
                    grid: tuple, tiles: Tiles, stepped: tuple, prologue_axes: tuple,
                    interpreted: bool, origin: int, k_major: bool = False, scale_gmems=None,
                    mx_gmems=None, table_gmems: tuple = (None, None), table_slots: tuple = (1, 1),
                    dense_steps: int | None = None,
                    beside: tuple | None = None, parts: tuple[int, int] | None = None) -> tuple:
    """Dew: a streamed kernel gradient's tile at the persistent walk's `index` (`mosaic.Family.persist`'s
    schedule): whether its program walks any of its rows, how many steps, its streams' views (step `j` its
    group's `j`-th step of rows from the program's first, at the tile's depth and columns), and its group,
    depth and columns, its group's steps, the program's first of them, its partials' gatherer (`walked`), its
    program and its group's first step's first row (a multiple of `origin`, `boundaries.step_origin`).
    `groups` are the group sizes', block counts', first blocks' and walking order's references, `operands` the
    rows', cotangent's and side operands', and `table_gmems` each operand's gather table (a gathered operand's
    step its rows at the table's entries, `rings.Rows` of one row, each entry's its quotient by that table's
    `table_slots`). A dense call's one group (`dense_steps`,
    its steps) starts at row 0 and walks every tile's steps, stated, so its walk's trips are known
    (`mosaic_sm80._Walk.rotates`: its ring's slots constants), the walk's as priced (`pricing.tgmm_walk`).
    `beside`, cotangents side by side and their refs, the first `rhs`'s: a column tile reads its own's;
    `parts`, the cotangent's columns in parts (`column_parts`), each its own stream's view; `mx_gmems`, the
    operands' block-scale tiles (`tgmm`'s `mx_scales`)."""
    sizes_gmem, blocks_gmem, block_starts_gmem, order_gmem = groups
    lhs_gmem, rhs_gmem, side_gmems = operands
    index = tail_of.ordered(tail, index, programs, interpreted)
    g_i, snaked, start, count, gathered = _segmented(tail, index, programs, grid[0] * grid[1], order_gmem,
                                                     sizes_gmem.shape[0])
    m_i, n_i = tail_of.planar_snake(snaked, grid, 1, tiles.grid_block_n)
    family = walked_family(tiles, lhs_gmem.dtype)
    rows, width = tile_rows(tiles, family), tile_columns(tiles, family)
    # This multiprocessor's rows of its tile (its pair's, `tile_rows`) and the tile's columns, its
    # accumulators' (a pair's both, `tile_columns`).
    depth = pl.ds(m_i * rows + mosaic.cluster_index(tiles.cluster) * tiles.block_m, tiles.block_m)
    columns = pl.ds(n_i * width, width)
    # The program's first step's first row: its group's first step's (`boundaries.step_origin`), whole steps
    # on.
    head = pl.multiple_of(block_starts_gmem[g_i], origin)
    steps = jnp.where(sizes_gmem[g_i] > 0, blocks_gmem[g_i], 0)
    first = head + start * tiles.block_k
    walks = steps if count is None else count
    active = walks > 0
    if dense_steps is not None and count is None:
        # Stated where the walk counts its trips alone: a constant made in the kernel's trace (a
        # `jnp.where` of constants) is a captured array, which the launch reads as a buffer, not a scalar.
        walks = dense_steps

    def at(j):
        return stepped_rows(first, j, tiles.block_k, origin)

    def row_block(j):
        return at(j), 0

    def rows_block(j):
        return 0, at(j)

    def scale_block(j):
        # A step's one row of scales: a rows-contiguous call's steps are whole steps of its rows.
        return first // tiles.block_k + j, 0

    def gathered_rows(table, block, slots):
        return lambda j: rings.Rows(table, first + j * tiles.block_k, (block,), 1, slots=slots)

    # A pair's step: both CTAs' blocks of an operand, each CTA loading its own along the features
    # (`rings.Paired`, as `gmm`'s pair views its operands): their minor axis, a rows-contiguous call's major.
    features = 0 if k_major else 1

    def pair_block(j):
        return rings.Paired(rows_block(j) if k_major else row_block(j), features)

    pair_depth = pl.ds(m_i * rows, rows)
    views: dict[str, tuple[Any, Callable[..., Any]]] = (
             {'ring_0': (lhs_gmem.at[pair_depth] if k_major else lhs_gmem.at[:, pair_depth], pair_block),
              'ring_1': (rhs_gmem.at[columns] if k_major else rhs_gmem.at[:, columns], pair_block)}
             if family.pairs_product else
             {'ring_0': (lhs_gmem.at[depth], rows_block), 'ring_1': (rhs_gmem.at[columns], rows_block)}
             if k_major else
             # A gathered operand's block this program's own, as its view's extent (`depth`, `columns`: a
             # pair's program's half of the pair's rows).
             {name: (gmem.at[:, extent], row_block) if table is None
              else (gmem, gathered_rows(table, extent.start // width_of, slots))
              for name, gmem, table, slots, extent, width_of in zip(
                  ('ring_0', 'ring_1'), (lhs_gmem, rhs_gmem), table_gmems, table_slots, (depth, columns),
                  (tiles.block_m, width), strict=True)})
    if beside is not None:
        # Cotangents side by side (`Beside.stepped`): the column tile's own cotangent's block.
        side_by_side, cotangent_gmems = beside
        views['ring_1'] = side_by_side.stepped(cotangent_gmems, n_i, row_block)
    if parts is not None:
        # The cotangent's columns in parts, each its own stream's (`column_parts`).
        widest, rest = parts
        views['ring_1'] = (rhs_gmem.at[:, pl.ds(columns.start, widest)], row_block)
        views[TAIL] = (rhs_gmem.at[:, pl.ds(columns.start + widest, rest)], row_block)
    if scale_gmems is not None:
        # Its depth rows' scales and its columns', a step's row of each at the tile's (`step_scales`).
        views['row_scales'] = (scale_gmems[0].at[:, depth], scale_block)
        views['column_scales'] = (scale_gmems[1].at[:, columns], scale_block)
    if mx_gmems is not None:
        # Its depth rows' and its columns' block-scale tiles at a step's rows: whole 128-row tiles of each
        # (the tile's), a step's whole tiles of the rows (a group's rows are whole steps, `k_major`).
        # Each CTA loads the scales for its own rows, but both need the scales for every column
        # of the pair's accumulator. The scale rings partition the same row range as ring_0.
        source = pair_depth if family.pairs_product else depth
        views |= block_scale_views(
            mx_gmems[0].at[pl.ds(source.start // SCALE_ROWS, source.size // SCALE_ROWS)],
            mx_gmems[1].at[pl.ds(columns.start // SCALE_ROWS, width // SCALE_ROWS)],
            lambda j: first // tiles.block_k + j, spans=family.scale_spans, paired=family.pairs_product)
    # A gathered range of the rows read at their table's entries as the rows are (`GatheredRange`).
    views = {**views,
             **{f'ring_{2 + position}': (side_gmems[i].ref, gathered_rows(
                 table_gmems[0], (depth.start + side_gmems[i].offset) // tiles.block_m, table_slots[0]))
                if isinstance(side_gmems[i], GatheredRange) else (
                 side_gmems[i].at[axes.placed(prologue_axes[i], {'rows': axes.WHOLE}, depth)],
                 lambda j, side_axes=prologue_axes[i]: axes.placed(side_axes, {'rows': at(j)}, 0))
                for position, i in enumerate(stepped)}}
    tile = (g_i, depth, columns, steps, start, gathered, index[-1], head)
    return active, walks, views, tile


def _segmented(tail: tail_of.Tail | None, index, programs: int, tiles: int, order, groups: int) -> tuple:
    """Dew: a streamed kernel gradient's walk at `index`: its group, its tile's place in the snake, the
    first of the tile's steps the program walks and how many (None: its group's), and its partials'
    gatherer's end (`Tail.segment`). Where nothing balances, a tile a program a round of the programs:
    the groups' tiles longest first (`order`, a group's tiles its steps each) and every other round taken
    by the programs in reverse, so each program's tiles sum to its share of the steps however the rows are
    routed: under qwen3-30b-a3b's gate gradient, groups as skewed as a gamma of CV 0.6 ran behind a
    uniform routing walked group by group in index order, nearer it longest first (row 3614), the alternating
    rounds bringing the slowest program's predicted share nearer an even split. A group's tiles stay a run
    of the walk, so a wave shares its rows in the L2."""
    if tail is not None:
        return 0, *tail.segment(index, programs, tiles)
    (step,) = index
    rounds, place = step // programs, step % programs
    length = jnp.minimum(programs, groups * tiles - rounds * programs)
    walked = rounds * programs + jnp.where(rounds % 2 == 0, place, length - 1 - place)
    return order[walked // tiles], walked % tiles, 0, None, None


def _staged_halves(family: mosaic.Family, stages: list, group: tuple, mine: tuple, hook, halves) -> tuple:
    """Dew: a streamed kernel gradient step's operands for one consumer warpgroup, from its `stages` (the
    rows', the cotangent's, then each side operand's with rows): its depth half of the rows, rewritten by the
    prologue (`hook`: it, its operands' axes, which are stepped and which fixed, the fixed ones' tiles and the
    vectors read from global memory, by operand), and the whole cotangent, the neighbouring groups' rows
    zeroed in its shares of both (`group`: the step, its group's first step's row, the group's first and
    past-last row, its steps, the rows a step takes; `mine`: its depth half, and its first swizzled row of the
    cotangent's, how many, and whether the last consumer's share runs short of them), the other's share
    awaited at `halves` where it zeroed any. Both consumers' MMAs read the whole cotangent stage, so each
    zeroes its share of it and they meet where a group boundary falls in the step, the kernel's one exchange
    between them."""
    rows_stage, cotangent_stage, *side_stages = stages
    mine_depth, (first_atom, atoms_each, short) = mine
    if hook is not None:
        prologue, axes_of, stepped, fixed, fixed_refs, read_refs = hook
        tiles_of = (dict(zip(stepped, side_stages, strict=True)) | dict(zip(fixed, fixed_refs, strict=True))
                    | read_refs)
        _rewritten(family, prologue, axes_of, rows_stage.at[:, mine_depth], tiles_of, 'depth', mine_depth)
    atom = zeroing_columns(family, cotangent_stage.dtype)
    atoms = cotangent_stage.shape[1] // atom
    if family.budgets_registers:
        # Its depth half's swizzled rows, each its own, and its share of the cotangent's, the last consumer's
        # past the stage's end held (`atoms_each` rounds the share up): a thread's few registers a share.
        shares = [(rows_stage.at[:, pl.ds(mine_depth.start + column, atom)], None)
                  for column in range(0, mine_depth.size, atom)]
        # Its share's whole atoms (none of a stage narrower than one), then a ragged stage's last piece the
        # columns left (`zeroed_pieces`: a 160-column stage's 32), its owner's alone (row 18022).
        shares += [(cotangent_stage.at[:, pl.ds((first_atom + j) * atom, atom)],
                    first_atom + j < atoms if short else None) for j in range(atoms_each)
                   if atoms and (not isinstance(first_atom, int) or first_atom + j < atoms)]
        pieces = zeroed_pieces(family, cotangent_stage.dtype, cotangent_stage.shape[1])
        if pieces[-1][1] < atom:
            first, columns = pieces[-1]
            owner = (len(pieces) - 1) // atoms_each * atoms_each
            shares.append((cotangent_stage.at[:, pl.ds(first, columns)], first_atom == owner))
        slab = None
    else:
        # A core holding its values in scratch memory (`Family.budgets_registers` off: a TPU's VMEM, one
        # consumer) zeroes each stage whole, a slab of its layout's rows at a time (`zero_neighbours_of`'s
        # `slab`), no column share's view of it: selected whole, a 512 x 512 x 1024 grouped kernel gradient
        # held its stage past its statement, a slab a column share a quarter of it (row 14327).
        shares, slab = [(rows_stage.at[:, mine_depth], None), (cotangent_stage, None)], functools.partial(
            row_unit, family)
    step, first, start, end, steps, block_k = group
    boundary = zero_neighbours_of(family, shares, step, (first, start, end), steps, block_k,
                                  aligned_skip=halves is None, slab=slab)
    family.published()
    # False: stated bounds filling the steps whole (a dense call's), nothing zeroed and no meeting.
    if halves is not None and boundary is not False:
        pl.when(boundary)(lambda: family.meet(halves))
    return rows_stage.at[:, mine_depth].transpose((1, 0)), cotangent_stage


def _walked_gradient(family: mosaic.Family, walk, staged, held: tuple, exact_sums: bool, interpret: bool,
                     scaling=None, window: int = 1, prefetching: bool = False, blocked: bool = False,
                     formed: bool = False):
    """Dew: a streamed kernel gradient tile's steps (`walk`, a tile's of `mosaic.Family.persist`;
    `staged(index, slots)` their operands), summed into an fp32 tile of `shape`: as the tensor cores add, or
    with `exact_sums` each step's product summed apart and added into the running sum by an IEEE add (a
    tensor core's accumulation truncates each add), times `scaling(index, slots)`'s multiplier where given
    (`tgmm`'s `step_scales`); with a `window` of several steps (`mosaic.Issuer.summed_window`), the
    tensor cores' sum of each window's steps added at its end, the last window's however short. A tile of
    no steps is zero. `held`, its accumulators' shapes as its launch holds them (`Allocations.held`): one,
    or a part of its columns each where its cotangent's are staged in parts (`column_parts`, a product a
    part, the tensor cores adding), the sums then those parts'. `blocked`: each step's products scale its
    blocks by the step's block-scale slots (`mosaic.Issuer.scaled_products`, `tgmm`'s `mx_scales`);
    `formed`, each step's operands its stages' bf16 parts, every term's product (`mosaic.Issuer.issued`) into
    the step's own sum."""
    shape = held[0]
    if exact_sums and family.sums_in_persist:
        # Its persist sums the windows itself (`_summed`): the steps walked plainly.
        exact_sums = False
    if exact_sums and scaling is None and window > 1 and not formed:
        def windowed_step(index, slots, running, accumulators):
            (fresh,) = accumulators
            lhs, rhs = staged(index, slots)
            fresh = family.products(fresh, lhs, rhs)
            # A window's end adds its sum into the running sum and starts the next from zeros: a branch on
            # the step, the warpgroup's tiles not selected elementwise by a scalar.
            return lax.cond(lax.rem(index + 1, window) == 0,
                            lambda: (running + fresh, (family.zeros(shape),)),
                            lambda: (running, (fresh,)))

        running, (fresh,) = walk(windowed_step, family.zeros(shape), held)
        return running + fresh
    if exact_sums:
        def exact_step(index, slots, running, accumulators):
            lhs, rhs = staged(index, slots)
            if formed:
                return running + family.summed(running.shape, lambda acc: family.issued(
                    acc, lhs, rhs, interpret)), accumulators
            scale = None if scaling is None else scaling(index, slots)
            return family.summed_apart(running, lhs, rhs, scale), accumulators

        running, _ = walk(exact_step, family.zeros(shape), ())
        return running

    def step(index, slots, nothing, accumulators, prefetched=None, boundary=None):
        lhs, rhs = staged(index, slots)
        if len(accumulators) > 1:
            # Its cotangent's columns in parts, each part's product into its own accumulator.
            return nothing, tuple(family.products(acc, lhs, part) for acc, part in zip(accumulators, rhs,
                                                                                       strict=True))
        (acc,) = accumulators
        if blocked:
            return nothing, (family.scaled_products(acc, lhs, rhs, (slots['a_scales'], slots['b_scales'])),)
        if boundary is not None:
            acc, following = family.products_across(acc, lhs, rhs, prefetched, boundary)
            return (nothing, (acc,)), following
        return nothing, (family.products(acc, lhs, rhs),)

    # A prefetching walk (`tgmm_prefetches`) reads its next step's first fragments under this step's last
    # product, its staging the same at every step.
    prefetch = {'prefetch': lambda slots: family.first_fragments(*staged(0, slots))} if prefetching else {}
    _, summed = walk(step, None, held, **prefetch)
    return summed if len(summed) > 1 else summed[0]
