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

"""JAX's Pallas Mosaic GPU grouped matmuls for Hopper, vendored: `gmm`, `[rows, depth] x [groups, depth,
width]` over rows sorted by group (with `transpose_rhs`, `[groups, width, depth]`), here, and `tgmm`, each
group's rows transposed times their cotangent rows, `[groups, depth, width]`, in `mosaic_tgmm`, which reads
this module's walk, stores and hooks.

They are `ragged_dot` of `pallas/ops/gpu/ragged_dot_mgpu.py` and `transposed_ragged_dot` of
`pallas/ops/gpu/transposed_ragged_dot_mgpu.py` in the jax-v0.11.2 source tree (tag jax-v0.11.2,
32544801; license header above), which ship as examples: wgmma over pipelined TMA loads, persistent
over the multiprocessors, a planar snake over the output tiles. A tile is a block-aligned row block of
one group, a block two groups share running once for each, and a tile stores only its group's rows, in
a power-of-two ladder of TMA stores. Changed for Dew, each marked `# Dew:`:

- the rows past the routed ones are one more group, whose tiles multiply nothing, so each output there
  is the epilogue of a zero accumulator (zero without one), and a grid slot past the last tile, which
  upstream ran on group 0's matrix and stored nothing of,
  multiplies nothing;
- each writes the output dtype it is asked for (fp32 for a kernel gradient), not the operands';
- `tgmm` zeroes the neighbouring groups' rows of both operands by selection, where upstream
  multiplied one operand by a mask, which kept a neighbour's NaN or infinity (NaN * 0);
- the rows are padded to a multiple of 8, which a TMA descriptor's tiling needs (upstream's examples
  took row counts that were);
- the program count is the device's multiprocessors, where `ragged_dot` fixed an H100 SXM's 132;
- `tgmm`'s shared-memory tiling and swizzle are the warpgroup lowering's inference, as `gmm`'s are
  upstream, where upstream stated them with transforms whose type JAX leaves abstract;
- both take a cooperative tile (`Tiles.warpgroups`: two consumer warpgroups beside a producer, CUTLASS's
  cooperative sm90 schedule, as JAX's `hopper_matmul_mgpu`; `tgmm`'s operand stages stream across its
  persistent loop's tiles), `gmm` a pair of multiprocessors sharing one operand's blocks
  (`Tiles.cluster`), and the template's hooks (`gmm`, `tgmm`).

Each sums exact products of its 16-bit operands in fp32 (wgmma's accumulator) and rounds once to the
output dtype.
"""

import dataclasses
import functools
from collections.abc import Callable, Iterable
from typing import Any, NamedTuple

import jax
from jax import lax, numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew._rime import facts as unit_cost
from dew.nn.kernels import generation, tuning
from dew.nn.kernels.templates import (
    after_walk,
    axes,
    bodies,
    mosaic,
    mosaic_sm100,
    outputs,
    ring_family,
    rings,
    stores,
    swizzling,
    tail as tail_of,
)
from dew.nn.kernels.templates.gemm import (
    Gather,
    packed as packing,
    quantized,
    row_tiles,
    rows_extended,
    scattered,
    sides_extended,
    step_scales as scales_of,
)
from dew.nn.kernels.templates.gemm.allocations import (
    JOINED,
    MATRIX_TAIL,
    Allocations,
    copied_early,
    formed_streams,
    gathered_streams,
    gmm_allocations,
    multicast,
    operand_streams,
    parts_staged,
    side_boxes,
    side_plan,
    stepped_sides,
    stores_whole,
)
from dew.nn.kernels.templates.gemm.beside import (
    Beside,
    BesideRefs,
    matrix_columns,
    rhs_index,
    stored as stored_beside,
)
from dew.nn.kernels.templates.gemm.boundaries import written_back
from dew.nn.kernels.templates.gemm.chained import (
    Chained,
    flag_row,
    flags_declared,
    guarded_walk,
    walked_again,
)
from dew.nn.kernels.templates.gemm.hooks import NO_READ_OUT, lazily_called, read_out
from dew.nn.kernels.templates.gemm.pricing import (
    Walk,
    alike,
    dense_tail,
    family_of,
    fixes_up,
    gmm_walk,
    prefetch_held,
    row_grid,
    tail_workspace,
    tile_columns,
)
from dew.nn.kernels.templates.gemm.row_tiles import TMA_ROWS, output_rows, row_unit
from dew.nn.kernels.templates.gemm.tiling import GMM, GUARDED_GMM, Tiles
from dew.nn.kernels.templates.product import (
    SCALE_DEPTH,
    bf16_part_count,
    block_format,
    formed as formed_of,
    terms,
)
from dew.nn.programs import on_first_read

APPROX_MATH = False
"""Whether a GEMM launch compiles its special functions in the hardware's approximate forms
(`mosaic.Family.kernel`'s `approx_math`): never, a product's prologue and epilogue held to their accurate
forms (`operation_work.ACCURATE_FORMS`, which a fused region's price counts them in, `fused_gemm.priced`)."""

MOVES = True
"""Dew: whether a GEMM launch's schedule may move registers between its roles (`mosaic.Family.kernel`'s
`moves`): asked always, until its register models match ptxas at no move (row 5704: at the entry share ptxas
spilled the wgmma paired forward at 128 x 128 x 64, three stages, a pair, priced 160 against its 176; the
tcgen05 consumers' 112 to 192 against 64 to 112); the register model (`resources.register_model`) still
takes no move where a separate tensor-memory issuer's entry share already reaches the hardware's raise
ceiling."""

CLAIMED = ("tiles",)
"""The grid axis of a launch whose programs claim its tiles, a program a tile (`Tiles.claimed`,
`mosaic.Family.persist`'s `claimed`)."""


def gmm(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array, *, tiles: Tiles, transpose_rhs: bool,
        out_dtype, multiprocessors: int, interpret: bool | plgpu.InterpretGPUParams = False,
        prologue=None, prologue_operands: tuple = (), prologue_axes: tuple = (), epilogue=None,
        epilogue_operands: tuple = (), epilogue_axes: tuple = (), ranges: int = 1,
        out_dtypes: tuple | None = None, dense: bool = False, scale_loads=None,
        paired: jax.Array | None = None, joined: jax.Array | None = None, exact_sums: bool = False,
        transpose_lhs: bool = False, first: jax.Array | None = None,
        scales: jax.Array | None = None, step_scales: tuple | None = None, mx_scales: tuple | None = None,
        gather: jax.Array | Gather | None = None, scatter: jax.Array | None = None, packed_rows: bool = False,
        registers: int | None = None, shared: int | None = None, balanced: bool | tail_of.Tail = True,
        beside: tuple = (), chained: tuple = (), packed_format: str | None = None, out_forms: tuple = ()
        ) -> jax.Array | tuple[jax.Array, ...]:
    """Each group's rows of `lhs` `[rows, depth]` times its matrix of `rhs`, `[groups, depth, width]` or with
    `transpose_rhs` `[groups, width, depth]`: `[rows, width]` in `out_dtype`, unrouted tail rows zeroed. With
    `dense`, one matrix multiplies every row without a grouped schedule. With `paired`, a second matrix of
    `rhs`'s shape multiplies into a second accumulator passed to `epilogue` or returned in `out_dtypes`; with
    `joined`, `lhs @ rhs + joined @ paired` (`_joined_refused`). With `transpose_lhs` (a dense call without a
    prologue), `lhs` is `[depth, rows]`, its blocks read transposed by the products: a product whose rows are
    the call's weight (its swapped orientation, `Tiles.swapped`). With `first`, an int32 scalar, `rhs` is a
    stack of more matrices than `group_sizes` has groups, group `g` reading matrix `first + g` where it lies
    (a banked layer's experts); the grid and the tile table are the groups'. With `scales`, `rhs` is an NVFP4
    matrix's (`formats.NvFp4`), read transposed: its E2M1 codes eight a uint32 in the staged order (`[groups,
    width, depth / 8]`) and `scales` its blocks' E4M3 scales (`[groups, width, depth / 16]`); each step
    decodes its stage exactly into bfloat16 (each code times its block's scale over `bits.NVFP4_OWED`,
    `packed.stage_decoded`), so the product is the rows times those values, the deferred factor the caller's.
    Its depth step is whole 256s and its width tile whole 64s, with no hooks, pair, exact sums, cluster or
    split. With `packed_rows` too, the NVFP4 matrix is `lhs` (`[width, depth / 8]` words, `scales` `[width,
    depth / 16]`), the products' rows, and `rhs` the call's rows (`[1, rows, depth]`, read transposed): a
    decode-sized product swapped (row 5387), each step's rows decoded in registers into the products' left
    operand (`packed.rows_decoded`, `packed.rows_taken`). With `step_scales` (`row_scales` `[depth / 128,
    rows]`, `column_scales` `[groups, depth / 128, width / c]`, fp32), each 128-deep step's exactly summed
    partial is multiplied by its rows' scales and its group's scales of its columns, `c` columns a scale,
    before it is added (`xla_products.step_scaled`: DeepSeek-V3's blockwise FP8, row 4518); its step is 128
    deep, with no hooks, pair, packed matrix or split. With `mx_scales`, an MX product (`_mx_refused`; row
    4519). With `gather` (int32 `[rows]` or a `Gather`, `_row_table`), row `i` is `lhs[gather[i]]`, read where
    it lies by the producer (`gathered.Ring`; interpreted, `Ring.parts`); with `scatter` (a permutation), row
    `i` lands at the outputs' row `scatter[i]`, once (`stores.Scattered`): a mixture of experts' sort and its
    undoing fused into the loads and the stores (row 1376), each refused as `_tables_refused` says. Dew:
    `prologue(tile, *side_tiles)` transforms each `[block_m, block_k]` tile of `lhs` (a cooperative tile's
    consumer, half its rows) in its shared memory stage before the warpgroup MMA reads it; `epilogue(acc,
    *side_tiles)` each fp32 accumulator tile (a cooperative consumer's, half its rows), returning one output
    or a tuple of them (`out_dtypes`). A side operand's dimensions follow the launch axes its `*_axes` entry
    names, 'rows' and 'depth' for the prologue's, 'rows' and 'columns' for the epilogue's, each brought to
    shared memory by TMA. On a family whose products span a pair of multiprocessors
    (`mosaic.Transport.pairs_product`, tcgen05's pair), a tile is the pair's: twice `tiles.block_m` rows by
    twice `tiles.block_n` columns, each multiprocessor storing its own rows. `registers` and `shared` state
    its launch's register model (`mosaic.Family.kernel`'s; `grouped_matmul._Mosaic`'s prices), and `balanced`
    whether its registers hold a balanced last wave's merge (`grouped_matmul._Mosaic.balanced`), its tail
    unbalanced where they do not. With `beside`, further matrices whose products the launch takes with `rhs`'s
    side by side, each its own output (`Beside`: q, k and v's projections, row 6794). With `chained`, `(rows,
    matrix)` products summed with `lhs @ rhs` over their depths end to end, in order (`Chained`: a
    multi-matrix input gradient, row 8282; its overflowing tiles again, `guarded_walk`). An exactly summed
    fp32 product multiplies its operands' bf16 parts, its rows' formed in registers a step (`_formed_matrix`,
    row 16795). `ranges`: `lhs`'s column ranges, each read where it lies (`ranged_refused`)."""
    rhs, formed = _formed_matrix(lhs, rhs, tiles, exact_sums, (transpose_lhs, transpose_rhs), (
        prologue, paired, joined, scales, step_scales, mx_scales, packed_format, packed_rows or None,
        beside or None, chained or None))
    fam = family_of(tiles, dtype := _products_dtype(lhs, {'matrix': rhs}, packed_rows))
    block_n = tile_columns(tiles, fam)
    (k, rows), (matrices, k2, n) = lhs.shape if transpose_lhs else lhs.shape[::-1], rhs.shape
    g, (k2, n) = matrices if group_sizes is None else len(group_sizes), (n, k2) if transpose_rhs else (k2, n)
    side_by_side = Beside.taken((rhs, *beside), tiles, fam, transpose_rhs=transpose_rhs,
                                parts=(prologue, epilogue, paired, joined, scales, step_scales, mx_scales,
                                       gather, scatter, transpose_lhs or None, packed_rows or None))
    n = n if side_by_side is None else side_by_side.width
    linked = Chained.taken(lhs, rhs, chained, tiles, fam, transpose_rhs=transpose_rhs,
                           parts=(prologue, epilogue, paired, joined, scales, step_scales, mx_scales, gather,
                                  scatter, transpose_lhs, packed_rows, first, exact_sums, side_by_side))
    k, k2 = packing.packed_depth(k // ranges, k2, n, rhs, tiles, packed_rows=packed_rows, scales=scales,
                                 packed_format=packed_format, transpose_rhs=transpose_rhs, prologue=prologue,
                                 paired=paired, transpose_lhs=transpose_lhs, lhs=lhs, family=fam, dense=dense)
    if packed_format is None:
        packing.refused(lhs, rhs, scales, tiles, fam, packed_rows=packed_rows, dense=dense,
                        transpose_rhs=transpose_rhs, transpose_lhs=transpose_lhs,
                        hooked=(prologue, epilogue, paired), depth=k2, width=n)
    packed_flag = scales if scales is not None else packed_format
    _gmm_shape_refused(lhs, rhs, tiles, (rows, k, matrices, k2, n), interpret, dtype=dtype, columns=block_n,
                       dense=dense, first=first, paired=paired, transpose_rhs=transpose_rhs,
                       transpose_lhs=transpose_lhs, exact_sums=exact_sums, ranges=ranges,
                       parts=(prologue, packed_flag, step_scales, mx_scales, gather, scatter))
    epilogue, epilogue_axes, epilogue_operands = _joined(
        joined, lhs, paired, (epilogue, epilogue_axes, epilogue_operands), transpose_lhs=transpose_lhs,
        parts=(prologue, packed_flag, step_scales, mx_scales, gather), packed_rows=packed_rows)
    k, rows = k if linked is None else linked.depth, rows if gather is None else gather.shape[0]
    dtypes, forms, aligned = _typed(out_dtypes or (out_dtype,), out_forms, tiles, group_sizes, dense, scatter)
    if 0 in (k, rows):
        return _no_depth_outputs(side_by_side, (rows, n), group_sizes, paired, scatter, dtypes, out_dtypes,
                                 (epilogue, epilogue_operands, epilogue_axes), forms)
    _gmm_forms_refused(tiles, family_of(tiles, dtype), k, n, mx_scales, step_scales,
                       parts=(prologue, epilogue, paired, scales), transpose_rhs=transpose_rhs,
                       transpose_lhs=transpose_lhs, exact_sums=exact_sums)
    walked, unit = _gmm_walked(lhs, gather, scatter, joined, tiles, dtype, transpose_lhs, dense, interpret)
    lhs, gather, gather_slots, scatter, joined, m, extent, held = walked
    table, census = (None, None) if dense else _laid(group_sizes, first, matrices, tiles, fam, lhs,
                                                     (m, g, unit), interpret, gather, (packed_rows, linked))
    step_scales, per = scales_of.walked(step_scales, n, block_n, extent)
    prologue, prologue_operands = _sector_read(fam, prologue, _ranged_sides(
        prologue_operands, prologue_axes, held, ranges, gathered=gather is not None), prologue_axes, 'depth')
    epilogue_operands = sides_extended(epilogue_operands, epilogue_axes, held)
    can_balance = dense and tiles.splits == 1 and not (beside or packed_format) and paired is scales is None
    matrix_bytes = rhs.dtype.itemsize * (1 + len(formed or ()))
    tail = _dense_tail(tiles, dtype, (m, n, k), (lhs.dtype.itemsize, matrix_bytes), multiprocessors,
                       balanced=can_balance and balanced, stored=quantized.stored_bytes(dtypes, forms),
                       plain=prologue is None and not exact_sums)
    walked = row_grid(tiles, fam, m, 0 if dense else g) * -(-n // block_n) * tiles.cluster * tiles.splits
    walk = functools.partial(
        _gmm_mainloop, lhs, rhs, table, (m, n, k, g, census), tiles=tiles, transpose_rhs=transpose_rhs,
        dtypes=dtypes if tiles.splits == 1 else (jnp.dtype(jnp.float32),), interpret=interpret, dense=dense,
        paired=paired, joined=joined, exact_sums=exact_sums, transpose_lhs=transpose_lhs, scales=scales,
        step_scales=step_scales, scale_per=per, mx_scales=mx_scales, gather=gather, scatter=scatter,
        gather_slots=gather_slots, stored=None if scatter is None else rows, packed_rows=packed_rows,
        registers=registers, shared=shared, beside=side_by_side, beside_matrices=beside, chained=linked,
        chained_operands=_chained_walked(chained, tiles, dtype, transpose_lhs, dense, interpret), rows=rows,
        formed=formed, ranges=ranges, packed_format=packed_format, forms=forms, aligned=aligned)
    outs = walk(multiprocessors=launched(fam, multiprocessors, walked, tail), settled=bodies.is_settled(rhs),
                hooks=(prologue, prologue_axes, epilogue, epilogue_axes), tail=tail, scale_loads=scale_loads,
                sides=(prologue_operands, epilogue_operands), flagged=linked is not None or tiles.splits > 1)
    return _gmm_outputs(walk, outs, (tiles, functools.partial(launched, fam, multiprocessors), walked,
                                     linked), dtypes, rows, forms, several=bool(out_dtypes or beside))


def formed_count(rows_dtype, matrix_dtype, exact_sums: bool) -> int | None:
    """Dew: the bf16 parts a `gmm` or `tgmm` multiplies each operand as (`product.formed`): an exactly summed
    fp32 product's (`product.bf16_part_count`'s), as an fp32 product asked above the default precision is
    (`gemm_route.part_counts`), the pairs `product.terms` gives each exact and their sums fp32's, its rows
    read once (`gemm._in_parts`' terms in one walk: row 16795); None for any other product."""
    fp32 = jnp.dtype(jnp.float32)
    if not exact_sums or jnp.dtype(rows_dtype) != fp32 or jnp.dtype(matrix_dtype) != fp32:
        return None
    return bf16_part_count(fp32)


def formed_call(call) -> int | None:
    """Dew: `formed_count` of a launch's call (`grouped_matmul.gmm_call`'s arguments, its rows and matrix; a
    kernel gradient's, `tgmm_call`'s, its rows and cotangent)."""
    return formed_count(call['tokens'].dtype, call.get('kernel', call.get('cotangent')).dtype,
                        bool(call.get('exact_sums')))


def formed_terms(count: int | None) -> int:
    """Dew: the products a step issues a matrix (`product.terms` of `count` parts each; one unformed), which
    its price weighs (`pricing.step_seconds`)."""
    return 1 if count is None else len(terms(count, count))


def formed_on(family: mosaic.Family, parts: tuple) -> bool:
    """Dew: whether `family` forms an fp32 product's bf16 parts (`formed_count`): a GPU's whose consumers
    issue its products, a product's rows' parts from their registers and its matrix's from shared memory
    (warpgroup MMA's register operand A; a kernel gradient's both from shared memory), of no prologue, pair,
    joined rows, scales, packed, side-by-side or chained matrix (`parts`, each None where absent)."""
    return (family.budgets_registers and family.issues_in_consumers and not family.operands_in_registers
            and all(part is None for part in parts))


def _formed_matrix(lhs, rhs, tiles: Tiles, exact_sums: bool, transposed: tuple[bool, bool],
                   parts: tuple) -> tuple:
    """Dew: `gmm`'s matrix as its products read it and its further bf16 parts: an exactly summed fp32
    product's first part and the rest (`formed_count`, formed once), else `rhs` and None; refused but on a
    family that forms them (`formed_on`, of `parts`), of rows as they lie (`transposed`'s first), whole steps
    and column tiles (its fp32 rows' step twice its parts' swizzled tiles, its launch padding the call where
    a partial copy's one tile would take it, `partial_runs`)."""
    count = formed_count(lhs.dtype, rhs.dtype, exact_sums)
    if count is None:
        return rhs, None
    family = family_of(tiles, jnp.bfloat16)
    depth, width = rhs.shape[1:][::-1] if transposed[1] else rhs.shape[1:]
    if (not formed_on(family, parts) or transposed[0] or depth % tiles.block_k
            or width % tile_columns(tiles, family)):
        raise ValueError(f"an fp32 product's bf16 parts form on {family.name}'s registers alone, of rows as "
                         f"they lie, whole steps and column tiles of {tiles} and no prologue, pair, scales, "
                         "packed, side-by-side or chained matrix")
    first, *further = formed_of(rhs, count)
    return first, tuple(further)


def _no_depth_outputs(beside: Beside | None, shape: tuple, group_sizes, paired, scatter, dtypes: tuple,
                      out_dtypes, epilogue: tuple, forms: tuple = ()):
    """`gmm`'s outputs of a call of no depth, which sums nothing, or of no rows, which has no tile, with no
    launch (a walk of no steps has no block of the matrix to view: JAX 0.12 refuses a zero-extent slice; a
    block of no rows none to tile: the interpreter's padding divided by it): each matrix side by side's
    zeros, or its epilogue's value on zero accumulators on whole arrays (its hooks are a tile's elementwise
    arithmetic), its side operands by group read at each row as XLA's program reads them (`axes.at_rows`,
    row 4489), a scattered product's rows where its table says, as its stores put them."""
    rows, n = shape
    if beside is not None:
        return tuple(jnp.zeros((rows, width), dtypes[0]) for width in beside.widths)
    hook, operands, axes_of = epilogue
    zeros = (jnp.zeros((rows, n), jnp.float32),) * (1 if paired is None else 2)
    def read(side, side_axes):
        # A group's value at each row; a run's columns of its flattened runs (`axes.run_axis`); a side held
        # whole the tuple of its entries, as every route hands it (`axes.entries`).
        if any(map(axes.is_whole, side_axes)):
            return axes.entries(side, side_axes)
        if axes.GROUPS in side_axes:
            return axes.at_rows(side, side_axes, group_sizes, rows)
        runs, width = axes.runs_in(side_axes), side.shape[-1]
        start = axes.run_index(side_axes) * (width // runs)
        return side if runs == 1 else jax.lax.slice_in_dim(side, start, start + width // runs, axis=1)

    by_row = tuple(read(side, side_axes) for side, side_axes in zip(operands, axes_of, strict=True))
    values = zeros if hook is None else hook(*zeros, *by_row)
    values = values if isinstance(values, tuple) else (values,)
    values = tuple(value.astype(dtype) for value, dtype in zip(values, dtypes, strict=True))
    outs = quantized.stored_all(scattered(values, scatter), forms)
    return outs if out_dtypes else outs[0]


def _gmm_outputs(walk: Callable, outs: tuple, walked: tuple, dtypes: tuple, rows: int, forms: tuple, *,
                 several: bool) -> jax.Array | tuple:
    """`gmm`'s outputs from its `walk`'s `outs`, each its first `rows` along its own rows
    (`quantized.trimmed`), `walked` its tiles, the programs `launched` a count of tiles walked, its tiles'
    count and its `Chained`: a chained call's flagged tiles walked again (`guarded_walk`), a depth split's
    runs merged (`_split_merged`, its programs one run's share of its walk's); a tuple where the call asks
    `several` (`out_dtypes`, matrices side by side), else its one output."""
    tiles, programs, count, linked = walked
    if linked is not None:
        outs = guarded_walk(walk, outs, tiles, len(linked.depths), programs(count * linked.narrowed))
    if tiles.splits > 1:
        outs = _split_merged(walk, outs, tiles, programs(count // tiles.splits), dtypes)
    trimmed = quantized.trimmed(tuple(outs), forms, rows)
    return trimmed if several else trimmed[0]


def _split_merged(walk: Callable, outs: tuple, tiles: Tiles, programs: int, dtypes: tuple) -> tuple:
    """Dew: a depth split's outputs from its flagged walk's `outs` (its runs' fp32 partials, then each run's
    flags of its tiles' shares, `flags_declared`): the partials summed in their order, each entry not finite
    there its tile's serial walk's, rounded once to each of `dtypes`. A run's partial can overflow where the
    serial walk's running sum does not (exact products +2^127, 0, -2^127, -2^127 in four steps, two runs:
    the split's -inf, the serial walk's -2^127, row 13740), and so can the merge of finite partials, so each
    tile some run flagged (`_finished`: a superset of those whose merge can overflow) is walked again unsplit
    (`walk` at `tiles` of one run and `programs`, its flagged tiles alone, `when`), and a finite merged entry
    kept (the serial walk can overflow where the split does not: 2^127, then 2^127, then -2^127). The replay
    is a launch whatever the flags (`chained.walked_again`)."""
    partials, flags = outs
    merged = functools.reduce(jnp.add, tuple(partials))
    unsplit = dataclasses.replace(tiles, splits=1)
    serial = walked_again(walk, merged, jnp.max(flags, axis=0), unsplit, programs)
    merged = jnp.where(jnp.isfinite(merged), merged, serial)
    return tuple(merged.astype(dtype) for dtype in dtypes)


def _joined(joined, lhs, paired, epilogue: tuple, *, parts: tuple, transpose_lhs: bool,
            packed_rows: bool) -> tuple:
    """Dew: `gmm`'s `epilogue` (the hook, its axes and side operands) as a call with `joined` rows runs it:
    refused but as `_joined_refused` takes them, with no epilogue of its own, its two sums added at the
    finish (`joined_sum`); the call's own where it joins none."""
    if joined is None:
        return epilogue
    _joined_refused(joined, lhs, paired, parts=(*parts, epilogue[0]), transpose_lhs=transpose_lhs,
                    packed_rows=packed_rows)
    return joined_sum, (), ()


def joined_sum(acc, paired_acc):
    """Dew: a joined pair's finish (`gmm`'s `joined`): its two fp32 accumulators added, once."""
    return acc + paired_acc


def _joined_refused(joined, lhs, paired, *, parts: tuple, transpose_lhs: bool, packed_rows: bool) -> None:
    """Dew: `gmm`'s refusal of `joined` rows but a pair's (`paired`) of `lhs`'s shape and dtype, with no
    prologue, scales, step or block scales, gather or epilogue (`parts`, in that order), transposed or packed
    rows.
    Joined, each step multiplies `lhs`'s block by `rhs`'s and `joined`'s by `paired`'s, each into its own
    accumulator, the two added at the finish and rounded once (`joined_sum`): no partial of one product
    meets the other's before either is whole, so each sum stays as finite as the product's alone, and
    each product's promotion window is its own: a paired product's input gradient, the
    gate's and the up projection's cotangents through their matrices, one launch (row 6783)."""

    if joined is None:
        return
    if paired is None or joined.shape != lhs.shape or joined.dtype != lhs.dtype:
        raise ValueError(f"joined rows are a pair's, of the rows' shape and dtype: {joined.shape} "
                         f"{joined.dtype} beside {lhs.shape} {lhs.dtype}, paired {paired is not None}")
    if any(part is not None for part in parts) or transpose_lhs or packed_rows:
        raise ValueError("joined rows take no prologue, scales, gather, epilogue, transposed or packed rows")


def _dense_tail(tiles: Tiles, dtype, extents: tuple, itemsizes: tuple, multiprocessors: int, *,
                balanced: bool | tail_of.Tail, stored: float, gradient: bool = False, plain: bool = False):
    """Dew: a dense `gmm` or `tgmm` (`gradient`) launch's last wave balanced over the programs
    (`pricing.dense_tail`, its `extents` as called), reusing the planner's `Tail` when passed so planner and
    emitter make one decision (row 11945); else `stored` its outputs' bytes an element
    (`quantized.stored_bytes`), `plain` as `pricing.dense_tail`'s (a product no prologue forms, its sums the
    tensor cores', as the planner's `grouped_matmul._Mosaic._tail_plan` states it). A tile whose scale rings
    hold a span of steps a slot balances none: a balanced tail parts a tile's steps between programs."""
    if isinstance(balanced, tail_of.Tail):
        if not fixes_up(tiles, dtype) or tiles.scale_span > 1:
            # A ping-pong tile's consumers each finish their own tiles: no program adds another's partial of
            # a tile there (`pricing.fixes_up`).
            raise ValueError(f"a balanced tail is a tile's whose programs fix it up, its steps unspanned, "
                             f"not {tiles}'s")
        return balanced
    if not balanced or tiles.scale_span > 1:
        return None
    quote = dense_tail(tiles, dtype, extents, itemsizes, generation.gpu_target(), multiprocessors,
                       stored=stored, dense=True, gradient=gradient, plain=plain)
    return None if quote is None else quote.tail


def split_runs(steps: int, splits: int) -> bool:
    """Dew: whether `steps` split into `splits` runs of a share each (the last's the rest, `_gmm_scheduled`)
    leaves every run some steps."""
    return (splits - 1) * -(-steps // splits) < steps


def launched(family: mosaic.Family, multiprocessors: int, walked: int,
             tail: tail_of.Tail | None = None) -> int:
    """Dew: the programs a launch walking `walked` tiles runs: the `multiprocessors` its residency holds at
    once, persistent, where its family streams across a program's tiles (a producer's ring loading the next
    tile's steps under the last one's stores) or a balanced tail splits its last wave (`tail`); a program a
    tile where each walk scopes its streams apart (`mosaic.Family.walks_scoped`: cp.async's pipeline,
    filled and drained a tile), which the block scheduler starts in the walk's order as multiprocessors free
    up. A static persistent walk's programs drift apart over many rounds, where the scheduler keeps the
    running tiles a window of the walk's order: on an A100, a program a tile ran faster than the persistent
    walk on Mixtral-8x7B's down and DeepSeek-V3's gate input gradients, Mixtral's and Qwen3-30B-A3B's gate
    forwards, four grouped kernel gradients and Qwen3-32B's gate_up input gradient (a 51200-deep walk), and
    alike on three shorter dense rows, the outputs bitwise equal. A persistent walk of fewer tiles than its
    residency holds programs launches a program a tile, no more: its idle programs, resident beside the
    walking ones, ran a GH200's 32 x 768 -> 3072 product's 48 tiles at three programs a multiprocessor far
    behind 132 programs (row 14225)."""
    if tail is not None:
        return multiprocessors
    return min(multiprocessors, max(walked, 1)) if not family.walks_scoped else max(walked, 1)


def _grid(tiles: Tiles, walk, pairs: int) -> dict:
    """A persistent launch's grid and its axis names: a wave of `pairs` programs walking its tiles in a fixed
    order; or, claimed (`Tiles.claimed`), a program a tile along `CLAIMED`, its issuing warpgroup claiming
    them (`mosaic_sm100.CLAIMING`)."""
    if tiles.claimed:
        return {'grid': (tiles.splits * walk.grid[0] * walk.grid[1],), 'grid_names': CLAIMED}
    return {'grid': (pairs,), 'grid_names': ("programs",)}


def _persisted(tiles: Tiles) -> dict:
    """What a launch's `persist` takes of its tile's schedule: its claims (`Tiles.claimed`, its tiles along
    `CLAIMED`) or its consumers' alternating tiles (`Tiles.pingpong`), neither else."""
    if tiles.claimed:
        return {'claimed': CLAIMED}
    return {'pingpong': True} if tiles.pingpong else {}


class _SideAwaits:
    """A walk's epilogue side tiles (a `gmm`'s or a `tgmm`'s) copied before each tile's products are awaited
    and awaited as its epilogue reads them (`Family.loading`), their latency under its products, where
    `early` (`allocations.copied_early`): staged whole (a tile's `columns` at once at its read-out `read`,
    `allocations.side_plan`), in the role that finishes the tile, whose last tile's finish has read its
    staging before the next tile's copies refill it. A family whose tiles finish one after another (one
    accumulator turn) in the consumer that issues their products (`Family.issues_in_consumers`) issues them
    ahead of its products; tcgen05's epilogue, whose product warp issues its tiles apart from it, issues them
    before it awaits the tile's products (`persistent.PersistentWalk.finishing`: its walk awaits them), at
    one turn as at two. A tile its program owns (`owned`) copies early: every tile of a walk with no balanced
    tail, and of one with a tail the tiles of its whole waves and any tail tile one program walks whole
    (`tail.Tail.segment`: its walkers `first` to `gathered`, one program); a tail tile several programs walk,
    whose combiner is whichever arrives last, is loaded as it finishes by the one that combines it, at once
    after the others' partials (`awaited`). Each tile's await passes from its `issue` to its `finish`: every
    family's walk traces a consumer's tile's finish right after its issue (`persistent.consumed`), so the
    await a finish takes is its own tile's."""

    def __init__(self, family: mosaic.Family, sides: tuple, columns: int, read: int | None, *,
                 at: Callable[[tuple, jax.Array | int], tuple[dict, jax.Array | int]],
                 walkers: Callable[[tuple], tuple[jax.Array, jax.Array]] | None = None):
        plan = side_plan(family, columns, read, tuple(side_axes for _, side_axes, _, _ in sides))
        early = bool(sides) and copied_early(family, whole=plan.whole)
        self.family, self.sides, self.early, self.at, self.walkers = family, sides, early, at, walkers
        self.waits: list = []

    def owned(self, tile: tuple) -> tuple[jax.Array | bool, jax.Array | bool]:
        """Whether `tile` one program walks, and whether several do (no `not`: a warp's lowering takes
        none), from its walkers where its walk states them (`walkers`: a balanced tail's,
        `tail.Tail.segment`'s first and exclusive end); a tile of a walk stating none its program's alone."""
        if self.walkers is None:
            return True, False
        first, gathered = self.walkers(tile)
        return gathered - first == 1, gathered - first > 1

    def issue(self, walk, wg, tile: tuple, *, active: bool) -> None:
        """An active tile's side copies for consumer `wg` at its side tiles' origins and group (`at`),
        issued now where `early`, the role walking it (`walk`, a `persistent.PersistentWalk`) finishes it,
        and its program owns it (`owned`)."""
        if active and self.early and walk.finishing:
            copies, held = _side_copies(self.family, self.sides, *self.at(tile, wg), wg)
            owned, shared = self.owned(tile)
            self.waits.append((self.family.loading(copies, **held, issued=owned), owned, shared))

    def awaited(self, active: bool) -> Callable[[Callable[[], None]], None] | None:
        """How an active tile's finish takes its side tiles (`_finished`'s `awaited`): its own tile's copies
        awaited where its program owns it, else loaded there (`late`); None where none were issued, the
        finish loading them itself."""
        if not (active and self.waits):
            return None
        wait, owned, shared = self.waits.pop()

        def taken(late: Callable[[], None]) -> None:
            if owned is True:
                wait()
                return
            pl.when(owned)(wait)
            pl.when(shared)(late)

        return taken


def _gmm_side_awaits(family: mosaic.Family, sides: tuple, tiles: Tiles, part: tuple, read: int | None, g: int,
                     *, tailed: bool) -> _SideAwaits:
    """A `gmm` walk's epilogue side tiles' copies (`_SideAwaits`), each at a consumer's share of its tile
    (`_side_origins`), a balanced tail's tile's walkers its fifth entry's first two (`tail.Tail.segment`)."""
    return _SideAwaits(family, sides, part[1], read, at=lambda tile, wg: _side_origins(
        tile, part=part, share_row=tiles.share_row(wg), g=g),
        walkers=(lambda tile: tile[4][:2]) if tailed else None)


@tuning.lowered_once(('shape', 'tiles', 'transpose_rhs', 'dtypes', 'multiprocessors', 'interpret', 'hooks',
                      'dense', 'tail', 'exact_sums', 'transpose_lhs', 'scale_per', 'stored', 'packed_rows',
                      'registers', 'shared', 'beside', 'chained', 'flagged', 'packed_format', 'forms',
                      'rows', 'settled', 'ranges', 'gather_slots', 'aligned', 'scale_loads'))
def _gmm_mainloop(lhs, rhs, table, shape: tuple, *, tiles: Tiles, transpose_rhs: bool, dtypes: tuple,
                  multiprocessors: int, interpret, hooks: tuple, sides: tuple, dense: bool = False,
                  transpose_lhs: bool = False, paired: jax.Array | None = None, formed: tuple | None = None,
                  joined: jax.Array | None = None, tail=None, exact_sums: bool = False, ranges: int = 1,
                  scales: jax.Array | None = None, step_scales: tuple | None = None, scale_per: int = 1,
                  stored: int | None = None, packed_rows: bool = False, registers: int | None = None,
                  mx_scales: tuple | None = None, gather=None, gather_slots=1, scatter=None,
                  shared: int | None = None, beside: "Beside | None" = None, beside_matrices: tuple = (),
                  when=None, into=None, chained=None, chained_operands: tuple = (), flagged: bool = False,
                  settled: bool = False, packed_format: str | None = None, forms: tuple = (),
                  rows: int | None = None, aligned: bool = False, scale_loads=None) -> tuple:
    """Dew: `gmm` on its family's bundle (`family_of`), owning the operands' streams, staging and stores
    (`Family.persist`): `tiles.warpgroups` consumers, each its rows' share, one MMA a step, its prologue its
    share of the rows' slot, its epilogue its share of each side tile and window's scales
    (`step_scales.persisted`). `lhs` padded, `table` `tile_groups`' at the pair's rows; a pair shares its
    matrix block or products (`_gmm_views`); a `paired` matrix (or `joined` rows) a second accumulator;
    `formed` parts into the first; a balanced `tail` its last wave; `chained`, a replay's."""
    family = family_of(tiles, _products_dtype(lhs, {'matrix': rhs}, packed_rows))
    dtype, decode = lhs.dtype, packed_format or packing.decode_of(lhs.dtype, rhs.dtype)
    (prologue, prologue_axes, epilogue, epilogue_axes), (prologue_operands, epilogue_operands) = hooks, sides
    (m, n, k, g, _), block_m, block_n = shape, tiles.block_m, tile_columns(tiles, family)
    consumers, pair, part = tiles.warpgroups, tiles.cluster, (tiles.share, block_n)
    pairs, (stepped, read, fixed) = multiprocessors // pair, stepped_sides(family, prologue_axes, 'depth')
    rewritten, bounded = prologue_rewritten(family, prologue), None if when is None else chained
    plain = (tail, scales if scales is not None else packed_format, mx_scales, gather, chained, when)
    reads = _ahead(settled, tiles, family, interpret, dense=dense, parts=plain)
    _, rewriting, _, _, producer = launch_roles(tiles, family, rewritten)
    reading = read_out(family, part, dtypes, forms, tiles.staging, epilogue)
    allocations, (matrices, streamed, products) = _gmm_allocated(
        tiles, family, (lhs, rhs, paired, scales, step_scales, mx_scales, gather), hooks, sides, dtypes,
        transpose_rhs=transpose_rhs, packed_rows=packed_rows, transpose_lhs=transpose_lhs, ranges=ranges,
        interpret=bool(interpret), joined=joined, packed_format=packed_format, bounded=bounded, formed=formed,
        stores=(m, block_m * pair, dense or aligned, scatter is not None), read=reading.columns,
        forms=forms, plain=not exact_sums and all(each is None for each in (tail, beside, chained, scatter)),
        scale_loads=scale_loads)
    walk = _walk(tiles, family, shape, rows, table, lhs, joined, gather, rhs, paired, formed, beside_matrices)
    tables, guarded = _body_reads((step_scales, mx_scales, gather, scatter, formed), when, into, flagged)
    def body(*gmems):
        (table_gmem, lhs_gmem, matrix_gmems), (scale_gmems, mx_gmems, gather_gmem), refs = _gmm_refs(
            gmems, tables[:4], (len(streamed), len(prologue_axes), len(epilogue_axes)), dense=dense,
            beside=beside, tail=tail, interpret=bool(interpret), chained=chained, guarded=guarded)
        prologue_gmems, side_gmems, workspace, out, (chained_gmems, when_gmem, flags_gmem) = refs
        prologue_gmems = ranged_refs(prologue_gmems, ranges, k, gathered=tables[2] is not None)
        ready = None if tail is None else family.partials_ready((pair, pairs, consumers), bool(interpret))
        schedule = functools.partial(
            _gmm_scheduled, table_gmem=table_gmem, lhs_gmem=lhs_gmem, splits=tiles.splits, grid=walk.grid,
            matrix_gmems=dict(zip(streamed, matrix_gmems, strict=True)), prologue_gmems=prologue_gmems,
            shape=(m, walk.steps, g), tiles=tiles, dense=dense, tail=tail, programs=pairs,
            transpose_rhs=transpose_rhs, axes_of={i: prologue_axes[i] for i in stepped}, traced=exact_sums,
            interpreted=bool(interpret), transpose_lhs=transpose_lhs, packed_rows=packed_rows,
            scale_gmems=scale_gmems, scale_per=scale_per, mx_gmems=mx_gmems, gather_gmem=gather_gmem,
            gather_slots=gather_slots, when_gmem=when_gmem, chained_gmems=chained_gmems, bounded=bounded,
            packed_format=packed_format, parts=allocations.parts)
        stepped_at = functools.partial(
            _gmm_stepped_at, family=family, tiles=tiles, dtype=dtype, prologue=(prologue, prologue_axes),
            matrices=matrices, transpose=(transpose_lhs, transpose_rhs), interpret=bool(interpret),
            mx=tables[1] is not None, packed_rows=packed_rows, packed_format=packed_format, dense=dense,
            chosen=bounded, scaled=(tables[0] is not None, scale_per, block_n), exact_sums=exact_sums,
            held=prefetch_held(tiles, k, dtype, generation.gpu_target()), formed=tables[4])
        def scope(side_smems, side_barriers, fixed_smems, fixed_barriers, decoded, windows, *, streams):
            sides = tuple(zip(side_gmems, epilogue_axes, side_smems, side_barriers, strict=True))
            awaits = _gmm_side_awaits(family, sides, tiles, part, reading.columns, g, tailed=tail is not None)
            def issue(wg, tile, walk, *, active):
                group, row_start, *_ = tile
                if tail is not None and not active:
                    return None  # past its program's range: another program walks the tile
                fixed_refs = [smem.at[wg] for smem in fixed_smems]
                if active and not rewritten:
                    _fixed_loaded(family, prologue_gmems, prologue_axes, fixed, fixed_refs, fixed_barriers,
                                  wg=wg, rows=pl.ds(row_start, block_m))
                awaits.issue(walk, wg, tile, active=active)
                step, prefetch = stepped_at(wg, tile, fixed_tiles=dict(zip(fixed, fixed_refs, strict=True)),
                    read_tiles=_reads(prologue_gmems, prologue_axes, read, group, g),
                    decoded=packing.decoding(decoded, tiles, wg, bool(interpret), weight_fmt=decode))
                return _walked_products(family, walk, step, allocations.held, exact_sums, prefetch)
            def finish(wg, tile, accs, store, *, active):
                _cleared(family, None if tail is None else (workspace, ready, pairs), wg, pair, *tile[4:6])
                if (tail is not None or guarded[0]) and not active:
                    return  # another program's tile, or one a bounded walk's flags name not (`guarded_walk`)
                finished = functools.partial(
                    _gmm_finished, accs, wg=wg, store=store, family=family, part=part,
                    share_row=tiles.share_row(wg), m=m, g=g, dense=dense, row_tile=block_m * pair,
                    whole=allocations.whole or (dense and any(form is not None and form.transposed
                                                              for form in forms)),
                    reading=reading, epilogue=epilogue, flags=(flags_gmem, pair, tiles.sharing, tiles.splits),
                    sides=sides, awaited=awaits.awaited(active),
                    partials=None if tail is None else (workspace, ready, pairs), parts=allocations.parts)
                stored_beside(finished, tile, out, beside)
            walks = (tiles.splits * walk.grid[0] * walk.grid[1],) if tail is None else (tail.segments, pairs)
            family.persist(streams, walks, schedule, issue, finish, consumers=consumers, settled=reads,
                           axis="programs", outputs=allocations.outputs, interpret=bool(interpret),
                           in_flight=family.in_flight, unrolled=_unrolled(prologue, packed_rows, exact_sums),
                           **_summed(family, tiles, exact_sums, allocations.held), producer=producer,
                           **scales_of.persisted(family, windows, scale_gmems, allocations.scale_loads,
                                                 tiles=tiles, per=scale_per, interpret=bool(interpret)),
                           whole=allocations.whole, **_persisted(tiles),
                           chunks=tiles.stated(allocations.outputs, family), exchanged=allocations.exchanged,
                           **_prologue_rewrite(rewritten, family, prologue, (prologue_axes, prologue_gmems),
                                               (stepped, read, fixed), (fixed_smems, fixed_barriers), g))
        family.scoped(scope, *allocations.staged, streams=family.streams(
            allocations.blocks, tiles.stages, tiles.sharing, joined=operand_streams(rewritten),
            multicast=multicast(tiles, family, allocations.shared),
            swizzles=None if tables[0] is None else scales_of.SWIZZLES,
            **_gathered(tables[2], tiles, dtype, interpret, ranges)))
    out_type = (*_workspace(tail, (tiles, family, pair * pairs)), *(() if into is not None else (*_declared(
        lhs, rhs, gather, (m, n, stored), tiles.splits, dtypes, transpose_lhs, transpose_rhs, beside,
        beside_matrices, forms), *((flags_declared(walk.grid, tiles),) if flagged else ()))))
    mx_scales = spanned_mx_scales(family, tiles, mx_scales, rhs.dtype)
    operands = _gmm_operands(lhs, (rhs, *(formed or ())), paired, scales, step_scales, mx_scales, gather,
                             scatter, joined, beside_matrices, (chained_operands, when, into))
    called = (*(operands if dense else (table, *operands)), *prologue_operands, *epilogue_operands)
    kernel = family.kernel(body, out_type=out_type, **_grid(tiles, walk, pairs),
                           consumers=consumers + rewriting, producer=producer, resident=tiles.programs,
                           interpret=interpret, approx_math=APPROX_MATH, cluster=pair, registers=registers,
                           scalars=0 if dense else 1, **_named(when, reads, called, rhs),
                           model_flops=0 if when is not None else 2 * (rows or m) * n * k * products,
                           cost=_stated(walk, called, out_type, when, table, (family, rewriting, tail)),
                           **_prefetched(tiles, walk.grid, k, transpose_rhs, interpret, dense=dense,
                                         parts=plain, beside=beside), shared=shared, moves=MOVES)
    return kernel(*called)[1:] if tail is not None else kernel(*called)


def _typed(dtypes: tuple, out_forms: tuple, tiles: Tiles, group_sizes, dense: bool, scatter) -> tuple:
    """Dew: `gmm`'s outputs' dtypes and forms (`quantized.typed_outputs`), and whether its tiles' shares store
    their whole rows as a dense call's do: a grouped call's, unscattered, whose groups are whole tiles
    (`row_tiles.whole_tiles`: a vmapped batch's groups of its sequence's length), its outputs in forms too."""
    row_tile = tiles.block_m * tiles.cluster
    aligned = not dense and scatter is None and row_tiles.whole_tiles(group_sizes, row_tile)
    return (*quantized.typed_outputs(dtypes, out_forms, tiles, whole=dense or aligned,
                                     scattered=scatter is not None), aligned)


def _walk(tiles: Tiles, family, shape: tuple, rows: int | None, table, lhs, joined, gather, rhs, paired,
          formed: tuple | None, beside: tuple) -> Walk:
    """Dew: `gmm`'s walk (`pricing.gmm_walk`) of a call of `shape` (`[m, n, k, groups, census]`, `rows` its
    called rows) over its `table`, a dense call's none: where `gmm` states its groups' census (its sizes the
    host's as it traces, `row_tiles.census`, whatever its table), its statement's work (rows 17902, 17903),
    less the bytes of its operands that census reads none of: of its rows `lhs` and `joined` (a call
    gathering them at `gather`, none: its table's rows the gather's slots, not its rows'), those past every
    routed tile's window (a pair's last tile reads its whole window, past its routed
    rows), and of its banks (`rhs`, a `paired` one, its `formed` parts and the matrices `beside` it, each a
    matrix a group), those of no routed group (row 17904)."""
    m, n, k, g, census = shape
    walk = gmm_walk(tiles, family, rows=m, called=rows, width=n, depth=k, groups=None if table is None else g,
                    stated=census)
    if census is None:
        return walk
    read = () if gather is not None else ((lhs, census.rows_reached), *(() if joined is None else (
        (joined, census.reached),)))
    banks = tuple(each for each in (rhs, paired, *(formed or ()), *beside) if each is not None)
    return dataclasses.replace(walk, unread=sum(
        row_tiles.unread_fraction(each.shape[0], reached) * unit_cost.stored(each)
        for each, reached in read) + sum(
        census.unread_matrices(bank.shape[0]) * unit_cost.stored(bank) for bank in banks))


def _laid(group_sizes, first, matrices: int, tiles: Tiles, family: mosaic.Family, lhs, shape: tuple,
          interpret, gather, flags: tuple) -> tuple:
    """Dew: a grouped `gmm`'s tile table (`row_tiles.grouped_table`) over its `shape` (`[m, groups,
    unit]`) and its stated groups' census (`row_tiles.census`: its table where its host lays it, else laid
    relative to a traced stack layer's first matrix), each tile's window as `_gmm_scheduled` reads it:
    within its rows `lhs` where its family's loads may not read past them (`windowed`), its rows read at
    the rung holding a tile's live rows where its tiles read them alone (`reads_live_rows`, its rows packed
    and its products chained, `Chained`, as `flags` states)."""
    (m, g, unit), (packed_rows, chained) = shape, flags
    row_tile = tiles.block_m * tiles.cluster
    table = row_tiles.grouped_table(group_sizes, m, row_tile, first, unit, matrices)
    live = reads_live_rows(family, tiles, dense=False, packed_rows=packed_rows, chained=chained is not None,
                           rows=m, groups=g)
    return table, row_tiles.census(
        group_sizes, m, row_tile, unit, matrices, tiles.share, first, table=table,
        within=lhs.shape[0] if windowed(family, bool(interpret), gather is not None) else None,
        rungs=live_rows_rungs(tiles) if live else None)


def _stated(walk: Walk, called: tuple, out_type: tuple, when, table, roles: tuple) -> unit_cost.Stated:
    """Dew: a GEMM launch's statement of its cost over the operands it is `called` with and its outputs
    (`out_type`, `Walk.stated`); a bounded walk's (`when`, its flags: `chained.guarded_walk`), whose flagged
    tiles are rare (`_gmm_tile`), its common walk's, which walks no tile and reads its flags and its groups'
    `table` alone, for XLA's scheduler: the tiles its data flags are no bound its walk states, so Dew's FLOP
    count leaves its work unsized (`Stated.common`, row 15428). Its places counted by the classes its `roles`
    (its family, rewriting roles and tail) make alike (`pricing.alike`), a bounded walk's every place."""
    if when is None:
        family, rewriting, tail = roles
        return walk.stated(*called, *out_type, alike=alike(walk.tiles, family, rewriting=rewriting,
                                                            tail=tail is not None))
    stated = walk.stated(*called, *out_type)
    read = (when,) if table is None else (when, table)
    return dataclasses.replace(stated, bytes_accessed=unit_cost.stored(*read), bounded=False, common=True)


def ranged_refused(lhs, unit: int, ranges: int, *parts) -> None:
    """Dew: the refusal of a launch's rows `lhs` `[rows, ranges * depth]` of `ranges` column ranges side by
    side (`gmm`'s `ranges`, `mosaic_tgmm.tgmm`'s: a `hooks.Parted` prologue's, `hooks.launch_parts`), its
    first the rows its steps read and each further one its next prologue side (the rows again, read at that
    range's columns, `ranged_refs`): refused but where each range is whole `unit`s (a step's or a row tile's:
    a partial last one would read the next range's) and the call has none of `parts` (each None where
    absent: no prologue, scales, cotangents beside, a split). Gathered rows' ranges are each gathered as the
    rows are (`GatheredRange`)."""
    extent = lhs.shape[-1]
    if ranges != 1 and (ranges < 1 or extent % ranges or (extent // ranges) % unit
                        or any(part is not None for part in parts)):
        raise ValueError(f"rows {lhs.shape} in {ranges} column ranges are a prologue's, read as they lie, "
                         f"unscaled, ungathered and unsplit, each range whole {unit}s")


def _ranged_sides(sides: tuple, axes_of: tuple, held: int, ranges: int, *, gathered: bool) -> tuple:
    """Dew: `gmm`'s prologue side operands as its launch reads them, each extended to the rows it walks
    (`sides_extended`, `held` of them), but a gathered call's further column ranges (its first `ranges - 1`
    sides): its rows' source, read at the table's entries where they lie (`GatheredRange`), at its own
    extent, never the routed rows' (a top-8 routing's eight times its tokens)."""
    further = ranges - 1 if gathered else 0
    return (*sides[:further], *sides_extended(sides[further:], axes_of[further:], held))


class GatheredRange(NamedTuple):
    """Dew: a further column range of rows a table gathers (`ranged_refs`' `gathered`): the rows' whole ref,
    read at the table's entries as the rows are (`rings.Rows`) from the range's first column `offset`, its
    ring its producer's gather (`allocations.gathered_streams`, `gathered_rings`): a TMA gather's source is
    the kernel argument whole, its columns its block index, no strided view of them."""

    ref: Any
    offset: int


def ranged_refs(prologue_gmems, ranges: int, depth: int, gathered: bool = False) -> list:
    """Dew: the prologue's side refs as a kernel reads them, its rows' further column ranges (`gmm`'s
    `ranges`, its first sides) each at its own `depth` columns of the rows, read where a table gathers the
    rows (`gathered`) as they are (`GatheredRange`)."""
    def ranged(at: int, gmem):
        offset = (at + 1) * depth
        return GatheredRange(gmem, offset) if gathered else gmem.at[:, pl.ds(offset, depth)]

    return [ranged(at, gmem) if at < ranges - 1 else gmem for at, gmem in enumerate(prologue_gmems)]


def _gmm_forms_refused(tiles: Tiles, family: mosaic.Family, k: int, n: int, mx_scales, step_scales, *,
                       parts: tuple, transpose_rhs: bool, transpose_lhs: bool, exact_sums: bool) -> None:
    """Dew: `gmm`'s refusal of an MX product's or a depth split's form it cannot run (`_mx_refused`,
    `_gmm_split_refused`, `spanned_refused`), `parts` its prologue, epilogue, pair and scales: a step-scaled
    or block-scaled product's epilogue reads its sums as any product's (its next product's rows quantized
    there, rows 8547 and 12721)."""
    prologue, _, paired, scales = parts
    hooked = any(each is not None for each in parts[:3])
    _mx_refused(mx_scales, tiles, family, transpose_rhs=transpose_rhs,
                plain=all(each is None for each in (prologue, paired, scales, step_scales))
                and not (transpose_lhs or exact_sums))
    _gmm_split_refused(tiles, k, n, step_scales, exact_sums=exact_sums, hooked=hooked,
                       plain=all(each is None for each in (prologue, paired, scales)) and not transpose_lhs)
    spanned_refused(tiles, None if k % tiles.block_k else k // tiles.block_k, mx_scales)


def _chained_walked(chained: tuple, tiles: Tiles, dtype, transpose_lhs: bool, dense: bool,
                    interpret) -> tuple:
    """Dew: a chained call's further products' operands as its walk reads them, each product's rows then its
    matrix: the rows padded and extended as the call's (`_gmm_walked`)."""
    return tuple(array for rows, matrix in chained for array in (
        _gmm_walked(rows, None, None, None, tiles, dtype, transpose_lhs, dense, interpret)[0][0], matrix))


def _gmm_stepped_at(wg, tile, *, family: mosaic.Family, tiles: Tiles, dtype, prologue: tuple, matrices: dict,
                    transpose: tuple, interpret: bool, mx: bool, packed_rows: bool, scaled: tuple,
                    exact_sums: bool, dense: bool = False, chosen=None, packed_format: str | None = None,
                    held: bool = False, formed: tuple | None = None, **refs
                    ) -> tuple[Callable, Callable | None]:
    """Dew: consumer `wg`'s step of `tile` (`_gmm_step`), idleness, row bound (`_row_bound`), and prefetch."""
    rows = pl.ds(tiles.share_row(wg), tiles.share)
    (hook, hook_axes), (transpose_lhs, transpose_rhs) = prologue, transpose
    idle = _idle(tiles, tile[0], tile[1], wg)
    within = _row_bound(family, tiles, dtype, tile[0], tile[1], dense)
    step_family = family if within is None else family.bounded(within)
    step = functools.partial(
        _gmm_step, family=step_family, prologue=hook, prologue_axes=hook_axes, mine_rows=rows, idle=idle,
        transpose_rhs=transpose_rhs, matrices=matrices, interpret=interpret, first=tile[3],
        transpose_lhs=transpose_lhs, block_scaled=mx, packed_rows=packed_rows, packed_format=packed_format,
        block_k=tiles.block_k, scaling=scales_of.scaling(
            scaled[0] and not scales_of.windowed(family), scaled[1], scaled[2], tile[2], rows),
        chosen=chosen, formed=None if formed is None else 1 + len(formed), **refs)
    prefetching = idle is None and prefetches(
        family, matrices=len(matrices), prologue=hook, scaled=refs.get('decoded') is not None or mx,
        chained=chosen is not None, interpret=interpret,
        transposed=(transpose_lhs or packed_rows, transpose_rhs),
        summed=exact_sums and not family.sums_in_persist, held=held)
    return step, _gmm_prefetch(step_family, matrices, rows, transpose_rhs) if prefetching else None


def prefetches(family: mosaic.Family, *, matrices: int, prologue, scaled: bool, chained: bool,
               interpret: bool, transposed: tuple[bool, bool], summed: bool, held: bool) -> bool:
    """Dew: whether a `gmm` walk reads a step's first fragments under the previous step's last product
    (`_gmm_prefetch`, `Transport.prefetches_fragments`): plain, unscaled, unchained, compiled and
    tensor-core summed, its rows untransposed, and its matrix untransposed or its tile's panels `held` in L2
    (`pricing.prefetch_held`: an A100's input gradients to 10,240 deep faster with it, those from 24,576
    deep slower, row 14427)."""
    return (family.prefetches_fragments and matrices == 1 and prologue is None and not scaled and not chained
            and not interpret and not transposed[0] and (held or not transposed[1]) and not summed)


def tgmm_prefetches(family: mosaic.Family, tiles: Tiles, rows: int, dtype, target, *, dense: bool, prologue,
                    scaled: bool, exact_sums: bool, interpret: bool) -> bool:
    """Dew: whether a `tgmm` walk of `rows` reads a step's first fragments under the previous step's last
    product (`_walked_gradient`'s `prefetch`): a plain step's, its products summed by the tensor cores,
    unscaled, compiled, with no prologue and a `dense` call's steps whole (its rows filling every step), so
    a step's staging (`_tgmm_staged`) is the same at every index, and its tile's panels held in L2
    (`pricing.prefetch_held`): every kernel gradient of an A100's scoreboard faster with it, at cuBLAS's
    time (row 14427)."""
    return (family.prefetches_fragments and dense and rows % tiles.block_k == 0 and prologue is None
            and not scaled and not (exact_sums and not family.sums_in_persist) and not interpret
            and prefetch_held(tiles, rows, dtype, target))


def _gmm_streamed(paired, scales, joined, parts: tuple | None = None, formed: int | None = None
                  ) -> tuple[dict, tuple, int]:
    """Dew: `_gmm_mainloop`'s matrices (its own, a paired one; its own's columns past its parts' first,
    `MATRIX_TAIL`, where in parts), each to the stream of the rows it multiplies (the rows', the joined rows'
    for a joined pair's paired matrix), and the streams beyond the rows in its operands' order
    (`_gmm_operands`: a packed matrix's scales beside it, the joined rows beside the paired matrix; a
    tail none, a view of the matrix's, `_gmm_scheduled`); and its products, one a matrix (a tail its
    matrix's; an fp32 product's `formed` parts past its first streamed after it, its products the first's,
    `formed_streams`); its accumulators its allocations' (`Allocations.accumulators`)."""
    second = {} if paired is None else {'paired': 'rows' if joined is None else JOINED}
    streamed = ('matrix', *formed_streams(formed), *second, *(() if scales is None else ('scales',)),
                *(() if joined is None else (JOINED,)))
    tail = {} if parts is None else {MATRIX_TAIL: 'rows'}
    return {'matrix': 'rows', **tail, **second}, streamed, streamed_products(paired)


def streamed_products(paired) -> int:
    """Dew: the matrices a launch's products stream, each its own bank (`_gmm_streamed`): its own, and a
    `paired` one's beside it, the rows they multiply read once for both (row 17904)."""
    return 1 + (paired is not None)


def _gmm_operands(lhs, matrices: tuple, paired, scales, step_scales, mx_scales, gather, scatter, joined=None,
                  beside: tuple = (), guarded: tuple = ()) -> tuple:
    """Dew: `gmm`'s kernel operands in the order its body reads them: the rows, each streamed operand (its
    matrix, `matrices` its parts where formed, `formed_streams`; a paired one, a packed one's scales, joined
    rows), the step-wise and block scales, the gather and scatter tables, the matrices side by side past the
    first (`Beside.read`), each where the call has it, and `guarded`'s: chained products' operands, a bounded
    walk's flags and the ref it stores into (`chained.guarded_walk`)."""
    present = (*(() if paired is None else (paired,)), *(() if scales is None else (scales,)),
               *(() if joined is None else (joined,)), *(step_scales or ()), *(mx_scales or ()),
               *(() if gather is None else (gather,)), *(() if scatter is None else (scatter,)),
               *beside, *(guarded[0] if guarded else ()),
               *(each for each in guarded[1:] if each is not None))
    return lhs, *matrices, *present


def _ahead(settled: bool, tiles: Tiles, family: mosaic.Family, interpret, *, dense: bool,
           parts: tuple) -> frozenset:
    """Dew: the streams a `gmm` launch reads ahead of its wait (`ring_family.persist`'s `settled`): its matrix
    where an engine states it settled (`bodies.is_settled`, `settled`), on a family whose producer reads
    settled streams (`Family.reads_settled`), the launch a plain one (`_plain`): its schedule a program's
    index alone, so every early copy's address and predicate are settled too. None otherwise."""
    held = settled and family.reads_settled and _plain(tiles, interpret, dense=dense, parts=parts)
    return frozenset({'matrix'}) if held else frozenset()


def _named(when, reads: frozenset, called: tuple, rhs) -> dict:
    """Dew: a `gmm` kernel's name, its guarded walk's (`GUARDED_GMM`) or its own (`GMM`), and where it reads
    its matrix ahead of its wait (`reads`), the matrix's place in its call, which its call declares
    (`compiling.settled_declared`, which `compiling.settled_reads` checks), its roles then waiting for
    themselves (`bodies.dependent`)."""
    name = GMM if when is None else GUARDED_GMM
    if not reads:
        return {'name': name}
    return {'name': name, 'roles': True,
            'settled': tuple(at for at, each in enumerate(called) if each is rhs)}


def _plain(tiles: Tiles, interpret, *, dense: bool, parts: tuple) -> bool:
    """Dew: whether a `gmm` launch is a plain dense one whose first tile a program's index states (no tail,
    scales, gathered rows or flags it is walked by: `parts` all None), of one split and no cluster, its
    launch dependent on the one before it (`bodies.waits`)."""
    return (dense and all(part is None for part in parts) and tiles.splits == 1 and tiles.cluster == 1
            and bodies.waits(interpret))


def _prefetched(tiles: Tiles, grid: tuple, depth: int, transpose_rhs: bool, interpret, *, dense: bool,
                parts: tuple, beside: "Beside | None" = None) -> dict:
    """Dew: a dense `gmm`'s matrix prefetched into L2 before its launch's wait for the one before it
    (`bodies.dependent`'s `prefetched`, `bodies.waits`): each program's first tile's matrix blocks of its
    first stages, so its first loads hit L2 rather than wait on memory under the previous launch's tail
    (a decode GEMM's prologue exposed; row 3601), of the steps over its `depth` whose block lies
    whole in the matrix (a partial last step's, `partial_runs`, would read past it). A plain dense product's
    alone (no tail, scales, gathered rows or flags it is walked by: `parts` all None; a guarded walk loads
    nothing for a tile its flags skip), whose first tile a program's index states (its persistent walk's
    first, `persistent.tiled`); a grouped one's needs its routing, written before the wait. A prefetch
    reads nothing into the program, so a matrix the launch before it still writes is prefetched early,
    never read stale. Matrices side by side (`beside`, the operands after the first's)
    prefetch the first tile's own matrix's blocks (`BesideRefs.columns`)."""
    if not _plain(tiles, interpret, dense=dense, parts=parts):
        return {}
    block = (tiles.block_n, tiles.block_k) if transpose_rhs else (tiles.block_k, tiles.block_n)

    def prefetched(lhs_gmem, matrix_gmem, *refs):
        # The matrix is the launch's second operand, after the rows (`gmm`'s operands: a dense call's
        # take no table), the matrices side by side next.
        del lhs_gmem
        # Its first tile the program's own index, along the launch's grid (a claimed one's, a tile each).
        program = lax.axis_index(CLAIMED[0] if tiles.claimed else "programs")
        _, column_tile = tail_of.planar_snake(program, grid, 1, tiles.grid_block_n)
        if beside is None:
            view = (matrix_columns(matrix_gmem.at[0], column_tile, block_n=tiles.block_n,
                                    transpose_rhs=transpose_rhs), rhs_index(transpose_rhs))
        else:
            (side_by_side,), _ = beside.read((matrix_gmem,), refs)  # its refs bound as the body binds them
            view = side_by_side.columns(0, column_tile, rhs_index(transpose_rhs))
        return [rings.viewed(view, block, step) for step in range(min(tiles.stages, depth // tiles.block_k))]

    return {'prefetched': prefetched}


def _declared(lhs, rhs, gather, shape: tuple[int, int, int | None], splits: int, dtypes: tuple,
              transpose_lhs: bool, transpose_rhs: bool, beside: "Beside | None" = None,
              beside_matrices: tuple = (), forms: tuple = ()) -> tuple:
    """Dew: a `gmm` launch's outputs, `[rows, n]` each, a depth split's each run's partial a slice of its own
    (`[splits, rows, n]`), stated as its operands' axes (`outputs.output`): its rows `lhs`'s (a gathered
    product's table's, `gather`), its columns `rhs`'s width (each as its transpose lays it). A
    scattered product declares its stored rows alone, which its table's entries land on, each once: its padded
    rows land nowhere, so rows past them would be declared and never written; that count is its call's,
    sized by the launch, its rows descending from the rows it scatters. Matrices side by side
    declare each one's own (`Beside.declared`), `beside_matrices` those past `rhs`. An output a form
    reduces (`forms`, `quantized.forms_of`) is `[rows, n // divisor]`, `[n // divisor, rows]` transposed."""
    m, n, stored = shape
    if beside is not None:
        return beside.declared(lhs, (rhs, *beside_matrices), dtypes[0], m)
    rows = outputs.axis(lhs, 1 if transpose_lhs else 0) if gather is None else outputs.axis(gather, 0)
    width = outputs.axis(rhs, 1 if transpose_rhs else 2)
    if width.size != n:
        raise ValueError(f"a gmm's outputs are its matrix's width, {n}, not {width.size}")
    if stored is not None:
        rows = rows.sized(stored)
        return tuple(outputs.output(dtype, *((rows, width) if splits == 1 else (splits, rows, width)))
                     for dtype in dtypes)
    # Its rows the walked rows' less their extension past the last tile (`_walked_rows`), sized by the launch.
    rows = rows.sized(m)
    if any(forms):
        return quantized.declared_all(dtypes, forms, splits, lambda dtype: outputs.output(dtype, rows, width),
                                      m, n)
    dims = (rows, width) if splits == 1 else (splits, rows, width)
    return tuple(outputs.output(dtype, *dims) for dtype in dtypes)


def _gmm_finished(accs: tuple, tile: tuple, wg, store, *, family: mosaic.Family, part: tuple, share_row,
                  m: int, g: int, dense: bool, row_tile: int, epilogue, o_gmems: tuple, sides: tuple,
                  partials, flags: tuple = (None, 1, 1, 1), whole: bool = False, reading=NO_READ_OUT,
                  awaited: Callable[[Callable[[], None]], None] | None = None,
                  parts: tuple | None = None) -> None:
    """Dew: a consumer's share of a `gmm` tile stored (`_finished`) from its accumulators: at once, or,
    a balanced tail's tile (`partials`: its workspace and readiness flags), once its program's partial and
    the other programs' are added (`mosaic.Family.fixed_up`); with `flags` (`chained.flags_declared`'s, the
    pair and the consumers sharing a tile's rows, `Tiles.sharing`), its row share's written at its table
    entry (`chained.flag_row`): a ping-pong consumer's whole tile's the one slot, as it alone finishes the
    tile (`persistent`'s ping-pong walk); with `whole`, each share's whole rows (a transposed
    output's, `stores.transposed_rows`, the tensor's bound clipping those past its last; a launch whose every
    store is a whole tile, `Allocations.whole`, the one decision its staging read); `narrowed`, each
    output's divisor where its epilogue computes it narrower than the tile (`quantized.Form.narrowed`), its
    first column its own: the column tile's index times its own width, a multiple of the stores' tiling the
    lowering sees, where a tile's column over the divisor is no multiple it can prove. Its matrix's columns
    in `parts` (`parts_staged`: no tail, epilogue or form), an accumulator each stored at its own columns,
    their non-finite entries flagged together."""
    group, row_start, ni, _, gathered, program, split, entry = tile
    flags_gmem, pair, sharing, runs = flags
    # A depth split's runs each flag their own tiles (`flags_declared`'s first axis).
    flags_gmem = flags_gmem if flags_gmem is None or split is None else flags_gmem.at[split]
    nonfinite = None if flags_gmem is None else flags_gmem.at[
        flag_row(entry, pair, mosaic.cluster_index(pair)), ni, pl.ds(wg if sharing > 1 else 0, 1)]
    # A depth split's run stores its partial in its own slice of each output.
    o_gmems = o_gmems if split is None else tuple(
        dataclasses.replace(o_gmem, ref=o_gmem.ref.at[split]) if isinstance(o_gmem, stores.Scattered)
        else o_gmem.at[split] for o_gmem in o_gmems)
    # This consumer's share of the tile: its first row, and its group's rows there.
    part_row, column = row_start + share_row, ni * part[1]
    first, stored = (0, part[0]) if whole else _stored_rows(group, part_row, part[0], m, dense=dense,
                                                            row_tile=row_tile)
    origins, side_group = _side_origins(tile, part=part, share_row=share_row, g=g)
    finished = functools.partial(
        _finished, family=family, wg=wg, epilogue=epilogue, o_gmems=o_gmems, store=store, sides=sides,
        origins=origins, group=side_group, nonfinite=nonfinite, runs=runs,
        place=(part_row, first, stored, column, min(part[0], m), TMA_ROWS if dense else 1),
        reading=reading, column_tile=ni, awaited=awaited)
    if parts is not None:
        # Each part at its own columns, their non-finite entries flagged together, once.
        seen: list = []
        for acc, part_first in zip(accs, (0, parts[0]), strict=True):
            finished(acc, offset=(part_first, sum(parts)), seen=seen)
        if nonfinite is not None:
            nonfinite[...] = jnp.broadcast_to(functools.reduce(jnp.logical_or, seen).astype(jnp.int32), (1,))
        return
    if partials is None or partials[0] is None:
        if whole and not dense:
            # A grouped tile storing its whole share stores none where no group reaches it (a slot past the
            # groups' tiles, `GroupInfo.create`'s empty one at row 0, whose share would land on row 0's).
            pl.when(group.actual_end > group.actual_start)(lambda: finished(*accs))
            return
        finished(*accs)
        return
    (workspace, ready, pairs), (first, gathered, slot, _) = partials, gathered
    cta = mosaic.cluster_index(pair)
    held, firsts = tail_of.slots(workspace, cta, wg, pairs)
    family.fixed_up(accs[0], held, None if ready is None else ready.at[cta, :, wg], program, first, gathered,
                    finished, firsts=firsts, slot=slot, exchange=store.partials)


def _stored_rows(group, part_row, rows: int, m: int, *, dense: bool, row_tile: int) -> tuple:
    """Dew: a consumer's share of a tile, `rows` from `part_row`: the first of them its group's, and how many
    (a dense product's every row to the padded rows `m`, whole where they fill `row_tile`s)."""
    if dense:
        return 0, (rows if m % row_tile == 0 else jnp.clip(m - part_row, 0, rows))
    first = jnp.clip(group.actual_start - part_row, 0, rows)
    return first, jnp.clip(group.actual_end - part_row, 0, rows) - first


def _prologue_rewrite(rewritten: bool, family: mosaic.Family, prologue, operands: tuple, sides: tuple,
                      held: tuple, groups: int) -> dict:
    """Dew: `gmm`'s persist argument where its family's own role rewrites its stage by the prologue
    (`rewritten`, `prologue_rewritten`; the consumers' steps then read the stage as rewritten): each step's
    rows stage rewritten (`_prologue_stage`), the prologue's axes and side operands `operands`, its
    side tiles without depth loaded into the first of each of the `held` staging's refs and barriers; none
    elsewhere."""
    if not rewritten:
        return {}
    (prologue_axes, prologue_gmems), (smems, barriers) = operands, held
    return {'prepared': functools.partial(_prologue_stage, family, prologue, prologue_axes, prologue_gmems,
                                          sides, ([smem.at[0] for smem in smems], barriers), groups=groups)}


def _prologue_stage(family: mosaic.Family, prologue, prologue_axes: tuple, prologue_gmems, sides: tuple,
                    held: tuple, tile, index, slots, *, groups: int) -> None:
    """Dew: a `gmm` step's rows stage rewritten whole by its prologue in its family's own role
    (`prologue_rewritten`, `mosaic.Family.persist`'s `prepared`), in the layouts that role reads it in
    (`mosaic.Family.rewriting`, `_rewritten`): its side tiles the step's slots of those streamed
    (`sides`' first), the step's depth of those read from global memory (its second, at the tile's group,
    `_reads`), and those without depth (its third) loaded once a tile, at its first step, into the role's
    `held` refs and barriers (`_fixed_loaded`, a consumer's own where its consumers take the prologue); a
    role's rows at a time (`Family.role_rows` of the layouts it reads in), so its registers hold that many
    rows' tiles whatever the stage's (a gated prologue's two tiles of 128 rows widened would hold 160)."""
    stepped, read, fixed = sides
    refs, barriers = held
    group, row_start, _, first = tile[:4]
    stage = slots['rows']
    block_m, depth = stage.shape

    @pl.when(index == 0)
    def _():
        _fixed_loaded(family, prologue_gmems, prologue_axes, fixed, refs, barriers, wg=0,
                      rows=pl.ds(row_start, block_m))

    reads = _reads(prologue_gmems, prologue_axes, read, group, groups)
    tiles_of = {**{i: slots[f'side_{i}'] for i in stepped},
                **{i: reads[i].at[pl.ds((first + index) * depth, depth)] for i in read},
                **dict(zip(fixed, refs, strict=True))}
    rows = family.rewriting.role_rows
    for first_row in range(0, block_m, rows):
        part = pl.ds(first_row, rows)
        _rewritten(family.rewriting, prologue, prologue_axes, stage.at[part], tiles_of, 'rows', part)


def _fixed_loaded(family: mosaic.Family, prologue_gmems, prologue_axes: tuple, fixed, refs, barriers, *, wg,
                  rows) -> None:
    """Dew: a consumer's prologue side tiles without depth (`fixed`: loaded once a tile, at its `rows`) into
    its `refs`, each in the layout of its own axes (`Family.loaded`)."""
    family.loaded([(prologue_gmems[i].at[rows], ref, barrier.at[wg])
                   for i, ref, barrier in zip(fixed, refs, barriers, strict=True)],
                  axes=tuple(axes.held(prologue_axes[i]) for i in fixed))


def _side_copies(family, sides: tuple, origins: dict, group, wg, slot: jax.Array | int | None = None,
                 columns: int | None = None) -> tuple[list, dict]:
    """Dew: a consumer's side tiles' copies (`Family.loaded`'s and `loading`'s): each side's global ref at
    `origins`, a side operand by group at the tile's `group`, a run's at its narrowed output's columns of its
    run (`axes.run_origins`), one held whole all of that axis (`axes.whole_origins`), into its staging and
    barrier at `wg`, at its `slot` of them where it holds several (`Tiles.side_slots`: a consumer's barriers
    its slots' in a row), its first `columns` where a chunk reads fewer than it stages (a ragged width's
    last, `allocations.SidePlan.pieces`), and the axes its tile holds."""
    copies, held = [], []
    for gmem, side_axes, smem, barrier in sides:
        indices = axes.named(side_axes, axes.run_origins(origins, side_axes, gmem.shape)
                             | axes.at_group(side_axes, gmem.shape, group) | axes.whole_origins(side_axes))
        stage = _side_staging(smem, wg, slot, side_axes, columns)
        boxes = side_boxes(family, side_axes)
        first = wg if slot is None else wg * smem.shape[1] + slot
        for i, box in enumerate(boxes):
            at = indices if box is None else (box, *indices[1:])
            ref = stage if box is None else stage.at[box]
            done = first if len(boxes) == 1 else first * len(boxes) + i
            copies.append((gmem.at[at], ref, barrier.at[done]))
            held.append(axes.held(axes.entry_axes(side_axes) if isinstance(box, int) else side_axes))
    return copies, {'axes': tuple(held)}


def _staged_slots(side: tuple) -> int:
    """Dew: the slots a consumer's staging of a side holds (`Tiles.side_slots`): its second axis where it
    holds one past a consumer's tile's, else one."""
    _, side_axes, smem, _ = side
    return smem.shape[1] if len(smem.shape) == len(axes.held(side_axes)) + 2 else 1


def _side_staging(smem, wg, slot: jax.Array | int | None = None, side_axes: tuple = (),
                  columns: int | None = None):
    """Dew: consumer `wg`'s staging of a side operand on `side_axes`, at its `slot` where it holds several
    (`Tiles.side_slots`), its first `columns` where given (`allocations.SidePlan.pieces`)."""
    staging = smem.at[wg] if slot is None else smem.at[wg].at[slot]
    if columns is None:
        return staging
    held = axes.held(side_axes)
    return staging.at[axes.placed(held, axes.run_columns({'columns': slice(0, columns)}, side_axes))]


class _StagedSides:
    """Dew: a consumer's epilogue side tiles as its finish takes them (`_finished`), staged by their plan at
    its tile's `width` and read-out `read` (`allocations.side_plan`, as its launch allocates and prices
    them): staged whole, copied before its read-out (or by its walk, `_SideAwaits`); else each side along
    the tile's columns a read-out chunk at a time (`chunked`), in two slots its first chunk's copies issued
    as it starts, each next chunk's as the last one's are read out, under the last chunk's epilogue and
    stores, in one each chunk's as it is read out, each chunk its issuer's read-out piece's columns
    (`allocations.SidePlan.pieces`: a ragged width's last its own), and each other side (`whole`, a row's
    value, a group's) once, its copies issued beside its first chunk's and awaited with them (row 17914's
    review)."""

    def __init__(self, family: mosaic.Family, sides: tuple, width: int, read: int | None, *, origins: dict,
                 group, wg):
        plan = side_plan(family, width, read, tuple(side_axes for _, side_axes, _, _ in sides))
        self.family, self.sides, self.plan, self.width = family, sides, plan, width
        self.origins, self.group, self.wg = origins, group, wg
        self.chunked = tuple(side for side, chunked in zip(sides, plan.chunked, strict=True) if chunked)
        self.whole = tuple(side for side, chunked in zip(sides, plan.chunked, strict=True) if not chunked)
        self.slots = _staged_slots(self.chunked[0]) if self.chunked else 1
        # Each piece's columns by its first column, its issuer's read-out chunks (a traced column's a whole
        # staging's: `Issuer.rolled_chunks` rolls no ragged width).
        self.pieces = dict(plan.pieces(width))
        self.first: Callable[[], None] | None = None

    def started(self, awaited: Callable[[Callable[[], None]], None] | None) -> None:
        """Its side tiles taken as its finish starts: staged whole, loaded (or taken as `awaited` hands
        them, `_SideAwaits.awaited`); else its whole sides' copies issued, and, in two slots, its first
        chunk's."""
        def late() -> None:
            copies, held = _side_copies(self.family, self.sides, self.origins, self.group, self.wg)
            self.family.loaded(copies, **held)

        if not self.chunked:
            if not self.sides:
                return
            if awaited is None:
                late()
            else:
                awaited(late)
            return
        assert awaited is None, "a side tile staged in chunks is copied as its finish reads it"
        if self.whole:
            copies, held = _side_copies(self.family, self.whole, self.origins, self.group, self.wg)
            self.first = self.family.loading(copies, **held, issued=True)
        if self.slots > 1:
            self._copies(0, issued=True)

    def _copies(self, start, *, issued: jax.Array | bool) -> Callable[[], None]:
        # The chunked sides' copies of the chunk from column `start` into its slot, its own columns, issued
        # where `issued`.
        span = self.pieces[start] if isinstance(start, int) else self.plan.staged
        origins = {**self.origins, 'columns': pl.ds(self.origins['columns'].start + start, span)}
        copies, held = _side_copies(self.family, self.chunked, origins, self.group, self.wg,
                                    self._slot(start), span)
        return self.family.loading(copies, **held, issued=issued)

    def _slot(self, start) -> jax.Array | int | None:
        return start // self.plan.staged % self.slots if self.slots > 1 else None

    def taken(self, start) -> None:
        """The chunk from column `start`'s side tiles awaited: in two slots, the next chunk's copies issued
        into the other first (its last reader, two chunks back, past its stores); in one, its own issued
        here; at the first chunk, its whole sides' too."""
        if not self.chunked:
            return
        ahead = start + self.plan.staged
        if self.slots > 1 and (not isinstance(ahead, int) or ahead < self.width):
            self._copies(ahead, issued=ahead < self.width)
        self._copies(start, issued=self.slots == 1)()
        if self.first is None:
            return
        if isinstance(start, int):
            if start == 0:
                self.first()
        else:
            pl.when(start == 0)(self.first)

    def tiles(self, start, columns: int, rows) -> tuple:
        """Each side's tile at the chunk of `columns` from `start` (its issuer's read-out piece), by rows
        (`axes.by_rows`): a chunked one's in its slot, another's at the chunk's own columns of its whole
        staging, each read here; one held whole along its leading axis the tuple of its entries'
        (`axes.entries`), each a side of its other axes as `(aval, load)`, read where the epilogue first uses
        it (`called`)."""
        own = {'columns': slice(start, start + columns)}
        at = {'columns': slice(0, columns)}
        views = []
        for (_, side_axes, smem, _), chunked in zip(self.sides, self.plan.chunked, strict=True):
            staging = _side_staging(smem, self.wg, self._slot(start) if chunked else None)
            entry_axes = axes.entry_axes(side_axes)
            held = axes.held(entry_axes)

            def view(entry, entry_axes=entry_axes, held=held, chunked=chunked):
                return entry.at[axes.placed(held, axes.run_columns(at if chunked else own, entry_axes))]

            def read(ref, entry_axes=entry_axes, held=held):
                return axes.by_rows(self.family.side_tile(ref, held), entry_axes, rows)

            def laid(ref, entry_axes=entry_axes):
                return jax.eval_shape(lambda tile: axes.by_rows(tile, entry_axes, rows),
                                      jax.ShapeDtypeStruct(ref.shape, ref.dtype))

            whole = axes.whole_of(side_axes[0])
            refs = None if whole is None else [view(staging.at[i]) for i in range(whole)]
            views.append(read(view(staging)) if refs is None
                         else tuple((laid(ref), functools.partial(read, ref)) for ref in refs))
        return tuple(views)

    def called(self, epilogue, chunk: tuple, start, rows) -> Iterable:
        """`epilogue(*chunk, *its side tiles)` at the chunk from `start` (`tiles`), its outputs in order: a
        side held whole along its leading axis the tuple of its entries' tiles, each read from its staging
        where the epilogue's program first uses it (`programs.on_first_read`, as a prologue's sides are,
        `hooks.lazily_called`), so a hook walking many entries holds those it is using, as its traced live
        set counts them (`hooks.epilogue_live_registers`: a packed shift's 256 column tables, read before its
        hook ran, spilled 8 KiB a thread); the epilogue traced on their abstract tiles, as every hook takes
        arrays (a rewritten hook's program, `tuning.Prepared`)."""
        run = epilogue.run if isinstance(epilogue, tuning.Prepared) else epilogue
        if isinstance(run, quantized.QuantizedRows) and not any(
                axes.is_whole(name) for _, names, _, _ in self.sides for name in names):
            return run.emitted(chunk[0], lambda: (*chunk[1:], *self.tiles(start, chunk[0].shape[-1], rows)))
        sides = self.tiles(start, chunk[0].shape[-1], rows)
        if not any(isinstance(side, tuple) for side in sides):
            values = epilogue(*chunk, *sides)
            return values if isinstance(values, tuple) else (values,)
        given = (*chunk, *(side for side in sides if not isinstance(side, tuple)))
        loads = [entry for side in sides if isinstance(side, tuple) for entry in side]

        def program(*values):
            read, entries = iter(values[len(chunk):len(given)]), iter(values[len(given):])
            laid = [tuple(next(entries) for _ in side) if isinstance(side, tuple) else next(read)
                    for side in sides]
            out = epilogue(*values[:len(chunk)], *laid)
            return out if isinstance(out, tuple) else (out,)

        closed = jax.make_jaxpr(program)(*given, *(aval for aval, _ in loads))
        return tuple(on_first_read(closed.jaxpr, closed.consts, given, [load for _, load in loads]))


def _side_origins(tile: tuple, *, part: tuple, share_row, g: int) -> tuple[dict, jax.Array]:
    """Dew: where a consumer's share of a `gmm` tile reads its side tiles (`_finished`'s `origins`) and the
    group a side operand by group is read at (`_side_group`)."""
    group, row_start, ni, *_ = tile
    return ({'rows': pl.ds(row_start + share_row, part[0]), 'columns': pl.ds(ni * part[1], part[1])},
            _side_group(group, g))


def _finished(*accs, family: mosaic.Family, wg, epilogue, o_gmems: tuple, store, sides: tuple, origins: dict,
              group, place: tuple, nonfinite=None, reading=NO_READ_OUT, column_tile=0,
              awaited: Callable[[Callable[[], None]], None] | None = None, runs: int = 1,
              offset: tuple[int, int] | None = None,
              seen: list | None = None) -> None:
    """Dew: a consumer's share of a `gmm` tile from its accumulators (`accs`), read out a chunk of columns
    at a time (`mosaic.Issuer.chunks`: all of them at once where its registers hold them; an epilogue's in a
    loop where its family reads them at a traced column, `Issuer.rolled_chunks`): its epilogue on
    its side tiles' same columns (`sides`, each its global ref, axes, staging and barrier, loaded at
    `origins`, a side operand by group at the tile's `group`, the unrouted rows' the last's, as XLA's
    program reads them, and handed the epilogue at each of the share's rows; staged as their plan states,
    `_StagedSides`), then each output stored at
    `place`, its column the chunk's (`mosaic.Family.persist`'s `store`), in its output's dtype; with
    `nonfinite` (a one-entry int32 ref, `flags_declared`), whether any value the share stores is non-finite
    written there: the stored value's, converted once, as a finite fp32 sum can overflow its output's dtype
    (65536, the joined sum where the products' was 65504, an fp16 infinity), of its
    stored rows alone: another group's, by this entry's matrix, may overflow; a
    depth split's run's where its value times its `runs` and their merge's rounding (an fp32 add's relative
    error, 2^-24 each) is: a superset of the tiles whose ordered merge of `runs` partials can overflow (row
    13740). An
    output `reading` narrows stored at its own column (`column_tile` times its stored width); a hook takes
    `reading.columns` at a time (`read_out`), its issuer's own read-out where None. `awaited`, how it takes
    its side tiles copied before its walk (`_SideAwaits.awaited`: awaited, their latency under its products,
    or, a tail tile several programs walk, loaded here by the one combining it, the loading it is handed);
    where None, they are loaded here (`Family.loaded`). `offset`, a part of the
    tile's columns (`parts_staged`): its first column and the tile's width, its chunks stored from there as
    that part of the tile's chunks (`stores.staged_chunks`' `within`); with `seen`, whether any value it
    stores is non-finite appended there, not written (a tile's parts flagged together, by its caller)."""
    width = accs[0].shape[-1]
    staged = _StagedSides(family, sides, width, reading.columns, origins=origins, group=group, wg=wg)
    staged.started(awaited)
    rows = origins['rows'].size
    row_start, first, stored, column, *ladder = place
    layout = family.layout if family.budgets_registers else None
    part_first, total = (0, width) if offset is None else offset

    def finish(start, chunk: tuple, nonfinite_seen):
        # A chunk's side tiles (`_StagedSides.taken`), its epilogue and each output's store at the chunk's
        # columns from `start`, the chunk's non-finite entries flagged beside the rest's.
        staged.taken(start)
        # The epilogue and each output's store in the accumulator's layout: a form's write reads it (a
        # packed output's pairs, `quantized.paired`).
        with quantized.epilogue_layout(layout):
            values = chunk if epilogue is None else staged.called(epilogue, chunk, start, rows)
            for output, (o_gmem, value) in enumerate(zip(o_gmems, values, strict=True)):
                value = value.astype(_stored_dtype(o_gmem))
                if nonfinite is not None:
                    # An entry times zero is NaN where it is infinite or NaN, zero elsewhere, of the rows the
                    # share stores: a predicate reduced over the warpgroup by a barrier, no scratch. A depth
                    # split's run flags an entry `runs` times which, past their merge's rounding, overflows.
                    kept = family.iota(value.shape, 0) - first
                    stored_rows = (kept >= 0) & (kept < stored)
                    bound = value if runs == 1 else value * (runs * (1 + runs * 2.0 ** -24))
                    nonfinite_seen = nonfinite_seen | jnp.any(stored_rows & jnp.isnan(bound * 0))
                own = reading.narrowed[output] if reading.narrowed else 1
                at = column + part_first + start if own == 1 else column_tile * (width // own) + start // own
                store(output, value, o_gmem, (row_start, first, stored, at, *ladder),
                      within=(part_first + start, total))
        return nonfinite_seen

    nonfinite_seen = jnp.zeros((), jnp.bool_)
    # An epilogue's chunks in a loop where its family reads them out at a traced column (`rolled_chunks`) and
    # no side tile along its columns is staged whole (a whole tile's view at a traced column no tiling
    # proves), else unrolled.
    held_whole = any('columns' in axes.held(side_axes) for _, side_axes, _, _ in staged.whole)
    rolled = None if epilogue is None or held_whole else family.rolled_chunks(accs, reading.columns)
    if rolled is None:
        for start, chunk in family.chunks(accs, reading.columns):
            nonfinite_seen = finish(start, chunk, nonfinite_seen)
    else:
        count, chunk_columns = rolled

        def rolled_chunk(index, seen):
            start = pl.multiple_of(index * chunk_columns, chunk_columns)
            return finish(start, tuple(family.read(acc, first=start, columns=chunk_columns) for acc in accs),
                          seen)

        nonfinite_seen = jax.lax.fori_loop(0, count, rolled_chunk, nonfinite_seen)
    if nonfinite is not None and seen is not None:
        seen.append(nonfinite_seen)
    elif nonfinite is not None:
        nonfinite[...] = jnp.broadcast_to(nonfinite_seen.astype(jnp.int32), (1,))


def _stored_dtype(o_gmem):
    """Dew: the dtype an output ref stores (a scattered output's, `stores.Scattered`, its ref's)."""
    return (o_gmem.ref if isinstance(o_gmem, stores.Scattered) else o_gmem).dtype


def _gmm_scheduled(index, *, table_gmem, lhs_gmem, matrix_gmems: dict, prologue_gmems, shape: tuple,
                   grid: tuple, tiles: Tiles, dense: bool, tail: tail_of.Tail | None, programs: int,
                   transpose_rhs: bool, axes_of: dict, interpreted: bool,
                   transpose_lhs: bool = False, splits: int = 1, traced: bool = False,
                   scale_gmems=None, scale_per: int = 1, mx_gmems=None, gather_gmem=None,
                   gather_slots: int = 1, packed_rows: bool = False, when_gmem=None,
                   chained_gmems: tuple | None = None, bounded: "Chained | None" = None,
                   packed_format: str | None = None, parts: tuple | None = None) -> tuple:
    """Dew: `gmm`'s tile at the persistent walk's `index` (`mosaic.Family.persist`'s schedule; its first row
    a multiple of its family's `row_unit`): whether it multiplies any row, its steps, its streams' views
    (`_gmm_views`) and its group, row block and column tile: its pair's but for this multiprocessor's row
    block; in a balanced tail, the first of the tile's steps its program walks and how many, its partials'
    gatherer and its program (`tail.Tail.segment`); with `splits`, its depth's run: the walk every tile's
    first run, then every tile's second (as many launches of a run each would walk them), each run a share
    of the steps, the last's the rest; `traced`, its steps a count the compiler cannot see (`rings.opaque`),
    which a walk takes as a loop's bound (an exactly summed walk's: cp.async's pipeline unrolled a static
    walk's drain, each drain step's fresh product its own, which spilled beside the running sum where an
    opaque count's drain, a loop, spilled none, and a merely traced constant left ptxas spilling still).
    `shape` is the padded rows, the steps and the groups. A `bounded` walk (`guarded_walk`'s) walks a tile
    where any share of its pair's row tiles at the flagged walk's column tile holding it (`Chained.narrowed`)
    is flagged (`when_gmem`). Its matrix's columns in `parts` (`parts_staged`), a view each."""
    m, steps, groups = shape
    dtype = _products_dtype(lhs_gmem, matrix_gmems, packed_rows)
    pair, unit = tiles.cluster, row_unit(family_of(tiles, dtype), dtype)
    index = tail_of.ordered(tail, index, programs, interpreted)
    split = None
    if tail is not None:
        snaked, start, count, gathered = tail.segment(index, programs, grid[0] * grid[1])
    elif splits == 1:
        snaked, start, count, gathered = index[0], 0, rings.opaque(steps) if traced else steps, None
    else:
        share = -(-steps // splits)
        split, snaked = index[0] // (grid[0] * grid[1]), index[0] % (grid[0] * grid[1])
        start, gathered = split * share, None
        count = jnp.minimum(share, steps - start)
    mi, ni = tail_of.planar_snake(snaked, grid, 1, tiles.grid_block_n)
    # A family whose loads read no zeros past an operand reads a grouped tile's rows within it (`windowed`).
    within = (lhs_gmem.shape[1 if transpose_lhs else 0]
              if windowed(family_of(tiles, dtype), interpreted, gather_gmem is not None) else None)
    group = (row_tiles.GroupInfo.dense(tiles.block_m * pair, mi, m) if dense
             else row_tiles.GroupInfo.create(table_gmem, tiles.block_m * pair, mi, unit, within))
    # This multiprocessor's row tile of its pair, from its group's first: a multiple of the rows a TMA
    # descriptor tiles by, as Mosaic's layout inference reads a slice's start.
    row_start = pl.multiple_of(group.block_start + mosaic.cluster_index(pair) * tiles.block_m, unit)
    views = _gmm_views(lhs_gmem, matrix_gmems, prologue_gmems, group, row_start, ni, tiles=tiles,
                       groups=groups, transpose_rhs=transpose_rhs, axes_of=axes_of, first=start,
                       transpose_lhs=transpose_lhs, scale_gmems=scale_gmems, scale_per=scale_per,
                       mx_gmems=mx_gmems, gather_gmem=gather_gmem, gather_slots=gather_slots,
                       packed_rows=packed_rows, chained_gmems=chained_gmems, packed_format=packed_format)
    if reads_live_rows(family_of(tiles, dtype), tiles, dense=dense, transpose_lhs=transpose_lhs,
                       packed_rows=packed_rows, chained=chained_gmems is not None, rows=m, groups=groups):
        live = jnp.clip(group.actual_end - row_start, 0, tiles.block_m).astype(jnp.int32)
        # The rows' view and each side's whose tile leads with the rows, a rung its tile's first rows
        # (`rings.Live`); a side whose tile holds another axis first reads its whole tile.
        views = _live_views(views, live, gathered={'rows': gather_gmem is not None, **{
            f'side_{i}': isinstance(prologue_gmems[i], GatheredRange) for i, side in axes_of.items()
            if 'rows' in side and (isinstance(prologue_gmems[i], GatheredRange)
                                   or axes.held(side)[:1] == ('rows',))}})
    if parts is not None:
        # The matrix's columns in parts, each its own stream's view (`MATRIX_TAIL` the rest's).
        (matrix, step), (widest, rest) = views['matrix'], parts
        views = {**views, 'matrix': (matrix.at[:, pl.ds(0, widest)], step),
                 MATRIX_TAIL: (matrix.at[:, pl.ds(widest, rest)], step)}
    active = (count > 0 if tail is not None else jnp.ones((), jnp.bool_) if dense
              else (group.group_id < groups) & (group.actual_size > 0))
    if when_gmem is not None:
        # Both multiprocessors of a pair walk its steps or neither (`_gmm_mainloop`): the pair's flags at its
        # table entry, of the flagged walk's column tile holding this one.
        flagged_column = ni // (1 if bounded is None else bounded.narrowed)
        flagged = (when_gmem[flag_row(mi, pair, member), flagged_column, share] for member in range(pair)
                   for share in range(tiles.sharing))
        # A flagged tile is rare (a running sum gone non-finite), so the launch states its common walk's work:
        # no tile walked (row 15428: a replay had stated a chained product's whole work).
        active = after_walk.rare(active & (functools.reduce(jnp.maximum, flagged) > 0))
    return active, count, views, (group, row_start, ni, start, gathered, index[-1], split, mi)


def reads_live_rows(family: mosaic.Family, tiles: Tiles, *, dense: bool, transpose_lhs: bool = False,
                    packed_rows: bool = False, chained: bool = False, rows: int = 0, groups: int = 0) -> bool:
    """Dew: whether a `gmm` launch's tiles load their group's live rows alone (`_live_views`): a decode
    step's, its `rows` no more than its `groups`' row tiles (a group's few rows of its tile, where every tile
    read its rows, mostly other groups', over each of its column tiles: as many bytes as the matrix's from
    L2, row 17329), its rows read as they lie or gathered, untransposed and unpacked and of no chained
    products, on one CTA (a pair's rows its two CTAs' tiles, `Family.pairs_product`), on a family loading by
    TMA or a gathering producer (`Family.bounded_loads`); a call of whole tiles (a prefill's, a training
    step's) loads as it did, taking no rung choice a step. The one rule its launch's views and its planner's
    price read (`grouped_mosaic._Mosaic._priced`)."""
    return (not dense and not transpose_lhs and not packed_rows and not chained and family.bounded_loads
            and not family.pairs_product and rows <= groups * tiles.block_m)


def live_rows_rungs(tiles: Tiles) -> tuple[int, ...]:
    """Dew: the rows a tile reading its live rows alone (`reads_live_rows`) loads at each rung
    (`rings.live_rungs`), as its launch's census states them and its planner's prices them."""
    return tuple(rows for _, rows in rings.live_rungs(tiles.block_m))


def _live_views(views: dict, live, *, gathered: dict[str, bool]) -> dict:
    """Dew: `views` with each stream `gathered` names (the rows' and every prologue side stepped over the
    tile's rows: a parted prologue's further column ranges) reading the tile's `live` rows alone
    (`reads_live_rows`): a plain view's steps `rings.Bounded` tiles (`rings.Live`), a gathered one's runs
    `rings.Rows.live` (gathered, a range's `GatheredRange`)."""
    def bounded(view, rows_gathered: bool):
        ref, index_map = view
        if rows_gathered:
            return ref, lambda j: dataclasses.replace(index_map(j), live=live)
        return rings.Live(view, live)

    return {**views, **{name: bounded(views[name], held) for name, held in gathered.items()}}


def _gmm_split_refused(tiles: Tiles, k: int, n: int, step_scales, *, exact_sums: bool, hooked: bool,
                       plain: bool) -> None:
    """Dew: `gmm`'s refusal of a depth split but a product's of no hooks or pair, each run some steps (a
    grouped one's runs over each tile its group's rows, the rows past every group's zeros in every run, so
    their partials sum to the product: a decode step's experts, row 3622; an exact sum's runs summed exactly,
    their partials by IEEE adds), of step scales but on an
    exactly summed product of no prologue, pair, packed matrix or split (`step_scales.takes`)."""
    if tiles.splits > 1 and (hooked or not split_runs(-(-k // tiles.block_k), tiles.splits)):
        raise ValueError(f"a depth split is a product's of no hooks or pair, each run some steps, not "
                         f"{tiles} of a {k}-deep one")
    if step_scales is not None and not scales_of.takes(step_scales, tiles, k, n, exact_sums=exact_sums,
                                                          plain=plain):
        raise ValueError(f"a step-scaled product sums each {SCALE_DEPTH}-deep step exactly with no "
                         f"prologue, pair, packed matrix or split, its scales covering its steps and "
                         f"columns, not {tiles}")


def _gmm_allocated(tiles: Tiles, family: mosaic.Family, operands: tuple, hooks: tuple, sides: tuple,
                   dtypes: tuple, *, transpose_rhs: bool, transpose_lhs: bool,
                   interpret: bool = False, packed_rows: bool = False, joined=None,
                   packed_format: str | None = None, forms: tuple = (), bounded: "Chained | None" = None,
                   stores: tuple, plain: bool = False, read: int | None = None, formed: tuple | None = None,
                   ranges: int = 1, scale_loads: "scales_of.ScaleLoads | None" = None
                   ) -> tuple[Allocations, tuple[dict, tuple, int]]:
    """Dew: `gmm_allocations` for `_gmm_mainloop`'s call: its `operands` (rows, matrix, paired matrix, packed
    scales, step and block scales, gather table), its hooks' axes and side operands' dtypes, and its outputs'
    `dtypes`; with `packed_rows`, the packed matrix its rows; with `joined` rows, their stream; a `bounded`
    walk's chained products each their own accumulator (`chained.guarded_walk`); its stores' rows, row tile,
    and whether dense and scattered (`stores_whole`); with its matrices, streams and products
    (`_gmm_streamed`). Its matrix in parts (`parts_staged`) where its walk is `plain` (no balanced tail, exact
    sums, matrices beside or chained, scatter) and the call one product of rows and matrix of a dtype, as
    they lie, no hook or form; a split's runs too, each run's tile its parts' flags together. `read`, its
    epilogue's read-out chunk (`hooks.read_out`), its side tiles staged at it where loaded as it finishes.
    `formed`, an fp32 product's matrix's parts past `rhs` (`formed_count`), each its stream; `ranges`, its
    rows' column ranges (gathered as its rows are, `allocations.gathered_streams`); `scale_loads`, `gmm`'s."""
    rows, row_tile, dense, scattered = stores
    lhs, rhs, paired, scales, step_scales, mx_scales, gather = operands
    prologue, prologue_axes, epilogue, epilogue_axes = hooks
    prologue_operands, epilogue_operands = sides
    count = None if formed is None else 1 + len(formed)
    one = (prologue is None and epilogue is None and not forms and not (transpose_rhs or transpose_lhs)
           and all(each is None for each in (paired, joined, scales, step_scales, mx_scales, gather, bounded))
           and not packed_rows and packed_format is None and lhs.dtype == rhs.dtype)
    parts = parts_staged(family, tiles, rhs.dtype, plain=plain and one)
    return gmm_allocations(tiles, family, dtype=rhs.dtype if packed_rows else lhs.dtype, rhs_dtype=rhs.dtype,
                           transpose_rhs=transpose_rhs,
                           prologue_axes=prologue_axes,
                           prologue_dtypes=tuple(side.dtype for side in prologue_operands),
                           epilogue_axes=epilogue_axes,
                           epilogue_dtypes=tuple(side.dtype for side in epilogue_operands), dtypes=dtypes,
                           paired=paired is not None, transpose_lhs=transpose_lhs, packed=scales is not None,
                           step_scaled=step_scales is not None, scale_loads=scale_loads,
                           block_scaled=mx_scales is not None,
                           interpret=interpret, gathered=gather is not None, packed_rows=packed_rows,
                           joined=joined is not None, packed_format=packed_format, forms=forms,
                           products=None if bounded is None else len(bounded.depths),
                           whole=stores_whole(rows, row_tile, dense=dense, scattered=scattered),
                           parts=parts, read=read, formed=count, ranges=ranges), _gmm_streamed(
                               paired, scales, joined, parts, count)


def scale_tile(tiles: Tiles, family: mosaic.Family) -> bool:
    """Both scale streams cover whole tiles. Each CTA holds its rows and all accumulator columns."""
    extents = (tiles.block_m, tile_columns(tiles, family), tiles.block_k)
    return (tiles.splits == 1 and not tiles.swapped
            and all(extent % mosaic_sm100.SCALE_ROWS == 0 for extent in extents))


def _mx_refused(mx_scales, tiles: Tiles, family: mosaic.Family, *, transpose_rhs: bool, plain: bool) -> None:
    """Dew: `gmm`'s refusal of a block-scaled product (`mx_scales`: the rows' and the matrices' scales, one
    every block of depths, `product.block_format`'s, tiled as `tcgen05.scales_layout` lays them out, `[rows /
    128, scale tiles, 32, 16]` and `[groups, width / 128, scale tiles, 32, 16]`, the rows' in the product's
    row order, a gathered product's its tokens' at the table (the caller's gather, `gemm._block_scaled`, row
    4851); FP8 or E2M1 rows times a K-major matrix of theirs, each block of each scaled in the products,
    `mosaic.Issuer.scaled_products`) it does not take: but on a family whose products take block scales, its
    matrix K-major, with no prologue, paired matrix, packed matrix, step scales, transposed rows, exact sums
    or split, its tile whole 128s of rows, of the columns its accumulators hold (`tile_columns`: a CTA
    pair's both, whose matrix scales each CTA holds whole) and of depth (the scales' tiles), each group's
    rows whole 128-row tiles (the caller's). An epilogue reads its sums as any product's (its tensor scales
    applied and its next product's rows quantized there, `gemm.nvfp4_block_finished`, row 12721)."""
    if mx_scales is None:
        return
    if not (family.block_formats and transpose_rhs and plain and scale_tile(tiles, family)):
        raise ValueError(f"a block-scaled product runs on a family whose products take block scales "
                         f"({family.name}'s do not, or its call or {tiles} is not one it takes)")


def spanned_refused(tiles: Tiles, steps: int | None, mx_scales, *, ragged: bool = False) -> None:
    """Dew: `gmm`'s and `tgmm`'s refusal of a tile whose block-scale rings hold several steps a slot
    (`span_refusal`'s), `mx_scales` its block scales or None."""
    if (refusal := span_refusal(tiles, steps, scaled=mx_scales is not None, ragged=ragged)) is not None:
        raise ValueError(refusal)


def span_refusal(tiles: Tiles, steps: int | None, *, scaled: bool, ragged: bool) -> str | None:
    """Why a tile whose block-scale rings hold several steps a slot (`Tiles.scale_span`,
    `mosaic_sm100.ScaleRing`) is no launch's, None where it is one: but a block-scaled product's (`scaled`),
    unsplit, its tiles' walks each `steps` steps from row 0, whole spans, so each slot's steps are one
    tile's, in order (None where a partial last step leaves them unstated); or, `ragged`, walks of any
    steps, each walk's slots its own (`mosaic.ScaleSpans.ragged`: a kernel gradient's groups, whose rows set
    its walks as they run). The one rule its launch (`spanned_refused`) and its planner's legality
    (`grouped_mosaic._Mosaic.candidate`: derivation, pins and picks) read."""
    span = tiles.scale_span
    if span > 1 and (not scaled or tiles.splits != 1 or (not ragged and (steps is None or steps % span))):
        return (f"{tiles}: a scale span of {span} steps a slot is a block-scaled product's, unsplit, its "
                f"tiles' walks whole spans of stated steps, not {steps}")
    return None


def spanned_mx_scales(family: mosaic.Family, tiles: Tiles, mx_scales, dtype, *, interpret=False):
    """Dew: `gmm`'s and `tgmm`'s block scales of `dtype` products as `family`'s scale rings read them
    (`mosaic.Family.scale_spans`, its tile's span, which `spanned_refused` takes): each stream of several
    steps a slot split into its steps of `tiles.block_k` (`mosaic_sm100.spanned_scales`), a ragged span's
    read past the last padded where no tensor copy's bounds read zeros (`interpret`, or a family's loads
    unbounded: `mosaic.Transport.bounded_loads`)."""
    if mx_scales is None:
        return None
    _, per = block_format(dtype)
    past = family.scale_spans.ragged and (bool(interpret) or not family.bounded_loads)
    return mosaic_sm100.spanned_scales(mx_scales, family.scale_spans,
                                       tiles.block_k // per // mosaic_sm100.SCALES_A_ROW, past=past)


def _matrix_scales(scales, matrix, first, count: int, matrices: int, spanned: bool):
    """Dew: matrix `matrix`'s block-scale tiles `count` from tile `first` of its columns' (`[matrices,
    columns / 128, ...]`), or, `spanned`, of a spanned stream's, its bank's `matrices` matrices' tiles one
    axis (`mosaic_sm100.spanned_scales`), each matrix's column tiles in turn: a bank's matrix stride, not
    its call's groups' (a call reading 2 of 8 matrices from its first, row 17455)."""
    if not spanned:
        return scales.at[matrix, pl.ds(first, count)]
    return scales.at[pl.ds(matrix * (scales.shape[0] // matrices) + first, count)]


def _body_reads(tables: tuple, when, into, flagged: bool) -> tuple[tuple, tuple[bool, bool, bool]]:
    """Dew: what a `gmm` kernel's body reads of its scales', MX scales', gather and scatter tables and its
    matrix's formed parts (`tables`) and of a guarded walk's operands (`when`, `into`; `flagged`): their types
    and whether each is given, no traced value, as Mosaic GPU's batching rule keeps the body in its program
    past its trace (a launch record's program held the rows its body closed over: `jax.checking_leaks`)."""
    return jax.tree.map(jax.typeof, tables), (when is not None, into is not None, flagged)


def _gmm_refs(gmems: tuple, tables: tuple, counts: tuple[int, int, int], *, dense: bool,
              beside: "Beside | None", tail, interpret: bool, chained: "Chained | None" = None,
              guarded: tuple = (False, False, False)) -> tuple:
    """Dew: a `gmm` kernel's refs in its operands' order (`_gmm_operands`): its tile table (None where
    `dense`), the rows and the matrix streams (`counts`' first; the first reading matrices side by side,
    `Beside.read`); the step scales', MX scales' and gather table's (`_scale_refs` of `tables`); the
    chained products' (`Chained.read`: the rows' and the matrices' refs, None unchained), the flags its
    tiles are walked by and the ref it stores into
    (`guarded`'s first two: `guarded_walk`'s); and the prologue's and the epilogue's side operands
    (`counts`' others), and the outputs (`_outputs`, through the scatter table; the `into` ref where
    given), a balanced tail's workspace first (`_workspace`), its flags last where `guarded`'s third
    (`flags_declared`)."""
    streamed, *sides = counts
    walked_by, stored_into, flagged = guarded
    table_gmem, gmems = (None, gmems) if dense else (gmems[0], gmems[1:])
    (lhs_gmem, *matrix_gmems), refs = gmems[:1 + streamed], gmems[1 + streamed:]
    (scale_gmems, mx_gmems, gather_gmem, scatter_gmem), refs = _scale_refs(refs, *tables)
    matrix_gmems = tuple(matrix_gmems)
    matrix_gmems, refs = (matrix_gmems, refs) if beside is None else beside.read(matrix_gmems, refs)
    chained_gmems, refs = (None, refs) if chained is None else chained.read(lhs_gmem, matrix_gmems[0], refs)
    when_gmem, refs = (refs[0], refs[1:]) if walked_by else (None, refs)
    into_gmem, refs = (refs[0], refs[1:]) if stored_into else (None, refs)
    prologue_gmems, side_gmems, o_gmems = _split(refs, *sides)
    workspace, o_gmems = (None, o_gmems) if tail is None else (o_gmems[0], o_gmems[1:])
    flags_gmem, o_gmems = (o_gmems[-1], o_gmems[:-1]) if flagged else (None, o_gmems)
    out = _outputs((into_gmem,) if stored_into else tuple(o_gmems), scatter_gmem, interpret)
    return ((table_gmem, lhs_gmem, matrix_gmems), (scale_gmems, mx_gmems, gather_gmem),
            (prologue_gmems, side_gmems, workspace, out, (chained_gmems, when_gmem, flags_gmem)))


def _outputs(o_gmems: tuple, scatter_gmem, interpret: bool) -> tuple:
    """Dew: a `gmm` kernel's outputs, each `stores.Scattered` through `scatter_gmem` where the call has
    one."""
    if scatter_gmem is not None:
        return tuple(stores.Scattered(o_gmem, scatter_gmem, interpret) for o_gmem in o_gmems)
    return o_gmems


def _workspace(tail, launch: tuple) -> tuple:
    """Dew: a balanced tail's partials (`tail.Tail`): each program's, of the tile its range starts inside,
    and each tail tile's first program's (`Family.fixed_up`'s `firsts`, `tail.slots`), a consumer's share of a
    tile each; none without a tail. The launch's first declared output, which it writes whole, each slot a
    partial or, where none fills it, zeros (`_cleared`), as a declared output must be: an element left
    unwritten trips `jax_debug_nans` wherever the launch runs alone. It lives across its launch alone,
    where an operand made for it before (`lax.empty`'s allocation, which no operand ties to the launch)
    XLA's scheduler may place anywhere ahead, every launch's then held at once (row 15796)."""
    tiles, family, programs = launch
    return () if tail is None else (
        jax.ShapeDtypeStruct(tail_workspace(tiles, family, programs, tail), jnp.float32),)


def _cleared(family: mosaic.Family, partials: tuple | None, wg, pair: int, gathered: tuple, program) -> None:
    """Dew: the slots of a balanced tail's workspace (`partials`' first; none without a tail) a segment's tile
    clears (`tail.Tail.segment`'s `cleared`, of its walkers `gathered`, `program`'s), consumer `wg`'s of its
    cluster member's, zeroed as a partial is stored, in the accumulator's layout, whether or not the segment
    walks any of the tile."""
    if partials is None:
        return
    workspace, _, pairs = partials
    _, _, slot, cleared = gathered

    def zeroed(ref) -> None:
        # A tensor-memory family's zeros a chunk of columns at a time, as its partials are left
        # (`moved_partials`), never a whole tile in a thread's registers.
        chunk = (family.chunk_columns(ref.shape[-1]) if family.tensor_columns(ref.shape[-1], 1)
                 else ref.shape[-1])
        for column, span in stores.column_spans(ref.shape[-1], chunk):
            plgpu.store(ref.at[:, pl.ds(column, span)], family.as_tile(family.zeros((ref.shape[0], span))),
                        optimized=False)

    tail_of.clear(tail_of.slots(workspace, mosaic.cluster_index(pair), wg, pairs), program, slot, cleared,
                  zeroed)


def _scale_refs(refs: tuple, step_scales, mx_scales, gather, scatter) -> tuple:
    """Dew: a `gmm` kernel's step scales', MX scales' (each two), gather table's and scatter table's
    references, leading the rest in that order (None where the call has none), and the references after
    them."""
    step, refs = (refs[:2], refs[2:]) if step_scales is not None else (None, refs)
    mx, refs = (refs[:2], refs[2:]) if mx_scales is not None else (None, refs)
    gathered, refs = (refs[0], refs[1:]) if gather is not None else (None, refs)
    scattered, refs = (refs[0], refs[1:]) if scatter is not None else (None, refs)
    return (step, mx, gathered, scattered), refs


def _gathered(gather, tiles: Tiles, dtype, interpret, ranges: int = 1) -> dict:
    """Dew: a gathered product's rows streams (`family.streams`' arguments, `allocations.gathered_streams`:
    its rows' and their further `ranges`'): its producer's gather (`gathered.Ring`), or interpreted, where no
    lane-level copy runs, each row's copies (`Ring.parts`, its slot staged where layout inference lays it
    out, at no stated swizzle: `rings.piece_copies`), that many arrivals at its load barrier; none
    ungathered."""
    names = gathered_streams(gather is not None, ranges)
    if not names:
        return {}
    if not interpret:
        return {'gathered': names}
    copies = rings.piece_copies((tiles.block_m, tiles.block_k), dtype, None, 1)
    return {'copies': dict.fromkeys(names, tiles.block_m * copies)}


def _gmm_walked(lhs, gather, scatter, joined, tiles: Tiles, dtype, transpose_lhs: bool, dense: bool,
                interpret) -> tuple[tuple, int]:
    """Dew: `gmm`'s rows as its schedule walks them (`_walked_rows`), whole tiles where its family stores
    whole tiles, `joined` rows (of `lhs`'s shape) padded as `lhs`: `(lhs, gather, slots, scatter, joined, m,
    extent, held)`, `gather` the table its producer reads and `slots` each entry's divisor (`_row_table`,
    `rings.Rows.slots`), and the rows' unit (`row_unit`)."""
    family = family_of(tiles, dtype)
    unit = row_unit(family, dtype)
    walked_rows = functools.partial(_walked_rows, tiles=tiles, transpose_lhs=transpose_lhs, dense=dense,
                                    bounded=family.bounded_loads and not interpret, family=family,
                                    dtype=dtype, interpret=bool(interpret))
    lhs, read, scatter, m, extent, held = walked_rows(lhs, gather, scatter)
    joined = None if joined is None else walked_rows(joined, None, None)[0]
    gather, slots = (None, 1) if read is None else (read.table, read.slots)
    return (lhs, gather, slots, scatter, joined, m, extent, held), unit


def windowed(family: mosaic.Family, interpret: bool, gathered: bool) -> bool:
    """Dew: whether a grouped `gmm` tile's window of rows ends within its rows operand
    (`row_tiles.GroupInfo.create`'s `rows`): where its family's loads past an operand read no zeros
    (`Family.bounded_loads` false: cp.async's, a TPU core's DMAs; or interpreted, whose slices past an array
    clamp), its rows read where they lie (a gathered product's are its table's, extended instead)."""
    return (not family.bounded_loads or interpret) and not gathered


def _walked_rows(lhs, gather, scatter, tiles: Tiles, *, transpose_lhs: bool, dense: bool,
                 bounded: bool, family: mosaic.Family, dtype, interpret: bool) -> tuple:
    """Dew: `gmm`'s rows as its schedule walks them: `lhs`, or a gathered product's table (`gather`; the
    tokens stay as they are), `m` of them, padded to `output_rows` (whole units of `row_unit`: a TMA
    descriptor's 8; a tile's rows where its family stores whole tiles), and the rows its row tiles read
    (`extent`): `(lhs, gather, scatter, m, extent, held)`, `held` the rows its row-bearing operands are
    allocated to. The rows past the routed ones, the padding among them, are a last group, whose tiles store
    zeros; a group's tiles start at its first row (`tile_groups`), so a tile reads up to a tile's rows past
    the last group's first (`row_tiles.row_extent`). Where the loads read zeros past an operand's rows
    (TMA's) the operands stay as they are. Elsewhere (cp.async's loads, a TPU core's DMAs, the interpreter's
    slices, which clamp rather than read zeros) a grouped tile's window ends within its rows (`windowed`),
    so they are extended to a tile at most (an operand shorter than one), where they had been copied a
    tile's rows longer each call (an A100's 8-group 4096 x 2048 x 768 forward's rows, its peak held past
    Triton's: row 14309). A dense call's tiles start at whole row tiles, so it reads to its last tile's end
    alone, no copy where its rows fill whole tiles (on an A100 that copy was a visible share of Llama 3 8B
    o's forward). A gathered or scattered call's table takes the extent: its gather table as the launch
    reads it (`_row_table`: its steps' entries read within it, interpreted extended to the extent), its
    scatter table extended with rows stored nowhere (`stores.Scattered`), so every step's plain loads of its
    entries lie within it (a 128-row lhs of groups [120, 8] at 64-row tiles read rows 120 to 183
    unpredicated on an A100, cp.async's loads), and a scattered call's rows too where its loads past them
    read no zeros (row 14177: an MoE decode's down projection copied its 8 rows to 64 on a TMA family
    before)."""
    row_axis = 1 if transpose_lhs else 0
    walked, axis = (lhs, row_axis) if gather is None else (gather, 0)
    m, unit = output_rows(walked.shape[axis], tiles, family, dtype), row_unit(family, dtype)
    row_tile = tiles.block_m * tiles.cluster
    tabled = gather is not None or scatter is not None
    extent = (m if bounded and not tabled else axes.whole(m, row_tile) if dense
              else max(m, row_tile) if not tabled else row_tiles.row_extent(m, row_tile, unit))
    held = m if bounded else extent
    if gather is None:
        lhs = rows_extended(lhs, row_axis, held)
    else:
        gather = _row_table(gather, lhs.shape[row_axis], extent, interpret=interpret, family=family,
                            least=row_tile)
    if scatter is not None:
        scatter = jnp.pad(scatter.astype(jnp.int32), (0, extent - scatter.shape[0]), constant_values=-1)
    return lhs, gather, scatter, m, extent, held


def _row_table(gather, rows: int, extent: int, *, interpret: bool, family: mosaic.Family,
               least: int) -> Gather:
    """A gather of `rows` tokens (an int32 table or a `Gather`) as a launch on `family` reads it, `gmm`'s and
    `tgmm`'s alike, a `Gather` in range. One stated in range its table as given where each entry's row is
    its quotient by its slots taken as it is read (`rings.Rows.slots`: Blackwell's load warps'
    `mosaic.Transport.bounds_entries`, or interpreted), no table of rows formed apart (a mixture of experts'
    sorted slots); else its rows (`Gather.rows`), those of any other normalized to `[0, rows - 1]` as
    `lhs[gather]` reads them (a negative one from the end, every one clipped) before native row loads
    (`gathered.row_copies` sign-extends int32 indices to int64, row 5391), a slot a row. A launch reading
    each step's entries within the table (`bounds_entries`, a past one read at its last) takes it as it is
    but where it holds fewer than a step's rows (`least`); any other (cp.async's producers, or interpreted,
    whose slices clamp rather than reading past) extended to `extent` entries, each pad reading the first
    token."""
    stated = gather if isinstance(gather, Gather) else Gather(gather)
    bounded = family.bounds_entries and not interpret
    if stated.in_range and (bounded or interpret):
        table, slots = stated.table.astype(jnp.int32), stated.slots
    elif stated.in_range:
        table, slots = stated.rows.astype(jnp.int32), 1
    else:
        indices = stated.rows.astype(jnp.int32)
        table, slots = jnp.clip(jnp.where(indices < 0, indices + rows, indices), 0, max(rows - 1, 0)), 1
    return Gather(rows_extended(table, 0, least if bounded else extent), slots, in_range=True)


def _tables_refused(gather, scatter, tiles: Tiles, family: mosaic.Family, *, dense: bool,
                    transpose_lhs: bool) -> None:
    """Dew: `gmm`'s refusal of a gathered product (`gather`) but on a family that gathers rows beside the
    matrix's whole loads (`Family.gathers_rows`, `gathers_alone`), of no transposed rows or dense call (a
    prologue runs fused on the gathered rows in the mainloop, row 5391), and of a scattered one (`scatter`)
    but a grouped call's on such a family (its stores `stores.staged_rows`': a pair's CTAs each its own rows
    from its row start, `_gmm_scheduled`)."""
    gathers = family.gathers_rows and family.gathers_alone
    if gather is not None and (dense or transpose_lhs or not gathers):
        raise ValueError(f"a gathered product's rows are a ring family's gather, with no "
                         f"transposed rows or dense call, not {tiles}'s")
    if scatter is not None and (dense or not gathers):
        raise ValueError(f"scattered rows are a grouped call's on a ring family, not {tiles}'s")


def _tgmm_tables_refused(tables: tuple, tiles: Tiles, family: mosaic.Family, *, dense: bool,
                         k_major: bool, step_scaled: bool) -> None:
    """Dew: `tgmm`'s refusal of a gathered operand (`tables`, each operand's) but on a family that gathers
    rows, of no rows-contiguous layout, step scales or dense call."""
    if any(table is not None for table in tables) and (
            dense or k_major or step_scaled or not (family.gathers_rows and family.gathers_alone)):
        raise ValueError(f"a gathered kernel gradient's rows are a ring family's gather, with no "
                         f"rows-contiguous layout, step scales or dense call, not {tiles}'s")


def depth_masked(prologue, tile, *sides):
    """Dew: `prologue` of a stage `tile` and its side tiles, the last a vector over the depth of ones where
    the call's depth runs and zeros past it (`grouped_mosaic.MosaicGmm._aligned_operands`' padding), its
    result zeroed past it: the padding's zeros go into the product as its own, where a prologue of them (a
    reciprocal's infinities) would make NaNs of them."""
    *own, valid = sides
    transformed = prologue(tile, *own)
    # The vector broadcast straight to the tile's shape, as a side vector's arithmetic broadcasts it: a
    # `[1, depth]` reshape between took no layout Mosaic GPU infers ("Tiling rank different than broadcast
    # result rank, (8,) vs (1, 64)", the GEMM compile gate's unaligned projection on sm90).
    return jnp.where(valid > 0, transformed, jnp.zeros_like(transformed))


def pair_takes(tiles: Tiles, family: mosaic.Family) -> bool:
    """Dew: whether `tiles` is a tile of a family whose products span a pair
    (`mosaic.Transport.pairs_product`) where it is one: its cluster the pair, each CTA's columns at most its
    half of one product (`mosaic.Issuer.widest_product`, tcgen05's 256 over a pair); any tile on another
    family."""
    if not family.pairs_product:
        return True
    widest = family.widest_product
    return tiles.cluster == family.cluster and (widest is None or tiles.block_n <= widest)


def pair_refuses(tiles: Tiles, family: mosaic.Family, *, transpose_lhs: bool, exact_sums: bool,
                 scaled: bool, parts: tuple, rewritten: bool = False) -> bool:
    """Dew: whether a pair's product (`mosaic.Transport.pairs_product`) refuses a call at `tiles`: any but
    a plain one's at a pair's tile (`pair_takes`), its step views its operands' blocks alone, each matrix's
    the pair's (`_gmm_views`: a paired product's second matrix too, its accumulators beside the first's in
    tensor memory; `_tgmm_scheduled`) or a product's gathered rows each CTA's own (`gathered.Committed`'s
    `paired`), so none of `parts` (a prologue, a kernel gradient's gathered steps: each CTA's columns of a
    step's rows, which no partitioned gather splits), no scales `scaled`
    names (a packed matrix's, step scales; the pair streams both products' block scales through
    `mosaic_sm100.PairedScaleRing`), transposed rows, exact sums, a split or a stage its
    family's role rewrites (`rewritten`, `rewrites`: the pair's persist sums and prepares nothing,
    `mosaic_sm100`). The one statement `gmm`'s and `tgmm`'s refusals (`_pair_refused`) and a
    launch's candidate (`grouped_matmul._Mosaic.candidate`) read, so a derivation never takes a tile its
    call refuses."""
    return family.pairs_product and (not pair_takes(tiles, family) or transpose_lhs or exact_sums or scaled
                                     or rewritten or tiles.splits > 1
                                     or any(part is not None for part in parts))


def _pair_refused(tiles: Tiles, family: mosaic.Family, *, transpose_lhs: bool, exact_sums: bool,
                  scaled: bool, parts: tuple, rewritten: bool = False) -> None:
    """Dew: `gmm`'s and `tgmm`'s refusal of a pair's product a pair refuses (`pair_refuses`)."""
    if pair_refuses(tiles, family, transpose_lhs=transpose_lhs, exact_sums=exact_sums, scaled=scaled,
                    parts=parts, rewritten=rewritten):
        raise ValueError(f"a pair's product is a pair's tile's, of no prologue, transposed rows, gathered "
                         f"steps, scales, exact sums, split or rewritten stage, not {tiles}")


def _gmm_shape_refused(lhs, rhs, tiles: Tiles, extents: tuple, interpret, *, dtype, columns: int,
                       dense: bool, first, paired, transpose_rhs: bool, transpose_lhs: bool, exact_sums: bool,
                       parts: tuple, ranges: int = 1) -> None:
    """Dew: `gmm`'s refusals of its call's shape at `tiles` (`_gmm_refused`, its last step and column tile
    partial where `partial_runs`), of a cooperative pair (`_pair_refused`), of its tables
    (`_tables_refused`); `parts` the call's prologue, packed matrix's scales, step and block scales, gather
    and scatter tables; `dtype` the products' operands'; a transposed lhs but a dense call's of no
    prologue; rows in `ranges` column ranges but a prologue's (`ranged_refused`)."""
    prologue, scales, step_scales, mx_scales, gather, scatter = parts
    if transpose_lhs and (not dense or prologue is not None):
        raise ValueError("a transposed lhs is a dense call's without a prologue")
    ranged_refused(lhs, tiles.block_k, ranges, prologue is None or None, scales, step_scales, mx_scales,
                   tiles.splits > 1 or None)
    family = family_of(tiles, dtype)
    plain = all(each is None for each in (scales, step_scales, mx_scales))
    _gmm_refused(rhs, tiles, extents, columns=columns, dense=dense, first=first, paired=paired,
                 partial=partial_runs(tiles, dtype, interpret, transpose_rhs=transpose_rhs, plain=plain,
                                      gathered=gather is not None, scattered=scatter is not None))
    # A pair takes an MX product's block scales (`mosaic_sm100.PairedScaleRing`), no other scales.
    _pair_refused(tiles, family, transpose_lhs=transpose_lhs, exact_sums=exact_sums,
                  scaled=scales is not None or step_scales is not None, parts=(prologue,))
    _tables_refused(gather, scatter, tiles, family, dense=dense, transpose_lhs=transpose_lhs)


def _gmm_refused(rhs, tiles: Tiles, extents: tuple, *, columns: int, dense: bool, first, paired,
                 partial: tuple[bool, bool] = (False, False)) -> None:
    """Dew: `gmm`'s refusal of a call its launch does not take: a dense product of several matrices, a stack
    read from its first matrix but a grouped product's (a pair's second stack read alike: each matrix stream
    reads its tile's `TileGroup.matrix`, the stack's from `first`), a paired matrix not its product's shape,
    or extents (`rows`, `depth`, `matrices`, the matrix's depth, `width`) its tile's step and `columns`
    (`tile_columns`) do not divide but where its last step and column tile run `partial` (`partial_runs`), no
    deeper or wider than the call."""
    rows, k, matrices, k2, n = extents
    if dense and matrices != 1:
        raise ValueError("a dense product takes one matrix")
    if first is not None and dense:
        raise ValueError("a stack read from its first matrix is a grouped product's")
    if paired is not None and paired.shape != rhs.shape:
        raise ValueError(f"a paired matrix {paired.shape} is not its product's {rhs.shape}")
    depth = k % tiles.block_k == 0 or (partial[0] and tiles.block_k <= k)
    width = n % columns == 0 or (partial[1] and columns <= n)
    if k != k2 or not (depth and width):
        raise ValueError(f"a [{rows}, {k}] x [{matrices}, {k2}, {n}] product does not take {tiles}")


def partial_step(dtype) -> int:
    """Dew: the step a depth no step divides takes with its last step partial (`partial_runs`): one swizzled
    tile of `dtype`, a copy of the rows' block one tile along its depth."""
    return swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES)


def partial_runs(tiles: Tiles, dtype, interpret, *, transpose_rhs: bool, plain: bool = True,
                 gathered: bool = False, scattered: bool = False) -> tuple[bool, bool]:
    """Dew: whether `gmm` at `tiles` runs a depth, and a width, its tile does not divide as it is, its last
    step and column tile partial, no padded copy (row 5299): where its family's loads past an operand read
    zeros and its stores past it are dropped (`Family.bounded_loads`: a TMA descriptor's bounds), a plain
    matrix (no packed, step- or block-scaled one), never interpreted (an interpreted slice clamps), and each
    TMA copy of a partial dimension one tile along every tiled dimension but its first, which Mosaic GPU's
    view then describes untiled with the array's true extents (the fork's `launch_context`): a depth where the
    step is one swizzled tile (`partial_step`) and the rows are not gathered (a producer's gather copies by
    cp.async, unbounded); a width where the stores are not scattered (piecewise, unbounded) and the matrix
    lies `[width, depth]` (`transpose_rhs`) or its copy is one swizzled tile wide (`tile_columns`: a CTA
    pair's both halves; each CTA's copy of its half of the pair's block partitioned under a partial extent by
    the fork from post84, row 5727); on a family whose products read the staged blocks by descriptor
    (`Issuer.operands_in_registers` False: wgmma's, tcgen05's), staged at the widest swizzle, a step's copy
    one tile along its depth, where a family reading them into registers is staged narrower by layout
    inference (mma.sync.fed's 32-byte rows on an sm120: a 64-deep step four 16-element tiles), and a partial
    depth's rows no more than one copy moves along a dimension (`Family.copy_extent`). Elsewhere the
    launch's call is padded to whole tiles (`grouped_matmul._Mosaic. _aligned`), as it is where a stride is no
    whole 16 bytes, which no TMA copy takes."""
    family = family_of(tiles, dtype)
    bounded = family.bounded_loads and not family.operands_in_registers and not interpret and plain
    one = partial_step(dtype)
    # A partial depth's untiled copy of the rows' block is a CTA's whole rows tall, one dimension of the
    # copy's box, which TMA bounds (`Family.copy_extent`: an H100's 384 x 64 forward of a 200-deep call failed
    # to lower); a partial width's copies are the matrix's one-tile blocks and each consumer's output share.
    tall = family.copy_extent is not None and tiles.block_m > family.copy_extent
    # A cluster's copy of the rows' block is multicast in halves, each one half its depth's swizzled tile:
    # its partial depth's untiled view is no whole tile of the half (an H100's 64 x 32 pair over a 200-deep
    # dense forward failed to lower: "a multiple of its tiling 32, but got 200"), so it is padded.
    paired = tiles.cluster > 1
    # The products' two staged operands take one swizzle (`swizzling.swizzle_for`): the matrix's block
    # (`[depth, width]`, or `[width, depth]` where it lies so) at its rings' swizzle where its rows are no
    # whole widest swizzles (`ring_family.staged_swizzle`: 96 bf16 columns at 64 bytes), else the one its
    # products read its rows at (`Issuer.right_swizzle`: a 64-row tcgen05 product's halves', 64 bytes, a
    # row a step deep where the matrix lies `[width, depth]`). Where that
    # is narrower than the widest swizzle's, a step is two of its tiles deep in the rows' block, and in the
    # matrix's where it lies `[width, depth]`, and a matrix lying `[depth, width]` copies two tiles wide:
    # their partial last step or column tile no copy's untiled view takes (an H100's one-warpgroup 64 x 32
    # tile over a 200-deep dense forward; a B200's 64 x 64 tcgen05 tile over a frontier step's reverse, 144
    # deep: "a multiple of its tiling 32"), so each is padded; a matrix's block narrower than a step stages
    # its columns narrower still.
    # The TMA descriptor addresses each CTA's matrix stream (`allocations.gmm`).
    # The two-CTA product joins the two blocks only after the copies.
    columns = tile_columns(tiles, family)
    block = (tiles.block_n, tiles.block_k) if transpose_rhs else (tiles.block_k, tiles.block_n)
    stated = ring_family.staged_swizzle(block, dtype, tiles.sharing)
    swizzle = family.right_swizzle(dtype, block[-1]) if stated is None else stated
    staged = swizzling.swizzle_columns(dtype, swizzle)
    narrow = staged < one or (not transpose_rhs and columns < one)
    return (bounded and not gathered and tiles.block_k == one and not tall and not paired and not narrow,
            bounded and not scattered and (transpose_rhs or (columns == one and staged == one)))


def _unrolled(prologue, packed_rows: bool, exact_sums: bool) -> bool:
    """Dew: whether a `gmm` walk takes a rotation of its ring a trip (`rings.stepping`): where its step is
    its products and its waits, small enough that a rotation unrolled takes fewer instructions an HGMMA;
    not a step that rewrites its rows (a `prologue`'s, a packed matrix's decode, `packed_rows`), nor an
    exactly summed step (its product apart, its IEEE add beside the running sum), a rotation of which
    spilled as the ring deepened (row 3620: FP8 at 128 x 128 x 128 spilled at five stages and more at six,
    slower than at four)."""
    return prologue is None and not packed_rows and not exact_sums


def _dtypes_of(arrays) -> tuple:
    """Dew: each of `arrays`' dtype."""
    return tuple(array.dtype for array in arrays)


def _gmm_views(lhs_gmem, matrix_gmems: dict, prologue_gmems, group, row_start, column_tile, *,
               tiles: Tiles, groups: int, transpose_rhs: bool, axes_of: dict, first=0,
               transpose_lhs: bool = False,
               scale_gmems=None, scale_per: int = 1, mx_gmems=None, gather_gmem=None,
               gather_slots: int = 1, packed_rows: bool = False, chained_gmems: tuple | None = None,
               packed_format: str | None = None) -> dict:
    """Dew: `gmm`'s streams' views at a tile (`group`'s rows from `row_start`, `column_tile`;
    `rings.viewed`): its rows', its group's matrix's (each of `matrix_gmems`, by stream: a paired
    `j` each one's `first + j`-th depth block (`first` a balanced tail's program's first step); a
    `transpose_lhs` call's rows as `[depth, rows]` blocks. On a family whose products span a pair
    (`mosaic.Transport.pairs_product`), the rows' and the matrix's views are the pair's (`rings.Paired`):
    its two row tiles from the group's block and its columns (`tile_columns`), each multiprocessor loading
    its half. With `packed_rows`, the rows are a packed matrix's (`gmm`'s): its words' streams and its
    scales' at the tile's rows."""
    rows = pl.ds(row_start, tiles.block_m)
    family = family_of(tiles, _products_dtype(lhs_gmem, matrix_gmems, packed_rows))
    matrix_index = rhs_index(transpose_rhs)
    # The joined rows (`gmm`'s `joined`) are viewed as the rows are.
    joined = matrix_gmems.get(JOINED)
    matrix_gmems = {name: gmem for name, gmem in matrix_gmems.items() if name != JOINED}
    if family.pairs_product:
        pair_rows = pl.ds(group.block_start, tiles.block_m * tiles.cluster)
        columns = tile_columns(tiles, family)
        halves = {'rows': lhs_gmem, **({} if joined is None else {JOINED: joined})}
        # A gathered product's rows where its table says, each CTA its own rows of the pair's tile.
        gathered_views = {} if gather_gmem is None else {'rows': (lhs_gmem, lambda j: rings.Rows(
            gather_gmem, row_start, (first + j,), 1, tiled=True, slots=gather_slots))}

        def paired(j):
            return rings.Paired(matrix_index(first + j), 0 if transpose_rhs else 1)

        # An MX product's scale tiles at step j (`PairedScaleRing`): its rows' split as its rows are, each CTA
        # its own 128-row tile's, and its matrix's the pair's column tiles', each CTA loading them all.
        scale_views = {} if mx_gmems is None else mosaic_sm100.block_scale_views(
            mx_gmems[0].at[pl.ds(group.block_start // 128, pair_rows.size // 128)],
            _matrix_scales(mx_gmems[1], group.matrix, column_tile * (columns // 128), columns // 128,
                           matrix_gmems['matrix'].shape[0], family.scale_spans.b_scales > 1),
            lambda j: first + j, paired=True, spans=family.scale_spans)
        # Matrices side by side (`BesideRefs`): the column tile's own matrix's block of the pair's columns,
        # chosen as the pair's rings load it (`rings.Among`), each CTA its half of the chosen block.
        return {**{name: (gmem.at[pair_rows], lambda j: rings.Paired((0, first + j), 0))
                   for name, gmem in halves.items() if name not in gathered_views}, **gathered_views,
                **{name: (gmem.columns(group.matrix, column_tile, paired) if isinstance(gmem, BesideRefs)
                          else (matrix_columns(gmem.at[group.matrix], column_tile, block_n=columns,
                                               transpose_rhs=transpose_rhs), paired))
                   for name, gmem in matrix_gmems.items()}, **scale_views}
    # A product's rows and matrix: each its block of a ref and its step's index, ordinary or chained.
    row_block, row_step = (lambda gmem: gmem.at[rows]), (lambda j: (0, first + j))
    matrix_of = functools.partial(matrix_columns, column_tile=column_tile, block_n=tiles.block_n,
                                  transpose_rhs=transpose_rhs)
    matrix_block, matrix_step = ((lambda gmem: matrix_of(gmem.at[group.matrix])),
                                 (lambda j: matrix_index(first + j)))

    # Chained products' rows and matrices the same views, each step's from the product it falls in
    # (`Chained.view`, its step translated to the product's own).
    chained_rows, chained_matrices = (None, None) if chained_gmems is None else chained_gmems
    def gathered(j):
        # A gathered product's rows where its table says (a row a run), the tile's at every step.
        return rings.Rows(gather_gmem, row_start, (first + j,), 1, tiled=True, slots=gather_slots)

    lhs_view = ((lhs_gmem.at[:, rows], lambda j: (first + j, 0)) if transpose_lhs
                else chained_rows.view(row_block, row_step, first) if chained_rows is not None
                else (row_block(lhs_gmem), row_step) if gather_gmem is None else (lhs_gmem, gathered))
    # Each stream's view and its step's block index (`(row, column)` of a matrix, four of a scale tile's).
    matrices: dict[str, Any] = {
        name: (gmem.columns(group.matrix, column_tile, matrix_step) if isinstance(gmem, BesideRefs)
               else chained_matrices.view(matrix_block, matrix_step, first)
               if name == 'matrix' and chained_matrices is not None
               else (matrix_block(gmem), matrix_step))
        for name, gmem in matrix_gmems.items() if not (packed_rows and name == 'scales')}
    groups_of = (packing.packed_blocks(packed_format, tiles.block_k) if packed_format is not None
                 else tiles.block_k // 128)
    rows_views = {'rows': lhs_view, **({} if joined is None else {JOINED: (row_block(joined), row_step)})}
    if packed_rows:
        scales_view = ({} if packed_format is not None
                       else {'scales': (matrix_gmems['scales'].at[rows], lambda j: (0, first + j))})
        rows_views = {**{f'words_{q}': (lhs_gmem.at[rows], lambda j, q=q: (0, groups_of * (first + j) + q))
                         for q in range(groups_of)}, **scales_view}
    elif 'scales' in matrix_gmems or packed_format is not None:
        # A packed matrix's words, a stream for each block of sixteen words a column of a step (a 128-deep
        # group's NVFP4, a 256-deep one's ternary, three of a 128-deep window group's): step j's block q at
        # the tile's columns.
        words = matrices.pop('matrix')[0]
        matrices |= {f'words_{q}': (words, lambda j, q=q: (0, groups_of * (first + j) + q))
                     for q in range(groups_of)}
    if scale_gmems is not None and not scales_of.windowed(family):
        # Its rows' scales and its matrix's columns', a step's row of each (`step_scales`): the rows' at the
        row_scales, column_scales = scale_gmems
        block, _ = scales_of.column_block(column_tile, tiles.block_n, scale_per)
        matrices['row_scales'] = (row_scales.at[:, rows], lambda j: (first + j, 0))
        matrices['column_scales'] = (column_scales.at[group.matrix], lambda j: (first + j, block))
    if mx_gmems is not None:
        # An MX product's scale tiles at step j: its rows' 128-row tiles from the tile's (whole tiles: a
        # group's rows are whole 128s) and its matrix's at the tile's columns.
        row_scales, matrix_scales = mx_gmems
        tile_scales = tiles.block_n // 128
        matrices |= mosaic_sm100.block_scale_views(
            row_scales.at[pl.ds(row_start // 128, tiles.block_m // 128)],
            _matrix_scales(matrix_scales, group.matrix, column_tile * tile_scales, tile_scales,
                           matrix_gmems['matrix'].shape[0], family.scale_spans.b_scales > 1),
            lambda j: first + j, spans=family.scale_spans)
    # A side operand by group at the tile's group (`axes.at_group`), its groups' axis indexed away; a
    # gathered range's rows the rows' (`GatheredRange`).
    return {**rows_views, **matrices,
            **{f'side_{i}': (prologue_gmems[i].ref,
                             lambda j, blocks=prologue_gmems[i].offset // tiles.block_k: gathered(j + blocks))
               if isinstance(prologue_gmems[i], GatheredRange)
               else (prologue_gmems[i].at[axes.placed(side_axes, {'rows': rows} | axes.at_group(
                         side_axes, prologue_gmems[i].shape, _side_group(group, groups)))],
                     lambda j, side_axes=side_axes: axes.placed(axes.held(side_axes), {'rows': 0}, first + j))
               for i, side_axes in axes_of.items()}}


def _products_dtype(lhs, matrices: dict, packed_rows: bool):
    """Dew: the dtype `gmm`'s products take, which names its family: its rows', or its matrix's where the
    rows are a packed matrix's words (`packed_rows`) or codes each stage converts into its dtype
    (`packed.converted`), or fp32 rows formed into the bf16 parts the matrix's are (`formed_count`)."""
    matrix = matrices['matrix']
    if isinstance(matrix, BesideRefs):
        return lhs.dtype
    formed = jnp.dtype(lhs.dtype) == jnp.float32 and jnp.dtype(matrix.dtype) == jnp.bfloat16
    return (matrix.dtype if packed_rows or formed or packing.converted(matrix.dtype, lhs.dtype)
            else lhs.dtype)


def _sector_read(family: mosaic.Family, prologue, operands: tuple, axes_of: tuple, stepping: str
                 ) -> tuple[Callable | None, tuple]:
    """Dew: `prologue` and its side `operands` as a step reads a side vector from global memory (`_reads`, a
    family that does not copy vectors): one narrower than 32 bits read at fp32, its loads whole 32-byte
    sectors (a bf16 depth vector's slice on mma.sync failed to lower, row 15309), and rounded back exactly to
    its own dtype before the prologue reads it, which sees it as called (`_narrowed`)."""
    _, read, _ = stepped_sides(family, axes_of, stepping)
    widened = {i for i in read if jnp.dtype(operands[i].dtype).itemsize < 4}
    if prologue is None or not widened:
        return prologue, operands
    dtypes = tuple(jnp.dtype(operand.dtype) if i in widened else None for i, operand in enumerate(operands))
    return (functools.partial(_narrowed, prologue, dtypes),
            tuple(operand.astype(jnp.float32) if i in widened else operand
                  for i, operand in enumerate(operands)))


def _narrowed(prologue, dtypes: tuple, tile, *sides):
    """Dew: `prologue` on its side tiles, each widened for its read (`_sector_read`) back at its own dtype."""
    return prologue(tile, *(side if dtype is None else side.astype(dtype)
                            for side, dtype in zip(sides, dtypes, strict=True)))


def _reads(prologue_gmems, prologue_axes: tuple, read: tuple, group, groups: int) -> dict:
    """Dew: the prologue side vectors a step reads from global memory (`read`, by operand), one by group at
    the tile's `group` of `groups` (`_side_group`, `axes.at_group`)."""
    return {i: prologue_gmems[i].at[axes.placed(prologue_axes[i], axes.at_group(
        prologue_axes[i], prologue_gmems[i].shape, _side_group(group, groups)))] for i in read}


def _side_group(group, groups: int):
    """Dew: the group a tile reads its side operands by group at (`axes.at_group`): its own, the unrouted
    rows' the last's, as XLA's program reads them (`axes.at_rows`)."""
    return jnp.minimum(group.group_id, groups - 1)


def _summed(family: mosaic.Family, tiles: Tiles, exact_sums: bool, accumulators: tuple) -> dict:
    """Dew: a launch's persist arguments of its sums: its `accumulators`, and a window's steps where it sums
    exactly on a family that sums its windows itself (`mosaic.Family.sums_in_persist`, `summed_window`); no
    accumulators where an exactly summed walk carries its running sums itself on any other
    (`_walked_products`), so a family holding them (a TPU core's VMEM) holds none (`Allocations.carried`)."""
    if not exact_sums:
        return {'accumulators': accumulators}
    if family.sums_in_persist:
        return {'accumulators': accumulators, 'summed': family.summed_window(tiles.block_k)}
    return {'accumulators': ()}


def _walked_products(family: mosaic.Family, walk, step, held: tuple, exact_sums: bool,
                     prefetch: Callable | None = None) -> tuple:
    """Walk the products (`_gmm_step`) into the accumulators of the shapes its launch holds
    (`Allocations.held`, the one statement its persist reads too), summed in fp32 or via `exact_sums` IEEE
    running sums."""
    if not exact_sums or family.sums_in_persist:
        _, accs = walk(step, None, held, **({} if prefetch is None else {'prefetch': prefetch}))
        return accs

    def exact_step(index, slots, running, accumulators):
        _, totals = step.func(index, slots, None, running, **step.keywords, summed=True)
        return totals, accumulators

    running, _ = walk(exact_step, tuple(family.zeros(shape) for shape in held), ())
    return running


def _idle(tiles: Tiles, group: "row_tiles.GroupInfo", row_start, consumer) -> jax.Array | None:
    """Whether `consumer`'s share lies outside its group's rows (`issued_unless`); None if sharing == 1."""
    if tiles.sharing == 1:
        return None
    first = row_start + tiles.share_row(consumer)
    return (first >= group.actual_end) | (first + tiles.share <= group.actual_start)


def uses_row_bound(family: mosaic.Family, tiles: Tiles, dtype, *, dense: bool,
                   staged_rows: bool = False) -> bool:
    """Single bounded-MMA eligibility rule shared by `_row_bound` and `pricing.bounded_registers` (rows 5623,
    7091): one-consumer grouped non-fp32 `gmm` on an issuer overriding `Issuer.bounded`."""
    return (not staged_rows and not dense and tiles.sharing == 1
            and jnp.dtype(dtype) != jnp.float32 and type(family).bounded is not mosaic.Issuer.bounded)


def _row_bound(family: mosaic.Family, tiles: Tiles, dtype, group: "row_tiles.GroupInfo", row_start,
               dense: bool) -> jax.Array | None:
    """Live rows `[0, rows)` of a one-consumer grouped tile before its group's end (`uses_row_bound`)."""
    if not uses_row_bound(family, tiles, dtype, dense=dense):
        return None
    return jnp.clip(group.actual_end - row_start, 0, tiles.block_m).astype(jnp.int32)


def _gmm_step(index, slots, nothing, accumulators, *, family: mosaic.Family, prologue, prologue_axes: tuple,
              fixed_tiles: dict, read_tiles: dict, mine_rows, transpose_rhs: bool, matrices: dict,
              interpret: bool, first=0, summed: bool = False, transpose_lhs: bool = False,
              decoded=None, scaling=None, block_scaled: bool = False, packed_rows: bool = False, idle=None,
              chosen=None, prefetched=None, boundary: Callable | None = None,
              packed_format: str | None = None, block_k: int = 0, formed: int | None = None):
    """Dew: a consumer's step of the cooperative `gmm` (`mosaic.Family.walk`): its half of the rows' slot,
    transformed by the prologue on its side tiles (the streamed ones' slots, the fixed ones' `fixed_tiles`, a
    depth vector the family does not copy read at step `index` from global memory: `read_tiles`), times each
    of `matrices`' slot into its accumulator (a paired product's two); with `summed`, each product summed
    apart into its accumulator, the running sum (`_walked_products`' exact sums,
    `mosaic.Issuer.summed_apart`). The prologue's value stays in registers, where the products take it as
    their left operand (warpgroup MMA's register operand A, mma.sync's fragments): rewritten into the stage
    and read back, the gated prologue of a Llama-3-8B gate_up ran far behind its plain product on an H100 (row
    1336). With `decoded` (a packed matrix's, `packed.Decoding`), the step decodes its stage of words and
    scales, or its share of them, into the stage's buffer (`packed.stage_decoded`), published and met before
    its products read it as the matrix's stage. With `packed_rows`, its rows' slots hold a packed matrix's
    words and scales, its half of them decoded in registers into the products' left operand
    (`packed.rows_decoded`), as a prologue's value. `matrices` maps each matrix's stream to its rows' (the
    rows', or the joined rows' for a joined pair's paired matrix: `gmm`'s `joined`). With `idle` (`_idle`),
    its products issued only where its rows meet its group's. With `chosen` (a bounded walk's `Chained`),
    its one matrix's products issued into the accumulator of the product the step falls in alone, from that
    product's first step on (`Issuer.added_onto`), each product's sum its own (`chained.guarded_walk`). With
    `boundary` (the walk's prefetch, `_gmm_prefetch`: a plain step's one product), its product issued from
    its `prefetched` first fragments, the next step's read under its last (`Issuer.products_across`),
    returning its carry beside them. With `formed` (`formed_count`), its half of the fp32 rows' slot formed in
    registers into that many bf16 parts (`Family.formed`), each term's product (`product.terms`) with the
    matrix's parts' slots issued into the step's own sum, added into the running sum (exact sums)."""
    read = {name: slots[name] for name in matrices if decoded is None or decoded.converts_rows}
    if decoded is not None and not decoded.converts_rows:
        decode_layout = None if interpret or not family.budgets_registers else family.layout
        read['matrix'] = decoded.decode(index, slots, interpret, layout=decode_layout, family=family)
        family.published()
        decoded.met()
    oriented = _oriented(read, matrices, transpose_rhs)
    # This warpgroup's half of the rows, held in registers where a step rewrites them: a packed matrix's
    # decoded, or the prologue's transform of its slot.
    left = None
    if packed_rows:
        rows_layout = None if interpret or not family.budgets_registers else family.layout
        if packed_format is not None:
            words = [slots[f'words_{q}'].at[mine_rows]
                     for q in range(packing.packed_blocks(packed_format, block_k))]
            left = packing.rows_decoded(words, None, interpret, layout=rows_layout, fmt=packed_format)
        else:
            words = [slots[f'words_{q}'].at[mine_rows] for q in range(slots['scales'].shape[1] // 8)]
            left = packing.rows_decoded(words, slots['scales'].at[mine_rows], interpret, layout=rows_layout)
    elif prologue is not None and not prologue_rewritten(family, prologue):
        # A prologue its family's own role rewrites the stage by (`_prologue_stage`) leaves it read as staged.
        stage = slots['rows']
        depth = stage.shape[1]
        tiles_of = {i: fixed_tiles[i] if i in fixed_tiles
                    else read_tiles[i].at[pl.ds((first + index) * depth, depth)] if i in read_tiles
                    else slots[f'side_{i}'] for i in range(len(prologue_axes))}
        left = _transformed(prologue, prologue_axes, stage.at[mine_rows][...], tiles_of, 'rows', mine_rows)
    # A consumer whose rows lie outside its group issues none, whatever its products' form (`_idle`).
    def issued(acc, issue):
        return issue() if idle is None else family.issued_unless(idle, acc, issue)

    if formed is not None:
        assert summed, "an fp32 product's parts sum each step apart (`formed_count`)"
        stage, (total,) = slots['rows'].at[mine_rows], accumulators
        rows = stage[...] if interpret or not family.budgets_registers else family.tile_of(stage)
        parts = family.formed(rows, formed, interpret)
        streams = dict.fromkeys(('matrix', *formed_streams(formed)))
        right = tuple(_oriented(slots, streams, transpose_rhs).values())

        def terms_issued(acc):
            # Every part held at once, so no product waits on another's (`deferred_products`): the sum's
            # read waits on them all (`Issuer.summed`).
            for i, j in terms(formed, formed):
                acc = family.deferred_products(acc, parts[i], right[j])
            return acc

        return nothing, (issued(total, lambda: total + family.summed(total.shape, terms_issued)),)
    if left is not None:
        if summed:
            return nothing, tuple(
                issued(total, lambda total=total, name=name, left=left:
                       total + family.registers_product(left, oriented[name]))
                for total, name in zip(accumulators, matrices, strict=True))
        return nothing, tuple(issued(acc, lambda acc=acc, name=name, left=left: family.register_products(
            acc, (left,), oriented[name])) for acc, name in zip(accumulators, matrices, strict=True))
    rows_of = _rows_of(slots, matrices, mine_rows, transpose_lhs)
    if decoded is not None and decoded.converts_rows:
        rows_of = dict.fromkeys(matrices, decoded.decode(index, slots, interpret, family=family,
                                                         rows=mine_rows))
    if summed:
        scale = None if scaling is None else scaling(index, slots)
        return nothing, tuple(
            issued(total, lambda total=total, name=name:
                   family.summed_apart(total, rows_of[name], oriented[name], scale))
            for total, name in zip(accumulators, matrices, strict=True))
    if chosen is not None:
        (name,) = matrices
        step = first + index
        which = chosen.which(step)

        def chosen_issue(product, acc):
            # The product's sum from its own first step on, issued at its steps alone (`issued_one_of`).
            acc = family.added_onto(acc, step > chosen.starts[product])
            return issued(acc, lambda: family.products(acc, rows_of[name], oriented[name]))

        return nothing, family.issued_one_of(which, accumulators, chosen_issue)
    if block_scaled:
        return nothing, tuple(family.scaled_products(acc, rows_of['matrix'], oriented[name],
                                                     (slots['a_scales'], slots['b_scales']))
                              for acc, name in zip(accumulators, matrices, strict=True))
    if boundary is not None:
        ((acc,), (name,)) = accumulators, matrices
        acc, following = family.products_across(acc, rows_of[name], oriented[name], prefetched, boundary)
        return (nothing, (acc,)), following
    return nothing, tuple(
        issued(acc, lambda acc=acc, name=name: family.products(acc, rows_of[name], oriented[name]))
        for acc, name in zip(accumulators, matrices, strict=True))


def _oriented(read, matrices: dict, transpose_rhs: bool) -> dict:
    """Dew: a `_gmm_step`'s matrices as its products read them, `read` their slots (a packed matrix's
    decoded)."""
    return {name: read[name].transpose((1, 0)) if transpose_rhs else read[name] for name in matrices}


def _rows_of(slots, matrices: dict, mine_rows, transpose_lhs: bool) -> dict:
    """Dew: each of a `_gmm_step`'s matrices' rows: this warpgroup's half of the rows' stage (the only half
    its MMA reads, a `[depth, rows]` stage's transposed), or the joined rows' for the paired matrix
    (`matrices`' stream)."""
    stage = slots['rows']
    mine = stage.at[:, mine_rows].transpose((1, 0)) if transpose_lhs else stage.at[mine_rows]
    return {name: mine if stream == 'rows' else slots[stream].at[mine_rows]
            for name, stream in matrices.items()}


def _gmm_prefetch(family: mosaic.Family, matrices: dict, rows, transpose_rhs: bool) -> Callable:
    """Dew: the walk's prefetch of a plain `_gmm_step`'s slots (`prefetches_fragments`): its untransposed
    rows and its matrix in the step's own orientation (`prefetches`)."""
    (name,) = matrices

    def prefetch(slots):
        rows_of = _rows_of(slots, matrices, rows, transpose_lhs=False)
        oriented = _oriented(slots, matrices, transpose_rhs=transpose_rhs)
        return family.first_fragments(rows_of[name], oriented[name])

    return prefetch

def _transformed(prologue, axes_of: tuple, mine: jax.Array, tiles_of: dict, halved: str, half) -> jax.Array:
    """Dew: `mine`, this warpgroup's half of a stage read into registers, transformed by the prologue on its
    side tiles (`tiles_of`, by operand) cut to the same half along the `halved` launch axis, a side operand by
    group's at each of its rows (`axes.by_rows`), each read where the prologue first uses it
    (`hooks.lazily_called`: a sum of many ranges holds a few of their tiles at once), in the stage's dtype."""
    rows = mine.shape[0]

    def cut(ref, side_axes) -> tuple:
        def read(value):
            return axes.by_rows(value, side_axes, rows)

        return jax.eval_shape(read, jax.ShapeDtypeStruct(ref.shape, ref.dtype)), lambda: read(ref[...])

    loads = tuple(cut(tiles_of[i].at[axes.placed(axes.held(side_axes), {halved: half})], side_axes)
                  for i, side_axes in enumerate(axes_of))
    return lazily_called(prologue, mine, loads).astype(mine.dtype)


def _rewritten(family: mosaic.Issuer, prologue, axes_of: tuple, mine, tiles_of: dict, halved: str,
               half) -> None:
    """Dew: `mine` rewritten in place by the prologue (`_transformed`), read in its family's accumulator
    layout (`Family.tile_of`); its reader publishes the writes (`mosaic.Family.published`). Read
    unannotated, Mosaic's layout inference seeds a shared-memory load from the warpgroup MMAs' 64- and
    128-row layouts, none of which tiles a 32-row step of `tgmm`'s transposed stage on mma.sync, and
    exhausts its search (a normed kernel gradient's 64 x 128 x 32 tile on sm120 and sm100)."""
    written_back(family, mine, _transformed(prologue, axes_of, family.tile_of(mine), tiles_of, halved, half))


def _split(refs: tuple, prologue: int, epilogue: int) -> tuple:
    """Dew: a kernel's refs after its operands: the prologue's side operands, the epilogue's, the outputs."""
    return refs[:prologue], refs[prologue:prologue + epilogue], refs[prologue + epilogue:]


def prologue_rewritten(family: mosaic.Family, prologue) -> bool:
    """Dew: whether `gmm`'s prologue rewrites each step's rows stage in its family's own role
    (`mosaic.Family.rewrites_in_persist`, tcgen05's rewriting warpgroup, `persist`'s `prepared`), the
    products reading the stage as rewritten, where its consumers issue no products to take the prologue's
    value in registers (mma.sync's fragments), or where its family's producer rewrites it behind its loads
    for consumers that would (`rewrite_producer`: wgmma's, whose register operand ran an H100's
    Llama-3-8B qkv behind its plain product). The one decision: the kernel's role and its
    planning's (`grouped_matmul._Mosaic.rewritten`)."""
    return prologue is not None and (family.rewrites_in_persist or family.rewrite_producer is not None)


class LaunchRoles(NamedTuple):
    """Dew: a GEMM launch's roles as its emitter runs them and its planner and producer ladder price them
    (`launch_roles`): its family, the warpgroups a role of the family's own rewriting its stage runs beside
    its consumers (`rewriters`), its raised warpgroups (its consumers and those), all its warpgroups (a
    producer's beside them, `mosaic.Family.warpgroups`) and the registers its producer lowers to
    (`producer_registers`)."""

    family: mosaic.Family
    rewriting: int
    raised: int
    warpgroups: int
    producer: int | None


def launch_roles(tiles: Tiles, family: mosaic.Family, rewritten: bool, kernel: str = GMM) -> LaunchRoles:
    """Dew: the roles a launch of `kernel` at `tiles` on `family` runs, its stage rewritten by its family's
    own role where `rewritten` (`LaunchRoles`): the one statement its emitter, its planner
    (`grouped_mosaic._Mosaic.launch_roles`) and its producer ladder (`producers`) read."""
    rewriting = rewriters(family, rewritten)
    raised = tiles.warpgroups + rewriting
    return LaunchRoles(family, rewriting, raised, family.warpgroups(raised),
                       producer_registers(tiles, family, rewritten, kernel))


def rewriters(family: mosaic.Family, rewritten: bool) -> int:
    """Dew: the warpgroups a launch whose stage a role of its family's own rewrites (`rewritten`) runs beside
    its consumers: tcgen05's rewriting warpgroup (`mosaic.Family.rewrites_in_persist`), sized as one; none
    where its producer rewrites it (`mosaic.Family.rewrite_producer`), or none rewrites it."""
    return int(rewritten and family.rewrites_in_persist)


def producer_registers(tiles: Tiles, family: mosaic.Family, rewritten: bool, kernel: str = GMM) -> int | None:
    """Dew: the registers a launch's producer lowers to (`kernel`'s): its tile's (`Tiles.producers`), no
    fewer than its family's rewrite's where its producer rewrites the stage behind its loads (`rewritten`,
    `mosaic.Family.rewrite_producer`), the kernel's, its persist's and its planner's alike."""
    stated = tiles.producers.of(kernel)
    if not rewritten or family.rewrites_in_persist or family.rewrite_producer is None:
        return stated
    return max(stated or 0, family.rewrite_producer)


def rewrites(family: mosaic.Family, k_major: bool, unstaged: bool) -> bool:
    """Dew: whether `tgmm`'s stage is rewritten by its family's own role (`mosaic.Family.rewrites_in_persist`,
    a role beside its consumers): its loads' rows, gathered by its load warp's tables or not
    (`gathered.Committed`), never a k-major launch's whole steps of one group or a stage read as loaded
    (`rows_unstaged`); its products' warp reads no tile, so a gathered stage's neighbouring groups' rows are
    masked there (row 1376). The one decision: the kernel's role and its planning's (`_Mosaic.rewritten`)."""
    return family.rewrites_in_persist and not k_major and not unstaged
