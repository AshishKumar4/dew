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
width]` over rows sorted by group (with `transpose_rhs`, `[groups, width, depth]`), and `tgmm`, each
group's rows transposed times their cotangent rows, `[groups, depth, width]`.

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
import math
from collections.abc import Callable
from typing import Any

import jax
import numpy as np
from jax import lax, numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels import generation, grouped_launch, tuning
from dew.nn.kernels.templates import (
    after_walk,
    axes,
    bodies,
    cost as unit_cost,
    mosaic,
    outputs,
    rings,
    stores,
    swizzling,
    tail as tail_of,
)
from dew.nn.kernels.templates.gemm import (
    no_depth,
    packed as packing,
    quantized,
    row_tiles,
    rows_extended,
    rows_padded,
    sides_extended,
    sides_padded,
    step_scales as scales_of,
)
from dew.nn.kernels.templates.gemm.allocations import (
    GATHERED_STREAMS,
    JOINED,
    Allocations,
    gathered_rings,
    gmm_allocations,
    multicast,
    operand_streams,
    stepped_sides,
    stores_whole,
    tgmm_allocations,
)
from dew.nn.kernels.templates.gemm.beside import (
    Beside,
    BesideRefs,
    matrix_columns,
    rhs_index,
    stored as stored_beside,
)
from dew.nn.kernels.templates.gemm.boundaries import (
    stage_rewrite,
    step_origin,
    stepped_rows,
    zero_neighbours_of,
    zeroed_atoms,
    zeroing_columns,
)
from dew.nn.kernels.templates.gemm.chained import (
    Chained,
    flag_row,
    flags_declared,
    guarded_walk,
    walked_again,
)
from dew.nn.kernels.templates.gemm.hooks import NO_READ_OUT, read_out
from dew.nn.kernels.templates.gemm.pricing import (
    Walk,
    dense_tail,
    family_of,
    fixes_up,
    gmm_walk,
    prefetch_held,
    row_grid,
    tail_workspace,
    tgmm_walk,
    tile_columns,
    tile_rows,
)
from dew.nn.kernels.templates.gemm.row_tiles import TMA_ROWS, output_rows, row_unit
from dew.nn.kernels.templates.gemm.tiling import GMM, GUARDED_GMM, TGMM, Tiles
from dew.nn.kernels.templates.product import SCALE_DEPTH

APPROX_MATH = False
"""Whether a GEMM launch compiles its special functions in the hardware's approximate forms
(`mosaic.Family.kernel`'s `approx_math`): never, a product's prologue and epilogue held to their accurate
forms (`operation_work.ACCURATE_FORMS`, which a fused region's price counts them in, `fused_gemm.priced`)."""

MOVES = True
"""Dew: whether a GEMM launch's schedule moves registers between its roles (`mosaic.Family.kernel`'s
`moves`): always, until its register models match ptxas at no move (row 5704: at the entry share ptxas
spilled the wgmma paired forward at 128 x 128 x 64, three stages, a pair, priced 160 against its 176; the
tcgen05 consumers' 112 to 192 against 64 to 112), where the move rule (`resources.moves_registers`) would
have its models decide."""


def gmm(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array, *, tiles: Tiles, transpose_rhs: bool,
        out_dtype, multiprocessors: int, interpret: bool | plgpu.InterpretGPUParams = False,
        prologue=None, prologue_operands: tuple = (), prologue_axes: tuple = (), epilogue=None,
        epilogue_operands: tuple = (), epilogue_axes: tuple = (),
        out_dtypes: tuple | None = None, dense: bool = False,
        paired: jax.Array | None = None, joined: jax.Array | None = None, exact_sums: bool = False,
        transpose_lhs: bool = False, first: jax.Array | None = None,
        scales: jax.Array | None = None, step_scales: tuple | None = None, mx_scales: tuple | None = None,
        gather: jax.Array | None = None, scatter: jax.Array | None = None, packed_rows: bool = False,
        registers: int | None = None, shared: int | None = None, balanced: bool | tail_of.Tail = True,
        beside: tuple = (), chained: tuple = (), packed_format: str | None = None, out_forms: tuple = ()
        ) -> jax.Array | tuple[jax.Array, ...]:
    """Each group's rows of `lhs` `[rows, depth]` times its matrix of `rhs`, `[groups, depth, width]` or with
    `transpose_rhs` `[groups, width, depth]`: `[rows, width]` in `out_dtype`, unrouted tail rows zeroed.
    With `dense`, one matrix multiplies every row without a grouped schedule. With `paired`, a second matrix
    of `rhs`'s shape multiplies into a second accumulator passed to `epilogue` or returned in `out_dtypes`;
    with `joined`, `lhs @ rhs + joined @ paired` (`_joined_refused`).
    With `transpose_lhs` (a dense call without a prologue), `lhs` is `[depth, rows]`, its blocks read
    transposed by the products: a product whose rows are the call's weight (its swapped orientation,
    `Tiles.swapped`). With `first`, an int32 scalar, `rhs` is a stack of more matrices than `group_sizes` has
    groups, group `g` reading matrix `first + g` where it lies (a banked layer's experts); the grid and the
    tile table are the groups'. With `scales`, `rhs` is an NVFP4 matrix's (`formats.NvFp4`), read transposed:
    its E2M1 codes eight a uint32 in the staged order (`[groups, width, depth / 8]`) and `scales` its blocks'
    E4M3 scales (`[groups, width, depth / 16]`); each step decodes its stage exactly into bfloat16 (each code
    times its block's scale over `bits.NVFP4_OWED`, `packed.stage_decoded`), so the product is the rows times
    those values, the deferred factor the caller's. Its depth step is whole 256s and its width tile whole 64s,
    with no hooks, pair, exact sums, cluster or split. With `packed_rows` too, the NVFP4 matrix is `lhs`
    (`[width, depth / 8]` words, `scales` `[width, depth / 16]`), the products' rows, and `rhs` the call's
    rows (`[1, rows, depth]`, read transposed): a decode-sized product swapped (row 5387), each step's rows
    decoded in registers into the products' left operand (`packed.rows_decoded`, `packed.rows_taken`). With
    `step_scales` (`row_scales` `[depth / 128, rows]`, `column_scales` `[groups, depth / 128, width / c]`,
    fp32), each 128-deep step's exactly summed partial is multiplied by its rows' scales and its group's
    scales of its columns, `c` columns a scale, before it is added (`xla_products.step_scaled`: DeepSeek-V3's
    blockwise FP8, row 4518); its step is 128 deep, with no hooks, pair, packed matrix or split. With
    `mx_scales`, an MX product (`_mx_refused`; row 4519). With `gather` (int32 `[rows]`), row `i` is
    `lhs[gather[i]]`, read where it lies by the producer (`gathered.Ring`; interpreted, `Ring.parts`); with
    `scatter` (int32 `[rows]`, a permutation), row `i` lands at the outputs' row `scatter[i]`, once
    (`stores.Scattered`): a mixture of experts' sort and its undoing fused into the loads and the stores (row
    1376), each refused as `_tables_refused` says.

Dew: `prologue(tile, *side_tiles)` transforms each `[block_m, block_k]` tile of `lhs` (a cooperative
    tile's consumer, half its rows) in its shared memory stage before the warpgroup MMA reads it;
    `epilogue(acc, *side_tiles)` each fp32 accumulator tile (a cooperative consumer's, half its rows),
    returning one output or a tuple of them (`out_dtypes`). A side operand's dimensions follow the launch
    axes its `*_axes` entry names, 'rows' and 'depth' for the prologue's, 'rows' and 'columns' for the
    epilogue's, each brought to shared memory by TMA. On a family whose products span a pair of
    multiprocessors (`mosaic.Transport.pairs_product`, tcgen05's pair), a tile is the pair's: twice
    `tiles.block_m` rows by twice `tiles.block_n` columns, each multiprocessor storing its own rows.
    `registers` and `shared` state its launch's register model (`mosaic.Family.kernel`'s;
    `grouped_matmul._Mosaic`'s prices), and `balanced` whether its registers hold a balanced last wave's
    merge (`grouped_matmul._Mosaic.balanced`), its tail unbalanced where they do not. With `beside`, further
    matrices whose products the launch takes with `rhs`'s side by side, each its own output (`Beside`: q, k
    and v's projections, row 6794). With `chained`, `(rows, matrix)` products summed with `lhs @ rhs` over
    their depths end to end, in order (`Chained`: a multi-matrix input gradient, row 8282; its overflowing
    tiles again, `guarded_walk`)."""
    fam = family_of(tiles, dtype := _products_dtype(lhs, {'matrix': rhs}, packed_rows))
    block_n = tile_columns(tiles, fam)
    if transpose_lhs and (not dense or prologue is not None):
        raise ValueError("a transposed lhs is a dense call's without a prologue")
    (k, rows), (matrices, k2, n) = lhs.shape if transpose_lhs else lhs.shape[::-1], rhs.shape
    g = matrices if group_sizes is None else group_sizes.shape[0]
    k2, n = (n, k2) if transpose_rhs else (k2, n)
    side_by_side = Beside.taken((rhs, *beside), tiles, fam, transpose_rhs=transpose_rhs,
                                parts=(prologue, epilogue, paired, joined, scales, step_scales, mx_scales,
                                       gather, scatter, transpose_lhs or None, packed_rows or None))
    n = n if side_by_side is None else side_by_side.width
    linked = Chained.taken(lhs, rhs, chained, tiles, fam, transpose_rhs=transpose_rhs,
                           parts=(prologue, epilogue, paired, joined, scales, step_scales, mx_scales, gather,
                                  scatter, transpose_lhs, packed_rows, first, exact_sums, side_by_side))
    k, k2 = packing.packed_depth(k, k2, n, rhs, tiles, packed_rows=packed_rows, scales=scales,
                                 packed_format=packed_format, transpose_rhs=transpose_rhs, prologue=prologue,
                                 paired=paired, transpose_lhs=transpose_lhs, lhs=lhs, family=fam, dense=dense)
    if packed_format is None:
        packing.refused(lhs, rhs, scales, tiles, fam, packed_rows=packed_rows, dense=dense,
                        transpose_rhs=transpose_rhs, transpose_lhs=transpose_lhs,
                        hooked=(prologue, epilogue, paired), depth=k2, width=n)
    packed_flag = scales if scales is not None else packed_format
    _gmm_shape_refused(lhs, rhs, tiles, (rows, k, matrices, k2, n), interpret, dtype=dtype, columns=block_n,
                       dense=dense, first=first, paired=paired, transpose_rhs=transpose_rhs,
                       transpose_lhs=transpose_lhs, exact_sums=exact_sums,
                       parts=(prologue, packed_flag, step_scales, mx_scales, gather, scatter))
    epilogue, epilogue_axes, epilogue_operands = _joined(
        joined, lhs, paired, (epilogue, epilogue_axes, epilogue_operands), transpose_lhs=transpose_lhs,
        parts=(prologue, packed_flag, step_scales, mx_scales, gather), packed_rows=packed_rows)
    k, rows = k if linked is None else linked.depth, rows if gather is None else gather.shape[0]
    dtypes, forms = quantized.typed_outputs(out_dtypes or (out_dtype,), out_forms, tiles, dense=dense)
    if 0 in (k, rows):
        return no_depth.outputs(side_by_side, (rows, n), group_sizes, paired, scatter, dtypes, out_dtypes,
                                (epilogue, epilogue_operands, epilogue_axes), forms)
    _gmm_forms_refused(tiles, family_of(tiles, dtype), k, n, mx_scales, step_scales,
                       parts=(prologue, epilogue, paired, scales), transpose_rhs=transpose_rhs,
                       transpose_lhs=transpose_lhs, exact_sums=exact_sums)
    walked, unit = _gmm_walked(lhs, gather, scatter, joined, tiles, dtype, transpose_lhs, dense, interpret)
    lhs, gather, scatter, joined, m, extent, held = walked
    row_tile = tiles.block_m * tiles.cluster
    table = None if dense else row_tiles.grouped_table(group_sizes, m, row_tile, first, unit)
    step_scales, per = scales_of.walked(step_scales, n, block_n, extent)
    prologue, prologue_operands = _sector_read(fam, prologue, sides_extended(prologue_operands, prologue_axes,
                                                                             held), prologue_axes, 'depth')
    epilogue_operands = sides_extended(epilogue_operands, epilogue_axes, held)
    can_balance = dense and tiles.splits == 1 and not (beside or packed_format) and paired is scales is None
    tail = _dense_tail(tiles, dtype, (m, n, k), (lhs.dtype.itemsize, rhs.dtype.itemsize), multiprocessors,
                       balanced=can_balance and balanced, stored=quantized.stored_bytes(dtypes, forms))
    walked = row_grid(tiles, fam, m, 0 if dense else g) * -(-n // block_n) * tiles.cluster * tiles.splits
    walk = functools.partial(
        _gmm_mainloop, lhs, rhs, table, (m, n, k, g), tiles=tiles, transpose_rhs=transpose_rhs,
        dtypes=dtypes if tiles.splits == 1 else (jnp.dtype(jnp.float32),), interpret=interpret, dense=dense,
        paired=paired, joined=joined, exact_sums=exact_sums, transpose_lhs=transpose_lhs, scales=scales,
        step_scales=step_scales, scale_per=per, mx_scales=mx_scales, gather=gather, scatter=scatter,
        stored=None if scatter is None else rows, packed_rows=packed_rows, registers=registers, shared=shared,
        beside=side_by_side, beside_matrices=beside, chained=linked, packed_format=packed_format, forms=forms,
        chained_operands=_chained_walked(chained, tiles, dtype, transpose_lhs, dense, interpret), rows=rows)
    outs = walk(multiprocessors=launched(fam, multiprocessors, walked, tail),
                hooks=(prologue, prologue_axes, epilogue, epilogue_axes), tail=tail,
                sides=(prologue_operands, epilogue_operands), flagged=linked is not None or tiles.splits > 1)
    if linked is not None:
        outs = guarded_walk(walk, outs, tiles, len(linked.depths),
                            launched(fam, multiprocessors, walked * linked.narrowed))
    return _gmm_outputs(walk, outs, (tiles, launched(fam, multiprocessors, walked // tiles.splits)), dtypes,
                        rows, forms, several=bool(out_dtypes or beside))


def _gmm_outputs(walk: Callable, outs: tuple, split: tuple, dtypes: tuple, rows: int, forms: tuple, *,
                 several: bool) -> jax.Array | tuple:
    """`gmm`'s outputs from its `walk`'s `outs`, each its first `rows` along its own rows
    (`quantized.trimmed`): a depth split's (`split`, its tiles and the programs one run's share of its walk
    takes) its runs' merged (`_split_merged`); a tuple where the call asks `several` (`out_dtypes`, matrices
    side by side), else its one output."""
    tiles, programs = split
    if tiles.splits > 1:
        outs = _split_merged(walk, outs, tiles, programs, dtypes)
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
    meets the other's before either is whole, so each sum stays as finite as the product's alone (base
    review F2), and each product's promotion window is its own: a paired product's input gradient, the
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
    (`quantized.stored_bytes`), `plain` as `pricing.dense_tail`'s."""
    if isinstance(balanced, tail_of.Tail):
        if not fixes_up(tiles, dtype):
            # A ping-pong tile's consumers each finish their own tiles, a tcgen05 accumulator stays in tensor
            # memory: no program adds another's partial of a tile there (`pricing.fixes_up`).
            raise ValueError(f"a balanced tail is a tile's whose programs fix it up, not {tiles}'s")
        return balanced
    if not balanced:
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
    running tiles a window of the walk's order: on an A100, a program a tile ran 0.37x and 0.43x the
    persistent walk's time on Mixtral-8x7B's down and DeepSeek-V3's gate input gradients, 0.80x and 0.90x
    on Mixtral's and Qwen3-30B-A3B's gate forwards, 0.88-0.95x on four grouped kernel gradients and 0.63x on
    Qwen3-32B's gate_up input gradient (a 51200-deep walk), and 0.99-1.03x on three shorter dense rows, the
    outputs bitwise equal (NS-P8-WALK-a100, NS-P8-WALK2-a100). A persistent walk of fewer tiles than its
    residency holds programs launches a program a tile, no more: its idle programs, resident beside the
    walking ones, ran a GH200's 32 x 768 -> 3072 product's 48 tiles at three programs a multiprocessor in
    21-40 us where 132 programs ran them in 9-11 (row 14225, M-NG-80c-gh200)."""
    if tail is not None:
        return multiprocessors
    return min(multiprocessors, max(walked, 1)) if not family.walks_scoped else max(walked, 1)


class _SideAwaits:
    """A gmm walk's epilogue side tiles copied before each tile's walk and awaited in its epilogue
    (`Family.loading`), their latency under its products, where `early`: a family whose tiles finish one
    after another (one accumulator turn), whose last tile's finish has read a consumer's staging before the
    next tile's copies refill it; tcgen05's two turns finish a tile while the next walks, and a balanced
    tail's finish, which a fix-up may trace twice, loads its own, so neither issues early. Each tile's await
    passes from its `issue` to its `finish`: every family's walk traces a consumer's tile's finish right
    after its issue (`persistent.consumed`), so the await a finish takes is its own tile's."""

    def __init__(self, family: mosaic.Family, sides: tuple, *, early: bool):
        self.family, self.sides, self.early, self.waits = family, sides, early, []

    def issue(self, tile, wg, *, active: bool, part, share_row, g) -> None:
        """An active tile's side copies for consumer `wg`, issued now where `early`."""
        if active and self.early:
            origins, group = _side_origins(tile, part=part, share_row=share_row, g=g)
            copies, held = _side_copies(self.sides, origins, group, wg)
            self.waits.append(self.family.loading(copies, **held))

    def awaited(self, active: bool) -> Callable | None:
        """The await an active tile's finish takes, its own tile's copies'; None where none were issued."""
        return self.waits.pop() if active and self.waits else None


@tuning.lowered_once(('shape', 'tiles', 'transpose_rhs', 'dtypes', 'multiprocessors', 'interpret', 'hooks',
                      'dense', 'tail', 'exact_sums', 'transpose_lhs', 'scale_per', 'stored', 'packed_rows',
                      'registers', 'shared', 'beside', 'chained', 'flagged', 'packed_format', 'forms',
                      'rows'))
def _gmm_mainloop(lhs, rhs, table, shape: tuple, *, tiles: Tiles, transpose_rhs: bool, dtypes: tuple,
                  multiprocessors: int, interpret, hooks: tuple, sides: tuple, dense: bool = False,
                  transpose_lhs: bool = False, paired: jax.Array | None = None,
                  joined: jax.Array | None = None, tail=None, exact_sums: bool = False,
                  scales: jax.Array | None = None, step_scales: tuple | None = None, scale_per: int = 1,
                  stored: int | None = None, packed_rows: bool = False, registers: int | None = None,
                  mx_scales: tuple | None = None, gather=None, scatter=None, shared: int | None = None,
                  beside: "Beside | None" = None, beside_matrices: tuple = (), when=None, into=None,
                  chained=None, chained_operands: tuple = (), flagged: bool = False,
                  packed_format: str | None = None, forms: tuple = (), rows: int | None = None) -> tuple:
    """Dew: `gmm` on its family's bundle (`family_of`), owning the operands' streams, their staging and the
    stores (`mosaic.Family.persist`): `tiles.warpgroups` consumer roles, each its share of the rows by all the
    columns, one MMA a step (two: CUTLASS's cooperative split). Each consumer's prologue rewrites
    its share of the rows' slot, its epilogue takes its share of each side tile. `lhs` is padded; `table` is
    `tile_groups`' at the pair's rows (`gmm`). At `tiles.cluster` 2 a pair of multiprocessors runs two row
    tiles of one group, loading its matrix block once (`Family.streams`' multicast), both walking each pair's
    steps; products spanning the pair take its blocks (`_gmm_views`). A `paired` matrix streams beside the
    first, its blocks times the same rows' (or `joined` rows') into a second accumulator. With a balanced
    `tail` (a dense product's), the tiles past the whole waves share their steps over the programs, the last
    program to arrive at a tile adding its partials and storing it (`tail.Tail`, `mosaic.Family.fixed_up`);
    `chained` on: `guarded_walk`'s (a replay: no products of the model's)."""
    family = family_of(tiles, _products_dtype(lhs, {'matrix': rhs}, packed_rows))
    decode = packed_format or packing.decode_of(lhs.dtype, rhs.dtype)
    (prologue, prologue_axes, epilogue, epilogue_axes), (prologue_operands, epilogue_operands) = hooks, sides
    (m, n, k, g), block_m, block_n = shape, tiles.block_m, tile_columns(tiles, family)
    consumers, pair, part = tiles.warpgroups, tiles.cluster, (tiles.share, block_n)
    pairs = multiprocessors // pair
    stepped, read, fixed = stepped_sides(family, prologue_axes, 'depth')
    rewritten, bounded = prologue_rewritten(family, prologue), None if when is None else chained
    producer, rewriting = producer_registers(tiles, family, rewritten), rewriters(family, rewritten)
    allocations = _gmm_allocated(tiles, family, (lhs, rhs, paired, scales, step_scales, mx_scales, gather),
                                 hooks, sides, dtypes, transpose_rhs=transpose_rhs, packed_rows=packed_rows,
                                 transpose_lhs=transpose_lhs, interpret=bool(interpret), joined=joined,
                                 packed_format=packed_format, forms=forms, bounded=bounded,
                                 stores=(m, block_m * pair, dense, scatter is not None))
    matrices, streamed = _gmm_streamed(paired, scales, joined)
    reading = read_out(family, part, dtypes, forms, tiles.staging, epilogue)
    walk = gmm_walk(tiles, family, rows=m, called=rows, width=n, depth=k, groups=None if dense else g)
    def body(*gmems):
        (table_gmem, lhs_gmem, matrix_gmems), (scale_gmems, mx_gmems, gather_gmem), refs = _gmm_refs(
            gmems, (step_scales, mx_scales, gather, scatter), (len(streamed), len(prologue_operands),
                                                                len(epilogue_operands)),
            dense=dense, beside=beside, tail=tail, interpret=bool(interpret), chained=chained,
            guarded=(when is not None, into is not None, flagged))
        prologue_gmems, side_gmems, workspace, out, (chained_gmems, when_gmem, flags_gmem) = refs
        ready = None if tail is None else family.partials_ready((pair, pairs, consumers), bool(interpret))
        schedule = functools.partial(
            _gmm_scheduled, table_gmem=table_gmem, lhs_gmem=lhs_gmem, splits=tiles.splits, grid=walk.grid,
            matrix_gmems=dict(zip(streamed, matrix_gmems, strict=True)), prologue_gmems=prologue_gmems,
            shape=(m, walk.steps, g), tiles=tiles, dense=dense, tail=tail, programs=pairs,
            transpose_rhs=transpose_rhs, axes_of={i: prologue_axes[i] for i in stepped}, traced=exact_sums,
            interpreted=bool(interpret), transpose_lhs=transpose_lhs, packed_rows=packed_rows,
            scale_gmems=scale_gmems, scale_per=scale_per, mx_gmems=mx_gmems, gather_gmem=gather_gmem,
            when_gmem=when_gmem, chained_gmems=chained_gmems, bounded=bounded, packed_format=packed_format)
        stepped_at = functools.partial(
            _gmm_stepped_at, family=family, tiles=tiles, dtype=lhs.dtype, prologue=(prologue, prologue_axes),
            matrices=matrices, transpose=(transpose_lhs, transpose_rhs), interpret=bool(interpret),
            mx=mx_scales is not None, packed_rows=packed_rows, packed_format=packed_format, dense=dense,
            chosen=bounded, scaled=(step_scales is not None, scale_per, block_n), exact_sums=exact_sums,
            held=prefetch_held(tiles, k, lhs.dtype, generation.gpu_target()))
        def scope(side_smems, side_barriers, fixed_smems, fixed_barriers, decoded, *, streams):
            sides = tuple(zip(side_gmems, epilogue_axes, side_smems, side_barriers, strict=True))
            awaits = _SideAwaits(family, sides, early=bool(sides) and tail is None and family.turns == 1)
            def issue(wg, tile, walk, *, active):
                group, row_start, *_ = tile
                if tail is not None and not active:
                    return None  # past its program's range: another program walks the tile
                fixed_refs = [smem.at[wg] for smem in fixed_smems]
                if active and not rewritten:
                    _fixed_loaded(family, prologue_gmems, prologue_axes, fixed, fixed_refs, fixed_barriers,
                                  wg=wg, rows=pl.ds(row_start, block_m))
                awaits.issue(tile, wg, active=active, part=part, share_row=tiles.share_row(wg), g=g)
                step, prefetch = stepped_at(
                    wg, tile, fixed_tiles=dict(zip(fixed, fixed_refs, strict=True)),
                    read_tiles=_reads(prologue_gmems, prologue_axes, read, group, g),
                    decoded=packing.decoding(decoded, tiles, wg, bool(interpret), weight_fmt=decode))
                return _walked_products(family, walk, step, allocations.held, exact_sums, prefetch)
            def finish(wg, tile, accs, store, *, active):
                _cleared(family, None if tail is None else (workspace, ready, pairs), wg, pair, *tile[4:6])
                if (tail is not None or when is not None) and not active:
                    return  # another program's tile, or one a bounded walk's flags name not (`guarded_walk`)
                finished = functools.partial(
                    _gmm_finished, accs, wg=wg, store=store, family=family, part=part,
                    share_row=tiles.share_row(wg), m=m, g=g, dense=dense, row_tile=block_m * pair,
                    whole=allocations.whole or any(form is not None and form.transposed for form in forms),
                    reading=reading, epilogue=epilogue, flags=(flags_gmem, pair, tiles.sharing, tiles.splits),
                    sides=sides, awaited=awaits.awaited(active),
                    partials=None if tail is None else (workspace, ready, pairs))
                stored_beside(finished, tile, out, beside)
            walks = (tiles.splits * walk.grid[0] * walk.grid[1],) if tail is None else (tail.segments, pairs)
            family.persist(streams, walks, schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=allocations.outputs, interpret=bool(interpret),
                           in_flight=family.in_flight, unrolled=_unrolled(prologue, packed_rows, exact_sums),
                           **_summed(family, tiles, exact_sums, allocations.held), producer=producer,
                           whole=allocations.whole, **({'pingpong': True} if tiles.pingpong else {}),
                           chunks=tiles.stated(allocations.outputs, family), exchanged=allocations.exchanged,
                           **_prologue_rewrite(rewritten, family, prologue, (prologue_axes, prologue_gmems),
                                               (stepped, read, fixed), (fixed_smems, fixed_barriers), g))
        family.scoped(scope, *allocations.staged,
                      streams=family.streams(allocations.blocks, tiles.stages, tiles.sharing,
                                             multicast=multicast(tiles, family, allocations.shared),
                                             swizzles=None if step_scales is None else scales_of.SWIZZLES,
                                             joined=operand_streams(rewritten),
                                             **_gathered(gather, tiles, lhs.dtype, interpret)))
    out_type = (*_workspace(tail, (tiles, family, pair * pairs)), *(() if into is not None else (*_declared(
        lhs, rhs, gather, (m, n, stored), tiles.splits, dtypes, transpose_lhs, transpose_rhs, beside,
        beside_matrices, forms), *((flags_declared(walk.grid, tiles),) if flagged else ()))))
    operands = _gmm_operands(lhs, rhs, paired, scales, step_scales, mx_scales, gather, scatter, joined,
                             beside_matrices, (chained_operands, when, into))
    called = (*(operands if dense else (table, *operands)), *prologue_operands, *epilogue_operands)
    kernel = family.kernel(body, out_type=out_type, grid=(multiprocessors // pair,), grid_names=("programs",),
                           consumers=consumers + rewriting, producer=producer, resident=tiles.programs,
                           interpret=interpret, approx_math=APPROX_MATH, cluster=pair, registers=registers,
                           name=GMM if when is None else GUARDED_GMM, scalars=0 if dense else 1,
                           model_flops=0 if when is not None else 2 * (rows or m) * n * k * len(matrices),
                           cost=_stated(walk, called, out_type, when, table), shared=shared, moves=MOVES,
                           **_prefetched(tiles, walk.grid, k, transpose_rhs, interpret, dense=dense,
                                         parts=(tail, scales if scales is not None else packed_format,
                                                mx_scales, gather, chained, when), beside=beside))
    return kernel(*called)[1:] if tail is not None else kernel(*called)


def _stated(walk: Walk, called: tuple, out_type: tuple, when, table) -> unit_cost.Stated:
    """Dew: a GEMM launch's statement of its cost over the operands it is `called` with and its outputs
    (`out_type`, `Walk.stated`); a bounded walk's (`when`, its flags: `chained.guarded_walk`), whose flagged
    tiles are rare (`_gmm_tile`), its common walk's, which walks no tile and reads its flags and its groups'
    `table` alone, for XLA's scheduler: the tiles its data flags are no bound its walk states, so Dew's FLOP
    count leaves its work unsized (`Stated.common`, row 15428)."""
    stated = walk.stated(*called, *out_type)
    if when is None:
        return stated
    read = (when,) if table is None else (when, table)
    return dataclasses.replace(stated, bytes_accessed=unit_cost.stored(*read), bounded=False, common=True)


def _gmm_forms_refused(tiles: Tiles, family: mosaic.Family, k: int, n: int, mx_scales, step_scales, *,
                       parts: tuple, transpose_rhs: bool, transpose_lhs: bool, exact_sums: bool) -> None:
    """Dew: `gmm`'s refusal of an MX product's or a depth split's form it cannot run (`_mx_refused`,
    `_gmm_split_refused`), `parts` its prologue, epilogue, pair and scales: a step-scaled or block-scaled
    product's epilogue reads its sums as any product's (its next product's rows quantized there, rows 8547
    and 12721)."""
    prologue, _, paired, scales = parts
    hooked = any(each is not None for each in parts[:3])
    _mx_refused(mx_scales, tiles, family, transpose_rhs=transpose_rhs,
                plain=all(each is None for each in (prologue, paired, scales, step_scales))
                and not (transpose_lhs or exact_sums))
    _gmm_split_refused(tiles, k, n, step_scales, exact_sums=exact_sums, hooked=hooked,
                       plain=all(each is None for each in (prologue, paired, scales)) and not transpose_lhs)


def _chained_walked(chained: tuple, tiles: Tiles, dtype, transpose_lhs: bool, dense: bool,
                    interpret) -> tuple:
    """Dew: a chained call's further products' operands as its walk reads them, each product's rows then its
    matrix: the rows padded and extended as the call's (`_gmm_walked`)."""
    return tuple(array for rows, matrix in chained for array in (
        _gmm_walked(rows, None, None, None, tiles, dtype, transpose_lhs, dense, interpret)[0][0], matrix))


def _gmm_stepped_at(wg, tile, *, family: mosaic.Family, tiles: Tiles, dtype, prologue: tuple, matrices: dict,
                    transpose: tuple, interpret: bool, mx: bool, packed_rows: bool, scaled: tuple,
                    exact_sums: bool, dense: bool = False, chosen=None, packed_format: str | None = None,
                    held: bool = False, **refs) -> tuple[Callable, Callable | None]:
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
        block_k=tiles.block_k, scaling=scales_of.scaling(scaled[0], scaled[1], scaled[2], tile[2], rows),
        chosen=chosen, **refs)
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


def _gmm_streamed(paired, scales, joined) -> tuple[dict, tuple]:
    """Dew: `_gmm_mainloop`'s matrices (its own, a paired one), each to the stream of the rows it multiplies
    (the rows', the joined rows' for a joined pair's paired matrix), and the streams beyond the rows in its
    operands' order (`_gmm_operands`: a packed matrix's scales beside it, the joined rows beside the paired
    matrix); its accumulators its allocations' (`Allocations.accumulators`)."""
    second = {} if paired is None else {'paired': 'rows' if joined is None else JOINED}
    matrices = {'matrix': 'rows', **second}
    streamed = (*matrices, *(() if scales is None else ('scales',)), *(() if joined is None else (JOINED,)))
    return matrices, streamed


def _gmm_operands(lhs, rhs, paired, scales, step_scales, mx_scales, gather, scatter, joined=None,
                  beside: tuple = (), guarded: tuple = ()) -> tuple:
    """Dew: `gmm`'s kernel operands in the order its body reads them: the rows, each streamed operand (its
    matrix, a paired one, a packed one's scales, joined rows), the step-wise and block scales, the gather and
    scatter tables, the matrices side by side past the first (`Beside.read`), each where the call has it,
    and `guarded`'s: chained products' operands, a bounded walk's flags and the ref it stores into
    (`chained.guarded_walk`)."""
    present = (*(() if paired is None else (paired,)), *(() if scales is None else (scales,)),
               *(() if joined is None else (joined,)), *(step_scales or ()), *(mx_scales or ()),
               *(() if gather is None else (gather,)), *(() if scatter is None else (scatter,)),
               *beside, *(guarded[0] if guarded else ()),
               *(each for each in guarded[1:] if each is not None))
    return lhs, rhs, *present


def _prefetched(tiles: Tiles, grid: tuple, depth: int, transpose_rhs: bool, interpret, *, dense: bool,
                parts: tuple, beside: "Beside | None" = None) -> dict:
    """Dew: a dense `gmm`'s matrix prefetched into L2 before its launch's wait for the one before it
    (`bodies.dependent`'s `prefetched`, `bodies.waits`): each program's first tile's matrix blocks of its
    first stages, so its first loads hit L2 rather than wait on memory under the previous launch's tail
    (M-FS-12: a decode GEMM's prologue exposed 3-5%; row 3601), of the steps over its `depth` whose block lies
    whole in the matrix (a partial last step's, `partial_runs`, would read past it). A plain dense product's
    alone (no tail, scales, gathered rows or flags it is walked by: `parts` all None; a guarded walk loads
    nothing for a tile its flags skip), whose first tile a program's index states (its persistent walk's
    first, `persistent.tiled`); a grouped one's needs its routing, written before the wait. A prefetch
    reads nothing into the program, so a matrix the launch before it still writes is prefetched early,
    never read stale. Matrices side by side (`beside`, the operands after the first's)
    prefetch the first tile's own matrix's blocks (`BesideRefs.columns`)."""
    plain = dense and all(part is None for part in parts)
    if not (plain and tiles.splits == 1 and tiles.cluster == 1
            and bodies.waits(interpret)):
        return {}
    block = (tiles.block_n, tiles.block_k) if transpose_rhs else (tiles.block_k, tiles.block_n)

    def prefetched(lhs_gmem, matrix_gmem, *refs):
        # The matrix is the launch's second operand, after the rows (`gmm`'s operands: a dense call's
        # take no table), the matrices side by side next.
        del lhs_gmem
        _, column_tile = tail_of.planar_snake(lax.axis_index("programs"), grid, 1, tiles.grid_block_n)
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
    rows land nowhere, so rows past them would be declared and never written (NSNAN-2); that count is its
    call's, no operand axis of the launch, so its outputs state their shapes alone. Matrices side by side
    declare each one's own (`Beside.declared`), `beside_matrices` those past `rhs`. An output a form
    reduces (`forms`, `quantized.forms_of`) is `[rows, n // divisor]`, `[n // divisor, rows]` transposed."""
    m, n, stored = shape
    if beside is not None:
        return beside.declared(lhs, (rhs, *beside_matrices), dtypes[0], m)
    if stored is not None:
        return tuple(jax.ShapeDtypeStruct((stored, n) if splits == 1 else (splits, stored, n), dtype)
                     for dtype in dtypes)
    # Its rows the walked rows' less their extension past the last tile (`_walked_rows`), sized by the launch.
    rows = outputs.axis(lhs, 1 if transpose_lhs else 0) if gather is None else outputs.axis(gather, 0)
    rows = rows.sized(m)
    width = outputs.axis(rhs, 1 if transpose_rhs else 2)
    if width.size != n:
        raise ValueError(f"a gmm's outputs are its matrix's width, {n}, not {width.size}")
    if any(forms):
        return quantized.declared_all(dtypes, forms, splits, lambda dtype: outputs.output(dtype, rows, width),
                                      m, n)
    dims = (rows, width) if splits == 1 else (splits, rows, width)
    return tuple(outputs.output(dtype, *dims) for dtype in dtypes)


def _gmm_finished(accs: tuple, tile: tuple, wg, store, *, family: mosaic.Family, part: tuple, share_row,
                  m: int, g: int, dense: bool, row_tile: int, epilogue, o_gmems: tuple, sides: tuple,
                  partials, flags: tuple = (None, 1, 1, 1), whole: bool = False, reading=NO_READ_OUT,
                  awaited: Callable | None = None) -> None:
    """Dew: a consumer's share of a `gmm` tile stored (`_finished`) from its accumulators: at once, or,
    a balanced tail's tile (`partials`: its workspace and readiness flags), once its program's partial and
    the other programs' are added (`mosaic.Family.fixed_up`); with `flags` (`chained.flags_declared`'s, the
    pair and the consumers sharing a tile's rows, `Tiles.sharing`), its row share's written at its table
    entry (`chained.flag_row`): a ping-pong consumer's whole tile's the one slot, as it alone finishes the
    tile (`persistent`'s ping-pong walk; 3b97e20f F5); with `whole`, each share's whole rows (a transposed
    output's, `stores.transposed_rows`, the tensor's bound clipping those past its last; a launch whose every
    store is a whole tile, `Allocations.whole`, the one decision its staging read); `narrowed`, each
    output's divisor where its epilogue computes it narrower than the tile (`quantized.Form.narrowed`), its
    first column its own: the column tile's index times its own width, a multiple of the stores' tiling the
    lowering sees, where a tile's column over the divisor is no multiple it can prove."""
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
    if partials is None or partials[0] is None:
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


def _side_copies(sides: tuple, origins: dict, group, wg) -> tuple[list, dict]:
    """Dew: a consumer's side tiles' copies (`Family.loaded`'s and `loading`'s): each side's global ref at
    `origins`, a side operand by group at the tile's `group`, into its staging and barrier at `wg`, and the
    axes its tile holds."""
    return ([(gmem.at[axes.named(side_axes, origins | axes.at_group(side_axes, gmem.shape, group))],
              smem.at[wg], barrier.at[wg]) for gmem, side_axes, smem, barrier in sides],
            {'axes': tuple(axes.held(side_axes) for _, side_axes, _, _ in sides)})


def _side_origins(tile: tuple, *, part: tuple, share_row, g: int) -> tuple[dict, object]:
    """Dew: where a consumer's share of a `gmm` tile reads its side tiles (`_finished`'s `origins`) and the
    group a side operand by group is read at (`_side_group`)."""
    group, row_start, ni, *_ = tile
    return ({'rows': pl.ds(row_start + share_row, part[0]), 'columns': pl.ds(ni * part[1], part[1])},
            _side_group(group, g))


def _finished(*accs, family: mosaic.Family, wg, epilogue, o_gmems: tuple, store, sides: tuple, origins: dict,
              group, place: tuple, nonfinite=None, reading=NO_READ_OUT, column_tile=0,
              awaited: Callable | None = None, runs: int = 1) -> None:
    """Dew: a consumer's share of a `gmm` tile from its accumulators (`accs`), read out a chunk of columns
    at a time (`mosaic.Issuer.chunks`: all of them at once where its registers hold them): its epilogue on
    its side tiles' same columns (`sides`, each its global ref, axes, staging and barrier, loaded at
    `origins`, a side operand by group at the tile's `group`, the unrouted rows' the last's, as XLA's
    program reads them, and handed the epilogue at each of the share's rows), then each output stored at
    `place`, its column the chunk's (`mosaic.Family.persist`'s `store`), in its output's dtype; with
    `nonfinite` (a one-entry int32 ref, `flags_declared`), whether any value the share stores is non-finite
    written there: the stored value's, converted once, as a finite fp32 sum can overflow its output's dtype
    (base review b1ab251ac F1: 65536, the joined sum where the products' was 65504, an fp16 infinity), of its
    stored rows alone: another group's, by this entry's matrix, may overflow (base review d0bc7dee6 F3); a
    depth split's run's where its value times its `runs` and their merge's rounding (an fp32 add's relative
    error, 2^-24 each) is: a superset of the tiles whose ordered merge of `runs` partials can overflow (row
    13740). An
    output `reading` narrows stored at its own column (`column_tile` times its stored width); a hook takes
    `reading.columns` at a time (`read_out`), its issuer's own read-out where None. `awaited`, the await of
    its side tiles' copies issued before its walk (`Family.loading`, `_gmm_mainloop`'s `issue`), their
    latency under its products; where None, they are loaded here (`Family.loaded`)."""
    if awaited is None:
        copies, held = _side_copies(sides, origins, group, wg)
        family.loaded(copies, **held)
    else:
        awaited()
    rows = origins['rows'].size
    row_start, first, stored, column, *ladder = place
    seen = jnp.zeros((), jnp.bool_)
    layout = family.layout if family.budgets_registers else None
    width = accs[0].shape[-1]
    for start, chunk in family.chunks(accs, reading.columns):
        columns = {'columns': slice(start, start + chunk[0].shape[-1])}
        # The epilogue and each output's store in the accumulator's layout: a form's write reads it (a
        # packed output's pairs, `quantized.paired`).
        with quantized.epilogue_layout(layout):
            values = chunk if epilogue is None else epilogue(*chunk, *(
                axes.by_rows(family.side_tile(smem.at[wg].at[axes.placed(axes.held(side_axes), columns)],
                                              axes.held(side_axes)), side_axes, rows)
                for _, side_axes, smem, _ in sides))
            values = values if isinstance(values, tuple) else (values,)
            for output, (o_gmem, value) in enumerate(zip(o_gmems, values, strict=True)):
                value = value.astype(_stored_dtype(o_gmem))
                if nonfinite is not None:
                    # An entry times zero is NaN where it is infinite or NaN, zero elsewhere, of the rows the
                    # share stores: a predicate reduced over the warpgroup by a barrier, no scratch. A depth
                    # split's run flags an entry `runs` times which, past their merge's rounding, overflows.
                    kept = family.iota(value.shape, 0) - first
                    stored_rows = (kept >= 0) & (kept < stored)
                    bound = value if runs == 1 else value * (runs * (1 + runs * 2.0 ** -24))
                    seen = seen | jnp.any(stored_rows & jnp.isnan(bound * 0))
                own = reading.narrowed[output] if reading.narrowed else 1
                at = column + start if own == 1 else column_tile * (width // own) + start // own
                store(output, value, o_gmem, (row_start, first, stored, at, *ladder), within=(start, width))
    if nonfinite is not None:
        nonfinite[...] = jnp.broadcast_to(seen.astype(jnp.int32), (1,))


def _stored_dtype(o_gmem):
    """Dew: the dtype an output ref stores (a scattered output's, `stores.Scattered`, its ref's)."""
    return (o_gmem.ref if isinstance(o_gmem, stores.Scattered) else o_gmem).dtype


def _gmm_scheduled(index, *, table_gmem, lhs_gmem, matrix_gmems: dict, prologue_gmems, shape: tuple,
                   grid: tuple, tiles: Tiles, dense: bool, tail: tail_of.Tail | None, programs: int,
                   transpose_rhs: bool, axes_of: dict, interpreted: bool,
                   transpose_lhs: bool = False, splits: int = 1, traced: bool = False,
                   scale_gmems=None, scale_per: int = 1, mx_gmems=None, gather_gmem=None,
                   packed_rows: bool = False, when_gmem=None, chained_gmems: tuple | None = None,
                   bounded: "Chained | None" = None, packed_format: str | None = None) -> tuple:
    """Dew: `gmm`'s tile at the persistent walk's `index` (`mosaic.Family.persist`'s schedule; its first row
    a multiple of its family's `row_unit`): whether it
    tile: its pair's but for this multiprocessor's row block; in a balanced tail, the first of the tile's
    steps its program walks and how many, its partials' gatherer and its program (`tail.Tail.segment`);
    with `splits`, its depth's run: the walk every tile's first run, then every
    tile's second (as many launches of a run each would walk them), each run a share of the steps, the
    last's the rest; `traced`,
    its steps a count the compiler cannot see (`rings.opaque`), which a walk takes as a loop's bound (an
    exactly summed walk's: cp.async's pipeline unrolled a static walk's drain, each drain step's fresh
    product its own, and at five stages the A100 forward's 128 x 128 x 64 tile spilled 40 bytes beside the
    running sum; an opaque count's drain, a loop, spilled none, and a merely traced constant left ptxas
    spilling 32 bytes at the input gradient's 64 x 160 x 32 at five stages, NSDBG-5, NSDBG-DR1).
    `shape` is the padded rows, the steps and the groups. A `bounded` walk (`guarded_walk`'s) walks a tile
    where any share of its pair's row tiles at the flagged walk's column tile holding it (`Chained.narrowed`)
    is flagged (`when_gmem`)."""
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
                       mx_gmems=mx_gmems, gather_gmem=gather_gmem, packed_rows=packed_rows,
                       chained_gmems=chained_gmems, packed_format=packed_format)
    active = (count > 0 if tail is not None else jnp.ones((), jnp.bool_) if dense
              else (group.group_id < groups) & (group.actual_size > 0))
    if when_gmem is not None:
        # Both multiprocessors of a pair walk its steps or neither (`_gmm_mainloop`): the pair's flags at its
        # table entry, of the flagged walk's column tile holding this one.
        flagged_column = ni // (1 if bounded is None else bounded.narrowed)
        flagged = (when_gmem[flag_row(mi, pair, member), flagged_column, share] for member in range(pair)
                   for share in range(tiles.sharing))
        # A flagged tile is rare (a running sum gone non-finite), so the launch states its common walk's work:
        # no tile walked (row 15428: a 20 us replay stated a chained product's 3.09 TFLOP).
        active = after_walk.rare(active & (functools.reduce(jnp.maximum, flagged) > 0))
    return active, count, views, (group, row_start, ni, start, gathered, index[-1], split, mi)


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
                   stores: tuple) -> Allocations:
    """Dew: `gmm_allocations` for `_gmm_mainloop`'s call: its `operands` (rows, matrix, paired matrix, packed
    scales, step and block scales, gather table), its hooks' axes and side operands' dtypes, and its outputs'
    `dtypes`; with `packed_rows`, the packed matrix its rows; with `joined` rows, their stream; a `bounded`
    walk's chained products each their own accumulator (`chained.guarded_walk`); its stores' rows, row tile,
    and whether dense and scattered (`stores_whole`)."""
    rows, row_tile, dense, scattered = stores
    lhs, rhs, paired, scales, step_scales, mx_scales, gather = operands
    _, prologue_axes, _, epilogue_axes = hooks
    prologue_operands, epilogue_operands = sides
    return gmm_allocations(tiles, family, dtype=rhs.dtype if packed_rows else lhs.dtype, rhs_dtype=rhs.dtype,
                           transpose_rhs=transpose_rhs,
                           prologue_axes=prologue_axes,
                           prologue_dtypes=tuple(side.dtype for side in prologue_operands),
                           epilogue_axes=epilogue_axes,
                           epilogue_dtypes=tuple(side.dtype for side in epilogue_operands), dtypes=dtypes,
                           paired=paired is not None, transpose_lhs=transpose_lhs, packed=scales is not None,
                           step_scaled=step_scales is not None, block_scaled=mx_scales is not None,
                           interpret=interpret, gathered=gather is not None, packed_rows=packed_rows,
                           joined=joined is not None, packed_format=packed_format, forms=forms,
                           products=None if bounded is None else len(bounded.depths),
                           whole=stores_whole(rows, row_tile, dense=dense, scattered=scattered))


def _mx_refused(mx_scales, tiles: Tiles, family: mosaic.Family, *, transpose_rhs: bool, plain: bool) -> None:
    """Dew: `gmm`'s refusal of a block-scaled product (`mx_scales`: the rows' and the matrices' scales, one
    every block of depths, `product.block_format`'s, tiled as `tcgen05.scales_layout` lays them out, `[rows /
    128, scale tiles, 32, 16]` and `[groups, width / 128, scale tiles, 32, 16]`, the rows' in the product's
    row order, a gathered product's its tokens' at the table (the caller's gather, `gemm._block_scaled`, row
    4851); FP8 or E2M1 rows times a K-major matrix of theirs, each block of each scaled in the products,
    `mosaic.Issuer.scaled_products`) it does not take: but on a family whose products take block scales, its
    matrix K-major, with no prologue, pair, packed matrix, step scales, transposed rows, exact sums or split,
    its tile whole 128s of rows, columns and depth (the scales' tiles), each group's rows whole 128-row tiles
    (the caller's). An epilogue reads its sums as any product's (its tensor scales applied and its next
    product's rows quantized there, `gemm.nvfp4_block_finished`, row 12721)."""
    if mx_scales is None:
        return
    if not (family.block_formats and transpose_rhs and plain and tiles.splits == 1
            and tiles.block_m % 128 == 0 and tiles.block_n % 128 == 0 and tiles.block_k % 128 == 0):
        raise ValueError(f"a block-scaled product runs on a family whose products take block scales "
                         f"({family.name}'s do not, or its call or {tiles} is not one it takes)")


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
    tail_of.clear(tail_of.slots(workspace, mosaic.cluster_index(pair), wg, pairs), program, slot, cleared,
                  lambda ref: plgpu.store(ref, family.as_tile(family.zeros(ref.shape)), optimized=False))


def _scale_refs(refs: tuple, step_scales, mx_scales, gather, scatter) -> tuple:
    """Dew: a `gmm` kernel's step scales', MX scales' (each two), gather table's and scatter table's
    references, leading the rest in that order (None where the call has none), and the references after
    them."""
    step, refs = (refs[:2], refs[2:]) if step_scales is not None else (None, refs)
    mx, refs = (refs[:2], refs[2:]) if mx_scales is not None else (None, refs)
    gathered, refs = (refs[0], refs[1:]) if gather is not None else (None, refs)
    scattered, refs = (refs[0], refs[1:]) if scatter is not None else (None, refs)
    return (step, mx, gathered, scattered), refs


def _gathered(gather, tiles: Tiles, dtype, interpret) -> dict:
    """Dew: a gathered product's rows stream (`family.streams`' arguments): its producer's gather
    (`gathered.Ring`), or interpreted, where no lane-level copy runs, each row's copies (`Ring.parts`, its
    slot staged where layout inference lays it out, at no stated swizzle: `rings.piece_copies`), that many
    arrivals at its load barrier; none ungathered."""
    if gather is None:
        return {}
    if interpret:
        copies = rings.piece_copies((tiles.block_m, tiles.block_k), dtype, None, 1)
        return {'copies': {'rows': tiles.block_m * copies}}
    return {'gathered': GATHERED_STREAMS}


def _gmm_walked(lhs, gather, scatter, joined, tiles: Tiles, dtype, transpose_lhs: bool, dense: bool,
                interpret) -> tuple[tuple, int]:
    """Dew: `gmm`'s rows as its schedule walks them (`_walked_rows`), whole tiles where its family stores
    whole tiles, `joined` rows (of `lhs`'s shape) padded as `lhs`: `(lhs, gather, scatter, joined, m, extent)`
    and the rows' unit (`row_unit`)."""
    family = family_of(tiles, dtype)
    unit = row_unit(family, dtype)
    walked_rows = functools.partial(_walked_rows, tiles=tiles, transpose_lhs=transpose_lhs, dense=dense,
                                    bounded=family.bounded_loads and not interpret, family=family,
                                    dtype=dtype)
    lhs, gather, scatter, m, extent, held = walked_rows(lhs, gather, scatter)
    joined = None if joined is None else walked_rows(joined, None, None)[0]
    return (lhs, gather, scatter, joined, m, extent, held), unit


def windowed(family: mosaic.Family, interpret: bool, gathered: bool) -> bool:
    """Dew: whether a grouped `gmm` tile's window of rows ends within its rows operand
    (`row_tiles.GroupInfo.create`'s `rows`): where its family's loads past an operand read no zeros
    (`Family.bounded_loads` false: cp.async's, a TPU core's DMAs; or interpreted, whose slices past an array
    clamp), its rows read where they lie (a gathered product's are its table's, extended instead)."""
    return (not family.bounded_loads or interpret) and not gathered


def _walked_rows(lhs, gather, scatter, tiles: Tiles, *, transpose_lhs: bool, dense: bool,
                 bounded: bool, family: mosaic.Family, dtype) -> tuple:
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
    tile's rows longer each call (an A100's 8-group 4096 x 2048 x 768 forward's 16 MiB of rows, the 6 MiB
    its peak held past Triton's: row 14309, M-FS-103). A dense
    call's tiles start at whole row tiles, so it reads to its last tile's end alone, no copy where its rows
    fill whole tiles: on an A100 that copy was 0.094 ms of Llama 3 8B o's 1.52 ms forward
    (BC-A100-EXTENT-AB1). A gathered or scattered call's table takes the extent: its gather table is
    normalized and extended to it (`_row_table`), a pad reading row 0 of the tokens, its scatter table
    extended with rows stored nowhere (`stores.Scattered`), so every step's plain loads of their entries lie
    within them (a 128-row lhs of groups [120, 8] at 64-row tiles read rows 120 to 183 unpredicated on an
    A100, cp.async's loads), and a scattered call's rows too where its loads past them read no zeros (row
    14177: an MoE decode's down projection copied its 8 rows to 64 on a TMA family before); an in-lane clamp
    of each entry instead spilled an H100 gathered input gradient's producer past setmaxnreg's least (theme
    26's withdrawn 24f6ebfbc8)."""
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
        gather = _row_table(gather, lhs.shape[row_axis], extent)
    if scatter is not None:
        scatter = jnp.pad(scatter.astype(jnp.int32), (0, extent - scatter.shape[0]), constant_values=-1)
    return lhs, gather, scatter, m, extent, held


def _row_table(table: jax.Array, rows: int, extent: int) -> jax.Array:
    """A gather table of `rows` tokens as a launch reads it, `gmm`'s and `tgmm`'s alike (train 1509's K-F2):
    its signed entries normalized to `[0, rows - 1]` as `lhs[gather]` reads them (a negative one from the
    end, every one clipped) before native row loads (`gathered.row_copies` sign-extends int32 indices to
    int64, row 5391), and extended to `extent` entries, each pad reading the first token, so every step's
    plain loads of its entries lie within it."""
    indices = table.astype(jnp.int32)
    normalized = jnp.clip(jnp.where(indices < 0, indices + rows, indices), 0, max(rows - 1, 0))
    return rows_extended(normalized.astype(jnp.int32), 0, extent)


def _tables_refused(gather, scatter, tiles: Tiles, family: mosaic.Family, *, dense: bool,
                    transpose_lhs: bool) -> None:
    """Dew: `gmm`'s refusal of a gathered product (`gather`) but on a family that gathers rows beside the
    matrix's whole loads (`Family.gathers_rows`, `gathers_alone`), of no transposed rows or dense call (a
    prologue runs fused on the gathered rows in the mainloop, row 5391), and of a scattered one (`scatter`)
    but a grouped call's on such a family (its stores `stores.staged_rows`')."""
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
    the call's depth runs and zeros past it (`grouped_matmul.MosaicGmm._aligned`'s, its padding), its result
    zeroed past it: the padding's zeros go into the product as its own, where a prologue of them (a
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
    tensor memory; `_tgmm_scheduled`), so none of `parts` (a prologue, gathered rows), no
    scales (`scaled`: a packed matrix's, step or block scales), transposed rows, exact sums, a split or a
    stage its family's role rewrites (`rewritten`, `rewrites`: the pair's persist sums and prepares
    nothing, `mosaic_sm100`). The one statement `gmm`'s and `tgmm`'s refusals (`_pair_refused`) and a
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
        raise ValueError(f"a pair's product is a pair's tile's, of no prologue, transposed or gathered rows, "
                         f"second matrix, scales, exact sums, split or rewritten stage, not {tiles}")


def _gmm_shape_refused(lhs, rhs, tiles: Tiles, extents: tuple, interpret, *, dtype, columns: int,
                       dense: bool, first, paired, transpose_rhs: bool, transpose_lhs: bool, exact_sums: bool,
                       parts: tuple) -> None:
    """Dew: `gmm`'s refusals of its call's shape at `tiles` (`_gmm_refused`, its last step and column tile
    partial where `partial_runs`), of a cooperative pair (`_pair_refused`), of its tables
    (`_tables_refused`); `parts` the call's prologue, packed matrix's scales, step and block scales, gather
    and scatter tables; `dtype` the products' operands'."""
    prologue, scales, step_scales, mx_scales, gather, scatter = parts
    family = family_of(tiles, dtype)
    plain = all(each is None for each in (scales, step_scales, mx_scales))
    _gmm_refused(rhs, tiles, extents, columns=columns, dense=dense, first=first, paired=paired,
                 partial=partial_runs(tiles, dtype, interpret, transpose_rhs=transpose_rhs, plain=plain,
                                      gathered=gather is not None, scattered=scatter is not None))
    _pair_refused(tiles, family, transpose_lhs=transpose_lhs, exact_sums=exact_sums, scaled=not plain,
                  parts=(prologue, gather))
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
    return (bounded and not gathered and tiles.block_k == one and not tall,
            bounded and not scattered and (transpose_rhs or tile_columns(tiles, family) == one))


def _unrolled(prologue, packed_rows: bool, exact_sums: bool) -> bool:
    """Dew: whether a `gmm` walk takes a rotation of its ring a trip (`rings.stepping`): where its step is
    its products and its waits, small enough that a rotation unrolled takes fewer instructions an HGMMA;
    not a step that rewrites its rows (a `prologue`'s, a packed matrix's decode, `packed_rows`), nor an
    exactly
    summed step (its product apart, its IEEE add beside the running
    sum), a rotation of which spilled as the ring deepened (row 3620: FP8 at 128 x 128 x 128 spilled 152
    bytes at five stages and 424 at six, 34% slower than at four, FS-3620-SERIAL2, FS-3620-STAGES1-h100)."""
    return prologue is None and not packed_rows and not exact_sums


def _dtypes_of(arrays) -> tuple:
    """Dew: each of `arrays`' dtype."""
    return tuple(array.dtype for array in arrays)


def _gmm_views(lhs_gmem, matrix_gmems: dict, prologue_gmems, group, row_start, column_tile, *,
               tiles: Tiles, groups: int, transpose_rhs: bool, axes_of: dict, first=0,
               transpose_lhs: bool = False,
               scale_gmems=None, scale_per: int = 1, mx_gmems=None, gather_gmem=None,
               packed_rows: bool = False, chained_gmems: tuple | None = None,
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
        rows_of = {'rows': lhs_gmem, **({} if joined is None else {JOINED: joined})}
        return {**{name: (gmem.at[pair_rows], lambda j: rings.Paired((0, first + j), 0))
                   for name, gmem in rows_of.items()},
                **{name: (matrix_columns(gmem.at[group.matrix], column_tile, block_n=columns,
                                          transpose_rhs=transpose_rhs),
                          lambda j: rings.Paired(matrix_index(first + j), 0 if transpose_rhs else 1))
                   for name, gmem in matrix_gmems.items()}}
    # A product's rows and matrix: each its block of a ref and its step's index, ordinary or chained.
    row_block, row_step = (lambda gmem: gmem.at[rows]), (lambda j: (0, first + j))
    matrix_of = functools.partial(matrix_columns, column_tile=column_tile, block_n=tiles.block_n,
                                  transpose_rhs=transpose_rhs)
    matrix_block, matrix_step = ((lambda gmem: matrix_of(gmem.at[group.matrix])),
                                 (lambda j: matrix_index(first + j)))

    # Chained products' rows and matrices the same views, each step's from the product it falls in
    # (`Chained.view`, its step translated to the product's own).
    chained_rows, chained_matrices = (None, None) if chained_gmems is None else chained_gmems
    lhs_view = ((lhs_gmem.at[:, rows], lambda j: (first + j, 0)) if transpose_lhs
                else chained_rows.view(row_block, row_step, first) if chained_rows is not None
                else (row_block(lhs_gmem), row_step) if gather_gmem is None
                # A gathered product's rows where its table says (a row a run), the tile's at every step.
                else (lhs_gmem, lambda j: rings.Rows(gather_gmem, row_start, (first + j,), 1, tiled=True)))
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
    if scale_gmems is not None:
        # Its rows' scales and its matrix's columns', a step's row of each (`step_scales`): the rows' at the
        row_scales, column_scales = scale_gmems
        block, _ = scales_of.column_block(column_tile, tiles.block_n, scale_per)
        matrices['row_scales'] = (row_scales.at[:, rows], lambda j: (first + j, 0))
        matrices['column_scales'] = (column_scales.at[group.matrix], lambda j: (first + j, block))
    if mx_gmems is not None:
        # An MX product's scale tiles at step j: its rows' 128-row tiles from the tile's (whole tiles: a
        # group's rows are whole 128s) and its matrix's at the tile's columns.
        row_scales, matrix_scales = mx_gmems
        matrices['a_scales'] = (row_scales.at[pl.ds(row_start // 128, tiles.block_m // 128)],
                                lambda j: (0, first + j, 0, 0))
        matrices['b_scales'] = (matrix_scales.at[group.matrix, pl.ds(column_tile * (tiles.block_n // 128),
                                                                tiles.block_n // 128)],
                                lambda j: (0, first + j, 0, 0))
    # A side operand by group at the tile's group (`axes.at_group`), its groups' axis indexed away.
    return {**rows_views, **matrices,
            **{f'side_{i}': (prologue_gmems[i].at[axes.placed(side_axes, {'rows': rows} | axes.at_group(
                                 side_axes, prologue_gmems[i].shape, _side_group(group, groups)))],
                             lambda j, side_axes=side_axes: axes.placed(axes.held(side_axes), {'rows': 0},
                                                                        first + j))
               for i, side_axes in axes_of.items()}}


def _products_dtype(lhs, matrices: dict, packed_rows: bool):
    """Dew: the dtype `gmm`'s products take, which names its family: its rows', or its matrix's where the
    rows are a packed matrix's words (`packed_rows`) or codes each stage converts into its dtype
    (`packed.converted`)."""
    matrix = matrices['matrix']
    if isinstance(matrix, BesideRefs):
        return lhs.dtype
    return matrix.dtype if packed_rows or packing.converted(matrix.dtype, lhs.dtype) else lhs.dtype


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
              packed_format: str | None = None, block_k: int = 0):
    """Dew: a consumer's step of the cooperative `gmm` (`mosaic.Family.walk`): its half of the rows' slot,
    transformed by the prologue on its side tiles (the streamed ones' slots, the fixed ones' `fixed_tiles`, a
    depth vector the family does not copy read at step `index` from global memory: `read_tiles`), times each
    of `matrices`' slot into its accumulator (a paired product's two); with `summed`, each product summed
    apart into its accumulator, the running sum (`_walked_products`' exact sums,
    `mosaic.Issuer.summed_apart`). The prologue's value stays in registers, where the products take it as
    their left operand (warpgroup MMA's register operand A, mma.sync's fragments): rewritten into the stage
    and read back, the gated prologue of a Llama-3-8B gate_up ran at 8.3x its plain product on an H100 (row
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
    returning its carry beside them."""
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
    group's at each of its rows (`axes.by_rows`), in the stage's dtype."""
    rows = mine.shape[0]
    cut = [axes.by_rows(tiles_of[i].at[axes.placed(axes.held(side_axes), {halved: half})][...], side_axes,
                        rows) for i, side_axes in enumerate(axes_of)]
    return prologue(mine, *cut).astype(mine.dtype)


def _rewritten(family: mosaic.Issuer, prologue, axes_of: tuple, mine, tiles_of: dict, halved: str,
               half) -> None:
    """Dew: `mine` rewritten in place by the prologue (`_transformed`), read in its family's accumulator
    layout (`Family.tile_of`); its reader publishes the writes (`mosaic.Family.published`). Read
    unannotated, Mosaic's layout inference seeds a shared-memory load from the warpgroup MMAs' 64- and
    128-row layouts, none of which tiles a 32-row step of `tgmm`'s transposed stage on mma.sync, and
    exhausts its search (a normed kernel gradient's 64 x 128 x 32 tile on sm120 and sm100)."""
    mine[...] = _transformed(prologue, axes_of, family.tile_of(mine), tiles_of, halved, half)


def _split(refs: tuple, prologue: int, epilogue: int) -> tuple:
    """Dew: a kernel's refs after its operands: the prologue's side operands, the epilogue's, the outputs."""
    return refs[:prologue], refs[prologue:prologue + epilogue], refs[prologue + epilogue:]


def tgmm(lhs: jax.Array, rhs: jax.Array, group_sizes: jax.Array | np.ndarray, *, tiles: Tiles, out_dtype,
         multiprocessors: int, interpret: bool | plgpu.InterpretGPUParams = False, prologue=None,
         prologue_operands: tuple = (), prologue_axes: tuple = (), exact_sums: bool = False,
         dense: bool = False, k_major: bool = False, step_scales: tuple | None = None,
         gather: tuple | None = None, whole_steps: bool = False, registers: int | None = None,
         shared: int | None = None, balanced: bool | tail_of.Tail = True, runs: int = 1,
         beside: tuple = ()) -> jax.Array | tuple[jax.Array, ...]:
    """Each group's rows of `lhs` `[rows, depth]` transposed times its rows of `rhs` `[rows, width]`:
    `[groups, depth, width]` in `out_dtype`, an empty group's zero; `beside`, further cotangents side by side
    (`Beside.gradients`), each one's an output of its own. The depth must divide by `tiles.block_m` and each
    width by `tiles.block_n`, and the tile takes one multiprocessor; `tiles.block_k` is the rows a step takes.

    Dew: `prologue(rows, *side_tiles)` transforms each `[block_k, block_m]` stage of `lhs`'s rows (a
    cooperative tile's consumer, half its depth) in place before the group masking and the MMA; side
    operands follow 'rows' and 'depth' as `gmm`'s.
    `exact_sums` adds each step's product into the fp32 sum by an IEEE add, which holds two
    accumulators in registers. A `dense` call (one group, every row) on a family that fixes up a tile
    across programs (`balanced`) runs its output tiles' last wave balanced over the programs; with no
    prologue, its stages are read as loaded (`rows_unstaged`), and so are the runs of its split (each a group
    of whole steps from the call's first row, `sliced`: `whole_steps`, which no other call states); a ragged
    split's groups are `runs` runs each of one of its own (whole steps from that group's first), so only its
    own groups' boundaries fall within a step, as the launch states its steps (`pricing.tgmm_walk`).
    With `k_major`, `lhs` is `[depth, rows]` and `rhs` `[width, rows]`, the rows contiguous (an FP8
    product's operands, as Hopper's FP8 tensor cores read both), each group's rows whole steps of
    `tiles.block_k` (the caller's layout: no step straddles groups, so no stage is rewritten), with no
    prologue or split; with `step_scales` besides (`row_scales` `[rows / 128, depth]`, `column_scales`
    `[rows / 128, width]`, fp32; exact sums, 128-row steps), each step's partial times its depth rows' and
    columns' scales before its add (`gmm`'s `step_scales`: a blockwise FP8 recipe's kernel gradient, row
    4518). `gather`, a table for either operand (`(lhs_table, rhs_table)`, int32 `[rows]` or None), makes
    the rows that operand's rows at the table's entries, read where they lie (`gmm`'s `gather`: a mixture of
    experts' tokens, and a scattered product's cotangent at its slots, row 1376), on a ring family's
    producer, with no rows-contiguous layout, step scales or dense call. `registers`, `shared` and
    `balanced` as `gmm`'s, its split's runs at the tile unsplit, as the launch prices them. A ping-pong tile
    (`Tiles.pingpong`) is a call's whose stages are read as loaded (`_pingpong_refused`)."""
    block_m, block_k = tiles.block_m, tiles.block_k
    family = family_of(tiles, lhs.dtype)
    if k_major and (prologue is not None or tiles.splits > 1 or (step_scales is not None and (
            not exact_sums or block_k != SCALE_DEPTH))):
        raise ValueError(f"a rows-contiguous kernel gradient takes no prologue or split, and its step "
                         f"scales an exact {SCALE_DEPTH}-row step, not {tiles}")
    if prologue is not None and not family.issues_in_consumers:
        raise ValueError(f"a kernel gradient's prologue requires consumer-issued products, not {tiles}'s")
    gather = grouped_launch.tgmm_gather(gather)
    tables = (None, None) if gather is None else gather
    _tgmm_tables_refused(tables, tiles, family, dense=dense, k_major=k_major,
                         step_scaled=step_scales is not None)
    m, k = lhs.shape if k_major else lhs.shape[::-1]
    n, k2 = rhs.shape if k_major else rhs.shape[::-1]
    k, k2 = (rows if table is None else table.shape[0] for rows, table in zip((k, k2), tables, strict=True))
    g = group_sizes.shape[0]
    side_by_side = Beside.gradients((rhs, *beside), tiles, family,
                                    parts=(prologue, gather, step_scales, k_major or None))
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
                                             tabled=gather is not None)
    _pingpong_refused(tiles, unstaged)
    _pair_refused(tiles, family, transpose_lhs=False, exact_sums=exact_sums, scaled=step_scales is not None,
                  parts=(prologue, gather), rewritten=rewrites(family, k_major, unstaged))
    sizes = np.asarray([k], np.int32) if dense else group_sizes.astype(jnp.int32)  # `row_tiles.static`
    out_dtype = jnp.dtype(out_dtype)
    # A group's steps from its own first row (`boundaries.step_origin`), a split's runs' too.
    origin = step_origin(family, row_unit(family, lhs.dtype), block_k,
                         whole=k_major or step_scales is not None, sides=prologue_operands,
                         sides_axes=prologue_axes)
    if tiles.splits > 1:
        return _tgmm_split(lhs, rhs, sizes, (g, m, n), tiles=tiles, out_dtype=out_dtype,
                           multiprocessors=multiprocessors, interpret=interpret, prologue=prologue,
                           prologue_operands=prologue_operands, prologue_axes=prologue_axes,
                           exact_sums=exact_sums, gather=gather, dense=dense, registers=registers,
                           shared=shared, origin=origin)
    # Dew: the rows padded to a multiple of 8, as `gmm`'s, past every group; to whole row blocks where the
    # family's loads read past an operand unpredicated (its last group's last block). A table is padded to
    # whole row blocks always, a pad reading row 0 of its operand, which stays as it is: its producer reads
    # a step's entries by plain loads, which no TMA bounds (`_walked_rows`).
    # A rows-contiguous call's stages are read whole as ever (`_whole_stages`).
    # A stage read as loaded (`rows_unstaged`) zeroes no rows past the call's, so its rows are padded to whole
    # steps wherever its loads past them do not read zeros (an interpreted slice clamps).
    multiple = tgmm_row_multiple(tiles, family, unstaged=unstaged, interpret=bool(interpret))
    row_axis = 1 if k_major else 0
    lhs, rhs, beside, tables = _tgmm_rows_padded((lhs, rhs), beside, tables, row_axis=row_axis,
                                                 multiple=multiple, block_k=block_k, origin=origin)
    # The steps the groups' walks take together over the padded rows: whole ones where no group starts within
    # a step, else at most one more for each group starting after the first and no more groups nonempty than
    # the call's rows (`pricing.walked_tiles`), a split's runs of a group none. A group's steps from its own
    # first row (`group_blocks` at `origin`) are no more than the block grid's steps over its rows.
    walk = tgmm_walked(tiles, family, rows=k, m=m, n=n, groups=g,
                       per=None if k_major or whole_steps else g // runs, dense=dense,
                       whole_steps=whole_steps, unstaged=unstaged, interpret=bool(interpret))
    prologue_operands = sides_padded(prologue_operands, prologue_axes, multiple)
    prologue, prologue_operands = _sector_read(family, prologue, prologue_operands, prologue_axes, 'rows')
    bounded = family_of(tiles, lhs.dtype).bounded_loads and not interpret and tables[0] is None
    if ragged and not bounded:
        # A partial row tile's depth past the rows read as zeros: TMA's loads past an operand read them; an
        # interpreted slice clamps, and cp.async reads past it (a gathered operand's producer's too,
        # `gathered.Ring`), so their depth is padded (`ragged_rows`).
        lhs = rows_padded(lhs, 1, block_m)
    walk_tables = row_tiles.walk_tables(sizes, block_k, origin)
    # A tile summed across programs adds their exact partials by IEEE adds (`Family.fixed_up`), as a split's.
    # Cotangents side by side store each tile into one output of several: no tile's partials fixed up.
    tail = _dense_tail(tiles, lhs.dtype, (m, n, k), (lhs.dtype.itemsize, rhs.dtype.itemsize),
                       multiprocessors, balanced=balanced if dense and side_by_side is None else False,
                       stored=out_dtype.itemsize, gradient=True, plain=unstaged and not exact_sums)
    # Its tiles' CTAs: a pair's tile (`tile_rows`, `tile_columns`) each of its cluster's multiprocessors'.
    programs = launched(family, multiprocessors, walk.slots * tiles.cluster, tail)
    return _tgmm_streamed(
        (lhs, rhs, *tables), walk_tables, (k, m, n, g), tiles=tiles, out_dtype=out_dtype,
        stated=tgmm_stated(walk, tiles, k, runs, dense=dense, whole_steps=whole_steps,
                           tailed=tail is not None, gather=gather), multiprocessors=programs,
        interpret=interpret, prologue=prologue, prologue_operands=prologue_operands,
        prologue_axes=prologue_axes, exact_sums=exact_sums, tail=tail, k_major=k_major,
        step_scales=step_scales, unstaged=unstaged, registers=registers, shared=shared, walk=walk,
        origin=origin, beside=side_by_side, beside_operands=beside)


def _tgmm_rows_padded(operands: tuple, beside: tuple, tables: tuple, *, row_axis: int, multiple: int,
                      block_k: int, origin: int) -> tuple:
    """Dew: `tgmm`'s rows (`lhs`, its cotangent and those `beside` it) padded to whole `multiple`s, an
    operand a table gathers as it came, and each table extended to every entry a step reads past the last
    group's end within the table's extent: `(lhs, rhs, beside, tables)`."""
    lhs, rhs = (rows_padded(operand, row_axis, multiple) if table is None else operand
                for operand, table in zip(operands, tables, strict=True))
    tables = tuple(
        None if table is None else _row_table(table, operand.shape[row_axis],
                                              axes.whole(table.shape[0], math.lcm(8, block_k))
                                              + (block_k if origin < block_k else 0))
        for operand, table in zip((lhs, rhs), tables, strict=True))
    return lhs, rhs, tuple(rows_padded(operand, row_axis, multiple) for operand in beside), tables


def _tgmm_split(lhs, rhs, group_sizes, shape: tuple, *, tiles: Tiles, out_dtype, multiprocessors: int,
                interpret, prologue, prologue_operands: tuple, prologue_axes: tuple, exact_sums: bool, gather,
                dense: bool, registers: int | None, shared: int | None, origin: int) -> jax.Array:
    """Dew: `tgmm` at a split tile (`Tiles.splits`, `shape` its groups, depth and width): each group's rows in
    `splits` runs of whole steps from the group's first step (at `origin`, the launch's
    `boundaries.step_origin`), the first and last clipped to its rows, each run a group of its own, its fp32
    partial summed after. The operands go as they came, the run's call padding them (a padded table and its
    ungathered operand would meet at two row counts). An exact sum's runs sum exactly too, and their partials
    by IEEE adds in the runs' order: a reassociation of IEEE sums, which the exact-sum contract
    (`templates.product.promoted`) allows, where the tensor cores' truncating adds are what it rules out."""
    g, m, n = shape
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
    # a role zeroing neighbours no step has (em35d: the 4B's up kernel gradient issued 6.7x cuBLAS's
    # instructions at 384 threads, its rewriting role's predicated LDSM, PRMT and SEL each step).
    partials = tgmm(
        lhs, rhs, sliced, tiles=dataclasses.replace(tiles, splits=1), out_dtype=jnp.float32,
        multiprocessors=multiprocessors, interpret=interpret, prologue=prologue,
        prologue_operands=prologue_operands, prologue_axes=prologue_axes, exact_sums=exact_sums,
        gather=gather, whole_steps=dense, registers=registers, shared=shared, runs=tiles.splits)
    assert not isinstance(partials, tuple)  # one gradient, no cotangents side by side
    return partials.reshape(g, tiles.splits, m, n).sum(axis=1).astype(out_dtype)


def tgmm_row_multiple(tiles: Tiles, family: mosaic.Family, *, unstaged: bool, interpret: bool) -> int:
    """The multiple `tgmm` pads its rows to: 8 where its family's loads past an operand read zeros
    (`bounded_loads`), else whole steps, as where a stage read as loaded (`unstaged`) is an interpreted
    slice's, which clamps."""
    bounds = family.bounded_loads and not (unstaged and interpret)
    return 8 if bounds else math.lcm(8, tiles.block_k)


def tgmm_walked(tiles: Tiles, family: mosaic.Family, *, rows: int, m: int, n: int, groups: int,
                per: int | None, dense: bool, whole_steps: bool, unstaged: bool, interpret: bool) -> Walk:
    """`tgmm`'s walk (`pricing.tgmm_walk`) of `groups` outputs `m` by `n` over its `rows` padded as it pads
    them (`tgmm_row_multiple`), each group past the first of `per` starting a step more at most: the walk its
    kernel states, and its planner sizes its ring by (`grouped_matmul.MosaicTgmm._steps`, row 15607)."""
    depth = axes.whole(rows, tgmm_row_multiple(tiles, family, unstaged=unstaged, interpret=interpret))
    return tgmm_walk(tiles, family, rows=m, width=n, depth=depth, called=rows, groups=groups, per=per,
                     bounded=not (dense or whole_steps))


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


def rows_unstaged(*, dense: bool, prologue, tabled: bool) -> bool:
    """Dew: whether a `tgmm` stage is read as loaded, no consumer or role rewriting it: a dense call's (one
    group, every row: no step holds a neighbouring group's rows, and its rows past the call's are zeros,
    `tgmm`'s padding; its split's runs alike, whole steps from its first row), with no prologue transforming
    it and no table gathering its rows (`tabled`). Its step is then its products alone
    (`_gradient_unrolled`)."""
    return dense and prologue is None and not tabled


def _pingpong_refused(tiles: Tiles, unstaged: bool) -> None:
    """Dew: `tgmm`'s refusal of a ping-pong tile (`Tiles.pingpong`: its two consumers taking alternate tiles
    whole, one's epilogue under the other's products, cuBLAS's schedule for a GH200's dense kernel gradient)
    but where its stages are read as loaded (`rows_unstaged`): a stage its consumers prepare is each one's
    half of a tile's depth, met at its group's boundaries (`_staged_halves`); the planner's
    `_pingpong_refuses` admits the one it takes."""
    if tiles.pingpong and not unstaged:
        raise ValueError(f"a kernel gradient's ping-pong tile reads its stages as loaded, not {tiles}'s here")


def prologue_rewritten(family: mosaic.Family, prologue) -> bool:
    """Dew: whether `gmm`'s prologue rewrites each step's rows stage in its family's own role
    (`mosaic.Family.rewrites_in_persist`, tcgen05's rewriting warpgroup, `persist`'s `prepared`), the
    products reading the stage as rewritten, where its consumers issue no products to take the prologue's
    value in registers (mma.sync's fragments), or where its family's producer rewrites it behind its loads
    for consumers that would (`rewrite_producer`: wgmma's, whose register operand ran an H100's
    Llama-3-8B qkv at 1.44x its plain product, FS-PRENORM4). The one decision: the kernel's role and its
    planning's (`grouped_matmul._Mosaic.rewritten`)."""
    return prologue is not None and (family.rewrites_in_persist or family.rewrite_producer is not None)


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


def _gradient_unrolled(family: mosaic.Family, *, unstaged: bool, exact_sums: bool, scaled: bool) -> bool:
    """Dew: whether a `tgmm` walk takes a rotation of its ring a trip (`rings.stepping`, `_unrolled`'s
    reason): where its step is its products, a stage read as loaded (`rows_unstaged`) summed by the tensor
    cores or by its family's persist (`mosaic.Family.sums_in_persist`). Not a stage its consumers zero
    (`_staged_halves`), nor a step's partial summed apart or a window's (`_walked_gradient`), nor a
    step-scaled one (`_unrolled`): wgmma's exact gradient, its windows' ends known at an unrolled rotation's
    slots, spilled 1028 to 2892 bytes at 128 x 128 x 64 (six stages), 128 x 192 x 64 and 64 x 192 x 64 (four),
    dense or grouped, where walked a step a trip it spills none (the GEMM compile gate, EM-G1, EM-G1-r2)."""
    return unstaged and not scaled and (not exact_sums or family.sums_in_persist)


def _whole_stages(slots: dict, mine_depth) -> tuple:
    """Dew: a `tgmm` step's two stages read whole as its products take them: rewritten by its family's own
    role (`mine_depth` None, `boundaries.stage_rewrite`), or a k-major launch's depth rows of the rows' block
    and the cotangent's block read transposed (whole steps of one group, nothing to rewrite)."""
    if mine_depth is None:
        return slots['ring_0'].transpose((1, 0)), slots['ring_1']
    return slots['ring_0'].at[mine_depth], slots['ring_1'].transpose((1, 0))


def _stored_chunks(family: mosaic.Family, summed, store: Callable, place: tuple) -> None:
    """Dew: a `tgmm` tile's columns stored as its family reads them out (`chunks`: a register home's whole,
    tensor memory's a chunk at a time), each at its column (`store(value, place)`)."""
    row_start, first_row, stored, column, *ladder = place
    for start_column, (chunk,) in family.chunks((summed,)):
        at = column + start_column if start_column else column
        store(chunk, (row_start, first_row, stored, at, *ladder))


def _tgmm_declared(lhs, rhs, sizes, shape: tuple[int, int, int], dtype, k_major: bool):
    """Dew: a `tgmm` launch's output, each group's depth by width, stated as its operands' axes
    (`outputs.output`): its groups `sizes`', its depth `lhs`'s and its width `rhs`'s, each where `k_major`
    lays it, at the sizes the launch computes of them (its operands padded past them)."""
    g, m, n = shape
    out_type = outputs.output(dtype, outputs.axis(sizes, 0), outputs.axis(lhs, 0 if k_major else 1).sized(m),
                              outputs.axis(rhs, 0 if k_major else 1).sized(n))
    if out_type.shape[0] != g:
        raise ValueError(f"a tgmm's outputs are its {g} groups, not its sizes' {out_type.shape[0]}")
    return out_type


@tuning.lowered_once(('shape', 'tiles', 'out_dtype', 'multiprocessors', 'interpret', 'prologue',
                      'prologue_axes', 'exact_sums', 'walk', 'origin', 'tail', 'k_major', 'unstaged',
                      'registers', 'shared', 'stated', 'beside'))
def _tgmm_streamed(operands: tuple, groups: tuple, shape: tuple, *, tiles: Tiles, out_dtype,
                   multiprocessors: int, interpret, prologue, prologue_operands: tuple, prologue_axes: tuple,
                   exact_sums: bool, walk, origin: int, tail=None, k_major: bool = False,
                   step_scales=None, unstaged: bool = False, registers: int | None = None,
                   shared: int | None = None, stated: int | None = None, beside: Beside | None = None,
                   beside_operands: tuple = ()) -> jax.Array | tuple[jax.Array, ...]:
    """Dew: `tgmm`'s product at a tile `tiles.warpgroups` consumer roles compute, each its depth share by all
    the columns, one MMA a step (two cooperative; ping-pong: a tile whole), on its family's bundle
    (`family_of`), its streams running across the persistent loop's tiles where the family streams so (the
    next tile's first row blocks loading while the consumers store this one). Each consumer reads its depth
    share of the rows' stage, which it prepares (the prologue, the neighbouring groups' rows zeroed), and the
    whole cotangent's, a column share of which each zeroes, waiting for the other's where a group boundary
    falls in the step; an `unstaged` stage (`rows_unstaged`) is read as loaded, prepared by none and met at no
    boundary. A side operand with rows streams beside the operands; one without is loaded once a tile. A dense
    call's balanced last wave (`tail`) walks a tile by several programs, the last to arrive adding their fp32
    partials and storing it; interpreted, one program walks every program's tiles, a balanced tail's ordered
    (`tail.ordered`). `operands` are padded, then each one's gather table (or None); `groups` `group_blocks`'
    (`tgmm`) at `origin`, each group's steps from its first row rounded down to it (`boundaries.step_origin`),
    `shape` its unpadded rows' and output's extents; `stated`, the steps every tile walks, stated to its
    schedule (`tgmm_stated`: a dense call's, or its split's alike runs'); `beside`, cotangents side by side,
    `beside_operands` past `rhs`."""
    lhs, rhs, tables = operands[0], operands[1], tuple(operands[2:])
    family = family_of(tiles, lhs.dtype)
    rewritten = rewrites(family, k_major, unstaged)
    rows, m, n, g = shape
    block_m, block_n, block_k = tiles.block_m, tiles.block_n, tiles.block_k
    consumers = tiles.warpgroups
    atom, atoms_each = zeroed_atoms(family, rhs.dtype, block_n, consumers)
    # A consumer's accumulators: its share of the rows by its columns (`tile_columns`); a cluster's tiles.
    grid = walk.grid  # `pricing.tgmm_walk`'s, which its planner prices too
    pair, pairs = tiles.cluster, multiprocessors // tiles.cluster
    stepped, read, fixed = stepped_sides(family, prologue_axes, 'rows')
    allocations = tgmm_allocations(tiles, family, lhs_dtype=lhs.dtype, rhs_dtype=rhs.dtype,
                                   gathered=tuple(table is not None for table in tables),
                                   interpret=bool(interpret), prologue_axes=prologue_axes, unstaged=unstaged,
                                   prologue_dtypes=_dtypes_of(prologue_operands), out_dtype=out_dtype,
                                   k_major=k_major, step_scaled=step_scales is not None,
                                   whole=stores_whole(m, block_m))
    prefetching = tgmm_prefetches(family, tiles, rows, lhs.dtype, generation.gpu_target(),
                                  dense=bool(stated) and g == 1, prologue=prologue,  # a split's runs none
                                  scaled=step_scales is not None, exact_sums=exact_sums,
                                  interpret=bool(interpret))

    def body(sizes_gmem, starts_gmem, ends_gmem, blocks_gmem, block_starts_gmem, order_gmem, lhs_gmem,
             rhs_gmem, *refs):
        table_gmems, beside_gmems, side_gmems, scale_gmems, workspace, o_gmems = _tgmm_refs(
            tables, refs, tail=tail, scaled=step_scales is not None, beside=len(beside_operands))
        ready = None if tail is None else family.partials_ready((pair, pairs, consumers), bool(interpret))
        schedule = functools.partial(
            _tgmm_scheduled, groups=(sizes_gmem, blocks_gmem, block_starts_gmem, order_gmem),
            operands=(lhs_gmem, rhs_gmem, side_gmems), tail=tail, programs=pairs, grid=grid,
            tiles=tiles, stepped=stepped, prologue_axes=prologue_axes, interpreted=bool(interpret),
            k_major=k_major, scale_gmems=scale_gmems, table_gmems=table_gmems, origin=origin,
            dense_steps=stated, beside=None if beside is None else (beside, (rhs_gmem, *beside_gmems)))

        def scope(fixed_smems, fixed_barriers, *meeting, streams):
            halves = meeting[0] if meeting else None
            names = tuple(allocations.blocks)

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
                if active:
                    _sides_loaded(family, side_gmems, prologue_axes, fixed, fixed_refs,
                                  [barrier.at[wg] for barrier in fixed_barriers], depth, g_i)

                def hook_of(step):
                    # A vector read from global memory at the step's rows (`read`).
                    read_refs = {i: side_gmems[i].at[stepped_rows(head, step, block_k, origin)] for i in read}
                    return (None if prologue is None
                            else (prologue, prologue_axes, stepped, fixed, fixed_refs, read_refs))

                staged_at = functools.partial(
                    _tgmm_staged, family=family, stages=names, start=start, group=group,
                    mine=(mine_depth, mine_columns), staging=(rewritten, k_major, unstaged), hook_of=hook_of,
                    halves=halves)
                scaling = scales_of.scaling(step_scales is not None, 1, block_n, 0, mine_depth)
                return _walked_gradient(family, walk, staged_at, allocations.held, exact_sums,
                                        bool(interpret), scaling, family.summed_window(tiles.block_k),
                                        prefetching=prefetching)

            finish = functools.partial(_tgmm_finished, family=family, tiles=tiles, m=m, o_gmems=o_gmems,
                                       partials=None if tail is None else (workspace, ready, pairs),
                                       beside=beside)
            walks = (walk.slots,) if tail is None else (tail.segments, pairs)
            family.persist(streams, walks, schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=allocations.outputs, interpret=bool(interpret),
                           in_flight=family.in_flight, pingpong=tiles.pingpong,
                           unrolled=_gradient_unrolled(family, unstaged=unstaged, exact_sums=exact_sums,
                                                       scaled=step_scales is not None),
                           producer=tiles.producers.of(TGMM), exchanged=allocations.exchanged,
                           chunks=tiles.stated(allocations.outputs, family), whole=allocations.whole,
                           **_summed(family, tiles, exact_sums, allocations.held),
                           **stage_rewrite(rewritten, family, starts_gmem, ends_gmem, block_k))

        family.scoped(scope, *allocations.staged,
                      streams=family.streams(allocations.blocks, tiles.stages, tiles.sharing,
                                             multicast=multicast(tiles, family, allocations.shared),
                                             swizzles=None if step_scales is None else scales_of.SWIZZLES,
                                             joined=operand_streams(rewritten),
                                             **_tgmm_gathered(tables, allocations.blocks, bool(interpret))))

    partials_out, out_type = _tgmm_outputs(lhs, (rhs, *beside_operands), groups[0], (g, m, n), out_dtype,
                                           k_major, beside, tail, (tiles, family, pair * pairs))
    called = (*groups, lhs, rhs, *(table for table in tables if table is not None), *beside_operands,
              *(step_scales or ()), *prologue_operands)
    kernel = family.kernel(body, out_type=(*partials_out, *out_type), grid=(1 if interpret else pairs,),
                           grid_names=("programs",), consumers=consumers + rewritten, interpret=interpret,
                           approx_math=APPROX_MATH, name=TGMM, cluster=pair, registers=registers,
                           producer=tiles.producers.of(TGMM), shared=shared, moves=MOVES,
                           resident=tiles.programs, scalars=len(groups), model_flops=2 * rows * m * n,
                           cost=walk.stated(*called, *partials_out, *out_type))
    return kernel(*called)[len(partials_out):] if beside_operands else kernel(*called)[-1]


def _tgmm_outputs(lhs, cotangents: tuple, sizes, shape: tuple, out_dtype, k_major: bool, beside, tail,
                  workspace: tuple) -> tuple:
    """Dew: a `tgmm` launch's outputs, its kernel's in order: a balanced `tail`'s partials (`_workspace`
    of `workspace`), then each of `cotangents`' gradient, `shape`'s `(groups, depth, width)` at its own
    width (`beside`'s, cotangents side by side)."""
    groups, depth, width = shape
    widths = beside.widths if beside else (width,)
    return _workspace(tail, workspace), tuple(
        _tgmm_declared(lhs, each, sizes, (groups, depth, each_width), out_dtype, k_major)
        for each, each_width in zip(cotangents, widths, strict=True))


def _tgmm_finished(wg, tile: tuple, summed, store, *, active, family: mosaic.Family, tiles: Tiles, m: int,
                   o_gmems: tuple, partials, beside: Beside | None = None) -> None:
    """Dew: consumer `wg`'s share of a `tgmm` tile stored (`mosaic.Family.persist`'s `finish`): at once, or,
    a balanced tail's tile (`partials`: its workspace and readiness flags), its program's partial and the
    other programs' added first (`mosaic.Family.fixed_up`); nothing where its program walks none of it.
    Cotangents side by side (`beside`): a column tile's into its own cotangent's output (`Beside.placed`)."""
    g_i, depth, columns, _, _, gathered, program, _ = tile
    if partials is not None:
        _cleared(family, partials, wg, tiles.cluster, gathered, program)
        if not active:
            return
    place = _tgmm_place(m, depth.start + tiles.share_row(wg), columns.start, tiles)
    if beside is not None:
        beside.placed(lambda out, at: _stored_chunks(
            family, summed, lambda value, there: store(0, value, out.at[g_i], there), at),
            place, columns.start // beside.block_n, o_gmems)
        return
    (o_gmem,) = o_gmems
    out_gmem = o_gmem.at[g_i]
    if partials is None:
        _stored_chunks(family, summed, lambda value, at: store(0, value, out_gmem, at), place)
        return
    (workspace, ready, pairs), (first, gathered, slot, _) = partials, gathered
    cta = mosaic.cluster_index(tiles.cluster)
    held, firsts = tail_of.slots(workspace, cta, wg, pairs)
    family.fixed_up(summed, held, None if ready is None else ready.at[cta, :, wg], program, first, gathered,
                    lambda value: store(0, value, out_gmem, place), firsts=firsts, slot=slot,
                    exchange=store.partials)


def ragged_rows(m: int, *, prologue, k_major: bool) -> bool:
    """Dew: whether `tgmm` takes a depth `m` (its output's rows) that its tile's rows do not divide, its
    last row tile partial (row 2295: GPT-OSS's 2880 divides by no cooperative wgmma tile's 128 rows, so its
    kernel gradient ran one consumer's 64 x 192 tile, 1.79x Triton's time): its depth's loads past the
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


def _tgmm_refs(tables: tuple, refs: tuple, *, tail, scaled: bool, beside: int = 0) -> tuple:
    """Dew: a `tgmm` kernel's refs past its rows and cotangent, named: its gather tables' (`_tables_placed`),
    the further cotangents side by side (`beside` of them), its side operands', its step scales' (where
    `scaled`), a balanced `tail`'s partials (None without one), and its outputs'."""
    table_gmems, refs = _tables_placed(tables, refs)
    beside_gmems, refs = refs[:beside], refs[beside:]
    side_gmems, o_gmems = list(refs[:-1 - beside]), refs[-1 - beside:]
    side_gmems, workspace = (side_gmems, None) if tail is None else (side_gmems[:-1], side_gmems[-1])
    scale_gmems, side_gmems = scales_of.apart(side_gmems, scaled)
    return table_gmems, beside_gmems, side_gmems, scale_gmems, workspace, o_gmems


def _sides_loaded(family: mosaic.Family, side_gmems: list, prologue_axes: tuple, fixed: tuple, refs: list,
                  barriers: list, depth, group) -> None:
    """Dew: a kernel gradient tile's fixed side operands (`stepped_sides`' `fixed`) loaded into `refs`, each
    at the tile's depth and, by group, at its `group`'s (`axes.at_group`), each behind its barrier."""
    family.loaded([(side_gmems[i].at[axes.named(prologue_axes[i], {'depth': depth} | (
                        axes.at_group(prologue_axes[i], side_gmems[i].shape, group)))], ref, barrier)
                   for i, ref, barrier in zip(fixed, refs, barriers, strict=True)])


def _tgmm_staged(index, slots, *, family: mosaic.Family, stages: tuple, start, group: tuple, mine: tuple,
                 staging: tuple[bool, bool, bool], hook_of: Callable, halves) -> tuple:
    """Dew: a streamed kernel gradient step's operands (`_walked_gradient`'s `staged`), its step its group's
    the program walks from its first (`start`): its stages whole where rewritten or K-major (`staging`'s
    first two), its rows' stage transposed beside the cotangent's where unstaged, else this consumer's
    halves of its `stages` prepared (`_staged_halves`), the prologue's hook at the step as `hook_of` states
    it, `mine` the consumer's depth and columns."""
    rewritten, k_major, unstaged = staging
    step = index + start
    if rewritten or k_major:
        return _whole_stages(slots, None if rewritten else mine[0])
    if unstaged:
        return slots['ring_0'].at[:, mine[0]].transpose((1, 0)), slots['ring_1']
    return _staged_halves(family, [slots[name] for name in stages], (step, *group), mine, hook_of(step),
                          halves)


def _tgmm_gathered(tables: tuple, blocks: dict, interpret: bool) -> dict:
    """Dew: a gathered kernel gradient's streams (`family.streams`' arguments, `_gathered`'s for `gmm`): each
    gathered operand's ring (`ring_0` the rows', `ring_1` the cotangent's) its producer's gather, or
    interpreted each of a step's rows its copies (`rings.piece_copies`, at no stated swizzle)."""
    names = gathered_rings(tuple(table is not None for table in tables))
    if not names:
        return {}
    if interpret:
        return {'copies': {name: blocks[name][0][0] * rings.piece_copies(blocks[name][0], blocks[name][1],
                                                                          None, 1) for name in names}}
    return {'gathered': names}


def _tgmm_scheduled(index, *, groups: tuple, operands: tuple, tail: tail_of.Tail | None, programs: int,
                    grid: tuple, tiles: Tiles, stepped: tuple, prologue_axes: tuple,
                    interpreted: bool, origin: int, k_major: bool = False, scale_gmems=None,
                    table_gmems: tuple = (None, None), dense_steps: int | None = None,
                    beside: tuple | None = None) -> tuple:
    """Dew: a streamed kernel gradient's tile at the persistent walk's `index` (`mosaic.Family.persist`'s
    schedule): whether its program walks any of its rows, how many steps, its streams' views (step `j` its
    group's `j`-th step of rows from the program's first, at the tile's depth and columns), and its group,
    depth and columns, its group's steps, the program's first of them, its partials' gatherer (`walked`), its
    program and its group's first step's first row (a multiple of `origin`, `boundaries.step_origin`).
    `groups` are the group sizes', block counts', first blocks' and walking order's references, `operands` the
    rows', cotangent's and side operands', and `table_gmems` each operand's gather table (a gathered operand's
    step its rows at the table's entries, `rings.Rows` of one row). A dense call's one group (`dense_steps`,
    its steps) starts at row 0 and walks every tile's steps, stated, so its walk's trips are known
    (`mosaic_sm80._Walk.rotates`: its ring's slots constants), the walk's as priced (`pricing.tgmm_walk`).
    `beside`, cotangents side by side and their refs, the first `rhs`'s: a column tile reads its own's."""
    sizes_gmem, blocks_gmem, block_starts_gmem, order_gmem = groups
    lhs_gmem, rhs_gmem, side_gmems = operands
    index = tail_of.ordered(tail, index, programs, interpreted)
    g_i, snaked, start, count, gathered = _segmented(tail, index, programs, grid[0] * grid[1], order_gmem,
                                                     sizes_gmem.shape[0])
    m_i, n_i = tail_of.planar_snake(snaked, grid, 1, tiles.grid_block_n)
    family = family_of(tiles, lhs_gmem.dtype)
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

    def gathered_rows(table, block):
        return lambda j: rings.Rows(table, first + j * tiles.block_k, (block,), 1)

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
              else (gmem, gathered_rows(table, extent.start // width_of))
              for name, gmem, table, extent, width_of in zip(('ring_0', 'ring_1'), (lhs_gmem, rhs_gmem),
                                                             table_gmems, (depth, columns),
                                                             (tiles.block_m, width), strict=True)})
    if beside is not None:
        # Cotangents side by side (`Beside.stepped`): the column tile's own cotangent's block.
        side_by_side, cotangent_gmems = beside
        views['ring_1'] = side_by_side.stepped(cotangent_gmems, n_i, row_block)
    if scale_gmems is not None:
        # Its depth rows' scales and its columns', a step's row of each at the tile's (`step_scales`).
        views['row_scales'] = (scale_gmems[0].at[:, depth], scale_block)
        views['column_scales'] = (scale_gmems[1].at[:, columns], scale_block)
    views = {**views,
             **{f'ring_{2 + position}': (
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
    routed: under qwen3-30b-a3b's gate gradient, groups as skewed as a gamma of CV 0.6 ran 1.143 of a
    uniform routing's time walked group by group in index order, 1.060 longest first (row 3614,
    FS-3614-SKEW2-h100), the alternating rounds bringing the slowest program's predicted share from 1.034
    of an even split to 1.014. A group's tiles stay a run of the walk, so a wave shares its rows in the
    L2."""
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
        shares += [(cotangent_stage.at[:, pl.ds((first_atom + j) * atom, atom)],
                    first_atom + j < atoms if short else None) for j in range(atoms_each)]
        slab = None
    else:
        # A core holding its values in scratch memory (`Family.budgets_registers` off: a TPU's VMEM, one
        # consumer) zeroes each stage whole, a slab of its layout's rows at a time (`zero_neighbours_of`'s
        # `slab`), no column share's view of it: selected whole, a 512 x 512 x 1024 grouped kernel gradient
        # held 0.48 MiB past its statement, a slab a column share 0.25 (row 14327, probe/gemm-41d).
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
                     scaling=None, window: int = 1, prefetching: bool = False):
    """Dew: a streamed kernel gradient tile's steps (`walk`, a tile's of `mosaic.Family.persist`;
    `staged(index, slots)` their operands), summed into an fp32 tile of `shape`: as the tensor cores add, or
    with `exact_sums` each step's product summed apart and added into the running sum by an IEEE add (a
    tensor core's accumulation truncates each add), times `scaling(index, slots)`'s multiplier where given
    (`tgmm`'s `step_scales`); with a `window` of several steps (`mosaic.Issuer.summed_window`), the
    tensor cores' sum of each window's steps added at its end, the last window's however short. A tile of
    no steps is zero. `held`, its one accumulator's shape as its launch holds it (`Allocations.held`)."""
    (shape,) = held
    if exact_sums and family.sums_in_persist:
        # Its persist sums the windows itself (`_summed`): the steps walked plainly.
        exact_sums = False
    if exact_sums and scaling is None and window > 1:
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
            scale = None if scaling is None else scaling(index, slots)
            return family.summed_apart(running, lhs, rhs, scale), accumulators

        running, _ = walk(exact_step, family.zeros(shape), ())
        return running

    def step(index, slots, nothing, accumulators, prefetched=None, boundary=None):
        (acc,) = accumulators
        lhs, rhs = staged(index, slots)
        if boundary is not None:
            acc, following = family.products_across(acc, lhs, rhs, prefetched, boundary)
            return (nothing, (acc,)), following
        return nothing, (family.products(acc, lhs, rhs),)

    # A prefetching walk (`tgmm_prefetches`) reads its next step's first fragments under this step's last
    # product, its staging the same at every step.
    prefetch = {'prefetch': lambda slots: family.first_fragments(*staged(0, slots))} if prefetching else {}
    _, (summed,) = walk(step, None, held, **prefetch)
    return summed
