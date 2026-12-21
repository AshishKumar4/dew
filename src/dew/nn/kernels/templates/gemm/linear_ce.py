"""GEMM-fused linear cross-entropy on the shared Mosaic toolkit (docs/design/kernel-templates.md Appendix C
row 25, row 6103): computes per-tile online softmax summaries `(m, l, target_logit)` directly from each
`[block_m, block_n]` fp32 logit accumulator tile without ever materializing `[M, V]` logits in global memory,
then merges column-tile summaries via `dew.nn.categorical.rescaled` and `dew.nn.categorical.target_loss`."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Iterator
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew._rime import facts as unit_cost
from dew.nn import categorical
from dew.nn.kernels import generation, grouped_launch, selection, targets, tuning, xla_products
from dew.nn.kernels.templates import bundles, mosaic, mosaic_sm100, outputs, resources, rings, tail as tail_of
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.gemm import derivation, launched_whole
from dew.nn.kernels.templates.gemm.allocations import Allocations, multicast, side_staging
from dew.nn.kernels.templates.gemm.mosaic_gpu import (
    APPROX_MATH,
    MOVES,
    _oriented,
    _walked_products,
    partial_runs,
)
from dew.nn.kernels.templates.gemm.pricing import (
    TilesTemplate,
    entry_floor,
    epilogue_registers,
    family_of,
    finishing_seconds,
    read_out_seconds,
    side_awaits,
    step_seconds,
    tile_columns,
    tile_rows,
    tiled_walk,
    walk_turns,
)
from dew.nn.kernels.templates.gemm.row_tiles import TMA_ROWS
from dew.nn.kernels.templates.gemm.tiling import Tiles
from dew.nn.precision import exact_products

LINEAR_CE = "dew_linear_ce"
"""Kernel name for GEMM-fused linear cross-entropy launches."""

FINISH_OPERATIONS = 9
"""The vector operations `_linear_ce_finish_tile` spends on a logit beside its one exponential: its rounding
to bf16 and back, its share of the row's maximum and its shift by it, its compare with the row's target and
the target's and the rest's selects and adds (a padded vocabulary's last tile's mask apart). What its walk's
price takes its epilogue's work at (`_walk_seconds`): on an H100's CUDA cores, 0.4 ms of a 4B head's
8192-token loss."""

BEST_OPERATIONS = 5
"""The vector operations a launch forming its rows' predictions (`best`) spends on a logit beside
`FINISH_OPERATIONS`: its compares with the row's maximum and with itself (a NaN), their union, the select of
its column and its share of the row's first such column."""


def supports_dtype(dtype) -> bool:
    """Whether `linear_ce` accepts `dtype` inputs (16-bit real floats for native Mosaic MMA)."""
    return jnp.dtype(dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


def _side_vectors(bias: bool):
    """Target indices per row, and the optional vocabulary bias per column."""
    vectors = ((('rows',), jnp.int32), (('columns',), jnp.float32))
    return vectors if bias else vectors[:1]


def linear_ce_allocations(tiles: Tiles, family: mosaic.Family, *, dtype, transpose_rhs: bool,
                          has_bias: bool = False, interpret: bool = False, logits: bool = False
                          ) -> Allocations:
    """Operand ring and side-vector staging allocations for `linear_ce`: rows `[block_m, block_k]`, vocab
    weights `[block_n, block_k]` (transposed) or `[block_k, block_n]`, and staged `targets` / optional
    `bias`; its per-row summaries are written from registers (`_linear_ce_finish_tile`), staged nowhere;
    with `logits`, its logits' tile in the operands' dtype, the one output the launch stages."""
    del interpret
    block_m, block_n, block_k = tiles.block_m, tiles.block_n, tiles.block_k
    columns = tile_columns(tiles, family)
    rhs_block = (block_n, block_k) if transpose_rhs else (block_k, block_n)
    blocks = {"rows": ((block_m, block_k), dtype), "matrix": (rhs_block, dtype)}
    names, dtypes = zip(*_side_vectors(has_bias), strict=True)
    sides = side_staging(tiles, family, (tiles.share, columns), names, dtypes)
    stored = (((tiles.share, columns), dtype),) if logits else ()
    return Allocations(blocks, sides, stored,
                       (((tiles.share, columns), jnp.float32),), ("matrix",), (), copied=('rows',))


def linear_ce_registers(tiles: Tiles, dtype, *, has_bias: bool, target, best: bool = False) -> int | None:
    """Consumer thread register count for `linear_ce` (`resources.tile_registers` + shared
    `pricing.epilogue_registers`)."""
    family = family_of(tiles, dtype, target)
    if not family.budgets_registers or targets.tpu(target):
        return None
    columns = tile_columns(tiles, family)
    plain = resources.tile_registers(family, tiles.sharing, (tiles.block_m, columns, tiles.block_k), dtype,
                                     stored=(jnp.float32,), rhs_transposed=True)
    # 4 running row vectors (m, l, target_logit, rest; with `best` its first column at m) + targets_row
    # (+ optional bias column vector).
    vectors = (5 + best) * family.row_registers(tiles.share, jnp.float32)
    if has_bias:
        vectors += family.column_registers(columns, jnp.float32)
    # Beside a warpgroup MMA's accumulators, the finish's exponentials, fp32, half its tile's live at once as
    # its row sums take them (a compile-only sm90's 4B head: 256 x 128 and 128 x 256 held within its raised
    # registers, a consumer's 128 x 128 and 64 x 256 accumulators; 256 x 192, priced without them, spilled).
    warpgroup = family.widest_product is not None
    epilogue = epilogue_registers(family, tiles.share, columns, (jnp.float32,), vectors=vectors,
                                  tiles=(jnp.float32,) if warpgroup else (), has_hook=True,
                                  hooked=columns // 2 if warpgroup else None)
    return plain + epilogue


def linear_ce_launch_of(tiles: Tiles, shape: tuple[int, int, int], dtype, *, transpose_rhs: bool,
                        has_bias: bool, target, interpret: bool = False, logits: bool = False,
                        best: bool = False) -> resources.Launch:
    """Resource planner `Launch` for `linear_ce` at `tiles` on `target` (`resources.plan`)."""
    _, _, k = shape
    family = family_of(tiles, dtype, target)
    steps = -(-k // tiles.block_k)

    def scope(stages: int) -> resources.Scope:
        staged = dataclasses.replace(tiles, stages=stages)
        return linear_ce_allocations(
            staged, family, dtype=dtype, transpose_rhs=transpose_rhs, has_bias=has_bias,
            interpret=interpret, logits=logits).scope(family, staged, steps, reduces=True,
                                       reducing_warpgroups=tiles.warpgroups)

    shared = resources.program_shared(targets.shared_budget(target), tiles.programs)
    most = min(shared // ((tiles.block_m + tiles.block_n) * tiles.block_k), max(2, steps))
    most = family.ring_slots or most
    regs = linear_ce_registers(tiles, dtype, has_bias=has_bias, target=target, best=best)
    return resources.Launch(scope, tiles.warpgroups, regs, most=most, producer=tiles.producers.of(LINEAR_CE),
                            entry=entry_floor(tiles, family))


def _linear_ce_finish_tile(wg, tile, accs, *, targets_gmem, bias_gmem, side_smems, side_barriers,
                           out_m, out_l, out_t, out_r, vocab: int, columns: int,
                           family: mosaic.Family, tiles: Tiles, round_logits: bool = False,
                           logits: tuple | None = None, masked: bool = True, out_b=None) -> None:
    """Reduce one `[share, columns]` fp32 logit tile into per-row `(m, l, target_logit, rest)` summaries,
    with `out_b` the tile's first column holding its row's maximum too (`jnp.argmax`'s: its first NaN),
    chunk by chunk (`_chunk_terms`, `_merged`), through the toolkit's native side-operand staging
    (`family.loaded`), each written from its registers (`family.vector_written`); with `round_logits` each
    logit rounds to bf16 before its bias and softmax, as a bf16 head's product does
    (`precision.bf16_product`). With `logits`, `(store, out)`, the persistent launch's store and the logits'
    output, each chunk of the tile is stored there in the output's dtype by the family's staged store
    (`Family.persist`'s). `masked`, where the vocabulary is padded to whole tiles, its columns past `vocab`
    left out of the row's sums.

    A tile in full-lane tensor memory (`mosaic_sm100.Tcgen05Issuer.native_reads`) is reduced as tensor memory
    lays it out natively (`mosaic_sm100.TMEM`: a thread a row, its columns its own registers), read again for
    its logits' store in the epilogue's layout: no lane exchanges a row's reductions, so a B200's 248320-word
    head forming its rows' predictions kept its pair tile at 248 registers (its epilogue's layout spilled
    every tcgen05 tile and stepped the launch down to mma.sync, 4.3x slower). Elsewhere (a 64-row tcgen05
    tile's half-lane accumulators among them) it is reduced as its chunks read out (`Family.chunks`), each
    stored as it is reduced."""
    row_start, ni, col_tile = tile
    part_row = row_start + tiles.share_row(wg)
    row_slice = pl.ds(part_row, tiles.share)
    views = [targets_gmem.at[row_slice]]
    if bias_gmem is not None:
        views.append(bias_gmem.at[pl.ds(col_tile, columns)])
    loads = [(view, smem.at[wg], family.completion(barriers, wg))
             for view, smem, barriers in zip(views, side_smems, side_barriers, strict=True)]
    family.loaded(loads, axes=tuple(names for names, _ in _side_vectors(bias_gmem is not None)))
    bias_smem = None if bias_gmem is None else side_smems[1].at[wg]

    def stored(start: int, chunk: jax.Array) -> None:
        if logits is not None:
            store, out = logits
            store(0, chunk.astype(out.dtype), out, (part_row, 0, tiles.share, col_tile + start, tiles.share,
                                                    TMA_ROWS), within=(start, columns))

    # Full-lane tensor memory's rows reduced in its own layout; any other tile's as its chunks give it (a
    # 64-row tcgen05 tile's whole, in the WGMMA layout: `Tcgen05Issuer.native_reads`).
    tensor = family if isinstance(family, mosaic_sm100.Tcgen05Issuer) and family.native_reads else None
    native = tensor is not None
    if tensor is not None:
        for start, (chunk,) in tensor.chunks(accs):
            stored(start, chunk)
        targets_row = tensor.rows_of(side_smems[0].at[wg], layout=tensor.native_row)
        pieces = _native_pieces(tensor, accs[0], columns, bias_smem)
    else:
        targets_row = family.side_tile(side_smems[0].at[wg], ("rows",))
        pieces = _read_pieces(family, accs, bias_smem, stored)
    terms = None
    for start, chunk, bias, columns_in in pieces:
        z = chunk.astype(jnp.bfloat16).astype(jnp.float32) if round_logits else chunk
        if bias is not None:
            z = z + jax.lax.broadcast_in_dim(bias.astype(jnp.float32), z.shape, (1,))
        found = _chunk_terms(z, columns_in, targets_row, first=col_tile + start, vocab=vocab, masked=masked,
                             best=out_b is not None)
        terms = found if terms is None else _merged(terms, found)
    assert terms is not None
    # From registers, not by a staged bulk copy: a copy's alignment check (a `trap` under a branch) between
    # a persistent launch's tiles put ptxas's warpgroup arrive in a divergent path, serializing every
    # wgmma of an sm90 launch (C7520) and stepping its derivation down to a spilling mma.sync tile.
    m_acc, l_acc, t_acc, r_acc, b_acc = terms
    written = [(m_acc, out_m), (l_acc, out_l), (t_acc, out_t), (r_acc, out_r)]
    if out_b is not None:
        assert b_acc is not None
        written.append((b_acc, out_b))
    for summary, out in written:
        family.vector_written(out.at[ni, row_slice], summary if native else family.as_row(summary))


def _native_pieces(family: mosaic_sm100.Tcgen05Issuer, acc, columns: int, bias_smem) -> Iterator[tuple]:
    """Each `LOAD_COLUMNS` of a tensor-memory tile `acc` in tensor memory's own layout (`mosaic_sm100.TMEM`),
    its bias's columns from `bias_smem` (each thread its every column, `native_column`; None where it takes
    none) and its columns' indices: `(start, chunk, bias, indices)`."""
    width = mosaic_sm100.LOAD_COLUMNS
    for start in range(0, columns, width):
        chunk = family.read(acc, first=start, columns=width, layout=mosaic_sm100.TMEM)
        bias = None if bias_smem is None else plgpu.load(bias_smem.at[pl.ds(start, width)],
                                                         layout=family.native_column, optimized=False)
        yield start, chunk, bias, plgpu.broadcasted_iota(jnp.int32, chunk.shape, 1, layout=mosaic_sm100.TMEM)


def _read_pieces(family: mosaic.Family, accs, bias_smem, stored: Callable[[int, jax.Array], None]
                 ) -> Iterator[tuple]:
    """Each chunk of the tile as its family reads it out (`Family.chunks`), stored (`stored`) before it is
    reduced, its bias's columns from `bias_smem` (`side_tile`; None where it takes none) and its columns'
    indices: `(start, chunk, bias, indices)`."""
    for start, (chunk,) in family.chunks(accs):
        stored(start, chunk)
        bias = (None if bias_smem is None
                else family.side_tile(bias_smem.at[slice(start, start + chunk.shape[1])], ("columns",)))
        yield start, chunk, bias, family.iota(chunk.shape, 1)


ChunkTerms = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]
"""A chunk's rows' `(m, l, target_logit, rest, first)` (`_chunk_terms`), `first` None unless asked."""


def _chunk_terms(z: jax.Array, columns_in: jax.Array, targets_row: jax.Array, *, first: int | jax.Array,
                 vocab: int, masked: bool, best: bool) -> ChunkTerms:
    """A chunk `z` of a tile's logits' rows' terms: each row's maximum, its exponentials' sum against it, its
    target's logit, that sum without the target's column, and with `best` its first column at its maximum.
    `columns_in` each logit's column in the chunk, `first` the chunk's first column in the head; with
    `masked`, its columns past `vocab` none of a row's."""
    if masked:
        # Only a padded vocabulary's last tile holds columns past it, none a row's target.
        z = jnp.where(first + columns_in < vocab, z, jnp.float32(-jnp.inf))
    m_chunk = jnp.max(z, axis=1)
    peak_chunk = jnp.where(jnp.isfinite(m_chunk), m_chunk, jnp.float32(0.0))
    exp_z = jnp.exp(z - jax.lax.broadcast_in_dim(peak_chunk, z.shape, (0,)))
    b_chunk = None
    if best:
        # The chunk's first column at its row's maximum, `jnp.argmax`'s rule (its first NaN where it holds
        # one, its maximum then NaN; an infinite or a whole row's -inf its own): a row's prediction formed
        # beside its maximum, so no reduction reads the stored logits back for it; the chunk's own column,
        # its place in the row added a row. Every chunk holds one.
        at_maximum = (z == jax.lax.broadcast_in_dim(m_chunk, z.shape, (0,))) | (z != z)
        b_chunk = jnp.min(jnp.where(at_maximum, columns_in, jnp.int32(z.shape[1])), axis=1) + first
    # Each row's target's place in the chunk where the chunk holds it, else none of its columns': a target
    # past the vocabulary (a padding id, `categorical.label_logit`'s zero logit) matches no padded column,
    # a padded row's -1 none.
    target_in = targets_row - first
    held = (targets_row >= 0) & (targets_row < vocab) & (target_in >= 0) & (target_in < z.shape[1])
    hit = columns_in == jax.lax.broadcast_in_dim(jnp.where(held, target_in, -1), z.shape, (0,))
    t_chunk = jnp.sum(jnp.where(hit, z, jnp.float32(0.0)), axis=1)
    r_chunk = jnp.sum(jnp.where(hit, jnp.float32(0.0), exp_z), axis=1)
    # The row's sum, its rest and its target's exponential, a row's one where the chunk holds it: the
    # exponential its column took, of the same logit and peak.
    l_chunk = r_chunk + jnp.where(held, jnp.exp(t_chunk - peak_chunk), jnp.float32(0.0))
    return m_chunk, l_chunk, t_chunk, r_chunk, b_chunk


def _merged(before: ChunkTerms, chunk: ChunkTerms) -> ChunkTerms:
    """The terms of a row's columns so far, `before`, and a later chunk's (`_chunk_terms`), as one."""
    m_acc, l_acc, t_acc, r_acc, b_acc = before
    m_chunk, l_chunk, t_chunk, r_chunk, b_chunk = chunk
    if b_chunk is not None:
        assert b_acc is not None
        # A later chunk's columns follow: it takes the first column only past the maximum so far, or holding
        # the row's first NaN.
        later = (m_chunk > m_acc) | ((m_chunk != m_chunk) & (m_acc == m_acc))
        b_acc = jnp.where(later, b_chunk, b_acc)
    merged_m = jnp.maximum(m_acc, m_chunk)
    merged_peak = jnp.where(jnp.isfinite(merged_m), merged_m, jnp.float32(0.0))

    def summed(before_sum, chunk_sum):
        return (categorical.rescaled(m_acc, before_sum, merged_peak)
                + categorical.rescaled(m_chunk, chunk_sum, merged_peak))

    return merged_m, summed(l_acc, l_chunk), t_acc + t_chunk, summed(r_acc, r_chunk), b_acc


def _merge_summaries(out_m: jax.Array, out_l: jax.Array, out_t: jax.Array, out_r: jax.Array,
                     out_b: jax.Array | None = None) -> tuple[jax.Array, ...]:
    """Merge per-column-tile `(m, l, target_logit, rest)` summaries `[col_tiles, M]` into exact
    `(loss, peak, l, rest)` via `dew.nn.categorical.rescaled` and `dew.nn.categorical.target_loss`; with
    `out_b`, each tile's first column at its row's maximum, `best` beside them: each row's first column at
    its maximum, the first column tile holding it, its first there."""
    m_all = jnp.max(out_m, axis=0)
    peak = jnp.where(jnp.isfinite(m_all), m_all, jnp.float32(0.0))
    l_all = jnp.sum(categorical.rescaled(out_m, out_l, peak[None, :]), axis=0)
    r_all = jnp.sum(categorical.rescaled(out_m, out_r, peak[None, :]), axis=0)
    t_all = jnp.sum(out_t, axis=0)
    merged = (categorical.target_loss(peak, l_all, t_all), peak, l_all, r_all)
    if out_b is None:
        return merged
    return (*merged, jnp.take_along_axis(out_b, jnp.argmax(out_m, axis=0)[None, :], axis=0)[0])


def linear_ce(x: jax.Array, weight: jax.Array, targets: jax.Array, *, tiles: Tiles,
              transpose_rhs: bool = True, bias: jax.Array | None = None,
              round_logits: bool = False, multiprocessors: int,
              interpret: bool | plgpu.InterpretGPUParams = False, registers: int | None = None,
              shared: int | None = None, logits: bool = False, best: bool = False) -> tuple[jax.Array, ...]:
    """GEMM-fused linear cross-entropy forward returning `(loss, peak, l, rest)` each `[M]` fp32 without
    materializing `[M, V]` logits in global memory (row 6103); with `best`, each row's first column at its
    maximum too (`[M]` int32: its prediction, `jnp.argmax`'s); with `logits`, the `[M, V]` logits too, in
    `x`'s dtype, each the product's fp32 sum rounded once, stored from the same tiles. A vocabulary its
    tile's columns do not divide runs its last column tile partial where the launch's loads past the matrix
    read zeros and its stores past the logits are dropped (`_width_partial`), its matrix unpadded."""
    if x.ndim != 2 or weight.ndim != 2 or targets.ndim != 1:
        raise ValueError(f"linear_ce expects 2D x/weight and 1D targets, got "
                         f"{x.shape}, {weight.shape}, {targets.shape}")
    if tiles.staging is not None:
        raise ValueError(f"linear_ce stages its summaries at its family's own chunks, not {tiles.staging}")
    m, k = x.shape
    v, kw = weight.shape if transpose_rhs else (weight.shape[1], weight.shape[0])
    if kw != k or targets.shape[0] != m:
        raise ValueError(
            f"linear_ce shape mismatch: x={x.shape}, weight={weight.shape}, targets={targets.shape}")
    if bias is not None and bias.shape != (v,):
        raise ValueError(f"linear_ce bias must have shape ({v},), got {bias.shape}")
    if jnp.dtype(x.dtype) != jnp.dtype(weight.dtype):
        raise ValueError(
            f"native linear_ce requires matching x and weight dtypes, got {x.dtype} and {weight.dtype}")

    family = family_of(tiles, x.dtype)
    m_unit, n_unit, k_unit = tile_rows(tiles, family), tile_columns(tiles, family), tiles.block_k
    m_pad = whole(m, m_unit)
    v_pad = whole(v, n_unit)
    k_pad = whole(k, k_unit)
    # The matrix's columns as the launch reads them: its own where its last tile runs partial.
    v_held = v if _width_partial(tiles, x.dtype, v, interpret, transpose_rhs=transpose_rhs,
                                 has_bias=bias is not None) else v_pad
    if m_pad != m or k_pad != k:
        x = jnp.pad(x, ((0, m_pad - m), (0, k_pad - k)))
    if v_held != v or k_pad != k:
        w_pad = ((0, v_held - v), (0, k_pad - k)) if transpose_rhs else ((0, k_pad - k), (0, v_held - v))
        weight = jnp.pad(weight, w_pad)
    targets_i32 = targets.astype(jnp.int32)
    if m_pad != m:
        targets_i32 = jnp.pad(targets_i32, ((0, m_pad - m),), constant_values=jnp.int32(-1))
    bias_f32 = None if bias is None else bias.astype(jnp.float32)
    if bias_f32 is not None and v_pad != v:
        bias_f32 = jnp.pad(bias_f32, ((0, v_pad - v),))
    out_m, out_l, out_t, out_r, *stored = _linear_ce_mainloop(
        x, weight, targets_i32, bias_f32, (m_pad, v_pad, k_pad, v), tiles=tiles,
        transpose_rhs=transpose_rhs, round_logits=round_logits,
        multiprocessors=multiprocessors, interpret=interpret, has_bias=bias_f32 is not None,
        registers=registers, shared=shared, logits=logits, best=best)
    firsts = [stored.pop(0)] if best else []
    if m_pad != m:
        out_m, out_l, out_t, out_r, *firsts = (each[:, :m] for each in (out_m, out_l, out_t, out_r, *firsts))
    summaries = _merge_summaries(out_m, out_l, out_t, out_r, *firsts)
    # The logits' padded rows and columns, where the launch's operands were padded, left out.
    held: list[jax.Array] = [each if each.shape == (m, v) else each[:m, :v] for each in stored]
    return (*summaries, *held)



def _width_partial(tiles: Tiles, dtype, vocab: int, interpret, *, transpose_rhs: bool,
                   has_bias: bool) -> bool:
    """Whether `linear_ce` at `tiles` runs a vocabulary its tile's columns do not divide with its last column
    tile partial, its matrix and logits unpadded (row 5299's, `mosaic_gpu.partial_runs`): a compiled launch
    whose loads past the matrix read zeros and whose stores past the logits are dropped (a TMA descriptor's
    bounds), its matrix's and logits' rows whole 16 bytes, as its descriptors' strides must be, and at least
    one tile of columns; with no bias, whose column side's copy is no tile of the partial extent."""
    from dew.nn.kernels.templates import copies

    return (not has_bias and tile_columns(tiles, family_of(tiles, dtype)) <= vocab
            and copies.whole_rows(vocab, dtype)
            and partial_runs(tiles, dtype, interpret, transpose_rhs=transpose_rhs)[1])


@tuning.lowered_once(("shape", "tiles", "transpose_rhs", "round_logits", "multiprocessors",
                      "interpret", "has_bias", "registers", "shared", "logits", "best"))
def _linear_ce_mainloop(x: jax.Array, weight: jax.Array, targets: jax.Array, bias: jax.Array | None,
                        shape: tuple[int, int, int, int], *, tiles: Tiles, transpose_rhs: bool,
                        round_logits: bool = False, multiprocessors: int, interpret,
                        has_bias: bool = False, registers: int | None = None, shared: int | None = None,
                        logits: bool = False, best: bool = False) -> tuple[jax.Array, ...]:
    """Compiled/interpreted persistent Mosaic GEMM + online-softmax summary mainloop; with `best`, each column
    tile's first column at its rows' maxima beside the summaries; with `logits`, the logits `[rows, the
    matrix's columns]` in `x`'s dtype stored after them."""
    m, v_pad, k, vocab = shape
    family = family_of(tiles, x.dtype)
    block_m, block_n, block_k = tiles.block_m, tile_columns(tiles, family), tiles.block_k
    consumers, pair = tiles.warpgroups, tiles.cluster
    steps = k // block_k
    grid = (m // (block_m * pair), v_pad // block_n)
    total_tiles = grid[0] * grid[1]
    allocations = linear_ce_allocations(tiles, family, dtype=x.dtype, transpose_rhs=transpose_rhs,
                                        has_bias=has_bias, interpret=bool(interpret), logits=logits)

    def body(*gmems):
        x_gmem, w_gmem, targets_gmem, *rest = gmems
        bias_gmem = rest.pop(0) if has_bias else None  # the body's: no traced value
        out_m, out_l, out_t, out_r, *out_logits = rest
        out_b = out_logits.pop(0) if best else None

        def schedule(index):
            mi, ni = tail_of.planar_snake(index[0], grid, 1, tiles.grid_block_n)
            row_start = mi * (block_m * pair) + mosaic.cluster_index(pair) * block_m
            col_start = ni * block_n
            if family.pairs_product:
                pair_rows = pl.ds(mi * (block_m * pair), block_m * pair)
                views = {
                    "rows": (x_gmem.at[pair_rows], lambda j: rings.Paired((0, j), 0)),
                    "matrix": (w_gmem.at[pl.ds(col_start, block_n)] if transpose_rhs
                               else w_gmem.at[:, pl.ds(col_start, block_n)],
                               lambda j: rings.Paired((0, j) if transpose_rhs else (j, 0),
                                                      0 if transpose_rhs else 1)),
                }
            else:
                views = {
                    "rows": (x_gmem.at[pl.ds(row_start, block_m)], lambda j: (0, j)),
                    "matrix": (w_gmem.at[pl.ds(col_start, block_n)] if transpose_rhs
                               else w_gmem.at[:, pl.ds(col_start, block_n)],
                               (lambda j: (0, j)) if transpose_rhs else (lambda j: (j, 0))),
                }
            return jnp.ones((), jnp.bool_), steps, views, (row_start, ni, col_start)

        def scope(side_smems, side_barriers, *, streams):
            def issue(wg, tile, walk, *, active):
                del tile, active
                mine_rows = pl.ds(tiles.share_row(wg), tiles.share)

                def step(index, slots, carry, accs):
                    del index
                    oriented = _oriented({"matrix": slots["matrix"]}, {"matrix": "rows"}, transpose_rhs)
                    lhs_ref = slots["rows"].at[mine_rows]
                    return carry, (family.products(accs[0], lhs_ref, oriented["matrix"]),)
                return _walked_products(family, walk, step, allocations.held, exact_sums=False, prefetch=None)
            def finish(wg, tile, accs, store, *, active):
                del active
                _linear_ce_finish_tile(
                    wg, tile, accs, targets_gmem=targets_gmem, bias_gmem=bias_gmem,
                    side_smems=side_smems, side_barriers=side_barriers,
                    out_m=out_m, out_l=out_l, out_t=out_t, out_r=out_r, vocab=vocab,
                    columns=block_n, family=family, tiles=tiles, round_logits=round_logits,
                    logits=(store, out_logits[0]) if out_logits else None, masked=v_pad != vocab, out_b=out_b)
            family.persist(streams, (total_tiles,), schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=allocations.outputs, interpret=bool(interpret),
                           in_flight=family.in_flight, unrolled=True, accumulators=allocations.held,
                           producer=tiles.producers.of(LINEAR_CE))

        family.scoped(scope, *allocations.staged,
                      streams=family.streams(allocations.blocks, tiles.stages, tiles.sharing,
                                             multicast=multicast(tiles, family, allocations.shared)))

    # Each summary's rows the call's (its padded rows' axis), which a step's memory planner scales with the
    # batch as it does the logits; its column tiles the head's, fixed.
    summary_type = tuple(outputs.output(dtype, grid[1], outputs.axis(x, 0))
                         for dtype in (jnp.float32,) * 4 + (jnp.int32,) * best)
    columns = outputs.axis(weight, 0 if transpose_rhs else 1)
    logits_type = (outputs.output(x.dtype, outputs.axis(x, 0), columns),) if logits else ()
    out_type = (*summary_type, *logits_type)
    operands = (x, weight, targets, bias) if bias is not None else (x, weight, targets)
    programs = max(total_tiles * pair, pair) if family.walks_scoped and not interpret else multiprocessors
    flops = 2 * m * v_pad * k
    kernel = family.kernel(body, out_type=out_type, grid=(programs // pair,), grid_names=("programs",),
                           consumers=consumers, interpret=interpret, approx_math=APPROX_MATH, name=LINEAR_CE,
                           cluster=pair, resident=tiles.programs, scalars=0, registers=registers,
                           reduces=True, reducing_warpgroups=consumers,
                           producer=tiles.producers.of(LINEAR_CE), shared=shared, moves=MOVES,
                           model_flops=flops,
                           cost=tiled_walk(tiles, family, total_tiles, steps).stated(*operands, *out_type))
    return kernel(*operands)


def _walk_seconds(tiles: Tiles, *, shape: tuple[int, int, int], dtype, target, logits: bool,
                  best: bool = False, has_bias: bool = False) -> float:
    """`linear_ce`'s walk of a `[rows, vocabulary, depth]` head at `tiles` on `target` as the planner prices
    it (`pricing.Walk.priced`), its operands each read once: every tile's products, and its epilogue's
    reduction of every logit (`FINISH_OPERATIONS` and an exponential each, on the CUDA cores and the
    special-function units at once) with the logits' store where it stores them, after its products where
    a tile takes one accumulator turn (`pricing.walk_turns`); and its four fp32 row summaries a column tile
    (five with `best`, its rows' first columns at their maxima formed too, `BEST_OPERATIONS` a logit more),
    the launch's stores of them over the padded rows and their merge's reads over the call's
    (`_merge_summaries`). Infinite where the target states no rate."""
    m, v, k = shape
    family = family_of(tiles, dtype, target)
    itemsize = jnp.dtype(dtype).itemsize
    padded, column_tiles = whole(m, tile_rows(tiles, family)), -(-v // tile_columns(tiles, family))
    walked = padded // tile_rows(tiles, family) * column_tiles
    finish = unit_cost.Work(operations=FINISH_OPERATIONS + BEST_OPERATIONS * best, exponentials=1)
    stored = itemsize if logits else 0.0
    loaded = read_out_seconds(tiles, family, target, dtypes=(dtype,)) if logits else 0.0
    if isinstance(family, mosaic_sm100.Tcgen05Issuer) and family.native_reads:
        loaded += read_out_seconds(tiles, family, target, read=mosaic_sm100.LOAD_COLUMNS)
    elif not logits:
        loaded = read_out_seconds(tiles, family, target)
    # The finish issues its own loads after the products. Every consumer reloads
    # its targets for each vocabulary tile, and its bias for each row tile.
    part = tiles.share, tile_columns(tiles, family)
    vectors = _side_vectors(has_bias)
    waits = side_awaits(family, part, None, vectors, target, turns=walk_turns(tiles, family),
                       during_finish=True)
    moved = sum(n * jnp.dtype(dt).itemsize for n, (_, dt) in zip(part, vectors, strict=False))
    sides = moved * walked * tiles.cluster * tiles.sharing / (m * v)
    walk = tiled_walk(tiles, family, walked, -(-k // tiles.block_k)).priced(
        operand_bytes=k * (m + v) * itemsize, held=m, width=v,
        stored=stored + (0.0 if waits.moved else sides), copied=sides if waits.moved else 0.0, awaited=waits,
        uniform_depth=True, itemsizes=(itemsize, itemsize), multiprocessors=target.multiprocessors or 1,
        step_seconds=step_seconds(tiles, target, (itemsize, itemsize), issued=dtype),
        bandwidth=target.memory_rate, launch_seconds=target.launch_seconds, target=target,
        finishing=finishing_seconds(finish, m * v, target),
        loaded=loaded)
    summaries = (4 + best) * jnp.dtype(jnp.float32).itemsize * (padded + m) * column_tiles
    return math.inf if walk is None else walk.seconds(1) + summaries / target.memory_rate


def derive_linear_ce(shape: tuple[int, int, int], dtype, target, *, transpose_rhs: bool = True,
                     has_bias: bool = False, interpret: bool = False,
                     refused: Callable[[Tiles], bool] | None = None, ba=None, logits: bool = False,
                     best: bool = False) -> Tiles | None:
    """Derive a legal `Tiles` for `linear_ce` on `target` via shared `derivation.derived` and
    `MOSAIC_LINEAR_CE.candidate`; with `logits`, a launch staging its logits' tiles too; with `best`, one
    forming its rows' predictions."""
    if not supports_dtype(dtype):
        return None
    m, v, k = shape
    groups = bundles.groups(target.generation, dtype, stated=True, tpu=targets.tpu(target))
    if not groups:
        return None
    if ba is None:
        w_shape = (v, k) if transpose_rhs else (k, v)
        bias_spec = jax.ShapeDtypeStruct((v,), jnp.float32) if has_bias else None
        ba = MOSAIC_LINEAR_CE.bind(jax.ShapeDtypeStruct((m, k), dtype),
                                   jax.ShapeDtypeStruct(w_shape, dtype),
                                   jax.ShapeDtypeStruct((m,), jnp.int32), bias_spec,
                                   transpose_rhs=transpose_rhs, interpret=interpret, logits=logits, best=best)
    multiprocessors = target.multiprocessors or 1
    for tried in (tried for layouts in groups for tried in derivation.paired_first(layouts, m)):
        family0 = tried[0]
        row_unit = family0.role_rows * family0.consumers * family0.cluster
        col_unit = family0.column_unit(dtype) * (family0.cluster if family0.pairs_product else 1)
        step_unit = family0.depths(dtype)[-1]
        aligned_m = whole(m, row_unit)
        # Where the launch may run its last column tile partial (`_width_partial`'s bounded loads), every
        # width its family's one product spans is weighed, the vocabulary unpadded whichever it takes (a
        # 4B's 151936 words, 593.5 tiles of 256, took 128 where its walk priced 256 a tenth faster).
        ragged = (not interpret and not has_bias and family0.bounded_loads
                  and not family0.operands_in_registers)
        aligned_v = whole(v, math.lcm(col_unit, family0.widest_product or col_unit) if ragged else col_unit)
        aligned_k = whole(k, step_unit)

        def candidate(tile: Tiles) -> bool:
            if refused is not None and refused(tile):
                return False
            return MOSAIC_LINEAR_CE.candidate(ba, tile, target)

        def launch_of(tile: Tiles, *, rm: int = aligned_m, rv: int = aligned_v,
                      rk: int = aligned_k) -> resources.Launch:
            return linear_ce_launch_of(tile, (rm, rv, rk), dtype, transpose_rhs=transpose_rhs,
                                       has_bias=has_bias, target=target, interpret=interpret, logits=logits,
                                       best=best)

        tile = derivation.derived(tried, rows=aligned_m, depth=aligned_k, width=aligned_v, dtype=dtype,
                                  multiprocessors=multiprocessors, target=target, candidate=candidate,
                                  launch_of=launch_of, grouped=False, dense=True, ragged=True, walked_rows=m,
                                  walk=functools.partial(_walk_seconds, shape=(m, v, k), dtype=dtype,
                                                         target=target, logits=logits, best=best,
                                                         has_bias=has_bias))
        if tile is not None:
            return tile
    return None


@dataclasses.dataclass(frozen=True)
class MosaicLinearCE(TilesTemplate):
    """GEMM-fused linear cross-entropy on the shared `TilesTemplate`/`KernelOp` certification path
    (row 6103)."""

    KERNEL: ClassVar[str] = LINEAR_CE
    config_cls: ClassVar[type[Tiles]] = Tiles

    def _supports_ba(self, ba) -> bool:
        x, weight = ba.arguments["x"], ba.arguments["weight"]
        return supports_dtype(x.dtype) and jnp.dtype(x.dtype) == jnp.dtype(weight.dtype)
    def _shape(self, ba) -> tuple[int, int, int]:
        x, w = ba.arguments["x"], ba.arguments["weight"]
        v = w.shape[0] if ba.arguments["transpose_rhs"] else w.shape[1]
        return x.shape[0], v, x.shape[1]

    def launch_of(self, ba, config: Tiles, target=None) -> resources.Launch:
        target = generation.gpu_target() if target is None else target
        return linear_ce_launch_of(config, self._shape(ba), ba.arguments["x"].dtype,
                                   transpose_rhs=ba.arguments["transpose_rhs"],
                                   has_bias=ba.arguments["bias"] is not None, target=target,
                                   interpret=ba.arguments["interpret"], logits=ba.arguments["logits"],
                                   best=ba.arguments["best"])

    def registers(self, ba, config: Tiles, target=None) -> int | None:
        target = generation.gpu_target() if target is None else target
        return linear_ce_registers(config, ba.arguments["x"].dtype,
                                   has_bias=ba.arguments["bias"] is not None, target=target,
                                   best=ba.arguments["best"])

    def candidate(self, ba, config: Tiles, target) -> bool:
        x, weight = ba.arguments["x"], ba.arguments["weight"]
        return (supports_dtype(x.dtype) and jnp.dtype(x.dtype) == jnp.dtype(weight.dtype)
                and self._plain_family(ba, config, target, lambda family: linear_ce_allocations(
                    config, family, dtype=x.dtype, transpose_rhs=ba.arguments["transpose_rhs"],
                    has_bias=ba.arguments["bias"] is not None, interpret=ba.arguments["interpret"],
                    logits=ba.arguments["logits"]).blocks)
                is not None)

    def derived(self, ba, target) -> Tiles | None:
        return derive_linear_ce(self._shape(ba), ba.arguments["x"].dtype, target,
                                transpose_rhs=ba.arguments["transpose_rhs"],
                                has_bias=ba.arguments["bias"] is not None,
                                interpret=ba.arguments["interpret"], ba=ba, logits=ba.arguments["logits"],
                                best=ba.arguments["best"])

    def _fwd(self, x: jax.Array, weight: jax.Array, targets: jax.Array, bias: jax.Array | None = None, *,
             transpose_rhs: bool = True, round_logits: bool = False,
             interpret: bool = False, logits: bool = False, best: bool = False, config: Tiles,
             return_residuals: bool = False):
        del return_residuals
        target = generation.gpu_target()
        bound = self.bind(x, weight, targets, bias, transpose_rhs=transpose_rhs, round_logits=round_logits,
                          interpret=interpret, logits=logits, best=best)
        mp = config.cluster if interpret else unit_cost.wave(target.multiprocessors, config.programs)
        regs = self.registers(bound, config, target)
        shared = regs and self.staged_bytes(bound, config, target)
        out = linear_ce(x, weight, targets, tiles=config, transpose_rhs=transpose_rhs, bias=bias,
                        round_logits=round_logits, multiprocessors=mp,
                        interpret=grouped_launch.INTERPRETED if interpret else False,
                        registers=regs, shared=shared, logits=logits, best=best)
        return out, None


MOSAIC_LINEAR_CE = MosaicLinearCE()
"""The singleton Mosaic GEMM-fused linear cross-entropy launch on `TilesTemplate`/`KernelOp`."""

@dataclasses.dataclass(eq=False)
class LinearCECase:
    """Facts deciding whether `chunked._forward` runs Mosaic GEMM-fused CE or chunked XLA: its operands'
    dtypes, sharding and precision, and its tile (`plan`'s), planned only once the requirements before
    `launch` take the call (an A100's receipt timed the fused loss on par with chunked XLA at a 151936-word
    head, its forward and training step alike, never materializing the logits)."""
    whole: bool
    exact_products: bool
    dtype_ok: bool
    plan: Callable[[], Tiles | None]
    on_gpu: bool
    """Whether the call's code is chosen for a GPU (`generation.backend`), read before an interpreted host
    call assumes the interpreted target's."""
    rime_eligible: bool = False
    """Whether the call's layout/outputs (`transpose_rhs=True`, `logits=False`, matching 16-bit operands on
    a supported CUDA target) match `rime.linear_ce` + `rime.linear_ce_merge`."""

    @functools.cached_property
    def tile(self) -> Tiles | None:
        return self.plan()


LINEAR_CE_OP: selection.Op[LinearCECase] = selection.Op(generation.Choice.LINEAR_CE, (
    selection.Kernel("rime", (
        selection.Requirement(
            "dtype", lambda case: case.dtype_ok,
            "Rime linear-CE requires matching bfloat16/float16 operand dtypes", generation.INHERENT),
        selection.Requirement(
            "sharding", lambda case: case.whole,
            "automatic mesh axes keep chunked XLA outside per-shard launch", "ledger 1306"),
        selection.Requirement(
            "precision", lambda case: case.exact_products,
            "precision does not match bf16/fp16 exact fp32 accumulation", generation.INHERENT),
        selection.Requirement(
            "host", lambda case: case.on_gpu,
            "a host's: the fused loss runs interpreted there, far behind chunked XLA", generation.INHERENT,
            kind="measured"),
        selection.Requirement(
            "rime_contract", lambda case: case.rime_eligible,
            "Rime linear-CE requires transposed weights without materialized logits", generation.INHERENT,
            kind="handoff"),
    )),
    selection.Kernel("mosaic", (
        selection.Requirement(
            "dtype", lambda case: case.dtype_ok,
            "Mosaic linear-CE requires matching bfloat16/float16 operand dtypes", generation.INHERENT),
        selection.Requirement(
            "sharding", lambda case: case.whole,
            "automatic mesh axes keep chunked XLA outside per-shard launch", "ledger 1306"),
        selection.Requirement(
            "precision", lambda case: case.exact_products,
            "precision does not match bf16/fp16 exact fp32 accumulation", generation.INHERENT),
        selection.Requirement(
            "host", lambda case: case.on_gpu,
            "a host's: the fused loss runs interpreted there, far behind chunked XLA", generation.INHERENT,
            kind="measured"),
        selection.Requirement(
            "launch", lambda case: case.tile is not None,
            "no legal Mosaic linear-CE tile holds this shape/dtype on the target", generation.INHERENT),
    )),
    selection.Kernel("xla", (), generic=True),
))
"""The LM loss's fused linear cross-entropy selector, its own choice (`linear_ce`, row 12457): naming the
grouped products' kernel (`grouped_matmul`) leaves the loss on its chunked XLA program; GPU runs default to
`rime` when `rime_eligible`, `mosaic` when materialized logits or an explicit `linear_ce='mosaic'` pin is
requested, and `xla` otherwise."""


def _rime_linear_ce(x: jax.Array, weight: jax.Array, targets: jax.Array,
                    bias: jax.Array | None, *, round_logits: bool, best: bool) -> tuple[jax.Array, ...]:
    """Run fused `rime.linear_ce` + `rime.linear_ce_merge` StableHLO composites directly."""
    from dew._rime import composites

    v = weight.shape[0]
    targets_i32 = targets.astype(jnp.int32)
    bias_f32 = None if bias is None else bias.astype(jnp.float32)
    accurate = generation.numerics().forms == "accurate"
    ce_out = composites.linear_ce(
        x, weight, targets_i32, bias=bias_f32, round_logits=round_logits,
        emit_best=best, accurate=accurate)
    in_m, in_l, in_t, in_r = ce_out[:4]
    in_b = ce_out[4] if best else None
    merged = composites.linear_ce_merge(
        in_m, in_l, in_t, in_r, targets_i32, vocab_size=v, in_b=in_b, accurate=accurate)
    loss, peak, mass, rest, *rest_out = merged
    # Dew's chunked CE scores out-of-range targets by their log partition (`categorical.label_logit`).
    tok_ok = (targets_i32 >= 0) & (targets_i32 < v)
    loss = jnp.where(tok_ok, loss, peak + jnp.log(mass))
    return (loss, peak, mass, rest, *rest_out)


def mosaic_linear_ce(x: jax.Array, weight: jax.Array, targets: jax.Array,
                     bias: jax.Array | None = None, *, transpose_rhs: bool = True,
                     precision: jax.lax.PrecisionLike = None, logits: bool = False, best: bool = False
                     ) -> tuple[jax.Array, ...] | None:
    """Run the fused linear-CE kernel selected by `LINEAR_CE_OP` (`'rime'` via `rime.linear_ce` +
    `rime.linear_ce_merge`, or `'mosaic'` via `MOSAIC_LINEAR_CE` returning `(loss, peak, mass, rest)` and
    optional `best`/`logits`), else `None` so `dew.objectives.lm.chunked._forward` runs its portable chunked
    XLA path untouched (rows 6103, 12136). A bf16 head (`precision` the `BF16_BF16_F32` algorithm) rounds
    each logit to bf16 before its bias and softmax, as `chunked._tile_logits` does forward and backward."""
    with xla_products.committed_context((x, weight, targets)):
        # The call's own platform, read before an interpreted host call assumes the interpreted target's.
        on_gpu = generation.backend() == "gpu"
        with xla_products.interpreted_context(interpret_on_cpu=True):
            interpreting = xla_products.interpreted(interpret_on_cpu=True)
            kernel = _selected_linear_ce(
                x, weight, targets, bias, transpose_rhs=transpose_rhs, precision=precision,
                on_gpu=on_gpu, interpreting=interpreting,
                whole=launched_whole(x, weight, targets, bias), logits=logits, best=best)
            if kernel == "rime":
                return _rime_linear_ce(
                    x, weight, targets, bias, round_logits=precision is BF16_HEAD, best=best)
            if kernel != "mosaic":
                return None
            return MOSAIC_LINEAR_CE(x, weight, targets, bias, transpose_rhs=transpose_rhs,
                                    round_logits=precision is BF16_HEAD, interpret=interpreting,
                                    logits=logits, best=best)


BF16_HEAD = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
"""A bf16 head's algorithm (`chunked.BF16`), whose every logit rounds to bf16."""


def _selected_linear_ce(x, weight, targets, bias, *, transpose_rhs: bool, precision: jax.lax.PrecisionLike,
                        on_gpu: bool, interpreting: bool, whole: bool, logits: bool = False,
                        best: bool = False, published: bool = True) -> str:
    """Which `LINEAR_CE_OP` kernel (`'rime'`, `'mosaic'`, or `'xla'`) takes the head's loss, read within
    the operands' committed and interpreted contexts."""
    from dew.nn.kernels import gemm

    dtype_ok = supports_dtype(x.dtype) and jnp.dtype(x.dtype) == jnp.dtype(weight.dtype)
    exact = exact_products(precision, x.dtype) if dtype_ok else False
    rime_ok = (not logits and transpose_rhs and dtype_ok and x.shape[0] > 0
               and weight.shape[0] > 0 and x.shape[1] > 0)

    def plan() -> Tiles | None:
        if interpreting:
            return derive_linear_ce(
                (x.shape[0], weight.shape[0] if transpose_rhs else weight.shape[1], x.shape[1]),
                x.dtype, generation.interpreted_target(), transpose_rhs=transpose_rhs,
                has_bias=bias is not None, interpret=True, logits=logits, best=best)
        return gemm._planned(MOSAIC_LINEAR_CE, MOSAIC_LINEAR_CE.bind(
            *gemm._abstract(x, weight), jax.ShapeDtypeStruct(targets.shape, jnp.int32),
            *gemm._abstract(bias), transpose_rhs=transpose_rhs, round_logits=precision is BF16_HEAD,
            interpret=False, logits=logits, best=best))

    route = selection.decided(LINEAR_CE_OP, LinearCECase(whole, exact, dtype_ok, plan, on_gpu, rime_ok))
    return (generation.published(route) if published else route).kernel


def _fused(x, weight, targets, bias, *, transpose_rhs: bool, precision: jax.lax.PrecisionLike, on_gpu: bool,
           interpreting: bool, whole: bool, logits: bool = False, best: bool = False,
           published: bool = True) -> bool:
    """Whether `LINEAR_CE_OP` takes a fused loss (`'rime'` or `'mosaic'`)."""
    return _selected_linear_ce(
        x, weight, targets, bias, transpose_rhs=transpose_rhs, precision=precision, on_gpu=on_gpu,
        interpreting=interpreting, whole=whole, logits=logits, best=best,
        published=published) in ("rime", "mosaic")


def takes_head_gradients(states: jax.Array, table: jax.Array, targets: jax.Array, *, dtype,
                         precision: jax.lax.PrecisionLike) -> bool:
    """Whether a plain head's gradients (the bounded head's, `chunked._bounded_head_bwd`, of no bias, cap,
    temperature, scale, exclusion or picked target) take the template's products, its logits' cotangent
    formed in the first's epilogue (`head_tile_gradients`): a bf16 head's (`BF16_HEAD`: its cotangent
    rounded to bf16 as both its backward products read it), wherever `LINEAR_CE_OP` takes its fused loss
    of `states` and `table` multiplied in `dtype`, the head's operands' (read, never converted here): asked
    unreported, the gradients' own products reporting what runs (a head whose forward skipped the fused loss,
    `chunked`'s predicting one, reports no fused route for its gradients)."""
    if precision is not BF16_HEAD:
        return False
    x, weight = (jax.ShapeDtypeStruct(operand.shape, dtype) for operand in (states, table))
    with xla_products.committed_context((states, table, targets)):
        on_gpu = generation.backend() == "gpu"
        with xla_products.interpreted_context(interpret_on_cpu=True):
            return _fused(x, weight, targets, None, transpose_rhs=True, precision=precision, on_gpu=on_gpu,
                          interpreting=xla_products.interpreted(interpret_on_cpu=True),
                          whole=launched_whole(states, table, targets), published=False)


def _logits_cotangent(acc, targets, peaks, masses, rests, d_loss, d_partition, columns) -> jax.Array:
    """A tile of a bf16 head's logits' cotangent from its product's fp32 sums `acc` (`head_tile_gradients`'
    epilogue): each logit the product rounded to bf16 as the head's (`chunked._tile_logits`), its
    exponential against the row's maximum (`peaks`), then the categorical's one rule
    (`categorical.logits_cotangent`) of the row's sum and rest (`masses`, `rests`) and its loss's and
    partition's cotangents. A row's target, `targets`, and each column's place, `columns`, count from the
    tile's first column (fp32, exact below 2**24)."""
    logits = acc.astype(jnp.bfloat16).astype(jnp.float32)
    exponentials = jnp.exp(logits - peaks[:, None])
    share, target = categorical.logits_cotangent(exponentials, masses, rests, d_loss, d_partition)
    return jnp.where(columns[None, :] == targets[:, None], target, share)


def head_tile_gradients(states: jax.Array, matrix: jax.Array, targets: jax.Array, peaks: jax.Array,
                        masses: jax.Array, rests: jax.Array, d_loss: jax.Array,
                        d_partition: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A bf16 head's gradients at one vocabulary tile (`takes_head_gradients`): the states' `[tokens,
    features]` share and the tile's own `[columns, features]`, both fp32, from its logits' cotangent
    (`_logits_cotangent`) formed in the epilogue of the tile's product over every token and rounded to bf16
    as the head's backward reads it, then its two products (`gemm`, `gemm_t`): the template's walks, no
    fp32 logits held. `states` and `matrix` (the tile's `[columns, features]` rows of the head) bf16,
    `targets` each row's target counted from the tile's first column."""
    from dew.nn.kernels import gemm
    from dew.nn.kernels.templates.hooks import Hook, Side

    rows = tuple(Side(vector.astype(jnp.float32), ("rows",))
                 for vector in (targets, peaks, masses, rests, d_loss, d_partition))
    columns = Side(jnp.arange(matrix.shape[0], dtype=jnp.float32), ("columns",))
    # Interpreted where the call's fused loss is (a host's, named; `mosaic_linear_ce`), its target the
    # interpreted GPU's, as its launches.
    with xla_products.interpreted_context(interpret_on_cpu=True):
        d_logits = gemm.gemm(states, matrix, None, transpose_rhs=True, out_dtype=jnp.bfloat16,
                             epilogue=Hook(_logits_cotangent, (*rows, columns)), interpret_on_cpu=True)
        d_states = gemm.gemm(d_logits, matrix, None, out_dtype=jnp.float32, interpret_on_cpu=True)
        d_matrix = gemm.gemm_t(d_logits, states, None, out_dtype=jnp.float32, interpret_on_cpu=True)[0]
    return d_states, d_matrix


HeadTerms = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None, jax.Array]
"""`head_terms`' rows' terms, their predictions where asked, and the logits they were taken of."""


def head_terms(states: jax.Array, matrix: jax.Array, targets: jax.Array, *, best: bool) -> HeadTerms | None:
    """A bf16 head's logits over a chunk of tokens and its rows' terms from the one launch that stores them
    (`linear_ce`'s `logits`): `(loss, peak, mass, rest, first, logits)`, each row's loss, maximum,
    exponentials' sum against it and that sum without the target's column (fp32 `[tokens]`), with `best` its
    first column at its maximum (int32 `[tokens]`, its prediction; else None), and the `[tokens, columns]`
    logits, a bf16 head's values (`precision.bf16_product`), the terms taken of them as stored. `states`
    `[tokens, features]` and the head's `matrix` rows `[columns, features]` bf16, `targets` each row's target
    column. Selected on these operands as the launch that runs (`mosaic_linear_ce`'s `logits`): None where
    `LINEAR_CE_OP` takes none, the caller's own program then the chunk's."""
    found = mosaic_linear_ce(states, matrix, targets, precision=BF16_HEAD, logits=True, best=best)
    if found is None:
        return None
    loss, peak, mass, rest, *first, logits = found
    return loss, peak, mass, rest, first[0] if best else None, logits
