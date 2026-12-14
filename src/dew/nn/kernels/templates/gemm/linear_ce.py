"""GEMM-fused linear cross-entropy on the shared Mosaic toolkit (docs/design/kernel-templates.md Appendix C
row 25, row 6103): computes per-tile online softmax summaries `(m, l, target_logit)` directly from each
`[block_m, block_n]` fp32 logit accumulator tile without ever materializing `[M, V]` logits in global memory,
then merges column-tile summaries via `dew.nn.categorical.rescaled` and `dew.nn.categorical.target_loss`."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import ClassVar

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn import categorical
from dew.nn.kernels import generation, grouped_launch, selection, targets, tuning, xla_products
from dew.nn.kernels.templates import (
    bundles,
    cost as unit_cost,
    mosaic,
    outputs,
    resources,
    rings,
    tail as tail_of,
)
from dew.nn.kernels.templates.axes import whole
from dew.nn.kernels.templates.gemm import derivation, launched_whole
from dew.nn.kernels.templates.gemm.allocations import Allocations, multicast, typed
from dew.nn.kernels.templates.gemm.mosaic_gpu import (
    APPROX_MATH,
    MOVES,
    _oriented,
    _walked_products,
    partial_runs,
)
from dew.nn.kernels.templates.gemm.pricing import (
    TilesTemplate,
    epilogue_registers,
    family_of,
    step_seconds,
    tile_columns,
    tile_rows,
    tiled_walk,
)
from dew.nn.kernels.templates.gemm.row_tiles import TMA_ROWS
from dew.nn.kernels.templates.gemm.tiling import CONSUMERS, Tiles
from dew.nn.precision import exact_products

LINEAR_CE = "dew_linear_ce"
"""Kernel name for GEMM-fused linear cross-entropy launches."""

FINISH_OPERATIONS = 9
"""The vector operations `_linear_ce_finish_tile` spends on a logit beside its one exponential: its rounding
to bf16 and back, its share of the row's maximum and its shift by it, its compare with the row's target and
the target's and the rest's selects and adds (a padded vocabulary's last tile's mask apart). What its walk's
price takes its epilogue's work at (`_walk_seconds`): on an H100's CUDA cores, 0.4 ms of a 4B head's
8192-token loss."""


def supports_dtype(dtype) -> bool:
    """Whether `linear_ce` accepts `dtype` inputs (16-bit real floats for native Mosaic MMA)."""
    return jnp.dtype(dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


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
    side_specs = [((tiles.share,), typed(jnp.int32))]
    if has_bias:
        side_specs.append(((columns,), typed(jnp.float32)))
    sides = family.staging("side", side_specs)
    stored = (((tiles.share, columns), dtype),) if logits else ()
    return Allocations(blocks, (sides["side_smems"], sides["side_barriers"]), stored,
                       (((tiles.share, columns), jnp.float32),), ("matrix",), (), copied=('rows',))


def linear_ce_registers(tiles: Tiles, dtype, *, has_bias: bool, target) -> int | None:
    """Consumer thread register count for `linear_ce` (`resources.tile_registers` + shared
    `pricing.epilogue_registers`)."""
    family = family_of(tiles, dtype, target)
    if not family.budgets_registers or targets.tpu(target):
        return None
    columns = tile_columns(tiles, family)
    plain = resources.tile_registers(family, tiles.sharing, (tiles.block_m, columns, tiles.block_k), dtype,
                                     stored=(jnp.float32,), rhs_transposed=True)
    # 4 running row vectors (m, l, target_logit, rest) + targets_row (+ optional bias column vector).
    vectors = 5 * family.row_registers(tiles.share, jnp.float32)
    if has_bias:
        vectors += family.column_registers(columns, jnp.float32)
    # Beside the accumulators, the finish's exponentials, fp32, half its tile's live at once as its row sums
    # take them (a compile-only sm90's 4B head: 256 x 128 and 128 x 256 held its raised 240 registers, a
    # consumer's 128 x 128 and 64 x 256 accumulators; 256 x 192 spilled 4.5 KB, priced without them).
    epilogue = epilogue_registers(family, tiles.share, columns, (jnp.float32,), vectors=vectors,
                                  tiles=(jnp.float32,), has_hook=True, hooked=columns // 2)
    return plain + epilogue


def linear_ce_launch_of(tiles: Tiles, shape: tuple[int, int, int], dtype, *, transpose_rhs: bool,
                        has_bias: bool, target, interpret: bool = False, logits: bool = False
                        ) -> resources.Launch:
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
    regs = linear_ce_registers(tiles, dtype, has_bias=has_bias, target=target)
    return resources.Launch(scope, tiles.warpgroups, regs, most=most, producer=tiles.producers.of(LINEAR_CE))


def _linear_ce_finish_tile(wg, tile, accs, *, targets_gmem, bias_gmem, side_smems, side_barriers,
                           out_m, out_l, out_t, out_r, vocab: int, columns: int,
                           family: mosaic.Family, tiles: Tiles, round_logits: bool = False,
                           logits: tuple | None = None, masked: bool = True) -> None:
    """Reduce one `[share, columns]` fp32 logit tile into per-row `(m, l, target_logit, rest)` summaries
    through the toolkit's native side-operand staging (`family.loaded`/`side_tile`), each written from its
    registers (`family.vector_written`/`as_row`); with `round_logits` each logit rounds to bf16 before its
    bias and softmax, as a bf16 head's product does (`precision.bf16_product`). With `logits`, `(store,
    out)`, the persistent launch's store and the logits' output, each chunk of the tile is stored there in
    the output's dtype as it is reduced, by the family's staged store (`Family.persist`'s). `masked`, where
    the vocabulary is padded to whole tiles, its columns past `vocab` left out of the row's sums."""
    row_start, ni, col_tile = tile
    part_row = row_start + tiles.share_row(wg)
    row_slice = pl.ds(part_row, tiles.share)
    loads = [(targets_gmem.at[row_slice], side_smems[0].at[wg], side_barriers[0].at[wg])]
    load_axes: tuple[tuple[str, ...], ...] = (("rows",),)
    if bias_gmem is not None:
        loads.append((bias_gmem.at[pl.ds(col_tile, columns)], side_smems[1].at[wg], side_barriers[1].at[wg]))
        load_axes = (("rows",), ("columns",))
    family.loaded(loads, axes=load_axes)
    targets_row = family.side_tile(side_smems[0].at[wg], ("rows",))

    m_acc = l_acc = t_acc = r_acc = None
    for start, (chunk,) in family.chunks(accs):
        if logits is not None:
            store, out = logits
            store(0, chunk.astype(out.dtype), out, (part_row, 0, tiles.share, col_tile + start, tiles.share,
                                                    TMA_ROWS), within=(start, columns))
        z = chunk.astype(jnp.bfloat16).astype(jnp.float32) if round_logits else chunk
        if bias_gmem is not None:
            bias_col = family.side_tile(side_smems[1].at[wg].at[slice(start, start + z.shape[1])],
                                        ("columns",)).astype(jnp.float32)
            z = z + jax.lax.broadcast_in_dim(bias_col, z.shape, (1,))
        columns_in = family.iota(z.shape, 1)
        if masked:
            # Only a padded vocabulary's last tile holds columns past it, none a row's target.
            z = jnp.where(col_tile + start + columns_in < vocab, z, jnp.float32(-jnp.inf))
        m_chunk = jnp.max(z, axis=1)
        peak_chunk = jnp.where(jnp.isfinite(m_chunk), m_chunk, jnp.float32(0.0))
        exp_z = jnp.exp(z - jax.lax.broadcast_in_dim(peak_chunk, z.shape, (0,)))
        # Each row's target's place in the chunk, a row's own (a padded row's -1 none of its columns).
        target_in = targets_row - (col_tile + start)
        hit = columns_in == jax.lax.broadcast_in_dim(target_in, z.shape, (0,))
        t_chunk = jnp.sum(jnp.where(hit, z, jnp.float32(0.0)), axis=1)
        r_chunk = jnp.sum(jnp.where(hit, jnp.float32(0.0), exp_z), axis=1)
        # The row's sum, its rest and its target's exponential, a row's one where the chunk holds it: the
        # exponential its column took, of the same logit and peak.
        held = (target_in >= 0) & (target_in < z.shape[1])
        l_chunk = r_chunk + jnp.where(held, jnp.exp(t_chunk - peak_chunk), jnp.float32(0.0))
        if m_acc is None:
            m_acc, l_acc, t_acc, r_acc = m_chunk, l_chunk, t_chunk, r_chunk
        else:
            assert l_acc is not None and t_acc is not None and r_acc is not None
            merged_m = jnp.maximum(m_acc, m_chunk)
            merged_peak = jnp.where(jnp.isfinite(merged_m), merged_m, jnp.float32(0.0))
            l_acc = (categorical.rescaled(m_acc, l_acc, merged_peak)
                     + categorical.rescaled(m_chunk, l_chunk, merged_peak))
            r_acc = (categorical.rescaled(m_acc, r_acc, merged_peak)
                     + categorical.rescaled(m_chunk, r_chunk, merged_peak))
            m_acc = merged_m
            t_acc = t_acc + t_chunk

    assert m_acc is not None and l_acc is not None and t_acc is not None and r_acc is not None
    # From registers, not by a staged bulk copy: a copy's alignment check (a `trap` under a branch) between
    # a persistent launch's tiles put ptxas's warpgroup arrive in a divergent path, serializing every
    # wgmma of an sm90 launch (C7520) and stepping its derivation down to a spilling mma.sync tile.
    for summary, out in ((m_acc, out_m), (l_acc, out_l), (t_acc, out_t), (r_acc, out_r)):
        family.vector_written(out.at[ni, row_slice], family.as_row(summary))


def _merge_summaries(out_m: jax.Array, out_l: jax.Array, out_t: jax.Array, out_r: jax.Array
                     ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Merge per-column-tile `(m, l, target_logit, rest)` summaries `[col_tiles, M]` into exact
    `(loss, peak, l, rest)` via `dew.nn.categorical.rescaled` and `dew.nn.categorical.target_loss`."""
    m_all = jnp.max(out_m, axis=0)
    peak = jnp.where(jnp.isfinite(m_all), m_all, jnp.float32(0.0))
    l_all = jnp.sum(categorical.rescaled(out_m, out_l, peak[None, :]), axis=0)
    r_all = jnp.sum(categorical.rescaled(out_m, out_r, peak[None, :]), axis=0)
    t_all = jnp.sum(out_t, axis=0)
    return categorical.target_loss(peak, l_all, t_all), peak, l_all, r_all


def linear_ce(x: jax.Array, weight: jax.Array, targets: jax.Array, *, tiles: Tiles,
              transpose_rhs: bool = True, bias: jax.Array | None = None,
              round_logits: bool = False, multiprocessors: int,
              interpret: bool | plgpu.InterpretGPUParams = False, registers: int | None = None,
              shared: int | None = None, logits: bool = False) -> tuple[jax.Array, ...]:
    """GEMM-fused linear cross-entropy forward returning `(loss, peak, l, rest)` each `[M]` fp32 without
    materializing `[M, V]` logits in global memory (row 6103); with `logits`, the `[M, V]` logits too, in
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
        registers=registers, shared=shared, logits=logits)
    if m_pad != m:
        out_m, out_l, out_t, out_r = out_m[:, :m], out_l[:, :m], out_t[:, :m], out_r[:, :m]
    summaries = _merge_summaries(out_m, out_l, out_t, out_r)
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
                      "interpret", "has_bias", "registers", "shared", "logits"))
def _linear_ce_mainloop(x: jax.Array, weight: jax.Array, targets: jax.Array, bias: jax.Array | None,
                        shape: tuple[int, int, int, int], *, tiles: Tiles, transpose_rhs: bool,
                        round_logits: bool = False, multiprocessors: int, interpret,
                        has_bias: bool = False, registers: int | None = None, shared: int | None = None,
                        logits: bool = False) -> tuple[jax.Array, ...]:
    """Compiled/interpreted persistent Mosaic GEMM + online-softmax summary mainloop; with `logits`, the
    logits `[rows, the matrix's columns]` in `x`'s dtype stored beside the summaries."""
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
        bias_gmem = rest.pop(0) if bias is not None else None
        out_m, out_l, out_t, out_r, *out_logits = rest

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
                    logits=(store, out_logits[0]) if out_logits else None, masked=v_pad != vocab)
            family.persist(streams, (total_tiles,), schedule, issue, finish, consumers=consumers,
                           axis="programs", outputs=allocations.outputs, interpret=bool(interpret),
                           in_flight=family.in_flight, unrolled=True, accumulators=allocations.held,
                           producer=tiles.producers.of(LINEAR_CE))

        side_specs = [((tiles.share,), targets_gmem)]
        if bias_gmem is not None:
            side_specs.append(((block_n,), bias_gmem))
        sides = family.staging("side", side_specs)
        family.scoped(scope, sides["side_smems"], sides["side_barriers"],
                      streams=family.streams(allocations.blocks, tiles.stages, tiles.sharing,
                                             multicast=multicast(tiles, family, allocations.shared)))

    summary_type = (outputs.output(jnp.float32, grid[1], m),) * 4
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


def _walk_seconds(tiles: Tiles, *, shape: tuple[int, int, int], dtype, target, logits: bool) -> float:
    """`linear_ce`'s walk of a `[rows, vocabulary, depth]` head at `tiles` on `target` as the planner prices
    it (`pricing.Walk.priced`), its operands each read once: every tile's products, and its epilogue's
    reduction of every logit (`FINISH_OPERATIONS` and an exponential each, on the CUDA cores and the
    special-function units at once) with the logits' store where it stores them, after its products where
    a tile takes one accumulator turn (`pricing.walk_turns`). Infinite where the target states no rate."""
    m, v, k = shape
    family = family_of(tiles, dtype, target)
    itemsize = jnp.dtype(dtype).itemsize
    walked = -(-m // tile_rows(tiles, family)) * -(-v // tile_columns(tiles, family))
    rates = unit_cost.rates(target, device=True)
    finishing = (0.0 if rates.cuda is None or rates.special is None
                 else m * v * max(FINISH_OPERATIONS / rates.cuda, 1 / rates.special))
    walk = tiled_walk(tiles, family, walked, -(-k // tiles.block_k)).priced(
        operand_bytes=k * (m + v) * itemsize, held=m, width=v, stored=itemsize if logits else 0.0,
        uniform_depth=True, itemsizes=(itemsize, itemsize), multiprocessors=target.multiprocessors or 1,
        step_seconds=step_seconds(tiles, target, (itemsize, itemsize), issued=dtype),
        bandwidth=target.memory_rate, launch_seconds=target.launch_seconds, target=target,
        finishing=finishing)
    return math.inf if walk is None else walk.seconds(1)


def derive_linear_ce(shape: tuple[int, int, int], dtype, target, *, transpose_rhs: bool = True,
                     has_bias: bool = False, interpret: bool = False,
                     refused: Callable[[Tiles], bool] | None = None, ba=None, logits: bool = False
                     ) -> Tiles | None:
    """Derive a legal `Tiles` for `linear_ce` on `target` via shared `derivation.derived` and
    `MOSAIC_LINEAR_CE.candidate`; with `logits`, a launch staging its logits' tiles too."""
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
                                   transpose_rhs=transpose_rhs, interpret=interpret, logits=logits)
    multiprocessors = target.multiprocessors or 1
    for tried in (tried for layouts in groups for tried in derivation.paired_first(layouts, m)):
        family0 = tried[0]
        row_unit = family0.role_rows * min(family0.consumers, CONSUMERS) * family0.cluster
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
                                       has_bias=has_bias, target=target, interpret=interpret, logits=logits)

        tile = derivation.derived(tried, rows=aligned_m, depth=aligned_k, width=aligned_v, dtype=dtype,
                                  multiprocessors=multiprocessors, target=target, candidate=candidate,
                                  launch_of=launch_of, grouped=False, dense=True, ragged=True, walked_rows=m,
                                  walk=functools.partial(_walk_seconds, shape=(m, v, k), dtype=dtype,
                                                         target=target, logits=logits))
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
                                   interpret=ba.arguments["interpret"], logits=ba.arguments["logits"])

    def registers(self, ba, config: Tiles, target=None) -> int | None:
        target = generation.gpu_target() if target is None else target
        return linear_ce_registers(config, ba.arguments["x"].dtype,
                                   has_bias=ba.arguments["bias"] is not None, target=target)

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
                                interpret=ba.arguments["interpret"], ba=ba, logits=ba.arguments["logits"])

    def _fwd(self, x: jax.Array, weight: jax.Array, targets: jax.Array, bias: jax.Array | None = None, *,
             transpose_rhs: bool = True, round_logits: bool = False,
             interpret: bool = False, logits: bool = False, config: Tiles, return_residuals: bool = False):
        del return_residuals
        target = generation.gpu_target()
        bound = self.bind(x, weight, targets, bias, transpose_rhs=transpose_rhs, round_logits=round_logits,
                          interpret=interpret, logits=logits)
        mp = config.cluster if interpret else unit_cost.wave(target.multiprocessors, config.programs)
        regs = self.registers(bound, config, target)
        shared = regs and self.staged_bytes(bound, config, target)
        out = linear_ce(x, weight, targets, tiles=config, transpose_rhs=transpose_rhs, bias=bias,
                        round_logits=round_logits, multiprocessors=mp,
                        interpret=grouped_launch.INTERPRETED if interpret else False,
                        registers=regs, shared=shared, logits=logits)
        return out, None


MOSAIC_LINEAR_CE = MosaicLinearCE()
"""The singleton Mosaic GEMM-fused linear cross-entropy launch on `TilesTemplate`/`KernelOp`."""

LINEAR_CE_ROW = "ledger 6103"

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

    @functools.cached_property
    def tile(self) -> Tiles | None:
        return self.plan()


LINEAR_CE_OP: selection.Op[LinearCECase] = selection.Op(generation.Choice.LINEAR_CE, (
    selection.Kernel("mosaic", (
        selection.Requirement(
            "dtype", lambda case: case.dtype_ok,
            "Mosaic linear-CE requires matching bfloat16/float16 operand dtypes", LINEAR_CE_ROW),
        selection.Requirement(
            "sharding", lambda case: case.whole,
            "automatic mesh axes keep chunked XLA outside per-shard launch", LINEAR_CE_ROW),
        selection.Requirement(
            "precision", lambda case: case.exact_products,
            "precision does not match bf16/fp16 exact fp32 accumulation", LINEAR_CE_ROW),
        selection.Requirement(
            "host", lambda case: case.on_gpu,
            "a host's: the fused loss runs interpreted there, far behind chunked XLA", LINEAR_CE_ROW,
            kind="measured"),
        selection.Requirement(
            "launch", lambda case: case.tile is not None,
            "no legal Mosaic linear-CE tile holds this shape/dtype on the target", LINEAR_CE_ROW),
    )),
    selection.Kernel("xla", (), generic=True),
))
"""The LM loss's fused linear cross-entropy selector, its own choice (`linear_ce`, row 12457): naming the
grouped products' kernel (`grouped_matmul`) leaves the loss on its chunked XLA program, and only `linear_ce`
named `mosaic` forces the fused kernel, whose refusals (precision, launch) are then the run's to see."""


def mosaic_linear_ce(x: jax.Array, weight: jax.Array, targets: jax.Array,
                     bias: jax.Array | None = None, *, transpose_rhs: bool = True,
                     precision: jax.lax.PrecisionLike = None
                     ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array] | None:
    """Run `MOSAIC_LINEAR_CE` when `LINEAR_CE_OP` selects `'mosaic'` (returning `(loss, peak, mass,
    rest)`), else `None` so `dew.objectives.lm.chunked._forward` runs its portable chunked XLA path
    untouched (rows 6103, 12136). A bf16 head (`precision` the `BF16_BF16_F32` algorithm) rounds each logit
    to bf16 before its bias and softmax, as `chunked._tile_logits` does forward and backward."""
    with xla_products.committed_context((x, weight, targets)):
        # The call's own platform, read before an interpreted host call assumes the interpreted target's.
        on_gpu = generation.backend() == "gpu"
        with xla_products.interpreted_context(interpret_on_cpu=True):
            interpreting = xla_products.interpreted(interpret_on_cpu=True)
            if not _fused(x, weight, targets, bias, transpose_rhs=transpose_rhs, precision=precision,
                          on_gpu=on_gpu, interpreting=interpreting,
                          whole=launched_whole(x, weight, targets, bias)):
                return None
            return MOSAIC_LINEAR_CE(x, weight, targets, bias, transpose_rhs=transpose_rhs,
                                    round_logits=precision is BF16_HEAD, interpret=interpreting)


BF16_HEAD = jax.lax.DotAlgorithmPreset.BF16_BF16_F32
"""A bf16 head's algorithm (`chunked.BF16`), whose every logit rounds to bf16."""


def _fused(x, weight, targets, bias, *, transpose_rhs: bool, precision: jax.lax.PrecisionLike, on_gpu: bool,
           interpreting: bool, whole: bool) -> bool:
    """Whether `LINEAR_CE_OP` takes the head's fused loss (`mosaic_linear_ce`), read within the operands'
    committed and interpreted contexts: `on_gpu` the call's own platform's, `interpreting` its launch's
    (a host's, named), `whole` whether it reads its operands whole (`launched_whole`); `x` and `weight` as
    the products read them (arrays or stand-ins)."""
    from dew.nn.kernels import gemm

    dtype_ok = supports_dtype(x.dtype) and jnp.dtype(x.dtype) == jnp.dtype(weight.dtype)
    exact = exact_products(precision, x.dtype) if dtype_ok else False

    def plan() -> Tiles | None:
        if interpreting:
            return derive_linear_ce(
                (x.shape[0], weight.shape[0] if transpose_rhs else weight.shape[1], x.shape[1]),
                x.dtype, generation.interpreted_target(), transpose_rhs=transpose_rhs,
                has_bias=bias is not None, interpret=True)
        return gemm._planned(MOSAIC_LINEAR_CE, MOSAIC_LINEAR_CE.bind(
            *gemm._abstract(x, weight), jax.ShapeDtypeStruct(targets.shape, jnp.int32),
            *gemm._abstract(bias), transpose_rhs=transpose_rhs, round_logits=precision is BF16_HEAD,
            interpret=False))

    case = LinearCECase(whole, exact, dtype_ok, plan, on_gpu)
    return selection.select(LINEAR_CE_OP, case).kernel == "mosaic"


def takes_head_gradients(states: jax.Array, table: jax.Array, targets: jax.Array, *, dtype,
                         precision: jax.lax.PrecisionLike) -> bool:
    """Whether a plain head's gradients (the bounded head's, `chunked._bounded_head_bwd`, of no bias, cap,
    temperature, scale, exclusion or picked target) take the template's products, its logits' cotangent
    formed in the first's epilogue (`head_tile_gradients`): a bf16 head's (`BF16_HEAD`: its cotangent
    rounded to bf16 as both its backward products read it), wherever `LINEAR_CE_OP` takes its fused loss
    of `states` and `table` multiplied in `dtype`, the head's operands' (read, never converted here)."""
    if precision is not BF16_HEAD:
        return False
    x, weight = (jax.ShapeDtypeStruct(operand.shape, dtype) for operand in (states, table))
    with xla_products.committed_context((states, table, targets)):
        on_gpu = generation.backend() == "gpu"
        with xla_products.interpreted_context(interpret_on_cpu=True):
            return _fused(x, weight, targets, None, transpose_rhs=True, precision=precision, on_gpu=on_gpu,
                          interpreting=xla_products.interpreted(interpret_on_cpu=True),
                          whole=launched_whole(states, table, targets))


def _tile_cotangent(logits, targets, peaks, masses, rests, d_loss, d_partition, columns) -> jax.Array:
    """A tile of a bf16 head's logits' cotangent, fp32, from its fp32 `logits` (bf16's values): each logit's
    exponential against the row's maximum (`peaks`), then the categorical's one rule
    (`categorical.logits_cotangent`) of the row's sum and rest (`masses`, `rests`) and its loss's and
    partition's cotangents, the target's entry where a column is the row's target. A row's target,
    `targets`, and each column's place, `columns`, count from the tile's first column (fp32, exact below
    2**24)."""
    exponentials = jnp.exp(logits - peaks[:, None])
    share, target = categorical.logits_cotangent(exponentials, masses, rests, d_loss, d_partition)
    return jnp.where(columns[None, :] == targets[:, None], target, share)


def _logits_cotangent(acc, targets, peaks, masses, rests, d_loss, d_partition, columns) -> jax.Array:
    """`_tile_cotangent` of a product's fp32 sums `acc` (`head_tile_gradients`' epilogue), each logit the
    sum rounded to bf16 as the head's (`chunked._tile_logits`)."""
    logits = acc.astype(jnp.bfloat16).astype(jnp.float32)
    return _tile_cotangent(logits, targets, peaks, masses, rests, d_loss, d_partition, columns)


def _stored_cotangent(logits, targets, peaks, masses, rests, d_loss, d_partition, columns) -> jax.Array:
    """`_tile_cotangent` of a tile of the head's stored bf16 `logits` (`head_chunk_gradients`' prologue),
    rounded to their dtype once, as both of its products read it."""
    return _tile_cotangent(logits.astype(jnp.float32), targets, peaks, masses, rests, d_loss, d_partition,
                           columns).astype(logits.dtype)


def _cotangent_hook(form: Callable, axis: str, width: int, rows: tuple[jax.Array, ...]):
    """The hook forming a head's logits' cotangent in a product (`form`, `_logits_cotangent` or
    `_stored_cotangent`): its six row vectors (`targets`, `peaks`, `masses`, `rests`, `d_loss`,
    `d_partition`) side operands along the rows, and each of its `width` columns' place along `axis`, the
    product's columns (an epilogue's) or its depth (a prologue's)."""
    from dew.nn.kernels.templates.hooks import Hook, Side

    return Hook(form, (*(Side(vector.astype(jnp.float32), ("rows",)) for vector in rows),
                       Side(jnp.arange(width, dtype=jnp.float32), (axis,))))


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

    hook = _cotangent_hook(_logits_cotangent, "columns", matrix.shape[0],
                           (targets, peaks, masses, rests, d_loss, d_partition))
    # Interpreted where the call's fused loss is (a host's, named; `mosaic_linear_ce`), its target the
    # interpreted GPU's, as its launches.
    with xla_products.interpreted_context(interpret_on_cpu=True):
        d_logits = gemm.gemm(states, matrix, None, transpose_rhs=True, out_dtype=jnp.bfloat16, epilogue=hook,
                             interpret_on_cpu=True)
        d_states = gemm.gemm(d_logits, matrix, None, out_dtype=jnp.float32, interpret_on_cpu=True)
        d_matrix = gemm.gemm_t(d_logits, states, None, out_dtype=jnp.float32, interpret_on_cpu=True)[0]
    return d_states, d_matrix


def head_logits(states: jax.Array, matrix: jax.Array) -> jax.Array:
    """A bf16 head's logits over a chunk of tokens, `[tokens, columns]` bf16: the template's product of the
    bf16 `states` `[tokens, features]` and the head's `matrix` rows `[columns, features]`, its fp32 sums
    rounded to bf16 once, a bf16 head's values (`precision.bf16_product`), as the fused head reads them
    (`head_chunk_gradients`, a caller's row terms). Interpreted where the call's fused loss is
    (`head_tile_gradients`)."""
    from dew.nn.kernels import gemm

    with xla_products.interpreted_context(interpret_on_cpu=True):
        return gemm.gemm(states, matrix, None, transpose_rhs=True, out_dtype=jnp.bfloat16,
                         interpret_on_cpu=True)


def head_terms(states: jax.Array, matrix: jax.Array, targets: jax.Array) -> tuple[jax.Array, ...]:
    """A bf16 head's logits over a chunk of tokens and its rows' terms from the one launch that stores them
    (`linear_ce`'s `logits`): `(loss, peak, mass, rest, logits)`, each row's loss, maximum, exponentials'
    sum against it and that sum without the target's column (fp32 `[tokens]`), and the `[tokens, columns]`
    logits, `head_logits`' values, the terms taken of them as stored. `states` `[tokens, features]` and
    the head's `matrix` rows `[columns, features]` bf16, `targets` each row's target column. Interpreted
    where the call's fused loss is (`head_tile_gradients`)."""
    with xla_products.interpreted_context(interpret_on_cpu=True):
        return MOSAIC_LINEAR_CE(states, matrix, targets, None, transpose_rhs=True, round_logits=True,
                                interpret=xla_products.interpreted(interpret_on_cpu=True), logits=True)


def head_chunk_gradients(logits: jax.Array, matrix: jax.Array, states: jax.Array, targets: jax.Array,
                         peaks: jax.Array, masses: jax.Array, rests: jax.Array, d_loss: jax.Array,
                         d_partition: jax.Array) -> tuple[jax.Array, jax.Array]:
    """A bf16 head's gradients over a chunk of tokens from its stored bf16 `logits` (`head_logits`'): the
    states' `[tokens, features]` and the head's `[columns, features]`, both fp32, each a product of the
    template whose prologue forms the logits' cotangent from the logits it reads (`_stored_cotangent`,
    rounded to bf16 once, alike for both), so no cotangent is stored: `logits @ matrix` and `logits.T @
    states`. The rows' `peaks`, `masses` and `rests` are the caller's row terms of the same logits, `targets`
    each row's target column, `d_loss` and `d_partition` each row's loss and partition cotangents.
    Interpreted where the call's fused loss is (`head_tile_gradients`)."""
    from dew.nn.kernels import gemm

    hook = _cotangent_hook(_stored_cotangent, "depth", logits.shape[1],
                           (targets, peaks, masses, rests, d_loss, d_partition))
    with xla_products.interpreted_context(interpret_on_cpu=True):
        d_states = gemm.gemm(logits, matrix, None, prologue=hook, out_dtype=jnp.float32,
                             interpret_on_cpu=True)
        d_matrix = gemm.gemm_t(logits, states, None, prologue=hook, out_dtype=jnp.float32,
                               interpret_on_cpu=True)[0]
    return d_states, d_matrix
