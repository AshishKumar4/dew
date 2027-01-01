"""A depth read's departure from the stream its sources sum to, its sources scored and weighed in one pass
over them (`mixed_sources`): each source's row scored by a query against its normalized row, the scores'
shares, and the sources weighed by them, each source read once a pass on a GPU (Rime's `rime.mixed_sources`,
its tables mixed in the launch, row 20143), where XLA's own lowering read every source a kernel a term (a
LoopRes read's 46 kernels, its traffic ten times the sources', row 17566).

A read's `kind`:

- `anchored`: the departure `Σ_s ((ω_s + β_s) alpha_s - ω_s) v_s` from the stream that gives each source
  the weight `starts` (`ω`), `alpha = n softmax_s(score_s)` over the sources it reads, `β` its bias, a row a
  source a table row (`attention_residuals.anchored_departure`);
- `mixture`: the softmax mixture replacing that stream, `Σ_s (softmax_s(score_s) - ω_s) v_s`.

`score_s = q · v_s rms(v_s) (/ √D) + q_known · k_s`, `q` the read's query rows weighed by `at`; a source a
read does not read (`valid` zero) is no term of it, its score minus infinity. Every value in float32; the
sources' cotangents in their dtype. A read's last source may be a `Partial` (a stream less the one its
sub-block opened at), formed where the launch reads it, and the read may hand on that stream shifted by the
departure (`shifted`), rounded once to its dtype. On a mesh, each shard reads its own whole rows
(`row_maps.whole_rows`), the tables whole on each and their gradients summed over the shards. Its selector
(`MIXED_SOURCES`) runs Rime's launch on a GPU; any other read is XLA's arithmetic of it, its meaning
(`_reference`): a CPU's, a TPU's, and on a GPU a float64 read's or one Rime's planner declines, its route
stating the refusal."""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
from jax.core import eval_jaxpr

from dew._rime import rows_dispatch
from dew._rime.composites import common as rime_common
from dew.mesh import spec_axes
from dew.nn import programs
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.norm_swiglu import DTYPES
from dew.nn.kernels.row_maps import mesh_anchor, whole_rows, whole_rows_plan
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.precision import EXACT_FLOAT32, exact_float32, precision_names, rms_statistics, widened
from dew.nn.sharding import (
    Replicas,
    explicit_placement,
    explicit_spec,
    manual_map,
    replica_operand,
    spec_partitions,
    split_axes,
    typed_mesh,
    varying_like,
    whole_first,
    whole_tables,
)


def knot_precision() -> jax.lax.Precision | str | None:
    """Matmul precision for FP32 knot-table, query, and bias adjoint contractions (`exact_float32(None)`):
    uses TF32 (`Precision.HIGH`) in default fast GPU mode instead of forcing SIMT FP32 (`EXACT_FLOAT32`),
    honors `accurate=True` or explicit `'highest'`, and upgrades any configured dot algorithm whose
    `programs.dot_arithmetic` falls below the active floor (`TF32_TF32_F32` in fast mode, `F32_F32_F32` in
    accurate mode) — including `BF16_BF16_F32`, `F16_F16_F32`, `F16_F16_F16`, and custom `DotAlgorithm`s —
    so learned FP32 knot tables never narrow operands or accumulators (rows 21544, 21598)."""
    from dew.nn.kernels.generation import numerics

    resolved = exact_float32(None)
    accurate = numerics().accurate
    if (algo := programs.dot_arithmetic(resolved, jnp.float32, jnp.float32)) is not None:
        floor_preset = (jax.lax.DotAlgorithmPreset.F32_F32_F32 if accurate
                        else jax.lax.DotAlgorithmPreset.TF32_TF32_F32)
        floor = programs.dot_arithmetic(floor_preset, jnp.float32, jnp.float32)
        assert floor is not None
        reach = min(*floor.largest, float(jnp.finfo(jnp.float32).max))
        meets = (algo.digits >= floor.digits and algo.accumulation_bits >= floor.accumulation_bits
                 and (floor.imprecise or not algo.imprecise) and min(algo.largest) >= reach)
        if not meets:
            return EXACT_FLOAT32 if accurate else jax.lax.Precision.HIGH
    elif accurate and precision_names(resolved) <= {"DEFAULT", "HIGH"}:
        return EXACT_FLOAT32
    return resolved

KINDS = ("anchored", "mixture")
"""The reads a call takes (`mixed_sources`' `kind`)."""


_FLOAT32 = jnp.dtype(jnp.float32)


class Partial(NamedTuple):
    """A read's source formed where its launch reads it, `state - anchor` (a stream less the one its sub-block
    opened at, `attention_residuals.PeriodReads`), in float32 a tile at a time: never a whole array."""

    state: jax.Array
    anchor: jax.Array


def _leaves(source) -> tuple:
    """A source's rowed operands: itself, or a `Partial`'s state and anchor."""
    return tuple(source) if isinstance(source, Partial) else (source,)


def _rowed(sources) -> tuple:
    return tuple(leaf for source in sources for leaf in _leaves(source))


def partial_offset(state: jax.Array, anchor: jax.Array, stream_dtype: jnp.dtype,
                   wide: jnp.dtype | None = None) -> jax.Array:
    """A `Partial` source's offset `(state - anchor)` rounded to its stream's dtype then widened to `wide`:
    one precision wherever a launch or epilogue reads it (`_whole`, `adapted_read._packed_shift`)."""
    target = jnp.dtype(jnp.float32) if wide is None else wide
    return (state.astype(target) - anchor.astype(target)).astype(stream_dtype).astype(target)


def _whole(source) -> jax.Array:
    """A source whole, in at least float32: a `Partial`'s difference in its stream's dtype, as its launch
    forms it."""
    if isinstance(source, Partial):
        return partial_offset(source.state, source.anchor, source.state.dtype,
                              jnp.promote_types(source.state.dtype, jnp.float32))
    return widened(source)


@dataclasses.dataclass(frozen=True)
class _Read:
    """A read's static facts: its kind, sources, query rows, width, row weights' period (`per`: rows a weight
    row serves), epsilon, whether its scores are over the root of the width and it returns the stream its
    starts weigh."""

    kind: str
    n: int
    r: int
    width: int
    per: int
    eps: float
    scaled: bool
    stream: bool
    shifted: bool = False
    """Whether the read hands on its last source's (a `Partial`'s) state shifted by the departure."""
    dtype: jnp.dtype = _FLOAT32
    """Its outputs' dtype: the partial source's state's where it hands on the shifted stream (the stream's
    own, rounded once), else float32 (a departure and the adapters' stream, as every read's)."""
    device_rows: int = dataclasses.field(kw_only=True)
    """The rows a device holds of its sources, as they are placed (`_source_rows`): what its XLA mixes of
    knots are sized by, its sources flattened past their layout."""

    @property
    def factor(self) -> float:
        return self.width ** -0.5 if self.scaled else 1.0

    @property
    def anchored(self) -> bool:
        return self.kind == "anchored"


class _Operands(NamedTuple):
    sources: tuple
    at: jax.Array
    queries: jax.Array
    starts: jax.Array
    bias: jax.Array | None
    known: jax.Array | None
    valid: jax.Array | None


def whole_mixed_sources(values, at, queries, *, kind: str, starts, bias=None, known=None, valid=None,
                        norm_eps: float, scaled: bool, stream: bool = False, shifted: bool = False, axes=None,
) -> tuple[jax.Array, ...]:
    """A read's departure from its sources' stream (`KINDS`), float32 `[..., D]`, a tuple of it and, where
    `stream`, beside it the stream `Σ_s ω_s v_s` its starts weigh (the adapters' input), from the same pass.

    `values`: a tuple of `n` sources `[..., D]`. `at`: the read's row weights, `[r]` (every row's) or `[...,
    r]` over the sources' leading axes (a unit axis where a weight row serves every row along it,
    `pass_rules.over_streams`), read where a row is, never spread per row. `queries` `[r, D]`; `starts` `[n]`;
    `bias` `[r, n, D]` (`anchored`); `known` `[r, n]`, each row's identity query against each source's key,
    weighed by `at` into the scores; `valid` `[n]`, one where the read reads a source, none of whose terms it
    takes where zero. `axes`: the sources' logical axes, which place their rows on a mesh where an automatic
    axis splits them (`row_maps.whole_rows`). The last of `values` may be a `Partial`, formed where the
    launch reads it; with it, `shifted` hands on its state plus the departure (in place of the departure), and
    its shifted stream in its state's dtype, rounded once; its departure and stream in float32, as any
    read's. Its operands whole, no partial sums nor reductions (`sharding.whole_first`), as `mixed_sources`,
    the public read, and a read composing it (`attention_residuals.anchored_departure`) take them first."""
    if kind not in KINDS:
        raise ValueError(f"a read is one of {KINDS}, not {kind!r}")
    if (kind == "anchored") != (bias is not None and whole_tables(bias).ndim == 3):
        raise ValueError("an anchored read takes a bias a row a source `[r, n, D]`, a mixture none")
    values = tuple(values)
    if shifted and not isinstance(values[-1], Partial):
        raise ValueError("a read hands on a shifted stream of its partial source alone: its last source is "
                         "a Partial")
    operands = (values, jnp.asarray(at), queries, jnp.asarray(starts), *map(_table, (bias, known, valid)))
    read = functools.partial(_mixed, kind=kind, eps=norm_eps, scaled=scaled, stream=stream, shifted=shifted)
    return (rows_per_shard(read, operands, axes, (True,) * (1 + stream)) if launches(values)
            else read(*whole_tables(operands)))


def _table(table):
    """A read's table operand: None, a table held as copies (`sharding.Replicas`) as it is, an array."""
    return table if table is None or isinstance(table, Replicas) else jnp.asarray(table)


mixed_sources = whole_first(whole_mixed_sources)
"""`whole_mixed_sources` of its operands taken whole first (`sharding.whole_first`): the public read."""


def whole_adapter_inputs(values, at, queries, *, starts, bias=None, known=None, valid=None, norm_eps: float,
                         scaled: bool, dtype, axes=None,
                         fixed_scores: jax.Array | None = None) -> tuple[jax.Array, jax.Array]:
    """An adapted read's operands of its adapters' products (rows 17674, 18759, 18901): each row's shares of
    its sources, `[..., n]` fp32 (`mixed_sources`' own: `_source_shares`, an anchored read's `n softmax`),
    and the stream its starts weigh, `Σ_s ω_s v_s` in fp32, RMS-normalized (`norms.residual_rmsnorm`'s
    arithmetic, `norm_eps`) and rounded once to `dtype` (the first product's compute dtype), `[..., D]`.
    When `fixed_scores` `[..., F]` is supplied, skips rescoring the leading `F` fixed sources. Uses factored
    tensor-core/XLA scoring (`_factored_read`) so neither forward nor backward materializes `[R, D]` mixed
    query rows or runs slow scalar `row_walk` passes. Its operands whole, as `whole_mixed_sources`' are."""
    kind = "mixture" if bias is None else "anchored"
    operands = (tuple(values), jnp.asarray(at),
                None if fixed_scores is None else jnp.asarray(fixed_scores),
                queries, jnp.asarray(starts), *map(_table, (bias, known, valid)))
    mapped = launches(values) or any(explicit_spec(leaf) is not None for leaf in _rowed(values))
    read = functools.partial(_adapted, kind=kind, eps=norm_eps, scaled=scaled, dtype=jnp.dtype(dtype))
    # Its shares a value a row a source, its normalized stream a row's features.
    shares, normed = (rows_per_shard(read, operands, axes, (False, True), rowed=1) if mapped
                      else read(*whole_tables(operands)))
    return shares, normed


adapter_inputs = whole_first(whole_adapter_inputs)
"""`whole_adapter_inputs` of its operands taken whole first (`sharding.whole_first`): the public read."""


def _scores_cotangent(shares: jax.Array, d_shares: jax.Array, *, anchored: bool,
                      valid: jax.Array | None, n: int, wide) -> jax.Array:
    """Pull back `d_shares` through `_shares_from_scores`, zeroing unread (`valid <= 0`) sources."""
    d_shares_w = jnp.asarray(d_shares, wide)
    if anchored:
        scale_k = jnp.asarray(n, wide) if valid is None else jnp.sum((valid > 0).astype(wide))
        denom = jnp.where(scale_k > 0, scale_k, jnp.asarray(1.0, wide))
        d_scores = shares * (d_shares_w - jnp.sum(shares * d_shares_w, axis=-1, keepdims=True) / denom)
    else:
        d_scores = shares * (d_shares_w - jnp.sum(shares * d_shares_w, axis=-1, keepdims=True))
    return d_scores if valid is None else jnp.where(valid > 0, d_scores, 0)


def _stream_pullback(dn_w: jax.Array, stream: jax.Array, sri: jax.Array) -> jax.Array:
    """Pull back `dn_w` through RMS normalization of `stream` given saved inverse RMS `sri`."""
    inv = sri[..., None]
    stream_dot = inv * jnp.mean(dn_w * stream, axis=-1, keepdims=True)
    return inv * dn_w - (stream_dot * (inv ** 2)) * stream


def _normed_stream_pullback(dn: jax.Array, normed: jax.Array, sri: jax.Array) -> jax.Array:
    """Pull back `dn` through RMS normalization using already-normalized rows `normed = stream * sri`
    so the widened FP32 `stream` need not remain live across surrounding adapter GEMMs."""
    wide = jnp.result_type(dn.dtype, normed.dtype, sri.dtype, jnp.float32)
    dn_w, n_w = dn.astype(wide), normed.astype(wide)
    inv = sri.astype(wide)[..., None]
    return inv * (dn_w - n_w * jnp.mean(dn_w * n_w, axis=-1, keepdims=True))


def _adapted_forward(read: "_Read", dtype, *operands) -> tuple[tuple[jax.Array, jax.Array], tuple]:
    """Factored forward pass for `adapter_inputs` (rows 18759, 18792, 18794, 18901): delegates scoring and
    normalization to `_factored_read` (keeping `Partial` sources unformed to avoid extra `[R, D]` temps)
    and saves only compact `[tokens, n]` scalars for `_adapted_pulled`."""
    sources, weights, queries, starts, _bias, known, valid, fixed_scores = operands
    shares, normed, dots, rms_inv, stream_rms_inv = _factored_read(
        sources, weights, read.per, queries, starts=starts[0], known=known, valid=valid, norm_eps=read.eps,
        scaled=read.scaled, anchored=read.anchored, dtype=dtype, fixed_scores=fixed_scores,
        device_rows=read.device_rows)
    assert normed is not None and stream_rms_inv is not None
    return (shares, normed), (operands, shares, dots, rms_inv, stream_rms_inv)


def _zero_like_aval(shape: tuple[int, ...], dtype, aval) -> jax.Array:
    """Zero array of `shape`/`dtype` preserving `aval`'s Explicit sharding and Manual varying axes."""
    placed = explicit_placement(aval)
    if placed is not None and (spec_axes(placed.spec) & set(placed.mesh.explicit_axes)):
        buf = jnp.zeros(shape, dtype, out_sharding=placed)
    else:
        buf = jnp.zeros(shape, dtype)
    return varying_like(buf, aval)


def _scan_tiled_axis(pull: Callable, rowed, init, *, axis: int, rows: int, tile: int, blocks: int,
                     rem: int, whole):
    """Scan over non-leading `axis` writing each tile in place (`dynamic_update_slice_in_dim`) into a
    pre-laid-out buffer so no full-size `moveaxis` transpose copy or tail `concatenate` is allocated. Reuses
    `whole`'s output shapes when already traced (`tile is None`), or seeds from block 0 when `tile` was given
    explicitly so nested `jax.make_jaxpr` never runs on outer JVP tracers."""
    if whole is not None:
        traced, (summed_shapes, per_row_shapes) = whole
        summed_n = len(jax.tree.leaves(summed_shapes))
        per_avals = jax.tree.unflatten(jax.tree.structure(per_row_shapes), traced.out_avals[summed_n:])
        buf_init = jax.tree.map(
            lambda each, aval: _zero_like_aval(
                (*each.shape[:axis], rows, *each.shape[axis + 1:]), each.dtype, aval),
            per_row_shapes, per_avals)
        total_init, start_block = init, 0
    else:
        first_piece = jax.tree.map(lambda leaf: jax.lax.slice_in_dim(leaf, 0, tile, axis=axis), rowed)
        summed_0, per_row_0 = pull(first_piece)
        total_init = summed_0 if init == () else jax.tree.map(jnp.add, init, summed_0)
        buf_init = jax.tree.map(
            lambda first: jax.lax.dynamic_update_slice_in_dim(
                _zero_like_aval((*first.shape[:axis], rows, *first.shape[axis + 1:]),
                                first.dtype, jax.typeof(first)),
                first, 0, axis=axis),
            per_row_0)
        start_block = 1

    def trip_sliced(carry, block):
        total_c, out_buf = carry
        piece = jax.tree.map(
            lambda leaf: jax.lax.dynamic_slice_in_dim(leaf, block * tile, tile, axis=axis), rowed)
        summed_i, per_row = pull(piece)
        out_buf = jax.tree.map(
            lambda buf, tile_out: jax.lax.dynamic_update_slice_in_dim(
                buf, tile_out, block * tile, axis=axis),
            out_buf, per_row)
        return (jax.tree.map(jnp.add, total_c, summed_i), out_buf), None

    if start_block < blocks:
        (total, joined), _ = jax.lax.scan(
            trip_sliced, (total_init, buf_init), jnp.arange(start_block, blocks, dtype=jnp.int32))
    else:
        total, joined = total_init, buf_init
    if not rem:
        return total, joined
    full = blocks * tile
    summed_t, tail_out = pull(jax.tree.map(
        lambda leaf: jax.lax.slice_in_dim(leaf, full, rows, axis=axis), rowed))
    joined = jax.tree.map(
        lambda buf, tile_out: jax.lax.dynamic_update_slice_in_dim(buf, tile_out, full, axis=axis),
        joined, tail_out)
    return jax.tree.map(jnp.add, total, summed_t), joined


def over_row_tiles(pull: Callable, rowed, tile: int | None = None, *, axis: int = 0,
                   group_scale: int = 1, zero: tuple[()] | None = None):
    """`pull(rowed) -> (summed, per_row)` over `rowed`, a tree of arrays sharing a tiled `axis` of rows,
    `tile` rows a trip where given (a grouped read's one group a trip, its rows tiled within it), else as many
    as hold a trip's working set within its operands' own bytes (`tiled_rows`, scaled down by `group_scale`
    when a tile packs multiple sources): one call where they hold every row's (the program the tile was read
    from, run as traced: `pull` traced once), else a scan over the whole tiles and one call over the rows
    left. `summed` added over the trips, from `zero` where given (skipping nested tracing so forward-mode JVP
    traces cleanly) else zeros varying as its sums do (`sharding.varying_like`), and `per_row` (each leaf's
    `axis` the trip's rows) rejoined over every row: no operand padded, no row held past its trip's."""
    rows = jax.tree.leaves(rowed)[0].shape[axis]
    if tile is None:
        whole = jax.make_jaxpr(pull, return_shape=True)(rowed)
        tile = tiled_rows(whole[0], rows, len(jax.tree.leaves(whole[1][0])), group_scale=group_scale)
    else:
        whole = None
    if tile >= rows:
        if whole is None:
            return pull(rowed)
        closed, shapes = whole
        return jax.tree.unflatten(jax.tree.structure(shapes),
                                  eval_jaxpr(closed.jaxpr, closed.consts, *jax.tree.leaves(rowed)))
    blocks, rem = divmod(rows, tile)
    full = blocks * tile
    if zero is not None:
        init = zero
    else:
        traced, (summed, _) = (
            whole if whole is not None else jax.make_jaxpr(pull, return_shape=True)(
                jax.tree.map(lambda leaf: jax.lax.slice_in_dim(leaf, 0, tile, axis=axis), rowed)))
        avals = jax.tree.unflatten(jax.tree.structure(summed),
                                   traced.out_avals[:len(jax.tree.leaves(summed))])
        init = jax.tree.map(lambda each, aval: _zero_like_aval(each.shape, each.dtype, aval), summed, avals)

    if axis != 0 or rem != 0:
        return _scan_tiled_axis(pull, rowed, init, axis=axis, rows=rows, tile=tile, blocks=blocks, rem=rem,
                                whole=whole)

    def trip(total, piece):
        summed_i, per_row = pull(piece)
        return jax.tree.map(jnp.add, total, summed_i), per_row

    head = jax.tree.map(lambda leaf: leaf.reshape(blocks, tile, *leaf.shape[1:]), rowed)
    total, joined = jax.lax.scan(trip, init, head)
    joined = jax.tree.map(lambda leaf: leaf.reshape(full, *leaf.shape[2:]), joined)
    return total, joined


def tiled_rows(traced: jcore.Jaxpr, rows: int, summed: int, *, group_scale: int = 1) -> int:
    """Row count per tile from `fitting_tile`, scaled down by `group_scale` for multi-source groups and
    snapped to an exact divisor of `rows` in `[tile // 2, tile]` when one exists so no tail `concatenate`
    copy or duplicate tail program is emitted."""
    tile = max(1, fitting_tile(traced, rows, summed) // group_scale)
    if tile < rows and rows % tile:
        even = next((cand for cand in range(tile, max(1, tile // 2) - 1, -1) if rows % cand == 0), None)
        if even is not None:
            tile = even
    return tile


def fitting_tile(traced: jcore.Jaxpr, rows: int, summed: int) -> int:
    """The rows a trip of a loop over a read's `rows` rows spans (`over_row_tiles`), from `traced`, one call's
    program over every row, whose outputs after its first `summed` are its rows' own, held whole whatever a
    trip spans (`programs.working_set`'s `kept`): every row where the call's working set beside its
    operands fits within those operands' own bytes, so a read's pullback holds at most twice what the read
    holds already; else as many rows as hold it there, a trip's working set its rows' share. A wave of the
    GPU a trip ran a B300's 65,536-token adapted read's reverse as 16 scan trips of twenty-odd kernels."""
    operands, made = programs.working_set(traced, range(summed, len(traced.outvars)))
    return rows if made <= operands else max(1, rows * operands // made)


def wide_source(source, wide) -> jax.Array:
    """A source whole in `wide`: a `Partial`'s offset formed in its stream's dtype (`partial_offset`), as its
    walks form it."""
    if isinstance(source, Partial):
        return partial_offset(source.state, source.anchor, source.state.dtype, wide)
    return jnp.asarray(source, wide)


def cast_source_bar(source, dv: jax.Array):
    """A source's cotangent `dv` in its dtype: a `Partial`'s, its state's and its anchor's (`-dv`)."""
    if isinstance(source, Partial):
        return Partial(dv.astype(source.state.dtype), (-dv).astype(source.anchor.dtype))
    return dv.astype(source.dtype)


def knot_mix(weights: jax.Array, table: jax.Array) -> jax.Array:
    """Mix `table`'s few leading knot rows (`[knots, *tail]`) by `weights` (`[*lead, knots]`) elementwise
    so XLA fuses the sum into its consumer instead of launching a tiny-K GEMM or flattening Explicit
    leading/trailing shardings (`*lead`, `*tail` preserved verbatim)."""
    lead_pad = (None,) * (weights.ndim - 1)
    tail_pad = (None,) * (table.ndim - 1)
    return functools.reduce(
        jnp.add,
        (weights[(..., knot, *tail_pad)] * table[knot][lead_pad] for knot in range(table.shape[0])),
    )


def score_source_cotangent(
    dv: jax.Array, v_c: jax.Array, q_rows: jax.Array, cd_c: jax.Array, cr_c: jax.Array,
    slot: int, q_acc: jax.Array | None, *, need_q_acc: bool,
) -> tuple[jax.Array, jax.Array | None]:
    """Add per-source scoring contribution `c_dot * q_rows + c_rms * v_c` to `dv` and accumulate
    `q_acc += c_dot * v_c` before updating `dv` so `v_c` and `q_acc` do not stay live beside a separate
    `dv_score` buffer; shared by `_adapted_tile_pullback` and `adapted_read._shift_tile_pullback`."""
    c_dot = cd_c[..., slot:slot + 1]
    if need_q_acc:
        term = c_dot * v_c
        q_acc = term if q_acc is None else q_acc + term
    return dv + c_dot * q_rows + cr_c[..., slot:slot + 1] * v_c, q_acc


def contract_query_cotangents(
    q_acc: jax.Array | None, w_c: jax.Array, queries: jax.Array, *, wide,
    need_q: bool, need_w: bool, grouped: bool = False,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Contract accumulated scoring cotangent `q_acc` (`[tile, width]`) into `(q_bar, w_bar)` for grouped
    (`sum(q_acc, axis=0)`) or per-token (`w_c.T @ q_acc` and `q_acc @ queries.T` at `knot_precision()`) modes;
    shared by `_adapted_tile_pullback` and `adapted_read._shift_tile_pullback`."""
    width = queries.shape[-1]
    if grouped:
        q_bar = (None if not need_q else
                 jnp.zeros((width,), wide) if q_acc is None else jnp.sum(q_acc, axis=0))
        return q_bar, None
    prec = knot_precision()
    q_bar = (None if not need_q else
             jnp.zeros_like(queries) if q_acc is None
             else jnp.matmul(w_c.T, q_acc, precision=prec, preferred_element_type=wide))
    w_bar = (None if not need_w else
             jnp.zeros_like(w_c) if q_acc is None
             else jnp.matmul(q_acc, queries.T, precision=prec, preferred_element_type=wide))
    return q_bar, w_bar


def _adapted_tile_body(
    sources: Sequence, q_rows: jax.Array, starts: jax.Array,
    cd_c: jax.Array, cr_c: jax.Array, dn_c: jax.Array, sri_c: jax.Array, *,
    wide, pre: int = 0,
) -> tuple[tuple, jax.Array | None, jax.Array]:
    """Shared tile pullback body for `_adapted_pulled` over 2D `[tile, D]` or 3D `[groups, tile, D]` tiles."""
    dn_w = jnp.asarray(dn_c, wide)
    stream_c = _weighed([starts[0, pos] for pos in range(len(sources))],
                        (wide_source(src, wide) for src in sources))
    d_stream = _stream_pullback(dn_w, stream_c, sri_c)
    out_sources = []
    st_parts: list[jax.Array] = []
    q_acc: jax.Array | None = None
    for pos, src in enumerate(sources):
        v_c = wide_source(src, wide)
        st_parts.append(jnp.sum(d_stream * v_c))
        dv = starts[0, pos] * d_stream
        if pos >= pre:
            dv, q_acc = score_source_cotangent(
                dv, v_c, q_rows, cd_c, cr_c, pos - pre, q_acc, need_q_acc=True)
        out_sources.append(cast_source_bar(src, dv))
    return tuple(out_sources), q_acc, jnp.stack(st_parts)


def _adapted_pulled(read: "_Read", saved, _ops, cotangent, live) -> tuple:
    """Analytical XLA/tensor-core pullback of `adapter_inputs` (rows 18759, 18794, 18901): tiles per-token,
    1D global, and batch-row modes via `over_row_tiles` (`fitting_tile`) without repeating mixed queries."""
    operands, shares, dots, rms_inv, stream_rms_inv = saved
    sources, weights, queries, starts, bias, known, valid, fixed_scores = operands
    d_shares, d_normed = cotangent
    wide = queries.dtype
    rows_a, knots = weights.shape
    width = read.width
    total_rows = rows_a * read.per
    inv_sqrt_d = jnp.asarray(width ** -0.5, wide) if read.scaled else jnp.asarray(1.0, wide)
    d_scores = _scores_cotangent(shares, d_shares, anchored=read.anchored, valid=valid, n=read.n, wide=wide)
    pre = 0 if fixed_scores is None else fixed_scores.shape[-1]
    d_fixed = None if fixed_scores is None else d_scores[:, :pre].astype(fixed_scores.dtype)
    d_scores_grouped = d_scores.reshape(rows_a, read.per, read.n).sum(axis=1)
    prec = knot_precision()
    known_bar = (None if known is None else jnp.matmul(
        weights.T, d_scores_grouped, precision=prec, preferred_element_type=wide))
    tail_n = read.n - pre
    if tail_n > 0:
        d_tail = d_scores[:, pre:]
        coeff_dot = d_tail * inv_sqrt_d * rms_inv
        coeff_rms = -d_tail * inv_sqrt_d * dots * (rms_inv ** 3) / jnp.asarray(width, wide)
    else:
        coeff_dot = coeff_rms = jnp.zeros((total_rows, 0), wide)
    weighed = any(index in live for index in _leaf_places(operands)[1])
    if read.per == 1 and rows_a > knots:
        def pull_tok(rowed):
            tile_sources, w_c, cd_c, cr_c, dn_c, sri_c = rowed
            out_s, q_acc, st_part = _adapted_tile_body(
                tile_sources, knot_mix(w_c, queries), starts, cd_c, cr_c, dn_c, sri_c, wide=wide, pre=pre)
            q_part, w_part = contract_query_cotangents(
                q_acc, w_c, queries, wide=wide, need_q=True, need_w=weighed, grouped=False)
            assert q_part is not None
            return (q_part, st_part), (out_s, w_part)

        (queries_bar, starts_bar), (source_bars, w_bar_core) = over_row_tiles(
            pull_tok, (tuple(sources), weights, coeff_dot, coeff_rms, d_normed, stream_rms_inv))
    else:
        q_mix = knot_mix(weights, queries)
        if rows_a == 1:
            def pull_1d(rowed):
                tile_sources, cd_c, cr_c, dn_c, sri_c = rowed
                out_s, q_acc, st_part = _adapted_tile_body(
                    tile_sources, q_mix, starts, cd_c, cr_c, dn_c, sri_c, wide=wide, pre=pre)
                d_q_part = (jnp.zeros((1, width), wide) if q_acc is None
                            else jnp.sum(q_acc, axis=0, keepdims=True))
                return (d_q_part, st_part), out_s

            (d_q_mix, starts_bar), source_bars = over_row_tiles(
                pull_1d, (tuple(sources), coeff_dot, coeff_rms, d_normed, stream_rms_inv))
        elif read.per > 1:
            q_batch = q_mix[:, None, :]

            def pull_batch(rowed):
                tile_sources, cd_c, cr_c, dn_c, sri_c = rowed
                out_s, q_acc, st_part = _adapted_tile_body(
                    tile_sources, q_batch, starts, cd_c, cr_c, dn_c, sri_c, wide=wide, pre=pre)
                d_q_part = (jnp.zeros((rows_a, width), wide) if q_acc is None
                            else jnp.sum(q_acc, axis=1))
                return (d_q_part, st_part), out_s

            batched_srcs = tuple(_reshape_source(src, (rows_a, read.per, width)) for src in sources)
            rowed_batch = (
                batched_srcs,
                coeff_dot.reshape(rows_a, read.per, tail_n),
                coeff_rms.reshape(rows_a, read.per, tail_n),
                d_normed.reshape(rows_a, read.per, width),
                stream_rms_inv.reshape(rows_a, read.per),
            )
            (d_q_mix, starts_bar), source_bars_b = over_row_tiles(pull_batch, rowed_batch, axis=1)
            source_bars = tuple(_reshape_source(src, (total_rows, width)) for src in source_bars_b)
        else:
            source_bars, q_acc, starts_bar = _adapted_tile_body(
                sources, q_mix, starts, coeff_dot, coeff_rms, d_normed, stream_rms_inv, wide=wide, pre=pre)
            d_q_mix = jnp.zeros((rows_a, width), wide) if q_acc is None else q_acc
        queries_bar = jnp.matmul(weights.T, d_q_mix, precision=prec, preferred_element_type=wide)
        w_bar_core = (jnp.matmul(d_q_mix, queries.T, precision=prec, preferred_element_type=wide)
                      if weighed else None)
    weights_bar = (
        w_bar_core + (0 if known is None else jnp.matmul(
            d_scores_grouped, known.T, precision=prec, preferred_element_type=wide))
        if w_bar_core is not None else jnp.zeros_like(weights))
    starts_out = starts_bar.reshape(1, read.n)
    found = (
        tuple(source_bars), weights_bar.astype(weights.dtype), queries_bar.astype(queries.dtype),
        starts_out.astype(starts.dtype),
        None if bias is None else jnp.zeros_like(bias),
        None if known_bar is None else known_bar.astype(known.dtype),
        None if valid is None else jnp.zeros_like(valid),
        d_fixed,
    )
    leaves = jax.tree.leaves(found)
    assert len(leaves) == len(jax.tree.leaves(operands))
    return tuple(leaves[index] for index in live)


def _adapted(values, at, fixed_scores, queries, starts, bias, known, valid, *, kind: str, eps: float,
             scaled: bool, dtype) -> tuple[jax.Array, jax.Array]:
    """`adapter_inputs` of a shard's operands via factored tensor-core/XLA scoring (`_adapted_forward`,
    `_adapted_pulled`, rows 18759, 18901), bound to `_adapted_reference` so forward-mode and higher-order
    derivatives stay exact while reverse mode avoids materializing per-source FP32 temporaries."""
    read, operands, lead = _prepared(values, at, queries, starts, bias, known, valid, kind=kind, eps=eps,
                                     scaled=scaled, stream=False, shifted=False)
    wide = operands.queries.dtype
    fixed_flat = (None if fixed_scores is None
                  else fixed_scores.astype(wide).reshape(-1, fixed_scores.shape[-1]))
    meaning = functools.partial(_adapted_reference, read, dtype)
    forward = functools.partial(_adapted_forward, read, dtype)
    pulled = functools.partial(_adapted_pulled, read)

    def value(*ops):
        return forward(*ops)[0]

    call = bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(value, forward=forward, pulled=pulled))
    shares, normed = call(*operands, fixed_flat)
    return shares.reshape(*lead, read.n), normed.reshape(*lead, read.width)


def _adapted_reference(read: "_Read", dtype, sources, weights, queries, starts, bias, known, valid,
                       fixed_scores=None) -> tuple:
    """`adapter_inputs`' factored arithmetic on XLA/tensor cores, float32 to its rounding: shares the one
    factored scoring and normalization computation (`_factored_read`, rows 18792, 18901)."""
    del bias
    shares, normed, *_ = _factored_read(
        sources, weights, read.per, queries, starts=starts[0], known=known, valid=valid, norm_eps=read.eps,
        scaled=read.scaled, anchored=read.anchored, dtype=dtype, fixed_scores=fixed_scores,
        device_rows=read.device_rows)
    assert normed is not None
    return shares, normed


def launches(values) -> bool:
    """Whether a read of `values` is one Rime's launch (`rime.mixed_sources`) may take, each shard's then
    selected (`MIXED_SOURCES`, its planner asked of the shard's launch): a target naming Rime's GPU
    (`rows_dispatch.target_sm`), its sources of one dtype the launch reads (`_launch_dtypes`). Any other
    read is its meaning (`_reference`): a CPU's, a TPU's, a T4's, and a float64 read's at its own width (row
    17743)."""
    return rows_dispatch.target_sm() is not None and _launch_dtypes(_dtypes(values))


def _dtypes(values) -> frozenset[np.dtype]:
    """The dtypes of a read's sources' rowed operands (`_rowed`)."""
    return frozenset(jnp.dtype(leaf.dtype) for leaf in _rowed(values))


def _launch_dtypes(dtypes: frozenset[np.dtype]) -> bool:
    """Whether Rime's launch reads sources of `dtypes`: one dtype it computes (`norm_swiglu.DTYPES`, each
    load widened to float32, each store rounded)."""
    return len(dtypes) == 1 and dtypes <= set(DTYPES)


@dataclasses.dataclass(frozen=True)
class MixedCase:
    """A shard's read as its selector reads it (`MIXED_SOURCES`): its sources' `dtypes` and its launch as
    Rime's planner is asked of it (`launch`, `_launch` at the shard's operands)."""

    dtypes: frozenset[np.dtype]
    launch: rime_common.Launch = dataclasses.field(compare=False, repr=False)


SUPPORTS: tuple[Requirement[MixedCase], ...] = (
    Requirement('dtype', lambda case: _launch_dtypes(case.dtypes),
                lambda case: f"sources of {sorted(map(str, case.dtypes))}: the launch reads sources of one "
                             f"of {sorted(map(str, DTYPES))}", row=INHERENT),
)


MIXED_SOURCES: Op[MixedCase] = Op(
    Choice.MIXED_SOURCES,
    (rows_dispatch.rime_kernel(SUPPORTS, rows_dispatch.launch_declined, "mixed sources"),
     Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if rows_dispatch.target_sm() is not None else 'xla')
"""A read's selector: Rime's launch (`rime.mixed_sources`) on a GPU, else XLA's arithmetic (`_reference`); a
GPU's read of another dtype, or one Rime's planner declines, XLA's with that refusal on its route."""


def shard_rows(sources, axes) -> int:
    """The rows each shard of a read's map holds of its sources' (`rows_per_shard`), read from their types
    alone, no source moved: on a mesh whose automatic axes split them, its first source's rows as the map
    would place them (`row_maps.whole_rows_plan` over `axes`); else as many as a device holds
    (`xla_products.token_rows`). What a launch over them would pad."""
    from dew.mesh import mesh_axes
    from dew.nn.kernels.xla_products import token_rows

    leaf = _leaves(sources[0])[0]
    with typed_mesh(leaf):
        if not split_axes(leaf):
            return token_rows(leaf, 1)
        _, lead, _ = whole_rows_plan(leaf, axes, 1)
        mesh = jax.sharding.get_abstract_mesh()
        return math.prod(extent // math.prod(mesh.shape[name] for name in mesh_axes(entry))
                         for extent, entry in zip(leaf.shape[:-1], lead, strict=True))


def rows_per_shard(read, operands, axes, featured: tuple[bool, ...], rowed: int = 0) -> tuple:
    """`read(*operands)` on each shard's whole rows where an automatic mesh axis splits them (`manual_map`):
    `operands` the sources, their row weights, then `rowed` operands of the sources' rows (a stream a read
    shifts, `attention_residuals._adapted_shift`'s), then the tables. The sources and the rowed operands
    placed as the first's rows (`row_maps.whole_rows`: a split of its features moved onto them, or
    gathered), the row weights as those rows where they hold a row's own and whole along a unit axis, each
    table whole on every shard (its gradient summed over the shards, the map's transpose), a table held as one
    copy a device (`sharding.Replicas`, a loop's read's) each device's own, its gradient left in that copy
    (`replica_operand`, row 19614). Its outputs placed
    back by the role `featured` states each: a row's features (`[..., D]`) as the sources were given, else a
    value a row a source (`[..., n]`, an adapted read's shares) as their rows are, its sources whole; never
    by an extent, which `n == D` would confuse: the one placement every read of a stream's rows takes. Its
    map on the context's mesh, else on the one its sources' type places them on (`sharding.typed_mesh`, row
    17924); its operands whole, no partial sums nor reductions, as every read's ingress takes them
    (`sharding.whole_first`, row 17929)."""
    sources, at = operands[:2]
    leaf = _leaves(sources[0])[0]
    carried = operands[1:2 + rowed]
    with typed_mesh(mesh_anchor(leaf, *carried)):
        if not split_axes(leaf, *carried):
            return read(*whole_tables(operands))
        given = explicit_spec(leaf)
        peers = tuple((op, 0) for op in carried if op is not None)
        placed, lead, _ = whole_rows(leaf, axes, 1, *carried, peers=peers)
        first = Partial(placed, sources[0].anchor) if isinstance(sources[0], Partial) else placed
        place = jax.sharding.PartitionSpec
        weighed = place() if at.ndim == 1 else place(*(
            entry if extent == placed.shape[axis] else None
            for axis, (entry, extent) in enumerate(zip(lead, at.shape[:-1], strict=False))), None)
        rows_of = place(*lead, None)
        tables = [replica_operand(table) for table in operands[2 + rowed:]]
        rowed_ops = operands[2:2 + rowed]

        def own(*held):
            # Each table of copies its device's own copy, every other operand as the map hands it.
            return read(*held[:2 + rowed], *(local(table) for (_, _, local), table
                                             in zip(tables, held[2 + rowed:], strict=True)))

        mapped = manual_map(own, (rows_of, weighed, *(rows_of,) * rowed, *(specs for _, specs, _ in tables)),
                            (rows_of,) * len(featured))((first, *sources[1:]), operands[1], *rowed_ops,
                                                        *(taken for taken, _, _ in tables))
        if given is None:
            return mapped
        valued = jax.sharding.NamedSharding(given.mesh, place(*spec_partitions(given.spec)[:-1], None))
        return tuple(jax.sharding.reshard(each, given if features else valued)
                     for each, features in zip(mapped, featured, strict=True))


def _mixed(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
           stream: bool, shifted: bool) -> tuple:
    """The read of a shard's (or a device's) operands on the kernel its selector gives it (`MIXED_SOURCES`):
    Rime's launch (`_launched`), its planner asked of it at these operands, or its meaning (`_reference`);
    its outputs a tuple, each `[..., D]`."""
    read, operands, lead = _prepared(values, at, queries, starts, bias, known, valid, kind=kind, eps=eps,
                                     scaled=scaled, stream=stream, shifted=shifted)
    case = MixedCase(_dtypes(values), rime_common.launch(functools.partial(_launch, read), *operands))
    run = (_launched(read) if select(MIXED_SOURCES, case).kernel == 'rime'
           else functools.partial(_reference, read))
    out = run(*operands)
    return tuple(each.reshape(*lead, read.width) for each in out)


def _prepared(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
              stream: bool, shifted: bool) -> tuple["_Read", "_Operands", tuple]:
    """A shard's read (`_Read`), its operands each source's rows flattened and every table in the sources'
    float32 or wider dtype (a float64 truth's own), and the sources' leading axes."""
    leaf = _leaves(values[0])[0]
    lead, width, n = leaf.shape[:-1], leaf.shape[-1], len(values)
    def flat(each: jax.Array) -> jax.Array:
        return each.reshape(-1, width)

    sources = tuple(Partial(*map(flat, value)) if isinstance(value, Partial) else flat(value)
                    for value in values)
    wide = jnp.promote_types(leaf.dtype, jnp.float32)
    weights, per = row_weights(at.astype(wide), lead, queries.shape[0])
    partial = values[-1] if isinstance(values[-1], Partial) else None
    dtype = jnp.dtype(partial.state.dtype if partial is not None and shifted else wide)
    read = _Read(kind, n, queries.shape[0], width, per, eps, scaled, stream, shifted, dtype,
                 device_rows=_source_rows(values))
    # Every table in the sources' float32 or wider dtype (a float64 truth's own).
    operands = _Operands(sources, weights, queries.astype(wide), starts.astype(wide).reshape(1, n),
                         None if bias is None else bias.astype(wide),
                         None if known is None else known.astype(wide),
                         None if valid is None else valid.astype(wide))
    return read, operands, lead


def _count(shape: tuple[int, ...]) -> int:
    total = 1
    for extent in shape:
        total *= extent
    return total


def row_weights(at: jax.Array, lead: tuple[int, ...], r: int) -> tuple[jax.Array, int]:
    """`at` as `[R_a, r]` rows, each serving `per` of the sources' rows in turn: its leading axes the
    sources' first ones and units past them (a token's, a batch row's, every row's), else spread to a row's
    own (`r` values a row: never a width's)."""
    if at.ndim == 1:
        return at.reshape(1, r), max(1, _count(lead))
    leading = at.shape[:-1]
    if len(leading) > len(lead):
        raise ValueError(f"row weights {at.shape} have more leading axes than the sources' {lead}")
    padded = (*leading, *(1,) * (len(lead) - len(leading)))
    kept = len(padded)
    while kept and padded[kept - 1] == 1:
        kept -= 1
    if all(have in (1, want) for have, want in zip(padded, lead, strict=True)) and tuple(
            padded[:kept]) == tuple(lead[:kept]):
        return at.reshape(-1, r), _count(lead[kept:])
    return jnp.broadcast_to(at.reshape(*padded, r), (*lead, r)).reshape(-1, r), 1


def _expanded_rows(per: int, values: jax.Array) -> jax.Array:
    """A value a weight row (`[R_a, k]`) expanded to a value a row (`[R, k]`)."""
    return jnp.repeat(values, per, axis=0) if per > 1 else values


def _expanded(read: _Read, values: jax.Array) -> jax.Array:
    """A value a weight row (`[R_a, k]`) as a value a row (`[R, k]`)."""
    return _expanded_rows(read.per, values)


def normalized_stream_tile(stream: jax.Array, inverse: jax.Array, dtype=None) -> jax.Array:
    """Apply inverse RMS `inverse` (`[..., 1]`) to `stream` in its wide dtype, optionally rounding once to
    `dtype`: the one canonical normalization shared by `_factored_tile`, `_normalized_stream`, and
    `adapted_read._shift_adapter_tile` so forward and custom-VJP recomputation round identically even under
    cancelling source terms."""
    normed = stream * inverse
    return normed if dtype is None else normed.astype(dtype)


def _normalized_stream(values: Sequence[jax.Array], starts, eps: float, wide, dtype=None
                       ) -> tuple[jax.Array, jax.Array]:
    """The stream `Σ_s ω_s v_s`, its starts `ω_s` in `wide` and each term promoted as its source's dtype
    and `wide` promote, RMS-normalized (`normalized_stream_tile`) and optionally rounded once to `dtype`,
    beside its inverse RMS `[...]`."""
    stream = _weighed([jnp.asarray(start, wide) for start in starts], values)
    inverse = rms_statistics(stream, eps)[1]
    return normalized_stream_tile(stream, inverse, dtype=dtype), inverse[..., 0]


def _shares_from_scores(scores: jax.Array, *, anchored: bool, valid: jax.Array | None, wide) -> jax.Array:
    """Normalizes per-source scores into mixture softmax or anchored `n softmax` over valid sources."""
    shares = jnp.exp(scores - jax.lax.stop_gradient(jnp.max(scores, axis=-1, keepdims=True)))
    if not anchored:
        return shares / jnp.sum(shares, axis=-1, keepdims=True)
    if valid is None:
        return shares / jnp.mean(shares, axis=-1, keepdims=True)
    # The sources it reads counted as its scores mask them (`valid > 0`): no cotangent of the mask.
    read = jnp.sum((valid > 0).astype(wide))
    return shares / (jnp.sum(shares, axis=-1, keepdims=True) / read)


def _flat_mixer(weights: jax.Array, per: int, wide, device_rows: int) -> Callable[[jax.Array], jax.Array]:
    """Mix a compact `[r, k]` table by flat `[R_a, r]` weights and expand to `[R, k]` via `jnp.repeat`, its
    mixes sized by the rows a device holds of the read's sources (`_source_rows`)."""
    return lambda table: _expanded_rows(
        per, _knots_mixed(weights.astype(wide), table.astype(wide), device_rows))


def _knots_mixed(weights: jax.Array, table: jax.Array, device_rows: int) -> jax.Array:
    """`[R_a, r]` weights' mixes `[R_a, k]` of a `[r, k]` table's rows, for a read of `device_rows` rows a
    device (`_source_rows`): its product at `EXACT_FLOAT32` (matching recomputed `knot_mix` in the XLA
    pullback bit-for-bit and never narrowing under a 16-bit matmul preset), or a decode step's few rows' own
    arithmetic, as `xla_products.small_product` decides."""
    from dew.nn.kernels.xla_products import small_product

    return small_product("...r,rk->...k", weights, table, precision=EXACT_FLOAT32, tokens=device_rows)


def _source_rows(sources) -> int:
    """The rows each device holds of a read's sources `[*lead, width]` as they are placed
    (`xla_products.token_rows` of its first, its leading axes a batch's and a sequence's): what its knots'
    mixes are sized by, read before they are flattened, whose one axis of rows reads as a batch's alone, and
    never its compact row weights', which a scalar time packs to one row of every token's."""
    from dew.nn.kernels.xla_products import token_rows

    return token_rows(_leaves(sources[0])[0], 1)


def _ranked_mixer(at_w: jax.Array, wide, device_rows: int) -> Callable[[jax.Array], jax.Array]:
    """Rank-preserving mix of a compact `[r, k]` table by `[..., r]` weights (Explicit-sharding safe), sized
    by the rows a device holds of the read's sources (`_source_rows`) as the flat mixer's are
    (`_knots_mixed`)."""
    return lambda table: _knots_mixed(at_w, table.astype(wide), device_rows)


def _reshape_source(source, shape: tuple[int, ...]):
    """Reshape a source (or a `Partial`'s `state` and `anchor`) to `shape`."""
    if isinstance(source, Partial):
        return Partial(source.state.reshape(shape), source.anchor.reshape(shape))
    return source.reshape(shape)


def _factored_tile(
    tile_sources: Sequence, q_rows: jax.Array | None, starts, *,
    score_from: int, norm_eps: float, wide, dtype,
) -> tuple:
    """Single-pass tile evaluator for `_factored_read`: reads each source once to score `pos >= score_from`
    against `q_rows` (`dots` and `rms_inv`) before updating `stream_c` (freeing each widened source early
    and skipping concrete zero-weight starts), then normalizes `stream_c` once when `starts is not None`."""
    dots_t: list[jax.Array] = []
    rms_t: list[jax.Array] = []
    stream_c: jax.Array | None = None
    static_starts = isinstance(starts, tuple)
    single_pos: int | None = None
    if static_starts:
        nonzero = [(pos, w) for pos, w in enumerate(starts) if w != 0.0]
        if len(nonzero) == 1 and nonzero[0][1] == 1.0:
            single_pos = nonzero[0][0]
    for pos, src in enumerate(tile_sources):
        v_c = wide_source(src, wide)
        if pos >= score_from:
            assert q_rows is not None
            dots_t.append(jnp.sum(v_c * q_rows, axis=-1))
            rms_t.append(rms_statistics(v_c, norm_eps)[1][..., 0])
        if starts is not None:
            if static_starts:
                w = starts[pos]
                if w == 0.0:
                    continue
                term = v_c if w == 1.0 else jnp.asarray(w, wide) * v_c
            else:
                term = jnp.asarray(starts[pos], wide) * v_c
            stream_c = term if stream_c is None else stream_c + term
    out_dots = jnp.stack(dots_t, axis=-1) if dots_t else None
    out_rms = jnp.stack(rms_t, axis=-1) if rms_t else None
    if starts is None:
        return out_dots, out_rms
    if stream_c is None:
        stream_c = jnp.zeros_like(wide_source(tile_sources[0], wide))
    if single_pos is not None and single_pos >= score_from:
        inv = rms_t[single_pos - score_from][..., None]
    else:
        inv = rms_statistics(stream_c, norm_eps)[1]
    normed = normalized_stream_tile(stream_c, inv, dtype=dtype)
    return out_dots, out_rms, normed, inv[..., 0]


def _factored_read(
    sources: Sequence, weights: jax.Array, per: int, queries: jax.Array, *,
    starts=None, known: jax.Array | None, valid: jax.Array | None, norm_eps: float,
    scaled: bool, anchored: bool, dtype=None, fixed_scores: jax.Array | None = None, device_rows: int,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array | None]:
    """Single-pass tiled scoring and stream-normalization computation shared by `_adapted_forward`,
    `_adapted_reference`, and `_factored_shares` (rows 18759, 18792, 18794): mixes `[R_a, r] @ [r, D]` once
    whenever each weight row serves multiple tokens (`per > 1`) or `R_a <= r`, and fuses per-token
    `knot_mix(w_c, q_wide)` elementwise inside one `over_row_tiles` pass (`_factored_tile`) so each source
    is read once per tile for dots, RMS, and normalized stream with zero per-source scan loops or padded
    tiny-N score GEMMs."""
    first_leaf = sources[0].state if isinstance(sources[0], Partial) else sources[0]
    wide = jnp.result_type(first_leaf.dtype, queries.dtype, jnp.float32)
    rows_a, knots = weights.shape
    total_rows, width = first_leaf.shape
    w_wide, q_wide = weights.astype(wide), queries.astype(wide)
    inv_sqrt_d = jnp.asarray(width ** -0.5, wide) if scaled else jnp.asarray(1.0, wide)
    pre = 0 if fixed_scores is None else fixed_scores.shape[-1]
    need_scores = pre < len(sources)
    active = tuple(sources) if starts is not None else tuple(sources[pre:])
    score_from = pre if starts is not None else 0

    if not need_scores and starts is None:
        dots_out, rms_out, normed, stream_rms_inv = None, None, None, None
    elif per == 1 and rows_a > knots:
        q_rows = knot_mix(w_wide, q_wide) if need_scores else None
        packed = _factored_tile(active, q_rows, starts, score_from=score_from,
                                norm_eps=norm_eps, wide=wide, dtype=dtype)
        dots_out, rms_out, normed, stream_rms_inv = (
            (*packed, None, None) if starts is None else packed)
    else:
        q_mix = _knots_mixed(w_wide, q_wide, device_rows) if need_scores else None
        if rows_a > 1 and per > 1:
            q_batch = None if q_mix is None else q_mix[:, None, :]
            batched = tuple(_reshape_source(src, (rows_a, per, width)) for src in active)
            packed = _factored_tile(batched, q_batch, starts, score_from=score_from,
                                    norm_eps=norm_eps, wide=wide, dtype=dtype)
            dots_b, rms_b, normed_b, sri_b = (*packed, None, None) if starts is None else packed
            dots_out = None if dots_b is None else dots_b.reshape(total_rows, -1)
            rms_out = None if rms_b is None else rms_b.reshape(total_rows, -1)
            normed = None if normed_b is None else normed_b.reshape(total_rows, width)
            stream_rms_inv = None if sri_b is None else sri_b.reshape(total_rows)
        else:
            packed = _factored_tile(active, q_mix, starts, score_from=score_from,
                                    norm_eps=norm_eps, wide=wide, dtype=dtype)
            dots_out, rms_out, normed, stream_rms_inv = (
                (*packed, None, None) if starts is None else packed)

    if need_scores:
        assert dots_out is not None and rms_out is not None
        dots, rms_inv = dots_out, rms_out
        tail_scores = dots * rms_inv * inv_sqrt_d
        scores = (tail_scores if fixed_scores is None
                  else jnp.concatenate([fixed_scores.astype(wide), tail_scores], axis=-1))
    else:
        assert fixed_scores is not None
        scores = fixed_scores.astype(wide)
        dots = jnp.zeros((total_rows, 0), wide)
        rms_inv = jnp.zeros((total_rows, 0), wide)
    if known is not None:
        scores = scores + _expanded_rows(per, _knots_mixed(w_wide, known.astype(wide), device_rows))
    if valid is not None:
        scores = jnp.where(valid > 0, scores, -jnp.inf)
    shares = _shares_from_scores(scores, anchored=anchored, valid=valid, wide=wide)
    return shares, normed, dots, rms_inv, stream_rms_inv


def _factored_shares(values: list[jax.Array], weights: jax.Array, per: int, queries: jax.Array, *,
                     anchored: bool, known: jax.Array | None, valid: jax.Array | None, norm_eps: float,
                     scaled: bool, fixed_scores: jax.Array | None = None, device_rows: int) -> jax.Array:
    """Each source's share `[R, n]` via `_factored_read` (rows 18759, 18792)."""
    return _factored_read(values, weights, per, queries, known=known, valid=valid, norm_eps=norm_eps,
                          scaled=scaled, anchored=anchored, fixed_scores=fixed_scores,
                          device_rows=device_rows)[0]


def _portable_scores(values: list[jax.Array], queries: jax.Array, mix: Callable[[jax.Array], jax.Array], *,
                     known: jax.Array | None, valid: jax.Array | None, norm_eps: float, scaled: bool,
                     fixed_scores: jax.Array | None = None) -> jax.Array:
    """Each source's score `[..., n]` in `values[0]`'s wide dtype using `mix` for queries and known terms,
    masked to `-inf` where `valid` is zero; when `fixed_scores` `[..., F]` is supplied, skips redundant
    per-layer RMS and query-dot reductions on the first `F` invariant sources."""
    wide = values[0].dtype
    pre = 0 if fixed_scores is None else fixed_scores.shape[-1]
    rest = values[pre:]
    if rest:
        query = mix(queries)
        tail = jnp.stack([jnp.sum(v * query, axis=-1) * rms_statistics(v, norm_eps)[1][..., 0]
                          for v in rest], axis=-1)
        if scaled:
            tail = tail * jnp.asarray(queries.shape[-1] ** -0.5, wide)
        scores = tail if fixed_scores is None else jnp.concatenate([fixed_scores.astype(wide), tail], axis=-1)
    else:
        assert fixed_scores is not None
        scores = fixed_scores.astype(wide)
    if known is not None:
        scores = scores + mix(known)
    return scores if valid is None else jnp.where(valid > 0, scores, -jnp.inf)


def _portable_shares(values: list[jax.Array], queries: jax.Array, mix: Callable[[jax.Array], jax.Array], *,
                     anchored: bool, known: jax.Array | None, valid: jax.Array | None, norm_eps: float,
                     scaled: bool, fixed_scores: jax.Array | None = None) -> jax.Array:
    """Each source's share `[..., n]` in `values[0]`'s wide dtype (`_portable_scores` ->
    `_shares_from_scores`), shared by `_adapted_reference`, `_reference`, and `portable_departure`."""
    wide = values[0].dtype
    scores = _portable_scores(values, queries, mix, known=known, valid=valid, norm_eps=norm_eps,
                              scaled=scaled, fixed_scores=fixed_scores)
    return _shares_from_scores(scores, anchored=anchored, valid=valid, wide=wide)


def _portable_departure_from_shares(values: list[jax.Array], starts, shares: jax.Array,
                                    mix: Callable[[jax.Array], jax.Array], *, bias: jax.Array | None
                                    ) -> jax.Array:
    """Departure `[..., D]` from precomputed `shares` `[..., n]` using `mix` for per-source bias tables."""
    wide = values[0].dtype
    departed = jnp.zeros_like(values[0])
    for index, (held_v, start) in enumerate(zip(values, starts, strict=True)):
        share, start_w = shares[..., index, None], jnp.asarray(start, wide)
        if bias is not None:
            share = share * (start_w + mix(bias[:, index]))
        departed = departed + (share - start_w) * held_v
    return departed


def portable_departure(values, starts, at: jax.Array, queries: jax.Array, *, bias: jax.Array | None = None,
                       known: jax.Array | None = None, valid: jax.Array | None = None, norm_eps: float,
                       scaled: bool, stream: bool = False, normalize_stream: bool = False,
                       fixed_scores: jax.Array | None = None, stream_dtype=None
                       ) -> tuple[jax.Array, jax.Array | None]:
    """Toolkit's one portable depth-read implementation over `[*lead, D]` sources (rows 17746 and 17781),
    in at least float32. When `values[0]` carries no Explicit mesh sharding (single device or inside
    `manual_map`), flattens to 2D `[R, D]` with `jnp.repeat` per-weight-row expansion (no token-rowed table
    products and no 3D broadcast temporaries on Blackwell); under Explicit sharding (e.g. `P(None,
    'sequence', None)`), runs rank-preserving through the same shared helpers so Explicit placements stay
    intact."""
    wide = jnp.promote_types(values[0].dtype, jnp.float32)
    at_w = jnp.asarray(at, wide)
    preserve = any(explicit_spec(operand) is not None for operand in (*values, at_w))
    lead, width = values[0].shape[:-1], values[0].shape[-1]
    device_rows = _source_rows(values)
    if preserve:
        held = [v.astype(wide) for v in values]
        mix = _ranked_mixer(at_w, wide, device_rows)
        shares = _portable_shares(held, queries, mix, anchored=bias is not None, known=known, valid=valid,
                                  norm_eps=norm_eps, scaled=scaled, fixed_scores=fixed_scores)
    else:
        held = [v.reshape(-1, width).astype(wide) for v in values]
        weights, per = row_weights(at_w, lead, queries.shape[0])
        mix = _flat_mixer(weights, per, wide, device_rows)
        pre_scores = None if fixed_scores is None else fixed_scores.reshape(-1, fixed_scores.shape[-1])
        shares = _factored_shares(held, weights, per, queries, anchored=bias is not None, known=known,
                                  valid=valid, norm_eps=norm_eps, scaled=scaled, fixed_scores=pre_scores,
                                  device_rows=device_rows)
    departed = _portable_departure_from_shares(held, starts, shares, mix, bias=bias)
    if not preserve:
        departed = departed.reshape(*lead, width)
    if not stream:
        return departed, None
    weighed = (_normalized_stream(held, starts, norm_eps, wide, dtype=stream_dtype)[0] if normalize_stream
               else _weighed([jnp.asarray(start, wide) for start in starts], held))
    return departed, weighed if preserve else weighed.reshape(*lead, width)


def _reference(read: _Read, sources, weights, queries, starts, bias, known, valid):
    """The read on XLA's arithmetic (`_portable_shares` + `_portable_departure_from_shares`, the one portable
    statement of the read, rows 17746 and 17781): a CPU's or a TPU's, a float64 read's, and every test's
    measure."""
    values = [_whole(source) for source in sources]
    mix = _flat_mixer(weights, read.per, values[0].dtype, read.device_rows)
    shares = _portable_shares(values, queries, mix, anchored=read.anchored, known=known, valid=valid,
                              norm_eps=read.eps, scaled=read.scaled)
    out = _portable_departure_from_shares(values, starts[0], shares, mix, bias=bias)
    if read.shifted:
        out = widened(sources[-1].state) + out
    if not read.stream:
        return (out.astype(read.dtype),)
    return out.astype(read.dtype), _weighed(starts[0], values).astype(read.dtype)


# -- the read on Rime's launch (`rime.mixed_sources`): its operands in the launch's layout, its reverse's
# cotangents summed back to the read's own --


def _weighed(weights_row, tiles) -> jax.Array:
    """A row's weights' sum of `tiles`, a tile a weight."""
    pairs = zip(weights_row, tiles, strict=True)
    first_weight, first_tile = next(pairs)
    total = first_weight * first_tile
    for weight, tile in pairs:
        total = total + weight * tile
    return total


def _rime_operands(sources, weights, queries, starts, bias, known, valid) -> tuple:
    """The read's operands as `rime.mixed_sources` takes them: its explicit sources side by side `[R, e * D]`
    (none where its partial source is its one), the knots' weights, query and bias tables in fp32 (the bias
    `[r, n * D]`), the starts `[n]`, the known scores and valid sources, then a partial source's state and
    anchor."""
    partial = sources[-1] if isinstance(sources[-1], Partial) else None
    explicit = sources[:-1] if partial is not None else sources
    flat = (*((jnp.concatenate(explicit, axis=1),) if explicit else ()), weights.astype(jnp.float32),
            queries.astype(jnp.float32), starts[0].astype(jnp.float32))
    tables = (None if bias is None else bias.astype(jnp.float32).reshape(bias.shape[0], -1),
              None if known is None else known.astype(jnp.float32),
              None if valid is None else valid.astype(jnp.float32))
    return (*flat, *(each for each in tables if each is not None),
            *(() if partial is None else (partial.state, partial.anchor)))


def _rime_attrs(read: _Read, sources, known, valid) -> dict:
    """The read's `rime.mixed_sources` attributes (`_rime_operands`' layout)."""
    return {"kind": read.kind, "sources": read.n, "table_rows": read.r, "scaled": read.scaled,
            "last_partial": isinstance(sources[-1], Partial), "emit_stream": read.stream,
            "has_known": known is not None, "has_valid": valid is not None, "shifted": read.shifted,
            "eps": read.eps}


def _launch(read: _Read, sources, weights, queries, starts, bias, known, valid) -> tuple:
    """The read on Rime's launch: its outputs, the departure (or the shifted state) and where `read.stream`
    the stream its starts weigh, each `[R, D]`."""
    from dew._rime.composites import rows as rime_rows

    operands = _rime_operands(sources, weights, queries, starts, bias, known, valid)
    return rime_rows.mixed_sources(*operands, **_rime_attrs(read, sources, known, valid))


def _groups(rows: int) -> int:
    """The programs a reverse's table sums are partial over: one a multiprocessor of the target, at most a
    program a row."""
    return max(1, min(rows, rows_dispatch.target_facts()[0] or 1))


def _rime_reverse(read: _Read, operands: _Operands, cotangent, *, weighed: bool) -> _Operands:
    """Every operand's cotangent from Rime's reverse launch (`rime.mixed_sources`, `backward`): the explicit
    sources' apart and a partial source's state and anchor, the knots' tables' partial sums summed and each
    row's weights', starts' and known scores' summed over the rows each serves; the row weights' where
    `weighed`, else zeros."""
    from dew._rime.composites import rows as rime_rows

    sources, weights, queries, starts, bias, known, valid = operands
    rows = _leaves(sources[0])[0].shape[0]
    cotangents = tuple(_zeroed(each, (rows, read.width)) for each in cotangent)
    found = iter(rime_rows.mixed_sources(
        *_rime_operands(*operands), *(each.astype(read.dtype) for each in cotangents),
        backward=True, want_dweights=weighed, groups=_groups(rows),
        **_rime_attrs(read, sources, known, valid)))
    partial = sources[-1] if isinstance(sources[-1], Partial) else None
    explicit = sources[:-1] if partial is not None else sources
    d_explicit = jnp.split(next(found), len(explicit), axis=1) if explicit else []
    d_queries = jnp.sum(next(found), axis=0).astype(queries.dtype)
    d_starts = jnp.sum(next(found), axis=0, keepdims=True).astype(starts.dtype)
    d_bias = None if bias is None else jnp.sum(next(found), axis=0).reshape(bias.shape).astype(bias.dtype)
    weights_rows = _expanded(read, weights.astype(jnp.float32))
    # Each row's known scores' cotangent, summed into each knot's by the weights that mixed it.
    d_known = (None if known is None else jnp.matmul(
        weights_rows.T, next(found), precision=knot_precision(),
        preferred_element_type=jnp.float32).astype(known.dtype))
    d_partial = () if partial is None else (Partial(next(found), next(found)),)
    d_weights = (jnp.sum(next(found).reshape(weights.shape[0], read.per, read.r), axis=1) if weighed
                 else jnp.zeros_like(weights))
    return _Operands((*(each.astype(source.dtype) for each, source in zip(d_explicit, explicit, strict=True)),
                      *d_partial), d_weights.astype(weights.dtype), d_queries, d_starts, d_bias, d_known,
                     None if valid is None else jnp.zeros_like(valid))


def _launched(read: _Read):
    """The read on Rime's launch (`_launch`) bound to its meaning (`_reference`, XLA's arithmetic of it), so
    its first-order reverse is the launch's (`_rime_reverse`), every cotangent a caller takes among it, and
    every order past it the meaning's."""
    meaning = functools.partial(_reference, read)

    def value(*operands):
        return _launch(read, *operands)

    def forward(*operands):
        return _launch(read, *operands), operands

    def pulled(saved, operands, cotangent, live):
        del operands
        weighed = any(index in live for index in _leaf_places(saved)[1])
        leaves = jax.tree.leaves(_rime_reverse(read, _Operands(*saved), cotangent, weighed=weighed))
        return tuple(leaves[index] for index in live)

    return bind(Statement("test_a_bound_launch_holds_every_order", meaning=meaning),
                Realization(value, launch=True, forward=forward, pulled=pulled))


def _leaf_places(operands) -> list[tuple[int, ...]]:
    """Each operand's places among the operands' leaves (none for an absent one)."""
    places, at = [], 0
    for operand in operands:
        count = len(jax.tree.leaves(operand))
        places.append(tuple(range(at, at + count)))
        at += count
    return places


def _zeroed(cotangent, shape) -> jax.Array:
    """An output's cotangent in its own dtype (the launch reads it so, never a wide copy), zeros where
    none."""
    if cotangent is None:
        return jnp.zeros(shape, jnp.float32)
    return jnp.asarray(cotangent)


