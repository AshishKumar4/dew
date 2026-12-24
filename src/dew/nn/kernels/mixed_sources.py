"""A depth read's departure from the stream its sources sum to, its sources scored and weighed in one pass
over them (`mixed_sources`): each source's row scored by a query against its normalized row, the scores'
shares, and the sources weighed by them, each source read once a pass on a GPU (`rows.column_walk`), where
XLA's own lowering read every source a kernel a term (a LoopRes read's 46 kernels, its traffic ten times the
sources', row 17566).

A read's `kind`:

- `anchored`: the departure `Σ_s ((ω_s + β_s) alpha_s - ω_s) v_s` from the stream that gives each source
  the weight `starts` (`ω`), `alpha = n softmax_s(score_s)` over the sources it reads, `β` its bias, a row a
  source a table row (`attention_residuals.anchored_departure`);
- `mixture`: the softmax mixture replacing that stream, `Σ_s (softmax_s(score_s) - ω_s) v_s`.

`score_s = q · v_s rms(v_s) (/ √D) + q_known · k_s`, `q` the read's query rows weighed by `at`; a source a
read does not read (`valid` zero) is no term of it, its score minus infinity. Every value in float32; the
sources' cotangents in their dtype. A read's last source may be a `Partial` (a stream less the one its
sub-block opened at), formed a tile at a time where its walks read it, and the read may hand on that stream
shifted by the departure (`shifted`), rounded once to its dtype. On a mesh, each shard reads its own whole
rows (`row_maps.whole_rows`), the tables whole on each and their gradients summed over the shards. A walk
whose tiles (its sources', its tables' and its gradients') a thread's registers do not hold at once takes its
sources and its table rows a share at a time (`_tiles`). Wherever its walks do not run (`walks`: a CPU's, a
TPU's, a float64 read's) the read is XLA's arithmetic of it, its meaning (`_reference`)."""

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels import generation
from dew.nn.kernels.norm_swiglu import DTYPES
from dew.nn.kernels.row_maps import whole_rows, whole_rows_plan
from dew.nn.kernels.templates import rows
from dew.nn.precision import rms_statistics
from dew.nn.sharding import (
    Replicas,
    automatic_axes,
    explicit_spec,
    manual_map,
    replica_operand,
    spec_partitions,
    typed_mesh,
    whole_first,
    whole_tables,
)

KINDS = ("anchored", "mixture")
"""The reads a call takes (`mixed_sources`' `kind`)."""


_FLOAT32 = jnp.dtype(jnp.float32)


class Partial(NamedTuple):
    """A read's source formed where its walks read it, `state - anchor` (a stream less the one its sub-block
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
    one precision wherever a walk or epilogue reads it (`_taken`, `_whole`, `adapted_read._packed_shift`)."""
    target = jnp.dtype(jnp.float32) if wide is None else wide
    return (state.astype(target) - anchor.astype(target)).astype(stream_dtype).astype(target)


def _taken(sources, parts_read) -> tuple[list, tuple, jax.Array | None]:
    """A row's tiles of `sources` from a walk's reads (`_rowed`'s order), the reads past them, and a
    `Partial`'s state tile where it is among them (None where not)."""
    values, at, state = [], 0, None
    for source in sources:
        if isinstance(source, Partial):
            state = parts_read[at][0]
            # The difference rounded to the stream's dtype, as a stream's offset is wherever it is formed
            # (a watched read's `stream - opened`): one precision whichever path reads it.
            values.append(partial_offset(state, parts_read[at + 1][0], source.state.dtype))
            at += 2
        else:
            values.append(parts_read[at][0])
            at += 1
    return values, parts_read[at:], state


def _whole(source) -> jax.Array:
    """A source whole, in at least float32: a `Partial`'s difference in its stream's dtype, as its walks form
    it."""
    if isinstance(source, Partial):
        return partial_offset(source.state, source.anchor, source.state.dtype,
                              jnp.promote_types(source.state.dtype, jnp.float32))
    return _wide(source)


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
    interpret: object = None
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
                        interpret=None) -> tuple[jax.Array, ...]:
    """A read's departure from its sources' stream (`KINDS`), float32 `[..., D]`, a tuple of it and, where
    `stream`, beside it the stream `Σ_s ω_s v_s` its starts weigh (the adapters' input), from the same pass.

    `values`: a tuple of `n` sources `[..., D]`. `at`: the read's row weights, `[r]` (every row's) or `[...,
    r]` over the sources' leading axes (a unit axis where a weight row serves every row along it,
    `pass_rules.over_streams`), read where a row is, never spread per row. `queries` `[r, D]`; `starts` `[n]`;
    `bias` `[r, n, D]` (`anchored`); `known` `[r, n]`, each row's identity query against each source's key,
    weighed by `at` into the scores; `valid` `[n]`, one where the read reads a source, none of whose terms it
    takes where zero. `axes`: the sources' logical axes, which place their rows on a mesh where an automatic
    axis splits them (`row_maps.whole_rows`). The last of `values` may be a `Partial`, formed where the
    walks read it; with it, `shifted` hands on its state plus the departure (in place of the departure), and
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
    walked = walks(values, interpret)
    read = functools.partial(_mixed, kind=kind, eps=norm_eps, scaled=scaled, stream=stream, shifted=shifted,
                             interpret=interpret, walked=walked)
    return (rows_per_shard(read, operands, axes, (True,) * (1 + stream)) if walked
            else read(*whole_tables(operands)))


def _table(table):
    """A read's table operand: None, a table held as copies (`sharding.Replicas`) as it is, an array."""
    return table if table is None or isinstance(table, Replicas) else jnp.asarray(table)


mixed_sources = whole_first(whole_mixed_sources)
"""`whole_mixed_sources` of its operands taken whole first (`sharding.whole_first`): the public read."""


def whole_adapter_inputs(values, at, queries, *, starts, bias=None, known=None, valid=None, norm_eps: float,
                         scaled: bool, dtype, axes=None, interpret=None,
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
    mapped = walks(values, interpret) or any(explicit_spec(leaf) is not None for leaf in _rowed(values))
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
    stream_dot = sri[:, None] * jnp.mean(dn_w * stream, axis=-1, keepdims=True)
    return sri[:, None] * dn_w - (stream_dot * (sri[:, None] ** 2)) * stream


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


def _row_bytes(source) -> int:
    """Native per-row byte footprint of one source (both leaves for a `Partial`)."""
    if isinstance(source, Partial):
        return source.state.shape[-1] * (source.state.dtype.itemsize + source.anchor.dtype.itemsize)
    return source.shape[-1] * source.dtype.itemsize


def _tile_rows(tokens: int, row_bytes: int) -> int:
    """Derive a scan row tile so one tile's live working set (`tile * row_bytes`) fits within half an L2
    partition on the active target (or its aggregate shared memory when no L2 size is stated, keeping all
    rows in one tile on host targets without cache facts; row 18794)."""
    if tokens <= 1 or row_bytes <= 0:
        return tokens
    target = generation.gpu_target()
    if target.l2_bytes:
        partitions = max(target.l2_partitions or 1, 1)
        budget = max(target.l2_bytes // (partitions * 2), 1)
    elif target.shared_limit and target.multiprocessors:
        budget = target.shared_limit * target.multiprocessors
    else:
        return tokens
    fit = budget // row_bytes
    if fit >= tokens:
        return tokens
    if fit >= 64:
        return 1 << (fit.bit_length() - 1)
    return max(fit, 1)


def _piece_whole(source, piece, wide) -> jax.Array:
    if isinstance(source, Partial):
        return partial_offset(piece[0], piece[1], source.state.dtype, wide)
    return jnp.asarray(piece, wide)


def _cast_source_bar(source, dv: jax.Array):
    if isinstance(source, Partial):
        return dv.astype(source.state.dtype), (-dv).astype(source.anchor.dtype)
    return dv.astype(source.dtype)


def _source_slice(source, start: int | None, stop: int | None):
    if isinstance(source, Partial):
        return source.state[start:stop], source.anchor[start:stop]
    return source[start:stop]


def _source_blocks(source, blocks: int, tile: int):
    full = blocks * tile
    if isinstance(source, Partial):
        return (source.state[:full].reshape(blocks, tile, source.state.shape[-1]),
                source.anchor[:full].reshape(blocks, tile, source.anchor.shape[-1]))
    return source[:full].reshape(blocks, tile, source.shape[-1])


def _adapted_tile_pullback(
    sources: Sequence, src_pieces: Sequence, w_c: jax.Array, queries: jax.Array, starts: jax.Array,
    cd_c: jax.Array, cr_c: jax.Array, dn_c: jax.Array, sri_c: jax.Array, *,
    per: int, width: int, factored_q: bool, weighed: bool, wide, pre: int = 0,
) -> tuple[tuple, jax.Array, jax.Array | None, jax.Array]:
    """Single shared RMSNorm + factored-query pullback body used across whole-batch, scanned-tile, and
    remainder-tail invocations of `_adapted_pulled` (rows 18759, 18794, 18901)."""
    dn_w = jnp.asarray(dn_c, wide)
    vals = [_piece_whole(src, piece, wide) for src, piece in zip(sources, src_pieces, strict=True)]
    stream_c = _weighed([starts[0, pos] for pos in range(len(sources))], vals)
    d_stream = _stream_pullback(dn_w, stream_c, sri_c)
    out_sources = []
    st_parts: list[jax.Array] = []
    if factored_q:
        q_mix = w_c @ queries
        q_rows = _expanded_rows(per, q_mix)
        d_q_mix = jnp.zeros_like(q_mix)
        for pos, (src, v_c) in enumerate(zip(sources, vals, strict=True)):
            st_parts.append(jnp.sum(d_stream * v_c))
            dv = starts[0, pos] * d_stream
            if pos >= pre:
                t_idx = pos - pre
                c_dot = cd_c[:, t_idx]
                d_q_mix = d_q_mix + jnp.einsum(
                    "bpd,bp->bd", v_c.reshape(w_c.shape[0], per, width),
                    c_dot.reshape(w_c.shape[0], per), preferred_element_type=wide)
                dv = dv + c_dot[:, None] * q_rows + cr_c[:, t_idx:t_idx + 1] * v_c
            out_sources.append(_cast_source_bar(src, dv))
        q_bar = w_c.T @ d_q_mix
        w_bar = d_q_mix @ queries.T if weighed else None
    else:
        q_c = jnp.einsum("tr,rd->td", w_c, queries, preferred_element_type=wide)
        q_bar = jnp.zeros_like(queries)
        w_bar = jnp.zeros_like(w_c) if weighed else None
        for pos, (src, v_c) in enumerate(zip(sources, vals, strict=True)):
            st_parts.append(jnp.sum(d_stream * v_c))
            dv = starts[0, pos] * d_stream
            if pos >= pre:
                t_idx = pos - pre
                c_dot = cd_c[:, t_idx:t_idx + 1]
                q_bar = q_bar + jnp.einsum("tr,td->rd", c_dot * w_c, v_c, preferred_element_type=wide)
                if w_bar is not None:
                    w_bar = w_bar + c_dot * jnp.einsum("td,rd->tr", v_c, queries, preferred_element_type=wide)
                dv = dv + c_dot * q_c + cr_c[:, t_idx:t_idx + 1] * v_c
            out_sources.append(_cast_source_bar(src, dv))
    return tuple(out_sources), q_bar, w_bar, jnp.stack(st_parts)


def _adapted_pulled(read: "_Read", saved, _ops, cotangent, live) -> tuple:
    """Analytical XLA/tensor-core pullback of `adapter_inputs` (rows 18759, 18794, 18901): shares one
    pullback body across single-tile and target-derived multi-tile scans, processing any non-aligned tail
    directly without padding full operands."""
    operands, shares, dots, rms_inv, stream_rms_inv = saved
    sources, weights, queries, starts, bias, known, valid, fixed_scores = operands
    d_shares, d_normed = cotangent
    wide = queries.dtype
    rows_a, knots = weights.shape
    width = read.width
    inv_sqrt_d = jnp.asarray(width ** -0.5, wide) if read.scaled else jnp.asarray(1.0, wide)
    d_scores = _scores_cotangent(shares, d_shares, anchored=read.anchored, valid=valid, n=read.n, wide=wide)
    pre = 0 if fixed_scores is None else fixed_scores.shape[-1]
    d_fixed = None if fixed_scores is None else d_scores[:, :pre].astype(fixed_scores.dtype)
    d_scores_grouped = d_scores.reshape(rows_a, read.per, read.n).sum(axis=1)
    known_bar = None if known is None else weights.T @ d_scores_grouped
    tail_n = read.n - pre
    if tail_n > 0:
        d_tail = d_scores[:, pre:]
        coeff_dot = d_tail * inv_sqrt_d * rms_inv
        coeff_rms = -d_tail * inv_sqrt_d * dots * (rms_inv ** 3) / jnp.asarray(width, wide)
    else:
        coeff_dot = coeff_rms = jnp.zeros((rows_a * read.per, 0), wide)
    weighed = any(index in live for index in _leaf_places(operands)[1])
    factored_q = read.per > 1 or rows_a <= knots
    pull_row_bytes = (5 * width + 2 * knots) * wide.itemsize + 2 * sum(_row_bytes(s) for s in sources)
    tile = rows_a if factored_q else _tile_rows(rows_a, pull_row_bytes)
    if tile >= rows_a:
        raw_bars, queries_bar, w_bar_core, starts_bar = _adapted_tile_pullback(
            sources, tuple(_source_slice(s, None, None) for s in sources), weights, queries, starts,
            coeff_dot, coeff_rms, d_normed, stream_rms_inv, per=read.per, width=width,
            factored_q=factored_q, weighed=weighed, wide=wide, pre=pre)
        source_bars = [
            Partial(out[0], out[1]) if isinstance(src, Partial) else out
            for src, out in zip(sources, raw_bars, strict=True)
        ]
    else:
        blocks, rem = divmod(rows_a, tile)
        full = blocks * tile

        def scan_body(carry, slice_row):
            q_acc, st_acc = carry
            src_pieces, w_c, cd_c, cr_c, dn_c, sri_c = slice_row
            out_s, q_part, w_part, st_part = _adapted_tile_pullback(
                sources, src_pieces, w_c, queries, starts, cd_c, cr_c, dn_c, sri_c,
                per=1, width=width, factored_q=False, weighed=weighed, wide=wide, pre=pre)
            return (q_acc + q_part, st_acc + st_part), (out_s, w_part)

        slices = (
            tuple(_source_blocks(s, blocks, tile) for s in sources),
            weights[:full].reshape(blocks, tile, knots),
            coeff_dot[:full].reshape(blocks, tile, tail_n),
            coeff_rms[:full].reshape(blocks, tile, tail_n),
            d_normed[:full].reshape(blocks, tile, width),
            stream_rms_inv[:full].reshape(blocks, tile),
        )
        (queries_bar, starts_bar), (src_outs, w_outs) = jax.lax.scan(
            scan_body, (jnp.zeros_like(queries), jnp.zeros((read.n,), wide)), slices)
        if rem:
            tail_bars, tail_q, tail_w, tail_st = _adapted_tile_pullback(
                sources, tuple(_source_slice(s, full, None) for s in sources), weights[full:], queries,
                starts, coeff_dot[full:], coeff_rms[full:], d_normed[full:], stream_rms_inv[full:],
                per=1, width=width, factored_q=False, weighed=weighed, wide=wide, pre=pre)
            queries_bar = queries_bar + tail_q
            starts_bar = starts_bar + tail_st
            source_bars = [
                Partial(jnp.concatenate([out[0].reshape(full, width), tail[0]], axis=0),
                        jnp.concatenate([out[1].reshape(full, width), tail[1]], axis=0))
                if isinstance(src, Partial) else jnp.concatenate([out.reshape(full, width), tail], axis=0)
                for src, out, tail in zip(sources, src_outs, tail_bars, strict=True)
            ]
            w_bar_core = (None if w_outs is None or tail_w is None else
                          jnp.concatenate([w_outs.reshape(full, knots), tail_w], axis=0))
        else:
            source_bars = [
                Partial(out[0].reshape(full, width), out[1].reshape(full, width))
                if isinstance(src, Partial) else out.reshape(full, width)
                for src, out in zip(sources, src_outs, strict=True)
            ]
            w_bar_core = None if w_outs is None else w_outs.reshape(full, knots)
    weights_bar = (w_bar_core + (0 if known is None else d_scores_grouped @ known.T)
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
                                     scaled=scaled, stream=False, shifted=False, interpret=None)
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


def table_gradients(sources, weights: jax.Array, coeffs: jax.Array, *, width: int, per_source: bool,
                    name: str, out_bar: jax.Array | None = None, interpret=None) -> jax.Array:
    """Compact `column_walk` accumulation of `[r, D]` (`per_source=False`, query gradient) or `[r, n, D]`
    (`per_source=True`, bias gradient) without materializing `[R, D]` FP32 temporaries (row 17767): sums
    `weights[t // per, k] * coeffs[t, s] * v[t, s] (* out_bar[t])` over all rows in tile registers."""
    n, r = len(sources), weights.shape[1]

    def walk_of(tile: _Tile) -> rows.ColumnWalk:
        size, table = len(tile.sources), len(tile.rows)
        leaves_n = len(_rowed(sources[tile.span]))
        acc = table * size if per_source else table
        return rows.ColumnWalk(
            rowed=(1,) * (leaves_n + (out_bar is not None)), scalars=(table, size), tables=(),
            outputs=(), sums=0, accumulated=(acc,), held=2 + (not per_source))

    tiles = _tiles(n, r, walk_of)
    found: dict[int, list[jax.Array]] = {}
    for tile in tiles:
        def body(parts_read, scalars, _tables, tile=tile):
            values, rest, _ = _taken(sources[tile.span], parts_read)
            w_row, c_row = scalars
            out_cotangent = rest[0][0] if out_bar is not None else None

            def contributions():
                if per_source:
                    terms = [c_row[j] * v * out_cotangent if out_cotangent is not None else c_row[j] * v
                             for j, v in enumerate(values)]
                    for w_i in w_row:
                        for term in terms:
                            yield w_i * term
                else:
                    combined = functools.reduce(jnp.add, [
                        c_row[j] * v * out_cotangent if out_cotangent is not None else c_row[j] * v
                        for j, v in enumerate(values)])
                    for w_i in w_row:
                        yield w_i * combined

            return (), (), contributions()

        leaves = _rowed(sources[tile.span])
        rowed_args = (*leaves, *((out_bar,) if out_bar is not None else ()))
        _, _, partials = rows.column_walk(
            rowed_args, (weights[:, tile.table], coeffs[:, tile.span]), (), body, walk_of(tile),
            width=width, name=name, interpret=interpret)
        part_sum = jnp.sum(partials[0], axis=0)
        if per_source:
            found.setdefault(tile.rows.start, []).append(
                part_sum.reshape(len(tile.rows), len(tile.sources), width))
        else:
            found.setdefault(tile.rows.start, []).append(part_sum)
    if per_source:
        return jnp.concatenate([jnp.concatenate(each, axis=1) for _, each in sorted(found.items())], axis=0)
    return jnp.concatenate([functools.reduce(jnp.add, each) for _, each in sorted(found.items())], axis=0)


def table_weight_gradients(sources, table: jax.Array, coeffs: jax.Array, *, per: int, width: int,
                           per_source: bool, name: str, out_bar: jax.Array | None = None,
                           interpret=None) -> jax.Array:
    """Compact `column_walk` cotangent of row weights `[R_a, r]` (including zero knots, row 17767) without
    materializing `[R, D]` or `[R, n, D]` FP32 tables: reduces `Σ_s Σ_d coeffs[t, s] * v[t, s, d]
    (* out_bar[t, d]) * table[k, (s,) d]` directly over tiled table rows."""
    n, r = len(sources), table.shape[0]

    def walk_of(tile: _Tile) -> rows.ColumnWalk:
        size, count = len(tile.sources), len(tile.rows)
        leaves_n = len(_rowed(sources[tile.span]))
        return rows.ColumnWalk(
            rowed=(1,) * (leaves_n + (out_bar is not None)), scalars=(size,),
            tables=(count * size if per_source else count,), outputs=(), sums=count, accumulated=(),
            held=2, width=width)

    tiles = _tiles(n, r, walk_of)
    by_row: dict[int, list[jax.Array]] = {}
    for tile in tiles:
        count, size = len(tile.rows), len(tile.sources)

        def body(parts_read, scalars, table_tiles, tile=tile, count=count, size=size):
            values, rest, _ = _taken(sources[tile.span], parts_read)
            c_row = scalars[0]
            out_cotangent = rest[0][0] if out_bar is not None else None
            terms = [c_row[j] * v * out_cotangent if out_cotangent is not None else c_row[j] * v
                     for j, v in enumerate(values)]
            def summands():
                if per_source:
                    for i in range(count):
                        yield functools.reduce(jnp.add, [
                            terms[j] * table_tiles[0][i * size + j] for j in range(size)])
                else:
                    combined = functools.reduce(jnp.add, terms)
                    for i in range(count):
                        yield combined * table_tiles[0][i]

            return (), summands(), ()

        tbl_slice = (table[tile.table, tile.span].reshape(count * size, width) if per_source
                     else table[tile.table])
        leaves = _rowed(sources[tile.span])
        rowed_args = (*leaves, *((out_bar,) if out_bar is not None else ()))
        _, sums, _ = rows.column_walk(
            rowed_args, (coeffs[:, tile.span],), (tbl_slice,), body, walk_of(tile),
            width=width, name=name, interpret=interpret)
        assert sums is not None
        by_row.setdefault(tile.rows.start, []).append(jnp.sum(sums, axis=1))
    total = jnp.concatenate([functools.reduce(jnp.add, each) for _, each in sorted(by_row.items())], axis=1)
    return total.reshape(-1, per, r).sum(axis=1) if per > 1 else total


def walks(values, interpret=None) -> bool:
    """Whether a read of `values` takes its walks: on a GPU with a supported row backend
    (`rows.has_gpu_backend`, excluding T4/`sm75`, row 17799) or interpreted (`interpret`), its sources each
    of a dtype the walks compute (`norm_swiglu.DTYPES`: each load widened to float32, each store rounded).
    Any other read is its meaning (`_reference`): a CPU's, a TPU's, a T4's, and a float64 read's at its own
    width (row 17743)."""
    placed = interpret is not None or (generation.backend() == "gpu" and rows.has_gpu_backend())
    return placed and all(jnp.dtype(leaf.dtype) in DTYPES for leaf in _rowed(values))


def shard_rows(sources, axes) -> int:
    """The rows each shard of a read's map holds of its sources' (`rows_per_shard`), read from their types
    alone, no source moved: on a mesh whose automatic axes split them, its first source's rows as the map
    would place them (`row_maps.whole_rows_plan` over `axes`); else as many as a device holds
    (`xla_products.token_rows`). What a launch over them would pad."""
    from dew.mesh import mesh_axes
    from dew.nn.kernels.xla_products import token_rows

    leaf = _leaves(sources[0])[0]
    with typed_mesh(leaf):
        if not automatic_axes():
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
    with typed_mesh(leaf):
        if not automatic_axes():
            return read(*whole_tables(operands))
        given = explicit_spec(leaf)
        placed, lead, _ = whole_rows(leaf, axes, 1)
        first = Partial(placed, sources[0].anchor) if isinstance(sources[0], Partial) else placed
        place = jax.sharding.PartitionSpec
        weighed = place() if at.ndim == 1 else place(*(
            entry if extent == placed.shape[axis] else None
            for axis, (entry, extent) in enumerate(zip(lead, at.shape[:-1], strict=False))), None)
        rows_of = place(*lead, None)
        tables = [replica_operand(table) for table in operands[2 + rowed:]]
        rowed_ops = operands[2:2 + rowed]
        if given is not None and rowed:
            target_sharding = jax.sharding.NamedSharding(given.mesh, rows_of)
            rowed_ops = tuple(
                op if (op is None or (spec := explicit_spec(op)) is None or spec.spec == rows_of)
                else jax.sharding.reshard(op, target_sharding)
                for op in rowed_ops)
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
           stream: bool, shifted: bool, interpret, walked: bool) -> tuple:
    """The read of a shard's (or a device's) operands: its walks (`_bound`) where `walked`, else its meaning
    (`_reference`); its outputs a tuple, each `[..., D]`."""
    read, operands, lead = _prepared(values, at, queries, starts, bias, known, valid, kind=kind, eps=eps,
                                     scaled=scaled, stream=stream, shifted=shifted, interpret=interpret)
    out = _bound(read)(*operands) if walked else _reference(read, *operands)
    return tuple(each.reshape(*lead, read.width) for each in out)


def _prepared(values, at, queries, starts, bias, known, valid, *, kind: str, eps: float, scaled: bool,
              stream: bool, shifted: bool, interpret) -> tuple["_Read", "_Operands", tuple]:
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
    read = _Read(kind, n, queries.shape[0], width, per, eps, scaled, stream, interpret, shifted, dtype,
                 device_rows=_source_rows(values))
    # Every table in the sources' float32 or wider dtype (a float64 truth's own).
    operands = _Operands(sources, weights, queries.astype(wide), starts.astype(wide).reshape(1, n),
                         None if bias is None else bias.astype(wide),
                         None if known is None else known.astype(wide),
                         None if valid is None else valid.astype(wide))
    return read, operands, lead


def _wide(x) -> jax.Array:
    """`x` in at least float32 (a float64 truth's own)."""
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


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


def _normalized_stream(values: list[jax.Array], starts, eps: float, dtype=None) -> jax.Array:
    """The start-weighed stream `Σ_s ω_s v_s` RMS-normalized in `values[0]`'s wide dtype, optionally rounded
    once to `dtype`: shared by `_adapted_reference` and `portable_departure` (row 17781)."""
    wide = values[0].dtype
    stream = _weighed([jnp.asarray(start, wide) for start in starts], values)
    normed = stream * rms_statistics(stream, eps)[1]
    return normed if dtype is None else normed.astype(dtype)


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
    device (`_source_rows`): its product, or a decode step's few rows' own arithmetic, as
    `xla_products.small_product` decides."""
    from dew.nn.kernels.xla_products import small_product

    return small_product("...r,rk->...k", weights, table, tokens=device_rows)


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


def _chunked_source_dot(source, q_wide: jax.Array, w_wide: jax.Array, wide) -> jax.Array:
    """Compute `sum_r (v @ q_wide.T)[t, r] * w_wide[t, r]` in `wide` precision, tiling along `t` by the
    target's derived L2 working-set budget (`_tile_rows`) with direct tail handling and zero full-array
    padding (row 18794)."""
    raw_dtype = source.state.dtype if isinstance(source, Partial) else source.dtype
    tokens = source.state.shape[0] if isinstance(source, Partial) else source.shape[0]
    width = q_wide.shape[-1]
    knots = q_wide.shape[0]

    def dot_slice(piece, w_c: jax.Array) -> jax.Array:
        v_c = _piece_whole(source, piece, wide)
        return jnp.sum(jnp.einsum("td,rd->tr", v_c, q_wide, preferred_element_type=wide) * w_c, axis=-1)

    if raw_dtype == wide and not isinstance(source, Partial):
        return dot_slice(source, w_wide)
    row_bytes = width * wide.itemsize + _row_bytes(source) + 2 * knots * wide.itemsize
    tile = _tile_rows(tokens, row_bytes)
    if tile >= tokens:
        return dot_slice(_source_slice(source, None, None), w_wide)
    blocks, rem = divmod(tokens, tile)
    full = blocks * tile

    def step(_carry, slice_row):
        piece, w_c = slice_row
        return None, dot_slice(piece, w_c)

    _, head = jax.lax.scan(
        step, None, (_source_blocks(source, blocks, tile), w_wide[:full].reshape(blocks, tile, knots)))
    flat = head.reshape(full)
    if not rem:
        return flat
    return jnp.concatenate([flat, dot_slice(_source_slice(source, full, None), w_wide[full:])], axis=0)


def _factored_read(
    sources: Sequence, weights: jax.Array, per: int, queries: jax.Array, *,
    starts=None, known: jax.Array | None, valid: jax.Array | None, norm_eps: float,
    scaled: bool, anchored: bool, dtype=None, fixed_scores: jax.Array | None = None, device_rows: int,
) -> tuple[jax.Array, jax.Array | None, jax.Array, jax.Array, jax.Array | None]:
    """Single factored scoring and stream-normalization computation shared by `_adapted_forward`,
    `_adapted_reference`, and `_factored_shares` (rows 18759, 18792, 18794): mixes `[R_a, r] @ [r, D]` once
    whenever each weight row serves multiple tokens (`per > 1`) or `R_a <= r` (emitting zero token-rowed
    products), and chunks `[R, D] @ [D, r]` for per-token weights (`per == 1`, `R_a > r`) so narrow sources
    never materialize full `[R, D]` FP32 conversions. Distributes `stream_rms_inv` into `starts` for `normed`
    so XLA never materializes a wide `[R, D]` `weighed` temporary across the RMS reduction and cast."""
    first_dtype = sources[0].state.dtype if isinstance(sources[0], Partial) else sources[0].dtype
    wide = jnp.result_type(first_dtype, queries.dtype, jnp.float32)
    rows_a, knots = weights.shape
    width = queries.shape[-1]
    w_wide, q_wide = weights.astype(wide), queries.astype(wide)
    inv_sqrt_d = jnp.asarray(width ** -0.5, wide) if scaled else jnp.asarray(1.0, wide)
    pre = 0 if fixed_scores is None else fixed_scores.shape[-1]
    rest = sources[pre:]
    if rest:
        if per > 1 or rows_a <= knots:
            q_mix = _knots_mixed(w_wide, q_wide, device_rows)
            dots_list = [
                jnp.sum(_whole(s).reshape(rows_a, per, width) * q_mix[:, None, :], axis=-1).reshape(-1)
                for s in rest
            ]
        else:
            dots_list = [_chunked_source_dot(s, q_wide, w_wide, wide) for s in rest]
        rms_list = [rms_statistics(_whole(s), norm_eps)[1][..., 0] for s in rest]
        dots, rms_inv = jnp.stack(dots_list, axis=-1), jnp.stack(rms_list, axis=-1)
        tail_scores = dots * rms_inv * inv_sqrt_d
        scores = (tail_scores if fixed_scores is None
                  else jnp.concatenate([fixed_scores.astype(wide), tail_scores], axis=-1))
    else:
        assert fixed_scores is not None
        scores = fixed_scores.astype(wide)
        dots = jnp.zeros((scores.shape[0], 0), wide)
        rms_inv = jnp.zeros((scores.shape[0], 0), wide)
    if known is not None:
        scores = scores + _expanded_rows(per, _knots_mixed(w_wide, known.astype(wide), device_rows))
    if valid is not None:
        scores = jnp.where(valid > 0, scores, -jnp.inf)
    shares = _shares_from_scores(scores, anchored=anchored, valid=valid, wide=wide)
    if starts is None:
        return shares, None, dots, rms_inv, None
    values = [_whole(s) for s in sources]
    weighed = _weighed([jnp.asarray(start, wide) for start in starts], values)
    stream_rms_inv = rms_statistics(weighed, norm_eps)[1][..., 0]
    normed = _weighed([jnp.asarray(start, wide) * stream_rms_inv[:, None] for start in starts], values)
    return shares, (normed if dtype is None else normed.astype(dtype)), dots, rms_inv, stream_rms_inv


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
    weighed = (_normalized_stream(held, starts, norm_eps, dtype=stream_dtype) if normalize_stream
               else _weighed([jnp.asarray(start, wide) for start in starts], held))
    return departed, weighed if preserve else weighed.reshape(*lead, width)


@dataclasses.dataclass(frozen=True)
class _ScalarReciprocal:
    """Hardware `rcp.approx.ftz.f32` of a range-qualified (`[1, n]`) warpgroup-uniform fp32 scalar."""

    def __call__(self, ctx, value):
        del ctx
        from jax._src.lib.mlir.dialects import llvm
        from jax.experimental.mosaic.gpu import fragmented_array as fa
        from jax.extend.mlir import ir

        [word] = value.registers.flat
        recip = llvm.inline_asm(ir.F32Type.get(), [word], "rcp.approx.ftz.f32 $0, $1;", "=f,f")
        return fa.FragmentedArray.splat(recip, (), is_signed=None)


def _fast_row_math(read: _Read, traced: bool) -> bool:
    """Whether scalar share/pullback math runs inside a default-mode Mosaic GPU `row_walk` (row 17800)."""
    return (not traced and read.interpret is None and generation.backend() == "gpu"
            and generation.numerics().forms == "fast")


def _reciprocal(value: jax.Array, *, fast: bool) -> jax.Array:
    """One shared reciprocal for a strictly normal `[1, n]` scalar: `rcp.approx.ftz.f32` inside default
    Mosaic GPU row walks (`fast`), avoiding `div.full.f32`, else `1.0 / value` (row 17800)."""
    if not fast:
        return 1.0 / value
    from jax.experimental.pallas import mosaic_gpu as plgpu

    scalar = plgpu.Layout.WG_SPLAT(())
    op = plgpu.inline_mgpu(
        arg_types=(scalar,),
        return_type=plgpu.ShapeDtypeStruct((), jnp.dtype(jnp.float32), layout=scalar),
    )(_ScalarReciprocal())
    return op(jnp.asarray(value, jnp.float32))


def _source_shares(read: _Read, dots: list, squares: list, known: list | None, reads: list | None, *,
                   traced: bool) -> tuple[list, list]:
    """Each source's inverse root mean square and share of a read (a value a source: a row's scalars in a
    row walk, every row's `[R]` in XLA's arithmetic), from its query dot and square sum: its score `dot x
    inverse x factor` plus its `known` term, minus infinity where `reads` marks it unread (so it takes no
    share nor any cotangent through one); its share `anchored`'s `n softmax` over those it reads (using one
    shared reciprocal over `[1, n]` and preserving exact unit shares at equal scores, row 17800), a mixture's
    softmax; `traced`, XLA's arithmetic a reverse differentiates, its scores' maximum taking no cotangent."""
    n = len(dots)
    inv_width = 1.0 / read.width
    inverse = [jax.lax.rsqrt(squares[s] * inv_width + read.eps) for s in range(n)]
    scores = [dots[s] * inverse[s] * read.factor + (0.0 if known is None else known[s]) for s in range(n)]
    if reads is not None:
        scores = [jnp.where(reads[s], scores[s], -jnp.inf) for s in range(n)]
    top = functools.reduce(jnp.maximum, scores)
    top = jax.lax.stop_gradient(top) if traced else top
    exponents = [jnp.exp(score - top) for score in scores]
    total = functools.reduce(jnp.add, exponents)
    count = (float(n) if reads is None
             else functools.reduce(jnp.add, [jnp.where(r, 1.0, 0.0) for r in reads]))
    if traced:
        scale = (count / total) if read.anchored else (1.0 / total)
    else:
        inv_total = _reciprocal(total, fast=_fast_row_math(read, traced=False))
        scale = jnp.where(total == count, 1.0, count * inv_total) if read.anchored else inv_total
    return inverse, [e * scale for e in exponents]


def _read_shares(read: _Read, dots, squares, weights, known, valid) -> tuple[jax.Array, jax.Array]:
    """Each row's sources' inverse root means of squares and shares `[R, n]` (`_source_shares`'), from the
    sources' sums `[R, n]`, its known terms its weights' rows' and the sources `valid` marks read."""
    n = read.n
    known_rows = None if known is None else _expanded(read, weights @ known)
    inverse, shares = _source_shares(
        read, [dots[:, s] for s in range(n)], [squares[:, s] for s in range(n)],
        None if known_rows is None else [known_rows[:, s] for s in range(n)],
        None if valid is None else [valid[s] > 0 for s in range(n)], traced=True)
    return jnp.stack(inverse, axis=-1), jnp.stack(shares, axis=-1)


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
        out = _wide(sources[-1].state) + out
    if not read.stream:
        return (out.astype(read.dtype),)
    return out.astype(read.dtype), _weighed(starts[0], values).astype(read.dtype)


# -- the walked read: its forward and reverse, each column walks and a row's arithmetic between them --


def _weighed(weights_row, tiles) -> jax.Array:
    """A row's weights' sum of `tiles`, a tile a weight."""
    total = weights_row[0] * tiles[0]
    for weight, tile in zip(weights_row[1:], tiles[1:], strict=True):
        total = total + weight * tile
    return total


@dataclasses.dataclass(frozen=True)
class _Tile:
    """A walk's share of a read (`_tiles`): its `sources` and its table rows (`rows`), the read's terms
    linear in its tables (its query's and its bias's, and their gradients) a share of the rows each, its
    others the first share's (`first`) alone."""

    sources: range
    rows: range

    @property
    def first(self) -> bool:
        return self.rows.start == 0

    @property
    def span(self) -> slice:
        return slice(self.sources.start, self.sources.stop)

    @property
    def table(self) -> slice:
        return slice(self.rows.start, self.rows.stop)


def _tiles(n: int, r: int, walk_of: Callable[[_Tile], rows.ColumnWalk]) -> list[_Tile]:
    """The read's `n` sources and `r` table rows a share at a time, in order: the most table rows each
    source's walk beside them holds in a thread's registers at its narrowest tile (`rows.column_tiles`), each
    share of them past one reading its sources again, then the most sources a share's every walk holds beside
    them, each read once a share of the rows. Sized by every walk it emits (`walk_of`, a tile's counts), each
    share of the sources and rows at its own place: a later share's operands, and a `Partial`'s two and its
    two cotangents, beside the first's (row 17745: sized by the first share alone, a B300's last source, a
    partial offset, took 240 registers of 239)."""
    budget = rows.column_tiles()

    def emitted(size: int, table: int) -> list[_Tile]:
        return [_Tile(range(first, min(first + size, n)), range(row, min(row + table, r)))
                for row in range(0, r, table) for first in range(0, n, size)]

    def fits(size: int, table: int) -> bool:
        return all(walk_of(tile).live <= budget for tile in emitted(size, table))

    table = next((count for count in range(r, 0, -1) if fits(1, count)), 1)
    size = next((count for count in range(n, 0, -1) if fits(count, table)), 1)
    return emitted(size, table)


def _tables(read: _Read, queries, bias, tile: _Tile, *, query: bool = True) -> tuple:
    """A tile's tables (`_Tile`): its rows of the queries and, where it reads them (`bias`), its sources'
    bias rows, row `i * len(tile.sources) + j` its `i`th table row's of its `j`th source."""
    found = (queries[tile.table],) if query else ()
    if bias is not None:
        found += (bias[tile.table, tile.span].reshape(len(tile.rows) * len(tile.sources), read.width),)
    return found


def _beta(weights_row, bias_tiles, j: int, count: int) -> jax.Array:
    """A row's bias tile of its tile's `j`th source of `count`: its weights' sum of its table rows' tiles."""
    return _weighed(weights_row, [bias_tiles[i * count + j] for i in range(len(weights_row))])


def _summed(tiles: list[_Tile], found: list[jax.Array], counts: Callable[[_Tile], tuple], name: str
            ) -> jax.Array:
    """`[R, n]` of the sums `name` each tile gives (`found`, a tile's `[R, k * len(sources)]` in the order
    `counts(tile)` names them), its sources' each, summed over the tiles of their table rows."""
    by_source: dict[int, list[jax.Array]] = {}
    for tile, sums in zip(tiles, found, strict=True):
        named = counts(tile)
        if name not in named:
            continue
        by_source.setdefault(tile.sources.start, []).append(
            sums.reshape(sums.shape[0], len(named), -1)[:, named.index(name)])
    return jnp.concatenate([functools.reduce(jnp.add, each) for _, each in sorted(by_source.items())], axis=1)


def _sums(read: _Read, sources, rests: Callable[[_Tile], tuple], weights, queries, bias,
          counts: Callable[[_Tile], tuple], terms, name: str) -> tuple[list[_Tile], list[jax.Array]]:
    """Each tile's row sums over its sources (`rows.column_walk`'s, summed along its column tiles),
    `[R, len(counts(tile)) * len(sources)]`: `terms(tile, values, rests, weights_row, query, bias_tiles)`'s
    summands of a row's tiles, made one at a time as the walk sums each (an iterator), its sources'
    `values`, its `rests(tile)` (`[R, D]` operands)' tiles, its query of its table rows and, where it reads
    them (`bias`), its bias rows' tiles; its launches `mixed_<kind>_<name>`."""
    biased = bias is not None

    def walk_of(tile: _Tile) -> rows.ColumnWalk:
        size, table = len(tile.sources), len(tile.rows)
        return rows.ColumnWalk(rowed=(1,) * (len(_rowed(sources[tile.span])) + len(rests(tile))),
                               scalars=(table,),
                               tables=(table, *((table * size,) if biased else ())), outputs=(),
                               sums=len(counts(tile)) * size, accumulated=(), held=1 + biased,
                               width=read.width)

    tiles, found = _tiles(read.n, read.r, walk_of), []
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            values, rest, _ = _taken(sources[tile.span], parts_read)
            query = _weighed(scalars[0], table_tiles[0])
            return (), terms(tile, values, [operand[0] for operand in rest], scalars[0], query,
                             table_tiles[1] if biased else ()), ()

        _, sums, _ = rows.column_walk((*_rowed(sources[tile.span]), *rests(tile)), (weights[:, tile.table],),
                                      _tables(read, queries, bias, tile), body, walk_of(tile),
                                      width=read.width, name=f"mixed_{read.kind}_{name}",
                                      interpret=read.interpret)
        assert sums is not None  # a walk of its sums
        found.append(jnp.sum(sums, axis=1))
    return tiles, found


class _Roles(NamedTuple):
    """A forward tile's place among the read's tiles (`_walked_forward`): whether it adds to the fp32 sum of
    the tiles before it (`prior`), weighs the stream (`streams`, a first table-row tile's) adding to the
    stream's sum before it (`prior_stream`), and rounds the read's sum or the stream's (`last`,
    `last_stream`: the tile holding the last source, and the last table rows where the read reads them)."""

    prior: bool
    streams: bool
    prior_stream: bool
    last: bool
    last_stream: bool

    @classmethod
    def of(cls, read: _Read, tile: _Tile) -> "_Roles":
        streams = read.stream and tile.first
        whole = tile.sources.stop == read.n
        return cls(prior=tile.sources.start > 0 or (read.anchored and not tile.first), streams=streams,
                   prior_stream=streams and tile.sources.start > 0,
                   last=whole and (not read.anchored or tile.rows.stop == read.r),
                   last_stream=streams and whole)

    @classmethod
    def most(cls, read: _Read) -> "_Roles":
        """The most a tile reads beside its sources: a later tile's, both sums chained."""
        return cls(prior=True, streams=read.stream, prior_stream=read.stream, last=False, last_stream=False)


def _row_shares(read: _Read, totals, scalars, known: bool, valid: bool) -> tuple[list, list]:
    """A row walk's row's inverse roots and shares of its sources (`_source_shares`), from its sums (each
    source's square, then each's query dot, `totals`' first `2n`) and its scalars (its starts, then its
    known terms and valid marks where the read takes them)."""
    n = read.n
    _, *given = scalars
    known_row = given.pop(0) if known else None
    valid_row = given.pop(0) if valid else None
    return _source_shares(read, list(totals[n:2 * n]), list(totals[:n]),
                          None if known_row is None else [known_row[s] for s in range(n)],
                          None if valid_row is None else [valid_row[s] > 0 for s in range(n)], traced=False)


def _row_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    """The read in one launch where a warpgroup walks its rows whole (`rows.row_walk`, `None` where none
    does): a row's tiles read once for its sources' squares and query dots, all of them summed together (one
    barrier pair a row), its scores and shares a row's own scalars, and its departure (or, `shifted`, its
    partial's state shifted by it, rounded once) from its tiles read again, from L2 where a row is wider
    than one tile. Where `weights` holds at most `read.r` weight rows (`premix`), queries and bias are
    pre-mixed into `<= read.r` rows; otherwise (packed-document per-token weights, row 17767) the compact
    `[r, width]` / `[r, n * width]` tables are mixed inside each tile by `weights` so no `[tokens, n, width]`
    array is materialized in device memory."""
    n, leaves = read.n, _rowed(sources)
    premix = weights.shape[0] <= read.r
    held = (starts, *((weights @ known,) if known is not None else ()),
            *((valid.reshape(1, n),) if valid is not None else ()))
    rowed_parts = (*(1,) * len(leaves), *((1, *((n,) if read.anchored else ())) if premix else ()))
    walk = rows.ColumnWalk(rowed=rowed_parts, scalars=tuple(each.shape[1] for each in held), tables=(),
                           outputs=((1, read.dtype),), sums=2 * n, accumulated=(),
                           held=2 if premix else 3)
    if read.stream or rows.row_walked(read.width, walk) is None:
        return None
    if premix:
        extra = (weights @ queries,
                 *((jnp.einsum("ar,rnd->and", weights, bias).reshape(-1, n * read.width),)
                   if read.anchored else ()))
        weighted = None
    else:
        extra = ()
        compact = (queries, *((bias.reshape(read.r, n * read.width),) if read.anchored else ()))
        weighted = (weights, compact)

    def summed(parts_read, scalars, tables):
        values, rest, _ = _taken(sources, parts_read)
        query = rest[0][0] if premix else tables.mix(0)
        yield from (v * v for v in values)
        yield from (v * query for v in values)

    def shared(totals, scalars):
        # A row's shares of its sources, once a row (`_row_shares`).
        return _row_shares(read, totals, scalars, known is not None, valid is not None)[1]

    def finished(shares, parts_read, scalars, tables):
        values, rest, state = _taken(sources, parts_read)
        omega = scalars[0]
        if premix:
            out = None
            for s, v in enumerate(values):
                beta = rest[1][s] if read.anchored else None
                coeff = (shares[s] * (omega[s] + beta) - omega[s] if beta is not None
                         else shares[s] - omega[s])
                term = coeff * v
                out = term if out is None else out + term
        else:
            out = None
            for s, v in enumerate(values):
                term = ((shares[s] - 1.0) * omega[s] if read.anchored else shares[s] - omega[s]) * v
                out = term if out is None else out + term
            assert out is not None  # every read holds at least one source
            if read.anchored:
                out = anchored_bias_fold(tables, 1, values, shares, out)
        assert out is not None  # every read holds at least one source
        if read.shifted:
            assert state is not None  # a shifted read's last source is a partial, its state read
            out = out + state
        return ((out,),), ()

    return rows.row_walk((*leaves, *extra), held, summed, finished, walk, width=read.width,
                         name=f"mixed_{read.kind}", interpret=read.interpret, per_row=shared,
                         weighted=weighted).outputs


def anchored_bias_fold(tables, table_index: int, values, shares, out):
    """Accumulate sparse anchored knot bias `Σ_k (w_k * shares_s) * v_s * tables[table_index][k, s]` into
    `out` via `TableMix.fold`, skipping zero knots uniformly across the warpgroup."""
    def bias_step(knot, weight, acc):
        for source, value in enumerate(values):
            acc = acc + (weight * shares[source]) * value * tables.read(table_index, knot, source)
        return acc

    return tables.fold(out, bias_step)


def _walked_forward(read: _Read, sources, weights, queries, starts, bias, known, valid):
    if (made := _row_forward(read, sources, weights, queries, starts, bias, known, valid)) is not None:
        return made

    def counts(tile: _Tile) -> tuple:
        return ("squares", "dots") if tile.first else ("dots",)

    def terms(tile, values, rests, weights_row, query, bias_tiles):
        if tile.first:
            yield from (v * v for v in values)
        yield from (v * query for v in values)

    tiles, found = _sums(read, sources, lambda tile: (), weights, queries, None, counts, terms, "sums")
    squares, dots = (_summed(tiles, found, counts, name) for name in ("squares", "dots"))
    _, shares = _read_shares(read, dots, squares, weights, known, valid)

    def walk_of(tile: _Tile, roles: "_Roles") -> rows.ColumnWalk:
        """A tile's walk: its sources' reads, the fp32 sums of the tiles before it it adds to (`roles`), its
        tables, and its outputs (the read's, the stream's where it weighs it), rounded where it is the
        last."""
        size, table = len(tile.sources), len(tile.rows)
        return rows.ColumnWalk(
            rowed=(1,) * (len(_rowed(sources[tile.span])) + roles.prior + roles.prior_stream),
            scalars=(table, size, size), tables=(table * size,) if read.anchored else (),
            outputs=((1, read.dtype if roles.last else jnp.float32),
                     *(((1, read.dtype if roles.last_stream else jnp.float32),)
                       if roles.streams else ())),
            sums=0, accumulated=(), held=1 if read.anchored else 0)

    # Tiles sized for the most a tile reads (a later one's chained sums), each walked at its own roles.
    tiles = [tile for tile in _tiles(read.n, read.r, lambda tile: walk_of(tile, _Roles.most(read)))
             if tile.first or read.anchored]
    mixed: jax.Array | None = None
    streamed: jax.Array | None = None
    for tile in tiles:
        # Each tile adds its share to the fp32 sum of the tiles before it; the last (which holds the last
        # source, a `Partial` among them) rounds it once, with `shifted` its state added first.
        roles = _Roles.of(read, tile)
        last, streams, prior, prior_stream = roles.last, roles.streams, roles.prior, roles.prior_stream
        chained = (*((mixed,) if prior and mixed is not None else ()),
                   *((streamed,) if prior_stream and streamed is not None else ()))

        def body(parts_read, scalars, table_tiles, tile: _Tile = tile, last: bool = last,
                 streams: bool = streams, prior: bool = prior, prior_stream: bool = prior_stream) -> tuple:
            count = len(tile.sources)
            values, rest, state = _taken(sources[tile.span], parts_read)
            rest = [operand[0] for operand in rest]
            weights_row, shares_row, omega = scalars
            out = rest.pop(0) if prior else 0.0
            stream_before = rest.pop(0) if prior_stream else None
            for j, v in enumerate(values):
                # A tile's share of `(alpha (omega + beta) - omega) v`: its table rows' bias, and the rest
                # its first's.
                share = (shares_row[j] * _beta(weights_row, table_tiles[0], j, count) if read.anchored
                         else 0.0)
                if tile.first:
                    share = share + (shares_row[j] - 1.0) * omega[j] if read.anchored else (
                        shares_row[j] - omega[j])
                out = out + share * v
            if last and read.shifted:
                assert state is not None  # a shifted read's last tile reads its partial's state
                out = out + state
            if not streams:
                return ((out,),), (), ()
            weighed = _weighed(omega, values)
            return ((out,), (weighed if stream_before is None else stream_before + weighed,)), (), ()

        held = (weights[:, tile.table], shares[:, tile.span], starts[:, tile.span])
        walk = walk_of(tile, roles)
        outs, _, _ = rows.column_walk((*_rowed(sources[tile.span]), *chained), held,
                                      _tables(read, queries, bias, tile, query=False), body, walk,
                                      width=read.width, name=f"mixed_{read.kind}", interpret=read.interpret)
        mixed = outs[0]
        streamed = outs[1] if streams else streamed
    assert mixed is not None  # a read walks its first tile at least
    return (mixed, streamed) if read.stream else (mixed,)


def _bound(read: _Read):
    """The read on a GPU: its walks (`_walked_forward`) bound to its meaning (`_reference`, XLA's arithmetic
    of it), so its first-order reverse is the walks' (`_reverse`), every cotangent a caller takes among it,
    and every order past it the meaning's. A caller taking its row weights' cotangent takes the walks'
    reverse where one row walk forms it (every row's weights, a looped model's time reads' hat weights: row
    17742, which had taken the whole reverse from the meaning), else the meaning's: the column reverse's
    shares of the table rows each form their sources' fp32 cotangents whole, which held 54 MB where XLA's
    reverse of the meaning held 7 MB (a B300's three sources and a partial offset of 64 table rows, 2048
    wide, row 17742's review)."""
    meaning = functools.partial(_reference, read)

    def value(*operands):
        return _walked_forward(read, *operands)

    def forward(*operands):
        return _walked_forward(read, *operands), operands

    def pulled(saved, operands, cotangent, live):
        del operands
        weighed = any(index in live for index in _leaf_places(saved)[1])
        found = _reverse(read, saved, cotangent, weighed=weighed)
        if found is None:
            found = jax.vjp(meaning, *saved)[1](cotangent)
        leaves = jax.tree.leaves(found)
        assert len(leaves) == len(jax.tree.leaves(saved))  # a cotangent a leaf, in the operands' order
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
    """An output's cotangent in its own dtype (the walks read it so, never a wide copy), zeros where none."""
    if cotangent is None:
        return jnp.zeros(shape, jnp.float32)
    return jnp.asarray(cotangent)


def _softmax_cotangents(read: _Read, dots: list, inverse: list, shares: list, gained: list,
                        reads: list | None, *, traced: bool = False) -> tuple[list, list, list]:
    """Each source's query-dot, inverse-root, and score cotangents from its share cotangent `gained`: shared
    by `_score_cotangents` and `_adapted_reverse` (rows 17766, 17800)."""
    n = len(dots)
    weighted = functools.reduce(jnp.add, [shares[s] * gained[s] for s in range(n)])
    if not read.anchored:
        mean = weighted
    elif reads is None:
        mean = weighted * (1.0 / n)
    else:
        count = functools.reduce(jnp.add, [jnp.where(r, 1.0, 0.0) for r in reads])
        mean = weighted * _reciprocal(count, fast=_fast_row_math(read, traced))
    score_bar = [shares[s] * (gained[s] - mean) for s in range(n)]
    if reads is not None:
        score_bar = [jnp.where(reads[s], bar, 0.0) for s, bar in enumerate(score_bar)]
    inv_width = 1.0 / read.width
    dot_bar = [bar * read.factor * inverse[s] for s, bar in enumerate(score_bar)]
    rooted = [-bar * read.factor * dots[s] * (inverse[s] ** 3) * inv_width
              for s, bar in enumerate(score_bar)]
    return dot_bar, rooted, score_bar


def _score_cotangents(read: _Read, dots: list, inverse: list, shares: list, omega: list, against: list,
                      biased: list | None, streamed: list | None, reads: list | None, *,
                      traced: bool = False) -> tuple[list, list, list, list]:
    """Each source's dot, root, score and start cotangents (a value a source: a row's scalars in
    `_row_reverse`, every row's `[R]` in `_reverse`), from its query dot, inverse root, share, start,
    cotangent dot (`against`), bias-weighted cotangent dot (`biased`, anchored), stream cotangent dot
    (`streamed`, optional) and valid marks (`reads`, optional). The one statement of the read's score-and-
    start VJP, shared by row and column walks (row 17766)."""
    n = len(dots)
    if read.anchored:
        assert biased is not None  # an anchored read supplies its bias-weighted cotangent dots
        gained = [omega[s] * against[s] + biased[s] for s in range(n)]
        omega_bar = [(shares[s] - 1.0) * against[s] for s in range(n)]
    else:
        gained = list(against)
        omega_bar = [-a for a in against]
    if streamed is not None:
        omega_bar = [bar + s for bar, s in zip(omega_bar, streamed, strict=True)]
    dot_bar, rooted, score_bar = _softmax_cotangents(read, dots, inverse, shares, gained, reads,
                                                     traced=traced)
    return dot_bar, rooted, score_bar, omega_bar


def _tile_cotangents(read: _Read, sources, values, query, betas, out_bar, stream_bar,
                     shares, dot_bar, rooted, omega, *, first: bool) -> tuple[list, jax.Array, list]:
    """A tile's sources' leaf cotangents (splitting a `Partial` into its state's — plus `out_bar` where
    `shifted` and `first` — and negated anchor's), its query cotangent and (anchored) its per-source bias
    cotangents: shared by `_row_reverse` (`first=True`, `stream_bar=None`) and `_reverse_walk`
    (`first=tile.first`) so row and column walks differ only in reduction and storage schedule (row 17766)."""
    made, query_bar, bias_bars = [], None, []
    for j, (source, v) in enumerate(zip(sources, values, strict=True)):
        scale = shares[j] * betas[j] if read.anchored else 0.0
        if first:
            scale = scale + ((shares[j] - 1.0) * omega[j] if read.anchored else shares[j] - omega[j])
        term = dot_bar[j] * query + (scale * out_bar if read.anchored or first else 0.0)
        if read.anchored:
            bias_bars.append(shares[j] * v * out_bar)
        if first:
            if stream_bar is not None:
                term = term + omega[j] * stream_bar
            term = term + rooted[j] * v
        query_bar = dot_bar[j] * v if query_bar is None else query_bar + dot_bar[j] * v
        if isinstance(source, Partial):
            made += [term + out_bar if read.shifted and first else term, -term]
        else:
            made.append(term)
    assert query_bar is not None  # every tile holds at least one source
    return made, query_bar, bias_bars


def _reverse(read: _Read, operands, cotangents, *, weighed: bool) -> tuple | None:
    """Each operand's cotangent from the mixed (and stream) cotangents: none for an absent one, zeros for the
    valid sources (a mask, none in its meaning either); the row weights' its row walk's (`_row_reverse`),
    zeros from its column walks, which a caller taking them (`weighed`) leaves to the meaning (None)."""
    sources, weights, queries, starts, bias, known, valid = operands
    n, shape = read.n, (_leaves(sources[0])[0].shape[0], read.width)
    mixed_bar = _zeroed(cotangents[0], shape)
    stream_bar = _zeroed(cotangents[1], shape) if read.stream else None
    if stream_bar is None and (made := _row_reverse(read, operands, mixed_bar)) is not None:
        return made
    if weighed and weights.shape[0] <= read.r:
        return None

    def counts(tile: _Tile) -> tuple:
        if not tile.first:
            return ("dots", *(("biased",) if read.anchored else ()))
        return ("squares", "dots", "against", *(("biased",) if read.anchored else ()),
                *(("streamed",) if stream_bar is not None else ()))

    def rests(tile: _Tile) -> tuple:
        # The cotangents a tile's sums read: the stream's its first's alone, the mixed one where it sums
        # against it.
        if not tile.first:
            return (mixed_bar,) if read.anchored else ()
        return (mixed_bar, *(() if stream_bar is None else (stream_bar,)))

    def terms(tile, values, rest, weights_row, query, bias_tiles):
        if tile.first:
            yield from (v * v for v in values)
        yield from (v * query for v in values)
        if tile.first:
            yield from (v * rest[0] for v in values)
        if read.anchored:
            yield from (_beta(weights_row, bias_tiles, j, len(values)) * v * rest[0]
                        for j, v in enumerate(values))
        if tile.first and stream_bar is not None:
            yield from (v * rest[1] for v in values)

    tiles, found = _sums(read, sources, rests, weights, queries, bias, counts, terms, "reverse_sums")
    squares, dots, against = (_summed(tiles, found, counts, name) for name in ("squares", "dots", "against"))
    biased = _summed(tiles, found, counts, "biased") if read.anchored else None
    streamed = _summed(tiles, found, counts, "streamed") if stream_bar is not None else None
    inverse, shares = _read_shares(read, dots, squares, weights, known, valid)
    dot_bars, rooteds, score_bars, omega_bars = _score_cotangents(
        read, [dots[:, s] for s in range(n)], [inverse[:, s] for s in range(n)],
        [shares[:, s] for s in range(n)], [starts[0, s] for s in range(n)],
        [against[:, s] for s in range(n)],
        None if biased is None else [biased[:, s] for s in range(n)],
        None if streamed is None else [streamed[:, s] for s in range(n)],
        None if valid is None else [valid[s] > 0 for s in range(n)], traced=True)
    dot_bar = jnp.stack(dot_bars, axis=-1)
    rooted = jnp.stack(rooteds, axis=-1)
    score_bar = jnp.stack(score_bars, axis=-1)
    omega_bar = jnp.stack(omega_bars, axis=-1)
    scores_grouped = score_bar.reshape(-1, read.per, n).sum(axis=1)
    known_bar = None if known is None else weights.T @ scores_grouped
    starts_bar = jnp.sum(omega_bar, axis=0).reshape(1, n)
    source_bars, queries_bar, bias_bar = _reverse_walk(read, sources, weights, queries, starts, bias,
                                                       (mixed_bar, stream_bar), shares, dot_bar, rooted)
    if weighed:
        weights_bar = table_weight_gradients(
            sources, queries, dot_bar, per=read.per, width=read.width, per_source=False,
            name=f"mixed_{read.kind}_wgrad", interpret=read.interpret)
        if read.anchored and bias is not None:
            weights_bar = weights_bar + table_weight_gradients(
                sources, bias, shares, per=read.per, width=read.width, per_source=True,
                name=f"mixed_{read.kind}_bwgrad", out_bar=mixed_bar, interpret=read.interpret)
        if known is not None:
            weights_bar = weights_bar + scores_grouped @ known.T
        weights_bar = weights_bar.astype(weights.dtype)
    else:
        weights_bar = jnp.zeros_like(weights)
    return (source_bars, weights_bar, queries_bar, starts_bar, bias_bar, known_bar,
            None if valid is None else jnp.zeros_like(valid))


def _row_reverse(read: _Read, operands, mixed_bar) -> tuple | None:
    """`_reverse` in one launch where its row weights are every row's (`[1, r]`: a read's pass's) and a
    warpgroup walks its rows whole (`rows.row_walk`; None where not): a row's sums (each source's square,
    query dot, dot with the cotangent and, anchored, with its bias times the cotangent) summed together, its
    shares' and scores' cotangents a row's scalars, and each source's cotangent from its tiles read again; the
    query's and the bias's gradients (a source each) summed over a program's rows in shared memory (no
    atomics), the scores' and the starts' cotangents in its registers, the programs' partials summed after
    and spread over the table rows by their weights; the row weights' cotangent those sums against each
    table row and the scores' against the known terms (row 17742)."""
    sources, weights, queries, starts, bias, known, valid = operands
    if weights.shape[0] != 1:
        return None
    n, leaves, width = read.n, _rowed(sources), read.width
    held = (starts, *((weights @ known,) if known is not None else ()),
            *((valid.reshape(1, n),) if valid is not None else ()))
    kinds = 4 if read.anchored else 3
    walk = rows.ColumnWalk(rowed=(*(1,) * len(leaves), 1, 1, *((n,) if read.anchored else ())),
                           scalars=tuple(each.shape[1] for each in held), tables=(),
                           outputs=tuple((1, leaf.dtype) for leaf in leaves), sums=kinds * n,
                           accumulated=(1, *((n,) if read.anchored else ())), held=3)
    if rows.row_walked(width, walk, kept=2 * n) is None:
        return None
    tables = (weights @ queries, *((jnp.einsum("ar,rnd->and", weights, bias).reshape(1, n * width),)
                                   if read.anchored else ()))

    def taken(parts_read):
        values, rest, state = _taken(sources, parts_read)
        out_bar, query = rest[0][0], rest[1][0]
        return values, out_bar, query, rest[2] if read.anchored else (), state

    def summed(parts_read, scalars, _tables):
        values, out_bar, query, beta, _ = taken(parts_read)
        yield from (v * v for v in values)
        yield from (v * query for v in values)
        yield from (v * out_bar for v in values)
        if read.anchored:
            yield from (beta[s] * v * out_bar for s, v in enumerate(values))

    def terms(totals, scalars):
        """A row's scalars from its sums, once a row: each source's share (`_row_shares`), its dot's and its
        root's cotangents, its score's and its start's (`_score_cotangents`)."""
        dots, against = list(totals[n:2 * n]), list(totals[2 * n:3 * n])
        biased = list(totals[3 * n:]) if read.anchored else None
        inverse, shares = _row_shares(read, totals, scalars, known is not None, valid is not None)
        reads = None if valid is None else [scalars[-1][s] > 0 for s in range(n)]
        dot_bar, rooted, score_bar, omega_bar = _score_cotangents(
            read, dots, inverse, shares, list(scalars[0]), against, biased, None, reads)
        return shares, dot_bar, rooted, score_bar, omega_bar

    def kept(row, scalars):
        _, _, _, score_bar, omega_bar = row
        return (*score_bar, *omega_bar)

    def finished(row, parts_read, scalars, _tables):
        values, out_bar, query, beta, _ = taken(parts_read)
        shares, dot_bar, rooted, _, _ = row
        made, query_bar, bias_bars = _tile_cotangents(
            read, sources, values, query, beta, out_bar, None, shares, dot_bar, rooted, scalars[0],
            first=True)
        return tuple((bar,) for bar in made), (query_bar, *bias_bars)

    walked = rows.row_walk(
        (*leaves, mixed_bar, *tables), held, summed, finished, walk, width=width,
        name=f"mixed_{read.kind}_reverse", interpret=read.interpret, keeping=(2 * n, kept), per_row=terms)
    partials, kept_sums = walked.partials, walked.kept
    assert kept_sums is not None  # a walk keeping its score and start sums
    places = iter(walked.outputs)
    source_bars = tuple(Partial(next(places), next(places)) if isinstance(source, Partial) else next(places)
                        for source in sources)
    # The programs' partials summed, then spread over the table rows by their weights, and each table row's
    # against them the row weights' terms.
    query_sum = jnp.sum(partials[0], axis=0)
    tabled = query_sum @ queries.T
    bias_bar = None
    if read.anchored:
        bias_sum = jnp.sum(partials[1], axis=0)
        bias_bar = jnp.einsum("ar,nd->rnd", weights, bias_sum)
        tabled = tabled + jnp.einsum("nd,rnd->r", bias_sum, bias)[None]
    score_sum, omega_sum = jnp.split(jnp.sum(kept_sums, axis=0), 2)
    # The row weights' cotangent: their table rows' terms, and the known terms against the scores'.
    scores = score_sum[None]
    known_bar = None if known is None else weights.T @ scores
    weights_bar = tabled if known is None else tabled + scores @ known.T
    return (source_bars, weights_bar, weights.T @ query_sum, omega_sum.reshape(1, n), bias_bar, known_bar,
            None if valid is None else jnp.zeros_like(valid))


def _reverse_walk(read: _Read, sources, weights, queries, starts, bias, bars, shares, dot_bar, rooted):
    """Each source's cotangent, in its dtype, and the queries' and bias's, from the mixed and stream
    cotangents (`bars`) and a row's terms of each source: its share (`shares`), its dot's cotangent
    (`dot_bar`) and its square sum's over the root (`rooted`); a tile at a time (`_tiles`), each its sources'
    share of their cotangents (their table rows' and, the first's, the rest) and its table rows' share of
    the queries' and its sources' bias's gradients, summed over the tiles."""
    mixed_bar, stream_bar = bars

    def rests(tile: _Tile) -> tuple:
        return (mixed_bar, *((stream_bar,) if tile.first and stream_bar is not None else ()))

    def walk_of(tile: _Tile, dtypes: tuple = ()) -> rows.ColumnWalk:
        size, table = len(tile.sources), len(tile.rows)
        biased = (table * size,) if read.anchored else ()
        made = len(_rowed(sources[tile.span]))  # a cotangent a rowed source: a partial's state's and anchor's
        return rows.ColumnWalk(rowed=(1,) * (made + len(rests(tile))), scalars=(table, 3 * size, size),
                               tables=(table, *biased),
                               outputs=tuple((1, dtype) for dtype in dtypes or (jnp.float32,) * made),
                               sums=0, accumulated=(table, *biased),
                               # Its query, its queries' cotangent and, anchored, its bias tiles a source.
                               held=2 + (size + 1) * read.anchored)

    tiles = _tiles(read.n, read.r, walk_of)
    # A source of one tile has its cotangent whole from it, in its dtype; of several, their fp32 shares.
    shared = any(not tile.first for tile in tiles)
    found: dict[tuple[int, int], list] = {}
    queries_bar, bias_bars = [], {}
    for tile in tiles:
        def body(parts_read, scalars, table_tiles, tile=tile):
            count = len(tile.sources)
            values, rest, _ = _taken(sources[tile.span], parts_read)
            out_bar = rest[0][0]
            weights_row, per_row, omega = scalars
            query = _weighed(weights_row, table_tiles[0])
            stream_tile = rest[1][0] if tile.first and stream_bar is not None else None
            betas = ([_beta(weights_row, table_tiles[1], j, count) for j in range(count)]
                     if read.anchored else ())
            made, query_bar, bias_contributions = _tile_cotangents(
                read, sources[tile.span], values, query, betas, out_bar, stream_tile,
                per_row[:count], per_row[count:2 * count], per_row[2 * count:3 * count], omega,
                first=tile.first)

            def contributions():
                # Each made as the walk adds it to its accumulator: none held beside the others.
                yield from (weights_row[i] * query_bar for i in range(len(weights_row)))
                if read.anchored:
                    yield from (weights_row[i] * bias_contributions[j] for i in range(len(weights_row))
                                for j in range(count))

            return tuple((bar,) for bar in made), (), contributions()

        row = jnp.concatenate([shares[:, tile.span], dot_bar[:, tile.span], rooted[:, tile.span]], axis=-1)
        held = (weights[:, tile.table], row, starts[:, tile.span])
        leaves = _rowed(sources[tile.span])
        dtypes = tuple(jnp.float32 if shared else leaf.dtype for leaf in leaves)
        made, _, partials = rows.column_walk(
            (*leaves, *rests(tile)), held, _tables(read, queries, bias, tile), body, walk_of(tile, dtypes),
            width=read.width, name=f"mixed_{read.kind}_reverse", interpret=read.interpret)
        places = [(s, part) for s in tile.sources for part in range(len(_leaves(sources[s])))]
        for place, cotangent in zip(places, made, strict=True):
            found.setdefault(place, []).append(cotangent)
        if tile.sources.start == 0:
            queries_bar.append((tile.rows, []))
        queries_bar[-1][1].append(jnp.sum(partials[0], axis=0))
        if read.anchored:
            summed = jnp.sum(partials[1], axis=0).reshape(len(tile.rows), len(tile.sources), read.width)
            bias_bars.setdefault(tile.rows.start, []).append(summed)
    # Each source's cotangent its tiles' sum, rounded once to its dtype; each table row's gradient its own.
    def total_of(s: int, part: int) -> jax.Array:
        return functools.reduce(jnp.add, found[s, part]).astype(_leaves(sources[s])[part].dtype)

    source_bars = tuple(Partial(total_of(s, 0), total_of(s, 1)) if isinstance(sources[s], Partial)
                        else total_of(s, 0) for s in range(read.n))
    queries_grad = jnp.concatenate([functools.reduce(jnp.add, each) for _, each in queries_bar], axis=0)
    bias_bar = (jnp.concatenate([jnp.concatenate(each, axis=1) for _, each in sorted(bias_bars.items())],
                                axis=0) if read.anchored else None)
    return source_bars, queries_grad, bias_bar
