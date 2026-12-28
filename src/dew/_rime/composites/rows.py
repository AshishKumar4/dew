"""Rows, pointwise, quantization, routing, scan, and generic reduction `rime.*` composites."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal, overload

import jax
import jax.numpy as jnp
import rime as _rime
from jax import lax
from jax.typing import DTypeLike

from .common import (
    SCHEMA,
    AttrInput,
    CompositeOut,
    _dtype_from_tag,
    _dtype_tag,
    _emit,
    _emit_working,
    _f32_order_keys,
    _gelu_tanh_f32,
    _logistic_f32,
    _silu_f32,
    _take_optional,
    bounded_products_work,
    planning_target,
    products_work,
)


@functools.lru_cache(maxsize=512)
def _planned_norm_bwd_groups(sm: str, sm_count: int, smem_limit: int, rows: int, cols: int,
                             io_tag: str, weight_period: int, gated: bool) -> int:
    plan = _rime.codegen_plan_row_launch(
        sm, io_tag, width_hint=cols, staged_rows_count=1, gated=gated,
        rows=rows, weight_period=weight_period,
        sm_count=sm_count, smem_per_block_optin=smem_limit,
    )
    if not plan.get("admitted", True):
        return weight_period
    persistent_ctas = plan["persistent_ctas"]
    assert isinstance(persistent_ctas, int) and persistent_ctas > 0, plan
    return persistent_ctas


def _norm_bwd_groups(rows: int, cols: int, io_dtype: jnp.dtype, *,
                     weight_period: int = 1, gated: bool = False) -> int:
    """Derive partial-reduction CTA count (`dw.shape[0]`) from Rime's target launch plan."""
    period = max(1, int(weight_period))
    if rows <= 0 or cols <= 0:
        return period
    from dew._rime.rows_dispatch import io_dtype_tag, target_facts, target_sm

    sm = planning_target() or target_sm()
    if sm is None:
        return period
    io_tag = io_dtype_tag(io_dtype)
    if io_tag is None:
        return period
    sm_count, smem_limit = target_facts(sm)
    return _planned_norm_bwd_groups(sm, sm_count, smem_limit, int(rows), int(cols), io_tag, period,
                                    bool(gated))


def _strided_partial_sum(values: jax.Array, groups: int, weight_period: int = 1) -> jax.Array:
    """Accumulate `[R, C]` per-row terms into `[groups, C]` using the kernel's CTA stride."""
    del weight_period
    rows, cols = values.shape
    if groups == 1:
        return jnp.sum(values, axis=0, keepdims=True)
    if rows == groups:
        return values
    if rows < groups:
        return jnp.pad(values, ((0, groups - rows), (0, 0)))
    pad = (-rows) % groups
    padded = jnp.pad(values, ((0, pad), (0, 0))) if pad else values
    return jnp.sum(padded.reshape(padded.shape[0] // groups, groups, cols), axis=0)


def _norm_bias_f32(b: jax.Array, rows: int, weight_period: int) -> jax.Array:
    bf = b.astype(jnp.float32)
    if weight_period > 1:
        period_row = jnp.arange(rows, dtype=jnp.int32) % weight_period
        return bf[period_row]
    return bf[None, :]


def _apply_gate_f32(g: jax.Array, activation: str) -> jax.Array:
    return _logistic_f32(g) if activation == "sigmoid" else _silu_f32(g)


def _gate_act_and_slope_f32(g: jax.Array, activation: str) -> tuple[jax.Array, jax.Array]:
    sig = _logistic_f32(g)
    if activation == "sigmoid":
        return sig, sig * (jnp.float32(1.0) - sig)
    return g * sig, sig * (jnp.float32(1.0) + g * (jnp.float32(1.0) - sig))


# 1. Rows & Pointwise (13 composites)
# ---------------------------------------------------------------------------

def _norm_weight_f32(w: jax.Array, rows: int, weight_period: int, weight_offset: bool) -> jax.Array:
    """The weight a row multiplies by, in fp32: its offset added and rounded to its own dtype, as the launch
    reads it; a periodic weight's row a row's residue."""
    wf = w.astype(jnp.float32)
    if weight_offset:
        wf = (wf + jnp.float32(1.0)).astype(w.dtype).astype(jnp.float32)
    if weight_period > 1:
        period_row = jnp.arange(rows, dtype=jnp.int32) % weight_period
        return wf[period_row]
    return wf[None, :]


def _through(program: str | None, rows: jax.Array) -> jax.Array:
    """`rows` (fp32 `[R, C]`) through a one-lane element program (`dew._rime.hooks.apply`), as a row
    launch applies it; `rows` themselves where there is none."""
    if program is None:
        return rows
    from dew._rime import hooks

    (made,) = hooks.apply(program, [rows], [], rows=jnp.arange(rows.shape[0], dtype=jnp.int32)[:, None],
                          cols=jnp.arange(rows.shape[1], dtype=jnp.int32)[None, :])
    return made


def _rounded(value: jax.Array, dtype: jnp.dtype) -> jax.Array:
    return value.astype(dtype).astype(jnp.float32)


def _row_norm_fwd_decomp(*operands: jax.Array, kind: str, residual: str, gate_form: str,
                         gate_activation: str, epilogue: str, has_weight: bool, has_bias: bool,
                         weight_offset: bool, after_cast: bool, inverse_rounded: bool,
                         weight_first: bool, weight_period: int, inject_group_size: int,
                         accurate: bool, uses_pdl: bool, eps: float, has_total: bool = False,
                         hook: str | None = None,
                         _out_dtype: jnp.dtype | None = None) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    x = operands[0]
    has_stream, has_inject, has_gate = residual != "none", residual == "injected", gate_form != "none"
    (w, b, branch, inject, gate, total), _ = _take_optional(
        operands, 1, has_weight, has_bias, has_stream, has_inject, has_gate, has_total)

    io_dtype = x.dtype
    out_dtype = io_dtype if _out_dtype is None else _out_dtype
    rows, cols = x.shape
    xf = x.astype(jnp.float32)
    stream_out: jax.Array | None = None
    if has_stream and branch is not None:
        if has_inject and inject is not None:
            br = (branch[jnp.arange(rows, dtype=jnp.int32) // inject_group_size]
                  if inject_group_size > 1 else branch)
            xf = xf + _rounded(br.astype(jnp.float32) * inject.astype(jnp.float32)[:, None], io_dtype)
        else:
            xf = xf + branch.astype(jnp.float32)
        stream_out = xf.astype(io_dtype)
        xf = stream_out.astype(jnp.float32)

    gate_first = gate_form in ("gate_first", "gate_first_rounded")
    gate_rounded = gate_form in ("gate_after_rounded", "gate_first_rounded")
    if has_gate and gate is not None and gate_first:
        xf = xf * _apply_gate_f32(gate.astype(jnp.float32), gate_activation)

    if kind == "layernorm":
        mean = jnp.mean(xf, axis=-1)
        centered = xf - mean[:, None]
        msq = jnp.mean(centered * centered, axis=-1) + jnp.float32(eps)
        normed = centered
    else:
        mean = None
        # A supplied total is each row's sum of squares (a projection's epilogue's), its first pass skipped.
        squares = jnp.sum(xf * xf, axis=-1) if total is None else total.reshape(rows).astype(jnp.float32)
        msq = squares * jnp.float32(1.0 / cols) + jnp.float32(eps)
        normed = xf
    inv = lax.rsqrt(msq)
    mult = _rounded(inv, out_dtype) if inverse_rounded else inv
    wf = _norm_weight_f32(w, rows, weight_period, weight_offset) if w is not None else None
    if wf is not None and gate_rounded:
        wf = _rounded(wf, out_dtype)
    bf = _norm_bias_f32(b, rows, weight_period) if b is not None else None

    if weight_first and wf is not None and not after_cast and not gate_rounded:
        out_f32 = normed * (mult[:, None] * wf)
    else:
        out_f32 = normed * mult[:, None]
        if wf is not None and (after_cast or gate_rounded):
            out_f32 = _rounded(out_f32, out_dtype)
        if wf is not None:
            out_f32 = out_f32 * wf
    if bf is not None:
        out_f32 = out_f32 + bf

    if has_gate and gate is not None and not gate_first:
        ga = _apply_gate_f32(gate.astype(jnp.float32), gate_activation)
        out_f32 = (_rounded(out_f32, out_dtype) if gate_rounded else out_f32) * ga
    out_f32 = _through(hook, out_f32)

    rets: list[jax.Array] = []
    if epilogue in ("fp8_e4m3", "row_quantize_fp8_e4m3"):
        peak = jnp.max(jnp.abs(out_f32), axis=-1)
        scale = jnp.maximum(peak / jnp.float32(448.0), jnp.float32(1e-12))
        y = jnp.clip(
            out_f32 / scale[:, None], jnp.float32(-448.0), jnp.float32(448.0),
        ).astype(jnp.float8_e4m3fn)
        rets.append(y)
    else:
        rets.append(out_f32.astype(out_dtype))
        scale = None

    if stream_out is not None:
        rets.append(stream_out)
    if mean is not None:
        rets.extend([mean, msq])
    else:
        rets.append(msq)
    if scale is not None:
        rets.append(scale)
    return tuple(rets)


@functools.cache
def _row_norm_fwd_of(out_dtype: jnp.dtype | None) -> Callable[..., tuple[jax.Array, ...]]:
    """`_row_norm_fwd_decomp` of one output dtype: one function a dtype (`_stream_mix_of`'s reason)."""
    return functools.partial(_row_norm_fwd_decomp, _out_dtype=out_dtype)


def row_norm_fwd(x: jax.Array, *, kind: str = "rmsnorm", weight: jax.Array | None = None,
                 bias: jax.Array | None = None, branch: jax.Array | None = None,
                 inject: jax.Array | None = None, gate: jax.Array | None = None,
                 total: jax.Array | None = None, residual: str = "none", gate_form: str = "none",
                 gate_activation: str = "silu", epilogue: str = "plain", weight_offset: bool = False,
                 after_cast: bool = False, inverse_rounded: bool = False, weight_first: bool = False,
                 weight_period: int = 1, inject_group_size: int = 1, has_total: bool = False,
                 hook: str | None = None, out_dtype: DTypeLike | None = None, eps: float = 1e-6,
                 accurate: bool | None = None, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.row_norm_fwd` over 2D `[R, C]` rows: its output in `out_dtype` (the rows' where None),
    each row's sum of squares read from `total` (`f32[R]`, with `has_total`), the normed rows through the
    element program `hook` (an activation's, before the one cast) where given."""
    ops = [a for a in (x, weight, bias, branch, inject, gate, total) if a is not None]
    decomp = _row_norm_fwd_of(None if out_dtype is None else jnp.dtype(out_dtype))
    return _emit(
        "rime.row_norm_fwd", decomp, *ops,
        kind=kind, residual=residual, gate_form=gate_form, gate_activation=gate_activation,
        epilogue=epilogue, has_weight=weight is not None, has_bias=bias is not None,
        weight_offset=weight_offset, after_cast=after_cast, inverse_rounded=inverse_rounded,
        weight_first=weight_first, weight_period=weight_period, inject_group_size=inject_group_size,
        has_total=has_total, hook=hook, eps=float(eps), accurate=accurate, uses_pdl=uses_pdl)


def _norm_bwd_dx(u: jax.Array, centered: jax.Array, inv: jax.Array, msq: jax.Array, mult: jax.Array,
                 cols: int, out_dtype: jnp.dtype, *, is_ln: bool, inverse_rounded: bool) -> jax.Array:
    """Pull back scaled output cotangent `u` through RMSNorm or LayerNorm statistics."""
    inv_cols = jnp.float32(1.0 / cols)
    inv_cube = (inv / msq)[:, None]
    if is_ln:
        sum_u = jnp.sum(u, axis=-1, keepdims=True)
        dot_u_c = jnp.sum(u * centered, axis=-1, keepdims=True)
        return (u - sum_u * inv_cols) * mult[:, None] - centered * (dot_u_c * inv_cols * inv_cube)
    if inverse_rounded:
        # Match XLA's VJP of `x * rsqrt(msq).astype(out_dtype)` and Rime's `inverse_rounded` PTX:
        # round `u * x`, its row sum, and both dx terms in `out_dtype`, keeping unrounded `inv / msq`.
        dot_u_c = _rounded(jnp.sum(_rounded(u * centered, out_dtype), axis=-1, keepdims=True), out_dtype)
        corr = dot_u_c * (jnp.float32(-0.5) * inv_cube) * inv_cols
        return (_rounded(u * mult[:, None], out_dtype)
                + _rounded((jnp.float32(2.0) * centered) * corr, out_dtype))
    dot_u_c = jnp.sum(u * centered, axis=-1, keepdims=True)
    return u * mult[:, None] - centered * (dot_u_c * inv_cols * inv_cube)


def _row_norm_bwd_decomp(*operands: jax.Array, kind: str, residual: str, gate_form: str,
                         gate_activation: str, has_weight: bool, has_bias: bool,
                         weight_offset: bool, after_cast: bool, inverse_rounded: bool,
                         weight_first: bool, weight_period: int, inject_group_size: int,
                         has_stream_cotangent: bool, accurate: bool, uses_pdl: bool,
                         eps: float, epilogue_hook: str | None = None,
                         _wide: bool = False, _groups: int | None = None) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl, eps
    x, dy, stat0 = operands[:3]
    is_ln, has_gate, has_inject = kind == "layernorm", gate_form != "none", residual == "injected"
    (stat1, w, b, gate, ds, branch), _ = _take_optional(
        operands, 3, is_ln, has_weight, has_bias and epilogue_hook is not None, has_gate,
        has_stream_cotangent, has_inject)

    io_dtype, out_dtype = x.dtype, dy.dtype
    rows, cols = x.shape
    xf = x.astype(jnp.float32)
    dyf = dy.astype(jnp.float32)
    msq = stat1 if stat1 is not None else stat0
    mean = stat0 if is_ln else jnp.zeros((rows,), dtype=jnp.float32)
    inv = lax.rsqrt(msq)
    mult = _rounded(inv, out_dtype) if inverse_rounded else inv
    gate_first = gate_form in ("gate_first", "gate_first_rounded")
    gate_rounded = gate_form in ("gate_after_rounded", "gate_first_rounded")
    wf = (_norm_weight_f32(w, rows, weight_period, weight_offset)
          if w is not None else jnp.ones((1, cols), dtype=jnp.float32))
    if w is not None and gate_rounded:
        wf = _rounded(wf, out_dtype)
    dgate_out: jax.Array | None = None

    if has_gate and gate is not None and gate_first:
        ga, gs = _gate_act_and_slope_f32(gate.astype(jnp.float32), gate_activation)
        eff = xf * ga
    else:
        ga = gs = None
        eff = xf

    centered = eff - mean[:, None] if is_ln else eff
    normed = centered * mult[:, None]
    normed_w = _rounded(normed, out_dtype) if (after_cast or gate_rounded) else normed
    # A gate after the norm: its activation and slope at the gate, and its dtype.
    after = (None if not has_gate or gate is None or gate_first
             else (*_gate_act_and_slope_f32(gate.astype(jnp.float32), gate_activation), gate.dtype))
    if epilogue_hook is not None:
        # The activation's slope at the rows it read (`y_pre`, as the forward formed them before it),
        # times the output's cotangent.
        if weight_first and w is not None and not after_cast and not gate_rounded:
            y_pre = centered * (mult[:, None] * wf)
        else:
            y_pre = normed_w * wf if w is not None else normed
        if b is not None:
            y_pre = y_pre + _norm_bias_f32(b, rows, weight_period)
        if after is not None:
            y_pre = (_rounded(y_pre, out_dtype) if gate_rounded else y_pre) * after[0]
        dyf = dyf * _through(epilogue_hook, y_pre)

    if after is not None:
        ga2, gs2, gate_dtype = after
        pre_gate = normed_w * wf
        if gate_rounded:
            pre_gate = _rounded(pre_gate, out_dtype)
        dgate_out = (dyf * pre_gate * gs2).astype(gate_dtype)
        dy_norm = dyf * ga2
    else:
        dy_norm = dyf

    dw_row = dy_norm * normed_w if has_weight else None
    db_row = dy_norm if has_bias else None

    deff = _norm_bwd_dx(dy_norm * wf, centered, inv, msq, mult, cols, out_dtype,
                        is_ln=is_ln, inverse_rounded=inverse_rounded)

    if has_gate and gate is not None and gate_first and ga is not None and gs is not None:
        dgate_out = (deff * xf * gs).astype(gate.dtype)
        dx_f = deff * ga
    else:
        dx_f = deff

    if ds is not None:
        dx_f = dx_f + ds.astype(jnp.float32)

    rets: list[jax.Array] = [dx_f if _wide else dx_f.astype(io_dtype)]
    if dgate_out is not None:
        rets.append(dgate_out)
    if has_inject and branch is not None:
        br = (branch[jnp.arange(rows, dtype=jnp.int32) // inject_group_size]
              if inject_group_size > 1 else branch)
        rets.append(jnp.sum(dx_f * br.astype(jnp.float32), axis=-1))

    groups = (_norm_bwd_groups(rows, cols, io_dtype, weight_period=weight_period, gated=has_gate)
              if _groups is None else _groups)
    rets.extend(_strided_partial_sum(part, groups, weight_period)
                for part in (dw_row, db_row) if part is not None)
    return tuple(rets)


@functools.cache
def _row_norm_bwd_of(groups: int) -> Callable[..., tuple[jax.Array, ...]]:
    """`_row_norm_bwd_decomp` of one partial-reduction CTA count (`_mixed_sources_of`'s reason)."""
    return functools.partial(_row_norm_bwd_decomp, _groups=groups)


def row_norm_bwd(x: jax.Array, dy: jax.Array, stat0: jax.Array, *, stat1: jax.Array | None = None,
                 weight: jax.Array | None = None, gate: jax.Array | None = None,
                 d_stream: jax.Array | None = None, branch: jax.Array | None = None,
                 kind: str = "rmsnorm", residual: str = "none", gate_form: str = "none",
                 gate_activation: str = "silu", has_bias: bool = False,
                 weight_offset: bool = False, after_cast: bool = False,
                 inverse_rounded: bool = False, weight_first: bool = False, weight_period: int = 1,
                 inject_group_size: int = 1, epilogue_hook: str | None = None, eps: float = 1e-6,
                 accurate: bool | None = None, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.row_norm_bwd` over 2D `[R, C]` rows: the output's cotangent `dy` in the output's dtype,
    taken back through an activation's slope program (`epilogue_hook`) where the forward applied one."""
    ops = [a for a in (x, dy, stat0, stat1, weight, gate, d_stream, branch) if a is not None]
    groups = (
        _norm_bwd_groups(x.shape[0], x.shape[1], x.dtype, weight_period=weight_period,
                         gated=gate_form != "none")
        if (weight is not None or has_bias)
        else 1
    )
    return _emit(
        "rime.row_norm_bwd", _row_norm_bwd_of(groups), *ops,
        kind=kind, residual=residual, gate_form=gate_form, gate_activation=gate_activation,
        has_weight=weight is not None, has_bias=has_bias, weight_offset=weight_offset,
        after_cast=after_cast, inverse_rounded=inverse_rounded, weight_first=weight_first,
        weight_period=weight_period, inject_group_size=inject_group_size,
        has_stream_cotangent=d_stream is not None, epilogue_hook=epilogue_hook, eps=float(eps),
        accurate=accurate, uses_pdl=uses_pdl)


def _gated_read_decomp(*operands: jax.Array, ways: int, backward: bool, run_cols: int = 0,
                       has_other: bool = False, accurate: bool, uses_pdl: bool,
                       _out_dtype: jnp.dtype | None = None) -> CompositeOut:
    """`rime.gated_read`'s arithmetic: each of `ways` streams (`streams` `[R, ways * D]`) gated by the
    logistic of its columns of `up` (`[R, ways * D]`, each stream's `D` columns apart, or with `run_cols`
    its runs of that many taking turns), their mean in `_out_dtype` (the operands' promoted dtype where
    None); backward, the cotangents of `up` and of the streams given the read's (`d_read` `[R, D]`),
    `other` added to the streams'."""
    del accurate, uses_pdl
    up, streams = operands[:2]
    rows, width = up.shape[0], up.shape[1] // ways

    def apart(matrix: jax.Array) -> jax.Array:
        if not run_cols:
            return matrix.reshape(rows, ways, width)
        runs = matrix.reshape(rows, width // run_cols, ways, run_cols)
        return runs.transpose(0, 2, 1, 3).reshape(rows, ways, width)

    def laid(lanes: jax.Array) -> jax.Array:
        if not run_cols:
            return lanes.reshape(rows, ways * width)
        runs = lanes.reshape(rows, ways, width // run_cols, run_cols)
        return runs.transpose(0, 2, 1, 3).reshape(rows, ways * width)

    gate = _logistic_f32(apart(up).astype(jnp.float32))
    lanes = streams.reshape(rows, ways, width).astype(jnp.float32)
    if not backward:
        out_dtype = jnp.result_type(up, streams) if _out_dtype is None else _out_dtype
        return (jnp.sum(gate * lanes, axis=1) * jnp.float32(1.0 / ways)).astype(out_dtype)
    scaled = operands[2].astype(jnp.float32)[:, None, :] * jnp.float32(1.0 / ways)
    d_up = laid(scaled * lanes * gate * (jnp.float32(1.0) - gate)).astype(up.dtype)
    d_streams = scaled * gate
    if has_other:
        d_streams = d_streams + operands[3].astype(jnp.float32).reshape(rows, ways, width)
    return d_up, d_streams.astype(streams.dtype).reshape(rows, ways * width)


@functools.cache
def _gated_read_of(out_dtype: jnp.dtype | None) -> Callable[..., CompositeOut]:
    """`_gated_read_decomp` of one read dtype: one function a dtype (`_stream_mix_of`'s reason)."""
    return functools.partial(_gated_read_decomp, _out_dtype=out_dtype)


def gated_read(up: jax.Array, streams: jax.Array, d_read: jax.Array | None = None,
               other: jax.Array | None = None, *, ways: int, run_cols: int = 0,
               out_dtype: DTypeLike | None = None, accurate: bool | None = None,
               uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.gated_read` over `[R, ways * D]` rows: the read in `out_dtype`, or given its cotangent
    `d_read` (`[R, D]`), the cotangents of `up` and of the streams, `other` (`[R, ways * D]`) added to the
    streams'."""
    backward = d_read is not None
    decomp = _gated_read_of(None if out_dtype is None else jnp.dtype(out_dtype))
    ops = [a for a in (up, streams, d_read, other) if a is not None]
    return _emit("rime.gated_read", decomp, *ops, ways=ways, backward=backward, run_cols=run_cols,
                 has_other=other is not None, accurate=accurate, uses_pdl=uses_pdl)


def _swiglu_decomp(*operands: jax.Array, layout: str, backward: bool, accurate: bool,
                   uses_pdl: bool) -> CompositeOut:
    del uses_pdl
    packed = layout == "packed"
    if packed:
        half = operands[0].shape[-1] // 2
        g, u = operands[0][:, :half], operands[0][:, half:]
    else:
        g, u = operands[0], operands[1]
    # A gate and up of two dtypes multiply in the dtype they promote to (fp32), as XLA's product does.
    product = jnp.result_type(g.dtype, u.dtype)
    gf, uf = g.astype(jnp.float32), u.astype(jnp.float32)
    # The forward's coefficient: SiLU rounded to the gate's dtype, as the model rounds it.
    rounded = _silu_f32(gf).astype(g.dtype).astype(jnp.float32)
    if not backward:
        return (rounded * uf).astype(product)
    dy = operands[1 if packed else 2].astype(jnp.float32)
    act, slope = _gate_act_and_slope_f32(gf, "silu")
    dg = (jnp.where(jnp.abs(uf) > jnp.abs(slope), (dy * slope) * uf, (dy * uf) * slope)
          if accurate else (dy * uf) * slope)
    # The up's gradient takes the forward's rounded coefficient where the product is wider than the gate
    # (a promoted product's), fp32 SiLU where it is the gate's dtype (Liger's contract).
    du = dy * (rounded if product != g.dtype else act)
    if packed:
        return jnp.concatenate([dg.astype(g.dtype), du.astype(u.dtype)], axis=-1)
    return dg.astype(g.dtype), du.astype(u.dtype)


def swiglu(*operands: jax.Array, layout: str = "apart", backward: bool = False,
           accurate: bool | None = None, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.swiglu` (`layout='apart'|'packed'`, forward or backward): apart, a gate and up of any two
    of fp32, bf16 and fp16, their product in the dtype they promote to and each gradient in its operand's."""
    return _emit("rime.swiglu", _swiglu_decomp, *operands, layout=layout, backward=backward,
                 accurate=accurate, uses_pdl=uses_pdl)


def _mhc_collapsed_norm_decomp(*operands: jax.Array, streams: int, backward: bool, has_weight: bool,
                               weight_offset: bool, after_cast: bool, has_read_cotangent: bool,
                               weight_first: bool, inverse_rounded: bool, eps: float, accurate: bool,
                               uses_pdl: bool, epilogue_hook: str | None = None,
                               _out_dtype: jnp.dtype | None = None,
                               _groups: int | None = None) -> tuple[jax.Array, ...]:
    """`rime.mhc_collapsed_norm`: a hyper-connection's read (its `streams` `[R, n * D]` summed at their
    weights `pre` `[R, n]` in fp32, rounded to theirs) and that read's RMSNorm (`_row_norm_fwd_decomp`'s,
    the weight `[D]` in its own dtype, the output in `_out_dtype`, an activation's `epilogue_hook` after it);
    backward, the norm's reverse of the read (`_row_norm_bwd_decomp`'s, the read's own cotangent joined in
    fp32), the streams' cotangent each its weight times it and each weight's its stream times it summed
    along the row, and the norm weight's partial sums."""
    st, pre = operands[0], operands[1]
    rows, cols = st.shape[0], st.shape[1] // streams
    st_3d = st.reshape(rows, streams, cols).astype(jnp.float32)
    pref = pre.astype(jnp.float32)
    read = jnp.einsum("rsd,rs->rd", st_3d, pref).astype(st.dtype)
    def normed(decomposition: Callable[..., tuple[jax.Array, ...]]) -> Callable[..., tuple[jax.Array, ...]]:
        # The read's plain RMSNorm, its weight a vector's.
        return functools.partial(
            decomposition, kind="rmsnorm", residual="none", gate_form="none", gate_activation="silu",
            has_weight=has_weight, has_bias=False, weight_offset=weight_offset, after_cast=after_cast,
            inverse_rounded=inverse_rounded, weight_first=weight_first, weight_period=1, inject_group_size=1,
            accurate=accurate, uses_pdl=uses_pdl, eps=eps)

    if not backward:
        y, msq = normed(_row_norm_fwd_decomp)(read, *operands[2:], epilogue="plain", hook=epilogue_hook,
                                               _out_dtype=_out_dtype)
        return y, read, msq
    dread, *partials = normed(_row_norm_bwd_decomp)(
        read, *operands[2:], has_stream_cotangent=has_read_cotangent, epilogue_hook=epilogue_hook,
        _wide=True, _groups=_groups)
    dstreams = (dread[:, None, :] * pref[:, :, None]).astype(st.dtype).reshape(st.shape)
    return dstreams, jnp.einsum("rd,rsd->rs", dread, st_3d), *partials


@functools.cache
def _collapsed_of(out_dtype: jnp.dtype | None,
                  groups: int | None = None) -> Callable[..., tuple[jax.Array, ...]]:
    """`_mhc_collapsed_norm_decomp` of one output dtype and partial-reduction CTA count."""
    return functools.partial(_mhc_collapsed_norm_decomp, _out_dtype=out_dtype, _groups=groups)


def mhc_collapsed_norm(streams_in: jax.Array, pre: jax.Array, *rest: jax.Array, streams: int,
                       backward: bool = False, has_weight: bool = True, weight_offset: bool = False,
                       after_cast: bool = False, has_read_cotangent: bool = False, weight_first: bool = False,
                       inverse_rounded: bool = False, epilogue_hook: str | None = None,
                       out_dtype: DTypeLike | None = None, eps: float = 1e-6, accurate: bool | None = None,
                       uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.mhc_collapsed_norm` (forward or backward): the forward's output in `out_dtype` (the
    streams' where None), the backward's that of its cotangent `rest[0]`."""
    groups = (
        _norm_bwd_groups(streams_in.shape[0], streams_in.shape[1] // streams, streams_in.dtype)
        if (backward and has_weight)
        else (1 if backward else None)
    )
    return _emit(
        "rime.mhc_collapsed_norm",
        _collapsed_of(None if out_dtype is None else jnp.dtype(out_dtype), groups),
        streams_in, pre, *rest, streams=streams, backward=backward, has_weight=has_weight,
        weight_offset=weight_offset, after_cast=after_cast, has_read_cotangent=has_read_cotangent,
        weight_first=weight_first, inverse_rounded=inverse_rounded, epilogue_hook=epilogue_hook,
        eps=float(eps), accurate=accurate, uses_pdl=uses_pdl,
    )


def _mhc_stream_mix_decomp(*operands: jax.Array, kind: str, streams: int, backward: bool,
                           uses_pdl: bool, _branch_dtype: jnp.dtype | None = None) -> CompositeOut:
    """`rime.mhc_stream_mix`: the lanes `[R, n * D]` mixed by `[R, n * n]` beside each row's rates `[R, n]`
    and its branch `[R, D]` (a memory blend's total, kept at `1 - rate`); a backward's the lanes' cotangent
    and the branch's, in the lanes' dtype and in `_branch_dtype` (the branch's own; the bridge's from the
    results, no attribute)."""
    del uses_pdl
    is_blend = kind == "memory_blend"
    x0, mix, rate = operands[0], operands[1], operands[2]
    io_dtype = x0.dtype
    rows, sd = x0.shape
    cols = sd // streams
    x_3d = x0.reshape(rows, streams, cols).astype(jnp.float32)
    mf = mix.reshape(rows, streams, streams).astype(jnp.float32)
    rf = rate.astype(jnp.float32)[:, :, None]
    if not backward:
        bf = operands[3].astype(jnp.float32)[:, None, :]
        mixed = jnp.einsum("rij,rjd->rid", mf, x_3d)
        out = (jnp.float32(1.0) - rf) * mixed + rf * bf if is_blend else mixed + rf * bf
        return out.astype(io_dtype).reshape(rows, sd)

    kept = (jnp.float32(1.0) - rf) * x_3d if is_blend else x_3d
    dlanes = jnp.einsum("rij,rid->rjd", mf, kept).astype(io_dtype).reshape(rows, sd)
    dbranch = jnp.sum(rf * x_3d, axis=1).astype(io_dtype if _branch_dtype is None else _branch_dtype)
    return dlanes, dbranch


@functools.cache
def _stream_mix_of(branch_dtype: jnp.dtype | None) -> Callable[..., CompositeOut]:
    """`_mhc_stream_mix_decomp` of one branch dtype: one function a dtype, so a plan (`common._plan_of`) and a
    trace each key it once."""
    return functools.partial(_mhc_stream_mix_decomp, _branch_dtype=branch_dtype)


def mhc_stream_mix(*operands: jax.Array, kind: str = "mhc_residual_mix", streams: int = 4,
                   backward: bool = False, branch_dtype: DTypeLike | None = None,
                   uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.mhc_stream_mix` (`kind='mhc_residual_mix'|'memory_blend'`); a backward's branch cotangent
    in `branch_dtype` (the forward's branch's), else the lanes'."""
    decomp = _stream_mix_of(None if branch_dtype is None else jnp.dtype(branch_dtype))
    return _emit("rime.mhc_stream_mix", decomp, *operands,
                 kind=kind, streams=streams, backward=backward, uses_pdl=uses_pdl)


def _sinkhorn_fwd_f32(logits_3d: jax.Array, iters: int, eps: float) -> jax.Array:
    eps_f = jnp.float32(eps)
    probs = jax.nn.softmax(logits_3d, axis=-1) + eps_f
    mat = probs / (jnp.sum(probs, axis=-2, keepdims=True) + eps_f)
    extra = max(0, iters - 1)
    if extra == 0:
        return mat

    def step(cur: jax.Array, _: None) -> tuple[jax.Array, None]:
        nxt = cur / (jnp.sum(cur, axis=-1, keepdims=True) + eps_f)
        nxt = nxt / (jnp.sum(nxt, axis=-2, keepdims=True) + eps_f)
        return nxt, None

    mat, _ = lax.scan(step, mat, length=extra)
    return mat


def _sinkhorn_decomp(*operands: jax.Array, dim: int, iters: int, backward: bool,
                     eps: float, accurate: bool, uses_pdl: bool) -> jax.Array:
    del accurate, uses_pdl
    logits = operands[0]
    io_dtype = logits.dtype
    rows = logits.shape[0]
    lf = logits.reshape(rows, dim, dim).astype(jnp.float32)
    if not backward:
        return _sinkhorn_fwd_f32(lf, iters, eps).astype(io_dtype).reshape(rows, dim * dim)
    cot = operands[1].reshape(rows, dim, dim).astype(jnp.float32)
    _, vjp_fn = jax.vjp(lambda x: _sinkhorn_fwd_f32(x, iters, eps), lf)
    (dlogits,) = vjp_fn(cot)
    return dlogits.astype(io_dtype).reshape(rows, dim * dim)


def sinkhorn(*operands: jax.Array, dim: int, iters: int, backward: bool = False,
             eps: float = 1e-6, accurate: bool | None = None, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.sinkhorn` over `[R, H*H]` flattened square matrices."""
    return _emit("rime.sinkhorn", _sinkhorn_decomp, *operands, dim=dim, iters=iters,
                 backward=backward, eps=float(eps), accurate=accurate, uses_pdl=uses_pdl)


def _mixed_read(src: jax.Array | None, q_rows: jax.Array, starts_rows: jax.Array, bias_rows: jax.Array | None,
                known_rows: jax.Array | None, valid: jax.Array | None, state: jax.Array | None,
                anchor: jax.Array | None, *, explicit: int, anchored: bool, shifted: bool, stream: bool,
                eps: float, scaled: bool) -> tuple[jax.Array, ...]:
    """`rime.mixed_sources`' read of each row's own tables (`_mixed_sources_decomp`'s, each mixed by its row's
    weights): its `explicit` sources side by side (`src` `[R, explicit * D]`) and, with an `anchor`, the
    partial one `state - anchor` in their dtype (`mixed_sources.partial_offset`); each one's share of the
    row (`mixed_sources._portable_shares`), the departure from its starts (`_portable_departure_from_shares`),
    shifted onto `state` in its dtype where `shifted`, and where `stream` the stream its starts weigh, in
    the state's dtype where shifted, else fp32."""
    from dew.nn.kernels.mixed_sources import (
        _portable_departure_from_shares,
        _portable_shares,
        _weighed,
        partial_offset,
    )

    width = q_rows.shape[-1]
    held = [] if src is None else list(jnp.split(src.astype(jnp.float32), explicit, axis=1))
    if anchor is not None:
        assert state is not None
        held.append(partial_offset(state, anchor, state.dtype))
    starts = list(starts_rows.T[:, :, None])

    def own(table: jax.Array) -> jax.Array:  # a row's own tables: the mix already taken
        return table

    shares = _portable_shares(held, q_rows, own, anchored=anchored, known=known_rows, valid=valid,
                              norm_eps=eps, scaled=scaled)
    bias = None if bias_rows is None else bias_rows.reshape(bias_rows.shape[0], -1, width)
    out = _portable_departure_from_shares(held, starts, shares, own, bias=bias)
    dtype = jnp.float32 if not shifted or state is None else state.dtype
    if shifted and state is not None:
        out = state.astype(jnp.float32) + out
    made = (out.astype(dtype),)
    return (*made, _weighed(starts, held).astype(dtype)) if stream else made


def _knot_partials(weights_rows: jax.Array, cotangent: jax.Array, groups: int) -> jax.Array:
    """Each knot's table cotangent `[groups, r, X]` from its rows' (`cotangent` `[R, X]`, each row's table
    the knots mixed by `weights_rows` `[R, r]`), a partial sum a group of rows strided over them, as the
    launch's persistent programs sum theirs."""
    pad = (-weights_rows.shape[0]) % groups
    laid = (jnp.pad(each, ((0, pad), (0, 0))).reshape(-1, groups, each.shape[-1])
            for each in (weights_rows, cotangent))
    return jnp.einsum("jgr,jgx->grx", *laid)


def _mixed_sources_decomp(*operands: jax.Array, kind: str, sources: int, scaled: bool, backward: bool = False,
                          last_partial: bool = False, emit_stream: bool = False, table_rows: int = 0,
                          want_dweights: bool = False, has_known: bool = False, has_valid: bool = False,
                          shifted: bool = False, eps: float, accurate: bool, uses_pdl: bool,
                          _groups: int = 1) -> tuple[jax.Array, ...]:
    """`rime.mixed_sources` over its operands in Rime's order: the explicit sources `[R, e * D]` (`e` all of
    `sources` but a `last_partial` one), the knots' weights `[R_w, r]` (`table_rows` `r`; `R_w` dividing
    `R`, each weight row its run of rows), the query table `[r, D]`, the starts `[n]`, an anchored read's
    bias table `[r, n * D]`, the known scores' `[r, n]`, the valid sources `[n]` (> 0), the state `[R, D]`
    (`shifted` or `last_partial`) and the partial source's anchor `[R, D]`; backward, then the output's
    cotangent and the stream's (`emit_stream`). Forward its read (`_mixed_read`) of each row's mixed
    tables; backward its cotangents in the launch's layout: the explicit sources', the query table's and
    the bias table's partial sums over `_groups` strided groups of rows (`_knot_partials`), each row's
    starts', known scores', state's, anchor's and (`want_dweights`) weights'."""
    del accurate, uses_pdl
    anchored, explicit = kind == "anchored", sources - int(last_partial)
    at = int(explicit > 0)
    src = operands[0] if explicit else None
    weights, query, starts = operands[at:at + 3]
    (bias, known, valid, state, anchor, d_out, d_stream), _ = _take_optional(
        operands, at + 3, anchored, has_known, has_valid, shifted or last_partial, last_partial, backward,
        backward and emit_stream)
    del table_rows
    rows = next(each.shape[0] for each in (src, state) if each is not None)
    weights_rows = jnp.repeat(weights.astype(jnp.float32), rows // weights.shape[0], axis=0)

    def mixed(table: jax.Array) -> jax.Array:
        return weights_rows @ table.astype(jnp.float32)

    read = functools.partial(_mixed_read, valid=valid, explicit=explicit, anchored=anchored, shifted=shifted,
                             stream=emit_stream, eps=eps, scaled=scaled)
    starts_rows = jnp.broadcast_to(starts.astype(jnp.float32), (rows, sources))
    tables = (mixed(query), starts_rows, None if bias is None else mixed(bias),
              None if known is None else mixed(known))
    if not backward:
        return read(src, *tables, state=state, anchor=anchor)
    made, pull = jax.vjp(lambda src, q, st, b, k, state, anchor: read(src, q, st, b, k, state=state,
                                                                       anchor=anchor),
                         src, *tables, state, anchor)
    d_src, d_q, d_starts, d_bias, d_known, d_state, d_anchor = pull(
        (d_out, *(() if d_stream is None else (d_stream,)))[:len(made)])
    rets: list[jax.Array] = [] if src is None else [d_src]
    rets += [_knot_partials(weights_rows, d_q, _groups), d_starts]
    if bias is not None:
        rets.append(_knot_partials(weights_rows, d_bias, _groups))
    if known is not None:
        rets.append(d_known)
    if state is not None:
        rets.append(d_state)
    if anchor is not None:
        rets.append(d_anchor)
    if want_dweights:
        found = d_q @ query.astype(jnp.float32).T
        for cotangent, table in ((d_bias, bias), (d_known, known)):
            if table is not None:
                found = found + cotangent @ table.astype(jnp.float32).T
        rets.append(found)
    return tuple(rets)


@functools.cache
def _mixed_sources_of(groups: int) -> Callable[..., tuple[jax.Array, ...]]:
    """`_mixed_sources_decomp` of one count of a reverse's row groups: one function a count
    (`_stream_mix_of`'s reason)."""
    return functools.partial(_mixed_sources_decomp, _groups=groups)


def mixed_sources(*operands: jax.Array, kind: str, sources: int, table_rows: int, scaled: bool,
                  backward: bool = False, last_partial: bool = False, emit_stream: bool = False,
                  want_dweights: bool = False, has_known: bool = False, has_valid: bool = False,
                  shifted: bool = False, groups: int = 1, eps: float = 1e-6, accurate: bool | None = None,
                  uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.mixed_sources` (`_mixed_sources_decomp`'s read or its reverse) of its operands in Rime's
    order, a reverse's table partial sums over `groups` persistent programs."""
    return _emit(
        "rime.mixed_sources", _mixed_sources_of(groups), *operands, kind=kind, sources=sources,
        scaled=scaled, backward=backward, last_partial=last_partial, emit_stream=emit_stream,
        table_rows=table_rows, want_dweights=want_dweights, has_known=has_known, has_valid=has_valid,
        shifted=shifted, eps=float(eps), accurate=accurate, uses_pdl=uses_pdl,
    )


def _row_map_decomp(*sides: jax.Array, program: str, outputs: str | None = None,
                    aliases: str | None = None, accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    """`rime.row_map`: the element `program` (no lanes, every input a side, `hooks.apply`) at each place of
    its rows and columns (`hooks.extent`), each output stored in its dtype and laid as `outputs` states them:
    a row's `[R, C]` each (`row`, every one where None), or `parts` of them side by side (`parted:parts`, `[R,
    parts * C]`). `aliases` requests in-place output-to-operand aliasing (`'ret:arg,...'`) from the kernel."""
    from dew._rime import hooks

    del aliases, accurate, uses_pdl
    rows, cols = hooks.extent(program, sides)
    made = iter(each.astype(dtype) for each, dtype in zip(
        hooks.apply(program, [], sides, rows=jnp.arange(rows, dtype=jnp.int32)[:, None],
                    cols=jnp.arange(cols, dtype=jnp.int32)[None, :]),
        hooks.output_dtypes(program), strict=True))
    if outputs is None:
        return tuple(made)
    laid = (1 if each == "row" else int(each.removeprefix("parted:")) for each in outputs.split(","))
    return tuple(jnp.concatenate([next(made) for _ in range(parts)], axis=1) for parts in laid)


def row_map(*sides: jax.Array, program: str, outputs: str | None = None, aliases: str | None = None,
            accurate: bool | None = None, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.row_map` (`_row_map_decomp`'s outputs) of its element `program` over `sides`."""
    return _emit("rime.row_map", _row_map_decomp, *sides, program=program, outputs=outputs,
                 aliases=aliases, accurate=accurate, uses_pdl=uses_pdl)


def _quantize_blocks_f32(src: jax.Array, *, format: str, tensor_scale: jax.Array | float | None,
                         tiled_scales: bool, accurate: bool, scale_group_blocks: int = 1,
                         slices: tuple[int, ...] = ()) -> tuple[jax.Array, jax.Array]:
    """fp32 `src`'s codes and scale bytes (uint8) blocked along its last axis by Dew's one rule of each
    format: MXFP8's (`mx_quantize.coded`, four blocks a power-of-two scale where `scale_group_blocks` is
    4, `mx_quantize.grouped_coded`), NVFP4's at `tensor_scale` (`nvfp4_quantize.coded`, or
    `nvfp4_quantize.sliced_coded` for multi-term residual `slices`, Transformer Engine's arithmetic unless
    `accurate`); the scales in their block-scale tiles where `tiled_scales`."""
    from dew.nn.kernels import formats, mx_quantize, nvfp4_quantize

    if format == "mxfp8":
        grouped = scale_group_blocks == 4
        codes, scales = mx_quantize.grouped_coded(src) if grouped else mx_quantize.coded(src)
    else:
        ts = jnp.asarray(tensor_scale, jnp.float32).reshape(())
        if slices and tuple(slices) != (0,):
            codes, scales = nvfp4_quantize.sliced_coded(src, ts, tuple(slices), fast=not accurate)
        else:
            codes, scales = nvfp4_quantize.coded(src, ts, fast=not accurate)
    if tiled_scales:
        scales = formats.scales_tiled(scales)
        if src.ndim == 3:
            # Batched launches flatten the two inner tile dimensions into one byte vector.
            scales = scales.reshape(*scales.shape[:-2], -1)
    return codes, scales


def _block_quantize_decomp(*operands: jax.Array, format: str, tensor_scale: float | None = None,
                           transpose: bool, tiled_scales: bool, fused_gated_swiglu: bool,
                           keep_activation: bool, accurate: bool, uses_pdl: bool,
                           dual_orientation: bool = False, tiled_scales_col: bool = False,
                           batched: bool = False, has_live: bool = False,
                           rounded_to: str | None = None, dynamic_tensor_scale: bool = False,
                           prologue: str | None = None, input_parts: int = 1,
                           decoded_dtype: str | None = None, kept_dtype: str | None = None,
                           scale_group_blocks: int = 1,
                           slices: tuple[int, ...] = ()) -> tuple[jax.Array, ...]:
    """`rime.block_quantize`: the source `x` (its rows past `live` zeros, each value first rounded to
    `rounded_to`) through its `prologue` where given (an element program of its `input_parts` column parts
    side by side, its sides the operands after the tensor scale; its output kept in `kept_dtype`), or a
    fused SwiGLU's, quantized along its last axis (along its rows with `transpose`, the codes written
    transposed; in both where `dual_orientation`): its codes and scale bytes (`_quantize_blocks_f32`), or
    with `decoded_dtype` each code times its block's scale in that dtype in the source's layout. A batch
    `[B, rows, depth]` lays its tiled scales `[B, rows / 128, depth / 128, 512]`, each tile's bytes in the
    order a matrix's `[32, 16]` holds them."""
    from dew._rime import hooks

    del uses_pdl, batched
    x = operands[0]
    (live, ts_buf), at = _take_optional(operands, 1, has_live, dynamic_tensor_scale)
    ts_eff: jax.Array | float | None = ts_buf if ts_buf is not None else tensor_scale
    io_dtype = x.dtype
    xf = x.astype(jnp.float32)
    if live is not None:
        r_idx = jnp.arange(xf.shape[-2], dtype=jnp.int32)
        mask = r_idx < jnp.maximum(live.reshape(()).astype(jnp.int32), jnp.int32(0))
        xf = jnp.where(mask[:, None] if xf.ndim == 2 else mask[None, :, None], xf, jnp.float32(0.0))
    if rounded_to is not None:
        xf = xf.astype(_dtype_from_tag(rounded_to)).astype(jnp.float32)
    quantize = functools.partial(_quantize_blocks_f32, format=format, tensor_scale=ts_eff, accurate=accurate,
                                 scale_group_blocks=scale_group_blocks, slices=slices)
    if dual_orientation:
        return (*quantize(xf, tiled_scales=tiled_scales),
                *quantize(jnp.swapaxes(xf, -2, -1), tiled_scales=tiled_scales_col))
    kept: jax.Array | None = None
    if prologue is not None:
        rows, cols = xf.shape[-2], xf.shape[-1] // input_parts
        (made,) = hooks.apply(prologue, jnp.split(xf, input_parts, axis=-1), operands[at:],
                              rows=jnp.arange(rows, dtype=jnp.int32)[:, None],
                              cols=jnp.arange(cols, dtype=jnp.int32)[None, :])
        stored = made.astype(hooks.output_dtypes(prologue)[0])
        kept = None if kept_dtype is None else stored.astype(_dtype_from_tag(kept_dtype))
        src = stored.astype(jnp.float32)
    elif fused_gated_swiglu:
        half = xf.shape[-1] // 2
        g, u = xf[..., :half], xf[..., half:]
        act_f = (_silu_f32(g).astype(io_dtype).astype(jnp.float32) * u).astype(io_dtype)
        kept = act_f if keep_activation else None
        src = act_f.astype(jnp.float32)
    else:
        src = xf
    if decoded_dtype is not None:
        from dew.nn.kernels import mx_quantize

        # Blocked along the rows where `transpose`, laid back as the source lies.
        decoded = functools.partial(mx_quantize.decoded, dtype=_dtype_from_tag(decoded_dtype))
        return ((jnp.swapaxes(decoded(jnp.swapaxes(src, -2, -1)), -2, -1) if transpose else decoded(src)),)
    codes, scales = quantize(jnp.swapaxes(src, -2, -1) if transpose else src, tiled_scales=tiled_scales)
    return (codes, scales, kept) if kept is not None else (codes, scales)


def block_quantize(x: jax.Array, *sides: jax.Array, format: str = "mxfp8",
                   tensor_scale: float | None = None,
                   transpose: bool = False, tiled_scales: bool = False,
                   dual_orientation: bool = False, tiled_scales_col: bool = False,
                   live: jax.Array | None = None, rounded_to: jnp.dtype | str | None = None,
                   tensor_scale_buf: jax.Array | None = None,
                   fused_gated_swiglu: bool = False, keep_activation: bool = False,
                   prologue: str | None = None, input_parts: int = 1, decoded_dtype: DTypeLike | None = None,
                   kept_dtype: DTypeLike | None = None, scale_group_blocks: int = 1,
                   slices: tuple[int, ...] = (),
                   accurate: bool | None = None, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.block_quantize` (`format='mxfp8'|'nvfp4'`, 2D/3D, single or dual orientation, a prologue
    program's output of its `sides` where given, decoded where `decoded_dtype`, single-pass residual NVFP4
    terms where `slices` is non-default)."""
    ops: list[jax.Array] = [x]
    if live is not None:
        ops.append(jnp.asarray(live, dtype=jnp.int32).reshape(1))
    if tensor_scale_buf is not None:
        ops.append(jnp.asarray(tensor_scale_buf, dtype=jnp.float32).reshape(1))
    rt_tag = (rounded_to if isinstance(rounded_to, str)
              else (_dtype_tag(rounded_to) if rounded_to is not None else None))
    norm_slices = tuple(int(i) for i in slices)
    return _emit(
        "rime.block_quantize", _block_quantize_decomp, *ops, *sides, format=format,
        tensor_scale=float(tensor_scale) if (tensor_scale is not None and tensor_scale_buf is None) else None,
        transpose=transpose, tiled_scales=tiled_scales,
        dual_orientation=True if dual_orientation else None,
        tiled_scales_col=True if tiled_scales_col else None,
        batched=True if x.ndim == 3 else None,
        has_live=True if live is not None else None, rounded_to=rt_tag,
        dynamic_tensor_scale=True if tensor_scale_buf is not None else None,
        fused_gated_swiglu=fused_gated_swiglu, keep_activation=keep_activation, prologue=prologue,
        input_parts=input_parts if input_parts > 1 else None,
        decoded_dtype=None if decoded_dtype is None else _dtype_tag(jnp.dtype(decoded_dtype)),
        kept_dtype=None if kept_dtype is None else _dtype_tag(jnp.dtype(kept_dtype)),
        scale_group_blocks=scale_group_blocks if scale_group_blocks > 1 else None,
        slices=norm_slices if (norm_slices and norm_slices != (0,)) else None,
        accurate=accurate, uses_pdl=uses_pdl)


def router(logits: jax.Array, *bias: jax.Array, meaning: Callable[..., tuple[jax.Array, ...]],
           **attrs: AttrInput) -> tuple[jax.Array, ...]:
    """Emit `rime.router` over `[T, E]` float32 gate logits and, where `attrs` state one (`has_bias`), the
    balancing bias `[E]` float32: its results the chosen weights and experts `[T, top_k]`, the scores `[T,
    E]` and with `emit_counts` each expert's count of the chosen slots `[E]` int32. Its decomposition is its
    caller's `meaning`, the router's own arithmetic (`dew.nn.kernels.router.RouterForm`)."""
    return _emit("rime.router", meaning, logits, *bias, **attrs)


def _gather_row_decomp(*operands: jax.Array, kind: str, routes: int, has_weights: bool,
                       has_initial: bool, uses_pdl: bool, _out_dtype: jnp.dtype | None = None) -> jax.Array:
    """`rime.gather_row`: each token's routed rows (`table` `[T, K]` of `rows` `[N, D]`) summed in f32 from
    an `initial` (weighed where weights are given), or dotted with `against` `[T, D]`; rounded once to
    `_out_dtype` (the bridge's from the results, no attribute): a sum's the rows' where unstated, a dot's
    f32."""
    del uses_pdl
    rows, table = operands[0], operands[1]
    gathered = rows[table].astype(jnp.float32)  # [T, K, D]
    if kind == "gather_dot":
        against = operands[2].astype(jnp.float32)  # [T, D]
        dots = jnp.sum(gathered * against[:, None, :], axis=-1)
        return dots if _out_dtype is None else dots.astype(_out_dtype)
    (weights_opt, init_opt), _ = _take_optional(operands, 2, has_weights, has_initial)
    acc = (init_opt.astype(jnp.float32) if init_opt is not None
           else jnp.zeros((table.shape[0], rows.shape[1]), dtype=jnp.float32))
    for route in range(routes):
        term = gathered[:, route, :]
        if weights_opt is not None:
            term = term * weights_opt[:, route].astype(jnp.float32)[:, None]
        acc = acc + term
    return acc.astype(rows.dtype if _out_dtype is None else _out_dtype)


@functools.cache
def _gather_row_of(out_dtype: jnp.dtype | None) -> Callable[..., jax.Array]:
    """`_gather_row_decomp` of one result dtype: one function a dtype (`_stream_mix_of`'s reason)."""
    return functools.partial(_gather_row_decomp, _out_dtype=out_dtype)


def gather_row(rows: jax.Array, table: jax.Array, *, kind: str = "gather_sum",
               weights: jax.Array | None = None, initial: jax.Array | None = None,
               against: jax.Array | None = None, dtype: DTypeLike | None = None,
               uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.gather_row` (`kind='gather_sum'|'gather_dot'`), its result in `dtype` (a sum's the rows'
    where None, a dot's f32)."""
    routes = int(table.shape[1])
    decomp = _gather_row_of(None if dtype is None else jnp.dtype(dtype))
    if kind == "gather_dot":
        if against is None:
            raise ValueError("gather_row(kind='gather_dot') requires `against`")
        return _emit("rime.gather_row", decomp, rows, table, against, kind=kind,
                     routes=routes, has_weights=False, has_initial=False, uses_pdl=uses_pdl)
    ops = [a for a in (rows, table, weights, initial) if a is not None]
    return _emit("rime.gather_row", decomp, *ops, kind=kind, routes=routes,
                 has_weights=weights is not None, has_initial=initial is not None, uses_pdl=uses_pdl)


def _top_k_mask_decomp(*operands: jax.Array, top_k: int, emit_indices: bool,
                       emit_values: bool, uses_pdl: bool, has_keep: bool = False,
                       mask_output: bool = False) -> CompositeOut:
    del uses_pdl
    scores = operands[0]
    keep = (operands[1] != 0) if has_keep else None
    io_dtype = scores.dtype
    sf = scores.astype(jnp.float32)
    keys = _f32_order_keys(sf)
    if keep is not None:
        keys = jnp.where(keep, keys, jnp.int32(jnp.iinfo(jnp.int32).min))
    top_keys, top_indices = lax.top_k(keys, top_k)
    idx_i32 = top_indices.astype(jnp.int32)
    rows, vocab = scores.shape
    row_idx = jnp.arange(rows, dtype=jnp.int32)[:, None]
    if mask_output or keep is not None:
        thresh = top_keys[:, -1:]
        above, tied = keys > thresh, keys == thresh
        quota = top_k - jnp.sum(above, axis=-1, keepdims=True, dtype=jnp.int32)
        sel = above | (tied & (jnp.cumsum(tied, axis=-1, dtype=jnp.int32) <= quota))
        if keep is not None:
            sel = sel & keep
        first = (sel.astype(jnp.uint8) if mask_output
                 else jnp.where(sel, sf, jnp.float32(-jnp.inf)).astype(io_dtype))
    else:
        vals0 = sf[row_idx, idx_i32]
        first = (jnp.full((rows, vocab), jnp.float32(-jnp.inf), jnp.float32)
                 .at[row_idx, idx_i32].set(vals0).astype(io_dtype))
    rets: list[jax.Array] = [first]
    if emit_indices:
        rets.append(idx_i32)
    if emit_values:
        rets.append(sf[row_idx, idx_i32].astype(io_dtype))
    return rets[0] if len(rets) == 1 else tuple(rets)


@overload
def top_k_mask(scores: jax.Array, keep: jax.Array | None = None, *, top_k: int,
               emit_indices: Literal[False] = False, emit_values: Literal[False] = False,
               mask_output: bool = False, uses_pdl: bool = False) -> jax.Array: ...


@overload
def top_k_mask(scores: jax.Array, keep: jax.Array | None = None, *, top_k: int,
               emit_indices: bool = False, emit_values: bool = False,
               mask_output: bool = False, uses_pdl: bool = False) -> CompositeOut: ...


def top_k_mask(scores: jax.Array, keep: jax.Array | None = None, *, top_k: int,
               emit_indices: bool = False, emit_values: bool = False,
               mask_output: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.top_k_mask` over `[R, V]` logits/scores (optional `U8` keep mask & `U8` output)."""
    ops = (scores, keep.astype(jnp.uint8)) if keep is not None else (scores,)
    return _emit(
        "rime.top_k_mask", _top_k_mask_decomp, *ops, top_k=top_k,
        emit_indices=emit_indices, emit_values=emit_values,
        has_keep=True if keep is not None else None,
        mask_output=True if mask_output else None, uses_pdl=uses_pdl)


def _packed_bits_decomp(*operands: jax.Array, uses_pdl: bool) -> jax.Array:
    """`rime.packed_bits` as Dew's packing computes it (`sparse_selection._packed_xla`): a selection
    `[B, Q, T]` (U8), each laid key's entry `[B, 32 W]`, then where given the queries' own runs `[B, Q, 2]`
    and the queries' and laid keys' ids `[B, Q]`, `[B, 32 W]` (the operands' count says which: three an own
    run, four the ids, five both); each query's words `[B, W, Q]`."""
    from dew.nn.sparse_selection import _packed_xla

    del uses_pdl
    chosen, entry, *rest = operands
    own = rest[0] if len(rest) % 2 else None
    documents = (rest[-2], rest[-1]) if len(rest) >= 2 else None
    return _packed_xla(chosen, entry, own, documents)


def packed_bits(chosen: jax.Array, entry: jax.Array, own: jax.Array | None = None,
                documents: tuple[jax.Array, jax.Array] | None = None, *, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.packed_bits` (`_packed_bits_decomp`'s words) of a selection `chosen` `[B, Q, T]`."""
    rest = (*(() if own is None else (own,)), *(() if documents is None else documents))
    return _emit("rime.packed_bits", _packed_bits_decomp, chosen.astype(jnp.uint8), entry.astype(jnp.int32),
                 *(each.astype(jnp.int32) for each in rest), uses_pdl=uses_pdl)


def _indexer_scores_decomp(query: jax.Array, keys: jax.Array, *rest: jax.Array, scale: float,
                           paged: bool = False, has_live: bool = False, has_offset: bool = False,
                           total_keys: int = 0, per: int = 1, size: int = 1, uses_pdl: bool = False,
                           _chunk: int) -> jax.Array:
    """`rime.indexer_scores` as Dew's XLA program computes it (`sparse_selection.taken_keys`,
    `index_agreements`): each query's heads' agreements with the keys of its row's slice `[offset, offset +
    chunk)` (a paged cache's `keys` its pool, `rest` its table first, each entry at its run's owning slot),
    summed past their relu, times `scale`, zero at each key the row does not hold (`held_scores`: outside the
    keys or past its `live` first): `[B, S, chunk]` f32."""
    from dew.nn.paged_entries import PagedEntries
    from dew.nn.sparse_selection import held_scores, index_agreements, taken_keys

    del total_keys, uses_pdl
    (table, live, offset), _ = _take_optional(rest, 0, paged, has_live, has_offset)
    held = keys if table is None else PagedEntries(keys, table, per, size)
    taken, valid = taken_keys(held, live=live, offset=0 if offset is None else offset[0], window_count=_chunk)
    return held_scores(index_agreements(query, taken), valid, scale)


@functools.cache
def _indexer_scores_of(chunk: int) -> Callable[..., jax.Array]:
    """`_indexer_scores_decomp` of one slice's width, its result's: one function a width, so a plan and a
    trace each key it once."""
    return functools.partial(_indexer_scores_decomp, _chunk=chunk)


def indexer_scores(query: jax.Array, keys, scale: float, *, live: jax.Array | None = None,
                   offset: jax.Array | int = 0, window_count: int | None = None,
                   uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.indexer_scores` (`_indexer_scores_decomp`'s scores) of 16-bit `query` `[B, S, H, D]`
    against the keys every query shares, `keys` `[B, T, D]` or a paged cache's where they lie
    (`PagedEntries`, ungrouped: its pool and each row's table), over slice `[offset, offset + chunk)`
    (`chunk = T` where `window_count` is None)."""
    from dew.nn.paged_entries import PagedEntries

    paged = isinstance(keys, PagedEntries)
    total = keys.count if paged else keys.shape[1]
    stated = not (isinstance(offset, int) and offset == 0)
    operands = (query, *((keys.pool, keys.table.astype(jnp.int32)) if paged else (keys,)),
                *(() if live is None else (live.astype(jnp.int32),)),
                *((jnp.asarray(offset, jnp.int32).reshape(1),) if stated else ()))
    # A call reading its rows' live keys alone works the most they take (`bounded_products_work`: Rime skips
    # each tile past a row's live count), one of fixed keys its decomposition's products.
    return _emit_working("rime.indexer_scores",
                         _indexer_scores_of(total if window_count is None else window_count),
                         products_work if live is None else bounded_products_work, *operands,
                         scale=float(scale), paged=True if paged else None,
                         has_live=True if live is not None else None, has_offset=True if stated else None,
                         total_keys=total, per=keys.per if paged else None, size=keys.size if paged else None,
                         uses_pdl=uses_pdl)


def _packed_slot_bits_decomp(slots: jax.Array, count: jax.Array, query_ids: jax.Array,
                             key_ids: jax.Array, *, uses_pdl: bool) -> jax.Array:
    """`rime.packed_slot_bits` as Dew's packing computes it (`sparse_selection._packed_slots_xla`): each
    query's kept cache slots `[B, Q, K]` (ascending, the first `count` `[B, Q]` live) of the keys of its own
    id (`[B, Q]` over the keys' `[B, keys]`), as words `[B, ceil(keys / 32), Q]`."""
    from dew.nn.sparse_selection import _packed_slots_xla

    del uses_pdl
    return _packed_slots_xla(slots, count, (query_ids, key_ids))


def packed_slot_bits(slots: jax.Array, count: jax.Array, documents: tuple[jax.Array, jax.Array], *,
                     uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.packed_slot_bits` (`_packed_slot_bits_decomp`'s words) of kept cache `slots` `[B, Q, K]`."""
    return _emit("rime.packed_slot_bits", _packed_slot_bits_decomp,
                 *(each.astype(jnp.int32) for each in (slots, count, *documents)), uses_pdl=uses_pdl)


def _scan_combine_scalar(op: str, lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    if op == "add":
        return lhs + rhs
    if op == "mul":
        return lhs * rhs
    if op == "logsumexp":
        return jnp.logaddexp(lhs, rhs)
    raise ValueError(f"Unsupported scalar prefix scan op: {op!r}")


def _scan_identity_scalar(op: str, shape: tuple[int, ...]) -> jax.Array:
    if op == "add":
        return jnp.zeros(shape, dtype=jnp.float32)
    if op == "mul":
        return jnp.ones(shape, dtype=jnp.float32)
    if op == "logsumexp":
        return jnp.full(shape, jnp.float32(-jnp.inf), dtype=jnp.float32)
    raise ValueError(f"Unsupported scalar prefix scan op: {op!r}")


def _chunked_prefix_scan_decomp(*operands: jax.Array, op: str, exclusive: bool, reverse: bool,
                                emit_chunk_totals: bool, has_carry_in: bool,
                                uses_pdl: bool, threads_per_block: int, input_scale: float = 1.0,
                                has_addend: bool = False, has_zero_mask: bool = False) -> CompositeOut:
    del uses_pdl
    # Rime's tile: the threads its launch states (`chunked_prefix_scan`'s) and each one's items.
    tile = threads_per_block * SCHEMA["scan_items_per_thread"]
    is_affine = op == "affine"
    if is_affine:
        a, b = operands[0].astype(jnp.float32), operands[1].astype(jnp.float32)
        carry_a = operands[2].astype(jnp.float32) if has_carry_in else None
        carry_b = operands[3].astype(jnp.float32) if has_carry_in else None
    else:
        a = None
        b = operands[0].astype(jnp.float32)
        carry_a = None
        carry_b = operands[1].astype(jnp.float32) if has_carry_in else None

    mask = operands[-1][..., None] != 0 if has_zero_mask else None
    if has_addend:
        b = b + operands[-2 if has_zero_mask else -1]
    b = b * input_scale
    if mask is not None and not reverse:
        b = jnp.where(mask, 0, b)

    rows, seq, *channels = b.shape
    num_tiles = (seq + tile - 1) // tile
    tile_w = seq if num_tiles == 1 else tile
    pad = num_tiles * tile_w - seq

    def tile_in(x: jax.Array, fill: float) -> jax.Array:
        if reverse:
            x = jnp.flip(x, axis=1)
        if pad:
            x = jnp.pad(x, [(0, 0), (0, pad), *[(0, 0)] * len(channels)], constant_values=jnp.float32(fill))
        return x.reshape(rows, num_tiles, tile_w, *channels)

    def untile_out(x: jax.Array) -> jax.Array:
        flat = x.reshape(rows, num_tiles * tile_w, *channels)[:, :seq]
        return jnp.flip(flat, axis=1) if reverse else flat

    if is_affine:
        assert a is not None
        ap = tile_in(a, 1.0)
        bp = tile_in(b, 0.0)

        def assoc_affine(lhs: tuple[jax.Array, jax.Array],
                         rhs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            la, lb = lhs
            ra, rb = rhs
            return la * ra, ra * lb + rb

        inc_a, inc_b = lax.associative_scan(assoc_affine, (ap, bp), axis=2)
        tot_a = inc_a[:, :, -1]
        tot_b = inc_b[:, :, -1]
        if carry_a is not None and carry_b is not None:
            tot_a, tot_b = assoc_affine((carry_a, carry_b), (tot_a, tot_b))
        if exclusive:
            shape = (rows, num_tiles, 1, *channels)
            out_a = jnp.concatenate([jnp.ones(shape, jnp.float32), inc_a[:, :, :-1]], axis=2)
            out_b = jnp.concatenate([jnp.zeros(shape, jnp.float32), inc_b[:, :, :-1]], axis=2)
        else:
            out_a, out_b = inc_a, inc_b
        if carry_a is not None and carry_b is not None:
            out_a, out_b = assoc_affine((carry_a[:, :, None], carry_b[:, :, None]), (out_a, out_b))
        out_a = untile_out(out_a)
        out_b = untile_out(out_b)
        if mask is not None and reverse:
            out_b = jnp.where(mask, 0, out_b)
        return (out_a, out_b, tot_a, tot_b) if emit_chunk_totals else (out_a, out_b)

    pad_val = 0.0 if op == "add" else (1.0 if op == "mul" else -jnp.inf)
    bp = tile_in(b, pad_val)
    inc = lax.associative_scan(functools.partial(_scan_combine_scalar, op), bp, axis=2)
    totals = inc[:, :, -1]
    if carry_b is not None:
        totals = _scan_combine_scalar(op, carry_b, totals)
    if exclusive:
        ident = _scan_identity_scalar(op, (rows, num_tiles, 1, *channels))
        out = jnp.concatenate([ident, inc[:, :, :-1]], axis=2)
    else:
        out = inc
    if carry_b is not None:
        out = _scan_combine_scalar(op, carry_b[:, :, None], out)
    out = untile_out(out)
    if mask is not None and reverse:
        out = jnp.where(mask, 0, out)
    return (out, totals) if emit_chunk_totals else out


def chunked_prefix_scan(first: jax.Array, *rest: jax.Array, op: str = "add",
                        exclusive: bool = False, reverse: bool = False,
                        emit_chunk_totals: bool = False, has_carry_in: bool = False,
                        uses_pdl: bool = False, threads_per_block: int | None = None,
                        input_scale: float = 1.0, addend: jax.Array | None = None,
                        zero_mask: jax.Array | None = None) -> CompositeOut:
    """Scan axis 1 of [rows, tokens] or [rows, tokens, channels] in independent tiles.

    A carry or total has the same axes, with one entry per tile in place of tokens. A channel
    scan takes `(b + addend) * input_scale` as its term, the offset in an affine scan.
    The shared [rows, tokens] mask zeroes that term on the way in, or in reverse the
    returned value alone, preserving the carry to all earlier tokens. Its tiles take `threads_per_block`
    threads, Rime's scan default where None or 0 (as Rime's plan reads 0), the one count its launch and its
    meaning read.
    """
    extra = [x for x in (addend, zero_mask) if x is not None]
    threads = threads_per_block or SCHEMA["scan_default_threads"]
    return _emit(
        "rime.chunked_prefix_scan", _chunked_prefix_scan_decomp, first, *rest, *extra,
        op=op, exclusive=exclusive, reverse=reverse, emit_chunk_totals=emit_chunk_totals,
        has_carry_in=has_carry_in, uses_pdl=uses_pdl, threads_per_block=threads,
        input_scale=float(input_scale), has_addend=addend is not None, has_zero_mask=zero_mask is not None,
    )


_UNARY_CHAIN_OPS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "silu": _silu_f32,
    "gelu": _gelu_tanh_f32,
    "sigmoid": _logistic_f32,
    "relu_sq": lambda t: jnp.square(jnp.maximum(t, jnp.float32(0.0))),
    "tanh": jnp.tanh,
    "exp2": jnp.exp2,
    "neg": lambda t: -t,
    "abs": jnp.abs,
}


def _apply_chain_ops(cur: jax.Array, ops_spec: str, sides: list[jax.Array],
                     aux_outs: dict[int, jax.Array], io_dtype: jnp.dtype,
                     pre_val: jax.Array | None = None, red_val: jax.Array | None = None) -> jax.Array:
    if not ops_spec:
        return cur
    for name, args in _rime.row_chain_ops(ops_spec):
        if (unary := _UNARY_CHAIN_OPS.get(name)) is not None:
            cur = unary(cur)
        elif name == "add_side":
            cur = cur + sides[int(args[0])].astype(jnp.float32)
        elif name == "mul_side":
            cur = cur * sides[int(args[0])].astype(jnp.float32)
        elif name == "sub_side":
            cur = cur - sides[int(args[0])].astype(jnp.float32)
        elif name == "tee_aux_out":
            aux_outs[int(args[0])] = cur.astype(io_dtype)
        elif name == "scale_const":
            cur = cur * jnp.float32(args[0])
        elif name == "bias_const":
            cur = cur + jnp.float32(args[0])
        elif name == "cast_round_io":
            cur = cur.astype(io_dtype).astype(jnp.float32)
        elif name == "clamp":
            cur = jnp.clip(cur, jnp.float32(args[0]), jnp.float32(args[1]))
        elif name == "pre_sub_red":
            assert pre_val is not None and red_val is not None
            cur = pre_val - red_val
        elif name == "pre_div_red":
            assert pre_val is not None and red_val is not None
            cur = pre_val / red_val
        else:
            raise ValueError(f"Unsupported row_chain op: {name!r}")
    return cur


def _row_chain_decomp(*operands: jax.Array, reduce: str, pre_ops: str = "", post_ops: str = "",
                      has_weight: bool = False, has_bias: bool = False,
                      weight_offset: bool = False, eps: float = 1e-6,
                      accurate: bool = False, uses_pdl: bool = False,
                      out_dtype: str | None = None) -> CompositeOut:
    del accurate, uses_pdl
    x = operands[0]
    io_dtype = x.dtype
    res_dtype = _dtype_from_tag(out_dtype) if out_dtype is not None else io_dtype
    tail_count = int(has_weight) + int(has_bias)
    sides = list(operands[1:len(operands) - tail_count]) if tail_count else list(operands[1:])
    tail_idx = len(operands) - tail_count
    w = operands[tail_idx] if has_weight else None
    b = operands[tail_idx + int(has_weight)] if has_bias else None

    aux_outs: dict[int, jax.Array] = {}
    pre = _apply_chain_ops(x.astype(jnp.float32), pre_ops, sides, aux_outs, io_dtype)

    red_stat: jax.Array | None = None
    if reduce == "none":
        cur = pre
    elif reduce == "sum":
        red_stat = jnp.sum(pre, axis=-1, keepdims=True)
        cur = jnp.broadcast_to(red_stat, pre.shape)
    elif reduce == "max":
        red_stat = jnp.max(pre, axis=-1, keepdims=True)
        cur = jnp.broadcast_to(red_stat, pre.shape)
    elif reduce == "mean":
        red_stat = jnp.mean(pre, axis=-1, keepdims=True)
        cur = jnp.broadcast_to(red_stat, pre.shape)
    elif reduce == "rmsnorm":
        inv = lax.rsqrt(jnp.mean(pre * pre, axis=-1, keepdims=True) + jnp.float32(eps))
        cur = pre * inv
        if w is not None:
            wf = w.astype(jnp.float32) + (jnp.float32(1.0) if weight_offset else jnp.float32(0.0))
            cur = cur * wf[None, :]
    elif reduce == "layernorm":
        mean = jnp.mean(pre, axis=-1, keepdims=True)
        centered = pre - mean
        inv = lax.rsqrt(jnp.mean(centered * centered, axis=-1, keepdims=True) + jnp.float32(eps))
        cur = centered * inv
        if w is not None:
            cur = cur * w.astype(jnp.float32)[None, :]
        if b is not None:
            cur = cur + b.astype(jnp.float32)[None, :]
    elif reduce == "softmax":
        cur = jax.nn.softmax(pre, axis=-1)
    else:
        raise ValueError(f"Unsupported row_chain reduce: {reduce!r}")

    cur = _apply_chain_ops(cur, post_ops, sides, aux_outs, io_dtype, pre_val=pre, red_val=red_stat)
    out = cur.astype(res_dtype)
    if not aux_outs:
        return out
    return (out, *(aux_outs[i] for i in sorted(aux_outs)))


def row_chain(x: jax.Array, *sides: jax.Array, reduce: str = "none", pre_ops: str = "",
              post_ops: str = "", weight: jax.Array | None = None, bias: jax.Array | None = None,
              weight_offset: bool = False, eps: float = 1e-6, accurate: bool | None = None,
              uses_pdl: bool = False, out_dtype: jnp.dtype | None = None) -> CompositeOut:
    """Emit `rime.row_chain` composable single-launch row fusion."""
    ops: list[jax.Array] = [x, *sides]
    extra_attrs: dict[str, AttrInput] = {}
    if reduce == "rmsnorm":
        if weight is not None:
            ops.append(weight)
        extra_attrs.update(has_weight=weight is not None, weight_offset=weight_offset, eps=float(eps))
    elif reduce == "layernorm":
        if weight is not None:
            ops.append(weight)
        if bias is not None:
            ops.append(bias)
        extra_attrs.update(has_weight=weight is not None, has_bias=bias is not None, eps=float(eps))
    return _emit(
        "rime.row_chain", _row_chain_decomp, *ops,
        reduce=reduce, pre_ops=pre_ops or None, post_ops=post_ops or None,
        accurate=accurate, uses_pdl=uses_pdl,
        out_dtype=_dtype_tag(out_dtype) if out_dtype is not None else None, **extra_attrs)


# ---------------------------------------------------------------------------
# 2. Generic Reduction (1 composite)
# ---------------------------------------------------------------------------

def _reduction_decomp(*operands: jax.Array, kind: str, epilogue: str, has_weight: bool,
                      has_bias: bool, has_residual: bool, accurate: bool, uses_pdl: bool,
                      eps: float | None = None, scale: float | None = None) -> CompositeOut:
    del accurate, uses_pdl
    x = operands[0]
    (w, b, residual_in), _ = _take_optional(operands, 1, has_weight, has_bias, has_residual)
    xf = x.astype(jnp.float32)
    if residual_in is not None:
        xf = xf + residual_in.astype(jnp.float32)
    if kind in ("row_sum", "rowsum"):
        return jnp.sum(xf, axis=-1)
    if kind in ("row_max", "rowmax"):
        return jnp.max(xf, axis=-1)
    if kind == "rmsnorm":
        out_f32 = xf * lax.rsqrt(jnp.mean(xf * xf, axis=-1, keepdims=True) + jnp.float32(eps or 1e-6))
        if w is not None:
            out_f32 = out_f32 * w.astype(jnp.float32)[None, :]
    elif kind == "layernorm":
        mean = jnp.mean(xf, axis=-1, keepdims=True)
        c = xf - mean
        out_f32 = c * lax.rsqrt(jnp.mean(c * c, axis=-1, keepdims=True) + jnp.float32(eps or 1e-6))
        if w is not None:
            out_f32 = out_f32 * w.astype(jnp.float32)[None, :]
        if b is not None:
            out_f32 = out_f32 + b.astype(jnp.float32)[None, :]
    elif kind in ("softmax", "row_softmax"):
        out_f32 = jax.nn.softmax(xf * jnp.float32(scale if scale is not None else 1.0), axis=-1)
    else:
        raise ValueError(f"Unsupported reduction kind: {kind!r}")
    if epilogue in ("fp8_e4m3", "row_quantize_fp8_e4m3"):
        peak = jnp.max(jnp.abs(out_f32), axis=-1)
        row_scale = jnp.maximum(peak / jnp.float32(448.0), jnp.float32(1e-12))
        y = jnp.clip(
            out_f32 / row_scale[:, None], jnp.float32(-448.0), jnp.float32(448.0),
        ).astype(jnp.float8_e4m3fn)
        return y, row_scale
    return out_f32.astype(x.dtype)


def reduction(x: jax.Array, *, kind: str, weight: jax.Array | None = None,
              bias: jax.Array | None = None, residual: jax.Array | None = None,
              epilogue: str = "plain", eps: float | None = None, scale: float | None = None,
              accurate: bool | None = None, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.reduction` (`kind='rmsnorm'|'layernorm'|'softmax'|'row_sum'|'row_max'`)."""
    ops = [a for a in (x, weight, bias, residual) if a is not None]
    is_norm = kind in ("rmsnorm", "layernorm")
    is_sm = kind in ("softmax", "row_softmax")
    return _emit(
        "rime.reduction", _reduction_decomp, *ops,
        kind=kind, epilogue=epilogue, has_weight=weight is not None, has_bias=bias is not None,
        has_residual=residual is not None,
        eps=float(eps if eps is not None else 1e-6) if is_norm else None,
        scale=float(scale if scale is not None else 1.0) if is_sm else None,
        accurate=accurate, uses_pdl=uses_pdl)
