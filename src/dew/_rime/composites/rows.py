"""Rows, pointwise, quantization, routing, scan, and generic reduction `rime.*` composites."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Literal, overload

import jax
import jax.numpy as jnp
from jax import lax
from jax.typing import DTypeLike

from .common import (
    DEFAULT_NORM_BWD_GROUPS,
    DEFAULT_SCAN_THREADS,
    AttrInput,
    CompositeOut,
    _dtype_from_tag,
    _dtype_tag,
    _emit,
    _f32_order_keys,
    _gelu_tanh_f32,
    _logistic_f32,
    _silu_f32,
    _take_optional,
)


def _norm_bwd_groups(rows: int, weight_period: int = 1) -> int:
    """Derive partial-reduction CTA count (`dw.shape[0]`) for norm backward kernels."""
    period = max(1, int(weight_period))
    row_groups = max(1, rows // period)
    per_period = min(row_groups, max(1, DEFAULT_NORM_BWD_GROUPS // period))
    return period * per_period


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
                 accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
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


def _row_norm_bwd_decomp(*operands: jax.Array, kind: str, residual: str, gate_form: str,
                         gate_activation: str, has_weight: bool, has_bias: bool,
                         weight_offset: bool, after_cast: bool, inverse_rounded: bool,
                         weight_first: bool, weight_period: int, inject_group_size: int,
                         has_stream_cotangent: bool, accurate: bool, uses_pdl: bool,
                         eps: float, epilogue_hook: str | None = None) -> tuple[jax.Array, ...]:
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

    u = dy_norm * wf
    inv_cols = jnp.float32(1.0 / cols)
    dot_u_c = jnp.sum(u * centered, axis=-1, keepdims=True)
    if is_ln:
        sum_u = jnp.sum(u, axis=-1, keepdims=True)
        deff = ((u - sum_u * inv_cols) * mult[:, None]
                - centered * (dot_u_c * inv_cols * (inv * inv * mult)[:, None]))
    else:
        deff = u * mult[:, None] - centered * (dot_u_c * inv_cols * (inv * inv * mult)[:, None])

    if has_gate and gate is not None and gate_first and ga is not None and gs is not None:
        dgate_out = (deff * xf * gs).astype(gate.dtype)
        dx_f = deff * ga
    else:
        dx_f = deff

    if ds is not None:
        dx_f = dx_f + ds.astype(jnp.float32)

    rets: list[jax.Array] = [dx_f.astype(io_dtype)]
    if dgate_out is not None:
        rets.append(dgate_out)
    if has_inject and branch is not None:
        br = (branch[jnp.arange(rows, dtype=jnp.int32) // inject_group_size]
              if inject_group_size > 1 else branch)
        rets.append(jnp.sum(dx_f * br.astype(jnp.float32), axis=-1))

    groups = _norm_bwd_groups(rows, weight_period)
    if dw_row is not None:
        rets.append(_strided_partial_sum(dw_row, groups, weight_period))
    if db_row is not None:
        rets.append(_strided_partial_sum(db_row, groups, weight_period))
    return tuple(rets)


def row_norm_bwd(x: jax.Array, dy: jax.Array, stat0: jax.Array, *, stat1: jax.Array | None = None,
                 weight: jax.Array | None = None, gate: jax.Array | None = None,
                 d_stream: jax.Array | None = None, branch: jax.Array | None = None,
                 kind: str = "rmsnorm", residual: str = "none", gate_form: str = "none",
                 gate_activation: str = "silu", has_bias: bool = False,
                 weight_offset: bool = False, after_cast: bool = False,
                 inverse_rounded: bool = False, weight_first: bool = False, weight_period: int = 1,
                 inject_group_size: int = 1, epilogue_hook: str | None = None, eps: float = 1e-6,
                 accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.row_norm_bwd` over 2D `[R, C]` rows: the output's cotangent `dy` in the output's dtype,
    taken back through an activation's slope program (`epilogue_hook`) where the forward applied one."""
    ops = [a for a in (x, dy, stat0, stat1, weight, gate, d_stream, branch) if a is not None]
    return _emit(
        "rime.row_norm_bwd", _row_norm_bwd_decomp, *ops,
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
               out_dtype: DTypeLike | None = None, accurate: bool = False,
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
           accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.swiglu` (`layout='apart'|'packed'`, forward or backward): apart, a gate and up of any two
    of fp32, bf16 and fp16, their product in the dtype they promote to and each gradient in its operand's."""
    return _emit("rime.swiglu", _swiglu_decomp, *operands, layout=layout, backward=backward,
                 accurate=accurate, uses_pdl=uses_pdl)


def _mhc_collapsed_norm_decomp(*operands: jax.Array, streams: int, backward: bool,
                               has_weight: bool, weight_offset: bool, after_cast: bool,
                               has_read_cotangent: bool, eps: float, accurate: bool,
                               uses_pdl: bool) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    st, pre = operands[0], operands[1]
    io_dtype = st.dtype
    rows, sd = st.shape
    cols = sd // streams
    st_3d = st.reshape(rows, streams, cols).astype(jnp.float32)
    pref = pre.astype(jnp.float32)
    if not backward:
        w = operands[2] if has_weight else None
        read_f = jnp.einsum("rsd,rs->rd", st_3d, pref)
        read_io = read_f.astype(io_dtype)
        rf = read_io.astype(jnp.float32)
        msq = jnp.mean(rf * rf, axis=-1) + jnp.float32(eps)
        inv = lax.rsqrt(msq)
        normed_out = rf * inv[:, None]
        if after_cast:
            normed_out = normed_out.astype(io_dtype).astype(jnp.float32)
        if w is not None:
            wf = w.astype(jnp.float32)
            if weight_offset:
                wf = (wf + jnp.float32(1.0)).astype(io_dtype).astype(jnp.float32)
            normed_out = normed_out * wf[None, :]
        return normed_out.astype(io_dtype), read_io, msq

    dy, msq = operands[2], operands[3]
    (w, dread_in), _ = _take_optional(operands, 4, has_weight, has_read_cotangent)

    read_f = jnp.einsum("rsd,rs->rd", st_3d, pref).astype(io_dtype).astype(jnp.float32)
    inv = lax.rsqrt(msq)
    normed = read_f * inv[:, None]
    normed_w = normed.astype(io_dtype).astype(jnp.float32) if after_cast else normed
    dyf = dy.astype(jnp.float32)
    if w is not None:
        wf = w.astype(jnp.float32)
        if weight_offset:
            wf = (wf + jnp.float32(1.0)).astype(io_dtype).astype(jnp.float32)
        u = dyf * wf[None, :]
    else:
        u = dyf
    inv_cols = jnp.float32(1.0 / cols)
    dot_u_r = jnp.sum(u * read_f, axis=-1, keepdims=True)
    dread_f = u * inv[:, None] - read_f * (dot_u_r * inv_cols * (inv * inv * inv)[:, None])
    if dread_in is not None:
        dread_f = dread_f + dread_in.astype(jnp.float32)
    dstreams = (dread_f[:, None, :] * pref[:, :, None]).astype(io_dtype).reshape(rows, sd)
    dpre = jnp.einsum("rd,rsd->rs", dread_f, st_3d)
    rets: list[jax.Array] = [dstreams, dpre]
    if w is not None:
        groups = _norm_bwd_groups(rows, 1)
        rets.append(_strided_partial_sum(dyf * normed_w, groups, 1))
    return tuple(rets)


def mhc_collapsed_norm(streams_in: jax.Array, pre: jax.Array, *rest: jax.Array,
                       streams: int, backward: bool = False,
                       has_weight: bool = True, weight_offset: bool = False,
                       after_cast: bool = False, has_read_cotangent: bool = False,
                       eps: float = 1e-6, accurate: bool = False,
                       uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.mhc_collapsed_norm` (forward or backward)."""
    return _emit(
        "rime.mhc_collapsed_norm", _mhc_collapsed_norm_decomp, streams_in, pre, *rest,
        streams=streams, backward=backward, has_weight=has_weight, weight_offset=weight_offset,
        after_cast=after_cast, has_read_cotangent=has_read_cotangent, eps=float(eps),
        accurate=accurate, uses_pdl=uses_pdl,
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
             eps: float = 1e-6, accurate: bool = False, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.sinkhorn` over `[R, H*H]` flattened square matrices."""
    return _emit("rime.sinkhorn", _sinkhorn_decomp, *operands, dim=dim, iters=iters,
                 backward=backward, eps=float(eps), accurate=accurate, uses_pdl=uses_pdl)


def _mixed_sources_decomp(*operands: jax.Array, kind: str, sources: int, scaled: bool,
                          has_known: bool, has_valid: bool, shifted: bool, eps: float,
                          accurate: bool, uses_pdl: bool) -> jax.Array:
    """`rime.mixed_sources` as Dew's depth read computes it (`mixed_sources.portable_departure`'s shares and
    departure) over its operands in Rime's order: the sources `[R, n * D]`, the query `[R, D]`, the starts
    `[n]`, an anchored read's bias `[R, n * D]` (each source's `[R, D]`), the known scores `[R, n]` added to
    each source's, the valid sources `[n]` (> 0) and a shifted read's state `[R, D]`. Each source's score its
    RMS-normed rows' product with the query (over `sqrt(D)` where `scaled`), its share their softmax (`n`
    times it, anchored), the read the sources' departure from their starts, `sum (share (start + bias) -
    start) v`: f32, or the state plus it in the state's dtype."""
    from dew.nn.kernels.mixed_sources import _portable_departure_from_shares, _portable_shares

    del accurate, uses_pdl
    vals, query, starts = operands[:3]
    anchored = kind == "anchored"
    (bias, known, valid, state), _ = _take_optional(operands, 3, anchored, has_known, has_valid, shifted)
    rows, width = vals.shape[0], vals.shape[1] // sources
    held = list(jnp.moveaxis(vals.reshape(rows, sources, width).astype(jnp.float32), 1, 0))
    bias = None if bias is None else bias.reshape(rows, sources, width)

    def own(table: jax.Array) -> jax.Array:  # a row's own query, known scores and bias: no table mixes them
        return table.astype(jnp.float32)

    shares = _portable_shares(held, query.astype(jnp.float32), own, anchored=anchored, known=known,
                              valid=valid, norm_eps=eps, scaled=scaled)
    departed = _portable_departure_from_shares(held, list(starts.astype(jnp.float32)), shares, own, bias=bias)
    return departed if state is None else (state.astype(jnp.float32) + departed).astype(state.dtype)


def mixed_sources(values: jax.Array, queries: jax.Array, starts: jax.Array, *, sources: int,
                  bias: jax.Array | None = None, known: jax.Array | None = None,
                  valid: jax.Array | None = None, state: jax.Array | None = None, scaled: bool = False,
                  eps: float = 1e-6, accurate: bool = False, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.mixed_sources` (`_mixed_sources_decomp`'s read): anchored where a `bias` `[R, n, D]` is
    given, else a mixture; shifted onto `state` where given."""
    flat = None if bias is None else bias.reshape(bias.shape[0], -1)  # Rime's `[R, n * D]`
    present = [each for each in (flat, known, valid, state) if each is not None]
    return _emit(
        "rime.mixed_sources", _mixed_sources_decomp, values, queries, starts, *present,
        kind="anchored" if bias is not None else "mixture", sources=sources, scaled=scaled,
        has_known=known is not None, has_valid=valid is not None, shifted=state is not None,
        eps=float(eps), accurate=accurate, uses_pdl=uses_pdl,
    )


def _tile_scales_32x4(scales: jax.Array) -> jax.Array:
    if scales.ndim == 3:
        bsz, rows, kblocks = scales.shape
        return (scales.reshape(bsz, rows // 128, 4, 32, kblocks // 4, 4)
                .transpose(0, 1, 4, 3, 2, 5).reshape(bsz, rows // 128, kblocks // 4, 512))
    rows, kblocks = scales.shape
    return (scales.reshape(rows // 128, 4, 32, kblocks // 4, 4)
            .transpose(0, 3, 2, 1, 4).reshape(rows // 128, kblocks // 4, 32, 16))


def _e2m1_pack_f32(scaled: jax.Array) -> jax.Array:
    """Nearest-even E2M1 quantization packed 2 nibbles per uint8 (low nibble = even col)."""
    abs_v = jnp.minimum(jnp.abs(scaled), jnp.float32(6.0))
    sign = ((lax.bitcast_convert_type(scaled, jnp.uint32) >> jnp.uint32(28))
            & jnp.uint32(8)).astype(jnp.uint8)
    mag = (
        (abs_v > jnp.float32(0.25)).astype(jnp.uint8) + (abs_v >= jnp.float32(0.75)).astype(jnp.uint8)
        + (abs_v > jnp.float32(1.25)).astype(jnp.uint8) + (abs_v >= jnp.float32(1.75)).astype(jnp.uint8)
        + (abs_v > jnp.float32(2.5)).astype(jnp.uint8) + (abs_v >= jnp.float32(3.5)).astype(jnp.uint8)
        + (abs_v > jnp.float32(5.0)).astype(jnp.uint8)
    )
    nibbles = sign | mag
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << jnp.uint8(4))


def _quantize_blocks_f32(src: jax.Array, *, format: str, tensor_scale: jax.Array | float | None,
                         tiled_scales: bool) -> tuple[jax.Array, jax.Array]:
    lead, cols = src.shape[:-1], src.shape[-1]
    if format == "mxfp8":
        blocks = src.reshape(*lead, cols // 32, 32)
        peak = jnp.max(jnp.abs(blocks), axis=-1)
        u32 = lax.bitcast_convert_type(peak, jnp.uint32)
        raw_exp = ((u32 >> jnp.uint32(23)) & jnp.uint32(0xFF)).astype(jnp.int32)
        is_nonfinite, is_zero = ~jnp.isfinite(peak), peak == jnp.float32(0.0)
        e8m0 = jnp.where(
            is_nonfinite, jnp.uint8(0xFF),
            jnp.where(is_zero, jnp.uint8(0), jnp.clip(raw_exp - 8, 0, 254).astype(jnp.uint8)),
        )
        inv_scale_f = lax.bitcast_convert_type(
            (jnp.uint32(254) - jnp.minimum(e8m0.astype(jnp.uint32), jnp.uint32(254))) << jnp.uint32(23),
            jnp.float32,
        )
        # Preserve signed -0.0 (0x80) on zero and negative-subnormal blocks via exact power-of-two multiply.
        scaled = jnp.where(is_nonfinite[..., None], blocks, blocks * inv_scale_f[..., None])
        codes = jnp.clip(
            scaled, jnp.float32(-448.0), jnp.float32(448.0),
        ).astype(jnp.float8_e4m3fn).reshape(*lead, cols)
        return codes, (_tile_scales_32x4(e8m0) if tiled_scales else e8m0)
    if format == "nvfp4":
        assert tensor_scale is not None
        ts = jnp.asarray(tensor_scale, dtype=jnp.float32).reshape(())
        blocks = src.reshape(*lead, cols // 16, 16)
        peak = jnp.max(jnp.abs(blocks), axis=-1)
        cand = jnp.clip(
            peak / (jnp.float32(6.0) * ts), jnp.float32(0.0), jnp.float32(448.0),
        ).astype(jnp.float8_e4m3fn)
        eff = cand.astype(jnp.float32) * ts
        safe_eff = jnp.where(eff == jnp.float32(0.0), jnp.float32(1.0), eff)
        scaled = jnp.where(
            (eff == jnp.float32(0.0))[..., None], jnp.float32(0.0), blocks / safe_eff[..., None],
        )
        codes = _e2m1_pack_f32(scaled.reshape(*lead, cols))
        return codes, (_tile_scales_32x4(cand) if tiled_scales else cand)
    raise ValueError(f"Unsupported block_quantize format: {format!r}")


def _block_quantize_decomp(*operands: jax.Array, format: str, tensor_scale: float | None = None,
                           transpose: bool, tiled_scales: bool, fused_gated_swiglu: bool,
                           keep_activation: bool, accurate: bool, uses_pdl: bool,
                           dual_orientation: bool = False, tiled_scales_col: bool = False,
                           batched: bool = False, has_live: bool = False,
                           rounded_to: str | None = None,
                           dynamic_tensor_scale: bool = False) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl, batched
    x = operands[0]
    (live, ts_buf), _ = _take_optional(operands, 1, has_live, dynamic_tensor_scale)
    ts_eff: jax.Array | float | None = ts_buf if ts_buf is not None else tensor_scale
    io_dtype = x.dtype
    xf = x.astype(jnp.float32)
    if live is not None:
        r_idx = jnp.arange(xf.shape[-2], dtype=jnp.int32)
        mask = r_idx < jnp.maximum(live.reshape(()).astype(jnp.int32), jnp.int32(0))
        xf = jnp.where(mask[:, None] if xf.ndim == 2 else mask[None, :, None], xf, jnp.float32(0.0))
    if rounded_to is not None:
        xf = xf.astype(_dtype_from_tag(rounded_to)).astype(jnp.float32)
    if dual_orientation:
        codes_r, scales_r = _quantize_blocks_f32(
            xf, format=format, tensor_scale=ts_eff, tiled_scales=tiled_scales,
        )
        codes_c, scales_c = _quantize_blocks_f32(jnp.swapaxes(xf, -2, -1), format=format,
                                                 tensor_scale=ts_eff, tiled_scales=tiled_scales_col)
        return codes_r, scales_r, codes_c, scales_c
    kept_act: jax.Array | None = None
    if fused_gated_swiglu:
        half = xf.shape[-1] // 2
        g, u = xf[..., :half], xf[..., half:]
        act_f = (_silu_f32(g).astype(io_dtype).astype(jnp.float32) * u).astype(io_dtype)
        kept_act = act_f if keep_activation else None
        src = act_f.astype(jnp.float32)
    else:
        src = xf
    if transpose:
        src = jnp.swapaxes(src, -2, -1)
    codes, scales = _quantize_blocks_f32(src, format=format, tensor_scale=ts_eff, tiled_scales=tiled_scales)
    return (codes, scales, kept_act) if kept_act is not None else (codes, scales)


def block_quantize(x: jax.Array, *, format: str = "mxfp8", tensor_scale: float | None = None,
                   transpose: bool = False, tiled_scales: bool = False,
                   dual_orientation: bool = False, tiled_scales_col: bool = False,
                   live: jax.Array | None = None, rounded_to: jnp.dtype | str | None = None,
                   tensor_scale_buf: jax.Array | None = None,
                   fused_gated_swiglu: bool = False, keep_activation: bool = False,
                   accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.block_quantize` (`format='mxfp8'|'nvfp4'`, 2D/3D, single or dual orientation)."""
    ops: list[jax.Array] = [x]
    if live is not None:
        ops.append(jnp.asarray(live, dtype=jnp.int32).reshape(1))
    if tensor_scale_buf is not None:
        ops.append(jnp.asarray(tensor_scale_buf, dtype=jnp.float32).reshape(1))
    rt_tag = (rounded_to if isinstance(rounded_to, str)
              else (_dtype_tag(rounded_to) if rounded_to is not None else None))
    return _emit(
        "rime.block_quantize", _block_quantize_decomp, *ops, format=format,
        tensor_scale=float(tensor_scale) if (tensor_scale is not None and tensor_scale_buf is None) else None,
        transpose=transpose, tiled_scales=tiled_scales,
        dual_orientation=True if dual_orientation else None,
        tiled_scales_col=True if tiled_scales_col else None,
        batched=True if x.ndim == 3 else None,
        has_live=True if live is not None else None, rounded_to=rt_tag,
        dynamic_tensor_scale=True if tensor_scale_buf is not None else None,
        fused_gated_swiglu=fused_gated_swiglu, keep_activation=keep_activation,
        accurate=accurate, uses_pdl=uses_pdl)


def _router_decomp(logits: jax.Array, *, top_k: int, renormalize: bool, emit_counts: bool,
                   accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    lf = logits.astype(jnp.float32)
    scores = jax.nn.softmax(lf, axis=-1)
    _, indices = lax.top_k(_f32_order_keys(scores), top_k)
    if renormalize:
        chosen_logits = jnp.take_along_axis(lf, indices, axis=-1)
        weights = jax.nn.softmax(chosen_logits, axis=-1)
    else:
        weights = jnp.take_along_axis(scores, indices, axis=-1)
    indices_i32 = indices.astype(jnp.int32)
    if emit_counts:
        counts = jnp.zeros((logits.shape[1],), dtype=jnp.int32).at[indices_i32.reshape(-1)].add(jnp.int32(1))
        return weights, indices_i32, scores, counts
    return weights, indices_i32, scores


def router(logits: jax.Array, *, top_k: int, renormalize: bool, emit_counts: bool = False,
           accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.router` over `[T, E]` float32 gate logits."""
    return _emit("rime.router", _router_decomp, logits, top_k=top_k, renormalize=renormalize,
                 emit_counts=emit_counts, accurate=accurate, uses_pdl=uses_pdl)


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
                                uses_pdl: bool, threads_per_block: int) -> CompositeOut:
    del uses_pdl
    tile = (threads_per_block if threads_per_block > 0 else DEFAULT_SCAN_THREADS) * 4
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

    rows, seq = b.shape
    num_tiles = (seq + tile - 1) // tile
    tile_w = seq if num_tiles == 1 else tile
    pad = num_tiles * tile_w - seq

    def tile_in(x: jax.Array, fill: float) -> jax.Array:
        if reverse:
            x = jnp.flip(x, axis=-1)
        if pad:
            x = jnp.pad(x, ((0, 0), (0, pad)), constant_values=jnp.float32(fill))
        return x.reshape(rows, num_tiles, tile_w)

    def untile_out(x: jax.Array) -> jax.Array:
        flat = x.reshape(rows, num_tiles * tile_w)[:, :seq]
        return jnp.flip(flat, axis=-1) if reverse else flat

    if is_affine:
        assert a is not None
        ap = tile_in(a, 1.0)
        bp = tile_in(b, 0.0)

        def assoc_affine(lhs: tuple[jax.Array, jax.Array],
                         rhs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            la, lb = lhs
            ra, rb = rhs
            return la * ra, ra * lb + rb

        inc_a, inc_b = lax.associative_scan(assoc_affine, (ap, bp), axis=-1)
        tot_a = inc_a[:, :, -1]
        tot_b = inc_b[:, :, -1]
        if carry_a is not None and carry_b is not None:
            tot_a, tot_b = assoc_affine((carry_a, carry_b), (tot_a, tot_b))
        if exclusive:
            out_a = jnp.concatenate([jnp.ones((rows, num_tiles, 1), jnp.float32), inc_a[:, :, :-1]], axis=-1)
            out_b = jnp.concatenate([jnp.zeros((rows, num_tiles, 1), jnp.float32), inc_b[:, :, :-1]], axis=-1)
        else:
            out_a, out_b = inc_a, inc_b
        if carry_a is not None and carry_b is not None:
            out_a, out_b = assoc_affine((carry_a[:, :, None], carry_b[:, :, None]), (out_a, out_b))
        out_a = untile_out(out_a)
        out_b = untile_out(out_b)
        return (out_a, out_b, tot_a, tot_b) if emit_chunk_totals else (out_a, out_b)

    pad_val = 0.0 if op == "add" else (1.0 if op == "mul" else -jnp.inf)
    bp = tile_in(b, pad_val)
    inc = lax.associative_scan(functools.partial(_scan_combine_scalar, op), bp, axis=-1)
    totals = inc[:, :, -1]
    if carry_b is not None:
        totals = _scan_combine_scalar(op, carry_b, totals)
    if exclusive:
        ident = _scan_identity_scalar(op, (rows, num_tiles, 1))
        out = jnp.concatenate([ident, inc[:, :, :-1]], axis=-1)
    else:
        out = inc
    if carry_b is not None:
        out = _scan_combine_scalar(op, carry_b[:, :, None], out)
    out = untile_out(out)
    return (out, totals) if emit_chunk_totals else out


def chunked_prefix_scan(first: jax.Array, *rest: jax.Array, op: str = "add",
                        exclusive: bool = False, reverse: bool = False,
                        emit_chunk_totals: bool = False, has_carry_in: bool = False,
                        uses_pdl: bool = False,
                        threads_per_block: int = DEFAULT_SCAN_THREADS) -> CompositeOut:
    """Emit `rime.chunked_prefix_scan` (`op='add'|'mul'|'logsumexp'|'affine'`)."""
    return _emit(
        "rime.chunked_prefix_scan", _chunked_prefix_scan_decomp, first, *rest,
        op=op, exclusive=exclusive, reverse=reverse, emit_chunk_totals=emit_chunk_totals,
        has_carry_in=has_carry_in, uses_pdl=uses_pdl, threads_per_block=threads_per_block,
    )


_UNARY_CHAIN_OPS: dict[str, Callable[[jax.Array], jax.Array]] = {
    "silu": _silu_f32,
    "gelu": _gelu_tanh_f32,
    "sigmoid": _logistic_f32,
    "relu": lambda t: jnp.maximum(t, jnp.float32(0.0)),
    "relu_sq": lambda t: jnp.square(jnp.maximum(t, jnp.float32(0.0))),
    "tanh": jnp.tanh,
    "exp": jnp.exp,
    "rsqrt": lax.rsqrt,
    "neg": lambda t: -t,
    "abs": jnp.abs,
    "square": jnp.square,
}


def _apply_chain_ops(cur: jax.Array, ops_spec: str, sides: list[jax.Array],
                     aux_outs: dict[int, jax.Array], io_dtype: jnp.dtype,
                     pre_val: jax.Array | None = None, red_val: jax.Array | None = None) -> jax.Array:
    if not ops_spec:
        return cur
    for raw in ops_spec.split(";"):
        token = raw.strip()
        if not token:
            continue
        name, _, arg = token.partition(":")
        if (unary := _UNARY_CHAIN_OPS.get(name)) is not None:
            cur = unary(cur)
        elif name == "add_side":
            cur = cur + sides[int(arg)].astype(jnp.float32)
        elif name == "mul_side":
            cur = cur * sides[int(arg)].astype(jnp.float32)
        elif name == "sub_side":
            cur = cur - sides[int(arg)].astype(jnp.float32)
        elif name == "tee_aux_out":
            aux_outs[int(arg)] = cur.astype(io_dtype)
        elif name == "scale_const":
            cur = cur * jnp.float32(float(arg))
        elif name == "add_const":
            cur = cur + jnp.float32(float(arg))
        elif name == "clamp":
            lo_s, hi_s = arg.split(",")
            cur = jnp.clip(cur, jnp.float32(float(lo_s)), jnp.float32(float(hi_s)))
        elif name == "pre_sub_red":
            assert pre_val is not None and red_val is not None
            cur = pre_val - red_val
        elif name == "pre_div_red":
            assert pre_val is not None and red_val is not None
            cur = pre_val / red_val
        else:
            raise ValueError(f"Unsupported row_chain op: {token!r}")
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
              weight_offset: bool = False, eps: float = 1e-6, accurate: bool = False,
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
              accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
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
