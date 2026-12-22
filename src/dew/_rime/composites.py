"""StableHLO `rime.*` composite emitters with exact portable JAX decompositions.

Each function emits a `stablehlo.composite` op (`version=1`) via `jax.lax.composite`
whose name, operand order, result order, and attribute types match `librime_xla.a`
(`rime-xla/src/stage4_{rows,families,gemm,attention,recurrence}.rs`) and
`RimeCompositeRewriter` (`rime_composite_rewriter.cc`).

On GPU builds carrying `@rime_xla`, XLA rewrites each admitted `rime.*` composite into
a native `CustomKernelThunk` (with TMA, PDL, and cluster launches). On CPU, TPU, or
declined shapes, XLA inlines the exact portable decomposition body.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable

import jax
import jax.core
import jax.numpy as jnp
from jax import lax

type CompositeOut = jax.Array | tuple[jax.Array, ...]

COMPOSITE_VERSION: int = 1
DEFAULT_SCAN_THREADS: int = 256
SCAN_TILE_ELEMS: int = DEFAULT_SCAN_THREADS * 4
DEFAULT_NORM_BWD_GROUPS: int = 128

COMPOSITE_NAMES: frozenset[str] = frozenset({
    "rime.row_norm_fwd",
    "rime.row_norm_bwd",
    "rime.swiglu",
    "rime.mhc_collapsed_norm",
    "rime.mhc_stream_mix",
    "rime.sinkhorn",
    "rime.mixed_sources",
    "rime.block_quantize",
    "rime.router",
    "rime.gather_row",
    "rime.top_k_mask",
    "rime.chunked_prefix_scan",
    "rime.row_chain",
    "rime.reduction",
    "rime.gemm_bf16_leaf",
    "rime.gemm",
    "rime.grouped_gmm",
    "rime.grouped_tgmm",
    "rime.splitk_gemv",
    "rime.splitk_gemv_merge",
    "rime.linear_ce",
    "rime.linear_ce_merge",
    "rime.attention",
    "rime.attention_decode_direct",
    "rime.attention_decode_split_kv",
    "rime.attention_decode_merge",
    "rime.qsa_attention_fwd",
    "rime.qsa_attention_bwd",
    "rime.recurrence",
    "rime.recurrence_step",
    "rime.recurrence_step_pool",
    "rime.recurrence_bwd",
    "rime.recurrence_chunk_bwd_dq_dh",
    "rime.recurrence_chunk_bwd_wy_key",
    "rime.depthwise_conv1d_fwd",
    "rime.depthwise_conv1d_bwd",
})
"""All 36 `rime.*` StableHLO composite names lowered by `librime_xla.a`."""


type AttrInput = bool | int | float | str | tuple[int, ...] | list[int] | None


def _normalize_attr(value: AttrInput) -> bool | int | float | str | tuple[int, ...] | None:
    """Coerce a Python attribute value to an MLIR-supported `ParseCompositeAttrs` type."""
    if value is None:
        return None
    if isinstance(value, bool):
        return bool(value)
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value)
    if isinstance(value, str):
        return str(value)
    if isinstance(value, (tuple, list)):
        return tuple(int(v) for v in value)
    raise TypeError(f"Unsupported Rime composite attribute type: {type(value).__name__}")


_FALLBACK_TRACERS: frozenset[str] = frozenset({"JVPTracer", "LinearizeTracer"})


def _emit[T](name: str, decomposition: Callable[..., T], *args: jax.Array, **attrs: AttrInput) -> T:
    """Emit a version-1 `stablehlo.composite` op with normalized attributes."""
    clean = {k: v for k, raw in attrs.items() if (v := _normalize_attr(raw)) is not None}
    if any(isinstance(a, jax.core.Tracer) and type(a).__name__ in _FALLBACK_TRACERS for a in args):
        return decomposition(*args, **clean)
    return lax.composite(decomposition, name=name, version=COMPOSITE_VERSION)(*args, **clean)


def _take_optional(
    operands: tuple[jax.Array, ...], start: int, *present: bool,
) -> tuple[tuple[jax.Array | None, ...], int]:
    """Pull optional positional operands in order starting at `start`."""
    cursor = start
    taken: list[jax.Array | None] = []
    for is_present in present:
        if is_present:
            taken.append(operands[cursor])
            cursor += 1
        else:
            taken.append(None)
    return tuple(taken), cursor


def _f32_order_keys(values: jax.Array) -> jax.Array:
    """IEEE-754 order-preserving int32 keys: NaN > +inf > finite > -inf, -0.0 == +0.0."""
    sf = values.astype(jnp.float32)
    norm = jnp.where(
        sf == jnp.float32(0.0), jnp.float32(0.0),
        jnp.where(jnp.isnan(sf), jnp.float32(jnp.nan), sf),
    )
    bits = lax.bitcast_convert_type(norm, jnp.int32)
    return bits ^ (lax.shift_right_arithmetic(bits, jnp.int32(31)) & jnp.int32(0x7FFFFFFF))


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


def _logistic_f32(x: jax.Array) -> jax.Array:
    """Logistic sigmoid in float32 without `jax.nn.sigmoid`."""
    return jnp.reciprocal(jnp.float32(1.0) + jnp.exp(-x))


def _silu_f32(x: jax.Array) -> jax.Array:
    return x * _logistic_f32(x)


def _gelu_tanh_f32(x: jax.Array) -> jax.Array:
    k = jnp.float32(math.sqrt(2.0 / math.pi))
    return jnp.float32(0.5) * x * (jnp.float32(1.0) + jnp.tanh(k * (x + jnp.float32(0.044715) * x * x * x)))


def _is_swiglu_epilogue(epilogue: str) -> bool:
    return epilogue in ("swiglu", "swiglu_packed")


def _is_geglu_epilogue(epilogue: str) -> bool:
    return epilogue in ("geglu", "geglu_packed")


def _has_bias_epilogue(epilogue: str) -> bool:
    return epilogue in ("bias", "bias_residual", "bias_residual_add")


def _has_residual_epilogue(epilogue: str) -> bool:
    return epilogue in ("residual", "residual_add", "bias_residual", "bias_residual_add")


def _apply_gemm_epilogue_f32(acc: jax.Array, epilogue: str, bias: jax.Array | None,
                             residual: jax.Array | None, out_dtype: jnp.dtype,
                             round_pre_act: bool = False) -> jax.Array:
    """Apply Stage 4 GEMM/GEMV epilogue in f32 (before final cast or block-quant)."""
    y = acc.astype(jnp.float32)
    if _is_swiglu_epilogue(epilogue):
        half = y.shape[-1] // 2
        gate, up = y[..., :half], y[..., half:]
        if round_pre_act:
            gate = gate.astype(out_dtype).astype(jnp.float32)
            up = up.astype(out_dtype).astype(jnp.float32)
            act = _silu_f32(gate).astype(out_dtype).astype(jnp.float32)
            y = act * up
        else:
            y = _silu_f32(gate) * up
    elif _is_geglu_epilogue(epilogue):
        half = y.shape[-1] // 2
        gate, up = y[..., :half], y[..., half:]
        if round_pre_act:
            gate = gate.astype(out_dtype).astype(jnp.float32)
            up = up.astype(out_dtype).astype(jnp.float32)
            act = _gelu_tanh_f32(gate).astype(out_dtype).astype(jnp.float32)
            y = act * up
        else:
            y = _gelu_tanh_f32(gate) * up
    else:
        if bias is not None:
            y = y + bias.astype(jnp.float32)
        if epilogue == "silu":
            y = _silu_f32(y)
        elif epilogue == "gelu":
            y = _gelu_tanh_f32(y)
        elif epilogue in ("relu_sq", "relusq"):
            r = jnp.maximum(y, jnp.float32(0.0))
            y = r * r
        elif epilogue in (
            "bias", "bias_residual", "bias_residual_add",
            "residual", "residual_add", "plain", "none",
        ):
            pass
        else:
            raise ValueError(f"Unsupported GEMM epilogue: {epilogue!r}")
    if residual is not None:
        y = y + residual.astype(jnp.float32)
    return y


def _apply_gemm_epilogue(acc: jax.Array, epilogue: str, bias: jax.Array | None,
                         residual: jax.Array | None, out_dtype: jnp.dtype,
                         round_pre_act: bool = False) -> jax.Array:
    return _apply_gemm_epilogue_f32(acc, epilogue, bias, residual, out_dtype, round_pre_act).astype(out_dtype)


def _dtype_tag(dtype: jnp.dtype) -> str:
    dt = jnp.dtype(dtype)
    if dt == jnp.bfloat16:
        return "bf16"
    if dt == jnp.float16:
        return "f16"
    if dt == jnp.float32:
        return "f32"
    if dt == jnp.float8_e4m3fn:
        return "f8_e4m3fn"
    if dt == jnp.uint8:
        return "u8"
    raise ValueError(f"Unsupported Rime dtype tag for {dt}")


def _dtype_from_tag(tag: str) -> jnp.dtype:
    table = {
        "bf16": jnp.bfloat16,
        "f16": jnp.float16,
        "f32": jnp.float32,
        "f8_e4m3fn": jnp.float8_e4m3fn,
        "mxfp8": jnp.float8_e4m3fn,
        "u8": jnp.uint8,
        "nvfp4": jnp.uint8,
    }
    if tag not in table:
        raise ValueError(f"Unsupported Rime dtype tag: {tag!r}")
    return jnp.dtype(table[tag])


def _norm_weight_f32(w: jax.Array, rows: int, weight_period: int, weight_offset: bool,
                     io_dtype: jnp.dtype) -> jax.Array:
    wf = w.astype(jnp.float32)
    if weight_offset:
        wf = (wf + jnp.float32(1.0)).astype(io_dtype).astype(jnp.float32)
    if weight_period > 1:
        period_row = jnp.arange(rows, dtype=jnp.int32) % weight_period
        return wf[period_row]
    return wf[None, :]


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


def _apply_attention_mask(scores: jax.Array, mask: str, window_size: int,
                          q_pos: jax.Array, k_pos: jax.Array) -> jax.Array:
    if mask == "full":
        return scores
    if mask == "causal":
        allowed = k_pos <= q_pos
    elif mask == "sliding_window":
        allowed = (k_pos <= q_pos) & (k_pos > q_pos - window_size)
    else:
        raise ValueError(f"Unsupported attention mask: {mask!r}")
    return jnp.where(allowed, scores, jnp.float32(-jnp.inf))


# ---------------------------------------------------------------------------
# 1. Rows & Pointwise (13 composites)
# ---------------------------------------------------------------------------

def _row_norm_fwd_decomp(*operands: jax.Array, kind: str, residual: str, gate_form: str,
                         gate_activation: str, epilogue: str, has_weight: bool, has_bias: bool,
                         weight_offset: bool, after_cast: bool, inverse_rounded: bool,
                         weight_first: bool, weight_period: int, inject_group_size: int,
                         accurate: bool, uses_pdl: bool, eps: float) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    x = operands[0]
    has_stream, has_inject, has_gate = residual != "none", residual == "injected", gate_form != "none"
    (w, b, branch, inject, gate), _ = _take_optional(
        operands, 1, has_weight, has_bias, has_stream, has_inject, has_gate)

    io_dtype = x.dtype
    rows = x.shape[0]
    xf = x.astype(jnp.float32)
    stream_out: jax.Array | None = None
    if has_stream and branch is not None:
        if has_inject and inject is not None:
            br = (branch[jnp.arange(rows, dtype=jnp.int32) // inject_group_size]
                  if inject_group_size > 1 else branch)
            xf = xf + br.astype(jnp.float32) * inject.astype(jnp.float32)[:, None]
        else:
            xf = xf + branch.astype(jnp.float32)
        stream_out = xf.astype(io_dtype)
        xf = stream_out.astype(jnp.float32)

    gate_first = gate_form in ("gate_first", "gate_first_rounded")
    gate_rounded = gate_form in ("gate_after_rounded", "gate_first_rounded")
    if has_gate and gate is not None and gate_first:
        ga = _apply_gate_f32(gate.astype(jnp.float32), gate_activation)
        xf = xf * ga
        if gate_rounded:
            xf = xf.astype(io_dtype).astype(jnp.float32)

    if kind == "layernorm":
        mean = jnp.mean(xf, axis=-1)
        centered = xf - mean[:, None]
        var = jnp.mean(centered * centered, axis=-1)
        msq = var + jnp.float32(eps)
        inv = lax.rsqrt(msq)
        normed = centered
    else:
        mean = None
        msq = jnp.mean(xf * xf, axis=-1) + jnp.float32(eps)
        inv = lax.rsqrt(msq)
        normed = xf

    mult = inv.astype(io_dtype).astype(jnp.float32) if inverse_rounded else inv
    wf = _norm_weight_f32(w, rows, weight_period, weight_offset, io_dtype) if w is not None else None
    bf = _norm_bias_f32(b, rows, weight_period) if b is not None else None

    if weight_first and wf is not None and not after_cast and not gate_rounded:
        out_f32 = (normed * wf) * mult[:, None]
    else:
        out_f32 = normed * mult[:, None]
        if after_cast or gate_rounded:
            out_f32 = out_f32.astype(io_dtype).astype(jnp.float32)
        if wf is not None:
            out_f32 = out_f32 * wf
    if bf is not None:
        out_f32 = out_f32 + bf

    if has_gate and gate is not None and not gate_first:
        ga = _apply_gate_f32(gate.astype(jnp.float32), gate_activation)
        if gate_rounded:
            out_f32 = (out_f32.astype(io_dtype).astype(jnp.float32)
                       * ga.astype(io_dtype).astype(jnp.float32))
        else:
            out_f32 = out_f32 * ga

    rets: list[jax.Array] = []
    if epilogue in ("fp8_e4m3", "row_quantize_fp8_e4m3"):
        peak = jnp.max(jnp.abs(out_f32), axis=-1)
        scale = jnp.maximum(peak / jnp.float32(448.0), jnp.float32(1e-12))
        y = jnp.clip(
            out_f32 / scale[:, None], jnp.float32(-448.0), jnp.float32(448.0),
        ).astype(jnp.float8_e4m3fn)
        rets.append(y)
    else:
        rets.append(out_f32.astype(io_dtype))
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


def row_norm_fwd(x: jax.Array, *, kind: str = "rmsnorm", weight: jax.Array | None = None,
                 bias: jax.Array | None = None, branch: jax.Array | None = None,
                 inject: jax.Array | None = None, gate: jax.Array | None = None,
                 residual: str = "none", gate_form: str = "none", gate_activation: str = "silu",
                 epilogue: str = "plain", weight_offset: bool = False, after_cast: bool = False,
                 inverse_rounded: bool = False, weight_first: bool = False, weight_period: int = 1,
                 inject_group_size: int = 1, eps: float = 1e-6, accurate: bool = False,
                 uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.row_norm_fwd` over 2D `[R, C]` rows."""
    ops = [a for a in (x, weight, bias, branch, inject, gate) if a is not None]
    return _emit(
        "rime.row_norm_fwd", _row_norm_fwd_decomp, *ops,
        kind=kind, residual=residual, gate_form=gate_form, gate_activation=gate_activation,
        epilogue=epilogue, has_weight=weight is not None, has_bias=bias is not None,
        weight_offset=weight_offset, after_cast=after_cast, inverse_rounded=inverse_rounded,
        weight_first=weight_first, weight_period=weight_period, inject_group_size=inject_group_size,
        eps=float(eps), accurate=accurate, uses_pdl=uses_pdl)


def _row_norm_bwd_decomp(*operands: jax.Array, kind: str, residual: str, gate_form: str,
                         gate_activation: str, has_weight: bool, has_bias: bool,
                         weight_offset: bool, after_cast: bool, inverse_rounded: bool,
                         weight_first: bool, weight_period: int, inject_group_size: int,
                         has_stream_cotangent: bool, accurate: bool, uses_pdl: bool,
                         eps: float) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl, eps, weight_first
    x, dy, stat0 = operands[:3]
    is_ln, has_gate, has_inject = kind == "layernorm", gate_form != "none", residual == "injected"
    (stat1, w, gate, ds, branch), _ = _take_optional(
        operands, 3, is_ln, has_weight, has_gate, has_stream_cotangent, has_inject)

    io_dtype = x.dtype
    rows, cols = x.shape
    xf = x.astype(jnp.float32)
    dyf = dy.astype(jnp.float32)
    msq = stat1 if stat1 is not None else stat0
    mean = stat0 if is_ln else jnp.zeros((rows,), dtype=jnp.float32)
    inv = lax.rsqrt(msq)
    mult = inv.astype(io_dtype).astype(jnp.float32) if inverse_rounded else inv
    wf = (_norm_weight_f32(w, rows, weight_period, weight_offset, io_dtype)
          if w is not None else jnp.ones((1, cols), dtype=jnp.float32))

    gate_first = gate_form in ("gate_first", "gate_first_rounded")
    gate_rounded = gate_form in ("gate_after_rounded", "gate_first_rounded")
    dgate_out: jax.Array | None = None

    if has_gate and gate is not None and gate_first:
        ga, gs = _gate_act_and_slope_f32(gate.astype(jnp.float32), gate_activation)
        eff = xf * ga
        if gate_rounded:
            eff = eff.astype(io_dtype).astype(jnp.float32)
    else:
        ga = gs = None
        eff = xf

    centered = eff - mean[:, None] if is_ln else eff
    normed = centered * mult[:, None]
    normed_w = normed.astype(io_dtype).astype(jnp.float32) if (after_cast or gate_rounded) else normed

    if has_gate and gate is not None and not gate_first:
        ga2, gs2 = _gate_act_and_slope_f32(gate.astype(jnp.float32), gate_activation)
        pre_gate = normed_w * wf
        if gate_rounded:
            pre_gate = pre_gate.astype(io_dtype).astype(jnp.float32)
        dgate_out = (dyf * pre_gate * gs2).astype(io_dtype)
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
        dgate_out = (deff * xf * gs).astype(io_dtype)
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
                 inject_group_size: int = 1, eps: float = 1e-6, accurate: bool = False,
                 uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.row_norm_bwd` over 2D `[R, C]` rows."""
    ops = [a for a in (x, dy, stat0, stat1, weight, gate, d_stream, branch) if a is not None]
    return _emit(
        "rime.row_norm_bwd", _row_norm_bwd_decomp, *ops,
        kind=kind, residual=residual, gate_form=gate_form, gate_activation=gate_activation,
        has_weight=weight is not None, has_bias=has_bias, weight_offset=weight_offset,
        after_cast=after_cast, inverse_rounded=inverse_rounded, weight_first=weight_first,
        weight_period=weight_period, inject_group_size=inject_group_size,
        has_stream_cotangent=d_stream is not None, eps=float(eps), accurate=accurate, uses_pdl=uses_pdl)


def _swiglu_decomp(*operands: jax.Array, layout: str, backward: bool, accurate: bool,
                   uses_pdl: bool) -> CompositeOut:
    del uses_pdl
    packed = layout == "packed"
    if packed:
        half = operands[0].shape[-1] // 2
        g, u = operands[0][:, :half], operands[0][:, half:]
    else:
        g, u = operands[0], operands[1]
    io_dtype = g.dtype
    if not backward:
        act = _silu_f32(g.astype(jnp.float32)).astype(io_dtype).astype(jnp.float32)
        return (act * u.astype(jnp.float32)).astype(io_dtype)
    dy = operands[1 if packed else 2].astype(jnp.float32)
    gf, uf = g.astype(jnp.float32), u.astype(jnp.float32)
    act, slope = _gate_act_and_slope_f32(gf, "silu")
    dg = (jnp.where(jnp.abs(uf) > jnp.abs(slope), (dy * slope) * uf, (dy * uf) * slope)
          if accurate else (dy * uf) * slope)
    du = dy * act
    if packed:
        return jnp.concatenate([dg.astype(io_dtype), du.astype(io_dtype)], axis=-1)
    return dg.astype(io_dtype), du.astype(io_dtype)


def swiglu(*operands: jax.Array, layout: str = "apart", backward: bool = False,
           accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.swiglu` (`layout='apart'|'packed'`, forward or backward)."""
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
                           uses_pdl: bool) -> CompositeOut:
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
    dbranch = jnp.sum(rf * x_3d, axis=1).astype(io_dtype)
    return dlanes, dbranch


def mhc_stream_mix(*operands: jax.Array, kind: str = "mhc_residual_mix", streams: int = 4,
                   backward: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.mhc_stream_mix` (`kind='mhc_residual_mix'|'memory_blend'`)."""
    return _emit("rime.mhc_stream_mix", _mhc_stream_mix_decomp, *operands,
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
    del accurate, uses_pdl
    vals, query, starts = operands[:3]
    (known, valid), _ = _take_optional(operands, 3, has_known, has_valid)

    rows, sd = vals.shape
    cols = sd // sources
    vf = vals.reshape(rows, sources, cols).astype(jnp.float32)
    if shifted:
        vf = vf - vf[:, :1, :]
    msq = jnp.mean(vf * vf, axis=-1, keepdims=True) + jnp.float32(eps)
    normed = vf * lax.rsqrt(msq)
    qf = query.astype(jnp.float32)
    scores = jnp.einsum("rsd,rd->rs", normed, qf)
    if scaled:
        scores = scores * jnp.float32(1.0 / math.sqrt(cols))
    scores = scores + starts.astype(jnp.float32)[None, :]
    if known is not None:
        scores = jnp.where(known.astype(jnp.bool_), scores, jnp.float32(-jnp.inf))
    if valid is not None:
        scores = jnp.where(valid.astype(jnp.bool_), scores, jnp.float32(-jnp.inf))
    if kind == "anchored":
        peak = jnp.maximum(jnp.max(scores, axis=-1, keepdims=True), jnp.float32(0.0))
        exps = jnp.exp(scores - peak)
        denom = jnp.exp(-peak) + jnp.sum(exps, axis=-1, keepdims=True)
        weights = exps / denom
    else:
        weights = jax.nn.softmax(scores, axis=-1)
    return jnp.einsum("rs,rsd->rd", weights, vf)


def mixed_sources(values: jax.Array, queries: jax.Array, starts: jax.Array, *rest: jax.Array,
                  kind: str = "mixture", sources: int = 4, scaled: bool = False,
                  has_known: bool = False, has_valid: bool = False, shifted: bool = False,
                  eps: float = 1e-6, accurate: bool = False,
                  uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.mixed_sources` (`kind='anchored'|'mixture'`)."""
    return _emit(
        "rime.mixed_sources", _mixed_sources_decomp, values, queries, starts, *rest,
        kind=kind, sources=sources, scaled=scaled, has_known=has_known, has_valid=has_valid,
        shifted=shifted, eps=float(eps), accurate=accurate, uses_pdl=uses_pdl,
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
                       has_initial: bool, uses_pdl: bool) -> jax.Array:
    del routes, uses_pdl
    rows, table = operands[0], operands[1]
    gathered = rows[table].astype(jnp.float32)  # [T, K, D]
    if kind == "gather_dot":
        against = operands[2].astype(jnp.float32)  # [T, D]
        return jnp.sum(gathered * against[:, None, :], axis=-1)
    (weights_opt, init_opt), _ = _take_optional(operands, 2, has_weights, has_initial)
    if weights_opt is not None:
        acc = jnp.sum(gathered * weights_opt.astype(jnp.float32)[:, :, None], axis=1)
    else:
        acc = jnp.sum(gathered, axis=1)
    if init_opt is not None:
        acc = acc + init_opt.astype(jnp.float32)
    return acc.astype(rows.dtype)


def gather_row(rows: jax.Array, table: jax.Array, *, kind: str = "gather_sum",
               weights: jax.Array | None = None, initial: jax.Array | None = None,
               against: jax.Array | None = None, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.gather_row` (`kind='gather_sum'|'gather_dot'`)."""
    routes = int(table.shape[1])
    if kind == "gather_dot":
        if against is None:
            raise ValueError("gather_row(kind='gather_dot') requires `against`")
        return _emit("rime.gather_row", _gather_row_decomp, rows, table, against, kind=kind,
                     routes=routes, has_weights=False, has_initial=False, uses_pdl=uses_pdl)
    ops = [a for a in (rows, table, weights, initial) if a is not None]
    return _emit("rime.gather_row", _gather_row_decomp, *ops, kind=kind, routes=routes,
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


# ---------------------------------------------------------------------------
# 3. GEMM, MoE Grouped GEMM, Decode GEMV & Linear-CE (7 Stage 4 composites)
# ---------------------------------------------------------------------------

_E2M1_LUT: tuple[float, ...] = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _untile_scales_32x4(scales: jax.Array, rows: int, k_blocks: int) -> jax.Array:
    """Invert Blackwell 128×4 scale tiling to `[..., rows, k_blocks]`."""
    if scales.ndim == 2 or (scales.ndim == 3 and scales.shape[-1] == k_blocks):
        return scales
    if scales.ndim == 4 and scales.shape[-2:] == (32, 16):
        rt, kt = scales.shape[:2]
        return (scales.reshape(rt, kt, 32, 4, 4).transpose(0, 3, 2, 1, 4)
                .reshape(rt * 128, kt * 4)[:rows, :k_blocks])
    bsz, rt, kt = scales.shape[:3]
    return (scales.reshape(bsz, rt, kt, 32, 4, 4).transpose(0, 1, 4, 3, 2, 5)
            .reshape(bsz, rt * 128, kt * 4)[:, :rows, :k_blocks])


def _dequantize_gemm_operand(x: jax.Array, scales: jax.Array, scale_mode: str) -> jax.Array:
    """Dequantize a block-scaled or step-scaled GEMM operand (`[M, K]` or `[G, N, K]`) to FP32."""
    if scale_mode in ("step_scales_1x128", "step128"):
        xf = x.astype(jnp.float32)
        sf = scales.astype(jnp.float32)
        if sf.ndim == 2 and sf.shape[0] == xf.shape[-1] // 128 and sf.shape[1] == xf.shape[0]:
            sf = sf.T
        blocks = xf.reshape(*xf.shape[:-1], xf.shape[-1] // 128, 128)
        return (blocks * sf[..., None]).reshape(xf.shape)
    if scale_mode in ("mxfp8", "block_scaled_mxfp8"):
        xf = x.astype(jnp.float32)
        rows, cols = xf.shape[-2], xf.shape[-1]
        sb = _untile_scales_32x4(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // 32)
        s_u32 = sb.astype(jnp.uint32)
        sf = jnp.where(
            s_u32 == jnp.uint32(0xFF), jnp.float32(jnp.nan),
            jnp.where(s_u32 == jnp.uint32(0), jnp.float32(2.0 ** -127),
                      lax.bitcast_convert_type(s_u32 << jnp.uint32(23), jnp.float32)),
        )
        return (xf.reshape(*xf.shape[:-1], cols // 32, 32) * sf[..., None]).reshape(xf.shape)
    if scale_mode in ("nvfp4", "block_scaled_nvfp4"):
        raw = lax.bitcast_convert_type(x, jnp.uint8)
        lut = jnp.asarray(_E2M1_LUT, dtype=jnp.float32)
        lo = lut[raw & jnp.uint8(0x0F)]
        hi = lut[(raw >> jnp.uint8(4)) & jnp.uint8(0x0F)]
        xf = jnp.stack([lo, hi], axis=-1).reshape(*raw.shape[:-1], raw.shape[-1] * 2)
        rows, cols = xf.shape[-2], xf.shape[-1]
        sb = _untile_scales_32x4(lax.bitcast_convert_type(scales, jnp.uint8), rows, cols // 16)
        sf = lax.bitcast_convert_type(sb, jnp.float8_e4m3fn).astype(jnp.float32)
        return (xf.reshape(*xf.shape[:-1], cols // 16, 16) * sf[..., None]).reshape(xf.shape)
    raise ValueError(f"Unsupported GEMM scale_mode: {scale_mode!r}")


def _prepare_gemm_inputs(
    a: jax.Array, b: jax.Array, operands: tuple[jax.Array, ...], extra_start: int, *,
    epilogue: str, scale_mode: str, gather_mode: str, accumulate: bool,
    output_dtype: str | None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None, jax.Array | None, jnp.dtype]:
    out_dt = (_dtype_from_tag(output_dtype) if output_dtype is not None
              else (jnp.dtype(jnp.float32) if a.dtype == jnp.uint8 else a.dtype))
    has_scales = scale_mode != "none"
    (a_scales, b_scales, gather_idx, bias, residual, accum), _ = _take_optional(
        operands, extra_start, has_scales, has_scales, gather_mode in ("rows", "gathered_rows"),
        _has_bias_epilogue(epilogue), _has_residual_epilogue(epilogue), accumulate)
    if has_scales and a_scales is not None and b_scales is not None:
        a = _dequantize_gemm_operand(a, a_scales, scale_mode)
        b = _dequantize_gemm_operand(b, b_scales, scale_mode)
    a_eff = a[gather_idx] if gather_idx is not None else a
    return a_eff, b, bias, residual, accum, out_dt


def _gemm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, gather_mode: str,
                 accumulate: bool, tiled_scales: bool, persistent: bool, uses_clc: bool,
                 uses_pdl: bool, accurate: bool, round_pre_act: bool = False,
                 b_layout: str = "nk", output_dtype: str | None = None,
                 out_tensor_scale: float | None = None) -> CompositeOut:
    del persistent, uses_clc, uses_pdl, accurate
    a_eff, b, bias, residual, accum, out_dt = _prepare_gemm_inputs(
        operands[0], operands[1], operands, 2, epilogue=epilogue, scale_mode=scale_mode,
        gather_mode=gather_mode, accumulate=accumulate, output_dtype=output_dtype)
    b_dim = 0 if b_layout == "kn" else 1
    acc = lax.dot_general(a_eff, b, (((1,), (b_dim,)), ((), ())), preferred_element_type=jnp.float32)
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    y_f32 = _apply_gemm_epilogue_f32(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)
    if output_dtype in ("mxfp8", "nvfp4"):
        return _quantize_blocks_f32(
            y_f32, format=output_dtype, tensor_scale=out_tensor_scale, tiled_scales=tiled_scales,
        )
    return y_f32.astype(out_dt)


def _normalize_gemm_scale_operands(
    a: jax.Array, b: jax.Array, extra: tuple[jax.Array, ...], scale_mode: str,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...]]:
    """Bitcast block-scale inputs (`float8_e8m0fnu`, `float4_e2m1fn`) to `uint8` (0-cost view)."""
    if scale_mode in ("nvfp4", "block_scaled_nvfp4"):
        if a.dtype == jnp.float4_e2m1fn:
            a = lax.bitcast_convert_type(a.reshape(*a.shape[:-1], -1, 2), jnp.uint8)
        if b.dtype == jnp.float4_e2m1fn:
            b = lax.bitcast_convert_type(b.reshape(*b.shape[:-1], -1, 2), jnp.uint8)
    if scale_mode in ("mxfp8", "block_scaled_mxfp8", "nvfp4", "block_scaled_nvfp4") and len(extra) >= 2:
        a_s, b_s = extra[0], extra[1]
        if a_s.dtype != jnp.uint8 and jnp.dtype(a_s.dtype).itemsize == 1:
            a_s = lax.bitcast_convert_type(a_s, jnp.uint8)
        if b_s.dtype != jnp.uint8 and jnp.dtype(b_s.dtype).itemsize == 1:
            b_s = lax.bitcast_convert_type(b_s, jnp.uint8)
        extra = (a_s, b_s, *extra[2:])
    return a, b, extra


def gemm(a: jax.Array, b: jax.Array, *extra: jax.Array, epilogue: str = "plain",
         scale_mode: str = "none", gather_mode: str = "none", accumulate: bool = False,
         tiled_scales: bool = False, persistent: bool = True, uses_clc: bool = False,
         uses_pdl: bool = False, accurate: bool = False, round_pre_act: bool = False,
         b_layout: str = "nk", output_dtype: jnp.dtype | str | None = None,
         out_tensor_scale: float | None = None) -> CompositeOut:
    """Emit `rime.gemm` for `A[M, K] @ B[N, K]^T` (`b_layout='nk'`) or `A[M, K] @ B[K, N]` (`'kn'`)."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    a, b, extra = _normalize_gemm_scale_operands(a, b, extra, scale_mode)
    out_tag = (output_dtype if isinstance(output_dtype, str)
               else (_dtype_tag(output_dtype) if output_dtype is not None else None))
    return _emit(
        "rime.gemm", _gemm_decomp, a, b, *extra,
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=accumulate,
        tiled_scales=tiled_scales, persistent=persistent, uses_clc=uses_clc, uses_pdl=uses_pdl,
        accurate=accurate, round_pre_act=(True if round_pre_act else None),
        b_layout=("kn" if b_layout == "kn" else None), output_dtype=out_tag,
        out_tensor_scale=(float(out_tensor_scale)
                          if (out_tag == "nvfp4" and out_tensor_scale is not None) else None),
    )


def _ragged_out_sharding(
    a: jax.Array, w: jax.Array, sizes: jax.Array, *, w_col_axis: int = 1,
) -> jax.sharding.NamedSharding | None:
    """Derive `lax.ragged_dot` `out_sharding` on an Explicit mesh (JAX does not infer it)."""
    shardings = [jax.typeof(arr).sharding for arr in (a, w, sizes)]
    named = [s for s in shardings if isinstance(s, jax.sharding.NamedSharding) and s.mesh.explicit_axes]
    if named:
        mesh = named[0].mesh
    else:
        mesh = jax.sharding.get_abstract_mesh()
        if mesh.empty or not mesh.explicit_axes:
            return None
    a_sh, w_sh = shardings[0], shardings[1]
    row_ax = (a_sh.spec[0] if isinstance(a_sh, jax.sharding.NamedSharding) and len(a_sh.spec) > 0
              else None)
    col_ax = (w_sh.spec[w_col_axis]
              if isinstance(w_sh, jax.sharding.NamedSharding) and len(w_sh.spec) > w_col_axis
              else None)
    if col_ax is not None and row_ax is not None:
        used = {row_ax} if isinstance(row_ax, str) else set(row_ax)
        if isinstance(col_ax, str):
            col_ax = None if col_ax in used else col_ax
        else:
            kept = tuple(ax for ax in col_ax if ax not in used)
            col_ax = kept[0] if len(kept) == 1 else (kept or None)
    return jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(row_ax, col_ax))


def _row_groups(offsets: jax.Array, rows: int) -> tuple[jax.Array, jax.Array]:
    """Each of `rows` rows' group under half-open bounds (`offsets[g] <= row < offsets[g + 1]`), a valid
    index for every row, and whether a group holds it: a row before the first bound or past the last is
    none's, as the native kernels never read it."""
    row_ids = jnp.arange(rows, dtype=jnp.int32)
    found = jnp.searchsorted(offsets[1:], row_ids, side="right")
    routed = (row_ids >= offsets[0]) & (found < offsets.shape[0] - 1)
    return jnp.minimum(found, offsets.shape[0] - 2), routed


def _grouped_gmm_decomp(*operands: jax.Array, epilogue: str, scale_mode: str, gather_mode: str,
                        accumulate: bool, tiled_scales: bool, persistent: bool, uses_clc: bool,
                        uses_pdl: bool, accurate: bool, round_pre_act: bool = False,
                        b_layout: str = "nk", output_dtype: str | None = None) -> jax.Array:
    del tiled_scales, persistent, uses_clc, uses_pdl, accurate
    offsets = operands[2]
    a_eff, w, bias, residual, accum, out_dt = _prepare_gemm_inputs(
        operands[0], operands[1], operands, 3, epilogue=epilogue, scale_mode=scale_mode,
        gather_mode=gather_mode, accumulate=accumulate, output_dtype=output_dtype)

    sizes = jnp.diff(offsets).astype(jnp.int32)
    rhs = w if b_layout == "kn" else jnp.swapaxes(w, 1, 2)
    acc = lax.ragged_dot(
        a_eff, rhs, sizes,
        preferred_element_type=jnp.float32,
        out_sharding=_ragged_out_sharding(
            a_eff, w, sizes, w_col_axis=(2 if b_layout == "kn" else 1),
        ),
    )
    if bias is not None:
        group_ids, routed = _row_groups(offsets, a_eff.shape[0])
        bias = jnp.where(routed[:, None], bias[group_ids], jnp.zeros((), bias.dtype))
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)


def grouped_gmm(a: jax.Array, w: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                epilogue: str = "plain", scale_mode: str = "none", gather_mode: str = "none",
                accumulate: bool = False, tiled_scales: bool = False, persistent: bool = True,
                uses_clc: bool = False, uses_pdl: bool = False, accurate: bool = False,
                round_pre_act: bool = False, b_layout: str = "nk",
                output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.grouped_gmm` over `W[G, N, K]` (`b_layout='nk'`) or `W[G, K, N]` (`'kn'`)."""
    if b_layout not in ("nk", "kn"):
        raise ValueError(f"Unsupported b_layout: {b_layout!r} (expected 'nk' or 'kn')")
    a, w, extra = _normalize_gemm_scale_operands(a, w, extra, scale_mode)
    return _emit(
        "rime.grouped_gmm", _grouped_gmm_decomp, a, w, group_offsets, *extra,
        epilogue=epilogue, scale_mode=scale_mode, gather_mode=gather_mode, accumulate=accumulate,
        tiled_scales=tiled_scales, persistent=persistent, uses_clc=uses_clc, uses_pdl=uses_pdl,
        accurate=accurate, round_pre_act=(True if round_pre_act else None),
        b_layout=("kn" if b_layout == "kn" else None),
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _grouped_tgmm_decomp(*operands: jax.Array, gather_mode: str, accumulate: bool,
                         uses_pdl: bool, accurate: bool, output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, accurate
    a, b, offsets = operands[0], operands[1], operands[2]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else a.dtype
    (gather_idx, accum), _ = _take_optional(
        operands, 3, gather_mode == "gathered_steps", accumulate)
    b_eff = b[gather_idx] if gather_idx is not None else b
    groups = offsets.shape[0] - 1
    group_ids, routed = _row_groups(offsets, a.shape[0])
    # Weight gradient: dW[g, n, k] = sum_{m in g} A[m, n] * B_eff[m, k], no row outside every group read.
    def group_grad(g: jax.Array) -> jax.Array:
        mask = ((group_ids == g) & routed).astype(jnp.float32)[:, None]
        am = a.astype(jnp.float32) * mask
        return lax.dot_general(am, b_eff.astype(jnp.float32), (((0,), (0,)), ((), ())))

    dw = jax.vmap(group_grad)(jnp.arange(groups, dtype=jnp.int32))
    if accum is not None:
        dw = dw + accum.astype(jnp.float32)
    return dw.astype(out_dt)


def grouped_tgmm(a: jax.Array, b: jax.Array, group_offsets: jax.Array, *extra: jax.Array,
                 gather_mode: str = "none", accumulate: bool = False, uses_pdl: bool = False,
                 accurate: bool = False, output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.grouped_tgmm` expert weight-gradient GEMM `[G, N, K]`."""
    return _emit("rime.grouped_tgmm", _grouped_tgmm_decomp, a, b, group_offsets, *extra,
                 gather_mode=gather_mode, accumulate=accumulate, uses_pdl=uses_pdl,
                 accurate=accurate,
                 output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _splitk_gemv_decomp(*operands: jax.Array, epilogue: str, routed: bool, accumulate: bool,
                        round_pre_act: bool, requested_splits: int, uses_pdl: bool,
                        accurate: bool, output_dtype: str | None = None) -> jax.Array:
    del uses_pdl, accurate
    x, w = operands[0], operands[1]
    out_dt = _dtype_from_tag(output_dtype) if output_dtype is not None else x.dtype
    paired = _is_swiglu_epilogue(epilogue) or _is_geglu_epilogue(epilogue)
    (routes, raw_bias, residual, accum), _ = _take_optional(
        operands, 2, routed, requested_splits <= 1 and _has_bias_epilogue(epilogue),
        requested_splits <= 1 and _has_residual_epilogue(epilogue), requested_splits <= 1 and accumulate)
    if routes is not None:
        m_out = routes.shape[0]
        slots = m_out // x.shape[0]
        x_exp = jnp.repeat(x, slots, axis=0)
        valid = (routes >= 0) & (routes < w.shape[0])
        safe_r = jnp.where(valid, routes, jnp.int32(0))
        w_sel = w[safe_r]  # [M_out, N, K]
        acc = jnp.einsum("mk,mnk->mn", x_exp.astype(jnp.float32), w_sel.astype(jnp.float32))
        acc = jnp.where(valid[:, None], acc, jnp.float32(0.0))
    else:
        valid = None
        safe_r = None
        acc = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)

    if requested_splits > 1:
        splits = requested_splits
        if paired:
            half = acc.shape[1] // 2
            full = jnp.zeros((acc.shape[0], splits, 2, half), dtype=jnp.float32)
            return full.at[:, 0, 0, :].set(acc[:, :half]).at[:, 0, 1, :].set(acc[:, half:])
        full = jnp.zeros((acc.shape[0], splits, acc.shape[1]), dtype=jnp.float32)
        return full.at[:, 0, :].set(acc)

    bias = None
    if raw_bias is not None:
        if routed and safe_r is not None and valid is not None and raw_bias.ndim == 2:
            bias = jnp.where(valid[:, None], raw_bias[safe_r], jnp.float32(0.0))
        else:
            bias = raw_bias
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)


def splitk_gemv(x: jax.Array, w: jax.Array, *extra: jax.Array, epilogue: str = "plain",
                routed: bool = False, accumulate: bool = False, round_pre_act: bool = False,
                requested_splits: int = 1, uses_pdl: bool = False, accurate: bool = False,
                output_dtype: jnp.dtype | None = None) -> jax.Array:
    """Emit `rime.splitk_gemv` for skinny-M dense `[N, K]` or routed `[E, N, K]` decode."""
    return _emit(
        "rime.splitk_gemv", _splitk_gemv_decomp, x, w, *extra,
        epilogue=epilogue, routed=routed, accumulate=accumulate, round_pre_act=round_pre_act,
        requested_splits=requested_splits, uses_pdl=uses_pdl, accurate=accurate,
        output_dtype=_dtype_tag(output_dtype) if output_dtype is not None else None)


def _splitk_gemv_merge_decomp(*operands: jax.Array, epilogue: str, routed: bool, accumulate: bool,
                              round_pre_act: bool, uses_pdl: bool, accurate: bool,
                              output_dtype: str, io_dtype: str | None = None,
                              groups: int | None = None) -> jax.Array:
    del uses_pdl, accurate, io_dtype, groups
    partials = operands[0]
    out_dt = _dtype_from_tag(output_dtype)
    paired = _is_swiglu_epilogue(epilogue) or _is_geglu_epilogue(epilogue)
    summed = jnp.sum(partials.astype(jnp.float32), axis=1)
    acc = jnp.concatenate([summed[:, 0, :], summed[:, 1, :]], axis=-1) if paired else summed
    has_bias = _has_bias_epilogue(epilogue)
    (routes, raw_bias, residual, accum), _ = _take_optional(
        operands, 1, has_bias and routed, has_bias, _has_residual_epilogue(epilogue), accumulate)
    bias = None
    if raw_bias is not None:
        if routes is not None:
            valid = (routes >= 0) & (routes < raw_bias.shape[0])
            safe_r = jnp.where(valid, routes, jnp.int32(0))
            bias = jnp.where(valid[:, None], raw_bias[safe_r], jnp.float32(0.0))
        else:
            bias = raw_bias
    if accum is not None:
        acc = acc + accum.astype(jnp.float32)
    return _apply_gemm_epilogue(acc, epilogue, bias, residual, out_dt, round_pre_act=round_pre_act)


def splitk_gemv_merge(partials: jax.Array, *extra: jax.Array, output_dtype: jnp.dtype,
                      epilogue: str = "plain", routed: bool = False, accumulate: bool = False,
                      round_pre_act: bool = False, io_dtype: jnp.dtype | None = None,
                      groups: int | None = None, uses_pdl: bool = False,
                      accurate: bool = False) -> jax.Array:
    """Emit `rime.splitk_gemv_merge` reducing FP32 split-K GEMV partials."""
    return _emit(
        "rime.splitk_gemv_merge", _splitk_gemv_merge_decomp, partials, *extra,
        epilogue=epilogue, routed=routed, accumulate=accumulate, round_pre_act=round_pre_act,
        uses_pdl=uses_pdl, accurate=accurate, output_dtype=_dtype_tag(output_dtype),
        io_dtype=_dtype_tag(io_dtype) if io_dtype is not None else None,
        groups=groups if routed else None)


def _linear_ce_decomp(*operands: jax.Array, has_bias: bool, round_logits: bool, emit_best: bool,
                      accurate: bool, uses_pdl: bool, requested_tile_n: int) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    x, w, targets = operands[0], operands[1], operands[2]
    bias = operands[3] if has_bias else None
    logits = lax.dot_general(x, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32)
    if round_logits:
        logits = logits.astype(x.dtype).astype(jnp.float32)
    if bias is not None:
        logits = logits + bias.astype(jnp.float32)[None, :]
    rows, vocab = logits.shape
    col_tiles = (vocab + requested_tile_n - 1) // requested_tile_n
    padded_v = col_tiles * requested_tile_n
    pad = padded_v - vocab
    padded = (jnp.pad(logits, ((0, 0), (0, pad)), constant_values=jnp.float32(-jnp.inf))
              if pad else logits)
    tiled = padded.reshape(rows, col_tiles, requested_tile_n)  # [M, C, Tn]
    peak = jnp.max(tiled, axis=-1)  # [M, C]
    safe_peak = jnp.where(jnp.isfinite(peak), peak, jnp.float32(0.0))
    exps = jnp.where(jnp.isfinite(tiled), jnp.exp(tiled - safe_peak[:, :, None]), jnp.float32(0.0))
    mass = jnp.sum(exps, axis=-1)  # [M, C]
    t_idx = targets.astype(jnp.int32)
    col_ids = jnp.arange(padded_v, dtype=jnp.int32).reshape(1, col_tiles, requested_tile_n)
    is_target = (col_ids == t_idx[:, None, None]) & (col_ids < vocab)
    t_logit = jnp.sum(jnp.where(is_target, tiled, jnp.float32(0.0)), axis=-1)
    rest = jnp.sum(jnp.where(is_target, jnp.float32(0.0), exps), axis=-1)
    out: list[jax.Array] = [peak.T, mass.T, t_logit.T, rest.T]
    if emit_best:
        best_local = jnp.argmax(tiled, axis=-1).astype(jnp.int32)
        best_global = (jnp.arange(col_tiles, dtype=jnp.int32)[None, :] * requested_tile_n + best_local).T
        out.append(best_global)
    return tuple(out)


def linear_ce(x: jax.Array, w: jax.Array, targets: jax.Array, *, bias: jax.Array | None = None,
              round_logits: bool = False, emit_best: bool = False, accurate: bool = False,
              uses_pdl: bool = False, requested_tile_n: int | None = None) -> tuple[jax.Array, ...]:
    """Emit `rime.linear_ce` returning tile summary tensors `[col_tiles, M]`."""
    tile_n = int(requested_tile_n) if requested_tile_n is not None else (128 if w.shape[0] >= 128 else 64)
    ops = [a for a in (x, w, targets, bias) if a is not None]
    return _emit(
        "rime.linear_ce", _linear_ce_decomp, *ops,
        has_bias=bias is not None, round_logits=round_logits, emit_best=emit_best,
        accurate=accurate, uses_pdl=uses_pdl, requested_tile_n=tile_n)


def _linear_ce_merge_decomp(*operands: jax.Array, vocab_size: int, emit_best: bool,
                            accurate: bool, uses_pdl: bool,
                            keep_oob_logsumexp: bool = False) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    in_m, in_l, in_t, in_r = operands[0], operands[1], operands[2], operands[3]
    in_b = operands[4] if emit_best else None
    targets = operands[5 if emit_best else 4].astype(jnp.int32)
    peak = jnp.max(in_m, axis=0)
    scale = jnp.exp(in_m - peak[None, :])
    mass = jnp.sum(in_l * scale, axis=0)
    rest = jnp.sum(in_r * scale, axis=0)
    t_logit = jnp.sum(in_t, axis=0)
    raw_loss = (peak - t_logit) + jnp.log(mass)
    loss = (raw_loss if keep_oob_logsumexp
            else jnp.where((targets >= 0) & (targets < vocab_size), raw_loss, jnp.float32(0.0)))
    if emit_best and in_b is not None:
        best_tile = jnp.argmax(in_m, axis=0)
        best = in_b[best_tile, jnp.arange(in_m.shape[1], dtype=jnp.int32)]
        return loss, peak, mass, rest, best
    return loss, peak, mass, rest


def linear_ce_merge(in_m: jax.Array, in_l: jax.Array, in_t: jax.Array, in_r: jax.Array,
                    targets: jax.Array, *, vocab_size: int, in_b: jax.Array | None = None,
                    keep_oob_logsumexp: bool = False, accurate: bool = False,
                    uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.linear_ce_merge` reducing `[col_tiles, M]` summaries."""
    ops: list[jax.Array] = [
        in_m, in_l, in_t, in_r, *((in_b,) if in_b is not None else ()), targets.astype(jnp.int32),
    ]
    return _emit(
        "rime.linear_ce_merge", _linear_ce_merge_decomp, *ops, vocab_size=vocab_size,
        emit_best=in_b is not None, keep_oob_logsumexp=True if keep_oob_logsumexp else None,
        accurate=accurate, uses_pdl=uses_pdl)


# ---------------------------------------------------------------------------
# 4. Attention Prefill, QSA & FlashDecoding (6 composites)
# ---------------------------------------------------------------------------

def _attention_prefill_fwd_f32(q: jax.Array, k: jax.Array, v: jax.Array, *, scale: float,
                               mask: str, window_size: int,
                               softcap: float | None) -> tuple[jax.Array, jax.Array]:
    bh_q, sq, _ = q.shape
    bh_kv, skv, _ = k.shape
    gqa = bh_q // bh_kv
    k_rep = jnp.repeat(k, gqa, axis=0).astype(jnp.float32)
    v_rep = jnp.repeat(v, gqa, axis=0).astype(jnp.float32)
    scores = jnp.einsum("bqd,bkd->bqk", q.astype(jnp.float32), k_rep) * jnp.float32(scale)
    if softcap is not None and softcap > 0.0:
        cap = jnp.float32(softcap)
        scores = cap * jnp.tanh(scores / cap)
    q_pos = jnp.arange(sq, dtype=jnp.int32)[None, :, None]
    k_pos = jnp.arange(skv, dtype=jnp.int32)[None, None, :]
    scores = _apply_attention_mask(scores, mask, window_size, q_pos, k_pos)
    lse = jax.nn.logsumexp(scores, axis=-1)
    probs = jnp.exp(scores - lse[:, :, None])
    out = jnp.einsum("bqk,bkd->bqd", probs, v_rep)
    return out, lse


def _softcap_pair(softcap: float | None) -> tuple[bool, float | None]:
    if softcap is not None and softcap > 0.0:
        return True, float(softcap)
    return False, None


def _attention_decomp(*operands: jax.Array, direction: str, mask: str, scale: float,
                      window_size: int = 0, softcap: bool = False,
                      softcap_val: float | None = None, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    del uses_pdl
    cap = softcap_val if softcap else None
    q, k, v = operands[0], operands[1], operands[2]
    if direction in ("forward", "fwd"):
        return _attention_prefill_fwd_f32(
            q, k, v, scale=scale, mask=mask, window_size=window_size, softcap=cap,
        )
    # Backward operands: (Q, K, V, dO, LSE, D, dQ_init) -> (dQ, dK, dV) in f32.
    dout = operands[3].astype(jnp.float32)
    dq_init = operands[6].astype(jnp.float32)

    def fwd_o(qi: jax.Array, ki: jax.Array, vi: jax.Array) -> jax.Array:
        return _attention_prefill_fwd_f32(
            qi, ki, vi, scale=scale, mask=mask, window_size=window_size, softcap=cap,
        )[0]
    _, vjp_fn = jax.vjp(fwd_o, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))
    dq, dk, dv = vjp_fn(dout)
    return dq + dq_init, dk, dv


def attention(*operands: jax.Array, direction: str = "forward", mask: str = "causal",
              scale: float, window_size: int = 0, softcap: float | None = None,
              uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.attention` over rank-3 `[BH, S, D]` Q, K, V."""
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.attention", _attention_decomp, *operands,
        direction=direction, mask=mask, scale=float(scale),
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, uses_pdl=uses_pdl)


def _gather_paged_kv(k_pool: jax.Array, v_pool: jax.Array, page_table: jax.Array,
                     kv_head_major_pages: bool = False) -> tuple[jax.Array, jax.Array]:
    bsz, max_pages = page_table.shape
    if kv_head_major_pages:
        h_kv, num_pages, page_size, dk = k_pool.shape
        dv = v_pool.shape[3]
        safe = jnp.clip(page_table, 0, num_pages - 1)
        k = jnp.moveaxis(k_pool[:, safe].reshape(h_kv, bsz, max_pages * page_size, dk), 0, 2)
        v = jnp.moveaxis(v_pool[:, safe].reshape(h_kv, bsz, max_pages * page_size, dv), 0, 2)
        return k, v
    page_size, h_kv, dk = k_pool.shape[1], k_pool.shape[2], k_pool.shape[3]
    dv = v_pool.shape[3]
    safe = jnp.clip(page_table, 0, k_pool.shape[0] - 1)
    k = k_pool[safe].reshape(bsz, max_pages * page_size, h_kv, dk)
    v = v_pool[safe].reshape(bsz, max_pages * page_size, h_kv, dv)
    return k, v


def _attention_4d_f32(q: jax.Array, k: jax.Array, v: jax.Array, *, scale: float,
                      softcap: float | None, sinks: jax.Array | None,
                      mask_scores: Callable[[jax.Array], jax.Array]) -> tuple[jax.Array, jax.Array]:
    """Shared 4D `[B, S, H, D]` GQA attention core for decode and QSA."""
    bsz, sq, hq, _ = q.shape
    gqa = hq // k.shape[2]
    k_rep = jnp.repeat(k, gqa, axis=2).astype(jnp.float32)
    v_rep = jnp.repeat(v, gqa, axis=2).astype(jnp.float32)
    scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_rep) * jnp.float32(scale)
    if softcap is not None and softcap > 0.0:
        cap = jnp.float32(softcap)
        scores = cap * jnp.tanh(scores / cap)
    scores = mask_scores(scores)
    if sinks is not None:
        sink_col = jnp.broadcast_to(sinks.astype(jnp.float32)[None, :, None, None], (bsz, hq, sq, 1))
        lse = jax.nn.logsumexp(jnp.concatenate([scores, sink_col], axis=-1), axis=-1)
    else:
        lse = jax.nn.logsumexp(scores, axis=-1)
    safe_lse = jnp.where(jnp.isfinite(lse), lse, jnp.float32(0.0))
    probs = jnp.where(jnp.isfinite(scores), jnp.exp(scores - safe_lse[:, :, :, None]), jnp.float32(0.0))
    out = jnp.einsum("bhqk,bkhd->bqhd", probs, v_rep)
    return out, lse


def _decode_attention_from_operands(operands: tuple[jax.Array, ...], *, scale: float, mask: str,
                                    page_size: int, has_sinks: bool, window_size: int,
                                    softcap: bool, softcap_val: float | None,
                                    kv_head_major_pages: bool) -> tuple[jax.Array, jax.Array]:
    q, k, v, kv_lens = operands[:4]
    (pt, sinks), _ = _take_optional(operands, 4, page_size > 0, has_sinks)
    if pt is not None:
        k, v = _gather_paged_kv(k, v, pt, kv_head_major_pages)
    sq, skv = q.shape[1], k.shape[1]

    def mask_decode(scores: jax.Array) -> jax.Array:
        k_pos = jnp.arange(skv, dtype=jnp.int32)[None, None, None, :]
        valid_k = k_pos < kv_lens[:, None, None, None]
        if mask == "causal" and sq > 1:
            q_pos = (kv_lens[:, None] - sq + jnp.arange(sq, dtype=jnp.int32)[None, :])[:, None, :, None]
            valid_k = valid_k & (k_pos <= q_pos)
        elif mask == "sliding_window":
            q_pos = (kv_lens[:, None] - sq + jnp.arange(sq, dtype=jnp.int32)[None, :])[:, None, :, None]
            valid_k = valid_k & (k_pos <= q_pos) & (k_pos > q_pos - window_size)
        return jnp.where(valid_k, scores, jnp.float32(-jnp.inf))

    return _attention_4d_f32(q, k, v, scale=scale, softcap=softcap_val if softcap else None,
                             sinks=sinks, mask_scores=mask_decode)


def _attention_decode_direct_decomp(
    *operands: jax.Array, scale: float, mask: str, page_size: int, has_sinks: bool,
    window_size: int = 0, softcap: bool = False, softcap_val: float | None = None,
    kv_head_major_pages: bool = False, accurate: bool = False, uses_pdl: bool = False,
) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    out_f, lse = _decode_attention_from_operands(
        operands, scale=scale, mask=mask, page_size=page_size, has_sinks=has_sinks,
        window_size=window_size, softcap=softcap, softcap_val=softcap_val,
        kv_head_major_pages=kv_head_major_pages)
    return out_f.astype(operands[0].dtype), lse


def attention_decode_direct(q: jax.Array, k: jax.Array, v: jax.Array, kv_lens: jax.Array,
                            *, page_table: jax.Array | None = None, sinks: jax.Array | None = None,
                            scale: float, mask: str = "full", page_size: int = 0,
                            kv_head_major_pages: bool = False, window_size: int = 0,
                            softcap: float | None = None, accurate: bool = False,
                            uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_direct` single-launch FlashDecode."""
    ops = [a for a in (q, k, v, kv_lens, page_table, sinks) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.attention_decode_direct", _attention_decode_direct_decomp, *ops,
        scale=float(scale), mask=mask, page_size=page_size, has_sinks=sinks is not None,
        kv_head_major_pages=True if kv_head_major_pages else None,
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


def _attention_decode_split_kv_decomp(*operands: jax.Array, scale: float, mask: str,
                                      page_size: int, has_sinks: bool, requested_splits: int,
                                      window_size: int = 0, softcap: bool = False,
                                      softcap_val: float | None = None,
                                      kv_head_major_pages: bool = False, accurate: bool = False,
                                      uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    out_f, lse = _decode_attention_from_operands(
        operands, scale=scale, mask=mask, page_size=page_size, has_sinks=has_sinks,
        window_size=window_size, softcap=softcap, softcap_val=softcap_val,
        kv_head_major_pages=kv_head_major_pages)
    bsz, sq, hq, dv = out_f.shape
    splits = max(1, requested_splits)
    po = jnp.zeros((bsz * hq, sq, splits, dv), dtype=jnp.float32)
    plse = jnp.full((bsz * hq, sq, splits), jnp.float32(-jnp.inf), dtype=jnp.float32)
    po = po.at[:, :, 0, :].set(out_f.transpose(0, 2, 1, 3).reshape(bsz * hq, sq, dv))
    plse = plse.at[:, :, 0].set(lse.reshape(bsz * hq, sq))
    return po, plse


def attention_decode_split_kv(q: jax.Array, k: jax.Array, v: jax.Array, kv_lens: jax.Array,
                              *, page_table: jax.Array | None = None, sinks: jax.Array | None = None,
                              scale: float, requested_splits: int = 1, mask: str = "full",
                              page_size: int = 0, kv_head_major_pages: bool = False,
                              window_size: int = 0, softcap: float | None = None,
                              accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_split_kv` returning `(partial_o, partial_lse)`."""
    ops = [a for a in (q, k, v, kv_lens, page_table, sinks) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.attention_decode_split_kv", _attention_decode_split_kv_decomp, *ops,
        scale=float(scale), mask=mask, page_size=page_size, has_sinks=sinks is not None,
        kv_head_major_pages=True if kv_head_major_pages else None,
        requested_splits=requested_splits, window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


def _attention_decode_merge_decomp(partial_o: jax.Array, partial_lse: jax.Array, *,
                                   accurate: bool, uses_pdl: bool,
                                   _out_dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    lse = jax.nn.logsumexp(partial_lse, axis=-1)
    safe = jnp.where(jnp.isfinite(lse), lse, jnp.float32(0.0))
    w = jnp.where(jnp.isfinite(partial_lse), jnp.exp(partial_lse - safe[:, :, None]), jnp.float32(0.0))
    out = jnp.sum(partial_o * w[:, :, :, None], axis=2)
    return out.astype(_out_dtype), lse


def attention_decode_merge(partial_o: jax.Array, partial_lse: jax.Array, *,
                           out_dtype: jnp.dtype, accurate: bool = False,
                           uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.attention_decode_merge` combining split-KV partials."""
    # `out_dtype` is inferred by `stage4_attention.rs` from `results[0].dtype` (not an attr).
    decomp = functools.partial(_attention_decode_merge_decomp, _out_dtype=jnp.dtype(out_dtype))
    return _emit("rime.attention_decode_merge", decomp, partial_o, partial_lse,
                 accurate=accurate, uses_pdl=uses_pdl)


def _qsa_fwd_f32(q: jax.Array, k: jax.Array, v: jax.Array, sinks: jax.Array | None,
                 q_doc_ids: jax.Array | None, k_doc_ids: jax.Array | None, *,
                 scale: float, mask: str, window_size: int,
                 softcap: float | None) -> tuple[jax.Array, jax.Array]:
    sq, skv = q.shape[1], k.shape[1]

    def mask_qsa(scores: jax.Array) -> jax.Array:
        q_pos = jnp.arange(sq, dtype=jnp.int32)[None, None, :, None]
        k_pos = jnp.arange(skv, dtype=jnp.int32)[None, None, None, :]
        scores = _apply_attention_mask(scores, mask, window_size, q_pos, k_pos)
        if q_doc_ids is not None and k_doc_ids is not None:
            same_doc = ((q_doc_ids[:, None, :, None] == k_doc_ids[:, None, None, :])
                        & (q_doc_ids[:, None, :, None] > 0))
            scores = jnp.where(same_doc, scores, jnp.float32(-jnp.inf))
        return scores

    return _attention_4d_f32(q, k, v, scale=scale, softcap=softcap, sinks=sinks, mask_scores=mask_qsa)


def _qsa_attention_fwd_decomp(*operands: jax.Array, scale: float, mask: str, has_sinks: bool,
                              has_doc_ids: bool, window_size: int = 0, softcap: bool = False,
                              softcap_val: float | None = None, accurate: bool = False,
                              uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    q, k, v = operands[:3]
    (sinks, q_doc, k_doc), _ = _take_optional(operands, 3, has_sinks, has_doc_ids, has_doc_ids)
    out, lse = _qsa_fwd_f32(q, k, v, sinks, q_doc, k_doc, scale=scale, mask=mask,
                            window_size=window_size, softcap=softcap_val if softcap else None)
    return out.astype(q.dtype), lse


def qsa_attention_fwd(q: jax.Array, k: jax.Array, v: jax.Array, *, sinks: jax.Array | None = None,
                      q_doc_ids: jax.Array | None = None, k_doc_ids: jax.Array | None = None,
                      scale: float, mask: str = "causal", window_size: int = 0,
                      softcap: float | None = None, accurate: bool = False,
                      uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.qsa_attention_fwd` over `[B, S, H, D]` Q/K/V."""
    has_doc = q_doc_ids is not None
    if has_doc and k_doc_ids is None:
        k_doc_ids = q_doc_ids
    ops = [a for a in (q, k, v, sinks, q_doc_ids, k_doc_ids) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.qsa_attention_fwd", _qsa_attention_fwd_decomp, *ops,
        scale=float(scale), mask=mask, has_sinks=sinks is not None, has_doc_ids=has_doc,
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


def _qsa_attention_bwd_decomp(*operands: jax.Array, scale: float, mask: str, has_sinks: bool,
                              has_doc_ids: bool, window_size: int = 0, softcap: bool = False,
                              softcap_val: float | None = None, accurate: bool = False,
                              uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    q, k, v, _o, dout, _lse = operands[:6]
    (sinks, q_doc, k_doc), tail = _take_optional(operands, 6, has_sinks, has_doc_ids, has_doc_ids)
    dk_init = operands[tail].astype(jnp.float32)
    dv_init = operands[tail + 1].astype(jnp.float32)
    ds_init = operands[tail + 2].astype(jnp.float32) if has_sinks else None
    cap = softcap_val if softcap else None

    if sinks is not None and ds_init is not None:
        def fwd_with_sinks(qi: jax.Array, ki: jax.Array, vi: jax.Array, si: jax.Array) -> jax.Array:
            return _qsa_fwd_f32(
                qi, ki, vi, si, q_doc, k_doc, scale=scale, mask=mask,
                window_size=window_size, softcap=cap,
            )[0]
        _, vjp_fn = jax.vjp(fwd_with_sinks, q.astype(jnp.float32), k.astype(jnp.float32),
                            v.astype(jnp.float32), sinks.astype(jnp.float32))
        dq, dk, dv, ds = vjp_fn(dout.astype(jnp.float32))
        return dq.astype(q.dtype), dk + dk_init, dv + dv_init, ds + ds_init

    def fwd_plain(qi: jax.Array, ki: jax.Array, vi: jax.Array) -> jax.Array:
        return _qsa_fwd_f32(
            qi, ki, vi, None, q_doc, k_doc, scale=scale, mask=mask,
            window_size=window_size, softcap=cap,
        )[0]
    _, vjp_fn = jax.vjp(fwd_plain, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32))
    dq, dk, dv = vjp_fn(dout.astype(jnp.float32))
    return dq.astype(q.dtype), dk + dk_init, dv + dv_init


def qsa_attention_bwd(q: jax.Array, k: jax.Array, v: jax.Array, out: jax.Array,
                      dout: jax.Array, lse: jax.Array, *, sinks: jax.Array | None = None,
                      q_doc_ids: jax.Array | None = None, k_doc_ids: jax.Array | None = None,
                      dk_init: jax.Array | None = None, dv_init: jax.Array | None = None,
                      dsinks_init: jax.Array | None = None, scale: float, mask: str = "causal",
                      window_size: int = 0, softcap: float | None = None, accurate: bool = False,
                      uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.qsa_attention_bwd` (aliased `dk`/`dv`/`dsinks` FP32 accumulators)."""
    has_doc = q_doc_ids is not None
    if has_doc and k_doc_ids is None:
        k_doc_ids = q_doc_ids
    dk0 = dk_init if dk_init is not None else jnp.zeros(k.shape, dtype=jnp.float32)
    dv0 = dv_init if dv_init is not None else jnp.zeros(v.shape, dtype=jnp.float32)
    ds0 = ((dsinks_init if dsinks_init is not None else jnp.zeros(sinks.shape, dtype=jnp.float32))
           if sinks is not None else None)
    ops = [a for a in (q, k, v, out, dout, lse, sinks, q_doc_ids, k_doc_ids, dk0, dv0, ds0) if a is not None]
    sc_on, sc_val = _softcap_pair(softcap)
    return _emit(
        "rime.qsa_attention_bwd", _qsa_attention_bwd_decomp, *ops,
        scale=float(scale), mask=mask, has_sinks=sinks is not None, has_doc_ids=has_doc,
        window_size=window_size if mask == "sliding_window" else None,
        softcap=sc_on, softcap_val=sc_val, accurate=accurate, uses_pdl=uses_pdl)


# ---------------------------------------------------------------------------
# 5. Recurrence (GDN / KDA / SSD) & Causal Depthwise Conv1D (8 composites)
# ---------------------------------------------------------------------------

def _step_update_f32(h: jax.Array, q: jax.Array, k: jax.Array, v: jax.Array,
                     g: jax.Array | None, beta: jax.Array | None, skip: jax.Array | None,
                     *, decay: str, delta_rule: bool) -> tuple[jax.Array, jax.Array]:
    # h: [..., Dk, Dv], q/k: [..., Dk], v: [..., Dv]; g is base-2 log decay (`ex2` in PTX).
    if decay == "per_head" and g is not None:
        h = h * jnp.exp2(g[..., None, None])
    elif decay == "per_key_dim" and g is not None:
        h = h * jnp.exp2(g[..., :, None])
    if delta_rule and beta is not None:
        pred = jnp.einsum("...k,...kv->...v", k, h)
        upd = (v - pred) * beta[..., None]
        h = h + jnp.einsum("...k,...v->...kv", k, upd)
    else:
        h = h + jnp.einsum("...k,...v->...kv", k, v)
    y = jnp.einsum("...k,...kv->...v", q, h)
    if skip is not None:
        y = y + skip[..., None] * v
    return y, h


def _recurrence_step_decomp(*operands: jax.Array, decay: str, delta_rule: bool, has_skip: bool,
                            has_state_in: bool, has_state_out: bool, accurate: bool,
                            uses_pdl: bool) -> CompositeOut:
    del accurate, uses_pdl
    q, k, v = operands[:3]
    bsz, heads, dk = q.shape
    dv = v.shape[2]
    (h_opt, g_opt, b_opt, s_opt), _ = _take_optional(
        operands, 3, has_state_in, decay != "none", delta_rule, has_skip)
    h_in = h_opt.astype(jnp.float32) if h_opt is not None else jnp.zeros((bsz, heads, dk, dv), jnp.float32)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32)[None, :] if s_opt is not None else None
    y, h_out = _step_update_f32(h_in, q.astype(jnp.float32), k.astype(jnp.float32),
                                v.astype(jnp.float32), g, beta, skip,
                                decay=decay, delta_rule=delta_rule)
    return (y.astype(q.dtype), h_out) if has_state_out else y.astype(q.dtype)


def recurrence_step(q: jax.Array, k: jax.Array, v: jax.Array, *extra: jax.Array,
                    decay: str = "per_head", delta_rule: bool = True, has_skip: bool = False,
                    has_state_in: bool = True, has_state_out: bool = True,
                    accurate: bool = False, uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.recurrence_step` single-step decode update."""
    return _emit(
        "rime.recurrence_step", _recurrence_step_decomp, q, k, v, *extra,
        decay=decay, delta_rule=delta_rule, has_skip=has_skip, has_state_in=has_state_in,
        has_state_out=has_state_out, accurate=accurate, uses_pdl=uses_pdl)


def _recurrence_step_pool_decomp(*operands: jax.Array, decay: str, delta_rule: bool,
                                 has_skip: bool, accurate: bool,
                                 uses_pdl: bool) -> tuple[jax.Array, jax.Array]:
    del accurate, uses_pdl
    q, k, v, pool, src_slots, dst_slots = operands[:6]
    (g_opt, b_opt, s_opt), _ = _take_optional(operands, 6, decay != "none", delta_rule, has_skip)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32)[None, :] if s_opt is not None else None
    h_in = pool[src_slots].astype(jnp.float32)
    y, h_out = _step_update_f32(h_in, q.astype(jnp.float32), k.astype(jnp.float32),
                                v.astype(jnp.float32), g, beta, skip,
                                decay=decay, delta_rule=delta_rule)
    return y.astype(q.dtype), pool.at[dst_slots].set(h_out)


def recurrence_step_pool(q: jax.Array, k: jax.Array, v: jax.Array, pool: jax.Array,
                         src_slots: jax.Array, dst_slots: jax.Array, *extra: jax.Array,
                         decay: str = "per_head", delta_rule: bool = True, has_skip: bool = False,
                         accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, jax.Array]:
    """Emit `rime.recurrence_step_pool` slot-indexed state-pool decode."""
    return _emit(
        "rime.recurrence_step_pool", _recurrence_step_pool_decomp,
        q, k, v, pool, src_slots, dst_slots, *extra,
        decay=decay, delta_rule=delta_rule, has_skip=has_skip, accurate=accurate, uses_pdl=uses_pdl)


def _recurrent_seq_f32(q: jax.Array, k: jax.Array, v: jax.Array, g: jax.Array | None,
                       beta: jax.Array | None, skip: jax.Array | None, h0: jax.Array,
                       *, decay: str, delta_rule: bool) -> tuple[jax.Array, jax.Array]:
    # q, k: [BH, T, Dk], v: [BH, T, Dv], h0: [BH, Dk, Dv]
    def scan_body(h: jax.Array, xs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        qt, kt, vt, gt, bt = xs
        y, h_next = _step_update_f32(h, qt, kt, vt, gt if decay != "none" else None,
                                     bt if delta_rule else None, skip,
                                     decay=decay, delta_rule=delta_rule)
        return h_next, y

    seq = q.shape[1]
    dummy = jnp.zeros((seq,), dtype=jnp.float32)
    g_seq = g.swapaxes(0, 1) if g is not None else dummy
    b_seq = beta.swapaxes(0, 1) if beta is not None else dummy
    h_final, ys = lax.scan(
        scan_body,
        h0,
        (q.swapaxes(0, 1), k.swapaxes(0, 1), v.swapaxes(0, 1), g_seq, b_seq),
    )
    return ys.swapaxes(0, 1), h_final


def _recurrence_decomp(*operands: jax.Array, stage: str, decay: str, delta_rule: bool,
                       chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    del uses_pdl
    # Matches `rime-ptx/src/codegen/recurrence/mod.rs`:
    # operands = (op0 [BH, T, Dk], op1 [BH, T_or_NC*Dk, Bv], g [BH, NC, C[, Dk]], [beta [BH, NC, C]])
    op0, op1, g = operands[0], operands[1], operands[2]
    beta = operands[3].astype(jnp.float32) if delta_rule else None
    bh, seq, dk = op0.shape
    bv = op1.shape[2]
    nchunks = seq // chunk_size
    c0 = op0.astype(jnp.float32).reshape(bh, nchunks, chunk_size, dk)
    gc = g.astype(jnp.float32)
    if stage == "intra_chunk_solve":
        # Strictly lower triangular `(I + tril(beta * K_dec @ K^T))` Gram matrix `[BH, NC, C, C]`.
        pos = jnp.arange(chunk_size, dtype=jnp.int32)
        strict_lower = (pos[:, None] > pos[None, :]).astype(jnp.float32)
        if decay == "per_head":
            dec = jnp.exp2(gc[:, :, :, None] - gc[:, :, None, :]) * strict_lower[None, None, :, :]
            gram = jnp.einsum("bctk,bcsk->bcts", c0, c0) * dec
        elif decay == "per_key_dim":
            k_hi = c0 * jnp.exp2(gc)
            k_lo = c0 * jnp.exp2(-gc)
            gram = jnp.einsum("bctk,bcsk->bcts", k_hi, k_lo) * strict_lower[None, None, :, :]
        else:
            gram = jnp.einsum("bctk,bcsk->bcts", c0, c0) * strict_lower[None, None, :, :]
        if beta is not None:
            gram = gram * beta[:, :, :, None]
        return gram
    if stage == "inter_chunk_state":
        vc = op1.astype(jnp.float32).reshape(bh, nchunks, chunk_size, bv)
        if decay == "per_head":
            g_end = gc[:, :, -1:]
            k_dec = c0 * jnp.exp2(g_end[:, :, :, None] - gc[:, :, :, None])
            c_decay = jnp.exp2(g_end[:, :, 0])[:, :, None, None]
        elif decay == "per_key_dim":
            g_end = gc[:, :, -1:, :]
            k_dec = c0 * jnp.exp2(g_end - gc)
            c_decay = jnp.exp2(g_end[:, :, 0, :])[:, :, :, None]
        else:
            k_dec = c0
            c_decay = jnp.ones((bh, nchunks, 1, 1), dtype=jnp.float32)
        upd = jnp.einsum("bctk,bctv->bckv", k_dec, vc)

        def step_h(h: jax.Array, xs: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            d_c, u_c = xs
            h_next = h * d_c + u_c
            return h_next, h_next

        _, states = lax.scan(step_h, jnp.zeros((bh, dk, bv), jnp.float32),
                             (c_decay.swapaxes(0, 1), upd.swapaxes(0, 1)))
        return states.swapaxes(0, 1)
    # chunk_output: op0 = Q [BH, T, Dk], op1 = H_in [BH, NC*Dk, Bv] -> [BH, NC, C, Bv]
    h_in = op1.astype(jnp.float32).reshape(bh, nchunks, dk, bv)
    if decay == "per_head":
        q_dec = c0 * jnp.exp2(gc[:, :, :, None])
    elif decay == "per_key_dim":
        q_dec = c0 * jnp.exp2(gc)
    else:
        q_dec = c0
    return jnp.einsum("bctk,bckv->bctv", q_dec, h_in)


def recurrence(*operands: jax.Array, stage: str = "inter_chunk_state", decay: str = "per_head",
               delta_rule: bool = True, chunk_size: int = 64, uses_pdl: bool = False) -> jax.Array:
    """Emit `rime.recurrence` chunked forward stage."""
    return _emit(
        "rime.recurrence", _recurrence_decomp, *operands,
        stage=stage, decay=decay, delta_rule=delta_rule, chunk_size=chunk_size, uses_pdl=uses_pdl)


def _recurrence_bwd_decomp(*operands: jax.Array, decay: str, delta_rule: bool, has_skip: bool,
                           has_state_in: bool, has_state_out: bool, num_heads: int,
                           accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    del has_state_in, accurate, uses_pdl
    q, k, v, dout, h_states = operands[:5]
    bh, _seq, dk = q.shape
    dv = v.shape[2]
    (dh_opt, g_opt, b_opt, s_opt), _ = _take_optional(
        operands, 5, has_state_out, decay != "none", delta_rule, has_skip)
    dh_final = (dh_opt.reshape(bh, dk, dv).astype(jnp.float32)
                if dh_opt is not None else jnp.zeros((bh, dk, dv), jnp.float32))
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    beta = b_opt.astype(jnp.float32) if b_opt is not None else None
    skip = s_opt.astype(jnp.float32) if s_opt is not None else None
    skip_bh = jnp.tile(skip, bh // num_heads) if skip is not None else None
    h0 = h_states[:, 0].reshape(bh, dk, dv).astype(jnp.float32)

    def fwd_all(qi: jax.Array, ki: jax.Array, vi: jax.Array, h0i: jax.Array,
                gi: jax.Array | None, bi: jax.Array | None,
                si: jax.Array | None) -> tuple[jax.Array, jax.Array]:
        return _recurrent_seq_f32(qi, ki, vi, gi, bi, si, h0i, decay=decay, delta_rule=delta_rule)

    _, vjp_fn = jax.vjp(fwd_all, q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32),
                        h0, g, beta, skip_bh)
    dq, dk_out, dv_out, dh0, dg, dbeta, dskip = vjp_fn((dout.astype(jnp.float32), dh_final))
    rets: list[jax.Array] = [dq.astype(q.dtype), dk_out.astype(k.dtype), dv_out.astype(v.dtype)]
    if has_state_out:
        rets.append(dh0.reshape(bh, dk * dv))
    if dg is not None:
        rets.append(dg)
    if dbeta is not None:
        rets.append(dbeta)
    if dskip is not None:
        rets.append(dskip)
    return tuple(rets)


def recurrence_bwd(q: jax.Array, k: jax.Array, v: jax.Array, dout: jax.Array,
                   h_states: jax.Array, *extra: jax.Array, decay: str = "per_head",
                   delta_rule: bool = True, has_skip: bool = False, has_state_in: bool = True,
                   has_state_out: bool = False, num_heads: int = 1, accurate: bool = False,
                   uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_bwd` reverse recurrent backward."""
    return _emit(
        "rime.recurrence_bwd", _recurrence_bwd_decomp, q, k, v, dout, h_states, *extra,
        decay=decay, delta_rule=delta_rule, has_skip=has_skip, has_state_in=has_state_in,
        has_state_out=has_state_out, num_heads=num_heads, accurate=accurate, uses_pdl=uses_pdl)


def _chunk_bwd_dq_dh_decomp(*operands: jax.Array, decay: str, delta_rule: bool,
                            has_state_out: bool, requested_chunk_size: int,
                            requested_value_block: int, accurate: bool,
                            uses_pdl: bool) -> tuple[jax.Array, ...]:
    del requested_value_block, accurate, uses_pdl
    q, k, dout = operands[:3]
    bh, seq, dk = q.shape
    dv = dout.shape[2]
    chunk = requested_chunk_size if requested_chunk_size > 0 else 64
    nchunks = seq // chunk
    (w_wy, g_opt, dh_opt), _ = _take_optional(operands, 3, delta_rule, decay != "none", has_state_out)
    g = g_opt.astype(jnp.float32) if g_opt is not None else None
    dh_final = dh_opt.astype(jnp.float32) if dh_opt is not None else jnp.zeros((bh, dk, dv), jnp.float32)
    qc = q.astype(jnp.float32).reshape(bh, nchunks, chunk, dk)
    kc = k.astype(jnp.float32).reshape(bh, nchunks, chunk, dk)
    doc = dout.astype(jnp.float32).reshape(bh, nchunks, chunk, dv)
    wc = w_wy.astype(jnp.float32).reshape(bh, nchunks, chunk, dk) if w_wy is not None else jnp.zeros_like(kc)
    gc = g.reshape(bh, nchunks, chunk, *g.shape[2:]) if g is not None else None

    def rev_chunk(dh: jax.Array, xs: tuple[jax.Array, ...]) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
        q_c, k_c, do_c, w_c, g_c = xs
        dv_c = do_c
        dh_prev = dh + jnp.einsum("btk,btv->bkv", q_c, do_c)
        if delta_rule:
            dh_prev = dh_prev - jnp.einsum("btk,btv->bkv", w_c, jnp.einsum("btk,bkv->btv", k_c, dh))
        if decay == "per_head" and g is not None:
            dh_prev = dh_prev * jnp.exp2(g_c[:, -1, None, None])
        elif decay == "per_key_dim" and g is not None:
            dh_prev = dh_prev * jnp.exp2(g_c[:, -1, :, None])
        return dh_prev, (dh, dv_c)

    dummy_g = jnp.zeros((nchunks, bh, chunk), jnp.float32)
    dh0, (dh_chunks, dv_chunks) = lax.scan(
        rev_chunk,
        dh_final,
        (
            jnp.flip(qc.swapaxes(0, 1), axis=0),
            jnp.flip(kc.swapaxes(0, 1), axis=0),
            jnp.flip(doc.swapaxes(0, 1), axis=0),
            jnp.flip(wc.swapaxes(0, 1), axis=0),
            jnp.flip(gc.swapaxes(0, 1), axis=0) if gc is not None else dummy_g,
        ),
    )
    dh_chunks = jnp.flip(dh_chunks, axis=0).swapaxes(0, 1)
    dv_out = jnp.flip(dv_chunks, axis=0).swapaxes(0, 1).reshape(bh, seq, dv).astype(dout.dtype)
    return dh_chunks, dh0, dv_out


def recurrence_chunk_bwd_dq_dh(
    q: jax.Array, k: jax.Array, dout: jax.Array, *rest: jax.Array,
    decay: str = "per_head", delta_rule: bool = True, has_state_out: bool = False,
    requested_chunk_size: int = 0, requested_value_block: int = 0,
    accurate: bool = False, uses_pdl: bool = False,
) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_chunk_bwd_dq_dh`."""
    return _emit(
        "rime.recurrence_chunk_bwd_dq_dh", _chunk_bwd_dq_dh_decomp, q, k, dout, *rest,
        decay=decay, delta_rule=delta_rule, has_state_out=has_state_out,
        requested_chunk_size=int(requested_chunk_size),
        requested_value_block=int(requested_value_block),
        accurate=accurate, uses_pdl=uses_pdl,
    )


def _chunk_bwd_wy_key_decomp(*operands: jax.Array, decay: str, delta_rule: bool,
                             requested_chunk_size: int, requested_value_block: int,
                             accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    del requested_chunk_size, requested_value_block, accurate, uses_pdl
    q, k, v, dout, h_chunks, dh_chunks, dv_in = operands[:7]
    g = operands[7].astype(jnp.float32) if decay != "none" else None
    bh, seq, dk = q.shape
    nchunks = h_chunks.shape[1]
    chunk = seq // nchunks
    h_in = jnp.concatenate([jnp.zeros((bh, 1, dk, v.shape[2]), jnp.float32), h_chunks[:, :-1]], axis=1)
    # Leading-term chunked dQ, dK, dW (exact through h_in/dh_chunks).
    doc = dout.astype(jnp.float32).reshape(bh, nchunks, chunk, v.shape[2])
    dq = jnp.einsum("bctv,bckv->bctk", doc, h_in).reshape(bh, seq, dk).astype(q.dtype)
    vc = v.astype(jnp.float32).reshape(bh, nchunks, chunk, v.shape[2])
    dk_out = jnp.einsum(
        "bctv,bckv->bctk", vc, dh_chunks.astype(jnp.float32),
    ).reshape(bh, seq, dk).astype(k.dtype)
    dw = jnp.einsum(
        "bctv,bckv->bctk", dv_in.astype(jnp.float32).reshape(bh, nchunks, chunk, v.shape[2]), h_in,
    ).reshape(bh, seq, dk).astype(k.dtype)
    if g is not None:
        dg = jnp.zeros_like(g)
        return (dq, dk_out, dw, dg) if delta_rule else (dq, dk_out, dg)
    return (dq, dk_out, dw) if delta_rule else (dq, dk_out)


def recurrence_chunk_bwd_wy_key(*operands: jax.Array, decay: str = "per_head",
                                delta_rule: bool = True, requested_chunk_size: int = 0,
                                requested_value_block: int = 0, accurate: bool = False,
                                uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.recurrence_chunk_bwd_wy_key`."""
    return _emit("rime.recurrence_chunk_bwd_wy_key", _chunk_bwd_wy_key_decomp, *operands, decay=decay,
                 delta_rule=delta_rule, requested_chunk_size=requested_chunk_size,
                 requested_value_block=requested_value_block, accurate=accurate, uses_pdl=uses_pdl)


def _conv1d_fwd_core(x: jax.Array, w: jax.Array, bias: jax.Array | None,
                     state_in: jax.Array | None, *, has_silu: bool) -> tuple[jax.Array, jax.Array]:
    # x: [B, T, C], w: [C, W] f32, state_in: [B, W-1, C]
    bsz, seq, channels = x.shape
    w_len = w.shape[1]
    state_len = w_len - 1
    xf = x.astype(jnp.float32)
    wf = w.astype(jnp.float32)
    prefix = (state_in.astype(jnp.float32) if state_in is not None
              else jnp.zeros((bsz, state_len, channels), dtype=jnp.float32))
    padded = jnp.concatenate([prefix, xf], axis=1)  # [B, T + W - 1, C]
    acc = padded[:, :seq, :] * wf[:, 0][None, None, :]
    for tap in range(1, w_len):
        acc = acc + padded[:, tap:tap + seq, :] * wf[:, tap][None, None, :]
    if bias is not None:
        acc = acc + bias.astype(jnp.float32)[None, None, :]
    if has_silu:
        acc = _silu_f32(acc)
    state_out = padded[:, seq:, :] if state_len > 0 else jnp.zeros((bsz, 0, channels), dtype=jnp.float32)
    return acc, state_out


def _depthwise_conv1d_fwd_decomp(*operands: jax.Array, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool,
                                 accurate: bool, uses_pdl: bool) -> CompositeOut:
    del accurate, uses_pdl
    x, w = operands[:2]
    (bias, state_in), _ = _take_optional(operands, 2, has_bias, has_state_in)
    y, state_out = _conv1d_fwd_core(x, w, bias, state_in, has_silu=has_silu)
    return (y.astype(x.dtype), state_out.astype(x.dtype)) if has_state_out else y.astype(x.dtype)


def depthwise_conv1d_fwd(x: jax.Array, weight: jax.Array, *, bias: jax.Array | None = None,
                         state_in: jax.Array | None = None, has_silu: bool = False,
                         has_state_out: bool = False, accurate: bool = False,
                         uses_pdl: bool = False) -> CompositeOut:
    """Emit `rime.depthwise_conv1d_fwd` over `[B, T, C]` with `[C, W]` f32 taps."""
    ops = [a for a in (x, weight, bias, state_in) if a is not None]
    return _emit("rime.depthwise_conv1d_fwd", _depthwise_conv1d_fwd_decomp, *ops,
                 has_bias=bias is not None, has_silu=has_silu, has_state_in=state_in is not None,
                 has_state_out=has_state_out, accurate=accurate, uses_pdl=uses_pdl)


def _depthwise_conv1d_bwd_decomp(*operands: jax.Array, has_bias: bool, has_silu: bool,
                                 has_state_in: bool, has_state_out: bool,
                                 accurate: bool, uses_pdl: bool) -> tuple[jax.Array, ...]:
    del accurate, uses_pdl
    x, w, dy = operands[:3]
    (bias, state_in, dstate_out), _ = _take_optional(operands, 3, has_bias, has_state_in, has_state_out)

    def fwd_fn(xi: jax.Array, wi: jax.Array, bi: jax.Array | None,
               si: jax.Array | None) -> tuple[jax.Array, jax.Array]:
        return _conv1d_fwd_core(xi, wi, bi, si, has_silu=has_silu)

    _, vjp_fn = jax.vjp(fwd_fn, x.astype(jnp.float32), w.astype(jnp.float32),
                        bias.astype(jnp.float32) if bias is not None else None,
                        state_in.astype(jnp.float32) if state_in is not None else None)
    ds_cot = (dstate_out.astype(jnp.float32) if dstate_out is not None
              else jnp.zeros((x.shape[0], w.shape[1] - 1, x.shape[2]), dtype=jnp.float32))
    dx, dw, db, dsin = vjp_fn((dy.astype(jnp.float32), ds_cot))
    rets: list[jax.Array] = [dx, dw]
    if db is not None:
        rets.append(db)
    if dsin is not None:
        rets.append(dsin)
    return tuple(rets)


def depthwise_conv1d_bwd(x: jax.Array, weight: jax.Array, dy: jax.Array, *,
                         bias: jax.Array | None = None, state_in: jax.Array | None = None,
                         d_state_out: jax.Array | None = None, has_silu: bool = False,
                         accurate: bool = False, uses_pdl: bool = False) -> tuple[jax.Array, ...]:
    """Emit `rime.depthwise_conv1d_bwd` returning `(dx, dw, [db], [dstate_in])` in f32."""
    ops = [a for a in (x, weight, dy, bias, state_in, d_state_out) if a is not None]
    return _emit("rime.depthwise_conv1d_bwd", _depthwise_conv1d_bwd_decomp, *ops,
                 has_bias=bias is not None, has_silu=has_silu, has_state_in=state_in is not None,
                 has_state_out=d_state_out is not None, accurate=accurate, uses_pdl=uses_pdl)


__all__ = [
    "COMPOSITE_NAMES",
    "COMPOSITE_VERSION",
    "DEFAULT_NORM_BWD_GROUPS",
    "DEFAULT_SCAN_THREADS",
    "SCAN_TILE_ELEMS",
    "attention",
    "attention_decode_direct",
    "attention_decode_merge",
    "attention_decode_split_kv",
    "block_quantize",
    "chunked_prefix_scan",
    "depthwise_conv1d_bwd",
    "depthwise_conv1d_fwd",
    "gather_row",
    "gemm",
    "grouped_gmm",
    "grouped_tgmm",
    "linear_ce",
    "linear_ce_merge",
    "mhc_collapsed_norm",
    "mhc_stream_mix",
    "mixed_sources",
    "qsa_attention_bwd",
    "qsa_attention_fwd",
    "recurrence",
    "recurrence_bwd",
    "recurrence_chunk_bwd_dq_dh",
    "recurrence_chunk_bwd_wy_key",
    "recurrence_step",
    "recurrence_step_pool",
    "reduction",
    "router",
    "row_chain",
    "row_norm_bwd",
    "row_norm_fwd",
    "sinkhorn",
    "splitk_gemv",
    "splitk_gemv_merge",
    "swiglu",
    "top_k_mask",
]
