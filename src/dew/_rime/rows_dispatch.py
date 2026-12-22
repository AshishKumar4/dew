"""Rime StableHLO composite forward/backward dispatch helpers for Dew row kernels."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Protocol

import jax
import jax.numpy as jnp

from dew._rime import composites
from dew.nn.kernels import generation
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.selection import Kernel, Requirement
from dew.nn.precision import EXACT_FLOAT32


class _NormSpec(Protocol):
    @property
    def epsilon(self) -> float: ...
    @property
    def offset(self) -> bool: ...
    @property
    def after_cast(self) -> bool: ...
    @property
    def inverse_rounded(self) -> bool: ...
    @property
    def weight_first(self) -> bool: ...
    @property
    def activation(self) -> str: ...
    @property
    def gate_first(self) -> bool: ...
    @property
    def rounded(self) -> bool: ...


def rime_ready() -> bool:
    """Whether `rime.*` composites are supported by the active JAX runtime."""
    return composites.rime_composites_supported()


def rime_kernel[C](supports: tuple[Requirement[C], ...], fits: Callable[[C], bool],
                   detail: str) -> Kernel[C]:
    """Build a selector `Kernel('rime', ...)` gated on runtime composite support and `fits`."""
    return Kernel[C](
        "rime",
        (
            *supports,
            Requirement("rime_runtime", lambda _: rime_ready(),
                        "the active JAX build does not support Rime composites across vmap/checkify",
                        row=INHERENT),
            Requirement("rime_contract", fits, detail, row=INHERENT),
        ),
    )


def _flat_opt(value: jax.Array | None) -> jax.Array | None:
    return None if value is None else value.reshape(-1, value.shape[-1])


def _gate_form(has_gate: bool, gate_first: bool, rounded: bool) -> str:
    if not has_gate:
        return "none"
    if gate_first:
        return "gate_first_rounded" if rounded else "gate_first"
    return "gate_after_rounded" if rounded else "gate_after"


def rime_rms_fwd(x: jax.Array, branch: jax.Array | None, scale: jax.Array | None,
                 gate: jax.Array | None, inject: jax.Array | None,
                 norm: _NormSpec) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Run RMSNorm / stream RMSNorm / gated RMSNorm forward via `rime.row_norm_fwd`."""
    x_2d = x.reshape(-1, x.shape[-1])
    br_2d, g_2d = _flat_opt(branch), _flat_opt(gate)
    w_io = None if scale is None else scale.astype(x.dtype)
    residual = "none" if br_2d is None else ("injected" if inject is not None else "add")
    weight_period = w_io.shape[0] if (w_io is not None and w_io.ndim == 2) else 1
    inject_group = (x_2d.shape[0] // br_2d.shape[0]) if (br_2d is not None and inject is not None) else 1
    accurate = generation.numerics().forms == "accurate"
    out = composites.row_norm_fwd(
        x_2d, kind="rmsnorm", weight=w_io, branch=br_2d,
        inject=None if inject is None else inject.reshape(-1).astype(jnp.float32), gate=g_2d,
        residual=residual, gate_form=_gate_form(g_2d is not None, norm.gate_first, norm.rounded),
        gate_activation=norm.activation, weight_offset=norm.offset, after_cast=norm.after_cast,
        inverse_rounded=norm.inverse_rounded, weight_first=norm.weight_first,
        weight_period=weight_period, inject_group_size=inject_group,
        eps=norm.epsilon, accurate=accurate)
    if residual == "none":
        y, msq = out
        return (x, y.reshape(x.shape)), msq
    y, stream, msq = out
    return (stream.reshape(x.shape), y.reshape(x.shape)), msq


def rime_rms_bwd(stream: jax.Array, scale: jax.Array | None, gate: jax.Array | None,
                 mean_square: jax.Array, dy: jax.Array, ds: jax.Array | None, norm: _NormSpec,
                 branch: jax.Array | None = None) -> tuple[
                     jax.Array, jax.Array | None, jax.Array | None, jax.Array | None, tuple[()]]:
    """Run RMSNorm / stream RMSNorm / gated RMSNorm backward via `rime.row_norm_bwd`."""
    s_2d, dy_2d = stream.reshape(-1, stream.shape[-1]), dy.reshape(-1, dy.shape[-1])
    g_2d, ds_2d, br_2d = _flat_opt(gate), _flat_opt(ds), _flat_opt(branch)
    w_io = None if scale is None else scale.astype(stream.dtype)
    residual = "injected" if br_2d is not None else "none"
    weight_period = w_io.shape[0] if (w_io is not None and w_io.ndim == 2) else 1
    inject_group = (s_2d.shape[0] // br_2d.shape[0]) if br_2d is not None else 1
    accurate = generation.numerics().forms == "accurate"
    bwd_out = composites.row_norm_bwd(
        s_2d, dy_2d, mean_square.astype(jnp.float32), weight=w_io, gate=g_2d, d_stream=ds_2d,
        branch=br_2d, kind="rmsnorm", residual=residual,
        gate_form=_gate_form(g_2d is not None, norm.gate_first, norm.rounded),
        gate_activation=norm.activation, weight_offset=norm.offset, after_cast=norm.after_cast,
        inverse_rounded=norm.inverse_rounded, weight_first=norm.weight_first,
        weight_period=weight_period, inject_group_size=inject_group, accurate=accurate)
    cursor = 0
    dx = bwd_out[cursor].reshape(stream.shape)
    cursor += 1
    dgate = None
    if gate is not None:
        dgate = bwd_out[cursor].reshape(gate.shape)
        cursor += 1
    dinject = None
    if branch is not None:
        dinject = bwd_out[cursor].reshape(stream.shape[:-1])
        cursor += 1
    dscale = None if scale is None else jnp.sum(bwd_out[cursor].reshape(-1, *scale.shape), axis=0)
    return dx, dgate, dscale, dinject, ()


def rime_collapsed_fwd(streams: jax.Array, pre: jax.Array, scale: jax.Array | None,
                       norm: _NormSpec) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Run collapsed hyper-connection read + RMSNorm forward via `rime.mhc_collapsed_norm`."""
    *lead, parts, width = streams.shape
    rows = math.prod(lead)
    x_2d = streams.reshape(rows, parts * width)
    pre_2d = pre.reshape(rows, parts).astype(jnp.float32)
    w_io = None if scale is None else scale.astype(streams.dtype)
    extra = () if w_io is None else (w_io,)
    accurate = generation.numerics().forms == "accurate"
    y, read, msq = composites.mhc_collapsed_norm(
        x_2d, pre_2d, *extra, streams=parts, backward=False, has_weight=w_io is not None,
        weight_offset=norm.offset, after_cast=norm.after_cast, eps=norm.epsilon, accurate=accurate)
    shape = (*lead, width)
    return (read.reshape(shape), y.reshape(shape)), msq


def rime_collapsed_bwd(streams: jax.Array, pre: jax.Array, scale: jax.Array | None,
                       mean_square: jax.Array, dy: jax.Array, dread: jax.Array | None,
                       norm: _NormSpec) -> tuple[jax.Array, jax.Array, jax.Array | None, tuple[()]]:
    """Run collapsed hyper-connection read + RMSNorm backward via `rime.mhc_collapsed_norm`."""
    *lead, parts, width = streams.shape
    rows = math.prod(lead)
    x_2d = streams.reshape(rows, parts * width)
    pre_2d = pre.reshape(rows, parts).astype(jnp.float32)
    w_io = None if scale is None else scale.astype(streams.dtype)
    extra: list[jax.Array] = [dy.reshape(rows, width), mean_square.astype(jnp.float32)]
    if w_io is not None:
        extra.append(w_io)
    if dread is not None:
        extra.append(dread.reshape(rows, width))
    accurate = generation.numerics().forms == "accurate"
    bwd_out = composites.mhc_collapsed_norm(
        x_2d, pre_2d, *extra, streams=parts, backward=True, has_weight=w_io is not None,
        weight_offset=norm.offset, after_cast=norm.after_cast, has_read_cotangent=dread is not None,
        accurate=accurate)
    dstreams = bwd_out[0].reshape(streams.shape)
    dpre = bwd_out[1].reshape(pre.shape)
    dscale = None if scale is None else jnp.sum(bwd_out[2].reshape(-1, *scale.shape), axis=0)
    return dstreams, dpre, dscale, ()


def rime_swiglu_fwd(gate: jax.Array, up: jax.Array | None = None) -> jax.Array:
    """Run SwiGLU forward (apart or packed) via `rime.swiglu`."""
    accurate = generation.numerics().forms == "accurate"
    if up is None:
        y = composites.swiglu(gate, layout="packed", backward=False, accurate=accurate)
    else:
        y = composites.swiglu(gate, up, layout="apart", backward=False, accurate=accurate)
    assert isinstance(y, jax.Array)
    return y


def rime_swiglu_bwd(gate: jax.Array, up: jax.Array | None,
                    dy: jax.Array) -> composites.CompositeOut:
    """Run SwiGLU backward (apart or packed) via `rime.swiglu`."""
    accurate = generation.numerics().forms == "accurate"
    if up is None:
        return composites.swiglu(gate, dy.astype(gate.dtype), layout="packed", backward=True,
                                 accurate=accurate)
    return composites.swiglu(gate, up, dy, layout="apart", backward=True, accurate=accurate)


def rime_sinkhorn_fwd(logits: jax.Array, size: int, iters: int, eps: float) -> jax.Array:
    """Run softmax + Sinkhorn forward via `rime.sinkhorn`."""
    rows = math.prod(logits.shape[:-2])
    accurate = generation.numerics().forms == "accurate"
    out = composites.sinkhorn(
        logits.reshape(rows, size * size), dim=size, iters=iters, backward=False,
        eps=eps, accurate=accurate)
    return out.reshape(logits.shape)


def rime_sinkhorn_bwd(logits: jax.Array, cotangent: jax.Array, size: int, iters: int,
                      eps: float) -> jax.Array:
    """Run softmax + Sinkhorn backward via `rime.sinkhorn`."""
    rows = math.prod(logits.shape[:-2])
    accurate = generation.numerics().forms == "accurate"
    pulled = composites.sinkhorn(
        logits.reshape(rows, size * size), cotangent.astype(logits.dtype).reshape(rows, size * size),
        dim=size, iters=iters, backward=True, eps=eps, accurate=accurate)
    return pulled.reshape(logits.shape)


def rime_memory_blend_fwd(lanes: jax.Array, mixing: jax.Array, rate: jax.Array,
                          total: jax.Array) -> jax.Array:
    """Run same-dtype cross-pass memory blend forward via `rime.mhc_stream_mix`."""
    size, width = lanes.shape[0], total.shape[-1]
    rows_n = math.prod(total.shape[:-1])
    row_lanes = lanes.reshape(size, rows_n, width).transpose(1, 0, 2).reshape(rows_n, size * width)
    out = composites.mhc_stream_mix(
        row_lanes, mixing.reshape(rows_n, size * size).astype(jnp.float32),
        rate.reshape(rows_n, size).astype(jnp.float32), total.reshape(rows_n, width),
        kind="memory_blend", streams=size, backward=False)
    assert isinstance(out, jax.Array)
    return out.reshape(rows_n, size, width).transpose(1, 0, 2).reshape(lanes.shape)


def rime_memory_blend_bwd(lanes: jax.Array, mixing: jax.Array, rate: jax.Array,
                          total: jax.Array, cotangent: jax.Array) -> tuple[jax.Array, ...]:
    """Run same-dtype cross-pass memory blend backward via `rime.mhc_stream_mix`."""
    size, width = lanes.shape[0], total.shape[-1]
    rows_n = math.prod(total.shape[:-1])
    flat_lanes = lanes.reshape(size, rows_n, width)
    flat_mixing = mixing.reshape(rows_n, size * size).astype(jnp.float32)
    flat_rate = rate.reshape(rows_n, size).astype(jnp.float32)
    flat_total = total.reshape(rows_n, width)
    flat = cotangent.reshape(size, rows_n, width)
    row_cot = flat.transpose(1, 0, 2).reshape(rows_n, size * width).astype(lanes.dtype)
    dlanes_row, dtotal_row = composites.mhc_stream_mix(
        row_cot, flat_mixing, flat_rate, kind="memory_blend", streams=size, backward=True)
    dlanes = dlanes_row.reshape(rows_n, size, width).transpose(1, 0, 2)
    wide = functools.partial(jnp.einsum, precision=EXACT_FLOAT32, preferred_element_type=jnp.float32)
    matrices = flat_mixing.reshape(rows_n, size, size)
    dmixing = (1 - flat_rate)[..., None] * wide("itd,jtd->tij", flat, flat_lanes)
    mixed = wide("tij,jtd->itd", matrices, flat_lanes)
    drate = wide("itd,itd->ti", flat, flat_total.astype(jnp.float32)[None] - mixed)
    return (dlanes.reshape(lanes.shape), dmixing.reshape(mixing.shape), drate.reshape(rate.shape),
            dtotal_row.reshape(total.shape))
