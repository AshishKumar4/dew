"""Rime StableHLO composite forward/backward dispatch helpers for Dew row kernels."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Sequence
from typing import Protocol

import jax
import jax.numpy as jnp
import rime as _rime
from jax.typing import DTypeLike

from dew._rime import composites
from dew.nn.kernels import generation
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.selection import Kernel, Requirement


class _RimeNormCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def activation(self) -> str | None: ...
    @property
    def supplied_total(self) -> bool: ...
    @property
    def rime_spec(self) -> tuple[str, int, int, int | None] | None: ...


class _RimeSwigluCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def packed(self) -> bool: ...


class _RimeSinkhornCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def square(self) -> bool: ...
    @property
    def size(self) -> int: ...
    @property
    def iters(self) -> int: ...


class _RimeBlendCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def size(self) -> int: ...
    @property
    def matching_lanes_total(self) -> bool: ...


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


def target_sm() -> str | None:
    """Native CUDA SM tag (`sm_80`, `sm_90a`, `sm_100a`, ...) for the active lowering target, or None."""
    cap = generation.lowering_capability()
    if cap is None or cap < (8, 0):
        return None
    major, minor = cap
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


def io_dtype_tag(dtype: DTypeLike) -> str | None:
    """Map a Dew floating dtype to the native Rime planner IO tag, or None when unsupported."""
    dt = jnp.dtype(dtype)
    if dt == jnp.bfloat16:
        return "bf16"
    if dt == jnp.float16:
        return "f16"
    if dt == jnp.float32:
        return "f32"
    return None


def _accepts[**P, R](fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> bool:
    """Whether native Rime planner/emitter `fn` admits `(args, kwargs)` without a plan/spec error."""
    try:
        fn(*args, **kwargs)
    except ValueError:
        return False
    return True


def _accepts_dir(fn: Callable[..., _rime.GeneratedKernelDict], sm: str, io_dtype: str,
                 **kwargs: bool | int | str) -> bool:
    """Whether a native row emitter admits both `backward=False` and `backward=True`."""
    return (
        _accepts(fn, sm, io_dtype=io_dtype, backward=False, **kwargs)
        and _accepts(fn, sm, io_dtype=io_dtype, backward=True, **kwargs)
    )


@functools.lru_cache(maxsize=512)
def row_norm_planned(sm: str, io_dtype: str, *, residual: str = "none", gate_form: str = "none",
                     gate_activation: str = "silu", weight_period: int = 1,
                     inject_group_size: int = 1) -> bool:
    """Whether Rime's native `row_norm` planner admits both forward and backward for this config."""
    bwd_residual = "injected" if residual == "injected" else "none"
    return (
        _accepts(
            _rime.codegen_emit_row_norm_ptx, sm, kind="rmsnorm", io_dtype=io_dtype, backward=False,
            residual=residual, gate_form=gate_form, gate_activation=gate_activation,
            weight_period=weight_period, inject_group_size=inject_group_size,
        )
        and _accepts(
            _rime.codegen_emit_row_norm_ptx, sm, kind="rmsnorm", io_dtype=io_dtype, backward=True,
            residual=bwd_residual, gate_form=gate_form, gate_activation=gate_activation,
            weight_period=weight_period, inject_group_size=inject_group_size,
            has_stream_cotangent=residual != "none",
        )
    )


@functools.lru_cache(maxsize=512)
def collapsed_norm_planned(sm: str, io_dtype: str, streams: int) -> bool:
    """Whether Rime's native `mhc_collapsed_norm` planner admits forward and backward for `streams`."""
    return _accepts_dir(_rime.codegen_emit_mhc_collapsed_norm_ptx, sm, io_dtype, streams=streams)


@functools.lru_cache(maxsize=256)
def swiglu_planned(sm: str, io_dtype: str, packed: bool) -> bool:
    """Whether Rime's native `swiglu` planner admits forward and backward for `(io_dtype, packed)`."""
    return _accepts_dir(_rime.codegen_emit_swiglu_ptx, sm, io_dtype, packed=packed)


@functools.lru_cache(maxsize=512)
def sinkhorn_planned(sm: str, io_dtype: str, dim: int, iters: int) -> bool:
    """Whether Rime's native `sinkhorn` planner admits forward and backward for `(dim, iters)`."""
    return _accepts_dir(_rime.codegen_emit_sinkhorn_ptx, sm, io_dtype, dim=dim, iters=iters)


@functools.lru_cache(maxsize=512)
def memory_blend_planned(sm: str, io_dtype: str, streams: int) -> bool:
    """Whether Rime's native `mhc_stream_mix` planner admits `memory_blend` forward and backward."""
    return _accepts_dir(
        _rime.codegen_emit_mhc_stream_mix_ptx, sm, io_dtype, kind="memory_blend", streams=streams)


@functools.lru_cache(maxsize=256)
def router_planned(sm: str, top_k: int) -> bool:
    """Whether Rime's native `router` planner admits `top_k` on `sm`."""
    return _accepts(_rime.codegen_emit_router_ptx, sm, top_k=top_k)


@functools.lru_cache(maxsize=512)
def gather_row_planned(sm: str, io_dtype: str, kind: str, routes: int,
                       has_weights: bool, has_initial: bool) -> bool:
    """Whether Rime's native `gather_row` planner admits `(kind, routes, has_weights, has_initial)`."""
    return _accepts(
        _rime.codegen_emit_gather_row_ptx, sm, io_dtype=io_dtype, kind=kind,
        routes=routes, has_weights=has_weights, has_initial=has_initial)


@functools.lru_cache(maxsize=512)
def conv1d_planned(sm: str, batch: int, seq_len: int, channels: int, taps: int, io_dtype: str) -> bool:
    """Whether Rime's native recurrence planner admits `depthwise_conv1d` forward and backward."""
    return (
        _accepts(_rime.codegen_plan_recurrence_launch, sm, batch, seq_len, 1, 1, channels,
                 kind="conv1d_fwd", dtype=io_dtype, conv_width=taps)
        and _accepts(_rime.codegen_plan_recurrence_launch, sm, batch, seq_len, 1, 1, channels,
                     kind="conv1d_bwd", dtype=io_dtype, conv_width=taps)
    )


@functools.lru_cache(maxsize=512)
def recurrence_step_planned(sm: str, batch: int, heads: int, key_dim: int, value_dim: int,
                            io_dtype: str, *, decay: str = "per_head", delta_rule: bool = True,
                            has_skip: bool = False) -> bool:
    """Whether Rime's native recurrence planner admits `recurrence_step` on `sm`."""
    return _accepts(
        _rime.codegen_plan_recurrence_launch, sm, batch, 1, heads, key_dim, value_dim,
        kind="step", dtype=io_dtype, decay=decay, delta_rule=delta_rule,
        has_skip=has_skip, has_state_in=True, has_state_out=True)


type _ArrayLike = jax.Array | jax.ShapeDtypeStruct


def norm_rime_spec(x: _ArrayLike, scale: _ArrayLike | None, dtype: DTypeLike,
                   branch: _ArrayLike | None, gate: _ArrayLike | None, has_epilogue: bool,
                   inject: _ArrayLike | None) -> tuple[str, int, int, int | None] | None:
    """Extract Rime native-planner parameters for a norm call, or None when shapes/dtypes diverge."""
    x_dt = jnp.dtype(x.dtype)
    if (has_epilogue or jnp.dtype(dtype) != x_dt
            or any(jnp.dtype(op.dtype) != x_dt for op in (scale, gate, branch) if op is not None)):
        return None
    collapsed = (x.shape[-2] if x.ndim >= 2 else 0) if (branch is None and inject is not None) else None
    residual = "none" if branch is None else ("injected" if inject is not None else "add")
    period = scale.shape[0] if (scale is not None and scale.ndim == 2) else 1
    igroup = (x.shape[-2] if x.ndim >= 2 else 1) if (branch is not None and inject is not None) else 1
    return (residual, period, igroup, collapsed)


def plan_norm_case(case: _RimeNormCase, sm: str) -> bool:
    """Query Rime's native planner for a `NormCase` (`row_norm` or `mhc_collapsed_norm`)."""
    if case.supplied_total or case.rime_spec is None:
        return False
    tag = io_dtype_tag(case.dtypes[0])
    if tag is None:
        return False
    residual, weight_period, inject_group, collapsed = case.rime_spec
    if collapsed is not None:
        return collapsed_norm_planned(sm, tag, collapsed)
    return row_norm_planned(
        sm, tag, residual=residual,
        gate_form="none" if case.activation is None else "gate_after",
        gate_activation="silu" if case.activation is None else case.activation,
        weight_period=weight_period, inject_group_size=inject_group)


def plan_swiglu_case(case: _RimeSwigluCase, sm: str) -> bool:
    """Query Rime's native planner for a `SwigluCase`."""
    if len(set(case.dtypes)) != 1:
        return False
    tag = io_dtype_tag(case.dtypes[0])
    return tag is not None and swiglu_planned(sm, tag, case.packed)


def plan_sinkhorn_case(case: _RimeSinkhornCase, sm: str) -> bool:
    """Query Rime's native planner for a `SinkhornCase`."""
    if not case.square or case.size < 2 or case.iters < 1:
        return False
    tag = io_dtype_tag(case.dtypes[0])
    return tag is not None and sinkhorn_planned(sm, tag, case.size, case.iters)


def plan_blend_case(case: _RimeBlendCase, sm: str) -> bool:
    """Query Rime's native planner for a `BlendCase`."""
    if not case.matching_lanes_total or case.size < 1:
        return False
    tag = io_dtype_tag(case.dtypes[0])
    return tag is not None and memory_blend_planned(sm, tag, case.size)


def rime_planned[C](case: C, plan: Callable[[C, str], bool]) -> bool:
    """Whether the active target and JAX runtime admit `case` through Rime's native planner."""
    return rime_ready() and (sm := target_sm()) is not None and plan(case, sm)


def rime_kernel[C](supports: tuple[Requirement[C], ...], plan: Callable[[C, str], bool],
                   detail: str | Callable[[C], str], *, skip: tuple[str, ...] = ("capability",),
                   kind: str = "capability") -> Kernel[C]:
    """Build a selector `Kernel('rime', ...)` backed by the active CUDA target and native planner."""
    shared = tuple(req for req in supports if req.code not in skip)
    return Kernel[C](
        "rime",
        (
            *shared,
            Requirement(
                "rime_target",
                lambda _: target_sm() is not None,
                "Rime native kernels require a CUDA sm80+ lowering target",
                row=INHERENT,
            ),
            Requirement(
                "rime_runtime",
                lambda _: rime_ready(),
                "the active JAX build does not support Rime composites across vmap/checkify",
                row=INHERENT,
            ),
            Requirement(
                "rime_plan",
                lambda case: (sm := target_sm()) is not None and plan(case, sm),
                detail,
                row=INHERENT,
                kind=kind,
            ),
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


def rime_memory_blend_bwd(flat_mixing: jax.Array, flat_rate: jax.Array, flat_cot: jax.Array,
                          size: int, dtype) -> tuple[jax.Array, jax.Array]:
    """Run same-dtype cross-pass memory blend backward `(dlanes, dtotal)` via `rime.mhc_stream_mix`."""
    rows_n, width = flat_cot.shape[1], flat_cot.shape[2]
    row_cot = flat_cot.transpose(1, 0, 2).reshape(rows_n, size * width).astype(dtype)
    dlanes_row, dtotal_row = composites.mhc_stream_mix(
        row_cot, flat_mixing.astype(jnp.float32), flat_rate.astype(jnp.float32),
        kind="memory_blend", streams=size, backward=True)
    dlanes = dlanes_row.reshape(rows_n, size, width).transpose(1, 0, 2)
    return dlanes, dtotal_row.reshape(rows_n, width)
