"""Shared emitter, runtime capability check, and math/dtype utilities for `rime.*` composites."""

from __future__ import annotations

import contextlib
import contextvars
import functools
import math
from collections.abc import Callable, Iterator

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
"""The `rime.*` StableHLO composite names lowered by `librime_xla.a`."""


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


_PLANNING: contextvars.ContextVar[tuple[str, list[tuple[str, str | None]]] | None] = contextvars.ContextVar(
    "rime_planning", default=None)


@contextlib.contextmanager
def planned(target_sm: str) -> Iterator[list[tuple[str, str | None]]]:
    """Rime's own planner's verdict on each composite traced within, as XLA's pass plans it at its operands
    (`codegen_plan_xla_composite`): `(name, None)` where it takes the call, else `(name, its reason)`. Each
    composite traces its decomposition alone, so a caller asks the planner by tracing its launch abstractly
    (`jax.eval_shape`) with the very operands and attributes it would emit."""
    verdicts: list[tuple[str, str | None]] = []
    token = _PLANNING.set((target_sm, verdicts))
    try:
        yield verdicts
    finally:
        _PLANNING.reset(token)


def _verdict(target_sm: str, name: str, args: tuple, results, attrs: dict) -> str | None:
    """The planner's reason for refusing composite `name` at `args`, producing `results`; None where it takes it."""
    from rime import _rime

    def described(values):
        return [(jnp.dtype(value.dtype).name, tuple(value.shape)) for value in jax.tree.leaves(values)]

    plan = _rime.codegen_plan_xla_composite(target_sm, name, described(args), described(results), attrs)
    return None if plan["admitted"] else (plan["reason"] or "declined")


def _emit[T](name: str, decomposition: Callable[..., T], *args: jax.Array, **attrs: AttrInput) -> T:
    """Emit a version-1 `stablehlo.composite` op with normalized attributes; within `planned`, its decomposition
    and the planner's verdict on it instead."""
    clean = {k: v for k, raw in attrs.items() if (v := _normalize_attr(raw)) is not None}
    planning = _PLANNING.get()
    if planning is not None:
        out = decomposition(*args, **clean)
        target_sm, verdicts = planning
        verdicts.append((name, _verdict(target_sm, name, args, out, clean)))
        return out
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


@functools.lru_cache(maxsize=1)
def rime_composites_supported() -> bool:
    """Whether this JAX build supports `lax.composite` across `vmap` and `checkify` (post34+ Linux x86_64)."""
    from jax._src import checkify
    from jax._src.interpreters import batching
    from jax._src.lax.lax import composite_p

    return (
        composite_p in batching.fancy_primitive_batchers
        and composite_p in checkify.error_checks
    )


def _logistic_f32(x: jax.Array) -> jax.Array:
    """Logistic sigmoid in float32 without `jax.nn.sigmoid`."""
    return jnp.reciprocal(jnp.float32(1.0) + jnp.exp(-x))


def _silu_f32(x: jax.Array) -> jax.Array:
    return x * _logistic_f32(x)


def _gelu_tanh_f32(x: jax.Array) -> jax.Array:
    k = jnp.float32(math.sqrt(2.0 / math.pi))
    return jnp.float32(0.5) * x * (jnp.float32(1.0) + jnp.tanh(k * (x + jnp.float32(0.044715) * x * x * x)))


_IO_DTYPE_TAGS: dict[jnp.dtype, str] = {
    jnp.dtype(jnp.bfloat16): "bf16",
    jnp.dtype(jnp.float16): "f16",
    jnp.dtype(jnp.float32): "f32",
}

_DTYPE_TAGS: dict[jnp.dtype, str] = {
    **_IO_DTYPE_TAGS,
    jnp.dtype(jnp.float8_e4m3fn): "f8_e4m3fn",
    jnp.dtype(jnp.uint8): "u8",
}


def _dtype_tag(dtype: jnp.dtype) -> str:
    dt = jnp.dtype(dtype)
    tag = _DTYPE_TAGS.get(dt)
    if tag is None:
        raise ValueError(f"Unsupported Rime dtype tag for {dt}")
    return tag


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
