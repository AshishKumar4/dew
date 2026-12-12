"""Qwix int8 activation-quantized attention on the template's anchored walk (straight-through VJP)."""

import dataclasses
from collections.abc import Callable

import jax
import jax.numpy as jnp

from dew._cache import unintercepted
from dew._facts import traced_fact
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Reverse, Statement, bind, with_gradients_formed
from dew.nn.kernels.templates import attention_route
from dew.nn.kernels.templates.attention import Hooks, KeySpans, Kind, dense, score_modded
from dew.nn.kernels.templates.hooks import FieldHook, Hook, Side
from dew.nn.precision import float32_einsum, products_quantized


@traced_fact
def owner():
    """Active Qwix `dot_general` rule at the calling module, or None."""
    if not products_quantized():
        return None
    from qwix import pallas as qwix_pallas

    return qwix_pallas.get_current_rule("dot_general")


def quantizing():
    """Active Qwix rule that quantizes activation-activation products (`not whole(rule)`), or None."""
    rule = owner()
    return None if rule is None or whole(rule) else rule


def whole(rule) -> bool:
    """Whether `rule` leaves activation-activation products unquantized."""
    return rule.act_qtype is None or rule.weight_qtype is None


def takes(rule) -> bool:
    """Whether `rule` is dynamic per-channel absmax int8 activation quantization supported by this module."""
    from qwix import QtRule

    forward = (jnp.dtype(rule.act_qtype) == jnp.dtype(jnp.int8)
               and rule.act_calibration_method in (None, "absmax") and not rule.act_static_scale
               and rule.tile_size is None)
    if not isinstance(rule, QtRule):
        return forward
    return (forward and rule.bwd_qtype is None and not rule.disable_channelwise_axes
            and not rule.additional_qt_config)


BOUND = 127.5
PER_BOUND = 1 / BOUND


def codes(x: jax.Array, axis: int) -> tuple[jax.Array, jax.Array]:
    """Symmetric int8 codes (in `x.dtype`) and per-channel fp32 absmax scales along `axis`."""
    wide = x.astype(jnp.float32)
    scale = jnp.max(jnp.abs(wide), axis=axis, keepdims=True) * PER_BOUND
    scale = jnp.where(scale < jnp.sqrt(jnp.finfo(jnp.float32).tiny), 1.0, scale)
    return jnp.clip(jnp.round(wide / scale), -128, 127).astype(x.dtype), scale


@dataclasses.dataclass(frozen=True)
class Scaled(FieldHook):
    """Score hook applying `(query_scale, key_scale)` before optional inner `score_mod`."""

    score_mod: Callable | None = None

    def __call__(self, logits: jax.Array, q_pos: jax.Array, k_pos: jax.Array, query_scale: jax.Array,
                 key_scale: jax.Array, *params: jax.Array) -> jax.Array:
        scaled = logits * query_scale * key_scale
        return scaled if self.score_mod is None else self.score_mod(scaled, q_pos, k_pos, *params)


def _operands(query: jax.Array, key: jax.Array, value: jax.Array) -> tuple:
    """Quantize scaled `query`, `key`, and `value` into codes and broadcastable per-head/column scales."""
    heads, width = query.shape[2:]
    group = heads // key.shape[2]
    scaled = query / jnp.sqrt(width).astype(query.dtype)
    query_codes, query_scale = codes(scaled, -1)
    key_codes, key_scale = codes(key, -1)
    value_codes, value_scale = codes(value, 1)
    by_head = jnp.repeat(jnp.swapaxes(key_scale[..., 0], 1, 2), group, axis=1)
    columns = jnp.repeat(value_scale, group, axis=2) * PER_BOUND
    return (query_codes, key_codes, value_codes, jnp.swapaxes(query_scale[..., 0], 1, 2), by_head, columns)


def _attending(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
               hooks: Hooks) -> jax.Array:
    """The forward: the codes on the template's anchored walk (`attention_route.rounded`), the weights
    rounded at each row's maximum, the output taken by the values' columns' scales."""
    query_codes, key_codes, value_codes, query_scale, key_scale, columns = _operands(query, key, value)
    sides = (Side(query_scale, Kind.QUERY), Side(key_scale, Kind.KEY), *hooks.score.sides)
    coded = Hooks(score=Hook(Scaled(hooks.score.fn), sides),
                  rounds=BOUND)
    out = attention_route.rounded(query_codes, key_codes, value_codes, spans, coded)
    return (out.astype(jnp.float32) * columns).astype(query.dtype)


def _straight_through(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                      hooks: Hooks) -> jax.Array:
    """The call densely as Qwix's straight-through rule over its original residuals differentiates it, whose
    derivative alone the backward takes (`_attend_backward`): the logits the whole product plus its
    quantized one's difference from it, held constant, so the weights are the quantized logits'; the
    values' product the whole one, its weights' and values' gradients each the other's original operand."""
    batch, queries, heads, width = query.shape
    kv_heads, keys = key.shape[2], spans.keys
    query_codes, key_codes, _, query_scale, key_scale, _ = _operands(query, key, value)
    scaled = query / jnp.sqrt(width).astype(query.dtype)

    def products(left: jax.Array, right: jax.Array) -> jax.Array:
        grouped = left.reshape(batch, queries, kv_heads, heads // kv_heads, width)
        return float32_einsum("bqhgd,bkhd->bhgqk", grouped, right,
                              preferred_element_type=jnp.float32).reshape(batch, heads, queries, keys)

    whole = products(scaled, key)
    quantized = products(query_codes, key_codes) * query_scale[..., None] * key_scale[:, :, None, :]
    logits = whole + jax.lax.stop_gradient(quantized - whole)
    logits = jnp.where(dense(spans)[:, None], score_modded(logits, hooks), -jnp.inf)
    peak = jnp.max(logits, axis=-1, keepdims=True)
    weights = jnp.exp(logits - jnp.where(jnp.isfinite(peak), peak, 0.0))
    total = jnp.sum(weights, axis=-1, keepdims=True)

    def valued(left: jax.Array, right: jax.Array) -> jax.Array:
        grouped = left.reshape(batch, kv_heads, heads // kv_heads, queries, keys)
        return float32_einsum("bhgqk,bkhd->bhgqd", grouped, right.astype(jnp.float32),
                              preferred_element_type=jnp.float32).reshape(batch, heads, queries, -1)

    seen = jnp.where(total > 0, total, 1.0)
    return jnp.swapaxes(valued(weights / seen, value), 1, 2).astype(query.dtype)


def _attend_forward(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                    hooks: Hooks) -> tuple[jax.Array, tuple]:
    """The forward, its residuals the call's own operands, spans and hooks."""
    return _attending(query, key, value, spans, hooks), (query, key, value, spans, hooks)


def _attend_backward(saved: tuple, dout: jax.Array) -> tuple:
    """The straight-through gradients (`_straight_through`) of the query, key, value and score parameters;
    the spans take none. Traced where the derivative is taken, with any quantization provider's interception
    off too (`attend`'s)."""

    def pulled(saved, dout):
        query, key, value, spans, hooks = saved
        _, pullback = jax.vjp(lambda q, k, v, h: _straight_through(q, k, v, spans, h), query, key, value,
                              hooks)
        *inputs, d_hooks = pullback(dout)
        (d_query, d_key, d_value), d_hooks = with_gradients_formed(tuple(inputs), d_hooks)
        return d_query, d_key, d_value, None, d_hooks

    return unintercepted(pulled)(saved, dout)


_attend = bind(
    Statement("test_a_quantized_attention_holds_its_reverse_orders",
              law=Reverse(_attend_forward, _attend_backward)),
    Realization(_attending, kind=KernelGlue()),
)
"""The template's forward over the codes (`_attending`), Qwix's straight-through backward
(`_straight_through`)."""


def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, hooks: Hooks) -> jax.Array:
    """Quantized attention forward (`attention_route.rounded`) and straight-through VJP (`unintercepted`)."""
    return unintercepted(_attend)(query, key, value, spans, hooks)
