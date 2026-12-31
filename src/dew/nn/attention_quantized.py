"""Qwix int8 activation-quantized attention: its forward Rime's quantized launch (`rime.attention`'s A3:
int8 codes in the activations' dtype, each logit scaled by its query's and its key's scale before the cap,
its weights coded at each row's exact maximum), its derivatives, every order, Qwix's straight-through rule's
in XLA."""

import contextlib
import dataclasses

import jax
import jax.numpy as jnp

from dew._cache import unintercepted
from dew._rime.composites import attention as rime_attention, common as rime_common
from dew.nn import programs
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed
from dew.nn.precision import float32_einsum
from dew.nn.qwix_rules import qwix_rule

from .attention_masks import KeySpans, by_key_head, dense
from .attention_rime import rime_spans


def owner():
    """Active Qwix `dot_general` rule at the calling module, or None: where Qwix intercepts the products,
    under Dew's quantization or a model Qwix quantizes directly, its rule read through its fact, a module it
    leaves alone's None among its answers (`dew.nn.qwix_rules.qwix_rule`)."""
    return qwix_rule()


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


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Scored:
    """A quantized call's logits past the codes' product: its softcap, then its bias's `terms` in Rime's
    `form` (`rime_attention.Bias`, a band's beside its `origins`), none where `form` is None."""

    terms: tuple[jax.Array, ...] = ()
    origins: jax.Array | None = None
    form: str | None = dataclasses.field(default=None, metadata={"static": True})
    softcap: float | None = dataclasses.field(default=None, metadata={"static": True})
    meaning: bool = dataclasses.field(default=False, metadata={"static": True})
    fill: float | None = dataclasses.field(default=None, metadata={"static": True})

    @property
    def bias(self) -> rime_attention.Bias | None:
        return None if self.form is None else rime_attention.Bias(self.form, self.terms, self.origins)


def _attending(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
               scored: Scored) -> jax.Array:
    """The forward: the codes on Rime's quantized launch at unit logit scale, the weights coded at each
    row's maximum (`BOUND`), the output taken by the values' columns' scales, in the values' dtype."""
    query_codes, key_codes, value_codes, query_scale, key_scale, columns = _operands(query, key, value)
    mask, window, held = rime_spans(spans)
    with (rime_common.meaning() if scored.meaning else contextlib.nullcontext()):
        out = rime_attention.attention_surface(query_codes, key_codes, value_codes, scale=1.0, mask=mask,
                                               spans=held, window_size=window, fill=scored.fill,
                                               bias=scored.bias, softcap=scored.softcap,
                                               query_scales=query_scale, key_scales=key_scale, rounds=BOUND,
                                               reads=spans.reads, reached=spans.reached)[0]
    return (out * columns).astype(value.dtype)


def _straight_through(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans,
                      scored: Scored) -> jax.Array:
    """The call's meaning, densely as Qwix's straight-through rule over its original operands differentiates
    it, whose derivatives alone the call takes (`_attend`): the logits the whole product plus its quantized
    one's difference from it, held constant, so the weights are the quantized logits'; the values' product
    the whole one, its weights' and values' derivatives each the other's original operand, its output in the
    values' dtype as the forward's."""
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
    if scored.softcap is not None:
        logits = scored.softcap * jnp.tanh(logits / scored.softcap)
    if (bias := scored.bias) is not None:
        logits = logits + bias.logits(bias.terms, jnp.arange(keys, dtype=jnp.int32))
    hidden = jnp.float32(-jnp.inf if scored.fill is None else scored.fill)
    logits = jnp.where(by_key_head(dense, spans), logits, hidden)
    peak = jnp.max(logits, axis=-1, keepdims=True)
    weights = jnp.exp(logits - jnp.where(jnp.isfinite(peak), peak, 0.0))
    total = jnp.sum(weights, axis=-1, keepdims=True)

    def valued(left: jax.Array, right: jax.Array) -> jax.Array:
        grouped = left.reshape(batch, kv_heads, heads // kv_heads, queries, keys)
        return float32_einsum("bhgqk,bkhd->bhgqd", grouped, right.astype(jnp.float32),
                              preferred_element_type=jnp.float32).reshape(batch, heads, queries, -1)

    seen = jnp.where(total > 0, total, 1.0)
    return jnp.swapaxes(valued(weights / seen, value), 1, 2).astype(value.dtype)


def _attend_pulled(saved: tuple, operands: tuple, dout: jax.Array, live: tuple[int, ...]) -> tuple:
    """The call's first-order reverse, its meaning's (`_straight_through`) pulled back from the operands
    themselves, which the forward saves nothing beside (no `[B, H, Q, K]` weights held to the backward): the
    meaning differentiated in the operands' leaves at `live` alone (`programs.holes`), so a frozen query, key
    or bias forms no cotangent; the live bias terms' gradients formed with the live query's, key's and
    value's cotangents (`with_gradients_formed`), the operands' first leaves."""
    del saved
    leaves = jax.tree.leaves(operands)
    moving, fill = programs.holes(operands, [index in live for index in range(len(leaves))])
    _, pullback = jax.vjp(lambda *values: _straight_through(*fill(values)), *moving)
    pulled = pullback(dout)
    inputs = len(jax.tree.leaves(operands[:3]))
    formed = with_gradients_formed(tuple(c for index, c in zip(live, pulled, strict=True) if index < inputs),
                                   tuple(c for index, c in zip(live, pulled, strict=True) if index >= inputs))
    return (*formed[0], *formed[1])


_attend = bind(Statement("test_a_quantized_attention_holds_every_order", meaning=_straight_through),
               Realization(_attending, kind=KernelGlue(), pulled=_attend_pulled))
"""Rime's quantized forward (`_attending`), its derivatives, every order, Qwix's straight-through rule's
(`_straight_through`), its first-order reverse that rule's pullback (`_attend_pulled`), each traced with
Qwix's dispatch suspended as its call was (`attend`'s `unintercepted`, which every rule of the call carries
wherever JAX traces it, `dew.nn.derivatives._InContext`)."""


def attend(query: jax.Array, key: jax.Array, value: jax.Array, spans: KeySpans, *,
           bias: rime_attention.Bias | None = None, softcap: float | None = None,
           fill: float | None = None) -> jax.Array:
    """Quantized attention: Rime's quantized forward, Qwix's straight-through derivatives (`_attend`)."""
    scored = Scored(softcap=softcap, meaning=rime_common.in_meaning(), fill=fill)
    if bias is not None:
        scored = dataclasses.replace(scored, terms=bias.terms, origins=bias.origins, form=bias.form)
    return unintercepted(_attend)(query, key, value, spans, scored)
