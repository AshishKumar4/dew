"""Parallax attention (XLA-only): a softmax over `(q, k)` whose weights a second product scales,
`p (1 + c - t)` (`t = r k2ᵀ`, `c = Σ p t`, `p` the softmax), giving `out = Σ p (1 + c - t) v`. Walked over key
tiles as one softmax state and two accumulators, `O1 = Σ w v` and `O2 = Σ w t v` beside `d1 = Σ w` and
`d2 = Σ w t`, and finished as `(O1 (1 + d2 / d1) - O2) / d1` (kernel-templates.md's row 54); its first-order
reverse the walk's own pullback, every order past it its dense meaning's."""

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal

from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels.templates.attention import KeySpans, dense, logit_scale

KEY_TILE = 128


def _grouped(x: jax.Array, kv_heads: int) -> jax.Array:
    """`[B, Q, H, D]` as `[B, KV, G, Q, D]`, a key head's query heads together."""
    batch, queries, heads = x.shape[:3]
    return jnp.moveaxis(x.reshape(batch, queries, kv_heads, heads // kv_heads, *x.shape[3:]), 1, 3)


def _ungrouped(x: jax.Array) -> jax.Array:
    batch, kv_heads, group, queries = x.shape[:4]
    return jnp.moveaxis(x, 3, 1).reshape(batch, queries, kv_heads * group, *x.shape[4:])


def _wide(*operands: jax.Array):
    return jnp.result_type(*(x.dtype for x in operands), jnp.float32)


def _products(spec: str, left: jax.Array, right: jax.Array) -> jax.Array:
    return jnp.einsum(spec, left, right, preferred_element_type=left.dtype)


def _finished(o1: jax.Array, o2: jax.Array, d1: jax.Array, d2: jax.Array) -> jax.Array:
    """`(O1 (1 + d2 / d1) - O2) / d1`, a row seeing no key 0."""
    held = jnp.where(d1 > 0, d1, 1.0)
    out = (o1 * (1.0 + d2 / held)[..., None] - o2) / held[..., None]
    return jnp.where((d1 > 0)[..., None], out, 0.0)


def walk(query, second, key, second_key, value, spans: KeySpans, *, scale: float,
         tile: int = KEY_TILE) -> jax.Array:
    """The tiled forward: a running maximum, the two denominators and the two accumulators a key tile at
    a time, each rescaled by its tile's change of maximum."""
    wide = _wide(query, second, key, second_key, value)
    kv_heads, keys = key.shape[2], key.shape[1]
    q, r = (_grouped(x.astype(wide), kv_heads) for x in (query, second))
    pad = -keys % tile if keys else tile
    k, k2, v = (jnp.pad(x.astype(wide), ((0, 0), (0, pad), (0, 0), (0, 0))) for x in (key, second_key, value))
    rows = q.shape[:-1]
    start = (jnp.full(rows, -jnp.inf, wide), jnp.zeros(rows, wide), jnp.zeros(rows, wide),
             jnp.zeros((*rows, v.shape[-1]), wide), jnp.zeros((*rows, v.shape[-1]), wide))

    def step(state, index):
        m, d1, d2, o1, o2 = state
        first = index * tile

        def at(x):
            return jax.lax.dynamic_slice_in_dim(x, first, tile, axis=1)

        seen = dense(spans, first + jnp.arange(tile))[:, None, None]
        logits = jnp.where(seen, _products("bhgqd,bkhd->bhgqk", q, at(k)) * scale, -jnp.inf)
        seconds = jnp.where(seen, _products("bhgqd,bkhd->bhgqk", r, at(k2)), 0.0)
        # The output is the same at any level, so every level the walk carries is held: a factor's derivative
        # through one tile's maximum would be the one an earlier tile's held normalization never took.
        peak = jax.lax.stop_gradient(jnp.maximum(m, jnp.max(logits, axis=-1)))
        level = jnp.where(jnp.isfinite(peak), peak, 0.0)
        factor = jnp.exp(m - level)
        weights = jnp.exp(logits - level[..., None])
        scaled = weights * seconds
        values = at(v)
        return (peak, factor * d1 + jnp.sum(weights, axis=-1), factor * d2 + jnp.sum(scaled, axis=-1),
                factor[..., None] * o1 + _products("bhgqk,bkhd->bhgqd", weights, values),
                factor[..., None] * o2 + _products("bhgqk,bkhd->bhgqd", scaled, values)), None

    (_, d1, d2, o1, o2), _ = jax.lax.scan(step, start, jnp.arange(k.shape[1] // tile))
    return _ungrouped(_finished(o1, o2, d1, d2)).astype(query.dtype)


def reference(query, second, key, second_key, value, spans: KeySpans, *, scale: float | None = None
              ) -> jax.Array:
    """Dense parallax over the whole key axis, differentiable at every order."""
    scale = logit_scale(query.shape[-1], scale)
    wide = _wide(query, second, key, second_key, value)
    kv_heads = key.shape[2]
    q, r = (_grouped(x.astype(wide), kv_heads) for x in (query, second))
    seen = dense(spans)[:, None, None]
    logits = jnp.where(seen, _products("bhgqd,bkhd->bhgqk", q, key.astype(wide)) * scale, -jnp.inf)
    seconds = jnp.where(seen, _products("bhgqd,bkhd->bhgqk", r, second_key.astype(wide)), 0.0)
    peak = jnp.max(logits, axis=-1, keepdims=True, initial=-jnp.inf)
    weights = jnp.exp(logits - jax.lax.stop_gradient(jnp.where(jnp.isfinite(peak), peak, 0.0)))
    scaled, values = weights * seconds, value.astype(wide)
    out = _finished(_products("bhgqk,bkhd->bhgqd", weights, values),
                    _products("bhgqk,bkhd->bhgqd", scaled, values),
                    jnp.sum(weights, axis=-1), jnp.sum(scaled, axis=-1))
    return _ungrouped(out).astype(query.dtype)


def attend(query: jax.Array, second: jax.Array, key: jax.Array, second_key: jax.Array, value: jax.Array,
           spans: KeySpans, *, scale: float | None = None) -> jax.Array:
    """Parallax attention: the tiled walk's value, its first-order reverse the walk's own pullback
    recomputed from the operands, every other order the dense reference's."""
    scale = logit_scale(query.shape[-1], scale)

    def primal(query, second, key, second_key, value, spans):
        return walk(query, second, key, second_key, value, spans, scale=scale)

    def forward(query, second, key, second_key, value, spans):
        return primal(query, second, key, second_key, value, spans), ()

    def backward(saved, operands, dout, live):
        del saved
        *primals, spans = operands
        _, pull = jax.vjp(lambda q, r, k, k2, v: primal(q, r, k, k2, v, spans), *primals)
        grads = pull(dout.astype(primals[0].dtype))
        leaves = jax.tree.leaves((*(grad.astype(x.dtype) for grad, x in zip(grads, primals, strict=True)),
                                  zero_from_primal(spans)))
        return tuple(leaves[index] for index in live)

    def portable(query, second, key, second_key, value, spans):
        return reference(query, second, key, second_key, value, spans, scale=scale)

    rule = bind(Statement("test_parallax_holds_every_order", meaning=portable),
                Realization(primal, launch=True, forward=forward, pulled=backward, primal=primal))
    return rule(query, second, key, second_key, value, spans)
