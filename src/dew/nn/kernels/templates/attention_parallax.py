"""Parallax attention (XLA-only): a softmax over `(q, k)` whose weights a second product scales,
`p (1 + c - t)` (`t = r k2ᵀ`, `c = Σ p t`, `p` the softmax), giving `out = Σ p (1 + c - t) v`. Walked over key
tiles as one softmax state and two accumulators, `O1 = Σ w v` and `O2 = Σ w t v` beside `d1 = Σ w` and
`d2 = Σ w t`, and finished as `(O1 (1 + d2 / d1) - O2) / d1` (kernel-templates.md's row 54); its first-order
reverse walked a key tile at a time from each row's statistics, every order past it its dense meaning's."""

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


def _operands(query, second, key, second_key, value, tile: int):
    """The walk's operands in its layout: the queries grouped by key head, the keys and values padded to whole
    tiles, each in the widest of their dtypes and fp32."""
    wide = _wide(query, second, key, second_key, value)
    kv_heads, keys = key.shape[2], key.shape[1]
    q, r = (_grouped(x.astype(wide), kv_heads) for x in (query, second))
    pad = -keys % tile if keys else tile
    k, k2, v = (jnp.pad(x.astype(wide), ((0, 0), (0, pad), (0, 0), (0, 0))) for x in (key, second_key, value))
    return q, r, k, k2, v


def _tile(q, r, k, k2, spans: KeySpans, index, tile: int, scale: float):
    """Key tile `index`'s logits and second products, an unseen key's `-inf` and 0, its visibility
    `[B, 1, 1, Q, tile]` and its slicer."""
    first = index * tile

    def at(x):
        return jax.lax.dynamic_slice_in_dim(x, first, tile, axis=1)

    seen = dense(spans, first + jnp.arange(tile))[:, None, None]
    logits = jnp.where(seen, _products("bhgqd,bkhd->bhgqk", q, at(k)) * scale, -jnp.inf)
    seconds = jnp.where(seen, _products("bhgqd,bkhd->bhgqk", r, at(k2)), 0.0)
    return logits, seconds, seen, at


def _state(q, r, k, k2, v, spans: KeySpans, *, scale: float, tile: int):
    """The walk's final state `(peak, d1, d2, O1, O2, seen)`: a running maximum, the two denominators and the
    two accumulators a key tile at a time, each rescaled by its tile's change of maximum, and the keys each
    row sees."""
    rows, wide = q.shape[:-1], q.dtype
    start = (jnp.full(rows, -jnp.inf, wide), jnp.zeros(rows, wide), jnp.zeros(rows, wide),
             jnp.zeros((*rows, v.shape[-1]), wide), jnp.zeros((*rows, v.shape[-1]), wide),
             jnp.zeros((rows[0], 1, 1, rows[-1]), jnp.int32))

    def step(state, index):
        m, d1, d2, o1, o2, count = state
        logits, seconds, seen, at = _tile(q, r, k, k2, spans, index, tile, scale)
        # The output is the same at any level, so no level the walk carries takes a derivative.
        peak = jax.lax.stop_gradient(jnp.maximum(m, jnp.max(logits, axis=-1)))
        level = _level(peak)
        factor = jnp.exp(m - level)
        weights = jnp.exp(logits - level[..., None])
        scaled = weights * seconds
        values = at(v)
        return (peak, factor * d1 + jnp.sum(weights, axis=-1), factor * d2 + jnp.sum(scaled, axis=-1),
                factor[..., None] * o1 + _products("bhgqk,bkhd->bhgqd", weights, values),
                factor[..., None] * o2 + _products("bhgqk,bkhd->bhgqd", scaled, values),
                count + jnp.sum(seen, axis=-1, dtype=jnp.int32)), None

    state, _ = jax.lax.scan(step, start, jnp.arange(k.shape[1] // tile))
    return state


def _level(peak: jax.Array) -> jax.Array:
    """The level a row's weights are taken at: its maximum, 0 for a row seeing no key."""
    return jnp.where(jnp.isfinite(peak), peak, 0.0)


def walk(query, second, key, second_key, value, spans: KeySpans, *, scale: float,
         tile: int = KEY_TILE) -> jax.Array:
    """The tiled forward (`_state`), finished."""
    q, r, k, k2, v = _operands(query, second, key, second_key, value, tile)
    _, d1, d2, o1, o2, _ = _state(q, r, k, k2, v, spans, scale=scale, tile=tile)
    return _ungrouped(_finished(o1, o2, d1, d2)).astype(query.dtype)


def _statistics(state) -> tuple[jax.Array, ...]:
    """What the pullback reads of a row from the walk's final state, each a row's scalar: its level, its
    denominator's inverse (0 seeing no key), `c = d2 / d1`, and whether the row sees one key alone."""
    peak, d1, d2, _, _, count = state
    held = d1 > 0
    inverse = jnp.where(held, 1.0 / jnp.where(held, d1, 1.0), 0.0)
    return _level(peak), inverse, d2 * inverse, count == 1


def _pullback(q, r, k, k2, v, spans: KeySpans, statistics, cotangent, *, scale: float, tile: int):
    """The first-order reverse a key tile at a time, the forward's tiles recomputed from the operands and the
    rows' `statistics`, so it holds one tile's weights at a time. With `p` the softmax, `t` the second
    products and `g` the output's cotangent, `out = A (1 + c) - B` (`A = Σ p v`, `B = Σ p t v`) gives
    `dv = p (1 + c - t) g`, `dt = p (g·A - g·v)` and `dp = t g·A + (1 + c - t) g·v`, whose softmax pullback is
    `p (dp - Σ p dp)` with `Σ p dp = (1 + 2c) g·A - g·B`; `(dq, dr, dk, dk2, dv)` in the walk's layout, over
    its padded keys. A first walk sums `g·A = Σ p g·v` and `g·B = Σ p t g·v` from the very `g·v` the second
    subtracts them from, as the dense formula's pullback does, so `g·A - g·v` cancels as its does. A row
    seeing one key alone has `p = 1` there, whose softmax and `c - t` take no derivative: its `dl` and `dt`
    are exactly 0 and its `dv` is `g`, which the sums' differing orders would leave a rounding off."""
    level, inverse, mean, single = statistics

    def weighed(index):
        logits, seconds, seen, at = _tile(q, r, k, k2, spans, index, tile, scale)
        p = jnp.exp(logits - level[..., None]) * inverse[..., None]
        return p, seconds, seen, at, _products("bhgqd,bkhd->bhgqk", cotangent, at(v))

    def summed(sums, index):
        p, seconds, _, _, read = weighed(index)
        taken = p * read
        return (sums[0] + jnp.sum(taken, axis=-1), sums[1] + jnp.sum(taken * seconds, axis=-1)), None

    rows = jnp.zeros(level.shape, level.dtype)
    (taken, beside), _ = jax.lax.scan(summed, (rows, rows), jnp.arange(k.shape[1] // tile))
    centre = (1.0 + 2.0 * mean) * taken - beside

    def step(carry, index):
        dq, dr = carry
        p, seconds, seen, at, read = weighed(index)
        alone = single[..., None]
        dt = jnp.where(alone, 0.0, p * (taken[..., None] - read))
        dl = jnp.where(alone, 0.0, seconds * dt + p * ((1.0 + mean)[..., None] * read - centre[..., None]))
        spread = jnp.where(alone, seen.astype(p.dtype), p * ((1.0 + mean)[..., None] - seconds))
        tiles = (_products("bhgqk,bhgqd->bkhd", dl, q) * scale, _products("bhgqk,bhgqd->bkhd", dt, r),
                 _products("bhgqk,bhgqd->bkhd", spread, cotangent))
        return (dq + _products("bhgqk,bkhd->bhgqd", dl, at(k)) * scale,
                dr + _products("bhgqk,bkhd->bhgqd", dt, at(k2))), tiles

    zeros = (jnp.zeros_like(q), jnp.zeros_like(r))
    (dq, dr), tiles = jax.lax.scan(step, zeros, jnp.arange(k.shape[1] // tile))
    return dq, dr, *(jnp.moveaxis(x, 0, 1).reshape(x.shape[1], -1, *x.shape[3:]) for x in tiles)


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
    """Parallax attention: the tiled walk's value, its first-order reverse a tiled pullback from the walk's
    row statistics (`_pullback`), every other order the dense reference's."""
    scale = logit_scale(query.shape[-1], scale)

    def primal(query, second, key, second_key, value, spans):
        return walk(query, second, key, second_key, value, spans, scale=scale)

    def forward(query, second, key, second_key, value, spans):
        q, r, k, k2, v = _operands(query, second, key, second_key, value, KEY_TILE)
        state = _state(q, r, k, k2, v, spans, scale=scale, tile=KEY_TILE)
        _, d1, d2, o1, o2, _ = state
        return _ungrouped(_finished(o1, o2, d1, d2)).astype(query.dtype), _statistics(state)

    def backward(saved, operands, dout, live):
        *primals, spans = operands
        query, second, key, second_key, value = primals
        q, r, k, k2, v = _operands(query, second, key, second_key, value, KEY_TILE)
        cotangent = _grouped(dout.astype(q.dtype), key.shape[2])
        dq, dr, dk, dk2, dv = _pullback(q, r, k, k2, v, spans, saved, cotangent, scale=scale, tile=KEY_TILE)
        keys = key.shape[1]
        grads = (_ungrouped(dq), _ungrouped(dr), dk[:, :keys], dk2[:, :keys], dv[:, :keys])
        leaves = jax.tree.leaves((*(grad.astype(x.dtype) for grad, x in zip(grads, primals, strict=True)),
                                  zero_from_primal(spans)))
        return tuple(leaves[index] for index in live)

    def portable(query, second, key, second_key, value, spans):
        return reference(query, second, key, second_key, value, spans, scale=scale)

    rule = bind(Statement("test_parallax_holds_every_order", meaning=portable),
                Realization(primal, launch=True, forward=forward, pulled=backward, primal=primal))
    return rule(query, second, key, second_key, value, spans)
