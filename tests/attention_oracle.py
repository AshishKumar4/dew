"""Independent float64 attention oracle and Check-1 helper harness (`kept`, `float64_weights`,
`exact_attention`, `attention_terms`, `traced_attention_terms`, `attention_on_par`, `plain_merged`)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from arm_store import ShapedAlike
from reference_error import assert_as_exact, with_gradients

from dew.nn.attention import scaled_dot_product_attention

ATTENTION_SEEDS = 8


def qkv(shape, dtype=jnp.bfloat16, seed=0, kv_shape=None):
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    return (jax.random.normal(keys[0], shape, dtype),
            *(jax.random.normal(key, kv_shape or shape, dtype) for key in keys[1:]))


def packed_ids(*rows, length=256):
    packed = [np.pad(np.repeat(np.arange(1, len(lengths) + 1), lengths), (0, length - sum(lengths)))
              for lengths in rows]
    return np.stack(packed).astype(np.int32)


def attention_and_grads(implementation, *, has_sinks=False, live=None, **kwargs):
    def loss(q, k, v, s):
        out = scaled_dot_product_attention(q, k, v, implementation=implementation, sinks=s, **kwargs)
        if live is not None:
            out = jnp.where(live[:, :, None, None], out, 0)
        return jnp.sum(out.astype(jnp.promote_types(out.dtype, jnp.float32)) ** 2), out

    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3) if has_sinks else (0, 1, 2), has_aux=True))


def value_and_grads(implementation, query, key, value, sinks=None, **kwargs):
    (_, out), grads = attention_and_grads(implementation, has_sinks=sinks is not None, **kwargs)(
        query, key, value, sinks)
    return [np.asarray(x, np.promote_types(x.dtype, jnp.float32)) for x in (out, *grads)]


def reference(query, key, value, **kwargs):
    return value_and_grads("reference", *(x.astype(jnp.float32) for x in (query, key, value)),
                           precision=jax.lax.Precision.HIGHEST, **kwargs)


def kept(q_len, k_len, *, causal=False, sliding_window=None, window=None, mask=None, segment_ids=None,
         key_segment_ids=None, key_valid=None):
    rows, cols = np.arange(q_len)[:, None], np.arange(k_len)[None, :]
    keep = np.ones((1, 1, q_len, k_len), bool)
    if causal:
        keep = keep & (cols <= rows)
    if sliding_window is not None:
        keep = keep & (cols - rows > -sliding_window) & (cols - rows < sliding_window)
    if window is not None:
        left, right = window
        if left >= 0:
            keep = keep & (cols - rows >= -left)
        if right >= 0:
            keep = keep & (cols - rows <= right)
    if mask is not None:
        keep = keep & np.asarray(mask, bool)
    if segment_ids is not None:
        ids = np.asarray(segment_ids)
        keys = ids if key_segment_ids is None else np.asarray(key_segment_ids)
        keep = keep & (ids[:, None, :, None] == keys[:, None, None, :]) & (ids[:, None, :, None] != 0)
    if key_valid is not None:
        keep = keep & np.asarray(key_valid, bool)[:, None, None, :]
    return keep


@jax.custom_vjp
def anchored_softmax(logits):
    """`jax.nn.softmax` whose VJP centres `D` about the maximum-weight entry to avoid cancellation."""
    return jax.nn.softmax(logits, axis=-1)


def _anchored_forward(logits):
    weights = jax.nn.softmax(logits, axis=-1)
    return weights, weights


def _anchored_backward(weights, cotangent):
    anchor = jnp.take_along_axis(cotangent, jnp.argmax(weights, axis=-1, keepdims=True), axis=-1)
    relative = cotangent - anchor
    return (weights * (relative - jnp.sum(weights * relative, axis=-1, keepdims=True)),)


anchored_softmax.defvjp(_anchored_forward, _anchored_backward)


def float64_weights(q, k, keep, sinks, softcap, *, anchored: bool = False, bias=None, score=None,
                    round_logits=None):
    heads, kv_heads = q.shape[2], k.shape[2]
    group = jnp.arange(heads) // (heads // kv_heads)
    raw = jnp.einsum("bqhd,bkhd->bhqk", q, k[:, :, group]) / np.sqrt(q.shape[3])
    if round_logits is not None:
        raw = raw + jax.lax.stop_gradient(raw.astype(round_logits).astype(raw.dtype) - raw)
    logits = raw if softcap is None else softcap * jnp.tanh(raw / softcap)
    if score is not None:
        logits = score(raw)
    if bias is not None:
        logits = logits + bias
    keep = jnp.broadcast_to(keep, logits.shape)
    sees = keep.any(-1, keepdims=True)
    logits = jnp.where(keep, logits, jnp.where(sees, -jnp.inf, 0.0))
    if sinks is not None:
        # A head's sink `[H]`, or a query's own `[B, Q, H]`.
        laid = sinks[None, :, None, None] if sinks.ndim == 1 else jnp.moveaxis(sinks, 2, 1)[..., None]
        sink = jnp.broadcast_to(laid, (*logits.shape[:3], 1))
        logits = jnp.concatenate([logits, sink], -1)
    softmax = anchored_softmax if anchored else functools.partial(jax.nn.softmax, axis=-1)
    return jnp.where(keep & sees, softmax(logits)[..., :keep.shape[-1]], 0.0), raw


def attention_terms(query, key, value, cotangent, keep, sinks=None, softcap=None, bias=None, score=None):
    with jax.enable_x64(new_val=True):
        found = _terms_program(softcap, score)(query, key, value, cotangent, keep, sinks, bias)
        return [np.asarray(x) for x in found]


@functools.cache
def _terms_program(softcap, score):
    return jax.jit(lambda query, key, value, cotangent, keep, sinks, bias: traced_attention_terms(
        query, key, value, cotangent, keep, sinks=sinks, softcap=softcap, bias=bias, score=score))


def traced_attention_terms(query, key, value, cotangent, keep, sinks=None, softcap=None,
                           bias=None, score=None):
    with jax.enable_x64(new_val=True):
        q, k, v, dout = (jnp.asarray(x, jnp.float64) for x in (query, key, value, cotangent))
        heads, kv_heads, width = q.shape[2], k.shape[2], q.shape[3]
        group = jnp.arange(heads) // (heads // kv_heads)
        sunk = None if sinks is None else jnp.asarray(sinks, jnp.float64)
        shared = None if bias is None else jnp.asarray(bias, jnp.float64)
        weights, raw = float64_weights(q, k, keep, sunk, softcap, bias=shared, score=score)
        keys, values = k[:, :, group], v[:, :, group]
        products = jnp.einsum("bqhd,bkhd->bhqk", dout, values)
        out = jnp.einsum("bhqk,bkhd->bqhd", weights, values)
        delta = jnp.einsum("bqhd,bqhd->bhq", out, dout)[..., None]
        delta_energy = jnp.einsum("bqhd,bqhd->bhq", out ** 2, dout ** 2)[..., None]
        energy = jnp.einsum("bqhd,bkhd->bhqk", dout ** 2, values ** 2) + delta_energy
        bias_sizes = jnp.maximum(jnp.abs(weights * (products - delta)), weights * jnp.sqrt(energy))
        logit_sizes = bias_sizes / np.sqrt(width)
        if softcap is not None:
            logit_sizes = logit_sizes * jnp.abs(1 - jnp.tanh(raw / softcap) ** 2)
        if score is not None:
            logit_sizes = logit_sizes * jnp.abs(jax.vjp(score, raw)[1](jnp.ones_like(raw))[0])

        def per_key_head(x):
            return x.reshape(*x.shape[:2], kv_heads, heads // kv_heads, x.shape[-1]).sum(3)

        squares = (jnp.einsum("bhqk,bkhd->bqhd", weights ** 2, values ** 2),
                   jnp.einsum("bhqk,bkhd->bqhd", logit_sizes ** 2, keys ** 2),
                   per_key_head(jnp.einsum("bhqk,bqhd->bkhd", logit_sizes ** 2, q ** 2)),
                   per_key_head(jnp.einsum("bhqk,bqhd->bkhd", weights ** 2, dout ** 2)))
        if shared is not None:
            axes = tuple(axis for axis in (0, 1) if shared.shape[axis] == 1 and bias_sizes.shape[axis] > 1)
            squares = (*squares, (bias_sizes ** 2).sum(axis=axes, keepdims=True))
        if sunk is not None:
            share = 1 - weights.sum(-1, keepdims=True)
            sink_sizes = jnp.maximum(jnp.abs(share * delta), share * jnp.sqrt(delta_energy))
            squares = (*squares, (sink_sizes ** 2).sum(axis=(0, 2, 3)))
        return [jnp.sqrt(x) for x in squares]


def exact_attention(q, k, v, s=None, *, softcap=None, keep=None, anchored: bool = False,
                    round_logits=None, **structure):
    group = jnp.arange(q.shape[2]) // (q.shape[2] // k.shape[2])
    keep = kept(q.shape[1], k.shape[1], **structure) if keep is None else keep
    weights, _ = float64_weights(q, k, keep, s, softcap, anchored=anchored, round_logits=round_logits)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, v[:, :, group])


def attention_on_par(fused, reference, draw, label: str, *, keep=None, softcap=None, truth=None, split=tuple,
                     seeds: int = ATTENTION_SEEDS):
    # The oracle's keep mask is one call's, so every seed's draw has its shapes.
    draw = ShapedAlike(draw)

    def batched(fn):
        def run(*arrays):
            if arrays[0].ndim == 4:
                return fn(*arrays)
            found = fn(*(None if x is None else x[None] if x.ndim == 3 else x for x in arrays))
            return [x[0] if x.ndim == 4 else x for x in found]

        return run

    def program(attend):
        return lambda *inputs: split(tuple(with_gradients(attend)(*inputs)))

    if keep is None:
        assert_as_exact(jax.jit(program(fused)), jax.jit(program(reference)), draw, label, seeds=seeds,
                        truth_fn=program(truth), terms=True)
        return

    def exact(query, key, value, *sinks):
        return batched(lambda q, k, v, s: [exact_attention(q, k, v, s, keep=keep, softcap=softcap)])(
            query, key, value, *(sinks or (None,)))[0]

    def terms(*inputs):
        query, key, value, *rest = inputs
        sinks = rest[0] if len(rest) == 2 else None
        return split(tuple(batched(lambda q, k, v, s, dy: traced_attention_terms(
            q, k, v, dy, keep, sinks=s, softcap=softcap))(query, key, value, sinks, rest[-1])))

    assert_as_exact(jax.jit(program(fused)), jax.jit(program(reference)), draw, label, seeds=seeds,
                    truth_fn=program(exact), terms=terms)


def plain_merged(padded, stacked, *, rate: float, queries: int, width: int):
    """Independent plain normalized merge of split decode slices (`padded`, `stacked`), as FlashAttention's
    split-KV combine merges them: each slice's output by its weight's share of the weights' sum."""
    out = padded[:, :, :queries, :, :width]
    maxima, totals = (jnp.moveaxis(x[..., :queries], 1, 3) for x in (stacked[:, 0], stacked[:, 1]))
    top = jax.lax.stop_gradient(jnp.max(maxima, axis=1, keepdims=True))
    weights = jnp.exp((maxima - top) * rate) * totals
    mass = jnp.sum(weights, axis=1, keepdims=True)
    return jnp.sum((weights / jnp.where(mass > 0, mass, 1.0))[..., None] * out, axis=1)
