"""Attention written out apart from every Dew path: the oracle the attention tests hold each kernel to.

`kept` is the keys each query keeps, written from the structure's definition (causality, windows,
documents, a mask); `float64_weights` and `exact_attention` the softmax over them, sinks and a softcap
included; `attention_terms` each entry's float64 terms for the gate's sizes; `value_and_grads` the
harness that runs a Dew implementation to its output and three input gradients. No Dew attention code
runs here but the implementation a harness names.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from reference_error import assert_as_exact, with_gradients

from dew.nn.attention import scaled_dot_product_attention


def qkv(shape, dtype=jnp.bfloat16, seed=0, kv_shape=None):
    """Standard-normal queries, keys and values of `shape` (keys and values `kv_shape` where given),
    three streams of one seed."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 3)
    return (jax.random.normal(keys[0], shape, dtype),
            *(jax.random.normal(key, kv_shape or shape, dtype) for key in keys[1:]))


def packed_ids(*rows, length=256):
    """`[B, S]` segment ids, one row per tuple of document lengths, 1-based,
    with the rest of each row padding (0): host int32, which a GPU tier part's
    prepare, computing nothing on its compile-only device, takes as a call's."""
    packed = [np.pad(np.repeat(np.arange(1, len(lengths) + 1), lengths),
                     (0, length - sum(lengths))) for lengths in rows]
    return np.stack(packed).astype(np.int32)


def attention_and_grads(implementation, *, has_sinks=False, live=None, **kwargs):
    """Compile the output and gradients once for repeated rounding draws,
    sinks included, in fp32 or the inputs' wider dtype.

    `live` `[B, S]` keeps the rows the loss reads and the output compares,
    which a packed row's padding is not.
    """
    def loss(q, k, v, s):
        out = scaled_dot_product_attention(q, k, v, implementation=implementation, sinks=s,
                                           **kwargs)
        if live is not None:
            out = jnp.where(live[:, :, None, None], out, 0)
        return jnp.sum(out.astype(jnp.promote_types(out.dtype, jnp.float32)) ** 2), out

    argnums = (0, 1, 2, 3) if has_sinks else (0, 1, 2)
    return jax.jit(jax.value_and_grad(loss, argnums=argnums, has_aux=True))


def value_and_grads(implementation, query, key, value, sinks=None, **kwargs):
    (_, out), grads = attention_and_grads(implementation, has_sinks=sinks is not None, **kwargs)(
        query, key, value, sinks)
    return [np.asarray(x, np.promote_types(x.dtype, np.float32)) for x in (out, *grads)]


def reference(query, key, value, **kwargs):
    """The reference attention of these inputs, computed in fp32.

    HIGHEST keeps a TPU's fp32 matmuls at fp32, where DEFAULT runs them on
    bf16 passes; XLA:CPU computes fp32 either way."""
    return value_and_grads('reference', *(x.astype(jnp.float32) for x in (query, key, value)),
                           precision=jax.lax.Precision.HIGHEST, **kwargs)


def kept(q_len, k_len, *, causal=False, sliding_window=None, window=None, mask=None, segment_ids=None,
         key_segment_ids=None):
    """The keys each query keeps, `[B or 1, 1, q, k]`: k <= q; a causal window's
    w most recent, or without causality the keys within w - 1 of the query; the
    `window` `(left, right)` reaches, -1 bounding neither side; the explicit
    mask; equal segment ids, none for padding, the keys' own (`key_segment_ids`)
    where they are packed apart from the queries'."""
    rows, cols = np.arange(q_len)[:, None], np.arange(k_len)[None, :]
    keep = np.ones((1, 1, q_len, k_len), bool)
    if causal:
        keep = keep & (cols <= rows)
    if sliding_window is not None:
        # The keys within w - 1 of the query on either side.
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
        # Segment 0 is padding, which belongs to no document (`document_mask`).
        keep = keep & (ids[:, None, :, None] == keys[:, None, None, :]) & (ids[:, None, :, None] != 0)
    return keep


@jax.custom_vjp
def anchored_softmax(logits):
    """`jax.nn.softmax` over the last axis, whose VJP takes each row's `D = sum p g` about its largest
    weight's `g`: `p ((g - g_a) - sum p (g - g_a))`, the same derivative since the weights sum to one,
    with no term the size of `g` cancelling to a tiny one. The float64 truth's form: at logits near 1e4
    a row's weights span 1 to 1e-22, and the plain form's `g_a - D` cancels below float64's ulp at
    `g_a`'s size, a weight of 1e-22's share lost from the anchor's gradient."""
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
    """The attention weights of `[B, S, H, D]` queries over their keys, key
    heads repeated over their group, and the logits before the cap: over
    sqrt(D), capped `c tanh(l / c)`, a `bias` `[B or 1, H or 1, q, k]` added
    after the cap, or a `score` of them in the cap's place (a Dew score hook,
    `template.score_modded`), the keys `keep` `[B or 1, 1, q, k]` keeps, a
    softmax whose denominator a sink joins, its derivative the float64
    truth's (`anchored_softmax`) where `anchored`. Where `round_logits` names a
    float format, `raw` is rounded to it in value (straight-through) for
    `assert_merges_no_ties`'s `rounded_fn`. A query that keeps no key has no weight."""
    heads, kv_heads = q.shape[2], k.shape[2]
    group = jnp.arange(heads) // (heads // kv_heads)
    raw = jnp.einsum('bqhd,bkhd->bhqk', q, k[:, :, group]) / np.sqrt(q.shape[3])
    if round_logits is not None:
        raw = raw + jax.lax.stop_gradient(raw.astype(round_logits).astype(raw.dtype) - raw)
    logits = raw if softcap is None else softcap * jnp.tanh(raw / softcap)
    if score is not None:
        logits = score(raw)
    if bias is not None:
        logits = logits + bias
    keep = jnp.broadcast_to(keep, logits.shape)
    sees = keep.any(-1, keepdims=True)
    # A row that keeps no key softmaxes zeros instead of only -inf, whose
    # NaN would reach every gradient through the weights zeroed below.
    logits = jnp.where(keep, logits, jnp.where(sees, -jnp.inf, 0.0))
    if sinks is not None:
        sink = jnp.broadcast_to(sinks[None, :, None, None], (*logits.shape[:3], 1))
        logits = jnp.concatenate([logits, sink], -1)
    softmax = anchored_softmax if anchored else functools.partial(jax.nn.softmax, axis=-1)
    return jnp.where(keep & sees, softmax(logits)[..., :keep.shape[-1]], 0.0), raw


def attention_terms(query, key, value, cotangent, keep, sinks=None, softcap=None, bias=None, score=None):
    """Each entry's float64 terms of attention's output and its query, key and
    value gradients under `cotangent`, sized as `float64_terms.float64_terms`
    sizes them: the root sum of squares of the terms its final sum adds, for
    `[B, S, H, D]` operands with key heads repeated over their group and the
    keys `keep` `[B or 1, 1, q, k]` keeps, a sink joining each head's
    denominator. A logit's gradient P (dP - delta) cancels: on a query that
    keeps one key P is 1 and delta is dP, so it is zero in float64, while a
    flash kernel forms delta as rowsum(out * dout) from its bf16 output. Each
    of those products carries the output's rounding, so delta's error is of
    their size however far their sum cancels: a query that keeps one key beside
    a sink, whose output is a rounded share of the value, shows it. A logit's
    gradient is therefore sized by the larger of its value and P times the
    root sum of squares of dP's and delta's terms, carried through that
    difference as `float64_terms` carries one, and dQ and dK sum the products
    of those sizes: such a row is held to that rounding, not to its own zero.
    A `bias` `[B or 1, H or 1, q, k]` joins the logits after the cap, and its
    gradient's terms, a fifth, are those logit sizes before the scale and the
    cap, their squares summed over the rows and heads the bias shares. A
    `score` of the scaled logits in the cap's place (`float64_weights`) carries
    them through its slope, as the cap's. With `sinks`, their gradients' terms
    are last: each sink a logit beside the keys whose value is zero, its
    gradient's terms its share's sizes, a logit's as above with no product,
    their squares summed over the rows and queries of its head. Host arrays,
    float64: `traced_attention_terms`'s, one compiled program a cap and score
    (`_terms_program`), read back."""
    with jax.enable_x64(new_val=True):
        found = _terms_program(softcap, score)(query, key, value, cotangent, keep, sinks, bias)
        return [np.asarray(x) for x in found]


@functools.cache
def _terms_program(softcap, score):
    """`traced_attention_terms` under a cap and a score hook, jitted: a site's float64 terms one program, not
    each of their operations dispatched apart (the band's check-1 truth spent 31.6 of 46.6 CPU-s so)."""
    return jax.jit(lambda query, key, value, cotangent, keep, sinks, bias: traced_attention_terms(
        query, key, value, cotangent, keep, sinks=sinks, softcap=softcap, bias=bias, score=score))


def traced_attention_terms(query, key, value, cotangent, keep, sinks=None, softcap=None, bias=None,
                           score=None):
    """`attention_terms` as a program: its operands widened and its terms computed within it, so a trace
    holds them (a site's terms program, `test_decision_packing.AttentionTerms`, row 7359), each float64
    under the caller's x64."""
    with jax.enable_x64(new_val=True):
        q, k, v, dout = (jnp.asarray(x, jnp.float64) for x in (query, key, value, cotangent))
        heads, kv_heads, width = q.shape[2], k.shape[2], q.shape[3]
        group = jnp.arange(heads) // (heads // kv_heads)
        sunk = None if sinks is None else jnp.asarray(sinks, jnp.float64)
        shared = None if bias is None else jnp.asarray(bias, jnp.float64)
        weights, raw = float64_weights(q, k, keep, sunk, softcap, bias=shared, score=score)
        keys, values = k[:, :, group], v[:, :, group]
        products = jnp.einsum('bqhd,bkhd->bhqk', dout, values)
        out = jnp.einsum('bhqk,bkhd->bqhd', weights, values)
        delta = jnp.einsum('bqhd,bqhd->bhq', out, dout)[..., None]
        # dP's and delta's terms' squares, summed: the difference's, carried.
        delta_energy = jnp.einsum('bqhd,bqhd->bhq', out ** 2, dout ** 2)[..., None]
        energy = jnp.einsum('bqhd,bkhd->bhqk', dout ** 2, values ** 2) + delta_energy
        bias_sizes = jnp.maximum(jnp.abs(weights * (products - delta)), weights * jnp.sqrt(energy))
        logit_sizes = bias_sizes / np.sqrt(width)
        if softcap is not None:
            logit_sizes = logit_sizes * jnp.abs(1 - jnp.tanh(raw / softcap) ** 2)
        if score is not None:
            # Its slope at each entry, read back (a hook of a custom derivative has no forward one).
            logit_sizes = logit_sizes * jnp.abs(jax.vjp(score, raw)[1](jnp.ones_like(raw))[0])

        def per_key_head(x):
            return x.reshape(*x.shape[:2], kv_heads, heads // kv_heads, x.shape[-1]).sum(3)

        squares = (jnp.einsum('bhqk,bkhd->bqhd', weights ** 2, values ** 2),
                   jnp.einsum('bhqk,bkhd->bqhd', logit_sizes ** 2, keys ** 2),
                   per_key_head(jnp.einsum('bhqk,bqhd->bkhd', logit_sizes ** 2, q ** 2)),
                   per_key_head(jnp.einsum('bhqk,bqhd->bkhd', weights ** 2, dout ** 2)))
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
    """Attention written out apart from every Dew path, in the inputs' dtype: the logits of query
    head h against key head h // (Hq // Hkv) over sqrt(D), capped `c tanh(l / c)`, then the keys
    `keep` `[B or 1, 1, q, k]` keeps (`kept`'s by `structure` where None), a softmax whose denominator
    a sink joins, and the values. A query that keeps no key reads nothing: its output is zero. The
    float64 truth takes `anchored`, its softmax's derivative about each row's largest weight
    (`anchored_softmax`); the reference arm, the plain one, as XLA differentiates it."""
    group = jnp.arange(q.shape[2]) // (q.shape[2] // k.shape[2])
    keep = kept(q.shape[1], k.shape[1], **structure) if keep is None else keep
    weights, _ = float64_weights(q, k, keep, s, softcap, anchored=anchored, round_logits=round_logits)
    return jnp.einsum('bhqk,bkhd->bqhd', weights, v[:, :, group])


def exact_value_and_grads(query, key, value, sinks=None, live=None, softcap=None, **structure):
    """`value_and_grads`' output and gradients in float64 (`exact_attention`, its anchored
    derivative)."""
    def loss(q, k, v, s):
        out = exact_attention(q, k, v, s, softcap=softcap, anchored=True, **structure)
        if live is not None:
            out = jnp.where(np.asarray(live)[:, :, None, None], out, 0)
        return jnp.sum(out ** 2), out

    argnums = (0, 1, 2) if sinks is None else (0, 1, 2, 3)
    with jax.enable_x64(new_val=True):
        wide = [None if x is None else jnp.asarray(np.asarray(x, np.float64))
                for x in (query, key, value, sinks)]
        (_, out), grads = jax.value_and_grad(loss, argnums=argnums, has_aux=True)(*wide)
        return [np.asarray(x) for x in (out, *grads)]


ATTENTION_SEEDS = 8
"""A fused kernel's declared check-1 seeds against a reference kernel (`attention_on_par`), sized by
`seeds_for` paired on the GPU it runs on."""


def attention_on_par(fused, reference, draw, label: str, *, keep=None, softcap=None, truth=None, split=tuple,
                     seeds: int = ATTENTION_SEEDS):
    """`fused`'s output and its inputs' gradients (`with_gradients`; an attention call of `(query, key,
    value[, sinks])` and the output's cotangent drawn last), as `split` lays them out (a leaf a document's
    rows), on par with `reference`'s over `draw`'s inputs (check 1). With `keep`, the keys each query keeps
    (`kept`), the truth is attention written out over them (`exact_attention`), under `softcap` where given,
    and every entry is sized by its float64 terms (`attention_terms`): a query that keeps one key has a
    logit gradient of float64 zero, which a fused kernel forms from its rounded output. A sink's gradient
    is a logit's beside the keys. Without, `truth` is the truth and each row is
    sized by its final sums' terms (a call whose keys this file does not lay out, every query keeping
    many). The terms are a program of the draw's widened inputs (`traced_attention_terms`), which a GPU tier
    part's prepare traces and compiles ahead as it does the truth (row 7359). A packed call's tokens, one
    run `[T, H, D]`, are read as a batch of one."""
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
    """The plain merge of a split row's slices `padded` `[B, S, R, H, Dv]` (their maxima and denominators
    `stacked` `[B, 2, H, S, R]`) at their first `queries` rows and `width` columns, normalized
    (flash-decoding's: each slice's output weighed by its denominator times the exponential of its maximum,
    taken to natural units by `rate`, over the largest held, summed and divided), as JAX differentiates it:
    independent of the merge law. A slice of zero total weighs nothing and the weight's derivative along that
    total is its factor, the law's (row 7124)."""
    out = padded[:, :, :queries, :, :width]
    maxima, totals = (jnp.moveaxis(x[..., :queries], 1, 3) for x in (stacked[:, 0], stacked[:, 1]))
    top = jax.lax.stop_gradient(jnp.max(maxima, axis=1, keepdims=True))
    weights = jnp.exp((maxima - top) * rate) * totals
    mass = jnp.sum(weights, axis=1)
    return jnp.sum(weights[..., None] * out, axis=1) / jnp.where(mass > 0, mass, 1.0)[..., None]
