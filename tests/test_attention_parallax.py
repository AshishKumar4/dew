"""Parallax attention on the template's walk (`attention_parallax`, docs/design/kernel-templates.md row 54):
its output and its five operands' cotangents on par with its reference's (`attention_parallax.reference`)
against float64, over the span forms a call takes."""

import jax
import jax.numpy as jnp
import numpy as np
from contract_support import normal_draw

from dew.nn.kernels.templates import attention as template, attention_parallax

QUERIES, KEYS, HEADS, KV_HEADS, WIDTH, SECOND, VALUES = 48, 48, 4, 2, 16, 8, 16

def _runs() -> jnp.ndarray:
    """Two runs a query `[1, Q, 2, 2]`: the first key (a sink), and the window of 8 keys up to its own past
    it."""
    index = np.arange(QUERIES)
    sink = np.stack([np.zeros_like(index), np.ones_like(index)], axis=-1)
    window = np.stack([np.maximum(index - 7, 1), np.maximum(index + 1, 1)], axis=-1)
    return jnp.asarray(np.stack([sink, window], axis=1)[None], jnp.int32)


SPANS = {
    "full": lambda: template.spans(QUERIES, KEYS, 1),
    "causal": lambda: template.spans(QUERIES, KEYS, 1, causal=True),
    "window": lambda: template.spans(QUERIES, KEYS, 1, causal=True, sliding_window=8),
    "documents": lambda: template.spans(QUERIES, KEYS, 1, causal=True, segment_ids=jnp.repeat(
        jnp.arange(3, dtype=jnp.int32), QUERIES // 3)[None]),
    "runs": lambda: template.spans(QUERIES, KEYS, 1, runs=_runs()),
}


def drawing(dtype):
    """A draw's query, second query, keys, second keys, values and the output's cotangent in `dtype`."""
    def draw(seed):
        shapes = ((1, QUERIES, HEADS, WIDTH), (1, QUERIES, HEADS, SECOND), (1, KEYS, KV_HEADS, WIDTH),
                  (1, KEYS, KV_HEADS, SECOND), (1, KEYS, KV_HEADS, VALUES), (1, QUERIES, HEADS, VALUES))
        return normal_draw([54, seed], *shapes, dtype=dtype)

    return draw


def differentiated(attend, spans):
    """`attend`'s output and its five operands' cotangents under the draw's output cotangent."""
    def run(query, second, key, second_key, value, cotangent):
        out, pull = jax.vjp(lambda *operands: attend(*operands, spans), query, second, key, second_key, value)
        return out, pull(cotangent)

    return run


def _one_key(second: float, value: float, width: int = 4):
    """A query at place 0 of a causal call over two keys (its first alone visible), its second product
    `second` (a second query of `second` against a second key of 1), its visible value `value`."""
    spans = template.spans(2, 2, 1, causal=True)
    query = jnp.zeros((1, 2, 1, width), jnp.float32)
    second_query = jnp.zeros((1, 2, 1, 1), jnp.float32).at[0, 0, 0, 0].set(second)
    key = jnp.zeros((1, 2, 1, width), jnp.float32)
    second_key = jnp.ones((1, 2, 1, 1), jnp.float32)
    values = jnp.full((1, 2, 1, width), value, jnp.float32)
    return query, second_query, key, second_key, values, spans


def _float64(spans):
    """Parallax's float64 truth over `spans`, apart from any of Dew's arithmetic: `(query, second, key,
    second_key, value, cotangent)` to the output `[B, Q, H, Dv]`, the values' mean less their centred
    covariance with the second products (where `Σ w (1 + c - t) v` lost its `1` beside a second product
    of `2^140` even in float64), and the values' cotangent `Σ w (1 + c - t) g`."""
    def truth(query, second, key, second_key, value, cotangent):
        group = query.shape[2] // key.shape[2]
        key, second_key, value = (jnp.repeat(x, group, axis=2) for x in (key, second_key, value))
        seen = template.dense(spans)[:, None]
        logits = jnp.where(seen, jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5,
                           -jnp.inf)
        weights = jax.nn.softmax(logits, axis=-1)
        seconds = jnp.where(seen, jnp.einsum("bqhd,bkhd->bhqk", second, second_key), 0.0)
        apart = seconds - jnp.sum(weights * seconds, axis=-1, keepdims=True)
        mean = jnp.einsum("bhqk,bkhd->bhqd", weights, value)
        centred = value[:, None] - jnp.swapaxes(mean, 1, 2)[:, :, None]
        out = jnp.swapaxes(mean, 1, 2) - jnp.einsum("bhqk,bqkhd->bqhd", weights * apart, centred)
        return out, jnp.einsum("bhqk,bqhd->bkhd", weights * (1 - apart), cotangent)

    return truth


def _logits_of(logits, width: int = 4):
    """A query `e0` and keys `2 l e0` at scale `1/2` (width 4): the logits `l`."""
    count = len(logits)
    query = jnp.zeros((1, 1, 1, width), jnp.float32).at[0, 0, 0, 0].set(1.0)
    key = jnp.zeros((1, count, 1, width), jnp.float32).at[0, :, 0, 0].set(2.0 * jnp.asarray(logits))
    return query, key


def _witness(logits, seconds, values, width: int = 4, *, second: float = 1.0, visible: int | None = None):
    """One query over keys of `logits` (`_logits_of`), second products `second · seconds` (a second query of
    `second` against second keys `seconds`) and values `values` in every channel, its first `visible` keys
    visible (every one by default)."""
    query, key = _logits_of(logits, width)
    count = len(logits)
    second = jnp.full((1, 1, 1, 1), second, jnp.float32)
    second_key = jnp.asarray(seconds, jnp.float32)[None, :, None, None]
    value = jnp.broadcast_to(jnp.asarray(values, jnp.float32)[None, :, None, None], (1, count, 1, width))
    spans = (template.spans(1, count, 1) if visible is None else template.KeySpans(
        jnp.zeros((1, 1), jnp.int32), jnp.full((1, 1), visible, jnp.int32), None, None, count))
    return query, second, key, second_key, value, spans


def _second_of(call, second: float, second_key: float):
    """`call`'s operands (`_one_key`'s) with a second query of `second` at its first place and second keys
    of `second_key`."""
    query, _, key, _, value, spans = call
    return (query, jnp.zeros((1, 2, 1, 1), jnp.float32).at[0, 0, 0, 0].set(second), key,
            jnp.full((1, 2, 1, 1), second_key, jnp.float32), value, spans)


WITNESSES = {
    # Train 1407's review of the native Parallax (a4e57bf1f), each P0's own.
    "an overflowing second product's one key": lambda: _second_of(_one_key(0.0, 1.0), 2.0 ** 100, 2.0 ** 40),
    "signed second weights at fp32's ends": lambda: _witness((0.0, 0.0), (2.0 ** 127, -(2.0 ** 127)),
                                                             (8.0, 8.0)),
    "a covariance cancelling past fp32": lambda: _witness((0.0, -1.0), (-(2.0 ** 127), 2.0 ** 127),
                                                          (128.0, 128.0)),
    "a covariance of constant values of 2^100": lambda: _witness((0.0, -1.0), (-(2.0 ** 127), 2.0 ** 127),
                                                                 (2.0 ** 100, 2.0 ** 100)),
    "a softmax tail's second product": lambda: _witness((0.0, -128.0), (0.0, 2.0 ** 126), (0.0, 1.0)),
    "a later tile dominating the first": lambda: _witness(
        (0.0,) * 128 + (256.0, 256.0), (2.0 ** 100,) + (0.0,) * 128 + (4.0,), (0.0,) * 129 + (1.0,)),
    # The tail across tiles (the owner's note): a first tile at logit -128 whose key 0 carries `2^126`, a
    # second at 0.
    "a tile's tail across tiles": lambda: _witness(
        (-128.0,) * 128 + (0.0,) * 128, (2.0 ** 126,) + (0.0,) * 255, (1.0,) + (0.0,) * 255),
    # Train 1407's review of the moments' walk (0a1a346c2): a centre's low word across an empty tile, a
    # value's softmax tail, and values' weights past fp32 under a small cotangent.
    "a centre's low word across an empty tile": lambda: _witness(
        (0.0,) * 129, (2.0 ** 25, 2.0 ** 25 + 4) + (0.0,) * 127, (0.0, 1.0) + (0.0,) * 127, visible=2),
    "a value's softmax tail": lambda: _witness((0.0, -128.0), (0.0, 0.0), (0.0, 2.0 ** 127)),
    "values' weights past fp32 under a small cotangent": lambda: _witness(
        (0.0, 0.0), (0.0, 2.0 ** 40), (0.0, 2.0 ** -100), second=2.0 ** 100),
    # Its review of 68a95bc01: a tile's share past 1 (128 keys at -128) over values of `2^127`.
    "a tile's value tail across tiles": lambda: _witness(
        (-128.0,) * 128 + (0.0,), (0.0,) * 129, (2.0 ** 127,) * 128 + (0.0,)),
    # Its review of aea29e3fb: a cross term decayed by `e^-256` and raised by `2^254` (one live key a tile,
    # the first tile's others weighing nothing), and a tail's values' weight under a cotangent of `2^127`.
    "a cross term decayed past fp32": lambda: _witness(
        (-256.0,) + (-10000.0,) * 127 + (0.0,), (2.0 ** 127,) + (0.0,) * 128, (2.0 ** 127,) + (0.0,) * 128),
    "a tail's values' weight under a large cotangent": lambda: _witness((0.0, -128.0), (0.0, 0.0),
                                                                        (0.0, 0.0)),
    # Its review of 0fafa2dcb: a tail's values' weight past fp32 under a small cotangent.
    "a tail's values' weight past fp32 under a small cotangent": lambda: _witness(
        (0.0, -81.0), (0.0, 2.0 ** 125), (0.0, 0.0), second=2.0 ** 125),
    # Train 1444's review of ef337c837: a tail's second product of `2^200` in the centre, `2^200 e^-128`,
    # the dominant value's cotangent `(1 + c) / (1 + e^-128)`, about 41335.
    "a tail's second product in the centre": lambda: _witness((0.0, -128.0), (0.0, 2.0 ** 100), (0.0, 0.0),
                                                              second=2.0 ** 100),
}
"""Calls whose output float64 holds and fp32 can: each a finding of train 1407's reviews of the native
Parallax (a4e57bf1f) and of the moments' walk."""


def _centred64(spans):
    """Parallax's output in float64 from its operands, written apart from Dew's (`_float64`'s, its values'
    cotangent aside): what check 1's truth differentiates."""
    def out(query, second, key, second_key, value):
        return _float64(spans)(query, second, key, second_key, value, jnp.zeros_like(query[..., :1]))[0]

    return out


def _plain(query, second, key, second_key, value, spans):
    """Parallax as plain dense fp32 attention computes it (`_centred64`'s formula at its operands' dtype):
    the reference check 1 holds a softmax tail's witness to, which loses it as fp32 attention does."""
    return _centred64(spans)(query, second, key, second_key, value)


def _batches(stream: int, queries: int, values: int):
    """A draw of 8 places: a query, second query, keys and second keys of `queries` batch rows, values and the
    output's cotangent of `values` rows."""
    def draw(seed):
        return normal_draw([54, stream, seed], (queries, 8, 2, 4), (queries, 8, 2, 2), (queries, 8, 1, 4),
                           (queries, 8, 1, 2), (values, 8, 1, 4), (values, 8, 2, 4))

    return draw


def test_a_subnormal_term_decays_and_raises_before_it_rounds():
    """`attention_parallax.exp_scaled` of fp32 subnormals raised back into the normal range: `2^-149` by
    `2^149` is 1 and `3 · 2^-149` by `2^148` is 1.5, their bits read before any multiply (a flushing
    backend's, XLA's CPU, reads a subnormal operand as 0) and every power applied at once, where halving it
    first rounded `2^-149` to 0 (train 1478's K-F2). The least normal's neighbour below `2^-125`
    (`0x00ffffff`) raised by `2^253` is fp32's largest: halved first it rounds up to `2^-126` on a backend
    that keeps subnormals, whose `2^254` overflowed (the confirm review of 0e164c5af8), which only such a
    backend shows (tests/test_gpu_attention.py runs this on a GPU)."""
    least = jnp.float32(2.0 ** -149)
    assert float(attention_parallax.exp_scaled(least, jnp.float32(0.0), 149)) == 1.0
    assert float(attention_parallax.exp_scaled(jnp.float32(3 * 2.0 ** -149), jnp.float32(0.0), 148)) == 1.5
    below = jax.lax.bitcast_convert_type(jnp.uint32(0x00FFFFFF), jnp.float32)
    largest = float(np.finfo(np.float32).max)
    assert float(attention_parallax.exp_scaled(below, jnp.float32(0.0), 253)) == largest
    # Past fp32's largest, its infinity, no NaN of the exact value's difference (round 2 of the confirm).
    assert float(attention_parallax.exp_scaled(jnp.float32(1.0), jnp.float32(0.0), 128)) == float("inf")


