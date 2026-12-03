"""Parallax attention on the template's walk (`attention_parallax`, docs/design/kernel-templates.md row 54):
its output and its five operands' cotangents on par with its reference's (`attention_parallax.reference`)
against float64, over the span forms a call takes."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_forms import ROUNDED
from contract_support import normal_draw
from reference_error import FEWEST_SEEDS, assert_as_exact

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


def test_a_query_of_one_key_reads_its_value_whatever_its_second_product():
    """One visible key of second product 2^20 and value 2^120: Parallax reads the value exactly, its moments
    centred (`attention_parallax.moments`: one key's covariance is 0), where `a (1 + c)` and `b` each
    overflowed to inf and their difference read NaN; and at a second product of 2^24 its value's cotangent
    is the output's, its weight `1 + (c - t)` 1 exactly, where `(1 + c) - t` rounded to 0."""
    *operands, spans = _one_key(2.0 ** 20, 2.0 ** 120)
    out = attention_parallax.attend(*operands, spans)
    np.testing.assert_array_equal(np.asarray(out)[0, 0, 0], 2.0 ** 120)
    *operands, spans = _one_key(2.0 ** 24, 1.0)
    _, pull = jax.vjp(lambda value: attention_parallax.attend(*operands[:4], value, spans), operands[4])
    cotangent = jnp.zeros((1, 2, 1, 4), jnp.float32).at[0, 0, 0].set(1.0)
    np.testing.assert_array_equal(np.asarray(pull(cotangent)[0])[0, 0, 0], 1.0)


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
COTANGENTS = {"values' weights past fp32 under a small cotangent": 2.0 ** -100,
              "a tail's values' weight under a large cotangent": 2.0 ** 127,
              "a tail's values' weight past fp32 under a small cotangent": 2.0 ** -100}
"""The output's cotangent of a witness (`WITNESSES`) where it is not 1."""
"""Calls whose output float64 holds and fp32 can: each a finding of train 1407's reviews of the native
Parallax (a4e57bf1f) and of the moments' walk."""
TAILS = frozenset({
    "a tail's values' weight past fp32 under a small cotangent",
    'a cross term decayed past fp32',
    "a softmax tail's second product",
    "a tail's values' weight under a large cotangent",
    "a tile's tail across tiles",
    "a tile's value tail across tiles",
    "a value's softmax tail",
})
"""The witnesses whose truth is a softmax tail's exponential, which no fp32 arithmetic rounds once: held by
check 1 against the dense reference, every other to float64 rounded once (`ROUNDED`) (Main's ruling of
2026-11-27 on Parallax P-II's gate)."""


def _value_cotangent(attend, spans):
    """`attend`'s output and its values' cotangent under the draw's output cotangent."""
    def run(query, second, key, second_key, value, cotangent):
        out, pull = jax.vjp(lambda value: attend(query, second, key, second_key, value, spans), value)
        return out, pull(cotangent)[0]

    return run


@pytest.mark.parametrize("arm", ["walk", "reference"])
@pytest.mark.parametrize("case", sorted(set(WITNESSES) - TAILS))
def test_parallax_reads_float64s_output_at_fp32s_ends(case, arm):
    """Parallax's output and its values' cotangent (`attention_parallax.attend`, its walk and its first
    derivative; and `attention_parallax.reference`, every higher order's) float64's rounded once (check 1,
    `ROUNDED`) at calls of second products and values at fp32's ends (`WITNESSES`, each exact or one
    rounding of float64's): one key whose second product `2^100 · 2^40` passes fp32 (its second query
    taken by its row's power first, `second_powers`), signed second weights of `±2^127`, a covariance
    whose raw sums pass fp32 where it is 0, a tile of logits 256 after one of 0 whose key carries `2^100`
    (Chan's merge, `merged`), a centre `2^25 + 2` held as its pair across an empty tile (`merged`: its
    values' cotangent 1.5 and -0.5, where flattened it read 0.5 and -1.5), and values' weights of `±2^138`
    under a cotangent of `2^-100` (`derivative`: `±2^38`, where the weights alone overflowed)."""
    *operands, spans = WITNESSES[case]()
    cotangent = jnp.full((1, operands[0].shape[1], operands[0].shape[2], operands[4].shape[-1]),
                         COTANGENTS.get(case, 1.0), jnp.float32)
    attend = attention_parallax.attend if arm == "walk" else attention_parallax.reference
    assert_as_exact(jax.jit(_value_cotangent(attend, spans)), ROUNDED, lambda seed: (*operands, cotangent),
                    f"parallax {case} ({arm})", seeds=FEWEST_SEEDS, truth_fn=jax.jit(_float64(spans)))


@pytest.mark.parametrize("case", sorted(TAILS))
def test_parallax_keeps_a_softmax_tails_output_on_par_with_its_reference(case):
    """Parallax's output and its values' cotangent (`attention_parallax.attend`) on par with its dense
    reference's (`attention_parallax.reference`) against float64 (check 1) at a softmax tail's corners
    (`TAILS`): a weight of `e^-128` against a second product of `2^126` (`exp_scaled`), a tile at logit -128
    whose `2^126` meets the next tile's share before it rounds, a weight of `e^-128` over a value of `2^127`
    (the mean's raised tier), a tile's share past 1 over values of `2^127`, a cross term decayed by `e^-256`
    and raised by `2^254` (every power with its decay at once), and a tail's values' weight under a cotangent
    of `2^127` (the values' raised tier). The reference's derivative is autodiff of its moments, whose tail
    tiers' powers meet the cotangent after their products: under a cotangent of `2^127` its tail's values'
    cotangent reads 0, as the plain fp32 formula's does, within every order's finite contract
    (`test_parallax_holds_every_order`; Main's ruling of 2026-11-27)."""
    *operands, spans = WITNESSES[case]()
    cotangent = jnp.full((1, operands[0].shape[1], operands[0].shape[2], operands[4].shape[-1]),
                         COTANGENTS.get(case, 1.0), jnp.float32)
    assert_as_exact(jax.jit(_value_cotangent(attention_parallax.attend, spans)),
                    jax.jit(_value_cotangent(attention_parallax.reference, spans)),
                    lambda seed: (*operands, cotangent), f"parallax {case}", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(_float64(spans)))
    # The walk's zeros float64's rounded to fp32 alone, where the reference may share a loss check 1
    # compares against: each leaf a value wherever its truth is one.
    with jax.enable_x64(new_val=True):
        truth = _float64(spans)(*(np.asarray(x, np.float64) for x in (*operands, cotangent)))
    for found, true in zip(_value_cotangent(attention_parallax.attend, spans)(*operands, cotangent), truth,
                           strict=True):
        np.testing.assert_array_equal(np.asarray(found) != 0, np.asarray(true, np.float32) != 0)


def _centred64(spans):
    """Parallax's output in float64 from its operands, written apart from Dew's (`_float64`'s, its values'
    cotangent aside): what check 1's truth differentiates."""
    def out(query, second, key, second_key, value):
        return _float64(spans)(query, second, key, second_key, value, jnp.zeros_like(query[..., :1]))[0]

    return out


def test_parallax_across_key_tiles_and_their_empty_ones_is_on_par_with_float64():
    """Parallax over 300 queries of 2 heads by 300 keys of 1 in a causal window of 8 (each row's keys
    within a tile or across a tile's edge, every other tile of its row empty), its output and its five
    operands' cotangents on par with its reference's (check 1) against float64's of the plain centred
    formula written apart (`_float64`), so its tiles' merges (`attention_parallax.merged`) and their empty
    parts are measured."""
    length = 300
    spans = template.spans(length, length, 1, causal=True, sliding_window=8)

    def draw(seed):
        return normal_draw([5454, seed], (1, length, 2, 16), (1, length, 2, 8), (1, length, 1, 16),
                           (1, length, 1, 8), (1, length, 1, 16), (1, length, 2, 16))

    assert_as_exact(jax.jit(differentiated(attention_parallax.attend, spans)),
                    jax.jit(differentiated(attention_parallax.reference, spans)), draw,
                    "parallax across key tiles", seeds=FEWEST_SEEDS,
                    truth_fn=jax.jit(differentiated(lambda *xs: _centred64(spans)(*xs[:5]), spans)))


def _every_cotangent(attend, spans):
    """`attend`'s output and its five operands' cotangents under the draw's output cotangent."""
    def run(query, second, key, second_key, value, cotangent):
        out, pull = jax.vjp(lambda *xs: attend(*xs, spans), query, second, key, second_key, value)
        return out, *pull(cotangent)

    return run


def _plain(query, second, key, second_key, value, spans):
    """Parallax as plain dense fp32 attention computes it (`_centred64`'s formula at its operands' dtype):
    the reference check 1 holds a softmax tail's witness to, which loses it as fp32 attention does."""
    return _centred64(spans)(query, second, key, second_key, value)


def _on_par_with_plain_fp32(operands, spans, cotangent, label: str, reference=_plain) -> None:
    """Parallax's output and five cotangents (`attention_parallax.attend`) on par with a dense fp32
    reference's (`reference`: plain fp32 attention's, `_plain`, by default) against float64 (check 1), and
    nonzero wherever float64's rounded to fp32 is."""
    assert_as_exact(jax.jit(_every_cotangent(attention_parallax.attend, spans)),
                    jax.jit(_every_cotangent(reference, spans)), lambda seed: (*operands, cotangent), label,
                    seeds=FEWEST_SEEDS, truth_fn=jax.jit(_every_cotangent(_plain, spans)))
    with jax.enable_x64(new_val=True):
        truth = _every_cotangent(_plain, spans)(*(np.asarray(x, np.float64) for x in (*operands, cotangent)))
    found = _every_cotangent(attention_parallax.attend, spans)(*operands, cotangent)
    for leaf, true in zip(found, truth, strict=True):
        np.testing.assert_array_equal(np.asarray(leaf) != 0, np.asarray(true, np.float32) != 0)


def test_a_value_tails_logit_cotangents_keep_it():
    """A weight of `e^-128` over a value of `2^125` beside a key of weight 1 and value 0, a unit cotangent:
    every cotangent on par with its dense reference's (`attention_parallax.reference`) against float64
    (check 1, Main's ruling on a tail's gradients), the query's and keys' nonzero, `g · a` summed with each
    `g · v` decayed whole (`attention_parallax.derivative`), where `e^-128` rounded to 0 first and the
    dominant key's logit cotangent, about `-2^127 e^-128`, read 0 (train 1407's review of 68a95bc01, held to
    check 1 by train 1423's)."""
    *operands, spans = _witness((0.0, -128.0), (0.0, 0.0), (0.0, 2.0 ** 125))
    _on_par_with_plain_fp32(operands, spans, jnp.ones((1, 1, 1, 4), jnp.float32),
                            "parallax's value tail's cotangents",
                            reference=attention_parallax.reference)


def _batches(stream: int, queries: int, values: int):
    """A draw of 8 places: a query, second query, keys and second keys of `queries` batch rows, values and the
    output's cotangent of `values` rows."""
    def draw(seed):
        return normal_draw([54, stream, seed], (queries, 8, 2, 4), (queries, 8, 2, 2), (queries, 8, 1, 4),
                           (queries, 8, 1, 2), (values, 8, 1, 4), (values, 8, 2, 4))

    return draw


def _tiled_keys(entries: dict[int, tuple[float, float, float]], count: int):
    """One query of 0 over `count` keys of logit 0 (`_logits_of`), the keys at `entries`' places alone
    visible, each `(logit, second key, value)` against a second query of 1, its value one channel."""
    query, key = _logits_of([entries.get(place, (0.0,) * 3)[0] for place in range(count)])
    seconds = [entries.get(place, (0.0,) * 3)[1] for place in range(count)]
    values = [entries.get(place, (0.0,) * 3)[2] for place in range(count)]
    valid = jnp.zeros((1, count), bool).at[0, jnp.asarray(sorted(entries))].set(True)
    return (query, jnp.ones((1, 1, 1, 1), jnp.float32), key,
            jnp.asarray(seconds, jnp.float32)[None, :, None, None],
            jnp.asarray(values, jnp.float32)[None, :, None, None], template.spans(1, count, 1, valid=valid))


def test_covariances_that_cancel_across_tiles_bound_no_later_merge():
    """Equal logits over three tiles: second products `±2^200` (a second query of `2^100`) over values
    `±2^100` whose two tiles' covariances `±2^300` cancel exactly, and a third tile of second products 0 and
    values 3: the output their mean 1, the cancelled covariance's power cleared
    (`attention_parallax.Moments.spread`), where it held `2^300` and took the mean to 0 (train 1444's
    review)."""
    big, value = 2.0 ** 100, 2.0 ** 100
    entries = {0: (0.0, big, value), 1: (0.0, -big, -value), 128: (0.0, big, -value),
               129: (0.0, -big, value), 256: (0.0, 0.0, 3.0), 257: (0.0, 0.0, 3.0)}
    query, _, key, second_key, values, spans = _tiled_keys(entries, 258)
    second = jnp.full((1, 1, 1, 1), 2.0 ** 100, jnp.float32)
    out = attention_parallax.attend(query, second, key, second_key, values, spans)
    np.testing.assert_array_equal(np.asarray(out), np.ones((1, 1, 1, 1), np.float32))


@pytest.mark.parametrize(("batch", "queries"), [(1, 0), (0, 1)], ids=["no queries", "no batch rows"])
def test_a_call_of_no_queries_pulls_back_zeros(batch, queries):
    """No query over one key (`template.spans(0, 1, 1)`), or no batch row (`template.spans(1, 1, 0)`): every
    operand's cotangent zeros of its shape, a key's landing over no query `_NONE`
    (`attention_parallax._landing`), where its maximum over no query failed (train 1444's review), and the
    keys' cotangents gathered back to their extent stated, where no batch row's inferred none from zero
    elements (train 1511's K-F3)."""
    operands = (jnp.zeros((batch, queries, 1, 4), jnp.float32),
                jnp.zeros((batch, queries, 1, 1), jnp.float32), jnp.ones((batch, 1, 1, 4), jnp.float32),
                jnp.ones((batch, 1, 1, 1), jnp.float32), jnp.ones((batch, 1, 1, 4), jnp.float32))
    spans = template.spans(queries, 1, batch)
    out, pull = jax.vjp(lambda *xs: attention_parallax.attend(*xs, spans), *operands)
    for grad, operand in zip(pull(jnp.zeros_like(out)), operands, strict=True):
        np.testing.assert_array_equal(np.asarray(grad), np.zeros(operand.shape, np.float32))


@pytest.mark.parametrize("arm", ["walk", "reference"])
def test_a_second_product_direction_is_centred_before_the_values(arm):
    """Equal logits, second products 0, values `[2^127, 2^126]` along second products `[4, 0]`: the
    tangent plain fp32's `-2^126`, the direction centred (`[-1, 1]` of its weights) before it meets the
    values (`attention_parallax._dense_tangent`), where its weighted sum `2^128` overflowed before the
    mean's `3 · 2^126` met it (train 1444's review)."""
    query, second, key, second_key, value, spans = _witness((0.0, 0.0), (0.0, 0.0), (2.0 ** 127, 2.0 ** 126))
    attend = attention_parallax.attend if arm == "walk" else attention_parallax.reference
    direction = jnp.zeros_like(second_key).at[0, 0, 0, 0].set(4.0)
    _, tangent = jax.jvp(lambda second_key: attend(query, second, key, second_key, value, spans),
                         (second_key,), (direction,))
    np.testing.assert_array_equal(np.asarray(tangent), np.full((1, 1, 1, 4), -(2.0 ** 126), np.float32))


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


def test_a_second_keys_pullback_restores_its_rows_power_after_the_values():
    """The dense call's pullback along its second keys (`reference`'s, the derivative's higher orders):
    second keys `[2^124, -2^124]` of a second query 1 over constant values 1 under a cotangent of `2^127`
    pull back exactly 0, the rows' power `2^-1` restored once the values met the cotangent and the row
    centred it, where restored on the cotangent, or before the centring, it doubled `2^127` to infinity
    and read NaN (train 1500's fix's reviews)."""
    second_key = jnp.asarray([2.0 ** 124, -(2.0 ** 124)], jnp.float32).reshape(1, 2, 1, 1)
    value = jnp.ones((1, 2, 1, 1), jnp.float32)
    one = jnp.ones((1, 1, 1, 1), jnp.float32)
    spans = template.spans(1, 2, 1)
    _, pull = jax.vjp(lambda second_key: attention_parallax.reference(
        jnp.zeros((1, 1, 1, 1), jnp.float32), one, jnp.zeros((1, 2, 1, 1), jnp.float32), second_key, value,
        spans, scale=1.0), second_key)
    np.testing.assert_array_equal(np.asarray(pull(jnp.full((1, 1, 1, 1), 2.0 ** 127, jnp.float32))[0]), 0.0)


@pytest.mark.parametrize(("second", "second_key", "value", "direction", "expected"), [
    (1.0, 2.0 ** 124, 1.0, 1.0, -(2.0 ** 124)),
    (2.0 ** 8, 2.0 ** 119, 2.0 ** -10, 2.0 ** 10, -(2.0 ** 119)),
], ids=["power taken back", "small values first"])
def test_a_second_queries_tangent_restores_its_rows_power_after_the_values(second, second_key, value,
                                                                           direction, expected):
    """Parallax's forward-mode tangent along its second query (`reference`'s, the derivative's higher
    orders), one query over second keys `±second_key` and values `±value`, whose rows' power holds the
    products: the plain formula's `expected`, the centred direction met by the values before the power
    restores it. Second keys `±2^124` read `-2^123`, the power not taken back (train 1500's review); `2^8`
    against `±2^119` over values `±2^-10` along `2^10` read infinity, restored before the values (its fix's
    review)."""
    keys = jnp.asarray([second_key, -second_key], jnp.float32).reshape(1, 2, 1, 1)
    values = jnp.asarray([value, -value], jnp.float32).reshape(1, 2, 1, 1)
    spans = template.spans(1, 2, 1)

    def along(second):
        return attention_parallax.attend(jnp.zeros((1, 1, 1, 1), jnp.float32), second,
                                         jnp.zeros((1, 2, 1, 1), jnp.float32), keys, values, spans, scale=1.0)

    tangent = jax.jvp(along, (jnp.full((1, 1, 1, 1), second, jnp.float32),),
                      (jnp.full((1, 1, 1, 1), direction, jnp.float32),))[1]
    assert float(tangent[0, 0, 0, 0]) == expected


def test_a_second_keys_pullback_weighs_its_cotangent_before_it_centres_it():
    """The dense call's pullback along its second keys over four equal logits, a second query 1, second keys
    0 and values `[1, 1, 1, -1]`, under a cotangent of `3 · 2^126`: `[-3, -3, -3, 9] · 2^123`, each key's
    `dO · v` weighed before the row centres it, where centred first the last key's `9 · 2^125` overflowed
    (train 1500's fix's confirm review)."""
    one = jnp.ones((1, 1, 1, 1), jnp.float32)
    value = jnp.asarray([1.0, 1.0, 1.0, -1.0], jnp.float32).reshape(1, 4, 1, 1)
    spans = template.spans(1, 4, 1)
    _, pull = jax.vjp(lambda second_key: attention_parallax.reference(
        jnp.zeros((1, 1, 1, 1), jnp.float32), one, jnp.zeros((1, 4, 1, 1), jnp.float32), second_key, value,
        spans, scale=1.0), jnp.zeros((1, 4, 1, 1), jnp.float32))
    found = pull(jnp.full((1, 1, 1, 1), 3 * 2.0 ** 126, jnp.float32))[0]
    expected = np.asarray([-3, -3, -3, 9], np.float32) * 2.0 ** 123
    np.testing.assert_array_equal(np.asarray(found).ravel(), expected)


