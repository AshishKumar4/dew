"""Log-linear attention (`dew.nn.kernels.log_linear`, fla's log_linear_attn): its output and gradients on par
with fla's reference, the Fenwick tree's level masks built level by level (fla/ops/log_linear_attn/naive.py),
from float64, one sequence and packed documents (check 1)."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_recurrence_chunk import assert_packed_on_par, hosted, sigmoid

from dew.nn.kernels.log_linear import levels, log_linear_attention

ROWS, LENGTH, GROUPS, HEADS, WIDTH, VALUES = 2, 136, 1, 2, 16, 8
"""Two rows of 136 tokens (nine levels: zero to six within a 64-token block, `log_linear.WITHIN`, seven and
eight a recurrence each), one key group serving two value heads."""
DOCUMENTS = ((0, 13, 50), (0, 70, 99))
"""Each row's packed documents' first tokens: a document of 86 and one of 70 tokens reach level seven."""
SEEDS = {False: 32, True: 32}
"""Each site's declared seeds (one sequence, packed), sized by `seeds_for` on armada."""


def level_mask(level: int, length: int) -> np.ndarray:
    """fla's `construct_level_mask`'s pattern `[T, T]`: the keys a query reaches at `level`."""
    rows, columns = np.indices((length, length))
    if level == 0:
        return rows == columns
    half = 1 << (level - 1)
    base = rows - rows % half
    return (rows % (1 << level) >= half) & (columns + half >= base) & (columns < base)


def naive(query, key, value, g, level_scales, *, starts=None):
    """fla's `naive_log_linear_attn` (scale `N ** -0.5`), each packed document a sequence of its own from
    its first token (`DOCUMENTS`' where `starts` is given)."""
    if starts is not None:
        pieces = []
        for row, begins in enumerate(DOCUMENTS):
            ends = (*begins[1:], LENGTH)
            pieces.append(jnp.concatenate([
                naive(*(x[row:row + 1, begin:end] for x in (query, key, value, g)),
                      level_scales[row:row + 1, begin:end, :, :levels(end - begin)])
                for begin, end in zip(begins, ends, strict=True)], axis=1))
        return jnp.concatenate(pieces)
    every = range(math.ceil(math.log2(query.shape[1])) + 1)
    return (_masked(query, key, value, g, level_scales, every) * WIDTH ** -0.5).astype(value.dtype)


def _masked(query, key, value, g, level_scales, among) -> jax.Array:
    """`naive`'s sum over the levels `among` of one sequence, in at least fp32 and unscaled."""
    length = query.shape[1]
    work = jnp.promote_types(value.dtype, jnp.float32)
    q, k = (jnp.repeat(x.astype(work), value.shape[2] // query.shape[2], axis=2) for x in (query, key))
    running = jnp.cumsum(g.astype(work), axis=1).transpose(0, 2, 1)
    causal = np.tril(np.ones((length, length), bool))
    decay = jnp.exp(jnp.where(causal, running[..., :, None] - running[..., None, :], -jnp.inf))
    weights = level_scales.astype(work).transpose(0, 2, 1, 3)
    mixed = sum(decay * level_mask(level, length) * weights[..., level, None] for level in among)
    scores = jnp.einsum('bhlc,blhn,bchn->bhlc', mixed, q, k)
    return jnp.einsum('bhlc,bchp->blhp', scores, value.astype(work))


def draw(seed: int, groups: int = GROUPS, heads: int = HEADS, dtype=jnp.float32):
    """Operands from `seed`, `groups` key heads serving `heads` value heads: unit queries and keys and
    values in `dtype`, a log decay `log sigmoid` and level weights about one in fp32, and a cotangent of the
    output in `dtype`."""
    normal = np.random.default_rng([seed, 3]).standard_normal
    q, k = (normal((ROWS, LENGTH, groups, WIDTH)) for _ in range(2))
    q, k = (x / np.linalg.norm(x, axis=-1, keepdims=True) for x in (q, k))
    v = normal((ROWS, LENGTH, heads, VALUES))
    g = np.log(sigmoid(normal((ROWS, LENGTH, heads)) + 2.0))
    weights = 1.0 + 0.3 * normal((ROWS, LENGTH, heads, levels(LENGTH)))
    return (*(hosted(x, dtype) for x in (q, k, v)), *(hosted(x) for x in (g, weights)),
            hosted(normal((ROWS, LENGTH, heads, VALUES)), dtype))


def test_key_heads_serve_their_own_value_heads_packed():
    """Two key heads, each serving two value heads, over packed documents: the output and every operand's
    gradient on par with fla's reference (check 1), so each value head reads its own key head's scores
    (the within-block scores formed once a key head, its value heads mapped inside it: head `g H/G + p`)."""
    dew = functools.partial(log_linear_attention, max_segments=max(map(len, DOCUMENTS)))
    assert_packed_on_par(dew, naive, functools.partial(draw, groups=2, heads=4),
                         'log-linear attention, two key heads', packed=True, documents=DOCUMENTS,
                         length=LENGTH, seeds=SEEDS[True])


def _two_tokens(weights, values=(1.0, 1.0)):
    """Two tokens' log-linear attention, one level apart: unit queries and keys, no decay, a unit scale,
    each token's level weights `weights` `[2, 2]` and its value `values`."""
    ones = jnp.ones((1, 2, 1, 1), jnp.float32)
    value = jnp.asarray(values, jnp.float32).reshape(1, 2, 1, 1)
    return functools.partial(log_linear_attention, ones, ones, value, jnp.zeros((1, 2, 1), jnp.float32),
                             scale=1.0), jnp.asarray(weights, jnp.float32).reshape(1, 2, 1, 2)


def _tokens(length: int, where, values):
    """A bf16 operand `[1, length, 1, 1]`, zero but at the tokens `where`, which take `values`."""
    return jnp.zeros((1, length, 1, 1), jnp.bfloat16).at[0, jnp.asarray(where)].set(
        jnp.asarray(values).reshape(-1, 1, 1))


def test_a_bf16_levels_nan_key_reads_nan_for_its_live_value_heads_alone():
    """Two value heads of one key head, a bf16 level-8 read (193 tokens) at token 192 of token 0's NaN key
    against unit values, four decays of -80 at tokens 128 to 131, the first head's token 1 vanished: zero for
    the first, its reset cutting the key out of its write, and NaN for the second, which reads it live, the
    keys shared by both heads' memories (a value head's keys formed apart for its mask took a GH200's
    forward from 1.10 to 3.15 ms, M-JS-317b)."""
    weights = jnp.zeros((1, 193, 2, levels(193)), jnp.float32).at[0, 192, :, 8].set(1.0)
    g = jnp.zeros((1, 193, 2), jnp.float32).at[0, 128:132].set(-80.0).at[0, 1, 0].set(-jnp.inf)
    values = jnp.zeros((1, 193, 2, 1), jnp.bfloat16).at[0, 0].set(1.0)
    out = log_linear_attention(_tokens(193, [192], [1.0]), _tokens(193, [0], [jnp.nan]), values, g, weights,
                               scale=1.0)
    found = np.asarray(out, np.float32)[0, 192, :, 0]
    assert found[0] == 0 and np.isnan(found[1]), found


def test_a_bf16_levels_infinite_key_under_a_spent_prefix_reads_zero():
    """A bf16 level-9 read (321 tokens) at token 320 by a unit query weighed 1 of token 0's infinite key
    against a value of 1, four live decays of -80 at tokens 256 to 259 (its prefix -320, past every finite
    fp32 value; its own chunk's decay zero): zero, the infinite key's NaN-ness an overflow's, cleared past
    a decay that keeps no finite value as an overflowed memory is (`log_linear._dropped`), where injected
    after the product it read NaN (train 1431's head review); a NaN key there reads NaN."""
    weights = jnp.zeros((1, 321, 1, levels(321)), jnp.float32).at[0, 320, 0, 9].set(1.0)
    g = jnp.zeros((1, 321, 1), jnp.float32).at[0, 256:260].set(-80.0)
    unit = _tokens(321, [0], [1.0])
    for key, expected_nan in ((jnp.inf, False), (jnp.nan, True)):
        out = log_linear_attention(_tokens(321, [320], [1.0]), _tokens(321, [0], [key]), unit, g, weights,
                                   scale=1.0)
        found = np.asarray(out, np.float32)[0, 320, 0, 0]
        assert np.isnan(found) if expected_nan else found == 0, (key, found)


@pytest.mark.parametrize(("query", "key", "cotangent", "decay", "kept"), [
    (1.0, 2.0 ** 127, 2.0 ** 127, -90.0, True), (1.0, 2.0 ** 127, 2.0 ** 127, -150.0, True),
    (1.0, 1.0, 2.0 ** 120, -120.0, False), (1.0, 2.0 ** -120, 2.0 ** 100, -25.0, False),
    (1.0, 2.0 ** 127, 2.0 ** 127, -200.0, False)])
def test_a_bf16_levels_decay_gradient_is_the_cotangent_times_its_decayed_read(query, key, cotangent, decay,
                                                                              kept):
    """A bf16 level-7 read (67 tokens) at token 66 of token 0's key against a value of 1, decayed by `decay`
    over tokens 64 to 66 (a third each, every one live), under `cotangent` there: each of those decays'
    gradients the cotangent times the decayed read (`scan.scaled_exp`'s declared transpose, as the plain
    formula's; Main's ruling on row 13750, 11-28). Where the decay keeps the read normal (`kept`),
    `cotangent * query * key * exp(decay)` in float64's binade: `2^254 e^-90` (2.4e37) and `2^254 e^-150`,
    where autodiff through the decay's factors overflowed (train 1379's review K-F2); where it underflows
    (`1 e^-120` by 2^120, a key of 2^-120 under `e^-25` by 2^100, `2^127 e^-200` by 2^127), zero, as the
    plain formula's, and every output finite."""
    weights = jnp.zeros((1, 67, 1, levels(67)), jnp.float32).at[0, 66, 0, 7].set(1.0)
    g = jnp.zeros((1, 67, 1), jnp.float32).at[0, 64:67].set(decay / 3)

    def call(decays):
        return log_linear_attention(_tokens(67, [66], [query]), _tokens(67, [0], [key]),
                                    _tokens(67, [0], [1.0]), decays, weights, scale=1.0)

    out, pull = jax.vjp(call, g)
    (dg,) = pull(_tokens(67, [66], [cotangent]))
    found = np.asarray(dg, np.float64)[0, 64:67, 0]
    whole = 3 * float(np.float32(decay / 3))
    assert np.isfinite(np.asarray(out, np.float32)).all(), out
    assert np.isfinite(found).all(), dg
    if kept:
        assert (found != 0).all(), dg
        assert (np.frexp(found)[1] == np.frexp(cotangent * query * key * np.exp(whole))[1]).all(), (found, dg)
    else:
        np.testing.assert_array_equal(found, np.zeros(3))


@pytest.mark.parametrize("target", ["sm80", "sm90", "sm100", "sm120"])
def test_packed_levels_train_on_the_template_and_unpacked_ones_take_no_recurrence(target):
    """A log-linear call of Kimi's geometry (64 value heads on one key head of 128, bf16), traced as each
    GPU family's device: over two packed documents each level's recurrence takes the recurrence template
    for its forward and its gradient (`generation.routes`), where a key head's value heads summed in one
    program held sm120's consumer-fed scores' gradient launch past 255 registers and every level trained on
    the portable math, 1091 ms of a step against its forward's 4.6 (row 10522); unpacked, no level takes a
    recurrence (each two products a block, `log_linear._levels_above`) and no route refuses; and unpacked in
    the accurate forms each level takes its recurrence, the portable recurrence's range."""
    from dew.nn.kernels import generation
    from dew.nn.precision import Numerics

    length, heads = 512, 64
    shapes = [jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in (
        ((1, length, 1, 128), jnp.bfloat16), ((1, length, 1, 128), jnp.bfloat16),
        ((1, length, heads, 64), jnp.bfloat16), ((1, length, heads), jnp.float32),
        ((1, length, heads, levels(length)), jnp.bfloat16))]

    def routed(starts):
        def call(*operands):
            return log_linear_attention(*operands, scale=1.0, starts=starts,
                                        max_segments=None if starts is None else 2)

        with generation.assumed(target), generation.routes() as found:
            jax.eval_shape(lambda *x: jax.vjp(call, *x)[1](call(*x)), *shapes)
        return found

    starts = jnp.zeros((1, length), bool).at[0, jnp.asarray([0, length // 2])].set(True)
    taken = {(route.kernel, None if route.refusal is None else route.refusal.code)
             for route in routed(starts) if route.choice == generation.Choice.GATED_DELTA_RULE}
    assert taken == {("mosaic_gpu", None)}, taken
    unpacked = [route for route in routed(None)
                if route.choice == generation.Choice.GATED_DELTA_RULE or route.refusal is not None]
    assert not unpacked, unpacked
    with generation.run_precision(Numerics(forms='accurate')):
        accurate = {route.choice for route in routed(None)}
    assert generation.Choice.GATED_DELTA_RULE in accurate, accurate


def test_a_level_weights_forward_derivative_is_its_tangents_gathered():
    """The pairs' level weights' forward derivative (`jax.jvp`, `jax.linearize`) of a two-token call whose
    level weights alone move: the call is linear in them, so its tangent is the call at the direction, as
    its select chain's was, where a custom reverse rule alone refused forward mode (head review of
    9d435e066; `log_linear._level_pairs`, a linear map whose transpose selects and sums)."""
    attend, weights = _two_tokens([[0.5, 0.25], [0.75, 1.0]])
    direction = jnp.asarray([[1.0, -2.0], [0.5, 3.0]], jnp.float32).reshape(weights.shape)
    _, tangent = jax.jvp(attend, (weights,), (direction,))
    _, linear = jax.linearize(attend, weights)
    np.testing.assert_array_equal(np.asarray(tangent), np.asarray(attend(direction)))
    np.testing.assert_array_equal(np.asarray(linear(direction)), np.asarray(tangent))
