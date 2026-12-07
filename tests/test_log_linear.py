"""Log-linear attention (`dew.nn.kernels.log_linear`, fla's log_linear_attn): its output and gradients on par
with fla's reference, the Fenwick tree's level masks built level by level (fla/ops/log_linear_attn/naive.py),
from float64, one sequence and packed documents (check 1)."""


import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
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


WEIGHED_SEEDS = 32
"""The weighed check's seeds at the two-key-heads site (`assert_as_exact`'s `conditioning`): a value
gradient's row is a token's self-score times its weighted cotangent, one value the whole row is scaled by,
so its worst row's error lies along it (`dew.parity._Draws.ruled`, collinear 0.99999997 on an EPYC 7713),
and two equally exact fp32 orders of that one 16-term dot (its condition 3,173) part by their luck alone:
the 7713's reference rounded it to 3.394e-5 from float64 where Dew's 1.558e-4, a 9684X's reference to Dew's
very bits, and the row rule failed at 4.59 times it. The weighed check judges such an element in units of
the reference's rounding there; at 32 seeds it decided the site on both classes (and at 64)."""


def test_key_heads_serve_their_own_value_heads_packed():
    """Two key heads, each serving two value heads, over packed documents: the output and every operand's
    gradient on par with fla's reference (check 1), so each value head reads its own key head's scores
    (the within-block scores formed once a key head, its value heads mapped inside it: head `g H/G + p`),
    a worst row one value rules judged by the weighed check (`WEIGHED_SEEDS`)."""
    dew = functools.partial(log_linear_attention, max_segments=max(map(len, DOCUMENTS)))
    assert_packed_on_par(dew, naive, functools.partial(draw, groups=2, heads=4),
                         'log-linear attention, two key heads', packed=True, documents=DOCUMENTS,
                         length=LENGTH, seeds=SEEDS[True], conditioning=WEIGHED_SEEDS)


def test_the_bf16_fast_levels_are_as_exact_as_fla():
    """A bf16 call under the fast forms, which takes fla's chunked arithmetic for its levels above a 64-token
    block (`log_linear._fla_levels`), on par from float64 with recorded fla-core's own `chunk_log_linear_attn`
    (`log_linear_sites`' 'fast levels/one sequence', check 1), its output and every operand's gradient, the
    truth fla's naive form in float64: the default route of a bf16 call that packs no document, which no
    check held (row 15787)."""
    from log_linear_sites import the_fast_levels_are_as_exact_as_fla

    the_fast_levels_are_as_exact_as_fla("fast levels/one sequence")


def test_a_rung_recomputing_the_levels_holds_fewer_temporaries_in_a_calls_backward():
    """A bf16 call's training step under the fast forms (its levels above a 64-token block fla's chunked
    arithmetic, `log_linear._levels_above`), compiled for a compile-only A100: under a rung recomputing the
    levels (`residuals.recomputing`, 'log_linear_levels'), each level's read a region its backward forms
    again, it holds fewer temporaries than kept, where its backward held every level's reads at once (row
    15770: 3.01 GB against 1.92 at log-linear-mamba2's widths, 2,734 MB against 1,723 run). XLA's CPU
    compile holds the two alike, so the A100's compile is the one judged."""
    import dataclasses

    from dew.nn.kernels import generation
    from dew.nn.residuals import Residual, recomputing
    from dew.training.ahead import compile_programs

    rows, length, heads, key_width, value_width = 1, 1024, 8, 128, 64
    shapes = (jax.ShapeDtypeStruct((rows, length, 1, key_width), jnp.bfloat16),) * 2 + (
        jax.ShapeDtypeStruct((rows, length, heads, value_width), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, length, heads), jnp.float32),
        jax.ShapeDtypeStruct((rows, length, heads, levels(length)), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, length, heads, value_width), jnp.bfloat16))

    def step(q, k, v, g, scales, do):
        _, pull = jax.vjp(functools.partial(log_linear_attention, scale=1.0), q, k, v, g, scales)
        return pull(do)

    def temporaries(names) -> int:
        with recomputing(names), generation.run_precision(
                dataclasses.replace(generation.numerics(), forms="fast")):
            built = compile_programs({"step": (step, shapes)}, "sm80", memory_only=True)
        return built.programs["step"].memory.temp

    kept, recomputed = temporaries(None), temporaries((Residual.LOG_LINEAR_LEVELS,))
    assert recomputed < kept, (kept, recomputed)
