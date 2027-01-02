"""DeltaFormer's attention (row 1450; fla's `deltaformer_attn`, fla/ops/deltaformer): each token's value
corrected by its earlier tokens' corrected values under a strictly causal softmax of the scores, then read by
causal softmax attention,

    u_t = v_t - beta_t sum_{j < t} P_tj u_j,   P = softmax over j < t of q_t . k_j / sqrt(D),
    o_t = sum_{j <= t} A_tj u_j,               A = softmax over j <= t of q_t . k_j / sqrt(D),

so `u = (I + diag(beta) P)^-1 v`, a unit lower-triangular system (`deltaformer`); packed documents take each
softmax and the system within their own tokens."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular

from dew._rime.composites import common as rime_common
from dew.nn import attention_rime
from dew.nn.attention_masks import KeySpans, dense, spans
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.documents import with_documents
from dew.nn.kernels import generation
from dew.nn.kernels.selection import KernelRefused, Refusal, forced
from dew.nn.precision import EXACT_FLOAT32, at_least_fp32, float32_einsum

CHUNK = 64
"""The tokens `deltaformer` corrects a step: each step's earlier tokens one attention call, its own a
triangular system of `CHUNK` rows."""


def masked_softmax(scores, allowed):
    """A row-wise softmax over the `allowed` positions, zero elsewhere and on a row with none (fla's
    `tril_softmax`, its denominator clamped at 1e-20). A position not allowed takes no part in the row's
    maximum, whatever the allowed scores (an allowed score of -2e30 beside none is the row's whole weight),
    and its exponential is of -inf, zero with a zero slope; a row with none takes its maximum as zero."""
    peak = jnp.max(jnp.where(allowed, scores, -jnp.inf), axis=-1, keepdims=True)
    peak = jax.lax.stop_gradient(jnp.where(jnp.isneginf(peak), 0.0, peak))
    weights = jnp.exp(jnp.where(allowed, scores - peak, -jnp.inf))
    return weights / jnp.maximum(jnp.sum(weights, axis=-1, keepdims=True), 1e-20)


def causal_masks(length: int, starts):
    """The strictly causal and causal masks `[B or 1, 1, T, T]`, each within a packed document
    (`documents.with_documents`; `starts` `[B, T]`, a document's first tokens) where given."""
    tokens = jnp.arange(length)
    strict = (tokens[None, :] < tokens[:, None])[None, None]
    causal = (tokens[None, :] <= tokens[:, None])[None, None]
    if starts is None:
        return strict, causal
    # Each token's document an id from one up (zero is padding's, which sees nothing).
    segments = jnp.cumsum(jnp.asarray(starts, jnp.int32), axis=1) + 1
    return with_documents(strict, segments), with_documents(causal, segments)


def deltaformer(query, key, value, beta=None, starts=None, *, chunk: int = CHUNK):
    """DeltaFormer's attention on Rime's launch where its planner takes it (`_attend`), `query`, `key` and
    `value` `[B, T, H, D]`, `beta` `[B, T, H]` (ones where None), `starts` `[B, T]` each packed document's
    first token: its corrected values a `chunk` of tokens a step (`_corrected`), then the causal attention
    over them, every operand of both in at least fp32 (a corrected value rounded to a 16-bit operand's dtype
    reads another's correction as nothing). Its output `[B, T, H, D]` in the operands' dtype."""
    dtype = jnp.result_type(query, key, value)
    work = at_least_fp32(dtype)
    batch, length, heads, width = query.shape
    beta = jnp.ones((batch, length, heads), work) if beta is None else jnp.asarray(beta, work)
    scale = width ** -0.5
    tokens = jnp.arange(length, dtype=jnp.int32)
    # Each token's document's first token.
    first = (jnp.zeros((batch, length), jnp.int32) if starts is None
             else jax.lax.cummax(jnp.where(jnp.asarray(starts, bool), tokens[None, :], 0), axis=1))
    padded = -(-length // chunk) * chunk

    def laid(x, fill=0):
        # The token axis padded to whole chunks: a padded token comes after every real one, which reads
        # none past itself.
        return jnp.pad(x, [(0, 0), (0, padded - length)] + [(0, 0)] * (x.ndim - 2), constant_values=fill)

    q, k, v = (laid(jnp.asarray(t, work)) for t in (query, key, value))
    corrected = _corrected(q, k, v, laid(beta), laid(first, padded), chunk=chunk, scale=scale)[:, :length]
    # Each token's document's tokens to its own: a plain causal call's, else from its document's first.
    causal = (spans(length, length, batch, causal=True) if starts is None else
              KeySpans(first, jnp.broadcast_to(tokens + 1, first.shape), None, None, keys=length,
                       reached=(-1, 0)))
    out, _ = _attend(q[:, :length], k[:, :length], corrected, causal, scale=scale, rounded=dtype == work)
    return out.astype(dtype)


def _attend(query, key, value, seen: KeySpans, **options) -> tuple[jax.Array, jax.Array]:
    """`attention_rime.attend` of DeltaFormer's attention: on Rime's launches where Rime's planner takes them
    at these operands, forward and reverse, else their meaning walked in XLA both ways (`rime_common.meaning`,
    the attention's `blockwise` route), the route it takes reported either way (`generation.route`): an fp32
    prefill's reverse, every DeltaFormer call's, Rime's attention declines on every GPU. A run naming the
    attention's kernel (`dew.kernels.use(attention=...)`) takes it where it gives the softmax's log-sum-exp
    beside the output over key spans: Rime's, its planner's refusal raised (`KernelRefused`), the blockwise
    walk (that meaning) or XLA's dense call (`_dense`); any other refused."""
    launch = functools.partial(attention_rime.attend, **options)
    named = forced(generation.Choice.ATTENTION)

    def step(query, key, value, seen):
        out, pull = jax.vjp(lambda *operands: launch(*operands, seen), query, key, value)
        return out, pull(out)

    if named in ('blockwise', 'xla'):
        generation.route(generation.Choice.ATTENTION, kernel=named)
        if named == 'xla':
            # The named XLA call as XLA writes it (`composites.common.xla_passthrough`).
            return rime_common.xla_passthrough(functools.partial(_dense, scale=options['scale']), query, key,
                                               value, seen)
        with rime_common.meaning():
            return launch(query, key, value, seen)
    if named not in (None, 'auto', 'rime'):
        raise KernelRefused(generation.Choice.ATTENTION, named, Refusal(
            'lse', "DeltaFormer's attention reads its softmax's log-sum-exp beside its output over key "
            "spans, which Rime's launch, the blockwise walk and XLA's dense call give and no other returns"))
    # Asked of the launches traced on no mesh, as a device runs them, on the call's GPU (`attention_rime`'s
    # planner's question).
    reason = generation.unplaced(lambda: rime_common.declined_here(step, query, key, value, seen))
    refusal = None if reason is None else Refusal('plan', reason)
    if named == 'rime' and refusal is not None:
        raise KernelRefused(generation.Choice.ATTENTION, named, refusal)
    generation.route(generation.Choice.ATTENTION, kernel='rime' if reason is None else 'blockwise',
                     preferred='rime', refusal=refusal)
    if reason is None:
        return launch(query, key, value, seen)
    with rime_common.meaning():
        return launch(query, key, value, seen)


def _dense(query, key, value, seen: KeySpans, *, scale: float) -> tuple[jax.Array, jax.Array]:
    """XLA's dense call of `_attend`'s attention: its fp32 output `[B, Q, H, D]` (its caller rounds it) and
    its softmax's natural log-sum-exp `[B, H, Q]`, minus infinity for a row reading no key, whose output is
    zeros (`masked_softmax`'s), its slope zero at either."""
    scores = float32_einsum('bqhd,bkhd->bhqk', query, key, precision=EXACT_FLOAT32,
                            preferred_element_type=jnp.promote_types(query.dtype, jnp.float32)) * scale
    allowed = dense(seen)[:, None]
    peak = jnp.max(jnp.where(allowed, scores, -jnp.inf), axis=-1, keepdims=True)
    peak = jax.lax.stop_gradient(jnp.where(jnp.isneginf(peak), 0.0, peak))
    mass = jnp.exp(jnp.where(allowed, scores - peak, -jnp.inf))
    total = jnp.sum(mass, axis=-1)
    held = total > 0
    whole = jnp.where(held, total, 1.0)
    out = jnp.einsum('bhqk,bkhd->bqhd', mass / whole[..., None], value, precision=EXACT_FLOAT32)
    return out, jnp.where(held, jnp.log(whole) + peak[..., 0], -jnp.inf)


def _corrected(q, k, v, beta, first, *, chunk: int, scale: float):
    """The corrected values `[B, P, H, D]` of tokens padded to whole chunks (`deltaformer`'s), a `chunk` a
    step (`_rows_step`). Its pullback walks the steps in reverse over the final corrected values, each step's
    forward run again against them: a step reads only the values corrected before it, which its span holds
    and no later step changes. Forward mode and higher orders differentiate the same block solve with
    its strict softmax formed over all keys at once. This keeps the attention launch and its residual
    walk out of the differentiated program."""
    steps = q.shape[1] // chunk

    def walked(q, k, v, beta, first, *, rows=_rows_step):
        def step(corrected, c):
            place = c * chunk
            block = rows(*_block(q, k, v, beta, first, place, chunk), corrected, place, scale=scale)
            return jax.lax.dynamic_update_slice_in_dim(corrected, block, place, axis=1), None

        return jax.lax.scan(step, jnp.zeros(v.shape, v.dtype), jnp.arange(steps))[0]

    def meaning(*operands):
        return walked(*operands, rows=_strict_step)

    def forward(q, k, v, beta, first):
        corrected = walked(q, k, v, beta, first)
        return corrected, corrected

    def pulled(corrected, primals, cotangent, live):
        q, k, v, beta, first = primals

        def back(carry, c):
            # The step's own rows' queries, values and gates take their gradients in their place, disjoint
            # from every other step's; the keys and the corrected history, which later steps read too, sum.
            d_corrected, d_q, d_k, d_v, d_beta = carry
            place = c * chunk

            q_c, keys, v_c, gates, starts = _block(q, k, v, beta, first, place, chunk)

            def local(queries, keys, values, gates, history):
                return _rows_step(queries, keys, values, gates, starts, history, place, scale=scale)

            _, pull = jax.vjp(local, q_c, keys, v_c, gates, corrected)
            d_q_c, d_keys, d_v_c, d_beta_c, d_read = pull(
                jax.lax.dynamic_slice_in_dim(d_corrected, place, chunk, axis=1))

            def placed(x, x_c):
                return jax.lax.dynamic_update_slice_in_dim(x, x_c, place, axis=1)

            return (d_corrected + d_read, placed(d_q, d_q_c), d_k + d_keys, placed(d_v, d_v_c),
                    placed(d_beta, d_beta_c)), None

        zeros = tuple(jnp.zeros_like(x) for x in (q, k, v, beta))
        (_, *grads), _ = jax.lax.scan(back, (cotangent, *zeros), jnp.arange(steps), reverse=True)
        whole = (*grads, None)
        return tuple(whole[index] for index in live)

    return bind(Statement("test_deltaformers_corrected_values_hold_every_order", meaning=meaning),
                Realization(walked, forward=forward, pulled=pulled))(q, k, v, beta, first)


def _block(q, k, v, beta, first, place, chunk):
    """A step reads all keys and only its own rows of every other operand."""
    def rows(x):
        return jax.lax.dynamic_slice_in_dim(x, place, chunk, axis=1)

    return rows(q), k, rows(v), rows(beta), rows(first)


def _strict_step(q_c, k, v_c, beta_c, first_c, corrected, place, *, scale: float):
    """One strict softmax for the step's rows. Its columns before the block weigh corrected history,
    its diagonal block gives the strictly lower part of the system."""
    chunk = q_c.shape[1]
    stops = jnp.broadcast_to(place + jnp.arange(chunk), first_c.shape)
    reached = KeySpans(first_c, stops, None, None, keys=k.shape[1])
    scores = float32_einsum('bqhd,bkhd->bhqk', q_c, k, precision=EXACT_FLOAT32,
                            preferred_element_type=jnp.promote_types(q_c.dtype, jnp.float32)) * scale
    weights = masked_softmax(scores, dense(reached)[:, None])
    history = jnp.where(jnp.arange(k.shape[1]) < place, weights, 0.0)
    read = jnp.einsum('bhqk,bkhd->bhqd', history, corrected, precision=EXACT_FLOAT32)
    own = jax.lax.dynamic_slice_in_dim(weights, place, chunk, axis=-1)
    gates = jnp.moveaxis(beta_c, 1, 2)[..., None]
    return _solve(gates * own, jnp.moveaxis(v_c, 1, 2) - gates * read)


def _rows_step(q_c, k, v_c, beta_c, first_c, corrected, place, *, scale: float):
    """The corrected values `[B, C, H, D]` of a step's rows from `place` (their queries, values, gates and
    documents' first tokens `q_c`, `v_c`, `beta_c`, `first_c`): their earlier tokens' one attention call over
    the values corrected before them (`corrected`, read only before `place`; its rows' log-sum-exp beside its
    output) joined with the step's own strictly causal scores into one softmax by their maxima, and the
    step's unit lower-triangular system solved."""
    chunk = q_c.shape[1]
    k_c = jax.lax.dynamic_slice_in_dim(k, place, chunk, axis=1)
    # The earlier tokens of each row's document: its first token's to the step's first.
    earlier = KeySpans(first_c, jnp.full_like(first_c, place), None, None, keys=k.shape[1])
    read, lse = _attend(q_c, k, corrected, earlier, scale=scale)
    own = jnp.einsum('bqhd,bkhd->bhqk', q_c, k_c) * scale
    places = place + jnp.arange(chunk)
    # A step's own pairs: each token's earlier ones of its document.
    allowed = ((places[None, :] < places[:, None])[None, None]
               & (places[None, None, None, :] >= first_c[:, None, :, None]))
    # One softmax over the earlier tokens and the step's own: each part's mass at their joint anchor, held
    # (the softmax's own is invariant to it): the earlier tokens' their log-sum-exp's (none where it is minus
    # infinity), a pair not allowed exponentiated at -inf (zero, its slope zero, whatever its score).
    mine = jnp.max(jnp.where(allowed, own, -jnp.inf), axis=-1)
    joint = jax.lax.stop_gradient(jnp.maximum(lse, mine))
    joint = jnp.where(jnp.isneginf(joint), 0.0, joint)
    before = jnp.exp(lse - joint)
    weights = jnp.exp(jnp.where(allowed, own - joint[..., None], -jnp.inf))
    normal = before + jnp.sum(weights, axis=-1)
    # Each row's weights over its denominator, the gate folded in; a row of no earlier token takes none.
    gates = jnp.where(normal > 0, jnp.moveaxis(beta_c, 1, 2) / jnp.where(normal > 0, normal, 1.0), 0.0)
    values = jnp.moveaxis(v_c, 1, 2) - (gates * before)[..., None] * jnp.moveaxis(read, 1, 2)
    return _solve(gates[..., None] * weights, values)


def _solve(lower, values):
    system = jnp.eye(lower.shape[-1], dtype=values.dtype) + lower
    return jnp.moveaxis(solve_triangular(system, values, lower=True, unit_diagonal=True), 1, 2)


def recurrent_deltaformer(query, key, value, beta=None, starts=None):
    """`deltaformer` a token at a time as fla's reference states it (`naive_deltaformer_attn`): each token's
    corrected value from the earlier ones', then the causal attention over them, in at least fp32 (float64
    where the operands are); operands and result as `deltaformer`'s."""
    dtype = jnp.result_type(query, key, value)
    work = at_least_fp32(dtype)
    batch, length, heads, width = query.shape
    q, k, v = (jnp.asarray(t, work) for t in (query, key, value))
    beta = jnp.ones((batch, length, heads), work) if beta is None else jnp.asarray(beta, work)
    scores = jnp.einsum('bthd,bshd->bhts', q, k) * width ** -0.5
    strict, causal = causal_masks(length, starts)
    weights = masked_softmax(scores, strict)

    def one_token(corrected, t):
        earlier = jnp.einsum('bhs,bshd->bhd', weights[:, :, t], corrected)
        token = v[:, t] - beta[:, t, :, None] * earlier
        return corrected.at[:, t].set(token), None

    corrected, _ = jax.lax.scan(one_token, jnp.zeros_like(v), jnp.arange(length))
    out = jnp.einsum('bhts,bshd->bthd', masked_softmax(scores, causal), corrected)
    return out.astype(dtype)
