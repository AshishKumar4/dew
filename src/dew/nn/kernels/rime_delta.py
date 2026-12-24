"""The chunked delta rule on Rime's launches: the WY form, the state walk and the output forward
(`rime.recurrence_chunk_{wu,h,o}`), the carry back, the per-chunk gradients and the WY form's transpose
backward (`rime.recurrence_chunk_bwd_{dq_dh,wy_key}`, `rime.recurrence_chunk_wu_bwd`), over the layer's `[B,
T, H, D]` operands, grouped queries read in place, a packed row's documents each a chunk table's chunks of
their own (`chunk_table`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from dew._rime import composites as _rime_composites
from dew._rime.composites import chunked
from dew.nn import derivative_kinds, derivatives
from dew.nn.residuals import Residual, recomputed_memory

RCP_LN2 = 1.4426950408889634
"""1 / ln 2: Rime's launches take each chunk's decay cumulated in base 2 and exponentiate with `ex2`."""


def chunk_table(starts, segments: int | None):
    """A packed row's chunk table, `int32 [B, NC, 3]` (`composites.chunked`): each chunk's first token, its
    tokens and whether it starts a document, a document's chunks `CHUNK` tokens from its first, its last a
    tail, at most `ceil(T / C) + segments` a row of `segments` documents (its tokens where not stated), the
    rest of no tokens at the row's first. `starts` `[B, T]` marks each document's first token; a row's first
    token not marked continues the state the row enters with."""
    length = starts.shape[1]
    count = -(-length // chunked.CHUNK) + (length if segments is None else segments)
    tokens = jnp.arange(length, dtype=jnp.int32)
    marked = jnp.asarray(starts, bool)
    opened = jax.lax.cummax(jnp.where(marked | (tokens == 0), tokens, 0), axis=1)
    begins = (tokens - opened) % chunked.CHUNK == 0

    def row(begins_row, marked_row):
        (first,) = jnp.nonzero(begins_row, size=count, fill_value=length)
        after = jnp.append(first[1:], length)
        taken = jnp.minimum(after, length) - first
        real = first < length
        start = jnp.where(real, first, 0)
        return jnp.stack([start, jnp.where(real, taken, 0), (real & marked_row[start]).astype(jnp.int32)],
                         axis=-1)

    return jax.vmap(row)(begins, marked).astype(jnp.int32)


def _segment_begins(table, length: int):
    """Whether each token begins one of its row's chunks, `[B, T]`, from a chunk table."""
    batch = table.shape[0]
    first = jnp.where(table[..., 1] > 0, table[..., 0], length)
    return jnp.zeros((batch, length + 1), bool).at[jnp.arange(batch)[:, None], first].set(True)[:, :length]


def _cumulated(g, begins):
    """`g` `[B, T, Hv(, Dk)]`, a natural log decay a token, cumulated in base 2 within each chunk (`begins`
    its first tokens'), in fp32."""
    def joined(a, b):
        (sum_a, open_a), (sum_b, open_b) = a, b
        return jnp.where(open_b, sum_b, sum_a + sum_b), open_a | open_b

    flags = begins.reshape(*begins.shape, *([1] * (g.ndim - 2)))
    total, _ = jax.lax.associative_scan(joined, (g.astype(jnp.float32) * RCP_LN2,
                                                 jnp.broadcast_to(flags, g.shape)), axis=1)
    return total


def _uncumulated(dg, begins):
    """`_cumulated`'s transpose: each token's natural log decay's gradient from the cumulative exponents',
    the later tokens' of its chunk summed and scaled into base 2 as the forward's were (`begins` their first
    tokens')."""
    ends = jnp.concatenate([begins[:, 1:], jnp.ones_like(begins[:, :1])], axis=1)
    flipped = _cumulated(jnp.flip(dg, axis=1), jnp.flip(ends, axis=1))
    return jnp.flip(flipped, axis=1)


def _by_key_heads(x, key_heads: int):
    """A value head's gradient `[B, T, Hv, D]` summed over the value heads each key head serves."""
    batch, length, heads, width = x.shape
    return jnp.sum(x.reshape(batch, length, key_heads, heads // key_heads, width), axis=3)


def _walk(k, v, beta, exps, h0, reads, chunks, decay: str):
    """The WY form and the state walk: `(W, inverse, H_c, V_new, final)`."""
    w, u, inverse = _rime_composites.recurrence_chunk_wu(k, v, beta, exps, reads=reads, chunks=chunks,
                                                         decay=decay)
    states, corrected, final = _rime_composites.recurrence_chunk_h(k, w, u, exps, h0, chunks=chunks,
                                                               decay=decay, has_state_out=True)
    return w, inverse, states, corrected, final


def _forward(query, key, value, g, beta, state, reads, chunks, scale: float, decay: str, keep: bool):
    begins = _segment_begins(chunked.dense_table(*value.shape[:2]) if chunks is None else chunks,
                             value.shape[1])
    exps = None if g is None else _cumulated(g, begins)
    # The queries as the launches read them, scaled and rounded once to their dtype.
    scaled = (query.astype(jnp.float32) * scale).astype(query.dtype)
    w, inverse, states, corrected, final = _walk(key, value, beta, exps, state, reads, chunks, decay)
    out = _rime_composites.recurrence_chunk_o(scaled, key, corrected, states, exps, chunks=chunks,
                                              decay=decay)
    memory = checkpoint_name((w, inverse, states, corrected), Residual.DELTA_MEMORY) if keep else None
    return (out, final), (scaled, key, value, beta, exps, begins, state, reads, chunks, memory)


def _backward(scale: float, decay: str, keep: bool, residual, cotangent):
    scaled, key, value, gates, exps, begins, state, reads, chunks, memory = residual
    dout, dfinal = cotangent
    if memory is None:
        # Rebuilt once the cotangents arrive, so no layer's memory waits at the forward's peak (row 15043).
        (key, value, gates, exps, state, reads), dout = jax.lax.optimization_barrier(
            ((key, value, gates, exps, state, reads), dout))
        memory = _walk(key, value, gates, exps, state, reads, chunks, decay)[:4]
    w, inverse, states, corrected = memory
    dout = dout.astype(value.dtype)
    exits, dh0, dcorrected = _rime_composites.recurrence_chunk_bwd_dq_dh(
        scaled, key, dout, w, exps, dfinal.astype(jnp.float32), chunks=chunks, decay=decay)
    dq, dk, dw, *dg_scores = _rime_composites.recurrence_chunk_bwd_wy_key(
        scaled, key, corrected, dout, states, exits, dcorrected, exps, chunks=chunks, decay=decay)
    # With reads of the correction's own, the WY backward's keys' gradient through its Gram's columns and the
    # reads' through `W` and its rows (`recurrence_chunk_wu_bwd`).
    dk_wy, dv, dbeta, *rest = _rime_composites.recurrence_chunk_wu_bwd(
        key, value, gates, inverse, dw, dcorrected, exps, reads=reads, chunks=chunks, decay=decay)
    dg_weights, dreads = (rest[0] if exps is not None else None), (rest[-1] if reads is not None else None)
    key_heads = key.shape[2]
    dq = _by_key_heads(dq.astype(jnp.float32) * scale, key_heads).astype(scaled.dtype)
    dk = _by_key_heads(dk.astype(jnp.float32) + dk_wy.astype(jnp.float32), key_heads).astype(key.dtype)
    dg = None if exps is None else _uncumulated(dg_scores[0] + dg_weights, begins)
    if dreads is not None:
        dreads = _by_key_heads(dreads.astype(jnp.float32), reads.shape[2]).astype(reads.dtype)
    return dq, dk, dv, dg, dbeta, None if state is None else dh0, dreads, None


def _primal(query, key, value, g, beta, state, reads, chunks, scale: float, decay: str, keep: bool):
    return _forward(query, key, value, g, beta, state, reads, chunks, scale, decay, keep)[0]


rule = derivatives.bind(
    derivatives.Statement("test_the_rime_delta_rule_holds_its_orders",
                          law=derivatives.Reverse(_forward, _backward), nondiff_argnums=(8, 9, 10)),
    derivatives.Realization(_primal, kind=derivative_kinds.KernelGlue()))
"""The chunked delta rule on Rime's launches, `(out, final)`: queries and keys `[B, T, Hk, Dk]` (normalized as
the layer wants them), values `[B, T, Hv, Dv]` (value head `i` reading key head `i // (Hv / Hk)`), the natural
log decay a token `g` (`[B, T, Hv]` a head's, `[B, T, Hv, Dk]` a key dimension's, None without one), the write
gates `[B, T, Hv]` fp32, each row's entering state `[B, Hv, Dk, Dv]` fp32 or None, the correction's reads of
its own `[B, T, Hk, Dk]` in the keys' dtype (an erase along a read, `S' = (I - beta k r^T) D S + beta k v^T`)
or None (the keys'), and a packed row's chunk table (`chunk_table`) or None; `scale` the queries', `decay`
Rime's name of the decay's kind, `keep` whether the backward reads the forward's memory or rebuilds it
(`recomputed_memory`). The output in the values' dtype, the final state fp32."""


def local_rule(query, key, value, g, beta, state, starts=None, reads=None, *, segments: int | None,
               scale: float):
    """`rule` on one shard's operands as the delta rule's routes take them (`recurrence_chunk.rime_rule`): the
    queries, keys and values in their common dtype, the decay None where the rule has none, packed documents'
    first tokens `starts` `[B, T]` at most `segments` a row, each a sequence of its own, the row's first
    taking `state` unless it begins a document of its own, and the correction's reads of its own where it
    erases along them, read in the keys' dtype as the WY launch reads its keys."""
    decay = "none" if g is None else "per_key_dim" if g.ndim == 4 else "per_head"
    chunks = None if starts is None else chunk_table(starts, segments)
    wide = (None if x is None else x.astype(jnp.float32) for x in (g, beta, state))
    reads = None if reads is None else reads.astype(key.dtype)
    return rule(query, key, value, *wide, reads, chunks, scale, decay, not recomputed_memory())
