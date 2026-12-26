"""The chunked delta rule on Rime's launches: the WY form, the state walk and the output forward
(`rime.recurrence_chunk_{wu,h,o}`), the carry back, the per-chunk gradients and the WY form's transpose
backward (`rime.recurrence_chunk_bwd_{dq_dh,wy_key}`, `rime.recurrence_chunk_wu_bwd`), over the layer's `[B,
T, H, D]` operands, grouped queries read in place, a packed row's chunks its tokens in turn, each marking the
documents starting at its rows (`chunk_table`), a forked call's each entering a slot of its table of memories
(`document_tables`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from dew._rime import composites as _rime_composites
from dew._rime.composites import chunked
from dew.nn import derivative_kinds, derivatives
from dew.nn.documents import within_documents
from dew.nn.kernels.chunked_launch import AlignedDocuments, Forked
from dew.nn.residuals import Residual, recomputed_memory

RCP_LN2 = 1.4426950408889634
"""1 / ln 2: Rime's launches take each chunk's decay cumulated in base 2 and exponentiate with `ex2`."""


def chunk_table(starts):
    """A packed row's chunk table, `int32 [B, ceil(T / C), 4]` (`composites.chunked`): its tokens in turn in
    chunks of `CHUNK`, the last a tail, each marking the documents starting at its rows, a 64-bit mask over
    its last two words (bit `r` row `r`), so a row takes its tokens' chunks however many documents it holds.
    `starts` `[B, T]` marks each document's first token; a row's first token not marked continues the state
    the row enters with."""
    batch, length = starts.shape
    count = -(-length // chunked.CHUNK)
    marked = jnp.pad(jnp.asarray(starts, jnp.int32), ((0, 0), (0, count * chunked.CHUNK - length)))
    rows = jax.lax.broadcasted_iota(jnp.int32, (chunked.CHUNK,), 0)
    # Each row's bit of its chunk's mask, its word's: distinct bits, so their sum is their union.
    bits = jnp.left_shift(marked.reshape(batch, count, chunked.CHUNK), rows % 32)
    low = jnp.sum(jnp.where(rows < 32, bits, 0), axis=-1, dtype=jnp.int32)
    high = jnp.sum(jnp.where(rows < 32, 0, bits), axis=-1, dtype=jnp.int32)
    return chunked.dense_table(batch, length).at[..., 2].set(low).at[..., 3].set(high)


def document_tables(forked: Forked, length: int, *, entered: bool = False):
    """A forked call's chunk table `int32 [B, NC, 4]` (each chunk's mask its first row's alone) and forks
    table `int32 [B, NC, 2]` (`composites.chunked`), of its documents laid from chunks' edges
    (`AlignedDocuments`, `forked`'s firsts and slots, `recurrence_chunk.Chunk.loads`): each document's chunks
    `CHUNK` tokens from its first, its last a tail, at most `ceil(T / C) + D` a row, the rest of no tokens at
    the row's first; a document's first chunk starts it and enters its table slot (`loads`'), its last leaves
    its final in its held slot (`stores`'), -1 and zero at every other chunk. Where its documents add entry
    writes (`entered`), the forks table `[B, NC, 3]`: each document's first chunk the document, -1 at every
    other."""
    aligned = AlignedDocuments.of(forked, length, chunked.CHUNK)
    firsts = jnp.asarray(forked.firsts, jnp.int32)
    ends = jnp.minimum(jnp.concatenate([firsts[:, 1:], jnp.full_like(firsts[:, :1], length)], axis=1), length)
    # Each chunk's first token's place within its document, and the chunk's tokens: its document's from there.
    within = aligned.within[:, ::chunked.CHUNK]
    start = jnp.where(aligned.alive, jnp.take_along_axis(firsts, aligned.document, axis=1) + within, 0)
    taken = jnp.where(aligned.alive, jnp.minimum(jnp.take_along_axis(ends, aligned.document, axis=1) - start,
                                                 chunked.CHUNK), 0)
    opens = aligned.alive & (within == 0)
    table = jnp.stack([start, taken, opens.astype(jnp.int32), jnp.zeros_like(start)], axis=-1)
    words = [aligned.loads, aligned.stores, *((jnp.where(opens, aligned.document, -1),) if entered else ())]
    return table, jnp.stack(words, axis=-1)


def _segment_begins(table, length: int):
    """Whether each token begins one of its row's chunks or a document within one, `[B, T]`, from a chunk
    table (its mask's rows): the spans its decays cumulate within (`_cumulated`). A chunk's products read one
    document's exponents' differences alone, and its first document's from the chunk's first token, so each
    document's decays cumulate from its own first token, as it alone would, its gradient none of another's
    (whose sums cancel only in exact arithmetic)."""
    batch = table.shape[0]
    rows = jax.lax.broadcasted_iota(jnp.int32, (chunked.CHUNK,), 0)
    word = jnp.where(rows < 32, table[..., 2:3], table[..., 3:4])
    begun = ((jnp.right_shift(word, rows % 32) & 1) != 0) | (rows == 0)
    token = jnp.where(begun & (rows < table[..., 1:2]), table[..., 0:1] + rows, length).reshape(batch, -1)
    return jnp.zeros((batch, length + 1), bool).at[jnp.arange(batch)[:, None], token].set(True)[:, :length]


def _cumulated(g, begins):
    """`g` `[B, T, Hv(, Dk)]`, a natural log decay a token, cumulated in base 2 within each chunk (`begins`
    its first tokens', `within_documents`), in fp32."""
    return within_documents(g.astype(jnp.float32) * RCP_LN2, begins)


def _uncumulated(dg, begins):
    """`_cumulated`'s transpose: each token's natural log decay's gradient from the cumulative exponents',
    the later tokens' of its chunk summed and scaled into base 2 as the forward's were (`begins` their first
    tokens')."""
    ends = jnp.concatenate([begins[:, 1:], jnp.ones_like(begins[:, :1])], axis=1)
    return jnp.flip(_cumulated(jnp.flip(dg, axis=1), jnp.flip(ends, axis=1)), axis=1)


def _by_key_heads(x, key_heads: int):
    """A value head's gradient `[B, T, Hv, D]` summed over the value heads each key head serves."""
    batch, length, heads, width = x.shape
    return jnp.sum(x.reshape(batch, length, key_heads, heads // key_heads, width), axis=3)


def _written(v, beta):
    """The linear rule's update of each token, its values written at their gate `beta` (none, as they come),
    in their dtype as the states' launch reads them."""
    return v if beta is None else (v.astype(jnp.float32) * beta[..., None]).astype(v.dtype)


def _walk(k, v, beta, exps, h0, reads, chunks, forks, entries, held: int, decay: str, delta: bool,
          leaves: bool = False):
    """The WY form and the state walk: `(W, inverse, H_c, V_new, final)`, a forked call's documents each from
    its slot of `h0`'s given memories and the `held` its documents leave, plus its entry write where `entries`
    gives them, `final` those left `[B, held, Hv, Dk, Dv]` where it `leaves` them; the linear rule's (`delta`
    false) its gated values in `V_new`'s place, no WY form."""
    if not delta:
        # The states' launch scales its decayed keys by the gate in fp32, its values as they come (one
        # rounding fewer); the output launch and the gradients read the values written at their gate.
        states, final, *left = _rime_composites.recurrence_chunk_h(
            k, None, v, exps, h0, chunks=chunks, forks=forks, entries=entries, beta=beta, held=held,
            decay=decay, has_state_out=True)
        return None, None, states, _written(v, beta), left[0] if leaves else final
    w, u, inverse = _rime_composites.recurrence_chunk_wu(k, v, beta, exps, reads=reads, chunks=chunks,
                                                         decay=decay)
    states, corrected, final, *left = _rime_composites.recurrence_chunk_h(
        k, w, u, exps, h0, chunks=chunks, forks=forks, entries=entries, held=held, decay=decay,
        has_state_out=True)
    return w, inverse, states, corrected, left[0] if leaves else final


def _forward(query, key, value, g, beta, state, reads, chunks, forks, entries, scale: float, decay: str,
             keep: bool, held: int, delta: bool, readout: tuple[str, int], leaves: bool = False):
    begins = _segment_begins(chunked.dense_table(*value.shape[:2]) if chunks is None else chunks,
                             value.shape[1])
    exps = None if g is None else _cumulated(g, begins)
    # The queries as the launches read them, scaled and rounded once to their dtype.
    scaled = (query.astype(jnp.float32) * scale).astype(query.dtype)
    w, inverse, states, corrected, final = _walk(key, value, beta, exps, state, reads, chunks, forks, entries,
                                                 held, decay, delta, leaves)
    out = _rime_composites.recurrence_chunk_o(scaled, key, corrected, states, exps, chunks=chunks,
                                              decay=decay, readout=readout[0], ranks=readout[1])
    memory = checkpoint_name((w, inverse, states, corrected), Residual.DELTA_MEMORY) if keep else None
    residual = (scaled, key, value, beta, exps, begins, state, reads, chunks, forks, entries, memory)
    return (out, final), residual


def _backward(scale: float, decay: str, keep: bool, held: int, delta: bool, readout: tuple[str, int],
              residual, cotangent):
    scaled, key, value, gates, exps, begins, state, reads, chunks, forks, entries, memory = residual
    dout, dfinal = cotangent
    if memory is None:
        # Rebuilt once the cotangents arrive, so no layer's memory waits at the forward's peak (row 15043).
        (key, value, gates, exps, state, reads, entries), dout = jax.lax.optimization_barrier(
            ((key, value, gates, exps, state, reads, entries), dout))
        memory = _walk(key, value, gates, exps, state, reads, chunks, forks, entries, held, decay, delta)[:4]
    w, inverse, states, corrected = memory
    dout = dout.astype(value.dtype)
    # A forked call's given memories' gradients in the entering state's place (`composites.chunked`), its
    # documents' entry writes' last where it adds them.
    exits, dh0, dcorrected, *rest = _rime_composites.recurrence_chunk_bwd_dq_dh(
        scaled, key, dout, w, exps, dfinal.astype(jnp.float32), chunks=chunks, forks=forks,
        given=0 if forks is None else state.shape[1], held=held,
        entries=0 if entries is None else entries.shape[1], decay=decay, delta_rule=delta,
        readout=readout[0], ranks=readout[1])
    # The given states' and entry writes' gradients in their own dtypes, the walk's carried at the widest
    # its steps read (`composites.chunked._carried`: a float64 reference's tokens over fp32 states).
    dentries = None if entries is None else rest[-1].astype(entries.dtype)
    dq, dk, *dw_dg = _rime_composites.recurrence_chunk_bwd_wy_key(
        scaled, key, corrected, dout, states, exits, dcorrected if delta else None, exps, chunks=chunks,
        decay=decay, delta_rule=delta, readout=readout[0], ranks=readout[1])
    dk, dreads = dk.astype(jnp.float32), None
    if delta:
        # With reads of the correction's own, the WY backward's keys' gradient through its Gram's columns and
        # the reads' through `W` and its rows (`recurrence_chunk_wu_bwd`).
        dw, *dg_scores = dw_dg
        dk_wy, dv, dbeta, *rest = _rime_composites.recurrence_chunk_wu_bwd(
            key, value, gates, inverse, dw, dcorrected, exps, reads=reads, chunks=chunks, decay=decay)
        dk = dk + dk_wy.astype(jnp.float32)
        dexps = None if exps is None else dg_scores[0] + rest[0]
        if reads is not None:
            dreads = _by_key_heads(rest[-1].astype(jnp.float32), reads.shape[2]).astype(reads.dtype)
    else:
        # The linear rule's values written at their gate: `dV = dU beta`, `dbeta = <dU, V>` a token and head.
        wide = dcorrected.astype(jnp.float32)
        dv = (wide if gates is None else wide * gates[..., None]).astype(value.dtype)
        dbeta = None if gates is None else jnp.sum(wide * value.astype(jnp.float32), axis=-1)
        dexps = None if exps is None else dw_dg[0]
    key_heads = key.shape[2]
    dq = _by_key_heads(dq.astype(jnp.float32) * scale, key_heads).astype(scaled.dtype)
    dk = _by_key_heads(dk, key_heads).astype(key.dtype)
    dg = None if dexps is None else _uncumulated(dexps, begins)
    dstate = None if state is None else dh0.astype(state.dtype)
    return dq, dk, dv, dg, dbeta, dstate, dreads, None, None, dentries


def _primal(query, key, value, g, beta, state, reads, chunks, forks, entries, scale: float, decay: str,
            keep: bool, held: int, delta: bool, readout: tuple[str, int]):
    return _forward(query, key, value, g, beta, state, reads, chunks, forks, entries, scale, decay, keep,
                    held, delta, readout)[0]


rule = derivatives.bind(
    derivatives.Statement("test_the_rime_delta_rule_holds_its_orders",
                          law=derivatives.Reverse(_forward, _backward),
                          nondiff_argnums=(10, 11, 12, 13, 14, 15)),
    derivatives.Realization(_primal, kind=derivative_kinds.KernelGlue()))
"""The chunked delta rule on Rime's launches, `(out, final)`, or the linear rule's (`delta` false, `S' = D S +
beta k v^T`: no WY form, its values written at their gate as the states' launch takes them): queries and keys
`[B, T, Hk, Dk]` (normalized as the layer wants them), values `[B, T, Hv, Dv]` (value head `i` reading key
head `i // (Hv / Hk)`), the natural log decay a token `g` (`[B, T, Hv]` a head's, `[B, T, Hv, Dk]` a key
dimension's, None without one), the write gates `[B, T, Hv]` fp32 (the linear rule's None, its values as they
come), each row's entering state `[B, Hv, Dk, Dv]` fp32 or None, the correction's reads of its own `[B, T, Hk,
Dk]` in the keys' dtype (an erase along a read, `S' = (I - beta k r^T) D S + beta k v^T`) or None (the keys'),
a packed row's chunk table (`chunk_table`; a forked call's, `document_tables`) or None, a forked call's forks
table (`document_tables`) or None, and its documents' entry writes `[B, D, Hv, Dk, Dv]` fp32, each added to
the memory it enters, or None;
`scale` the queries', `decay` Rime's name of the decay's kind, `keep` whether the backward reads the forward's
memory or rebuilds it (`recomputed_memory`), `held` the slots a forked call's documents leave their finals in,
`delta` the rule, `readout` the state each query reads (`local_rule`'s). A forked call's `state` is its given
memories `[B, S', Hv, Dk, Dv]` fp32, each document entering its slot of them or of the held. The output in the
values' dtype, the final state fp32 (a forked call's row's last document's)."""


def local_rule(query, key, value, g, beta, state, starts=None, reads=None, firsts=None, loads=None,
               stores=None, entries=None, *, scale: float, held: int = 0, delta: bool = True,
               readout: tuple[str, int] = ("after", 1), leaves: bool = False, lane: int = 0):
    """`rule` on one shard's operands as the delta rule's routes take them (`recurrence_chunk.rime_rule`): the
    queries, keys and values in their common dtype, the decay None where the rule has none, packed documents'
    first tokens `starts` `[B, T]`, each a sequence of its own on its row's own chunks (`chunk_table`), the
    row's first taking `state` unless it begins a document of its own, and the correction's reads of its own
    where it erases along them, read in the keys' dtype as the WY launch reads its keys. A forked call's
    documents (`firsts`, `loads`, `stores` `[B, D]`, `held`, `recurrence_chunk.Chunk.loads`; its `starts`
    None) each enter their slot of `state`'s given memories `[B, S', Hv, Dk, Dv]` or of those they leave, laid
    on chunks from their firsts (`document_tables`), adding its entry write where `entries` `[B, D, Hv, Dk,
    Dv]` gives them, their firsts multiples of `lane` where given; one that `leaves` returns the memories they
    leave `[B, held, Hv, Dk, Dv]` as its final, on the launches alone, with no gradient's rule (a server's
    call). The linear rule's where not `delta`, its write gate `beta` or None. Each query reads the
    state `readout` names, `(form, ranks)` (`composites.chunked.READOUTS`: after its token's update, before
    it, or apart from each group of `ranks` tokens' writes)."""
    decay = "none" if g is None else "per_key_dim" if g.ndim == 4 else "per_head"
    if loads is None:
        chunks, forks = (None if starts is None else chunk_table(starts)), None
    else:
        assert firsts is not None and stores is not None, "a forked call gives its documents' slots"
        chunks, forks = document_tables(Forked(firsts, loads, stores, None, held, lane=lane), value.shape[1],
                                        entered=entries is not None)
    g, beta, state = (None if x is None else x.astype(jnp.float32) for x in (g, beta, state))
    reads = None if reads is None else reads.astype(key.dtype)
    entries = None if entries is None else entries.astype(jnp.float32)
    if leaves:
        return _forward(query, key, value, g, beta, state, reads, chunks, forks, entries, scale, decay,
                        keep=False, held=held, delta=delta, readout=readout, leaves=leaves)[0]
    keep = not recomputed_memory()
    return rule(query, key, value, g, beta, state, reads, chunks, forks, entries, scale, decay, keep, held,
                delta, readout)
