"""The chunked delta rule on Rime's launches: the WY form, the state walk and the output forward
(`rime.recurrence_chunk_{wu,h,o}`), the carry back, the per-chunk gradients and the WY form's transpose
backward (`rime.recurrence_chunk_bwd_{dq_dh,wy_key}`, `rime.recurrence_chunk_wu_bwd`), over the layer's `[B,
T, H, D]` operands, grouped queries read in place, a packed row's chunks its tokens in turn, each marking the
documents starting at its rows (`chunked.dense_table`), a forked call's each entering a slot of its memories
(`document_tables`)."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax.ad_checkpoint import checkpoint_name

from dew._rime import composites as _rime_composites
from dew._rime.composites import chunked
from dew.nn import derivative_kinds, derivatives
from dew.nn.kernels import recurrence, recurrence_algebra
from dew.nn.kernels.chunked_launch import AlignedDocuments, Forked, zero_padded
from dew.nn.residuals import Residual, recomputed_memory
from dew.nn.sharding import varying_like

RCP_LN2 = 1.4426950408889634
"""1 / ln 2: Rime's launches take each chunk's decay cumulated in base 2 and exponentiate with `ex2`."""


def document_tables(forked: Forked, length: int, *, entered: bool = False, turns=None):
    """A forked call's chunk table `int32 [B, NC, 4]` (each chunk's mask its first row's alone) and forks
    table `int32 [B, NC, 2]` (`composites.chunked`), of its documents laid from chunks' edges
    (`AlignedDocuments`, `forked`'s firsts and slots, `recurrence_chunk.Chunk.loads`): each document's chunks
    `CHUNK` tokens from its first, its last a tail, at most `ceil(T / C) + D` a row, the rest of no tokens at
    the row's first; a document's first chunk starts it and enters its table slot (`loads`'), its last leaves
    its final in its held slot (`stores`'), -1 and zero at every other chunk. Where its documents add entry
    writes (`entered`), the forks table `[B, NC, 3]`: each document's first chunk the document, -1 at every
    other. The optional slot rotation holds each document's cosine and sine on its chunks."""
    aligned = AlignedDocuments.of(forked, length, chunked.CHUNK)
    opens = aligned.loads >= 0
    table = chunked.aligned_table(aligned.start, aligned.taken, opens)
    words = [aligned.loads, aligned.stores, *((jnp.where(opens, aligned.document, -1),) if entered else ())]
    if turns is not None:
        # The state and adjoint read the same change of basis at each document load.
        turns = jnp.take_along_axis(turns, aligned.document[..., None, None, None], axis=1)
    return table, jnp.stack(words, axis=-1), turns


def _segment_begins(table, forks, batch: int, length: int):
    """Document starts on dense rows and occupied chunk starts on forked rows, `[B, T]`.
    These mark the spans the decay accumulates within (`_cumulated`). A chunk's products read one
    document's exponents' differences alone, and its first document's from the chunk's first token, so each
    document's decays cumulate from its own first token, as it alone would, its gradient none of another's
    (whose sums cancel only in exact arithmetic)."""
    if table is None:
        return None
    if forks is None:
        # Physical tiles already scan independently. Only document starts
        # clear a live incoming state, even when they fall on tile edges.
        return chunked.document_starts(table).reshape(batch, table.shape[1] * chunked.CHUNK)[:, :length] != 0
    # Each forked document starts on a chunk edge. Only occupied chunks name edges.
    token = jnp.where(table[..., 1] > 0, table[..., 0], length)
    return jnp.zeros((batch, length), bool).at[jnp.arange(batch)[:, None], token].set(True, mode="drop")


def _cumulated(g, begins, *, reverse: bool, aligned: bool, addend=None, reset=None):
    """Natural-log decays to base-two prefixes, or their transpose, one channel and chunk per scan.

    A packed row resets the affine multiplier at each document edge. A forked document lays
    its chunks from its own start, so a chunk can straddle two physical tiles. Only the part
    before the first reset needs the preceding tile's subtotal. No chunk reaches a third tile.
    """
    batch, length, *columns = g.shape
    width = chunked.CHUNK
    count = -(-length // width)
    padding = count * width - length

    def tiled(x):
        x = jnp.pad(x, [(0, 0), (0, padding), *[(0, 0)] * len(columns)])
        # Keep adjacent key channels together through both scans. Each
        # physical chunk is a row, even across a forked document's tail.
        return x.reshape(batch * count, width, math.prod(columns))

    def tokens(x):
        return x.reshape(batch, count, width, *columns)

    values = tiled(g.astype(jnp.float32))
    mask = None if reset is None else jnp.pad(reset, ((0, 0), (0, padding))).reshape(batch * count, width)
    scan = functools.partial(_rime_composites.chunked_prefix_scan, threads_per_block=32, reverse=reverse,
                             input_scale=RCP_LN2, addend=None if addend is None else tiled(addend),
                             zero_mask=None if mask is None else mask.astype(jnp.float32))
    if begins is None:
        sums = tokens(scan(values))
    else:
        boundary = (jnp.concatenate((begins[:, 1:], jnp.ones_like(begins[:, :1])), axis=1)
                    if reverse else begins)
        stay = jnp.broadcast_to((~boundary).reshape(batch, length, *([1] * len(columns))), g.shape)
        open_prefix, partial = scan(tiled(stay.astype(jnp.float32)), values, op="affine")
        sums = tokens(partial)
        if not aligned and count > 1:
            edge = sums[:, 1:, 0] if reverse else sums[:, :-1, -1]
            near = (0, 1) if reverse else (1, 0)
            carry = jnp.pad(edge, [(0, 0), near, *[(0, 0)] * len(columns)])
            sums = jnp.where(tokens(open_prefix) != 0, sums + carry[:, :, None], sums)
    return sums.reshape(batch, count * width, *columns)[:, :length]


def _by_key_heads(x, key_heads: int):
    """A value head's gradient `[B, T, Hv, D]` summed over the value heads each key head serves."""
    batch, length, heads, width = x.shape
    return jnp.sum(x.reshape(batch, length, key_heads, heads // key_heads, width), axis=3)


def _written(v, beta):
    """The linear rule's update of each token, its values written at their gate `beta` (none, as they come),
    in their dtype as the states' launch reads them."""
    return v if beta is None else (v.astype(jnp.float32) * beta[..., None]).astype(v.dtype)


def _walk(k, v, beta, exps, h0, reads, chunks, forks, turns, entries, held: int, decay: str, delta: bool,
          leaves: bool = False, independent: bool = False):
    """The WY form and the state walk: `(W, inverse, H_c, V_new, final)`, a forked call's documents each from
    its slot of `h0`'s given memories and the `held` its documents leave, plus its entry write where `entries`
    gives them, `final` those left `[B, held, Hv, Dk, Dv]` where it `leaves` them; the linear rule's (`delta`
    false) its gated values in `V_new`'s place, no WY form."""
    if not delta:
        # The states' launch scales its decayed keys by the gate in fp32, its values as they come (one
        # rounding fewer); the output launch and the gradients read the values written at their gate.
        states, final, *_ = _rime_composites.recurrence_chunk_h(
            k, None, v, exps, h0, chunks=chunks, forks=forks, turns=turns, entries=entries,
            beta=beta, held=held, decay=decay, has_state_out=not leaves, independent=independent)
        return None, None, states, _written(v, beta), final
    w, u, inverse = _rime_composites.recurrence_chunk_wu(k, v, beta, exps, reads=reads, chunks=chunks,
                                                         decay=decay)
    states, corrected, final, *_ = _rime_composites.recurrence_chunk_h(
        k, w, u, exps, h0, chunks=chunks, forks=forks, turns=turns, entries=entries, held=held,
        decay=decay, has_state_out=not leaves, independent=independent)
    return w, inverse, states, corrected, final


def _forward(query, key, value, g, beta, state, reads, chunks, forks, turns, entries, own, scale: float,
             decay: str, keep: bool, held: int, delta: bool, readout: tuple[str, int], wide: bool,
             leaves: bool = False, independent: bool = False):
    begins = None if g is None else _segment_begins(chunks, forks, *value.shape[:2])
    # At a real reset the gate multiplies identically zero memory and has
    # no derivative. Forked starts enter a memory slot, so keep their gate.
    reset = begins if forks is None else None
    if g is not None and state is None and forks is None:
        first = jax.lax.broadcasted_iota(jnp.int32, g.shape[:2], 1) == 0
        reset = first if reset is None else reset | first
    exps = None if g is None else _cumulated(g, begins, reverse=False, aligned=forks is None, reset=reset)
    # The queries as the launches read them, scaled and rounded once to their dtype.
    scaled = (query.astype(jnp.float32) * scale).astype(query.dtype)
    w, inverse, states, corrected, final = _walk(key, value, beta, exps, state, reads, chunks, forks, turns,
                                                 entries, held, decay, delta, leaves, independent)
    out = _rime_composites.recurrence_chunk_o(scaled, key, corrected, states, exps, chunks=chunks, own=own,
                                              decay=decay, readout=readout[0], ranks=readout[1], wide=wide)
    memory = checkpoint_name((w, inverse, states, corrected), Residual.DELTA_MEMORY) if keep else None
    residual = (query, key, value, beta, exps, begins, reset, state, reads, chunks, forks, turns, entries,
                own, memory)
    return (out, final), residual


def _initial_decays(dg, state, dh0, begins, scaled, dout, readout):
    """The first decay in a row scales just the state entering it."""
    batch, length = dg.shape[:2]
    rows = jnp.arange(batch, dtype=jnp.int32)
    if readout[0] == "before":
        # The first query reads the incoming state before its decay.
        q = chunked._grouped(scaled[:, :1], state.shape[1])[:, 0]
        dh0 = dh0 - q.astype(dh0.dtype)[..., None] * dout[:, 0, :, None, :]
    live = jnp.ones_like(rows, dtype=jnp.bool_)
    takes = live if begins is None else ~begins[:, 0]
    flat = dg.reshape(batch * length, *dg.shape[2:])
    initial = recurrence_algebra.first_decays(flat, state, dh0, rows * length, rows, takes, live)
    return initial.reshape(dg.shape)


def _backward(scale: float, decay: str, keep: bool, held: int, delta: bool, readout: tuple[str, int],
              wide: bool, residual, cotangent):
    (query, key, value, gates, exps, begins, reset, state, reads, chunks, forks, turns, entries,
     own, memory) = residual
    scaled = (query.astype(jnp.float32) * scale).astype(query.dtype)
    # The state adjoint folds the scale into the per-head gate. Rounding
    # this product twice in bf16 dominates the gradient of a supplied memory.
    gated_query = decay == "per_head" and query.dtype == jnp.bfloat16
    dout, dfinal = cotangent
    if memory is None:
        # Rebuilt once the cotangents arrive, so no layer's memory waits at the forward's peak (row 15043).
        (key, value, gates, exps, state, reads, entries), dout = jax.lax.optimization_barrier(
            ((key, value, gates, exps, state, reads, entries), dout))
        memory = _walk(key, value, gates, exps, state, reads, chunks, forks, turns, entries, held,
                       decay, delta)[:4]
    w, inverse, states, corrected = memory
    # Only the tensor products need a narrow cotangent. The current-write reduction reads it in fp32.
    del wide
    write_cotangent = dout
    dout = dout.astype(value.dtype)
    # A forked call's given memories' gradients in the entering state's place (`composites.chunked`), its
    # documents' entry writes' last where it adds them.
    exits, dh0, dcorrected, *rest = _rime_composites.recurrence_chunk_bwd_dq_dh(
        query if gated_query else scaled, key, dout, w, exps, dfinal.astype(jnp.float32),
        chunks=chunks, forks=forks, turns=turns, q_scale=scale if gated_query else 1.0,
        given=0 if forks is None else state.shape[1], held=held,
        entries=0 if entries is None else entries.shape[1], decay=decay, delta_rule=delta,
        readout=readout[0], ranks=readout[1])
    # The given states' and entry writes' gradients in their own dtypes, the walk's carried at the widest
    # its steps read (`composites.chunked._carried`: a float64 reference's tokens over fp32 states).
    dentries = None if entries is None else rest[-1].astype(entries.dtype)
    dq, dk, *dw_dg = _rime_composites.recurrence_chunk_bwd_wy_key(
        scaled, key, corrected, dout, states, exits, dcorrected if delta else None, exps, chunks=chunks,
        decay=decay, delta_rule=delta, readout=readout[0], ranks=readout[1])
    dq, dk, dreads, down = dq.astype(jnp.float32), dk.astype(jnp.float32), None, None
    if delta:
        # With reads of the correction's own, the WY backward's keys' gradient through its Gram's columns and
        # the reads' through `W` and its rows (`recurrence_chunk_wu_bwd`).
        dw, *dexps = dw_dg
        dk_wy, dv, dbeta, *rest = _rime_composites.recurrence_chunk_wu_bwd(
            key, value, gates, inverse, dw, dcorrected, exps, reads=reads, chunks=chunks, decay=decay)
        dk = dk + dk_wy.astype(jnp.float32)
        addend = None if exps is None else rest[0]
        if reads is not None:
            dreads = _by_key_heads(rest[-1].astype(jnp.float32), reads.shape[2]).astype(reads.dtype)
    else:
        # The linear rule's values written at their gate: `dV = dU beta`, `dbeta = <dU, V>` a token and head.
        written = dcorrected.astype(jnp.float32)
        if own is not None:
            # The diagonal s_i V_i contributes s_i dO_i to dV_i and <dO_i, V_i> to ds_i.
            heads = own.shape[0]
            q, k = (chunked._grouped(x, heads).astype(jnp.float32) for x in (scaled, key))
            strength = jnp.einsum("bthd,hd,bthd->bth", q, own, k)
            do = write_cotangent.astype(jnp.float32)
            written = written + strength[..., None] * do
            read = jnp.sum(do * corrected.astype(jnp.float32), axis=-1, keepdims=True)
            dq, dk = dq + read * own * k, dk + read * own * q
            down = jnp.sum(read * q * k, axis=(0, 1))
        dv = (written if gates is None else written * gates[..., None]).astype(value.dtype)
        dbeta = None if gates is None else jnp.sum(written * value.astype(jnp.float32), axis=-1)
        dexps, addend = dw_dg, None
    key_heads = key.shape[2]
    dq = _by_key_heads(dq.astype(jnp.float32) * scale, key_heads).astype(scaled.dtype)
    dk = _by_key_heads(dk, key_heads).astype(key.dtype)
    dg = (None if exps is None else
          _cumulated(dexps[0], begins, reverse=True, aligned=forks is None, reset=reset, addend=addend))
    if dg is not None and dg.ndim == 4 and state is not None:
        if forks is None:
            dg = _initial_decays(dg, state, dh0, begins, scaled, dout, readout)
        else:
            # Several children can load one slot, whose adjoint sums
            # them. The tape holds each child's own memory after its
            # rotation and entry write. A zero key row scales nothing.
            loaded = (forks[..., 0] >= 0) & (chunks[..., 1] > 0)
            first = jnp.where(loaded, chunks[..., 0], dg.shape[1])
            active = jnp.swapaxes(jnp.any(states != 0, axis=-1), 1, 2)
            placed = dg.at[jnp.arange(dg.shape[0])[:, None], first]
            values = placed.get(mode="fill", fill_value=0)
            dg = placed.set(jnp.where(active, values, 0), mode="drop")
    # The outer turned rule differentiates angles in the crossing form.
    # This pullback changes the cotangent basis only on edges of the document tree.
    dstate = None if state is None else dh0.astype(state.dtype)
    return dq, dk, dv, dg, dbeta, dstate, dreads, None, None, None, dentries, down


def _primal(query, key, value, g, beta, state, reads, chunks, forks, turns, entries, own, scale: float,
            decay: str, keep: bool, held: int, delta: bool, readout: tuple[str, int], wide: bool):
    return _forward(query, key, value, g, beta, state, reads, chunks, forks, turns, entries, own,
                    scale, decay, keep, held, delta, readout, wide)[0]


rule = derivatives.bind(
    derivatives.Statement("test_the_rime_delta_rule_holds_its_orders",
                          law=derivatives.Reverse(_forward, _backward),
                          nondiff_argnums=(12, 13, 14, 15, 16, 17, 18)),
    derivatives.Realization(_primal, kind=derivative_kinds.KernelGlue()))
"""The chunked delta rule on Rime's launches, `(out, final)`, or the linear rule's (`delta` false, `S' = D S +
beta k v^T`: no WY form, its values written at their gate as the states' launch takes them): queries and keys
`[B, T, Hk, Dk]` (normalized as the layer wants them), values `[B, T, Hv, Dv]` (value head `i` reading key
head `i // (Hv / Hk)`), the natural log decay a token `g` (`[B, T, Hv]` a head's, `[B, T, Hv, Dk]` a key
dimension's, None without one), the write gates `[B, T, Hv]` fp32 (the linear rule's None, its values as they
come), each row's entering state `[B, Hv, Dk, Dv]` fp32 or None, the correction's reads of its own `[B, T, Hk,
Dk]` in the keys' dtype (an erase along a read, `S' = (I - beta k r^T) D S + beta k v^T`) or None (the keys'),
a packed or forked row's chunk table (`chunked.dense_table` or `document_tables`) or None, a forked call's
forks table or None, its load rotations `[B, NC, Hv, A, 2]` or None and its documents' entry writes
`[B, D, Hv, Dk, Dv]` fp32, each added to
the memory it enters, or None, and the linear rule's weight of each token's own write `[Hv, Dk]` fp32 (RWKV6's
bonus, `(q_i^T diag(own) k_i) v_i` beside a readout before the update) or None;
`scale` the queries', `decay` Rime's name of the decay's kind, `keep` whether the backward reads the forward's
memory or rebuilds it (`recomputed_memory`), `held` the slots a forked call's documents leave their finals in,
`delta` the rule, `readout` the state each query reads (`local_rule`'s), `wide` whether its caller reads the
output wider than the values. A forked call's `state` is its given memories `[B, S', Hv, Dk, Dv]` fp32, each
document entering its slot of them or of the held. The output in the values' dtype, or fp32 where `wide`
(unrounded, its caller rounding it once), the final state fp32 (a forked call's row's last document's)."""


def _linear_steps(query, key, value, g, beta, state, starts, chunks, forks, entries, turns, *,
                  scale, held, leaves):
    """A linear update in fp32 through the readout. Rime's staged step keeps a head's state
    across the tokens of a chunk. The transpose remakes one such chunk at a time from its entry.
    An empty tail adds zero and has unit decay. A document start has zero decay."""
    batch, length, heads, dv = value.shape
    dk = key.shape[-1]
    shape = (batch, heads, dk, dv)
    if g is None:
        g = jnp.zeros(value.shape[:-1], jnp.float32)
    if starts is not None:
        reset = starts.reshape(*starts.shape, *(1,) * (g.ndim - 2))
        g = jnp.where(reset, -jnp.inf, g)
    hooks = recurrence.Hooks(decay="vector" if g.ndim == 4 else "scalar", delta=False,
                             write_gate=True, scale=scale)

    form = recurrence.staged_update(hooks, "f32", "f32", dk, active=False, last=True, outputs=True)

    def advance(memory, streams):
        q, k, v, log, write = streams
        call = recurrence.Step(memory, query=q, key=k, value=v, log_decay=log, beta=write)
        output, _, final = recurrence._rime_staged_local(hooks, form, call, dtype=jnp.float32, outputs=True)
        return final, output

    streams = (query, key, value, g, beta)
    initial = (state if state is not None and forks is None else jnp.zeros(shape, jnp.float32))
    initial = varying_like(initial, *streams)
    if forks is None:
        count = -(-length // chunked.CHUNK)

        def blocks(x):
            padded = zero_padded(x.astype(jnp.float32), 1, count * chunked.CHUNK)
            return padded.reshape(batch, count, chunked.CHUNK, *x.shape[2:]).swapaxes(0, 1)

        final, output = jax.lax.scan(jax.checkpoint(advance), initial, jax.tree.map(blocks, streams))
        return output.swapaxes(0, 1).reshape(batch, -1, heads, dv)[:, :length], final

    at, valid, _ = chunked._laid(chunks, length)
    tokens = jax.tree.map(lambda x: chunked._chunked(x, at, valid), streams)
    loaded, saved, docs = chunked._forks(forks, batch, chunks.shape[1])
    rows = jax.tree.map(lambda x: x.swapaxes(0, 1), (tokens, valid[..., 0], loaded, saved, docs, turns))
    stored = varying_like(jnp.zeros((batch, held, *shape[1:]), jnp.float32), initial)

    def step(carry, row):
        memory, stored = carry
        streams, some, load, store, document, frame = row
        memory = chunked.enter_slot(memory, stored, state, entries, some, load, document, frame)
        after, output = advance(memory, streams)
        return (after, chunked.leave_slot(stored, after, some, store)), output

    (final, stored), output = jax.lax.scan(jax.checkpoint(step), (initial, stored), rows)
    tokens = chunked._tokened(output.swapaxes(0, 1), at, valid, length, jnp.float32)
    return tokens, stored if leaves else final


def _whole_fragment(x, axis: int = -1):
    """Complete the 16 coordinates of a chunk product's MMA tile on this axis."""
    return zero_padded(x, x.ndim + axis, -(-x.shape[axis] // 16) * 16)


def local_rule(query, key, value, g, beta, state, starts=None, reads=None, firsts=None, loads=None,
               stores=None, entries=None, own=None, turns=None, *, scale: float, held: int = 0,
               delta: bool = True, readout: tuple[str, int] = ("after", 1), wide: bool = False,
               leaves: bool = False, lane: int = 0, independent: bool = False, staged: bool = False):
    """`rule` on one shard's operands as the delta rule's routes take them (`recurrence_chunk.rime_rule`): the
    queries, keys and values in their common dtype, the decay None where the rule has none, packed documents'
    first tokens `starts` `[B, T]`, each a sequence on its row's chunks (`chunked.dense_table`), the
    row's first taking `state` unless it begins a document of its own, and the correction's reads of its own
    where it erases along them, read in the keys' dtype as the WY launch reads its keys. A forked call's
    documents (`firsts`, `loads`, `stores` `[B, D]`, `held`, `recurrence_chunk.Chunk.loads`; its `starts`
    None) each enter their slot of `state`'s given memories `[B, S', Hv, Dk, Dv]` or of those they leave, laid
    on chunks from their firsts (`document_tables`), adding its entry write where `entries` `[B, D, Hv, Dk,
    Dv]` gives them, their firsts multiples of `lane` where given; one that `leaves` returns the memories they
    leave `[B, held, Hv, Dk, Dv]` as its final, on the launches alone, with no gradient's rule (a server's
    call). The linear rule takes a gate `beta` or None. Its read before the update can also take
    the weight of each token's own write `own` `[Hv, Dk]`, the same on every row (its gradient summed
    over them, `varying_like`). Each query reads the state `readout` names, `(form, ranks)`
    (`composites.chunked.READOUTS`: after its token's update, before it, or apart from each group of `ranks`
    tokens' writes). The output in fp32 where its caller reads it `wide`."""
    decay = "none" if g is None else "per_key_dim" if g.ndim == 4 else "per_head"
    if loads is None:
        chunks = None if starts is None or staged else chunked.dense_table(*starts.shape, starts)
        forks = None
    else:
        assert firsts is not None and stores is not None, "a forked call gives its documents' slots"
        chunks, forks, turns = document_tables(Forked(firsts, loads, stores, None, held, lane=lane),
                                               value.shape[1], entered=entries is not None, turns=turns)
    g, beta, state = (None if x is None else x.astype(jnp.float32) for x in (g, beta, state))
    reads = None if reads is None else reads.astype(key.dtype)
    entries = None if entries is None else entries.astype(jnp.float32)
    if staged:
        output, final = _linear_steps(query, key, value, g, beta, state, starts, chunks, forks, entries,
                                      turns, scale=scale, held=held, leaves=leaves)
        return output if wide else output.astype(value.dtype), final
    own = None if own is None else varying_like(own.astype(jnp.float32), value)
    dk, dv = key.shape[-1], value.shape[-1]
    # Complete partial MMA tiles here, where planning and execution share the same local operands.
    # Zero key coordinates and value columns stay zero through the walk. A padded log decay of zero
    # leaves the extra coordinates unchanged. The scale and the rotated pairs use the original width.
    query, key, value, reads, own, state, entries = jax.tree.map(
        _whole_fragment, (query, key, value, reads, own, state, entries))
    state, entries = jax.tree.map(functools.partial(_whole_fragment, axis=-2), (state, entries))
    if decay == "per_key_dim":
        g = _whole_fragment(g)
    # Keep the original queries for the current-write dot and its weight gradient. Rounding each
    # scaled query to bf16 before that dot can change a near-cancelling sum by more than its value.
    weigh = own is not None
    args = (query, key, value, g, beta, state, reads, chunks, forks, turns, entries, own,
            1.0 if weigh else scale, decay)
    if leaves:
        (out, final), _ = _forward(*args, keep=False, held=held, delta=delta, readout=readout,
                                   wide=wide or weigh, leaves=True,
                                   independent=independent and lane == chunked.CHUNK)
    else:
        out, final = rule(*args, not recomputed_memory(), held, delta, readout, wide or weigh)
    out = out[..., :dv]
    if weigh:
        out = (out * scale).astype(jnp.float32 if wide else value.dtype)
    return out, final[..., :dk, :dv]
