"""Rime's recurrence composites end to end (`dew._rime.composites`): the chunked delta rule's launches and the
decompositions of their backward stages, the linear rule's rated scan and Mamba's
selective walk training on Rime's routes, the staged decode step of a fused token, a verify and a fold, and
the diagonal walk's spans planned on the device's own multiprocessors."""

from __future__ import annotations

import contextlib
import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from reference_error import (
    FACTOR,
    assert_computes_the_oracle,
    assert_rows_near,
    distance,
    reduction_bound,
    within,
)

from dew._rime.composites import chunked as rime_chunked, walks as rime_walks
from dew._rime.composites.chunked import CHUNK
from dew.nn.kernels.lowered import kernel_calls
from dew.telemetry import hlo

PACKED_SPANS = ((0, 40, ()), (40, 64, (0,)), (104, 26, ()), (130, 20, (0,)))
"""A packed row of 150 tokens as a forked call's chunk table lays it (`rime_chunked`): documents
starting at tokens 40 and 130, each starting a chunk of its own, a chunk and a tail between them, the row's
first continuing the state it enters with; each chunk's first token, its tokens and the rows starting a
document (its first's alone here)."""

ALIGNED_SPANS = ((0, 64, (40,)), (64, 64, ()), (128, 22, (2,)))
"""`PACKED_SPANS`' documents on the row's own chunks (`chunked.dense_table`): the first chunk's second
document starting at its row 40, the second chunk that document's throughout, the tail its rows 0 and 1 and
the last document from its row 2."""


def _packed_table(spans, length: int) -> jax.Array:
    """`spans`' table, `int32 [1, NC, 4]`, each chunk's mask of the rows starting a document over its last two
    words, with an entry past the row's last chunk of no tokens."""
    def entry(first, n, starts):
        mask = sum(1 << row for row in starts)
        return first, n, *(np.uint32(word).view(np.int32) for word in (mask & 0xFFFFFFFF, mask >> 32))

    return jnp.asarray([[*(entry(*span) for span in spans), (length, 0, 0, 0)]], jnp.int32)


def _chunked_wy_forward(q, k, u, w, g, h0, *, spans, decay: str, delta_rule: bool):
    """The chunked recurrence the chunked composites compute, a token at a time within each of `spans`'
    chunks from the state entering it (zero where it starts a document): each token's corrected value
    `V_new = U - W H_c` under the delta rule (else `U`), the state `S_t = 2^(g_t - g_{t-1}) S_{t-1} + k_t
    V_new_t^T` (zero before a document starting within the chunk; `g` the chunk's cumulative base-2 log decay,
    a head's `[B, T, H]` or a key dimension's `[B, T, H, Dk]`, zero before its first token) and the output
    `S_t^T q_t`, over `[B, T, H, D]` operands (`q`, `k` a value head's). Returns the outputs, the corrected
    values, each chunk's entering state `[B, H, NC, Dk, Dv]` (the entry past the row's zero) and the final
    state."""
    g = (jnp.zeros((*q.shape[:3], 1), q.dtype) if decay == "none"
         else g[..., None] if decay == "per_head" else g)
    state, entering = h0, []
    outs, corrected = jnp.zeros(u.shape, u.dtype), jnp.zeros(u.shape, u.dtype)
    for first, tokens, starts in spans:
        state = jnp.zeros_like(state) if 0 in starts else state
        entry, before = state, jnp.zeros_like(g[:, 0])
        entering.append(entry)
        for t in range(first, first + tokens):
            v_new = u[:, t] - jnp.einsum("bhk,bhkv->bhv", w[:, t], entry) if delta_rule else u[:, t]
            state = jnp.zeros_like(state) if t - first in starts else state
            state = (jnp.exp2(g[:, t] - before)[..., None] * state
                     + jnp.einsum("bhk,bhv->bhkv", k[:, t], v_new))
            before = g[:, t]
            outs = outs.at[:, t].set(jnp.einsum("bhk,bhkv->bhv", q[:, t], state))
            corrected = corrected.at[:, t].set(v_new)
    entering.append(jnp.zeros_like(state))
    return outs, corrected, jnp.stack(entering, 2), state


@pytest.mark.parametrize("spans", [PACKED_SPANS, ALIGNED_SPANS], ids=["chunked-documents", "aligned"])
@pytest.mark.parametrize("delta_rule", [False, True], ids=["linear", "delta"])
@pytest.mark.parametrize("decay", ["none", "per_head", "per_key_dim"])
def test_the_chunked_backward_composites_decompose_to_the_chunked_recurrences_gradients(decay, delta_rule,
                                                                                         spans):
    """`rime.recurrence_chunk_bwd_dq_dh` then `rime.recurrence_chunk_bwd_wy_key` (their decompositions, in
    float64) over a packed row's chunk table (`PACKED_SPANS`, each document a chunk of its own, and
    `ALIGNED_SPANS`, its documents starting within the row's own chunks; its entering state and its final
    state's gradient given, two value heads reading one key head) give the chunked recurrence's gradients
    (`_chunked_wy_forward`, differentiated by JAX a token at a time): the corrected values' `dV_new`, the
    entering state's, each value head's queries' and keys', the WY rows' `dW` under the delta rule and the
    decay's `dG` (a key dimension's cumulative log decay's, a head's each natural-log step's, the steps the
    launches take: `rime_chunked._exponents`), each within float64's rounding of the oracle's over a
    chunk's sums and the carry's; the second takes `dV_new` under the delta rule alone, as Rime's kernel
    does. A decay per key dimension's delta rule walks its state and carries its adjoint over the keys and
    queries its WY and output launches tape (`key_tape`, `query_tape`), the walk its entering states, `V_new`
    and final state the recurrence's alike."""
    rng = np.random.default_rng(19610)
    length, key_heads, heads, dk, dv = 150, 1, 2, 5, 6
    with jax.enable_x64(new_val=True):
        def normal(*shape):
            return jnp.asarray(rng.standard_normal(shape) / 2, jnp.float64)

        q, k = normal(1, length, key_heads, dk), normal(1, length, key_heads, dk)
        w, u, dout = normal(1, length, heads, dk), normal(1, length, heads, dv), normal(1, length, heads, dv)
        h0, dfinal = normal(1, heads, dk, dv), normal(1, heads, dk, dv)
        steps = -rng.uniform(0.05, 0.5, (1, length, heads, *((dk,) if decay == "per_key_dim" else ())))
        g = jnp.asarray(np.concatenate(
            [np.cumsum(steps[:, first:first + n], axis=1) for first, n, _ in spans], axis=1))
        # The per-head carry folds the readout scale into its gate, while
        # the projection gradients read the already scaled query.
        scale = np.float32(dk ** -0.5 if decay == "per_head" else 1.0)
        qv, kv = (jnp.repeat(x, heads // key_heads, axis=2) for x in (q * scale, k))
        forward = functools.partial(_chunked_wy_forward, spans=spans, decay=decay, delta_rule=delta_rule)
        _, v_new, entering, last = forward(qv, kv, u, w, g, h0)

        def loss(*operands):
            out, _, _, final = forward(*operands)
            return jnp.sum(dout * out) + jnp.sum(dfinal * final)

        wanted = jax.jit(jax.grad(loss, argnums=tuple(range(6))))(qv, kv, u, w, g, h0)
        table = _packed_table(spans, length)
        # A head's launches take its natural-log steps, its gradient each step's: the cumulative exponents'
        # summed back over the chunk's later tokens, over ln 2.
        decayed = {"none": None, "per_head": jnp.asarray(steps * np.log(2.0)), "per_key_dim": g}[decay]
        dg = (np.concatenate([np.flip(np.cumsum(np.flip(np.asarray(wanted[4])[:, first:first + n], 1), 1), 1)
                              for first, n, _ in spans], axis=1) / np.log(2.0)
              if decay == "per_head" else wanted[4])
        taped, walked = (), []
        if decay == "per_key_dim":
            _, *taped = rime_chunked.recurrence_chunk_o(
                q, k, v_new, entering, decayed, table, decay=decay, score_tape=True, query_tape=delta_rule)
        if delta_rule and decay == "per_key_dim":
            keys = rime_chunked.recurrence_chunk_wu(k, u, jnp.ones(u.shape[:3], u.dtype), decayed,
                                                    chunks=table, decay=decay, key_tape=True)[-1]
            states, corrected, final = rime_chunked.recurrence_chunk_h(
                keys, w, u, decayed, h0, table, decay=decay, has_state_out=True, key_tape=True)
            chunks = len(spans)
            walked = [(states[:, :, :chunks], entering[:, :, :chunks], "H_c"), (corrected, v_new, "V_new"),
                      (final, last, "H_final")]
            taped = (*taped, keys)
        exits, dh0, dv_new = rime_chunked.recurrence_chunk_bwd_dq_dh(
            q, k, dout, w if delta_rule else None, decayed, dfinal, table, decay=decay, delta_rule=delta_rule,
            q_scale=scale, taped=tuple(taped))
        found = rime_chunked.recurrence_chunk_bwd_wy_key(
            q * scale, k, v_new, dout, entering, exits, dv_new if delta_rule else None, decayed, table,
            decay=decay, delta_rule=delta_rule)
    pairs = [(dv_new, wanted[2], "dV_new"), (dh0, wanted[5], "dH_0"), (found[0], wanted[0], "dQ"),
             (found[1], wanted[1], "dK"), *([(found[2], wanted[3], "dW")] if delta_rule else []),
             *([(found[-1], dg, "dG")] if decay != "none" else []), *walked]
    for got, want, label in pairs:
        assert_computes_the_oracle(np.asarray(got), np.asarray(want), label, roundings=4 * CHUNK)


@pytest.mark.parametrize("spans", [PACKED_SPANS, ALIGNED_SPANS], ids=["chunked-documents", "aligned"])
@pytest.mark.parametrize("delta_rule", [False, True], ids=["linear", "delta"])
def test_a_steep_heads_backward_launches_hold_fp32(delta_rule, spans):
    """The backward launches' meanings (`rime.recurrence_chunk_bwd_dq_dh`, `_bwd_wy_key`) in fp32 under a
    head's decay near zero (each step's natural log in [-35, -25], a chunk's exponents past -2,500, row
    21335), on `test_the_chunked_backward_composites_decompose_to_the_chunked_recurrences_gradients`' operands
    rounded to fp32, the steps the launches take among them, its truth the float64 chunked recurrence on those
    values: `dV_new`, the queries' and keys' gradients and each token's step's within fp32's rounding of a
    chunk's sums of their RMS sizes, every exponent and its transpose a sum of the steps it spans alone
    (`rime_chunked._exponents`), where the chunk's cumulative exponents' gradient summed back to a
    step's cancelled to the rounding of their products, orders past that."""
    rng = np.random.default_rng(21335)
    length, key_heads, heads, dk, dv = 150, 1, 2, 5, 6
    single = np.float32

    def normal(*shape):
        return np.asarray(rng.standard_normal(shape) / 2, single)

    q, k = normal(1, length, key_heads, dk), normal(1, length, key_heads, dk)
    w, u, dout = normal(1, length, heads, dk), normal(1, length, heads, dv), normal(1, length, heads, dv)
    h0, dfinal = normal(1, heads, dk, dv), normal(1, heads, dk, dv)
    steps = -rng.uniform(25.0, 35.0, (1, length, heads)).astype(single)
    base_two = steps.astype(np.float64) / np.log(2.0)
    g = np.concatenate([np.cumsum(base_two[:, first:first + n], axis=1) for first, n, _ in spans], axis=1)
    qv, kv = (np.repeat(x, heads // key_heads, axis=2) for x in (q, k))
    forward = functools.partial(_chunked_wy_forward, spans=spans, decay="per_head", delta_rule=delta_rule)
    with jax.enable_x64(new_val=True):
        wide = [jnp.asarray(x, jnp.float64) for x in (qv, kv, u, w, g, h0)]
        _, v_new, entering, _ = forward(*wide)

        def loss(*operands):
            out, _, _, final = forward(*operands)
            return jnp.sum(jnp.asarray(dout, jnp.float64) * out) + jnp.sum(jnp.asarray(dfinal, jnp.float64)
                                                                          * final)

        wanted = [np.asarray(x) for x in jax.jit(jax.grad(loss, argnums=(0, 1, 2, 4)))(*wide)]
    later = np.concatenate([np.flip(np.cumsum(np.flip(wanted[3][:, first:first + n], 1), 1), 1)
                            for first, n, _ in spans], axis=1) / np.log(2.0)
    table = _packed_table(spans, length)
    v_new, entering = (jnp.asarray(x, single) for x in (v_new, entering))
    exits, _, dv_new = rime_chunked.recurrence_chunk_bwd_dq_dh(
        q, k, dout, w if delta_rule else None, steps, dfinal, table, decay="per_head", delta_rule=delta_rule)
    dq, dk_, *_, dg = rime_chunked.recurrence_chunk_bwd_wy_key(
        q, k, v_new, dout, entering, exits, dv_new if delta_rule else None, steps, table, decay="per_head",
        delta_rule=delta_rule)
    # The oracle's query and key gradients each value head's, the launch's too.
    bound = FACTOR * 4 * CHUNK * float(np.finfo(single).eps)
    for found, want, label in ((dv_new, wanted[2], "dV_new"), (dq, wanted[0], "dQ"), (dk_, wanted[1], "dK"),
                               (dg, later, "dG of each step")):
        found = np.asarray(found, np.float64)
        apart = distance(found, want) / float(np.sqrt(np.mean(np.square(want))))
        assert within(apart, bound), (label, apart, bound)


def test_a_key_decay_scales_only_the_memory_entering_its_document():
    """The first token writes on a zero state, including one explicitly
    supplied. A child of a nonempty parent still differentiates its load.
    """
    from dew.nn.kernels import rime_delta

    width = 16
    length = 2 * CHUNK + 1
    tokens = jnp.zeros((1, length, 1, width), jnp.bfloat16)
    beta = jnp.full(tokens.shape[:3], 0.5, jnp.float32)
    initial = jnp.zeros((1, 1, width, width), jnp.float32)

    def pull(q, k, v, dy, state, **layout):
        def run(g, memory):
            return rime_delta.local_rule(q, k, v, g, beta, memory, scale=1.0, **layout)[0]
        return jax.vjp(run, jnp.zeros_like(tokens, jnp.float32), state)[1](dy)

    def writing(at):
        # Nontrivial token products that do not cancel exactly in the WY pullback.
        return tuple(tokens.at[:, at, :, 0].set(x) for x in (91 / 128, 129 / 256, 129 / 128, 129 / 256))

    inputs = writing(0)
    first = jax.jit(pull)
    for memory in (initial, initial.at[0, 0, 0, 0].set(0.25)):
        gradient, entering = first(*inputs, memory)
        np.testing.assert_array_equal(gradient[:, 0], jnp.sum(memory * entering, axis=-1))
        assert np.any(entering)

    # The same zero state can be supplied as a document's source slot.
    # Its gradient is live even though the first decay scales only zeros.
    slot = jax.jit(functools.partial(pull, firsts=jnp.asarray([[0]]), loads=jnp.asarray([[1]]),
                                     stores=jnp.asarray([[0]])))
    gradient, entering = slot(*inputs, initial[:, None])
    np.testing.assert_array_equal(gradient[:, 0], jnp.zeros_like(gradient[:, 0]))
    assert np.any(entering)

    # A document starts at 63 and crosses the physical scan boundary.
    # Its sibling at 127 reads the first document's held memory.
    starts = jnp.asarray([[0, CHUNK - 1, 2 * CHUNK - 1]], jnp.int32)
    q, k, v, dy = writing(CHUNK - 1)
    q, dy = (x.at[:, 2 * CHUNK - 1, :, 0].set(1) for x in (q, dy))
    forked = jax.jit(functools.partial(pull, firsts=starts, stores=jnp.asarray([[1, 0, 0]]), held=1))
    slots = jnp.stack([initial.at[0, 0, 0, 0].set(0.25), initial], axis=1)
    additions = jnp.zeros((1, 3, 1, width, width), jnp.float32).at[0, 2, 0, 0, 0].set(0.25)
    for empty, entries in ((0, None), (2, None), (0, additions)):
        gradient, entering = forked(q, k, v, dy, slots, loads=jnp.asarray([[1, empty, 3]]), entries=entries)
        np.testing.assert_array_equal(gradient[:, CHUNK - 1], jnp.zeros_like(gradient[:, 0]))
        child = 0.25 if entries is None else 0.5
        np.testing.assert_array_equal(gradient[0, [0, 2 * CHUNK - 1], 0, 0], [0.25, child])
        assert entering[0, 0, 0, 0, 0] == 1


def test_the_readouts_rounded_operand_preserves_the_live_state_and_its_gradient():
    """The readout multiplies by a rounded state. An entering memory between
    adjacent token values must survive a scan and its rematerialized pullback.
    """
    from dew.nn.kernels import rime_delta
    from dew.nn.residuals import Residual, recomputing

    shape = (1, CHUNK + 3, 1, 16)
    q = jnp.ones(shape, jnp.bfloat16)
    zeros = jnp.zeros_like(q)
    initial = jnp.full((1, 1, 16, 16), 0.5 + 2 ** -10, jnp.float32)

    def read(state):
        return rime_delta.local_rule(q, zeros, zeros, None, None, state, scale=1.0, delta=False, wide=True)

    def trained(state):
        values, pull = jax.vjp(read, state)
        return values, pull(jax.tree.map(jnp.ones_like, values))[0]

    out, final = read(initial)
    np.testing.assert_array_equal(out, np.full(shape, 8, np.float32))
    np.testing.assert_array_equal(final, initial)
    # Both columns meet the query at 0.5 even though the first carry
    # retains a low bit. Their difference has zero query derivative.
    state = initial.at[..., 1].set(0.5)

    def contrast(x):
        y, _ = rime_delta.local_rule(x, zeros, zeros, None, None, state, scale=1.0, delta=False, wide=True)
        return y[0, 0, 0, 0] - y[0, 0, 0, 1]

    value, dq = jax.value_and_grad(contrast)(q)
    np.testing.assert_array_equal(value, 0.0)
    np.testing.assert_array_equal(dq, np.zeros_like(q))
    for names in ((), (Residual.DELTA_MEMORY,)):
        with recomputing(names):
            (output, exit_state), derivative = trained(initial)
        np.testing.assert_array_equal(output, out)
        np.testing.assert_array_equal(exit_state, final)
        np.testing.assert_array_equal(derivative, np.full(initial.shape, shape[1] + 1, np.float32))


def test_keywise_score_rounding_is_the_same_for_retained_and_remade_memory():
    """Two reads cancel after rounding their shared score, although the fp32 sum is nonzero."""
    from dew.nn.kernels import rime_delta
    from dew.nn.residuals import Residual, recomputing

    values = jnp.ones((1, 2, 1, 16), jnp.bfloat16)
    q = jnp.zeros_like(values).at[0, :, 0, 0].set(jnp.array([0.5, -0.5], values.dtype))
    q = q.at[0, 0, 0, 1].set(1 / 512)
    k = jnp.zeros_like(q).at[0, 0, 0, :2].set(0.5)
    gates = jnp.ones(values.shape[:3], jnp.float32)

    def read(v):
        return rime_delta.local_rule(q, k, v, jnp.zeros_like(q, jnp.float32), gates, None, scale=0.25)[0]

    for names in ((), (Residual.DELTA_MEMORY,)):
        with recomputing(names):
            out, pull = jax.vjp(read, values)
            (gradient,) = pull(jnp.ones_like(out))
        np.testing.assert_array_equal(out[:, 0], -out[:, 1])
        np.testing.assert_array_equal(gradient, np.zeros_like(values))



def test_a_key_decays_gradients_are_the_same_kept_or_remade_over_several_chunks():
    """The delta rule along a key dimension's decay in bf16, over three chunks and part of a fourth
    (`chunked.CHUNK`): every gradient a training step takes with its walk kept is exactly the one it takes
    with the walk remade (`Residual.DELTA_MEMORY` recomputed), the replay handing the state adjoint the kept
    walk's tapes, the WY launch's decayed keys and the readout's queries in bf16, where its own decayed in
    fp32 moved them."""
    from dew._rime.composites import chunked
    from dew.nn.kernels import rime_delta
    from dew.nn.residuals import Residual, recomputing

    batch, length, heads, width = 1, 3 * chunked.CHUNK + 17, 2, 16
    drawn = jax.random.split(jax.random.key(21541), 6)
    shape = (batch, length, heads, width)
    q, k = (jax.random.normal(each, shape, jnp.float32) for each in drawn[:2])
    q, k = (x / jnp.linalg.norm(x, axis=-1, keepdims=True) for x in (q, k))
    v = jax.random.normal(drawn[2], shape, jnp.float32)
    g = -0.2 * jax.nn.softplus(jax.random.normal(drawn[3], shape))
    beta = jax.nn.sigmoid(jax.random.normal(drawn[4], shape[:3]))
    cotangent = jax.random.normal(drawn[5], shape, jnp.float32)
    operands = (*(x.astype(jnp.bfloat16) for x in (q, k, v)), g, beta)

    def loss(q, k, v, g, beta):
        out, _ = rime_delta.local_rule(q, k, v, g, beta, None, scale=width ** -0.5)
        return jnp.sum(out.astype(jnp.float32) * cotangent)

    gradients = []
    for names in ((), (Residual.DELTA_MEMORY,)):
        with recomputing(names):
            gradients.append(jax.grad(loss, argnums=tuple(range(len(operands))))(*operands))
    for kept, remade in zip(*gradients, strict=True):
        np.testing.assert_array_equal(np.asarray(kept, np.float32), np.asarray(remade, np.float32))


def _fused_decode_operands(tokens: int | None) -> tuple:
    """A gated delta net's fused decode form (`linear.GatedDeltaNet._fused_hooks`': its conv and silu, the
    queries' and keys' l2 norm, the gates from their pre-activations, the delta rule and the silu-gated
    norm read back in bf16) over two rows of a key head's two value heads 128 wide, and its operands'
    shapes, a decode token's or, with `tokens`, a staged call's of that many."""
    from dew.nn.kernels import recurrence
    from dew.nn.norms import OutputNorm

    rows, heads, width, taps = 2, 2, 128, 4
    channels = 2 * width + heads * width
    lead = (rows,) if tokens is None else (rows, tokens)

    def shaped(shape, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype)

    hooks = recurrence.Hooks(conv=recurrence.Conv("silu"), l2norm=True, decay="scalar",
                             gates=recurrence.Gates(), output=OutputNorm(1e-6, "silu", read_in="bfloat16"))
    return hooks, recurrence.Step(
        shaped((rows, heads, width, width), jnp.float32), token=shaped((*lead, channels)),
        held=shaped((rows, taps - 1, channels)), taps=shaped((channels, taps), jnp.float32),
        gate=shaped((*lead, heads)), beta=shaped((*lead, heads)), log_a=shaped((heads,), jnp.float32),
        bias=shaped((heads,), jnp.float32), z=shaped((*lead, heads, width)),
        weight=shaped((width,), jnp.float32))


RULE_FORMS = [(decay, delta, ("after", 1), False) for delta in (True, False)
              for decay in ("none", "per_head", "per_key_dim")]
RULE_FORMS += [("per_key_dim", False, ("before", 1), False), ("per_key_dim", False, ("before", 1), True),
               ("per_head", False, ("apart", 2), False), ("per_head", True, ("before", 1), False)]
"""The chunked rules' forms whose launches compile: each decay of the delta rule and the linear rule read
after each update, then the linear rule read before it along a key dimension's decay, without and with its own
write weighed (RWKV6's), apart from each pair's writes under a head's (Mamba-3's ranks), and the delta rule
read before it."""


@COMPILES_ON_CPU
@pytest.mark.parametrize(("decay", "delta", "readout", "own"), RULE_FORMS, ids=str)
def test_the_chunked_delta_rules_launches_compile_to_rimes_kernels(decay, delta, readout, own):
    """The chunked delta rule's forward and backward (`rime_delta.local_rule`), or the linear rule's (its
    write at its gate, no WY form; with `own` its own write weighed by a head's `[Hv, Dk]`, the output
    launch's diagonal), each query reading the state `readout` names, over a packed row's documents
    (`PACKED_SPANS`' first tokens, its chunk table theirs) as a layer hands them over (bf16 queries, keys and
    values, fp32 gates, decays and states, two value heads 64 wide reading one key head), lowered for an
    sm103: each of its launches (the delta rule's six, the linear rule's states, output and two backward
    walks) compiles to Rime's native kernel, none spilling, and each chunk's state and its adjoint pass
    between the walks in the tokens' dtype, as fla's chunked rule tapes its `h` and `dh`; under a decay per
    key dimension, the delta rule's state walk reads the WY launch's key tape and its adjoint that and the
    readout's query tape, a value head's each, in the keys' and queries' place (`rime_delta._walk`)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled, rime_delta

    length, key_heads, heads, width = 150, 1, 2, 64
    keys = jax.ShapeDtypeStruct((1, length, key_heads, width), jnp.bfloat16)
    values = jax.ShapeDtypeStruct((1, length, heads, width), jnp.bfloat16)
    gates = jax.ShapeDtypeStruct((1, length, heads), jnp.float32)
    decays = ([] if decay == "none" else
              [jax.ShapeDtypeStruct((1, length, heads, *((width,) if decay == "per_key_dim" else ())),
                                    jnp.float32)])
    state = jax.ShapeDtypeStruct((1, heads, width, width), jnp.float32)
    weights = jax.ShapeDtypeStruct((heads, width), jnp.float32)

    begins = [first for first, _, starts in PACKED_SPANS if 0 in starts]
    starts = jnp.zeros((1, length), bool).at[0, begins].set(True)

    def trained(q, k, v, beta, h0, weight, *decayed):
        def rule(q, k, v, beta, h0, weight, *decayed):
            g = decayed[0] if decayed else None
            return rime_delta.local_rule(q, k, v, g, beta, h0, starts, own=weight if own else None,
                                         scale=width ** -0.5, delta=delta, readout=readout)
        outputs, pulled = jax.vjp(rule, q, k, v, beta, h0, weight, *decayed)
        return pulled(outputs)

    lowered = lowered_for(trained, (keys, keys, values, gates, state, weights, *decays), "sm103")
    calls = [call for call in kernel_calls(lowered) if call.kind == "rime"]
    names = sorted(call.name for call in calls)
    launches = ("wu", "h", "o", "wu_bwd", "bwd_dq_dh", "bwd_wy_key") if delta else ("h", "o", "bwd_dq_dh",
                                                                                     "bwd_wy_key")
    expected = [f"recurrence_chunk_{name}" for name in launches]
    if decay == "per_key_dim":
        # A key dimension's cumulative exponents and its backward's sum of their gradients back to its
        # steps'; a head's steps its launches take as they come (`rime_chunked._exponents`).
        expected.extend(["chunked_prefix_scan"] * 2)
    assert names == sorted(expected), names
    # The per-chunk tapes `[B, Hv, NC, Dk, Dv]`, the only arrays of five axes a launch reads or returns here.
    tapes = {kind for call in calls for side in call.signature for shape, kind in side if len(shape) == 5}
    assert tapes == {"bf16"}, tapes
    if delta and decay == "per_key_dim":
        # Its keys read at the value heads (two of one key head's), as the tapes lay them, not the key head's.
        read = {call.name: call.signature[0] for call in calls}
        tape = ((1, length, heads, width), "bf16")
        assert read["recurrence_chunk_h"][0] == tape, read
        assert read["recurrence_chunk_bwd_dq_dh"][:2] == (tape, tape), read
    native = [each for each in assembled.binaries(lowered.compile()) if each.kind == "rime"]
    assert len(native) == len(expected) and all(each.frame == 0 for each in native), native


@COMPILES_ON_CPU
@pytest.mark.parametrize("wide", [False, True], ids=["unsplit", "read wide"])
@pytest.mark.parametrize("head, state", [(64, 64), (8, 16)],
                         ids=["heads of 64 over a state of 64", "a state smaller than a chunk's scores"])
def test_rimes_linear_rule_trains_a_rated_scans_launches_natively(wide, head, state):
    """Mamba-2's chunked scan's operands as its layer hands them over (bf16 `x`, `B` and `C`, fp32 steps,
    rates and skip; four heads of `head` reading one group's state of `state` over 256 tokens) at Rime's
    linear rule's kernel boundary (`ssd_support.rime_rated_scan`, as the scan's selector launches it), its
    output in the tokens' dtype, unsplit, or `wide`, fp32 as a sequence split reads it to add the earlier
    shards' state, trained for an H100: the native path, whose training the selector refuses until the
    rule's launches' decay gradient is held to its release's on a GPU (ledger 21335), each of its forward's
    and backward's launches Rime's native chunked kernel, its decay's steps taken as they come (no prefix
    scan beside them, `rime_chunked._exponents`), a head's state smaller than a chunk's score tile among
    them, none spilling, and no template launch beside them."""
    from kernel_compile import lowered_for
    from ssd_support import rime_rated_scan

    from dew.nn.kernels import assembled

    tokens = jax.ShapeDtypeStruct((1, 256, 4, head), jnp.bfloat16)
    steps = jax.ShapeDtypeStruct((1, 256, 4), jnp.float32)
    heads = jax.ShapeDtypeStruct((4,), jnp.float32)
    group = jax.ShapeDtypeStruct((1, 256, 1, state), jnp.bfloat16)

    def trained(x, dt, rate, b, c, skip):
        def scan(*operands):
            return rime_rated_scan(*operands, wide=wide)
        outputs, pulled = jax.vjp(scan, x, dt, rate, b, c, skip)
        return pulled(outputs)

    lowered = lowered_for(trained, (tokens, steps, heads, group, group, heads), "sm90")
    calls = kernel_calls(lowered)
    names = sorted(call.name for call in calls if call.kind == "rime")
    expected = [f"recurrence_chunk_{name}" for name in ("h", "o", "bwd_dq_dh", "bwd_wy_key")]
    assert names == sorted(expected), names
    assert not [call for call in calls if call.kind == "mosaic_gpu"]
    native = [each for each in assembled.binaries(lowered.compile()) if each.kind == "rime"]
    assert len(native) == len(expected) and all(each.frame == 0 for each in native), native


_RATED = {"decay": "scalar", "rated": True, "delta": False, "skip": True}
CHUNK_FORMS = {
    "a rated scan": _RATED,
    "a rated scan at a unit scale": {**_RATED, "scale": 1.0},
    "a rated scan of normed keys": {**_RATED, "l2norm": True},
    "a linear write gate": {"decay": "scalar", "delta": False, "write_gate": True},
    "a decay alone": {"decay": "scalar", "delta": False},
}
"""The linear rule under a decay a head, by the selector each form reaches (ledger 21335): Mamba-2's rated
scan as its layer hands it over (`recurrence_chunk.SCAN`), the same scan stating its unit scale or norming
its keys (the delta rule's selector, `recurrence_chunk.GATED_DELTA`, rows 21359 and 21360), a write gate of
its own (a gated linear attention's, Mamba-3's) and a decay with no write gate (fla's simple GLA's, row
21379)."""


def _chunked(form: str):
    """`CHUNK_FORMS[form]`'s call over one set of operands (a decay `A dt`, the rated forms' rate `A` and step
    `dt`, the others' log decay their product, a write gate's the step), its output summed to a loss."""
    from dew.nn.kernels.recurrence import Hooks
    from dew.nn.kernels.recurrence_chunk import Chunk, chunk

    hooks = Hooks(**CHUNK_FORMS[form])

    def run(x, dt, rate, b, c, skip):
        given = (Chunk(c, b, x, beta=dt, rate=rate, skip=skip) if hooks.rated
                 else Chunk(c, b, x, log_decay=rate * dt, beta=dt if hooks.write_gate else None))
        return chunk(hooks, given, chunk_size=64)[0].astype(jnp.float32).sum()
    return run


def _log_linear(query, key, value, g, level_scales):
    """Log-linear attention's bf16 call over two packed documents of 128 tokens
    (`log_linear.log_linear_attention`): its level above a chunk the linear rule under its decay a head
    (row 21379), its output summed to a loss."""
    from dew.nn.kernels.log_linear import log_linear_attention

    starts = jnp.zeros(query.shape[:2], bool).at[:, jnp.array([0, 77])].set(True)
    return log_linear_attention(query, key, value, g, level_scales, starts=starts).astype(jnp.float32).sum()


_shaped = jax.ShapeDtypeStruct
SCAN_SHAPES = (_shaped((1, 256, 4, 64), jnp.bfloat16), _shaped((1, 256, 4), jnp.float32),
               _shaped((4,), jnp.float32), _shaped((1, 256, 1, 64), jnp.bfloat16),
               _shaped((1, 256, 1, 64), jnp.bfloat16), _shaped((4,), jnp.float32))
"""`_chunked`'s operands: four heads of 64 reading one group's state of 64 over 256 tokens, bf16 `x`, `B` and
`C`, fp32 steps, rates and skip."""

HEAD_DECAYS = {**{form: (_chunked(form), SCAN_SHAPES, (0, 3, 4)) for form in CHUNK_FORMS},
               "log-linear attention's levels": (_log_linear, (
                   _shaped((1, 128, 1, 64), jnp.bfloat16), _shaped((1, 128, 1, 64), jnp.bfloat16),
                   _shaped((1, 128, 2, 64), jnp.bfloat16), _shaped((1, 128, 2), jnp.float32),
                   _shaped((1, 128, 2, 8), jnp.float32)), (0, 1, 2))}
"""Each linear rule under a decay a head the layer learns: its loss, its operands' shapes and the operands
whose gradients leave the decay alone (the values, keys and queries)."""

WHOLE_FORMS = frozenset({"a linear write gate"})
"""The forms no upstream release holds (`recurrence_chunk.whole_intermediates`), whose launches keep their
intermediates whole under the fast forms too; the rated scan's and the simple GLA's (log-linear attention's
levels') round theirs to the tokens' dtype as their releases do."""

SCAN_FORMS = frozenset({"a rated scan"})
"""The forms the scan's selector takes (`recurrence_chunk.SCAN`), whose launches the run's accurate forms take
at fp32 (`recurrence_chunk.rime_launched`); the delta rule's selector hands its accurate calls on."""

FORWARD_LAUNCHES = {"recurrence_chunk_h", "recurrence_chunk_o"}
BACKWARD_LAUNCHES = {"recurrence_chunk_bwd_dq_dh", "recurrence_chunk_bwd_wy_key"}


def _rime_calls(fn, shapes) -> list:
    """The Rime launches `fn` makes over `shapes` lowered for an H100 (`kernel_calls`)."""
    from kernel_compile import lowered_for

    return [call for call in kernel_calls(lowered_for(fn, shapes, "sm90")) if call.kind == "rime"]


def _rime_launches(fn, shapes) -> set[str]:
    """The names of the Rime launches `fn` makes over `shapes` lowered for an H100."""
    return {call.name for call in _rime_calls(fn, shapes)}


@COMPILES_ON_CPU
@pytest.mark.parametrize("form", HEAD_DECAYS)
def test_a_head_decays_gradient_trains_off_rime_and_a_run_naming_rime_is_refused_it(form):
    """A linear rule under a decay a head (`HEAD_DECAYS`) lowered for an H100 (ledger 21335, rows 21359 to
    21361 and 21379): chosen by its selector, its forward on Rime's launches, its steps taken as they come
    (no prefix scan beside them, `rime_chunked._exponents`), a gradient of its decay on none of them
    (the portable math's) and one leaving the decay alone on Rime's backward launches, each chunk's states
    and their adjoints taped fp32 where its form keeps its intermediates whole (`WHOLE_FORMS`) and in the
    tokens' dtype where its release rounds them; a run naming Rime for it (`ssd` and `gated_delta_rule`)
    keeps both there and is refused the decay's gradient, a capability (`recurrence_chunk._trains_decay`)
    until the launches' is held to its release's on a GPU; under the run's accurate forms the scan's launches
    take it at fp32 (`SCAN_FORMS`, `recurrence_chunk.rime_launched`), every tape fp32, the delta rule's
    selector hands it on, and its decay's training stays off them."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.numerics import Numerics

    loss, shapes, still = HEAD_DECAYS[form]
    trained = jax.grad(loss, argnums=tuple(range(len(shapes))))
    # A step's loss and its gradients leaving the decay alone: the forward's output launch is the loss's.
    held = jax.value_and_grad(loss, argnums=still)

    def chunked(fn) -> list:
        # The chunked rule's launches and the prefix scans a cumulated decay would add beside them.
        return [call for call in _rime_calls(fn, shapes)
                if call.name.startswith(("recurrence_chunk", "chunked_prefix_scan"))]

    def holds(tape: str) -> None:
        assert {call.name for call in chunked(loss)} == FORWARD_LAUNCHES
        calls = chunked(held)
        assert {call.name for call in calls} == FORWARD_LAUNCHES | BACKWARD_LAUNCHES, calls
        # Each chunk's states and adjoints `[B, Hv, NC, Dk, Dv]`, the only five-axis arrays they take.
        taped = {kind for call in calls for side in call.signature for shape, kind in side if len(shape) == 5}
        assert taped == {tape}, taped

    fast = "f32" if form in WHOLE_FORMS else "bf16"
    holds(fast)
    assert not chunked(trained)
    with generation.chosen(ssd="rime", gated_delta_rule="rime"):
        holds(fast)
        with pytest.raises(KernelRefused) as refused:
            chunked(trained)
    assert refused.value.first.code == "gradient", refused.value
    with generation.run_precision(Numerics(forms="accurate")):
        assert not chunked(trained)
        if form in SCAN_FORMS:
            holds("f32")
        else:
            assert not chunked(held)


@COMPILES_ON_CPU
def test_a_run_naming_rime_takes_a_rated_scans_forward_mode_and_is_refused_its_reverse():
    """Mamba-2's bf16 scan (`mamba2.chunk_ssd`) for an H100 under a run naming Rime's linear rule
    (`ssd="rime"`), every operand moving (row 21380): forward mode (`jax.jvp`, `jax.linearize`) its primal
    on Rime's forward launches and its tangent the portable math's, no backward launch of Rime's among them;
    reverse mode, which takes the decay's gradient Rime's launches give wrong
    (`recurrence_chunk._trains_decay`, ledger 21335), refused where its pullback runs."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.mixers.mamba2 import chunk_ssd

    def scan(*operands):
        return chunk_ssd(*operands, chunk_size=64)[0].astype(jnp.float32)

    def pushed(*operands):
        return jax.jvp(scan, operands, operands)

    def linearized(*operands):
        out, tangent = jax.linearize(scan, *operands)
        return out, tangent(*operands)

    def pulled(*operands):
        out, pull = jax.vjp(scan, *operands)
        return pull(out)

    with generation.chosen(ssd="rime"):
        for mode in (pushed, linearized):
            launched = _rime_launches(mode, SCAN_SHAPES)
            assert launched >= FORWARD_LAUNCHES and not launched & BACKWARD_LAUNCHES, (mode, launched)
        with pytest.raises(KernelRefused) as refused:
            _rime_launches(pulled, SCAN_SHAPES)
    assert refused.value.first.code == "gradient", refused.value


def _compiled_selective(lowered, *, forked: bool):
    """Match the compiled launch multiset against both planned walks, including the gradient reduction."""
    import rime

    from dew.nn.kernels import assembled
    from dew.nn.kernels.lowered import reached_operations, rime_launch

    calls = kernel_calls(lowered)
    assert not [call for call in calls if call.kind == "mosaic_gpu"]
    launched = reached_operations(lowered, lambda op: op if rime_launch(op) else None)
    operations = {rime_launch(op): op for op in launched}
    entering = operations["rime.selective_scan"].results[2]
    assert operations["rime.selective_scan_bwd"].operands[7 if forked else 6] == entering
    forward, = [call for call in calls if call.kind == "rime" and call.name == "selective_scan"]
    reverse, = [call for call in calls if call.kind == "rime" and call.name == "selective_scan_bwd"]
    tokens, rates = forward.operands[0], forward.operands[2]
    kept = forward.signature[1][2]
    if forked:
        # A document names its given and held slots on the same token table in both passes.
        assert forward.operands[-1] == reverse.operands[-3] == (*tokens[:2], 2)
        assert reverse.signature[0][6] == forward.signature[0][6]
        assert kept == reverse.signature[0][7] == ((tokens[0], 1, rates[1], rates[0]), "f32")
    else:
        assert kept == reverse.signature[0][6]
    expected = []
    for backward in (False, True):
        plan = rime.codegen_emit_selective_scan_ptx(
            "sm_90a", *tokens, rates[1], biased=True, has_starts=not forked, backward=backward,
            slots_given=forward.operands[6][1] if forked else 0, slots_held=kept[0][1] if forked else 0)
        expected.extend(stage["kernel"]["symbol"] for stage in plan["launches"])
    native = [each for each in assembled.binaries(lowered.compile()) if each.kind == "rime"]
    assert sorted(binary.kernel for binary in native) == sorted(expected)
    assert all(each.frame == 0 for each in native), native


@COMPILES_ON_CPU
def test_a_mamba_layers_selective_scan_trains_on_rimes_walk():
    """Mamba-1's selective scan as its layer hands it over (bf16 `x`, B and C, a bf16 step pre-activation and
    its fp32 bias, fp32 rates and skip; 256 channels of 16 states over two rows of 128 tokens, two packed
    documents each) trained as the automatic route gives it on an H100: the scan's selector takes Rime's
    selective walk (`recurrence_selective.RIME_SELECTIVE`), its forward and backward Rime's native kernels,
    none spilling, and no template launch beside them."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import recurrence_selective
    from dew.nn.mixers.mamba import selective_scan as portable

    tokens = jax.ShapeDtypeStruct((2, 128, 256), jnp.bfloat16)
    rows = jax.ShapeDtypeStruct((2, 128, 16), jnp.bfloat16)
    rates = jax.ShapeDtypeStruct((256, 16), jnp.float32)
    channel = jax.ShapeDtypeStruct((256,), jnp.float32)
    starts = jnp.zeros((2, 128), bool).at[:, 57].set(True)

    def trained(x, pre, a, b, c, skip, bias):
        def scan(x, pre, a, b, c, skip, bias):
            return recurrence_selective.selective_scan(x, pre, a, b, c, skip, None, starts, portable=portable,
                                                       dt_bias=bias)
        outputs, pulled = jax.vjp(scan, x, pre, a, b, c, skip, bias)
        return pulled(outputs)

    lowered = lowered_for(trained, (tokens, tokens, rates, rows, rows, channel, channel), "sm90")
    _compiled_selective(lowered, forked=False)


def _staged(calls) -> list:
    return [call.signature for call in calls
            if call.kind == "rime" and call.name == "recurrence_step_staged"]

@COMPILES_ON_CPU
def test_a_gated_delta_layer_verifies_and_commits_a_wave_through_two_staged_steps():
    """The layer offers its conv, gates and norm together. A full wave takes the convolved pieces instead
    on a single token. A speculative wave verifies and folds the accepted prefixes with the conv fused."""
    from kernel_compile import lowered_for
    from test_linear_attention import fused_prefill

    from dew.nn import kv_cache
    from dew.nn.inputs import MixerCall
    from dew.nn.kernels import assembled
    from dew.nn.staged_steps import committed

    layer, prefilled = fused_prefill(16, 128, jnp.bfloat16)
    step = MixerCall(decode=True)

    def decode(variables, cache, token):
        return layer.apply({**variables, "cache": cache}, token, step, mutable=["cache"])

    def accepted(variables, cache, proposed, kept):
        with kv_cache.staged():
            tokens, left = layer.apply({**variables, "cache": cache}, proposed, step,
                                       mutable=["cache", kv_cache.STAGED])
        return tokens, committed(cache, left["cache"], left[kv_cache.STAGED], kept)

    def wave(batch, length):
        hidden = jax.ShapeDtypeStruct((batch, 5, layer.emb_features), jnp.bfloat16)
        variables, cache = jax.eval_shape(prefilled, jax.random.key(0), hidden)
        return variables, cache, hidden.update(shape=(batch, length, layer.emb_features))

    for batch in (1, 32):
        variables, cache, next_token = wave(batch, 1)
        lowered = lowered_for(decode, (variables, cache, next_token), "sm103")
        ((reads, writes),) = _staged(kernel_calls(lowered))
        assert cache["recurrent_state"].shape in {shape for shape, _ in writes}
        mixed = ((batch, 1, layer.conv_features), "bf16")
        if batch == 1:
            assert mixed in reads
        else:
            assert mixed not in reads
            assert (batch, 1, layer.num_v_heads, layer.head_v_dim) in {shape for shape, _ in reads}
        steps = [binary for binary in assembled.binaries(lowered.compile())
                 if binary.kind == "rime" and "rec_staged" in binary.kernel]
        assert steps and all(binary.frame == 0 for binary in steps)

    # Verify a real wave and commit a different accepted prefix on each
    # row. Only verification reads the output gate and returns token values.
    rows = 2
    variables, cache, proposed = wave(rows, 3)
    prefixes = jax.ShapeDtypeStruct((rows,), jnp.int32)
    lowered = lowered_for(accepted, (variables, cache, proposed, prefixes), "sm103")
    pair = _staged(kernel_calls(lowered))
    gate = ((rows, 3, layer.num_v_heads, layer.head_v_dim), "bf16")
    assert sorted(gate in writes for _, writes in pair) == [False, True], pair
    for reads, writes in pair:
        assert (gate in reads) == (((layer.head_v_dim,), "f32") in reads) == (gate in writes)
        assert {cache[name].shape for name in ("conv_state", "recurrent_state")} <= {
            shape for shape, _ in writes}
    native = [binary for binary in assembled.binaries(lowered.compile())
              if binary.kind == "rime" and "rec_staged" in binary.kernel]
    assert len(native) == 2 and all(binary.frame == 0 for binary in native), native


@COMPILES_ON_CPU
def test_a_fused_decode_token_steps_in_rimes_staged_launch_and_so_do_a_verify_and_a_fold():
    """A gated delta net's fused decode token (`_fused_decode_operands`), lowered for an sm103, steps in one
    `rime.recurrence_step_staged` launch of that token, its gates, conv, update and gated norm in it, its
    state written once (a token's last its only), as a staged call keeping each token's state steps its
    three (`recurrence._rime_staged`), each compiled to
    Rime's native kernel, unspilled, and to no other GPU launch: its gates formed from their pre-activations
    in it (row 19765: formed before it, they took launches of their own). A staged call keeping its last
    state alone (a verify's, `last`) steps its tokens in Rime's launch too, its state and history written
    once (`last_only`), and a commit's fold of them writes no output (`has_output`), each to no other GPU
    launch (rows 19786, 19792)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled, recurrence

    def launches(compiled) -> list[str]:
        """Each GPU launch the compiled program's entry makes: every instruction of its entry computation but
        those that run nothing (its parameters, constants, tuples and their elements, bitcasts)."""
        quiet = {"parameter", "constant", "tuple", "get-tuple-element", "bitcast"}
        return [f"{each.opcode} {each.name}" for module in hlo.compiled_modules(compiled)
                for each in hlo.instructions(module) if each.entry and each.opcode not in quiet]

    hooks, token = _fused_decode_operands(None)
    _, call = _fused_decode_operands(3)
    rows, channels = token.token.shape
    for stepped, operands, count, state in (
            (lambda o: recurrence.step(hooks, o, dtype=jnp.bfloat16), token, 1, token.state.shape),
            (lambda o: recurrence.steps(hooks, o, dtype=jnp.bfloat16), call, 3, (3, *token.state.shape))):
        lowered = lowered_for(stepped, (operands,), "sm103")
        calls = kernel_calls(lowered)
        ((reads, writes),) = _staged(calls)
        assert ((rows, count, channels), "bf16") in reads, reads
        assert state in {shape for shape, _ in writes}, writes
        assert not [each for each in calls if each.kind == "mosaic_gpu"], calls
        compiled = lowered.compile()
        native = [each for each in assembled.binaries(compiled)
                  if each.kind == "rime" and "rec_staged" in each.kernel]
        assert native and all(each.frame == 0 for each in native), native
        assert len(launched := launches(compiled)) == 1, launched

    for outputs in (True, False):
        def kept(o, outputs=outputs):
            return recurrence.steps(hooks, o, dtype=jnp.bfloat16, last=True, outputs=outputs)

        lowered = lowered_for(kept, (call,), "sm103")
        calls = kernel_calls(lowered)
        ((reads, writes),) = _staged(calls)
        assert (call.state.shape, "f32") in writes and (call.held.shape, "bf16") in writes
        # Only verification needs the norm gate and scale, and writes
        # a token output. A fold commits just the two live cache leaves.
        gate, scale = (call.z.shape, "bf16"), (call.weight.shape, "f32")
        assert (gate in writes) == outputs, writes
        assert (gate in reads) == (scale in reads) == outputs, reads
        assert not [each for each in calls if each.kind == "mosaic_gpu"], calls
        assert len(launched := launches(lowered.compile())) == 1, launched

    # Mamba-2's fused token (`mixers.mamba2.FUSED` with its gates): its conv of x, B and C with their bias,
    # its step `dt` in fp32 through the softplus to an open upper limit, the step its write gate without the
    # delta rule (`Hooks.gated_write`), the skip: the one staged launch and no other.
    from dew.nn.mixers.mamba2 import FUSED

    mamba2 = dataclasses.replace(FUSED, gates=recurrence.Gates(write='step', limit=(0.0, float('inf'))))
    rows, heads, head_dim, size = 2, 4, 64, 128
    channels = heads * head_dim + 2 * size

    def shaped(shape, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype)

    token = recurrence.Step(
        shaped((rows, heads, size, head_dim), jnp.float32), token=shaped((rows, channels)),
        held=shaped((rows, 3, channels)), taps=shaped((channels, 4), jnp.float32),
        conv_bias=shaped((channels,), jnp.float32), gate=shaped((rows, heads), jnp.float32),
        log_a=shaped((heads,), jnp.float32), bias=shaped((heads,), jnp.float32),
        skip=shaped((heads,), jnp.float32))
    lowered = lowered_for(lambda o: recurrence.step(mamba2, o, dtype=jnp.bfloat16), (token,), "sm103")
    assert _staged(kernel_calls(lowered)), kernel_calls(lowered)
    assert len(launched := launches(lowered.compile())) == 1, launched


@COMPILES_ON_CPU
def test_a_decode_token_between_its_layers_conv_and_norm_steps_on_rime_whatever_its_states_dtype():
    """A gated delta net's decode token between its own conv and norm (`linear.decode_step` under `STEP`),
    lowered for an sm103 over two rows of two value heads 128 wide: in Rime's staged step of the one token
    (`recurrence.rime_staged_declined`), forming its gates whatever its state's dtype (row 19765:
    `rime.recurrence_step` took an fp32 state's gates formed in launches of their own), compiled to its
    native kernel. Mixed streams step in the value's and state's working dtype, fp32. The output has
    the value's dtype for both bf16 queries and keys beside
    fp32 values, which the selector priced from the values alone and the staged step then refused, and fp32
    queries and keys beside bf16 values."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled
    from dew.nn.linear import STEP, decode_step

    rows, heads, width = 2, 2, 128

    def shaped(shape, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype)

    f32, bf16 = jnp.float32, jnp.bfloat16
    for held, keyed, valued in ((f32, f32, f32), (bf16, f32, f32), (bf16, bf16, f32), (bf16, f32, bf16)):
        def token(state, query, key, value, g, beta):
            return decode_step(STEP, state, query, key, value, g, beta, None)

        vectors = [shaped((rows, heads, width), dtype) for dtype in (keyed, keyed, valued)]
        gates = [shaped((rows, heads)) for _ in range(2)]
        operands = (shaped((rows, heads, width, width), held), *vectors, *gates)
        lowered = lowered_for(token, operands, "sm103")
        assert lowered.out_info[0].dtype == valued, lowered.out_info
        calls = kernel_calls(lowered)
        assert [each.name for each in calls if each.kind == "rime"] == ["recurrence_step_staged"], calls
        assert not [each for each in calls if each.kind == "mosaic_gpu"], calls
        native = [each for each in assembled.binaries(lowered.compile()) if each.kind == "rime"]
        assert native and all(each.frame == 0 for each in native), native


@COMPILES_ON_CPU
@pytest.mark.parametrize("kind", ["diagonal", "selective"])
def test_a_channel_walk_plans_its_spans_on_the_devices_own_multiprocessors(kind):
    """An H100 of 114 multiprocessors (a PCIe part's), not the catalog H100's 132 (rows 19951, 20161): the
    public diagonal scan (`dew.nn.kernels.diagonal.diagonal_scan`) and Mamba's selective scan
    (`recurrence_selective.selective_scan`), each its forward and its gradient lowered for that device, emit
    Rime's walk (`rime.diagonal_scan`, `rime.selective_scan` and their backwards) at the span Rime's plan
    derives on the device's own multiprocessors (`rows_dispatch.ChannelWalk.span`), another
    than the catalog part's at this shape, which XLA's lowering of the composites plans on the same device."""
    from dew.nn.kernels import diagonal, generation, recurrence_selective
    from dew.nn.mixers.mamba import selective_scan as portable

    rows, length, channels, states = 1, 65536, 256, 16
    mesh = jax.sharding.Mesh(np.asarray(generation.compile_only_gpus("sm90", 1)), ("data",))
    whole = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    def shaped(*shape, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=whole)

    bf16, fp32 = jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32)
    if kind == "diagonal":
        operands = (shaped(rows, length, channels), shaped(rows, length, channels, dtype=jnp.float32))
        case = diagonal.ChannelCase(varying=False, shape=(rows, length, channels), dtype=bf16,
                                     gate_dtype=fp32, group=1, starts=False)

        def scanned(*operands):
            return diagonal.diagonal_scan(*operands)[0]
    else:
        laid, channel = shaped(rows, length, states), shaped(channels, dtype=jnp.float32)
        tokens = shaped(rows, length, channels)
        operands = (tokens, tokens, shaped(channels, states, dtype=jnp.float32), laid, laid, channel)
        case = recurrence_selective.SelectiveCase(
            varying=False, shape=(rows, length, channels), dtype=bf16, step_dtype=bf16, rows_dtype=bf16,
            states=states, biased=False, starts=False, slots=None, fast=True)

        def scanned(*operands):
            return recurrence_selective.selective_scan(*operands, None, None, portable=portable)[0]

    def trained(*operands):
        return jax.grad(lambda *operands: jnp.sum(scanned(*operands).astype(jnp.float32)),
                        argnums=tuple(range(len(operands))))(*operands)

    with generation.assumed(generation.gpu_target("sm90").replace(multiprocessors=114)), jax.set_mesh(mesh):
        lowered = jax.jit(trained).trace(*operands).lower()
        walk = case.walk("sm_90a")
    assert walk is not None and walk.facts[0] == 114
    device = walk.span()
    catalog = dataclasses.replace(walk, facts=(0, 0)).span()
    assert device != catalog
    calls = [call for call in kernel_calls(lowered) if call.kind == "rime"]
    forward, = [call for call in calls if call.name == f"{kind}_scan"]
    reverse, = [call for call in calls if call.name == f"{kind}_scan_bwd"]
    entering = forward.signature[1][2]
    state = (channels,) if kind == "diagonal" else (channels, states)
    assert entering == ((rows, -(-length // device), *state), "f32")
    assert reverse.signature[0][len(operands)] == entering


@COMPILES_ON_CPU
def test_a_forked_mamba_scan_trains_on_rimes_forked_walk():
    """Train a Mamba-1 scan with three documents per row, two given states and a slot for the state a
    document leaves behind. The H100 program reads the fork table at run time. Both directions use
    Rime's native channel walk without spilling."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import recurrence_selective
    from dew.nn.mixers.mamba import selective_scan as portable

    tokens = jax.ShapeDtypeStruct((2, 128, 256), jnp.bfloat16)
    rows = jax.ShapeDtypeStruct((2, 128, 16), jnp.bfloat16)
    rates = jax.ShapeDtypeStruct((256, 16), jnp.float32)
    channel = jax.ShapeDtypeStruct((256,), jnp.float32)
    given = jax.ShapeDtypeStruct((2, 2, 256, 16), jnp.float32)
    boundaries = jax.ShapeDtypeStruct((2, 128), jnp.bool_)
    slots = jax.ShapeDtypeStruct((2, 3), jnp.int32)

    def trained(x, pre, a, b, c, skip, bias, state, starts, loads, stores):
        def scan(x, pre, a, b, c, skip, bias, state):
            return recurrence_selective.selective_scan(x, pre, a, b, c, skip, state, starts,
                                                       portable=portable, loads=loads, stores=stores, held=1,
                                                       dt_bias=bias)
        outputs, pulled = jax.vjp(scan, x, pre, a, b, c, skip, bias, state)
        return pulled(outputs)

    operands = (tokens, tokens, rates, rows, rows, channel, channel, given, boundaries, slots, slots)
    _compiled_selective(lowered_for(trained, operands, "sm90"), forked=True)


@pytest.mark.parametrize("kernel", ["rime", "xla"])
def test_a_wkv4_walk_taken_up_from_its_carry_goes_on_as_the_whole_walk(kernel):
    """RWKV4 from fla's empty carry (three parts) over two near ties, each frame's key decided by rounded
    comparisons in turn as Rime's walk decides it, whole or split after the fourth token, the second call
    taking up the first's carry (four parts). Half the channels at a decay of -1: two tokens from its key
    (0.125 + 5 * 2^-26) the frame stays that key's against a key of -1.875, as one rounding of
    `fma(age, decay, key)` gives it and two would not. The other half at a decay of -5u/8 (u = 2^-24) over
    keys 1, 1 - u and 1 - 2u: each key ties the frame it meets and takes it, where a tree of spans weighing 1
    against the last two's winner, paired, keeps 1. Both end as the whole walk does: the frame's key and age,
    its numerator, denominator and outputs bit for bit, every gradient as its terms summed in another order
    give it, the last frame's cotangent reaching the key that won it. On Rime's walk (its composites'
    meaning off a GPU) and on the portable route."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.rwkv4 import wkv4

    channels, half, u = 128, 64, 2.0**-24
    keys = np.zeros((1, 6, channels), np.float32)
    near = np.uint32(0x3E000005).view(np.float32)
    keys[0, 2:, :half] = np.asarray([near, -2.0, -1.875, -100.0], np.float32)[:, None]
    keys[0, :, half:] = np.asarray([-100.0, -100.0, 1.0, 1.0 - u, 1.0 - 2 * u, -100.0], np.float32)[:, None]
    values = np.linspace(-1.0, 1.0, keys.size, dtype=np.float32).reshape(keys.shape)
    time_decay = np.zeros((channels,), np.float32)
    time_decay[half:] = np.log(5 * u / 8)
    empty = jnp.asarray(np.broadcast_to(np.float32([0.0, 0.0, -np.inf])[:, None], (1, 3, channels)))
    # No bonus.
    operands = (jnp.asarray(time_decay), jnp.zeros((channels,), jnp.float32), jnp.asarray(keys),
                jnp.asarray(values))

    def whole(time_decay, time_first, key, value):
        with generation.assumed("sm90"), generation.chosen(wkv4=kernel):
            return wkv4(time_decay, time_first, key, value, empty)

    def split(time_decay, time_first, key, value):
        with generation.assumed("sm90"), generation.chosen(wkv4=kernel):
            head, carry = wkv4(time_decay, time_first, key[:, :4], value[:, :4], empty)
            tail, final = wkv4(time_decay, time_first, key[:, 4:], value[:, 4:], carry)
        return jnp.concatenate([head, tail], axis=1), final

    def read(walk):
        def loss(*operands):
            out, final = walk(*operands)
            return jnp.sum(out) + jnp.sum(final[:, :3] * jnp.arange(1.0, 4.0)[:, None])
        return jax.jit(jax.grad(loss, argnums=(0, 1, 2, 3)))

    def frame_key(walk):
        return jax.jit(jax.grad(lambda key: jnp.sum(walk(*operands[:2], key, operands[3])[1][:, 2])))

    # The first half's frame is the third token's key three tokens on, the second half's the fifth's one on.
    won = np.where(np.arange(channels) < half, 2, 4)
    (out, final), (taken_up, carried) = jax.jit(whole)(*operands), jax.jit(split)(*operands)
    for carry in (final, carried):
        np.testing.assert_array_equal(carry[0, 2], keys[0, won, np.arange(channels)])
        np.testing.assert_array_equal(rime_walks.wkv4_ages(carry)[0], 5 - won)
    np.testing.assert_array_equal(carried[:, :2], final[:, :2])
    np.testing.assert_array_equal(taken_up, out)
    # Taken up from its carry, a gradient sums the whole walk's terms in another order: the frame's and its
    # key's cotangents join at the split, and the decay's and bonus's totals add up per call. Two float32
    # reductions of at most a term per token and carry part (`reduction_bound`), a row held to its magnitude.
    apart = float(reduction_bound(1.0, keys.shape[1] * 4))
    names = ("decay", "bonus", "key", "value")
    for name, got, want in zip(names, read(split)(*operands), read(whole)(*operands), strict=True):
        assert_rows_near(got, want, f"{kernel} {name}", scaled=apart)
    frames = np.broadcast_to(np.arange(6)[:, None] == won, keys.shape).astype(np.float32)
    for walk in (whole, split):
        np.testing.assert_array_equal(frame_key(walk)(operands[2]), frames)


@COMPILES_ON_CPU
def test_a_normalized_walk_replays_turns_of_mixed_storage_keys_and_values():
    """A packed RWKV4 step with bf16 keys and fp32 values from a carry of four fp32 parts, which it returns,
    checkpointed every turn, the last partial one too, and trains from those checkpoints back to its own."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import assembled
    from dew.nn.kernels.rwkv4 import wkv4

    channels, length = 128, 301
    channel = jax.ShapeDtypeStruct((channels,), jnp.float32)
    keys = jax.ShapeDtypeStruct((2, length, channels), jnp.bfloat16)
    values = jax.ShapeDtypeStruct(keys.shape, jnp.float32)
    state = jax.ShapeDtypeStruct((2, 4, channels), jnp.float32)
    starts = jax.ShapeDtypeStruct((2, length), jnp.bool_)

    def trained(*inputs):
        outputs, pull = jax.vjp(lambda *args: wkv4(*args, inputs[-1]), *inputs[:-1])
        return outputs, pull(outputs)

    lowered = lowered_for(trained, (channel, channel, keys, values, state, starts), "sm90")
    calls = [call for call in kernel_calls(lowered) if call.kind == 'rime']
    forward, = [call for call in calls if call.name == 'wkv4']
    reverse, = [call for call in calls if call.name == 'wkv4_bwd']
    (rows, turns, components, width), dtype = forward.signature[1][2]
    # Each turn's checkpoint a carry (`rime_walks.wkv4_carry`), as the final one and the entering one's
    # cotangent are.
    assert (rows, components, width, dtype) == (state.shape[0], 4, channels, 'f32')
    assert 1 < turns < length
    assert forward.signature[1][1] == reverse.signature[1][4] == (state.shape, 'f32')
    assert reverse.signature[0][4] == forward.signature[1][2]
    binaries = [binary for binary in assembled.binaries(lowered.compile()) if binary.kind == 'rime']
    assert len(binaries) == 2 and all(binary.frame == 0 for binary in binaries), binaries


@COMPILES_ON_CPU
@pytest.mark.parametrize('kind', ['wkv4', 'diagonal_scan'])
def test_channel_walks_train_without_gathering_the_tensor_axis(kind):
    """Two H100s each own half the channels, including each decay group and its adjoint."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.nn.kernels.diagonal import diagonal_scan
    from dew.nn.kernels.rwkv4 import recurrent_wkv4, wkv4
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    mesh = Mesh(generation.compile_only_gpus('sm90', 2), ('tensor',), axis_types=(AxisType.Explicit,))

    def split(*shape, dtype=jnp.float32):
        spec = P(*(None,) * (len(shape) - 1), 'tensor')
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec))

    rows, length, width = 8, 2048, 2048
    tokens = split(rows, length, width, dtype=jnp.bfloat16)
    if kind == 'wkv4':
        scan = wkv4
        operands = (split(width), split(width), tokens, tokens, split(rows, 3, width))
    else:
        scan = diagonal_scan
        operands = (tokens, split(rows, length, width // 128), split(rows, width))

    def trained(*inputs):
        outputs, pull = jax.vjp(scan, *inputs)
        return outputs, pull(outputs)

    with (jax.set_mesh(mesh), generation.assumed('sm90'),
          nn.logical_axis_rules((('activation_heads', 'tensor'),))):
        lowered = jax.jit(trained).trace(*operands).lower()
        compiled = lowered.compile()
        if kind == 'wkv4':
            # The walk's meaning a token at a time, each part of its carry split as its state is.
            _, final = jax.jit(recurrent_wkv4).trace(*operands).out_info
            assert final.sharding.spec == operands[-1].sharding.spec
    calls = [call for call in kernel_calls(lowered) if call.kind == 'rime']
    for name in (kind, f'{kind}_bwd'):
        call, = [each for each in calls if each.name == name]
        assert call.operands[0] == (rows, length, width // 2)
        assert call.operands[1][-1] == operands[-2].shape[-1] // 2
    assert not [op for op in hlo_instructions(compiled).values() if collective(op.op) == 'all-gather']


@COMPILES_ON_CPU
@pytest.mark.parametrize("ambient", [True, False], ids=["on-its-mesh", "off-any-mesh"])
@pytest.mark.parametrize("split", ["values", "documents"])
def test_the_native_wkv4_walk_runs_the_rows_its_operands_split_on_each_device(split, ambient):
    """RWKV4 on Rime's walk over two compile-only H100s whose Explicit axis splits only the values', or only
    the packed documents', rows beside whole keys, called on their mesh or off any: the walk's one plan
    (`diagonal.channel_plan`), on its operands' own mesh (`diagonal.on_operands_mesh`), splits its rows as
    they do, so each device's launch walks its own rows, as the portable walk keeps them (row 21118: the
    rule table's plan alone kept every row on every device, gathering the split operand)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.nn.kernels.rwkv4 import wkv4

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("parts",), axis_types=(AxisType.Explicit,))

    def placed(*shape, split=False, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, P("parts") if split else P()))

    rows, length, width = 8, 256, 128
    starts = placed(rows, length, split=split == "documents", dtype=jnp.bool_)
    operands = (placed(width), placed(width), placed(rows, length, width),
                placed(rows, length, width, split=split == "values"))
    with (jax.set_mesh(mesh) if ambient else contextlib.nullcontext(), generation.assumed("sm90"),
          generation.chosen(wkv4="rime")):
        lowered = jax.jit(lambda starts, *operands: wkv4(*operands, starts=starts)).trace(
            starts, *operands).lower()
    call, = [each for each in kernel_calls(lowered) if each.kind == "rime" and each.name == "wkv4"]
    assert call.operands[0] == (rows // 2, length, width), call.operands


def _paired_tangent(walk, count: int):
    """`walk(starts, *operands)`'s jvp at its `count` operands, each beside its tangent, its documents
    (`starts`) no input of a derivative."""
    def tangent(starts, *pairs):
        return jax.jvp(functools.partial(walk, starts), pairs[:count], pairs[count:])

    return tangent


@pytest.mark.parametrize("split", ["whole", "values", "documents"])
@pytest.mark.parametrize("kind", ["wkv4", "diagonal_scan"])
def test_a_channel_walks_routes_type_their_results_alike(kind, split):
    """A channel walk on Rime's walk and on the portable route over two compile-only H100s, its operands whole
    beside a rule splitting their channels over an Explicit axis, or its values or packed documents alone
    split by rows: both routes read the walk's one plan (`diagonal.channel_plan`), so its forward's and its
    jvp's results are typed alike, as the portable tangent of the walk's product reads the portable route's
    types for the native's (`recurrence_chunk._per_product`; row 21118: the portable route rediscovered its
    placement and left whole what the native split)."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import spec_partitions
    from dew.nn.kernels import generation
    from dew.nn.kernels.diagonal import diagonal_scan
    from dew.nn.kernels.rwkv4 import wkv4

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("parts",), axis_types=(AxisType.Explicit,))

    def placed(*shape, split=False, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, P("parts") if split else P()))

    rows, length, width = 4, 64, 256
    starts = placed(rows, length, split=split == "documents", dtype=jnp.bool_)
    tokens = placed(rows, length, width), placed(rows, length, width, split=split == "values")
    if kind == "wkv4":
        operands = (placed(width), placed(width), *tokens)

        def walk(starts, *operands):
            return wkv4(*operands, starts=starts)
    else:
        operands = tokens[1], placed(rows, length, width)

        def walk(starts, *operands):
            return diagonal_scan(*operands, starts=starts)

    tangent = _paired_tangent(walk, len(operands))

    def typed(route: str) -> list[tuple]:
        rules = (("activation_heads", "parts"),) if split == "whole" else ()
        with (jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(**{kind: route}),
              nn.logical_axis_rules(rules)):
            infos = jax.tree.leaves([jax.jit(walk).trace(starts, *operands).out_info,
                                     jax.jit(tangent).trace(starts, *operands, *operands).out_info])
        return [spec_partitions(info.sharding.spec, len(info.shape)) for info in infos]

    assert typed("rime") == typed("xla")


@COMPILES_ON_CPU
@pytest.mark.parametrize("kind", ["wkv4", "diagonal_scan"])
def test_a_portable_channel_walk_moves_its_carry_onto_its_plan_rather_than_gather_its_rows(kind):
    """A channel walk on the portable route over four compile-only H100s, its tokens' rows split by an
    Explicit `rows` axis and its given carry's by `cache`, the rule table placing rows on `rows`: the plan
    (`diagonal.channel_plan`) resolves the conflict to `rows`, the carry moves onto it before the walk, so
    no device gathers the tokens' rows to walk them all, and the final comes back placed as the carry was
    given (row 21118: the walk took the carry as given, its rows conflicting, and ran every row on every
    device)."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import spec_partitions
    from dew.nn.kernels import generation
    from dew.nn.kernels.diagonal import diagonal_scan
    from dew.nn.kernels.rwkv4 import wkv4
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    devices = np.asarray(generation.compile_only_gpus("sm90", 4)).reshape(2, 2)
    mesh = Mesh(devices, ("rows", "cache"), axis_types=(AxisType.Explicit,) * 2)

    def placed(*shape, spec=None):
        return jax.ShapeDtypeStruct(shape, jnp.float32, sharding=NamedSharding(mesh, spec or P()))

    rows, length, width = 4, 64, 256
    tokens = placed(rows, length, width, spec=P("rows"))
    if kind == "wkv4":
        walk, operands = wkv4, (placed(width), placed(width), tokens, tokens,
                                placed(rows, 3, width, spec=P("cache")))
    else:
        walk, operands = diagonal_scan, (tokens, tokens, placed(rows, width, spec=P("cache")))
    with (jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(**{kind: "xla"}),
          nn.logical_axis_rules((("activation_batch", "rows"),))):
        traced = jax.jit(walk).trace(*operands)
        compiled = traced.lower().compile()
    gathered = [op for op in hlo_instructions(compiled).values() if collective(op.op) == "all-gather"
                and any(shape[:2] == (rows, length) for shape in op.shapes)]
    assert not gathered, gathered
    _, final = traced.out_info
    assert spec_partitions(final.sharding.spec, len(final.shape))[0] == "cache", final.sharding


def test_the_portable_wkv4_walk_scans_each_devices_own_rows():
    """RWKV4 on its portable route over values an Explicit `parts` axis splits by rows: the walk's operands
    are placed once, at the channel walk's boundary (`rwkv4._walked`), and the recurrence scans each device's
    own rows (row 21146: the meaning placed its operands again and scanned every row)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.nn.kernels.rwkv4 import wkv4
    from dew.nn.programs import equations

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("parts",), axis_types=(AxisType.Explicit,))

    def placed(*shape, split=False):
        sharding = NamedSharding(mesh, P("parts") if split else P())
        return jax.ShapeDtypeStruct(shape, jnp.float32, sharding=sharding)

    rows, length, width = 4, 16, 128
    operands = (placed(width), placed(width), placed(rows, length, width),
                placed(rows, length, width, split=True))
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(wkv4="xla"):
        closed = jax.make_jaxpr(wkv4)(*operands)
    scans = [eqn for eqn in equations(closed.jaxpr) if eqn.primitive.name == "scan"]
    # A scan's operands are its constants', carry's and scanned slices' (its flat tree, `ft_in`).
    carried = {var.aval.shape[0] for eqn in scans
               for var in eqn.params["ft_in"].update(eqn.invars).unpack()[1]}
    assert scans and carried == {rows // 2}, carried


def test_the_portable_diagonal_walk_cuts_its_chunks_from_each_devices_channels():
    """HGRN's diagonal walk on the portable math over 192 channels an Explicit `tensor` axis splits over two
    compile-only H100s: the walk runs inside its channel map, its chunks' heads cut from each device's 96
    channels, so the walk and its jvp trace, their results split as the channels are (row 21142: the portable
    math cut every channel into three heads of 64, which two devices cannot split)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import spec_partitions
    from dew.nn.kernels import generation
    from dew.nn.kernels.diagonal import diagonal_scan

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("tensor",), axis_types=(AxisType.Explicit,))
    split = NamedSharding(mesh, P(None, None, "tensor"))
    operands = (jax.ShapeDtypeStruct((2, 64, 192), jnp.bfloat16, sharding=split),
                jax.ShapeDtypeStruct((2, 64, 192), jnp.float32, sharding=split))

    def tangent(*pairs):
        return jax.jvp(diagonal_scan, pairs[:2], pairs[2:])

    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(diagonal_scan="xla"):
        infos = jax.tree.leaves([jax.jit(diagonal_scan).trace(*operands).out_info,
                                 jax.jit(tangent).trace(*operands, *operands).out_info])
    # The scan's outputs and final state, its jvp's primals and tangents: each by its channels.
    assert [spec_partitions(info.sharding.spec, len(info.shape))[-1] for info in infos] == ["tensor"] * 6


@COMPILES_ON_CPU
@pytest.mark.parametrize("kind", ["wkv4", "diagonal_scan"])
def test_a_portable_channel_walk_leaves_an_auto_axis_rows_to_the_partitioner(kind):
    """A channel walk on the portable route, jitted with its tokens' rows split over an Auto `dp` axis no rule
    names on two compile-only H100s: the walk maps only the axes its plan or an Explicit axis places it on,
    none here, so the partitioner splits the walk as it splits the call and no device gathers the rows to walk
    them all (the review of row 21146: mapped over every axis, it walked every row on every device)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn.kernels import generation
    from dew.nn.kernels.diagonal import diagonal_scan
    from dew.nn.kernels.rwkv4 import wkv4
    from dew.telemetry.instrumentation import hlo_instructions
    from dew.telemetry.trace import collective

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("dp",), axis_types=(AxisType.Auto,))
    rows, length, width = 4, 64, 256
    split, whole = NamedSharding(mesh, P("dp")), NamedSharding(mesh, P())
    tokens = jax.ShapeDtypeStruct((rows, length, width), jnp.float32)
    if kind == "wkv4":
        rates = jax.ShapeDtypeStruct((width,), jnp.float32)
        walk, operands, placements = wkv4, (rates, rates, tokens, tokens), (whole, whole, split, split)
    else:
        walk, operands, placements = diagonal_scan, (tokens, tokens), (split, split)
    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(**{kind: "xla"}):
        compiled = jax.jit(walk, in_shardings=placements, out_shardings=(split, split)).lower(
            *operands).compile()
    gathered = [op for op in hlo_instructions(compiled).values() if collective(op.op) == "all-gather"
                and any(shape[:2] == (rows, length) for shape in op.shapes)]
    assert not gathered, gathered


@COMPILES_ON_CPU
@pytest.mark.parametrize("split", ["documents", "inputs", "B off any mesh"])
def test_the_selective_walk_runs_the_rows_its_operands_split_on_each_device(split):
    """Mamba's selective walk over two compile-only H100s whose Explicit `parts` axis splits only its packed
    documents', only its inputs', or, called off any mesh, only B's rows: the walk's one plan, on its
    operands' own mesh (`recurrence_selective._named`), maps each device's rows on Rime's walk, and both
    routes type their forward's and jvp's results alike (row 21144: the rule table's map alone gathered the
    split rows and walked every row on every device)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import spec_partitions
    from dew.nn.kernels import generation, recurrence_selective
    from dew.nn.mixers.mamba import selective_scan as portable

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("parts",), axis_types=(AxisType.Explicit,))

    off = split[0] == "B"

    def placed(*shape, split=False, dtype=jnp.bfloat16):
        # Off any mesh, the operands B's split leaves whole carry no mesh, so B alone names it.
        sharding = NamedSharding(mesh, P("parts")) if split else None if off else NamedSharding(mesh, P())
        return jax.ShapeDtypeStruct(shape, dtype, sharding=sharding)

    def ambient():
        return contextlib.nullcontext() if off else jax.set_mesh(mesh)

    rows, length, channels, states = 4, 64, 256, 16
    starts = placed(rows, length, split=split == "documents", dtype=jnp.bool_)
    operands = (placed(rows, length, channels, split=split == "inputs"), placed(rows, length, channels),
                placed(channels, states, dtype=jnp.float32), placed(rows, length, states, split=off),
                placed(rows, length, states), placed(channels, dtype=jnp.float32))

    def walk(starts, *operands):
        return recurrence_selective.selective_scan(*operands, None, starts, portable=portable)

    tangent = _paired_tangent(walk, len(operands))

    def typed(route: str) -> list[tuple]:
        with ambient(), generation.assumed("sm90"), generation.chosen(selective_scan=route):
            infos = jax.tree.leaves([jax.jit(walk).trace(starts, *operands).out_info,
                                     jax.jit(tangent).trace(starts, *operands, *operands).out_info])
        return [spec_partitions(info.sharding.spec, len(info.shape)) for info in infos]

    assert typed("rime") == typed("xla")
    with ambient(), generation.assumed("sm90"), generation.chosen(selective_scan="rime"):
        lowered = jax.jit(walk).trace(starts, *operands).lower()
    call, = [each for each in kernel_calls(lowered) if each.kind == "rime" and each.name == "selective_scan"]
    assert call.operands[0] == (rows // 2, length, channels), call.operands


@pytest.mark.parametrize("given", [False, True], ids=["fresh", "given"])
@pytest.mark.parametrize("split", ["tokens", "values", "documents", "time"])
def test_the_portable_wkv4_walk_carries_rows_an_explicit_axis_splits(split, given):
    """RWKV4 on its portable route (`wkv4="xla"`) over operands an Explicit axis splits by rows (its keys and
    values, its values alone beside whole keys, its packed documents alone, or its values beside keys it
    splits by time), from no carry or from fla's whole one: what a token's step reads is placed alike, its
    time whole, so the walk and its pullback trace (row 21104: a fresh carry entered whole and left split,
    which JAX's scan refused), a fresh carry comes back split by the rows and a given one placed as it was
    given, as the native walk's do (`diagonal.channel_walk`), and each operand's gradient placed as the
    operand."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.mesh import spec_partitions
    from dew.nn.kernels import generation
    from dew.nn.kernels.rwkv4 import wkv4

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("parts",), axis_types=(AxisType.Explicit,))

    def placed(*shape, spec=None, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, spec or P()))

    def entries(info) -> tuple:
        return spec_partitions(info.sharding.spec, len(info.shape))

    rows, length, width = 4, 16, 128
    keys = {"tokens": P("parts"), "time": P(None, "parts")}.get(split)
    starts = placed(rows, length, spec=P("parts") if split == "documents" else None, dtype=jnp.bool_)
    operands = (placed(width), placed(width), placed(rows, length, width, spec=keys),
                placed(rows, length, width, spec=None if split == "documents" else P("parts")),
                *((placed(rows, 3, width),) if given else ()))

    def pulled(starts, *operands):
        (out, final), pull = jax.vjp(lambda *operands: wkv4(*operands, starts=starts), *operands)
        return final, pull((out, final))

    with jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(wkv4="xla"):
        final, gradients = jax.jit(pulled).trace(starts, *operands).out_info
    assert entries(final) == (None if given else "parts", None, None), final.sharding
    for gradient, operand in zip(gradients, operands, strict=True):
        assert entries(gradient) == entries(operand), (gradient.sharding, operand.sharding)


@COMPILES_ON_CPU
@pytest.mark.parametrize("kind", ["wkv4", "diagonal_scan", "selective_scan"])
def test_channel_walks_carry_the_cache_through_a_two_token_verify(kind):
    """A scan can consume its own returned state with either cache placement.
    Mamba stages the per-token states for the eventual prefix commit.
    """
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P

    from dew.nn import kv_cache
    from dew.nn.inputs import MixerCall
    from dew.nn.kernels import generation
    from dew.nn.kernels.diagonal import diagonal_scan
    from dew.nn.kernels.rwkv4 import wkv4
    from dew.nn.mixers.mamba import Mamba

    mesh = Mesh(generation.compile_only_gpus("sm90", 2), ("tensor",), axis_types=(AxisType.Explicit,))
    tokens = jax.ShapeDtypeStruct((2, 2, 256), jnp.bfloat16)
    if kind == "selective_scan":
        layer = Mamba(emb_features=256, intermediate_size=256, state_size=16, time_step_rank=8,
                      dtype=jnp.bfloat16)
        variables = jax.eval_shape(layer.init, jax.random.key(0), tokens)
        shape = (2, 256, 16)
        partition = P(None, "tensor", None)

        def run(x, state, params):
            cache = {"ssm_state": state, "conv_state": jnp.zeros((2, 3, 256), jnp.float32)}
            with kv_cache.staged():
                _, writes = layer.apply(dict(params, cache=cache), x, MixerCall(decode=True),
                                        mutable=["cache", kv_cache.STAGED])
            return writes["cache"]["ssm_state"], writes[kv_cache.STAGED]["ssm_state"]
    else:
        variables = None
        shape = (2, 4, 256) if kind == "wkv4" else (2, 256)
        partition = P(*(None,) * (len(shape) - 1), "tensor")

        def run(x, state, params):
            def step(carry, token):
                row = token[:, None]
                if kind == "wkv4":
                    rate = jnp.zeros(256, jnp.float32)
                    _, final = wkv4(rate, rate, row, row, carry)
                else:
                    _, final = diagonal_scan(row, row.astype(jnp.float32), carry)
                return final, final
            return jax.lax.scan(step, state, x.swapaxes(0, 1))

    with (jax.set_mesh(mesh), generation.assumed("sm90"), generation.chosen(**{kind: "rime"}),
          nn.logical_axis_rules((("activation_heads", "tensor"),))):
        for spec in (P(), partition):
            placement = NamedSharding(mesh, spec)
            state = jax.ShapeDtypeStruct(shape, jnp.float32, sharding=placement)
            traced = jax.jit(run).trace(tokens, state, variables)
            final, staged = traced.out_info
            assert final.sharding.spec == P(*spec, *(None,) * (len(shape) - len(spec)))
            assert staged.shape == (2, *shape)
            assert staged.sharding.spec == P(None, *final.sharding.spec)
            calls = [call for call in kernel_calls(traced.lower()) if call.name == kind]
            assert calls and all(call.operands[0][-1] == 128 for call in calls)


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize('layout', ['explicit', 'manual', 'sequence'])
def test_selective_row_gradients_round_after_the_channel_sum(layout):
    """The two halves sum to different bf16 values if either is rounded before the reduction."""
    from flax import linen as nn
    from jax.sharding import AxisType, PartitionSpec as P

    from dew.nn.kernels import generation, recurrence_selective
    from dew.nn.linear import Heads, over_sequence
    from dew.nn.mixers import mamba

    axes = ('sequence', 'tensor') if layout == 'sequence' else ('tensor',)
    mesh = jax.make_mesh((2,) * len(axes), axes, (AxisType.Explicit,) * len(axes),
                         devices=jax.devices()[:2 ** len(axes)])
    x = np.zeros((1, len(axes), 256), jnp.bfloat16)
    x[0, -1, [0, 1, 128]] = [1, 3 / 1024, 3 / 1024]
    row = jnp.ones((1, len(axes), 16), jnp.bfloat16)

    def total(values, b, c):
        width = values.shape[-1]
        rates, skip = jnp.zeros((width, 16)), jnp.zeros(width)
        if layout == 'sequence':
            y = over_sequence(functools.partial(mamba._sequence_scan, chunk_size=1), 2,
                              (values, jnp.ones_like(values), b, c, None), (rates, skip),
                              heads=Heads(width, width, {0: 2, 1: 2, 5: 0, 6: 0}))
        else:
            y, _ = recurrence_selective.selective_scan(values, jnp.ones_like(values), rates, b, c,
                                                        skip, None, None, portable=mamba.selective_scan)
        loss = y.astype(jnp.float32).sum()
        return jax.lax.psum(loss, 'tensor') if layout == 'manual' else loss

    rules = (('activation_heads', 'tensor'), ('activation_length', 'sequence'))
    with (jax.set_mesh(mesh), generation.assumed('sm90'), nn.logical_axis_rules(rules),
          generation.chosen(selective_scan='rime')):
        values = jnp.asarray(x)
        if layout == 'manual':
            channels = P(None, None, 'tensor')
            values = jax.sharding.reshard(values, channels)
            total = jax.shard_map(total, mesh=mesh, in_specs=(channels, P(), P()),
                                  out_specs=P(), check_vma=True)
        gradients = jax.jit(jax.grad(total, argnums=(1, 2)))(values, row, row)
    expected = np.sum(x, axis=-1, dtype=np.float32).astype(jnp.bfloat16)
    for gradient in gradients:
        np.testing.assert_array_equal(gradient, np.broadcast_to(expected[..., None], row.shape))
